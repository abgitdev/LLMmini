import AppKit
import SwiftUI
import XCTest
@testable import LLMini

@MainActor
final class ModelAvailabilityStatusTests: XCTestCase {
    private var root: URL!

    override func setUpWithError() throws {
        root = TestFixtureDirectory.root.appendingPathComponent("ModelStatus-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: false)
    }

    override func tearDownWithError() throws {
        if let root { try FileManager.default.removeItem(at: root) }
    }

    private func model(_ name: String, architecture: String = "qwen3_5",
                       incompatibilities: [ModelIncompatibilityReason] = []) -> DiscoveredModel {
        DiscoveredModel(name: name, inspection: .init(
            canonicalURL: root.appendingPathComponent(name, isDirectory: true),
            format: .mlxSafetensors, architecture: architecture, quantizationLabel: "4bit", kind: .llm,
            capabilities: .init(toolCalling: .declared), weightLayout: .single("model.safetensors"),
            sizeBytes: 21_400_000_000, incompatibilities: incompatibilities, preOpensThinking: false,
            directEntryCount: 1, isModelPackage: true))
    }

    private var loadable: DiscoveredModel { model("Qwen3.8-27B-MLX-4bit") }
    private var unsupported: DiscoveredModel {
        model("K2-Horizon-MoVA-36B-A4B-MLX-4bit", architecture: "k2_horizon_mova",
              incompatibilities: [.unsupportedArchitecture("k2_horizon_mova")])
    }
    private var adapterRequired: DiscoveredModel {
        var result = model("Rotated-Pack-30B-MLX-4bit", architecture: "rotated_pack",
                           incompatibilities: [.requiresDedicatedRuntime("rotated_runtime.py")])
        result.suggestedExternalAdapter = .init(
            directory: root.appendingPathComponent("adapter", isDirectory: true),
            manifest: .init(apiVersion: 1, id: "rotated-pack", version: "1.0", name: "Rotated pack",
                            matches: ["model_type": "rotated_pack"], dependencies: [:]),
            digest: "fixture")
        return result
    }
    private var incomplete: DiscoveredModel {
        model("Ornith-1.5-35B-A3B-MLX-4bit", incompatibilities: [.incompleteDownload])
    }

    private func row(_ model: DiscoveredModel, compact: Bool = false) -> ModelPickerRow {
        ModelPickerRow(model: model, isSelected: false, compact: compact, isUnavailable: false, select: {})
    }

    func testLoadableModelHasNoWarningStatus() {
        let status = ModelAvailabilityStatus(model: loadable)
        XCTAssertEqual(status, .loadable)
        XCTAssertTrue(status.isLoadable)
        XCTAssertNil(status.chip)
        XCTAssertNil(status.explanation)
        XCTAssertTrue(row(loadable).showsMemoryFit)
        XCTAssertFalse(row(loadable, compact: true).showsMemoryFit)
    }

    func testUnsupportedArchitectureSaysSoAndPromisesNoMemoryFit() {
        let status = ModelAvailabilityStatus(model: unsupported)
        let reason = String(localized:
            "Architecture \("k2_horizon_mova") is not built into LLMmini. LLMmini does not run Python code shipped inside model folders.")
        XCTAssertEqual(status, .notSupported(reason: reason))
        XCTAssertEqual(status.chip, String(localized: "Not supported"))
        XCTAssertEqual(status.explanation, reason)
        XCTAssertFalse(unsupported.canLoadInChat)
        XCTAssertFalse(row(unsupported).showsMemoryFit, "An unloadable model gets no memory bar or Load anyway verdict")
        XCTAssertNil(row(unsupported).selectedLoadAction)

        let ownCode = model("Custom-Code-9B", architecture: "custom_arch",
                            incompatibilities: [.requiresCustomModelCode("custom_arch_mlx.py")])
        XCTAssertEqual(ModelAvailabilityStatus(model: ownCode).explanation, String(localized:
            "Architecture \("custom_arch") is not built into LLMmini. LLMmini does not run Python code shipped inside model folders."))

        let malformed = model("Broken-Config-4B", incompatibilities: [.malformedConfiguration])
        XCTAssertEqual(ModelAvailabilityStatus(model: malformed),
                       .notSupported(reason: ModelIncompatibilityReason.malformedConfiguration.localizedDescription))
    }

    func testAdapterRequiredNamesTheAdapterInsteadOfNotSupported() {
        let status = ModelAvailabilityStatus(model: adapterRequired)
        XCTAssertEqual(status, .requiresAdapter)
        XCTAssertEqual(status.chip, String(localized: "Requires adapter"))
        XCTAssertEqual(status.explanation, String(localized:
            "Install the included runtime adapter to use this model. Running its code still requires your confirmation."))
        XCTAssertFalse(row(adapterRequired).showsMemoryFit)
    }

    func testIncompleteDownloadWinsOverEveryOtherReason() {
        let status = ModelAvailabilityStatus(model: incomplete)
        XCTAssertEqual(status, .downloadIncomplete)
        XCTAssertEqual(status.chip, String(localized: "Download incomplete"))
        XCTAssertEqual(status.explanation, ModelIncompatibilityReason.incompleteDownload.localizedDescription)
        XCTAssertFalse(row(incomplete).showsMemoryFit)

        var withAdapter = model("Half-Downloaded-Pack", architecture: "rotated_pack",
                                incompatibilities: [.requiresDedicatedRuntime("rotated_runtime.py"), .missingShard("model-00002.safetensors")])
        withAdapter.suggestedExternalAdapter = adapterRequired.suggestedExternalAdapter
        XCTAssertEqual(ModelAvailabilityStatus(model: withAdapter), .downloadIncomplete)
    }

    /// Writes the library and picker rows for the four states. Opt-in: the
    /// output directory comes from the environment and must be a verification folder.
    func testLibraryRowsRenderEveryAvailabilityState() async throws {
        guard let output = ProcessInfo.processInfo.environment["LLMINI_N26_RENDER_OUTPUT"] else {
            throw XCTSkip("Library row renders require an output directory")
        }
        let directory = URL(fileURLWithPath: output, isDirectory: true)
        XCTAssertTrue(directory.path.contains("/.local/verification/"))
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let language = Bundle.main.preferredLocalizations.first ?? "en"
        let models = [loadable, unsupported, adapterRequired, incomplete]
        for (name, compact, width) in [("library-rows", false, 560), ("picker-rows", true, 360)] {
            let rows = VStack(alignment: .leading, spacing: 0) {
                ForEach(models) { self.row($0, compact: compact) }
            }
            .padding(14)
            .frame(width: CGFloat(width))
            .background(LLMiniUI.surfaceRaised)
            let host = NSHostingView(rootView: rows)
            let window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: width, height: 700), styleMask: [.titled],
                                  backing: .buffered, defer: false)
            window.isReleasedWhenClosed = false
            window.contentView = host
            window.setFrameOrigin(NSPoint(x: (NSScreen.screens.map { $0.frame.maxX }.max() ?? 2000) + 100, y: 100))
            window.orderFrontRegardless()
            defer { window.contentView = nil; window.close() }
            try await Task.sleep(for: .milliseconds(200))
            host.setFrameSize(NSSize(width: CGFloat(width), height: ceil(host.fittingSize.height)))
            host.layoutSubtreeIfNeeded()
            let bitmap = try XCTUnwrap(host.bitmapImageRepForCachingDisplay(in: host.bounds))
            host.cacheDisplay(in: host.bounds, to: bitmap)
            let png = try XCTUnwrap(bitmap.representation(using: .png, properties: [:]))
            try png.write(to: directory.appendingPathComponent("\(name)-\(language).png"))
        }
    }
}
