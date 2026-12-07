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

    private func awaitedExplanation(_ architecture: String) -> String {
        let family = "Qwen4"
        return String(localized: "\(family) models need a newer MLX runtime than this version of LLMmini includes. Architecture \(architecture) will work after an LLMmini update that adds it.")
    }

    private func notBuiltInExplanation(_ architecture: String) -> String {
        String(localized: "Architecture \(architecture) is not built into LLMmini. LLMmini does not run Python code shipped inside model folders.")
    }

    func testQwen4FamilyAwaitsAnMLXUpdateInsteadOfNotSupported() {
        for architecture in ["qwen4_moe", "qwen4", "qwen4_moe_text", "qwen4_exp", "qwen4_something", "Qwen4_MoE"] {
            let awaiting = model("Family-Fixture-30B-MLX-3bit", architecture: architecture,
                                 incompatibilities: [.unsupportedArchitecture(architecture)])
            let status = ModelAvailabilityStatus(model: awaiting)
            XCTAssertEqual(status, .awaitsRuntimeUpdate(reason: awaitedExplanation(architecture)), architecture)
            XCTAssertFalse(status.isLoadable)
            XCTAssertEqual(status.chip, String(localized: "After MLX update"))
            XCTAssertEqual(status.explanation, awaitedExplanation(architecture))
            XCTAssertEqual(ModelUsagePresentation(model: awaiting).unavailableReason, awaitedExplanation(architecture))
            XCTAssertFalse(awaiting.canLoadInChat)
            for compact in [true, false] {
                XCTAssertFalse(row(awaiting, compact: compact).showsMemoryFit, "No memory bar or Load anyway verdict")
                let selected = ModelPickerRow(model: awaiting, isSelected: true, compact: compact, isUnavailable: false,
                                              select: {}, load: { XCTFail("An awaiting model cannot load") })
                XCTAssertNil(selected.selectedLoadAction)
            }
        }
    }

    func testUnrelatedArchitecturesAndNearMissesStayNotSupported() {
        for architecture in ["k2_horizon_mova", "qwen40", "qwen3_5", "xqwen4_moe"] {
            let other = model("Other-Fixture-9B", architecture: architecture,
                              incompatibilities: [.unsupportedArchitecture(architecture)])
            XCTAssertEqual(ModelAvailabilityStatus(model: other),
                           .notSupported(reason: notBuiltInExplanation(architecture)), architecture)
            XCTAssertEqual(ModelAvailabilityStatus(model: other).chip, String(localized: "Not supported"))
        }
    }

    func testQwen4FamilyKeepsEveryOtherStatus() {
        let loadableFamily = model("Family-Fixture-Loadable", architecture: "qwen4_moe")
        XCTAssertEqual(ModelAvailabilityStatus(model: loadableFamily), .loadable)
        XCTAssertTrue(row(loadableFamily).showsMemoryFit)

        let partial = model("Family-Fixture-Partial", architecture: "qwen4_moe",
                            incompatibilities: [.unsupportedArchitecture("qwen4_moe"), .incompleteDownload])
        XCTAssertEqual(ModelAvailabilityStatus(model: partial), .downloadIncomplete)

        let malformed = model("Family-Fixture-Malformed", architecture: "qwen4_moe",
                              incompatibilities: [.malformedConfiguration])
        XCTAssertEqual(ModelAvailabilityStatus(model: malformed),
                       .notSupported(reason: ModelIncompatibilityReason.malformedConfiguration.localizedDescription))

        let ownCode = model("Family-Fixture-Code", architecture: "qwen4_moe",
                            incompatibilities: [.requiresCustomModelCode("family_fixture.py")])
        XCTAssertEqual(ModelAvailabilityStatus(model: ownCode), .notSupported(reason: notBuiltInExplanation("qwen4_moe")))

        var withAdapter = model("Family-Fixture-Adapter", architecture: "qwen4_moe",
                                incompatibilities: [.unsupportedArchitecture("qwen4_moe")])
        withAdapter.suggestedExternalAdapter = adapterRequired.suggestedExternalAdapter
        XCTAssertEqual(ModelAvailabilityStatus(model: withAdapter), .requiresAdapter)
    }

    func testPickerGroupsAwaitingModelsBetweenAvailableAndNotSupported() {
        let awaiting = model("Family-Fixture-30B", architecture: "qwen4_moe",
                             incompatibilities: [.unsupportedArchitecture("qwen4_moe")])
        let loadableFamily = model("Family-Fixture-Loadable", architecture: "qwen4")
        let nearMiss = model("Near-Miss-9B", architecture: "qwen40", incompatibilities: [.unsupportedArchitecture("qwen40")])
        let groups = ModelPickerOrdering.groups([unsupported, awaiting, loadable, nearMiss, loadableFamily, adapterRequired])
        XCTAssertEqual(groups.available.map(\.name), ["Family-Fixture-Loadable", "Qwen3.8-27B-MLX-4bit"])
        XCTAssertEqual(groups.awaitingUpdate.map(\.name), ["Family-Fixture-30B"])
        XCTAssertEqual(groups.unsupported.map(\.name),
                       ["K2-Horizon-MoVA-36B-A4B-MLX-4bit", "Near-Miss-9B", "Rotated-Pack-30B-MLX-4bit"])
        XCTAssertTrue(ModelPickerOrdering.groups([]).awaitingUpdate.isEmpty)
    }

    func testAwaitingUpdateStringsAreTranslatedForEverySupportedLanguage() throws {
        let keys = ["After MLX update", "Available after an MLX update",
                    "%@ models need a newer MLX runtime than this version of LLMmini includes. Architecture %@ will work after an LLMmini update that adds it."]
        for language in ["ru", "de", "es", "fr", "it", "pt-BR", "nl", "pl", "uk", "tr", "zh-Hans", "zh-Hant", "ja", "ko", "hi", "id", "vi", "th"] {
            let bundle = try XCTUnwrap(Bundle.main.url(forResource: language, withExtension: "lproj").flatMap(Bundle.init(url:)))
            for key in keys {
                let translated = bundle.localizedString(forKey: key, value: "MISSING_TRANSLATION", table: nil)
                XCTAssertNotEqual(translated, "MISSING_TRANSLATION", language + key)
                XCTAssertNotEqual(translated, key, language + key)
            }
        }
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
