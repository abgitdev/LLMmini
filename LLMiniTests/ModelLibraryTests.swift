import AppKit
import CryptoKit
import Foundation
import SwiftUI
import XCTest
@testable import LLMini

final class ModelLibraryTests: XCTestCase {
    @MainActor func testFreshInstallHasNoImplicitFolderAuthorityAndKeepsSavedRoots() async {
        XCTAssertEqual(ModelLibrary.defaultRootPaths, [])
        let defaults = MemoryOnlyTestDefaults()
        let scanner = RootRecordingCatalogScanner()
        let fresh = ModelLibrary(defaults: defaults, scanner: scanner, externalEngineLayout: nil)
        XCTAssertTrue(fresh.rootPaths.isEmpty)
        await fresh.scan()
        let roots = await scanner.roots
        XCTAssertEqual(roots, [])
        XCTAssertTrue(fresh.models.isEmpty)
        XCTAssertNil(fresh.scanError, "An empty catalog is presented once as an empty state, not as an error")
        XCTAssertFalse(fresh.isScanning)
        XCTAssertNil(defaults.stringArray(forKey: ModelLibrary.rootPathsKey))
        let saved = ["/saved/Downloads", "/saved/folder with spaces", "/saved/iCloud"]
        defaults.set(saved, forKey: ModelLibrary.rootPathsKey)
        let existing = ModelLibrary(defaults: defaults, externalEngineLayout: nil)
        XCTAssertEqual(existing.rootPaths, saved)
        XCTAssertEqual(defaults.stringArray(forKey: ModelLibrary.rootPathsKey), saved)
    }


    @MainActor func testFolderSummaryShowsTheFirstScanInsteadOfAnEmptyCatalog() async {
        let scanner = ControlledCatalogScanner()
        let library = ModelLibrary(rootPaths: ["/owned/models"], persistRootPaths: false,
            scanner: scanner, externalEngineLayout: nil)
        let scan = Task { await library.scan() }
        let started = await waitUntil { await scanner.callCount == 1 }
        XCTAssertTrue(started)
        XCTAssertTrue(library.isScanning)
        XCTAssertEqual(library.sourceSummary(for: "/owned/models"), String(localized: "Scanning for models…"))
        let finished = await scanner.finish(call: 1, models: [stubModel(name: "Fixture", path: "/owned/models/one")])
        XCTAssertTrue(finished)
        await scan.value
        XCTAssertFalse(library.isScanning)
        XCTAssertEqual(library.sourceSummary(for: "/owned/models"), String(localized: "1 model"))
        XCTAssertEqual(library.sourceSummary(for: "/owned/model"), String(localized: "no models found"))
    }

    @MainActor func testQ7IncompletePickerRowsShowStatusWithoutSizeOrLoad() {
        for reason: ModelIncompatibilityReason in [.incompleteDownload, .missingShard("missing.safetensors")] {
            let model = discoveredModel(name: "Partial model", path: "/fixture/partial", format: .mlxSafetensors,
                architecture: "qwen3_5", sizeBytes: 314_300_866, incompatibilities: [reason])
            XCTAssertFalse(model.canLoadInChat)
            XCTAssertEqual(ModelUsagePresentation(model: model).unavailableReason,
                ModelIncompatibilityReason.incompleteDownload.localizedDescription)
            for compact in [true, false] {
                let row = ModelPickerRow(model: model, isSelected: true, compact: compact, isUnavailable: false,
                    select: { XCTFail("Incomplete packages cannot be selected") },
                    load: { XCTFail("Incomplete packages cannot load") })
                // Vision can change capitalization or omit the caption; assert the inputs the row renders.
                XCTAssertEqual(row.metadata, String(localized: "Download incomplete"))
                XCTAssertFalse(row.showsMemoryFit, "Partial weights cannot be presented as a complete model size")
                XCTAssertNil(row.selectedLoadAction)
            }
        }
    }

    func testQ7DownloadStatusAndReasonAreTranslatedForEverySupportedLanguage() throws {
        let keys = ["Download incomplete", "Base model weights are incomplete. Finish the download in the app that started it, then refresh the model list."]
        for language in ["ru", "de", "es", "fr", "it", "pt-BR", "nl", "pl", "uk", "tr", "zh-Hans", "zh-Hant", "ja", "ko", "hi", "id", "vi", "th"] {
            let bundle = try XCTUnwrap(Bundle.main.url(forResource: language, withExtension: "lproj").flatMap(Bundle.init(url:)))
            for key in keys {
                let translated = bundle.localizedString(forKey: key, value: "MISSING_Q7_TRANSLATION", table: nil)
                XCTAssertNotEqual(translated, "MISSING_Q7_TRANSLATION", language + key)
                XCTAssertNotEqual(translated, key, language + key)
                XCTAssertFalse(translated.isEmpty)
            }
        }
    }

    @MainActor
    func testColdThinkingUsesPackageCapabilitiesWithoutLoading() {
        let available = ReasoningMenuContent.coldReasoningNote(capabilities: .init(thinkingControl: .declared))
        XCTAssertTrue(available.contains(String(localized: "Thinking control")))
        XCTAssertTrue(available.contains(String(localized: "Load the selected model to adjust its reasoning.")))
        XCTAssertEqual(ReasoningMenuContent.coldReasoningNote(capabilities: nil),
            String(localized: "Load the selected model to adjust its reasoning."))
        XCTAssertEqual(ReasoningMenuContent.coldReasoningNote(capabilities:
            .init(thinkingControl: .unavailable, reasoningEffortControl: .unavailable)),
            String(localized: "No adjustable thinking control is available for this model."))
        XCTAssertTrue(ReasoningMenuContent.coldReasoningNote(capabilities:
            .init(thinkingControl: .unavailable, reasoningEffortControl: .declared))
            .contains(String(localized: "This model always reasons. Choose its reasoning effort.")))
    }

    func testPickerPlacesLoadableModelsAlphabeticallyBeforeUnsupportedGroup() {
        func model(_ name: String, unsupported: Bool = false) -> DiscoveredModel {
            discoveredModel(name: name, path: "/fixture/" + name, format: .mlxSafetensors,
                architecture: "qwen3_5", incompatibilities: unsupported ? [.notALanguageModel] : [])
        }
        let groups = ModelPickerOrdering.groups([
            model("Zeta"), model("FLUX B", unsupported: true), model("Ornith"),
            model("FLUX A", unsupported: true), model("Alpha")])
        XCTAssertEqual(groups.available.map(\.name), ["Alpha", "Ornith", "Zeta"])
        XCTAssertEqual(groups.unsupported.map(\.name), ["FLUX A", "FLUX B"])
        XCTAssertTrue(ModelPickerOrdering.groups([]).available.isEmpty)
    }

    @MainActor
    func testCompactPickerKeepsContextInHeaderAndSelectionRowsStable() {
        let model = discoveredModel(name: "Ornith", path: "/fixture/ornith", format: .mlxSafetensors,
            architecture: "qwen3_5", incompatibilities: [])
        func height(selected: Bool, header: Bool) -> CGFloat {
            let view = ModelPickerRow(model: model, isSelected: selected, compact: true,
                pinnedHeader: header, selectionOnly: !header, isUnavailable: false,
                select: { XCTFail("Rendering must not select or load") },
                load: { XCTFail("Rendering must not load") })
                .frame(width: 336)
            let host = NSHostingView(rootView: view)
            host.setFrameSize(NSSize(width: 336, height: 600))
            host.layoutSubtreeIfNeeded()
            return host.fittingSize.height
        }
        let ordinary = height(selected: false, header: false)
        XCTAssertEqual(height(selected: true, header: false), ordinary, accuracy: 1)
        XCTAssertGreaterThan(height(selected: true, header: true), ordinary + 10)
    }

    @MainActor
    func testBufferedExternalGenerationActivityIsDiscardedAcrossPassesAndCancellation() async throws {
        let root = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let engine = LLMEngine()
        engine.beginContextInspection(runID: UUID(), threadID: UUID())
        _ = engine.beginInspectionPass(backend: "External MLX")
        let previous = engine.liveExternalGenerationProgress
        previous.recordValidatedToken()
        XCTAssertTrue(previous.hasStarted)
        _ = engine.beginInspectionPass(backend: "External MLX")
        let current = engine.liveExternalGenerationProgress
        XCTAssertFalse(current === previous)
        previous.recordValidatedToken()
        XCTAssertFalse(previous.hasStarted)
        XCTAssertFalse(current.hasStarted)
        current.recordValidatedToken()
        await engine.generationFinished()
        XCTAssertFalse(current.hasStarted)
        current.recordValidatedToken()
        XCTAssertFalse(current.hasStarted)
        _ = engine.beginInspectionPass(backend: "External MLX")
        engine.liveExternalGenerationProgress.recordValidatedToken()
        engine.contextInspection = nil
        XCTAssertFalse(engine.liveExternalGenerationProgress.hasStarted)
    }

    /// Exercise the catalog and permanent adapter registry used by the picker.
    /// Only dependency installation/status are injected; no runtime binding is
    /// assigned by the test and no interpreter or model is launched.
    @MainActor
    func testDedicatedAdapterPickerDiscoveryInstallAndFreshConsentThroughOrdinaryRegistry() async throws {
        let root = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let fixture = try dedicatedInstallationFixture(in: root)
        let layout = ExternalMLXEngine.Layout(root: root.appendingPathComponent("engines/mlx"))
        let library = ModelLibrary(rootPaths: [fixture.model.path], persistRootPaths: false,
                                   externalEngineLayout: layout)
        await library.scan()
        await library.refreshExternalEngine(bundledAdapters: [fixture.adapter]) { _ in .notInstalled }
        let discovered = try XCTUnwrap(library.models.first)
        XCTAssertEqual(library.models.count, 1)
        XCTAssertEqual(discovered.sourceURL, fixture.model)
        XCTAssertEqual(discovered.architecture, "dedicated_fixture")
        XCTAssertFalse(discovered.isLoadable)
        XCTAssertFalse(discovered.canLoadInChat)
        XCTAssertNil(discovered.externalEngine)
        XCTAssertEqual(discovered.suggestedExternalAdapter?.digest, fixture.adapter.digest)
        XCTAssertFalse(ExternalModelAdapters.installed(beside: layout).contains { $0.manifest.id == fixture.adapter.manifest.id })

        var installCommands: [[String]] = []
        let installed = try await ExternalModelAdapters.install(fixture.adapter, beside: layout,
            uv: root.appendingPathComponent("fixture-uv"), run: { _, arguments, _ in
                installCommands.append(arguments)
                return .success(Data())
            }, describe: { .installed(Self.dedicatedFixtureDescription(for: $0)) })
        XCTAssertEqual(installCommands.count, 2)
        XCTAssertTrue(installed.directory.path.contains("/adapters/dedicated-picker-fixture/versions/"))
        XCTAssertEqual(ExternalModelAdapters.installed(beside: layout).map(\.digest), [installed.digest])
        await library.refreshExternalEngine(bundledAdapters: [fixture.adapter]) { candidate in
            candidate.adapter == nil ? .notInstalled : .installed(Self.dedicatedFixtureDescription(for: candidate))
        }
        let unconfirmed = try XCTUnwrap(library.models.first)
        XCTAssertEqual(unconfirmed.externalEngine?.layout, installed.layout)
        XCTAssertEqual(ModelUsagePresentation(model: unconfirmed).modes, [.chat, .agent])
        XCTAssertNil(unconfirmed.suggestedExternalAdapter)
        XCTAssertFalse(unconfirmed.canLoadInChat)
        XCTAssertFalse(unconfirmed.externalEngine?.isAuthorized == true)

        let store = try ChatStore(unavailableReason: "Explicit dedicated-adapter picker RAM-only regression")
        let thread = try store.createThread(mode: .temporary)
        let owners = try DualModelRuntimeOwners(store: store,
            appSkillLibrary: AppSkillLibrary(rootURL: root.appendingPathComponent("skills")),
            appPersonaLibrary: AppPersonaLibrary(storageRootURL: root.appendingPathComponent("personas")),
            sharedMemoryStore: PersistentMemoryStore())
        do {
            let routing = ChatModelRouting(owners: owners, store: store)
            XCTAssertThrowsError(try routing.select(unconfirmed, use: .single, for: thread))
            let confirmed = try library.confirmExternalCode(for: unconfirmed)
            XCTAssertTrue(confirmed.canLoadInChat)
            try routing.select(confirmed, use: .single, for: thread)
            XCTAssertEqual(try routing.model(for: thread, library: library)?.externalEngine?.layout, installed.layout)
            XCTAssertNil(try routing.choice(for: thread)?.prefersExternalEngine,
                         "A dedicated adapter is not the native-model fallback preference")

            let reopened = ModelLibrary(rootPaths: [fixture.model.path], persistRootPaths: false,
                                        externalEngineLayout: layout)
            await reopened.scan()
            await reopened.refreshExternalEngine(bundledAdapters: [fixture.adapter]) { candidate in
                candidate.adapter == nil ? .notInstalled : .installed(Self.dedicatedFixtureDescription(for: candidate))
            }
            let restored = try XCTUnwrap(reopened.models.first)
            XCTAssertEqual(restored.externalEngine?.layout, installed.layout)
            XCTAssertFalse(restored.canLoadInChat, "An installed runtime and saved model choice cannot restore code consent")
            XCTAssertThrowsError(try routing.select(restored, use: .single, for: thread))
            let reconfirmed = try reopened.confirmExternalCode(for: restored)
            try routing.select(reconfirmed, use: .single, for: thread)
            XCTAssertEqual(try routing.model(for: thread, library: reopened)?.externalEngine?.layout, installed.layout)
            XCTAssertFalse(owners.primary.runtime.engine.isModelLoaded)
            XCTAssertFalse(owners.secondary.runtime.engine.isModelLoaded)
            try await owners.shutdown()
        } catch {
            try? await owners.shutdown()
            throw error
        }
    }

    @MainActor
    func testDedicatedAdapterInstallationSuggestionRequiresExactProtocolTemplateAndUniqueProvider() async throws {
        let root = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let fixture = try dedicatedInstallationFixture(in: root)
        let library = ModelLibrary(rootPaths: [fixture.model.path], persistRootPaths: false,
                                   externalEngineLayout: nil)
        await library.scan()
        let model = try XCTUnwrap(library.models.first)
        XCTAssertEqual(ExternalModelAdapters.installation(for: model, candidates: [fixture.adapter])?.digest,
                       fixture.adapter.digest)
        let duplicateRoot = root.appendingPathComponent("second-provider")
        try FileManager.default.copyItem(at: fixture.adapter.directory, to: duplicateRoot)
        let duplicate = try ExternalModelAdapters.read(duplicateRoot)
        XCTAssertNil(ExternalModelAdapters.installation(for: model, candidates: [fixture.adapter, duplicate]))
        try Data("changed template".utf8).write(to: fixture.model.appendingPathComponent("chat_template.jinja"))
        XCTAssertNil(ExternalModelAdapters.installation(for: model, candidates: [fixture.adapter]))
        try Data(fixture.template.utf8).write(to: fixture.model.appendingPathComponent("chat_template.jinja"))
        let configURL = fixture.model.appendingPathComponent("config.json")
        var config = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: configURL)) as? [String: Any])
        config["runtime_config"] = ["protocol": "different-protocol"]
        try JSONSerialization.data(withJSONObject: config).write(to: configURL)
        XCTAssertNil(ExternalModelAdapters.installation(for: model, candidates: [fixture.adapter]))
    }

    @MainActor
    private func dedicatedContextFixture(in root: URL) async throws -> DiscoveredModel {
        let fixture = try dedicatedInstallationFixture(in: root, adapterID: "dedicated-context-fixture", version: "1.3.0")
        let configURL = fixture.model.appendingPathComponent("config.json")
        var config = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: configURL)) as? [String: Any])
        config.removeValue(forKey: "max_position_embeddings")
        config["text_config"] = ["model_type": "qwen3_5_text", "max_position_embeddings": 262_144,
            "num_hidden_layers": 64, "num_attention_heads": 24, "num_key_value_heads": 4,
            "head_dim": 256, "dtype": "bfloat16",
            "layer_types": (0..<64).map { $0 % 4 == 3 ? "full_attention" : "linear_attention" }]
        try JSONSerialization.data(withJSONObject: config).write(to: configURL)
        let library = ModelLibrary(rootPaths: [fixture.model.path], persistRootPaths: false, externalEngineLayout: nil)
        await library.scan()
        var model = try XCTUnwrap(library.models.first)
        model.externalEngine = try XCTUnwrap(ExternalMLXEngine.chatBinding(for: model,
            layout: fixture.adapter.layout, description: Self.dedicatedFixtureDescription(for: fixture.adapter.layout)))
        return model
    }

    @MainActor
    func testDedicatedAdapterContextChoicesFollowDeclaredWindowAndPreserveSaved64K() async throws {
        let root = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let model = try await dedicatedContextFixture(in: root)
        XCTAssertEqual(model.contextLength, 262_144, "Use the discovered text model declaration")
        XCTAssertEqual(ModelLoadMemory.maximumContext(model: model), 262_144)
        XCTAssertEqual(ModelLoadMemory.contextChoices(model: model, selected: 524_288),
                       [2048, 4096, 8192, 16_384, 32_768, 65_536, 131_072, 262_144])
        let defaults = MemoryOnlyTestDefaults()
        defaults.register(defaults: [ModelLoadMemory.contextKey: [model.id: 65_536]])
        let fitted = ModelLoadMemory.fittedLoad(model: model, policy: .balanced,
            physical: 32 * ModelLoadMemory.gib, used: 10 * ModelLoadMemory.gib, defaults: defaults)
        XCTAssertEqual(fitted.window, 65_536)
        XCTAssertEqual(fitted.request.estimate.context, 32_768)
        XCTAssertEqual(ModelLoadMemory.selectedContext(model: model, defaults: defaults), 65_536)
        for (declared, expected) in [(Int?.some(32_768), 32_768), (nil, 8192), (0, 8192), (-1, 8192)] {
            var ordinary = discoveredModel(name: "external-window", path: root.appendingPathComponent("ordinary").path,
                format: .mlxSafetensors, architecture: "external_fixture",
                capabilities: .init(contextWindow: declared), incompatibilities: [])
            ordinary.externalEngine = model.externalEngine
            XCTAssertEqual(ModelLoadMemory.maximumContext(model: ordinary), expected)
            XCTAssertEqual(ModelLoadMemory.contextChoices(model: ordinary, selected: 65_536).last, expected)
            XCTAssertFalse(ModelLoadMemory.contextChoices(model: ordinary, selected: 65_536).contains(65_536))
        }
    }

    @MainActor
    func testExternalPassMemoryNeverCreditsAdmittedWorkingKV() async throws {
        let root = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let model = try await dedicatedContextFixture(in: root)
        let gib = ModelLoadMemory.gib
        let physical = 32 * gib
        let live = try XCTUnwrap(ModelLoadMemory.estimate(model: model, context: 65_536).kv)
        func shortage(available: UInt64 = 0, used: UInt64? = nil,
                      overcommit: Bool = false) -> (needed: UInt64, available: UInt64)? {
            ModelLoadMemory.externalPassShortfall(model: model, tokens: 65_536,
                overcommit: overcommit, policy: .off,
                physical: physical, used: used ?? (physical - available))
        }
        XCTAssertEqual(shortage()?.needed, live + gib)
        XCTAssertNil(shortage(available: live + gib), "An exact fit passes")
        XCTAssertNotNil(shortage(available: live + gib - 1))
        XCTAssertNil(shortage(overcommit: true), "Explicit Load anyway remains the same one-load decision")
        let unknown = ModelLoadMemory.externalPassShortfall(model: model, tokens: 65_536,
            overcommit: false, policy: .off, physical: physical, used: nil)
        XCTAssertEqual(unknown?.available, 0)
        XCTAssertEqual(unknown?.needed, live + gib)
        let shortLive = try XCTUnwrap(ModelLoadMemory.estimate(model: model, context: 8192).kv)
        let shortPass = ModelLoadMemory.externalPassShortfall(model: model, tokens: 8192,
            overcommit: false, policy: .off, physical: physical, used: physical)
        XCTAssertEqual(shortPass?.needed, shortLive + gib, "The first 32K was admitted, not kept resident")
    }

    private func dedicatedInstallationFixture(in root: URL, adapterID: String = "dedicated-picker-fixture", version: String = "1.0.0") throws
        -> (model: URL, adapter: ExternalModelAdapters.Package, template: String) {
        let model = root.appendingPathComponent("Dedicated-model", isDirectory: true)
        let adapter = root.appendingPathComponent("bundled-adapter", isDirectory: true)
        try FileManager.default.createDirectory(at: model, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: adapter, withIntermediateDirectories: true)
        try writeValidPackage(at: model)
        let configURL = model.appendingPathComponent("config.json")
        var config = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: configURL)) as? [String: Any])
        config["model_type"] = "dedicated_fixture"
        config["runtime_config"] = ["protocol": "fixture-v1"]
        try JSONSerialization.data(withJSONObject: config).write(to: configURL)
        let template = "{% for message in messages %}{{ message.content }}{% endfor %}"
        try Data(template.utf8).write(to: model.appendingPathComponent("chat_template.jinja"))
        let manifest = ExternalModelAdapters.Manifest(apiVersion: 3, id: adapterID, version: version,
            name: "Dedicated picker fixture", matches: ["model_type": "dedicated_fixture", "runtime_config.protocol": "fixture-v1"],
            dependencies: ["mlx": "0.32.3", "mlx-lm": "0.31.3"],
            agent: .init(dialect: .tokenizer,
                templateSHA256: SHA256.hash(data: Data(template.utf8)).map { String(format: "%02x", $0) }.joined()))
        try JSONEncoder().encode(manifest).write(to: adapter.appendingPathComponent("manifest.json"))
        try Data("def load_text(path): raise RuntimeError('metadata-only fixture')".utf8)
            .write(to: adapter.appendingPathComponent("adapter.py"))
        try Data("mlx==0.32.3 --hash=sha256:fixture".utf8)
            .write(to: adapter.appendingPathComponent("requirements.lock"))
        return (model, try ExternalModelAdapters.read(adapter), template)
    }

    private static func dedicatedFixtureDescription(for layout: ExternalMLXEngine.Layout) -> ExternalMLXEngine.Description {
        .init(executable: layout.interpreter.path, python: "3.12", mlx: "0.32.3", mlxLM: "0.31.3",
              architectures: ["dedicated_fixture"], adapterDigest: layout.adapter?.digest,
              adapterVersions: layout.adapter?.manifest.dependencies,
              environmentFingerprint: String(repeating: "a", count: 64))
    }

    func testAvailableModesUseBackendCapabilitiesRatherThanModelNames() {
        let capabilities = ModelCapabilities(visionInput: .declared, videoInput: .declared,
            audioInput: .declared, toolCalling: .declared)
        let native = discoveredModel(name: "Qwen3.8", path: "/fixture/qwen", format: .mlxSafetensors,
            architecture: "qwen3_5", capabilities: capabilities, incompatibilities: [])
        let usage = ModelUsagePresentation(model: native)
        XCTAssertEqual(usage.modes, [.chat, .agent, .computer])
        XCTAssertEqual(usage.inputs, [String(localized: "Images"), String(localized: "Video frames")])
        XCTAssertNil(usage.unavailableReason)

        var external = discoveredModel(name: "K2", path: "/fixture/k2", format: .mlxSafetensors,
            architecture: "custom", capabilities: capabilities,
            incompatibilities: [.requiresCustomModelCode("model.py")])
        external.externalEngine = .init(layout: .init(root: URL(fileURLWithPath: "/fixture/engine")),
            description: .init(executable: "python", python: "3", mlx: "test", mlxLM: "test", architectures: []),
            packageFingerprint: "fixture", customCodeFile: "model.py")
        for confirmed in [false, true] {
            external.externalEngine?.confirmed = confirmed
            XCTAssertEqual(ModelUsagePresentation(model: external).modes, [.chat])
            XCTAssertEqual(ModelUsagePresentation(model: external).inputs, [])
        }
        let unknown = discoveredModel(name: "Agent-Vision-Video", path: "/fixture/unknown",
            format: .gguf, architecture: "unknown", incompatibilities: [])
        XCTAssertEqual(ModelUsagePresentation(model: unknown).modes, [.chat, .agent])
        XCTAssertTrue(DefaultToolProtocol.selected(for: unknown))
        XCTAssertEqual(ModelUsagePresentation(model: unknown).inputs, [])
    }

    func testSpeechAndSeparateRuntimeCardsNeverAdvertiseRunnableAgent() {
        let speech = discoveredModel(name: "AuK", path: "/fixture/auk", format: .mlxSafetensors,
            architecture: "auk-base", incompatibilities: [.notALanguageModel])
        let purpose = ModelUsagePresentation(model: speech)
        XCTAssertTrue(purpose.isSpeechModel)
        XCTAssertEqual(purpose.modes, [])
        XCTAssertEqual(purpose.modeSummary, String(localized: "Speech synthesis"))
        XCTAssertNotNil(purpose.unavailableReason)
        let bonsai = discoveredModel(name: "Bonsai", path: "/fixture/bonsai", format: .mlxSafetensors,
            architecture: "prism_hadamard_qwen35", capabilities: .init(toolCalling: .declared),
            incompatibilities: [.requiresDedicatedRuntime("runtime/artifact.py")])
        XCTAssertEqual(ModelUsagePresentation(model: bonsai).modes, [])
        XCTAssertFalse(bonsai.suggestsGGUFAlternative, "The pinned GGUF runtime is not proof of special-format support")
        XCTAssertEqual(ModelUsagePresentation(model: bonsai).unavailableReason,
            ModelIncompatibilityReason.requiresDedicatedRuntime("runtime/artifact.py").localizedDescription)
    }

    func testAvailableExternalFallbackDoesNotChangeNativeCapabilitiesOrGrantCodeConsent() throws {
        var native = discoveredModel(name: "Bonsai", path: "/fixture/bonsai-native", format: .mlxSafetensors,
            architecture: BonsaiNativeLoader.modelType,
            capabilities: .init(visionInput: .unavailable, videoInput: .unavailable, toolCalling: .declared),
            incompatibilities: [])
        native.externalFallback = .init(layout: .init(root: URL(fileURLWithPath: "/fixture/engine")),
            description: .init(executable: "python", python: "3", mlx: "test", mlxLM: "test", architectures: []),
            packageFingerprint: "fixture", customCodeFile: "adapter.py")
        XCTAssertTrue(native.canLoadInChat)
        XCTAssertNil(native.externalEngine)
        XCTAssertEqual(native.runtimeCapabilities.toolCalling, .declared)
        XCTAssertEqual(ModelUsagePresentation(model: native).modes, [.chat, .agent, .computer])
        XCTAssertFalse(native.prefersAgentThinkingOff)

        var external = try native.selectingExternalFallback()
        XCTAssertFalse(external.canLoadInChat)
        XCTAssertFalse(external.hasSameRuntime(as: native))
        XCTAssertEqual(ModelUsagePresentation(model: external).modes, [.chat])
        external.externalEngine?.confirmed = true
        XCTAssertTrue(external.canLoadInChat)
        XCTAssertFalse(native.externalFallback?.isAuthorized == true)
        XCTAssertNil(native.externalEngine)
    }

    @MainActor
    func testNativeBonsaiCatalogOffersInstalledFallbackWithoutProbingPython() async throws {
        let root = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let layout = ExternalMLXEngine.Layout(root: root.appendingPathComponent("mlx"))
        let adapterRoot = ExternalModelAdapters.root(beside: layout).appendingPathComponent("native-fixture")
        let version = adapterRoot.appendingPathComponent("versions/1")
        try FileManager.default.createDirectory(at: version, withIntermediateDirectories: true)
        let manifest = ExternalModelAdapters.Manifest(apiVersion: 1, id: "native-fixture", version: "1",
            name: "Native fallback fixture", matches: ["model_type": BonsaiNativeLoader.modelType],
            dependencies: ["mlx": "0.32.0", "mlx-lm": "0.31.3"])
        try JSONEncoder().encode(manifest).write(to: version.appendingPathComponent("manifest.json"))
        try Data("def load_text(path): raise RuntimeError('fixture')".utf8)
            .write(to: version.appendingPathComponent("adapter.py"))
        try Data("mlx==0.32.0 --hash=sha256:fixture".utf8)
            .write(to: version.appendingPathComponent("requirements.lock"))
        try Data(#"{"current":"1"}"#.utf8).write(to: adapterRoot.appendingPathComponent("active.json"))
        let native = discoveredModel(name: "Bonsai", path: root.appendingPathComponent("model").path,
            format: .mlxSafetensors, architecture: BonsaiNativeLoader.modelType, incompatibilities: [])
        let library = ModelLibrary(rootPaths: [], persistRootPaths: false,
            scanner: CancellableCatalogScanner(initial: [native]), externalEngineLayout: layout)
        await library.scan()
        var probes = 0
        await library.refreshExternalEngine { _ in
            probes += 1
            return .notInstalled
        }
        XCTAssertEqual(probes, 0)
        XCTAssertTrue(library.offersExternalFallback(for: native))
        XCTAssertEqual(library.models, [native])
        XCTAssertTrue(library.models[0].canLoadInChat)
        XCTAssertNil(library.models[0].externalEngine)

        library.requestExternalFallback(for: native.id)
        await library.refreshExternalEngine { _ in
            probes += 1
            return .notInstalled
        }
        XCTAssertGreaterThan(probes, 0,
            "A restored external choice must discover its runtime even in a native-only catalog")
        XCTAssertNil(library.models[0].externalEngine)
    }

    /// Read-only inventory of an explicit model root: which packages this build
    /// can load and, for the rest, exactly what stops them. Opt-in, because it
    /// inspects real external weights.
    func testExternalModelRootInventory() async throws {
        let env = ProcessInfo.processInfo.environment
        guard let root = env["LLMINI_MODEL_ROOT"], let output = env["LLMINI_MODEL_INVENTORY_OUTPUT"] else {
            throw XCTSkip("Explicit read-only model root inspection required")
        }
        let rootURL = URL(fileURLWithPath: root)
        let names = try FileManager.default.contentsOfDirectory(atPath: root)
            .filter { !$0.hasPrefix(".") }.sorted()
        var inventory: [[String: Any]] = []
        for name in names {
            let package = rootURL.appendingPathComponent(name)
            guard (try? package.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true else { continue }
            let inspection = try await ModelPackageProbe.probe(at: package)
            inventory.append([
                "package": name,
                "format": inspection.format.rawValue,
                "architecture": inspection.architecture ?? "",
                "loadable": inspection.isLoadable,
                "reasons": inspection.incompatibilities.compactMap(\.errorDescription),
                "tools": inspection.capabilities.toolCalling.rawValue,
                "images": inspection.capabilities.visionInput.rawValue,
                "video": inspection.capabilities.videoInput.rawValue,
                "audio": inspection.capabilities.audioInput.rawValue,
                "nativeModes": ModelUsagePresentation(model: DiscoveredModel(inspection: inspection)).modes.map(\.title),
            ])
        }
        let data = try JSONSerialization.data(withJSONObject: inventory, options: [.prettyPrinted, .sortedKeys])
        try data.write(to: URL(fileURLWithPath: output).appendingPathComponent("model-inventory.json"))
        XCTAssertFalse(inventory.isEmpty)
    }

    func testExternalUnavailableModelDiagnostics() async throws {
        let env = ProcessInfo.processInfo.environment
        guard let root = env["LLMINI_UNAVAILABLE_MODEL_ROOT"],
              let output = env["LLMINI_MODEL_PICKER_RENDER_OUTPUT"] else {
            throw XCTSkip("Explicit read-only model package inspection required")
        }
        let expected: [(String, String)] = [
            ("AuK-Base-MLX", "auk-base"),
            ("K2-Horizon-MoVA-36B-A4B-MLX-4bit", "k2_horizon_mova")
        ]
        var findings: [[String: Any]] = []
        for (name, architecture) in expected {
            let package = URL(fileURLWithPath: root).appendingPathComponent(name)
            let inspection = try await ModelPackageProbe.probe(at: package)
            XCTAssertFalse(inspection.isLoadable, name)
            XCTAssertEqual(inspection.architecture, architecture, name)
            switch name {
            case "AuK-Base-MLX":
                XCTAssertEqual(inspection.incompatibilities, [.notALanguageModel])
            case "K2-Horizon-MoVA-36B-A4B-MLX-4bit":
                XCTAssertEqual(inspection.incompatibilities, [.requiresCustomModelCode("k2_horizon_mova_mlx.py")])
            default:
                XCTFail("Unexpected unavailable model fixture: \(name)")
            }
            findings.append(["package": name, "architecture": architecture, "loadable": inspection.isLoadable,
                             "reasons": inspection.incompatibilities.compactMap(\.errorDescription),
                             "physicalInferenceTested": false])
        }
        let data = try JSONSerialization.data(withJSONObject: findings, options: [.prettyPrinted, .sortedKeys])
        try data.write(to: URL(fileURLWithPath: output).appendingPathComponent("model-diagnostics.json"),
                       options: .withoutOverwriting)
    }

    func testGGUFAlternativeIsOfferedOnlyForArchitectureAndLoaderRefusals() {
        func model(_ reasons: [ModelIncompatibilityReason], format: ModelPackageFormat = .mlxSafetensors) -> DiscoveredModel {
            discoveredModel(name: "fixture", path: "/fixture/model", format: format,
                            architecture: "fixture", incompatibilities: reasons)
        }
        XCTAssertTrue(model([.unsupportedArchitecture("fixture")]).suggestsGGUFAlternative)
        XCTAssertTrue(model([.requiresCustomModelCode("model.py")]).suggestsGGUFAlternative)
        XCTAssertFalse(model([.notALanguageModel]).suggestsGGUFAlternative,
                       "A speech or diffusion package has no chat GGUF to point at")
        XCTAssertFalse(model([.missingRuntimeMetadata("tokenizer.json")]).suggestsGGUFAlternative)
        XCTAssertFalse(model([]).suggestsGGUFAlternative, "A loadable package needs no alternative")
        XCTAssertFalse(model([.unsupportedArchitecture("fixture")], format: .gguf).suggestsGGUFAlternative,
                       "A GGUF package is already on that lane")
    }

    /// Twice the button was added to a surface the owner does not use. This
    /// renders the actual row and measures it: with the engine offered the row
    /// must grow, which no amount of reasoning about the code can fake.
    @MainActor
    func testPickerRowRendersTheEngineButtonOnlyWhereItHelps() throws {
        func height(_ model: DiscoveredModel, offeringEngine: Bool) -> CGFloat {
            let row = ModelPickerRow(model: model, isSelected: false, isUnavailable: false,
                                     select: {}, tryExternalEngine: offeringEngine ? {} : nil)
                .frame(width: 320)
            let host = NSHostingView(rootView: row)
            host.setFrameSize(NSSize(width: 320, height: 600))
            host.layoutSubtreeIfNeeded()
            return host.fittingSize.height
        }
        let customCode = discoveredModel(name: "K2", path: "/fixture/k2", format: .mlxSafetensors,
                                         architecture: "k2_horizon_mova",
                                         incompatibilities: [.requiresCustomModelCode("k2_horizon_mova_mlx.py")])
        let speech = discoveredModel(name: "AuK", path: "/fixture/auk", format: .mlxSafetensors,
                                     architecture: "auk-base", incompatibilities: [.notALanguageModel])
        let loadable = discoveredModel(name: "A1", path: "/fixture/a1", format: .mlxSafetensors,
                                       architecture: "qwen3_5", incompatibilities: [])

        XCTAssertGreaterThan(height(customCode, offeringEngine: true),
                             height(customCode, offeringEngine: false),
                             "a package that needs its own code must offer the engine on its row")
        XCTAssertEqual(height(speech, offeringEngine: true), height(speech, offeringEngine: false),
                       "a speech package has nothing to gain from the engine")
        XCTAssertEqual(height(loadable, offeringEngine: true), height(loadable, offeringEngine: false),
                       "a loadable package needs no way out")
    }

    @MainActor
    func testUnavailablePickerRowsWrapReasonsAtPopoverAndLibraryWidths() throws {
        let models = [
            discoveredModel(name: "Agents-A1-4B", path: "/fixture/available", format: .mlxSafetensors,
                            architecture: "llama", incompatibilities: []),
            discoveredModel(name: "AuK-Base-MLX", path: "/fixture/speech", format: .mlxSafetensors,
                            architecture: "auk-base", incompatibilities: [
                                .notALanguageModel, .missingRuntimeMetadata("tokenizer.json")]),
            discoveredModel(name: "K2-Horizon-MoVA-36B-A4B-MLX-4bit", path: "/fixture/custom", format: .mlxSafetensors,
                            architecture: "k2_horizon_mova", incompatibilities: [.requiresCustomModelCode("k2_horizon_mova_mlx.py")]),
            discoveredModel(name: "Ternary-Bonsai-2-27B-mlx-2bit", path: "/fixture/rotated", format: .mlxSafetensors,
                            architecture: "prism_hadamard_qwen35", incompatibilities: [.requiresDedicatedRuntime("runtime/artifact.py")])
        ]
        var heights: [CGFloat: CGFloat] = [:]
        for width: CGFloat in [302, 498] {
            let rows = VStack(alignment: .leading, spacing: 4) {
                ForEach(models) { model in
                    ModelPickerRow(model: model, isSelected: model.isLoadable, isUnavailable: false) {
                        XCTFail("Measuring the picker must not select or load a model")
                    }
                }
            }
            .padding(14)
            .frame(width: width + 28)
            .background(LLMiniUI.surfaceRaised)
            .environment(\.colorScheme, .dark)
            let controller = NSHostingController(rootView: rows)
            let measured = controller.sizeThatFits(in: NSSize(width: width + 28, height: 1))
            XCTAssertEqual(measured.width, width + 28, accuracy: 1)
            XCTAssertGreaterThan(measured.height, 180, "Reasons must occupy visible wrapped lines")
            XCTAssertLessThan(measured.height, 650)
            heights[width] = measured.height
            if let output = ProcessInfo.processInfo.environment["LLMINI_MODEL_PICKER_RENDER_OUTPUT"] {
                let directory = URL(fileURLWithPath: output, isDirectory: true)
                XCTAssertTrue(directory.path.contains("/.local/verification/"))
                let host = NSHostingView(rootView: rows)
                host.appearance = NSAppearance(named: .darkAqua)
                host.setFrameSize(NSSize(width: width + 28, height: 650))
                host.layoutSubtreeIfNeeded()
                let fitted = host.fittingSize
                XCTAssertEqual(fitted.width, width + 28, accuracy: 1)
                host.setFrameSize(NSSize(width: fitted.width, height: ceil(fitted.height)))
                host.layoutSubtreeIfNeeded()
                let bitmap = try XCTUnwrap(host.bitmapImageRepForCachingDisplay(in: host.bounds))
                host.cacheDisplay(in: host.bounds, to: bitmap)
                let png = try XCTUnwrap(bitmap.representation(using: .png, properties: [:]))
                try png.write(to: directory.appendingPathComponent("picker-\(Int(width)).png"), options: .withoutOverwriting)
            }
        }
        XCTAssertGreaterThan(try XCTUnwrap(heights[302]), try XCTUnwrap(heights[498]),
                             "The narrow popover must grow to preserve diagnostic text")
    }

    func testModelSourceSelectionAcceptsPackageDirectoryOrWeightFile() throws {
        let root = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let weights = root.appendingPathComponent("model.safetensors")
        try Data([0]).write(to: weights)

        XCTAssertEqual(
            try ModelSourceSelection.catalogRoot(for: root).path,
            root.standardizedFileURL.path
        )
        XCTAssertEqual(
            try ModelSourceSelection.catalogRoot(for: weights).path,
            root.standardizedFileURL.path
        )
    }

    func testModelPresentationDistinguishesLoadableSafetensorsAndGGUF() {
        let loadable = discoveredModel(
            name: "Loadable",
            path: "/tmp/llmini-loadable",
            format: .mlxSafetensors,
            architecture: "qwen3",
            incompatibilities: []
        )
        let gguf = discoveredModel(
            name: "Recognized",
            path: "/tmp/llmini-gguf",
            format: .gguf,
            architecture: "llama",
            ggufHeader: GGUFHeaderSummary(
                version: 3,
                tensorCount: 128,
                metadataCount: 16
            ),
            incompatibilities: []
        )
        let invalidGGUF = discoveredModel(
            name: "Broken",
            path: "/tmp/llmini-invalid-gguf",
            format: .gguf,
            architecture: nil,
            incompatibilities: [
                .truncatedGGUFHeader(
                    file: "model.gguf",
                    expectedBytes: 24,
                    actualBytes: 8
                ),
            ]
        )

        XCTAssertTrue(loadable.isLoadable)
        XCTAssertEqual(loadable.formatLabel, "MLX Safetensors")
        XCTAssertEqual(loadable.runtimeLabel, "MLX")
        XCTAssertEqual(loadable.architectureLabel, "qwen3")
        XCTAssertEqual(loadable.formatDetailLabel, "MLX Safetensors · qwen3")
        XCTAssertEqual(loadable.supportLabel, "Eligible to load")

        XCTAssertTrue(gguf.isLoadable)
        XCTAssertEqual(gguf.formatLabel, "GGUF v3")
        XCTAssertEqual(gguf.runtimeLabel, "GGUF")
        XCTAssertEqual(gguf.architectureLabel, "llama")
        XCTAssertEqual(gguf.formatDetailLabel, "GGUF v3 · llama")
        XCTAssertEqual(
            gguf.ggufHeaderLabel,
            "Header declares 128 tensors · 16 metadata entries"
        )
        XCTAssertEqual(gguf.supportLabel, "Text via llama.cpp")
        XCTAssertTrue(gguf.incompatibilityDescription.isEmpty)
        XCTAssertEqual(invalidGGUF.supportLabel, "Incompatible GGUF")
        XCTAssertTrue(
            invalidGGUF.incompatibilityDescription.contains("truncated")
        )
    }

    func testUnknownModelPresentationHasAnExactFallbackReason() {
        let unknown = discoveredModel(
            name: "Unknown",
            path: "/tmp/llmini-unknown",
            format: .unknown,
            architecture: nil,
            incompatibilities: []
        )

        XCTAssertFalse(unknown.isLoadable)
        XCTAssertEqual(unknown.formatLabel, "Unknown format")
        XCTAssertEqual(unknown.architectureLabel, "Architecture unknown")
        XCTAssertEqual(
            unknown.formatDetailLabel,
            "Unknown format · Architecture unknown"
        )
        XCTAssertNil(unknown.ggufHeaderLabel)
        XCTAssertEqual(unknown.supportLabel, "Incompatible")
        XCTAssertEqual(
            unknown.incompatibilityDescription,
            "The model format is not supported by the pinned MLX Swift runtime."
        )
    }

    func testCatalogPublishesGGUFAndInvalidModelEntries() async throws {
        let root = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let ggufPackage = root.appendingPathComponent("GGUFModel", isDirectory: true)
        let invalidPackage = root.appendingPathComponent("InvalidModel", isDirectory: true)
        try FileManager.default.createDirectory(
            at: ggufPackage,
            withIntermediateDirectories: true
        )
        try FileManager.default.createDirectory(
            at: invalidPackage,
            withIntermediateDirectories: true
        )
        try writeMinimalGGUF(
            to: ggufPackage.appendingPathComponent("model.gguf")
        )
        try Data().write(
            to: invalidPackage.appendingPathComponent("model.safetensors")
        )

        let snapshot = try await FileSystemModelCatalogScanner().scan(roots: [root])

        XCTAssertEqual(snapshot.models.map(\.name), ["GGUFModel", "InvalidModel"])
        let gguf = try XCTUnwrap(snapshot.models.first { $0.packageFormat == .gguf })
        XCTAssertTrue(gguf.isLoadable)
        XCTAssertEqual(gguf.supportLabel, "Text via llama.cpp")
        XCTAssertEqual(gguf.formatLabel, "GGUF v3")
        XCTAssertEqual(
            gguf.formatDetailLabel,
            "GGUF v3 · Architecture unknown"
        )
        XCTAssertEqual(
            gguf.ggufHeaderLabel,
            "Header declares 1 tensor · 1 metadata entry"
        )
        XCTAssertTrue(gguf.incompatibilityDescription.isEmpty)

        let invalid = try XCTUnwrap(
            snapshot.models.first { $0.packageFormat == .mlxSafetensors }
        )
        XCTAssertFalse(invalid.isLoadable)
        XCTAssertEqual(invalid.supportLabel, "Incompatible")
        XCTAssertFalse(invalid.incompatibilityDescription.isEmpty)
    }

    @MainActor
    func testCanonicalRootsDeduplicateSymlinkAliasesAndSkipCycles() async throws {
        let root = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let modelsRoot = root.appendingPathComponent("models", isDirectory: true)
        let package = modelsRoot.appendingPathComponent("Qwen", isDirectory: true)
        try FileManager.default.createDirectory(at: package, withIntermediateDirectories: true)
        try writeValidPackage(at: package)

        let rootAlias = root.appendingPathComponent("models-alias", isDirectory: true)
        try FileManager.default.createSymbolicLink(
            at: rootAlias,
            withDestinationURL: modelsRoot
        )
        try FileManager.default.createSymbolicLink(
            at: modelsRoot.appendingPathComponent("cycle", isDirectory: true),
            withDestinationURL: modelsRoot
        )
        let before = try snapshot(of: root)

        let library = ModelLibrary(
            rootPaths: [modelsRoot.path, rootAlias.path],
            persistRootPaths: false
        )
        await library.scan()

        XCTAssertEqual(library.models.count, 1)
        XCTAssertEqual(library.models.first?.id, package.resolvingSymlinksInPath().path)
        XCTAssertNil(library.scanError)
        XCTAssertFalse(library.isScanning)
        XCTAssertEqual(try snapshot(of: root), before)
    }

    func testRetargetedConfiguredRootFailsClosedBeforePublishingSnapshot() async throws {
        let root = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let firstRoot = root.appendingPathComponent("first", isDirectory: true)
        let secondRoot = root.appendingPathComponent("second", isDirectory: true)
        try FileManager.default.createDirectory(at: firstRoot, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: secondRoot, withIntermediateDirectories: true)
        let firstPackage = firstRoot.appendingPathComponent("FirstModel", isDirectory: true)
        let secondPackage = secondRoot.appendingPathComponent("SecondModel", isDirectory: true)
        try FileManager.default.createDirectory(
            at: firstPackage,
            withIntermediateDirectories: true
        )
        try FileManager.default.createDirectory(
            at: secondPackage,
            withIntermediateDirectories: true
        )
        try writeValidPackage(at: firstPackage)
        try writeValidPackage(at: secondPackage)

        let rootAlias = root.appendingPathComponent("models", isDirectory: true)
        try FileManager.default.createSymbolicLink(
            at: rootAlias,
            withDestinationURL: firstRoot
        )
        let scanner = FileSystemModelCatalogScanner(rootObservationHook: { observedRoot in
            guard observedRoot.standardizedFileURL.path
                    == rootAlias.standardizedFileURL.path
            else { return }
            try FileManager.default.removeItem(at: rootAlias)
            try FileManager.default.createSymbolicLink(
                at: rootAlias,
                withDestinationURL: secondRoot
            )
        })

        do {
            _ = try await scanner.scan(roots: [rootAlias])
            XCTFail("A retargeted configured root must not publish a snapshot")
        } catch let error as ModelCatalogScanError {
            XCTAssertEqual(error, .rootIdentityChanged)
        } catch {
            XCTFail("Unexpected error: \(error)")
        }
        XCTAssertEqual(
            rootAlias.resolvingSymlinksInPath().path,
            secondRoot.resolvingSymlinksInPath().path
        )
    }

    @MainActor
    func testCancelledScanPreservesPreviousCatalog() async {
        let previous = stubModel(name: "Previous", path: "/tmp/llmini-previous")
        let scanner = CancellableCatalogScanner(initial: [previous])
        let library = ModelLibrary(
            rootPaths: ["/tmp"],
            persistRootPaths: false,
            scanner: scanner
        )
        await library.scan()
        XCTAssertEqual(library.models, [previous])

        let scan = Task { await library.scan() }
        let secondScanStarted = await waitUntil { await scanner.callCount == 2 }
        guard secondScanStarted else {
            scan.cancel()
            await scan.value
            XCTFail("The replacement scan did not start")
            return
        }
        scan.cancel()
        await scan.value

        XCTAssertEqual(library.models, [previous])
        XCTAssertNil(library.scanError)
        XCTAssertFalse(library.isScanning)
        let activeCalls = await scanner.activeCalls
        XCTAssertEqual(activeCalls, 0)
    }

    @MainActor
    func testSupersededScanCannotPublishStaleResultOrClearNewSpinner() async {
        let scanner = ControlledCatalogScanner()
        let library = ModelLibrary(
            rootPaths: ["/tmp/old"],
            persistRootPaths: false,
            scanner: scanner
        )
        let old = stubModel(name: "Old", path: "/tmp/old-model")
        let fresh = stubModel(name: "Fresh", path: "/tmp/fresh-model")

        let first = Task { await library.scan() }
        let firstScanStarted = await waitUntil { await scanner.callCount == 1 }
        guard firstScanStarted else {
            first.cancel()
            await scanner.cancelAll()
            await first.value
            XCTFail("The first scan did not start")
            return
        }

        library.rootPaths = ["/tmp/new"]
        let second = Task { await library.scan() }
        for _ in 0..<100 { await Task.yield() }
        let callsBeforeRelease = await scanner.callCount
        let maximumActiveBeforeRelease = await scanner.maximumActiveCalls
        XCTAssertEqual(callsBeforeRelease, 1)
        XCTAssertEqual(maximumActiveBeforeRelease, 1)

        let finishedFirst = await scanner.finish(call: 1, models: [old])
        XCTAssertTrue(finishedFirst)
        let replacementScanStarted = await waitUntil { await scanner.callCount == 2 }
        guard replacementScanStarted else {
            first.cancel()
            second.cancel()
            await scanner.cancelAll()
            await first.value
            await second.value
            XCTFail("The replacement scan did not start")
            return
        }

        XCTAssertTrue(library.isScanning)
        XCTAssertEqual(library.models, [])

        let finishedSecond = await scanner.finish(call: 2, models: [fresh])
        XCTAssertTrue(finishedSecond)
        await second.value
        await first.value

        XCTAssertEqual(library.models, [fresh])
        let maximumActiveCalls = await scanner.maximumActiveCalls
        XCTAssertEqual(maximumActiveCalls, 1)
        XCTAssertFalse(library.isScanning)
        XCTAssertNil(library.scanError)
    }

    func testPackageHonorsPerDirectoryEntryLimit() async throws {
        let root = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        try writeValidPackage(at: root)
        let scanner = FileSystemModelCatalogScanner(
            limits: ModelCatalogLimits(
                maximumRoots: 2,
                maximumDepth: 1,
                maximumDirectories: 10,
                maximumEntries: 10,
                maximumEntriesPerDirectory: 1,
                maximumModels: 10
            )
        )

        do {
            _ = try await scanner.scan(roots: [root])
            XCTFail("Expected the per-directory entry limit to fail closed")
        } catch let error as ModelCatalogScanError {
            XCTAssertEqual(error, .tooManyEntriesInDirectory(limit: 1))
        }
    }

    func testOverlappingExplicitRootCanRevisitWithLargerDepthBudget() async throws {
        let root = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        var nestedRoot = root
        for component in ["a", "b", "c", "d"] {
            nestedRoot.appendPathComponent(component, isDirectory: true)
        }
        let package = nestedRoot
            .appendingPathComponent("below", isDirectory: true)
            .appendingPathComponent("model", isDirectory: true)
        try FileManager.default.createDirectory(at: package, withIntermediateDirectories: true)
        try writeValidPackage(at: package)

        let snapshot = try await FileSystemModelCatalogScanner().scan(
            roots: [root, nestedRoot]
        )

        XCTAssertEqual(snapshot.models.map(\.id), [package.path])
    }

    func testUnrelatedConfigDirectoryDoesNotHideNestedModel() async throws {
        let root = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let applicationFolder = root.appendingPathComponent("sample-app", isDirectory: true)
        let package = applicationFolder
            .appendingPathComponent("artifacts", isDirectory: true)
            .appendingPathComponent("Qwen", isDirectory: true)
        try FileManager.default.createDirectory(at: package, withIntermediateDirectories: true)
        try Data(#"{"name":"sample-app","version":1}"#.utf8).write(
            to: applicationFolder.appendingPathComponent("config.json")
        )
        try writeValidPackage(at: package)

        let snapshot = try await FileSystemModelCatalogScanner().scan(roots: [root])

        XCTAssertEqual(snapshot.models.map(\.id), [package.path])
    }

    func testScannerRejectsTooManyRootsBeforeTraversal() async {
        let scanner = FileSystemModelCatalogScanner(
            limits: ModelCatalogLimits(
                maximumRoots: 1,
                maximumDepth: 1,
                maximumDirectories: 10,
                maximumEntries: 10,
                maximumEntriesPerDirectory: 10,
                maximumModels: 10
            )
        )

        do {
            _ = try await scanner.scan(roots: [
                URL(fileURLWithPath: "/tmp/one"),
                URL(fileURLWithPath: "/tmp/two"),
            ])
            XCTFail("Expected the root limit to fail closed")
        } catch let error as ModelCatalogScanError {
            XCTAssertEqual(error, .tooManyRoots(limit: 1))
        } catch {
            XCTFail("Unexpected error: \(error)")
        }
    }

    private func makeTemporaryDirectory() throws -> URL {
        let url = TestFixtureDirectory.root
            .appendingPathComponent("llmini-library-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    private func writeValidPackage(at directory: URL) throws {
        try Data(
            """
            {
              "model_type": "qwen3",
              "hidden_size": 1024,
              "num_hidden_layers": 28,
              "intermediate_size": 3072,
              "num_attention_heads": 16,
              "rms_norm_eps": 0.000001,
              "vocab_size": 151936,
              "num_key_value_heads": 8,
              "head_dim": 128,
              "max_position_embeddings": 8192
            }
            """.utf8
        )
            .write(to: directory.appendingPathComponent("config.json"))

        let headerObject: [String: Any] = [
            "model.embed_tokens.weight": [
                "dtype": "F32",
                "shape": [1],
                "data_offsets": [0, 4],
            ],
        ]
        var header = try JSONSerialization.data(
            withJSONObject: headerObject,
            options: [.sortedKeys]
        )
        while header.count % 8 != 0 { header.append(0x20) }

        let length = UInt64(header.count)
        var data = Data((0..<8).map { offset in
            UInt8(truncatingIfNeeded: length >> UInt64(offset * 8))
        })
        data.append(header)
        data.append(Data(repeating: 0, count: 4))
        try data.write(to: directory.appendingPathComponent("model.safetensors"))

        let tokenizer = #"{"version":"1.0","model":{"type":"BPE","vocab":{"a":0},"merges":[]}}"#
        try Data(tokenizer.utf8).write(
            to: directory.appendingPathComponent("tokenizer.json")
        )
        try Data(#"{"tokenizer_class":"PreTrainedTokenizerFast"}"#.utf8).write(
            to: directory.appendingPathComponent("tokenizer_config.json")
        )
    }

    private func writeMinimalGGUF(to url: URL) throws {
        var data = Data([0x47, 0x47, 0x55, 0x46])
        data.append(contentsOf: [0x03, 0x00, 0x00, 0x00])
        data.append(contentsOf: [0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00])
        data.append(contentsOf: [0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00])
        try data.write(to: url)
    }

    private func discoveredModel(
        name: String,
        path: String,
        format: ModelPackageFormat,
        architecture: String?,
        ggufHeader: GGUFHeaderSummary? = nil,
        capabilities: ModelCapabilities = .unknown,
        sizeBytes: Int64 = 1,
        incompatibilities: [ModelIncompatibilityReason]
    ) -> DiscoveredModel {
        let inspection = ModelPackageInspection(
            canonicalURL: URL(fileURLWithPath: path, isDirectory: true),
            format: format,
            architecture: architecture,
            kind: .llm,
            capabilities: capabilities,
            weightLayout: format == .gguf
                ? .gguf(["model.gguf"])
                : .single("model.safetensors"),
            ggufHeader: ggufHeader,
            sizeBytes: sizeBytes,
            incompatibilities: incompatibilities,
            preOpensThinking: false,
            directEntryCount: 1,
            isModelPackage: true
        )
        return DiscoveredModel(name: name, inspection: inspection)
    }

    private func stubModel(name: String, path: String) -> DiscoveredModel {
        discoveredModel(
            name: name,
            path: path,
            format: .mlxSafetensors,
            architecture: "test",
            incompatibilities: []
        )
    }

    @MainActor private func waitUntil(
        iterations: Int = 2_000,
        condition: @escaping @MainActor () async -> Bool
    ) async -> Bool {
        for _ in 0..<iterations {
            if await condition() { return true }
            try? await Task.sleep(nanoseconds: 1_000_000)
        }
        return false
    }

    private struct SnapshotEntry: Equatable {
        let type: FileAttributeType
        let size: UInt64
        let permissions: UInt16
        let modificationDate: Date?
        let data: Data?
        let symbolicLinkDestination: String?
    }

    private func snapshot(of root: URL) throws -> [String: SnapshotEntry] {
        guard let enumerator = FileManager.default.enumerator(
            at: root,
            includingPropertiesForKeys: [.isSymbolicLinkKey],
            options: []
        ) else { return [:] }

        var result: [String: SnapshotEntry] = [:]
        while let url = enumerator.nextObject() as? URL {
            let attributes = try FileManager.default.attributesOfItem(atPath: url.path)
            let type = attributes[.type] as? FileAttributeType ?? .typeUnknown
            let relative = url.pathComponents.dropFirst(root.pathComponents.count).joined(
                separator: "/"
            )
            let destination: String?
            if type == .typeSymbolicLink {
                destination = try FileManager.default.destinationOfSymbolicLink(atPath: url.path)
                enumerator.skipDescendants()
            } else {
                destination = nil
            }
            result[relative] = SnapshotEntry(
                type: type,
                size: (attributes[.size] as? NSNumber)?.uint64Value ?? 0,
                permissions: (attributes[.posixPermissions] as? NSNumber)?.uint16Value ?? 0,
                modificationDate: attributes[.modificationDate] as? Date,
                data: type == .typeRegular ? try Data(contentsOf: url) : nil,
                symbolicLinkDestination: destination
            )
        }
        return result
    }
}

private actor CancellableCatalogScanner: ModelCatalogScanning {
    private let initial: [DiscoveredModel]
    private(set) var callCount = 0
    private(set) var activeCalls = 0

    init(initial: [DiscoveredModel]) {
        self.initial = initial
    }

    func scan(roots: [URL]) async throws -> ModelCatalogSnapshot {
        callCount += 1
        activeCalls += 1
        defer { activeCalls -= 1 }
        if callCount == 1 {
            return ModelCatalogSnapshot(models: initial)
        }
        try await Task.sleep(nanoseconds: 1_000_000_000)
        return ModelCatalogSnapshot(models: [])
    }
}

private actor ControlledCatalogScanner: ModelCatalogScanning {
    private var continuations: [Int: CheckedContinuation<ModelCatalogSnapshot, Error>] = [:]
    private(set) var callCount = 0
    private(set) var activeCalls = 0
    private(set) var maximumActiveCalls = 0
    private var isClosed = false

    func scan(roots: [URL]) async throws -> ModelCatalogSnapshot {
        guard !isClosed else { throw CancellationError() }
        callCount += 1
        activeCalls += 1
        maximumActiveCalls = max(maximumActiveCalls, activeCalls)
        defer { activeCalls -= 1 }
        let call = callCount
        return try await withCheckedThrowingContinuation { continuation in
            continuations[call] = continuation
        }
    }

    func finish(call: Int, models: [DiscoveredModel]) -> Bool {
        guard let continuation = continuations.removeValue(forKey: call) else {
            return false
        }
        continuation.resume(
            returning: ModelCatalogSnapshot(models: models)
        )
        return true
    }

    func cancelAll() {
        isClosed = true
        let pending = Array(continuations.values)
        continuations.removeAll()
        for continuation in pending {
            continuation.resume(throwing: CancellationError())
        }
    }
}


private actor RootRecordingCatalogScanner: ModelCatalogScanning {
    private(set) var roots: [URL] = []
    func scan(roots: [URL]) async throws -> ModelCatalogSnapshot {
        self.roots = roots
        return ModelCatalogSnapshot(models: [])
    }
}
