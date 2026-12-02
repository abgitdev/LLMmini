import AppKit
import Foundation
import Observation
import SwiftData
import SwiftUI
import XCTest
@testable import LLMini

/// Opt-in native library checks, separate from physical-model/composer evidence.
/// The operator opens the owned HTML in Safari, allows Safari with the ordinary
/// Computer control, then starts the declared sequence. No model is loaded.
final class SafariComputerAppAcceptanceTests: XCTestCase {
    override class func setUp() {
        super.setUp()
        TestProcessRegistry.shared.install()
    }

    @MainActor
    func testNativeSafariAddressBarNavigationUsingReadyBackend() async throws {
        try await verify(.addressBar)
    }

    @MainActor
    func testNativeSafariEmptyFieldTypingUsingReadyBackend() async throws {
        try await verify(.emptyField)
    }

    @MainActor
    func testRealComposerLoadsSelectedQwenAndNavigatesOwnedSafariPage() async throws {
        let environment = ProcessInfo.processInfo.environment
        guard environment["LLMINI_SAFARI_COMPOSER_ACCEPTANCE"] == "1" else {
            throw XCTSkip("Explicit owned-page Safari composer acceptance opt-in required")
        }
        guard environment["LLMINI_TEST_HOST"] == "1",
              environment["LLMINI_MATRIX_EXCLUSIVE_HOST"] == "1",
              let evidencePath = environment["LLMINI_COMPUTER_EVIDENCE_ROOT"],
              let modelPath = environment["LLMINI_COMPUTER_MODEL_PATH"], modelPath.hasPrefix("/") else {
            throw Failure("exclusive-isolated-host-exact-model-and-evidence-required")
        }
        let identifier: UUID
        if let raw = environment["LLMINI_SAFARI_NATIVE_RUN_ID"] {
            guard let value = UUID(uuidString: raw) else { throw Failure("invalid-run-id") }
            identifier = value
        } else { identifier = UUID() }
        executionTimeAllowance = 2100
        let harness = try Harness(scenario: .composer, identifier: identifier,
                                  evidence: Self.ownedEvidence(evidencePath))
        var failure: Error?
        do { try await harness.observeComposer(modelPath: modelPath) }
        catch { failure = error }
        await harness.cleanup()
        try harness.finish(failure: failure)
        if let failure { throw failure }
    }

    private enum Scenario: String {
        case addressBar = "address-bar"
        case emptyField = "empty-field"
        case composer = "composer"
    }

    private struct Failure: Error, CustomStringConvertible {
        let description: String
        init(_ code: String) { description = code }
    }

    @MainActor
    private func verify(_ scenario: Scenario) async throws {
        let environment = ProcessInfo.processInfo.environment
        guard environment["LLMINI_SAFARI_NATIVE_ACCEPTANCE"] == "1" else {
            throw XCTSkip("Explicit owned-page Safari native acceptance opt-in required")
        }
        guard environment["LLMINI_TEST_HOST"] == "1",
              environment["LLMINI_MATRIX_EXCLUSIVE_HOST"] == "1",
              let evidencePath = environment["LLMINI_COMPUTER_EVIDENCE_ROOT"] else {
            throw Failure("exclusive-isolated-host-and-evidence-required")
        }
        let evidence = try Self.ownedEvidence(evidencePath)
        let identifier: UUID
        if let raw = environment["LLMINI_SAFARI_NATIVE_RUN_ID"] {
            guard let value = UUID(uuidString: raw) else { throw Failure("invalid-run-id") }
            identifier = value
        } else { identifier = UUID() }
        executionTimeAllowance = 600
        let harness = try Harness(scenario: scenario, identifier: identifier, evidence: evidence)
        var failure: Error?
        do {
            try harness.present()
            try await harness.waitForOperator()
            try await harness.run()
        } catch { failure = error }
        await harness.cleanup()
        try harness.finish(failure: failure)
        if let failure { throw failure }
    }

    @MainActor @Observable
    final class Presentation {
        var phase = "awaiting-operator"
        var continueRequested = false
        var stopRequested = false
    }

    @MainActor
    private struct Panel: View {
        let thread: ChatThread
        let state: Presentation
        let startURL: URL
        let runtime: RuntimeCoordinator

        var body: some View {
            VStack(alignment: .leading, spacing: 18) {
                Text("Safari native acceptance").font(.title2)
                Text("Open this owned local page in a separate Safari window. Keep that window selected in Safari. Do not use an existing document or other browser tab.")
                Text(startURL.absoluteString).font(.system(.caption, design: .monospaced))
                    .textSelection(.enabled)
                TaskAccessControl(thread: thread).frame(width: 160)
                Text("Allow Safari with Computer, then Continue verification. The test uses only the ready native backend; it does not load a model.")
                Text(state.phase).font(.headline).accessibilityIdentifier("safari.acceptance.phase")
                HStack {
                    Button("Continue verification") { state.continueRequested = true }
                        .disabled(state.continueRequested || state.stopRequested)
                        .accessibilityIdentifier("safari.acceptance.continue")
                    Button("Stop verification") {
                        state.stopRequested = true
                        if let run = runtime.runSupervisor.currentRunID { _ = runtime.cancel(runID: run) }
                    }
                    .accessibilityIdentifier("safari.acceptance.stop")
                }
            }
            .padding(24).frame(width: 640)
            .environment(runtime)
        }
    }

    @MainActor
    private final class Harness {
        let scenario: Scenario
        let state = Presentation()
        let store: ChatStore
        let thread: ChatThread
        let engine: LLMEngine
        let runtime: RuntimeCoordinator
        let artifacts: URL
        let pageA: URL
        let pageB: URL
        let markerA: String
        let markerB: String
        let fieldMarker: String
        let typedMarker: String
        let statusURL: URL
        let receiptURL: URL
        let startedAt = Date()
        let deadline = ContinuousClock.now.advanced(by: .seconds(420))
        var window: NSWindow?
        var operations: [[String: Any]] = []
        var milestones: [[String: Any]] = []
        var verifiedNavigation = false
        var verifiedEmptyFocus = false
        var verifiedTypedValue = false
        var verifiedComposer = false
        var composerLoadObserved = false
        var composerLibrary: ModelLibrary?
        var composerController: ChatController?
        var composerEvidence: [String: Any] = [:]
        var cleanupJoined = false
        var frozenGrant: ComputerAppAccess?
        var nativeFailure: Failure?
        var nativeFailurePhase: String?

        private static let composerLinkLabel = "OPEN-OWNED-PAGE-B"

        var startURL: URL { scenario == .emptyField ? pageB : pageA }
        var composerPrompt: String {
            "В открытой странице Safari нажми ссылку «\(Self.composerLinkLabel)» "
                + "и сообщи проверочный код открывшейся страницы."
        }

        init(scenario: Scenario, identifier: UUID, evidence: URL) throws {
            self.scenario = scenario
            let nonce = identifier.uuidString.lowercased()
            let basename = "native-safari-\(scenario.rawValue)-\(nonce)"
            statusURL = evidence.appendingPathComponent("\(basename)-status.json")
            receiptURL = evidence.appendingPathComponent("\(basename)-receipt.json")
            artifacts = evidence.appendingPathComponent("\(basename)-fixtures", isDirectory: true)
            guard !FileManager.default.fileExists(atPath: statusURL.path),
                  !FileManager.default.fileExists(atPath: receiptURL.path),
                  !FileManager.default.fileExists(atPath: artifacts.path) else {
                throw Failure("fresh-run-id-required")
            }
            try FileManager.default.createDirectory(at: artifacts, withIntermediateDirectories: false)
            // The ready backend bounds an individual AX value to 160 characters.
            // Keep owned URLs fully observable; evidence/cache paths stay separate.
            let repository = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
                .deletingLastPathComponent().resolvingSymlinksInPath()
            let fixtureParent = repository.appendingPathComponent(".local/fixtures/safari181", isDirectory: true)
            guard fixtureParent.standardizedFileURL == fixtureParent.resolvingSymlinksInPath() else {
                throw Failure("owned-fixture-parent-must-not-be-symlinked")
            }
            try FileManager.default.createDirectory(at: fixtureParent, withIntermediateDirectories: true)
            let pageDirectory = fixtureParent.appendingPathComponent(UUID().uuidString.lowercased(), isDirectory: true)
            guard !FileManager.default.fileExists(atPath: pageDirectory.path) else {
                throw Failure("fresh-page-fixture-directory-required")
            }
            try FileManager.default.createDirectory(at: pageDirectory, withIntermediateDirectories: false)
            pageA = pageDirectory.appendingPathComponent("a.html")
            pageB = pageDirectory.appendingPathComponent("b.html")
            guard pageA.absoluteString.count < 160, pageB.absoluteString.count < 160 else {
                throw Failure("owned-page-url-exceeds-native-value-budget")
            }
            markerA = "SAFARI-PAGE-A-\(nonce)"
            // The answer is intentionally independent of every URL/prompt nonce.
            markerB = "SAFARI-PAGE-B-\(UUID().uuidString.lowercased())"
            fieldMarker = "SAFARI-EMPTY-FIELD-\(nonce)"
            typedMarker = "SAFARI-TYPED-\(UUID().uuidString.lowercased())"
            try Self.html(marker: markerA, inputLabel: nil, linkHref: pageB.lastPathComponent,
                          linkLabel: Self.composerLinkLabel)
                .write(to: pageA, atomically: false, encoding: .utf8)
            try Self.html(marker: markerB, inputLabel: fieldMarker, linkHref: nil, linkLabel: nil)
                .write(to: pageB, atomically: false, encoding: .utf8)
            store = try ChatStore(unavailableReason: "Explicit isolated RAM-only Safari native acceptance")
            thread = try store.createThread(mode: .temporary)
            thread.title = "Safari native acceptance"
            thread.agentMode = false
            thread.projectContextEnabled = false
            thread.projectPath = nil
            thread.projectBookmarkData = nil
            thread.councilEnabled = false
            thread.agentInstructionsEnabled = false
            thread.userMemoryEnabled = false
            thread.projectMemoryEnabled = false
            thread.kvCacheMode = .off
            thread.reasoningStrength = .medium
            thread.maxTokens = 1536
            thread.automaticLongTaskContinuation = false
            guard let context = thread.modelContext,
                  context.container.configurations.allSatisfy(\.isStoredInMemoryOnly) else {
                throw Failure("ram-store-required")
            }
            engine = LLMEngine()
            runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor(),
                                         memoryStore: PersistentMemoryStore())
        }

        func observeComposer(modelPath: String) async throws {
            let inspection = try await engine._preflightPackageForTesting(at: URL(fileURLWithPath: modelPath))
            guard inspection.canonicalURL.lastPathComponent == "Qwen3.8-27B-4bit",
                  inspection.format == .mlxSafetensors, inspection.isLoadable,
                  inspection.capabilities.toolCalling == .declared,
                  inspection.capabilities.visionInput == .declared else {
                throw Failure("exact-local-qwen-vision-tool-package-required")
            }
            let model = DiscoveredModel(inspection: inspection)
            let catalog = ModelLibrary(rootPaths: [], persistRootPaths: false, scanner: Catalog(model: model))
            composerLibrary = catalog
            await catalog.scan()
            guard catalog.models == [model], catalog.selectedModel?.id == model.id,
                  !engine.isModelLoaded, runtime.computerApps.access(for: thread.runtimeDescriptor) == nil,
                  engine._generationStreamStartCountForTesting == 0,
                  catalog.composerDraft(for: thread.id).text.isEmpty else {
                throw Failure("composer-start-must-be-unloaded-and-unarmed")
            }
            let controller = ChatController()
            composerController = controller
            let skills = AppSkillLibrary(rootURL: artifacts.appendingPathComponent("skills", isDirectory: true))
            let personas = AppPersonaLibrary(storageRootURL: artifacts.appendingPathComponent("personas", isDirectory: true),
                                            mutationAllowed: { false })
            let content = ContentView(chatController: controller, applicationDelegate: ApplicationDelegate(),
                fixtureSelectedThreads: [thread], fixtureSidebarVisible: true, fixtureRunsIdleMonitor: true)
                .environment(runtime).environment(catalog).environment(store)
                .environment(skills).environment(personas).environment(\.colorScheme, .dark)
                .frame(minWidth: AppWindowLayoutPolicy.minimumWidth, minHeight: AppWindowLayoutPolicy.minimumHeight)
            let host = NSWindow(contentRect: NSRect(x: 70, y: 60, width: 1280, height: 850),
                styleMask: [.titled, .closable, .resizable, .fullSizeContentView], backing: .buffered, defer: false)
            host.title = "LLMmini — real Safari composer acceptance"
            host.isReleasedWhenClosed = false
            host.contentView = NSHostingView(rootView: content)
            window = host
            host.makeKeyAndOrderFront(nil)
            try publish("ready-composer-send", initial: true)
            print("[SafariComposer] STATUS: \(statusURL.path)")
            print("[SafariComposer] RECEIPT: \(receiptURL.path)")
            print("[SafariComposer] First open owned page A in a separate Safari window: \(pageA.absoluteString)")
            print("[SafariComposer] In Computer allow Safari; enter this request into Message and press Return: \(composerPrompt)")
            // A 27B local vision/tool model can spend about two minutes on each
            // fresh Safari observation. Keep the product path bounded while
            // allowing the complete observe/action/reobserve sequence to finish.
            let until = ContinuousClock.now.advanced(by: .seconds(1800))
            var heartbeat = Date()
            while true {
                try Task.checkCancellation()
                guard ContinuousClock.now < until else { throw Failure("composer-acceptance-exceeded-30-minutes") }
                guard window?.isVisible == true else { throw Failure("acceptance-window-not-visible") }
                guard !thread.agentMode, !thread.projectContextEnabled,
                      thread.projectPath == nil, thread.projectBookmarkData == nil,
                      catalog.selectedModel?.id == model.id else {
                    throw Failure("composer-workspace-or-model-choice-changed")
                }
                if let loaded = engine.loadedModel, loaded.id != model.id { throw Failure("unexpected-loaded-model") }
                if let access = runtime.computerApps.access(for: thread.runtimeDescriptor) {
                    guard access.bundleIdentifier == "com.apple.Safari" else { throw Failure("unexpected-app-grant") }
                    if let frozenGrant {
                        guard access == frozenGrant else { throw Failure("safari-grant-changed") }
                    } else { frozenGrant = access }
                } else if frozenGrant != nil { throw Failure("safari-grant-lost") }
                if engine.phase == .loading {
                    guard catalog.isPreparingComposer(for: thread.id), frozenGrant != nil else {
                        throw Failure("load-must-follow-safari-allow-and-real-composer-send")
                    }
                    if !composerLoadObserved {
                        composerLoadObserved = true
                        try publish("composer-loading-selected-qwen")
                    }
                }
                let records = thread.runRecords
                guard records.count <= 1 else { throw Failure("more-than-one-composer-submission") }
                if let record = records.first,
                   [.failed, .cancelled, .pausedResumable, .pausedForContext, .pausedByUser, .interruptedByShutdown].contains(record.status) {
                    throw Failure("composer-run-stopped-\(record.status.rawValue)")
                }
                let idle = !controller.isActive(thread: thread) && runtime.runSupervisor.state == .idle
                    && !runtime.runtimeOperationActive && !catalog.isPreparingComposer(for: thread.id)
                    && engine.phase != .loading
                if idle, records.isEmpty, composerLoadObserved || engine.errorMessage != nil {
                    throw Failure("composer-preparation-ended-without-submission")
                }
                if let record = records.first, record.status == .completed, idle {
                    let users = thread.sortedMessages.filter(\.isUser)
                    guard composerLoadObserved, engine.isModelLoaded,
                          engine._generationStreamStartCountForTesting > 0,
                          users.count == 1, users[0].content.contains(Self.composerLinkLabel),
                          catalog.composerDraft(for: thread.id).text.isEmpty,
                          let saved = record.runtimeState,
                          saved.toolCapabilityManifestStorage?.computerApp?.bundleIdentifier == "com.apple.Safari",
                          saved.toolCapabilityManifestStorage?.workspaceRoot == nil else {
                        throw Failure("real-composer-load-send-and-safari-manifest-not-proven")
                    }
                    let successful = saved.toolHistory.filter {
                        $0.succeeded && $0.error == nil && $0.providerWasInvokedStorage == true
                    }
                    guard let firstObservation = successful.first(where: { $0.toolName == "get_app_state" }),
                          let lastMutation = successful.last(where: { saved.computerOperation(for: $0.toolName) == .mutation }),
                          firstObservation.finishedAt <= lastMutation.startedAt,
                          let receipt = saved.computerObservationReceiptStorage,
                          receipt.call.name == "get_app_state", let result = receipt.result,
                          result.succeeded, result.error == nil, result.providerWasInvokedStorage == true,
                          result.startedAt >= lastMutation.finishedAt, result.callID == receipt.call.id,
                          saved.toolHistory.last(where: { ComputerAppBackend.toolNames.contains($0.toolName) })?.callID == result.callID else {
                        throw Failure("fresh-native-safari-mutation-and-final-observation-not-proven")
                    }
                    let returnedCode = thread.sortedMessages.contains {
                        !$0.isUser && $0.role == "assistant" && $0.content.contains(markerB)
                    }
                    guard returnedCode else { throw Failure("assistant-did-not-return-owned-page-code") }
                    composerEvidence = ["runID": record.id.uuidString, "status": record.status.rawValue,
                        "nativeToolNames": successful.map(\.toolName),
                        "finalFreshObservationCallID": result.callID.uuidString,
                        "assistantReturnedOwnedCode": returnedCode,
                        "ownedPageCode": markerB, "generationStreams": engine._generationStreamStartCountForTesting]
                    verifiedComposer = true
                    try publish("composer-navigation-complete")
                    return
                }
                if Date().timeIntervalSince(heartbeat) >= 5 {
                    try publish(state.phase)
                    heartbeat = Date()
                }
                try await Task.sleep(for: .milliseconds(200))
            }
        }

        private struct Catalog: ModelCatalogScanning {
            let model: DiscoveredModel
            func scan(roots: [URL]) async throws -> ModelCatalogSnapshot { .init(models: [model]) }
        }

        func present() throws {
            let panel = Panel(thread: thread, state: state, startURL: startURL, runtime: runtime)
                .environment(\.colorScheme, .dark)
            let host = NSWindow(contentRect: NSRect(x: 70, y: 70, width: 688, height: 420),
                styleMask: [.titled, .closable], backing: .buffered, defer: false)
            host.title = "LLMmini — Safari native acceptance"
            host.isReleasedWhenClosed = false
            host.contentView = NSHostingView(rootView: panel)
            window = host
            host.makeKeyAndOrderFront(nil)
            try publish("awaiting-operator", initial: true)
            print("[SafariNative] STATUS: \(statusURL.path)")
            print("[SafariNative] RECEIPT: \(receiptURL.path)")
            print("[SafariNative] Open owned Safari page: \(startURL.absoluteString)")
        }

        func waitForOperator() async throws {
            let setupDeadline = ContinuousClock.now.advanced(by: .seconds(240))
            while !state.continueRequested {
                try check()
                guard ContinuousClock.now < setupDeadline else { throw Failure("operator-setup-timeout") }
                try await Task.sleep(for: .milliseconds(200))
            }
            try check()
            guard let grant = runtime.computerApps.access(for: thread.runtimeDescriptor),
                  grant.bundleIdentifier == "com.apple.Safari",
                  runtime.computerApps.permissionState.isReady else {
                throw Failure("explicit-safari-grant-and-live-system-permissions-required")
            }
            frozenGrant = grant
        }

        func run() async throws {
            guard let grant = frozenGrant else { throw Failure("missing-frozen-grant") }
            let handle = try runtime.startRun(operation: { runID in
                do {
                    let backend = try await self.runtime.computerApps.begin(runID: runID, access: grant, thread: self.thread.runtimeDescriptor)
                    switch self.scenario {
                    case .addressBar: try await self.addressBar(backend)
                    case .emptyField: try await self.emptyField(backend)
                    case .composer: throw Failure("composer-must-use-real-message-send")
                    }
                } catch let failure as Failure {
                    // RunSupervisor intentionally returns a categorical outcome.
                    // Preserve only our fixed fixture code, never native payloads.
                    self.nativeFailure = failure
                    self.nativeFailurePhase = self.state.phase
                    try? self.publish("stopped-harness-failure")
                    throw failure
                }
            }, cleanup: { runID, _ in
                await self.runtime.computerApps.finish(runID: runID)
            })
            let outcome = try await runtime.wait(for: handle)
            if let nativeFailure { throw nativeFailure }
            guard outcome == .completed else { throw Failure("native-sequence-\(Self.outcomeCode(outcome))") }
        }

        private func addressBar(_ backend: ComputerAppBackend) async throws {
            let initial = try await call(backend, "get_app_state", phase: "inspect-owned-page-a")
            try requireOwnedPage(initial, marker: markerA)
            _ = try await call(backend, "press_key", fields: ["key": "Cmd+L"], phase: "focus-address-bar")
            let focused = try await call(backend, "get_app_state", phase: "inspect-focused-address-bar")
            try requireOwnedPage(focused, marker: markerA)
            let lines = focused.text.components(separatedBy: .newlines)
            let candidates = lines.filter {
                Self.isEditable($0) && $0.contains("settable") && $0.contains(pageA.absoluteString)
                    && (try? Self.elementIndex($0)) != nil
            }
            guard candidates.count == 1, let line = candidates.first else {
                throw Failure("fresh-address-control-not-uniquely-established")
            }
            let index = try Self.elementIndex(line)
            // The upstream renderer emits selected text instead of its focused
            // summary after Cmd+L. Accept that exact owned-address selection,
            // while always taking the element index from the fresh unique tree.
            let focusedIndex = (try? Self.focusedLine(focused.text)).flatMap { try? Self.elementIndex($0) }
            let ownedAddressSelected = lines.contains {
                $0.hasPrefix("Selected text: [") && $0.contains(pageA.absoluteString)
            }
            guard focusedIndex == index || ownedAddressSelected else {
                throw Failure("fresh-owned-address-focus-not-observed")
            }
            _ = try await call(backend, "set_value", fields: ["element_index": index, "value": pageB.absoluteString],
                               phase: "replace-owned-address")
            _ = try await call(backend, "press_key", fields: ["key": "Return"], phase: "navigate-to-owned-page-b")
            // Navigation is asynchronous. Observations may repeat; the known
            // exact-file confirmation may be accepted once, never retried.
            var confirmedOwnedFile = false
            // Leave one observation after the latest permitted sheet action so
            // a confirmation first seen on attempt five can still be verified.
            for attempt in 1...6 {
                let observed = try await call(backend, "get_app_state", phase: "verify-owned-page-b-\(attempt)")
                if observed.text.contains(markerB) {
                    try requireOwnedPage(observed, marker: markerB)
                    verifiedNavigation = true
                    try publish("owned-page-b-verified")
                    return
                }
                if let confirmationIndex = try ownedFileConfirmationIndex(observed) {
                    guard !confirmedOwnedFile else { throw Failure("owned-file-confirmation-already-attempted") }
                    confirmedOwnedFile = true
                    _ = try await call(backend, "perform_secondary_action",
                        fields: ["element_index": confirmationIndex, "action": "Open Finder item"],
                        phase: "confirm-exact-owned-page-b")
                }
                try await Task.sleep(for: .milliseconds(500))
            }
            throw Failure("owned-navigation-result-not-observed")
        }

        private func ownedFileConfirmationIndex(_ response: ComputerAppResponse) throws -> String? {
            let lines = response.text.components(separatedBy: .newlines)
            guard lines.contains(where: { $0.contains("Confirm the file to load.") || $0.contains("ID: open-panel") }) else {
                return nil
            }
            guard response.text.hasPrefix("App=com.apple.Safari ") else {
                throw Failure("owned-file-confirmation-outside-safari")
            }
            // Indentation and indices come directly from the pinned renderer.
            // Never resolve the selected file from another sheet or window.
            let sheets = lines.indices.filter { offset in
                let line = lines[offset]
                guard let index = try? Self.elementIndex(line) else { return false }
                return line.trimmingCharacters(in: .whitespaces).hasPrefix("\(index) sheet ")
                    && Self.containsExactToken("Description: open", in: line)
                    && Self.containsExactToken("ID: open-panel", in: line)
            }
            guard sheets.count == 1, let sheet = sheets.first else {
                throw Failure("owned-file-confirmation-sheet-not-unique")
            }
            let depth = lines[sheet].prefix(while: { $0 == "\t" }).count
            let end = lines.indices.dropFirst(sheet + 1).first { offset in
                (try? Self.elementIndex(lines[offset])) != nil
                    && lines[offset].prefix(while: { $0 == "\t" }).count <= depth
            } ?? lines.endIndex
            let subtree = lines[(sheet + 1)..<end]
            guard subtree.contains(where: { $0.contains("Confirm the file to load.") }) else {
                throw Failure("owned-file-confirmation-prompt-not-observed")
            }
            let selectedFiles = subtree.filter { line in
                guard Self.isEditable(line), (try? Self.elementIndex(line)) != nil,
                      let start = line.firstIndex(of: "("),
                      let finish = line[start...].firstIndex(of: ")"),
                      let actions = line.range(of: "Secondary Actions: ") else { return false }
                let traits = line[line.index(after: start)..<finish].split(separator: ",")
                    .map { $0.trimmingCharacters(in: .whitespaces) }
                let secondaryActions = line[actions.upperBound...].split(separator: ",")
                    .map { $0.trimmingCharacters(in: .whitespaces) }
                return traits.contains("selected") && traits.contains("settable") && !traits.contains("disabled")
                    && Self.containsExactToken("Value: " + pageB.lastPathComponent, in: line)
                    && Self.containsExactToken(pageB.absoluteString, in: line)
                    && secondaryActions.contains("Open Finder item")
            }
            guard selectedFiles.count == 1, let selected = selectedFiles.first else {
                throw Failure("owned-file-confirmation-selected-exact-b-not-unique")
            }
            return try Self.elementIndex(selected)
        }

        private static func containsExactToken(_ value: String, in line: String) -> Bool {
            guard let range = line.range(of: value) else { return false }
            guard range.upperBound != line.endIndex else { return true }
            let next = line[range.upperBound]
            return next.isWhitespace || next == "," || next == "\"" || next == "]" || next == ")"
        }

        private func emptyField(_ backend: ComputerAppBackend) async throws {
            let initial = try await call(backend, "get_app_state", phase: "inspect-owned-empty-field")
            try requireOwnedPage(initial, marker: markerB)
            let candidates = initial.text.components(separatedBy: .newlines).filter {
                $0.contains(fieldMarker) && Self.isEditable($0) && !$0.hasPrefix("The focused UI element")
            }
            guard candidates.count == 1, let line = candidates.first, !line.contains("Value:") else {
                throw Failure("owned-empty-field-not-uniquely-established")
            }
            _ = try await call(backend, "click", fields: ["element_index": try Self.elementIndex(line)],
                               phase: "focus-owned-empty-field")
            let focused = try await call(backend, "get_app_state", phase: "inspect-owned-field-focus")
            try requireOwnedPage(focused, marker: markerB)
            let focusedLine = try Self.focusedLine(focused.text)
            guard focusedLine.contains(fieldMarker), Self.isEditable(focusedLine),
                  !focusedLine.contains("Value:") else { throw Failure("owned-field-not-focused-and-empty") }
            verifiedEmptyFocus = true
            _ = try await call(backend, "type_text", fields: ["text": typedMarker], phase: "type-into-owned-empty-field")
            let final = try await call(backend, "get_app_state", phase: "verify-owned-typed-field")
            try requireOwnedPage(final, marker: markerB)
            let values = final.text.components(separatedBy: .newlines).filter {
                $0.contains(fieldMarker) && Self.isEditable($0) && !$0.hasPrefix("The focused UI element")
            }
            guard values.count == 1, values[0].contains("Value: " + typedMarker) else {
                throw Failure("owned-typed-value-not-observed")
            }
            verifiedTypedValue = true
            try publish("owned-empty-field-typing-verified")
        }

        private func call(_ backend: ComputerAppBackend, _ name: String,
                          fields: [String: Any] = [:], phase: String) async throws -> ComputerAppResponse {
            try check()
            try publish(phase)
            let began = Date()
            do {
                let request = ComputerAppRequest(name: name,
                    argumentsJSON: try JSONSerialization.data(withJSONObject: fields, options: [.sortedKeys]))
                let response = try await backend.execute(request)
                guard !response.isError else { throw Failure("native-observation-error-result") }
                let windowLine = response.text.components(separatedBy: .newlines)
                    .first(where: { $0.hasPrefix("Window: ") }) ?? ""
                operations.append(["phase": phase, "tool": name, "status": "succeeded",
                    "seconds": Date().timeIntervalSince(began),
                    "imageDimensions": response.images.map { ["width": $0.width, "height": $0.height] },
                    "safariAppObserved": response.text.hasPrefix("App=com.apple.Safari "),
                    "ownedPageAObserved": response.text.contains(markerA),
                    "ownedPageBObserved": response.text.contains(markerB),
                    "windowHasOwnedPageACode": windowLine.contains(markerA),
                    "windowHasOwnedPageBCode": windowLine.contains(markerB)])
                try check()
                return response
            } catch let error as ComputerAppBackendError {
                operations.append(["phase": phase, "tool": name, "status": "failed",
                    "seconds": Date().timeIntervalSince(began), "safeDiagnostic": error.safeDiagnostic.rawValue,
                    "safeDiagnosticMessage": error.safeDiagnosticMessage,
                    "mutationOutcomeUnknown": error.mutationOutcomeUnknown])
                try? publish("stopped-\(error.safeDiagnostic.rawValue)")
                throw Failure(error.mutationOutcomeUnknown ? "unknown-native-effect-no-retry" : "native-operation-refused")
            }
        }

        private func requireOwnedPage(_ response: ComputerAppResponse, marker: String) throws {
            guard response.text.hasPrefix("App=com.apple.Safari "), response.text.contains(marker) else {
                throw Failure("owned-safari-page-not-observed")
            }
        }

        private func check() throws {
            try Task.checkCancellation()
            guard !state.stopRequested else { throw Failure("operator-stopped") }
            guard ContinuousClock.now < deadline else { throw Failure("native-acceptance-deadline") }
            guard window?.isVisible == true else { throw Failure("acceptance-window-not-visible") }
            guard !engine.isModelLoaded, engine._generationStreamStartCountForTesting == 0,
                  !thread.agentMode, !thread.projectContextEnabled,
                  thread.projectPath == nil, thread.projectBookmarkData == nil else {
                throw Failure("unexpected-model-or-workspace-authority")
            }
            if let frozenGrant {
                guard runtime.computerApps.access(for: thread.runtimeDescriptor) == frozenGrant else { throw Failure("safari-grant-changed") }
            }
        }

        private func publish(_ phase: String, initial: Bool = false) throws {
            state.phase = phase
            let milestone: [String: Any] = ["phase": phase, "scenario": scenario.rawValue,
                "elapsedSeconds": Date().timeIntervalSince(startedAt), "startURL": startURL.absoluteString,
                "pageA": pageA.absoluteString, "pageB": pageB.absoluteString,
                "operationCount": operations.count, "appBundleIdentifier": runtime.computerApps.access(for: thread.runtimeDescriptor)?.bundleIdentifier ?? "",
                "composerPrompt": scenario == .composer ? composerPrompt : "",
                "modelLoaded": engine.isModelLoaded, "enginePhase": String(describing: engine.phase),
                "modelStreams": engine._generationStreamStartCountForTesting,
                "isPreparingComposer": composerLibrary?.isPreparingComposer(for: thread.id) ?? false,
                "nativeFailureCode": nativeFailure?.description ?? "",
                "nativeFailurePhase": nativeFailurePhase ?? "",
                "runStatuses": thread.runRecords.map { $0.status.rawValue }]
            milestones.append(milestone)
            try SafariComputerAppAcceptanceTests.write(milestone, to: statusURL, initial: initial)
        }

        func cleanup() async {
            if let controller = composerController { await controller.stopAndWait(using: runtime) }
            if let id = runtime.runSupervisor.currentRunID { _ = runtime.cancel(runID: id) }
            await runtime.computerApps.shutdown()
            try? await runtime.unload()
            cleanupJoined = !runtime.computerApps.isRunning && !engine.isModelLoaded
                && runtime.runSupervisor.state == .idle
            if let window {
                for sheet in window.sheets { window.endSheet(sheet); sheet.orderOut(nil) }
                window.contentView = nil
                window.close()
            }
        }

        func finish(failure: Error?) throws {
            let verified: Bool
            switch scenario {
            case .addressBar: verified = verifiedNavigation
            case .emptyField: verified = verifiedEmptyFocus && verifiedTypedValue
            case .composer: verified = verifiedComposer
            }
            let success = failure == nil && cleanupJoined && verified
            let code = nativeFailure?.description ?? (failure as? Failure)?.description
                ?? (failure == nil ? "" : "harness-operation-failed")
            let receipt: [String: Any] = ["kind": scenario == .composer
                ? "real-ContentView-composer-owned-Safari-local-Qwen" : "owned-Safari-ready-native-backend-no-model",
                "scenario": scenario.rawValue, "status": success ? "passed" : "failed", "failureCode": code,
                "nativeFailurePhase": nativeFailurePhase ?? "",
                "hostPID": ProcessInfo.processInfo.processIdentifier,
                "build": Bundle.main.object(forInfoDictionaryKey: "CFBundleVersion") as? String ?? "",
                "backendRevision": ComputerAppBackend.backendRevision,
                "elapsedSeconds": Date().timeIntervalSince(startedAt), "operations": operations,
                "milestones": milestones, "verifiedNavigation": verifiedNavigation,
                "verifiedEmptyFocus": verifiedEmptyFocus, "verifiedTypedValue": verifiedTypedValue,
                "typedFixtureMarker": typedMarker, "cleanupJoined": cleanupJoined,
                "composerLoadObserved": composerLoadObserved, "composerEvidence": composerEvidence,
                "modelStreams": engine._generationStreamStartCountForTesting,
                "rawApplicationContentsRecorded": false, "operatorCUAOutcomeRequired": true,
                "ownerWindowsClosed": false]
            try SafariComputerAppAcceptanceTests.write(receipt, to: receiptURL, initial: true)
            try SafariComputerAppAcceptanceTests.write(["phase": "finished", "status": success ? "passed" : "failed",
                "receipt": receiptURL.path, "cleanupJoined": cleanupJoined], to: statusURL)
            guard success else { throw Failure(code.isEmpty ? "acceptance-or-cleanup-unverified" : code) }
        }

        private static func focusedLine(_ text: String) throws -> String {
            let prefix = "The focused UI element is "
            let lines = text.components(separatedBy: .newlines).filter { $0.hasPrefix(prefix) }
            guard lines.count == 1 else { throw Failure("fresh-focused-element-unavailable") }
            return String(lines[0].dropFirst(prefix.count))
        }

        private static func isEditable(_ line: String) -> Bool {
            let value = line.lowercased()
            return value.contains("text field") || value.contains("text entry area") || value.contains("combo box")
        }

        private static func elementIndex(_ line: String) throws -> String {
            let text = line.trimmingCharacters(in: .whitespacesAndNewlines)
            let index = text.prefix(while: { $0.isASCII && $0.isNumber })
            guard !index.isEmpty, index.count <= 6, text.dropFirst(index.count).first?.isWhitespace == true else {
                throw Failure("fresh-element-index-unavailable")
            }
            return String(index)
        }

        private static func outcomeCode(_ outcome: RunSupervisor.Outcome) -> String {
            switch outcome {
            case .completed: "completed"
            case .cancelled: "cancelled"
            case .failed: "failed"
            }
        }

        private static func html(marker: String, inputLabel: String?, linkHref: String?, linkLabel: String?) -> String {
            let field = inputLabel.map { "<label for='entry'>\($0)</label><input id='entry' aria-label='\($0)' placeholder='\($0)' type='text' value='' autocomplete='off' spellcheck='false'>" } ?? ""
            let link: String
            if let linkHref, let linkLabel {
                link = "<p><a href='\(linkHref)'>\(linkLabel)</a></p>"
            } else {
                link = ""
            }
            return """
                <!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
                <meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; form-action 'none'">
                <title>\(marker)</title><style>body{font:24px system-ui;margin:48px;background:#fff;color:#111}h1{font-size:28px}a,label,input{display:block;margin-top:20px}input{font:22px system-ui;width:90%;padding:12px}</style>
                <h1>\(marker)</h1><p>Owned local LLMmini Safari acceptance page. No network resources, forms or navigation scripts.</p>\(link)\(field)</html>
                """
        }
    }

    private static func ownedEvidence(_ path: String) throws -> URL {
        let repository = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().resolvingSymlinksInPath()
        let allowed = repository.appendingPathComponent(".local", isDirectory: true).pathComponents
        let url = URL(fileURLWithPath: path, isDirectory: true).standardizedFileURL
        guard path.hasPrefix("/"), url == url.resolvingSymlinksInPath(),
              url.pathComponents.count > allowed.count,
              Array(url.pathComponents.prefix(allowed.count)) == allowed,
              (try? url.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true else {
            throw Failure("existing-owned-local-evidence-directory-required")
        }
        return url
    }

    private static func write(_ value: [String: Any], to url: URL, initial: Bool = false) throws {
        try JSONSerialization.data(withJSONObject: value, options: [.prettyPrinted, .sortedKeys])
            .write(to: url, options: initial ? .withoutOverwriting : .atomic)
    }
}
