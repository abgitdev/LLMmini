import AppKit
import CryptoKit
import Foundation
import SwiftData
import SwiftUI
import XCTest
@testable import LLMini

#if DEBUG
/// Local-only candidate. Actual ContentView, owners and router; declared metadata
/// catalog/queue only. No loaded metadata, replacement model streams or UI actions.
final class NativeModelRoutingUIAcceptanceTests: XCTestCase {
    @MainActor
    func testNativeOwnedSplitModelRoutingWithoutLoading() async throws {
        let env = ProcessInfo.processInfo.environment
        guard env["LLMINI_ROUTING_UI_ACCEPTANCE"] == "1" else { throw XCTSkip("Explicit isolated routing UI opt-in required") }
        guard env["LLMINI_TEST_HOST"] == "1", env["LLMINI_MATRIX_EXCLUSIVE_HOST"] == "1",
              let path = env["LLMINI_ROUTING_UI_OUTPUT"], let nonce = env["LLMINI_ROUTING_UI_NONCE"],
              nonce.range(of: "^[a-f0-9]{32}$", options: .regularExpression) != nil,
              let sourceSHA = env["LLMINI_ROUTING_UI_SOURCE_SHA256"],
              sourceSHA == Self.sha(try Data(contentsOf: URL(fileURLWithPath: #filePath))) else {
            throw Failure("exclusive-current-source-and-nonce-required")
        }
        executionTimeAllowance = 1_800
        let harness = try Harness(output: Self.ownedOutput(path), nonce: nonce, sourceSHA: sourceSHA)
        var failure: Error?
        do { try await harness.run() } catch { failure = error }
        await harness.cleanup()
        try harness.finish(failure)
        if let failure { throw failure }
    }
    private struct Failure: Error, CustomStringConvertible {
        let description: String
        init(_ description: String) { self.description = description }
    }
    private struct Catalog: ModelCatalogScanning {
        let models: [DiscoveredModel]
        func scan(roots: [URL]) async throws -> ModelCatalogSnapshot { .init(models: models) }
    }
    private struct Stage {
        let number: Int, label: String, instructions: String
        let uiChecks: [String: Bool]
        var name: String { String(format: "%02d", number) + "-" + label }
    }
    @MainActor
    private final class Harness {
        let output: URL, fixture: URL
        let nonce: String, sourceSHA: String
        let store: ChatStore, left: ChatThread, right: ChatThread
        let skills: AppSkillLibrary, personas: AppPersonaLibrary
        let owners: DualModelRuntimeOwners, routing: ChatModelRouting, library: ModelLibrary
        let models: [DiscoveredModel], configHashes: [String: String]
        let identity: ComputerAppProcessIdentity, executableSHA: String
        let deadline = ContinuousClock.now.advanced(by: .seconds(1_740)), started = Date()
        var window: NSWindow?, queue: QueuedTurn?
        var initialLeft: ChatModelChoice?, initialRight: ChatModelChoice?
        var priorRoutingRevision: UInt64 = 0
        var results: [[String: Any]] = []
        var completed = false, joined = false
        var cleanupErrors: [String] = []
        var title: String { "LLMmini — routing UI \(nonce)" }
        var queueText: String { "Owned queued request \(nonce)" }
        var changedPrompt: String { "Secondary settings \(nonce)" }
        var modelStreams: Int { owners.primary.runtime.engine._generationStreamStartCountForTesting + owners.secondary.runtime.engine._generationStreamStartCountForTesting }

        init(output: URL, nonce: String, sourceSHA: String) throws {
            self.output = output; self.nonce = nonce; self.sourceSHA = sourceSHA
            guard try FileManager.default.contentsOfDirectory(atPath: output.path).isEmpty else { throw Failure("fresh-empty-output-required") }
            fixture = output.appendingPathComponent("fixture-\(nonce)", isDirectory: true)
            try FileManager.default.createDirectory(at: fixture, withIntermediateDirectories: false)
            store = try ChatStore(localStoreURL: fixture.appendingPathComponent("Chats.store"))
            guard store.threads.isEmpty, store.persistenceError == nil else { throw Failure("fresh-owned-store-required") }
            // ChatStore orders newest first. Creation order
            // makes the A pane first without mutating selection after mounting.
            right = try store.createThread(mode: .local)
            left = try store.createThread(mode: .local)
            for (thread, label) in [(left, "Route A"), (right, "Route B")] {
                try store.updateChatSettings(thread, operation: "prepare routing UI fixture") {
                    $0.title = "\(label) \(nonce)"; $0.agentMode = false; $0.projectContextEnabled = false
                    $0.agentInstructionsEnabled = false; $0.userMemoryEnabled = false; $0.projectMemoryEnabled = false
                    $0.councilEnabled = false; $0.thinkingEnabled = false; $0.reasoningStrength = .none
                    $0.kvCacheMode = .off; $0.contextTokens = 0; $0.systemPrompt = "\(label) original \(nonce)"
                }
            }
            let metadataRoot = fixture
            let entries = try ["A", "B"].map { try Self.metadataModel($0, nonce: nonce, root: metadataRoot) }
            models = entries.map(\.0)
            configHashes = Dictionary(uniqueKeysWithValues: entries.map { ($0.1.path, $0.2) })
            for model in models { _ = try ManagedModelMemoryPlan.precheck(model: model) }
            library = ModelLibrary(rootPaths: [], persistRootPaths: false, scanner: Catalog(models: models))
            skills = AppSkillLibrary(rootURL: fixture.appendingPathComponent("skills"))
            personas = AppPersonaLibrary(storageRootURL: fixture.appendingPathComponent("personas"), mutationAllowed: { false })
            owners = try DualModelRuntimeOwners(store: store, appSkillLibrary: skills, appPersonaLibrary: personas,
                sharedMemoryStore: PersistentMemoryStore())
            routing = ChatModelRouting(owners: owners, store: store)
            routing.restoreRoutes(); routing.installControllerAdmission(library: library)
            guard owners.primary.runtime !== owners.secondary.runtime,
                  owners.primary.controller !== owners.secondary.controller,
                  owners.primary.runtime.structuredMemory === owners.secondary.runtime.structuredMemory else {
                throw Failure("actual-independent-owners-shared-memory-required")
            }
            let bundle = try XCTUnwrap(Bundle.main.bundleIdentifier)
            identity = try XCTUnwrap(ComputerAppProcessIdentity.live(bundleIdentifier: bundle, processID: ProcessInfo.processInfo.processIdentifier))
            let executable = try XCTUnwrap(Bundle.main.executableURL?.absoluteURL)
            guard executable.resolvingSymlinksInPath().path == identity.executablePath else { throw Failure("host-executable-mismatch") }
            executableSHA = NativeModelRoutingUIAcceptanceTests.sha(try Data(contentsOf: executable))
        }

        static func metadataModel(_ label: String, nonce: String, root: URL) throws -> (DiscoveredModel, URL, String) {
            let directory = root.appendingPathComponent("metadata-model-\(label)", isDirectory: true)
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
            let configuration: [String: Any] = ["model_type": "qwen3_5_text", "num_hidden_layers": 4,
                "hidden_size": 256, "intermediate_size": 1_024, "num_attention_heads": 4,
                "num_key_value_heads": 1, "head_dim": 64, "vocab_size": 32_768, "full_attention_interval": 4,
                "linear_num_value_heads": 4, "linear_num_key_heads": 4, "linear_key_head_dim": 64,
                "linear_value_head_dim": 64, "linear_conv_kernel_dim": 4,
                "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"]]
            let data = try JSONSerialization.data(withJSONObject: configuration, options: [.sortedKeys])
            let file = directory.appendingPathComponent("config.json")
            try data.write(to: file, options: .withoutOverwriting)
            let model = DiscoveredModel(name: "UI metadata \(label) \(nonce)", inspection: .init(
                canonicalURL: directory, format: .mlxSafetensors, architecture: "qwen3_5_text", kind: .llm,
                capabilities: .init(), weightLayout: .single("model.safetensors"), sizeBytes: 1,
                incompatibilities: [], preOpensThinking: false, directEntryCount: 1, isModelPackage: true))
            // Deliberately no weight/tokenizer files: only the actual bounded
            // UI/profile precheck is exercised, never a native model package.
            return (model, file, NativeModelRoutingUIAcceptanceTests.sha(data))
        }

        var stages: [Stage] { [
            .init(number: 1, label: "explicit-split-choices", instructions: "The real ContentView has two owned panes. Draft labels A/B identify them. FIRST open pane A's model picker, set Use to Compare two models, choose UI metadata A \(nonce), and close the picker. THEN do the same in pane B with UI metadata B \(nonce). Capture both distinct badges and both preserved draft labels. Do not Load or Send.", uiChecks: ["twoPanesVisible": true, "distinctModelBadges": true, "bothDraftsPreserved": true]),
            .init(number: 2, label: "real-comparison-admission", instructions: "Open pane B's model picker. Verify the 4,096 total / up to 1,024 answer-token explanation. Click Start comparison once. Verify End comparison replaces it and no model is loaded. Capture the actual picker. This invokes the genuine app owner capacity/profile check; a refusal is a failed row, never a fake comparison state.", uiChecks: ["comparisonBudgetVisible": true, "endComparisonVisible": true, "noLoadedModelLabel": true]),
            .init(number: 3, label: "failed-selection-retained", instructions: "Close B's picker. The fixture has inserted one clearly labelled, future-scheduled request in A and injected only the next save chat model choice failure. Open A's picker and click model B once. Verify a save error appears while A remains selected, B's other pane remains B and the drafts are unchanged. Leave the failed picker visible for capture; do not retry yet.", uiChecks: ["choiceSaveErrorVisible": true, "originalAStillSelected": true, "otherPaneBUnchanged": true]),
            .init(number: 4, label: "stale-queue-explained", instructions: "In A's picker choose A once (a fresh explicit revision), then close it. Verify the original queued request remains visible with exactly: Model changed. Queue this request again to run it. Verify its former Scheduled badge is replaced and request text is selectable. Do not delete, requeue or send it. Capture both panes and the actual warning.", uiChecks: ["twoPanesVisible": true, "staleQueueWarningVisible": true, "scheduledBadgeReplaced": true, "queueTextSelectable": true]),
            .init(number: 5, label: "secondary-memory-route", instructions: "Select Route B \(nonce) alone in the sidebar. Open its workspace menu → Memory…. Verify Session Memory is scoped to Route B. Turn on only Personal under Enabled for this chat. Leave the panel open and capture the scope/toggle. Do not edit documents or open application Settings.", uiChecks: ["secondaryMemoryScopeVisible": true, "personalMemoryEnabled": true]),
            .init(number: 6, label: "secondary-settings-route", instructions: "Close Session Memory with Done. Open the same B workspace menu → Conversation settings…. Verify Chat Settings is scoped to Route B. Replace System prompt with exactly: \(changedPrompt). Click elsewhere to commit, then capture the edited field and scope. Do not change other controls.", uiChecks: ["secondarySettingsScopeVisible": true, "secondaryPromptVisible": true]),
            .init(number: 7, label: "compact-light-split", instructions: "The fixture has resized only its owned window into the compact range and changed it to light appearance. Close Chat Settings with Done. Select Route A alone in the sidebar, then open Route B's context menu and choose Open alongside to restore two panes. Close the compact sidebar overlay if needed. Inspect both distinct model badges, both preserved draft labels, A's stale-queue warning, accessible picker/composer controls and absence of clipped controls or sheets. Do not Load or Send. Capture the final split layout.", uiChecks: ["twoPanesVisible": true, "distinctModelBadges": true, "bothDraftsPreserved": true, "staleQueueWarningVisible": true, "compactControlsReachable": true, "lightAppearanceVisible": true, "noOpenSheet": true])
        ] }

        func run() async throws {
            await library.scan()
            guard library.models.map(\.id) == models.map(\.id), library.scanError == nil,
                  store.threads.map(\.id) == [left.id, right.id] else { throw Failure("declared-catalog-or-pane-order-mismatch") }
            library.composerDraft(for: left.id).text = "Draft A \(nonce)"
            library.composerDraft(for: right.id).text = "Draft B \(nonce)"
            let view = ContentView(chatController: owners.primary.controller, applicationDelegate: ApplicationDelegate(),
                fixtureSelectedThreads: [left, right], fixtureSidebarVisible: true, fixtureRunsIdleMonitor: false)
                .environment(owners.primary.runtime).environment(library).environment(store).environment(skills).environment(personas)
                .environment(\.chatModelRouting, routing)
                .frame(minWidth: AppWindowLayoutPolicy.minimumWidth, minHeight: AppWindowLayoutPolicy.minimumHeight)
            let workAreas = NSScreen.screens.map(\.visibleFrame)
            guard let visible = workAreas.filter({ $0.width >= 740 && $0.height >= 648 })
                .max(by: { $0.width * $0.height < $1.width * $1.height }) else {
                throw Failure("owned-workarea-too-small-\(workAreas)")
            }
            let host = NSWindow(contentRect: .init(x: visible.minX + 20, y: visible.minY + 20,
                width: min(1_180, visible.width - 40), height: min(760, visible.height - 40)),
                styleMask: [.titled, .closable, .resizable, .fullSizeContentView], backing: .buffered, defer: false)
            host.isReleasedWhenClosed = false; host.title = title; host.appearance = NSAppearance(named: .darkAqua)
            host.contentView = NSHostingView(rootView: view); window = host; host.makeKeyAndOrderFront(nil)
            for stage in stages {
                try check()
                if stage.number == 3 {
                    let choice = try XCTUnwrap(initialLeft)
                    let turn = try store.enqueue(prompt: queueText, images: [], videos: [], documents: [],
                        scheduledFor: Date().addingTimeInterval(86_400), in: left)
                    let session = try store.persistence.session(for: turn.modelContext, operation: "fixture queue route")
                    try session.update(turn) { $0.modelChoiceRevision = choice.revision; $0.modelIdentifier = choice.modelIdentifier }
                    try session.save(operation: "fixture queue route"); queue = turn
                    priorRoutingRevision = routing.revision
                    store.persistence.simulateSaveFailure(operation: "save chat model choice")
                }
                if stage.number == 7 {
                    host.appearance = NSAppearance(named: .aqua)
                    host.setContentSize(.init(width: 700, height: min(640, visible.height - 40)))
                }
                let checkpoint = try publish(stage)
                let evidence = try await awaitEvidence(stage, checkpoint: checkpoint)
                try check(); try verify(stage)
                results.append(["stage": stage.name, "status": "passed", "operatorEvidence": evidence,
                    "state": try stateJSON(), "declaredFixtureMutation": stage.number == 3,
                    "injectedFailure": stage.number == 3])
            }
            completed = true
        }

        func verify(_ stage: Stage) throws {
            let a = try XCTUnwrap(routing.choice(for: left)), b = try XCTUnwrap(routing.choice(for: right))
            guard a.modelIdentifier == models[0].id, b.modelIdentifier == models[1].id,
                  a.use == .concurrentText, b.use == .concurrentText,
                  try routing.route(for: left, library: library).laneID == owners.primary.id,
                  try routing.route(for: right, library: library).laneID == owners.secondary.id,
                  owners.isComparisonMode == (stage.number >= 2) else { throw Failure("exact-saved-two-pane-route-mismatch") }
            if stage.number == 1 { initialLeft = a; initialRight = b }
            if stage.number == 3 {
                guard a == initialLeft, b == initialRight, routing.revision == priorRoutingRevision,
                      queue?.needsModelChoiceReview == false else { throw Failure("failed-choice-was-published") }
            }
            if stage.number >= 4 {
                guard a.revision != initialLeft?.revision, b == initialRight, let queue,
                      queue.prompt == queueText, queue.thread === left, queue.admittedRunID == nil,
                      queue.modelChoiceRevision == initialLeft?.revision,
                      queue.modelIdentifier == initialLeft?.modelIdentifier,
                      queue.needsModelChoiceReview else { throw Failure("stale-queue-was-rebound-or-consumed") }
            }
            guard !left.userMemoryEnabled, right.userMemoryEnabled == (stage.number >= 5),
                  left.systemPrompt == "Route A original \(nonce)",
                  right.systemPrompt == (stage.number >= 6 ? changedPrompt : "Route B original \(nonce)") else {
                throw Failure("memory-or-settings-crossed-chat-owner")
            }
            let fresh = ModelContext(try XCTUnwrap(left.modelContext).container)
            fresh.autosaveEnabled = false
            let chats = try fresh.fetch(FetchDescriptor<ChatThread>())
            guard chats.count == 2 else { throw Failure("unexpected-durable-chat-count") }
            for original in [left, right] {
                let saved = try XCTUnwrap(chats.first(where: { $0.id == original.id }))
                guard saved.modelChoiceData == original.modelChoiceData, saved.userMemoryEnabled == original.userMemoryEnabled,
                      saved.systemPrompt == original.systemPrompt else { throw Failure("route-settings-not-visible-in-fresh-context") }
            }
            let turns = try fresh.fetch(FetchDescriptor<QueuedTurn>())
            guard turns.count == (stage.number >= 3 ? 1 : 0) else { throw Failure("durable-queue-count-mismatch") }
            if let queue, let saved = turns.first {
                guard saved.prompt == queue.prompt, saved.modelChoiceRevision == queue.modelChoiceRevision,
                      saved.modelIdentifier == queue.modelIdentifier, saved.thread?.id == left.id,
                      saved.admittedRunID == nil else { throw Failure("durable-queue-route-mismatch") }
            }
            if stage.number == 7 { guard try ownedSheets().isEmpty else { throw Failure("unexpected-final-sheet") } }
        }

        func stateJSON() throws -> [String: Any] {
            func row(_ thread: ChatThread) throws -> [String: Any] {
                let choice = try routing.choice(for: thread)
                let route = try routing.route(for: thread, library: library)
                return ["chatID": thread.id.uuidString, "laneID": route.laneID.uuidString,
                    "modelID": choice?.modelIdentifier as Any? ?? NSNull(), "choiceRevision": choice?.revision.uuidString as Any? ?? NSNull(),
                    "personalMemory": thread.userMemoryEnabled, "systemPrompt": thread.systemPrompt]
            }
            return ["A": try row(left), "B": try row(right), "comparisonMode": owners.isComparisonMode,
                "queueNeedsReview": queue?.needsModelChoiceReview as Any? ?? NSNull(), "reservedBytes": owners.admission.reservedBytes]
        }
        func check() throws {
            try Task.checkCancellation()
            guard ContinuousClock.now < deadline, window?.isVisible == true, window?.title == title,
                  (window?.windowNumber ?? 0) > 0, output == output.resolvingSymlinksInPath(),
                  fixture == fixture.resolvingSymlinksInPath(),
                  ComputerAppProcessIdentity.live(bundleIdentifier: identity.bundleIdentifier, processID: identity.processID) == identity,
                  store.threads.count == 2, modelStreams == 0, owners.admission.reservedBytes == 0,
                  library.composerDraft(for: left.id).text == "Draft A \(nonce)",
                  library.composerDraft(for: right.id).text == "Draft B \(nonce)" else { throw Failure("owned-routing-ui-boundary-changed") }
            for lane in [owners.primary, owners.secondary] {
                guard lane.runtime.engine.isModelLifecycleFullyReleased, !lane.runtime.runtimeOperationActive,
                      !lane.runtime.engine.isModelLoaded, !lane.runtime.runSupervisor.hasActiveRun,
                      !lane.controller.isGenerating, lane.controller.pendingApproval == nil,
                      !lane.runtime.computerApps.isRunning else { throw Failure("native-model-or-run-entered") }
            }
            for thread in [left, right] {
                guard thread.messages.isEmpty, thread.runRecords.isEmpty, !thread.agentMode, !thread.councilEnabled,
                      !thread.projectContextEnabled, thread.projectPath == nil, thread.projectBookmarkData == nil else { throw Failure("unexpected-task-project-state") }
            }
            for (path, expected) in configHashes {
                let file = URL(fileURLWithPath: path)
                guard file == file.resolvingSymlinksInPath() else { throw Failure("symlink-metadata-fixture") }
                let snapshot = try BoundedFileReader.read(at: file, maximumBytes: 64 * 1_024)
                guard !snapshot.isTruncated,
                      NativeModelRoutingUIAcceptanceTests.sha(snapshot.data) == expected,
                      try FileManager.default.contentsOfDirectory(atPath: file.deletingLastPathComponent().path) == ["config.json"] else {
                    throw Failure("declared-metadata-fixture-changed")
                }
            }
        }
        func publish(_ stage: Stage) throws -> (String, String, URL) {
            let challenge = UUID().uuidString.lowercased()
            let ack = output.appendingPathComponent("operator-\(stage.name).json")
            guard !FileManager.default.fileExists(atPath: ack.path) else { throw Failure("preseeded-operator-evidence") }
            let value: [String: Any] = ["status": "awaiting-operator", "kind": "native-model-routing-ui-v1", "stage": stage.name,
                "nonce": nonce, "challenge": challenge, "publishedAt": Date().timeIntervalSince1970,
                "stageTimeoutSeconds": 210, "overallTimeoutSeconds": 1_740, "host": hostJSON,
                "windowTitle": title, "windowNumber": window?.windowNumber ?? -1,
                "windowFrame": window.map { [$0.frame.minX, $0.frame.minY, $0.frame.width, $0.frame.height] } ?? [],
                "visibleFrame": window?.screen.map { [$0.visibleFrame.minX, $0.visibleFrame.minY, $0.visibleFrame.width, $0.visibleFrame.height] } ?? [],
                "ownedSheetFrames": try ownedSheets().map { [$0.frame.minX, $0.frame.minY, $0.frame.width, $0.frame.height] },
                "sourceSHA256": sourceSHA, "executableSHA256": executableSHA,
                "instructions": stage.instructions, "operatorEvidencePath": ack.path,
                "leftThreadID": left.id.uuidString, "rightThreadID": right.id.uuidString,
                "requiredUIChecks": stage.uiChecks, "modelStreams": modelStreams,
                "stateBefore": try stateJSON(), "declaredMetadataOnly": true, "directProductionContentView": true]
            let data = try JSONSerialization.data(withJSONObject: value, options: [.sortedKeys, .prettyPrinted])
            try Self.publish(data, to: output.appendingPathComponent("checkpoint.json"))
            return (challenge, NativeModelRoutingUIAcceptanceTests.sha(data), ack)
        }

        func awaitEvidence(_ stage: Stage, checkpoint: (String, String, URL)) async throws -> [String: Any] {
            let expires = ContinuousClock.now.advanced(by: .seconds(210))
            while !FileManager.default.fileExists(atPath: checkpoint.2.path) {
                try check(); guard ContinuousClock.now < expires else { throw Failure("operator-stage-timeout-\(stage.name)") }
                try await Task.sleep(for: .milliseconds(100))
            }
            guard checkpoint.2.resolvingSymlinksInPath() == checkpoint.2 else { throw Failure("symlink-evidence") }
            let bytes = try BoundedFileReader.read(at: checkpoint.2, maximumBytes: 8 * 1_024)
            guard !bytes.isTruncated, let value = try JSONSerialization.jsonObject(with: bytes.data) as? [String: Any],
                  value["stage"] as? String == stage.name, value["nonce"] as? String == nonce,
                  value["challenge"] as? String == checkpoint.0, value["checkpointSHA256"] as? String == checkpoint.1,
                  value["uiObserved"] as? Bool == true, value["uiChecks"] as? [String: Bool] == stage.uiChecks,
                  let screenshotName = value["screenshotName"] as? String,
                  screenshotName == "\(stage.name).jpg", let screenshotSHA = value["screenshotSHA256"] as? String else {
                throw Failure("wrong-or-stale-operator-evidence")
            }
            let image = output.appendingPathComponent(screenshotName)
            guard image.resolvingSymlinksInPath() == image else { throw Failure("symlink-screenshot") }
            let imageBytes = try BoundedFileReader.read(at: image, maximumBytes: 8 * 1_024 * 1_024)
            guard !imageBytes.isTruncated, imageBytes.data.count > 1_024,
                  imageBytes.data.prefix(3) == Data([0xff, 0xd8, 0xff]),
                  NativeModelRoutingUIAcceptanceTests.sha(imageBytes.data) == screenshotSHA else { throw Failure("genuine-current-jpeg-evidence-required") }
            // File bytes/hash bind evidence; actual UI observation belongs to
            // the operator. No screenshot/ACK is manufactured by this harness.
            return value
        }

        func ownedSheets() throws -> [NSWindow] {
            guard let window else { return [] }
            var seen: Set<ObjectIdentifier> = [ObjectIdentifier(window)]
            var collected: [NSWindow] = []
            func visit(_ parent: NSWindow, depth: Int) throws {
                guard depth <= 4 else { throw Failure("owned-sheet-depth-exceeded") }
                for sheet in parent.sheets {
                    guard collected.count < 4, sheet.sheetParent === parent,
                          seen.insert(ObjectIdentifier(sheet)).inserted else { throw Failure("owned-sheet-chain-invalid") }
                    collected.append(sheet)
                    try visit(sheet, depth: depth + 1)
                }
            }
            try visit(window, depth: 0)
            return collected
        }

        var hostJSON: [String: Any] { ["pid": identity.processID, "startSeconds": identity.startSeconds,
            "startMicroseconds": identity.startMicroseconds, "executable": identity.executablePath,
            "bundleIdentifier": identity.bundleIdentifier] }
        func cleanup() async {
            // Unmount owned presentation first; never remove live SQLite files.
            if let window {
                do { for sheet in try ownedSheets().reversed() { sheet.sheetParent?.endSheet(sheet); sheet.orderOut(nil) } }
                catch { cleanupErrors.append("sheets: \(error)") }
                window.contentView = nil; window.close()
            }
            do { try await owners.shutdown() } catch { cleanupErrors.append("owners: \(error)") }
            do { try store.shutdown() } catch { cleanupErrors.append("store: \(error)") }
            joined = cleanupErrors.isEmpty && owners.hasShutDown && modelStreams == 0 && (window == nil || window?.isVisible == false)
                && [owners.primary, owners.secondary].allSatisfy {
                    $0.runtime.engine.isModelLifecycleFullyReleased && !$0.runtime.runSupervisor.hasActiveRun
                        && !$0.controller.isGenerating && $0.controller.pendingApproval == nil
                }
        }
        func finish(_ failure: Error?) throws {
            let passed = failure == nil && completed && joined && results.count == stages.count
            let value: [String: Any] = ["kind": "native-model-routing-ui-v1", "status": passed ? "passed" : "failed",
                "failure": failure.map { String(describing: $0) } ?? "", "nonce": nonce, "host": hostJSON,
                "sourceSHA256": sourceSHA, "executableSHA256": executableSHA, "stages": results,
                "cleanupJoined": joined, "cleanupErrors": cleanupErrors, "modelStreams": modelStreams,
                "productionStoreOpened": false, "ownerWindowsClosed": false, "directProductionContentView": true,
                "actualDualOwners": true, "declaredMetadataOnly": true, "queueMonitorsExercised": false,
                "configHashes": configHashes, "elapsedSeconds": Date().timeIntervalSince(started)]
            try Self.publishNew(try JSONSerialization.data(withJSONObject: value, options: [.sortedKeys, .prettyPrinted]),
                to: output.appendingPathComponent("result.json"))
            try Self.publish(try JSONSerialization.data(withJSONObject: ["status": passed ? "passed" : "failed", "stage": "finished", "nonce": nonce]),
                to: output.appendingPathComponent("checkpoint.json"))
            guard passed else { throw Failure("native-model-routing-ui-acceptance-failed") }
        }
        static func publish(_ data: Data, to destination: URL) throws {
            if FileManager.default.fileExists(atPath: destination.path) { try data.write(to: destination, options: .atomic); return }
            try publishNew(data, to: destination)
        }
        static func publishNew(_ data: Data, to destination: URL) throws {
            let temporary = destination.deletingLastPathComponent().appendingPathComponent(".checkpoint-\(UUID()).tmp")
            try data.write(to: temporary, options: .withoutOverwriting)
            defer { try? FileManager.default.removeItem(at: temporary) }
            try FileManager.default.linkItem(at: temporary, to: destination)
        }
    }

    private static func sha(_ data: Data) -> String { SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined() }
    private static func ownedOutput(_ raw: String) throws -> URL {
        let repo = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().resolvingSymlinksInPath()
        let directory = URL(fileURLWithPath: raw, isDirectory: true).standardizedFileURL
        let allowed = repo.appendingPathComponent(".local/verification/2026-09-08/continuation192")
        guard raw.hasPrefix("/"), directory == directory.resolvingSymlinksInPath(),
              directory.path.hasPrefix(allowed.path + "/item11-routing-ui"), directory.lastPathComponent == "harness-output",
              directory.deletingLastPathComponent().lastPathComponent.range(of: "^item11-routing-ui[1-9][0-9]*$", options: .regularExpression) != nil,
              directory.deletingLastPathComponent().deletingLastPathComponent().path == allowed.path,
              (try? directory.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true else { throw Failure("owned-fresh-routing-ui-output-required") }
        return directory
    }
}
#endif
