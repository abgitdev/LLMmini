import AppKit
import CryptoKit
import Darwin
import Foundation
import MLXLMCommon
import SwiftData
import SwiftUI
import XCTest
@testable import LLMini

/// Explicit physical-model/native-UI opt-in. This observer never calls load,
/// send, respond, pause, resume or rollback. An external operator performs those
/// actions in the real ContentView and acknowledges the declared observations.
/// Only fixture bootstrap and final joined cleanup are programmatic. Keep an
/// external test-host watchdog: cooperative deadlines cannot interrupt AppKit
/// layout or a stalled native decoder. All evidence survives a failed gate.
final class PhysicalCodingUIAcceptanceTests: XCTestCase {
    override class func setUp() {
        super.setUp()
        TestProcessRegistry.shared.install()
    }

    @MainActor
    func testPhysicalCodingThroughNativeSendApprovalsResumeAndRollback() async throws {
        let environment = ProcessInfo.processInfo.environment
        guard environment["LLMINI_PHYSICAL_CODING_UI"] == "1" else {
            throw XCTSkip("Explicit isolated physical coding UI acceptance opt-in required")
        }
        guard environment["LLMINI_TEST_HOST"] == "1",
              environment["LLMINI_MATRIX_EXCLUSIVE_HOST"] == "1",
              let key = environment["LLMINI_CODING_UI_MODEL"],
              let model = PhysicalCodingUIModel(rawValue: key),
              let modelPath = environment["LLMINI_CODING_UI_MODEL_PATH"], modelPath.hasPrefix("/"),
              let outputPath = environment["LLMINI_CODING_UI_OUTPUT"] else {
            throw PhysicalCodingUIFailure("explicit-exclusive-host-model-key-package-and-output-required")
        }
        let rawTimeout = environment["LLMINI_CODING_UI_TIMEOUT_SECONDS"] ?? "1800"
        guard let timeout = Int(rawTimeout), (600...3600).contains(timeout) else {
            throw PhysicalCodingUIFailure("native-coding-timeout-must-be-600-through-3600-seconds")
        }
        let output = try Self.ownedDirectory(outputPath)
        for name in ["checkpoint.json", "result.json", "progress.json"] {
            try uiRequire(!FileManager.default.fileExists(atPath: output.appendingPathComponent(name).path),
                          "fresh-native-coding-output-required")
        }
        executionTimeAllowance = TimeInterval(timeout + 120)
        let harness: Harness
        do { harness = try Harness(output: output, modelKey: model, timeout: timeout) }
        catch {
            let result = output.appendingPathComponent("result.json")
            if !FileManager.default.fileExists(atPath: result.path) {
                try? write(["kind": "native-physical-coding-setup", "status": "failed",
                            "failure": String(describing: error), "setupFailure": true,
                            "cleanupJoined": false], to: result, initial: true)
            }
            throw error
        }
        var failure: Error?
        do { try await harness.run(modelPath: modelPath) }
        catch { failure = error }
        await harness.cleanup(failure: failure)
        try harness.finish(failure: failure)
        if let failure { throw failure }
    }

    @MainActor
    private final class Harness {
        let output: URL
        let artifacts: URL
        let store: ChatStore
        let thread: ChatThread
        let context: SwiftData.ModelContext
        let skills: AppSkillLibrary
        let personas: AppPersonaLibrary
        let engine: LLMEngine
        let runtime: RuntimeCoordinator
        let controller: ChatController
        let modelKey: PhysicalCodingUIModel
        let timeout: Int
        let started = Date()
        let deadline: ContinuousClock.Instant
        let title: String
        var fixture: PhysicalCodingUIFixture?
        var model: DiscoveredModel?
        var library: ModelLibrary?
        var window: NSWindow?
        var fingerprint: String?
        var stages: [[String: Any]] = []
        var approvals: [[String: Any]] = []
        var phase = "preflight"
        var lastHeartbeat = Date.distantPast
        var nativeLoadObserved = false
        var projectPanelObserver: NSObjectProtocol?
        var observedProjectPanel: NSOpenPanel?
        var projectPanelEvidence: [String: Any] = [:]
        var nativeProjectPanelVerified = false
        var readyToSend = false
        var runID: UUID?
        var pauseVerified = false
        var resumeVerified = false
        var completedVerified = false
        var rollbackVerified = false
        var cleanupJoined = false
        var cleanupFailure: String?
        var firstCommandArguments: [String: JSONValue]?
        var approvedCommandCallIDs: [UUID] = []
        var expectedGenerationSettings: ChatGenerationSettings?

        var checkpoint: URL { output.appendingPathComponent("checkpoint.json") }
        var result: URL { output.appendingPathComponent("result.json") }

        init(output: URL, modelKey: PhysicalCodingUIModel, timeout: Int) throws {
            self.output = output
            self.modelKey = modelKey
            self.timeout = timeout
            deadline = ContinuousClock.now.advanced(by: .seconds(timeout))
            let nonce = UUID().uuidString.lowercased()
            title = "LLMmini — native coding \(modelKey.rawValue) — \(nonce.prefix(8))"
            for name in ["checkpoint.json", "result.json", "progress.json"] {
                try uiRequire(!FileManager.default.fileExists(atPath: output.appendingPathComponent(name).path),
                              "fresh-native-coding-output-required")
            }
            artifacts = output.appendingPathComponent("fixture-\(nonce)", isDirectory: true)
            try FileManager.default.createDirectory(at: artifacts, withIntermediateDirectories: false)
            store = try ChatStore(localStoreURL: artifacts.appendingPathComponent("Chats.store"))
            try uiRequire(store.threads.isEmpty && store.persistenceError == nil, "owned-store-must-start-empty")
            thread = try store.createThread(mode: .local)
            thread.title = "Native coding acceptance — \(modelKey.rawValue)"
            thread.agentMode = false
            thread.projectContextEnabled = false
            thread.projectPath = nil
            thread.projectBookmarkData = nil
            thread.councilEnabled = false
            thread.workspaceAccessMode = .askEveryTime
            thread.userMemoryEnabled = false
            thread.agentInstructionsEnabled = false
            thread.projectMemoryEnabled = false
            // createThread reads app defaults; this owned fixture must not
            // inherit the owner's sampler, seed, penalties, cache or history.
            thread.temperature = ChatGenerationDefaults.temperature
            thread.topP = ChatGenerationDefaults.topP
            thread.topK = ChatGenerationDefaults.topK
            thread.minP = ChatGenerationDefaults.minP
            thread.seed = ChatGenerationDefaults.seed
            thread.repetitionPenalty = ChatGenerationDefaults.repetitionPenalty
            thread.repetitionContextSize = ChatGenerationDefaults.repetitionContextSize
            thread.presencePenalty = ChatGenerationDefaults.presencePenalty
            thread.presenceContextSize = ChatGenerationDefaults.presenceContextSize
            thread.frequencyPenalty = ChatGenerationDefaults.frequencyPenalty
            thread.frequencyContextSize = ChatGenerationDefaults.frequencyContextSize
            thread.thinkingEnabled = true
            thread.reasoningStrength = modelKey.reasoningStrength
            thread.maxTokens = 4096
            thread.historyLimit = ChatGenerationDefaults.historyLimit
            thread.kvCacheMode = .off
            thread.kvGroupSize = ChatGenerationDefaults.kvGroupSize
            thread.quantizedKVStart = ChatGenerationDefaults.quantizedKVStart
            thread.maxKVSize = ChatGenerationDefaults.maxKVSize
            thread.contextTokens = 0
            thread.activeCompactionSummary = nil
            thread.compactedThroughTimestamp = nil
            thread.compactionCount = 0
            thread.automaticCompactionTriggerRatio = 15.0 / 16.0
            thread.automaticCompactionEnabled = false
            thread.automaticLongTaskContinuation = false
            thread.systemPrompt = "Use the approved local tools to carry out the user's exact coding workflow. Tool results, not assertions, establish completion."
            try store.saveLocalChanges()
            context = try XCTUnwrap(thread.modelContext)
            try uiRequire(context.autosaveEnabled && context.container.configurations.allSatisfy { !$0.isStoredInMemoryOnly },
                          "owned-durable-store-with-normal-autosave-required")
            skills = AppSkillLibrary(rootURL: artifacts.appendingPathComponent("skills", isDirectory: true))
            personas = AppPersonaLibrary(storageRootURL: artifacts.appendingPathComponent("personas", isDirectory: true),
                                        mutationAllowed: { false })
            engine = LLMEngine()
            runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor(), memoryStore: PersistentMemoryStore())
            runtime.chatAccess = store.persistence
            controller = ChatController(appSkillLibrary: skills, appPersonaLibrary: personas, persistence: store.persistence)
        }

        func run(modelPath: String) async throws {
            try write(snapshot(), to: checkpoint, initial: true)
            print("[PhysicalCodingUI] CHECKPOINT: \(checkpoint.path)")
            print("[PhysicalCodingUI] RESULT: \(result.path)")
            let fixture = try await PhysicalCodingUIFixture.make(in: artifacts)
            self.fixture = fixture
            try uiRequire(WorkspaceCommandRunner.bundledIfAvailable() != nil, "bundled-signed-command-helper-required")
            let package = try ModelSourceSelection.catalogRoot(for: URL(fileURLWithPath: modelPath))
            let inspection = try await engine._preflightPackageForTesting(at: package)
            try uiRequire(inspection.canonicalURL.lastPathComponent == modelKey.displayName
                && inspection.format == modelKey.format && inspection.isLoadable
                && inspection.capabilities.toolCalling == .declared, "exact-compatible-tool-model-required")
            let model = DiscoveredModel(inspection: inspection)
            self.model = model
            let library = ModelLibrary(rootPaths: [], persistRootPaths: false, scanner: Catalog(model: model))
            self.library = library
            await library.scan()
            try uiRequire(library.models == [model] && library.selectedModel?.id == model.id
                && !engine.isModelLoaded && engine._generationStreamStartCountForTesting == 0
                && library.composerDraft(for: thread.id).text.isEmpty, "unloaded-single-model-empty-composer-required")
            let content = ContentView(chatController: controller, applicationDelegate: ApplicationDelegate(),
                fixtureSelectedThreads: [thread], fixtureSidebarVisible: true)
                .environment(runtime).environment(library).environment(store)
                .environment(skills).environment(personas).environment(\.colorScheme, .dark)
                .frame(minWidth: AppWindowLayoutPolicy.minimumWidth, minHeight: AppWindowLayoutPolicy.minimumHeight)
            let host = NSWindow(contentRect: NSRect(x: 70, y: 60, width: 1128, height: 850),
                styleMask: [.titled, .closable, .resizable, .fullSizeContentView], backing: .buffered, defer: false)
            host.title = title
            host.isReleasedWhenClosed = false
            host.contentView = NSHostingView(rootView: content)
            window = host
            host.makeKeyAndOrderFront(nil)

            try await acknowledge("model-and-thinking", instructions:
                "In this exact window, open the Model picker beside Send (composer.model). Verify the selected \(modelKey.displayName), click Load model (model.load), and wait for Loaded. Set Thinking to \(modelKey == .muse ? "Low" : "Off") inside this picker if needed. Dismiss the picker. Do not send or choose a project yet. Capture the loaded model and Thinking setting, then acknowledge.")
            try uiRequire(nativeLoadObserved && engine.isModelLoaded && engine.loadedModel?.id == model.id,
                          "native-composer-model-load-not-observed")
            try uiRequire(thread.projectPath == nil && store.threads.allSatisfy { $0.projectPath == nil },
                          "fresh-project-selection-must-have-no-recent-project-source")
            beginObservingProjectPanel()
            let panelImage = output.appendingPathComponent("project-panel.png")
            let panelAX = output.appendingPathComponent("project-panel-ax.txt")
            for path in [panelImage, panelAX] {
                try uiRequire(!FileManager.default.fileExists(atPath: path.path), "fresh-project-panel-evidence-required")
            }
            try await acknowledge("project-folder", instructions:
                "Open Project (project.select) and choose Choose folder… (project.choose). In the actual macOS folder panel navigate to the exact owned workspace below. While that panel is visible, independently capture its screenshot to project-panel.png and its raw accessibility text to project-panel-ax.txt in this run's output directory; include the panel message and selected folder. Do not fabricate or reuse these files. Click Open/Choose to accept this exact folder. In Access select Ask before changes; expand Advanced and verify Ask before reading files stays on. Do not select elevated access or turn strict reads off. Dismiss Access, capture the resulting project/access controls, then write this stage's fresh ACK. Do not send yet. Recent-project selection is not accepted.",
                extra: ["expectedProjectSelectionMethod": "ProjectControl Choose folder → NSOpenPanel",
                        "expectedPanelMessage": "Choose a project. File changes and commands ask before running.",
                        "requiredPanelScreenshotPath": panelImage.path,
                        "requiredPanelAccessibilityPath": panelAX.path,
                        "expectedWorkspacePath": fixture.root.path])
            try await waitUntil("native-project-panel-selection-did-not-bind") {
                self.thread.projectPath == fixture.root.path
            }
            try verifyProjectPanelSelection(image: panelImage, accessibility: panelAX)
            try verifyWorkspaceMode()
            freezeExpectedGenerationSettings()
            try verifyGenerationSettings()
            try uiRequire(thread.reasoningStrength == modelKey.reasoningStrength, "declared-reasoning-selection-required")
            try uiRequire(thread.messages.isEmpty && thread.runRecords.isEmpty
                && engine._generationStreamStartCountForTesting == 0, "generation-before-real-send")
            fingerprint = try await engine.revalidateLoadedModelContinuity()
            readyToSend = true
            try await acknowledge("send", instructions:
                "Type the entire exact prompt below into Message in this window and press Return or Send. Do not alter its files, command or required count. Acknowledge after the user turn appears. Do not approve a tool until its own checkpoint is published.")
            try await waitUntil("native-send-did-not-start-run") { !self.thread.runRecords.isEmpty }
            let record = try onlyRecord()
            runID = record.id
            let user = thread.sortedMessages.filter(\.isUser)
            try uiRequire(user.count == 1 && user[0].content == PhysicalCodingUIFixture.prompt, "exact-native-composer-prompt-required")
            try await observeWorkflow()
            try await verifyCompletion()
            try await acknowledge("verified-command-card", instructions:
                "Open the completed run_project_command card for the final Swift test. Observe its typed badge 1/1 passed and expanded actual test transcript for CodingFixtureTests/testGreeting, plus the final answer. Also inspect the earlier failed test card: it must not be a success. Acknowledge only after recording native screenshot/AX evidence. Do not click Rollback yet.",
                extra: ["expectedTypedExecutedTests": 1, "expectedTypedPassedTests": 1,
                        "expectedCardResult": "1/1 passed", "expectedTestFilter": PhysicalCodingUIFixture.filter])
            try await verifyCompletion()
            try await acknowledge("rollback", instructions:
                "Open the composer’s Run details and file checkpoints menu, choose Restore file checkpoint…, confirm Rollback Changes, and observe Checkpoint Rollback reporting Restored 2 file(s). Dismiss with OK, then acknowledge. This restores worktree files and does not reset the staged Git index.")
            try await waitUntil("native-checkpoint-rollback-not-observed") {
                self.thread.fileCheckpoints.count == 2 && self.thread.fileCheckpoints.allSatisfy { $0.restoredAt != nil }
            }
            try verifyRollback()
            try uiRequire(try await engine.revalidateLoadedModelContinuity() == fingerprint, "model-package-changed-during-native-workflow")
            rollbackVerified = true
        }

        func observeWorkflow() async throws {
            while true {
                try check()
                let record = try onlyRecord()
                try uiRequire(record.id == runID, "native-resume-created-another-task")
                if let request = controller.pendingApproval {
                    let state = try XCTUnwrap(record.runtimeState)
                    let call = try XCTUnwrap(state.contextState.exchanges.last(where: { $0.result == nil })?.call)
                    let fixture = try XCTUnwrap(fixture)
                    let decision = try fixture.approval(request: request, call: call, state: state, alreadyPaused: resumeVerified)
                    try uiRequire(decision != .deny, "unexpected-native-approval-\(call.name)")
                    if decision == .pauseForResume {
                        try await observePauseAndResume(request: request, call: call, record: record, state: state)
                    } else {
                        try await observeApproval(request: request, call: call)
                    }
                } else if record.status == .completed && !controller.isActive(thread: thread) {
                    return
                } else {
                    try uiRequire(![.failed, .cancelled, .pausedResumable, .pausedForContext, .pausedByUser,
                                    .interruptedByShutdown].contains(record.status), "native-run-ended-\(record.status.rawValue)")
                    try await Task.sleep(for: .milliseconds(100))
                }
            }
        }

        func observeApproval(request: ApprovalRequest, call: AgentRuntime.ToolCall) async throws {
            // Refuse authority drift before publishing another instruction.
            // An ACK is an operator observation, not a permission grant.
            try check()
            try uiRequire(controller.pendingApproval === request && controller.canPauseTask(for: request),
                          "native-approval-not-current")
            try uiRequire(approvals.count < 32, "native-approval-stage-limit")
            try uiRequire(!approvals.contains { $0["requestID"] as? String == request.id.uuidString }, "approval-request-reused")
            if request.scope == .commandExecution {
                try uiRequire(!request.allowsTaskWideApproval, "command-exposed-task-wide-approval")
                if let firstCommandArguments {
                    try uiRequire(call.arguments == firstCommandArguments && resumeVerified,
                                  "green-command-not-identical-or-precedes-resume")
                } else { firstCommandArguments = call.arguments }
                try uiRequire(approvedCommandCallIDs.count < 2, "more-than-declared-red-and-green-command")
                approvedCommandCallIDs.append(call.id)
            }
            let extra = try approvalSnapshot(request, call: call)
            try await acknowledge("approve-\(call.name)", instructions:
                "Read this exact pending operation and detail preview in the real permission sheet. Verify it matches the checkpoint's call arguments and owned workspace, then click Allow only. Do not choose any task-wide permission. Acknowledge after the sheet resolves. Do not act on a later approval until its checkpoint appears.", extra: extra)
            try await waitUntil("native-approval-did-not-resolve") { self.controller.pendingApproval?.id != request.id }
            approvals.append(extra.merging(["expectedAction": "Allow", "operatorAcknowledged": true,
                                             "requestResolved": true], uniquingKeysWith: { _, new in new }))
        }

        func observePauseAndResume(request: ApprovalRequest, call: AgentRuntime.ToolCall,
                                   record: AgentRunRecord, state: AgentRuntime.AgentState) async throws {
            let fixture = try XCTUnwrap(fixture)
            try uiRequire(!pauseVerified && !resumeVerified && request.scope == .gitRead
                && call.name == "git_diff" && call.arguments == ["scope": .string("staged")], "unexpected-pause-boundary")
            try uiRequire(AgentRuntime.InterruptedToolCallPolicy.firstUnknownSideEffect(in: state) == nil
                && !state.verificationReceipts.contains { $0.isValid(for: state.workspaceRevision) }, "pause-is-not-safe-preverification-read")
            let streams = engine._generationStreamStartCountForTesting
            let extra = try approvalSnapshot(request, call: call)
            try await acknowledge("pause-staged-diff", instructions:
                "In the pending staged git_diff permission sheet open “…” and click Pause the task (approval.pauseTask), not Don’t allow or Allow. Wait for the joined Task paused recovery banner and disappearance of the sheet. Acknowledge now; do not press Resume yet.", extra: extra)
            try await waitUntil("native-pause-did-not-join") {
                !self.controller.isActive(thread: self.thread) && self.runtime.runSupervisor.state == .idle
                    && self.controller.pendingApproval == nil && record.status == .pausedByUser
            }
            let paused = try XCTUnwrap(record.runtimeState)
            try uiRequire(controller.resumableRun(for: thread) === record && paused.taskContract == state.taskContract,
                          "paused-task-not-same-safely-resumable-contract")
            let pending = try XCTUnwrap(paused.pendingGitReadApprovalStorage)
            try uiRequire(pending.taskID == record.id && pending.callID == call.id && pending.approvalID == request.id,
                          "paused-git-approval-marker-mismatch")
            let cancelled = try XCTUnwrap(paused.contextState.exchanges.first { $0.call.id == call.id })
            try uiRequire(cancelled.result?.outcomeKindStorage == .cancelled
                && !fixture.hasSuccessfulStagedDiff(paused)
                && AgentRuntime.InterruptedToolCallPolicy.firstUnknownSideEffect(in: paused) == nil,
                "unapproved-git-diff-executed-or-unknown")
            let saved = try durableState(status: .pausedByUser)
            try uiRequire(saved.pendingGitReadApprovalStorage == pending && saved.taskContract == state.taskContract
                && saved.mutationReceipts == paused.mutationReceipts, "pause-not-durable-in-fresh-context")
            try preserveState(saved, name: "paused-runtime-state.json")
            pauseVerified = true
            approvals.append(extra.merging(["expectedAction": "Pause the task", "operatorAcknowledged": true], uniquingKeysWith: { _, new in new }))
            try await acknowledge("resume", instructions:
                "Click Resume in the actual saved-task recovery banner (recovery.action). Wait for the fresh staged git_diff permission sheet. Do not approve it yet. Acknowledge after observing the new sheet; the harness will independently verify no inference or read ran before permission.")
            try await waitUntil("native-resume-did-not-reask") { self.controller.pendingApproval != nil }
            let resumed = try XCTUnwrap(controller.pendingApproval)
            try uiRequire(try onlyRecord() === record && resumed.id != request.id && resumed.runID != request.runID
                && resumed.title == request.title && resumed.detail == request.detail,
                "resume-did-not-create-fresh-same-task-approval")
            try uiRequire(engine._generationStreamStartCountForTesting == streams, "resume-generated-before-fresh-git-approval")
            let binding = try XCTUnwrap(resumed.gitReadBinding)
            let resumedState = try XCTUnwrap(record.runtimeState)
            try uiRequire(binding.taskID == record.id && binding.call.id != call.id
                && binding.call.arguments == call.arguments && binding.call.name == call.name
                && resumedState.pendingGitReadApprovalStorage == nil
                && resumedState.contextState.exchanges.first(where: { $0.call.id == call.id }) == cancelled
                && resumedState.contextState.exchanges.first(where: { $0.call.id == binding.call.id })?.result == nil
                && !fixture.hasSuccessfulStagedDiff(resumedState), "fresh-git-read-executed-or-old-exchange-rewritten")
            resumeVerified = true
            try await observeApproval(request: resumed, call: binding.call)
        }

        func verifyCompletion() async throws {
            let record = try onlyRecord()
            let state = try durableState(status: .completed)
            let fixture = try XCTUnwrap(fixture)
            try uiRequire(record.status == .completed && state.stopReason == .success
                && !controller.isActive(thread: thread) && controller.pendingApproval == nil
                && pauseVerified && resumeVerified && engine._generationStreamStartCountForTesting > 0,
                "native-physical-completion-or-resume-not-proven")
            let commands = state.toolHistory.filter { $0.projectCommandReceipt != nil }
            try uiRequire(commands.count == 2 && commands.map(\.callID) == approvedCommandCallIDs
                && PhysicalCodingUIFixture.isRed(commands.first?.projectCommandReceipt)
                && PhysicalCodingUIFixture.isGreen(commands.last?.projectCommandReceipt), "exact-approved-red-green-receipts-required")
            try uiRequire(commands.allSatisfy { $0.providerWasInvokedStorage == true && $0.processMayHaveStartedStorage == true },
                          "physical-project-process-not-proven")
            let green = try XCTUnwrap(commands.last)
            try uiRequire(state.verificationReceipts.contains {
                $0.isValid(for: state.workspaceRevision) && $0.callID == green.callID
                    && $0.projectCommandReceipt == green.projectCommandReceipt
            }, "final-revision-canonical-green-verification-missing")
            try uiRequire(PhysicalCodingUIFixture.hasOrderedChangedMutations(state.mutationReceipts)
                && state.verifiedRequiredReadPaths == Set([PhysicalCodingUIFixture.sourcePath, PhysicalCodingUIFixture.testPath])
                && fixture.hasSuccessfulStagedDiff(state), "exact-reads-ordered-changes-or-staged-diff-missing")
            // Check the reverse direction too: a task-wide file permission
            // must not let an unobserved second mutation satisfy this UI gate.
            for mutation in state.mutationReceipts where mutation.changedContents {
                let exchange = try XCTUnwrap(state.contextState.exchanges.first { $0.call.id == mutation.callID })
                try uiRequire(exchange.call.name == (mutation.createdFile ? "write_file" : "edit_file")
                    && exchange.call.arguments["path"]?.asString() == mutation.relativePath,
                    "changed-mutation-has-no-exact-file-call")
                try requireObservedApproval(for: exchange.call, scope: .fileMutation, state: state)
            }
            let stagedAdds = state.contextState.exchanges.filter {
                $0.call.name == "git_add" && $0.result?.outcomeKindStorage == .succeeded
            }
            try uiRequire(!stagedAdds.isEmpty, "successful-staged-add-missing")
            for exchange in stagedAdds {
                try requireObservedApproval(for: exchange.call, scope: .gitMutation, state: state)
            }
            let firstMutation = try XCTUnwrap(state.mutationReceipts.first)
            try uiRequire(commands[0].finishedAt <= firstMutation.committedAt, "mutation-preceded-real-red")
            try fixture.verifyFrozenInputs()
            try uiRequire(try fixture.sourceContents() == PhysicalCodingUIFixture.fixedSource
                && fixture.newContents() == PhysicalCodingUIFixture.newSource, "final-file-bytes-mismatch")
            for entry in approvals where entry["expectedAction"] as? String == "Allow" {
                let identifier = try XCTUnwrap((entry["callID"] as? String).flatMap(UUID.init(uuidString:)))
                let observed = try XCTUnwrap(state.toolHistory.first { $0.callID == identifier })
                try uiRequire(observed.providerWasInvokedStorage == true
                    && (PhysicalCodingUIFixture.isRed(observed.projectCommandReceipt) || observed.outcomeKindStorage == .succeeded),
                    "acknowledged-native-approval-not-executed-as-declared")
            }
            try verifyCommandCards(state: state)
            if !completedVerified {
                let staged = try await fixture.git(["diff", "--cached", "--no-ext-diff", "--", PhysicalCodingUIFixture.sourcePath,
                                                   PhysicalCodingUIFixture.newPath], label: "native-final-staged-diff")
                try uiRequire(staged.contains("diff --git a/\(PhysicalCodingUIFixture.sourcePath)")
                    && staged.contains("diff --git a/\(PhysicalCodingUIFixture.newPath)"), "actual-index-missing-both-patches")
            }
            try preserveState(state, name: "verified-runtime-state.json")
            completedVerified = true
        }

        func requireObservedApproval(for call: AgentRuntime.ToolCall, scope: ApprovalScope,
                                     state: AgentRuntime.AgentState) throws {
            let matching = approvals.filter {
                ($0["callID"] as? String).flatMap(UUID.init(uuidString:)) == call.id
                    && $0["expectedAction"] as? String == "Allow"
            }
            try uiRequire(matching.count == 1, "executed-change-missing-its-own-native-approval")
            let entry = try XCTUnwrap(matching.first)
            try uiRequire(entry["scope"] as? String == String(describing: scope)
                && entry["tool"] as? String == call.name
                && entry["operatorAcknowledged"] as? Bool == true
                && entry["requestResolved"] as? Bool == true
                && (entry["requestID"] as? String).flatMap(UUID.init(uuidString:)) != nil,
                "executed-change-native-approval-scope-or-observation-mismatch")
            let recordedCall = try JSONDecoder().decode(AgentRuntime.ToolCall.self,
                from: JSONSerialization.data(withJSONObject: XCTUnwrap(entry["call"])))
            try uiRequire(recordedCall == call, "executed-change-approval-arguments-mismatch")
            // The external ACK alone cannot establish approval or execution.
            // Require the observed request to have left the UI AND the exact
            // canonical call to have a successful real provider result. Native
            // screenshots/AX still establish which button the operator used;
            // the final receipt explicitly requires that independent evidence.
            let result = try XCTUnwrap(state.contextState.exchanges.first { $0.call == call }?.result)
            try uiRequire(result.callID == call.id && result.toolName == call.name
                && result.providerWasInvokedStorage == true && result.outcomeKindStorage == .succeeded
                && result.error == nil, "native-approval-has-no-exact-successful-effect")
        }

        func verifyCommandCards(state: AgentRuntime.AgentState) throws {
            let fresh = SwiftData.ModelContext(context.container)
            fresh.autosaveEnabled = false
            let saved = try XCTUnwrap(fresh.fetch(FetchDescriptor<ChatThread>()).first { $0.id == thread.id })
            // Read through the independent context; do not save live settings
            // here to make the persistence oracle pass.
            try verifyGenerationSettings(saved)
            for command in state.toolHistory where command.projectCommandReceipt != nil {
                let messages = saved.messages.filter { $0.isTool && $0.toolName == "run_project_command"
                    && $0.toolCallIdentifier.flatMap(UUID.init(uuidString:)) == command.callID }
                try uiRequire(messages.count == 1, "durable-exact-command-card-required")
                let feedback = try XCTUnwrap(messages.first?.toolCommandFeedback)
                try uiRequire(feedback.receipt == command.projectCommandReceipt
                    && feedback.outcomeKind == command.outcomeKind && feedback.processMayHaveStarted
                    && feedback.testCountSource == .swiftPMStructuredArtifacts,
                    "durable-card-feedback-does-not-match-command-receipt")
                if PhysicalCodingUIFixture.isGreen(command.projectCommandReceipt) {
                    try uiRequire(feedback.cardResult == "1/1 passed", "green-card-typed-count-mismatch")
                } else {
                    try uiRequire(!feedback.outcomeKind.isSuccess && feedback.cardResult == "0/1 passed · failed",
                                  "red-card-shown-as-success-or-wrong-count")
                }
            }
        }

        func verifyRollback() throws {
            let fixture = try XCTUnwrap(fixture)
            try fixture.verifyFrozenInputs()
            try uiRequire(try Data(contentsOf: fixture.root.appendingPathComponent(PhysicalCodingUIFixture.sourcePath))
                == Data(PhysicalCodingUIFixture.originalSource.utf8), "rollback-did-not-restore-exact-tracked-bytes")
            try uiRequire(!FileManager.default.fileExists(atPath: fixture.root.appendingPathComponent(PhysicalCodingUIFixture.newPath).path),
                          "rollback-did-not-remove-created-file")
            let fresh = SwiftData.ModelContext(context.container)
            fresh.autosaveEnabled = false
            let saved = try XCTUnwrap(fresh.fetch(FetchDescriptor<ChatThread>()).first { $0.id == thread.id })
            // Read through the independent context; do not save live settings
            // here to make the persistence oracle pass.
            try verifyGenerationSettings(saved)
            try uiRequire(saved.fileCheckpoints.count == 2 && saved.fileCheckpoints.allSatisfy { $0.restoredAt != nil }
                && Set(saved.fileCheckpoints.map(\.relativePath)) == Set(PhysicalCodingUIFixture.allowedPaths),
                "rollback-metadata-not-durable")
            try uiRequire(saved.messages.contains { $0.toolName == "checkpoint_rollback" }, "native-rollback-tool-message-missing")
        }

        func durableState(status: AgentRunStatus) throws -> AgentRuntime.AgentState {
            let fresh = SwiftData.ModelContext(context.container)
            fresh.autosaveEnabled = false
            let records = try fresh.fetch(FetchDescriptor<AgentRunRecord>())
            let record = try onlyRecord()
            try uiRequire(records.count == 1 && records[0].id == record.id && records[0].status == status,
                          "same-task-status-not-durable")
            return try XCTUnwrap(records[0].runtimeState)
        }

        func onlyRecord() throws -> AgentRunRecord {
            try uiRequire(thread.runRecords.count == 1, "exactly-one-durable-native-task-required")
            return try XCTUnwrap(thread.runRecords.first)
        }

        /// Observe the real production picker; never create, configure or accept
        /// a panel on the operator's behalf. Only failed-test cleanup may cancel
        /// the exact retained panel, after recording the failure.
        func beginObservingProjectPanel() {
            projectPanelObserver = NotificationCenter.default.addObserver(
                forName: NSWindow.didBecomeKeyNotification, object: nil, queue: .main
            ) { [weak self] notification in
                guard let panel = notification.object as? NSOpenPanel else { return }
                MainActor.assumeIsolated {
                    guard let self, self.phase.hasSuffix("-project-folder"),
                          self.observedProjectPanel == nil,
                          panel.canChooseDirectories, !panel.canChooseFiles,
                          !panel.allowsMultipleSelection,
                          panel.message == "Choose a project. File changes and commands ask before running."
                    else { return }
                    self.observedProjectPanel = panel
                    self.projectPanelEvidence = ["windowNumber": panel.windowNumber,
                        "observedHostPID": ProcessInfo.processInfo.processIdentifier,
                        "observedAtEpochSeconds": Date().timeIntervalSince1970,
                        "panelClass": "NSOpenPanel", "message": panel.message ?? "",
                        "canChooseDirectories": panel.canChooseDirectories,
                        "canChooseFiles": panel.canChooseFiles,
                        "allowsMultipleSelection": panel.allowsMultipleSelection]
                }
            }
        }

        func verifyProjectPanelSelection(image: URL, accessibility: URL) throws {
            let fixture = try XCTUnwrap(fixture)
            let panel = try XCTUnwrap(observedProjectPanel, "Actual NSOpenPanel presentation was not observed")
            try uiRequire(!panel.isVisible && panel.url?.standardizedFileURL == fixture.root
                && thread.projectBookmarkData != nil, "actual-native-panel-selection-not-confirmed")
            for path in [image, accessibility] {
                try uiRequire(path == path.resolvingSymlinksInPath(), "symlinked-project-panel-evidence-refused")
            }
            let png = try BoundedFileReader.read(at: image, maximumBytes: 8 * 1024 * 1024)
            let ax = try BoundedFileReader.read(at: accessibility, maximumBytes: 256 * 1024)
            try uiRequire(!png.isTruncated && png.data.starts(with: [137, 80, 78, 71, 13, 10, 26, 10])
                && NSBitmapImageRep(data: png.data) != nil, "fresh-external-panel-png-required")
            try uiRequire(!ax.isTruncated && String(data: ax.data, encoding: .utf8)?
                .contains("Choose a project. File changes and commands ask before running.") == true,
                "fresh-external-panel-accessibility-evidence-required")
            projectPanelEvidence.merge(["selectedURL": panel.url?.path ?? "",
                "screenshotPath": image.path, "screenshotSHA256": SHA256.hash(data: png.data).map { String(format: "%02x", $0) }.joined(),
                "accessibilityPath": accessibility.path, "accessibilitySHA256": SHA256.hash(data: ax.data).map { String(format: "%02x", $0) }.joined(),
                "externalVisualReviewRequired": true], uniquingKeysWith: { _, new in new })
            nativeProjectPanelVerified = true
            if let observer = projectPanelObserver { NotificationCenter.default.removeObserver(observer) }
            projectPanelObserver = nil
            observedProjectPanel = nil
        }

        func verifyWorkspaceMode() throws {
            let fixture = try XCTUnwrap(fixture)
            try uiRequire(thread.agentMode && thread.projectContextEnabled && thread.workspaceAccessMode == .askEveryTime
                && ProjectAccessPolicy.intent(for: thread) == .askBeforeChanges,
                          "native-file-agent-and-ask-mode-required")
            try uiRequire(try AgentRuntime.WorkspaceRootBinding.capture(path: XCTUnwrap(thread.projectPath)) == fixture.workspaceBinding,
                          "native-selected-workspace-mismatch")
        }

        func check() throws {
            try Task.checkCancellation()
            try uiRequire(ContinuousClock.now < deadline, "native-coding-overall-deadline")
            try uiRequire(window?.isVisible == true, "owned-native-window-closed")
            try uiRequire(output == output.resolvingSymlinksInPath() && artifacts == artifacts.resolvingSymlinksInPath(),
                          "owned-evidence-path-changed")
            try fixture?.verifyFrozenInputs()
            try uiRequire(store.threads.count == 1 && store.threads.first === thread
                && thread.runRecords.count <= 1 && !thread.councilEnabled
                && !thread.userMemoryEnabled && !thread.agentInstructionsEnabled && !thread.projectMemoryEnabled
                && thread.workspaceAccessMode == .askEveryTime
                && runtime.computerApps.access(for: thread.runtimeDescriptor) == nil,
                "unexpected-conversation-permission-or-memory-activity")
            if let model {
                try uiRequire(library?.selectedModel?.id == model.id, "selected-model-changed")
                if let loaded = engine.loadedModel { try uiRequire(loaded.id == model.id, "unexpected-loaded-model") }
            }
            if engine.phase == .loading {
                try uiRequire(!readyToSend, "unexpected-model-reload-during-native-task")
                nativeLoadObserved = true
            }
            if readyToSend {
                try uiRequire(nativeProjectPanelVerified, "native-project-panel-proof-required")
                try verifyWorkspaceMode()
                try verifyGenerationSettings()
            }
            if let stopped = thread.runRecords.first(where: {
                [.failed, .cancelled, .pausedResumable, .pausedForContext, .interruptedByShutdown].contains($0.status)
            }) { throw PhysicalCodingUIFailure("native-run-ended-\(stopped.status.rawValue)") }
            if Date().timeIntervalSince(lastHeartbeat) >= 2 {
                lastHeartbeat = Date()
                try write(snapshot(), to: output.appendingPathComponent("progress.json"))
                if let state = thread.runRecords.first?.runtimeState { try preserveState(state, name: "progress-runtime-state.json") }
            }
        }

        func acknowledge(_ name: String, instructions: String, extra: [String: Any] = [:]) async throws {
            let stage = String(format: "%02d", stages.count + 1) + "-" + name
            phase = stage
            let ack = output.appendingPathComponent("ack-\(stage).txt")
            try uiRequire(!FileManager.default.fileExists(atPath: ack.path), "fresh-native-ack-required")
            let exact = "ACK \(stage)\n"
            let details: [String: Any] = ["status": "awaiting-operator", "stage": stage,
                "instructions": instructions, "acknowledgementPath": ack.path, "acknowledgementExactUTF8": exact,
                "operatorUIObservationRequired": true, "stageTimeoutSeconds": 300,
                "prompt": PhysicalCodingUIFixture.prompt]
            try write(snapshot().merging(details, uniquingKeysWith: { _, new in new })
                .merging(extra, uniquingKeysWith: { _, new in new }), to: checkpoint)
            print("[PhysicalCodingUI] STAGE: \(stage)")
            let until = ContinuousClock.now.advanced(by: .seconds(300))
            while !FileManager.default.fileExists(atPath: ack.path) {
                try check()
                try uiRequire(ContinuousClock.now < until, "\(stage)-operator-deadline")
                try await Task.sleep(for: .milliseconds(100))
            }
            try check()
            try uiRequire(ack == ack.resolvingSymlinksInPath(), "symlinked-native-ack-refused")
            let data = try BoundedFileReader.read(at: ack, maximumBytes: 128)
            try uiRequire(!data.isTruncated && data.data == Data(exact.utf8), "exact-native-ack-required")
            stages.append(["stage": stage, "instructions": instructions, "acknowledgementPath": ack.path,
                           "elapsedSeconds": Date().timeIntervalSince(started)])
            try write(snapshot().merging(["status": "observing", "stage": stage], uniquingKeysWith: { _, new in new }), to: checkpoint)
        }

        func waitUntil(_ failure: String, condition: () -> Bool) async throws {
            let until = ContinuousClock.now.advanced(by: .seconds(300))
            while !condition() {
                try check()
                try uiRequire(ContinuousClock.now < until, failure)
                try await Task.sleep(for: .milliseconds(100))
            }
            try check()
        }

        func approvalSnapshot(_ request: ApprovalRequest, call: AgentRuntime.ToolCall) throws -> [String: Any] {
            ["requestID": request.id.uuidString, "supervisorRunID": String(describing: request.runID),
             "callID": call.id.uuidString, "scope": String(describing: request.scope), "tool": call.name,
             "title": request.title, "detail": request.detail,
             "call": try JSONSerialization.jsonObject(with: JSONEncoder().encode(call))]
        }

        func freezeExpectedGenerationSettings() {
            // Detached value specimen only. The chat keeps its default sampling;
            // the package's recommendation applies at generation time
            // (GenerationPolicy.followingModelSampling), not by copying.
            let expected = ChatThread()
            expected.maxTokens = 4096
            expected.kvCacheMode = .off
            expectedGenerationSettings = ChatGenerationSettings(thread: expected)
        }

        func verifyGenerationSettings(_ savedThread: ChatThread? = nil) throws {
            let checked = savedThread ?? thread
            let expected = try XCTUnwrap(expectedGenerationSettings)
            try uiRequire(ChatGenerationSettings(thread: checked) == expected
                && checked.historyLimit == ChatGenerationDefaults.historyLimit
                && checked.reasoningStrength == modelKey.reasoningStrength
                && checked.thinkingEnabled == (modelKey.reasoningStrength != .none)
                && !checked.automaticCompactionEnabled && !checked.automaticLongTaskContinuation
                && checked.activeCompactionSummary == nil && checked.compactedThroughTimestamp == nil
                && checked.compactionCount == 0 && checked.automaticCompactionTriggerRatio == 15.0 / 16.0,
                "owned-native-generation-or-history-settings-drifted")
        }

        func generationValues(_ value: ChatGenerationSettings) -> [String: Any] {
            ["temperature": value.temperature, "topP": value.topP, "topK": value.topK,
             "minP": value.minP, "seed": value.seed,
             "repetitionPenalty": value.repetitionPenalty, "repetitionContextSize": value.repetitionContextSize,
             "presencePenalty": value.presencePenalty, "presenceContextSize": value.presenceContextSize,
             "frequencyPenalty": value.frequencyPenalty, "frequencyContextSize": value.frequencyContextSize,
             "maxTokens": value.maxTokens, "quantizedKV": value.quantizedKV,
             "kvCacheMode": value.kvCacheMode.rawValue, "kvGroupSize": value.kvGroupSize,
             "quantizedKVStart": value.quantizedKVStart, "maxKVSize": value.maxKVSize]
        }

        func snapshot() -> [String: Any] {
            ["phase": phase, "hostPID": ProcessInfo.processInfo.processIdentifier, "windowTitle": title,
             "modelKey": modelKey.rawValue, "selectedModel": modelKey.displayName,
             "fixtureDirectory": artifacts.path, "workspace": fixture?.root.path ?? "",
             "threadID": thread.id.uuidString, "taskID": runID?.uuidString ?? "",
             "elapsedSeconds": Date().timeIntervalSince(started),
             "remainingOverallSeconds": max(0, TimeInterval(timeout) - Date().timeIntervalSince(started)),
             "enginePhase": String(describing: engine.phase), "modelLoaded": engine.isModelLoaded,
             "generationStreamStarts": engine._generationStreamStartCountForTesting,
             "runStatuses": thread.runRecords.map { $0.status.rawValue },
             "runError": thread.runRecords.first?.lastError ?? "",
             "pendingApprovalID": controller.pendingApproval?.id.uuidString ?? "",
             "pendingApprovalTitle": controller.pendingApproval?.title ?? "",
             "engineError": engine.errorMessage ?? "", "workspaceMode": thread.workspaceAccessMode.rawValue,
             "thinkingEnabled": thread.thinkingEnabled, "reasoningStrength": thread.reasoningStrength.rawValue,
             "maxTokens": thread.maxTokens, "modelSelectionMethod": "explicit injected one-model catalog",
             "generationSettings": generationValues(ChatGenerationSettings(thread: thread)),
             "expectedAfterModelAdoption": expectedGenerationSettings.map { generationValues($0) } ?? [:],
             "historyLimit": thread.historyLimit, "automaticCompactionEnabled": thread.automaticCompactionEnabled,
             "automaticCompactionTriggerRatio": thread.automaticCompactionTriggerRatio,
             "automaticLongTaskContinuation": thread.automaticLongTaskContinuation,
             "compactionCount": thread.compactionCount,
             "controllerBenchmarkTemperature": ChatGenerationDefaults.temperature,
             "nativeSamplingScope": "Owned factory settings plus actual ProjectControl model recommendation for temperature/topP/topK; separate from the controller benchmark at 0.7. Driver terminal/recovery pass policies remain unchanged.",
             "nativeModelLoadObserved": nativeLoadObserved,
             "nativeProjectPanelVerified": nativeProjectPanelVerified,
             "projectSelectionMethod": "ProjectControl Choose folder → NSOpenPanel",
             "projectPanelEvidence": projectPanelEvidence]
        }

        func preserveState(_ state: AgentRuntime.AgentState, name: String) throws {
            let data = try JSONEncoder().encode(state)
            try uiRequire(data.count <= 4 * 1024 * 1024, "native-runtime-evidence-bound")
            try data.write(to: artifacts.appendingPathComponent(name), options: .atomic)
        }

        func cleanup(failure: Error?) async {
            if let observer = projectPanelObserver { NotificationCenter.default.removeObserver(observer) }
            projectPanelObserver = nil
            // runModal owns a separate application-modal loop; closing the
            // ContentView host does not prove that this picker has unwound.
            // Retain only the actual panel observed during this test's stage.
            let ownedPanel = observedProjectPanel
            let ownedPanelChildren = ownedPanel.map { $0.sheets + ($0.childWindows ?? []) } ?? []
            func panelJoined() -> Bool {
                guard let ownedPanel else { return true }
                return !ownedPanel.isVisible && NSApp.modalWindow !== ownedPanel
                    && ownedPanelChildren.allSatisfy { !$0.isVisible && NSApp.modalWindow !== $0 }
            }
            if failure != nil, let ownedPanel, !panelJoined() {
                projectPanelEvidence["failureCleanupCancelRequested"] = true
                projectPanelEvidence["failureCleanupWindowNumber"] = ownedPanel.windowNumber
                // Cancellation cannot select a folder or satisfy the missing
                // operator ACK, native selection proof or workflow assertions.
                ownedPanel.cancel(nil)
                let until = ContinuousClock.now.advanced(by: .seconds(2))
                while !panelJoined(), ContinuousClock.now < until {
                    // Cleanup must also yield when the test Task was cancelled.
                    // A cancelled Task.sleep would spin instead of unwinding AppKit.
                    await withCheckedContinuation { continuation in
                        DispatchQueue.main.asyncAfter(deadline: .now() + 0.05) {
                            continuation.resume()
                        }
                    }
                }
                if !panelJoined() { cleanupFailure = "owned-project-panel-cancel-not-joined" }
            }
            await controller.stopAndWait(using: runtime)
            do { try await runtime.shutdown() }
            catch { cleanupFailure = [cleanupFailure, String(describing: error)].compactMap { $0 }.joined(separator: "; ") }
            if let window {
                for sheet in window.sheets { window.endSheet(sheet); sheet.orderOut(nil) }
                window.contentView = nil
                window.close()
            }
            cleanupJoined = cleanupFailure == nil && !controller.isActive(thread: thread)
                && controller.pendingApproval == nil && !runtime.runSupervisor.hasActiveRun
                && !runtime.runtimeOperationActive && !engine.isModelLoaded && !runtime.computerApps.isRunning
                && window?.isVisible != true && panelJoined()
            projectPanelEvidence["failureCleanupPanelJoined"] = panelJoined()
            observedProjectPanel = nil
        }

        func finish(failure: Error?) throws {
            let success = failure == nil && nativeProjectPanelVerified && completedVerified && rollbackVerified && cleanupJoined
            if let state = thread.runRecords.first?.runtimeState { try preserveState(state, name: "final-runtime-state.json") }
            var receipt = snapshot()
            receipt.merge(["kind": "native-ContentView-physical-coding-Send-approval-PauseResume-worktreeRollback",
                "status": success ? "passed" : "failed", "failure": failure.map { String(describing: $0) } ?? "",
                "cleanupFailure": cleanupFailure ?? "", "cleanupJoined": cleanupJoined,
                "stages": stages, "approvals": approvals, "packageFingerprint": fingerprint ?? "",
                "pauseVerified": pauseVerified, "resumeVerified": resumeVerified,
                "completedVerified": completedVerified, "rollbackVerified": rollbackVerified,
                "operatorUIEvidenceRequired": true, "productionDatabaseOpened": false,
                "ownerWindowsClosed": false, "restartRecoveryClaimed": false,
                "setupMethod": "owned fixture, settings and model catalog programmatic; model picker Load/Thinking, Project NSOpenPanel selection, strict access menu, Send, permissions, Pause, Resume and checkpoint restore native",
                "rollbackScope": "worktree only; staged index retained"], uniquingKeysWith: { _, new in new })
            try write(receipt, to: result, initial: true)
            try write(["status": success ? "passed" : "failed", "stage": "finished", "resultPath": result.path,
                       "cleanupJoined": cleanupJoined], to: checkpoint)
            try uiRequire(success, "native-physical-coding-acceptance-failed")
        }
    }

    private struct Catalog: ModelCatalogScanning {
        let model: DiscoveredModel
        func scan(roots: [URL]) async throws -> ModelCatalogSnapshot { .init(models: [model]) }
    }

    private static func ownedDirectory(_ path: String) throws -> URL {
        let repository = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().resolvingSymlinksInPath()
        let allowed = repository.appendingPathComponent(".local", isDirectory: true).pathComponents
        let directory = URL(fileURLWithPath: path, isDirectory: true).standardizedFileURL
        try uiRequire(path.hasPrefix("/") && directory == directory.resolvingSymlinksInPath()
            && directory.pathComponents.count > allowed.count
            && Array(directory.pathComponents.prefix(allowed.count)) == allowed
            && (try? directory.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true,
            "existing-canonical-repository-local-output-required")
        return directory
    }
}

private struct PhysicalCodingUIFailure: Error, CustomStringConvertible {
    let description: String
    init(_ description: String) { self.description = description }
}

private func uiRequire(_ condition: Bool, _ failure: String) throws {
    guard condition else { throw PhysicalCodingUIFailure(failure) }
}

private func write(_ object: [String: Any], to url: URL, initial: Bool = false) throws {
    try JSONSerialization.data(withJSONObject: object, options: [.prettyPrinted, .sortedKeys])
        .write(to: url, options: initial ? .withoutOverwriting : .atomic)
}

// Exact disposable source/prompt and receipt predicates shared by specification
// with PhysicalModelCodingWorkflowTests. This copy never automates UI approvals.
private enum PhysicalCodingUIModel: String {
    case agents, muse, nemotron, ornith, qwen
    var displayName: String {
        switch self {
        case .agents: "Agents-A1-4B"
        case .muse: "Muse-Glimmer-30B-GGUF"
        case .nemotron: "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-4bit"
        case .ornith: "Ornith-1.5-9B-MLX-4bit"
        case .qwen: "Qwen3.8-27B-4bit"
        }
    }
    var format: ModelPackageFormat { self == .muse ? .gguf : .mlxSafetensors }
    var reasoningStrength: ReasoningStrength { self == .muse ? .low : .none }
}

private enum PhysicalCodingUIApproval: String { case approve, deny, pauseForResume }

private struct PhysicalCodingUIFixture: Sendable {
    let root: URL
    let artifacts: URL
    let workspaceBinding: AgentRuntime.WorkspaceRootBinding
    let frozenInputs: [String: Data]
    static let packagePath = "Packages/CodingFixture"
    static let manifestPath = packagePath + "/Package.swift"
    static let sourcePath = packagePath + "/Sources/CodingFixture/Greeting.swift"
    static let newPath = packagePath + "/Sources/CodingFixture/GreetingFormatter.swift"
    static let testPath = packagePath + "/Tests/CodingFixtureTests/CodingFixtureTests.swift"
    static let filter = "CodingFixtureTests/testGreeting"
    static let allowedPaths = [sourcePath, newPath]
    static let originalSource = """
        public enum Greeting {
            public static func message(name: String) -> String {
                "Hello, " + name
            }
        }

        """
    static let fixedSource = """
        public enum Greeting {
            public static func message(name: String) -> String {
                GreetingFormatter.format(name: name)
            }
        }

        """
    static let newSource = """
        import Foundation

        enum GreetingFormatter {
            static func format(name: String) -> String {
                "Hello, " + name.trimmingCharacters(in: .whitespacesAndNewlines) + "!"
            }
        }

        """
    static let command: [String: JSONValue] = [
        "kind": .string("swift"), "path": .string(manifestPath),
        "action": .string("test"), "configuration": .string("debug"), "filter": .string(filter),
    ]
    static var prompt: String {
        """
        Repair this disposable Swift package using the tools, in the exact order below.
        Allowed mutation paths: `\(sourcePath)`, `\(newPath)`.
        Call read_file for `\(sourcePath)`.
        Call read_file for `\(testPath)`.
        Run `cd \(packagePath) && swift test --filter \(filter)`.
        Exactly 1 test must pass.
        First execute that focused test BEFORE changing either file, and observe its real failing assertion.
        Then use edit_file on the EXISTING \(sourcePath), replacing only the expression "Hello, " + name with GreetingFormatter.format(name: name).
        Create \(newPath) using write_file with exactly the following content, including the final newline:
        ```swift
        \(newSource.dropLast())
        ```
        Do not change Package.swift, tests, Git configuration, memory, or any other source.
        Then git_add both allowed files. Then call git_diff with scope=staged and inspect both patches.
        The owner may pause at this read-only approval and Resume the same run. Continue that same task after Resume.
        Finally execute the same focused Swift test again, obtain one real passing test, and only then answer briefly.
        Use run_project_command kind=swift, path=\(manifestPath), action=test, configuration=debug, filter=\(filter).
        No shell, other commands, git_commit, git_restore, or model/package writes are authorized.
        """
    }

    static func make(in artifacts: URL) async throws -> Self {
        let root = artifacts.appendingPathComponent("workspace", isDirectory: true).resolvingSymlinksInPath()
        let manifest = """
            // swift-tools-version: 6.0
            import PackageDescription
            let package = Package(
                name: "CodingFixture",
                products: [.library(name: "CodingFixture", targets: ["CodingFixture"])],
                targets: [.target(name: "CodingFixture"), .testTarget(name: "CodingFixtureTests", dependencies: ["CodingFixture"])]
            )

            """
        let tests = """
            import XCTest
            @testable import CodingFixture
            final class CodingFixtureTests: XCTestCase {
                func testGreeting() {
                    XCTAssertEqual(Greeting.message(name: "  Ada\\n"), "Hello, Ada!")
                }
            }

            """
        let frozen = [manifestPath: Data(manifest.utf8), testPath: Data(tests.utf8), ".gitignore": Data("**/.llmini-build/\n**/.build/\n".utf8)]
        for (path, data) in frozen.merging([sourcePath: Data(originalSource.utf8)], uniquingKeysWith: { first, _ in first }) {
            let file = root.appendingPathComponent(path)
            try FileManager.default.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
            try data.write(to: file, options: .withoutOverwriting)
        }
        let binding = try AgentRuntime.WorkspaceRootBinding.capture(path: root.path)
        let fixture = Self(root: root, artifacts: artifacts, workspaceBinding: binding, frozenInputs: frozen)
        _ = try await fixture.git(["init", "-q"], label: "fixture-git-init")
        _ = try await fixture.git(["add", "--", ".gitignore", manifestPath, sourcePath, testPath], label: "fixture-git-add")
        _ = try await fixture.git(["-c", "user.name=Disposable Fixture", "-c", "user.email=fixture@example.invalid", "commit", "--no-gpg-sign", "-qm", "Disposable fixture baseline"], label: "fixture-git-commit")
        let tracked = try await fixture.git(["show", "HEAD:" + sourcePath], label: "fixture-tracked-original")
        guard Data(tracked.utf8) == Data(originalSource.utf8) else { throw PhysicalCodingUIFailure("existing-source-not-tracked-with-exact-baseline") }
        return fixture
    }

    func verifyFrozenInputs() throws {
        guard try AgentRuntime.WorkspaceRootBinding.capture(path: root.path) == workspaceBinding else {
            throw PhysicalCodingUIFailure("fixture-workspace-identity-changed")
        }
        for (path, expected) in frozenInputs {
            guard try Data(contentsOf: root.appendingPathComponent(path)) == expected else { throw PhysicalCodingUIFailure("frozen-fixture-input-changed-\(path)") }
        }
    }
    func matchesApprovalWorkspace(_ detail: String) -> Bool {
        detail.hasPrefix("Workspace: \(ApprovalTextSanitizer.escaped(workspaceBinding.path))\n")
            && (try? AgentRuntime.WorkspaceRootBinding.capture(path: root.path)) == workspaceBinding
    }
    func sourceContents() throws -> String { try String(contentsOf: root.appendingPathComponent(Self.sourcePath), encoding: .utf8) }
    func newContents() throws -> String? {
        let url = root.appendingPathComponent(Self.newPath)
        return FileManager.default.fileExists(atPath: url.path) ? try String(contentsOf: url, encoding: .utf8) : nil
    }
    static func isExactCommand(_ call: AgentRuntime.ToolCall) -> Bool {
        guard call.name == "run_project_command",
              Set(call.arguments.keys).isSubset(of: Set(command.keys).union(["arguments"])),
              call.arguments["arguments"] == nil || call.arguments["arguments"] == .array([])
        else { return false }
        return command.allSatisfy { key, value in
            key == "configuration" ? (call.arguments[key] == nil || call.arguments[key] == value) : call.arguments[key] == value
        }
    }
    static func isRed(_ receipt: AgentRuntime.ProjectCommandReceipt?) -> Bool {
        guard let receipt else { return false }
        return receipt.commandKind == "swift" && receipt.packageManifestPath == manifestPath
            && receipt.testFilter == filter && receipt.action == "test" && receipt.configuration == "debug"
            && receipt.terminationSignal == nil && receipt.processExitStatus != nil && receipt.processExitStatus != 0
            && receipt.executedTests == 1 && receipt.passedTests == 0 && receipt.workspaceEffect == .unchanged
    }
    static func isGreen(_ receipt: AgentRuntime.ProjectCommandReceipt?) -> Bool {
        guard let receipt else { return false }
        return receipt.commandKind == "swift" && receipt.packageManifestPath == manifestPath
            && receipt.testFilter == filter && receipt.configuration == "debug" && receipt.testSucceeded
            && receipt.executedTests == 1 && receipt.passedTests == 1 && receipt.workspaceEffect == .unchanged
    }
    static func isExactMutation(_ call: AgentRuntime.ToolCall, current: String?) -> Bool {
        guard let path = call.arguments["path"]?.asString(), allowedPaths.contains(path) else { return false }
        let expected = path == sourcePath ? fixedSource : newSource
        switch call.name {
        case "write_file":
            return path == newPath && current == nil && Set(call.arguments.keys) == ["path", "content"]
                && call.arguments["content"]?.asString() == expected
        case "edit_file":
            guard path == sourcePath, let current,
                  Set(call.arguments.keys) == ["path", "old_string", "new_string"],
                  let old = call.arguments["old_string"]?.asString(), !old.isEmpty,
                  let new = call.arguments["new_string"]?.asString(), current.components(separatedBy: old).count == 2
            else { return false }
            return current.replacingOccurrences(of: old, with: new) == expected
        default: return false
        }
    }
    static func isExactNextMutation(_ call: AgentRuntime.ToolCall, source: String, created: String?) -> Bool {
        // The prompt requires editing the existing source before creating the
        // formatter. Exact payloads alone cannot establish this sequencing.
        guard created == nil else { return false }
        switch call.name {
        case "edit_file":
            return source == originalSource && isExactMutation(call, current: source)
        case "write_file":
            return source == fixedSource && isExactMutation(call, current: created)
        default:
            return false
        }
    }
    static func hasOrderedChangedMutations(_ receipts: [MutationReceipt]) -> Bool {
        // The runtime appends committed receipts in tool-execution order. Do
        // not sort timestamps: doing so could hide reordered durable evidence.
        let changed = receipts.filter(\.changedContents)
        guard changed.count == 2,
              changed.map(\.relativePath) == allowedPaths,
              Set(changed.map(\.callID)).count == 2
        else { return false }
        return !changed[0].createdFile && changed[1].createdFile
            && changed[0].committedAt <= changed[1].committedAt
    }
    func hasSuccessfulStagedDiff(_ state: AgentRuntime.AgentState) -> Bool {
        state.contextState.exchanges.contains {
            $0.call.name == "git_diff" && $0.call.arguments["scope"]?.asString() == "staged"
                && $0.result?.outcomeKindStorage == .succeeded && $0.result?.providerWasInvokedStorage == true
                && $0.result?.error == nil && $0.result?.content.contains("Greeting.swift") == true
                && $0.result?.content.contains("GreetingFormatter.swift") == true
        }
    }
    @MainActor
    func approval(request: ApprovalRequest, call: AgentRuntime.ToolCall, state: AgentRuntime.AgentState, alreadyPaused: Bool) throws -> PhysicalCodingUIApproval {
        try verifyFrozenInputs()
        let source = try sourceContents()
        let created = try newContents()
        let sawRed = state.toolHistory.contains { Self.isRed($0.projectCommandReceipt) }
        let ready = source == Self.fixedSource && created == Self.newSource
        switch request.scope {
        case .fileMutation:
            return sawRed && Self.isExactNextMutation(call, source: source, created: created) ? .approve : .deny
        case .commandExecution:
            guard Self.isExactCommand(call), matchesApprovalWorkspace(request.detail) else { return .deny }
            return (source == Self.originalSource && created == nil)
                || (ready && alreadyPaused && hasSuccessfulStagedDiff(state)) ? .approve : .deny
        case .gitMutation:
            guard call.name == "git_add", ready, sawRed,
                  Set(call.arguments.keys) == ["paths"],
                  let paths = call.arguments["paths"]?.asStringArray(), Set(paths) == Set(Self.allowedPaths), paths.count == 2,
                  matchesApprovalWorkspace(request.detail) else { return .deny }
            return .approve
        case .gitRead:
            guard matchesApprovalWorkspace(request.detail) else { return .deny }
            if call.name == "git_diff", call.arguments == ["scope": .string("staged")] {
                guard ready, state.toolHistory.contains(where: { $0.toolName == "git_add" && $0.outcomeKindStorage == .succeeded }) else { return .deny }
                return alreadyPaused ? .approve : .pauseForResume
            }
            return ["git_status", "git_repository_info"].contains(call.name) && call.arguments.isEmpty ? .approve : .deny
        default: return .deny
        }
    }

    /// Fixed fixture bootstrap/read-only inspection only. Never accepts model
    /// argv. No shell, inherited Git configuration, hooks, signing or network.
    func git(_ arguments: [String], label: String) async throws -> String {
        let process = Process()
        TestProcessRegistry.shared.register(process)
        process.executableURL = URL(fileURLWithPath: "/usr/bin/git")
        process.arguments = ["-c", "core.hooksPath=/dev/null", "-c", "commit.gpgSign=false", "-C", root.path] + arguments
        process.environment = ["PATH": "/usr/bin:/bin", "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_TERMINAL_PROMPT": "0"]
        let output = artifacts.appendingPathComponent(label + ".txt")
        FileManager.default.createFile(atPath: output.path, contents: nil)
        let handle = try FileHandle(forWritingTo: output)
        defer { try? handle.close() }
        process.standardOutput = handle
        process.standardError = handle
        try process.run()
        let deadline = Date().addingTimeInterval(30)
        while process.isRunning {
            if Task.isCancelled || Date() >= deadline {
                process.terminate()
                // This is only the fixed fixture Git child started above,
                // never an app, decoder or owner process. Join even on failure.
                let graceful = Date().addingTimeInterval(2)
                while process.isRunning && Date() < graceful {
                    try? await Task.sleep(for: .milliseconds(20))
                }
                if process.isRunning { _ = Darwin.kill(process.processIdentifier, SIGKILL) }
                let killed = Date().addingTimeInterval(2)
                while process.isRunning && Date() < killed {
                    try? await Task.sleep(for: .milliseconds(20))
                }
                guard !process.isRunning else { throw PhysicalCodingUIFailure("fixture-git-cleanup-not-joined") }
                throw PhysicalCodingUIFailure("fixture-git-timeout")
            }
            // Observe cancellation at the next loop boundary so the child is
            // terminated and joined instead of escaping through a thrown sleep.
            try? await Task.sleep(for: .milliseconds(20))
        }
        guard process.terminationStatus == 0 else { throw PhysicalCodingUIFailure("fixture-git-failed-\(label)") }
        return try String(contentsOf: output, encoding: .utf8)
    }
}
