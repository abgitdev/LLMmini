import AppKit
import Foundation
import SwiftData
import SwiftUI
import XCTest
@testable import LLMini

/// An external operator uses the production controls and records screenshots.
/// This fixture never clicks controls or writes its own acknowledgements. Its
/// model catalog is synthetic, its store/workspace are fresh, and no model or
/// command is executed. An external watchdog bounds native layout stalls.
final class RedesignUIAcceptanceTests: XCTestCase {
    @MainActor
    func testProjectAccessThinkingTranscriptAndCouncil() async throws {
        let environment = ProcessInfo.processInfo.environment
        guard environment["LLMINI_REDESIGN_UI_ACCEPTANCE"] == "1" else {
            throw XCTSkip("Explicit isolated redesign UI acceptance opt-in required")
        }
        guard environment["LLMINI_TEST_HOST"] == "1",
              environment["LLMINI_MATRIX_EXCLUSIVE_HOST"] == "1",
              let path = environment["LLMINI_REDESIGN_UI_OUTPUT"] else {
            throw Failure("exclusive-isolated-host-and-owned-output-required")
        }
        executionTimeAllowance = 900
        let harness = try Harness(output: Self.ownedDirectory(path))
        var failure: Error?
        do { try await harness.run() }
        catch { failure = error }
        await harness.cleanup()
        try harness.finish(failure: failure)
        if let failure { throw failure }
    }

    private struct Failure: Error, CustomStringConvertible {
        let description: String
        init(_ description: String) { self.description = description }
    }

    private struct Catalog: ModelCatalogScanning {
        let model: DiscoveredModel
        func scan(roots: [URL]) async throws -> ModelCatalogSnapshot {
            guard roots.isEmpty else { throw Failure("model-filesystem-scan-forbidden") }
            return ModelCatalogSnapshot(models: [model])
        }
    }

    private enum Stage: String, CaseIterable {
        case project = "00-choose-project"
        case chatOnly = "01-chat-only"
        case accessFailure = "02-access-failure"
        case accessRetry = "03-access-retry"
        case thinking = "04-model-thinking"
        case transcript = "05-transcript-compact"
        case newCouncil = "06-new-council"
        case councilStages = "07-council-stages"

        var acknowledgement: String { "ACK \(rawValue)\n" }
        var operation: String {
            switch self {
            case .project: "authorize project folder"
            case .chatOnly, .accessFailure, .accessRetry: "save project access"
            case .thinking: "save model thinking"
            case .transcript: "observe deterministic transcript"
            case .newCouncil: "create Council from visible menu"
            case .councilStages: "observe deterministic Council stages"
            }
        }
        var instructions: String {
            switch self {
            case .project:
                "Capture the initial fixture window: short Choose project control, one access menu, selected Synthetic UI model, and no separate Agent/Files/Thinking mode bar. Open Project and select exactly Redesign workspace under Recent projects; an additional isolated reference chat supplies this one recent entry. Do not choose Choose folder… or open an OS file panel. This stage covers the actual ProjectControl recent-project selection and atomic rebind; NSOpenPanel selection is outside this run's scope. Verify the short Redesign workspace name and Ask before changes access. Capture the result, then acknowledge. Do not send a message, select the reference chat, or choose any other folder."
            case .chatOnly:
                "Open the visible access menu and choose Chat only. Verify the menu selection and composer access label become Chat only while the selected project remains available. Capture this state, dismiss the popup, then acknowledge."
            case .accessFailure:
                "Open access and choose Ask before changes once. An injected save failure must leave Chat only selected and show a save project access error in the same popup. Capture both the error and compensated selection. Keep the popup open and acknowledge; do not retry before the next checkpoint."
            case .accessRetry:
                "In the same access popup, choose Ask before changes again. Verify it becomes the selected access, the error disappears, and the project stays selected. Capture the successful retry, dismiss the popup, then acknowledge."
            case .thinking:
                "Open the Synthetic UI model picker using the model control beside Send. Verify the synthetic model is selected and Thinking is inside this picker. Turn Thinking on once and verify its switch stays on without changing access. Capture the picker, dismiss it, then acknowledge. Do not load, unload, rescan or send."
            case .transcript:
                "The fixture has inserted a clearly labeled sample transcript; no model or command ran. At the current wide size, verify prose stays visible in order and the intervening tools and reasoning are folded, with one final answer footer. Expand the groups to see individual Reasoned, Read, Edited and declined command rows in order. Open one reasoning row and the tool Request/Response tabs to inspect the saved and declined receipts; capture them, then collapse them. Resize only this window to 920 points wide or narrower (minimum 700), verify the project/access/model/Send controls fit and the transcript remains readable, and capture the compact light appearance. Acknowledge only after both wide and compact observations."
            case .newCouncil:
                "In the sidebar New conversation options menu (the adjacent down arrow), choose Council. Verify one new Council conversation is selected and the empty state names Expert, Critic and Chair without a separate Council toggle in the composer. Capture it, then acknowledge. Do not change storage or send a message."
            case .councilStages:
                "The new Council now contains a clearly labeled synthetic receipt. Verify one compact Council complete row with View stages and one prominent Chair answer. Open View stages and inspect Expert, Critic and Chair summaries plus Copy details. Capture the expanded stages and the surrounding composer, then acknowledge. No model, command or external tool ran during this fixture."
            }
        }
    }

    @MainActor
    private final class Harness {
        let output: URL
        let fixture: URL
        let workspace: URL
        let store: ChatStore
        let thread: ChatThread
        let referenceThread: ChatThread
        let referenceSettings: ChatSettingsSnapshot
        let referenceBookmark: Data
        let referenceProjectIdentifier: String
        let context: ModelContext
        let runtime: RuntimeCoordinator
        let library: ModelLibrary
        let skills: AppSkillLibrary
        let personas: AppPersonaLibrary
        let controller: ChatController
        let model: DiscoveredModel
        let started = Date()
        let deadline = ContinuousClock.now.advanced(by: .seconds(880))
        let title = "LLMmini — redesign UI acceptance"
        var window: NSWindow?
        var council: ChatThread?
        var stageResults: [[String: Any]] = []
        var messageCounts: [UUID: Int] = [:]
        var cleanupJoined = false
        var completed = false
        var checkpoint: URL { output.appendingPathComponent("checkpoint.json") }
        var result: URL { output.appendingPathComponent("result.json") }

        init(output: URL) throws {
            self.output = output
            for name in ["checkpoint.json", "result.json"] + Stage.allCases.map({ "ack-\($0.rawValue).txt" }) {
                guard !FileManager.default.fileExists(atPath: output.appendingPathComponent(name).path) else {
                    throw Failure("fresh-checkpoint-result-and-acknowledgement-paths-required")
                }
            }
            fixture = output.appendingPathComponent("fixture-\(UUID().uuidString.lowercased())", isDirectory: true)
            try FileManager.default.createDirectory(at: fixture, withIntermediateDirectories: false)
            workspace = fixture.appendingPathComponent("Redesign workspace", isDirectory: true)
            try FileManager.default.createDirectory(at: workspace, withIntermediateDirectories: false)
            try Data("A harmless note for isolated native UI acceptance.\n".utf8)
                .write(to: workspace.appendingPathComponent("README.txt"), options: .withoutOverwriting)
            store = try ChatStore(localStoreURL: fixture.appendingPathComponent("Chats.store"))
            guard store.threads.isEmpty, store.persistenceError == nil else { throw Failure("fresh-owned-store-required") }
            thread = try store.createThread(mode: .local)
            thread.title = "Redesign acceptance"
            thread.agentMode = false
            thread.projectContextEnabled = false
            thread.agentInstructionsEnabled = false
            thread.userMemoryEnabled = false
            thread.projectMemoryEnabled = false
            thread.councilEnabled = false
            thread.reasoningStrength = .none
            thread.automaticCompactionEnabled = false
            thread.automaticLongTaskContinuation = false
            thread.kvCacheMode = .off
            thread.contextTokens = 37
            referenceThread = try store.createThread(mode: .local)
            referenceThread.title = "Project menu reference (fixture)"
            referenceThread.agentInstructionsEnabled = false
            referenceThread.userMemoryEnabled = false
            referenceThread.projectMemoryEnabled = false
            referenceThread.councilEnabled = false
            referenceThread.reasoningStrength = .none
            referenceThread.automaticCompactionEnabled = false
            referenceThread.automaticLongTaskContinuation = false
            referenceThread.kvCacheMode = .off
            try store.authorizeProjectRoot(
                WorkspaceRootValidator.validatedDirectory(workspace), for: referenceThread,
                projectAccessMode: .chatOnly, workspaceAccessMode: .trustReads
            )
            try store.saveLocalChanges()
            referenceSettings = ChatSettingsSnapshot(referenceThread)
            referenceBookmark = try XCTUnwrap(referenceThread.projectBookmarkData)
            referenceProjectIdentifier = try XCTUnwrap(referenceThread.projectIdentifierStorage)
            context = try XCTUnwrap(thread.modelContext)
            guard context.autosaveEnabled,
                  context.container.configurations.allSatisfy({ !$0.isStoredInMemoryOnly }) else {
                throw Failure("owned-durable-store-with-normal-autosave-required")
            }
            model = DiscoveredModel(name: "Synthetic UI model", inspection: .init(
                canonicalURL: fixture.appendingPathComponent("nonexistent-model"),
                format: .mlxSafetensors, architecture: "qwen3_5", kind: .llm,
                capabilities: .init(toolCalling: .declared, thinkingControl: .declared),
                weightLayout: .single("model.safetensors"), sizeBytes: 1,
                incompatibilities: [], preOpensThinking: false, directEntryCount: 1, isModelPackage: true
            ))
            let engine = LLMEngine(packageProbe: { _ in throw Failure("model-package-read-forbidden") },
                modelLoader: { _ in throw Failure("model-loading-forbidden") })
            engine._installLoadedMetadataForTesting(model, tokensPerSecond: 0, simulatesLoadedContainer: true)
            runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor(), memoryStore: PersistentMemoryStore())
            runtime.chatAccess = store.persistence
            controller = ChatController(persistence: store.persistence)
            library = ModelLibrary(rootPaths: [], persistRootPaths: false, scanner: Catalog(model: model))
            skills = AppSkillLibrary(rootURL: fixture.appendingPathComponent("skills", isDirectory: true))
            personas = AppPersonaLibrary(storageRootURL: fixture.appendingPathComponent("personas", isDirectory: true),
                                         mutationAllowed: { false })
            messageCounts[thread.id] = 0
            messageCounts[referenceThread.id] = 0
            guard skills.skills.isEmpty, personas.customPresets.isEmpty else { throw Failure("empty-owned-libraries-required") }
        }

        func run() async throws {
            await library.scan()
            guard library.models.map(\.id) == [model.id], library.selectedModel?.id == model.id else {
                throw Failure("synthetic-picker-model-required")
            }
            let content = ContentView(chatController: controller, applicationDelegate: ApplicationDelegate(),
                fixtureSelectedThreads: [thread], fixtureSidebarVisible: true)
                .environment(runtime).environment(library).environment(store)
                .environment(skills).environment(personas)
                .frame(minWidth: AppWindowLayoutPolicy.minimumWidth, minHeight: AppWindowLayoutPolicy.minimumHeight)
            let host = NSWindow(contentRect: NSRect(x: 70, y: 60, width: 1280, height: 850),
                styleMask: [.titled, .closable, .resizable, .fullSizeContentView], backing: .buffered, defer: false)
            host.isReleasedWhenClosed = false
            host.title = title
            host.titleVisibility = .hidden
            host.titlebarAppearsTransparent = true
            host.appearance = NSAppearance(named: .darkAqua)
            host.contentView = NSHostingView(rootView: content)
            window = host
            host.makeKeyAndOrderFront(nil)
            print("[RedesignUIAcceptance] PID: \(ProcessInfo.processInfo.processIdentifier); WINDOW: \(title)")
            print("[RedesignUIAcceptance] CHECKPOINT: \(checkpoint.path)")
            for stage in Stage.allCases {
                try check()
                if stage == .transcript { try seedTranscript(); host.appearance = NSAppearance(named: .aqua) }
                if stage == .councilStages { try seedCouncil() }
                let expected = expectedSettings(for: stage)
                if stage == .accessFailure { store.persistence.simulateSaveFailure(operation: stage.operation) }
                let ack = output.appendingPathComponent("ack-\(stage.rawValue).txt")
                try publish(stage: stage, ack: ack)
                try await waitForAcknowledgement(stage: stage, at: ack)
                if stage == .newCouncil {
                    guard store.threads.count == 3,
                          let created = store.threads.first(where: {
                              $0 !== thread && $0 !== referenceThread
                          }),
                          created.councilEnabled, !created.agentMode,
                          created.projectPath == nil, !created.projectContextEnabled,
                          created.messages.isEmpty, created.runRecords.isEmpty,
                          created.storageMode == .local else { throw Failure("new-council-not-created-in-owned-store") }
                    council = created
                    messageCounts[created.id] = 0
                }
                try check()
                guard ChatSettingsSnapshot(thread) == expected else { throw Failure("\(stage.rawValue)-live-state-mismatch") }
                if stage == .transcript {
                    guard let width = window?.frame.width, width >= 700, width <= 1000 else {
                        throw Failure("compact-window-width-not-observed")
                    }
                }
                try verifyPersisted()
                stageResults.append(["stage": stage.rawValue, "status": "passed", "operation": stage.operation,
                    "injectedSaveFailure": stage == .accessFailure, "liveSnapshotVerified": true,
                    "freshContextSnapshotVerified": true, "operatorUIObservationAcknowledged": true,
                    "acknowledgement": ack.path, "windowWidth": window?.frame.width ?? 0,
                    "appearance": host.effectiveAppearance.name.rawValue, "values": Self.values(thread)])
                print("[RedesignUIAcceptance] VERIFIED: \(stage.rawValue)")
            }
            guard council != nil, store.threads.count == 3, !context.hasChanges else {
                throw Failure("final-council-and-durable-state-required")
            }
            completed = true
        }

        func expectedSettings(for stage: Stage) -> ChatSettingsSnapshot {
            let specimen = ChatThread()
            ChatSettingsSnapshot(thread).restore(on: specimen)
            switch stage {
            case .project:
                specimen.agentMode = true
                specimen.projectContextEnabled = true
                specimen.projectAccessModeStorage = ProjectAccessMode.askBeforeChanges.rawValue
                specimen.workspaceAccessMode = .trustReads
                specimen.contextTokens = 0
            case .chatOnly:
                specimen.agentMode = false
                specimen.projectContextEnabled = false
                specimen.projectAccessModeStorage = ProjectAccessMode.chatOnly.rawValue
                specimen.workspaceAccessMode = .trustReads
                specimen.contextTokens = 0
            case .accessRetry:
                specimen.agentMode = true
                specimen.projectContextEnabled = true
                specimen.projectAccessModeStorage = ProjectAccessMode.askBeforeChanges.rawValue
                specimen.workspaceAccessMode = .trustReads
                specimen.contextTokens = 0
            case .thinking:
                specimen.reasoningStrength = .high
                specimen.contextTokens = 0
            case .accessFailure, .transcript, .newCouncil, .councilStages: break
            }
            return ChatSettingsSnapshot(specimen)
        }

        func seedTranscript() throws {
            guard thread.messages.isEmpty else { throw Failure("sample-transcript-requires-empty-thread") }
            let note = try String(contentsOf: workspace.appendingPathComponent("README.txt"), encoding: .utf8)
            try Data("A clearer sample title.\n".utf8).write(
                to: workspace.appendingPathComponent("Note.txt"), options: .withoutOverwriting
            )
            let definitions: [(String, String, String?, String?, AgentRuntime.ToolOutcomeKind?)] = [
                ("user", "Sample transcript for UI acceptance: review the note and suggest a clearer title.", nil, nil, nil),
                ("assistant", "<think>Inspect the supplied sample note.</think>", nil, nil, nil),
                ("tool", note, "read_file", "README.txt · 1 line", .succeeded),
                ("tool", "Saved the isolated sample Note.txt.", "write_file", "Note.txt", .succeeded),
                ("tool", "The user declined the illustrative second change. No file was changed.", "edit_file", "README.txt", .declined),
                ("tool", "Refused: illustrative command receipt. No process ran in this fixture.", "run_project_command", "swift test", .policyRejected),
                ("assistant", "<think>Keep the saved result separate from the declined change.</think>The sample note has a clearer title. The second change was declined, and the command did not run.\n\nThis is a deterministic UI fixture, with no model generation.", nil, nil, nil),
            ]
            try append(definitions, to: thread)
        }

        func seedCouncil() throws {
            guard let council, council.messages.isEmpty else { throw Failure("empty-owned-council-required") }
            let envelope = CouncilResultEnvelope(expertName: "Expert", expertAnswer: "Sample recommendation: use a short, specific title.",
                criticName: "Critic", criticAnswer: "Sample review: keep the title faithful to the note and retain declined-action evidence.",
                chairName: "Chair", chairAnswer: "Sample synthesis: use the concise title and report the unchanged file accurately.")
            try append([
                ("user", "Sample Council transcript for UI acceptance; no roles were executed.", nil, nil, nil),
                ("tool", try envelope.encoded(), CouncilToolProvider.toolName, "1 model · 3 roles", .succeeded),
                ("assistant", "Use the concise title and report the unchanged file accurately.\n\nThis is an illustrative Chair answer for checking the native layout.", nil, nil, nil),
            ], to: council)
        }

        func append(_ definitions: [(String, String, String?, String?, AgentRuntime.ToolOutcomeKind?)], to owner: ChatThread) throws {
            let session = try store.persistence.session(for: owner.modelContext, operation: "seed isolated UI transcript")
            let messages = definitions.enumerated().map { index, definition in
                let message = StoredMessage(role: definition.0, content: definition.1,
                    timestamp: Date(timeIntervalSince1970: 1_000 + Double(index)))
                message.toolName = definition.2
                message.toolSummary = definition.3
                message.toolOutcomeKindStorage = definition.4?.rawValue
                if definition.0 == "assistant" { message.modelName = model.name }
                return message
            }
            for message in messages { try session.insert(message) }
            try session.mutate([owner as any PersistentModel] + messages.map { $0 as any PersistentModel }) {
                for message in messages { message.thread = owner; owner.messages.append(message) }
            }
            try session.save(operation: "seed isolated UI transcript")
            messageCounts[owner.id] = messages.count
        }

        func verifyPersisted() throws {
            let verification = ModelContext(context.container)
            verification.autosaveEnabled = false
            let records = try verification.fetch(FetchDescriptor<ChatThread>())
            guard records.count == store.threads.count else { throw Failure("fresh-context-thread-count-mismatch") }
            for live in store.threads {
                guard let saved = records.first(where: { $0.id == live.id }),
                      ChatSettingsSnapshot(saved) == ChatSettingsSnapshot(live),
                      saved.projectPath == live.projectPath,
                      saved.projectBookmarkData == live.projectBookmarkData,
                      saved.projectIdentifierStorage == live.projectIdentifierStorage,
                      saved.sortedMessages.map(\.content) == live.sortedMessages.map(\.content) else {
                    throw Failure("fresh-context-state-mismatch")
                }
            }
        }

        func publish(stage: Stage, ack: URL) throws {
            try Self.write(["status": "awaiting-operator", "stage": stage.rawValue,
                "hostPID": ProcessInfo.processInfo.processIdentifier, "windowTitle": title,
                "threadID": thread.id.uuidString, "instructions": stage.instructions,
                "operation": stage.operation, "injectedSaveFailure": stage == .accessFailure,
                "acknowledgementPath": ack.path, "acknowledgementExactUTF8": stage.acknowledgement,
                "remainingOverallSeconds": max(0, 880 - Date().timeIntervalSince(started)),
                "stageTimeoutSeconds": 180, "before": Self.values(thread),
                "fixtureDirectory": fixture.path, "workspacePath": workspace.path,
                "projectSelectionMethod": "ProjectControl recent-project menu",
                "recentProjectTitle": workspace.lastPathComponent,
                "referenceThreadID": referenceThread.id.uuidString,
                "OSOpenPanelSelectionCovered": false,
                "operatorUIObservationRequired": true,
                "controls": ["project.select", "access.menu", "composer.model", "model.thinking",
                             "sidebar.newConversationOptions", "sidebar.newCouncil", "council-result-disclosure"]],
                to: checkpoint, initial: stageResults.isEmpty)
        }

        func waitForAcknowledgement(stage: Stage, at url: URL) async throws {
            let stageDeadline = ContinuousClock.now.advanced(by: .seconds(180))
            while !FileManager.default.fileExists(atPath: url.path) {
                try Task.checkCancellation()
                guard ContinuousClock.now < deadline, ContinuousClock.now < stageDeadline else {
                    throw Failure("\(stage.rawValue)-operator-timeout")
                }
                guard window?.isVisible == true else { throw Failure("owned-window-closed") }
                try await Task.sleep(for: .milliseconds(100))
            }
            guard url == url.resolvingSymlinksInPath() else { throw Failure("symlinked-acknowledgement-refused") }
            let acknowledgement = try BoundedFileReader.read(at: url, maximumBytes: 128)
            guard !acknowledgement.isTruncated, acknowledgement.data == Data(stage.acknowledgement.utf8) else {
                throw Failure("\(stage.rawValue)-exact-acknowledgement-required")
            }
        }

        func check() throws {
            try Task.checkCancellation()
            guard ContinuousClock.now < deadline, window?.isVisible == true else { throw Failure("owned-window-or-deadline-invalid") }
            guard output == output.resolvingSymlinksInPath(), fixture == fixture.resolvingSymlinksInPath(),
                  workspace == workspace.resolvingSymlinksInPath() else { throw Failure("owned-fixture-path-changed") }
            guard runtime.engine.isModelLoaded, runtime.engine.loadedModel?.id == model.id,
                  runtime.engine._generationStreamStartCountForTesting == 0,
                  !runtime.runSupervisor.hasActiveRun, !controller.isGenerating,
                  !runtime.computerApps.isRunning, library.selectedModel?.id == model.id,
                  library.models.map(\.id) == [model.id], library.rootPaths.isEmpty,
                  store.threads.count == (council == nil ? 2 : 3),
                  store.threads.contains(where: { $0 === thread }),
                  store.threads.contains(where: { $0 === referenceThread }),
                  ChatSettingsSnapshot(referenceThread) == referenceSettings,
                  !referenceThread.agentMode, !referenceThread.projectContextEnabled,
                  referenceThread.projectPath == workspace.path,
                  referenceThread.projectBookmarkData == referenceBookmark,
                  referenceThread.projectIdentifierStorage == referenceProjectIdentifier else {
                throw Failure("unexpected-model-or-conversation-activity")
            }
            for owner in store.threads {
                guard runtime.computerApps.access(for: owner.runtimeDescriptor) == nil,
                      owner.runRecords.isEmpty, owner.queuedTurns.isEmpty,
                      owner.messages.count == messageCounts[owner.id],
                      owner.projectPath == nil || owner.projectPath == workspace.path else {
                    throw Failure("unexpected-task-access-or-transcript-mutation")
                }
            }
        }

        func cleanup() async {
            await controller.stopAndWait(using: runtime)
            try? await runtime.shutdown()
            if let window {
                for sheet in window.sheets { window.endSheet(sheet); sheet.orderOut(nil) }
                window.contentView = nil
                window.close()
            }
            try? store.shutdown()
            cleanupJoined = !runtime.engine.isModelLoaded && runtime.engine._generationStreamStartCountForTesting == 0
                && !runtime.runSupervisor.hasActiveRun && !runtime.computerApps.isRunning
                && !controller.isGenerating && window?.isVisible == false
        }

        func finish(failure: Error?) throws {
            let success = failure == nil && completed && cleanupJoined && stageResults.count == Stage.allCases.count
            try Self.write(["kind": "native-ContentView-project-access-thinking-transcript-Council",
                "status": success ? "passed" : "failed",
                "failureCode": (failure as? Failure)?.description ?? (failure == nil ? "" : "redesign-ui-operation-failed"),
                "hostPID": ProcessInfo.processInfo.processIdentifier, "windowTitle": title,
                "fixtureDirectory": fixture.path, "workspacePath": workspace.path,
                "projectSelectionMethod": "ProjectControl recent-project menu",
                "OSOpenPanelSelectionCovered": false,
                "referenceThreadID": referenceThread.id.uuidString,
                "referenceThreadSettingsPreserved": ChatSettingsSnapshot(referenceThread) == referenceSettings,
                "storePath": fixture.appendingPathComponent("Chats.store").path,
                "stages": stageResults, "values": Self.values(thread),
                "modelStreams": runtime.engine._generationStreamStartCountForTesting,
                "syntheticCatalogAndLoadedMetadataOnly": true, "sampleTranscriptsNotRuntimeExecution": true,
                "cleanupJoined": cleanupJoined, "elapsedSeconds": Date().timeIntervalSince(started),
                "operatorUIEvidenceRequired": true,
                "uiObservationMethod": "external operator with exact stage acknowledgements",
                "productionDatabaseOpened": false, "ownerWindowsClosed": false], to: result, initial: true)
            try Self.write(["status": success ? "passed" : "failed", "stage": "finished",
                "resultPath": result.path, "cleanupJoined": cleanupJoined], to: checkpoint,
                initial: !FileManager.default.fileExists(atPath: checkpoint.path))
            guard success else { throw Failure("native-redesign-ui-acceptance-failed") }
        }

        static func values(_ thread: ChatThread) -> [String: Any] {
            ["agentMode": thread.agentMode, "projectContextEnabled": thread.projectContextEnabled,
             "projectPath": thread.projectPath ?? "", "contextTokens": thread.contextTokens,
             "projectAccessMode": ProjectAccessPolicy.intent(for: thread).rawValue,
             "workspaceAccessMode": thread.workspaceAccessMode.rawValue,
             "thinkingEnabled": thread.thinkingEnabled, "reasoningStrength": thread.reasoningStrength.rawValue,
             "councilEnabled": thread.councilEnabled, "messageCount": thread.messages.count]
        }

        static func write(_ object: [String: Any], to url: URL, initial: Bool) throws {
            try JSONSerialization.data(withJSONObject: object, options: [.prettyPrinted, .sortedKeys])
                .write(to: url, options: initial ? .withoutOverwriting : .atomic)
        }
    }

    private static func ownedDirectory(_ path: String) throws -> URL {
        let repository = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().resolvingSymlinksInPath()
        let allowed = repository.appendingPathComponent(".local", isDirectory: true).pathComponents
        let directory = URL(fileURLWithPath: path, isDirectory: true).standardizedFileURL
        guard path.hasPrefix("/"), directory == directory.resolvingSymlinksInPath(),
              directory.pathComponents.count > allowed.count,
              Array(directory.pathComponents.prefix(allowed.count)) == allowed,
              (try? directory.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true else {
            throw Failure("existing-canonical-repository-local-output-directory-required")
        }
        return directory
    }
}
