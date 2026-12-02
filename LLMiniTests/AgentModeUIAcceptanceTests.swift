import AppKit
import Foundation
import SwiftData
import SwiftUI
import XCTest
@testable import LLMini

/// An external operator uses the actual visible Agent control and acknowledges
/// each independently observed stage. The fixture never clicks a control or
/// acknowledges itself. All persisted state and supporting files are isolated
/// beneath a fresh repository .local child; no model weights or streams run.
/// Keep an external 480-second watchdog for synchronous native layout stalls.
final class AgentModeUIAcceptanceTests: XCTestCase {
    @MainActor
    func testVisibleAgentControlFailureRetryAndDisable() async throws {
        let environment = ProcessInfo.processInfo.environment
        guard environment["LLMINI_AGENT_MODE_UI_ACCEPTANCE"] == "1" else {
            throw XCTSkip("Explicit isolated visible Agent UI acceptance opt-in required")
        }
        guard environment["LLMINI_TEST_HOST"] == "1",
              environment["LLMINI_MATRIX_EXCLUSIVE_HOST"] == "1",
              let path = environment["LLMINI_AGENT_MODE_UI_OUTPUT"] else {
            throw Failure("exclusive-isolated-host-and-owned-output-required")
        }
        executionTimeAllowance = 480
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

    private struct Stage: Sendable {
        let name: String
        let agentEnabled: Bool
        let contextTokens: Int
        let operation: String
        let fails: Bool
        let compact: Bool
        let instructions: String
        var acknowledgement: String { "ACK \(name)\n" }

        static let all: [Stage] = [
            .init(name: "00-visible-chat", agentEnabled: false, contextTokens: 37,
                operation: "observe initial visible Agent", fails: false, compact: false,
                instructions: "Observe this fixture window only. Verify the composer contains a visible Agent Off button without opening Files, Current mode: Chat, and the selected Agent mode workspace path. Capture the visible controls. Do not send a message or change any control; acknowledge after the independent visual observations."),
            .init(name: "01-enable-failure", agentEnabled: false, contextTokens: 37,
                operation: "turn on file agent", fails: true, compact: false,
                instructions: "Click the visible Agent Off button once; do not use the Files menu. Observe Couldn’t Save Chat Settings containing turn on file agent. Capture the error, dismiss it with OK, and verify the visible button remains Agent Off and Current mode: Chat. Acknowledge only after observing both the error and compensated controls."),
            .init(name: "02-enable-retry", agentEnabled: true, contextTokens: 0,
                operation: "turn on file agent", fails: false, compact: false,
                instructions: "Click the same visible Agent Off button once again. Verify it remains Agent On, Current mode: Agent · Files is visible, the selected folder path remains present, and no save error appears. Capture the controls, then acknowledge."),
            .init(name: "03-compact-agent", agentEnabled: true, contextTokens: 0,
                operation: "observe compact visible Agent", fails: false, compact: true,
                instructions: "Resize only this fixture window to at most 1000 screen points wide while keeping the composer visible. Verify Agent On remains directly visible without opening Files, Current mode: Agent · Files remains visible, and the selected folder control is usable without overlapping buttons. Capture this compact layout, then acknowledge. Do not change modes or send a message."),
            .init(name: "04-disable-agent", agentEnabled: false, contextTokens: 0,
                operation: "turn off file agent", fails: false, compact: true,
                instructions: "In the compact fixture window, click the visible Agent On button once. Verify it changes to Agent Off, Current mode: Chat is visible, the selected folder path remains available, and no save error appears. Capture these controls, then acknowledge. The harness verifies the saved state and closes only its owned window."),
        ]
    }

    @MainActor
    private final class Harness {
        let output: URL
        let fixture: URL
        let workspace: URL
        let store: ChatStore
        let thread: ChatThread
        let context: ModelContext
        let runtime: RuntimeCoordinator
        let library: ModelLibrary
        let skills: AppSkillLibrary
        let personas: AppPersonaLibrary
        let controller: ChatController
        let model: DiscoveredModel
        let started = Date()
        let deadline = ContinuousClock.now.advanced(by: .seconds(470))
        let title = "LLMmini — visible Agent UI acceptance"
        var window: NSWindow?
        var stageResults: [[String: Any]] = []
        var cleanupJoined = false
        var completed = false
        var checkpoint: URL { output.appendingPathComponent("checkpoint.json") }
        var result: URL { output.appendingPathComponent("result.json") }

        init(output: URL) throws {
            self.output = output
            for name in ["checkpoint.json", "result.json"] + Stage.all.map({ "ack-\($0.name).txt" }) {
                guard !FileManager.default.fileExists(atPath: output.appendingPathComponent(name).path) else {
                    throw Failure("fresh-checkpoint-result-and-acknowledgement-paths-required")
                }
            }
            fixture = output.appendingPathComponent("fixture-\(UUID().uuidString.lowercased())", isDirectory: true)
            try FileManager.default.createDirectory(at: fixture, withIntermediateDirectories: false)
            workspace = fixture.appendingPathComponent("Agent mode workspace", isDirectory: true)
            try FileManager.default.createDirectory(at: workspace, withIntermediateDirectories: false)
            try Data("Isolated Agent button acceptance workspace. No model work is requested.\n".utf8)
                .write(to: workspace.appendingPathComponent("README.txt"), options: .withoutOverwriting)
            store = try ChatStore(localStoreURL: fixture.appendingPathComponent("Chats.store"))
            guard store.threads.isEmpty, store.persistenceError == nil else { throw Failure("fresh-empty-owned-store-required") }
            thread = try store.createThread(mode: .local)
            let selectedRoot = try WorkspaceRootValidator.validatedDirectory(workspace)
            try store.authorizeProjectRoot(selectedRoot, for: thread, enableFolderAfterRebind: true)
            thread.title = "Visible Agent control acceptance"
            thread.agentMode = false
            thread.agentInstructionsEnabled = false
            thread.userMemoryEnabled = false
            thread.projectMemoryEnabled = false
            thread.councilEnabled = false
            thread.thinkingEnabled = false
            thread.reasoningStrength = .none
            thread.automaticCompactionEnabled = false
            thread.automaticLongTaskContinuation = false
            thread.workspaceAccessMode = .askEveryTime
            thread.kvCacheMode = .off
            thread.contextTokens = 37
            try store.saveLocalChanges()
            context = try XCTUnwrap(thread.modelContext)
            guard context.autosaveEnabled,
                  context.container.configurations.allSatisfy({ !$0.isStoredInMemoryOnly }) else {
                throw Failure("owned-durable-store-with-normal-autosave-required")
            }
            model = DiscoveredModel(name: "Synthetic Agent controls — no weights", inspection: .init(
                canonicalURL: fixture.appendingPathComponent("nonexistent-model"),
                format: .mlxSafetensors, architecture: "qwen3_5", kind: .llm,
                capabilities: .init(toolCalling: .declared),
                weightLayout: .single("model.safetensors"), sizeBytes: 1,
                incompatibilities: [], preOpensThinking: false, directEntryCount: 1, isModelPackage: true
            ))
            let engine = LLMEngine(packageProbe: { _ in throw Failure("model-package-read-forbidden") },
                modelLoader: { _ in throw Failure("model-loading-forbidden") })
            engine._installLoadedMetadataForTesting(model, tokensPerSecond: 0, simulatesLoadedContainer: true)
            runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor(), memoryStore: PersistentMemoryStore())
            runtime.chatAccess = store.persistence
            controller = ChatController(persistence: store.persistence)
            library = ModelLibrary(rootPaths: [], persistRootPaths: false)
            skills = AppSkillLibrary(rootURL: fixture.appendingPathComponent("skills", isDirectory: true))
            personas = AppPersonaLibrary(storageRootURL: fixture.appendingPathComponent("personas", isDirectory: true),
                                         mutationAllowed: { false })
            guard library.models.isEmpty, skills.skills.isEmpty, personas.customPresets.isEmpty else {
                throw Failure("empty-owned-libraries-required")
            }
        }

        func run() async throws {
            let content = ContentView(chatController: controller, applicationDelegate: ApplicationDelegate(),
                fixtureSelectedThreads: [thread], fixtureSidebarVisible: true)
                .environment(runtime).environment(library).environment(store)
                .environment(skills).environment(personas)
                .environment(\.colorScheme, .dark)
                .frame(minWidth: AppWindowLayoutPolicy.minimumWidth, minHeight: AppWindowLayoutPolicy.minimumHeight)
            let host = NSWindow(contentRect: NSRect(x: 70, y: 60, width: 1280, height: 850),
                styleMask: [.titled, .closable, .resizable, .fullSizeContentView], backing: .buffered, defer: false)
            host.isReleasedWhenClosed = false
            host.title = title
            host.contentView = NSHostingView(rootView: content)
            window = host
            host.makeKeyAndOrderFront(nil)
            print("[AgentModeUIAcceptance] PID: \(ProcessInfo.processInfo.processIdentifier); WINDOW: \(title)")
            print("[AgentModeUIAcceptance] CHECKPOINT: \(checkpoint.path)")
            for stage in Stage.all {
                try check()
                let before = ChatSettingsSnapshot(thread)
                let specimen = ChatThread()
                before.restore(on: specimen)
                specimen.agentMode = stage.agentEnabled
                specimen.contextTokens = stage.contextTokens
                let expected = ChatSettingsSnapshot(specimen)
                if stage.fails { store.persistence.simulateSaveFailure(operation: stage.operation) }
                let ack = output.appendingPathComponent("ack-\(stage.name).txt")
                try publish(stage: stage, ack: ack)
                try await waitForAcknowledgement(stage: stage, at: ack)
                try check()
                guard ChatSettingsSnapshot(thread) == expected else {
                    throw Failure("\(stage.name)-live-state-or-compensation-mismatch")
                }
                if stage.compact, let width = window?.frame.width, width > 1000 {
                    throw Failure("\(stage.name)-compact-window-width-not-observed")
                }
                let verification = ModelContext(context.container)
                verification.autosaveEnabled = false
                let records = try verification.fetch(FetchDescriptor<ChatThread>())
                guard records.count == 1, let persisted = records.first, persisted.id == thread.id,
                      ChatSettingsSnapshot(persisted) == expected,
                      persisted.projectPath == workspace.path,
                      persisted.projectBookmarkData == thread.projectBookmarkData,
                      persisted.projectIdentifierStorage == thread.projectIdentifierStorage else {
                    throw Failure("\(stage.name)-fresh-context-state-mismatch")
                }
                stageResults.append(["stage": stage.name, "status": "passed", "operation": stage.operation,
                    "injectedSaveFailure": stage.fails, "liveSnapshotVerified": true,
                    "freshContextSnapshotVerified": true, "operatorUIObservationAcknowledged": true,
                    "acknowledgement": ack.path, "windowWidth": window?.frame.width ?? 0,
                    "values": Self.values(thread)])
                print("[AgentModeUIAcceptance] VERIFIED: \(stage.name)")
            }
            guard !thread.agentMode, thread.projectContextEnabled, thread.contextTokens == 0,
                  !context.hasChanges else { throw Failure("final-disabled-agent-and-saved-folder-state-not-proven") }
            completed = true
        }

        func publish(stage: Stage, ack: URL) throws {
            try Self.write(["status": "awaiting-operator", "stage": stage.name,
                "hostPID": ProcessInfo.processInfo.processIdentifier, "windowTitle": title,
                "threadTitle": thread.title, "threadID": thread.id.uuidString,
                "instructions": stage.instructions, "operation": stage.operation,
                "injectedSaveFailure": stage.fails, "acknowledgementPath": ack.path,
                "acknowledgementExactUTF8": stage.acknowledgement,
                "remainingOverallSeconds": max(0, 470 - Date().timeIntervalSince(started)),
                "stageTimeoutSeconds": 150, "before": Self.values(thread),
                "operatorUIObservationRequired": true, "fixtureDirectory": fixture.path,
                "workspacePath": workspace.path, "agentControlIdentifier": "mode.agent",
                "agentControlAccessibilityLabel": "Agent", "expectedAgentControlValue": stage.agentEnabled ? "On" : "Off",
                "modeIdentifier": "conversation.currentMode"], to: checkpoint, initial: stageResults.isEmpty)
        }

        func waitForAcknowledgement(stage: Stage, at url: URL) async throws {
            let stageDeadline = ContinuousClock.now.advanced(by: .seconds(150))
            while !FileManager.default.fileExists(atPath: url.path) {
                try check()
                guard ContinuousClock.now < stageDeadline else { throw Failure("\(stage.name)-operator-timeout") }
                try await Task.sleep(for: .milliseconds(100))
            }
            guard url == url.resolvingSymlinksInPath() else { throw Failure("symlinked-acknowledgement-refused") }
            let acknowledgement = try BoundedFileReader.read(at: url, maximumBytes: 128)
            guard !acknowledgement.isTruncated, acknowledgement.data == Data(stage.acknowledgement.utf8) else {
                throw Failure("\(stage.name)-exact-plain-text-acknowledgement-required")
            }
        }

        func check() throws {
            try Task.checkCancellation()
            guard ContinuousClock.now < deadline else { throw Failure("agent-ui-overall-deadline") }
            guard window?.isVisible == true else { throw Failure("owned-agent-window-closed-before-completion") }
            guard output == output.resolvingSymlinksInPath(), fixture == fixture.resolvingSymlinksInPath(),
                  workspace == workspace.resolvingSymlinksInPath() else { throw Failure("owned-fixture-path-changed") }
            guard runtime.engine.isModelLoaded, runtime.engine.loadedModel?.id == model.id,
                  runtime.engine._generationStreamStartCountForTesting == 0,
                  !runtime.runSupervisor.hasActiveRun, !controller.isGenerating,
                  !runtime.computerApps.isRunning, runtime.computerApps.access(for: thread.runtimeDescriptor) == nil,
                  thread.projectContextEnabled, thread.projectPath == workspace.path,
                  thread.projectBookmarkData != nil, thread.workspaceAccessMode == .askEveryTime,
                  !thread.councilEnabled, thread.messages.isEmpty, thread.runRecords.isEmpty,
                  thread.queuedTurns.isEmpty, library.models.isEmpty,
                  store.threads.count == 1, store.threads.first === thread else {
                throw Failure("unexpected-model-task-authority-or-conversation-activity")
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
            let success = failure == nil && completed && cleanupJoined && stageResults.count == Stage.all.count
            try Self.write(["kind": "native-ContentView-visible-Agent-failure-retry-disable",
                "status": success ? "passed" : "failed",
                "failureCode": (failure as? Failure)?.description ?? (failure == nil ? "" : "agent-ui-operation-failed"),
                "hostPID": ProcessInfo.processInfo.processIdentifier, "windowTitle": title,
                "fixtureDirectory": fixture.path, "workspacePath": workspace.path,
                "storePath": fixture.appendingPathComponent("Chats.store").path,
                "threadID": thread.id.uuidString, "stages": stageResults, "values": Self.values(thread),
                "modelStreams": runtime.engine._generationStreamStartCountForTesting,
                "syntheticLoadedMetadataOnly": true, "cleanupJoined": cleanupJoined,
                "elapsedSeconds": Date().timeIntervalSince(started), "operatorUIEvidenceRequired": true,
                "uiObservationMethod": "external operator with exact stage acknowledgements",
                "productionDatabaseOpened": false, "ownerWindowsClosed": false], to: result, initial: true)
            try Self.write(["status": success ? "passed" : "failed", "stage": "finished",
                "resultPath": result.path, "cleanupJoined": cleanupJoined], to: checkpoint,
                initial: !FileManager.default.fileExists(atPath: checkpoint.path))
            guard success else { throw Failure("native-visible-agent-ui-acceptance-failed") }
        }

        static func values(_ thread: ChatThread) -> [String: Any] {
            ["agentMode": thread.agentMode, "projectContextEnabled": thread.projectContextEnabled,
             "projectPath": thread.projectPath ?? "", "contextTokens": thread.contextTokens,
             "currentMode": ConversationModePresentation.label(councilEnabled: thread.councilEnabled,
                 fileAgentEnabled: thread.agentMode, computerApplicationName: nil)]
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
