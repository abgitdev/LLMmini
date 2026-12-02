import AppKit
import Foundation
import SwiftData
import SwiftUI
import XCTest
@testable import LLMini

/// Opt-in native observation of real settings controls. An external operator
/// performs each declared action and writes that stage's exact acknowledgement
/// only after independently observing its UI/error. Acknowledgements do not
/// mutate settings: the test checks the live model and a fresh SwiftData context.
/// All stores and support libraries belong to a fresh repository .local child.
/// Keep an external 480-second watchdog for a synchronous native layout stall.
final class ChatSettingsUIAcceptanceTests: XCTestCase {
    @MainActor
    func testNativeSettingSaveFailuresAndRetriesThroughActualControls() async throws {
        let environment = ProcessInfo.processInfo.environment
        guard environment["LLMINI_SETTINGS_UI_ACCEPTANCE"] == "1" else {
            throw XCTSkip("Explicit isolated native settings UI acceptance opt-in required")
        }
        guard environment["LLMINI_TEST_HOST"] == "1",
              environment["LLMINI_MATRIX_EXCLUSIVE_HOST"] == "1",
              let path = environment["LLMINI_SETTINGS_UI_OUTPUT"] else {
            throw Failure("exclusive-isolated-host-and-owned-output-required")
        }
        executionTimeAllowance = 480
        let output = try Self.ownedDirectory(path)
        let harness = try Harness(output: output)
        var failure: Error?
        do { try await harness.run() }
        catch { failure = error }
        await harness.cleanup()
        try harness.finish(failure: failure)
        if let failure { throw failure }
    }

    private struct Failure: Error, CustomStringConvertible {
        let description: String
        init(_ code: String) { description = code }
    }

    private enum Setting: String, Sendable {
        case pin, personalMemory, automaticCompaction

        var operation: String {
            switch self {
            case .pin: "save chat pin"
            case .personalMemory: "save memory usage"
            case .automaticCompaction: "save automatic compaction setting"
            }
        }
    }

    private struct Stage: Sendable {
        let name: String
        let setting: Setting
        let fails: Bool
        let instructions: String

        var acknowledgement: String { "ACK \(name)\n" }

        static let all: [Stage] = [
            .init(name: "01-pin-failure", setting: .pin, fails: true,
                instructions: "In this fixture's sidebar, open the Settings persistence acceptance row's context menu and choose Pin Chat once. Observe the Couldn’t Save Chat error containing save chat pin. Dismiss it with OK; reopen the context menu and verify it still offers Pin Chat, then dismiss the menu. Acknowledge only after those independent observations."),
            .init(name: "02-pin-retry", setting: .pin, fails: false,
                instructions: "Open the same sidebar row's context menu and choose Pin Chat once. Verify the row moves to Pinned and its context menu now offers Unpin Chat, with no save error. Dismiss the menu, then acknowledge."),
            .init(name: "03-memory-failure", setting: .personalMemory, fails: true,
                instructions: "Open Session memory from this window's header. Under Enabled for this chat, turn Personal on once. Observe the inline save memory usage error and verify Personal returns to Off. Keep Session Memory open and acknowledge; do not edit or save any memory document."),
            .init(name: "04-memory-retry", setting: .personalMemory, fails: false,
                instructions: "In the same Session Memory sheet, turn Personal on once again. Verify it remains On and the prior save error disappears. Close Session Memory with Done, then acknowledge."),
            .init(name: "05-compaction-failure", setting: .automaticCompaction, fails: true,
                instructions: "Use this selected chat's sidebar gear to open Chat Settings. Scroll to Long Sessions and turn Automatic Compaction on once. Observe the Chat Settings save error containing save automatic compaction setting, dismiss it with OK, and verify the toggle is still Off. Keep Chat Settings open and acknowledge."),
            .init(name: "06-compaction-retry", setting: .automaticCompaction, fails: false,
                instructions: "In the same Chat Settings sheet, turn Automatic Compaction on once again. Verify it stays On without a save error. Close Chat Settings with Done, then acknowledge. The harness will verify persisted settings and close only its own window."),
        ]
    }

    @MainActor
    private final class Harness {
        let output: URL
        let fixture: URL
        let store: ChatStore
        let thread: ChatThread
        let context: ModelContext
        let runtime: RuntimeCoordinator
        let library: ModelLibrary
        let skills: AppSkillLibrary
        let personas: AppPersonaLibrary
        let controller: ChatController
        let started = Date()
        let deadline = ContinuousClock.now.advanced(by: .seconds(470))
        let title = "LLMmini — settings persistence UI acceptance"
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
            store = try ChatStore(localStoreURL: fixture.appendingPathComponent("Chats.store"))
            guard store.threads.isEmpty, store.persistenceError == nil else { throw Failure("fresh-empty-owned-store-required") }
            thread = try store.createThread(mode: .local)
            thread.title = "Settings persistence acceptance"
            thread.isPinned = false
            thread.agentMode = false
            thread.projectContextEnabled = false
            thread.projectPath = nil
            thread.projectBookmarkData = nil
            thread.agentInstructionsEnabled = false
            thread.userMemoryEnabled = false
            thread.projectMemoryEnabled = false
            thread.councilEnabled = false
            thread.thinkingEnabled = false
            thread.reasoningStrength = .none
            thread.automaticCompactionEnabled = false
            thread.automaticLongTaskContinuation = false
            thread.kvCacheMode = .off
            thread.contextTokens = 37
            try store.saveLocalChanges()
            context = try XCTUnwrap(thread.modelContext)
            guard context.autosaveEnabled,
                  context.container.configurations.allSatisfy({ !$0.isStoredInMemoryOnly }) else {
                throw Failure("owned-durable-store-with-normal-autosave-required")
            }
            let engine = LLMEngine(packageProbe: { _ in throw Failure("model-package-read-forbidden") },
                modelLoader: { _ in throw Failure("model-loading-forbidden") })
            runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor(), memoryStore: PersistentMemoryStore())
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
            let host = NSWindow(contentRect: NSRect(x: 70, y: 60, width: 1128, height: 850),
                styleMask: [.titled, .closable, .resizable, .fullSizeContentView], backing: .buffered, defer: false)
            host.isReleasedWhenClosed = false
            host.title = title
            host.contentView = NSHostingView(rootView: content)
            window = host
            host.makeKeyAndOrderFront(nil)
            print("[SettingsUIAcceptance] PID: \(ProcessInfo.processInfo.processIdentifier); WINDOW: \(title)")
            print("[SettingsUIAcceptance] CHECKPOINT: \(checkpoint.path)")
            // Keep one real root/view identity throughout all failures/retries.
            for stage in Stage.all {
                try check()
                let baseline = ChatSettingsSnapshot(thread)
                let expected = expectedSnapshot(baseline: baseline, stage: stage)
                if stage.fails { store.persistence.simulateSaveFailure(operation: stage.setting.operation) }
                let ack = output.appendingPathComponent("ack-\(stage.name).txt")
                try publish(stage: stage, ack: ack)
                try await waitForAcknowledgement(stage: stage, at: ack)
                try check()
                guard ChatSettingsSnapshot(thread) == expected else {
                    throw Failure("\(stage.name)-live-setting-or-compensation-mismatch")
                }
                let verification = ModelContext(context.container)
                verification.autosaveEnabled = false
                let persisted = try verification.fetch(FetchDescriptor<ChatThread>())
                guard persisted.count == 1, let fresh = persisted.first, fresh.id == thread.id,
                      ChatSettingsSnapshot(fresh) == expected else {
                    throw Failure("\(stage.name)-fresh-context-persistence-mismatch")
                }
                let values = Self.values(thread)
                stageResults.append(["stage": stage.name, "status": "passed",
                    "operation": stage.setting.operation, "injectedSaveFailure": stage.fails,
                    "liveSnapshotVerified": true, "freshContextSnapshotVerified": true,
                    "acknowledgement": ack.path, "operatorUIObservationAcknowledged": true,
                    "values": values])
                print("[SettingsUIAcceptance] VERIFIED: \(stage.name)")
            }
            guard thread.isPinned, thread.userMemoryEnabled, thread.automaticCompactionEnabled,
                  thread.contextTokens == 0, !context.hasChanges else {
                throw Failure("final-saved-settings-or-zero-context-usage-not-proven")
            }
            completed = true
        }

        func expectedSnapshot(baseline: ChatSettingsSnapshot, stage: Stage) -> ChatSettingsSnapshot {
            guard !stage.fails else { return baseline }
            // This detached value specimen computes the expected snapshot. It
            // is never inserted, displayed or used to mutate the owned thread.
            let expected = ChatThread()
            baseline.restore(on: expected)
            switch stage.setting {
            case .pin: expected.isPinned = true
            case .personalMemory:
                expected.userMemoryEnabled = true
                expected.contextTokens = 0
            case .automaticCompaction:
                expected.automaticCompactionEnabled = true
                expected.contextTokens = 0
            }
            return ChatSettingsSnapshot(expected)
        }

        func publish(stage: Stage, ack: URL) throws {
            try Self.write(["status": "awaiting-operator", "stage": stage.name,
                "hostPID": ProcessInfo.processInfo.processIdentifier, "windowTitle": title,
                "threadTitle": thread.title, "threadID": thread.id.uuidString,
                "instructions": stage.instructions, "operation": stage.setting.operation,
                "injectedSaveFailure": stage.fails, "acknowledgementPath": ack.path,
                "acknowledgementExactUTF8": stage.acknowledgement,
                "remainingOverallSeconds": max(0, 470 - Date().timeIntervalSince(started)),
                "stageTimeoutSeconds": 180, "before": Self.values(thread),
                "operatorUIObservationRequired": true,
                "fixtureDirectory": fixture.path], to: checkpoint,
                initial: stageResults.isEmpty)
        }

        func waitForAcknowledgement(stage: Stage, at url: URL) async throws {
            let stageDeadline = ContinuousClock.now.advanced(by: .seconds(180))
            while !FileManager.default.fileExists(atPath: url.path) {
                try check()
                guard ContinuousClock.now < stageDeadline else { throw Failure("\(stage.name)-operator-timeout") }
                try await Task.sleep(for: .milliseconds(100))
            }
            guard url == url.resolvingSymlinksInPath() else { throw Failure("symlinked-acknowledgement-refused") }
            let ack = try BoundedFileReader.read(at: url, maximumBytes: 128)
            guard !ack.isTruncated, ack.data == Data(stage.acknowledgement.utf8) else {
                throw Failure("\(stage.name)-exact-plain-text-acknowledgement-required")
            }
        }

        func check() throws {
            try Task.checkCancellation()
            guard ContinuousClock.now < deadline else { throw Failure("settings-ui-overall-deadline") }
            guard window?.isVisible == true else { throw Failure("owned-settings-window-closed-before-completion") }
            guard output == output.resolvingSymlinksInPath(), fixture == fixture.resolvingSymlinksInPath() else {
                throw Failure("owned-output-or-fixture-path-changed")
            }
            guard !runtime.engine.isModelLoaded, runtime.engine._generationStreamStartCountForTesting == 0,
                  !runtime.runSupervisor.hasActiveRun, !controller.isGenerating,
                  !runtime.computerApps.isRunning, runtime.computerApps.access(for: thread.runtimeDescriptor) == nil,
                  !thread.agentMode, !thread.projectContextEnabled, thread.projectPath == nil,
                  thread.projectBookmarkData == nil, !thread.councilEnabled,
                  thread.messages.isEmpty, thread.runRecords.isEmpty,
                  store.threads.count == 1, store.threads.first === thread else {
                throw Failure("unexpected-model-task-workspace-or-conversation-activity")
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
            cleanupJoined = !runtime.engine.isModelLoaded && runtime.engine._generationStreamStartCountForTesting == 0
                && !runtime.runSupervisor.hasActiveRun && !runtime.computerApps.isRunning
                && !controller.isGenerating && window?.isVisible == false
            // Preserve the owned store and evidence for independent inspection;
            // no production store or other app/window is opened or closed here.
        }

        func finish(failure: Error?) throws {
            let success = failure == nil && completed && cleanupJoined && stageResults.count == Stage.all.count
            let receipt: [String: Any] = ["kind": "native-idle-ContentView-settings-save-failure-and-retry",
                "status": success ? "passed" : "failed",
                "failureCode": (failure as? Failure)?.description ?? (failure == nil ? "" : "settings-ui-operation-failed"),
                "hostPID": ProcessInfo.processInfo.processIdentifier, "windowTitle": title,
                "fixtureDirectory": fixture.path, "storePath": fixture.appendingPathComponent("Chats.store").path,
                "threadID": thread.id.uuidString, "stages": stageResults,
                "values": Self.values(thread), "modelStreams": runtime.engine._generationStreamStartCountForTesting,
                "cleanupJoined": cleanupJoined, "elapsedSeconds": Date().timeIntervalSince(started),
                "operatorUIEvidenceRequired": true, "uiObservationMethod": "external operator with exact stage acknowledgements",
                "productionDatabaseOpened": false, "ownerWindowsClosed": false]
            try Self.write(receipt, to: result, initial: true)
            try Self.write(["status": success ? "passed" : "failed", "stage": "finished", "resultPath": result.path,
                            "cleanupJoined": cleanupJoined], to: checkpoint, initial: !FileManager.default.fileExists(atPath: checkpoint.path))
            guard success else { throw Failure("native-settings-ui-acceptance-failed") }
        }

        static func values(_ thread: ChatThread) -> [String: Any] {
            ["isPinned": thread.isPinned, "userMemoryEnabled": thread.userMemoryEnabled,
             "automaticCompactionEnabled": thread.automaticCompactionEnabled, "contextTokens": thread.contextTokens]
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
