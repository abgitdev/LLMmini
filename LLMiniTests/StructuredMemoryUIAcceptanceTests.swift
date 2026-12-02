import AppKit
import CryptoKit
import Foundation
import SwiftData
import SwiftUI
import XCTest
@testable import LLMini

#if DEBUG
/// Opt-in actual ContentView → Session Memory → Facts controls. Only an external
/// operator writes current-stage evidence after genuine UI observation. This
/// test does not click controls, create approvals, capture screenshots or load models.
final class StructuredMemoryUIAcceptanceTests: XCTestCase {
    @MainActor
    func testNativeOwnedMemoryFactControlsAndFailureRecovery() async throws {
        let env = ProcessInfo.processInfo.environment
        guard env["LLMINI_FACT_UI_ACCEPTANCE"] == "1" else { throw XCTSkip("Explicit isolated fact UI opt-in required") }
        guard env["LLMINI_TEST_HOST"] == "1", env["LLMINI_MATRIX_EXCLUSIVE_HOST"] == "1",
              let outputPath = env["LLMINI_FACT_UI_OUTPUT"], let nonce = env["LLMINI_FACT_UI_NONCE"],
              nonce.range(of: "^[a-f0-9]{32}$", options: .regularExpression) != nil,
              let sourceSHA = env["LLMINI_FACT_UI_SOURCE_SHA256"],
              sourceSHA == Self.sha(try Data(contentsOf: URL(fileURLWithPath: #filePath))) else {
            throw Failure("exclusive-host-current-source-and-nonce-required")
        }
        executionTimeAllowance = 1_800
        let harness = try Harness(output: Self.ownedOutput(outputPath), nonce: nonce, sourceSHA: sourceSHA)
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

    private struct Stage {
        let number: Int
        let label: String
        let instructions: String
        var name: String { String(format: "%02d", number) + "-" + label }
    }

    @MainActor
    private final class Harness {
        let output: URL, fixture: URL
        let nonce: String, sourceSHA: String
        let store: ChatStore, local: ChatThread, temporary: ChatThread
        let runtime: RuntimeCoordinator, controller: ChatController
        let library: ModelLibrary, skills: AppSkillLibrary, personas: AppPersonaLibrary
        let identity: ComputerAppProcessIdentity
        let executableSHA: String
        let deadline = ContinuousClock.now.advanced(by: .seconds(1_740))
        let started = Date()
        var window: NSWindow?
        var results: [[String: Any]] = []
        var first: MemoryFactSnapshot?, retryFact: MemoryFactSnapshot?, meterFact: MemoryFactSnapshot?
        var completed = false, joined = false
        var legacy: [PersistentMemoryKind: String] = [:]
        var title: String { "LLMmini — fact UI \(nonce)" }
        var firstText: String { "Fact A \(nonce)" }
        var editedText: String { "Fact B \(nonce)" }
        var remoteText: String { "Concurrent fact \(nonce)" }
        var retryText: String { "Retained draft \(nonce)" }
        var meterText: String { "Saved before meter failure \(nonce)" }
        var owner: StructuredMemoryCoordinator { get throws { try XCTUnwrap(runtime.structuredMemory) } }

        init(output: URL, nonce: String, sourceSHA: String) throws {
            self.output = output; self.nonce = nonce; self.sourceSHA = sourceSHA
            guard try FileManager.default.contentsOfDirectory(atPath: output.path).isEmpty else { throw Failure("fresh-empty-harness-output-required") }
            fixture = output.appendingPathComponent("fixture-\(nonce)", isDirectory: true)
            try FileManager.default.createDirectory(at: fixture, withIntermediateDirectories: false)
            store = try ChatStore(localStoreURL: fixture.appendingPathComponent("Chats.store"))
            guard store.threads.isEmpty, store.persistenceError == nil else { throw Failure("fresh-owned-store-required") }
            local = try store.createThread(mode: .local)
            temporary = try store.createThread(mode: .temporary)
            for (thread, label) in [(local, "Local facts"), (temporary, "Temporary facts")] {
                try store.updateChatSettings(thread, operation: "prepare owned fact UI") {
                    $0.title = "\(label) \(nonce)"; $0.agentMode = false; $0.projectContextEnabled = false
                    $0.agentInstructionsEnabled = false; $0.userMemoryEnabled = true; $0.projectMemoryEnabled = false
                    $0.councilEnabled = false; $0.thinkingEnabled = false; $0.reasoningStrength = .none
                    $0.kvCacheMode = .off; $0.contextTokens = 0
                }
            }
            let engine = LLMEngine(packageProbe: { _ in throw Failure("model-package-read-forbidden") },
                modelLoader: { _ in throw Failure("model-loading-forbidden") })
            runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor(), memoryStore: PersistentMemoryStore())
            runtime.chatAccess = store.persistence
            runtime.bindStructuredMemory(to: store)
            controller = ChatController(persistence: store.persistence)
            library = ModelLibrary(rootPaths: [], persistRootPaths: false)
            skills = AppSkillLibrary(rootURL: fixture.appendingPathComponent("skills"))
            personas = AppPersonaLibrary(storageRootURL: fixture.appendingPathComponent("personas"), mutationAllowed: { false })
            let bundle = try XCTUnwrap(Bundle.main.bundleIdentifier)
            identity = try XCTUnwrap(ComputerAppProcessIdentity.live(bundleIdentifier: bundle,
                processID: ProcessInfo.processInfo.processIdentifier))
            let executable = try XCTUnwrap(Bundle.main.executableURL?.absoluteURL)
            guard executable.resolvingSymlinksInPath().path == identity.executablePath else { throw Failure("host-executable-mismatch") }
            executableSHA = StructuredMemoryUIAcceptanceTests.sha(try Data(contentsOf: executable))
        }

        var stages: [Stage] { [
            .init(number: 1, label: "session-default", instructions: "Select the Local facts row ending in \(nonce). Open its Session Memory panel, then Facts…. Verify Session is selected, the fact list is empty, and Session storage text says it clears on quit. Capture the actual panel."),
            .init(number: 2, label: "explicit-local", instructions: "Choose Local once. Verify the selector stays Local and its storage text says facts stay on this Mac. Do not add a fact yet."),
            .init(number: 3, label: "create", instructions: "Click Add fact, type exactly: \(firstText). Click Save fact once; verify one visible row and Fact saved."),
            .init(number: 4, label: "dedup", instructions: "Add the exact same text again: \(firstText). Save once. Verify one row and the already-saved message; no second fact."),
            .init(number: 5, label: "open-edit", instructions: "Click the sole fact row to open its editor. Verify the complete original text in Fact text; leave it open without saving."),
            .init(number: 6, label: "edit", instructions: "Replace Fact text with exactly: \(editedText). Save once. Verify the changed row and no duplicate."),
            .init(number: 7, label: "open-stale-editor", instructions: "Click the edited row to leave its current editor open. Make no changes yet. The next stage injects one declared concurrent edit in this same owned fixture."),
            .init(number: 8, label: "stale-refusal", instructions: "A declared fixture writer changed the stored row to: \(remoteText). In the still-open prior editor type exactly: Stale draft \(nonce). Click Save fact. Verify the stale-change error, the draft is retained, and the list contains the concurrent value."),
            .init(number: 9, label: "stale-reload", instructions: "Click Discard draft. Click the current concurrent row, replace Fact text with exactly: \(editedText), and Save fact. Verify the fresh edit succeeds."),
            .init(number: 10, label: "save-failure", instructions: "The next Local create save is injected to fail. Add exactly: \(retryText). Save once. Verify the save error and that the same full draft remains open; no new row is stored."),
            .init(number: 11, label: "save-retry", instructions: "Without retyping or opening another draft, click Save fact again. Verify the retained draft becomes a new row and the error disappears."),
            .init(number: 12, label: "meter-failure", instructions: "The fact save will commit and only its later context-meter save is injected to fail. Add exactly: \(meterText). Save once. Verify the new row is present and the warning says memory was saved but the context meter was not; Retry context save is visible."),
            .init(number: 13, label: "meter-dedup", instructions: "Add the same text again: \(meterText), then Save fact. Verify no duplicate, and that the unresolved meter warning and Retry context save remain visible."),
            .init(number: 14, label: "meter-retry", instructions: "Click Retry context save once. Verify its warning disappears and all three rows remain unchanged."),
            .init(number: 15, label: "delete-confirmation", instructions: "Open the row exactly: \(retryText). Click Delete…. Verify the confirmation names that complete fact. Leave the confirmation open; do not confirm until the next stage."),
            .init(number: 16, label: "delete", instructions: "Confirm Delete fact once. Verify that exact row disappears and two other rows remain."),
            .init(number: 17, label: "legacy-documents", instructions: "Close Facts with Done. In the same Session Memory panel select Personal and inspect the unchanged Legacy session document \(nonce). Do not edit or save it. Reopen Facts… and verify the two Local rows still exist."),
            .init(number: 18, label: "light-small-workarea", instructions: "The harness has changed only its owned window to light appearance and at most 720-point height within the visible work area. Inspect Facts, open one row, and scroll as needed. Verify the full editor/Save/Discard controls can be reached and the Done footer remains visible; discard the unchanged editor. Capture actual geometry and light appearance."),
            .init(number: 19, label: "temporary-session", instructions: "Close Facts and Session Memory with Done. Select Temporary facts \(nonce) in the sidebar. Open its Session Memory → Facts…. Verify Session, an empty list and unavailable Local. Do not force an alternate owner or storage route."),
            .init(number: 20, label: "close-panels", instructions: "Close Facts and Session Memory with Done so the original ContentView is visible. Verify no pending editor or confirmation remains. The harness will close only its owned window and join cleanup.")
        ] }

        func access(_ thread: ChatThread? = nil) throws -> MemoryFactAccess {
            try store.memoryFactAccess(for: thread ?? local, scope: .personal)
        }
        func facts() throws -> [MemoryFactSnapshot] { try store.structuredMemoryFacts.list(access()) }

        func run() async throws {
            for kind in [PersistentMemoryKind.agentInstructions, .userMemory] {
                let text = kind == .userMemory ? "Legacy session document \(nonce)" : "Legacy session instructions \(nonce)"
                legacy[kind] = text
                _ = try await runtime.memoryStore.saveDocument(kind, content: text, expectedIdentity: nil)
            }
            let content = ContentView(chatController: controller, applicationDelegate: ApplicationDelegate(),
                fixtureSelectedThreads: [local], fixtureSidebarVisible: true)
                .environment(runtime).environment(library).environment(store).environment(skills).environment(personas)
                .frame(minWidth: AppWindowLayoutPolicy.minimumWidth, minHeight: AppWindowLayoutPolicy.minimumHeight)
            let visible = try XCTUnwrap(NSScreen.main?.visibleFrame)
            guard visible.height >= 648, visible.width >= 896 else { throw Failure("fixture-workarea-too-small-for-declared-ui") }
            let host = NSWindow(contentRect: .init(x: visible.minX + 20, y: visible.minY + 20,
                width: min(1_080, visible.width - 40), height: min(800, visible.height - 40)),
                styleMask: [.titled, .closable, .resizable, .fullSizeContentView], backing: .buffered, defer: false)
            host.isReleasedWhenClosed = false; host.title = title; host.appearance = NSAppearance(named: .darkAqua)
            host.contentView = NSHostingView(rootView: content); window = host; host.makeKeyAndOrderFront(nil)
            for stage in stages {
                try check()
                if stage.number == 8 {
                    first = try owner.update(try XCTUnwrap(first), text: remoteText, access: access()).value.fact
                }
                if stage.number == 10 { store.persistence.simulateSaveFailure(operation: "save structured memory create") }
                if stage.number == 12 { store.persistence.simulateSaveFailure(operation: "save runtime context reset") }
                if stage.number == 18 {
                    host.appearance = NSAppearance(named: .aqua)
                    let area = try XCTUnwrap(host.screen?.visibleFrame)
                    host.setFrame(.init(x: area.minX + 12, y: area.minY + 12,
                        width: min(960, area.width - 24), height: min(720, area.height - 24)), display: true)
                }
                let before = try facts()
                let checkpoint = try publish(stage)
                let evidence = try await awaitEvidence(stage, checkpoint: checkpoint)
                try check(); try verify(stage, before: before)
                for (kind, text) in legacy {
                    guard try await runtime.memoryStore.loadDocument(kind).content == text else { throw Failure("legacy-document-changed") }
                }
                results.append(["stage": stage.name, "status": "passed", "operatorEvidence": evidence,
                    "facts": try facts().map(Self.factJSON), "fixtureMutationOnly": stage.number == 8,
                    "injectedFailure": [10, 12].contains(stage.number)])
            }
            completed = true
        }

        func verify(_ stage: Stage, before: [MemoryFactSnapshot]) throws {
            let rows = try facts()
            switch stage.number {
            case 1:
                guard try access().storage == .session, rows.isEmpty, local.memoryFactStorageRaw == nil else { throw Failure("default-session-mismatch") }
            case 2:
                guard try access().storage == .local, rows.isEmpty else { throw Failure("explicit-local-mismatch") }
            case 3:
                guard rows.count == 1, rows[0].text == firstText else { throw Failure("create-mismatch") }; first = rows[0]
            case 6, 9:
                let previous = try XCTUnwrap(first)
                guard rows.count == 1, rows[0].id == previous.id, rows[0].revision != previous.revision,
                      rows[0].createdAt == previous.createdAt, rows[0].text == editedText else { throw Failure("edit-id-revision-or-text-mismatch") }
                first = rows[0]
            case 11:
                guard rows.count == 2, rows.contains(try XCTUnwrap(first)), let inserted = rows.first(where: { $0.text == retryText }) else { throw Failure("retained-draft-retry-mismatch") }
                retryFact = inserted
            case 12:
                guard rows.count == 3, let inserted = rows.first(where: { $0.text == meterText }),
                      rows.contains(try XCTUnwrap(first)), rows.contains(try XCTUnwrap(retryFact)) else { throw Failure("post-commit-meter-failure-mismatch") }
                meterFact = inserted
            case 16:
                guard rows.count == 2, rows.contains(try XCTUnwrap(first)), rows.contains(try XCTUnwrap(meterFact)),
                      !rows.contains(where: { $0.id == retryFact?.id }) else { throw Failure("delete-exact-fact-mismatch") }
            case 18:
                guard let window, let area = window.screen?.visibleFrame,
                      window.appearance?.name == .aqua, window.frame.height <= 720,
                      area.insetBy(dx: -1, dy: -1).contains(window.frame), rows == before else { throw Failure("small-light-window-geometry-mismatch") }
                for sheet in try ownedSheets() {
                    guard area.insetBy(dx: -1, dy: -1).contains(sheet.frame) else { throw Failure("sheet-outside-visible-workarea") }
                }
            case 19:
                guard try access(temporary).storage == .session,
                      try store.structuredMemoryFacts.list(access(temporary)).isEmpty,
                      try !owner.localAvailable(for: temporary.runtimeDescriptor.identity),
                      temporary.memoryFactStorageRaw == nil, rows == before else { throw Failure("temporary-local-boundary-mismatch") }
            case 20:
                guard window?.sheets.isEmpty == true, rows == before else { throw Failure("panels-not-closed-or-unexpected-change") }
            default:
                guard rows == before else { throw Failure("unexpected-mutation-at-\(stage.name)") }
            }
            // Actual fresh context of the same Local container verifies selection
            // persistence. Fact content itself is read through the dedicated owner.
            let fresh = ModelContext(try XCTUnwrap(local.modelContext).container)
            fresh.autosaveEnabled = false
            let chats = try fresh.fetch(FetchDescriptor<ChatThread>())
            guard chats.count == 1, chats[0].id == local.id,
                  chats[0].memoryFactStorageRaw == local.memoryFactStorageRaw,
                  chats[0].memoryFactSelectionRevision == local.memoryFactSelectionRevision else { throw Failure("local-selection-not-persisted") }
            let records = try fresh.fetch(FetchDescriptor<StoredMemoryFact>())
            guard records.count <= 8 else { throw Failure("unexpected-durable-fact-count") }
            let diskFacts = try records.map { record in
                MemoryFactSnapshot(id: record.id, revision: record.revision, storage: .local,
                    scope: try JSONDecoder().decode(MemoryFactScope.self, from: record.scopeData), text: record.text,
                    createdAt: record.createdAt, updatedAt: record.updatedAt,
                    origin: try JSONDecoder().decode(MemoryFactOrigin.self, from: record.originData))
            }
            let expectedLocal = try access().storage == .local ? rows : []
            guard diskFacts.sorted(by: { $0.id.uuidString < $1.id.uuidString })
                == expectedLocal.sorted(by: { $0.id.uuidString < $1.id.uuidString }) else { throw Failure("fact-commit-not-visible-in-fresh-local-context") }
        }

        func publish(_ stage: Stage) throws -> (String, String, URL) {
            let challenge = UUID().uuidString.lowercased()
            let ack = output.appendingPathComponent("operator-\(stage.name).json")
            guard !FileManager.default.fileExists(atPath: ack.path) else { throw Failure("preseeded-operator-evidence") }
            let value: [String: Any] = ["status": "awaiting-operator", "kind": "structured-memory-ui-v1", "stage": stage.name,
                "nonce": nonce, "challenge": challenge, "publishedAt": Date().timeIntervalSince1970,
                "stageTimeoutSeconds": 210, "overallTimeoutSeconds": 1_740, "host": hostJSON,
                "windowTitle": title, "windowNumber": window?.windowNumber ?? -1,
                "windowFrame": window.map { [$0.frame.minX, $0.frame.minY, $0.frame.width, $0.frame.height] } ?? [],
                "visibleFrame": window?.screen.map { [$0.visibleFrame.minX, $0.visibleFrame.minY, $0.visibleFrame.width, $0.visibleFrame.height] } ?? [],
                "ownedSheetFrames": try ownedSheets().map { [$0.frame.minX, $0.frame.minY, $0.frame.width, $0.frame.height] },
                "sourceSHA256": sourceSHA, "executableSHA256": executableSHA,
                "instructions": stage.instructions, "operatorEvidencePath": ack.path,
                "localThreadID": local.id.uuidString, "temporaryThreadID": temporary.id.uuidString,
                "legacyDocumentSHA256": legacy.mapValues { StructuredMemoryUIAcceptanceTests.sha(Data($0.utf8)) }.reduce(into: [String: String]()) { $0[$1.key.rawValue] = $1.value },
                "modelStreams": runtime.engine._generationStreamStartCountForTesting,
                "factsBefore": try facts().map(Self.factJSON)]
            let data = try JSONSerialization.data(withJSONObject: value, options: [.sortedKeys, .prettyPrinted])
            try Self.publish(data, to: output.appendingPathComponent("checkpoint.json"))
            return (challenge, StructuredMemoryUIAcceptanceTests.sha(data), ack)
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
                  value["uiObserved"] as? Bool == true, let screenshotName = value["screenshotName"] as? String,
                  screenshotName == "\(stage.name).jpg", let screenshotSHA = value["screenshotSHA256"] as? String else {
                throw Failure("wrong-or-stale-operator-evidence")
            }
            let image = output.appendingPathComponent(screenshotName)
            guard image.resolvingSymlinksInPath() == image else { throw Failure("symlink-screenshot") }
            let imageBytes = try BoundedFileReader.read(at: image, maximumBytes: 8 * 1_024 * 1_024)
            guard !imageBytes.isTruncated, imageBytes.data.count > 1_024,
                  imageBytes.data.prefix(3) == Data([0xff, 0xd8, 0xff]),
                  StructuredMemoryUIAcceptanceTests.sha(imageBytes.data) == screenshotSHA else { throw Failure("genuine-current-jpeg-evidence-required") }
            // File bytes/hash bind evidence; actual UI observation belongs to
            // the operator. No screenshot/ACK is manufactured by this harness.
            return value
        }

        func check() throws {
            try Task.checkCancellation()
            guard ContinuousClock.now < deadline, window?.isVisible == true,
                  output == output.resolvingSymlinksInPath(), fixture == fixture.resolvingSymlinksInPath(),
                  ComputerAppProcessIdentity.live(bundleIdentifier: identity.bundleIdentifier, processID: identity.processID) == identity,
                  !runtime.engine.isModelLoaded, runtime.engine._generationStreamStartCountForTesting == 0,
                  !runtime.runSupervisor.hasActiveRun, !controller.isGenerating, !runtime.computerApps.isRunning,
                  store.threads.count == 2, library.models.isEmpty else { throw Failure("owned-idle-host-boundary-changed") }
            for thread in [local, temporary] {
                guard thread.messages.isEmpty, thread.runRecords.isEmpty, !thread.agentMode, !thread.projectContextEnabled,
                      thread.projectPath == nil, thread.projectBookmarkData == nil, !thread.councilEnabled,
                      runtime.computerApps.access(for: thread.runtimeDescriptor) == nil else { throw Failure("unexpected-task-project-or-app-access") }
            }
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
        static func factJSON(_ fact: MemoryFactSnapshot) -> [String: String] {
            ["id": fact.id.uuidString, "revision": fact.revision.uuidString, "text": fact.text,
             "storage": fact.storage.rawValue]
        }
        func cleanup() async {
            await controller.stopAndWait(using: runtime)
            try? await runtime.shutdown()
            if let window {
                do {
                    for sheet in try ownedSheets().reversed() {
                        sheet.sheetParent?.endSheet(sheet); sheet.orderOut(nil)
                    }
                } catch { completed = false }
                window.contentView = nil; window.close()
            }
            do { try store.shutdown() } catch { completed = false }
            joined = !runtime.engine.isModelLoaded && runtime.engine._generationStreamStartCountForTesting == 0
                && !runtime.runSupervisor.hasActiveRun && !runtime.computerApps.isRunning && !controller.isGenerating && window?.isVisible == false
        }
        func finish(_ failure: Error?) throws {
            let passed = failure == nil && completed && joined && results.count == stages.count
            let value: [String: Any] = ["kind": "structured-memory-ui-v1", "status": passed ? "passed" : "failed",
                "failure": failure.map { String(describing: $0) } ?? "", "nonce": nonce, "host": hostJSON,
                "sourceSHA256": sourceSHA, "executableSHA256": executableSHA, "stages": results,
                "cleanupJoined": joined, "modelStreams": runtime.engine._generationStreamStartCountForTesting,
                "productionStoreOpened": false, "ownerWindowsClosed": false, "elapsedSeconds": Date().timeIntervalSince(started)]
            try JSONSerialization.data(withJSONObject: value, options: [.sortedKeys, .prettyPrinted])
                .write(to: output.appendingPathComponent("result.json"), options: .withoutOverwriting)
            try Self.publish(try JSONSerialization.data(withJSONObject: ["status": passed ? "passed" : "failed", "stage": "finished", "nonce": nonce]),
                to: output.appendingPathComponent("checkpoint.json"))
            guard passed else { throw Failure("native-memory-ui-acceptance-failed") }
        }
        static func publish(_ data: Data, to destination: URL) throws {
            if FileManager.default.fileExists(atPath: destination.path) { try data.write(to: destination, options: .atomic); return }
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
              directory.path.hasPrefix(allowed.path + "/item10-ui"), directory.lastPathComponent == "harness-output",
              directory.deletingLastPathComponent().lastPathComponent.range(of: "^item10-ui[1-9][0-9]*$", options: .regularExpression) != nil,
              directory.deletingLastPathComponent().deletingLastPathComponent().path == allowed.path,
              (try? directory.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true else { throw Failure("owned-fresh-fact-ui-output-required") }
        return directory
    }
}
#endif
