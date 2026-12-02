import AppKit
import CryptoKit
import Foundation
import SwiftData
import SwiftUI
import XCTest
@testable import LLMini

#if DEBUG
/// Local draft: six remaining corrections in the actual Facts view. Only an external
/// operator writes current-stage evidence after genuine UI observation. This
/// test does not click controls, create approvals, capture screenshots or load models.
final class StructuredMemoryUIDeltaAcceptanceTests: XCTestCase {
    @MainActor
    func testNativeOwnedMemoryFactRemainingCorrections() async throws {
        let env = ProcessInfo.processInfo.environment
        guard env["LLMINI_FACT_UI_DELTA_ACCEPTANCE"] == "1" else { throw XCTSkip("Explicit isolated fact UI opt-in required") }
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
        let selectedStorage: String
        let uiChecks: [String: Bool]
        var name: String { String(format: "%02d", number) + "-" + label }
    }

    @MainActor
    private final class Harness {
        let output: URL, fixture: URL
        let nonce: String, sourceSHA: String
        let store: ChatStore, local: ChatThread, temporary: ChatThread
        let runtime: RuntimeCoordinator, controller: ChatController
        let identity: ComputerAppProcessIdentity
        let executableSHA: String
        let deadline = ContinuousClock.now.advanced(by: .seconds(1_740))
        let started = Date()
        var window: NSWindow?
        var results: [[String: Any]] = []
        var first: MemoryFactSnapshot?, meterFact: MemoryFactSnapshot?
        var staleTemporarySelection: UUID?
        var completed = false, joined = false
        var cleanupErrors: [String] = []
        var title: String { "LLMmini — fact UI \(nonce)" }
        var firstText: String { "Fact A \(nonce)" }
        var remoteText: String { "Concurrent fact \(nonce)" }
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
            let bundle = try XCTUnwrap(Bundle.main.bundleIdentifier)
            identity = try XCTUnwrap(ComputerAppProcessIdentity.live(bundleIdentifier: bundle,
                processID: ProcessInfo.processInfo.processIdentifier))
            let executable = try XCTUnwrap(Bundle.main.executableURL?.absoluteURL)
            guard executable.resolvingSymlinksInPath().path == identity.executablePath else { throw Failure("host-executable-mismatch") }
            executableSHA = StructuredMemoryUIDeltaAcceptanceTests.sha(try Data(contentsOf: executable))
        }

        var stages: [Stage] { [
            .init(number: 1, label: "meter-warning-open-editor", instructions: "This is the actual Memory facts view for the owned Local chat, preseeded with one declared fixture fact. Click Add fact, type exactly: \(meterText). Save once. Verify two rows and the saved-memory/context-meter warning with Retry context save. Open the original row exactly: \(firstText), and leave its unchanged editor open. Capture editor and warning together.", selectedStorage: "local", uiChecks: ["editorOpen": true, "meterWarningVisible": true, "retryContextVisible": true, "staleErrorVisible": false]),
            .init(number: 2, label: "stale-refusal-with-warning", instructions: "A declared fixture writer changed the stored original to: \(remoteText). In the still-open prior editor type exactly: Stale draft \(nonce). Save once. Verify stale-change error, retained stale draft and the earlier meter warning together. Do not discard yet.", selectedStorage: "local", uiChecks: ["editorOpen": true, "meterWarningVisible": true, "retryContextVisible": true, "staleErrorVisible": true, "staleDraftRetained": true]),
            .init(number: 3, label: "discard-clears-only-stale-error", instructions: "Click Discard draft once. Verify the editor closes and stale-change error disappears while the meter warning and Retry context save stay visible. The two stored rows must remain unchanged.", selectedStorage: "local", uiChecks: ["editorOpen": false, "meterWarningVisible": true, "retryContextVisible": true, "staleErrorVisible": false]),
            .init(number: 4, label: "temporary-picker-disabled", instructions: "The fixture now presents the same production Facts view for its owned Temporary chat. Verify Session selected, empty facts, Local-unavailable explanation and the storage segmented control disabled. Inspect actual AX enabled state, not only dim color. Do not force an alternate storage route.", selectedStorage: "session", uiChecks: ["emptyFacts": true, "storageAXEnabled": false, "localUnavailableExplanationVisible": true, "accessErrorVisible": false]),
            .init(number: 5, label: "unavailable-local-escape-ready", instructions: "The fixture deliberately saved stale Local presentation metadata on this same Temporary chat. Its real owner still refuses Local access. Verify Local is selected, an unavailable-access error is visible, and the storage segmented control is enabled so Session remains reachable. Do not click yet.", selectedStorage: "local", uiChecks: ["emptyFacts": true, "storageAXEnabled": true, "localUnavailableExplanationVisible": true, "accessErrorVisible": true]),
            .init(number: 6, label: "return-session", instructions: "Click Session once. Verify Session selected, empty facts, the access error cleared and the storage segmented control disabled again. The Local-unavailable helper explanation may remain. Capture the final state; after ACK the harness closes only its owned window.", selectedStorage: "session", uiChecks: ["emptyFacts": true, "storageAXEnabled": false, "localUnavailableExplanationVisible": true, "accessErrorVisible": false])
        ] }

        func access(_ thread: ChatThread? = nil) throws -> MemoryFactAccess {
            try store.memoryFactAccess(for: thread ?? local, scope: .personal)
        }
        func facts() throws -> [MemoryFactSnapshot] { try store.structuredMemoryFacts.list(access()) }

        func showFacts(for thread: ChatThread, in host: NSWindow) {
            let content = StructuredMemoryFactsView(thread: thread, controller: controller)
                .environment(runtime)
            // Declared fixture presentation, never an editor or picker action.
            // A new hosting view gives each actual production view its own state.
            host.contentView = NSHostingView(rootView: content)
        }

        func run() async throws {
            _ = try owner.selectStorage(.local, for: local.runtimeDescriptor.identity)
            first = try owner.remember(firstText, access: access()).value.fact
            let visible = try XCTUnwrap(NSScreen.main?.visibleFrame)
            guard visible.height >= 648, visible.width >= 640 else { throw Failure("fixture-workarea-too-small-for-declared-ui") }
            let host = NSWindow(contentRect: .init(x: visible.minX + 20, y: visible.minY + 20,
                width: 600, height: min(660, visible.height - 80)),
                styleMask: [.titled, .closable, .resizable], backing: .buffered, defer: false)
            host.isReleasedWhenClosed = false; host.title = title; host.appearance = NSAppearance(named: .darkAqua)
            window = host; showFacts(for: local, in: host); host.makeKeyAndOrderFront(nil)
            for stage in stages {
                try check()
                if stage.number == 1 { store.persistence.simulateSaveFailure(operation: "save runtime context reset") }
                if stage.number == 2 {
                    let original = try XCTUnwrap(first)
                    first = try owner.update(original, text: remoteText, access: access()).value.fact
                    guard let first, first.id == original.id, first.revision != original.revision else { throw Failure("declared-concurrent-update-mismatch") }
                }
                if stage.number == 4 { showFacts(for: temporary, in: host) }
                if stage.number == 5 {
                    guard try access(temporary).storage == .session,
                          try !owner.localAvailable(for: temporary.runtimeDescriptor.identity) else { throw Failure("temporary-owner-precondition") }
                    let revision = UUID()
                    // Deliberately invalid fixture metadata. Registered owner and
                    // actual access checks stay unchanged; no Local authority.
                    try store.updateChatSettings(temporary, operation: "fixture stale unavailable Local selection") {
                        $0.memoryFactStorageRaw = MemoryFactStorage.local.rawValue
                        $0.memoryFactSelectionRevision = revision
                    }
                    staleTemporarySelection = revision
                }
                let before = try facts()
                let checkpoint = try publish(stage)
                let evidence = try await awaitEvidence(stage, checkpoint: checkpoint)
                try check(); try verify(stage, before: before)
                results.append(["stage": stage.name, "status": "passed", "operatorEvidence": evidence,
                    "facts": try facts().map(Self.factJSON), "fixtureMutationOnly": [2, 5].contains(stage.number),
                    "injectedFailure": stage.number == 1,
                    "temporaryStorageRaw": temporary.memoryFactStorageRaw as Any? ?? NSNull(),
                    "temporarySelectionRevision": temporary.memoryFactSelectionRevision?.uuidString ?? ""])
            }
            completed = true
        }

        func verify(_ stage: Stage, before: [MemoryFactSnapshot]) throws {
            let rows = try facts()
            switch stage.number {
            case 1:
                guard rows.count == 2, rows.contains(try XCTUnwrap(first)),
                      let inserted = rows.first(where: { $0.text == meterText }) else { throw Failure("post-commit-meter-failure-mismatch") }
                meterFact = inserted
            case 2, 3:
                guard rows == before, rows.count == 2, rows.contains(try XCTUnwrap(first)),
                      first?.text == remoteText, rows.contains(try XCTUnwrap(meterFact)) else { throw Failure("stale-or-discard-unexpected-mutation") }
            case 4:
                guard rows == before, try access(temporary).storage == .session,
                      temporary.memoryFactStorageRaw == nil,
                      try store.structuredMemoryFacts.list(access(temporary)).isEmpty,
                      try !owner.localAvailable(for: temporary.runtimeDescriptor.identity) else { throw Failure("temporary-disabled-boundary-mismatch") }
            case 5:
                guard rows == before, temporary.memoryFactStorageRaw == MemoryFactStorage.local.rawValue,
                      temporary.memoryFactSelectionRevision == staleTemporarySelection,
                      try !owner.localAvailable(for: temporary.runtimeDescriptor.identity) else { throw Failure("stale-unavailable-selection-mismatch") }
                do { _ = try access(temporary); throw Failure("invalid-temporary-Local-access-was-admitted") }
                catch MemoryFactError.localUnavailable { }
            case 6:
                guard rows == before, temporary.memoryFactStorageRaw == MemoryFactStorage.session.rawValue,
                      temporary.memoryFactSelectionRevision != staleTemporarySelection,
                      try access(temporary).storage == .session,
                      try store.structuredMemoryFacts.list(access(temporary)).isEmpty,
                      try !owner.localAvailable(for: temporary.runtimeDescriptor.identity) else { throw Failure("return-session-boundary-mismatch") }
            default: throw Failure("undeclared-delta-stage")
            }
            // Fresh contexts prove actual registered-owner saves. Temporary
            // selection never appears in the separate Local graph.
            for thread in [local, temporary] {
                let fresh = ModelContext(try XCTUnwrap(thread.modelContext).container)
                fresh.autosaveEnabled = false
                let chats = try fresh.fetch(FetchDescriptor<ChatThread>())
                guard chats.count == 1, chats[0].id == thread.id,
                      chats[0].memoryFactStorageRaw == thread.memoryFactStorageRaw,
                      chats[0].memoryFactSelectionRevision == thread.memoryFactSelectionRevision else { throw Failure("selection-not-visible-in-fresh-owned-context") }
                let records = try fresh.fetch(FetchDescriptor<StoredMemoryFact>())
                if thread === temporary {
                    guard records.isEmpty else { throw Failure("temporary-facts-escaped-session-owner") }
                    continue
                }
                let diskFacts = try records.map { record in
                    MemoryFactSnapshot(id: record.id, revision: record.revision, storage: .local,
                        scope: try JSONDecoder().decode(MemoryFactScope.self, from: record.scopeData), text: record.text,
                        createdAt: record.createdAt, updatedAt: record.updatedAt,
                        origin: try JSONDecoder().decode(MemoryFactOrigin.self, from: record.originData))
                }
                guard diskFacts.sorted(by: { $0.id.uuidString < $1.id.uuidString })
                    == rows.sorted(by: { $0.id.uuidString < $1.id.uuidString }) else { throw Failure("fact-commit-not-visible-in-fresh-local-context") }
            }
        }

        func publish(_ stage: Stage) throws -> (String, String, URL) {
            let challenge = UUID().uuidString.lowercased()
            let ack = output.appendingPathComponent("operator-\(stage.name).json")
            guard !FileManager.default.fileExists(atPath: ack.path) else { throw Failure("preseeded-operator-evidence") }
            let value: [String: Any] = ["status": "awaiting-operator", "kind": "structured-memory-ui-delta-v1", "stage": stage.name,
                "nonce": nonce, "challenge": challenge, "publishedAt": Date().timeIntervalSince1970,
                "stageTimeoutSeconds": 210, "overallTimeoutSeconds": 1_740, "host": hostJSON,
                "windowTitle": title, "windowNumber": window?.windowNumber ?? -1,
                "windowFrame": window.map { [$0.frame.minX, $0.frame.minY, $0.frame.width, $0.frame.height] } ?? [],
                "visibleFrame": window?.screen.map { [$0.visibleFrame.minX, $0.visibleFrame.minY, $0.visibleFrame.width, $0.visibleFrame.height] } ?? [],
                "ownedSheetFrames": try ownedSheets().map { [$0.frame.minX, $0.frame.minY, $0.frame.width, $0.frame.height] },
                "sourceSHA256": sourceSHA, "executableSHA256": executableSHA,
                "instructions": stage.instructions, "operatorEvidencePath": ack.path,
                "localThreadID": local.id.uuidString, "temporaryThreadID": temporary.id.uuidString,
                "requiredUIChecks": stage.uiChecks, "selectedStorage": stage.selectedStorage,
                "modelStreams": runtime.engine._generationStreamStartCountForTesting,
                "factsBefore": try facts().map(Self.factJSON)]
            let data = try JSONSerialization.data(withJSONObject: value, options: [.sortedKeys, .prettyPrinted])
            try Self.publish(data, to: output.appendingPathComponent("checkpoint.json"))
            return (challenge, StructuredMemoryUIDeltaAcceptanceTests.sha(data), ack)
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
                  value["selectedStorage"] as? String == stage.selectedStorage, let screenshotName = value["screenshotName"] as? String,
                  screenshotName == "\(stage.name).jpg", let screenshotSHA = value["screenshotSHA256"] as? String else {
                throw Failure("wrong-or-stale-operator-evidence")
            }
            let image = output.appendingPathComponent(screenshotName)
            guard image.resolvingSymlinksInPath() == image else { throw Failure("symlink-screenshot") }
            let imageBytes = try BoundedFileReader.read(at: image, maximumBytes: 8 * 1_024 * 1_024)
            guard !imageBytes.isTruncated, imageBytes.data.count > 1_024,
                  imageBytes.data.prefix(3) == Data([0xff, 0xd8, 0xff]),
                  StructuredMemoryUIDeltaAcceptanceTests.sha(imageBytes.data) == screenshotSHA else { throw Failure("genuine-current-jpeg-evidence-required") }
            // File bytes/hash bind evidence; actual UI observation belongs to
            // the operator. No screenshot/ACK is manufactured by this harness.
            return value
        }

        func check() throws {
            try Task.checkCancellation()
            guard ContinuousClock.now < deadline, window?.isVisible == true, window?.title == title,
                  (window?.windowNumber ?? 0) > 0,
                  output == output.resolvingSymlinksInPath(), fixture == fixture.resolvingSymlinksInPath(),
                  ComputerAppProcessIdentity.live(bundleIdentifier: identity.bundleIdentifier, processID: identity.processID) == identity,
                  !runtime.engine.isModelLoaded, runtime.engine._generationStreamStartCountForTesting == 0,
                  !runtime.runSupervisor.hasActiveRun, !controller.isGenerating, !runtime.computerApps.isRunning,
                  store.threads.count == 2 else { throw Failure("owned-idle-host-boundary-changed") }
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
            do { try await runtime.shutdown() } catch { cleanupErrors.append("runtime: \(error)") }
            if let window {
                do {
                    for sheet in try ownedSheets().reversed() {
                        sheet.sheetParent?.endSheet(sheet); sheet.orderOut(nil)
                    }
                } catch { cleanupErrors.append("sheets: \(error)") }
                window.contentView = nil; window.close()
            }
            do { try store.shutdown() } catch { cleanupErrors.append("store: \(error)") }
            joined = cleanupErrors.isEmpty && runtime.engine.isModelLifecycleFullyReleased && controller.pendingApproval == nil
                && !runtime.engine.isModelLoaded && runtime.engine._generationStreamStartCountForTesting == 0
                && !runtime.runSupervisor.hasActiveRun && !runtime.computerApps.isRunning && !controller.isGenerating && window?.isVisible == false
        }
        func finish(_ failure: Error?) throws {
            let passed = failure == nil && completed && joined && results.count == stages.count
            let value: [String: Any] = ["kind": "structured-memory-ui-delta-v1", "status": passed ? "passed" : "failed",
                "failure": failure.map { String(describing: $0) } ?? "", "nonce": nonce, "host": hostJSON,
                "sourceSHA256": sourceSHA, "executableSHA256": executableSHA, "stages": results,
                "cleanupJoined": joined, "cleanupErrors": cleanupErrors, "modelStreams": runtime.engine._generationStreamStartCountForTesting,
                "productionStoreOpened": false, "ownerWindowsClosed": false, "directProductionFactsView": true, "elapsedSeconds": Date().timeIntervalSince(started)]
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
