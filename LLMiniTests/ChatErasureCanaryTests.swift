import Darwin
import Foundation
import SQLite3
import SwiftData
import XCTest
@testable import LLMini

@MainActor
final class ChatErasureCanaryTests: XCTestCase {
    func testProductionGraphPermanentDeleteLeavesNoBytes() async throws {
        let fixture = try Fixture()
        try assertScannerControls(in: fixture.root)
        let seeded = try fixture.seed(mode: .local)
        let kept = try fixture.store.createThread(mode: .local)
        try fixture.store.setMemoryFactStorage(.local, for: kept)
        let keptAccess = try fixture.store.memoryFactAccess(for: kept, scope: .personal)
        let manual = try fixture.store.structuredMemoryFacts.remember(
            "Manual fact retained", access: keptAccess, origin: .manual).fact
        try fixture.store.setMemoryFactStorage(.session, for: kept)
        let sessionAccess = try fixture.store.memoryFactAccess(for: kept, scope: .personal)
        let context = try XCTUnwrap(seeded.thread.modelContext)
        XCTAssertNotNil(seeded.scheduledRun)
        // Another chat's schedule once ran into the deleted chat: its history
        // row stays, without the deleted chat's identities.
        let keptSession = try fixture.store.persistence.session(for: kept.modelContext, operation: "seed another chat's run")
        let keptTask = ScheduledTask(title: "Kept schedule", instructions: "Kept", firstRunAt: .now,
                                     recurrence: .once, destination: .newChat, origin: .user)
        try keptSession.insert(keptTask); keptTask.thread = kept; kept.scheduledTasks.append(keptTask)
        let foreignRun = ScheduledTaskRun(scheduledFor: .now, status: .completed, targetThreadID: seeded.thread.id)
        foreignRun.modeStorage = "computer"; foreignRun.computerGrantRevision = UUID()
        foreignRun.executionDate = .now; foreignRun.executionTimeZone = "Asia/Manila"
        try keptSession.insert(foreignRun); foreignRun.task = keptTask; keptTask.runs.append(foreignRun)
        try keptSession.save(operation: "seed another chat's run")
        XCTAssertEqual(try fixture.store.memoryFactCount(savedBy: [seeded.thread]), 2)

        try fixture.store.archive([seeded.thread])
        XCTAssertEqual(fixture.store.archivedThreads.map(\.id), [seeded.thread.id])
        XCTAssertEqual(try scan(fixture.root, canaries: seeded.canaries), Set(seeded.canaries.keys).subtracting(["sessionFact"]),
                       "Archiving must retain every persisted canary")

        // Warm both content-bearing presentation caches before erasure.
        for message in seeded.thread.messages { _ = message.parsedThinking }
        for run in seeded.thread.runRecords { _ = run.runtimeState; _ = run.comparisonState }
        let outcome = try await fixture.store.deletePermanently([seeded.thread])
        XCTAssertEqual(outcome, .erased)
        XCTAssertTrue(fixture.store.archivedThreads.isEmpty)
        XCTAssertEqual(fixture.store.threads.map(\.id), [kept.id])
        try assertDeletedGraph(in: context)
        let facts = try context.fetch(FetchDescriptor<StoredMemoryFact>())
        XCTAssertEqual(facts.map(\.id), [manual.id], "Only the deleted chat's agent facts go")
        XCTAssertTrue(try fixture.store.structuredMemoryFacts.list(sessionAccess).isEmpty)
        let history = try context.fetch(FetchDescriptor<ScheduledTaskRun>())
        XCTAssertEqual(history.map(\.id), [foreignRun.id], "The deleted chat's own schedule runs leave with it")
        XCTAssertNil(history.first?.targetThreadID)
        XCTAssertNil(history.first?.queuedTurnID)
        XCTAssertNil(history.first?.agentRunID)
        XCTAssertNil(history.first?.modeStorage); XCTAssertNil(history.first?.computerGrantRevision)
        XCTAssertNil(history.first?.executionDate); XCTAssertNil(history.first?.executionTimeZone)
        XCTAssertEqual(try context.fetch(FetchDescriptor<ScheduledTask>()).map(\.id), [keptTask.id])
        XCTAssertEqual(fixture.localKnowledge.retainedChatCount, 0)
        XCTAssertFalse(FileManager.default.fileExists(atPath: fixture.promptCacheDirectory
            .appendingPathComponent(seeded.thread.id.uuidString.lowercased()).path))
        try assertErased(fixture.storeURL, canaries: seeded.canaries)
        try await fixture.close()
    }

    func testErasureFallsBackAndFinishesBeforeTheNextOpen() async throws {
        let failure = ChatStoreErasure.Report(outcome: .busy, detail: .init(step: .checkpointBefore))
        let blocked = ChatStoreErasure.Dependencies(attempt: { _, _ in failure },
                                                  child: { _ in failure }, retryDelays: [])
        let storeURL: URL, canaries: [String: String]
        do {
            let fixture = try Fixture(erasure: blocked)
            storeURL = fixture.storeURL
            try assertScannerControls(in: fixture.root)
            let seeded = try fixture.seed(mode: .local)
            canaries = seeded.canaries
            let outcome = try await fixture.store.deletePermanently([seeded.thread])
            XCTAssertNotEqual(outcome, .erased)
            XCTAssertNotNil(fixture.store.erasureDetail)
            XCTAssertTrue(ChatStoreErasure.hasPendingErasure(at: fixture.storeURL))
            let marker = ChatStoreErasure.markerURL(for: fixture.storeURL)
            let attributes = try FileManager.default.attributesOfItem(atPath: marker.path)
            XCTAssertEqual((attributes[.posixPermissions] as? NSNumber)?.intValue, 0o600)
            XCTAssertEqual(try Data(contentsOf: marker).count, 0)
            XCTAssertFalse(try scan(fixture.root, canaries: seeded.canaries).isEmpty)
            try await fixture.close()
        }
        // Keep this SwiftData store for the guarded abandoned-run sweep too:
        // the reopened container may retain SQLite handles after shutdown.
        var checkedBeforeOpen = false
        let opening = LocalChatStore.OpeningDependencies(
            defaultStoreURL: { _ in storeURL },
            makeContainer: { url in
                // This observation occurs before the next ModelContainer exists.
                try self.assertErased(url, canaries: canaries)
                checkedBeforeOpen = true
                return try LocalChatStore.makeContainer(at: url)
            })
        let reopened = try AppChatStoreOpening.open(
            primary: { try ChatStore(localStoreURL: storeURL, opening: opening) },
            fallback: { _ in throw CanaryFixtureError.unexpectedFallback })
        XCTAssertTrue(checkedBeforeOpen)
        XCTAssertTrue(reopened.threads.isEmpty)
        try assertErased(storeURL, canaries: canaries)
        try reopened.shutdown()
    }

    func testTemporaryChatTranscriptNeverTouchesPersistentStore() async throws {
        let fixture = try Fixture()
        try assertScannerControls(in: fixture.root)
        let seeded = try fixture.seed(mode: .temporary)
        XCTAssertEqual(fixture.temporaryKnowledge.retainedChatCount, 1)
        XCTAssertEqual(fixture.localKnowledge.retainedChatCount, 0)
        XCTAssertTrue(try scan(fixture.root, canaries: seeded.canaries).isEmpty)
        try fixture.store.archive([seeded.thread])
        try await fixture.close()
        XCTAssertTrue(fixture.store.threads.isEmpty)
        XCTAssertTrue(fixture.store.archivedThreads.isEmpty)
        XCTAssertEqual(fixture.temporaryKnowledge.retainedChatCount, 0)
        XCTAssertTrue(try scan(fixture.root, canaries: seeded.canaries).isEmpty,
                      "No temporary payload or identity may appear in app storage or LLMmini temporary files")
    }

    func testTemporaryChatCommandLogsAreErasedAtShutdown() async throws {
        let fixture = try Fixture()
        let seeded = try fixture.seed(mode: .temporary)
        let local = try fixture.seed(mode: .local)
        let run = try XCTUnwrap(seeded.thread.runRecords.first)
        let content = canary()
        let log = try XCTUnwrap(CommandOutputLog.save(content, runID: run.id, in: fixture.commandLogDirectory))
        defer {
            try? CommandOutputLog.erase(runIDs: [run.id], in: fixture.commandLogDirectory)
            try? FileManager.default.removeItem(at: fixture.commandLogDirectory)
        }
        XCTAssertEqual(try scan(fixture.root, canaries: ["commandLog": content]), ["commandLog"])
        try fixture.store.archive([seeded.thread])
        try await fixture.close()
        XCTAssertFalse(FileManager.default.fileExists(atPath: log.deletingLastPathComponent().path))
        XCTAssertTrue(try scan(fixture.root, canaries: ["commandLog": content]).isEmpty)
        // Quitting discards temporary data, not a saved chat's logs.
        XCTAssertTrue(try scan(fixture.root, canaries: local.canaries).contains("commandLog"))
    }

    /// What an MCP server of a chat without a project wrote in its working
    /// folder goes with that chat: at quit for a Temporary chat, on deletion
    /// for a saved one. Another chat's folder stays.
    func testMCPWorkingFolderLeavesWithItsChat() async throws {
        let fixture = try Fixture()
        let temporary = try fixture.seed(mode: .temporary)
        let deleted = try fixture.seed(mode: .local), kept = try fixture.seed(mode: .local)
        let folders = [temporary, deleted, kept].map { MCPChatSession.workingFolder(chat: $0.thread.id) }
        defer { for folder in folders { try? FileManager.default.removeItem(at: folder) } }
        for folder in folders {
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            try Data(canary().utf8).write(to: folder.appendingPathComponent("server-output.txt"))
        }
        _ = try fixture.store.delete([deleted.thread])
        XCTAssertFalse(FileManager.default.fileExists(atPath: folders[1].path), "a deleted chat's MCP folder stayed")
        try await fixture.close()
        XCTAssertFalse(FileManager.default.fileExists(atPath: folders[0].path), "a temporary chat's MCP folder outlived the quit")
        XCTAssertTrue(FileManager.default.fileExists(atPath: folders[2].appendingPathComponent("server-output.txt").path))
    }

    func testTemporaryCommandLogsAreErasedWhenShutdownCannotSaveLocalChats() async throws {
        let fixture = try Fixture()
        let seeded = try fixture.seed(mode: .temporary)
        let run = try XCTUnwrap(seeded.thread.runRecords.first)
        let content = canary()
        let log = try XCTUnwrap(CommandOutputLog.save(content, runID: run.id, in: fixture.commandLogDirectory))
        fixture.store.persistence.simulateSaveFailure(operation: "save local chats")
        XCTAssertThrowsError(try fixture.store.shutdown())
        XCTAssertFalse(FileManager.default.fileExists(atPath: log.deletingLastPathComponent().path))
        XCTAssertTrue(try scan(fixture.root, canaries: ["commandLog": content]).isEmpty)
        XCTAssertTrue(fixture.store.threads.contains(where: { $0.id == seeded.thread.id }),
                      "A failed shutdown leaves the temporary transcript available in memory")
        try await fixture.close()
    }

    func testCommandLogLaunchExpiryPreservesRecentAndUnownedTargets() throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("CommandLogExpiry-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true,
                                                attributes: [.posixPermissions: 0o700])
        defer { try? FileManager.default.removeItem(at: root) }
        let now = Date()
        let oldID = UUID(), recentID = UUID(), linkedID = UUID()
        let old = root.appendingPathComponent(oldID.uuidString.lowercased())
        let recent = root.appendingPathComponent(recentID.uuidString.lowercased())
        let outside = root.appendingPathComponent("unrecognized-owner-data")
        for folder in [old, recent, outside] {
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: false,
                                                    attributes: [.posixPermissions: 0o700])
            try Data(canary().utf8).write(to: folder.appendingPathComponent("output.log"))
        }
        let oldDate = now.addingTimeInterval(-CommandOutputLog.retentionInterval - 1)
        for folder in [old, outside] {
            try FileManager.default.setAttributes([.modificationDate: oldDate], ofItemAtPath: folder.path)
        }
        try FileManager.default.createSymbolicLink(
            at: root.appendingPathComponent(linkedID.uuidString.lowercased()), withDestinationURL: outside)
        CommandOutputLog.purgeExpired(in: root, now: now)
        XCTAssertFalse(FileManager.default.fileExists(atPath: old.path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: recent.path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: outside.appendingPathComponent("output.log").path))
        XCTAssertThrowsError(try CommandOutputLog.erase(runIDs: [linkedID], in: root))
        XCTAssertTrue(FileManager.default.fileExists(atPath: outside.appendingPathComponent("output.log").path))
    }

    func testCommandLogExpiryWaitsForWriterAndChecksAgeUnderTheSameLock() async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("CommandLogLock-\(UUID())")
        defer { try? FileManager.default.removeItem(at: root) }
        let runID = UUID()
        let log = try XCTUnwrap(CommandOutputLog.save(canary(), runID: runID, in: root))
        let folder = log.deletingLastPathComponent()
        let descriptor = Darwin.open(root.path, O_RDONLY | O_DIRECTORY | O_NOFOLLOW)
        XCTAssertGreaterThanOrEqual(descriptor, 0)
        guard descriptor >= 0 else { return }
        defer { Darwin.close(descriptor) }

        XCTAssertEqual(flock(descriptor, LOCK_EX), 0)
        let writes = CanaryCallCounter()
        let output = canary()
        let writer = Task.detached {
            writes.increment()
            let result = CommandOutputLog.save(output, runID: runID, in: root)
            writes.increment()
            return result
        }
        for _ in 0..<100 where writes.count == 0 { try? await Task.sleep(for: .milliseconds(1)) }
        try? await Task.sleep(for: .milliseconds(30))
        XCTAssertEqual(writes.count, 1, "A writer waits for the common directory lock")
        XCTAssertEqual(flock(descriptor, LOCK_UN), 0)
        let written = await writer.value
        XCTAssertNotNil(written)

        let now = Date()
        try FileManager.default.setAttributes(
            [.modificationDate: now.addingTimeInterval(-CommandOutputLog.retentionInterval - 1)],
            ofItemAtPath: folder.path)
        XCTAssertEqual(flock(descriptor, LOCK_EX), 0)
        let purges = CanaryCallCounter()
        let purge = Task.detached {
            purges.increment()
            CommandOutputLog.purgeExpired(in: root, now: now)
            purges.increment()
        }
        for _ in 0..<100 where purges.count == 0 { try? await Task.sleep(for: .milliseconds(1)) }
        try? await Task.sleep(for: .milliseconds(30))
        XCTAssertEqual(purges.count, 1, "Expiry must wait before reading the run's age")
        XCTAssertTrue(FileManager.default.fileExists(atPath: folder.path))
        // Represents the final metadata update by the writer holding this
        // lock. An expiry check made before acquiring it would delete new data.
        var refreshError: Error?
        do { try FileManager.default.setAttributes([.modificationDate: now], ofItemAtPath: folder.path) }
        catch { refreshError = error }
        XCTAssertEqual(flock(descriptor, LOCK_UN), 0)
        await purge.value
        if let refreshError { throw refreshError }
        XCTAssertTrue(FileManager.default.fileExists(atPath: folder.path))
        XCTAssertTrue(try scan(root, canaries: ["freshCommandLog": output]).contains("freshCommandLog"))
    }

    func testChatDeletionKeepsOtherChatsCommandLogsAndUnlinksLogSymlinksOnly() async throws {
        let fixture = try Fixture()
        let removed = try fixture.seed(mode: .local), kept = try fixture.seed(mode: .local)
        let run = try XCTUnwrap(removed.thread.runRecords.first)
        let folder = fixture.commandLogDirectory.appendingPathComponent(run.id.uuidString.lowercased())
        let outside = fixture.root.appendingPathComponent("kept-owner-file")
        try Data("Kept outside target".utf8).write(to: outside)
        try FileManager.default.createSymbolicLink(at: folder.appendingPathComponent("linked.log"),
                                                 withDestinationURL: outside)
        let outcome = try await fixture.store.deletePermanently([removed.thread])
        XCTAssertEqual(outcome, .erased)
        XCTAssertFalse(FileManager.default.fileExists(atPath: folder.path))
        XCTAssertEqual(try String(contentsOf: outside, encoding: .utf8), "Kept outside target")
        XCTAssertTrue(try scan(fixture.root, canaries: removed.canaries).isEmpty)
        XCTAssertTrue(try scan(fixture.root, canaries: kept.canaries).contains("commandLog"))
        _ = try await fixture.store.deletePermanently([kept.thread])
        try await fixture.close()
    }

    func testEraseAllChats() async throws {
        let fixture = try Fixture()
        try assertScannerControls(in: fixture.root)
        let active = try fixture.seed(mode: .local)
        let archived = try fixture.seed(mode: .local)
        let temporary = try fixture.seed(mode: .temporary)
        try fixture.store.archive([archived.thread])
        let access = try fixture.store.memoryFactAccess(for: active.thread, scope: .personal)
        let manualCanary = canary()
        _ = try fixture.store.structuredMemoryFacts.remember(manualCanary, access: access, origin: .manual)
        var canaries = combined([active.canaries, archived.canaries, temporary.canaries])
        canaries["manual"] = manualCanary
        let temporaryLogCanary = canary()
        canaries["temporaryCommandLog"] = temporaryLogCanary
        let temporaryRun = try XCTUnwrap(temporary.thread.runRecords.first)
        _ = try XCTUnwrap(CommandOutputLog.save(temporaryLogCanary, runID: temporaryRun.id,
                                                in: fixture.commandLogDirectory))
        let context = try XCTUnwrap(active.thread.modelContext)
        let orphan = ScheduledTaskRun(scheduledFor: .now, status: .completed,
                                      detail: canary(), targetThreadID: UUID(), queuedTurnID: UUID())
        orphan.agentRunID = UUID()
        canaries["orphanDetail"] = orphan.detail
        canaries["orphanChat"] = orphan.targetThreadID?.uuidString
        canaries["orphanQueue"] = orphan.queuedTurnID?.uuidString
        canaries["orphanRun"] = orphan.agentRunID?.uuidString
        let session = try fixture.store.persistence.session(for: context, operation: "seed orphan run")
        try session.insert(orphan)
        try session.save(operation: "seed orphan run")
        let orphanCache = fixture.promptCacheDirectory.appendingPathComponent(UUID().uuidString.lowercased(), isDirectory: true)
        try FileManager.default.createDirectory(at: orphanCache, withIntermediateDirectories: true)
        let orphanCacheCanary = canary()
        canaries["orphanPromptCache"] = orphanCacheCanary
        try Data(orphanCacheCanary.utf8).write(to: orphanCache.appendingPathComponent("cache.safetensors"))

        let outcome = try await fixture.store.eraseAllChats(includingManualMemoryFacts: true)
        XCTAssertEqual(outcome, .erased)
        XCTAssertTrue(fixture.store.threads.isEmpty)
        XCTAssertTrue(fixture.store.archivedThreads.isEmpty)
        XCTAssertEqual(try context.fetchCount(FetchDescriptor<ChatThread>()), 0)
        XCTAssertEqual(try context.fetchCount(FetchDescriptor<StoredMemoryFact>()), 0)
        XCTAssertEqual(try context.fetchCount(FetchDescriptor<ScheduledTaskRun>()), 0,
                       "Erase All leaves no run history, including runs detached from any schedule")
        XCTAssertEqual(try context.fetchCount(FetchDescriptor<ScheduledTask>()), 0)
        try assertDeletedGraph(in: context)
        XCTAssertEqual(fixture.localKnowledge.retainedChatCount, 0)
        XCTAssertEqual(fixture.temporaryKnowledge.retainedChatCount, 0)
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(at: fixture.promptCacheDirectory,
            includingPropertiesForKeys: nil), [])
        try assertErased(fixture.storeURL, canaries: canaries)
        try await fixture.close()
    }

    func testEraseAllCanKeepManualMemoryFacts() async throws {
        let fixture = try Fixture()
        try assertScannerControls(in: fixture.root)
        let seeded = try fixture.seed(mode: .local)
        let access = try fixture.store.memoryFactAccess(for: seeded.thread, scope: .personal)
        let manual = try fixture.store.structuredMemoryFacts.remember(
            "Explicitly kept manual fact", access: access, origin: .manual).fact
        let context = try XCTUnwrap(seeded.thread.modelContext)
        let outcome = try await fixture.store.eraseAllChats(includingManualMemoryFacts: false)
        XCTAssertEqual(outcome, .erased)
        let facts = try context.fetch(FetchDescriptor<StoredMemoryFact>())
        XCTAssertEqual(facts.map(\.id), [manual.id])
        XCTAssertEqual(facts.map(\.text), [manual.text])
        try assertErased(fixture.storeURL, canaries: seeded.canaries)
        try await fixture.close()
    }

    func testChildFallbackFinishesWhenEveryInProcessAttemptFails() async throws {
        let childCalls = CanaryCallCounter()
        let blocked = ChatStoreErasure.Dependencies(
            attempt: { _, _ in .init(outcome: .busy, detail: .init(step: .checkpointBefore, code: SQLITE_BUSY)) },
            child: { url in
                childCalls.increment()
                return ChatStoreErasure.diagnose(at: url)
            }, retryDelays: [])
        let fixture = try Fixture(erasure: blocked)
        try assertScannerControls(in: fixture.root)
        let seeded = try fixture.seed(mode: .local)
        XCTAssertEqual(childCalls.count, 0, "Opening the fixture must not launch a helper")
        let outcome = try await fixture.store.deletePermanently([seeded.thread])
        XCTAssertEqual(outcome, .erased)
        XCTAssertEqual(childCalls.count, 1)
        try assertErased(fixture.storeURL, canaries: seeded.canaries)
        try await fixture.close()
    }

    func testBlockedCheckpointReportsNumbersAndRecoversAfterReaderCloses() throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("ErasureDiagnostic-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let url = root.appendingPathComponent("Chats.store")
        let secret = canary()
        try withDatabase(url, create: true) { writer in
            try sql(writer, "PRAGMA journal_mode=WAL")
            try sql(writer, "CREATE TABLE fixture (value TEXT)")
            try sql(writer, "INSERT INTO fixture VALUES ('\(secret)')")
            XCTAssertEqual(try integer(url, "PRAGMA wal_checkpoint(TRUNCATE)"), 0)
            try withDatabase(url) { reader in
                try sql(reader, "BEGIN")
                try sql(reader, "SELECT * FROM fixture")
                try sql(writer, "INSERT INTO fixture VALUES ('later')")
                let report = ChatStoreErasure.diagnose(at: url, busyTimeoutMilliseconds: 20)
                XCTAssertEqual(report.outcome, .busy)
                XCTAssertEqual(report.detail.step, .checkpointBefore)
                XCTAssertEqual(report.detail.open, SQLITE_OK)
                XCTAssertEqual(report.detail.trustedSchema, SQLITE_OK)
                XCTAssertEqual(report.detail.secureDelete, SQLITE_OK)
                XCTAssertEqual(report.detail.tempStore, SQLITE_OK)
                XCTAssertEqual(report.detail.code, SQLITE_BUSY)
                let checkpoint = try XCTUnwrap(report.detail.before)
                XCTAssertEqual(checkpoint.prepare, SQLITE_OK)
                XCTAssertEqual(checkpoint.step, SQLITE_ROW)
                XCTAssertEqual(checkpoint.busy, 1)
                XCTAssertGreaterThan(try XCTUnwrap(checkpoint.log), try XCTUnwrap(checkpoint.checkpointed))
                XCTAssertNil(report.detail.vacuum)
                XCTAssertNil(report.detail.after)
                let encoded = String(decoding: try JSONEncoder().encode(report.detail), as: UTF8.self)
                XCTAssertFalse(encoded.contains(secret))
                XCTAssertFalse(encoded.contains(root.path))
                XCTAssertFalse(encoded.contains("SELECT"))
                try sql(reader, "ROLLBACK")
            }
            let finished = ChatStoreErasure.diagnose(at: url)
            XCTAssertEqual(finished.outcome, .erased)
            XCTAssertEqual(finished.detail.vacuum, SQLITE_OK)
            XCTAssertEqual(finished.detail.vacuumMessage, 0)
            XCTAssertEqual(finished.detail.before?.busy, 0)
            XCTAssertEqual(finished.detail.after?.busy, 0)
            XCTAssertEqual(finished.detail.after?.log, 0)
            XCTAssertEqual(finished.detail.after?.checkpointed, 0)
        }
    }

    /// A home under /private/tmp is reported as /tmp, and a user may link a
    /// data folder elsewhere. Linked directories erase; a linked store never does.
    func testErasureFollowsLinkedDirectoriesButNeverALinkedStore() throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("ErasureLinkedDirectory-\(UUID())")
        let real = root.appendingPathComponent("real", isDirectory: true)
        try FileManager.default.createDirectory(at: real, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let linked = root.appendingPathComponent("linked", isDirectory: true)
        try FileManager.default.createSymbolicLink(at: linked, withDestinationURL: real)
        let url = real.appendingPathComponent("Chats.store")
        let secret = canary()
        try withDatabase(url, create: true) { connection in
            try sql(connection, "PRAGMA journal_mode=WAL")
            try sql(connection, "PRAGMA secure_delete=OFF")
            try sql(connection, "CREATE TABLE fixture (value TEXT)")
            try sql(connection, "INSERT INTO fixture VALUES ('\(secret)' || zeroblob(3000))")
            try sql(connection, "DELETE FROM fixture")
        }
        let report = ChatStoreErasure.diagnose(at: linked.appendingPathComponent("Chats.store"))
        XCTAssertEqual(report.outcome, .erased, report.detail.shortCode)
        XCTAssertTrue(ChatStoreErasure.isRecognizableStore(at: linked.appendingPathComponent("Chats.store")))
        for suffix in ["", "-wal", "-shm"] {
            let file = URL(fileURLWithPath: url.path + suffix)
            guard FileManager.default.fileExists(atPath: file.path) else { continue }
            XCTAssertNil(try Data(contentsOf: file).range(of: Data(secret.utf8)), suffix)
        }

        let linkedStore = root.appendingPathComponent("Linked.store")
        try FileManager.default.createSymbolicLink(at: linkedStore, withDestinationURL: url)
        let original = try Data(contentsOf: url)
        XCTAssertNotEqual(ChatStoreErasure.diagnose(at: linkedStore).outcome, .erased)
        XCTAssertEqual(try Data(contentsOf: url), original)
    }

    func testMissingStoresAndSymlinksCannotCreateOrRedirectErasure() throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("ErasureBoundary-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let missing = root.appendingPathComponent("Missing.store")
        XCTAssertEqual(ChatStoreErasure.diagnose(at: missing).outcome, .notNeeded)
        XCTAssertFalse(FileManager.default.fileExists(atPath: missing.path))
        let target = root.appendingPathComponent("Chats.store")
        try withDatabase(target, create: true) { try sql($0, "CREATE TABLE fixture (value TEXT)") }
        let original = try Data(contentsOf: target)
        let link = root.appendingPathComponent("Linked.store")
        try FileManager.default.createSymbolicLink(at: link, withDestinationURL: target)
        let refused = ChatStoreErasure.diagnose(at: link)
        XCTAssertEqual(refused.detail.step, .open)
        XCTAssertNotEqual(refused.outcome, .erased)
        XCTAssertNotEqual(refused.detail.open, SQLITE_OK)
        XCTAssertEqual(try Data(contentsOf: target), original)

        let marker = ChatStoreErasure.markerURL(for: target)
        try FileManager.default.createSymbolicLink(at: marker, withDestinationURL: target)
        XCTAssertNotEqual(ChatStoreErasure.markPending(at: target), 0)
        XCTAssertEqual(try Data(contentsOf: target), original)
        XCTAssertEqual(ChatStoreErasure.handleCommandLine(
            ["app", ChatStoreErasure.helperArgument, missing.path], expectedStoreURL: target), 64)
        XCTAssertEqual(ChatStoreErasure.handleCommandLine(
            ["app", ChatStoreErasure.helperArgument, link.path], expectedStoreURL: target), 64)
        XCTAssertEqual(ChatStoreErasure.handleCommandLine(
            ["app", ChatStoreErasure.helperArgument, link.path], expectedStoreURL: link), 64)
        XCTAssertEqual(try Data(contentsOf: target), original)
        XCTAssertFalse(FileManager.default.fileExists(atPath: missing.path))
    }

    private func assertDeletedGraph(in context: ModelContext, file: StaticString = #filePath, line: UInt = #line) throws {
        XCTAssertEqual(try context.fetchCount(FetchDescriptor<StoredMessage>()), 0, file: file, line: line)
        XCTAssertEqual(try context.fetchCount(FetchDescriptor<AgentRunRecord>()), 0, file: file, line: line)
        XCTAssertEqual(try context.fetchCount(FetchDescriptor<ContextCompactionRecord>()), 0, file: file, line: line)
        XCTAssertEqual(try context.fetchCount(FetchDescriptor<QueuedTurn>()), 0, file: file, line: line)
        XCTAssertEqual(try context.fetchCount(FetchDescriptor<FileCheckpointRecord>()), 0, file: file, line: line)
    }

    private func assertErased(_ url: URL, canaries: [String: String], file: StaticString = #filePath, line: UInt = #line) throws {
        XCTAssertEqual(try integer(url, "PRAGMA freelist_count"), 0, file: file, line: line)
        let wal = URL(fileURLWithPath: url.path + "-wal")
        let walSize = FileManager.default.fileExists(atPath: wal.path)
            ? try FileManager.default.attributesOfItem(atPath: wal.path)[.size] as? NSNumber : nil
        XCTAssertEqual(walSize?.intValue ?? 0, 0, file: file, line: line)
        XCTAssertEqual(try integer(url, "SELECT count(*) FROM ACHANGE"), 0, file: file, line: line)
        XCTAssertFalse(ChatStoreErasure.hasPendingErasure(at: url), file: file, line: line)
        XCTAssertTrue(try scan(url.deletingLastPathComponent(), canaries: canaries).isEmpty,
                      "The byte scanner still found deleted canaries", file: file, line: line)
    }

    // Each cleanliness assertion is preceded by positive controls in this same
    // fixture, including a real freed SQLite page and all three base64 offsets.
    private func assertScannerControls(in root: URL) throws {
        let controls = root.appendingPathComponent("ScannerControls", isDirectory: true)
        try FileManager.default.createDirectory(at: controls, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: controls) }
        let values = Dictionary(uniqueKeysWithValues:
            ["freed", "plist", "utf16le", "utf16be", "reversed", "folded", "base64-0", "base64-1", "base64-2"]
                .map { ($0, canary()) })
        let database = controls.appendingPathComponent("Deleted.store")
        try withDatabase(database, create: true) { connection in
            try sql(connection, "PRAGMA secure_delete=OFF")
            try sql(connection, "PRAGMA journal_mode=DELETE")
            try sql(connection, "CREATE TABLE control (value TEXT)")
            let payload = String(repeating: try XCTUnwrap(values["freed"]), count: 200)
            var statement: OpaquePointer?
            defer { sqlite3_finalize(statement) }
            guard sqlite3_prepare_v2(connection, "INSERT INTO control VALUES (?1)", -1, &statement, nil) == SQLITE_OK,
                  sqlite3_bind_text(statement, 1, payload, -1, unsafeBitCast(-1, to: sqlite3_destructor_type.self)) == SQLITE_OK,
                  sqlite3_step(statement) == SQLITE_DONE else { throw CanaryFixtureError.sqlite }
            try sql(connection, "DELETE FROM control")
        }
        XCTAssertGreaterThan(try integer(database, "PRAGMA freelist_count"), 0)
        try PropertyListSerialization.data(fromPropertyList: ["value": try XCTUnwrap(values["plist"])],
                                           format: .binary, options: 0).write(to: controls.appendingPathComponent("Control.plist"))
        for (name, encoding) in [("utf16le", String.Encoding.utf16LittleEndian), ("utf16be", .utf16BigEndian)] {
            try XCTUnwrap(values[name]?.data(using: encoding)).write(to: controls.appendingPathComponent(name))
        }
        try Data(try XCTUnwrap(values["reversed"]).utf8.reversed()).write(to: controls.appendingPathComponent("Reversed"))
        try Data(try XCTUnwrap(values["folded"]).lowercased().utf8).write(to: controls.appendingPathComponent("Folded"))
        for offset in 0..<3 {
            let bytes = Data(repeating: 0x7e, count: offset) + Data(try XCTUnwrap(values["base64-\(offset)"]).utf8) + Data([0x7e])
            try JSONSerialization.data(withJSONObject: ["value": bytes.base64EncodedString()])
                .write(to: controls.appendingPathComponent("Base64-\(offset).json"))
        }
        XCTAssertEqual(try scan(controls, canaries: values, includeTemporary: false), Set(values.keys),
                       "A clean scan is invalid unless every positive control is detected")
    }

    private func scan(_ root: URL, canaries: [String: String], includeTemporary: Bool = true) throws -> Set<String> {
        var roots = [root]
        if includeTemporary {
            roots += try FileManager.default.contentsOfDirectory(at: FileManager.default.temporaryDirectory,
                includingPropertiesForKeys: nil).filter { $0.lastPathComponent.hasPrefix("LLMmini-") }
        }
        let patterns = canaries.mapValues(Self.patterns)
        let overlap = patterns.values.flatMap { $0 }.map(\.count).max() ?? 1
        var found = Set<String>()
        for root in roots {
            let rootValues = try root.resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey])
            if rootValues.isSymbolicLink == true { continue }
            let files: [URL]
            if rootValues.isRegularFile == true { files = [root] }
            else {
                var enumerationError: Error?
                guard let enumerator = FileManager.default.enumerator(at: root,
                    includingPropertiesForKeys: [.isRegularFileKey, .isSymbolicLinkKey], errorHandler: { _, error in
                        enumerationError = error; return false
                    }) else { throw CanaryFixtureError.scan }
                files = enumerator.compactMap { $0 as? URL }
                if let enumerationError { throw enumerationError }
            }
            for file in files {
                let values = try file.resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey])
                guard values.isRegularFile == true, values.isSymbolicLink != true else { continue }
                let handle = try FileHandle(forReadingFrom: file)
                defer { try? handle.close() }
                var tail = Data()
                while let next = try handle.read(upToCount: 1_048_576), !next.isEmpty {
                    let bytes = tail + next
                    let folded = Data(bytes.map { (65...90).contains($0) ? $0 + 32 : $0 })
                    for (label, variants) in patterns where !found.contains(label) {
                        if variants.contains(where: { folded.range(of: $0) != nil }) { found.insert(label) }
                    }
                    tail = Data(bytes.suffix(overlap - 1))
                }
            }
        }
        return found
    }

    private static func patterns(_ text: String) -> [Data] {
        let utf8 = Data(text.utf8)
        var values = [utf8, Data(utf8.reversed()), Data(text.utf16.flatMap { [UInt8($0 & 255), UInt8($0 >> 8)] }),
                      Data(text.utf16.flatMap { [UInt8($0 >> 8), UInt8($0 & 255)] })]
        for offset in 0..<3 {
            let encoded = Array((Data(repeating: 0, count: offset) + utf8).base64EncodedString().utf8)
            // Discard the two boundary sextets that can include surrounding bytes.
            let start = (offset * 8 + 5) / 6
            let end = ((offset + utf8.count) * 8) / 6
            values.append(Data(encoded[start..<end]))
        }
        if let id = UUID(uuidString: text) {
            var bytes = id.uuid
            let raw = withUnsafeBytes(of: &bytes) { Data($0) }
            values += [raw, Data(raw.reversed())]
        }
        return values.map { Data($0.map { (65...90).contains($0) ? $0 + 32 : $0 }) }
    }

    private func canary() -> String { "ERASURE_\(UUID().uuidString.replacingOccurrences(of: "-", with: ""))" }
    private func combined(_ sets: [[String: String]]) -> [String: String] {
        Dictionary(uniqueKeysWithValues: sets.enumerated().flatMap { index, values in values.map { ("\(index).\($0.key)", $0.value) } })
    }
    private func integer(_ url: URL, _ statement: String) throws -> Int32 {
        try withDatabase(url) { connection in
            var query: OpaquePointer?
            defer { sqlite3_finalize(query) }
            guard sqlite3_prepare_v2(connection, statement, -1, &query, nil) == SQLITE_OK,
                  sqlite3_step(query) == SQLITE_ROW else { throw CanaryFixtureError.sqlite }
            return sqlite3_column_int(query, 0)
        }
    }
    private func withDatabase<T>(_ url: URL, create: Bool = false, _ body: (OpaquePointer) throws -> T) throws -> T {
        var connection: OpaquePointer?
        defer { sqlite3_close_v2(connection) }
        let flags = SQLITE_OPEN_READWRITE | SQLITE_OPEN_NOFOLLOW | (create ? SQLITE_OPEN_CREATE : 0)
        guard sqlite3_open_v2(url.path, &connection, flags, nil) == SQLITE_OK,
              let connection else { throw CanaryFixtureError.sqlite }
        sqlite3_busy_timeout(connection, 1_000)
        return try body(connection)
    }
    private func sql(_ connection: OpaquePointer, _ statement: String) throws {
        guard sqlite3_exec(connection, statement, nil, nil, nil) == SQLITE_OK else { throw CanaryFixtureError.sqlite }
    }

    private struct SeededChat {
        let thread: ChatThread
        let canaries: [String: String]
        let scheduledRun: ScheduledTaskRun?
    }

    /// Closing saves the store and joins knowledge work; SwiftData has no
    /// explicit close API for its container's SQLite connections. Retain these
    /// files until TestFixtureDirectory sees an old run with a proven-dead PID.
    @MainActor private final class Fixture {
        let root: URL
        let storeURL: URL
        let commandLogDirectory: URL
        let promptCacheDirectory: URL
        let store: ChatStore
        let controllers: [ChatController]
        let scheduler: ScheduledTaskCoordinator
        let localKnowledge: KnowledgeIndexDatabase
        let temporaryKnowledge: KnowledgeIndexDatabase
        let knowledge: KnowledgeOwnerCoordinator

        init(erasure: ChatStoreErasure.Dependencies = .live) throws {
            root = TestFixtureDirectory.root.appendingPathComponent("ChatErasure-\(UUID())", isDirectory: true)
            try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true,
                                                    attributes: [.posixPermissions: 0o700])
            storeURL = root.appendingPathComponent("Chats.store")
            commandLogDirectory = root.appendingPathComponent("CommandLogs", isDirectory: true)
            promptCacheDirectory = root.appendingPathComponent("PromptCache", isDirectory: true)
            let url = storeURL
            let logs = commandLogDirectory
            let promptCaches = AgentPromptCacheStore(rootURL: promptCacheDirectory)
            store = try AppChatStoreOpening.open(primary: {
                try ChatStore(localStoreURL: url, erasure: erasure, commandLogDirectory: logs,
                              promptCacheStore: promptCaches)
            },
                                                fallback: { _ in throw CanaryFixtureError.unexpectedFallback })
            controllers = [ChatController(persistence: store.persistence), ChatController(persistence: store.persistence)]
            scheduler = ScheduledTaskCoordinator(store: store, environment: .init(lane: { _ in nil }, model: { _ in nil }),
                defaults: MemoryOnlyTestDefaults(), managesPower: false)
            localKnowledge = try KnowledgeIndexDatabase(storage: .local, ownedDirectory: store.makeKnowledgeOwnedDirectory())
            temporaryKnowledge = try KnowledgeIndexDatabase(storage: .temporary)
            knowledge = try KnowledgeOwnerCoordinator(store: store, local: localKnowledge, temporary: temporaryKnowledge,
                                                      encoder: CanaryNoEncoder(), invalidateSessions: {})
            let owner = knowledge
            try store.bindKnowledgeDeletion { [weak owner] identities in
                guard let owner else { throw KnowledgeError.unavailable }
                for identity in identities { try owner.eraseForDeletedChat(identity) }
            }
            try store.bindKnowledgeEraseAll { [weak owner] in
                guard let owner else { throw KnowledgeError.unavailable }
                try owner.eraseAll()
            }
        }

        func seed(mode: ChatStorageMode) throws -> SeededChat {
            var labels = ["user", "assistant", "title", "attachment", "document", "request", "summary", "result",
                          "runtime", "compaction", "queued", "checkpoint", "question", "answer", "instruction", "fact", "sessionFact", "knowledge", "selector", "councilReasoning", "councilAnswer",
                          "comparisonQuestion", "comparisonSystem", "comparisonReasoning", "comparisonAnswer", "chatOutputLimit"]
            if mode == .local { labels += ["scheduledAppGrant", "scheduledMode", "scheduledMissedPolicy", "scheduledRunMode", "scheduledClock"] }
            var canaries = Dictionary(uniqueKeysWithValues: labels.map {
                ($0, "ERASURE_\(UUID().uuidString.replacingOccurrences(of: "-", with: ""))")
            })
            func value(_ label: String) -> String { canaries[label]! }
            let thread = try store.createThread(mode: mode)
            canaries["threadID"] = thread.id.uuidString
            let session = try store.persistence.session(for: thread.modelContext, operation: "seed erasure canaries")
            thread.title = value("title")
            let user = StoredMessage(role: "user", content: value("user"))
            user.attachmentPromptBlock = value("attachment")
            user.docPaths = [root.appendingPathComponent(value("document") + ".txt").path]
            let answer = StoredMessage(role: "assistant", content: value("assistant"))
            answer.chatOutputLimitStorage = value("chatOutputLimit")
            let tool = StoredMessage(role: "tool", content: value("result"))
            tool.toolName = "read_file"; tool.toolSummary = value("summary"); tool.toolRequestText = value("request")
            tool.toolChoiceQuestion = value("question"); tool.toolChoiceAnswer = value("answer"); tool.toolChoiceUsedFallback = false
            tool.toolUserInstruction = value("instruction")
            tool.toolSelectorSummary = value("selector")
            for message in [user, answer, tool] {
                try session.insert(message); message.thread = thread; thread.messages.append(message)
            }
            let run = AgentRunRecord(kind: "agent", goal: value("runtime"), status: .completed, thread: thread)
            var state = AgentRuntime.AgentState(task: value("runtime"))
            var flow = CouncilFlowState(question: value("user"), settings: TextAnswerSettings(ChatRunSettings(thread: thread)),
                configuration: CouncilConfiguration(), model: "Synthetic erasure fixture")
            flow.stages[0].raw = "<think>" + value("councilReasoning") + "</think>" + value("councilAnswer")
            flow.stages[0].outputs = [flow.stages[0].raw]
            state.councilFlowStorage = flow
            run.runtimeState = state
            let comparisonModel = DiscoveredModel(name: "Erasure comparison fixture", inspection: .init(
                canonicalURL: root.appendingPathComponent("model"), format: .mlxSafetensors, architecture: "fixture", kind: .llm,
                capabilities: .init(), weightLayout: .single("model.safetensors"), sizeBytes: 4, incompatibilities: [],
                preOpensThinking: false, directEntryCount: 2, isModelPackage: true))
            let pair = ComparisonConfiguration(left: try .init(model: comparisonModel, use: .single), right: try .init(model: comparisonModel, use: .single))
            var comparison = ComparisonFlowState(pair: pair, question: value("comparisonQuestion"), models: [comparisonModel, comparisonModel],
                settings: [TextAnswerSettings(ChatRunSettings(thread: thread)), TextAnswerSettings(ChatRunSettings(thread: thread))])
            comparison.system = value("comparisonSystem")
            comparison.sides[0].raw = "<think>" + value("comparisonReasoning") + "</think>" + value("comparisonAnswer")
            run.comparisonState = comparison
            thread.comparisonConfigurationData = try JSONEncoder().encode(pair)
            try session.insert(run); thread.runRecords.append(run)
            canaries["runID"] = run.id.uuidString
            if mode == .local {
                let cache = promptCacheDirectory.appendingPathComponent(thread.id.uuidString.lowercased(), isDirectory: true)
                try FileManager.default.createDirectory(at: cache, withIntermediateDirectories: true)
                let text = "ERASURE_\(UUID().uuidString.replacingOccurrences(of: "-", with: ""))"
                canaries["promptCache"] = text
                try Data(text.utf8).write(to: cache.appendingPathComponent("cache.safetensors"))
                for (label, id) in [("commandLog", run.id), ("stateCommandLog", try XCTUnwrap(run.runtimeState).id)] {
                    let text = "ERASURE_\(UUID().uuidString.replacingOccurrences(of: "-", with: ""))"
                    canaries[label] = text
                    _ = try XCTUnwrap(CommandOutputLog.save(text, runID: id, in: commandLogDirectory))
                }
            }
            let compaction = ContextCompactionRecord(sourceThroughTimestamp: .now, summary: value("compaction"),
                inputTokenEstimate: 512, outputTokenCount: 64, thread: thread)
            try session.insert(compaction); thread.compactionRecords.append(compaction)
            let checkpoint = FileCheckpointRecord(runIdentifier: run.id, relativePath: "Fixture.swift", changeKind: .modified,
                previousContents: Data(value("checkpoint").utf8), thread: thread)
            try session.insert(checkpoint); thread.fileCheckpoints.append(checkpoint)
            try session.save(operation: "seed erasure canaries")
            let queued = try store.enqueue(prompt: value("queued"), images: [], videos: [], documents: [], in: thread)
            canaries["queuedID"] = queued.id.uuidString
            try store.setMemoryFactStorage(.session, for: thread)
            let sessionAccess = try store.memoryFactAccess(for: thread, scope: .personal)
            _ = try store.structuredMemoryFacts.remember(value("sessionFact"), access: sessionAccess,
                                                         origin: .agentTool(threadID: thread.id, callID: UUID()))
            let scheduled: ScheduledTaskRun?
            if mode == .local {
                let task = ScheduledTask(title: value("title"), instructions: value("queued"), firstRunAt: .now,
                                         recurrence: .once, destination: .thisChat, origin: .user)
                task.computerGrantData = Data(value("scheduledAppGrant").utf8)
                task.modeStorage = value("scheduledMode"); task.missedRunPolicyStorage = value("scheduledMissedPolicy")
                try session.insert(task); task.thread = thread; thread.scheduledTasks.append(task)
                let row = ScheduledTaskRun(scheduledFor: .now, status: .completed, targetThreadID: thread.id, queuedTurnID: queued.id)
                row.agentRunID = run.id
                row.modeStorage = value("scheduledRunMode"); row.executionTimeZone = value("scheduledClock")
                row.executionDate = .now; row.computerGrantRevision = UUID()
                try session.insert(row); row.task = task; task.runs.append(row)
                try session.save(operation: "seed scheduled erasure references")
                scheduled = row
                try store.setMemoryFactStorage(.local, for: thread)
            } else { scheduled = nil }
            let access = try store.memoryFactAccess(for: thread, scope: .personal)
            _ = try store.structuredMemoryFacts.remember(value("fact"), access: access,
                                                         origin: .agentTool(threadID: thread.id, callID: UUID()))
            let source = root.appendingPathComponent("Sources", isDirectory: true)
            try FileManager.default.createDirectory(at: source, withIntermediateDirectories: true)
            try Data("Source fixture text".utf8).write(to: source.appendingPathComponent("Source.txt"))
            let binding = try knowledge.selectFolder(source, for: thread.runtimeDescriptor.identity)
            let (document, _) = try KnowledgeSourceReader(binding: binding).read("Source.txt")
            let span = KnowledgeSpan(locator: .textLine(1), lowerScalar: 0,
                upperScalar: value("knowledge").unicodeScalars.count, text: value("knowledge"))
            let generationID = UUID()
            let chunk = KnowledgeChunk(id: KnowledgeHash.text(generationID.uuidString + document.id + KnowledgeHash.data(try KnowledgeHash.encode(span))),
                documentID: document.id, span: span, vector: [1] + Array(repeating: 0, count: 383))
            let generation = KnowledgeGeneration(id: generationID, bindingRevision: binding.revision,
                profile: String(repeating: "a", count: 64), packageSHA256: String(repeating: "b", count: 64), createdAt: .now,
                documents: [document], chunks: [chunk], skipped: [], extractorVersion: KnowledgeDocumentExtractor.version,
                chunkerVersion: KnowledgeChunker.version)
            try (mode == .local ? localKnowledge : temporaryKnowledge).save(
                .init(threadID: thread.id, binding: binding, generation: generation))
            try session.update(thread) { $0.agentMode = true }
            try session.save(operation: "seed completed Agent chat")
            return SeededChat(thread: thread, canaries: canaries, scheduledRun: scheduled)
        }

        func close() async throws { try await knowledge.shutdown(); try store.shutdown() }
    }
}

private actor CanaryNoEncoder: KnowledgeEncoding {
    func execute(_ request: KnowledgeEncoderService.Request, package: KnowledgeEmbeddingPackage) async throws -> KnowledgeEncoderService.Output {
        throw KnowledgeError.unavailable
    }
    func cancelAndJoin() async {}
}

private enum CanaryFixtureError: Error { case sqlite, scan, unexpectedFallback }

private final class CanaryCallCounter: @unchecked Sendable {
    private let lock = NSLock()
    private var value = 0
    var count: Int { lock.withLock { value } }
    func increment() { lock.withLock { value += 1 } }
}
