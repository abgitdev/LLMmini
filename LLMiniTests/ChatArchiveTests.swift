import Foundation
import SQLite3
import SwiftData
import XCTest
@testable import LLMini

/// Build 203: removing a chat archives it; deleting it from the Archive
/// removes its rows and every byte of them from the store files.
@MainActor
final class ChatArchiveTests: XCTestCase {
    func testArchiveKeepsTheChatUntilRestoreAcrossRelaunch() throws {
        let url = try makeStoreURL()
        defer { removeStore(url) }
        let secret = "ARCHIVED_CHAT_\(UUID().uuidString)"
        let archivedAt = Date(timeIntervalSince1970: 1_800_000_000)
        let archivedID: UUID
        do {
            let store = try ChatStore(localStoreURL: url)
            let kept = try store.createThread(mode: .local)
            let archived = try store.createThread(mode: .local)
            try add(secret, to: archived, in: store)
            _ = try store.enqueue(prompt: "Queued before archive", images: [], videos: [], documents: [], in: archived)
            archivedID = archived.id
            try store.archive([archived], at: archivedAt)
            XCTAssertEqual(store.threads.map(\.id), [kept.id])
            XCTAssertEqual(store.archivedThreads.map(\.id), [archived.id])
        }
        let relaunched = try ChatStore(localStoreURL: url)
        XCTAssertEqual(relaunched.threads.count, 1)
        let archived = try XCTUnwrap(relaunched.archivedThreads.first)
        XCTAssertEqual(archived.id, archivedID)
        XCTAssertEqual(archived.archivedAtStorage, archivedAt)

        try relaunched.restore([archived])
        XCTAssertTrue(relaunched.archivedThreads.isEmpty)
        let restored = try XCTUnwrap(relaunched.threads.first { $0.id == archivedID })
        XCTAssertFalse(restored.isArchived)
        XCTAssertEqual(restored.sortedMessages.map(\.content), [secret])
        XCTAssertEqual(restored.sortedQueuedTurns.map(\.prompt), ["Queued before archive"])
    }

    func testFailedArchiveOrRestoreChangesNothing() throws {
        let store = try ChatStore(unavailableReason: "Explicit RAM-only archive fixture")
        let thread = try store.createThread(mode: .local)
        store.persistence.simulateSaveFailure(operation: "archive chats")
        XCTAssertThrowsError(try store.archive([thread]))
        XCTAssertFalse(thread.isArchived)
        XCTAssertEqual(store.threads.map(\.id), [thread.id])
        XCTAssertTrue(store.archivedThreads.isEmpty)

        let foreign = try ChatStore(unavailableReason: "Second explicit RAM-only archive fixture")
        let foreignThread = try foreign.createThread(mode: .local)
        XCTAssertThrowsError(try store.archive([thread, foreignThread]))
        XCTAssertFalse(thread.isArchived)
        XCTAssertFalse(foreignThread.isArchived)

        try store.archive([thread])
        store.persistence.simulateSaveFailure(operation: "restore chats")
        XCTAssertThrowsError(try store.restore([thread]))
        XCTAssertTrue(thread.isArchived)
        XCTAssertEqual(store.archivedThreads.map(\.id), [thread.id])
    }

    func testTemporaryChatsArchiveInMemoryAndNeedNoErasure() throws {
        let store = try ChatStore(unavailableReason: "Explicit RAM-only archive fixture")
        let temporary = try store.createThread(mode: .temporary)
        try store.archive([temporary])
        XCTAssertTrue(store.threads.isEmpty)
        XCTAssertEqual(store.archivedThreads.map(\.id), [temporary.id])
        XCTAssertEqual(try store.delete([temporary]), .notNeeded)
        XCTAssertTrue(store.archivedThreads.isEmpty)
    }

    func testPlainDeleteLeavesTextOnDiskUntilTheStoreOpensAndErasesIt() throws {
        let url = try makeStoreURL()
        defer { removeStore(url) }
        let secret = "DELETED_BY_AN_EARLIER_BUILD_\(UUID().uuidString)"
        do {
            let container = try LocalChatStore.makeContainer(at: url)
            let context = ModelContext(container)
            let thread = ChatThread()
            context.insert(thread)
            for index in 0..<40 {
                let message = StoredMessage(role: "user", content: "\(secret) #\(index) " + String(repeating: "x", count: 400))
                context.insert(message)
                message.thread = thread
                thread.messages.append(message)
            }
            try context.save()
            XCTAssertEqual(try walCheckpoint(url), 0)
            context.delete(thread)
            try context.save()
            XCTAssertEqual(try walCheckpoint(url), 0)
            XCTAssertTrue(try storeFiles(url, contain: secret),
                          "A SwiftData delete leaves the text in freed pages; this is what the erasure removes")
        }
        let store = try ChatStore(localStoreURL: url)
        XCTAssertTrue(store.threads.isEmpty)
        XCTAssertFalse(try storeFiles(url, contain: secret))
    }

    func testPermanentDeletionErasesTheChatFromStoreWALAndHistory() throws {
        let url = try makeStoreURL()
        defer { removeStore(url) }
        let secret = "ERASE_THIS_CHAT_\(UUID().uuidString)"
        let keep = "KEEP_THIS_CHAT_\(UUID().uuidString)"
        let store = try ChatStore(localStoreURL: url)
        let kept = try store.createThread(mode: .local)
        try add(keep, to: kept, in: store)
        let doomed = try store.createThread(mode: .local)
        for index in 0..<40 {
            try add("\(secret) #\(index) " + String(repeating: "x", count: 400), to: doomed, in: store)
        }
        XCTAssertEqual(try walCheckpoint(url), 0)
        XCTAssertTrue(try storeFiles(url, contain: secret))

        try store.archive([doomed])
        XCTAssertTrue(try storeFiles(url, contain: secret), "The Archive keeps the chat on disk")
        XCTAssertEqual(try store.delete([doomed]), .erased)

        XCTAssertFalse(try storeFiles(url, contain: secret))
        XCTAssertTrue(try storeFiles(url, contain: keep))
        XCTAssertEqual(try historyChangeCount(url), 0)
        XCTAssertEqual(store.threads.map(\.id), [kept.id])
        XCTAssertTrue(store.archivedThreads.isEmpty)

        try add("Written after erasure", to: kept, in: store)
        let relaunched = try ChatStore(localStoreURL: url)
        XCTAssertEqual(Set(relaunched.threads.flatMap { $0.messages.map(\.content) }), [keep, "Written after erasure"])
    }

    func testErasureNeverCreatesAMissingStore() throws {
        let directory = try makeStoreURL().deletingLastPathComponent()
        defer { try? FileManager.default.removeItem(at: directory) }
        let missing = directory.appendingPathComponent("Missing.store")
        XCTAssertEqual(ChatStoreErasure.eraseFreedContent(at: missing), .notNeeded)
        XCTAssertFalse(FileManager.default.fileExists(atPath: missing.path))
    }

    // MARK: - Fixtures

    private func makeStoreURL() throws -> URL {
        let directory = TestFixtureDirectory.root.appendingPathComponent(
            "ChatArchive-\(UUID().uuidString)", isDirectory: true
        )
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        return directory.appendingPathComponent("Chats.store")
    }

    private func removeStore(_ url: URL) {
        try? FileManager.default.removeItem(at: url.deletingLastPathComponent())
    }

    private func add(_ text: String, to thread: ChatThread, in store: ChatStore) throws {
        let session = try store.persistence.session(for: thread.modelContext, operation: "add archive test message")
        let message = StoredMessage(role: "user", content: text)
        try session.insert(message)
        message.thread = thread
        thread.messages.append(message)
        try session.save(operation: "add archive test message")
    }

    private func storeFiles(_ url: URL, contain text: String) throws -> Bool {
        let needle = Data(text.utf8)
        return try ["", "-wal", "-shm"].contains { suffix in
            let file = URL(fileURLWithPath: url.path + suffix)
            guard FileManager.default.fileExists(atPath: file.path) else { return false }
            return try Data(contentsOf: file).range(of: needle) != nil
        }
    }

    /// Moves committed pages into the main file, as SQLite's automatic
    /// checkpoint eventually does, so the checks see freed main-file pages.
    private func walCheckpoint(_ url: URL) throws -> Int32 {
        try withConnection(url) { try singleValue($0, "PRAGMA wal_checkpoint(TRUNCATE)") }
    }

    private func historyChangeCount(_ url: URL) throws -> Int32 {
        try withConnection(url) { try singleValue($0, "SELECT count(*) FROM ACHANGE") }
    }

    private func withConnection<T>(_ url: URL, _ body: (OpaquePointer) throws -> T) throws -> T {
        var connection: OpaquePointer?
        defer { sqlite3_close_v2(connection) }
        guard sqlite3_open_v2(url.path, &connection, SQLITE_OPEN_READWRITE, nil) == SQLITE_OK,
              let database = connection else { throw SQLiteFixtureError.open }
        sqlite3_busy_timeout(database, 1_000)
        return try body(database)
    }

    private func singleValue(_ database: OpaquePointer, _ sql: String) throws -> Int32 {
        var statement: OpaquePointer?
        defer { sqlite3_finalize(statement) }
        guard sqlite3_prepare_v2(database, sql, -1, &statement, nil) == SQLITE_OK,
              sqlite3_step(statement) == SQLITE_ROW else { throw SQLiteFixtureError.statement(sql) }
        return sqlite3_column_int(statement, 0)
    }
}

private enum SQLiteFixtureError: Error {
    case open
    case statement(String)
}

extension ChatArchiveTests {
    func testMemorySearchFindsChatArchiveAndErasureActions() {
        for word in ["chat", "archive", "delete", "erase"] {
            XCTAssertTrue(SettingsView.Section.memory.searchTerms.contains(word), word)
            XCTAssertFalse(SettingsView.Section.privacy.searchTerms.contains(word), word)
        }
    }
}
