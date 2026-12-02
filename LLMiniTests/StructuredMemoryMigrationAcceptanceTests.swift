// OPT-IN DRAFT. Operates only on a root-prepared disposable copy of the real
// source238 artifact. It never copies, opens or mutates the retained baseline.
import Foundation
import CryptoKit
import SQLite3
import SwiftData
import XCTest
@testable import LLMini

#if DEBUG
@MainActor
final class StructuredMemoryMigrationAcceptanceTests: XCTestCase {
    private let expectedGraphSHA = "be4f8bd8b6628495bf3215f4a80f12f4c1905fd651c16f7f5ffe313a57e5d4ba"
    private let baselineDBSHA = "d20e8518a7c3fe32cf168853a3ad934edba10622443b7351311804e7fbfb5eab"
    private let emptySHA = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"

    func testActualSource238StoreMigratesWithoutChangingOldGraphOrImportingMemory() throws {
        let env = ProcessInfo.processInfo.environment
        guard env["LLMINI_RUN_STRUCTURED_MEMORY_MIGRATION"] == "1" else {
            throw XCTSkip("Opt-in real old-schema migration needs a root-prepared disposable copy")
        }
        let repo = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        let campaign = repo.appendingPathComponent(".local/verification/2026-09-08/continuation192")
        let raw = try XCTUnwrap(env["LLMINI_MEMORY_MIGRATION_DIRECTORY"])
        let directory = URL(fileURLWithPath: raw, isDirectory: true).standardizedFileURL
        try require(directory.deletingLastPathComponent().path == campaign.standardizedFileURL.path,
                    "Migration copy must be an immediate child of this owned campaign")
        try require(directory.lastPathComponent.range(of: "^item10-schema-migration[0-9]{1,3}$", options: .regularExpression) != nil,
                    "Only a declared item10-schema-migration<N> copy is accepted")
        try require(directory.resolvingSymlinksInPath().path == directory.path, "No symlink migration directory")
        let database = directory.appendingPathComponent("Chats.store")
        let wal = directory.appendingPathComponent("Chats.store-wal")
        let shm = directory.appendingPathComponent("Chats.store-shm")
        try require(!FileManager.default.fileExists(atPath: directory.appendingPathComponent("Chats.store-journal").path),
                    "Unexpected rollback journal in frozen WAL fixture")
        for file in [database, wal, shm] {
            try require(file.resolvingSymlinksInPath().path == file.path, "No symlink database component")
            let values = try file.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey])
            try require(values.isRegularFile == true && (values.fileSize ?? Int.max) <= 4 * 1_024 * 1_024,
                        "Missing or oversized owned fixture component")
        }
        try require(sha(try Data(contentsOf: database)) == baselineDBSHA, "Disposable DB must start as the exact old artifact")
        try require(sha(try Data(contentsOf: wal)) == emptySHA, "Expected the frozen empty old WAL")
        try require(sha(try Data(contentsOf: shm)) == "a9248d6bc3910a2c632308151c5794ade92ef29358badf9ee0c7966583f4164a",
                    "Expected the exact owned old SHM copy")
        let graphURL = campaign.appendingPathComponent("item10-schema-baseline1/expected-old-graph.json")
        let expectedData = try Data(contentsOf: graphURL)
        try require(sha(expectedData) == expectedGraphSHA, "Expected old graph binding changed")
        let expected = try XCTUnwrap(JSONSerialization.jsonObject(with: expectedData) as? [String: [String: Any]])
        try require(Set(expected.keys) == ["ZCHATTHREAD", "ZSTOREDMESSAGE", "ZAGENTRUNRECORD"], "Wrong expected graph")
        try require(!FileManager.default.fileExists(atPath: directory.appendingPathComponent("migration-before.json").path),
                    "A fresh copy/attempt is required; do not retry on a migrated fixture")
        try inspect(database, expected: expected, output: directory, stage: "before", requiresOldSchema: true)

        let inserted: (UUID, MemoryFactSnapshot) = try autoreleasepool {
            let store = try ChatStore(localStoreURL: database)
            try require(store.threads.count == 1, "Old conversation count changed")
            let chat = try XCTUnwrap(store.threads.first)
            try require(chat.messages.count == 2 && chat.runRecords.count == 1, "Old relationships changed")
            try require(chat.modelChoiceData == nil && chat.queuedTurns.isEmpty,
                        "Old chat must retain its legacy model route without an invented queue")
            try require(chat.memoryFactStorageRaw == nil && chat.memoryFactSelectionRevision == nil,
                        "Migration must retain nil/session defaults")
            let session = try store.memoryFactAccess(for: chat, scope: .personal)
            try require(session.storage == .session, "No implicit Local opt-in")
            try require(try store.structuredMemoryFacts.list(session).isEmpty, "No session facts may be imported")
            _ = try store.structuredMemoryFacts.remember("Disposable session sentinel", access: session, origin: .manual)
            try store.setMemoryFactStorage(.local, for: chat)
            let local = try store.memoryFactAccess(for: chat, scope: .personal)
            try require(try store.structuredMemoryFacts.list(local).isEmpty, "No Local facts may be imported/copied")
            let fact = try store.structuredMemoryFacts.remember("Explicit migration fact", access: local, origin: .manual).fact
            let id = chat.id
            try store.shutdown()
            return (id, fact)
        }
        // Only DTO/UUID crosses release; the old SwiftData owner is no longer retained.
        try inspect(database, expected: expected, output: directory, stage: "after-create", requiresOldSchema: false)

        try autoreleasepool {
            let store = try ChatStore(localStoreURL: database)
            let chat = try XCTUnwrap(store.threads.first { $0.id == inserted.0 })
            let local = try store.memoryFactAccess(for: chat, scope: .personal)
            try require(local.storage == .local, "Explicit Local choice did not survive reopen")
            try require(try store.structuredMemoryFacts.list(local) == [inserted.1], "Local fact did not survive reopen")
            let edited = try store.structuredMemoryFacts.update(id: inserted.1.id,
                expectedRevision: inserted.1.revision, text: "Edited migration fact", access: local).fact
            try require(edited.id == inserted.1.id && edited.revision != inserted.1.revision, "Edit revision is invalid")
            try store.structuredMemoryFacts.delete(id: edited.id, expectedRevision: edited.revision, access: local)
            try store.setMemoryFactStorage(.session, for: chat)
            let session = try store.memoryFactAccess(for: chat, scope: .personal)
            try require(try store.structuredMemoryFacts.list(session).isEmpty, "Session fact survived owner shutdown/reopen")
            try store.shutdown()
        }
        try inspect(database, expected: expected, output: directory, stage: "after-edit-delete", requiresOldSchema: false)

        try autoreleasepool {
            let store = try ChatStore(localStoreURL: database)
            let chat = try XCTUnwrap(store.threads.first { $0.id == inserted.0 })
            let session = try store.memoryFactAccess(for: chat, scope: .personal)
            try require(session.storage == .session && (try store.structuredMemoryFacts.list(session)).isEmpty,
                        "Explicit Session selection did not survive reopen")
            try store.setMemoryFactStorage(.local, for: chat)
            let local = try store.memoryFactAccess(for: chat, scope: .personal)
            try require(try store.structuredMemoryFacts.list(local).isEmpty, "Deleted Local fact returned after reopen")
            try store.setMemoryFactStorage(.session, for: chat)
            try store.shutdown()
        }
        try inspect(database, expected: expected, output: directory, stage: "after-second-reopen", requiresOldSchema: false)
        let modelChoiceMigration = try verifyExplicitModelChoiceReopen(database, chatID: inserted.0)
        let result: [String: Any] = ["status": "passed", "expectedOldGraphSHA256": expectedGraphSHA,
            "originalConversationID": inserted.0.uuidString, "explicitFactID": inserted.1.id.uuidString,
            "oldGraphCheckpoints": 4, "ownerReopens": 2, "nativeProcessRestart": false,
            "newSchemaFixtureSubstituted": false, "baselineStoreOpened": false,
            "modelChoiceMigration": modelChoiceMigration]
        try JSONSerialization.data(withJSONObject: result, options: [.sortedKeys, .prettyPrinted])
            .write(to: directory.appendingPathComponent("migration-result.json"), options: .withoutOverwriting)
    }

    /// Runs after the four unchanged old-graph checkpoints. These are explicit
    /// new choice/queue writes, never an automatic migration of model authority.
    private func verifyExplicitModelChoiceReopen(_ database: URL, chatID: UUID) throws -> [String: Any] {
        let saved: (ChatModelChoice, UUID) = try autoreleasepool {
            let store = try ChatStore(localStoreURL: database)
            let chat = try XCTUnwrap(store.threads.first { $0.id == chatID })
            try require(chat.modelChoiceData == nil, "No model choice may appear during memory migration")
            let model = DiscoveredModel(inspection: .init(
                canonicalURL: URL(fileURLWithPath: "/fixture/migration-model"), format: .gguf,
                architecture: nil, kind: .llm, capabilities: .init(), weightLayout: nil,
                sizeBytes: 1, incompatibilities: [], preOpensThinking: false,
                directEntryCount: 1, isModelPackage: true))
            let choice = try ChatModelChoice(model: model, use: .single)
            var committed = false
            try store.saveModelChoice(choice, for: chat) { committed = true }
            try require(committed, "Saved model choice was not published")
            let queue = QueuedTurn(prompt: "Owned migration fixture; never execute")
            try require(queue.modelChoiceRevision == nil && queue.modelIdentifier == nil,
                        "New queue fields must have nil defaults")
            let session = try store.persistence.session(for: chat.modelContext, operation: "create migrated queue")
            try session.insert(queue)
            try session.mutate([chat, queue]) {
                queue.thread = chat
                queue.modelChoiceRevision = choice.revision
                queue.modelIdentifier = choice.modelIdentifier
            }
            try session.save(operation: "create migrated queue")
            let queueID = queue.id
            try store.shutdown()
            return (choice, queueID)
        }
        try autoreleasepool {
            let store = try ChatStore(localStoreURL: database)
            let chat = try XCTUnwrap(store.threads.first { $0.id == chatID })
            try require(try store.modelChoice(for: chat) == saved.0,
                        "Explicit migrated model choice did not survive owner reopen")
            let queue = try XCTUnwrap(chat.queuedTurns.first { $0.id == saved.1 })
            try require(chat.queuedTurns.count == 1 && queue.modelChoiceRevision == saved.0.revision
                        && queue.modelIdentifier == saved.0.modelIdentifier && queue.admittedRunID == nil,
                        "Migrated queue choice changed or became executable through another choice")
            try require(chat.messages.count == 2 && chat.runRecords.count == 1,
                        "Explicit choice changed old message/task relationships")
            try store.shutdown()
        }
        return ["status": "passed", "legacyChoiceInitiallyNil": true,
            "choiceRevision": saved.0.revision.uuidString, "modelIdentifier": saved.0.modelIdentifier,
            "queueID": saved.1.uuidString, "ownerReopens": 1,
            "modelLoaded": false, "queueExecuted": false,
            "oldQueueMigrationClaimed": false]
    }

    private func require(_ condition: Bool, _ message: String) throws {
        guard condition else { throw NSError(domain: "StructuredMemoryMigration", code: 1,
            userInfo: [NSLocalizedDescriptionKey: message]) }
    }
    private func sha(_ data: Data) -> String { SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined() }

    private func inspect(_ database: URL, expected: [String: [String: Any]], output: URL,
                         stage: String, requiresOldSchema: Bool) throws {
        var handle: OpaquePointer?
        let status = sqlite3_open_v2(database.path, &handle, SQLITE_OPEN_READONLY, nil)
        guard status == SQLITE_OK, let handle else {
            if let handle { sqlite3_close(handle) }
            throw NSError(domain: "StructuredMemoryMigration", code: 2,
                userInfo: [NSLocalizedDescriptionKey: "Read-only SQLite graph open failed"])
        }
        defer { sqlite3_close(handle) }
        let integrity = try rows(handle, sql: "PRAGMA integrity_check")
        try require((integrity as NSArray).isEqual(to: [["ok"]]), "SQLite integrity check failed")
        let tables = try rows(handle, sql: "SELECT name FROM sqlite_master WHERE type='table' AND name='ZSTOREDMEMORYFACT'")
        try require(requiresOldSchema ? tables.isEmpty : tables.count == 1,
                    requiresOldSchema ? "This is already a new-schema fixture" : "New fact schema was not installed")
        var graph: [String: Any] = [:]
        var mismatchedTables: [String] = []
        for table in expected.keys.sorted() {
            let columns = try XCTUnwrap(expected[table]?["columns"] as? [String])
            let wanted = try XCTUnwrap(expected[table]?["rows"] as? [[Any]])
            for label in [table] + columns {
                try require(label.range(of: "^[A-Z][A-Z0-9_]{0,79}$", options: .regularExpression) != nil,
                            "Invalid declared graph identifier")
            }
            let query = "SELECT " + columns.map { "\"\($0)\"" }.joined(separator: ",") + " FROM \"\(table)\""
            let actual = try rows(handle, sql: query)
            let normalizedActual = try actual.map(canonicalRow).sorted()
            let normalizedExpected = try wanted.map(canonicalRow).sorted()
            graph[table] = ["columns": columns, "rows": actual]
            if normalizedActual != normalizedExpected { mismatchedTables.append(table) }
        }
        try JSONSerialization.data(withJSONObject: ["stage": stage, "existingGraph": graph,
            "expectedOldGraphSHA256": expectedGraphSHA, "integrity": "ok",
            "mismatchedTables": mismatchedTables], options: [.sortedKeys, .prettyPrinted])
            .write(to: output.appendingPathComponent("migration-\(stage).json"), options: .withoutOverwriting)
        try require(mismatchedTables.isEmpty, "Existing graph fields changed at \(stage): \(mismatchedTables.joined(separator: ", "))")
    }

    private func canonicalRow(_ row: [Any]) throws -> String {
        String(decoding: try JSONSerialization.data(withJSONObject: row, options: [.sortedKeys]), as: UTF8.self)
    }
    private func rows(_ handle: OpaquePointer, sql: String) throws -> [[Any]] {
        var statement: OpaquePointer?
        let prepared = sqlite3_prepare_v2(handle, sql, -1, &statement, nil)
        guard prepared == SQLITE_OK, let statement else {
            if let statement { sqlite3_finalize(statement) }
            throw NSError(domain: "StructuredMemoryMigration", code: 3,
                userInfo: [NSLocalizedDescriptionKey: "Graph query prepare failed"])
        }
        defer { sqlite3_finalize(statement) }
        var result: [[Any]] = []
        while true {
            let status = sqlite3_step(statement)
            if status == SQLITE_DONE { break }
            try require(status == SQLITE_ROW && result.count < 512, "Graph query failed or exceeded row bound")
            var row: [Any] = []
            for index in 0..<sqlite3_column_count(statement) {
                switch sqlite3_column_type(statement, index) {
                case SQLITE_NULL: row.append(NSNull())
                case SQLITE_INTEGER: row.append(sqlite3_column_int64(statement, index))
                case SQLITE_FLOAT: row.append(sqlite3_column_double(statement, index))
                case SQLITE_TEXT:
                    let length = Int(sqlite3_column_bytes(statement, index))
                    try require(length <= 1_024 * 1_024, "Oversized text field")
                    let bytes = sqlite3_column_text(statement, index)
                    let data = length == 0 ? Data() : Data(bytes: try XCTUnwrap(bytes), count: length)
                    row.append(try XCTUnwrap(String(data: data, encoding: .utf8)))
                case SQLITE_BLOB:
                    let length = Int(sqlite3_column_bytes(statement, index))
                    try require(length <= 1_024 * 1_024, "Oversized blob field")
                    let bytes = sqlite3_column_blob(statement, index)
                    let data = length == 0 ? Data() : Data(bytes: try XCTUnwrap(bytes), count: length)
                    row.append(["blobBase64": data.base64EncodedString()])
                default: throw NSError(domain: "StructuredMemoryMigration", code: 4)
                }
            }
            result.append(row)
        }
        return result
    }
}
#endif
