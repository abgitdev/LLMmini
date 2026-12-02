import CoreData
import Foundation
import SQLite3
import SwiftData
import XCTest
@testable import LLMini

/// `AgentRunRecord.planJournalData` adds one optional column to the chat
/// store. These tests open a store written before it existed with the new
/// model, and then open the result with the model the build before it had
/// (the same model without that attribute), as the previous app would.
/// Every test works on a disposable copy; the sources are only read.
final class PlanJournalStoreTests: XCTestCase {
    private static let fixture = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
        .appendingPathComponent("Fixtures/Build276Chats.store")
    /// An optional store snapshot made with SQLite's backup API.
    private static let realCopy = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        .appendingPathComponent(".local/Chats-copy.store")

    private static let models: [any PersistentModel.Type] = [
        ChatThread.self, StoredMessage.self, ProjectRecord.self, QueuedTurn.self, ContextCompactionRecord.self,
        AgentRunRecord.self, FileCheckpointRecord.self, StoredMemoryFact.self, ScheduledTask.self, ScheduledTaskRun.self,
    ]

    private func query(_ database: URL, _ sql: String) throws -> [[String]] {
        var handle: OpaquePointer?
        // Always the disposable copy: a copied WAL-mode store may need SQLite
        // to create its -wal and -shm files before the first SELECT.
        guard sqlite3_open_v2(database.path, &handle, SQLITE_OPEN_READWRITE, nil) == SQLITE_OK else {
            throw NSError(domain: "PlanJournalStoreTests", code: 1)
        }
        defer { sqlite3_close(handle) }
        var statement: OpaquePointer?
        guard sqlite3_prepare_v2(handle, sql, -1, &statement, nil) == SQLITE_OK else {
            throw NSError(domain: "PlanJournalStoreTests", code: 2, userInfo: [NSLocalizedDescriptionKey: sql])
        }
        defer { sqlite3_finalize(statement) }
        var rows: [[String]] = []
        while sqlite3_step(statement) == SQLITE_ROW {
            rows.append((0..<sqlite3_column_count(statement)).map { column in
                switch sqlite3_column_type(statement, column) {
                case SQLITE_NULL: return "null"
                case SQLITE_BLOB:
                    let count = Int(sqlite3_column_bytes(statement, column))
                    guard count > 0, let bytes = sqlite3_column_blob(statement, column) else { return "blob:0" }
                    var hash: UInt64 = 14_695_981_039_346_656_037
                    for byte in UnsafeRawBufferPointer(start: bytes, count: count) { hash ^= UInt64(byte); hash &*= 1_099_511_628_211 }
                    return "blob:\(count):\(hash)"
                default: return sqlite3_column_text(statement, column).map { String(cString: $0) } ?? "null"
                }
            })
        }
        return rows
    }
    private func count(_ database: URL, _ table: String) throws -> Int {
        Int(try query(database, "SELECT count(*) FROM \(table)").first?.first ?? "") ?? -1
    }
    private func columns(_ database: URL, _ table: String) throws -> [String] {
        try query(database, "PRAGMA table_info(\(table))").map { $0[1] }
    }
    /// A digest of every value of the named columns, in primary-key order. A
    /// failed comparison then prints two numbers, never anyone's messages.
    private func rows(_ database: URL, _ table: String, columns: [String]) throws -> String {
        var hash: UInt64 = 14_695_981_039_346_656_037
        var count = 0
        for row in try query(database, "SELECT \(columns.joined(separator: ",")) FROM \(table) ORDER BY Z_PK") {
            count += 1
            for value in row {
                for byte in value.utf8 { hash ^= UInt64(byte); hash &*= 1_099_511_628_211 }
                hash ^= 0xFF; hash &*= 1_099_511_628_211
            }
        }
        return "\(count) rows, digest \(hash)"
    }

    @MainActor
    private func check(_ source: URL, writtenByThePreviousBuild: Bool) throws {
        let directory = TestFixtureDirectory.root.appendingPathComponent("PlanJournal-\(UUID())")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let database = directory.appendingPathComponent("Chats.store")
        try FileManager.default.copyItem(at: source, to: database)
        let tables = ["ZCHATTHREAD", "ZSTOREDMESSAGE", "ZAGENTRUNRECORD", "ZFILECHECKPOINTRECORD"]
        let before = try Dictionary(uniqueKeysWithValues: tables.map { ($0, try count(database, $0)) })
        let runColumns = try columns(database, "ZAGENTRUNRECORD")
        let messageColumns = try columns(database, "ZSTOREDMESSAGE")
        XCTAssertFalse(runColumns.contains("ZPLANJOURNALDATA"), "The source must predate the journal")
        // A run's row changes only where a save stamps it.
        let untouched = runColumns.filter { !["Z_OPT", "ZUPDATEDAT"].contains($0) }
        let runsBefore = try rows(database, "ZAGENTRUNRECORD", columns: untouched)
        let messagesBefore = try rows(database, "ZSTOREDMESSAGE", columns: messageColumns)
        let storedHashes = try NSPersistentStoreCoordinator.metadataForPersistentStore(type: .sqlite, at: database)[NSStoreModelVersionHashesKey] as? [String: Data]

        // The model of the build before the journal: this build's model
        // without the one attribute.
        let current = try XCTUnwrap(NSManagedObjectModel.makeManagedObjectModel(for: Self.models))
        let previous = try XCTUnwrap(current.copy() as? NSManagedObjectModel)
        let run = try XCTUnwrap(previous.entitiesByName["AgentRunRecord"])
        XCTAssertTrue(run.properties.contains { $0.name == "planJournalData" })
        run.properties.removeAll { $0.name == "planJournalData" }
        if writtenByThePreviousBuild {
            // The store's own record of the model that wrote it says the
            // reduced model is that model, entity for entity.
            XCTAssertEqual(previous.entityVersionHashesByName, try XCTUnwrap(storedHashes),
                           "This build's model without planJournalData must be the previous build's model")
        }

        // 1. The new build opens the store: everything loads, no run has a
        //    journal, and a journal can be written and read back.
        var journaled = 0
        for pass in 0..<2 {
            try autoreleasepool {
                let container = try LocalChatStore.makeContainer(at: database)
                let context = ModelContext(container)
                context.autosaveEnabled = false
                XCTAssertEqual(try context.fetchCount(FetchDescriptor<ChatThread>()), before["ZCHATTHREAD"])
                XCTAssertEqual(try context.fetchCount(FetchDescriptor<StoredMessage>()), before["ZSTOREDMESSAGE"])
                XCTAssertEqual(try context.fetchCount(FetchDescriptor<FileCheckpointRecord>()), before["ZFILECHECKPOINTRECORD"])
                let runs = try context.fetch(FetchDescriptor<AgentRunRecord>())
                XCTAssertEqual(runs.count, before["ZAGENTRUNRECORD"])
                for message in try context.fetch(FetchDescriptor<StoredMessage>()) {
                    _ = message.content.count; _ = message.timestamp; XCTAssertNotNil(message.thread)
                }
                for record in runs {
                    if pass == 0 {
                        XCTAssertNil(record.planJournalData, "A run saved before the journal has none")
                        // Reading the plans of an older run never needs the column.
                        _ = record.planJournal.entries.count
                        if let state = record.runtimeState, !state.tasks.isEmpty {
                            record.recordPlan(of: state)
                        } else {
                            record.planJournalData = PlanJournal(entries: [.init(at: record.createdAt,
                                steps: [.init(title: "Saved goal", status: .running)])]).encoded
                        }
                        XCTAssertNotNil(record.planJournalData)
                    } else {
                        XCTAssertFalse(PlanJournal(data: record.planJournalData).entries.isEmpty, "The journal survives a reopen")
                        journaled += 1
                    }
                }
                try context.save()
            }
        }
        XCTAssertEqual(journaled, before["ZAGENTRUNRECORD"])
        XCTAssertTrue(try columns(database, "ZAGENTRUNRECORD").contains("ZPLANJOURNALDATA"))
        for table in tables { XCTAssertEqual(try count(database, table), before[table], table) }
        XCTAssertEqual(try rows(database, "ZSTOREDMESSAGE", columns: messageColumns), messagesBefore,
                       "Every saved message value must survive unchanged")
        XCTAssertEqual(try rows(database, "ZAGENTRUNRECORD", columns: untouched), runsBefore,
                       "Every saved run value must survive unchanged")

        // 2. The previous build's model opens what the new build left, with
        //    the automatic lightweight migration SwiftData asks Core Data for.
        //    SwiftData can keep its SQLite handles past this frame, and a
        //    migration in place under them fails as "readonly": the previous
        //    build gets the store as a quit app leaves it, in a file of its own.
        _ = try query(database, "PRAGMA wal_checkpoint(TRUNCATE)")
        let returned = directory.appendingPathComponent("AfterTheNewBuild.store")
        try FileManager.default.copyItem(at: database, to: returned)
        XCTAssertTrue(try columns(returned, "ZAGENTRUNRECORD").contains("ZPLANJOURNALDATA"))
        try autoreleasepool {
            let coordinator = NSPersistentStoreCoordinator(managedObjectModel: previous)
            let store = try coordinator.addPersistentStore(type: .sqlite, at: returned, options: [
                NSMigratePersistentStoresAutomaticallyOption: true, NSInferMappingModelAutomaticallyOption: true,
                // SwiftData keeps persistent history; a store that has it opens
                // read-only for a coordinator that does not ask for it.
                NSPersistentHistoryTrackingKey: true,
            ])
            let context = NSManagedObjectContext(concurrencyType: .mainQueueConcurrencyType)
            context.persistentStoreCoordinator = coordinator
            for (entity, table) in [("ChatThread", "ZCHATTHREAD"), ("StoredMessage", "ZSTOREDMESSAGE"),
                                    ("AgentRunRecord", "ZAGENTRUNRECORD"), ("FileCheckpointRecord", "ZFILECHECKPOINTRECORD")] {
                XCTAssertEqual(try context.count(for: NSFetchRequest<NSManagedObject>(entityName: entity)), before[table], entity)
            }
            let messages = try context.fetch(NSFetchRequest<NSManagedObject>(entityName: "StoredMessage"))
            XCTAssertTrue(messages.allSatisfy { $0.value(forKey: "content") is String })
            try coordinator.remove(store)
        }
        XCTAssertFalse(try columns(returned, "ZAGENTRUNRECORD").contains("ZPLANJOURNALDATA"),
                       "The previous model's migration drops the column it does not know")
        for table in tables { XCTAssertEqual(try count(returned, table), before[table], table) }
        XCTAssertEqual(try rows(returned, "ZSTOREDMESSAGE", columns: messageColumns), messagesBefore,
                       "Every saved message value must survive the way back")
        XCTAssertEqual(try rows(returned, "ZAGENTRUNRECORD", columns: untouched), runsBefore,
                       "Every saved run value must survive the way back")

        // 3. And the new build opens it again after the way back.
        try autoreleasepool {
            let context = ModelContext(try LocalChatStore.makeContainer(at: returned))
            let runs = try context.fetch(FetchDescriptor<AgentRunRecord>())
            XCTAssertEqual(runs.count, before["ZAGENTRUNRECORD"])
            XCTAssertTrue(runs.allSatisfy { $0.planJournalData == nil })
            XCTAssertEqual(try context.fetchCount(FetchDescriptor<StoredMessage>()), before["ZSTOREDMESSAGE"])
        }
    }

    @MainActor
    func testABuild276StoreOpensWithTheJournalAndGoesBack() throws {
        let original = try Data(contentsOf: Self.fixture)
        try check(Self.fixture, writtenByThePreviousBuild: false)
        XCTAssertEqual(try Data(contentsOf: Self.fixture), original, "The baseline fixture must remain immutable")
    }

    /// A store produced by the previous app model.
    @MainActor
    func testAStoreSnapshotOpensWithTheJournalAndGoesBack() throws {
        try XCTSkipUnless(FileManager.default.fileExists(atPath: Self.realCopy.path),
                          "No optional store snapshot to check")
        let original = try Data(contentsOf: Self.realCopy)
        try check(Self.realCopy, writtenByThePreviousBuild: true)
        XCTAssertEqual(try Data(contentsOf: Self.realCopy), original, "The optional store snapshot must remain immutable")
    }
}
