import Foundation
import SQLite3
import SwiftData
import XCTest
@testable import LLMini

final class StoreIndexMeasurementTests: XCTestCase {
    private func identifier(_ section: Int, _ index: Int) -> UUID {
        UUID(uuidString: String(format: "22100000-0000-0000-%04X-%012X", section, index))!
    }

    private func assertIdentityIndexes(at database: URL) throws {
        var connection: OpaquePointer?
        XCTAssertEqual(sqlite3_open_v2(database.path, &connection, SQLITE_OPEN_READONLY, nil), SQLITE_OK)
        let db = try XCTUnwrap(connection)
        defer { sqlite3_close(db) }
        let sql = """
            SELECT m.tbl_name, count(*) FROM sqlite_master m, pragma_index_info(m.name) p, pragma_index_list(m.tbl_name) l
            WHERE m.type='index' AND m.tbl_name IN ('ZCHATTHREAD','ZAGENTRUNRECORD')
              AND p.name='ZID' AND l.name=m.name AND l."unique"=0 GROUP BY m.tbl_name
            """
        var statement: OpaquePointer?
        XCTAssertEqual(sqlite3_prepare_v2(db, sql, -1, &statement, nil), SQLITE_OK)
        let query = try XCTUnwrap(statement)
        defer { sqlite3_finalize(query) }
        var found: [String: Int] = [:]
        var step = sqlite3_step(query)
        while step == SQLITE_ROW {
            let table = String(cString: try XCTUnwrap(sqlite3_column_text(query, 0)))
            found[table] = Int(sqlite3_column_int(query, 1))
            step = sqlite3_step(query)
        }
        XCTAssertEqual(step, SQLITE_DONE)
        XCTAssertEqual(found, ["ZCHATTHREAD": 1, "ZAGENTRUNRECORD": 1],
                       "A successful open/content check alone does not prove existing stores gained indexes")
    }

    @MainActor
    func testFreshStoreBuildsBothNonuniqueIdentityIndexes() throws {
        let directory = TestFixtureDirectory.root.appendingPathComponent("IdentityIndexes-\(UUID())")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        try autoreleasepool {
            let database = directory.appendingPathComponent("Chats.store")
            let container = try LocalChatStore.makeContainer(at: database)
            try withExtendedLifetime(container) { try assertIdentityIndexes(at: database) }
        }
    }

    @MainActor
    func testSeededStoreIDLookupMeasurement() throws {
        let environment = ProcessInfo.processInfo.environment
        guard environment["LLMINI_BUILD221_STORE_INDEX_MODE"] == "migrated" else {
            throw XCTSkip("Opt in to the isolated Build221 seeded store measurement")
        }
        let mode = "migrated"
        let campaign = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent(".local/verification/2026-09-20/build221")
        // Created by the source-bound pre-index harness and copied from its
        // immutable backup before migration; never generate a new "old" store.
        let directory = campaign.appendingPathComponent("d4-\(mode)")
        let database = directory.appendingPathComponent("Chats.store")
        let manager = FileManager.default
        let boundary = campaign.resolvingSymlinksInPath().path + "/"
        guard database.resolvingSymlinksInPath().path.hasPrefix(boundary) else {
            XCTFail("Seeded database escaped the owned verification directory")
            return
        }
        XCTAssertTrue(manager.fileExists(atPath: database.path), "A reviewed fixture copy must exist before opening it")
        guard manager.fileExists(atPath: database.path) else { return }
        let samples: [String: [Double]] = try autoreleasepool {
            let container = try LocalChatStore.makeContainer(at: database)
            try assertIdentityIndexes(at: database)
            let check = ModelContext(container)
            check.autosaveEnabled = false
            let chats = try check.fetch(FetchDescriptor<ChatThread>())
            XCTAssertEqual(chats.count, 200)
            XCTAssertEqual(try check.fetchCount(FetchDescriptor<AgentRunRecord>()), 2_000)
            XCTAssertEqual(try check.fetchCount(FetchDescriptor<StoredMessage>()), 4_000)
            for index in 0..<200 {
                let chat = try XCTUnwrap(chats.first { $0.id == identifier(1, index) })
                XCTAssertEqual(chat.title, "Seed chat \(index)")
                XCTAssertEqual(chat.messages.count, 20)
                XCTAssertEqual(chat.runRecords.count, 10)
                for number in 0..<20 {
                    let ordinal = index * 20 + number
                    let message = try XCTUnwrap(chat.messages.first { $0.timestamp == chat.createdAt.addingTimeInterval(Double(number)) })
                    XCTAssertEqual(message.content, "Seed content \(ordinal)")
                }
                for number in 0..<10 {
                    let ordinal = index * 10 + number
                    let run = try XCTUnwrap(chat.runRecords.first { $0.id == identifier(2, ordinal) })
                    XCTAssertEqual(run.goal, "Seed task \(ordinal)")
                    XCTAssertEqual(run.status, .completed)
                }
            }
            var values: [String: [Double]] = ["thread": [], "runWithThread": []]
            // Each round starts with a fresh context. Warm the statement/cache
            // once, then use the actual production identity-resolution boundary
            // (including ambiguity detection and the run's parent check).
            for round in 0..<9 {
                let sample: (Double, Double) = try autoreleasepool {
                    let context = ModelContext(container)
                    context.autosaveEnabled = false
                    let owner = ChatPersistenceCoordinator(contexts: [context])
                    let session = try owner.session(for: context, operation: "seeded ID measurement")
                    _ = try session.thread(id: identifier(1, 0))
                    _ = try session.run(id: identifier(2, 0), threadID: identifier(1, 0))
                    let clock = ContinuousClock()
                    let first = clock.now
                    for i in 0..<400 {
                        let n = (i * 73 + round * 17) % 200
                        _ = try session.thread(id: identifier(1, n))
                    }
                    let thread = ContextInspectionRecorder.seconds(first.duration(to: clock.now))
                    let second = clock.now
                    for i in 0..<400 {
                        let n = (i * 157 + round * 31) % 2_000
                        _ = try session.run(id: identifier(2, n), threadID: identifier(1, n / 10))
                    }
                    return (thread, ContextInspectionRecorder.seconds(second.duration(to: clock.now)))
                }
                values["thread", default: []].append(sample.0 * 1_000 / 400)
                values["runWithThread", default: []].append(sample.1 * 1_000 / 400)
            }
            return values
        }
        let receipt: [String: Any] = ["mode": mode, "chats": 200, "runs": 2_000, "messages": 4_000,
            "rounds": 9, "lookupsPerRound": 400, "millisecondsPerLookup": samples,
            "medianMilliseconds": samples.mapValues { $0.sorted()[$0.count / 2] },
            "contentAndRelationshipsVerified": true]
        let data = try JSONSerialization.data(withJSONObject: receipt, options: [.sortedKeys, .prettyPrinted])
        try data.write(to: directory.appendingPathComponent("measurement-\(UUID()).json"), options: .atomic)
        let attachment = XCTAttachment(data: data, uniformTypeIdentifier: "public.json")
        attachment.name = "Build221 store ID lookup \(mode)"
        attachment.lifetime = .keepAlways
        add(attachment)
    }
}
