import CryptoKit
import Foundation
import SQLite3
import SwiftData
import XCTest
@testable import LLMini

final class PhysicalStoreUpgradeTests: XCTestCase {
    override class func setUp() {
        super.setUp()
        TestProcessRegistry.shared.install()
    }

    /// The source is only read as files. SQLite/SwiftData only open a private
    /// copy, including its WAL (which can contain the newest saved messages).
    @MainActor
    func testOldStoreCopyMigratesWithoutLosingHistory() throws {
        let environment = ProcessInfo.processInfo.environment
        guard environment["LLMINI_PHYSICAL_STORE_UPGRADE"] == "1" else {
            throw XCTSkip("Old-store upgrade requires an explicitly selected source copy")
        }
        try UpgradeOracle.require(environment["LLMINI_TEST_HOST"] == "1", "isolated-host-required")
        guard let source = environment["LLMINI_UPGRADE_SOURCE_STORE"],
              let output = environment["LLMINI_UPGRADE_EVIDENCE"] else {
            throw UpgradeOracle.Failure(code: "source-and-evidence-paths-required")
        }
        // Convert framework errors to fixed codes: their descriptions can
        // contain persisted values. Never use XCTAssertEqual on private rows.
        do {
            // These optional columns were retired with the features that
            // wrote them. A source store may or may not still carry them.
            try UpgradeOracle.run(source: URL(fileURLWithPath: source),
                                  evidence: URL(fileURLWithPath: output),
                                  retiredColumns: UpgradeOracle.retiredColumns)
        } catch let error as UpgradeOracle.Failure {
            throw error
        } catch {
            throw UpgradeOracle.Failure(code: "store-upgrade-operation-failed")
        }
    }
}

final class StoreUpgradeOracleTests: XCTestCase {
    override class func setUp() {
        super.setUp()
        TestProcessRegistry.shared.install()
    }

    /// Exercise the same oracle without private data, including nonempty
    /// attachment arrays that are absent from many real conversations.
    @MainActor
    func testSyntheticLegacyStoreExercisesHistoryAndAttachmentOracle() throws {
        let source = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .appendingPathComponent("Fixtures/Build276Chats.store")
        let result = try UpgradeOracle.run(source: source, retiredColumns: UpgradeOracle.retiredColumns)
        XCTAssertEqual(result.chats, 3)
        XCTAssertEqual(result.messages, 15)
        XCTAssertEqual(result.attachments, [15, 0, 15])
    }
}

private enum UpgradeOracle {
    /// Optional columns that later builds intentionally stopped storing.
    static let retiredColumns: [String: Set<String>] = [
        "ZCHATTHREAD": ["ZSHORTERREASONINGSTORAGE", "ZPERSISTENTKVCACHEIDENTIFIERSTORAGE"],
        "ZSTOREDMESSAGE": ["ZCOMPLETIONCHECKPROBABILITY", "ZCOMPLETIONCHECKCONFIRMED"],
    ]

    struct Failure: Error, CustomStringConvertible {
        let code: String
        var description: String { code }
    }

    static func require(_ condition: Bool, _ code: String) throws {
        guard condition else { throw Failure(code: code) }
    }

    static func sha(_ data: Data) -> String {
        SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }

    /// Length framing preserves embedded NULs and separates adjacent values.
    static func digest(_ parts: [Data]) -> String {
        var hash = SHA256()
        for part in parts {
            var length = UInt64(part.count).bigEndian
            withUnsafeBytes(of: &length) { hash.update(data: Data($0)) }
            hash.update(data: part)
        }
        return hash.finalize().map { String(format: "%02x", $0) }.joined()
    }

    enum Cell {
        case null, integer(Int64), real(Double), text(Data), blob(Data)

        var bytes: Data {
            switch self {
            case .null: Data("null".utf8)
            case .integer(let value): Data("integer:\(value)".utf8)
            case .real(let value): Data("real:\(value.bitPattern)".utf8)
            case .text(let data): Data("text:".utf8) + data
            case .blob(let data): Data("blob:".utf8) + data
            }
        }
        var data: Data? {
            switch self { case .text(let data), .blob(let data): data; default: nil }
        }
        var number: Double? {
            switch self { case .real(let value): value; case .integer(let value): Double(value); default: nil }
        }
    }
    typealias Row = [String: Cell]

    final class Database {
        let handle: OpaquePointer
        init(_ url: URL) throws {
            var connection: OpaquePointer?
            // Only disposable copies are opened; WAL recovery may write SHM.
            let status = sqlite3_open_v2(url.path, &connection, SQLITE_OPEN_READWRITE, nil)
            guard status == SQLITE_OK, let connection else {
                if let connection { sqlite3_close(connection) }
                throw Failure(code: "sqlite-copy-open-failed")
            }
            handle = connection
        }
        deinit { sqlite3_close(handle) }

        func rows(_ sql: String) throws -> [Row] {
            var statement: OpaquePointer?
            try require(sqlite3_prepare_v2(handle, sql, -1, &statement, nil) == SQLITE_OK,
                        "sqlite-prepare-failed")
            guard let statement else { throw Failure(code: "sqlite-statement-missing") }
            defer { sqlite3_finalize(statement) }
            var result: [Row] = []
            var step = sqlite3_step(statement)
            while step == SQLITE_ROW {
                var row: Row = [:]
                for index in 0..<sqlite3_column_count(statement) {
                    let name = String(cString: sqlite3_column_name(statement, index))
                    switch sqlite3_column_type(statement, index) {
                    case SQLITE_NULL: row[name] = .null
                    case SQLITE_INTEGER: row[name] = .integer(sqlite3_column_int64(statement, index))
                    case SQLITE_FLOAT: row[name] = .real(sqlite3_column_double(statement, index))
                    default:
                        let count = Int(sqlite3_column_bytes(statement, index))
                        let pointer = sqlite3_column_blob(statement, index)
                        try require(count == 0 || pointer != nil, "sqlite-value-missing")
                        let data = count == 0 ? Data() : Data(bytes: pointer!, count: count)
                        row[name] = sqlite3_column_type(statement, index) == SQLITE_BLOB ? .blob(data) : .text(data)
                    }
                }
                result.append(row)
                step = sqlite3_step(statement)
            }
            try require(step == SQLITE_DONE, "sqlite-read-failed")
            return result
        }

        func metadata() throws -> [String: Any] {
            guard let data = try rows("SELECT Z_PLIST FROM Z_METADATA").first?["Z_PLIST"]?.data,
                  let metadata = try PropertyListSerialization.propertyList(from: data, format: nil) as? [String: Any],
                  let hashes = metadata["NSStoreModelVersionHashes"] as? [String: Data] else {
                throw Failure(code: "store-model-metadata-missing")
            }
            return ["modelVersionIdentifiers": metadata["NSStoreModelVersionIdentifiers"] ?? [],
                    "entityVersionHashes": hashes.mapValues { $0.map { String(format: "%02x", $0) }.joined() }]
        }
    }

    struct Message {
        let timestamp: Double
        let fingerprint: String
        let textSHA256: String
        let attachments: [Int]

        init(timestamp: Double, role: Data, content: Data, paths: [[String]]) {
            self.timestamp = timestamp
            textSHA256 = sha(content)
            attachments = paths.map(\.count)
            fingerprint = digest([Data(String(timestamp.bitPattern).utf8), role, content]
                + paths.map { Data(digest($0.map { Data($0.utf8) }).utf8) })
        }
    }

    static func paths(_ cell: Cell?) throws -> [String] {
        guard let cell else { throw Failure(code: "attachment-column-missing") }
        if case .null = cell { return [] }
        guard let data = cell.data,
              let value = try NSKeyedUnarchiver.unarchivedObject(ofClasses: [NSArray.self, NSString.self], from: data) as? [String] else {
            throw Failure(code: "attachment-array-decode-failed")
        }
        return value
    }

    struct Snapshot {
        let tables: [String: [Row]]
        let history: [String: [Message]]
        let metadata: [String: Any]
        var chats: Int { tables["ZCHATTHREAD"]?.count ?? 0 }
        var messages: Int { tables["ZSTOREDMESSAGE"]?.count ?? 0 }
        var attachments: [Int] {
            (0..<3).map { index in history.values.flatMap { $0 }.reduce(0) { $0 + $1.attachments[index] } }
        }

        init(_ url: URL) throws {
            let db = try Database(url)
            metadata = try db.metadata()
            // Z_PRIMARYKEY also lists Core Data's ACHANGE/ATRANSACTION
            // machinery. Only model entities represent persisted app records.
            guard let entities = metadata["entityVersionHashes"] as? [String: String] else {
                throw Failure(code: "model-entities-missing")
            }
            let names = try entities.keys.map { name -> String in
                guard name.unicodeScalars.allSatisfy({ CharacterSet.alphanumerics.contains($0) }) else {
                    throw Failure(code: "model-entity-name-invalid")
                }
                return "Z" + name.uppercased()
            }
            tables = try Dictionary(uniqueKeysWithValues: names.map { ($0, try db.rows("SELECT * FROM \($0) ORDER BY Z_PK")) })
            var chatIDs: [String: String] = [:]
            var history: [String: [Message]] = [:]
            for row in tables["ZCHATTHREAD"] ?? [] {
                guard let pk = row["Z_PK"], let id = row["ZID"]?.data, id.count == 16 else {
                    throw Failure(code: "chat-identity-missing")
                }
                let key = id.map { String(format: "%02x", $0) }.joined()
                chatIDs[sha(pk.bytes)] = key
                history[key] = []
            }
            try require(history.count == (tables["ZCHATTHREAD"]?.count ?? 0), "duplicate-chat-identity")
            for row in tables["ZSTOREDMESSAGE"] ?? [] {
                guard let thread = row["ZTHREAD"], let key = chatIDs[sha(thread.bytes)],
                      let timestamp = row["ZTIMESTAMP"]?.number,
                      let role = row["ZROLE"]?.data, let content = row["ZCONTENT"]?.data else {
                    throw Failure(code: "message-history-fields-or-thread-missing")
                }
                let arrays = try ["ZIMAGEPATHS", "ZVIDEOPATHS", "ZDOCPATHS"].map { try paths(row[$0]) }
                history[key, default: []].append(Message(timestamp: timestamp, role: role, content: content, paths: arrays))
            }
            self.history = history.mapValues { $0.sorted(by: messageOrder) }
        }
    }

    // Equal timestamps have no ordering contract in ChatThread.sortedMessages.
    // Compare the entire tied group deterministically without inventing one.
    static func messageOrder(_ lhs: Message, _ rhs: Message) -> Bool {
        lhs.timestamp == rhs.timestamp ? lhs.fingerprint < rhs.fingerprint : lhs.timestamp < rhs.timestamp
    }

    static func rowDigest(_ row: Row, columns: [String]) throws -> String {
        try digest(columns.flatMap { name -> [Data] in
            guard let value = row[name] else { throw Failure(code: "legacy-column-missing") }
            return [Data(name.utf8), value.bytes]
        })
    }

    static func verifyRaw(_ baseline: Snapshot, _ current: Snapshot,
                          retiredColumns: [String: Set<String>]) throws {
        for (name, rows) in baseline.tables {
            guard let after = current.tables[name] else { throw Failure(code: "legacy-entity-missing") }
            try require(rows.count == after.count, "legacy-entity-count-changed")
            // Z_OPT is Core Data's optimistic-lock counter, not user data.
            let beforeColumns = Set(rows.first?.keys.map { $0 } ?? [])
            // A retired column counts only when the source store carries it.
            let retired = (retiredColumns[name] ?? []).intersection(beforeColumns)
            let afterColumns = Set(after.first?.keys.map { $0 } ?? [])
            try require(beforeColumns.subtracting(afterColumns) == retired, "unexpected-legacy-column-removal")
            let columns = beforeColumns.subtracting(retired).subtracting(["Z_OPT"]).sorted()
            let beforeHashes = try rows.map { try rowDigest($0, columns: columns) }
            let afterHashes = try after.map { try rowDigest($0, columns: columns) }
            try require(beforeHashes == afterHashes, "legacy-persisted-values-changed")
        }
    }

    @MainActor
    static func verifyReadable(_ baseline: Snapshot, at database: URL) throws {
        try autoreleasepool {
            // Exactly the production model/container factory and automatic
            // SwiftData migration; no test schema or hand-written import.
            let container = try LocalChatStore.makeContainer(at: database)
            let context = ModelContext(container)
            context.autosaveEnabled = false
            let chats = try context.fetch(FetchDescriptor<ChatThread>())
            let messages = try context.fetch(FetchDescriptor<StoredMessage>())
            try require(chats.count == baseline.chats, "readable-chat-count-changed")
            try require(messages.count == baseline.messages, "readable-message-count-changed")
            var seen = Set<String>()
            var attachments = [0, 0, 0]
            for chat in chats {
                let key = chat.id.uuidString.replacingOccurrences(of: "-", with: "").lowercased()
                guard seen.insert(key).inserted, let expected = baseline.history[key] else {
                    throw Failure(code: "readable-chat-identity-changed")
                }
                let sorted = chat.sortedMessages
                try require(sorted.map { $0.timestamp.timeIntervalSinceReferenceDate } == expected.map(\.timestamp),
                            "message-order-changed")
                let actual = sorted.map { message in
                    Message(timestamp: message.timestamp.timeIntervalSinceReferenceDate,
                            role: Data(message.role.utf8), content: Data(message.content.utf8),
                            paths: [message.imagePaths, message.videoPaths, message.docPaths])
                }.sorted(by: messageOrder)
                try require(actual.map(\.fingerprint) == expected.map(\.fingerprint),
                            "message-role-text-or-attachment-changed")
                for message in actual {
                    for index in 0..<3 { attachments[index] += message.attachments[index] }
                }
                try require(sorted.allSatisfy { $0.thread?.id == chat.id }, "message-inverse-relationship-changed")
            }
            try require(attachments == baseline.attachments, "attachment-reference-count-changed")
            try context.save()
        }
    }

    @MainActor
    @discardableResult
    static func run(source: URL, evidence: URL? = nil,
                    retiredColumns: [String: Set<String>] = [:]) throws -> Snapshot {
        let directory = TestFixtureDirectory.root.appendingPathComponent("PhysicalStoreUpgrade-\(UUID())")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false,
                                              attributes: [.posixPermissions: 0o700])
        // SwiftData can retain handles until host exit. Leave cleanup to the
        // existing later-host fixture sweep, never unlink a live store.
        let database = directory.appendingPathComponent("Chats.store")
        var originals: [URL: String] = [:]
        var sourceHashes: [String: String] = [:]
        for suffix in ["", "-wal", "-shm"] {
            let url = URL(fileURLWithPath: source.path + suffix)
            guard FileManager.default.fileExists(atPath: url.path) else { continue }
            let data = try Data(contentsOf: url)
            originals[url] = sha(data)
            sourceHashes["Chats.store" + suffix] = sha(data)
            try data.write(to: URL(fileURLWithPath: database.path + suffix), options: .withoutOverwriting)
        }
        let baseline = try Snapshot(database)
        try require(baseline.chats > 0 && baseline.messages > 0, "populated-source-required")
        for _ in 0..<2 {
            try verifyReadable(baseline, at: database)
            try verifyRaw(baseline, Snapshot(database), retiredColumns: retiredColumns)
        }
        for (url, hash) in originals {
            try require(sha(Data(contentsOf: url)) == hash, "source-file-changed")
        }
        if let evidence {
            let migrated = try Snapshot(database)
            let ordered = baseline.history.keys.sorted().flatMap { baseline.history[$0] ?? [] }
            let samples = Array(ordered.prefix(5).map(\.textSHA256))
            let receipt: [String: Any] = [
                "status": "passed", "sourceFileSHA256": sourceHashes,
                "sourceModel": baseline.metadata, "migratedModel": migrated.metadata,
                "entityCountsBefore": baseline.tables.mapValues(\.count),
                "entityCountsAfter": migrated.tables.mapValues(\.count),
                "chatCount": baseline.chats, "messageCount": baseline.messages,
                "attachmentReferenceCounts": ["images": baseline.attachments[0], "videos": baseline.attachments[1],
                                               "documents": baseline.attachments[2]],
                "allLegacyStoredValuesMatch": true, "messageOrderRolesAndTextHashesMatch": true,
                "sampleTextSHA256": samples, "allMessageTextHashesChecked": baseline.messages,
                "openAndReopenPasses": 2, "sourceFilesUnchanged": true,
                "historySHA256": digest(ordered.map { Data($0.fingerprint.utf8) })
            ]
            let data = try JSONSerialization.data(withJSONObject: receipt, options: [.prettyPrinted, .sortedKeys])
            try data.write(to: evidence, options: .withoutOverwriting)
        }
        return baseline
    }
}
