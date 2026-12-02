import CryptoKit
import Foundation
import SQLite3
import SwiftData
import XCTest
@testable import LLMini

final class Build276StoreMigrationTests: XCTestCase {
    /// The fixture was generated with SwiftData from the ten persisted model
    /// declarations at 1ec3a97, preserving their defaults, indexes and inverses,
    /// compiled under the original LLMini module name. It contains only synthetic
    /// data; the removed optional Boolean was seeded nil, true and false.
    /// Always migrate a disposable copy, never the checked-in baseline database.
    @MainActor
    func testBuild276StorePreservesEveryChatAndMessageThroughMigrationAndReopen() throws {
        let fixture = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .appendingPathComponent("Fixtures/Build276Chats.store")
        let original = try Data(contentsOf: fixture)
        XCTAssertEqual(SHA256.hash(data: original).map { String(format: "%02x", $0) }.joined(),
                       "1b0a39c897023856649667588513b8e88dd26dd3b85ffa0dafe9fc25756fe8e0")
        let directory = TestFixtureDirectory.root.appendingPathComponent("Build276Migration-\(UUID())")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        // SwiftData can retain SQLite handles beyond this frame. The
        // later-host fixture sweep owns cleanup after the owning process exits.
        let database = directory.appendingPathComponent("Chats.store")
        try original.write(to: database, options: .withoutOverwriting)
        let beforeChats = try storedRows(database, table: "ZCHATTHREAD")
        let beforeMessages = try storedRows(database, table: "ZSTOREDMESSAGE")
        XCTAssertEqual(beforeChats.count, 3)
        XCTAssertEqual(beforeMessages.count, 15)

        for _ in 0..<2 {
            try autoreleasepool {
                let container = try LocalChatStore.makeContainer(at: database)
                let context = ModelContext(container)
                context.autosaveEnabled = false
                let chats = try context.fetch(FetchDescriptor<ChatThread>())
                XCTAssertEqual(chats.count, 3)
                XCTAssertEqual(try context.fetchCount(FetchDescriptor<StoredMessage>()), 15)
                XCTAssertEqual(try context.fetchCount(FetchDescriptor<AgentRunRecord>()), 3)
                XCTAssertEqual(try context.fetchCount(FetchDescriptor<FileCheckpointRecord>()), 3)
                for index in 0..<3 {
                    let id = try XCTUnwrap(UUID(uuidString: String(format: "27600000-0000-0000-0000-%012d", index)))
                    let chat = try XCTUnwrap(chats.first { $0.id == id })
                    XCTAssertEqual(chat.title, "Build276 fixture \(index): калькулятор")
                    XCTAssertEqual(chat.systemPrompt, "Keep exact requirements \(index)\nBuild, test, and commit.")
                    XCTAssertEqual(chat.temperature, Double(index) / 10)
                    XCTAssertNil(chat.samplingStyleChoiceStorage, "Migration must preserve legacy sampling authority")
                    XCTAssertNil(chat.subagentsEnabledStorage, "Migration must not invent a stored delegation choice")
                    XCTAssertNil(chat.commandHandlingChosenStorage, "Migration must not invent a command-handling choice")
                    XCTAssertNil(chat.livePlanExpandedStorage)
                    XCTAssertNil(chat.commandsDisabledStorage, "Migration must preserve legacy command permission behavior")
                    XCTAssertEqual(chat.isPinnedStorage, index == 2)
                    XCTAssertEqual(chat.activeCompactionSummary, "Requirements and latest errors \(index)")
                    XCTAssertEqual(chat.runRecords.map(\.goal), ["Saved goal \(index)"])
                    XCTAssertTrue(chat.runRecords.allSatisfy { $0.scheduledTaskIDStorage == nil && $0.scheduledOccurrenceIDStorage == nil })
                    XCTAssertEqual(chat.fileCheckpoints.map(\.previousContents), [Data("let previous = \(index)\n".utf8)])
                    XCTAssertEqual(chat.messages.count, 5)
                    for (ordinal, message) in chat.sortedMessages.enumerated() {
                        XCTAssertEqual(message.thread?.id, id)
                        XCTAssertNil(message.turnModeStorage, "Migration does not invent historical turn modes")
                        XCTAssertEqual(message.role, ["user", "assistant", "tool", "assistant", "user"][ordinal])
                        XCTAssertEqual(message.content, "Chat \(index), message \(ordinal): unicode привет \n\t\"literal\" <think> exact bytes")
                        XCTAssertEqual(message.imagePaths, ["fixture/images/\(index)-\(ordinal).png"])
                        XCTAssertEqual(message.docPaths, ["fixture/docs/\(index)-\(ordinal).txt"])
                        XCTAssertEqual(message.tokensPerSecond, Double(index * 5 + ordinal))
                        XCTAssertEqual(message.toolName, ordinal == 2 ? "terminal" : nil)
                        XCTAssertEqual(message.toolRequestText, ordinal == 2 ? "{\"command\":\"swift test\"}" : nil)
                    }
                }
                try context.save()
            }
        }
        let afterChats = try storedRows(database, table: "ZCHATTHREAD")
        let afterMessages = try storedRows(database, table: "ZSTOREDMESSAGE")
        let remainingChatColumns = Set(try XCTUnwrap(afterChats.first).keys)
        let legacyChatColumns = Set(try XCTUnwrap(beforeChats.first).keys)
        XCTAssertEqual(legacyChatColumns.subtracting(remainingChatColumns),
                       ["ZSHORTERREASONINGSTORAGE", "ZPERSISTENTKVCACHEIDENTIFIERSTORAGE"],
                       "The obsolete optional chat columns must be removed by migration")
        XCTAssertEqual(remainingChatColumns.subtracting(legacyChatColumns),
                       ["ZSAMPLINGSTYLECHOICESTORAGE", "ZSUBAGENTSENABLEDSTORAGE",
                        "ZCOMMANDHANDLINGCHOSENSTORAGE", "ZCOMMANDSDISABLEDSTORAGE",
                        "ZCOMPARISONENABLEDSTORAGE", "ZCOMPARISONCONFIGURATIONDATA", "ZLIVEPLANEXPANDEDSTORAGE",
                        "ZAGENTMEMORYREVIEWENABLEDSTORAGE", "ZCONTEXTCAPTOKENS"])
        // A chat from an older store has no bound of its own: its context stays automatic.
        XCTAssertEqual(Set(afterChats.map { $0["ZCONTEXTCAPTOKENS"] ?? "missing" }), ["integer:0"])
        XCTAssertTrue(afterChats.allSatisfy { $0["ZLIVEPLANEXPANDEDSTORAGE"] == "null" })
        XCTAssertTrue(afterChats.allSatisfy { $0["ZSAMPLINGSTYLECHOICESTORAGE"] == "null" })
        XCTAssertTrue(afterChats.allSatisfy { $0["ZSUBAGENTSENABLEDSTORAGE"] == "null" })
        XCTAssertTrue(afterChats.allSatisfy { $0["ZCOMMANDHANDLINGCHOSENSTORAGE"] == "null" })
        XCTAssertTrue(afterChats.allSatisfy { $0["ZCOMMANDSDISABLEDSTORAGE"] == "null" })
        XCTAssertTrue(afterChats.allSatisfy { $0["ZCOMPARISONENABLEDSTORAGE"] == "null" && $0["ZCOMPARISONCONFIGURATIONDATA"] == "null" })
        XCTAssertEqual(beforeChats.map { $0.filter { remainingChatColumns.contains($0.key) } },
                       afterChats.map { $0.filter { legacyChatColumns.contains($0.key) } },
                       "Every remaining persisted chat value must survive unchanged")
        let messageColumns = Set(try XCTUnwrap(beforeMessages.first).keys)
        XCTAssertTrue(messageColumns.isSubset(of: Set(try XCTUnwrap(afterMessages.first).keys)))
        XCTAssertTrue(afterMessages.allSatisfy { $0["ZTOOLSELECTORSUMMARY"] == "null" })
        XCTAssertTrue(afterMessages.allSatisfy { $0["ZTURNMODESTORAGE"] == "null" })
        XCTAssertEqual(beforeMessages, afterMessages.map { $0.filter { messageColumns.contains($0.key) } },
                       "Every persisted message value must survive unchanged")
        XCTAssertEqual(try Data(contentsOf: fixture), original, "The baseline fixture must remain immutable")
    }

    @MainActor
    func testLegacyStoreKeepsAgentMemoryReviewOffAfterMigrationAndReopen() throws {
        let fixture = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .appendingPathComponent("Fixtures/Build276Chats.store")
        let original = try Data(contentsOf: fixture)
        let directory = TestFixtureDirectory.root.appendingPathComponent("Build276MemoryReview-\(UUID())")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let database = directory.appendingPathComponent("Chats.store")
        try original.write(to: database, options: .withoutOverwriting)
        XCTAssertTrue(try storedRows(database, table: "ZCHATTHREAD").allSatisfy {
            $0["ZAGENTMEMORYREVIEWENABLEDSTORAGE"] == nil
        }, "The fixture must predate the opt-in column")
        for _ in 0..<2 {
            try autoreleasepool {
                let container = try LocalChatStore.makeContainer(at: database)
                let context = ModelContext(container)
                context.autosaveEnabled = false
                let chats = try context.fetch(FetchDescriptor<ChatThread>())
                XCTAssertEqual(chats.count, 3)
                for chat in chats {
                    XCTAssertNil(chat.agentMemoryReviewEnabledStorage)
                    XCTAssertFalse(chat.agentMemoryReviewEnabled,
                                   "Migration must never opt an existing chat into post-answer inference")
                }
                try context.save()
            }
        }
        XCTAssertTrue(try storedRows(database, table: "ZCHATTHREAD").allSatisfy {
            $0["ZAGENTMEMORYREVIEWENABLEDSTORAGE"] == "null"
        })
        XCTAssertEqual(try Data(contentsOf: fixture), original)
    }

    /// Exercise the production store/coordinator after the oldest checked-in
    /// schema migrates, including tables that did not exist in that schema.
    /// Unlike the private pre-schedule fixture below, this runs in every suite.
    @MainActor
    func testBuild276UpgradeCanSaveCurrentScheduleAndReopenWithoutLosingHistory() async throws {
        let fixture = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .appendingPathComponent("Fixtures/Build276Chats.store")
        let original = try Data(contentsOf: fixture)
        let directory = TestFixtureDirectory.root.appendingPathComponent("Build276ScheduleUpgrade-\(UUID())")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let database = directory.appendingPathComponent("Chats.store")
        try original.write(to: database, options: .withoutOverwriting)
        let beforeMessages = try storedRows(database, table: "ZSTOREDMESSAGE")
        let store = try ChatStore(localStoreURL: database)
        defer { try? store.shutdown() }
        XCTAssertEqual(store.threads.count, 3)
        XCTAssertTrue(try store.fetchScheduledTasks().isEmpty)
        let chat = try XCTUnwrap(store.threads.first { !$0.agentMode })
        let chatID = chat.id
        let now = Date(timeIntervalSince1970: 1_800_000_000)
        let coordinator = ScheduledTaskCoordinator(
            store: store,
            environment: .init(lane: { _ in nil }, model: { _ in nil }),
            defaults: MemoryOnlyTestDefaults(), managesPower: false, clock: { now }
        )
        let date = now.addingTimeInterval(3_600)
        let task = try await coordinator.create(
            .init(title: "Synthetic upgrade", instructions: "Preserve this synthetic schedule.\nПривет",
                  firstRunAt: date, recurrence: .daily, destination: .thisChat, creationCallID: nil),
            origin: .user, in: chat
        )
        let taskID = task.id
        try store.shutdown()

        let reopened = try ChatStore(localStoreURL: database)
        defer { try? reopened.shutdown() }
        XCTAssertEqual(reopened.threads.count, 3)
        XCTAssertEqual(reopened.threads.reduce(0) { $0 + $1.messages.count }, 15)
        let schedules = try reopened.fetchScheduledTasks()
        XCTAssertEqual(schedules.count, 1)
        let saved = try XCTUnwrap(schedules.first)
        XCTAssertEqual(saved.id, taskID)
        XCTAssertEqual(saved.thread?.id, chatID)
        XCTAssertEqual(saved.title, "Synthetic upgrade")
        XCTAssertEqual(saved.instructions, "Preserve this synthetic schedule.\nПривет")
        XCTAssertEqual(saved.nextRunAt, date)
        XCTAssertEqual(saved.recurrence, .daily)
        XCTAssertEqual(saved.destination, .thisChat)
        XCTAssertEqual(try saved.executionMode(), .chat)
        XCTAssertEqual(try saved.missedPolicy(), .runWhenOpen)
        XCTAssertNil(saved.computerGrantData)
        XCTAssertTrue(saved.runs.isEmpty)
        let oldColumns = Set(try XCTUnwrap(beforeMessages.first).keys)
        XCTAssertEqual(beforeMessages, try storedRows(database, table: "ZSTOREDMESSAGE").map {
            $0.filter { oldColumns.contains($0.key) }
        })
        XCTAssertEqual(try Data(contentsOf: fixture), original)
    }

    @MainActor
    func testBuild293PopulatedPreviousScheduleSchemaPreservesEveryStoredValueAndInventsNoGrant() throws {
        guard ProcessInfo.processInfo.environment["LLMINI_TEST_HOST"] == "1",
              let path = ProcessInfo.processInfo.environment["LLMINI_BUILD293_PRE_SCHEDULE_STORE"] else {
            throw XCTSkip("Isolated populated pre-T schedule fixture requires opt-in")
        }
        let originalURL = URL(fileURLWithPath: path), original = try Data(contentsOf: originalURL)
        let directory = TestFixtureDirectory.root.appendingPathComponent("Build293ScheduleMigration-\(UUID())")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let database = directory.appendingPathComponent("Chats.store")
        try original.write(to: database, options: .withoutOverwriting)
        let tables = ["ZSCHEDULEDTASK", "ZSCHEDULEDTASKRUN", "ZQUEUEDTURN"]
        let before = try tables.map { try storedRows(database, table: $0) }
        XCTAssertTrue(before.allSatisfy { $0.count == 1 })
        for _ in 0..<2 {
            try autoreleasepool {
                let container = try LocalChatStore.makeContainer(at: database), context = ModelContext(container)
                context.autosaveEnabled = false
                let task = try XCTUnwrap(context.fetch(FetchDescriptor<ScheduledTask>()).first)
                let run = try XCTUnwrap(context.fetch(FetchDescriptor<ScheduledTaskRun>()).first)
                let turn = try XCTUnwrap(context.fetch(FetchDescriptor<QueuedTurn>()).first)
                XCTAssertNil(task.modeStorage); XCTAssertNil(task.missedRunPolicyStorage); XCTAssertNil(task.computerGrantData)
                XCTAssertNil(run.modeStorage); XCTAssertNil(run.computerGrantRevision)
                XCTAssertNil(run.executionDate); XCTAssertNil(run.executionTimeZone)
                XCTAssertEqual(run.task?.id, task.id); XCTAssertEqual(run.queuedTurnID, turn.id)
                XCTAssertEqual(run.targetThreadID, task.thread?.id); XCTAssertEqual(turn.thread?.id, task.thread?.id)
                XCTAssertNotEqual(task.modelChoiceData, run.modelChoiceData, "The prior occurrence has its own frozen model")
                XCTAssertEqual(try task.executionMode(), .chat); XCTAssertEqual(try task.missedPolicy(), .runWhenOpen)
                try context.save()
            }
        }
        for (index, table) in tables.enumerated() {
            let columns = Set(try XCTUnwrap(before[index].first).keys)
            let after = try storedRows(database, table: table)
            XCTAssertEqual(before[index], after.map { $0.filter { columns.contains($0.key) } }, "Every old schedule/queue field survives: \(table)")
        }
        XCTAssertEqual(try Data(contentsOf: originalURL), original)
    }

    /// Read every stored value, including metadata/attachment blobs and nils;
    /// a list of selected Swift properties alone could overlook data loss.
    private func storedRows(_ database: URL, table: String) throws -> [[String: String]] {
        var connection: OpaquePointer?
        // This is always the disposable copy. A copied WAL-mode store may
        // need SQLite to create its -wal/-shm files before the first SELECT;
        // READONLY can open the main file yet fail preparing that query.
        XCTAssertEqual(sqlite3_open_v2(database.path, &connection, SQLITE_OPEN_READWRITE, nil), SQLITE_OK)
        let db = try XCTUnwrap(connection)
        defer { sqlite3_close(db) }
        var statement: OpaquePointer?
        XCTAssertEqual(sqlite3_prepare_v2(db, "SELECT * FROM \(table) ORDER BY Z_PK", -1, &statement, nil), SQLITE_OK,
                       String(cString: sqlite3_errmsg(db)))
        let query = try XCTUnwrap(statement)
        defer { sqlite3_finalize(query) }
        var rows: [[String: String]] = []
        var step = sqlite3_step(query)
        while step == SQLITE_ROW {
            var row: [String: String] = [:]
            for index in 0..<sqlite3_column_count(query) {
                let name = String(cString: sqlite3_column_name(query, index))
                if name == "Z_OPT" { continue } // Core Data's optimistic-lock counter is not chat content.
                switch sqlite3_column_type(query, index) {
                case SQLITE_NULL: row[name] = "null"
                case SQLITE_INTEGER: row[name] = "integer:\(sqlite3_column_int64(query, index))"
                case SQLITE_FLOAT: row[name] = "real:\(sqlite3_column_double(query, index))"
                case SQLITE_BLOB:
                    let count = Int(sqlite3_column_bytes(query, index))
                    let bytes = sqlite3_column_blob(query, index)
                    row[name] = "blob:" + (count == 0 ? "" : Data(bytes: try XCTUnwrap(bytes), count: count).base64EncodedString())
                default: row[name] = "text:" + String(cString: try XCTUnwrap(sqlite3_column_text(query, index)))
                }
            }
            rows.append(row)
            step = sqlite3_step(query)
        }
        XCTAssertEqual(step, SQLITE_DONE)
        return rows
    }
}

final class ReasoningSegmentTrackerTests: XCTestCase {
    func testReasoningBoundariesAndSplitClosingTokens() {
        for opening in ReasoningSegmentTracker.openings {
            var tracker = ReasoningSegmentTracker(renderedSuffix: opening)
            XCTAssertTrue(tracker.isReasoning, opening)
            tracker.consume("Quoted `code`, {\"path\":\"/tmp/file\"} remains reasoning")
            XCTAssertTrue(tracker.isReasoning, "Measurements include literal content inside reasoning")
            tracker.consume("</thi")
            XCTAssertTrue(tracker.isReasoning)
            tracker.consume("nk><think>")
            XCTAssertFalse(tracker.isReasoning, "A closed channel never reopens within the same pass")
        }
    }

    func testToolsEndReasoningAndQuotedHistoryDoesNotOpenIt() {
        for tool in ReasoningSegmentTracker.tools {
            var tracker = ReasoningSegmentTracker(renderedSuffix: "<think>")
            tracker.consume(tool)
            XCTAssertFalse(tracker.isReasoning, tool)
            XCTAssertTrue(tracker.isToolArguments, tool)
        }
        XCTAssertFalse(ReasoningSegmentTracker(renderedSuffix: "quoted <think> old </think> answer").isReasoning)
        XCTAssertFalse(ReasoningSegmentTracker(renderedSuffix: "<|channel>final").isReasoning)
    }
}
