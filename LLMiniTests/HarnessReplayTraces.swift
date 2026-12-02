import Foundation
import SQLite3
import XCTest
import MLXLMCommon
@testable import LLMini

/// Reads an explicitly supplied Agent trace snapshot without a model.
struct HarnessReplayTraces {
    struct Cases: Decodable {
        let chats: [Int]
        let successfulFingerprintChats: [Int]
        let successfulDetectorChats: [Int]
        let identicalLoopChat: Int
        let failingTestChat: Int
        let guiLoopChat: Int

        func validate() throws {
            let all = Set(chats)
            let successfulGroups = [successfulFingerprintChats, successfulDetectorChats]
            let special = [identicalLoopChat, failingTestChat, guiLoopChat]
            guard !chats.isEmpty, all.count == chats.count, chats.allSatisfy({ $0 > 0 }),
                  successfulGroups.allSatisfy({ !$0.isEmpty && Set($0).count == $0.count && Set($0).isSubset(of: all) }),
                  Set(special).count == special.count, Set(special).isSubset(of: all) else {
                throw ReplayError.invalidCases
            }
        }
    }

    let root: URL
    let cases: Cases
    private var store: URL { root.appendingPathComponent("store/Chats.store") }
    private var generation: URL { root.appendingPathComponent("diag/Generation", isDirectory: true) }
    var commandLogs: URL { root.appendingPathComponent("cmdlogs", isDirectory: true) }

    static func require() throws -> Self {
        guard let path = ProcessInfo.processInfo.environment["LLMINI_REPLAY_TRACES"], path.hasPrefix("/") else {
            throw XCTSkip("Set LLMINI_REPLAY_TRACES to the absolute path of a replay snapshot. See LLMiniTests/HarnessReplay.md.")
        }
        let root = URL(fileURLWithPath: path, isDirectory: true)
        let manifest = root.appendingPathComponent("cases.json")
        let files = FileManager.default
        guard files.fileExists(atPath: root.appendingPathComponent("store/Chats.store").path),
              files.fileExists(atPath: root.appendingPathComponent("diag/Generation").path),
              files.fileExists(atPath: manifest.path) else {
            throw XCTSkip("Replay snapshot requires cases.json, store/Chats.store and diag/Generation. See LLMiniTests/HarnessReplay.md.")
        }
        let cases = try JSONDecoder().decode(Cases.self, from: Data(contentsOf: manifest))
        try cases.validate()
        let traces = Self(root: root, cases: cases)
        // The immutable store reader ignores any unmerged write-ahead log.
        let wal = traces.store.path + "-wal"
        if let size = (try? files.attributesOfItem(atPath: wal))?[.size] as? NSNumber, size.intValue > 0 {
            throw XCTSkip("The trace store copy has an unmerged write-ahead log; checkpoint the copy first.")
        }
        return traces
    }

    func load(chat: Int) throws -> HarnessReplayTrace {
        let database = try ReadOnlyDatabase(url: store)
        guard let run = try database.rows(
            """
            select Z_PK, ZSTATUSSTORAGE, ZMODELDISPLAYNAME, ZCREATEDAT, ZUPDATEDAT, ZGENERATIONMETRICSDATA, ZLASTERROR
            from ZAGENTRUNRECORD where ZTHREAD = ? order by ZCREATEDAT limit 1
            """, [chat]).first else {
            throw ReplayError.missing("run record for chat \(chat)")
        }
        let runID = (try? JSONSerialization.jsonObject(with: run.data(5) ?? Data()) as? [String: Any])?["runID"] as? String
        let passes = try runID.map { try generationPasses(runID: $0) } ?? []
        let messages = try database.rows(
            """
            select Z_PK, ZROLE, ZTIMESTAMP, ZCONTENT, ZTOOLNAME, ZTOOLOUTCOMEKINDSTORAGE, ZTOOLSUMMARY,
                   ZTOOLREQUESTTEXT, ZTOOLRELATIVEPATH, ZTOOLRESULTINGFILETEXT, ZTOOLCALLIDENTIFIER,
                   ZGENERATIONDURATIONSECONDS, ZSTOPPEDAGENTPASSDISPLAYTEXT
            from ZSTOREDMESSAGE where ZTHREAD = ? order by ZTIMESTAMP, Z_PK
            """, [chat])
        var events: [HarnessReplayTrace.Event] = []
        var passIndex = 0
        for row in messages {
            let date = Date(timeIntervalSinceReferenceDate: row.double(2) ?? 0)
            let content = row.text(3) ?? ""
            switch row.text(1) {
            case "user":
                events.append(.user(.init(date: date, text: content)))
            case "assistant":
                passIndex += 1
                let split = HarnessReplayTrace.splitReasoning(content)
                events.append(.pass(.init(
                    index: passIndex, date: date, reasoning: split.reasoning, answer: split.answer,
                    generationSeconds: row.double(11) ?? 0, stoppedText: row.text(12))))
            case "tool":
                events.append(.tool(.init(
                    name: row.text(4) ?? "", date: date, outcome: row.text(5) ?? "",
                    summary: row.text(6) ?? "", requestText: row.text(7) ?? "",
                    relativePath: row.text(8), resultingFileText: row.text(9),
                    callIdentifier: row.text(10), content: content, passIndex: passIndex)))
            default:
                continue
            }
        }
        return HarnessReplayTrace(
            chat: chat, run: Int(row: run, 0), status: run.text(1) ?? "", model: run.text(2) ?? "",
            startedAt: Date(timeIntervalSinceReferenceDate: run.double(3) ?? 0),
            endedAt: Date(timeIntervalSinceReferenceDate: run.double(4) ?? 0),
            lastError: run.text(6), runID: runID, events: events, metrics: passes)
    }

    private func generationPasses(runID: String) throws -> [HarnessReplayTrace.PassMetrics] {
        let file = generation.appendingPathComponent("\(runID).json")
        guard FileManager.default.fileExists(atPath: file.path) else { return [] }
        struct Record: Decodable { let passes: [HarnessReplayTrace.PassMetrics] }
        return try JSONDecoder().decode(Record.self, from: Data(contentsOf: file)).passes
            .sorted { $0.number < $1.number }
    }

    enum ReplayError: Error, CustomStringConvertible {
        case invalidCases
        case missing(String)
        case database(String)
        var description: String {
            switch self {
            case .invalidCases: "cases.json must list unique positive chat keys and select replay cases from that list"
            case .missing(let what): "missing \(what)"
            case .database(let message): "database: \(message)"
            }
        }
    }

    /// A read-only, immutable view of the copy; the copy itself is never written.
    final class ReadOnlyDatabase {
        private var handle: OpaquePointer?

        init(url: URL) throws {
            var components = URLComponents(url: url, resolvingAgainstBaseURL: false)!
            components.scheme = "file"
            components.queryItems = [URLQueryItem(name: "immutable", value: "1")]
            let flags = SQLITE_OPEN_READONLY | SQLITE_OPEN_URI
            guard sqlite3_open_v2(components.string, &handle, flags, nil) == SQLITE_OK else {
                let message = String(cString: sqlite3_errmsg(handle))
                sqlite3_close(handle)
                handle = nil
                throw ReplayError.database(message)
            }
        }

        deinit { sqlite3_close(handle) }

        struct Row {
            fileprivate let values: [Any?]
            func text(_ index: Int) -> String? { values[index] as? String }
            func double(_ index: Int) -> Double? {
                if let value = values[index] as? Double { return value }
                if let value = values[index] as? Int64 { return Double(value) }
                return nil
            }
            func integer(_ index: Int) -> Int64? {
                if let value = values[index] as? Int64 { return value }
                if let value = values[index] as? Double { return Int64(value) }
                return nil
            }
            func data(_ index: Int) -> Data? {
                if let value = values[index] as? Data { return value }
                if let value = values[index] as? String { return Data(value.utf8) }
                return nil
            }
        }

        func rows(_ sql: String, _ bindings: [Int] = []) throws -> [Row] {
            var statement: OpaquePointer?
            guard sqlite3_prepare_v2(handle, sql, -1, &statement, nil) == SQLITE_OK else {
                throw ReplayError.database(String(cString: sqlite3_errmsg(handle)))
            }
            defer { sqlite3_finalize(statement) }
            for (offset, value) in bindings.enumerated() {
                sqlite3_bind_int64(statement, Int32(offset + 1), Int64(value))
            }
            var result: [Row] = []
            while sqlite3_step(statement) == SQLITE_ROW {
                let count = sqlite3_column_count(statement)
                var values: [Any?] = []
                values.reserveCapacity(Int(count))
                for column in 0..<count {
                    switch sqlite3_column_type(statement, column) {
                    case SQLITE_INTEGER: values.append(sqlite3_column_int64(statement, column))
                    case SQLITE_FLOAT: values.append(sqlite3_column_double(statement, column))
                    case SQLITE_TEXT: values.append(String(cString: sqlite3_column_text(statement, column)))
                    case SQLITE_BLOB:
                        let bytes = sqlite3_column_bytes(statement, column)
                        if let pointer = sqlite3_column_blob(statement, column) {
                            values.append(Data(bytes: pointer, count: Int(bytes)))
                        } else {
                            values.append(Data())
                        }
                    default: values.append(nil)
                    }
                }
                result.append(Row(values: values))
            }
            return result
        }
    }
}

private extension Int {
    init(row: HarnessReplayTraces.ReadOnlyDatabase.Row, _ index: Int) {
        self = Int(row.integer(index) ?? 0)
    }
}

/// One recorded run as the harness saw it: the user's message, each model pass
/// with its text, and each tool result in the order the model received them.
struct HarnessReplayTrace {
    struct UserMessage { let date: Date; let text: String }

    struct Pass {
        let index: Int
        let date: Date
        let reasoning: String
        let answer: String
        let generationSeconds: Double
        let stoppedText: String?
    }

    struct Tool {
        let name: String
        let date: Date
        let outcome: String
        let summary: String
        let requestText: String
        let relativePath: String?
        let resultingFileText: String?
        let callIdentifier: String?
        let content: String
        /// The pass whose response asked for this call (1-based; 0 = before any pass).
        let passIndex: Int

        var arguments: [String: JSONValue] {
            guard let data = requestText.data(using: .utf8),
                  let value = try? JSONDecoder().decode([String: JSONValue].self, from: data) else {
                // A long request is stored as a preview, a launch or skill call without
                // text: its digest keeps different calls apart.
                return requestText.isEmpty ? [:] : ["request_digest": .string(AgentStepFingerprint.digest(requestText))]
            }
            return value
        }

        /// App-written rows that are not the model's calls.
        var isAppNotice: Bool { name == "generation_notice" || name == "agent_completed" }
    }

    enum Event {
        case user(UserMessage)
        case pass(Pass)
        case tool(Tool)

        var date: Date {
            switch self {
            case .user(let message): message.date
            case .pass(let pass): pass.date
            case .tool(let tool): tool.date
            }
        }
    }

    /// One record of `Diagnostics/Generation/<run>.json`; only the fields replay uses.
    struct PassMetrics: Decodable {
        let number: Int
        let completed: Bool?
        let promptTokens: Int?
        let cachedTokens: Int?
        let newTokens: Int?
        let prefillSeconds: Double?
        let decodeSeconds: Double?
        let generationTokens: Int?
        let reasoningTokens: Int?
        let answerAndToolTokens: Int?
        let draftedTokens: Int?
        let acceptedTokens: Int?
        let reasoningBudget: Int?
        let reasoningBudgetKind: String?
        let reasoningEnd: String?
        let backend: String?
        let cacheInvalidationSegment: String?
    }

    let chat: Int
    let run: Int
    let status: String
    let model: String
    let startedAt: Date
    let endedAt: Date
    let lastError: String?
    let runID: String?
    let events: [Event]
    let metrics: [PassMetrics]

    var passes: [Pass] { events.compactMap { if case .pass(let pass) = $0 { pass } else { nil } } }
    var tools: [Tool] { events.compactMap { if case .tool(let tool) = $0 { tool } else { nil } } }

    func minutes(at date: Date) -> Double { date.timeIntervalSince(startedAt) / 60 }

    /// `<think>…</think>` first, as the transcript stores a pass.
    static func splitReasoning(_ content: String) -> (reasoning: String, answer: String) {
        let trimmed = content.drop { $0.isWhitespace }
        guard trimmed.hasPrefix("<think>") else { return ("", content) }
        let body = trimmed.dropFirst("<think>".count)
        guard let close = body.range(of: "</think>") else { return (String(body), "") }
        return (String(body[..<close.lowerBound]), String(body[close.upperBound...]))
    }
}
