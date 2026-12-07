import CryptoKit
import Foundation
import SQLite3
import Darwin
import OSLog
import SwiftUI
import MLXLMCommon
import Tokenizers

enum ContextBlockKind: String, Codable, CaseIterable, Sendable {
    case system, memory, repository, knowledge, history, observations, request, tools

    var title: LocalizedStringKey {
        switch self {
        case .system: "System instructions"
        case .memory: "Agent instructions and memory"
        case .repository: "Repository context"
        case .knowledge: "Knowledge"
        case .history: "Conversation history"
        case .observations: "Tool observations"
        case .request: "Current request"
        case .tools: "Tool definitions"
        }
    }
}

enum ContextBlockSource: String, Codable, Sendable {
    case application, owner, project, browser, mcp, tool, memory, model, unknown
    var isUntrusted: Bool { self != .application && self != .owner }
    var title: LocalizedStringKey {
        switch self {
        case .application: "Application"
        case .owner: "User"
        case .project: "Project file"
        case .browser: "Browser page"
        case .mcp: "MCP"
        case .tool: "Tool output"
        case .memory: "Memory"
        case .model: "Model output"
        case .unknown: "Unattributed source"
        }
    }

    static func tool(_ name: String, browser: Bool = false) -> Self {
        if name.hasPrefix("mcp_") { return .mcp }
        if browser, ["get_app_state", "open_url"].contains(name) { return .browser }
        if ["read_file", "read_files", "read_skill", "search_code", "list_files"].contains(name) { return .project }
        return .tool
    }
}

/// Attribution is supplied by the assembler, never inferred from text claiming
/// to be an instruction. Text lives only for this run; receipts keep counts and hashes.
struct ContextInputAttribution: Sendable {
    let text: String
    let kind: ContextBlockKind
    let source: ContextBlockSource
    var role = "system"
    var originalBytes: Int?
    var shortened = false
    var tokenCategory: ContextTokenCategory? = nil
}

struct ContextInspectionBlock: Codable, Equatable, Sendable, Identifiable {
    let id: Int
    let kind: ContextBlockKind
    let source: ContextBlockSource
    let sentBytes: Int
    let originalBytes: Int?
    let shortened: Bool
    let sha256: String
}

/// How much of the previous assistant turn, as the model generated it, this
/// pass's prompt reproduces. Counts and a reason code only; no text is kept.
struct PreviousTurnRerender: Codable, Equatable, Sendable {
    enum FirstDifference: String, Codable, Sendable {
        /// Every generated token is reproduced.
        case none
        /// The prompt changed before the turn began (history rewritten or compacted).
        case beforeTurn
        case reasoningWhitespace, argumentOrder, argumentValue, tokenisation, forcedCloseNote, other
    }
    /// Tokens the model produced in that turn, without its end-of-turn token.
    let generatedTokens: Int
    /// Tokens of the turn the re-render reproduces before the first difference.
    let reproducedTokens: Int
    let firstDifference: FirstDifference
}

/// What the live cache did with the tokens the previous pass generated.
struct GeneratedTokenReuse: Codable, Equatable, Sendable {
    /// Cached tokens after the previous prompt that this pass did not read again.
    let keptTokens: Int
    /// Why the cache's token log was not used; nil when it was.
    let refusal: MLXTokenLogPolicy.Refusal?
}

/// Measurement only. Decoded text lives for the duration of one call.
enum PreviousTurnRerenderPolicy {
    /// The token comparison. `settled` is nil when the first difference lies
    /// inside the turn and its kind needs the decoded text.
    static func reproduced(previousPrompt: [Int], generated: [Int], prompt: [Int])
        -> (tokens: Int, settled: PreviousTurnRerender.FirstDifference?) {
        var index = 0
        let head = min(previousPrompt.count, prompt.count)
        while index < head, previousPrompt[index] == prompt[index] { index += 1 }
        guard index == previousPrompt.count else { return (0, .beforeTurn) }
        var matched = 0
        while matched < generated.count, index + matched < prompt.count,
              generated[matched] == prompt[index + matched] { matched += 1 }
        return (matched, matched == generated.count ? PreviousTurnRerender.FirstDifference.none : nil)
    }

    /// `rendered` starts where the previous prompt ended. `forcedClose` is the
    /// zero-based range of generated tokens the runtime forced, if it did.
    static func classify(generated: [Int], rendered: [Int], reproduced: Int, forcedClose: Range<Int>?,
                         decode: ([Int]) -> String) -> PreviousTurnRerender.FirstDifference {
        let model = Array(decode(generated)), render = Array(decode(rendered))
        var common = 0
        while common < model.count, common < render.count, model[common] == render[common] { common += 1 }
        let modelTokenEnd = decode(Array(generated.prefix(reproduced + 1))).count
        let renderTokenEnd = decode(Array(rendered.prefix(reproduced + 1))).count
        if common == model.count || common >= max(modelTokenEnd, renderTokenEnd) {
            // The same text, split into other tokens.
            if let forcedClose, reproduced + 1 >= forcedClose.lowerBound, reproduced <= forcedClose.upperBound {
                return .forcedCloseNote
            }
            return .tokenisation
        }
        let text = String(model)
        func offset(of marker: String, last: Bool = false, before limit: Int? = nil) -> Int? {
            let scope = limit.map { String(model.prefix($0)) } ?? text
            guard let range = scope.range(of: marker, options: last ? .backwards : []) else { return nil }
            return scope.distance(from: scope.startIndex, to: range.lowerBound)
        }
        let close = offset(of: "</think>")
        var reasoningEnd = close.map { $0 + "</think>".count } ?? model.count
        while reasoningEnd < model.count, model[reasoningEnd].isWhitespace { reasoningEnd += 1 }
        if common <= reasoningEnd {
            if let forcedClose, common >= decode(Array(generated.prefix(forcedClose.lowerBound))).count,
               close.map({ common < $0 }) ?? true {
                return .forcedCloseNote
            }
            let rendersWhitespace = common < render.count ? render[common].isWhitespace : true
            return model[common].isWhitespace || rendersWhitespace ? .reasoningWhitespace : .other
        }
        guard let callStart = offset(of: "<tool_call>", last: true, before: common + 1),
              offset(of: "</tool_call>", last: true, before: common).map({ $0 < callStart }) ?? true
        else { return .other }
        func calls(in characters: [Character]) -> [String] {
            String(characters).components(separatedBy: "<tool_call>").dropFirst().map {
                $0.components(separatedBy: "</tool_call>")[0]
            }
        }
        let ordinal = calls(in: Array(model.prefix(callStart))).count
        let modelCalls = calls(in: model), renderCalls = calls(in: render)
        guard ordinal < modelCalls.count, ordinal < renderCalls.count else { return .other }
        func parameters(_ call: String) -> [String] {
            call.components(separatedBy: "<parameter=").dropFirst().compactMap { $0.split(separator: ">", maxSplits: 1).first.map(String.init) }
        }
        let written = parameters(modelCalls[ordinal]), shown = parameters(renderCalls[ordinal])
        if !written.isEmpty || !shown.isEmpty {
            return written != shown && written.sorted() == shown.sorted() ? .argumentOrder : .argumentValue
        }
        func object(_ call: String) -> NSObject? {
            (try? JSONSerialization.jsonObject(with: Data(call.utf8))) as? NSObject
        }
        guard let writtenObject = object(modelCalls[ordinal]), let shownObject = object(renderCalls[ordinal]) else { return .other }
        return writtenObject.isEqual(shownObject) ? .argumentOrder : .argumentValue
    }
}

struct ContextPassInspection: Codable, Equatable, Sendable, Identifiable {
    enum Cache: String, Codable, Sendable {
        case unavailable, fresh, reused, restored
        var title: LocalizedStringKey {
            switch self {
            case .unavailable: "Cache information unavailable"
            case .fresh: "Fresh context"
            case .reused: "Reused context cache"
            case .restored: "Restored context cache"
            }
        }
    }
    let id: UUID
    var number: Int
    var backend: String
    var blocks: [ContextInspectionBlock] = []
    var promptTokens: Int?
    var reusedTokens: Int?
    var evaluatedTokens: Int?
    /// First differing token against the previous submitted prompt (zero based).
    var cacheBreakAtToken: Int?
    var cacheInvalidationSegment: String?
    var previousTurn: PreviousTurnRerender?
    var generatedTokenReuse: GeneratedTokenReuse?
    /// Set on the pass that follows a `launch_app`: whether its window picture was attached,
    /// as decided at the launch from how the model's cache continues through a picture.
    var launchImage: AppLaunchImageDecision?
    /// Set with `launchImage` when that pass read its whole prompt all the same: why.
    var launchImageFullRead: String?
    /// Set on the first pass after a compaction: the head it reused, what it
    /// read again, and why it read everything when it did.
    var compactionReuse: CompactionPassReuse?
    var wallTime: AgentPassWallTime?
    var prefillSeconds: Double?
    var firstTokenSeconds: Double?
    var decodeSeconds: Double?
    var generationTokens: Int?
    var reasoningBudget: Int?
    /// Whether the Agent pass planned or acted; nil outside that split.
    var reasoningBudgetKind: AgentReasoningBudgetKind?
    /// Token count at the producer’s forced closure; nil means no observed cut.
    var reasoningCutAtToken: Int?
    /// Why the reasoning ended, as seen by the producer that bounds it; nil
    /// when it never closed or nothing was watching.
    var reasoningEnd: AgentReasoningEnd?
    /// One-based producer ordinals of runtime-forced closure text, including
    /// its delimiter and tail. These are output, but not model thinking/answer.
    var injectedTokenStart: Int?
    var injectedTokenCount: Int?
    var injectedTokens: Int?
    var injectedSeconds: Double?
    func isInjectedToken(_ ordinal: Int) -> Bool {
        guard let start = injectedTokenStart, let count = injectedTokenCount else { return false }
        return ordinal >= start && ordinal - start < count
    }
    var reasoningTokens: Int?
    var reasoningSeconds: Double?
    /// Includes visible answers and tool arguments; never inferred from UI chunks.
    var answerTokens: Int?
    var answerSeconds: Double?
    var toolExecutionSeconds: Double?
    var draftedTokens: Int?
    var acceptedTokens: Int?
    var mtpStatus: MTPPassStatus?
    var memoryDecisions: [NativeMLXMemoryPlanner.DecisionReceipt]?
    var omittedMemoryDecisions: Int?
    var cache: Cache = .unavailable
    var prepared = false
    var completed = false
    var omittedHistoryMessages: Int?
    var cachedPrefixNotObserved = false
    var mediaCount = 0
    var tokenBreakdown: ContextTokenBreakdown?
    var contextCapacity: Int?
    var compactionTrigger: Int?

    var sentBytes: Int { blocks.reduce(0) { $0 + $1.sentBytes } }
    var reusedFraction: Double? {
        guard let reusedTokens, let evaluatedTokens, reusedTokens + evaluatedTokens > 0 else { return nil }
        return Double(reusedTokens) / Double(reusedTokens + evaluatedTokens)
    }

    var coldPrefillLine: String? {
        guard cache == .fresh else { return nil }
        return "Cold prefill: firstDifferingToken=\(cacheBreakAtToken.map(String.init) ?? "none") segment=\(cacheInvalidationSegment ?? "cache/unavailable")"
    }
}

struct ContextRunInspection: Codable, Equatable, Sendable {
    let runID: UUID
    let threadID: UUID
    var modelLoadSeconds: Double?
    var passes: [ContextPassInspection] = []
    var omittedPasses = 0
    /// Bounded resident tail; older numeric and detailed receipts are paged.
    var generationMetrics: [GenerationPassMetrics]?
    var evidence: ContextEvidenceManifest?
    var evidenceFailure: Bool?
    enum CodingKeys: String, CodingKey { case runID, threadID, modelLoadSeconds, passes, omittedPasses, generationMetrics, evidence, evidenceFailure }
    static let maximumPasses = 32
}

// Paged evidence contains receipts, never prompt text. SQLite's page cache,
// writer backlog, decoded rows and live tail have independent resident bounds.
struct ContextEvidenceTotals: Codable, Equatable, Sendable {
    var passes = 0
    var counts: [String: Int] = [:]
    var seconds: [String: Double] = [:]
    var known: [String: Int] = [:]
    var exact = true
    mutating func add(_ metric: GenerationPassMetrics, sign: Int = 1) {
        passes += sign
        let values: [(String, Int?)] = [("prompt", metric.promptTokens), ("cached", metric.cachedTokens), ("new", metric.newTokens),
            ("generated", metric.generationTokens), ("reasoning", metric.reasoningTokens), ("answer", metric.answerAndToolTokens),
            ("injected", metric.injectedTokens), ("drafted", metric.draftedTokens), ("accepted", metric.acceptedTokens)]
        for (key, value) in values {
            guard let value else { continue }
            let (delta, overflow) = value.multipliedReportingOverflow(by: sign)
            let (sum, sumOverflow) = counts[key, default: 0].addingReportingOverflow(delta)
            if overflow || sumOverflow { exact = false } else { counts[key] = sum }
            known[key, default: 0] += sign
        }
        for (key, value) in [("prefill", metric.prefillSeconds), ("decode", metric.decodeSeconds), ("reasoning", metric.reasoningSeconds),
                              ("answer", metric.answerAndToolSeconds), ("injected", metric.injectedSeconds), ("tools", metric.toolExecutionSeconds)] {
            guard let value, value.isFinite else { continue }
            let sum = seconds[key, default: 0] + Double(sign) * value
            if sum.isFinite { seconds[key] = sum } else { exact = false }
            known["seconds." + key, default: 0] += sign
        }
    }
}

struct ContextEvidenceReceipt: Codable, Equatable, Sendable {
    var metric: GenerationPassMetrics
    var context: ContextPassInspection?
    init(_ context: ContextPassInspection) { self.context = context; metric = GenerationPassMetrics(context) }
    init(metric: GenerationPassMetrics, context: ContextPassInspection? = nil) {
        self.metric = metric
        var full = context
        if full != nil {
            full?.number = metric.number; full?.promptTokens = metric.promptTokens; full?.reusedTokens = metric.cachedTokens; full?.evaluatedTokens = metric.newTokens
            full?.cacheBreakAtToken = metric.cacheBreakAtToken; full?.cacheInvalidationSegment = metric.cacheInvalidationSegment
            full?.previousTurn = metric.previousTurn; full?.generatedTokenReuse = metric.generatedTokenReuse
            full?.launchImage = metric.launchImage; full?.launchImageFullRead = metric.launchImageFullRead
            full?.compactionReuse = metric.compactionReuse
            full?.wallTime = metric.wallTime; full?.prefillSeconds = metric.prefillSeconds; full?.generationTokens = metric.generationTokens
            full?.reasoningBudget = metric.reasoningBudget; full?.reasoningCutAtToken = metric.reasoningCutAtToken
            full?.reasoningBudgetKind = metric.reasoningBudgetKind; full?.reasoningEnd = metric.reasoningEnd
            full?.injectedTokens = metric.injectedTokens; full?.injectedSeconds = metric.injectedSeconds
            full?.reasoningTokens = metric.reasoningTokens; full?.reasoningSeconds = metric.reasoningSeconds
            full?.answerTokens = metric.answerAndToolTokens; full?.answerSeconds = metric.answerAndToolSeconds
            full?.decodeSeconds = metric.decodeSeconds; full?.toolExecutionSeconds = metric.toolExecutionSeconds
            full?.draftedTokens = metric.draftedTokens; full?.acceptedTokens = metric.acceptedTokens
            full?.mtpStatus = metric.mtpStatus
            full?.memoryDecisions = metric.memoryDecisions; full?.omittedMemoryDecisions = metric.omittedMemoryDecisions; full?.completed = metric.completed
        }
        self.context = full
    }
    mutating func number(_ number: Int) { metric.number = number; context?.number = number }
}

struct ContextEvidenceManifest: Codable, Equatable, Sendable {
    enum Failure: String, Codable, Error { case unavailable, storage, backpressure, erased, corrupt }
    let id: UUID
    let owner: UUID
    var count = 0
    var written = 0
    var totals = ContextEvidenceTotals()
    var failure: Failure?
    func validate() throws {
        let countKeys: Set<String> = ["prompt", "cached", "new", "generated", "reasoning", "answer", "injected", "drafted", "accepted"]
        let timeKeys: Set<String> = ["prefill", "decode", "reasoning", "answer", "injected", "tools"]
        guard count >= 0, count <= Int.max - ContextRunInspection.maximumPasses, written >= 0, written <= count,
              totals.passes == count, Set(totals.counts.keys).isSubset(of: countKeys), Set(totals.seconds.keys).isSubset(of: timeKeys),
              Set(totals.known.keys).isSubset(of: countKeys.union(timeKeys.map { "seconds." + $0 })),
              totals.counts.values.allSatisfy({ $0 >= 0 }), totals.seconds.values.allSatisfy({ $0.isFinite && $0 >= 0 }),
              totals.known.values.allSatisfy({ $0 >= 0 && $0 <= count }) else { throw Failure.corrupt }
    }
}

final class ContextEvidenceArchive: @unchecked Sendable {
    static let pageSize = 32
    static let maximumRowBytes = 512 * 1024
    static let maximumPendingBytes = 8 * 1024 * 1024
    static let maximumPendingRows = 64
    static let ownerKey = CodingUserInfoKey(rawValue: "contextEvidenceOwner")!
    static let directoryKey = CodingUserInfoKey(rawValue: "contextEvidenceDirectory")!
    static var directory: URL? {
        if AppLaunchPolicy.isIsolatedTestHost(environment: ProcessInfo.processInfo.environment) {
            var path = Bundle.main.bundleURL
            while path.path != "/" {
                if path.lastPathComponent == ".local" { return path.appendingPathComponent("context-evidence", isDirectory: true) }
                path.deleteLastPathComponent()
            }
            return nil // no owner-profile or system-temp fallback for a test host
        }
        return FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first?
            .appendingPathComponent(LocalChatStore.directoryName)
            .appendingPathComponent("Diagnostics/ContextEvidence", isDirectory: true)
    }
    private final class Weak { weak var value: ContextEvidenceArchive?; init(_ value: ContextEvidenceArchive) { self.value = value } }
    private final class Registry: @unchecked Sendable {
        let lock = NSLock()
        var archives: [UUID: Weak] = [:]
        var readers: [UUID: ReadLease] = [:]
    }
    private static let state = Registry()
    private final class ReadLease: @unchecked Sendable {
        let id = UUID(), owner: UUID, group = DispatchGroup()
        private let lock = NSLock(); private var cancelled = false
        init(owner: UUID) { self.owner = owner; group.enter() }
        func cancel() { lock.withLock { cancelled = true } }
        func check() throws { if lock.withLock({ cancelled }) { throw CancellationError() }; try Task.checkCancellation() }
    }
    static func withRead<T>(owner: UUID, directory: URL? = nil, _ body: (() throws -> Void) throws -> T) throws -> T {
        let lease = ReadLease(owner: owner)
        state.lock.withLock { state.readers[lease.id] = lease }
        defer { state.lock.withLock { _ = state.readers.removeValue(forKey: lease.id) }; lease.group.leave() }
        try lease.check()
        guard let root = directory ?? Self.directory else { throw ContextEvidenceManifest.Failure.unavailable }
        if FileManager.default.fileExists(atPath: root.path) {
            let folder = Darwin.open(root.path, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)
            guard folder >= 0 else { throw ContextEvidenceManifest.Failure.storage }; defer { Darwin.close(folder) }
            var marker = stat()
            if fstatat(folder, ".erased-" + owner.uuidString.lowercased(), &marker, AT_SYMLINK_NOFOLLOW) == 0 { throw ContextEvidenceManifest.Failure.erased }
            guard errno == ENOENT else { throw ContextEvidenceManifest.Failure.storage }
        }
        let result = try body(lease.check)
        try lease.check(); return result
    }
    private let lock = NSLock(), group = DispatchGroup()
    let owner: UUID
    let root: URL?
    let id: UUID
    private var value: ContextEvidenceManifest
    private var pending: [(ContextEvidenceReceipt, Data)] = []
    private var pendingBytes = 0, running = false, erased = false
    private let beforeWrite: @Sendable () throws -> Void
    init(owner: UUID, directory: URL? = nil, beforeWrite: @escaping @Sendable () throws -> Void = {}) {
        self.owner = owner; root = directory ?? Self.directory; self.beforeWrite = beforeWrite
        id = UUID(); value = .init(id: id, owner: owner)
        Self.state.lock.withLock { Self.state.archives = Self.state.archives.filter { $0.value.value != nil }; Self.state.archives[id] = Weak(self) }
    }
    var manifest: ContextEvidenceManifest { lock.withLock { value } }
    var residentRows: Int { lock.withLock { pending.count } }
    var residentBytes: Int { lock.withLock { pendingBytes } }
    private var file: URL? { root?.appendingPathComponent(id.uuidString.lowercased() + ".sqlite") }

    func append(_ receipt: ContextEvidenceReceipt) {
        let encoded = try? JSONEncoder().encode(receipt)
        let start = lock.withLock { () -> Bool in
            guard !erased else { return false }
            value.count += 1; value.totals.add(receipt.metric)
            guard value.failure == nil else { return false }
            guard let encoded, encoded.count <= Self.maximumRowBytes else { value.failure = .corrupt; pending.removeAll(); pendingBytes = 0; return false }
            guard pending.count < Self.maximumPendingRows, encoded.count <= Self.maximumPendingBytes - pendingBytes else {
                value.failure = .backpressure; pending.removeAll(); pendingBytes = 0; return false
            }
            pending.append((receipt, encoded)); pendingBytes += encoded.count
            guard !running else { return false }
            running = true; group.enter(); return true
        }
        if start { DispatchQueue.global(qos: .utility).async { self.drain() } }
    }
    private func drain() {
        defer { group.leave() }
        while true {
            let batch = lock.withLock { () -> [(ContextEvidenceReceipt, Data)] in
                guard !erased, value.failure == nil, !pending.isEmpty else { running = false; return [] }
                let batch = Array(pending.prefix(8)); pending.removeFirst(batch.count); pendingBytes -= batch.reduce(0) { $0 + $1.1.count }; return batch
            }
            guard !batch.isEmpty else { return }
            do {
                try beforeWrite()
                guard !lock.withLock({ erased }) else { continue }
                try withDatabase(write: true) { db in
                    try Self.sql(db, "BEGIN IMMEDIATE")
                    do { for (receipt, data) in batch { try Self.insert(db, receipt: receipt, data: data) }; try Self.sql(db, "COMMIT") }
                    catch { try? Self.sql(db, "ROLLBACK"); throw error }
                }
                lock.withLock { if !erased, value.failure == nil { value.written += batch.count } }
            } catch {
                lock.withLock { if !erased { value.failure = .storage }; pending.removeAll(); pendingBytes = 0; running = false }
                return
            }
        }
    }
    func flush() async { await withCheckedContinuation { continuation in group.notify(queue: .global(qos: .utility)) { continuation.resume() } } }

    private static func sql(_ db: OpaquePointer, _ query: String) throws {
        guard sqlite3_exec(db, query, nil, nil, nil) == SQLITE_OK else { throw ContextEvidenceManifest.Failure.storage }
    }
    private static func prepare(_ db: OpaquePointer, _ query: String) throws -> OpaquePointer {
        var statement: OpaquePointer?
        guard sqlite3_prepare_v2(db, query, -1, &statement, nil) == SQLITE_OK, let statement else { throw ContextEvidenceManifest.Failure.storage }
        return statement
    }
    private static func text(_ value: String, _ statement: OpaquePointer, _ index: Int32) throws {
        guard sqlite3_bind_text(statement, index, value, -1, unsafeBitCast(-1, to: sqlite3_destructor_type.self)) == SQLITE_OK else { throw ContextEvidenceManifest.Failure.storage }
    }
    @discardableResult
    private static func insert(_ db: OpaquePointer, receipt: ContextEvidenceReceipt, data: Data) throws -> ContextEvidenceReceipt? {
        let lookup = try prepare(db, "SELECT payload FROM receipts WHERE id=?1"); defer { sqlite3_finalize(lookup) }
        try text(receipt.metric.id.uuidString, lookup, 1)
        let step = sqlite3_step(lookup)
        var previous: ContextEvidenceReceipt?
        if step == SQLITE_ROW {
            let count = Int(sqlite3_column_bytes(lookup, 0))
            guard count > 0, count <= maximumRowBytes, let pointer = sqlite3_column_blob(lookup, 0) else { throw ContextEvidenceManifest.Failure.corrupt }
            previous = try JSONDecoder().decode(ContextEvidenceReceipt.self, from: Data(bytes: pointer, count: count))
        } else if step != SQLITE_DONE { throw ContextEvidenceManifest.Failure.storage }
        var receipt = ContextEvidenceReceipt(metric: receipt.metric, context: receipt.context ?? previous?.context)
        if let previous { receipt.number(previous.metric.number) }
        let data = previous == nil ? data : try JSONEncoder().encode(receipt)
        guard data.count <= maximumRowBytes else { throw ContextEvidenceManifest.Failure.corrupt }
        let statement = try prepare(db, "INSERT INTO receipts(id,payload) VALUES(?1,?2) ON CONFLICT(id) DO UPDATE SET payload=excluded.payload")
        defer { sqlite3_finalize(statement) }
        try text(receipt.metric.id.uuidString, statement, 1)
        let code = data.withUnsafeBytes { sqlite3_bind_blob(statement, 2, $0.baseAddress, Int32(data.count), unsafeBitCast(-1, to: sqlite3_destructor_type.self)) }
        guard code == SQLITE_OK, sqlite3_step(statement) == SQLITE_DONE else { throw ContextEvidenceManifest.Failure.storage }
        return previous
    }
    func contains(_ id: UUID) throws -> Bool {
        guard let file, FileManager.default.fileExists(atPath: file.path) else { return false }
        return try withDatabase(write: false) { db in
            let statement = try Self.prepare(db, "SELECT 1 FROM receipts WHERE id=?1"); defer { sqlite3_finalize(statement) }
            try Self.text(id.uuidString, statement, 1)
            let code = sqlite3_step(statement)
            guard code == SQLITE_ROW || code == SQLITE_DONE else { throw ContextEvidenceManifest.Failure.storage }
            return code == SQLITE_ROW
        }
    }
    private func withDatabase<T>(write: Bool, _ body: (OpaquePointer) throws -> T) throws -> T {
        guard let root, let file else { throw ContextEvidenceManifest.Failure.unavailable }
        return try Self.database(id: id, owner: owner, root: root, file: file, write: write, body)
    }
    private static func database<T>(id: UUID, owner: UUID?, root: URL, file: URL, write: Bool, _ body: (OpaquePointer) throws -> T) throws -> T {
        if write { try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700]) }
        let descriptor = Darwin.open(root.path, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)
        guard descriptor >= 0 else { throw ContextEvidenceManifest.Failure.storage }; defer { Darwin.close(descriptor) }
        var status = stat()
        guard fstat(descriptor, &status) == 0, status.st_uid == getuid(), status.st_mode & 0o077 == 0 else { throw ContextEvidenceManifest.Failure.storage }
        if write {
            if let owner {
                var marker = stat()
                if fstatat(descriptor, ".erased-" + owner.uuidString.lowercased(), &marker, AT_SYMLINK_NOFOLLOW) == 0 { throw ContextEvidenceManifest.Failure.erased }
                guard errno == ENOENT else { throw ContextEvidenceManifest.Failure.storage }
            }
        }
        var connection: OpaquePointer?
        let flags = (write ? SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE : SQLITE_OPEN_READONLY) | SQLITE_OPEN_NOFOLLOW | SQLITE_OPEN_FULLMUTEX
        guard sqlite3_open_v2(file.path, &connection, flags, nil) == SQLITE_OK, let db = connection else {
            if let connection { sqlite3_close(connection) }; throw ContextEvidenceManifest.Failure.storage
        }
        defer { sqlite3_close(db) }
        sqlite3_busy_timeout(db, 1000); sqlite3_limit(db, SQLITE_LIMIT_LENGTH, Int32(maximumRowBytes + 1024))
        try sql(db, "PRAGMA trusted_schema=OFF; PRAGMA cache_size=-2048; PRAGMA mmap_size=0")
        if write {
            guard chmod(file.path, 0o600) == 0 else { throw ContextEvidenceManifest.Failure.storage }
            try sql(db, "PRAGMA journal_mode=DELETE; PRAGMA synchronous=FULL; PRAGMA secure_delete=ON")
            try sql(db, "CREATE TABLE IF NOT EXISTS metadata(id TEXT PRIMARY KEY, owner TEXT NOT NULL); CREATE TABLE IF NOT EXISTS receipts(sequence INTEGER PRIMARY KEY, id TEXT UNIQUE NOT NULL,payload BLOB NOT NULL)")
            let statement = try prepare(db, "INSERT OR IGNORE INTO metadata(id,owner) VALUES(?1,?2)"); defer { sqlite3_finalize(statement) }
            guard let owner else { throw ContextEvidenceManifest.Failure.corrupt }
            try text(id.uuidString, statement, 1); try text(owner.uuidString, statement, 2)
            guard sqlite3_step(statement) == SQLITE_DONE else { throw ContextEvidenceManifest.Failure.storage }
        }
        let statement = try prepare(db, "SELECT id,owner FROM metadata"); defer { sqlite3_finalize(statement) }
        guard sqlite3_step(statement) == SQLITE_ROW, let rawID = sqlite3_column_text(statement, 0),
              String(cString: rawID) == id.uuidString, let rawOwner = sqlite3_column_text(statement, 1),
              owner == nil || String(cString: rawOwner) == owner?.uuidString,
              sqlite3_step(statement) == SQLITE_DONE else { throw ContextEvidenceManifest.Failure.corrupt }
        return try body(db)
    }

    static func page(_ manifest: ContextEvidenceManifest, offset: Int, directory: URL? = nil, beforeRead: (@Sendable () throws -> Void)? = nil) throws -> [ContextEvidenceReceipt] {
        guard manifest.failure == nil else { throw manifest.failure! }
        try manifest.validate()
        guard manifest.count >= 0, manifest.count <= Int.max - pageSize, manifest.written >= 0, manifest.written <= manifest.count else { throw ContextEvidenceManifest.Failure.corrupt }
        guard offset >= 0, offset < manifest.count else { return [] }
        guard let root = directory ?? Self.directory else { throw ContextEvidenceManifest.Failure.unavailable }
        let file = root.appendingPathComponent(manifest.id.uuidString.lowercased() + ".sqlite")
        let count = min(pageSize, manifest.count - offset)
        return try withRead(owner: manifest.owner, directory: directory) { check in
            try beforeRead?(); try check()
            return try database(id: manifest.id, owner: manifest.owner, root: root, file: file, write: false) { db in
            let statement = try prepare(db, "SELECT payload FROM receipts ORDER BY sequence LIMIT ?1 OFFSET ?2"); defer { sqlite3_finalize(statement) }
            sqlite3_bind_int64(statement, 1, Int64(count)); sqlite3_bind_int64(statement, 2, Int64(offset))
            var rows: [ContextEvidenceReceipt] = []
            var step = sqlite3_step(statement)
            while step == SQLITE_ROW {
                try check()
                let bytes = Int(sqlite3_column_bytes(statement, 0))
                guard bytes > 0, bytes <= maximumRowBytes, let pointer = sqlite3_column_blob(statement, 0) else { throw ContextEvidenceManifest.Failure.corrupt }
                let receipt = try JSONDecoder().decode(ContextEvidenceReceipt.self, from: Data(bytes: pointer, count: bytes))
                guard receipt.context == nil || (receipt.context?.id == receipt.metric.id && GenerationPassMetrics(receipt.context!) == receipt.metric) else { throw ContextEvidenceManifest.Failure.corrupt }
                rows.append(receipt); step = sqlite3_step(statement)
            }
            guard step == SQLITE_DONE, rows.count == count else { throw ContextEvidenceManifest.Failure.corrupt }
            return rows
        }
        }
    }
    static func receipt(_ manifest: ContextEvidenceManifest, id: UUID, directory: URL? = nil) throws -> ContextEvidenceReceipt? {
        try manifest.validate()
        guard manifest.failure == nil, let root = directory ?? Self.directory else { throw ContextEvidenceManifest.Failure.unavailable }
        return try withRead(owner: manifest.owner, directory: directory) { check in
            try database(id: manifest.id, owner: manifest.owner, root: root,
                file: root.appendingPathComponent(manifest.id.uuidString.lowercased() + ".sqlite"), write: false) { db in
                let statement = try prepare(db, "SELECT payload FROM receipts WHERE id=?1"); defer { sqlite3_finalize(statement) }
                try text(id.uuidString, statement, 1); try check()
                let step = sqlite3_step(statement)
                if step == SQLITE_DONE { return nil }
                guard step == SQLITE_ROW else { throw ContextEvidenceManifest.Failure.storage }
                let count = Int(sqlite3_column_bytes(statement, 0))
                guard count > 0, count <= maximumRowBytes, let pointer = sqlite3_column_blob(statement, 0) else { throw ContextEvidenceManifest.Failure.corrupt }
                let receipt = try JSONDecoder().decode(ContextEvidenceReceipt.self, from: Data(bytes: pointer, count: count))
                guard receipt.metric.id == id, receipt.context == nil || GenerationPassMetrics(receipt.context!) == receipt.metric,
                      sqlite3_step(statement) == SQLITE_DONE else { throw ContextEvidenceManifest.Failure.corrupt }
                return receipt
            }
        }
    }
    static func readPage(_ manifest: ContextEvidenceManifest, offset: Int, directory: URL? = nil,
                         beforeRead: (@Sendable () throws -> Void)? = nil) async throws -> [ContextEvidenceReceipt] {
        let active = state.lock.withLock { state.archives[manifest.id]?.value }
        await active?.flush()
        let worker = Task.detached(priority: .utility) { try page(manifest, offset: offset, directory: directory, beforeRead: beforeRead) }
        let result = try await withTaskCancellationHandler { try await worker.value } onCancel: { worker.cancel() }
        try Task.checkCancellation()
        return result
    }

    // Decoder/Resume builders run on utility workers and backpressure directly,
    // without an unbounded migration array or an asynchronous write backlog.
    func appendSynchronously(_ receipts: [ContextEvidenceReceipt]) throws {
        guard receipts.count <= Self.pageSize else { throw ContextEvidenceManifest.Failure.corrupt }
        try lock.withLock { guard !erased else { throw ContextEvidenceManifest.Failure.erased }; group.enter() }
        defer { group.leave() }
        var updated = manifest
        try withDatabase(write: true) { db in
            try Self.sql(db, "BEGIN IMMEDIATE")
            do {
                for receipt in receipts {
                    let data = try JSONEncoder().encode(receipt)
                    if let previous = try Self.insert(db, receipt: receipt, data: data) { updated.totals.add(previous.metric, sign: -1) }
                    else { updated.count += 1; updated.written += 1 }
                    updated.totals.add(receipt.metric)
                }
                try Self.sql(db, "COMMIT")
            } catch { try? Self.sql(db, "ROLLBACK"); throw error }
        }
        lock.withLock { value = updated }
    }
    func erase() throws {
        lock.withLock { erased = true; value.failure = .erased; pending.removeAll(); pendingBytes = 0 }
        group.wait()
        if let file, FileManager.default.fileExists(atPath: file.path) { try FileManager.default.removeItem(at: file) }
        if let file { for suffix in ["-journal", "-wal", "-shm"] { let path = file.path + suffix; if FileManager.default.fileExists(atPath: path) { try FileManager.default.removeItem(atPath: path) } } }
    }
    static func erase(owners: Set<UUID>, directory: URL? = nil, exports: URL? = nil) throws {
        guard !owners.isEmpty else { return }
        guard let root = directory ?? Self.directory else { throw ContextEvidenceManifest.Failure.unavailable }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
        let folder = Darwin.open(root.path, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)
        guard folder >= 0 else { throw ContextEvidenceManifest.Failure.storage }; defer { Darwin.close(folder) }
        var status = stat()
        guard fstat(folder, &status) == 0, status.st_uid == getuid(), status.st_mode & 0o077 == 0 else { throw ContextEvidenceManifest.Failure.storage }
        for owner in owners {
            let marker = openat(folder, ".erased-" + owner.uuidString.lowercased(), O_WRONLY | O_CREAT | O_NOFOLLOW | O_CLOEXEC, 0o600)
            guard marker >= 0 else { throw ContextEvidenceManifest.Failure.storage }; Darwin.close(marker)
        }
        let reading = state.lock.withLock { state.readers.values.filter { owners.contains($0.owner) } }
        for lease in reading { lease.cancel() }
        let active = state.lock.withLock { state.archives.values.compactMap(\.value).filter { owners.contains($0.owner) } }
        for lease in reading { lease.group.wait() }
        for archive in active { try archive.erase() }
        guard let files = FileManager.default.enumerator(at: root, includingPropertiesForKeys: [.isRegularFileKey], options: [.skipsHiddenFiles, .skipsSubdirectoryDescendants]) else { throw ContextEvidenceManifest.Failure.storage }
        for case let file as URL in files where file.pathExtension == "sqlite" {
            guard let id = UUID(uuidString: file.deletingPathExtension().lastPathComponent) else { continue }
            let selected = try database(id: id, owner: nil, root: root, file: file, write: false) { db -> Bool in
                let statement = try prepare(db, "SELECT owner FROM metadata"); defer { sqlite3_finalize(statement) }
                guard sqlite3_step(statement) == SQLITE_ROW, let text = sqlite3_column_text(statement, 0), let owner = UUID(uuidString: String(cString: text)) else { throw ContextEvidenceManifest.Failure.corrupt }
                return owners.contains(owner)
            }
            if selected { try FileManager.default.removeItem(at: file) }
        }
        try GenerationMetricsDiagnostics.eraseManaged(owners: owners, directory: exports)
        try AgentPassLog.erase(owners: owners, directory: exports.map {
            $0.deletingLastPathComponent().appendingPathComponent("Passes", isDirectory: true) })
    }
}

/// Bounded migration/Resume builder. It is called only on utility workers.
/// Spill pages are transactions; a failed build never replaces saved evidence.
private final class ContextEvidenceBuilder {
    let archive: ContextEvidenceArchive
    private(set) var tail: [ContextEvidenceReceipt] = []
    private var spill: [ContextEvidenceReceipt] = []
    private let tailLimit: Int
    private let renumber: Bool
    init(owner: UUID, directory: URL? = nil, tailLimit: Int = ContextRunInspection.maximumPasses, renumber: Bool = false) {
        archive = ContextEvidenceArchive(owner: owner, directory: directory); self.tailLimit = max(1, min(ContextRunInspection.maximumPasses, tailLimit)); self.renumber = renumber
    }
    func append(_ input: ContextEvidenceReceipt) throws {
        var receipt = input
        if let index = tail.firstIndex(where: { $0.metric.id == receipt.metric.id }) {
            var replacement = ContextEvidenceReceipt(metric: receipt.metric, context: receipt.context ?? tail[index].context)
            replacement.number(tail[index].metric.number); tail[index] = replacement; return
        }
        if let index = spill.firstIndex(where: { $0.metric.id == receipt.metric.id }) {
            var replacement = ContextEvidenceReceipt(metric: receipt.metric, context: receipt.context ?? spill[index].context)
            replacement.number(spill[index].metric.number); spill[index] = replacement; return
        }
        if try archive.contains(receipt.metric.id) { try archive.appendSynchronously([receipt]); return }
        if renumber { receipt.number(archive.manifest.count + spill.count + tail.count + 1) }
        tail.append(receipt)
        if tail.count > tailLimit { spill.append(tail.removeFirst()) }
        if spill.count == ContextEvidenceArchive.pageSize { try archive.appendSynchronously(spill); spill.removeAll(keepingCapacity: true) }
    }
    func finish() throws -> ContextEvidenceManifest? {
        if !spill.isEmpty { try archive.appendSynchronously(spill); spill.removeAll() }
        let result = archive.manifest
        return result.count == 0 ? nil : result
    }
}

extension ContextRunInspection {
    init(from decoder: Swift.Decoder) throws {
        let values = try decoder.container(keyedBy: CodingKeys.self)
        self.init(runID: try values.decode(UUID.self, forKey: .runID), threadID: try values.decode(UUID.self, forKey: .threadID))
        modelLoadSeconds = try values.decodeIfPresent(Double.self, forKey: .modelLoadSeconds)
        omittedPasses = try values.decodeIfPresent(Int.self, forKey: .omittedPasses) ?? 0
        evidence = try values.decodeIfPresent(ContextEvidenceManifest.self, forKey: .evidence)
        evidenceFailure = try values.decodeIfPresent(Bool.self, forKey: .evidenceFailure)
        try evidence?.validate()
        if let owner = decoder.userInfo[ContextEvidenceArchive.ownerKey] as? UUID, owner != threadID { throw ContextEvidenceManifest.Failure.corrupt }
        guard omittedPasses >= 0, evidence == nil || (evidence!.owner == threadID && evidence!.count >= 0 && evidence!.count <= Int.max - Self.maximumPasses && evidence!.written <= evidence!.count && evidence!.written >= 0) else { throw ContextEvidenceManifest.Failure.corrupt }
        var detailed = try values.nestedUnkeyedContainer(forKey: .passes)
        while !detailed.isAtEnd {
            guard passes.count < Self.maximumPasses else { throw ContextEvidenceManifest.Failure.corrupt }
            passes.append(try detailed.decode(ContextPassInspection.self))
        }
        guard omittedPasses <= Int.max - passes.count else { throw ContextEvidenceManifest.Failure.corrupt }
        if values.contains(.generationMetrics), try !values.decodeNil(forKey: .generationMetrics) {
            var metrics = try values.nestedUnkeyedContainer(forKey: .generationMetrics)
            if evidence != nil {
                generationMetrics = []
                while !metrics.isAtEnd {
                    guard generationMetrics!.count < Self.maximumPasses else { throw ContextEvidenceManifest.Failure.corrupt }
                    generationMetrics!.append(try metrics.decode(GenerationPassMetrics.self))
                }
            } else {
                let builder = ContextEvidenceBuilder(owner: decoder.userInfo[ContextEvidenceArchive.ownerKey] as? UUID ?? threadID,
                    directory: decoder.userInfo[ContextEvidenceArchive.directoryKey] as? URL)
                var completed = false
                defer { if !completed { try? builder.archive.erase() } }
                while !metrics.isAtEnd {
                    try Task.checkCancellation()
                    let metric = try metrics.decode(GenerationPassMetrics.self)
                    try builder.append(.init(metric: metric, context: passes.first { $0.id == metric.id }))
                }
                evidence = try builder.finish(); generationMetrics = builder.tail.map(\.metric)
                try evidence?.validate(); completed = true
            }
        }
    }
}

/// The processor and native worker can report off MainActor. No callback into
/// UI or persistence runs under this lock, and no diagnostic controls inference.
final class ContextInspectionRecorder: @unchecked Sendable {
    let runID: UUID
    let threadID: UUID
    private let lock = NSLock()
    private var changeObserver: (@Sendable () -> Void)?
    private var value: ContextRunInspection
    let evidenceArchive: ContextEvidenceArchive
    private var attributions: [ContextInputAttribution] = []
    private var historyOmissions: Int?
    private var started: [UUID: ContinuousClock.Instant] = [:]
    private var wallClocks: [UUID: AgentPassWallClock] = [:]
    private var captureVersions: [UUID: UInt64] = [:]
    #if DEBUG
    var captureWorkForTesting: (@Sendable () -> Void)?
    #endif
    private var tokenInputs: [UUID: [ContextTokenSnippet]] = [:]
    private var measurementTasks: [UUID: (ticket: UUID, task: Task<Void, Never>?, cancelled: Bool)] = [:]
    private var diagnosticsClosed = false
    private var cancelledMeasurementPasses: Set<UUID> = []
    private var readyMeasurements: Set<UUID> = []
    private var pendingMeasurements: [UUID: @Sendable () async -> ContextTokenBreakdown?] = [:]
    private var workerMeasurements: Set<UUID> = []
    private var measuredPasses: Set<UUID> = []
    private var nextCompactionTrigger: Int?

    init(runID: UUID, threadID: UUID, modelLoadSeconds: Double? = nil, evidenceDirectory: URL? = nil,
         evidenceBeforeWrite: @escaping @Sendable () throws -> Void = {}) {
        evidenceArchive = ContextEvidenceArchive(owner: threadID, directory: evidenceDirectory, beforeWrite: evidenceBeforeWrite)
        self.runID = runID; self.threadID = threadID
        value = .init(runID: runID, threadID: threadID, modelLoadSeconds: modelLoadSeconds)
    }

    func setChangeObserver(_ observer: (@Sendable () -> Void)?) { lock.withLock { changeObserver = observer } }
    private func notifyChanged() { lock.withLock { changeObserver }?() }

    var snapshot: ContextRunInspection { lock.withLock {
        syncWallClocksLocked()
        var snapshot = value
        let archive = evidenceArchive.manifest
        if archive.count > 0 || archive.failure != nil { snapshot.evidence = archive }
        return snapshot
    } }

    private func syncWallClocksLocked() {
        for index in value.passes.indices {
            guard let clock = wallClocks[value.passes[index].id] else { continue }
            value.passes[index].wallTime = clock.snapshot()
            syncMetricsLocked(value.passes[index])
        }
    }

    func attribute(_ blocks: [ContextInputAttribution], omittedHistoryMessages: Int? = nil) {
        lock.withLock {
            guard !diagnosticsClosed else { return }
            for block in blocks where !block.text.isEmpty {
                attributions.removeAll { $0.text == block.text && $0.role == block.role && $0.tokenCategory == block.tokenCategory }
                attributions.append(block)
            }
            // Active prompts are already bounded. Limit retained attribution
            // hints too; an evicted hint becomes unknown, never trusted.
            if attributions.count > 256 { attributions.removeFirst(attributions.count - 256) }
            var bytes = attributions.reduce(0) { $0 + $1.text.utf8.count }
            while bytes > 2 * 1_024 * 1_024, !attributions.isEmpty {
                bytes -= attributions.removeFirst().text.utf8.count
            }
            if let omittedHistoryMessages { historyOmissions = max(0, omittedHistoryMessages) }
        }
    }

    func begin(backend: String, cache: ContextPassInspection.Cache = .unavailable,
               cachedPrefixNotObserved: Bool = false) -> UUID {
        var evictedMeasurement: Task<Void, Never>?
        let id = lock.withLock {
            let id = UUID()
            var pass = ContextPassInspection(id: id, number: value.omittedPasses + value.passes.count + 1, backend: backend)
            pass.cache = cache
            pass.compactionTrigger = nextCompactionTrigger
            pass.cachedPrefixNotObserved = cachedPrefixNotObserved
            pass.omittedHistoryMessages = historyOmissions
            // A newly dispatched pass has produced exactly zero tokens. Keep
            // legacy/unknown backends unknown, but do not display blanks for
            // a measured backend while its prompt is still being processed.
            if ["MLX", "External MLX", "GGUF"].contains(backend) {
                pass.generationTokens = 0
                pass.reasoningTokens = 0; pass.answerTokens = 0
                pass.reasoningSeconds = 0; pass.answerSeconds = 0
                pass.decodeSeconds = 0
            }
            syncWallClocksLocked()
            if value.passes.count == ContextRunInspection.maximumPasses {
                let receipt = value.passes.removeFirst()
                let removed = receipt.id
                evidenceArchive.append(.init(receipt))
                value.generationMetrics?.removeAll { $0.id == removed }
                started.removeValue(forKey: removed)
                wallClocks.removeValue(forKey: removed)
                tokenInputs.removeValue(forKey: removed)
                captureVersions.removeValue(forKey: removed)
                evictedMeasurement = measurementTasks[removed]?.task
                measurementTasks[removed]?.cancelled = true
                pendingMeasurements.removeValue(forKey: removed)
                readyMeasurements.remove(removed); workerMeasurements.remove(removed)
                cancelledMeasurementPasses.remove(removed)
                measuredPasses.remove(removed)
                value.omittedPasses += 1
            }
            if let clock = AgentPassTimingScope.current?.clock {
                wallClocks[id] = clock
                pass.wallTime = clock.snapshot()
            }
            value.passes.append(pass)
            if value.generationMetrics == nil { value.generationMetrics = [] }
            value.generationMetrics?.append(GenerationPassMetrics(pass))
            started[id] = .now
            return id
        }
        evictedMeasurement?.cancel()
        notifyChanged()
        return id
    }

    func update(_ id: UUID, _ body: (inout ContextPassInspection) -> Void) {
        let change = lock.withLock { () -> (Bool, Bool) in
            guard let index = value.passes.firstIndex(where: { $0.id == id }) else { return (false, false) }
            let before = value.passes[index]
            body(&value.passes[index])
            if diagnosticsClosed || cancelledMeasurementPasses.contains(id) { value.passes[index].tokenBreakdown = before.tokenBreakdown }
            let after = value.passes[index]
            syncMetricsLocked(after)
            // Structural events invalidate context panels. Per-token counters
            // already have the engine's observed speed sample; they never queue
            // another main-actor task for each diagnostic token increment.
            let changed = before.completed != after.completed || before.prepared != after.prepared
                || before.tokenBreakdown != after.tokenBreakdown || before.promptTokens != after.promptTokens
                || before.reusedTokens != after.reusedTokens || before.evaluatedTokens != after.evaluatedTokens
                || before.contextCapacity != after.contextCapacity || before.compactionTrigger != after.compactionTrigger
                || before.cache != after.cache || before.prefillSeconds != after.prefillSeconds || before.toolExecutionSeconds != after.toolExecutionSeconds
            return (!before.completed && after.completed, changed)
        }
        if change.1 { notifyChanged() }
        if change.0 { startMeasurement(id) }
    }

    /// Memory receipts remain numeric, pass-bound diagnostics even after the
    /// ordinary execution trace or detailed context blocks have aged out.
    func recordWallTime(_ timing: AgentPassWallTime, passID: UUID?) {
        guard let passID else { return }
        let changed = lock.withLock { () -> Bool in
            guard wallClocks[passID]?.id == timing.intervalID else { return false }
            wallClocks.removeValue(forKey: passID)
            if let index = value.passes.firstIndex(where: { $0.id == passID }) {
                value.passes[index].wallTime = timing
                syncMetricsLocked(value.passes[index])
                return true
            }
            return false
        }
        if changed { notifyChanged() }
    }

    /// Ends the run clock's interval at `passID` when that pass holds it, so a
    /// pass that precedes another in the same run (a chat compaction summary)
    /// keeps only its own seconds and the following pass starts a new interval.
    func finishWallInterval(_ timing: AgentPassTiming, passID: UUID?) {
        guard let passID, lock.withLock({ wallClocks[passID] === timing.clock }) else { return }
        recordWallTime(timing.advance(), passID: passID)
    }

    func recordMemoryDecision(_ id: UUID, _ receipt: NativeMLXMemoryPlanner.DecisionReceipt) {
        let stages: Set<String> = ["admission", "prefill", "decode", "conversion", "recheck", "waiting", "resumed", "serialization", "reserveExhausted"]
        let actions: Set<String> = ["rechecked", "waiting", "reclaimed", "quantized", "checkpointSaved", "checkpointRetained"]
        let safe = NativeMLXMemoryPlanner.DecisionReceipt(
            stage: stages.contains(receipt.stage) ? receipt.stage : "unknown",
            pendingTokens: receipt.pendingTokens, cacheTokens: receipt.cacheTokens,
            effectiveKVBits: receipt.effectiveKVBits, snapshot: receipt.snapshot,
            demand: receipt.demand, decision: receipt.decision,
            recoveryActions: receipt.recoveryActions.filter(actions.contains))
        update(id) { pass in
            var decisions = pass.memoryDecisions ?? []
            if pass.omittedMemoryDecisions == nil { pass.omittedMemoryDecisions = 0 }
            if decisions.count >= 128 {
                let removed = decisions.count - 127
                decisions.removeFirst(removed)
                pass.omittedMemoryDecisions = min(Int.max - removed, pass.omittedMemoryDecisions ?? 0) + removed
            }
            decisions.append(safe)
            pass.memoryDecisions = decisions
        }
    }

    private func syncMetricsLocked(_ pass: ContextPassInspection) {
        guard let index = value.generationMetrics?.firstIndex(where: { $0.id == pass.id }) else { return }
        value.generationMetrics?[index] = GenerationPassMetrics(pass)
    }

    func recordToken(_ id: UUID, reasoning: Bool, seconds: Double) {
        guard seconds.isFinite, seconds >= 0 else { return }
        update(id) {
            $0.generationTokens = ($0.generationTokens ?? 0) + 1
            if $0.isInjectedToken($0.generationTokens ?? 0) {
                $0.injectedTokens = ($0.injectedTokens ?? 0) + 1
                $0.injectedSeconds = ($0.injectedSeconds ?? 0) + seconds
                $0.decodeSeconds = ($0.decodeSeconds ?? 0) + seconds
                return
            }
            $0.reasoningTokens = ($0.reasoningTokens ?? 0) + (reasoning ? 1 : 0)
            $0.answerTokens = ($0.answerTokens ?? 0) + (reasoning ? 0 : 1)
            $0.reasoningSeconds = ($0.reasoningSeconds ?? 0) + (reasoning ? seconds : 0)
            $0.answerSeconds = ($0.answerSeconds ?? 0) + (reasoning ? 0 : seconds)
            $0.decodeSeconds = ($0.decodeSeconds ?? 0) + seconds
        }
    }

    func discardToken(_ id: UUID, reasoning: Bool, seconds: Double) {
        update(id) {
            let injected = $0.isInjectedToken($0.generationTokens ?? 0)
            $0.generationTokens = $0.generationTokens.map { max(0, $0 - 1) }
            $0.decodeSeconds = $0.decodeSeconds.map { max(0, $0 - seconds) }
            if injected {
                $0.injectedTokens = $0.injectedTokens.map { max(0, $0 - 1) }
                $0.injectedSeconds = $0.injectedSeconds.map { max(0, $0 - seconds) }
            } else if reasoning {
                $0.reasoningTokens = $0.reasoningTokens.map { max(0, $0 - 1) }
                $0.reasoningSeconds = $0.reasoningSeconds.map { max(0, $0 - seconds) }
            } else {
                $0.answerTokens = $0.answerTokens.map { max(0, $0 - 1) }
                $0.answerSeconds = $0.answerSeconds.map { max(0, $0 - seconds) }
            }
        }
    }

    /// GGUF evaluates the sampled token after publishing its receipt.
    func recordDecodeTime(_ id: UUID, reasoning: Bool, seconds: Double) {
        guard seconds.isFinite, seconds >= 0 else { return }
        update(id) {
            if $0.isInjectedToken($0.generationTokens ?? 0) { $0.injectedSeconds = ($0.injectedSeconds ?? 0) + seconds }
            else if reasoning { $0.reasoningSeconds = ($0.reasoningSeconds ?? 0) + seconds }
            else { $0.answerSeconds = ($0.answerSeconds ?? 0) + seconds }
            $0.decodeSeconds = ($0.decodeSeconds ?? 0) + seconds
        }
    }

    func recordToolExecution(seconds: Double, passID: UUID?) {
        guard seconds.isFinite, seconds >= 0, let passID else { return }
        update(passID) { $0.toolExecutionSeconds = ($0.toolExecutionSeconds ?? 0) + seconds }
    }

    /// A single COW pass receipt, polled by the AppKit progress label. This
    /// never scans the transcript or publishes an observable revision.
    var livePass: (pass: ContextPassInspection, elapsed: TimeInterval)? {
        lock.withLock {
            guard let pass = value.passes.last, let start = started[pass.id] else { return nil }
            return (pass, Self.seconds(start.duration(to: .now)))
        }
    }

    var currentPassID: UUID? { lock.withLock { value.passes.last?.id } }

    func firstOutput(_ id: UUID) {
        let changed = lock.withLock { () -> Bool in
            guard let index = value.passes.firstIndex(where: { $0.id == id }),
                  value.passes[index].firstTokenSeconds == nil, let start = started[id] else { return false }
            value.passes[index].firstTokenSeconds = Self.seconds(start.duration(to: .now))
            return true
        }
        if changed { notifyChanged() }
    }

    static func seconds(_ duration: Duration) -> Double {
        Double(duration.components.seconds) + Double(duration.components.attoseconds) / 1e18
    }

    static func digest(_ text: String) -> String {
        SHA256.hash(data: Data(text.utf8)).map { String(format: "%02x", $0) }.joined()
    }

    /// Private diagnostic rows retain argument values separately from template
    /// envelopes. The renderer may spell a value as literal XML or escaped JSON.
    static func argumentRows(_ calls: [ToolCall]) -> [(role: String, text: String)] {
        let encoder = JSONEncoder(); encoder.outputFormatting = [.withoutEscapingSlashes]
        return calls.flatMap { call in
            // An empty ordinary row separates batched calls without inventing
            // input bytes, even when both calls use the same argument values.
            [("assistant", "")] + call.function.arguments.keys.sorted().compactMap { key in
                guard let value = call.function.arguments[key], let data = try? encoder.encode(value),
                      let text = String(data: data, encoding: .utf8) else { return nil }
                return ("assistant_tool_arguments", text)
            }
        }
    }

    static func captureRows(_ messages: [Message]) -> [(role: String, text: String)] {
        messages.flatMap { message in
            let role = message["role"] as? String ?? "unknown"
            let content = message["content"] as? String
                ?? (message["content"] as? [[String: any Sendable]])?.compactMap { $0["text"] as? String }.joined(separator: "\n") ?? ""
            var rows = [(role, content)]
            if role == "tool", let id = message["tool_call_id"] as? String,
               let data = try? JSONSerialization.data(withJSONObject: ["tool_call_id": id], options: [.sortedKeys]),
               let text = String(data: data, encoding: .utf8) { rows.append((role, text)) }
            if role == "assistant", let calls = message["tool_calls"] as? [[String: any Sendable]] {
                for call in calls {
                    let function = call["function"] as? [String: any Sendable] ?? call
                    var arguments = function["arguments"].map { JSONValue.from($0) }
                    if case .string(let encoded) = arguments {
                        arguments = try? JSONDecoder().decode(JSONValue.self, from: Data(encoded.utf8))
                    }
                    if case .object(let values) = arguments {
                        rows += argumentRows([ToolCall(function: .init(name: "diagnostic", arguments: values))])
                    }
                }
            }
            return rows
        }
    }

    func capture(_ id: UUID, messages: [(role: String, text: String)], toolsJSON: String?, mediaCount: Int = 0) {
        let inputs = lock.withLock { () -> ([ContextInputAttribution], UInt64, (@Sendable () -> Void)?)? in
            guard !diagnosticsClosed, !cancelledMeasurementPasses.contains(id), value.passes.contains(where: { $0.id == id }) else { return nil }
            let version = (captureVersions[id] ?? 0) &+ 1
            captureVersions[id] = version
            #if DEBUG
            return (attributions, version, captureWorkForTesting)
            #else
            return (attributions, version, nil)
            #endif
        }
        guard let (hints, version, workProbe) = inputs else { return }
        workProbe?()
        func category(_ hint: ContextInputAttribution) -> ContextTokenCategory {
            if let explicit = hint.tokenCategory { return explicit }
            switch hint.kind {
            case .system: return .system
            case .memory, .repository: return .project
            case .tools: return .tools
            case .observations: return .results
            case .history, .request, .knowledge: return .messages
            }
        }
        // One extra container carries the omission signal into measurement.
        // Detailed snippets are bounded; numeric/hash receipts below still
        // cover the whole submitted transcript without changing model input.
        var snippets = messages.prefix(ContextTokenMeasurement.maximumRanges + 1).enumerated().flatMap { index, message -> [ContextTokenSnippet] in
            if message.role == "assistant_tool_arguments" {
                let value = try? JSONDecoder().decode(JSONValue.self, from: Data(message.text.utf8))
                var alternatives = [message.text]
                if case .string(let literal) = value { alternatives.insert(literal, at: 0) }
                if let value {
                    let encoder = JSONEncoder(); encoder.outputFormatting = [.sortedKeys, .prettyPrinted]
                    if let data = try? encoder.encode(value), let pretty = String(data: data, encoding: .utf8) {
                        alternatives.append(pretty)
                    }
                }
                return Array(Set(alternatives)).filter { !$0.isEmpty }.map {
                    ContextTokenSnippet(text: $0, category: .toolCalls, messageIndex: index)
                }
            }
            let kind: ContextTokenCategory = message.role == "tool" ? .results
                : message.role == "system" ? .system : .messages
            var parts = [ContextTokenSnippet(text: message.text, category: kind)]
            parts += hints.filter { $0.role == message.role && message.text.contains($0.text) }
                .map { .init(text: $0.text, category: category($0), priority: 3, container: message.text) }
            if message.role == "assistant" {
                let carried = ToolTurnReasoningCarrier.split(message.text)
                let parsed = ThinkingParser.parse(carried.content)
                if carried.content != message.text { parts.append(.init(text: carried.content, category: .messages)) }
                if parsed.answer != carried.content { parts.append(.init(text: parsed.answer, category: .messages)) }
                if let thought = carried.reasoning ?? parsed.thinking, !thought.isEmpty {
                    parts.append(.init(text: thought, category: .reasoning, priority: 5))
                }
            }
            return parts.map { part in
                var part = part; part.messageIndex = index; return part
            }
        }
        if let toolsJSON { snippets.append(.init(text: toolsJSON, category: .tools, priority: 4)) }
        var result: [ContextInspectionBlock] = []
        var groups: [String: Int] = [:]
        var digests: [SHA256] = []
        func append(_ text: String, kind: ContextBlockKind, source: ContextBlockSource,
                    original: Int? = nil, shortened: Bool = false) {
            guard !text.isEmpty else { return }
            let key = kind.rawValue + "/" + source.rawValue
            let position = groups[key] ?? result.count
            if position == result.count {
                groups[key] = position
                digests.append(SHA256())
                result.append(.init(id: position, kind: kind, source: source,
                    sentBytes: 0, originalBytes: 0, shortened: false, sha256: ""))
            }
            // At most kind × source rows, independent of transcript length.
            // A group's digest covers its submitted fragments in input order.
            digests[position].update(data: Data(text.utf8))
            let previous = result[position]
            result[position] = .init(id: position, kind: kind, source: source,
                sentBytes: previous.sentBytes + text.utf8.count,
                originalBytes: previous.originalBytes.flatMap { total in original.map { total + $0 } },
                shortened: previous.shortened || shortened, sha256: "")
        }
        for message in messages {
            let fallback: (ContextBlockKind, ContextBlockSource) = switch message.role {
            case "system": (.system, .unknown)
            case "tool": (.observations, .tool)
            case "assistant", "assistant_tool_arguments": (.history, .model)
            default: (.history, .unknown)
            }
            // Non-overlapping exact ranges preserve every input byte once.
            // Long hints win, so a complete tool observation owns its nested text.
            var ranges: [(Range<String.Index>, ContextInputAttribution)] = []
            for hint in hints.filter({ $0.role == message.role }).sorted(by: { $0.text.utf8.count > $1.text.utf8.count }) {
                guard let range = message.text.range(of: hint.text),
                      !ranges.contains(where: { $0.0.overlaps(range) }) else { continue }
                ranges.append((range, hint))
            }
            ranges.sort { $0.0.lowerBound < $1.0.lowerBound }
            var cursor = message.text.startIndex
            for (range, hint) in ranges {
                append(String(message.text[cursor..<range.lowerBound]), kind: fallback.0, source: fallback.1)
                append(String(message.text[range]), kind: hint.kind, source: hint.source,
                       original: hint.originalBytes, shortened: hint.shortened)
                cursor = range.upperBound
            }
            append(String(message.text[cursor...]), kind: fallback.0, source: fallback.1)
        }
        if let toolsJSON, toolsJSON != "[]" { append(toolsJSON, kind: .tools, source: .application) }
        result = result.enumerated().map { offset, block in
            .init(id: block.id, kind: block.kind, source: block.source, sentBytes: block.sentBytes,
                  originalBytes: block.originalBytes, shortened: block.shortened,
                  sha256: digests[offset].finalize().map { String(format: "%02x", $0) }.joined())
        }
        let published = lock.withLock { () -> Bool in
            guard !diagnosticsClosed, !cancelledMeasurementPasses.contains(id), captureVersions[id] == version,
                  let index = value.passes.firstIndex(where: { $0.id == id }) else { return false }
            tokenInputs[id] = snippets
            value.passes[index].blocks = result
            value.passes[index].mediaCount = mediaCount
            return true
        }
        if published { notifyChanged() }
    }

    func setCompactionTrigger(_ trigger: Int?) { lock.withLock { nextCompactionTrigger = trigger } }

    func measureRendered(_ id: UUID, text: String, tokens: Int,
                         withoutTools: (@Sendable () -> String?)? = nil,
                         withoutReasoning: (@Sendable () -> String?)? = nil,
                         systemOverhead: Int = 0, hasTools: Bool = false,
                         encode: (@Sendable (String) -> Int)? = nil) {
        let snippets: [ContextTokenSnippet]? = lock.withLock {
            guard !diagnosticsClosed, !cancelledMeasurementPasses.contains(id), !measuredPasses.contains(id), value.passes.contains(where: { $0.id == id }) else { return nil }
            measuredPasses.insert(id)
            return tokenInputs.removeValue(forKey: id) ?? []
        }
        guard let snippets else { return }
        stageMeasurement(id) {
            let withinRenderLimit = text.utf8.count <= ContextTokenMeasurement.maximumCounterfactualBytes
            let comparison = withinRenderLimit ? withoutTools?() : nil
            return ContextTokenMeasurement.measure(rendered: text, promptTokens: tokens,
                withoutTools: comparison, snippets: snippets, withoutReasoning: withoutReasoning,
                encode: encode, unprovenTools: hasTools && comparison == nil)?.addingSystemOverhead(systemOverhead)
        }
    }

    func stageMeasurement(_ id: UUID, _ operation: @escaping @Sendable () async -> ContextTokenBreakdown?) {
        let previous = lock.withLock { () -> Task<Void, Never>? in
            guard !diagnosticsClosed, !cancelledMeasurementPasses.contains(id), value.passes.contains(where: { $0.id == id }) else { return nil }
            // One running job and one latest pending job. A cancelled operation
            // retains its slot until it actually returns, even if uncooperative.
            pendingMeasurements.removeAll(); readyMeasurements.removeAll()
            pendingMeasurements[id] = operation
            if let running = measurementTasks.keys.first { measurementTasks[running]?.cancelled = true }
            return measurementTasks.values.first?.task
        }
        previous?.cancel()
    }

    func startMeasurement(_ id: UUID) {
        let work = lock.withLock { () -> ((@Sendable () async -> ContextTokenBreakdown?), UUID)? in
            guard !diagnosticsClosed, !cancelledMeasurementPasses.contains(id), pendingMeasurements[id] != nil else { return nil }
            readyMeasurements.insert(id)
            guard measurementTasks.isEmpty, let operation = pendingMeasurements.removeValue(forKey: id) else { return nil }
            readyMeasurements.remove(id)
            let ticket = UUID()
            measurementTasks[id] = (ticket, nil, false)
            return (operation, ticket)
        }
        guard let (operation, ticket) = work else { return }
        let task = Task.detached(priority: .utility) { [weak self] in
            guard !Task.isCancelled, self?.measurementIsCurrent(id, ticket: ticket) == true else {
                self?.completeMeasurement(id, ticket: ticket, result: nil); return
            }
            let result = await operation()
            self?.completeMeasurement(id, ticket: ticket, result: Task.isCancelled ? nil : result)
        }
        let installed = lock.withLock { () -> Bool in
            guard !diagnosticsClosed, measurementTasks[id]?.ticket == ticket else { return false }
            measurementTasks[id]?.task = task
            return !cancelledMeasurementPasses.contains(id) && measurementTasks[id]?.cancelled == false
        }
        if !installed { task.cancel() }
    }

    private func measurementIsCurrent(_ id: UUID, ticket: UUID) -> Bool {
        lock.withLock { !diagnosticsClosed && !cancelledMeasurementPasses.contains(id) && measurementTasks[id]?.ticket == ticket && measurementTasks[id]?.cancelled == false }
    }

    private func completeMeasurement(_ id: UUID, ticket: UUID, result: ContextTokenBreakdown?) {
        let completion = lock.withLock { () -> (Bool, UUID?) in
            guard measurementTasks[id]?.ticket == ticket else { return (false, nil) }
            let cancelled = measurementTasks.removeValue(forKey: id)?.cancelled == true
            var published = false
            if !diagnosticsClosed, !cancelled, !cancelledMeasurementPasses.contains(id), let result,
               let index = value.passes.firstIndex(where: { $0.id == id }) {
                value.passes[index].tokenBreakdown = result; syncMetricsLocked(value.passes[index]); published = true
            }
            return (published, diagnosticsClosed ? nil : readyMeasurements.first)
        }
        if completion.0 { notifyChanged() }
        if let next = completion.1 { startMeasurement(next) }
    }

    func cancelMeasurements(passID: UUID? = nil) {
        let tasks = lock.withLock { () -> [Task<Void, Never>] in
            if let passID {
                cancelledMeasurementPasses.insert(passID)
                measurementTasks[passID]?.cancelled = true
                pendingMeasurements.removeValue(forKey: passID); readyMeasurements.remove(passID)
                workerMeasurements.remove(passID); tokenInputs.removeValue(forKey: passID)
                captureVersions.removeValue(forKey: passID)
                return [measurementTasks[passID]?.task].compactMap { $0 }
            }
            diagnosticsClosed = true
            let tasks = measurementTasks.values.compactMap(\.task)
            measurementTasks.removeAll(); pendingMeasurements.removeAll(); readyMeasurements.removeAll()
            workerMeasurements.removeAll(); tokenInputs.removeAll(); captureVersions.removeAll(); attributions.removeAll()
            return tasks
        }
        for task in tasks { task.cancel() }
    }

    func tokenSnippetsForWorker(_ id: UUID) -> [ContextTokenSnippet] {
        lock.withLock { tokenInputs.removeValue(forKey: id) ?? [] }
    }

    func workerMeasurement(_ id: UUID, pending: Bool) {
        lock.withLock {
            if pending {
                guard !diagnosticsClosed, !cancelledMeasurementPasses.contains(id) else { return }
                workerMeasurements = [id]
            } else { workerMeasurements.remove(id) }
        }
    }

    /// One absolute deadline, never a task.value join or a structured timeout
    /// whose scope would itself wait for an uncooperative diagnostic child.
    func finishMeasurements() async {
        let deadline = ContinuousClock.now.advanced(by: .milliseconds(250))
        let pending = lock.withLock { Array(pendingMeasurements.keys) }
        for id in pending { startMeasurement(id) }
        while !Task.isCancelled, ContinuousClock.now < deadline {
            let waiting = lock.withLock { !diagnosticsClosed && (!measurementTasks.isEmpty || !workerMeasurements.isEmpty) }
            if !waiting { break }
            do { try await Task.sleep(for: .milliseconds(5)) } catch { break }
        }
        cancelMeasurements()
        await evidenceArchive.flush()
    }

    func capture(_ id: UUID, input: UserInput) {
        let messages: [(role: String, text: String)]
        switch input.prompt {
        case .chat(let chat):
            messages = Self.captureRows(DefaultMessageGenerator().generate(messages: chat))
        case .text(let text): messages = [("user", text)]
        case .messages(let rows):
            messages = Self.captureRows(rows)
        }
        let tools = input.tools.flatMap { try? JSONSerialization.data(withJSONObject: $0, options: [.sortedKeys]) }
            .flatMap { String(data: $0, encoding: .utf8) }
        capture(id, messages: messages, toolsJSON: tools,
                mediaCount: input.images.count + input.videos.count + input.audios.count)
    }

    func attributeRenderedTools(original: [(String, String)], rendered: [(String, String)]) {
        let hints: [ContextInputAttribution] = lock.withLock {
            zip(original, rendered).compactMap { before, after in
                guard before.0 == "tool", after.0 == "tool", before.1 != after.1 else { return nil }
                let source = attributions.last(where: { $0.role == "tool" && $0.text == before.1 })?.source ?? .tool
                return .init(text: after.1, kind: .observations, source: source, role: "tool",
                             originalBytes: before.1.utf8.count, shortened: true)
            }
        }
        attribute(hints)
    }
}

struct ContextInspectionPass: Sendable {
    let recorder: ContextInspectionRecorder
    let id: UUID
}

enum ContextInspectionScope {
    @TaskLocal static var pass: ContextInspectionPass?
}

/// Observes the SDK's private ChatSession producer through a passive callback.
/// Raw text is used only to track channels and is never retained in receipts.
final class GenerationInspectionObserver: @unchecked Sendable {
    private let lock = NSLock()
    private weak var recorder: ContextInspectionRecorder?
    private let passID: UUID
    private var segment = ReasoningSegmentTracker(renderedSuffix: "")
    private let progress: GenerationTokenProgress?

    init(pass: ContextInspectionPass, progress: GenerationTokenProgress? = nil) {
        recorder = pass.recorder; passID = pass.id; self.progress = progress
    }

    func observe(_ event: GenerationObservation) {
        lock.withLock {
            guard let recorder else {
                segment = .init(renderedSuffix: "")
                return
            }
            let pass = ContextInspectionPass(recorder: recorder, id: passID)
            switch event {
            case let .prepared(newPromptTokens, cachedTokens, renderedSuffix):
                segment = .init(renderedSuffix: renderedSuffix)
                progress?.prepare(renderedSuffix: renderedSuffix)
                pass.recorder.update(pass.id) {
                    let cached = cachedTokens ?? ($0.cache == .fresh ? 0 : nil)
                    $0.reusedTokens = cached
                    $0.evaluatedTokens = newPromptTokens
                    $0.promptTokens = cached.map { $0 + newPromptTokens }
                    $0.reasoningTokens = 0; $0.reasoningSeconds = 0
                    $0.answerTokens = 0; $0.answerSeconds = 0
                    $0.generationTokens = 0
                    $0.prepared = true
                }
            case let .token(decoded, seconds):
                progress?.recordToken(decoded: decoded)
                let wasReasoning = segment.isReasoning
                segment.consume(decoded)
                pass.recorder.firstOutput(pass.id)
                pass.recorder.recordToken(pass.id, reasoning: wasReasoning || segment.isReasoning, seconds: seconds)
            case let .completed(info):
                progress?.finish()
                pass.recorder.update(pass.id) {
                    $0.prefillSeconds = info.promptTime.isFinite ? max(0, info.promptTime) : nil
                    $0.decodeSeconds = info.generateTime.isFinite ? max(0, info.generateTime) : nil
                    $0.generationTokens = info.generationTokenCount
                    $0.draftedTokens = info.speculativeDecodingTelemetry?.draftTokenCount ?? 0
                    $0.acceptedTokens = info.speculativeDecodingTelemetry?.acceptedDraftTokenCount ?? 0
                    $0.completed = true
                }
                segment = .init(renderedSuffix: "")
            }
        }
    }
}

/// Only real dispatch installs a task-local pass. Tokenizer preflights and
/// diagnostics use the same processor without publishing a submitted snapshot.
final class ContextInspectionProcessor: UserInputProcessor, Sendable {
    let base: any UserInputProcessor
    let tokenizer: (any MLXLMCommon.Tokenizer)?
    init(base: any UserInputProcessor, tokenizer: (any MLXLMCommon.Tokenizer)? = nil) {
        self.base = base; self.tokenizer = tokenizer
    }
    private final class RenderCapture: @unchecked Sendable {
        let lock = NSLock()
        var receipt: ChatTemplateRenderInspection.Receipt?
        func observe(_ value: ChatTemplateRenderInspection.Receipt) { lock.withLock { receipt = value } }
        func take() -> ChatTemplateRenderInspection.Receipt? { lock.withLock { defer { receipt = nil }; return receipt } }
    }
    func prepare(input: UserInput) async throws -> LMInput {
        let pass = ContextInspectionScope.pass
        pass?.recorder.capture(pass!.id, input: input)
        let capture = RenderCapture()
        let observer: (@Sendable (ChatTemplateRenderInspection.Receipt) -> Void)? = pass.map { _ in
            { @Sendable receipt in capture.observe(receipt) }
        }
        let prepared: LMInput = try await ChatTemplateRenderInspection.$observer.withValue(observer, operation: {
            try await base.prepare(input: input)
        })
        pass?.recorder.update(pass!.id) { $0.promptTokens = prepared.text.tokens.size; $0.prepared = true }
        if let pass, let receipt = capture.take(), let tokenizer {
            pass.recorder.measureRendered(pass.id, text: receipt.text, tokens: receipt.tokens.count,
                withoutTools: { receipt.withoutTools() },
                withoutReasoning: { receipt.withoutAssistantReasoning() },
                systemOverhead: max(0, prepared.text.tokens.size - receipt.tokens.count), hasTools: receipt.hasTools,
                encode: { tokenizer.encode(text: $0, addSpecialTokens: false).count })
        } else if let pass, case .text(let text) = input.prompt, let tokenizer {
            pass.recorder.measureRendered(pass.id, text: text, tokens: prepared.text.tokens.size,
                encode: { tokenizer.encode(text: $0, addSpecialTokens: false).count })
        } else if let pass {
            // A third-party processor may expose no rendered-text hook. Use
            // the engine's exact total with explicitly approximate allocation.
            pass.recorder.measureRendered(pass.id, text: input.prompt.description,
                                          tokens: prepared.text.tokens.size)
        }
        return prepared
    }
}

/// Per-pass raw decode accounting, independent of UI chunks and diagnostics.
/// The producer owns increments; consumers only read a locked scalar.
final class GenerationTokenProgress: @unchecked Sendable {
    static let refreshInterval: TimeInterval = 1
    enum Channel: Equatable, Sendable {
        case unknown, reasoning, answer, tool(String?)
    }

    /// Immutable pass handles. Polling this value never reads a chat, runtime
    /// settings, transcript, or the engine's observable state.
    struct Reader: Sendable {
        struct Identity: Equatable, Sendable {
            let tokens: ObjectIdentifier
            let prompt: ObjectIdentifier
        }
        var identity: Identity { .init(tokens: ObjectIdentifier(tokens), prompt: ObjectIdentifier(prompt)) }
        let tokens: GenerationTokenProgress
        let prompt: PromptProcessingProgress
        var percentage: Int? { prompt.percentage }
        var snapshot: Snapshot {
            var value = tokens.snapshot
            value.isProcessingPrompt = prompt.isProcessing
            return value
        }
    }

    struct Snapshot: Sendable {
        let channel: Channel
        let lastEventAt: TimeInterval?
        var target: String? = nil
        var generatedTokens = 0
        var writingTokens = 0
        var filePreview: StreamedFilePreview? = nil
        var isProcessingPrompt = false
        var toolStartedAt: TimeInterval? = nil
        /// When the open thought's first token was written, on the system uptime clock.
        var reasoningStartedAt: TimeInterval? = nil
        var toolGeneratedTokens = 0
        var toolGeneratedBytes = 0
        /// The call being written, when it is not a file write (that one has
        /// `filePreview`): its longest string argument's lines and last lines.
        var call: StreamedCallPreview? = nil

        /// The tool being written, as its cards name it ("Blender · Execute Blender Code").
        var writingToolName: String? {
            guard case .tool(let name?) = channel else { return nil }
            let normalized = name.hasPrefix("functions.") ? String(name.dropFirst(10)) : name
            return ChatController.activityToolName(AgentToolCallRepairPolicy.nameAliases[normalized] ?? normalized)
        }

        /// "203 lines · 6,412 tokens": what the call has written so far.
        var writingCounter: String? {
            guard case .tool = channel, call != nil || toolGeneratedTokens > 0 else { return nil }
            var parts: [String] = []
            if let lines = call?.lineCount, lines >= 2 { parts.append(String(localized: "\(lines) lines")) }
            let tokens = writingTokens > 0 ? writingTokens : toolGeneratedTokens
            if tokens > 0 { parts.append(Self.toolTokenCount(tokens)) }
            return parts.isEmpty ? nil : parts.joined(separator: " · ")
        }

        func toolProgressCaption(now: TimeInterval = ProcessInfo.processInfo.systemUptime) -> String? {
            guard case .tool = channel, let toolStartedAt else { return nil }
            let seconds = Int(max(0, now - toolStartedAt))
            let elapsed = String(format: "%d:%02d", seconds / 60, seconds % 60)
            let size = writingTokens > 0 ? writingTokens : toolGeneratedTokens
            let count = size > 0 ? Self.toolTokenCount(size)
                : String(localized: "\(toolGeneratedBytes) bytes")
            return elapsed + " · " + count
        }

        func label(now: TimeInterval = ProcessInfo.processInfo.systemUptime, includesProgress: Bool = true) -> String? {
            switch channel {
            case .unknown: return nil
            case .reasoning: return String(localized: "Reasoning…")
            case .answer: return String(localized: "Composing the response…")
            case .tool(let name):
                let phrase = AgentActivityPresentationPolicy.writingToolPhrase(name, target: target)
                if includesProgress, let caption = toolProgressCaption(now: now) { return phrase + " · " + caption }
                let normalized = name?.replacingOccurrences(of: "functions.", with: "") ?? ""
                let canonical = AgentToolCallRepairPolicy.nameAliases[normalized] ?? normalized
                guard includesProgress, writingTokens > 0, ["write_file", "edit_file", "replace_file_lines"].contains(canonical) else { return phrase }
                return phrase + " · " + Self.toolTokenCount(writingTokens)
            }
        }

        private static func toolTokenCount(_ tokens: Int) -> String {
            tokens < 1_000 ? String(localized: "\(tokens) tokens")
                : String(localized: "\(tokens.formatted()) tokens")
        }
    }

    private let lock = NSLock()
    private var generated = 0
    private var finished = false
    private var channel = Channel.unknown
    private var lastEventAt: TimeInterval?
    private var toolStartedAt: TimeInterval?
    private var reasoningStartedAt: TimeInterval?
    private var toolStartTokenCount = 0
    private var toolGeneratedBytes = 0
    private var suffix = ""
    private var toolHeader = ""
    private var outputHeader = ""
    private var targetEpoch: UInt64 = 0
    private let targets = StreamedFileTargetConsumer()
    var targetParseCount: Int { targets.parseCount }
    var targetProcessedBytes: Int { targets.processedBytes }
    #if DEBUG
    var targetPendingBytesForTesting: Int { targets.pendingByteCount }
    var retainedPreviewBytesForTesting: Int { targets.retainedContentBytes }
    func flushTargetParserForTesting() { targets.flush() }
    func blockTargetParserForTesting(entered: DispatchSemaphore, release: DispatchSemaphore) {
        targets.block(entered: entered, release: release)
    }
    #endif
    private static let toolMarkers = ReasoningSegmentTracker.tools
        + ["<llmini_tool_call>", "<atem:function_calls>", "assistant to="]
    private static let toolClosings = ["</tool_call>", "<tool_call|>", "</ifm|tool_call>",
        "<|tool_call_end|>", "<|tool_call_end|", "<|im_end|>", "<end_function_call>",
        "</longcat_tool_call>", "<|action_end|>", "</llmmini_tool_calls>", "</atem:function_calls>"]

    var count: Int { lock.withLock { generated } }
    #if DEBUG
    /// Tests see every text this object is given, as it is given.
    var decodedTextObserverForTesting: (@Sendable (String) -> Void)?
    #endif
    var snapshot: Snapshot {
        let copy = lock.withLock { (channel, lastEventAt, targetEpoch, generated, toolStartedAt, toolStartTokenCount, toolGeneratedBytes,
                                    reasoningStartedAt) }
        let parsed = targets.snapshot(epoch: copy.2)
        let channel = parsed.channel ?? copy.0
        let target: String?
        if case .tool = channel { target = parsed.target } else { target = nil }
        let call: StreamedCallPreview?
        if case .tool = channel { call = targets.callSnapshot(epoch: copy.2) } else { call = nil }
        return Snapshot(channel: channel, lastEventAt: copy.1, target: target, generatedTokens: copy.3, writingTokens: min(copy.3, parsed.writingTokens),
            filePreview: parsed.preview, toolStartedAt: copy.4, reasoningStartedAt: channel == .reasoning ? copy.7 : nil,
            toolGeneratedTokens: max(0, copy.3 - copy.5), toolGeneratedBytes: copy.6, call: call)
    }

    func prepare(renderedSuffix: String) {
        lock.withLock {
            guard generated == 0, !finished else { return }
            let prefix = renderedSuffix.trimmingCharacters(in: .whitespacesAndNewlines)
            targets.reset(epoch: targetEpoch, renderedSuffix: renderedSuffix)
            if ReasoningSegmentTracker.openings.contains(where: { prefix.hasSuffix($0) }) {
                channel = .reasoning
            }
        }
    }

    func recordStreamEvent() {
        lock.withLock { if !finished { lastEventAt = ProcessInfo.processInfo.systemUptime } }
    }

    func finish() {
        lock.withLock {
            finished = true
            toolStartedAt = nil; toolStartTokenCount = generated; toolGeneratedBytes = 0; reasoningStartedAt = nil
            suffix = ""; toolHeader = ""; outputHeader = ""; targetEpoch &+= 1; channel = .unknown
            targets.reset(epoch: targetEpoch)
        }
    }

    /// Raw producer tokens, including private tool payloads. Only a bounded
    /// protocol header is retained; this never publishes or executes a call.
    func recordToken(decoded: String? = nil, countsAsToken: Bool = true,
                     now: TimeInterval = ProcessInfo.processInfo.systemUptime) {
        #if DEBUG
        if let decoded { decodedTextObserverForTesting?(decoded) }
        #endif
        lock.withLock {
            guard !finished else { return }
            lastEventAt = now
            if let decoded {
                if outputHeader.utf8.count < 4_096 {
                    outputHeader += String(decoding: decoded.utf8.prefix(4_096 - outputHeader.utf8.count), as: UTF8.self)
                }
                for character in decoded {
                    suffix.append(character)
                    if suffix.count > 256 { suffix = String(suffix.suffix(256)) }
                    if case .tool = channel {
                        if Self.toolClosings.contains(where: { suffix.hasSuffix($0) }) {
                            channel = .answer; toolHeader = ""; targetEpoch &+= 1
                            toolStartedAt = nil; toolGeneratedBytes = 0; toolStartTokenCount = generated
                        } else if toolHeader.utf8.count < 4_096 {
                            toolHeader.append(character)
                        }
                        continue
                    }
                    if ReasoningSegmentTracker.openings.contains(where: { suffix.hasSuffix($0) }) {
                        channel = .reasoning
                    } else if ReasoningSegmentTracker.closings.contains(where: { suffix.hasSuffix($0) }) {
                        channel = .answer
                        suffix = ""
                    } else if let marker = Self.toolMarkers
                        .first(where: { suffix.hasSuffix($0) }) {
                        channel = .tool(nil)
                        toolStartedAt = now; toolStartTokenCount = generated; toolGeneratedBytes = 0
                        toolHeader = marker; targetEpoch &+= 1

                    }
                }
                if channel == .unknown, !decoded.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                    channel = .answer
                }
                // Default JSON envelopes have no special token. Recognize only
                // an envelope at the beginning of output, not a quote in prose.
                if channel == .answer, generated < 128, toolHeader.isEmpty,
                   (outputHeader.trimmingCharacters(in: .whitespacesAndNewlines).hasPrefix("{")
                    || outputHeader.trimmingCharacters(in: .whitespacesAndNewlines).hasPrefix("[{")) {
                    if Self.envelopeExpression.firstMatch(in: outputHeader, range: NSRange(outputHeader.startIndex..., in: outputHeader)) != nil {
                        channel = .tool(nil); toolHeader = outputHeader; targetEpoch &+= 1
                        toolStartedAt = now; toolStartTokenCount = generated; toolGeneratedBytes = 0
                    }
                }
                if case .tool(nil) = channel, let name = Self.toolName(in: toolHeader) {
                    if toolHeader.hasPrefix("assistant to="), name == "self" { channel = .reasoning }
                    else if toolHeader.hasPrefix("assistant to="), name == "user" { channel = .answer }
                    else { channel = .tool(name) }
                }
            }
            // A thought's clock starts at its first token, and again when the model opens another one.
            if channel == .reasoning {
                if reasoningStartedAt == nil { reasoningStartedAt = now }
            } else {
                reasoningStartedAt = nil
            }
            if case .tool = channel, let decoded {
                toolGeneratedBytes += min(decoded.utf8.count, Int.max - toolGeneratedBytes)
            }
            // Enqueueing never acquires the parser queue or waits for a UI
            // snapshot, including callers holding an outer observation lock.
            if countsAsToken {
                generated = min(Int.max - 1, generated) + 1
            }
            targets.submit(decoded ?? "", epoch: targetEpoch, tokenCount: generated)
        }
    }

    private static let envelopeExpression = try! NSRegularExpression(pattern: #""(?:tool|name|function)"\s*:"#)

    private static let toolNameExpressions: [NSRegularExpression] = {
        let markers = toolMarkers.map { NSRegularExpression.escapedPattern(for: $0) }.joined(separator: "|")
        return [
            #"(?:<function=|call:|assistant\s+to=)([A-Za-z_][A-Za-z0-9_.-]*)(?=[\s>{(])"#,
            #"\"(?:name|tool|function)\"\s*:\s*\"([A-Za-z_][A-Za-z0-9_.-]*)\""#,
            #"<(?:atem:)?invoke\s+name=[\"']([A-Za-z_][A-Za-z0-9_.-]*)[\"']"#,
            "(?:" + markers + #")\s*\[?\s*([A-Za-z_][A-Za-z0-9_.-]*)(?=[:\s>{(<])"#,
        ].compactMap { try? NSRegularExpression(pattern: $0) }
    }()

    private static func toolName(in header: String) -> String? {
        for expression in toolNameExpressions {
            guard let match = expression.firstMatch(in: header, range: NSRange(header.startIndex..., in: header)),
                  let range = Range(match.range(at: 1), in: header) else { continue }
            let name = String(header[range])
            if name == "call" { continue }
            return name.hasPrefix("functions.") ? String(name.dropFirst("functions.".count)) : name
        }
        return nil
    }

    func discardToken() {
        lock.withLock {
            generated = max(0, generated - 1)
        }
    }
}

/// One pass's completed prefill work. Reused tokens are excluded from both
/// counts; a pass without an observable completion boundary stays unknown.
final class PromptProcessingProgress: @unchecked Sendable {
    static let refreshInterval: TimeInterval = 0.25
    private let lock = NSLock()
    private var pendingPercentage: Int?
    private var displayedPercentage: Int?
    private var lastPublication: TimeInterval?
    private var finished = false
    private var greatestProcessedTokens = 0
    private var lastProgressAtStorage: TimeInterval?

    var isProcessing: Bool { lock.withLock { !finished } }
    var percentage: Int? { percentage(at: ProcessInfo.processInfo.systemUptime) }
    /// Actual token advancement, independent of rounded/throttled UI percent.
    /// Native prefill and external worker progress both record into this sink.
    var lastProgressAt: TimeInterval? { lock.withLock { lastProgressAtStorage } }

    func percentage(at now: TimeInterval) -> Int? {
        lock.withLock {
            publishIfNeeded(at: now)
            return displayedPercentage
        }
    }

    func record(processedTokens: Int, totalTokens: Int,
                now: TimeInterval = ProcessInfo.processInfo.systemUptime) {
        lock.withLock {
            guard !finished, totalTokens > 0, processedTokens >= 0,
                  processedTokens <= totalTokens, now.isFinite else { return }
            if processedTokens > greatestProcessedTokens {
                greatestProcessedTokens = processedTokens
                lastProgressAtStorage = now
            }
            if processedTokens == totalTokens {
                finishLocked()
                return
            }
            // Full-width integer math neither rounds 29% down to 28% nor
            // overflows when a malformed producer supplies a very large count.
            let product = UInt(processedTokens).multipliedFullWidth(by: 100)
            let percent = Int(UInt(totalTokens).dividingFullWidth(product).quotient)
            pendingPercentage = max(pendingPercentage ?? 0, percent)
            publishIfNeeded(at: now)
        }
    }

    func finish() { lock.withLock { finishLocked() } }

    private func publishIfNeeded(at now: TimeInterval) {
        guard !finished, now.isFinite, let pendingPercentage,
              pendingPercentage != displayedPercentage else { return }
        if let lastPublication, now - lastPublication < Self.refreshInterval { return }
        displayedPercentage = pendingPercentage
        lastPublication = now
    }

    private func finishLocked() {
        finished = true
        pendingPercentage = nil
        displayedPercentage = nil
    }
}

/// The text of a pass as the live file pane reads it. A token decoded on its
/// own turns the bytes of a character it splits into U+FFFD ("├──" became
/// "��─"); an incremental decoder returns only whole characters.
enum LiveTokenText {
    /// The pass's decoder for the progress object, or nil where the tokenizer
    /// has none (the per-token decode is then used, as before). It is made from
    /// the tokenizer itself, never from the Debug harness's observing wrapper,
    /// so the harness sees the same decode events as before.
    static func decoder(for tokenizer: any MLXLMCommon.Tokenizer) -> (any MLXLMCommon.IncrementalTokenDecoder)? {
        #if DEBUG
        if let observing = tokenizer as? MLXObservingTokenizer {
            return observing.base.makeIncrementalDecoder(skipSpecialTokens: false)
        }
        #endif
        return tokenizer.makeIncrementalDecoder(skipSpecialTokens: false)
    }
}

struct ContextInspectionTokenIterator<Base: TokenIteratorProtocol>: TokenIteratorProtocol {
    private var base: Base
    private let pass: ContextInspectionPass?
    private var recorded = false
    private let progress: GenerationTokenProgress?
    private let promptProgress: PromptProcessingProgress?
    /// One token decoded alone: what the reasoning tracker reads (unchanged).
    private let decodeToken: (@Sendable (Int) -> String)?
    /// Whole characters for the progress object only; nil → `decodeToken`.
    private var liveText: (any MLXLMCommon.IncrementalTokenDecoder)?
    /// The decoder as it was before the last token, for a discard.
    private var liveTextBeforeLastToken: (any MLXLMCommon.IncrementalTokenDecoder)?
    private var segment: ReasoningSegmentTracker
    private var lastMeasurement: (reasoning: Bool, seconds: Double)?
    init(_ base: consuming Base, pass: ContextInspectionPass?, progress: GenerationTokenProgress? = nil,
         promptProgress: PromptProcessingProgress? = nil,
         decodeToken: (@Sendable (Int) -> String)? = nil,
         liveTextDecoder: (any MLXLMCommon.IncrementalTokenDecoder)? = nil, renderedSuffix: String = "") {
        self.base = base; self.pass = pass; self.progress = progress; self.promptProgress = promptProgress
        self.decodeToken = decodeToken; self.liveText = liveTextDecoder; self.segment = .init(renderedSuffix: renderedSuffix)
        progress?.prepare(renderedSuffix: renderedSuffix)
    }
    /// The text this token completes for the progress object: empty while a
    /// character is incomplete. The token still counts as one token.
    private mutating func progressText(_ token: Int) -> String? {
        guard var decoder = liveText else { return decodeToken?(token) }
        liveTextBeforeLastToken = decoder
        let text = decoder.append(token: token)
        liveText = decoder
        return text
    }
    var maxTokens: Int? { base.maxTokens }
    var tokenCount: Int { base.tokenCount }
    var generationAborted: Bool { base.generationAborted }
    var promptPrefillTime: TimeInterval { base.promptPrefillTime }
    var speculativeDecodingTelemetry: SpeculativeDecodingTelemetry? { base.speculativeDecodingTelemetry }
    var latestTokenDecodeSeconds: TimeInterval? { base.latestTokenDecodeSeconds }
    mutating func finishGeneration() {
        base.finishGeneration()
        // The characters still held at the end of the pass are not lost.
        if var decoder = liveText {
            liveText = nil; liveTextBeforeLastToken = nil
            let tail = decoder.finish()
            if !tail.isEmpty { progress?.recordToken(decoded: tail, countsAsToken: false) }
        }
        progress?.finish()
    }
    mutating func discardGeneratedToken() {
        base.discardGeneratedToken(); progress?.discardToken()
        // A discard takes back the token just returned, and the generation loop
        // ends right after it (`generateLoopTask`: Stop, or an excluded stop
        // token), then calls `finishGeneration()`. Its bytes leave the decoder
        // here, so that flush never sends them. Text it already completed stays
        // in the progress object until `progress.finish()` in that call clears
        // all text a moment later — the same as before; accepted.
        if let before = liveTextBeforeLastToken { liveText = before; liveTextBeforeLastToken = nil }
        if let pass, let lastMeasurement {
            pass.recorder.discardToken(pass.id, reasoning: lastMeasurement.reasoning, seconds: lastMeasurement.seconds)
        }
        lastMeasurement = nil
    }
    mutating func next() -> Int? {
        let started = ContinuousClock.now
        let token = base.next()
        let elapsed = ContextInspectionRecorder.seconds(started.duration(to: .now))
        if let token, let pass, let decodeToken {
            let wasReasoning = segment.isReasoning
            segment.consume(decodeToken(token))
            let reasoning = wasReasoning || segment.isReasoning
            // The native iterator evaluates prefill in its initializer;
            // next() measures only decoding, including synchronous evaluation.
            let seconds = base.latestTokenDecodeSeconds ?? elapsed
            pass.recorder.recordToken(pass.id, reasoning: reasoning, seconds: seconds)
            lastMeasurement = (reasoning, seconds)
        }
        if let pass, let telemetry = base.speculativeDecodingTelemetry {
            pass.recorder.update(pass.id) {
                $0.draftedTokens = telemetry.draftTokenCount
                $0.acceptedTokens = telemetry.acceptedDraftTokenCount
                if telemetry.draftModelCallCount > 0 { $0.backend = "MLX · MTP" }
            }
        }
        if !recorded { promptProgress?.finish() }
        if let token { progress?.recordToken(decoded: progressText(token)) }
        if token != nil, !recorded {
            recorded = true
            if let pass { pass.recorder.firstOutput(pass.id) }
        }
        return token
    }
    mutating func nextAsync() async -> Int? {
        let started = ContinuousClock.now
        let token = await base.nextAsync()
        let elapsed = ContextInspectionRecorder.seconds(started.duration(to: .now))
        if let token, let pass, let decodeToken {
            let wasReasoning = segment.isReasoning
            segment.consume(decodeToken(token))
            let reasoning = wasReasoning || segment.isReasoning
            // The native iterator evaluates prefill in its initializer;
            // next() measures only decoding, including synchronous evaluation.
            let seconds = base.latestTokenDecodeSeconds ?? elapsed
            pass.recorder.recordToken(pass.id, reasoning: reasoning, seconds: seconds)
            lastMeasurement = (reasoning, seconds)
        }
        if let pass, let telemetry = base.speculativeDecodingTelemetry {
            pass.recorder.update(pass.id) {
                $0.draftedTokens = telemetry.draftTokenCount
                $0.acceptedTokens = telemetry.acceptedDraftTokenCount
                if telemetry.draftModelCallCount > 0 { $0.backend = "MLX · MTP" }
            }
        }
        if !recorded { promptProgress?.finish() }
        if let token { progress?.recordToken(decoded: progressText(token)) }
        if token != nil, !recorded {
            recorded = true
            if let pass { pass.recorder.firstOutput(pass.id) }
        }
        return token
    }
}


/// Explicit allowlist for exported diagnostics: no prompt text, token IDs,
/// paths, tool names, content hashes, model names, or owner identifiers.
struct GenerationPassMetrics: Codable, Equatable, Sendable, Identifiable {
    let id: UUID
    var number: Int
    let backend: String
    let promptTokens: Int?
    let cachedTokens: Int?
    let newTokens: Int?
    let cacheBreakAtToken: Int?
    let cacheInvalidationSegment: String?
    let previousTurn: PreviousTurnRerender?
    let generatedTokenReuse: GeneratedTokenReuse?
    let launchImage: AppLaunchImageDecision?
    let launchImageFullRead: String?
    /// Numbers and a fixed-vocabulary reason (no prompt text, paths or names).
    let compactionReuse: CompactionPassReuse?
    let wallTime: AgentPassWallTime?
    let prefillSeconds: Double?
    let generationTokens: Int?
    let reasoningBudget: Int?
    let reasoningBudgetKind: AgentReasoningBudgetKind?
    let reasoningCutAtToken: Int?
    let reasoningEnd: AgentReasoningEnd?
    let injectedTokens: Int?
    let injectedSeconds: Double?
    let reasoningTokens: Int?
    let reasoningSeconds: Double?
    let answerAndToolTokens: Int?
    let answerAndToolSeconds: Double?
    let decodeSeconds: Double?
    let toolExecutionSeconds: Double?
    let draftedTokens: Int?
    let acceptedTokens: Int?
    let mtpStatus: MTPPassStatus?
    let memoryDecisions: [NativeMLXMemoryPlanner.DecisionReceipt]?
    let omittedMemoryDecisions: Int?
    let completed: Bool

    init(_ pass: ContextPassInspection) {
        id = pass.id; number = pass.number
        backend = ["MLX", "MLX · MTP", "External MLX", "External MLX selection", "GGUF"].contains(pass.backend) ? pass.backend : "Other"
        promptTokens = pass.promptTokens; cachedTokens = pass.reusedTokens; newTokens = pass.evaluatedTokens
        cacheBreakAtToken = pass.cacheBreakAtToken
        cacheInvalidationSegment = pass.cacheInvalidationSegment; wallTime = pass.wallTime
        previousTurn = pass.previousTurn; generatedTokenReuse = pass.generatedTokenReuse
        launchImage = pass.launchImage; launchImageFullRead = pass.launchImageFullRead
        compactionReuse = pass.compactionReuse
        prefillSeconds = pass.prefillSeconds; generationTokens = pass.generationTokens
        reasoningBudget = pass.reasoningBudget; reasoningCutAtToken = pass.reasoningCutAtToken
        reasoningBudgetKind = pass.reasoningBudgetKind; reasoningEnd = pass.reasoningEnd
        injectedTokens = pass.injectedTokens; injectedSeconds = pass.injectedSeconds
        reasoningTokens = pass.reasoningTokens; reasoningSeconds = pass.reasoningSeconds
        answerAndToolTokens = pass.answerTokens; answerAndToolSeconds = pass.answerSeconds
        decodeSeconds = pass.decodeSeconds; toolExecutionSeconds = pass.toolExecutionSeconds
        draftedTokens = pass.draftedTokens; acceptedTokens = pass.acceptedTokens
        mtpStatus = pass.mtpStatus
        memoryDecisions = pass.memoryDecisions; omittedMemoryDecisions = pass.omittedMemoryDecisions
        completed = pass.completed
    }

    /// Producer timings include hidden reasoning and buffered tool arguments;
    /// visible text chunks are not tokens and must not be used for this rate.
    var tokensPerSecond: Double? {
        guard let generationTokens, generationTokens >= 0,
              let decodeSeconds, decodeSeconds.isFinite, decodeSeconds >= 0 else { return nil }
        if generationTokens == 0 { return 0 }
        guard decodeSeconds > 0 else { return nil }
        return Double(generationTokens) / decodeSeconds
    }
}

struct ReasoningLimitReceipt: Codable, Equatable, Sendable {
    let passID: UUID
    let budget: Int?
    let tokens: Int?
    let cutAtToken: Int?

    init(_ pass: GenerationPassMetrics) {
        passID = pass.id; budget = pass.reasoningBudget
        tokens = pass.reasoningTokens; cutAtToken = pass.reasoningCutAtToken
    }

    static func cutCaption(_ receipts: [Self]) -> String? {
        let cuts = receipts.compactMap { receipt -> Int? in
            guard let budget = receipt.budget, budget > 0,
                  let cut = receipt.cutAtToken, cut >= budget else { return nil }
            return budget
        }
        let limits = Array(Set(cuts)).sorted().map { $0.formatted() }
        guard !limits.isEmpty else { return nil }
        return String(localized: "cut at \(limits.joined(separator: ", "))")
    }
}

struct GenerationRunMetrics: Codable, Equatable, Sendable {
    let version: Int
    let runID: UUID
    let passes: [GenerationPassMetrics]
    var evidence: ContextEvidenceManifest?
    var unavailablePasses: Int
    var evidenceFailure: Bool?
    enum CodingKeys: String, CodingKey { case version, runID, passes, evidence, unavailablePasses, evidenceFailure }
    init(_ inspection: ContextRunInspection) {
        version = 2; runID = inspection.runID
        passes = inspection.generationMetrics ?? inspection.passes.map(GenerationPassMetrics.init)
        evidence = inspection.evidence
        unavailablePasses = max(0, inspection.omittedPasses - (evidence?.count ?? 0))
        evidenceFailure = inspection.evidenceFailure
    }
    private init(runID: UUID, passes: [GenerationPassMetrics], evidence: ContextEvidenceManifest?) {
        version = 2; self.runID = runID; self.passes = passes; self.evidence = evidence; unavailablePasses = 0
    }
    var totalPassCount: Int { (evidence?.count ?? 0) + passes.count + unavailablePasses }
    var totals: ContextEvidenceTotals {
        var result = evidence?.totals ?? .init()
        for pass in passes { result.add(pass) }
        if unavailablePasses > 0 { result.passes += unavailablePasses; result.exact = false }
        return result
    }
    func page(offset: Int, directory: URL? = nil) async throws -> [GenerationPassMetrics] {
        let archived = evidence?.count ?? 0
        if offset < archived, let evidence {
            var page = try await ContextEvidenceArchive.readPage(evidence, offset: offset, directory: directory).map(\.metric)
            if page.count < ContextEvidenceArchive.pageSize { page.append(contentsOf: passes.prefix(ContextEvidenceArchive.pageSize - page.count)) }
            return page
        }
        guard offset >= archived, offset < archived + passes.count else { return [] }
        return Array(passes.dropFirst(offset - archived).prefix(ContextEvidenceArchive.pageSize))
    }
    static func merging(_ inspection: ContextRunInspection, previous: Self?, previousContext: ContextRunInspection? = nil,
                        owner: UUID, directory: URL? = nil) throws -> Self {
        let current = Self(inspection)
        guard let previous else { return current }
        guard previous.unavailablePasses == 0, current.unavailablePasses == 0, inspection.threadID == owner,
              previous.evidence == nil || previous.evidence?.owner == owner else { throw ContextEvidenceManifest.Failure.unavailable }
        let builder = ContextEvidenceBuilder(owner: owner, directory: directory, renumber: true)
        do {
            for (metrics, context) in [(previous, previousContext), (current, Optional(inspection))] {
                if let archive = metrics.evidence {
                    var offset = 0
                    while offset < archive.count {
                        try Task.checkCancellation()
                        let page = try ContextEvidenceArchive.page(archive, offset: offset, directory: directory)
                        for receipt in page { try builder.append(receipt) }
                        offset += page.count
                    }
                }
                for pass in metrics.passes {
                    let full = context?.runID == metrics.runID ? context?.passes.first { $0.id == pass.id } : nil
                    try builder.append(.init(metric: pass, context: full))
                }
            }
            let manifest = try builder.finish()
            return .init(runID: inspection.runID, passes: builder.tail.map(\.metric), evidence: manifest)
        } catch { try? builder.archive.erase(); throw error }
    }
    static func compacting(_ metrics: Self, context: ContextRunInspection, owner: UUID, directory: URL? = nil) throws -> Self {
        guard metrics.unavailablePasses == 0, context.threadID == owner, metrics.evidence == nil || metrics.evidence?.owner == owner else { throw ContextEvidenceManifest.Failure.unavailable }
        let builder = ContextEvidenceBuilder(owner: owner, directory: directory, tailLimit: 1)
        do {
            if let archive = metrics.evidence {
                var offset = 0
                while offset < archive.count {
                    let page = try ContextEvidenceArchive.page(archive, offset: offset, directory: directory)
                    for receipt in page { try builder.append(receipt) }; offset += page.count
                }
            }
            for pass in metrics.passes { try builder.append(.init(metric: pass, context: context.passes.first { $0.id == pass.id })) }
            let manifest = try builder.finish()
            return .init(runID: metrics.runID, passes: builder.tail.map(\.metric), evidence: manifest)
        } catch { try? builder.archive.erase(); throw error }
    }
    init(from decoder: Swift.Decoder) throws {
        let values = try decoder.container(keyedBy: CodingKeys.self)
        let sourceVersion = try values.decodeIfPresent(Int.self, forKey: .version) ?? 1
        guard sourceVersion == 1 || sourceVersion == 2 else { throw ContextEvidenceManifest.Failure.corrupt }
        version = 2; runID = try values.decode(UUID.self, forKey: .runID)
        evidence = try values.decodeIfPresent(ContextEvidenceManifest.self, forKey: .evidence)
        unavailablePasses = try values.decodeIfPresent(Int.self, forKey: .unavailablePasses) ?? 0
        evidenceFailure = try values.decodeIfPresent(Bool.self, forKey: .evidenceFailure)
        guard unavailablePasses >= 0, unavailablePasses <= Int.max - ContextRunInspection.maximumPasses else { throw ContextEvidenceManifest.Failure.corrupt }
        try evidence?.validate()
        if let owner = decoder.userInfo[ContextEvidenceArchive.ownerKey] as? UUID, let evidence, evidence.owner != owner { throw ContextEvidenceManifest.Failure.corrupt }
        var items = try values.nestedUnkeyedContainer(forKey: .passes)
        if let evidence {
            guard evidence.count >= 0, evidence.count <= Int.max - ContextRunInspection.maximumPasses - unavailablePasses, evidence.written >= 0, evidence.written <= evidence.count, evidence.totals.passes == evidence.count else { throw ContextEvidenceManifest.Failure.corrupt }
            var tail: [GenerationPassMetrics] = []
            while !items.isAtEnd {
                guard tail.count < ContextRunInspection.maximumPasses else { throw ContextEvidenceManifest.Failure.corrupt }
                tail.append(try items.decode(GenerationPassMetrics.self))
            }
            passes = tail
        } else {
            let builder = ContextEvidenceBuilder(owner: decoder.userInfo[ContextEvidenceArchive.ownerKey] as? UUID ?? runID,
                directory: decoder.userInfo[ContextEvidenceArchive.directoryKey] as? URL)
            var completed = false
            defer { if !completed { try? builder.archive.erase() } }
            while !items.isAtEnd { try Task.checkCancellation(); try builder.append(.init(metric: items.decode(GenerationPassMetrics.self))) }
            evidence = try builder.finish(); passes = builder.tail.map(\.metric)
            try evidence?.validate()
            guard unavailablePasses <= Int.max - ((evidence?.count ?? 0) + passes.count) else { throw ContextEvidenceManifest.Failure.corrupt }
            completed = true
        }
    }
}

/// Legacy SwiftData already exposes one encoded Data value. Scan that backing
/// storage without constructing a second aggregate JSON map or receipt array.
private struct ContextEvidenceJSONCursor {
    let data: Data
    var offset: Int
    init(_ data: Data, offset: Int? = nil) { self.data = data; self.offset = offset ?? data.startIndex }
    mutating func whitespace() { while offset < data.endIndex, [UInt8(9), 10, 13, 32].contains(data[offset]) { offset += 1 } }
    mutating func consume(_ byte: UInt8) throws {
        whitespace(); guard offset < data.endIndex, data[offset] == byte else { throw ContextEvidenceManifest.Failure.corrupt }; offset += 1
    }
    mutating func value(maximumBytes: Int? = nil) throws -> Range<Int> {
        whitespace(); let start = offset
        guard offset < data.endIndex else { throw ContextEvidenceManifest.Failure.corrupt }
        var stack: [UInt8] = [], quoted = false, escaped = false
        let initial = data[offset]
        if initial != 34 && initial != 91 && initial != 123 {
            while offset < data.endIndex, ![UInt8(9), 10, 13, 32, 44, 93, 125].contains(data[offset]) { offset += 1 }
            guard offset > start, maximumBytes.map({ offset - start <= $0 }) ?? true else { throw ContextEvidenceManifest.Failure.corrupt }
            return start..<offset
        }
        repeat {
            let byte = data[offset]; offset += 1
            if escaped { escaped = false }
            else if quoted {
                if byte == 92 { escaped = true } else if byte == 34 { quoted = false }
            } else if byte == 34 { quoted = true }
            else if byte == 91 || byte == 123 {
                guard stack.count < 64 else { throw ContextEvidenceManifest.Failure.corrupt }
                stack.append(byte == 91 ? 93 : 125)
            } else if byte == 93 || byte == 125 {
                guard stack.popLast() == byte else { throw ContextEvidenceManifest.Failure.corrupt }
            }
            if let maximumBytes, offset - start > maximumBytes { throw ContextEvidenceManifest.Failure.corrupt }
            if (offset - start) % 4096 == 0 { try Task.checkCancellation() }
            if !quoted && stack.isEmpty { return start..<offset }
        } while offset < data.endIndex
        throw ContextEvidenceManifest.Failure.corrupt
    }
    mutating func fields() throws -> [String: Range<Int>] {
        let known: Set<String> = ["version", "runID", "passes", "evidence", "unavailablePasses", "evidenceFailure"]
        var result: [String: Range<Int>] = [:]
        try consume(123); whitespace()
        if offset < data.endIndex, data[offset] == 125 { offset += 1; return result }
        while true {
            let key = try value(maximumBytes: 128)
            let name = try JSONDecoder().decode(String.self, from: Data(data[key]))
            try consume(58)
            let bytes = try value()
            if known.contains(name) {
                guard result[name] == nil else { throw ContextEvidenceManifest.Failure.corrupt }; result[name] = bytes
            }
            whitespace(); guard offset < data.endIndex else { throw ContextEvidenceManifest.Failure.corrupt }
            if data[offset] == 125 { offset += 1; break }
            try consume(44)
        }
        whitespace(); guard offset == data.endIndex else { throw ContextEvidenceManifest.Failure.corrupt }
        return result
    }
}

extension GenerationRunMetrics {
    static func decodeStored(_ data: Data, owner: UUID, directory: URL? = nil,
                             observedRow: (@Sendable (Int) -> Void)? = nil) throws -> Self {
        let decoder = JSONDecoder(); decoder.userInfo[ContextEvidenceArchive.ownerKey] = owner
        if let directory { decoder.userInfo[ContextEvidenceArchive.directoryKey] = directory }
        if data.count <= 1_024 * 1_024 { return try decoder.decode(Self.self, from: data) }
        var cursor = ContextEvidenceJSONCursor(data)
        let fields = try cursor.fields()
        func scalar<T: Decodable>(_ key: String, _ type: T.Type, maximum: Int) throws -> T? {
            guard let bytes = fields[key] else { return nil }
            guard bytes.count <= maximum else { throw ContextEvidenceManifest.Failure.corrupt }
            return try decoder.decode(type, from: Data(data[bytes]))
        }
        let version = try scalar("version", Int.self, maximum: 16) ?? 1
        guard version == 1 || version == 2, let run = try scalar("runID", UUID.self, maximum: 64), let passes = fields["passes"] else { throw ContextEvidenceManifest.Failure.corrupt }
        // New manifests are bounded internal references. A large object with a
        // reference is corrupt, rather than a reason to load arbitrary arrays.
        if let evidence = fields["evidence"], !data[evidence].elementsEqual([110, 117, 108, 108]) { throw ContextEvidenceManifest.Failure.corrupt }
        let missing = try scalar("unavailablePasses", Int.self, maximum: 32) ?? 0
        guard missing >= 0, missing <= Int.max - ContextRunInspection.maximumPasses else { throw ContextEvidenceManifest.Failure.corrupt }
        let failed = try scalar("evidenceFailure", Bool.self, maximum: 5)
        let builder = ContextEvidenceBuilder(owner: owner, directory: directory)
        var completed = false
        defer { if !completed { try? builder.archive.erase() } }
        cursor = ContextEvidenceJSONCursor(data, offset: passes.lowerBound)
        try cursor.consume(91); cursor.whitespace()
        if cursor.offset < passes.upperBound, data[cursor.offset] != 93 {
            while true {
                try Task.checkCancellation()
                let row = try cursor.value(maximumBytes: ContextEvidenceArchive.maximumRowBytes)
                guard data[row.lowerBound] == 123 else { throw ContextEvidenceManifest.Failure.corrupt }
                observedRow?(row.count)
                let metric = try decoder.decode(GenerationPassMetrics.self, from: Data(data[row]))
                guard metric.number > 0, metric.backend.utf8.count <= 128, (metric.memoryDecisions?.count ?? 0) <= 128 else { throw ContextEvidenceManifest.Failure.corrupt }
                try builder.append(.init(metric: metric))
                cursor.whitespace(); guard cursor.offset < passes.upperBound else { throw ContextEvidenceManifest.Failure.corrupt }
                if data[cursor.offset] == 93 { break }
                try cursor.consume(44)
            }
        }
        try cursor.consume(93); guard cursor.offset == passes.upperBound else { throw ContextEvidenceManifest.Failure.corrupt }
        let evidence = try builder.finish()
        let recorded = (evidence?.count ?? 0) + builder.tail.count
        guard missing <= Int.max - recorded else { throw ContextEvidenceManifest.Failure.corrupt }
        var result = Self(runID: run, passes: builder.tail.map(\.metric), evidence: evidence)
        result.unavailablePasses = missing; result.evidenceFailure = failed
        completed = true; return result
    }
}

enum GenerationMetricsDiagnostics {
    static func write(_ metrics: GenerationRunMetrics, directory: URL? = nil, evidenceDirectory: URL? = nil) throws {
        if directory == nil, AppLaunchPolicy.isIsolatedTestHost(environment: ProcessInfo.processInfo.environment) { return }
        guard metrics.unavailablePasses == 0, metrics.evidence?.failure == nil else { throw ContextEvidenceManifest.Failure.unavailable }
        let root = directory ?? FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent(LocalChatStore.directoryName)
            .appendingPathComponent("Diagnostics/Generation", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
        let folder = Darwin.open(root.path, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)
        guard folder >= 0 else { throw ContextEvidenceManifest.Failure.storage }; defer { Darwin.close(folder) }
        let temporary = UUID().uuidString.lowercased() + ".partial"
        let descriptor = openat(folder, temporary, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0o600)
        guard descriptor >= 0 else { throw ContextEvidenceManifest.Failure.storage }
        let handle = FileHandle(fileDescriptor: descriptor, closeOnDealloc: true)
        defer { try? handle.close(); unlinkat(folder, temporary, 0) }
        let encoder = JSONEncoder(); encoder.outputFormatting = [.sortedKeys]
        try handle.write(contentsOf: Data("{\"version\":2,\"runID\":\"\(metrics.runID.uuidString)\",\"passes\":[".utf8))
        var first = true
        func append(_ metric: GenerationPassMetrics) throws {
            let data = try encoder.encode(metric)
            guard data.count <= ContextEvidenceArchive.maximumRowBytes else { throw ContextEvidenceManifest.Failure.corrupt }
            if !first { try handle.write(contentsOf: Data([44])) }; first = false
            try handle.write(contentsOf: data)
        }
        if let archive = metrics.evidence {
            var offset = 0
            while offset < archive.count {
                let page = try ContextEvidenceArchive.page(archive, offset: offset, directory: evidenceDirectory)
                for receipt in page { try append(receipt.metric) }
                offset += page.count
            }
        }
        for pass in metrics.passes { try append(pass) }
        try handle.write(contentsOf: Data("]}".utf8)); try handle.synchronize(); try handle.close()
        guard renameat(folder, temporary, folder, metrics.runID.uuidString + ".json") == 0 else { throw ContextEvidenceManifest.Failure.storage }
    }
    private static var managedDirectory: URL {
        FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent(LocalChatStore.directoryName).appendingPathComponent("Diagnostics/Generation", isDirectory: true)
    }
    static func writeManaged(_ metrics: GenerationRunMetrics, owner: UUID, directory: URL? = nil, evidenceDirectory: URL? = nil,
                             beforeExport: (@Sendable () throws -> Void)? = nil) throws {
        if directory == nil, AppLaunchPolicy.isIsolatedTestHost(environment: ProcessInfo.processInfo.environment) { return }
        guard metrics.evidence == nil || metrics.evidence?.owner == owner else { throw ContextEvidenceManifest.Failure.corrupt }
        let root = directory ?? managedDirectory
        try ContextEvidenceArchive.withRead(owner: owner, directory: evidenceDirectory) { check in
            try beforeExport?(); try check()
            try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
            let folder = Darwin.open(root.path, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)
            guard folder >= 0 else { throw ContextEvidenceManifest.Failure.storage }; defer { Darwin.close(folder) }
            guard mkdirat(folder, ".ownership", 0o700) == 0 || errno == EEXIST else { throw ContextEvidenceManifest.Failure.storage }
            let owners = openat(folder, ".ownership", O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)
            guard owners >= 0 else { throw ContextEvidenceManifest.Failure.storage }; defer { Darwin.close(owners) }
            let descriptor = openat(owners, metrics.runID.uuidString, O_WRONLY | O_CREAT | O_TRUNC | O_NOFOLLOW | O_CLOEXEC, 0o600)
            guard descriptor >= 0 else { throw ContextEvidenceManifest.Failure.storage }
            let handle = FileHandle(fileDescriptor: descriptor, closeOnDealloc: true)
            do { try handle.write(contentsOf: Data(owner.uuidString.utf8)); try handle.synchronize(); try handle.close() }
            catch { try? handle.close(); throw error }
            try check()
            try write(metrics, directory: root, evidenceDirectory: evidenceDirectory)
        }
    }
    static func eraseManaged(owners: Set<UUID>, directory: URL? = nil) throws {
        if directory == nil, AppLaunchPolicy.isIsolatedTestHost(environment: ProcessInfo.processInfo.environment) { return }
        let root = directory ?? managedDirectory, ownership = root.appendingPathComponent(".ownership", isDirectory: true)
        guard FileManager.default.fileExists(atPath: ownership.path) else { return }
        let folder = Darwin.open(ownership.path, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)
        guard folder >= 0 else { throw ContextEvidenceManifest.Failure.storage }; defer { Darwin.close(folder) }
        guard let entries = FileManager.default.enumerator(at: ownership, includingPropertiesForKeys: nil, options: [.skipsSubdirectoryDescendants]) else { throw ContextEvidenceManifest.Failure.storage }
        for case let file as URL in entries {
            guard let run = UUID(uuidString: file.lastPathComponent) else { continue }
            let data = try BoundedFileReader.read(at: file, maximumBytes: 64).data
            guard let owner = UUID(uuidString: String(decoding: data, as: UTF8.self)) else { throw ContextEvidenceManifest.Failure.corrupt }
            if owners.contains(owner) {
                let exported = root.appendingPathComponent(run.uuidString + ".json")
                if FileManager.default.fileExists(atPath: exported.path) { try FileManager.default.removeItem(at: exported) }
                try FileManager.default.removeItem(at: file)
            }
        }
    }
}

/// Preparation is off MainActor; persistence applies only encoded values after
/// the run owner has joined. Failure keeps previous numeric evidence intact.
enum ContextEvidencePersistence {
    struct Prepared: Sendable { let inspection: Data?; let metrics: Data?; let failed: Bool }
    /// A finished run that leaves no numeric export says why. The reason is a
    /// failure code or an error type name, never a path or any text of the run.
    private static func logFailure(_ stage: String, _ error: any Error) {
        let reason = (error as? ContextEvidenceManifest.Failure)?.rawValue ?? String(describing: type(of: error))
        Logger(subsystem: "io.github.abgitdev.llmmini", category: "GenerationDiagnostics").error(
            "Generation diagnostics not exported: stage=\(stage, privacy: .public) reason=\(reason, privacy: .public)")
    }
    static func prepare(_ inspection: ContextRunInspection, previousData: Data?, previousContextData: Data?,
                        owner: UUID, directory: URL? = nil, exports: URL? = nil,
                        legacyObserver: (@Sendable (Int) -> Void)? = nil) -> Prepared {
        var snapshot = inspection
        let encoder = JSONEncoder(), decoder = JSONDecoder()
        decoder.userInfo[ContextEvidenceArchive.ownerKey] = owner
        if let directory { decoder.userInfo[ContextEvidenceArchive.directoryKey] = directory }
        do {
            let previous = try previousData.map { try GenerationRunMetrics.decodeStored($0, owner: owner, directory: directory, observedRow: legacyObserver) }
            let oldContext = previousContextData.flatMap { try? decoder.decode(ContextRunInspection.self, from: $0) }
            let merged = try GenerationRunMetrics.merging(inspection, previous: previous, previousContext: oldContext, owner: owner, directory: directory)
            var metrics = try GenerationRunMetrics.compacting(merged, context: inspection, owner: owner, directory: directory)
            do { try GenerationMetricsDiagnostics.writeManaged(metrics, owner: owner, directory: exports, evidenceDirectory: directory) }
            catch { snapshot.evidenceFailure = true; metrics.evidenceFailure = true; logFailure("export", error) }
            for index in snapshot.passes.indices {
                let id = snapshot.passes[index].id
                if let number = metrics.passes.first(where: { $0.id == id })?.number { snapshot.passes[index].number = number }
                else if let evidence = metrics.evidence, let receipt = try ContextEvidenceArchive.receipt(evidence, id: id, directory: directory) { snapshot.passes[index].number = receipt.metric.number }
                else { throw ContextEvidenceManifest.Failure.corrupt }
            }
            snapshot.evidence = metrics.evidence; snapshot.generationMetrics = metrics.passes
            snapshot.omittedPasses = max(0, metrics.totalPassCount - snapshot.passes.count)
            var data = try encoder.encode(snapshot)
            while data.count > 1_024 * 1_024, snapshot.passes.count > 1 {
                snapshot.passes.removeFirst(); snapshot.omittedPasses += 1; data = try encoder.encode(snapshot)
            }
            guard data.count <= 1_024 * 1_024 else { throw ContextEvidenceManifest.Failure.corrupt }
            return .init(inspection: data, metrics: try encoder.encode(metrics), failed: snapshot.evidenceFailure == true)
        } catch {
            logFailure("history", error)
            snapshot.evidenceFailure = true
            var data = try? encoder.encode(snapshot)
            if (data?.count ?? Int.max) > 1_024 * 1_024 {
                snapshot.passes = []; snapshot.generationMetrics = []
                data = try? encoder.encode(snapshot)
            }
            return .init(inspection: data, metrics: nil, failed: true)
        }
    }
}

/// Wall-clock intervals, including host work between a tool result and the next
/// model receipt. Overlapping UI work never adds time to simultaneous compute.
struct AgentPassWallTime: Codable, Equatable, Sendable {
    enum Stage: String, CaseIterable, Codable, Sendable {
        case other, waitingForUI, toolExecution, persistence, contextBuild, prefill, decode, memoryWait, approvalWait
    }
    let intervalID: UUID
    let totalSeconds: Double
    let unattributedSeconds: Double
    let seconds: [String: Double]
    var line: String {
        "Pass wall " + Stage.allCases.map { String(format: "%@=%.4fs", $0.rawValue, seconds[$0.rawValue] ?? 0) }
            .joined(separator: " ") + String(format: " total=%.4fs unattributed=%.4fs", totalSeconds, unattributedSeconds)
    }
}

final class AgentPassWallClock: @unchecked Sendable {
    let id = UUID()
    typealias Stage = AgentPassWallTime.Stage
    final class Span: @unchecked Sendable {
        private let lock = NSLock()
        private var clock: AgentPassWallClock?
        private let stage: Stage
        fileprivate init(clock: AgentPassWallClock, stage: Stage) { self.clock = clock; self.stage = stage }
        func end(at time: Double = AgentPassWallClock.now) {
            let owner = lock.withLock { let owner = clock; clock = nil; return owner }
            owner?.end(stage, at: time)
        }
        deinit { end() }
    }
    private let lock = NSLock()
    private let started = AgentPassWallClock.now
    private var last = AgentPassWallClock.now
    private var active: [Stage: Int] = [.other: 1]
    private var seconds: [String: Double] = [:]
    private var closed = false
#if DEBUG
    @TaskLocal static var nowForTesting: (@Sendable () -> Double)?
#endif
    static var now: Double {
#if DEBUG
        if let nowForTesting { return nowForTesting() }
#endif
        return ProcessInfo.processInfo.systemUptime
    }

    /// Scalar totals and nesting counters, independent of token or
    /// retry count. Highest-priority active work owns each wall-clock instant.
    private func settle(at time: Double) {
        guard !closed else { return }
        let end = max(last, time)
        let stage = Stage.allCases.reversed().first { (active[$0] ?? 0) > 0 } ?? .other
        seconds[stage.rawValue, default: 0] += end - last
        last = end
    }
    func begin(_ stage: Stage, at time: Double = AgentPassWallClock.now) -> Span {
        lock.withLock {
            settle(at: time)
            active[stage, default: 0] += 1
        }
        return Span(clock: self, stage: stage)
    }
    private func end(_ stage: Stage, at time: Double) {
        lock.withLock { settle(at: time); active[stage] = max(0, (active[stage] ?? 0) - 1) }
    }
    func finish() { lock.withLock { settle(at: Self.now); closed = true } }
    func snapshot(at end: Double = AgentPassWallClock.now) -> AgentPassWallTime {
        lock.withLock {
            settle(at: end)
            let total = max(0, last - started)
            // The run owner explicitly measures residual host work as other.
            // Preserve a separate uncovered total for the interval boundary.
            let uncovered = max(0, total - seconds.values.reduce(0, +))
            return .init(intervalID: id, totalSeconds: total, unattributedSeconds: uncovered, seconds: seconds)
        }
    }
}

final class AgentPassTiming: @unchecked Sendable {
    private let lock = NSLock()
    private var value = AgentPassWallClock()
    var clock: AgentPassWallClock { lock.withLock { value } }
    func advance() -> AgentPassWallTime {
        lock.withLock {
            value.finish()
            let result = value.snapshot()
            value = AgentPassWallClock()
            return result
        }
    }
    deinit { value.finish() }
}

enum AgentPassTimingScope {
    @TaskLocal static var current: AgentPassTiming?
}

// Numeric-only, per-pass context receipts. Rendered text and source snippets
// never enter persistence or the UI. Unknown cached attribution is explicit.
enum ContextTokenCategory: String, Codable, CaseIterable, Sendable {
    case system, tools, skills, project, plan, messages, toolCalls, results, reasoning, other, cached, free
    var title: LocalizedStringKey {
        switch self {
        case .system: "System prompt"
        case .tools: "Tools (definitions)"
        case .skills: "Skills & guides"
        case .project: "Project memory (AGENTS.md / instructions)"
        case .plan: "Plan"
        case .messages: "Messages (user + model text)"
        case .toolCalls: "Tool calls"
        case .results: "Tool results"
        case .reasoning: "Reasoning kept in context"
        case .other: "Other"
        case .cached: "Cached context (unattributed)"
        case .free: "Free space"
        }
    }
}

struct ContextTokenBreakdown: Codable, Equatable, Sendable {
    var counts: [ContextTokenCategory: Int]
    let renderedTokens: Int
    let approximate: Bool
    let boundaryAdjustment: Int
    let usesEngineScaledCount: Bool
    var total: Int { counts.values.reduce(0, +) }

    /// Prepared-template/media tokens have no located system-text span.
    func addingSystemOverhead(_ tokens: Int) -> Self {
        guard tokens > 0 else { return self }
        var result = counts; result[.other, default: 0] += tokens
        return .init(counts: result, renderedTokens: renderedTokens + tokens,
                     approximate: approximate, boundaryAdjustment: boundaryAdjustment,
                     usesEngineScaledCount: usesEngineScaledCount)
    }

    /// ChatSession supplies only its new rendered tail. Its private KV prefix
    /// must never be presented as a scaled copy of that tail's categories.
    func includingCachedPrefix(promptTokens: Int) -> Self? {
        guard promptTokens >= renderedTokens else { return nil }
        var result = self
        if promptTokens > renderedTokens { result.counts[.cached] = promptTokens - renderedTokens }
        return result
    }
}

struct ContextTokenSnippet: Codable, Sendable {
    let text: String
    let category: ContextTokenCategory
    var priority: Int = 1
    var container: String? = nil
    /// Capture-order container. Alternate renderings and hints share one slot,
    /// so a message with reasoning does not evict several later messages.
    var messageIndex: Int? = nil
}

enum ContextTokenMeasurement {
    static let maximumRenderedBytes = 2 * 1_024 * 1_024
    static let maximumRanges = 512
    static let maximumCounterfactualBytes = 512 * 1_024
    static let maximumSnippets = 256
    static let maximumSnippetBytes = 2 * 1_024 * 1_024
    static let maximumSearchBytes = 64 * 1_024 * 1_024
    // A synchronous tokenizer call cannot be interrupted by the recorder's
    // finish deadline. Large fragments use byte attribution against the
    // engine's already measured total instead of leaving CPU work after finish.
    static let maximumEncodedFragmentBytes = 8 * 1_024

    /// All spans are UTF-8 byte ranges. Located, disjoint fragments are encoded
    /// once with the engine's own tokenizer; total encoded bytes never exceed
    /// the rendered prompt size. Optional comparisons are limited to 512 KiB.
    static func measure(rendered: String, promptTokens: Int, withoutTools: String?,
                        snippets: [ContextTokenSnippet], withoutReasoning: (() -> String?)? = nil,
                        encode: ((String) -> Int)? = nil, unprovenTools: Bool = false) -> ContextTokenBreakdown? {
        guard !Thread.isMainThread, !Task.isCancelled, promptTokens >= 0,
              rendered.utf8.count <= maximumRenderedBytes else { return nil }
        let actual = Data(rendered.utf8)
        let withinRenderLimit = actual.count <= maximumCounterfactualBytes
        var approximate = unprovenTools
        var ranges: [(Range<Int>, ContextTokenCategory)] = []
        if let withoutTools, withinRenderLimit {
            if let inserted = insertedBytes(actual: actual, comparison: Data(withoutTools.utf8)) {
                ranges.append((inserted, .tools))
            } else if withoutTools != rendered { approximate = true }
        }
        var snippetBytes = 0, searchBytes = 0
        let ranked = snippets.enumerated().sorted {
            if $0.element.priority != $1.element.priority { return $0.element.priority > $1.element.priority }
            if $0.element.text.utf8.count != $1.element.text.utf8.count { return $0.element.text.utf8.count > $1.element.text.utf8.count }
            return $0.offset < $1.offset
        }
        // Bound containers separately from their alternatives. Priority is
        // applied before either truncation; retain source order for locating
        // messages, then search hints only inside their located container.
        let groups = Dictionary(grouping: ranked.filter { $0.element.messageIndex != nil }, by: { $0.element.messageIndex! })
        let selectedGroups = groups.keys.sorted().prefix(maximumRanges)
        var selected: Set<Int> = []
        for index in selectedGroups {
            let group = groups[index]!
            selected.formUnion(group.prefix(maximumSnippets).map(\.offset))
            if group.count > maximumSnippets { approximate = true }
        }
        let standalone = ranked.filter { $0.element.messageIndex == nil }
        selected.formUnion(standalone.prefix(maximumSnippets).map(\.offset))
        if groups.count > maximumRanges || standalone.count > maximumSnippets { approximate = true }
        let ordered = ranked.filter { selected.contains($0.offset) }
        func find(_ pattern: Data, in bounds: Range<Int>) -> Range<Int>? {
            let limit = min(bounds.upperBound, bounds.lowerBound + maximumSearchBytes - searchBytes)
            guard limit > bounds.lowerBound else { approximate = true; return nil }
            let found = actual.range(of: pattern, in: bounds.lowerBound..<limit)
            searchBytes += (found?.upperBound ?? limit) - bounds.lowerBound
            if found == nil, limit < bounds.upperBound { approximate = true }
            return found
        }
        let candidates = ordered.map(\.element).filter { $0.category == .reasoning }.map(\.text)
        let reasoning = withinRenderLimit && !candidates.isEmpty ? withoutReasoning?() : nil
        var proof = reasoning.flatMap { reasoningDeletions(actual: actual, comparison: Data($0.utf8), candidates: candidates) }
        if let deleted = proof, deleted.contains(where: { removed in ranges.contains { $0.0.overlaps(removed) } }) { proof = nil }
        if reasoning != nil, reasoning != rendered, proof == nil { approximate = true }
        if let proof { ranges.append(contentsOf: proof.map { ($0, .reasoning) }) }
        var containers: [Int: Range<Int>] = [:]
        var containerCursor = 0, containerBytes = 0
        var argumentOrigin: Int?, argumentEnd = 0
        var argumentRanges: [Range<Int>] = []
        for index in selectedGroups {
            guard !Task.isCancelled else { return nil }
            // A template can unwrap a carried thought or omit <think> bodies.
            // The shortest ordinary alternative is the visible answer; prefer
            // it over repeatedly searching for absent carrier envelopes.
            let isArgument = groups[index]!.allSatisfy { $0.element.category == .toolCalls }
            if isArgument {
                if argumentOrigin == nil { argumentOrigin = containerCursor; argumentEnd = containerCursor; argumentRanges = [] }
            } else if argumentOrigin != nil {
                containerCursor = max(containerCursor, argumentEnd); argumentOrigin = nil
            }
            let alternatives = groups[index]!.filter { selected.contains($0.offset) && $0.element.priority == 1 }
                .sorted { $0.element.text.utf8.count < $1.element.text.utf8.count }
            var argumentMatch: Range<Int>?
            for candidate in alternatives where !candidate.element.text.isEmpty {
                let size = candidate.element.text.utf8.count
                guard size <= maximumSnippetBytes - containerBytes else { approximate = true; break }
                containerBytes += size
                let pattern = Data(candidate.element.text.utf8)
                var start = isArgument ? argumentOrigin! : containerCursor
                while start < actual.count, let found = find(pattern, in: start..<actual.count) {
                    if let occupied = ranges.first(where: { $0.1 == .reasoning && $0.0.lowerBound <= found.lowerBound && $0.0.upperBound >= found.upperBound }) {
                        start = max(found.upperBound, occupied.0.upperBound); continue
                    }
                    if isArgument, let occupied = argumentRanges.first(where: { $0.overlaps(found) }) {
                        start = max(found.upperBound, occupied.upperBound); continue
                    }
                    if isArgument {
                        if argumentMatch == nil || found.lowerBound < argumentMatch!.lowerBound { argumentMatch = found }
                    } else {
                        containers[index] = found; containerCursor = found.upperBound
                    }
                    break
                }
                if containers[index] != nil { break }
            }
            if let found = argumentMatch {
                containers[index] = found; argumentEnd = max(argumentEnd, found.upperBound); argumentRanges.append(found)
            }
            if isArgument, containers[index] == nil { approximate = true }
        }
        for (_, snippet) in ordered where !snippet.text.isEmpty {
            guard !Task.isCancelled else { return nil }
            let size = snippet.text.utf8.count + (snippet.container?.utf8.count ?? 0)
            guard size <= maximumSnippetBytes - snippetBytes else { approximate = true; continue }
            snippetBytes += size
            let pattern = Data(snippet.text.utf8)
            let bounds: Range<Int>
            if snippet.category == .reasoning {
                if proof == nil, find(pattern, in: 0..<actual.count) != nil { approximate = true }
                continue
            } else if let index = snippet.messageIndex {
                guard let found = containers[index] else { continue }
                bounds = found
            } else if let container = snippet.container {
                guard let found = find(Data(container.utf8), in: 0..<actual.count) else { continue }
                bounds = found
            } else { bounds = 0..<actual.count }
            var start = bounds.lowerBound
            while start < bounds.upperBound {
                guard !Task.isCancelled else { return nil }
                guard ranges.count < maximumRanges else { approximate = true; break }
                guard let match = find(pattern, in: start..<bounds.upperBound) else { break }
                var fragments = [match]
                for (occupied, _) in ranges {
                    fragments = fragments.flatMap { fragment -> [Range<Int>] in
                        guard fragment.overlaps(occupied) else { return [fragment] }
                        var uncovered: [Range<Int>] = []
                        if fragment.lowerBound < occupied.lowerBound { uncovered.append(fragment.lowerBound..<min(fragment.upperBound, occupied.lowerBound)) }
                        if fragment.upperBound > occupied.upperBound { uncovered.append(max(fragment.lowerBound, occupied.upperBound)..<fragment.upperBound) }
                        return uncovered
                    }
                }
                guard ranges.count + fragments.count <= maximumRanges else { approximate = true; break }
                ranges.append(contentsOf: fragments.map { ($0, snippet.category) })
                start = match.upperBound
            }
        }
        ranges.sort { $0.0.lowerBound < $1.0.lowerBound }
        var merged: [(Range<Int>, ContextTokenCategory)] = []
        for (range, category) in ranges {
            if let last = merged.last, last.1 == category, last.0.upperBound == range.lowerBound {
                merged[merged.count - 1] = (last.0.lowerBound..<range.upperBound, category)
            } else { merged.append((range, category)) }
        }
        ranges = merged
        var largestFragment = 0, end = 0
        for (range, _) in ranges {
            largestFragment = max(largestFragment, range.lowerBound - end, range.count)
            end = range.upperBound
        }
        largestFragment = max(largestFragment, actual.count - end)
        if largestFragment > maximumEncodedFragmentBytes, encode != nil,
           ranges.count == 1, let only = ranges.first, only.0 == 0..<actual.count {
            // The entire rendered input has one proven owner. Its count is
            // exactly the engine total; no second tokenization is necessary.
            return .init(counts: [only.1: promptTokens], renderedTokens: promptTokens,
                approximate: approximate, boundaryAdjustment: 0, usesEngineScaledCount: false)
        }
        let boundedEncode = largestFragment <= maximumEncodedFragmentBytes ? encode : nil
        var weights: [ContextTokenCategory: Int] = [:]
        func add(_ bytes: Range<Int>, _ category: ContextTokenCategory) -> Bool {
            guard !bytes.isEmpty else { return true }
            guard !Task.isCancelled else { return false }
            if let boundedEncode {
                guard let text = String(data: actual[bytes], encoding: .utf8) else { return false }
                weights[category, default: 0] += max(0, boundedEncode(text))
            } else {
                weights[category, default: 0] += bytes.count
            }
            return true
        }
        var cursor = 0
        for (range, category) in ranges {
            guard add(cursor..<range.lowerBound, .other), add(range, category) else { return nil }
            cursor = range.upperBound
        }
        guard add(cursor..<actual.count, .other) else { return nil }
        let measured = weights.values.reduce(0, +)
        return .init(counts: reconcile(weights, total: promptTokens), renderedTokens: promptTokens,
            approximate: boundedEncode == nil || approximate || measured != promptTokens,
            boundaryAdjustment: boundedEncode == nil ? 0 : promptTokens - measured, usesEngineScaledCount: boundedEncode == nil)
    }

    /// Prove the unique union of complete literal removals. Every byte outside
    /// that union must survive unchanged in the single counterfactual render.
    static func reasoningDeletions(actual: Data, comparison: Data, candidates: [String]) -> [Range<Int>]? {
        guard actual != comparison else { return [] }
        guard comparison.count < actual.count, candidates.count <= maximumSnippets else { return nil }
        var intervals: Set<Range<Int>> = [], patterns: Set<Data> = []
        var sourceBytes = 0, searched = 0
        for candidate in candidates where !candidate.isEmpty {
            let pattern = Data(candidate.utf8)
            guard sourceBytes <= maximumSnippetBytes - pattern.count else { return nil }
            sourceBytes += pattern.count
            guard patterns.insert(pattern).inserted else { continue }
            var start = 0
            while start < actual.count {
                let size = actual.count - start
                guard searched <= maximumSearchBytes - size else { return nil }
                searched += size
                guard let found = actual.range(of: pattern, in: start..<actual.count) else { break }
                intervals.insert(found)
                guard intervals.count <= maximumRanges else { return nil }
                // Overlaps matter: deleting either x in xx -> x is ambiguous.
                start = found.lowerBound + 1
            }
        }
        guard !intervals.isEmpty else { return nil }
        let byStart = Dictionary(grouping: intervals, by: \.lowerBound)
        let positions = Set(intervals.flatMap { [$0.lowerBound, $0.upperBound] } + [0, actual.count]).sorted()
        struct Path { var deleted: [Range<Int>]; var ambiguous = false }
        var states: [Int: [Int: Path]] = [0: [0: Path(deleted: [])]]
        var stateCount = 1, comparedBytes = 0
        func merge(_ path: Path, at a: Int, _ b: Int) -> Bool {
            if var existing = states[a]?[b] {
                existing.ambiguous = existing.ambiguous || path.ambiguous || existing.deleted != path.deleted
                states[a]?[b] = existing
            } else {
                stateCount += 1
                guard stateCount <= 4_096 else { return false }
                states[a, default: [:]][b] = path
            }
            return true
        }
        for (index, a) in positions.enumerated() {
            guard !Task.isCancelled else { return nil }
            guard let incoming = states[a] else { continue }
            for (b, path) in incoming {
                if index + 1 < positions.count {
                    let next = positions[index + 1], size = next - a
                    if size <= comparison.count - b {
                        guard comparedBytes <= maximumSearchBytes - size else { return nil }
                        comparedBytes += size
                        if actual[a..<next] == comparison[b..<(b + size)], !merge(path, at: next, b + size) { return nil }
                    }
                }
                for removed in byStart[a] ?? [] {
                    var next = path
                    if let last = next.deleted.last, last.upperBound == removed.lowerBound {
                        next.deleted[next.deleted.count - 1] = last.lowerBound..<removed.upperBound
                    } else { next.deleted.append(removed) }
                    guard merge(next, at: removed.upperBound, b) else { return nil }
                }
            }
        }
        guard let proof = states[actual.count]?[comparison.count], !proof.ambiguous else { return nil }
        return proof.deleted
    }

    static func withoutThinkingBodies(_ text: String) -> String {
        var rest = text[...], result = ""
        while let opening = rest.range(of: "<think>"),
              let closing = rest.range(of: "</think>", range: opening.upperBound..<rest.endIndex) {
            result += rest[..<opening.upperBound]; result += "</think>"
            rest = rest[closing.upperBound...]
        }
        result += rest
        return result
    }

    /// A whole, contiguous deletion proof. Never return a partial UTF-8 scalar.
    static func insertedBytes(actual: Data, comparison: Data) -> Range<Int>? {
        guard actual != comparison, comparison.count <= actual.count else { return nil }
        let a = [UInt8](actual), b = [UInt8](comparison)
        var start = 0, endA = a.count, endB = b.count
        while start < min(a.count, b.count), a[start] == b[start] { start += 1 }
        while start > 0, (start < a.count && a[start] & 0xc0 == 0x80) || (start < b.count && b[start] & 0xc0 == 0x80) { start -= 1 }
        while endA > start, endB > start, a[endA - 1] == b[endB - 1] { endA -= 1; endB -= 1 }
        while endA < a.count, a[endA] & 0xc0 == 0x80 { endA += 1; endB += 1 }
        guard start == endB, start < endA,
              actual[..<start] + actual[endA...] == comparison else { return nil }
        return start..<endA
    }

    static func reconcile(_ weights: [ContextTokenCategory: Int], total: Int) -> [ContextTokenCategory: Int] {
        let sum = weights.values.reduce(0, +)
        guard sum > 0 else { return total > 0 ? [.other: total] : [:] }
        var result: [ContextTokenCategory: Int] = [:]
        var fractions: [(ContextTokenCategory, Double)] = []
        for kind in ContextTokenCategory.allCases {
            guard let weight = weights[kind], weight > 0 else { continue }
            let share = Double(weight) / Double(sum) * Double(total)
            result[kind] = Int(share.rounded(.down))
            fractions.append((kind, share - share.rounded(.down)))
        }
        fractions.sort { $0.1 == $1.1 ? $0.0.rawValue < $1.0.rawValue : $0.1 > $1.1 }
        let remaining = total - result.values.reduce(0, +)
        for item in fractions.prefix(max(0, remaining)) { result[item.0, default: 0] += 1 }
        return result.filter { $0.value > 0 }
    }
}

/// Read-only projection of the same trigger functions used at admission. It
/// cannot initiate compaction or alter its policy, output budget or hysteresis.
enum ContextCompactionCountdown {
    static func agent(window: Int?, ratio: Double, lastCompactedPromptTokens: Int?) -> Int? {
        guard let window, window > 0,
              let soft = AgentMeasuredTranscriptPolicy.nextSoftTrigger(window: window, ratio: ratio,
                  lastCompactedPromptTokens: lastCompactedPromptTokens) else { return nil }
        let strict = lastCompactedPromptTokens.map { $0 >= 0 } == true
        return min(window, strict && soft < Int.max ? soft + 1 : soft)
    }
    static func chat(window: Int?, enabled: Bool, ratio: Double, reservedOutput: Int,
                     sourceMessages: Int) -> Int? {
        guard enabled, sourceMessages >= ContextCompactionPolicy.minimumSourceMessages else { return nil }
        return ContextCompactionPolicy.triggerTokenLimit(contextLimit: window,
            triggerRatio: ratio, reservedOutputTokens: reservedOutput)
    }
}

/// Optional diagnostic data must never make an otherwise valid worker request
/// exceed its transport budget. Whole messages are already present in the wire.
enum ContextTokenWireHints {
    static func adding(to body: [String: Any], snippets: [ContextTokenSnippet],
                       maximumBytes: Int = 8 * 1_024 * 1_024) -> [String: Any] {
        guard let base = try? JSONSerialization.data(withJSONObject: body, options: [.sortedKeys]),
              maximumBytes - base.count > 512 else { return body }
        var remaining = min(128 * 1_024, maximumBytes - base.count - 512)
        var selected: [Any] = []
        var omitted = false
        let candidates = snippets.filter { $0.priority > 1 }
            .sorted { $0.priority > $1.priority }
        for snippet in candidates.prefix(256) {
            guard snippet.text.utf8.count <= 32 * 1_024,
                  (snippet.container?.utf8.count ?? 0) <= 16 * 1_024,
                  let encoded = try? JSONEncoder().encode(snippet), encoded.count + 2 <= remaining,
                  let value = try? JSONSerialization.jsonObject(with: encoded) else { omitted = true; continue }
            selected.append(value); remaining -= encoded.count + 2
        }
        if candidates.count > 256 { omitted = true }
        var enriched = body
        enriched["context_snippets"] = selected
        enriched["context_hints_omitted"] = omitted
        guard let encoded = try? JSONSerialization.data(withJSONObject: enriched, options: [.sortedKeys]),
              encoded.count <= maximumBytes else { return body }
        return enriched
    }
}
