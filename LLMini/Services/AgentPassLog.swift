import Darwin
import Foundation
import OSLog
import os

/// One line of the per-pass log (harness spec 8.3). Numbers, codes, tool names and
/// digests only: no prompt text, no file contents, no paths. The run's transcript
/// keeps the text; this line says what the pass cost and what the harness saw.
struct AgentPassLogRecord: Codable, Equatable, Sendable {
    struct Tool: Codable, Equatable, Sendable {
        var name: String
        var ok: Bool
        /// `ToolOutcomeKind` raw value.
        var outcome: String
        var durationSeconds: Double?
        /// The tool's output before and after the app shaped it for the model, in
        /// tokens estimated from UTF-8 bytes (4 bytes a token) unless measured.
        var outputTokensRaw: Int?
        var outputTokensShown: Int?
        /// Step fingerprint (spec 5.1): `action_key`, `obs_key`, `err_sig` digests,
        /// and the project's `state_hash` after the call.
        var actionKey: String?
        var observationKey: String?
        var errorSignature: [String]?
        var stateHash: String?
        /// Set when the harness answered this call itself instead of running it.
        var answeredByHarness: String?

        enum CodingKeys: String, CodingKey {
            case name, ok, outcome
            case durationSeconds = "dur_s"
            case outputTokensRaw = "out_tokens_raw"
            case outputTokensShown = "out_tokens_shown"
            case actionKey = "action_key"
            case observationKey = "obs_key"
            case errorSignature = "err_sig"
            case stateHash = "state_hash"
            case answeredByHarness = "answered_by_harness"
        }
    }

    /// Loop detectors (spec 5.2, 8.3): each one's current count, the ladder level
    /// this pass reached, and what acted. Encoded flat, as the spec shows it:
    /// `{"D1": 0, "D2": 2, "level": 0, "fired": []}`.
    struct Detector: Codable, Equatable, Sendable {
        var counts: [String: Int] = [:]
        var level = 0
        /// The detector and level that acted on this pass, e.g. `D1/L1`.
        var fired: [String] = []

        init(counts: [String: Int] = [:], level: Int = 0, fired: [String] = []) {
            self.counts = counts; self.level = level; self.fired = fired
        }

        private struct Key: CodingKey {
            var stringValue: String
            var intValue: Int? { nil }
            init(stringValue: String) { self.stringValue = stringValue }
            init?(intValue: Int) { nil }
        }

        func encode(to encoder: Encoder) throws {
            var container = encoder.container(keyedBy: Key.self)
            for (key, value) in counts { try container.encode(value, forKey: Key(stringValue: key)) }
            try container.encode(level, forKey: Key(stringValue: "level"))
            try container.encode(fired, forKey: Key(stringValue: "fired"))
        }

        init(from decoder: Decoder) throws {
            let container = try decoder.container(keyedBy: Key.self)
            level = try container.decodeIfPresent(Int.self, forKey: Key(stringValue: "level")) ?? 0
            fired = try container.decodeIfPresent([String].self, forKey: Key(stringValue: "fired")) ?? []
            for key in container.allKeys where key.stringValue != "level" && key.stringValue != "fired" {
                counts[key.stringValue] = try container.decode(Int.self, forKey: key)
            }
        }
    }

    var event = "pass"
    var step: Int
    var at: Date
    /// `plan` | `fix` | `act` (spec 7.2), decided by the harness from the run's state.
    var phase: String
    var contextTokens: Int?
    var cachedTokens: Int?
    var prefillTokens: Int?
    var prefillSeconds: Double?
    /// `rebase` | `image` | `prefix_changed` | `evicted` | `unsupported` | `cold` | nil.
    var cacheMissReason: String?
    /// The engine's own code for the miss (`history[2]/user`, `cache/reuse-unsupported`…).
    var cacheMissDetail: String?
    var generatedTokens: Int?
    var reasoningTokens: Int?
    var answerTokens: Int?
    var reasoningBudget: Int?
    var reasoningEnd: String?
    var decodeTokensPerSecond: Double?
    var draftedTokens: Int?
    var acceptedTokens: Int?
    /// Share of drafted tokens accepted, per draft position (p1, p2, …).
    var mtpAccept: [Double]?
    /// Digest of the prompt's fixed head: system text, tool schemas, the task.
    var prefixSHA1: String?
    var backend: String?
    var wallSeconds: Double?
    var completed: Bool
    /// `text_key` of the pass: its answer and calls, without the reasoning.
    var textKey: String?
    var tools: [Tool] = []
    var detector = Detector()
    /// This pass read its prompt after a compaction (a rebase, spec 6).
    var rebase = false

    enum CodingKeys: String, CodingKey {
        case event, step, at, phase, backend, completed, tools, detector, rebase
        case contextTokens = "ctx_tokens"
        case cachedTokens = "cached_tokens"
        case prefillTokens = "prefill_tokens"
        case prefillSeconds = "prefill_s"
        case cacheMissReason = "cache_miss_reason"
        case cacheMissDetail = "cache_miss_detail"
        case generatedTokens = "gen_tokens"
        case reasoningTokens = "reasoning_tokens"
        case answerTokens = "answer_tokens"
        case reasoningBudget = "reasoning_budget"
        case reasoningEnd = "reasoning_end"
        case decodeTokensPerSecond = "decode_tps"
        case draftedTokens = "drafted_tokens"
        case acceptedTokens = "accepted_tokens"
        case mtpAccept = "mtp_accept"
        case prefixSHA1 = "prefix_sha1"
        case wallSeconds = "wall_s"
        case textKey = "text_key"
    }

    /// Every key is written, an unknown value as `null` (spec 8.3 shows the keys
    /// even when a pass has no value for them).
    func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(event, forKey: .event); try c.encode(step, forKey: .step); try c.encode(at, forKey: .at)
        try c.encode(phase, forKey: .phase); try c.encode(completed, forKey: .completed)
        try c.encode(tools, forKey: .tools); try c.encode(detector, forKey: .detector); try c.encode(rebase, forKey: .rebase)
        try c.encode(contextTokens, forKey: .contextTokens); try c.encode(cachedTokens, forKey: .cachedTokens)
        try c.encode(prefillTokens, forKey: .prefillTokens); try c.encode(prefillSeconds, forKey: .prefillSeconds)
        try c.encode(cacheMissReason, forKey: .cacheMissReason); try c.encode(cacheMissDetail, forKey: .cacheMissDetail)
        try c.encode(generatedTokens, forKey: .generatedTokens); try c.encode(reasoningTokens, forKey: .reasoningTokens)
        try c.encode(answerTokens, forKey: .answerTokens); try c.encode(reasoningBudget, forKey: .reasoningBudget)
        try c.encode(reasoningEnd, forKey: .reasoningEnd); try c.encode(decodeTokensPerSecond, forKey: .decodeTokensPerSecond)
        try c.encode(draftedTokens, forKey: .draftedTokens); try c.encode(acceptedTokens, forKey: .acceptedTokens)
        try c.encode(mtpAccept, forKey: .mtpAccept); try c.encode(prefixSHA1, forKey: .prefixSHA1)
        try c.encode(backend, forKey: .backend); try c.encode(wallSeconds, forKey: .wallSeconds)
        try c.encode(textKey, forKey: .textKey)
    }
}

extension AgentPassLogRecord {
    /// The spec's cache-miss vocabulary (`rebase`, `image`, `prefix_changed`,
    /// `evicted`) from the engine's own codes, plus `cold` for the first read and
    /// `unsupported` where the backend cannot reuse a cache at all.
    static func cacheMissReason(_ pass: ContextPassInspection, afterRebase: Bool = false) -> String? {
        let reread = (pass.evaluatedTokens ?? 0) > 0 && (pass.reusedTokens ?? 0) == 0
        if (pass.compactionReuse != nil || afterRebase), pass.compactionReuse?.fullRead != nil || reread { return "rebase" }
        if pass.launchImageFullRead != nil { return "image" }
        guard let segment = pass.cacheInvalidationSegment else {
            // GGUF reads a picture pass whole without naming a segment.
            if pass.mediaCount > 0, reread { return "image" }
            return nil
        }
        let code = segment.lowercased()
        if code.contains("cold start") { return "cold" }
        if code.contains("reuse-unsupported") || code.contains("reuse-disabled") { return "unsupported" }
        if code.contains("visual") || code.contains("image") { return "image" }
        if afterRebase || pass.compactionReuse != nil { return "rebase" }
        if code.hasPrefix("history[") || code.hasPrefix("template/") || code == "generation-tail" || code.contains("changed")
            || code.contains("prefix diverged") || code.contains("rewind") || code.contains("checkpoint") {
            return "prefix_changed"
        }
        return "evicted"
    }
}

/// The run's end (spec 8.3, last bullet): where the time went and what fired.
struct AgentPassLogSummary: Codable, Equatable, Sendable {
    var event = "summary"
    var at: Date
    var status: String
    var passes: Int
    var wallSeconds: Double
    var secondsByPhase: [String: Double]
    var passesByPhase: [String: Int]
    var reasoningTokens: Int
    var answerTokens: Int
    var prefillTokens: Int
    var prefillSeconds: Double
    var decodeSeconds: Double
    var cacheMisses: [String: Int]
    var detectorFirings: [String: Int]
    var toolCalls: Int
    var failedToolCalls: Int
    var rebases: Int
    var emptyTests: Int? = nil

    enum CodingKeys: String, CodingKey {
        case event, at, status, passes, rebases
        case wallSeconds = "wall_s"
        case secondsByPhase = "seconds_by_phase"
        case passesByPhase = "passes_by_phase"
        case reasoningTokens = "reasoning_tokens"
        case answerTokens = "answer_tokens"
        case prefillTokens = "prefill_tokens"
        case prefillSeconds = "prefill_s"
        case decodeSeconds = "decode_s"
        case cacheMisses = "cache_misses"
        case detectorFirings = "detector_firings"
        case toolCalls = "tool_calls"
        case failedToolCalls = "failed_tool_calls"
        case emptyTests = "empty_tests"
    }
}

/// Appends the per-pass log of one Agent run: `Diagnostics/Passes/<chat>/<run>.jsonl`
/// in the app's support folder. Every tool call and every pass is a line written
/// and flushed when it is known, on the log's own queue (never the main actor),
/// so a run that crashes or is stopped keeps every step before it (the run
/// state's tool history is bounded for the transcript; this log is not).
/// Erased with the chat (`erase(owners:)`).
final class AgentPassLog: @unchecked Sendable {
    let url: URL
    private let lock = NSLock()
    private let queue = DispatchQueue(label: "io.github.abgitdev.llmmini.pass-log", qos: .utility)
    private var handle: FileHandle?
    private var summary: AgentPassLogSummary
    private let started: Date
    private var finished = false
    private static let logger = Logger(subsystem: "io.github.abgitdev.llmmini", category: "AgentPassLog")
    private let encoder: JSONEncoder = {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        encoder.dateEncodingStrategy = .iso8601
        return encoder
    }()

    static let directoryEnvironmentKey = "LLMINI_PASS_LOG_DIRECTORY"

    static var defaultDirectory: URL {
        FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent(LocalChatStore.directoryName)
            .appendingPathComponent("Diagnostics/Passes", isDirectory: true)
    }

    /// Nil when the log is off, or in a test host that names no directory.
    static func open(runID: UUID, owner: UUID, configuration: AgentHarnessConfiguration.PassLog,
                     directory: URL? = nil, environment: [String: String] = ProcessInfo.processInfo.environment,
                     header: [String: String] = [:], now: Date = .now) -> AgentPassLog? {
        guard configuration.enabled else { return nil }
        let root: URL
        if let directory { root = directory }
        else if let named = environment[directoryEnvironmentKey], !named.isEmpty { root = URL(fileURLWithPath: named, isDirectory: true) }
        else if AppLaunchPolicy.isIsolatedTestHost(environment: environment) { return nil }
        else { root = defaultDirectory }
        let folder = root.appendingPathComponent(owner.uuidString.lowercased(), isDirectory: true)
        let name = runID.uuidString.lowercased() + ".jsonl"
        do {
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
            if directory == nil, root != defaultDirectory { environmentFolders.withLock { _ = $0.insert(folder) } }
            prune(root: root, keeping: configuration.keptRuns, sparing: folder.appendingPathComponent(name))
            let url = folder.appendingPathComponent(name)
            let descriptor = Darwin.open(url.path, O_WRONLY | O_CREAT | O_APPEND | O_NOFOLLOW | O_CLOEXEC, 0o600)
            guard descriptor >= 0 else { return nil }
            let log = AgentPassLog(url: url, handle: FileHandle(fileDescriptor: descriptor, closeOnDealloc: true), now: now)
            var line = header
            line["event"] = "run"; line["run"] = runID.uuidString.lowercased()
            if let data = try? JSONSerialization.data(withJSONObject: line, options: [.sortedKeys, .withoutEscapingSlashes]) {
                log.enqueue(data)
            }
            return log
        } catch {
            logger.error("Pass log not opened: \(String(describing: type(of: error)), privacy: .public)")
            return nil
        }
    }

    private init(url: URL, handle: FileHandle, now: Date) {
        self.url = url; self.handle = handle; started = now
        summary = .init(at: now, status: "running", passes: 0, wallSeconds: 0, secondsByPhase: [:], passesByPhase: [:],
                        reasoningTokens: 0, answerTokens: 0, prefillTokens: 0, prefillSeconds: 0, decodeSeconds: 0,
                        cacheMisses: [:], detectorFirings: [:], toolCalls: 0, failedToolCalls: 0, rebases: 0)
    }

    /// One tool call, the moment it has a result (spec 8.3: every event at once).
    func appendTool(_ tool: AgentPassLogRecord.Tool, pass: Int, at: Date) {
        struct Line: Encodable {
            var event = "tool"
            var pass: Int
            var at: Date
            var tool: AgentPassLogRecord.Tool
        }
        let open = lock.withLock { () -> Bool in
            guard !finished else { return false }
            summary.toolCalls += 1
            if !tool.ok { summary.failedToolCalls += 1 }
            return true
        }
        guard open else { return }
        encodeAndEnqueue(Line(pass: pass, at: at, tool: tool))
    }

    func append(_ record: AgentPassLogRecord) {
        let open = lock.withLock { () -> Bool in
            guard !finished else { return false }
            summary.passes += 1
            summary.passesByPhase[record.phase, default: 0] += 1
            summary.secondsByPhase[record.phase, default: 0] += record.wallSeconds ?? 0
            summary.reasoningTokens += record.reasoningTokens ?? 0
            summary.answerTokens += record.answerTokens ?? 0
            summary.prefillTokens += record.prefillTokens ?? 0
            summary.prefillSeconds += record.prefillSeconds ?? 0
            summary.decodeSeconds += record.generatedTokens.flatMap { tokens in
                record.decodeTokensPerSecond.map { $0 > 0 ? Double(tokens) / $0 : 0 } } ?? 0
            if let reason = record.cacheMissReason { summary.cacheMisses[reason, default: 0] += 1 }
            for fired in record.detector.fired { summary.detectorFirings[fired, default: 0] += 1 }
            if record.rebase { summary.rebases += 1 }
            return true
        }
        guard open else { return }
        encodeAndEnqueue(record)
    }

    func noteEmptyTestsAtFinish(_ count: Int?) {
        lock.withLock {
            if !finished { summary.emptyTests = count }
        }
    }

    func finish(status: String, now: Date = .now) {
        let final = lock.withLock { () -> AgentPassLogSummary? in
            guard !finished else { return nil }
            finished = true
            summary.status = status; summary.at = now
            summary.wallSeconds = now.timeIntervalSince(started)
            return summary
        }
        guard let final, let data = try? encoder.encode(final) else { return }
        enqueue(data)
        queue.async { [self] in
            lock.withLock { try? handle?.close(); handle = nil }
        }
    }

    /// Waits until every line handed to the log is on disk (tests, shutdown).
    func flush() { queue.sync {} }

    var currentSummary: AgentPassLogSummary { lock.withLock { summary } }

    private func encodeAndEnqueue<T: Encodable>(_ value: T) {
        guard let data = try? encoder.encode(value) else { return }
        enqueue(data)
    }

    private func enqueue(_ data: Data) {
        queue.async { [self] in
            var line = data
            line.append(0x0A)
            lock.withLock {
                guard let handle else { return }
                do { try handle.write(contentsOf: line); try handle.synchronize() }
                catch {
                    Self.logger.error("Pass log stopped: \(String(describing: type(of: error)), privacy: .public)")
                    try? handle.close(); self.handle = nil
                }
            }
        }
    }

    /// Keeps the newest `keeping` logs across all chats: only `<uuid>/<uuid>.jsonl`
    /// files are ever touched, never the log being opened, and emptied folders go.
    private static func prune(root: URL, keeping: Int, sparing: URL) {
        guard keeping > 0, let owners = try? FileManager.default.contentsOfDirectory(
            at: root, includingPropertiesForKeys: [.isSymbolicLinkKey], options: [.skipsHiddenFiles]) else { return }
        var logs: [(url: URL, date: Date)] = []
        for owner in owners where UUID(uuidString: owner.lastPathComponent) != nil {
            guard (try? owner.resourceValues(forKeys: [.isSymbolicLinkKey]).isSymbolicLink) != true,
                  let files = try? FileManager.default.contentsOfDirectory(
                    at: owner, includingPropertiesForKeys: [.contentModificationDateKey], options: [.skipsHiddenFiles]) else { continue }
            if files.isEmpty, owner.standardizedFileURL != sparing.deletingLastPathComponent().standardizedFileURL {
                try? FileManager.default.removeItem(at: owner)
                continue
            }
            for file in files where file.pathExtension == "jsonl"
                && UUID(uuidString: file.deletingPathExtension().lastPathComponent) != nil
                && file.standardizedFileURL != sparing.standardizedFileURL {
                let date = (try? file.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .distantPast
                logs.append((file, date))
            }
        }
        guard logs.count >= keeping else { return }
        for old in logs.sorted(by: { $0.date > $1.date }).dropFirst(keeping - 1) { try? FileManager.default.removeItem(at: old.url) }
    }

    /// The chat folders this process wrote under `LLMINI_PASS_LOG_DIRECTORY`.
    /// Erasing removes exactly these; the rest of a folder the user named is
    /// left alone.
    private static let environmentFolders = OSAllocatedUnfairLock<Set<URL>>(initialState: [])

    private static func eraseEnvironmentFolders(where includes: (UUID) -> Bool) throws {
        for folder in environmentFolders.withLock({ $0 }) {
            guard let owner = UUID(uuidString: folder.lastPathComponent), includes(owner) else { continue }
            if FileManager.default.fileExists(atPath: folder.path) { try FileManager.default.removeItem(at: folder) }
            environmentFolders.withLock { _ = $0.remove(folder) }
        }
    }

    /// The chat's logs go with the chat. Throws when a folder that exists cannot
    /// be removed, so the chat stays for another attempt.
    static func erase(owners: Set<UUID>, directory: URL? = nil,
                      environment: [String: String] = ProcessInfo.processInfo.environment) throws {
        if directory == nil { try eraseEnvironmentFolders { owners.contains($0) } }
        let root: URL
        if let directory { root = directory }
        else if AppLaunchPolicy.isIsolatedTestHost(environment: environment) { return }
        else { root = defaultDirectory }
        for owner in owners {
            let folder = root.appendingPathComponent(owner.uuidString.lowercased(), isDirectory: true)
            guard FileManager.default.fileExists(atPath: folder.path) else { continue }
            try FileManager.default.removeItem(at: folder)
        }
    }

    /// Every chat's logs (Erase All).
    static func eraseAll(directory: URL? = nil, environment: [String: String] = ProcessInfo.processInfo.environment) throws {
        if directory == nil { try eraseEnvironmentFolders { _ in true } }
        let root: URL
        if let directory { root = directory }
        else if AppLaunchPolicy.isIsolatedTestHost(environment: environment) { return }
        else { root = defaultDirectory }
        guard FileManager.default.fileExists(atPath: root.path) else { return }
        try FileManager.default.removeItem(at: root)
    }
}
