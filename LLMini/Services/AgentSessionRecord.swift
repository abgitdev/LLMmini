import Foundation
import CryptoKit

/// The in-run compaction that leaves a prompt cheap to read again.
///
/// A model whose cache cannot rewind (the Qwen 3.5/3.6 hybrids) reads every
/// token after the first change again. The old compaction kept every exchange
/// in a shortened form and changed the conversation right after the task, so
/// the pass after it read 35-53K tokens again. This one keeps the head of the
/// prompt byte-identical (system text, tool definitions, the conversation
/// before the task and the task message) and replaces everything after the
/// task with one app-written session record and the last few turns.
///
/// Pure: rows in, a plan out. `AgentMeasuredTranscriptPolicy` applies a plan
/// to MLX and GGUF messages and measures it with the real tokenizer.
enum AgentSessionRecord {
    // MARK: Size

    /// "About 12K tokens or 20 % of the window, whichever is larger."
    static let minimumTargetTokens = 12_000
    static let targetWindowShare = 0.20

    static func targetTokens(window: Int) -> Int {
        max(minimumTargetTokens, Int((Double(max(0, window)) * targetWindowShare).rounded(.down)))
    }

    /// Candidates from the richest to the leanest: recent turns kept whole,
    /// then fewer, then one turn with shortened results and arguments.
    static let candidateShapes: [(turns: Int, excerpt: Int?)] = [
        (4, nil), (3, nil), (2, nil), (1, nil), (1, 2_000), (1, 600),
    ]

    static let maximumRecordBytes = 8 * 1_024
    static let maximumFileLines = 24
    static let maximumReadPaths = 16
    static let maximumErrors = 6
    static let maximumCheckBytes = 1_000
    static let maximumPlanBytes = 1_500
    static let maximumLegacySummaryBytes = 1_024
    /// A written file shorter than this stays in its call.
    static let referenceThresholdBytes = 400

    // MARK: Placement

    /// Where the record goes, per template family. The head ends at the task
    /// either way; only what follows it changes at a compaction.
    enum Placement: String, Sendable, Equatable {
        /// A user message of its own right after the task. Qwen's ChatML and
        /// native Gemma 4 open a new turn per message and accept two user
        /// turns in a row (`LLMiniTests/Fixtures/qwen36-chat-template.jinja`;
        /// the Gemma 4 template has no alternation check), and the head then
        /// ends on the task's closing token.
        case ownMessage
        /// Behind the task text, in the task's own message. For templates the
        /// app does not render itself (external MLX, GGUF) or that may insist
        /// on alternating roles (Mistral, Gemma 3 and others loaded natively).
        case behindTask

        static func nativeMLX(architecture: String?) -> Placement {
            let name = (architecture ?? "").lowercased()
            return name.hasPrefix("qwen") || name.hasPrefix("gemma4") ? .ownMessage : .behindTask
        }
    }

    static let headerPrefix = "[LLMmini session record"
    static let legacySummaryPrefix = "[Earlier exchanges summarized;"

    static func header(number: Int) -> String {
        "\(headerPrefix) \(max(1, number)): written by the app when it compacted this run's context, not by the user. "
            + "It stands for the earlier exchanges of this run, which are no longer shown. The task above and the "
            + "user's own instructions keep their priority over it. The most recent exchanges follow it unchanged.]"
    }

    /// The record that `content` carries behind its task text, if any.
    static func splitRecord(_ content: String) -> (base: String, record: String?) {
        guard let range = content.range(of: "\n\n" + headerPrefix) else { return (content, nil) }
        return (String(content[..<range.lowerBound]), String(content[range.lowerBound...].dropFirst(2)))
    }

    // MARK: Rows and plans

    struct Call: Sendable, Equatable {
        var id: String?
        var name: String
        /// String arguments only; the plan never reads other values.
        var strings: [String: String]

        var path: String? {
            if let path = strings["path"] { return path }
            return strings.first { Self.pathKeys.contains($0.key.lowercased()) }?.value
        }

        static let pathKeys: Set<String> = ["path", "file_path", "filepath", "filename", "file", "relativepath"]
    }

    struct Row: Sendable, Equatable {
        var role: String
        var content: String
        var calls: [Call] = []
        /// The call a tool row answers.
        var resultID: String?
    }

    struct Plan: Sendable, Equatable {
        /// The task message's index among the rows; rows before it stay as they are.
        var taskIndex: Int
        /// The task message without any record behind it: the head's last message.
        var taskContent: String
        var record: String
        /// Rows after the task that stay, in their order: the last turns, turns
        /// with a pending or unknown outcome, and the user's own instructions.
        var kept: [Int]
        /// Call id → what replaces its written `content` argument.
        var contentReferences: [String: String]
        /// Call id → what replaces a long multi-line `command` (a heredoc that
        /// wrote a file through the terminal): its first line and a reference.
        var commandReferences: [String: String] = [:]
        /// Refused writes keep only their path.
        var pathOnly: Set<String>
        /// Bound for kept results and long string arguments; nil keeps them whole.
        var excerpt: Int?
        var keptTurns: Int
        var droppedCalls: Int
        /// Kept turns whose reasoning stays (spec 6.4); nil keeps every turn's.
        var keepReasoningTurns: Int? = nil
    }

    /// One plan per candidate shape, richest first. Nil when there is nothing
    /// to compact: no task message, or no complete turn after it to drop.
    /// `maximumKeptTurns` bounds the recent turns a plan keeps (a harness
    /// intervention keeps none of a repeated tail: kept, the loop comes back);
    /// `notes` are the harness's own lines for the record (what was tried and failed).
    static func plans(rows original: [Row], task: String, number: Int,
                      maximumKeptTurns: Int? = nil, notes: [String] = []) -> [Plan]? {
        guard let taskIndex = taskIndex(original, task: task) else { return nil }
        let rows = paired(original)
        let taskContent = splitRecord(rows[taskIndex].content).base
        var previousRecord = splitRecord(rows[taskIndex].content).record
        // Plan deliveries after the task: older ones become stubs, the newest stays.
        let after = Array(rows.indices.dropFirst(taskIndex + 1))
        var turns: [[Int]] = []
        var instructions: [Int] = []
        var legacySummaries: [String] = []
        for index in after {
            let row = rows[index]
            switch row.role {
            case "assistant":
                turns.append([index])
            case "tool":
                if turns.isEmpty { turns.append([index]) } else { turns[turns.count - 1].append(index) }
            case "user", "system":
                if row.content.hasPrefix(headerPrefix) {
                    previousRecord = row.content
                } else if row.content.hasPrefix(legacySummaryPrefix) {
                    legacySummaries.append(row.content)
                } else if !isAppOwnedUserRow(row.content) {
                    instructions.append(index)
                }
            default:
                if turns.isEmpty { turns.append([index]) } else { turns[turns.count - 1].append(index) }
            }
        }
        guard turns.count >= 2 || (turns.count == 1 && (previousRecord != nil || !legacySummaries.isEmpty)) else {
            return nil
        }
        let results = resultsByCall(rows)
        let protectedTurns = Set(turns.indices.filter { isProtected(turns[$0], rows: rows, results: results) })
        var plans: [Plan] = []
        let shapes = maximumKeptTurns.map { limit in
            (limit == 0 ? [(turns: 0, excerpt: nil)] : []) + candidateShapes.filter { $0.turns <= limit }
        } ?? candidateShapes
        for shape in shapes {
            let tailStart = max(0, turns.count - shape.turns)
            let keptTurnIndices = Set(turns.indices.filter { $0 >= tailStart || protectedTurns.contains($0) })
            guard keptTurnIndices.count < turns.count || previousRecord != nil || !legacySummaries.isEmpty else { continue }
            let dropped = turns.indices.filter { !keptTurnIndices.contains($0) }.flatMap { turns[$0] }
            let keptRows = keptTurnIndices.sorted().flatMap { turns[$0] }
            let kept = (keptRows + instructions).sorted()
            var references: [String: String] = [:]
            var commands: [String: String] = [:]
            var pathOnly: Set<String> = []
            for index in keptRows where rows[index].role == "assistant" {
                for call in rows[index].calls {
                    guard let id = call.id else { continue }
                    if call.name == "write_file" {
                        if let result = results[id], AgentWriteDiscipline.isRefusalText(result) {
                            pathOnly.insert(id)
                        } else if let content = call.strings["content"], content.utf8.count >= referenceThresholdBytes {
                            references[id] = reference(for: content)
                        }
                    } else if let command = call.strings["command"], let shortened = commandReference(for: command) {
                        commands[id] = shortened
                    }
                }
            }
            let record = makeRecord(rows: rows, taskIndex: taskIndex, dropped: dropped, kept: Set(kept), number: number,
                previous: previousRecord, legacySummaries: legacySummaries, results: results, notes: notes)
            let plan = Plan(taskIndex: taskIndex, taskContent: taskContent, record: record, kept: kept,
                contentReferences: references, commandReferences: commands, pathOnly: pathOnly, excerpt: shape.excerpt,
                keptTurns: keptTurnIndices.count,
                droppedCalls: dropped.reduce(0) { $0 + rows[$1].calls.count },
                keepReasoningTurns: AgentHarnessConfiguration.processWide.value.rebase.keepReasoningTurns)
            if plans.last.map({ $0.kept == plan.kept && $0.excerpt == plan.excerpt }) != true { plans.append(plan) }
        }
        return plans.isEmpty ? nil : plans
    }

    /// The key a call goes by in a plan: its id, or its place when the model's
    /// own text protocol gave it none (GGUF's tagged calls).
    static func callKey(row: Int, call: Int, id: String?) -> String { id ?? "#\(row).\(call)" }

    /// Calls without an id are paired with the tool rows that follow them, in
    /// order, so results, protection and references work the same way.
    static func paired(_ rows: [Row]) -> [Row] {
        var rows = rows
        var waiting: [String] = []
        for index in rows.indices {
            switch rows[index].role {
            case "assistant":
                waiting = []
                for call in rows[index].calls.indices {
                    let key = callKey(row: index, call: call, id: rows[index].calls[call].id)
                    rows[index].calls[call].id = key
                    waiting.append(key)
                }
            case "tool":
                if let id = rows[index].resultID {
                    waiting.removeAll { $0 == id }
                } else if !waiting.isEmpty {
                    rows[index].resultID = waiting.removeFirst()
                }
            default:
                break
            }
        }
        return rows
    }

    /// The last user message that is the task (with any owned suffix the
    /// planner put behind it, or a record behind it).
    static func taskIndex(_ rows: [Row], task: String) -> Int? {
        rows.indices.last { rows[$0].role == "user" && AgentPlanning.containsTask(splitRecord(rows[$0].content).base, task: task) }
    }

    /// The head's own messages: everything before the task and the task
    /// without a record. Nil when the task is not found.
    static func headRowCount(_ rows: [Row], task: String) -> Int? {
        taskIndex(rows, task: task).map { $0 + 1 }
    }

    static func isAppOwnedUserRow(_ content: String) -> Bool {
        let appOwned = [AgentTurnDriver.continuationNudge, AgentPlanning.freshnessReminder,
                        AgentPlanning.missingPlanReminder, AgentPlanning.currentStepReminder,
                        AgentPlanning.finalReminder, AgentPlanning.reminder]
        // The harness's warnings are about turns a compaction drops (spec 5.6).
        return content.hasPrefix(AgentHarnessMessages.prefix) || appOwned.contains { content == $0 || content.hasPrefix($0) }
    }

    static func resultsByCall(_ rows: [Row]) -> [String: String] {
        var results: [String: String] = [:]
        for row in rows where row.role == "tool" {
            if let id = row.resultID { results[id] = row.content }
        }
        return results
    }

    /// What became of a call, from its result as the model saw it: the
    /// receipt header when there is one (durable and canonical transcripts),
    /// otherwise the live result's own first words: "Error: …" and "Refused:
    /// …" failed, "[exit status N]" by its code, anything else completed.
    static func status(_ content: String) -> String? {
        if content.hasPrefix("[tool-result "), let end = content.firstIndex(of: "]") {
            for part in content[..<end].split(separator: " ") where part.hasPrefix("status=") {
                return String(part.dropFirst("status=".count))
            }
            return nil
        }
        if content.hasPrefix("OK: ") || content.hasPrefix("No change: ") { return "completed" }
        if content.hasPrefix("Error: ") || content.hasPrefix("Refused: ") || content.hasPrefix("Not executed:") {
            return "failed"
        }
        if let code = exitStatus(content) { return code == 0 ? "completed" : "failed" }
        return content.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ? nil : "completed"
    }

    /// N in a result that starts "[exit status N]" (the terminal's status line).
    static func exitStatus(_ content: String) -> Int? {
        let prefix = "[exit status "
        guard content.hasPrefix(prefix), let end = content.firstIndex(of: "]") else { return nil }
        return Int(content[content.index(content.startIndex, offsetBy: prefix.count)..<end])
    }

    /// A pending effect, an unknown outcome, or the Council's first answer:
    /// these turns stay whole whatever their age.
    static func isProtected(_ turn: [Int], rows: [Row], results: [String: String]) -> Bool {
        for index in turn {
            let row = rows[index]
            if row.role == "assistant" {
                for call in row.calls {
                    guard let id = call.id else { return true }
                    guard let result = results[id] else { return true }
                    if call.name == "consult_council", status(result) == "completed" { return true }
                }
            }
            if row.role == "tool", isUnknownOutcome(row.content) { return true }
        }
        return false
    }

    static func isUnknownOutcome(_ content: String) -> Bool {
        let prefix = String(content.prefix(1_024)).lowercased()
        return ["outcome_unknown", "outcome=unknown", "status=unknown", "status=interrupted", "outcome is unknown"]
            .contains(where: prefix.contains)
    }

    /// What a kept `write_file` shows instead of the file it wrote.
    static func reference(for content: String) -> String {
        let facts = fileFacts(content)
        return "[not repeated after compaction: \(facts.lines) lines, sha256 \(facts.hash); this call wrote them "
            + "and the file is on disk; read_file it if you need the text]"
    }

    /// A command of many lines (a heredoc writing a file) keeps its first
    /// line; the rest is a reference. Short commands stay as they are.
    static let commandReferenceThresholdBytes = 800

    static func commandReference(for command: String) -> String? {
        guard command.utf8.count >= commandReferenceThresholdBytes,
              let newline = command.firstIndex(of: "\n") else { return nil }
        let facts = fileFacts(String(command[command.index(after: newline)...]))
        return String(command[..<newline]) + "\n[\(facts.lines) more lines of this command are not repeated after compaction "
            + "(sha256 \(facts.hash)); it ran, and its result follows]"
    }

    static func fileFacts(_ content: String) -> (lines: Int, hash: String) {
        let newlines = content.reduce(0) { $0 + ($1 == "\n" ? 1 : 0) }
        let lines = content.isEmpty ? 0 : newlines + (content.hasSuffix("\n") ? 0 : 1)
        let digest = SHA256.hash(data: Data(content.utf8)).map { String(format: "%02x", $0) }.joined()
        return (lines, String(digest.prefix(12)))
    }

    // MARK: The record

    /// Facts carried from one record to the next. Lines keep a fixed shape so
    /// a later compaction can read an earlier record back.
    struct Facts: Equatable {
        var callCounts: [String: Int] = [:]
        var files: [(path: String, written: String?, edits: Int)] = []
        var reads: [String] = []
        var build: String?
        var test: String?
        var errors: [String] = []
        var plan: String?
        var earlierSummary: String?
        /// The harness's notes from an earlier clean context: what failed stays known
        /// until a new one replaces it.
        var harnessNotes: [String] = []

        static func == (lhs: Facts, rhs: Facts) -> Bool {
            lhs.harnessNotes == rhs.harnessNotes && lhs.callCounts == rhs.callCounts && lhs.reads == rhs.reads && lhs.build == rhs.build
                && lhs.test == rhs.test && lhs.errors == rhs.errors && lhs.plan == rhs.plan
                && lhs.earlierSummary == rhs.earlierSummary
                && lhs.files.map { "\($0.path)|\($0.written ?? "")|\($0.edits)" }
                    == rhs.files.map { "\($0.path)|\($0.written ?? "")|\($0.edits)" }
        }

        mutating func noteFile(_ path: String, written: String?, edited: Bool) {
            if let index = files.firstIndex(where: { $0.path == path }) {
                var fact = files.remove(at: index)
                if let written { fact.written = written; fact.edits = 0 }
                if edited { fact.edits += 1 }
                files.append(fact)
            } else {
                files.append((path, written, edited ? 1 : 0))
            }
        }

        /// The same error again moves to the end with its count.
        mutating func noteError(_ line: String) {
            let base = Self.errorBase(line)
            var count = 1
            if let index = errors.firstIndex(where: { Self.errorBase($0) == base }) {
                count += Self.errorCount(errors.remove(at: index))
            }
            errors.append(count > 1 ? base + " (\(count) times)" : base)
        }

        static func errorBase(_ line: String) -> String {
            guard line.hasSuffix(" times)"), let open = line.range(of: " (", options: .backwards),
                  Int(line[open.upperBound...].dropLast(" times)".count)) != nil else { return line }
            return String(line[..<open.lowerBound])
        }

        static func errorCount(_ line: String) -> Int {
            guard line.hasSuffix(" times)"), let open = line.range(of: " (", options: .backwards),
                  let count = Int(line[open.upperBound...].dropLast(" times)".count)) else { return 1 }
            return count
        }

        mutating func noteRead(_ path: String) {
            reads.removeAll { $0 == path }
            reads.append(path)
        }
    }

    static let callsLine = "Earlier exchanges: "
    static let filesHeading = "Files changed in this run (their current text is on disk; read_file a file before editing it again):"
    static let readsLine = "Files read earlier (read them again if you need their text): "
    static let buildLine = "Last build check: "
    static let testLine = "Last test check: "
    static let errorsHeading = "Earlier errors (newest last):"
    static let planHeading = "Plan when the context was compacted:"
    static let planShownBelow = "Plan: the latest plan is in the exchanges below."
    static let summaryHeading = "From an earlier, shorter summary:"

    static func makeRecord(rows: [Row], taskIndex: Int, dropped: [Int], kept: Set<Int>, number: Int, previous: String?,
                           legacySummaries: [String], results: [String: String], notes: [String] = []) -> String {
        var facts = previous.map(parse) ?? Facts()
        var plan: String?
        var planIsKept = false
        // The newest plan delivery from the task on: shown below when its row
        // stays (the task message always stays), otherwise copied here.
        for index in rows.indices where index >= taskIndex {
            if let checklist = planChecklist(rows[index].content) {
                plan = checklist
                planIsKept = index == taskIndex || kept.contains(index)
            }
        }
        if let plan, !planIsKept { facts.plan = plan }
        if planIsKept { facts.plan = nil }
        if let summary = legacySummaries.last {
            facts.earlierSummary = bounded(String(summary.dropFirst(legacySummaryPrefix.count)), maximumBytes: maximumLegacySummaryBytes)
        }
        for index in dropped where rows[index].role == "assistant" {
            for call in rows[index].calls {
                facts.callCounts[call.name, default: 0] += 1
                let result = call.id.flatMap { results[$0] }
                let state = result.flatMap(status)
                let succeeded = state == "completed"
                switch call.name {
                case "write_file":
                    if let path = call.path, succeeded, let content = call.strings["content"],
                       !(result.map(AgentWriteDiscipline.isRefusalText) ?? false) {
                        let file = fileFacts(content)
                        facts.noteFile(path, written: "written \(file.lines) lines, sha256 \(file.hash)", edited: false)
                    }
                case "edit_file", "replace_file_lines", "patch":
                    if let path = call.path, succeeded { facts.noteFile(path, written: nil, edited: true) }
                case "read_file":
                    if let path = call.path, succeeded { facts.noteRead(path) }
                case "terminal", "run_command", "run_project_command":
                    if let command = call.strings["command"], let result {
                        switch TerminalVerificationClassifier.action(for: command) {
                        case "test"?: facts.test = checkLine(command: command, result: result)
                        case "build"?: facts.build = checkLine(command: command, result: result)
                        default: break
                        }
                    }
                default: break
                }
                if let result, state == "failed" || state == "declined" || state == "timed_out" {
                    facts.noteError(errorLine(call: call, result: result))
                }
            }
        }
        facts.errors = Array(facts.errors.suffix(maximumErrors))
        facts.files = Array(facts.files.suffix(maximumFileLines))
        facts.reads = Array(facts.reads.suffix(maximumReadPaths))
        return render(facts, number: number, planIsKept: planIsKept, notes: notes)
    }

    static let harnessNotesHeading = "The app reset the context because the run made no progress. Instructions and evidence from the reset:"
    private static let legacyHarnessNotesHeading = "The app reset the context because the run made no progress. Tried before and did not work (do not repeat):"
    static let maximumHarnessNotesBytes = 2_048

    static func render(_ facts: Facts, number: Int, planIsKept: Bool, notes: [String] = []) -> String {
        var lines = [header(number: number)]
        let total = facts.callCounts.values.reduce(0, +)
        if total > 0 {
            let parts = facts.callCounts.sorted { $0.value == $1.value ? $0.key < $1.key : $0.value > $1.value }
                .map { "\($0.key) \($0.value)" }
            lines.append(callsLine + "\(total) tool calls (" + parts.joined(separator: ", ") + ").")
        }
        if let plan = facts.plan {
            lines.append(planHeading)
            lines.append(bounded(plan, maximumBytes: maximumPlanBytes))
        } else if planIsKept {
            lines.append(planShownBelow)
        }
        if !facts.files.isEmpty {
            lines.append(filesHeading)
            for file in facts.files {
                var parts: [String] = []
                if let written = file.written { parts.append(written) }
                if file.edits > 0 { parts.append(file.edits == 1 ? "edited once" : "edited \(file.edits) times") }
                lines.append("- \(file.path) — " + (parts.isEmpty ? "changed" : parts.joined(separator: "; ")))
            }
        }
        if !facts.reads.isEmpty { lines.append(readsLine + facts.reads.joined(separator: ", ")) }
        if let build = facts.build { lines.append(buildLine + build) }
        if let test = facts.test { lines.append(testLine + test) }
        if !facts.errors.isEmpty {
            lines.append(errorsHeading)
            lines.append(contentsOf: facts.errors.map { "- " + $0 })
        }
        if let summary = facts.earlierSummary {
            lines.append(summaryHeading)
            lines.append(summary)
        }
        // New notes first, then those carried from the record this one replaces.
        let shown = notes + facts.harnessNotes.filter { !notes.contains($0) }
        if !shown.isEmpty {
            lines.append(harnessNotesHeading)
            lines.append(bounded(shown.map { "- " + $0 }.joined(separator: "\n"), maximumBytes: maximumHarnessNotesBytes))
        }
        return bounded(lines.joined(separator: "\n"), maximumBytes: maximumRecordBytes + (shown.isEmpty ? 0 : maximumHarnessNotesBytes))
    }

    /// Reads back what `render` wrote. Unknown lines are ignored.
    static func parse(_ record: String) -> Facts {
        var facts = Facts()
        enum Section { case none, plan, files, errors, summary, check, notes }
        var section = Section.none
        var planLines: [String] = []
        var summaryLines: [String] = []
        var checkLines: [String] = []
        var checkIsTest = false
        func closeCheck() {
            guard section == .check, !checkLines.isEmpty else { return }
            let text = checkLines.joined(separator: "\n")
            if checkIsTest { facts.test = text } else { facts.build = text }
            checkLines = []
        }
        for raw in record.split(separator: "\n", omittingEmptySubsequences: false) {
            let line = String(raw)
            if line.hasPrefix(headerPrefix) { continue }
            if line.hasPrefix(callsLine) {
                closeCheck(); section = .none
                if let open = line.firstIndex(of: "("), let close = line.lastIndex(of: ")"), open < close {
                    for part in line[line.index(after: open)..<close].split(separator: ",") {
                        let pieces = part.trimmingCharacters(in: .whitespaces).split(separator: " ")
                        if pieces.count == 2, let count = Int(pieces[1]) { facts.callCounts[String(pieces[0]), default: 0] += count }
                    }
                }
                continue
            }
            if line == planHeading { closeCheck(); section = .plan; continue }
            if line == planShownBelow { closeCheck(); section = .none; continue }
            if line == filesHeading { closeCheck(); section = .files; continue }
            if line == errorsHeading { closeCheck(); section = .errors; continue }
            if line == summaryHeading { closeCheck(); section = .summary; continue }
            if line == harnessNotesHeading || line == legacyHarnessNotesHeading { closeCheck(); section = .notes; continue }
            if line.hasPrefix(readsLine) {
                closeCheck(); section = .none
                facts.reads = line.dropFirst(readsLine.count).components(separatedBy: ", ").filter { !$0.isEmpty }
                continue
            }
            if line.hasPrefix(buildLine) || line.hasPrefix(testLine) {
                closeCheck()
                section = .check
                checkIsTest = line.hasPrefix(testLine)
                checkLines = [String(line.dropFirst((checkIsTest ? testLine : buildLine).count))]
                continue
            }
            switch section {
            case .plan: planLines.append(line)
            case .summary: summaryLines.append(line)
            case .check: checkLines.append(line)
            case .files:
                guard line.hasPrefix("- "), let separator = line.range(of: " — ") else { section = .none; continue }
                let path = String(line[line.index(line.startIndex, offsetBy: 2)..<separator.lowerBound])
                var written: String?
                var edits = 0
                for part in line[separator.upperBound...].components(separatedBy: "; ") {
                    if part.hasPrefix("written ") { written = part }
                    else if part == "edited once" { edits = 1 }
                    else if part.hasPrefix("edited "), let count = Int(part.dropFirst("edited ".count).prefix { $0.isNumber }) { edits = count }
                }
                facts.files.append((path, written, edits))
            case .errors:
                if line.hasPrefix("- ") { facts.errors.append(String(line.dropFirst(2))) } else { section = .none }
            case .notes:
                // A note may span lines (a code excerpt): its later lines have no "- ".
                if line.hasPrefix("- ") { facts.harnessNotes.append(String(line.dropFirst(2))) }
                else if !facts.harnessNotes.isEmpty, !line.isEmpty { facts.harnessNotes[facts.harnessNotes.count - 1] += "\n" + line }
            case .none: break
            }
        }
        closeCheck()
        if !planLines.isEmpty { facts.plan = planLines.joined(separator: "\n") }
        if !summaryLines.isEmpty { facts.earlierSummary = summaryLines.joined(separator: "\n") }
        return facts
    }

    /// The checklist of a plan delivery inside `content`, without its header.
    static func planChecklist(_ content: String) -> String? {
        guard let range = content.range(of: "\n\n" + AgentPlanning.planHeader, options: .backwards) else { return nil }
        let checklist = content[range.upperBound...].trimmingCharacters(in: .whitespacesAndNewlines)
        return checklist.isEmpty ? nil : checklist
    }

    /// `command` → its status and the first lines the terminal led with (the
    /// failing tests or the build report come first).
    static func checkLine(command: String, result: String) -> String {
        let state = status(result) ?? "unknown"
        var body = result
        if body.hasPrefix("[tool-result "), let end = body.firstIndex(of: "\n") { body = String(body[body.index(after: end)...]) }
        // A plan delivery or a notice may follow the output; the record has its own plan.
        if let plan = body.range(of: "\n\n" + AgentPlanning.planHeader) { body = String(body[..<plan.lowerBound]) }
        let detail = body.split(separator: "\n", omittingEmptySubsequences: true)
            .map { String($0) }
            .filter { line in
                !line.hasPrefix("Error: Tool failed:") && line != "Diagnostic:" && !line.hasPrefix("[exit status")
                    && !line.lowercased().hasPrefix("warning:")
            }
            .prefix(10)
            .map { "  " + $0 }.joined(separator: "\n")
        let shortCommand = clip(command, maximumBytes: 160)
        return bounded("`\(shortCommand)` → \(state)" + (detail.isEmpty ? "" : "\n" + detail), maximumBytes: maximumCheckBytes)
    }

    static func errorLine(call: Call, result: String) -> String {
        var subject = call.name
        if let path = call.path { subject += " " + path }
        else if let command = call.strings["command"] {
            subject += " `" + clip(command, maximumBytes: 80) + "`"
        }
        let lines = result.split(separator: "\n").map { String($0).trimmingCharacters(in: .whitespaces) }
        let error = lines.first { $0.hasPrefix("Error:") }.map {
            $0.replacingOccurrences(of: "Error: ", with: "").replacingOccurrences(of: "Tool failed: ", with: "")
        } ?? lines.first { $0.hasPrefix("Refused:") }
            ?? exitStatus(lines.first { $0.hasPrefix("[exit status ") } ?? "").map { "the command ended with exit status \($0)" }
            ?? status(result) ?? "failed"
        let detail = lines.first {
            !$0.isEmpty && !$0.hasPrefix("[") && !$0.hasPrefix("Error:") && $0 != "Diagnostic:"
                && !$0.lowercased().hasPrefix("warning:")
        }
        return clip(subject + ": " + error + (detail.map { " — " + $0 } ?? ""), maximumBytes: 300)
    }

    /// One line of at most `maximumBytes`: line breaks become spaces.
    static func clip(_ text: String, maximumBytes: Int) -> String {
        let line = text.replacingOccurrences(of: "\n", with: " ")
        guard line.utf8.count > maximumBytes else { return line }
        var result = ""
        for character in line {
            guard result.utf8.count + String(character).utf8.count <= maximumBytes - 3 else { break }
            result.append(character)
        }
        return result + "…"
    }

    /// At most `maximumBytes`, cut at a line end where possible.
    static func bounded(_ text: String, maximumBytes: Int) -> String {
        guard text.utf8.count > maximumBytes else { return text }
        var result = ""
        var used = 0
        for line in text.split(separator: "\n", omittingEmptySubsequences: false) {
            let cost = line.utf8.count + (result.isEmpty ? 0 : 1)
            guard used + cost <= maximumBytes - 4 else { break }
            result += (result.isEmpty ? "" : "\n") + line
            used += cost
        }
        if result.isEmpty {
            var characters = ""
            for character in text {
                guard characters.utf8.count + String(character).utf8.count <= maximumBytes - 4 else { break }
                characters.append(character)
            }
            result = characters
        }
        return result + "\n…"
    }
}
