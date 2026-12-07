import Foundation
import MLXLMCommon

/// Local models write 5–18 tokens per second, so the Agent keeps three habits:
/// it does not draft code in its thought, it changes an existing file instead
/// of writing it again, and it narrows down when the same check keeps failing.
/// Every number those habits use is here. The reasoning limit is the user's:
/// every pass, planning or acting, reasons with the limit they chose.
enum AgentDiscipline {
    /// A fenced code block in an acting pass's reasoning may run this many lines.
    static let reasoningCodeLines = 6
    /// An acting pass's reasoning may hold this many fenced blocks.
    static let reasoningCodeBlocks = 2
    /// `write_file` refuses an existing file with at least this many lines.
    static let existingFileLines = 50
    /// The same kind of check failing this many times in a row earns one notice.
    static let failingChecks = 3
    /// A run that has not made a plan marks this many passes as planning.
    static let planningPassesWithoutPlan = 3
    /// A delegated child whose next prompt does not fit keeps this many failed
    /// check outputs whole when it reduces the older ones once.
    static let keptFailedCheckOutputs = 2
    // The failing tests a failed run names, and the bytes they may take, are
    // output filters: AgentHarnessConfiguration.OutputFilters.
}

/// Whether an Agent pass planned or acted. Both reason with the limit the user
/// chose; receipts, the trace and the bench keep the mark. A pass outside the
/// plan/step split (Chat, a Council role, Computer) carries none.
enum AgentReasoningBudgetKind: String, Codable, Sendable {
    case plan, step
}

/// Why a pass's reasoning ended; a code, never text.
enum AgentReasoningEnd: String, Codable, Sendable {
    case model
    case limit
    case codeGuard = "code_guard"
    /// A Chat thought that kept repeating the same span, closed by the app.
    case repetition
}

enum AgentReasoningDiscipline {
    static func guardsCode(kind: AgentReasoningBudgetKind?, phase: AgentHarnessPhase?) -> Bool {
        kind != nil && phase != .fix
    }

    /// The limit a pass of this kind reasons with: the one the user chose, as
    /// is, for a pass that plans and for one that acts. No share, no minimum.
    static func budget(chosen: Int?, kind: AgentReasoningBudgetKind?) -> Int? {
        chosen
    }

    /// The first pass of a run plans, and so does the pass after the plan is
    /// replaced (or a loop notice asked to rethink), and the pass that first
    /// reads a changed instruction from the user. While no plan exists only
    /// the run's first `planningPassesWithoutPlan` passes plan: a model that
    /// never calls the plan tool is not marked as planning forever.
    /// Every other pass acts.
    static func kind(firstPass: Bool, planExists: Bool, planReplaced: Bool,
                     ownerInstruction: Bool, passesBefore: Int = 0) -> AgentReasoningBudgetKind {
        if firstPass || planReplaced || ownerInstruction { return .plan }
        return !planExists && passesBefore < AgentDiscipline.planningPassesWithoutPlan ? .plan : .step
    }

    /// A plan is replaced when no step that was still open survives and the new
    /// plan has open steps of its own. Marking progress, adding a step or
    /// rewording a finished one is an update.
    static func replacesPlan(_ previous: [AgentRuntime.TaskItem], with items: [AgentPlanning.Item]) -> Bool {
        let open = Set(previous.filter { $0.status != .done }.map(\.title))
        guard !open.isEmpty, open.isDisjoint(with: items.map(\.step)) else { return false }
        return items.contains { AgentPlanning.canonicalStatus($0.status) != "done" }
    }
}

/// Fenced code in an acting pass's reasoning: a draft the model would write
/// again as its answer or tool call. Lines are counted as they end, so the
/// verdict arrives with the text that completes a line.
struct ReasoningCodeDraftDetector {
    private var line = ""
    private var fence: (marker: Character, count: Int)?
    private var blocks = 0
    private var linesInBlock = 0
    /// A CR ended the last line; an LF arriving next (in its own token) is the same line end.
    private var afterCarriageReturn = false
    private(set) var triggered = false

    /// True once a block is longer than `reasoningCodeLines` or one block too many has opened.
    mutating func consume(_ text: String) -> Bool {
        guard !triggered else { return true }
        for character in text {
            if character == "\n", afterCarriageReturn {
                afterCarriageReturn = false
                continue
            }
            afterCarriageReturn = character == "\r"
            if character.isNewline {
                endLine()
                if triggered { return true }
            } else if line.count < 64 {
                line.append(character)
            }
        }
        return false
    }

    /// A fence cannot outlive the thought it was opened in.
    mutating func reasoningClosed() {
        line = ""
        fence = nil
        linesInBlock = 0
        afterCarriageReturn = false
    }

    private mutating func endLine() {
        defer { line = "" }
        let trimmed = line.drop { $0 == " " || $0 == "\t" }
        let marker = trimmed.first
        let run = marker.map { marker in trimmed.prefix { $0 == marker }.count } ?? 0
        let rest = trimmed.dropFirst(run)
        let isFence = (marker == "`" || marker == "~") && run >= 3
        if let open = fence {
            if isFence, marker == open.marker, run >= open.count, rest.allSatisfy(\.isWhitespace) {
                fence = nil
            } else {
                linesInBlock += 1
                if linesInBlock > AgentDiscipline.reasoningCodeLines { triggered = true }
            }
        } else if isFence, let marker, marker == "~" || !rest.contains("`") {
            fence = (marker, run)
            linesInBlock = 0
            blocks += 1
            if blocks > AgentDiscipline.reasoningCodeBlocks { triggered = true }
        }
    }
}

/// A `write_file` the app will not carry out: its target exists and is long,
/// or this run removed it through the terminal when it was long.
struct AgentWriteRefusal: Equatable, Sendable {
    let path: String
    let lines: Int
    /// The file is absent now; `lines` is what it had when this run removed it.
    var removed = false
}

/// Asked on the producer as soon as a streamed `write_file` has named its path.
typealias AgentStreamedWriteGuard = @Sendable (_ path: String) -> AgentWriteRefusal?

/// What a run needs to refuse a `write_file` while it streams: the check, and
/// the report that shows the refused call without running a file operation.
/// The parent hands the same pair to a child it delegates to.
struct AgentStreamedWriteRefusals: Sendable {
    let check: AgentStreamedWriteGuard
    let report: @Sendable (AgentWriteRefusal) async -> AgentRuntime.ToolOutcome
}

/// What one run knows about its long files: the line count of each file a
/// terminal command removed (the terminal's snapshot before the command), how
/// often `write_file` was refused for each path, and the files this run's own
/// `write_file` created. Saved with the run state, so all survive Resume;
/// shared by the parent and the children it delegates to.
final class AgentWriteLedger: @unchecked Sendable {
    struct Snapshot: Codable, Hashable, Sendable {
        var removedLines: [String: Int] = [:]
        var refusals: [String: Int] = [:]
        /// Long files a terminal command replaced whole (a heredoc, `cp`), per
        /// path. Optional: a snapshot saved without it decodes.
        var commandRewrites: [String: Int]?
        /// Files that did not exist and that this run's `write_file` created:
        /// the run's own, replaced whole without a refusal. Optional: a
        /// snapshot saved without it decodes.
        var created: Set<String>?
    }

    private let lock = NSLock()
    private var value: Snapshot

    init(_ snapshot: Snapshot? = nil) { value = snapshot ?? Snapshot() }

    var snapshot: Snapshot { lock.withLock { value } }

    /// Lines of the last content this run saw at `path` before a command removed it.
    func removedLines(_ path: String) -> Int? { lock.withLock { value.removedLines[path] } }

    /// A terminal command changed the workspace: a file it removed is remembered
    /// by its content just before; a file it (re)created is current again; a
    /// long file it replaced whole is counted.
    func noteTerminalChange(path: String, previous: Data?, resulting: Data?) {
        let replaced = AgentWriteDiscipline.commandReplacement(path: path, previous: previous, resulting: resulting) != nil
        lock.withLock {
            if resulting == nil, let previous {
                value.removedLines[path] = AgentWriteDiscipline.lineCount(previous)
            } else if resulting != nil {
                value.removedLines[path] = nil
            }
            if replaced {
                var rewrites = value.commandRewrites ?? [:]
                rewrites[path] = min(1_000_000, (rewrites[path] ?? 0) + 1)
                value.commandRewrites = rewrites
            }
        }
    }

    /// Whether this run's `write_file` created `path`.
    func isOwn(_ path: String) -> Bool { lock.withLock { value.created?.contains(path) == true } }

    /// This run's `write_file` created `path`. A file the run removed through
    /// the terminal and did not create itself existed before the run: writing
    /// it again does not make it the run's own.
    func noteCreated(_ path: String) {
        lock.withLock {
            var created = value.created ?? []
            guard !created.contains(path), value.removedLines[path] == nil else { return }
            created.insert(path)
            value.created = created
        }
    }

    /// Counts one more refusal for `path`; the first is 1.
    func noteRefusal(_ path: String) -> Int {
        lock.withLock {
            let count = min(1_000_000, (value.refusals[path] ?? 0) + 1)
            value.refusals[path] = count
            return count
        }
    }
}

enum AgentWriteDiscipline {
    static let toolName = "write_file"
    /// The only edit tool the model is offered. `replace_file_lines` exists in
    /// the toolbox but is not in the catalog, so a refusal never names it.
    static let editTool = "edit_file"
    static let writeDescription = " An existing file of \(AgentDiscipline.existingFileLines) lines or more that this run did not create is refused: change it with \(editTool)."
    static let editDescription = " Use it to change an existing file; \(toolName) refuses to replace one of \(AgentDiscipline.existingFileLines) lines or more that this run did not create."
    /// The typed reason, also what a child agent is shown.
    static let reason = "\(toolName) does not replace an existing file of \(AgentDiscipline.existingFileLines) lines or more; change it with \(editTool)"
    /// Every refusal text says this; compaction recognises a refused call by it.
    static let refusalMarker = "and \(toolName) does not replace an existing file of \(AgentDiscipline.existingFileLines) lines or more"

    static func lineCount(_ data: Data) -> Int {
        guard let last = data.last else { return 0 }
        return data.reduce(0) { $0 + ($1 == 0x0A ? 1 : 0) } + (last == 0x0A ? 0 : 1)
    }

    static func refusal(path: String, existing data: Data) -> AgentWriteRefusal? {
        let lines = lineCount(data)
        return lines >= AgentDiscipline.existingFileLines ? AgentWriteRefusal(path: path, lines: lines) : nil
    }

    /// A file this run removed is judged by the content it had then.
    static func refusal(path: String, removedLines lines: Int?) -> AgentWriteRefusal? {
        guard let lines, lines >= AgentDiscipline.existingFileLines else { return nil }
        return AgentWriteRefusal(path: path, lines: lines, removed: true)
    }

    /// A command (a heredoc `cat > X <<EOF`, `cp`, a script) that left a file
    /// of 50 lines or more in place but kept less than half of its non-blank
    /// lines replaced it whole. The terminal stays the user's: nothing is
    /// refused, the result says so once.
    static func commandReplacement(path: String, previous: Data?, resulting: Data?) -> (path: String, lines: Int)? {
        guard let previous, let resulting else { return nil }
        let lines = lineCount(previous)
        guard lines >= AgentDiscipline.existingFileLines else { return nil }
        func counted(_ data: Data) -> [Substring: Int] {
            var counts: [Substring: Int] = [:]
            for line in String(decoding: data, as: UTF8.self).split(separator: "\n", omittingEmptySubsequences: true) {
                var trimmed = line[...]
                while let last = trimmed.last, last.isWhitespace { trimmed = trimmed.dropLast() }
                if !trimmed.isEmpty { counts[trimmed, default: 0] += 1 }
            }
            return counts
        }
        let before = counted(previous), after = counted(resulting)
        let total = before.values.reduce(0, +)
        let kept = before.reduce(0) { $0 + min($1.value, after[$1.key] ?? 0) }
        return kept * 2 < total ? (path, lines) : nil
    }

    static let commandReplacementLead = "This command replaced "

    static func commandReplacementText(path: String, lines: Int) -> String {
        commandReplacementLead + "\(path) (\(lines) lines) whole; change existing files with \(editTool)."
    }

    /// The trace lines for the replacements a command result reports.
    static func commandReplacementTraces(in content: String) -> [String] {
        content.split(separator: "\n").compactMap { line in
            guard line.hasPrefix(commandReplacementLead), line.hasSuffix(" whole; change existing files with \(editTool)."),
                  let open = line.lastIndex(of: "("), let space = line[open...].firstIndex(of: " "),
                  let lines = Int(line[line.index(after: open)..<space]) else { return nil }
            return "command rewrite: lines=\(lines)"
        }
    }

    /// Empty content empties the file: always allowed, checkpointed like any
    /// write. It is the way to replace a long file whole without a dead end.
    static func empties(_ content: String) -> Bool { content.allSatisfy(\.isWhitespace) }

    /// Name only `edit_file` on the first refusal. Explain full replacement
    /// after a second refusal for that file so it does not become the default.
    static func text(_ refusal: AgentWriteRefusal, stoppedEarly: Bool, ordinal: Int = 1) -> String {
        var text = stoppedEarly ? "The \(toolName) call was stopped before its content was generated. " : ""
        if refusal.removed {
            text += "Refused: \(refusal.path) had \(refusal.lines) lines when this run removed it, \(refusalMarker), removed or not. "
                + "Nothing was written. Change an existing file with \(editTool) instead of removing it and writing it again."
        } else {
            text += "Refused: \(refusal.path) already exists (\(refusal.lines) lines), \(refusalMarker). "
                + "Nothing was written and the file is unchanged. "
                + "Change it with \(editTool): old_string is the exact text to replace and new_string what replaces it; read_file shows the current lines."
        }
        if ordinal > 1 {
            text += " If the whole file really must be replaced: first call \(toolName) for \(refusal.path) with empty content, then write it."
        }
        return text
    }

    static func outcome(_ refusal: AgentWriteRefusal, stoppedEarly: Bool, ordinal: Int = 1) -> AgentRuntime.ToolOutcome {
        .failed(text(refusal, stoppedEarly: stoppedEarly, ordinal: ordinal), error: .invalidArguments(reason))
    }

    static func isRefusal(_ result: AgentRuntime.ToolResult) -> Bool {
        result.toolName == toolName && result.error == .invalidArguments(reason)
    }

    /// A tool result text that is one of these refusals.
    static func isRefusalText(_ content: String) -> Bool { content.contains(refusalMarker) }

    /// One numeric line for the run's trace; a bench counts these.
    static func trace(_ result: AgentRuntime.ToolResult) -> String {
        "write refused: early=\(result.providerWasInvokedStorage == false)"
    }

    /// The pass the model would have produced had it stopped itself at the
    /// refused call: what it said, the calls it finished, then that call with
    /// the one argument it had written.
    static func refusedPass(_ pass: AgentTurnPassResult, refusal: AgentWriteRefusal,
                            toolNames: Set<String>) -> (pass: AgentTurnPassResult, call: ToolCall) {
        let arguments: [String: JSONValue] = ["path": .string(refusal.path)]
        let call = ToolCall(function: .init(name: toolName, arguments: arguments, argumentOrder: ["path"]),
                            id: "call_" + UUID().uuidString.lowercased())
        let text = ToolCallMarkupPresentationPolicy.visibleText(pass.visibleText, toolNames: toolNames)
        let refused = AgentTurnPassResult(calls: pass.calls + [call], transcriptText: text, visibleText: text,
            answerText: ToolCallMarkupPresentationPolicy.visibleText(pass.answerText, toolNames: toolNames),
            stop: .stop, reasoningText: pass.reasoningText, promptCostPassID: pass.promptCostPassID)
        return (pass: refused, call: call)
    }
}

/// Reads one pass's raw output with the lexer of the live file preview and
/// stops the pass where a `write_file` that will be refused starts its
/// content: the first non-blank character of the content ends the pass, so
/// empty content (the way to empty a file) goes through. It stops only
///   - no earlier call of the pass can change the disk (say `terminal rm X`):
///     such a call runs before this one, so the disk it is judged on is not
///     yet the disk it would meet; the refusal after the call decides. An
///     earlier read-only call (read_file X) does not prevent the stop;
///   - a call already known to be `write_file` (its own name, or the tag that
///     opened it), never a stale name from an earlier call or prose;
///   - outside a fenced block or inline code: a call quoted as an example in
///     the answer is text.
/// A call whose content came first, whose name came last or that this lexer
/// cannot read is left to the refusal after the call.
final class AgentStreamedWriteDetector {
    private let lexer = StreamedFileTargetLexer()
    /// Tracks fences and inline code the way the role-boundary stream does.
    private var examples: AgentForeignRoleBoundaryStream
    private let capture: AgentPassCapture
    private let check: AgentStreamedWriteGuard
    private var pathRevision = 0
    /// Calls this pass has started, by the lexer's call identity, with the
    /// latest name the call gave (a batch member's own name may come late).
    private var calls: [(id: UUID, name: String)] = []
    /// Tools that never change the workspace; every other earlier call might
    /// (a command, a file tool, a delegated child, an unknown tool).
    static let readOnlyTools: Set<String> = ["read_file", "read_files", "list_files", "search", "read_skill", "ask_user",
        "api_reference", "update_plan", "consult_council", "remember", "forget"]
    /// The refusal waiting for the call's first content character.
    private var pending: (callID: UUID, refusal: AgentWriteRefusal)?
    private(set) var stopped = false

    init?(capture: AgentPassCapture?, renderedSuffix: String) {
        // An auxiliary pass nested in this one (the memory review) is not the
        // pass the capture belongs to and must never end it.
        guard !AgentMemoryReviewScope.preservesCheckpoint,
              let capture, let check = capture.streamedWriteGuard else { return nil }
        self.capture = capture
        self.check = check
        examples = AgentForeignRoleBoundaryStream(markers: [], renderedSuffix: renderedSuffix)
        lexer.prepare(renderedSuffix: renderedSuffix)
    }

    /// True when generation must stop here.
    func consume(_ text: String) -> Bool {
        guard !stopped else { return true }
        for character in text {
            let piece = String(character)
            lexer.consume(piece)
            _ = examples.consume(piece)
            if case .tool(let named) = lexer.channel, let name = named {
                if calls.last?.id == lexer.content.callID { calls[calls.count - 1].name = name }
                else { calls.append((lexer.content.callID, name)) }
            }
            if let open = pending, open.callID != lexer.content.callID { pending = nil }
            if lexer.targetPathRevision != pathRevision {
                pathRevision = lexer.targetPathRevision
                pending = nil
                if lexer.knownCallName.map(Self.isWrite) == true, !lexer.content.hasVisibleText,
                   !examples.isInsideCodeExample, !followsAChange,
                   let path = lexer.targetPath, let refusal = check(path) {
                    pending = (lexer.content.callID, refusal)
                }
            }
            guard let open = pending, lexer.content.hasVisibleText else { continue }
            pending = nil
            guard lexer.knownCallName.map(Self.isWrite) == true, !examples.isInsideCodeExample,
                  !followsAChange, capture.recordStreamedWriteRefusal(open.refusal) else { continue }
            stopped = true
            return true
        }
        return false
    }

    /// An earlier call of this pass may change the disk before this write is
    /// carried out, so the disk it is judged on now is not the one it meets.
    private var followsAChange: Bool {
        calls.contains { call in
            guard call.id != lexer.content.callID else { return false }
            let name = call.name.replacingOccurrences(of: "functions.", with: "")
            return !Self.readOnlyTools.contains(AgentToolCallRepairPolicy.nameAliases[name] ?? name)
        }
    }

    private static func isWrite(_ name: String) -> Bool {
        let normalized = name.replacingOccurrences(of: "functions.", with: "")
        return (AgentToolCallRepairPolicy.nameAliases[normalized] ?? normalized) == AgentWriteDiscipline.toolName
    }
}

/// Consecutive failing runs of each kind of check in one run. Durable, so a
/// resumed run neither repeats a notice nor forgets a streak.
struct AgentCheckFailureStreaks: Codable, Hashable, Sendable {
    private var failures: [String: Int] = [:]
    /// The kinds whose current streak this transcript has been told about.
    private var noticed: Set<String> = []
    /// How many streaks of each kind have begun, so a hand-back from a child
    /// can tell the streak a notice belonged to from a newer one. Optional: a
    /// state saved without it decodes.
    private var begun: [String: Int]?

    /// Failing runs of `kind` in a row so far.
    func failures(of kind: String) -> Int { failures[kind] ?? 0 }

    /// The notice this result earns: one per streak, on the run that completes it.
    mutating func record(kind: String, failed: Bool) -> String? {
        guard failed else {
            failures[kind] = nil
            noticed.remove(kind)
            return nil
        }
        if failures[kind] == nil {
            var counts = begun ?? [:]
            counts[kind, default: 0] &+= 1
            begun = counts
        }
        let count = min(1_000_000, (failures[kind] ?? 0) + 1)
        failures[kind] = count
        guard count >= AgentDiscipline.failingChecks, noticed.insert(kind).inserted else { return nil }
        return AgentCheckDiscipline.notice(kind: kind, failures: count)
    }

    /// What a delegated child starts from: the counts, not the notices. Each
    /// transcript is told once; the child has not been told.
    var inheritedByChild: Self {
        var copy = self
        copy.noticed = []
        return copy
    }

    /// The child's counts come back; this transcript keeps the notices it was
    /// given itself, for a streak the child continued without a pass.
    mutating func takeBack(_ child: Self) {
        noticed = noticed.filter { kind in
            child.failures[kind] != nil && (child.begun?[kind] ?? 0) == (begun?[kind] ?? 0)
        }
        failures = child.failures
        begun = child.begun
    }
}

enum AgentCheckDiscipline {
    /// The check a finished command was and how it went. The receipt names the
    /// kind when the terminal could prove one; otherwise the classifier behind
    /// "Build/test commands and last result" reads the command line.
    ///
    /// A failure counts only when the app's own evidence agrees: the list of
    /// failed tests (or the crash) the terminal leads with, the runner's own
    /// summary, its "Build failed:" report, or a strict receipt for the check.
    /// A non-zero status alone proves nothing:
    /// `swift build | grep error` on a clean build fails because grep found
    /// nothing, and `swift run tool badarg` or `swiftc x.swift -o app && ./app`
    /// fail when the program exits non-zero by design. A run that was
    /// declined, timed out or proved nothing is neither a pass nor a failure.
    static func verdict(call: AgentRuntime.ToolCall, result: AgentRuntime.ToolResult) -> (kind: String, failed: Bool)? {
        guard result.toolName == TerminalToolbox.toolName || result.toolName == WorkspaceCommandToolbox.toolName else { return nil }
        let receipt = result.projectCommandReceipt
        let command = call.arguments["command"]?.asString() ?? ""
        let kind = receipt?.action ?? TerminalVerificationClassifier.action(for: command)
        guard let kind, kind == "build" || kind == "test" else { return nil }
        // The terminal leads a failed run with its own build report or list of
        // failed tests, also when the line hides the status (`|| true`).
        let reported = result.content.contains("\nBuild failed: ") || TestFailureDigest.leads(result.content)
        let runner = kind == "test" && result.toolName == TerminalToolbox.toolName
            ? AgentRuntime.TerminalVerificationOutput.commonTestVerdict(result.content) : nil
        switch result.outcomeKind {
        case .failed:
            guard result.processMayHaveStarted else { return nil }
            if reported || runner == .failed { return (kind: kind, failed: true) }
            if receipt != nil, !TerminalVerificationClassifier.runsProgram(command) { return (kind: kind, failed: true) }
            // `swift test | tail -3` may keep only the runner's own summary.
            if TestFailureDigest.runnerVerdict(result.content) == .failed { return (kind: kind, failed: true) }
            return nil
        case .succeeded:
            if reported || runner == .failed { return (kind: kind, failed: true) }
            if runner == .noTests { return nil }
            // A line that hides the status (`swift test | head -80; echo done`) failed if
            // its runner named failed tests. A line that shows its status and exits zero
            // is believed: there a word of the tests' own output must not make it fail.
            let masked = TerminalVerificationClassifier.masksTestStatus(command)
            if kind == "test", masked, TestFailureDigest.runnerVerdict(result.content) == .failed {
                return (kind: kind, failed: true)
            }
            guard receipt?.verificationSucceeded ?? true else { return nil }
            // A line that hides the status passed only if its runner says so.
            if masked, runner != .passed, TestFailureDigest.runnerVerdict(result.content) != .passed { return nil }
            // A run that executed no test proves nothing, whatever its status.
            if kind == "test", TestFailureDigest.ranNoTests(result.content) { return nil }
            return (kind: kind, failed: false)
        default:
            return nil
        }
    }

    static func notice(kind: String, failures: Int) -> String {
        kind == "test"
            ? "Check loop: this is failing test run \(failures) in a row. Stop rewriting files. Read the first failure reported above (a failing test, a crash or a compiler error) and the code it exercises, fix that one cause with \(AgentWriteDiscipline.editTool), then run only that test (swift test --filter NAME, or pytest FILE::NAME) before the whole suite."
            : "Check loop: this is failing build \(failures) in a row. Stop rewriting files. Read the first error above and the lines it points at, fix that one cause with \(AgentWriteDiscipline.editTool), then build again."
    }

    static let tracePrefix = "check loop notice: "

    /// `inChild` marks the copy a parent's trace keeps of a notice its child was given.
    static func trace(kind: String, failures: Int, inChild: Bool = false) -> String {
        tracePrefix + "kind=\(kind) failures=\(failures)" + (inChild ? " in=child" : "")
    }

    static let reducedMarker = "[the rest of this output was removed to fit the context; run the check again for it]"

    /// A failed build or test run's output as a delegated child keeps it when
    /// its context is full: the status line and the app's own summary (the
    /// failed tests or the crash, or the build report's errors without their
    /// source excerpts). Nil when `output` is not a failed check's.
    static func reducedFailedCheck(command: String, output: String) -> String? {
        guard let kind = TerminalVerificationClassifier.action(for: command) ?? TerminalBuildVerification.action(command),
              kind == "build" || kind == "test", !output.hasSuffix(reducedMarker) else { return nil }
        let lines = output.components(separatedBy: "\n")
        guard let status = lines.first else { return nil }
        let failedStatus = (status.hasPrefix("[exit status ") && status != "[exit status 0]")
            || status.hasPrefix("[terminated by signal ")
        let digestLeads = TestFailureDigest.leads(output)
        let buildReport = lines.firstIndex { $0.hasPrefix("Build failed: ") }
        guard failedStatus || digestLeads || buildReport != nil else { return nil }
        var kept = [status]
        if digestLeads {
            for line in lines.dropFirst() {
                guard line.hasPrefix(TestFailureDigest.failuresLead) || line.hasPrefix(TestFailureDigest.crashLead)
                    || line.hasPrefix("- ") || line.hasPrefix("…and ") || line.hasPrefix("Reported by: ")
                    || line.hasPrefix("Running when it crashed: ") else { break }
                kept.append(line)
            }
        } else if let buildReport {
            kept.append(lines[buildReport])
            let errors = lines[(buildReport + 1)...].filter {
                $0.range(of: #"^[^\s].*:\d+:\d+: "#, options: .regularExpression) != nil
            }
            kept += errors.prefix(12)
        }
        kept.append(reducedMarker)
        let reduced = kept.joined(separator: "\n")
        return reduced.utf8.count < output.utf8.count ? reduced : nil
    }
}
