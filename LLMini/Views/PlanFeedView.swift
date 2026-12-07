import AppKit
import Observation
import SwiftUI

// The feed of a conversation: each run as its plan, each step holding the
// work done while it was in progress (`PlanFeedGrouping`), and inside a step
// the blocks of the canvas. This file turns saved messages into those values
// and draws a list of blocks; `ConversationView` supplies the rows that keep
// their present look and every action.

// MARK: - What the reader opened

/// Which steps, thoughts, commands and files the reader opened. A finished
/// step is closed until the reader opens it; its content is not built before.
@MainActor @Observable
final class FeedExpansion {
    var steps: Set<String> = []
    var thoughts: Set<ObjectIdentifier> = []
    var commands: Set<String> = []
    var commandBlocks: Set<ObjectIdentifier> = []
    var files: Set<String> = []
    var summaries: Set<UUID> = []
    /// Changes with every toggle, for the transcript's redraw key.
    private(set) var revision: UInt64 = 0

    func toggle<Value: Hashable>(_ keyPath: ReferenceWritableKeyPath<FeedExpansion, Set<Value>>, _ value: Value) {
        if self[keyPath: keyPath].remove(value) == nil { self[keyPath: keyPath].insert(value) }
        revision &+= 1
    }
}

// MARK: - Values derived once per message

/// Line counts of a saved diff and the verdict of a saved command output do
/// not change after the row is written; a long chat reads them once.
@MainActor
final class FeedDerivedCache {
    private var statistics: [ObjectIdentifier: (count: Int, value: UnifiedDiffStatistics)] = [:]
    private var checks: [ObjectIdentifier: (count: Int, value: AgentProgressLinePolicy.Checks)] = [:]

    func statistics(_ message: StoredMessage) -> UnifiedDiffStatistics? {
        guard let diff = message.toolDiffText else { return nil }
        let identity = ObjectIdentifier(message)
        if let cached = statistics[identity], cached.count == diff.utf8.count { return cached.value }
        let value = UnifiedDiffStatistics(diff)
        statistics[identity] = (diff.utf8.count, value)
        return value
    }

    func checks(_ message: StoredMessage) -> AgentProgressLinePolicy.Checks {
        let identity = ObjectIdentifier(message)
        let count = message.content.utf8.count
        if let cached = checks[identity], cached.count == count { return cached.value }
        var value = AgentProgressLinePolicy.Checks()
        value.consume(message.content)
        checks[identity] = (count, value)
        return value
    }
}

// MARK: - The feed of one prompt

@MainActor
struct FeedStep: Identifiable {
    let id: String
    let key: PlanStepKey
    var line: FeedStepLine
    let isCurrent: Bool
    let items: [ConversationTimelineItem]
}

/// One prompt and everything that answered it: a planned run as its steps,
/// anything else as plain blocks. Notes the user sent into the run belong to it.
///
/// The feed is the run as it went: the steps that began, each where it
/// ended, and the step the run is at last, with its work. A step that has
/// not begun has no place in it; the whole plan, with the steps ahead, opens
/// from the plan's header and from the composer (`FeedPlanOutline`). The
/// header comes first under the prompt: what the run did before it wrote the
/// plan is the first row under it (`beforePlan`), not loose work above it.
@MainActor
struct FeedTurn: Identifiable {
    let id: ObjectIdentifier
    /// The identity of the newest timeline turn merged into this one.
    let lastTurnID: ObjectIdentifier
    let turnIDs: [ObjectIdentifier]
    let prompt: ConversationTimelineItem?
    /// The planned Agent run of this prompt.
    let run: AgentRunRecord?
    /// Work drawn loose above the plan: a turn without a plan, or a run whose
    /// plan's history the app did not keep, so nothing says when it began.
    let before: [ConversationTimelineItem]
    /// The work the run did before it wrote its plan, as the first row under
    /// the plan's header: "Before the plan · 2 commands · 0:04". Not a step:
    /// the popover does not list it and "3 of 13" does not count it.
    var beforePlan: FeedStep? = nil
    /// The steps the feed draws, in the order they were worked on.
    let steps: [FeedStep]
    let after: [ConversationTimelineItem]
    /// Every row of the turn, as the timeline has it.
    let items: [ConversationTimelineItem]
    /// Captions of the notes the user added, by message.
    let noteCaptions: [ObjectIdentifier: String]
    /// Every step of the plan in its order, the ones ahead too.
    var plan: [FeedStep] = []

    var hasPlan: Bool { !plan.isEmpty }
    var stepsDone: Int { plan.filter { $0.line.number != nil && $0.line.state == .done }.count }
    var stepsTotal: Int { plan.filter { $0.line.number != nil }.count }

    /// The whole plan for the popover. `scrollID` names the feed's row of a step.
    func outline(scrollID: (FeedStep) -> String) -> FeedPlanOutline? {
        let shown = Set(steps.map(\.id))
        let rows: [FeedPlanOutline.Row] = plan.compactMap { step in
            guard let number = step.line.number else { return nil }
            let mark: FeedMark.Kind
            switch step.line.state {
            case .done: mark = .done
            case .working: mark = .working
            case .waiting: mark = .waiting
            case .failed: mark = .stopped
            case .paused: mark = .paused
            case .left, .next: mark = .next
            }
            return .init(id: scrollID(step), number: number, title: step.line.title, mark: mark,
                         opensStep: shown.contains(step.id))
        }
        return rows.isEmpty ? nil : FeedPlanOutline(rows: rows)
    }
}

/// What the builder needs to know about the run that is going on.
struct FeedLiveState: Equatable {
    var isLive = false
    var isWaitingForUser = false
    /// The plan the live run shows now. It leads the saved one, and a run
    /// whose state was not saved yet has only this.
    /// Why the newest run is not going on, for the step it stopped in.
    var stopReason: String? = nil
    var stoppedWithError = false
    var tasks: [PlanJournalEntry.Step] = []
}

#if DEBUG
/// Where the feed's own time goes, for the long-chat measurements.
@MainActor enum FeedProbe {
    static var seconds: [String: Double] = [:]
    static func measure<T>(_ name: String, _ work: () -> T) -> T {
        let start = CFAbsoluteTimeGetCurrent()
        defer { seconds[name, default: 0] += CFAbsoluteTimeGetCurrent() - start }
        return work()
    }
}
#endif

@MainActor
enum PlanFeedBuilder {
    static let commandTools: Set<String> = [TerminalToolbox.toolName, WorkspaceCommandToolbox.toolName, SafeShellToolbox.toolName]

    /// Turns of the timeline as the feed draws them.
    /// - Parameter messages: every saved message of the chat in transcript
    ///   order. A pass that only called tools has no row of its own, but it
    ///   is part of its step's time and of the order the rule reads.
    static func turns(
        _ timeline: [ConversationTimelineTurn],
        messages sorted: [StoredMessage],
        runs: [ObjectIdentifier?: [AgentRunRecord]],
        live: FeedLiveState,
        cache: FeedDerivedCache
    ) -> [FeedTurn] {
        // A note delivered into a run continues the turn of that run.
        var merged: [[ConversationTimelineTurn]] = []
        for turn in timeline {
            let user = turn.items.first?.message
            if user?.isUser == true, user?.deliveredAfterStepStorage != nil, !merged.isEmpty {
                merged[merged.count - 1].append(turn)
            } else {
                merged.append([turn])
            }
        }
        // Where each turn begins in the transcript: its first message.
        var position: [ObjectIdentifier: Int] = [:]
        for (index, message) in sorted.enumerated() { position[ObjectIdentifier(message)] = index }
        let starts = merged.map { position[$0[0].id] }
        return merged.enumerated().map { index, group in
            var saved: [StoredMessage] = []
            if let start = starts[index] {
                let end = starts.dropFirst(index + 1).compactMap { $0 }.first ?? sorted.count
                if start < end { saved = Array(sorted[start..<end]) }
            }
            return build(group, saved: saved, runs: group.flatMap { runs[$0.id] ?? [] },
                         live: index == merged.count - 1 ? live : FeedLiveState(), cache: cache)
        }
    }

    private static func build(
        _ group: [ConversationTimelineTurn], saved: [StoredMessage], runs: [AgentRunRecord],
        live: FeedLiveState, cache: FeedDerivedCache
    ) -> FeedTurn {
        let items = group.flatMap(\.items)
        let prompt = items.first.flatMap { $0.message.isUser ? $0 : nil }
        let body = Array(items.dropFirst(prompt == nil ? 0 : 1))
        let agentRun = runs.last { record in
            (record.kind == "agent" || record.kind == "agent-resume") && record.runtimeState?.councilConfiguration == nil
        }
        let savedSteps = agentRun?.runtimeState.map(PlanJournal.steps(ofSaved:)) ?? []
        // A live run's own plan leads the saved one.
        let planSteps = live.isLive && !live.tasks.isEmpty ? live.tasks : savedSteps
        let run = planSteps.isEmpty ? nil : agentRun
        func turn(before: [ConversationTimelineItem], beforePlan: FeedStep? = nil, steps: [FeedStep],
                  after: [ConversationTimelineItem], notes: [ObjectIdentifier: String]) -> FeedTurn {
            FeedTurn(id: group[0].id, lastTurnID: group[group.count - 1].id, turnIDs: group.map(\.id), prompt: prompt,
                     run: run, before: before, beforePlan: beforePlan, steps: shown(steps), after: after, items: items,
                     noteCaptions: notes, plan: steps)
        }
        guard !planSteps.isEmpty else {
            var notes: [ObjectIdentifier: String] = [:]
            for item in body where item.message.isUser { notes[ObjectIdentifier(item.message)] = String(localized: "Note") }
            return turn(before: body, steps: [], after: [], notes: notes)
        }

        // One entry per message, in transcript order: the saved messages
        // after the prompt (a row of another run's subagent is not this run's
        // work), or the rows themselves when the transcript was not given.
        var messages: [StoredMessage] = []
        var seen = Set<ObjectIdentifier>()
        if let prompt { seen.insert(ObjectIdentifier(prompt.message)) }
        for message in saved where seen.insert(ObjectIdentifier(message)).inserted {
            if message.isTool, message.toolChildRunIdentifier != nil, message.toolName != SubagentToolProvider.toolName { continue }
            messages.append(message)
        }
        for item in body where seen.insert(ObjectIdentifier(item.message)).inserted { messages.append(item.message) }
        messages.sort { $0.timestamp < $1.timestamp }
        let journal = run?.planJournal.entries ?? []
        let grouped = PlanFeedGrouping.group(
            messages: messages.map { message in
                PlanFeedGrouping.Message<ObjectIdentifier>(id: ObjectIdentifier(message),
                      role: message.isUser ? .user : message.isTool ? .tool : .assistant, timestamp: message.timestamp)
            },
            journal: journal, plan: planSteps)

        let spans = PlanFeedTiming.spans(messages.map { message in
            PlanFeedTiming.Sample(role: message.isUser ? .user : message.isTool ? .tool : .assistant, timestamp: message.timestamp,
                  generationSeconds: message.isUser || message.isTool ? nil : message.generationDurationSeconds)
        })
        var spanByMessage: [ObjectIdentifier: TimeInterval] = [:]
        for (message, span) in zip(messages, spans) { spanByMessage[ObjectIdentifier(message)] = span }
        var itemsByMessage: [ObjectIdentifier: [ConversationTimelineItem]] = [:]
        for item in body { itemsByMessage[ObjectIdentifier(item.message), default: []].append(item) }
        var messageByIdentity: [ObjectIdentifier: StoredMessage] = [:]
        for message in messages { messageByIdentity[ObjectIdentifier(message)] = message }
        func rows(_ identities: [ObjectIdentifier]) -> [ConversationTimelineItem] {
            identities.flatMap { itemsByMessage[$0] ?? [] }
        }
        let runIdentifier = run?.id.uuidString.lowercased() ?? "live"
        var notes: [ObjectIdentifier: String] = [:]
        let total = grouped.steps.filter { $0.number != nil }.count

        let steps: [FeedStep] = grouped.steps.map { step in
            let stepItems = rows(step.messages)
            let stepMessages = step.messages.compactMap { messageByIdentity[$0] }
            for message in stepMessages where message.isUser {
                notes[ObjectIdentifier(message)] = step.number.flatMap { $0 < total ? $0 + 1 : nil }
                    .map { String(localized: "Note · read before step \($0)") } ?? String(localized: "Note")
            }
            let worked = step.messages.reduce(0) { $0 + (spanByMessage[$1] ?? 0) }
            var line = FeedStepLine(id: runIdentifier + "." + step.key.title + "#\(step.key.occurrence)",
                                    number: step.number, title: MCPToolLabels.shared.displayText(step.title), state: .next)
            line.hasContent = !stepItems.isEmpty
            if !stepItems.isEmpty { line.time = PlanFeedTiming.clock(worked) }
            // The pass being written is not read here: its numbers change as it goes.
            let finishedPasses = live.isLive ? stepMessages.filter { $0 !== messages.last } : stepMessages
            let speeds = finishedPasses.filter { !$0.isUser && !$0.isTool && $0.tokensPerSecond > 0 }.map(\.tokensPerSecond)
            if !speeds.isEmpty {
                line.speed = String(format: String(localized: "%.1f tok/s"), locale: Locale.current,
                                    speeds.reduce(0, +) / Double(speeds.count))
            }
            if step.status == .done {
                line.state = .done
            } else if step.isCurrent, live.isLive {
                line.state = live.isWaitingForUser ? .waiting : .working
                if let last = messages.last {
                    let prior = worked - (step.messages.last == ObjectIdentifier(last) ? (spanByMessage[ObjectIdentifier(last)] ?? 0) : 0)
                    line.clockStart = last.timestamp.addingTimeInterval(-prior)
                }
            } else if step.isCurrent, let reason = live.stopReason {
                line.state = live.stoppedWithError ? .failed(reason) : .paused(reason)
            } else {
                line.state = stepItems.isEmpty ? .next : .left
            }
            if line.state == .done || line.state == .left {
                line.result = result(of: stepMessages, cache: cache)
            }
            return FeedStep(id: line.id, key: step.key, line: line, isCurrent: step.isCurrent, items: stepItems)
        }
        for item in rows(grouped.before + grouped.after) where item.message.isUser {
            notes[ObjectIdentifier(item.message)] = String(localized: "Note")
        }
        // The work before the first plan is named only when the app saw that
        // plan written: a run whose plan's history was rebuilt from what its
        // state still held (an older build's) cannot tell, and keeps it loose.
        let beforeItems = rows(grouped.before)
        if run?.planJournalData != nil, !journal.isEmpty, !beforeItems.isEmpty {
            let beforeMessages = grouped.before.compactMap { messageByIdentity[$0] }
            var line = FeedStepLine(id: runIdentifier + ".before-plan", number: nil,
                                    title: String(localized: "Before the plan"), state: .done)
            line.isBeforePlan = true
            line.hasContent = true
            line.time = PlanFeedTiming.clock(grouped.before.reduce(0) { $0 + (spanByMessage[$1] ?? 0) })
            line.result = beforePlanResult(of: beforeMessages, cache: cache)
            let beforePlan = FeedStep(id: line.id, key: PlanStepKey(title: "", occurrence: -1), line: line,
                                      isCurrent: false, items: beforeItems)
            return turn(before: [], beforePlan: beforePlan, steps: steps, after: rows(grouped.after), notes: notes)
        }
        return turn(before: beforeItems, steps: steps, after: rows(grouped.after), notes: notes)
    }

    /// The steps the feed draws: those that began, in the plan's order, and
    /// the step the run is at last, so that nothing stands between its work
    /// and the composer. A step ahead is not drawn.
    static func shown(_ plan: [FeedStep]) -> [FeedStep] {
        let began = plan.filter { $0.line.state != .next }
        return began.filter { !$0.isCurrent } + began.filter(\.isCurrent)
    }

    // MARK: A finished step's line

    static func isCommand(_ message: StoredMessage) -> Bool {
        message.isTool && commandTools.contains(message.toolName ?? "")
    }

    /// A saved change of one file that succeeded.
    static func isFileChange(_ message: StoredMessage) -> Bool {
        message.isTool && message.toolRelativePath != nil && message.toolDiffText != nil
            && (message.toolOutcomeKind?.isSuccess ?? true)
    }

    /// A row whose approval or refusal is part of what it says keeps its present look.
    static func keepsOwnRow(_ message: StoredMessage) -> Bool {
        message.toolApprovalGranted == true || message.toolUserInstruction != nil
            || message.toolOutcomeKind == .declined
    }

    static func result(of messages: [StoredMessage], cache: FeedDerivedCache) -> FeedStepResult {
        var result = FeedStepResult()
        var order: [String] = []
        var added: [String: Int?] = [:]
        for message in messages where isFileChange(message) {
            guard let path = message.toolRelativePath else { continue }
            let statistics = cache.statistics(message)
            let count: Int? = statistics.flatMap { $0.isPartial ? nil : $0.added }
            if let existing = added[path] {
                added[path] = existing.flatMap { value in count.map { value + $0 } }
            } else {
                order.append(path); added[path] = count
            }
        }
        let shown = order.count > 2 ? Array(order.prefix(1)) : order
        result.files = shown.map { .init(name: ($0 as NSString).lastPathComponent, added: added[$0] ?? nil) }
        result.moreFiles = order.count - shown.count

        // The newest of the two says how the step ended: the model's last
        // text, or the verdict of a build or test that ran after it. Read
        // from the end and stop at the first: a long step is not read whole.
        for message in messages.reversed() {
            if isCommand(message) {
                let checks = cache.checks(message)
                if let tests = checks.tests {
                    result.phrase = tests.passed ? String(localized: "tests passed") : String(localized: "tests failed")
                    break
                } else if let build = checks.build {
                    result.phrase = build.passed ? String(localized: "build ok") : String(localized: "build failed")
                    break
                }
            } else if !message.isUser, !message.isTool, hasAnswer(message) {
                let phrase = lastPhrase(visibleAnswer(message))
                if !phrase.isEmpty { result.phrase = phrase; break }
            }
        }
        if result.phrase == nil, let command = messages.last(where: { isCommand($0) }) {
            let text = commandText(command)
            if text.count <= 48 { result.phrase = text }
        }
        return result
    }

    /// The line of the work before the plan: the files it changed, as a
    /// step's line names them, then how many commands ran ("2 commands"), then
    /// the last thing the model said or the check that passed. The count
    /// stands for the commands: the text of the last one is not repeated.
    static func beforePlanResult(of messages: [StoredMessage], cache: FeedDerivedCache) -> FeedStepResult {
        var line = Self.result(of: messages, cache: cache)
        let commands = messages.filter { isCommand($0) }
        guard let last = commands.last else { return line }
        let count = String(localized: "\(commands.count) commands")
        let phrase = line.phrase.flatMap { $0.isEmpty || $0 == commandText(last) ? nil : $0 }
        line.phrase = [count, phrase].compactMap { $0 }.joined(separator: " · ")
        return line
    }

    /// Whether the pass wrote text of its own, without reading that text for
    /// tool markup: the row that draws it does that.
    static func hasAnswer(_ message: StoredMessage) -> Bool {
        let answer = message.parsedThinking.answer
        guard !AssistantTranscriptPresentationPolicy.visibleAnswer(answer).isEmpty else { return false }
        return !FeedCutPass.hasCutMark(answer) || !FeedCutPass.kept(answer, stripsMarker: false).isEmpty
    }

    static func visibleAnswer(_ message: StoredMessage) -> String {
        FeedCutPass.kept(AssistantTranscriptPresentationPolicy.visibleAnswer(
            ToolCallMarkupPresentationPolicy.visibleText(message.parsedThinking.answer, toolNames: [])), stripsMarker: false)
    }

    /// What a cut or stopped pass kept: its thought and the beginning of its
    /// text, without the marker and the note the app wrote for the model.
    static func keptText(_ message: StoredMessage) -> String {
        let display = message.stoppedAgentPassDisplayText ?? message.content
        let parsed = message.thinking(for: display)
        let thought = AssistantReasoningText.value(parsed)
        let answer = FeedCutPass.kept(ToolCallMarkupPresentationPolicy.visibleText(parsed.answer, toolNames: []))
        return [FeedCutPass.kept(thought), answer].filter { !$0.isEmpty }.joined(separator: "\n\n")
    }

    /// The words of a cut pass's line: its notice's own, or the saved cause's.
    static func cutWords(_ message: StoredMessage, notice: StoredMessage?) -> String? {
        if let notice, !notice.content.isEmpty { return notice.content }
        switch FeedCutPass.cause(of: message.stoppedAgentPassDisplayText ?? message.content,
                                 isDisplayText: message.stoppedAgentPassDisplayText != nil) {
        case .limit: return String(localized: "The response reached the output limit.")
        case .interrupted: return String(localized: "Interrupted")
        // The user's own Stop and Pause leave the pass where it is: its text
        // stays readable, with Copy and Regenerate under it.
        case .stopped, .paused, nil: return nil
        }
    }

    /// The last sentence of the model's text, without Markdown marks.
    static func lastPhrase(_ answer: String) -> String {
        let paragraph = ThoughtExcerpt.paragraphs(answer).last ?? ""
        let sentence = ThoughtExcerpt.sentences(paragraph).last ?? paragraph
        let plain = sentence.replacingOccurrences(of: "**", with: "").replacingOccurrences(of: "`", with: "")
            .trimmingCharacters(in: CharacterSet(charactersIn: " .:#*-\t"))
        return String(plain.prefix(140))
    }

    // MARK: Commands and files as values

    static func commandText(_ message: StoredMessage) -> String {
        let request = message.toolRequestText ?? message.toolSummary ?? ""
        let text = message.toolName == TerminalToolbox.toolName
            ? TerminalDetailPolicy.command(request).shell
            : (message.toolSummary ?? TerminalDetailPolicy.arguments(request))
        return FeedCommand.oneLine(TerminalDetailPolicy.relative(text, root: message.thread?.projectPath))
    }

    static func command(_ message: StoredMessage, duration: TimeInterval?) -> FeedCommand {
        let output = TerminalDetailPolicy.output(message.content)
        let body = output.body.components(separatedBy: "\n")
            .filter { !$0.hasPrefix("Full command output: ") }.joined(separator: "\n")
        let exit = ToolRowPresentationPolicy.nonzeroExitCode(toolName: message.toolName, output: message.content,
                                                             feedback: message.toolCommandFeedback)
        let failed = exit != nil || !(message.toolOutcomeKind?.isSuccess ?? !ToolActivityPresentation.isFailure(message.content))
        var command = FeedCommand(id: message.toolCallIdentifier ?? String(describing: ObjectIdentifier(message)),
                                  text: commandText(message))
        command.outcome = failed ? .failed : .succeeded
        command.duration = duration.map(FeedDuration.command)
        command.exitCode = exit
        command.output = TerminalDetailPolicy.tail(body.trimmingCharacters(in: .newlines))
        if failed {
            command.error = FeedCommand.errorLine(in: body)
        } else {
            command.result = FeedCommand.inlineResult(body)
        }
        return command
    }

    /// One row per file of a stretch of work, with the counts of all its changes.
    static func files(_ messages: [StoredMessage], cache: FeedDerivedCache) -> [(file: FeedFile, edits: [StoredMessage])] {
        var order: [String] = []
        var rows: [String: (file: FeedFile, edits: [StoredMessage])] = [:]
        for message in messages {
            guard let path = message.toolRelativePath else { continue }
            let statistics = cache.statistics(message)
            let counts: (Int, Int)? = statistics.flatMap { $0.isPartial ? nil : ($0.added, $0.removed) }
            if var row = rows[path] {
                row.file.edits += 1
                row.file.added = row.file.added.flatMap { value in counts.map { value + $0.0 } }
                row.file.removed = row.file.removed.flatMap { value in counts.map { value + $0.1 } }
                row.edits.append(message)
                rows[path] = row
            } else {
                order.append(path)
                var file = FeedFile(id: String(describing: ObjectIdentifier(message)),
                                    path: TerminalDetailPolicy.relative(path, root: message.thread?.projectPath))
                file.created = message.toolDiffText?.hasPrefix("--- /dev/null\n") == true
                file.added = counts?.0; file.removed = counts?.1
                rows[path] = (file, [message])
            }
        }
        return order.compactMap { rows[$0] }
    }

    /// How many tests the run's last passing test command reported. The
    /// terminal's own status line says it; a test runner's summary otherwise.
    static func testsPassed(in messages: [StoredMessage]) -> Int? {
        let patterns = [#"^\[exit status 0 · tests ([0-9]+)/[0-9]+ passed\]"#, #"TESTS OK: ([0-9]+) passed"#,
                        #"Test run with ([0-9]+) tests?[^\n]* passed"#, #"Executed ([0-9]+) tests?, with (?:[0-9]+ tests? skipped and )?0 failures"#]
        for message in messages.reversed() where isCommand(message) {
            let text = message.content
            for pattern in patterns {
                guard let regex = try? NSRegularExpression(pattern: pattern, options: [.anchorsMatchLines]),
                      let match = regex.matches(in: text, range: NSRange(text.startIndex..., in: text)).last,
                      let range = Range(match.range(at: 1), in: text), let count = Int(text[range]), count > 0 else { continue }
                return count
            }
        }
        return nil
    }

    static func thought(_ messages: [StoredMessage]) -> FeedThought {
        var seconds = 0.0, tokens = 0
        var knowsSeconds = false, knowsTokens = false
        for message in messages {
            let count = message.reasoningLimitReceipts.compactMap(\.tokens).reduce(0, +)
            guard count > 0 else { continue }
            tokens += count; knowsTokens = true
            // The pass's own speed turns its reasoning tokens into seconds.
            if message.tokensPerSecond > 0 { seconds += Double(count) / message.tokensPerSecond; knowsSeconds = true }
        }
        var thought = FeedThought(passes: messages.map { AssistantReasoningText.value($0.parsedThinking) }.filter { !$0.isEmpty },
                                  seconds: knowsSeconds ? seconds : nil, tokens: knowsTokens ? tokens : nil)
        // A thought the user stopped or paused keeps saying so.
        if let last = messages.last, !last.parsedThinking.isThinkingFinished || !hasAnswer(last) {
            switch FeedCutPass.cause(of: last.stoppedAgentPassDisplayText ?? last.content, isDisplayText: false) {
            case .stopped: thought.word = String(localized: "Stopped")
            case .paused: thought.word = String(localized: "Paused")
            default: break
            }
        }
        return thought
    }
}

// MARK: - The blocks of a stretch of work

/// A block of the feed. Work between two pieces of the model's text is one
/// stretch: its reads and other tool rows, then the files it changed (one row
/// a file), then its commands as one block, then its thoughts as one thought
/// that shows what the model decided last.
enum FeedBlock: Identifiable {
    /// A row that keeps its present look: the model's text, a tool row the
    /// canvas has no block for, a notice.
    case row(ConversationTimelineItem)
    case note(ConversationTimelineItem, caption: String)
    case thought(anchor: StoredMessage, messages: [StoredMessage])
    case liveThought(StoredMessage)
    /// The tool call the pass being written is writing now, if any.
    case liveCall(StoredMessage)
    case commands(anchor: StoredMessage, messages: [StoredMessage])
    case files(anchor: StoredMessage, messages: [StoredMessage])
    case rule(StoredMessage)
    /// A pass the app cut or the user stopped: one quiet line with the reason.
    case cut(pass: StoredMessage, words: String)

    var id: String {
        switch self {
        case .row(let item): "row." + String(describing: item.id)
        case .note(let item, _): "note." + String(describing: item.id)
        case .thought(let anchor, _): "thought." + String(describing: ObjectIdentifier(anchor))
        case .liveThought(let message): "thinking." + String(describing: ObjectIdentifier(message))
        case .liveCall(let message): "writing." + String(describing: ObjectIdentifier(message))
        case .commands(let anchor, _): "commands." + String(describing: ObjectIdentifier(anchor))
        case .files(let anchor, _): "files." + String(describing: ObjectIdentifier(anchor))
        case .rule(let message): "rule." + String(describing: ObjectIdentifier(message))
        case .cut(let pass, _): "cut." + String(describing: ObjectIdentifier(pass))
        }
    }

    /// - Parameters:
    ///   - streaming: the pass being written now, whose unfinished reasoning runs in the feed.
    ///   - streamingShape: whether that pass has reasoning and text so far. The
    ///     transcript must not read the text of the pass being written: it
    ///     would then be rebuilt with every token.
    ///   - streamingKeepsEmptyRow: outside a structured run the pass being
    ///     written draws its own status before its first word.
    ///   - hidesCompletion: the run's summary block stands for its `agent_completed` row.
    @MainActor
    static func blocks(
        for items: [ConversationTimelineItem], notes: [ObjectIdentifier: String] = [:],
        streaming: StoredMessage? = nil, streamingShape: LiveAssistantShape? = nil,
        streamingKeepsEmptyRow: Bool = false, hidesCompletion: Bool = false
    ) -> [FeedBlock] {
        var result: [FeedBlock] = []
        var others: [ConversationTimelineItem] = []
        var files: [StoredMessage] = []
        var commands: [StoredMessage] = []
        var thoughts: [StoredMessage] = []

        func flush() {
            result.append(contentsOf: others.map(FeedBlock.row))
            if let first = files.first { result.append(.files(anchor: first, messages: files)) }
            if let first = commands.first { result.append(.commands(anchor: first, messages: commands)) }
            if let first = thoughts.first { result.append(.thought(anchor: first, messages: thoughts)) }
            others.removeAll(keepingCapacity: true); files.removeAll(keepingCapacity: true)
            commands.removeAll(keepingCapacity: true); thoughts.removeAll(keepingCapacity: true)
        }

        // A notice the app wrote about a pass it cut belongs to the pass before
        // it: the two are one line.
        var notices: [ObjectIdentifier: StoredMessage] = [:]
        var paired = Set<ObjectIdentifier>()
        var lastPass: StoredMessage?
        for item in items {
            if !item.message.isUser, !item.message.isTool { lastPass = item.message }
            else if item.message.toolName == "generation_notice", let pass = lastPass, pass !== streaming,
                    notices[ObjectIdentifier(pass)] == nil {
                notices[ObjectIdentifier(pass)] = item.message
                paired.insert(ObjectIdentifier(item.message))
            }
        }
        var cut = Set<ObjectIdentifier>()
        var addsLiveCall = streaming != nil

        for item in items {
            let message = item.message
            if paired.contains(ObjectIdentifier(message)) || cut.contains(ObjectIdentifier(message)) { continue }
            if !message.isUser, !message.isTool, message !== streaming,
               let words = PlanFeedBuilder.cutWords(message, notice: notices[ObjectIdentifier(message)]) {
                // Its thought and its text stand behind the line, not beside it.
                cut.insert(ObjectIdentifier(message))
                flush()
                result.append(.cut(pass: message, words: words))
                continue
            }
            if message.isUser {
                flush()
                result.append(.note(item, caption: notes[ObjectIdentifier(message)] ?? String(localized: "Note")))
            } else if message.isTool {
                let name = message.toolName ?? ""
                if name == "context_compaction" {
                    flush(); result.append(.rule(message))
                } else if name == "agent_completed", hidesCompletion {
                    continue
                } else if WorkTracePresentationPolicy.unfoldedToolNames.contains(name) {
                    flush(); result.append(.row(item))
                } else if PlanFeedBuilder.keepsOwnRow(message) {
                    others.append(item)
                } else if PlanFeedBuilder.isCommand(message) {
                    commands.append(message)
                } else if PlanFeedBuilder.isFileChange(message) {
                    files.append(message)
                } else {
                    others.append(item)
                }
            } else if message === streaming {
                // The pass being written. Its row and its live thought read its
                // text themselves; here only its shape is known.
                let reasons: Bool, answers: Bool
                switch item.assistantPresentation {
                case .thinkingOnly: reasons = true; answers = false
                case .answerOnly: reasons = false; answers = streamingShape?.hasAnswer ?? true
                case .complete: reasons = streamingShape?.hasReasoning ?? false; answers = streamingShape?.hasAnswer ?? true
                }
                if reasons { flush(); result.append(.liveThought(message)) }
                if item.assistantPresentation != .thinkingOnly, answers || streamingKeepsEmptyRow {
                    flush()
                    result.append(.row(ConversationTimelineItem(
                        message: message, toolMessages: [], runDurationMessage: nil,
                        assistantPresentation: .answerOnly, showsAssistantAvatar: false)))
                }
                // The call it may be writing: shown only while one is written.
                if addsLiveCall { addsLiveCall = false; flush(); result.append(.liveCall(message)) }
            } else {
                let parsed = message.parsedThinking
                let reasons = !AssistantReasoningText.value(parsed).isEmpty
                let answers = PlanFeedBuilder.hasAnswer(message)
                if item.assistantPresentation != .answerOnly, reasons { thoughts.append(message) }
                guard item.assistantPresentation != .thinkingOnly else { continue }
                // The model's text ends a stretch. A pass without text keeps a
                // row only for what that row alone says: an output limit or a
                // stop marker.
                let keepsRow = answers || message.chatOutputLimitStorage != nil
                    || (!reasons && AgentUXPresentationPolicy.terminalMarkerCaption(parsed.answer) != nil)
                if keepsRow {
                    flush()
                    result.append(.row(ConversationTimelineItem(
                        message: message, toolMessages: [], runDurationMessage: nil,
                        assistantPresentation: .answerOnly, showsAssistantAvatar: false)))
                }
            }
        }
        flush()
        return result
    }
}

// MARK: - Drawing a list of blocks

/// What a list of blocks needs from the conversation.
@MainActor
struct FeedHost {
    /// A row in its present look.
    var row: (ConversationTimelineItem) -> AnyView
    /// A tool row as its opened detail alone.
    var detail: (StoredMessage) -> AnyView
    var note: (ConversationTimelineItem, String) -> AnyView
    /// How long a tool call ran, by its call identifier.
    var duration: (StoredMessage) -> TimeInterval?
    var copy: (String) -> Void
    var openText: (_ title: String, _ text: String, _ monospaced: Bool) -> Void
    var cache: FeedDerivedCache
}

struct FeedBlocksView: View {
    let blocks: [FeedBlock]
    var gap: CGFloat = FeedMetrics.openGap
    /// A long list of loose blocks builds only what is on screen.
    var lazy = false
    let expansion: FeedExpansion
    let host: FeedHost

    var body: some View {
        if lazy {
            LazyVStack(alignment: .leading, spacing: gap) { rows }
        } else {
            VStack(alignment: .leading, spacing: gap) { rows }
        }
    }

    private var rows: some View {
        ForEach(blocks) { block in
            view(for: block).frame(maxWidth: .infinity, alignment: .leading)
        }
    }

    @ViewBuilder private func view(for block: FeedBlock) -> some View {
        switch block {
        case .row(let item): host.row(item)
        case .note(let item, let caption): host.note(item, caption)
        case .rule: FeedRuleNote(text: String(localized: "Earlier steps summarized to free context"))
        case .cut(let pass, let words):
            let identity = ObjectIdentifier(pass)
            FeedCutPassBlock(words: words, kept: PlanFeedBuilder.keptText(pass),
                expanded: expansion.thoughts.contains(identity), toggle: { expansion.toggle(\.thoughts, identity) })
        case .liveThought(let message): FeedLiveThinking(message: message)
        case .liveCall: FeedLiveCall()
        case .thought(let anchor, let messages):
            let thought = PlanFeedBuilder.thought(messages)
            let identity = ObjectIdentifier(anchor)
            FeedThoughtBlock(thought: thought, expanded: expansion.thoughts.contains(identity),
                toggle: { expansion.toggle(\.thoughts, identity) },
                copy: { host.copy(thought.text) },
                openInWindow: { host.openText(String(localized: "Reasoning"), thought.text, false) })
        case .commands(let anchor, let messages):
            let identity = ObjectIdentifier(anchor)
            let commands = messages.map { PlanFeedBuilder.command($0, duration: host.duration($0)) }
            let outputs = Dictionary(zip(commands.map(\.id), messages.map(\.content)), uniquingKeysWith: { first, _ in first })
            FeedCommandsBlock(commands: commands, expandedIDs: expansion.commands,
                showsAll: expansion.commandBlocks.contains(identity),
                toggle: { expansion.toggle(\.commands, $0.id) },
                toggleAll: { expansion.toggle(\.commandBlocks, identity) },
                copyOutput: { host.copy(outputs[$0.id] ?? $0.output) },
                openOutput: { host.openText($0.text, outputs[$0.id] ?? $0.output, true) })
        case .files(_, let messages):
            VStack(alignment: .leading, spacing: 6) {
                ForEach(PlanFeedBuilder.files(messages, cache: host.cache), id: \.file.id) { row in
                    let open = expansion.files.contains(row.file.id)
                    FeedFileRow(file: row.file, expanded: open, toggle: { expansion.toggle(\.files, row.file.id) })
                    if open {
                        ForEach(row.edits, id: \.persistentModelID) { edit in host.detail(edit) }
                    }
                }
            }
        }
    }
}

/// One step of the plan: its line and, when the step is in work or the reader
/// opened it, the blocks of its work. A closed step builds only its line.
struct FeedStepSection<Actions: View>: View {
    let step: FeedStep
    let expansion: FeedExpansion
    let host: FeedHost
    let blocks: ([ConversationTimelineItem]) -> [FeedBlock]
    /// An opened stretch of many blocks builds only what is on screen.
    var lazyAbove = Int.max
    /// What can be done about a step the run stopped in.
    @ViewBuilder var actions: Actions

    private var isOpenStep: Bool { step.line.state == .working || step.line.state == .waiting }
    private var isStopped: Bool {
        switch step.line.state {
        case .failed, .paused: true
        default: false
        }
    }

    var body: some View {
        let expanded = isOpenStep || (step.line.hasContent && expansion.steps.contains(step.id))
        VStack(alignment: .leading, spacing: isOpenStep ? 12 : 10) {
            VStack(alignment: .leading, spacing: 6) {
                FeedStepRow(line: step.line, expanded: expanded, toggle: { expansion.toggle(\.steps, step.id) })
                if isStopped { actions }
            }
            if expanded {
                let list = blocks(step.items)
                VStack(alignment: .leading, spacing: isOpenStep ? FeedMetrics.openGap : FeedMetrics.finishedGap) {
                    FeedBlocksView(blocks: list, gap: isOpenStep ? FeedMetrics.openGap : FeedMetrics.finishedGap,
                                   lazy: list.count > lazyAbove, expansion: expansion, host: host)
                    if !isOpenStep, let speed = step.line.speed { FeedStepFooter(text: speed) }
                }
                .padding(.leading, FeedMetrics.contentInset)
            }
        }
        .padding(.top, isOpenStep ? 8 : 0)
        .padding(.bottom, isOpenStep || expanded ? 10 : (isStopped ? 6 : 0))
    }
}

/// Opens a scheduled task for editing, where the window offers that.
struct OpenScheduledTaskKey: EnvironmentKey {
    static let defaultValue: (@MainActor (UUID) -> Void)? = nil
}

extension EnvironmentValues {
    var openScheduledTask: (@MainActor (UUID) -> Void)? {
        get { self[OpenScheduledTaskKey.self] }
        set { self[OpenScheduledTaskKey.self] = newValue }
    }
}

/// The model thinking now: its reasoning as it is written, read a few times
/// a second from the pass being written. The transcript does not observe the
/// text, so a long run does not redraw with every token.
struct FeedLiveThinking: View {
    let message: StoredMessage
    @State private var settled: String
    @State private var writing: String
    @State private var startedAt = Date.now
    @State private var finished: FeedThought?
    @State private var expanded = false
    @Environment(\.windowActivityVisible) private var windowActivityVisible
    @Environment(\.liveStreamActivity) private var stream

    init(message: StoredMessage) {
        self.message = message
        // The first picture already has the text. Read it in a tracking scope
        // of its own, so the transcript that builds this view does not start
        // to observe every token.
        let tail = withObservationTracking({
            MessageDisplaySnapshot.isReadable(message)
                ? ThoughtExcerpt.liveText(AssistantReasoningText.value(message.parsedThinking)) : ("", "")
        }, onChange: {})
        _settled = State(initialValue: tail.0)
        _writing = State(initialValue: tail.1)
    }

    var body: some View {
        Group {
            if let finished {
                // The pass went on to write or to call a tool: the thought
                // closes to its last phrases until the next row arrives.
                FeedThoughtBlock(thought: finished, expanded: expanded, toggle: { expanded.toggle() })
            } else {
                FeedThinkingBlock(settled: settled, writing: writing, startedAt: startedAt,
                                  expanded: expanded, toggle: { expanded.toggle() })
            }
        }
        .task(id: windowActivityVisible) {
            guard windowActivityVisible else { return }
            while !Task.isCancelled, finished == nil {
                read()
                try? await Task.sleep(for: .milliseconds(350))
            }
        }
    }

    private func read() {
        guard MessageDisplaySnapshot.isReadable(message) else { return }
        let parsed = message.parsedThinking
        // The thought ends when its closing mark is written, or when the
        // stream went on to write a tool call without one.
        if parsed.isThinkingFinished || FeedLiveThinkingPolicy.leftThought(stream?()) {
            var thought = PlanFeedBuilder.thought([message])
            if thought.passes.isEmpty, !(settled + writing).isEmpty { thought.passes = [settled + writing] }
            if thought.seconds == nil { thought.seconds = Date.now.timeIntervalSince(startedAt) }
            finished = thought
            return
        }
        // The pass owns the clock: a view made again when the chat is opened
        // again shows the time the thought has really taken.
        if let started = FeedLiveThinkingPolicy.startedAt(stream?()), abs(started.timeIntervalSince(startedAt)) >= 0.5 {
            startedAt = started
        }
        let tail = ThoughtExcerpt.liveText(AssistantReasoningText.value(parsed))
        if tail.settled != settled { settled = tail.settled }
        if tail.writing != writing { writing = tail.writing }
    }
}

// MARK: - The live stream

private struct LiveStreamActivityKey: EnvironmentKey {
    static let defaultValue: (@MainActor @Sendable () -> GenerationTokenProgress.Snapshot?)? = nil
}

extension EnvironmentValues {
    /// The pass being written, read a few times a second by the live blocks of
    /// the feed (never observed: the transcript does not redraw per token).
    var liveStreamActivity: (@MainActor @Sendable () -> GenerationTokenProgress.Snapshot?)? {
        get { self[LiveStreamActivityKey.self] }
        set { self[LiveStreamActivityKey.self] = newValue }
    }
}

enum FeedLiveThinkingPolicy {
    /// The stream is writing a tool call: the thought before it has ended.
    /// When the open thought began, from the pass that writes it; nil before its first token.
    static func startedAt(_ snapshot: GenerationTokenProgress.Snapshot?,
                          now: Date = .now, uptime: TimeInterval = ProcessInfo.processInfo.systemUptime) -> Date? {
        guard let started = snapshot?.reasoningStartedAt else { return nil }
        return now.addingTimeInterval(-max(0, uptime - started))
    }

    static func leftThought(_ snapshot: GenerationTokenProgress.Snapshot?) -> Bool {
        if case .tool = snapshot?.channel { return true }
        return false
    }
}

/// What the "Writing" row shows, read from the stream's snapshot.
struct FeedWritingCall: Equatable {
    /// "Blender · Execute Blender Code".
    let tool: String
    /// "203 lines · 6,412 tokens".
    let counter: String?
    /// The last lines written, at most four; empty for a call without a long text.
    let tail: [String]

    /// Nil unless a call that has no file preview of its own is being written.
    static func from(_ snapshot: GenerationTokenProgress.Snapshot?) -> FeedWritingCall? {
        guard let snapshot, case .tool = snapshot.channel, let tool = snapshot.writingToolName,
              snapshot.filePreview == nil, let call = snapshot.call else { return nil }
        return FeedWritingCall(tool: tool, counter: snapshot.writingCounter, tail: call.tail)
    }
}

/// The tool call being written, read a few times a second; nothing while none is.
struct FeedLiveCall: View {
    @Environment(\.liveStreamActivity) private var stream
    @Environment(\.windowActivityVisible) private var windowActivityVisible
    @State private var call: FeedWritingCall?

    /// The reply's first pass is on screen before its stream can be read (its
    /// message is made when the turn starts): reading starts when the stream comes.
    private struct Reading: Equatable {
        let visible: Bool
        let hasStream: Bool
    }

    var body: some View {
        Group {
            if let call { FeedWritingCallBlock(call: call) }
        }
        .task(id: Reading(visible: windowActivityVisible, hasStream: stream != nil)) {
            guard windowActivityVisible, let stream else { call = nil; return }
            while !Task.isCancelled {
                let next = FeedWritingCall.from(stream())
                if next != call { call = next }
                try? await Task.sleep(for: .milliseconds(350))
            }
        }
    }
}
