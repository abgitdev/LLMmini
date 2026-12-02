import Foundation

// MARK: - The plan over time

/// The plan of a run at one moment: every step and its state, and when this
/// version took effect. A run's journal is the list of these, oldest first.
struct PlanJournalEntry: Codable, Equatable, Sendable {
    enum Status: String, Codable, Sendable { case pending, running, done }

    struct Step: Codable, Equatable, Sendable {
        var title: String
        var status: Status
    }

    var at: Date
    var steps: [Step]

    /// The step the model is working on under this plan: the one it marked
    /// in progress, or, when it marked none, the first that is not done.
    /// Nil when every step is done.
    var current: PlanStepKey? {
        let keys = PlanStepKey.keys(for: steps.map(\.title))
        if let index = steps.firstIndex(where: { $0.status == .running }) { return keys[index] }
        if let index = steps.firstIndex(where: { $0.status != .done }) { return keys[index] }
        return nil
    }
}

/// A plan step's identity across plan updates: its title and, for a title the
/// plan holds more than once, which of them it is. The runtime keeps a row's
/// identity by its title in the same way.
struct PlanStepKey: Hashable, Sendable {
    let title: String
    let occurrence: Int

    static func normalized(_ title: String) -> String {
        title.split(whereSeparator: \.isWhitespace).joined(separator: " ").lowercased()
    }

    static func keys(for titles: [String]) -> [PlanStepKey] {
        var seen: [String: Int] = [:]
        return titles.map { title in
            let name = normalized(title)
            let occurrence = seen[name, default: 0]
            seen[name] = occurrence + 1
            return PlanStepKey(title: name, occurrence: occurrence)
        }
    }
}

/// Every plan a run had, in order. The app appends an entry each time the
/// run's saved plan changes (the model's `update_plan`, or a step the app
/// marked done from a build or test receipt), so the feed can tell later which
/// step each message belongs to. The run's saved tool history keeps only its
/// newest results and cannot answer that for a long run.
///
/// Its size is bounded twice: at most `maximumEntries` plans, and at most
/// `maximumBytes` saved. A run that rewrites its plan more often keeps the
/// newest plan in the last entry; one whose journal would be larger loses its
/// oldest entries, whose work then stands ahead of the steps without a header.
struct PlanJournal: Equatable, Sendable {
    static let maximumEntries = 256
    static let maximumBytes = 128 * 1_024

    var entries: [PlanJournalEntry] = []

    init(entries: [PlanJournalEntry] = []) { self.entries = entries }

    /// The saved form names each title once: a plan update is then a few
    /// numbers, and a run of twenty updates is a kilobyte or two.
    private struct Storage: Codable {
        struct Entry: Codable {
            var at: Double
            /// A title's index times four, plus 0 pending, 1 in progress, 2 done.
            var steps: [Int]
        }
        var version = 1
        var titles: [String] = []
        var entries: [Entry] = []
    }

    init(data: Data?) {
        guard let data, let storage = try? JSONDecoder().decode(Storage.self, from: data) else { return }
        entries = storage.entries.map { entry in
            PlanJournalEntry(at: Date(timeIntervalSinceReferenceDate: entry.at), steps: entry.steps.compactMap { code in
                guard code >= 0, storage.titles.indices.contains(code / 4) else { return nil }
                return .init(title: storage.titles[code / 4], status: code % 4 == 2 ? .done : code % 4 == 1 ? .running : .pending)
            })
        }
    }

    var encoded: Data? {
        guard !entries.isEmpty else { return nil }
        var storage = Storage()
        var index: [String: Int] = [:]
        storage.entries = entries.map { entry in
            Storage.Entry(at: entry.at.timeIntervalSinceReferenceDate, steps: entry.steps.map { step in
                let title: Int
                if let known = index[step.title] { title = known } else {
                    title = storage.titles.count; index[step.title] = title; storage.titles.append(step.title)
                }
                return title * 4 + (step.status == .done ? 2 : step.status == .running ? 1 : 0)
            })
        }
        return try? JSONEncoder().encode(storage)
    }

    /// Drops the oldest plans until the saved form fits; the newest stays.
    private mutating func fitBytes() {
        while entries.count > 1, (encoded?.count ?? 0) > Self.maximumBytes {
            entries.removeFirst(max(1, entries.count / 8))
        }
    }

    /// The plan a saved run holds. A run without planning keeps a board of
    /// its tool calls ("Run open url", "Inspect project") for the runtime's
    /// own use; those rows are not steps anyone planned, and a Computer run
    /// drawn from them read "Plan · 0 of 5 done" over five tool calls.
    static func steps(ofSaved state: AgentRuntime.AgentState) -> [PlanJournalEntry.Step] {
        state.planningEnabledStorage == true ? steps(of: state.tasks) : []
    }

    static func steps(of tasks: [AgentRuntime.TaskItem]) -> [PlanJournalEntry.Step] {
        tasks.map { task in
            .init(title: task.title, status: task.status == .done ? .done : task.status == .running ? .running : .pending)
        }
    }

    /// The plan an `update_plan` result carries. A saved result starts with
    /// the runtime's receipt line; the plan is its first JSON line.
    static func steps(inPlanResult content: String) -> [PlanJournalEntry.Step]? {
        for line in content.split(separator: "\n") where line.hasPrefix("[{") {
            guard let items = try? JSONDecoder().decode([AgentPlanning.Item].self, from: Data(line.utf8)) else { continue }
            return AgentPlanning.keepingOneInProgress(items).items.map { item in
                let status = AgentPlanning.canonicalStatus(item.status)
                return .init(title: item.step, status: status == "done" ? .done : status == "in_progress" ? .running : .pending)
            }
        }
        return nil
    }

    /// Records the plan of a saved state when it differs from the last one
    /// recorded. The entry takes the time of the `update_plan` call that made
    /// this plan when the state still holds that call, so a command the same
    /// pass ran after it falls into the new step. Returns whether it changed.
    @discardableResult
    mutating func record(tasks: [AgentRuntime.TaskItem], toolHistory: [AgentRuntime.ToolResult], at now: Date) -> Bool {
        let steps = Self.steps(of: tasks)
        guard !steps.isEmpty, entries.last?.steps != steps else { return false }
        var at = now
        if let call = toolHistory.last(where: { $0.toolName == AgentPlanning.toolName && $0.succeeded && $0.providerWasInvoked }),
           Self.steps(inPlanResult: call.content) == steps {
            at = call.startedAt
        }
        // Entries stay in time order whatever the clock did.
        if let last = entries.last, at < last.at { at = last.at }
        let entry = PlanJournalEntry(at: at, steps: steps)
        if entries.count >= Self.maximumEntries { entries[entries.count - 1] = entry }
        else { entries.append(entry) }
        fitBytes()
        return true
    }

    /// The journal of a run saved before the app kept one: the `update_plan`
    /// results its state still holds, then its final plan. It starts at the
    /// oldest result the state kept, which for a long run is not the first.
    static func reconstructed(tasks: [AgentRuntime.TaskItem], toolHistory: [AgentRuntime.ToolResult], updatedAt: Date) -> PlanJournal {
        var journal = PlanJournal()
        for result in toolHistory where result.toolName == AgentPlanning.toolName && result.succeeded && result.providerWasInvoked {
            guard let steps = steps(inPlanResult: result.content), !steps.isEmpty,
                  journal.entries.last?.steps != steps else { continue }
            journal.entries.append(.init(at: max(result.startedAt, journal.entries.last?.at ?? .distantPast), steps: steps))
        }
        let final = steps(of: tasks)
        if !journal.entries.isEmpty, !final.isEmpty, journal.entries.last?.steps != final {
            journal.entries.append(.init(at: max(updatedAt, journal.entries.last?.at ?? .distantPast), steps: final))
        }
        journal.fitBytes()
        return journal
    }
}

// MARK: - Which step a message belongs to

/// The rule that turns a run's messages into the plan the feed shows.
///
/// A message belongs to the step that was in progress when it took effect.
/// A tool result, a notice and a note from the user take effect at their own
/// time. A pass of the model takes effect when its calls ran, which is the
/// time of the message after it: a pass that opens a step with `update_plan`
/// and then works belongs to the step it opened, and a pass that works first
/// and updates the plan last stays in the step it worked on. The newest pass
/// belongs to the newest plan.
///
/// "In progress" is the step the plan marks so, or the first step that is not
/// done when the plan marks none. Messages before the first plan known to the
/// app are `before`; messages after the last step was done are `after`. Both
/// are drawn as the same blocks without a step header. A stretch with every
/// step done that is followed by more step work belongs to the step worked on
/// before it.
///
/// The steps are the newest plan's, in its order. A step that got work under
/// an earlier plan and is gone from the newest one keeps its work: it stands,
/// without a number, before the first step whose work began later. A step
/// reopened later is one step that holds both stretches of its work.
enum PlanFeedGrouping {
    enum Role: Equatable, Sendable { case user, assistant, tool }

    struct Message<ID: Hashable> {
        let id: ID
        let role: Role
        let timestamp: Date
    }

    struct Step<ID: Hashable> {
        let key: PlanStepKey
        /// The step's place in the newest plan, from 1; nil for a step that
        /// plan no longer has.
        let number: Int?
        let title: String
        let status: PlanJournalEntry.Status
        /// The step the newest plan is working on.
        let isCurrent: Bool
        let messages: [ID]
    }

    /// Where a message stands before the steps are put in order.
    private enum Place: Equatable { case before, step(PlanStepKey), idle }

    struct Result<ID: Hashable> {
        var before: [ID] = []
        var steps: [Step<ID>] = []
        var after: [ID] = []
        var hasPlan: Bool { !steps.isEmpty }
    }

    /// - Parameters:
    ///   - messages: the run's messages in transcript order.
    ///   - journal: the run's plans, oldest first.
    ///   - plan: the run's newest plan; the journal's last entry when nil.
    static func group<ID: Hashable>(
        messages: [Message<ID>], journal: [PlanJournalEntry], plan: [PlanJournalEntry.Step]? = nil
    ) -> Result<ID> {
        let newest = plan ?? journal.last?.steps ?? []
        guard !newest.isEmpty else { return Result(before: messages.map(\.id)) }
        let entries = journal.sorted { $0.at < $1.at }
        let currents = entries.map(\.current)

        func place(at time: Date) -> Place {
            // The last entry that had taken effect by `time`.
            var low = 0, high = entries.count
            while low < high {
                let middle = (low + high) / 2
                if entries[middle].at <= time { low = middle + 1 } else { high = middle }
            }
            guard low > 0 else { return .before }
            return currents[low - 1].map(Place.step) ?? .idle
        }

        // A step the model renamed is the same step: its work under the old
        // title stays with it, under its number, not in a row of its own.
        let renames = renames(in: entries)
        func renamed(_ key: PlanStepKey) -> PlanStepKey {
            var key = key, hops = 0
            while let next = renames[key], hops < entries.count { key = next; hops += 1 }
            return key
        }
        var places: [Place] = messages.indices.map { index in
            let message = messages[index]
            let place = message.role == .assistant
                ? place(at: index + 1 < messages.count ? messages[index + 1].timestamp : .distantFuture)
                : place(at: message.timestamp)
            if case .step(let key) = place { return .step(renamed(key)) }
            return place
        }
        // Work between two stretches of step work stays with the earlier step.
        var previous: PlanStepKey?
        let lastStepIndex = places.lastIndex { if case .step = $0 { return true } else { return false } }
        for index in places.indices {
            switch places[index] {
            case .step(let key): previous = key
            case .idle:
                if let lastStepIndex, index < lastStepIndex, let previous { places[index] = .step(previous) }
            case .before: break
            }
        }

        var result = Result<ID>()
        var work: [PlanStepKey: [ID]] = [:]
        var firstWork: [PlanStepKey: Int] = [:]
        for (index, message) in messages.enumerated() {
            switch places[index] {
            case .before: result.before.append(message.id)
            case .idle: result.after.append(message.id)
            case .step(let key):
                work[key, default: []].append(message.id)
                if firstWork[key] == nil { firstWork[key] = index }
            }
        }

        let newestKeys = PlanStepKey.keys(for: newest.map(\.title))
        let current = PlanJournalEntry(at: .distantPast, steps: newest).current
        var steps: [Step<ID>] = newestKeys.enumerated().map { index, key in
            Step(key: key, number: index + 1, title: newest[index].title, status: newest[index].status,
                 isCurrent: key == current, messages: work[key] ?? [])
        }
        // Steps an earlier plan had, with work, that the newest plan dropped.
        let known = Set(newestKeys)
        var titles: [PlanStepKey: String] = [:]
        for entry in entries {
            for (key, step) in zip(PlanStepKey.keys(for: entry.steps.map(\.title)), entry.steps) where titles[key] == nil {
                titles[key] = step.title
            }
        }
        let retired = work.keys.filter { !known.contains($0) }.sorted { (firstWork[$0] ?? 0) < (firstWork[$1] ?? 0) }
        for key in retired {
            let began = firstWork[key] ?? 0
            let step = Step<ID>(key: key, number: nil, title: titles[key] ?? key.title, status: .done,
                                isCurrent: false, messages: work[key] ?? [])
            let index = steps.firstIndex { other in
                if let otherBegan = firstWork[other.key] { return otherBegan > began }
                return other.number != nil && other.status != .done
            } ?? steps.count
            steps.insert(step, at: index)
        }
        result.steps = steps
        return result
    }

    /// Steps renamed from one plan to the next: the plan keeps its length and
    /// at the same place has a title that neither plan has anywhere else
    /// (`update_plan` with "Build the app" → "Build the app (window verified)").
    /// A plan that changes its length or moves a title is rewritten, not
    /// renamed; its dropped steps keep rows of their own.
    static func renames(in entries: [PlanJournalEntry]) -> [PlanStepKey: PlanStepKey] {
        var renames: [PlanStepKey: PlanStepKey] = [:]
        for (earlier, later) in zip(entries, entries.dropFirst()) where earlier.steps.count == later.steps.count {
            let old = PlanStepKey.keys(for: earlier.steps.map(\.title))
            let new = PlanStepKey.keys(for: later.steps.map(\.title))
            let oldSet = Set(old), newSet = Set(new)
            for (from, to) in zip(old, new) where from != to && !newSet.contains(from) && !oldSet.contains(to) {
                // A step renamed back to an earlier title ends there: the chain never loops.
                var end = to, hops = 0
                while let next = renames[end], hops < renames.count { end = next; hops += 1 }
                if end == from { renames[to] = nil }
                renames[from] = to
            }
        }
        return renames
    }
}

// MARK: - How long a step took

/// The time a step was worked on, from its own messages. A pass counts from
/// its start to the next message (the model's generation and its first tool);
/// a tool result counts up to the next tool result of the same pass. The gap
/// between a pass's last result and the next pass is not work: that is where
/// a paused, stopped or resumed run waited.
enum PlanFeedTiming {
    struct Sample: Equatable, Sendable {
        let role: PlanFeedGrouping.Role
        let timestamp: Date
        /// The pass's own saved duration, for a pass no tool followed.
        var generationSeconds: Double? = nil
    }

    /// Seconds of work of each message of a run, in transcript order.
    static func spans(_ samples: [Sample]) -> [TimeInterval] {
        samples.indices.map { index in
            let sample = samples[index]
            let next = index + 1 < samples.count ? samples[index + 1] : nil
            let gap = next.map { max(0, $0.timestamp.timeIntervalSince(sample.timestamp)) }
            switch sample.role {
            case .user: return 0
            case .tool: return next?.role == .tool ? (gap ?? 0) : 0
            case .assistant:
                let own = sample.generationSeconds.flatMap { $0.isFinite && $0 > 0 ? $0 : nil }
                if next?.role == .tool { return gap ?? 0 }
                if let own, let gap { return min(own, gap) }
                return own ?? 0
            }
        }
    }

    /// "0:38", "6:05", "1:02:07".
    static func clock(_ seconds: TimeInterval) -> String {
        let total = Int(max(0, min(seconds.isFinite ? seconds : 0, 31_536_000)).rounded())
        let hours = total / 3_600, minutes = (total % 3_600) / 60, rest = total % 60
        return hours > 0 ? String(format: "%d:%02d:%02d", hours, minutes, rest) : String(format: "%d:%02d", minutes, rest)
    }
}

// MARK: - A pass that did not end by itself

/// A pass the app cut (it reached the output limit, or it began to repeat
/// itself) or the user stopped. The saved text ends with a marker, and a pass
/// cut at the limit also carries a bracketed note the app wrote for the model.
/// The feed shows neither: one quiet line says what happened, and what the
/// pass kept opens on click.
enum FeedCutPass {
    /// How the note for the model begins, whatever its token limit.
    static let cutLead = "[… cut: one response holds at most about "

    /// The inside of a trailing `_(…)_` marker.
    static func endMarker(_ text: String) -> String? {
        // The marker is the end of the text: a long answer is not copied to find it.
        let trimmed = String(text.suffix(200)).trimmingCharacters(in: .whitespacesAndNewlines)
        guard trimmed.hasSuffix(")_"), let open = trimmed.range(of: "_(", options: .backwards) else { return nil }
        let inner = trimmed[open.upperBound...].dropLast(2)
        guard !inner.isEmpty, inner.count <= 80, !inner.contains(where: \.isNewline) else { return nil }
        return String(inner)
    }

    /// The note stands at the end of what the pass kept, before its marker.
    static func hasCutMark(_ text: String) -> Bool { text.suffix(900).contains(cutLead) }

    /// The pass as the feed shows it: without its end marker and without the
    /// note for the model. The saved message is not changed.
    static func kept(_ text: String, stripsMarker: Bool = true) -> String {
        var value = text.trimmingCharacters(in: .whitespacesAndNewlines)
        if stripsMarker, endMarker(value) != nil, let open = value.range(of: "_(", options: .backwards) {
            value = String(value[..<open.lowerBound])
        }
        while let lead = value.range(of: cutLead, options: .backwards) {
            let close = value.range(of: "]", range: lead.upperBound..<value.endIndex)?.upperBound ?? value.endIndex
            value.removeSubrange(lead.lowerBound..<close)
        }
        return value.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    enum Cause: Equatable { case limit, interrupted, stopped, paused }

    /// Why the pass ended, from what its saved text says. The user's Stop and
    /// Pause write their own markers. The app's interruption writes the word
    /// "Interrupted", in the language of the day, only into the text it keeps
    /// for display: `isDisplayText` says the text is that one. An answer that
    /// merely ends in `_(…)_` of its own is not a cut pass.
    static func cause(of text: String, isDisplayText: Bool) -> Cause? {
        let marker = endMarker(text)?.lowercased()
        if marker == "stopped" { return .stopped }
        if marker == "paused" || marker == "incomplete — task paused" { return .paused }
        if hasCutMark(text) { return .limit }
        return isDisplayText && marker != nil ? .interrupted : nil
    }
}

// MARK: - The last phrases of a thought

/// A sentence the app wrote into a thought when it closed it
/// (`ReasoningBudgetPolicy`): the model did not think it, so the feed does
/// not show it as the model's conclusion.
enum ThoughtAppNote: CaseIterable, Equatable, Sendable {
    /// The thought began to draft code: the app closed the fence, then the thought.
    case codeDraft
    /// The thought reached the reasoning limit.
    case reasoningLimit

    static let codeDraftSentence = ReasoningBudgetPolicy.codeDraftClosingNote
        .replacingOccurrences(of: "```", with: "").trimmingCharacters(in: .whitespacesAndNewlines)
    static let reasoningLimitSentence = ReasoningBudgetPolicy.closingNote.trimmingCharacters(in: .whitespacesAndNewlines)

    var sentence: String { self == .codeDraft ? Self.codeDraftSentence : Self.reasoningLimitSentence }

    /// The quiet line that stands for the sentence in an opened thought.
    var label: String {
        switch self {
        case .codeDraft: String(localized: "Closed by LLMmini: code goes in the tool call")
        case .reasoningLimit: String(localized: "Closed by LLMmini at the reasoning limit")
        }
    }
}

/// What a collapsed thought shows: the end of the reasoning, which is what
/// the model decided. Whole sentences, newest last, within a small budget.
/// The sentences the app wrote when it closed a thought, and the code fence
/// it closed before one, are not the model's: they are never chosen.
enum ThoughtExcerpt {
    static let maximumCharacters = 220

    enum Segment: Equatable { case model(String), app(ThoughtAppNote) }

    /// The reasoning split into the model's own text and the app's closing
    /// sentences, in order. A sentence the app is writing now, at the end of
    /// a live thought, is the app's from its first words.
    static func segments(_ text: String) -> [Segment] {
        var result: [Segment] = []
        var rest = Substring(text)
        func model(_ value: String, before note: ThoughtAppNote?) {
            var value = value
            if note == .codeDraft { value = droppingClosingFence(value) }
            if !value.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty { result.append(.model(value)) }
        }
        while true {
            let hits = ThoughtAppNote.allCases.compactMap { note in rest.range(of: note.sentence).map { (note, $0) } }
            guard let hit = hits.min(by: { $0.1.lowerBound < $1.1.lowerBound }) else { break }
            let (note, range) = hit
            model(String(rest[..<range.lowerBound]), before: note)
            result.append(.app(note))
            rest = rest[range.upperBound...]
        }
        let tail = String(rest)
        let trimmed = tail.trimmingCharacters(in: .whitespacesAndNewlines)
        let start = tail.range(of: "\n\n", options: .backwards)?.upperBound ?? tail.startIndex
        let last = tail[start...].trimmingCharacters(in: .whitespacesAndNewlines)
        // The app's sentence always stands as a paragraph of its own.
        if last.count >= 6, start != tail.startIndex || trimmed.isEmpty,
           let note = ThoughtAppNote.allCases.first(where: { $0.sentence.hasPrefix(last) && $0.sentence != last }) {
            model(String(tail[..<start]), before: note)
            result.append(.app(note))
        } else {
            model(tail, before: nil)
        }
        return result
    }

    /// The model's own reasoning: the app's sentences left out.
    static func modelText(_ text: String) -> String {
        segments(text).compactMap { if case .model(let value) = $0 { value } else { nil } }.joined(separator: "\n\n")
    }

    /// The text before the app's sentence without the fence the app closed.
    private static func droppingClosingFence(_ text: String) -> String {
        var value = text
        while let last = value.last, last.isWhitespace { value.removeLast() }
        guard value.hasSuffix("```") else { return value }
        let lineStart = value.range(of: "\n", options: .backwards)?.upperBound ?? value.startIndex
        guard value[lineStart...].trimmingCharacters(in: .whitespaces) == "```" else { return value }
        return String(value[..<lineStart])
    }

    /// The reasoning as blocks: paragraphs of prose, and fenced code as a
    /// block of its own lines, fences left out. A fence that opens at the end
    /// of a sentence ends that paragraph.
    static func blocks(_ text: String) -> [(text: String, isCode: Bool)] {
        var result: [(text: String, isCode: Bool)] = []
        var prose: [String] = []
        var code: [String] = []
        var inFence = false
        func flushProse() {
            if !prose.isEmpty { result.append((prose.joined(separator: " "), false)) }
            prose.removeAll()
        }
        func flushCode() {
            while code.last?.trimmingCharacters(in: .whitespaces).isEmpty == true { code.removeLast() }
            while code.first?.trimmingCharacters(in: .whitespaces).isEmpty == true { code.removeFirst() }
            if !code.isEmpty { result.append((code.joined(separator: "\n"), true)) }
            code.removeAll()
        }
        for line in text.components(separatedBy: "\n") {
            let parts = line.components(separatedBy: "```")
            for (index, part) in parts.enumerated() {
                if index > 0 {
                    if inFence { flushCode() } else { flushProse() }
                    inFence.toggle()
                    // The language after an opening fence is not code.
                    if inFence, !part.contains(" "), index == parts.count - 1 { continue }
                }
                if inFence {
                    if parts.count == 1 || !part.trimmingCharacters(in: .whitespaces).isEmpty { code.append(part) }
                } else {
                    let trimmed = part.trimmingCharacters(in: .whitespaces)
                    if trimmed.isEmpty { if parts.count == 1 { flushProse() } } else { prose.append(trimmed) }
                }
            }
        }
        flushProse(); flushCode()
        return result
    }

    /// The reasoning as paragraphs, without blank lines.
    static func paragraphs(_ text: String) -> [String] {
        text.components(separatedBy: "\n")
            .reduce(into: [[String]]()) { groups, line in
                let trimmed = line.trimmingCharacters(in: .whitespaces)
                if trimmed.isEmpty { groups.append([]) }
                else if groups.isEmpty { groups.append([trimmed]) }
                else { groups[groups.count - 1].append(trimmed) }
            }
            .filter { !$0.isEmpty }
            .map { $0.joined(separator: " ") }
    }

    /// The sentences of one paragraph. A period inside a number, a file name
    /// or an identifier does not end a sentence.
    static func sentences(_ paragraph: String) -> [String] {
        var result: [String] = []
        var current = ""
        let characters = Array(paragraph)
        for (index, character) in characters.enumerated() {
            current.append(character)
            guard ".!?…。！？".contains(character) else { continue }
            let next = index + 1 < characters.count ? characters[index + 1] : nil
            if next == nil || next!.isWhitespace {
                let sentence = current.trimmingCharacters(in: .whitespaces)
                if !sentence.isEmpty { result.append(sentence) }
                current = ""
            }
        }
        let rest = current.trimmingCharacters(in: .whitespaces)
        if !rest.isEmpty { result.append(rest) }
        return result
    }

    /// The last phrases of the reasoning: its last paragraph of the model's
    /// own prose, cut from the front to whole sentences when it is long.
    static func lastPhrases(_ text: String, maximumCharacters: Int = maximumCharacters) -> String {
        let all = blocks(modelText(text))
        guard let chosen = all.last(where: { !$0.isCode }) ?? all.last else { return "" }
        let last = chosen.isCode
            ? chosen.text.split(whereSeparator: \.isNewline).map { $0.trimmingCharacters(in: .whitespaces) }.joined(separator: " ")
            : chosen.text
        guard last.count > maximumCharacters else { return last }
        var kept: [String] = []
        var count = 0
        for sentence in sentences(last).reversed() {
            if !kept.isEmpty, count + sentence.count + 1 > maximumCharacters { break }
            kept.insert(sentence, at: 0)
            count += sentence.count + 1
        }
        let joined = kept.joined(separator: " ")
        return joined.count > maximumCharacters * 2 ? "…" + String(joined.suffix(maximumCharacters * 2)) : joined
    }

    struct ChainParagraph: Equatable {
        let text: String
        /// The part the collapsed thought shows: the model's last prose.
        var isConclusion = false
        var isCode = false
        /// A sentence the app wrote when it closed the thought.
        var appNote: ThoughtAppNote? = nil
    }

    /// The whole chain for the expanded thought: every paragraph and code
    /// block of the model, the part the collapsed thought shows marked, and
    /// in place of each sentence the app wrote, that note as the app's.
    static func chain(_ text: String) -> [ChainParagraph] {
        var result: [ChainParagraph] = []
        for segment in segments(text) {
            switch segment {
            case .model(let value):
                result += blocks(value).map { ChainParagraph(text: $0.text, isCode: $0.isCode) }
            case .app(let note):
                result.append(ChainParagraph(text: note.label, appNote: note))
            }
        }
        let modelIndices = result.indices.filter { result[$0].appNote == nil }
        if let conclusion = modelIndices.last(where: { !result[$0].isCode }) ?? modelIndices.last {
            result[conclusion].isConclusion = true
        }
        return result
    }

    /// Reasoning that is still being written, for the live block: whole
    /// paragraphs, one to a line, newest last, with the sentence being written
    /// kept apart. `settled` ends with whatever separates it from `writing`.
    ///
    /// The text always starts at a paragraph, or, inside one very long
    /// paragraph, at a sentence whose place holds for `step` more characters.
    /// A start that slid with every word made each line on screen break anew
    /// several times a second; with a start that holds, the lines already
    /// written keep their breaks and new words only extend the last one.
    static func liveText(_ text: String, budget: Int = 4_000, step: Int = 1_000) -> (settled: String, writing: String) {
        // The app's closing sentence is not the model's thinking, even while it is written.
        let all = paragraphs(modelText(text))
        guard var last = all.last else { return ("", "") }
        var earlier: [String] = []
        var count = last.count
        for paragraph in all.dropLast().reversed() {
            guard count + paragraph.count + 1 <= budget else { break }
            earlier.insert(paragraph, at: 0)
            count += paragraph.count + 1
        }
        if last.count > budget {
            let characters = Array(last)
            let floor = ((characters.count - budget) / max(step, 1)) * max(step, 1)
            if floor > 0 {
                var start = floor
                let limit = min(characters.count - 1, floor + 400)
                if let end = (floor..<limit).first(where: {
                    ".!?…。！？".contains(characters[$0]) && characters[$0 + 1].isWhitespace
                }) {
                    start = end + 2
                } else if let space = (floor..<limit).first(where: { characters[$0].isWhitespace }) {
                    start = space + 1
                }
                last = String(characters[min(start, characters.count)...])
            }
        }
        let parts = sentences(last)
        guard let writing = parts.last else { return (earlier.joined(separator: "\n"), "") }
        let before = parts.dropLast().joined(separator: " ")
        let lines = earlier + (before.isEmpty ? [] : [before])
        guard !lines.isEmpty else { return ("", writing) }
        return (lines.joined(separator: "\n") + (before.isEmpty ? "\n" : " "), writing)
    }
}
