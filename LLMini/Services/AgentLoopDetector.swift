import Foundation
import MLXLMCommon

/// The loop detectors of the harness spec (section 5) and their ladder:
/// warn (L1) → intervene with a clean context (L2) → restore the last passing
/// build (L2+) → stop the run (L3).
///
/// Pure and deterministic: the run feeds it each call and each pass with their
/// fingerprints (`AgentStepFingerprint`, `AgentProjectStateHasher`) and carries
/// out what it decides. Replay tests exercise the same code.
/// Its state is part of the run's saved state, so it survives compaction and
/// Resume; nothing of it lives in the model's context.
///
/// A project change resets a repeat. A persistent error can warn while
/// edits make progress. Returning to an earlier project state can
/// escalate the warning because the edits are cycling.
struct AgentLoopDetector: Codable, Equatable, Sendable {
    enum Detector: String, Codable, Sendable, CaseIterable {
        /// The same call at the same project state.
        case d1 = "D1"
        /// The same error in consecutive builds or test runs despite edits.
        case d2 = "D2"
        /// The same answer at the same project state, or no tool call at all.
        case d3 = "D3"
        /// A repetition cut inside one generation.
        case d3s = "D3s"
        /// Ping-pong between two calls at unchanged states.
        case d4 = "D4"
        /// A loop that came back within a few steps after a clean context.
        case d5 = "D5"
        /// Run budgets: time, failed calls, GUI checks, passes on one plan item.
        case d6 = "D6"
    }

    enum Level: Int, Codable, Comparable, Sendable {
        case none = 0, warn, intervene, rollback, stop

        static func < (lhs: Self, rhs: Self) -> Bool { lhs.rawValue < rhs.rawValue }

        var label: String {
            switch self {
            case .none: "L0"
            case .warn: "L1"
            case .intervene: "L2"
            case .rollback: "L2+"
            case .stop: "L3"
            }
        }
    }

    /// One decision of the ladder.
    struct Event: Codable, Equatable, Sendable {
        var detector: Detector
        var level: Level
        /// How many times the repeat has been seen (the call's ordinal, the run's
        /// consecutive failing checks…).
        var count: Int
        /// The step (tool call) or pass this event is about.
        var step: Int
        /// The earlier step the repeat matches, when there is one.
        var earlierStep: Int?
        /// What repeats: an action key, an error item, a text key, a budget name.
        var signature: String
        /// A short, task-free description for the model and the log.
        var detail: String

        var tag: String { "\(detector.rawValue)/\(level.label)" }
    }

    /// A call about to run or just run, as the harness fingerprints it.
    struct Call: Sendable {
        var action: String
        var tool: String
        /// The result is a function of the call and the project's state alone
        /// (reads, searches, builds, tests, an edit at the same state), so a
        /// repeat at the same state can be answered without running it.
        var deterministic: Bool
        /// Launches or drives an app's window (GUI check).
        var gui: Bool
        /// The project state before the call; nil when the project is unknown.
        var stateBefore: String?
        /// Counted by D1 and D4. Not for screen actions (computer use) and plan
        /// updates: the project state cannot tell their repeats from progress.
        var counted: Bool = true
    }

    struct Check: Sendable {
        enum Kind: String, Codable, Sendable { case build, test }
        var kind: Kind
        var failed: Bool
        /// Error items (`AgentStepFingerprint.ErrorSignature.items`).
        var items: [String]
        /// A run of a subset (`--filter`): it neither proves an error fixed nor
        /// counts as another run with it.
        var filtered: Bool
    }

    struct Outcome: Sendable {
        var ok: Bool
        var stateAfter: String?
        var check: Check?
        /// The project's files changed (an edit, a write, a command that changed them).
        var changedProject: Bool
        /// The result's observation key. A command repeats only with the same
        /// output: polling, a retry after a timeout or a relaunch that shows
        /// something new is not a loop.
        var observation: String? = nil
    }

    // MARK: state

    private(set) var step = 0
    private(set) var pass = 0
    /// `action@state` → the steps it ran at; cleared at a clean context, when
    /// earlier results leave the model's view.
    private var actionSteps: [String: [Int]] = [:]
    private var actionOrder: [String] = []
    /// Project states seen, with the first step that left the project in each.
    private var stateFirstStep: [String: Int] = [:]
    private var stateOrder: [String] = []
    /// The last state, to tell a revisit (a return to an older state) from staying.
    private var lastState: String?
    /// Error item → its streak of consecutive counted check runs.
    private var errorStreaks: [String: ErrorStreak] = [:]
    /// Edits since the last counted run of each check kind.
    private var changesSinceCheck: [String: Int] = [:]
    /// The project went back to an earlier state while an error streak was open.
    private var circledAtStep: Int?
    private var recentTexts: [TextEntry] = []
    private var passesWithoutCalls = 0
    private var recentActions: [String] = []
    private(set) var failedCalls = 0
    private(set) var guiCalls = 0
    private var guiBudgetNoticeGiven = false
    /// The project state at the last GUI check, and whether the app was built again
    /// since (a passing build or test run after a change): see `earnsNewLooks`.
    private var stateAtLastGUICheck: String?
    private var rebuiltSinceLastLook = false
    /// The run has built or tested something: its app changes only by a new build.
    private var checksSeen = false
    /// D5's window (configuration `stepsAfterRebase`), kept from the last call.
    private var stepsAfterRebase = 10
    private var repetitionCuts = 0
    /// The project state at the start of the last pass: D3s counts cuts since progress.
    private var lastPassState: String?
    /// Advances with every call that is not a read: a command can change files the
    /// project state leaves out (logs, `.build`), so a read after it is a new read.
    private var readEpoch = 0
    /// Failing builds in a row, whatever their errors (tests are D2's: a run that
    /// finished failed its tests 14 times in a row).
    private var failingBuilds = 0
    /// Passes in a row that ended while the last full build or test run was failing.
    private(set) var failingPasses = 0
    /// D1 fired for a call of the current pass: that pass's repeat is already counted.
    private var repeatedCallThisPass = false
    private var startedAt: Date?
    private var lastRebasePass: Int?
    private var lastRebaseStep: Int?
    /// Signatures that reached L2 before the last clean context (spec D5).
    private var signaturesBeforeRebase: Set<String> = []
    /// The highest level each signature has reached.
    private var reached: [String: Level] = [:]
    private(set) var events: [Event] = []
    /// Passes left with the raised presence penalty (D3 at L2).
    private(set) var raisedPresencePasses = 0

    struct ErrorStreak: Codable, Equatable, Sendable {
        var kind: Check.Kind
        var count: Int
        var firstStep: Int
        var firstAt: Date
        var interventions: Int
        var countAtLastIntervention: Int
    }

    struct TextEntry: Codable, Equatable, Sendable {
        var key: String
        var pass: Int
        var count: Int
    }

    init(startedAt: Date? = nil) { self.startedAt = startedAt }

    // MARK: before a call

    /// What the harness does instead of running a call, if anything: a repeat
    /// answered from the earlier result (D1 at L1 for a deterministic call), a
    /// refused GUI check over budget, or the run's stop.
    enum Interception: Equatable, Sendable {
        case answerFromEarlier(Event)
        case refuse(Event)
        case stop(Event)
    }

    mutating func beforeCall(_ call: Call, now: Date, configuration: AgentHarnessConfiguration.Detectors) -> Interception? {
        if startedAt == nil { startedAt = now }
        if let stop = budgetStop(now: now, configuration: configuration, step: step + 1) { return .stop(stop) }
        if call.gui, guiCalls >= configuration.guiCheckBudget, !earnsNewLooks(call) {
            let event = Event(detector: .d6, level: .warn, count: guiCalls + 1, step: step + 1, earlierStep: nil,
                signature: "gui-budget",
                detail: "\(guiCalls) window checks of an app that has not changed (limit \(configuration.guiCheckBudget))")
            // One decision, however many calls it refuses.
            if !guiBudgetNoticeGiven { guiBudgetNoticeGiven = true; record(event, escalate: false) }
            return .refuse(event)
        }
        guard call.deterministic, call.counted, let state = call.stateBefore else { return nil }
        let key = Self.repeatKey(call, state: state, readEpoch: readEpoch)
        let earlier = actionSteps[key] ?? []
        guard let first = earlier.first, earlier.count + 1 == configuration.d1.warn else { return nil }
        repeatedCallThisPass = true
        let event = record(Event(detector: .d1, level: .warn, count: earlier.count + 1, step: step + 1, earlierStep: first,
            signature: key, detail: "identical to step \(first); the project has not changed since"))
        return .answerFromEarlier(event)
    }

    // MARK: after a call

    /// Counts the call (run or answered by the harness) and returns what it set off.
    mutating func afterCall(_ call: Call, outcome: Outcome, answeredByHarness: Bool = false, now: Date,
                            configuration: AgentHarnessConfiguration.Detectors) -> [Event] {
        if startedAt == nil { startedAt = now }
        stepsAfterRebase = configuration.stepsAfterRebase
        step += 1
        var fired: [Event] = []
        if call.gui, !answeredByHarness {
            if earnsNewLooks(call) {
                guiCalls = 0
                guiBudgetNoticeGiven = false
            }
            guiCalls += 1
            stateAtLastGUICheck = call.stateBefore
            rebuiltSinceLastLook = false
        }
        // A passing build or test run after a change of the project: the app the window
        // shows is a new one.
        if let check = outcome.check, !answeredByHarness {
            checksSeen = true
            if !check.failed, (changesSinceCheck[check.kind.rawValue] ?? 0) > 0 { rebuiltSinceLastLook = true }
        }
        // Failing builds and tests are D2's: a run that works through its errors fails
        // many of them (A1-4bit, which finished, had more than 25).
        if !outcome.ok, !answeredByHarness, outcome.check == nil { failedCalls += 1 }
        // A call that succeeded and changed the project is progress: the count starts again.
        if outcome.ok, outcome.changedProject, !answeredByHarness, failedCalls > 0 {
            failedCalls = 0
            reached["D6|failed-calls"] = nil
        }

        // D1: the same action at the same state (a read: with no command in between).
        if !call.deterministic { readEpoch += 1 }
        if call.counted, let state = call.stateBefore {
            let key = Self.repeatKey(call, state: state, readEpoch: readEpoch,
                                     observation: answeredByHarness ? nil : outcome.observation)
            var steps = actionSteps[key] ?? []
            steps.append(step)
            if actionSteps[key] == nil { actionOrder.append(key) }
            actionSteps[key] = steps
            trimActions(limit: max(1, configuration.historyLimit))
            let count = steps.count
            let level = ladder(count, warn: configuration.d1.warn, intervene: configuration.d1.intervene, stop: configuration.d1.stop)
            // The warning for a deterministic call was the interception itself.
            if level >= .warn { repeatedCallThisPass = true }
            if level > .warn || (level == .warn && !(call.deterministic && answeredByHarness)) {
                fired += [record(Event(detector: .d1, level: level, count: count, step: step, earlierStep: steps.first,
                    signature: key, detail: "identical to step \(steps.first ?? step); the project has not changed since"))]
            }
            // D4: ping-pong between two calls while the project stays as it was.
            recentActions.append(key)
            if recentActions.count > 16 { recentActions.removeFirst(recentActions.count - 16) }
            let alternation = Self.alternation(recentActions)
            let d4 = ladder(alternation, warn: configuration.d4.warn, intervene: configuration.d4.intervene, stop: configuration.d4.stop)
            if d4 > .none, d4 > (reached["D4|" + key] ?? .none) {
                reached["D4|" + key] = d4
                fired += [record(Event(detector: .d4, level: d4, count: alternation, step: step, earlierStep: nil,
                    signature: key, detail: "alternating between two calls for \(alternation) steps without changing the project"))]
            }
        }

        // Project states: a return to an older state while an error persists is circling.
        if let after = outcome.stateAfter {
            if after != lastState, stateFirstStep[after] != nil, outcome.changedProject, !errorStreaks.isEmpty {
                circledAtStep = step
                fired += evaluateErrorStreaks(now: now, configuration: configuration)
            }
            if stateFirstStep[after] == nil {
                stateFirstStep[after] = step
                stateOrder.append(after)
                if stateOrder.count > max(1, configuration.historyLimit) {
                    stateFirstStep.removeValue(forKey: stateOrder.removeFirst())
                }
            }
            lastState = after
        }
        if outcome.changedProject {
            for kind in Check.Kind.allCases { changesSinceCheck[kind.rawValue, default: 0] += 1 }
        }

        // D2: the same error despite edits; and builds that keep failing.
        if let check = outcome.check {
            countCheckRun(check, now: now)
            fired += evaluateErrorStreaks(now: now, configuration: configuration)
            // A passing partial build (--target, --product) proves only its part.
            if check.kind == .build, !(check.filtered && !check.failed) {
                failingBuilds = check.failed ? failingBuilds + 1 : 0
                if failingBuilds == 0 { reached["D2|failing-builds"] = nil }
                let ladder = configuration.failingBuilds
                let level = self.ladder(failingBuilds, warn: ladder.warn, intervene: ladder.intervene, stop: ladder.stop)
                if level > (reached["D2|failing-builds"] ?? .none), !fired.contains(where: { $0.detector == .d2 && $0.level >= level }) {
                    reached["D2|failing-builds"] = level
                    fired += [record(Event(detector: .d2, level: level, count: failingBuilds, step: step, earlierStep: nil,
                        signature: "failing-builds", detail: "\(failingBuilds) failing builds in a row"), escalate: false)]
                }
            }
        }

        // A test run that compiled (passing, or failing only in tests) ends a streak
        // of failing builds: the code builds.
        if let check = outcome.check, check.kind == .test, !check.items.contains(where: { $0.hasPrefix("error: ") }) {
            failingBuilds = 0
            reached["D2|failing-builds"] = nil
        }

        // D6: failed calls and time.
        if failedCalls >= configuration.failedCallBudget, (reached["D6|failed-calls"] ?? .none) < .stop {
            reached["D6|failed-calls"] = .stop
            fired += [record(Event(detector: .d6, level: .stop, count: failedCalls, step: step, earlierStep: nil,
                signature: "failed-calls",
                detail: "\(failedCalls) failed tool calls with no successful change of the project between them"), escalate: false)]
        }
        if let stop = budgetStop(now: now, configuration: configuration, step: step) { fired += [stop] }
        fired += afterRebaseCheck(fired)
        return fired
    }

    /// Counts one build or test run into the error streaks.
    private mutating func countCheckRun(_ check: Check, now: Date) {
        let kind = check.kind.rawValue
        let changed = (changesSinceCheck[kind] ?? 0) > 0
        if !check.failed {
            // A passing full run clears its kind; a passing filtered run proves only its subset.
            guard !check.filtered else { return }
            for (item, streak) in errorStreaks where streak.kind == check.kind { reached["D2|" + item] = nil }
            errorStreaks = errorStreaks.filter { $0.value.kind != check.kind }
            if errorStreaks.isEmpty { circledAtStep = nil }
            changesSinceCheck[kind] = 0
            return
        }
        // A filtered run neither counts nor clears: it ran a subset.
        guard !check.filtered else { return }
        let present = Set(check.items)
        for (item, streak) in errorStreaks where streak.kind == check.kind && !present.contains(item) {
            errorStreaks.removeValue(forKey: item)
            reached["D2|" + item] = nil
        }
        if errorStreaks.isEmpty { circledAtStep = nil }
        for item in check.items {
            var streak = errorStreaks[item] ?? ErrorStreak(kind: check.kind, count: 0, firstStep: step, firstAt: now,
                                                           interventions: 0, countAtLastIntervention: 0)
            // Another run with no change in between is the same run again (D1's business).
            if streak.count == 0 || changed { streak.count += 1 }
            errorStreaks[item] = streak
        }
        changesSinceCheck[kind] = 0
    }

    /// The ladder of the worst open error streak: warn at the third run with the
    /// same error; intervene once the project went in circles during the streak
    /// (or after many runs); restore the last passing build, then stop, if the
    /// error survives the intervention.
    private mutating func evaluateErrorStreaks(now: Date, configuration: AgentHarnessConfiguration.Detectors) -> [Event] {
        guard let (item, streak) = errorStreaks.max(by: { ($0.value.count, $1.key) < ($1.value.count, $0.key) }) else { return [] }
        let d2 = configuration.d2
        let circling = circledAtStep.map { $0 >= streak.firstStep } ?? false
        var level: Level = .none
        if streak.interventions == 0 {
            if streak.count >= d2.warn { level = .warn }
            if streak.count >= d2.warn && circling || streak.count >= d2.interveneWithoutCircling { level = .intervene }
        } else {
            let since = streak.count - streak.countAtLastIntervention
            if since >= d2.stopAfterIntervention { level = .stop }
            else if since >= d2.rollbackAfterIntervention { level = .rollback }
        }
        let signature = "D2|" + item
        guard level > (reached[signature] ?? .none) else { return [] }
        reached[signature] = level
        if level >= .intervene {
            var updated = streak
            if level == .intervene { updated.interventions += 1; updated.countAtLastIntervention = streak.count }
            errorStreaks[item] = updated
            circledAtStep = nil
        }
        return [record(Event(detector: .d2, level: level, count: streak.count, step: step, earlierStep: streak.firstStep,
            signature: item, detail: "the same error in \(streak.count) runs in a row despite edits: \(item)"), escalate: false)]
    }

    // MARK: after a pass

    /// The pass is over and its calls have run.
    mutating func afterPass(textKey: String, stateAtStart: String?, calls: Int, emptyReply: Bool = false,
                            interrupted: Bool = false, repetitionCut: Bool,
                            checksFailing: Bool = false,
                            now: Date, configuration: AgentHarnessConfiguration.Detectors) -> [Event] {
        if startedAt == nil { startedAt = now }
        stepsAfterRebase = configuration.stepsAfterRebase
        pass += 1
        if raisedPresencePasses > 0 { raisedPresencePasses -= 1 }
        var fired: [Event] = []
        // D3: the same answer at the same project state (unless its calls already
        // count as repeats: D1 then speaks for the pass).
        let key = textKey + "@" + (stateAtStart ?? "unknown")
        let window = configuration.d3.window
        let callsRepeated = repeatedCallThisPass
        repeatedCallThisPass = false
        if emptyReply || interrupted || stateAtStart == nil {
            // Repeated answers need a complete reply and a known project state.
        } else if callsRepeated, let index = recentTexts.lastIndex(where: { $0.key == key }) {
            recentTexts[index].pass = pass
        } else if let index = recentTexts.lastIndex(where: { $0.key == key }) {
            var entry = recentTexts.remove(at: index)
            entry.count += 1
            let earlier = entry.pass
            entry.pass = pass
            recentTexts.append(entry)
            let level = ladder(entry.count, warn: configuration.d3.warn, intervene: configuration.d3.intervene, stop: configuration.d3.stop)
            if level > .none {
                fired += [record(Event(detector: .d3, level: level, count: entry.count, step: pass, earlierStep: earlier,
                    signature: textKey, detail: "this answer repeats pass \(earlier)"))]
            }
        } else {
            recentTexts.append(TextEntry(key: key, pass: pass, count: 1))
        }
        if recentTexts.count > max(1, window) { recentTexts.removeFirst(recentTexts.count - max(1, window)) }
        // D3: completed passes that call no tool, including nudges.
        if !interrupted {
            passesWithoutCalls = calls == 0 ? passesWithoutCalls + 1 : 0
            let silent = ladder(passesWithoutCalls, warn: configuration.d3.passesWithoutCallsWarn,
                                intervene: configuration.d3.passesWithoutCallsIntervene, stop: configuration.d3.passesWithoutCallsStop)
            if silent > .none, passesWithoutCalls == threshold(for: silent, configuration.d3) {
                fired += [record(Event(detector: .d3, level: silent, count: passesWithoutCalls, step: pass, earlierStep: nil,
                    signature: Self.noToolCallSignature, detail: "\(passesWithoutCalls) passes in a row without a tool call"))]
            }
        }
        // D3s: a repetition the generation itself was cut for, counted since the
        // project last changed (the three-pass pause it replaces reset on progress).
        if let stateAtStart, let lastPassState, stateAtStart != lastPassState {
            repetitionCuts = 0
            reached["D3s|repetition-cut"] = nil
        }
        if stateAtStart != nil { lastPassState = stateAtStart }
        // Without a known state, a pass that called tools and was not cut is progress
        // enough (the three-pass pause it replaces reset on any progress).
        if stateAtStart == nil, calls > 0, !repetitionCut {
            repetitionCuts = 0
            reached["D3s|repetition-cut"] = nil
        }
        if repetitionCut {
            repetitionCuts += 1
            let level = ladder(repetitionCuts, warn: 1, intervene: configuration.d3.repetitionCutsIntervene,
                               stop: configuration.d3.repetitionCutsStop)
            if level > (reached["D3s|repetition-cut"] ?? .none) {
                fired += [record(Event(detector: .d3s, level: level, count: repetitionCuts, step: pass, earlierStep: nil,
                    signature: "repetition-cut", detail: "the generation repeated itself or ran past its limit and was cut (\(repetitionCuts) times)"))]
            }
        }
        // D6: the run keeps working while its last build or test run is red.
        if checksFailing {
            failingPasses += 1
            let steps = configuration.failingPasses
            let level = ladder(failingPasses, warn: steps.warn, intervene: steps.intervene, stop: steps.stop)
            if level > (reached["D6|failing-passes"] ?? .none) {
                reached["D6|failing-passes"] = level
                fired += [record(Event(detector: .d6, level: level, count: failingPasses, step: pass, earlierStep: nil,
                    signature: Self.failingPassesSignature,
                    detail: "\(failingPasses) passes in a row with a failing build or failing tests"), escalate: false)]
            }
        } else {
            failingPasses = 0
            reached["D6|failing-passes"] = nil
        }
        if let stop = budgetStop(now: now, configuration: configuration, step: step) { fired += [stop] }
        fired += afterRebaseCheck(fired)
        if fired.contains(where: { ($0.detector == .d3 || $0.detector == .d3s) && $0.level == .intervene }) {
            raisedPresencePasses = configuration.raisedPresencePasses
        }
        return fired
    }

    /// A compaction happened. The counts live outside the model's context and go
    /// on (spec 5: the detector state survives compaction), so a loop that comes
    /// back after a reset meets its next level; but a read after it is a new read,
    /// since the earlier result is out of view. Only a clean context the harness
    /// asked for arms D5, with the signatures that asked for it.
    mutating func noteRebase(requestedBy signatures: Set<String>? = nil) {
        if let signatures {
            signaturesBeforeRebase = signatures
            lastRebasePass = pass
            lastRebaseStep = step
        }
        readEpoch += 1
    }

    /// A new passing build after an edit can change what a window check
    /// observes. For projects without a build, any project change counts.
    /// Without known project state, window checks count for the entire run.
    private func earnsNewLooks(_ call: Call) -> Bool {
        if checksSeen { return rebuiltSinceLastLook }
        return call.stateBefore != nil && call.stateBefore != stateAtLastGUICheck
    }

    static let noToolCallSignature = "no-tool-call"
    static let failingPassesSignature = "failing-passes"
    static let runTimeSignature = "run-time"

    /// The pass after an intervention plans (spec 7.2): a fresh start.
    var lastEvent: Event? { events.last }

    /// The current counts, for the per-pass log.
    var counts: [String: Int] {
        var counts: [String: Int] = [:]
        counts["D1"] = actionSteps.values.map(\.count).max() ?? 0
        counts["D2"] = errorStreaks.values.map(\.count).max() ?? 0
        counts["D3"] = max(recentTexts.map(\.count).max() ?? 0, passesWithoutCalls)
        counts["D3s"] = repetitionCuts
        counts["D6.failed"] = failedCalls
        counts["D6.gui"] = guiCalls
        counts["builds.failing"] = failingBuilds
        counts["D6.failingPasses"] = failingPasses
        return counts
    }

    // MARK: helpers

    private func ladder(_ count: Int, warn: Int, intervene: Int, stop: Int) -> Level {
        if count >= stop { return .stop }
        if count >= intervene { return .intervene }
        if count >= warn { return .warn }
        return .none
    }

    private func threshold(for level: Level, _ d3: AgentHarnessConfiguration.Detectors.Answers) -> Int {
        switch level {
        case .warn: d3.passesWithoutCallsWarn
        case .intervene: d3.passesWithoutCallsIntervene
        default: d3.passesWithoutCallsStop
        }
    }

    private mutating func budgetStop(now: Date, configuration: AgentHarnessConfiguration.Detectors, step: Int) -> Event? {
        // No limit unless a configuration sets one (the bench does).
        guard configuration.runSeconds > 0, let startedAt, now.timeIntervalSince(startedAt) >= configuration.runSeconds,
              (reached["D6|time"] ?? .none) < .stop else { return nil }
        reached["D6|time"] = .stop
        let minutes = Int(configuration.runSeconds / 60)
        return record(Event(detector: .d6, level: .stop, count: Int(now.timeIntervalSince(startedAt) / 60), step: step,
            earlierStep: nil, signature: Self.runTimeSignature, detail: "the run reached its time limit of \(minutes) minutes"),
            escalate: false)
    }

    /// D5: a signature that needed an intervention fires again soon after the clean context.
    private mutating func afterRebaseCheck(_ fired: [Event]) -> [Event] {
        let window = max(1, stepsAfterRebase)
        guard let rebaseStep = lastRebaseStep, step - rebaseStep <= window || pass - (lastRebasePass ?? pass) <= window else { return [] }
        // D2 and the consecutive no-call counter already have a stop level after intervention.
        for event in fired where event.level >= .warn && event.detector != .d6 && event.detector != .d2
            && event.signature != Self.noToolCallSignature {
            let key = event.detector.rawValue + "|" + event.signature
            if signaturesBeforeRebase.contains(key) || signaturesBeforeRebase.contains("D2|" + event.signature) {
                lastRebaseStep = nil
                return [record(Event(detector: .d5, level: .stop, count: 1, step: event.step, earlierStep: nil,
                    signature: event.signature, detail: "the loop came back after the context was reset"), escalate: false)]
            }
        }
        return []
    }

    @discardableResult
    private mutating func record(_ event: Event, escalate: Bool = true) -> Event {
        if escalate { reached[event.detector.rawValue + "|" + event.signature] = max(reached[event.detector.rawValue + "|" + event.signature] ?? .none, event.level) }
        events.append(event)
        if events.count > 256 { events.removeFirst(events.count - 256) }
        return event
    }

    private mutating func trimActions(limit: Int) {
        while actionOrder.count > limit { actionSteps.removeValue(forKey: actionOrder.removeFirst()) }
    }

    /// What makes two calls the same repeat: the action and the project state, and
    /// for a read also no command since (spec 5.1 leaves logs and build output out
    /// of the state; a command may have changed them).
    static func repeatKey(_ call: Call, state: String, readEpoch: Int, observation: String? = nil) -> String {
        call.action + "@" + state + (call.deterministic ? "#\(readEpoch)" : observation.map { "=" + $0 } ?? "")
    }

    /// Length of the trailing A,B,A,B… alternation (A ≠ B).
    static func alternation(_ keys: [String]) -> Int {
        guard keys.count >= 2 else { return 0 }
        let a = keys[keys.count - 1], b = keys[keys.count - 2]
        guard a != b else { return 0 }
        var length = 0
        for (offset, key) in keys.reversed().enumerated() {
            guard key == (offset % 2 == 0 ? a : b) else { break }
            length += 1
        }
        return length >= 4 ? length : 0
    }
}

extension AgentLoopDetector.Check.Kind: CaseIterable {}

/// How the harness classifies a call. One definition for the run and the replay.
enum AgentCallClassification {
    /// Tools whose result depends only on their arguments and the project's files:
    /// a repeat at an unchanged state is answered from the earlier result. Builds,
    /// tests and other commands always run: their result can change without a
    /// change in the project's files (`.build`, a flaky test, a process still
    /// running), and they cost seconds next to a model pass.
    static let readingTools: Set<String> = ["read_file", "read_files", "search", "search_code", "list_files",
                                            "api_reference", "read_skill"]
    /// Commands that drive or inspect an app's window: GUI checks (spec D6, brief (h)).
    private static let guiCommand = try! NSRegularExpression(
        pattern: #"\bosascript\b|System Events|\bscreencapture\b|\bcliclick\b|AXUIElement"#)

    static func canonicalName(_ name: String) -> String {
        name.hasPrefix("functions.") ? String(name.dropFirst("functions.".count)) : name
    }

    static func command(_ arguments: [String: JSONValue]) -> String {
        arguments["command"]?.asString() ?? arguments["cmd"]?.asString() ?? ""
    }

    static func checkKind(name: String, arguments: [String: JSONValue]) -> AgentLoopDetector.Check.Kind? {
        let tool = canonicalName(name)
        guard tool == TerminalToolbox.toolName || tool == WorkspaceCommandToolbox.toolName else { return nil }
        switch TerminalVerificationClassifier.action(for: command(arguments)) {
        case "build": return .build
        case "test": return .test
        default: return nil
        }
    }

    static func isDeterministic(name: String, arguments: [String: JSONValue]) -> Bool {
        readingTools.contains(canonicalName(name))
    }

    static func isGUICheck(name: String, arguments: [String: JSONValue]) -> Bool {
        let tool = canonicalName(name)
        if tool == "launch_app" || tool == "verify_app" { return true }
        guard tool == TerminalToolbox.toolName else { return false }
        let text = command(arguments)
        return guiCommand.firstMatch(in: text, range: NSRange(text.startIndex..., in: text)) != nil
    }

    /// A run of part of the tests: it neither proves an error fixed nor repeats a full run.
    static func isFiltered(_ arguments: [String: JSONValue]) -> Bool {
        let text = command(arguments)
        // `--skip-build` runs every test; `--skip <pattern>` leaves some out.
        // `swift build --target X` or `--product X` builds a part of the package.
        return text.contains("--filter") || text.range(of: #"--skip(\s|=)"#, options: .regularExpression) != nil
            || text.range(of: #"--(target|product)(\s|=)"#, options: .regularExpression) != nil
            || text.contains("-only-testing") || text.contains("-skip-testing") || text.contains("::")
            || text.range(of: #"(^|\s)-k\s"#, options: .regularExpression) != nil
    }
}
