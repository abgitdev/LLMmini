import Foundation
import XCTest
@testable import LLMini

/// The rule that makes the feed a plan: which step each message of a run
/// belongs to. The sequences follow real runs (a pass of the model is saved
/// at its start; `update_plan` leaves no row and is known by its time).
final class PlanFeedGroupingTests: XCTestCase {
    private typealias Message = PlanFeedGrouping.Message<String>
    private typealias Step = PlanJournalEntry.Step

    private let start = Date(timeIntervalSinceReferenceDate: 816_988_425)
    private func at(_ seconds: TimeInterval) -> Date { start.addingTimeInterval(seconds) }
    private func pass(_ id: String, _ seconds: TimeInterval) -> Message { .init(id: id, role: .assistant, timestamp: at(seconds)) }
    private func tool(_ id: String, _ seconds: TimeInterval) -> Message { .init(id: id, role: .tool, timestamp: at(seconds)) }
    private func note(_ id: String, _ seconds: TimeInterval) -> Message { .init(id: id, role: .user, timestamp: at(seconds)) }

    /// "A>B C" is three steps: A in progress, B and C pending; "A+" is done.
    private func plan(_ text: String) -> [Step] {
        text.split(separator: " ").map { word in
            var title = String(word), status = PlanJournalEntry.Status.pending
            if title.hasSuffix("+") { title.removeLast(); status = .done }
            if title.hasSuffix(">") { title.removeLast(); status = .running }
            return Step(title: title, status: status)
        }
    }
    private func entry(_ seconds: TimeInterval, _ text: String) -> PlanJournalEntry { .init(at: at(seconds), steps: plan(text)) }
    private func step(_ result: PlanFeedGrouping.Result<String>, _ title: String) -> PlanFeedGrouping.Step<String>? {
        result.steps.first { $0.title == title }
    }

    // MARK: Grouping work by plan step

    /// The first pass creates the plan and runs a command. Later passes mark
    /// steps done, start new work, and write files before updating the plan.
    func testAPassBelongsToTheStepThatWasInProgressWhenItsCallsRan() {
        let messages = [
            pass("p1", 0), tool("pwd", 113.3),
            pass("p2", 113.4), tool("read-agents", 155.6), tool("read-skill", 155.7),
            pass("p3", 155.8), tool("git-init", 681.2), tool("api", 682.3),
            pass("p4", 682.4), tool("package", 1085.3), tool("engine", 1085.4),
            pass("p5", 1591.5), tool("placeholder", 1920.8),
            pass("p6", 1921.05), tool("rm", 2344.6), tool("tests", 2344.7),
            pass("p7", 6103.2),
            pass("final", 6187.1), tool("completed", 6432.7),
        ]
        let journal = [
            entry(112.9, "Inspect> Skill Git Logic Report"),
            entry(681.0, "Inspect+ Skill+ Git> Logic Report"),
            entry(1921.0, "Inspect+ Skill+ Git+ Logic> Report"),
            entry(6187.0, "Inspect+ Skill+ Git+ Logic+ Report+"),
        ]
        let result = PlanFeedGrouping.group(messages: messages, journal: journal)

        // The pass that created the plan belongs to the step it opened.
        XCTAssertEqual(result.before, [])
        XCTAssertEqual(step(result, "Inspect")?.messages, ["p1", "pwd", "p2", "read-agents", "read-skill"])
        // A step the model marked done without ever working on it has no work.
        XCTAssertEqual(step(result, "Skill")?.messages, [])
        // p3 opened "Git" with update_plan and then ran its commands.
        XCTAssertEqual(step(result, "Git")?.messages, ["p3", "git-init", "api", "p4", "package", "engine", "p5", "placeholder"])
        // p5 wrote a file first and updated the plan last: it stays in "Git".
        XCTAssertEqual(step(result, "Logic")?.messages, ["p6", "rm", "tests"])
        // After the last step was done: the pass that said so, and the report.
        XCTAssertEqual(result.after, ["p7", "final", "completed"])
        XCTAssertEqual(result.steps.map(\.number), [1, 2, 3, 4, 5])
        XCTAssertFalse(result.steps.contains(where: \.isCurrent))
    }

    func testWorkBeforeTheFirstPlanStandsBeforeTheSteps() {
        let messages = [pass("look", 0), tool("ls", 20), pass("plan", 21), tool("build", 80)]
        let result = PlanFeedGrouping.group(messages: messages, journal: [entry(50, "Build> Test")])
        XCTAssertEqual(result.before, ["look", "ls"])
        XCTAssertEqual(step(result, "Build")?.messages, ["plan", "build"])
        XCTAssertEqual(step(result, "Build")?.isCurrent, true)
        XCTAssertEqual(step(result, "Test")?.messages, [])
    }

    /// The pass that creates the plan belongs to the step it opens.
    /// Earlier thoughts and commands appear in the "Before the plan" row.
    func testWorkBeforeThePlanIsGroupedBeforeItsSteps() {
        let messages = [pass("look", 0), tool("pwd", 1.1), tool("swift", 2.4),
                        pass("plan", 2.5), pass("skill", 5.5), tool("cat", 19.7), pass("package", 20)]
        let steps = (1...13).map { "S\($0)" }
        func planText(_ current: Int) -> String {
            steps.enumerated().map { $0.element + ($0.offset < current ? "+" : $0.offset == current ? ">" : "") }.joined(separator: " ")
        }
        let result = PlanFeedGrouping.group(messages: messages, journal: [entry(5.5, planText(1)), entry(19.9, planText(2))])
        XCTAssertEqual(result.before, ["look", "pwd", "swift"])
        XCTAssertEqual(step(result, "S1")?.messages, [])
        XCTAssertEqual(step(result, "S2")?.messages, ["plan", "skill", "cat"])
        XCTAssertEqual(step(result, "S3")?.messages, ["package"])
        XCTAssertEqual(result.steps.count, 13, "The work before the plan is not a step")
    }

    func testAChatWithoutAPlanIsOneLooseStretch() {
        let messages = [pass("a", 0), tool("b", 5), pass("c", 6)]
        let result = PlanFeedGrouping.group(messages: messages, journal: [])
        XCTAssertFalse(result.hasPlan)
        XCTAssertEqual(result.before, ["a", "b", "c"])
        XCTAssertEqual(result.after, [])
    }

    func testAPlanThatMarksNoStepInProgressUsesTheFirstStepNotDone() {
        let messages = [pass("a", 0), tool("b", 30), pass("c", 31), tool("d", 90)]
        let journal = [entry(10, "One Two Three"), entry(60, "One+ Two Three")]
        let result = PlanFeedGrouping.group(messages: messages, journal: journal)
        XCTAssertEqual(step(result, "One")?.messages, ["a", "b"])
        XCTAssertEqual(step(result, "Two")?.messages, ["c", "d"])
        XCTAssertEqual(step(result, "Two")?.isCurrent, true)
    }

    // MARK: Plans that change

    func testAPlanReplacedMidRunKeepsTheWorkOfTheStepItDropped() {
        let messages = [
            pass("a1", 0), tool("a2", 30),
            pass("b1", 31), tool("b2", 90),
            pass("c1", 91), tool("c2", 150),
            pass("d1", 151), tool("d2", 200),
        ]
        let journal = [
            entry(10, "Setup> Build Ship"),
            entry(60, "Setup+ Build> Ship"),
            // The model rewrites the plan: "Build" becomes two other steps.
            entry(120, "Setup+ Compile> Fix Ship"),
            entry(180, "Setup+ Compile+ Fix> Ship"),
        ]
        let result = PlanFeedGrouping.group(messages: messages, journal: journal)
        XCTAssertEqual(result.steps.map(\.title), ["Setup", "Build", "Compile", "Fix", "Ship"])
        // The dropped step has no number; the newest plan's steps count 1…4.
        XCTAssertEqual(result.steps.map(\.number), [1, nil, 2, 3, 4])
        XCTAssertEqual(step(result, "Build")?.messages, ["b1", "b2"])
        XCTAssertEqual(step(result, "Compile")?.messages, ["c1", "c2"])
        XCTAssertEqual(step(result, "Fix")?.messages, ["d1", "d2"])
        XCTAssertEqual(step(result, "Fix")?.isCurrent, true)
        XCTAssertEqual(step(result, "Build")?.isCurrent, false)
    }

    func testAStepReopenedLaterIsOneStepWithBothStretches() {
        let messages = [
            pass("logic1", 0), tool("logic2", 30),
            pass("ui1", 31), tool("ui2", 90),
            pass("logic3", 91), tool("logic4", 150),
        ]
        let journal = [
            entry(10, "Logic> Interface Tests"),
            entry(60, "Logic+ Interface> Tests"),
            // The interface revealed a bug in the logic: back to step 1.
            entry(120, "Logic> Interface Tests"),
        ]
        let result = PlanFeedGrouping.group(messages: messages, journal: journal)
        XCTAssertEqual(result.steps.map(\.title), ["Logic", "Interface", "Tests"])
        XCTAssertEqual(step(result, "Logic")?.messages, ["logic1", "logic2", "logic3", "logic4"])
        XCTAssertEqual(step(result, "Logic")?.isCurrent, true)
        XCTAssertEqual(step(result, "Logic")?.status, .running)
        XCTAssertEqual(step(result, "Interface")?.messages, ["ui1", "ui2"])
    }

    func testTwoStepsWithTheSameTitleStayTwoSteps() {
        let messages = [pass("a", 0), tool("b", 30), pass("c", 31), tool("d", 90)]
        let journal = [entry(10, "Build> Test Build"), entry(60, "Build+ Test+ Build>")]
        let result = PlanFeedGrouping.group(messages: messages, journal: journal)
        XCTAssertEqual(result.steps.map(\.messages), [["a", "b"], [], ["c", "d"]])
    }

    // MARK: Runs that stop

    func testARunStoppedMidStepLeavesItsWorkInThatStep() {
        // The model was stopped while it worked on "Build": no plan update follows.
        let messages = [pass("a", 0), tool("b", 30), pass("c", 31), tool("fails", 90), pass("stopped", 91)]
        let journal = [entry(10, "Setup> Build Ship"), entry(60, "Setup+ Build> Ship")]
        let result = PlanFeedGrouping.group(messages: messages, journal: journal)
        XCTAssertEqual(step(result, "Build")?.messages, ["c", "fails", "stopped"])
        XCTAssertEqual(step(result, "Build")?.isCurrent, true)
        XCTAssertEqual(step(result, "Ship")?.messages, [])
        XCTAssertEqual(result.after, [])
    }

    func testResumeContinuesTheSameStepAndAUserNoteStandsInIt() {
        let messages = [
            pass("a", 0), tool("b", 30),
            pass("paused", 31),
            // A day later: the user adds a note and resumes; the same step goes on.
            note("note", 86_400), pass("resumed", 86_430), tool("build", 86_500),
            pass("next", 86_501), tool("ship", 86_560),
        ]
        let journal = [entry(10, "Build> Ship"), entry(86_530, "Build+ Ship>")]
        let result = PlanFeedGrouping.group(messages: messages, journal: journal)
        XCTAssertEqual(step(result, "Build")?.messages, ["a", "b", "paused", "note", "resumed", "build"])
        XCTAssertEqual(step(result, "Ship")?.messages, ["next", "ship"])

        // The day the run waited is not time worked on the step.
        let spans = PlanFeedTiming.spans([
            .init(role: .assistant, timestamp: at(0), generationSeconds: 29), .init(role: .tool, timestamp: at(30)),
            .init(role: .assistant, timestamp: at(31), generationSeconds: 12),
            .init(role: .user, timestamp: at(86_400)),
            .init(role: .assistant, timestamp: at(86_430), generationSeconds: 60), .init(role: .tool, timestamp: at(86_500)),
        ])
        XCTAssertEqual(spans, [30, 0, 12, 0, 70, 0])
        XCTAssertEqual(PlanFeedTiming.clock(spans.reduce(0, +)), "1:52")
    }

    func testWorkAfterEveryStepWasDoneStaysWithTheLastStepWhenMoreStepWorkFollows() {
        let messages = [
            pass("a", 0), tool("b", 30),
            pass("idle", 31), tool("idle-tool", 80),
            pass("c", 81), tool("d", 140),
        ]
        let journal = [entry(10, "One>"), entry(31.5, "One+"), entry(100, "One+ Two>")]
        let result = PlanFeedGrouping.group(messages: messages, journal: journal)
        XCTAssertEqual(step(result, "One")?.messages, ["a", "b", "idle", "idle-tool"])
        XCTAssertEqual(step(result, "Two")?.messages, ["c", "d"])
        XCTAssertEqual(result.after, [])
    }

    // MARK: The journal

    private func planCall(_ seconds: TimeInterval, _ json: String, receipt: Bool = false, succeeded: Bool = true) -> AgentRuntime.ToolResult {
        let id = UUID()
        let content = (receipt ? "[tool-result ref=\(id.uuidString.lowercased()) status=completed digest=5cf3e68ff4efe76b]\n" : "") + json
        return AgentRuntime.ToolResult(callID: id, toolName: AgentPlanning.toolName,
            content: succeeded ? content : "Error: Tool operation rejected by policy", error: nil,
            startedAt: at(seconds), finishedAt: at(seconds + 0.01), attempt: 1, wasTruncated: false,
            outcomeKind: succeeded ? .succeeded : .failed, providerWasInvoked: true)
    }
    private func tasks(_ text: String) -> [AgentRuntime.TaskItem] {
        plan(text).map { .init(title: $0.title, status: $0.status == .done ? .done : $0.status == .running ? .running : .pending) }
    }

    func testTheJournalRecordsEachPlanOnceAtTheTimeOfItsCall() {
        var journal = PlanJournal()
        let first = planCall(100, #"[{"status":"in_progress","step":"Build"},{"status":"pending","step":"Ship"}]"#)
        XCTAssertTrue(journal.record(tasks: tasks("Build> Ship"), toolHistory: [first], at: at(105)))
        XCTAssertEqual(journal.entries, [entry(100, "Build> Ship")])
        // The same plan saved again (every state of the run is saved) adds nothing.
        XCTAssertFalse(journal.record(tasks: tasks("Build> Ship"), toolHistory: [first], at: at(300)))
        // A step the app marked done from a build receipt: no call, the save's time.
        XCTAssertTrue(journal.record(tasks: tasks("Build+ Ship"), toolHistory: [first], at: at(400)))
        XCTAssertEqual(journal.entries.last, entry(400, "Build+ Ship"))
        // A rejected update_plan is not a plan.
        let rejected = planCall(450, "", succeeded: false)
        XCTAssertFalse(journal.record(tasks: tasks("Build+ Ship"), toolHistory: [first, rejected], at: at(460)))
        // No plan, no entry.
        var empty = PlanJournal()
        XCTAssertFalse(empty.record(tasks: [], toolHistory: [], at: at(0)))
        // It survives a round trip through its saved form.
        XCTAssertEqual(PlanJournal(data: journal.encoded), journal)
        XCTAssertNil(PlanJournal().encoded)
    }

    func testAJournalNeverGrowsPastItsLimitAndKeepsTheNewestPlan() {
        var journal = PlanJournal()
        for index in 0..<(PlanJournal.maximumEntries + 40) {
            journal.record(tasks: tasks(index.isMultiple(of: 2) ? "A> B" : "A B>"), toolHistory: [], at: at(Double(index)))
        }
        XCTAssertEqual(journal.entries.count, PlanJournal.maximumEntries)
        XCTAssertEqual(journal.entries.last?.steps, plan("A B>"))
    }

    /// A run with hundreds of plan updates, each a full plan of long titles
    /// that never repeat: the saved journal stays within its byte bound and
    /// still ends with the newest plan.
    func testTheSavedJournalStaysWithinItsByteBound() {
        var journal = PlanJournal()
        var newest: [AgentRuntime.TaskItem] = []
        for update in 0..<300 {
            newest = (0..<24).map { step in
                .init(title: "Update \(update) step \(step) " + String(repeating: "x", count: 480), status: step == 0 ? .running : .pending)
            }
            journal.record(tasks: newest, toolHistory: [], at: at(Double(update)))
        }
        let data = try! XCTUnwrap(journal.encoded)
        XCTAssertLessThanOrEqual(data.count, PlanJournal.maximumBytes)
        XCTAssertLessThanOrEqual(journal.entries.count, PlanJournal.maximumEntries)
        XCTAssertEqual(journal.entries.last?.steps, PlanJournal.steps(of: newest))
        XCTAssertEqual(PlanJournal(data: data), journal)
        // An ordinary run: twenty updates of an eight-step plan are a kilobyte or two.
        var ordinary = PlanJournal()
        for update in 0..<20 {
            let current = update % 8
            let plan: [AgentRuntime.TaskItem] = (0..<8).map { step in
                let status: AgentRuntime.TaskStatus = step < current ? .done : step == current ? .running : .pending
                return .init(title: "Step \(step + 1): implement and verify part \(update / 8) of the calculator", status: status)
            }
            ordinary.record(tasks: plan, toolHistory: [], at: at(Double(update)))
        }
        XCTAssertEqual(ordinary.entries.count, 20)
        XCTAssertLessThan(try! XCTUnwrap(ordinary.encoded).count, 4_000)
        XCTAssertEqual(PlanJournal(data: ordinary.encoded), ordinary)
    }

    /// A run saved by a build that kept no journal: only the newest tool
    /// results survive in its state, each `update_plan` behind a receipt line.
    func testAChatOfAnOlderBuildIsGroupedFromTheCallsItsStateStillHolds() {
        let history = [
            planCall(5_000, #"[{"status":"completed","step":"1. Inspect"},{"status":"in_progress","step":"2. Build"},{"status":"pending","step":"3. Ship"}]"#, receipt: true),
            planCall(5_100, "", succeeded: false),
            planCall(5_200, #"[{"status":"completed","step":"1. Inspect"},{"status":"completed","step":"2. Build"},{"status":"in_progress","step":"3. Ship"}]"#, receipt: true),
        ]
        let journal = PlanJournal.reconstructed(tasks: tasks("1.·Inspect+ 2.·Build+ 3.·Ship+").map {
            .init(title: $0.title.replacingOccurrences(of: "·", with: " "), status: $0.status)
        }, toolHistory: history, updatedAt: at(5_400))
        XCTAssertEqual(journal.entries.map(\.at), [at(5_000), at(5_200), at(5_400)])
        XCTAssertEqual(journal.entries.last?.steps.map(\.status), [.done, .done, .done])

        // Everything before the oldest call the state kept has no known step.
        let messages = [
            pass("old1", 0), tool("old2", 2_000), pass("old3", 2_001), tool("old4", 4_990),
            pass("build1", 4_991), tool("build2", 5_050),
            pass("ship1", 5_051), tool("ship2", 5_300),
            pass("report", 5_301),
        ]
        let result = PlanFeedGrouping.group(messages: messages, journal: journal.entries)
        XCTAssertEqual(result.before, ["old1", "old2", "old3", "old4"])
        XCTAssertEqual(step(result, "1. Inspect")?.messages, [])
        XCTAssertEqual(step(result, "2. Build")?.messages, ["build1", "build2"])
        XCTAssertEqual(step(result, "3. Ship")?.messages, ["ship1", "ship2"])
        XCTAssertEqual(result.after, ["report"])
    }

    func testAnOlderChatWhoseStateKeptNoPlanCallShowsItsPlanAfterItsWork() {
        let journal = PlanJournal.reconstructed(tasks: tasks("Build+ Ship+"), toolHistory: [], updatedAt: at(900))
        XCTAssertEqual(journal.entries, [])
        let result = PlanFeedGrouping.group(messages: [pass("a", 0), tool("b", 30)], journal: journal.entries,
                                            plan: plan("Build+ Ship+"))
        XCTAssertEqual(result.before, ["a", "b"])
        XCTAssertEqual(result.steps.map(\.title), ["Build", "Ship"])
        XCTAssertEqual(result.steps.map(\.messages), [[], []])
    }

    func testAPlanResultIsReadWithAndWithoutItsReceiptLine() {
        let json = #"[{"status":"in_progress","step":"Build"},{"status":"in_progress","step":"Ship"}]"#
        // Only one step is in progress at a time, as the runtime keeps it.
        XCTAssertEqual(PlanJournal.steps(inPlanResult: json), plan("Build> Ship"))
        XCTAssertEqual(PlanJournal.steps(inPlanResult: "[tool-result ref=x status=completed digest=y]\n" + json + "\n" + AgentPlanning.singleStepNote),
                       plan("Build> Ship"))
        XCTAssertNil(PlanJournal.steps(inPlanResult: "Error: Tool operation rejected by policy"))
    }

    // MARK: What the blocks say

    func testAThoughtClosesToItsLastPhrases() {
        let reasoning = """
        read-display returned 0. If the keystrokes had reached the app, the display would show 15.

        I launched the binary with open, and Terminal stayed frontmost — the events probably went there.

        The display still reads 0 after typing 12+3=, so the keystrokes never reach CalculatorModel. Test with clicks on the buttons instead.
        """
        XCTAssertEqual(ThoughtExcerpt.lastPhrases(reasoning),
            "The display still reads 0 after typing 12+3=, so the keystrokes never reach CalculatorModel. Test with clicks on the buttons instead.")
        XCTAssertEqual(ThoughtExcerpt.chain(reasoning).map(\.isConclusion), [false, false, true])
        // A long last paragraph keeps whole sentences from its end.
        let long = String(repeating: "This sentence only fills the paragraph. ", count: 12) + "Use Package.swift version 6.0. Run swift build."
        XCTAssertTrue(ThoughtExcerpt.lastPhrases(long).hasSuffix("Use Package.swift version 6.0. Run swift build."))
        XCTAssertLessThanOrEqual(ThoughtExcerpt.lastPhrases(long).count, ThoughtExcerpt.maximumCharacters + 60)
        XCTAssertEqual(ThoughtExcerpt.sentences("Use version 6.0 of Package.swift. Then build."), ["Use version 6.0 of Package.swift.", "Then build."])
        XCTAssertEqual(ThoughtExcerpt.lastPhrases(""), "")
        let live = ThoughtExcerpt.liveText("The process is running but owns 0 windows. Started with open on a bare executable, it has no app bundle")
        XCTAssertEqual(live.settled, "The process is running but owns 0 windows. ")
        XCTAssertEqual(live.writing, "Started with open on a bare executable, it has no app bundle")
    }

    /// A scheduled Computer run can have a runtime tool board without a
    /// user-visible plan. The feed should render only the work.
    func testABoardOfToolCallsIsNotAPlan() {
        var state = AgentRuntime.AgentState(task: "Find the weather in Safari")
        state.tasks = [.init(title: "Run open url", status: .running), .init(title: "Run get app state", status: .pending)]
        XCTAssertEqual(PlanJournal.steps(ofSaved: state), [])
        state.planningEnabledStorage = false
        XCTAssertEqual(PlanJournal.steps(ofSaved: state), [])
        state.planningEnabledStorage = true
        state.tasks = [.init(title: "Open the forecast", status: .done), .init(title: "Report tomorrow's weather", status: .running)]
        XCTAssertEqual(PlanJournal.steps(ofSaved: state),
                       [.init(title: "Open the forecast", status: .done), .init(title: "Report tomorrow's weather", status: .running)])
    }

    func testTheLiveThoughtStartsWhereItStartedWhileWordsArrive() {
        // Paragraphs stand one to a line, and the sentence being written apart.
        let two = ThoughtExcerpt.liveText("First idea. It failed.\n\nSecond idea. Try the button")
        XCTAssertEqual(two.settled, "First idea. It failed.\nSecond idea. ")
        XCTAssertEqual(two.writing, "Try the button")
        // A new paragraph of one unfinished sentence starts its own line.
        let fresh = ThoughtExcerpt.liveText("First idea. It failed.\n\nSecond")
        XCTAssertEqual(fresh.settled, "First idea. It failed.\n")
        XCTAssertEqual(fresh.writing, "Second")
        XCTAssertEqual(ThoughtExcerpt.liveText("Only words so far").settled, "")
        XCTAssertEqual(ThoughtExcerpt.liveText("").writing, "")

        // One very long paragraph, written word by word: what is shown always
        // starts at a sentence, and that start holds while a thousand
        // characters arrive, so the lines above the last one never re-break.
        let sentence = "The window stays empty because the app never becomes active. "
        var text = ""
        var previousShown = ""
        var kept = 0, moved = 0
        while text.count < 9_000 {
            text += sentence
            for cut in [20, sentence.count] {
                let partial = String(text.dropLast(sentence.count - cut)).trimmingCharacters(in: .whitespaces)
                let live = ThoughtExcerpt.liveText(partial)
                let shown = live.settled + live.writing
                XCTAssertTrue(shown.hasPrefix("The window stays"), "The text starts at a sentence, never inside a word")
                XCTAssertTrue(partial.hasSuffix(shown), "Nothing is dropped from the end")
                XCTAssertLessThanOrEqual(shown.count, 5_100, "A long thought is bounded")
                if !previousShown.isEmpty {
                    if shown.hasPrefix(previousShown) { kept += 1 } else { moved += 1 }
                }
                previousShown = shown
            }
        }
        XCTAssertGreaterThan(kept, 250)
        XCTAssertLessThanOrEqual(moved, 6, "The start moves once in a thousand characters, not with every word")

        // Earlier paragraphs leave whole, so the lines of the later ones keep their breaks.
        let paragraphs = (1...80).map { "Paragraph \($0) says something about the build and then stops." }
        let many = ThoughtExcerpt.liveText(paragraphs.joined(separator: "\n\n"))
        let lines = (many.settled + many.writing).components(separatedBy: "\n")
        XCTAssertTrue(lines.allSatisfy { $0.hasPrefix("Paragraph ") }, "Every line is a whole paragraph")
        XCTAssertTrue(lines.last?.hasPrefix("Paragraph 80 ") == true)
        XCTAssertLessThan(lines.count, 80)
    }

    func testAPassTheAppCutShowsNeitherItsMarkerNorTheNoteForTheModel() {
        let note = AgentRepetitionRetention.lengthCutMark
        XCTAssertTrue(note.contains(FeedCutPass.cutLead), "The note for the model begins as the feed expects")
        let display = "Writing the whole view in one file." + note + "\n\n_(Interrupted)_"
        XCTAssertEqual(FeedCutPass.kept(display), "Writing the whole view in one file.")
        XCTAssertEqual(FeedCutPass.cause(of: display, isDisplayText: true), .limit)
        // The app's interruption in another language, and without a limit.
        XCTAssertEqual(FeedCutPass.cause(of: "Let me try again:\n\n_(Прервано)_", isDisplayText: true), .interrupted)
        XCTAssertEqual(FeedCutPass.kept("Let me try again:\n\n_(Прервано)_"), "Let me try again:")
        // The user's own Stop and Pause keep saying so.
        XCTAssertEqual(FeedCutPass.cause(of: "partial\n\n_(stopped)_", isDisplayText: false), .stopped)
        XCTAssertEqual(FeedCutPass.cause(of: "partial\n\n_(incomplete — task paused)_", isDisplayText: true), .paused)
        // An ordinary answer is not a cut pass, even when it ends in italics.
        XCTAssertNil(FeedCutPass.cause(of: "All 14 tests pass.", isDisplayText: false))
        XCTAssertNil(FeedCutPass.cause(of: "Run it with swift run _(see above)_", isDisplayText: false))
        XCTAssertEqual(FeedCutPass.kept("Run it with swift run _(see above)_", stripsMarker: false), "Run it with swift run _(see above)_")
    }

    func testAStepsTimeIsShownAsAClock() {
        XCTAssertEqual(PlanFeedTiming.clock(38), "0:38")
        XCTAssertEqual(PlanFeedTiming.clock(365), "6:05")
        XCTAssertEqual(PlanFeedTiming.clock(3_727), "1:02:07")
    }
}

// MARK: - A step the model renamed

extension PlanFeedGroupingTests {
    /// When a completed step is renamed in place, the feed keeps its number
    /// and work together on one row.
    func testARenamedStepIsOneRowThatKeepsItsNumberAndItsWork() throws {
        let saved = #"""
        {"titles":["Inspect environment (pwd, contents, Swift\/Xcode versions)","Load modern-swift-swiftui-2026 skill","Initialize Git + .gitignore, create Package.swift and minimal app","Implement calculator logic target + tests","Implement SwiftUI UI with keyboard support","Build, run tests, fix errors until green","Launch app, verify window and interactions","README, git commit, final report","Initialize Git + .gitignore, create Package.swift and minimal app (window verified)"],"entries":[{"steps":[1,4,8,12,16,20,24,28],"at":2},{"steps":[2,6,9,12,16,20,24,28],"at":9},{"steps":[2,6,10,12,16,20,24,28],"at":13},{"steps":[2,6,34,13,16,20,24,28],"at":22}],"version":1}
        """#
        let journal = PlanJournal(data: Data(saved.utf8))
        XCTAssertEqual(journal.entries.count, 4)
        let begin = Date(timeIntervalSinceReferenceDate: 0)
        func pass(_ id: String, _ seconds: TimeInterval) -> Message { .init(id: id, role: .assistant, timestamp: begin.addingTimeInterval(seconds)) }
        func tool(_ id: String, _ seconds: TimeInterval) -> Message { .init(id: id, role: .tool, timestamp: begin.addingTimeInterval(seconds)) }
        let messages = [
            pass("p1", 1), tool("terminal2", 3), pass("p3", 4), tool("read_skill4", 5),
            pass("p5", 6), tool("terminal6", 7), pass("p7", 8), tool("terminal8", 10),
            pass("p9", 11), tool("gitignore10", 12), tool("package11", 14), tool("app12", 15),
            tool("delegate13", 16), pass("p14", 17), tool("content15", 18), pass("p16", 19),
            tool("launch31", 20), pass("p32", 21), tool("model33", 23), pass("p34", 24),
            tool("edit35", 25), pass("p84", 26),
        ]
        let result = PlanFeedGrouping.group(messages: messages, journal: journal.entries)
        let renamed = "Initialize Git + .gitignore, create Package.swift and minimal app (window verified)"
        XCTAssertEqual(result.steps.count, 8, "\(result.steps.map(\.title))")
        XCTAssertEqual(result.steps.map(\.number), Array(1...8).map(Optional.some))
        XCTAssertFalse(result.steps.contains { $0.title == "Initialize Git + .gitignore, create Package.swift and minimal app" })
        let third = result.steps[2]
        XCTAssertEqual(third.title, renamed)
        XCTAssertEqual(third.status, .done)
        // Its work under the old title: the pass that opened it, its command,
        // and the pass that wrote .gitignore before the plan marked it done.
        XCTAssertEqual(third.messages, ["p7", "terminal8", "p9", "gitignore10"])
        XCTAssertEqual(result.steps[3].messages.first, "package11")
        XCTAssertEqual(result.steps[3].isCurrent, true)
        XCTAssertEqual(result.steps[0].messages, ["p1", "terminal2", "p3", "read_skill4", "p5", "terminal6"])
        XCTAssertEqual(Set(result.steps.flatMap(\.messages)).count + result.before.count + result.after.count, messages.count)
    }

    func testOnlyAStepInTheSamePlaceWithATitleNeitherPlanSharesIsARename() {
        // Renamed in place, then renamed back: no loop, the newest title holds the work.
        let back = PlanFeedGrouping.group(
            messages: [pass("a", 0), tool("b", 30), pass("c", 31), tool("d", 90), pass("e", 91), tool("f", 150)],
            journal: [entry(10, "Build> Ship"), entry(60, "Compile> Ship"), entry(120, "Build> Ship")])
        XCTAssertEqual(back.steps.map(\.title), ["Build", "Ship"])
        XCTAssertEqual(back.steps.map(\.number), [1, 2])
        XCTAssertEqual(back.steps[0].messages, ["a", "b", "c", "d", "e", "f"])
        // Two steps that swap places are moved, not renamed.
        let swap = PlanFeedGroupingTests.renames(entry(10, "One> Two"), entry(60, "Two> One"))
        XCTAssertTrue(swap.isEmpty)
        // A plan that changes its length is rewritten: its dropped step keeps a row.
        let rewrite = PlanFeedGroupingTests.renames(entry(10, "Setup+ Build> Ship"), entry(60, "Setup+ Compile> Fix Ship"))
        XCTAssertTrue(rewrite.isEmpty)
        // A step renamed by a title the plan already has elsewhere is not a rename.
        XCTAssertTrue(PlanFeedGroupingTests.renames(entry(10, "Build> Test"), entry(60, "Test> Test")).isEmpty)
        XCTAssertEqual(PlanFeedGroupingTests.renames(entry(10, "Build> Test"), entry(60, "BuildApp> Test")),
                       [PlanStepKey(title: "build", occurrence: 0): PlanStepKey(title: "buildapp", occurrence: 0)])
    }

    private static func renames(_ earlier: PlanJournalEntry, _ later: PlanJournalEntry) -> [PlanStepKey: PlanStepKey] {
        PlanFeedGrouping.renames(in: [earlier, later])
    }
}
