import Foundation
import MLX
import MLXLMCommon
import XCTest
@testable import LLMini

/// Harness step 2: the loop detectors and their ladder (spec 5), as units.
/// HarnessDetectorReplayTests exercises the same checks on opt-in trace fixtures.
final class AgentLoopDetectorTests: XCTestCase {
    private let configuration = AgentHarnessConfiguration.default.detectors
    private let start = Date(timeIntervalSince1970: 1_800_000_000)

    private func at(_ minutes: Double) -> Date { start.addingTimeInterval(minutes * 60) }

    private func call(_ action: String, state: String?, deterministic: Bool = true, gui: Bool = false) -> AgentLoopDetector.Call {
        .init(action: action, tool: "read_file", deterministic: deterministic, gui: gui, stateBefore: state)
    }

    // MARK: D1

    func testRepeatedDeterministicCallIsAnsweredThenResetThenStopped() {
        var detector = AgentLoopDetector(startedAt: start)
        let read = call("read_file|a", state: "S")
        XCTAssertNil(detector.beforeCall(read, now: at(1), configuration: configuration))
        XCTAssertTrue(detector.afterCall(read, outcome: .init(ok: true, stateAfter: "S", changedProject: false), now: at(1),
                                         configuration: configuration).isEmpty)
        // Second time at the same state: not run, answered with the earlier result.
        guard case .answerFromEarlier(let event)? = detector.beforeCall(read, now: at(2), configuration: configuration) else {
            return XCTFail("the repeat is answered")
        }
        XCTAssertEqual(event.tag, "D1/L1")
        XCTAssertEqual(event.earlierStep, 1)
        XCTAssertTrue(detector.afterCall(read, outcome: .init(ok: true, stateAfter: "S", changedProject: false),
                                         answeredByHarness: true, now: at(2), configuration: configuration).isEmpty,
                      "the interception was the warning")
        XCTAssertNil(detector.beforeCall(read, now: at(3), configuration: configuration))
        let third = detector.afterCall(read, outcome: .init(ok: true, stateAfter: "S", changedProject: false), now: at(3),
                                       configuration: configuration)
        XCTAssertEqual(third.map(\.tag), ["D1/L2"])
        _ = detector.beforeCall(read, now: at(4), configuration: configuration)
        let fourth = detector.afterCall(read, outcome: .init(ok: true, stateAfter: "S", changedProject: false), now: at(4),
                                        configuration: configuration)
        XCTAssertEqual(fourth.map(\.tag), ["D1/L3"])
    }

    func testRepeatAfterAChangeIsNotALoop() {
        var detector = AgentLoopDetector(startedAt: start)
        for (index, state) in ["S1", "S2", "S3", "S4"].enumerated() {
            let build = call("terminal|swift build", state: state)
            XCTAssertNil(detector.beforeCall(build, now: at(Double(index)), configuration: configuration))
            XCTAssertTrue(detector.afterCall(build, outcome: .init(ok: true, stateAfter: state, changedProject: false),
                                             now: at(Double(index)), configuration: configuration).isEmpty)
        }
    }

    func testCommandRepeatRunsWithAWarning() {
        var detector = AgentLoopDetector(startedAt: start)
        let command = call("terminal|ls", state: "S", deterministic: false)
        _ = detector.afterCall(command, outcome: .init(ok: true, stateAfter: "S", changedProject: false), now: at(1), configuration: configuration)
        XCTAssertNil(detector.beforeCall(command, now: at(2), configuration: configuration), "a command is run again")
        XCTAssertEqual(detector.afterCall(command, outcome: .init(ok: true, stateAfter: "S", changedProject: false), now: at(2),
                                          configuration: configuration).map(\.tag), ["D1/L1"])
    }

    // MARK: D2

    private func failing(_ items: [String], filtered: Bool = false) -> AgentLoopDetector.Outcome {
        .init(ok: false, stateAfter: nil, check: .init(kind: .test, failed: true, items: items, filtered: filtered), changedProject: false)
    }

    private func edit(_ detector: inout AgentLoopDetector, to state: String, minute: Double) -> [AgentLoopDetector.Event] {
        detector.afterCall(call("edit_file|\(state)", state: "before-\(state)", deterministic: true),
                           outcome: .init(ok: true, stateAfter: state, changedProject: true), now: at(minute), configuration: configuration)
    }

    private func test(_ detector: inout AgentLoopDetector, _ outcome: AgentLoopDetector.Outcome, minute: Double) -> [AgentLoopDetector.Event] {
        detector.afterCall(call("terminal|swift test", state: "T\(minute)", deterministic: false), outcome: outcome,
                           now: at(minute), configuration: configuration)
    }

    /// Qwen3.6-35B-A3B kept one failing test through many runs while it worked on it,
    /// and finished: a warning, never an intervention.
    func testPersistentErrorWithoutCirclingOnlyWarns() {
        var detector = AgentLoopDetector(startedAt: start)
        var events: [AgentLoopDetector.Event] = []
        for run in 0..<10 {
            events += edit(&detector, to: "E\(run)", minute: Double(run * 4))
            events += test(&detector, failing(["test: A @ T.swift:9"]), minute: Double(run * 4 + 2))
        }
        XCTAssertEqual(events.map(\.tag), ["D2/L1"])
        XCTAssertEqual(events.first?.count, 3)
    }

    /// TURBO's edits went back and forth between two versions: an intervention as
    /// soon as the project returns to an earlier state with the error still there.
    func testCirclingWithAPersistentErrorIntervenesAtOnce() {
        var detector = AgentLoopDetector(startedAt: start)
        var events: [AgentLoopDetector.Event] = []
        let states = ["A", "B", "C", "B"]
        for (run, state) in states.enumerated() {
            events += edit(&detector, to: state, minute: Double(run * 4))
            if run < 3 { events += test(&detector, failing(["test: R @ T.swift:63"]), minute: Double(run * 4 + 2)) }
        }
        XCTAssertEqual(events.map(\.tag), ["D2/L1", "D2/L2"], "warned at the third run, reset when the edits went back to B")
        // The error survives the reset: the files go back to the last green build, then the run stops.
        var after: [AgentLoopDetector.Event] = []
        for run in 0..<5 {
            after += edit(&detector, to: "N\(run)", minute: Double(20 + run * 4))
            after += test(&detector, failing(["test: R @ T.swift:63"]), minute: Double(22 + run * 4))
        }
        XCTAssertEqual(after.map(\.tag), ["D2/L2+", "D2/L3"])
    }

    func testFilteredRunsAndRunsWithoutChangesDoNotCount() {
        var detector = AgentLoopDetector(startedAt: start)
        var events: [AgentLoopDetector.Event] = []
        events += edit(&detector, to: "A", minute: 0)
        events += test(&detector, failing(["test: R"]), minute: 1)
        events += test(&detector, failing(["test: R"]), minute: 2)                 // no change since: same run
        events += test(&detector, failing(["test: R"], filtered: true), minute: 3) // a subset
        events += test(&detector, .init(ok: true, stateAfter: nil, check: .init(kind: .test, failed: false, items: [], filtered: true),
                                        changedProject: false), minute: 4)      // a passing subset proves nothing
        events += edit(&detector, to: "B", minute: 5)
        events += test(&detector, failing(["test: R"]), minute: 6)
        XCTAssertTrue(events.isEmpty, events.map(\.tag).joined(separator: ","))
        events += edit(&detector, to: "C", minute: 7)
        events += test(&detector, failing(["test: R"]), minute: 8)
        XCTAssertEqual(events.map(\.tag), ["D2/L1"])
    }

    func testBuildsThatKeepFailingWithChangingErrorsWarnThenIntervene() {
        var detector = AgentLoopDetector(startedAt: start)
        var events: [AgentLoopDetector.Event] = []
        for run in 0..<12 {
            events += edit(&detector, to: "E\(run)", minute: Double(run))
            events += detector.afterCall(call("terminal|swift build", state: "E\(run)", deterministic: false),
                outcome: .init(ok: false, stateAfter: nil, check: .init(kind: .build, failed: true, items: ["error: x\(run)"], filtered: false),
                               changedProject: false), now: at(Double(run) + 0.5), configuration: configuration)
        }
        XCTAssertEqual(events.filter { $0.signature == "failing-builds" }.map(\.tag), ["D2/L1", "D2/L2"])
    }

    // MARK: D3, D3s

    func testSameAnswerAtTheSameStateClimbsTheLadder() {
        var detector = AgentLoopDetector(startedAt: start)
        var tags: [String] = []
        for minute in 1...4 {
            tags += detector.afterPass(textKey: "T", stateAtStart: "S", calls: 1, repetitionCut: false, now: at(Double(minute)),
                                       configuration: configuration).map(\.tag)
        }
        XCTAssertEqual(tags, ["D3/L1", "D3/L2", "D3/L3"])
        XCTAssertEqual(detector.raisedPresencePasses, AgentHarnessConfiguration.default.detectors.raisedPresencePasses)
        // The same words after a change are not a repeat.
        var other = AgentLoopDetector(startedAt: start)
        for (minute, state) in ["S1", "S2", "S3"].enumerated() {
            XCTAssertTrue(other.afterPass(textKey: "T", stateAtStart: state, calls: 1, repetitionCut: false,
                                          now: at(Double(minute)), configuration: configuration).isEmpty)
        }
    }

    func testEmptyRepliesCountOnlyTowardTheNoCallLadder() {
        var detector = AgentLoopDetector(startedAt: start)
        let empty = AgentStepFingerprint.textKey(answer: "", actionKeys: [])
        var events: [AgentLoopDetector.Event] = []
        for minute in 1...7 {
            events += detector.afterPass(textKey: empty, stateAtStart: "S", calls: 0, emptyReply: true, repetitionCut: false,
                                         now: at(Double(minute)), configuration: configuration)
        }
        XCTAssertEqual(events.map(\.tag), ["D3/L1", "D3/L2", "D3/L3"])
        XCTAssertEqual(events.map(\.count), [3, 5, 7])
        XCTAssertEqual(events.map(\.signature), Array(repeating: "no-tool-call", count: 3))
    }

    func testPassesWithoutToolCalls() {
        var detector = AgentLoopDetector(startedAt: start)
        var tags: [String] = []
        for minute in 1...7 {
            tags += detector.afterPass(textKey: "K\(minute)", stateAtStart: "S", calls: 0, repetitionCut: false,
                                       now: at(Double(minute)), configuration: configuration).map(\.tag)
        }
        XCTAssertEqual(tags, ["D3/L1", "D3/L2", "D3/L3"])
    }

    func testRepetitionCutsClimbTheLadder() {
        var detector = AgentLoopDetector(startedAt: start)
        var tags: [String] = []
        for minute in 1...4 {
            // No progress between the cuts: the project stays as it was.
            tags += detector.afterPass(textKey: "K\(minute)", stateAtStart: "S", calls: 1, repetitionCut: true,
                                       now: at(Double(minute)), configuration: configuration).map(\.tag)
        }
        XCTAssertEqual(tags, ["D3s/L1", "D3s/L2", "D3s/L3"])
    }

    // MARK: D4, D5, D6

    func testPingPongBetweenTwoCalls() {
        var detector = AgentLoopDetector(startedAt: start)
        var tags: [String] = []
        for index in 0..<4 {
            let action = index.isMultiple(of: 2) ? "A" : "B"
            tags += detector.afterCall(call(action, state: "S", deterministic: false), outcome: .init(ok: true, stateAfter: "S", changedProject: false),
                                       now: at(Double(index)), configuration: configuration).filter { $0.detector == .d4 }.map(\.tag)
        }
        XCTAssertEqual(tags, ["D4/L1"])
    }

    func testLoopThatComesBackAfterTheResetStopsTheRun() {
        var detector = AgentLoopDetector(startedAt: start)
        for minute in 1...3 {
            _ = detector.afterPass(textKey: "T", stateAtStart: "S", calls: 1, repetitionCut: false, now: at(Double(minute)),
                                   configuration: configuration)
        }
        // The harness's own clean context, asked for by that repeated answer.
        detector.noteRebase(requestedBy: ["D3|T"])
        // The count goes on across the reset: the 4th time is the stop, and D5 names the comeback.
        let tags = detector.afterPass(textKey: "T", stateAtStart: "S", calls: 1, repetitionCut: false, now: at(4),
                                      configuration: configuration).map(\.tag)
        XCTAssertEqual(tags, ["D3/L3", "D5/L3"])
    }

    /// Every count resets after a project change. The default has no time limit.
    func testCountsWithoutProgressAndNoLimitOnTime() {
        var detector = AgentLoopDetector(startedAt: start)
        // Window checks at one state of the project: five run, the sixth is refused, with one decision.
        func look(_ name: String, state: String, at minute: Double) -> AgentLoopDetector.Interception? {
            let gui = call("launch|" + name, state: state, deterministic: false, gui: true)
            let refused = detector.beforeCall(gui, now: at(minute), configuration: configuration)
            if refused == nil {
                _ = detector.afterCall(gui, outcome: .init(ok: true, stateAfter: state, changedProject: false), now: at(minute),
                                       configuration: configuration)
            }
            return refused
        }
        for index in 0..<5 { XCTAssertNil(look("a\(index)", state: "S", at: Double(index))) }
        guard case .refuse(let event)? = look("a5", state: "S", at: 6) else { return XCTFail("a sixth look at the same state is refused") }
        XCTAssertEqual(event.signature, "gui-budget")
        let eventsBefore = detector.events.count
        _ = look("a6", state: "S", at: 7)
        XCTAssertEqual(detector.events.count, eventsBefore, "one decision, many refusals")
        // The project changed: there is something new to look at, as often as it changes.
        for round in 0..<6 {
            for index in 0..<5 { XCTAssertNil(look("b\(round)-\(index)", state: "T\(round)", at: 10 + Double(round))) }
            if case .refuse? = look("b\(round)-5", state: "T\(round)", at: 10 + Double(round)) {} else { XCTFail("refused again at T\(round)") }
        }
        XCTAssertEqual(detector.events.filter { $0.signature == "gui-budget" }.count, 7, "one decision for each state")

        // Failed calls that are not checks: 25 with no successful change between them.
        var failing = AgentLoopDetector(startedAt: start)
        func fail(_ index: Int) -> [AgentLoopDetector.Event] {
            failing.afterCall(call("bad|\(index)", state: "F", deterministic: false),
                              outcome: .init(ok: false, stateAfter: "F", changedProject: false), now: at(10), configuration: configuration)
        }
        var fired: [AgentLoopDetector.Event] = []
        for index in 0..<24 { fired += fail(index) }
        // A successful edit is progress: the count starts again, however long the work is.
        fired += failing.afterCall(call("edit|ok", state: "F", deterministic: false),
                                   outcome: .init(ok: true, stateAfter: "G", changedProject: true), now: at(11), configuration: configuration)
        XCTAssertEqual(failing.failedCalls, 0)
        for index in 100..<124 { fired += fail(index) }
        XCTAssertTrue(fired.filter { $0.level == .stop }.isEmpty, "48 failures with an edit between them are not a stop")
        // A successful call that changes nothing (a read) is not progress.
        fired += failing.afterCall(call("read|x", state: "G", deterministic: false),
                                   outcome: .init(ok: true, stateAfter: "G", changedProject: false), now: at(12), configuration: configuration)
        fired += fail(200)
        XCTAssertEqual(fired.filter { $0.level == .stop }.map(\.signature), ["failed-calls"])

        // Time: no limit by default, after any number of hours.
        XCTAssertEqual(AgentHarnessConfiguration.default.detectors.runSeconds, 0)
        var timed = AgentLoopDetector(startedAt: start)
        XCTAssertNil(timed.beforeCall(call("x", state: "S"), now: at(60 * 48), configuration: configuration))
        XCTAssertTrue(timed.afterPass(textKey: "t", stateAtStart: "S", calls: 1, repetitionCut: false, now: at(60 * 48),
                                      configuration: configuration).isEmpty)
        // A configuration that sets one (the bench) still gets its stop, named as a limit and not as "no progress".
        var limited = configuration
        limited.runSeconds = 3 * 60 * 60
        var bench = AgentLoopDetector(startedAt: start)
        guard case .stop(let stop)? = bench.beforeCall(call("x", state: "S"), now: at(181), configuration: limited) else {
            return XCTFail("stopped at the configured limit")
        }
        XCTAssertEqual(stop.signature, AgentLoopDetector.runTimeSignature)
        XCTAssertTrue(AgentHarnessMessages.stopReport(stop, minutes: 181).hasPrefix("time limit (D6)"))
        let monitor = AgentHarnessRunMonitor(runID: UUID(), owner: UUID(), policy: nil, environment: [:])
        XCTAssertFalse(monitor.hasTimeLimit)
        XCTAssertEqual(monitor.secondsLeft, .infinity)
    }

    // MARK: sampling

    /// A1-4B looped with presence 1.1 over a window of 20 tokens. The penalty the
    /// harness raises after D3 covers a long window: a token seen 1,000 tokens ago is
    /// penalized with the wide window and not with the chat's narrow one (brief (a)).
    func testRaisedPresencePenaltyReachesFarBack() {
        let vocabulary = 64
        let repeated: Int32 = 7
        var prompt: [Int32] = [repeated]
        prompt += (0..<1_000).map { Int32(10 + $0 % 40) }
        let logits = MLXArray.zeros([1, vocabulary])
        var wide = PresencePenaltyContext(presencePenalty: 1.5,
            presenceContextSize: AgentHarnessConfiguration.default.detectors.raisedPresenceContextTokens)
        wide.prompt(MLXArray(prompt))
        var narrow = PresencePenaltyContext(presencePenalty: 1.5, presenceContextSize: 20)
        narrow.prompt(MLXArray(prompt))
        let penalized = wide.process(logits: logits)[0, Int(repeated)].item(Float.self)
        let untouched = narrow.process(logits: logits)[0, Int(repeated)].item(Float.self)
        XCTAssertEqual(penalized, -1.5, accuracy: 1e-5)
        XCTAssertEqual(untouched, 0, accuracy: 1e-5)
        // And a token in the narrow window is penalized either way.
        let recent = Int(prompt.last!)
        XCTAssertEqual(narrow.process(logits: logits)[0, recent].item(Float.self), -1.5, accuracy: 1e-5)
    }

    // MARK: the clean context

    /// The record of a reset keeps none of the repeated turns and says what failed.
    func testResetKeepsNoRepeatedTurnAndListsWhatFailed() throws {
        var rows: [AgentSessionRecord.Row] = [.init(role: "system", content: "S"), .init(role: "user", content: "The task")]
        for index in 0..<4 {
            rows.append(.init(role: "assistant", content: "Let me try again",
                              calls: [.init(id: "c\(index)", name: "edit_file", strings: ["path": "A.swift"])]))
            rows.append(.init(role: "tool", content: "No change: the replacement leaves the file byte-for-byte unchanged", resultID: "c\(index)"))
        }
        let notes = ["edit_file A.swift — repeated 4 times without changing the project"]
        let plans = try XCTUnwrap(AgentSessionRecord.plans(rows: rows, task: "The task", number: 1, maximumKeptTurns: 0, notes: notes))
        let plan = try XCTUnwrap(plans.first)
        XCTAssertEqual(plan.keptTurns, 0)
        XCTAssertTrue(plan.kept.allSatisfy { rows[$0].role != "assistant" }, "no repeated turn survives")
        XCTAssertTrue(plan.record.contains(AgentSessionRecord.harnessNotesHeading))
        XCTAssertTrue(plan.record.contains(notes[0]))
        // An ordinary compaction keeps the recent turns as before (all but the oldest of these four).
        XCTAssertEqual(AgentSessionRecord.plans(rows: rows, task: "The task", number: 1)?.first?.keptTurns, 3)
    }
}

/// Regression cases for reads after a command, abbreviations after
/// compaction and the plan gate after a filtered pass.
final class AgentHarnessMonitorFindingTests: XCTestCase {
    private func pass(_ index: Int, in monitor: AgentHarnessRunMonitor, ending: AgentTurnPassReport.Ending = .nudge,
                      calls: Int = 0, text: String = "", repetitionCut: Bool = false) -> AgentHarnessPassDecision {
        monitor.passFinished(.init(passIndex: index - 1, kind: nil, ending: ending, callCount: calls,
                                   answerText: text, inspectionPassID: nil, repetitionCut: repetitionCut), recorder: nil)
    }

    func testSevenEmptyPassesStopAfterAWarningAndCleanContext() throws {
        let monitor = AgentHarnessRunMonitor(runID: UUID(), owner: UUID(), policy: nil, environment: ["LLMINI_TEST_HOST": "1"])
        for index in 1...2 { XCTAssertEqual(pass(index, in: monitor), .proceed) }
        XCTAssertEqual(pass(3, in: monitor).instruction, AgentHarnessMessages.noToolCall(count: 3))
        XCTAssertEqual(pass(4, in: monitor), .proceed)
        XCTAssertNil(pass(5, in: monitor).stopReport)
        let rebase = try XCTUnwrap(monitor.takeRebaseRequest())
        XCTAssertEqual(rebase.reasons, ["D3/L2"])
        monitor.noteRebase(requested: rebase)
        XCTAssertEqual(pass(6, in: monitor), .proceed)
        XCTAssertTrue(try XCTUnwrap(pass(7, in: monitor).stopReport)
            .hasPrefix("no progress (D3): 7 passes in a row without a tool call"))
    }

    func testToolCallResetsTheNoCallStreak() throws {
        let monitor = AgentHarnessRunMonitor(runID: UUID(), owner: UUID(), policy: nil, environment: ["LLMINI_TEST_HOST": "1"])
        for index in 1...2 { XCTAssertEqual(pass(index, in: monitor), .proceed) }
        XCTAssertEqual(pass(3, in: monitor, ending: .calls, calls: 1), .proceed)
        for index in 4...9 {
            let decision = pass(index, in: monitor)
            XCTAssertNil(decision.stopReport)
            XCTAssertEqual(decision.instruction, index == 6 ? AgentHarnessMessages.noToolCall(count: 3) : nil)
        }
        let rebase = try XCTUnwrap(monitor.takeRebaseRequest())
        XCTAssertEqual(rebase.reasons, ["D3/L2"])
        monitor.noteRebase(requested: rebase)
        XCTAssertEqual(pass(10, in: monitor, ending: .calls, calls: 1), .proceed)
        XCTAssertEqual(pass(11, in: monitor), .proceed)
        XCTAssertEqual(pass(12, in: monitor), .proceed)
        let warning = pass(13, in: monitor)
        XCTAssertEqual(warning.instruction, AgentHarnessMessages.noToolCall(count: 3))
        XCTAssertNil(warning.stopReport)
    }

    func testTextEmptyAndUnreadablePassesShareTheStreakAcrossInterruptions() {
        let monitor = AgentHarnessRunMonitor(runID: UUID(), owner: UUID(), policy: nil, environment: ["LLMINI_TEST_HOST": "1"])
        XCTAssertEqual(pass(1, in: monitor, ending: .continued, text: "Still working."), .proceed)
        XCTAssertEqual(pass(2, in: monitor), .proceed)
        XCTAssertEqual(pass(3, in: monitor, ending: .interrupted, text: "Stopped mid-answer."), .proceed)
        XCTAssertEqual(pass(4, in: monitor, ending: .interrupted, text: "Partial answer.", repetitionCut: true), .proceed)
        // Unreadable tool markup produces a nudge with no visible answer or calls.
        XCTAssertEqual(pass(5, in: monitor).instruction, AgentHarnessMessages.noToolCall(count: 3))
    }

    private func result(_ call: AgentRuntime.ToolCall, _ content: String, failed: Bool = false) -> AgentRuntime.ToolResult {
        .init(callID: call.id, toolName: call.name, content: content, error: failed ? .providerFailure("exit 1") : nil,
              startedAt: Date(), finishedAt: Date(), attempt: 1, wasTruncated: false,
              outcomeKind: failed ? .failed : .succeeded, processMayHaveStarted: true)
    }

    /// (A) A command between two identical reads may have changed what they read
    /// (a log, a build product the state leaves out): the second read runs.
    func testReadAfterACommandIsRunAgain() {
        var detector = AgentLoopDetector(startedAt: Date())
        let configuration = AgentHarnessConfiguration.default.detectors
        let read = AgentLoopDetector.Call(action: "list_files|out", tool: "list_files", deterministic: true, gui: false, stateBefore: "S")
        let command = AgentLoopDetector.Call(action: "terminal|swift build", tool: "terminal", deterministic: false, gui: false, stateBefore: "S")
        _ = detector.afterCall(read, outcome: .init(ok: true, stateAfter: "S", changedProject: false), now: Date(), configuration: configuration)
        _ = detector.afterCall(command, outcome: .init(ok: true, stateAfter: "S", changedProject: false), now: Date(), configuration: configuration)
        XCTAssertNil(detector.beforeCall(read, now: Date(), configuration: configuration), "a command ran since the read")
        _ = detector.afterCall(read, outcome: .init(ok: true, stateAfter: "S", changedProject: false), now: Date(), configuration: configuration)
        guard case .answerFromEarlier? = detector.beforeCall(read, now: Date(), configuration: configuration) else {
            return XCTFail("two reads with nothing in between: the second one is answered")
        }
    }

    /// (B) After a compaction the earlier output is gone from the prompt: an identical
    /// re-run is shown whole, not as "same result as call #N".
    func testNoAbbreviationAfterACompaction() throws {
        let project = FileManager.default.temporaryDirectory.appendingPathComponent("finding-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: project, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: project) }
        try "let a = 1\n".write(to: project.appendingPathComponent("A.swift"), atomically: true, encoding: .utf8)
        let monitor = AgentHarnessRunMonitor(runID: UUID(), owner: UUID(), policy: WorkspacePathPolicy(rootURL: project), environment: [:])
        let test = AgentRuntime.ToolCall(name: "terminal", arguments: ["command": .string("swift test")])
        let output = "[exit status 1]\nFailed tests (1):\n- T/testA — XCTAssertEqual failed (T.swift:3)\n" + String(repeating: "log line\n", count: 40)
        _ = monitor.recordCall(test, result: result(test, output, failed: true))
        XCTAssertNotNil(monitor.recordCall(test, result: result(test, output, failed: true)).replacement, "abbreviated while it is in view")
        monitor.noteRebase()
        XCTAssertNil(monitor.recordCall(test, result: result(test, output, failed: true)).replacement, "whole after a compaction")
    }

    /// (C) After a failed full test run, a passing filtered run or build does not
    /// open the plan gate (TURBO's pattern).
    func testFilteredPassDoesNotClearAFailingSuite() {
        let monitor = AgentHarnessRunMonitor(runID: UUID(), owner: UUID(), policy: nil, environment: [:])
        let suite = AgentRuntime.ToolCall(name: "terminal", arguments: ["command": .string("swift test")])
        _ = monitor.recordCall(suite, result: result(suite, "[exit status 1]\nFailed tests (1):\n- T/testA — failed (T.swift:3)", failed: true))
        let filtered = AgentRuntime.ToolCall(name: "terminal", arguments: ["command": .string("swift test --filter testB")])
        _ = monitor.recordCall(filtered, result: result(filtered, "[exit status 0]\nExecuted 1 test, with 0 failures (0 unexpected) in 0.01 (0.01) seconds"))
        let build = AgentRuntime.ToolCall(name: "terminal", arguments: ["command": .string("swift build")])
        _ = monitor.recordCall(build, result: result(build, "[exit status 0]\nBuild complete! (1.0s)"))
        let done = AgentRuntime.ToolCall(name: "update_plan", arguments: ["plan": .array([.object(["step": .string("Tests"), "status": .string("done")])])])
        guard case .answer(let text, let rejected)? = monitor.intercept(done) else { return XCTFail("refused") }
        XCTAssertTrue(rejected)
        XCTAssertEqual(text, AgentHarnessMessages.cannotMarkDone)
        _ = monitor.recordCall(suite, result: result(suite, "[exit status 0]\nExecuted 3 tests, with 0 failures (0 unexpected) in 0.01 (0.01) seconds"))
        XCTAssertNil(monitor.intercept(done), "the full suite passed")
    }
}

/// A README or Git ignore rule change after a passing check leaves the
/// plan gate open when the check reads neither file.
final class AgentHarnessBuildNeutralChangeTests: XCTestCase {
    private var project: URL!
    private var monitor: AgentHarnessRunMonitor!
    private let done = AgentRuntime.ToolCall(name: "update_plan",
        arguments: ["plan": .array([.object(["step": .string("Tests"), "status": .string("done")])])])
    private let suite = AgentRuntime.ToolCall(name: "terminal", arguments: ["command": .string("swift test")])
    private let passed = "[exit status 0]\nExecuted 3 tests, with 0 failures (0 unexpected) in 0.01 (0.01) seconds"

    override func setUpWithError() throws {
        project = FileManager.default.temporaryDirectory.appendingPathComponent("neutral-\(UUID().uuidString)")
        try write("// swift-tools-version: 6.0\n", to: "Package.swift")
        try write("let a = 1\n", to: "Sources/App/App.swift")
        try write("import XCTest\n", to: "Tests/AppTests/AppTests.swift")
        monitor = AgentHarnessRunMonitor(runID: UUID(), owner: UUID(), policy: WorkspacePathPolicy(rootURL: project), environment: [:])
    }

    override func tearDown() {
        if let project { try? FileManager.default.removeItem(at: project) }
        super.tearDown()
    }

    private func write(_ text: String, to path: String) throws {
        let url = project.appendingPathComponent(path)
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try text.write(to: url, atomically: true, encoding: .utf8)
    }

    private func result(_ call: AgentRuntime.ToolCall, _ content: String) -> AgentRuntime.ToolResult {
        .init(callID: call.id, toolName: call.name, content: content, error: nil, startedAt: Date(), finishedAt: Date(),
              attempt: 1, wasTruncated: false, outcomeKind: .succeeded, processMayHaveStarted: true)
    }

    /// One call as a run makes it: the harness looks at the project before it,
    /// the call does its work, the harness records what it left.
    private func run(_ call: AgentRuntime.ToolCall, output: String = "OK", _ work: () throws -> Void = {}) throws {
        XCTAssertNil(monitor.intercept(call))
        try work()
        monitor.recordCall(call, result: result(call, output))
    }

    private func change(_ path: String, _ text: String) throws {
        let viaTerminal = path.hasPrefix(".")
        let call = viaTerminal
            ? AgentRuntime.ToolCall(name: "terminal", arguments: ["command": .string("printf x >> \(path)")])
            : AgentRuntime.ToolCall(name: "write_file", arguments: ["path": .string(path), "content": .string(text)])
        try run(call) { try write(text, to: path) }
    }

    private var refused: Bool {
        guard case .answer(let text, true)? = monitor.intercept(done) else { return false }
        return text == AgentHarnessMessages.cannotMarkDone
    }

    /// Prose and Git-only changes after passing tests leave the plan gate open.
    func testProseAndGitFilesAfterAPassingCheckLeaveThePlanGateOpen() throws {
        try run(suite, output: passed)
        try change("README.md", "# Calculator\n")
        try change(".gitignore", ".build/\n.llmini-command-logs/\n")
        try change(".gitattributes", "*.png binary\n")
        try change("LICENSE", "MIT\n")
        try change("CHANGELOG.md", "## 1.0\n")
        try change("docs/design/notes.md", "Left to right.\n")
        try change("test_output.txt", "Executed 3 tests\n")
        try change("AGENTS.md", "# Rules\n")
        XCTAssertFalse(refused, "none of these is read by a build or a test")
        // The same once more: a second change of a neutral file is as neutral.
        try change("README.md", "# Calculator\n\nRun `swift run`.\n")
        XCTAssertFalse(refused)
    }

    func testASourceManifestOrResourceChangeStillClosesThePlanGate() throws {
        let inputs = [
            "Sources/App/App.swift", "Tests/AppTests/AppTests.swift", "Package.swift", "Package.resolved",
            "Sources/App/Resources/help.txt", "Sources/App/README.md", "Tests/AppTests/Fixtures/expected.md",
            "App/en.lproj/Credits.txt", "App/Assets.xcassets/Contents.json", "App.xcodeproj/project.pbxproj",
            "CMakeLists.txt", "requirements.txt", "config.json", "Makefile", "run.sh", "App/Info.plist", "LicenseView.swift",
        ]
        for (index, path) in inputs.enumerated() {
            try run(suite, output: passed)
            XCTAssertFalse(refused, "green before \(path)")
            try change(path, "// change \(index)\n")
            XCTAssertTrue(refused, "\(path) is something a build or a test reads")
            // A neutral file afterwards does not make the change go away.
            try change("README.md", "# \(index)\n")
            XCTAssertTrue(refused, "\(path), then a README")
        }
        try run(suite, output: passed)
        XCTAssertFalse(refused, "the check passed again")
    }

    /// The other half of the gate is untouched: after a failing check nothing
    /// written afterwards, neutral or not, lets a step be marked done.
    func testAFailedCheckStillClosesTheGateWhateverChangedAfterIt() throws {
        let failed = AgentRuntime.ToolResult(callID: suite.id, toolName: suite.name,
            content: "[exit status 1]\nFailed tests (1):\n- T/testA — failed (T.swift:3)", error: .providerFailure("exit 1"),
            startedAt: Date(), finishedAt: Date(), attempt: 1, wasTruncated: false, outcomeKind: .failed, processMayHaveStarted: true)
        XCTAssertNil(monitor.intercept(suite))
        monitor.recordCall(suite, result: failed)
        try change("README.md", "# Calculator\n")
        XCTAssertTrue(refused, "a failing suite is not excused by a README")
    }

    func testTheProjectStateStillSeesANeutralFileAndTheBuildStateDoesNot() throws {
        let hasher = AgentProjectStateHasher()
        let policy = WorkspacePathPolicy(rootURL: project)
        let first = try XCTUnwrap(hasher.observe(policy: policy))
        try write("# Calculator\n", to: "README.md")
        try write(".build/\n", to: ".gitignore")
        let documented = try XCTUnwrap(hasher.observe(policy: policy))
        XCTAssertNotEqual(documented.digest, first.digest, "for the loop detectors a README is a change of the project")
        XCTAssertEqual(documented.buildDigest, first.buildDigest)
        XCTAssertEqual(documented.files, first.files + 2)
        try write("let a = 2\n", to: "Sources/App/App.swift")
        let edited = try XCTUnwrap(hasher.observe(policy: policy))
        XCTAssertNotEqual(edited.buildDigest, documented.buildDigest)
        XCTAssertNotEqual(edited.digest, documented.digest)
        try FileManager.default.createSymbolicLink(atPath: project.appendingPathComponent("NOTES.md").path, withDestinationPath: "README.md")
        XCTAssertNotEqual(try XCTUnwrap(hasher.observe(policy: policy)).buildDigest, edited.buildDigest, "a link counts: it may lead anywhere")
    }

    func testTheListOfBuildNeutralFiles() {
        let neutral = AgentHarnessConfiguration.default.projectState.buildNeutralFiles
        for path in [".gitignore", ".gitattributes", "Sources/App/.gitignore", "README.md", "README", "Readme.txt", "README_ru",
                     "LICENSE", "LICENSE-MIT", "LICENCE.txt", "COPYING", "CHANGELOG.md", "AGENTS.md", "CLAUDE.md",
                     "docs/guide.md", "notes/plan.txt", "test_output.txt", ".github/PULL_REQUEST_TEMPLATE.md"] {
            XCTAssertTrue(neutral.contains(path), path)
        }
        for path in ["Sources/App/App.swift", "Package.swift", "Package.resolved", "Makefile", "project.yml", ".swiftlint.yml",
                     "Sources/App/README.md", "Sources/App/Resources/help.txt", "Tests/AppTests/Fixtures/a.txt", "src/NOTES.md",
                     "App/Resources/about.md", "App/en.lproj/Help.txt", "App/Docs.docc/Guide.md", "App.xcodeproj/README.md",
                     "CMakeLists.txt", "cmake/CMakeLists.txt", "requirements.txt", "requirements-dev.txt", "constraints.txt",
                     "LicenseView.swift", "README.swift", "license.json", "LICENSE.plist", "notes.rtf", "data.csv", ".env",
                     "licenses", "Readme2", ""] {
            XCTAssertFalse(neutral.contains(path), path)
        }
    }
}

/// Fixes from the review of steps 2, 4 and 6: false interventions the
/// detectors must not make, and what a reset must and must not carry.
final class AgentHarnessReviewFixTests: XCTestCase {
    private let configuration = AgentHarnessConfiguration.default.detectors
    private let start = Date(timeIntervalSince1970: 1_000_000)
    private func at(_ minute: Double) -> Date { start.addingTimeInterval(minute * 60) }
    private func command(_ action: String, state: String = "S", gui: Bool = false, counted: Bool = true) -> AgentLoopDetector.Call {
        .init(action: action, tool: "terminal", deterministic: false, gui: gui, stateBefore: state, counted: counted)
    }
    private func outcome(_ observation: String, state: String = "S") -> AgentLoopDetector.Outcome {
        .init(ok: true, stateAfter: state, check: nil, changedProject: false, observation: observation)
    }

    /// Polling, a retry after a timeout, a relaunch that shows something new: a
    /// command repeats only with the same output.
    func testACommandRepeatsOnlyWithTheSameOutput() {
        var detector = AgentLoopDetector(startedAt: start)
        for minute in 1...6 {
            let events = detector.afterCall(command("terminal|tail"), outcome: outcome("line \(minute)"),
                                            now: at(Double(minute)), configuration: configuration)
            XCTAssertTrue(events.isEmpty, "\(events.map(\.tag))")
        }
        var looping = AgentLoopDetector(startedAt: start)
        var tags: [String] = []
        for minute in 1...4 {
            tags += looping.afterCall(command("terminal|tail"), outcome: outcome("same"), now: at(Double(minute)),
                                      configuration: configuration).map(\.tag)
        }
        XCTAssertEqual(tags, ["D1/L1", "D1/L2", "D1/L3"])
    }

    /// Screen actions (computer use) and plan updates are not D1's: the project
    /// state cannot tell clicking "1" three times from a loop.
    func testScreenActionsAndPlanUpdatesAreNotCounted() {
        var detector = AgentLoopDetector(startedAt: start)
        for minute in 1...6 {
            let call = AgentLoopDetector.Call(action: "computer_perform_action|click", tool: "computer_perform_action",
                                              deterministic: false, gui: false, stateBefore: "S", counted: false)
            XCTAssertTrue(detector.afterCall(call, outcome: outcome("same"), now: at(Double(minute)),
                                             configuration: configuration).isEmpty)
        }
        // Without a known project state, the same answer is not counted either.
        for minute in 7...12 {
            XCTAssertTrue(detector.afterPass(textKey: "K", stateAtStart: nil, calls: 1, repetitionCut: false,
                                             now: at(Double(minute)), configuration: configuration).isEmpty)
        }
    }

    /// In a built project, a helper script does not change the app being
    /// observed. A passing build after an edit earns new checks.
    func testInABuiltProjectOnlyANewBuildEarnsNewLooks() {
        var detector = AgentLoopDetector(startedAt: start)
        var minute = 0.0
        func build(failed: Bool = false, state: String) {
            minute += 1
            _ = detector.afterCall(command("terminal|swift build \(minute)", state: state),
                outcome: .init(ok: !failed, stateAfter: state, check: .init(kind: .build, failed: failed, items: failed ? ["error: x"] : [], filtered: false),
                               changedProject: false), now: at(minute), configuration: configuration)
        }
        func edit(from: String, to: String) {
            minute += 1
            _ = detector.afterCall(command("write_file|\(to)", state: from),
                outcome: .init(ok: true, stateAfter: to, check: nil, changedProject: true), now: at(minute), configuration: configuration)
        }
        func look(state: String) -> Bool {
            minute += 1
            let call = command("terminal|osascript \(minute)", state: state, gui: true)
            if case .refuse? = detector.beforeCall(call, now: at(minute), configuration: configuration) { return false }
            _ = detector.afterCall(call, outcome: outcome("o\(minute)", state: state), now: at(minute), configuration: configuration)
            return true
        }
        build(state: "S0")
        for _ in 0..<5 { XCTAssertTrue(look(state: "S0")) }
        XCTAssertFalse(look(state: "S0"))
        // A probe script: the project changed, the app did not.
        edit(from: "S0", to: "S1")
        XCTAssertFalse(look(state: "S1"), "a helper script earns no look")
        // A failing build is no new app either.
        build(failed: true, state: "S1")
        XCTAssertFalse(look(state: "S1"))
        // An edit and a passing build: a new app, five looks again, as often as it is rebuilt.
        for round in 2..<6 {
            edit(from: "S\(round - 1)", to: "S\(round)")
            build(state: "S\(round)")
            for _ in 0..<5 { XCTAssertTrue(look(state: "S\(round)")) }
            XCTAssertFalse(look(state: "S\(round)"))
        }
        // A build of unchanged sources is the same app.
        build(state: "S5")
        XCTAssertFalse(look(state: "S5"))
    }

    /// Commands that script the window count like the window tools, and a state the
    /// detector cannot know (no project) keeps one count for the run.
    func testScriptedWindowChecksCountPerStateAndWithoutAStateForTheRun() {
        var detector = AgentLoopDetector(startedAt: start)
        for index in 0..<configuration.guiCheckBudget {
            let call = command("terminal|osascript\(index)", gui: true)
            XCTAssertNil(detector.beforeCall(call, now: at(Double(index)), configuration: configuration))
            _ = detector.afterCall(call, outcome: outcome("o\(index)"), now: at(Double(index)), configuration: configuration)
        }
        if case .refuse? = detector.beforeCall(command("terminal|osascript-again", gui: true), now: at(10),
                                               configuration: configuration) {} else { XCTFail("refused at the same state") }
        let afterEdit = command("launch_app|app", state: "S2", gui: true)
        XCTAssertNil(detector.beforeCall(afterEdit, now: at(11), configuration: configuration))
        _ = detector.afterCall(afterEdit, outcome: outcome("window", state: "S2"), now: at(11), configuration: configuration)
        XCTAssertNil(detector.beforeCall(command("verify_app|app", state: "S2", gui: true), now: at(12), configuration: configuration),
                     "the second of five looks at S2")
        // No project state: the looks are counted for the whole run.
        var stateless = AgentLoopDetector(startedAt: start)
        for index in 0..<configuration.guiCheckBudget {
            let call = AgentLoopDetector.Call(action: "terminal|osascript\(index)", tool: "terminal", deterministic: false, gui: true,
                                              stateBefore: nil)
            XCTAssertNil(stateless.beforeCall(call, now: at(Double(index)), configuration: configuration))
            _ = stateless.afterCall(call, outcome: .init(ok: true, stateAfter: nil, check: nil, changedProject: false), now: at(Double(index)),
                                    configuration: configuration)
        }
        let again = AgentLoopDetector.Call(action: "terminal|osascript-x", tool: "terminal", deterministic: false, gui: true, stateBefore: nil)
        if case .refuse? = stateless.beforeCall(again, now: at(9), configuration: configuration) {} else { XCTFail("refused without a state") }
    }

    /// The counts go on across a compaction (spec 5: the state lives outside the
    /// context), a read after one is a new read, and only the harness's own reset
    /// arms D5.
    func testCountsSurviveACompactionAndOnlyARequestedResetArmsD5() {
        var detector = AgentLoopDetector(startedAt: start)
        var tags: [String] = []
        for minute in 1...3 {
            tags += detector.afterCall(command("terminal|build"), outcome: outcome("same"), now: at(Double(minute)),
                                       configuration: configuration).map(\.tag)
        }
        XCTAssertEqual(tags, ["D1/L1", "D1/L2"])
        detector.noteRebase()
        tags = detector.afterCall(command("terminal|build"), outcome: outcome("same"), now: at(4),
                                  configuration: configuration).map(\.tag)
        XCTAssertEqual(tags, ["D1/L3"], "an ordinary compaction does not start the loop over, and arms no D5")

        var reset = AgentLoopDetector(startedAt: start)
        for minute in 1...3 {
            _ = reset.afterCall(command("terminal|build"), outcome: outcome("same"), now: at(Double(minute)), configuration: configuration)
        }
        let signature = "D1|" + AgentLoopDetector.repeatKey(command("terminal|build"), state: "S", readEpoch: 0, observation: "same")
        reset.noteRebase(requestedBy: [signature])
        tags = reset.afterCall(command("terminal|build"), outcome: outcome("same"), now: at(4), configuration: configuration).map(\.tag)
        XCTAssertEqual(tags, ["D1/L3", "D5/L3"], "after the harness's own reset the same loop stops the run")

        // A read after a reset is a new read: its earlier result is out of view.
        var reads = AgentLoopDetector(startedAt: start)
        let read = AgentLoopDetector.Call(action: "read_file|A", tool: "read_file", deterministic: true, gui: false, stateBefore: "S")
        _ = reads.afterCall(read, outcome: outcome("text"), now: at(1), configuration: configuration)
        reads.noteRebase()
        XCTAssertNil(reads.beforeCall(read, now: at(2), configuration: configuration))
    }

    /// D3s counts repetition cuts since the project last changed.
    func testRepetitionCutsStartOverAfterProgress() {
        var detector = AgentLoopDetector(startedAt: start)
        var tags: [String] = []
        tags += detector.afterPass(textKey: "a", stateAtStart: "S1", calls: 1, repetitionCut: true, now: at(1),
                                   configuration: configuration).map(\.tag)
        tags += detector.afterPass(textKey: "b", stateAtStart: "S2", calls: 1, repetitionCut: true, now: at(2),
                                   configuration: configuration).map(\.tag)
        tags += detector.afterPass(textKey: "c", stateAtStart: "S3", calls: 1, repetitionCut: true, now: at(3),
                                   configuration: configuration).map(\.tag)
        XCTAssertFalse(tags.contains { $0.hasPrefix("D3s/L2") || $0.hasPrefix("D3s/L3") }, "\(tags)")
    }

    func testSkipBuildIsAFullTestRun() {
        XCTAssertFalse(AgentCallClassification.isFiltered(["command": .string("swift test --skip-build")]))
        XCTAssertTrue(AgentCallClassification.isFiltered(["command": .string("swift test --skip SlowTests")]))
        XCTAssertTrue(AgentCallClassification.isFiltered(["command": .string("xcodebuild test -only-testing:CalcTests/A")]))
    }

    /// A read of what the state leaves out (logs, build output, files outside the
    /// project) is never answered from an earlier result.
    func testReadsOutsideTheHashedStateAreNotRepeats() {
        let state = AgentHarnessConfiguration.default.projectState
        XCTAssertTrue(AgentHarnessRunMonitor.statesCover(["path": .string("Sources/A.swift")], root: "/p", configuration: state))
        XCTAssertTrue(AgentHarnessRunMonitor.statesCover(["path": .string("/p/Sources/A.swift")], root: "/p", configuration: state))
        XCTAssertFalse(AgentHarnessRunMonitor.statesCover(["path": .string("build.log")], root: "/p", configuration: state))
        XCTAssertFalse(AgentHarnessRunMonitor.statesCover(["path": .string(".build/debug/out.txt")], root: "/p", configuration: state))
        XCTAssertFalse(AgentHarnessRunMonitor.statesCover(["path": .string("/tmp/x.swift")], root: "/p", configuration: state))
        XCTAssertFalse(AgentHarnessRunMonitor.statesCover(["paths": .array([.string("A.swift"), .string("b.log")])],
                                                          root: "/p", configuration: state))
    }

    /// A small window at the default trigger keeps the 32K growth margin.
    func testTheDefaultTriggerKeepsItsMarginOnSmallWindows() {
        XCTAssertEqual(AgentMeasuredTranscriptPolicy.growthMargin(target: 27_000, ratio: 0.85),
                       AgentMeasuredTranscriptPolicy.compactionGrowthMargin)
        XCTAssertLessThan(AgentMeasuredTranscriptPolicy.growthMargin(target: 27_000, ratio: 0.5),
                          AgentMeasuredTranscriptPolicy.compactionGrowthMargin)
    }

    /// A harness answer or refusal is not a failed call: the rest of the response runs.
    func testAHarnessRefusalIsNotAFailureForTheRestOfTheResponse() throws {
        let monitor = AgentHarnessRunMonitor(runID: UUID(), owner: UUID(), policy: nil, environment: [:])
        let call = AgentRuntime.ToolCall(name: "update_plan", arguments: ["plan": .array([])])
        let refused = AgentRuntime.ToolResult(callID: call.id, toolName: call.name, content: AgentHarnessMessages.cannotMarkDone,
            error: .policyRejected("gate"), startedAt: Date(), finishedAt: Date(), attempt: 1, wasTruncated: false,
            outcomeKind: .policyRejected, processMayHaveStarted: false)
        monitor.recordCall(call, result: refused, answeredByHarness: true)
        XCTAssertFalse(monitor.lastCallFailed)
    }

    /// After an L2+ restore, the clean context's record says what was restored, and
    /// carries no code excerpt from before the restore.
    func testTheRestoreReachesTheRecordOfTheCleanContext() throws {
        let monitor = AgentHarnessRunMonitor(runID: UUID(), owner: UUID(), policy: nil, environment: [:])
        monitor.noteRestore(AgentHarnessMessages.restored(files: 2, kept: ["New.swift"]))
        let request = try XCTUnwrap(monitor.takeRebaseRequest())
        XCTAssertTrue(request.notes.contains { $0.contains("2 files changed back") && $0.contains("New.swift") })
        XCTAssertFalse(request.notes.contains { $0.hasPrefix("Code around ") })
    }
}

/// Fixes from the integration review of the whole branch (22 Nov, 02:40).
final class AgentHarnessIntegrationFixTests: XCTestCase {
    private let configuration = AgentHarnessConfiguration.default.detectors
    private let start = Date(timeIntervalSince1970: 2_000_000)
    private func at(_ minute: Double) -> Date { start.addingTimeInterval(minute * 60) }
    private func build(failed: Bool, filtered: Bool = false, state: String) -> (AgentLoopDetector.Call, AgentLoopDetector.Outcome) {
        (.init(action: "terminal|build", tool: "terminal", deterministic: false, gui: false, stateBefore: state),
         .init(ok: !failed, stateAfter: state, check: .init(kind: .build, failed: failed, items: failed ? ["error: A.swift: x"] : [],
               filtered: filtered), changedProject: false, observation: "o\(state)\(failed)"))
    }

    /// A test run that compiled ends a streak of failing builds: the code builds.
    func testACompilingTestRunEndsTheFailingBuildStreak() {
        var detector = AgentLoopDetector(startedAt: start)
        var tags: [String] = []
        for index in 0..<7 {
            let (call, outcome) = build(failed: true, state: "S\(index)")
            tags += detector.afterCall(call, outcome: outcome, now: at(Double(index)), configuration: configuration).map(\.tag)
            if index == 3 {
                let test = AgentLoopDetector.Call(action: "terminal|test", tool: "terminal", deterministic: false, gui: false, stateBefore: "T")
                _ = detector.afterCall(test, outcome: .init(ok: true, stateAfter: "T",
                    check: .init(kind: .test, failed: false, items: [], filtered: false), changedProject: false, observation: "t"),
                    now: at(3.5), configuration: configuration)
            }
        }
        XCTAssertFalse(tags.contains { $0.contains("D2/") && $0 != "D2/L1" }, "\(tags)")
        XCTAssertEqual(detector.counts["builds.failing"], 3)
    }

    /// `swift build --target X` builds a part: its pass neither ends a streak nor is a full pass.
    func testAPartialBuildIsNotAFullPass() {
        XCTAssertTrue(AgentCallClassification.isFiltered(["command": .string("swift build --target CalcCore")]))
        XCTAssertTrue(AgentCallClassification.isFiltered(["command": .string("swift build --product Calculator")]))
        XCTAssertFalse(AgentCallClassification.isFiltered(["command": .string("swift build -c release")]))
        var detector = AgentLoopDetector(startedAt: start)
        for index in 0..<2 {
            let (call, outcome) = build(failed: true, state: "S\(index)")
            _ = detector.afterCall(call, outcome: outcome, now: at(Double(index)), configuration: configuration)
        }
        let (partial, passed) = build(failed: false, filtered: true, state: "S9")
        _ = detector.afterCall(partial, outcome: passed, now: at(3), configuration: configuration)
        XCTAssertEqual(detector.counts["builds.failing"], 2)
    }

    /// Without a known state, a pass with tool calls and no cut resets D3s.
    func testRepetitionCutsResetOnProgressWithoutAState() {
        var detector = AgentLoopDetector(startedAt: start)
        var tags: [String] = []
        for minute in 1...6 {
            let cut = minute % 2 == 1
            tags += detector.afterPass(textKey: "K\(minute)", stateAtStart: nil, calls: 1, repetitionCut: cut,
                                       now: at(Double(minute)), configuration: configuration).map(\.tag)
        }
        XCTAssertFalse(tags.contains("D3s/L3"), "\(tags)")
    }

    /// Spec 7.3: a step is done only after a passing check since the last change; a
    /// resumed run's plan seeds the count of steps already done.
    func testThePlanGateAfterResumeAndAfterAChange() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("plan-gate-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try "let a = 1\n".write(to: root.appendingPathComponent("A.swift"), atomically: true, encoding: .utf8)
        let monitor = AgentHarnessRunMonitor(runID: UUID(), owner: UUID(), policy: WorkspacePathPolicy(rootURL: root), environment: [:])
        func plan(_ done: Int) -> AgentRuntime.ToolCall {
            let steps: [JSONValue] = (0..<4).map { index in
                .object(["step": .string("Step \(index)"), "status": .string(index < done ? "completed" : "in_progress")])
            }
            return AgentRuntime.ToolCall(name: "update_plan", arguments: ["plan": .array(steps)])
        }
        func record(_ call: AgentRuntime.ToolCall, _ content: String = "ok", failed: Bool = false) {
            monitor.recordCall(call, result: .init(callID: call.id, toolName: call.name, content: content,
                error: failed ? .providerFailure("exit 1") : nil, startedAt: Date(), finishedAt: Date(), attempt: 1,
                wasTruncated: false, outcomeKind: failed ? .failed : .succeeded, processMayHaveStarted: true))
        }
        // Resumed: two steps already done, and the test suite is failing.
        let suite = AgentRuntime.ToolCall(name: "terminal", arguments: ["command": .string("swift test")])
        record(suite, "[exit status 1]\nFailed tests (1):\n- T/testA — failed (T.swift:3)", failed: true)
        monitor.seedPlan(doneSteps: 2, hasPlan: true)
        let first = plan(2)
        XCTAssertNil(monitor.intercept(first), "steps done before the Resume are not new")
        record(first)
        // A step marked done while the build fails is refused.
        if case .answer(_, let rejected)? = monitor.intercept(plan(3)) { XCTAssertTrue(rejected) } else { XCTFail("gate") }
        // A passing suite opens it; an edit after it closes it again.
        record(suite, "[exit status 0]\nExecuted 3 tests, with 0 failures (0 unexpected) in 0.01 (0.01) seconds")
        XCTAssertNil(monitor.intercept(plan(3)))
        try "let a = 2\n".write(to: root.appendingPathComponent("A.swift"), atomically: true, encoding: .utf8)
        record(AgentRuntime.ToolCall(name: "edit_file", arguments: ["path": .string("A.swift")]))
        if case .answer(_, let rejected)? = monitor.intercept(plan(3)) { XCTAssertTrue(rejected) } else { XCTFail("gate after an edit") }
    }

    /// A stop in the middle of a pass reaches the per-pass log, and the run ends "stuck".
    func testAStopInTheMiddleOfAPassIsLoggedAndTheRunIsStuck() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("stuck-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: directory) }
        let monitor = AgentHarnessRunMonitor(runID: UUID(), owner: UUID(), policy: nil, environment: [:], logDirectory: directory)
        _ = monitor.budgetExpired()
        monitor.finish(status: "paused")
        monitor.log?.flush()
        let text = try String(contentsOf: XCTUnwrap(monitor.log?.url), encoding: .utf8)
        XCTAssertTrue(text.contains("D6/L3"), text)
        XCTAssertTrue(text.contains("\"stuck\""), text)
    }

    /// A GUI check that never started a program uses none of the budget.
    func testGUIChecksThatStartedNothingDoNotUseTheBudget() {
        let monitor = AgentHarnessRunMonitor(runID: UUID(), owner: UUID(), policy: nil, environment: [:])
        let check = AgentRuntime.ToolCall(name: "verify_app", arguments: ["target": .string("Calc.app")])
        func record(started: Bool) {
            monitor.recordCall(check, result: .init(callID: check.id, toolName: check.name, content: "not run",
                error: .providerFailure("no target"), startedAt: Date(), finishedAt: Date(), attempt: 1,
                wasTruncated: false, outcomeKind: .failed, processMayHaveStarted: started))
        }
        for _ in 0..<8 { record(started: false) }
        XCTAssertNil(monitor.intercept(check), "nothing was started yet")
        for _ in 0..<AgentHarnessConfiguration.default.detectors.guiCheckBudget { record(started: true) }
        if case .answer(_, let rejected)? = monitor.intercept(check) { XCTAssertTrue(rejected) } else { XCTFail("budget used up") }
    }

    /// What failed stays in later records until a new clean context replaces it.
    func testHarnessNotesSurviveTheNextCompaction() {
        let notes = ["terminal `swift build` — repeated 3 times without changing the project", "Code around A.swift:3:\n3 | let a = b"]
        var facts = AgentSessionRecord.Facts()
        facts.test = "failed"
        let first = AgentSessionRecord.render(facts, number: 1, planIsKept: false, notes: notes)
        let parsed = AgentSessionRecord.parse(first)
        XCTAssertEqual(parsed.harnessNotes, notes)
        XCTAssertEqual(parsed.test, "failed", "the notes are not appended to the last check")
        let second = AgentSessionRecord.render(parsed, number: 2, planIsKept: false, notes: [])
        XCTAssertTrue(second.contains(AgentSessionRecord.harnessNotesHeading))
        XCTAssertTrue(second.contains("3 | let a = b"))
    }

    // MARK: Passes while checks are failing

    /// A fresh context gives the run a chance to recover before the stop threshold.
    func testPassesWithFailingChecksWarnThenResetTheContextThenStop() {
        var detector = AgentLoopDetector(startedAt: start)
        var tags: [Int: [String]] = [:]
        for pass in 1...120 {
            // Every pass differs and calls a tool: nothing else fires.
            let fired = detector.afterPass(textKey: "t\(pass)", stateAtStart: "S\(pass)", calls: 1, repetitionCut: false,
                                           checksFailing: true, now: at(Double(pass)), configuration: configuration)
            if !fired.isEmpty { tags[pass] = fired.map(\.tag) }
        }
        XCTAssertEqual(tags, [20: ["D6/L1"], 40: ["D6/L2"], 120: ["D6/L3"]])
        XCTAssertEqual(detector.events.last?.signature, AgentLoopDetector.failingPassesSignature)
        XCTAssertEqual(detector.counts["D6.failingPasses"], 120)
    }

    func testAPassingCheckStartsTheCountOfFailingPassesAgain() {
        var detector = AgentLoopDetector(startedAt: start)
        var fired: [String] = []
        func pass(_ number: Int, failing: Bool) {
            fired += detector.afterPass(textKey: "t\(number)", stateAtStart: "S\(number)", calls: 1, repetitionCut: false,
                                        checksFailing: failing, now: at(Double(number) / 10), configuration: configuration).map(\.tag)
        }
        // Nine failing passes at a time, as the runs that finish have them: never a word.
        for round in 0..<12 {
            for index in 1...9 { pass(round * 10 + index, failing: true) }
            pass(round * 10 + 10, failing: false)
        }
        XCTAssertEqual(fired, [])
        XCTAssertEqual(detector.failingPasses, 0)
        // Nineteen, green, then twenty: the warning comes with the twentieth in a row only.
        for index in 1...19 { pass(200 + index, failing: true) }
        pass(220, failing: false)
        for index in 1...20 { pass(230 + index, failing: true) }
        XCTAssertEqual(fired, ["D6/L1"])
        // A run without failing checks is never counted (55–79 such passes ended well; 0 costs nothing).
        var quiet = AgentLoopDetector(startedAt: start)
        for index in 1...200 {
            XCTAssertTrue(quiet.afterPass(textKey: "q\(index)", stateAtStart: "Q\(index)", calls: 1, repetitionCut: false,
                                          now: at(Double(index) / 10), configuration: configuration).isEmpty)
        }
    }

    /// The run's own wiring: a failing run starts the count, a passing part of the tests ends it
    /// (the model that fixed its code and ran one test alone is not stuck), a passing build does
    /// not end it while tests fail.
    func testThePassCountStartsWithAFailingRunAndEndsWithAPassingOne() {
        let monitor = AgentHarnessRunMonitor(runID: UUID(), owner: UUID(), policy: nil, environment: [:])
        func run(_ command: String, _ content: String, failed: Bool) {
            let call = AgentRuntime.ToolCall(name: "terminal", arguments: ["command": .string(command)])
            monitor.recordCall(call, result: .init(callID: call.id, toolName: call.name, content: content,
                error: failed ? .providerFailure("exit 1") : nil, startedAt: Date(), finishedAt: Date(), attempt: 1,
                wasTruncated: false, outcomeKind: failed ? .failed : .succeeded, processMayHaveStarted: true))
        }
        var index = 0
        func passes(_ count: Int) -> [String] {
            (0..<count).compactMap { _ in
                index += 1
                return monitor.passFinished(AgentTurnPassReport(passIndex: index, kind: nil, ending: .calls, callCount: 1,
                    answerText: "step \(index)", inspectionPassID: nil), recorder: nil).instruction
            }
        }
        let failing = "[exit status 1]\nFailed tests (1):\n- T/testA — failed (T.swift:3)"
        let passing = "[exit status 0]\nExecuted 3 tests, with 0 failures (0 unexpected) in 0.01 (0.01) seconds"
        XCTAssertEqual(passes(30), [], "no failing run: nothing is counted")
        run("swift test", failing, failed: true)
        XCTAssertEqual(passes(19), [])
        // A passing build says nothing about failing tests.
        run("swift build", "[exit status 0]\nBuild complete! (1.2s)", failed: false)
        let warned = passes(1)
        XCTAssertEqual(warned.count, 1)
        XCTAssertTrue(warned.first?.contains("20 passes went by since a test run last passed") == true, warned.first ?? "")
        // One test run alone and passing: the count ends, though the suite has not run again.
        run("swift test --filter testA", passing, failed: false)
        XCTAssertEqual(passes(60), [])
        // The next failing run starts it again.
        run("swift test", failing, failed: true)
        XCTAssertEqual(passes(19), [])
        XCTAssertEqual(passes(1).count, 1)
        XCTAssertNil(monitor.takeRebaseRequest())
        XCTAssertEqual(passes(19), [])
        _ = passes(1)
        let request = monitor.takeRebaseRequest()
        XCTAssertEqual(request?.reasons, ["D6/L2"])
        XCTAssertTrue(request?.notes.first?.contains("fix the test, not the code") == true)
    }

    func testTheWordsForFailingPassesNameTheTestAgainstTheRequirement() {
        let tests = AgentHarnessMessages.failingPasses(count: 20, tests: true)
        XCTAssertTrue(tests.hasPrefix(AgentHarnessMessages.prefix + "20 passes"))
        XCTAssertTrue(tests.contains("a test that contradicts the requirement is wrong"))
        XCTAssertFalse(AgentHarnessMessages.failingPasses(count: 20, tests: false).contains("failing test"))
        XCTAssertTrue(AgentHarnessMessages.failingPassesNote(tests: true).contains("fix the test, not the code"))
    }
}
