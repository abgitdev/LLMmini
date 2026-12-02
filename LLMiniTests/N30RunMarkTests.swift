import AppKit
import MLXLMCommon
import SwiftUI
import XCTest
@testable import LLMini

/// N30, part two: a plan has one step in progress at a time.
final class N30PlanSingleStepTests: XCTestCase {
    private func planResult(_ content: String) -> AgentRuntime.ToolResult {
        .init(callID: UUID(), toolName: AgentPlanning.toolName, content: content, error: nil,
              startedAt: .now, finishedAt: .now, attempt: 1, wasTruncated: false, providerWasInvoked: true)
    }

    private func plan(_ rows: [(String, String)]) -> JSONValue {
        .array(rows.map { .object(["step": .string($0.0), "status": .string($0.1)]) })
    }

    func testModelVisibleDescriptionSaysOneStepInProgressAtATime() throws {
        let spec = try XCTUnwrap(AgentPlanningToolProvider.toolSpecs.first)
        let function = try XCTUnwrap(spec["function"] as? [String: any Sendable])
        XCTAssertEqual(function["name"] as? String, AgentPlanning.toolName)
        let description = try XCTUnwrap(function["description"] as? String)
        XCTAssertTrue(description.contains("One step in_progress at a time"), description)
        // The registry text is not shown to the model and is left as it was.
        XCTAssertEqual(AgentPlanningToolProvider().definitions.first?.description,
            "Replace the current task plan without changing files.")
    }

    func testSeveralCurrentStepsKeepTheFirstAndTheCallStillSucceeds() async throws {
        let runtime = try AgentRuntime.ToolRuntime(providers: [AgentPlanningToolProvider()])
        let result = await runtime.execute(.init(name: AgentPlanning.toolName, arguments: ["plan": plan([
            ("Inspect", "completed"), ("Build", "in_progress"), ("Test", "active"), ("Ship", "doing"), ("Notes", "pending"),
        ])]), context: .init(taskID: UUID()))
        XCTAssertTrue(result.succeeded, result.content)
        XCTAssertTrue(result.content.hasSuffix("\n" + AgentPlanning.singleStepNote), result.content)
        XCTAssertEqual(result.content.components(separatedBy: "\n").count, 2, "One JSON line, then the note")
        let items = try XCTUnwrap(AgentPlanning.items(inResult: result.content))
        XCTAssertEqual(items.map(\.step), ["Inspect", "Build", "Test", "Ship", "Notes"])
        XCTAssertEqual(items.map(\.status), ["completed", "in_progress", "pending", "pending", "pending"])

        var state = AgentRuntime.AgentState(task: "Ship the package")
        state.planningEnabledStorage = true
        AgentPlanning.record(result, in: &state)
        XCTAssertEqual(state.tasks.map(\.status), [.done, .running, .pending, .pending, .pending])
        XCTAssertEqual(state.tasks.filter { $0.status == .running }.map(\.title), ["Build"])
        XCTAssertEqual(AgentPlanning.injection(state), AgentPlanning.planHeader
            + "1. [x] Inspect\n2. [>] Build\n3. [ ] Test\n4. [ ] Ship\n5. [ ] Notes")
    }

    func testOneCurrentStepIsReturnedWithoutANote() async throws {
        let runtime = try AgentRuntime.ToolRuntime(providers: [AgentPlanningToolProvider()])
        for rows in [[("Inspect", "completed"), ("Build", "in_progress"), ("Test", "pending")],
                     [("Inspect", "pending"), ("Build", "pending")], []] as [[(String, String)]] {
            let result = await runtime.execute(.init(name: AgentPlanning.toolName, arguments: ["plan": plan(rows)]),
                context: .init(taskID: UUID()))
            XCTAssertTrue(result.succeeded, result.content)
            XCTAssertFalse(result.content.contains(AgentPlanning.singleStepNote))
            let items = try JSONDecoder().decode([AgentPlanning.Item].self, from: Data(result.content.utf8))
            XCTAssertEqual(items.map(\.step), rows.map(\.0))
            XCTAssertEqual(items.map(\.status), rows.map(\.1))
        }
    }

    func testNormalisationIsStableAndChangesOnlyLaterCurrentSteps() {
        let items: [AgentPlanning.Item] = [
            .init(step: "A", status: "done"), .init(step: "B", status: "in_progress"),
            .init(step: "C", status: "pending"), .init(step: "D", status: "in_progress"),
            .init(step: "E", status: "current"),
        ]
        let first = AgentPlanning.keepingOneInProgress(items)
        XCTAssertEqual(first.items.map(\.status), ["done", "in_progress", "pending", "pending", "pending"])
        XCTAssertEqual(first.demoted, ["D", "E"])
        let second = AgentPlanning.keepingOneInProgress(first.items)
        XCTAssertEqual(second.items, first.items)
        XCTAssertTrue(second.demoted.isEmpty)
        XCTAssertTrue(AgentPlanning.keepingOneInProgress([]).items.isEmpty)
    }

    func testRecordingASavedResultWithSeveralCurrentStepsKeepsOne() {
        var state = AgentRuntime.AgentState(task: "Build")
        state.planningEnabledStorage = true
        AgentPlanning.record(planResult(
            #"[{"step":"Inspect","status":"in_progress"},{"step":"Build","status":"in_progress"}]"#), in: &state)
        XCTAssertEqual(state.tasks.map(\.status), [.running, .pending])
        // A result that is neither the plan nor the plan followed by the note changes nothing.
        let before = state.tasks
        AgentPlanning.record(planResult(#"[{"step":"Other","status":"pending"}]"# + "\nunrelated text"), in: &state)
        XCTAssertEqual(state.tasks, before)
        XCTAssertNil(AgentPlanning.items(inResult: "not a plan"))
    }
}

/// N30, part one: the eye says what the run is doing.
final class N30RunMarkTests: XCTestCase {
    func testEveryActivityStateHasItsEyeBehaviour() throws {
        // The model reads: the context, the next step's prompt, files prepared for it, or
        // work that has no finer state (preparing a response, compacting, finishing).
        let reading: [RunActivityState] = [
            .readingContext(tokens: 211, etaSeconds: nil),
            .readingContext(tokens: 9_000, etaSeconds: 12, phase: .processing, newTokens: 211),
            .preparingNextStep, .preparingFiles(.attachments), .preparingFiles(.videoFrames), .preparingFiles(.indexing(42)),
            .text("Working…"), .text("Compacting context…"), .text("Preparing response…"), .text("Finishing…"),
        ]
        for state in reading { XCTAssertEqual(RunMarkPolicy.behaviour(for: state), .reading, "\(state)") }
        // Only real reasoning looks up and lights: reasoning, the Council's roles, a subagent.
        let thinking: [RunActivityState] = [
            .reasoning, .preparingCouncil, .council(.expert), .council(.critic), .council(.chair),
            .runningTool(SubagentToolProvider.toolName), .runningTool(CouncilToolProvider.toolName),
        ]
        for state in thinking { XCTAssertEqual(RunMarkPolicy.behaviour(for: state), .thinking, "\(state)") }
        // A run that is pausing, stopping or waiting for a hand-off is winding down: grey, at rest,
        // also during a long build that has to finish first.
        for state in [RunActivityState.pausing, .stopping, .waitingForHandoff, .waitingForMemory] {
            XCTAssertEqual(RunMarkPolicy.behaviour(for: state), .waiting, "\(state)")
            XCTAssertEqual(RunMarkPolicy.mark(for: state), .waiting, "\(state)")
            XCTAssertFalse(RunMarkPolicy.mark(for: state).isActive, "\(state) is not blue")
            XCTAssertEqual(PlanListPolicy.current(RunMarkPolicy.mark(for: state)), .current(.dot, .neutral), "\(state)")
            let line = try XCTUnwrap(PlanProgressLinePolicy.model(tasks: [.init(title: "Build", status: .running)],
                mark: RunMarkPolicy.mark(for: state)))
            XCTAssertEqual(line.tone, .idle, "\(state)")
        }
        // The model writes: the answer, a tool call, a file.
        let writing: [RunActivityState] = [
            .composing, .preparingToolCall, .editingFiles(nil), .editingFiles(3),
            .preparingTool("write_file"), .preparingTool("search_code"),
        ]
        for state in writing { XCTAssertEqual(RunMarkPolicy.behaviour(for: state), .writing, "\(state)") }
        // A tool is running and the model waits for it.
        let tools: [RunActivityState] = [
            .runningTerminal, .runningTool("read_file", target: "A.swift"), .runningTool("write_file", target: "A.swift"),
            .runningTool("run_project_command", action: .build), .runningTool("run_project_command", action: .test),
            .runningTool("launch_app", target: "Calculator"), .runningTool("computer_click"),
            .runningTool("mcp__server__tool"),
        ]
        for state in tools { XCTAssertEqual(RunMarkPolicy.behaviour(for: state), .waitingForTool, "\(state)") }
        XCTAssertEqual(RunMarkPolicy.behaviour(for: .waitingForApproval), .waitingForYou)
        XCTAssertEqual(RunMarkPolicy.behaviour(for: .waitingForAnswer), .waitingForYou)
        XCTAssertEqual(RunMarkPolicy.behaviour(for: .waitingForMemory), .waiting)
        XCTAssertEqual(RunMarkPolicy.modelBackedTools, ["delegate_task", "consult_council"])
    }

    /// The run's own states for winding down and for preparing files say what
    /// they said as free text, in every language.
    func testPausingStoppingHandOffAndFileStatesKeepTheirWords() {
        let words: [(RunActivityState, String)] = [
            (.pausing, "Pausing safely…"), (.stopping, "Stopping safely…"),
            (.waitingForHandoff, "Waiting for the next tool boundary…"),
            (.preparingFiles(.attachments), "Preparing attached files…"),
            (.preparingFiles(.videoFrames), "Preparing video frames…"),
            (.preparingFiles(.indexing(42)), "Indexing 42 files…"),
        ]
        for (state, english) in words {
            XCTAssertEqual(state.label, english)
            XCTAssertFalse(state.displayLabel.isEmpty)
            XCTAssertFalse(state.observesGenerationProgress, "\(state)")
            XCTAssertFalse(state.isExecutingTool, "\(state)")
        }
        // While the run winds down, the run line's clock counts the wait, not "writing".
        for state in [RunActivityState.pausing, .stopping, .waitingForHandoff] {
            XCTAssertTrue(state.isWindingDown)
            XCTAssertEqual(AgentProgressLinePolicy.phase(activity: state, stream: nil), .waiting, "\(state)")
        }
        XCTAssertFalse(RunActivityState.reasoning.isWindingDown)
        XCTAssertFalse(RunActivityState.preparingFiles(.attachments).isWindingDown)
        XCTAssertEqual(RunActivityState.pausing.displayLabel, String(localized: "Pausing safely…"))
        XCTAssertEqual(RunActivityState.preparingFiles(.indexing(42)).displayLabel, String(localized: "Indexing \(42) files…"))
    }

    func testEveryActivityStateHasItsVoiceOverMark() {
        let working: [RunActivityState] = [
            .text("Working…"), .reasoning, .composing, .preparingNextStep, .preparingToolCall, .editingFiles(nil),
            .readingContext(tokens: 211, etaSeconds: nil), .preparingTool("write_file"),
            .preparingCouncil, .council(.expert), .runningTool(SubagentToolProvider.toolName),
        ]
        for state in working { XCTAssertEqual(RunMarkPolicy.mark(for: state), .working, "\(state)") }
        XCTAssertEqual(RunMarkPolicy.mark(for: .runningTerminal), .waitingForTool)
        XCTAssertEqual(RunMarkPolicy.mark(for: .runningTool("read_file")), .waitingForTool)
        XCTAssertEqual(RunMarkPolicy.mark(for: .waitingForApproval), .waitingForUser)
        XCTAssertEqual(RunMarkPolicy.mark(for: .waitingForAnswer), .waitingForUser)
        XCTAssertEqual(RunMarkPolicy.mark(for: .waitingForMemory), .waiting)
        // Each behaviour has one name; reading, thinking and writing are all "Working".
        XCTAssertEqual(EyeBehaviour.allCases.map { RunMarkPolicy.mark(for: $0) },
            [.paused, .waiting, .working, .working, .working, .waitingForTool, .waitingForUser, .done, .failed])
    }

    func testEverySavedStatusHasItsMarkAndALiveStatusHasNone() {
        XCTAssertEqual(RunMarkPolicy.mark(forSaved: .completed, isCritical: false), .done)
        XCTAssertEqual(RunMarkPolicy.mark(forSaved: .cancelled, isCritical: false), .stopped)
        for critical in [false, true] {
            XCTAssertEqual(RunMarkPolicy.mark(forSaved: .failed, isCritical: critical), .failed)
            XCTAssertEqual(RunMarkPolicy.mark(forSaved: .incomplete, isCritical: critical), .failed)
        }
        // A pause that needs attention (context limit, not enough memory, a failed operation)
        // waits for the user's Resume or Compact & Continue: a ring, never the red error.
        for status in [AgentRunStatus.pausedByUser, .pausedResumable, .pausedForContext, .interruptedByShutdown] {
            XCTAssertEqual(RunMarkPolicy.mark(forSaved: status, isCritical: false), .paused, status.rawValue)
            XCTAssertEqual(RunMarkPolicy.mark(forSaved: status, isCritical: true), .waitingForUser, status.rawValue)
            for loaded in [false, true] {
                XCTAssertEqual(RunMarkPolicy.behaviour(forSaved: .waitingForUser, isModelLoaded: loaded), .waitingForYou)
            }
        }
        for status in [AgentRunStatus.queued, .running, .compacting, .recovering, .retryBackoff, .waitingForApproval] {
            XCTAssertNil(RunMarkPolicy.mark(forSaved: status, isCritical: false), status.rawValue)
        }
    }

    func testARestingRunHasAnOpenEyeWhileItsModelIsLoadedAndAClosedOneOtherwise() {
        for mark in [RunMark.paused, .stopped, .waiting] {
            XCTAssertEqual(RunMarkPolicy.behaviour(forSaved: mark, isModelLoaded: true), .waiting, mark.rawValue)
            XCTAssertEqual(RunMarkPolicy.behaviour(forSaved: mark, isModelLoaded: false), .asleep, mark.rawValue)
        }
        for loaded in [false, true] {
            XCTAssertEqual(RunMarkPolicy.behaviour(forSaved: .done, isModelLoaded: loaded), .done)
            XCTAssertEqual(RunMarkPolicy.behaviour(forSaved: .failed, isModelLoaded: loaded), .error)
        }
    }

    func testBlueBelongsToARunThatIsGoingOnAndRedToAnErrorStop() {
        XCTAssertEqual(RunMark.allCases.filter { $0.tone == .live }, [.working, .waitingForTool, .waitingForUser])
        XCTAssertEqual(RunMark.allCases.filter { $0.tone == .error }, [.failed])
        XCTAssertEqual(RunMark.allCases.filter { $0.tone == .neutral }, [.waiting, .paused, .done, .stopped])
        XCTAssertEqual(RunMark.allCases.filter(\.isActive), RunMark.allCases.filter { $0.tone == .live })
        // The eye: a filled blue pupil while the model reads, thinks or writes; a blue
        // ring while the run waits for a tool or the user; grey when idle; red for an error.
        XCTAssertEqual(EyeBehaviour.allCases, [.asleep, .waiting, .reading, .thinking, .writing,
            .waitingForTool, .waitingForYou, .done, .error])
        XCTAssertEqual(EyeBehaviour.allCases.filter { $0.tone == .live },
            [.reading, .thinking, .writing, .waitingForTool, .waitingForYou])
        XCTAssertEqual(EyeBehaviour.allCases.filter { $0.tone == .live && $0.pupil == .filled }, [.reading, .thinking, .writing])
        XCTAssertEqual(EyeBehaviour.allCases.filter { $0.pupil == .ring }, [.waitingForTool, .waitingForYou])
        XCTAssertEqual(EyeBehaviour.allCases.filter { $0.pupil == .none }, [.asleep, .done])
        XCTAssertEqual(EyeBehaviour.allCases.filter { $0.tone == .neutral }, [.asleep, .waiting, .done])
        XCTAssertEqual(EyeBehaviour.allCases.filter { $0.tone == .error }, [.error])
        // Every behaviour's colour is the colour of its state in words.
        for behaviour in EyeBehaviour.allCases {
            XCTAssertEqual(behaviour.tone, RunMarkPolicy.mark(for: behaviour).tone, behaviour.rawValue)
        }
        XCTAssertEqual(EyeBehaviour.allCases.filter(\.hasContinuousMotion),
            [.reading, .thinking, .writing, .waitingForTool, .waitingForYou])
        XCTAssertEqual(EyeBehaviour.allCases.filter(\.canBlink),
            [.waiting, .reading, .thinking, .writing, .waitingForTool, .waitingForYou])
    }

    func testEveryMarkHasItsVoiceOverName() {
        XCTAssertEqual(RunMark.working.accessibilityLabel, String(localized: "Working"))
        XCTAssertEqual(RunMark.waitingForTool.accessibilityLabel, String(localized: "Waiting for a tool"))
        XCTAssertEqual(RunMark.waitingForUser.accessibilityLabel, String(localized: "Waiting for you"))
        XCTAssertEqual(RunMark.waiting.accessibilityLabel, String(localized: "Waiting"))
        XCTAssertEqual(RunMark.paused.accessibilityLabel, String(localized: "Paused"))
        XCTAssertEqual(RunMark.done.accessibilityLabel, String(localized: "Done"))
        XCTAssertEqual(RunMark.stopped.accessibilityLabel, String(localized: "Stopped"))
        XCTAssertEqual(RunMark.failed.accessibilityLabel, String(localized: "Stopped"))
        for mark in RunMark.allCases { XCTAssertFalse(mark.accessibilityLabel.isEmpty) }
    }

    func testEyeAnimationSettingAndReduceMotion() {
        XCTAssertEqual(EyeAnimation.preferenceKey, "eyeAnimation")
        XCTAssertEqual(EyeAnimation.allCases, [.lively, .calm, .off])
        XCTAssertEqual(EyeAnimation.stored(nil), .lively, "Lively is the default")
        XCTAssertEqual(EyeAnimation.stored(""), .lively)
        XCTAssertEqual(EyeAnimation.stored("future"), .lively)
        for animation in EyeAnimation.allCases {
            XCTAssertEqual(EyeAnimation.stored(animation.rawValue), animation)
            XCTAssertEqual(animation.effective(reduceMotion: false), animation)
            XCTAssertFalse(animation.title.isEmpty)
        }
        // The system's Reduce Motion allows Calm at most.
        XCTAssertEqual(EyeAnimation.lively.effective(reduceMotion: true), .calm)
        XCTAssertEqual(EyeAnimation.calm.effective(reduceMotion: true), .calm)
        XCTAssertEqual(EyeAnimation.off.effective(reduceMotion: true), .off)
        XCTAssertEqual(EyeAnimation.lively.title, String(localized: "Lively"))
        XCTAssertEqual(EyeAnimation.calm.title, String(localized: "Calm"))
        XCTAssertEqual(EyeAnimation.off.title, String(localized: "Off"))
    }

    func testTheRunLineStatesTheActionWithoutItsEllipsis() {
        XCTAssertEqual(RunMarkPolicy.actionText("Reasoning…"), "Reasoning")
        XCTAssertEqual(RunMarkPolicy.actionText("Running swift build..."), "Running swift build")
        XCTAssertEqual(RunMarkPolicy.actionText("  Writing App.swift… "), "Writing App.swift")
        XCTAssertEqual(RunMarkPolicy.actionText("Reading 211 new tokens of 9,000 (~0:12)…"),
            "Reading 211 new tokens of 9,000 (~0:12)")
        XCTAssertEqual(RunMarkPolicy.actionText("Council 2/3 · Critic"), "Council 2/3 · Critic")
        XCTAssertEqual(RunMarkPolicy.actionText("…"), "…", "A text that is only an ellipsis is left as it is")
    }

    func testTheClockShowsMinutesAndSecondsOfThePhase() {
        XCTAssertEqual(AgentProgressLinePolicy.clock(0), "0:00")
        XCTAssertEqual(AgentProgressLinePolicy.clock(61), "1:01")
        XCTAssertEqual(AgentProgressLinePolicy.clock(59.9), "0:59")
        XCTAssertEqual(AgentProgressLinePolicy.clock(725), "12:05")
        XCTAssertEqual(AgentProgressLinePolicy.clock(-3), "0:00")
        XCTAssertEqual(AgentProgressLinePolicy.clock(.infinity), "0:00")
        XCTAssertEqual(AgentProgressLinePolicy.clock(.nan), "0:00")
    }

    func testTheModelStateIsACircleInTheSameColours() {
        XCTAssertEqual(ModelStateMark.resolve(isLoading: false, isSelectedModelLoaded: false, isGenerating: false), .cold)
        XCTAssertEqual(ModelStateMark.resolve(isLoading: false, isSelectedModelLoaded: false, isGenerating: true), .cold)
        XCTAssertEqual(ModelStateMark.resolve(isLoading: true, isSelectedModelLoaded: false, isGenerating: false), .loading)
        XCTAssertEqual(ModelStateMark.resolve(isLoading: true, isSelectedModelLoaded: true, isGenerating: true), .loading)
        XCTAssertEqual(ModelStateMark.resolve(isLoading: false, isSelectedModelLoaded: true, isGenerating: false), .warm)
        XCTAssertEqual(ModelStateMark.resolve(isLoading: false, isSelectedModelLoaded: true, isGenerating: true), .busy)
        // Hollow grey circle = Cold, blue ring = Warm, filled blue dot = Busy.
        XCTAssertEqual(ModelStateMark.cold.glyph, .hollow); XCTAssertEqual(ModelStateMark.cold.tone, .neutral)
        XCTAssertEqual(ModelStateMark.loading.glyph, .hollow); XCTAssertEqual(ModelStateMark.loading.tone, .neutral)
        XCTAssertEqual(ModelStateMark.warm.glyph, .ring); XCTAssertEqual(ModelStateMark.warm.tone, .live)
        XCTAssertEqual(ModelStateMark.busy.glyph, .dot); XCTAssertEqual(ModelStateMark.busy.tone, .live)
        XCTAssertEqual(ModelStateMark.cold.label, String(localized: "Cold"))
        XCTAssertEqual(ModelStateMark.loading.label, String(localized: "Loading"))
        XCTAssertEqual(ModelStateMark.warm.label, String(localized: "Warm"))
        XCTAssertEqual(ModelStateMark.busy.label, String(localized: "Busy"))
    }

    func testAFailedRunLineSaysTheFirstLineOfItsError() {
        XCTAssertEqual(ComposerRunLinePolicy.firstLine("The build failed twice\nerror: missing return"), "The build failed twice")
        XCTAssertEqual(ComposerRunLinePolicy.firstLine("\n\n  Out of memory  \nmore"), "Out of memory")
        XCTAssertNil(ComposerRunLinePolicy.firstLine(nil))
        XCTAssertNil(ComposerRunLinePolicy.firstLine(" \n "))
    }
}

/// The share of plan steps done, as a line on the composer's top edge.
final class N30PlanProgressTests: XCTestCase {
    private func tasks(done: Int, of total: Int, current: Bool = true) -> [AgentRuntime.TaskItem] {
        (0..<total).map { index in
            .init(title: "Step \(index + 1)",
                  status: index < done ? .done : (current && index == done ? .running : .pending))
        }
    }

    func testNoPlanNoLine() {
        for mark in [RunMark?.none, .working, .paused, .done, .failed] {
            XCTAssertNil(PlanProgressLinePolicy.model(tasks: [], mark: mark))
        }
    }

    func testFractionIsTheShareOfStepsDone() throws {
        let model = try XCTUnwrap(PlanProgressLinePolicy.model(tasks: tasks(done: 4, of: 12), mark: .working))
        XCTAssertEqual(model.completed, 4); XCTAssertEqual(model.total, 12)
        XCTAssertEqual(model.fraction, 1.0 / 3.0, accuracy: 0.0001)
        XCTAssertEqual(model.accessibilityLabel, String(localized: "\(4) of \(12) plan steps done"))
        XCTAssertEqual(try XCTUnwrap(PlanProgressLinePolicy.model(tasks: tasks(done: 0, of: 5), mark: .working)).fraction, 0)
        XCTAssertEqual(try XCTUnwrap(PlanProgressLinePolicy.model(tasks: tasks(done: 5, of: 5), mark: .done)).fraction, 1)
        // The current step is not done yet, and a blocked step is not done.
        var blocked = tasks(done: 2, of: 4); blocked[3].status = .blocked
        XCTAssertEqual(try XCTUnwrap(PlanProgressLinePolicy.model(tasks: blocked, mark: .working)).completed, 2)
        // A hand-made model never draws outside the line.
        XCTAssertEqual(PlanProgressLineModel(completed: 9, total: 3, tone: .active).fraction, 1)
        XCTAssertEqual(PlanProgressLineModel(completed: -2, total: 3, tone: .active).fraction, 0)
        XCTAssertEqual(PlanProgressLineModel(completed: 0, total: 0, tone: .idle).fraction, 0)
    }

    func testTheLineIsBlueWhileTheRunGoesOnGreyWhenItRestsAndRedAfterAnError() throws {
        let plan = tasks(done: 5, of: 12)
        func tone(_ mark: RunMark?) throws -> PlanProgressLineModel.Tone {
            try XCTUnwrap(PlanProgressLinePolicy.model(tasks: plan, mark: mark)).tone
        }
        for mark in [RunMark.working, .waitingForTool, .waitingForUser] {
            XCTAssertEqual(try tone(mark), .active, mark.rawValue)
        }
        for mark in [RunMark?.none, .waiting, .paused, .done, .stopped] { XCTAssertEqual(try tone(mark), .idle) }
        XCTAssertEqual(try tone(.failed), .failed)
    }
}

/// The plan is a plain list with one current step.
final class N30PlanListTests: XCTestCase {
    private func plan(_ statuses: [AgentRuntime.TaskStatus]) -> [AgentRuntime.TaskItem] {
        statuses.enumerated().map { .init(title: "Step \($0.offset + 1)", status: $0.element) }
    }

    func testDoneCurrentAndPendingStepsHaveTheirMarks() {
        let tasks = plan([.done, .done, .running, .pending, .blocked])
        XCTAssertEqual(PlanListPolicy.marks(for: tasks, runMark: .working),
            [.done, .done, .current(.dot, .live), .pending, .pending])
        // The current step mirrors the run: a ring while it waits for a tool or the user.
        for mark in [RunMark.waitingForTool, .waitingForUser] {
            XCTAssertEqual(PlanListPolicy.marks(for: tasks, runMark: mark)[2], .current(.ring, .live))
        }
        // Nothing is blue when the model is not working.
        for mark in [RunMark?.none, .waiting, .paused, .done, .stopped] {
            XCTAssertEqual(PlanListPolicy.marks(for: tasks, runMark: mark)[2], .current(.dot, .neutral))
        }
        XCTAssertEqual(PlanListPolicy.marks(for: tasks, runMark: .failed)[2], .current(.dot, .error))
        XCTAssertTrue(PlanListPolicy.marks(for: [], runMark: .working).isEmpty)
    }

    func testAPlanSavedWithSeveralCurrentStepsShowsOne() {
        let marks = PlanListPolicy.marks(for: plan([.done, .running, .running, .pending, .running]), runMark: .working)
        XCTAssertEqual(marks, [.done, .current(.dot, .live), .pending, .pending, .pending])
    }

    func testAnOpenPlanShowsTheStepsAroundTheCurrentOne() {
        func window(_ statuses: [AgentRuntime.TaskStatus]) -> Range<Int> { PlanListPolicy.window(for: plan(statuses)) }
        XCTAssertEqual(PlanListPolicy.windowSize, 5)
        // A short plan is shown whole.
        XCTAssertEqual(window([.done, .running, .pending]), 0..<3)
        XCTAssertEqual(window(Array(repeating: .pending, count: 5)), 0..<5)
        XCTAssertEqual(window([]), 0..<0)
        // Twelve steps, the fifth is current: two before it and two after.
        var statuses = Array(repeating: AgentRuntime.TaskStatus.done, count: 4) + [.running]
            + Array(repeating: .pending, count: 7)
        XCTAssertEqual(window(statuses), 2..<7)
        // At either end the window moves inwards and keeps its size.
        statuses = [.running] + Array(repeating: .pending, count: 11)
        XCTAssertEqual(window(statuses), 0..<5)
        statuses = Array(repeating: .done, count: 11) + [.running]
        XCTAssertEqual(window(statuses), 7..<12)
        // No current step: the first step that is not done; all done: the last steps.
        statuses = Array(repeating: .done, count: 6) + Array(repeating: .pending, count: 6)
        XCTAssertEqual(window(statuses), 4..<9)
        XCTAssertEqual(window(Array(repeating: .done, count: 12)), 7..<12)
        // The current step is always inside the window.
        for current in 0..<18 {
            let long = (0..<18).map { $0 < current ? AgentRuntime.TaskStatus.done : $0 == current ? .running : .pending }
            let range = window(long)
            XCTAssertEqual(range.count, 5); XCTAssertTrue(range.contains(current), "\(current)")
        }
    }

    func testTheHeaderSaysHowManyStepsAreDoneLikeTheProgressLine() throws {
        let tasks = plan([.done, .done, .done, .running, .pending, .pending])
        let running = AgentPlanChecklistProgress(tasks: tasks)
        XCTAssertEqual(running.position.done, 3); XCTAssertEqual(running.position.total, 6)
        XCTAssertEqual(running.positionText(format: "%d of %d"), "3 of 6")
        XCTAssertEqual(running.current?.title, "Step 4")
        let line = try XCTUnwrap(PlanProgressLinePolicy.model(tasks: tasks, mark: .working))
        XCTAssertEqual(line.completed, running.position.done); XCTAssertEqual(line.total, running.position.total)
        let resting = AgentPlanChecklistProgress(tasks: plan([.done, .done, .pending]))
        XCTAssertEqual(resting.positionText(format: "%d of %d"), "2 of 3")
        XCTAssertNil(resting.current)
        XCTAssertEqual(AgentPlanChecklistProgress(tasks: plan([.done, .done])).positionText(format: "%d of %d"), "2 of 2")
        XCTAssertEqual(AgentPlanChecklistProgress(tasks: plan([.running, .pending])).positionText(format: "%d of %d"), "0 of 2")
        // Which step is current stays in words, for the tooltip and VoiceOver.
        XCTAssertEqual(running.label(stepFormat: "Step %d of %d", doneFormat: "%d of %d done"), "Step 4 of 6")
        XCTAssertEqual(resting.label(stepFormat: "Step %d of %d", doneFormat: "%d of %d done"), "2 of 3 done")
    }
}

/// The palette is stated once and reads on the surfaces it sits on.
final class N30PaletteTests: XCTestCase {
    private func components(_ color: NSColor, _ name: NSAppearance.Name) throws -> [Double] {
        let appearance = try XCTUnwrap(NSAppearance(named: name))
        var values: [Double]?
        appearance.performAsCurrentDrawingAppearance {
            if let resolved = color.usingColorSpace(.sRGB) {
                values = [resolved.redComponent, resolved.greenComponent, resolved.blueComponent].map { Double($0) }
            }
        }
        return try XCTUnwrap(values)
    }

    private func hex(_ color: NSColor, _ name: NSAppearance.Name) throws -> UInt32 {
        try components(color, name).reduce(UInt32(0)) { ($0 << 8) | UInt32(($1 * 255).rounded()) }
    }

    private func luminance(_ color: NSColor, _ name: NSAppearance.Name) throws -> Double {
        let linear = try components(color, name).map { $0 <= 0.04045 ? $0 / 12.92 : pow(($0 + 0.055) / 1.055, 2.4) }
        return linear[0] * 0.2126 + linear[1] * 0.7152 + linear[2] * 0.0722
    }

    private func contrast(_ foreground: NSColor, _ background: NSColor, _ name: NSAppearance.Name) throws -> Double {
        let first = try luminance(foreground, name), second = try luminance(background, name)
        return (max(first, second) + 0.05) / (min(first, second) + 0.05)
    }

    private var surfaces: [(String, NSColor)] {
        [("window", NSColor(LLMiniUI.canvas)), ("sidebar", NSColor(LLMiniUI.sidebar)), ("raised", NSColor(LLMiniUI.raised))]
    }

    func testNamedColoursAreTheApprovedValuesInBothAppearances() throws {
        let expected: [(String, NSColor, UInt32, UInt32)] = [
            ("window", NSColor(LLMiniUI.canvas), 0xFAF9F6, 0x191918),
            ("sidebar", NSColor(LLMiniUI.sidebar), 0xF3F2EE, 0x1D1D1C),
            ("raised", NSColor(LLMiniUI.raised), 0xFFFFFF, 0x242423),
            ("hairline", LLMiniUI.Native.line, 0xE4E2DB, 0x31312F),
            ("text", LLMiniUI.Native.ink, 0x1C1B19, 0xEDECE8),
            ("secondary", LLMiniUI.Native.inkMuted, 0x55534D, 0xAEACA5),
            ("muted", LLMiniUI.Native.inkQuiet, 0x6A6861, 0x93918A),
            // The approved blue of the app icon: #74AEF5 on dark, #2A6FD6 on light.
            ("live", LLMiniUI.Native.live, 0x2A6FD6, 0x74AEF5),
            ("error", LLMiniUI.Native.danger, 0xB3372B, 0xF0857A),
            ("added", LLMiniUI.Native.diffAdded, 0x1A6F37, 0x7BD396),
        ]
        for (name, color, light, dark) in expected {
            XCTAssertEqual(try hex(color, .aqua), light, name + " light")
            XCTAssertEqual(try hex(color, .darkAqua), dark, name + " dark")
        }
    }

    func testEachSwiftUITokenIsItsNativeColour() throws {
        let pairs: [(String, Color, NSColor)] = [
            ("ink", LLMiniUI.ink, LLMiniUI.Native.ink), ("inkMuted", LLMiniUI.inkMuted, LLMiniUI.Native.inkMuted),
            ("inkQuiet", LLMiniUI.inkQuiet, LLMiniUI.Native.inkQuiet), ("live", LLMiniUI.live, LLMiniUI.Native.live),
            ("liveStrong", LLMiniUI.liveStrong, LLMiniUI.Native.liveStrong), ("line", LLMiniUI.line, LLMiniUI.Native.line),
            ("danger", LLMiniUI.danger, LLMiniUI.Native.danger), ("diffAdded", LLMiniUI.diffAdded, LLMiniUI.Native.diffAdded),
            ("diffRemoved", LLMiniUI.diffRemoved, LLMiniUI.Native.diffRemoved),
            ("textMuted", LLMiniUI.textMuted, LLMiniUI.Native.inkQuiet),
        ]
        for (name, token, native) in pairs {
            for appearance in [NSAppearance.Name.aqua, .darkAqua] {
                XCTAssertEqual(try hex(NSColor(token), appearance), try hex(native, appearance), name)
            }
        }
    }

    func testTextReadsAtFourAndAHalfToOneOnTheWindowTheSidebarAndARaisedSurface() throws {
        let text: [(String, NSColor)] = [("text", LLMiniUI.Native.ink), ("secondary", LLMiniUI.Native.inkMuted),
            ("muted", LLMiniUI.Native.inkQuiet), ("error", LLMiniUI.Native.danger), ("added", LLMiniUI.Native.diffAdded),
            ("removed", LLMiniUI.Native.diffRemoved)]
        for appearance in [NSAppearance.Name.aqua, .darkAqua] {
            for (name, color) in text {
                for (surface, background) in surfaces {
                    XCTAssertGreaterThanOrEqual(try contrast(color, background, appearance), 4.5,
                        "\(name) on \(surface), \(appearance.rawValue)")
                }
            }
        }
    }

    func testMarksReadAtThreeToOneAndTheIncreaseContrastMarkAtFourAndAHalf() throws {
        for appearance in [NSAppearance.Name.aqua, .darkAqua] {
            for (surface, background) in surfaces {
                for increased in [false, true] {
                    for tone in [RunMark.Tone.live, .neutral, .error] {
                        let mark = RunMarkPalette.nativeColor(tone, increasedContrast: increased)
                        XCTAssertGreaterThanOrEqual(try contrast(mark, background, appearance), increased ? 4.5 : 3,
                            "\(tone) on \(surface), \(appearance.rawValue), increased \(increased)")
                    }
                    // Every part of the eye: its frame, a closed lid, a resting pupil, the blue and the red.
                    let eye = EyeColors.standard(increasedContrast: increased)
                    for (part, color) in [("frame", eye.frame), ("quiet", eye.quiet), ("idle", eye.idle),
                                          ("live", eye.live), ("error", eye.error)] {
                        XCTAssertGreaterThanOrEqual(try contrast(color, background, appearance), increased ? 4.5 : 3,
                            "eye \(part) on \(surface), \(appearance.rawValue), increased \(increased)")
                    }
                }
                // Round Send and Stop: the surface colour on the text colour.
                XCTAssertGreaterThanOrEqual(try contrast(NSColor(LLMiniUI.surfaceRaised), LLMiniUI.Native.ink, appearance), 4.5)
            }
        }
    }
}

/// Composer controls wrap; nothing is compressed or pushed out.
final class N30ComposerFlowTests: XCTestCase {
    private func item(_ width: CGFloat, height: CGFloat = 28, trailing: Bool = false) -> ComposerFlowLayout.Item {
        .init(size: CGSize(width: width, height: height), isTrailing: trailing)
    }
    private func arrange(_ items: [ComposerFlowLayout.Item], _ width: CGFloat) -> ComposerFlowLayout.Arrangement {
        ComposerFlowLayout.arrange(items, width: width, spacing: 12, rowSpacing: 2)
    }
    /// + · Agent · Full access · project · Medium ‖ context · model · Stop
    private var composer: [ComposerFlowLayout.Item] {
        [item(28), item(45), item(95), item(120), item(55),
         item(85, trailing: true), item(170, trailing: true), item(30, height: 30, trailing: true)]
    }

    func testAWideRowPutsContextModelAndSendAtTheTrailingEdge() {
        let result = arrange([item(40), item(60), item(80, trailing: true), item(30, trailing: true)], 400)
        XCTAssertEqual(result.rows, 1); XCTAssertEqual(result.height, 28)
        XCTAssertEqual(result.frames.map(\.minX), [0, 52, 278, 370])
        XCTAssertEqual(result.frames[3].maxX, 400)
        // Without a trailing control everything stays at the leading edge.
        XCTAssertEqual(arrange([item(40), item(60)], 400).frames.map(\.minX), [0, 52])
    }

    func testANarrowRowWrapsAndKeepsEveryControlWholeAndInOrder() {
        for width: CGFloat in [200, 276, 308, 420, 560, 728, 900] {
            let result = arrange(composer, width)
            for (index, frame) in result.frames.enumerated() {
                XCTAssertGreaterThanOrEqual(frame.minX, 0, "\(width) #\(index)")
                XCTAssertLessThanOrEqual(frame.maxX, width + 0.5, "\(width) #\(index)")
                XCTAssertEqual(frame.width, composer[index].size.width, "\(width) #\(index) keeps its own width")
            }
            for (previous, next) in zip(result.frames, result.frames.dropFirst()) {
                let sameRow = abs(previous.midY - next.midY) < 1
                if sameRow { XCTAssertGreaterThanOrEqual(next.minX, previous.maxX + 12 - 0.5, "\(width)") }
                else { XCTAssertGreaterThan(next.minY, previous.minY, "\(width): order is kept across rows") }
            }
            XCTAssertEqual(result.frames.last?.maxX ?? 0, width, accuracy: 0.5, "\(width): Send stays at the trailing edge")
        }
        XCTAssertEqual(arrange(composer, 900).rows, 1)
        XCTAssertGreaterThan(arrange(composer, 420).rows, 1)
        XCTAssertGreaterThan(arrange(composer, 276).rows, arrange(composer, 420).rows - 1)
        XCTAssertEqual(arrange(composer, 900).height, 30)
    }

    func testAControlWiderThanTheRowIsGivenTheRowAndAbsentControlsTakeNoRoom() {
        let wide = arrange([item(40), item(500), item(30, trailing: true)], 300)
        XCTAssertEqual(wide.rows, 3)
        XCTAssertEqual(wide.frames[1], CGRect(x: 0, y: 30, width: 300, height: 28))
        XCTAssertEqual(wide.frames[2].maxX, 300)
        let absent = arrange([item(40), item(0), .init(size: .zero), item(60)], 400)
        XCTAssertEqual(absent.rows, 1)
        XCTAssertEqual(absent.frames[3].minX, 52, "A control that is not there leaves no gap")
        XCTAssertEqual(arrange([], 400).height, 0)
        XCTAssertEqual(arrange([item(40)], 0).frames[0].width, 0)
    }
}

/// The columns right of the sidebar never add up to more than the window gives them.
final class N30WorkspaceColumnsTests: XCTestCase {
    private func widths(_ total: CGFloat, preview: Bool, inspector: Bool, inspectorMinimum: CGFloat = 300,
                        chat: CGFloat? = nil, inspectorWidth: CGFloat? = nil) -> WorkspaceColumnWidths {
        WorkspaceColumnsPolicy.widths(total: total, showsPreview: preview, showsInspector: inspector,
            inspectorMinimum: inspectorMinimum, inspectorIdeal: inspectorMinimum == 220 ? 280 : 300,
            chatWidth: chat, inspectorWidth: inspectorWidth)
    }

    func testTheConversationAloneTakesExactlyTheWidthThatIsLeft() {
        // 585 pt window, 232 pt sidebar: 353 pt, however wide the columns were before.
        for total: CGFloat in [0, 340, 353, 560, 641, 873, 1_200] {
            XCTAssertEqual(widths(total, preview: false, inspector: false), .init(chat: total))
            XCTAssertEqual(widths(total, preview: false, inspector: false, chat: 641, inspectorWidth: 300), .init(chat: total))
        }
        XCTAssertEqual(widths(-20, preview: false, inspector: false).chat, 0)
    }

    func testColumnsAndDividersAlwaysAddUpToTheAvailableWidth() {
        let dragged: [(CGFloat?, CGFloat?)] = [(nil, nil), (100, 50), (5_000, 5_000), (500, 320), (0, 0)]
        for total: CGFloat in [2, 200, 340, 353, 560, 641, 700, 873, 1_200, 2_400] {
            for preview in [false, true] {
                for inspector in [false, true] {
                    for inspectorMinimum: CGFloat in [220, 300] {
                        for (chat, inspectorWidth) in dragged {
                            let result = widths(total, preview: preview, inspector: inspector,
                                inspectorMinimum: inspectorMinimum, chat: chat, inspectorWidth: inspectorWidth)
                            let dividers = CGFloat((preview ? 1 : 0) + (inspector ? 1 : 0)) * WorkspaceColumnsPolicy.dividerWidth
                            let name = "\(total) preview \(preview) inspector \(inspector) dragged \(String(describing: chat))"
                            XCTAssertEqual(result.chat + result.preview + result.inspector + dividers, total, accuracy: 0.001, name)
                            for width in [result.chat, result.preview, result.inspector] { XCTAssertGreaterThanOrEqual(width, 0, name) }
                            if !preview { XCTAssertEqual(result.preview, 0, name) }
                            if !inspector { XCTAssertEqual(result.inspector, 0, name) }
                        }
                    }
                }
            }
        }
    }

    func testEveryColumnKeepsItsMinimumWhenThereIsRoom() {
        let chatMinimum = ConversationPaneWidthPolicy.chatPaneMinimumWidth
        let previewMinimum = ConversationPaneWidthPolicy.previewMinimumWidth
        for (chat, inspectorWidth) in [(nil, nil), (100, 50), (5_000, 5_000)] as [(CGFloat?, CGFloat?)] {
            let all = widths(1_200, preview: true, inspector: true, chat: chat, inspectorWidth: inspectorWidth)
            XCTAssertGreaterThanOrEqual(all.chat, chatMinimum); XCTAssertGreaterThanOrEqual(all.preview, previewMinimum)
            XCTAssertGreaterThanOrEqual(all.inspector, 300)
            let withPreview = widths(700, preview: true, inspector: false, chat: chat)
            XCTAssertGreaterThanOrEqual(withPreview.chat, chatMinimum); XCTAssertGreaterThanOrEqual(withPreview.preview, previewMinimum)
            let withInspector = widths(700, preview: false, inspector: true, inspectorWidth: inspectorWidth)
            XCTAssertGreaterThanOrEqual(withInspector.chat, chatMinimum); XCTAssertGreaterThanOrEqual(withInspector.inspector, 300)
        }
    }

    func testStartingProportionsAreTheOnesTheSplitViewHad() {
        // Conversation and document: 58 % for the conversation.
        let document = widths(1_200, preview: true, inspector: false)
        XCTAssertEqual(document.chat, 696, accuracy: 0.001); XCTAssertEqual(document.preview, 503, accuracy: 0.001)
        // With the inspector: 42 % conversation, 20 % inspector, the rest for the document.
        let all = widths(1_600, preview: true, inspector: true)
        XCTAssertEqual(all.chat, 672, accuracy: 0.001); XCTAssertEqual(all.inspector, 320, accuracy: 0.001)
        XCTAssertEqual(all.preview, 606, accuracy: 0.001)
        // The inspector alone opens at its ideal width.
        let inspector = widths(900, preview: false, inspector: true)
        XCTAssertEqual(inspector.inspector, 300); XCTAssertEqual(inspector.chat, 599)
        XCTAssertEqual(widths(900, preview: false, inspector: true, inspectorMinimum: 220).inspector, 280)
        // A dragged width is kept inside the minimums.
        XCTAssertEqual(widths(1_200, preview: true, inspector: false, chat: 100).chat, 340)
        XCTAssertEqual(widths(1_200, preview: true, inspector: false, chat: 5_000).chat, 1_199 - 260)
        XCTAssertEqual(widths(900, preview: false, inspector: true, inspectorWidth: 5_000).inspector, 899 - 340)
    }
}

/// The app's own accessibility tree, read inside the test host the way
/// VoiceOver would have it built. Nothing leaves this process.
@MainActor
enum N30Accessibility {
    struct Element {
        let identifier: String
        let label: String?
        let value: String?
    }

    private static let flags = ["AXManualAccessibility", "AXEnhancedUserInterface"]

    private static func flag(_ name: String) -> Bool {
        NSApp.perform(NSSelectorFromString("accessibilityAttributeValue:"), with: name)?
            .takeUnretainedValue() as? Bool ?? false
    }

    private static func setFlag(_ name: String, _ value: Bool) {
        let selector = NSSelectorFromString("accessibilitySetValue:forAttribute:")
        guard let implementation = NSApp.method(for: selector) else { return }
        typealias Setter = @convention(c) (AnyObject, Selector, AnyObject, AnyObject) -> Void
        unsafeBitCast(implementation, to: Setter.self)(NSApp, selector, NSNumber(value: value), name as NSString)
    }

    /// Builds SwiftUI's accessibility elements for the duration of `body`.
    static func withTree<T>(_ body: () async throws -> T) async rethrows -> T {
        if !NSRunningApplication.current.isFinishedLaunching { NSApp.finishLaunching() }
        let previous = flags.map(flag)
        flags.forEach { setFlag($0, true) }
        defer { for (name, value) in zip(flags, previous) { setFlag(name, value) } }
        return try await body()
    }

    private static func string(_ object: NSObject, _ selector: String) -> String? {
        let selector = NSSelectorFromString(selector)
        guard object.responds(to: selector) else { return nil }
        return object.perform(selector)?.takeUnretainedValue() as? String
    }

    /// Every element under `root` that has an accessibility identifier.
    static func elements(in root: NSView) -> [Element] {
        var pending: [Any] = [root], seen = Set<ObjectIdentifier>(), result: [Element] = [], visited = 0
        while !pending.isEmpty, visited < 20_000 {
            guard let object = pending.removeLast() as? NSObject,
                  seen.insert(ObjectIdentifier(object)).inserted else { continue }
            visited += 1
            let element = object as? NSAccessibilityProtocol
            if let identifier = element?.accessibilityIdentifier() ?? string(object, "accessibilityIdentifier"),
               !identifier.isEmpty {
                result.append(Element(identifier: identifier,
                    label: element?.accessibilityLabel() ?? string(object, "accessibilityLabel"),
                    value: element?.accessibilityValue() as? String))
            }
            let children: [Any]
            if let element { children = element.accessibilityChildren() ?? [] }
            else {
                let selector = NSSelectorFromString("accessibilityChildren")
                children = object.responds(to: selector)
                    ? object.perform(selector)?.takeUnretainedValue() as? [Any] ?? [] : []
            }
            pending += children
            if let view = object as? NSView { pending += view.subviews }
        }
        return result
    }

    static func identifiers(in root: NSView) -> Set<String> { Set(elements(in: root).map(\.identifier)) }
}

/// A window kept away from the screen that still counts as visible, so
/// marks and live labels behave as they do in a window the user can see.
final class N30OffscreenWindow: NSWindow {
    /// What the window says about itself; a hidden window says it is not visible.
    var reportsVisible = true {
        didSet {
            NotificationCenter.default.post(name: NSWindow.didChangeOcclusionStateNotification, object: self)
        }
    }
    override var occlusionState: NSWindow.OcclusionState { reportsVisible ? [.visible] : [] }
    override var isMiniaturized: Bool { false }

    @MainActor
    static func make(width: CGFloat, height: CGFloat, dark: Bool = true) -> N30OffscreenWindow {
        let window = N30OffscreenWindow(contentRect: .init(x: -4000, y: -4000, width: width, height: height),
            styleMask: [.borderless], backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false
        window.appearance = NSAppearance(named: dark ? .darkAqua : .aqua)
        return window
    }
}

/// Every control of the old status box and of the composer is still
/// there, under the same accessibility identifier wherever it had one.
final class N30NothingLostTests: XCTestCase {
    @MainActor
    private func mounted<V: View>(_ view: V, width: CGFloat, height: CGFloat,
                                  _ body: (NSView) async throws -> Void) async throws {
        let host = NSHostingView(rootView: AnyView(view.frame(width: width, height: height, alignment: .topLeading)
            .background(LLMiniUI.surfaceBase)))
        let window = N30OffscreenWindow.make(width: width, height: height)
        window.contentView = host
        host.frame = CGRect(x: 0, y: 0, width: width, height: height)
        try await N30Accessibility.withTree {
            window.orderFront(nil)
            defer { window.orderOut(nil); window.contentView = nil; window.close() }
            // The preview toggle and the status text poll four times a second.
            try await Task.sleep(for: .milliseconds(600))
            host.layoutSubtreeIfNeeded()
            try await body(host)
        }
    }

    private func assertContains(_ found: Set<String>, _ expected: [String], file: StaticString = #filePath, line: UInt = #line) {
        for identifier in expected {
            XCTAssertTrue(found.contains(identifier), identifier + " is missing; found \(found.sorted())", file: file, line: line)
        }
    }

    @MainActor
    func testTheRunLineKeepsItsMarkItsClockPauseAndPreview() async throws {
        let progress = GenerationTokenProgress()
        progress.recordToken(decoded: "<tool_call><function=write_file><parameter=path>App.swift</parameter>"
            + "<parameter=content>import SwiftUI\n")
        progress.flushTargetParserForTesting()
        defer { progress.finish() }
        let line = AgentPinnedRunBar(activity: .init(state: .preparingToolCall, startedAt: .now),
            streamActivity: { progress.snapshot }, progressLineSource: { nil }, onPause: {}, onStop: {})
        try await mounted(line.padding(16), width: 560, height: 80) { host in
            let elements = N30Accessibility.elements(in: host)
            self.assertContains(Set(elements.map(\.identifier)), ["agent-pinned-run", "run.mark.working",
                "agent-progress-line", "agent-run-file-preview", "agent-run-pause"])
            XCTAssertEqual(elements.first { $0.identifier == "run.mark.working" }?.label, String(localized: "Working"))
            XCTAssertEqual(elements.first { $0.identifier == "agent-run-pause" }?.label, String(localized: "Pause"))
            // The title itself opens the live preview while a file is written: no icon.
            let preview = elements.first { $0.identifier == "agent-run-file-preview" }?.label ?? ""
            XCTAssertTrue(preview.hasSuffix(String(localized: "Show or hide the live file preview")), preview)
            XCTAssertFalse(Set(elements.map(\.identifier)).contains("agent-run-stop"),
                "Stop is the composer's one round button")
        }
        // A run without the interactive controls still says what it is doing.
        for (state, mark) in [(RunActivityState.waitingForApproval, RunMark.waitingForUser),
                              (.runningTerminal, .waitingForTool), (.waitingForMemory, .waiting), (.reasoning, .working)] {
            try await mounted(AgentPinnedRunBar(activity: .init(state: state, startedAt: .now)).padding(16),
                              width: 340, height: 80) { host in
                let elements = N30Accessibility.elements(in: host)
                let found = try XCTUnwrap(elements.first { $0.identifier == "run.mark." + mark.rawValue }, "\(state)")
                XCTAssertEqual(found.label, mark.accessibilityLabel)
                XCTAssertFalse(elements.contains { $0.identifier == "agent-run-pause" })
            }
        }
    }

    @MainActor
    func testTheComposerKeepsEveryControlWhileARunGoesOnAndWhenItRests() async throws {
        func field(generating: Bool) -> PromptField {
            let draft = ComposerDraft()
            draft.text = "Add a note for the next step."
            var field = PromptField(isGenerating: generating, isModelLoaded: true, isInputEnabled: true,
                disabledPlaceholder: "", supportsImages: true, supportsVideo: true, attachmentsEnabled: true,
                maximumPromptBytes: ChatContentPolicy.maxUserPromptBytes, queuedTurns: [],
                onSend: { _, _, _, _ in true }, onQueue: { _, _, _, _, _, _ in true },
                onRemoveQueuedTurn: { _ in }, onStop: {}, draft: draft)
            field.canSteerCurrentRun = generating
            field.contextMeter = .init(usedTokens: 10_100, contextLimit: 64_000)
            field.contextDetails = AnyView(Text(verbatim: "Runtime details"))
            field.onShowContext = {}
            field.onOpenSkills = {}
            field.onOpenRunDetails = {}
            field.leadingItems = [.init("mode", Button("Agent") {}.accessibilityIdentifier("composer.mode"))]
            field.trailingItems = [.init("model", Button("Model") {}.accessibilityIdentifier("composer.model"))]
            if generating {
                field.planProgress = .init(completed: 4, total: 12, tone: .active)
                field.runLine = AnyView(AgentPinnedRunBar(activity: .init(state: .composing, startedAt: .now),
                    progressLineSource: { nil }, onPause: {}, onStop: {}))
            }
            return field
        }
        for width: CGFloat in [308, 728] {
            try await mounted(field(generating: true).environment(RuntimeCoordinator())
                .environment(ModelLibrary(rootPaths: [], persistRootPaths: false)).padding(16),
                width: width + 32, height: 320) { host in
                let elements = N30Accessibility.elements(in: host)
                self.assertContains(Set(elements.map(\.identifier)), ["composer.planProgress", "agent-pinned-run",
                    "run.mark.working", "agent-progress-line", "agent-run-pause", "composer.add", "composer.mode",
                    "composer.contextCount", "composer.model", "composer.send", "composer.followUp", "composer.stop"])
                XCTAssertEqual(elements.first { $0.identifier == "composer.planProgress" }?.label,
                    String(localized: "\(4) of \(12) plan steps done"))
            }
            try await mounted(field(generating: false).environment(RuntimeCoordinator())
                .environment(ModelLibrary(rootPaths: [], persistRootPaths: false)).padding(16),
                width: width + 32, height: 240) { host in
                let found = N30Accessibility.identifiers(in: host)
                self.assertContains(found, ["composer.add", "composer.mode", "composer.contextCount",
                    "composer.model", "composer.send"])
                for absent in ["composer.stop", "composer.planProgress", "agent-pinned-run"] {
                    XCTAssertFalse(found.contains(absent), absent)
                }
            }
        }
    }

    @MainActor
    func testAPausedOrFinishedRunLineKeepsItsTitleAndActions() async throws {
        var resumed = 0
        let paused = ComposerRunStateLine(mark: .paused, title: "Task paused", detail: "5 of 12",
            identifier: "recovery.banner", titleIdentifier: "recovery.title") {
            Button("Resume") { resumed += 1 }
                .buttonStyle(ComposerRunActionStyle())
                .accessibilityIdentifier("recovery.action")
                .composerTrailing()
        }
        for width: CGFloat in [276, 696] {
            try await mounted(paused.padding(16), width: width + 32, height: 120) { host in
                let elements = N30Accessibility.elements(in: host)
                self.assertContains(Set(elements.map(\.identifier)),
                    ["recovery.banner", "run.mark.paused", "recovery.title", "recovery.action"])
                XCTAssertEqual(elements.first { $0.identifier == "run.mark.paused" }?.label, String(localized: "Paused"))
            }
        }
        for mark in [RunMark.done, .stopped, .failed] {
            let line = ComposerRunStateLine(mark: mark, title: mark.accessibilityLabel, detail: "12 of 12",
                identifier: "composer.runFinished") { EmptyView() }
            try await mounted(line.padding(16), width: 340, height: 80) { host in
                let elements = N30Accessibility.elements(in: host)
                self.assertContains(Set(elements.map(\.identifier)),
                    ["composer.runFinished", "run.mark." + mark.rawValue, "composer.runState.title"])
                XCTAssertEqual(elements.first { $0.identifier == "run.mark." + mark.rawValue }?.label, mark.accessibilityLabel)
            }
        }
        XCTAssertEqual(resumed, 0)
    }

    /// Settings ▸ General ▸ Appearance offers the eye's animation beside the theme.
    @MainActor
    func testAppearanceSettingsOfferTheEyeAnimation() async throws {
        let suite = "n30.eye." + UUID().uuidString
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        try await mounted(AppThemeSettingsView(defaults: defaults).padding(16), width: 520, height: 220) { host in
            self.assertContains(N30Accessibility.identifiers(in: host), ["settings.theme", "settings.eyeAnimation"])
        }
        XCTAssertNil(defaults.string(forKey: EyeAnimation.preferenceKey), "Looking at the setting stores nothing")
        XCTAssertEqual(EyeAnimation.stored(defaults.string(forKey: EyeAnimation.preferenceKey)), .lively)
        defaults.set(EyeAnimation.calm.rawValue, forKey: EyeAnimation.preferenceKey)
        XCTAssertEqual(EyeAnimation.stored(defaults.string(forKey: EyeAnimation.preferenceKey)), .calm)
    }
}

/// The eye. Nine behaviours, three animation modes, and no work at all
/// when nobody can see it.
final class N30EyeTests: XCTestCase {
    /// An eye in a window that says it is visible, with the app in front.
    @MainActor
    private func eye(_ behaviour: EyeBehaviour, _ motion: EyeAnimation, side: CGFloat = 18)
        -> (view: EyeMarkView, window: N30OffscreenWindow) {
        let window = N30OffscreenWindow.make(width: 60, height: 60)
        let view = EyeMarkView(side: side)
        view.frame = NSRect(x: 20, y: 20, width: side, height: side)
        window.contentView?.addSubview(view)
        view.needsLayout = true
        view.layoutSubtreeIfNeeded()
        view.setApplicationActiveForTesting(true)
        view.update(behaviour: behaviour, motion: motion, colors: .standard(increasedContrast: false), side: side)
        return (view, window)
    }

    @MainActor
    func testLivelyPlaysEachBehavioursOwnMotionOnTheRenderServer() {
        let expected: [EyeBehaviour: Set<String>] = [
            .asleep: [], .waiting: [], .done: [],
            .reading: ["pupil.read"], .thinking: ["pupil.think", "halo.light"], .writing: ["pupil.write"],
            .waitingForTool: ["orbit.turn"], .waitingForYou: ["pupil.breathe"], .error: ["body.shake"],
        ]
        XCTAssertEqual(Set(expected.keys), Set(EyeBehaviour.allCases))
        for behaviour in EyeBehaviour.allCases {
            let (view, window) = eye(behaviour, .lively)
            defer { window.close() }
            XCTAssertEqual(view.animationsForTesting, expected[behaviour], behaviour.rawValue)
            XCTAssertEqual(view.animationsForTesting.isEmpty, !behaviour.hasContinuousMotion && behaviour != .error)
            // At most 30 frames a second, and no implicit animation when a value changes.
            XCTAssertLessThanOrEqual(view.maximumFrameRateForTesting, 30, behaviour.rawValue)
            XCTAssertFalse(view.hasImplicitActionsForTesting, behaviour.rawValue)
            // Only an idle open eye has the blink timer; every other motion needs no timer at all.
            XCTAssertEqual(view.hasBlinkTimerForTesting, behaviour == .waiting, behaviour.rawValue)
            view.stop()
            XCTAssertTrue(view.animationsForTesting.isEmpty)
            XCTAssertFalse(view.hasBlinkTimerForTesting)
        }
    }

    @MainActor
    func testCalmOnlyBlinksAndOffIsStill() {
        for behaviour in EyeBehaviour.allCases {
            let (calm, calmWindow) = eye(behaviour, .calm)
            defer { calmWindow.close(); calm.stop() }
            XCTAssertTrue(calm.animationsForTesting.isEmpty, "Calm \(behaviour.rawValue)")
            XCTAssertEqual(calm.hasBlinkTimerForTesting, behaviour.canBlink, "Calm \(behaviour.rawValue)")
            if behaviour.canBlink {
                calm.blinkForTesting()
                XCTAssertEqual(calm.animationsForTesting, ["pupil.blink"], behaviour.rawValue)
                XCTAssertLessThanOrEqual(calm.maximumFrameRateForTesting, 30, behaviour.rawValue)
            }
            let (off, offWindow) = eye(behaviour, .off)
            defer { offWindow.close(); off.stop() }
            XCTAssertTrue(off.animationsForTesting.isEmpty, "Off \(behaviour.rawValue)")
            XCTAssertFalse(off.hasBlinkTimerForTesting, "Off \(behaviour.rawValue)")
        }
    }

    @MainActor
    func testNothingRunsWhenTheWindowIsHiddenOrTheAppIsInTheBackground() {
        for behaviour in EyeBehaviour.allCases {
            for motion in EyeAnimation.allCases {
                let (view, window) = eye(behaviour, motion)
                defer { window.close(); view.stop() }
                let name = behaviour.rawValue + " " + motion.rawValue
                // The window is covered, minimised or on a sleeping display.
                window.reportsVisible = false
                XCTAssertTrue(view.animationsForTesting.isEmpty, name)
                XCTAssertFalse(view.hasBlinkTimerForTesting, name)
                window.reportsVisible = true
                // The app is in the background: no timer wakes it. A motion on the
                // render server may go on while the window can still be seen.
                view.setApplicationActiveForTesting(false)
                XCTAssertFalse(view.hasBlinkTimerForTesting, name)
                XCTAssertEqual(!view.animationsForTesting.isEmpty,
                    motion == .lively && behaviour.hasContinuousMotion, name)
                view.setApplicationActiveForTesting(true)
                let blinks = motion == .calm ? behaviour.canBlink : motion == .lively && behaviour == .waiting
                XCTAssertEqual(view.hasBlinkTimerForTesting, blinks, name)
                // A scroll view moved the eye out of sight (the transcript in Chat mode): it rests,
                // and moves again when it comes back.
                let colors = EyeColors.standard(increasedContrast: false)
                view.update(behaviour: behaviour, motion: motion, colors: colors, side: 18, isOnScreen: false)
                XCTAssertFalse(view.isOnScreen, name)
                XCTAssertTrue(view.animationsForTesting.isEmpty, name)
                XCTAssertFalse(view.hasBlinkTimerForTesting, name)
                view.update(behaviour: behaviour, motion: motion, colors: colors, side: 18, isOnScreen: true)
                XCTAssertEqual(view.hasBlinkTimerForTesting, blinks, name)
                XCTAssertEqual(!view.animationsForTesting.isEmpty,
                    motion == .lively && behaviour.hasContinuousMotion, name)
            }
        }
    }

    @MainActor
    func testTheErrorShakesOnceAndAChangeOfStateStartsTheNewMotionAtOnce() {
        let (view, window) = eye(.error, .lively)
        defer { window.close(); view.stop() }
        XCTAssertEqual(view.animationsForTesting, ["body.shake"])
        // A layout pass that changes nothing leaves the shake alone.
        view.needsLayout = true
        view.layoutSubtreeIfNeeded()
        XCTAssertEqual(view.animationsForTesting, ["body.shake"])
        // The window is hidden and shown again: the eye does not shake a second time.
        window.reportsVisible = false
        XCTAssertTrue(view.animationsForTesting.isEmpty)
        window.reportsVisible = true
        XCTAssertTrue(view.animationsForTesting.isEmpty)
        let colors = EyeColors.standard(increasedContrast: false)
        view.update(behaviour: .reading, motion: .lively, colors: colors, side: 18)
        XCTAssertEqual(view.animationsForTesting, ["pupil.read"])
        view.update(behaviour: .thinking, motion: .lively, colors: colors, side: 18)
        XCTAssertEqual(view.animationsForTesting, ["pupil.think", "halo.light"])
        view.update(behaviour: .thinking, motion: .calm, colors: colors, side: 18)
        XCTAssertTrue(view.animationsForTesting.isEmpty)
        XCTAssertTrue(view.hasBlinkTimerForTesting)
        view.update(behaviour: .error, motion: .lively, colors: colors, side: 18)
        XCTAssertEqual(view.animationsForTesting, ["body.shake"], "A new error shakes once again")
        view.update(behaviour: .error, motion: .calm, colors: colors, side: 18)
        XCTAssertTrue(view.animationsForTesting.isEmpty)
    }

    @MainActor
    func testEachBehaviourDrawsItsOwnStillEye() {
        var drawn: [EyeBehaviour: (pupil: Bool, ring: Bool, stroke: Bool, orbit: Bool, halo: Bool)] = [:]
        for behaviour in EyeBehaviour.allCases {
            let (view, window) = eye(behaviour, .off)
            defer { window.close() }
            drawn[behaviour] = (view.showsPupilForTesting, view.showsPupilForTesting && view.pupilIsRingForTesting,
                view.showsStrokeForTesting, view.showsOrbitForTesting, view.showsHaloForTesting)
            XCTAssertEqual(view.showsPupilForTesting, behaviour.pupil != .none, behaviour.rawValue)
            XCTAssertEqual(view.showsPupilForTesting && view.pupilIsRingForTesting, behaviour.pupil == .ring, behaviour.rawValue)
            // A closed lid when asleep and a squint when done: a line instead of a pupil.
            XCTAssertEqual(view.showsStrokeForTesting, behaviour == .asleep || behaviour == .done, behaviour.rawValue)
            XCTAssertEqual(view.showsOrbitForTesting, behaviour == .waitingForTool, behaviour.rawValue)
            XCTAssertEqual(view.showsHaloForTesting, behaviour == .thinking, behaviour.rawValue)
            let offset = view.pupilOffsetForTesting
            switch behaviour {
            case .thinking: XCTAssertLessThan(offset.height, -1, "A thinking eye looks up")
            case .writing: XCTAssertGreaterThan(offset.height, 1, "A writing eye looks at the lower line")
            case .reading: XCTAssertLessThan(offset.height, 0); XCTAssertLessThan(offset.width, 0)
            case .waitingForTool: XCTAssertGreaterThan(offset.width, 2, "A waiting eye looks aside")
            case .waiting, .waitingForYou, .error: XCTAssertEqual(offset, .zero, behaviour.rawValue)
            case .asleep, .done: break
            }
            XCTAssertEqual(view.intrinsicContentSize, NSSize(width: 18, height: 18))
        }
        XCTAssertEqual(drawn.count, 9)
    }

    func testEverythingStaysInsideTheEyeAtTheRunLinesSize() {
        for side: CGFloat in [16, 18, 24, 44] {
            let geometry = EyeGeometry(side: side)
            let inner = geometry.frameSide / 2 - geometry.lineWidth
            func extent(_ offset: CGSize, radius: CGFloat) -> CGFloat {
                max(abs(offset.width), abs(offset.height)) + radius
            }
            for offset in geometry.readingPath + geometry.thinkingPath + geometry.writingPath {
                XCTAssertLessThanOrEqual(extent(offset, radius: geometry.pupilDiameter / 2), inner + 0.01, "\(side)")
            }
            for behaviour in EyeBehaviour.allCases {
                let diameter = behaviour == .waitingForYou ? geometry.wideRingPupilDiameter * EyeGeometry.breathScale
                    : geometry.pupilDiameter
                XCTAssertLessThanOrEqual(extent(geometry.restingOffset(behaviour), radius: diameter / 2), inner + 0.01,
                    "\(side) \(behaviour.rawValue)")
            }
            // The dot goes round and the shake moves the frame without leaving the view.
            XCTAssertLessThanOrEqual(geometry.orbitRadius + geometry.orbitDotDiameter / 2, side / 2 + 0.01, "\(side)")
            XCTAssertLessThanOrEqual(geometry.frameSide / 2 + (geometry.shakeOffsets.map(abs).max() ?? 0), side / 2 + 0.01, "\(side)")
            XCTAssertEqual(geometry.shakeOffsets.first, 0); XCTAssertEqual(geometry.shakeOffsets.last, 0)
            XCTAssertGreaterThanOrEqual(geometry.lineWidth, 1.2)
            XCTAssertGreaterThanOrEqual(geometry.pupilDiameter, 4)
        }
        // The sketch's own numbers at the sketch's own size.
        let sketch = EyeGeometry(side: 50)
        XCTAssertEqual(sketch.frameSide, 44); XCTAssertEqual(sketch.lineWidth, 2); XCTAssertEqual(sketch.cornerRadius, 13)
        XCTAssertEqual(sketch.pupilDiameter, 12); XCTAssertEqual(sketch.smallPupilDiameter, 8)
        XCTAssertEqual(sketch.readingPath.map(\.width), [-9, 9, -9, 9, -9])
        XCTAssertEqual(sketch.readingPath.map(\.height), [-5, -5, 4, 4, -5])
        XCTAssertEqual(sketch.writingPath.map(\.width), [-9, 9, -9]); XCTAssertEqual(sketch.writingPath.map(\.height), [5, 5, 5])
        XCTAssertEqual(sketch.thinkingPath.map(\.height), [-8, -9, -8])
        XCTAssertEqual(EyeGeometry.readingKeyTimes, [0, 0.45, 0.5, 0.95, 1])
        XCTAssertEqual(EyeGeometry.readingSeconds, 2.4); XCTAssertEqual(EyeGeometry.thinkingSeconds, 3)
        XCTAssertEqual(EyeGeometry.writingSeconds, 1.8); XCTAssertEqual(EyeGeometry.haloSeconds, 1.6)
        XCTAssertEqual(EyeGeometry.orbitSeconds, 1.4); XCTAssertEqual(EyeGeometry.breathSeconds, 1.6)
        XCTAssertEqual(EyeGeometry.haloScale, 2.4); XCTAssertEqual(EyeGeometry.breathScale, 1.25)
        XCTAssertGreaterThanOrEqual(EyeGeometry.blinkInterval, 4, "An idle eye wakes the app at most every few seconds")
    }

    /// The SwiftUI leaf follows the Eye animation setting and the system's Reduce
    /// Motion: Lively becomes Calm. The setting is the test's own store, never
    /// the preferences of the person who runs the tests.
    @MainActor
    func testTheMountedEyeFollowsReduceMotionAndTheSmallMarksPulseOnlyWhenLively() async throws {
        func eyes(_ root: NSView) -> [EyeMarkView] { (root as? EyeMarkView).map { [$0] } ?? root.subviews.flatMap(eyes) }
        func marks(_ root: NSView) -> [RunMarkGlyphView] {
            (root as? RunMarkGlyphView).map { [$0] } ?? root.subviews.flatMap(marks)
        }
        let suite = "n30.eye.mounted." + UUID().uuidString
        let settings = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { settings.removePersistentDomain(forName: suite) }
        let cases: [(reduceMotion: Bool, stored: EyeAnimation?)] = [(false, nil), (true, nil), (false, .calm), (false, .off), (true, .lively)]
        for (reduceMotion, stored) in cases {
            if let stored { settings.set(stored.rawValue, forKey: EyeAnimation.preferenceKey) }
            else { settings.removeObject(forKey: EyeAnimation.preferenceKey) }
            let setting = (stored ?? .lively).effective(reduceMotion: reduceMotion)
            let view = HStack {
                EyeMarkGlyph(behaviour: .reading, animation: .lively)
                EyeMarkGlyph(behaviour: .waitingForYou, animation: .lively)
                EyeMarkGlyph(behaviour: .thinking, animation: .off)
                // This one follows the setting.
                EyeMarkGlyph(behaviour: .writing)
                PlanStepMarkView(mark: .current(.dot, .live)); PlanStepMarkView(mark: .pending)
                ModelStateMarkView(state: .warm)
            }.environment(\._accessibilityReduceMotion, reduceMotion).defaultAppStorage(settings)
            let host = NSHostingView(rootView: view.padding(16))
            let window = N30OffscreenWindow.make(width: 240, height: 60)
            window.contentView = host
            host.frame = NSRect(x: 0, y: 0, width: 240, height: 60)
            defer { window.contentView = nil; window.close() }
            try await Task.sleep(for: .milliseconds(200))
            host.layoutSubtreeIfNeeded()
            let found = eyes(host)
            XCTAssertEqual(found.count, 4)
            let writing = try XCTUnwrap(found.first { $0.behaviour == .writing })
            XCTAssertEqual(writing.motion, setting, "stored \(String(describing: stored)), reduce motion \(reduceMotion)")
            XCTAssertEqual(writing.animationsForTesting, setting == .lively ? ["pupil.write"] : [])
            let reading = try XCTUnwrap(found.first { $0.behaviour == .reading })
            let waiting = try XCTUnwrap(found.first { $0.behaviour == .waitingForYou })
            let thinking = try XCTUnwrap(found.first { $0.behaviour == .thinking })
            XCTAssertEqual(reading.motion, reduceMotion ? .calm : .lively)
            XCTAssertEqual(waiting.motion, reduceMotion ? .calm : .lively)
            XCTAssertEqual(thinking.motion, .off)
            XCTAssertEqual(reading.animationsForTesting, reduceMotion ? [] : ["pupil.read"])
            XCTAssertEqual(waiting.animationsForTesting, reduceMotion ? [] : ["pupil.breathe"])
            XCTAssertTrue(thinking.animationsForTesting.isEmpty)
            XCTAssertTrue(found.allSatisfy { $0.identifier == EyeMarkView.viewIdentifier })
            let small = marks(host)
            XCTAssertEqual(small.filter { $0.role == .plan }.count, 2)
            XCTAssertEqual(small.filter { $0.role == .model }.count, 1)
            XCTAssertEqual(Set(small.map(\.glyphForTesting)), [.dot, .hollow, .ring])
            XCTAssertEqual(small.filter(\.isPulsingForTesting).count, setting == .lively ? 1 : 0)
            for mark in small {
                XCTAssertLessThanOrEqual(mark.maximumFrameRateForTesting, 30)
                XCTAssertFalse(mark.hasImplicitActionsForTesting, "A small mark changes state without moving")
            }
        }
    }
}

/// Every string this change shows is in every shipped catalog.
final class N30LocalizationTests: XCTestCase {
    func testNewAndReusedStringsAreTranslatedInEveryLanguage() throws {
        let keys = ["Waiting for a tool", "Waiting for you", "Resize columns", "Show all", "Show less", "%d of %d",
                    "%lld of %lld plan steps done", "Context: %@ of %@ tokens used. Click for details."]
        for language in AppLanguagePolicy.languages.map(\.id) where language != "en" {
            let path = try XCTUnwrap(Bundle.main.path(forResource: language, ofType: "lproj"), language)
            let bundle = try XCTUnwrap(Bundle(path: path), language)
            for key in keys {
                let value = bundle.localizedString(forKey: key, value: "MISSING", table: nil)
                XCTAssertNotEqual(value, "MISSING", language + ": " + key)
                XCTAssertEqual(value.components(separatedBy: "%").count, key.components(separatedBy: "%").count,
                    language + ": " + key + " keeps its arguments")
                // A phrase is never left in English; a bare "%d of %d" may read "%d / %d".
                if !key.hasPrefix("%d") { XCTAssertNotEqual(value, key, language + ": " + key) }
            }
        }
    }

    func testTheIntroductionDescribesWhereTheControlsAreNow() {
        let keys = ["Choose a model on the right. The mode menu is at the bottom left of the composer.",
                    "The run line at the top of the composer shows what is happening. Pause saves the task for Resume; Stop ends it."]
        for key in keys {
            XCTAssertEqual(IntroductionCopy.text(key, language: "en"), key)
            let russian = IntroductionCopy.text(key, language: "ru")
            XCTAssertNotEqual(russian, key)
            XCTAssertFalse(russian.isEmpty)
        }
    }

    func testVisibleTextsAddedForTranslationAreTranslatedInEveryLanguage() throws {
        let keys = [
            "Secure Git helper is unavailable in this build.",
            "Untracked directory. Expand it in Files to inspect its contents.",
            "Diff contains a path that could not be decoded safely.",
            "Available",
            "Approval required",
            "Policy blocked",
            "Lifecycle",
            "Errors",
            "Status",
            "Step",
            "Effective budget",
            "Stop reason",
            "Queued",
            "Compacting",
            "Recovering",
            "Retrying",
            "Paused for context",
            "bounded directory pages, depth 1-3",
            "bounded line pages",
            "bounded workspace regex search",
            "file-task approval boundary",
            "read-only argv policy",
            "reads and separately approved mutations",
            "structured project command",
            "project-local stdio configuration",
            "isolated local child context",
            "Activity",
            "Open the app you want to use, then choose it in Computer.",
            "App access changed. Choose the app in Computer and send your task again.",
            "Stop the current task before changing app access.",
            "Enable Accessibility and Screen Recording for LLMmini in macOS Settings.",
            "Turn off app access in an unused chat before allowing another app.",
            "Window selection expired because the chat, model, workspace or task changed. Choose the window again.",
            "Select a valid workspace with Folder before choosing a window.",
            "Chat storage is unavailable. Reopen the chat before changing Computer Use.",
            "Wait for the active task or model operation to finish before changing Computer Use.",
            "Load a local model to use Computer Use.",
            "Computer Use requires a detected native tool protocol.",
            "Select Folder and turn on Agent to use Computer Use.",
            "Unknown format",
            "Architecture unknown",
            "Model scan exceeded the %lld-root limit.",
            "Model scan exceeded the %lld-directory limit.",
            "Model scan exceeded the %lld-entry limit.",
            "A model folder exceeded the %lld-entry limit.",
            "Model scan exceeded the %lld-model limit.",
            "A model folder could not be read.",
            "A configured model folder changed while it was being scanned.",
            "Wait for the current model operation to finish before saving memory.",
            "Describe the recurring workflow before creating a skill.",
            "The skill request exceeds the %lld-byte limit.",
            "Wait for the current model operation to finish before creating a skill.",
            "Load a local model before creating a skill.",
            "The generated SKILL.md exceeds the %lld-byte limit.",
            "The local model did not produce a usable SKILL.md draft.",
            "The local model attempted a tool call during tool-free skill creation.",
            "This task is paused. Open Task access, choose the same still-open window, then Resume. Window access is never restored automatically.",
            "This task is paused because the selected Computer Use window differs from its original target. Select the original still-open window, or start a new task if that window or application was restarted.",
            "This task started without Computer Use. Disarm the selected window before Resume, or start a new task to use it.",
            "This task is paused because Screen Recording or Accessibility access is missing. Open Task access, request the missing access, then choose the original window and Resume.",
            "The model package is not a directory.",
            "The model package directory cannot be read.",
            "The model package contains more than %lld direct entries.",
            "The model package tree contains more than %lld entries.",
            "The model package tree exceeds %lld nested levels.",
            "The model package produced more than %lld validation diagnostics.",
            "The model package contains an unsafe symbolic link: %@.",
            "Model package entry is not a regular file: %@.",
            "Required model file cannot be read: %@.",
            "config.json is missing.",
            "config.json is empty.",
            "%@ exceeds the %lld-byte metadata limit.",
            "config.json is malformed.",
            "Runtime metadata is malformed: %@.",
            "The pinned tokenizer runtime does not support %@.",
            "The pinned vision processor runtime does not support %@.",
            "config.json does not declare a usable top-level model_type.",
            "Safetensors and GGUF weights are mixed in one package.",
            "No model weights were found.",
            "More than one Safetensors shard index was found.",
            "The Safetensors shard index has an empty weight_map.",
            "The Safetensors shard index is malformed.",
            "The shard index contains an unsafe path: %@.",
            "The shard index references more than %lld files.",
            "A referenced Safetensors shard is missing: %@.",
            "The shard index tensor map does not match %@.",
            "The runtime requires a lowercase .safetensors filename: %@.",
            "Nested Safetensors files are not accepted: %@.",
            "A Safetensors file is not referenced by the shard index: %@.",
            "A model weight file is empty: %@.",
            "A Safetensors header is truncated or invalid: %@.",
            "Safetensors metadata is malformed: %@.",
            "Safetensors dtype %@ in %@ is not supported by the current MLX runtime.",
            "Safetensors metadata in %@ exceeds %lld bytes.",
            "Aggregate model metadata exceeds the %lld-byte limit.",
            "Aggregate runtime metadata exceeds the %lld-byte limit.",
            "The GGUF header in %@ is truncated (%lld of %lld bytes).",
            "The GGUF magic is invalid: %@.",
            "GGUF version %u in %@ is not supported; only versions 2 and 3 are recognized.",
            "The GGUF header declares no tensors: %@.",
            "The GGUF header in %@ declares %llu tensors, exceeding the %llu-tensor limit.",
            "The GGUF header declares no metadata entries: %@.",
            "The GGUF header in %@ declares %llu metadata entries, exceeding the %llu-entry limit.",
            "The model package size cannot be represented safely.",
            "GGUF is recognized, but mlx-swift 0.31.6 and mlx-swift-lm 3.31.4 expose no GGUF model loader.",
            "The current MLX runtime does not support %@.",
            "The model package path changed since the catalog scan.",
            "Paused by you",
            "Context budget exceeded",
            "Model unloaded",
            "Model recovery limit reached",
            "Repeated output",
            "Empty answer",
            "Action limit reached",
            "Tool failed",
            "Compaction failed",
            "Completion not verified"
        ]
        // Words that every listed language may spell like English.
        let sameAsEnglish: Set<String> = ["de:Status", "nl:Status", "pt-BR:Status", "id:Status"]
        for language in AppLanguagePolicy.languages.map(\.id) where language != "en" {
            let path = try XCTUnwrap(Bundle.main.path(forResource: language, ofType: "lproj"), language)
            let bundle = try XCTUnwrap(Bundle(path: path), language)
            for key in keys {
                let translated = bundle.localizedString(forKey: key, value: "MISSING", table: nil)
                // "%2$lld" is the same argument as "%lld" in another position.
                let value = translated.replacingOccurrences(of: #"%[0-9]+\$"#, with: "%", options: .regularExpression)
                XCTAssertNotEqual(value, "MISSING", language + ": " + key)
                XCTAssertFalse(value.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty, language + ": " + key)
                XCTAssertEqual(value.components(separatedBy: "%lld").count, key.components(separatedBy: "%lld").count,
                    language + ": " + key + " keeps its arguments")
                XCTAssertEqual(value.components(separatedBy: "%@").count, key.components(separatedBy: "%@").count,
                    language + ": " + key + " keeps its arguments")
                XCTAssertEqual(value.components(separatedBy: "%").count, key.components(separatedBy: "%").count,
                    language + ": " + key + " keeps its arguments")
                if !sameAsEnglish.contains(language + ":" + key) { XCTAssertNotEqual(value, key, language + ": " + key) }
            }
        }
        let hindi = try XCTUnwrap(Bundle.main.path(forResource: "hi", ofType: "lproj").flatMap(Bundle.init(path:)))
        XCTAssertNotEqual(hindi.localizedString(forKey: "Pause", value: nil, table: nil),
                          hindi.localizedString(forKey: "Stop", value: nil, table: nil))
    }

    func testAComputerAccessNoteSavedInOneLanguageIsGroupedTheSameInAnother() throws {
        let key = ComputerAppAccessError.permissionRequired.sourceText
        XCTAssertEqual(ScheduledRunRefusal.classify(key), .permissions)
        for language in ["de", "ru", "ja", "hi"] {
            let bundle = try XCTUnwrap(Bundle.main.path(forResource: language, ofType: "lproj").flatMap(Bundle.init(path:)))
            let saved = bundle.localizedString(forKey: key, value: nil, table: nil)
            XCTAssertNotEqual(saved, key, language)
            XCTAssertEqual(ScheduledRunRefusal.classify("Run stopped. " + saved), .permissions, language)
            let changed = bundle.localizedString(forKey: ComputerAppAccessError.changed.sourceText, value: nil, table: nil)
            XCTAssertTrue(ScheduledRunRefusal.isAboutComputer(changed), language)
        }
    }
}
