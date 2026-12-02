import Foundation
import MLXLMCommon
import XCTest
@testable import LLMini

final class AgentTurnDriverTests: XCTestCase {

    @MainActor
    func testRejectedCallLeavesHeadingRecoveryAvailable() async throws {
        let tool = "write_file"
        let heading = "Step 1: Retrying the edit"
        let final = "The change remains incomplete."
        let provider = AgentRuntime.ClosureToolProvider(definitions: [
            .init(name: tool, description: "Update a workspace file", permission: .workspaceMutation),
        ]) { _, _ in .policyRejected("Permission denied") }
        let runtime = try AgentRuntime.ToolRuntime(providers: [provider])
        let state = AgentRuntime.AgentState(task: "Call write_file.")
        let loop = AgentRuntime.AgentLoop(toolRuntime: runtime, initialState: state)
        let recorder = Recorder(passes: [Self.pass(calls: [Self.call(tool)]), Self.pass(text: heading),
                                         Self.pass(text: final)], toolNames: [tool])
        let answer = try await AgentTurnDriver.run(profile: .parent(backend: .mlx, prompt: state.task),
            adapter: recorder.adapter, authority: AgentTurnAuthority(dispatch: { call in
                let result = await loop.execute(.init(call), context: .init(taskID: state.id))
                XCTAssertEqual(result.outcomeKind, .policyRejected)
                return result.content
            }, actionRecovery: .init(loop: loop, onState: { _ in })))
        XCTAssertEqual(answer, final)
        XCTAssertEqual(recorder.instructions, [AgentTurnDriver.continuationNudge])
    }

    @MainActor
    func testHeadingAndPromiseShareOneReminderBudget() async throws {
        let heading = "Step 1: Inspecting the scene"
        let promise = "I'll inspect the scene now."
        let recorder = Recorder(passes: [Self.pass(text: heading), Self.pass(text: heading), Self.pass(text: promise),
                                         Self.pass(text: "No scene inspection was performed.")],
                                toolNames: ["get_scene_info"])
        let answer = try await AgentTurnDriver.run(profile: .parent(backend: .mlx, prompt: "Call get_scene_info."),
                                                    adapter: recorder.adapter, authority: recorder.authority)
        XCTAssertEqual(answer, promise)
        XCTAssertEqual(recorder.instructions.count, 2)
        XCTAssertEqual(recorder.generationCount, 3)
    }

    @MainActor
    func testActionRecoveryRestoresBudgetAndConfirmedWorkFromTheCheckpoint() async throws {
        let tool = "write_file"
        let task = "Call write_file."
        let heading = "Step 1: Saving the edit"
        let promise = "I'll write the file now."
        let report = "The file is unavailable."
        let provider = AgentRuntime.ClosureToolProvider(definitions: [
            .init(name: tool, description: "Write a workspace file", permission: .workspaceMutation),
        ]) { _, _ in .success("File written") }
        let runtime = try AgentRuntime.ToolRuntime(providers: [provider])

        func run(_ loop: AgentRuntime.AgentLoop, texts: [String]) async throws -> (String, [String]) {
            let recorder = Recorder(passes: texts.map { Self.pass(text: $0) }, toolNames: [tool])
            let answer = try await AgentTurnDriver.run(profile: .parent(backend: .mlx, prompt: task),
                adapter: recorder.adapter, authority: AgentTurnAuthority(dispatch: { _ in "unused" },
                    actionRecovery: .init(loop: loop, onState: { _ in })))
            return (answer, recorder.instructions)
        }

        let state = AgentRuntime.AgentState(task: task)
        let loop = AgentRuntime.AgentLoop(toolRuntime: runtime, initialState: state)
        let first = try await run(loop, texts: [heading, report])
        XCTAssertEqual(first.1.count, 1)
        let checkpoint = await loop.productionSnapshot()
        let persisted = try JSONEncoder().encode(XCTUnwrap(checkpoint))
        let restored = try JSONDecoder().decode(AgentRuntime.AgentState.self, from: persisted)
        XCTAssertEqual(restored.actionPromiseReminderCountStorage, 1)

        let resumedLoop = AgentRuntime.AgentLoop(toolRuntime: runtime, initialState: restored)
        let resumed = try await run(resumedLoop, texts: [promise, heading, report])
        XCTAssertEqual(resumed.0, heading)
        XCTAssertEqual(resumed.1.count, 1)
        let fresh = try await run(AgentRuntime.AgentLoop(toolRuntime: runtime, initialState: .init(task: task)),
                                  texts: [promise, heading, report])
        XCTAssertEqual(fresh.0, report)
        XCTAssertEqual(fresh.1.count, 2)

        let result = await loop.execute(.init(name: tool), context: .init(taskID: state.id))
        XCTAssertTrue(result.succeeded)
        let afterWork = await loop.productionSnapshot()
        var savedSuccess = try XCTUnwrap(afterWork)
        savedSuccess.toolHistory.removeAll()
        let encodedSuccess = try JSONEncoder().encode(savedSuccess)
        let restoredSuccess = try JSONDecoder().decode(AgentRuntime.AgentState.self, from: encodedSuccess)
        let finished = try await run(AgentRuntime.AgentLoop(toolRuntime: runtime, initialState: restoredSuccess),
                                     texts: [heading, report])
        XCTAssertEqual(finished.0, heading)
        XCTAssertTrue(finished.1.isEmpty)
    }

    /// The reminder budget bounds one stall, not the whole run: successful
    /// tool progress since the last reminder gives the model its reminders
    /// back, while promises with nothing done in between still end the turn.
    @MainActor
    func testPersistedReminderBudgetReturnsAfterToolProgressAndSurvivesResume() async throws {
        let tool = "write_file"
        let task = "Update the notes file and check it."
        let provider = AgentRuntime.ClosureToolProvider(definitions: [
            .init(name: tool, description: "Write a workspace file", permission: .workspaceMutation),
        ]) { _, _ in .success("File written") }
        let runtime = try AgentRuntime.ToolRuntime(providers: [provider])
        let promises = ["I'll read the file now.", "I'll build the project now.",
                        "I'll run the tests now.", "I'll check the output now."]
        let report = "The notes file is updated and checked."

        func run(_ loop: AgentRuntime.AgentLoop, taskID: UUID,
                 passes: [AgentTurnPassResult]) async throws -> (String, [String]) {
            let recorder = Recorder(passes: passes, toolNames: [tool])
            let answer = try await AgentTurnDriver.run(profile: .parent(backend: .mlx, prompt: task),
                adapter: recorder.adapter, authority: AgentTurnAuthority(dispatch: { call in
                    let result = await loop.execute(.init(call), context: .init(taskID: taskID))
                    XCTAssertTrue(result.succeeded)
                    return result.content
                }, actionRecovery: .init(loop: loop, onState: { _ in })))
            return (answer, recorder.instructions)
        }

        // A long run that keeps working is reminded at every stall.
        let working = AgentRuntime.AgentState(task: task)
        var passes: [AgentTurnPassResult] = []
        for promise in promises { passes += [Self.pass(text: promise), Self.pass(calls: [Self.call(tool)])] }
        let worked = try await run(AgentRuntime.AgentLoop(toolRuntime: runtime, initialState: working),
                                   taskID: working.id, passes: passes + [Self.pass(text: report)])
        XCTAssertEqual(worked.0, report, "progress between promises keeps the reminders")
        XCTAssertEqual(worked.1, Array(repeating: AgentTurnDriver.continuationNudge, count: promises.count))

        // After progress the budget is full again, and it still bounds a stall.
        let stalled = AgentRuntime.AgentState(task: task)
        let bounded = try await run(AgentRuntime.AgentLoop(toolRuntime: runtime, initialState: stalled), taskID: stalled.id,
            passes: [Self.pass(text: promises[0]), Self.pass(calls: [Self.call(tool)])]
                + promises.dropFirst().map { Self.pass(text: $0) } + [Self.pass(text: report)])
        XCTAssertEqual(bounded.0, promises[3], "the third promise with no progress since the last reminder ends the turn")
        XCTAssertEqual(bounded.1.count, 3)

        // Resume restores the reminders spent in the current stall, not a fresh budget.
        let first = AgentRuntime.AgentState(task: task)
        let loop = AgentRuntime.AgentLoop(toolRuntime: runtime, initialState: first)
        let before = try await run(loop, taskID: first.id, passes: [Self.pass(text: promises[0]),
            Self.pass(calls: [Self.call(tool)]), Self.pass(text: promises[1]), Self.pass(text: report)])
        XCTAssertEqual(before.0, report)
        XCTAssertEqual(before.1.count, 2)
        let checkpoint = await loop.productionSnapshot()
        let restored = try JSONDecoder().decode(AgentRuntime.AgentState.self,
                                                from: JSONEncoder().encode(XCTUnwrap(checkpoint)))
        let resumed = try await run(AgentRuntime.AgentLoop(toolRuntime: runtime, initialState: restored), taskID: restored.id,
            passes: [Self.pass(text: promises[2]), Self.pass(text: promises[3]), Self.pass(text: report)])
        XCTAssertEqual(resumed.0, promises[3], "one reminder of this stall was spent before Resume")
        XCTAssertEqual(resumed.1.count, 1)
    }

    /// The same rule without a persisted run: a successful call between
    /// promises gives the reminders back; a stall stays bounded.
    @MainActor
    func testLocalReminderBudgetReturnsAfterASuccessfulCall() async throws {
        let tool = "write_file"
        let promises = ["I'll read the file now.", "I'll build the project now.",
                        "I'll run the tests now.", "I'll check the output now."]
        let report = "The notes file is updated."
        let recorder = Recorder(passes: [Self.pass(text: promises[0]), Self.pass(calls: [Self.call(tool)])]
            + promises.dropFirst().map { Self.pass(text: $0) } + [Self.pass(text: report)], toolNames: [tool])
        let answer = try await AgentTurnDriver.run(profile: .parent(backend: .mlx, prompt: "Update the notes file."),
            adapter: recorder.adapter, authority: AgentTurnAuthority(dispatch: { _ in "File written" },
                                                                     lastCallFailed: { false }))
        XCTAssertEqual(answer, promises[3])
        XCTAssertEqual(recorder.instructions.count, 3)
    }

    @MainActor
    func testTextOnlyNumberedLabelsFinishEvenWithAnExposedTool() async throws {
        let prompt = "Format these labels as a numbered list: Review and Follow-up."
        let expected = "1. Review:\n2. Follow-up:"
        let recorder = Recorder(passes: [Self.pass(text: expected), Self.pass(text: expected), Self.pass(text: expected)],
                                toolNames: ["read_file"])
        let answer = try await AgentTurnDriver.run(profile: .parent(backend: .mlx, prompt: prompt),
                                                    adapter: recorder.adapter, authority: recorder.authority)
        XCTAssertEqual(answer, expected)
        XCTAssertTrue(recorder.instructions.isEmpty)
        XCTAssertEqual(recorder.generationCount, 1)
    }






    @MainActor
    func testWindowGateCorrectsTwiceThenReplacesReadyWithKnownDefectsForBothBackends() async throws {
        for backend in [AgentTurnBackend.mlx, .gguf] {
            let recorder = Recorder(passes: [Self.pass(text: "Ready."), Self.pass(text: "Ready."), Self.pass(text: "Ready.")])
            var checks = 0
            let report = "Not finished. Known window issues: blank button at 142,200."
            let answer = try await AgentTurnDriver.run(profile: .parent(backend: backend), adapter: recorder.adapter,
                authority: AgentTurnAuthority(dispatch: { _ in "unused" }, reviewWindowCompletion: { _ in
                    XCTAssertFalse(recorder.producerActive)
                    checks += 1
                    return checks <= 2 ? .retry(prompt: "Correct blank control", attempt: checks) : .incompleteReport(report)
                }))
            XCTAssertEqual(answer, report)
            XCTAssertEqual(checks, 3)
            XCTAssertEqual(recorder.instructions, ["Correct blank control", "Correct blank control"])
            XCTAssertEqual(recorder.generationCount, 3)
        }
    }

    // (ac88f60) gives malformed calls a specific recovery instruction;
    // empty, truncated, reasoning-only and promise-only passes keep the nudge.
    private static let unreadableCallReminder =
        "The previous tool call was unreadable and was not executed. Use the declared tool schema and call format."

    func testStrictGemmaMLXReaderSelectsOnlyGemma4Architectures() {
        for architecture in ["gemma4", "gemma4_text", "gemma4_unified", "GEMMA4_TEXT"] {
            XCTAssertTrue(MLXToolCallFormatPolicy.usesStrictGemmaReader(architecture: architecture), architecture)
        }
        let otherArchitectures: [String?] = [
            nil, "llama", "qwen3_5", "granite", "gemma", "gemma3",
            "gemma42", "gemma4_extra", "gemma4-text", "gemma4_text_extra",
        ]
        for architecture in otherArchitectures {
            XCTAssertFalse(MLXToolCallFormatPolicy.usesStrictGemmaReader(architecture: architecture), architecture ?? "nil")
        }
    }

    /// an unreadable call is a malformed attempt the model retries a
    /// bounded number of times; it no longer ends the task on the first pass.





    /// Gemma 4 wrote only blank lines mid-task. Outside
    /// Computer runs the blank pass is replaced by one thinking-free action
    /// request, never a tool-free final answer that would end the work.

    /// A readable call resets the bound: only consecutive slips stop a task.





    /// Equivalent tool calls expressed in several model dialects.
    func testOwnerChatToolCallsAreReadInEveryModelDialect() {
        let qwen = """
            <think>Let me start by exploring the project folder.
            </think>

            I'll start by exploring the project folder to understand what's already there.

            <tool_call>
            <function=list_files>
            <parameter=path>
            /Users/example/Developer/Test_app
            </parameter>
            <parameter=depth>
            3
            </parameter>
            </function>
            </tool_call>
            """
        let extracted = FunctionXMLToolCallPolicy.extract(from: qwen)
        XCTAssertEqual(extracted.calls.map(\.function.name), ["list_files"])
        XCTAssertEqual(extracted.calls.first?.function.arguments["path"], .string("/Users/example/Developer/Test_app"))
        XCTAssertEqual(extracted.calls.first?.function.arguments["depth"], .string("3"))
        XCTAssertFalse(extracted.remainingText.contains("tool_call"))

        let mimo = #"<think></think><tool_call><function=read_file>{"path": "/Users/example/Developer/Test_app/README.md", "line_count": 320}</function></tool_call>"#
        let read = FunctionXMLToolCallPolicy.extract(from: mimo)
        XCTAssertEqual(read.calls.map(\.function.name), ["read_file"])
        XCTAssertEqual(read.calls.first?.function.arguments["line_count"], .int(320))

        let mimoList = #"<think>I need to actually call the tool. Let me do it now.</think><tool_call><function=list_files>{"depth": 3, "limit": 120}</function></tool_call>"#
        XCTAssertEqual(FunctionXMLToolCallPolicy.extract(from: mimoList).calls.first?.function.arguments["limit"], .int(120))

        let jsonCall = #"<tool_call>{"name": "read_file", "arguments": {"path": "a.swift"}}</tool_call>"#
        XCTAssertEqual(FunctionXMLToolCallPolicy.extract(from: jsonCall).calls.first?.function.arguments["path"], .string("a.swift"))

        XCTAssertTrue(FunctionXMLToolCallPolicy.extract(from: "```\n" + jsonCall + "\n```").calls.isEmpty)
        XCTAssertTrue(FunctionXMLToolCallPolicy.extract(from: "<think>" + jsonCall + "</think>Answer.").calls.isEmpty)
    }





    @MainActor
    func testHealthyEnginePassJoinsItsProducerAndPreservesQwenContinuation() async throws {
        let gate = JoinGate()
        let engine = LLMEngine()
        engine._installQwenContinuationForTesting()
        let before = engine._sessionIsolationSnapshotForTesting
        XCTAssertTrue(before.hasQwenContinuation)
        XCTAssertTrue(before.hasQwenMetrics)
        var workerFinished = false
        var workerObservedCancellation = false
        let worker = Task { @MainActor in
            await gate.wait()
            workerObservedCancellation = Task.isCancelled
            workerFinished = true
        }
        engine._installActiveMLXFullHistoryGenerationForTesting(worker)
        var joinStarted = false
        var joinFinished = false
        let joiner = Task { @MainActor in
            joinStarted = true
            await engine.finishAgentPass(cancel: false)
            joinFinished = true
        }
        do {
            try await Self.waitUntil { gate.entered && joinStarted }
            // Give the joiner a scheduling turn while its producer remains
            // held by a non-cooperative latch. It cannot report completion.
            await Task.yield()
            XCTAssertFalse(joinFinished)
            XCTAssertFalse(workerFinished)
            XCTAssertFalse(worker.isCancelled)
            XCTAssertEqual(engine.phase, .generating)
        } catch {
            worker.cancel()
            gate.release()
            await joiner.value
            await worker.value
            throw error
        }
        gate.release()
        await joiner.value
        await worker.value

        XCTAssertTrue(joinFinished)
        XCTAssertTrue(workerFinished)
        XCTAssertFalse(workerObservedCancellation)
        XCTAssertEqual(engine._sessionIsolationSnapshotForTesting, before)
        XCTAssertEqual(engine.phase, .idle)
        XCTAssertFalse(engine.isModelLoaded)
    }

    @MainActor
    func testCancelledEnginePassWaitsForProducerAndRetiresQwenContinuation() async throws {
        let gate = JoinGate()
        let engine = LLMEngine()
        engine._installQwenContinuationForTesting()
        var workerObservedCancellation = false
        var workerFinished = false
        let worker = Task { @MainActor in
            await gate.wait()
            workerObservedCancellation = Task.isCancelled
            workerFinished = true
        }
        engine._installActiveMLXFullHistoryGenerationForTesting(worker)
        var joinFinished = false
        let joiner = Task { @MainActor in
            await engine.finishAgentPass(cancel: true)
            joinFinished = true
        }
        do {
            try await Self.waitUntil { gate.entered && worker.isCancelled }
            XCTAssertFalse(joinFinished)
            XCTAssertFalse(workerFinished)
            XCTAssertEqual(engine.phase, .generating)
        } catch {
            worker.cancel()
            gate.release()
            await joiner.value
            await worker.value
            throw error
        }
        gate.release()
        await joiner.value
        await worker.value

        XCTAssertTrue(joinFinished)
        XCTAssertTrue(workerFinished)
        XCTAssertTrue(workerObservedCancellation)
        let after = engine._sessionIsolationSnapshotForTesting
        XCTAssertFalse(after.hasQwenContinuation)
        XCTAssertFalse(after.hasQwenMetrics)
        XCTAssertEqual(engine.phase, .idle)
        XCTAssertFalse(engine.isModelLoaded)
    }





    /// An overview cut at the output limit must continue before finalization.





























    func testNativeTextArgumentsBecomeTypedOnlyWhereTheirSchemaSaysSo() {
        let nex = ToolCall(function: .init(name: "read_file", arguments: [
            "path": JSONValue.string("Minesweeper/Sources/MinesweeperApp.swift"),
            "line_count": .string("320"), "start_line": .string(" 4\n"),
        ]), id: "call-1")
        let invalid = ToolCall(function: .init(name: "read_file", arguments: [
            "path": JSONValue.string("42"), "line_count": .string("12abc"),
        ]), id: "call-2")
        let typed = NativeToolCallArgumentPolicy.typed([nex, invalid], tools: AgentToolbox.toolSpecs)
        XCTAssertEqual(typed[0].function.arguments["line_count"], .int(320))
        XCTAssertEqual(typed[0].function.arguments["start_line"], .int(4))
        XCTAssertEqual(typed[0].function.arguments["path"], .string("Minesweeper/Sources/MinesweeperApp.swift"))
        XCTAssertEqual(typed[0].id, "call-1")
        XCTAssertEqual(typed[1].function.arguments["path"], .string("42"), "string parameters stay text")
        XCTAssertEqual(typed[1].function.arguments["line_count"], .string("12abc"), "non-numbers still fail validation")
        XCTAssertEqual(NativeToolCallArgumentPolicy.typed([nex], tools: []), [nex])
        let variants = ToolCall(function: .init(name: "read_file", arguments: [
            "path": JSONValue.string("A.swift"), "limit": .string("160"), "start_line": .string("\"12\""),
        ]), id: "call-3")
        let decimal = ToolCall(function: .init(name: "read_file", arguments: [
            "path": JSONValue.string("A.swift"), "line_count": .string("80.0"),
        ]), id: "call-4")
        let alsoTyped = NativeToolCallArgumentPolicy.typed([variants, decimal], tools: AgentToolbox.toolSpecs)
        XCTAssertEqual(alsoTyped[0].function.arguments["limit"], .int(160), "aliases are typed as their canonical argument")
        XCTAssertEqual(alsoTyped[0].function.arguments["start_line"], .int(12), "quoted numbers are numbers")
        XCTAssertEqual(alsoTyped[1].function.arguments["line_count"], .int(80))

        // Optional null sentinels and prefixed timeout values need normalization.
        let terminal = ToolCall(function: .init(name: "terminal", arguments: [
            "command": JSONValue.string("git log"), "cwd": .string("null"), "timeout_seconds": .string(":60"),
        ]), id: "call-5")
        let requiredNull = ToolCall(function: .init(name: "read_file", arguments: [
            "path": JSONValue.string("null"), "start_line": .null,
        ]), id: "call-6")
        let lenient = NativeToolCallArgumentPolicy.typed([terminal, requiredNull],
                                                         tools: TerminalToolbox.toolSpecs + AgentToolbox.toolSpecs)
        XCTAssertNil(lenient[0].function.arguments["cwd"], "an optional null means not given")
        XCTAssertEqual(lenient[0].function.arguments["timeout_seconds"], .int(60))
        XCTAssertEqual(lenient[1].function.arguments["path"], .string("null"), "a required argument keeps its text")
        XCTAssertNil(lenient[1].function.arguments["start_line"])
        XCTAssertTrue(NativeToolCallArgumentPolicy.meansAbsent(.string(" None ")))
        XCTAssertFalse(NativeToolCallArgumentPolicy.meansAbsent(.string("")), "an empty string stays as sent")
    }

    func testMiniCPMFunctionXMLCallsAreExtractedWithCDATAAndEntities() {
        let text = """
            <think>Maybe <function name="list_files"></function> later.</think>
            I will write the file.
            <function name="write_file"><param name="path">Game/A.swift</param><param name="content"><![CDATA[let a = 1 < 2
            print("ok")]]></param></function>
            <function name="read_file"><param name="path">R&amp;D.md</param><param name="line_count">40</param></function>
            ```xml
            <function name="write_file"><param name="path">example</param></function>
            ```
            """
        let extraction = FunctionXMLToolCallPolicy.extract(from: text)
        XCTAssertEqual(extraction.calls.map(\.function.name), ["write_file", "read_file"])
        XCTAssertEqual(extraction.calls[0].function.arguments["content"], .string("let a = 1 < 2\nprint(\"ok\")"))
        XCTAssertEqual(extraction.calls[1].function.arguments["path"], .string("R&D.md"))
        XCTAssertFalse(extraction.remainingText.contains("Game/A.swift"))
        XCTAssertTrue(extraction.remainingText.contains("I will write the file."))
        XCTAssertTrue(extraction.remainingText.contains("example"), "fenced examples stay text")
        let typed = NativeToolCallArgumentPolicy.typed(extraction.calls, tools: AgentToolbox.toolSpecs)
        XCTAssertEqual(typed[1].function.arguments["line_count"], .int(40))
        XCTAssertTrue(FunctionXMLToolCallPolicy.extract(from: "plain answer").calls.isEmpty)
    }

    private enum FixtureFailure: Error, Equatable { case exhaustedScript, deadline }

    private static func call(_ name: String) -> ToolCall {
        ToolCall(function: .init(name: name, arguments: [:]))
    }

    private static func pass(calls: [ToolCall] = [], text: String = "", stop: AgentTurnStopReason = .stop,
                             malformed: Bool = false, endedInsideReasoning: Bool = false,
                             interruption: AgentGenerationWatchdogPolicy.Interruption? = nil) -> AgentTurnPassResult {
        AgentTurnPassResult(calls: calls, transcriptText: text, visibleText: text, answerText: text,
                            stop: stop, malformedToolIntent: malformed, interruption: interruption, endedInsideReasoning: endedInsideReasoning)
    }

    @MainActor private static func waitUntil(_ predicate: () -> Bool) async throws {
        let deadline = ContinuousClock.now.advanced(by: .seconds(2))
        while !predicate() {
            guard ContinuousClock.now < deadline else { throw FixtureFailure.deadline }
            try await Task.sleep(for: .milliseconds(2))
        }
    }

    @MainActor private final class JoinGate {
        var entered = false
        private var released = false
        private var continuation: CheckedContinuation<Void, Never>?
        func wait() async {
            entered = true
            if released { return }
            await withCheckedContinuation { continuation = $0 }
        }
        func release() { released = true; continuation?.resume(); continuation = nil }
    }

    @MainActor private final class Recorder {
        let passes: [AgentTurnPassResult]
        let toolNames: Set<String>
        var requests: [AgentTurnPassRequest] = []
        var generationCount = 0
        var producerActive = false
        var activeDispatches = 0
        var maximumConcurrentDispatches = 0
        var dispatched: [String] = []
        var effects: [String] = []
        var joinCancellation: [Bool] = []
        var reviews: [String] = []
        var instructions: [String] = []
        var ownerInstructions: [String] = []
        var toolResponses: [(String, String)] = []
        var discardedAttempts = 0
        var restoredPasses = 0
        var assistantPasses: [AgentTurnPassResult] = []
        var postVerificationRequests = 0
        var reasoningRecoveryRequests = 0
        var reasoningRecoveryAllowed = false
        var generationFailure: Error?
        var generationFailures: [Int: Error] = [:]
        var dispatchFailure: Error?
        var joinGate: JoinGate?
        var completionReviews: [AgentRuntime.CompletionReview] = []
        var toolPassReviews: [String] = []
        var toolPassReviewResults: [AgentRuntime.CompletionReview]?
        var dispatchResults: [String: String] = [:]
        var postVerificationReview: AgentRuntime.PostVerificationFinalizationReview = .unavailable(["No verified result"])

        init(passes: [AgentTurnPassResult], toolNames: Set<String> = []) {
            self.passes = passes
            self.toolNames = toolNames
        }

        var adapter: AgentTurnAdapter {
            AgentTurnAdapter(toolNames: toolNames, generate: { [self] request in
                XCTAssertFalse(producerActive, "The previous producer still owns generation")
                XCTAssertEqual(activeDispatches, 0, "Tools must join before another pass")
                generationCount += 1
                requests.append(request)
                producerActive = true
                effects.append("generate \(generationCount)")
                if let failure = generationFailures[generationCount] { throw failure }
                if generationCount == 1, let generationFailure { throw generationFailure }
                guard generationCount <= passes.count else { throw FixtureFailure.exhaustedScript }
                return passes[generationCount - 1]
            }, apply: { [self] event in
                switch event {
                case .instruction(let text), .planningInstruction(let text): instructions.append(text)
                case .ownerInstruction(let text):
                    ownerInstructions.append(text)
                    instructions.append(text)
                case .discardResponseAttempt: discardedAttempts += 1
                case .restoreInterruptedPass: restoredPasses += 1
                case .assistantPass(let pass): assistantPasses.append(pass)
                case .toolResponse(let call, let result): toolResponses.append((call.function.name, result))
                default: break
                }
            }, finishPass: { [self] cancel in
                joinCancellation.append(cancel)
                if let joinGate { await joinGate.wait() }
                producerActive = false
                effects.append("joined \(generationCount)")
            })
        }

        var authority: AgentTurnAuthority {
            AgentTurnAuthority(dispatch: { [self] call in
                XCTAssertFalse(producerActive, "A tool cannot run before the producer is joined")
                let name = call.function.name
                dispatched.append(name)
                activeDispatches += 1
                maximumConcurrentDispatches = max(maximumConcurrentDispatches, activeDispatches)
                effects.append("dispatch \(name) begin")
                defer { activeDispatches -= 1; effects.append("dispatch \(name) end") }
                await Task.yield()
                if let dispatchFailure { throw dispatchFailure }
                return dispatchResults[name] ?? "Result for \(name)"
            }, reviewTextCompletion: { [self] text in
                XCTAssertFalse(producerActive)
                reviews.append(text)
                return completionReviews.isEmpty ? .proceed : completionReviews.removeFirst()
            }, requestPostVerificationFinalization: { [self] in
                postVerificationRequests += 1
                return postVerificationReview
            }, requestReasoningRecovery: { [self] in
                reasoningRecoveryRequests += 1
                return reasoningRecoveryAllowed
            }, reviewToolPassAnswer: toolPassReviewResults == nil ? nil : { [self] text in
                XCTAssertFalse(producerActive)
                toolPassReviews.append(text)
                guard toolPassReviewResults?.isEmpty == false else { return .proceed }
                return toolPassReviewResults!.removeFirst()
            })
        }
    }
}


extension AgentTurnDriverTests {

    func testAnswerLanguageIsTaskScopedAndNumericCodeIsNotMisclassified() {
        XCTAssertEqual(AgentAnswerLanguagePolicy.language(for: "Проверь результат и ответь по-английски."), "en")
        XCTAssertEqual(AgentAnswerLanguagePolicy.language(for: "Проверь результат и ответь по-русски."), "ru")
        XCTAssertFalse(AgentAnswerLanguagePolicy.mismatches("8848 → 8849", expected: "ru"))
        XCTAssertFalse(AgentAnswerLanguagePolicy.mismatches("```swift\nlet message = \"The complete English phrase belongs to source code\"\n```", expected: "ru"))
    }
}

final class AgentHarnessParityTests: XCTestCase {
    func testDefaultUnlimitedAndFiniteConfiguration() async throws {
        XCTAssertEqual(RunToolCallBudget.configuredLimit(0), RunToolCallBudget.unlimited)
        XCTAssertEqual(RunToolCallBudget.configuredLimit(-1), RunToolCallBudget.unlimited)
        XCTAssertEqual(RunToolCallBudget.configuredLimit(300), 300)
        var state = AgentRuntime.AgentState(task: "Work", maximumSteps: RunToolCallBudget.configuredLimit(0))
        let budget = RunToolCallBudget(limit: state.maximumSteps)
        for step in 1...300 {
            try await budget.consume()
            state.currentStep = step
            XCTAssertGreaterThan(AgentActionBudgetPolicy.remainingCalls(in: state), 0)
        }
    }

    func testCompactionUsesConfiguredRatioCappedAtWorkingTarget() {
        XCTAssertFalse(AgentMeasuredTranscriptPolicy.shouldCompact(tokens: 65_535, window: 262_144))
        XCTAssertTrue(AgentMeasuredTranscriptPolicy.shouldCompact(tokens: 65_536, window: 262_144))
        XCTAssertEqual(AgentMeasuredTranscriptPolicy.workingTarget(window: 32_768, ratio: 0.75), 24_576)
        XCTAssertFalse(AgentMeasuredTranscriptPolicy.shouldCompact(tokens: 24_575, window: 32_768, ratio: 0.75))
        XCTAssertTrue(AgentMeasuredTranscriptPolicy.shouldCompact(tokens: 24_576, window: 32_768, ratio: 0.75))
        XCTAssertEqual(AgentMeasuredTranscriptPolicy.workingTarget(window: 262_144, ratio: .nan), 65_536)
        XCTAssertFalse(AgentMeasuredTranscriptPolicy.shouldCompact(tokens: 500_000, window: nil))
    }

    func testOversizedHeadRemainsExactAndSingleResultIsExcerptedAtCompaction() {
        let task = String(repeating: "task ", count: 10_000)
        let messages: [Chat.Message] = [.system("frozen"), .user(task), .tool(String(repeating: "latest ", count: 10_000))]
        let compact = AgentMeasuredTranscriptPolicy.compact(messages, task: task)
        XCTAssertEqual(Array(compact.prefix(2)).map(\.content), ["frozen", task])
        XCTAssertEqual(compact.last?.role, .tool)
        XCTAssertLessThan(compact.last!.content.count, messages.last!.content.count)
        XCTAssertTrue(compact.last!.content.contains("[excerpt shortened]"))
        let gguf = messages.map { GGUFChatMessage(role: $0.role.rawValue, content: $0.content) }
        XCTAssertEqual(AgentMeasuredTranscriptPolicy.compact(gguf, task: task).map(\.content), compact.map(\.content))
    }

    func testLongRunSystemAndLatestObservationsStayVerbatimOnBothRenderers() {
        let task = "Implement the original task verbatim."
        var mlx: [Chat.Message] = [.system("Immutable system\n"), .user(task)]
        var gguf = [GGUFChatMessage(role: "system", content: "Immutable system\n"), .init(role: "user", content: task)]
        for i in 0..<80 {
            let observation = "row \(i) " + String(repeating: "complete observation ", count: 1_000)
            mlx += [.assistant("read \(i)"), .tool(observation, id: "\(i)")]
            gguf += [.init(role: "assistant", content: "read \(i)"), .init(role: "tool", content: observation)]
            let rendered = MLXFullHistoryTranscriptPolicy.modelMessages(from: mlx, aggregateToolResultBytes: 1,
                singleToolResultBytes: 1, preservingPrefix: true)
            XCTAssertEqual(rendered.map(\.content), mlx.map(\.content))
            XCTAssertEqual(GGUFAgentTranscriptPolicy.modelMessages(from: gguf, preservingPrefix: true).map(\.content), gguf.map(\.content))
        }
        let compacted = AgentMeasuredTranscriptPolicy.compact(mlx, task: task)
        let compactGGUF = AgentMeasuredTranscriptPolicy.compact(gguf, task: task)
        XCTAssertLessThan(compacted.count, mlx.count)
        XCTAssertEqual(Array(compacted.prefix(2)).map(\.content), Array(mlx.prefix(2)).map(\.content))
        XCTAssertEqual(Array(compacted.suffix(16)).map(\.content), Array(mlx.suffix(16)).map(\.content))
        XCTAssertEqual(compactGGUF.map(\.content), compacted.map(\.content))
        XCTAssertEqual(compacted[2].role, .user)
        XCTAssertTrue(compacted[2].content.contains("[Earlier exchanges summarized"))
        XCTAssertFalse(compacted.contains { $0.content == AgentMeasuredTranscriptPolicy.maskedObservation })
        AgentMeasuredTranscriptPolicy.appendNotice("Choose another action", to: &mlx)
        XCTAssertEqual(mlx[0].content, "Immutable system\n")
        XCTAssertEqual(mlx[1].content, task)
        XCTAssertTrue(mlx.last?.content.hasSuffix("Choose another action") == true)
    }

    func testRepetitionAcrossChunkBoundariesWithoutNewlines() {
        var detector = AgentPassRepetitionDetector()
        let stream = String(repeating: "I should inspect the same thing again. ", count: 120)
        for character in stream { detector.consume(String(character)) }
        XCTAssertTrue(detector.detected)
    }

    func testDistinctProgressAndShortCommonPhrasesDoNotTriggerRepetition() {
        var detector = AgentPassRepetitionDetector()
        for i in 0..<200 { detector.consume("Analysis step \(i): inspect value \(i * 7) and change case \(i * 11). ") }
        XCTAssertFalse(detector.detected)
        var short = AgentPassRepetitionDetector()
        short.consume("Yes. Yes. Yes.")
        XCTAssertFalse(short.detected)
    }

    func testRepetitionWithoutSentencePunctuationRemainsInactiveAfterTailRollsOver() {
        for prefix in ["", ".", "!", "?"] {
            var detector = AgentPassRepetitionDetector()
            detector.consume(prefix)
            for _ in 0..<2_400 { detector.consume(" synthetic") }
            XCTAssertFalse(detector.detected)
            XCTAssertNil(detector.witness)
        }
    }

    func testRepetitionAfterPunctuationFreePrefixRetainsExactWitness() throws {
        let prefix = "." + String(repeating: " synthetic", count: 1_024)
        let sentence = "I should inspect the same thing again. "
        var detector = AgentPassRepetitionDetector()
        detector.consume(prefix)
        XCTAssertFalse(detector.detected)
        for character in String(repeating: sentence, count: 240) {
            detector.consume(String(character))
        }
        let witness = try XCTUnwrap(detector.witness)
        XCTAssertTrue(detector.detected)
        XCTAssertEqual(witness.onset, prefix.count)
        XCTAssertEqual(witness.period % sentence.count, 0)
    }

    func testRepetitionSentencePunctuationEligibilityIsStableAcrossChunkBoundaries() throws {
        let sentences = [
            "I should inspect the same thing again. ",
            "Нужно снова внимательно проверить этот прежний вариант! ",
            "Cafe\u{301} résumé исследование проверка повторение вопрос? "
        ]
        for sentence in sentences {
            let characters = Array(String(repeating: sentence, count: 240))
            var whole = AgentPassRepetitionDetector()
            whole.consume(String(characters))
            let expected = try XCTUnwrap(whole.witness)
            for width in [1, 7, 255, 256, 257, 1_024] {
                var fragmented = AgentPassRepetitionDetector()
                for offset in stride(from: 0, to: characters.count, by: width) {
                    fragmented.consume(String(characters[offset..<min(offset + width, characters.count)]))
                }
                let actual = try XCTUnwrap(fragmented.witness)
                XCTAssertEqual(actual.period, expected.period)
                XCTAssertEqual(actual.onset, expected.onset)
            }
        }
    }

    func testRepeatedCallsAlwaysReachTheToolAndReturnFreshResults() async throws {
        let gate = MLXAgentToolDispatchGate()
        let call = ToolCall(function: .init(name: "read_file", arguments: ["path": .string("file")]), id: "same")
        for index in 0..<9 {
            let fresh = try await gate.dispatch(call) { _ in "observation \(index)" }
            XCTAssertEqual(fresh, "observation \(index)")
        }
        await gate.noteSuccessfulMutation()
        let fresh = try await gate.dispatch(call) { _ in "after edit" }
        XCTAssertEqual(fresh, "after edit")
    }
}

extension AgentHarnessParityTests {
    func testMeasuredCompactionPreservesStructuredTailAndTask() throws {
        let task = "Original task"
        var messages: [Chat.Message] = [.system("system"), .user(task)]
        var gguf = [GGUFChatMessage(role: "system", content: "system"), .init(role: "user", content: task)]
        for i in 0..<20 {
            let call = ToolCall(function: .init(name: "read_file", arguments: ["path": .string("file\(i)")]), id: "\(i)")
            messages += [.assistant("", toolCalls: [call]), .tool("observation \(i)", id: call.id)]
            var request = GGUFChatMessage(role: "assistant", content: "read \(i)")
            request.toolCalls = [call]
            var response = GGUFChatMessage(role: "tool", content: "observation \(i)")
            response.toolCallID = call.id; response.nativeContent = response.content
            gguf += [request, response]
        }
        let compact = AgentMeasuredTranscriptPolicy.compact(messages, task: task)
        let compactGGUF = AgentMeasuredTranscriptPolicy.compact(gguf, task: task)
        // Every read is the latest version of a different file. A working
        // target must retain them all rather than replace them with summaries.
        XCTAssertEqual(compact.count, messages.count)
        XCTAssertEqual(compact.map(\.content), messages.map(\.content))
        XCTAssertEqual(compactGGUF.map(\.content), gguf.map(\.content))
        XCTAssertEqual(compactGGUF.map(\.toolCalls), gguf.map(\.toolCalls))
        XCTAssertEqual(compactGGUF.map(\.toolCallID), gguf.map(\.toolCallID))
        XCTAssertEqual(Array(compact.prefix(2)).map(\.content), ["system", task])
        XCTAssertFalse(compact.contains { $0.content == AgentMeasuredTranscriptPolicy.maskedObservation })
        XCTAssertEqual(Array(compact.suffix(16)).map(\.content), Array(messages.suffix(16)).map(\.content))
        XCTAssertEqual(Array(compactGGUF.suffix(16)).map(\.toolCallID), Array(gguf.suffix(16)).map(\.toolCallID))
        XCTAssertEqual(Array(compactGGUF.suffix(16)).map(\.toolCalls), Array(gguf.suffix(16)).map(\.toolCalls))
        let beforeNotice = gguf
        AgentMeasuredTranscriptPolicy.appendNotice("Next step", to: &gguf)
        XCTAssertEqual(gguf.count, beforeNotice.count)
        XCTAssertEqual(gguf.dropLast().map(\.content), beforeNotice.dropLast().map(\.content))
        XCTAssertEqual(gguf.map(\.role), beforeNotice.map(\.role))
        XCTAssertEqual(gguf.map(\.toolCalls), beforeNotice.map(\.toolCalls))
        XCTAssertEqual(gguf.map(\.toolCallID), beforeNotice.map(\.toolCallID))
        XCTAssertEqual(gguf.last?.role, "tool")
        XCTAssertEqual(gguf.last?.toolCallID, "19")
        XCTAssertEqual(gguf.last?.content, "observation 19\n\nNext step")
        XCTAssertEqual(gguf.last?.nativeContent, "observation 19\n\nNext step")
        XCTAssertEqual(gguf.first?.content, "system")
    }

    func testFirstPassRecoveryExtendsTheExistingUserTail() {
        var mlx: [Chat.Message] = [.user("task")]
        var gguf = [GGUFChatMessage(role: "user", content: "task")]
        AgentMeasuredTranscriptPolicy.appendNotice("Repetition detected", to: &mlx)
        AgentMeasuredTranscriptPolicy.appendNotice("Repetition detected", to: &gguf)
        XCTAssertEqual(mlx.map { $0.role.rawValue }, ["user"])
        XCTAssertEqual(gguf.map(\.role), ["user"])
        XCTAssertEqual(mlx.last?.content, "task\n\nRepetition detected")
        XCTAssertEqual(gguf.last?.content, "task\n\nRepetition detected")
        XCTAssertTrue(gguf.last?.toolCalls.isEmpty == true)
    }
}




extension AgentHarnessParityTests {
    func testReactiveOverflowUsesRealCountsAndRejectsNonOverflow() {
        let measured = AgentMeasuredTranscriptPolicy.overflowMeasurement(
            GGUFRuntimeError.promptTooLong(tokens: 18_900, context: 18_432))
        XCTAssertEqual(measured?.tokens, 18_900)
        XCTAssertEqual(measured?.limit, 18_432)
        XCTAssertNil(AgentMeasuredTranscriptPolicy.overflowMeasurement(
            GGUFRuntimeError.promptTooLong(tokens: Int.max, context: 18_432)))
        XCTAssertNil(AgentMeasuredTranscriptPolicy.overflowMeasurement(
            GGUFRuntimeError.promptTooLong(tokens: 10, context: 20)))
        XCTAssertNil(AgentMeasuredTranscriptPolicy.overflowMeasurement(
            ChatContentLimitError.contextMemoryShortage(tokens: 10, neededBytes: 20, availableBytes: 1)))
        XCTAssertEqual(AgentMeasuredTranscriptPolicy.overflowMeasurement(
            ChatContentLimitError.agentEffectiveBudgetExceeded(promptTokens: 19_000, budget: 18_000))?.tokens, 19_000)
    }
}


extension AgentTurnDriverTests {
    // Authored synthetic fixtures only; never embed saved conversations here.
    private static let ordinaryReasoningFixtures = [
        """
        Start with the empty state.
        ```swift
        errorMessage = nil
        ```
        A successful validation clears the prior message.
        ```swift
        errorMessage = nil
        ```
        A fresh session also starts without an error.
        ```swift
        errorMessage = nil
        ```
        Clearing the input uses the same assignment.
        ```swift
        errorMessage = nil
        ```
        """,
        """
        Handle the first input after a failure.
        if errorMode { reset(); }
        Then handle the confirmation action.
        if errorMode { reset(); }
        Next consider a keyboard shortcut.
        if errorMode { reset(); }
        Finally consider a replacement value.
        if errorMode { reset(); }
        """,
        """
        First draft of the directory tree.
        Sources/
        ├── State.swift
        └── View.swift
        Second draft keeps both files.
        Sources/
        ├── State.swift
        └── View.swift
        Third draft adds a separate test folder.
        Sources/
        ├── State.swift
        └── View.swift
        Tests/
        └── StateTests.swift
        Final review preserves the source tree.
        Sources/
        ├── State.swift
        └── View.swift
        """,
        """
        First review.
        - Check the empty state.
        - Check the valid state.
        Second review.
        - Check the empty state.
        - Check the valid state.
        Third review.
        - Check the empty state.
        - Check the valid state.
        Final review.
        - Check the empty state.
        - Check the valid state.
        """
    ]

    func testSyntheticCodeTreesAndListsDoNotTriggerRepetition() {
        for (index, text) in Self.ordinaryReasoningFixtures.enumerated() {
            var watchdog = AgentGenerationWatchdogPolicy()
            for character in text + "\n" { watchdog.observe(String(character)) }
            XCTAssertNil(watchdog.streamInterruption, "Synthetic specimen \(index)")
        }
    }

    func testSyntheticDegenerateProseLoopTriggersRepetition() {
        let text = String(repeating: "I should examine this same possibility again. ", count: 240)
        var watchdog = AgentGenerationWatchdogPolicy()
        for character in text { watchdog.observe(String(character)) }
        XCTAssertEqual(watchdog.streamInterruption, .repeatingReasoning(times: 8))
    }

    func testStructuredRepetitionIsNotAProseLoop() {
        let samples = [
            "| row | same value |\n", "- The same checklist entry.\n", "1. The same numbered item.\n",
            "    return value\n", "errorMessage = nil\n", "if errorMode { reset(); }\n",
            "Sources/State.swift\n", "-------------------------\n",
            #"{"name":"write_file","arguments":{"path":"same.swift","content":"same content"}}"#,
            "drwxr-xr-x   3 user staff 96 Oct 12 08:30 Sources/\n"
        ]
        for text in samples {
            var detector = AgentPassRepetitionDetector()
            detector.consume(String(repeating: text, count: 600))
            XCTAssertFalse(detector.detected, text)
        }
        let loop = String(repeating: "I should inspect the same thing again. ", count: 300)
        for text in ["```text\n" + loop + "\n```", "~~~text\n" + loop + "\n~~~"] {
            var detector = AgentPassRepetitionDetector()
            for character in text { detector.consume(String(character)) }
            XCTAssertFalse(detector.detected)
        }
        for prefix in ["<think>Done.</think>", "<tool_call>"] {
            var watchdog = AgentGenerationWatchdogPolicy()
            for character in prefix + loop { watchdog.observe(String(character)) }
            XCTAssertNil(watchdog.streamInterruption)
        }
    }


}




extension AgentTurnDriverTests {
    func testAutomaticAgentOutputUsesRemainingContextInsteadOfAdmissionReserve() throws {
        XCTAssertEqual(try GenerationPolicy.agentOutputLimit(requested: 0, promptTokens: 12_000,
            contextTokens: 65_536), 53_536)
        XCTAssertEqual(try GenerationPolicy.agentOutputLimit(requested: 0, promptTokens: 25_000,
            contextTokens: 32_768), 7_768)
        XCTAssertEqual(try GenerationPolicy.agentOutputLimit(requested: 20_000, promptTokens: 12_000,
            contextTokens: 65_536), 53_536)
        XCTAssertEqual(try GenerationPolicy.agentOutputLimit(requested: 20_000, promptTokens: 25_000,
            contextTokens: 32_768), 7_768)
        XCTAssertNil(try GenerationPolicy.agentOutputLimit(requested: 0, promptTokens: 12_000,
            contextTokens: nil))
        XCTAssertEqual(try GenerationPolicy.agentOutputLimit(requested: 0, promptTokens: 32_767,
            contextTokens: 32_768), 1)
        for prompt in [32_768, 32_769, Int.max] {
            XCTAssertThrowsError(try GenerationPolicy.agentOutputLimit(requested: 0,
                promptTokens: prompt, contextTokens: 32_768)) { error in
                guard case ChatContentLimitError.contextWindowExceeded = error else {
                    return XCTFail("Unexpected exhausted-context error: \(error)")
                }
            }
        }
    }












    func testUnfinishedReasoningDetectionIgnoresCodeExamples() {
        XCTAssertFalse(AgentReasoningRecoveryPolicy.endsInsideReasoning("An inline `<think>` example."))
        XCTAssertFalse(AgentReasoningRecoveryPolicy.endsInsideReasoning("A code example:\n```xml\n<think>\n```"))
        XCTAssertFalse(AgentReasoningRecoveryPolicy.endsInsideReasoning("<think>Thought</think>Answer."))
        XCTAssertTrue(AgentReasoningRecoveryPolicy.endsInsideReasoning("<think>Thought\n```xml\n</think>\n```"))
        XCTAssertTrue(AgentReasoningRecoveryPolicy.endsInsideReasoning("Inspect `</think>` in XML; unfinished", initiallyOpen: true))
        XCTAssertTrue(AgentReasoningRecoveryPolicy.endsInsideReasoning("Inspect `\n</think>\n` then think", initiallyOpen: true))
        XCTAssertFalse(AgentReasoningRecoveryPolicy.endsInsideReasoning("An escaped \\` is literal. </think>READY.", initiallyOpen: true))
        XCTAssertFalse(AgentReasoningRecoveryPolicy.endsInsideReasoning("</think>READY.", initiallyOpen: true))
        XCTAssertTrue(AgentReasoningRecoveryPolicy.endsInsideReasoning("</think>Answer.<think>Again", initiallyOpen: true))
        XCTAssertFalse(AgentReasoningRecoveryPolicy.endsInsideReasoning("<channel|>READY.", initiallyOpen: true))
        XCTAssertFalse(AgentReasoningRecoveryPolicy.endsInsideReasoning("<|channel>thought<channel|>READY."))
        let gemma = GemmaToolProtocol.displayText("<|channel>thoughtA thought<channel|>READY.", thinkingEnabled: true)
        XCTAssertFalse(AgentReasoningRecoveryPolicy.endsInsideReasoning(gemma))
        XCTAssertTrue(AgentReasoningRecoveryPolicy.endsInsideReasoning("<|channel>thoughtUnfinished"))
        XCTAssertTrue(AgentReasoningRecoveryPolicy.endsInsideReasoning("<tool_call>{\"code\":\"<think>\"}", initiallyOpen: true))
    }

    func testToolMarkersNeverCloseUnfinishedReasoning() {
        let thought = "<|channel>thought\nTests pass and the working tree is clean. The task is done; I'll deliver the final answer.\n"
        XCTAssertTrue(AgentReasoningRecoveryPolicy.endsInsideReasoning(thought
            + "<|tool_call>call:terminal{command:<|\"|>git status<|\"|>}<tool_call|>"))
        XCTAssertTrue(AgentReasoningRecoveryPolicy.endsInsideReasoning(thought
            + "<\u{2060}|tool_call>call:terminal{command:git status}<tool_call|>"))
        XCTAssertTrue(AgentReasoningRecoveryPolicy.endsInsideReasoning(thought
            + "<|channel>thought\nThe package is complete.<|tool_call>call:terminal{}"))
        XCTAssertFalse(AgentReasoningRecoveryPolicy.endsInsideReasoning(thought
            + "<channel|>Created the package, passed all tests, and committed the changes."))
        XCTAssertFalse(AgentReasoningRecoveryPolicy.endsInsideReasoning(
            "<think>Ready</think><tool_call>{\"code\":\"<think>\"}"))
    }

    func testExternalReasoningCutSurvivesThinkingOffPresentationRepair() {
        var normalizer = ExternalMLXEngine.OutputNormalizer()
        let transcript = normalizer.consume("<ifm|think_fast>Unfinished thought") + normalizer.finish()
        let presented = MLXAgentThinkingPresentationPolicy.repairedContentAfterPass(
            transcript, presentationThinkingEnabled: false, contentWasEmptyAtPassStart: true)
        XCTAssertEqual(presented, "Unfinished thought")
        XCTAssertFalse(AgentReasoningRecoveryPolicy.endsInsideReasoning(presented),
            "Display-only inspection loses the actual interrupted channel")
        XCTAssertTrue(MLXAgentThinkingPresentationPolicy.endedInsideReasoning(
            presentedPass: presented, transcriptPass: transcript, startsInsideReasoning: false))
        var completed = ExternalMLXEngine.OutputNormalizer()
        let answer = completed.consume("<ifm|think_fast>Done</ifm|think_fast>READY.") + completed.finish()
        XCTAssertFalse(MLXAgentThinkingPresentationPolicy.endedInsideReasoning(
            presentedPass: answer, transcriptPass: answer, startsInsideReasoning: false))
        XCTAssertTrue(MLXAgentThinkingPresentationPolicy.endedInsideReasoning(
            presentedPass: "Native thought", transcriptPass: "Native thought", startsInsideReasoning: true))
    }
}


extension AgentTurnDriverTests {
    @MainActor
    func testBuild276SchemaAndPermissionFailuresReachNextPassWithoutExecutingRejectedTools() async throws {
        actor Calls {
            var names: [String] = []
            func record(_ name: String) { names.append(name) }
            func snapshot() -> [String] { names }
        }
        for backend in [AgentTurnBackend.mlx, .gguf] {
            let calls = Calls()
            let provider = AgentRuntime.ClosureToolProvider(definitions: [
                .init(name: "write_file", description: "Write",
                      arguments: ["path": .init(kind: .string, isRequired: true)], permission: .workspaceMutation),
                .init(name: "terminal", description: "Command", permission: .processExecution),
                .init(name: "read_file", description: "Read", permission: .readOnly),
            ]) { call, _ in
                await calls.record(call.name)
                return .success("unchanged read output\n")
            }
            let loop = AgentRuntime.AgentLoop(toolRuntime: try .init(providers: [provider]),
                                             initialState: .init(task: "Inspect the project"))
            let context = AgentRuntime.ToolExecutionContext(taskID: UUID(), permissionProfile: [.readOnly])
            var observations: [String] = []
            var pass = 0
            let adapter = AgentTurnAdapter(generate: { _ in
                pass += 1
                switch pass {
                case 1: return Self.pass(calls: [Self.call("write_file")])
                case 2:
                    XCTAssertEqual(observations.last, "Error: Missing required tool argument(s): path")
                    return Self.pass(calls: [Self.call("terminal")])
                case 3:
                    XCTAssertEqual(observations.last, "Error: Tool permission denied: \(AgentRuntime.ToolPermission.processExecution.rawValue)")
                    return Self.pass(calls: [Self.call("read_file")])
                case 4:
                    XCTAssertEqual(observations.last, "unchanged read output\n")
                    return Self.pass(text: "Inspected the project.")
                default: throw FixtureFailure.exhaustedScript
                }
            }, apply: { event in
                if case .toolResponse(_, let content) = event { observations.append(content) }
            }, finishPass: { _ in })
            let answer = try await AgentTurnDriver.run(profile: .parent(backend: backend), adapter: adapter,
                authority: .init(dispatch: { call in
                    await loop.execute(.init(call), context: context).content
                }))
            XCTAssertEqual(answer, "Inspected the project.")
            XCTAssertEqual(pass, 4)
            XCTAssertEqual(observations.count, 3)
            XCTAssertTrue(observations.allSatisfy { !$0.contains("[tool-result") && !$0.contains("digest=") })
            let invoked = await calls.snapshot()
            XCTAssertEqual(invoked, ["read_file"])
        }
    }

    @MainActor
    func testBuild276EmptyDenialKeepsOwnerInstructionOnceAcrossBackends() async throws {
        for backend in [AgentTurnBackend.mlx, .gguf] {
            let instruction = "Explain the change instead.\nKeep \"café\" unchanged."
            let provider = AgentRuntime.ClosureToolProvider(definitions: [
                .init(name: "write_file", description: "Write", permission: .workspaceMutation),
            ]) { _, _ in
                await MainActor.run { ApprovalInstructionScope.current?.instruction = instruction }
                throw AgentRuntime.ToolError.permissionDenied("The user declined the operation")
            }
            let loop = AgentRuntime.AgentLoop(toolRuntime: try .init(providers: [provider]),
                                             initialState: .init(task: "Change the file"))
            let recorder = Recorder(passes: [Self.pass(calls: [Self.call("write_file")]),
                                            Self.pass(text: "The file is unchanged.")])
            let answer = try await AgentTurnDriver.run(profile: .parent(backend: backend), adapter: recorder.adapter,
                authority: .init(dispatch: { call in
                    await loop.execute(.init(call), context: .init(taskID: UUID())).content
                }))
            XCTAssertEqual(answer, "The file is unchanged.")
            XCTAssertEqual(recorder.toolResponses.map(\.1), ["Error: Tool permission denied: The user declined the operation"])
            XCTAssertEqual(recorder.ownerInstructions, [ApprovalInstructionScope.modelInstruction(instruction)])
            XCTAssertFalse(recorder.toolResponses.contains { $0.1.contains(instruction) })
            let state = await loop.productionSnapshot()
            XCTAssertEqual(state?.toolHistory.first?.userInstruction, instruction)
        }
    }

    @MainActor
    func testBuild276UnlimitedRecoveryWithBuild284MalformedCallReminderAcrossBackends() async throws {
        for backend in [AgentTurnBackend.mlx, .gguf] {
            let bad: [AgentTurnPassResult] = [Self.pass(),
                Self.pass(text: "unfinished implicit template thought", stop: .length, endedInsideReasoning: true),
                Self.pass(text: "I'll make the file."),
                Self.pass(text: "partial", stop: .length),
                Self.pass(text: "<tool_call>broken", malformed: true)]
            let script = Array(repeating: bad, count: 10).flatMap { $0 }
            let recorder = Recorder(passes: script + [Self.pass(calls: [Self.call("write_file")]),
                Self.pass(), Self.pass(text: "Created and tested the package.")])
            let result = try await AgentTurnDriver.run(profile: .parent(backend: backend, maximumPasses: 1),
                adapter: recorder.adapter, authority: recorder.authority)
            XCTAssertEqual(result, "Created and tested the package.")
            let cycle = Array(repeating: AgentTurnDriver.continuationNudge, count: 4)
                + [Self.unreadableCallReminder]
            XCTAssertEqual(recorder.instructions, Array(repeating: cycle, count: 10).flatMap { $0 }
                + [AgentTurnDriver.continuationNudge])
            XCTAssertEqual(recorder.dispatched, ["write_file"])
            XCTAssertTrue(recorder.requests.allSatisfy { !$0.finalizing && !$0.reasoningDisabled && !$0.reasoningRecovery })
            XCTAssertFalse(recorder.assistantPasses.contains { $0.transcriptText.contains("unfinished") })
            XCTAssertFalse(recorder.assistantPasses.contains { $0.transcriptText.contains("<tool_call>broken") })
            XCTAssertEqual(recorder.postVerificationRequests, 0)
            XCTAssertEqual(recorder.restoredPasses, 0)
        }
    }

    @MainActor
    func testCompletedVisibleAnswersAreNotNudgedForEarlierPromises() async throws {
        XCTAssertEqual(AgentTurnDriver.continuationNudge,
                       "If the task is complete, give the final answer now; otherwise make the next tool call.")
        for backend in [AgentTurnBackend.mlx, .gguf] {
            for answer in [
                "I'll build the package. The build and all tests passed; commit abc123 is recorded.",
                "The package is written, tested, and committed. I'll end with the final answer.",
                "The log contains the text \"I will run the build\".",
            ] {
                let recorder = Recorder(passes: [Self.pass(text: answer)])
                let result = try await AgentTurnDriver.run(profile: .parent(backend: backend),
                    adapter: recorder.adapter, authority: recorder.authority)
                XCTAssertEqual(result, answer)
                XCTAssertEqual(recorder.generationCount, 1)
                XCTAssertTrue(recorder.instructions.isEmpty)
                XCTAssertTrue(recorder.dispatched.isEmpty)
            }
        }
    }

    @MainActor
    func testCompletedTaskMentionInsideReasoningStillNeedsVisibleFinalAnswer() async throws {
        // Actual thought-only output from the GGUF run. It describes
        // completion but never leaves the model's thought channel.
        let thought = "Confirmed — the working tree is clean and the commit is recorded. The library is built, all three tests pass, and the commit message is correct. The task is done; I'll deliver the final answer."
        let final = "Created the package, passed all three tests, and committed the changes."
        for backend in [AgentTurnBackend.mlx, .gguf] {
            let recorder = Recorder(passes: [Self.pass(text: thought, endedInsideReasoning: true),
                Self.pass(text: final)])
            let result = try await AgentTurnDriver.run(profile: .parent(backend: backend),
                adapter: recorder.adapter, authority: recorder.authority)
            XCTAssertEqual(result, final)
            XCTAssertEqual(recorder.generationCount, 2)
            XCTAssertEqual(recorder.instructions, [AgentTurnDriver.continuationNudge])
            XCTAssertTrue(recorder.assistantPasses.isEmpty)
            XCTAssertTrue(recorder.dispatched.isEmpty)
        }
    }

    @MainActor
    func testMalformedThoughtAndToolMarkersAreNotReplayedAfterUnreadableCallReminder() async throws {
        for backend in [AgentTurnBackend.mlx, .gguf] {
            let malformed = "<|channel>thought\nThe task is done; I'll deliver the final answer.\n<\u{2060}|tool_call>call:terminal{command:git status}<tool_call|>"
            // A producer may report false after seeing a tool marker even
            // though that malformed request never closed the thought channel.
            let recorder = Recorder(passes: [Self.pass(text: malformed, malformed: true),
                Self.pass(text: "Created, tested, and committed the package.")])
            let result = try await AgentTurnDriver.run(profile: .parent(backend: backend),
                adapter: recorder.adapter, authority: recorder.authority)
            XCTAssertEqual(result, "Created, tested, and committed the package.")
            XCTAssertEqual(recorder.instructions, [Self.unreadableCallReminder])
            XCTAssertTrue(recorder.assistantPasses.isEmpty)
            XCTAssertTrue(recorder.dispatched.isEmpty)
        }
    }

    @MainActor
    func testParsedCallsDispatchWhileUnfinishedReasoningIsDiscarded() async throws {
        for backend in [AgentTurnBackend.mlx, .gguf] {
            let thought = "<think>Inspect the repository<tool_call>{\"name\":\"terminal\"}"
            let recorder = Recorder(passes: [Self.pass(calls: [Self.call("terminal")], text: thought,
                endedInsideReasoning: AgentReasoningRecoveryPolicy.endsInsideReasoning(thought)),
                Self.pass(text: "The working tree is clean.")])
            let result = try await AgentTurnDriver.run(profile: .parent(backend: backend),
                adapter: recorder.adapter, authority: recorder.authority)
            XCTAssertEqual(result, "The working tree is clean.")
            XCTAssertEqual(recorder.dispatched, ["terminal"])
            XCTAssertEqual(recorder.assistantPasses.count, 1)
            XCTAssertEqual(recorder.assistantPasses.first?.transcriptText, "")
            XCTAssertEqual(recorder.assistantPasses.first?.calls.first?.function.name, "terminal")
            XCTAssertTrue(recorder.instructions.isEmpty)
        }
    }

    @MainActor
    func testBuild276SerialToolsAfterProducerJoinWithoutCompletionGate() async throws {
        let recorder = Recorder(passes: [Self.pass(calls: [Self.call("terminal"), Self.call("terminal")]),
            Self.pass(text: "Finished.")])
        recorder.completionReviews = [.terminalFailure(["obsolete receipt gate"])]
        _ = try await AgentTurnDriver.run(profile: .parent(backend: .mlx), adapter: recorder.adapter, authority: recorder.authority)
        XCTAssertEqual(recorder.dispatched, ["terminal", "terminal"])
        XCTAssertEqual(recorder.maximumConcurrentDispatches, 1)
        XCTAssertTrue(recorder.reviews.isEmpty)
        XCTAssertFalse(recorder.producerActive)
    }

    @MainActor
    func testBuild276UserCorrectionClosesPendingToolPairs() async throws {
        let recorder = Recorder(passes: [Self.pass(calls: [Self.call("write_file"), Self.call("terminal")]), Self.pass(text: "Read only.")])
        let authority = AgentTurnAuthority(dispatch: { call in
            _ = try await recorder.authority.dispatch(call)
            ApprovalInstructionScope.current?.instruction = "Read instead."
            return "Permission declined"
        })
        _ = try await AgentTurnDriver.run(profile: .parent(backend: .mlx), adapter: recorder.adapter, authority: authority)
        XCTAssertEqual(recorder.dispatched, ["write_file"])
        XCTAssertEqual(recorder.toolResponses.count, 2)
        XCTAssertEqual(recorder.ownerInstructions.count, 1)
    }

    /// Harness step 6 (spec 7.1): after a failed call, the calls planned behind it
    /// in the same response are not run; each gets a result saying so, and the
    /// model sees the failure first. Without a harness every call runs as before.
    @MainActor
    func testCallsAfterAFailedCallInTheSameResponseAreNotRun() async throws {
        let recorder = Recorder(passes: [Self.pass(calls: [Self.call("terminal"), Self.call("write_file"), Self.call("terminal")]),
            Self.pass(text: "Finished.")])
        var failed = false
        let authority = AgentTurnAuthority(dispatch: { call in
            _ = try await recorder.authority.dispatch(call)
            failed = true
            return "[exit status 1]"
        }, lastCallFailed: { failed })
        _ = try await AgentTurnDriver.run(profile: .parent(backend: .mlx), adapter: recorder.adapter, authority: authority)
        XCTAssertEqual(recorder.dispatched, ["terminal"])
        XCTAssertEqual(recorder.toolResponses.map(\.0), ["terminal", "write_file", "terminal"])
        XCTAssertEqual(recorder.toolResponses.dropFirst().map(\.1), Array(repeating: AgentTurnDriver.skippedAfterFailure, count: 2))

        let unwatched = Recorder(passes: [Self.pass(calls: [Self.call("terminal"), Self.call("terminal")]), Self.pass(text: "Finished.")])
        _ = try await AgentTurnDriver.run(profile: .parent(backend: .mlx), adapter: unwatched.adapter, authority: AgentTurnAuthority(
            dispatch: { call in _ = try await unwatched.authority.dispatch(call); return "[exit status 1]" }))
        XCTAssertEqual(unwatched.dispatched, ["terminal", "terminal"])
    }

    @MainActor
    func testBuild284ExternalMalformedCallsReceiveUnlimitedUnreadableCallReminders() async throws {
        var attempts = 0
        var nudges: [String] = []
        var joins = 0
        let adapter = AgentTurnAdapter(generate: { _ in
            attempts += 1
            if attempts <= 20 { throw ExternalAgentProtocol.Failure.malformedCall }
            return Self.pass(text: "Finished.")
        }, apply: { event in
            if case .instruction(let text) = event { nudges.append(text) }
        }, finishPass: { _ in joins += 1 })
        let answer = try await AgentTurnDriver.run(profile: .parent(backend: .mlx),
            adapter: adapter, authority: .init(dispatch: { _ in XCTFail("No valid call"); return "" }))
        XCTAssertEqual(answer, "Finished.")
        XCTAssertEqual(nudges, Array(repeating: Self.unreadableCallReminder, count: 20))
        XCTAssertEqual(joins, 21)
    }

    @MainActor
    func testUnreadableCallsAndEmptyRepliesShareOneHarnessStop() async throws {
        let monitor = AgentHarnessRunMonitor(runID: UUID(), owner: UUID(), policy: nil, environment: ["LLMINI_TEST_HOST": "1"])
        var attempts = 0
        var instructions: [String] = []
        let adapter = AgentTurnAdapter(generate: { _ in
            attempts += 1
            if attempts > 7 { throw FixtureFailure.exhaustedScript }
            if attempts.isMultiple(of: 2) { throw ExternalAgentProtocol.Failure.malformedCall }
            return Self.pass()
        }, apply: { event in
            if case .instruction(let text) = event { instructions.append(text) }
        }, finishPass: { _ in })
        do {
            _ = try await AgentTurnDriver.run(profile: .parent(backend: .mlx), adapter: adapter,
                authority: .init(dispatch: { _ in XCTFail("No valid call"); return "" },
                    passFinished: { monitor.passFinished($0, recorder: nil) }))
            XCTFail("The run should stop after seven passes without a call")
        } catch let pause as AgentRepetitionPause {
            XCTAssertTrue(pause.harnessReport?.hasPrefix("no progress (D3): 7 passes in a row without a tool call") == true)
        }
        XCTAssertEqual(attempts, 7)
        XCTAssertEqual(instructions.filter { $0 == Self.unreadableCallReminder }.count, 3)
        XCTAssertTrue(instructions.contains(AgentHarnessMessages.noToolCall(count: 3)))
    }

    @MainActor
    func testBuild276ExternalErrorJoinsAndStopsWithoutRetry() async throws {
        let recorder = Recorder(passes: [])
        recorder.generationFailure = FixtureFailure.exhaustedScript
        do {
            _ = try await AgentTurnDriver.run(profile: .parent(backend: .mlx), adapter: recorder.adapter, authority: recorder.authority)
            XCTFail("Expected runtime failure")
        } catch { XCTAssertTrue(error is FixtureFailure) }
        XCTAssertEqual(recorder.generationCount, 1)
        XCTAssertEqual(recorder.joinCancellation, [true])
        XCTAssertFalse(recorder.producerActive)
    }

    @MainActor
    func testBuild276CancellationNeverDispatchesReturnedCall() async throws {
        let recorder = Recorder(passes: [Self.pass(calls: [Self.call("terminal")], stop: .cancelled)])
        do {
            _ = try await AgentTurnDriver.run(profile: .parent(backend: .mlx), adapter: recorder.adapter, authority: recorder.authority)
            XCTFail("Expected cancellation")
        } catch is CancellationError { }
        XCTAssertTrue(recorder.dispatched.isEmpty)
        XCTAssertFalse(recorder.producerActive)
    }
}


extension AgentTurnDriverTests {
    @MainActor
    func testPlanFreshnessReminderIsAppendedOnlyAtNextPromptTailAcrossBackends() async throws {
        for backend in [AgentTurnBackend.mlx, .gguf] {
            var state = AgentRuntime.AgentState(task: "Build the package")
            state.planningEnabledStorage = true
            var messages: [Chat.Message] = [.system("Frozen instructions"), .user(state.task)]
            var gguf = messages.map { GGUFChatMessage(role: $0.role.rawValue, content: $0.content) }
            var previousPrompt: [String] = []
            var passes = 0
            var reminders = 0
            let adapter = AgentTurnAdapter(generate: { _ in
                let prompt = backend == .mlx ? messages.map(\.content) : gguf.map(\.content)
                XCTAssertEqual(Array(prompt.prefix(previousPrompt.count)), previousPrompt,
                               "Every prior prompt byte must remain at the same history position")
                XCTAssertEqual(prompt.first, "Frozen instructions")
                previousPrompt = prompt
                defer { passes += 1 }
                if passes == 0 { return Self.pass(calls: [Self.call("update_plan")]) }
                if passes <= 3 {
                    XCTAssertFalse(prompt.contains(AgentPlanning.freshnessReminder))
                    return Self.pass(calls: [Self.call("terminal")])
                }
                XCTAssertEqual(prompt.last, AgentPlanning.freshnessReminder + "\n" + AgentPlanning.checklist(state))
                return Self.pass(text: "Package built and tested.")
            }, apply: { event in
                switch event {
                case .assistantPass(let pass):
                    messages.append(.assistant(pass.transcriptText, toolCalls: pass.calls))
                    gguf.append(.init(role: "assistant", content: pass.transcriptText))
                case .toolResponse(let call, let result):
                    messages.append(.tool(result, id: call.id))
                    gguf.append(.init(role: "tool", content: result))
                case .planningInstruction(let text):
                    reminders += 1
                    messages.append(.user(text))
                    gguf.append(.init(role: "user", content: text))
                default: break
                }
            }, finishPass: { _ in })
            let authority = AgentTurnAuthority(dispatch: { call in
                let now = Date()
                let text = call.function.name == "update_plan"
                    ? #"[{"step":"Build","status":"in_progress"}]"# : "done"
                AgentPlanning.record(.init(callID: UUID(), toolName: call.function.name,
                    content: text, error: nil, startedAt: now, finishedAt: now, attempt: 1,
                    wasTruncated: false, providerWasInvoked: true), in: &state)
                return text
            }, planFreshnessReminder: { AgentPlanning.takeFreshnessReminder(in: &state) })
            _ = try await AgentTurnDriver.run(profile: .parent(backend: backend), adapter: adapter, authority: authority)
            XCTAssertEqual(passes, 5)
            XCTAssertEqual(reminders, 1)
        }
    }
}


extension AgentTurnDriverTests {
    @MainActor
    func testMissingPlanReminderReachesNextPassOncePerBoundaryAfterThreeActionsAcrossBackends() async throws {
        for backend in [AgentTurnBackend.mlx, .gguf] {
            let store = AgentRuntime.StateStore(state: {
                var state = AgentRuntime.AgentState(task: "Build the package")
                state.planningEnabledStorage = true
                return state
            }())
            var messages: [String] = ["Frozen instructions", "Build the package"]
            var previousPrompt: [String] = []
            var passes = 0
            var reminderCount = 0
            let adapter = AgentTurnAdapter(generate: { _ in
                XCTAssertEqual(Array(messages.prefix(previousPrompt.count)), previousPrompt)
                previousPrompt = messages
                let snapshot = await store.snapshot()
                XCTAssertEqual(messages.filter { $0 == AgentPlanning.missingPlanReminder }.count, passes / 3)
                XCTAssertEqual(snapshot.planActionsWithoutPlanStorage ?? 0, passes)
                defer { passes += 1 }
                return passes < 10 ? Self.pass(calls: [Self.call("read_file")]) : Self.pass(text: "Finished.")
            }, apply: { event in
                switch event {
                case .assistantPass: messages.append("model call")
                case .toolResponse(_, let result): messages.append(result)
                case .planningInstruction(let text):
                    reminderCount += 1
                    messages.append(text)
                default: break
                }
            }, finishPass: { _ in })
            let authority = AgentTurnAuthority(dispatch: { call in
                let result = AgentRuntime.ToolResult(callID: UUID(), toolName: call.function.name,
                    content: "fresh observation", error: nil, startedAt: .now, finishedAt: .now,
                    attempt: 1, wasTruncated: false, providerWasInvoked: true)
                _ = await store.record(result)
                return result.content
            }, planFreshnessReminder: { await store.takePlanFreshnessReminder() })
            let answer = try await AgentTurnDriver.run(profile: .parent(backend: backend),
                adapter: adapter, authority: authority)
            XCTAssertEqual(answer, "Finished.")
            XCTAssertEqual(reminderCount, 3)
        }
    }

    @MainActor
    func testTrivialQuestionDoesNotCreateTailPlan() async throws {
        var state = AgentRuntime.AgentState(task: "What is 2 + 2?")
        state.planningEnabledStorage = true
        var messages: [Chat.Message] = [.system("Frozen"), .user(state.task)]
        var delivery = AgentPlanning.Delivery()
        let adapter = AgentTurnAdapter(generate: { _ in
            delivery.deliver(AgentPlanning.injection(state), into: &messages)
            XCTAssertFalse(messages.contains { $0.content.contains(AgentPlanning.planHeader) })
            return Self.pass(text: "4")
        }, apply: { _ in XCTFail("No tail, actions or reminder needed") }, finishPass: { _ in })
        let answer = try await AgentTurnDriver.run(profile: .parent(backend: .mlx), adapter: adapter,
            authority: .init(dispatch: { _ in XCTFail("No tool needed"); return "" },
                             planFreshnessReminder: { AgentPlanning.takeMissingPlanReminder(in: &state) }))
        XCTAssertEqual(answer, "4")
        XCTAssertNil(state.planCreatedStorage)
        XCTAssertEqual(messages.count, 2)
    }
}

extension AgentTurnDriverTests {
    @MainActor func testMidPassMessagePreservesFinishedBatchAnswersVisiblyAndContinuesAcrossBackends() async throws {
        for backend in [AgentTurnBackend.mlx, .gguf] {
            var pending: String?
            var dispatched: [String] = [], recorded: [String] = [], messages: [String] = []
            var passes = 0
            let question = "What stage are you at?"
            let adapter = AgentTurnAdapter(generate: { _ in
                defer { passes += 1 }
                switch passes {
                case 0:
                    pending = question
                    return Self.pass(calls: [Self.call("first"), Self.call("sibling")], text: "Inspecting both files.")
                case 1:
                    XCTAssertEqual(dispatched, ["first", "sibling"])
                    XCTAssertTrue(messages.last?.contains(question) == true)
                    return Self.pass(text: "I am checking the remaining tests.")
                case 2:
                    XCTAssertTrue(recorded.contains("I am checking the remaining tests."))
                    return Self.pass(calls: [Self.call("next")])
                default: return Self.pass(text: "All requested work is finished.")
                }
            }, apply: { event in
                switch event {
                case .assistantPass(let pass): recorded.append(pass.visibleText)
                case .ownerInstruction(let text): messages.append(text)
                default: break
                }
            }, finishPass: { _ in })
            let answer = try await AgentTurnDriver.run(profile: .parent(backend: backend), adapter: adapter,
                authority: .init(dispatch: { call in
                    dispatched.append(call.function.name)
                    return "done"
                }, steeringBoundary: {
                    guard let value = pending else { return nil }
                    pending = nil
                    return ChatController.steeringInstruction([value])
                }))
            XCTAssertEqual(answer, "All requested work is finished.")
            XCTAssertEqual(dispatched, ["first", "sibling", "next"])
            XCTAssertTrue(recorded.contains("Inspecting both files."))
            XCTAssertEqual(messages.count, 1)
            XCTAssertEqual(passes, 4)
        }
    }

    @MainActor func testSteeringFlagEndsAfterCallOnlyResponse() async throws {
        var pending = true, passes = 0
        let adapter = AgentTurnAdapter(generate: { _ in
            defer { passes += 1 }
            return passes == 0 ? Self.pass(calls: [Self.call("read_file")]) : Self.pass(text: "Finished.")
        }, apply: { event in
            if case .instruction(let text) = event { XCTAssertFalse(text.contains("after answering")) }
        }, finishPass: { _ in })
        let answer = try await AgentTurnDriver.run(profile: .parent(backend: .mlx), adapter: adapter,
            authority: .init(dispatch: { _ in "read" }, steeringBoundary: {
                guard pending else { return nil }; pending = false
                return ChatController.steeringInstruction(["Check the next file"])
            }))
        XCTAssertEqual(answer, "Finished.")
        XCTAssertEqual(passes, 2)
        var state = AgentRuntime.AgentState(task: "Inspect")
        state.steeringCorrectionsStorage = [.init(id: UUID(), text: "Check the next file", appliedAfterStep: 0)]
        XCTAssertTrue(state.steeringPromptSuffix.contains("already delivered"))
        XCTAssertFalse(state.steeringPromptSuffix.contains("answer briefly"))
    }

    @MainActor func testCorrectionDeliveredAfterWholePassChangesNextAction() async throws {
        var pending = false, passes = 0, actions: [String] = [], correction = ""
        let adapter = AgentTurnAdapter(generate: { _ in
            defer { passes += 1 }
            if passes == 0 { pending = true; return Self.pass(calls: [Self.call("inspect"), Self.call("read")]) }
            if passes == 1 {
                XCTAssertTrue(correction.contains("Use the compact layout"))
                return Self.pass(calls: [Self.call("compact_layout")], text: "I will use the compact layout.")
            }
            return Self.pass(text: "The compact layout is ready.")
        }, apply: { event in
            if case .ownerInstruction(let text) = event { correction = text }
        }, finishPass: { _ in })
        _ = try await AgentTurnDriver.run(profile: .parent(backend: .mlx), adapter: adapter,
            authority: .init(dispatch: { call in actions.append(call.function.name); return "done" }, steeringBoundary: {
                guard pending else { return nil }; pending = false
                return ChatController.steeringInstruction(["Use the compact layout"])
            }))
        XCTAssertEqual(actions, ["inspect", "read", "compact_layout"])
        XCTAssertFalse(correction.contains("JSON"))
    }
}

extension AgentTurnDriverTests {
    @MainActor func testCancelledGenerationCheckpointsActiveTimeAndNestedApprovalExclusion() async throws {
        final class Time: @unchecked Sendable {
            let lock = NSLock(); var value: TimeInterval = 0
            func now() -> TimeInterval { lock.withLock { value } }
            func advance(_ delta: TimeInterval) { lock.withLock { value += delta } }
        }
        let time = Time(), clock = AgentPlanning.ActiveClock(now: { time.now() })
        var state = AgentRuntime.AgentState(task: "Build")
        state.planningEnabledStorage = true; state.planCreatedStorage = true
        state.tasks = [.init(title: "Build", status: .running)]
        let store = AgentRuntime.StateStore(state: state, planningClock: clock)
        var checkpoint: AgentRuntime.AgentState?
        let adapter = AgentTurnAdapter(generate: { _ in
            time.advance(200)
            let nested = AgentTurnAdapter(generate: { _ in
                XCTAssertTrue(AgentPlanning.activeClock === clock)
                try await ToolExecutionDeadlineScope.withSuspended { time.advance(900) }
                return Self.pass(text: "Inspected.")
            }, apply: { _ in }, finishPass: { _ in })
            _ = try await AgentTurnDriver.run(profile: .parent(backend: .mlx), adapter: nested,
                authority: .init(dispatch: { _ in "done" }))
            throw CancellationError()
        }, apply: { _ in }, finishPass: { _ in })
        do {
            _ = try await AgentTurnDriver.run(profile: .parent(backend: .mlx), adapter: adapter,
                authority: .init(dispatch: { _ in "done" }), activeClock: clock,
                checkpointActiveTime: { checkpoint = await store.snapshot() })
            XCTFail("Scripted cancellation must propagate")
        } catch is CancellationError { }
        time.advance(800)
        let saved = try XCTUnwrap(checkpoint)
        XCTAssertEqual(saved.planActiveSecondsSinceReminderStorage, 200)
        let restored = try JSONDecoder().decode(AgentRuntime.AgentState.self, from: JSONEncoder().encode(saved))
        XCTAssertEqual(restored.planActiveSecondsSinceReminderStorage, 200)
    }
}

extension AgentTurnDriverTests {
    @MainActor
    func testNoCommandsKeepsFileSiblingsAndSendsOneTailNoticeAcrossBackends() async throws {
        for backend in [AgentTurnBackend.mlx, .gguf] {
            var disabled = false
            var state = AgentRuntime.AgentState(task: "Save the synthetic fixture")
            state.lastAccessModeNoticeStorage = CommandHandlingPolicy.noticeKey(.askEveryTime, commandsDisabled: false)
            let loop = AgentRuntime.AgentLoop(toolRuntime: try .init(providers: []), initialState: state)
            let recorder = Recorder(passes: [Self.pass(calls: [Self.call("terminal"), Self.call("write_file")]),
                Self.pass(text: "The synthetic fixture was saved.")])
            var dispatched: [String] = []
            _ = try await AgentTurnDriver.run(profile: .parent(backend: backend), adapter: recorder.adapter,
                authority: .init(dispatch: { call in
                    dispatched.append(call.function.name)
                    if call.function.name == "terminal" { disabled = true; return CommandHandlingPolicy.refusalMessage }
                    return "Saved fixture"
                }, reviewTextCompletion: { _ in .proceed }, planFreshnessReminder: {
                    await loop.takeAccessModeNotice(.askEveryTime, commandsDisabled: disabled)
                }))
            XCTAssertEqual(dispatched, ["terminal", "write_file"])
            XCTAssertEqual(recorder.toolResponses.map(\.0), dispatched)
            XCTAssertEqual(recorder.instructions.filter { $0.contains(CommandHandlingPolicy.refusalInstruction) }.count, 1)
            XCTAssertTrue(recorder.ownerInstructions.isEmpty)
            let snapshot = await loop.productionSnapshot()
            let saved = try XCTUnwrap(snapshot)
            let restored = try JSONDecoder().decode(AgentRuntime.AgentState.self, from: JSONEncoder().encode(saved))
            let resumed = AgentRuntime.AgentLoop(toolRuntime: try .init(providers: []), initialState: restored)
            let duplicate = await resumed.takeAccessModeNotice(.askEveryTime, commandsDisabled: true)
            XCTAssertNil(duplicate, "Resume must retain delivery of the command-mode notice")
        }
    }
}

extension AgentTurnDriverTests {
    @MainActor
    private func checkGenerationStartSteering(backend: AgentTurnBackend, arrivesAfterStart: Bool) async throws {
        var canonical: [Chat.Message] = [.system("Frozen system bytes: café"), .user("Inspect the fixture")]
        var pending: String?, passes = 0, deliveries = 0
        var actions: [String] = []
        let question = "What stage are you at?"
        func proof(_ rows: [Chat.Message]) throws -> Data {
            let encoder = JSONEncoder(); encoder.outputFormatting = [.sortedKeys]
            let values = rows.compactMap(AgentPromptCacheTranscript.Row.init)
            XCTAssertEqual(values.count, rows.count)
            return try encoder.encode(values)
        }
        var savedBoundary: (@MainActor @Sendable () async throws -> String?)?
        let adapter = AgentTurnAdapter(generate: { request in
            let index = passes; passes += 1
            let prefix = canonical
            let prefixBytes = try proof(prefix)
            var rendered = canonical
            if index == 1, !arrivesAfterStart { pending = question }
            while let tail = try await request.preGeneration?() {
                rendered.append(.user(tail))
            }
            XCTAssertEqual(try proof(Array(rendered.prefix(prefix.count))), prefixBytes,
                "All preceding roles, text, call IDs and arguments must stay byte-identical")
            savedBoundary = request.preGeneration
            if index == 0 { return Self.pass(calls: [Self.call("inspect")]) }
            if index == 1 {
                if arrivesAfterStart {
                    pending = question
                    XCTAssertFalse(rendered.contains { $0.content.contains(question) })
                    return Self.pass(calls: [Self.call("finish_current")])
                }
                XCTAssertTrue(rendered.last?.content.contains(question) == true)
                return Self.pass(text: "I am checking the remaining tests.")
            }
            if index == 2 {
                XCTAssertTrue(canonical.contains { $0.content.contains(question) })
                if arrivesAfterStart { return Self.pass(text: "I am checking the remaining tests.") }
                return Self.pass(calls: [Self.call("continue_task")])
            }
            return Self.pass(text: "The original task is finished.")
        }, apply: { event in
            switch event {
            case .ownerInstruction(let text): canonical.append(.user(text)); deliveries += 1
            case .instruction(let text): canonical.append(.user(text))
            case .assistantPass(let pass): canonical.append(.assistant(pass.transcriptText, toolCalls: pass.calls))
            case .toolResponse(let call, let result): canonical.append(.tool(result, id: call.id))
            default: break
            }
        }, finishPass: { _ in })
        let result = try await AgentTurnDriver.run(profile: .parent(backend: backend), adapter: adapter,
            authority: .init(dispatch: { call in actions.append(call.function.name); return "done" }, steeringBoundary: {
                guard let message = pending else { return nil }
                pending = nil
                return ChatController.steeringInstruction([message])
            }))
        XCTAssertEqual(result, "The original task is finished.")
        XCTAssertEqual(deliveries, 1)
        XCTAssertEqual(actions, arrivesAfterStart ? ["inspect", "finish_current"] : ["inspect", "continue_task"])
        XCTAssertEqual(passes, 4)
        pending = "A later message"
        let stale = try await savedBoundary?()
        XCTAssertNil(stale); XCTAssertEqual(pending, "A later message")
    }

    @MainActor
    func testMessageDuringPreparationReachesSamePassWithoutChangingPrefix() async throws {
        for backend in [AgentTurnBackend.mlx, .gguf] {
            try await checkGenerationStartSteering(backend: backend, arrivesAfterStart: false)
        }
    }

    @MainActor
    func testMessageAfterGenerationStartWaitsForNextBoundary() async throws {
        for backend in [AgentTurnBackend.mlx, .gguf] {
            try await checkGenerationStartSteering(backend: backend, arrivesAfterStart: true)
        }
    }
}

extension AgentTurnDriverTests {
    @MainActor
    func testDeliverNowCancelsOnlyPassKeepsCompleteCallsAndDrainsMessagesOnce() async throws {
        for backend in [AgentTurnBackend.mlx, .gguf] {
            for phase in ["prefill", "reasoning", "memory wait"] {
                var control: AgentPassControl?, stale: AgentPassControl?
                var pending: [String] = [], deliveries: [String] = [], actions: [String] = []
                var passes = 0, entered = false, joins: [Bool] = [], recorded: [AgentTurnPassResult] = []
                let adapter = AgentTurnAdapter(generate: { _ in
                    passes += 1
                    if passes == 1 {
                        entered = true
                        if phase == "reasoning" { AgentPassScope.current?.record([Self.call("complete_before_interrupt")]) }
                        while true { try await Task.sleep(for: .milliseconds(10)) }
                    }
                    XCTAssertEqual(deliveries.count, 1)
                    XCTAssertTrue(deliveries[0].contains("First message"))
                    XCTAssertLessThan(try XCTUnwrap(deliveries[0].range(of: "First message")?.lowerBound),
                        try XCTUnwrap(deliveries[0].range(of: "Third message")?.lowerBound))
                    return Self.pass(text: "The original task is finished.")
                }, apply: { event in
                    if case .ownerInstruction(let text) = event { deliveries.append(text) }
                    if case .assistantPass(let pass) = event { recorded.append(pass) }
                }, finishPass: { joins.append($0) }, onPassControl: { value in
                    control = value; if let value { stale = value }
                }, interruptedPass: { capture, _ in
                    AgentTurnPassResult(calls: capture.calls, transcriptText: phase == "reasoning" ? "<think>Partial thought</think>" : "",
                        visibleText: "", stop: .cancelled, wasInterrupted: true)
                })
                let task = Task { @MainActor in
                    try await AgentTurnDriver.run(profile: .parent(backend: backend), adapter: adapter,
                        authority: .init(dispatch: { call in actions.append(call.function.name); return "done" }, steeringBoundary: {
                            guard !pending.isEmpty else { return nil }; let values = pending; pending = []
                            return ChatController.steeringInstruction(values)
                        }))
                }
                for _ in 0..<100 where !entered { try await Task.sleep(for: .milliseconds(5)) }
                XCTAssertTrue(entered)
                pending = ["First message", "Second message", "Third message"]
                let first = try XCTUnwrap(control)
                XCTAssertTrue(first.interrupt()); XCTAssertFalse(first.interrupt())
                let answer = try await task.value
                XCTAssertEqual(answer, "The original task is finished.")
                XCTAssertEqual(passes, 3); XCTAssertEqual(deliveries.count, 1); XCTAssertTrue(pending.isEmpty)
                XCTAssertEqual(actions, phase == "reasoning" ? ["complete_before_interrupt"] : [])
                XCTAssertEqual(joins, [true, false, false]); XCTAssertTrue(recorded.first?.wasInterrupted == true)
                XCTAssertFalse(first.interrupt()); XCTAssertFalse(try XCTUnwrap(stale).interrupt())
            }
        }
    }

    @MainActor
    func testDeliverNowFinishRaceKeepsReturnedCallsAndRealStopStillWins() async throws {
        for stop in [false, true] {
            var control: AgentPassControl?, task: Task<String, Error>?
            var passes = 0, pending = false, deliveries = 0, actions: [String] = []
            let adapter = AgentTurnAdapter(generate: { _ in
                passes += 1
                if passes == 1 { AgentPassScope.current?.record([Self.call("finished_call")]) }
                return passes == 1 ? Self.pass(calls: [Self.call("finished_call")]) : Self.pass(text: "Finished.")
            }, apply: { event in if case .ownerInstruction = event { deliveries += 1 } }, finishPass: { _ in
                if passes == 1 {
                    pending = true; XCTAssertTrue(control?.interrupt() == true)
                    if stop { task?.cancel() }
                }
            }, onPassControl: { control = $0 })
            task = Task { @MainActor in
                try await AgentTurnDriver.run(profile: .parent(backend: .mlx), adapter: adapter,
                    authority: .init(dispatch: { actions.append($0.function.name); return "done" }, steeringBoundary: {
                        guard pending else { return nil }; pending = false
                        return ChatController.steeringInstruction(["Keep working"])
                    }))
            }
            do {
                _ = try await XCTUnwrap(task).value
                XCTAssertFalse(stop); XCTAssertEqual(actions, ["finished_call"]); XCTAssertEqual(deliveries, 1)
            } catch is CancellationError { XCTAssertTrue(stop); XCTAssertTrue(actions.isEmpty); XCTAssertEqual(deliveries, 0) }
            XCTAssertNil(control)
        }
    }

    func testInterruptedPrefixNeverRepairsIncompleteCallsOrExecutesExamples() throws {
        let valid = #"<llmmini_tool_calls>[{"name":"read_file","arguments":{"path":"a.txt"}}]</llmmini_tool_calls>"#
        let incomplete = #"<llmmini_tool_calls>[{"name":"write_file","arguments":{"path":"b.txt","content":"unfinished"#
        XCTAssertEqual(AgentCompletedCallPrefix.calls(in: valid + incomplete, tools: []).map(\.function.name), ["read_file"])
        XCTAssertTrue(AgentCompletedCallPrefix.calls(in: incomplete + DefaultToolProtocol.closing, tools: []).isEmpty)
        let repeated = AgentCompletedCallPrefix.calls(in: valid + valid + incomplete, tools: [])
        XCTAssertEqual(repeated.count, 2); XCTAssertNotEqual(repeated.first?.id, repeated.last?.id)
        let gemma = #"<|tool_call>call:read_file{path:<|"|>a.txt<|"|>}<tool_call|>"#
        XCTAssertEqual(AgentCompletedCallPrefix.calls(in: gemma + #"<|tool_call>call:write_file{content:<|"|>partial"#, tools: [], nativeGemma: true).map(\.function.name), ["read_file"])
        XCTAssertTrue(AgentCompletedCallPrefix.calls(in: "<think>" + gemma, tools: [], nativeGemma: true).isEmpty)
        let xml = #"<tool_call><function=read_file><parameter=path>a.txt</parameter></function></tool_call>"#
        XCTAssertTrue(AgentCompletedCallPrefix.calls(in: "```\n" + xml, tools: []).isEmpty)
        XCTAssertTrue(AgentCompletedCallPrefix.calls(in: "> " + xml, tools: []).isEmpty)
        XCTAssertTrue(AgentCompletedCallPrefix.calls(in: "    " + xml, tools: []).isEmpty)
        XCTAssertEqual(AgentCompletedCallPrefix.calls(in: "`closed code`\n" + valid, tools: []).count, 1)
        XCTAssertTrue(AgentCompletedCallPrefix.calls(in: "```\n" + valid, tools: []).isEmpty)
        XCTAssertEqual(AgentCompletedCallPrefix.calls(in: xml + "<tool_call><function=write_file>", tools: []).map(\.function.name), ["read_file"])
    }

    func testInterruptedPrefixDoesNotPromoteQuotedXMLExamplesToCalls() {
        let function = #"<function=write_file><parameter=path>notes.txt</parameter><parameter=content>example</parameter></function>"#
        let miniCPM = #"<function name="write_file"><param name="path">notes.txt</param><param name="content">example</param></function>"#
        let json = #"<tool_call>{"name":"write_file","arguments":{"path":"notes.txt","content":"example"}}</tool_call>"#
        for envelope in [function, miniCPM, "<tool_call>" + function + "</tool_call>", json] {
            for (opening, closing) in [("\"", "\""), ("'", "'"), ("“", "”"), ("‘", "’")] {
                for body in [envelope, envelope + "\n" + envelope, "Use this " + envelope,
                             "The owner's example is " + envelope] {
                    let example = "Example: " + opening + body + closing + "\nThe next call is unfinished: <tool_call>"
                    XCTAssertTrue(AgentCompletedCallPrefix.calls(in: example, tools: []).isEmpty, example)
                }
                for body in [envelope, envelope + "\n" + envelope] {
                    let example = "Example word" + opening + body + closing
                    XCTAssertTrue(AgentCompletedCallPrefix.calls(in: example, tools: []).isEmpty, example)
                }
                if opening != "'" {
                    for introduction in ["Example word", "例如"] {
                        let example = introduction + opening + "Use this " + envelope + "\n" + envelope + closing
                        XCTAssertTrue(AgentCompletedCallPrefix.calls(in: example, tools: []).isEmpty, example)
                    }
                }
            }
        }
    }

    func testInterruptedPrefixPreservesLiveCallsAroundExcludedExamples() {
        let read = #"<tool_call><function=read_file><parameter=path>before.txt</parameter></function></tool_call>"#
        let example = #"<tool_call><function=write_file><parameter=path>notes.txt</parameter><parameter=content>example</parameter></function></tool_call>"#
        let search = #"<function=search><parameter=query>after</parameter></function>"#
        for excluded in ["Example: \"" + example + "\"", "Example: \"Use this " + example + "\"",
                         "Example: 'Use the owner's " + example + "'", "`" + example + "`", "> " + example,
                         "    " + example, "\t" + example, "```xml\n" + example + "\n```",
                         "<think>" + example + "</think>"] {
            let raw = read + "\n" + excluded + "\n" + search + "\n<tool_call><function=write_file>"
            let calls = AgentCompletedCallPrefix.calls(in: raw, tools: [])
            XCTAssertEqual(calls.map(\.function.name), ["read_file", "search"], excluded)
            XCTAssertEqual(calls.first?.function.arguments["path"], .string("before.txt"))
            XCTAssertEqual(calls.last?.function.arguments["query"], .string("after"))
        }
    }

    func testInterruptedPrefixKeepsLiveCallsAfterClosedQuotationsAndApostrophes() {
        let call = #"<function=read_file><parameter=path>a.txt</parameter></function>"#
        for prefix in ["I'll inspect the owner's file: ", "The 15\" display is ready: ",
                       "\"A closed quotation\" now ", "'A closed quotation' now ", "‘A closed quotation’ now ",
                       "`\"an unmatched quote in inline code` now ",
                       "```text\n\"an unmatched quote in fenced code\n```\n",
                       "<think>\"an unmatched quote in reasoning</think>\n"] {
            let calls = AgentCompletedCallPrefix.calls(in: prefix + call, tools: [])
            XCTAssertEqual(calls.map(\.function.name), ["read_file"], prefix)
        }
    }
}

final class AgentExactCycleTests: XCTestCase {
    func testRequiredPeriodsStopWithin128TokensOfTheThreshold() throws {
        for period in [1, 5, 200, 512] {
            var detector = AgentExactCycleDetector<Int>()
            let threshold = max(3072, period * 16)
            for index in 0..<(threshold + 128) {
                _ = detector.consume(index % period)
                if detector.detected != nil { break }
            }
            let witness = try XCTUnwrap(detector.detected)
            XCTAssertEqual(witness.period, period)
            XCTAssertEqual(witness.onset, 0)
            XCTAssertEqual(witness.cut, period)
            XCTAssertGreaterThanOrEqual(witness.end, threshold)
            XCTAssertLessThan(witness.end, threshold + 128)
        }
    }
    func testRetainedAnchorSurvivesMoreThanFourMiBOfRepeatedBytes() throws {
        let detector = AgentRetainedCycleDetector<Int>()
        let prefix = "Safe prefix 🦊 "
        // A single token spelling can dwarf a byte tape. Only the first-cycle
        // end's bounded suffix is needed; later repeats must not evict it.
        let unit = String(repeating: "x", count: 4096)
        for index in 0..<3072 {
            _ = detector.consume(7, text: (index == 0 ? prefix : "") + unit)
        }
        let witness = try XCTUnwrap(detector.detected)
        XCTAssertEqual(witness.period, 1)
        XCTAssertEqual(detector.cutByte, (prefix + unit).utf8.count)
        XCTAssertEqual(detector.retainedText, prefix + unit)
    }
    func testExactNegativesKeepThirtyThousandNonrepeatingReasoningTokens() {
        for shape in 0..<5 {
            var detector = AgentExactCycleDetector<Int>()
            for index in 0..<30000 {
                let unit: Int
                switch shape {
                case 0: unit = index
                case 1: unit = index % 513
                case 2: unit = index % 5 == 4 ? index : index % 5
                case 3: unit = index % 200 == 199 ? index : index % 200
                default: unit = (index &* 1664525 &+ 1013904223) & 0x7fffffff
                }
                _ = detector.consume(unit)
            }
            XCTAssertNil(detector.detected, "shape \(shape)")
        }
        var short = AgentExactCycleDetector<Int>()
        for _ in 0..<3071 { _ = short.consume(0) }
        XCTAssertNil(short.detected)
    }
}


extension AgentExactCycleTests {
    func testAllZonesChunkBoundariesAndStrictRetention() throws {
        let complete = #"<tool_call><function=read_file><parameter=path>a.txt</parameter></function></tool_call>"#
        for opening in ["Normal prefix\n", "<think>Reasoning prefix ", "<ifm|think>Reasoning prefix ",
            #"<llmmini_tool_calls>[{"name":"write_file","arguments":{"content":""#,
            "<tool_call><function=write_file><parameter=content>"] {
            for width in [1, 127, 129, 25000] {
                let capture = AgentPassCapture()
                let stream = AgentRepetitionStream(capture: capture)
                let raw = complete + opening + String(repeating: "abcde", count: 3000)
                let chars = Array(raw)
                for offset in stride(from: 0, to: chars.count, by: width) {
                    if stream.consumeText(String(chars[offset..<min(chars.count, offset + width)])) { break }
                }
                let repeated = try XCTUnwrap(capture.repetition)
                XCTAssertEqual(repeated.receipt.detector, "exact")
                XCTAssertEqual(repeated.receipt.period, 5)
                XCTAssertTrue(repeated.parsePrefix.hasPrefix(complete + opening))
                XCTAssertLessThanOrEqual(repeated.parsePrefix.count, complete.count + opening.count + 5)
                let pass = try AgentRepetitionRetention.pass(capture, tools: [], nativeGemma: false, external: false)
                XCTAssertEqual(pass.calls.map(\.function.name), ["read_file"])
                XCTAssertFalse(pass.visibleText.contains("<function="))
                XCTAssertFalse(pass.visibleText.contains("\"content\""))
                if opening.contains("think") { XCTAssertEqual(repeated.receipt.zone, "reasoning") }
                else if opening.contains("function") || opening.contains("llmmini") { XCTAssertEqual(repeated.receipt.zone, "tool_arguments") }
                else { XCTAssertEqual(repeated.receipt.zone, "answer") }
            }
        }
    }

    func testSimilarCodeTablesLockfilesHashesAndNonrepeatingReasoningRemainUncut() {
        let code = (0..<1000).map { "func update\($0)() { errorMessage = nil; version = \($0) }\n" }.joined()
        let table = (0..<500).map { "| row \($0) | value \($0 * 37) |\n" }.joined()
        let lock = (0..<700).map { "package-\($0) version \($0).0.1 integrity \($0 * 7919)\n" }.joined()
        var seed: UInt64 = 17
        let blob = String((0..<40000).map { _ -> Character in
            seed = seed &* 6364136223846793005 &+ 1
            return Array("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/")[Int(seed >> 32) % 64]
        })
        for text in [code, table, lock, blob, "<think>" + code + table + lock] {
            let capture = AgentPassCapture()
            // The length of one answer has its own limit and its own tests; here: nothing repeats.
            let stream = AgentRepetitionStream(capture: capture, answerLimit: 0)
            XCTAssertFalse(stream.consumeText(text))
            XCTAssertNil(capture.repetition)
        }
    }

    // MARK: A loop of numbered lines

    /// Detect repeated code blocks even when each displayed line has a new number.
    func testALoopOfNumberedLinesIsCutWithinItsFirstLines() throws {
        let block = [".background(Color.orange)", ".cornerRadius(30)", "}", ".frame(height: 60)", ".font(.largeTitle)",
                     ".foregroundColor(.white)", ".frame(maxWidth: .infinity)"]
        var lines = ["Now let me write the SwiftUI application:", ""]
        lines += (1...135).map { "\($0) | let value\($0 * 7 % 13) = compute(\($0 % 5), label: \"row \($0 % 11)\")" }
        lines += (136...205).map { "\($0) | \(block[($0 - 136) % 7])" }
        lines += (206...7_382).map { "\($0) | }" }
        let capture = AgentPassCapture()
        let stream = AgentRepetitionStream(capture: capture)
        var fed = 0
        for line in lines {
            fed += 1
            if stream.consumeText(line + "\n") { break }
        }
        let repeated = try XCTUnwrap(capture.repetition)
        XCTAssertEqual(repeated.receipt.detector, "numbered-lines")
        XCTAssertEqual(repeated.receipt.period, 7)
        XCTAssertLessThanOrEqual(fed, 2 + 135 + AgentNumberedLineLoopDetector.lines, "Cut in the block's first 64 lines, not after 7,000")
        // What is kept ends with the first copy of the block; nothing of the loop after it.
        XCTAssertTrue(repeated.retained.hasSuffix("142 | .frame(maxWidth: .infinity)\n"), String(repeated.retained.suffix(80)))
        XCTAssertFalse(repeated.retained.contains("143 | "))

        // The tail alone: "N | }".
        let tail = AgentPassCapture()
        let tailStream = AgentRepetitionStream(capture: tail)
        var tailFed = 0
        for number in 206...7_382 {
            tailFed += 1
            if tailStream.consumeText("\(number) | }\n") { break }
        }
        XCTAssertEqual(tailFed, AgentNumberedLineLoopDetector.lines)
        XCTAssertEqual(tail.repetition?.receipt.period, 1)
        XCTAssertEqual(tail.repetition?.retained, "206 | }\n")

        // The same loop inside a tool call's JSON arguments, where a line break is "\n" in two characters.
        let inside = AgentPassCapture()
        let insideStream = AgentRepetitionStream(capture: inside)
        let arguments = #"{"path":"App.swift","content":""# + (1...400).map { "\($0) | }\\n" }.joined()
        XCTAssertTrue(insideStream.consumeText(arguments))
        XCTAssertEqual(inside.repetition?.receipt.detector, "numbered-lines")
    }

    func testNumberedCodeCountingDataAndListsAreNotALoop() {
        // A file quoted with its line numbers: lines repeat here and there, never with a period.
        let quoted = (1...600).map { number -> String in
            let body = number % 9 == 0 ? "}" : number % 14 == 0 ? "" : "let item\(number * 31 % 97) = make(\(number % 7))"
            return "\(number) | \(body)\n"
        }.joined()
        // Data that only counts has no line numbers in front.
        let records = (1...500).map { #"{"id": \#($0), "name": "user \#($0)"},"# + "\n" }.joined()
        let plain = (1...2_000).map { "\($0)\n" }.joined()
        let list = (1...300).map { "\($0). TODO\n" }.joined()
        let csv = (1...500).map { "\($0),0,0\n" }.joined()
        // Fewer numbered lines than the detector needs, even if they are all the same.
        let short = (1..<AgentNumberedLineLoopDetector.lines).map { "\($0) | }\n" }.joined() + "done\n"
        // A break in the numbering starts over.
        let restarted = (1...60).map { "\($0) | }\n" }.joined() + (1...60).map { "\($0) | }\n" }.joined()
        for text in [quoted, records, plain, list, csv, short, restarted] {
            let capture = AgentPassCapture()
            let stream = AgentRepetitionStream(capture: capture)
            _ = stream.consumeText(text)
            XCTAssertNotEqual(capture.repetition?.receipt.detector, "numbered-lines", String(text.prefix(40)))
        }
        XCTAssertNil(AgentNumberedLineLoopDetector.numbered("let x = 12 | 3"))
        XCTAssertEqual(AgentNumberedLineLoopDetector.numbered("  136 | }")?.number, 136)
        XCTAssertEqual(AgentNumberedLineLoopDetector.numbered("136|}")?.body, "}")
        // Rows of data that begin with their index are not read_file's shape.
        XCTAssertNil(AgentNumberedLineLoopDetector.numbered("7\tcode"))
        XCTAssertNil(AgentNumberedLineLoopDetector.numbered("7: 0"))
        let rows = (1...300).map { "\($0)\t0\n" }.joined() + (1...300).map { "\($0): 0\n" }.joined()
        let capture = AgentPassCapture()
        _ = AgentRepetitionStream(capture: capture).consumeText(rows)
        XCTAssertNotEqual(capture.repetition?.receipt.detector, "numbered-lines")
    }

    // MARK: Per-pass answer limit

    func testAPassIsCutAtItsAnswerLimitAndItsReasoningIsNotCounted() throws {
        let capture = AgentPassCapture()
        let stream = AgentRepetitionStream(capture: capture, renderedSuffix: "<think>", answerLimit: 50)
        var token = 0
        func feed(_ text: String) -> Bool { token += 1; return stream.consumeToken(token, text: text) }
        // Reasoning three times as long as the limit: its limit is the user's, not this one.
        for index in 0..<150 { XCTAssertFalse(feed("thought\(index) ")) }
        XCTAssertFalse(feed("</think>"))
        var stoppedAt: Int?
        for index in 0..<200 where stoppedAt == nil { if feed("word\(index) ") { stoppedAt = index } }
        let stopped = try XCTUnwrap(stoppedAt)
        XCTAssertTrue((45...55).contains(stopped), "cut near the 50th answer token, was \(stopped)")
        let repeated = try XCTUnwrap(capture.repetition)
        XCTAssertTrue(repeated.receipt.reachedLimit)
        XCTAssertEqual(repeated.receipt.detector, AgentRepetitionReceipt.lengthDetector)
        XCTAssertEqual(repeated.receipt.zone, "answer")
        let pass = try AgentRepetitionRetention.pass(capture, tools: [], nativeGemma: false, external: false)
        XCTAssertTrue(pass.wasInterrupted)
        XCTAssertTrue(pass.transcriptText.contains("word0 "))
        XCTAssertTrue(pass.transcriptText.hasSuffix(AgentRepetitionRetention.lengthCutMark))
    }

    /// GGUF spells Inkling's thinking block after the stream has read the token: the engine says which channel it is.
    func testReasoningTheEngineNamesIsNotCountedAsAnswer() {
        let capture = AgentPassCapture()
        let stream = AgentRepetitionStream(capture: capture, answerLimit: 50)
        XCTAssertFalse(stream.consumeToken(1, text: "<|content_thinking|>", reasoning: true))
        for index in 0..<400 { XCTAssertFalse(stream.consumeToken(index + 2, text: "thought\(index) ", reasoning: true)) }
        XCTAssertNil(capture.repetition)
        var cut = false
        for index in 0..<60 where !cut { cut = stream.consumeToken(index + 500, text: "word\(index) ", reasoning: false) }
        XCTAssertTrue(cut)
        XCTAssertEqual(capture.repetition?.receipt.reachedLimit, true)
        XCTAssertTrue(AgentRepetitionRetention.lengthCutMark.contains("8192 tokens"))
        XCTAssertTrue(AgentRepetitionRetention.lengthCutMark.contains("in parts"))
    }

    func testThePassCutAtItsLimitLeavesOnlyItsHeadInTheHistory() throws {
        let capture = AgentPassCapture()
        let stream = AgentRepetitionStream(capture: capture, answerLimit: 2_000)
        var stopped = false
        for index in 0..<2_100 where !stopped { stopped = stream.consumeToken(index + 1, text: "word\(index) ") }
        XCTAssertTrue(stopped)
        let pass = try AgentRepetitionRetention.pass(capture, tools: [], nativeGemma: false, external: false)
        XCTAssertLessThanOrEqual(pass.transcriptText.count,
            AgentRepetitionRetention.lengthCutHeadCharacters + AgentRepetitionRetention.lengthCutMark.count)
        XCTAssertTrue(pass.transcriptText.hasPrefix("word0 word1 "))
        XCTAssertFalse(pass.transcriptText.contains("word1999"))
        XCTAssertTrue(pass.calls.isEmpty)
    }

    func testNoAnswerLimitWhenItIsTurnedOffAndTheDefaultIsEightThousand() {
        XCTAssertEqual(AgentHarnessConfiguration.default.detectors.passAnswerTokens, 8_192)
        let capture = AgentPassCapture()
        let stream = AgentRepetitionStream(capture: capture, answerLimit: 0)
        for index in 0..<9_000 { XCTAssertFalse(stream.consumeToken(index + 1, text: "w\(index) ")) }
        XCTAssertNil(capture.repetition)
        // A text path without token ids counts its bytes as tokens.
        let text = AgentPassCapture()
        let textStream = AgentRepetitionStream(capture: text, answerLimit: 100)
        var cut = false
        for index in 0..<200 where !cut { cut = textStream.consumeText("piece\(index) ") }
        XCTAssertTrue(cut)
        XCTAssertEqual(text.repetition?.receipt.reachedLimit, true)
    }

    func testToolPayloadLargerThanRetentionNeverLeaksAndPreopenedThoughtNeverDispatches() throws {
        let fake = #"<tool_call><function=write_file><parameter=path>fake</parameter><parameter=content>x</parameter></function></tool_call>"#
        let capture = AgentPassCapture()
        let stream = AgentRepetitionStream(capture: capture, renderedSuffix: "<think>")
        XCTAssertTrue(stream.consumeText(fake + String(repeating: "z", count: 13000)))
        XCTAssertTrue(AgentRepetitionRetention.calls(capture, tools: [], nativeGemma: false).isEmpty)
        let large = AgentPassCapture()
        let source = #"Visible prefix <tool_call><function=write_file><parameter=content>"# + String(repeating: "private payload ", count: 6000)
        large.recordRepetition(.init(detector: "exact", period: 1, cycles: 3072, unitsCut: 3071,
            unit: "tokens", zone: "tool_arguments", cutByte: source.utf8.count),
            retained: AgentStoppedPassCapture.suffix(source), parsePrefix: source, completePrefix: true)
        let pass = try AgentRepetitionRetention.pass(large, tools: [], nativeGemma: false, external: false)
        XCTAssertFalse(pass.transcriptText.contains("private payload"))
        XCTAssertTrue(pass.calls.isEmpty)
    }

    func testTypedPositionedXMLCallIsKeptOnlyOnce() throws {
        let tools: [ToolSpec] = [["type": "function", "function": ["name": "read_file", "parameters": ["type": "object", "properties": ["line_count": ["type": "integer"]]]]]]
        let raw = "<tool_call><function=read_file><parameter=line_count>10</parameter></function></tool_call>"
        let capture = AgentPassCapture()
        capture.recordPositioned(ToolCall(function: .init(name: "read_file", arguments: ["line_count": .int(10)]), id: "stable"), end: raw.utf8.count)
        capture.recordRepetition(.init(detector: "exact", period: 1, cycles: 3072, unitsCut: 3071,
            unit: "tokens", zone: "answer", cutByte: raw.utf8.count), retained: raw, parsePrefix: raw, completePrefix: true)
        let calls = AgentRepetitionRetention.calls(capture, tools: tools, nativeGemma: false)
        XCTAssertEqual(calls.count, 1)
        XCTAssertEqual(calls.first?.id, "stable")
    }

    @MainActor
    func testThirdStrikeAndResumeUseDurableLedgerWithoutFalseProgress() async throws {
        let runtime = try AgentRuntime.ToolRuntime(providers: [])
        var state = AgentRuntime.AgentState(task: "fixture")
        for strike in 1...2 {
            let loop = AgentRuntime.AgentLoop(toolRuntime: runtime, initialState: state)
            let count = await loop.noteRepetitiveGeneration(passID: UUID(), startedAtProgress: 0,
                receipt: "fixture", history: "kept \(strike)")
            XCTAssertEqual(count, strike)
            let snapshot = await loop.productionSnapshot()
            state = try JSONDecoder().decode(AgentRuntime.AgentState.self,
                from: JSONEncoder().encode(try XCTUnwrap(snapshot)))
        }
        let loop = AgentRuntime.AgentLoop(toolRuntime: runtime, initialState: state)
        var passes = 0, instructions: [String] = []
        let adapter = AgentTurnAdapter(generate: { _ in
            passes += 1
            let capture = try XCTUnwrap(AgentPassScope.current)
            let detector = AgentRepetitionStream(capture: capture)
            XCTAssertTrue(detector.consumeText(String(repeating: "0", count: 13000)))
            throw CancellationError()
        }, apply: { event in if case .instruction(let text) = event { instructions.append(text) } },
        finishPass: { _ in }, interruptedPass: { capture, _ in
            try AgentRepetitionRetention.pass(capture, tools: [], nativeGemma: false, external: false)
        })
        do {
            _ = try await AgentTurnDriver.run(profile: .parent(backend: .mlx), adapter: adapter,
                authority: .init(dispatch: { _ in XCTFail("Incomplete call executed"); return "" },
                    generationProgress: { await loop.productionSnapshot()?.successfulGenerationProgressStorage ?? 0 },
                    recordRepetition: { id, progress, receipt, history in
                        await loop.noteRepetitiveGeneration(passID: id, startedAtProgress: progress, receipt: receipt.trace, history: history)
                    }, takeRepetitionInstruction: { await loop.takeGenerationRecoveryInstruction() }))
            XCTFail("Third strike must pause")
        } catch is AgentRepetitionPause { }
        XCTAssertEqual(passes, 1)
        XCTAssertEqual(instructions, [AgentRepetitionReceipt.instruction])
        let snapshot = await loop.productionSnapshot()
        let saved = try XCTUnwrap(snapshot)
        XCTAssertEqual(saved.repetitiveGenerationPassesStorage, 3)
        XCTAssertTrue(saved.generationRecoveryPendingStorage == true)
        XCTAssertEqual(saved.generationRecoveryTextStorage, "0")
    }
}


extension AgentExactCycleTests {
    func testExistingEightCycleProseDetectorStillCutsBeforeCharacterFallback() throws {
        let capture = AgentPassCapture()
        let stream = AgentRepetitionStream(capture: capture)
        XCTAssertTrue(stream.consumeText(String(repeating: "I should examine this same possibility again. ", count: 240)))
        let repeated = try XCTUnwrap(capture.repetition)
        XCTAssertEqual(repeated.receipt.detector, "prose")
        XCTAssertGreaterThanOrEqual(repeated.receipt.cycles, 8)
        XCTAssertLessThan(repeated.parsePrefix.count, 1025)
    }

    func testOnlyNewSuccessfulProviderResultsResetRepetitionLedger() async throws {
        var initial = AgentRuntime.AgentState(task: "fixture")
        initial.repetitiveGenerationPassesStorage = 2
        let store = AgentRuntime.StateStore(state: initial)
        for (name, outcome, error, invoked) in [
            ("update_plan", AgentRuntime.ToolOutcomeKind.succeeded, nil, true),
            ("read_file", .declined, AgentRuntime.ToolError.permissionDenied("fixture"), false),
            ("read_file", .failed, .providerFailure("fixture"), true),
            ("read_file", .succeeded, nil, false)] {
            let call = AgentRuntime.ToolCall(name: name, arguments: [:])
            _ = await store.preparingTool(call)
            let result = AgentRuntime.ToolResult(callID: call.id, toolName: name, content: "fixture",
                error: error, startedAt: .now, finishedAt: .now, attempt: 1, wasTruncated: false,
                outcomeKind: outcome, providerWasInvoked: invoked)
            let state = await store.record(result, forTaskID: initial.id)
            XCTAssertEqual(state.repetitiveGenerationPassesStorage, 2)
        }
        let call = AgentRuntime.ToolCall(name: "read_file", arguments: [:])
        _ = await store.preparingTool(call)
        let result = AgentRuntime.ToolResult(callID: call.id, toolName: "read_file", content: "Actual read",
            error: nil, startedAt: .now, finishedAt: .now, attempt: 1, wasTruncated: false,
            outcomeKind: .succeeded, providerWasInvoked: true)
        var state = await store.record(result, forTaskID: initial.id)
        XCTAssertEqual(state.repetitiveGenerationPassesStorage, 0)
        XCTAssertEqual(state.successfulGenerationProgressStorage, 1)
        _ = await store.noteRepetitiveGeneration(passID: UUID(), startedAtProgress: 1, receipt: "fixture", history: "kept")
        state = await store.record(result, forTaskID: initial.id)
        XCTAssertEqual(state.repetitiveGenerationPassesStorage, 1, "A replayed receipt is not fresh work")
        XCTAssertEqual(state.successfulGenerationProgressStorage, 1)
    }
}


extension AgentExactCycleTests {
    func testRawThoughtChannelsNeverAuthorizeCallsAndDisplayKeepsReasoningAliases() throws {
        for opener in ["<|channel>thought", "<ifm|think>", "<analysis>"] {
            let capture = AgentPassCapture()
            let monitor = AgentRepetitionStream(capture: capture)
            let fake = "<tool_call><function=read_file><parameter=path>fake</parameter></function></tool_call>"
            XCTAssertTrue(monitor.consumeText(opener + fake + String(repeating: "01234", count: 2600)))
            let pass = try AgentRepetitionRetention.pass(capture, tools: [], nativeGemma: false, external: false)
            XCTAssertTrue(pass.calls.isEmpty)
            XCTAssertFalse(pass.reasoningText.isEmpty)
            XCTAssertTrue(pass.transcriptText.hasPrefix("<think>"))
            XCTAssertTrue(pass.transcriptText.contains("</think>"))
        }
        for opener in ["<|channel>final", "</think>"] {
            let monitor = AgentRepetitionStream(capture: AgentPassCapture())
            let raw = opener + String(repeating: "I should examine this same possibility again. ", count: 120)
            for (index, char) in raw.enumerated() {
                XCTAssertFalse(monitor.consumeToken(index, text: String(char)), "Explicit answer must keep the old prose exemption")
            }
        }
    }

    @MainActor
    func testStoppedPreparationDoesNotConsumeDurableRecoveryTail() async throws {
        var state = AgentRuntime.AgentState(task: "fixture")
        state.generationRecoveryPendingStorage = true
        state.generationRecoveryTextStorage = "Retained thought"
        state.repetitiveGenerationPassesStorage = 2
        let store = AgentRuntime.StateStore(state: state)
        var instructions = 0, acknowledgements = 0
        let adapter = AgentTurnAdapter(generate: { _ in throw CancellationError() }, apply: { event in
            if case .instruction = event { instructions += 1 }
        }, finishPass: { _ in })
        do {
            _ = try await AgentTurnDriver.run(profile: .parent(backend: .mlx), adapter: adapter,
                authority: .init(dispatch: { _ in "" }, takeRepetitionInstruction: {
                    await store.takeGenerationRecoveryInstruction().1
                }, acknowledgeRepetitionInstruction: {
                    acknowledgements += 1; _ = await store.acknowledgeGenerationRecovery()
                }))
            XCTFail("Preparation was stopped")
        } catch is CancellationError { }
        XCTAssertEqual(instructions, 1); XCTAssertEqual(acknowledgements, 0)
        let saved = await store.snapshot()
        XCTAssertEqual(saved.repetitiveGenerationPassesStorage, 2)
        XCTAssertTrue(saved.generationRecoveryPendingStorage == true)
        XCTAssertEqual(saved.generationRecoveryTextStorage, "Retained thought")
    }
}

extension AgentTurnDriverTests {
    func testSharedScannerProtectsLiteralClosersAcrossEveryConsumer() throws {
        for literal in ["</function></tool_call>", "{ incomplete source", "🙂e\u{301}中文", "<![CDATA[</parameter></function></tool_call>]]>"] {
            let call = "<tool_call><function=write_file><parameter=content>" + literal + "</parameter></function></tool_call>"
            let extraction = FunctionXMLToolCallPolicy.extract(from: call)
            XCTAssertEqual(extraction.calls.count, 1, literal)
            let expected = literal.hasPrefix("<![CDATA[") ? String(literal.dropFirst(9).dropLast(3)) : literal
            XCTAssertEqual(extraction.calls.first?.function.arguments["content"], .string(expected))
            XCTAssertEqual(extraction.remainingText, "")
            XCTAssertEqual(ToolCallMarkupPresentationPolicy.visibleText(call), "")
            XCTAssertEqual(AgentCompletedCallPrefix.calls(in: call, tools: []).first?.function.arguments["content"], .string(expected))
        }
    }

    func testSharedScannerNeverRepairsMalformedOrNestedArguments() {
        for body in ["<parameter=x>one</param>", "<parameter=x>one</parameter><parameter=x>two</parameter>",
                     "<function=read_file></function>", "<parameter=x><![CDATA[unfinished"] {
            let text = "<tool_call><function=write_file>" + body + "</function></tool_call>"
            XCTAssertTrue(FunctionXMLToolCallPolicy.extract(from: text).calls.isEmpty, text)
            XCTAssertTrue(AgentCompletedCallPrefix.calls(in: text, tools: []).isEmpty, text)
        }
    }

    func testSharedScannerProtocolCorpusAndAllUnicodeChunkBoundaries() {
        func spans<S: ToolCallScanning>(_ scanner: S.Type, _ text: String) -> [ToolCallScanner.Span] {
            scanner.scan(text, toolNames: ["read_file"], initiallyInsideReasoning: false)
        }
        let payload = #"{"name":"read_file","arguments":{"path":"🙂é中文</tool_call>"}}"#
        for (opening, closing) in ToolCallMarkup.wrappingEnvelopes {
            let text = "Before\n" + opening + payload + closing + "\nAfter"
            XCTAssertEqual(spans(ToolCallScanner.self, text).count, 1, opening)
            for cut in text.indices {
                // Each prefix is what a streamed consumer actually sees. No prefix
                // may execute a call whose real structural closer has not arrived.
                let prefix = String(text[..<cut])
                let complete = spans(ToolCallScanner.self, prefix).filter(\.complete)
                if !prefix.contains(payload + closing) { XCTAssertTrue(complete.isEmpty, prefix) }
                let joined = prefix + text[cut...]
                XCTAssertEqual(ToolCallMarkupPresentationPolicy.visibleText(joined), "Before\n\nAfter")
            }
        }
    }

    func testSharedScannerLargeMalformedJSONAndManyCallsOnOneLine() {
        let malformed = String(repeating: "[", count: 100_000) + "🙂"
        XCTAssertTrue(ToolCallScanner.scan(malformed).isEmpty)
        let call = "<function=read_file><parameter=path>a.txt</parameter></function>"
        let text = String(repeating: call, count: 2_000)
        XCTAssertEqual(ToolCallScanner.scan(text).count, 2_000)
        XCTAssertEqual(FunctionXMLToolCallPolicy.extract(from: text).calls.count, 2_000)
    }
}

extension AgentTurnDriverTests {
    func testGGUFJSONAndATEMUseSharedLiteralSafeEnvelopeScanner() throws {
        for literal in ["</llmini_tool_call>", "</atem:parameter></atem:invoke></atem:function_calls>", "&amp;🙂\n\"quoted\""] {
            let call = ToolCall(function: .init(name: "write_file", arguments: ["content": .string(literal)]))
            let json = try DefaultToolProtocol.requestText(call)
            XCTAssertEqual(AgentCompletedCallPrefix.calls(in: json, tools: []).first?.function.arguments["content"], .string(literal))
            let atem = try GGUFToolProtocol.atemEnvelope(for: call)
            XCTAssertEqual(GGUFToolProtocol.calls(in: atem).first?.function.arguments["content"], .string(literal))
            XCTAssertEqual(AgentCompletedCallPrefix.calls(in: atem, tools: []).first?.function.arguments["content"], .string(literal))
            XCTAssertTrue(GGUFToolProtocol.calls(in: "Example: `" + atem + "`").isEmpty)
        }
        let whitespace = "<atem:function_calls><atem:invoke  name=\"read_file\" ><atem:parameter\nname=\"path\" >\"a.txt\"</atem:parameter></atem:invoke></atem:function_calls>"
        XCTAssertEqual(GGUFToolProtocol.calls(in: whitespace).first?.function.arguments["path"], .string("a.txt"))
        let unclosed = String(repeating: "<tool_call>ordinary ", count: 20_000)
        XCTAssertTrue(ToolCallScanner.scan(unclosed).isEmpty)
    }
}

extension AgentTurnDriverTests {
    func testSharedScannerPreservesQuotedPresentationAndProseBrackets() {
        let call = "<function=read_file><parameter=path>a.txt</parameter></function>"
        for example in ["Example: \"" + call + "\"", "> " + call, "    " + call, "`" + call + "`"] {
            XCTAssertEqual(ToolCallMarkupPresentationPolicy.visibleText(example), example)
        }
        for prefix in ["An unfinished [reference\n", "An unfinished {example\n"] {
            XCTAssertEqual(FunctionXMLToolCallPolicy.extract(from: prefix + call).calls.count, 1)
        }
        let kimi = "functions.read_file:0<|tool_call_argument_begin|>{\"path\":\"a.txt\"}<|tool_call_end|>"
        XCTAssertEqual(ToolCallScanner.scan(kimi).filter(\.complete).count, 1)
        XCTAssertTrue(ToolCallScanner.scan(String(repeating: "functions.", count: 50_000)).isEmpty)
    }
}


extension AgentExactCycleTests {
    func testShortTokenLoopsStopWithin300TokensIncludingAnUnalignedPrefix() throws {
        for period in [1, 2, 4, 8] {
            for prefix in [0, 1, 17, 127] {
                let detector = AgentRetainedCycleDetector<Int>(shortPeriodCoverage: 256)
                for index in 0..<prefix { _ = detector.consume(10_000 + index, text: "prefix ") }
                for index in 0..<300 {
                    if detector.consume(index % period, text: "unit ") != nil { break }
                }
                let witness = try XCTUnwrap(detector.detected)
                XCTAssertEqual(witness.period, period)
                XCTAssertEqual(witness.onset, prefix)
                XCTAssertTrue((256...300).contains(witness.end - prefix))
                XCTAssertNotNil(detector.retainedText)
            }
        }
    }

    func testTokenizedCodeMarkdownAndLongLiteralsDoNotTripShortRule() {
        // Token IDs resemble BPE: separators/indentation are compact tokens,
        // while row names, literal chunks and statements break exact cycles.
        let examples: [[Int]] = [
            (0..<500).flatMap { [42, 42, 42, 198, 1_000 + $0, 198] },
            (0..<500).flatMap { [220, 220, 220, 220, 300, 1_000 + $0, 301, 198] },
            (0..<500).flatMap { [91, 350, 1_000 + $0, 91, 350, 2_000 + $0, 91, 198] },
            (0..<2_000).map { 1_000 + $0 % 257 },
            (0..<100).flatMap { (row: Int) -> [Int] in
                var tokens = Array(repeating: 15, count: 96)
                tokens.append(contentsOf: [1_000 + row, 198])
                return tokens
            }
        ]
        for tokens in examples {
            var detector = AgentExactCycleDetector<Int>(shortPeriodCoverage: 256)
            for token in tokens { _ = detector.consume(token) }
            XCTAssertNil(detector.detected)
        }
    }

    @MainActor
    func testReasoningRepetitionCapsExactlyTheNextPassBudget() async throws {
        let provider = ModelRuntimeProvider(format: .mlx, packageFormat: .mlxSafetensors, kind: .llm,
            capabilities: ModelCapabilities(thinkingControl: .declared))
        let defaults = UserDefaults(suiteName: UUID().uuidString)!
        defaults.set(8_192, forKey: ReasoningBudgetPolicy.limitKey)
        var budgets: [Int?] = []
        var pass = 0
        let adapter = AgentTurnAdapter(generate: { _ in
            budgets.append(ReasoningBudgetPolicy.agentTokens(thinkingEnabled: true, level: .medium,
                provider: provider, defaults: defaults))
            pass += 1
            if pass == 1 {
                let capture = try XCTUnwrap(AgentPassScope.current)
                let stream = AgentRepetitionStream(capture: capture, renderedSuffix: "<think>")
                for _ in 0..<256 { if stream.consumeToken(7, text: "again ") { break } }
                throw CancellationError()
            }
            if pass == 2 { return .init(calls: [ToolCall(function: .init(name: "read_file", arguments: [:]))],
                transcriptText: "", visibleText: "", stop: .stop) }
            return .init(calls: [], transcriptText: "Done", visibleText: "Done", stop: .stop)
        }, apply: { _ in }, finishPass: { _ in }, interruptedPass: { capture, _ in
            try AgentRepetitionRetention.pass(capture, tools: [], nativeGemma: false, external: false)
        })
        _ = try await AgentTurnDriver.run(profile: .parent(backend: .mlx), adapter: adapter,
            authority: .init(dispatch: { _ in "read" }))
        XCTAssertEqual(budgets, [8_192, 1_024, 8_192])
        let external = ModelRuntimeProvider(format: .mlx, packageFormat: .mlxSafetensors, kind: .llm,
            capabilities: .init(thinkingControl: .declared), externalMLX: true)
        XCTAssertEqual(AgentPassScope.$repetitionRetry.withValue(true) {
            ReasoningBudgetPolicy.agentTokens(thinkingEnabled: true, level: .medium, provider: external, defaults: defaults)
        }, 1_024)
        XCTAssertNil(ReasoningBudgetPolicy.agentTokens(thinkingEnabled: true, level: .medium, provider: external, defaults: defaults))
        for current in [512, 8_192, ReasoningBudgetPolicy.unlimited] {
            defaults.set(current, forKey: ReasoningBudgetPolicy.limitKey)
            let budget = AgentPassScope.$repetitionRetry.withValue(true) {
                ReasoningBudgetPolicy.agentTokens(thinkingEnabled: true, level: .medium, provider: provider, defaults: defaults)
            }
            XCTAssertEqual(budget, current == 512 ? 512 : 1_024)
        }
    }
}
