import XCTest
@testable import LLMini

private actor CodingScenarioFixture {
    let root: URL
    private(set) var toolCalls = 0
    private(set) var verificationAttempts = 0

    init(root: URL) {
        self.root = root
    }

    func execute(_ call: AgentRuntime.ToolCall) throws -> AgentRuntime.ToolOutcome {
        toolCalls += 1
        switch call.name {
        case "read_file":
            let path = call.arguments["path"]?.asString() ?? ""
            return .success(
                try String(contentsOf: root.appendingPathComponent(path), encoding: .utf8)
            )
        case "edit_file":
            let path = call.arguments["path"]?.asString() ?? ""
            let stage = call.arguments["stage"]?.asString() ?? ""
            let url = root.appendingPathComponent(path)
            var source = try String(contentsOf: url, encoding: .utf8)
            let replacement = stage == "incorrect"
                ? "return input + 2 // WRONG"
                : "return input + 1"
            if source.contains("BUG") {
                source = source.replacingOccurrences(of: "BUG", with: replacement)
            } else {
                source = source.replacingOccurrences(
                    of: "return input + 2 // WRONG",
                    with: replacement
                )
            }
            try source.write(to: url, atomically: true, encoding: .utf8)
            return .success("OK: edited \(path)")
        case "verify":
            verificationAttempts += 1
            let files = try (0..<3).map { index in
                try String(
                    contentsOf: root.appendingPathComponent("Sources/Feature\(index).swift"),
                    encoding: .utf8
                )
            }
            if files.contains(where: { $0.contains("WRONG") || $0.contains("BUG") }) {
                return .failed(
                    "Sources/Feature2.swift:2: error: expected input + 1\n** TEST FAILED **",
                    error: .providerFailure("TEST FAILED")
                )
            }
            return AgentRuntime.ToolOutcome(
                kind: .succeeded,
                payload: "** TEST SUCCEEDED **",
                error: nil,
                projectCommandReceipt: .init(
                    commandKind: "fixture",
                    action: "test",
                    packageManifestPath: nil,
                    testFilter: nil,
                    processExitStatus: 0,
                    terminationSignal: nil,
                    executedTests: 3,
                    passedTests: 3
                )
            )
        default:
            throw AgentRuntime.ToolError.unknownTool(call.name)
        }
    }

    func metrics() -> (toolCalls: Int, verificationAttempts: Int) {
        (toolCalls, verificationAttempts)
    }
}

/// Deterministic regression/eval gates for the production Agent Harness. These
/// are intentionally model-free so every build exercises long-chain runtime,
/// permissions, crash-state discovery, and bounded trace behavior.
final class AgentHarnessEvalTests: XCTestCase {
    actor Counter {
        var value = 0
        func increment() { value += 1 }
    }

    func testEvalFiftyCallChainCompletesWithinBudgets() async throws {
        let counter = Counter()
        let provider = AgentRuntime.ClosureToolProvider(
            definitions: [
                .init(
                    name: "eval_step",
                    description: "One deterministic evaluation step",
                    arguments: ["index": .init(kind: .integer, isRequired: true)],
                    permission: .readOnly,
                    timeoutSeconds: 2,
                    maximumOutputBytes: 128
                ),
            ]
        ) { call, _ in
            await counter.increment()
            return .success("ok \(call.arguments["index"]?.asInt() ?? -1)")
        }
        let runtime = try AgentRuntime.ToolRuntime(providers: [provider])
        let loop = AgentRuntime.AgentLoop(toolRuntime: runtime)
        let taskID = UUID()
        let initial = AgentRuntime.AgentState(
            id: taskID,
            task: "50-call eval",
            maximumSteps: 50
        )
        let context = AgentRuntime.ToolExecutionContext(
            taskID: taskID,
            permissionProfile: [.readOnly]
        )
        let final: AgentRuntime.AgentState = await loop.run(
            initialState: initial,
            context: context,
            planner: { state in
                AgentRuntime.Plan(
                    summary: "Eval step",
                    tasks: [],
                    actions: [
                        .tool(.init(
                            name: "eval_step",
                            arguments: ["index": .int(state.currentStep + 1)]
                        )),
                    ]
                )
            },
            evaluator: { state, _ in
                if state.currentStep == 50 {
                    return AgentRuntime.Evaluation.finish("passed")
                }
                return AgentRuntime.Evaluation.continue("next")
            }
        )
        XCTAssertEqual(final.stopReason, AgentRuntime.StopReason.success)
        XCTAssertEqual(final.toolHistory.count, 50)
        let completedCalls = await counter.value
        XCTAssertEqual(completedCalls, 50)
    }

    func testEvalThirtySixMultiFileCodingTasksReportReliabilityMetrics() async throws {
        struct ScenarioResult {
            let succeeded: Bool
            let toolCalls: Int
            let toolFailures: Int
            let extraSteps: Int
            let recovered: Bool
            let estimatedTokens: Int
            let duration: TimeInterval
        }

        var results: [ScenarioResult] = []
        for scenario in 0..<36 {
            let startedAt = Date()
            let root = TestFixtureDirectory.root.appendingPathComponent(
                "LLMini-Agent-Eval-\(scenario)-\(UUID().uuidString)",
                isDirectory: true
            )
            let sources = root.appendingPathComponent("Sources", isDirectory: true)
            try FileManager.default.createDirectory(
                at: sources,
                withIntermediateDirectories: true
            )
            defer { try? FileManager.default.removeItem(at: root) }
            for index in 0..<3 {
                try """
                    enum Feature\(index) {
                        static func value(_ input: Int) -> Int { BUG }
                    }
                    """.write(
                        to: sources.appendingPathComponent("Feature\(index).swift"),
                        atomically: true,
                        encoding: .utf8
                    )
            }

            let fixture = CodingScenarioFixture(root: root)
            let provider = AgentRuntime.ClosureToolProvider(
                definitions: [
                    .init(
                        name: "read_file",
                        description: "Read source",
                        arguments: ["path": .init(kind: .string, isRequired: true)],
                        permission: .readOnly
                    ),
                    .init(
                        name: "edit_file",
                        description: "Edit source",
                        arguments: [
                            "path": .init(kind: .string, isRequired: true),
                            "stage": .init(
                                kind: .string,
                                isRequired: true,
                                allowedStringValues: ["correct", "incorrect"]
                            ),
                        ],
                        permission: .workspaceMutation
                    ),
                    .init(
                        name: "verify",
                        description: "Run tests",
                        permission: .processExecution
                    ),
                ]
            ) { call, _ in
                try await fixture.execute(call)
            }
            let runtime = try AgentRuntime.ToolRuntime(providers: [provider])
            let loop = AgentRuntime.AgentLoop(toolRuntime: runtime)
            let taskID = UUID()
            let final = await loop.run(
                initialState: .init(
                    id: taskID,
                    task: "Fix a bug across three Swift files and recover from a failed test",
                    maximumSteps: 12
                ),
                context: .init(taskID: taskID, workspaceRoot: root),
                planner: { state in
                    let actions: [AgentRuntime.PlannedAction]
                    switch state.currentStep {
                    case 0:
                        actions = (0..<3).map { index in
                            .tool(.init(
                                name: "read_file",
                                arguments: ["path": .string("Sources/Feature\(index).swift")]
                            ))
                        }
                    case 3:
                        actions = (0..<3).map { index in
                            .tool(.init(
                                name: "edit_file",
                                arguments: [
                                    "path": .string("Sources/Feature\(index).swift"),
                                    "stage": .string(index == 2 ? "incorrect" : "correct"),
                                ]
                            ))
                        }
                    case 6, 8:
                        actions = [.tool(.init(name: "verify"))]
                    case 7:
                        actions = [.tool(.init(
                            name: "edit_file",
                            arguments: [
                                "path": .string("Sources/Feature2.swift"),
                                "stage": .string("correct"),
                            ]
                        ))]
                    default:
                        actions = [.finish("done")]
                    }
                    return .init(summary: "coding eval", tasks: [], actions: actions)
                },
                evaluator: { state, observations in
                    if observations.contains(where: {
                        $0.projectCommandReceipt?.testSucceeded == true
                    }) {
                        return .finish("fixed and verified")
                    }
                    if state.currentStep == 7 {
                        return .replan("Test failed; repair the diagnostic and retest")
                    }
                    return .continue("continue")
                }
            )
            let fixtureMetrics = await fixture.metrics()
            let minimumSteps = 9
            results.append(ScenarioResult(
                succeeded: final.stopReason == .success,
                toolCalls: fixtureMetrics.toolCalls,
                toolFailures: final.toolHistory.filter {
                    $0.error != nil && $0.toolName != "verify"
                }.count,
                extraSteps: max(0, final.currentStep - minimumSteps),
                recovered: fixtureMetrics.verificationAttempts == 2
                    && final.executionTrace.contains { $0.phase == .recovering },
                estimatedTokens: final.toolHistory.reduce(0) {
                    $0 + max(1, $1.content.utf8.count / 4)
                },
                duration: Date().timeIntervalSince(startedAt)
            ))
        }

        let successes = results.filter(\.succeeded).count
        let recoverySuccesses = results.filter(\.recovered).count
        let failures = results.reduce(0) { $0 + $1.toolFailures }
        let calls = results.reduce(0) { $0 + $1.toolCalls }
        let report = """
            coding_scenarios=\(results.count)
            task_success_rate=\(Double(successes) / Double(results.count))
            tool_call_failure_rate=\(Double(failures) / Double(max(1, calls)))
            mean_extra_steps=\(Double(results.reduce(0) { $0 + $1.extraSteps }) / Double(results.count))
            rollback_recovery_success_rate=\(Double(recoverySuccesses) / Double(results.count))
            mean_estimated_tokens=\(Double(results.reduce(0) { $0 + $1.estimatedTokens }) / Double(results.count))
            mean_duration_seconds=\(results.reduce(0) { $0 + $1.duration } / Double(results.count))
            """
        await MainActor.run {
            XCTContext.runActivity(named: "Agent coding eval metrics") { activity in
                activity.add(XCTAttachment(string: report))
            }
        }
        XCTAssertEqual(successes, 36, report)
        XCTAssertEqual(recoverySuccesses, 36, report)
        XCTAssertEqual(failures, 0, report)
        XCTAssertTrue(results.allSatisfy { $0.extraSteps == 0 }, report)
    }

    func testEvalTraceAndToolMemoryStayBounded() {
        var state = AgentRuntime.AgentState(task: "bounded trace")
        for step in 0..<400 {
            state.currentStep = step
            state.transition(to: .observing, summary: "observation \(step)")
        }
        XCTAssertEqual(state.executionTrace.count, 256)
        XCTAssertEqual(state.executionTrace.first?.step, 144)
        XCTAssertEqual(state.executionTrace.last?.step, 399)
    }

    func testStepSummariesOutliveMemorySamplesInALongRun() {
        var state = AgentRuntime.AgentState(task: "long trace")
        for step in 0..<100 {
            state.currentStep = step
            state.noteDiagnostic("pass: prompt \(step) tok")
            state.noteDiagnostic("reasoning: 2048 tok, limit 2048, cut")
            state.noteDiagnostic("Pass wall prefill=1.0000s")
            for _ in 0..<10 { state.noteDiagnostic("Memory kernel sample {}") }
        }
        let trace = state.executionTrace
        XCTAssertEqual(trace.filter { $0.summary.hasPrefix("pass: ") }.count, 100)
        XCTAssertEqual(trace.filter { $0.summary.hasPrefix("reasoning: ") }.count, 100)
        XCTAssertEqual(trace.filter { $0.summary.hasPrefix("Pass wall ") }.count, 100)
        XCTAssertEqual(trace.first?.summary, "pass: prompt 0 tok")
        XCTAssertLessThanOrEqual(trace.count,
            AgentRuntime.AgentState.traceTailEvents + AgentRuntime.AgentState.traceStepSummaries)
        XCTAssertEqual(trace.last?.summary, "Memory kernel sample {}")
    }

    func testReadingLabelShowsOnlyTheUncachedTailWhenTheCacheIsKnown() {
        let total = 35_376.formatted(), fresh = 476.formatted()
        XCTAssertEqual(AgentPrefillTimePolicy.activityState(promptTokens: 35_376, tokensPerSecond: nil,
            cachedTokens: 34_900).displayLabel, String(localized: "Reading \(fresh) new tokens of \(total)…"))
        XCTAssertEqual(AgentPrefillTimePolicy.activityState(promptTokens: 35_376, tokensPerSecond: nil,
            cachedTokens: 40_000).displayLabel, String(localized: "Reading \(total) context tokens…"),
            "A compacted, shorter prompt shows its total")
        XCTAssertEqual(AgentPrefillTimePolicy.activityState(promptTokens: 35_376, tokensPerSecond: nil).displayLabel,
            String(localized: "Reading \(total) context tokens…"))
    }

    func testReasoningSummaryMarksOnlyAStepThatReachedTheLimit() {
        XCTAssertEqual(AgentPassDiagnostic.reasoningSummary(tokens: 774, budget: 2048), "reasoning: 774 tok, limit 2048")
        XCTAssertEqual(AgentPassDiagnostic.reasoningSummary(tokens: 2061, budget: 2048), "reasoning: 2061 tok, limit 2048, cut")
        XCTAssertEqual(AgentPassDiagnostic.reasoningSummary(tokens: 774, seconds: 192.02, budget: 2048),
            "reasoning: 774 tok in 192.0s, limit 2048")
    }

    @MainActor
    func testInterruptedAgentRunIsDiscoverableForResume() {
        let thread = ChatThread()
        let record = AgentRunRecord(
            kind: "agent",
            goal: "resume me",
            status: .interruptedByShutdown,
            thread: thread
        )
        record.runtimeState = AgentRuntime.AgentState(task: record.goal)
        thread.runRecords.append(record)
        let controller = ChatController()

        XCTAssertTrue(controller.resumableRun(for: thread) === record)
    }

    func testPermissionProfileFailsClosedBeforeProviderExecution() async throws {
        let counter = Counter()
        let provider = AgentRuntime.ClosureToolProvider(
            definitions: [
                .init(
                    name: "mutate",
                    description: "Mutation probe",
                    permission: .workspaceMutation
                ),
            ]
        ) { _, _ in
            await counter.increment()
            return .success("mutated")
        }
        let runtime = try AgentRuntime.ToolRuntime(providers: [provider])
        let call = AgentRuntime.ToolCall(name: "mutate")
        let context = AgentRuntime.ToolExecutionContext(
            taskID: UUID(),
            permissionProfile: [.readOnly]
        )
        let result = await runtime.execute(call, context: context)
        guard case .permissionDenied = result.error else {
            return XCTFail("Expected permission denial")
        }
        let providerCalls = await counter.value
        XCTAssertEqual(providerCalls, 0)
    }
}
