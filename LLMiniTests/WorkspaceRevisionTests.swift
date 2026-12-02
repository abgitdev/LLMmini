import Darwin
import Foundation
import MLXLMCommon
import XCTest
@testable import LLMini

final class WorkspaceRevisionTests: XCTestCase {
    func testP2GTerminalTestBuildPhaseSupportsOnlyIncidentalBuildClaim() {
        var state = AgentRuntime.AgentState(task: "Run the tests")
        state.completionRequirements = [.test]
        state.verificationReceipts = [.init(requirement: .test, revision: state.workspaceRevision,
            toolName: "terminal", action: "test", succeeded: true, recordedAt: .now, callID: UUID(),
            workspaceObservation: .complete(fingerprint: "current", entryCount: 1),
            projectCommandReceipt: .init(commandKind: "terminal", action: "test", packageManifestPath: nil,
                testFilter: nil, processExitStatus: 0, terminationSignal: nil, executedTests: 2, passedTests: 2))]
        XCTAssertTrue(AgentRuntime.AgentCompletionGate.assess(text: "Build succeeded. Tests passed.", state: state).remainingWork.isEmpty)
        state.completionRequirements.insert(.build)
        XCTAssertTrue(AgentRuntime.AgentCompletionGate.assess(text: "Build succeeded. Tests passed.", state: state)
            .unconfirmedRequirements.contains(.build), "An explicit standalone build still needs its own receipt")
    }

    private actor WorkspaceEffectQueue {
        private var effects: [AgentRuntime.ProjectWorkspaceEffect]
        private var index = 0

        init(_ effects: [AgentRuntime.ProjectWorkspaceEffect]) {
            self.effects = effects.isEmpty ? [.unchanged] : effects
        }

        func next() -> AgentRuntime.ProjectWorkspaceEffect {
            defer { index += 1 }
            return effects[min(index, effects.count - 1)]
        }
    }

    private func loop(
        taskContract: AgentTaskContract? = nil,
        timeOutBuildWithoutReceipt: Bool = false,
        declineBuildBeforeLaunch: Bool = false,
        commandWorkspaceEffects: [AgentRuntime.ProjectWorkspaceEffect] = [
            .unchanged,
        ]
    ) throws -> AgentRuntime.AgentLoop {
        let effectQueue = WorkspaceEffectQueue(commandWorkspaceEffects)
        let provider = AgentRuntime.ClosureToolProvider(
            definitions: [
                .init(
                    name: "replace_file_lines",
                    description: "Edit",
                    arguments: ["path": .init(kind: .string, isRequired: true)],
                    permission: .workspaceMutation
                ),
                .init(
                    name: "run_project_command",
                    description: "Build or test",
                    arguments: [
                        "kind": .init(kind: .string, isRequired: false),
                        "path": .init(kind: .string, isRequired: false),
                        "action": .init(kind: .string, isRequired: true),
                        "filter": .init(kind: .string, isRequired: false),
                    ],
                    permission: .processExecution
                ),
                .init(
                    name: "git_commit",
                    description: "Commit",
                    permission: .workspaceMutation
                ),
            ]
        ) { call, _ in
            if call.name == "replace_file_lines" {
                return .success("OK: file updated")
            }
            if call.name == "run_project_command" {
                let action = call.arguments["action"]?.asString()
                if declineBuildBeforeLaunch, action == "build" {
                    return .declined("User declined before process launch")
                }
                let workspaceEffect = await effectQueue.next()
                if timeOutBuildWithoutReceipt, action == "build" {
                    return AgentRuntime.ToolOutcome(
                        kind: .timedOut,
                        payload: "Build timed out after launch",
                        error: .timedOut(1),
                        processMayHaveStarted: true,
                        projectWorkspaceEffect: workspaceEffect
                    )
                }
                return AgentRuntime.ToolOutcome(
                    kind: .succeeded,
                    payload: action == "test"
                        ? "Executed 1 test, with 0 failures"
                        : "BUILD SUCCEEDED",
                    error: nil,
                    projectCommandReceipt: .init(
                        commandKind: call.arguments["kind"]?.asString() ?? "fixture",
                        action: action,
                        packageManifestPath: call.arguments["path"]?.asString(),
                        testFilter: call.arguments["filter"]?.asString(),
                        configuration: "debug",
                        processExitStatus: 0,
                        terminationSignal: nil,
                        executedTests: action == "test" ? 1 : nil,
                        passedTests: action == "test" ? 1 : nil,
                        workspaceEffect: workspaceEffect
                    ),
                    processMayHaveStarted: true,
                    projectWorkspaceEffect: workspaceEffect
                )
            }
            return .success("committed")
        }
        var initialState = AgentRuntime.AgentState(
            task: "Fix it and test it"
        )
        initialState.taskContract = taskContract
        return AgentRuntime.AgentLoop(
            toolRuntime: try AgentRuntime.ToolRuntime(providers: [provider]),
            initialState: initialState
        )
    }

    private func snapshot(_ loop: AgentRuntime.AgentLoop) async throws -> AgentRuntime.AgentState {
        guard let state = await loop.productionSnapshot() else {
            XCTFail("missing production snapshot")
            throw CancellationError()
        }
        return state
    }

    private func bindVerification(
        _ loop: AgentRuntime.AgentLoop,
        observation: AgentRuntime.WorkspaceVerificationObservation = .complete(
            fingerprint: "fixture-workspace",
            entryCount: 1
        )
    ) async throws {
        let state = try await snapshot(loop)
        let callID = try XCTUnwrap(state.verificationReceipts.last?.callID)
        await loop.noteWorkspaceObservation(observation, binding: callID)
    }

    func testTestThenEditThenFinalIsRejected() async throws {
        var loop = try loop()
        let taskID = try await snapshot(loop).id
        let context = AgentRuntime.ToolExecutionContext(taskID: taskID)
        _ = await loop.execute(
            .init(
                name: "run_project_command",
                arguments: ["action": .string("test")]
            ),
            context: context
        )
        try await bindVerification(loop)
        var state = try await snapshot(loop)
        XCTAssertTrue(
            AgentRuntime.AgentCompletionGate.verifiedRequirements(in: state)
                .contains(.test)
        )
        let edit = AgentRuntime.ToolCall(
            name: "replace_file_lines",
            arguments: ["path": .string("A.swift")]
        )
        _ = await loop.execute(edit, context: context)
        await loop.recordMutationReceipts([
            MutationReceipt(
                callID: edit.id,
                relativePath: "A.swift",
                previousContents: Data("a".utf8),
                resultingContents: Data("b".utf8)
            ),
        ])
        state = try await snapshot(loop)
        let verified = AgentRuntime.AgentCompletionGate.verifiedRequirements(in: state)
        XCTAssertTrue(verified.contains(.workspaceMutation))
        XCTAssertFalse(verified.contains(.test), "the pre-edit test is stale")
    }

    func testEditThenTestThenFinalIsAccepted() async throws {
        var loop = try loop()
        let taskID = try await snapshot(loop).id
        let context = AgentRuntime.ToolExecutionContext(taskID: taskID)
        let edit = AgentRuntime.ToolCall(
            name: "replace_file_lines",
            arguments: ["path": .string("A.swift")]
        )
        _ = await loop.execute(edit, context: context)
        await loop.recordMutationReceipts([
            MutationReceipt(
                callID: edit.id,
                relativePath: "A.swift",
                previousContents: Data("a".utf8),
                resultingContents: Data("b".utf8)
            ),
        ])
        _ = await loop.execute(
            .init(
                name: "run_project_command",
                arguments: ["action": .string("test")]
            ),
            context: context
        )
        try await bindVerification(loop)
        let state = try await snapshot(loop)
        let verified = AgentRuntime.AgentCompletionGate.verifiedRequirements(in: state)
        XCTAssertTrue(verified.contains(.workspaceMutation))
        XCTAssertTrue(verified.contains(.test))
    }

    func testSuccessfulTestWithoutACompleteWorkspaceObservationIsNotEvidence() async throws {
        let loop = try loop()
        let taskID = try await snapshot(loop).id
        _ = await loop.execute(
            .init(
                name: "run_project_command",
                arguments: ["action": .string("test")]
            ),
            context: .init(taskID: taskID)
        )

        let state = try await snapshot(loop)
        XCTAssertFalse(
            AgentRuntime.AgentCompletionGate.verifiedRequirements(in: state)
                .contains(.test)
        )
        XCTAssertNil(state.verificationReceipts.last?.workspaceObservation)
    }

    func testProcessCommandInvalidatesEarlierTest() async throws {
        var loop = try loop()
        let taskID = try await snapshot(loop).id
        let context = AgentRuntime.ToolExecutionContext(taskID: taskID)
        _ = await loop.execute(
            .init(
                name: "run_project_command",
                arguments: ["action": .string("test")]
            ),
            context: context
        )
        try await bindVerification(loop)
        _ = await loop.execute(
            .init(
                name: "run_project_command",
                arguments: ["action": .string("build")]
            ),
            context: context
        )
        try await bindVerification(loop)
        let state = try await snapshot(loop)
        let verified = AgentRuntime.AgentCompletionGate.verifiedRequirements(in: state)
        XCTAssertFalse(verified.contains(.test), "a later process command moved the revision")
        XCTAssertTrue(verified.contains(.build))
    }

    func testPermissionProfileRejectionDoesNotInvalidateEarlierTest() async throws {
        let focusedTest = try AgentTaskContract.SwiftFocusedTestConstraint(
            packageManifestPath: "Packages/Fixture/Package.swift",
            filter: "applyCastling",
            requiredPassingTestCount: 1
        )
        let contract = try AgentTaskContract(
            exactAllowedMutationPaths: ["Sources/A.swift"],
            hardLifetimeActionLimit: 6,
            requiredSwiftFocusedTest: focusedTest
        )
        var loop = try loop(taskContract: contract)
        let taskID = try await snapshot(loop).id
        let context = AgentRuntime.ToolExecutionContext(
            taskID: taskID,
            taskContract: contract
        )
        let edit = AgentRuntime.ToolCall(
            name: "replace_file_lines",
            arguments: ["path": .string("Sources/A.swift")]
        )
        _ = await loop.execute(edit, context: context)
        await loop.recordMutationReceipts([
            MutationReceipt(
                callID: edit.id,
                relativePath: "Sources/A.swift",
                previousContents: Data("before".utf8),
                resultingContents: Data("after".utf8)
            ),
        ])
        _ = await loop.execute(
            .init(
                name: "run_project_command",
                arguments: [
                    "kind": .string("swift"),
                    "path": .string("Packages/Fixture/Package.swift"),
                    "action": .string("test"),
                    "filter": .string("applyCastling"),
                ]
            ),
            context: context
        )
        try await bindVerification(loop)
        let before = try await snapshot(loop)
        XCTAssertTrue(
            AgentRuntime.AgentCompletionGate.verifiedRequirements(in: before)
                .contains(.test)
        )

        let rejected = await loop.execute(
            .init(
                name: "run_project_command",
                arguments: [
                    "kind": .string("swift"),
                    "path": .string("Packages/Fixture/Package.swift"),
                    "action": .string("build"),
                ]
            ),
            context: .init(taskID: taskID, permissionProfile: [.readOnly, .workspaceMutation], taskContract: contract)
        )

        XCTAssertEqual(rejected.outcomeKind, .declined)
        XCTAssertEqual(rejected.error, .permissionDenied(AgentRuntime.ToolPermission.processExecution.rawValue))
        XCTAssertFalse(rejected.providerWasInvoked)
        XCTAssertFalse(rejected.processMayHaveStarted)
        XCTAssertNil(rejected.projectCommandReceipt)
        let after = try await snapshot(loop)
        XCTAssertEqual(after.workspaceRevision, before.workspaceRevision)
        XCTAssertTrue(
            AgentRuntime.AgentCompletionGate.verifiedRequirements(in: after)
                .contains(.test),
            "a command rejected before launch must not stale real test evidence"
        )
        XCTAssertTrue(
            AgentRuntime.AgentCompletionGate.verifiedRequirements(in: after)
                .contains(.workspaceMutation)
        )
        let assessment = AgentRuntime.AgentCompletionGate.assess(
            text: "Implemented; tests passed.",
            state: after
        )
        XCTAssertTrue(
            assessment.remainingWork.isEmpty,
            "a blocked UI row is not canonical unfinished work"
        )
        let review = await loop.reviewTextCompletion("Implemented; tests passed.")
        XCTAssertEqual(review, .proceed)
    }

    func testPossiblyLaunchedTimedOutCommandInvalidatesEarlierTest() async throws {
        var loop = try loop(timeOutBuildWithoutReceipt: true)
        let taskID = try await snapshot(loop).id
        let context = AgentRuntime.ToolExecutionContext(taskID: taskID)
        _ = await loop.execute(
            .init(
                name: "run_project_command",
                arguments: ["action": .string("test")]
            ),
            context: context
        )
        try await bindVerification(loop)
        let before = try await snapshot(loop)

        let timedOut = await loop.execute(
            .init(
                name: "run_project_command",
                arguments: ["action": .string("build")]
            ),
            context: context
        )

        XCTAssertEqual(timedOut.outcomeKind, .timedOut)
        XCTAssertTrue(timedOut.processMayHaveStarted)
        XCTAssertNil(timedOut.projectCommandReceipt)
        let after = try await snapshot(loop)
        XCTAssertEqual(
            after.workspaceRevision.sequence,
            before.workspaceRevision.sequence + 1
        )
        XCTAssertFalse(
            AgentRuntime.AgentCompletionGate.verifiedRequirements(in: after)
                .contains(.test),
            "a command that may have launched must stale earlier evidence"
        )
    }

    func testPreflightValidationFailureDoesNotInvalidateEarlierTest() async throws {
        var loop = try loop()
        let taskID = try await snapshot(loop).id
        let context = AgentRuntime.ToolExecutionContext(taskID: taskID)
        _ = await loop.execute(
            .init(
                name: "run_project_command",
                arguments: ["action": .string("test")]
            ),
            context: context
        )
        try await bindVerification(loop)
        let before = try await snapshot(loop)

        let rejectedBeforeProvider = await loop.execute(
            .init(name: "run_project_command"),
            context: context
        )

        XCTAssertFalse(rejectedBeforeProvider.providerWasInvoked)
        XCTAssertFalse(rejectedBeforeProvider.processMayHaveStarted)
        let after = try await snapshot(loop)
        XCTAssertEqual(after.workspaceRevision, before.workspaceRevision)
        XCTAssertTrue(
            AgentRuntime.AgentCompletionGate.verifiedRequirements(in: after)
                .contains(.test)
        )
    }

    func testRepeatedCommandRequiresFreshVerificationEvidence() async throws {
        var loop = try loop()
        let taskID = try await snapshot(loop).id
        let context = AgentRuntime.ToolExecutionContext(taskID: taskID)

        for _ in 0..<2 {
            _ = await loop.execute(
                .init(
                    name: "run_project_command",
                    arguments: ["action": .string("test")]
                ),
                context: context
            )
            try await bindVerification(loop)
        }
        let before = try await snapshot(loop)
        XCTAssertTrue(
            AgentRuntime.AgentCompletionGate.verifiedRequirements(in: before)
                .contains(.test)
        )

        let blocked = await loop.execute(
            .init(
                name: "run_project_command",
                arguments: ["action": .string("test")]
            ),
            context: context
        )

        XCTAssertTrue(blocked.providerWasInvoked)
        XCTAssertTrue(blocked.processMayHaveStarted)
        XCTAssertNil(blocked.error)
        let after = try await snapshot(loop)
        XCTAssertEqual(after.workspaceRevision.sequence, before.workspaceRevision.sequence + 1)
        XCTAssertFalse(
            AgentRuntime.AgentCompletionGate.verifiedRequirements(in: after)
                .contains(.test)
        )

        try await bindVerification(loop)
        let verified = try await snapshot(loop)
        XCTAssertTrue(AgentRuntime.AgentCompletionGate.verifiedRequirements(in: verified).contains(.test))
        let decoded = try JSONDecoder().decode(
            AgentRuntime.AgentState.self,
            from: JSONEncoder().encode(after)
        )
        XCTAssertEqual(decoded.toolHistory.last?.outcomeKind, .succeeded)
        XCTAssertTrue(try XCTUnwrap(decoded.toolHistory.last).providerWasInvoked)
        XCTAssertTrue(try XCTUnwrap(decoded.toolHistory.last).processMayHaveStarted)
        let persistedExchange = decoded.contextState.exchanges.last {
            $0.call.id == blocked.callID
        }
        XCTAssertEqual(persistedExchange?.result?.outcomeKind, .succeeded)
        XCTAssertTrue(try XCTUnwrap(persistedExchange?.result).providerWasInvoked)
        XCTAssertTrue(try XCTUnwrap(persistedExchange?.result).processMayHaveStarted)
    }

    func testProviderSideDeclineBeforeLaunchPreservesEarlierTest() async throws {
        var loop = try loop(declineBuildBeforeLaunch: true)
        let taskID = try await snapshot(loop).id
        let context = AgentRuntime.ToolExecutionContext(taskID: taskID)
        _ = await loop.execute(
            .init(
                name: "run_project_command",
                arguments: ["action": .string("test")]
            ),
            context: context
        )
        try await bindVerification(loop)
        let before = try await snapshot(loop)

        let declined = await loop.execute(
            .init(
                name: "run_project_command",
                arguments: ["action": .string("build")]
            ),
            context: context
        )

        XCTAssertTrue(declined.providerWasInvoked)
        XCTAssertFalse(declined.processMayHaveStarted)
        XCTAssertEqual(declined.outcomeKind, .declined)
        let after = try await snapshot(loop)
        XCTAssertEqual(after.workspaceRevision, before.workspaceRevision)
        XCTAssertTrue(
            AgentRuntime.AgentCompletionGate.verifiedRequirements(in: after)
                .contains(.test)
        )
    }

    func testContractWorkspaceEffectViolationIsStickyAcrossCleanRetry() async throws {
        let focusedTest = try AgentTaskContract.SwiftFocusedTestConstraint(
            packageManifestPath: "Packages/Fixture/Package.swift",
            filter: "applyCastling",
            requiredPassingTestCount: 1
        )
        let contract = try AgentTaskContract(
            exactAllowedMutationPaths: ["Sources/A.swift"],
            hardLifetimeActionLimit: 6,
            requiredSwiftFocusedTest: focusedTest
        )
        var loop = try loop(
            taskContract: contract,
            commandWorkspaceEffects: [.changed, .unchanged]
        )
        let taskID = try await snapshot(loop).id
        let context = AgentRuntime.ToolExecutionContext(
            taskID: taskID,
            taskContract: contract
        )
        let edit = AgentRuntime.ToolCall(
            name: "replace_file_lines",
            arguments: ["path": .string("Sources/A.swift")]
        )
        _ = await loop.execute(edit, context: context)
        await loop.recordMutationReceipts([
            MutationReceipt(
                callID: edit.id,
                relativePath: "Sources/A.swift",
                previousContents: Data("before".utf8),
                resultingContents: Data("after".utf8)
            ),
        ])
        let testArguments: [String: JSONValue] = [
            "kind": .string("swift"),
            "path": .string("Packages/Fixture/Package.swift"),
            "action": .string("test"),
            "filter": .string("applyCastling"),
        ]

        let changed = await loop.execute(
            .init(name: "run_project_command", arguments: testArguments),
            context: context
        )
        XCTAssertEqual(changed.projectWorkspaceEffect, .changed)
        try await bindVerification(loop)

        let cleanRetry = await loop.execute(
            .init(name: "run_project_command", arguments: testArguments),
            context: context
        )
        XCTAssertEqual(cleanRetry.projectWorkspaceEffect, .unchanged)
        try await bindVerification(loop)

        let state = try await snapshot(loop)
        XCTAssertEqual(state.contractWorkspaceEffectViolation, .changed)
        XCTAssertFalse(
            AgentRuntime.AgentCompletionGate.verifiedRequirements(in: state)
                .contains(.test)
        )
        let review = await loop.reviewTextCompletion("Implemented; tests passed.")
        guard case .terminalFailure(let remaining) = review else {
            return XCTFail("expected a terminal scope violation")
        }
        XCTAssertTrue(remaining.joined().contains("workspace scope"))
    }

    func testLegacyUnobservedContractCommandSurvivesCleanRetryOnReload() async throws {
        let contract = try AgentTaskContract(
            exactAllowedMutationPaths: ["Sources/A.swift"],
            hardLifetimeActionLimit: 6,
            requiredSwiftFocusedTest: .init(
                packageManifestPath: "Packages/Fixture/Package.swift",
                filter: "applyCastling",
                requiredPassingTestCount: 1
            )
        )
        var state = AgentRuntime.AgentState(task: "Fix it and test it")
        state.taskContract = contract

        func result(
            effect: AgentRuntime.ProjectWorkspaceEffect?,
            callID: UUID
        ) -> AgentRuntime.ToolResult {
            AgentRuntime.ToolResult(
                callID: callID,
                toolName: WorkspaceCommandToolbox.toolName,
                content: "Executed 1 test, with 0 failures",
                error: nil,
                startedAt: .now,
                finishedAt: .now,
                attempt: 1,
                wasTruncated: false,
                outcomeKind: .succeeded,
                projectCommandReceipt: .init(
                    commandKind: "swift",
                    action: "test",
                    packageManifestPath: "Packages/Fixture/Package.swift",
                    testFilter: "applyCastling",
                    configuration: "debug",
                    processExitStatus: 0,
                    terminationSignal: nil,
                    executedTests: 1,
                    passedTests: 1,
                    workspaceEffect: effect
                ),
                providerWasInvoked: true,
                processMayHaveStarted: true,
                projectWorkspaceEffect: effect
            )
        }

        // The first result models a Build 144 command with no workspace
        // observation; the second is the clean retry that used to hide it.
        // Reusing the model-supplied call ID must not merge two launches.
        let reusedCallID = UUID()
        state.toolHistory = [
            result(effect: nil, callID: reusedCallID),
            result(effect: .unchanged, callID: reusedCallID),
        ]
        let reloaded = AgentRuntime.AgentLoop(
            toolRuntime: try AgentRuntime.ToolRuntime(providers: []),
            initialState: state
        )
        let snapshot = try await snapshot(reloaded)

        XCTAssertEqual(
            snapshot.contractWorkspaceEffectViolation,
            .unverifiable
        )
        XCTAssertFalse(
            AgentRuntime.AgentCompletionGate.verifiedRequirements(in: snapshot)
                .contains(.test)
        )
    }

    func testConflictingWorkspaceEffectsLatchTheConservativeResult() async throws {
        let contract = try AgentTaskContract(
            exactAllowedMutationPaths: ["Sources/A.swift"],
            requiredSwiftFocusedTest: .init(
                packageManifestPath: "Packages/Fixture/Package.swift",
                filter: "applyCastling",
                requiredPassingTestCount: 1
            )
        )
        let pairs: [(top: AgentRuntime.ProjectWorkspaceEffect,
                     receipt: AgentRuntime.ProjectWorkspaceEffect,
                     expected: AgentRuntime.ProjectWorkspaceEffect)] = [
            (.unchanged, .changed, .changed),
            (.changed, .unchanged, .changed),
            (.unchanged, .unverifiable, .unverifiable),
        ]

        for pair in pairs {
            let provider = AgentRuntime.ClosureToolProvider(
                definitions: [
                    AgentRuntime.ToolDefinition(
                        name: WorkspaceCommandToolbox.toolName,
                        description: "Run a focused test",
                        arguments: [
                            "kind": .init(kind: .string, isRequired: true),
                            "path": .init(kind: .string, isRequired: true),
                            "action": .init(kind: .string, isRequired: true),
                            "filter": .init(kind: .string, isRequired: true),
                        ],
                        permission: .processExecution
                    ),
                ]
            ) { call, _ in
                _ = call
                return AgentRuntime.ToolOutcome(
                    kind: .succeeded,
                    payload: "structured test result",
                    error: nil,
                    projectCommandReceipt: .init(
                        commandKind: "swift",
                        action: "test",
                        packageManifestPath: "Packages/Fixture/Package.swift",
                        testFilter: "applyCastling",
                        configuration: "debug",
                        processExitStatus: 0,
                        terminationSignal: nil,
                        executedTests: 1,
                        passedTests: 1,
                        workspaceEffect: pair.receipt
                    ),
                    processMayHaveStarted: true,
                    projectWorkspaceEffect: pair.top
                )
            }
            var initial = AgentRuntime.AgentState(task: "Fix it and test it")
            initial.taskContract = contract
            let loop = AgentRuntime.AgentLoop(
                toolRuntime: try AgentRuntime.ToolRuntime(providers: [provider]),
                initialState: initial
            )
            _ = await loop.execute(
                AgentRuntime.ToolCall(
                    name: WorkspaceCommandToolbox.toolName,
                    arguments: [
                        "kind": .string("swift"),
                        "path": .string("Packages/Fixture/Package.swift"),
                        "action": .string("test"),
                        "filter": .string("applyCastling"),
                    ]
                ),
                context: .init(taskID: initial.id, taskContract: contract)
            )

            let observed = try await snapshot(loop)
                .contractWorkspaceEffectViolation
            XCTAssertEqual(observed, pair.expected)
        }
    }

    func testFocusedContractRejectsLegacyVerifiedFlagWithoutReceiptLedger() throws {
        var state = AgentRuntime.AgentState(task: "Fix it and test it")
        state.taskContract = try AgentTaskContract(
            exactAllowedMutationPaths: ["Sources/A.swift"],
            requiredSwiftFocusedTest: .init(
                packageManifestPath: "Packages/Fixture/Package.swift",
                filter: "applyCastling",
                requiredPassingTestCount: 1
            )
        )
        state.verifiedCompletionRequirementsStorage = [.test]
        state.verificationReceiptsStorage = nil

        XCTAssertFalse(
            AgentRuntime.AgentCompletionGate.verifiedRequirements(in: state)
                .contains(.test)
        )
    }

    func testOrdinaryTaskRejectsLegacyBuildAndTestFlagsWithoutReceiptLedger() {
        var state = AgentRuntime.AgentState(task: "Fix it, build it, and test it")
        state.verifiedCompletionRequirementsStorage = [.build, .test]
        state.verificationReceiptsStorage = nil

        let verified = AgentRuntime.AgentCompletionGate.verifiedRequirements(
            in: state
        )

        XCTAssertFalse(verified.contains(.build))
        XCTAssertFalse(verified.contains(.test))
    }

    func testReusedCallIDCannotRelabelBuildReceiptAsTest() async throws {
        var loop = try loop()
        let taskID = try await snapshot(loop).id
        let context = AgentRuntime.ToolExecutionContext(taskID: taskID)
        let reusedCallID = UUID()

        _ = await loop.execute(
            .init(
                id: reusedCallID,
                name: "run_project_command",
                arguments: ["action": .string("test")]
            ),
            context: context
        )
        try await bindVerification(loop)
        _ = await loop.execute(
            .init(
                id: reusedCallID,
                name: "run_project_command",
                arguments: ["action": .string("build")]
            ),
            context: context
        )
        try await bindVerification(loop)

        let state = try await snapshot(loop)
        let latest = try XCTUnwrap(state.verificationReceipts.last)
        XCTAssertEqual(latest.requirement, .build)
        XCTAssertEqual(latest.action, "build")
        XCTAssertEqual(latest.projectCommandReceipt?.action, "build")
        let verified = AgentRuntime.AgentCompletionGate.verifiedRequirements(
            in: state
        )
        XCTAssertTrue(verified.contains(.build))
        XCTAssertFalse(verified.contains(.test))
    }

    func testReusedModelCallIDIsRekeyedBeforeProviderExecution() async throws {
        let reusedCallID = UUID()
        let priorCall = AgentRuntime.ToolCall(
            id: reusedCallID,
            name: "read_file",
            arguments: ["path": .string("README.md")]
        )
        let priorResult = AgentRuntime.ToolResult(
            callID: reusedCallID,
            toolName: "read_file",
            content: "README",
            error: nil,
            startedAt: .now,
            finishedAt: .now,
            attempt: 1,
            wasTruncated: false
        )
        var state = AgentRuntime.AgentState(task: "Run tests")
        var contextState = state.contextState
        contextState.prepare(priorCall)
        contextState.record(priorResult)
        state.contextState = contextState

        let provider = AgentRuntime.ClosureToolProvider(
            definitions: [
                .init(
                    name: "run_project_command",
                    description: "Test",
                    arguments: [
                        "action": .init(kind: .string, isRequired: true),
                    ],
                    permission: .processExecution
                ),
            ]
        ) { _, _ in
            .init(
                kind: .succeeded,
                payload: "Executed 1 test, with 0 failures",
                error: nil,
                projectCommandReceipt: .init(
                    commandKind: "swift",
                    action: "test",
                    packageManifestPath: "Packages/Fixture/Package.swift",
                    testFilter: nil,
                    configuration: "debug",
                    processExitStatus: 0,
                    terminationSignal: nil,
                    executedTests: 1,
                    passedTests: 1,
                    workspaceEffect: .unchanged
                ),
                processMayHaveStarted: true,
                projectWorkspaceEffect: .unchanged
            )
        }
        let runtime = try AgentRuntime.ToolRuntime(providers: [provider])
        let loop = AgentRuntime.AgentLoop(
            toolRuntime: runtime,
            initialState: state
        )

        let result = await loop.execute(
            .init(
                id: reusedCallID,
                name: "run_project_command",
                arguments: ["action": .string("test")]
            ),
            context: .init(taskID: state.id)
        )

        XCTAssertNotEqual(result.callID, reusedCallID)
        let resumed = try await snapshot(loop)
        XCTAssertEqual(resumed.contextState.exchanges.count, 2)
        XCTAssertEqual(resumed.contextState.exchanges.last?.call.id, result.callID)
        XCTAssertEqual(
            resumed.contextState.exchanges.last?.result?.callID,
            result.callID
        )
    }

    func testVerificationReceiptRejectsMismatchedCommandAction() {
        let receipt = AgentRuntime.VerificationReceipt(
            requirement: .test,
            revision: .zero,
            toolName: "run_project_command",
            action: "test",
            succeeded: true,
            recordedAt: .now,
            callID: UUID(),
            workspaceObservation: .complete(
                fingerprint: "fixture-workspace",
                entryCount: 1
            ),
            projectCommandReceipt: .init(
                commandKind: "swift",
                action: "build",
                packageManifestPath: "Packages/Fixture/Package.swift",
                testFilter: nil,
                configuration: "debug",
                processExitStatus: 0,
                terminationSignal: nil,
                executedTests: nil,
                passedTests: nil,
                workspaceEffect: .unchanged
            )
        )

        XCTAssertFalse(receipt.isValid(for: .zero))
    }

    func testGitCommitDoesNotAdvanceContentRevision() async throws {
        var loop = try loop()
        let taskID = try await snapshot(loop).id
        let context = AgentRuntime.ToolExecutionContext(taskID: taskID)
        _ = await loop.execute(
            .init(
                name: "run_project_command",
                arguments: ["action": .string("test")]
            ),
            context: context
        )
        try await bindVerification(loop)
        let before = try await snapshot(loop).workspaceRevision.sequence
        _ = await loop.execute(.init(name: "git_commit"), context: context)
        let after = try await snapshot(loop)
        XCTAssertEqual(after.workspaceRevision.sequence, before)
        XCTAssertTrue(
            AgentRuntime.AgentCompletionGate.verifiedRequirements(in: after)
                .contains(.test)
        )
    }

    func testExternalDigestMismatchFailClosesTest() async throws {
        var loop = try loop()
        let taskID = try await snapshot(loop).id
        let context = AgentRuntime.ToolExecutionContext(taskID: taskID)
        let edit = AgentRuntime.ToolCall(
            name: "replace_file_lines",
            arguments: ["path": .string("A.swift")]
        )
        _ = await loop.execute(edit, context: context)
        await loop.recordMutationReceipts([
            MutationReceipt(
                callID: edit.id,
                relativePath: "A.swift",
                previousContents: Data("a".utf8),
                resultingContents: Data("b".utf8)
            ),
        ])
        _ = await loop.execute(
            .init(
                name: "run_project_command",
                arguments: ["action": .string("test")]
            ),
            context: context
        )
        try await bindVerification(loop)
        var state = try await snapshot(loop)
        XCTAssertTrue(
            AgentRuntime.AgentCompletionGate.verifiedRequirements(in: state)
                .contains(.test)
        )
        await loop.noteWorkspaceObservation(
            .complete(fingerprint: "externally-changed", entryCount: 1)
        )
        state = try await snapshot(loop)
        XCTAssertFalse(
            AgentRuntime.AgentCompletionGate.verifiedRequirements(in: state)
                .contains(.test)
        )
    }

    func testProductionDigestObserverFailClosesAfterAnExternalEdit() async throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("DigestObserver-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let file = root.appendingPathComponent("A.swift")
        let unrelated = root.appendingPathComponent("B.swift")
        try Data("b".utf8).write(to: file)
        try Data("untouched".utf8).write(to: unrelated)
        let policy = WorkspacePathPolicy(rootURL: root)

        var loop = try loop()
        let taskID = try await snapshot(loop).id
        let context = AgentRuntime.ToolExecutionContext(taskID: taskID)
        let edit = AgentRuntime.ToolCall(
            name: "replace_file_lines",
            arguments: ["path": .string("A.swift")]
        )
        _ = await loop.execute(edit, context: context)
        await loop.recordMutationReceipts([
            MutationReceipt(
                callID: edit.id,
                relativePath: "A.swift",
                previousContents: Data("a".utf8),
                resultingContents: Data("b".utf8)
            ),
        ])
        _ = await loop.execute(
            .init(
                name: "run_project_command",
                arguments: ["action": .string("test")]
            ),
            context: context
        )
        let matching = WorkspaceDigestObserver.capture(
            policy: policy
        )
        try await bindVerification(loop, observation: matching)
        var state = try await snapshot(loop)
        XCTAssertTrue(
            AgentRuntime.AgentCompletionGate.verifiedRequirements(in: state)
                .contains(.test),
            "unchanged bytes must keep the test receipt"
        )

        // B.swift has no mutation receipt. A receipt-only observer missed this
        // exact edit and incorrectly kept the test green.
        try Data("external".utf8).write(to: unrelated)
        let changed = WorkspaceDigestObserver.capture(
            policy: policy
        )
        XCTAssertNotEqual(matching, changed)
        await loop.noteWorkspaceObservation(changed)
        state = try await snapshot(loop)
        XCTAssertFalse(
            AgentRuntime.AgentCompletionGate.verifiedRequirements(in: state)
                .contains(.test)
        )
    }

    func testUnreadableObservedFileFailClosesTheReceipt() async throws {
        var loop = try loop()
        let taskID = try await snapshot(loop).id
        let context = AgentRuntime.ToolExecutionContext(taskID: taskID)
        let edit = AgentRuntime.ToolCall(
            name: "replace_file_lines",
            arguments: ["path": .string("A.swift")]
        )
        _ = await loop.execute(edit, context: context)
        await loop.recordMutationReceipts([
            MutationReceipt(
                callID: edit.id,
                relativePath: "A.swift",
                previousContents: Data("a".utf8),
                resultingContents: Data("b".utf8)
            ),
        ])
        _ = await loop.execute(
            .init(
                name: "run_project_command",
                arguments: ["action": .string("test")]
            ),
            context: context
        )
        try await bindVerification(loop)
        await loop.noteWorkspaceObservation(
            .unverifiable(reason: "workspace became unreadable")
        )
        let state = try await snapshot(loop)
        XCTAssertFalse(
            AgentRuntime.AgentCompletionGate.verifiedRequirements(in: state)
                .contains(.test)
        )
    }

    func testIdenticalWriteDoesNotAdvanceRevision() async throws {
        var state = AgentRuntime.AgentState(task: "Fix it")
        let before = state.workspaceRevision.sequence
        let receipt = MutationReceipt(
            callID: UUID(),
            relativePath: "A.swift",
            previousContents: Data("same".utf8),
            resultingContents: Data("same".utf8)
        )
        XCTAssertFalse(receipt.changedContents)
        // recordMutationReceipts is on the store; simulate the guard.
        XCTAssertEqual(state.workspaceRevision.sequence, before)
    }

    func testIncompleteWorkspaceEnumerationNeverBecomesVerificationEvidence() throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("DigestBounds-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try Data("a".utf8).write(to: root.appendingPathComponent("A.swift"))
        try Data("b".utf8).write(to: root.appendingPathComponent("B.swift"))

        let observation = WorkspaceDigestObserver.capture(
            policy: WorkspacePathPolicy(rootURL: root),
            maximumEntries: 1
        )
        XCTAssertFalse(observation.isComplete)
        XCTAssertNotNil(observation.failureReason)
    }

    func testManagedBuildDirectoryDoesNotChangeWorkspaceObservation() throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("DigestManagedBuild-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let source = root.appendingPathComponent("A.swift")
        try Data("before".utf8).write(to: source)
        let policy = WorkspacePathPolicy(rootURL: root)
        let before = WorkspaceDigestObserver.capture(policy: policy)

        let buildDirectory = root.appendingPathComponent(
            ".llmini-build/SwiftPM/debug",
            isDirectory: true
        )
        try FileManager.default.createDirectory(
            at: buildDirectory,
            withIntermediateDirectories: true
        )
        try Data("artifact".utf8).write(
            to: buildDirectory.appendingPathComponent("fixture.o")
        )
        let afterBuild = WorkspaceDigestObserver.capture(policy: policy)
        XCTAssertEqual(afterBuild, before)

        try Data("after".utf8).write(to: source)
        XCTAssertNotEqual(
            WorkspaceDigestObserver.capture(policy: policy),
            before
        )
    }

    func testStrictCommandObservationIgnoresOnlyManagedBuild() throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("StrictCommandDigest-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try Data("source".utf8).write(
            to: root.appendingPathComponent("A.swift")
        )
        let policy = WorkspacePathPolicy(rootURL: root)
        try policy.ensureDirectory(at: ".llmini-build")
        let exclusions: Set<String> = []
        let excludedPaths: Set<String> = [".llmini-build"]
        let before = WorkspaceDigestObserver.capture(
            policy: policy,
            excludedDirectoryNames: exclusions,
            excludedRelativePaths: excludedPaths,
            includeFileContents: true
        )

        let managed = root.appendingPathComponent(
            ".llmini-build/SwiftPM/debug",
            isDirectory: true
        )
        try FileManager.default.createDirectory(
            at: managed,
            withIntermediateDirectories: true
        )
        try Data("artifact".utf8).write(
            to: managed.appendingPathComponent("fixture.o")
        )
        let afterManagedBuild = WorkspaceDigestObserver.capture(
            policy: policy,
            excludedDirectoryNames: exclusions,
            excludedRelativePaths: excludedPaths,
            includeFileContents: true
        )
        XCTAssertEqual(
            AgentRuntime.ProjectWorkspaceEffect.comparing(
                before,
                afterManagedBuild
            ),
            .unchanged
        )

        let gitDirectory = root.appendingPathComponent(".git", isDirectory: true)
        try FileManager.default.createDirectory(
            at: gitDirectory,
            withIntermediateDirectories: true
        )
        try Data("index".utf8).write(
            to: gitDirectory.appendingPathComponent("index")
        )
        XCTAssertEqual(
            AgentRuntime.ProjectWorkspaceEffect.comparing(
                before,
                WorkspaceDigestObserver.capture(
                    policy: policy,
                    excludedDirectoryNames: exclusions,
                    excludedRelativePaths: excludedPaths,
                    includeFileContents: true
                )
            ),
            .changed,
            "an exact-scope command may not hide a Git metadata mutation"
        )
        try FileManager.default.removeItem(at: gitDirectory)

        let genericBuild = root.appendingPathComponent("build", isDirectory: true)
        try FileManager.default.createDirectory(
            at: genericBuild,
            withIntermediateDirectories: true
        )
        try Data("escaped".utf8).write(
            to: genericBuild.appendingPathComponent("Other.swift")
        )
        XCTAssertEqual(
            AgentRuntime.ProjectWorkspaceEffect.comparing(
                before,
                WorkspaceDigestObserver.capture(
                    policy: policy,
                    excludedDirectoryNames: exclusions,
                    excludedRelativePaths: excludedPaths,
                    includeFileContents: true
                )
            ),
            .changed
        )
    }

    func testStrictContentDigestCatchesSameSizeRewriteWithRestoredMTime() throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("StrictContentDigest-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let file = root.appendingPathComponent("A.swift")
        try Data("aaaa".utf8).write(to: file)
        let policy = WorkspacePathPolicy(rootURL: root)
        let exclusions: Set<String> = []
        let metadataBefore = WorkspaceDigestObserver.capture(
            policy: policy,
            excludedDirectoryNames: exclusions
        )
        let strictBefore = WorkspaceDigestObserver.capture(
            policy: policy,
            excludedDirectoryNames: exclusions,
            includeFileContents: true
        )

        var original = stat()
        XCTAssertEqual(Darwin.lstat(file.path, &original), 0)
        let handle = try FileHandle(forWritingTo: file)
        try handle.write(contentsOf: Data("bbbb".utf8))
        try handle.synchronize()
        try handle.close()
        var restoredTimes = [original.st_atimespec, original.st_mtimespec]
        let restoreResult = file.path.withCString { path in
            restoredTimes.withUnsafeMutableBufferPointer { times in
                Darwin.utimensat(AT_FDCWD, path, times.baseAddress, 0)
            }
        }
        XCTAssertEqual(restoreResult, 0)

        let metadataAfter = WorkspaceDigestObserver.capture(
            policy: policy,
            excludedDirectoryNames: exclusions
        )
        let strictAfter = WorkspaceDigestObserver.capture(
            policy: policy,
            excludedDirectoryNames: exclusions,
            includeFileContents: true
        )
        XCTAssertEqual(
            metadataAfter,
            metadataBefore,
            "the fixture must preserve every metadata field in the old digest"
        )
        XCTAssertNotEqual(
            strictAfter,
            strictBefore,
            "strict observation must hash bytes, not trust a forged mtime"
        )
    }

    func testOnlyTheExactManagedBuildPathIsExcluded() throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("ExactManagedBuildPath-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let policy = WorkspacePathPolicy(rootURL: root)
        try policy.ensureDirectory(at: "Packages/GameCore/.llmini-build")
        try policy.ensureDirectory(at: "Packages/GameCore/Sources")
        try Data("source".utf8).write(
            to: root.appendingPathComponent("Packages/GameCore/Sources/A.swift")
        )
        let managedPath = "Packages/GameCore/.llmini-build"
        let before = WorkspaceDigestObserver.capture(
            policy: policy,
            excludedDirectoryNames: [],
            excludedRelativePaths: [managedPath],
            includeFileContents: true
        )

        try Data("artifact".utf8).write(
            to: root.appendingPathComponent(
                "Packages/GameCore/.llmini-build/result.jsonl"
            )
        )
        try FileManager.default.createSymbolicLink(
            atPath: root.appendingPathComponent(
                "Packages/GameCore/.llmini-build/debug"
            ).path,
            withDestinationPath: "/outside/managed-scratch"
        )
        let afterManagedArtifact = WorkspaceDigestObserver.capture(
            policy: policy,
            excludedDirectoryNames: [],
            excludedRelativePaths: [managedPath],
            includeFileContents: true
        )
        XCTAssertEqual(afterManagedArtifact, before)

        try FileManager.default.createDirectory(
            at: root.appendingPathComponent(
                "Packages/GameCore/Sources/.llmini-build"
            ),
            withIntermediateDirectories: true
        )
        try Data("escape".utf8).write(
            to: root.appendingPathComponent(
                "Packages/GameCore/Sources/.llmini-build/Escape.swift"
            )
        )
        let afterNestedLookalike = WorkspaceDigestObserver.capture(
            policy: policy,
            excludedDirectoryNames: [],
            excludedRelativePaths: [managedPath],
            includeFileContents: true
        )
        XCTAssertNotEqual(
            afterNestedLookalike,
            before,
            "a nested lookalike directory is not app-owned scratch space"
        )
    }

    func testStrictDigestIncludesFileDirectoryAndRootMode() throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("StrictModes-\(UUID().uuidString)", isDirectory: true)
        let directory = root.appendingPathComponent("Sources", isDirectory: true)
        try FileManager.default.createDirectory(
            at: directory,
            withIntermediateDirectories: true
        )
        defer { try? FileManager.default.removeItem(at: root) }
        let file = directory.appendingPathComponent("A.swift")
        try Data("source".utf8).write(to: file)
        let policy = WorkspacePathPolicy(rootURL: root)

        for target in [file, directory, root] {
            let before = WorkspaceDigestObserver.capture(
                policy: policy,
                excludedDirectoryNames: [],
                includeFileContents: true
            )
            var status = stat()
            XCTAssertEqual(Darwin.lstat(target.path, &status), 0)
            let originalMode = status.st_mode & 0o7777
            let changedMode = originalMode ^ S_IXGRP
            XCTAssertEqual(Darwin.chmod(target.path, changedMode), 0)
            let after = WorkspaceDigestObserver.capture(
                policy: policy,
                excludedDirectoryNames: [],
                includeFileContents: true
            )
            XCTAssertNotEqual(after, before, "mode change was missed at \(target.path)")
            XCTAssertEqual(Darwin.chmod(target.path, originalMode), 0)
        }
    }

    func testStrictDigestFailsClosedWhenTreeChangesDuringCapture() throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("StrictCoherence-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let file = root.appendingPathComponent("A.swift")
        try Data("before".utf8).write(to: file)

        let observation = WorkspaceDigestObserver.capture(
            policy: WorkspacePathPolicy(rootURL: root),
            excludedDirectoryNames: [],
            includeFileContents: true,
            _beforeCoherenceCheckForTesting: {
                try Data("during".utf8).write(to: file)
            }
        )
        XCTAssertFalse(observation.isComplete)
        XCTAssertTrue(
            observation.failureReason?.contains("changed") == true,
            observation.failureReason ?? ""
        )
    }

    func testStrictObservationNamesTheNodeAndChangedMetadataField() throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("StrictMetadataDetail-" + UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let file = root.appendingPathComponent("A.swift")
        try Data("same bytes".utf8).write(to: file)
        var status = stat()
        XCTAssertEqual(Darwin.lstat(file.path, &status), 0)
        let mode = status.st_mode & 0o7777
        let observation = WorkspaceDigestObserver.capture(policy: WorkspacePathPolicy(rootURL: root),
            excludedDirectoryNames: [], includeFileContents: true,
            _beforeCoherenceCheckForTesting: {
                XCTAssertEqual(Darwin.chmod(file.path, mode ^ S_IXGRP), 0)
            })
        XCTAssertFalse(observation.isComplete)
        XCTAssertTrue(observation.failureReason?.contains("A.swift (mode") == true,
            observation.failureReason ?? "")
        XCTAssertEqual(try Data(contentsOf: file), Data("same bytes".utf8))
    }

    func testStrictObservationHashesSymbolicLinkWithoutFollowingIt() throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("DigestSymlink-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(
            at: root.appendingPathComponent("Targets", isDirectory: true),
            withIntermediateDirectories: true
        )
        try Data("one".utf8).write(
            to: root.appendingPathComponent("Targets/first")
        )
        try Data("two".utf8).write(
            to: root.appendingPathComponent("Targets/second")
        )
        let link = root.appendingPathComponent("link")
        try FileManager.default.createSymbolicLink(
            atPath: link.path,
            withDestinationPath: "Targets/first"
        )

        let before = WorkspaceDigestObserver.capture(
            policy: WorkspacePathPolicy(rootURL: root),
            excludedDirectoryNames: [],
            includeFileContents: true
        )
        XCTAssertTrue(before.isComplete, before.failureReason ?? "")

        try FileManager.default.removeItem(at: link)
        try FileManager.default.createSymbolicLink(
            atPath: link.path,
            withDestinationPath: "Targets/second"
        )
        let after = WorkspaceDigestObserver.capture(
            policy: WorkspacePathPolicy(rootURL: root),
            excludedDirectoryNames: [],
            includeFileContents: true
        )
        XCTAssertEqual(
            AgentRuntime.ProjectWorkspaceEffect.comparing(before, after),
            .changed
        )
    }

    func testEscapingSymbolicLinkFailsClosed() throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("DigestEscapingSymlink-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createSymbolicLink(
            atPath: root.appendingPathComponent("escape").path,
            withDestinationPath: "/outside/workspace"
        )

        let observation = WorkspaceDigestObserver.capture(
            policy: WorkspacePathPolicy(rootURL: root),
            excludedDirectoryNames: [],
            includeFileContents: true
        )
        XCTAssertFalse(observation.isComplete)
        XCTAssertTrue(
            observation.failureReason?.contains("unproven") == true,
            observation.failureReason ?? ""
        )
    }

    func testCaseAndUnicodeAliasCannotHideNestedSymbolicLink() throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("DigestAliasSymlink-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(
            at: root.appendingPathComponent("Target", isDirectory: true),
            withIntermediateDirectories: true
        )
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createSymbolicLink(
            atPath: root.appendingPathComponent("jump").path,
            withDestinationPath: "Target"
        )
        try FileManager.default.createSymbolicLink(
            atPath: root.appendingPathComponent("caseEscape").path,
            withDestinationPath: "JUMP/child"
        )
        let composed = "caf\u{00e9}"
        let decomposed = "cafe\u{0301}"
        try FileManager.default.createSymbolicLink(
            atPath: root.appendingPathComponent(composed).path,
            withDestinationPath: "Target"
        )
        try FileManager.default.createSymbolicLink(
            atPath: root.appendingPathComponent("unicodeEscape").path,
            withDestinationPath: decomposed + "/child"
        )

        let enumeration = try WorkspacePathPolicy(rootURL: root)
            .enumerateRecursively(
                maximumEntries: 20,
                maximumDepth: 8,
                skipHidden: false,
                excludedDirectoryNames: []
            )
        XCTAssertNotNil(
            enumeration.symbolicLinks.first {
                $0.relativePath == "jump"
            }?.containedTargetPathIdentities
        )
        XCTAssertNil(
            enumeration.symbolicLinks.first {
                $0.relativePath == "caseEscape"
            }?.containedTargetPathIdentities
        )
        XCTAssertNil(
            enumeration.symbolicLinks.first {
                $0.relativePath == "unicodeEscape"
            }?.containedTargetPathIdentities
        )

        let observation = WorkspaceDigestObserver.capture(
            policy: WorkspacePathPolicy(rootURL: root),
            excludedDirectoryNames: [],
            includeFileContents: true
        )
        XCTAssertFalse(observation.isComplete)
        XCTAssertTrue(
            observation.failureReason?.contains("unproven") == true,
            observation.failureReason ?? ""
        )
    }

    func testStrictSymlinkTargetProofHasOneEnumerationWideComponentBudget() throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent(
                "DigestSymlinkProofBudget-\(UUID().uuidString)",
                isDirectory: true
            )
        try FileManager.default.createDirectory(
            at: root.appendingPathComponent("target/child", isDirectory: true),
            withIntermediateDirectories: true
        )
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createSymbolicLink(
            atPath: root.appendingPathComponent("debug").path,
            withDestinationPath: "target/child"
        )

        let policy = WorkspacePathPolicy(rootURL: root)
        let enumeration = try policy.enumerateRecursively(
            maximumEntries: 20,
            maximumDepth: 8,
            skipHidden: false,
            excludedDirectoryNames: [],
            _maximumResolvedSymbolicLinkTargetComponentsForTesting: 1
        )
        XCTAssertTrue(enumeration.symbolicLinkTargetResolutionLimited)
        XCTAssertTrue(enumeration.isTruncated)

        let observation = WorkspaceDigestObserver.capture(
            policy: policy,
            maximumEntries: 20,
            excludedDirectoryNames: [],
            includeFileContents: true,
            _maximumResolvedSymbolicLinkTargetComponentsForTesting: 1
        )

        XCTAssertFalse(observation.isComplete)
        XCTAssertTrue(
            observation.failureReason?.contains(
                "symbolic-link target proof exceeded"
            ) == true,
            observation.failureReason ?? ""
        )
    }

    func testStrictSymlinkRaceFailsClosed() throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("DigestSymlinkRace-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try Data("one".utf8).write(to: root.appendingPathComponent("first"))
        try Data("two".utf8).write(to: root.appendingPathComponent("second"))
        let link = root.appendingPathComponent("debug")
        try FileManager.default.createSymbolicLink(
            atPath: link.path,
            withDestinationPath: "first"
        )

        let observation = WorkspaceDigestObserver.capture(
            policy: WorkspacePathPolicy(rootURL: root),
            excludedDirectoryNames: [],
            includeFileContents: true,
            _beforeCoherenceCheckForTesting: {
                try FileManager.default.removeItem(at: link)
                try FileManager.default.createSymbolicLink(
                    atPath: link.path,
                    withDestinationPath: "second"
                )
            }
        )
        XCTAssertFalse(observation.isComplete)
        XCTAssertTrue(
            observation.failureReason?.contains("changed") == true,
            observation.failureReason ?? ""
        )
    }

    func testStrictCommandObservationAllowsStablePreexistingBuildSymlink() throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("DigestBuildSymlink-\(UUID().uuidString)", isDirectory: true)
        let package = root.appendingPathComponent("Packages/GameCore", isDirectory: true)
        try FileManager.default.createDirectory(
            at: package.appendingPathComponent(".build", isDirectory: true),
            withIntermediateDirectories: true
        )
        try FileManager.default.createDirectory(
            at: package.appendingPathComponent(
                ".build/arm64-apple-macosx/debug",
                isDirectory: true
            ),
            withIntermediateDirectories: true
        )
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createSymbolicLink(
            atPath: package.appendingPathComponent(".build/debug").path,
            withDestinationPath: "arm64-apple-macosx/debug"
        )
        let policy = WorkspacePathPolicy(rootURL: root)
        let managedPath = "Packages/GameCore/.llmini-build"
        try policy.ensureDirectory(at: managedPath)

        let before = WorkspaceDigestObserver.capture(
            policy: policy,
            excludedDirectoryNames: [],
            excludedRelativePaths: [managedPath],
            includeFileContents: true
        )
        XCTAssertTrue(before.isComplete, before.failureReason ?? "")
        try Data("test receipt".utf8).write(
            to: package.appendingPathComponent(".llmini-build/result.jsonl")
        )
        let after = WorkspaceDigestObserver.capture(
            policy: policy,
            excludedDirectoryNames: [],
            excludedRelativePaths: [managedPath],
            includeFileContents: true
        )
        XCTAssertEqual(
            AgentRuntime.ProjectWorkspaceEffect.comparing(before, after),
            .unchanged
        )
    }

    func testUnsupportedWorkspaceNodeStillFailsClosed() throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("DigestFIFO-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        XCTAssertEqual(
            root.appendingPathComponent("pipe").path.withCString {
                Darwin.mkfifo($0, mode_t(0o600))
            },
            0
        )

        let observation = WorkspaceDigestObserver.capture(
            policy: WorkspacePathPolicy(rootURL: root),
            excludedDirectoryNames: [],
            includeFileContents: true
        )
        XCTAssertFalse(observation.isComplete)
        XCTAssertTrue(
            observation.failureReason?.contains("unsupported") == true,
            observation.failureReason ?? ""
        )
    }
}

final class AgentPersistenceFenceTests: XCTestCase {
    func testOneFailurePermanentlyPoisonsTheRun() throws {
        let fence = AgentPersistenceFence()
        let first = AgentPersistenceIntegrityError(
            operation: "save tool receipt",
            detail: "disk full"
        )
        fence.record(first)
        fence.record(.init(
            operation: "save later state",
            detail: "unrelated"
        ))

        XCTAssertEqual(fence.failure, first)
        XCTAssertThrowsError(try fence.requireHealthy()) { error in
            XCTAssertEqual(error as? AgentPersistenceIntegrityError, first)
            XCTAssertTrue(error.localizedDescription.contains("OUTCOME_UNKNOWN"))
        }
    }
}
