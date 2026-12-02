import Foundation
import XCTest
@testable import LLMini

private actor GoalRuntimeEventLog {
    private var events: [String] = []
    private var snapshots: [AgentRuntime.AgentState] = []

    func record(_ state: AgentRuntime.AgentState) async {
        events.append("persistence began")
        await Task.yield()
        snapshots.append(state)
        events.append("persistence finished")
    }

    func append(_ event: String) { events.append(event) }
    func recordedEvents() -> [String] { events }
    func recordedStates() -> [AgentRuntime.AgentState] { snapshots }
}

final class AgentGoalRuntimeTests: XCTestCase {
    func testFreshFailedVerificationInvalidatesAchievementWithoutReplayingWork() async throws {
        let store = AgentRuntime.StateStore(state: try state())
        _ = try await store.reserveGoalAttempt()
        _ = try await store.reserveGoalStep()
        let achieved = try await store.noteGoalVerification(satisfied: true, signature: "before",
            summary: "Current files match", afterStep: true)
        XCTAssertEqual(achieved.goalProgress?.outcome?.kind, .achieved)
        let rejected = try await store.noteGoalVerification(satisfied: false, signature: "after",
            summary: "Current files no longer match the committed changes", afterStep: true)
        XCTAssertEqual(rejected.goalProgress?.outcome?.kind, .error)
        XCTAssertEqual(rejected.goalProgress?.reservedSteps, 1)
        XCTAssertEqual(rejected.goalProgress?.reservedAttempts, 1)
        let next = try await store.reserveGoalStep()
        XCTAssertFalse(next.admitted)
    }

    func testSteeringPreservesGoalBudgetReceiptsAndCompletedStepsAcrossPersistence() async throws {
        var original = try state()
        original.currentStep = 3
        let call = AgentRuntime.ToolCall(name: "read_file", arguments: ["path": .string("README.md")])
        let result = AgentRuntime.ToolResult(callID: call.id, toolName: call.name, content: "verified source", error: nil,
            startedAt: .now, finishedAt: .now, attempt: 1, wasTruncated: false)
        original.contextState.prepare(call)
        original.contextState.record(result)
        original.toolHistory = [result]
        original.requiredReadReceiptsStorage = [.init(runID: original.id,
            exchange: try XCTUnwrap(original.contextState.exchanges.first))]
        original.noteWorkspaceObservation(.complete(fingerprint: "tree-after-read", entryCount: 1), binding: nil)
        original.tasks = [.init(title: "Read source", status: .done)]
        let store = AgentRuntime.StateStore(state: original)
        _ = try await store.reserveGoalAttempt()
        _ = try await store.reserveGoalStep()
        let before = await store.snapshot()
        let correction = AgentRuntime.SteeringCorrection(id: UUID(), text: "Explain in Russian", appliedAfterStep: 999)
        let changed = try await store.applySteering([correction])
        let saved = try roundTrip(changed)
        XCTAssertEqual(saved.steeringCorrectionsStorage?.first?.appliedAfterStep, 3)
        XCTAssertEqual(saved.goalProgress, before.goalProgress)
        XCTAssertEqual(saved.taskContract, before.taskContract)
        XCTAssertEqual(saved.tasks, before.tasks)
        XCTAssertEqual(saved.toolHistory, before.toolHistory)
        XCTAssertEqual(saved.contextState.exchanges, before.contextState.exchanges)
        XCTAssertTrue(MLXFullHistoryTranscriptPolicy.boundedCanonicalMessages(from: saved).first?.content.contains("Explain in Russian") == true)
        XCTAssertTrue(try GGUFAgentTranscriptPolicy.boundedCanonicalMessages(from: saved).first?.content.contains("Explain in Russian") == true)
        XCTAssertEqual(saved.requiredReadReceiptsStorage, before.requiredReadReceiptsStorage)
        XCTAssertEqual(saved.verificationReceipts, before.verificationReceipts)
        XCTAssertEqual(saved.workspaceRevision, before.workspaceRevision)
        XCTAssertEqual(saved.permissionProfile, before.permissionProfile)
        let retried = try await store.applySteering([correction])
        XCTAssertEqual(retried.steeringCorrectionsStorage?.count, 1)
    }

    private func contract(policy: AgentGoalPolicy = .defaultPolicy) throws -> AgentTaskContract {
        try AgentTaskContract(requiredFileContents: [
            .init(path: "Sources/Feature.swift", expectedText: "expected change"),
        ], goalPolicy: policy)
    }

    private func state(
        policy: AgentGoalPolicy = .defaultPolicy,
        admitted: Bool = true,
        startedAt: Date = Date().addingTimeInterval(-5)
    ) throws -> AgentRuntime.AgentState {
        var state = AgentRuntime.AgentState(task: "Make the reviewed change")
        state.taskContract = try contract(policy: policy)
        if admitted { try state.admitGoal(at: startedAt) }
        return state
    }

    private func roundTrip(_ state: AgentRuntime.AgentState) throws -> AgentRuntime.AgentState {
        try JSONDecoder().decode(AgentRuntime.AgentState.self, from: JSONEncoder().encode(state))
    }

    func testInitialAdmissionFreezesClockExactlyOnce() throws {
        let start = Date().addingTimeInterval(-10)
        var state = try state(admitted: false)
        XCTAssertNil(state.goalProgress)
        try state.admitGoal(at: start)
        let original = try XCTUnwrap(state.goalProgress)
        try state.admitGoal(at: start.addingTimeInterval(2))
        XCTAssertEqual(state.goalProgress?.startedAt, original.startedAt)
        XCTAssertEqual(state.goalProgress?.deadline, original.deadline)
        XCTAssertEqual(state.goalProgress?.reservedAttempts, 0)
        XCTAssertEqual(state.goalProgress?.reservedSteps, 0)
        XCTAssertNoThrow(try state.validateGoalBinding())
    }

    func testMissingGoalProgressRefusesResumeWithoutStartingNewClock() throws {
        var state = try state(admitted: false)
        XCTAssertThrowsError(try state.prepareGoalForResume(at: .now, explicitBlockedResume: false)) {
            guard case AgentRuntime.GoalStateError.missingProgress = $0 else { return XCTFail("\($0)") }
        }
        XCTAssertNil(state.goalProgress)
        XCTAssertThrowsError(try state.validateGoalBinding())
    }

    func testAdmissionCannotCreateFreshBudgetAfterAProviderWasPrepared() throws {
        var state = try state(admitted: false)
        var context = state.contextState
        context.prepare(.init(name: "read_file", arguments: ["path": .string("Sources/Feature.swift")]))
        state.contextState = context
        XCTAssertThrowsError(try state.admitGoal(at: .now)) {
            guard case AgentRuntime.GoalStateError.alreadyStarted = $0 else { return XCTFail("\($0)") }
        }
        XCTAssertNil(state.goalProgress)
    }

    func testContractChangesCannotResetOrReplaceSavedPolicy() throws {
        var state = try state()
        let original = state.goalProgress
        let changedPolicy = try AgentGoalPolicy(maximumSteps: 49)
        state.applyReviewedTaskContract(try contract(policy: changedPolicy))
        XCTAssertEqual(state.goalProgress, original)
        XCTAssertThrowsError(try state.validateGoalBinding())
        XCTAssertThrowsError(try state.admitGoal(at: .now))
        XCTAssertThrowsError(try state.prepareGoalForResume(at: .now, explicitBlockedResume: true))
        XCTAssertEqual(state.goalProgress, original)
        state.taskContract = nil
        XCTAssertThrowsError(try state.validateGoalBinding())
        XCTAssertEqual(state.goalProgress, original)
    }

    func testOrdinaryResumePreservesDurableReservationsAndDeadline() throws {
        let start = Date().addingTimeInterval(-10)
        var state = try state(startedAt: start)
        var progress = try XCTUnwrap(state.goalProgress)
        XCTAssertTrue(progress.reserveAttempt(at: start))
        XCTAssertTrue(progress.reserveStep(at: start))
        state.goalProgress = progress
        var saved = try roundTrip(state)
        XCTAssertTrue(try saved.prepareGoalForResume(at: .now, explicitBlockedResume: false))
        XCTAssertEqual(saved.goalProgress?.reservedSteps, 1)
        XCTAssertEqual(saved.goalProgress?.reservedAttempts, 1)
        XCTAssertEqual(saved.goalProgress?.deadline, progress.deadline)
        XCTAssertEqual(saved.goalProgress?.startedAt, progress.startedAt)
    }

    func testOfflineElapsedTimeExhaustsResumeInsteadOfRenewingBudget() throws {
        let policy = try AgentGoalPolicy(maximumDurationSeconds: 30)
        var state = try state(policy: policy, startedAt: Date().addingTimeInterval(-60))
        let deadline = state.goalProgress?.deadline
        XCTAssertFalse(try state.prepareGoalForResume(at: .now, explicitBlockedResume: false))
        XCTAssertEqual(state.goalProgress?.outcome?.limit, .time)
        XCTAssertEqual(state.goalProgress?.deadline, deadline)
        XCTAssertEqual(try roundTrip(state).goalProgress, state.goalProgress)
    }

    func testBlockedResumeIsExplicitAndPreservesAllAccounting() throws {
        let start = Date().addingTimeInterval(-10)
        var state = try state(policy: .init(maximumRepeatedState: 2), startedAt: start)
        var progress = try XCTUnwrap(state.goalProgress)
        XCTAssertTrue(progress.reserveAttempt(at: start))
        for seconds in 1...2 {
            let now = start.addingTimeInterval(TimeInterval(seconds))
            XCTAssertTrue(progress.reserveStep(at: now))
            progress.verify(satisfied: false, signature: "same-facts", summary: "Expected content is absent",
                afterStep: true, at: now)
        }
        state.goalProgress = progress
        XCTAssertFalse(try state.prepareGoalForResume(at: .now, explicitBlockedResume: false))
        XCTAssertEqual(state.goalProgress, progress)
        XCTAssertTrue(try state.prepareGoalForResume(at: .now, explicitBlockedResume: true))
        XCTAssertNil(state.goalProgress?.outcome)
        XCTAssertEqual(state.goalProgress?.reservedSteps, progress.reservedSteps)
        XCTAssertEqual(state.goalProgress?.reservedAttempts, progress.reservedAttempts)
        XCTAssertEqual(state.goalProgress?.consecutiveUnchangedSteps, 2)
        XCTAssertEqual(state.goalProgress?.lastVerifiedStep, 2)
        XCTAssertEqual(state.goalProgress?.lastProgressSignature, progress.lastProgressSignature)
        XCTAssertEqual(state.goalProgress?.deadline, progress.deadline)
    }

    func testUnknownMutationCannotBeClearedByGoalResume() throws {
        var state = try state()
        let original = state.goalProgress
        var context = state.contextState
        context.prepare(.init(name: "write_file", arguments: ["path": .string("Sources/Feature.swift")]))
        state.contextState = context
        XCTAssertThrowsError(try state.prepareGoalForResume(at: .now, explicitBlockedResume: true)) {
            guard case AgentRuntime.GoalStateError.unknownMutationOutcome = $0 else { return XCTFail("\($0)") }
        }
        XCTAssertEqual(state.goalProgress, original)
        XCTAssertNotNil(AgentRuntime.InterruptedToolCallPolicy.firstUnknownSideEffect(in: state))
    }

    func testLegacyStateWithoutGoalStorageRemainsNoOp() async throws {
        let original = AgentRuntime.AgentState(task: "Read the README")
        let encoded = try JSONEncoder().encode(original)
        var object = try XCTUnwrap(JSONSerialization.jsonObject(with: encoded) as? [String: Any])
        object.removeValue(forKey: "goalProgressStorage")
        var legacy = try JSONDecoder().decode(AgentRuntime.AgentState.self,
            from: JSONSerialization.data(withJSONObject: object))
        try legacy.admitGoal(at: .now)
        XCTAssertTrue(try legacy.prepareGoalForResume(at: .now, explicitBlockedResume: false))
        XCTAssertEqual(legacy, original)
        let store = AgentRuntime.StateStore(state: legacy)
        let attempt = try await store.reserveGoalAttempt()
        let step = try await store.reserveGoalStep()
        let time = try await store.checkGoalTime()
        XCTAssertTrue(attempt.admitted)
        XCTAssertTrue(step.admitted)
        XCTAssertTrue(time.admitted)
        XCTAssertNil(time.state.goalProgress)
        let verified = try await store.noteGoalVerification(satisfied: true, signature: "ignored",
            summary: "Ignored without a Goal", afterStep: true)
        XCTAssertNil(verified.goalProgress)
    }

    func testStateStoreRejectsMissingAndMismatchedGoalBindings() async throws {
        let missing = try state(admitted: false)
        var mismatched = try state()
        mismatched.taskContract = try contract(policy: .init(maximumSteps: 49))
        for initial in [missing, mismatched] {
            let store = AgentRuntime.StateStore(state: initial)
            do {
                _ = try await store.reserveGoalAttempt()
                XCTFail("Invalid frozen binding admitted inference")
            } catch { XCTAssertTrue(error is AgentRuntime.GoalStateError) }
            do {
                _ = try await store.reserveGoalStep()
                XCTFail("Invalid frozen binding admitted a provider")
            } catch { XCTAssertTrue(error is AgentRuntime.GoalStateError) }
            let saved = await store.snapshot()
            XCTAssertEqual(saved.goalProgress, initial.goalProgress)
        }
    }

    func testStateStoreReservationsAndDuplicateVerificationAreDurable() async throws {
        let store = AgentRuntime.StateStore(state: try state())
        let attempt = try await store.reserveGoalAttempt()
        let step = try await store.reserveGoalStep()
        XCTAssertTrue(attempt.admitted)
        XCTAssertTrue(step.admitted)
        let first = try await store.noteGoalVerification(satisfied: false, signature: "current-hash",
            summary: "Content still absent", afterStep: true)
        let repeated = try await store.noteGoalVerification(satisfied: false, signature: "current-hash",
            summary: "Content still absent", afterStep: true)
        XCTAssertEqual(first.goalProgress?.consecutiveUnchangedSteps, 1)
        XCTAssertEqual(repeated.goalProgress?.consecutiveUnchangedSteps, 1)
        let saved = try roundTrip(repeated)
        XCTAssertEqual(saved.goalProgress?.reservedSteps, 1)
        XCTAssertEqual(saved.goalProgress?.reservedAttempts, 1)
        XCTAssertEqual(saved.goalProgress?.lastVerifiedStep, 1)
    }

    func testStateStoreFinalStepMayAchieveAndLaterFailuresStaySticky() async throws {
        let store = AgentRuntime.StateStore(state: try state(policy: .init(maximumSteps: 1)))
        let admission = try await store.reserveGoalStep()
        XCTAssertTrue(admission.admitted)
        let finished = try await store.noteGoalVerification(satisfied: true, signature: "current-hash",
            summary: "All current criteria are verified", afterStep: true)
        XCTAssertEqual(finished.goalProgress?.outcome?.kind, .achieved)
        let failed = try await store.failGoal(reason: "Later cleanup")
        XCTAssertEqual(failed.goalProgress?.outcome, finished.goalProgress?.outcome)
        let refused = try await store.reserveGoalStep()
        XCTAssertFalse(refused.admitted)
        XCTAssertEqual(refused.state.goalProgress?.reservedSteps, 1)
    }

    func testAgentLoopPersistsAttemptAndStepBeforeReturningAdmission() async throws {
        let log = GoalRuntimeEventLog()
        let provider = AgentRuntime.ClosureToolProvider(definitions: [
            .init(name: "inspect_fixture", description: "Read-only fixture", arguments: [:], permission: .readOnly),
        ]) { _, _ in
            await log.append("provider entered")
            return .success("fixture")
        }
        let runtime = try AgentRuntime.ToolRuntime(providers: [provider])
        let initial = try state()
        let loop = AgentRuntime.AgentLoop(toolRuntime: runtime, initialState: initial)
        let attempt = try await loop.reserveGoalAttempt { await log.record($0) }
        XCTAssertTrue(attempt)
        await log.append("attempt admitted")
        let step = try await loop.reserveGoalStep { await log.record($0) }
        XCTAssertTrue(step)
        let result = await loop.execute(.init(name: "inspect_fixture"),
            context: .init(taskID: initial.id, taskContract: initial.taskContract))
        XCTAssertTrue(result.succeeded)
        let events = await log.recordedEvents()
        XCTAssertEqual(events, ["persistence began", "persistence finished", "attempt admitted",
            "persistence began", "persistence finished", "provider entered"])
        let saved = await log.recordedStates()
        XCTAssertEqual(saved.map { $0.goalProgress?.reservedAttempts }, [1, 1])
        XCTAssertEqual(saved.map { $0.goalProgress?.reservedSteps }, [0, 1])
    }

    func testAgentLoopPersistsDeniedReservationAndVerificationOutcome() async throws {
        let log = GoalRuntimeEventLog()
        let runtime = try AgentRuntime.ToolRuntime(providers: [])
        let loop = AgentRuntime.AgentLoop(toolRuntime: runtime,
            initialState: try state(policy: .init(maximumAttempts: 1)))
        let first = try await loop.reserveGoalAttempt { await log.record($0) }
        let denied = try await loop.reserveGoalAttempt { await log.record($0) }
        XCTAssertTrue(first)
        XCTAssertFalse(denied)
        let saved = await log.recordedStates()
        XCTAssertEqual(saved.last?.goalProgress?.outcome?.limit, .attempts)
        XCTAssertEqual(saved.last?.goalProgress?.reservedAttempts, 1)

        let achievedLoop = AgentRuntime.AgentLoop(toolRuntime: runtime, initialState: try state())
        let finished = try await achievedLoop.noteGoalVerification(satisfied: true,
            signature: "all-current-facts", summary: "All criteria are verified", afterStep: false,
            onState: { await log.record($0) })
        let snapshots = await log.recordedStates()
        XCTAssertEqual(finished?.goalProgress?.outcome?.kind, .achieved)
        XCTAssertEqual(snapshots.last?.goalProgress?.outcome, finished?.goalProgress?.outcome)
    }

    func testAgentLoopWithoutProductionStateKeepsExistingBehavior() async throws {
        let loop = AgentRuntime.AgentLoop(toolRuntime: try .init(providers: []))
        let attempt = try await loop.reserveGoalAttempt()
        let step = try await loop.reserveGoalStep()
        let time = try await loop.checkGoalTime()
        XCTAssertTrue(attempt)
        XCTAssertTrue(step)
        XCTAssertTrue(time)
        let result = try await loop.failGoal(reason: "No owned Goal state")
        XCTAssertNil(result)
    }

    private func blockedClarificationState() throws -> AgentRuntime.AgentState {
        let start = Date().addingTimeInterval(-10)
        var value = try state(policy: .init(maximumRepeatedState: 2), startedAt: start)
        var progress = try XCTUnwrap(value.goalProgress)
        for _ in 0..<2 {
            XCTAssertTrue(progress.reserveStep(at: start))
            progress.verify(satisfied: false, signature: "same", summary: "Need owner information", afterStep: true, at: start)
        }
        value.goalProgress = progress
        return value
    }

    func testBlockedClarificationPersistsExactlyWithoutChangingContractOrBudgets() throws {
        var value = try blockedClarificationState()
        let progress = value.goalProgress, contract = value.taskContract
        let reply = "  Use the existing parser in Sources/Parser.swift.\n"
        try value.addGoalClarification(reply)
        try value.addGoalClarification(reply)
        try value.addGoalClarification(" \n\t")
        XCTAssertEqual(value.goalClarifications, [reply])
        XCTAssertEqual(value.goalProgress, progress)
        XCTAssertEqual(value.taskContract, contract)
        let saved = try roundTrip(value)
        XCTAssertEqual(saved.goalClarifications, [reply])
        XCTAssertNoThrow(try saved.validateGoalBinding())
    }

    func testClarificationRejectsActiveRunAndUnknownMutation() throws {
        var active = try state()
        XCTAssertThrowsError(try active.addGoalClarification("New information"))
        var blocked = try blockedClarificationState()
        var context = blocked.contextState
        context.prepare(.init(name: "write_file", arguments: ["path": .string("Sources/Feature.swift")]))
        blocked.contextState = context
        let progress = blocked.goalProgress
        XCTAssertThrowsError(try blocked.addGoalClarification("Please continue"))
        XCTAssertTrue(blocked.goalClarifications.isEmpty)
        XCTAssertEqual(blocked.goalProgress, progress)
    }

    func testClarificationBoundsCountUTF8AndAggregateBytesWithoutTruncating() throws {
        var counted = try blockedClarificationState()
        for number in 1...8 { try counted.addGoalClarification("Distinct reply \(number)") }
        XCTAssertThrowsError(try counted.addGoalClarification("Ninth distinct reply"))
        XCTAssertEqual(counted.goalClarifications.count, 8)
        var bytes = try blockedClarificationState()
        let full = String(repeating: "🙂", count: 1_024)
        try bytes.addGoalClarification(full)
        XCTAssertEqual(bytes.goalClarifications, [full])
        XCTAssertThrowsError(try bytes.addGoalClarification(full + "x"))
        XCTAssertThrowsError(try bytes.addGoalClarification("nul\0byte"))
        var aggregate = try blockedClarificationState()
        for number in 1...4 { try aggregate.addGoalClarification(String(repeating: String(number), count: 4_096)) }
        XCTAssertThrowsError(try aggregate.addGoalClarification("x"))
        XCTAssertEqual(aggregate.goalClarifications.reduce(0) { $0 + $1.utf8.count }, 16_384)
    }

    func testInvalidPersistedClarificationsFailBindingInsteadOfBeingSilentlyDiscarded() throws {
        let invalid = [[" "], ["nul\0byte"], ["duplicate", "duplicate"],
            [String(repeating: "x", count: 4_097)], Array(repeating: "entry", count: 9)]
        for entries in invalid {
            var value = try blockedClarificationState()
            value.goalClarificationsStorage = entries
            let saved = try roundTrip(value)
            XCTAssertEqual(saved.goalClarifications, entries)
            XCTAssertThrowsError(try saved.validateGoalBinding())
        }
        var legacy = AgentRuntime.AgentState(task: "Ordinary task")
        legacy.goalClarificationsStorage = ["Unbound reply"]
        XCTAssertThrowsError(try legacy.validateGoalBinding())
    }
}
