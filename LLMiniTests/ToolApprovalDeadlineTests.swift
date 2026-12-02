import Foundation
import XCTest
@testable import LLMini

/// Generic provider deadlines are gone. Approval, denial, cancellation and
/// execution-time measurement remain independent of command-specific timeouts.
final class ToolApprovalDeadlineTests: XCTestCase {
    func testApprovalLongerThanExecutionBudgetStillExecutesExactlyOnce() async throws {
        let events = ApprovalDeadlineEvents()
        let runtime = try Self.runtime(seconds: 0.2) { _, _ in
            await events.append("provider")
            try await ToolExecutionDeadlineScope.withSuspended {
                await events.append("permission")
                try await Task.sleep(for: .milliseconds(650))
            }
            try Task.checkCancellation()
            await events.append("effect")
            return .success("approved result")
        }

        let result = await Self.execute(runtime)
        let recorded = await events.snapshot()
        XCTAssertTrue(result.succeeded, result.content)
        XCTAssertEqual(result.attempt, 1)
        XCTAssertEqual(recorded, ["provider", "permission", "effect"])
        XCTAssertGreaterThan(result.finishedAt.timeIntervalSince(result.startedAt), 0.6)
    }

    func testApprovalAndProviderWorkCanExceedLegacyExecutionBudget() async throws {
        let events = ApprovalDeadlineEvents()
        let runtime = try Self.runtime(seconds: 0.02) { _, _ in
            try await Task.sleep(for: .milliseconds(30))
            try await ToolExecutionDeadlineScope.withSuspended {
                await events.append("permission")
                try await Task.sleep(for: .milliseconds(50))
            }
            await events.append("post-approval-work")
            try await Task.sleep(for: .milliseconds(30))
            await events.append("finished")
            return .success("finished")
        }
        let result = await Self.execute(runtime)
        let recorded = await events.snapshot()
        XCTAssertTrue(result.succeeded, result.content)
        XCTAssertEqual(result.attempt, 1)
        XCTAssertEqual(recorded, ["permission", "post-approval-work", "finished"])
    }

    func testExplicitCancellationDuringApprovalJoinsWithoutExternalReleaseOrEffect() async throws {
        let entered = ApprovalDeadlineGate()
        let events = ApprovalDeadlineEvents()
        let runtime = try Self.runtime(seconds: 0.2) { _, _ in
            try await ToolExecutionDeadlineScope.withSuspended {
                await entered.open()
                // Cooperative stand-in for the controller's cancellation-aware
                // continuation. This test never releases the permission wait.
                try await Task.sleep(for: .seconds(30))
            }
            await events.append("effect")
            return .success("must not execute")
        }
        let execution = Task { await Self.execute(runtime) }
        await entered.wait()
        execution.cancel()

        let result = await execution.value
        let recorded = await events.snapshot()
        XCTAssertEqual(result.error, .cancelled)
        XCTAssertEqual(result.attempt, 1)
        XCTAssertTrue(recorded.isEmpty)
    }

    func testParentCancellationJoinsProviderBeforeReturning() async throws {
        let entered = ApprovalDeadlineGate()
        let cancelledProvider = ApprovalDeadlineGate()
        let releaseProvider = ApprovalDeadlineGate()
        let effects = ApprovalDeadlineEvents()
        let runtime = try Self.runtime(seconds: 0.2) { _, _ in
            await entered.open()
            do { try await Task.sleep(for: .seconds(30)) }
            catch {
                await cancelledProvider.open()
                await releaseProvider.wait()
                throw error
            }
            await effects.append("effect")
            return .success("must not execute")
        }
        let execution = Task { await Self.execute(runtime) }
        await entered.wait()
        execution.cancel()
        await cancelledProvider.wait()
        await releaseProvider.open()
        let result = await execution.value
        let recorded = await effects.snapshot()
        XCTAssertEqual(result.error, .cancelled)
        XCTAssertEqual(result.outcomeKind, .cancelled)
        XCTAssertEqual(result.attempt, 1)
        XCTAssertTrue(recorded.isEmpty)
        let trace = await runtime.executionTrace()
        XCTAssertEqual(trace.count, 1)
        XCTAssertEqual(trace.first?.result.error, .cancelled)
    }

    func testNestedRuntimeApprovalSuspendsBothInheritedExecutionBudgets() async throws {
        let events = ApprovalDeadlineEvents()
        let child = try Self.runtime(name: "child", seconds: 0.25) { _, _ in
            try await ToolExecutionDeadlineScope.withSuspended {
                await events.append("child-permission")
                try await Task.sleep(for: .milliseconds(750))
            }
            try Task.checkCancellation()
            await events.append("child-effect")
            return .success("child completed")
        }
        let parent = try Self.runtime(seconds: 0.3) { _, context in
            let result = await child.execute(.init(name: "child"), context: context, maximumAttempts: 1)
            if let error = result.error { throw error }
            await events.append("parent-completed")
            return .success(result.content)
        }

        let result = await Self.execute(parent)
        let recorded = await events.snapshot()
        XCTAssertTrue(result.succeeded, result.content)
        XCTAssertEqual(recorded, ["child-permission", "child-effect", "parent-completed"])
        let childTrace = await child.executionTrace()
        XCTAssertEqual(childTrace.count, 1)
        XCTAssertTrue(childTrace.first?.result.succeeded == true)
    }

    func testDenialAfterLongApprovalIsNotTimeoutOrAutomaticRetry() async throws {
        let events = ApprovalDeadlineEvents()
        let runtime = try Self.runtime(seconds: 0.2) { _, _ in
            await events.append("provider")
            let approved = try await ToolExecutionDeadlineScope.withSuspended {
                try await Task.sleep(for: .milliseconds(650))
                return false
            }
            guard approved else { throw AgentRuntime.ToolError.permissionDenied("owner declined") }
            await events.append("effect")
            return .success("must not execute")
        }

        // The largest runtime retry allowance must still respect typed denial.
        let result = await runtime.execute(.init(name: "operation"), context: .init(taskID: UUID()), maximumAttempts: 4)
        let recorded = await events.snapshot()
        XCTAssertEqual(result.error, .permissionDenied("owner declined"))
        XCTAssertEqual(result.attempt, 1)
        XCTAssertEqual(recorded, ["provider"])
    }

    func testApprovalCancellationInSiblingTaskDoesNotCancelUnrelatedWork() async throws {
        let entered = ApprovalDeadlineGate()
        let approvalRuntime = try Self.runtime(seconds: 0.02) { _, _ in
            try await ToolExecutionDeadlineScope.withSuspended {
                await entered.open()
                try await Task.sleep(for: .seconds(30))
            }
            return .success("must not execute")
        }
        let unrelated = try Self.runtime(seconds: 0.02) { _, _ in
            try await Task.sleep(for: .milliseconds(50))
            return .success("unrelated finished")
        }
        let pending = Task { await Self.execute(approvalRuntime) }
        await entered.wait()
        let other = await Self.execute(unrelated)
        pending.cancel()
        let cancelled = await pending.value
        XCTAssertTrue(other.succeeded, other.content)
        XCTAssertEqual(cancelled.error, .cancelled)
        XCTAssertEqual(other.attempt, 1)
    }

    func testLongProviderWithoutApprovalRemainsExplicitlyCancellable() async throws {
        let entered = ApprovalDeadlineGate()
        let events = ApprovalDeadlineEvents()
        let runtime = try Self.runtime(seconds: 0.02) { _, _ in
            await events.append("provider")
            await entered.open()
            try await Task.sleep(for: .seconds(30))
            await events.append("finished")
            return .success("must not execute")
        }
        let execution = Task { await Self.execute(runtime) }
        await entered.wait()
        execution.cancel()
        let result = await execution.value
        let recorded = await events.snapshot()
        XCTAssertEqual(result.error, .cancelled)
        XCTAssertEqual(recorded, ["provider"])
    }

    func testNestedProviderCanFinishBeyondLegacyOuterDeadline() async throws {
        let events = ApprovalDeadlineEvents()
        let child = try Self.runtime(name: "child", seconds: 0.01) { _, _ in
            try await ToolExecutionDeadlineScope.withSuspended {
                await events.append("permission")
                try await Task.sleep(for: .milliseconds(50))
            }
            await events.append("child-active-work")
            try await Task.sleep(for: .milliseconds(50))
            await events.append("finished")
            return .success("child finished")
        }
        let parent = try Self.runtime(seconds: 0.02) { _, context in
            let result = await child.execute(.init(name: "child"), context: context, maximumAttempts: 1)
            if let error = result.error { throw error }
            return .success(result.content)
        }
        let result = await Self.execute(parent)
        let recorded = await events.snapshot()
        XCTAssertTrue(result.succeeded, result.content)
        XCTAssertEqual(recorded, ["permission", "child-active-work", "finished"])
        let childTrace = await child.executionTrace()
        XCTAssertEqual(childTrace.count, 1)
        XCTAssertTrue(childTrace.first?.result.succeeded == true)
    }

    private static func runtime(
        name: String = "operation",
        seconds: TimeInterval,
        body: @escaping @Sendable (AgentRuntime.ToolCall, AgentRuntime.ToolExecutionContext) async throws -> AgentRuntime.ToolOutcome
    ) throws -> AgentRuntime.ToolRuntime {
        try AgentRuntime.ToolRuntime(providers: [AgentRuntime.ClosureToolProvider(
            definitions: [.init(name: name, description: "Owned approval test", permission: .workspaceMutation,
                                timeoutSeconds: seconds)],
            body: body
        )])
    }

    private static func execute(_ runtime: AgentRuntime.ToolRuntime) async -> AgentRuntime.ToolResult {
        await runtime.execute(.init(name: "operation"), context: .init(taskID: UUID()), maximumAttempts: 1)
    }
}

private actor ApprovalDeadlineEvents {
    private var events: [String] = []
    func append(_ value: String) { events.append(value) }
    func snapshot() -> [String] { events }
}

private actor ApprovalDeadlineGate {
    private var opened = false
    private var waiters: [CheckedContinuation<Void, Never>] = []
    func open() {
        opened = true
        let pending = waiters
        waiters.removeAll()
        for waiter in pending { waiter.resume() }
    }
    func wait() async {
        guard !opened else { return }
        await withCheckedContinuation { waiters.append($0) }
    }
}
