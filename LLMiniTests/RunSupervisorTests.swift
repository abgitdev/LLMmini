import XCTest
@testable import LLMini

@MainActor
private final class AsyncGate {
    private(set) var isOpen = false
    private var waiters: [CheckedContinuation<Void, Never>] = []

    func wait() async {
        guard !isOpen else { return }
        await withCheckedContinuation { continuation in
            waiters.append(continuation)
        }
    }

    func open() {
        guard !isOpen else { return }
        isOpen = true
        let pending = waiters
        waiters.removeAll()
        pending.forEach { $0.resume() }
    }
}

@MainActor
private final class OutcomeRecorder {
    var values: [RunSupervisor.Outcome] = []
}

@MainActor
private final class ErrorRecorder {
    var lifecycleError: RunSupervisor.LifecycleError?
}

@MainActor
private final class CounterBox {
    var value = 0
}

private enum LifecycleActionTestError: Error, Equatable {
    case expected
}

final class RunSupervisorTests: XCTestCase {
    @MainActor
    func testLateCleanupRegistrationsJoinBeforeCompletionEvenWhenCancelled() async throws {
        for cancel in [false, true] {
            let supervisor = RunSupervisor()
            let operation = AsyncGate(), cleanupStarted = AsyncGate(), cleanup = AsyncGate()
            let first = AsyncGate(), second = AsyncGate(), firstJoined = AsyncGate(), batchStarted = AsyncGate()
            supervisor.cleanupBatchStartedForTesting = { batchStarted.open() }
            var completed = false, secondJoined = false
            defer { operation.open(); cleanup.open(); first.open(); second.open() }
            let handle = try supervisor.start(operation: { _ in await operation.wait() },
                cleanup: { _, _ in cleanupStarted.open(); await cleanup.wait() },
                onCompletion: { _, _ in
                    XCTAssertTrue(firstJoined.isOpen)
                    XCTAssertTrue(secondJoined)
                    completed = true
                })
            if cancel { XCTAssertTrue(supervisor.requestCancellation(for: handle.id)) }
            operation.open()
            await cleanupStarted.wait()
            let a = Task { @MainActor in
                await first.wait(); firstJoined.open(); return false
            }
            XCTAssertTrue(supervisor.retainCleanupTask(a, for: handle.id))
            cleanup.open()
            await batchStarted.wait()
            XCTAssertFalse(completed)
            XCTAssertThrowsError(try supervisor.start(operation: { _ in }))
            let b = Task { @MainActor in
                await second.wait(); secondJoined = true; return true
            }
            XCTAssertTrue(supervisor.retainCleanupTask(b, for: handle.id))
            first.open()
            await firstJoined.wait()
            await Task.yield()
            XCTAssertFalse(completed, "A registration during drain must also be joined")
            XCTAssertTrue(supervisor.hasActiveRun)
            second.open()
            let outcome = try await supervisor.wait(for: handle)
            XCTAssertEqual(outcome, cancel ? .cancelled : .completed)
            XCTAssertTrue(completed)
            XCTAssertEqual(supervisor.state, .idle)
            XCTAssertFalse(supervisor.retainCleanupTask(b, for: handle.id))
        }
    }

    @MainActor
    func testOptInCancellationPreludeRunsAfterImmediateCancellation() async throws {
        let supervisor = RunSupervisor()
        let operationEntries = CounterBox()
        let handle = try supervisor.start(
            operation: { _ in
                operationEntries.value += 1
                try Task.checkCancellation()
            },
            runsOperationWhenInitiallyCancelled: true
        )

        XCTAssertTrue(supervisor.requestCancellation(for: handle.id))
        let outcome = try await supervisor.wait(for: handle)
        XCTAssertEqual(outcome, .cancelled)
        XCTAssertEqual(operationEntries.value, 1)
        XCTAssertEqual(supervisor.state, .idle)
    }

    @MainActor
    func testDefaultImmediateCancellationStillSkipsOperation() async throws {
        let supervisor = RunSupervisor()
        let operationEntries = CounterBox()
        let handle = try supervisor.start(operation: { _ in
            operationEntries.value += 1
        })

        XCTAssertTrue(supervisor.requestCancellation(for: handle.id))
        let outcome = try await supervisor.wait(for: handle)
        XCTAssertEqual(outcome, .cancelled)
        XCTAssertEqual(operationEntries.value, 0)
        XCTAssertEqual(supervisor.state, .idle)
    }

    @MainActor
    func testRejectsSecondStartWhileRunIsActive() async throws {
        let supervisor = RunSupervisor()
        let started = AsyncGate()
        let release = AsyncGate()

        let handle = try supervisor.start(operation: { _ in
            started.open()
            await release.wait()
        })
        await started.wait()

        XCTAssertEqual(supervisor.state, .running(handle.id))
        XCTAssertThrowsError(try supervisor.start(operation: { _ in })) {
            XCTAssertEqual($0 as? RunSupervisor.StartError, .alreadyRunning)
        }

        release.open()
        _ = try await supervisor.wait(for: handle)
        XCTAssertEqual(supervisor.state, .idle)
    }

    @MainActor
    func testCancellationKeepsSlotUntilOperationAndCleanupExit() async throws {
        let supervisor = RunSupervisor()
        let started = AsyncGate()
        let release = AsyncGate()
        let outcomes = OutcomeRecorder()

        let handle = try supervisor.start(
            operation: { _ in
                started.open()
                await release.wait()
            },
            onCompletion: { _, outcome in outcomes.values.append(outcome) }
        )
        await started.wait()

        XCTAssertTrue(supervisor.requestCancellation())
        XCTAssertFalse(supervisor.requestCancellation())
        XCTAssertEqual(supervisor.state, .cancelling(handle.id))
        XCTAssertTrue(supervisor.hasActiveRun)

        release.open()
        let outcome = try await supervisor.wait(for: handle)
        XCTAssertEqual(outcome, .cancelled)
        XCTAssertEqual(outcomes.values, [.cancelled])
        XCTAssertEqual(supervisor.state, .idle)
    }

    @MainActor
    func testCancelAndWaitKeepsExclusiveLatchThroughLifecycleAction() async throws {
        let supervisor = RunSupervisor()
        let started = AsyncGate()
        let release = AsyncGate()
        let cancellationSignalled = AsyncGate()
        let actionStarted = AsyncGate()
        let releaseAction = AsyncGate()
        let actionRan = AsyncGate()

        _ = try supervisor.start(
            operation: { _ in
                started.open()
                await release.wait()
            },
            onCancel: { _ in cancellationSignalled.open() }
        )
        await started.wait()

        let waiter = Task { @MainActor in
            try await supervisor.cancelAndWait {
                actionStarted.open()
                XCTAssertThrowsError(try supervisor.start(operation: { _ in })) {
                    XCTAssertEqual(
                        $0 as? RunSupervisor.StartError,
                        .transitionInProgress
                    )
                }
                await releaseAction.wait()
                XCTAssertThrowsError(try supervisor.start(operation: { _ in })) {
                    XCTAssertEqual(
                        $0 as? RunSupervisor.StartError,
                        .transitionInProgress
                    )
                }
                actionRan.open()
            }
        }
        await cancellationSignalled.wait()
        XCTAssertFalse(actionRan.isOpen)

        release.open()
        await actionStarted.wait()
        XCTAssertThrowsError(try supervisor.start(operation: { _ in })) {
            XCTAssertEqual($0 as? RunSupervisor.StartError, .transitionInProgress)
        }
        XCTAssertFalse(actionRan.isOpen)
        releaseAction.open()
        _ = try await waiter.value
        XCTAssertTrue(actionRan.isOpen)
        XCTAssertEqual(supervisor.state, .idle)
    }

    @MainActor
    func testCancelAndWaitPropagatesAsyncActionFailureAndReleasesLatch() async throws {
        let supervisor = RunSupervisor()
        let actionStarted = AsyncGate()
        let releaseAction = AsyncGate()

        let waiter = Task { @MainActor in
            try await supervisor.cancelAndWait {
                actionStarted.open()
                await releaseAction.wait()
                throw LifecycleActionTestError.expected
            }
        }

        await actionStarted.wait()
        XCTAssertThrowsError(try supervisor.start(operation: { _ in })) {
            XCTAssertEqual($0 as? RunSupervisor.StartError, .transitionInProgress)
        }
        releaseAction.open()

        do {
            _ = try await waiter.value
            XCTFail("Expected lifecycle action failure")
        } catch {
            XCTAssertEqual(error as? LifecycleActionTestError, .expected)
        }

        let handle = try supervisor.start(operation: { _ in })
        let outcome = try await supervisor.wait(for: handle)
        XCTAssertEqual(outcome, .completed)
    }

    @MainActor
    func testCancelledReplaceDoesNotStartReplacementAfterDrain() async throws {
        let supervisor = RunSupervisor()
        let started = AsyncGate()
        let release = AsyncGate()
        let cancellationSignalled = AsyncGate()
        let replacementStarted = AsyncGate()

        _ = try supervisor.start(
            operation: { _ in
                started.open()
                await release.wait()
            },
            onCancel: { _ in cancellationSignalled.open() }
        )
        await started.wait()

        let replacement = Task { @MainActor in
            try await supervisor.replace(operation: { _ in
                replacementStarted.open()
            })
        }
        await cancellationSignalled.wait()
        replacement.cancel()
        release.open()

        do {
            _ = try await replacement.value
            XCTFail("Cancelled replacement unexpectedly started")
        } catch is CancellationError {
            // Expected: the transition drains the old run but never starts a new one.
        }
        XCTAssertFalse(replacementStarted.isOpen)
        XCTAssertEqual(supervisor.state, .idle)
    }

    @MainActor
    func testCancelledWaiterStillJoinsOwnedRun() async throws {
        let supervisor = RunSupervisor()
        let started = AsyncGate()
        let release = AsyncGate()
        let waiterReturned = AsyncGate()

        let handle = try supervisor.start(operation: { _ in
            started.open()
            await release.wait()
        })
        await started.wait()

        let waiter = Task { @MainActor in
            _ = try await supervisor.wait(for: handle)
            waiterReturned.open()
        }
        waiter.cancel()
        await Task.yield()
        XCTAssertFalse(waiterReturned.isOpen)

        release.open()
        _ = try await waiter.value
        XCTAssertTrue(waiterReturned.isOpen)
        XCTAssertEqual(supervisor.state, .idle)
    }

    @MainActor
    func testCleanupIsJoinedBeforeSlotIsReleased() async throws {
        let supervisor = RunSupervisor()
        let cleanupStarted = AsyncGate()
        let releaseCleanup = AsyncGate()

        let handle = try supervisor.start(
            operation: { _ in },
            cleanup: { _, _ in
                cleanupStarted.open()
                await releaseCleanup.wait()
            }
        )
        await cleanupStarted.wait()

        XCTAssertEqual(supervisor.state, .finishing(handle.id))
        XCTAssertTrue(supervisor.hasActiveRun)
        releaseCleanup.open()
        let outcome = try await supervisor.wait(for: handle)
        XCTAssertEqual(outcome, .completed)
        XCTAssertEqual(supervisor.state, .idle)
    }

    @MainActor
    func testOldRunIDCannotApplyQueuedUpdateToNewRun() async throws {
        let supervisor = RunSupervisor()
        let firstRelease = AsyncGate()
        var updates: [String] = []

        let first = try supervisor.start(operation: { _ in
            await firstRelease.wait()
        })
        XCTAssertTrue(supervisor.performIfRunning(first.id) { updates.append("first") })
        firstRelease.open()
        _ = try await supervisor.wait(for: first)

        let secondRelease = AsyncGate()
        let second = try supervisor.start(operation: { _ in
            await secondRelease.wait()
        })
        XCTAssertFalse(supervisor.performIfRunning(first.id) { updates.append("stale") })
        XCTAssertTrue(supervisor.performIfRunning(second.id) { updates.append("second") })
        XCTAssertEqual(updates, ["first", "second"])

        secondRelease.open()
        _ = try await supervisor.wait(for: second)
    }

    @MainActor
    func testSelfWaitFailsInsteadOfDeadlocking() async throws {
        let supervisor = RunSupervisor()
        let errors = ErrorRecorder()

        let handle = try supervisor.start(operation: { _ in
            do {
                _ = try await supervisor.waitForCurrentRun()
            } catch {
                errors.lifecycleError = error as? RunSupervisor.LifecycleError
            }
        })

        let outcome = try await supervisor.wait(for: handle)
        XCTAssertEqual(outcome, .completed)
        XCTAssertEqual(errors.lifecycleError, .selfWait)
    }

    @MainActor
    func testShutdownIsIrreversibleAndCallsCancellationHookOnce() async throws {
        let supervisor = RunSupervisor()
        let started = AsyncGate()
        let release = AsyncGate()
        let cancellationCount = CounterBox()

        _ = try supervisor.start(
            operation: { _ in
                started.open()
                await release.wait()
            },
            onCancel: { _ in
                cancellationCount.value += 1
                release.open()
            }
        )
        await started.wait()

        try await supervisor.shutdown()
        XCTAssertEqual(cancellationCount.value, 1)
        XCTAssertEqual(supervisor.state, .shutDown)
        XCTAssertFalse(supervisor.hasActiveRun)

        try await supervisor.shutdown()
        XCTAssertEqual(cancellationCount.value, 1)
        XCTAssertThrowsError(try supervisor.start(operation: { _ in })) {
            XCTAssertEqual($0 as? RunSupervisor.StartError, .shutDown)
        }
    }
}
