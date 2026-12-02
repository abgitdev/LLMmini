import Foundation

/// Owns exactly one runtime Task and does not free the slot until cleanup has joined.
///
/// Operation and cleanup must be bounded and cooperative: the supervisor never
/// drops a handle on timeout, because that would leave a real zombie.
@MainActor
final class RunSupervisor {
    struct RunID: Hashable, Sendable {
        fileprivate let rawValue: UUID

        fileprivate init(rawValue: UUID = UUID()) {
            self.rawValue = rawValue
        }

#if DEBUG
        static func _forTesting() -> RunID { RunID() }
#endif

        var uuid: UUID { rawValue }
    }

    struct RunHandle: Sendable {
        let id: RunID
        fileprivate let task: Task<Outcome, Never>
    }

    enum State: Equatable, Sendable {
        case idle
        case running(RunID)
        case cancelling(RunID)
        case finishing(RunID)
        case shuttingDown(RunID?)
        case shutDown
    }

    enum StartError: Error, Equatable, Sendable {
        case alreadyRunning
        case transitionInProgress
        case shutDown
    }

    enum LifecycleError: Error, Equatable, Sendable {
        case selfWait
    }

    enum Outcome: Equatable, Sendable {
        case completed
        case cancelled
        case failed(String)
    }

    typealias Operation = @MainActor @Sendable (RunID) async throws -> Void
    typealias Cleanup = @MainActor @Sendable (RunID, Outcome) async -> Void
    typealias Cancellation = @MainActor @Sendable (RunID) -> Void
    typealias Completion = @MainActor @Sendable (RunID, Outcome) -> Void
    private(set) var admissionRevision: UInt64 = 0

    @TaskLocal private static var executingRunID: RunID?

    private struct ActiveRun {
        let handle: RunHandle
        let onCancel: Cancellation
        var didSignalCancellation: Bool
        var additionalCleanupTasks: [Task<Bool, Never>] = []
    }

    private(set) var state: State = .idle
    private var activeRun: ActiveRun?
    private var transitionInProgress = false
    private var shutdownRequested = false
#if DEBUG
    var cleanupBatchStartedForTesting: (@MainActor @Sendable () -> Void)?
#endif

    var currentRunID: RunID? { activeRun?.handle.id }
    var hasActiveRun: Bool { activeRun != nil }

    /// Stop may arrive again during cancellation or even after ordinary cleanup
    /// returns. Own each worker until the synchronous completion boundary so a
    /// durable task cannot resume while an older Stop still targets its ID.
    /// These tasks must finish independently of this run's completion/wait.
    @discardableResult
    func retainCleanupTask(_ task: Task<Bool, Never>, for id: RunID) -> Bool {
        guard activeRun?.handle.id == id else { return false }
        activeRun?.additionalCleanupTasks.append(task)
        return true
    }

    @discardableResult
    func start(
        beforeStart: () throws -> Void = {},
        operation: @escaping Operation,
        runsOperationWhenInitiallyCancelled: Bool = false,
        cleanup: @escaping Cleanup = { _, _ in },
        onCancel: @escaping Cancellation = { _ in },
        onCompletion: @escaping Completion = { _, _ in }
    ) throws -> RunHandle {
        guard !shutdownRequested else { throw StartError.shutDown }
        guard !transitionInProgress else { throw StartError.transitionInProgress }
        guard activeRun == nil else { throw StartError.alreadyRunning }
        transitionInProgress = true
        defer { transitionInProgress = false }
        // Admission remains synchronous on the owner actor. A refused slot
        // never commits input, and a failed durable admission creates no Task.
        try beforeStart()
        return startUnchecked(
            operation: operation,
            runsOperationWhenInitiallyCancelled:
                runsOperationWhenInitiallyCancelled,
            cleanup: cleanup,
            onCancel: onCancel,
            onCompletion: onCompletion
        )
    }

    /// Atomically drains the previous run and registers the new one before releasing the transition latch.
    func replace(
        operation: @escaping Operation,
        cleanup: @escaping Cleanup = { _, _ in },
        onCancel: @escaping Cancellation = { _ in },
        onCompletion: @escaping Completion = { _, _ in }
    ) async throws -> RunHandle {
        try Task.checkCancellation()
        guard !shutdownRequested else { throw StartError.shutDown }
        guard !transitionInProgress else { throw StartError.transitionInProgress }

        transitionInProgress = true
        defer { transitionInProgress = false }
        _ = try await cancelActiveAndWait()
        try Task.checkCancellation()
        guard !shutdownRequested else { throw StartError.shutDown }

        let handle = startUnchecked(
            operation: operation,
            runsOperationWhenInitiallyCancelled: false,
            cleanup: cleanup,
            onCancel: onCancel,
            onCompletion: onCompletion
        )
        if Task.isCancelled {
            _ = requestCancellation(for: handle.id)
        }
        return handle
    }

    @discardableResult
    func requestCancellation() -> Bool {
        guard let id = currentRunID else { return false }
        return requestCancellation(for: id)
    }

    @discardableResult
    func requestCancellation(for id: RunID) -> Bool {
        guard let run = activeRun,
              run.handle.id == id,
              case .running(let runningID) = state,
              runningID == id
        else { return false }

        signalCancellation(for: run, state: .cancelling(id))
        return true
    }

    /// Holds the transition latch until the lifecycle action has fully finished.
    @discardableResult
    func cancelAndWait(
        then action: @MainActor () async throws -> Void = {}
    ) async throws -> Outcome? {
        guard !shutdownRequested else { throw StartError.shutDown }
        guard !transitionInProgress else { throw StartError.transitionInProgress }

        transitionInProgress = true
        defer { transitionInProgress = false }
        let outcome = try await cancelActiveAndWait()
        guard !shutdownRequested else { throw StartError.shutDown }
        try await action()
        return outcome
    }

    func wait(for handle: RunHandle) async throws -> Outcome {
        try ensureNotWaitingOnSelf(handle.id)
        return await handle.task.value
    }

    func waitForCurrentRun() async throws -> Outcome? {
        guard let handle = activeRun?.handle else { return nil }
        return try await wait(for: handle)
    }

    /// Fence for delayed UI and tool events of an old run.
    @discardableResult
    func performIfRunning(_ id: RunID, _ update: () -> Void) -> Bool {
        guard !shutdownRequested,
              activeRun?.handle.id == id,
              case .running(let runningID) = state,
              runningID == id
        else { return false }
        update()
        return true
    }

    func shutdown() async throws {
        if let id = currentRunID {
            try ensureNotWaitingOnSelf(id)
        }
        if shutdownRequested {
            if let task = activeRun?.handle.task { _ = await task.value }
            state = .shutDown
            return
        }

        shutdownRequested = true
        guard let run = activeRun else {
            state = .shutDown
            return
        }

        let previousState = state
        switch previousState {
        case .running(_), .cancelling(_):
            signalCancellation(for: run, state: .shuttingDown(run.handle.id))
        case .finishing(_):
            state = .shuttingDown(run.handle.id)
        case .idle, .shuttingDown(_), .shutDown:
            break
        }
        _ = await run.handle.task.value
        state = .shutDown
    }

    private func startUnchecked(
        operation: @escaping Operation,
        runsOperationWhenInitiallyCancelled: Bool,
        cleanup: @escaping Cleanup,
        onCancel: @escaping Cancellation,
        onCompletion: @escaping Completion
    ) -> RunHandle {
        precondition(activeRun == nil)
        admissionRevision &+= 1

        let id = RunID()
        TerminalBackgroundProcesses.shared.beginRun(id.uuid)
        let task = Task { @MainActor in
            await Self.$executingRunID.withValue(id) {
                await self.execute(
                    id: id,
                    operation: operation,
                    runsOperationWhenInitiallyCancelled:
                        runsOperationWhenInitiallyCancelled,
                    cleanup: cleanup,
                    onCompletion: onCompletion
                )
            }
        }
        let handle = RunHandle(id: id, task: task)
        activeRun = ActiveRun(
            handle: handle,
            onCancel: onCancel,
            didSignalCancellation: false
        )
        state = .running(id)
        return handle
    }

    private func execute(
        id: RunID,
        operation: @escaping Operation,
        runsOperationWhenInitiallyCancelled: Bool,
        cleanup: @escaping Cleanup,
        onCompletion: @escaping Completion
    ) async -> Outcome {
        let outcome: Outcome
        do {
            if !runsOperationWhenInitiallyCancelled {
                try Task.checkCancellation()
            }
            try await operation(id)
            outcome = Task.isCancelled ? .cancelled : .completed
        } catch {
            outcome = (Task.isCancelled || error is CancellationError)
                ? .cancelled
                : .failed(error.localizedDescription)
        }

        markFinishing(id)
        // A new owned Task does not inherit the cancellation flag but does inherit the RunID TaskLocal.
        let cleanupTask = Task { @MainActor in
            await cleanup(id, outcome)
        }
        await cleanupTask.value
        if outcome != .completed {
            _ = await TerminalBackgroundProcesses.shared.sweepWhenIdleAndWait(excludingRunID: id.uuid)
        }
        // Registrations can arrive on MainActor while a batch is awaited.
        // No suspension is allowed between the last empty check and complete.
        while activeRun?.handle.id == id,
              let tasks = activeRun?.additionalCleanupTasks, !tasks.isEmpty {
            activeRun?.additionalCleanupTasks.removeAll()
#if DEBUG
            cleanupBatchStartedForTesting?()
#endif
            for task in tasks { _ = await task.value }
        }
        TerminalBackgroundProcesses.shared.endRun(id.uuid)
        // Confined commands cannot leave a job behind, so nothing of this run
        // still uses its scratch folder.
        TerminalScratch.shared.endRun(id.uuid)
        complete(id, outcome: outcome, onCompletion: onCompletion)
        return outcome
    }

    private func cancelActiveAndWait() async throws -> Outcome? {
        guard let run = activeRun else { return nil }
        try ensureNotWaitingOnSelf(run.handle.id)
        if case .running(let runningID) = state, runningID == run.handle.id {
            signalCancellation(for: run, state: .cancelling(run.handle.id))
        }
        return await run.handle.task.value
    }

    private func signalCancellation(for snapshot: ActiveRun, state newState: State) {
        guard var current = activeRun, current.handle.id == snapshot.handle.id else { return }
        let shouldCallHook = !current.didSignalCancellation
        current.didSignalCancellation = true
        activeRun = current
        state = newState
        current.handle.task.cancel()
        if shouldCallHook {
            current.onCancel(current.handle.id)
        }
    }

    private func ensureNotWaitingOnSelf(_ id: RunID) throws {
        guard Self.executingRunID != id else { throw LifecycleError.selfWait }
    }

    private func markFinishing(_ id: RunID) {
        guard activeRun?.handle.id == id else { return }
        if case .running(let runningID) = state, runningID == id {
            state = .finishing(id)
        }
    }

    private func complete(
        _ id: RunID,
        outcome: Outcome,
        onCompletion: Completion
    ) {
        guard activeRun?.handle.id == id else { return }
        onCompletion(id, outcome)
        activeRun = nil
        state = shutdownRequested ? .shuttingDown(nil) : .idle
    }
}
