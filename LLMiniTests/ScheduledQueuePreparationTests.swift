import Foundation
import os
import SwiftData
import XCTest
@testable import LLMini

@MainActor
final class ScheduledQueuePreparationTests: XCTestCase {
    @MainActor private final class ReviewGate {
        let entered = XCTestExpectation(description: "Memory review entered")
        let cancelled = XCTestExpectation(description: "Memory review cancellation requested")
        private var continuation: CheckedContinuation<Void, Never>?
        func wait() async {
            let cancelled = cancelled
            await withTaskCancellationHandler {
                await withCheckedContinuation {
                    continuation = $0
                    entered.fulfill()
                }
            } onCancel: { cancelled.fulfill() }
        }
        func release() { continuation?.resume(); continuation = nil }
    }
    private final class Gate: @unchecked Sendable {
        enum Failure: Error { case expected, unexpectedQuery }
        let entered = XCTestExpectation(description: "Queue signing entered")
        private let semaphore = DispatchSemaphore(value: 0)
        private let lock = NSLock()
        private var counts = (entries: 0, exits: 0, main: 0, timeouts: 0)
        let fails: Bool
        init(fails: Bool = false) { self.fails = fails }
        var snapshot: (entries: Int, exits: Int, main: Int, timeouts: Int) { lock.withLock { counts } }
        func release() { semaphore.signal() }
        func query(_ identity: ScheduledAppCodeIdentity) throws {
            try block()
        }
        func block() throws {
            lock.withLock { counts.entries += 1; if Thread.isMainThread { counts.main += 1 } }
            entered.fulfill()
            defer { lock.withLock { counts.exits += 1 } }
            // Broken synchronous implementations still terminate and retain red
            // evidence; a passing test always releases and joins explicitly.
            if semaphore.wait(timeout: .now() + 5) == .timedOut { lock.withLock { counts.timeouts += 1 } }
            if fails { throw Failure.expected }
        }
    }
    @MainActor private final class Permissions: ComputerPermissionProviding {
        var ready = true
        func currentState() -> ComputerPermissionState { .init(screenCapture: ready, accessibility: ready) }
        func requestScreenCapture() -> Bool { ready }
        func requestAccessibility() -> Bool { ready }
    }
    @MainActor private final class Harness {
        let f: ScheduledTaskFixture
        let controller: ChatController
        let runtime: RuntimeCoordinator
        let permissions = Permissions()
        let task: ScheduledTask
        let run: ScheduledTaskRun
        let turn: QueuedTurn
        let model: DiscoveredModel
        let gates: [Gate]
        var routeRevision: UInt64 = 1
        var selectedModel: DiscoveredModel?
        let routeID = UUID()
        var callerCurrent = true
        var operations: [Task<Bool, Never>] = []
        var joins: [Task<Void, Never>] = []
        var joinReturned = false
        var closed = false

        init(gates: [Gate], projectFolderAccess: ProjectProtectedFolderAccess? = nil) throws {
            self.gates = gates
            let f = try ScheduledTaskFixture(); self.f = f
            let model = f.syntheticModel(named: "Queue preparation")
            self.model = model
            selectedModel = model
            let engine = LLMEngine()
            engine._installLoadedMetadataForTesting(model, tokensPerSecond: 1, simulatesLoadedContainer: true)
            engine._installMLXFullHistoryTestingRuntime { _, _, _ in AsyncThrowingStream { $0.finish() } }
            let app = ComputerAppChoice(bundleIdentifier: "fixture.queue.preparation", applicationName: "Queue fixture")
            let apps = ComputerAppCoordinator(permissions: permissions, appCatalog: { [app] })
            runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor(), computerApps: apps)
            let index = OSAllocatedUnfairLock(initialState: 0)
            let controls = f.controls
            controller = ChatController(persistence: f.store.persistence, projectFolderAccess: projectFolderAccess,
                scheduledAdmissionClock: { controls.now }, scheduledQueueIdentityQuery: { identity in
                let i = index.withLock { index in let i = index; index += 1; return i }
                guard gates.indices.contains(i) else { throw Gate.Failure.unexpectedQuery }
                try gates[i].query(identity)
            })
            task = ScheduledTask(title: "Queue fixture", instructions: "Inspect the allowed app", firstRunAt: f.at(13,17,0),
                recurrence: .once, destination: .thisChat, origin: .user, requiresComputer: true,
                requiredComputerBundleIdentifier: app.bundleIdentifier, mode: .computer)
            turn = QueuedTurn(prompt: "Inspect tomorrow in the allowed app", scheduledFor: f.at(13,17,0), thread: f.thread)
            run = ScheduledTaskRun(scheduledFor: f.at(13,17,0), status: .queued, targetThreadID: f.thread.id, queuedTurnID: turn.id)
            let identity = ScheduledAppCodeIdentity(applicationPath: f.directory.appendingPathComponent("Queue.app").path,
                bundleIdentifier: app.bundleIdentifier, signingIdentifier: app.bundleIdentifier,
                teamIdentifier: "FIXTURE", codeHash: Data([7, 4]))
            let grant = ScheduledComputerGrant(selection: .init(app: app, identity: identity, observationMode: .accessibleText),
                taskID: task.id, ownerChatID: f.thread.id)
            let session = try f.store.persistence.session(for: f.thread.modelContext, operation: "seed queued preparation")
            try session.insert(task); try session.insert(turn); try session.insert(run)
            try session.mutate([task, run, f.thread]) {
                task.thread = f.thread; task.computerGrantData = try JSONEncoder().encode(grant); task.state = .finished
                run.task = task; run.modeStorage = "computer"; run.requiresComputer = true
                run.computerGrantRevision = grant.revision; run.requiredComputerBundleIdentifier = app.bundleIdentifier
                f.thread.agentMode = false; f.thread.projectContextEnabled = false
            }
            try session.save(operation: "seed queued preparation")
            controller.modelRouting = .init(authorize: { _, _, _, _, _ in true }, prepareResume: { _, _, _ in true },
                queueChoice: { _ in nil }, routeStamp: { [weak self] thread in
                    guard let self else { throw ChatModelRoutingError.staleRoute }
                    return .init(chat: thread.runtimeDescriptor.identity, laneID: self.routeID,
                        choiceRevision: nil, modelIdentifier: self.model.id, libraryRevision: self.routeRevision)
                }, selectedModel: { [weak self] _ in self?.selectedModel })
        }
        func start() -> Task<Bool, Never> {
            let operation = Task { @MainActor in
                await controller.processNextQueuedTurnWithProjectAccess(in: f.thread, runtime: runtime,
                    now: f.at(14,0,1), expectedTurnID: turn.id, isCurrent: { self.callerCurrent })
            }
            operations.append(operation); return operation
        }
        func save(_ change: () throws -> Void) throws { try change(); try f.store.saveLocalChanges() }
        func close() async throws {
            guard !closed else { return }
            for gate in gates { gate.release() }
            for operation in operations { operation.cancel() }
            for operation in operations { _ = await operation.value }
            for join in joins { await join.value }
            await controller.stopAndWait(using: runtime)
            await runtime.computerApps.shutdown(); await runtime.engine.unload()
            try f.store.shutdown(); closed = true
        }
    }
    private func harness(_ gates: [Gate], projectFolderAccess: ProjectProtectedFolderAccess? = nil) throws -> Harness {
        let h = try Harness(gates: gates, projectFolderAccess: projectFolderAccess)
        addTeardownBlock { @MainActor in try await h.close() }
        return h
    }
    private func joined(_ gate: Gate, file: StaticString = #filePath, line: UInt = #line) {
        let s = gate.snapshot
        XCTAssertEqual(s.entries, 1, file: file, line: line); XCTAssertEqual(s.exits, 1, file: file, line: line)
        XCTAssertEqual(s.main, 0, "No expensive query on MainActor", file: file, line: line)
        XCTAssertEqual(s.timeouts, 0, "Explicit release and join required", file: file, line: line)
    }
    private func unclaimed(_ h: Harness, file: StaticString = #filePath, line: UInt = #line) throws {
        XCTAssertNil(h.turn.admittedRunID, file: file, line: line)
        XCTAssertNil(h.run.executionDate, file: file, line: line)
        XCTAssertTrue(h.f.thread.messages.isEmpty, file: file, line: line)
        XCTAssertEqual(h.runtime.engine._generationStreamStartCountForTesting, 0, file: file, line: line)
        let rows = try h.f.saved { context in
            (try context.fetch(FetchDescriptor<QueuedTurn>()).map(\.admittedRunID),
             try context.fetch(FetchDescriptor<ScheduledTaskRun>()).map(\.executionDate))
        }
        XCTAssertTrue(rows.0.allSatisfy { $0 == nil }, file: file, line: line)
        XCTAssertTrue(rows.1.allSatisfy { $0 == nil }, file: file, line: line)
    }
    private func stale(fails: Bool = false, file: StaticString = #filePath, line: UInt = #line,
                       _ change: (Harness) throws -> Void) async throws {
        let gate = Gate(fails: fails), h = try harness([gate]), operation = h.start()
        await fulfillment(of: [gate.entered], timeout: 3)
        XCTAssertEqual(h.controller.pendingScheduledQueuePreparations, 1, file: file, line: line)
        h.controller.agentPersistenceWarning = "newer request warning"
        try change(h); gate.release()
        let started = await operation.value
        XCTAssertFalse(started, file: file, line: line); joined(gate, file: file, line: line)
        XCTAssertEqual(h.controller.agentPersistenceWarning, "newer request warning", file: file, line: line)
        XCTAssertEqual(h.controller.pendingScheduledQueuePreparations, 0, file: file, line: line)
        try unclaimed(h, file: file, line: line)
    }

    func testBlockedSuccessKeepsMainActorResponsiveAndClaimsOnlyAfterRelease() async throws {
        let gate = Gate(), h = try harness([gate]), operation = h.start()
        await fulfillment(of: [gate.entered], timeout: 3)
        try unclaimed(h)
        XCTAssertEqual(gate.snapshot.main, 0); XCTAssertEqual(gate.snapshot.timeouts, 0)
        gate.release(); let started = await operation.value
        XCTAssertTrue(started); joined(gate)
        XCTAssertNotNil(h.turn.admittedRunID); XCTAssertNotNil(h.run.executionDate)
        let saved = try h.f.saved { context in
            (try XCTUnwrap(context.fetch(FetchDescriptor<QueuedTurn>()).first).admittedRunID,
             try XCTUnwrap(context.fetch(FetchDescriptor<AgentRunRecord>()).first).scheduledOccurrenceIDStorage)
        }
        XCTAssertEqual(saved.0, h.turn.admittedRunID); XCTAssertEqual(saved.1, h.run.id)
    }
    func testBlockedErrorKeepsMainActorResponsiveAndDoesNotClaim() async throws {
        let gate = Gate(fails: true), h = try harness([gate]), operation = h.start()
        await fulfillment(of: [gate.entered], timeout: 3)
        try unclaimed(h); XCTAssertEqual(gate.snapshot.timeouts, 0)
        gate.release(); let started = await operation.value
        XCTAssertFalse(started); joined(gate); try unclaimed(h)
        XCTAssertNotNil(h.controller.agentPersistenceWarning)
    }
    func testCancelledQueryRemainsOwnedUntilExplicitRelease() async throws {
        let gate = Gate(), h = try harness([gate]), operation = h.start()
        await fulfillment(of: [gate.entered], timeout: 3)
        operation.cancel()
        h.joins.append(Task { @MainActor in await h.controller.waitForResumePreparation(); h.joinReturned = true })
        await Task.yield(); XCTAssertFalse(h.joinReturned)
        XCTAssertEqual(h.controller.pendingScheduledQueuePreparations, 1)
        gate.release(); let started = await operation.value; await h.joins[0].value
        XCTAssertFalse(started); XCTAssertTrue(h.joinReturned); joined(gate); try unclaimed(h)
    }
    func testStopBeforeAnyRunHandleRevokesAndJoinsQuery() async throws {
        let gate = Gate(), h = try harness([gate]), operation = h.start()
        await fulfillment(of: [gate.entered], timeout: 3)
        XCTAssertNil(h.controller.activeHandle); XCTAssertTrue(h.controller.stop(using: h.runtime))
        h.joins.append(Task { @MainActor in await h.controller.stopAndWait(using: h.runtime); h.joinReturned = true })
        await Task.yield(); XCTAssertFalse(h.joinReturned)
        gate.release(); let started = await operation.value; await h.joins[0].value
        XCTAssertFalse(started); joined(gate); try unclaimed(h)
    }
    func testSuspensionJoinDoesNotReturnWhileSigningIsBlocked() async throws {
        let gate = Gate(), h = try harness([gate]), operation = h.start()
        await fulfillment(of: [gate.entered], timeout: 3)
        h.controller.suspendAdmission()
        h.joins.append(Task { @MainActor in await h.controller.waitForResumePreparation(); h.joinReturned = true })
        await Task.yield(); XCTAssertFalse(h.joinReturned)
        gate.release(); let started = await operation.value; await h.joins[0].value
        h.controller.resumeAdmission()
        XCTAssertFalse(started); joined(gate); try unclaimed(h)
    }
    private func memoryReviewDrain(stopping: Bool) async throws {
        let gate = Gate(), review = ReviewGate(), h = try harness([gate])
        // If admission wrongly enters signing, release it immediately so the
        // negative control proves a claim rather than relying on a timeout.
        gate.release()
        h.controller.agentMemoryReviewTask = Task { @MainActor in await review.wait() }
        await fulfillment(of: [review.entered], timeout: 3)
        defer { review.release() }
        h.joins.append(Task { @MainActor in
            if stopping { await h.controller.stopAndWait(using: h.runtime) }
            else { await h.controller.waitForResumePreparation() }
            h.joinReturned = true
        })
        await fulfillment(of: [review.cancelled], timeout: 3)
        XCTAssertNil(h.controller.agentMemoryReviewTask)
        XCTAssertFalse(h.joinReturned)
        let started = await h.start().value
        XCTAssertFalse(started)
        XCTAssertEqual(gate.snapshot.entries, 0, "The drain closes admission before awaiting memory review")
        XCTAssertEqual(gate.snapshot.timeouts, 0)
        try unclaimed(h)
        review.release()
        await h.joins[0].value
        XCTAssertTrue(h.joinReturned)
        XCTAssertEqual(h.controller.scheduledQueueDrainCount, 0)
    }
    func testStopBlocksQueueAdmissionWhileJoiningMemoryReview() async throws {
        try await memoryReviewDrain(stopping: true)
    }
    func testPreparationJoinBlocksQueueAdmissionWhileJoiningMemoryReview() async throws {
        try await memoryReviewDrain(stopping: false)
    }
    func testPreparationJoinRevokesExistingSigningBeforeWaitingForMemoryReview() async throws {
        let gate = Gate(), review = ReviewGate(), h = try harness([gate])
        let pending = h.start()
        await fulfillment(of: [gate.entered], timeout: 3)
        h.controller.agentMemoryReviewTask = Task { @MainActor in await review.wait() }
        await fulfillment(of: [review.entered], timeout: 3)
        defer { review.release() }
        h.joins.append(Task { @MainActor in
            await h.controller.waitForResumePreparation()
            h.joinReturned = true
        })
        await fulfillment(of: [review.cancelled], timeout: 3)
        XCTAssertFalse(h.joinReturned)
        gate.release()
        let started = await pending.value
        XCTAssertFalse(started)
        joined(gate); try unclaimed(h)
        XCTAssertFalse(h.joinReturned, "Signing has joined but the memory review is still blocked")
        review.release(); await h.joins[0].value
        XCTAssertTrue(h.joinReturned)
        XCTAssertEqual(h.controller.pendingScheduledQueuePreparations, 0)
    }
    func testStopJoinsCancelledQueueFolderWorkerAfterCallerReturns() async throws {
        let signing = Gate(), folder = Gate()
        let access = ProjectProtectedFolderAccess(probe: { _ in }, projectProbe: { _ in try folder.block() },
            volumeInfo: { _ in nil })
        let h = try harness([signing], projectFolderAccess: access)
        defer { folder.release() }
        try h.save {
            h.run.modeStorage = "agent"; h.run.requiresComputer = false
            h.f.thread.agentMode = true; h.f.thread.projectPath = h.f.directory.path
        }
        let pending = h.start()
        await fulfillment(of: [folder.entered], timeout: 3)
        pending.cancel()
        let started = await pending.value
        XCTAssertFalse(started)
        XCTAssertEqual(h.controller.pendingScheduledQueuePreparations, 0)
        XCTAssertEqual(folder.snapshot.exits, 0)
        let stopEntered = expectation(description: "Stop entered")
        h.joins.append(Task { @MainActor in
            stopEntered.fulfill()
            await h.controller.stopAndWait(using: h.runtime)
            h.joinReturned = true
        })
        await fulfillment(of: [stopEntered], timeout: 3)
        try await Task.sleep(for: .milliseconds(100))
        XCTAssertFalse(h.joinReturned, "Stop must also join the folder worker after queue cancellation returns")
        folder.release()
        await h.joins[0].value
        // Independently join fixture cleanup even in a broken Stop control.
        await access.waitForRequests()
        XCTAssertTrue(h.joinReturned); joined(folder)
        XCTAssertEqual(signing.snapshot.entries, 0)
        try unclaimed(h)
    }
    func testActualUpdateLeaseRevokesAndJoinsBlockedQueueSigning() async throws {
        let gate = Gate(), h = try harness([gate]), pending = h.start()
        await fulfillment(of: [gate.entered], timeout: 3)
        let entered = expectation(description: "Update lease entered")
        var acquired = false
        h.joins.append(Task { @MainActor in
            entered.fulfill()
            do {
                let lease = try await AppUpdateWorkLease.acquire(lanes: [(h.controller, h.runtime)],
                    scheduler: nil, knowledge: nil, owners: nil)
                acquired = true
                lease.release()
            } catch { XCTFail("Update lease failed: \(error)") }
            h.joinReturned = true
        })
        await fulfillment(of: [entered], timeout: 3)
        XCTAssertTrue(h.controller.admissionSuspended)
        XCTAssertFalse(h.joinReturned)
        XCTAssertEqual(h.controller.pendingScheduledQueuePreparations, 1)
        gate.release()
        let started = await pending.value
        await h.joins[0].value
        XCTAssertFalse(started); XCTAssertTrue(acquired); XCTAssertTrue(h.joinReturned)
        XCTAssertFalse(h.controller.admissionSuspended)
        joined(gate); try unclaimed(h)
    }
    private func multiLaneUpdateLease(cancel: Bool) async throws {
        let firstGate = Gate(), secondGate = Gate(), occurrenceGate = Gate()
        let first = try harness([firstGate]), second = try harness([secondGate])
        let controls = first.f.controls
        controls.lane = .init(runtime: first.runtime, controller: first.controller)
        controls.model = first.model
        let scheduler = ScheduledTaskCoordinator(store: first.f.store, environment: .init(
            lane: { _ in controls.lane }, model: { _ in controls.model },
            validateComputerIdentity: { try occurrenceGate.query($0) }), calendar: first.f.calendar,
            defaults: MemoryOnlyTestDefaults(), managesPower: false, clock: { controls.now })
        let app = ComputerAppChoice(bundleIdentifier: "fixture.queue.preparation", applicationName: "Queue fixture")
        let occurrence = ScheduledTask(title: "Lease occurrence", instructions: "Inspect the allowed app",
            firstRunAt: first.f.at(13,17,0), recurrence: .once, destination: .thisChat, origin: .user,
            requiresComputer: true, requiredComputerBundleIdentifier: app.bundleIdentifier, mode: .computer)
        let identity = ScheduledAppCodeIdentity(applicationPath: first.f.directory.appendingPathComponent("Lease.app").path,
            bundleIdentifier: app.bundleIdentifier, signingIdentifier: app.bundleIdentifier,
            teamIdentifier: "FIXTURE", codeHash: Data([9, 4]))
        let grant = ScheduledComputerGrant(selection: .init(app: app, identity: identity, observationMode: .accessibleText),
            taskID: occurrence.id, ownerChatID: first.f.thread.id)
        let session = try first.f.store.persistence.session(for: first.f.thread.modelContext, operation: "seed lease occurrence")
        try session.insert(occurrence)
        try session.mutate([occurrence]) {
            occurrence.thread = first.f.thread; occurrence.computerGrantData = try JSONEncoder().encode(grant)
        }
        try session.save(operation: "seed lease occurrence")
        let firstPending = first.start(), secondPending = second.start()
        let occurrencePending = Task { @MainActor in
            do { try await scheduler.runNow(occurrence) }
            catch { XCTAssertTrue(error is CancellationError, "Unexpected occurrence error: \(error)") }
        }
        addTeardownBlock { @MainActor in
            occurrenceGate.release(); await occurrencePending.value
            scheduler.suspendAdmission(); await scheduler.waitForPreparation(); scheduler.resumeAdmission()
        }
        await fulfillment(of: [firstGate.entered, secondGate.entered, occurrenceGate.entered], timeout: 3)
        let leaseEntered = expectation(description: "Actual multiple-lane update lease entered")
        var acquired = false, returned = false
        var lease: AppUpdateWorkLease?
        let update = Task { @MainActor in
            leaseEntered.fulfill()
            do {
                lease = try await AppUpdateWorkLease.acquire(lanes: [(first.controller, first.runtime), (second.controller, second.runtime)],
                    scheduler: scheduler, knowledge: nil, owners: nil)
                acquired = true
            } catch {
                if cancel { XCTAssertTrue(error is CancellationError, "Unexpected cancellation result: \(error)") }
                else { XCTFail("Lease failed: \(error)") }
            }
            returned = true
        }
        await fulfillment(of: [leaseEntered], timeout: 3)
        if cancel { update.cancel() }
        XCTAssertTrue(first.controller.admissionSuspended); XCTAssertTrue(second.controller.admissionSuspended)
        XCTAssertTrue(first.runtime.updateAdmissionSuspended); XCTAssertTrue(second.runtime.updateAdmissionSuspended)
        XCTAssertFalse(returned)
        firstGate.release(); let firstStarted = await firstPending.value
        XCTAssertFalse(firstStarted); joined(firstGate); try unclaimed(first)
        XCTAssertEqual(first.controller.pendingScheduledQueuePreparations, 0)
        XCTAssertEqual(second.controller.pendingScheduledQueuePreparations, 1)
        XCTAssertEqual(secondGate.snapshot.exits, 0); XCTAssertEqual(occurrenceGate.snapshot.exits, 0)
        XCTAssertFalse(returned, "One joined lane cannot finish a lease that owns other lanes and scheduler work")
        XCTAssertTrue(first.controller.admissionSuspended); XCTAssertTrue(second.controller.admissionSuspended)
        secondGate.release(); let secondStarted = await secondPending.value
        XCTAssertFalse(secondStarted); joined(secondGate); try unclaimed(second)
        XCTAssertEqual(second.controller.pendingScheduledQueuePreparations, 0)
        XCTAssertFalse(returned, "The scheduler's independently entered worker still belongs to this lease")
        XCTAssertTrue(first.runtime.updateAdmissionSuspended); XCTAssertTrue(second.runtime.updateAdmissionSuspended)
        occurrenceGate.release(); await occurrencePending.value; await update.value
        joined(occurrenceGate)
        XCTAssertEqual(acquired, !cancel); XCTAssertTrue(returned)
        XCTAssertTrue(occurrence.runs.isEmpty, "Suspension must revoke scheduler publication before awaiting lanes")
        if let lease {
            XCTAssertTrue(first.controller.admissionSuspended); XCTAssertTrue(second.controller.admissionSuspended)
            let nested = AppUpdateWorkLease.blockAdmission(lanes: [(first.controller, first.runtime), (second.controller, second.runtime)],
                scheduler: scheduler, knowledge: nil)
            lease.release(); lease.release()
            XCTAssertTrue(first.controller.admissionSuspended); XCTAssertTrue(second.controller.admissionSuspended)
            XCTAssertTrue(first.runtime.updateAdmissionSuspended); XCTAssertTrue(second.runtime.updateAdmissionSuspended)
            nested.release()
        }
        XCTAssertFalse(first.controller.admissionSuspended); XCTAssertFalse(second.controller.admissionSuspended)
        XCTAssertFalse(first.runtime.updateAdmissionSuspended); XCTAssertFalse(second.runtime.updateAdmissionSuspended)
        try unclaimed(first); try unclaimed(second)
        // A new occurrence with a revoked grant produces the normal saved skip,
        // proving scheduler admission was also balanced after release/failure.
        occurrence.computerGrantData = nil
        try await scheduler.runNow(occurrence)
        XCTAssertEqual(occurrence.runs.count, 1)
        XCTAssertEqual(occurrence.runs.first?.status, .skipped)
        XCTAssertTrue(occurrence.runs.first?.detail?.contains(ScheduledTaskError.computerAccessMissing.localizedDescription) == true)
        await scheduler.waitForPreparation()
    }
    func testActualUpdateLeaseJoinsTwoControllerLanesAndSchedulerBeforeRelease() async throws {
        try await multiLaneUpdateLease(cancel: false)
    }
    func testCancelledActualUpdateLeaseJoinsAllLanesAndSchedulerThenRestoresAdmission() async throws {
        try await multiLaneUpdateLease(cancel: true)
    }
    private func superseded(fails: Bool) async throws {
        let first = Gate(fails: fails), second = Gate(), h = try harness([first, second])
        let old = h.start(); await fulfillment(of: [first.entered], timeout: 3)
        let newer = h.start(); await fulfillment(of: [second.entered], timeout: 3)
        h.controller.agentPersistenceWarning = "new request"
        first.release(); let oldStarted = await old.value
        XCTAssertFalse(oldStarted); joined(first)
        XCTAssertEqual(h.controller.pendingScheduledQueuePreparations, 1)
        XCTAssertEqual(h.controller.agentPersistenceWarning, "new request")
        second.release(); let newStarted = await newer.value
        XCTAssertTrue(newStarted); joined(second)
        XCTAssertEqual(h.controller.pendingScheduledQueuePreparations, 0)
    }
    func testOldSuccessCannotClearOrClaimNewQueueAttempt() async throws { try await superseded(fails: false) }
    func testOldErrorCannotOverwriteOrClearNewQueueAttempt() async throws { try await superseded(fails: true) }
    func testSavedGrantRevocationRejectsBlockedSuccess() async throws { try await stale { h in try h.save { h.task.computerGrantData = nil } } }
    func testSavedGrantRevocationSuppressesBlockedError() async throws { try await stale(fails: true) { h in try h.save { h.task.computerGrantData = nil } } }
    func testOccurrenceRebindRejectsBlockedSuccess() async throws { try await stale { h in try h.save { h.run.queuedTurnID = UUID() } } }
    func testTaskOwnerRebindRejectsBlockedSuccess() async throws { try await stale { h in
        let other = try h.f.store.createThread(mode: .local); try h.save { h.task.thread = other }
    } }
    func testRawContractReplacementRejectsBlockedSuccess() async throws { try await stale { h in try h.save { h.run.reviewedTaskContractData = Data([1]) } } }
    func testRawAccessReplacementRejectsBlockedSuccess() async throws { try await stale { h in try h.save { h.run.accessConfigurationData = Data([1]) } } }
    func testPromptEditRejectsBlockedSuccess() async throws { try await stale { h in try h.save { h.turn.prompt += " replacement" } } }
    func testMediaEditRejectsBlockedSuccess() async throws { try await stale { h in try h.save { h.turn.imagePaths = ["replacement"] } } }
    func testOccurrenceStatusChangeRejectsBlockedSuccess() async throws { try await stale { h in try h.save { h.run.status = .cancelled } } }
    func testModelChoiceChangeRejectsBlockedSuccess() async throws { try await stale { h in try h.save { h.f.thread.modelChoiceData = Data([1]) } } }
    func testSettingsChangeRejectsBlockedSuccess() async throws { try await stale { h in try h.save { h.f.thread.temperature += 0.1 } } }
    func testRouteRevisionChangeRejectsBlockedSuccess() async throws { try await stale { $0.routeRevision += 1 } }
    func testRoutingOwnerReplacementRejectsBlockedSuccess() async throws { try await stale { h in h.controller.modelRouting = h.controller.modelRouting } }
    func testPermissionRevocationRejectsBlockedSuccess() async throws { try await stale { h in h.permissions.ready = false } }
    func testCallerInvalidationRejectsBlockedSuccess() async throws { try await stale { $0.callerCurrent = false } }
    func testSavedChatErasureRejectsBlockedSuccess() async throws { try await stale { h in _ = try h.f.store.delete([h.f.thread]) } }
    func testSavedChatErasureSuppressesBlockedError() async throws { try await stale(fails: true) { h in _ = try h.f.store.delete([h.f.thread]) } }
    func testSameIDTurnReplacementCannotBeClaimedByOldQuery() async throws { try await stale { h in
        let session = try h.f.store.persistence.session(for: h.turn.modelContext, operation: "replace queued turn")
        let replacement = QueuedTurn(prompt: h.turn.prompt, scheduledFor: h.turn.scheduledFor, thread: h.f.thread)
        replacement.id = h.turn.id
        try session.delete(h.turn); try session.insert(replacement); try session.save(operation: "replace queued turn")
    } }
    func testCompleteModelMetadataChangeWithSameIDRejectsBlockedSuccess() async throws { try await stale { h in
        let changed = DiscoveredModel(name: "changed metadata", inspection: .init(canonicalURL: h.model.sourceURL,
            format: h.model.packageFormat, architecture: "qwen3_5", kind: .llm,
            capabilities: .init(toolCalling: .declared), weightLayout: .single("model.safetensors"), sizeBytes: 2,
            incompatibilities: [], preOpensThinking: false, directEntryCount: 1, isModelPackage: true))
        XCTAssertEqual(changed.id, h.model.id); XCTAssertNotEqual(changed, h.model)
        h.runtime.engine._installLoadedMetadataForTesting(changed, tokensPerSecond: 1, simulatesLoadedContainer: true)
    } }
    func testDuplicateSavedChatIDRejectsBlockedSuccess() async throws { try await stale { h in
        let duplicate = try h.f.store.createThread(mode: .local)
        try h.save { duplicate.id = h.f.thread.id }
    } }
    func testSelectedModelMetadataChangeWithSameIDRejectsBlockedSuccess() async throws { try await stale { h in
        let changed = DiscoveredModel(name: "selected metadata changed", inspection: .init(canonicalURL: h.model.sourceURL,
            format: h.model.packageFormat, architecture: "qwen3_5", kind: .llm,
            capabilities: .init(toolCalling: .declared), weightLayout: .single("model.safetensors"), sizeBytes: 3,
            incompatibilities: [], preOpensThinking: false, directEntryCount: 1, isModelPackage: true))
        XCTAssertEqual(changed.id, h.model.id); XCTAssertNotEqual(changed, h.model)
        h.selectedModel = changed
        XCTAssertEqual(h.runtime.engine.loadedModel, h.model)
    } }
    func testClaimSaveRefusalRestoresClockAndFreshAttemptUsesCurrentClock() async throws {
        let first = Gate(), second = Gate(), h = try harness([first, second])
        let original = h.turn.prompt
        let old = h.start(); await fulfillment(of: [first.entered], timeout: 3)
        h.f.store.persistence.simulateSaveFailure(operation: "save chat turn")
        first.release(); let failedStart = await old.value
        XCTAssertFalse(failedStart); joined(first); try unclaimed(h)
        XCTAssertEqual(h.turn.prompt, original)
        h.f.controls.now = h.f.at(14, 0, 1)
        let retry = h.start(); await fulfillment(of: [second.entered], timeout: 3)
        second.release(); let started = await retry.value
        XCTAssertTrue(started); joined(second)
        XCTAssertEqual(h.run.executionDate, h.f.controls.now)
        XCTAssertEqual(h.turn.prompt.components(separatedBy: "Execution local date/time:").count - 1, 1)
    }
    func testMissingGrantRefusesBeforeEnteringSigningQuery() async throws {
        let gate = Gate(), h = try harness([gate])
        try h.save { h.task.computerGrantData = nil }; let started = await h.start().value
        XCTAssertFalse(started); XCTAssertEqual(gate.snapshot.entries, 0); try unclaimed(h)
        XCTAssertEqual(h.controller.agentPersistenceWarning, ScheduledTaskError.computerAccessMissing.localizedDescription)
    }
}
