import Foundation
import SwiftData
import XCTest
@testable import LLMini

/// The query owns only a value identity. Its bounded fallback lets a broken
/// synchronous route terminate, but every passing test releases it explicitly.
private final class ScheduledOccurrenceQueryGate: @unchecked Sendable {
    enum Failure: Error { case expected }
    struct Snapshot {
        var entered = 0
        var exited = 0
        var mainThreadEntries = 0
        var fallbackTimeouts = 0
        var identities: [ScheduledAppCodeIdentity] = []
    }

    let entered = XCTestExpectation(description: "Occurrence signing query entered")
    private let semaphore = DispatchSemaphore(value: 0)
    private let lock = NSLock()
    private var state = Snapshot()
    private let fails: Bool

    init(fails: Bool = false) { self.fails = fails }
    var snapshot: Snapshot { lock.withLock { state } }
    func release() { semaphore.signal() }

    func query(_ identity: ScheduledAppCodeIdentity) throws {
        lock.withLock {
            state.entered += 1
            state.identities.append(identity)
            if Thread.isMainThread { state.mainThreadEntries += 1 }
        }
        entered.fulfill()
        defer { lock.withLock { state.exited += 1 } }
        if semaphore.wait(timeout: .now() + 5) == .timedOut {
            lock.withLock { state.fallbackTimeouts += 1 }
        }
        if fails { throw Failure.expected }
    }
}

private final class ScheduledOccurrenceQuerySequence: @unchecked Sendable {
    enum Failure: Error { case unexpectedQuery }
    private let gates: [ScheduledOccurrenceQueryGate]
    private let lock = NSLock()
    private var index = 0

    init(_ gates: [ScheduledOccurrenceQueryGate]) { self.gates = gates }

    func query(_ identity: ScheduledAppCodeIdentity) throws {
        let selected = lock.withLock {
            let next = index
            index += 1
            return gates.indices.contains(next) ? gates[next] : nil
        }
        guard let selected else { throw Failure.unexpectedQuery }
        try selected.query(identity)
    }
}

@MainActor
final class ScheduledTaskOccurrencePreparationTests: XCTestCase {
    private final class Permissions: ComputerPermissionProviding {
        var ready = true
        func currentState() -> ComputerPermissionState { .init(screenCapture: ready, accessibility: ready) }
        func requestScreenCapture() -> Bool { ready }
        func requestAccessibility() -> Bool { ready }
    }

    private enum Intent { case due, runNow }

    /// Real saved SwiftData graph with a synthetic immutable signing identity.
    /// No app is launched, no model is loaded and no system permission is read.
    @MainActor private final class Harness {
        let fixture: ScheduledTaskFixture
        let permissions: Permissions
        let apps: ComputerAppCoordinator
        let identity: ScheduledAppCodeIdentity
        let app: ComputerAppChoice
        let task: ScheduledTask
        let gate: ScheduledOccurrenceQueryGate
        let gates: [ScheduledOccurrenceQueryGate]
        let coordinator: ScheduledTaskCoordinator
        let originalLane: ScheduledTaskCoordinator.Lane
        var extraLanes: [ScheduledTaskCoordinator.Lane] = []
        var operations: [Task<Result<Void, Error>, Never>] = []
        var completedOperations = 0
        var preparationWaitReturned = false
        let routing: Routing

        @MainActor final class Routing {
            enum Failure: Error { case unavailable }
            var revision: UInt64 = 1
            var fails = false
            let laneID = UUID()
        }

        init(gate: ScheduledOccurrenceQueryGate, nextGate: ScheduledOccurrenceQueryGate? = nil,
             recurrence: ScheduledTaskRecurrence = .daily,
             missedPolicy: ScheduledTaskMissedPolicy = .runWhenOpen) throws {
            let f = try ScheduledTaskFixture()
            fixture = f
            self.gate = gate
            let gates = [gate] + (nextGate.map { [$0] } ?? [])
            self.gates = gates
            let queries = ScheduledOccurrenceQuerySequence(gates)
            let permissions = Permissions()
            self.permissions = permissions
            let app = ComputerAppChoice(bundleIdentifier: "fixture.scheduled.occurrence", applicationName: "Synthetic Occurrence App")
            self.app = app
            identity = .init(applicationPath: f.directory.appendingPathComponent("SyntheticOccurrence.app").path,
                bundleIdentifier: app.bundleIdentifier, signingIdentifier: "fixture.scheduled.occurrence",
                teamIdentifier: "FIXTURE", codeHash: Data([3, 7, 11]))
            let apps = ComputerAppCoordinator(permissions: permissions, appCatalog: { [app] })
            self.apps = apps
            let engine = LLMEngine()
            originalLane = .init(runtime: RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor(), computerApps: apps),
                                 controller: ChatController(persistence: f.store.persistence))
            f.controls.lane = originalLane
            f.controls.model = f.syntheticModel(named: "Occurrence model")
            let routing = Routing()
            self.routing = routing
            let controls = f.controls
            coordinator = ScheduledTaskCoordinator(store: f.store, environment: .init(
                lane: { _ in controls.lane }, model: { _ in controls.model },
                modelForChoice: { choice in controls.availableModels.first { $0.id == choice.modelIdentifier && $0.isLoadable } },
                routeStamp: { thread in
                    if routing.fails { throw Routing.Failure.unavailable }
                    return .init(chat: thread.runtimeDescriptor.identity, laneID: routing.laneID,
                        choiceRevision: nil, modelIdentifier: controls.model?.id, libraryRevision: routing.revision)
                },
                validateComputerIdentity: { try queries.query($0) }),
                calendar: f.calendar, defaults: MemoryOnlyTestDefaults(), managesPower: false, clock: { controls.now })
            let task = ScheduledTask(title: "Prepared occurrence", instructions: "Inspect the explicitly allowed app",
                firstRunAt: f.at(13, 17, 0), recurrence: recurrence, destination: .thisChat, origin: .user,
                requiresComputer: true, requiredComputerBundleIdentifier: app.bundleIdentifier, mode: .computer,
                missedPolicy: missedPolicy, createdAt: controls.now)
            self.task = task
            // Insert the legacy saved task directly so the test isolates
            // occurrence preparation from the separate creation boundary.
            let session = try f.store.persistence.session(for: f.thread.modelContext, operation: "save occurrence fixture")
            try session.insert(task)
            let grant = ScheduledComputerGrant(selection: .init(app: app, identity: identity, observationMode: .accessibleText),
                taskID: task.id, ownerChatID: f.thread.id)
            try session.mutate([task, f.thread]) {
                task.thread = f.thread
                task.computerGrantData = try JSONEncoder().encode(grant)
            }
            try session.save(operation: "save occurrence fixture")
        }

        func start(_ intent: Intent = .due, now: Date? = nil) -> Task<Result<Void, Error>, Never> {
            let dueNow = now ?? fixture.at(13, 17, 0, 1)
            let operation = Task { @MainActor in
                defer { completedOperations += 1 }
                do {
                    switch intent {
                    case .due: await coordinator.materializeDueTasks(now: dueNow)
                    case .runNow: try await coordinator.runNow(task)
                    }
                    return Result<Void, Error>.success(())
                } catch { return .failure(error) }
            }
            operations.append(operation)
            return operation
        }

        func save(_ change: () throws -> Void) throws {
            try change()
            try fixture.store.saveLocalChanges()
        }

        func close() async throws {
            for gate in gates { gate.release() }
            for operation in operations { operation.cancel() }
            for operation in operations { _ = await operation.value }
            await coordinator.waitForPreparation()
            for lane in extraLanes + [originalLane] {
                await lane.controller.stopAndWait(using: lane.runtime)
                await lane.runtime.engine.unload()
            }
            await apps.shutdown()
            try fixture.store.shutdown()
        }
    }

    private func harness(fails: Bool = false, nextGate: ScheduledOccurrenceQueryGate? = nil,
                         recurrence: ScheduledTaskRecurrence = .daily,
                         missedPolicy: ScheduledTaskMissedPolicy = .runWhenOpen) throws -> Harness {
        let h = try Harness(gate: ScheduledOccurrenceQueryGate(fails: fails), nextGate: nextGate,
            recurrence: recurrence, missedPolicy: missedPolicy)
        addTeardownBlock { @MainActor in try await h.close() }
        return h
    }

    private func assertJoined(_ h: Harness, file: StaticString = #filePath, line: UInt = #line) {
        let state = h.gate.snapshot
        XCTAssertEqual(state.entered, 1, file: file, line: line)
        XCTAssertEqual(state.exited, 1, "Every occurrence query must be joined", file: file, line: line)
        XCTAssertEqual(state.mainThreadEntries, 0, file: file, line: line)
        XCTAssertEqual(state.fallbackTimeouts, 0, "The test must release its query explicitly", file: file, line: line)
        XCTAssertEqual(state.identities, [h.identity], "Only the frozen value identity enters the worker", file: file, line: line)
    }

    private func assertSucceeded(_ result: Result<Void, Error>, file: StaticString = #filePath, line: UInt = #line) {
        if case .failure(let error) = result { XCTFail("Unexpected occurrence failure: \(error)", file: file, line: line) }
    }

    private func assertCancelled(_ result: Result<Void, Error>, file: StaticString = #filePath, line: UInt = #line) {
        guard case .failure(let error) = result else { return XCTFail("Expected stale occurrence cancellation", file: file, line: line) }
        XCTAssertTrue(error is CancellationError, "Unexpected stale occurrence error: \(error)", file: file, line: line)
    }

    private func assertSavedRows(_ h: Harness, runs: Int, turns: Int,
                                 file: StaticString = #filePath, line: UInt = #line) throws {
        let counts = try h.fixture.saved { context in
            (try context.fetchCount(FetchDescriptor<ScheduledTaskRun>()), try context.fetchCount(FetchDescriptor<QueuedTurn>()))
        }
        XCTAssertEqual(counts.0, runs, "Saved occurrence count", file: file, line: line)
        XCTAssertEqual(counts.1, turns, "Saved queued request count", file: file, line: line)
    }

    private func assertStaleMutation(fails: Bool = false, file: StaticString = #filePath, line: UInt = #line,
                                     _ change: (Harness) throws -> Void) async throws {
        let h = try harness(fails: fails)
        let operation = h.start()
        await fulfillment(of: [h.gate.entered], timeout: 3)
        try change(h)
        let expectedNext = h.task.nextRunAt
        let expectedState = h.task.stateStorage
        h.gate.release()
        assertSucceeded(await operation.value, file: file, line: line)
        assertJoined(h, file: file, line: line)
        try assertSavedRows(h, runs: 0, turns: 0, file: file, line: line)
        let taskID = h.task.id
        let saved = try h.fixture.saved { context in
            let task = try XCTUnwrap(context.fetch(FetchDescriptor<ScheduledTask>()).first { $0.id == taskID })
            return (task.nextRunAt, task.stateStorage)
        }
        XCTAssertEqual(saved.0, expectedNext, "A stale result cannot advance the replacement schedule", file: file, line: line)
        XCTAssertEqual(saved.1, expectedState, file: file, line: line)
        XCTAssertNil(h.coordinator.lastError, file: file, line: line)
    }

    func testSuccessfulDueIdentityQueryAllowsMainActorHeartbeatAndQueuesExactOccurrence() async throws {
        let h = try harness(), due = h.task.nextRunAt
        let operation = h.start()
        await fulfillment(of: [h.gate.entered], timeout: 3)
        let heartbeat = expectation(description: "MainActor is responsive during occurrence signing")
        Task { @MainActor in heartbeat.fulfill() }
        await fulfillment(of: [heartbeat], timeout: 3)
        XCTAssertEqual(h.completedOperations, 0)
        try assertSavedRows(h, runs: 0, turns: 0)
        h.gate.release()
        assertSucceeded(await operation.value)
        assertJoined(h)
        let run = try XCTUnwrap(h.task.latestRun)
        XCTAssertEqual(run.status, .queued)
        XCTAssertEqual(run.scheduledFor, due)
        XCTAssertEqual(run.targetThreadID, h.fixture.thread.id)
        XCTAssertEqual(run.computerGrantRevision, try ScheduledComputerGrant.decode(h.task.computerGrantData)?.revision)
        XCTAssertEqual(h.coordinator.pendingTurn(for: run)?.id, run.queuedTurnID)
        XCTAssertEqual(h.task.nextRunAt, h.fixture.at(14, 17, 0))
        XCTAssertNil(h.apps.access(for: h.fixture.thread.runtimeDescriptor))
        try assertSavedRows(h, runs: 1, turns: 1)
    }

    func testFailedDueIdentityQueryAllowsHeartbeatAndRecordsOneSkippedOccurrence() async throws {
        let h = try harness(fails: true)
        let operation = h.start()
        await fulfillment(of: [h.gate.entered], timeout: 3)
        let heartbeat = expectation(description: "MainActor is responsive before a signing error")
        Task { @MainActor in heartbeat.fulfill() }
        await fulfillment(of: [heartbeat], timeout: 3)
        XCTAssertEqual(h.completedOperations, 0)
        h.gate.release()
        assertSucceeded(await operation.value)
        assertJoined(h)
        XCTAssertEqual(h.task.latestRun?.status, .skipped)
        XCTAssertEqual(h.task.latestRun?.detail, ScheduledOccurrenceQueryGate.Failure.expected.localizedDescription)
        XCTAssertEqual(h.task.nextRunAt, h.fixture.at(14, 17, 0))
        try assertSavedRows(h, runs: 1, turns: 0)
        await h.coordinator.materializeDueTasks(now: h.fixture.at(13, 17, 0, 2))
        try assertSavedRows(h, runs: 1, turns: 0)
    }

    func testRunNowIdentityPreparationPreservesRecurringNextDate() async throws {
        let h = try harness(), next = h.task.nextRunAt
        let operation = h.start(.runNow)
        await fulfillment(of: [h.gate.entered], timeout: 3)
        h.gate.release()
        assertSucceeded(await operation.value)
        assertJoined(h)
        XCTAssertEqual(h.task.latestRun?.status, .queued)
        XCTAssertEqual(h.task.latestRun?.scheduledFor, h.fixture.controls.now)
        XCTAssertEqual(h.task.nextRunAt, next)
        try assertSavedRows(h, runs: 1, turns: 1)
    }

    func testCancelledRunNowJoinsBlockedQueryWithoutPublishing() async throws {
        let h = try harness(), next = h.task.nextRunAt
        let operation = h.start(.runNow)
        await fulfillment(of: [h.gate.entered], timeout: 3)
        operation.cancel()
        let started = expectation(description: "Scheduler join starts after cancellation")
        let waiter = Task { @MainActor in
            started.fulfill()
            await h.coordinator.waitForPreparation()
            h.preparationWaitReturned = true
        }
        await fulfillment(of: [started], timeout: 3)
        XCTAssertFalse(h.preparationWaitReturned)
        XCTAssertEqual(h.gate.snapshot.exited, 0)
        XCTAssertEqual(h.completedOperations, 0)
        h.gate.release()
        assertCancelled(await operation.value)
        await waiter.value
        XCTAssertTrue(h.preparationWaitReturned)
        assertJoined(h)
        XCTAssertEqual(h.task.nextRunAt, next)
        try assertSavedRows(h, runs: 0, turns: 0)
    }

    func testSchedulerSuspensionRevokesAndJoinsBlockedDuePreparation() async throws {
        let h = try harness(), next = h.task.nextRunAt
        let operation = h.start()
        await fulfillment(of: [h.gate.entered], timeout: 3)
        h.coordinator.suspendAdmission()
        let started = expectation(description: "Suspended scheduler joins occurrence preparation")
        let waiter = Task { @MainActor in
            started.fulfill()
            await h.coordinator.waitForPreparation()
            h.preparationWaitReturned = true
        }
        await fulfillment(of: [started], timeout: 3)
        XCTAssertFalse(h.preparationWaitReturned)
        h.gate.release()
        assertSucceeded(await operation.value)
        await waiter.value
        assertJoined(h)
        XCTAssertEqual(h.task.nextRunAt, next)
        try assertSavedRows(h, runs: 0, turns: 0)
        h.coordinator.resumeAdmission()
    }

    func testAppUpdateLeaseWaitsForOccurrenceWorkerAndPreventsPublication() async throws {
        let h = try harness(), next = h.task.nextRunAt
        let operation = h.start()
        await fulfillment(of: [h.gate.entered], timeout: 3)
        let started = expectation(description: "Update quiescence begins")
        let update = Task { @MainActor in
            started.fulfill()
            let lease = try await AppUpdateWorkLease.acquire(lanes: [(h.originalLane.controller, h.originalLane.runtime)],
                scheduler: h.coordinator, knowledge: nil, owners: nil)
            h.preparationWaitReturned = true
            return lease
        }
        await fulfillment(of: [started], timeout: 3)
        XCTAssertFalse(h.preparationWaitReturned)
        XCTAssertEqual(h.gate.snapshot.exited, 0)
        h.gate.release()
        assertSucceeded(await operation.value)
        let lease = try await update.value
        lease.release()
        assertJoined(h)
        XCTAssertTrue(h.preparationWaitReturned)
        XCTAssertEqual(h.task.nextRunAt, next)
        try assertSavedRows(h, runs: 0, turns: 0)
    }

    func testDeletingSavedTaskDuringDueQueryCreatesNoOccurrenceOrFailure() async throws {
        let h = try harness(), taskID = h.task.id
        let operation = h.start()
        await fulfillment(of: [h.gate.entered], timeout: 3)
        try h.coordinator.delete(h.task)
        h.gate.release()
        assertSucceeded(await operation.value)
        assertJoined(h)
        XCTAssertFalse(h.coordinator.tasks.contains { $0.id == taskID })
        let savedIDs = try h.fixture.saved { try $0.fetch(FetchDescriptor<ScheduledTask>()).map(\.id) }
        XCTAssertFalse(savedIDs.contains(taskID))
        try assertSavedRows(h, runs: 0, turns: 0)
    }

    func testActualSavedChatErasureDuringDueQueryCannotRecreateGraph() async throws {
        let h = try harness()
        let operation = h.start()
        await fulfillment(of: [h.gate.entered], timeout: 3)
        let outcome = try await h.fixture.store.deletePermanently([h.fixture.thread])
        XCTAssertEqual(outcome, .erased)
        h.gate.release()
        assertSucceeded(await operation.value)
        assertJoined(h)
        XCTAssertTrue(h.fixture.store.threads.isEmpty)
        let saved = try h.fixture.saved { context in
            (try context.fetchCount(FetchDescriptor<ChatThread>()), try context.fetchCount(FetchDescriptor<ScheduledTask>()))
        }
        XCTAssertEqual(saved.0, 0)
        XCTAssertEqual(saved.1, 0)
        try assertSavedRows(h, runs: 0, turns: 0)
    }

    func testPausedTaskRejectsSuccessfulDueIdentityResult() async throws {
        try await assertStaleMutation { try $0.coordinator.setPaused(true, task: $0.task) }
    }

    func testPausedTaskRejectsOldIdentityErrorWithoutFailureRow() async throws {
        try await assertStaleMutation(fails: true) { try $0.coordinator.setPaused(true, task: $0.task) }
    }

    func testReplacementNextDateCannotBeAdvancedByPendingDueResult() async throws {
        try await assertStaleMutation { h in try h.save { h.task.nextRunAt = h.fixture.at(16, 19, 30) } }
    }

    func testReboundTaskOwnerCannotReceiveOldOccurrence() async throws {
        try await assertStaleMutation { h in
            let replacement = try h.fixture.store.createThread(mode: .local)
            try h.save { h.task.thread = replacement }
        }
    }

    func testReboundOwnerModelRejectsPendingOccurrence() async throws {
        try await assertStaleMutation { h in
            let choice = try ChatModelChoice(model: h.fixture.syntheticModel(named: "New owner choice"), use: .single)
            try h.fixture.store.saveModelChoice(choice, for: h.fixture.thread, commit: {})
        }
    }

    func testReboundTaskModelRejectsPendingOccurrence() async throws {
        try await assertStaleMutation { h in
            let choice = try ChatModelChoice(model: h.fixture.syntheticModel(named: "New task choice"), use: .single)
            try h.save { h.task.modelChoiceData = try JSONEncoder().encode(choice) }
        }
    }

    func testSelectedModelMetadataChangeWithSameIdentifierRejectsPendingOccurrence() async throws {
        try await assertStaleMutation { h in
            func model(vision: Bool) -> DiscoveredModel {
                DiscoveredModel(inspection: .init(canonicalURL: h.fixture.directory.appendingPathComponent("Occurrence-model"),
                    format: .mlxSafetensors, architecture: "qwen3_5", kind: .llm,
                    capabilities: .init(visionInput: vision ? .declared : .unknown, toolCalling: .declared),
                    weightLayout: .single("model.safetensors"), sizeBytes: 1, incompatibilities: [],
                    preOpensThinking: false, directEntryCount: 1, isModelPackage: true))
            }
            let previous = h.fixture.controls.model
            let changed = model(vision: true)
            XCTAssertEqual(previous?.id, changed.id)
            h.fixture.controls.model = changed
        }
    }

    func testRouteRevisionChangeRejectsPendingOccurrence() async throws {
        try await assertStaleMutation { $0.routing.revision += 1 }
    }

    func testGrantRevisionAndObservationChangeRejectPendingOccurrence() async throws {
        try await assertStaleMutation { h in
            let grant = ScheduledComputerGrant(selection: .init(app: h.app, identity: h.identity, observationMode: .visual),
                taskID: h.task.id, ownerChatID: h.fixture.thread.id)
            try h.save { h.task.computerGrantData = try JSONEncoder().encode(grant) }
        }
    }

    func testRevokedGrantRejectsPendingOccurrenceWithoutSkippedRow() async throws {
        try await assertStaleMutation { try $0.coordinator.revokeAppAccess($0.task) }
    }

    func testDestinationChangeCannotCreateNewChatFromOldResult() async throws {
        try await assertStaleMutation { h in try h.save { h.task.destination = .newChat } }
    }

    func testScheduleAccessChangeRejectsPendingOccurrence() async throws {
        try await assertStaleMutation { h in
            let access = try ScheduledTaskAccessConfiguration.make(url: nil, mode: .chatOnly, workspaceAccess: .fullAccessInFolder)
            try h.save { h.task.accessConfigurationData = try JSONEncoder().encode(access) }
        }
    }

    func testReviewedContractChangeRejectsPendingOccurrenceBeforeContractValidation() async throws {
        try await assertStaleMutation { h in
            let contract = try AgentTaskContract(requiredFileContents: [.init(path: "report.md", expectedText: "Reviewed requirement")],
                goalPolicy: .defaultPolicy)
            let reviewed = try ScheduledTaskContractReview.encode(contract, instructions: h.task.instructions)
            try h.save { h.task.reviewedContractData = reviewed }
        }
    }

    func testOwnerContextChangeRejectsPendingOccurrence() async throws {
        try await assertStaleMutation { h in
            try h.fixture.store.updateChatSettings(h.fixture.thread, operation: "change occurrence owner context") { $0.contextTokens += 1024 }
        }
    }

    func testOwnerAccessModeChangeRejectsPendingOccurrence() async throws {
        try await assertStaleMutation { h in
            try h.fixture.store.updateChatSettings(h.fixture.thread, operation: "change occurrence owner access") {
                $0.workspaceAccessMode = $0.workspaceAccessMode == .fullAccessInFolder ? .askEveryTime : .fullAccessInFolder
            }
        }
    }

    func testPermissionLossRejectsSuccessfulPendingOccurrence() async throws {
        try await assertStaleMutation { $0.permissions.ready = false }
    }

    func testTaskInstructionsChangeRejectsPendingOccurrence() async throws {
        try await assertStaleMutation { h in try h.save { h.task.instructions = "A replacement instruction" } }
    }

    func testTaskRecurrenceChangeRejectsPendingOccurrence() async throws {
        try await assertStaleMutation { h in try h.save { h.task.recurrence = .weekly } }
    }

    func testReboundRuntimeLaneRejectsPendingOccurrence() async throws {
        try await assertStaleMutation { h in
            let engine = LLMEngine()
            let replacement = ScheduledTaskCoordinator.Lane(runtime: RuntimeCoordinator(engine: engine,
                runSupervisor: RunSupervisor(), computerApps: h.apps), controller: ChatController(persistence: h.fixture.store.persistence))
            h.extraLanes.append(replacement)
            h.fixture.controls.lane = replacement
        }
    }

    func testConcurrentDuePollAndRunNowProduceExactlyOneRecurringOccurrence() async throws {
        let h = try harness()
        let operation = h.start()
        await fulfillment(of: [h.gate.entered], timeout: 3)
        await h.coordinator.materializeDueTasks(now: h.fixture.at(13, 17, 0, 1))
        do { try await h.coordinator.runNow(h.task); XCTFail("Run now must not race a reserved due occurrence") }
        catch { XCTAssertEqual(error as? ScheduledTaskError, .alreadyRunning) }
        XCTAssertEqual(h.gate.snapshot.entered, 1)
        h.gate.release()
        assertSucceeded(await operation.value)
        assertJoined(h)
        XCTAssertEqual(h.task.nextRunAt, h.fixture.at(14, 17, 0))
        try assertSavedRows(h, runs: 1, turns: 1)
        await h.coordinator.materializeDueTasks(now: h.fixture.at(13, 17, 0, 2))
        try assertSavedRows(h, runs: 1, turns: 1)
    }

    func testPendingRunNowExcludesDuePollWithoutAdvancingScheduledDate() async throws {
        let h = try harness(), next = h.task.nextRunAt
        let operation = h.start(.runNow)
        await fulfillment(of: [h.gate.entered], timeout: 3)
        await h.coordinator.materializeDueTasks(now: h.fixture.at(13, 17, 0, 1))
        do { try await h.coordinator.runNow(h.task); XCTFail("A second Run now must see the pending reservation") }
        catch { XCTAssertEqual(error as? ScheduledTaskError, .alreadyRunning) }
        h.gate.release()
        assertSucceeded(await operation.value)
        assertJoined(h)
        XCTAssertEqual(h.task.nextRunAt, next)
        try assertSavedRows(h, runs: 1, turns: 1)
    }

    func testNewerOccurrenceReservationSurvivesJoinedSupersededDueResult() async throws {
        let newerGate = ScheduledOccurrenceQueryGate()
        let h = try harness(nextGate: newerGate), next = h.task.nextRunAt
        let old = h.start()
        await fulfillment(of: [h.gate.entered], timeout: 3)
        try h.coordinator.setPaused(true, task: h.task)
        try h.coordinator.setPaused(false, task: h.task)
        let newer = h.start(.runNow)
        await fulfillment(of: [newerGate.entered], timeout: 3)
        h.gate.release()
        assertSucceeded(await old.value)
        assertJoined(h)
        try assertSavedRows(h, runs: 0, turns: 0)
        do { try await h.coordinator.runNow(h.task); XCTFail("The older defer must preserve the newer request reservation") }
        catch { XCTAssertEqual(error as? ScheduledTaskError, .alreadyRunning) }
        newerGate.release()
        assertSucceeded(await newer.value)
        let state = newerGate.snapshot
        XCTAssertEqual(state.entered, 1)
        XCTAssertEqual(state.exited, 1)
        XCTAssertEqual(state.mainThreadEntries, 0)
        XCTAssertEqual(state.fallbackTimeouts, 0)
        XCTAssertEqual(state.identities, [h.identity])
        XCTAssertEqual(h.task.latestRun?.scheduledFor, h.fixture.controls.now)
        XCTAssertEqual(h.task.nextRunAt, next)
        try assertSavedRows(h, runs: 1, turns: 1)
    }

    func testOneTimeDueOccurrenceFinishesOnlyAfterJoinedIdentityResult() async throws {
        let h = try harness(recurrence: .once)
        let operation = h.start()
        await fulfillment(of: [h.gate.entered], timeout: 3)
        XCTAssertEqual(h.task.state, .active)
        XCTAssertNotNil(h.task.nextRunAt)
        h.gate.release()
        assertSucceeded(await operation.value)
        assertJoined(h)
        XCTAssertEqual(h.task.state, .finished)
        XCTAssertNil(h.task.nextRunAt)
        await h.coordinator.materializeDueTasks(now: h.fixture.at(14, 17, 0))
        try assertSavedRows(h, runs: 1, turns: 1)
    }

    func testMissedSkipPolicyAdvancesOnceWithoutUnnecessarySigningQuery() async throws {
        let h = try harness(missedPolicy: .skip)
        await h.coordinator.materializeDueTasks(now: h.fixture.at(15, 18, 0))
        XCTAssertEqual(h.gate.snapshot.entered, 0)
        XCTAssertEqual(h.task.latestRun?.status, .missed)
        XCTAssertEqual(h.task.latestRun?.scheduledFor, h.fixture.at(13, 17, 0))
        XCTAssertEqual(h.task.nextRunAt, h.fixture.at(16, 17, 0))
        await h.coordinator.materializeDueTasks(now: h.fixture.at(15, 18, 0))
        try assertSavedRows(h, runs: 1, turns: 0)
    }

    func testMissingGrantRecordsSkippedRunWithoutSigningOrQueue() async throws {
        let h = try harness()
        try h.coordinator.revokeAppAccess(h.task)
        await h.coordinator.materializeDueTasks(now: h.fixture.at(13, 17, 0, 1))
        XCTAssertEqual(h.gate.snapshot.entered, 0)
        XCTAssertEqual(h.task.latestRun?.status, .skipped)
        XCTAssertEqual(h.task.latestRun?.detail, ScheduledTaskError.computerAccessMissing.localizedDescription)
        XCTAssertEqual(h.task.nextRunAt, h.fixture.at(14, 17, 0))
        try assertSavedRows(h, runs: 1, turns: 0)
    }

    func testMissingGrantStillSkipsBeforeMalformedModelAndUnavailableRoute() async throws {
        let h = try harness()
        h.routing.fails = true
        try h.save {
            h.task.computerGrantData = nil
            h.task.modelChoiceData = Data("malformed saved model choice".utf8)
        }
        await h.coordinator.materializeDueTasks(now: h.fixture.at(13, 17, 0, 1))
        XCTAssertEqual(h.gate.snapshot.entered, 0)
        XCTAssertEqual(h.task.latestRun?.status, .skipped)
        XCTAssertEqual(h.task.latestRun?.detail, ScheduledTaskError.computerAccessMissing.localizedDescription)
        XCTAssertEqual(h.task.nextRunAt, h.fixture.at(14, 17, 0))
        try assertSavedRows(h, runs: 1, turns: 0)
    }

    func testIdentityErrorWithUnavailableRouteStillRecordsOneSkippedOccurrence() async throws {
        let h = try harness(fails: true)
        h.routing.fails = true
        let operation = h.start()
        await fulfillment(of: [h.gate.entered], timeout: 3)
        h.gate.release()
        assertSucceeded(await operation.value)
        assertJoined(h)
        XCTAssertEqual(h.task.latestRun?.status, .skipped)
        XCTAssertEqual(h.task.latestRun?.detail, ScheduledOccurrenceQueryGate.Failure.expected.localizedDescription)
        XCTAssertEqual(h.task.nextRunAt, h.fixture.at(14, 17, 0))
        await h.coordinator.materializeDueTasks(now: h.fixture.at(13, 17, 0, 2))
        try assertSavedRows(h, runs: 1, turns: 0)
    }

    func testValidIdentityWithUnavailableRouteQueuesOccurrenceForLaterAdmission() async throws {
        let h = try harness()
        h.routing.fails = true
        let operation = h.start()
        await fulfillment(of: [h.gate.entered], timeout: 3)
        h.gate.release()
        assertSucceeded(await operation.value)
        assertJoined(h)
        XCTAssertEqual(h.task.latestRun?.status, .queued)
        XCTAssertNotNil(h.coordinator.pendingTurn(for: try XCTUnwrap(h.task.latestRun)))
        XCTAssertEqual(h.task.nextRunAt, h.fixture.at(14, 17, 0))
        try assertSavedRows(h, runs: 1, turns: 1)
    }

    private func assertSerializedMissedPoll(wake: Bool) async throws {
        let h = try harness()
        let secondDue = h.fixture.at(13, 17, 0, 1)
        let second = try await h.fixture.schedule("An overdue skip task after the blocked first task", at: secondDue, recurrence: .daily)
        try h.save { second.missedRunPolicyStorage = ScheduledTaskMissedPolicy.skip.rawValue }
        if wake {
            await h.coordinator.materializeDueTasks(now: h.fixture.at(13, 16, 0))
            h.coordinator.noteWake(at: h.fixture.at(13, 18, 0))
        }
        let operation = h.start(now: h.fixture.at(13, 18, 0))
        await fulfillment(of: [h.gate.entered], timeout: 3)
        await h.coordinator.materializeDueTasks(now: h.fixture.at(13, 18, 0, 1))
        XCTAssertTrue(second.sortedRuns.isEmpty, "A reentrant poll must not replace the first poll's missed-run decision")
        h.gate.release()
        assertSucceeded(await operation.value)
        assertJoined(h)
        XCTAssertEqual(h.task.latestRun?.status, .queued)
        XCTAssertEqual(second.latestRun?.status, .missed)
        XCTAssertEqual(second.latestRun?.scheduledFor, secondDue)
        XCTAssertEqual(second.nextRunAt, h.fixture.at(14, 17, 0, 1))
        try assertSavedRows(h, runs: 2, turns: 1)
    }

    func testConcurrentPollCannotTurnInitialMissedSkipIntoContinuousRun() async throws {
        try await assertSerializedMissedPoll(wake: false)
    }

    func testConcurrentPollCannotLoseWakeGapMissedSkipDecision() async throws {
        try await assertSerializedMissedPoll(wake: true)
    }

    func testSuspendedIncompletePollCannotTurnUnprocessedMissedSkipIntoContinuousRun() async throws {
        let h = try harness(), firstDue = h.task.nextRunAt
        let secondDue = h.fixture.at(13, 17, 0, 1)
        let second = try await h.fixture.schedule("An overdue skip task after the interrupted first task",
            at: secondDue, recurrence: .daily)
        try h.save { second.missedRunPolicyStorage = ScheduledTaskMissedPolicy.skip.rawValue }
        let operation = h.start(now: h.fixture.at(13, 18, 0))
        await fulfillment(of: [h.gate.entered], timeout: 3)
        h.coordinator.suspendAdmission()
        h.gate.release()
        assertSucceeded(await operation.value)
        await h.coordinator.waitForPreparation()
        assertJoined(h)
        XCTAssertEqual(h.task.nextRunAt, firstDue)
        XCTAssertTrue(second.sortedRuns.isEmpty, "Suspension leaves the later due task unprocessed")
        try assertSavedRows(h, runs: 0, turns: 0)
        try h.coordinator.setPaused(true, task: h.task)
        h.coordinator.resumeAdmission()
        await h.coordinator.materializeDueTasks(now: h.fixture.at(13, 18, 0, 2))
        XCTAssertEqual(second.latestRun?.status, .missed, "An incomplete initial poll cannot establish continuous scheduling")
        XCTAssertEqual(second.latestRun?.scheduledFor, secondDue)
        XCTAssertEqual(second.nextRunAt, h.fixture.at(14, 17, 0, 1))
        XCTAssertEqual(h.task.nextRunAt, firstDue)
        XCTAssertEqual(h.task.state, .paused)
        await h.coordinator.materializeDueTasks(now: h.fixture.at(13, 18, 0, 3))
        assertJoined(h)
        try assertSavedRows(h, runs: 1, turns: 0)
    }

    func testSleepObservedDuringSigningSurvivesNextPollBeforeDidWake() async throws {
        let h = try harness()
        let firstPoll = h.fixture.at(13, 17, 0, 1)
        let secondDue = h.fixture.at(13, 17, 0, 2)
        let second = try await h.fixture.schedule("Skip a later task if sleep arrives during the first signing query",
            at: secondDue, recurrence: .daily)
        try h.save { second.missedRunPolicyStorage = ScheduledTaskMissedPolicy.skip.rawValue }
        let operation = h.start(now: firstPoll)
        await fulfillment(of: [h.gate.entered], timeout: 3)
        h.coordinator.noteSleep(at: firstPoll)
        h.gate.release()
        assertSucceeded(await operation.value)
        await h.coordinator.waitForPreparation()
        assertJoined(h)
        XCTAssertEqual(h.task.latestRun?.status, .queued)
        XCTAssertTrue(second.sortedRuns.isEmpty, "The later task is not due at the first poll's frozen time")
        XCTAssertEqual(second.nextRunAt, secondDue)
        try assertSavedRows(h, runs: 1, turns: 1)
        // Exercise the timer resuming before any didWake notification. The
        // sleep boundary observed during signing must survive the first poll.
        await h.coordinator.materializeDueTasks(now: h.fixture.at(13, 18, 0))
        XCTAssertEqual(second.latestRun?.status, .missed, "A willSleep observed during signing cannot be consumed by the earlier poll")
        XCTAssertEqual(second.latestRun?.scheduledFor, secondDue)
        XCTAssertEqual(second.nextRunAt, h.fixture.at(14, 17, 0, 2))
        await h.coordinator.materializeDueTasks(now: h.fixture.at(13, 18, 0, 1))
        assertJoined(h)
        try assertSavedRows(h, runs: 2, turns: 1)
    }
}
