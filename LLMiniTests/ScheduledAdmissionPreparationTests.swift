import Foundation
import SwiftData
import XCTest
@testable import LLMini

/// Exercises the coordinator's saved occurrence-to-send path. Only immutable
/// signing identities enter the blocked worker; no real app or model is opened.
@MainActor
final class ScheduledAdmissionPreparationTests: XCTestCase {
    private final class Gate: @unchecked Sendable {
        enum Failure: LocalizedError {
            case expected, unexpectedQuery
            var errorDescription: String? { "Admission fixture rejected code identity." }
        }
        struct Snapshot {
            var entries = 0
            var exits = 0
            var mainThreadEntries = 0
            var fallbackTimeouts = 0
            var registeredEntries = 0
            var identities: [ScheduledAppCodeIdentity] = []
        }
        let entered = XCTestExpectation(description: "Scheduler admission identity entered")
        private let lock = NSLock()
        private let semaphore = DispatchSemaphore(value: 0)
        private var state = Snapshot()
        let fails: Bool
        init(fails: Bool = false) { self.fails = fails }
        var snapshot: Snapshot { lock.withLock { state } }
        func release() { semaphore.signal() }
        func block(identity: ScheduledAppCodeIdentity? = nil, registered: Bool = false) throws {
            lock.withLock {
                state.entries += 1
                if Thread.isMainThread { state.mainThreadEntries += 1 }
                if registered { state.registeredEntries += 1 }
                if let identity { state.identities.append(identity) }
            }
            entered.fulfill()
            defer { lock.withLock { state.exits += 1 } }
            // A broken MainActor implementation still terminates with red
            // evidence. Passing tests always release and join explicitly.
            if semaphore.wait(timeout: .now() + 5) == .timedOut {
                lock.withLock { state.fallbackTimeouts += 1 }
            }
            if fails { throw Failure.expected }
        }
    }

    private final class QuerySequence: @unchecked Sendable {
        private let gates: [Gate]
        private let lock = NSLock()
        private var index = 0
        private var registered = false
        init(_ gates: [Gate]) { self.gates = gates }
        func setRegistered(_ value: Bool) { lock.withLock { registered = value } }
        var queryCount: Int { lock.withLock { index } }
        func query(_ identity: ScheduledAppCodeIdentity) throws {
            let selected = lock.withLock { () -> (Gate?, Bool) in
                let next = index
                index += 1
                return (gates.indices.contains(next) ? gates[next] : nil, registered)
            }
            guard let gate = selected.0 else { throw Gate.Failure.unexpectedQuery }
            try gate.block(identity: identity, registered: selected.1)
        }
    }

    /// Uses the existing asynchronous model-loader seam inside the real
    /// RuntimeCoordinator.load path. Only this immutable fixture gate enters
    /// the detached wait; package sealing and lifecycle joining remain real.
    private final class LoadSequence: @unchecked Sendable {
        private let gates: [Gate]
        private let lock = NSLock()
        private var index = 0
        init(_ gates: [Gate]) { self.gates = gates }
        var loadCount: Int { lock.withLock { index } }
        func load() async throws -> LoadedRuntimeModel {
            let gate = lock.withLock { () -> Gate? in
                let next = index
                index += 1
                return gates.indices.contains(next) ? gates[next] : nil
            }
            guard let gate else { throw Gate.Failure.unexpectedQuery }
            return try await Task.detached(priority: .userInitiated) {
                try gate.block()
                return LoadedRuntimeModel._simulatedForTesting()
            }.value
        }
    }

    @MainActor private final class Permissions: ComputerPermissionProviding {
        var ready = true
        func currentState() -> ComputerPermissionState { .init(screenCapture: ready, accessibility: ready) }
        func requestScreenCapture() -> Bool { ready }
        func requestAccessibility() -> Bool { ready }
    }

    @MainActor private final class Controls {
        var leaseHeld = false
        var begins = 0
        var ends = 0
        var loadingCalls = 0
        var loadedCalls = 0
        var routeRevision: UInt64 = 1
        let routeID = UUID()
        var duringLoading: (() throws -> Void)?
        var duringLoaded: (() throws -> Void)?
    }

    private struct SavedGraph: Equatable {
        struct Run: Equatable {
            let id: UUID
            let status: String
            let detail: String?
            let executionDate: Date?
            let agentRunID: UUID?
            let queuedTurnID: UUID?
        }
        struct Turn: Equatable {
            let id: UUID
            let prompt: String
            let admittedRunID: UUID?
        }
        let threads: Int
        let tasks: Int
        let runs: [Run]
        let turns: [Turn]
        let records: Int
        let messages: Int
    }

    @MainActor private final class Harness {
        let fixture: ScheduledTaskFixture
        let coordinator: ScheduledTaskCoordinator
        let lane: ScheduledTaskCoordinator.Lane
        let permissions = Permissions()
        let controls = Controls()
        let identity: ScheduledAppCodeIdentity
        let app: ComputerAppChoice
        let model: DiscoveredModel
        let task: ScheduledTask
        let run: ScheduledTaskRun
        let turn: QueuedTurn
        let queries: QuerySequence
        let gates: [Gate]
        let loadGates: [Gate]
        let loads: LoadSequence?
        var extraLanes: [ScheduledTaskCoordinator.Lane] = []
        var operations: [Task<Void, Never>] = []
        var joins: [Task<Void, Never>] = []
        var completedOperations = 0
        var joinReturned = false
        private var closed = false

        init(gates: [Gate], loaded: Bool = true, folderAccess: ProjectProtectedFolderAccess? = nil,
             loadGates: [Gate] = []) throws {
            let f = try ScheduledTaskFixture()
            fixture = f
            self.gates = gates
            self.loadGates = loadGates
            let queries = QuerySequence(gates)
            self.queries = queries
            let app = ComputerAppChoice(bundleIdentifier: "fixture.scheduler.admission", applicationName: "Admission fixture")
            self.app = app
            identity = .init(applicationPath: f.directory.appendingPathComponent("Admission.app").path,
                bundleIdentifier: app.bundleIdentifier, signingIdentifier: app.bundleIdentifier,
                teamIdentifier: "FIXTURE", codeHash: Data([2, 9, 3]))
            let model: DiscoveredModel
            let engine: LLMEngine
            if loadGates.isEmpty {
                loads = nil
                model = f.syntheticModel(named: "Admission model")
                engine = LLMEngine()
            } else {
                let root = f.directory.appendingPathComponent("Admission-model", isDirectory: true)
                try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
                try Data(#"{"model_type":"qwen3_5"}"#.utf8).write(to: root.appendingPathComponent("config.json"))
                try Data([0, 1, 2, 3]).write(to: root.appendingPathComponent("model.safetensors"))
                let inspection = ModelPackageInspection(canonicalURL: root, format: .mlxSafetensors,
                    architecture: "qwen3_5", kind: .llm, capabilities: .init(toolCalling: .declared),
                    weightLayout: .single("model.safetensors"), sizeBytes: 4, incompatibilities: [],
                    preOpensThinking: false, directEntryCount: 2, isModelPackage: true)
                model = DiscoveredModel(name: "Admission model", inspection: inspection)
                let loads = LoadSequence(loadGates)
                self.loads = loads
                engine = LLMEngine(packageProbe: { _ in inspection }, modelLoader: { _ in try await loads.load() })
                // No real weight allocation occurs; remove current host RAM
                // usage from this deterministic lifecycle-only fixture.
                engine.loadMemoryForTesting = (physical: 64 * 1_024 * 1_024 * 1_024, used: 0)
            }
            self.model = model
            if loaded { engine._installLoadedMetadataForTesting(model, tokensPerSecond: 1, simulatesLoadedContainer: true) }
            engine._installMLXFullHistoryTestingRuntime { _, _, _ in AsyncThrowingStream { $0.finish() } }
            let apps = ComputerAppCoordinator(permissions: permissions, appCatalog: { [app] })
            let controller = ChatController(persistence: f.store.persistence, projectFolderAccess: folderAccess,
                scheduledAdmissionClock: { f.controls.now }, scheduledQueueIdentityQuery: { _ in
                    // The coordinator's already prepared ticket must reach
                    // queue claim rather than starting another signing query.
                    throw Gate.Failure.unexpectedQuery
                })
            lane = .init(runtime: RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor(), computerApps: apps),
                         controller: controller)
            f.controls.lane = lane
            f.controls.model = model
            let controls = controls
            coordinator = ScheduledTaskCoordinator(store: f.store, environment: .init(
                lane: { _ in f.controls.lane }, model: { _ in f.controls.model },
                validateLoading: { _ in controls.loadingCalls += 1; try controls.duringLoading?() },
                validateLoaded: { _ in controls.loadedCalls += 1; try controls.duringLoaded?() },
                beginPreparation: { _ in
                    guard !controls.leaseHeld else { return false }
                    controls.leaseHeld = true; controls.begins += 1; queries.setRegistered(true)
                    return true
                },
                endPreparation: { _ in
                    controls.leaseHeld = false; controls.ends += 1; queries.setRegistered(false)
                },
                routeStamp: { thread in
                    .init(chat: thread.runtimeDescriptor.identity, laneID: controls.routeID, choiceRevision: nil,
                        modelIdentifier: f.controls.model?.id, libraryRevision: controls.routeRevision)
                }, validateComputerIdentity: { try queries.query($0) }),
                calendar: f.calendar, defaults: MemoryOnlyTestDefaults(), managesPower: false, clock: { f.controls.now })
            task = ScheduledTask(title: "Admission fixture", instructions: "Inspect the explicitly allowed app",
                firstRunAt: f.at(13, 17, 0), recurrence: .once, destination: .thisChat, origin: .user,
                requiresComputer: true, requiredComputerBundleIdentifier: app.bundleIdentifier, mode: .computer)
            turn = QueuedTurn(prompt: "Inspect the explicitly allowed app", scheduledFor: f.at(13, 17, 0), thread: f.thread)
            run = ScheduledTaskRun(scheduledFor: f.at(13, 17, 0), status: .queued,
                targetThreadID: f.thread.id, queuedTurnID: turn.id)
            let grant = ScheduledComputerGrant(selection: .init(app: app, identity: identity, observationMode: .accessibleText),
                taskID: task.id, ownerChatID: f.thread.id)
            let session = try f.store.persistence.session(for: f.thread.modelContext, operation: "seed admission fixture")
            try session.insert(task); try session.insert(turn); try session.insert(run)
            try session.mutate([task, run, f.thread]) {
                task.thread = f.thread; task.state = .finished; task.computerGrantData = try JSONEncoder().encode(grant)
                run.task = task; run.modeStorage = "computer"; run.requiresComputer = true
                run.requiredComputerBundleIdentifier = app.bundleIdentifier; run.computerGrantRevision = grant.revision
                f.thread.agentMode = false; f.thread.projectContextEnabled = false
                f.thread.agentInstructionsEnabled = false; f.thread.userMemoryEnabled = false
                f.thread.projectMemoryEnabled = false; f.thread.thinkingEnabled = false
            }
            try session.save(operation: "seed admission fixture")
        }

        func start() -> Task<Void, Never> {
            let operation = Task { @MainActor in
                defer { completedOperations += 1 }
                await coordinator.startQueuedRuns(now: fixture.at(14, 0, 0))
            }
            operations.append(operation)
            return operation
        }

        func save(_ change: () throws -> Void) throws { try change(); try fixture.store.saveLocalChanges() }

        func savedGraph() throws -> SavedGraph {
            try fixture.saved { context in
                let runs = try context.fetch(FetchDescriptor<ScheduledTaskRun>()).map {
                    SavedGraph.Run(id: $0.id, status: $0.status.rawValue, detail: $0.detail,
                        executionDate: $0.executionDate, agentRunID: $0.agentRunID, queuedTurnID: $0.queuedTurnID)
                }.sorted { $0.id.uuidString < $1.id.uuidString }
                let turns = try context.fetch(FetchDescriptor<QueuedTurn>()).map {
                    SavedGraph.Turn(id: $0.id, prompt: $0.prompt, admittedRunID: $0.admittedRunID)
                }.sorted { $0.id.uuidString < $1.id.uuidString }
                return SavedGraph(threads: try context.fetchCount(FetchDescriptor<ChatThread>()),
                    tasks: try context.fetchCount(FetchDescriptor<ScheduledTask>()), runs: runs, turns: turns,
                    records: try context.fetchCount(FetchDescriptor<AgentRunRecord>()),
                    messages: try context.fetchCount(FetchDescriptor<StoredMessage>()))
            }
        }

        func close() async throws {
            guard !closed else { return }
            for gate in gates + loadGates { gate.release() }
            for operation in operations { operation.cancel() }
            for operation in operations { await operation.value }
            for join in joins { await join.value }
            await coordinator.waitForPreparation()
            controls.duringLoading = nil; controls.duringLoaded = nil
            for lane in extraLanes + [lane] {
                await lane.controller.stopAndWait(using: lane.runtime)
                await lane.controller.projectFolderAccess.waitForRequests()
                await lane.runtime.computerApps.shutdown()
                await lane.runtime.engine.unload()
            }
            try fixture.store.shutdown(); closed = true
        }
    }

    private func harness(_ gates: [Gate], loaded: Bool = true,
                         folderAccess: ProjectProtectedFolderAccess? = nil, loadGates: [Gate] = []) throws -> Harness {
        let h = try Harness(gates: gates, loaded: loaded, folderAccess: folderAccess, loadGates: loadGates)
        addTeardownBlock { @MainActor in try await h.close() }
        return h
    }

    private func assertJoined(_ gate: Gate, identity: ScheduledAppCodeIdentity? = nil,
                              file: StaticString = #filePath, line: UInt = #line) {
        let state = gate.snapshot
        XCTAssertEqual(state.entries, 1, file: file, line: line)
        XCTAssertEqual(state.exits, 1, "The actual worker must be joined", file: file, line: line)
        XCTAssertEqual(state.mainThreadEntries, 0, file: file, line: line)
        XCTAssertEqual(state.fallbackTimeouts, 0, "Explicit release is required", file: file, line: line)
        if let identity {
            XCTAssertEqual(state.identities, [identity], file: file, line: line)
            XCTAssertEqual(state.registeredEntries, 1, "Register before the first signing query", file: file, line: line)
        }
    }

    private func assertUnclaimed(_ h: Harness, file: StaticString = #filePath, line: UInt = #line) throws {
        let graph = try h.savedGraph()
        XCTAssertTrue(graph.turns.allSatisfy { $0.admittedRunID == nil }, file: file, line: line)
        XCTAssertTrue(graph.runs.allSatisfy { $0.executionDate == nil && $0.agentRunID == nil }, file: file, line: line)
        XCTAssertEqual(graph.records, 0, file: file, line: line)
        XCTAssertEqual(graph.messages, 0, file: file, line: line)
        XCTAssertEqual(h.lane.runtime.engine._generationStreamStartCountForTesting, 0, file: file, line: line)
    }

    private func assertStaleMutation(failures: [Bool] = [false, true],
                                     file: StaticString = #filePath, line: UInt = #line,
                                     _ change: (Harness) async throws -> Void) async throws {
        for fails in failures {
            let gate = Gate(fails: fails), h = try harness([gate])
            let operation = h.start()
            await fulfillment(of: [gate.entered], timeout: 3)
            XCTAssertTrue(h.controls.leaseHeld, file: file, line: line)
            try await change(h)
            let before = try h.savedGraph()
            gate.release(); await operation.value
            await h.coordinator.waitForPreparation()
            assertJoined(gate, identity: h.identity, file: file, line: line)
            XCTAssertEqual(try h.savedGraph(), before, "Stale success/error cannot rewrite saved replacement state", file: file, line: line)
            XCTAssertFalse(h.controls.leaseHeld, file: file, line: line)
            XCTAssertEqual(h.controls.begins, h.controls.ends, file: file, line: line)
            XCTAssertNil(h.coordinator.lastError, file: file, line: line)
            XCTAssertEqual(h.controls.loadingCalls, 0, file: file, line: line)
            try assertUnclaimed(h, file: file, line: line)
        }
    }

    func testFirstBlockedSigningRegistersOwnershipAndKeepsMainActorResponsiveUntilClaim() async throws {
        let gate = Gate(), h = try harness([gate]), operation = h.start()
        await fulfillment(of: [gate.entered], timeout: 3)
        let heartbeat = expectation(description: "MainActor responds while initial admission signing is blocked")
        Task { @MainActor in heartbeat.fulfill() }
        await fulfillment(of: [heartbeat], timeout: 3)
        XCTAssertEqual(h.completedOperations, 0); XCTAssertEqual(h.controls.begins, 1)
        XCTAssertEqual(h.controls.ends, 0); XCTAssertTrue(h.controls.leaseHeld)
        try assertUnclaimed(h)
        gate.release(); await operation.value; await h.coordinator.waitForPreparation()
        assertJoined(gate, identity: h.identity)
        XCTAssertEqual(h.queries.queryCount, 1, "Prepared admission must reach queue claim without a second signing query")
        XCTAssertNotNil(h.turn.admittedRunID); XCTAssertNotNil(h.run.executionDate)
        XCTAssertEqual(try h.savedGraph().records, 1)
        XCTAssertEqual(h.controls.begins, 1); XCTAssertEqual(h.controls.ends, 1)
    }

    func testFirstBlockedIdentityErrorKeepsMainActorResponsiveAndFailsOnlyAfterJoin() async throws {
        let gate = Gate(fails: true), h = try harness([gate]), operation = h.start()
        await fulfillment(of: [gate.entered], timeout: 3)
        let heartbeat = expectation(description: "MainActor responds before blocked identity failure")
        Task { @MainActor in heartbeat.fulfill() }
        await fulfillment(of: [heartbeat], timeout: 3)
        XCTAssertEqual(h.run.status, .queued); XCTAssertEqual(h.completedOperations, 0)
        try assertUnclaimed(h)
        gate.release(); await operation.value
        assertJoined(gate, identity: h.identity)
        XCTAssertEqual(h.run.status, .failed); XCTAssertEqual(h.run.detail, Gate.Failure.expected.localizedDescription)
        XCTAssertEqual(h.controls.loadingCalls, 0); XCTAssertEqual(h.controls.begins, h.controls.ends)
        try assertUnclaimed(h)
    }

    func testCallerCancellationRetainsPreparationLeaseAndJoinUntilSigningReturns() async throws {
        let gate = Gate(), h = try harness([gate]), operation = h.start()
        await fulfillment(of: [gate.entered], timeout: 3)
        operation.cancel()
        let entered = expectation(description: "Preparation join entered")
        h.joins.append(Task { @MainActor in
            entered.fulfill(); await h.coordinator.waitForPreparation(); h.joinReturned = true
        })
        await fulfillment(of: [entered], timeout: 3)
        await Task.yield()
        XCTAssertFalse(h.joinReturned); XCTAssertTrue(h.controls.leaseHeld); XCTAssertEqual(gate.snapshot.exits, 0)
        gate.release(); await operation.value; await h.joins[0].value
        assertJoined(gate, identity: h.identity); XCTAssertTrue(h.joinReturned)
        XCTAssertEqual(h.controls.begins, h.controls.ends); try assertUnclaimed(h)
    }

    func testSuspensionRevokesAdmissionAndWaitsForActualSigningWorker() async throws {
        let gate = Gate(), h = try harness([gate]), operation = h.start()
        await fulfillment(of: [gate.entered], timeout: 3)
        h.coordinator.suspendAdmission()
        let before = try h.savedGraph(), entered = expectation(description: "Suspended admission join entered")
        h.joins.append(Task { @MainActor in
            entered.fulfill(); await h.coordinator.waitForPreparation(); h.joinReturned = true
        })
        await fulfillment(of: [entered], timeout: 3); await Task.yield()
        XCTAssertFalse(h.joinReturned); XCTAssertTrue(h.controls.leaseHeld)
        gate.release(); await operation.value; await h.joins[0].value
        h.coordinator.resumeAdmission()
        assertJoined(gate, identity: h.identity); XCTAssertTrue(h.joinReturned)
        XCTAssertEqual(try h.savedGraph(), before); try assertUnclaimed(h)
    }

    func testControllerStopSeesAndJoinsSchedulerSigningBeforeAnyRunHandleExists() async throws {
        let gate = Gate(), h = try harness([gate]), operation = h.start()
        await fulfillment(of: [gate.entered], timeout: 3)
        XCTAssertNil(h.lane.controller.activeHandle)
        XCTAssertEqual(h.lane.controller.pendingScheduledQueuePreparations, 1,
                       "The shared controller must own scheduler preparation before signing starts")
        let before = try h.savedGraph(), entered = expectation(description: "Controller Stop join entered")
        h.joins.append(Task { @MainActor in
            entered.fulfill()
            await h.lane.controller.stopAndWait(using: h.lane.runtime)
            h.joinReturned = true
        })
        await fulfillment(of: [entered], timeout: 3); await Task.yield()
        XCTAssertFalse(h.joinReturned)
        XCTAssertEqual(h.lane.controller.pendingScheduledQueuePreparations, 1)
        XCTAssertTrue(h.controls.leaseHeld); XCTAssertEqual(gate.snapshot.exits, 0)
        gate.release(); await operation.value; await h.joins[0].value
        await h.coordinator.waitForPreparation()
        assertJoined(gate, identity: h.identity)
        XCTAssertTrue(h.joinReturned); XCTAssertEqual(h.lane.controller.pendingScheduledQueuePreparations, 0)
        XCTAssertEqual(try h.savedGraph(), before); try assertUnclaimed(h)
        XCTAssertEqual(h.controls.begins, h.controls.ends)
    }

    func testConcurrentPollCannotDuplicateInitialSigningOrLease() async throws {
        let gate = Gate(), h = try harness([gate]), operation = h.start()
        await fulfillment(of: [gate.entered], timeout: 3)
        await h.coordinator.startQueuedRuns(now: h.fixture.at(14, 0, 1))
        XCTAssertEqual(h.queries.queryCount, 1); XCTAssertEqual(h.controls.begins, 1)
        XCTAssertEqual(h.controls.ends, 0); try assertUnclaimed(h)
        gate.release(); await operation.value
        assertJoined(gate, identity: h.identity); XCTAssertEqual(try h.savedGraph().records, 1)
    }

    private func assertSuperseded(fails: Bool) async throws {
        let oldGate = Gate(fails: fails), freshGate = Gate(), h = try harness([oldGate, freshGate])
        let old = h.start(); await fulfillment(of: [oldGate.entered], timeout: 3)
        h.coordinator.suspendAdmission(); h.coordinator.resumeAdmission()
        try h.save { h.run.detail = "Replacement request owns this detail" }
        let replacement = try h.savedGraph()
        await h.coordinator.startQueuedRuns(now: h.fixture.at(14, 0, 1))
        XCTAssertEqual(h.queries.queryCount, 1, "The old attempt still owns the environment lease")
        oldGate.release(); await old.value; await h.coordinator.waitForPreparation()
        assertJoined(oldGate, identity: h.identity)
        XCTAssertEqual(try h.savedGraph(), replacement)
        let fresh = h.start(); await fulfillment(of: [freshGate.entered], timeout: 3)
        XCTAssertEqual(h.controls.begins, 2); XCTAssertEqual(h.controls.ends, 1)
        XCTAssertTrue(h.controls.leaseHeld)
        freshGate.release(); await fresh.value
        assertJoined(freshGate, identity: h.identity)
        XCTAssertNotNil(h.turn.admittedRunID); XCTAssertEqual(try h.savedGraph().records, 1)
        XCTAssertEqual(h.controls.begins, 2); XCTAssertEqual(h.controls.ends, 2)
    }

    func testSupersededSuccessPreservesReplacementUntilFreshAdmission() async throws { try await assertSuperseded(fails: false) }
    func testSupersededErrorPreservesReplacementUntilFreshAdmission() async throws { try await assertSuperseded(fails: true) }

    func testSavedChatErasureRejectsBlockedSuccessAndErrorWithoutRecreatingRows() async throws {
        try await assertStaleMutation { h in
            let outcome = try await h.fixture.store.deletePermanently([h.fixture.thread])
            XCTAssertEqual(outcome, .erased)
            XCTAssertTrue(h.fixture.store.threads.isEmpty)
        }
    }

    func testTaskOwnerRebindRejectsBlockedSuccessAndError() async throws {
        try await assertStaleMutation { h in
            let replacement = try h.fixture.store.createThread(mode: .local)
            try h.save { h.task.thread = replacement; h.run.detail = "Rebound owner" }
        }
    }

    func testOccurrenceQueueRebindRejectsBlockedSuccessAndError() async throws {
        try await assertStaleMutation { h in try h.save { h.run.queuedTurnID = UUID(); h.run.detail = "Rebound occurrence" } }
    }

    func testSameIdentifierSavedTurnReplacementCannotBeClaimedByOldTicket() async throws {
        try await assertStaleMutation { h in
            let session = try h.fixture.store.persistence.session(for: h.turn.modelContext, operation: "replace admission queue row")
            let replacement = QueuedTurn(prompt: h.turn.prompt, scheduledFor: h.turn.scheduledFor, thread: h.fixture.thread)
            replacement.id = h.turn.id
            try session.delete(h.turn); try session.insert(replacement); try session.save(operation: "replace admission queue row")
        }
    }

    func testSemanticallyEqualRawGrantReplacementRejectsBlockedSuccessAndError() async throws {
        try await assertStaleMutation { h in
            let original = try XCTUnwrap(h.task.computerGrantData)
            let changed = original + Data("\n".utf8)
            XCTAssertEqual(try ScheduledComputerGrant.decode(original), try ScheduledComputerGrant.decode(changed))
            try h.save { h.task.computerGrantData = changed; h.run.detail = "Raw grant changed" }
        }
    }

    func testRawAccessReplacementRejectsBlockedSuccessAndErrorBeforeDecodingReplacement() async throws {
        try await assertStaleMutation { h in try h.save { h.run.accessConfigurationData = Data([1]); h.run.detail = "New access owner" } }
    }

    func testRawContractReplacementRejectsBlockedSuccessAndErrorBeforeValidatingReplacement() async throws {
        try await assertStaleMutation { h in try h.save { h.run.reviewedTaskContractData = Data([1]); h.run.detail = "New contract owner" } }
    }

    private func changedModel(_ h: Harness) -> DiscoveredModel {
        .init(name: "Changed admission metadata", inspection: .init(canonicalURL: h.model.sourceURL,
            format: h.model.packageFormat, architecture: "qwen3_5", kind: .llm,
            capabilities: .init(visionInput: .declared, toolCalling: .declared),
            weightLayout: .single("model.safetensors"), sizeBytes: 3, incompatibilities: [],
            preOpensThinking: false, directEntryCount: 1, isModelPackage: true))
    }

    func testSelectedModelFullMetadataChangeWithSameIdentifierRejectsBlockedSuccessAndError() async throws {
        try await assertStaleMutation { h in
            let changed = self.changedModel(h)
            XCTAssertEqual(changed.id, h.model.id); XCTAssertNotEqual(changed, h.model)
            h.fixture.controls.model = changed
        }
    }

    func testLoadedModelFullMetadataChangeWithSameIdentifierRejectsBlockedSuccessAndError() async throws {
        try await assertStaleMutation { h in
            let changed = self.changedModel(h)
            XCTAssertEqual(changed.id, h.model.id); XCTAssertNotEqual(changed, h.model)
            h.lane.runtime.engine._installLoadedMetadataForTesting(changed, tokensPerSecond: 1, simulatesLoadedContainer: true)
        }
    }

    func testPermissionLossRejectsBlockedSuccessAndError() async throws {
        try await assertStaleMutation { $0.permissions.ready = false }
    }

    func testRouteRevisionChangeRejectsBlockedSuccessAndError() async throws {
        try await assertStaleMutation { $0.controls.routeRevision += 1 }
    }

    func testRuntimeLaneRebindRejectsBlockedSuccessAndError() async throws {
        try await assertStaleMutation { h in
            let engine = LLMEngine()
            let replacement = ScheduledTaskCoordinator.Lane(runtime: RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor()),
                controller: ChatController(persistence: h.fixture.store.persistence))
            h.extraLanes.append(replacement); h.fixture.controls.lane = replacement
        }
    }

    func testChatPermissionAndSamplingChangesRejectBlockedSuccessAndError() async throws {
        try await assertStaleMutation { h in
            try h.fixture.store.updateChatSettings(h.fixture.thread, operation: "replace admission chat settings") {
                $0.workspaceAccessMode = $0.workspaceAccessMode == .fullAccessInFolder ? .askEveryTime : .fullAccessInFolder
                $0.temperature += 0.1
            }
        }
    }

    func testGrantRevisionAndObservationChangeRejectBlockedSuccessAndError() async throws {
        try await assertStaleMutation { h in
            let replacement = ScheduledComputerGrant(selection: .init(app: h.app, identity: h.identity, observationMode: .visual),
                taskID: h.task.id, ownerChatID: h.fixture.thread.id)
            try h.save { h.task.computerGrantData = try JSONEncoder().encode(replacement); h.run.computerGrantRevision = replacement.revision }
        }
    }

    func testStaleLoadingFailuresPreserveRevokedGrantAndChangedRouteWithoutConsumingRetryAttempt() async throws {
        try await assertStaleLoadingFailure { h in h.task.computerGrantData = nil }
        try await assertStaleLoadingFailure { h in h.controls.routeRevision += 1 }
    }

    private func assertStaleLoadingFailure(_ change: @escaping (Harness) throws -> Void) async throws {
        let first = Gate(), second = Gate(), h = try harness([first, second], loaded: false)
        var replacement: SavedGraph?
        h.controls.duringLoading = {
            try h.save { try change(h); h.run.detail = "Replacement during loading" }
            replacement = try h.savedGraph()
            throw Gate.Failure.expected
        }
        let operation = h.start(); await fulfillment(of: [first.entered], timeout: 3)
        first.release(); await operation.value
        assertJoined(first, identity: h.identity)
        XCTAssertGreaterThan(h.controls.loadingCalls, 0)
        XCTAssertEqual(try h.savedGraph(), try XCTUnwrap(replacement))
        try assertUnclaimed(h)
        // Restore a valid graph and retry at the same instant. A stale load
        // error must not install the ordinary one-minute failure backoff.
        let grant = ScheduledComputerGrant(selection: .init(app: h.app, identity: h.identity, observationMode: .accessibleText),
            taskID: h.task.id, ownerChatID: h.fixture.thread.id)
        try h.save { h.task.computerGrantData = try JSONEncoder().encode(grant); h.run.computerGrantRevision = grant.revision }
        h.controls.duringLoading = { throw Gate.Failure.expected }
        let retry = h.start(); await fulfillment(of: [second.entered], timeout: 3)
        second.release(); await retry.value
        assertJoined(second, identity: h.identity)
        XCTAssertEqual(h.queries.queryCount, 2, "A stale failure cannot suppress the fresh same-time retry")
        XCTAssertEqual(h.run.status, .queued)
        XCTAssertTrue(h.run.detail?.contains("Retrying in 1 min") == true)
        XCTAssertEqual(h.controls.begins, h.controls.ends)
    }

    func testFolderSuspensionRechecksSavedGraphBeforeLoadedQueueClaim() async throws {
        for fails in [false, true] {
            let signing = Gate(), folder = Gate(fails: fails)
            let access = ProjectProtectedFolderAccess(probe: { _ in }, projectProbe: { project in
                do { try folder.block() }
                catch { throw WorkspaceRootValidationError.accessFailed(project.path, EIO) }
            }, volumeInfo: { _ in nil })
            let h = try harness([signing], folderAccess: access)
            defer { folder.release() }
            try h.save {
                h.task.modeStorage = "agent"; h.task.requiresComputer = false; h.task.computerGrantData = nil
                h.run.modeStorage = "agent"; h.run.requiresComputer = false
                h.run.requiredComputerBundleIdentifier = nil; h.run.computerGrantRevision = nil
                h.fixture.thread.agentMode = true; h.fixture.thread.projectContextEnabled = true
                h.fixture.thread.projectPath = h.fixture.directory.path
            }
            let operation = h.start(); await fulfillment(of: [folder.entered], timeout: 3)
            XCTAssertTrue(h.controls.leaseHeld); XCTAssertEqual(h.queries.queryCount, 0)
            h.lane.controller.agentPersistenceWarning = "Replacement warning during folder preparation"
            try h.save { h.turn.prompt = "Replacement during folder preparation"; h.run.detail = "Replacement folder detail" }
            let replacement = try h.savedGraph()
            folder.release(); await operation.value; await access.waitForRequests()
            assertJoined(folder)
            XCTAssertEqual(h.lane.controller.agentPersistenceWarning, "Replacement warning during folder preparation",
                           "A stale folder success/error cannot overwrite newer warning state")
            XCTAssertEqual(try h.savedGraph(), replacement); try assertUnclaimed(h)
            XCTAssertEqual(h.controls.begins, h.controls.ends)
        }
    }

    func testLoadToSendValidationRejectsGrantChangeBeforeActualSend() async throws {
        let gate = Gate(), h = try harness([gate], loaded: false)
        var replacement: SavedGraph?
        h.controls.duringLoading = {
            // Selection is validated first. Publish synthetic metadata only
            // when the real load closure enters RuntimeCoordinator.load;
            // its already-loaded fast path avoids opening any weights.
            if h.controls.loadingCalls == 2 {
                h.lane.runtime.engine._installLoadedMetadataForTesting(h.model, tokensPerSecond: 1, simulatesLoadedContainer: true)
            }
        }
        h.controls.duringLoaded = {
            try h.save { h.task.computerGrantData = nil; h.run.detail = "Replacement before send" }
            replacement = try h.savedGraph()
        }
        let operation = h.start(); await fulfillment(of: [gate.entered], timeout: 3)
        gate.release(); await operation.value
        assertJoined(gate, identity: h.identity)
        XCTAssertEqual(h.controls.loadedCalls, 1, "Exercise the actual composer validation-to-send boundary")
        XCTAssertEqual(try h.savedGraph(), try XCTUnwrap(replacement)); try assertUnclaimed(h)
        XCTAssertEqual(h.controls.begins, h.controls.ends)
    }

    private func startBlockedActualLoad(_ h: Harness, signing: Gate, load: Gate,
                                        file: StaticString = #filePath, line: UInt = #line) async throws -> Task<Void, Never> {
        let operation = h.start()
        await fulfillment(of: [signing.entered], timeout: 3)
        signing.release()
        await fulfillment(of: [load.entered], timeout: 3)
        assertJoined(signing, identity: h.identity, file: file, line: line)
        let heartbeat = expectation(description: "MainActor responds during actual asynchronous runtime load")
        Task { @MainActor in heartbeat.fulfill() }
        await fulfillment(of: [heartbeat], timeout: 3)
        XCTAssertEqual(h.loads?.loadCount, 1, file: file, line: line)
        XCTAssertTrue(h.lane.runtime.runtimeOperationActive, "The actual runtime.load call is suspended", file: file, line: line)
        XCTAssertTrue(h.lane.runtime.runSupervisor.hasActiveRun, file: file, line: line)
        XCTAssertEqual(h.completedOperations, 0, file: file, line: line)
        XCTAssertEqual(h.lane.controller.pendingScheduledQueuePreparations, 1, file: file, line: line)
        XCTAssertTrue(h.controls.leaseHeld, file: file, line: line)
        XCTAssertEqual(load.snapshot.exits, 0, file: file, line: line)
        XCTAssertEqual(load.snapshot.mainThreadEntries, 0, file: file, line: line)
        XCTAssertEqual(load.snapshot.fallbackTimeouts, 0, file: file, line: line)
        try assertUnclaimed(h, file: file, line: line)
        return operation
    }

    private func assertActualAsyncLoadStale(_ change: (Harness) throws -> Void,
                                           file: StaticString = #filePath, line: UInt = #line) async throws {
        for fails in [false, true] {
            let signing = Gate(), retrySigning = Gate(), load = Gate(fails: fails)
            let h = try harness([signing, retrySigning], loaded: false, loadGates: [load])
            let operation = try await startBlockedActualLoad(h, signing: signing, load: load, file: file, line: line)
            try change(h)
            h.lane.controller.agentPersistenceWarning = "Replacement warning during actual load"
            let replacement = try h.savedGraph()
            load.release(); await operation.value; await h.coordinator.waitForPreparation()
            assertJoined(load, file: file, line: line)
            XCTAssertEqual(try h.savedGraph(), replacement, "Stale load success/error cannot fail, retry or claim the occurrence", file: file, line: line)
            XCTAssertEqual(h.lane.controller.agentPersistenceWarning, "Replacement warning during actual load", file: file, line: line)
            XCTAssertEqual(h.lane.runtime.engine.loadedModel, fails ? nil : h.model, file: file, line: line)
            XCTAssertFalse(h.lane.runtime.runtimeOperationActive, file: file, line: line)
            XCTAssertFalse(h.lane.runtime.runSupervisor.hasActiveRun, file: file, line: line)
            XCTAssertEqual(h.lane.controller.pendingScheduledQueuePreparations, 0, file: file, line: line)
            XCTAssertEqual(h.controls.begins, h.controls.ends, file: file, line: line)
            XCTAssertNil(h.coordinator.lastError, file: file, line: line)
            try assertUnclaimed(h, file: file, line: line)

            // A fresh same-time attempt must enter signing immediately. Refuse
            // its ordinary loading validation so it records attempt one, which
            // independently proves the stale asynchronous error spent no retry.
            try await h.lane.runtime.unload()
            h.fixture.controls.model = h.model
            let grant = ScheduledComputerGrant(selection: .init(app: h.app, identity: h.identity, observationMode: .accessibleText),
                taskID: h.task.id, ownerChatID: h.fixture.thread.id)
            try h.save { h.task.computerGrantData = try JSONEncoder().encode(grant); h.run.computerGrantRevision = grant.revision }
            h.controls.duringLoading = { throw Gate.Failure.expected }
            let retry = h.start(); await fulfillment(of: [retrySigning.entered], timeout: 3)
            retrySigning.release(); await retry.value
            assertJoined(retrySigning, identity: h.identity, file: file, line: line)
            XCTAssertEqual(h.queries.queryCount, 2, file: file, line: line)
            XCTAssertEqual(h.loads?.loadCount, 1, file: file, line: line)
            XCTAssertEqual(h.run.status, .queued, file: file, line: line)
            XCTAssertTrue(h.run.detail?.contains("Retrying in 1 min") == true, file: file, line: line)
            try assertUnclaimed(h, file: file, line: line)
        }
    }

    func testActualAsyncLoadGrantAndRouteChangesRejectSuccessAndErrorWithoutSpendingRetry() async throws {
        try await assertActualAsyncLoadStale { h in try h.save { h.task.computerGrantData = nil } }
        try await assertActualAsyncLoadStale { h in h.controls.routeRevision += 1 }
    }

    func testActualAsyncLoadChecksFullSelectedAndLoadedMetadataBeforeSend() async throws {
        try await assertActualAsyncLoadStale { h in
            let changed = self.changedModel(h)
            XCTAssertEqual(changed.id, h.model.id); XCTAssertNotEqual(changed, h.model)
            h.fixture.controls.model = changed
        }
        let signing = Gate(), load = Gate(), h = try harness([signing], loaded: false, loadGates: [load])
        var replacement: SavedGraph?
        h.controls.duringLoaded = {
            let changed = self.changedModel(h)
            XCTAssertEqual(changed.id, h.model.id); XCTAssertNotEqual(changed, h.model)
            h.lane.runtime.engine._installLoadedMetadataForTesting(changed, tokensPerSecond: 1, simulatesLoadedContainer: true)
            h.lane.controller.agentPersistenceWarning = "Replacement metadata warning before send"
            replacement = try h.savedGraph()
        }
        let operation = try await startBlockedActualLoad(h, signing: signing, load: load)
        load.release(); await operation.value; await h.coordinator.waitForPreparation()
        assertJoined(load)
        XCTAssertEqual(h.controls.loadedCalls, 1, "The actual asynchronous load returned into composer validation")
        XCTAssertEqual(try h.savedGraph(), try XCTUnwrap(replacement))
        XCTAssertEqual(h.lane.controller.agentPersistenceWarning, "Replacement metadata warning before send")
        XCTAssertEqual(h.lane.runtime.engine.loadedModel?.id, h.model.id)
        XCTAssertNotEqual(h.lane.runtime.engine.loadedModel, h.model)
        XCTAssertEqual(h.controls.begins, h.controls.ends); try assertUnclaimed(h)
    }

    private func assertActualAsyncLoadJoin(controllerStop: Bool,
                                          file: StaticString = #filePath, line: UInt = #line) async throws {
        for fails in [false, true] {
            let signing = Gate(), load = Gate(fails: fails)
            let h = try harness([signing], loaded: false, loadGates: [load])
            let operation = try await startBlockedActualLoad(h, signing: signing, load: load, file: file, line: line)
            let replacement = try h.savedGraph()
            XCTAssertNil(h.lane.controller.activeHandle, "The supervisor owns a load, not a controller generation", file: file, line: line)
            if !controllerStop { h.coordinator.suspendAdmission() }
            let entered = expectation(description: "Actual asynchronous load cancellation join entered")
            h.joins.append(Task { @MainActor in
                entered.fulfill()
                if controllerStop { await h.lane.controller.stopAndWait(using: h.lane.runtime) }
                else { await h.coordinator.waitForPreparation() }
                h.joinReturned = true
            })
            await fulfillment(of: [entered], timeout: 3); await Task.yield()
            XCTAssertFalse(h.joinReturned, file: file, line: line)
            XCTAssertEqual(load.snapshot.exits, 0, file: file, line: line)
            XCTAssertTrue(h.lane.runtime.runtimeOperationActive, file: file, line: line)
            XCTAssertEqual(h.lane.controller.pendingScheduledQueuePreparations, 1, file: file, line: line)
            load.release(); await operation.value; await h.joins[0].value
            await h.coordinator.waitForPreparation()
            if !controllerStop { h.coordinator.resumeAdmission() }
            assertJoined(load, file: file, line: line)
            XCTAssertTrue(h.joinReturned, file: file, line: line)
            XCTAssertEqual(try h.savedGraph(), replacement, file: file, line: line)
            XCTAssertFalse(h.lane.runtime.runtimeOperationActive, file: file, line: line)
            XCTAssertFalse(h.lane.runtime.runSupervisor.hasActiveRun, file: file, line: line)
            XCTAssertEqual(h.lane.controller.pendingScheduledQueuePreparations, 0, file: file, line: line)
            XCTAssertEqual(h.controls.begins, h.controls.ends, file: file, line: line)
            try assertUnclaimed(h, file: file, line: line)
        }
    }

    func testControllerStopJoinsActualAsyncLoadUntilExplicitRelease() async throws {
        try await assertActualAsyncLoadJoin(controllerStop: true)
    }

    func testSchedulerSuspensionJoinsActualAsyncLoadUntilExplicitRelease() async throws {
        try await assertActualAsyncLoadJoin(controllerStop: false)
    }
}
