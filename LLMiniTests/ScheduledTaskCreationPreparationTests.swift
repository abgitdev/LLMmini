import Foundation
import os
import SwiftData
import XCTest
@testable import LLMini

/// Immutable signing work is deliberately blocked while the actual disk-backed
/// schedule, owner and UI-request bindings change on MainActor.
@MainActor
final class ScheduledTaskCreationPreparationTests: XCTestCase {
    private final class Gate: @unchecked Sendable {
        enum Failure: Error { case expected, unexpectedQuery }
        let entered = XCTestExpectation(description: "Creation identity query entered")
        private let lock = NSLock()
        private let semaphore = DispatchSemaphore(value: 0)
        private var counts = (entries: 0, exits: 0, timeouts: 0, main: 0)
        let fails: Bool
        init(fails: Bool = false) { self.fails = fails }
        var snapshot: (entries: Int, exits: Int, timeouts: Int, main: Int) { lock.withLock { counts } }
        func release() { semaphore.signal() }
        func query(_ identity: ScheduledAppCodeIdentity) throws {
            lock.withLock { counts.entries += 1; if Thread.isMainThread { counts.main += 1 } }
            entered.fulfill()
            defer { lock.withLock { counts.exits += 1 } }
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
        let fixture: ScheduledTaskFixture
        let coordinator: ScheduledTaskCoordinator
        let lane: ScheduledTaskCoordinator.Lane
        let permissions = Permissions()
        let selection: ScheduledComputerSelection
        var draftCurrent = true
        private let gates: [Gate]
        private var operations: [(cancel: () -> Void, join: () async -> Void)] = []
        private var closed = false

        init(gates: [Gate], unavailableRoute: Bool = false) throws {
            self.gates = gates
            let f = try ScheduledTaskFixture()
            fixture = f
            let app = ComputerAppChoice(bundleIdentifier: "fixture.schedule.create", applicationName: "Creation fixture")
            selection = .init(app: app, identity: .init(applicationPath: f.directory.appendingPathComponent("Creation.app").path,
                bundleIdentifier: app.bundleIdentifier, signingIdentifier: app.bundleIdentifier,
                teamIdentifier: "FIXTURE", codeHash: Data([7, 3, 1])), observationMode: .visual)
            let apps = ComputerAppCoordinator(permissions: permissions, appCatalog: { [app] })
            let engine = LLMEngine()
            lane = .init(runtime: RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor(), computerApps: apps),
                         controller: ChatController(persistence: f.store.persistence))
            f.controls.lane = lane
            f.controls.model = Self.model(f, vision: true)
            let index = OSAllocatedUnfairLock(initialState: 0)
            // The worker captures only immutable identities and lock-protected
            // test gates; no SwiftData graph enters this closure.
            coordinator = ScheduledTaskCoordinator(store: f.store, environment: .init(
                lane: { _ in f.controls.lane }, model: { _ in f.controls.model },
                modelForChoice: { choice in f.controls.availableModels.first { $0.id == choice.modelIdentifier } },
                routeStamp: { _ in if unavailableRoute { throw ScheduledTaskError.unavailableModel }; return nil },
                validateComputerIdentity: { identity in
                    let i = index.withLock { next in let i = next; next += 1; return i }
                    guard gates.indices.contains(i) else { throw Gate.Failure.unexpectedQuery }
                    try gates[i].query(identity)
                }), calendar: f.calendar, defaults: MemoryOnlyTestDefaults(), managesPower: false, clock: { f.controls.now })
        }

        static func model(_ f: ScheduledTaskFixture, vision: Bool) -> DiscoveredModel {
            .init(inspection: .init(canonicalURL: f.directory.appendingPathComponent("SameCreationModel"),
                format: .mlxSafetensors, architecture: "qwen3_5", kind: .llm,
                capabilities: .init(visionInput: vision ? .declared : .unknown, toolCalling: .declared),
                weightLayout: .single("model.safetensors"), sizeBytes: 1, incompatibilities: [],
                preOpensThinking: false, directEntryCount: 1, isModelPackage: true))
        }

        func draft(callID: UUID? = nil, title: String = "Create task") -> ScheduledTaskDraft {
            .init(title: title, instructions: "Inspect the allowed application", firstRunAt: fixture.at(13, 17, 0),
                recurrence: .daily, destination: .thisChat, creationCallID: callID,
                mode: .computer, computerSelection: selection)
        }

        func start(_ draft: ScheduledTaskDraft? = nil) -> Task<Result<UUID, Error>, Never> {
            let draft = draft ?? self.draft()
            let operation = Task { @MainActor in
                do {
                    let task = try await coordinator.create(draft, origin: .user, in: fixture.thread, isCurrent: { self.draftCurrent })
                    return Result<UUID, Error>.success(task.id)
                } catch { return .failure(error) }
            }
            track(operation)
            return operation
        }

        func track<Value: Sendable>(_ operation: Task<Value, Never>) {
            operations.append((cancel: { operation.cancel() }, join: { _ = await operation.value }))
        }

        func savedTaskCount() throws -> Int { try fixture.saved { try $0.fetchCount(FetchDescriptor<ScheduledTask>()) } }
        func close(releasing: Bool = false) async throws {
            guard !closed else { return }
            if releasing { for gate in gates { gate.release() } }
            for operation in operations { operation.cancel() }
            for operation in operations { await operation.join() }
            operations.removeAll()
            await coordinator.waitForPreparation()
            await lane.controller.stopAndWait(using: lane.runtime)
            await lane.runtime.computerApps.shutdown()
            await lane.runtime.engine.unload()
            try fixture.store.shutdown()
            closed = true
        }
    }

    private func harness(gates: [Gate], unavailableRoute: Bool = false) throws -> Harness {
        let h = try Harness(gates: gates, unavailableRoute: unavailableRoute)
        addTeardownBlock { @MainActor in try await h.close(releasing: true) }
        return h
    }

    private func joined(_ gate: Gate, file: StaticString = #filePath, line: UInt = #line) {
        let s = gate.snapshot
        XCTAssertEqual(s.entries, 1, file: file, line: line)
        XCTAssertEqual(s.exits, 1, file: file, line: line)
        XCTAssertEqual(s.timeouts, 0, "Every query must be explicitly released and joined", file: file, line: line)
        XCTAssertEqual(s.main, 0, "Signing must not enter MainActor", file: file, line: line)
    }
    private func rejected(_ result: Result<UUID, Error>, cancellation: Bool = true,
                          file: StaticString = #filePath, line: UInt = #line) {
        switch result {
        case .success: XCTFail("A stale creation must not be saved", file: file, line: line)
        case .failure(let error): if cancellation { XCTAssertTrue(error is CancellationError, "\(error)", file: file, line: line) }
        }
    }
    private func empty(_ h: Harness, file: StaticString = #filePath, line: UInt = #line) throws {
        XCTAssertTrue(h.coordinator.tasks.isEmpty, file: file, line: line)
        XCTAssertEqual(try h.savedTaskCount(), 0, file: file, line: line)
    }

    func testBlockedCreationRemainsResponsiveAndSavesExactTaskOnlyGrant() async throws {
        let gate = Gate(), h = try harness(gates: [gate]), draft = h.draft()
        let operation = h.start(draft)
        await fulfillment(of: [gate.entered], timeout: 3)
        let heartbeat = expectation(description: "MainActor responds while creation signing is blocked")
        Task { @MainActor in heartbeat.fulfill(); gate.release() }
        await fulfillment(of: [heartbeat], timeout: 3)
        let taskID = try await operation.value.get()
        let task = try XCTUnwrap(h.coordinator.tasks.first { $0.id == taskID })
        joined(gate)
        XCTAssertEqual(task.title, draft.title)
        XCTAssertEqual(task.instructions, draft.instructions)
        let grant = try XCTUnwrap(ScheduledComputerGrant.decode(task.computerGrantData))
        XCTAssertEqual(grant.taskID, task.id)
        XCTAssertEqual(grant.ownerChatID, h.fixture.thread.id)
        XCTAssertEqual(grant.identity, h.selection.identity)
        XCTAssertNil(h.lane.runtime.computerApps.access(for: h.fixture.thread.runtimeDescriptor))
        XCTAssertEqual(try h.savedTaskCount(), 1)
        try await h.close()
    }

    func testBlockedCreationErrorRemainsResponsiveAndCannotInsert() async throws {
        let gate = Gate(fails: true), h = try harness(gates: [gate])
        let operation = h.start()
        await fulfillment(of: [gate.entered], timeout: 3)
        let heartbeat = expectation(description: "MainActor responds before failing signing returns")
        Task { @MainActor in heartbeat.fulfill(); gate.release() }
        await fulfillment(of: [heartbeat], timeout: 3)
        let result = await operation.value
        rejected(result, cancellation: false)
        if case .failure(let error) = result { XCTAssertTrue(error is Gate.Failure) }
        joined(gate); try empty(h); try await h.close()
    }

    func testCancelledCreationWaitsForWorkerAndCannotInsert() async throws {
        let gate = Gate(), h = try harness(gates: [gate]), operation = h.start()
        await fulfillment(of: [gate.entered], timeout: 3)
        operation.cancel()
        let returned = expectation(description: "Cancelled save cannot abandon its worker"); returned.isInverted = true
        let observer = Task { @MainActor in _ = await operation.value; returned.fulfill() }
        await fulfillment(of: [returned], timeout: 0.1)
        XCTAssertEqual(gate.snapshot.exits, 0)
        gate.release(); rejected(await operation.value); await observer.value
        joined(gate); try empty(h); try await h.close()
    }

    func testChangedDraftRejectsSuccessfulIdentity() async throws {
        let gate = Gate(), h = try harness(gates: [gate]), operation = h.start()
        await fulfillment(of: [gate.entered], timeout: 3)
        h.draftCurrent = false
        gate.release(); rejected(await operation.value)
        joined(gate); try empty(h); try await h.close()
    }

    func testChangedDraftSuppressesOldIdentityError() async throws {
        let gate = Gate(fails: true), h = try harness(gates: [gate]), operation = h.start()
        await fulfillment(of: [gate.entered], timeout: 3)
        h.draftCurrent = false
        gate.release(); rejected(await operation.value)
        joined(gate); try empty(h); try await h.close()
    }

    func testActualChatErasureCannotBeResurrectedByCreation() async throws {
        let gate = Gate(), h = try harness(gates: [gate]), operation = h.start()
        await fulfillment(of: [gate.entered], timeout: 3)
        do {
            let outcome = try await h.fixture.store.deletePermanently([h.fixture.thread])
            XCTAssertEqual(outcome, .erased)
        }
        catch { XCTFail("Actual erasure failed: \(error)") }
        gate.release(); rejected(await operation.value)
        joined(gate); try empty(h)
        XCTAssertEqual(try h.fixture.saved { try $0.fetchCount(FetchDescriptor<ChatThread>()) }, 0)
        try await h.close()
    }

    func testOwnerModelRebindCannotSavePreparedDraft() async throws {
        let gate = Gate(), h = try harness(gates: [gate]), operation = h.start()
        await fulfillment(of: [gate.entered], timeout: 3)
        do {
            try h.fixture.store.saveModelChoice(ChatModelChoice(model: h.fixture.syntheticModel(named: "New owner model"), use: .single), for: h.fixture.thread, commit: {})
        } catch { XCTFail("Saved rebind failed: \(error)") }
        gate.release(); rejected(await operation.value)
        joined(gate); try empty(h); try await h.close()
    }

    func testSamePathModelLosingVisionCannotSavePreparedVisualDraft() async throws {
        let gate = Gate(), h = try harness(gates: [gate]), operation = h.start()
        await fulfillment(of: [gate.entered], timeout: 3)
        let old = h.fixture.controls.model
        h.fixture.controls.model = Harness.model(h.fixture, vision: false)
        XCTAssertEqual(old?.id, h.fixture.controls.model?.id)
        gate.release(); rejected(await operation.value)
        joined(gate); try empty(h); try await h.close()
    }

    func testPermissionLossCannotSavePreparedDraft() async throws {
        let gate = Gate(), h = try harness(gates: [gate]), operation = h.start()
        await fulfillment(of: [gate.entered], timeout: 3)
        h.permissions.ready = false
        gate.release(); rejected(await operation.value)
        joined(gate); try empty(h); try await h.close()
    }

    func testChangedOwnerRuntimeCannotSavePreparedDraft() async throws {
        let gate = Gate(), h = try harness(gates: [gate]), operation = h.start()
        await fulfillment(of: [gate.entered], timeout: 3)
        do { try h.fixture.store.updateChatSettings(h.fixture.thread, operation: "change creation owner") { $0.workspaceAccessMode = .fullAccessInFolder } }
        catch { XCTFail("Saved owner change failed: \(error)") }
        gate.release(); rejected(await operation.value)
        joined(gate); try empty(h); try await h.close()
    }

    func testNewerCreationSupersedesOlderAndCallReplayIsExactlyOnce() async throws {
        let oldGate = Gate(), newGate = Gate(), h = try harness(gates: [oldGate, newGate]), callID = UUID()
        let old = h.start(h.draft(callID: callID, title: "Old draft"))
        await fulfillment(of: [oldGate.entered], timeout: 3)
        let newer = h.start(h.draft(callID: callID, title: "Current draft"))
        await fulfillment(of: [newGate.entered], timeout: 3)
        newGate.release()
        let newResult = await newer.value
        oldGate.release(); rejected(await old.value)
        joined(oldGate); joined(newGate)
        let savedID = try newResult.get()
        let saved = try XCTUnwrap(h.coordinator.tasks.first { $0.id == savedID })
        XCTAssertEqual(saved.title, "Current draft")
        let replay = try await h.coordinator.create(h.draft(callID: callID), origin: .user, in: h.fixture.thread)
        XCTAssertEqual(replay.id, saved.id)
        XCTAssertEqual(try h.savedTaskCount(), 1)
        try await h.close()
    }

    func testAdmissionSuspensionJoinsAndInvalidatesCreationBeforeResume() async throws {
        let gate = Gate(), h = try harness(gates: [gate]), operation = h.start()
        await fulfillment(of: [gate.entered], timeout: 3)
        h.coordinator.suspendAdmission()
        h.coordinator.resumeAdmission()
        let returned = expectation(description: "Scheduler waits for creation preparation"); returned.isInverted = true
        let waiter = Task { @MainActor in await h.coordinator.waitForPreparation(); returned.fulfill() }
        await fulfillment(of: [returned], timeout: 0.1)
        gate.release(); rejected(await operation.value); await waiter.value
        joined(gate); try empty(h); try await h.close()
    }

    func testExpiredToolOwnerCannotPreflightOrSaveAnOrdinaryDraft() async throws {
        let h = try harness(gates: [])
        let service = try h.coordinator.toolService(for: h.fixture.thread, isCurrent: { h.draftCurrent })
        let draft = ScheduledTaskDraft(title: "Tool draft", instructions: "Reply later", firstRunAt: h.fixture.at(13, 17, 0),
            recurrence: .once, destination: .thisChat, mode: .chat)
        // Prove this service and draft are valid while its exact owner is live.
        try await service.preflight(draft)
        h.draftCurrent = false
        do { try await service.preflight(draft); XCTFail("Expired tool owner preflight succeeded") }
        catch { XCTAssertTrue(error is CancellationError) }
        do { _ = try await service.schedule(draft); XCTFail("Expired tool owner saved a draft") }
        catch { XCTAssertTrue(error is CancellationError) }
        try empty(h); try await h.close()
    }

    func testToolOwnerExpiryWhileSigningSuppressesPreflightResult() async throws {
        let gate = Gate(), h = try harness(gates: [gate])
        let service = try h.coordinator.toolService(for: h.fixture.thread, isCurrent: { h.draftCurrent })
        let draft = h.draft()
        let operation = Task { @MainActor in
            do { try await service.preflight(draft); return Result<Void, Error>.success(()) }
            catch { return .failure(error) }
        }
        h.track(operation)
        await fulfillment(of: [gate.entered], timeout: 3)
        h.draftCurrent = false
        gate.release()
        switch await operation.value {
        case .success: XCTFail("Expired tool owner published its prepared result")
        case .failure(let error): XCTAssertTrue(error is CancellationError)
        }
        joined(gate); try empty(h); try await h.close()
    }


    func testUnavailableOwnerRouteDoesNotBlockAnOtherwiseValidCreation() async throws {
        let gate = Gate(), h = try harness(gates: [gate], unavailableRoute: true), operation = h.start()
        await fulfillment(of: [gate.entered], timeout: 3)
        gate.release()
        let result = await operation.value
        joined(gate)
        _ = try result.get()
        XCTAssertEqual(try h.savedTaskCount(), 1)
        try await h.close()
    }


    func testExplicitDraftAccessDoesNotInheritUnavailableOwnerFolderFailure() async throws {
        let gate = Gate(), h = try harness(gates: [gate])
        let oldFolder = h.fixture.directory.appendingPathComponent("RemovedOwnerProject", isDirectory: true)
        try FileManager.default.createDirectory(at: oldFolder, withIntermediateDirectories: true)
        try h.fixture.store.authorizeProjectRoot(WorkspaceRootValidator.validatedSelectedDirectory(oldFolder),
            for: h.fixture.thread, projectAccessMode: .allowFileEdits, workspaceAccessMode: .fullAccessInFolder)
        try FileManager.default.removeItem(at: oldFolder)
        var draft = h.draft()
        draft.accessConfigurationData = try JSONEncoder().encode(ScheduledTaskAccessConfiguration.make(
            url: nil, mode: .chatOnly, workspaceAccess: .askEveryTime, agent: false, context: false))
        let operation = h.start(draft)
        await fulfillment(of: [gate.entered], timeout: 3)
        gate.release()
        let result = await operation.value
        joined(gate)
        let taskID = try result.get()
        let saved = try XCTUnwrap(h.coordinator.tasks.first { $0.id == taskID })
        let configuration = try XCTUnwrap(ScheduledTaskAccessConfiguration.decode(saved.accessConfigurationData))
        XCTAssertNil(configuration.projectPath)
        XCTAssertFalse(configuration.agentEnabled)
        XCTAssertEqual(try h.savedTaskCount(), 1)
        XCTAssertEqual(h.fixture.thread.projectPath, oldFolder.path)
        try await h.close()
    }

}
