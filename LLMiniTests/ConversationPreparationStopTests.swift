import Foundation
import os
import SwiftData
import XCTest
@testable import LLMini

@MainActor
final class ConversationPreparationStopTests: XCTestCase {
    private final class Gate: @unchecked Sendable {
        enum Failure: Error { case expected, unexpectedQuery }
        let entered = XCTestExpectation(description: "UI Stop preparation query entered")
        private let semaphore = DispatchSemaphore(value: 0)
        private let lock = NSLock()
        private var counts = (entries: 0, exits: 0, main: 0, timeouts: 0)
        let fails: Bool
        init(fails: Bool = false) { self.fails = fails }
        var snapshot: (entries: Int, exits: Int, main: Int, timeouts: Int) { lock.withLock { counts } }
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
        func currentState() -> ComputerPermissionState { .init(screenCapture: true, accessibility: true) }
        func requestScreenCapture() -> Bool { true }
        func requestAccessibility() -> Bool { true }
    }

    @MainActor private final class Harness {
        let f: ScheduledTaskFixture
        let controller: ChatController
        let runtime: RuntimeCoordinator
        let gates: [Gate]
        let turn: QueuedTurn
        let occurrence: ScheduledTaskRun
        var operations: [Task<Bool, Never>] = []
        var drains: [Task<Void, Never>] = []
        var drainReturned = false
        var closed = false

        init(_ gates: [Gate]) throws {
            self.gates = gates
            let f = try ScheduledTaskFixture(); self.f = f
            let model = f.syntheticModel(named: "UI preparation Stop")
            let engine = LLMEngine()
            engine._installLoadedMetadataForTesting(model, tokensPerSecond: 1, simulatesLoadedContainer: true)
            engine._installMLXFullHistoryTestingRuntime { _, _, _ in AsyncThrowingStream { $0.finish() } }
            let app = ComputerAppChoice(bundleIdentifier: "fixture.ui.stop", applicationName: "UI Stop fixture")
            let apps = ComputerAppCoordinator(permissions: Permissions(), appCatalog: { [app] })
            runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor(), computerApps: apps)
            let index = OSAllocatedUnfairLock(initialState: 0), controls = f.controls
            controller = ChatController(persistence: f.store.persistence, scheduledAdmissionClock: { controls.now },
                scheduledQueueIdentityQuery: { identity in
                    let i = index.withLock { index in let i = index; index += 1; return i }
                    guard gates.indices.contains(i) else { throw Gate.Failure.unexpectedQuery }
                    try gates[i].query(identity)
                })
            let task = ScheduledTask(title: "UI Stop fixture", instructions: "Inspect the allowed app", firstRunAt: f.at(13,17,0),
                recurrence: .once, destination: .thisChat, origin: .user, requiresComputer: true,
                requiredComputerBundleIdentifier: app.bundleIdentifier, mode: .computer)
            turn = QueuedTurn(prompt: "Inspect tomorrow in the allowed app", scheduledFor: f.at(13,17,0), thread: f.thread)
            occurrence = ScheduledTaskRun(scheduledFor: f.at(13,17,0), status: .queued, targetThreadID: f.thread.id, queuedTurnID: turn.id)
            let identity = ScheduledAppCodeIdentity(applicationPath: f.directory.appendingPathComponent("UIStop.app").path,
                bundleIdentifier: app.bundleIdentifier, signingIdentifier: app.bundleIdentifier,
                teamIdentifier: "FIXTURE", codeHash: Data([8, 3]))
            let grant = ScheduledComputerGrant(selection: .init(app: app, identity: identity, observationMode: .accessibleText),
                taskID: task.id, ownerChatID: f.thread.id)
            let session = try f.store.persistence.session(for: f.thread.modelContext, operation: "seed UI Stop preparation")
            try session.insert(task); try session.insert(turn); try session.insert(occurrence)
            try session.mutate([task, occurrence, f.thread]) {
                task.thread = f.thread; task.computerGrantData = try JSONEncoder().encode(grant); task.state = .finished
                occurrence.task = task; occurrence.modeStorage = "computer"; occurrence.requiresComputer = true
                occurrence.computerGrantRevision = grant.revision; occurrence.requiredComputerBundleIdentifier = app.bundleIdentifier
                f.thread.agentMode = false; f.thread.projectContextEnabled = false
            }
            try session.save(operation: "seed UI Stop preparation")
        }
        func start() -> Task<Bool, Never> {
            let task = Task { @MainActor in
                await controller.processNextQueuedTurnWithProjectAccess(in: f.thread, runtime: runtime,
                    now: f.at(14,0,1), expectedTurnID: turn.id)
            }
            operations.append(task); return task
        }
        func action() -> ConversationStopAction { .init(controller: controller, thread: f.thread, runtime: runtime) }
        func close() async throws {
            guard !closed else { return }
            for gate in gates { gate.release() }
            for operation in operations { operation.cancel() }
            for operation in operations { _ = await operation.value }
            for drain in drains { await drain.value }
            await controller.stopAndWait(using: runtime)
            await runtime.computerApps.shutdown(); await runtime.engine.unload()
            try f.store.shutdown(); closed = true
        }
    }

    private func harness(_ gates: [Gate]) throws -> Harness {
        let h = try Harness(gates)
        addTeardownBlock { @MainActor in try await h.close() }
        return h
    }
    private func joined(_ gate: Gate, file: StaticString = #filePath, line: UInt = #line) {
        let counts = gate.snapshot
        XCTAssertEqual(counts.entries, 1, file: file, line: line)
        XCTAssertEqual(counts.exits, 1, file: file, line: line)
        XCTAssertEqual(counts.main, 0, file: file, line: line)
        XCTAssertEqual(counts.timeouts, 0, "The test must explicitly release and join", file: file, line: line)
    }
    private func unclaimed(_ h: Harness, file: StaticString = #filePath, line: UInt = #line) throws {
        XCTAssertNil(h.turn.admittedRunID, file: file, line: line)
        XCTAssertNil(h.occurrence.executionDate, file: file, line: line)
        XCTAssertTrue(h.f.thread.messages.isEmpty, file: file, line: line)
        XCTAssertEqual(h.runtime.engine._generationStreamStartCountForTesting, 0, file: file, line: line)
        let saved = try h.f.saved { context in
            (try context.fetch(FetchDescriptor<QueuedTurn>()).map(\.admittedRunID),
             try context.fetch(FetchDescriptor<ScheduledTaskRun>()).map(\.executionDate))
        }
        XCTAssertTrue(saved.0.allSatisfy { $0 == nil }, file: file, line: line)
        XCTAssertTrue(saved.1.allSatisfy { $0 == nil }, file: file, line: line)
    }

    private func actualUIStop(fails: Bool) async throws {
        let gate = Gate(fails: fails), h = try harness([gate]), operation = h.start()
        await fulfillment(of: [gate.entered], timeout: 3)
        XCTAssertNil(h.controller.activeHandle)
        XCTAssertTrue(h.controller.presentationIsPreparing(thread: h.f.thread, using: h.runtime))
        let action = h.action()
        XCTAssertTrue(action(), "The exact action used by both actual ConversationView Stop controls")
        XCTAssertFalse(action(), "A consumed rendered action cannot revoke another attempt")
        XCTAssertFalse(h.controller.presentationIsPreparing(thread: h.f.thread, using: h.runtime))
        XCTAssertEqual(h.controller.pendingScheduledQueuePreparations, 1)
        XCTAssertEqual(gate.snapshot.exits, 0)
        h.controller.agentPersistenceWarning = "newer UI warning"
        h.drains.append(Task { @MainActor in await h.controller.waitForResumePreparation(); h.drainReturned = true })
        await Task.yield(); XCTAssertFalse(h.drainReturned)
        gate.release(); let started = await operation.value; await h.drains[0].value
        XCTAssertFalse(started); XCTAssertTrue(h.drainReturned)
        XCTAssertEqual(h.controller.pendingScheduledQueuePreparations, 0)
        XCTAssertEqual(h.controller.agentPersistenceWarning, "newer UI warning")
        joined(gate); try unclaimed(h)
    }
    func testActualUIStopRevokesBlockedSuccessBeforeRunHandleAndDrainJoins() async throws { try await actualUIStop(fails: false) }
    func testActualUIStopRevokesBlockedErrorWithoutOverwritingNewWarningAndDrainJoins() async throws { try await actualUIStop(fails: true) }

    func testActionRenderedWithoutTokenCannotStopLaterPreparation() async throws {
        let gate = Gate(), h = try harness([gate]), idleAction = h.action(), operation = h.start()
        await fulfillment(of: [gate.entered], timeout: 3)
        XCTAssertFalse(idleAction())
        XCTAssertTrue(h.controller.presentationIsPreparing(thread: h.f.thread, using: h.runtime))
        XCTAssertTrue(h.action()())
        gate.release(); let started = await operation.value
        XCTAssertFalse(started); joined(gate); try unclaimed(h)
    }

    private func supersession(fails: Bool) async throws {
        let first = Gate(fails: fails), second = Gate(), h = try harness([first, second])
        let oldOperation = h.start()
        await fulfillment(of: [first.entered], timeout: 3)
        let oldAction = h.action(), oldToken = try XCTUnwrap(h.controller.presentationRunControlToken(for: h.f.thread, using: h.runtime))
        let newOperation = h.start()
        await fulfillment(of: [second.entered], timeout: 3)
        let newToken = try XCTUnwrap(h.controller.presentationRunControlToken(for: h.f.thread, using: h.runtime))
        XCTAssertNotEqual(oldToken, newToken); XCTAssertFalse(oldAction())
        first.release(); let oldStarted = await oldOperation.value
        XCTAssertFalse(oldStarted); joined(first)
        XCTAssertEqual(h.controller.presentationRunControlToken(for: h.f.thread, using: h.runtime), newToken,
            "The old defer cannot clear replacement presentation ownership")
        XCTAssertEqual(h.controller.pendingScheduledQueuePreparations, 1)
        XCTAssertTrue(h.action()())
        second.release(); let newStarted = await newOperation.value
        XCTAssertFalse(newStarted); joined(second); try unclaimed(h)
    }
    func testStaleRenderedStopCannotCancelReplacementBlockedSuccess() async throws { try await supersession(fails: false) }
    func testStaleRenderedStopCannotCancelReplacementBlockedError() async throws { try await supersession(fails: true) }

    func testPreparationTokenRejectsOtherChatControllerRuntimeAndNilWithoutRevokingOwner() async throws {
        let gate = Gate(), h = try harness([gate]), operation = h.start()
        await fulfillment(of: [gate.entered], timeout: 3)
        let token = try XCTUnwrap(h.controller.presentationRunControlToken(for: h.f.thread, using: h.runtime))
        let other = try harness([])
        XCTAssertFalse(h.controller.stop(thread: other.f.thread, expectedToken: token, using: h.runtime))
        XCTAssertFalse(h.controller.stop(thread: h.f.thread, expectedToken: token, using: other.runtime))
        XCTAssertFalse(other.controller.stop(thread: h.f.thread, expectedToken: token, using: h.runtime))
        XCTAssertFalse(h.controller.stop(thread: h.f.thread, expectedToken: nil, using: h.runtime))
        XCTAssertEqual(h.controller.presentationRunControlToken(for: h.f.thread, using: h.runtime), token)
        XCTAssertTrue(h.action()())
        gate.release(); let started = await operation.value
        XCTAssertFalse(started); joined(gate); try unclaimed(h)
    }

    func testScopedStopLeavesAnotherChatsPreparationOwned() async throws {
        let gate = Gate(), h = try harness([gate]), operation = h.start()
        await fulfillment(of: [gate.entered], timeout: 3)
        let otherThread = try h.f.store.createThread(mode: .local)
        let otherIdentity = otherThread.runtimeDescriptor.identity, request = UUID()
        h.controller.resumePreparationRequests[otherIdentity] = request
        h.controller.beginRunControlPreparation(thread: otherThread, runtime: h.runtime, request: request, kind: .resume)
        let otherToken = try XCTUnwrap(h.controller.presentationRunControlToken(for: otherThread, using: h.runtime))
        XCTAssertTrue(h.action()())
        XCTAssertEqual(h.controller.resumePreparationRequests[otherIdentity], request)
        XCTAssertEqual(h.controller.presentationRunControlToken(for: otherThread, using: h.runtime), otherToken)
        XCTAssertTrue(h.controller.stop(thread: otherThread, expectedToken: otherToken, using: h.runtime))
        gate.release(); let started = await operation.value
        XCTAssertFalse(started); joined(gate); try unclaimed(h)
    }

    func testPreparationRenderedStopCannotStopAnUnrelatedActiveRun() async throws {
        let gate = Gate(), h = try harness([gate]), operation = h.start()
        await fulfillment(of: [gate.entered], timeout: 3)
        let action = h.action(), other = try harness([])
        let handle = try other.runtime.runSupervisor.start(operation: { _ in })
        other.controller.activeThreadReference = try other.f.store.persistence.reference(to: other.f.thread, operation: "UI Stop active fixture")
        other.controller.activeHandle = handle; other.controller.isGenerating = true
        XCTAssertTrue(action())
        XCTAssertEqual(other.runtime.runSupervisor.currentRunID, handle.id)
        _ = try await other.runtime.wait(for: handle)
        other.controller.activeHandle = nil; other.controller.isGenerating = false; other.controller.activeThreadReference = nil
        gate.release(); let started = await operation.value
        XCTAssertFalse(started); joined(gate); try unclaimed(h)
    }

    func testPreparationRenderedStopCannotCancelAHandleThatSupersedesItsAttempt() async throws {
        let gate = Gate(), h = try harness([gate]), operation = h.start()
        await fulfillment(of: [gate.entered], timeout: 3)
        let action = h.action()
        let handle = try h.runtime.runSupervisor.start(operation: { _ in })
        h.controller.activeThreadReference = try h.f.store.persistence.reference(to: h.f.thread, operation: "UI Stop replacement fixture")
        h.controller.activeHandle = handle; h.controller.isGenerating = true
        XCTAssertFalse(action())
        XCTAssertEqual(h.runtime.runSupervisor.currentRunID, handle.id)
        _ = try await h.runtime.wait(for: handle)
        h.controller.activeHandle = nil; h.controller.isGenerating = false; h.controller.activeThreadReference = nil
        XCTAssertTrue(h.action()())
        gate.release(); let started = await operation.value
        XCTAssertFalse(started); joined(gate); try unclaimed(h)
    }

    func testRenderedRunStopCannotCancelAReplacementRun() async throws {
        let h = try harness([])
        let first = try h.runtime.runSupervisor.start(operation: { _ in })
        h.controller.activeThreadReference = try h.f.store.persistence.reference(to: h.f.thread, operation: "UI Stop run fixture")
        h.controller.activeHandle = first; h.controller.isGenerating = true
        let action = h.action()
        _ = try await h.runtime.wait(for: first)
        let replacement = try h.runtime.runSupervisor.start(operation: { _ in })
        h.controller.activeHandle = replacement
        XCTAssertFalse(action())
        XCTAssertEqual(h.runtime.runSupervisor.currentRunID, replacement.id)
        XCTAssertTrue(h.action()())
        await h.controller.stopAndWait(using: h.runtime)
        h.controller.activeHandle = nil; h.controller.isGenerating = false; h.controller.activeThreadReference = nil
        XCTAssertFalse(action())
    }
}
