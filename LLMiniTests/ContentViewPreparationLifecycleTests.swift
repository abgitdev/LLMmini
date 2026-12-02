import AppKit
import Foundation
import SwiftData
import XCTest
@testable import LLMini

/// These fixtures register the handlers used by ContentView, then enter through
/// the delegate's existing no-exit seam or the actual erasure environment action.
/// No model, app, OS permission or ordinary-profile store is opened.
@MainActor
final class ContentViewPreparationLifecycleTests: XCTestCase {
    private final class Gate: @unchecked Sendable {
        enum Failure: Error { case expected, unexpectedQuery }
        let entered = XCTestExpectation(description: "ContentView lifecycle signing entered")
        private let semaphore = DispatchSemaphore(value: 0)
        private let lock = NSLock()
        private var counts = (entries: 0, exits: 0, main: 0, timeouts: 0)
        let fails: Bool
        init(fails: Bool) { self.fails = fails }
        var snapshot: (entries: Int, exits: Int, main: Int, timeouts: Int) { lock.withLock { counts } }
        func release() { semaphore.signal() }
        func query(_ identity: ScheduledAppCodeIdentity) throws {
            let first = lock.withLock {
                counts.entries += 1
                if Thread.isMainThread { counts.main += 1 }
                return counts.entries == 1
            }
            guard first else { throw Failure.unexpectedQuery }
            entered.fulfill()
            defer { lock.withLock { counts.exits += 1 } }
            // This is a red-test escape only. Passing evidence requires the
            // explicit release, both caller joins and zero fallback timeouts.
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
        let scheduler: ScheduledTaskCoordinator
        let delegate: ApplicationDelegate
        let queueGate: Gate
        let occurrenceGate: Gate
        let turn: QueuedTurn
        let queuedRun: ScheduledTaskRun
        let occurrenceTask: ScheduledTask
        let temporary: ChatThread
        var queueOperation: Task<Bool, Never>?
        var occurrenceOperation: Task<Void, Never>?
        var eraseOperation: Task<String, Error>?
        var eraseBusy = false
        var erased = false
        var eraseCallbackIDs: [ChatRuntimeIdentity] = []
        var quitReplies: [Bool] = []
        var quitRequested = false
        private var quitJoiners: [CheckedContinuation<Void, Never>] = []
        let quitReplied = XCTestExpectation(description: "Registered ContentView Quit replied")
        var errors: [String] = []
        var closed = false

        init(fails: Bool) throws {
            let f = try ScheduledTaskFixture(); self.f = f
            queueGate = Gate(fails: fails); occurrenceGate = Gate(fails: fails)
            temporary = try f.store.createThread(mode: .temporary)
            let model = f.syntheticModel(named: "ContentView lifecycle")
            let engine = LLMEngine()
            engine._installLoadedMetadataForTesting(model, tokensPerSecond: 1, simulatesLoadedContainer: true)
            engine._installMLXFullHistoryTestingRuntime { _, _, _ in AsyncThrowingStream { $0.finish() } }
            let app = ComputerAppChoice(bundleIdentifier: "fixture.contentview.lifecycle", applicationName: "ContentView lifecycle fixture")
            let apps = ComputerAppCoordinator(permissions: Permissions(), appCatalog: { [app] })
            runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor(), computerApps: apps)
            let queueGate = self.queueGate, occurrenceGate = self.occurrenceGate, controls = f.controls
            controller = ChatController(persistence: f.store.persistence, scheduledAdmissionClock: { controls.now },
                scheduledQueueIdentityQuery: { try queueGate.query($0) })
            let lane = ScheduledTaskCoordinator.Lane(runtime: runtime, controller: controller)
            scheduler = ScheduledTaskCoordinator(store: f.store, environment: .init(
                lane: { _ in lane }, model: { _ in model }, validateComputerIdentity: { try occurrenceGate.query($0) }),
                calendar: f.calendar, defaults: MemoryOnlyTestDefaults(), managesPower: false, clock: { controls.now })
            delegate = ApplicationDelegate(terminationReplyTimeout: .seconds(10),
                backgroundProcesses: TerminalBackgroundProcesses(storageURL: f.directory.appendingPathComponent("QuitChildren.json")))
            let identity = ScheduledAppCodeIdentity(applicationPath: f.directory.appendingPathComponent("Lifecycle.app").path,
                bundleIdentifier: app.bundleIdentifier, signingIdentifier: app.bundleIdentifier,
                teamIdentifier: "FIXTURE", codeHash: Data([11, 8]))
            let queuedTask = ScheduledTask(title: "Queued lifecycle", instructions: "Inspect the allowed app",
                firstRunAt: f.at(13,17,0), recurrence: .once, destination: .thisChat, origin: .user,
                requiresComputer: true, requiredComputerBundleIdentifier: app.bundleIdentifier, mode: .computer)
            occurrenceTask = ScheduledTask(title: "Occurrence lifecycle", instructions: "Inspect the allowed app",
                firstRunAt: f.at(13,17,0), recurrence: .daily, destination: .thisChat, origin: .user,
                requiresComputer: true, requiredComputerBundleIdentifier: app.bundleIdentifier, mode: .computer)
            turn = QueuedTurn(prompt: "Inspect in the allowed app", scheduledFor: f.at(13,17,0), thread: f.thread)
            queuedRun = ScheduledTaskRun(scheduledFor: f.at(13,17,0), status: .queued,
                targetThreadID: f.thread.id, queuedTurnID: turn.id)
            let queueGrant = ScheduledComputerGrant(selection: .init(app: app, identity: identity, observationMode: .accessibleText),
                taskID: queuedTask.id, ownerChatID: f.thread.id)
            let occurrenceGrant = ScheduledComputerGrant(selection: .init(app: app, identity: identity, observationMode: .accessibleText),
                taskID: occurrenceTask.id, ownerChatID: f.thread.id)
            let session = try f.store.persistence.session(for: f.thread.modelContext, operation: "seed ContentView lifecycle")
            try session.insert(queuedTask); try session.insert(occurrenceTask); try session.insert(turn); try session.insert(queuedRun)
            try session.mutate([queuedTask, occurrenceTask, queuedRun, f.thread]) {
                queuedTask.thread = f.thread; queuedTask.state = .finished
                queuedTask.computerGrantData = try JSONEncoder().encode(queueGrant)
                occurrenceTask.thread = f.thread; occurrenceTask.computerGrantData = try JSONEncoder().encode(occurrenceGrant)
                queuedRun.task = queuedTask; queuedRun.modeStorage = "computer"; queuedRun.requiresComputer = true
                queuedRun.computerGrantRevision = queueGrant.revision; queuedRun.requiredComputerBundleIdentifier = app.bundleIdentifier
                f.thread.agentMode = false; f.thread.projectContextEnabled = false
            }
            try session.save(operation: "seed ContentView lifecycle")
        }

        var actions: ContentViewLifecycleActions {
            .init(store: f.store, lanes: [(controller, runtime)], scheduler: scheduler, knowledge: nil)
        }
        func startWorkers() {
            queueOperation = Task { @MainActor in
                await controller.processNextQueuedTurnWithProjectAccess(in: f.thread, runtime: runtime,
                    now: f.at(14,0,1), expectedTurnID: turn.id)
            }
            occurrenceOperation = Task { @MainActor in await scheduler.materializeDueTasks(now: f.at(13,17,0,1)) }
        }
        func registerQuit() {
            actions.installQuitHandlers(on: delegate) { [weak self] in self?.errors.append($0) }
        }
        func requestQuit() -> NSApplication.TerminateReply {
            quitRequested = true
            return delegate.beginTermination { [self] in
                quitReplies.append($0); quitReplied.fulfill()
                let joiners = quitJoiners; quitJoiners.removeAll()
                for joiner in joiners { joiner.resume() }
            }
        }
        func startErasure() {
            let action = ContentViewLifecycleActions.eraseAllChatsAction(actions: { [self] in actions }, begin: { [self] in
                guard !eraseBusy else { return false }; eraseBusy = true; return true
            }, end: { [self] in eraseBusy = false }, didErase: { [self] ids, _ in
                eraseCallbackIDs = ids; erased = true
                return "Private store erased"
            })
            eraseOperation = Task { @MainActor in try await action.perform(true) }
        }
        func close() async throws {
            guard !closed else { return }
            queueGate.release(); occurrenceGate.release()
            if let queueOperation { _ = await queueOperation.value }
            if let occurrenceOperation { await occurrenceOperation.value }
            if let eraseOperation { _ = try? await eraseOperation.value }
            if quitRequested && quitReplies.isEmpty {
                await withCheckedContinuation { quitJoiners.append($0) }
            }
            await controller.waitForResumePreparation(); await scheduler.waitForPreparation()
            await controller.stopAndWait(using: runtime)
            try await runtime.shutdown()
            try f.store.shutdown()
            closed = true
        }
    }

    func testArchivingAChatStopsTheProgramItLeftRunning() async throws {
        let f = try ScheduledTaskFixture()
        let processes = TerminalBackgroundProcesses()
        let programs = AppLaunchSessions(processes: processes)
        addTeardownBlock { @MainActor in
            let stopped = await processes.shutdown().value
            XCTAssertTrue(stopped)
            try f.store.shutdown()
        }
        let chat = f.thread.runtimeDescriptor.identity
        let owner = TerminalBackgroundProcesses.Owner(runID: UUID(), taskID: nil, chatID: chat.threadID, chatScope: chat.scope)
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/bin/sleep")
        process.arguments = ["30"]
        TestProcessRegistry.shared.register(process)
        let (session, _) = try await programs.start(
            AppLaunchTarget(executableLabel: "sleep", executableURL: URL(fileURLWithPath: "/bin/sleep"), displayName: "Preview"),
            process: process, arguments: [], owner: owner)
        programs.keepAfterRun(session)
        await programs.finishRun(owner.runID, completed: true)
        let birth = try XCTUnwrap(TerminalBackgroundProcesses.Identity.capture(process.processIdentifier))
        XCTAssertEqual(programs.running(in: chat).map(\.id), [session.id])

        let actions = ContentViewLifecycleActions(store: f.store, lanes: [], scheduler: nil, knowledge: nil)
        try await actions.archive([f.thread], programs: programs)
        XCTAssertTrue(f.thread.isArchived)
        XCTAssertFalse(birth.matches(), "An archived chat has no Stop control, so its program must not keep running")
        XCTAssertTrue(programs.running(in: chat).isEmpty)
    }

    private func harness(fails: Bool) throws -> Harness {
        let h = try Harness(fails: fails)
        addTeardownBlock { @MainActor in try await h.close() }
        return h
    }
    private func joined(_ gate: Gate, file: StaticString = #filePath, line: UInt = #line) {
        let s = gate.snapshot
        XCTAssertEqual(s.entries, 1, file: file, line: line); XCTAssertEqual(s.exits, 1, file: file, line: line)
        XCTAssertEqual(s.main, 0, file: file, line: line); XCTAssertEqual(s.timeouts, 0, file: file, line: line)
    }
    private func awaitSuspension(_ h: Harness, file: StaticString = #filePath, line: UInt = #line) async {
        let deadline = ContinuousClock.now.advanced(by: .seconds(2))
        while !h.controller.admissionSuspended && ContinuousClock.now < deadline { await Task.yield() }
        XCTAssertTrue(h.controller.admissionSuspended, file: file, line: line)
        XCTAssertFalse(h.controller.presentationIsPreparing(thread: h.f.thread, using: h.runtime),
            "Publication authority is revoked before the first worker join", file: file, line: line)
        XCTAssertEqual(h.queueGate.snapshot.exits, 0, file: file, line: line)
        XCTAssertEqual(h.occurrenceGate.snapshot.exits, 0, file: file, line: line)
        do { try await h.scheduler.runNow(h.occurrenceTask); XCTFail("Scheduler admission must already be closed", file: file, line: line) }
        catch { XCTAssertTrue(error is CancellationError, file: file, line: line) }
        XCTAssertEqual(h.occurrenceGate.snapshot.entries, 1, file: file, line: line)
    }
    private func savedCounts(_ h: Harness) throws -> (chats: Int, turns: Int, runs: Int) {
        try h.f.saved { context in
            (try context.fetchCount(FetchDescriptor<ChatThread>()), try context.fetchCount(FetchDescriptor<QueuedTurn>()),
             try context.fetchCount(FetchDescriptor<ScheduledTaskRun>()))
        }
    }

    private func quit(fails: Bool) async throws {
        let h = try harness(fails: fails)
        h.registerQuit(); h.startWorkers()
        await fulfillment(of: [h.queueGate.entered, h.occurrenceGate.entered], timeout: 3)
        let originalNext = h.occurrenceTask.nextRunAt
        XCTAssertEqual(h.requestQuit(), .terminateLater)
        await awaitSuspension(h)
        XCTAssertTrue(h.runtime.updateAdmissionSuspended)
        h.controller.agentPersistenceWarning = "replacement warning survives stale query"
        h.occurrenceTask.title = "replacement saved title"
        try h.f.store.saveLocalChanges()
        XCTAssertTrue(h.quitReplies.isEmpty)
        XCTAssertTrue(h.f.store.threads.contains { $0 === h.temporary }, "Quit has not finalized volatile data")
        h.queueGate.release()
        let started = await h.queueOperation!.value
        XCTAssertFalse(started); joined(h.queueGate)
        XCTAssertEqual(h.occurrenceGate.snapshot.exits, 0)
        XCTAssertTrue(h.quitReplies.isEmpty, "One joined worker cannot approve Quit while the scheduler still owns another")
        XCTAssertTrue(h.f.store.threads.contains { $0 === h.temporary })
        XCTAssertEqual(try savedCounts(h).chats, 1)
        h.occurrenceGate.release(); await h.occurrenceOperation!.value
        await fulfillment(of: [h.quitReplied], timeout: 3)
        joined(h.occurrenceGate)
        XCTAssertEqual(h.quitReplies, [true]); XCTAssertTrue(h.errors.isEmpty)
        XCTAssertFalse(h.f.store.threads.contains { $0 === h.temporary })
        XCTAssertNil(h.turn.admittedRunID); XCTAssertNil(h.queuedRun.executionDate)
        XCTAssertEqual(h.occurrenceTask.nextRunAt, originalNext); XCTAssertTrue(h.occurrenceTask.runs.isEmpty)
        XCTAssertEqual(h.occurrenceTask.title, "replacement saved title")
        XCTAssertEqual(h.controller.agentPersistenceWarning, "replacement warning survives stale query")
        XCTAssertEqual(h.controller.pendingScheduledQueuePreparations, 0)
        XCTAssertEqual(h.runtime.engine._generationStreamStartCountForTesting, 0)
        XCTAssertEqual(try savedCounts(h).runs, 1, "No occurrence was published")
        XCTAssertTrue(h.runtime.engine.isModelLifecycleFullyReleased)
    }
    func testRegisteredContentViewQuitJoinsQueueAndOccurrenceSuccessBeforeFinalization() async throws { try await quit(fails: false) }
    func testRegisteredContentViewQuitJoinsQueueAndOccurrenceErrorsAndRetainsReplacementState() async throws { try await quit(fails: true) }

    private func erase(fails: Bool) async throws {
        let h = try harness(fails: fails)
        let deletedIDs = Set([h.f.thread.runtimeDescriptor.identity, h.temporary.runtimeDescriptor.identity])
        h.startWorkers()
        await fulfillment(of: [h.queueGate.entered, h.occurrenceGate.entered], timeout: 3)
        h.startErasure(); await awaitSuspension(h)
        XCTAssertTrue(h.eraseBusy); XCTAssertFalse(h.erased); XCTAssertFalse(h.f.store.isErasingChats)
        h.controller.agentPersistenceWarning = "replacement warning survives erase preparation"
        h.queueGate.release()
        let started = await h.queueOperation!.value
        XCTAssertFalse(started); joined(h.queueGate)
        XCTAssertEqual(h.occurrenceGate.snapshot.exits, 0)
        XCTAssertTrue(h.eraseBusy); XCTAssertFalse(h.erased); XCTAssertFalse(h.f.store.isErasingChats)
        let beforeLastJoin = try savedCounts(h)
        XCTAssertEqual(beforeLastJoin.chats, 1); XCTAssertEqual(beforeLastJoin.turns, 1); XCTAssertEqual(beforeLastJoin.runs, 1)
        XCTAssertTrue(h.f.store.threads.contains { $0 === h.temporary })
        XCTAssertNil(h.turn.admittedRunID); XCTAssertNil(h.queuedRun.executionDate)
        h.occurrenceGate.release(); await h.occurrenceOperation!.value
        let message = try await h.eraseOperation!.value
        joined(h.occurrenceGate)
        XCTAssertEqual(message, "Private store erased"); XCTAssertTrue(h.erased); XCTAssertFalse(h.eraseBusy)
        XCTAssertEqual(Set(h.eraseCallbackIDs), deletedIDs)
        XCTAssertTrue(h.f.store.threads.isEmpty); XCTAssertTrue(h.f.store.archivedThreads.isEmpty)
        let after = try savedCounts(h)
        XCTAssertEqual(after.chats, 0); XCTAssertEqual(after.turns, 0); XCTAssertEqual(after.runs, 0)
        XCTAssertEqual(h.controller.pendingScheduledQueuePreparations, 0)
        XCTAssertFalse(h.controller.admissionSuspended)
        XCTAssertEqual(h.controller.agentPersistenceWarning, "replacement warning survives erase preparation")
        XCTAssertEqual(h.runtime.engine._generationStreamStartCountForTesting, 0)
        // An otherwise eligible new private task has a deadline only when the
        // action's defer restored scheduler admission after all joins.
        let freshChat = try h.f.store.createThread(mode: .local)
        let freshTask = ScheduledTask(title: "After erasure", instructions: "After erasure", firstRunAt: h.f.at(14,17,0),
            recurrence: .once, destination: .thisChat, origin: .user)
        let session = try h.f.store.persistence.session(for: freshChat.modelContext, operation: "prove erasure admission restored")
        try session.insert(freshTask); freshTask.thread = freshChat
        try session.save(operation: "prove erasure admission restored")
        XCTAssertNotNil(h.scheduler.nextMonitorDeadline)
    }
    func testRegisteredContentViewEraseActionWaitsForQueueAndOccurrenceSuccessBeforePrivateStoreErasure() async throws { try await erase(fails: false) }
    func testRegisteredContentViewEraseActionWaitsForQueueAndOccurrenceErrorsBeforePrivateStoreErasure() async throws { try await erase(fails: true) }
}
