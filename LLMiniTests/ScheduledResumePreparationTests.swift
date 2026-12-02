import Foundation
import os
import SwiftData
import XCTest
@testable import LLMini

/// The saved, already admitted occurrence is the Resume authority. No fixture
/// opens an application, allocates model weights, or asks for OS permissions.
@MainActor
final class ScheduledResumePreparationTests: XCTestCase {
    private final class Gate: @unchecked Sendable {
        enum Failure: LocalizedError {
            case expected, unexpectedQuery
            var errorDescription: String? { "Resume fixture rejected code identity." }
        }
        let entered = XCTestExpectation(description: "Resume worker entered")
        private let semaphore = DispatchSemaphore(value: 0)
        private let lock = NSLock()
        private var counts = (entries: 0, exits: 0, main: 0, timeouts: 0)
        let fails: Bool
        init(fails: Bool = false) { self.fails = fails }
        var snapshot: (entries: Int, exits: Int, main: Int, timeouts: Int) { lock.withLock { counts } }
        func release() { semaphore.signal() }
        func block() throws {
            lock.withLock { counts.entries += 1; if Thread.isMainThread { counts.main += 1 } }
            entered.fulfill()
            defer { lock.withLock { counts.exits += 1 } }
            // A broken synchronous control terminates with red evidence. A
            // passing test explicitly releases and joins every entered worker.
            if semaphore.wait(timeout: .now() + 5) == .timedOut { lock.withLock { counts.timeouts += 1 } }
            if fails { throw Failure.expected }
        }
    }

    private final class LoadSequence: @unchecked Sendable {
        let gate: Gate
        init(_ gate: Gate) { self.gate = gate }
        func load() async throws -> LoadedRuntimeModel {
            let gate = gate
            return try await Task.detached(priority: .userInitiated) {
                try gate.block()
                return LoadedRuntimeModel._simulatedForTesting()
            }.value
        }
    }
    private final class FolderSequence: @unchecked Sendable {
        let gate: Gate
        let count = OSAllocatedUnfairLock(initialState: 0)
        init(_ gate: Gate) { self.gate = gate }
        func probe() throws {
            let index = count.withLock { count in let index = count; count += 1; return index }
            if index == 1 { try gate.block() }
        }
    }

    private actor NativeWindows: ComputerWindowProviding {
        let gate: Gate
        var candidates: [ComputerWindowIdentity] = []
        init(_ gate: Gate) { self.gate = gate }
        func replaceCandidate(_ target: ComputerWindowIdentity) { candidates = [target] }
        func availableWindows() async throws -> [ComputerWindowIdentity] { candidates }
        func validate(_ target: ComputerWindowIdentity) async throws {
            guard candidates.contains(target) else { throw ComputerUseError.targetUnavailable }
        }
        func currentTarget(for selected: ComputerWindowIdentity) async throws -> ComputerWindowIdentity {
            let gate = gate
            do { try await Task.detached { try gate.block() }.value }
            catch { throw ComputerUseError.targetUnavailable }
            return selected
        }
        func capture(_ target: ComputerWindowIdentity) async throws -> ComputerPreview {
            throw ComputerUseError.captureFailed("Resume validation must not capture a window")
        }
    }

    private actor NoNativeActions: ComputerAccessibilityProviding {
        func inspect(_ target: ComputerWindowIdentity) async throws -> ComputerAXSnapshot { throw ComputerUseError.targetUnavailable }
        func describe(snapshotID: String, elementID: String, target: ComputerWindowIdentity) async throws -> ComputerElementDescription {
            throw ComputerUseError.targetUnavailable
        }
        func perform(_ action: ComputerAXAction, snapshotID: String, elementID: String, target: ComputerWindowIdentity) async throws {
            throw ComputerUseError.targetUnavailable
        }
        func setText(_ text: String, snapshotID: String, elementID: String, target: ComputerWindowIdentity) async throws {
            throw ComputerUseError.targetUnavailable
        }
        func clear() async {}
    }

    @MainActor private final class Permissions: ComputerPermissionProviding {
        var ready = true
        var requests = 0
        func currentState() -> ComputerPermissionState { .init(screenCapture: ready, accessibility: ready) }
        func requestScreenCapture() -> Bool { requests += 1; return ready }
        func requestAccessibility() -> Bool { requests += 1; return ready }
    }
    @MainActor private final class Registration {
        var url: URL?
        init(_ url: URL?) { self.url = url }
    }

    private struct SavedRecord: Equatable {
        let id: UUID
        let parent: String?
        let kind: String
        let goal: String
        let status: String
        let state: Data?
        let error: String?
        let attempt: Int
        let maximumAttempts: Int
        let dates: [Date?]
        let model: [String?]
        let auxiliaryBytes: [Data?]
        let taskID: UUID?
        let occurrenceID: UUID?
        init(_ record: AgentRunRecord) {
            id = record.id; parent = record.parentRunIdentifier; kind = record.kind; goal = record.goal
            status = record.statusStorage; state = record.runtimeStateData; error = record.lastError
            attempt = record.attemptNumber; taskID = record.scheduledTaskIDStorage
            occurrenceID = record.scheduledOccurrenceIDStorage
            maximumAttempts = record.maximumAttempts
            dates = [record.createdAt, record.updatedAt, record.nextRetryAt]
            model = [record.modelIdentifier, record.modelSourcePath, record.modelDisplayName]
            auxiliaryBytes = [record.generationMetricsData, record.comparisonStateData]
        }
    }

    @MainActor private final class Harness {
        let f: ScheduledTaskFixture
        let controller: ChatController
        let runtime: RuntimeCoordinator
        let permissions = Permissions()
        let registration: Registration
        let task: ScheduledTask
        let run: ScheduledTaskRun
        let turn: QueuedTurn
        let record: AgentRunRecord
        let model: DiscoveredModel
        let gates: [Gate]
        let loadGate: Gate?
        let folderGate: Gate?
        let nativeGate: Gate?
        let nativeWindows: NativeWindows?
        var routeRevision: UInt64 = 1
        var selectedModel: DiscoveredModel?
        let routeID = UUID()
        var operations: [Task<Bool, Never>] = []
        var joins: [Task<Void, Never>] = []
        var joinReturned = false
        var closed = false

        init(gates: [Gate], loadGate: Gate? = nil, folderGate: Gate? = nil, nativeGate: Gate? = nil) throws {
            self.gates = gates; self.loadGate = loadGate; self.folderGate = folderGate; self.nativeGate = nativeGate
            let f = try ScheduledTaskFixture(); self.f = f
            let model: DiscoveredModel, engine: LLMEngine
            if let loadGate {
                let root = f.directory.appendingPathComponent("Resume-model", isDirectory: true)
                try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
                try Data(#"{"model_type":"qwen3_5"}"#.utf8).write(to: root.appendingPathComponent("config.json"))
                try Data([0, 1, 2, 3]).write(to: root.appendingPathComponent("model.safetensors"))
                let inspection = ModelPackageInspection(canonicalURL: root, format: .mlxSafetensors,
                    architecture: "qwen3_5", kind: .llm, capabilities: .init(toolCalling: .declared),
                    weightLayout: .single("model.safetensors"), sizeBytes: 4, incompatibilities: [],
                    preOpensThinking: false, directEntryCount: 2, isModelPackage: true)
                model = DiscoveredModel(name: "Resume model", inspection: inspection)
                let loads = LoadSequence(loadGate)
                engine = LLMEngine(packageProbe: { _ in inspection }, modelLoader: { _ in try await loads.load() })
                engine.loadMemoryForTesting = (physical: 64 * 1_024 * 1_024 * 1_024, used: 0)
            } else {
                model = f.syntheticModel(named: "Resume preparation")
                engine = LLMEngine()
                engine._installLoadedMetadataForTesting(model, tokensPerSecond: 1, simulatesLoadedContainer: true)
            }
            self.model = model; selectedModel = model
            engine._installMLXFullHistoryTestingRuntime { _, _, _ in AsyncThrowingStream { $0.finish() } }
            let app = ComputerAppChoice(bundleIdentifier: "fixture.resume.preparation", applicationName: "Resume fixture")
            let apps = ComputerAppCoordinator(permissions: permissions, appCatalog: { [app] })
            let nativeWindows = nativeGate.map { NativeWindows($0) }
            self.nativeWindows = nativeWindows
            if let nativeWindows {
                let computer = ComputerUseCoordinator(permissions: permissions, windows: nativeWindows, accessibility: NoNativeActions())
                runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor(),
                    memoryStore: PersistentMemoryStore(), computerUse: computer, computerApps: apps)
            } else {
                runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor(), computerApps: apps)
            }
            let index = OSAllocatedUnfairLock(initialState: 0)
            let registration = Registration(f.directory.appendingPathComponent("Resume.app"))
            self.registration = registration
            let folderAccess = folderGate.map { gate in
                let sequence = FolderSequence(gate)
                return ProjectProtectedFolderAccess(homeURL: f.directory, probe: { _ in },
                    projectProbe: { _ in try sequence.probe() }, volumeInfo: { _ in nil })
            }
            controller = ChatController(persistence: f.store.persistence, projectFolderAccess: folderAccess,
                scheduledAdmissionClock: { f.controls.now },
                scheduledQueueIdentityQuery: { _ in
                    let i = index.withLock { index in let i = index; index += 1; return i }
                    guard gates.indices.contains(i) else { throw Gate.Failure.unexpectedQuery }
                    try gates[i].block()
                }, scheduledResumeApplicationURL: { _ in registration.url })
            task = ScheduledTask(title: "Resume fixture", instructions: "Inspect the explicitly allowed app",
                firstRunAt: f.at(13, 17, 0), recurrence: .once, destination: .thisChat, origin: .user,
                requiresComputer: true, requiredComputerBundleIdentifier: app.bundleIdentifier, mode: .computer)
            turn = QueuedTurn(prompt: "Inspect the explicitly allowed app", scheduledFor: f.at(13, 17, 0), thread: f.thread)
            record = AgentRunRecord(kind: "agent", goal: turn.prompt, status: .pausedByUser,
                modelIdentifier: model.id, modelSourcePath: model.sourceURL.path,
                modelDisplayName: model.name, thread: f.thread)
            run = ScheduledTaskRun(scheduledFor: f.at(13, 17, 0), status: .paused,
                targetThreadID: f.thread.id, queuedTurnID: turn.id)
            let identity = ScheduledAppCodeIdentity(applicationPath: f.directory.appendingPathComponent("Resume.app").path,
                bundleIdentifier: app.bundleIdentifier, signingIdentifier: app.bundleIdentifier,
                teamIdentifier: "FIXTURE", codeHash: Data([2, 9, 3]))
            let grant = ScheduledComputerGrant(selection: .init(app: app, identity: identity, observationMode: .accessibleText),
                taskID: task.id, ownerChatID: f.thread.id)
            var state = AgentRuntime.AgentState(id: record.id, task: record.goal)
            let manifest = try AgentRuntime.ToolCapabilityManifest(registeredDefinitions: [],
                modelVisibleSchemaJSON: "[]", modelVisibleToolNames: [], permissionProfile: state.permissionProfile,
                modelRuntime: .init(format: .mlx, packageFormat: .mlxSafetensors, modelKind: .llm,
                    toolCalling: .declared, modelIdentifier: model.id), workspaceRoot: nil,
                computerTarget: nil, mcpServers: [], projectMemoryEnabled: false,
                computerApp: ComputerAppToolProvider.binding(for: try grant.access))
            state.toolCapabilityManifestStorage = manifest
            state.toolCapabilityManifestSHA256Storage = try manifest.canonicalSHA256()
            state.toolCapabilityManifestPreparationStorage = .frozen
            record.runtimeState = state
            let session = try f.store.persistence.session(for: f.thread.modelContext, operation: "seed admitted Resume")
            try session.insert(task); try session.insert(turn); try session.insert(run); try session.insert(record)
            try session.mutate([task, run, turn, record, f.thread]) {
                task.thread = f.thread; task.state = .finished; task.computerGrantData = try JSONEncoder().encode(grant)
                run.task = task; run.modeStorage = "computer"; run.requiresComputer = true
                run.computerGrantRevision = grant.revision; run.requiredComputerBundleIdentifier = app.bundleIdentifier
                run.agentRunID = record.id; run.executionDate = f.at(13, 17, 0, 1); run.executionTimeZone = "UTC"
                turn.admittedRunID = record.id
                record.scheduledTaskIDStorage = task.id; record.scheduledOccurrenceIDStorage = run.id
                f.thread.agentMode = false; f.thread.projectContextEnabled = false; f.thread.projectMemoryEnabled = false
                f.thread.agentInstructionsEnabled = false; f.thread.userMemoryEnabled = false; f.thread.thinkingEnabled = false
            }
            try session.save(operation: "seed admitted Resume")
            controller.modelRouting = .init(authorize: { _, _, _, _, _ in true }, prepareResume: { _, _, _ in true },
                queueChoice: { _ in nil }, routeStamp: { [weak self] thread in
                    guard let self else { throw ChatModelRoutingError.staleRoute }
                    return .init(chat: thread.runtimeDescriptor.identity, laneID: self.routeID, choiceRevision: nil,
                        modelIdentifier: self.model.id, libraryRevision: self.routeRevision)
                }, selectedModel: { [weak self] _ in self?.selectedModel })
        }
        func start() -> Task<Bool, Never> {
            let operation = Task { @MainActor in
                await controller.resumeSavedAgentRun(record, in: f.thread, runtime: runtime, availableModels: [model])
            }
            operations.append(operation); return operation
        }
        func save(_ change: () throws -> Void) throws { try change(); try f.store.saveLocalChanges() }
        func useAgentWorkspace() throws {
            var state = try XCTUnwrap(record.runtimeState)
            let binding = try AgentRuntime.WorkspaceRootBinding.capture(path: f.directory.path)
            state.workspaceRootPathStorage = f.directory.path; state.workspaceRootBindingStorage = binding
            let manifest = try AgentRuntime.ToolCapabilityManifest(registeredDefinitions: [],
                modelVisibleSchemaJSON: "[]", modelVisibleToolNames: [], permissionProfile: state.permissionProfile,
                modelRuntime: .init(format: .mlx, packageFormat: .mlxSafetensors, modelKind: .llm,
                    toolCalling: .declared, modelIdentifier: model.id), workspaceRoot: binding,
                computerTarget: nil, mcpServers: [], projectMemoryEnabled: false)
            state.toolCapabilityManifestStorage = manifest
            state.toolCapabilityManifestSHA256Storage = try manifest.canonicalSHA256()
            try save {
                task.modeStorage = "agent"; task.requiresComputer = false
                task.computerGrantData = nil; task.requiredComputerBundleIdentifier = nil
                run.modeStorage = "agent"; run.requiresComputer = false
                run.computerGrantRevision = nil; run.requiredComputerBundleIdentifier = nil
                f.thread.agentMode = true; f.thread.projectPath = f.directory.path
                record.runtimeState = state
            }
        }
        static func window(_ identifier: UInt32 = 293) -> ComputerWindowIdentity {
            ComputerWindowIdentity(processID: 293, bundleIdentifier: "fixture.resume.window", applicationName: "Resume window",
                launchDate: Date(timeIntervalSince1970: 293), windowID: identifier, windowTitle: "Resume fixture window",
                frame: .init(x: 0, y: 0, width: 640, height: 480), isOnScreen: true)
        }
        func armWindow(_ target: ComputerWindowIdentity) async throws {
            let windows = try XCTUnwrap(nativeWindows)
            await windows.replaceCandidate(target)
            let request = try runtime.beginComputerWindowSelection(for: f.thread.runtimeDescriptor)
            _ = try await runtime.listComputerWindows(for: request, thread: f.thread.runtimeDescriptor)
            try await runtime.armComputerTarget(target, preparation: request, for: f.thread.runtimeDescriptor)
            XCTAssertEqual(runtime.computerUse.target(for: f.thread.runtimeDescriptor), target)
        }
        func useOrdinaryWindowWorkspace() async throws {
            try useAgentWorkspace()
            let session = try f.store.persistence.session(for: f.thread.modelContext, operation: "seed ordinary window Resume")
            try session.update(record) { $0.scheduledTaskIDStorage = nil; $0.scheduledOccurrenceIDStorage = nil }
            try session.delete(task); try session.delete(turn)
            try session.save(operation: "seed ordinary window Resume")
            runtime.chatAccess = f.store.persistence
            let target = Self.window()
            try await armWindow(target)
            var state = try XCTUnwrap(record.runtimeState)
            let binding = try AgentRuntime.WorkspaceRootBinding.capture(path: f.directory.path)
            let manifest = try AgentRuntime.ToolCapabilityManifest(registeredDefinitions: [],
                modelVisibleSchemaJSON: "[]", modelVisibleToolNames: [], permissionProfile: state.permissionProfile,
                modelRuntime: .init(format: .mlx, packageFormat: .mlxSafetensors, modelKind: .llm,
                    toolCalling: .declared, modelIdentifier: model.id), workspaceRoot: binding,
                computerTarget: AgentRuntime.ComputerTargetBinding(target: target), mcpServers: [], projectMemoryEnabled: false)
            state.toolCapabilityManifestStorage = manifest
            state.toolCapabilityManifestSHA256Storage = try manifest.canonicalSHA256()
            try save { record.runtimeState = state }
        }
        func savedRecords() throws -> [SavedRecord] {
            try f.saved { context in try context.fetch(FetchDescriptor<AgentRunRecord>())
                .map(SavedRecord.init).sorted { ($0.id.uuidString + $0.goal) < ($1.id.uuidString + $1.goal) } }
        }
        func changedModel(_ name: String) -> DiscoveredModel {
            DiscoveredModel(name: name, inspection: .init(canonicalURL: model.sourceURL, format: model.packageFormat,
                architecture: "qwen3_5", kind: .llm, capabilities: .init(toolCalling: .declared),
                weightLayout: .single("model.safetensors"), sizeBytes: 9, incompatibilities: [],
                preOpensThinking: false, directEntryCount: 1, isModelPackage: true))
        }
        func close() async throws {
            guard !closed else { return }
            for gate in gates { gate.release() }; loadGate?.release(); folderGate?.release(); nativeGate?.release()
            for operation in operations { operation.cancel() }
            for operation in operations { _ = await operation.value }
            for join in joins { await join.value }
            await controller.stopAndWait(using: runtime)
            _ = try? await runtime.runSupervisor.cancelAndWait()
            await runtime.computerUse.shutdown(); await runtime.computerApps.shutdown(); await runtime.engine.unload()
            try f.store.shutdown(); closed = true
        }
    }

    private func harness(_ gates: [Gate], loadGate: Gate? = nil, folderGate: Gate? = nil, nativeGate: Gate? = nil) throws -> Harness {
        let h = try Harness(gates: gates, loadGate: loadGate, folderGate: folderGate, nativeGate: nativeGate)
        addTeardownBlock { @MainActor in try await h.close() }; return h
    }
    private func joined(_ gate: Gate, file: StaticString = #filePath, line: UInt = #line) {
        let s = gate.snapshot
        XCTAssertEqual(s.entries, 1, file: file, line: line); XCTAssertEqual(s.exits, 1, file: file, line: line)
        XCTAssertEqual(s.main, 0, "No expensive worker enters MainActor", file: file, line: line)
        XCTAssertEqual(s.timeouts, 0, "Explicit release and join required", file: file, line: line)
    }
    private func unresumed(_ h: Harness, file: StaticString = #filePath, line: UInt = #line) throws {
        XCTAssertTrue(h.f.thread.messages.isEmpty, file: file, line: line)
        XCTAssertEqual(h.runtime.engine._generationStreamStartCountForTesting, 0, file: file, line: line)
        XCTAssertNil(h.controller.activeHandle, file: file, line: line)
        XCTAssertEqual(try h.f.saved { try $0.fetchCount(FetchDescriptor<StoredMessage>()) }, 0, file: file, line: line)
    }
    private func stale(fails: Bool = false, file: StaticString = #filePath, line: UInt = #line,
                       _ change: (Harness) throws -> Void) async throws {
        let gate = Gate(fails: fails), h = try harness([gate]), operation = h.start()
        await fulfillment(of: [gate.entered], timeout: 3)
        XCTAssertEqual(h.controller.pendingResumePreparations, 1, file: file, line: line)
        try unresumed(h, file: file, line: line)
        h.controller.agentPersistenceWarning = "newer request warning"
        try change(h)
        let expected = try h.savedRecords()
        gate.release(); let started = await operation.value
        XCTAssertFalse(started, file: file, line: line); joined(gate, file: file, line: line)
        XCTAssertEqual(h.controller.agentPersistenceWarning, "newer request warning", file: file, line: line)
        XCTAssertEqual(h.controller.pendingResumePreparations, 0, file: file, line: line)
        XCTAssertEqual(try h.savedRecords(), expected, "Stale preparation cannot rewrite a replacement or failed record", file: file, line: line)
        try unresumed(h, file: file, line: line)
    }

    func testBlockedSuccessRegistersBeforeQueryKeepsMainActorResponsiveAndResumesSameRecord() async throws {
        let gate = Gate(), h = try harness([gate]), operation = h.start()
        await fulfillment(of: [gate.entered], timeout: 3)
        XCTAssertEqual(h.controller.pendingResumePreparations, 1)
        XCTAssertEqual(h.record.status, .pausedByUser); try unresumed(h)
        let heartbeat = expectation(description: "MainActor heartbeat while signing is blocked")
        Task { @MainActor in heartbeat.fulfill() }
        await fulfillment(of: [heartbeat], timeout: 1)
        XCTAssertEqual(gate.snapshot.exits, 0); XCTAssertEqual(gate.snapshot.timeouts, 0)
        let date = h.run.executionDate
        gate.release(); let started = await operation.value
        XCTAssertTrue(started, h.controller.agentPersistenceWarning ?? h.record.lastError ?? "Resume refused")
        joined(gate); XCTAssertEqual(h.controller.pendingResumePreparations, 0)
        XCTAssertEqual(h.turn.admittedRunID, h.record.id); XCTAssertEqual(h.run.agentRunID, h.record.id)
        XCTAssertEqual(h.run.executionDate, date, "Resume retains the original admitted execution clock")
        XCTAssertEqual(try h.savedRecords().map(\.id), [h.record.id], "Resume never creates a second Agent record")
    }
    func testBlockedErrorRemainsResponsiveAndRetainsPausedCheckpoint() async throws {
        let gate = Gate(fails: true), h = try harness([gate]), before = try h.savedRecords(), operation = h.start()
        await fulfillment(of: [gate.entered], timeout: 3)
        XCTAssertEqual(h.controller.pendingResumePreparations, 1); try unresumed(h)
        let heartbeat = expectation(description: "MainActor heartbeat while failed query is blocked")
        Task { @MainActor in heartbeat.fulfill() }; await fulfillment(of: [heartbeat], timeout: 1)
        gate.release(); let started = await operation.value
        XCTAssertFalse(started); joined(gate); XCTAssertEqual(try h.savedRecords(), before)
        XCTAssertEqual(h.controller.agentPersistenceWarning, Gate.Failure.expected.localizedDescription)
        XCTAssertEqual(h.controller.pendingResumePreparations, 0); try unresumed(h)
    }
    func testCancelledResumeRetainsWorkerOwnershipUntilExplicitReleaseAndJoin() async throws {
        let gate = Gate(), h = try harness([gate]), operation = h.start()
        await fulfillment(of: [gate.entered], timeout: 3); operation.cancel()
        let entered = expectation(description: "Resume join entered")
        h.joins.append(Task { @MainActor in entered.fulfill(); await h.controller.waitForResumePreparation(); h.joinReturned = true })
        await fulfillment(of: [entered], timeout: 3)
        try await Task.sleep(for: .milliseconds(100)); XCTAssertFalse(h.joinReturned)
        XCTAssertEqual(h.controller.pendingResumePreparations, 1)
        gate.release(); let started = await operation.value; await h.joins[0].value
        XCTAssertFalse(started); XCTAssertTrue(h.joinReturned); joined(gate); try unresumed(h)
        XCTAssertEqual(h.record.status, .pausedByUser)
    }
    func testStopBeforeAnyRunHandleRevokesAndJoinsActualResumePreparation() async throws {
        let gate = Gate(), h = try harness([gate]), operation = h.start()
        await fulfillment(of: [gate.entered], timeout: 3)
        XCTAssertNil(h.controller.activeHandle); XCTAssertTrue(h.controller.stop(using: h.runtime))
        let entered = expectation(description: "Stop join entered")
        h.joins.append(Task { @MainActor in entered.fulfill(); await h.controller.stopAndWait(using: h.runtime); h.joinReturned = true })
        await fulfillment(of: [entered], timeout: 3)
        try await Task.sleep(for: .milliseconds(100)); XCTAssertFalse(h.joinReturned)
        gate.release(); let started = await operation.value; await h.joins[0].value
        XCTAssertFalse(started); XCTAssertTrue(h.joinReturned); joined(gate); try unresumed(h)
    }
    func testConversationStopActionRevokesAndJoinsExactResumeBeforeRunHandle() async throws {
        let gate = Gate(), h = try harness([gate]), operation = h.start()
        await fulfillment(of: [gate.entered], timeout: 3)
        XCTAssertNil(h.controller.activeHandle)
        let action = ConversationStopAction(controller: h.controller, thread: h.f.thread, runtime: h.runtime)
        XCTAssertTrue(action(), "The actual Conversation Stop action owns this preparation before a handle exists")
        XCTAssertFalse(action(), "A consumed preparation token cannot cancel a subsequent attempt")
        let entered = expectation(description: "Scoped Resume Stop join entered")
        h.joins.append(Task { @MainActor in entered.fulfill(); await h.controller.waitForResumePreparation(); h.joinReturned = true })
        await fulfillment(of: [entered], timeout: 3)
        try await Task.sleep(for: .milliseconds(100)); XCTAssertFalse(h.joinReturned)
        gate.release(); let started = await operation.value; await h.joins[0].value
        XCTAssertFalse(started); XCTAssertTrue(h.joinReturned); joined(gate); try unresumed(h)
        XCTAssertEqual(h.controller.pendingResumePreparations, 0)
    }

    func testOldConversationStopActionCannotCancelReplacementResume() async throws {
        let first = Gate(), second = Gate(), h = try harness([first, second])
        let old = h.start(); await fulfillment(of: [first.entered], timeout: 3)
        let oldAction = ConversationStopAction(controller: h.controller, thread: h.f.thread, runtime: h.runtime)
        let replacement = h.start(); await fulfillment(of: [second.entered], timeout: 3)
        XCTAssertFalse(oldAction(), "A rendered old attempt cannot stop its replacement")
        first.release(); let oldStarted = await old.value
        XCTAssertFalse(oldStarted); joined(first); XCTAssertEqual(h.controller.pendingResumePreparations, 1)
        XCTAssertFalse(oldAction(), "The old caller's drain cannot rebind its token to the replacement")
        second.release(); let newStarted = await replacement.value
        XCTAssertTrue(newStarted, h.controller.agentPersistenceWarning ?? "Replacement Resume refused")
        joined(second); XCTAssertEqual(h.controller.pendingResumePreparations, 0)
    }
    func testAdmissionSuspensionRevokesAndJoinsBlockedResume() async throws {
        let gate = Gate(), h = try harness([gate]), operation = h.start()
        await fulfillment(of: [gate.entered], timeout: 3); h.controller.suspendAdmission()
        let entered = expectation(description: "Suspended Resume drain entered")
        h.joins.append(Task { @MainActor in entered.fulfill(); await h.controller.waitForResumePreparation(); h.joinReturned = true })
        await fulfillment(of: [entered], timeout: 3)
        try await Task.sleep(for: .milliseconds(100)); XCTAssertFalse(h.joinReturned)
        gate.release(); let started = await operation.value; await h.joins[0].value; h.controller.resumeAdmission()
        XCTAssertFalse(started); joined(gate); try unresumed(h)
    }
    func testSupersededSuccessAndErrorCannotResumeOrClearNewAttemptOrWarning() async throws {
        for fails in [false, true] {
            let first = Gate(fails: fails), second = Gate(), h = try harness([first, second])
            let old = h.start(); await fulfillment(of: [first.entered], timeout: 3)
            let newer = h.start(); await fulfillment(of: [second.entered], timeout: 3)
            h.controller.agentPersistenceWarning = "new request"
            first.release(); let oldStarted = await old.value
            XCTAssertFalse(oldStarted); joined(first); try unresumed(h)
            XCTAssertEqual(h.controller.pendingResumePreparations, 1)
            XCTAssertEqual(h.controller.agentPersistenceWarning, "new request")
            second.release(); let newStarted = await newer.value
            XCTAssertTrue(newStarted, h.controller.agentPersistenceWarning ?? "New Resume refused")
            joined(second); XCTAssertEqual(h.controller.pendingResumePreparations, 0)
            try await h.close()
        }
    }
    func testRawRuntimeBytesChangeRejectsSemanticallyIdenticalCheckpoint() async throws { try await stale { h in
        try h.save { h.record.runtimeStateData = Data(" \n".utf8) + (h.record.runtimeStateData ?? Data()) }
        XCTAssertNotNil(h.record.runtimeState)
    } }
    func testFailedRecordStatusAndErrorAreNotRewrittenByStaleSuccess() async throws { try await stale { h in
        try h.save { h.record.status = .failed; h.record.lastError = "new failure owner" }
    } }
    func testSameIDRecordReplacementCannotBeResumedByOldWorker() async throws { try await stale { h in
        let session = try h.f.store.persistence.session(for: h.record.modelContext, operation: "replace admitted record")
        let replacement = AgentRunRecord(kind: h.record.kind, goal: h.record.goal, status: .pausedByUser, thread: h.f.thread)
        replacement.id = h.record.id; replacement.runtimeStateData = h.record.runtimeStateData
        replacement.scheduledTaskIDStorage = h.task.id; replacement.scheduledOccurrenceIDStorage = h.run.id
        try session.delete(h.record); try session.insert(replacement); try session.save(operation: "replace admitted record")
    } }
    func testRecordReparentRejectsBlockedSuccess() async throws { try await stale { h in
        let other = try h.f.store.createThread(mode: .local); try h.save { h.record.thread = other }
    } }
    func testAdmittedTombstoneRebindRejectsBlockedSuccess() async throws { try await stale { h in
        try h.save { h.turn.admittedRunID = UUID() }
    } }
    func testRawGrantReplacementRejectsSuccessAndSuppressesStaleError() async throws {
        for fails in [false, true] { try await stale(fails: fails) { h in
            try h.save { h.task.computerGrantData = Data(" \n".utf8) + (h.task.computerGrantData ?? Data()) }
            XCTAssertNotNil(try ScheduledComputerGrant.decode(h.task.computerGrantData))
        } }
    }
    func testRawAccessAndReviewedContractReplacementRejectBlockedSuccess() async throws {
        for access in [false, true] { try await stale { h in try h.save {
            if access { h.run.accessConfigurationData = Data([1]) }
            else { h.run.reviewedTaskContractData = Data([1]) }
        } } }
    }
    func testTaskOwnerReparentRejectsBlockedSuccess() async throws { try await stale { h in
        let other = try h.f.store.createThread(mode: .local); try h.save { h.task.thread = other }
    } }
    func testPromptAndMediaEditsRejectBlockedSuccess() async throws {
        for media in [false, true] { try await stale { h in try h.save {
            if media { h.turn.imagePaths = ["replacement"] } else { h.turn.prompt += " replacement" }
        } } }
    }
    func testModelChoiceChangeRejectsBlockedSuccess() async throws { try await stale { h in
        try h.save { h.f.thread.modelChoiceData = Data([1]) }
    } }
    func testSettingsChangeRejectsBlockedSuccess() async throws { try await stale { h in
        try h.save { h.f.thread.temperature += 0.1 }
    } }
    func testRuntimePersistenceOwnerReplacementRejectsBlockedSuccess() async throws { try await stale { h in
        XCTAssertNil(h.runtime.chatAccess)
        h.runtime.chatAccess = h.f.store.persistence
    } }
    func testFullLoadedModelMetadataChangeWithSameIDRejectsBlockedSuccess() async throws { try await stale { h in
        let changed = h.changedModel("loaded metadata changed")
        XCTAssertEqual(changed.id, h.model.id); XCTAssertNotEqual(changed, h.model)
        h.runtime.engine._installLoadedMetadataForTesting(changed, tokensPerSecond: 1, simulatesLoadedContainer: true)
    } }
    func testFullSelectedModelMetadataChangeWithSameIDRejectsBlockedSuccess() async throws { try await stale { h in
        let changed = h.changedModel("selected metadata changed")
        XCTAssertEqual(changed.id, h.model.id); XCTAssertNotEqual(changed, h.model)
        h.selectedModel = changed; XCTAssertEqual(h.runtime.engine.loadedModel, h.model)
    } }
    func testRouteRevisionAndRoutingOwnerReplacementRejectBlockedSuccess() async throws {
        for replace in [false, true] { try await stale { h in
            if replace { h.controller.modelRouting = h.controller.modelRouting } else { h.routeRevision += 1 }
        } }
    }
    func testPermissionRevocationRejectsBlockedSuccess() async throws { try await stale { h in h.permissions.ready = false } }
    func testSavedChatErasureRejectsSuccessAndSuppressesStaleError() async throws {
        for fails in [false, true] { try await stale(fails: fails) { h in _ = try h.f.store.delete([h.f.thread]) } }
    }
    func testResumeSaveRefusalRetainsAdmittedIDsAndExecutionClock() async throws {
        let gate = Gate(), h = try harness([gate]), operation = h.start()
        await fulfillment(of: [gate.entered], timeout: 3)
        let date = h.run.executionDate, prompt = h.turn.prompt, originalState = h.record.runtimeState
        h.f.store.persistence.simulateSaveFailure(operation: "save chat turn")
        gate.release(); let started = await operation.value
        XCTAssertFalse(started); joined(gate); try unresumed(h)
        XCTAssertEqual(h.record.status, .pausedByUser); XCTAssertEqual(h.record.runtimeState?.task, originalState?.task)
        XCTAssertEqual(h.turn.admittedRunID, h.record.id); XCTAssertEqual(h.run.agentRunID, h.record.id)
        XCTAssertEqual(h.run.executionDate, date); XCTAssertEqual(h.turn.prompt, prompt)
        XCTAssertEqual(try h.savedRecords().map(\.id), [h.record.id])
    }
    func testActualRuntimeLoadStaleSuccessAndErrorCannotRewriteChangedCheckpoint() async throws {
        for fails in [false, true] {
            let identity = Gate(), load = Gate(fails: fails), h = try harness([identity], loadGate: load)
            let operation = h.start(); await fulfillment(of: [identity.entered], timeout: 3); identity.release()
            await fulfillment(of: [load.entered], timeout: 3)
            XCTAssertEqual(h.controller.pendingResumePreparations, 1); XCTAssertTrue(h.runtime.runtimeOperationActive)
            try h.save { h.record.status = .failed; h.record.lastError = "new owner during model load" }
            h.controller.agentPersistenceWarning = "new load warning"
            let expected = try h.savedRecords()
            load.release(); let started = await operation.value
            XCTAssertFalse(started); joined(identity); joined(load)
            XCTAssertEqual(try h.savedRecords(), expected)
            XCTAssertEqual(h.controller.agentPersistenceWarning, "new load warning")
            XCTAssertFalse(h.runtime.runtimeOperationActive); XCTAssertFalse(h.runtime.runSupervisor.hasActiveRun)
            XCTAssertEqual(h.controller.pendingResumePreparations, 0); try unresumed(h)
            try await h.close()
        }
    }
    func testStopJoinsActualRuntimeLoadBeforeResumePreparationCanExit() async throws {
        let identity = Gate(), load = Gate(), h = try harness([identity], loadGate: load), operation = h.start()
        let checkpoint = h.record.runtimeStateData
        await fulfillment(of: [identity.entered], timeout: 3); identity.release()
        await fulfillment(of: [load.entered], timeout: 3)
        let entered = expectation(description: "Stop while model load entered")
        h.joins.append(Task { @MainActor in entered.fulfill(); await h.controller.stopAndWait(using: h.runtime); h.joinReturned = true })
        await fulfillment(of: [entered], timeout: 3)
        try await Task.sleep(for: .milliseconds(100)); XCTAssertFalse(h.joinReturned)
        XCTAssertEqual(load.snapshot.exits, 0); XCTAssertEqual(h.controller.pendingResumePreparations, 1)
        load.release(); let started = await operation.value; await h.joins[0].value
        XCTAssertFalse(started); XCTAssertTrue(h.joinReturned); joined(identity); joined(load)
        XCTAssertFalse(h.runtime.runtimeOperationActive); XCTAssertFalse(h.runtime.runSupervisor.hasActiveRun)
        XCTAssertEqual(h.controller.pendingResumePreparations, 0); try unresumed(h)
        XCTAssertEqual(h.record.runtimeStateData, checkpoint, "Stop restores only its unchanged owned preparation checkpoint")
        XCTAssertEqual(h.record.status, .pausedByUser, "Stop before admission retains the original Resume affordance")
    }

    func testCancellationAndSuspensionDuringActualLoadRestoreOwnedResumeCheckpointAndJoin() async throws {
        for suspended in [false, true] {
            let identity = Gate(), load = Gate(), h = try harness([identity], loadGate: load), operation = h.start()
            let checkpoint = h.record.runtimeStateData
            await fulfillment(of: [identity.entered], timeout: 3); identity.release()
            await fulfillment(of: [load.entered], timeout: 3)
            h.controller.agentPersistenceWarning = "new warning while preparation cancels"
            if suspended { h.controller.suspendAdmission() } else { operation.cancel() }
            let entered = expectation(description: "Cancelled load checkpoint join entered")
            h.joins.append(Task { @MainActor in entered.fulfill(); await h.controller.waitForResumePreparation(); h.joinReturned = true })
            await fulfillment(of: [entered], timeout: 3)
            try await Task.sleep(for: .milliseconds(100)); XCTAssertFalse(h.joinReturned)
            load.release(); let started = await operation.value; await h.joins[0].value
            XCTAssertFalse(started); XCTAssertTrue(h.joinReturned); joined(identity); joined(load); try unresumed(h)
            XCTAssertEqual(h.record.runtimeStateData, checkpoint)
            XCTAssertEqual(h.record.status, .pausedByUser)
            XCTAssertEqual(h.controller.agentPersistenceWarning, "new warning while preparation cancels")
            XCTAssertEqual(h.controller.pendingResumePreparations, 0)
            if suspended { h.controller.resumeAdmission() }
            try await h.close()
        }
    }

    func testPreferredCanonicalApplicationRegistrationChangeRejectsBlockedSuccessAndError() async throws {
        for fails in [false, true] { try await stale(fails: fails) { h in
            h.registration.url = h.f.directory.appendingPathComponent("Replaced.app")
        } }
    }

    func testPreferredApplicationRegistrationChangeDuringActualLoadRejectsAdmission() async throws {
        let identity = Gate(), load = Gate(), h = try harness([identity], loadGate: load), operation = h.start()
        await fulfillment(of: [identity.entered], timeout: 3); identity.release()
        await fulfillment(of: [load.entered], timeout: 3)
        h.registration.url = h.f.directory.appendingPathComponent("Replaced-during-load.app")
        h.controller.agentPersistenceWarning = "new app registration warning"
        let expected = try h.savedRecords()
        load.release(); let started = await operation.value
        XCTAssertFalse(started); joined(identity); joined(load); try unresumed(h)
        XCTAssertEqual(try h.savedRecords(), expected, "Changed application authority cannot mutate the prepared record")
        XCTAssertEqual(h.controller.agentPersistenceWarning, "new app registration warning")
        XCTAssertEqual(h.controller.pendingResumePreparations, 0)
    }

    func testConversationStopAfterOwnedLoadJoinsFinalFolderProbeAndRestoresAgentCheckpoint() async throws {
        let load = Gate(), folder = Gate(), h = try harness([], loadGate: load, folderGate: folder)
        try h.useAgentWorkspace()
        let checkpoint = h.record.runtimeStateData, operation = h.start()
        await fulfillment(of: [load.entered], timeout: 3); load.release()
        await fulfillment(of: [folder.entered], timeout: 3)
        XCTAssertEqual(h.runtime.engine.loadedModel, h.model)
        XCTAssertEqual(h.record.status, .recovering)
        XCTAssertNil(h.controller.activeHandle)
        let action = ConversationStopAction(controller: h.controller, thread: h.f.thread, runtime: h.runtime)
        XCTAssertTrue(action())
        let entered = expectation(description: "Post-load folder Stop join entered")
        h.joins.append(Task { @MainActor in entered.fulfill(); await h.controller.waitForResumePreparation(); h.joinReturned = true })
        await fulfillment(of: [entered], timeout: 3)
        try await Task.sleep(for: .milliseconds(100)); XCTAssertFalse(h.joinReturned)
        folder.release(); let started = await operation.value; await h.joins[0].value
        XCTAssertFalse(started); XCTAssertTrue(h.joinReturned); joined(load); joined(folder); try unresumed(h)
        XCTAssertEqual(h.record.runtimeStateData, checkpoint)
        XCTAssertEqual(h.record.status, .pausedByUser)
        XCTAssertEqual(h.controller.pendingResumePreparations, 0)
    }

    func testRawRecordStatusAndAuxiliaryBytesRejectBlockedSuccess() async throws {
        for field in 0..<3 { try await stale { h in try h.save {
            switch field {
            case 0: h.record.statusStorage = "unrecognized saved status"
            case 1: h.record.generationMetricsData = Data([2, 9, 3])
            default: h.record.comparisonStateData = Data([3, 9, 2])
            }
        } } }
    }

    func testRecordModelMetadataAndRetryBudgetEditsRejectBlockedSuccess() async throws {
        for field in 0..<4 { try await stale { h in try h.save {
            switch field {
            case 0: h.record.modelDisplayName = "new saved display name"
            case 1: h.record.modelSourcePath = h.record.modelSourcePath.map { $0 + "/changed" }
            case 2: h.record.maximumAttempts += 1
            default: h.record.nextRetryAt = h.f.at(14, 0, 0)
            }
        } } }
    }

    func testOccurrenceStatusRevisionAndExecutionClockEditsRejectBlockedSuccess() async throws {
        for field in 0..<4 { try await stale { h in try h.save {
            switch field {
            case 0: h.run.statusStorage = ScheduledTaskRunStatus.failed.rawValue
            case 1: h.run.computerGrantRevision = UUID()
            case 2: h.run.executionDate = h.f.at(14, 0, 0)
            default: h.run.executionTimeZone = "Asia/Manila"
            }
        } } }
    }

    func testTaskStatusAndRequestScheduleEditsRejectBlockedSuccess() async throws {
        for field in 0..<3 { try await stale { h in try h.save {
            switch field {
            case 0: h.task.stateStorage = ScheduledTaskState.paused.rawValue
            case 1: h.turn.scheduledFor = h.f.at(14, 0, 0)
            default: h.task.instructions += " changed after review"
            }
        } } }
    }

    func testSameIDOccurrenceReplacementRejectsBlockedSuccess() async throws { try await stale { h in
        let session = try h.f.store.persistence.session(for: h.run.modelContext, operation: "replace saved occurrence")
        let replacement = ScheduledTaskRun(scheduledFor: h.run.scheduledFor, status: .paused,
            targetThreadID: h.f.thread.id, queuedTurnID: h.turn.id)
        replacement.id = h.run.id
        replacement.modeStorage = h.run.modeStorage; replacement.requiresComputer = h.run.requiresComputer
        replacement.computerGrantRevision = h.run.computerGrantRevision
        replacement.requiredComputerBundleIdentifier = h.run.requiredComputerBundleIdentifier
        replacement.agentRunID = h.record.id; replacement.task = h.task
        try session.delete(h.run); try session.insert(replacement)
        try session.save(operation: "replace saved occurrence")
    } }

    func testSameIDAdmittedTombstoneReplacementRejectsBlockedSuccess() async throws { try await stale { h in
        let session = try h.f.store.persistence.session(for: h.turn.modelContext, operation: "replace saved tombstone")
        let replacement = QueuedTurn(prompt: h.turn.prompt, scheduledFor: h.turn.scheduledFor, thread: h.f.thread)
        replacement.id = h.turn.id; replacement.admittedRunID = h.record.id
        try session.delete(h.turn); try session.insert(replacement)
        try session.save(operation: "replace saved tombstone")
    } }

    func testIncompleteCheckpointBytesSurviveOwnedModelLoadFailure() async throws {
        let identity = Gate(), load = Gate(fails: true), h = try harness([identity], loadGate: load)
        let bytes = Data(" \n".utf8) + (h.record.runtimeStateData ?? Data())
        try h.save { h.record.status = .incomplete; h.record.runtimeStateData = bytes }
        let operation = h.start()
        await fulfillment(of: [identity.entered], timeout: 3); identity.release()
        await fulfillment(of: [load.entered], timeout: 3); load.release()
        let started = await operation.value
        XCTAssertFalse(started); joined(identity); joined(load); try unresumed(h)
        XCTAssertEqual(h.record.status, .incomplete)
        XCTAssertEqual(h.record.runtimeStateData, bytes, "Preparation failure retains the exact durable unfinished checkpoint")
        XCTAssertEqual(h.turn.admittedRunID, h.record.id); XCTAssertEqual(h.run.agentRunID, h.record.id)
        XCTAssertEqual(h.controller.pendingResumePreparations, 0)
    }

    func testActualRuntimeOwnedLoadSuccessResumesSameAdmittedRecord() async throws {
        let identity = Gate(), load = Gate(), h = try harness([identity], loadGate: load), operation = h.start()
        await fulfillment(of: [identity.entered], timeout: 3); identity.release()
        await fulfillment(of: [load.entered], timeout: 3)
        let date = h.run.executionDate
        XCTAssertEqual(h.controller.pendingResumePreparations, 1); try unresumed(h)
        load.release(); let started = await operation.value
        XCTAssertTrue(started, h.controller.agentPersistenceWarning ?? h.record.lastError ?? "Owned load Resume refused")
        joined(identity); joined(load)
        XCTAssertEqual(h.runtime.engine.loadedModel, h.model)
        XCTAssertEqual(h.turn.admittedRunID, h.record.id); XCTAssertEqual(h.run.agentRunID, h.record.id)
        XCTAssertEqual(h.run.executionDate, date)
        XCTAssertEqual(try h.savedRecords().map(\.id), [h.record.id])
        XCTAssertEqual(h.controller.pendingResumePreparations, 0)
    }

    func testRejectedLoadEpochRestoresOnlyUnchangedOwnedPreparationCheckpoint() async throws {
        let identity = Gate(), load = Gate(fails: true), h = try harness([identity], loadGate: load)
        let bytes = Data(" \n".utf8) + (h.record.runtimeStateData ?? Data())
        try h.save { h.record.runtimeStateData = bytes }
        let operation = h.start()
        await fulfillment(of: [identity.entered], timeout: 3); identity.release()
        await fulfillment(of: [load.entered], timeout: 3)
        let revision = h.runtime.engine.modelLifecycleRevision
        let wakeup = RuntimeMonitorWakeup { _ = h.runtime.engine.modelLifecycleRevision }
        h.joins.append(Task { @MainActor in await h.runtime.engine.unload() })
        await wakeup.wait(until: Date().addingTimeInterval(3))
        XCTAssertEqual(h.runtime.engine.modelLifecycleRevision, revision &+ 1)
        XCTAssertEqual(load.snapshot.exits, 0, "The entered model worker is retained during unload")
        h.controller.agentPersistenceWarning = "new warning while model unwinds"
        load.release(); let started = await operation.value; await h.joins[0].value
        XCTAssertFalse(started); joined(identity); joined(load); try unresumed(h)
        XCTAssertEqual(h.record.runtimeStateData, bytes, "Rejected runtime proof can compensate its exact unchanged checkpoint without admitting work")
        XCTAssertEqual(h.record.status, .pausedByUser, "An owned load unwind cannot strand Resume in Recovering")
        XCTAssertEqual(h.controller.agentPersistenceWarning, "new warning while model unwinds")
        XCTAssertEqual(h.controller.pendingResumePreparations, 0)
        XCTAssertFalse(h.runtime.engine.isModelLoaded)
    }

    func testSameMetadataModelLifecycleReplacementRejectsBlockedSuccessAndError() async throws {
        for fails in [false, true] {
            let gate = Gate(fails: fails), h = try harness([gate]), operation = h.start()
            await fulfillment(of: [gate.entered], timeout: 3)
            let revision = h.runtime.engine.modelLifecycleRevision
            await h.runtime.engine.unload()
            h.runtime.engine._installLoadedMetadataForTesting(h.model, tokensPerSecond: 1, simulatesLoadedContainer: true)
            XCTAssertEqual(h.runtime.engine.loadedModel, h.model)
            XCTAssertTrue(h.runtime.engine.isModelLoaded)
            XCTAssertNotEqual(h.runtime.engine.modelLifecycleRevision, revision)
            h.controller.agentPersistenceWarning = "new runtime owner warning"
            let expected = try h.savedRecords()
            gate.release(); let started = await operation.value
            XCTAssertFalse(started); joined(gate); try unresumed(h)
            XCTAssertEqual(try h.savedRecords(), expected)
            XCTAssertEqual(h.controller.agentPersistenceWarning, "new runtime owner warning")
            XCTAssertEqual(h.controller.pendingResumePreparations, 0)
            try await h.close()
        }
    }

    func testRejectedResumeStartRestoresExactNoncanonicalCheckpointBytes() async throws {
        let gate = Gate(), h = try harness([gate])
        let bytes = Data(" \n".utf8) + (h.record.runtimeStateData ?? Data())
        try h.save { h.record.runtimeStateData = bytes }
        XCTAssertNotNil(h.record.runtimeState)
        let before = try h.savedRecords()
        h.f.store.persistence.simulateSaveFailure(operation: "save chat turn")
        let operation = h.start()
        await fulfillment(of: [gate.entered], timeout: 3); gate.release()
        let started = await operation.value
        XCTAssertFalse(started); joined(gate); try unresumed(h)
        XCTAssertEqual(h.record.runtimeStateData, bytes, "A synchronous start refusal restores the exact saved checkpoint bytes")
        XCTAssertEqual(h.record.status, .pausedByUser)
        XCTAssertEqual(try h.savedRecords(), before, "A refused start must retain raw status, dates, errors, budgets and all saved bytes")
        XCTAssertEqual(h.turn.admittedRunID, h.record.id); XCTAssertEqual(h.run.agentRunID, h.record.id)
        XCTAssertEqual(h.controller.pendingResumePreparations, 0)
    }

    func testOwnedNativeWindowValidationFailureRecordsRefusalAfterExactDisarmAndJoins() async throws {
        let gate = Gate(fails: true), h = try harness([], nativeGate: gate)
        try await h.useOrdinaryWindowWorkspace()
        let checkpoint = h.record.runtimeStateData, operation = h.start()
        await fulfillment(of: [gate.entered], timeout: 3)
        XCTAssertEqual(h.controller.pendingResumePreparations, 1); try unresumed(h)
        h.controller.agentPersistenceWarning = "new warning while window validation fails"
        gate.release(); let started = await operation.value
        XCTAssertFalse(started); joined(gate); try unresumed(h)
        XCTAssertNil(h.runtime.computerUse.target(for: h.f.thread.runtimeDescriptor))
        XCTAssertEqual(h.record.lastError, ComputerUseError.targetUnavailable.localizedDescription)
        XCTAssertEqual(h.record.status, .pausedByUser); XCTAssertEqual(h.record.runtimeStateData, checkpoint)
        XCTAssertEqual(h.controller.agentPersistenceWarning, "new warning while window validation fails")
        XCTAssertEqual(h.permissions.requests, 0)
        XCTAssertEqual(h.controller.pendingResumePreparations, 0)
    }

    func testOwnedPermissionRefusalPreservesReasonWithoutPromptOrNativeValidation() async throws {
        for armed in [false, true] {
            let gate = Gate(), h = try harness([], nativeGate: gate)
            try await h.useOrdinaryWindowWorkspace()
            if !armed { h.runtime.computerUse.disarm(for: h.f.thread.runtimeDescriptor) }
            try h.save { h.f.thread.contextTokens = 293 }
            h.permissions.ready = false
            let started = await h.start().value
            XCTAssertFalse(started); try unresumed(h)
            XCTAssertNil(h.runtime.computerUse.target(for: h.f.thread.runtimeDescriptor))
            XCTAssertEqual(h.record.lastError, RuntimeCoordinator.ComputerResumeError.permissionRequired.localizedDescription)
            XCTAssertEqual(h.record.status, .pausedByUser)
            XCTAssertEqual(h.permissions.requests, 0)
            XCTAssertEqual(h.f.thread.contextTokens, 0, "Only this synchronous permission refusal owns the context meter reset")
            XCTAssertEqual(gate.snapshot.entries, 0, "Denied permissions fail before consulting the selected window")
            XCTAssertEqual(h.controller.pendingResumePreparations, 0)
            try await h.close()
        }
    }

    func testExternalNativeDisarmReplacementAndIdenticalRearmRejectLateValidationSuccessAndErrorWithoutRefusalMutation() async throws {
        for fails in [false, true] {
            for replacement in 0..<3 {
                let gate = Gate(fails: fails), h = try harness([], nativeGate: gate)
                try await h.useOrdinaryWindowWorkspace()
                let operation = h.start()
                await fulfillment(of: [gate.entered], timeout: 3)
                switch replacement {
                case 0: h.runtime.computerUse.disarm(for: h.f.thread.runtimeDescriptor)
                case 1: try await h.armWindow(Harness.window(294))
                default: try await h.armWindow(Harness.window())
                }
                h.controller.agentPersistenceWarning = "new selected-window owner warning"
                let expected = try h.savedRecords()
                gate.release(); let started = await operation.value
                XCTAssertFalse(started); joined(gate); try unresumed(h)
                XCTAssertEqual(try h.savedRecords(), expected, "No owned-revocation receipt exists for an external selection change")
                XCTAssertEqual(h.controller.agentPersistenceWarning, "new selected-window owner warning")
                switch replacement {
                case 0: XCTAssertNil(h.runtime.computerUse.target(for: h.f.thread.runtimeDescriptor))
                case 1: XCTAssertEqual(h.runtime.computerUse.target(for: h.f.thread.runtimeDescriptor), Harness.window(294))
                default: XCTAssertEqual(h.runtime.computerUse.target(for: h.f.thread.runtimeDescriptor), Harness.window())
                }
                XCTAssertEqual(h.controller.pendingResumePreparations, 0)
                try await h.close()
            }
        }
    }

    func testOwnedNativeRevocationReceiptCannotAdoptChangedSavedRecordPermissionsOrMeter() async throws {
        for changedField in 0..<3 {
            let gate = Gate(fails: true), h = try harness([], nativeGate: gate)
            try await h.useOrdinaryWindowWorkspace()
            try h.save { h.f.thread.contextTokens = 293 }
            let operation = h.start()
            await fulfillment(of: [gate.entered], timeout: 3)
            switch changedField {
            case 0: try h.save { h.record.status = .failed; h.record.lastError = "new saved failure during validation" }
            case 1: h.permissions.ready = false
            default: try h.save { h.f.thread.contextTokens = 0 }
            }
            h.controller.agentPersistenceWarning = "new window validation warning"
            let expected = try h.savedRecords()
            gate.release(); let started = await operation.value
            XCTAssertFalse(started); joined(gate); try unresumed(h)
            XCTAssertEqual(try h.savedRecords(), expected, "The exact native receipt cannot refresh changed saved input or permission")
            XCTAssertEqual(h.controller.agentPersistenceWarning, "new window validation warning")
            XCTAssertNil(h.runtime.computerUse.target(for: h.f.thread.runtimeDescriptor))
            XCTAssertEqual(h.controller.pendingResumePreparations, 0)
            try await h.close()
        }
    }

    // Qa12: reuse the admitted-record fixture and the exact lifecycle callback
    // factories exercised by ContentViewPreparationLifecycleTests. This is not
    // rendered ContentView/native GUI coverage; the UI-only erase tail is replaced.
    @MainActor private final class Lifecycle {
        let h: Harness
        let scheduler: ScheduledTaskCoordinator
        let delegate: ApplicationDelegate
        var replies: [Bool] = []
        var errors: [String] = []
        var busy = false
        var erased = false
        var erasedIDs: Set<ChatRuntimeIdentity> = []
        var eraseOperation: Task<String, Error>?
        var quitRequested = false
        private var quitJoiners: [CheckedContinuation<Void, Never>] = []
        let replied = XCTestExpectation(description: "Registered Resume Quit replied")
        init(_ h: Harness) {
            self.h = h
            let lane = ScheduledTaskCoordinator.Lane(runtime: h.runtime, controller: h.controller)
            scheduler = ScheduledTaskCoordinator(store: h.f.store, environment: .init(
                lane: { _ in lane }, model: { _ in h.model }), calendar: h.f.calendar,
                defaults: MemoryOnlyTestDefaults(), managesPower: false, clock: { h.f.controls.now })
            delegate = ApplicationDelegate(terminationReplyTimeout: .seconds(10),
                backgroundProcesses: TerminalBackgroundProcesses(storageURL: h.f.directory.appendingPathComponent("ResumeQuitChildren.json")))
        }
        var actions: ContentViewLifecycleActions {
            .init(store: h.f.store, lanes: [(h.controller, h.runtime)], scheduler: scheduler, knowledge: nil)
        }
        func quit() {
            actions.installQuitHandlers(on: delegate) { [self] in errors.append($0) }
            quitRequested = true
            XCTAssertEqual(delegate.beginTermination { [self] approved in
                XCTAssertEqual(h.gates[0].snapshot.exits, 1, "Quit approval follows the signing worker exit")
                XCTAssertEqual(h.controller.pendingResumePreparations, 0, "Quit approval follows the Resume caller join")
                replies.append(approved); replied.fulfill()
                let pending = quitJoiners; quitJoiners.removeAll()
                for waiter in pending { waiter.resume() }
            }, .terminateLater)
        }
        func erase() {
            let action = ContentViewLifecycleActions.eraseAllChatsAction(actions: { [self] in actions }, begin: { [self] in
                guard !busy else { return false }; busy = true; return true
            }, end: { [self] in busy = false }, didErase: { [self] ids, _ in
                XCTAssertEqual(h.gates[0].snapshot.exits, 1, "Private erase completion follows the signing worker exit")
                XCTAssertEqual(h.controller.pendingResumePreparations, 0, "Private erase completion follows the Resume caller join")
                erased = true; erasedIDs = Set(ids)
                return "Private Resume store erased"
            })
            eraseOperation = Task { @MainActor in try await action.perform(true) }
        }
        func close() async {
            for gate in h.gates { gate.release() }
            for operation in h.operations { _ = await operation.value }
            if let eraseOperation { _ = try? await eraseOperation.value }
            if quitRequested && replies.isEmpty {
                await withCheckedContinuation { quitJoiners.append($0) }
            }
            await scheduler.waitForPreparation()
        }
    }

    private func registeredResumeLifecycle(erasing: Bool) async throws {
        for fails in [false, true] {
            let gate = Gate(fails: fails), h = try harness([gate]), lifecycle = Lifecycle(h)
            // Added after the fixture teardown: XCTest executes this join first.
            addTeardownBlock { @MainActor in await lifecycle.close() }
            let temporary = try h.f.store.createThread(mode: .temporary)
            let deletedIDs: Set<ChatRuntimeIdentity> = [h.f.thread.runtimeDescriptor.identity, temporary.runtimeDescriptor.identity]
            let checkpoint = h.record.runtimeStateData, executionDate = h.run.executionDate
            let executionZone = h.run.executionTimeZone, recordID = h.record.id
            let operation = h.start()
            await fulfillment(of: [gate.entered], timeout: 3)
            XCTAssertEqual(h.controller.pendingResumePreparations, 1)
            XCTAssertTrue(h.controller.presentationIsPreparing(thread: h.f.thread, using: h.runtime))
            XCTAssertNotNil(h.controller.presentationRunControlToken(for: h.f.thread, using: h.runtime))
            XCTAssertEqual(h.record.status, .pausedByUser); try unresumed(h)
            let suspended = RuntimeMonitorWakeup { _ = h.controller.admissionSuspended }
            if erasing { lifecycle.erase() } else { lifecycle.quit() }
            await suspended.wait(until: Date().addingTimeInterval(3))
            XCTAssertTrue(h.controller.admissionSuspended)
            XCTAssertFalse(h.controller.presentationIsPreparing(thread: h.f.thread, using: h.runtime),
                "The registered lifecycle callback revokes publication before its teardown awaits")
            XCTAssertNil(h.controller.presentationRunControlToken(for: h.f.thread, using: h.runtime))
            XCTAssertEqual(h.controller.pendingResumePreparations, 1, "Revocation retains blocked Resume ownership until join")
            XCTAssertEqual(gate.snapshot.entries, 1); XCTAssertEqual(gate.snapshot.exits, 0)
            XCTAssertEqual(gate.snapshot.timeouts, 0)
            XCTAssertTrue(lifecycle.replies.isEmpty); XCTAssertFalse(lifecycle.erased)
            XCTAssertFalse(h.f.store.isErasingChats)
            XCTAssertEqual(lifecycle.busy, erasing)
            XCTAssertEqual(h.runtime.updateAdmissionSuspended, !erasing)
            do { try await lifecycle.scheduler.runNow(h.task); XCTFail("Lifecycle scheduler admission must already be closed") }
            catch { XCTAssertTrue(error is CancellationError) }
            // A separately attempted Resume is refused without dispatching a
            // second query or stealing the blocked admitted record's ownership.
            let rejected = await h.start().value
            XCTAssertFalse(rejected); XCTAssertEqual(gate.snapshot.entries, 1)
            XCTAssertEqual(h.controller.pendingResumePreparations, 1)
            try h.save {
                h.task.title = "replacement Resume lifecycle title"
                h.record.lastError = "replacement saved Resume state"
            }
            h.controller.agentPersistenceWarning = "replacement Resume lifecycle warning"
            let expected = try h.savedRecords()
            let before = try h.f.saved { context in
                (try context.fetchCount(FetchDescriptor<ChatThread>()),
                 try context.fetchCount(FetchDescriptor<QueuedTurn>()),
                 try context.fetchCount(FetchDescriptor<ScheduledTaskRun>()))
            }
            XCTAssertEqual(before.0, 1); XCTAssertEqual(before.1, 1); XCTAssertEqual(before.2, 1)
            XCTAssertEqual(try h.savedRecords().map(\.id), [recordID])
            XCTAssertTrue(h.f.store.threads.contains { $0 === temporary })
            XCTAssertEqual(h.turn.admittedRunID, recordID); XCTAssertEqual(h.run.agentRunID, recordID)
            XCTAssertEqual(h.run.executionDate, executionDate); XCTAssertEqual(h.run.executionTimeZone, executionZone)
            XCTAssertTrue(lifecycle.replies.isEmpty); XCTAssertFalse(lifecycle.erased)
            XCTAssertFalse(h.f.store.isErasingChats, "Private rows remain saved while the actual Resume signing worker is blocked")
            gate.release()
            let started = await operation.value
            XCTAssertFalse(started); joined(gate)
            if erasing {
                let message = try await lifecycle.eraseOperation!.value
                XCTAssertEqual(message, "Private Resume store erased")
                XCTAssertTrue(lifecycle.erased); XCTAssertFalse(lifecycle.busy)
                XCTAssertEqual(lifecycle.erasedIDs, deletedIDs)
                XCTAssertTrue(h.f.store.threads.isEmpty); XCTAssertTrue(h.f.store.archivedThreads.isEmpty)
                let after = try h.f.saved { context in
                    (try context.fetchCount(FetchDescriptor<ChatThread>()),
                     try context.fetchCount(FetchDescriptor<QueuedTurn>()),
                     try context.fetchCount(FetchDescriptor<ScheduledTaskRun>()),
                     try context.fetchCount(FetchDescriptor<AgentRunRecord>()))
                }
                XCTAssertEqual(after.0, 0); XCTAssertEqual(after.1, 0); XCTAssertEqual(after.2, 0); XCTAssertEqual(after.3, 0)
                XCTAssertFalse(h.controller.admissionSuspended)
                let chat = try h.f.store.createThread(mode: .local)
                let task = ScheduledTask(title: "After Resume erase", instructions: "After Resume erase", firstRunAt: h.f.at(14,17,0),
                    recurrence: .once, destination: .thisChat, origin: .user)
                let session = try h.f.store.persistence.session(for: chat.modelContext, operation: "prove Resume erase admission restored")
                try session.insert(task); task.thread = chat
                try session.save(operation: "prove Resume erase admission restored")
                XCTAssertNotNil(lifecycle.scheduler.nextMonitorDeadline)
            } else {
                await fulfillment(of: [lifecycle.replied], timeout: 3)
                XCTAssertEqual(lifecycle.replies, [true]); XCTAssertTrue(lifecycle.errors.isEmpty)
                XCTAssertFalse(h.f.store.threads.contains { $0 === temporary })
                XCTAssertEqual(try h.savedRecords(), expected, "Success/error unwind preserves replacement saved state and exact checkpoint bytes")
                XCTAssertEqual(h.record.status, .pausedByUser); XCTAssertEqual(h.record.runtimeStateData, checkpoint)
                XCTAssertEqual(h.task.title, "replacement Resume lifecycle title")
                XCTAssertEqual(h.turn.admittedRunID, recordID); XCTAssertEqual(h.run.agentRunID, recordID)
                XCTAssertEqual(h.run.executionDate, executionDate); XCTAssertEqual(h.run.executionTimeZone, executionZone)
                XCTAssertTrue(h.controller.admissionSuspended); XCTAssertTrue(h.runtime.updateAdmissionSuspended)
                XCTAssertTrue(h.runtime.engine.isModelLifecycleFullyReleased)
            }
            XCTAssertEqual(h.controller.pendingResumePreparations, 0)
            XCTAssertEqual(h.controller.agentPersistenceWarning, "replacement Resume lifecycle warning")
            XCTAssertEqual(h.runtime.engine._generationStreamStartCountForTesting, 0)
            XCTAssertNil(h.controller.activeHandle)
            XCTAssertEqual(try h.f.saved { try $0.fetchCount(FetchDescriptor<StoredMessage>()) }, 0)
            await lifecycle.close(); try await h.close()
        }
    }

    func testRegisteredContentViewQuitJoinsBlockedAdmittedResumeSuccessAndErrorBeforeFinalization() async throws {
        try await registeredResumeLifecycle(erasing: false)
    }
    func testRegisteredContentViewEraseJoinsBlockedAdmittedResumeSuccessAndErrorBeforePrivateStoreErasure() async throws {
        try await registeredResumeLifecycle(erasing: true)
    }
}
