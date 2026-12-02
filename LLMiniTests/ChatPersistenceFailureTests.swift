import Foundation
import AppKit
import SwiftUI
import MLXLMCommon
import SwiftData
import XCTest
@testable import LLMini

/// Persistence failures use synthetic model streams and an isolated repository
/// fixture store. A fresh context checks saved evidence, not the live UI graph.
/// Retain SQLite fixtures until the test host joins; SwiftData may retain an
/// open store beyond a test method. Root removes inactive owned fixtures later.
final class ChatPersistenceFailureTests: XCTestCase {
    override class func setUp() {
        super.setUp()
        TestProcessRegistry.shared.install()
    }

    override func setUpWithError() throws {
        try super.setUpWithError()
        ProcessLifecycleEvidence.snapshot(name: name, phase: "before")
    }
    override func tearDown() async throws {
        await ProcessLifecycleEvidence.idle(name: name)
        try await super.tearDown()
    }

    @MainActor
    func testAuditA102FailedRunStopsTransferredBackgroundOwner() async throws {
        let fixture = try Fixture(council: false), engine = fixture.makeEngine()
        let producer = StalledGeneration()
        engine._installGGUFTestingRuntime { _, _, _, _ in producer.stream(initialText: "Pending final save") }
        let persistence = ChatPersistenceCoordinator(contexts: [fixture.context])
        let controller = ChatController(persistence: persistence)
        let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor())
        XCTAssertTrue(controller.send(prompt: "Start", images: [], videos: [], docs: [], thread: fixture.thread, runtime: runtime))
        for _ in 0..<100 where producer.counts.streams == 0 { try await Task.sleep(for: .milliseconds(10)) }
        let runID = try XCTUnwrap(controller.activeHandle?.id.uuid)
        let process = Process(), exit = FoundationProcessExit()
        TestProcessRegistry.shared.register(process)
        process.terminationHandler = { _ in exit.signal() }
        process.executableURL = URL(fileURLWithPath: "/bin/sleep"); process.arguments = ["60"]
        try process.run()
        let identity = try XCTUnwrap(TerminalBackgroundProcesses.Identity.capture(process.processIdentifier))
        let owner = TerminalBackgroundProcesses.Owner(runID: runID, taskID: fixture.thread.runRecords.first?.id,
            chatID: fixture.thread.id, chatScope: nil)
        XCTAssertTrue(TerminalBackgroundProcesses.shared.retain([identity], owner: owner))
        ProcessLifecycleEvidence.snapshot(name: #function, phase: "active")
        persistence.simulateSaveFailure(operation: "save finished agent run")
        producer.finish()
        for _ in 0..<300 where controller.isActive(thread: fixture.thread) { try await Task.sleep(for: .milliseconds(10)) }
        XCTAssertFalse(controller.isActive(thread: fixture.thread))
        XCTAssertFalse(identity.matches(), "Failed run must stop transferred background ownership before releasing its handle")
        _ = await TerminalBackgroundProcesses.shared.stop(runID: runID).value
        if identity.matches() { Darwin.kill(identity.pid, SIGKILL) }
        await exit.wait()
        await engine.unload()
    }

    @MainActor func testAuditA102ProducerFailureJoinsRealTerminalBackground() async throws { try await proveBackgroundCleanup("failure") }
    @MainActor func testAuditA102CancellationJoinsRealTerminalBackground() async throws { try await proveBackgroundCleanup("cancel") }
    @MainActor func testAuditA102PauseJoinsRealTerminalBackground() async throws { try await proveBackgroundCleanup("pause") }

    @MainActor private func proveBackgroundCleanup(_ ending: String) async throws {
        let fixture = try Fixture(council: false), engine = fixture.makeEngine()
        fixture.thread.agentMode = true
        fixture.thread.projectPath = fixture.directory.path
        try fixture.context.save()
        let producer = StalledGeneration()
        engine._installGGUFTestingRuntime { _, _, _, _ in producer.stream(initialText: "<think>Working") }
        let persistence = ChatPersistenceCoordinator(contexts: [fixture.context])
        let controller = ChatController(persistence: persistence)
        let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor())
        XCTAssertTrue(controller.send(prompt: "Work until interrupted", images: [], videos: [], docs: [], thread: fixture.thread, runtime: runtime))
        for _ in 0..<300 where producer.counts.streams == 0 { try await Task.sleep(for: .milliseconds(10)) }
        let handle = try XCTUnwrap(controller.activeHandle)
        let owner = TerminalBackgroundProcesses.Owner(runID: handle.id.uuid, taskID: fixture.thread.runRecords.first?.id,
            chatID: fixture.thread.id, chatScope: nil)
        let runner = try XCTUnwrap(TerminalRunner.bundledIfAvailable())
        let result = try await runner.run(rootURL: fixture.directory, workingDirectory: nil,
            command: "nohup /bin/sleep 900 >/dev/null 2>&1 & echo $! > owned.pid",
            useUserShell: false, backgroundOwner: owner)
        XCTAssertTrue(result.succeeded, result.transcript)
        let raw = try String(contentsOf: fixture.directory.appendingPathComponent("owned.pid"), encoding: .utf8)
        let pid = try XCTUnwrap(Int32(raw.trimmingCharacters(in: .whitespacesAndNewlines)))
        let identity = try XCTUnwrap(TerminalBackgroundProcesses.Identity.capture(pid))
        addTeardownBlock { @MainActor in
            await controller.stopAndWait(using: runtime)
            _ = await TerminalBackgroundProcesses.shared.stop(runID: owner.runID, taskID: owner.taskID).value
            await engine.unload()
        }
        ProcessLifecycleEvidence.snapshot(name: #function + ending, phase: "active")
        if ending == "failure" { producer.fail() }
        else if ending == "pause" { XCTAssertTrue(controller.pause(using: runtime)) }
        else { XCTAssertTrue(runtime.cancel(runID: handle.id)) }
        _ = try await runtime.wait(for: handle)
        XCTAssertFalse(controller.isActive(thread: fixture.thread))
        XCTAssertFalse(identity.matches(), ending)
        if ending == "pause" { XCTAssertEqual(fixture.thread.runRecords.first?.status, .pausedByUser) }
    }

    private final class StalledGeneration: @unchecked Sendable {
        private let lock = NSLock()
        private var continuation: AsyncThrowingStream<GGUFGenerationEvent, Error>.Continuation?
        private var streamCount = 0
        private var terminationCount = 0

        func stream(initialText: String) -> AsyncThrowingStream<GGUFGenerationEvent, Error> {
            AsyncThrowingStream { continuation in
                lock.lock()
                streamCount += 1
                self.continuation = continuation
                lock.unlock()
                continuation.onTermination = { [weak self] _ in
                    guard let self else { return }
                    self.lock.lock()
                    self.terminationCount += 1
                    self.lock.unlock()
                }
                continuation.yield(.chunk(initialText))
            }
        }

        func yield(_ text: String) {
            lock.lock()
            let continuation = continuation
            lock.unlock()
            continuation?.yield(.chunk(text))
        }

        func fail() {
            lock.lock(); let continuation = continuation; lock.unlock()
            continuation?.finish(throwing: NSError(domain: "AuditF2", code: 1))
        }

        func finish() {
            lock.lock()
            let continuation = continuation
            lock.unlock()
            continuation?.finish()
        }

        var counts: (streams: Int, terminations: Int) {
            lock.lock()
            defer { lock.unlock() }
            return (streamCount, terminationCount)
        }
    }

    @MainActor
    func testStalledStreamFlushesVisibleDirtyTextAndStopsSavingUntilMoreChanges() async throws {
        let fixture = try Fixture(council: false)
        let engine = fixture.makeEngine()
        let producer = StalledGeneration()
        let text = String(repeating: "Visible output. ", count: 1_200)
        engine._installGGUFTestingRuntime { _, _, _, _ in producer.stream(initialText: text) }
        var saves = 0
        let owner = ChatPersistenceCoordinator(contexts: [fixture.context], didSave: { saves += 1 })
        let controller = ChatController(persistence: owner)
        controller.streamCheckpointIntervalForTesting = .milliseconds(50)
        let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor())
        XCTAssertTrue(controller.send(prompt: "Start then wait.", images: [], videos: [], docs: [], thread: fixture.thread, runtime: runtime))
        var persistedWhileStalled = false
        for _ in 0..<200 {
            let verification = ModelContext(fixture.container)
            persistedWhileStalled = try verification.fetch(FetchDescriptor<StoredMessage>()).contains(where: {
                $0.role == "assistant" && $0.content.hasPrefix("Visible output.")
            })
            if persistedWhileStalled { break }
            try await Task.sleep(for: .milliseconds(10))
        }
        XCTAssertTrue(persistedWhileStalled, "No subsequent stream event should be needed to commit visible output")
        XCTAssertTrue(controller.isActive(thread: fixture.thread))
        XCTAssertEqual(controller.activeStreamCheckpointTimersForTesting, 1)
        let savedDirtyProgress = saves
        try await Task.sleep(for: .milliseconds(180))
        XCTAssertEqual(saves, savedDirtyProgress, "A waiting clean stream must not write on each timer tick")
        producer.finish()
        for _ in 0..<200 where controller.isActive(thread: fixture.thread) {
            try await Task.sleep(for: .milliseconds(10))
        }
        XCTAssertFalse(controller.isActive(thread: fixture.thread))
        XCTAssertEqual(controller.activeStreamCheckpointTimersForTesting, 0)
        let terminalSaves = saves
        try await Task.sleep(for: .milliseconds(120))
        XCTAssertEqual(saves, terminalSaves, "Cleanup must join the timer before exposing idle")
        await controller.stopAndWait(using: runtime)
        await engine.unload()
    }

    @MainActor
    func testStalledStreamCheckpointFailureCancelsProducerWithoutReplayAndJoinsTimer() async throws {
        let fixture = try Fixture(council: false)
        let engine = fixture.makeEngine()
        let producer = StalledGeneration()
        engine._installGGUFTestingRuntime { _, _, _, _ in
            producer.stream(initialText: String(repeating: "Preserved partial output. ", count: 800))
        }
        let owner = ChatPersistenceCoordinator(contexts: [fixture.context])
        let controller = ChatController(persistence: owner)
        controller.streamCheckpointIntervalForTesting = .milliseconds(50)
        let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor())
        owner.simulateSaveFailure(operation: "save streaming progress")
        XCTAssertTrue(controller.send(prompt: "Start then wait.", images: [], videos: [], docs: [], thread: fixture.thread, runtime: runtime))
        for _ in 0..<200 where controller.isActive(thread: fixture.thread) {
            try await Task.sleep(for: .milliseconds(10))
        }
        XCTAssertFalse(controller.isActive(thread: fixture.thread))
        XCTAssertEqual(controller.activeStreamCheckpointTimersForTesting, 0)
        XCTAssertEqual(producer.counts.streams, 1)
        XCTAssertEqual(producer.counts.terminations, 1)
        XCTAssertTrue(controller.agentPersistenceWarning?.contains("save streaming progress") == true)
        await controller.stopAndWait(using: runtime)
        await engine.unload()
        let verification = ModelContext(fixture.container)
        let saved = try XCTUnwrap(verification.fetch(FetchDescriptor<ChatThread>()).first)
        XCTAssertEqual(saved.runRecords.first?.status, .failed)
        XCTAssertTrue(saved.messages.contains(where: { $0.role == "assistant" && $0.content.hasPrefix("Preserved partial output.") }))
        XCTAssertFalse(saved.messages.contains(where: { $0.toolName == "agent_completed" }))
    }

    @MainActor
    func testSameContextReparentedRuntimeDestinationsAreNotMutatedOrCompleted() async throws {
        let fixture = try Fixture(council: false)
        let other = ChatThread(title: "Other chat")
        fixture.context.insert(other)
        try fixture.context.save()
        let engine = fixture.makeEngine()
        let producer = StalledGeneration()
        engine._installGGUFTestingRuntime { _, _, _, _ in
            producer.stream(initialText: String(repeating: "Original output. ", count: 1_200))
        }
        let owner = ChatPersistenceCoordinator(contexts: [fixture.context])
        let controller = ChatController(persistence: owner)
        controller.streamCheckpointIntervalForTesting = .milliseconds(100)
        let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor())
        XCTAssertTrue(controller.send(prompt: "Start then wait.", images: [], videos: [], docs: [], thread: fixture.thread, runtime: runtime))
        for _ in 0..<200 where !fixture.thread.messages.contains(where: { $0.role == "assistant" && !$0.content.isEmpty }) {
            try await Task.sleep(for: .milliseconds(10))
        }
        let message = try XCTUnwrap(fixture.thread.messages.first(where: { $0.role == "assistant" }))
        let record = try XCTUnwrap(fixture.thread.runRecords.first)
        let content = message.content
        let status = record.status
        let snapshot = record.runtimeStateData
        message.thread = other
        record.thread = other
        try fixture.context.save()
        producer.yield(String(repeating: "Must not overwrite a moved message. ", count: 1_000))
        for _ in 0..<200 where controller.isActive(thread: fixture.thread) {
            try await Task.sleep(for: .milliseconds(10))
        }
        XCTAssertFalse(controller.isActive(thread: fixture.thread))
        XCTAssertEqual(controller.activeStreamCheckpointTimersForTesting, 0)
        XCTAssertNotNil(controller.agentPersistenceWarning)
        XCTAssertEqual(message.content, content)
        XCTAssertEqual(record.status, status)
        XCTAssertEqual(record.runtimeStateData, snapshot)
        XCTAssertTrue(message.thread === other)
        XCTAssertTrue(record.thread === other)
        XCTAssertEqual(producer.counts.streams, 1)
        await controller.stopAndWait(using: runtime)
        await engine.unload()
        let verification = ModelContext(fixture.container)
        let saved = try XCTUnwrap(verification.fetch(FetchDescriptor<AgentRunRecord>()).first)
        XCTAssertEqual(saved.thread?.id, other.id)
        XCTAssertEqual(saved.status, status)
    }

    @MainActor
    func testOrdinaryChatFinalSaveFailureRetainsAnswerAndDurableFailedStatus() async throws {
        let fixture = try Fixture(council: false)
        let engine = fixture.makeEngine()
        let answer = "Completed text whose final metadata could not be saved."
        engine._installGGUFTestingRuntime { _, _, _, _ in
            AsyncThrowingStream { continuation in
                continuation.yield(.chunk(answer))
                continuation.finish()
            }
        }
        let owner = ChatPersistenceCoordinator(contexts: [fixture.context])
        let priorCompletion = StoredMessage(role: "tool", content: "The earlier task completed and remains accepted.")
        priorCompletion.toolName = "agent_completed"
        priorCompletion.toolSummary = "Earlier task finished"
        priorCompletion.toolOutcomeKindStorage = AgentRuntime.ToolOutcomeKind.succeeded.rawValue
        priorCompletion.toolRunIdentifier = UUID().uuidString.lowercased()
        let priorRunIdentifier = priorCompletion.toolRunIdentifier
        let session = try owner.session(for: fixture.context, operation: "previous completion fixture")
        try session.insert(priorCompletion)
        try session.mutate([fixture.thread, priorCompletion]) {
            priorCompletion.thread = fixture.thread
            fixture.thread.messages.append(priorCompletion)
        }
        try session.save(operation: "previous completion fixture")
        let controller = ChatController(persistence: owner)
        let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor())
        owner.simulateSaveFailure(operation: "save finished agent run")
        XCTAssertTrue(controller.send(
            prompt: "Answer once.", images: [], videos: [], docs: [],
            thread: fixture.thread, runtime: runtime
        ))
        for _ in 0..<300 where controller.isActive(thread: fixture.thread) {
            try await Task.sleep(for: .milliseconds(10))
        }
        XCTAssertFalse(controller.isActive(thread: fixture.thread))
        await controller.stopAndWait(using: runtime)
        await engine.unload()
        XCTAssertTrue(controller.agentPersistenceWarning?.contains("save finished agent run") == true)
        let verification = ModelContext(fixture.container)
        let saved = try XCTUnwrap(verification.fetch(FetchDescriptor<ChatThread>()).first)
        XCTAssertTrue(saved.messages.contains(where: { $0.role == "assistant" && $0.content.contains(answer) }))
        XCTAssertEqual(saved.runRecords.first?.status, .failed)
        XCTAssertTrue(saved.runRecords.first?.lastError?.contains("save finished agent run") == true)
        let previous = try XCTUnwrap(saved.messages.first(where: { $0.toolRunIdentifier == priorRunIdentifier }))
        XCTAssertEqual(previous.toolName, "agent_completed")
        XCTAssertEqual(previous.toolSummary, "Earlier task finished")
        XCTAssertEqual(previous.toolOutcomeKind, .succeeded)
        XCTAssertEqual(previous.content, "The earlier task completed and remains accepted.")
    }

    @MainActor
    func testDeletedAnswerAfterStreamCheckpointCannotPersistCompletedCleanup() async throws {
        let fixture = try Fixture(council: false)
        let engine = fixture.makeEngine()
        engine._installGGUFTestingRuntime { _, _, _, _ in
            AsyncThrowingStream { continuation in
                continuation.yield(.chunk("Answer removed as its stream checkpoint commits."))
                continuation.finish()
            }
        }
        var deleted = false
        let owner = ChatPersistenceCoordinator(contexts: [fixture.context], didSave: {
            guard !deleted,
                  let message = fixture.thread.messages.first(where: { $0.role == "assistant" && !$0.content.isEmpty }) else { return }
            deleted = true
            fixture.context.delete(message)
        })
        let controller = ChatController(persistence: owner)
        let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor())
        XCTAssertTrue(controller.send(
            prompt: "Answer once.", images: [], videos: [], docs: [],
            thread: fixture.thread, runtime: runtime
        ))
        for _ in 0..<300 where controller.isActive(thread: fixture.thread) {
            try await Task.sleep(for: .milliseconds(10))
        }
        XCTAssertFalse(controller.isActive(thread: fixture.thread))
        await controller.stopAndWait(using: runtime)
        await engine.unload()
        XCTAssertTrue(deleted)
        XCTAssertNotNil(controller.agentPersistenceWarning)
        let verification = ModelContext(fixture.container)
        let saved = try XCTUnwrap(verification.fetch(FetchDescriptor<ChatThread>()).first)
        XCTAssertFalse(saved.messages.contains(where: { $0.role == "assistant" }))
        XCTAssertEqual(saved.runRecords.first?.status, .failed)
    }

    @MainActor
    func testStreamingCheckpointFailureKeepsPartialAnswerAndNeverCompletesOrReplays() async throws {
        let fixture = try Fixture(council: false)
        let engine = fixture.makeEngine()
        let probe = GenerationProbe()
        let answer = "This partial answer must remain available after its checkpoint fails."
        engine._installGGUFTestingRuntime { _, _, _, _ in
            probe.record()
            return AsyncThrowingStream { continuation in
                continuation.yield(.chunk(answer))
                continuation.finish()
            }
        }
        let owner = ChatPersistenceCoordinator(contexts: [fixture.context])
        let controller = ChatController(persistence: owner)
        let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor())
        owner.simulateSaveFailure(operation: "save streaming progress")
        XCTAssertTrue(controller.send(
            prompt: "Produce one answer.", images: [], videos: [], docs: [],
            thread: fixture.thread, runtime: runtime
        ))
        for _ in 0..<300 where controller.isActive(thread: fixture.thread) {
            try await Task.sleep(for: .milliseconds(10))
        }
        XCTAssertFalse(controller.isActive(thread: fixture.thread))
        await controller.stopAndWait(using: runtime)
        await engine.unload()
        XCTAssertEqual(probe.calls, 1)
        XCTAssertTrue(controller.agentPersistenceWarning?.contains("save streaming progress") == true)
        let verification = ModelContext(fixture.container)
        let saved = try XCTUnwrap(verification.fetch(FetchDescriptor<ChatThread>()).first)
        XCTAssertTrue(saved.messages.contains(where: { $0.role == "assistant" && $0.content.contains(answer) }))
        let run = try XCTUnwrap(saved.runRecords.first)
        XCTAssertEqual(run.status, .failed)
        XCTAssertTrue(run.lastError?.contains("save streaming progress") == true)
        XCTAssertFalse(saved.messages.contains(where: { $0.toolName == "agent_completed" }))
    }

    @MainActor
    func testThousandChunkResponsePersistsFinalTextWithoutSavingEachChunk() async throws {
        let fixture = try Fixture(council: false)
        let engine = fixture.makeEngine()
        engine._installGGUFTestingRuntime { _, _, _, _ in
            AsyncThrowingStream { continuation in
                for _ in 0..<1_000 { continuation.yield(.chunk("word ")) }
                continuation.finish()
            }
        }
        var saves = 0
        let owner = ChatPersistenceCoordinator(contexts: [fixture.context], didSave: { saves += 1 })
        let controller = ChatController(persistence: owner)
        let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor())
        XCTAssertTrue(controller.send(
            prompt: "Write a long answer.", images: [], videos: [], docs: [],
            thread: fixture.thread, runtime: runtime
        ))
        for _ in 0..<300 where controller.isActive(thread: fixture.thread) {
            try await Task.sleep(for: .milliseconds(10))
        }
        XCTAssertFalse(controller.isActive(thread: fixture.thread))
        await controller.stopAndWait(using: runtime)
        await engine.unload()
        XCTAssertLessThan(saves, 15, "Presentation chunks must not each save the context")
        XCTAssertNil(controller.agentPersistenceWarning)
        let verification = ModelContext(fixture.container)
        let saved = try XCTUnwrap(verification.fetch(FetchDescriptor<ChatThread>()).first)
        XCTAssertTrue(saved.messages.contains(where: { $0.role == "assistant" && $0.content.trimmingCharacters(in: .whitespaces) == String(repeating: "word ", count: 1_000).trimmingCharacters(in: .whitespaces) }))
        XCTAssertEqual(saved.runRecords.first?.status, .completed)
    }

    private final class GenerationProbe: @unchecked Sendable {
        private let lock = NSLock()
        private var count = 0

        func record() {
            lock.lock()
            defer { lock.unlock() }
            count += 1
        }

        var calls: Int {
            lock.lock()
            defer { lock.unlock() }
            return count
        }
    }

    @MainActor
    private final class Fixture {
        let directory: URL
        let container: SwiftData.ModelContainer
        let context: SwiftData.ModelContext
        let thread: ChatThread

        init(council: Bool) throws {
            directory = TestFixtureDirectory.root.appendingPathComponent(
                "ChatPersistenceFailure-\(UUID().uuidString)", isDirectory: true
            )
            try FileManager.default.createDirectory(
                at: directory, withIntermediateDirectories: true
            )
            container = try LocalChatStore.makeContainer(
                at: directory.appendingPathComponent("Chats.store")
            )
            context = SwiftData.ModelContext(container)
            context.autosaveEnabled = false
            thread = ChatThread()
            if council { ChatCreationIntent.council.apply(to: thread) }
            thread.isTemporaryStorage = false
            thread.agentInstructionsEnabled = false
            thread.userMemoryEnabled = false
            thread.projectMemoryEnabled = false
            thread.thinkingEnabled = false
            context.insert(thread)
            try context.save()
        }

        func makeEngine() -> LLMEngine {
            let model = DiscoveredModel(
                name: "Persistence failure fixture",
                inspection: ModelPackageInspection(
                    canonicalURL: directory.appendingPathComponent(
                        "SyntheticModel", isDirectory: true
                    ),
                    format: .mlxSafetensors,
                    architecture: "qwen3_5",
                    kind: .llm,
                    capabilities: .init(toolCalling: .declared),
                    weightLayout: .single("model.safetensors"),
                    sizeBytes: 1,
                    incompatibilities: [],
                    preOpensThinking: false,
                    directEntryCount: 1,
                    isModelPackage: true
                )
            )
            let engine = LLMEngine()
            engine._installLoadedMetadataForTesting(
                model, tokensPerSecond: 1, simulatesLoadedContainer: true
            )
            return engine
        }
    }

    @MainActor
    func testForeignUnregisteredThreadIsRejectedBeforeMutationOrInference() async throws {
        let owner = try Fixture(council: false)
        let foreign = try Fixture(council: false)
        let originalTitle = foreign.thread.title
        let engine = foreign.makeEngine()
        let probe = GenerationProbe()
        engine._installGGUFTestingRuntime { _, _, _, _ in
            probe.record()
            return AsyncThrowingStream { $0.finish() }
        }
        let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor())
        let controller = ChatController(
            persistence: ChatPersistenceCoordinator(contexts: [owner.context])
        )

        XCTAssertFalse(controller.send(
            prompt: "This belongs to another store.", images: [], videos: [], docs: [],
            thread: foreign.thread, runtime: runtime
        ))
        XCTAssertEqual(runtime.runSupervisor.state, .idle)
        XCTAssertFalse(controller.isActive(thread: foreign.thread))
        XCTAssertTrue(foreign.thread.messages.isEmpty)
        XCTAssertTrue(foreign.thread.runRecords.isEmpty)
        XCTAssertEqual(foreign.thread.title, originalTitle)
        XCTAssertNotNil(controller.agentPersistenceWarning)
        XCTAssertFalse(owner.context.hasChanges)
        XCTAssertFalse(foreign.context.hasChanges)
        await controller.stopAndWait(using: runtime)
        await engine.unload()
        XCTAssertEqual(probe.calls, 0)
        let verification = SwiftData.ModelContext(foreign.container)
        XCTAssertTrue(try verification.fetch(FetchDescriptor<StoredMessage>()).isEmpty)
        XCTAssertTrue(try verification.fetch(FetchDescriptor<AgentRunRecord>()).isEmpty)
    }

    @MainActor
    func testResumeRecordFromOtherRegisteredContextIsRejectedWithoutMutation() async throws {
        let target = try Fixture(council: false)
        let source = try Fixture(council: false)
        let record = makeSuspendedChatRecord(in: source.thread)
        source.context.insert(record)
        try source.context.save()

        try await assertRejectedResume(
            record: record, target: target, sourceContainer: source.container,
            registeredContexts: [target.context, source.context]
        )
        XCTAssertFalse(source.context.hasChanges)
    }

    @MainActor
    func testResumeRecordFromAnotherThreadInSameContextIsRejectedWithoutMutation() async throws {
        let target = try Fixture(council: false)
        let sourceThread = ChatThread(title: "Separate task")
        target.context.insert(sourceThread)
        let record = makeSuspendedChatRecord(in: sourceThread)
        target.context.insert(record)
        try target.context.save()

        try await assertRejectedResume(
            record: record, target: target, sourceContainer: target.container,
            registeredContexts: [target.context]
        )
        XCTAssertTrue(sourceThread.messages.isEmpty)
        XCTAssertEqual(sourceThread.runRecords.map(\.id), [record.id])
    }

    @MainActor
    private func makeSuspendedChatRecord(in thread: ChatThread) -> AgentRunRecord {
        let record = AgentRunRecord(
            kind: "chat", goal: "Resume only in the original task", status: .pausedByUser,
            maximumAttempts: 2, thread: thread
        )
        record.attemptNumber = 1
        record.lastError = "Retain the existing recovery point"
        record.nextRetryAt = Date(timeIntervalSince1970: 123_456)
        record.runtimeState = AgentRuntime.AgentState(
            id: record.id, task: record.goal, maximumSteps: 3
        )
        return record
    }

    @MainActor
    private func assertRejectedResume(
        record: AgentRunRecord,
        target: Fixture,
        sourceContainer: SwiftData.ModelContainer,
        registeredContexts: [SwiftData.ModelContext]
    ) async throws {
        let originalSnapshot = record.runtimeStateData
        let originalStatus = record.status
        let originalUpdatedAt = record.updatedAt
        let originalError = record.lastError
        let originalRetry = record.nextRetryAt
        let originalAttempt = record.attemptNumber
        let originalThreadID = try XCTUnwrap(record.thread?.id)
        let originalTitle = target.thread.title
        let engine = target.makeEngine()
        let probe = GenerationProbe()
        engine._installGGUFTestingRuntime { _, _, _, _ in
            probe.record()
            return AsyncThrowingStream { $0.finish() }
        }
        let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor())
        let controller = ChatController(
            persistence: ChatPersistenceCoordinator(contexts: registeredContexts)
        )

        XCTAssertFalse(controller.send(
            prompt: record.goal, images: [], videos: [], docs: [],
            thread: target.thread, runtime: runtime, resumingRunRecord: record
        ))
        XCTAssertEqual(runtime.runSupervisor.state, .idle)
        XCTAssertFalse(controller.isActive(thread: target.thread))
        XCTAssertNotNil(controller.agentPersistenceWarning)
        XCTAssertEqual(record.runtimeStateData, originalSnapshot)
        XCTAssertEqual(record.status, originalStatus)
        XCTAssertEqual(record.updatedAt, originalUpdatedAt)
        XCTAssertEqual(record.lastError, originalError)
        XCTAssertEqual(record.nextRetryAt, originalRetry)
        XCTAssertEqual(record.attemptNumber, originalAttempt)
        XCTAssertEqual(record.thread?.id, originalThreadID)
        XCTAssertTrue(target.thread.messages.isEmpty)
        XCTAssertTrue(target.thread.runRecords.isEmpty)
        XCTAssertEqual(target.thread.title, originalTitle)
        XCTAssertFalse(target.context.hasChanges)
        await controller.stopAndWait(using: runtime)
        await engine.unload()
        XCTAssertEqual(probe.calls, 0)

        let verification = SwiftData.ModelContext(sourceContainer)
        let persisted = try XCTUnwrap(
            verification.fetch(FetchDescriptor<AgentRunRecord>()).first { $0.id == record.id }
        )
        XCTAssertEqual(persisted.runtimeStateData, originalSnapshot)
        XCTAssertEqual(persisted.status, originalStatus)
        XCTAssertEqual(persisted.updatedAt, originalUpdatedAt)
        XCTAssertEqual(persisted.lastError, originalError)
        XCTAssertEqual(persisted.thread?.id, originalThreadID)
    }

    @MainActor
    func testChatTurnSaveFailureRejectsSendBeforeInferenceWithoutPersistingHalfTurn() async throws {
        let fixture = try Fixture(council: false)
        let originalTitle = fixture.thread.title
        let engine = fixture.makeEngine()
        let probe = GenerationProbe()
        engine._installGGUFTestingRuntime { _, _, _, _ in
            probe.record()
            return AsyncThrowingStream { continuation in
                continuation.yield(.chunk("Unexpected generated answer."))
                continuation.finish()
            }
        }
        let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor())
        let controller = ChatController()
        controller.simulateAgentPersistenceFailure(operation: "save chat turn")

        // The composer retains its draft when send returns false. The failure
        // must be synchronous, before a supervisor operation can consume it.
        let accepted = controller.send(
            prompt: "Preserve this unsent draft.", images: [], videos: [], docs: [],
            thread: fixture.thread, runtime: runtime
        )
        XCTAssertFalse(accepted)
        XCTAssertFalse(controller.isActive(thread: fixture.thread))
        XCTAssertEqual(runtime.runSupervisor.state, .idle)
        XCTAssertTrue(fixture.thread.messages.isEmpty)
        XCTAssertTrue(fixture.thread.runRecords.isEmpty)
        XCTAssertEqual(fixture.thread.title, originalTitle)
        XCTAssertTrue(
            controller.agentPersistenceWarning?.contains("save chat turn") == true,
            controller.agentPersistenceWarning ?? "Missing save failure warning"
        )

        // Join even a wrongly accepted run so a regression cannot leak work
        // into another test after the immediate rejection assertions fail.
        await controller.stopAndWait(using: runtime)
        await engine.unload()
        XCTAssertEqual(probe.calls, 0)
        let verification = SwiftData.ModelContext(fixture.container)
        let savedThread = try XCTUnwrap(
            verification.fetch(FetchDescriptor<ChatThread>()).first
        )
        XCTAssertEqual(savedThread.id, fixture.thread.id)
        XCTAssertEqual(savedThread.title, originalTitle)
        XCTAssertTrue(savedThread.messages.isEmpty)
        XCTAssertTrue(savedThread.runRecords.isEmpty)
        XCTAssertTrue(try verification.fetch(FetchDescriptor<StoredMessage>()).isEmpty)
        XCTAssertTrue(try verification.fetch(FetchDescriptor<AgentRunRecord>()).isEmpty)
    }

    @MainActor
    func testCouncilStageStartSaveFailurePersistsFailedStageBeforeAnyInference() async throws {
        let fixture = try Fixture(council: true), engine = fixture.makeEngine(), probe = GenerationProbe()
        engine._installMLXFullHistoryTestingRuntime { _, _, _ in
            probe.record()
            return AsyncThrowingStream { $0.yield(.chunk("Unexpected Council answer.")); $0.finish() }
        }
        var armed = false
        weak var failureOwner: ChatPersistenceCoordinator?
        let owner = ChatPersistenceCoordinator(contexts: [fixture.context], didSave: {
            guard !armed, let state = fixture.thread.runRecords.first?.runtimeState,
                  state.councilRoleContextPreparationStorage == .frozen,
                  state.councilFlowStorage?.stages.first?.status == .waiting else { return }
            armed = true
            failureOwner?.simulateSaveFailure(operation: "save agent state")
        })
        failureOwner = owner
        let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor())
        let controller = ChatController(persistence: owner)
        XCTAssertTrue(controller.send(prompt: "Give a brief recommendation for a local notes app.",
            images: [], videos: [], docs: [], thread: fixture.thread, runtime: runtime))
        for _ in 0..<300 where controller.isActive(thread: fixture.thread) { try await Task.sleep(for: .milliseconds(10)) }
        XCTAssertFalse(controller.isActive(thread: fixture.thread)); XCTAssertEqual(runtime.runSupervisor.state, .idle)
        await controller.stopAndWait(using: runtime); await engine.unload()
        XCTAssertTrue(armed, "The failure must target Expert start after frozen context, before inference")
        XCTAssertEqual(probe.calls, 0, "An unsaved stage must never reach the model")
        let verification = ModelContext(fixture.container)
        let savedRuns = try verification.fetch(FetchDescriptor<AgentRunRecord>())
        XCTAssertEqual(savedRuns.count, 1)
        let parent = try XCTUnwrap(savedRuns.first)
        XCTAssertEqual(parent.status, .failed)
        let state = try XCTUnwrap(parent.runtimeState), flow = try XCTUnwrap(state.councilFlowStorage)
        XCTAssertEqual(flow.stages.map(\.status), [.failed, .waiting, .waiting])
        XCTAssertEqual(state.councilRoleContextPreparationStorage, .frozen); XCTAssertEqual(state.phase, .failed)
        XCTAssertNil(state.finalAnswer); XCTAssertNil(state.councilReviewReceipt); XCTAssertNil(flow.chairAnswer)
        XCTAssertTrue(parent.lastError?.contains("save agent state") == true, parent.lastError ?? "Missing failure evidence")
        XCTAssertFalse(savedRuns.contains { $0.status == .running || $0.status == .completed })
        let messages = try verification.fetch(FetchDescriptor<StoredMessage>())
        XCTAssertFalse(messages.contains { $0.toolName == "agent_completed" || $0.toolName == CouncilToolProvider.toolName || $0.content.contains("Unexpected Council answer") })
    }

    @MainActor
    func testChildStartSaveFailureStillPersistsFailedChildBeforeAnyInference() async throws {
        let fixture = try Fixture(council: false), engine = fixture.makeEngine(), probe = GenerationProbe()
        engine._installMLXFullHistoryTestingRuntime { _, _, _ in
            probe.record(); return AsyncThrowingStream { $0.yield(.chunk("Unexpected child answer.")); $0.finish() }
        }
        let owner = ChatPersistenceCoordinator(contexts: [fixture.context]), controller = ChatController(persistence: owner)
        let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor()); runtime.chatAccess = owner
        owner.simulateSaveFailure(operation: "save subagent start")
        let request = try SubagentRequest(task: "Return a read-only review.", stepLimit: 1)
        let tools = try AgentRuntime.ToolRuntime(providers: [])
        let handle = try runtime.runSupervisor.start(operation: { parentID in
            _ = try await controller.performIsolatedSubagent(childID: UUID(), request: request,
                parentRunID: parentID, settings: ChatRunSettings(thread: fixture.thread), thread: fixture.thread,
                runtime: runtime, toolRuntime: tools, availableToolSpecs: [], repositoryContext: "", workspaceRoot: nil)
        })
        let outcome = try await runtime.runSupervisor.wait(for: handle)
        if case .failed = outcome {} else { XCTFail("A failed child start cannot complete") }
        await controller.stopAndWait(using: runtime); await engine.unload()
        XCTAssertEqual(probe.calls, 0)
        let verification = ModelContext(fixture.container)
        let savedRuns = try verification.fetch(FetchDescriptor<AgentRunRecord>())
        XCTAssertEqual(savedRuns.count, 1)
        let child = try XCTUnwrap(savedRuns.first)
        XCTAssertEqual(child.kind, "subagent"); XCTAssertNotNil(child.parentRunIdentifier.flatMap(UUID.init(uuidString:)))
        XCTAssertEqual(child.thread?.id, fixture.thread.id); XCTAssertEqual(child.status, .failed)
        XCTAssertEqual(child.runtimeState?.phase, .failed); XCTAssertNil(child.runtimeState?.finalAnswer)
        XCTAssertTrue(child.runtimeState?.toolHistory.isEmpty == true)
        XCTAssertTrue(child.lastError?.contains("save subagent start") == true, child.lastError ?? "Missing child failure evidence")
        XCTAssertFalse(try verification.fetch(FetchDescriptor<StoredMessage>()).contains { $0.toolName == "agent_completed" })
    }

}

extension ChatPersistenceFailureTests {
    @MainActor
    func testDeferredMessageBodyDoesNotFaultDeletedSwiftDataArrays() throws {
        let container = try ModelContainer(for: ChatThread.self,
            configurations: ModelConfiguration(isStoredInMemoryOnly: true))
        let context = container.mainContext
        context.autosaveEnabled = false
        let message = StoredMessage(role: "user", content: "Retained user row", imagePaths: ["/fixture/photo.png"])
        message.docPaths = ["/fixture/document.pdf"]
        context.insert(message)
        try context.save()
        let snapshot = try XCTUnwrap(MessageDisplaySnapshot(message))
        let deferredBody = MessageView(message: message).body
        context.delete(message)
        XCTAssertNil(MessageDisplaySnapshot(message))
        try context.save()
        XCTAssertNil(MessageDisplaySnapshot(message), "A saved deletion resets isDeleted; detached persisted rows remain unreadable")
        XCTAssertEqual(snapshot.imagePaths, ["/fixture/photo.png"])
        XCTAssertEqual(snapshot.docPaths, ["/fixture/document.pdf"])
        XCTAssertEqual(snapshot.content, "Retained user row")
        let host = NSHostingView(rootView: deferredBody.frame(width: 700))
        host.frame = NSRect(x: 0, y: 0, width: 700, height: 600)
        host.layoutSubtreeIfNeeded()
        XCTAssertGreaterThan(host.fittingSize.height, 0)
        let removedHost = NSHostingView(rootView: MessageView(message: message))
        removedHost.layoutSubtreeIfNeeded()
    }

    @MainActor
    func testDisplaySnapshotsRefreshLiveValuesAndSurviveThreadCascade() throws {
        let container = try ModelContainer(for: ChatThread.self,
            configurations: ModelConfiguration(isStoredInMemoryOnly: true))
        let context = container.mainContext
        context.autosaveEnabled = false
        let thread = ChatThread()
        context.insert(thread)
        let answer = StoredMessage(role: "assistant", content: "First")
        let tool = StoredMessage(role: "tool", content: "Observed")
        for message in [answer, tool] {
            context.insert(message)
            message.thread = thread
            thread.messages.append(message)
        }
        tool.toolName = "read_file"
        tool.toolRelativePath = "Sources/main.swift"
        try context.save()
        let first = try XCTUnwrap(MessageDisplaySnapshot(answer))
        answer.content = "Streamed update"
        let updated = try XCTUnwrap(MessageDisplaySnapshot(answer))
        XCTAssertEqual(first.content, "First")
        XCTAssertEqual(updated.content, "Streamed update")
        XCTAssertEqual(first.id, updated.id)
        let deferred = MessageView(message: answer, toolGroup: [tool], reasoningGroup: [answer]).body
        context.delete(thread)
        try context.save()
        XCTAssertNil(MessageDisplaySnapshot(answer))
        XCTAssertNil(MessageDisplaySnapshot(tool))
        let host = NSHostingView(rootView: deferred.frame(width: 700))
        host.layoutSubtreeIfNeeded()
    }
}
