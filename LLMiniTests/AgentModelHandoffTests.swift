import Foundation
import SwiftData
import MLXLMCommon
import XCTest
@testable import LLMini

@MainActor
final class AgentModelHandoffTests: XCTestCase {
    @MainActor final class Fixture {
        let root: URL
        let container: SwiftData.ModelContainer
        let context: SwiftData.ModelContext
        let thread = ChatThread()
        let record: AgentRunRecord
        let engine = LLMEngine()
        let runtime: RuntimeCoordinator
        let controller: ChatController
        let model: DiscoveredModel
        init(limit: Int = 32_768) throws {
            root = TestFixtureDirectory.root.appendingPathComponent("Handoff-" + UUID().uuidString)
            try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
            container = try LocalChatStore.makeContainer(at: root.appendingPathComponent("Chats.store"))
            context = SwiftData.ModelContext(container); context.autosaveEnabled = false
            thread.projectPath = root.path; thread.projectContextEnabled = true; thread.agentMode = true
            thread.thinkingEnabled = false; thread.userMemoryEnabled = false
            thread.projectMemoryEnabled = false; thread.agentInstructionsEnabled = false
            model = DiscoveredModel(name: "Target fixture", inspection: .init(canonicalURL: root.appendingPathComponent("Target"),
                format: .mlxSafetensors, architecture: "qwen3_5", kind: .llm,
                capabilities: .init(contextWindow: limit, toolCalling: .declared),
                weightLayout: .single("model.safetensors"), sizeBytes: 1, incompatibilities: [],
                preOpensThinking: false, directEntryCount: 1, isModelPackage: true))
            engine._installLoadedMetadataForTesting(model, tokensPerSecond: 1, simulatesLoadedContainer: true)
            engine._installMLXFullHistoryTestingRuntime { _, _, _ in XCTFail("Preflight must not generate"); return AsyncThrowingStream { $0.finish() } }
            runtime = RuntimeCoordinator(engine: engine)
            controller = ChatController(persistence: ChatPersistenceCoordinator(contexts: [context]))
            record = AgentRunRecord(kind: "agent", goal: "Finish the reviewed task", status: .pausedByUser,
                modelIdentifier: root.appendingPathComponent("Original").path, thread: thread)
            context.insert(thread); thread.runRecords.append(record)
            var state = AgentRuntime.AgentState(id: record.id, task: record.goal)
            let binding = try AgentRuntime.WorkspaceRootBinding.capture(path: root.path)
            state.workspaceRootBindingStorage = binding; state.workspaceRootPathStorage = root.path
            state.handoffContextStorage = .init(system: "Inspect the selected workspace. Preserve all reviewed requirements.",
                thinkingEnabled: false, reasoningStrength: thread.reasoningStrength, maxTokens: thread.maxTokens)
            let manifest = try AgentRuntime.ToolCapabilityManifest(registeredDefinitions: [], modelVisibleSchemaJSON: "[]",
                modelVisibleToolNames: [], permissionProfile: [.readOnly],
                modelRuntime: .init(format: .mlx, packageFormat: .mlxSafetensors, modelKind: .llm,
                    toolCalling: .declared, modelIdentifier: record.modelIdentifier!),
                workspaceRoot: binding, computerTarget: nil, mcpServers: [])
            state.toolCapabilityManifestStorage = manifest
            state.toolCapabilityManifestSHA256Storage = try manifest.canonicalSHA256()
            state.toolCapabilityManifestPreparationStorage = .frozen
            state.permissionProfile = [.readOnly]
            state.taskContract = try AgentTaskContract(requiredReadPaths: ["note.txt"],
                requiredFileContents: [.init(path: "note.txt", expectedText: "ready")], goalPolicy: .defaultPolicy)
            try state.admitGoal(at: .now)
            var progress = state.goalProgress!
            XCTAssertTrue(progress.reserveAttempt(at: .now))
            XCTAssertTrue(progress.reserveStep(at: .now))
            state.goalProgress = progress
            state.currentStep = 1; state.dispatchedActionCount = 1
            state.tasks = [.init(title: "Read first", status: .done), .init(title: "Verify remaining")]
            state.contextState.prepare(.init(name: "read_file", arguments: ["path": .string("note.txt")]))
            let call = state.contextState.exchanges[0].call
            let result = AgentRuntime.ToolResult(callID: call.id, toolName: call.name, content: "ready", error: nil,
                startedAt: .now, finishedAt: .now, attempt: 1, wasTruncated: false, providerWasInvoked: true)
            state.contextState.record(result); state.toolHistory = [result]
            state.requiredReadReceiptsStorage = [.init(runID: state.id, exchange: state.contextState.exchanges[0])]
            state.workspaceRevision = .init(sequence: 3, fingerprint: String(repeating: "d", count: 64))
            record.runtimeState = state
            try context.save()
        }
    }

    func testPreviewAndAtomicCommitPreserveDurableEvidenceAndBudget() async throws {
        let f = try Fixture()
        defer { withExtendedLifetime(f) {} }
        let state = try XCTUnwrap(f.record.runtimeState)
        let preview = try await f.controller.prepareModelHandoff(f.record, in: f.thread, to: f.model, runtime: f.runtime)
        XCTAssertEqual(f.record.runtimeState, state, "Preview is read-only for saved work")
        XCTAssertGreaterThan(preview.promptTokens, 0)
        XCTAssertEqual(preview.state.tasks, state.tasks)
        XCTAssertEqual(preview.state.goalProgress, state.goalProgress)
        XCTAssertEqual(preview.state.taskContract, state.taskContract)
        XCTAssertEqual(preview.state.workspaceRevision, state.workspaceRevision)
        XCTAssertEqual(preview.state.requiredReadReceiptsStorage, state.requiredReadReceiptsStorage)
        XCTAssertEqual(preview.state.permissionProfile, state.permissionProfile)
        XCTAssertEqual(preview.state.contextState, state.contextState)
        XCTAssertTrue(MLXFullHistoryTranscriptPolicy.boundedCanonicalMessages(from: preview.state)[0].content.contains("model handoff"))
        try await f.controller.commitModelHandoff(preview, record: f.record, thread: f.thread, runtime: f.runtime)
        XCTAssertEqual(f.record.status, .pausedByUser, "Confirmation never starts inference")
        let reopened = SwiftData.ModelContext(f.container)
        let saved = try XCTUnwrap(reopened.fetch(FetchDescriptor<AgentRunRecord>()).first)
        XCTAssertEqual(saved.modelIdentifier, f.model.id)
        XCTAssertEqual(saved.runtimeState, preview.state)
        XCTAssertEqual(try ChatModelChoice.decode(saved.thread?.modelChoiceData)?.modelIdentifier, f.model.id)
        await f.engine.unload()
    }

    func testFailedSaveRollsBackBothModelBindings() async throws {
        let f = try Fixture()
        let data = f.record.runtimeStateData, model = f.record.modelIdentifier, choice = f.thread.modelChoiceData
        let preview = try await f.controller.prepareModelHandoff(f.record, in: f.thread, to: f.model, runtime: f.runtime)
        f.controller.simulateAgentPersistenceFailure(operation: "commit model handoff")
        do { try await f.controller.commitModelHandoff(preview, record: f.record, thread: f.thread, runtime: f.runtime); XCTFail("Expected failure") }
        catch { }
        XCTAssertEqual(f.record.runtimeStateData, data)
        XCTAssertEqual(f.record.modelIdentifier, model)
        XCTAssertEqual(f.thread.modelChoiceData, choice)
        try f.context.save()
        let reopened = SwiftData.ModelContext(f.container)
        XCTAssertEqual(try reopened.fetch(FetchDescriptor<AgentRunRecord>()).first?.runtimeStateData, data)
        await f.engine.unload()
    }

    func testTemplateConformanceRequiresBothTaskAndToolResult() throws {
        XCTAssertThrowsError(try AgentModelHandoffPolicy.validateRenderedTemplate("task", markers: ["task", "receipt"]))
        XCTAssertNoThrow(try AgentModelHandoffPolicy.validateRenderedTemplate("system task tool receipt", markers: ["task", "receipt"]))
    }

    func testChangedPreviewUnknownMutationLegacyAndContextOverflowRefuse() async throws {
        let f = try Fixture()
        let original = try XCTUnwrap(f.record.runtimeState)
        let preview = try await f.controller.prepareModelHandoff(f.record, in: f.thread, to: f.model, runtime: f.runtime)
        var changed = original; changed.currentStep += 1; f.record.runtimeState = changed
        do { try await f.controller.commitModelHandoff(preview, record: f.record, thread: f.thread, runtime: f.runtime); XCTFail("Stale preview") } catch { }
        changed = original; changed.contextState.prepare(.init(name: "write_file", arguments: ["path": .string("note.txt")]))
        XCTAssertThrowsError(try AgentModelHandoffPolicy.validate(changed))
        changed = original; changed.handoffContextStorage = nil
        XCTAssertThrowsError(try AgentModelHandoffPolicy.validate(changed))
        changed = original; changed.dispatchedActionCount = changed.maximumSteps
        XCTAssertThrowsError(try AgentModelHandoffPolicy.validate(changed))
        await f.engine.unload()
        let small = try Fixture(limit: 32)
        do { _ = try await small.controller.prepareModelHandoff(small.record, in: small.thread, to: small.model, runtime: small.runtime); XCTFail("Context overflow") } catch { }
        await small.engine.unload()
    }
    actor Script {
        var passes = 0
        var gate: CheckedContinuation<Void, Never>?
        let first: Bool
        init(first: Bool) { self.first = first }
        func release() { gate?.resume(); gate = nil }
        func waiting() -> Bool { gate != nil }
        func stream() async -> AsyncThrowingStream<Generation, Error> {
            passes += 1
            let pass = passes
            if first && pass == 2 { await withCheckedContinuation { gate = $0 } }
            return AsyncThrowingStream { continuation in
                if pass == 1 {
                    continuation.yield(.toolCall(ToolCall(function: .init(name: "read_file",
                        arguments: ["path": .string(first ? "note.txt" : "later.txt")]), id: UUID().uuidString)))
                } else if first {
                    continuation.yield(.toolCall(ToolCall(function: .init(name: "write_file",
                        arguments: ["path": .string("must-not-exist.txt"), "content": .string("unsafe stale action")]), id: UUID().uuidString)))
                } else {
                    continuation.yield(.chunk("The first file says ready. The second file says finished."))
                }
                continuation.yield(.info(GenerateCompletionInfo(promptTokenCount: 16,
                    generationTokenCount: 8, promptTime: 0.01, generationTime: 0.01, stopReason: .stop)))
                continuation.finish()
            }
        }
    }

    func testSafePauseThenDifferentSyntheticModelResumesWithoutRepeatingCompletedRead() async throws {
        let f = try Fixture()
        f.thread.runRecords = []; f.context.delete(f.record); try f.context.save()
        f.thread.workspaceAccessMode = .trustReads
        try Data("ready".utf8).write(to: f.root.appendingPathComponent("note.txt"))
        try Data("finished".utf8).write(to: f.root.appendingPathComponent("later.txt"))
        let source = Script(first: true)
        f.engine._installMLXFullHistoryTestingRuntime { _, _, _ in await source.stream() }
        let contract = try AgentTaskContract(requiredReadPaths: ["note.txt", "later.txt"])
        XCTAssertTrue(f.controller.send(prompt: "Read note.txt and later.txt and report their values.", images: [], videos: [], docs: [],
            thread: f.thread, runtime: f.runtime, reviewedTaskContract: contract))
        let deadline = Date().addingTimeInterval(10)
        while !(await source.waiting()), Date() < deadline { try await Task.sleep(for: .milliseconds(20)) }
        let waiting = await source.waiting()
        XCTAssertTrue(waiting)
        let run = try XCTUnwrap(f.thread.runRecords.last)
        let handle = f.controller.runControlID(for: f.thread)
        let pause = Task { await f.controller.pauseForHandoff(in: f.thread, expectedRunID: handle, runtime: f.runtime) }
        await Task.yield()
        await source.release()
        await pause.value
        if f.controller.isGenerating { await f.controller.stopAndWait(using: f.runtime) }
        XCTAssertEqual(run.status, .pausedByUser, run.lastError ?? "")
        XCTAssertEqual(run.runtimeState?.toolHistory.map(\.toolName), ["read_file"])
        XCTAssertFalse(FileManager.default.fileExists(atPath: f.root.appendingPathComponent("must-not-exist.txt").path))
        let firstExchange = try XCTUnwrap(run.runtimeState?.canonicalToolExchanges.first)
        XCTAssertEqual(firstExchange.call.arguments["path"]?.asString(), "note.txt")
        XCTAssertTrue(try XCTUnwrap(firstExchange.result).content.contains("ready"))
        try await f.runtime.unload()
        let target = DiscoveredModel(name: "Second fixture", inspection: .init(canonicalURL: f.root.appendingPathComponent("Second"),
            format: .mlxSafetensors, architecture: "qwen3_5", kind: .llm,
            capabilities: .init(contextWindow: 32_768, toolCalling: .declared),
            weightLayout: .single("model.safetensors"), sizeBytes: 1, incompatibilities: [],
            preOpensThinking: false, directEntryCount: 1, isModelPackage: true))
        f.engine._installLoadedMetadataForTesting(target, tokensPerSecond: 1, simulatesLoadedContainer: true)
        let destination = Script(first: false)
        f.engine._installMLXFullHistoryTestingRuntime { _, _, _ in await destination.stream() }
        let preview = try await f.controller.prepareModelHandoff(run, in: f.thread, to: target, runtime: f.runtime)
        try await f.controller.commitModelHandoff(preview, record: run, thread: f.thread, runtime: f.runtime)
        let resumed = await f.controller.resumeSavedAgentRun(run, in: f.thread, runtime: f.runtime, availableModels: [target])
        XCTAssertTrue(resumed)
        let resumedDeadline = Date().addingTimeInterval(10)
        while f.controller.isGenerating, Date() < resumedDeadline { try await Task.sleep(for: .milliseconds(20)) }
        if f.controller.isGenerating { await f.controller.stopAndWait(using: f.runtime) }
        XCTAssertEqual(run.status, .completed, run.lastError ?? "")
        let state = try XCTUnwrap(run.runtimeState)
        XCTAssertEqual(state.canonicalToolExchanges.filter { $0.call.id == firstExchange.call.id }.count, 1)
        let paths = state.canonicalToolExchanges.filter { $0.call.name == "read_file" }.compactMap { $0.call.arguments["path"]?.asString() }
        XCTAssertEqual(paths.filter { $0 == "note.txt" }.count, 1)
        XCTAssertEqual(paths.filter { $0 == "later.txt" }.count, 1)
        XCTAssertEqual(f.thread.runRecords.count, 1)
        await f.engine.unload()
    }

}
