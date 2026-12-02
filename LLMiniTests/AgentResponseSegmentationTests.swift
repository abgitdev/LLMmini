import Foundation
import MLXLMCommon
import SwiftData
import XCTest

@testable import LLMini

final class AgentResponseSegmentationTests: XCTestCase {
    private enum Backend: String { case mlx, gguf }

    private struct Pass: Sendable {
        let text: String
        var readsFile = false
        var length = false
        var cancels = false
    }

    private struct MLXPassInput: Sendable {
        let contents: [String]
        let toolSchemaCount: Int
        let assistantMessageCount: Int
        let toolMessageCount: Int
        let hasToolMetadata: Bool
        let toolCallIDs: [String?]
    }

    private final class Script: @unchecked Sendable {
        private let lock = NSLock()
        private let passes: [Pass]
        private var offset = 0
        private var mlxInputs: [MLXPassInput] = []

        init(_ passes: [Pass]) { self.passes = passes }

        func next() throws -> Pass {
            lock.lock()
            defer { lock.unlock() }
            guard offset < passes.count else {
                throw AgentRuntime.ToolError.providerFailure("Unexpected extra model pass")
            }
            defer { offset += 1 }
            return passes[offset]
        }

        var count: Int {
            lock.lock()
            defer { lock.unlock() }
            return offset
        }

        func recordMLXInput(messages: [Chat.Message], tools: [ToolSpec]) {
            let snapshot = MLXPassInput(
                contents: messages.map(\.content), toolSchemaCount: tools.count,
                assistantMessageCount: messages.filter { $0.role == .assistant }.count,
                toolMessageCount: messages.filter { $0.role == .tool }.count,
                hasToolMetadata: messages.contains { $0.tool != nil },
                toolCallIDs: messages.map { DefaultMessageGenerator().generate(message: $0)["tool_call_id"] as? String }
            )
            lock.lock()
            defer { lock.unlock() }
            mlxInputs.append(snapshot)
        }

        var recordedMLXInputs: [MLXPassInput] {
            lock.lock()
            defer { lock.unlock() }
            return mlxInputs
        }
    }

    @MainActor
    func testMLXToolNarrationPrecedesToolAndFinalSynthesisIsSeparate() async throws {
        try await assertRun(.mlx, passes: [
            .init(text: "I will inspect the requested file.\n\n", readsFile: true),
            .init(text: "Final synthesis."),
        ], expected: "Final synthesis.", intermediate: "I will inspect the requested file.\n\n")
    }

    @MainActor
    func testMLXEmptyPassAppendsNudgeAndPreservesToolHistory() async throws {
        try await assertRun(.mlx, passes: [
            .init(text: "Inspecting cached evidence.\n\n", readsFile: true),
            .init(text: ""),
            .init(text: "The verified read supports this final conclusion."),
        ], expected: "The verified read supports this final conclusion.",
           intermediate: "Inspecting cached evidence.\n\n",
           verifiesAppendOnlyNudge: true)
    }

    @MainActor
    func testGGUFToolEnvelopeProseNeverBecomesFinalSynthesis() async throws {
        try await assertRun(.gguf, passes: [
            .init(text: "I will inspect the requested file.\n\n", readsFile: true),
            .init(text: "Final synthesis."),
        ], expected: "Final synthesis.")
    }

    @MainActor
    func testMLXCallOnlyPassStoresFinalSynthesisAfterTool() async throws {
        try await assertRun(.mlx, passes: [
            .init(text: "", readsFile: true),
            .init(text: "Final synthesis."),
        ], expected: "Final synthesis.", requiresPostToolChronology: true)
    }

    @MainActor
    func testGGUFCallOnlyPassStoresFinalSynthesisAfterTool() async throws {
        try await assertRun(.gguf, passes: [
            .init(text: "", readsFile: true),
            .init(text: "Final synthesis."),
        ], expected: "Final synthesis.", requiresPostToolChronology: true)
    }

    @MainActor
    func testMLXLengthReplyIsFollowedByFreshFinalSynthesis() async throws {
        try await assertRun(.mlx, passes: [
            .init(text: "Inspecting now.\n\n", readsFile: true),
            .init(text: "The final", length: true),
            .init(text: "The final answer."),
        ], expected: "The final answer.", intermediate: "Inspecting now.\n\n")
    }

    @MainActor
    func testGGUFLengthReplyIsFollowedByFreshFinalSynthesis() async throws {
        try await assertRun(.gguf, passes: [
            .init(text: "", readsFile: true),
            .init(text: "The final", length: true),
            .init(text: "The final answer."),
        ], expected: "The final answer.")
    }

    @MainActor
    func testMLXLengthDraftThenToolDoesNotPolluteFinalSynthesis() async throws {
        try await assertRun(.mlx, passes: [
            .init(text: "An unfinished draft. ", length: true),
            .init(text: "I need the file first.\n\n", readsFile: true),
            .init(text: "Final synthesis."),
        ], expected: "Final synthesis.", intermediate: "I need the file first.\n\n")
    }

    @MainActor
    func testGGUFLengthDraftThenToolDoesNotPolluteFinalSynthesis() async throws {
        try await assertRun(.gguf, passes: [
            .init(text: "An unfinished draft.", length: true),
            .init(text: "I need the file first.", readsFile: true),
            .init(text: "Final synthesis."),
        ], expected: "Final synthesis.", intermediate: "An unfinished draft.")
    }

    @MainActor
    func testMLXCancellationAfterToolDoesNotPromoteNarrationToFinalAnswer() async throws {
        try await assertRun(.mlx, passes: [
            .init(text: "I am inspecting the file.\n\n", readsFile: true),
            .init(text: "Interrupted synthesis.", cancels: true),
        ], expected: nil)
    }

    @MainActor
    func testGGUFCancellationAfterToolDoesNotPromoteDraftToFinalAnswer() async throws {
        try await assertRun(.gguf, passes: [
            .init(text: "Draft before tool.", length: true),
            .init(text: "", readsFile: true),
            .init(text: "Interrupted synthesis.", cancels: true),
        ], expected: nil)
    }

    @MainActor
    func testGGUFEmptySynthesisCannotReuseThePreToolLengthDraft() async throws {
        try await assertRun(.gguf, passes: [
            .init(text: "Draft before tool.", length: true),
            .init(text: "", readsFile: true),
            .init(text: ""),
        ], expected: nil)
    }

    @MainActor
    func testMLXResumeDoesNotReuseInterruptedNarrationAsFinalAnswer() async throws {
        try await assertRun(.mlx, passes: [
            .init(text: "Reading after Resume.\n\n", readsFile: true),
            .init(text: "Resumed final synthesis."),
        ], expected: "Resumed final synthesis.", resuming: true)
    }

    @MainActor
    func testGGUFResumeDoesNotReuseInterruptedNarrationAsFinalAnswer() async throws {
        try await assertRun(.gguf, passes: [
            .init(text: "", readsFile: true),
            .init(text: "Resumed final synthesis."),
        ], expected: "Resumed final synthesis.", resuming: true)
    }

    @MainActor
    func testMLXGeneralCouncilStillReturnsOnlyChairWithoutParentPass() async throws {
        try await assertRun(.mlx, passes: [
            .init(text: "Expert recommendation."),
            .init(text: "Critic assessment."),
            .init(text: "Chair synthesis."),
        ], expected: "Chair synthesis.", council: true)
    }

    @MainActor
    func testGGUFGeneralCouncilStillReturnsOnlyChairWithoutParentPass() async throws {
        try await assertRun(.gguf, passes: [
            .init(text: "Expert recommendation."),
            .init(text: "Critic assessment."),
            .init(text: "Chair synthesis."),
        ], expected: "Chair synthesis.", council: true)
    }

    @MainActor
    private func assertRun(
        _ backend: Backend,
        passes: [Pass],
        expected: String?,
        intermediate: String? = nil,
        forbidden: String? = nil,
        resuming: Bool = false,
        council: Bool = false,
        requiresPostToolChronology: Bool = false,
        verifiesAppendOnlyNudge: Bool = false,
        file: StaticString = #filePath,
        line: UInt = #line
    ) async throws {
        let workspace = TestFixtureDirectory.root.appendingPathComponent(
            "LLMini-Response-Segments-\(UUID().uuidString)", isDirectory: true
        )
        try FileManager.default.createDirectory(at: workspace, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: workspace) }
        let fixture = Data("A read-only fixture.\n".utf8)
        try fixture.write(to: workspace.appendingPathComponent("note.txt"))
        let model = DiscoveredModel(name: "Response segments \(backend.rawValue)", inspection: .init(
            canonicalURL: URL(fileURLWithPath: "/tmp/llmini-response-segments-\(backend.rawValue)"),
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
        ))
        let thread = ChatThread()
        thread.agentMode = !council
        thread.councilEnabled = council
        thread.projectContextEnabled = !council
        thread.projectPath = council ? nil : workspace.path
        thread.workspaceAccessMode = .trustReads
        thread.thinkingEnabled = false
        thread.agentInstructionsEnabled = false
        thread.userMemoryEnabled = false
        thread.projectMemoryEnabled = false
        let prompt = council ? "Give a recommendation." : "Call read_file for note.txt, then give the final synthesis."
        let oldRecord: AgentRunRecord?
        if resuming {
            let record = AgentRunRecord(
                kind: "agent", goal: prompt, status: .interruptedByShutdown,
                modelIdentifier: model.id, modelSourcePath: model.sourceURL.path,
                modelDisplayName: model.name, thread: thread
            )
            var state = AgentRuntime.AgentState(id: record.id, task: prompt)
            state.taskContract = try AgentTaskContract(requiredReadPaths: ["note.txt"])
            record.runtimeState = state
            thread.runRecords.append(record)
            let oldMessage = StoredMessage(role: "assistant", content: "An interrupted old answer.")
            oldMessage.thread = thread
            thread.messages.append(oldMessage)
            oldRecord = record
        } else {
            oldRecord = nil
        }
        let container = try TemporaryChatStore.makeContainer()
        let persistence = ModelContext(container)
        persistence.insert(thread)
        try persistence.save()
        defer { withExtendedLifetime((container, persistence)) {} }
        let engine = LLMEngine()
        engine._installLoadedMetadataForTesting(model, tokensPerSecond: 1, simulatesLoadedContainer: true)
        let script = Script(passes)
        if backend == .mlx {
            engine._installMLXFullHistoryTestingRuntime { _, messages, tools in
                script.recordMLXInput(messages: messages, tools: tools)
                let pass = try script.next()
                return AsyncThrowingStream { continuation in
                    continuation.yield(.chunk(pass.text))
                    if pass.readsFile {
                        continuation.yield(.toolCall(ToolCall(function: .init(
                            name: "read_file", arguments: ["path": .string("note.txt")]
                        ), id: UUID().uuidString)))
                    }
                    if pass.cancels {
                        continuation.finish(throwing: CancellationError())
                    } else {
                        continuation.yield(.info(GenerateCompletionInfo(
                            promptTokenCount: 8, generationTokenCount: 4,
                            promptTime: 0.01, generationTime: 0.01,
                            stopReason: pass.length ? .length : .stop
                        )))
                        continuation.finish()
                    }
                }
            }
        } else {
            engine._installGGUFTestingRuntime { _, _, _, _ in
                let pass = try script.next()
                return AsyncThrowingStream { continuation in
                    continuation.yield(.chunk(pass.text))
                    if pass.readsFile {
                        continuation.yield(.chunk(
                            #"<llmini_tool_call>{"name":"read_file","arguments":{"path":"note.txt"}}</llmini_tool_call>"#
                        ))
                    }
                    if pass.cancels {
                        continuation.finish(throwing: CancellationError())
                    } else {
                        continuation.yield(.info(GGUFGenerationInfo(
                            promptTokenCount: 8, generationTokenCount: 4, tokensPerSecond: 10,
                            stopReason: pass.length ? .length : .stop
                        )))
                        continuation.finish()
                    }
                }
            }
        }
        let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor())
        let persistenceOwner = ChatPersistenceCoordinator(contexts: [persistence])
        runtime.chatAccess = persistenceOwner
        let controller = ChatController(persistence: persistenceOwner)
        if resuming {
            let started = await controller.resumeInterruptedRun(in: thread, runtime: runtime, availableModels: [model])
            XCTAssertTrue(started, file: file, line: line)
        } else {
            XCTAssertTrue(controller.send(prompt: prompt, images: [], videos: [], docs: [], thread: thread, runtime: runtime), file: file, line: line)
        }
        for _ in 0..<500 where controller.isActive(thread: thread) {
            try? await Task.sleep(nanoseconds: 10_000_000)
        }
        guard !controller.isActive(thread: thread) else {
            await controller.pauseAndWait(using: runtime)
            await engine.unload()
            return XCTFail("Segmentation probe did not terminate", file: file, line: line)
        }
        let record = try XCTUnwrap(thread.runRecords.first { $0.kind == "agent" })
        let state = try XCTUnwrap(record.runtimeState)
        let messages = thread.sortedMessages
        let final = try XCTUnwrap(messages.last { !$0.isUser && !$0.isTool })
        XCTAssertEqual(script.count, passes.count, file: file, line: line)
        XCTAssertNil(controller.pendingApproval, file: file, line: line)
        XCTAssertTrue(state.mutationReceipts.isEmpty, file: file, line: line)
        XCTAssertEqual(try Data(contentsOf: workspace.appendingPathComponent("note.txt")), fixture, file: file, line: line)
        if verifiesAppendOnlyNudge {
            let inputs = script.recordedMLXInputs
            XCTAssertEqual(inputs.count, 3, file: file, line: line)
            let action = try XCTUnwrap(inputs.dropFirst().first, file: file, line: line)
            let terminal = try XCTUnwrap(inputs.last, file: file, line: line)
            XCTAssertGreaterThan(action.toolSchemaCount, 0, file: file, line: line)
            XCTAssertEqual(action.toolMessageCount, 1, file: file, line: line)
            XCTAssertTrue(action.hasToolMetadata, file: file, line: line)
            XCTAssertEqual(terminal.toolSchemaCount, action.toolSchemaCount, file: file, line: line)
            XCTAssertEqual(terminal.assistantMessageCount, action.assistantMessageCount, file: file, line: line)
            XCTAssertEqual(terminal.toolMessageCount, action.toolMessageCount, file: file, line: line)
            XCTAssertTrue(terminal.hasToolMetadata, file: file, line: line)
            XCTAssertEqual(terminal.contents.count, action.contents.count, file: file, line: line)
            XCTAssertEqual(Array(terminal.contents.dropLast()), Array(action.contents.dropLast()), file: file, line: line)
            let oldTail = try XCTUnwrap(action.contents.last, file: file, line: line)
            XCTAssertEqual(terminal.contents.last, oldTail + "\n\n" + AgentTurnDriver.continuationNudge, file: file, line: line)
            XCTAssertEqual(terminal.toolCallIDs, action.toolCallIDs, file: file, line: line)
            XCTAssertNotNil(action.toolCallIDs.last ?? nil, file: file, line: line)
            XCTAssertTrue(terminal.contents.contains { $0.contains("A read-only fixture.") }, file: file, line: line)
            XCTAssertTrue(terminal.contents.contains { $0.contains("Inspecting cached evidence.") }, file: file, line: line)
            XCTAssertEqual(messages.filter { $0.isTool && $0.toolName == "read_file" }.count, 1, file: file, line: line)
        }
        if let expected {
            XCTAssertEqual(record.status, .completed, file: file, line: line)
            XCTAssertEqual(final.content, expected, file: file, line: line)
            XCTAssertEqual(state.finalAnswer, expected, file: file, line: line)
            // MessageView's Copy action uses the parsed answer, falling back
            // to this exact StoredMessage's content (never the whole turn).
            let parsed = ThinkingParser.parse(final.content)
            XCTAssertEqual(parsed.answer.isEmpty ? final.content : parsed.answer, expected, file: file, line: line)
        } else {
            XCTAssertNotEqual(record.status, .completed, file: file, line: line)
            XCTAssertNil(state.finalAnswer, file: file, line: line)
        }
        if let intermediate {
            let narrativeIndex = try XCTUnwrap(messages.firstIndex { !$0.isUser && !$0.isTool && $0.content == intermediate })
            let toolIndex = try XCTUnwrap(messages.firstIndex { $0.isTool && $0.toolName == "read_file" })
            let finalIndex = try XCTUnwrap(messages.firstIndex { $0 === final })
            XCTAssertLessThan(narrativeIndex, toolIndex, file: file, line: line)
            XCTAssertLessThan(toolIndex, finalIndex, file: file, line: line)
        }
        if let forbidden {
            XCTAssertFalse(messages.contains { !$0.isUser && !$0.isTool && $0.content.contains(forbidden) }, file: file, line: line)
        }
        if requiresPostToolChronology {
            let tool = try XCTUnwrap(messages.last { $0.isTool && $0.toolName == "read_file" })
            let user = try XCTUnwrap(messages.first { $0.isUser })
            XCTAssertLessThan(user.timestamp, tool.timestamp, file: file, line: line)
            XCTAssertLessThan(tool.timestamp, final.timestamp, file: file, line: line)
            // The synthetic completion card is appended after synthesis. It
            // is not an executed tool or a model response segment.
            XCTAssertTrue(messages.last { $0.toolName != "agent_completed" } === final, file: file, line: line)
            XCTAssertEqual(messages.filter { !$0.isUser && !$0.isTool }.count, 1, file: file, line: line)
            XCTAssertTrue(final.thread === thread, file: file, line: line)
            XCTAssertEqual(final.modelName, model.name, file: file, line: line)
        }
        if let oldRecord { XCTAssertTrue(record === oldRecord, file: file, line: line) }
        let freshContext = ModelContext(container)
        let persistedRecord = try XCTUnwrap(freshContext.fetch(FetchDescriptor<AgentRunRecord>()).first { $0.id == record.id })
        let persistedFinal = try XCTUnwrap(freshContext.fetch(FetchDescriptor<StoredMessage>()).first { $0.id == final.id })
        XCTAssertEqual(persistedRecord.runtimeState?.finalAnswer, state.finalAnswer, file: file, line: line)
        XCTAssertEqual(persistedFinal.content, final.content, file: file, line: line)
        if requiresPostToolChronology {
            let persistedMessages = try freshContext.fetch(FetchDescriptor<StoredMessage>())
                .sorted { $0.timestamp < $1.timestamp }
            let persistedTool = try XCTUnwrap(persistedMessages.last {
                $0.isTool && $0.toolName == "read_file"
            })
            XCTAssertLessThan(persistedTool.timestamp, persistedFinal.timestamp, file: file, line: line)
            XCTAssertEqual(persistedMessages.last { $0.toolName != "agent_completed" }?.id,
                           persistedFinal.id, file: file, line: line)
            XCTAssertEqual(persistedFinal.timestamp, final.timestamp, file: file, line: line)
            XCTAssertEqual(persistedFinal.thread?.id, thread.id, file: file, line: line)
            XCTAssertEqual(persistedFinal.modelName, model.name, file: file, line: line)
        }
        await engine.unload()
    }
}
