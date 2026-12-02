import Foundation
import MLX
import MLXLMCommon
import MLXNN
import SwiftData
import XCTest
@testable import LLMini

/// A container sufficient to construct real ChatSession owners, without
/// weights, tensors, tokenization, or an alternative production chat router.
private final class IsolationNoGenerationModel: Module, LanguageModel {
    func prepare(
        _ input: LMInput, cache: [KVCache], state: LMOutput.State?, windowSize: Int?
    ) throws -> PrepareResult {
        XCTFail("Session-isolation fixtures must never run inference")
        throw CancellationError()
    }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        XCTFail("Session-isolation fixtures must never run inference")
        return inputs
    }

    func newCache(parameters: GenerateParameters?) -> [KVCache] { [] }
}

private struct IsolationNoGenerationTokenizer: MLXLMCommon.Tokenizer {
    let bosToken: String? = nil
    let eosToken: String? = nil
    let unknownToken: String? = nil
    func encode(text: String, addSpecialTokens: Bool) -> [Int] { [] }
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { "" }
    func convertTokenToId(_ token: String) -> Int? { nil }
    func convertIdToToken(_ id: Int) -> String? { nil }
    func applyChatTemplate(
        messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        XCTFail("Session-isolation fixtures must never tokenize")
        throw CancellationError()
    }
}

final class ModelSwitchIsolationTests: XCTestCase {
    @MainActor
    /// A chat's own bound lowers the loaded model's window for every
    /// decision that counts against it, without a reload; it never raises it.
    func testAChatsContextBoundLowersTheWindowAndNeverRaisesIt() {
        XCTAssertEqual(LLMEngine.cappedContext(131_072, cap: 0), 131_072)
        XCTAssertEqual(LLMEngine.cappedContext(131_072, cap: 32_768), 32_768)
        XCTAssertEqual(LLMEngine.cappedContext(32_768, cap: 131_072), 32_768)
        XCTAssertEqual(LLMEngine.cappedContext(131_072, cap: 100), ModelLoadMemory.minimumContextTokens)
        XCTAssertEqual(LLMEngine.cappedContext(1_024, cap: 100), 1_024)
        XCTAssertEqual(LLMEngine.contextCapChoices(window: 131_072, selected: 0), [65_536, 32_768, 16_384, 8_192])
        XCTAssertEqual(LLMEngine.contextCapChoices(window: nil, selected: 0).first, 262_144)
        XCTAssertEqual(LLMEngine.contextCapChoices(window: 32_768, selected: 65_536), [65_536, 16_384, 8_192],
                       "A stored choice stays in the list when another model's window is smaller")

        let engine = LLMEngine()
        XCTAssertNil(engine.effectiveContextTokens)
        engine.contextCapTokens = 16_384
        XCTAssertNil(engine.effectiveContextTokens, "A bound is not a window")
        installNativeFixture(on: engine)
        XCTAssertEqual(engine.loadedContextWindowTokens, 65_536)
        XCTAssertEqual(engine.effectiveContextTokens, 16_384)
        engine.contextCapTokens = 262_144
        XCTAssertEqual(engine.effectiveContextTokens, 65_536)
        engine.contextCapTokens = 0
        XCTAssertEqual(engine.effectiveContextTokens, 65_536)
        XCTAssertEqual(ContextWindowChoiceRow.title(0, window: 131_072), String(localized: "Automatic") + " · 128K")
        XCTAssertEqual(ContextWindowChoiceRow.title(0, window: nil), String(localized: "Automatic"))
        XCTAssertEqual(ContextWindowChoiceRow.title(32_768, window: 131_072), "32K")
    }

    @MainActor
    func testAuditA302bLargeCurrentSessionSurvivesItsTurnAndReusesWithoutRehydration() async throws {
        let engine = LLMEngine()
        installNativeFixture(on: engine)
        engine._configureResidentChatBudgetForTesting(count: 1, bytes: 32)
        let thread = ChatThread()
        let history = [Chat.Message.user(String(repeating: "current history ", count: 100))]
        let first = try XCTUnwrap(engine.chatSession(for: thread.runtimeDescriptor,
            history: history, thinkingEnabled: false, instructions: ""))
        try engine.beginGenerating(session: first.session)
        await engine.generationFinished()
        let next = try XCTUnwrap(engine.chatSession(for: thread.runtimeDescriptor,
            history: history, thinkingEnabled: false, instructions: ""))
        XCTAssertEqual(next.source, .reused,
            "A current cache larger than the inactive budget must not re-prefill the transcript")
        XCTAssertTrue(next.session === first.session)
        XCTAssertGreaterThan(engine._residentChatSessionBytesForTesting, 32)
        await engine.unload()
        XCTAssertEqual(engine._sessionIsolationSnapshotForTesting.chatSessionCount, 0)
        XCTAssertEqual(engine._residentChatSessionBytesForTesting, 0)
    }

    @MainActor
    func testAuditA302bLiveAndMostRecentSessionsAreOutsideInactiveBudget() async throws {
        let engine = LLMEngine()
        installNativeFixture(on: engine)
        let live = ChatThread(), current = ChatThread()
        let first = try XCTUnwrap(engine.chatSession(for: live.runtimeDescriptor,
            history: [.user("live")], thinkingEnabled: false, instructions: ""))
        try engine.beginGenerating(session: first.session)
        engine._configureResidentChatBudgetForTesting(count: 0, bytes: 0)
        let latest = try XCTUnwrap(engine.chatSession(for: current.runtimeDescriptor,
            history: [.user(String(repeating: "large", count: 100))], thinkingEnabled: false, instructions: ""))
        XCTAssertEqual(engine._sessionIsolationSnapshotForTesting.chatSessionCount, 2,
            "The live producer and current conversation have independent protection")
        await engine.generationFinished()
        XCTAssertEqual(engine._sessionIsolationSnapshotForTesting.chatSessionCount, 1,
            "After join the older inactive conversation is evictable")
        let next = try XCTUnwrap(engine.chatSession(for: current.runtimeDescriptor,
            history: [], thinkingEnabled: false, instructions: ""))
        XCTAssertEqual(next.source, .reused)
        XCTAssertTrue(next.session === latest.session)
        engine.invalidateAllSessions()
        XCTAssertEqual(engine._residentChatSessionBytesForTesting, 0)
    }

    @MainActor
    func testAuditA302bQueuedConversationKeepsItsSessionUntilQueueIsConsumed() throws {
        let engine = LLMEngine()
        installNativeFixture(on: engine)
        engine._configureResidentChatBudgetForTesting(count: 0, bytes: 0)
        let controller = ChatController()
        let queuedThread = ChatThread(), other = ChatThread()
        _ = try XCTUnwrap(engine.chatSession(for: queuedThread.runtimeDescriptor,
            history: [.user("obsolete policy history")], thinkingEnabled: false, instructions: ""))
        let turn = QueuedTurn(prompt: "follow-up", thread: queuedThread)
        queuedThread.queuedTurns = [turn]
        controller.observeConversationCacheActivity(for: queuedThread, engine: engine)
        engine.invalidateSamplingSession(for: queuedThread.runtimeDescriptor)
        let first = try XCTUnwrap(engine.chatSession(for: queuedThread.runtimeDescriptor,
            history: [.user("queued history")], thinkingEnabled: false, instructions: ""))
        let latest = try XCTUnwrap(engine.chatSession(for: other.runtimeDescriptor,
            history: [], thinkingEnabled: false, instructions: ""))
        XCTAssertEqual(engine._sessionIsolationSnapshotForTesting.chatSessionCount, 2)
        XCTAssertTrue(engine._residentChatSessionForTesting(queuedThread.runtimeIdentity) === first.session)
        turn.admittedRunID = UUID()
        XCTAssertTrue(engine.chatSession(for: other.runtimeDescriptor,
            history: [], thinkingEnabled: false, instructions: "")?.session === latest.session)
        XCTAssertEqual(engine._sessionIsolationSnapshotForTesting.chatSessionCount, 1)
        XCTAssertEqual(engine.chatSession(for: queuedThread.runtimeDescriptor,
            history: [], thinkingEnabled: false, instructions: "")?.source, .rehydratedHistory)
        engine.invalidateAllSessions()
    }

    func testAuditA302bInactiveBudgetAdaptsToRAMAndLoadedModelWithinBounds() {
        let gib: UInt64 = 1_024 * 1_024 * 1_024
        XCTAssertEqual(ResidentChatCacheBudget.limitBytes(physicalMemory: 8 * gib, loadedModelBytes: 6 * gib),
            ResidentChatCacheBudget.minimumBytes)
        let ordinary = ResidentChatCacheBudget.limitBytes(physicalMemory: 32 * gib, loadedModelBytes: 15 * gib)
        XCTAssertEqual(ordinary, 2 * Int(gib))
        XCTAssertLessThan(ResidentChatCacheBudget.limitBytes(physicalMemory: 32 * gib, loadedModelBytes: 28 * gib), ordinary)
        XCTAssertEqual(ResidentChatCacheBudget.limitBytes(physicalMemory: 128 * gib, loadedModelBytes: 1 * gib),
            ResidentChatCacheBudget.maximumBytes)
    }

    @MainActor
    func testAuditA302ManyConversationsBoundResidentNativeSessions() throws {
        let engine = LLMEngine()
        installNativeFixture(on: engine)
        let threads = (0..<12).map { _ in ChatThread() }
        for thread in threads {
            _ = try XCTUnwrap(engine.chatSession(for: thread.runtimeDescriptor,
                history: [.user("retained history")], thinkingEnabled: false))
        }
        XCTAssertLessThanOrEqual(engine._sessionIsolationSnapshotForTesting.chatSessionCount, 5,
            "Four inactive sessions plus the most recently used conversation")
        XCTAssertEqual(engine.chatSession(for: threads[0].runtimeDescriptor,
            history: [.user("retained history")], thinkingEnabled: false)?.source, .rehydratedHistory)
        engine.invalidateAllSessions()
    }

    @MainActor
    func testAuditA302ResidentBytesAndLRUEvictOnlyOldestInactiveConversation() throws {
        let engine = LLMEngine()
        installNativeFixture(on: engine)
        engine._configureResidentChatBudgetForTesting(count: 4, bytes: 20)
        let a = ChatThread(), b = ChatThread(), c = ChatThread()
        func lookup(_ thread: ChatThread, size: Int = 10) throws -> ChatSessionResult {
            try XCTUnwrap(engine.chatSession(for: thread.runtimeDescriptor,
                history: [.user(String(repeating: "x", count: size))], thinkingEnabled: false, instructions: ""))
        }
        _ = try lookup(a)
        _ = try lookup(b)
        XCTAssertEqual(try lookup(a).source, .reused) // A is most recent.
        _ = try lookup(c, size: 20)
        XCTAssertEqual(engine._residentChatSessionBytesForTesting, 60)
        XCTAssertEqual(try lookup(a).source, .reused)
        XCTAssertEqual(try lookup(b).source, .rehydratedHistory)
        XCTAssertLessThanOrEqual(engine._residentChatSessionBytesForTesting, 60)
        engine.invalidateAllSessions()
        XCTAssertEqual(engine._residentChatSessionBytesForTesting, 0)
    }

    @MainActor
    func testAuditA302ActiveSessionRemainsPinnedUntilJoinedThenOversizeCacheIsReleased() async throws {
        let engine = LLMEngine()
        installNativeFixture(on: engine)
        let thread = ChatThread()
        let original = try XCTUnwrap(engine.chatSession(for: thread.runtimeDescriptor,
            history: [.user("private history")], thinkingEnabled: false, instructions: ""))
        try engine.beginGenerating(session: original.session)
        engine._configureResidentChatBudgetForTesting(count: 0, bytes: 0)
        XCTAssertEqual(engine._sessionIsolationSnapshotForTesting.chatSessionCount, 1)
        XCTAssertTrue(engine.chatSession(for: thread.runtimeDescriptor, history: [],
            thinkingEnabled: false, instructions: "")?.session === original.session)
        await engine.generationFinished()
        XCTAssertEqual(engine._sessionIsolationSnapshotForTesting.chatSessionCount, 1,
            "The current conversation remains warm after its producer joins")
        XCTAssertGreaterThan(engine._residentChatSessionBytesForTesting, 0)
        await engine.unload()
    }

    @MainActor
    func testAuditA302LargeToolArgumentsCannotBypassResidentByteBudget() throws {
        let engine = LLMEngine()
        installNativeFixture(on: engine)
        engine._configureResidentChatBudgetForTesting(count: 4, bytes: 1_024)
        let thread = ChatThread()
        let call = ToolCall(function: .init(name: "write_file",
            arguments: ["content": String(repeating: "x", count: 2_048)]))
        let original = try XCTUnwrap(engine.chatSession(for: thread.runtimeDescriptor,
            history: [.assistant("", toolCalls: [call])], thinkingEnabled: false, instructions: ""))
        XCTAssertGreaterThan(engine._residentChatSessionBytesForTesting, 1_024,
            "A current oversized transcript is retained and fully charged")
        let other = ChatThread()
        _ = try XCTUnwrap(engine.chatSession(for: other.runtimeDescriptor,
            history: [], thinkingEnabled: false, instructions: ""))
        XCTAssertEqual(engine._residentChatSessionBytesForTesting, 0,
            "Once inactive, its full tool argument cost causes eviction")
        XCTAssertFalse(engine.chatSession(for: thread.runtimeDescriptor,
            history: [], thinkingEnabled: false, instructions: "")?.session === original.session)
    }

    @MainActor
    func testMuseFolderAgentUnloadFreshMLXSessionUnloadMuseReturn() async throws {
        let workspace = TestFixtureDirectory.root.appendingPathComponent(
            "LLMini-Model-Switch-\(UUID().uuidString)", isDirectory: true
        )
        try FileManager.default.createDirectory(at: workspace, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: workspace) }
        let fileBytes = Data("WORKSPACE-OLD-MARKER\n".utf8)
        try fileBytes.write(to: workspace.appendingPathComponent("README.md"))
        let persistence = try TemporaryChatStore.makeContainer()
        let modelContext = SwiftData.ModelContext(persistence)
        let museThread = ChatThread()
        museThread.projectContextEnabled = true
        museThread.projectPath = workspace.path
        museThread.workspaceAccessMode = .trustReads
        museThread.systemPrompt = "MUSE-SYSTEM-OLD"
        museThread.thinkingEnabled = true
        museThread.userMemoryEnabled = true
        museThread.projectMemoryEnabled = true
        museThread.agentInstructionsEnabled = true
        museThread.historyLimit = 6
        museThread.kvCacheMode = .quantized4Bit
        modelContext.insert(museThread)
        try modelContext.save()
        let memory = PersistentMemoryStore()
        _ = try await memory.saveDocument(
            .userMemory, content: "PERSONAL-MEMORY-OLD", expectedIdentity: nil
        )
        _ = try await memory.saveDocument(
            .projectMemory, content: "PROJECT-MEMORY-OLD", expectedIdentity: nil,
            projectRootPath: workspace.path
        )
        _ = try await memory.saveDocument(
            .agentInstructions, content: "AGENT-MEMORY-OLD", expectedIdentity: nil
        )
        let engine = LLMEngine()
        let runtime = RuntimeCoordinator(
            engine: engine, runSupervisor: RunSupervisor(), memoryStore: memory
        )
        let controller = ChatController()
        let muse = model(format: .gguf, name: "Muse isolation", contextTokens: 32_768)
        engine._installLoadedMetadataForTesting(muse, tokensPerSecond: 1, simulatesLoadedContainer: true)
        engine._installGGUFTestingRuntime { messages, _, _, _ in
            let system = messages.filter { $0.role == "system" }.map(\.content).joined()
            XCTAssertTrue(system.contains("WORKSPACE-OLD-MARKER"))
            XCTAssertTrue(system.contains("PERSONAL-MEMORY-OLD"))
            XCTAssertTrue(system.contains("PROJECT-MEMORY-OLD"))
            XCTAssertFalse(system.contains("AGENT-MEMORY-OLD"))
            XCTAssertFalse(system.contains("Available tools (JSON Schema)"))
            return Self.ggufReply("MUSE_FOLDER_DONE")
        }
        try await send("Describe the selected folder briefly.", thread: museThread, controller: controller, runtime: runtime)
        XCTAssertEqual(lastAnswer(in: museThread), "MUSE_FOLDER_DONE")
        XCTAssertEqual(engine.provider?.format, .gguf)

        museThread.agentMode = true
        engine._installGGUFTestingRuntime { messages, _, _, _ in
            let system = messages.filter { $0.role == "system" }.map(\.content).joined()
            XCTAssertTrue(system.contains("AGENT-MEMORY-OLD"))
            XCTAssertFalse(system.contains("Available tools (JSON Schema)"))
            if messages.contains(where: { $0.role == "tool" && $0.content.contains("WORKSPACE-OLD-MARKER") }) {
                return Self.ggufReply("MUSE_AGENT_DONE")
            }
            return Self.ggufReply(
                #"<llmini_tool_call>{"name":"read_file","arguments":{"path":"README.md"}}</llmini_tool_call>"#
            )
        }
        try await send(
            "Call read_file for README.md, then answer MUSE_AGENT_DONE.",
            thread: museThread, controller: controller, runtime: runtime
        )
        let agentRecord = try XCTUnwrap(museThread.runRecords.first { $0.kind == "agent" })
        XCTAssertEqual(agentRecord.status, .completed)
        XCTAssertEqual(agentRecord.runtimeState?.toolHistory.first?.toolName, "read_file")
        XCTAssertEqual(agentRecord.runtimeState?.toolHistory.first?.succeeded, true)
        XCTAssertEqual(agentRecord.runtimeState?.toolHistory.first?.content.contains("WORKSPACE-OLD-MARKER"), true)
        XCTAssertEqual(agentRecord.runtimeState?.toolHistory.count, 1)
        XCTAssertEqual(try Data(contentsOf: workspace.appendingPathComponent("README.md")), fileBytes)
        try await runtime.unload()
        XCTAssertFalse(engine.isModelLoaded)
        XCTAssertFalse(engine.isGGUFLoaded)
        XCTAssertNil(engine.provider)
        XCTAssertEqual(engine._sessionIsolationSnapshotForTesting.chatSessionCount, 0)
        XCTAssertTrue(museThread.agentMode, "Unload must not silently change the old chat's mode")

        // Use the real native ChatSession creation path for a fresh MLX chat.
        // Token generation remains the separate installed-model acceptance gate.
        let fresh = ChatThread()
        fresh.systemPrompt = "FRESH-MLX-ONLY"
        fresh.thinkingEnabled = false
        fresh.userMemoryEnabled = false
        fresh.projectMemoryEnabled = false
        fresh.agentInstructionsEnabled = false
        fresh.historyLimit = 2
        fresh.kvCacheMode = .off
        modelContext.insert(fresh)
        try modelContext.save()
        installNativeFixture(on: engine)
        XCTAssertEqual(engine.provider?.format, .mlx)
        XCTAssertEqual(engine.effectiveContextTokens, 65_536)
        let native = try XCTUnwrap(engine.chatSession(
            for: fresh.runtimeDescriptor, history: [], thinkingEnabled: false,
            instructions: fresh.systemPrompt, tools: nil
        ))
        XCTAssertEqual(native.source, .rehydratedHistory)
        XCTAssertEqual(native.session.instructions, "FRESH-MLX-ONLY")
        XCTAssertNil(native.session.tools)
        XCTAssertNil(native.session.toolDispatch)
        XCTAssertEqual(native.session.additionalContext?["enable_thinking"] as? Bool, false)
        XCTAssertFalse(fresh.agentMode)
        XCTAssertNil(fresh.projectPath)
        XCTAssertEqual(fresh.workspaceAccessMode, .askEveryTime)
        XCTAssertEqual(fresh.contextTokens, 0)
        XCTAssertTrue(fresh.messages.isEmpty)
        let prompt = ChatContentPolicy.contextPreflightMessages(
            instructions: fresh.systemPrompt, history: [], prompt: "Fresh question"
        )
        XCTAssertEqual(prompt.map(\.content), ["FRESH-MLX-ONLY", "Fresh question"])
        let mutedMemory = try await memory.promptSnapshot(selection: .init(
            agentMode: false, agentInstructionsEnabled: false, userMemoryEnabled: false,
            projectMemoryEnabled: false, projectRootPath: nil
        ))
        XCTAssertTrue(mutedMemory.promptBlock.isEmpty)
        let personal = try await memory.loadDocument(.userMemory)
        XCTAssertEqual(personal.content, "PERSONAL-MEMORY-OLD", "Explicit session memory is not erased by changing models")
        try await runtime.unload()
        XCTAssertEqual(engine._sessionIsolationSnapshotForTesting.chatSessionCount, 0)

        let returned = ChatThread()
        returned.systemPrompt = "RETURNED-MUSE-ONLY"
        returned.thinkingEnabled = false
        returned.userMemoryEnabled = false
        returned.projectMemoryEnabled = false
        returned.agentInstructionsEnabled = false
        modelContext.insert(returned)
        try modelContext.save()
        engine._installLoadedMetadataForTesting(muse, tokensPerSecond: 1, simulatesLoadedContainer: true)
        engine._installGGUFTestingRuntime { messages, _, _, _ in
            XCTAssertFalse(messages.contains { $0.role == "tool" })
            let all = messages.map(\.content).joined()
            for forbidden in ["WORKSPACE-OLD-MARKER", "PERSONAL-MEMORY-OLD", "AGENT-MEMORY-OLD", "PROJECT-MEMORY-OLD", "FRESH-MLX-ONLY", "MUSE_AGENT_DONE", "Available tools (JSON Schema)"] {
                XCTAssertFalse(all.contains(forbidden), forbidden)
            }
            return Self.ggufReply("MUSE_RETURN_DONE")
        }
        try await send("Answer MUSE_RETURN_DONE.", thread: returned, controller: controller, runtime: runtime)
        XCTAssertEqual(lastAnswer(in: returned), "MUSE_RETURN_DONE")
        XCTAssertEqual(engine.provider?.format, .gguf)
        XCTAssertEqual(engine.effectiveContextTokens, 32_768)
        XCTAssertEqual(returned.workspaceAccessMode, .askEveryTime)
        XCTAssertFalse(returned.agentMode)
        XCTAssertNil(controller.pendingApproval)
        try await runtime.unload()
        withExtendedLifetime((persistence, modelContext, native)) {}
    }

    @MainActor
    func testUnloadRetiresAllContextSignaturesAndContinuation() async {
        let engine = LLMEngine()
        installNativeFixture(on: engine)
        let thread = ChatThread()
        _ = engine.chatSession(for: thread.runtimeDescriptor, history: [], thinkingEnabled: true)
        engine.noteFolderSignature("folder", for: thread.runtimeDescriptor)
        engine.noteMemorySignature("memory", for: thread.runtimeDescriptor)
        engine.noteWorkspaceInstructionSignature("instructions", for: thread.runtimeDescriptor)
        engine.noteWorkspaceSkillSignature("skills", for: thread.runtimeDescriptor)
        engine._installQwenContinuationForTesting()
        let before = engine._sessionIsolationSnapshotForTesting
        XCTAssertEqual(before.contextSignatureCount, 4)
        XCTAssertTrue(before.hasQwenContinuation)
        await engine.unload()
        let after = engine._sessionIsolationSnapshotForTesting
        XCTAssertEqual(after.chatSessionCount, 0)
        XCTAssertEqual(after.contextSignatureCount, 0)
        XCTAssertFalse(after.hasQwenContinuation)
        XCTAssertFalse(after.hasQwenMetrics)
        XCTAssertGreaterThan(after.ggufPrefixEpoch, before.ggufPrefixEpoch)
        installNativeFixture(on: engine)
        XCTAssertEqual(engine.chatSession(for: thread.runtimeDescriptor, history: [], thinkingEnabled: true)?.source, .rehydratedHistory)
        await engine.unload()
    }

    @MainActor
    func testGlobalSessionInvalidationClearsStructuredQwenAndGGUFPrefixOwners() {
        let engine = LLMEngine()
        installNativeFixture(on: engine)
        let thread = ChatThread()
        _ = engine.chatSession(for: thread.runtimeDescriptor, history: [], thinkingEnabled: true)
        engine._installQwenContinuationForTesting()
        let before = engine._sessionIsolationSnapshotForTesting
        engine.invalidateAllSessions()
        let after = engine._sessionIsolationSnapshotForTesting
        XCTAssertFalse(after.hasQwenContinuation)
        XCTAssertFalse(after.hasQwenMetrics)
        XCTAssertEqual(after.chatSessionCount, 0)
        XCTAssertGreaterThan(after.ggufPrefixEpoch, before.ggufPrefixEpoch)
        XCTAssertEqual(engine.chatSession(for: thread.runtimeDescriptor, history: [], thinkingEnabled: true)?.source, .rehydratedHistory)
    }

    @MainActor
    func testOptInFullHistoryChatRetiresLegacySessionAndKeepsItsOwnContinuation() throws {
        let engine = LLMEngine()
        installNativeFixture(on: engine)
        let thread = ChatThread()
        let other = ChatThread()
        let original = try XCTUnwrap(engine.chatSession(for: thread.runtimeDescriptor,
            history: [.user("earlier")], thinkingEnabled: true))
        let untouched = try XCTUnwrap(engine.chatSession(for: other.runtimeDescriptor,
            history: [], thinkingEnabled: true))
        engine.prepareFullHistoryChat(for: thread.runtimeDescriptor)
        XCTAssertEqual(engine._sessionIsolationSnapshotForTesting.chatSessionCount, 1)
        engine._installQwenContinuationForTesting()
        let continuation = engine.liveAgentContinuationSessionID
        engine.prepareFullHistoryChat(for: thread.runtimeDescriptor)
        XCTAssertEqual(engine.liveAgentContinuationSessionID, continuation)
        let resumed = try XCTUnwrap(engine.chatSession(for: thread.runtimeDescriptor,
            history: [.user("earlier"), .assistant("new full-history answer")], thinkingEnabled: true))
        XCTAssertEqual(resumed.source, .rehydratedHistory)
        XCTAssertFalse(resumed.session === original.session)
        XCTAssertTrue(engine.chatSession(for: other.runtimeDescriptor,
            history: [], thinkingEnabled: true)?.session === untouched.session)
    }

    @MainActor
    func testNativeSessionPointOfUseInvalidatesInstructionsThinkingStrengthAndToolSchemas() throws {
        let engine = LLMEngine()
        installNativeFixture(on: engine)
        let thread = ChatThread()
        let original = try XCTUnwrap(engine.chatSession(
            for: thread.runtimeDescriptor, history: [], thinkingEnabled: true,
            reasoningStrength: .high, instructions: "first", tools: [toolSchema(description: "first")]
        ))
        let stable = try XCTUnwrap(engine.chatSession(
            for: thread.runtimeDescriptor, history: [.user("next turn")], thinkingEnabled: true,
            reasoningStrength: .high, instructions: "first", tools: [toolSchema(description: "first")]
        ))
        XCTAssertTrue(stable.session === original.session)
        XCTAssertEqual(stable.source, .reused)
        let newInstructions = try XCTUnwrap(engine.chatSession(
            for: thread.runtimeDescriptor, history: [], thinkingEnabled: true,
            reasoningStrength: .high, instructions: "second", tools: [toolSchema(description: "first")]
        ))
        XCTAssertFalse(newInstructions.session === stable.session)
        let thinkingOff = try XCTUnwrap(engine.chatSession(
            for: thread.runtimeDescriptor, history: [], thinkingEnabled: false,
            reasoningStrength: .high, instructions: "second", tools: [toolSchema(description: "first")]
        ))
        XCTAssertFalse(thinkingOff.session === newInstructions.session)
        XCTAssertEqual(thinkingOff.session.additionalContext?["enable_thinking"] as? Bool, false)
        let low = try XCTUnwrap(engine.chatSession(
            for: thread.runtimeDescriptor, history: [], thinkingEnabled: false,
            reasoningStrength: .low, instructions: "second", tools: [toolSchema(description: "first")]
        ))
        XCTAssertFalse(low.session === thinkingOff.session)
        let changedSchema = try XCTUnwrap(engine.chatSession(
            for: thread.runtimeDescriptor, history: [], thinkingEnabled: false,
            reasoningStrength: .low, instructions: "second", tools: [toolSchema(description: "changed")]
        ))
        XCTAssertFalse(changedSchema.session === low.session)
        let noTools = try XCTUnwrap(engine.chatSession(
            for: thread.runtimeDescriptor, history: [], thinkingEnabled: false,
            reasoningStrength: .low, instructions: "second", tools: nil
        ))
        XCTAssertFalse(noTools.session === changedSchema.session)
        XCTAssertNil(noTools.session.tools)
        XCTAssertNil(noTools.session.toolDispatch)
    }

    @MainActor
    func testNativeSessionPointOfUseInvalidatesHistoryKVWorkspacePermissionsAndMemoryPolicy() throws {
        let changes: [(String, @MainActor (ChatThread) -> Void)] = [
            ("history", { $0.historyLimit = 2 }),
            ("KV mode", { $0.kvCacheMode = .quantized4Bit }),
            ("KV group", { $0.kvGroupSize = 128 }),
            ("KV start", { $0.quantizedKVStart = 128 }),
            ("KV window", { $0.maxKVSize = 8_192 }),
            ("workspace", { $0.projectPath = "/tmp/isolation-other-folder" }),
            ("permissions", { $0.workspaceAccessMode = .fullAccessInFolder }),
            ("Agent", { $0.agentMode.toggle() }),
            ("Folder", { $0.projectContextEnabled.toggle() }),
            ("agent memory", { $0.agentInstructionsEnabled.toggle() }),
            ("user memory", { $0.userMemoryEnabled.toggle() }),
            ("project memory", { $0.projectMemoryEnabled.toggle() }),
        ]
        for (label, change) in changes {
            let engine = LLMEngine()
            installNativeFixture(on: engine)
            let first = ChatThread()
            let second = ChatThread()
            let original = try XCTUnwrap(engine.chatSession(for: first.runtimeDescriptor, history: [], thinkingEnabled: false))
            let unaffected = try XCTUnwrap(engine.chatSession(for: second.runtimeDescriptor, history: [], thinkingEnabled: false))
            change(first)
            let changed = try XCTUnwrap(engine.chatSession(for: first.runtimeDescriptor, history: [], thinkingEnabled: false))
            XCTAssertEqual(changed.source, .rehydratedHistory, label)
            XCTAssertFalse(changed.session === original.session, label)
            XCTAssertTrue(engine.chatSession(for: second.runtimeDescriptor, history: [], thinkingEnabled: false)?.session === unaffected.session, label)
        }
    }

    @MainActor
    func testContextRefreshInvalidatesChangedFolderMemoryInstructionsAndSkills() throws {
        typealias SignatureAction = @MainActor (LLMEngine, ChatThread, String) -> Void
        let actions: [(String, SignatureAction, SignatureAction)] = [
            ("folder", { $0.noteFolderSignature($2, for: $1.runtimeDescriptor) }, { $0.refreshFolderSessionIfNeeded(for: $1.runtimeDescriptor, signature: $2) }),
            ("memory", { $0.noteMemorySignature($2, for: $1.runtimeDescriptor) }, { $0.refreshMemorySessionIfNeeded(for: $1.runtimeDescriptor, signature: $2) }),
            ("instructions", { $0.noteWorkspaceInstructionSignature($2, for: $1.runtimeDescriptor) }, { $0.refreshWorkspaceInstructionSessionIfNeeded(for: $1.runtimeDescriptor, signature: $2) }),
            ("skills", { $0.noteWorkspaceSkillSignature($2, for: $1.runtimeDescriptor) }, { $0.refreshWorkspaceSkillSessionIfNeeded(for: $1.runtimeDescriptor, signature: $2) }),
        ]
        for (label, note, refresh) in actions {
            let engine = LLMEngine()
            installNativeFixture(on: engine)
            let thread = ChatThread()
            let original = try XCTUnwrap(engine.chatSession(for: thread.runtimeDescriptor, history: [], thinkingEnabled: false))
            note(engine, thread, "original")
            refresh(engine, thread, "original")
            XCTAssertTrue(engine.chatSession(for: thread.runtimeDescriptor, history: [], thinkingEnabled: false)?.session === original.session, label)
            refresh(engine, thread, "changed")
            let changed = try XCTUnwrap(engine.chatSession(for: thread.runtimeDescriptor, history: [], thinkingEnabled: false))
            XCTAssertFalse(changed.session === original.session, label)
        }
    }

    @MainActor
    func testStableNativeSessionRebindsDispatchWithoutInheritingPriorRunAuthority() async throws {
        let engine = LLMEngine()
        installNativeFixture(on: engine)
        let thread = ChatThread()
        let first = try XCTUnwrap(engine.chatSession(
            for: thread.runtimeDescriptor, history: [], thinkingEnabled: false,
            tools: [toolSchema()], toolDispatch: { _ in "first-run-only" }
        ))
        let second = try XCTUnwrap(engine.chatSession(
            for: thread.runtimeDescriptor, history: [], thinkingEnabled: false,
            tools: [toolSchema()], toolDispatch: { _ in "second-run-only" }
        ))
        XCTAssertTrue(first.session === second.session)
        let dispatch = try XCTUnwrap(second.session.toolDispatch)
        let result = try await dispatch(ToolCall(function: .init(name: "read_file", arguments: [:])))
        XCTAssertEqual(result, "second-run-only")
        let third = try XCTUnwrap(engine.chatSession(
            for: thread.runtimeDescriptor, history: [], thinkingEnabled: false, tools: [toolSchema()]
        ))
        XCTAssertTrue(third.session === second.session)
        XCTAssertNil(third.session.toolDispatch)
    }

    func testQwenToolFingerprintIncludesSameNamedSchemaChangesAndRejectsInvalidJSON() {
        let first = QwenStructuredContinuationPolicy.toolsSignature([toolSchema(description: "first")])
        XCTAssertEqual(first, QwenStructuredContinuationPolicy.toolsSignature([toolSchema(description: "first")]))
        XCTAssertNotEqual(first, QwenStructuredContinuationPolicy.toolsSignature([toolSchema(description: "second")]))
        XCTAssertNotEqual(first, QwenStructuredContinuationPolicy.toolsSignature([toolSchema(pathType: "integer", description: "first")]))
        XCTAssertEqual(QwenStructuredContinuationPolicy.toolsSignature(nil), QwenStructuredContinuationPolicy.toolsSignature([]))
        let invalid: ToolSpec = ["type": "function", "unserializable": Date()]
        XCTAssertNotEqual(QwenStructuredContinuationPolicy.toolsSignature([invalid]), QwenStructuredContinuationPolicy.toolsSignature([invalid]))
        let before = QwenStructuredContinuationPolicy.Fingerprint(
            system: "system", toolsSignature: first, thinkingEnabled: false, reasoningStrength: .low
        )
        let after = QwenStructuredContinuationPolicy.Fingerprint(
            system: "system", toolsSignature: QwenStructuredContinuationPolicy.toolsSignature([toolSchema(pathType: "integer")]),
            thinkingEnabled: false, reasoningStrength: .low
        )
        let plan = QwenStructuredContinuationPolicy.plan(
            cachedPromptTokens: [1, 2, 3], promptTokens: [1, 2, 3, 4],
            cachedFingerprint: before, fingerprint: after
        )
        XCTAssertFalse(plan.reusesPrefix)
        XCTAssertEqual(plan.invalidationReason, "tools changed")
    }

    @MainActor
    private func installNativeFixture(on engine: LLMEngine) {
        engine._installLoadedMetadataForTesting(
            model(format: .mlxSafetensors, name: "Fresh MLX isolation", contextTokens: 65_536),
            tokensPerSecond: 1, simulatesLoadedContainer: true
        )
        engine._installChatContainerForTesting(MLXLMCommon.ModelContainer(context: .init(
            configuration: MLXLMCommon.ModelConfiguration(id: "isolation-no-generation"),
            model: IsolationNoGenerationModel(), processor: StandInUserInputProcessor(),
            tokenizer: IsolationNoGenerationTokenizer()
        )))
    }

    private func model(format: ModelPackageFormat, name: String, contextTokens: Int) -> DiscoveredModel {
        DiscoveredModel(name: name, inspection: ModelPackageInspection(
            canonicalURL: URL(fileURLWithPath: "/tmp/llmini-isolation-\(format.rawValue)", isDirectory: true),
            format: format, architecture: "qwen3_5", kind: .llm,
            capabilities: .init(contextWindow: contextTokens, toolCalling: .declared, thinkingControl: .declared),
            weightLayout: format == .gguf ? .gguf(["model.gguf"]) : .single("model.safetensors"),
            sizeBytes: 1, incompatibilities: [], preOpensThinking: false,
            directEntryCount: 1, isModelPackage: true
        ))
    }

    private func toolSchema(pathType: String = "string", description: String = "Read a path") -> ToolSpec {
        ["type": "function", "function": [
            "name": "read_file", "description": description,
            "parameters": ["type": "object", "properties": ["path": ["type": pathType]], "required": ["path"]] as [String: any Sendable],
        ] as [String: any Sendable]]
    }

    private static func ggufReply(_ text: String) -> AsyncThrowingStream<GGUFGenerationEvent, Error> {
        AsyncThrowingStream { continuation in
            continuation.yield(.chunk(text))
            continuation.yield(.info(.init(promptTokenCount: 12, generationTokenCount: 4, tokensPerSecond: 10)))
            continuation.finish()
        }
    }

    @MainActor
    private func send(
        _ prompt: String, thread: ChatThread, controller: ChatController, runtime: RuntimeCoordinator
    ) async throws {
        XCTAssertTrue(controller.send(prompt: prompt, images: [], videos: [], docs: [], thread: thread, runtime: runtime))
        for _ in 0..<400 where controller.isActive(thread: thread) {
            try await Task.sleep(nanoseconds: 10_000_000)
        }
        if controller.isActive(thread: thread) {
            await controller.pauseAndWait(using: runtime)
            XCTFail("Model-switch fixture did not finish within the bounded wait")
        }
        XCTAssertNil(controller.pendingApproval)
    }

    @MainActor
    private func lastAnswer(in thread: ChatThread) -> String? {
        thread.sortedMessages.last { !$0.isUser && !$0.isTool }?.content
    }
}

extension ModelSwitchIsolationTests {
    @MainActor
    func testN16ParentSubagentParentPreservesExactHybridCheckpointWithoutRAMAdmission() async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("N16-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let store = AgentPromptCacheStore(rootURL: root)
        try await AgentPromptCacheStore.$storeForTesting.withValue(store) {
            try await MLXPromptCheckpointPolicy.$budgetForTesting.withValue(0) {
                let engine = LLMEngine()
                installNativeFixture(on: engine)
                let attention = KVCacheSimple(), recurrent = MambaCache()
                let first = MLXArray((0..<256).map(Float.init)).reshaped([1, 1, 8, 32])
                _ = attention.update(keys: first, values: first)
                recurrent[0] = MLXArray(Int32(73)); recurrent[1] = MLXArray(Int32(9))
                let cache: [KVCache] = [CacheList(recurrent, attention)]
                eval(cache)
                let key = LMOutput.Key<Int>("n16-parent-state")
                var state = LMOutput.State(); state[key] = 73
                let checkpoint = try MLXPromptCheckpoint(cache: cache, tokenCount: 8, state: state)
                let expected = cache.flatMap(\.state).map { $0.asType(.float32).flattened().asArray(Float.self) }
                // The decoded live state is deliberately different from the prefix.
                let tail = MLXArray.zeros([1, 1, 4, 32])
                _ = attention.update(keys: tail, values: tail)
                recurrent[0] = MLXArray(Int32(999)); eval(cache)
                let tokens = Array(1...12)
                let fingerprint = QwenStructuredContinuationPolicy.Fingerprint(system: "parent", toolsSignature: "schemas",
                    thinkingEnabled: false, reasoningStrength: .none)
                let parent = QwenContinuationBox(sessionID: UUID(), cache: cache, promptTokens: tokens, fingerprint: fingerprint)
                parent.checkpoint = checkpoint; parent.stablePrefixTokens = 11
                let identity = AgentPromptCacheIdentity(chatID: UUID(), taskID: UUID(), modelPath: "/fixture",
                    modelFingerprint: "weights", templateSHA256: "template", settings: ["effectiveKVBits": "off"])
                engine._installAgentPromptCacheForTesting(parent, identity: identity)
                let (_, preservation) = try await engine.withPreservedSubagentContinuation {
                    XCTAssertNil(engine.liveAgentContinuationSessionID, "Refused parent RAM is released before the child")
                    engine._installQwenContinuationForTesting()
                    // Auxiliary configuration must not erase the parent disk slot.
                    await engine.configureAgentPromptCache(chatID: identity.chatID, taskID: UUID(), allowsRestore: false, promptSettings: "child")
                }
                XCTAssertTrue(preservation.restored)
                XCTAssertNil(engine.liveAgentContinuationSessionID, "Child tensors must retire before parent disk admission")
                let candidate = try XCTUnwrap(store.inspect(identity: identity, promptTokens: tokens + [13]))
                let restored = try store.load(candidate)
                XCTAssertGreaterThanOrEqual(candidate.tokenCount, checkpoint.tokenCount)
                XCTAssertEqual(restored.state?[key], 73)
                XCTAssertEqual(restored.cache.flatMap(\.state).map { $0.asType(.float32).flattened().asArray(Float.self) }, expected)
                XCTAssertTrue(MLXAgentCacheReusePolicy.checkpointIsAligned(restored.cache, to: candidate.tokenCount))
                XCTAssertTrue(MLXPromptCheckpointPolicy.restorable(tokenCount: candidate.tokenCount,
                    cachedPrompt: Array(tokens.prefix(candidate.tokenCount)), prompt: tokens + [13]))
                await engine.unload()
            }
        }
    }
}
