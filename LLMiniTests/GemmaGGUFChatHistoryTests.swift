import Foundation
import SwiftData
import XCTest
@testable import LLMini

/// Ordinary Chat on GGUF: an earlier Gemma 4 answer goes back to the model
/// without its thought, as on MLX. The app's own Gemma renderer writes an
/// assistant message's text verbatim, so a stored `<think>` block would
/// otherwise reach the next prompt. Other families and the stored message keep
/// what they had; the context preflight counts the rows that are sent.
@MainActor
final class GemmaGGUFChatHistoryTests: XCTestCase {
    final class Captured: @unchecked Sendable {
        private let lock = NSLock()
        private var sentRows: [[GGUFChatMessage]] = []
        private var preflightRows: [[GGUFChatMessage]] = []
        func send(_ rows: [GGUFChatMessage]) -> Int { lock.withLock { sentRows.append(rows); return sentRows.count } }
        func preflight(_ rows: [GGUFChatMessage]) { lock.withLock { preflightRows.append(rows) } }
        var sent: [[GGUFChatMessage]] { lock.withLock { sentRows } }
        var preflights: [[GGUFChatMessage]] { lock.withLock { preflightRows } }
    }

    private func model() -> DiscoveredModel {
        DiscoveredModel(name: "Gemma history fixture", inspection: ModelPackageInspection(
            canonicalURL: URL(fileURLWithPath: "/tmp/llmini-gemma-history-gguf", isDirectory: true),
            format: .gguf, architecture: "gemma4", kind: .llm,
            capabilities: .init(contextWindow: 32_768, toolCalling: .declared, thinkingControl: .declared),
            weightLayout: .gguf(["model.gguf"]), sizeBytes: 1, incompatibilities: [], preOpensThinking: false,
            directEntryCount: 1, isModelPackage: true))
    }

    nonisolated private static func reply(_ text: String) -> AsyncThrowingStream<GGUFGenerationEvent, Error> {
        AsyncThrowingStream { continuation in
            continuation.yield(.chunk(text))
            continuation.yield(.info(.init(promptTokenCount: 12, generationTokenCount: 4, tokensPerSecond: 10)))
            continuation.finish()
        }
    }

    private func send(_ prompt: String, thread: ChatThread, controller: ChatController, runtime: RuntimeCoordinator) async throws {
        XCTAssertTrue(controller.send(prompt: prompt, images: [], videos: [], docs: [], thread: thread, runtime: runtime))
        for _ in 0..<400 where controller.isActive(thread: thread) { try await Task.sleep(nanoseconds: 10_000_000) }
        if controller.isActive(thread: thread) {
            await controller.pauseAndWait(using: runtime)
            XCTFail("The chat fixture did not finish within the bounded wait")
        }
    }

    /// Two chat turns; returns the assistant rows of the second turn's prompt and preflight.
    private func secondTurnHistory(family: GGUFPromptFamily?, firstReply: String)
        async throws -> (sent: [String], preflight: [String], stored: StoredMessage?)
    {
        let persistence = try TemporaryChatStore.makeContainer()
        let context = SwiftData.ModelContext(persistence)
        let thread = ChatThread()
        thread.thinkingEnabled = true
        thread.userMemoryEnabled = false
        thread.projectMemoryEnabled = false
        thread.agentInstructionsEnabled = false
        context.insert(thread)
        try context.save()
        let engine = LLMEngine()
        let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor(), memoryStore: PersistentMemoryStore())
        let controller = ChatController()
        engine._installLoadedMetadataForTesting(model(), tokensPerSecond: 1, simulatesLoadedContainer: true)
        let captured = Captured()
        engine._installGGUFTestingRuntime(promptFamily: family, preflight: { messages, _ in
            captured.preflight(messages)
            return 64
        }) { messages, _, _, _ in
            Self.reply(captured.send(messages) == 1 ? firstReply : "SECOND-ANSWER")
        }
        try await send("First question", thread: thread, controller: controller, runtime: runtime)
        let stored = thread.sortedMessages.last { !$0.isUser && !$0.isTool }
        try await send("Second question", thread: thread, controller: controller, runtime: runtime)
        let assistant: ([GGUFChatMessage]) -> [String] = { $0.filter { $0.role == "assistant" }.map(\.content) }
        return (assistant(captured.sent.last ?? []), assistant(captured.preflights.last ?? []), stored)
    }

    func testEarlierGemmaGGUFAnswerGoesBackWithoutItsThought() async throws {
        let result = try await secondTurnHistory(family: .gemmaTools,
            firstReply: "<|channel>thought\nPRIVATE-THOUGHT about the trip.<channel|>PUBLIC-ANSWER")
        // The stored message and what the user sees keep the thought.
        let parsed = try XCTUnwrap(result.stored).parsedThinking
        XCTAssertEqual(parsed.answer, "PUBLIC-ANSWER")
        XCTAssertEqual(parsed.thinking, "PRIVATE-THOUGHT about the trip.")
        XCTAssertEqual(result.sent, ["PUBLIC-ANSWER"])
        XCTAssertEqual(result.preflight, result.sent, "the preflight counts the rows that are sent")
    }

    func testOtherGGUFFamiliesAndGemmaAnswersWithoutThoughtAreUnchanged() async throws {
        let other = try await secondTurnHistory(family: nil, firstReply: "<think>OTHER-THOUGHT</think>OTHER-ANSWER")
        let stored = try XCTUnwrap(other.stored).content
        XCTAssertTrue(stored.contains("OTHER-THOUGHT"))
        XCTAssertEqual(other.sent, [stored], "a non-Gemma family gets the stored text, its template decides")
        XCTAssertEqual(other.preflight, other.sent)
        let plain = try await secondTurnHistory(family: .gemmaTools, firstReply: "PLAIN-ANSWER")
        XCTAssertEqual(plain.sent, [try XCTUnwrap(plain.stored).content])
        XCTAssertEqual(plain.preflight, plain.sent)
    }
}
