import AppKit
import Foundation
import MLXLMCommon
import SwiftData
import SwiftUI
import XCTest
@testable import LLMini

/// A view hosted in a window kept off every screen, with SwiftUI's
/// accessibility elements built while `body` runs.
@MainActor
private func mountedOffscreen<V: View>(_ view: V, width: CGFloat, height: CGFloat,
                                       _ body: (NSHostingView<AnyView>) async throws -> Void) async throws {
    let host = NSHostingView(rootView: AnyView(view.frame(width: width, height: height, alignment: .topLeading)
        .background(LLMiniUI.surfaceBase)))
    let window = N30OffscreenWindow.make(width: width, height: height, dark: false)
    window.contentView = host
    host.frame = CGRect(x: 0, y: 0, width: width, height: height)
    try await N30Accessibility.withTree {
        window.orderFront(nil)
        defer { window.orderOut(nil); window.contentView = nil; window.close() }
        try await Task.sleep(for: .milliseconds(500))
        host.layoutSubtreeIfNeeded()
        try await body(host)
    }
}

@MainActor
private func settle(_ host: NSView, milliseconds: Int = 900) async throws {
    host.layoutSubtreeIfNeeded()
    try await Task.sleep(for: .milliseconds(milliseconds))
    host.layoutSubtreeIfNeeded()
}

// MARK: - The "Writing" row in plain Chat

/// Plain Chat with an MCP server writes its tool calls in the first pass of
/// the reply, whose message exists before the model starts. The feed's live
/// row must show the call all the same, as it does in Agent mode.
final class PlainChatWritingRowTests: XCTestCase {
    typealias Stream = @MainActor @Sendable () -> GenerationTokenProgress.Snapshot?

    @MainActor @Observable final class Source {
        var stream: Stream?
        var snapshot: GenerationTokenProgress.Snapshot?
    }

    private struct Harness: View {
        let source: Source
        var body: some View {
            FeedLiveCall().environment(\.liveStreamActivity, source.stream)
        }
    }

    private static func writing(lines: Int, tail: [String]) -> GenerationTokenProgress.Snapshot {
        var snapshot = GenerationTokenProgress.Snapshot(channel: .tool("mcp__blender__execute_blender_code"),
            lastEventAt: 1, toolStartedAt: 1, toolGeneratedTokens: 320)
        snapshot.call = StreamedCallPreview(lineCount: lines, tail: tail)
        return snapshot
    }

    @MainActor
    private func row(_ host: NSView) -> N30Accessibility.Element? {
        N30Accessibility.elements(in: host).first { $0.identifier == "feed-writing-call" }
    }

    /// The row was on screen before the pass had a stream to read (the reply's
    /// message is created when the turn starts); the stream arrives later.
    @MainActor
    func testTheRowShowsTheCallWhenTheStreamArrivesAfterTheRowWasShown() async throws {
        MCPToolLabels.shared.register(server: "blender", displayName: "Blender", tools: ["execute_blender_code"])
        defer { MCPToolLabels.shared.remove(server: "blender") }
        let source = Source()
        source.snapshot = Self.writing(lines: 14, tail: ["import bpy", "bpy.ops.mesh.primitive_cube_add()"])
        try await mountedOffscreen(Harness(source: source), width: 560, height: 160) { host in
            XCTAssertNil(row(host), "nothing to read yet: no row")
            source.stream = { @MainActor [source] in source.snapshot }
            try await settle(host)
            // The feed's own block (`FeedWritingCallBlock`), with what the stream says.
            XCTAssertNotNil(row(host), "the call being written is shown once the stream can be read")
            XCTAssertEqual(FeedWritingCall.from(source.snapshot)?.tool, "Blender · Execute Blender Code")
            // The call is complete: the stream answers, the row goes.
            source.snapshot = .init(channel: .answer, lastEventAt: 2)
            try await settle(host)
            XCTAssertNil(row(host), "the row leaves when the call is complete")
        }
    }

    /// The feed reads the pass of the moment: a row shown before the pass
    /// began and kept across passes follows each pass's call.
    @MainActor
    func testTheRowFollowsThePassOfTheMomentAcrossPasses() async throws {
        MCPToolLabels.shared.register(server: "blender", displayName: "Blender", tools: ["execute_blender_code"])
        defer { MCPToolLabels.shared.remove(server: "blender") }
        let engine = RuntimeCoordinator().engine, threadID = UUID()
        engine.beginContextInspection(runID: UUID(), threadID: threadID)
        engine._installMLXFullHistoryTestingRuntime { _, _, _ in AsyncThrowingStream { $0.finish() } }
        func pass() async throws -> GenerationTokenProgress.Reader {
            _ = try await engine.fullHistoryAgentPassStream(system: "", messages: [.user("Pass")],
                tools: [], parameters: .init(), thinkingEnabled: false)
            return try XCTUnwrap(engine.agentActivityReader(for: threadID))
        }
        let source = Source()
        source.stream = { @MainActor [engine] in engine.agentActivityReader(for: threadID)?.snapshot }
        try await mountedOffscreen(Harness(source: source), width: 560, height: 160) { host in
            XCTAssertNil(row(host), "no pass yet")
            let first = try await pass()
            first.tokens.recordToken(decoded: #"<tool_call>{"name": "mcp__blender__execute_blender_code", "arguments": {"code": "import bpy\nfirst_pass = 1"#)
            first.tokens.flushTargetParserForTesting()
            try await settle(host, milliseconds: Int(PromptProcessingProgress.refreshInterval * 1000) + 900)
            first.tokens.flushTargetParserForTesting()
            try await settle(host)
            XCTAssertNotNil(row(host), "the first pass's call")
            await engine.finishAgentPass(cancel: false)
            try await settle(host)
            XCTAssertNil(row(host), "between passes nothing is written")
            let second = try await pass()
            second.tokens.recordToken(decoded: #"<tool_call>{"name": "mcp__blender__execute_blender_code", "arguments": {"code": "import bpy\nsecond_pass = 2"#)
            second.tokens.flushTargetParserForTesting()
            try await settle(host, milliseconds: Int(PromptProcessingProgress.refreshInterval * 1000) + 900)
            second.tokens.flushTargetParserForTesting()
            try await settle(host)
            XCTAssertNotNil(row(host), "the second pass's call")
            await engine.finishAgentPass(cancel: true)
        }
    }
}

// MARK: - The composer's context counter after a reply

/// After a reply the composer keeps "used / window"; a new chat shows the
/// window alone. A reply run as the app runs it (the controller, the test
/// engines, the conversation on screen) leaves its count in the chat and the
/// composer shows it, after the first reply and after the next.
final class ComposerContextAfterReplyTests: XCTestCase {
    private struct NoModels: ModelCatalogScanning {
        func scan(roots: [URL]) async throws -> ModelCatalogSnapshot { .init(models: []) }
    }

    func testANewChatShowsTheWindowAndAMeasuredChatShowsUsedOfWindow() {
        XCTAssertEqual(ContextMeterPresentation(usedTokens: 0, contextLimit: 65_536).composerLabel, "64K")
        XCTAssertEqual(ContextMeterPresentation(usedTokens: 1_213, contextLimit: 65_536).composerLabel, "1.2K / 64K")
    }

    @MainActor
    private func assertTheComposerFollowsTwoReplies(gguf: Bool, agent: Bool,
                                                    file: StaticString = #filePath, line: UInt = #line) async throws {
        let workspace = TestFixtureDirectory.root.appendingPathComponent("LLMini-Composer-Context-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: workspace, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: workspace) }
        let model = DiscoveredModel(name: "Composer context", inspection: .init(
            canonicalURL: workspace.appendingPathComponent("nonexistent-model"), format: .mlxSafetensors,
            architecture: "qwen3_5", kind: .llm, capabilities: .init(toolCalling: .declared),
            weightLayout: .single("model.safetensors"), sizeBytes: 1, incompatibilities: [],
            preOpensThinking: false, directEntryCount: 1, isModelPackage: true))
        let store = try ChatStore(unavailableReason: "Composer context fixture")
        let thread = try store.createThread(mode: .local)
        thread.agentMode = agent
        thread.projectContextEnabled = agent
        thread.projectPath = agent ? workspace.path : nil
        thread.workspaceAccessMode = .trustReads
        thread.thinkingEnabled = false
        let engine = LLMEngine()
        engine._installLoadedMetadataForTesting(model, tokensPerSecond: 1, simulatesLoadedContainer: true)
        let words = (0..<40).map { " word\($0)" }
        if gguf {
            engine._installGGUFTestingRuntime { _, _, _, _ in
                AsyncThrowingStream { continuation in
                    let producer = Task {
                        for word in words { continuation.yield(.chunk(word)); try? await Task.sleep(for: .milliseconds(30)) }
                        continuation.yield(.info(GGUFGenerationInfo(promptTokenCount: 400, generationTokenCount: 40,
                            tokensPerSecond: 10, stopReason: .stop)))
                        continuation.finish()
                    }
                    continuation.onTermination = { _ in producer.cancel() }
                }
            }
        } else {
            engine._installMLXFullHistoryTestingRuntime { _, _, _ in
                AsyncThrowingStream { continuation in
                    let producer = Task {
                        for word in words { continuation.yield(.chunk(word)); try? await Task.sleep(for: .milliseconds(30)) }
                        continuation.yield(.info(GenerateCompletionInfo(promptTokenCount: 400, generationTokenCount: 40,
                            promptTime: 0.01, generationTime: 0.01, stopReason: .stop)))
                        continuation.finish()
                    }
                    continuation.onTermination = { _ in producer.cancel() }
                }
            }
        }
        let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor())
        runtime.chatAccess = store.persistence
        let controller = ChatController(persistence: store.persistence)
        let library = ModelLibrary(rootPaths: [], persistRootPaths: false, scanner: NoModels())
        let view = ConversationView(thread: thread, controller: controller, bottomDockHeight: 0, agentBarLayout: .inlineWorkspace)
            .environment(runtime).environment(library).environment(store)
        @MainActor func counter(_ host: NSView) -> String? {
            N30Accessibility.elements(in: host).first { $0.identifier == "composer.contextCount" }?.label
        }
        try await mountedOffscreen(view, width: 900, height: 640) { host in
            try await settle(host, milliseconds: 300)
            XCTAssertEqual(counter(host), "Context 0 tokens; model limit unavailable", file: file, line: line)
            for reply in 1...2 {
                XCTAssertTrue(controller.send(prompt: "Say hello \(reply).", images: [], videos: [], docs: [],
                                              thread: thread, runtime: runtime), file: file, line: line)
                for _ in 0..<400 where controller.isActive(thread: thread) { try await Task.sleep(for: .milliseconds(25)) }
                XCTAssertFalse(controller.isActive(thread: thread), file: file, line: line)
                try await settle(host, milliseconds: 1_000)
                XCTAssertGreaterThan(thread.contextTokens, 0, "reply \(reply) leaves its count", file: file, line: line)
                XCTAssertEqual(counter(host), "Context \(thread.contextTokens) tokens; model limit unavailable",
                               "the composer after reply \(reply)", file: file, line: line)
            }
        }
        await engine.unload()
    }

    /// A made-up model whose template either keeps an earlier reply's thought in
    /// the next request (Qwen4's default) or drops it (Qwen3.5). Four bytes are
    /// one token. Returns the figure the composer shows after the first reply
    /// and the size of the second request, counted by the same preflight.
    @MainActor
    private func meterAndNextRequest(gguf: Bool, keepsThought: Bool, thoughtBytes: Int, answerBytes: Int,
                                     file: StaticString = #filePath, line: UInt = #line) async throws
        -> (firstRequest: Int, shown: Int, nextRequest: Int, followUpTokens: Int, thoughtTokens: Int,
            generated: Int, dropsThought: Bool) {
        let workspace = TestFixtureDirectory.root.appendingPathComponent("LLMini-Composer-Thought-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: workspace, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: workspace) }
        let model = DiscoveredModel(name: "Composer thought", inspection: .init(
            canonicalURL: workspace.appendingPathComponent("nonexistent-model"), format: gguf ? .gguf : .mlxSafetensors,
            architecture: "qwen3_5", kind: .llm, capabilities: .init(thinkingControl: .declared),
            weightLayout: .single("model.safetensors"), sizeBytes: 1, incompatibilities: [],
            preOpensThinking: false, directEntryCount: 1, isModelPackage: true))
        let store = try ChatStore(unavailableReason: "Composer thought fixture")
        let thread = try store.createThread(mode: .local)
        thread.thinkingEnabled = true
        let engine = LLMEngine()
        engine._installLoadedMetadataForTesting(model, tokensPerSecond: 1, simulatesLoadedContainer: true)
        let tokens: @Sendable (String) -> Int = { ($0.utf8.count + 3) / 4 }
        let sent: @Sendable (String, String) -> Int = { role, content in
            guard role == "assistant", !keepsThought, let end = content.range(of: "</think>") else { return tokens(content) }
            return tokens(String(content[end.upperBound...]))
        }
        let firstQuestion = "Plan a short walk around the old harbour.", followUp = "Thanks!"
        final class Requests: @unchecked Sendable { var counts: [Int] = [] }
        let requests = Requests()
        let thought = String(String(repeating: "Weighing the route and the weather. ", count: thoughtBytes / 36 + 1).prefix(thoughtBytes))
        let answer = String(String(repeating: "Start at the pier and follow the quay. ", count: answerBytes / 39 + 1).prefix(answerBytes))
        let generated = tokens(thought) + tokens(answer) + 2
        let markThought = { @Sendable in
            await MainActor.run {
                guard let recorder = engine.contextInspection, let pass = recorder.currentPassID else { return }
                recorder.update(pass) { $0.reasoningTokens = tokens(thought) }
            }
        }
        let chunks = ["<think>", thought, "</think>", answer]
        if gguf {
            engine._installGGUFTestingRuntime(preflight: { messages, _ in
                let count = messages.reduce(0) { $0 + sent($1.role, $1.content) }
                if messages.contains(where: { $0.content == firstQuestion }) { requests.counts.append(count) }
                return count
            }) { _, _, _, _ in
                AsyncThrowingStream { continuation in
                    let producer = Task {
                        for chunk in chunks { continuation.yield(.chunk(chunk)) }
                        await markThought()
                        continuation.yield(.info(GGUFGenerationInfo(promptTokenCount: 0, generationTokenCount: generated,
                            tokensPerSecond: 10, stopReason: .stop)))
                        continuation.finish()
                    }
                    continuation.onTermination = { _ in producer.cancel() }
                }
            }
        } else {
            engine._installMLXFullHistoryTestingRuntime(preflight: { messages, _ in
                let count = messages.reduce(0) { $0 + sent($1.role.rawValue, $1.content) }
                if messages.contains(where: { $0.content == firstQuestion }) { requests.counts.append(count) }
                return count
            }) { _, _, _ in
                AsyncThrowingStream { continuation in
                    let producer = Task {
                        for chunk in chunks { continuation.yield(.chunk(chunk)) }
                        await markThought()
                        continuation.yield(.info(GenerateCompletionInfo(promptTokenCount: 0, generationTokenCount: generated,
                            promptTime: 0.01, generationTime: 0.01, stopReason: .stop)))
                        continuation.finish()
                    }
                    continuation.onTermination = { _ in producer.cancel() }
                }
            }
        }
        let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor())
        runtime.chatAccess = store.persistence
        let controller = ChatController(persistence: store.persistence)
        func ask(_ prompt: String) async throws {
            XCTAssertTrue(controller.send(prompt: prompt, images: [], videos: [], docs: [], thread: thread, runtime: runtime),
                          file: file, line: line)
            for _ in 0..<400 where controller.isActive(thread: thread) { try await Task.sleep(for: .milliseconds(25)) }
            XCTAssertFalse(controller.isActive(thread: thread), file: file, line: line)
        }
        try await ask(firstQuestion)
        let shown = thread.contextTokens
        let drops = engine.chatDropsEarlierThoughts(thinkingEnabled: true)
        try await ask(followUp)
        await engine.unload()
        XCTAssertEqual(requests.counts.count, 2, file: file, line: line)
        return (requests.counts.first ?? 0, shown, requests.counts.last ?? 0, tokens(followUp), tokens(thought), generated, drops)
    }

    /// The figure between turns is the next request without its new message,
    /// whether the template keeps the earlier thought or drops it. The shape of
    /// the owner's Qwen4 turns: 87 + 849 generated (449 of it thought) → 960.
    @MainActor
    func testTheFigureBetweenTurnsIsTheNextRequestForAKeepAndADropTemplate() async throws {
        for gguf in [false, true] {
            for keepsThought in [true, false] {
                let lane = (gguf ? "GGUF" : "MLX") + (keepsThought ? " keeps" : " drops")
                let result = try await meterAndNextRequest(gguf: gguf, keepsThought: keepsThought,
                                                           thoughtBytes: 1_796, answerBytes: 1_588)
                XCTAssertEqual(result.dropsThought, !keepsThought, lane)
                XCTAssertGreaterThanOrEqual(result.nextRequest, result.shown, "never above the next request: \(lane)")
                XCTAssertLessThanOrEqual(result.nextRequest - result.shown, result.followUpTokens + 2,
                                         "the next request is the figure plus the new message: \(lane)")
                XCTAssertEqual(result.shown - result.firstRequest,
                               keepsThought ? result.generated : result.generated - result.thoughtTokens, lane)
            }
        }
    }

    /// Automatic compaction reads this figure: a kept long thought counts at its
    /// true size, so compaction comes in time; a dropped one does not bring it early.
    @MainActor
    func testCompactionSeesAKeptThoughtAndIgnoresADroppedOne() async throws {
        for keepsThought in [true, false] {
            let result = try await meterAndNextRequest(gguf: true, keepsThought: keepsThought,
                                                       thoughtBytes: 48_000, answerBytes: 1_600)
            let compacts = ContextCompactionPolicy.shouldCompact(usedTokens: result.shown, contextLimit: 16_384,
                triggerRatio: ContextCompactionPolicy.defaultTriggerRatio, reservedOutputTokens: 4_096,
                sourceMessageCount: ContextCompactionPolicy.minimumSourceMessages)
            XCTAssertEqual(compacts, keepsThought, "shown \(result.shown), next request \(result.nextRequest)")
            XCTAssertEqual(ContextCompactionPolicy.shouldCompact(usedTokens: result.nextRequest - result.followUpTokens,
                contextLimit: 16_384, triggerRatio: ContextCompactionPolicy.defaultTriggerRatio, reservedOutputTokens: 4_096,
                sourceMessageCount: ContextCompactionPolicy.minimumSourceMessages), compacts, "the same verdict as the true size")
        }
    }

    @MainActor func testPlainChatMLXReplies() async throws { try await assertTheComposerFollowsTwoReplies(gguf: false, agent: false) }
    @MainActor func testPlainChatGGUFReplies() async throws { try await assertTheComposerFollowsTwoReplies(gguf: true, agent: false) }
    @MainActor func testAgentGGUFReplies() async throws { try await assertTheComposerFollowsTwoReplies(gguf: true, agent: true) }

    private final class ReplyScript: @unchecked Sendable {
        private let lock = NSLock()
        private var replies = 0, released = false
        func next() -> Int { lock.withLock { replies += 1; return replies } }
        var isReleased: Bool { lock.withLock { released } }
        func release() { lock.withLock { released = true } }
    }

    /// Editing and sending the second message again removes the second turn.
    /// Until the new reply is measured the composer must not show the size of
    /// the removed turn; afterwards it shows the new reply's count.
    @MainActor
    func testAReplayedTurnShowsNoSizeOfTheRemovedTurn() async throws {
        let workspace = TestFixtureDirectory.root.appendingPathComponent("LLMini-Composer-Replay-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: workspace, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: workspace) }
        let model = DiscoveredModel(name: "Composer replay", inspection: .init(
            canonicalURL: workspace.appendingPathComponent("nonexistent-model"), format: .mlxSafetensors,
            architecture: "qwen3_5", kind: .llm, capabilities: .init(toolCalling: .declared),
            weightLayout: .single("model.safetensors"), sizeBytes: 1, incompatibilities: [],
            preOpensThinking: false, directEntryCount: 1, isModelPackage: true))
        let store = try ChatStore(unavailableReason: "Composer replay fixture")
        let thread = try store.createThread(mode: .local)
        thread.thinkingEnabled = false
        let engine = LLMEngine()
        engine._installLoadedMetadataForTesting(model, tokensPerSecond: 1, simulatesLoadedContainer: true)
        let script = ReplyScript()
        engine._installMLXFullHistoryTestingRuntime { _, _, _ in
            AsyncThrowingStream { continuation in
                let reply = script.next()
                let producer = Task {
                    while reply == 3 && !script.isReleased { try? await Task.sleep(for: .milliseconds(10)) }
                    continuation.yield(.chunk(" reply\(reply)"))
                    continuation.yield(.info(GenerateCompletionInfo(promptTokenCount: 1_000 * reply, generationTokenCount: 40,
                        promptTime: 0.01, generationTime: 0.01, stopReason: .stop)))
                    continuation.finish()
                }
                continuation.onTermination = { _ in producer.cancel() }
            }
        }
        let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor())
        runtime.chatAccess = store.persistence
        let controller = ChatController(persistence: store.persistence)
        func waitForTheReply() async throws {
            for _ in 0..<400 where controller.isActive(thread: thread) { try await Task.sleep(for: .milliseconds(25)) }
            XCTAssertFalse(controller.isActive(thread: thread))
        }
        func shown() async -> Int {
            _ = ConversationView.lastMeasuredContextTokens(thread: thread, engine: engine)
            await engine.savedContextPresentation.waitForIdle()
            return thread.contextTokens > 0 ? thread.contextTokens
                : ConversationView.lastMeasuredContextTokens(thread: thread, engine: engine) ?? 0
        }
        for reply in 1...2 {
            XCTAssertTrue(controller.send(prompt: "Say hello \(reply).", images: [], videos: [], docs: [],
                                          thread: thread, runtime: runtime))
            try await waitForTheReply()
        }
        // The test engine leaves no prompt size in a pass; a real model does.
        // Give each saved pass the prompt size its reply had, as a real run saves it.
        for (index, record) in thread.runRecords.sorted(by: { $0.createdAt < $1.createdAt }).enumerated() {
            var metrics = try XCTUnwrap(JSONSerialization.jsonObject(with: XCTUnwrap(record.generationMetricsData)) as? [String: Any])
            var passes = try XCTUnwrap(metrics["passes"] as? [[String: Any]])
            passes[passes.count - 1]["promptTokens"] = 1_000 * (index + 1)
            metrics["passes"] = passes
            record.generationMetricsData = try JSONSerialization.data(withJSONObject: metrics)
        }
        thread.contextTokens = 0
        let removedTurnSize = await shown()
        XCTAssertEqual(removedTurnSize, 2_040, "the composer's fallback is the second turn's prompt and reply")
        let second = try XCTUnwrap(thread.messages.filter(\.isUser).sorted { $0.timestamp < $1.timestamp }.last)
        XCTAssertTrue(controller.replay(userMessage: second, replacementPrompt: "Say goodbye.", in: thread, runtime: runtime))
        let during = await shown()
        print("composer during the replayed turn: \(during); removed turn: \(removedTurnSize)")
        XCTAssertNotEqual(during, removedTurnSize, "the removed turn's size is not shown for the shorter conversation")
        script.release()
        try await waitForTheReply()
        let after = await shown()
        print("composer after the replayed turn: \(after)")
        XCTAssertGreaterThan(thread.contextTokens, 0)
        XCTAssertEqual(after, thread.contextTokens)
        await engine.unload()
    }

    // MARK: The live cache after a reply, with the model selected in the library

    /// The library the app has: the one loaded model, selected. Nothing on
    /// disk is scanned and no external engine is looked for.
    private struct OneModel: ModelCatalogScanning {
        let model: DiscoveredModel
        func scan(roots: [URL]) async throws -> ModelCatalogSnapshot {
            guard roots.isEmpty else { throw CocoaError(.fileReadNoPermission) }
            return .init(models: [model])
        }
    }

    /// Two thinking replies run as the app runs them, with the composer's
    /// model the loaded one (so its controls are live, as in the app): after
    /// each reply the chat keeps its count, nothing resets the live cache, and
    /// the composer shows the count. Then a real settings change drops the
    /// cache: the composer still shows the conversation's last measured size.
    @MainActor
    private func assertTheLiveCacheOutlivesTwoThinkingReplies(gguf: Bool, agent: Bool,
                                                              file: StaticString = #filePath, line: UInt = #line) async throws {
        let workspace = TestFixtureDirectory.root.appendingPathComponent("LLMini-Live-Cache-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: workspace, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: workspace) }
        let promptCache = AgentPromptCacheStore(rootURL: workspace.appendingPathComponent("PromptCache", isDirectory: true))
        let model = DiscoveredModel(name: "Thinking chat", inspection: .init(
            canonicalURL: workspace.appendingPathComponent("nonexistent-model"), format: .mlxSafetensors,
            architecture: "qwen3_5", kind: .llm, capabilities: .init(toolCalling: .declared, thinkingControl: .declared),
            weightLayout: .single("model.safetensors"), sizeBytes: 1, incompatibilities: [],
            preOpensThinking: false, directEntryCount: 1, isModelPackage: true))
        let store = try ChatStore(unavailableReason: "Live cache fixture")
        let thread = try store.createThread(mode: .local)
        thread.agentMode = agent
        thread.projectContextEnabled = agent
        thread.projectPath = agent ? workspace.path : nil
        thread.workspaceAccessMode = .trustReads
        thread.thinkingEnabled = true
        thread.reasoningStrength = .low
        let engine = LLMEngine()
        engine._installLoadedMetadataForTesting(model, tokensPerSecond: 1, simulatesLoadedContainer: true)
        // A reply with a thought, as a thinking model writes it.
        let chunks = ["<think>", " The", " user", " greets", " me", ".", "</think>"] + (0..<33).map { " word\($0)" }
        if gguf {
            engine._installGGUFTestingRuntime { _, _, _, _ in
                AsyncThrowingStream { continuation in
                    let producer = Task {
                        for chunk in chunks { continuation.yield(.chunk(chunk)); try? await Task.sleep(for: .milliseconds(20)) }
                        continuation.yield(.info(GGUFGenerationInfo(promptTokenCount: 400, generationTokenCount: 40,
                            tokensPerSecond: 10, stopReason: .stop)))
                        continuation.finish()
                    }
                    continuation.onTermination = { _ in producer.cancel() }
                }
            }
        } else {
            engine._installMLXFullHistoryTestingRuntime { [engine] _, _, _ in
                // The prompt size a real pass records when its input is prepared.
                if let recorder = engine.contextInspection, let pass = recorder.currentPassID {
                    recorder.update(pass) { $0.promptTokens = 400 }
                }
                return AsyncThrowingStream { continuation in
                    let producer = Task {
                        for chunk in chunks { continuation.yield(.chunk(chunk)); try? await Task.sleep(for: .milliseconds(20)) }
                        continuation.yield(.info(GenerateCompletionInfo(promptTokenCount: 400, generationTokenCount: 40,
                            promptTime: 0.01, generationTime: 0.01, stopReason: .stop)))
                        continuation.finish()
                    }
                    continuation.onTermination = { _ in producer.cancel() }
                }
            }
        }
        let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor())
        runtime.chatAccess = store.persistence
        let controller = ChatController(persistence: store.persistence)
        let library = ModelLibrary(rootPaths: [], persistRootPaths: false, scanner: OneModel(model: model),
                                   externalEngineLayout: nil)
        await library.scan()
        library.pick(model.id)
        XCTAssertEqual(library.selectedModel?.id, model.id, file: file, line: line)
        let view = ConversationView(thread: thread, controller: controller, bottomDockHeight: 0, agentBarLayout: .inlineWorkspace)
            .environment(runtime).environment(library).environment(store)
        @MainActor func counter(_ host: NSView) -> String? {
            N30Accessibility.elements(in: host).first { $0.identifier == "composer.contextCount" }?.label
        }
        try await AgentPromptCacheStore.$storeForTesting.withValue(promptCache) {
            try await mountedOffscreen(view, width: 900, height: 640) { host in
                try await settle(host, milliseconds: 600)
                XCTAssertTrue(counter(host)?.hasPrefix("Context 0 ") == true, "a chat with no reply: \(counter(host) ?? "nil")",
                              file: file, line: line)
                // Whatever the composer adopted on appearing happened before any cache existed.
                let epoch = engine._sessionIsolationSnapshotForTesting.ggufPrefixEpoch
                if !gguf { engine._installQwenContinuationForTesting() }
                for reply in 1...2 {
                    XCTAssertTrue(controller.send(prompt: "Say hello \(reply).", images: [], videos: [], docs: [],
                                                  thread: thread, runtime: runtime), file: file, line: line)
                    for _ in 0..<400 where controller.isActive(thread: thread) { try await Task.sleep(for: .milliseconds(25)) }
                    XCTAssertFalse(controller.isActive(thread: thread), file: file, line: line)
                    try await settle(host, milliseconds: 1_000)
                    XCTAssertGreaterThan(thread.contextTokens, 0, "reply \(reply) leaves its count", file: file, line: line)
                    XCTAssertEqual(engine._sessionIsolationSnapshotForTesting.ggufPrefixEpoch, epoch,
                                   "nothing reset the live cache after reply \(reply)", file: file, line: line)
                    if !gguf {
                        XCTAssertNotNil(engine._liveContinuationForTesting, "the live cache is still held after reply \(reply)",
                                        file: file, line: line)
                    }
                    XCTAssertTrue(counter(host)?.hasPrefix("Context \(thread.contextTokens) ") == true,
                                  "the composer after reply \(reply): \(counter(host) ?? "nil")", file: file, line: line)
                }
                guard !gguf, !agent else { return }
                // A real change of what the model reads: the cache goes, and so does the live count.
                try ChatModeSettingsPersistence.save(thread, store: store, operation: "save model thinking",
                    invalidateSession: { runtime.invalidateSession(for: thread.runtimeDescriptor) }) { $0.reasoningStrength = .medium }
                XCTAssertEqual(thread.contextTokens, 0, file: file, line: line)
                XCTAssertNil(engine._liveContinuationForTesting, file: file, line: line)
                try await settle(host, milliseconds: 1_000)
                XCTAssertTrue(counter(host)?.hasPrefix("Context 440 ") == true,
                              "the composer keeps the conversation's last measured size: \(counter(host) ?? "nil")",
                              file: file, line: line)
            }
        }
        await engine.unload()
    }

    @MainActor func testPlainChatMLXThinkingRepliesKeepTheLiveCache() async throws {
        try await assertTheLiveCacheOutlivesTwoThinkingReplies(gguf: false, agent: false)
    }
    @MainActor func testPlainChatGGUFThinkingRepliesKeepTheLiveCache() async throws {
        try await assertTheLiveCacheOutlivesTwoThinkingReplies(gguf: true, agent: false)
    }
    /// The structured runtime an ordinary Chat with MCP tools runs on.
    @MainActor func testStructuredGGUFThinkingRepliesKeepTheLiveCache() async throws {
        try await assertTheLiveCacheOutlivesTwoThinkingReplies(gguf: true, agent: true)
    }

    @MainActor @Observable final class MeterSource {
        var meter = ContextMeterPresentation(usedTokens: 0, contextLimit: 65_536)
        var generating = false
    }

    private struct MeterHarness: View {
        let source: MeterSource
        var body: some View {
            var field = PromptField(isGenerating: source.generating, isModelLoaded: true, isInputEnabled: true,
                disabledPlaceholder: "", supportsImages: false, supportsVideo: false, attachmentsEnabled: true,
                maximumPromptBytes: ChatContentPolicy.maxUserPromptBytes, queuedTurns: [],
                onSend: { _, _, _, _ in false }, onQueue: { _, _, _, _, _, _ in false },
                onRemoveQueuedTurn: { _ in }, onStop: {})
            field.contextMeter = source.meter
            field.contextDetails = AnyView(Text(verbatim: "Runtime details"))
            field.leadingItems = [.init("mode", Button("Chat") {}.accessibilityIdentifier("composer.mode"))]
            field.trailingItems = [.init("model", Button("Local model") {}.accessibilityIdentifier("composer.model"))]
            return field.padding(16).environment(RuntimeCoordinator())
                .environment(ModelLibrary(rootPaths: [], persistRootPaths: false))
        }
    }

    @MainActor
    private func picture(_ steps: [(ContextMeterPresentation, Bool)]) async throws -> [UInt8] {
        let source = MeterSource()
        var bytes: [UInt8] = []
        try await mountedOffscreen(MeterHarness(source: source), width: 720, height: 180) { host in
            for (meter, generating) in steps {
                source.meter = meter; source.generating = generating
                try await settle(host, milliseconds: 400)
            }
            let bitmap = try XCTUnwrap(host.bitmapImageRepForCachingDisplay(in: host.bounds))
            host.cacheDisplay(in: host.bounds, to: bitmap)
            bytes = Array(UnsafeBufferPointer(start: bitmap.bitmapData, count: bitmap.bytesPerRow * bitmap.pixelsHigh))
        }
        return bytes
    }

    /// The composer's row keeps no width from the reading it had before.
    @MainActor
    func testTheComposerRowAfterAReplyIsTheRowOfItsReading() async throws {
        let after = ContextMeterPresentation(usedTokens: 1_077, contextLimit: 65_536)
        let lived = try await picture([(.init(usedTokens: 0, contextLimit: 65_536), false),
            (.init(usedTokens: 400, contextLimit: 65_536), true), (.init(usedTokens: 413, contextLimit: 65_536), true),
            (after, true), (after, false)])
        let fresh = try await picture([(after, false)])
        XCTAssertFalse(fresh.isEmpty)
        XCTAssertEqual(zip(lived, fresh).filter { $0 != $1 }.count, 0)
    }
}

// MARK: - The MCP result card

/// A server that sends its JSON as text and the same data as structured
/// content: the card shows it once; the model reads exactly what it read.
final class MCPResultDisplayTests: XCTestCase {
    private actor ResultTransport: MCPTransport {
        let result: JSONValue
        init(_ result: JSONValue) { self.result = result }
        func request(method: String, params: JSONValue?) async throws -> JSONValue { result }
        func notify(method: String, params: JSONValue?) async throws {}
        func close() async {}
    }

    private static let sceneText = "{\n  \"name\": \"Cube\",\n  \"type\": \"MESH\",\n  \"location\": [\n    0.0,\n    0.0,\n    1.0\n  ]\n}"

    private func mapped(text: String?, structured: JSONValue?) async throws -> String {
        var result: [String: JSONValue] = ["content": .array(text.map { [.object(["type": .string("text"), "text": .string($0)])] } ?? [])]
        if let structured { result["structuredContent"] = structured }
        return try await MCPClient(transport: ResultTransport(.object(result))).callToolResult(name: "get_object_info", arguments: [:]).text
    }

    private func card(_ content: String) -> String {
        ToolResultDisplay.make(toolName: "mcp__blender__get_object_info", content: content, diff: nil).text
    }

    private func object(_ text: String) -> NSDictionary? {
        (try? JSONSerialization.jsonObject(with: Data(text.utf8))) as? NSDictionary
    }

    func testTheModelReadsTheTextAndTheStructuredContentByteForByte() async throws {
        let text = try await mapped(text: Self.sceneText, structured: .object(["result": .string(Self.sceneText)]))
        let structured = try JSONSerialization.data(withJSONObject: ["result": Self.sceneText], options: [.sortedKeys, .fragmentsAllowed])
        XCTAssertEqual(Data(text.utf8), Data((Self.sceneText + "\n").utf8) + structured,
                       "the model's text is the text block, a line break and the structured content")
        XCTAssertTrue(text.hasSuffix(#"{"result":"{\n  \"name\": \"Cube\","#
            + #"\n  \"type\": \"MESH\",\n  \"location\": [\n    0.0,\n    0.0,\n    1.0\n  ]\n}"}"#))
    }

    func testTextWrappedAsAResultStringIsShownOnce() async throws {
        let content = try await mapped(text: Self.sceneText, structured: .object(["result": .string(Self.sceneText)]))
        XCTAssertEqual(card(content), Self.sceneText)
    }

    func testCompactTextAndTheSameStructuredObjectAreShownOncePrettyPrinted() async throws {
        let compact = #"{"location":[0,0,1],"name":"Cube"}"#
        let content = try await mapped(text: compact,
            structured: .object(["name": .string("Cube"), "location": .array([.int(0), .int(0), .int(1)])]))
        let shown = card(content)
        XCTAssertEqual(object(shown), object(compact), shown)
        XCTAssertTrue(shown.contains("\n"), "pretty-printed: \(shown)")
        XCTAssertEqual(shown.components(separatedBy: "Cube").count, 2, "once: \(shown)")
    }

    func testAnObjectWrappedInAContentKeyIsShownOnce() async throws {
        let content = try await mapped(text: Self.sceneText, structured: .object(["content": .object([
            "name": .string("Cube"), "type": .string("MESH"), "location": .array([.double(0), .double(0), .double(1)])])]))
        XCTAssertEqual(card(content), Self.sceneText)
    }

    func testTextThatIsTheJSONEscapedFormOfTheStructuredObjectIsShownOnce() async throws {
        let escaped = #""{\"name\": \"Cube\", \"type\": \"MESH\"}""#
        let content = try await mapped(text: escaped, structured: .object(["name": .string("Cube"), "type": .string("MESH")]))
        let shown = card(content)
        XCTAssertEqual(object(shown), ["name": "Cube", "type": "MESH"] as NSDictionary, shown)
        XCTAssertEqual(shown.components(separatedBy: "Cube").count, 2, "once: \(shown)")
    }

    func testDifferentTextAndStructuredContentAreBothShownAsToday() async throws {
        let content = try await mapped(text: "The scene has 3 objects.", structured: .object(["count": .int(3)]))
        XCTAssertEqual(card(content), "The scene has 3 objects.\n{\"count\":3}")
        let other = try await mapped(text: Self.sceneText, structured: .object(["result": .string("Cube moved")]))
        XCTAssertEqual(card(other), other)
        let only = try await mapped(text: nil, structured: .object(["name": .string("Cube")]))
        XCTAssertEqual(card(only), only)
    }

    /// `true` and `1` are different JSON values: the card shows both as the
    /// model read them. Equal numbers written as 2 and 2.0 are one value.
    func testABooleanAndANumberAreNotTheSameValue() async throws {
        let content = try await mapped(text: #"{"enabled":1,"ratio":2}"#,
                                       structured: .object(["enabled": .bool(true), "ratio": .double(2)]))
        XCTAssertEqual(card(content), content, "the type difference stays visible")
        let flags = try await mapped(text: #"{"flags":[true,0]}"#,
                                     structured: .object(["flags": .array([.int(1), .bool(false)])]))
        XCTAssertEqual(card(flags), flags)
        let same = try await mapped(text: #"{"enabled":true,"ratio":2}"#,
                                    structured: .object(["enabled": .bool(true), "ratio": .double(2)]))
        XCTAssertEqual(object(card(same)), ["enabled": true, "ratio": 2] as NSDictionary)
        XCTAssertFalse(card(same).contains("\n{"), "shown once: \(card(same))")
    }
}

// MARK: - The composer's placeholder during a run

/// While a task runs the composer's field steers it; its placeholder says so.
final class SteeringPlaceholderTests: XCTestCase {
    @MainActor
    private func field(generating: Bool, steering: Bool, enabled: Bool = true, placeholder: String = "") -> some View {
        var field = PromptField(isGenerating: generating, isModelLoaded: true, isInputEnabled: enabled,
            disabledPlaceholder: placeholder, supportsImages: false, supportsVideo: false, attachmentsEnabled: true,
            maximumPromptBytes: ChatContentPolicy.maxUserPromptBytes, queuedTurns: [],
            onSend: { _, _, _, _ in false }, onQueue: { _, _, _, _, _, _ in false },
            onRemoveQueuedTurn: { _ in }, onStop: {})
        field.canSteerCurrentRun = steering
        return field.padding(16).environment(RuntimeCoordinator())
            .environment(ModelLibrary(rootPaths: [], persistRootPaths: false))
    }

    /// The editor's top-left area, where the placeholder is drawn, as RGBA bytes.
    @MainActor
    private func placeholderPixels<V: View>(_ view: V) async throws -> [UInt8] {
        var bytes: [UInt8] = []
        try await mountedOffscreen(view, width: 680, height: 200) { host in
            try await settle(host, milliseconds: 300)
            func views(_ root: NSView) -> [NSView] { root.subviews.flatMap { [$0] + views($0) } }
            let editor = try XCTUnwrap(views(host).lazy.compactMap { $0 as? PromptEditorTextView }.first)
            let area = (editor.enclosingScrollView ?? editor).convert((editor.enclosingScrollView ?? editor).bounds, to: host)
            let rect = CGRect(x: area.minX, y: area.minY, width: min(360, area.width), height: min(40, area.height))
            let bitmap = try XCTUnwrap(host.bitmapImageRepForCachingDisplay(in: host.bounds))
            host.cacheDisplay(in: host.bounds, to: bitmap)
            let scale = CGFloat(bitmap.pixelsWide) / host.bounds.width
            for y in Int(rect.minY * scale)..<Int(rect.maxY * scale) {
                for x in Int(rect.minX * scale)..<Int(rect.maxX * scale) {
                    let color = bitmap.colorAt(x: x, y: y)?.usingColorSpace(.sRGB) ?? .clear
                    bytes += [color.redComponent, color.greenComponent, color.blueComponent, color.alphaComponent]
                        .map { UInt8(max(0, min(255, ($0 * 255).rounded()))) }
                }
            }
        }
        return bytes
    }

    @MainActor
    func testThePlaceholderSaysTheFieldCorrectsTheRunningTask() async throws {
        let idle = try await placeholderPixels(field(generating: false, steering: false))
        let steering = try await placeholderPixels(field(generating: true, steering: true))
        let correcting = try await placeholderPixels(field(generating: false, steering: false, enabled: false,
            placeholder: String(localized: "Correct current task…")))
        let describing = try await placeholderPixels(field(generating: false, steering: false, enabled: false,
            placeholder: String(localized: "Describe a task or ask a question…")))
        XCTAssertFalse(idle.isEmpty)
        XCTAssertEqual(idle, describing, "the idle chat keeps its placeholder")
        XCTAssertNotEqual(steering, idle, "a steering field does not invite a new task")
        XCTAssertEqual(steering, correcting, "a steering field says it corrects the current task")
    }

    func testTheWordsExistInEveryLanguage() throws {
        let url = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("LLMini/Localizable.xcstrings")
        let catalog = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any])
        let strings = try XCTUnwrap(catalog["strings"] as? [String: Any])
        let reference = try XCTUnwrap((strings["Correct current task"] as? [String: Any])?["localizations"] as? [String: Any])
        let entry = try XCTUnwrap((strings["Correct current task…"] as? [String: Any])?["localizations"] as? [String: Any],
                                  "the steering placeholder is in the catalog")
        XCTAssertEqual(Set(entry.keys).subtracting(["en"]), Set(reference.keys).subtracting(["en"]))
        XCTAssertGreaterThanOrEqual(Set(entry.keys).union(["en"]).count, 19)
    }
}
