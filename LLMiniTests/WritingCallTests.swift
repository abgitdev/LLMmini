import AppKit
import Foundation
import MLXLMCommon
import SwiftData
import SwiftUI
import XCTest
@testable import LLMini

/// While a model writes a tool call the chat moves: the thought before it is
/// finished at once, and a bounded live view shows the call being written.
final class WritingCallTests: XCTestCase {
    // MARK: The live view of the call (the progress snapshot)

    /// Feeds `fragments` as producer tokens and returns the call after the
    /// display parser has published it.
    private func call(after fragments: [String], progress: GenerationTokenProgress = GenerationTokenProgress(),
                      sampling: ((StreamedCallPreview?) -> Void)? = nil) async throws -> GenerationTokenProgress.Snapshot {
        for fragment in fragments {
            progress.recordToken(decoded: fragment)
            if let sampling { progress.flushTargetParserForTesting(); sampling(progress.snapshot.call) }
        }
        progress.flushTargetParserForTesting()
        // A burst is shown one display interval after it ends.
        try await Task.sleep(for: .milliseconds(Int(PromptProcessingProgress.refreshInterval * 1000) + 150))
        progress.flushTargetParserForTesting()
        return progress.snapshot
    }

    /// The JSON text of `value` without its quotes, cut into pieces of `size` bytes.
    private func escapedPieces(_ value: String, size: Int) -> [String] {
        let data = try! JSONSerialization.data(withJSONObject: [value], options: [.withoutEscapingSlashes])
        let array = String(decoding: data, as: UTF8.self)
        let inner = Array(array.dropFirst(2).dropLast(2))
        return stride(from: 0, to: inner.count, by: size).map { String(inner[$0..<min($0 + size, inner.count)]) }
    }

    func testA5000LineArgumentStaysWithinFourLinesAndTwoKilobytes() async throws {
        let code = (1...5_000).map { "tower_\($0) = add_tower(\"Tower\($0)\", x=\($0))" }.joined(separator: "\n")
        let snapshot = try await call(after: [#"<tool_call>{"name": "mcp__blender__execute_blender_code", "arguments": {"code": ""#]
            + escapedPieces(code, size: 7))
        let call = try XCTUnwrap(snapshot.call)
        XCTAssertEqual(call.lineCount, 5_000)
        XCTAssertEqual(call.tail.count, StreamedCallText.maximumLines)
        XCTAssertLessThanOrEqual(call.tail.joined(separator: "\n").utf8.count, StreamedCallText.maximumTailBytes)
        XCTAssertEqual(call.tail.last, "tower_5000 = add_tower(\"Tower5000\", x=5000)")
        XCTAssertEqual(call.tail.first, "tower_4997 = add_tower(\"Tower4997\", x=4997)")
    }

    func testEscapesAreDecodedAlsoWhenAChunkEndsInsideOne() async throws {
        let snapshot = try await call(after: [
            #"<tool_call>{"name": "run_code", "arguments": {"code": "first line\"#,
            #"nsecond \"quo"#, #"ted\" back\"#, #"\slash caf\u00"#, #"e9 \ud83d"#, #"\ude00 end"#,
        ])
        let call = try XCTUnwrap(snapshot.call)
        XCTAssertEqual(call.tail, ["first line", "second \"quoted\" back\\slash café 😀 end"])
        XCTAssertEqual(call.lineCount, 2)
    }

    func testTheLongestOfTwoStringArgumentsIsShownAndCounted() async throws {
        let snapshot = try await call(after: [
            #"<tool_call>{"name": "create_note", "arguments": {"title": "Plan", "#,
            #""body": "one\ntwo\nthree", "#, #""tag": "a\nb"}"#,
        ])
        let call = try XCTUnwrap(snapshot.call)
        XCTAssertEqual(call.lineCount, 3)
        XCTAssertEqual(call.tail, ["one", "two", "three"])
    }

    func testACallWithoutAStringArgumentShowsTheCounterOnly() async throws {
        let snapshot = try await call(after: [#"<tool_call>{"name": "set_volume", "arguments": {"level": 7, "mute": false"#])
        let call = try XCTUnwrap(snapshot.call)
        XCTAssertEqual(call.tail, [])
        let row = try XCTUnwrap(FeedWritingCall.from(snapshot))
        XCTAssertEqual(row.tail, [])
        XCTAssertNotNil(row.counter, "the tokens written so far")
        XCTAssertFalse(row.counter?.contains("lines") == true)
    }

    func testUnicodeSplitInsideACharacterStaysReadable() async throws {
        let text = String(repeating: "Привет, мир — ✓ 🚀\n", count: 400)
        let snapshot = try await call(after: [#"<tool_call>{"name": "write_note", "arguments": {"text": ""#]
            + escapedPieces(text, size: 5))
        let call = try XCTUnwrap(snapshot.call)
        XCTAssertEqual(call.tail.last, "Привет, мир — ✓ 🚀")
        XCTAssertFalse(call.tail.joined().contains("\u{FFFD}"))
    }

    func testAnXMLParameterIsReadAsTheCallsText() async throws {
        let snapshot = try await call(after: [
            "<tool_call>\n<function=execute_blender_code>\n<parameter=code>\n", "import bpy\nx = 1 < 2\n", "print(x)",
        ])
        XCTAssertEqual(snapshot.call?.tail, ["import bpy", "x = 1 < 2", "print(x)"])
    }

    func testTheCounterNeverGoesDownAndANewCallStartsAfresh() async throws {
        let progress = GenerationTokenProgress()
        var counts: [Int] = []
        var fragments = [#"<tool_call>{"name": "run_code", "arguments": {"code": "a"#]
        for index in 0..<30 { fragments.append(index % 3 == 0 ? #"\n"# : "x") }
        fragments.append(#"", "note": "short"}}</tool_call>"#)
        let first = try await call(after: fragments, progress: progress) { call in
            if let call { counts.append(call.lineCount) }
        }
        XCTAssertEqual(counts, counts.sorted(), "never down within one call")
        XCTAssertEqual(counts.last, 11)
        XCTAssertNil(first.call, "the call ended: nothing is being written")
        let second = try await call(after: [#"<tool_call>{"name": "run_code", "arguments": {"code": "only one"#], progress: progress)
        XCTAssertEqual(second.call?.lineCount, 1, "a new call counts again from its own text")
    }

    func testAFileWriteKeepsItsOwnPreviewAndHasNoWritingRow() async throws {
        let snapshot = try await call(after: [#"<tool_call>{"name": "write_file", "arguments": {"path": "App.swift", "content": "import SwiftUI\nstruct A {}\n"#])
        XCTAssertNil(snapshot.call)
        XCTAssertNil(FeedWritingCall.from(snapshot), "the file preview is the only live view of a file write")
    }

    // MARK: The row's state

    func testTheRowIsShownWhileACallIsWrittenAndGoesAwayAfter() {
        MCPToolLabels.shared.register(server: "blender", displayName: "Blender", tools: ["execute_blender_code"])
        defer { MCPToolLabels.shared.remove(server: "blender") }
        var writing = GenerationTokenProgress.Snapshot(channel: .tool("mcp__blender__execute_blender_code"), lastEventAt: 1,
            toolStartedAt: 1, toolGeneratedTokens: 6_412)
        writing.call = StreamedCallPreview(lineCount: 203, tail: ["a", "b"])
        let row = FeedWritingCall.from(writing)
        XCTAssertEqual(row?.tool, "Blender · Execute Blender Code")
        XCTAssertEqual(row?.counter, "203 lines · 6,412 tokens")
        XCTAssertEqual(row?.tail, ["a", "b"])
        XCTAssertEqual(writing.label(includesProgress: false), "Writing Blender · Execute Blender Code…")
        XCTAssertTrue(FeedLiveThinkingPolicy.leftThought(writing))
        // The call is complete: the stream answers or ends, the row goes.
        XCTAssertNil(FeedWritingCall.from(.init(channel: .answer, lastEventAt: 2)))
        XCTAssertNil(FeedWritingCall.from(nil))
        XCTAssertFalse(FeedLiveThinkingPolicy.leftThought(.init(channel: .reasoning, lastEventAt: 2)))
    }

    /// The live thought's clock belongs to the pass, not to the view that shows
    /// it: a view made again later (the chat opened again) shows the same start,
    /// and only a new thought starts the clock again.
    func testTheThoughtClockIsThePassesOwnAndSurvivesANewView() throws {
        let progress = GenerationTokenProgress()
        progress.prepare(renderedSuffix: "<|im_start|>assistant\n<think>\n")
        XCTAssertNil(progress.snapshot.reasoningStartedAt, "no clock before the first token")
        progress.recordToken(decoded: "The", now: 100)
        progress.recordToken(decoded: " tyres", now: 130)
        XCTAssertEqual(progress.snapshot.reasoningStartedAt, 100)

        let firstView = Date(timeIntervalSinceReferenceDate: 1_000)
        let shownFirst = try XCTUnwrap(FeedLiveThinkingPolicy.startedAt(progress.snapshot, now: firstView, uptime: 135))
        // The chat is left and opened again 44 seconds later: a new view, the same thought.
        let shownAgain = try XCTUnwrap(FeedLiveThinkingPolicy.startedAt(progress.snapshot,
            now: firstView.addingTimeInterval(44), uptime: 179))
        XCTAssertEqual(shownAgain.timeIntervalSince(shownFirst), 0, accuracy: 0.001)
        XCTAssertEqual(firstView.addingTimeInterval(44).timeIntervalSince(shownAgain), 79, accuracy: 0.001)

        progress.recordToken(decoded: "</think>", now: 180)
        progress.recordToken(decoded: "Drive.", now: 181)
        XCTAssertNil(progress.snapshot.reasoningStartedAt)
        XCTAssertNil(FeedLiveThinkingPolicy.startedAt(progress.snapshot))
        progress.recordToken(decoded: "<think>", now: 190)
        progress.recordToken(decoded: "Again", now: 191)
        XCTAssertEqual(progress.snapshot.reasoningStartedAt, 190, "a new thought has its own clock")
        progress.finish()
        XCTAssertNil(progress.snapshot.reasoningStartedAt)
    }

    func testTheTextThatEndsAThoughtOrOpensACallIsShownAtOnce() {
        XCTAssertTrue(StreamPresentationPolicy.leavesThought("<think>plan the cube</think>", recentCharacters: 9))
        XCTAssertTrue(StreamPresentationPolicy.leavesThought("plan</th" + "ink>\n<tool_call>", recentCharacters: 12))
        XCTAssertFalse(StreamPresentationPolicy.leavesThought("<think>still thinking about x < 2", recentCharacters: 5))
        XCTAssertEqual(LiveThoughtProjection.block("<think>Read the note.</think>\nanswer"), "<think>Read the note.</think>\n")
        XCTAssertEqual(LiveThoughtProjection.block("<think>Read the"), "<think>Read the")
        XCTAssertEqual(LiveThoughtProjection.block("plain answer"), "")
    }

    func testUnclosedThoughtYieldsToTheToolPreviewWhileTheCallIsStillBeingWritten() async throws {
        let progress = GenerationTokenProgress()
        let reached = Gate(), release = Gate()
        let producer = Task {
            for fragment in ["<think>Reviewing the notes.", "<tool_", #"call>{"name":"create_note","arguments":{"text":"first\nsec"#] {
                progress.recordToken(decoded: fragment)
            }
            await reached.open()
            await release.wait()
            progress.recordToken(decoded: #"ond"}}</tool_call>"#)
            progress.finish()
        }
        await reached.wait()
        let halfway = try await call(after: [], progress: progress)
        await release.open()
        await producer.value
        XCTAssertTrue(FeedLiveThinkingPolicy.leftThought(halfway))
        XCTAssertEqual(halfway.writingToolName, ChatController.activityToolName("create_note"))
        XCTAssertEqual(FeedWritingCall.from(halfway)?.tail, ["first", "sec"])
        let oneToken = GenerationTokenProgress.Snapshot(channel: .tool("create_note"), lastEventAt: 1, toolGeneratedTokens: 1)
        XCTAssertEqual(oneToken.writingCounter, "1 token")
        XCTAssertNil(FeedWritingCall.from(progress.snapshot))
    }

    func testQuotedToolMarkerInsideReasoningDoesNotEndTheThought() async throws {
        let snapshot = try await call(after: [
            #"<think>I should write "<tool_call>{\"name\":\"example\"}" as a literal in the guide."#,
            "\n" + #"> <tool_call>{"name":"quoted_example"}"#,
            "\n```xml\n<tool_call>\n</tool_call>\n```\n",
        ])
        XCTAssertFalse(FeedLiveThinkingPolicy.leftThought(snapshot))
        XCTAssertNil(FeedWritingCall.from(snapshot))
    }

    // MARK: The real streaming code (MLX and GGUF Agent passes)

    private final class Gate: @unchecked Sendable {
        private let lock = NSLock()
        private var waiters: [CheckedContinuation<Void, Never>] = []
        private var opened = false
        func wait() async {
            await withCheckedContinuation { continuation in
                let resume = lock.withLock { () -> Bool in
                    if opened { return true }
                    waiters.append(continuation); return false
                }
                if resume { continuation.resume() }
            }
        }
        func open() {
            let all = lock.withLock { () -> [CheckedContinuation<Void, Never>] in opened = true; defer { waiters = [] }; return waiters }
            all.forEach { $0.resume() }
        }
    }

    private final class Passes: @unchecked Sendable {
        private let lock = NSLock()
        private var count = 0
        func next() -> Int { lock.withLock { defer { count += 1 }; return count } }
    }

    private enum Backend { case mlx, gguf }

    /// One Agent run: a pass that thinks, then writes a read_file call that
    /// waits at `gate` half written, then a pass that answers.
    @MainActor
    private func thoughtWhileTheCallIsWritten(_ backend: Backend) async throws -> (whileWriting: ThinkingParser.Result?, after: String) {
        let workspace = TestFixtureDirectory.root.appendingPathComponent("LLMini-Writing-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: workspace, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: workspace) }
        try Data("A note.\n".utf8).write(to: workspace.appendingPathComponent("note.txt"))
        let model = DiscoveredModel(name: "Writing row", inspection: .init(
            canonicalURL: URL(fileURLWithPath: "/tmp/llmini-writing-row"), format: .mlxSafetensors, architecture: "qwen3_5",
            kind: .llm, capabilities: .init(toolCalling: .declared), weightLayout: .single("model.safetensors"), sizeBytes: 1,
            incompatibilities: [], preOpensThinking: false, directEntryCount: 1, isModelPackage: true))
        let thread = ChatThread()
        thread.agentMode = true
        thread.projectContextEnabled = true
        thread.projectPath = workspace.path
        thread.workspaceAccessMode = .trustReads
        thread.thinkingEnabled = true
        thread.agentInstructionsEnabled = false
        thread.userMemoryEnabled = false
        thread.projectMemoryEnabled = false
        let container = try TemporaryChatStore.makeContainer()
        let persistence = ModelContext(container)
        persistence.insert(thread)
        try persistence.save()
        defer { withExtendedLifetime((container, persistence)) {} }
        let engine = LLMEngine()
        engine._installLoadedMetadataForTesting(model, tokensPerSecond: 1, simulatesLoadedContainer: true)
        let gate = Gate(), passes = Passes()
        let thought = "I will read note.txt first."
        switch backend {
        case .mlx:
            engine._installMLXFullHistoryTestingRuntime { _, _, _ in
                let index = passes.next()
                return AsyncThrowingStream { continuation in
                    Task {
                        if index == 0 {
                            continuation.yield(.chunk("<think>" + thought + "</think>"))
                            await gate.wait()
                            continuation.yield(.toolCall(ToolCall(function: .init(name: "read_file",
                                arguments: ["path": .string("note.txt")]), id: UUID().uuidString)))
                        } else {
                            continuation.yield(.chunk("The note says: A note."))
                        }
                        continuation.yield(.info(GenerateCompletionInfo(promptTokenCount: 8, generationTokenCount: 4,
                            promptTime: 0.01, generationTime: 0.01, stopReason: .stop)))
                        continuation.finish()
                    }
                }
            }
        case .gguf:
            engine._installGGUFTestingRuntime { _, _, _, _ in
                let index = passes.next()
                return AsyncThrowingStream { continuation in
                    Task {
                        if index == 0 {
                            continuation.yield(.chunk("<think>" + thought + "</think>\n"))
                            continuation.yield(.chunk(#"<llmini_tool_call>{"name":"read_file","arguments":{"path":"#))
                            await gate.wait()
                            continuation.yield(.chunk(#""note.txt"}}</llmini_tool_call>"#))
                        } else {
                            continuation.yield(.chunk("The note says: A note."))
                        }
                        continuation.yield(.info(GGUFGenerationInfo(promptTokenCount: 8, generationTokenCount: 4,
                            tokensPerSecond: 10, stopReason: .stop)))
                        continuation.finish()
                    }
                }
            }
        }
        let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor())
        let owner = ChatPersistenceCoordinator(contexts: [persistence])
        runtime.chatAccess = owner
        let controller = ChatController(persistence: owner)
        XCTAssertTrue(controller.send(prompt: "Call read_file for note.txt, then say what it says.", images: [], videos: [], docs: [],
                                      thread: thread, runtime: runtime))
        // While the call waits half written: what does the chat show?
        var whileWriting: ThinkingParser.Result?
        for _ in 0..<150 {
            try await Task.sleep(for: .milliseconds(10))
            let assistants: [StoredMessage] = thread.messages.filter { $0.role == "assistant" }
            let assistant = assistants.max { (lhs: StoredMessage, rhs: StoredMessage) in lhs.timestamp < rhs.timestamp }
            if let assistant, ThinkingParser.parse(assistant.content).thinking?.isEmpty == false {
                whileWriting = ThinkingParser.parse(assistant.content)
                if whileWriting?.isThinkingFinished == true { break }
            }
        }
        // Not long enough for the once-a-second presentation to have shown it.
        gate.open()
        for _ in 0..<500 where controller.isActive(thread: thread) { try await Task.sleep(for: .milliseconds(10)) }
        if controller.isActive(thread: thread) { await controller.pauseAndWait(using: runtime) }
        let after = thread.messages.filter { $0.role == "assistant" }.map(\.content).joined(separator: "\n")
        return (whileWriting, after)
    }

    @MainActor
    func testMLXTheThoughtIsFinishedWhileTheCallIsStillWritten() async throws {
        let result = try await thoughtWhileTheCallIsWritten(.mlx)
        XCTAssertEqual(result.whileWriting?.isThinkingFinished, true, "the thought ended before the call was complete")
        XCTAssertEqual(result.whileWriting?.thinking, "I will read note.txt first.")
        XCTAssertTrue(result.after.contains("I will read note.txt first."), "the thought stays")
    }

    @MainActor
    func testGGUFTheThoughtIsFinishedWhileTheCallIsStillWritten() async throws {
        let result = try await thoughtWhileTheCallIsWritten(.gguf)
        XCTAssertEqual(result.whileWriting?.isThinkingFinished, true, "the thought ended before the call was complete")
        XCTAssertEqual(result.whileWriting?.thinking, "I will read note.txt first.")
        // After the pass, the message is what it was before: a GGUF pass that
        // calls a tool keeps its thought out of the stored answer
        // (QueueAdmissionPersistenceTests.testGGUFSteeringAnswerWithNextCallIsVisibleInDeliveredTimeline).
        XCTAssertFalse(result.after.contains("llmini_tool_call"), "protocol text never reaches the message")
        XCTAssertFalse(result.after.contains("note.txt\"}"), "the call's arguments never reach the message")
    }

    // MARK: Exits of a GGUF Agent pass after a live thought was shown

    private enum Exit { case stopMidThought, stopWhileTheCallIsWritten, thrownError }

    /// One GGUF Agent pass that shows a live thought and then leaves without
    /// reaching its projection. Returns the assistant messages as stored.
    @MainActor
    private func ggufExit(_ exit: Exit) async throws -> [(content: String, stoppedDisplay: String?)] {
        let workspace = TestFixtureDirectory.root.appendingPathComponent("LLMini-Exit-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: workspace, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: workspace) }
        try Data("A note.\n".utf8).write(to: workspace.appendingPathComponent("note.txt"))
        let model = DiscoveredModel(name: "Exit", inspection: .init(
            canonicalURL: URL(fileURLWithPath: "/tmp/llmini-writing-exit"), format: .mlxSafetensors, architecture: "qwen3_5",
            kind: .llm, capabilities: .init(toolCalling: .declared), weightLayout: .single("model.safetensors"), sizeBytes: 1,
            incompatibilities: [], preOpensThinking: false, directEntryCount: 1, isModelPackage: true))
        let thread = ChatThread()
        thread.agentMode = true
        thread.projectContextEnabled = true
        thread.projectPath = workspace.path
        thread.workspaceAccessMode = .trustReads
        thread.thinkingEnabled = true
        thread.agentInstructionsEnabled = false
        thread.userMemoryEnabled = false
        thread.projectMemoryEnabled = false
        let container = try TemporaryChatStore.makeContainer()
        let persistence = ModelContext(container)
        persistence.insert(thread)
        try persistence.save()
        defer { withExtendedLifetime((container, persistence)) {} }
        let engine = LLMEngine()
        engine._installLoadedMetadataForTesting(model, tokensPerSecond: 1, simulatesLoadedContainer: true)
        let gate = Gate(), reached = Gate()
        engine._installGGUFTestingRuntime { _, _, _, _ in
            AsyncThrowingStream { continuation in
                Task {
                    switch exit {
                    case .stopMidThought:
                        continuation.yield(.chunk("<think>I will read note.txt"))
                        continuation.yield(.chunk("<tool_call>"))  // shows the unclosed thought at once
                    case .stopWhileTheCallIsWritten:
                        continuation.yield(.chunk("<think>I will read note.txt first.</think>\n"))
                        continuation.yield(.chunk(#"<llmini_tool_call>{"name":"read_file","arguments":{"path":"#))
                    case .thrownError:
                        continuation.yield(.chunk("<think>I will read note.txt first.</think>\n"))
                        continuation.yield(.chunk(#"<llmini_tool_call>{"name":"read_file","#))
                        try? await Task.sleep(for: .milliseconds(100))
                        continuation.finish(throwing: CocoaError(.fileReadCorruptFile))
                        return
                    }
                    reached.open()
                    await gate.wait()
                    continuation.finish(throwing: CancellationError())
                }
            }
        }
        let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor())
        let owner = ChatPersistenceCoordinator(contexts: [persistence])
        runtime.chatAccess = owner
        let controller = ChatController(persistence: owner)
        XCTAssertTrue(controller.send(prompt: "Call read_file for note.txt.", images: [], videos: [], docs: [],
                                      thread: thread, runtime: runtime))
        if exit != .thrownError {
            await reached.wait()
            // The live thought is on screen before the user stops.
            for _ in 0..<100 where !thread.messages.contains(where: { $0.role == "assistant" && $0.content.contains("<think>") }) {
                try await Task.sleep(for: .milliseconds(10))
            }
            XCTAssertTrue(thread.messages.contains { $0.role == "assistant" && $0.content.contains("<think>") }, "a live thought was shown")
            XCTAssertTrue(controller.stop(using: runtime))
        }
        for _ in 0..<500 where controller.isActive(thread: thread) { try await Task.sleep(for: .milliseconds(10)) }
        gate.open()
        if controller.isActive(thread: thread) { await controller.stopAndWait(using: runtime) }
        return thread.messages.filter { $0.role == "assistant" }.map { ($0.content, $0.stoppedAgentPassDisplayText) }
    }

    private func occurrences(_ needle: String, in text: String) -> Int { text.components(separatedBy: needle).count - 1 }

    /// A thrown error ends the pass without a projection: the stored answer is
    /// what it was before the pass, as before live thoughts were shown.
    @MainActor
    func testGGUFAThrownErrorLeavesNoLiveThoughtInTheStoredMessage() async throws {
        let messages = try await ggufExit(.thrownError)
        for message in messages {
            XCTAssertFalse(message.content.contains("I will read note.txt"), "no dangling live thought: \(message.content)")
            XCTAssertFalse(message.content.contains("<think>"), message.content)
        }
    }

    /// Stop keeps the stopped pass as the stopped-pass capture writes it, with
    /// the thought once and not a second time from the live projection.
    @MainActor
    func testGGUFStopMidThoughtKeepsTheThoughtOnceAsTheStoppedPassCaptureWritesIt() async throws {
        let messages = try await ggufExit(.stopMidThought)
        let all = messages.map(\.content).joined(separator: "\n")
        XCTAssertLessThanOrEqual(occurrences("I will read note.txt", in: all), 1, all)
        for message in messages {
            XCTAssertLessThanOrEqual(occurrences("I will read note.txt", in: message.stoppedDisplay ?? ""), 1, message.stoppedDisplay ?? "")
        }
    }

    @MainActor
    func testGGUFStopWhileTheCallIsWrittenKeepsTheThoughtOnce() async throws {
        let messages = try await ggufExit(.stopWhileTheCallIsWritten)
        let all = messages.map(\.content).joined(separator: "\n")
        XCTAssertLessThanOrEqual(occurrences("I will read note.txt first.", in: all), 1, all)
        for message in messages {
            XCTAssertLessThanOrEqual(occurrences("I will read note.txt first.", in: message.stoppedDisplay ?? ""), 1, message.stoppedDisplay ?? "")
        }
    }

    // MARK: Captures

    private static var captureFolder: URL {
        URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent(".local/verification/r2/writing", isDirectory: true)
    }

    @MainActor
    private func capture<V: View>(_ name: String, width: CGFloat, dark: Bool, _ view: V) async throws {
        let host = NSHostingView(rootView: AnyView(view.frame(width: width).environment(\.colorScheme, dark ? .dark : .light)))
        host.appearance = NSAppearance(named: dark ? .darkAqua : .aqua)
        let window = N30OffscreenWindow.make(width: width, height: 300, dark: dark)
        window.contentView = host
        window.orderFront(nil)
        defer { window.orderOut(nil); window.contentView = nil; window.close() }
        try await Task.sleep(for: .milliseconds(250))
        host.layoutSubtreeIfNeeded()
        let height = max(40, ceil(host.fittingSize.height))
        window.setContentSize(NSSize(width: width, height: height))
        host.setFrameSize(NSSize(width: width, height: height))
        try await Task.sleep(for: .milliseconds(150))
        host.layoutSubtreeIfNeeded()
        let bitmap = try XCTUnwrap(host.bitmapImageRepForCachingDisplay(in: host.bounds))
        host.cacheDisplay(in: host.bounds, to: bitmap)
        try FileManager.default.createDirectory(at: Self.captureFolder, withIntermediateDirectories: true)
        try XCTUnwrap(bitmap.representation(using: .png, properties: [:]))
            .write(to: Self.captureFolder.appendingPathComponent("\(name)-\(dark ? "dark" : "light").png"))
    }

    @MainActor
    func testCaptures() async throws {
        MCPToolLabels.shared.register(server: "blender", displayName: "Blender", tools: ["execute_blender_code"])
        defer { MCPToolLabels.shared.remove(server: "blender") }
        var snapshot = GenerationTokenProgress.Snapshot(channel: .tool("mcp__blender__execute_blender_code"), lastEventAt: 1,
            toolStartedAt: ProcessInfo.processInfo.systemUptime - 221, toolGeneratedTokens: 6_412)
        snapshot.call = StreamedCallPreview(lineCount: 203, tail: [
            "gate.scale = (1.4, 0.3, 1.6)", "for i, tower in enumerate(towers):",
            "    add_battlements(tower, count=10)", "print(\"Castle ready:\", len(towers), \"towers\")"])
        let row = try XCTUnwrap(FeedWritingCall.from(snapshot))
        var counterOnly = GenerationTokenProgress.Snapshot(channel: .tool("mcp__blender__execute_blender_code"), lastEventAt: 1,
            toolStartedAt: 1, toolGeneratedTokens: 48)
        counterOnly.call = StreamedCallPreview(lineCount: 1, tail: [])
        let short = try XCTUnwrap(FeedWritingCall.from(counterOnly))
        let implicit = try await call(after: [
            "<think>I will prepare the scene.\n",
            #"<tool_call>{"name":"mcp__blender__execute_blender_code","arguments":{"code":"import bpy\nprint"#,
        ])
        let implicitRow = try XCTUnwrap(FeedWritingCall.from(implicit))
        let reading = snapshot
        for dark in [false, true] {
            try await capture("01-thought-and-writing", width: 680, dark: dark,
                VStack(alignment: .leading, spacing: 12) {
                    FeedThoughtBlock(thought: FeedThought(passes: ["Four towers, walls and a gate. One script builds them all."],
                                                          seconds: 12), expanded: false, toggle: {})
                    FeedWritingCallBlock(call: row)
                }.padding(20).background(LLMiniUI.canvas))
            try await capture("02-counter-only", width: 680, dark: dark,
                FeedWritingCallBlock(call: short).padding(20).background(LLMiniUI.canvas))
            try await capture("03-composer-line", width: 560, dark: dark,
                AgentRunLineTitle(state: .preparingToolCall, streamActivity: { reading }, offersPreview: false)
                    .padding(16).background(LLMiniUI.canvas))
            try await capture("04-unclosed-thought-tool", width: 680, dark: dark,
                VStack(alignment: .leading, spacing: 12) {
                    FeedThoughtBlock(thought: FeedThought(passes: ["I will prepare the scene."], seconds: 3),
                                     expanded: false, toggle: {})
                    FeedWritingCallBlock(call: implicitRow)
                }.padding(20).background(LLMiniUI.canvas))
        }
    }
}
