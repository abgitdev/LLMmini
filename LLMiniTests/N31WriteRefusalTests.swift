import Foundation
import MLXLMCommon
import XCTest
@testable import LLMini

/// What the toolbox told the app while a test ran.
private final class N31ToolLog: @unchecked Sendable {
    struct Event: Equatable {
        let name: String
        let summary: String
        let output: String
        let kind: AgentRuntime.ToolOutcomeKind
    }
    private let lock = NSLock()
    private var storedApprovals: [String] = []
    private var storedEvents: [Event] = []
    private var storedCommitted: [Event] = []
    private var storedCheckpoints: [String] = []
    var approvals: [String] { lock.withLock { storedApprovals } }
    var events: [Event] { lock.withLock { storedEvents } }
    var committed: [Event] { lock.withLock { storedCommitted } }
    var checkpoints: [String] { lock.withLock { storedCheckpoints } }
    func approve(_ title: String) { lock.withLock { storedApprovals.append(title) } }
    func event(_ event: Event) { lock.withLock { storedEvents.append(event) } }
    func commit(_ event: Event) { lock.withLock { storedCommitted.append(event) } }
    func checkpoint(_ path: String) { lock.withLock { storedCheckpoints.append(path) } }
}

/// One spelling per token id, so a test can say exactly which tokens were asked for.
private struct N31PieceTokenizer: MLXLMCommon.Tokenizer {
    let pieces: [String]
    let bosToken: String? = nil
    let eosToken: String? = nil
    let unknownToken: String? = nil
    func encode(text: String, addSpecialTokens: Bool) -> [Int] { pieces.firstIndex(of: text).map { [$0] } ?? [] }
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        tokenIds.map { pieces.indices.contains($0) ? pieces[$0] : "" }.joined()
    }
    func convertTokenToId(_ token: String) -> Int? { pieces.firstIndex(of: token) }
    func convertIdToToken(_ id: Int) -> String? { pieces.indices.contains(id) ? pieces[id] : nil }
    func applyChatTemplate(messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
                           additionalContext: [String: any Sendable]?) throws -> [Int] { [] }
}

private final class N31PullCount: @unchecked Sendable {
    private let lock = NSLock()
    private var count = 0
    var value: Int { lock.withLock { count } }
    func increment() { lock.withLock { count += 1 } }
}

/// The model's sampler in miniature: it yields a fixed script and counts how
/// much of it was ever asked for.
private struct N31ScriptedTokenIterator: TokenIteratorProtocol {
    let tokens: [Int]
    let pulled: N31PullCount
    var tokenCount = 0
    var maxTokens: Int? { tokens.count }
    let promptPrefillTime: TimeInterval = 0
    mutating func next() -> Int? {
        guard tokenCount < tokens.count else { return nil }
        defer { tokenCount += 1 }
        pulled.increment()
        return tokens[tokenCount]
    }
}

/// N31 Part B. `write_file` creates files; an existing file of 50 lines or
/// more is changed with `edit_file`, and the refusal arrives before the model
/// has generated the file again.
final class N31WriteRefusalTests: XCTestCase {
    private func workspace() throws -> URL {
        let root = TestFixtureDirectory.root.appendingPathComponent("n31-write-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root.appendingPathComponent("Sources"), withIntermediateDirectories: true)
        return root
    }

    private static func lines(_ count: Int, trailingNewline: Bool = true) -> String {
        let text = (1...count).map { "let value\($0) = \($0)" }.joined(separator: "\n")
        return trailingNewline ? text + "\n" : text
    }

    private func makeToolbox(_ root: URL, log: N31ToolLog) -> AgentToolbox {
        AgentToolbox(root: root, projectMemoryEnabled: false,
            requestApproval: { title, _ in log.approve(title); return true },
            onEvent: { name, summary, output, kind in log.event(.init(name: name, summary: summary, output: output, kind: kind)) },
            onCommittedMutationEvent: { name, summary, output, kind in
                log.commit(.init(name: name, summary: summary, output: output, kind: kind))
            },
            onFileCheckpoint: { path, _, _ in log.checkpoint(path) })
    }

    private static let path = "Sources/App.swift"
    /// The same call in the two dialects the live preview reads, cut where the path argument ends.
    private static let streams: [(name: String, head: String, content: String)] = [
        ("xml", "I will rewrite the view.\n<tool_call>\n<function=write_file>\n<parameter=path>\nSources/App.swift\n</parameter>",
         "\n<parameter=content>\nimport SwiftUI\nstruct App {}\n</parameter>\n</function>\n</tool_call>"),
        ("json", "I will rewrite the view.\n<tool_call>\n{\"name\": \"write_file\", \"arguments\": {\"path\": \"Sources/App.swift\"",
         ", \"content\": \"import SwiftUI\\nstruct App {}\\n\"}}\n</tool_call>"),
    ]

    /// Feeds a stream one character at a time; returns how many characters were
    /// read when the detector stopped the pass, or nil if it never did.
    private static func stopOffset(of text: String, capture: AgentPassCapture, renderedSuffix: String = "") throws -> Int? {
        let detector = try XCTUnwrap(AgentStreamedWriteDetector(capture: capture, renderedSuffix: renderedSuffix))
        var read = 0
        for character in text {
            read += 1
            if detector.consume(String(character)) { return read }
        }
        XCTAssertFalse(detector.stopped)
        return nil
    }

    // MARK: The rule

    func testOnlyAnExistingFileOfFiftyLinesOrMoreIsRefused() {
        XCTAssertEqual(AgentDiscipline.existingFileLines, 50)
        XCTAssertEqual(AgentWriteDiscipline.lineCount(Data()), 0)
        XCTAssertEqual(AgentWriteDiscipline.lineCount(Data("one".utf8)), 1)
        XCTAssertEqual(AgentWriteDiscipline.lineCount(Data("one\n".utf8)), 1)
        XCTAssertEqual(AgentWriteDiscipline.lineCount(Data("one\ntwo".utf8)), 2)
        XCTAssertEqual(AgentWriteDiscipline.lineCount(Data("\n\n\n".utf8)), 3)
        for (count, newline, refused) in [(49, true, false), (49, false, false), (50, true, true), (50, false, true), (488, true, true)] {
            let refusal = AgentWriteDiscipline.refusal(path: Self.path, existing: Data(Self.lines(count, trailingNewline: newline).utf8))
            XCTAssertEqual(refusal, refused ? AgentWriteRefusal(path: Self.path, lines: count) : nil, "\(count) \(newline)")
        }
        XCTAssertNil(AgentWriteDiscipline.refusal(path: Self.path, existing: Data()), "An empty file is written")
    }

    func testOnlyTheTwoFileToolsSayTheRuleAndEveryOtherToolTextIsUnchanged() throws {
        var descriptions: [String: String] = [:]
        for spec in AgentToolbox.toolSpecs {
            let function = try XCTUnwrap(spec["function"] as? [String: any Sendable])
            descriptions[try XCTUnwrap(function["name"] as? String)] = function["description"] as? String
        }
        XCTAssertEqual(descriptions["write_file"],
            "Create or overwrite a workspace file. Creates parent folders. An existing file of 50 lines or more that this run did not create is refused: change it with edit_file.")
        XCTAssertEqual(descriptions["edit_file"],
            "Replace one exact, unique occurrence of old_string in a workspace file. Use it to change an existing file; write_file refuses to replace one of 50 lines or more that this run did not create.")
        XCTAssertEqual(descriptions["read_file"], "Read a workspace UTF-8 file with line numbers.")
        // The model is offered no line-addressed edit, so no text may send it to one.
        XCTAssertNil(descriptions["replace_file_lines"])
        let refusal = AgentWriteRefusal(path: Self.path, lines: 60)
        for text in [AgentWriteDiscipline.writeDescription, AgentWriteDiscipline.reason,
                     AgentWriteDiscipline.text(refusal, stoppedEarly: true), AgentWriteDiscipline.text(refusal, stoppedEarly: false)] {
            XCTAssertFalse(text.contains("replace_file_lines"), text)
            XCTAssertTrue(text.contains("edit_file"), text)
            XCTAssertTrue(text.contains("50 lines"), text)
        }
        XCTAssertTrue(AgentWriteDiscipline.editDescription.contains("write_file refuses"))
        XCTAssertTrue(AgentWriteDiscipline.editDescription.contains("50 lines"))
    }

    // MARK: Refused after the call

    @MainActor
    func testACompleteWriteToALongExistingFileIsRefusedAndChangesNothing() async throws {
        let root = try workspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let file = root.appendingPathComponent(Self.path)
        try Data(Self.lines(60).utf8).write(to: file)
        let before = try Data(contentsOf: file)
        let log = N31ToolLog()
        let toolbox = makeToolbox(root, log: log)

        // Whatever the new content is, even the file's own text: the call is refused.
        for content in ["import SwiftUI\n", Self.lines(60)] {
            let outcome = try await toolbox.typedDispatch(name: "write_file",
                arguments: ["content": .string(content), "path": .string(Self.path)])
            XCTAssertEqual(outcome.kind, .failed)
            XCTAssertEqual(outcome.error, .invalidArguments(AgentWriteDiscipline.reason))
            XCTAssertTrue(outcome.payload.hasPrefix("Refused: Sources/App.swift already exists (60 lines)"), outcome.payload)
            XCTAssertTrue(outcome.payload.contains("Nothing was written and the file is unchanged."), outcome.payload)
            XCTAssertTrue(outcome.payload.contains("Change it with edit_file"), outcome.payload)
            XCTAssertFalse(outcome.payload.contains("remove"), outcome.payload)
            // The first refusal for the file names edit_file only; the second also the way to replace it whole.
            XCTAssertEqual(outcome.payload.contains("with empty content"), content != "import SwiftUI\n", outcome.payload)
            XCTAssertFalse(outcome.payload.contains("stopped before"), "This call was complete")
        }
        XCTAssertEqual(try Data(contentsOf: file), before, "A refusal never deletes or truncates the file")
        XCTAssertTrue(log.approvals.isEmpty, "Nothing is asked for a write that will not happen")
        XCTAssertTrue(log.checkpoints.isEmpty)
        XCTAssertTrue(log.committed.isEmpty, "No change card")
        XCTAssertEqual(log.events.map(\.name), ["write_file", "write_file"])
        XCTAssertEqual(log.events.map(\.kind), [.failed, .failed])
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: root.appendingPathComponent("Sources").path), ["App.swift"])
    }

    @MainActor
    func testAShortFileIsOverwrittenAndANewFileIsCreated() async throws {
        let root = try workspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let log = N31ToolLog()
        let toolbox = makeToolbox(root, log: log)
        let short = root.appendingPathComponent("Sources/Short.swift")
        try Data(Self.lines(30).utf8).write(to: short)
        let almost = root.appendingPathComponent("Sources/Almost.swift")
        try Data(Self.lines(49).utf8).write(to: almost)

        for name in ["Sources/Short.swift", "Sources/Almost.swift", "Sources/New.swift"] {
            let outcome = try await toolbox.typedDispatch(name: "write_file",
                arguments: ["path": .string(name), "content": .string("import SwiftUI\n")])
            XCTAssertEqual(outcome.kind, .succeeded, outcome.payload)
            XCTAssertEqual(try String(contentsOf: root.appendingPathComponent(name), encoding: .utf8), "import SwiftUI\n")
            XCTAssertNil(toolbox.existingFileRefusal(path: name))
        }
        XCTAssertEqual(log.approvals, ["Overwrite file Sources/Short.swift?", "Overwrite file Sources/Almost.swift?",
                                       "Create file Sources/New.swift?"])
        XCTAssertEqual(log.checkpoints, ["Sources/Short.swift", "Sources/Almost.swift", "Sources/New.swift"])
        XCTAssertEqual(log.committed.count, 3)
        XCTAssertNil(toolbox.existingFileRefusal(path: "Sources/Missing.swift"))
        XCTAssertNil(toolbox.existingFileRefusal(path: "../outside.swift"), "A path write_file itself rejects is not this refusal")

        // edit_file is how the long file changes, and it still works on one.
        let long = root.appendingPathComponent(Self.path)
        try Data(Self.lines(60).utf8).write(to: long)
        XCTAssertEqual(toolbox.existingFileRefusal(path: Self.path), AgentWriteRefusal(path: Self.path, lines: 60))
        let edited = try await toolbox.typedDispatch(name: "edit_file", arguments: ["path": .string(Self.path),
            "old_string": .string("let value7 = 7\n"), "new_string": .string("let value7 = 70\n")])
        XCTAssertEqual(edited.kind, .succeeded, edited.payload)
        XCTAssertEqual(try String(contentsOf: long, encoding: .utf8),
                       Self.lines(60).replacingOccurrences(of: "let value7 = 7\n", with: "let value7 = 70\n"))
    }

    // MARK: Refused while the call streams

    func testAStreamedWriteToALongExistingFileStopsBeforeAnyContent() throws {
        let root = try workspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let file = root.appendingPathComponent(Self.path)
        try Data(Self.lines(60).utf8).write(to: file)
        let before = try Data(contentsOf: file)
        let log = N31ToolLog()
        let toolbox = makeToolbox(root, log: log)
        for stream in Self.streams {
            let capture = AgentPassCapture()
            capture.streamedWriteGuard = { toolbox.existingFileRefusal(path: $0) }
            let stopped = try Self.stopOffset(of: stream.head + stream.content, capture: capture)
            // The pass ends on the first character of the content (empty content
            // may pass): not one line of the file was read from the model.
            let text = stream.head + stream.content
            let first = try XCTUnwrap(text.range(of: "import")).lowerBound
            XCTAssertEqual(stopped, text.distance(from: text.startIndex, to: first) + 1, stream.name)
            XCTAssertEqual(capture.streamedWriteRefusal, AgentWriteRefusal(path: Self.path, lines: 60), stream.name)
            XCTAssertTrue(capture.wasRequested, "The pass ends softly, so the cache keeps its prefix")
        }
        XCTAssertEqual(try Data(contentsOf: file), before)
        XCTAssertTrue(log.approvals.isEmpty); XCTAssertTrue(log.checkpoints.isEmpty); XCTAssertTrue(log.events.isEmpty)
    }

    func testAStreamedCallThatMayProceedOrCannotBeJudgedEarlyIsNotStopped() throws {
        let root = try workspace()
        defer { try? FileManager.default.removeItem(at: root) }
        try Data(Self.lines(60).utf8).write(to: root.appendingPathComponent(Self.path))
        try Data(Self.lines(30).utf8).write(to: root.appendingPathComponent("Sources/Short.swift"))
        let toolbox = makeToolbox(root, log: N31ToolLog())
        func stops(_ text: String, renderedSuffix: String = "", armed: Bool = true) throws -> Bool {
            let capture = AgentPassCapture()
            if armed { capture.streamedWriteGuard = { toolbox.existingFileRefusal(path: $0) } }
            guard armed else {
                XCTAssertNil(AgentStreamedWriteDetector(capture: capture, renderedSuffix: renderedSuffix))
                return false
            }
            let stopped = try Self.stopOffset(of: text, capture: capture, renderedSuffix: renderedSuffix) != nil
            XCTAssertEqual(capture.streamedWriteRefusal != nil, stopped)
            return stopped
        }
        func xml(_ tool: String, _ parameters: [(String, String)]) -> String {
            "<tool_call>\n<function=\(tool)>\n" + parameters.map { "<parameter=\($0.0)>\n\($0.1)\n</parameter>\n" }.joined()
                + "</function>\n</tool_call>"
        }
        let body = "import SwiftUI\nstruct App {}"
        // A short file and a new file are written as before.
        XCTAssertFalse(try stops(xml("write_file", [("path", "Sources/Short.swift"), ("content", body)])))
        XCTAssertFalse(try stops(xml("write_file", [("path", "Sources/New.swift"), ("content", body)])))
        // Changing the long file is what the model is asked to do.
        XCTAssertFalse(try stops(xml("edit_file", [("path", Self.path), ("old_string", "let value7 = 7"), ("new_string", "let value7 = 70")])))
        XCTAssertFalse(try stops(xml("read_file", [("path", Self.path)])))
        // Content first: nothing is saved by stopping now; the call is refused when complete.
        XCTAssertFalse(try stops(xml("write_file", [("content", body), ("path", Self.path)])))
        XCTAssertFalse(try stops(#"<tool_call>{"name":"write_file","arguments":{"content":"import SwiftUI\n","path":"Sources/App.swift"}}</tool_call>"#))
        // The tool's name last: the path was read before anyone knew it was a write.
        XCTAssertFalse(try stops(#"<tool_call>{"arguments":{"path":"Sources/App.swift","content":"import SwiftUI\n"},"name":"write_file"}</tool_call>"#))
        // A call the model only thinks about is not a call.
        XCTAssertFalse(try stops(xml("write_file", [("path", Self.path), ("content", body)]) + "</think>\nI will edit it instead.",
                                 renderedSuffix: "<think>"))
        // A run that cannot record the refusal never arms the detector.
        XCTAssertFalse(try stops(xml("write_file", [("path", Self.path), ("content", body)]), armed: false))
        // After an earlier call that may change the disk the write is judged after that call ran (review R1);
        // a read-only call before it changes nothing (review 2, S3).
        XCTAssertTrue(try stops(xml("read_file", [("path", Self.path)]) + "\n" + xml("write_file", [("path", Self.path), ("content", body)])))
        XCTAssertFalse(try stops(xml("edit_file", [("path", "Sources/Other.swift"), ("old_string", "a"), ("new_string", "b")]) + "\n"
            + xml("write_file", [("path", Self.path), ("content", body)])))
        // Empty content empties the file and is allowed (review R2).
        XCTAssertFalse(try stops(xml("write_file", [("path", Self.path), ("content", "")])))
        XCTAssertTrue(try stops(xml("write_file", [("path", Self.path), ("content", body)])))
        XCTAssertTrue(try stops(#"<tool_call>{"name":"write_file","arguments":{"path":"Sources/App.swift","content":"import SwiftUI\n"}}</tool_call>"#))

        // An interruption that came first owns the end of the pass.
        let interrupted = AgentPassCapture()
        interrupted.streamedWriteGuard = { toolbox.existingFileRefusal(path: $0) }
        interrupted.request()
        XCTAssertNil(try Self.stopOffset(of: xml("write_file", [("path", Self.path), ("content", body)]), capture: interrupted))
        XCTAssertNil(interrupted.streamedWriteRefusal)
        // The memory review nested in a pass is never ended by that pass's guard.
        let reviewing = AgentPassCapture()
        reviewing.streamedWriteGuard = { toolbox.existingFileRefusal(path: $0) }
        AgentMemoryReviewScope.$preservesCheckpoint.withValue(true) {
            XCTAssertNil(AgentStreamedWriteDetector(capture: reviewing, renderedSuffix: ""))
        }
    }

    func testStreamedWriteDetectorIgnoresCallsInsideReasoning() throws {
        let root = try workspace()
        defer { try? FileManager.default.removeItem(at: root) }
        try Data(Self.lines(60).utf8).write(to: root.appendingPathComponent(Self.path))
        let toolbox = makeToolbox(root, log: N31ToolLog())
        let calls = [
            "I could rewrite the view.\n<tool_call><function=write_file><parameter=path>\(Self.path)</parameter><parameter=content>hello</parameter></function></tool_call>",
            #"I could use <tool_call>{"name":"write_file","arguments":{"path":"\#(Self.path)","content":"hello"}}</tool_call>"#
        ]
        for call in calls {
            for ending in ["</think>\nI will edit it instead.", ""] {
                let capture = AgentPassCapture()
                capture.streamedWriteGuard = { toolbox.existingFileRefusal(path: $0) }
                XCTAssertNil(try Self.stopOffset(of: call + ending, capture: capture, renderedSuffix: "<think>"),
                             call + ending)
            }
        }
    }

    func testTheTokenProducerStopsAtTheRefusedPathAndNeverSamplesTheContent() async throws {
        let root = try workspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let file = root.appendingPathComponent(Self.path)
        try Data(Self.lines(60).utf8).write(to: file)
        let before = try Data(contentsOf: file)
        let log = N31ToolLog()
        let toolbox = makeToolbox(root, log: log)
        let pieces = ["I will rewrite the view.\n", "<tool_call>\n", "<function=write_file>\n", "<parameter=path>\n",
                      "Sources/", "App.swift", "\n</parameter>", "\n<parameter=content>\n", "import SwiftUI\n",
                      "struct App {}\n", "</parameter>\n</function>\n</tool_call>"]
        let tokenizer = N31PieceTokenizer(pieces: pieces)
        for asynchronous in [false, true] {
            let capture = AgentPassCapture()
            capture.streamedWriteGuard = { toolbox.existingFileRefusal(path: $0) }
            let pulled = N31PullCount()
            var iterator = AgentPassScope.$current.withValue(capture) {
                AgentForeignRoleBoundaryTokenIterator(N31ScriptedTokenIterator(tokens: Array(pieces.indices), pulled: pulled),
                    tokenizer: tokenizer, markers: nil, state: nil, capture: nil, stopToken: nil)
            }
            var sampled: [Int] = []
            while let token = asynchronous ? await iterator.nextAsync() : iterator.next() { sampled.append(token) }
            // Everything before the token that starts the content reaches the
            // pass; that token ends it, and the rest of the content is never asked for.
            XCTAssertEqual(sampled, [0, 1, 2, 3, 4, 5, 6, 7], "async=\(asynchronous)")
            XCTAssertEqual(pulled.value, 9, "async=\(asynchronous)")
            XCTAssertTrue(iterator.generationAborted)
            XCTAssertEqual(capture.streamedWriteRefusal, AgentWriteRefusal(path: Self.path, lines: 60))

            // The same tokens with no guard armed run to the end, as today.
            let plain = AgentPassCapture()
            let all = N31PullCount()
            var unguarded = AgentPassScope.$current.withValue(plain) {
                AgentForeignRoleBoundaryTokenIterator(N31ScriptedTokenIterator(tokens: Array(pieces.indices), pulled: all),
                    tokenizer: tokenizer, markers: nil, state: nil, capture: nil, stopToken: nil)
            }
            var every: [Int] = []
            while let token = asynchronous ? await unguarded.nextAsync() : unguarded.next() { every.append(token) }
            XCTAssertEqual(every, Array(pieces.indices))
            XCTAssertFalse(unguarded.generationAborted)
        }
        XCTAssertEqual(try Data(contentsOf: file), before)
        XCTAssertTrue(log.events.isEmpty)
    }

    // MARK: The run around it

    private static let fileTools: [AgentRuntime.ToolDefinition] = [
        .init(name: "write_file", description: "Write", arguments: ["path": .init(kind: .string, isRequired: true),
            "content": .init(kind: .string, isRequired: true)], permission: .workspaceMutation),
        .init(name: "edit_file", description: "Edit", arguments: ["path": .init(kind: .string, isRequired: true),
            "old_string": .init(kind: .string, isRequired: true), "new_string": .init(kind: .string, isRequired: true)],
            permission: .workspaceMutation),
    ]

    @MainActor
    func testAStoppedWriteBecomesAFailedCallTheModelAnswersWithAnEdit() async throws {
        for throwsAtStop in [false, true] {
            let root = try workspace()
            defer { try? FileManager.default.removeItem(at: root) }
            let file = root.appendingPathComponent(Self.path)
            try Data(Self.lines(60).utf8).write(to: file)
            let before = try Data(contentsOf: file)
            let log = N31ToolLog()
            let toolbox = makeToolbox(root, log: log)
            let provider = AgentRuntime.ClosureToolProvider(definitions: Self.fileTools) { call, _ in
                try await toolbox.typedDispatch(name: call.name, arguments: call.arguments)
            }
            let state = AgentRuntime.AgentState(task: "Change the view")
            let loop = AgentRuntime.AgentLoop(toolRuntime: try .init(providers: [provider]), initialState: state)
            let context = AgentRuntime.ToolExecutionContext(taskID: state.id, workspaceRoot: root)
            var passes = 0
            var requests: [ToolCall] = []
            var responses: [String] = []
            var assistantText: [String] = []
            var dispatched: [String] = []
            var bytesAfterRefusal: Data?
            let stream = Self.streams[0]
            let adapter = AgentTurnAdapter(toolNames: ["write_file", "edit_file"], generate: { _ in
                passes += 1
                if passes == 1 {
                    // The producer: it reads the model's output and stops where the guard says.
                    let capture = try XCTUnwrap(AgentPassScope.current)
                    let detector = try XCTUnwrap(AgentStreamedWriteDetector(capture: capture, renderedSuffix: ""))
                    var produced = ""
                    for character in stream.head + stream.content {
                        if detector.consume(String(character)) { break }
                        produced.append(character)
                    }
                    XCTAssertTrue(detector.stopped)
                    XCTAssertFalse(produced.contains("import SwiftUI"))
                    if throwsAtStop { throw CancellationError() }
                    return AgentTurnPassResult(calls: [], transcriptText: produced, visibleText: produced, stop: .cancelled)
                }
                if passes == 2 {
                    bytesAfterRefusal = try Data(contentsOf: file)
                    XCTAssertTrue(responses.last?.contains("edit_file") == true)
                    return AgentTurnPassResult(calls: [ToolCall(function: .init(name: "edit_file", arguments: [
                        "path": .string(Self.path), "old_string": .string("let value7 = 7\n"),
                        "new_string": .string("let value7 = 70\n")]))], transcriptText: "", visibleText: "", stop: .stop)
                }
                return AgentTurnPassResult(calls: [], transcriptText: "The view is changed.", visibleText: "The view is changed.",
                                           answerText: "The view is changed.", stop: .stop)
            }, apply: { event in
                switch event {
                case .assistantPass(let pass): assistantText.append(pass.visibleText)
                case .toolRequest(let call, _): requests.append(call)
                case .toolResponse(_, let text): responses.append(text)
                default: break
                }
            }, finishPass: { _ in })
            let answer = try await AgentTurnDriver.run(profile: .parent(backend: .mlx), adapter: adapter,
                authority: .init(dispatch: { call in
                    dispatched.append(call.function.name)
                    return await loop.execute(.init(call), context: context).content
                }, streamedWriteGuard: { toolbox.existingFileRefusal(path: $0) },
                refuseStreamedWrite: { call, refusal in
                    await loop.execute(.init(call), context: context,
                                       refusal: { _ in await toolbox.reportRefusedWrite(refusal) }).content
                }))
            let label = "throws=\(throwsAtStop)"
            XCTAssertEqual(answer, "The view is changed.", label)
            XCTAssertEqual(passes, 3, label)

            // The refused call is an ordinary request with the one argument the model wrote …
            XCTAssertEqual(requests.map(\.function.name), ["write_file", "edit_file"], label)
            XCTAssertEqual(requests.first?.function.arguments, ["path": .string(Self.path)], label)
            XCTAssertNotNil(requests.first?.id, label)
            // … and an ordinary failed result that says what to do instead.
            let refusal = try XCTUnwrap(responses.first, label)
            XCTAssertTrue(refusal.hasPrefix("The write_file call was stopped before its content was generated. Refused: "), refusal)
            XCTAssertTrue(refusal.contains("Sources/App.swift already exists (60 lines)"), refusal)
            XCTAssertTrue(refusal.contains("Change it with edit_file"), refusal)
            XCTAssertEqual(dispatched, ["edit_file"], "The refused call never reaches a provider")
            XCTAssertEqual(bytesAfterRefusal, before, "The refusal changed nothing on disk")
            // What the model said before the call is kept; the cut-off markup is not shown.
            if !throwsAtStop {
                XCTAssertEqual(assistantText.first?.trimmingCharacters(in: .whitespacesAndNewlines), "I will rewrite the view.", label)
            }
            XCTAssertFalse(assistantText.contains { $0.contains("<tool_call>") || $0.contains("<function=") }, label)

            // The run record: a failed write_file with no provider behind it, then the edit.
            let snapshot = await loop.productionSnapshot()
            let saved = try XCTUnwrap(snapshot, label)
            XCTAssertEqual(saved.toolHistory.map(\.toolName), ["write_file", "edit_file"], label)
            let record = try XCTUnwrap(saved.toolHistory.first, label)
            XCTAssertEqual(record.outcomeKind, .failed, label)
            XCTAssertEqual(record.error, .invalidArguments(AgentWriteDiscipline.reason), label)
            XCTAssertFalse(record.providerWasInvoked, label)
            XCTAssertFalse(record.processMayHaveStarted, label)
            XCTAssertTrue(AgentWriteDiscipline.isRefusal(record), label)
            XCTAssertEqual(saved.executionTrace.map(\.summary).filter { $0.hasPrefix("write refused") }, ["write refused: early=true"], label)

            // The user sees one failed write_file row; one approval and one checkpoint belong to the edit.
            XCTAssertEqual(log.events.map(\.name), ["write_file"], label)
            XCTAssertEqual(log.events.first?.kind, .failed, label)
            XCTAssertEqual(log.events.first?.summary, Self.path, label)
            XCTAssertEqual(log.approvals.count, 1, label)
            XCTAssertEqual(log.checkpoints, [Self.path], label)
            XCTAssertEqual(log.committed.map(\.name), ["edit_file"], label)
            XCTAssertEqual(try String(contentsOf: file, encoding: .utf8),
                           Self.lines(60).replacingOccurrences(of: "let value7 = 7\n", with: "let value7 = 70\n"), label)
        }
    }

    @MainActor
    func testACompleteRefusedWriteIsANormalFailedResultInTheRunRecord() async throws {
        let root = try workspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let file = root.appendingPathComponent(Self.path)
        try Data(Self.lines(60).utf8).write(to: file)
        let before = try Data(contentsOf: file)
        let log = N31ToolLog()
        let toolbox = makeToolbox(root, log: log)
        let provider = AgentRuntime.ClosureToolProvider(definitions: Self.fileTools) { call, _ in
            try await toolbox.typedDispatch(name: call.name, arguments: call.arguments)
        }
        let state = AgentRuntime.AgentState(task: "Change the view")
        let loop = AgentRuntime.AgentLoop(toolRuntime: try .init(providers: [provider]), initialState: state)
        let context = AgentRuntime.ToolExecutionContext(taskID: state.id, workspaceRoot: root)
        // Content first, as a backend without the streaming guard (GGUF, an external engine) delivers it.
        let call = AgentRuntime.ToolCall(name: "write_file", arguments: ["content": .string("import SwiftUI\n"), "path": .string(Self.path)])
        let result = await loop.execute(call, context: context)
        XCTAssertEqual(result.outcomeKind, .failed)
        XCTAssertTrue(AgentWriteDiscipline.isRefusal(result))
        XCTAssertTrue(result.providerWasInvoked)
        XCTAssertTrue(result.content.hasPrefix("Refused: Sources/App.swift already exists (60 lines)"), result.content)
        XCTAssertEqual(try Data(contentsOf: file), before)
        let snapshot = await loop.productionSnapshot()
        let saved = try XCTUnwrap(snapshot)
        XCTAssertEqual(saved.toolHistory.count, 1)
        XCTAssertEqual(saved.executionTrace.map(\.summary).filter { $0.hasPrefix("write refused") }, ["write refused: early=false"])
        XCTAssertTrue(log.approvals.isEmpty); XCTAssertTrue(log.checkpoints.isEmpty); XCTAssertTrue(log.committed.isEmpty)

        // An ordinary failed write is not counted as this refusal.
        let missing = await loop.execute(.init(name: "write_file", arguments: ["path": .string("../outside.swift"), "content": .string("x")]),
                                         context: context)
        XCTAssertFalse(AgentWriteDiscipline.isRefusal(missing))
        let after = await loop.productionSnapshot()
        XCTAssertEqual(after?.executionTrace.map(\.summary).filter { $0.hasPrefix("write refused") }.count, 1)
    }

    // MARK: Review 1

    /// R1: a call earlier in the pass runs before the write is judged.
    func testAWriteAfterAnEarlierCallInThePassIsJudgedAfterThatCallRan() async throws {
        let root = try workspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let workspace = root.resolvingSymlinksInPath()
        let file = workspace.appendingPathComponent(Self.path)
        try Data(Self.lines(60).utf8).write(to: file)
        let log = N31ToolLog()
        let ledger = AgentWriteLedger()
        let toolbox = AgentToolbox(root: workspace, projectMemoryEnabled: false,
            requestApproval: { title, _ in log.approve(title); return true }, onEvent: { _, _, _, _ in },
            writeLedger: ledger)
        let call = { (tool: String, parameters: [(String, String)]) -> String in
            "<tool_call>\n<function=\(tool)>\n" + parameters.map { "<parameter=\($0.0)>\n\($0.1)\n</parameter>\n" }.joined()
                + "</function>\n</tool_call>\n"
        }
        // terminal rm X, then write_file X, in one pass: the pass is not cut at the write.
        let pass = call("terminal", [("command", "rm Sources/App.swift")])
            + call("write_file", [("path", Self.path), ("content", "import SwiftUI\nstruct App {}")])
        let capture = AgentPassCapture()
        capture.streamedWriteGuard = { toolbox.existingFileRefusal(path: $0) }
        XCTAssertNil(try Self.stopOffset(of: pass, capture: capture), "Only the pass's first call is stopped early")
        XCTAssertNil(capture.streamedWriteRefusal)
        // The write alone, as the first call, is stopped as before.
        let alone = AgentPassCapture()
        alone.streamedWriteGuard = { toolbox.existingFileRefusal(path: $0) }
        XCTAssertNotNil(try Self.stopOffset(of: call("write_file", [("path", Self.path), ("content", "import SwiftUI")]), capture: alone))

        // The calls then run in order: the terminal removes the file, and the
        // write is judged on the disk it meets, by what the file had.
        var terminal = TerminalToolbox(policy: WorkspacePathPolicy(rootURL: workspace),
            runner: try XCTUnwrap(TerminalRunner.bundledIfAvailable(), "The bundled helper is required"),
            requestApproval: { _, _ in true }, onEvent: { _, _, _, _ in })
        terminal.onWorkspaceChanges = { changes in
            for change in changes { ledger.noteTerminalChange(path: change.path, previous: change.previous, resulting: change.resulting) }
        }
        let removed = try await terminal.typedDispatch(arguments: ["command": .string("rm Sources/App.swift")])
        XCTAssertEqual(removed.kind, .succeeded, removed.payload)
        XCTAssertFalse(FileManager.default.fileExists(atPath: file.path))
        let write = try await toolbox.typedDispatch(name: "write_file",
            arguments: ["path": .string(Self.path), "content": .string("import SwiftUI\nstruct App {}")])
        XCTAssertEqual(write.kind, .failed)
        XCTAssertTrue(write.payload.hasPrefix("Refused: Sources/App.swift had 60 lines when this run removed it"), write.payload)
        XCTAssertFalse(write.payload.contains("already exists"), "The model is never told a removed file is unchanged")
        XCTAssertFalse(FileManager.default.fileExists(atPath: file.path))
    }

    /// R2: the first refusal for a file names edit_file only; the second tells the way to replace it whole.
    @MainActor
    func testTheFirstRefusalNamesEditFileOnlyAndTheSecondTellsHowToReplaceTheFile() async throws {
        let created = try workspace()
        defer { try? FileManager.default.removeItem(at: created) }
        let root = created.resolvingSymlinksInPath()
        try Data(Self.lines(60).utf8).write(to: root.appendingPathComponent(Self.path))
        try Data(Self.lines(80).utf8).write(to: root.appendingPathComponent("Sources/Other.swift"))
        let log = N31ToolLog()
        let toolbox = makeToolbox(root, log: log)
        func write(_ path: String) async throws -> AgentRuntime.ToolOutcome {
            try await toolbox.typedDispatch(name: "write_file", arguments: ["path": .string(path), "content": .string("import SwiftUI\n")])
        }
        let first = try await write(Self.path)
        XCTAssertEqual(first.payload, "Refused: Sources/App.swift already exists (60 lines), and write_file does not replace an existing file "
            + "of 50 lines or more. Nothing was written and the file is unchanged. Change it with edit_file: old_string is the exact text "
            + "to replace and new_string what replaces it; read_file shows the current lines.")
        for text in ["remove", "rm ", "empty content", "replaced"] { XCTAssertFalse(first.payload.contains(text), text) }
        let second = try await write(Self.path)
        XCTAssertTrue(second.payload.hasPrefix(first.payload), second.payload)
        XCTAssertTrue(second.payload.hasSuffix(" If the whole file really must be replaced: first call write_file for "
            + "Sources/App.swift with empty content, then write it."), second.payload)
        XCTAssertFalse(second.payload.contains("remove"))
        // A different file starts again at the first text.
        let other = try await write("Sources/Other.swift")
        XCTAssertFalse(other.payload.contains("empty content"), other.payload)
        // The same file under its absolute path is the same file.
        let absolute = try await write(root.appendingPathComponent(Self.path).path)
        XCTAssertTrue(absolute.payload.contains("with empty content"), absolute.payload)
        // The counts are kept with the run state and survive Resume.
        var state = AgentRuntime.AgentState(task: "Build the calculator")
        state.writeLedgerStorage = toolbox.writeLedger.snapshot
        let resumed = try JSONDecoder().decode(AgentRuntime.AgentState.self, from: JSONEncoder().encode(state))
        XCTAssertEqual(resumed.writeLedgerStorage?.refusals, ["Sources/App.swift": 3, "Sources/Other.swift": 1])
        let resumedToolbox = AgentToolbox(root: root, projectMemoryEnabled: false, requestApproval: { _, _ in true },
            onEvent: { _, _, _, _ in }, writeLedger: AgentWriteLedger(resumed.writeLedgerStorage))
        let afterResume = try await resumedToolbox.typedDispatch(name: "write_file",
            arguments: ["path": .string("Sources/Other.swift"), "content": .string("x")])
        XCTAssertTrue(afterResume.payload.contains("with empty content"), afterResume.payload)
        XCTAssertTrue(log.approvals.isEmpty)
        XCTAssertTrue(log.checkpoints.isEmpty)
    }

    /// R2: the way to replace a long file whole needs no command and keeps one restorable checkpoint.
    @MainActor
    func testEmptyContentEmptiesALongFileWithCommandsOffAndLeavesARestorableCheckpoint() async throws {
        let root = try workspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let workspace = root.resolvingSymlinksInPath()
        let file = workspace.appendingPathComponent(Self.path)
        let original = Data(Self.lines(60).utf8)
        try original.write(to: file)
        final class Record: @unchecked Sendable {
            var checkpoints: [(path: String, previous: Data?, resulting: Data)] = []
            var asked: [(title: String, detail: String)] = []
        }
        let record = Record()
        // "Ask before changes": every write is approved by the user.
        let toolbox = AgentToolbox(root: workspace, projectMemoryEnabled: false,
            requestApproval: { title, detail in record.asked.append((title, detail)); return true },
            onEvent: { _, _, _, _ in },
            onFileCheckpoint: { path, previous, resulting in record.checkpoints.append((path, previous, resulting)) })
        // Commands are off: the terminal refuses to remove the file …
        var terminal = TerminalToolbox(policy: WorkspacePathPolicy(rootURL: workspace),
            runner: try XCTUnwrap(TerminalRunner.bundledIfAvailable(), "The bundled helper is required"),
            requestApproval: { _, _ in true }, onEvent: { _, _, _, _ in })
        terminal.commandsAllowed = { false }
        let rm = try await terminal.typedDispatch(arguments: ["command": .string("rm Sources/App.swift")])
        XCTAssertNotEqual(rm.kind, .succeeded)
        XCTAssertEqual(try Data(contentsOf: file), original)
        // … and the file tool alone replaces it: empty it, then write it.
        let emptied = try await toolbox.typedDispatch(name: "write_file", arguments: ["path": .string(Self.path), "content": .string("")])
        XCTAssertEqual(emptied.kind, .succeeded, emptied.payload)
        XCTAssertEqual(try Data(contentsOf: file), Data())
        let written = try await toolbox.typedDispatch(name: "write_file",
            arguments: ["path": .string(Self.path), "content": .string("import SwiftUI\nstruct App {}\n")])
        XCTAssertEqual(written.kind, .succeeded, written.payload)
        XCTAssertEqual(try String(contentsOf: file, encoding: .utf8), "import SwiftUI\nstruct App {}\n")
        // What the user is asked: an overwrite of that file, shown with its (empty) content.
        XCTAssertEqual(record.asked.map(\.title), ["Overwrite file Sources/App.swift?", "Overwrite file Sources/App.swift?"])
        XCTAssertEqual(record.asked.first?.detail, "")
        // The emptying write is one checkpoint holding the old content: restoring it brings the file back.
        XCTAssertEqual(record.checkpoints.count, 2)
        let first = try XCTUnwrap(record.checkpoints.first)
        XCTAssertEqual(first.path, Self.path)
        XCTAssertEqual(first.previous, original)
        XCTAssertEqual(first.resulting, Data())
        try XCTUnwrap(first.previous).write(to: file)
        XCTAssertEqual(try Data(contentsOf: file), original)
        // Blank content counts as empty.
        let blank = try await toolbox.typedDispatch(name: "write_file", arguments: ["path": .string(Self.path), "content": .string("\n")])
        XCTAssertEqual(blank.kind, .succeeded, blank.payload)
    }

    /// R2: removing a long file through the terminal and writing it in the next pass is the same write.
    func testAFileThisRunRemovedIsJudgedByItsLastContent() async throws {
        let root = try workspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let workspace = root.resolvingSymlinksInPath()
        let file = workspace.appendingPathComponent(Self.path)
        try Data(Self.lines(60).utf8).write(to: file)
        try Data(Self.lines(20).utf8).write(to: workspace.appendingPathComponent("Sources/Short.swift"))
        let ledger = AgentWriteLedger()
        let toolbox = AgentToolbox(root: workspace, projectMemoryEnabled: false, requestApproval: { _, _ in true },
                                   onEvent: { _, _, _, _ in }, writeLedger: ledger)
        var terminal = TerminalToolbox(policy: WorkspacePathPolicy(rootURL: workspace),
            runner: try XCTUnwrap(TerminalRunner.bundledIfAvailable(), "The bundled helper is required"),
            requestApproval: { _, _ in true }, onEvent: { _, _, _, _ in })
        terminal.onWorkspaceChanges = { changes in
            for change in changes { ledger.noteTerminalChange(path: change.path, previous: change.previous, resulting: change.resulting) }
        }
        let rm = try await terminal.typedDispatch(arguments: ["command": .string("rm Sources/App.swift Sources/Short.swift")])
        XCTAssertEqual(rm.kind, .succeeded, rm.payload)
        XCTAssertEqual(ledger.removedLines(Self.path), 60)
        // The next pass streams the write: it is stopped like a write to the existing file.
        XCTAssertEqual(toolbox.existingFileRefusal(path: Self.path), AgentWriteRefusal(path: Self.path, lines: 60, removed: true))
        XCTAssertNil(toolbox.existingFileRefusal(path: "Sources/Short.swift"), "A short removed file may be written again")
        XCTAssertNil(toolbox.existingFileRefusal(path: "Sources/Never.swift"), "No earlier content: written as today")
        let first = try await toolbox.typedDispatch(name: "write_file",
            arguments: ["path": .string(Self.path), "content": .string("import SwiftUI\n")])
        XCTAssertEqual(first.kind, .failed)
        XCTAssertEqual(first.payload, "Refused: Sources/App.swift had 60 lines when this run removed it, and write_file does not replace an "
            + "existing file of 50 lines or more, removed or not. Nothing was written. Change an existing file with edit_file instead "
            + "of removing it and writing it again.")
        let second = try await toolbox.typedDispatch(name: "write_file",
            arguments: ["path": .string(workspace.appendingPathComponent(Self.path).path), "content": .string("import SwiftUI\n")])
        XCTAssertTrue(second.payload.contains("first call write_file for "), second.payload)
        XCTAssertFalse(FileManager.default.fileExists(atPath: file.path))
        // The way out: empty content, then the file.
        let emptied = try await toolbox.typedDispatch(name: "write_file", arguments: ["path": .string(Self.path), "content": .string("")])
        XCTAssertEqual(emptied.kind, .succeeded, emptied.payload)
        let rewritten = try await toolbox.typedDispatch(name: "write_file",
            arguments: ["path": .string(Self.path), "content": .string("import SwiftUI\n")])
        XCTAssertEqual(rewritten.kind, .succeeded, rewritten.payload)
        let short = try await toolbox.typedDispatch(name: "write_file",
            arguments: ["path": .string("Sources/Short.swift"), "content": .string("import Foundation\n")])
        XCTAssertEqual(short.kind, .succeeded, short.payload)
        // A file the terminal brings back is current again.
        ledger.noteTerminalChange(path: Self.path, previous: nil, resulting: Data("x\n".utf8))
        XCTAssertNil(ledger.removedLines(Self.path))
    }

    /// R2: the streamed guard waits for the first content character, so empty content passes.
    func testTheStreamedGuardStopsAtTheFirstContentCharacterAndLetsEmptyContentThrough() throws {
        let root = try workspace()
        defer { try? FileManager.default.removeItem(at: root) }
        try Data(Self.lines(60).utf8).write(to: root.appendingPathComponent(Self.path))
        let toolbox = makeToolbox(root, log: N31ToolLog())
        func stop(_ text: String) throws -> Int? {
            let capture = AgentPassCapture()
            capture.streamedWriteGuard = { toolbox.existingFileRefusal(path: $0) }
            return try Self.stopOffset(of: text, capture: capture)
        }
        for stream in Self.streams {
            let text = stream.head + stream.content
            let first = try XCTUnwrap(text.range(of: "import")).lowerBound
            XCTAssertEqual(try stop(text), text.distance(from: text.startIndex, to: first) + 1, stream.name)
        }
        XCTAssertNil(try stop("<tool_call>\n<function=write_file>\n<parameter=path>\nSources/App.swift\n</parameter>\n"
            + "<parameter=content>\n</parameter>\n</function>\n</tool_call>\nDone."))
        XCTAssertNil(try stop(#"<tool_call>{"name": "write_file", "arguments": {"path": "Sources/App.swift", "content": ""}}</tool_call>"#))
        XCTAssertNil(try stop(#"<tool_call>{"name": "write_file", "arguments": {"path": "Sources/App.swift", "content": "  \n"}}</tool_call> ok"#))
        // Leading blank lines are not content yet; the first visible character is.
        let indented = #"<tool_call>{"name": "write_file", "arguments": {"path": "Sources/App.swift", "content": "\n\n  import"}}</tool_call>"#
        let at = try XCTUnwrap(indented.range(of: "  import")).upperBound
        XCTAssertEqual(try stop(indented), indented.distance(from: indented.startIndex, to: at) - 5)
    }

    /// R9: a call quoted in the answer, or a name that belongs to another call, never cuts the answer.
    func testAWriteQuotedInTheAnswerOrNamedByAnotherCallIsNeverStopped() throws {
        let root = try workspace()
        defer { try? FileManager.default.removeItem(at: root) }
        try Data(Self.lines(60).utf8).write(to: root.appendingPathComponent(Self.path))
        let toolbox = makeToolbox(root, log: N31ToolLog())
        func stops(_ text: String) throws -> Bool {
            let capture = AgentPassCapture()
            capture.streamedWriteGuard = { toolbox.existingFileRefusal(path: $0) }
            let stopped = try Self.stopOffset(of: text, capture: capture) != nil
            XCTAssertEqual(capture.streamedWriteRefusal != nil, stopped, "A refusal is recorded only for a stop")
            return stopped
        }
        let call = #"<tool_call>{"name": "write_file", "arguments": {"path": "Sources/App.swift", "content": "import SwiftUI"}}</tool_call>"#
        XCTAssertTrue(try stops(call), "The real call")
        XCTAssertFalse(try stops("Here is how a call looks:\n```\n" + call + "\n```\nDone."), "Quoted in a fenced block")
        XCTAssertFalse(try stops("Use `<function=write_file><parameter=path>Sources/App.swift</parameter>"
            + "<parameter=content>x</parameter></function>` to write."), "Quoted as inline code")
        XCTAssertFalse(try stops(#"I could call function=write_file but the config is {"path": "Sources/App.swift", "content": "x"}"#),
                       "A name in prose is not a call")
        XCTAssertFalse(try stops(#"[{"name":"write_file","arguments":{"path":"New.swift","content":"a"}},"#
            + #"{"arguments":{"path":"Sources/App.swift","old_string":"a","new_string":"b"},"name":"edit_file"}]"#),
                       "A later batch member whose name comes last is not the earlier write_file")
        XCTAssertFalse(try stops(#"<tool_call>[{"name":"write_file","arguments":{"path":"New.swift","content":"a"}},"#
            + #"{"arguments":{"path":"Sources/App.swift","new_string":"b"},"name":"edit_file"}]</tool_call>"#))
        // A tagged call in the answer after a quoted example is still the real thing only as the pass's first call.
        XCTAssertTrue(try stops("<tool_call>\n<function=write_file>\n<parameter=path>\nSources/App.swift\n</parameter>\n"
            + "<parameter=content>\nimport SwiftUI\n</parameter>\n</function>\n</tool_call>"))
        XCTAssertTrue(try stops(#"<|tool_call>call:write_file{path:<|"|>Sources/App.swift<|"|>,content:<|"|>x<|"|>}<tool_call|>"#),
                      "Gemma's tagged header names the call")
    }

    /// R11: at a compaction a refused write keeps its path only; a write that happened keeps its content.
    func testACompactionKeepsOnlyThePathOfARefusedWrite() {
        let task = "Build the calculator"
        let body = String(repeating: "let value = 1\n", count: 200)
        let refused = ToolCall(function: .init(name: "write_file",
            arguments: ["path": .string(Self.path), "content": .string(body)]), id: "refused-write")
        let written = ToolCall(function: .init(name: "write_file",
            arguments: ["path": .string("Sources/New.swift"), "content": .string(body)]), id: "new-write")
        var messages: [GGUFChatMessage] = [.init(role: "system", content: "Frozen"), .init(role: "user", content: task)]
        func exchange(_ call: ToolCall, _ result: String) {
            var request = GGUFChatMessage(role: "assistant", content: "")
            request.toolCalls = [call]
            var response = GGUFChatMessage(role: "tool", content: result)
            response.toolCallID = call.id
            response.nativeContent = result
            messages += [request, response]
        }
        for (index, ordinal) in [1, 2].enumerated() {
            let call = index == 0 ? refused : ToolCall(function: refused.function, id: "refused-again")
            exchange(call, AgentWriteDiscipline.text(AgentWriteRefusal(path: Self.path, lines: 60), stoppedEarly: false, ordinal: ordinal))
        }
        exchange(written, "OK: wrote \(body.utf8.count) bytes to Sources/New.swift")
        // Between compactions the history is never rewritten: the refused call is still whole here.
        XCTAssertEqual(messages.flatMap(\.toolCalls).first?.function.arguments["content"], .string(body))
        let compacted = AgentMeasuredTranscriptPolicy.compact(messages, task: task)
        let calls = compacted.flatMap(\.toolCalls)
        for id in ["refused-write", "refused-again"] {
            XCTAssertEqual(calls.first { $0.id == id }?.function.arguments, ["path": .string(Self.path)], id)
        }
        XCTAssertEqual(calls.first { $0.id == "new-write" }?.function.arguments["content"], .string(body),
                       "A write that happened keeps what it wrote")
        XCTAssertTrue(AgentWriteDiscipline.isRefusalText(AgentWriteDiscipline.text(
            AgentWriteRefusal(path: Self.path, lines: 60, removed: true), stoppedEarly: true)))
        XCTAssertFalse(AgentWriteDiscipline.isRefusalText("OK: wrote 10 bytes to Sources/App.swift"))
    }

    // MARK: Review 2

    /// A stray '<' in the thought (a comparison, a range, an unclosed generic) no longer hides the rest of the pass.
    func testAStrayLessThanInTheThoughtDoesNotHideTheCallThatFollows() throws {
        let root = try workspace()
        defer { try? FileManager.default.removeItem(at: root) }
        try Data(Self.lines(60).utf8).write(to: root.appendingPathComponent(Self.path))
        let toolbox = makeToolbox(root, log: N31ToolLog())
        let thoughts = [
            "If the value is < 0 we show an error; otherwise keep it.",
            "Check that index <= count - 1 before reading.",
            "Loop with for i in 0..<digits.count and sum.",
            "Guard value < Double(Int64.max) before converting.",
            "I draft it:\n```swift\nfor i in 0..<digits.count {\n  total += digits[i]\n```\n\n" + ReasoningBudgetPolicy.codeDraftClosingNote,
            "if a < b then " + String(repeating: "word ", count: 120),
            "x < 0 and y < 1 and z <= 2",
        ]
        let xml = "<tool_call>\n<function=write_file>\n<parameter=path>\nSources/App.swift\n</parameter>\n"
            + "<parameter=content>\nimport SwiftUI\nstruct App {}\n</parameter>\n</function>\n</tool_call>"
        let json = #"<tool_call>{"name": "write_file", "arguments": {"path": "Sources/App.swift", "content": "import SwiftUI"}}</tool_call>"#
        for thought in thoughts {
            for call in [xml, json] {
                let text = thought + "\n</think>\n\n" + call
                let capture = AgentPassCapture()
                capture.streamedWriteGuard = { toolbox.existingFileRefusal(path: $0) }
                let first = try XCTUnwrap(text.range(of: "import")).lowerBound
                XCTAssertEqual(try Self.stopOffset(of: text, capture: capture, renderedSuffix: "<|im_start|>assistant\n<think>\n"),
                               text.distance(from: text.startIndex, to: first) + 1, thought)
                // The live file preview reads the same lexer: it shows the file being written.
                let lexer = StreamedFileTargetLexer()
                lexer.prepare(renderedSuffix: "<think>\n")
                lexer.consume(String(text[..<text.index(first, offsetBy: 6)]))
                XCTAssertEqual(lexer.target, "App.swift", thought)
                XCTAssertTrue(lexer.isWriting, thought)
                XCTAssertEqual(lexer.makePreview().document.text, "import", thought)
            }
        }
        // A '<' inside written content is still content.
        let lexer = StreamedFileTargetLexer()
        lexer.consume("<tool_call>\n<function=write_file>\n<parameter=path>\nA.swift\n</parameter>\n<parameter=content>\nif a < b || c <= d { }\n")
        XCTAssertEqual(lexer.makePreview().document.text, "if a < b || c <= d { }\n")
    }

    /// S2: a long file replaced whole by a terminal command is not refused, but the result says so and the run counts it.
    func testACommandThatReplacesALongFileWholeIsNamedAndCounted() async throws {
        let root = try workspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let workspace = root.resolvingSymlinksInPath()
        try Data(Self.lines(60).utf8).write(to: workspace.appendingPathComponent(Self.path))
        try Data(Self.lines(60).utf8).write(to: workspace.appendingPathComponent("Sources/Keep.swift"))
        try Data(Self.lines(20).utf8).write(to: workspace.appendingPathComponent("Sources/Short.swift"))
        let ledger = AgentWriteLedger()
        var terminal = TerminalToolbox(policy: WorkspacePathPolicy(rootURL: workspace),
            runner: try XCTUnwrap(TerminalRunner.bundledIfAvailable(), "The bundled helper is required"),
            requestApproval: { _, _ in true }, onEvent: { _, _, _, _ in })
        terminal.onWorkspaceChanges = { changes in
            for change in changes { ledger.noteTerminalChange(path: change.path, previous: change.previous, resulting: change.resulting) }
        }
        let heredoc = try await terminal.typedDispatch(arguments: ["command": .string(
            "cat > Sources/App.swift <<'EOF'\nimport Foundation\nlet answer = 42\nEOF")])
        XCTAssertEqual(heredoc.kind, .succeeded, heredoc.payload)
        XCTAssertTrue(heredoc.payload.hasSuffix(
            "\nThis command replaced Sources/App.swift (60 lines) whole; change existing files with edit_file."), heredoc.payload)
        XCTAssertEqual(try String(contentsOf: workspace.appendingPathComponent(Self.path), encoding: .utf8),
                       "import Foundation\nlet answer = 42\n", "The terminal is the user's: nothing is refused")
        XCTAssertEqual(ledger.snapshot.commandRewrites, ["Sources/App.swift": 1])
        // An edit that keeps most lines, a short file and a removed file are not replacements.
        for command in ["sed -i '' 's/let value7 = 7/let value7 = 70/' Sources/Keep.swift",
                        "printf 'x\\n' > Sources/Short.swift", "rm Sources/Keep.swift"] {
            let outcome = try await terminal.typedDispatch(arguments: ["command": .string(command)])
            XCTAssertEqual(outcome.kind, .succeeded, command + "\n" + outcome.payload)
            XCTAssertFalse(outcome.payload.contains("This command replaced"), command)
        }
        XCTAssertEqual(ledger.snapshot.commandRewrites, ["Sources/App.swift": 1])
        // The run record keeps one trace line for it, which the bench counts.
        let store = AgentRuntime.StateStore(state: AgentRuntime.AgentState(task: "Build the calculator"))
        let call = AgentRuntime.ToolCall(name: TerminalToolbox.toolName, arguments: ["command": .string("cat > Sources/App.swift <<'EOF'")])
        let now = Date()
        let recorded = await store.recordToolExecution(AgentRuntime.ToolResult(callID: call.id, toolName: call.name,
            content: heredoc.payload, error: nil, startedAt: now, finishedAt: now, attempt: 1, wasTruncated: false,
            outcomeKind: .succeeded, providerWasInvoked: true, processMayHaveStarted: true), call: call, forTaskID: UUID())
        XCTAssertEqual(recorded.state.executionTrace.map(\.summary).filter { $0.hasPrefix("command rewrite") },
                       ["command rewrite: lines=60"])
        // The rule itself.
        func data(_ lines: [String]) -> Data { Data((lines.joined(separator: "\n") + "\n").utf8) }
        let sixty = (1...60).map { "let value\($0) = \($0)" }
        XCTAssertNotNil(AgentWriteDiscipline.commandReplacement(path: "A", previous: data(sixty), resulting: data(Array(sixty.prefix(29)))))
        XCTAssertNil(AgentWriteDiscipline.commandReplacement(path: "A", previous: data(sixty), resulting: data(Array(sixty.prefix(30)) + ["new"])))
        XCTAssertNil(AgentWriteDiscipline.commandReplacement(path: "A", previous: data(Array(sixty.prefix(49))), resulting: data(["x"])))
        XCTAssertNil(AgentWriteDiscipline.commandReplacement(path: "A", previous: data(sixty), resulting: nil), "A removal is not a replacement")
        XCTAssertNil(AgentWriteDiscipline.commandReplacement(path: "A", previous: nil, resulting: data(sixty)))
    }

    /// S3: an earlier read-only call does not take the early stop away; one that may change the disk does.
    func testOnlyAnEarlierCallThatMayChangeTheDiskPostponesTheJudgement() throws {
        let root = try workspace()
        defer { try? FileManager.default.removeItem(at: root) }
        try Data(Self.lines(60).utf8).write(to: root.appendingPathComponent(Self.path))
        let toolbox = makeToolbox(root, log: N31ToolLog())
        func stops(_ text: String) throws -> Bool {
            let capture = AgentPassCapture()
            capture.streamedWriteGuard = { toolbox.existingFileRefusal(path: $0) }
            return try Self.stopOffset(of: text, capture: capture) != nil
        }
        func xml(_ tool: String, _ parameters: [(String, String)]) -> String {
            "<tool_call>\n<function=\(tool)>\n" + parameters.map { "<parameter=\($0.0)>\n\($0.1)\n</parameter>\n" }.joined()
                + "</function>\n</tool_call>\n"
        }
        let write = xml("write_file", [("path", Self.path), ("content", "import SwiftUI")])
        for earlier in [xml("read_file", [("path", Self.path)]), xml("search", [("query", "App")]),
                        xml("update_plan", [("plan", "[]")]),
                        xml("read_file", [("path", Self.path)]) + xml("list_files", [("path", "Sources")])] {
            XCTAssertTrue(try stops(earlier + write), earlier)
        }
        for earlier in [xml("terminal", [("command", "rm Sources/App.swift")]), xml("run_command", [("command", "make")]),
                        xml("edit_file", [("path", "Sources/B.swift"), ("old_string", "a"), ("new_string", "b")]),
                        xml("write_file", [("path", "Sources/New.swift"), ("content", "x")]),
                        xml("delegate_task", [("task", "Fix it")]), xml("mcp__files__move", [("from", "a")])] {
            XCTAssertFalse(try stops(earlier + write), earlier)
        }
        // A batch member whose own name arrives late is judged by that name, not the one before it.
        XCTAssertFalse(try stops(#"<tool_call>[{"name":"read_file","arguments":{"path":"A.swift"}},"#
            + #"{"arguments":{"command":"rm Sources/App.swift"},"name":"terminal"},"#
            + #"{"name":"write_file","arguments":{"path":"Sources/App.swift","content":"import SwiftUI"}}]</tool_call>"#))
        XCTAssertTrue(try stops(#"<tool_call>[{"name":"read_file","arguments":{"path":"A.swift"}},"#
            + #"{"name":"write_file","arguments":{"path":"Sources/App.swift","content":"import SwiftUI"}}]</tool_call>"#))
    }
}
