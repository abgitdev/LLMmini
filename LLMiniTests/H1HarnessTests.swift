import Foundation
import MLX
import MLXLMCommon
import MLXNN
import XCTest
@testable import LLMini

/// Proposes the next token of a script on every step, so only the reasoning
/// budget processor can change what is produced (the N31 fixture).
private final class H1ScriptedModel: Module, LanguageModel {
    private let script: [Int]
    private var step = 0
    init(script: [Int]) { self.script = script }
    private func logits() -> MLXArray {
        var values = Array(repeating: Float(-10), count: 16)
        values[script[min(step, script.count - 1)]] = 10
        step += 1
        return MLXArray(values).reshaped([1, 1, 16])
    }
    func prepare(_ input: LMInput, cache: [KVCache], state: LMOutput.State?, windowSize: Int?) throws -> PrepareResult {
        .logits(.init(logits: logits()))
    }
    func callAsFunction(_ input: MLXArray, cache: [KVCache]?) -> MLXArray { logits() }
    func newCache(parameters: GenerateParameters?) -> [KVCache] { [] }
}

private struct H1ReasoningTokenizer: MLXLMCommon.Tokenizer {
    static let word = 0, open = 1, close = 2, draftNote = 3, tail = 4, codeLine = 5, fence = 6, limitNote = 7, endFence = 8
    static let vocabulary: [Int: String] = [
        word: "word ", open: "<think>", close: "</think>", draftNote: ReasoningBudgetPolicy.codeDraftClosingNote,
        tail: "\n\n", codeLine: "let value = 1\n", fence: "```swift\n", limitNote: ReasoningBudgetPolicy.closingNote,
        endFence: "```\n",
    ]
    let bosToken: String? = nil
    let eosToken: String? = nil
    let unknownToken: String? = nil
    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        Self.vocabulary.first { $0.value == text }.map { [$0.key] } ?? [Self.word]
    }
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        tokenIds.map { Self.vocabulary[$0] ?? "" }.joined()
    }
    func convertTokenToId(_ token: String) -> Int? { Self.vocabulary.first { $0.value == token }?.key }
    func convertIdToToken(_ id: Int) -> String? { Self.vocabulary[id] }
    func applyChatTemplate(messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
                           additionalContext: [String: any Sendable]?) throws -> [Int] { [Self.open] }
}

/// H1 A, as restored by H2: a thought that drafts code is closed in
/// a pass that plans or acts, in both runtimes; in a fix pass nothing closes a
/// thought for code, only the model or the user's limit (run 152).
final class H1NoCodeGuardTests: XCTestCase {
    private static let phases: [(AgentReasoningBudgetKind, AgentHarnessPhase)] = [(.plan, .plan), (.step, .act), (.step, .fix)]

    /// Three fenced blocks of ten lines each (36 tokens), then more code.
    private static let threeBlocks: [Int] = {
        typealias Token = H1ReasoningTokenizer
        let block = [Token.fence] + Array(repeating: Token.codeLine, count: 10) + [Token.endFence]
        return Array(repeating: block, count: 3).flatMap { $0 } + Array(repeating: Token.codeLine, count: 40)
    }()

    func testMLXTenLineBlocksCloseAPlanOrActThoughtAtTheSeventhLineAndAFixThoughtOnlyAtTheLimit() async throws {
        typealias Token = H1ReasoningTokenizer
        let budget = 40
        let fixExpected = Array(Self.threeBlocks.prefix(budget)) + [Token.limitNote, Token.close, Token.tail]
            + Array(repeating: Token.codeLine, count: 3)
        let closed = [Token.fence] + Array(repeating: Token.codeLine, count: 7) + [Token.draftNote, Token.close, Token.tail]
        for (kind, phase) in Self.phases {
            for asynchronous in [false, true] {
                let recorder = ContextInspectionRecorder(runID: UUID(), threadID: UUID())
                let pass = ContextInspectionPass(recorder: recorder, id: recorder.begin(backend: "MLX"))
                let tokenizer = H1ReasoningTokenizer()
                let capture = AgentPassCapture()
                capture.reasoningBudgetKind = kind
                capture.phaseForGeneration = { _, _ in phase }
                // As LLMEngine builds it for an Agent pass: the pass's kind, the scope's phase.
                let processor = try XCTUnwrap(AgentPassScope.$current.withValue(capture) {
                    ReasoningBudgetProcessor.make(budget: budget, tokenizer: tokenizer, renderedSuffix: "<think>",
                        base: nil, isAgentPass: true, level: .medium, kind: AgentPassScope.reasoningBudgetKind,
                        inspection: pass)
                })
                let base = try TokenIterator(input: LMInput(tokens: MLXArray([Token.open])),
                    model: H1ScriptedModel(script: Self.threeBlocks), processor: processor,
                    sampler: GenerateParameters(temperature: 0).sampler(), prefillStepSize: 16, maxTokens: fixExpected.count)
                var iterator = ContextInspectionTokenIterator(base, pass: pass,
                    decodeToken: { tokenizer.decode(tokenIds: [$0]) }, renderedSuffix: "<think>")
                var tokens: [Int] = []
                while let token = asynchronous ? await iterator.nextAsync() : iterator.next() { tokens.append(token) }
                iterator.finishGeneration()
                let label = "\(phase.rawValue) async=\(asynchronous)"
                let receipt = try XCTUnwrap(recorder.snapshot.passes.last)
                if phase == .fix {
                    XCTAssertEqual(tokens, fixExpected, label)
                    XCTAssertFalse(tokens.contains(Token.draftNote), label)
                    XCTAssertEqual(receipt.reasoningEnd, .limit, label)
                    XCTAssertEqual(receipt.reasoningCutAtToken, budget, label)
                } else {
                    XCTAssertEqual(Array(tokens.prefix(closed.count)), closed, label)
                    XCTAssertFalse(tokens.contains(Token.limitNote), label)
                    XCTAssertEqual(receipt.reasoningEnd, .codeGuard, label)
                    XCTAssertEqual(receipt.reasoningCutAtToken, 8, label)
                }
            }
        }
    }

    /// The GGUF sample loop in miniature (as N31's guard tests drive it): the
    /// tracker GGUFRuntime builds, with the ids of those tests and each
    /// token's spelling, as the loop passes it while the guard reads.
    func testGGUFTenLineBlocksCloseAPlanOrActThoughtAtTheSeventhLineAndAFixThoughtOnlyAtTheLimit() throws {
        var model: [Int] = []
        for _ in 0..<3 { model += [2] + Array(30..<40) + [50] }
        model += Array(60..<80)
        func spelling(_ id: Int) -> String {
            id == 2 ? "```swift\n" : id == 50 ? "```\n" : (30..<40).contains(id) ? "let value = 1\n" : "word "
        }
        for (kind, phase) in Self.phases {
            let recorder = ContextInspectionRecorder(runID: UUID(), threadID: UUID())
            let pass = ContextInspectionPass(recorder: recorder, id: recorder.begin(backend: "GGUF"))
            let tracker = try XCTUnwrap(ReasoningBudgetPolicy.tracker(budget: 40, renderedSuffix: "<think>",
                isAgentPass: true, level: .medium,
                codeGuard: AgentReasoningDiscipline.guardsCode(kind: kind, phase: phase),
                tags: { ([100], 101, false) }, encode: { text in
                    text == ReasoningBudgetPolicy.closingNote ? [7]
                        : text == ReasoningBudgetPolicy.codeDraftClosingNote ? [8, 9] : [10]
                }))
            tracker.recordLimit(budget: 40, inspection: pass)
            var output: [Int] = []
            var next = 0
            while output.count < 50 {
                if let forced = tracker.nextForcedToken() {
                    output.append(forced); tracker.observe(forced, text: tracker.readsReasoningText ? "" : nil); continue
                }
                guard next < model.count else { break }
                let token = model[next]
                output.append(token); tracker.observe(token, text: tracker.readsReasoningText ? spelling(token) : nil)
                next += 1
            }
            if phase == .fix {
                XCTAssertEqual(Array(output.prefix(43)), Array(model.prefix(40)) + [7, 101, 10], phase.rawValue)
                XCTAssertFalse(output.contains(8), phase.rawValue)
                XCTAssertEqual(recorder.snapshot.passes.last?.reasoningEnd, .limit, phase.rawValue)
                XCTAssertEqual(recorder.snapshot.passes.last?.reasoningCutAtToken, 40, phase.rawValue)
            } else {
                XCTAssertEqual(Array(output.prefix(12)), [2] + Array(30..<37) + [8, 9, 101, 10], phase.rawValue)
                XCTAssertEqual(recorder.snapshot.passes.last?.reasoningEnd, .codeGuard, phase.rawValue)
                XCTAssertEqual(recorder.snapshot.passes.last?.reasoningCutAtToken, 8, phase.rawValue)
            }
        }
    }

    /// Run 154 (Qwen3.8-27B, 24 Nov, chat 129): the first 3,000 characters of
    /// the thought of pass 6 (21.6 min), copied from the store. It drafts the
    /// calculator in fenced blocks; the restored rule closes it at the seventh
    /// line of its second block, in a pass that plans or acts, not in a fix.
    private static let run154Pass6 = #"""
Now let me create the directory structure and the source files. Let me think about the full design of the calculator logic first.

Let me design the Calculator state machine carefully.

## Design

I'll create a clean, well-tested state machine. Let me think about the numeric representation.

Use `Double` for arithmetic. For display formatting:
- Integer results without `.0` suffix.
- Very long numbers must not break the interface — I'll use a formatter that handles large/small numbers, and limit digit count.

Actually, let me think about "very long numbers must not break the interface." With Double, numbers beyond ~1e308 go to infinity. I need to handle:
- Overflow: if result is infinite (infinity), show an error like "Error" or "Overflow".
- Very long input: limit the number of significant digits the user can type (like a real calculator, ~16 digits). I'll cap input length.

Let me design the state:

```swift
public enum Operation: String, CaseIterable {
    case plus, minus, multiply, divide
}
```

```swift
@MainActor
@Observable
public class Calculator {
    // What is shown in the display
    public private(set) var display: String = "0"

    // Internal state
    private var stored: Double?          // left operand
    private var pendingOp: Operation?    // pending operation
    private var entry: String = "0"      // raw digits of the number currently being typed/shown
    private var isEntering: Bool = false // user is in the middle of typing a number
    private var justEvaluated: Bool = false  // last action was =
    private var error: Bool = false      // an error (e.g., div by zero) occurred

    public init() {}
    
    // MARK: - Inputs
    public func pressDigit(_ digit: Int) { ... }
    public func pressDecimal() { ... }
    public func pressOperation(_ op: Operation) { ... }
    public func pressEquals() { ... }
    public func pressClear() { ... }       // AC
    public func pressSign() { ... }        // ±
    public func pressBackspace() { ... }   // delete last entered digit
}
```

Let me carefully define each behavior.

### pressDigit(_ digit: Int)
Let `d` be the digit character.
- If `error`: recover — reset everything (stored=nil, pendingOp=nil, justEvaluated=false, error=false), then set entry to "\(digit)", isEntering=true, display updated.
  - Actually, after an error, entering a digit starts a fresh calculation. Good.
- Else if `justEvaluated` (we showed a result and user hasn't done anything): starting a new calculation. So reset stored=nil, pendingOp=nil, justEvaluated=false, isEntering=true, entry = digit string.
- Else if `!isEntering` (we're showing the stored operand after pressing an operation, i.e., the "first number" slot after op): Actually when is `!isEntering` true while not error/justEvaluated? After pressing an operation, we set isEntering=false and display shows the computed result (the accumulator). Now if the user types a digit, they start the second operand. So:
  - entry = digit string, isEntering =
"""#

    /// Pass 5 of the same run: a short thought with inline code and no block.
    private static let run154Pass5 = #"""
Now let me create the project structure. First, Package.swift. Let me create it.

Package name: `Calc`
- swift-tools-version: 6.0
- platforms: [.macOS("26.0")]
- products: executable "Calc" (target CalcApp)
- targets:
  - .target(name: "CalcCore")
  - .executableTarget(name: "CalcApp", dependencies: ["CalcCore"])
  - .testTarget(name: "CalcCoreTests", dependencies: ["CalcCore"])

Let me write Package.swift.
"""#

    func testARealThoughtThatDraftsTheCalculatorIsClosedAndAShortOneIsNot() throws {
        func replay(_ thought: String, kind: AgentReasoningBudgetKind, phase: AgentHarnessPhase)
            throws -> (end: AgentReasoningEnd?, cutAt: Int?) {
            let recorder = ContextInspectionRecorder(runID: UUID(), threadID: UUID())
            let pass = ContextInspectionPass(recorder: recorder, id: recorder.begin(backend: "GGUF"))
            let tracker = try XCTUnwrap(ReasoningBudgetPolicy.tracker(budget: 4_096, renderedSuffix: "<think>",
                isAgentPass: true, level: .low,
                codeGuard: AgentReasoningDiscipline.guardsCode(kind: kind, phase: phase),
                tags: { ([100], 101, false) }, encode: { text in
                    text == ReasoningBudgetPolicy.closingNote ? [7]
                        : text == ReasoningBudgetPolicy.codeDraftClosingNote ? [8, 9] : [10]
                }))
            tracker.recordLimit(budget: 4_096, inspection: pass)
            // Four characters a token, about what the model's tokenizer gives this text.
            var rest = Substring(thought)
            while !rest.isEmpty, tracker.nextForcedToken() == nil {
                let piece = String(rest.prefix(4)); rest = rest.dropFirst(4)
                tracker.observe(30, text: tracker.readsReasoningText ? piece : nil)
            }
            let receipt = recorder.snapshot.passes.last
            return (receipt?.reasoningEnd, receipt?.reasoningCutAtToken)
        }
        // Where the seventh line of the second fenced block ends.
        let second = try XCTUnwrap(Self.run154Pass6.range(of: "```swift\n@MainActor"))
        var seventh = second.upperBound
        for _ in 0..<7 { seventh = try XCTUnwrap(Self.run154Pass6[seventh...].firstIndex(of: "\n")) ; seventh = Self.run154Pass6.index(after: seventh) }
        let expectedToken = (Self.run154Pass6.distance(from: Self.run154Pass6.startIndex, to: seventh) + 3) / 4
        for (kind, phase) in Self.phases {
            let long = try replay(Self.run154Pass6, kind: kind, phase: phase)
            let short = try replay(Self.run154Pass5, kind: kind, phase: phase)
            XCTAssertNil(short.end, "\(phase.rawValue): a thought without a block is never touched")
            if phase == .fix {
                XCTAssertNil(long.end, "A fix pass keeps its thought")
            } else {
                XCTAssertEqual(long.end, .codeGuard, phase.rawValue)
                XCTAssertEqual(long.cutAt, expectedToken, phase.rawValue)
                XCTAssertLessThan(long.cutAt ?? .max, 750, "Long before the 3,000 characters end")
            }
        }
    }

    /// A thought the guard closed reads through the existing reader.
    func testAnOldThoughtClosedByTheCodeGuardStillRendersThroughTheExistingReader() throws {
        let old = "The parser drops the sign. I draft it:\n```swift\nlet a = 1\nlet b = 2\n"
            + ReasoningBudgetPolicy.codeDraftClosingNote
        let chain = ThoughtExcerpt.chain(old)
        XCTAssertEqual(chain.last?.appNote, .codeDraft)
        XCTAssertFalse(chain.contains { $0.text.contains(ThoughtAppNote.codeDraftSentence) })
        XCTAssertEqual(ThoughtExcerpt.lastPhrases(old), "The parser drops the sign. I draft it:")
        // The pass log and saved receipts of that time still decode.
        XCTAssertEqual(AgentReasoningEnd(rawValue: "code_guard"), .codeGuard)
        XCTAssertEqual(AgentPassDiagnostic.reasoningSummary(tokens: 300, budget: 1_024, end: .codeGuard),
                       "reasoning: 300 tok, limit 1024, code guard")
    }
}

/// H1 B (24 Nov, run 152): `write_file` replaces a file this run's own
/// `write_file` created, whatever its length; the user's files stay protected.
final class H1OwnFileWriteTests: XCTestCase {
    private func workspace() throws -> URL {
        let root = TestFixtureDirectory.root.appendingPathComponent("h1-write-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root.appendingPathComponent("Sources/CalcCore"), withIntermediateDirectories: true)
        return root.resolvingSymlinksInPath()
    }

    private static func lines(_ count: Int, tag: String = "value") -> String {
        (1...count).map { "let \(tag)\($0) = \($0)" }.joined(separator: "\n") + "\n"
    }

    private func toolbox(_ root: URL, ledger: AgentWriteLedger) -> AgentToolbox {
        AgentToolbox(root: root, projectMemoryEnabled: false, requestApproval: { _, _ in true },
                     onEvent: { _, _, _, _ in }, writeLedger: ledger)
    }

    private func write(_ toolbox: AgentToolbox, _ path: String, _ content: String) async throws -> AgentRuntime.ToolOutcome {
        try await toolbox.typedDispatch(name: "write_file", arguments: ["path": .string(path), "content": .string(content)])
    }

    /// What the terminal hook tells the ledger when `rm` removed a file.
    private func remove(_ root: URL, _ path: String, ledger: AgentWriteLedger) throws {
        let url = root.appendingPathComponent(path)
        let previous = try Data(contentsOf: url)
        try FileManager.default.removeItem(at: url)
        ledger.noteTerminalChange(path: path, previous: previous, resulting: nil)
    }

    func testTheToolDescriptionsSayTheRuleInOneSentenceEach() {
        XCTAssertEqual(AgentWriteDiscipline.writeDescription,
            " An existing file of 50 lines or more that this run did not create is refused: change it with edit_file.")
        XCTAssertEqual(AgentWriteDiscipline.editDescription,
            " Use it to change an existing file; write_file refuses to replace one of 50 lines or more that this run did not create.")
    }

    func testAFileThisRunCreatedIsReplacedWholeWithoutARefusalOrAnEarlyStop() async throws {
        let root = try workspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let ledger = AgentWriteLedger()
        let tools = toolbox(root, ledger: ledger)
        let path = "Sources/CalcCore/Engine.swift"
        let created = try await write(tools, path, Self.lines(300))
        XCTAssertEqual(created.kind, .succeeded, created.payload)
        XCTAssertNil(tools.existingFileRefusal(path: path), "No early stop of the generation")
        let replaced = try await write(tools, path, Self.lines(280, tag: "next"))
        XCTAssertEqual(replaced.kind, .succeeded, replaced.payload)
        XCTAssertEqual(try String(contentsOf: root.appendingPathComponent(path), encoding: .utf8), Self.lines(280, tag: "next"))
        // Its absolute spelling is the same file.
        let absolute = try await write(tools, root.appendingPathComponent(path).path, Self.lines(120))
        XCTAssertEqual(absolute.kind, .succeeded, absolute.payload)
        XCTAssertEqual(ledger.snapshot.refusals, [:])
        XCTAssertEqual(ledger.snapshot.created, [path])
    }

    func testAFileThatExistedBeforeTheRunIsRefusedAsBefore() async throws {
        let root = try workspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let path = "Sources/App.swift"
        try Data(Self.lines(60).utf8).write(to: root.appendingPathComponent(path))
        let ledger = AgentWriteLedger()
        let tools = toolbox(root, ledger: ledger)
        _ = try await write(tools, "Sources/CalcCore/Own.swift", Self.lines(90))
        XCTAssertEqual(tools.existingFileRefusal(path: path), AgentWriteRefusal(path: path, lines: 60))
        let first = try await write(tools, path, "import SwiftUI\n")
        XCTAssertEqual(first.payload, "Refused: Sources/App.swift already exists (60 lines), and write_file does not replace an existing file "
            + "of 50 lines or more. Nothing was written and the file is unchanged. Change it with edit_file: old_string is the exact text "
            + "to replace and new_string what replaces it; read_file shows the current lines.")
        let second = try await write(tools, path, "import SwiftUI\n")
        XCTAssertTrue(second.payload.hasSuffix(" If the whole file really must be replaced: first call write_file for "
            + "Sources/App.swift with empty content, then write it."), second.payload)
        XCTAssertEqual(try Data(contentsOf: root.appendingPathComponent(path)), Data(Self.lines(60).utf8))

        // Removed through the terminal: refused as today, and writing it again does not make it the run's own.
        try remove(root, path, ledger: ledger)
        XCTAssertEqual(tools.existingFileRefusal(path: path), AgentWriteRefusal(path: path, lines: 60, removed: true))
        let removed = try await write(tools, path, "import SwiftUI\n")
        XCTAssertTrue(removed.payload.hasPrefix("Refused: Sources/App.swift had 60 lines when this run removed it"), removed.payload)
        let emptied = try await write(tools, path, "")
        XCTAssertEqual(emptied.kind, .succeeded, emptied.payload)
        let long = try await write(tools, path, Self.lines(70))
        XCTAssertEqual(long.kind, .succeeded, long.payload)
        XCTAssertFalse(ledger.isOwn(path))
        XCTAssertEqual(tools.existingFileRefusal(path: path), AgentWriteRefusal(path: path, lines: 70))
    }

    func testAFileThisRunCreatedRemovedAndWroteAgainIsWritten() async throws {
        let root = try workspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let ledger = AgentWriteLedger()
        let tools = toolbox(root, ledger: ledger)
        let path = "Sources/CalcCore/Engine.swift"
        _ = try await write(tools, path, Self.lines(300))
        try remove(root, path, ledger: ledger)
        XCTAssertNil(tools.existingFileRefusal(path: path))
        let again = try await write(tools, path, Self.lines(280))
        XCTAssertEqual(again.kind, .succeeded, again.payload)
        XCTAssertTrue(ledger.isOwn(path))
    }

    func testAfterAResumeTheRunsOwnFileIsStillItsOwn() async throws {
        let root = try workspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let ledger = AgentWriteLedger()
        let path = "Sources/CalcCore/Engine.swift"
        _ = try await write(toolbox(root, ledger: ledger), path, Self.lines(300))
        var state = AgentRuntime.AgentState(task: "Build the calculator")
        state.writeLedgerStorage = ledger.snapshot
        let resumed = try JSONDecoder().decode(AgentRuntime.AgentState.self, from: JSONEncoder().encode(state))
        let tools = toolbox(root, ledger: AgentWriteLedger(resumed.writeLedgerStorage))
        XCTAssertNil(tools.existingFileRefusal(path: path))
        let replaced = try await write(tools, path, Self.lines(280))
        XCTAssertEqual(replaced.kind, .succeeded, replaced.payload)
        // A ledger saved before this build has no list of created files and still decodes.
        let old = try JSONDecoder().decode(AgentWriteLedger.Snapshot.self, from: Data(#"{"removedLines":{},"refusals":{"a":1}}"#.utf8))
        XCTAssertNil(old.created)
        XCTAssertEqual(old.refusals, ["a": 1])
    }

    /// Run 152: CalcModel.swift written at minute 2.1 (289 lines), written again at
    /// 2.6 (stopped before its content and refused) and at 35.7 (272 lines over 253: refused).
    func testRun152sTwoRefusedWritesAreWritten() async throws {
        let root = try workspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let ledger = AgentWriteLedger()
        let tools = toolbox(root, ledger: ledger)
        let path = "Sources/CalcCore/CalcModel.swift"
        let package = try await write(tools, "Package.swift", Self.lines(17))
        XCTAssertEqual(package.kind, .succeeded, package.payload)
        let first = try await write(tools, path, Self.lines(289))
        XCTAssertEqual(first.kind, .succeeded, first.payload)
        // 2.6: the streamed call is not stopped and the complete call is written.
        let capture = AgentPassCapture()
        capture.streamedWriteGuard = { tools.existingFileRefusal(path: $0) }
        let detector = try XCTUnwrap(AgentStreamedWriteDetector(capture: capture, renderedSuffix: ""))
        let stream = "<tool_call>\n<function=write_file>\n<parameter=path>\n\(path)\n</parameter>\n<parameter=content>\nimport Foundation\n"
        XCTAssertFalse(stream.contains { detector.consume(String($0)) })
        XCTAssertNil(capture.streamedWriteRefusal)
        let minute2 = try await write(tools, path, Self.lines(289, tag: "rewritten"))
        XCTAssertEqual(minute2.kind, .succeeded, minute2.payload)
        // Edits between them left 253 lines; 35.7 rewrites the engine with 272.
        try Data(Self.lines(253, tag: "edited").utf8).write(to: root.appendingPathComponent(path))
        XCTAssertNil(tools.existingFileRefusal(path: path))
        let minute35 = try await write(tools, path, Self.lines(272, tag: "engine"))
        XCTAssertEqual(minute35.kind, .succeeded, minute35.payload)
        XCTAssertEqual(try String(contentsOf: root.appendingPathComponent(path), encoding: .utf8), Self.lines(272, tag: "engine"))
        XCTAssertEqual(ledger.snapshot.refusals, [:])
    }
}

/// H1 C (24 Nov, run 152): a window that keeps its size across three looks
/// while the source changed between them is named to the model.
final class H1WindowSizeLooksTests: XCTestCase {
    private static func launch(_ size: String) -> (call: AgentRuntime.ToolCall, result: AgentRuntime.ToolResult) {
        let call = AgentRuntime.ToolCall(name: AppLaunchObservationPolicy.toolName, arguments: ["path": .string(".build/debug/Calc")])
        let now = Date()
        let content = "Started Calc (process 4242).\nWindow: \"Calc\", \(size) at 829,495.\n"
            + "What the window shows (accessibility):\n- AXButton \"7\"\n"
        return (call, AgentRuntime.ToolResult(callID: call.id, toolName: call.name, content: content, error: nil,
            startedAt: now, finishedAt: now, attempt: 1, wasTruncated: false, outcomeKind: .succeeded,
            providerWasInvoked: true, processMayHaveStarted: true))
    }

    private static func state(tools: [String]) throws -> AgentRuntime.AgentState {
        var state = AgentRuntime.AgentState(task: "Build the calculator")
        let definitions = tools.map { AgentRuntime.ToolDefinition(name: $0, description: $0, permission: .readOnly) }
        state.toolCapabilityManifestStorage = try AgentRuntime.ToolCapabilityManifest(
            registeredDefinitions: definitions, modelVisibleSchemaJSON: "[]", modelVisibleToolNames: tools,
            permissionProfile: state.permissionProfile,
            modelRuntime: .init(format: .mlx, packageFormat: .mlxSafetensors, modelKind: .llm,
                toolCalling: .declared, modelIdentifier: "fixture-model"),
            workspaceRoot: nil, computerTarget: nil, mcpServers: [])
        return state
    }

    private static let allTools = ["launch_app", "edit_file", "run_project_command", "api_reference", "delegate_task"]
    private static let expected = "The window is 901×480, the same as in the last 3 looks, although the source changed between them: "
        + "those edits did not change the window's size. If the size is what you are changing, find what sets it before the next "
        + "edit (for a SwiftUI app: the root view's frame and the scene's defaultSize or windowResizability); "
        + "api_reference or delegate_task can tell."

    func testTheSizeIsReadFromTheLaunchResult() {
        XCTAssertTrue(Self.launch("901×480").result.content.contains(
            "Window: " + AppWindowSummary(title: "Calc", frame: CGRect(x: 829, y: 495, width: 901, height: 480)).line + "."))
        XCTAssertEqual(AppWindowSizeLooks.size(in: Self.launch("901×480").result.content)?.width, 901)
        XCTAssertEqual(AppWindowSizeLooks.size(in: Self.launch("901×480").result.content)?.height, 480)
        XCTAssertEqual(AppWindowSizeLooks.size(in: "Window: 640×400 at -10,20.")?.width, 640, "No title, negative origin")
        XCTAssertNil(AppWindowSizeLooks.size(in: "Windows:\n- \"A\", 10×10 at 0,0\n- \"B\", 20×20 at 0,0"), "Two windows: no one size")
        XCTAssertNil(AppWindowSizeLooks.size(in: "No window appeared within 10 s, so the program was stopped."))
    }

    /// Run 152, minutes 53.9–78.8: six looks, an edit and a passing build before each next one.
    func testRun152sSixLooksGetTheParagraphAtTheThirdOnly() async throws {
        var store = AgentRuntime.StateStore(state: try Self.state(tools: Self.allTools))
        var contents: [String] = []
        for (index, size) in ["901×480", "901×480", "901×480", "901×480", "901×480", "901×420"].enumerated() {
            if index > 0 {
                // ContentView.swift edited (button frames) and rebuilt: a new workspace revision.
                var state = await store.snapshot()
                state.advanceWorkspaceRevision()
                store = AgentRuntime.StateStore(state: state)
            }
            let look = Self.launch(size)
            let taskID = await store.snapshot().id
            contents.append(await store.recordToolExecution(look.result, call: look.call, forTaskID: taskID).result.content)
        }
        XCTAssertTrue(contents[2].hasSuffix("\n\n" + Self.expected), contents[2])
        XCTAssertTrue(contents[2].hasPrefix(Self.launch("901×480").result.content), "After what the look already says")
        for index in [0, 1, 3, 4, 5] {
            XCTAssertFalse(contents[index].contains(AppWindowSizeLooks.lead), "look \(index + 1)")
        }
        XCTAssertTrue(AppWindowSizeLooks.fired(in: contents[2]))
        XCTAssertFalse(AppWindowSizeLooks.fired(in: contents[1]))
        // Bounded: never more than 16 looks are kept.
        var looks = AppWindowSizeLooks()
        var revision = AgentRuntime.WorkspaceRevision.zero
        var due: [Int] = []
        for look in 1...40 {
            revision = revision.advancing(with: [])
            if let streak = looks.record(width: 901, height: 480, revision: revision) { due.append(streak) ; XCTAssertEqual(streak, look) }
        }
        XCTAssertEqual(due, Array(stride(from: 3, through: 39, by: 3)), "At the 3rd look and every 3rd further one")
        XCTAssertEqual(looks.looks.count, AppWindowSizeLooks.keptLooks)
    }

    func testLooksWithoutAChangeOfTheWorkspaceBetweenThemDoNotCount() throws {
        var state = try Self.state(tools: Self.allTools)
        var fired: [Bool] = []
        // Look, look again at once, edit, look, look again at once, edit, look.
        for edit in [false, false, true, false, true] {
            if edit { state.advanceWorkspaceRevision() }
            fired.append(AppWindowSizeLooks.observe(Self.launch("901×480").result, on: &state) != nil)
        }
        XCTAssertEqual(fired, [false, false, false, false, true], "Three looks at three revisions; the repeats count for nothing")
        // A different size starts a new streak.
        state.advanceWorkspaceRevision()
        XCTAssertNil(AppWindowSizeLooks.observe(Self.launch("901×420").result, on: &state))
        XCTAssertEqual(state.appWindowSizeLooksStorage?.streak, 1)
    }

    func testARunWithoutTheHelperToolsGetsTheSentenceWithoutThem() throws {
        for (tools, ending) in [([String](), "windowResizability)."),
                                (["api_reference"], "windowResizability); api_reference can tell."),
                                (["delegate_task"], "windowResizability); delegate_task can tell.")] {
            var state = try Self.state(tools: ["launch_app"] + tools)
            var paragraph: String?
            for _ in 0..<3 {
                state.advanceWorkspaceRevision()
                paragraph = AppWindowSizeLooks.observe(Self.launch("901×480").result, on: &state)
            }
            let text = try XCTUnwrap(paragraph)
            XCTAssertTrue(text.hasSuffix(ending), text)
            XCTAssertEqual(text.contains("delegate_task"), tools.contains("delegate_task"), text)
            XCTAssertEqual(text.contains("api_reference"), tools.contains("api_reference"), text)
        }
    }

    func testResumeKeepsTheStreak() throws {
        var state = try Self.state(tools: Self.allTools)
        for _ in 0..<2 {
            state.advanceWorkspaceRevision()
            XCTAssertNil(AppWindowSizeLooks.observe(Self.launch("901×480").result, on: &state))
        }
        var resumed = try JSONDecoder().decode(AgentRuntime.AgentState.self, from: JSONEncoder().encode(state))
        XCTAssertEqual(resumed.appWindowSizeLooksStorage, state.appWindowSizeLooksStorage)
        resumed.advanceWorkspaceRevision()
        XCTAssertEqual(AppWindowSizeLooks.observe(Self.launch("901×480").result, on: &resumed), Self.expected)
        // A state saved before this build has no looks and decodes.
        var old = try XCTUnwrap(JSONSerialization.jsonObject(with: JSONEncoder().encode(state)) as? [String: Any])
        old["appWindowSizeLooksStorage"] = nil
        let decoded = try JSONDecoder().decode(AgentRuntime.AgentState.self, from: JSONSerialization.data(withJSONObject: old))
        XCTAssertNil(decoded.appWindowSizeLooksStorage)
    }

    /// The firing reaches the pass log under its own name; the budget of looks is unchanged.
    func testThePassLogNamesTheFiring() throws {
        let directory = TestFixtureDirectory.root.appendingPathComponent("h1-window-log-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: directory) }
        let monitor = AgentHarnessRunMonitor(runID: UUID(), owner: UUID(), policy: nil, environment: [:], logDirectory: directory)
        let look = Self.launch("901×480")
        var noted = look.result
        noted.content += "\n\n" + Self.expected
        let feedback = monitor.recordCall(look.call, result: noted)
        XCTAssertNil(feedback.warning)
        XCTAssertNil(feedback.replacement)
        _ = monitor.passFinished(AgentTurnPassReport(passIndex: 0, kind: .step, ending: .calls, callCount: 1,
                                                     answerText: "", inspectionPassID: nil), recorder: nil)
        // A look without the note fires nothing.
        _ = monitor.recordCall(look.call, result: look.result)
        _ = monitor.passFinished(AgentTurnPassReport(passIndex: 1, kind: .step, ending: .calls, callCount: 1,
                                                     answerText: "", inspectionPassID: nil), recorder: nil)
        monitor.log?.flush()
        let lines = try String(contentsOf: XCTUnwrap(monitor.log?.url), encoding: .utf8)
            .split(separator: "\n").filter { $0.contains("\"event\":\"pass\"") }
        XCTAssertEqual(lines.count, 2, lines.joined(separator: "\n"))
        XCTAssertTrue(lines[0].contains("\"" + AppWindowSizeLooks.detectorName + "\""), String(lines[0]))
        XCTAssertFalse(lines[1].contains(AppWindowSizeLooks.detectorName), String(lines[1]))
    }
}
