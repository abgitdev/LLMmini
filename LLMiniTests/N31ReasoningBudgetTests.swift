import Foundation
import MLX
import MLXLMCommon
import MLXNN
import SwiftUI
import XCTest
@testable import LLMini

/// Proposes the next token of a script on every step, so only the reasoning
/// budget processor can change what is produced.
private final class N31ScriptedModel: Module, LanguageModel {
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

private struct N31ReasoningTokenizer: MLXLMCommon.Tokenizer {
    static let word = 0, open = 1, close = 2, draftNote = 3, tail = 4, codeLine = 5, fence = 6, limitNote = 7
    static let vocabulary: [Int: String] = [
        word: "word ", open: "<think>", close: "</think>", draftNote: ReasoningBudgetPolicy.codeDraftClosingNote,
        tail: "\n\n", codeLine: "let value = 1\n", fence: "```swift\n", limitNote: ReasoningBudgetPolicy.closingNote,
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

/// N31 Part A, as N37 left it. Every Agent pass, one that plans and one that
/// acts alike, reasons with the limit the user chose, as is; a pass's thought
/// is closed where it starts drafting code.
final class N31ReasoningBudgetTests: XCTestCase {
    private static let provider = ModelRuntimeProvider(format: .mlx, packageFormat: .mlxSafetensors, kind: .llm,
        capabilities: ModelCapabilities(thinkingControl: .declared))

    private static func defaults(limit: Int) -> UserDefaults {
        let defaults = MemoryOnlyTestDefaults()
        defaults.set(limit, forKey: ReasoningBudgetPolicy.limitKey)
        return defaults
    }

    /// The limit an Agent pass of this kind is given.
    private static func tokens(_ kind: AgentReasoningBudgetKind?, level: ReasoningStrength = .medium,
                               defaults: UserDefaults) -> Int? {
        let capture = AgentPassCapture()
        capture.reasoningBudgetKind = kind
        return AgentPassScope.$current.withValue(capture) {
            ReasoningBudgetPolicy.agentTokens(thinkingEnabled: true, level: level, provider: provider, defaults: defaults)
        }
    }

    private static func call(_ name: String) -> ToolCall { ToolCall(function: .init(name: name, arguments: [:])) }

    /// An update_plan call with these steps, each as (step, status).
    private static func plan(_ steps: [(String, String)]) -> ToolCall {
        let arguments: [String: JSONValue] = ["plan": .array(steps.map {
            .object(["step": .string($0.0), "status": .string($0.1)])
        })]
        return ToolCall(function: .init(name: AgentPlanning.toolName, arguments: arguments))
    }

    private static func pass(calls: [ToolCall] = [], text: String = "") -> AgentTurnPassResult {
        AgentTurnPassResult(calls: calls, transcriptText: text, visibleText: text, answerText: text, stop: .stop)
    }

    // MARK: One limit, the chosen one

    /// The owner's limit applies as is. No share for an acting pass, no
    /// minimum, whatever the number.
    func testEveryPassKindReasonsWithTheChosenLimitAsIs() {
        let kinds: [AgentReasoningBudgetKind?] = [.plan, .step, nil]
        for chosen in [256, 512, 1_024, 2_048, 4_096, 8_192, 16_384, 131_072] {
            for kind in kinds {
                XCTAssertEqual(AgentReasoningDiscipline.budget(chosen: chosen, kind: kind), chosen,
                               "\(chosen) \(kind?.rawValue ?? "none")")
            }
        }
        for kind in kinds {
            XCTAssertNil(AgentReasoningDiscipline.budget(chosen: nil, kind: kind), "No limit stays no limit")
        }
    }

    func testThePassKindNeverChangesTheLimitAndLeavesUnlimitedChatAndAuxiliaryPassesAlone() {
        let fixed = Self.defaults(limit: 4_096)
        XCTAssertEqual(Self.tokens(.plan, defaults: fixed), 4_096)
        XCTAssertEqual(Self.tokens(.step, defaults: fixed), 4_096, "An acting pass reasons with the chosen limit too")
        XCTAssertEqual(Self.tokens(nil, defaults: fixed), 4_096, "A pass outside the split keeps the chosen limit")
        XCTAssertEqual(ReasoningBudgetPolicy.agentTokens(thinkingEnabled: true, level: .medium,
            provider: Self.provider, defaults: fixed), 4_096, "Outside an Agent pass the chosen limit is read as is")

        // Automatic keeps each level's own limit, for a pass that plans and for one that acts.
        let automatic = Self.defaults(limit: ReasoningBudgetPolicy.automaticLimit)
        for (level, limit) in [(ReasoningStrength.low, 4_096), (.medium, 8_192), (.high, 16_384)] {
            XCTAssertEqual(Self.tokens(.plan, level: level, defaults: automatic), limit, level.rawValue)
            XCTAssertEqual(Self.tokens(.step, level: level, defaults: automatic), limit, level.rawValue)
        }
        XCTAssertNil(Self.tokens(.step, level: .xhigh, defaults: automatic), "Extra High has no limit")

        // No limit never cuts either kind of pass.
        let unlimited = Self.defaults(limit: ReasoningBudgetPolicy.unlimited)
        XCTAssertNil(Self.tokens(.plan, defaults: unlimited))
        XCTAssertNil(Self.tokens(.step, defaults: unlimited))

        let acting = AgentPassCapture()
        acting.reasoningBudgetKind = .step
        AgentPassScope.$current.withValue(acting) {
            // Chat keeps the chosen number, whatever Agent pass is in scope.
            XCTAssertEqual(ReasoningBudgetPolicy.chatTokens(thinkingEnabled: true, defaults: fixed), 4_096)
            XCTAssertEqual(ReasoningBudgetPolicy.chosenAgentTokens(thinkingEnabled: true, level: .medium,
                provider: Self.provider, defaults: fixed), 4_096)
            // The memory review nested in a pass is not that pass.
            AgentMemoryReviewScope.$preservesCheckpoint.withValue(true) {
                XCTAssertNil(AgentPassScope.reasoningBudgetKind)
                XCTAssertEqual(ReasoningBudgetPolicy.agentTokens(thinkingEnabled: true, level: .medium,
                    provider: Self.provider, defaults: fixed), 4_096)
            }
            // The retry after a reasoning loop keeps its own cap.
            AgentPassScope.$repetitionRetry.withValue(true) {
                XCTAssertEqual(ReasoningBudgetPolicy.agentTokens(thinkingEnabled: true, level: .medium,
                    provider: Self.provider, defaults: Self.defaults(limit: 8_192)), 1_024)
            }
        }
    }

    func testARunPlansUntilItHasAPlanThenActsAndPlansOnceMoreWhenThePlanIsReplaced() async throws {
        var state = AgentRuntime.AgentState(task: "Fix the parser")
        state.planningEnabledStorage = true
        let taskID = state.id
        var store = AgentRuntime.StateStore(state: state)
        func record(_ plan: String) async {
            let now = Date()
            let call = AgentRuntime.ToolCall(name: AgentPlanning.toolName)
            let result = AgentRuntime.ToolResult(callID: call.id, toolName: AgentPlanning.toolName, content: plan,
                error: nil, startedAt: now, finishedAt: now, attempt: 1, wasTruncated: false, providerWasInvoked: true)
            _ = await store.recordToolExecution(result, call: call, forTaskID: taskID)
        }
        var kinds: [AgentReasoningBudgetKind?] = []
        func take(first: Bool = false, owner: Bool = false) async {
            kinds.append(await store.takeReasoningBudgetKind(firstPass: first, ownerInstruction: owner))
        }
        await take(first: true)                 // the first pass of a run plans
        await take()                            // and so does every pass until a plan exists
        await record(#"[{"step":"Read the parser","status":"in_progress"},{"step":"Fix the bug","status":"pending"}]"#)
        await take(); await take()              // with a plan the run acts
        await record(#"[{"step":"Read the parser","status":"completed"},{"step":"Fix the bug","status":"in_progress"}]"#)
        await take()                            // marking progress is not a new plan
        await record(#"[{"step":"Read the parser","status":"completed"},{"step":"Fix the bug","status":"in_progress"},{"step":"Add a test","status":"pending"}]"#)
        await take()                            // nor is adding a step
        await record(#"[{"step":"Rewrite the lexer","status":"in_progress"},{"step":"Port the tests","status":"pending"}]"#)
        // A replaced plan survives a restart of the run before its planning pass.
        let saved = try JSONEncoder().encode(await store.snapshot())
        store = AgentRuntime.StateStore(state: try JSONDecoder().decode(AgentRuntime.AgentState.self, from: saved))
        await take(); await take()              // one planning pass, then acting again
        await take(owner: true)                 // a changed instruction plans once
        await take()
        await record(#"[{"step":"Rewrite the lexer","status":"completed"},{"step":"Port the tests","status":"completed"}]"#)
        await take()                            // finishing the plan is not replacing it
        XCTAssertEqual(kinds, [.plan, .plan, .step, .step, .step, .step, .plan, .step, .plan, .step, .step])

        // A run without the plan tool (a child, Computer, a chat with tools) is not split.
        let plain = AgentRuntime.StateStore(state: .init(task: "Look it up"))
        let first = await plain.takeReasoningBudgetKind(firstPass: true, ownerInstruction: false)
        let later = await plain.takeReasoningBudgetKind(firstPass: false, ownerInstruction: true)
        XCTAssertNil(first); XCTAssertNil(later)
    }

    /// A planned run through the production driver: it plans until it has a
    /// plan, acts, marks progress, replaces the plan, repeats the planning pass
    /// after a context overflow, and acts again. Each pass's mark and the limit
    /// the engine would give it, at Medium under these defaults.
    @MainActor
    private func plannedRun(defaults: UserDefaults) async throws
        -> (kinds: [AgentReasoningBudgetKind?], budgets: [Int?]) {
        // The production plan tool, and a file reader that always answers.
        let reader = AgentRuntime.ClosureToolProvider(definitions: [
            .init(name: "read_file", description: "Read", permission: .readOnly),
        ]) { _, _ in .success("contents\n") }
        var state = AgentRuntime.AgentState(task: "Fix the parser")
        state.planningEnabledStorage = true
        let loop = AgentRuntime.AgentLoop(toolRuntime: try .init(providers: [AgentPlanningToolProvider(), reader]),
                                          initialState: state)
        let context = AgentRuntime.ToolExecutionContext(taskID: state.id, permissionProfile: [.readOnly])
        var kinds: [AgentReasoningBudgetKind?] = []
        var budgets: [Int?] = []
        var passes = 0
        var overflowed = false
        struct Overflow: Error {}
        let adapter = AgentTurnAdapter(generate: { _ in
            kinds.append(AgentPassScope.current?.reasoningBudgetKind)
            budgets.append(ReasoningBudgetPolicy.agentTokens(thinkingEnabled: true, level: .medium,
                provider: Self.provider, defaults: defaults))
            passes += 1
            switch passes {
            case 1: return Self.pass(calls: [Self.call("read_file")])                 // first pass of the run
            case 2:                                                                   // still no plan; writes one
                return Self.pass(calls: [Self.plan([("Read the parser", "in_progress"), ("Fix the bug", "pending")])])
            case 3: return Self.pass(calls: [Self.call("read_file")])                 // acts
            case 4:                                                                   // acts; marks progress
                return Self.pass(calls: [Self.plan([("Read the parser", "completed"), ("Fix the bug", "in_progress")])])
            case 5:                                                                   // acts; replaces the plan
                return Self.pass(calls: [Self.plan([("Rewrite the lexer", "in_progress"), ("Port the tests", "pending")])])
            case 6: throw Overflow()                                                  // the planning pass is repeated
            case 7: return Self.pass(calls: [Self.call("read_file")])                 // … and is still the planning pass
            case 8: return Self.pass(calls: [Self.call("read_file")])                 // acts again
            default: return Self.pass(text: "The parser is fixed.")
            }
        }, apply: { _ in }, finishPass: { _ in }, recoverContextOverflow: { error in
            guard error is Overflow, !overflowed else { return false }
            overflowed = true
            return true
        })
        let answer = try await AgentTurnDriver.run(profile: .parent(backend: .mlx), adapter: adapter,
            authority: .init(dispatch: { call in await loop.execute(.init(call), context: context).content },
                reasoningBudgetKind: { first, owner in
                    await loop.takeReasoningBudgetKind(firstPass: first, ownerInstruction: owner)
                }))
        XCTAssertEqual(answer, "The parser is fixed.")
        return (kinds, budgets)
    }

    /// A 4K limit applies to both planning and acting passes. Automatic at
    /// Medium gives every pass the 8K budget.
    @MainActor
    func testDriverGivesEveryPassOfAPlannedRunTheChosenLimit() async throws {
        let marks: [AgentReasoningBudgetKind?] = [.plan, .plan, .step, .step, .step, .plan, .plan, .step, .step]
        let fixed = try await plannedRun(defaults: Self.defaults(limit: 4_096))
        XCTAssertEqual(fixed.kinds, marks, "Passes are still marked as planning or acting")
        XCTAssertEqual(fixed.budgets, [Int?](repeating: 4_096, count: marks.count))

        let automatic = try await plannedRun(defaults: Self.defaults(limit: ReasoningBudgetPolicy.automaticLimit))
        XCTAssertEqual(automatic.kinds, marks)
        XCTAssertEqual(automatic.budgets, [Int?](repeating: 8_192, count: marks.count))

        // No limit: the same run is never bounded.
        let unlimited = try await plannedRun(defaults: Self.defaults(limit: ReasoningBudgetPolicy.unlimited))
        XCTAssertEqual(unlimited.kinds, marks)
        XCTAssertEqual(unlimited.budgets, [Int?](repeating: nil, count: marks.count))
    }

    @MainActor
    func testAChangedInstructionMakesThePassThatReadsItAPlanningPass() async throws {
        let tools = AgentRuntime.ClosureToolProvider(definitions: [
            .init(name: "read_file", description: "Read", permission: .readOnly),
        ]) { _, _ in .success("contents\n") }
        var state = AgentRuntime.AgentState(task: "Fix the parser")
        state.planningEnabledStorage = true
        state.planCreatedStorage = true
        state.tasks = [.init(id: UUID(), title: "Fix the bug", status: .running)]
        let loop = AgentRuntime.AgentLoop(toolRuntime: try .init(providers: [tools]), initialState: state)
        let context = AgentRuntime.ToolExecutionContext(taskID: state.id, permissionProfile: [.readOnly])
        var kinds: [AgentReasoningBudgetKind?] = []
        var passes = 0
        var pending = false
        let adapter = AgentTurnAdapter(generate: { _ in
            kinds.append(AgentPassScope.current?.reasoningBudgetKind)
            passes += 1
            if passes == 2 { pending = true }          // the user writes while the second pass runs
            return passes < 5 ? Self.pass(calls: [Self.call("read_file")]) : Self.pass(text: "Done.")
        }, apply: { _ in }, finishPass: { _ in })
        _ = try await AgentTurnDriver.run(profile: .parent(backend: .mlx), adapter: adapter,
            authority: .init(dispatch: { call in await loop.execute(.init(call), context: context).content },
                steeringBoundary: {
                    guard pending else { return nil }
                    pending = false
                    return ChatController.steeringInstruction(["Use the compact layout"])
                },
                reasoningBudgetKind: { first, owner in
                    await loop.takeReasoningBudgetKind(firstPass: first, ownerInstruction: owner)
                }))
        XCTAssertEqual(kinds, [.plan, .step, .plan, .step, .step])
    }

    // MARK: No drafting code in thought

    func testCodeDraftDetectorCountsFencedLinesAndBlocksAsTheyEnd() {
        func drafted(_ text: String) -> Bool {
            var detector = ReasoningCodeDraftDetector()
            return detector.consume(text)
        }
        let line = "let value = 1\n"
        XCTAssertEqual(AgentDiscipline.reasoningCodeLines, 6)
        XCTAssertEqual(AgentDiscipline.reasoningCodeBlocks, 2)
        XCTAssertFalse(drafted("```swift\n" + String(repeating: line, count: 6) + "```\n"), "Six lines are a quotation")
        XCTAssertTrue(drafted("```swift\n" + String(repeating: line, count: 7)), "The seventh line is a draft")
        XCTAssertFalse(drafted("```swift\n" + String(repeating: line, count: 6) + "let unfinished = 2"), "A line counts when it ends")
        XCTAssertFalse(drafted("I call ```parse()``` here.\n" + String(repeating: line, count: 20)), "Inline code opens no block")
        XCTAssertFalse(drafted(String(repeating: line, count: 40)), "Unfenced text is thought, however long")
        XCTAssertFalse(drafted("```\na\n```\n```\nb\n```\nplain\n"), "Two short blocks are allowed")
        XCTAssertTrue(drafted("```\na\n```\ntext\n```\nb\n```\n```python\n"), "A third block is one too many")
        XCTAssertTrue(drafted("  ~~~\n" + String(repeating: line, count: 7)), "Tilde fences and indentation count")

        // The verdict arrives with the piece that ends the seventh line, however the text is cut.
        let draft = "Plan:\n```swift\n" + String(repeating: line, count: 9)
        let seventhLineEnd = ("Plan:\n```swift\n" + String(repeating: line, count: 7)).count
        var detector = ReasoningCodeDraftDetector()
        var consumed = 0
        var triggeredAt: Int?
        var rest = Substring(draft)
        while !rest.isEmpty {
            let piece = rest.prefix(3)
            rest = rest.dropFirst(3)
            consumed += piece.count
            if detector.consume(String(piece)) { triggeredAt = consumed; break }
        }
        let at = try? XCTUnwrap(triggeredAt)
        XCTAssertNotNil(at)
        XCTAssertTrue((seventhLineEnd..<seventhLineEnd + 3).contains(at ?? -1), "\(String(describing: at)) vs \(seventhLineEnd)")
    }

    /// Ids of the tracker fixtures: 100 opens a thought, 101 closes it, 7 is the
    /// limit's closing note, 8 and 9 the code-draft note, 10 the separator.
    private func budgetTracker(budget: Int?, codeGuard: Bool, inspection: ContextInspectionPass? = nil) -> ReasoningBudgetTracker? {
        let tracker = ReasoningBudgetPolicy.tracker(budget: budget, renderedSuffix: "<think>", isAgentPass: true,
            level: .medium, codeGuard: codeGuard, tags: { ([100], 101, false) }, encode: { text in
                text == ReasoningBudgetPolicy.closingNote ? [7]
                    : text == ReasoningBudgetPolicy.codeDraftClosingNote ? [8, 9] : [10]
            })
        tracker?.recordLimit(budget: budget, inspection: inspection)
        return tracker
    }

    /// An opening fence (id 2) and `lines` lines of code (ids 30…) the model wants to draft.
    private static func fencedDraft(lines: Int) -> [(id: Int, text: String)] {
        var draft: [(id: Int, text: String)] = [(2, "```swift\n")]
        for index in 0..<lines { draft.append((30 + index, "let step\(index) = \(index)\n")) }
        return draft
    }

    /// The GGUF sample loop in miniature: a forced token takes the place of the model's next one.
    private func decode(_ tracker: ReasoningBudgetTracker, model: [(id: Int, text: String)]) -> [Int] {
        var output: [Int] = []
        var next = 0
        while output.count < 96 {
            if let forced = tracker.nextForcedToken() {
                output.append(forced)
                tracker.observe(forced, text: tracker.readsReasoningText ? "" : nil)
                continue
            }
            guard next < model.count else { break }
            let token = model[next]
            next += 1
            output.append(token.id)
            tracker.observe(token.id, text: tracker.readsReasoningText ? token.text : nil)
        }
        return output
    }

    private func inspection() -> (recorder: ContextInspectionRecorder, pass: ContextInspectionPass) {
        let recorder = ContextInspectionRecorder(runID: UUID(), threadID: UUID())
        return (recorder, ContextInspectionPass(recorder: recorder, id: recorder.begin(backend: "GGUF")))
    }

    func testSevenLineFencedBlockClosesAnActingPassReasoningAtThatToken() throws {
        let (recorder, pass) = inspection()
        let tracker = try XCTUnwrap(budgetTracker(budget: 1_024, codeGuard: true, inspection: pass))
        // "I will fix it.", an opening fence, then nine lines of code the model wants to draft.
        var model: [(id: Int, text: String)] = [(1, "I will fix the parser.\n"), (2, "```swift\n")]
        for index in 0..<9 { model.append((11 + index, "let value\(index) = \(index)\n")) }
        let output = decode(tracker, model: model)
        // The closure follows the token that ends the seventh line; every token
        // produced before it is still there, and the model goes on after it.
        XCTAssertEqual(output, [1, 2, 11, 12, 13, 14, 15, 16, 17, 8, 9, 101, 10, 18, 19])
        let receipt = try XCTUnwrap(recorder.snapshot.passes.last)
        XCTAssertEqual(receipt.reasoningBudget, 1_024)
        XCTAssertEqual(receipt.reasoningCutAtToken, 9)
        XCTAssertEqual(receipt.reasoningEnd, .codeGuard)
        XCTAssertEqual(receipt.injectedTokenStart, 10)
        XCTAssertEqual(receipt.injectedTokenCount, 4)
        XCTAssertNil(ReasoningLimitReceipt.cutCaption([ReasoningLimitReceipt(GenerationPassMetrics(receipt))]),
                     "The message says \"cut at\" only for the limit")
    }

    func testAShortQuotationAndAPlanningPassAreNotCutByTheGuard() throws {
        // A two-line quotation in an acting pass: the model closes its own thought.
        let (quoted, quotedPass) = inspection()
        let acting = try XCTUnwrap(budgetTracker(budget: 1_024, codeGuard: true, inspection: quotedPass))
        var quotation: [(id: Int, text: String)] = [(1, "The failing line is:\n"), (2, "```swift\n"),
            (3, "let total = Int(value)\n"), (4, "return total\n"), (5, "```\n"), (6, "So I guard the conversion.\n"),
            (101, "</think>"), (20, "```swift\n")]
        for index in 0..<9 { quotation.append((30 + index, "let answer\(index) = \(index)\n")) }
        XCTAssertEqual(decode(acting, model: quotation), quotation.map(\.id), "Code in the answer is never the guard's business")
        XCTAssertNil(quoted.snapshot.passes.last?.reasoningCutAtToken)
        XCTAssertEqual(quoted.snapshot.passes.last?.reasoningEnd, .model)

        // A pass outside the plan/step split has no guard: only its limit ends it
        // (review R8 c: a planning pass now has the guard, see the native decode test).
        let (planned, plannedPass) = inspection()
        let planning = try XCTUnwrap(budgetTracker(budget: 1_024, codeGuard: false, inspection: plannedPass))
        XCTAssertFalse(planning.readsReasoningText)
        let draft = Self.fencedDraft(lines: 12)
        XCTAssertEqual(decode(planning, model: draft), draft.map(\.id))
        XCTAssertNil(planned.snapshot.passes.last?.reasoningCutAtToken)
        XCTAssertNil(planned.snapshot.passes.last?.reasoningEnd)

        // A third fenced block in an acting pass closes it where that block opens.
        let (third, thirdPass) = inspection()
        let blocks = try XCTUnwrap(budgetTracker(budget: 1_024, codeGuard: true, inspection: thirdPass))
        let three: [(id: Int, text: String)] = [(2, "```\n"), (3, "a\n"), (4, "```\n"), (5, "```\n"), (6, "b\n"), (7, "```\n"),
            (12, "```python\n"), (13, "print(1)\n")]
        XCTAssertEqual(decode(blocks, model: three), [2, 3, 4, 5, 6, 7, 12, 8, 9, 101, 10, 13])
        XCTAssertEqual(third.snapshot.passes.last?.reasoningEnd, .codeGuard)
        XCTAssertEqual(third.snapshot.passes.last?.reasoningCutAtToken, 7)
    }

    func testTheLimitStillEndsReasoningWithItsOwnNoteAndNoLimitIsNeverWatched() throws {
        let (recorder, pass) = inspection()
        let tracker = try XCTUnwrap(budgetTracker(budget: 4, codeGuard: true, inspection: pass))
        XCTAssertEqual(Array(decode(tracker, model: Self.fencedDraft(lines: 12)).prefix(7)), [2, 30, 31, 32, 7, 101, 10])
        XCTAssertEqual(recorder.snapshot.passes.last?.reasoningCutAtToken, 4)
        XCTAssertEqual(recorder.snapshot.passes.last?.reasoningEnd, .limit)

        // A draft seen on the very token that spends the limit is the limit's cut.
        let (both, bothPass) = inspection()
        let exact = try XCTUnwrap(budgetTracker(budget: 8, codeGuard: true, inspection: bothPass))
        XCTAssertEqual(Array(decode(exact, model: Self.fencedDraft(lines: 12)).prefix(11)),
                       [2, 30, 31, 32, 33, 34, 35, 36, 7, 101, 10])
        XCTAssertEqual(both.snapshot.passes.last?.reasoningEnd, .limit)

        // No limit: no tracker exists, so nothing can close the thought.
        XCTAssertNil(budgetTracker(budget: nil, codeGuard: true))
    }

    func testFixPassCanCompareThreeLongCodeBlocksAndStillClosesAtTheChosenLimit() throws {
        let quotation = Self.fencedDraft(lines: 10) + [(id: 50, text: "```\n")]
        let model = Array(repeating: quotation, count: 3).flatMap { $0 }
        for phase: AgentHarnessPhase in [.plan, .act, .fix] {
            let kind: AgentReasoningBudgetKind = phase == .plan ? .plan : .step
            let (recorder, pass) = inspection()
            let tracker = try XCTUnwrap(budgetTracker(budget: 4_096,
                codeGuard: AgentReasoningDiscipline.guardsCode(kind: kind, phase: phase), inspection: pass))
            let output = decode(tracker, model: model)
            if phase == .fix {
                XCTAssertEqual(output, model.map(\.id))
                XCTAssertNil(recorder.snapshot.passes.last?.reasoningEnd)
                for _ in model.count..<4_096 { tracker.observe(70, text: nil) }
                XCTAssertEqual(tracker.nextForcedToken(), 7)
                XCTAssertEqual(recorder.snapshot.passes.last?.reasoningEnd, .limit)
                XCTAssertEqual(recorder.snapshot.passes.last?.reasoningCutAtToken, 4_096)
            } else {
                XCTAssertEqual(Array(output.prefix(12)), Array(model.prefix(8).map(\.id)) + [8, 9, 101, 10])
                XCTAssertEqual(recorder.snapshot.passes.last?.reasoningEnd, .codeGuard)
            }
        }
    }

    func testNativePipelinedDecodeClosesAnActingPassAtTheCodeDraftAndKeepsEveryToken() async throws {
        typealias Token = N31ReasoningTokenizer
        // A fence, then code lines for as long as the model is allowed to go on.
        let script = [Token.fence] + Array(repeating: Token.codeLine, count: 32)
        var closed = [Token.fence] + Array(repeating: Token.codeLine, count: 7)
        closed += [Token.draftNote, Token.close, Token.tail]
        closed += Array(repeating: Token.codeLine, count: 3)
        let uncut = [Token.fence] + Array(repeating: Token.codeLine, count: 13)
        let cases: [(kind: AgentReasoningBudgetKind?, phase: AgentHarnessPhase?, expected: [Int], end: AgentReasoningEnd?, cut: Int?)] = [
            // Review R8 (c): drafting a file in the thought is waste in a planning pass too.
            (.step, .act, closed, .codeGuard, 8), (.plan, .plan, closed, .codeGuard, 8),
            (.step, .fix, uncut, nil, nil), (nil, nil, uncut, nil, nil),
        ]
        for (kind, phase, expected, end, cut) in cases {
            for asynchronous in [false, true] {
                let recorder = ContextInspectionRecorder(runID: UUID(), threadID: UUID())
                let pass = ContextInspectionPass(recorder: recorder, id: recorder.begin(backend: "MLX"))
                let tokenizer = N31ReasoningTokenizer()
                let processor = try XCTUnwrap(ReasoningBudgetProcessor.make(budget: 64, tokenizer: tokenizer,
                    renderedSuffix: "<think>", base: nil, isAgentPass: true, level: .medium, kind: kind,
                    phase: phase, inspection: pass))
                let base = try TokenIterator(input: LMInput(tokens: MLXArray([Token.open])),
                    model: N31ScriptedModel(script: script), processor: processor,
                    sampler: GenerateParameters(temperature: 0).sampler(), prefillStepSize: 16, maxTokens: 14)
                var iterator = ContextInspectionTokenIterator(base, pass: pass,
                    decodeToken: { tokenizer.decode(tokenIds: [$0]) }, renderedSuffix: "<think>")
                var tokens: [Int] = []
                while let token = asynchronous ? await iterator.nextAsync() : iterator.next() { tokens.append(token) }
                iterator.finishGeneration()
                let label = "\(phase?.rawValue ?? "none") async=\(asynchronous)"
                XCTAssertEqual(tokens, expected, label)
                let receipt = try XCTUnwrap(recorder.snapshot.passes.last)
                XCTAssertEqual(receipt.reasoningEnd, end, label)
                XCTAssertEqual(receipt.reasoningCutAtToken, cut, label)
                XCTAssertEqual(receipt.reasoningBudget, 64, label)
                if end == .codeGuard {
                    XCTAssertEqual(receipt.reasoningTokens, 8, label)
                    XCTAssertEqual(receipt.injectedTokens, 3, label)
                    XCTAssertEqual(receipt.answerTokens, 3, label)
                }
            }
        }
    }

    // MARK: Receipts and the texts that describe them

    @MainActor
    func testRuntimeDetailsNameTheLimitThatAppliedAndWhyReasoningEnded() throws {
        func rows(_ kind: AgentReasoningBudgetKind?, budget: Int, tokens: Int, cut: Int?, end: AgentReasoningEnd?) throws
            -> (row: GenerationMetricsPresentation.Row, metrics: GenerationPassMetrics) {
            var pass = ContextPassInspection(id: UUID(), number: 1, backend: "MLX")
            pass.reasoningBudget = budget; pass.reasoningTokens = tokens
            pass.reasoningCutAtToken = cut; pass.reasoningEnd = end; pass.reasoningBudgetKind = kind
            // What is shown is what was saved with the run.
            let run = GenerationRunMetrics(.init(runID: UUID(), threadID: UUID(), passes: [pass]))
            let saved = try JSONDecoder().decode(GenerationRunMetrics.self, from: JSONEncoder().encode(run))
            let row = try XCTUnwrap(GenerationMetricsPresentation.visibleRows(saved.passes[0]).first { $0.id == "limit" })
            return (row, saved.passes[0])
        }
        let planned = try rows(.plan, budget: 4_096, tokens: 4_110, cut: 4_096, end: .limit)
        XCTAssertEqual(planned.row.title, LocalizedStringKey("Reasoning limit · plan"))
        XCTAssertEqual(planned.row.value, String(localized: "\(4_096.formatted()) tokens · reached"))
        let acted = try rows(.step, budget: 1_024, tokens: 310, cut: 300, end: .codeGuard)
        XCTAssertEqual(acted.row.title, LocalizedStringKey("Reasoning limit · step"))
        XCTAssertEqual(acted.row.value, String(localized: "\(1_024.formatted()) tokens · closed at a code draft"))
        XCTAssertEqual(acted.metrics.reasoningBudgetKind, .step)
        XCTAssertEqual(acted.metrics.reasoningEnd, .codeGuard)
        let stepped = try rows(.step, budget: 1_024, tokens: 200, cut: nil, end: .model)
        XCTAssertEqual(stepped.row.title, LocalizedStringKey("Reasoning limit · step"))
        XCTAssertEqual(stepped.row.value, String(localized: "\(1_024.formatted()) tokens · not reached"))
        let unsplit = try rows(nil, budget: 8_192, tokens: 10, cut: nil, end: nil)
        XCTAssertEqual(unsplit.row.title, LocalizedStringKey("Reasoning limit"))

        // The saved pass carries a code for each fact a bench compares, never text.
        let json = try XCTUnwrap(JSONSerialization.jsonObject(with: JSONEncoder().encode(acted.metrics)) as? [String: Any])
        XCTAssertEqual(json["reasoningBudgetKind"] as? String, "step")
        XCTAssertEqual(json["reasoningEnd"] as? String, "code_guard")
        XCTAssertEqual(json["reasoningCutAtToken"] as? Int, 300)
        XCTAssertEqual(AgentReasoningEnd.allRawValues, ["model", "limit", "code_guard"])
        // A pass saved before this build has neither field and still reads.
        var old = json
        old["reasoningBudgetKind"] = nil; old["reasoningEnd"] = nil
        let decoded = try JSONDecoder().decode(GenerationPassMetrics.self, from: JSONSerialization.data(withJSONObject: old))
        XCTAssertNil(decoded.reasoningBudgetKind); XCTAssertNil(decoded.reasoningEnd)
        XCTAssertEqual(decoded.reasoningBudget, 1_024)

        // The run's trace says the same thing in one line per pass.
        XCTAssertEqual(AgentPassReasoning(thinkingEnabled: true, level: .medium, budget: 1_024, kind: .step).traceSummary,
                       "Agent reasoning: level=\(ReasoningStrength.medium.rawValue) budget=1024 kind=step")
        XCTAssertEqual(AgentPassReasoning(thinkingEnabled: true, level: .medium, budget: 4_096, kind: .plan).traceSummary,
                       "Agent reasoning: level=\(ReasoningStrength.medium.rawValue) budget=4096 kind=plan")
        XCTAssertEqual(AgentPassReasoning(thinkingEnabled: true, level: .medium, budget: 4_096).traceSummary,
                       "Agent reasoning: level=\(ReasoningStrength.medium.rawValue) budget=4096")
        XCTAssertEqual(AgentPassDiagnostic.reasoningSummary(tokens: 300, budget: 1_024, end: .codeGuard),
                       "reasoning: 300 tok, limit 1024, code guard")
        XCTAssertEqual(AgentPassDiagnostic.reasoningSummary(tokens: 1_030, budget: 1_024, end: .limit),
                       "reasoning: 1030 tok, limit 1024, cut")
        XCTAssertEqual(AgentPassDiagnostic.reasoningSummary(tokens: 200, budget: 1_024, end: .model),
                       "reasoning: 200 tok, limit 1024")
    }

    func testTheThinkingMenusStateTheNumbersThatAreApplied() {
        let provider = Self.provider
        for chosen in [256, 2_048, 4_096, 8_192, 20_000] {
            let defaults = Self.defaults(limit: chosen)
            // A pass that plans and one that acts are given the same number.
            XCTAssertEqual(Self.tokens(.plan, defaults: defaults), chosen)
            XCTAssertEqual(Self.tokens(.step, defaults: defaults), chosen)
            // The limit menu, the level rows and the caption name exactly that one number.
            XCTAssertEqual(ReasoningBudgetPolicy.limitSubtitle(chosen, tokensPerSecond: nil),
                String(localized: "Up to \(chosen) tokens per Agent step or Chat reply"))
            let summary = String(localized: "\(ReasoningBudgetPolicy.limitTitle(chosen)) per step")
            XCTAssertEqual(ReasoningBudgetPolicy.agentBudgetSummary(chosen), summary)
            for level in [ReasoningStrength.low, .medium, .high, .xhigh] {
                XCTAssertEqual(ReasoningBudgetPolicy.agentLevelHint(level: level, provider: provider,
                    tokensPerSecond: nil, defaults: defaults), summary, "A fixed limit applies to every level")
            }
        }
        // A time appears only with a measured speed, and it is the same time everywhere.
        let defaults = Self.defaults(limit: 4_096)
        XCTAssertEqual(ReasoningBudgetPolicy.agentLevelHint(level: .medium, provider: provider, tokensPerSecond: 5, defaults: defaults),
            String(localized: "\("4K") per step (~\(14) min)"))
        XCTAssertEqual(ReasoningBudgetPolicy.limitSubtitle(4_096, tokensPerSecond: 5),
            String(localized: "Up to ~\(14) min per Agent step or Chat reply"))
        for unmeasured in [nil, 0, -3, Double.nan, Double.infinity] as [Double?] {
            XCTAssertNil(ReasoningBudgetPolicy.minutes(4_096, tokensPerSecond: unmeasured))
            XCTAssertEqual(ReasoningBudgetPolicy.agentLevelHint(level: .medium, provider: provider,
                tokensPerSecond: unmeasured, defaults: defaults), String(localized: "\("4K") per step"))
        }
    }

    func testEveryNewReasoningTextIsTranslatedInAllEighteenLanguages() throws {
        let languages = ["ru", "de", "es", "fr", "it", "pt-BR", "nl", "pl", "uk", "tr",
                         "zh-Hans", "zh-Hant", "ja", "ko", "hi", "id", "vi", "th"]
        let keys = [
            // One number for planning and acting.
            "%@ per step",
            "%@ per step (~%lld min)",
            "Up to %lld tokens per Agent step or Chat reply",
            "Up to ~%lld min per Agent step or Chat reply",
            "Tokens per Agent step or Chat reply (256–131,072)",
            "A fixed limit ends reasoning after the selected number of tokens in each Agent step and Chat reply. Automatic keeps each model's own levels and leaves Chat thinking unchanged. No limit never cuts reasoning.",
            "Reasoning limit · plan",
            "Reasoning limit · step",
            "%@ tokens · closed at a code draft",
            // Review 1: the unsplit row of a Computer run, and a child whose context filled.
            "Up to ~%lld min per step",
            "Stuck: the context was full",
        ]
        func specifiers(_ text: String) -> [String] {
            var found: [String] = []
            var rest = Substring(text)
            while let percent = rest.firstIndex(of: "%") {
                let after = rest[rest.index(after: percent)...]
                let position = after.prefix { $0.isNumber || $0 == "$" }
                let kind = after.dropFirst(position.count)
                if kind.hasPrefix("lld") { found.append("lld") } else if kind.hasPrefix("@") { found.append("@") }
                rest = after
            }
            return found.sorted()
        }
        for language in languages {
            let bundle = try XCTUnwrap(Bundle.main.url(forResource: language, withExtension: "lproj").flatMap(Bundle.init(url:)), language)
            let url = try XCTUnwrap(bundle.url(forResource: "Localizable", withExtension: "strings"), language)
            let strings = try XCTUnwrap(PropertyListSerialization.propertyList(from: Data(contentsOf: url), format: nil) as? [String: String])
            if language == "id" {
                // Indonesian groups thousands with a dot.
                let hint = try XCTUnwrap(strings[keys[4]])
                XCTAssertTrue(hint.contains("131.072"), hint)
            }
            // The texts that described an acting pass's share are gone in every language.
            for retired in Self.retiredShareTexts {
                XCTAssertNil(strings[retired], language + ": " + retired)
            }
            for key in keys {
                let value = try XCTUnwrap(strings[key], language + ": " + key)
                XCTAssertFalse(value.isEmpty, language + ": " + key)
                XCTAssertNotEqual(value, key, language + ": " + key)
                // The same arguments, so no language can show a number the others do not.
                XCTAssertEqual(specifiers(value), specifiers(key), language + ": " + key)
            }
        }
    }

    /// N31 texts that described the per-step share; N37 removed them.
    private static let retiredShareTexts = [
        "%@ to plan, %@ per step",
        "%@ to plan (~%lld min), %@ per step (~%lld min)",
        "Up to %lld tokens to plan or per Chat reply, %lld per Agent step",
        "Up to ~%lld min to plan or per Chat reply, ~%lld min per Agent step",
        "Tokens to plan or per Chat reply (256–131,072); an Agent step gets a quarter, but at least 1,024 and never more than the limit",
        "A fixed limit ends reasoning after the selected number of tokens when the Agent plans and in each Chat reply; an Agent step that acts gets a quarter of it, but at least 1,024 tokens and never more than the limit. Automatic keeps each model's own levels and leaves Chat thinking unchanged. No limit never cuts reasoning.",
    ]

    // MARK: Review 1

    /// A failing test run as the terminal reports it: the list of failed tests leads.
    private static func failingRun(_ run: Int) -> (call: AgentRuntime.ToolCall, result: AgentRuntime.ToolResult) {
        let call = AgentRuntime.ToolCall(name: TerminalToolbox.toolName, arguments: ["command": .string("swift test")])
        let now = Date()
        return (call, AgentRuntime.ToolResult(callID: call.id, toolName: call.name,
            content: "[exit status 1]\nFailed tests (1):\n- CalcTests/testRun\(run) — boom\nlog\n",
            error: .providerFailure("the command ended with exit status 1"), startedAt: now, finishedAt: now,
            attempt: 1, wasTruncated: false, outcomeKind: .failed, providerWasInvoked: true, processMayHaveStarted: true))
    }

    /// R6: after the loop notice the model must diagnose, so the next pass is a planning pass.
    func testALoopNoticeMakesTheNextPassAPlanningPass() async throws {
        var state = AgentRuntime.AgentState(task: "Make the tests pass")
        state.planningEnabledStorage = true
        state.planCreatedStorage = true
        let store = AgentRuntime.StateStore(state: state)
        var kinds: [AgentReasoningBudgetKind?] = []
        kinds.append(await store.takeReasoningBudgetKind(firstPass: true, ownerInstruction: false))
        kinds.append(await store.takeReasoningBudgetKind(firstPass: false, ownerInstruction: false))
        var noticed: [Bool] = []
        for run in 1...3 {
            let entry = Self.failingRun(run)
            noticed.append(await store.recordToolExecution(entry.result, call: entry.call, forTaskID: state.id)
                .result.content.contains("Check loop:"))
            if run < 3 { kinds.append(await store.takeReasoningBudgetKind(firstPass: false, ownerInstruction: false)) }
        }
        XCTAssertEqual(noticed, [false, false, true])
        kinds.append(await store.takeReasoningBudgetKind(firstPass: false, ownerInstruction: false))
        kinds.append(await store.takeReasoningBudgetKind(firstPass: false, ownerInstruction: false))
        XCTAssertEqual(kinds, [.plan, .step, .step, .step, .plan, .step], "One planning pass after the notice, then acting again")

        // A delegated child (no plan tool) gets the same planning pass after its notice.
        let child = AgentRuntime.StateStore(state: AgentRuntime.AgentState(task: "Fix the failing tests"))
        var childKinds: [AgentReasoningBudgetKind] = []
        childKinds.append(await child.takeDelegatedReasoningBudgetKind(firstPass: true))
        childKinds.append(await child.takeDelegatedReasoningBudgetKind(firstPass: false))
        for run in 1...3 {
            let entry = Self.failingRun(run)
            _ = await child.recordToolExecution(entry.result, call: entry.call, forTaskID: UUID())
        }
        childKinds.append(await child.takeDelegatedReasoningBudgetKind(firstPass: false))
        childKinds.append(await child.takeDelegatedReasoningBudgetKind(firstPass: false))
        XCTAssertEqual(childKinds, [.plan, .step, .plan, .step])
    }

    /// R8 (d): a model that never calls update_plan is not marked as planning for the whole run.
    func testARunWithoutAPlanPlansOnlyItsFirstThreePasses() async throws {
        XCTAssertEqual(AgentDiscipline.planningPassesWithoutPlan, 3)
        var state = AgentRuntime.AgentState(task: "Write the calculator")
        state.planningEnabledStorage = true
        var store = AgentRuntime.StateStore(state: state)
        var kinds: [AgentReasoningBudgetKind?] = []
        kinds.append(await store.takeReasoningBudgetKind(firstPass: true, ownerInstruction: false))
        kinds.append(await store.takeReasoningBudgetKind(firstPass: false, ownerInstruction: false))
        // The count survives a restart of the run.
        let saved = try JSONEncoder().encode(await store.snapshot())
        store = AgentRuntime.StateStore(state: try JSONDecoder().decode(AgentRuntime.AgentState.self, from: saved))
        for _ in 0..<3 { kinds.append(await store.takeReasoningBudgetKind(firstPass: false, ownerInstruction: false)) }
        kinds.append(await store.takeReasoningBudgetKind(firstPass: false, ownerInstruction: true))
        kinds.append(await store.takeReasoningBudgetKind(firstPass: false, ownerInstruction: false))
        XCTAssertEqual(kinds, [.plan, .plan, .plan, .step, .step, .plan, .step],
                       "The fourth pass without a plan is a step; a changed instruction still plans once")
        XCTAssertEqual(AgentReasoningDiscipline.kind(firstPass: false, planExists: false, planReplaced: false,
                                                     ownerInstruction: false, passesBefore: 2), .plan)
        XCTAssertEqual(AgentReasoningDiscipline.kind(firstPass: false, planExists: false, planReplaced: false,
                                                     ownerInstruction: false, passesBefore: 3), .step)
    }

    /// R8 (a): a CR and an LF in two tokens end one line.
    func testACarriageReturnAndLineFeedInSeparateTokensEndOneLine() {
        func drafted(_ pieces: [String]) -> Bool {
            var detector = ReasoningCodeDraftDetector()
            return pieces.contains { detector.consume($0) }
        }
        XCTAssertFalse(drafted(["```\r", "\n", "a\r", "\n", "b\r", "\n", "c\r", "\n", "d\r", "\n", "```\r", "\n"]),
                       "A four-line block with CRLF split across tokens")
        XCTAssertFalse(drafted(["```\r\n", "a\r\n", "b\r\n", "c\r\n", "d\r\n", "```\r\n"]))
        let seven = ["```\r", "\n"] + (1...7).flatMap { ["l\($0)\r", "\n"] }
        XCTAssertTrue(drafted(seven), "Seven lines are still a draft")
        XCTAssertFalse(drafted(["```\r", "\n"] + (1...6).flatMap { ["l\($0)\r", "\n"] }))
        XCTAssertTrue(drafted(["```\n"] + (1...7).map { "l\($0)\r" }), "A bare CR still ends a line")
    }

    /// R8 (b): after a guard cut, a thought the model reopens is still bounded by the limit.
    func testAThoughtReopenedAfterAGuardCutIsStillBoundedByTheLimit() throws {
        let (recorder, pass) = inspection()
        let tracker = try XCTUnwrap(budgetTracker(budget: 14, codeGuard: true, inspection: pass))
        var model = Self.fencedDraft(lines: 7)
        model.append((100, "<think>"))
        for index in 0..<12 { model.append((40 + index, "more \(index)\n")) }
        let output = decode(tracker, model: model)
        XCTAssertEqual(Array(output.prefix(12)), [2, 30, 31, 32, 33, 34, 35, 36, 8, 9, 101, 10], "The guard closes the draft")
        // Reopened: 8 thought tokens and the 2 of the guard's note were counted; four more spend the limit of 14.
        XCTAssertEqual(Array(output.dropFirst(12).prefix(8)), [100, 40, 41, 42, 43, 7, 101, 10],
                       "The limit closes the reopened thought with its own note")
        XCTAssertEqual(Array(output.dropFirst(20)), Array(44..<52), "The model goes on after it")
        let receipt = try XCTUnwrap(recorder.snapshot.passes.last)
        XCTAssertEqual(receipt.reasoningEnd, .limit)
        XCTAssertEqual(receipt.reasoningCutAtToken, 14)
        XCTAssertEqual(receipt.injectedTokenStart, 9, "The first forced closure is the one recorded")
        XCTAssertFalse(tracker.readsReasoningText)
    }

    /// A Chat tracker with the fixture ids of `budgetTracker`; `agent` builds an Agent pass's.
    private func chatTracker(budget: Int?, agent: Bool = false, inspection: ContextInspectionPass? = nil) -> ReasoningBudgetTracker? {
        let tracker = ReasoningBudgetPolicy.tracker(budget: budget, renderedSuffix: "<think>", isAgentPass: agent,
            tags: { ([100], 101, false) }, encode: { text in text == ReasoningBudgetPolicy.closingNote ? [7] : [10] })
        tracker?.recordLimit(budget: budget, inspection: inspection)
        return tracker
    }

    /// The sample loop without a length cap: forced tokens replace the model's, which
    /// continues with its own sequence (the forced close does not change what it would say).
    private func run(_ tracker: ReasoningBudgetTracker, model: [Int]) -> [Int] {
        var output: [Int] = [], next = 0
        while next < model.count {
            if let forced = tracker.nextForcedToken() {
                output.append(forced); tracker.observe(forced); continue
            }
            output.append(model[next]); tracker.observe(model[next]); next += 1
        }
        return output
    }

    /// A Chat thought that keeps repeating one short span is closed as the limit closes
    /// it, with the same note, and the reply goes on to its answer.
    func testAChatThoughtThatKeepsRepeatingIsClosedAndTheAnswerFollows() throws {
        let (recorder, pass) = inspection()
        for budget in [nil, 16_384] as [Int?] {
            let tracker = try XCTUnwrap(chatTracker(budget: budget, inspection: pass))
            let progress = Array(1_000..<1_300)
            let loop = Array(repeating: [20, 21, 22], count: 400).flatMap { $0 }
            let output = run(tracker, model: progress + loop + [101] + Array(2_000..<2_050))
            let close = try XCTUnwrap(output.firstIndex(of: 7), "closed with the limit's note")
            XCTAssertEqual(Array(output[close..<close + 3]), [7, 101, 10])
            let repeated = close - progress.count
            XCTAssertGreaterThanOrEqual(repeated, AgentRepetitionStream.tokenShortPeriodCoverage)
            XCTAssertLessThanOrEqual(repeated, AgentRepetitionStream.tokenShortPeriodCoverage + 64, "caught soon after the span repeats")
            XCTAssertTrue(output.suffix(50).elementsEqual(2_000..<2_050), "the answer follows untouched")
            XCTAssertTrue(tracker.didForceRepetition)
            XCTAssertFalse(tracker.didForce, "the limit was not what closed it")
            XCTAssertEqual(recorder.snapshot.passes.last?.reasoningEnd, .repetition)
        }
    }

    /// A long thought that keeps making progress is never cut, even a very long one, and
    /// repeating rows in the visible answer are not inspected at all.
    func testALongProgressingThoughtAndARepeatingAnswerAreNeverCut() throws {
        let tracker = try XCTUnwrap(chatTracker(budget: nil))
        // 12,000 thought tokens, every span new; a repeated word here and there is progress.
        let thought = (0..<12_000).map { $0 % 50 == 0 ? 5 : 10_000 + $0 }
        let answer = Array(repeating: [30, 31, 32, 33], count: 2_000).flatMap { $0 }
        let output = run(tracker, model: thought + [101] + answer)
        XCTAssertEqual(output, thought + [101] + answer)
        XCTAssertFalse(tracker.didForceRepetition)
        XCTAssertEqual(tracker.end, .model)
    }

    /// Agent passes are unchanged: no tracker without a limit, and a limited one ignores
    /// repetition (the Agent's own repetition stop ends the pass instead).
    func testAnAgentThoughtKeepsItsOwnRepetitionStop() throws {
        XCTAssertNil(chatTracker(budget: nil, agent: true))
        let tracker = try XCTUnwrap(chatTracker(budget: 16_384, agent: true))
        let loop = Array(repeating: [20, 21, 22], count: 400).flatMap { $0 }
        XCTAssertEqual(run(tracker, model: loop), loop)
        XCTAssertFalse(tracker.didForceRepetition)
    }

    /// R7 (a): a Computer run without a project is not split, and its rows say so.
    func testAComputerRunWithoutAProjectIsNotShownASplitLimit() {
        let defaults = Self.defaults(limit: 4_096)
        XCTAssertEqual(ReasoningBudgetPolicy.agentLevelHint(level: .medium, provider: Self.provider,
            tokensPerSecond: 5, splits: false, defaults: defaults), String(localized: "Up to ~\(14) min per step"))
        XCTAssertNil(ReasoningBudgetPolicy.agentLevelHint(level: .medium, provider: Self.provider,
            tokensPerSecond: nil, splits: false, defaults: defaults), "Without a speed the row keeps the level's own text")
        for speed in [nil, 5] as [Double?] {
            let hint = ReasoningBudgetPolicy.agentLevelHint(level: .medium, provider: Self.provider,
                tokensPerSecond: speed, splits: false, defaults: defaults) ?? ""
            XCTAssertFalse(hint.contains("plan"), hint)
        }
        XCTAssertEqual(ReasoningBudgetPolicy.agentLevelHint(level: .medium, provider: Self.provider,
            tokensPerSecond: nil, splits: true, defaults: defaults), String(localized: "\("4K") per step"))
    }
}

private extension AgentReasoningEnd {
    /// The codes a saved pass may carry, spelled as a bench reads them.
    static var allRawValues: [String] { [AgentReasoningEnd.model, .limit, .codeGuard].map(\.rawValue) }
}

/// One Thinking menu sets the reasoning limit for Agent steps and Chat replies.
/// Migration carries a fixed limit into each chat's level once.
@MainActor
final class ThinkingOneMenuTests: XCTestCase {
    /// A model the app limits: its template takes no effort word.
    private static let limited = ModelRuntimeProvider(format: .mlx, packageFormat: .mlxSafetensors, kind: .llm,
        capabilities: ModelCapabilities(thinkingControl: .declared))
    /// A model whose template takes the effort word (as gpt-oss and Qwen3.8 on MLX).
    private static let effort = ModelRuntimeProvider(format: .mlx, packageFormat: .mlxSafetensors, kind: .llm,
        capabilities: ModelCapabilities(thinkingControl: .declared, reasoningEffortControl: .declared,
                                        reasoningStrengths: [.low, .medium, .xhigh]))
    private static let table: [(ReasoningStrength, Int?, String)] = [
        (.minimal, 2_048, "Minimal · 2K"), (.low, 4_096, "Low · 4K"), (.medium, 8_192, "Medium · 8K"),
        (.high, 16_384, "High · 16K"), (.xhigh, nil, "Extra High · No limit"),
    ]

    private func agentTokens(_ level: ReasoningStrength, kind: AgentReasoningBudgetKind?,
                             provider: ModelRuntimeProvider = limited, defaults: UserDefaults) -> Int? {
        let capture = AgentPassCapture()
        capture.reasoningBudgetKind = kind
        return AgentPassScope.$current.withValue(capture) {
            ReasoningBudgetPolicy.agentTokens(thinkingEnabled: true, level: level, provider: provider, defaults: defaults)
        }
    }

    /// High (16K) in a 16K or 8K window: the thought would end only when the
    /// window does, with no answer. The Chat limit closes it while the reply
    /// still has room to answer; a limit that fits, and no limit, are unchanged.
    func testAChatThoughtLimitThatOutgrowsTheWindowStillLeavesRoomForTheAnswer() {
        XCTAssertEqual(ReasoningBudgetPolicy.fittedChatTokens(16_384, outputLimit: 16_384 - 90), 16_384 - 90 - 1_024)
        XCTAssertEqual(ReasoningBudgetPolicy.fittedChatTokens(16_384, outputLimit: 8_192 - 90), 8_192 - 90 - 1_024)
        XCTAssertEqual(ReasoningBudgetPolicy.fittedChatTokens(8_192, outputLimit: 16_384 - 90), 8_192)
        XCTAssertEqual(ReasoningBudgetPolicy.fittedChatTokens(2_048, outputLimit: 1_000), 500)
        XCTAssertEqual(ReasoningBudgetPolicy.fittedChatTokens(2_048, outputLimit: 1), 1)
        XCTAssertEqual(ReasoningBudgetPolicy.fittedChatTokens(4_096, outputLimit: nil), 4_096)
        XCTAssertNil(ReasoningBudgetPolicy.fittedChatTokens(nil, outputLimit: 8_000), "No limit stays no limit")
    }

    func testEveryLevelIsOneThoughtInAnAgentStepAndAChatReply() {
        let defaults = MemoryOnlyTestDefaults()
        XCTAssertEqual(ReasoningStrength.allCases, [.none, .minimal, .low, .medium, .high, .xhigh])
        for (level, tokens, label) in Self.table {
            XCTAssertEqual(level.thoughtTokens, tokens, "\(level)")
            for kind in [AgentReasoningBudgetKind.plan, .step, nil] {
                XCTAssertEqual(agentTokens(level, kind: kind, defaults: defaults), tokens, "\(level) \(String(describing: kind))")
            }
            XCTAssertEqual(ReasoningBudgetPolicy.chatTokens(thinkingEnabled: true, level: level, provider: Self.limited,
                                                            defaults: defaults), tokens, "Chat reply, \(level)")
            XCTAssertEqual(ThinkingMenu.label(level, provider: Self.limited, defaults: defaults), label)
            XCTAssertEqual(ThinkingMenu.plainLabel(level), label)
        }
        XCTAssertEqual(ThinkingMenu.hint(.low, provider: Self.limited, agentLike: true, defaults: defaults), "4K per step")
        XCTAssertEqual(ThinkingMenu.hint(.low, provider: Self.limited, agentLike: false, defaults: defaults), "4K per reply")
        XCTAssertEqual(ThinkingMenu.hint(.xhigh, provider: Self.limited, agentLike: false, defaults: defaults), "No limit")
        XCTAssertEqual(ThinkingMenu.rowTitle(.minimal, provider: Self.limited, agentLike: true, defaults: defaults),
                       "Minimal · 2K per step")
        XCTAssertEqual(ThinkingMenu.caption(.low, provider: Self.limited, agentLike: false, tokensPerSecond: 15,
                                            defaults: defaults), "Up to ~5 min per reply")
        XCTAssertEqual(ThinkingMenu.caption(.xhigh, provider: Self.limited, agentLike: true, tokensPerSecond: 5,
                                            defaults: defaults), "One step can take an hour or more.")
        XCTAssertNil(ReasoningBudgetPolicy.chatTokens(thinkingEnabled: false, level: .low, provider: Self.limited, defaults: defaults))
        XCTAssertNil(ReasoningBudgetPolicy.chatTokens(thinkingEnabled: true, level: .none, provider: Self.limited, defaults: defaults))
        // The same six rows in every mode.
        XCTAssertEqual(ThinkingMenu.levels(provider: Self.limited), ReasoningStrength.allCases)
        for mode in [ComposerWorkMode.chat, .agent, .computer] {
            XCTAssertEqual(ComposerThinkingPresentation.make(provider: Self.limited, thinking: true, level: .low, mode: mode),
                           .effort(.low, ReasoningStrength.allCases))
        }
    }

    /// Decision (a), 23 Nov: one rule for every model the app can limit. A
    /// model that takes the effort word offers its own words plus Minimal,
    /// each with the level's number; Onyx and external workers do not.
    func testAModelThatTakesTheEffortWordGetsTheLevelsNumberToo() {
        let defaults = MemoryOnlyTestDefaults()
        XCTAssertTrue(ReasoningBudgetPolicy.limitsThought(Self.effort))
        for (level, tokens, label) in Self.table {
            for kind in [AgentReasoningBudgetKind.plan, .step, nil] {
                XCTAssertEqual(agentTokens(level, kind: kind, provider: Self.effort, defaults: defaults), tokens, "\(level)")
            }
            XCTAssertEqual(ReasoningBudgetPolicy.chatTokens(thinkingEnabled: true, level: level, provider: Self.effort,
                                                            defaults: defaults), tokens, "Chat reply, \(level)")
            XCTAssertEqual(ThinkingMenu.label(level, provider: Self.effort, defaults: defaults), label)
        }
        XCTAssertEqual(ThinkingMenu.hint(.low, provider: Self.effort, agentLike: false, defaults: defaults), "4K per reply")
        XCTAssertEqual(ThinkingMenu.levels(provider: Self.effort), [.minimal, .low, .medium, .xhigh],
                       "Its own words, and Minimal")
        XCTAssertEqual(ComposerThinkingPresentation.make(provider: Self.effort, thinking: true, level: .minimal, mode: .chat),
                       .effort(.minimal, [.none, .minimal, .low, .medium, .xhigh]))
        let external = ModelRuntimeProvider(format: .mlx, packageFormat: .mlxSafetensors, kind: .llm,
            capabilities: ModelCapabilities(thinkingControl: .declared, reasoningEffortControl: .declared,
                                            reasoningStrengths: [.low, .medium, .xhigh]), externalMLX: true)
        let onyx = ModelRuntimeProvider(format: .gguf, packageFormat: .gguf, kind: .llm, capabilities: ModelCapabilities(),
                                        promptFamily: .onyxATEM)
        for provider in [external, onyx] {
            XCTAssertFalse(ReasoningBudgetPolicy.limitsThought(provider))
            for level in ReasoningStrength.allCases {
                XCTAssertNil(ReasoningBudgetPolicy.chosenAgentTokens(thinkingEnabled: true, level: level, provider: provider,
                                                                     defaults: defaults), "\(level)")
                XCTAssertEqual(ThinkingMenu.label(level, provider: provider, defaults: defaults), level.displayName)
            }
            XCTAssertFalse(ThinkingMenu.levels(provider: provider).contains(.minimal))
        }
        XCTAssertFalse(onyx.selectableReasoningStrengths.contains(.minimal))
    }

    /// A chat with Medium and a fixed 4K limit migrates to Low, keeps the
    /// 4,096-token limit, and passes "low" to the template.
    func testAnEffortWordChatKeepsItsNumberAndItsWordFollowsTheRow() {
        let defaults = MemoryOnlyTestDefaults()
        defaults.set(4_096, forKey: ReasoningBudgetPolicy.limitKey)
        let thread = ChatThread(); thread.reasoningStrengthStorage = "medium"
        let declared = Self.effort.declaredReasoningStrengths
        func word(_ level: ReasoningStrength) -> String? {
            ThinkingModePolicy.runtimeAdditionalContext(thinkingEnabled: true, reasoningStrength: level,
                supportsReasoningEffort: true, declaredReasoningStrengths: declared)?["reasoning_effort"] as? String
        }
        let kinds: [AgentReasoningBudgetKind?] = [.plan, .step, nil]
        XCTAssertEqual(kinds.map { agentTokens(thread.reasoningStrength, kind: $0, provider: Self.effort, defaults: defaults) },
                       [4_096, 4_096, 4_096])
        XCTAssertEqual(word(thread.reasoningStrength), "medium")
        _ = ThinkingLevelMigration.run(threads: [thread], carriers: [], defaults: defaults)
        ThinkingLevelMigration.finish(defaults)
        XCTAssertEqual(thread.reasoningStrength, .low)
        XCTAssertEqual(kinds.map { agentTokens(thread.reasoningStrength, kind: $0, provider: Self.effort, defaults: defaults) },
                       [4_096, 4_096, 4_096], "plan, act and unmarked passes")
        // A fixing pass after a repetition is cut to at most 1K, before and after alike.
        let retry = AgentPassScope.$repetitionRetry.withValue(true) {
            ReasoningBudgetPolicy.chosenAgentTokens(thinkingEnabled: true, level: thread.reasoningStrength,
                                                    provider: Self.effort, defaults: defaults)
        }
        XCTAssertEqual(retry, 1_024)
        XCTAssertEqual(ReasoningBudgetPolicy.chatTokens(thinkingEnabled: true, level: thread.reasoningStrength,
                                                        provider: Self.effort, defaults: defaults), 4_096)
        XCTAssertEqual(word(thread.reasoningStrength), "low", "The effort word follows the row")
        XCTAssertEqual(word(.minimal), "low", "Minimal is sent as the lowest word the model declares")
        XCTAssertEqual(ThinkingMenu.label(thread.reasoningStrength, provider: Self.effort, defaults: defaults), "Low · 4K")
    }

    func testMinimalReachesATemplateOnlyAsAWordItDeclares() {
        XCTAssertEqual(ThinkingModePolicy.templateReasoningEffort(for: .minimal, declared: [.low, .medium, .xhigh]), "low")
        XCTAssertEqual(ThinkingModePolicy.templateReasoningEffort(for: .minimal, declared: [.medium, .high]), "medium")
        XCTAssertEqual(ThinkingModePolicy.templateReasoningEffort(for: .minimal, declared: [.minimal, .low]), "minimal")
        XCTAssertEqual(ThinkingModePolicy.templateWord(for: .minimal, declared: []), "low")
        XCTAssertEqual(ThinkingModePolicy.templateWord(for: .minimal, declared: [.medium, .high]), "medium")
        XCTAssertEqual(ThinkingModePolicy.templateWord(for: .high, declared: []), "high")
        let context = ThinkingModePolicy.runtimeAdditionalContext(thinkingEnabled: true, reasoningStrength: .minimal,
            supportsReasoningEffort: true, declaredReasoningStrengths: [.low, .medium, .xhigh])
        XCTAssertEqual(context?["reasoning_effort"] as? String, "low")
        let inkling = InklingToolProtocol.templateContext(strength: .minimal, declared: [])
        XCTAssertEqual(inkling["reasoning_effort"] as? String, "low")
    }

    func testAFixedLimitBecomesTheLevelThatThinksAsLong() {
        let cases: [(Int, ReasoningStrength?)] = [
            (2_048, .minimal), (4_096, .low), (8_192, .medium), (16_384, .high), (ReasoningBudgetPolicy.unlimited, .xhigh),
            (3_000, .minimal), (100_000, .high), (256, .minimal), (ReasoningBudgetPolicy.automaticLimit, nil),
        ]
        for (limit, level) in cases { XCTAssertEqual(ReasoningStrength.carrying(limit: limit), level, "\(limit)") }
    }

    private final class Carrier: ThinkingSettingsCarrier {
        var runSettingsData: Data?
        init(_ settings: ScheduledTaskRunSettings) { runSettingsData = try? settings.encoded() }
        var settings: ScheduledTaskRunSettings? { try? ScheduledTaskRunSettings.decode(runSettingsData) }
    }

    private func settings(_ thinking: ReasoningStrength?, frozen: Int?) -> ScheduledTaskRunSettings {
        var value = ScheduledTaskRunSettings()
        value.thinking = thinking?.rawValue
        value.reasoningLimit = frozen
        value.contextCapTokens = 0
        return value
    }

    /// Cover saved, recommended and default thinking choices, a chat with
    /// thinking disabled, and a scheduled task.
    func testFixedLimitMigratesEachChatsLevelOnce() throws {
        for (limit, level) in [(2_048, ReasoningStrength.minimal), (4_096, .low), (8_192, .medium), (16_384, .high),
                               (ReasoningBudgetPolicy.unlimited, .xhigh), (3_000, .minimal), (100_000, .high)] {
            let defaults = MemoryOnlyTestDefaults()
            defaults.set(limit, forKey: ReasoningBudgetPolicy.limitKey)
            let stored = ChatThread(); stored.reasoningStrengthStorage = "medium"
            let recommended = ChatThread(); recommended.reasoningStrengthStorage = "recommended:xhigh"
            let untouched = ChatThread()
            let off = ChatThread(); off.reasoningStrengthStorage = "off:medium"; off.thinkingEnabled = false
            let threads = [stored, recommended, untouched, off]
            let followsApp = Carrier(settings(.medium, frozen: nil))
            let ownFrozen = Carrier(settings(.high, frozen: 8_192))
            let leftToChat = Carrier(settings(nil, frozen: 8_192))
            let thinkingOff = Carrier(settings(ReasoningStrength.none, frozen: nil))
            let carriers: [any ThinkingSettingsCarrier] = [followsApp, ownFrozen, leftToChat, thinkingOff]

            XCTAssertTrue(ThinkingLevelMigration.run(threads: threads, carriers: carriers, defaults: defaults))
            ThinkingLevelMigration.finish(defaults)
            for thread in [stored, recommended, untouched] {
                XCTAssertEqual(thread.reasoningStrengthStorage, level.rawValue, "\(limit)")
                XCTAssertTrue(thread.thinkingEnabled)
            }
            XCTAssertEqual(off.reasoningStrengthStorage, "off:" + level.rawValue, "Off stays off and remembers the level")
            XCTAssertFalse(off.thinkingEnabled)
            XCTAssertEqual(ConversationReasoningSettings.rememberedLevel(off), level)
            XCTAssertEqual(followsApp.settings?.thinkingStrength, level)
            XCTAssertNil(followsApp.settings?.reasoningLimit)
            XCTAssertEqual(ownFrozen.settings?.thinkingStrength, .medium, "A task's own 8K is Medium")
            XCTAssertNil(ownFrozen.settings?.reasoningLimit)
            XCTAssertEqual(leftToChat.settings?.reasoningLimit, 8_192, "A task that leaves thinking to its chat keeps its limit")
            XCTAssertNil(leftToChat.settings?.thinking)
            XCTAssertEqual(thinkingOff.settings?.thinkingStrength, ReasoningStrength.none)
            XCTAssertEqual(ThinkingLevelMigration.newChatLevel(defaults), level, "New chats start where the owner was")
            XCTAssertEqual(defaults.object(forKey: ReasoningBudgetPolicy.limitKey) as? Int, ReasoningBudgetPolicy.automaticLimit)

            // A second launch: nothing changes, with the flag and without it.
            let before = threads.map(\.reasoningStrengthStorage) + carriers.map { $0.runSettingsData?.base64EncodedString() }
            XCTAssertFalse(ThinkingLevelMigration.run(threads: threads, carriers: carriers, defaults: defaults))
            defaults.removeObject(forKey: ThinkingLevelMigration.doneKey)
            XCTAssertFalse(ThinkingLevelMigration.run(threads: threads, carriers: carriers, defaults: defaults))
            XCTAssertEqual(threads.map(\.reasoningStrengthStorage) + carriers.map { $0.runSettingsData?.base64EncodedString() }, before)
        }
    }

    func testAutomaticChangesNothing() {
        let defaults = MemoryOnlyTestDefaults()
        let thread = ChatThread(); thread.reasoningStrengthStorage = "high"
        let task = Carrier(settings(.medium, frozen: nil))
        let data = task.runSettingsData
        XCTAssertFalse(ThinkingLevelMigration.run(threads: [thread], carriers: [task], defaults: defaults))
        XCTAssertEqual(thread.reasoningStrengthStorage, "high")
        XCTAssertEqual(task.runSettingsData, data)
        XCTAssertNil(ThinkingLevelMigration.defaultLevel(defaults))
        XCTAssertEqual(ThinkingLevelMigration.newChatLevel(defaults), .medium)
    }

    /// The display becomes "Low · 4K" and each pass still gets 4,096 tokens.
    func testAChatThatHadMediumUnderAFixed4KReadsLow4KAndThinksWith4K() {
        let defaults = MemoryOnlyTestDefaults()
        defaults.set(4_096, forKey: ReasoningBudgetPolicy.limitKey)
        let thread = ChatThread(); thread.reasoningStrengthStorage = "medium"
        let before = [AgentReasoningBudgetKind.plan, .step, nil].map {
            agentTokens(thread.reasoningStrength, kind: $0, defaults: defaults)
        }
        XCTAssertEqual(before, [4_096, 4_096, 4_096])
        _ = ThinkingLevelMigration.run(threads: [thread], carriers: [], defaults: defaults)
        ThinkingLevelMigration.finish(defaults)
        XCTAssertEqual(thread.reasoningStrength, .low)
        XCTAssertEqual(ThinkingMenu.label(thread.reasoningStrength, provider: Self.limited, defaults: defaults), "Low · 4K")
        for kind in [AgentReasoningBudgetKind.plan, .step, nil] {
            XCTAssertEqual(agentTokens(thread.reasoningStrength, kind: kind, defaults: defaults), 4_096, String(describing: kind))
        }
        XCTAssertEqual(ReasoningBudgetPolicy.chatTokens(thinkingEnabled: true, level: thread.reasoningStrength,
                                                        provider: Self.limited, defaults: defaults), 4_096)
    }

    func testAScheduledTaskFrozenWith8KReadsMedium8K() throws {
        var frozen = ScheduledTaskRunSettings()
        frozen.thinking = ReasoningStrength.high.rawValue
        frozen.reasoningLimit = 8_192
        let migrated = try XCTUnwrap(ThinkingLevelMigration.migrated(frozen, appLimit: ReasoningBudgetPolicy.automaticLimit))
        XCTAssertEqual(migrated.thinkingStrength, .medium)
        XCTAssertNil(migrated.reasoningLimit)
        let copy = ScheduledTaskCopy(language: Locale(identifier: "en"), calendar: .init(identifier: .gregorian))
        XCTAssertEqual(copy.thinking(.medium, binary: false, limit: ReasoningStrength.medium.thoughtTokens), "Medium · 8K")
        XCTAssertEqual(copy.thinking(.xhigh, binary: false, limit: ReasoningBudgetPolicy.unlimited), "Extra High · No limit")
        XCTAssertEqual(copy.title(ReasoningStrength.minimal), "Minimal")
        XCTAssertNil(ThinkingLevelMigration.migrated(migrated, appLimit: ReasoningBudgetPolicy.automaticLimit),
                     "A converted task stays as it is once the app-wide value is Automatic")
    }
}
