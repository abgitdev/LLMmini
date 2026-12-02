import Foundation
import XCTest
import MLX
import SwiftData
@testable import MLXLMCommon
import MLXLLM
import Tokenizers
@testable import LLMini

// A compaction leaves a prompt that is cheap to read again. The head
// (system text, tools, the conversation before the task, the task) stays
// byte-identical; what follows becomes one app-written session record and the
// last turns; a cache that cannot rewind goes back to a checkpoint at the end
// of the head instead of token 0.

/// A transcript in the shape the MLX Agent loop keeps it.
private enum N33Transcript {
    static let task = "Build the calculator and its tests."
    static let longFile = (1...120).map { "let value\($0) = \($0)" }.joined(separator: "\n") + "\n"

    static func call(_ name: String, _ id: String, _ arguments: [String: JSONValue]) -> ToolCall {
        ToolCall(function: .init(name: name, arguments: arguments), id: id)
    }

    static func result(_ id: String, _ status: String, _ body: String) -> String {
        "[tool-result ref=\(id) status=\(status) digest=0]\n" + body
    }

    static func turn(_ call: ToolCall, _ status: String, _ body: String, prose: String = "") -> [Chat.Message] {
        [.assistant(prose, toolCalls: [call]), .tool(result(call.id!, status, body), id: call.id!)]
    }

    /// History before the task, the task with the planner's reminder, eleven
    /// turns, one instruction from the user and one app nudge.
    static func messages() -> [Chat.Message] {
        var messages: [Chat.Message] = [.user("What is in this folder?"), .assistant("A Swift package."),
                                        .user(task + "\n\n" + AgentPlanning.reminder)]
        messages += turn(call("update_plan", "p1", ["plan": .array([.object(["step": .string("Build"), "status": .string("in_progress")])])]),
                         "completed", "[{\"status\":\"in_progress\",\"step\":\"Build\"}]")
        messages += turn(call("write_file", "w1", ["path": .string("Sources/A.swift"), "content": .string(longFile)]),
                         "completed", "OK: wrote Sources/A.swift")
        messages += turn(call("terminal", "t1", ["command": .string("swift build")]), "failed",
                         "Error: Tool failed: the command ended with exit status 1\nDiagnostic:\n[exit status 1]\nBuild failed: 1 error\nSources/A.swift:3:1: error: cannot find 'x' in scope"
                            + "\n\n" + AgentPlanning.planHeader + "- [in_progress] Build")
        messages.append(.user("Please also add a test for division."))
        for index in 1...5 {
            messages += turn(call("edit_file", "e\(index)", ["path": .string("Sources/A.swift"),
                "old_string": .string("value\(index)"), "new_string": .string("number\(index)")]),
                "completed", "OK: file Sources/A.swift updated")
        }
        messages += turn(call("read_file", "r1", ["path": .string("Sources/B.swift")]), "completed", "[Sources/B.swift · lines 1-1]\n1 | let b = 1")
        messages.append(.user(AgentTurnDriver.continuationNudge))
        messages += turn(call("write_file", "w2", ["path": .string("Tests/ATests.swift"), "content": .string(longFile)]),
                         "completed", "OK: wrote Tests/ATests.swift")
        messages += turn(call("terminal", "t2", ["command": .string("swift test")]), "failed",
                         "Failing tests:\n- ATests.testDivide: XCTAssertEqual failed: (\"1\") is not equal to (\"2\")")
        return messages
    }

    static func calls(_ message: Chat.Message) -> [ToolCall] {
        let generated = DefaultMessageGenerator().generate(message: message)["tool_calls"]
        guard let generated, let data = try? JSONSerialization.data(withJSONObject: generated) else { return [] }
        return (try? JSONDecoder().decode([ToolCall].self, from: data)) ?? []
    }

    static func string(_ call: ToolCall, _ key: String) -> String? {
        if case .string(let text)? = call.function.arguments[key] { return text }
        return nil
    }

    /// A tokenizer stand-in: four bytes a token, arguments included.
    static func tokens(_ messages: [Chat.Message]) -> Int {
        messages.reduce(0) { total, message in
            total + (message.content.utf8.count + calls(message).reduce(0) { $0 + (string($1, "content")?.utf8.count ?? 0) }) / 4 + 4
        }
    }
}

final class N33SessionRecordTests: XCTestCase {
    @MainActor
    private func compact(_ messages: [Chat.Message], placement: AgentSessionRecord.Placement, number: Int = 1,
                         target: Int = 100_000, hardLimit: Int? = nil, softLimit: Int? = nil,
                         measure: (@MainActor ([Chat.Message]) async throws -> Int?)? = nil) async throws
        -> AgentSessionRecordOutcome<Chat.Message>? {
        try await AgentMeasuredTranscriptPolicy.compactToSessionRecord(messages, task: N33Transcript.task, number: number,
            placement: placement, target: target, hardLimit: hardLimit, softLimit: softLimit,
            measure: measure ?? { N33Transcript.tokens($0) })
    }

    /// Gives the candidates their sizes in the order they are measured.
    @MainActor
    private final class Sizes {
        let sizes: [Int]
        var measured: [Int] = []
        init(_ sizes: [Int]) { self.sizes = sizes }
        func measure(_: [Chat.Message]) -> Int? {
            let size = sizes[min(measured.count, sizes.count - 1)]
            measured.append(size)
            return size
        }
    }

    private func rewritten(_ outcome: AgentSessionRecordOutcome<Chat.Message>?, file: StaticString = #filePath, line: UInt = #line)
        throws -> (messages: [Chat.Message], plan: AgentSessionRecord.Plan) {
        guard case .rewrite(let messages, _, let plan)? = outcome else {
            XCTFail("expected a rewrite, got \(String(describing: outcome))", file: file, line: line)
            throw CancellationError()
        }
        return (messages, plan)
    }

    func testTheTargetIsTwelveThousandTokensOrAFifthOfTheWindow() {
        XCTAssertEqual(AgentSessionRecord.targetTokens(window: 32_768), 12_000)
        XCTAssertEqual(AgentSessionRecord.targetTokens(window: 65_536), 13_107)
        XCTAssertEqual(AgentSessionRecord.targetTokens(window: 262_144), 52_428)
    }

    func testTheRecordHasItsOwnMessageForQwenAndGemma4AndSitsBehindTheTaskElsewhere() {
        XCTAssertEqual(AgentSessionRecord.Placement.nativeMLX(architecture: "qwen3_5_moe"), .ownMessage)
        XCTAssertEqual(AgentSessionRecord.Placement.nativeMLX(architecture: "qwen3"), .ownMessage)
        XCTAssertEqual(AgentSessionRecord.Placement.nativeMLX(architecture: "gemma4_unified_text"), .ownMessage)
        XCTAssertEqual(AgentSessionRecord.Placement.nativeMLX(architecture: "mistral3"), .behindTask)
        XCTAssertEqual(AgentSessionRecord.Placement.nativeMLX(architecture: "gemma3"), .behindTask)
        XCTAssertEqual(AgentSessionRecord.Placement.nativeMLX(architecture: nil), .behindTask)
    }

    /// The head is byte-identical; the record follows the task; the last four
    /// turns, the user's instruction and nothing else follow the record.
    @MainActor
    func testACompactionKeepsTheHeadAndLeavesARecordAndTheLastTurns() async throws {
        let original = N33Transcript.messages()
        let (compacted, plan) = try rewritten(try await compact(original, placement: .ownMessage))
        // The head: the conversation before the task and the task, exactly.
        for index in 0..<3 {
            XCTAssertEqual(compacted[index].role, original[index].role)
            XCTAssertEqual(compacted[index].content, original[index].content, "head message \(index)")
        }
        XCTAssertEqual(AgentMeasuredTranscriptPolicy.stableHead(compacted, task: N33Transcript.task)?.map(\.content),
                       original.prefix(3).map(\.content))
        // The record: an app message of its own right after the task.
        let record = compacted[3]
        XCTAssertEqual(record.role, .user)
        XCTAssertTrue(record.content.hasPrefix("[LLMmini session record 1: written by the app"), record.content)
        XCTAssertTrue(record.content.contains("not by the user"))
        XCTAssertTrue(record.content.contains("The task above and the user's own instructions keep their priority"))
        XCTAssertTrue(record.content.contains("Earlier exchanges: 7 tool calls (edit_file 4, terminal 1, update_plan 1, write_file 1)."), record.content)
        let hash = AgentSessionRecord.fileFacts(N33Transcript.longFile).hash
        XCTAssertTrue(record.content.contains("- Sources/A.swift — written 120 lines, sha256 \(hash); edited 4 times"), record.content)
        XCTAssertTrue(record.content.contains("Last build check: `swift build` → failed"), record.content)
        XCTAssertTrue(record.content.contains("Build failed: 1 error"), record.content)
        XCTAssertTrue(record.content.contains("Plan when the context was compacted:\n- [in_progress] Build"), record.content)
        XCTAssertTrue(record.content.contains("Earlier errors (newest last):\n- terminal `swift build`"), record.content)
        XCTAssertFalse(record.content.contains(AgentPlanning.planHeader), "the record never looks like a plan delivery")
        // What follows: the user's instruction, then the last four turns.
        XCTAssertEqual(compacted[4].content, "Please also add a test for division.")
        let tail = Array(compacted.dropFirst(5))
        XCTAssertEqual(tail.count, 8)
        XCTAssertEqual(tail.compactMap { N33Transcript.calls($0).first?.id }, ["e5", "r1", "w2", "t2"])
        XCTAssertEqual(Array(tail.suffix(2)).map(\.content), Array(original.suffix(2)).map(\.content), "the newest turn is as it was")
        XCTAssertFalse(compacted.contains { $0.content == AgentTurnDriver.continuationNudge }, "an app nudge is not kept")
        // A written file is a reference in its call: path, line count, hash.
        let written = try XCTUnwrap(tail.lazy.flatMap(N33Transcript.calls).first { $0.id == "w2" })
        XCTAssertEqual(N33Transcript.string(written, "path"), "Tests/ATests.swift")
        XCTAssertEqual(N33Transcript.string(written, "content"),
            "[not repeated after compaction: 120 lines, sha256 \(hash); this call wrote them and the file is on disk; read_file it if you need the text]")
        XCTAssertEqual(plan.keptTurns, 4)
        XCTAssertEqual(plan.droppedCalls, 7)
        XCTAssertLessThan(N33Transcript.tokens(compacted), N33Transcript.tokens(original) / 2)
    }

    /// Templates that may insist on alternating roles: the record is behind
    /// the task text, and the head still ends at the task.
    @MainActor
    func testBehindTheTaskTheTaskTextStaysAndTheHeadIsFoundAgain() async throws {
        let original = N33Transcript.messages()
        let (compacted, plan) = try rewritten(try await compact(original, placement: .behindTask))
        XCTAssertEqual(compacted.prefix(2).map(\.content), original.prefix(2).map(\.content))
        XCTAssertEqual(compacted[2].content, original[2].content + "\n\n" + plan.record)
        XCTAssertTrue(AgentPlanning.containsTask(compacted[2].content, task: N33Transcript.task))
        XCTAssertEqual(AgentMeasuredTranscriptPolicy.stableHead(compacted, task: N33Transcript.task)?.last?.content, original[2].content)
        XCTAssertEqual(compacted[3].content, "Please also add a test for division.", "no second user message for the record")
    }

    /// Two compactions: the head never changes, and the second record carries
    /// what the first one knew.
    @MainActor
    func testASecondCompactionKeepsTheHeadAndCarriesTheFirstRecordForward() async throws {
        for placement in [AgentSessionRecord.Placement.ownMessage, .behindTask] {
            let original = N33Transcript.messages()
            var messages = try rewritten(try await compact(original, placement: placement)).messages
            for index in 3...5 {
                messages += N33Transcript.turn(N33Transcript.call("terminal", "x\(index)", ["command": .string("swift test")]),
                    "failed", "Failing tests:\n- ATests.testDivide: XCTAssertEqual failed")
            }
            let (second, plan) = try rewritten(try await compact(messages, placement: placement, number: 2))
            XCTAssertEqual(AgentMeasuredTranscriptPolicy.stableHead(second, task: N33Transcript.task)?.map(\.content),
                           original.prefix(3).map(\.content), "\(placement)")
            XCTAssertTrue(plan.record.hasPrefix("[LLMmini session record 2:"), plan.record)
            XCTAssertTrue(plan.record.contains("Earlier exchanges: 10 tool calls"), plan.record)
            let hash = AgentSessionRecord.fileFacts(N33Transcript.longFile).hash
            XCTAssertTrue(plan.record.contains("- Sources/A.swift — written 120 lines, sha256 \(hash); edited 5 times"), plan.record)
            XCTAssertTrue(plan.record.contains("Files read earlier (read them again if you need their text): Sources/B.swift"), plan.record)
            XCTAssertTrue(plan.record.contains("Plan when the context was compacted:\n- [in_progress] Build"), "the plan survives a second compaction")
            XCTAssertEqual(second.filter { $0.content.contains("[LLMmini session record") }.count, 1, "one record, never two")
            XCTAssertEqual(AgentSessionRecord.render(AgentSessionRecord.parse(plan.record), number: 2, planIsKept: false), plan.record,
                           "a record reads back to itself")
        }
    }

    /// Below the window, a history no record brings to the target is not
    /// rewritten; at the window the smallest record that fits is taken.
    @MainActor
    func testACompactionThatCannotReachTheTargetWaitsForTheWindow() async throws {
        let original = N33Transcript.messages()
        let measure: @MainActor ([Chat.Message]) async throws -> Int? = { 20_000 + $0.count * 10 }
        guard case .retain(let smallest, let target)? = try await compact(original, placement: .ownMessage,
            target: 12_000, measure: measure) else { return XCTFail("a soft trigger must not rewrite") }
        XCTAssertEqual(target, 12_000)
        let leanest = try XCTUnwrap(smallest)
        XCTAssertGreaterThan(leanest, 12_000)
        let hard = try rewritten(try await compact(original, placement: .ownMessage, target: 12_000, hardLimit: 30_000, measure: measure))
        XCTAssertEqual(hard.plan.keptTurns, 1, "the smallest candidate")
        let none = try await compact(original, placement: .ownMessage, target: 12_000, hardLimit: leanest, measure: measure)
        XCTAssertNil(none, "nothing fits under the limit: the projection takes over")
        XCTAssertTrue(AgentMeasuredTranscriptPolicy.sessionRecordRetained(smallest: leanest, target: 12_000, prompt: 55_000)
            .hasPrefix("Working context retained: a compaction would still leave"))
    }

    /// Below the window, where one full answer fits, the smallest record is taken
    /// when it lands at or under the soft limit although it misses the target; a
    /// record at or under the target still comes first, and at the window the
    /// soft limit plays no part.
    @MainActor
    func testBelowTheWindowTheSmallestRecordUnderTheSoftLimitIsTaken() async throws {
        let original = N33Transcript.messages()
        let plans = try XCTUnwrap(AgentSessionRecord.plans(rows: AgentMeasuredTranscriptPolicy.sessionRecordRows(original),
                                                           task: N33Transcript.task, number: 1))
        XCTAssertGreaterThanOrEqual(plans.count, 3)
        // The live case: every candidate over the 12,000 target, the leanest 13,221,
        // and not the last one measured.
        let leanest = plans.count / 2
        let mixed = plans.indices.map { $0 == leanest ? 13_221 : 13_221 + 300 * ($0 + 1) }

        // At the soft limit, inclusive: the smallest candidate is taken.
        for softLimit in [14_848, 13_221] {
            let taken = Sizes(mixed)
            guard case .rewrite(_, let tokens, let plan)? = try await compact(original, placement: .behindTask, target: 12_000,
                softLimit: softLimit, measure: { taken.measure($0) }) else {
                return XCTFail("soft limit \(softLimit): expected the smallest record")
            }
            XCTAssertEqual(tokens, 13_221)
            XCTAssertEqual(plan, plans[leanest], "the smallest, not the last")
            XCTAssertNotEqual(plan, plans.last)
            XCTAssertEqual(taken.measured, mixed, "every candidate is measured first")
        }

        // The leanest one token over the soft limit, or no soft limit: kept, with the same values as before.
        for softLimit in [13_220, nil] as [Int?] {
            let sizes = Sizes(mixed)
            guard case .retain(let smallest, let target)? = try await compact(original, placement: .behindTask, target: 12_000,
                softLimit: softLimit, measure: { sizes.measure($0) }) else {
                return XCTFail("soft limit \(String(describing: softLimit)): expected the history kept")
            }
            XCTAssertEqual(smallest, 13_221)
            XCTAssertEqual(target, 12_000)
        }

        // A candidate at or under the target comes first: the richest such one.
        let underTarget = Sizes([15_000, 11_000, 10_000])
        guard case .rewrite(_, let first, _)? = try await compact(original, placement: .behindTask, target: 12_000,
            softLimit: 17_624, measure: { underTarget.measure($0) }) else { return XCTFail("expected a rewrite") }
        XCTAssertEqual(first, 11_000)
        XCTAssertEqual(underTarget.measured, [15_000, 11_000], "measuring stops at the first candidate under the target")

        // At the window the hard limit decides; the soft limit is not looked at.
        let hard = Sizes(mixed)
        guard case .rewrite(_, let hardTokens, _)? = try await compact(original, placement: .behindTask, target: 12_000,
            hardLimit: 30_000, softLimit: 1, measure: { hard.measure($0) }) else { return XCTFail("expected a rewrite") }
        XCTAssertEqual(hardTokens, 13_221)
        let tight = Sizes(mixed)
        let none = try await compact(original, placement: .behindTask, target: 12_000, hardLimit: 13_221, softLimit: 100_000,
                                     measure: { tight.measure($0) })
        XCTAssertNil(none, "nothing under the hard limit: the projection takes over, whatever the soft limit")
    }

    /// A pending call, an unknown outcome and the Council's answer stay
    /// whole whatever their age; a refused write keeps only its path.
    @MainActor
    func testPendingEffectsUnknownOutcomesAndRefusedWritesAreKeptAsTheyMustBe() async throws {
        var messages: [Chat.Message] = [.user(N33Transcript.task)]
        messages += N33Transcript.turn(N33Transcript.call("terminal", "u1", ["command": .string("make deploy")]), "interrupted",
            "The app stopped before this side-effecting tool returned. Its outcome is unknown.")
        messages += N33Transcript.turn(N33Transcript.call("consult_council", "c1", ["question": .string("Plan?")]), "completed", "Chair: do X")
        messages.append(.assistant("", toolCalls: [N33Transcript.call("terminal", "pending", ["command": .string("swift build")])]))
        for index in 1...6 {
            messages += N33Transcript.turn(N33Transcript.call("read_file", "r\(index)", ["path": .string("F\(index).swift")]), "completed", "1 | x")
        }
        messages += N33Transcript.turn(N33Transcript.call("write_file", "refused", ["path": .string("Sources/App.swift"),
            "content": .string(N33Transcript.longFile)]), "failed",
            "Refused: Sources/App.swift already exists (60 lines), " + AgentWriteDiscipline.refusalMarker + ".")
        let (compacted, _) = try rewritten(try await compact(messages, placement: .ownMessage))
        let ids = compacted.flatMap(N33Transcript.calls).compactMap(\.id)
        XCTAssertTrue(ids.contains("u1"), "an unknown outcome is never summarized away")
        XCTAssertTrue(ids.contains("c1"), "the Council's answer stays")
        XCTAssertTrue(ids.contains("pending"), "a call without a result stays")
        XCTAssertFalse(ids.contains("r1"))
        let refused = try XCTUnwrap(compacted.flatMap(N33Transcript.calls).first { $0.id == "refused" })
        XCTAssertEqual(Array(refused.function.arguments.keys), ["path"])
    }

    /// Found on the bench records: a heredoc that wrote a file through the
    /// terminal is a reference like a written file; the same failure three
    /// times is one line with its count; a build is named by the app's own
    /// classifier, not by "build" in a path.
    @MainActor
    func testALongCommandIsAReferenceAndARepeatedFailureIsOneLine() async throws {
        let heredoc = "cat > Tests/ATests.swift << 'EOF'\n" + N33Transcript.longFile + "EOF"
        var messages: [Chat.Message] = [.user(N33Transcript.task)]
        messages += N33Transcript.turn(N33Transcript.call("terminal", "ls", ["command": .string("ls .build/debug")]), "completed", "App")
        for index in 1...3 {
            messages += N33Transcript.turn(N33Transcript.call("terminal", "test\(index)", ["command": .string("swift test")]), "failed",
                "Error: Tool failed: the command ended with exit status 1\nDiagnostic:\n[exit status 1]\nFailed tests (1):")
        }
        for index in 1...3 {
            messages += N33Transcript.turn(N33Transcript.call("read_file", "r\(index)", ["path": .string("F\(index).swift")]), "completed", "1 | x")
        }
        messages += N33Transcript.turn(N33Transcript.call("terminal", "heredoc", ["command": .string(heredoc)]), "completed", "")
        let (compacted, plan) = try rewritten(try await compact(messages, placement: .ownMessage))
        let command = try XCTUnwrap(compacted.flatMap(N33Transcript.calls).first { $0.id == "heredoc" }.flatMap { N33Transcript.string($0, "command") })
        XCTAssertTrue(command.hasPrefix("cat > Tests/ATests.swift << 'EOF'\n[121 more lines of this command are not repeated after compaction (sha256 "), command)
        XCTAssertFalse(command.contains("let value60"))
        XCTAssertTrue(plan.record.contains("- terminal `swift test`: the command ended with exit status 1 — Failed tests (1): (3 times)"), plan.record)
        XCTAssertEqual(plan.record.components(separatedBy: "terminal `swift test`").count, 2, "one error line, not three")
        XCTAssertTrue(plan.record.contains("Last test check: `swift test` → failed"), plan.record)
        XCTAssertFalse(plan.record.contains("Last build check"), "ls .build/debug is not a build")
        XCTAssertEqual(AgentSessionRecord.render(AgentSessionRecord.parse(plan.record), number: 1, planIsKept: false), plan.record)
    }

    /// GGUF keeps its calls as text and as structure; both change together.
    @MainActor
    func testGGUFHistoryKeepsItsSystemAndTaskAndCarriesTheRecordBehindTheTask() async throws {
        var messages = [GGUFChatMessage(role: "system", content: "system text"),
                        GGUFChatMessage(role: "user", content: N33Transcript.task)]
        for index in 1...6 {
            let call = N33Transcript.call("write_file", "g\(index)", ["path": .string("F\(index).swift"), "content": .string(N33Transcript.longFile)])
            var request = GGUFChatMessage(role: "assistant", content: try GGUFToolProtocol.atemEnvelope(for: call), recipient: "write_file")
            request.toolCalls = [call]
            messages.append(request)
            var response = GGUFChatMessage(role: "tool", content: N33Transcript.result("g\(index)", "completed", "OK: wrote F\(index).swift"), name: "write_file")
            response.toolCallID = "g\(index)"
            messages.append(response)
        }
        let outcome = try await AgentMeasuredTranscriptPolicy.compactToSessionRecord(messages, task: N33Transcript.task, number: 1,
            placement: .behindTask, target: 100_000, hardLimit: nil) { candidate in
                candidate.reduce(0) { $0 + $1.content.utf8.count / 4 }
            }
        guard case .rewrite(let compacted, _, let plan)? = outcome else { return XCTFail("\(String(describing: outcome))") }
        XCTAssertEqual(compacted[0].content, "system text")
        XCTAssertEqual(compacted[1].content, N33Transcript.task + "\n\n" + plan.record)
        XCTAssertTrue(plan.record.contains("- F1.swift — written 120 lines"), plan.record)
        let kept = compacted.filter { !$0.toolCalls.isEmpty }
        XCTAssertEqual(kept.count, 4)
        for message in kept {
            let content = try XCTUnwrap(N33Transcript.string(try XCTUnwrap(message.toolCalls.first), "content"))
            XCTAssertTrue(content.hasPrefix("[not repeated after compaction: 120 lines"), content)
            XCTAssertFalse(message.content.contains("let value60"), "the call's text changed with its structure")
        }
    }

    /// The live Agent transcript carries results as the tools returned them,
    /// without the receipt header of the durable record: what failed is read
    /// from their first words.
    @MainActor
    func testLiveResultsWithoutAReceiptHeaderAreReadByTheirFirstWords() async throws {
        func live(_ call: ToolCall, _ content: String) -> [Chat.Message] {
            [.assistant("", toolCalls: [call]), .tool(content, id: call.id!)]
        }
        var messages: [Chat.Message] = [.user(N33Transcript.task)]
        messages += live(N33Transcript.call("read_file", "r1", ["path": .string("Sources/F1.swift")]), "[Sources/F1.swift · lines 1-1]\n 1 | let x = 1")
        messages += live(N33Transcript.call("edit_file", "e1", ["path": .string("Sources/A.swift"), "old_string": .string("a"), "new_string": .string("b")]),
                         "OK: file Sources/A.swift updated\n[Sources/A.swift · updated region, lines 1–1]\n1 | b")
        messages += live(N33Transcript.call("edit_file", "e2", ["path": .string("Sources/A.swift"), "old_string": .string("z"), "new_string": .string("y")]),
                         "Error: The edit's old_string was not found in the current file")
        messages += live(N33Transcript.call("terminal", "t1", ["command": .string("swift test")]),
                         "[exit status 1]\nFailed tests (1):\n- ATests.testDivide — XCTAssertEqual failed")
        for index in 2...5 {
            messages += live(N33Transcript.call("read_file", "r\(index)", ["path": .string("Sources/F\(index).swift")]), "[Sources/F\(index).swift · lines 1-1]\n 1 | x")
        }
        let plan = try rewritten(try await compact(messages, placement: .ownMessage)).plan
        XCTAssertTrue(plan.record.contains("Files read earlier (read them again if you need their text): Sources/F1.swift"), plan.record)
        XCTAssertTrue(plan.record.contains("- Sources/A.swift — edited once"), plan.record)
        XCTAssertTrue(plan.record.contains("Last test check: `swift test` → failed\n  Failed tests (1):"), plan.record)
        XCTAssertTrue(plan.record.contains("- edit_file Sources/A.swift: The edit's old_string was not found in the current file"), plan.record)
        XCTAssertTrue(plan.record.contains("- terminal `swift test`: the command ended with exit status 1 — Failed tests (1):"), plan.record)
    }

    /// GGUF's own tagged protocol gives calls no id: a call and the result
    /// after it are paired by place, so old turns still become the record.
    @MainActor
    func testGGUFCallsWithoutIdsArePairedByPlace() async throws {
        var messages = [GGUFChatMessage(role: "system", content: "system text"),
                        GGUFChatMessage(role: "user", content: N33Transcript.task)]
        for index in 1...6 {
            let call = ToolCall(function: .init(name: "read_file", arguments: ["path": .string("F\(index).swift")]))
            var request = GGUFChatMessage(role: "assistant", content: try GGUFToolProtocol.atemEnvelope(for: call), recipient: "read_file")
            request.toolCalls = [call]
            messages.append(request)
            messages.append(GGUFChatMessage(role: "tool", content: N33Transcript.result("-", "completed", "1 | x"), name: "read_file"))
        }
        let outcome = try await AgentMeasuredTranscriptPolicy.compactToSessionRecord(messages, task: N33Transcript.task, number: 1,
            placement: .behindTask, target: 100_000, hardLimit: nil) { candidate in candidate.count * 100 }
        guard case .rewrite(let compacted, _, let plan)? = outcome else { return XCTFail("\(String(describing: outcome))") }
        XCTAssertEqual(plan.keptTurns, 4)
        XCTAssertEqual(compacted.count, 2 + 8)
        XCTAssertTrue(plan.record.contains("Files read earlier (read them again if you need their text): F1.swift, F2.swift"), plan.record)
    }

    /// Where the record is in the rendered prompt, per template family: the
    /// official Qwen 3.6 template (own message, and behind the task as an
    /// external worker or GGUF would get it) and a Gemma 4 shaped one.
    @MainActor
    func testRenderedPromptsShowTheHeadUnchangedAndTheRecordAfterTheTask() async throws {
        let fixture = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .appendingPathComponent("Fixtures/qwen36-chat-template.jinja")
        let qwen = try String(contentsOf: fixture, encoding: .utf8)
        let gemma = "{% for m in messages %}<|turn>{{ m.role }}\n{{ m.content }}{% if m.tool_calls %}{{ m.tool_calls | tojson }}{% endif %}<turn|>\n{% endfor %}"
        func render(_ template: String, _ messages: [Chat.Message]) throws -> String {
            let rows = ToolTurnReasoningCarrier.project(DefaultMessageGenerator().generate(messages: [.system("SYSTEM")] + messages),
                                                        fields: ["reasoning_content"])
            return try ChatTemplateRenderer.render(template: template,
                context: ["messages": rows, "tools": [], "add_generation_prompt": false])
        }
        let original = N33Transcript.messages()
        let taskContent = original[2].content
        for (template, placement, label) in [(qwen, AgentSessionRecord.Placement.ownMessage, "Qwen ChatML"),
                                             (gemma, .ownMessage, "Gemma 4"),
                                             (qwen, .behindTask, "external MLX / GGUF")] {
            let (compacted, plan) = try rewritten(try await compact(original, placement: placement))
            let before = try render(template, original)
            let after = try render(template, compacted)
            let headEnd = try XCTUnwrap(before.range(of: taskContent)).upperBound
            let head = String(before[..<headEnd])
            XCTAssertTrue(after.hasPrefix(head), "\(label): the head renders byte for byte as before")
            let rest = String(after[head.endIndex...])
            let firstLine = plan.record.components(separatedBy: "\n")[0]
            switch (placement, template == qwen) {
            case (.ownMessage, true): XCTAssertTrue(rest.hasPrefix("<|im_end|>\n<|im_start|>user\n" + firstLine), "\(label): \(rest.prefix(160))")
            case (.ownMessage, false): XCTAssertTrue(rest.hasPrefix("<turn|>\n<|turn>user\n" + firstLine), "\(label): \(rest.prefix(160))")
            case (.behindTask, _): XCTAssertTrue(rest.hasPrefix("\n\n" + firstLine), "\(label): \(rest.prefix(160))")
            }
        }
    }
}

// MARK: - The engine: a checkpoint at the end of the stable head

/// The toy Qwen 3.5 text models of `QwenHybridMTPLoaderTests`: one recurrent
/// and one attention layer, or two attention layers. Never owner weights.
private enum N33ToyModel {
    static let hybrid = #"{"model_type":"qwen3_5","text_config":{"model_type":"qwen3_5_text","hidden_size":8,"num_hidden_layers":2,"intermediate_size":16,"num_attention_heads":1,"num_key_value_heads":1,"head_dim":8,"partial_rotary_factor":0.5,"linear_num_value_heads":1,"linear_num_key_heads":1,"linear_key_head_dim":8,"linear_value_head_dim":8,"linear_conv_kernel_dim":4,"vocab_size":32,"full_attention_interval":2,"tie_word_embeddings":false}}"#

    static func make(attentionOnly: Bool) throws -> MLXLLM.Qwen35Model {
        let json = attentionOnly
            ? hybrid.replacingOccurrences(of: #""full_attention_interval":2"#, with: #""full_attention_interval":1"#)
            : hybrid
        return MLXLLM.Qwen35Model(try JSONDecoder().decode(MLXLLM.Qwen35Configuration.self, from: Data(json.utf8)))
    }
}

/// One private-use scalar per token.
private struct N33ListTokenizer: MLXLMCommon.Tokenizer {
    let bosToken: String? = nil
    let eosToken: String? = nil
    let unknownToken: String? = nil
    func encode(text: String, addSpecialTokens: Bool) -> [Int] { text.unicodeScalars.map { Int($0.value) - 0xE000 } }
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        String(String.UnicodeScalarView(tokenIds.map { UnicodeScalar(0xE000 + $0)! }))
    }
    func convertTokenToId(_ token: String) -> Int? { nil }
    func convertIdToToken(_ id: Int) -> String? { decode(tokenIds: [id], skipSpecialTokens: false) }
    func applyChatTemplate(messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
                           additionalContext: [String: any Sendable]?) throws -> [Int] { [] }
}

/// The last message lists the prompt's tokens; the generation suffix is the
/// part a stored history does not have. The head is rendered the same way.
private struct N33ListProcessor: UserInputProcessor {
    static let generationSuffix = [30, 31]
    func prepare(input: UserInput) async throws -> LMInput {
        guard case .chat(let messages) = input.prompt, let content = messages.last?.content else {
            throw NSError(domain: "N33Fixture", code: 1)
        }
        var tokens = content.split(separator: ",").compactMap { Int($0) }
        if input.additionalContext?["add_generation_prompt"] as? Bool != false { tokens += Self.generationSuffix }
        return LMInput(tokens: MLXArray(tokens.map(Int32.init)))
    }
}

private final class N33LogitTape: @unchecked Sendable {
    private let lock = NSLock()
    private var values: [[Float]] = []
    func append(_ row: [Float]) { lock.withLock { values.append(row) } }
    var rows: [[Float]] { lock.withLock { values } }
}

final class N33HeadCheckpointTests: XCTestCase {
    private struct Pass {
        let history: [Int]
        let generated: [Int]
        let logits: [[Float]]
        let metrics: QwenPassMetrics
        let receipt: ContextPassInspection
    }

    @MainActor private final class Harness {
        let engine = LLMEngine()
        var parameters = GenerateParameters(maxTokens: 5, temperature: 0, prefillStepSize: 4)
        var system = "n33 head"
        var blocks: [AgentStableHead.Block] = []
        init(model: any LanguageModel) {
            engine._installChatContainerForTesting(MLXLMCommon.ModelContainer(context: MLXLMCommon.ModelContext(
                configuration: .init(id: "n33-head"), model: model,
                processor: N33ListProcessor(), tokenizer: N33ListTokenizer())))
            engine.beginContextInspection(runID: UUID(), threadID: UUID())
        }

        static func csv(_ tokens: [Int]) -> String { tokens.map(String.init).joined(separator: ",") }
        static func prompt(_ history: [Int]) -> [Int] { history + N33ListProcessor.generationSuffix }

        /// One Agent pass; `head` is what the controller names as the stable head.
        func pass(_ history: [Int], head: [Int]?, afterCompaction: Bool = false) async throws -> Pass {
            let tape = N33LogitTape()
            let stableHead = head.map {
                AgentStableHead(messages: [.user(Self.csv($0))], followsCompaction: afterCompaction, systemBlocks: blocks)
            }
            let text = try await MLXPromptCheckpointPolicy.$logitsObserverForTesting.withValue({ tape.append($0) }) {
                var text = ""
                for try await event in try await engine.fullHistoryAgentPassStream(system: system,
                    messages: [.user(Self.csv(history))], tools: [], parameters: parameters,
                    thinkingEnabled: false, reasoningStrength: .none, stableHead: stableHead) {
                    if case .chunk(let chunk) = event { text += chunk }
                }
                await engine.finishAgentPass(cancel: false)
                return text
            }
            return Pass(history: history, generated: text.unicodeScalars.map { Int($0.value) - 0xE000 }, logits: tape.rows,
                        metrics: try XCTUnwrap(engine.lastQwenPassMetrics),
                        receipt: try XCTUnwrap(engine.contextInspection?.snapshot.passes.last))
        }

        /// The same tokens read by an empty cache.
        func cold(_ history: [Int]) async throws -> Pass {
            engine.invalidateAllSessions()
            let reference = try await pass(history, head: nil)
            XCTAssertEqual(reference.metrics.reusedPrefixTokens, 0, "the reference reads from an empty cache")
            engine.invalidateAllSessions()
            return reference
        }
    }

    /// Greedy tokens and logits as a cold read of the same tokens; the bound
    /// of `N28CacheReuseTests` (1e-4 on this toy model), not loosened.
    private func assertSameLogits(_ warm: Pass, _ cold: Pass, _ label: String, file: StaticString = #filePath, line: UInt = #line) {
        XCTAssertFalse(warm.logits.isEmpty, label, file: file, line: line)
        XCTAssertEqual(warm.generated, cold.generated, "\(label): greedy tokens", file: file, line: line)
        XCTAssertEqual(warm.logits.count, cold.logits.count, label, file: file, line: line)
        var drift: Float = 0
        for (a, b) in zip(warm.logits, cold.logits) {
            XCTAssertEqual(a.indices.max(by: { a[$0] < a[$1] }), b.indices.max(by: { b[$0] < b[$1] }), "\(label): argmax", file: file, line: line)
            for (left, right) in zip(a, b) where left.isFinite && right.isFinite { drift = max(drift, abs(left - right)) }
        }
        XCTAssertLessThanOrEqual(drift, 1e-4, "\(label): drift", file: file, line: line)
    }

    @MainActor private func run(attentionOnly: Bool, _ body: @escaping @MainActor (Harness) async throws -> Void) async throws {
        try await withDeterministicMemory(timeout: 120) {
            let harness = Harness(model: try N33ToyModel.make(attentionOnly: attentionOnly))
            do { try await body(harness); await harness.engine.unload() }
            catch { await harness.engine.finishAgentPass(cancel: true); await harness.engine.unload(); throw error }
        }
    }

    /// The system text, tools and task of the toy run: 21 tokens; its window boundary is 20.
    private static let head = Array(1...9) + Array(1...9) + [3, 5, 7]
    private static func result(_ seed: Int, _ count: Int = 6) -> [Int] { (0..<count).map { (seed + 3 * $0) % 29 + 1 } }
    /// What a compaction leaves behind the head: a record and a short tail.
    private static let record = [27, 26, 25, 24, 23, 22]

    /// A hybrid reads only what follows the head after a compaction; before
    /// N33 it read everything (its one checkpoint lay past the change).
    @MainActor
    func testAfterACompactionAHybridReadsOnlyWhatFollowsTheHead() async throws {
        try await run(attentionOnly: false) { harness in
            let first = try await harness.pass(Self.head, head: Self.head)
            XCTAssertEqual(harness.engine._headCheckpointForTesting.tokens, 20)
            XCTAssertTrue(harness.engine._headCheckpointForTesting.sharesCheckpoint, "the first checkpoint is the head: no second copy")
            let second = try await harness.pass(Harness.prompt(first.history) + first.generated + Self.result(4, 11), head: Self.head)
            XCTAssertEqual(second.metrics.reusedPrefixTokens, 20, second.metrics.line)
            XCTAssertEqual(harness.engine._headCheckpointForTesting.tokens, 20, "the head stays while the checkpoint moves on")
            XCTAssertFalse(harness.engine._headCheckpointForTesting.sharesCheckpoint)
            let compacted = Self.head + Self.record + Self.result(9, 12)
            let after = try await harness.pass(compacted, head: Self.head, afterCompaction: true)
            XCTAssertEqual(after.metrics.reusedPrefixTokens, 20, after.metrics.line)
            XCTAssertEqual(after.metrics.newlyEvaluatedTokens, Harness.prompt(compacted).count - 20)
            XCTAssertNil(after.metrics.invalidationReason)
            XCTAssertEqual(after.receipt.cache, .restored)
            XCTAssertEqual(after.receipt.compactionReuse, CompactionPassReuse(headTokens: 20, reusedTokens: 20,
                readTokens: Harness.prompt(compacted).count - 20, fullRead: nil))
            XCTAssertEqual(after.receipt.compactionReuse?.traceLine,
                "Compaction pass: reason=compaction head=20 reused=20 read=\(Harness.prompt(compacted).count - 20)")
            XCTAssertEqual(GenerationPassMetrics(after.receipt).compactionReuse, after.receipt.compactionReuse, "the exported receipt carries it")
            XCTAssertEqual(harness.engine._headCheckpointForTesting.tokens, 20, "kept for the next compaction too")
            // A second compaction goes back to the same head.
            let next = try await harness.pass(Harness.prompt(compacted) + after.generated + Self.result(2, 7), head: Self.head)
            let again = Self.head + [21, 20, 19] + Self.result(5, 9)
            let secondCompaction = try await harness.pass(again, head: Self.head, afterCompaction: true)
            XCTAssertEqual(secondCompaction.metrics.reusedPrefixTokens, 20, secondCompaction.metrics.line)
            for warm in [after, next, secondCompaction] {
                self.assertSameLogits(warm, try await harness.cold(warm.history), "prompt \(warm.history.count)")
            }
        }
    }

    /// Attention that can rewind keeps the head by trimming; the receipt says so.
    @MainActor
    func testAfterACompactionAttentionTrimsToTheHeadAndSaysSo() async throws {
        try await run(attentionOnly: true) { harness in
            let first = try await harness.pass(Self.head, head: Self.head)
            XCTAssertNil(harness.engine._headCheckpointForTesting.tokens, "attention that can rewind needs no head copy")
            _ = try await harness.pass(Harness.prompt(first.history) + first.generated + Self.result(4, 11), head: Self.head)
            let compacted = Self.head + Self.record + Self.result(9, 12)
            let after = try await harness.pass(compacted, head: Self.head, afterCompaction: true)
            XCTAssertEqual(after.metrics.reusedPrefixTokens, 20, after.metrics.line)
            XCTAssertEqual(after.receipt.compactionReuse?.reusedTokens, 20)
            XCTAssertEqual(after.receipt.compactionReuse?.headTokens, 20)
            XCTAssertNil(after.receipt.compactionReuse?.fullRead)
            self.assertSameLogits(after, try await harness.cold(compacted), "attention after compaction")
        }
    }

    /// No head checkpoint: refused when the head was read, or given up later
    /// under memory pressure. The full read is the fallback and says why.
    @MainActor
    func testWithoutAHeadCheckpointTheFullReadSaysWhy() async throws {
        try await run(attentionOnly: false) { harness in
            _ = try await MLXPromptCheckpointPolicy.$budgetForTesting.withValue(0) {
                try await harness.pass(Self.head, head: Self.head)
            }
            XCTAssertEqual(harness.engine._headCheckpointForTesting.loss, MLXContinuationLoss.headRefused)
            let compacted = Self.head + Self.record + Self.result(9, 12)
            let refused = try await harness.pass(compacted, head: Self.head, afterCompaction: true)
            XCTAssertEqual(refused.metrics.reusedPrefixTokens, 0)
            XCTAssertEqual(refused.receipt.compactionReuse?.fullRead, "no head checkpoint: " + MLXContinuationLoss.headRefused)
            XCTAssertEqual(refused.receipt.compactionReuse?.readTokens, Harness.prompt(compacted).count)
            self.assertSameLogits(refused, try await harness.cold(compacted), "refused head")
        }
        try await run(attentionOnly: false) { harness in
            let first = try await harness.pass(Self.head, head: Self.head)
            _ = try await harness.pass(Harness.prompt(first.history) + first.generated + Self.result(4, 11), head: Self.head)
            harness.engine._giveUpHeadCheckpointForTesting()
            let compacted = Self.head + Self.record + Self.result(9, 12)
            let givenUp = try await harness.pass(compacted, head: Self.head, afterCompaction: true)
            XCTAssertEqual(givenUp.metrics.reusedPrefixTokens, 0)
            XCTAssertEqual(givenUp.receipt.compactionReuse?.fullRead, "no head checkpoint: " + MLXContinuationLoss.headGivenUp)
            XCTAssertEqual(givenUp.receipt.compactionReuse?.traceLine,
                "Compaction pass: reason=compaction head=20 reused=0 read=\(Harness.prompt(compacted).count) full read: no head checkpoint: given up under memory pressure")
        }
    }

    /// A head that changed reads everything and names what changed: the task
    /// message, or the system block.
    @MainActor
    func testAChangedHeadIsAFullReadThatNamesTheMessageOrTheBlock() async throws {
        try await run(attentionOnly: false) { harness in
            _ = try await harness.pass(Self.head, head: Self.head)
            var changedTask = Self.head
            changedTask[2] = 28
            let changed = try await harness.pass(changedTask + Self.record, head: changedTask, afterCompaction: true)
            XCTAssertEqual(changed.metrics.reusedPrefixTokens, 0)
            XCTAssertEqual(changed.receipt.compactionReuse?.fullRead, "head changed: task message")
        }
        try await run(attentionOnly: false) { harness in
            harness.blocks = [.init(name: "base instructions", text: "base"), .init(name: "memory context", text: "first")]
            harness.system = "base first"
            _ = try await harness.pass(Self.head, head: Self.head)
            harness.blocks = [.init(name: "base instructions", text: "base"), .init(name: "memory context", text: "second")]
            harness.system = "base second"
            let changed = try await harness.pass(Self.head + Self.record, head: Self.head, afterCompaction: true)
            XCTAssertEqual(changed.metrics.reusedPrefixTokens, 0)
            XCTAssertEqual(changed.receipt.compactionReuse?.fullRead, "head changed: system block memory context")
        }
    }

    func testFullReadReasonsAreNamedInOrder() {
        XCTAssertEqual(CompactionPassReuse.fullReadReason(hasCache: false, planReason: "cold start", systemChanged: false,
            toolsChanged: false, changedBlock: nil, changedSegment: nil, holdsHead: false, headLoss: nil, needsCheckpoint: true),
            "no cache: cold start")
        XCTAssertEqual(CompactionPassReuse.fullReadReason(hasCache: true, planReason: nil, systemChanged: false,
            toolsChanged: true, changedBlock: nil, changedSegment: nil, holdsHead: true, headLoss: nil, needsCheckpoint: true),
            "head changed: tool definitions")
        XCTAssertEqual(CompactionPassReuse.fullReadReason(hasCache: true, planReason: nil, systemChanged: false,
            toolsChanged: false, changedBlock: nil, changedSegment: nil, holdsHead: false, headLoss: nil, needsCheckpoint: true),
            "no head checkpoint: " + MLXContinuationLoss.headNeverTaken)
        XCTAssertEqual(CompactionPassReuse.changedSegment(held: ["system:a", "user:b", "user:c"], current: ["system:a", "user:x", "user:c"]),
                       "history[1]/user")
        XCTAssertEqual(CompactionPassReuse.changedSegment(held: ["system:a", "user:c"], current: ["system:b", "user:c"]), "system text")
    }
}

// MARK: - Through the production controller

/// A scripted engine stands in for the model; the run, its compactions and
/// its record are the real ones.
final class N33CompactionRunTests: XCTestCase {
    private enum Backend: String { case mlx, gguf }

    private final class Script: @unchecked Sendable {
        struct Pass: Sendable { let system: String; let tools: String; let contents: [String] }
        private let lock = NSLock()
        private var seen: [Pass] = []
        func begin(system: String, tools: String, contents: [String]) -> Int {
            lock.withLock { seen.append(.init(system: system, tools: tools, contents: contents)); return seen.count }
        }
        var passes: [Pass] { lock.withLock { seen } }
    }

    private static let path = "Sources/App.swift"
    private static let original = (1...60).map { "let value\($0) = \($0)" }.joined(separator: "\n") + "\n"
    private static let prompt = "What does Sources/App.swift declare? Answer in one sentence."
    private static let reads = 12

    private static let answer = "Sources/App.swift declares sixty values."

    private static func model(_ name: String, window: Int) -> DiscoveredModel {
        DiscoveredModel(name: name, inspection: .init(
            canonicalURL: URL(fileURLWithPath: "/tmp/llmini-n33-\(name)"),
            format: .mlxSafetensors, architecture: "qwen3_5", kind: .llm,
            capabilities: .init(contextWindow: window, toolCalling: .declared), weightLayout: .single("model.safetensors"),
            sizeBytes: 1, incompatibilities: [], preOpensThinking: false,
            directEntryCount: 1, isModelPackage: true))
    }

    private static func plan(_ status: String) -> [String: JSONValue] {
        ["plan": .array([.object(["step": .string("Read the file"), "status": .string(status)])])]
    }

    /// Pass by pass: a plan, twelve reads of twelve files, the plan done, the answer.
    private static func step(_ number: Int) -> (name: String, arguments: [String: JSONValue])? {
        switch number {
        case 1: return ("update_plan", plan("in_progress"))
        case 2...(reads + 1): return ("read_file", ["path": .string("Sources/F\(number - 1).swift")])
        case reads + 2: return ("update_plan", plan("completed"))
        default: return nil
        }
    }

    /// Runs the scripted task on one backend in a window of `window` tokens, with
    /// `cost` standing in for the tokenizer, and hands the finished thread and the
    /// passes the model saw to `inspect`.
    @MainActor
    private func run(_ backend: Backend, window: Int, cost: @escaping @MainActor @Sendable ([String]) -> Int,
                     inspect: (ChatThread, [Script.Pass]) throws -> Void) async throws {
        let label = backend.rawValue
        let workspace = TestFixtureDirectory.root.appendingPathComponent("n33-run-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: workspace.appendingPathComponent("Sources"), withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: workspace) }
        try Data(Self.original.utf8).write(to: workspace.appendingPathComponent(Self.path))
        // The workspace instructions the run starts with; rewritten during the run below.
        let instructions = workspace.appendingPathComponent("AGENTS.md")
        try Data("Project rule: answer in one sentence. N33-ORIGINAL\n".utf8).write(to: instructions)
        // Twelve files, each read once: no repeated call for the run to object to.
        for index in 1...Self.reads {
            try Data("let file\(index) = \(index)\n".utf8).write(to: workspace.appendingPathComponent("Sources/F\(index).swift"))
        }
        let thread = ChatThread()
        thread.agentMode = true
        thread.councilEnabled = false
        thread.projectContextEnabled = true
        thread.projectPath = workspace.path
        thread.workspaceAccessMode = .fullAccessInFolder
        thread.thinkingEnabled = false
        thread.agentInstructionsEnabled = false
        thread.userMemoryEnabled = false
        thread.projectMemoryEnabled = false
        let container = try TemporaryChatStore.makeContainer()
        let persistence = SwiftData.ModelContext(container)
        persistence.insert(thread)
        try persistence.save()
        defer { withExtendedLifetime((container, persistence)) {} }
        let engine = LLMEngine()
        engine._installLoadedMetadataForTesting(Self.model("N33-\(label)", window: window), tokensPerSecond: 1,
                                                simulatesLoadedContainer: true)
        let script = Script()
        if backend == .mlx {
            engine._installMLXFullHistoryTestingRuntime(preflight: { messages, _ in cost(messages.map(\.content)) }) { system, messages, tools in
                let toolsJSON = (try? GGUFToolProtocol.promptMetadata(for: tools).schemaJSON) ?? ""
                let number = script.begin(system: system, tools: toolsJSON, contents: messages.map(\.content))
                // AGENTS.md changes while the run goes on (as the app's own progress notes do).
                if number == 3 { try? Data("Project rule: N33-CHANGED\n".utf8).write(to: instructions) }
                return AsyncThrowingStream { continuation in
                    if let step = Self.step(number) {
                        continuation.yield(.toolCall(ToolCall(function: .init(name: step.name, arguments: step.arguments),
                                                              id: "call-\(number)")))
                    } else {
                        continuation.yield(.chunk(Self.answer))
                    }
                    continuation.yield(.info(GenerateCompletionInfo(promptTokenCount: 8, generationTokenCount: 4,
                                                                    promptTime: 0.01, generationTime: 0.01)))
                    continuation.finish()
                }
            }
        } else {
            engine._installGGUFTestingRuntime(preflight: { messages, _ in cost(messages.map(\.content)) }) { messages, _, _, _ in
                let number = script.begin(system: messages.first { $0.role == "system" }?.content ?? "", tools: "",
                                          contents: messages.filter { $0.role != "system" }.map(\.content))
                if number == 3 { try? Data("Project rule: N33-CHANGED\n".utf8).write(to: instructions) }
                var text = Self.answer
                if let step = Self.step(number), let data = try? JSONEncoder().encode(step.arguments),
                   let arguments = String(data: data, encoding: .utf8) {
                    text = #"<llmini_tool_call>{"name":"\#(step.name)","arguments":\#(arguments)}</llmini_tool_call>"#
                }
                return AsyncThrowingStream { continuation in
                    continuation.yield(.chunk(text))
                    continuation.yield(.info(GGUFGenerationInfo(promptTokenCount: 8, generationTokenCount: 4,
                                                                tokensPerSecond: 10, stopReason: .stop)))
                    continuation.finish()
                }
            }
        }
        let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor())
        let persistenceOwner = ChatPersistenceCoordinator(contexts: [persistence])
        runtime.chatAccess = persistenceOwner
        let controller = ChatController(persistence: persistenceOwner)
        XCTAssertTrue(controller.send(prompt: Self.prompt, images: [], videos: [], docs: [], thread: thread, runtime: runtime))
        for _ in 0..<1_500 where controller.isActive(thread: thread) {
            try? await Task.sleep(nanoseconds: 10_000_000)
        }
        guard !controller.isActive(thread: thread) else {
            XCTFail("\(label): the run did not end after \(script.passes.count) passes")
            await controller.pauseAndWait(using: runtime)
            await engine.unload()
            return
        }
        let inspected = Result { try inspect(thread, script.passes) }
        await engine.unload()
        try inspected.get()
    }

    /// The system text and tool definitions are the same bytes at every pass,
    /// before and after one compaction and after two; the task message too.
    @MainActor
    func testSystemToolsAndTaskStayByteIdenticalThroughTwoCompactions() async throws {
        for backend in [Backend.mlx, .gguf] {
            let label = backend.rawValue
            // A tokenizer stand-in: a thousand tokens a message. The window is 16,384,
            // the soft trigger 13,926, the record's target 12,000.
            try await run(backend, window: 16_384, cost: { $0.count * 1_000 }) { thread, passes in
                let record = try XCTUnwrap(thread.runRecords.first { $0.kind == "agent" }, label)
                let state = try XCTUnwrap(record.runtimeState, label)
                let trace = state.executionTrace.map(\.summary)
                XCTAssertEqual(record.status, .completed, "\(label): \(String(describing: record.lastError))")
                XCTAssertGreaterThanOrEqual(state.contextCompactionCount, 2, "\(label): \(trace.filter { $0.hasPrefix("Working context") })")
                XCTAssertEqual(trace.filter { $0.hasPrefix("Working context compacted to a session record") }.count,
                               state.contextCompactionCount, "\(label): \(trace)")
                // Requirement 1: the head is the same bytes at every pass.
                XCTAssertEqual(Set(passes.map(\.system)).count, 1, "\(label): system text changed")
                XCTAssertEqual(Set(passes.map(\.tools)).count, 1, "\(label): tool definitions changed")
                // The memory and folder blocks are frozen for the run: a file changed mid-run is not read again.
                XCTAssertTrue(passes.first?.system.contains("N33-ORIGINAL") == true, "\(label): workspace instructions are in the head")
                XCTAssertFalse(passes.contains { $0.system.contains("N33-CHANGED") }, label)
                let task = try XCTUnwrap(passes.first?.contents.first, label)
                XCTAssertTrue(task.hasPrefix(Self.prompt), "\(label): \(task)")
                for (index, pass) in passes.enumerated() {
                    let first = try XCTUnwrap(pass.contents.first, label)
                    if backend == .mlx {
                        XCTAssertEqual(first, task, "\(label) pass \(index + 1): the task message is the head's last message")
                    } else {
                        XCTAssertEqual(AgentSessionRecord.splitRecord(first).base, task, "\(label) pass \(index + 1)")
                    }
                }
                // The record follows the task: its own message on Qwen ChatML, behind the task on GGUF.
                let compactedPasses = passes.filter { $0.contents.contains { $0.contains("[LLMmini session record") } }
                XCTAssertFalse(compactedPasses.isEmpty, label)
                var seenRecords = Set<String>()
                for pass in compactedPasses {
                    if backend == .mlx {
                        XCTAssertTrue(pass.contents.dropFirst().first?.hasPrefix("[LLMmini session record") == true, "\(label): \(pass.contents.prefix(2))")
                    } else {
                        XCTAssertTrue(pass.contents.first?.contains("\n\n[LLMmini session record") == true, label)
                    }
                    // The first pass after each compaction: the task, the record and four turns.
                    let header = pass.contents.joined(separator: "\n").components(separatedBy: "[LLMmini session record ")[1].prefix(3)
                    if seenRecords.insert(String(header)).inserted {
                        XCTAssertLessThanOrEqual(pass.contents.count, backend == .mlx ? 10 : 9, "\(label): \(pass.contents.count) messages")
                    }
                }
                XCTAssertGreaterThanOrEqual(seenRecords.count, 2, label)
                let last = try XCTUnwrap(compactedPasses.last?.contents.joined(separator: "\n"), label)
                let lastRecord = "[LLMmini session record " + (last.components(separatedBy: "[LLMmini session record ").last ?? "")
                XCTAssertTrue(last.contains("[LLMmini session record \(state.contextCompactionCount):"), "\(label): \(lastRecord.prefix(1_500))")
                XCTAssertTrue(last.contains("Files read earlier (read them again if you need their text): Sources/F1.swift"), "\(label): \(lastRecord.prefix(1_500))")
                XCTAssertEqual(state.finalAnswer, Self.answer, label)
            }
        }
    }

    /// A record that misses the record target but frees a full answer is taken at
    /// the first trigger where the answer reserve lowered that trigger (29,696); in
    /// a window too small for a full answer (16,384) and in one whose first trigger
    /// is the working target itself (65,536) the history is kept, as before.
    @MainActor
    func testARecordOverTheTargetIsTakenBelowTheWindowOnlyWhereAnAnswerFits() async throws {
        for backend in [Backend.mlx, .gguf] {
            for window in [29_696, 16_384, 65_536] {
                let label = "\(backend.rawValue), window \(window)"
                // A thousand tokens a message (four thousand in the large window, to reach its
                // trigger within the scripted passes); with a record, every candidate is a
                // little over the window's record target whatever it keeps, as in the live run.
                let perMessage = window == 65_536 ? 4_000 : 1_000
                let recordBase = AgentSessionRecord.targetTokens(window: window) + 100
                let cost: @MainActor @Sendable ([String]) -> Int = { contents in
                    contents.contains { $0.contains("[LLMmini session record") }
                        ? recordBase + contents.count * 100 : contents.count * perMessage
                }
                try await run(backend, window: window, cost: cost) { thread, _ in
                    let record = try XCTUnwrap(thread.runRecords.first { $0.kind == "agent" }, label)
                    XCTAssertEqual(record.status, .completed, "\(label): \(String(describing: record.lastError))")
                    let state = try XCTUnwrap(record.runtimeState, label)
                    let trace = state.executionTrace.map(\.summary).filter { $0.hasPrefix("Working context") }
                    let first = try XCTUnwrap(trace.first, "\(label): no compaction")
                    if window == 29_696 {
                        XCTAssertTrue(first.hasPrefix("Working context compacted to a session record: "), "\(label): \(trace)")
                        XCTAssertTrue(first.contains("(target 12000)"), first)
                        let numbers = first.dropFirst("Working context compacted to a session record: ".count)
                            .components(separatedBy: " tokens")[0].components(separatedBy: " → ").compactMap { Int($0) }
                        XCTAssertEqual(numbers.count, 2, first)
                        XCTAssertLessThan(numbers.first ?? .max, window, "\(label): at the soft trigger, below the window")
                        XCTAssertGreaterThan(numbers.last ?? 0, 12_000, first)
                        XCTAssertFalse(trace.contains { $0.hasPrefix("Working context retained") }, "\(label): \(trace)")
                    } else {
                        XCTAssertTrue(first.hasPrefix("Working context retained: "), "\(label): \(trace)")
                        XCTAssertTrue(first.contains("above the \(AgentSessionRecord.targetTokens(window: window))-token target"), first)
                    }
                }
            }
        }
    }
}
