import XCTest
import MLXLMCommon
@testable import LLMini

final class ContextEngineTests: XCTestCase {
    func testMeasuredCompactionHysteresisUsesGrowthMarginWithoutBypassingPhysicalWindow() {
        let window = 262_144
        XCTAssertFalse(AgentMeasuredTranscriptPolicy.shouldCompact(tokens: 65_535, window: window))
        XCTAssertTrue(AgentMeasuredTranscriptPolicy.shouldCompact(tokens: 65_536, window: window))
        XCTAssertEqual(AgentMeasuredTranscriptPolicy.nextSoftTrigger(window: window,
            lastCompactedPromptTokens: 80_000), 112_768)
        for count in [80_000, 80_001, 100_000, 112_768] {
            XCTAssertFalse(AgentMeasuredTranscriptPolicy.shouldCompact(tokens: count, window: window,
                lastCompactedPromptTokens: 80_000))
        }
        XCTAssertTrue(AgentMeasuredTranscriptPolicy.shouldCompact(tokens: 112_769, window: window,
            lastCompactedPromptTokens: 80_000))
        XCTAssertTrue(AgentMeasuredTranscriptPolicy.shouldCompact(tokens: 100_000, window: 100_000,
            lastCompactedPromptTokens: 80_000), "The physical window still wins before the soft margin")
        XCTAssertEqual(AgentMeasuredTranscriptPolicy.nextSoftTrigger(window: window,
            lastCompactedPromptTokens: Int.max), Int.max)
    }

    @MainActor
    func testProtectedContentAbove64KCompactsOnceThenKeepsByteStablePrefixesUntilMeasuredMargin() async throws {
        let task = "Keep the complete current source and finish the package."
        let source = String(repeating: "public let current = 42\n", count: 8_000)
        let old = ToolCall(function: .init(name: "write_file", arguments: ["path": .string("A.swift"),
            "content": .string(String(repeating: "old source\n", count: 8_000))]), id: "old")
        let current = ToolCall(function: .init(name: "write_file", arguments: ["path": .string("A.swift"),
            "content": .string(source)]), id: "current")
        var messages: [Chat.Message] = [.system("byte-stable system"), .user(task),
            .assistant("", toolCalls: [old]), .tool("OK: wrote earlier source", id: old.id),
            .assistant("", toolCalls: [current]), .tool("OK: wrote current source", id: current.id)]
        func bytes(_ messages: [Chat.Message]) throws -> Data {
            try JSONSerialization.data(withJSONObject: DefaultMessageGenerator().generate(messages: messages), options: [.sortedKeys])
        }
        func measure(_ messages: [Chat.Message]) throws -> Int { try bytes(messages).count / 2 }
        let initial = try measure(messages)
        XCTAssertGreaterThan(initial, 65_536)
        let fitted = try await AgentMeasuredTranscriptPolicy.compactToFit(messages, task: task, contextLimit: 65_536) {
            try measure($0)
        }
        let measuredEnd = try XCTUnwrap(fitted.tokens)
        XCTAssertGreaterThan(measuredEnd, 65_536, "Current protected source alone exceeds the working target")
        XCTAssertLessThan(measuredEnd, initial)
        messages = fitted.messages
        var compactions = 1
        var state = AgentRuntime.AgentState(task: task)
        state.lastCompactedPromptTokensStorage = measuredEnd
        for pass in 0..<24 {
            let previousCount = messages.count
            let prefix = try bytes(messages)
            messages += [.assistant("Next step \(pass)"), .tool("Small new result \(pass)")]
            let tokens = try measure(messages)
            if AgentMeasuredTranscriptPolicy.shouldCompact(tokens: tokens, window: 262_144,
                    lastCompactedPromptTokens: state.lastCompactedPromptTokensStorage) { compactions += 1 }
            XCTAssertEqual(try bytes(Array(messages.prefix(previousCount))), prefix)
            XCTAssertEqual(compactions, 1)
            if pass == 12 {
                // A resumed run receives the same hysteresis from durable state.
                state = try JSONDecoder().decode(AgentRuntime.AgentState.self, from: JSONEncoder().encode(state))
            }
        }
        let threshold = try XCTUnwrap(AgentMeasuredTranscriptPolicy.nextSoftTrigger(window: 262_144,
            lastCompactedPromptTokens: state.lastCompactedPromptTokensStorage))
        messages.append(.assistant(String(repeating: "more reasoning ", count: 5_000)))
        XCTAssertGreaterThan(try measure(messages), threshold)
        XCTAssertTrue(AgentMeasuredTranscriptPolicy.shouldCompact(tokens: try measure(messages), window: 262_144,
            lastCompactedPromptTokens: state.lastCompactedPromptTokensStorage))
        let rows = DefaultMessageGenerator().generate(messages: messages)
        let calls = try rows.compactMap { $0["tool_calls"] }.flatMap {
            try JSONDecoder().decode([ToolCall].self, from: JSONSerialization.data(withJSONObject: $0))
        }
        XCTAssertEqual(calls.last?.function.arguments["content"], .string(source))
    }

    @MainActor
    func testExact64KBoundaryCompactionIsFollowedByAppendOnlyPasses() async throws {
        let task = "Keep the requirements and inspect the files."
        var messages: [Chat.Message] = [.system("stable system"), .user(task), .assistant("")]
        for index in 0..<8 {
            let call = ToolCall(function: .init(name: "read_file", arguments: ["path": .string("A.swift")]), id: "read-\(index)")
            messages += [.assistant("", toolCalls: [call]), .tool("source page \(index)", id: call.id)]
        }
        func bytes(_ messages: [Chat.Message]) throws -> Data {
            try JSONSerialization.data(withJSONObject: DefaultMessageGenerator().generate(messages: messages), options: [.sortedKeys])
        }
        let overhead = try bytes(messages).count
        messages[2].content = String(repeating: "x", count: 65_536 * 2 - overhead)
        XCTAssertEqual(try bytes(messages).count / 2, 65_536)
        XCTAssertTrue(AgentMeasuredTranscriptPolicy.shouldCompact(tokens: 65_536, window: 262_144))
        let compacted = try await AgentMeasuredTranscriptPolicy.compactToFit(messages, task: task, contextLimit: 65_536) {
            try bytes($0).count / 2
        }
        let measuredEnd = try XCTUnwrap(compacted.tokens)
        XCTAssertLessThan(measuredEnd, 65_536)
        messages = compacted.messages
        for pass in 0..<12 {
            let count = messages.count
            let prefix = try bytes(messages)
            messages += [.assistant("Step \(pass)"), .tool("Observed result \(pass)")]
            XCTAssertFalse(AgentMeasuredTranscriptPolicy.shouldCompact(tokens: try bytes(messages).count / 2,
                window: 262_144, lastCompactedPromptTokens: measuredEnd))
            XCTAssertEqual(try bytes(Array(messages.prefix(count))), prefix)
        }
    }

    @MainActor
    func testWorkingCompactionKeepsLatestFilesPlanErrorsAndOwnerMessages() async throws {
        let task = "Build the package with the original requirements."
        var messages: [Chat.Message] = [.system("stable system"), .user(task)]
        func append(_ name: String, _ arguments: [String: JSONValue], _ result: String, id: String) {
            messages += [.assistant("", toolCalls: [.init(function: .init(name: name, arguments: arguments), id: id)]),
                         .tool(result, id: id)]
        }
        let old = String(repeating: "old source\n", count: 2_000)
        let newest = String(repeating: "public let current = 42\n", count: 600)
        append("write_file", ["path": .string("A.swift"), "content": .string(old)], "OK: wrote 1 bytes to source", id: "old")
        append("terminal", ["command": .string("ls")], String(repeating: "old command output\n", count: 900), id: "ls")
        append("write_file", ["path": .string("A.swift"), "content": .string(newest)], "OK: wrote 1 bytes to source", id: "new")
        append("write_file", ["path": .string("B.swift"), "content": .string("public let b = 7")], "OK: wrote 1 bytes to source", id: "b")
        append("update_plan", ["plan": .string("Fix the API, build, test, commit")], "plan saved", id: "plan")
        append("terminal", ["command": .string("swift build")], "[exit status 1]\nerror: missing return", id: "build")
        append("terminal", ["command": .string("swift test")], "[exit status 1]\nXCTAssertEqual failed: 3 != 4", id: "test")
        messages.append(.user("Preserve this exact additional requirement."))
        for index in 0..<8 {
            append("read_file", ["path": .string("A.swift")], String(repeating: "observation\n", count: 100), id: "read-\(index)")
        }
        messages[6].content = String(repeating: "Earlier analysis of the current file.\n", count: 1_000)
        let original = DefaultMessageGenerator().generate(messages: messages)
        let compacted = AgentMeasuredTranscriptPolicy.compact(messages, task: task)
        let rows = DefaultMessageGenerator().generate(messages: compacted)
        let data = try JSONSerialization.data(withJSONObject: rows, options: [.sortedKeys])
        let text = String(decoding: data, as: UTF8.self)
        XCTAssertTrue(text.contains("[earlier version of A.swift superseded by a later write]"))
        XCTAssertTrue(text.contains("[older command output omitted"))
        XCTAssertFalse(text.contains("old source"))
        let allCalls = try rows.compactMap { $0["tool_calls"] }.flatMap { value in
            try JSONDecoder().decode([ToolCall].self, from: JSONSerialization.data(withJSONObject: value))
        }
        XCTAssertEqual(allCalls.first { $0.id == "new" }?.function.arguments["content"], .string(newest))
        XCTAssertLessThan(compacted[6].content.count, messages[6].content.count,
                          "An old current-file call retains exact arguments while its reasoning can shrink")
        XCTAssertEqual(allCalls.first { $0.id == "b" }?.function.arguments["content"], .string("public let b = 7"))
        XCTAssertEqual(allCalls.first { $0.id == "plan" }?.function.arguments["plan"], .string("Fix the API, build, test, commit"))
        XCTAssertTrue(compacted.contains { $0.content == "[exit status 1]\nerror: missing return" })
        XCTAssertTrue(compacted.contains { $0.content == "[exit status 1]\nXCTAssertEqual failed: 3 != 4" })
        XCTAssertTrue(compacted.contains { $0.content == "Preserve this exact additional requirement." })
        XCTAssertEqual(Array(compacted.suffix(8)).map(\.content), Array(messages.suffix(8)).map(\.content))
        XCTAssertEqual(try JSONSerialization.data(withJSONObject: original, options: [.sortedKeys]),
                       try JSONSerialization.data(withJSONObject: DefaultMessageGenerator().generate(messages: messages), options: [.sortedKeys]))

        var observation = AgentPrefixStabilityObservation()
        _ = observation.record(system: "stable system", tools: [], messages: compacted)
        var live = compacted
        for pass in 0..<10 {
            let prefixBytes = try JSONSerialization.data(withJSONObject: DefaultMessageGenerator().generate(messages: live), options: [.sortedKeys])
            let previousCount = live.count
            live += [.assistant("Step \(pass)"), .tool("Result \(pass)")]
            XCTAssertEqual(prefixBytes, try JSONSerialization.data(withJSONObject:
                DefaultMessageGenerator().generate(messages: Array(live.prefix(previousCount))), options: [.sortedKeys]))
            XCTAssertTrue(observation.record(system: "stable system", tools: [], messages: live).contains("appendOnly=true"))
        }
    }

    @MainActor
    func testMeasuredGGUFCompactionFitsRecentReasoningWithoutLosingRequirementsOrCallPair() async throws {
        let task = "Finish the package and preserve the existing public API."
        let requirement = "Keep the owner's existing files unchanged."
        let reasoning = "THOUGHT-BEGIN\n" + String(repeating: "Consider the implementation.\n", count: 4_000)
            + "error: checked addition still needs overflow handling\n"
            + String(repeating: "Consider the tests.\n", count: 4_000) + "THOUGHT-END"
        for oldCount in [0, 8] {
            var messages: [GGUFChatMessage] = [.init(role: "system", content: "stable-system"),
                .init(role: "user", content: task), .init(role: "user", content: requirement)]
            for index in 0...oldCount {
                let call = ToolCall(function: .init(name: "terminal", arguments: ["command": .string("swift test")]),
                    id: "test-\(index)")
                var request = GGUFChatMessage(role: "assistant", content: "")
                request.nativeContent = ""
                request.toolCalls = [call]
                request.reasoningContent = index == oldCount ? reasoning : "Earlier reasoning \(index)."
                var result = GGUFChatMessage(role: "tool", content: "[exit status 1]\nerror: overflow assertion failed")
                result.toolCallID = call.id
                messages += [request, result]
            }
            var measurements = 0
            let fitted = try await AgentMeasuredTranscriptPolicy.compactToFit(messages, task: task, contextLimit: 4_096) { candidate in
                measurements += 1
                return try JSONSerialization.data(withJSONObject:
                    GGUFChatMessage.templateMessages(candidate, fields: ["reasoning_content"])).count / 2 + 256
            }
            XCTAssertLessThan(try XCTUnwrap(fitted.tokens), 4_096)
            XCTAssertGreaterThan(measurements, 1, "Reasoning-only candidate changes must be measured")
            XCTAssertLessThan(measurements, 25)
            XCTAssertEqual(Array(fitted.messages.prefix(2)).map(\.content), ["stable-system", task])
            XCTAssertTrue(fitted.messages.contains { $0.role == "user" && $0.content == requirement })
            let request = try XCTUnwrap(fitted.messages.suffix(2).first)
            let thought = try XCTUnwrap(request.reasoningContent)
            XCTAssertTrue(thought.hasPrefix("THOUGHT-BEGIN"))
            XCTAssertTrue(thought.hasSuffix("THOUGHT-END"))
            XCTAssertTrue(thought.contains("error: checked addition still needs overflow handling"))
            XCTAssertLessThan(thought.count, reasoning.count)
            XCTAssertEqual(request.toolCalls, messages.suffix(2).first?.toolCalls)
            XCTAssertEqual(fitted.messages.last?.toolCallID, "test-\(oldCount)")
            XCTAssertEqual(fitted.messages.last?.content, messages.last?.content)
            XCTAssertEqual(messages.suffix(2).first?.reasoningContent, reasoning,
                "Compaction candidates must leave the live history unchanged until selection")
        }
    }

    @MainActor
    func testMeasuredCompactionFitsHugeRecentGitStatusWithCallPairAndOwnerRequirements() async throws {
        let task = "Finish the package, build and test it, then commit."
        let requirement = "Keep Package.swift and Sources/NumberKit.swift unchanged. " + String(repeating: "Preserve owner files. ", count: 40)
        let error = "error: source changes are not staged"
        let rows = (0..<2_215).map { "\tdeleted: .build/out/Intermediates.noindex/NumberKit.build/Objects-normal/arm64/file-\($0).o" }
        let output = "[exit status 1]\nOn branch main\n" + rows.prefix(1_100).joined(separator: "\n")
            + "\n\(error)\n" + rows.suffix(1_115).joined(separator: "\n") + "\nno changes added to commit\n"
        for oldCount in [0, 5] {
            var messages: [Chat.Message] = [.system("stable-system"), .user(task), .user(requirement)]
            var gguf: [GGUFChatMessage] = [.init(role: "system", content: "stable-system"),
                .init(role: "user", content: task), .init(role: "user", content: requirement)]
            for index in 0...oldCount {
                let call = ToolCall(function: .init(name: "terminal", arguments: ["command": .string("git status")]), id: "status-\(index)")
                let content = index == oldCount ? output : "[exit status 0]\nearlier result \(index)"
                messages += [.assistant("", toolCalls: [call]), .tool(content, id: call.id)]
                var request = GGUFChatMessage(role: "assistant", content: "")
                request.toolCalls = [call]; request.nativeContent = ""
                var result = GGUFChatMessage(role: "tool", content: content)
                result.nativeContent = content; result.toolCallID = call.id
                gguf += [request, result]
            }
            var mlxMeasurements = 0
            let mlx = try await AgentMeasuredTranscriptPolicy.compactToFit(messages, task: task, contextLimit: 4_096) { candidate in
                mlxMeasurements += 1
                return try JSONSerialization.data(withJSONObject: DefaultMessageGenerator().generate(messages: candidate)).count / 2 + 256
            }
            var ggufMeasurements = 0
            let fitted = try await AgentMeasuredTranscriptPolicy.compactToFit(gguf, task: task, contextLimit: 4_096) { candidate in
                ggufMeasurements += 1
                return try JSONSerialization.data(withJSONObject: GGUFChatMessage.templateMessages(candidate, fields: [])).count / 2 + 256
            }
            XCTAssertLessThan(try XCTUnwrap(mlx.tokens), 4_096)
            XCTAssertLessThan(try XCTUnwrap(fitted.tokens), 4_096)
            XCTAssertGreaterThan(mlxMeasurements, 1)
            XCTAssertGreaterThan(ggufMeasurements, 1)
            XCTAssertEqual(Array(mlx.messages.prefix(2)).map(\.content), ["stable-system", task])
            XCTAssertTrue(mlx.messages.contains { $0.role == .user && $0.content == requirement })
            XCTAssertTrue(fitted.messages.contains { $0.role == "user" && $0.content == requirement })
            for content in [try XCTUnwrap(mlx.messages.last?.content), try XCTUnwrap(fitted.messages.last?.nativeContent)] {
                XCTAssertTrue(content.contains("[exit status 1]"))
                XCTAssertTrue(content.contains(error))
                XCTAssertTrue(content.contains("no changes added to commit"))
            }
            let rendered = DefaultMessageGenerator().generate(messages: mlx.messages)
            XCTAssertEqual(rendered.last?["tool_call_id"] as? String, "status-\(oldCount)")
            XCTAssertEqual(fitted.messages.suffix(2).first?.toolCalls, gguf.suffix(2).first?.toolCalls)
            XCTAssertEqual(fitted.messages.last?.toolCallID, "status-\(oldCount)")
            XCTAssertEqual(messages.last?.content, output, "Candidate measurement must not mutate the live input")
            XCTAssertEqual(gguf.last?.nativeContent, output)
        }
    }

    @MainActor
    func testMeasuredCompactionPreservesCurrentFileAndBoundsRepeatedErrorsWithoutDroppingRecentPair() async throws {
        let task = "Write the supplied source and finish."
        let call = ToolCall(function: .init(name: "write_file", arguments: [
            "path": .string("Sources/NumberKit.swift"), "content": .string(String(repeating: "let source = 1\n", count: 500)),
            "options": .object(["overwrite": .bool(true)]),
        ]), id: "large-write")
        let errors = "[exit status 1]\nerror: first diagnostic\n"
            + (0..<5_000).map { "error: repeated failure \($0)" }.joined(separator: "\n") + "\nerror: last diagnostic\n"
        var request = GGUFChatMessage(role: "assistant", content: "")
        request.toolCalls = [call]; request.nativeContent = ""
        var result = GGUFChatMessage(role: "tool", content: errors)
        result.toolCallID = call.id; result.nativeContent = errors
        var measurements = 0
        let fitted = try await AgentMeasuredTranscriptPolicy.compactToFit([
            GGUFChatMessage(role: "system", content: "stable"), .init(role: "user", content: task), request, result
        ], task: task, contextLimit: 8_192) { candidate in
            measurements += 1
            return try JSONSerialization.data(withJSONObject: GGUFChatMessage.templateMessages(candidate, fields: [])).count / 2 + 256
        }
        XCTAssertLessThan(try XCTUnwrap(fitted.tokens), 8_192)
        XCTAssertLessThan(measurements, 25, "Unchanged projections must not be tokenized repeatedly")
        XCTAssertEqual(fitted.messages.map(\.role), ["system", "user", "assistant", "tool"])
        let compactCall = try XCTUnwrap(fitted.messages[2].toolCalls.first)
        XCTAssertEqual(compactCall.id, call.id)
        XCTAssertEqual(compactCall.function.name, call.function.name)
        XCTAssertEqual(compactCall.function.arguments["path"], call.function.arguments["path"])
        XCTAssertEqual(compactCall.function.arguments["options"], call.function.arguments["options"])
        guard case .string(let content) = compactCall.function.arguments["content"] else { return XCTFail("String argument shape changed") }
        XCTAssertEqual(.string(content), call.function.arguments["content"])
        XCTAssertEqual(fitted.messages[3].toolCallID, call.id)
        XCTAssertTrue(fitted.messages[3].content.contains("error: first diagnostic"))
        XCTAssertTrue(fitted.messages[3].content.contains("error: last diagnostic"))
    }

    @MainActor
    func testTightFittingKeepsLatestReadAndBoundedBuildAndTestErrors() async throws {
        let task = "Repair the library using these existing files."
        let current = String(repeating: "public let source = 1\n", count: 200)
        let buildError = "[exit status 1]\nerror: no such module NumberKit\n" + String(repeating: "build details\n", count: 50)
        let testError = "[exit status 1]\nXCTAssertEqual failed: 3 != 4\n" + String(repeating: "test details\n", count: 50)
        var messages: [Chat.Message] = [.user(task)]
        func append(_ name: String, _ arguments: [String: JSONValue], _ result: String, id: String) {
            let call = ToolCall(function: .init(name: name, arguments: arguments), id: id)
            messages += [.assistant("", toolCalls: [call]), .tool(result, id: id)]
        }
        append("read_file", ["path": .string("A.swift")], "OLD READ", id: "old")
        append("read_file", ["path": .string("A.swift")], current, id: "read")
        append("terminal", ["command": .string("swift build")], buildError, id: "build")
        append("terminal", ["command": .string("swift test")], testError, id: "test")
        for index in 0..<8 { append("terminal", ["command": .string("pwd")], "workspace", id: "pwd-\(index)") }
        let fitted = try await AgentMeasuredTranscriptPolicy.compactToFit(messages, task: task, contextLimit: 32) {
            try JSONSerialization.data(withJSONObject: DefaultMessageGenerator().generate(messages: $0)).count
        }
        for exact in [current, buildError, testError] {
            XCTAssertTrue(fitted.messages.contains { $0.content == exact }, "Current source and latest diagnostics must survive a soft target")
        }
        XCTAssertGreaterThan(try XCTUnwrap(fitted.tokens), 32)
    }

    @MainActor
    func testFailedOrUnconfirmedWriteNeverSupersedesTheCurrentFile() async throws {
        let task = "Keep the working file and repair its next version."
        for outcome in ["[tool-result ref=new status=failed digest=x]\nError: no bytes written",
                        "[tool-result ref=new status=declined digest=x]\nThe user declined the operation",
                        "[tool-result ref=new status=unknown digest=x]\nOutcome unknown", ""] {
            let current = ToolCall(function: .init(name: "write_file", arguments: [
                "path": .string("Main.swift"), "content": .string(String(repeating: "CURRENT\n", count: 200))]), id: "current")
            let attempted = ToolCall(function: .init(name: "write_file", arguments: [
                "path": .string("Main.swift"), "content": .string(String(repeating: "ATTEMPT\n", count: 200))]), id: "new")
            var messages: [Chat.Message] = [.user(task), .assistant("", toolCalls: [current]),
                .tool("[tool-result ref=current status=completed digest=x]\nOK: wrote 1600 bytes to Main.swift", id: "current"),
                .assistant("", toolCalls: [attempted])]
            if !outcome.isEmpty { messages.append(.tool(outcome, id: "new")) }
            let fitted = try await AgentMeasuredTranscriptPolicy.compactToFit(messages, task: task, contextLimit: 32) {
                try JSONSerialization.data(withJSONObject: DefaultMessageGenerator().generate(messages: $0)).count
            }
            let rows = DefaultMessageGenerator().generate(messages: fitted.messages)
            let calls = try rows.compactMap { $0["tool_calls"] }.flatMap {
                try JSONDecoder().decode([ToolCall].self, from: JSONSerialization.data(withJSONObject: $0))
            }
            XCTAssertEqual(calls, [current, attempted], "A target smaller than the files must not truncate their arguments")
            XCTAssertGreaterThan(try XCTUnwrap(fitted.tokens), 32)
        }
    }

    @MainActor
    func testFittingKeepsPlanPatchAndTerminalHeredocArgumentsWhenTargetCannotFit() async throws {
        let task = "Finish the requested source and keep the plan."
        let calls = [
            ToolCall(function: .init(name: "update_plan", arguments: ["plan": .string(String(repeating: "Keep requirement\n", count: 500))]), id: "plan"),
            ToolCall(function: .init(name: "edit_file", arguments: ["path": .string("A.swift"),
                "old_string": .string("OLD"), "new_string": .string(String(repeating: "NEW\n", count: 500))]), id: "edit"),
            ToolCall(function: .init(name: "terminal", arguments: ["command": .string("cat > B.swift <<'EOF'\n"
                + String(repeating: "let current = 42\n", count: 500) + "EOF")]), id: "terminal")
        ]
        var messages: [Chat.Message] = [.user(task)]
        for call in calls { messages += [.assistant("", toolCalls: [call]), .tool("OK", id: call.id)] }
        let fitted = try await AgentMeasuredTranscriptPolicy.compactToFit(messages, task: task, contextLimit: 32) {
            try JSONSerialization.data(withJSONObject: DefaultMessageGenerator().generate(messages: $0)).count
        }
        let rows = DefaultMessageGenerator().generate(messages: fitted.messages)
        let actual = try rows.compactMap { $0["tool_calls"] }.flatMap {
            try JSONDecoder().decode([ToolCall].self, from: JSONSerialization.data(withJSONObject: $0))
        }
        XCTAssertEqual(actual, calls)
        XCTAssertGreaterThan(try XCTUnwrap(fitted.tokens), 32)
    }

    @MainActor
    func testGGUFCompactionRewritesSerializedSupersededCallsAndKeepsNewestEnvelopeWhole() async throws {
        let task = "Create Main.swift."
        let old = ToolCall(function: .init(name: "write_file", arguments: ["path": .string("Main.swift"),
            "content": .string(String(repeating: "OLD SOURCE\n", count: 500))]), id: "old")
        let current = ToolCall(function: .init(name: "write_file", arguments: ["path": .string("Main.swift"),
            "content": .string(String(repeating: "CURRENT SOURCE\n", count: 500))]), id: "new")
        for render in [DefaultToolProtocol.requestText, GGUFToolProtocol.atemEnvelope] {
            var messages: [GGUFChatMessage] = [.init(role: "user", content: task)]
            for call in [old, current] {
                var request = GGUFChatMessage(role: "assistant", content: try render(call))
                request.toolCalls = [call]; request.nativeContent = ""
                var result = GGUFChatMessage(role: "tool", content: "OK: wrote 6000 bytes to Main.swift")
                result.toolCallID = call.id; result.nativeContent = result.content
                messages += [request, result]
            }
            let fitted = try await AgentMeasuredTranscriptPolicy.compactToFit(messages, task: task, contextLimit: 32) {
                $0.reduce(0) { $0 + $1.content.utf8.count }
            }
            XCTAssertFalse(fitted.messages[1].content.contains("OLD SOURCE"))
            XCTAssertTrue(fitted.messages[1].content.contains("superseded by a later write"))
            XCTAssertEqual(fitted.messages[3].content, try render(current))
            XCTAssertEqual(fitted.messages[3].toolCalls, [current])
            XCTAssertGreaterThan(try XCTUnwrap(fitted.tokens), 32)
        }
    }

    @MainActor
    func testBadReplyHistoryCompactsWithoutAnyToolCalls() {
        let task = "Build the requested package and tests."
        var messages: [Chat.Message] = [.system("stable-system"), .user(task)]
        for _ in 0..<100 {
            messages += [.assistant("I will create the files now."), .user(AgentTurnDriver.continuationNudge)]
        }
        let compact = AgentMeasuredTranscriptPolicy.compact(messages, task: task)
        XCTAssertEqual(Array(compact.prefix(2)).map(\.content), ["stable-system", task])
        XCTAssertEqual(Array(compact.suffix(4)).map(\.content), Array(messages.suffix(4)).map(\.content))
        XCTAssertLessThan(compact.reduce(0) { $0 + $1.content.count }, messages.reduce(0) { $0 + $1.content.count })
        XCTAssertTrue(compact[2].content.contains("Repeated"))
        let gguf = messages.map { GGUFChatMessage(role: $0.role.rawValue, content: $0.content) }
        XCTAssertEqual(AgentMeasuredTranscriptPolicy.compact(gguf, task: task).map(\.content), compact.map(\.content))
    }

    func testCompactionKeepsLongOwnerRequirementsAndDoesNotGrowRepeatedSummaries() {
        let task = "Create the requested library."
        let instruction = String(repeating: "Keep this requirement.\n", count: 500)
            + "OWNER-MIDDLE-REQUIREMENT: use checked addition and preserve existing files.\n"
            + String(repeating: "Keep that requirement too.\n", count: 500)
        var messages: [Chat.Message] = [.system("stable-system"), .user(task)]
        for index in 0..<20 {
            if index == 3 { messages.append(.user(instruction)) }
            let call = ToolCall(function: .init(name: "read_file", arguments: ["path": .string("file\(index)")]), id: "call-\(index)")
            messages += [.assistant("", toolCalls: [call]),
                .tool(String(repeating: "observation \(index)\n", count: 500), id: call.id)]
        }
        var gguf = messages.map { GGUFChatMessage(role: $0.role.rawValue, content: $0.content) }
        for _ in 0..<8 {
            let previousSize = messages.reduce(0) { $0 + $1.content.utf8.count }
            let previousGGUFSize = gguf.reduce(0) { $0 + $1.content.utf8.count }
            messages = AgentMeasuredTranscriptPolicy.compact(messages, task: task)
            gguf = AgentMeasuredTranscriptPolicy.compact(gguf, task: task)
            XCTAssertEqual(Array(messages.prefix(2)).map(\.content), ["stable-system", task])
            XCTAssertTrue(messages.contains { $0.role == .user && $0.content == instruction })
            XCTAssertTrue(gguf.contains { $0.role == "user" && $0.content == instruction })
            XCTAssertLessThanOrEqual(messages.reduce(0) { $0 + $1.content.utf8.count }, previousSize)
            XCTAssertLessThanOrEqual(gguf.reduce(0) { $0 + $1.content.utf8.count }, previousGGUFSize)
            let headers = messages.reduce(0) { $0 + $1.content.components(separatedBy: "[Earlier exchanges summarized;").count - 1 }
            XCTAssertLessThanOrEqual(headers, 1, "Repeated compaction must not nest old summary headers")
        }
    }

    func testSingleHugeToolResultCompactsWithErrorsAndPairingIntact() {
        let task = "Fix the failure and finish the package."
        let call = ToolCall(function: .init(name: "terminal", arguments: ["command": .string("swift test")]), id: "test-1")
        let error = "error: missing return in sum"
        let output = "START\n" + String(repeating: "build progress\n", count: 4_000)
            + error + "\n" + String(repeating: "build progress\n", count: 4_000) + "END\n"
        let messages: [Chat.Message] = [.system("stable-system"), .user(task),
            .assistant("", toolCalls: [call]), .tool(output, id: call.id)]
        let compact = AgentMeasuredTranscriptPolicy.compact(messages, task: task)
        XCTAssertEqual(compact.map { $0.role.rawValue }, messages.map { $0.role.rawValue })
        XCTAssertEqual(Array(compact.prefix(2)).map(\.content), ["stable-system", task])
        XCTAssertTrue(compact.last!.content.contains(error))
        XCTAssertTrue(compact.last!.content.hasPrefix("START"))
        XCTAssertTrue(compact.last!.content.contains("END"))
        XCTAssertLessThan(compact.last!.content.count, output.count)
        let rendered = DefaultMessageGenerator().generate(messages: compact)
        XCTAssertEqual(rendered.last?["tool_call_id"] as? String, call.id)
        let calls = rendered[2]["tool_calls"] as? [[String: any Sendable]]
        XCTAssertEqual(calls?.first?["id"] as? String, call.id)
        var request = GGUFChatMessage(role: "assistant", content: "")
        request.toolCalls = [call]; request.nativeContent = ""
        var result = GGUFChatMessage(role: "tool", content: output)
        result.toolCallID = call.id; result.nativeContent = output
        let gguf = AgentMeasuredTranscriptPolicy.compact([
            GGUFChatMessage(role: "system", content: "stable-system"), .init(role: "user", content: task), request, result
        ], task: task)
        XCTAssertEqual(gguf.map(\.content), compact.map(\.content))
        XCTAssertEqual(gguf[2].toolCalls, [call])
        XCTAssertEqual(gguf[3].toolCallID, call.id)
        XCTAssertEqual(gguf[3].nativeContent, compact.last?.content)
    }

    @MainActor
    func testModelListingsHideBuildScratchContentsAndKeepProductExplanation() async throws {
        let root = try makeBuildScratchFixture()
        defer { try? FileManager.default.removeItem(at: root) }
        let toolbox = AgentToolbox(
            root: root,
            requestApproval: { _, _ in
                XCTFail("A directory listing must not request mutation approval")
                return false
            },
            onEvent: { _, _, _, _ in }
        )

        let listing = try await toolbox.dispatch(
            name: "list_files", arguments: ["depth": .int(3)]
        )
        XCTAssertTrue(listing.contains("Sources/Calculator.swift"), listing)
        XCTAssertTrue(listing.contains("Not listed (build output): .build/"), listing)
        XCTAssertTrue(listing.contains("Swift package products are under .build/out/Products/<Debug|Release>/ or .build/<triple>/<debug|release>/"), listing)
        XCTAssertFalse(listing.contains(".llmini-build"), listing)
        XCTAssertFalse(listing.contains("Scratch.swift"), listing)
        XCTAssertFalse(listing.contains(".git"), listing)

        for path in [".llmini-build", ".build", ".git", "Nested/.llmini-build"] {
            let nested = try await toolbox.dispatch(
                name: "list_files", arguments: ["path": .string(path), "depth": .int(3)]
            )
            XCTAssertFalse(nested.contains("Scratch.swift"), nested)
        }
    }

    func testFolderAndAgentSnapshotsHideBuildScratchEvenWhenNamedAndActive() async throws {
        let root = try makeBuildScratchFixture()
        defer { try? FileManager.default.removeItem(at: root) }
        let policy = WorkspacePathPolicy(rootURL: root)
        let query = "Read .llmini-build/SwiftPM/Scratch.swift and .build/Scratch.swift"
        let folder = try await ProjectContext.snapshot(policy: policy, query: query)
        let agent = try await AgentContextEngine.snapshot(
            policy: policy, query: query,
            activeFiles: [".llmini-build/SwiftPM/Scratch.swift", ".build/Scratch.swift"]
        )
        for snapshot in [folder.promptBlock, agent.promptBlock] {
            XCTAssertTrue(snapshot.contains("Sources/Calculator.swift"), snapshot)
            XCTAssertFalse(snapshot.contains(".llmini-build"), snapshot)
            XCTAssertFalse(snapshot.contains(".build"), snapshot)
            XCTAssertFalse(snapshot.contains("Scratch.swift"), snapshot)
            XCTAssertFalse(snapshot.contains("HIDDEN-SCRATCH"), snapshot)
        }
        XCTAssertTrue(agent.selectedFiles.allSatisfy { !ProjectContext.isHiddenFromModelListing($0) })
        XCTAssertTrue(ProjectContext.skipDirs.contains(".llmini-build"))
        XCTAssertTrue(ProjectContext.skipDirs.contains(".build"))
    }

    private func makeBuildScratchFixture() throws -> URL {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("LLMini-BuildScratch-\(UUID().uuidString)", isDirectory: true)
        for path in ["Sources/Calculator.swift", ".llmini-build/SwiftPM/Scratch.swift",
                     ".build/Scratch.swift", ".git/Scratch.swift", "Nested/.llmini-build/Scratch.swift"] {
            let file = root.appendingPathComponent(path)
            try FileManager.default.createDirectory(
                at: file.deletingLastPathComponent(), withIntermediateDirectories: true
            )
            let text = path.hasPrefix("Sources/") ? "struct Calculator {}" : "HIDDEN-SCRATCH"
            try Data(text.utf8).write(to: file)
        }
        return root
    }

    func testFolderContextListsProbeWithoutInjectingItsUTF8ContentsWhenNamed() async throws {
        let fixture = try makeProbeFixture()
        defer { try? FileManager.default.removeItem(at: fixture.root) }

        let snapshot = try await ProjectContext.snapshot(
            policy: WorkspacePathPolicy(rootURL: fixture.root),
            query: "Read \(fixture.relativePath) and report its marker."
        )

        XCTAssertTrue(snapshot.promptBlock.contains(fixture.relativePath))
        XCTAssertTrue(snapshot.promptBlock.contains(fixture.visibleControl))
        XCTAssertFalse(snapshot.promptBlock.contains("## \(fixture.relativePath)"))
        XCTAssertFalse(snapshot.promptBlock.contains(fixture.marker))
        XCTAssertFalse(snapshot.promptBlock.contains(fixture.secondLine))
        XCTAssertLessThanOrEqual(snapshot.promptBlock.count, ProjectContext.maxTotalChars)
    }

    func testAgentContextListsProbeWithoutInjectingItsUTF8ContentsWhenNamedAndActive() async throws {
        let fixture = try makeProbeFixture()
        defer { try? FileManager.default.removeItem(at: fixture.root) }

        let snapshot = try await AgentContextEngine.snapshot(
            policy: WorkspacePathPolicy(rootURL: fixture.root),
            query: "Read \(fixture.relativePath) and report its marker.",
            activeFiles: [fixture.relativePath]
        )

        XCTAssertTrue(snapshot.promptBlock.contains(fixture.relativePath))
        XCTAssertTrue(snapshot.promptBlock.contains(fixture.visibleControl))
        XCTAssertFalse(snapshot.selectedFiles.contains(fixture.relativePath))
        XCTAssertFalse(snapshot.promptBlock.contains("## \(fixture.relativePath)"))
        XCTAssertFalse(snapshot.promptBlock.contains(fixture.marker))
        XCTAssertFalse(snapshot.promptBlock.contains(fixture.secondLine))
        XCTAssertLessThanOrEqual(
            snapshot.promptBlock.utf8.count,
            AgentContextEngine.maximumPromptBytes
        )
    }

    @MainActor
    func testUnifiedReadFileReturnsProbeContentsWithinReadOnlyPermissionAndPageBounds() async throws {
        let fixture = try makeProbeFixture()
        defer { try? FileManager.default.removeItem(at: fixture.root) }
        let fileURL = fixture.root.appendingPathComponent(fixture.relativePath)
        let originalBytes = try Data(contentsOf: fileURL)
        let toolbox = AgentToolbox(
            root: fixture.root,
            projectMemoryEnabled: false,
            requestApproval: { _, _ in
                XCTFail("A read-only probe must not request mutation approval")
                return false
            },
            onEvent: { _, _, _, _ in }
        )
        let runtime = try AgentToolRouter(agent: toolbox).makeUnifiedRuntime()
        let call = AgentRuntime.ToolCall(
            name: "read_file",
            arguments: [
                "path": .string(fixture.relativePath),
                "start_line": .int(1),
                "line_count": .int(1),
            ]
        )

        let result = await runtime.execute(
            call,
            context: .init(
                taskID: UUID(),
                workspaceRoot: fixture.root,
                permissionProfile: [.readOnly]
            ),
            maximumAttempts: 1
        )

        XCTAssertNil(result.error)
        XCTAssertEqual(result.toolName, "read_file")
        XCTAssertTrue(result.content.contains("1 | marker=\(fixture.marker)"))
        XCTAssertFalse(result.content.contains(fixture.secondLine))
        XCTAssertTrue(result.content.contains("call read_file with start_line 2"))
        XCTAssertLessThan(result.content.utf8.count, 512)
        let trace = await runtime.executionTrace()
        XCTAssertEqual(trace.count, 1)
        XCTAssertEqual(trace.first?.permission, .readOnly)
        XCTAssertEqual(trace.first?.result.callID, call.id)
        XCTAssertNil(trace.first?.result.error)
        XCTAssertEqual(try Data(contentsOf: fileURL), originalBytes)
    }

    func testRepositoryMapSelectsRelevantAndActiveFilesWithoutReadingWholeRepo() async throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("LLMini-Context-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try Data("struct PaymentCoordinator {}\nTARGET-CONTENT".utf8).write(
            to: root.appendingPathComponent("PaymentCoordinator.swift")
        )
        for index in 0..<20 {
            try Data("struct Irrelevant\(index) {}\nUNRELATED-\(index)".utf8).write(
                to: root.appendingPathComponent("Irrelevant\(index).swift")
            )
        }

        let snapshot = try await AgentContextEngine.snapshot(
            policy: WorkspacePathPolicy(rootURL: root),
            query: "Fix PaymentCoordinator.swift",
            activeFiles: []
        )

        XCTAssertTrue(snapshot.selectedFiles.contains("PaymentCoordinator.swift"))
        XCTAssertTrue(snapshot.promptBlock.contains("TARGET-CONTENT"))
        XCTAssertTrue(snapshot.promptBlock.contains("PaymentCoordinator.swift"))
        XCTAssertLessThanOrEqual(
            snapshot.promptBlock.utf8.count,
            AgentContextEngine.maximumPromptBytes
        )
        XCTAssertLessThan(snapshot.selectedFiles.count, 21)
    }

    /// the Agent prompt carries the tree only; contents come from tools.
    func testAgentMapCanOmitFileContents() async throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("LLMini-Context-MapOnly-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try Data("struct PaymentCoordinator {}\nTARGET-CONTENT".utf8)
            .write(to: root.appendingPathComponent("PaymentCoordinator.swift"))
        let snapshot = try await AgentContextEngine.snapshot(
            policy: WorkspacePathPolicy(rootURL: root), query: "Fix PaymentCoordinator.swift",
            activeFiles: [], includesSnippets: false)
        XCTAssertTrue(snapshot.promptBlock.contains("PaymentCoordinator.swift"))
        XCTAssertFalse(snapshot.promptBlock.contains("TARGET-CONTENT"))
        XCTAssertFalse(snapshot.promptBlock.contains("sampled below"))
        XCTAssertTrue(snapshot.selectedFiles.contains("PaymentCoordinator.swift"), "active-file tracking keeps its candidates")
    }

    func testRepositoryMapStillIncludesAFileAfterAMetadataOnlyStamp() async throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("LLMini-Context-Xattr-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let url = root.appendingPathComponent("PaymentCoordinator.swift")
        try Data("struct PaymentCoordinator {}\nTARGET-CONTENT".utf8).write(to: url)
        let stamp = try TestMetadataStamp.apply(to: url)
        XCTAssertNotEqual(stamp.before, stamp.after)
        XCTAssertTrue(stamp.after.matchesContents(of: stamp.before))

        let snapshot = try await AgentContextEngine.snapshot(
            policy: WorkspacePathPolicy(rootURL: root),
            query: "Fix PaymentCoordinator.swift",
            activeFiles: []
        )
        XCTAssertTrue(snapshot.selectedFiles.contains("PaymentCoordinator.swift"))
        XCTAssertTrue(snapshot.promptBlock.contains("TARGET-CONTENT"))
    }

    func testActivePathTrackingIsBoundedAndRejectsTraversal() {
        var files = (0..<20).map { "Sources/File\($0).swift" }
        let safe = AgentRuntime.ToolCall(
            name: "read_file",
            arguments: ["path": .string("Sources/Active.swift")]
        )
        files = AgentContextEngine.updatingActiveFiles(files, with: safe)
        XCTAssertEqual(files.last, "Sources/Active.swift")
        XCTAssertEqual(files.count, AgentContextEngine.maximumActiveFiles)

        let traversal = AgentRuntime.ToolCall(
            name: "read_file",
            arguments: ["path": .string("../outside.txt")]
        )
        XCTAssertEqual(
            AgentContextEngine.updatingActiveFiles(files, with: traversal),
            files
        )
    }

    func testToolResultSummaryIsBoundedAndRetainsDiagnostics() {
        let output = String(repeating: "normal build output\n", count: 600)
            + "Sources/App.swift:42: error: cannot find symbol\n"
            + String(repeating: "tail\n", count: 600)
        let summary = AgentContextEngine.summarizedToolContent(output)
        XCTAssertLessThanOrEqual(
            summary.utf8.count,
            AgentContextEngine.maximumToolSummaryBytes
        )
        XCTAssertTrue(summary.contains("error: cannot find symbol"))
        // The marker says the middle was dropped without ever quoting a line
        // count, which a model read as the source file's length.
        XCTAssertTrue(summary.contains("middle omitted"))
        XCTAssertFalse(summary.contains(" lines "))
    }

    func testRepeatedFailureKeepsItsReasonInDurableHistory() async throws {
        let store = AgentRuntime.StateStore(
            state: AgentRuntime.AgentState(task: "Run the build script")
        )
        let now = Date()
        var last: AgentRuntime.AgentState?
        for index in 0..<2 {
            let call = AgentRuntime.ToolCall(
                name: "read_file",
                arguments: ["path": .string("A.swift"), "line_count": .string("\(index)")]
            )
            _ = await store.preparingTool(call)
            last = await store.record(.init(
                callID: call.id,
                toolName: call.name,
                content: "Error: Invalid tool arguments: Argument line_count must be integer",
                error: .invalidArguments("Argument line_count must be integer"),
                startedAt: now,
                finishedAt: now,
                attempt: 1,
                wasTruncated: false
            ))
        }
        let state = try XCTUnwrap(last)
        XCTAssertFalse(state.toolHistory[1].content.contains("Duplicate unchanged observation"))
        XCTAssertTrue(state.toolHistory[1].content.contains("must be integer"), state.toolHistory[1].content)
    }

    func testDifferentCallsWithTheSameOutputKeepTheirResults() async throws {
        // A1 ran different mkdir and mv scripts that printed nothing; each was
        // told "Do not repeat this call" (build 204 bench6).
        let store = AgentRuntime.StateStore(
            state: AgentRuntime.AgentState(task: "Lay out the package folders")
        )
        let now = Date()
        var last: AgentRuntime.AgentState?
        for path in ["create_dirs.sh", "rename_dir.sh"] {
            let call = AgentRuntime.ToolCall(
                name: "run_project_command",
                arguments: ["kind": .string("script"), "path": .string(path)]
            )
            _ = await store.preparingTool(call)
            last = await store.record(.init(
                callID: call.id,
                toolName: call.name,
                content: "process finished",
                error: nil,
                startedAt: now,
                finishedAt: now,
                attempt: 1,
                wasTruncated: false
            ))
        }
        let state = try XCTUnwrap(last)
        XCTAssertFalse(state.toolHistory[1].content.contains("Duplicate unchanged observation"), state.toolHistory[1].content)
        XCTAssertTrue(state.toolHistory[1].content.contains("process finished"), state.toolHistory[1].content)
    }

    func testDurableToolHistoryPreservesRepeatedResultAcrossCallReferences() async {
        let store = AgentRuntime.StateStore(
            state: AgentRuntime.AgentState(task: "Inspect the same file twice")
        )
        let firstCall = AgentRuntime.ToolCall(
            name: "read_file",
            arguments: ["path": .string("Sources/App.swift")]
        )
        let secondCall = AgentRuntime.ToolCall(
            name: "read_file",
            arguments: ["path": .string("Sources/App.swift")]
        )
        let now = Date()

        _ = await store.preparingTool(firstCall)
        _ = await store.record(.init(
            callID: firstCall.id,
            toolName: firstCall.name,
            content: "unchanged source",
            error: nil,
            startedAt: now,
            finishedAt: now,
            attempt: 1,
            wasTruncated: false
        ))
        _ = await store.preparingTool(secondCall)
        let state = await store.record(.init(
            callID: secondCall.id,
            toolName: secondCall.name,
            content: "unchanged source",
            error: nil,
            startedAt: now,
            finishedAt: now,
            attempt: 1,
            wasTruncated: false
        ))

        XCTAssertNotEqual(firstCall.id, secondCall.id)
        XCTAssertFalse(state.toolHistory[1].content.contains("Duplicate unchanged observation"))
        XCTAssertTrue(state.toolHistory[1].content.contains("unchanged source"))
        XCTAssertTrue(state.toolHistory[1].content.contains(secondCall.id.uuidString.lowercased()))
        XCTAssertEqual(state.contextState.exchanges.count, 2)
    }

    func testAgentEffectiveBudgetUsesRealWindowWithoutDoubleSafetyMargin() {
        let budget = AgentContextBudget.calibrated(
            modelMaximumTokens: 262_144,
            backendSafePrefillTokens: nil,
            generationReserveTokens: 4_096,
            expectedToolOutputTokens: 1_024
        )

        XCTAssertEqual(budget.modelMaximumTokens, 262_144)
        XCTAssertNil(budget.backendSafePrefillTokens)
        XCTAssertEqual(budget.effectivePromptTokens, 262_143)
        XCTAssertEqual(budget.safetyMarginTokens, 0)
        XCTAssertFalse(budget.requiresCompaction(currentPromptTokens: 200_000))
        XCTAssertFalse(budget.requiresCompaction(currentPromptTokens: 257_024))
        XCTAssertTrue(budget.requiresCompaction(currentPromptTokens: 262_144))
    }

    func testTaskOnlyStateQualifiesForEarliestCanonicalRecovery() {
        let state = AgentRuntime.AgentState(task: "Inspect the repository")
        XCTAssertTrue(AgentContextEngine.hasMinimumDurableState(state))

        let blank = AgentRuntime.AgentState(task: " ")
        XCTAssertFalse(AgentContextEngine.hasMinimumDurableState(blank))
    }

    func testRepeatedSameStateCompactionBacksOffThenStopsAndProgressResetsIt() {
        var guardState = AgentCompactionLoopGuard()
        XCTAssertEqual(guardState.register(progressKey: "step-0"), 0)
        XCTAssertEqual(guardState.register(progressKey: "step-0"), 1)
        XCTAssertNil(guardState.register(progressKey: "step-0"))
        XCTAssertEqual(guardState.register(progressKey: "step-1"), 0)
        XCTAssertEqual(guardState.totalAttempts, 3)
    }

    func testCanonicalAgentCompactionSummaryIsDeterministicAndBounded() {
        var state = AgentRuntime.AgentState(task: "Map the LLMmini project",
            maximumSteps: RunToolCallBudget.configuredLimit(0))
        state.phase = .observing
        state.currentStep = 7
        state.recoveryCount = 2
        state.contextCompactionCount = 1
        state.replanningCount = 3
        state.progressSummary = "Services inspected; continue with runtime files"
        state.permissionProfile = [.readOnly]
        state.tasks = [
            .init(title: "List root", status: .done),
            .init(title: "Inspect Agent Runtime", status: .running),
        ]
        state.activeFiles = ["LLMini/Services/AgentRuntime.swift"]
        let call = AgentRuntime.ToolCall(
            name: "read_file",
            arguments: [
                "path": .string("LLMini/Services/AgentRuntime.swift"),
            ]
        )
        let now = Date()
        let result = AgentRuntime.ToolResult(
            callID: call.id,
            toolName: call.name,
            content: "AgentState and StateStore declarations",
            error: nil,
            startedAt: now,
            finishedAt: now,
            attempt: 1,
            wasTruncated: false
        )
        var context = state.contextState
        context.prepare(call)
        context.record(result)
        state.contextState = context

        let first = AgentContextEngine.canonicalCompactionSummary(for: state)
        let second = AgentContextEngine.canonicalCompactionSummary(for: state)

        XCTAssertEqual(first, second)
        XCTAssertLessThanOrEqual(
            first.utf8.count,
            AgentContextEngine.maximumCompactionSummaryBytes
        )
        XCTAssertTrue(first.contains("originalTask: Map the LLMmini project"))
        XCTAssertTrue(first.contains("currentStep: 7 / \(RunToolCallBudget.unlimited)"))
        XCTAssertTrue(first.contains("[done] List root"))
        XCTAssertTrue(first.contains("LLMini/Services/AgentRuntime.swift"))
        XCTAssertTrue(first.contains("permissions: readOnly"))
        XCTAssertTrue(first.contains("recoveries: 2 / 3"))
        XCTAssertTrue(first.contains("[completed] read_file"))
    }

    func testEarlyCanonicalCompactionAfterThreeToolsRecoversSameTask() async {
        var initial = AgentRuntime.AgentState(task: "Inspect the repository")
        initial.tasks = [.init(title: "Inspect", status: .running)]
        initial.permissionProfile = [.readOnly]
        let store = AgentRuntime.StateStore(state: initial)

        for index in 1...3 {
            let call = AgentRuntime.ToolCall(
                name: index == 1 ? "list_files" : "read_file",
                arguments: ["path": .string("Sources/File\(index).swift")]
            )
            let beforeResult = await store.preparingTool(call)
            XCTAssertEqual(beforeResult.contextState.exchanges.last?.call, call)
            XCTAssertNil(beforeResult.contextState.exchanges.last?.result)

            let raw = String(repeating: "line \(index)\n", count: 2_000)
            let now = Date()
            _ = await store.record(.init(
                callID: call.id,
                toolName: call.name,
                content: raw,
                error: nil,
                startedAt: now,
                finishedAt: now,
                attempt: 1,
                wasTruncated: false
            ))
            XCTAssertGreaterThan(raw.utf8.count, AgentContextEngine.maximumToolSummaryBytes)
        }

        let before = await store.snapshot()
        _ = await store.recordContinuityTransition(
            phase: .compacting,
            summary: "Forced early pressure",
            stopReason: .budgetExceeded,
            compactionCount: 1
        )
        let recovered = await store.applyCompaction(
            summary: "Root listed; two relevant source files inspected.",
            promptTokens: 512
        )
        let running = await store.recordContinuityTransition(
            phase: .planning,
            summary: "Continue with the next action"
        )

        XCTAssertEqual(recovered.contextState.originalTask, before.task)
        XCTAssertEqual(recovered.tasks, before.tasks)
        XCTAssertEqual(recovered.permissionProfile, before.permissionProfile)
        XCTAssertEqual(recovered.currentStep, 3)
        XCTAssertEqual(recovered.contextState.exchanges.count, 3)
        XCTAssertTrue(recovered.contextState.exchanges.allSatisfy {
            ($0.result?.content.utf8.count ?? .max)
                <= AgentContextEngine.maximumToolSummaryBytes
        })
        XCTAssertEqual(
            running.executionTrace.suffix(3).map(\.phase),
            [.compacting, .recovering, .planning]
        )
    }

#if DEBUG
    func testCompactionFailureInjectionIsOneShot() {
        var injector = AgentCompactionFaultInjector()
        injector.arm()
        XCTAssertTrue(injector.consume())
        XCTAssertFalse(injector.consume())
    }

    func testInjectedFailureThenManualCanonicalRecoveryCompletesSameState() async {
        var initial = AgentRuntime.AgentState(task: "Map the project")
        initial.permissionProfile = [.readOnly]
        let store = AgentRuntime.StateStore(state: initial)

        _ = await store.recordContinuityTransition(
            phase: .compacting,
            summary: "Automatic compaction started",
            stopReason: .budgetExceeded
        )
        let paused = await store.recordContinuityTransition(
            phase: .recovering,
            summary: "Injected failure; paused resumably",
            stopReason: .compactionFailed
        )
        _ = await store.recordContinuityTransition(
            phase: .compacting,
            summary: "Manual Compact & Continue",
            stopReason: .compactionFailed
        )
        _ = await store.applyCompaction(
            summary: "Project root inspected; continue with Sources.",
            promptTokens: 384,
            reason: .compactionFailed
        )
        _ = await store.recordContinuityTransition(
            phase: .planning,
            summary: "Canonical state recovered"
        )
        let completed = await store.recordContinuityTransition(
            phase: .finished,
            summary: "Completed"
        )

        XCTAssertEqual(paused.task, completed.task)
        XCTAssertEqual(paused.id, completed.id)
        XCTAssertEqual(completed.permissionProfile, [.readOnly])
        XCTAssertEqual(
            completed.executionTrace.suffix(4).map(\.phase),
            [.compacting, .recovering, .planning, .finished]
        )
        XCTAssertEqual(
            completed.contextState.lastCompactionReason,
            .compactionFailed
        )
    }
#endif

    func testSuccessfulGitRepositoryOperationsCompleteOnlyTheirTaskRows() async throws {
        for name in ["git_add", "git_commit"] {
            let store = AgentRuntime.StateStore(state: .init(task: "Change source and run tests"))
            let call = AgentRuntime.ToolCall(name: name)
            _ = await store.preparingTool(call)
            let recorded = await store.record(taskBoardResult(call: call))
            let state = try JSONDecoder().decode(AgentRuntime.AgentState.self,
                from: JSONEncoder().encode(recorded))

            XCTAssertEqual(state.tasks.count, 1, name)
            XCTAssertEqual(state.tasks.first?.callID, call.id, name)
            XCTAssertEqual(state.tasks.first?.status, .done, name)
            XCTAssertEqual(state.replanningCount, 0, name)
            XCTAssertTrue(state.mutationReceipts.isEmpty, name)
            XCTAssertEqual(state.workspaceRevision, .zero, name)
            let verified = AgentRuntime.AgentCompletionGate.verifiedRequirements(in: state)
            XCTAssertFalse(verified.contains(.workspaceMutation), name)
            XCTAssertFalse(verified.contains(.build), name)
            XCTAssertFalse(verified.contains(.test), name)
        }
    }

    func testGitRepositoryTaskRowsRejectFailureLegacyAndUninvokedSuccess() async {
        let unsuccessful: [AgentRuntime.ToolOutcomeKind] = [
            .conflict, .declined, .policyRejected, .timedOut, .cancelled, .failed, .unknown
        ]
        for name in ["git_add", "git_commit"] {
            let call = AgentRuntime.ToolCall(name: name)
            var cases = unsuccessful.map { taskBoardResult(call: call, kind: $0) }
            cases.append(taskBoardResult(call: call, providerInvoked: false))
            cases.append(taskBoardResult(call: call, providerInvoked: nil))
            cases.append(taskBoardResult(call: call, error: .providerFailure("inconsistent success")))
            var legacy = taskBoardResult(call: call)
            legacy.outcomeKindStorage = nil
            cases.append(legacy)
            for result in cases {
                let store = AgentRuntime.StateStore(state: .init(task: "Stage approved files"))
                _ = await store.preparingTool(call)
                let state = await store.record(result)
                XCTAssertEqual(state.tasks.first?.status, .blocked, "\(name): \(result)")
                XCTAssertEqual(state.replanningCount, 1, name)
                XCTAssertTrue(state.mutationReceipts.isEmpty, name)
            }
        }
    }

    func testWorktreeTaskRowsStillNeedChangedBytesForTheirExactCall() async {
        for name in ["write_file", "edit_file", "replace_file_lines", "git_restore"] {
            let store = AgentRuntime.StateStore(state: .init(task: "Change source"))
            let call = AgentRuntime.ToolCall(name: name)
            _ = await store.preparingTool(call)
            let unproven = await store.record(taskBoardResult(call: call))
            XCTAssertEqual(unproven.tasks.first?.status, .blocked, name)

            let unchanged = await store.recordMutationReceipts([MutationReceipt(
                callID: call.id, relativePath: "Sources/Example.swift",
                previousContents: Data("before".utf8), resultingContents: Data("before".utf8)
            )])
            XCTAssertEqual(unchanged.tasks.first?.status, .blocked, name)
            let otherCall = await store.recordMutationReceipts([MutationReceipt(
                callID: UUID(), relativePath: "Sources/Other.swift",
                previousContents: Data("before".utf8), resultingContents: Data("after".utf8)
            )])
            XCTAssertEqual(otherCall.tasks.first?.status, .blocked, name)
            XCTAssertEqual(otherCall.replanningCount, 1, name)

            let proven = await store.recordMutationReceipts([MutationReceipt(
                callID: call.id, relativePath: "Sources/Example.swift",
                previousContents: Data("before".utf8), resultingContents: Data("after".utf8)
            )])
            XCTAssertEqual(proven.tasks.first?.status, .done, name)
            XCTAssertEqual(proven.tasks.first?.callID, call.id, name)
            XCTAssertEqual(proven.replanningCount, 0, name)
        }
    }

    func testGitProgressUsesResumedReadSuccessAndRetainsRedUntilGreen() async throws {
        let store = AgentRuntime.StateStore(state: .init(task: "Stage, inspect, and test"))
        let red = AgentRuntime.ToolCall(name: "run_project_command")
        _ = await store.preparingTool(red)
        _ = await store.record(taskBoardResult(call: red, kind: .failed,
                                             error: .providerFailure("one test failed")))
        let stage = AgentRuntime.ToolCall(name: "git_add")
        _ = await store.preparingTool(stage)
        _ = await store.record(taskBoardResult(call: stage))
        let paused = AgentRuntime.ToolCall(name: "git_diff")
        _ = await store.preparingTool(paused)
        _ = await store.record(taskBoardResult(call: paused, kind: .cancelled, error: .cancelled))
        let resumed = AgentRuntime.ToolCall(name: "git_diff")
        _ = await store.preparingTool(resumed)
        let afterRead = await store.record(taskBoardResult(call: resumed))
        let progress = AgentTaskProgressPresentationPolicy.presentation(for: afterRead.tasks)
        XCTAssertEqual(progress.rows.map(\.title), ["Build and test", "Stage approved files", "Review changes"])
        XCTAssertEqual(progress.rows.map(\.status), [.blocked, .done, .done])
        XCTAssertEqual(progress.completedCount, 2)
        XCTAssertEqual(afterRead.tasks.first { $0.callID == paused.id }?.status, .blocked,
                       "The cancelled historical read remains in canonical state")
        XCTAssertEqual(afterRead.tasks.first { $0.callID == resumed.id }?.status, .done)

        let green = AgentRuntime.ToolCall(name: "run_project_command")
        _ = await store.preparingTool(green)
        var greenResult = taskBoardResult(call: green)
        greenResult.projectCommandReceiptStorage = .init(
            commandKind: "swift", action: "test", packageManifestPath: "Package.swift",
            testFilter: "ExampleTests/testExample", configuration: "debug", processExitStatus: 0,
            terminationSignal: nil, executedTests: 1, passedTests: 1, workspaceEffect: .unchanged
        )
        greenResult.processMayHaveStartedStorage = true
        greenResult.projectWorkspaceEffectStorage = .unchanged
        let afterGreen = await store.record(greenResult)
        let finalProgress = AgentTaskProgressPresentationPolicy.presentation(for: afterGreen.tasks)
        XCTAssertEqual(finalProgress.rows.map(\.status), [.done, .done, .done])
        XCTAssertEqual(finalProgress.completedCount, 3)
        XCTAssertEqual(afterGreen.tasks.first { $0.callID == red.id }?.status, .blocked,
                       "The initial failed observation is never rewritten")
    }

    private func taskBoardResult(
        call: AgentRuntime.ToolCall,
        kind: AgentRuntime.ToolOutcomeKind = .succeeded,
        error: AgentRuntime.ToolError? = nil,
        providerInvoked: Bool? = true
    ) -> AgentRuntime.ToolResult {
        .init(callID: call.id, toolName: call.name, content: "owned task-board result",
              error: error, startedAt: .now, finishedAt: .now, attempt: 1, wasTruncated: false,
              outcomeKind: kind, providerWasInvoked: providerInvoked, processMayHaveStarted: false)
    }

    func testTaskBoardTracksDependenciesAndReplansAfterFailure() {
        var state = AgentRuntime.AgentState(task: "change and verify")
        let read = AgentRuntime.ToolCall(name: "read_file")
        AgentTaskBoard.prepare(call: read, state: &state)
        AgentTaskBoard.observe(result(call: read, error: nil), state: &state)
        let edit = AgentRuntime.ToolCall(name: "edit_file")
        AgentTaskBoard.prepare(call: edit, state: &state)
        AgentTaskBoard.observe(
            result(call: edit, error: .providerFailure("conflict")),
            state: &state
        )

        XCTAssertEqual(state.tasks.map(\.status), [.done, .blocked])
        XCTAssertEqual(state.tasks[1].dependencies, [state.tasks[0].id])
        XCTAssertEqual(state.replanningCount, 1)
    }

    func testAgentStateDecodesSnapshotFromBeforeContextFields() throws {
        let state = AgentRuntime.AgentState(task: "legacy")
        let encoded = try JSONEncoder().encode(state)
        var object = try XCTUnwrap(
            JSONSerialization.jsonObject(with: encoded) as? [String: Any]
        )
        object.removeValue(forKey: "activeFilesStorage")
        object.removeValue(forKey: "contextCompactionCountStorage")
        object.removeValue(forKey: "replanningCountStorage")
        object.removeValue(forKey: "executionTraceStorage")
        object.removeValue(forKey: "tokenUsageStorage")
        object.removeValue(forKey: "tokenBudgetStorage")
        object.removeValue(forKey: "permissionProfileStorage")
        object.removeValue(forKey: "contextStateStorage")
        let legacy = try JSONSerialization.data(withJSONObject: object)

        let decoded = try JSONDecoder().decode(
            AgentRuntime.AgentState.self,
            from: legacy
        )
        XCTAssertEqual(decoded.activeFiles, [])
        XCTAssertEqual(decoded.contextCompactionCount, 0)
        XCTAssertEqual(decoded.replanningCount, 0)
        XCTAssertEqual(decoded.executionTrace, [])
        XCTAssertEqual(decoded.tokenUsage, 0)
        XCTAssertNil(decoded.tokenBudget)
        XCTAssertEqual(decoded.contextState.originalTask, "legacy")
    }

    private struct ProbeFixture {
        let root: URL
        let relativePath = "matrix-tool-probe.probe"
        let marker = "SYNTHETIC-TOOL-ONLY-7F2A9C"
        let secondLine = "SECOND-LINE-MUST-NOT-BE-IN-FIRST-PAGE"
        let visibleControl = "VISIBLE-CONTEXT-CONTROL"
    }

    private func makeProbeFixture() throws -> ProbeFixture {
        let root = TestFixtureDirectory.root.appendingPathComponent(
            "LLMini-Context-Probe-\(UUID().uuidString)",
            isDirectory: true
        )
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let fixture = ProbeFixture(root: root)
        do {
            // A normal UTF-8 file, not a hidden file or symlink. Its extension
            // excludes only automatic context injection, not explicit reads.
            try Data("marker=\(fixture.marker)\n\(fixture.secondLine)\n".utf8).write(
                to: root.appendingPathComponent(fixture.relativePath)
            )
            try Data("Visible context control\n\(fixture.visibleControl)\n".utf8).write(
                to: root.appendingPathComponent("VisibleContext.txt")
            )
            return fixture
        } catch {
            try? FileManager.default.removeItem(at: root)
            throw error
        }
    }

    private func result(
        call: AgentRuntime.ToolCall,
        error: AgentRuntime.ToolError?
    ) -> AgentRuntime.ToolResult {
        AgentRuntime.ToolResult(
            callID: call.id,
            toolName: call.name,
            content: error == nil ? "ok" : "failed",
            error: error,
            startedAt: .now,
            finishedAt: .now,
            attempt: 1,
            wasTruncated: false
        )
    }
}
