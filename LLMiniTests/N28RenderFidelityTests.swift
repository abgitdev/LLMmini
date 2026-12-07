import Foundation
import Jinja
import MLX
import Tokenizers
import XCTest
@testable import MLXLMCommon
@testable import LLMini

/// A byte-level BPE with Qwen's pre-tokenizer and marker tokens. Three merges
/// make the join of two separately encoded pieces observable: a line break
/// after a full stop is one token only when both are encoded together.
enum N28TokenizerFixture {
    static let markers = ["<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>",
                          "<tool_response>", "</tool_response>"]

    static func tokenizer(template: String) async throws -> any MLXLMCommon.Tokenizer {
        let root = TestFixtureDirectory.root.appendingPathComponent("n28-tokenizer-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let visibleBytes = Array(33...126) + Array(161...172) + Array(174...255)
        var alphabet: [String] = []; var extensionIndex = 0
        for byte in 0...255 {
            if visibleBytes.contains(byte) { alphabet.append(String(UnicodeScalar(byte)!)) }
            else { alphabet.append(String(UnicodeScalar(256 + extensionIndex)!)); extensionIndex += 1 }
        }
        var vocab = Dictionary(uniqueKeysWithValues: alphabet.enumerated().map { ($0.element, $0.offset) })
        let lineBreak = alphabet[10]
        let merges = [[lineBreak, lineBreak], [".", lineBreak + lineBreak], [".", lineBreak]]
        for (index, merge) in merges.enumerated() { vocab[merge[0] + merge[1]] = 256 + index }
        let firstMarker = 256 + merges.count
        let added = markers.enumerated().map { index, marker -> [String: Any] in
            ["id": firstMarker + index, "content": marker, "special": index < 2, "single_word": false,
             "lstrip": false, "rstrip": false, "normalized": false]
        }
        let byteLevel: [String: Any] = ["type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false]
        let split: [String: Any] = ["type": "Split", "behavior": "Isolated", "invert": false, "pattern": [
            "Regex": #"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"#]]
        let data: [String: Any] = ["version": "1.0", "added_tokens": added,
            "pre_tokenizer": ["type": "Sequence", "pretokenizers": [split, byteLevel]],
            "decoder": byteLevel,
            "model": ["type": "BPE", "vocab": vocab, "merges": merges]]
        try JSONSerialization.data(withJSONObject: data).write(to: root.appendingPathComponent("tokenizer.json"))
        try JSONSerialization.data(withJSONObject: ["tokenizer_class": "PreTrainedTokenizer",
            "clean_up_tokenization_spaces": false, "eos_token": "<|im_end|>"])
            .write(to: root.appendingPathComponent("tokenizer_config.json"))
        try Data(template.utf8).write(to: root.appendingPathComponent("chat_template.jinja"))
        return try await LocalTokenizerLoader().load(from: root)
    }

    static func template(_ name: String) throws -> String {
        try String(contentsOf: URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .appendingPathComponent("Fixtures/\(name)-chat-template.jinja"), encoding: .utf8)
    }

    static func tool(_ name: String, _ properties: [String]) -> ToolSpec {
        ["type": "function", "function": ["name": name, "description": "Test tool \(name)", "parameters": [
            "type": "object",
            "properties": Dictionary(uniqueKeysWithValues: properties.map { ($0, ["type": "string"] as [String: any Sendable]) }),
            "required": properties] as [String: any Sendable]] as [String: any Sendable]]
    }

    static let tools: [ToolSpec] = [
        tool("write_file", ["path", "content"]),
        tool("edit_file", ["path", "old_string", "new_string"]),
        tool("read_file", ["path"]),
    ]
    static let context: [String: any Sendable] = ["enable_thinking": true, "preserve_thinking": true]
    static let system = "You are a careful coding agent."
    static let task = "Create the calculator package and fix its test."
}

final class N28RenderFidelityTests: XCTestCase {
    private typealias Fixture = N28TokenizerFixture

    private static let writeCall = "<tool_call>\n<function=write_file>\n<parameter=path>\nSources/Calc/Calc.swift\n</parameter>\n"
        + "<parameter=content>\nimport Foundation\n\nfunc add(_ a: Int, _ b: Int) -> Int { a + b }\n</parameter>\n</function>\n</tool_call>"
    private static let editCall = "<tool_call>\n<function=edit_file>\n<parameter=path>\nTests/CalcTests.swift\n</parameter>\n"
        + "<parameter=old_string>\nXCTAssertEqual(add(2, 2), 5)\n</parameter>\n"
        + "<parameter=new_string>\nXCTAssertEqual(add(2, 2), 4)\n</parameter>\n</function>\n</tool_call>"
    private static let reasoning = "The package has no source yet. I write the file first, then the test can run"

    /// What the pass produced: its tokens, and the prompt that follows once
    /// the turn has been parsed, stored and rendered again.
    private struct RoundTrip {
        let prompt: [Int]
        let generated: [Int]
        let next: [Int]
        let stored: Chat.Message
    }

    /// The Agent's own steps for one native pass, without a model: the SDK's
    /// streaming call reader, the app-side text reader, argument typing, the
    /// reasoning carrier, the stored transcript row and the model's template.
    private func roundTrip(_ tokenizer: any MLXLMCommon.Tokenizer, pieces: [[Int]], results: [String]) throws -> RoundTrip {
        let history: [Chat.Message] = [.system(Fixture.system), .user(Fixture.task)]
        let prompt = try tokenizer.applyChatTemplate(messages: DefaultMessageGenerator().generate(messages: history),
            tools: Fixture.tools, additionalContext: Fixture.context)
        // The end-of-turn token stops the loop; no reader sees its text.
        let produced = pieces.flatMap { $0 }
        let generated = produced + tokenizer.encode(text: "<|im_end|>", addSpecialTokens: false)
        let processor = ToolCallProcessor(format: .xmlFunction, tools: Fixture.tools)
        let names = ToolCallMarkupPresentationPolicy.names(in: Fixture.tools)
        var visible = "", pendingCallText = "", insideReasoning = true
        var fragments: [String] = [], found: [ToolCall] = [], native = 0
        // As the pass consumer does: text before each native call is drained
        // through the app-side reader, then once more at the end.
        func collectTextCalls() {
            let extraction = FunctionXMLToolCallPolicy.extract(from: pendingCallText, initiallyInsideReasoning: insideReasoning)
            found += extraction.calls
            fragments.append(ToolCallMarkupPresentationPolicy.visibleText(extraction.remainingText, toolNames: names,
                initiallyInsideReasoning: insideReasoning))
            pendingCallText = ""; insideReasoning = false
        }
        func consume(_ chunk: String?) {
            if let chunk { visible += chunk; pendingCallText += chunk }
            while native < processor.toolCalls.count {
                collectTextCalls()
                found.append(processor.toolCalls[native]); native += 1
            }
        }
        for token in produced { consume(processor.processChunk(tokenizer.decode(tokenIds: [token]))) }
        consume(processor.processEOS(returnBufferedText: true))
        collectTextCalls()
        let transcript = fragments.joined(separator: "\n")
        let calls = found.enumerated().map { ToolCall(function: $0.element.function, id: "call_\($0.offset)") }
        XCTAssertEqual(calls.count, results.count)
        let typed = NativeToolCallArgumentPolicy.typed(calls, tools: Fixture.tools)
        let thought = ToolTurnReasoningCarrier.thought(in: visible, preOpened: true, verbatim: true)
        let assistant = Chat.Message.assistant(
            ToolTurnReasoningCarrier.wrap(thought, content: transcript, verbatim: true), toolCalls: typed)
        // Storage: the row the prompt cache keeps for Resume, through JSON.
        let row = try XCTUnwrap(AgentPromptCacheTranscript.Row(assistant))
        let restored = try XCTUnwrap(JSONDecoder().decode(AgentPromptCacheTranscript.Row.self,
            from: JSONEncoder().encode(row)).message)
        let observations = zip(typed, results).map { Chat.Message.tool($0.1, id: $0.0.id) }
        let next = try tokenizer.applyChatTemplate(
            messages: DefaultMessageGenerator().generate(messages: history + [restored] + observations),
            tools: Fixture.tools, additionalContext: Fixture.context)
        return RoundTrip(prompt: prompt, generated: generated, next: next, stored: restored)
    }

    private func assertReproduced(_ trip: RoundTrip, tokenizer: any MLXLMCommon.Tokenizer, _ label: String,
                                  file: StaticString = #filePath, line: UInt = #line) {
        let expected = trip.prompt + trip.generated
        XCTAssertEqual(tokenizer.decode(tokenIds: Array(trip.next.prefix(expected.count))),
            tokenizer.decode(tokenIds: expected), "text \(label)", file: file, line: line)
        XCTAssertEqual(Array(trip.next.prefix(expected.count)), expected, "tokens \(label)", file: file, line: line)
        XCTAssertGreaterThan(trip.next.count, expected.count, "the tool result follows \(label)", file: file, line: line)
    }

    private func turn(_ tokenizer: any MLXLMCommon.Tokenizer, reasoning: String, calls: [String]) -> [[Int]] {
        let text = reasoning + "\n</think>\n\n" + calls.joined(separator: "\n")
        return [tokenizer.encode(text: text, addSpecialTokens: false)]
    }

    func testWriteAndEditTurnsRenderAsTheModelWroteThem() async throws {
        for name in ["qwen36", "qwen38"] {
            let tokenizer = try await Fixture.tokenizer(template: try Fixture.template(name))
            let write = try roundTrip(tokenizer, pieces: turn(tokenizer, reasoning: Self.reasoning, calls: [Self.writeCall]), results: ["written"])
            assertReproduced(write, tokenizer: tokenizer, "\(name) write_file")
            let edit = try roundTrip(tokenizer, pieces: turn(tokenizer, reasoning: Self.reasoning, calls: [Self.editCall]), results: ["edited"])
            assertReproduced(edit, tokenizer: tokenizer, "\(name) edit_file")
            let both = try roundTrip(tokenizer, pieces: turn(tokenizer, reasoning: Self.reasoning,
                calls: [Self.writeCall, Self.editCall]), results: ["written", "edited"])
            assertReproduced(both, tokenizer: tokenizer, "\(name) two calls")
            // The fixture is not accidentally alphabetical.
            let rendered = tokenizer.decode(tokenIds: both.next)
            let path = try XCTUnwrap(rendered.range(of: "<parameter=path>\nSources/Calc/Calc.swift"))
            let content = try XCTUnwrap(rendered.range(of: "<parameter=content>\nimport Foundation"))
            XCTAssertLessThan(path.lowerBound, content.lowerBound, name)
            XCTAssertLessThan(try XCTUnwrap(rendered.range(of: "<parameter=old_string>")).lowerBound,
                try XCTUnwrap(rendered.range(of: "<parameter=new_string>")).lowerBound, name)
        }
    }

    func testForcedReasoningCloseRendersAsGenerated() async throws {
        for name in ["qwen36", "qwen38"] {
            let tokenizer = try await Fixture.tokenizer(template: try Fixture.template(name))
            // The runtime feeds the note, the closing tag and the tail as
            // separately encoded pieces, exactly as the budget tracker does.
            let cut = "The package has no source yet. I should compare three ways to lay out the"
            let pieces = [tokenizer.encode(text: cut, addSpecialTokens: false),
                          tokenizer.encode(text: ReasoningBudgetPolicy.closingNote, addSpecialTokens: false),
                          tokenizer.encode(text: "</think>", addSpecialTokens: false),
                          tokenizer.encode(text: "\n\n", addSpecialTokens: false),
                          tokenizer.encode(text: Self.writeCall, addSpecialTokens: false)]
            let trip = try roundTrip(tokenizer, pieces: pieces, results: ["written"])
            assertReproduced(trip, tokenizer: tokenizer, "\(name) forced close")
        }
    }

    /// The limit this change cannot remove: a forced note that follows a full
    /// stop is one token in the re-render and two in the generated turn. The
    /// text is equal, the tokens are not, and the receipt says why.
    func testForcedCloseAfterFullStopIsEqualTextAndReportedAsForcedCloseNote() async throws {
        let tokenizer = try await Fixture.tokenizer(template: try Fixture.template("qwen38"))
        let cut = tokenizer.encode(text: "The package has no source yet.", addSpecialTokens: false)
        let note = tokenizer.encode(text: ReasoningBudgetPolicy.closingNote, addSpecialTokens: false)
        let pieces = [cut, note, tokenizer.encode(text: "</think>", addSpecialTokens: false),
                      tokenizer.encode(text: "\n\n", addSpecialTokens: false),
                      tokenizer.encode(text: Self.writeCall, addSpecialTokens: false)]
        let trip = try roundTrip(tokenizer, pieces: pieces, results: ["written"])
        let generated = pieces.flatMap { $0 }
        XCTAssertTrue(tokenizer.decode(tokenIds: trip.next).hasPrefix(tokenizer.decode(tokenIds: trip.prompt + generated)),
            "the text is reproduced")
        let counted = PreviousTurnRerenderPolicy.reproduced(previousPrompt: trip.prompt, generated: generated, prompt: trip.next)
        XCTAssertNil(counted.settled)
        XCTAssertEqual(counted.tokens, cut.count - 1, "the full stop merges with the note's line breaks")
        let difference = PreviousTurnRerenderPolicy.classify(generated: generated,
            rendered: Array(trip.next.dropFirst(trip.prompt.count).prefix(generated.count + 64)),
            reproduced: counted.tokens, forcedClose: cut.count ..< cut.count + note.count + 2) {
                tokenizer.decode(tokenIds: $0)
            }
        XCTAssertEqual(difference, .forcedCloseNote)
    }

    /// The renderer before this change: every dictionary converted with sorted
    /// keys by `value(any:)`. Those functions are unchanged, so this is the
    /// old output for the same input.
    private func previousRender(template: String, messages: [MLXLMCommon.Message], tools: [ToolSpec],
                                generationPrompt: Bool = true) throws -> String {
        var values: [String: Jinja.Value] = [
            "messages": .array(try messages.map { try ChatTemplateRenderer.value(any: $0) }),
            "tools": .array(try tools.map { try ChatTemplateRenderer.value(any: $0) }),
            "add_generation_prompt": .boolean(generationPrompt),
        ]
        for (key, value) in Fixture.context { values[key] = try ChatTemplateRenderer.value(any: value) }
        ToolSchemaRendering.install(in: &values)
        return try Template(template, with: .init(lstripBlocks: true, trimBlocks: true)).render(values)
    }

    private func render(template: String, messages: [MLXLMCommon.Message], tools: [ToolSpec]) throws -> String {
        var context: [String: Any] = ["messages": messages, "tools": tools, "add_generation_prompt": true]
        for (key, value) in Fixture.context { context[key] = value }
        return try ChatTemplateRenderer.render(template: template, context: context)
    }

    func testFrozenSystemAndToolsPrefixIsByteIdenticalToThePreviousRenderer() async throws {
        for name in ["qwen36", "qwen38"] {
            let template = try Fixture.template(name)
            let tokenizer = try await Fixture.tokenizer(template: template)
            let head: [Chat.Message] = [.system(Fixture.system), .user(Fixture.task)]
            let raw = DefaultMessageGenerator().generate(messages: head)
            let before = try previousRender(template: template, messages: raw, tools: Fixture.tools)
            XCTAssertEqual(try render(template: template, messages: raw, tools: Fixture.tools), before, name)
            let tokens = try tokenizer.applyChatTemplate(messages: raw, tools: Fixture.tools, additionalContext: Fixture.context)
            XCTAssertEqual(tokens, tokenizer.encode(text: before, addSpecialTokens: false), "\(name) tokens")
            // The schema keeps `path` first and every other key alphabetical.
            XCTAssertTrue(before.contains(#""properties":{"path":{"type":"string"},"content":{"type":"string"}}"#), name)
            XCTAssertTrue(before.contains(#""properties":{"path":{"type":"string"},"new_string":{"type":"string"},"old_string":{"type":"string"}}"#), name)
            // A generated-order call later in history leaves that prefix alone.
            let ordered = ToolCall(function: .init(name: "write_file",
                arguments: ["path": .string("a.swift"), "content": .string("let a = 1")], argumentOrder: ["path", "content"]), id: "c1")
            let later = DefaultMessageGenerator().generate(messages: head + [.assistant("", toolCalls: [ordered]), .tool("written", id: "c1")])
            let extended = try render(template: template, messages: later, tools: Fixture.tools)
            let boundary = try XCTUnwrap(before.range(of: "<|im_start|>assistant\n<think>\n", options: .backwards))
            XCTAssertTrue(extended.hasPrefix(before[..<boundary.lowerBound]), name)
        }
    }

    func testRunStoredBeforeThisChangeRendersExactlyAsBefore() async throws {
        // A transcript row written by build 293: no argument order.
        let stored = #"{"role":"assistant","content":"","calls":[{"id":"c1","function":{"name":"write_file","arguments":{"path":"a.swift","content":"let a = 1"}}},{"id":"c2","function":{"name":"edit_file","arguments":{"path":"a.swift","old_string":"1","new_string":"2"}}}]}"#
        let row = try JSONDecoder().decode(AgentPromptCacheTranscript.Row.self, from: Data(stored.utf8))
        let message = try XCTUnwrap(row.message)
        XCTAssertEqual(row.calls?.map(\.function.argumentOrder), [nil, nil])
        let history = [Chat.Message.system(Fixture.system), .user(Fixture.task), message,
                       .tool("written", id: "c1"), .tool("edited", id: "c2")]
        let raw = DefaultMessageGenerator().generate(messages: history)
        XCTAssertNil(((raw[2]["tool_calls"] as? [[String: any Sendable]])?.first?["function"] as? [String: any Sendable])?[ToolCall.Function.argumentOrderKey])
        for name in ["qwen36", "qwen38"] {
            let template = try Fixture.template(name)
            let before = try previousRender(template: template, messages: raw, tools: Fixture.tools)
            XCTAssertEqual(try render(template: template, messages: raw, tools: Fixture.tools), before, name)
            XCTAssertTrue(before.contains("<function=write_file>\n<parameter=content>\nlet a = 1\n</parameter>\n<parameter=path>\na.swift\n</parameter>\n</function>"), name)
            XCTAssertTrue(before.contains("<function=edit_file>\n<parameter=new_string>\n2\n</parameter>\n<parameter=old_string>\n1\n</parameter>\n<parameter=path>\na.swift\n</parameter>\n</function>"), name)
            let tokenizer = try await Fixture.tokenizer(template: template)
            XCTAssertEqual(try tokenizer.applyChatTemplate(messages: raw, tools: Fixture.tools, additionalContext: Fixture.context),
                tokenizer.encode(text: before, addSpecialTokens: false), "\(name) tokens")
        }
        // Saving that row again adds nothing.
        let saved = try XCTUnwrap(AgentPromptCacheTranscript.Row(message))
        XCTAssertFalse(String(decoding: try JSONEncoder().encode(saved), as: UTF8.self).contains(ToolCall.Function.argumentOrderKey))
    }

    func testArgumentOrderSurvivesTypingStorageAndCompactionAndDoesNotChangeEquality() throws {
        XCTAssertEqual(ToolCall.Function.argumentOrderKey, ChatTemplateRenderer.argumentOrderKey)
        let parsed = try XCTUnwrap(XMLFunctionParser(startTag: "<tool_call>", endTag: "</tool_call>").parse(
            content: "<function=read_file>\n<parameter=path>\na.swift\n</parameter>\n<parameter=line_count>\n40\n</parameter>\n</function>",
            tools: nil))
        XCTAssertEqual(parsed.function.argumentOrder, ["path", "line_count"])
        let reader = FunctionXMLToolCallPolicy.extract(from: Self.editCall).calls
        XCTAssertEqual(reader.first?.function.argumentOrder, ["path", "old_string", "new_string"])
        let schema: ToolSpec = ["type": "function", "function": ["name": "read_file", "parameters": [
            "type": "object", "properties": ["path": ["type": "string"], "line_count": ["type": "integer"]],
            "required": ["path"]] as [String: any Sendable]] as [String: any Sendable]]
        let typed = try XCTUnwrap(NativeToolCallArgumentPolicy.typed([parsed], tools: [schema]).first)
        XCTAssertEqual(typed.function.arguments["line_count"], .int(40))
        XCTAssertEqual(typed.function.argumentOrder, ["path", "line_count"])
        let coded = try JSONDecoder().decode(ToolCall.self, from: JSONEncoder().encode(typed))
        XCTAssertEqual(coded.function.argumentOrder, ["path", "line_count"])
        XCTAssertEqual(typed, ToolCall(function: .init(name: "read_file",
            arguments: ["path": .string("a.swift"), "line_count": .int(40)]), id: typed.id), "order is not identity")
        XCTAssertEqual(typed.hashValue, ToolCall(function: typed.function.withoutArgumentOrder, id: typed.id).hashValue)
        let row = try XCTUnwrap(AgentPromptCacheTranscript.Row(.assistant("", toolCalls: [typed])))
        XCTAssertEqual(row.calls?.first?.function.argumentOrder, ["path", "line_count"])
    }

    func testOtherRuntimesKeepAlphabeticalArguments() throws {
        let ordered = ToolCall(function: .init(name: "write_file",
            arguments: ["path": .string("a.swift"), "content": .string("x")], argumentOrder: ["path", "content"]), id: "c1")
        var gguf = GGUFChatMessage(role: "assistant", content: "")
        gguf.toolCalls = [ordered]
        let raw = GGUFChatMessage.templateMessages([gguf], fields: [])
        let function = try XCTUnwrap(((raw[0]["tool_calls"] as? [[String: any Sendable]])?.first)?["function"] as? [String: any Sendable])
        XCTAssertNil(function[ToolCall.Function.argumentOrderKey])
        // Compaction measures and fingerprints the same text as before.
        XCTAssertEqual(AgentMeasuredTranscriptPolicy.callSummary([ordered]),
            #"\#n[tool calls] [{"function":{"arguments":{"content":"x","path":"a.swift"},"name":"write_file"},"id":"c1"}]"#)
        let prompt = try ExternalAgentProtocol.Prompt(messages: [.user("go"), .assistant("", toolCalls: [ordered]), .tool("ok", id: "c1")],
            tools: [], template: [:], dialect: .defaultJSON)
        XCTAssertFalse(String(decoding: try JSONEncoder().encode(prompt), as: UTF8.self).contains(ToolCall.Function.argumentOrderKey))
    }

    /// A GGUF model on the default tool protocol may answer in its own
    /// `<function=…><parameter=…>` form. The app-side reader records the order
    /// of such a call; the history sent back to the model must not show it.
    @MainActor
    func testDefaultProtocolHistoryNeverCarriesTheArgumentOrder() async throws {
        func parsed(_ content: String, id: String) throws -> ToolCall {
            let call = try XCTUnwrap(FunctionXMLToolCallPolicy.extract(from:
                "<function=write_file>\n<parameter=path>\nMain.swift\n</parameter>\n<parameter=content>\n\(content)</parameter>\n</function>").calls.first)
            XCTAssertEqual(call.function.argumentOrder, ["path", "content"])
            return ToolCall(function: call.function, id: id)
        }
        /// The envelope as builds before the order existed wrote it.
        func stored(_ call: ToolCall) throws -> String {
            let object: [String: Any] = ["name": call.function.name, "arguments": call.function.arguments.mapValues(\.anyValue)]
            let data = try JSONSerialization.data(withJSONObject: [object], options: [.sortedKeys, .withoutEscapingSlashes])
            return DefaultToolProtocol.opening + String(decoding: data, as: UTF8.self) + DefaultToolProtocol.closing
        }
        let old = try parsed(String(repeating: "OLD SOURCE\n", count: 500), id: "old")
        let current = try parsed(String(repeating: "CURRENT SOURCE\n", count: 500), id: "new")
        XCTAssertEqual(try DefaultToolProtocol.requestText(current), try stored(current))
        XCTAssertFalse(try DefaultToolProtocol.requestText(current).contains(ToolCall.Function.argumentOrderKey))

        // The history as the GGUF controller builds it, and what the model is sent.
        let task = "Create Main.swift."
        var messages: [GGUFChatMessage] = [.init(role: "user", content: task)]
        for call in [old, current] {
            var request = GGUFChatMessage(role: "assistant", content: try DefaultToolProtocol.requestText(call))
            request.toolCalls = [call]; request.nativeContent = ""
            var result = GGUFChatMessage(role: "tool", content: "OK: wrote 6000 bytes to Main.swift")
            result.toolCallID = call.id; result.nativeContent = result.content
            messages += [request, result]
        }
        for message in try DefaultToolProtocol.ggufMessages(messages) {
            XCTAssertFalse(message.content.contains(ToolCall.Function.argumentOrderKey), message.role)
        }
        XCTAssertEqual(messages[1].content, try stored(old), "the same text a run stored before")

        // Compaction finds the stored envelope of a superseded write and rewrites it,
        // whether the text was stored before the order existed or is written now.
        for envelope in [stored, DefaultToolProtocol.requestText] {
            var history = messages
            history[1].content = try envelope(old); history[3].content = try envelope(current)
            let fitted = try await AgentMeasuredTranscriptPolicy.compactToFit(history, task: task, contextLimit: 32) {
                $0.reduce(0) { $0 + $1.content.utf8.count }
            }
            XCTAssertFalse(fitted.messages[1].content.contains("OLD SOURCE"))
            XCTAssertTrue(fitted.messages[1].content.contains("superseded by a later write"))
            XCTAssertFalse(fitted.messages[1].content.contains(ToolCall.Function.argumentOrderKey))
            XCTAssertEqual(fitted.messages[3].content, try stored(current))
            XCTAssertEqual(fitted.messages[3].toolCalls.first?.function.argumentOrder, ["path", "content"],
                "the structured call keeps its order for a native template")
        }
    }

    func testRendererUsesTheOrderOnlyOnAToolCallAndNeverShowsItToTheTemplate() throws {
        let keys = "[{% for k, v in c.function|items %}{{ k }},{% endfor %}]"
        func rendered(_ function: [String: Any], arguments: String = "{% for k, v in c.function.arguments|items %}{{ k }}={{ v | tojson }};{% endfor %}") throws -> String {
            try ChatTemplateRenderer.render(
                template: "{% for m in messages %}{% for c in m.tool_calls %}" + arguments + keys + "{% endfor %}{% endfor %}",
                context: ["messages": [["role": "assistant", "content": "",
                    "tool_calls": [["type": "function", "function": function]]]]])
        }
        XCTAssertEqual(try rendered(["name": "t", "arguments": ["b": 1, "a": 2, "c": 3], "argumentOrder": ["c", "a"]]),
            "c=3;a=2;b=1;[arguments,name,]", "unlisted names follow alphabetically")
        XCTAssertEqual(try rendered(["name": "t", "arguments": ["b": 1, "a": 2]]), "a=2;b=1;[arguments,name,]")
        // A model argument that happens to use the same names is data.
        XCTAssertEqual(try rendered(["name": "t", "arguments": ["z": ["arguments": ["y": 1, "x": 2], "argumentOrder": ["y", "x"]]]]),
            #"z={"argumentOrder":["y","x"],"arguments":{"x":2,"y":1}};[arguments,name,]"#)
        // A string of arguments is left alone; the key still never renders.
        XCTAssertEqual(try rendered(["name": "t", "arguments": "{}", "argumentOrder": ["a"]], arguments: "{{ c.function.arguments }}"),
            "{}[arguments,name,]")
    }

    func testVerbatimReasoningKeepsTheModelsWhitespaceAndTheDefaultStillTrims() {
        let pass = "Plan  first.\n\n  - step one\n</think>\n\n"
        XCTAssertEqual(ToolTurnReasoningCarrier.thought(in: pass, preOpened: true, verbatim: true), "Plan  first.\n\n  - step one")
        XCTAssertEqual(ToolTurnReasoningCarrier.thought(in: pass, preOpened: true), "Plan  first.\n\n  - step one")
        let loose = "  Plan first. \n\n</think>\n\n"
        XCTAssertEqual(ToolTurnReasoningCarrier.thought(in: loose, preOpened: true, verbatim: true), "  Plan first. \n")
        XCTAssertEqual(ToolTurnReasoningCarrier.thought(in: loose, preOpened: true), "Plan first.")
        XCTAssertEqual(ToolTurnReasoningCarrier.thought(in: "<think>\nA\n</think>x<think>\n \n</think>", verbatim: true), "A")
        let carried = ToolTurnReasoningCarrier.wrap("  Plan first. \n", content: "", verbatim: true)
        XCTAssertEqual(ToolTurnReasoningCarrier.split(carried).reasoning, "  Plan first. \n")
        XCTAssertEqual(ToolTurnReasoningCarrier.split(ToolTurnReasoningCarrier.wrap("  Plan first. \n", content: "")).reasoning, "Plan first.")
        XCTAssertEqual(ToolTurnReasoningCarrier.wrap(" \n", content: "answer", verbatim: true), "answer")
    }

    /// Both fixtures trim `reasoning_content` themselves, so a turn the model
    /// closed with a blank line cannot be reproduced; the receipt names it.
    func testTemplateNormalisesReasoningWhitespaceAndTheReceiptSaysSo() async throws {
        for name in ["qwen36", "qwen38"] {
            let tokenizer = try await Fixture.tokenizer(template: try Fixture.template(name))
            let text = Self.reasoning + "\n\n</think>\n\n" + Self.writeCall
            let generated = tokenizer.encode(text: text, addSpecialTokens: false)
            let trip = try roundTrip(tokenizer, pieces: [generated], results: ["written"])
            XCTAssertEqual(ToolTurnReasoningCarrier.split(trip.stored.content).reasoning, Self.reasoning + "\n", name)
            let counted = PreviousTurnRerenderPolicy.reproduced(previousPrompt: trip.prompt, generated: generated, prompt: trip.next)
            XCTAssertNil(counted.settled, name)
            XCTAssertEqual(PreviousTurnRerenderPolicy.classify(generated: generated,
                rendered: Array(trip.next.dropFirst(trip.prompt.count).prefix(generated.count + 64)),
                reproduced: counted.tokens, forcedClose: nil) { tokenizer.decode(tokenIds: $0) }, .reasoningWhitespace, name)
        }
    }

    func testFirstDifferenceReasonCodes() async throws {
        let tokenizer = try await Fixture.tokenizer(template: try Fixture.template("qwen38"))
        func encode(_ text: String) -> [Int] { tokenizer.encode(text: text, addSpecialTokens: false) }
        func difference(_ generated: String, _ rendered: String) -> PreviousTurnRerender.FirstDifference {
            let prompt = encode("<|im_start|>assistant\n<think>\n")
            let model = encode(generated), render = encode(rendered)
            let counted = PreviousTurnRerenderPolicy.reproduced(previousPrompt: prompt, generated: model, prompt: prompt + render)
            if let settled = counted.settled { return settled }
            return PreviousTurnRerenderPolicy.classify(generated: model, rendered: render, reproduced: counted.tokens,
                forcedClose: nil) { tokenizer.decode(tokenIds: $0) }
        }
        let head = "Plan.\n</think>\n\n"
        let tail = "<|im_end|>\n<|im_start|>user\n<tool_response>\nok\n</tool_response><|im_end|>\n"
        XCTAssertEqual(difference(head + Self.writeCall, head + Self.writeCall + tail), .none)
        let sorted = "<tool_call>\n<function=write_file>\n<parameter=content>\nimport Foundation\n\nfunc add(_ a: Int, _ b: Int) -> Int { a + b }\n</parameter>\n"
            + "<parameter=path>\nSources/Calc/Calc.swift\n</parameter>\n</function>\n</tool_call>"
        XCTAssertEqual(difference(head + Self.writeCall, head + sorted + tail), .argumentOrder)
        XCTAssertEqual(difference(head + Self.editCall + "\n" + Self.writeCall, head + Self.editCall + "\n" + sorted + tail), .argumentOrder,
            "the second call of a turn")
        XCTAssertEqual(difference(head + Self.writeCall, head + Self.writeCall.replacingOccurrences(of: "a + b", with: "a - b") + tail), .argumentValue)
        XCTAssertEqual(difference(head + Self.writeCall, head + Self.writeCall.replacingOccurrences(
            of: "<parameter=path>\nSources/Calc/Calc.swift\n</parameter>\n", with: "") + tail), .argumentValue, "an argument the app dropped")
        XCTAssertEqual(difference("Plan.\n\n</think>\n\n" + Self.writeCall, head + Self.writeCall + tail), .reasoningWhitespace)
        XCTAssertEqual(difference("Plan.\n</think>\n" + Self.writeCall, head + Self.writeCall + tail), .reasoningWhitespace)
        XCTAssertEqual(difference("Plan one.\n</think>\n\n" + Self.writeCall, "Plan two.\n</think>\n\n" + Self.writeCall + tail), .other)
        XCTAssertEqual(difference(head + "I will write.\n\n" + Self.writeCall, head + Self.writeCall + tail), .other)
        // The same text in other tokens: a full stop and a line break encoded apart.
        let prompt = encode("<|im_start|>assistant\n<think>\n")
        let apart = encode("Plan.") + encode("\n") + encode("</think>\n\n" + Self.writeCall)
        let together = encode(head + Self.writeCall + tail)
        XCTAssertNotEqual(Array(together.prefix(apart.count)), apart)
        let counted = PreviousTurnRerenderPolicy.reproduced(previousPrompt: prompt, generated: apart, prompt: prompt + together)
        XCTAssertEqual(PreviousTurnRerenderPolicy.classify(generated: apart, rendered: together, reproduced: counted.tokens,
            forcedClose: nil) { tokenizer.decode(tokenIds: $0) }, .tokenisation)
        // A prompt that changed before the turn began.
        let changed = PreviousTurnRerenderPolicy.reproduced(previousPrompt: prompt, generated: apart,
            prompt: encode("<|im_start|>user\nsummary<|im_end|>\n") + together)
        XCTAssertEqual(changed.settled, .beforeTurn)
        XCTAssertEqual(changed.tokens, 0)
    }

    func testReceiptCarriesTheCountsThroughTheExportedMetricsAndOldRowsStillDecode() throws {
        var pass = ContextPassInspection(id: UUID(), number: 2, backend: "MLX")
        pass.previousTurn = .init(generatedTokens: 120, reproducedTokens: 57, firstDifference: .argumentOrder)
        let metric = GenerationPassMetrics(pass)
        XCTAssertEqual(metric.previousTurn, pass.previousTurn)
        let receipt = ContextEvidenceReceipt(metric: metric, context: ContextPassInspection(id: pass.id, number: 2, backend: "MLX"))
        XCTAssertEqual(receipt.context?.previousTurn, pass.previousTurn)
        XCTAssertEqual(receipt.context.map(GenerationPassMetrics.init), metric)
        let encoded = try JSONEncoder().encode(metric)
        XCTAssertEqual(try JSONDecoder().decode(GenerationPassMetrics.self, from: encoded), metric)
        let text = String(decoding: encoded, as: UTF8.self)
        XCTAssertTrue(text.contains(#""firstDifference":"argumentOrder""#))
        var legacy = try XCTUnwrap(JSONSerialization.jsonObject(with: encoded) as? [String: Any])
        legacy["previousTurn"] = nil
        XCTAssertNil(try JSONDecoder().decode(GenerationPassMetrics.self,
            from: JSONSerialization.data(withJSONObject: legacy)).previousTurn)
    }

    /// The whole path the app takes when a run ends: recorder, snapshot,
    /// persistence, managed export. The existing tests cover its parts.
    func testFinishedAgentRunExportsItsGenerationDiagnostics() async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("n28-export-\(UUID())")
        defer { try? FileManager.default.removeItem(at: root) }
        let ledger = root.appendingPathComponent("ledger"), managed = root.appendingPathComponent("managed")
        for passCount in [1, 5, 40] {
            let owner = UUID(), run = UUID()
            let recorder = ContextInspectionRecorder(runID: run, threadID: owner, evidenceDirectory: ledger)
            for index in 0..<passCount {
                let id = recorder.begin(backend: "MLX")
                recorder.capture(id, messages: [("user", "private prompt text \(index)")], toolsJSON: nil)
                recorder.update(id) {
                    $0.promptTokens = 1_000 + index; $0.reusedTokens = 512; $0.evaluatedTokens = 488 + index
                    $0.generationTokens = 40; $0.prefillSeconds = 1.25; $0.decodeSeconds = 12.5
                    $0.previousTurn = .init(generatedTokens: 40, reproducedTokens: 17, firstDifference: .argumentOrder)
                    $0.prepared = true; $0.completed = true
                }
            }
            await recorder.finishMeasurements()
            let inspection = recorder.snapshot
            let prepared = await Task.detached {
                ContextEvidencePersistence.prepare(inspection, previousData: nil, previousContextData: nil, owner: owner,
                    directory: ledger, exports: managed)
            }.value
            XCTAssertFalse(prepared.failed, "\(passCount) passes")
            let file = managed.appendingPathComponent(run.uuidString + ".json")
            let text = String(decoding: try Data(contentsOf: file), as: UTF8.self)
            let exported = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(text.utf8)) as? [String: Any])
            XCTAssertEqual((exported["passes"] as? [[String: Any]])?.count, passCount)
            XCTAssertTrue(text.contains(#""previousTurn":{"firstDifference":"argumentOrder","generatedTokens":40,"reproducedTokens":17}"#))
            XCTAssertFalse(text.contains("private prompt text"), "the export holds no prompt text")
            XCTAssertTrue(FileManager.default.fileExists(atPath: managed.appendingPathComponent(".ownership/" + run.uuidString).path))
        }
    }

    func testReasoningTrackerReportsWhereTheForcedCloseSits() {
        let tracker = ReasoningBudgetTracker(budget: 2, openIDs: [1], closeID: 2, forced: [7, 8, 2, 9], opened: true,
            countsPerPass: true)
        XCTAssertNil(tracker.injectedRange)
        var produced: [Int] = []
        for sampled in [5, 5, 5, 5, 5, 5, 5] {
            // Each step first observes the token sampled one step earlier.
            if let last = produced.last { tracker.sampled(.init(Int32(last))) }
            produced.append(tracker.nextForcedToken() ?? sampled)
        }
        XCTAssertEqual(produced, [5, 5, 7, 8, 2, 9, 5])
        XCTAssertEqual(tracker.injectedRange, 2 ..< 6)
    }

    /// Qwen4's template constructs: a loop variable named `call`, `messages + [none]`,
    /// `… or []`, `| items` and enable_thinking/reasoning_effort. Expected text is Jinja2's.
    private static let keywordVariableTemplate = #"""
        {%- set enable_thinking = enable_thinking | default(none) -%}
        {%- set reasoning_effort = reasoning_effort | default(none) -%}
        {%- if reasoning_effort is not none and reasoning_effort not in ('high', 'low', 'off') -%}
            {{- raise_exception('Unexpected reasoning effort ' ~ reasoning_effort) -}}
        {%- endif -%}
        {%- if enable_thinking is none or enable_thinking -%}
            {%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}
        {%- else -%}
            {%- set effort = 'off' -%}
        {%- endif -%}
        {{- '<|im_start|>system\nEffort ' + effort + '.<|im_end|>\n' -}}
        {%- set order = namespace(ids=[]) -%}
        {%- for message in messages + [none] -%}
            {%- if message is not none -%}
                {{- '<|im_start|>' + message.role + '\n' + (message.content or '') -}}
                {%- for call in message.get('tool_calls') or [] -%}
                    {%- set order.ids = order.ids + [call.id | string] -%}
                    {{- '<tool_call>\n<function=' ~ call.function.name ~ '>\n' -}}
                    {%- for arg_name, arg_value in call.function.arguments | items -%}
                        {{- '<parameter=' ~ arg_name ~ '>\n' ~ (arg_value if arg_value is string else arg_value | tojson) ~ '\n</parameter>\n' -}}
                    {%- endfor -%}
                    {{- '</function>\n</tool_call>' -}}
                {%- endfor -%}
                {{- '<|im_end|>\n' -}}
            {%- endif -%}
        {%- endfor -%}
        {{- 'calls: ' + (order.ids | join(',')) + '\n' -}}
        {%- if add_generation_prompt -%}
            {{- '<|im_start|>assistant\n<think>' -}}
            {%- if effort == 'off' -%}{{- '</think>' -}}{%- endif -%}
        {%- endif -%}
        """#

    func testLoopVariableNamedLikeABlockTagRendersAsJinja2Does() async throws {
        let call: [String: Any] = ["id": "c1", "type": "function", "function": ["name": "read_file",
            "arguments": ["path": "a.txt", "limit": 3], ToolCall.Function.argumentOrderKey: ["path", "limit"]]]
        let messages: [Any] = [["role": "user", "content": "Read a.txt"],
                               ["role": "assistant", "content": "", "tool_calls": [call]],
                               ["role": "tool", "content": "text", "tool_call_id": "c1"]]
        func rendered(_ options: [String: Any]) throws -> String {
            try ChatTemplateRenderer.render(template: Self.keywordVariableTemplate,
                context: options.merging(["messages": messages, "add_generation_prompt": true]) { $1 })
        }
        let turns = "<|im_start|>user\nRead a.txt<|im_end|>\n<|im_start|>assistant\n<tool_call>\n<function=read_file>\n"
            + "<parameter=path>\na.txt\n</parameter>\n<parameter=limit>\n3\n</parameter>\n</function>\n</tool_call><|im_end|>\n"
            + "<|im_start|>tool\ntext<|im_end|>\ncalls: c1\n<|im_start|>assistant\n<think>"
        XCTAssertEqual(try rendered([:]), "<|im_start|>system\nEffort high.<|im_end|>\n" + turns)
        XCTAssertEqual(try rendered(["enable_thinking": false]), "<|im_start|>system\nEffort off.<|im_end|>\n" + turns + "</think>")
        XCTAssertEqual(try rendered(["enable_thinking": true, "reasoning_effort": "low"]),
                       "<|im_start|>system\nEffort low.<|im_end|>\n" + turns)
        XCTAssertThrowsError(try rendered(["reasoning_effort": "medium"])) { error in
            XCTAssertEqual(error.localizedDescription,
                           "The model's chat template rejected this request: Unexpected reasoning effort medium")
        }

        // The tokenizer's own compiled-template path renders the same text.
        let tokenizer = try await Fixture.tokenizer(template: Self.keywordVariableTemplate)
        let tokens = try tokenizer.applyChatTemplate(messages: [["role": "user", "content": "Read a.txt"]], tools: nil,
                                                     additionalContext: ["enable_thinking": false])
        XCTAssertEqual(tokenizer.decode(tokenIds: tokens, skipSpecialTokens: false),
                       "<|im_start|>system\nEffort off.<|im_end|>\n<|im_start|>user\nRead a.txt<|im_end|>\n"
                           + "calls: \n<|im_start|>assistant\n<think></think>")
    }

    func testKeywordVariableRewriteTouchesOnlyTheBoundVariable() throws {
        let rewrite = TemplateKeywordVariables.rewritten
        XCTAssertEqual(rewrite(#"{% for call in xs %}{{ 'call' ~ call ~ "call" }}{% endfor %}"#),
                       #"{% for call_var in xs %}{{ 'call' ~ call_var ~ "call" }}{% endfor %}"#)
        XCTAssertEqual(rewrite("{%- for k, call in xs | items -%}{{ call.call }}{{ f(call=call) }}{% endfor %}"),
                       "{%- for k, call_var in xs | items -%}{{ call_var.call }}{{ f(call=call_var) }}{% endfor %}")
        XCTAssertEqual(rewrite("{% set call = 1 %}{# call #}{% raw %}{{ call }}{% endraw %}{{ call }}"),
                       "{% set call_var = 1 %}{# call #}{% raw %}{{ call }}{% endraw %}{{ call_var }}")
        XCTAssertEqual(rewrite("{% for filter in xs %}{{ filter }}{% endfor %}{{ x | filter }}{{ y is not filter }}"),
                       "{% for filter_var in xs %}{{ filter_var }}{% endfor %}{{ x | filter }}{{ y is not filter }}")
        // A genuine call block keeps its tag; the new name avoids one the template already uses.
        XCTAssertEqual(rewrite("{% for call in xs %}{{ call }}{% endfor %}{% call m() %}{{ call_var }}{% endcall %}"),
                       "{% for call_var_ in xs %}{{ call_var_ }}{% endfor %}{% call m() %}{{ call_var }}{% endcall %}")
        var unchanged = ["{% macro m() %}{{ caller() }}{% endmacro %}{% call m() %}call{% endcall %}",
                         "{% for tool_call in message.tool_calls %}{{ tool_call.function.name }}{% endfor %}",
                         "{{ 'for call in calls' }}{% if x.call %}{{ x | tojson }}{% endif %}"]
        unchanged += try ["qwen36", "qwen38"].map(Fixture.template)
        for template in unchanged { XCTAssertEqual(rewrite(template), template) }
    }
}
