import Foundation
import XCTest
import MLXLMCommon

/// LFM2 / LFM2.5 tool calls: `<|tool_call_start|>[name(arg='v', …), …]<|tool_call_end|>`.
/// The wire format is the model's own chat template: strings are single-quoted with
/// `\\`, `\'`, `\n`, `\r` escapes, lists and objects are raw JSON, other scalars are
/// Python `str()`. The parser must be the exact inverse of that rule.
final class LFM2PythonicToolCallTests: XCTestCase {
    private let start = "<|tool_call_start|>"
    private let end = "<|tool_call_end|>"
    private var parser: PythonicToolCallParser { PythonicToolCallParser(startTag: start, endTag: end) }
    private func tagged(_ body: String) -> String { start + body + end }

    private func schema(_ name: String, _ properties: [String: String]) -> [String: any Sendable] {
        var props: [String: any Sendable] = [:]
        for (key, type) in properties { props[key] = ["type": type] as [String: any Sendable] }
        let parameters: [String: any Sendable] = ["type": "object", "properties": props]
        let function: [String: any Sendable] = ["name": name, "parameters": parameters]
        return ["type": "function", "function": function]
    }

    private var agentTools: [[String: any Sendable]] {
        [schema("write_file", ["path": "string", "content": "string"]),
         schema("read_file", ["path": "string"]),
         schema("update_plan", ["steps": "array"]),
         schema("probe", ["text": "string", "count": "integer", "flag": "boolean", "items": "array"])]
    }

    /// Feeds `text` to an LFM2 processor in chunks of 3…7 characters, then ends the stream.
    private func stream(_ text: String, tools: [[String: any Sendable]]? = nil, endStream: Bool = true)
        -> (calls: [ToolCall], residual: String)
    {
        let processor = ToolCallProcessor(format: .lfm2, tools: tools)
        var residual = ""
        var index = text.startIndex
        var size = 3
        while index < text.endIndex {
            let next = text.index(index, offsetBy: size, limitedBy: text.endIndex) ?? text.endIndex
            residual += processor.processChunk(String(text[index ..< next])) ?? ""
            index = next
            size = size == 7 ? 3 : size + 1
        }
        if endStream { residual += processor.processEOS(returnBufferedText: true) ?? "" }
        return (processor.toolCalls, residual)
    }

    // MARK: (a) the shapes from the failed LFM2.5-24B run

    func testRunWriteFileContentKeepsRealLineBreaksAndQuotes() throws {
        let body = #"[write_file(path='/w/duration.py', content='def f(text):\n    if not text:\n        raise ValueError("empty")\n')]"#
        let expected = "def f(text):\n    if not text:\n        raise ValueError(\"empty\")\n"
        let direct = try XCTUnwrap(parser.parse(content: tagged(body), tools: agentTools))
        XCTAssertEqual(direct.function.name, "write_file")
        XCTAssertEqual(direct.function.arguments["path"], .string("/w/duration.py"))
        XCTAssertEqual(direct.function.arguments["content"], .string(expected))
        let streamed = stream(tagged(body), tools: agentTools)
        XCTAssertEqual(streamed.calls.count, 1)
        XCTAssertEqual(streamed.calls.first?.function.arguments["content"], .string(expected))
        XCTAssertEqual(streamed.residual.trimmingCharacters(in: .whitespacesAndNewlines), "")
    }

    func testRunUpdatePlanJSONListIsOneArrayOfObjects() throws {
        let body = #"[update_plan(steps=[{"step": "Create duration.py, with tests", "status": "completed"}, {"step": "Run tests", "status": "pending"}])]"#
        let expected: JSONValue = .array([
            .object(["step": .string("Create duration.py, with tests"), "status": .string("completed")]),
            .object(["step": .string("Run tests"), "status": .string("pending")]),
        ])
        let direct = try XCTUnwrap(parser.parse(content: tagged(body), tools: agentTools))
        XCTAssertEqual(direct.function.name, "update_plan")
        XCTAssertEqual(direct.function.arguments["steps"], expected)
        let streamed = stream(tagged(body), tools: agentTools)
        XCTAssertEqual(streamed.calls.map(\.function.name), ["update_plan"])
        XCTAssertEqual(streamed.calls.first?.function.arguments["steps"], expected)
    }

    // MARK: (b) delimiters inside quoted strings are text

    func testDelimitersInsideStringValuesAreText() throws {
        let code = #"xs = [int(p) for p in s.split()]\nprint(a[f(0)]), other(x=1)"#
        let body = "[write_file(path='a, b).py', content='" + code + "'), read_file(path=\"it's )] here, ok(\")]"
        let calls = stream(tagged(body), tools: agentTools).calls
        XCTAssertEqual(calls.map(\.function.name), ["write_file", "read_file"])
        XCTAssertEqual(calls.first?.function.arguments["path"], .string("a, b).py"))
        XCTAssertEqual(
            calls.first?.function.arguments["content"],
            .string("xs = [int(p) for p in s.split()]\nprint(a[f(0)]), other(x=1)"))
        XCTAssertEqual(calls.last?.function.arguments["path"], .string("it's )] here, ok("))
        XCTAssertEqual(parser.parseEOS(tagged(body), tools: agentTools).count, 2)
        // The first call alone: the old regex ended it at the first `)]` inside the code.
        let single = try XCTUnwrap(parser.parse(content: tagged("[write_file(path='x.py', content='" + code + "')]"), tools: agentTools))
        XCTAssertEqual(single.function.arguments.count, 2)
        XCTAssertEqual(
            single.function.arguments["content"],
            .string("xs = [int(p) for p in s.split()]\nprint(a[f(0)]), other(x=1)"))
    }

    // MARK: (c) escapes are decoded in one pass, like a Python string literal

    func testEscapesDecodeInOnePass() throws {
        let cases: [(String, String)] = [
            (#"'a\\nb'"#, "a\\nb"),
            (#"'\d+\.\d+'"#, "\\d+\\.\\d+"),
            (#"'tab\there\r\n'"#, "tab\there\r\n"),
            (#"'it\'s'"#, "it's"),
            (#""say \"hi\"""#, "say \"hi\""),
            (#"'C:\\dir\\'"#, "C:\\dir\\"),
            (#"'\x41\u00e9\U0001F600\0\a\b\f\v'"#, "A\u{e9}\u{1F600}\u{0}\u{7}\u{8}\u{C}\u{B}"),
            ("'raw\nbreak'", "raw\nbreak"),
            ("'''x = 'q'\n\\tdone'''", "x = 'q'\n\tdone"),
            ("\"\"\"say \"hi\" ''\"\"\"", "say \"hi\" ''"),
            ("'  spaces kept  '", "  spaces kept  "),
            ("''", ""),
        ]
        for (literal, expected) in cases {
            let call = try XCTUnwrap(
                parser.parse(content: tagged("[write_file(path='p', content=" + literal + ")]"), tools: agentTools),
                literal)
            XCTAssertEqual(call.function.arguments["content"], .string(expected), literal)
        }
    }

    // MARK: (d) every call of one bracket list, streamed and at end of stream

    func testTwoCallsInOneListStreamedWithTagsAndAtEndOfStream() {
        let body = "[read_file(path='a.txt'), write_file(path='b.txt', content='x, y)]\\n')]"
        for endTagged in [true, false] {
            let text = endTagged ? tagged(body) : start + body
            let result = stream(text, tools: agentTools)
            XCTAssertEqual(result.calls.map(\.function.name), ["read_file", "write_file"], "end tag \(endTagged)")
            XCTAssertEqual(result.calls.first?.function.arguments["path"], .string("a.txt"))
            XCTAssertEqual(result.calls.last?.function.arguments["content"], .string("x, y)]\n"))
            XCTAssertEqual(result.residual.trimmingCharacters(in: .whitespacesAndNewlines), "")
        }
        // Text around the call list stays text; a second tagged list after it is read too.
        let mixed = "Let me look." + tagged(body) + " then " + tagged("[read_file(path='c.txt')]")
        let result = stream(mixed, tools: agentTools)
        XCTAssertEqual(result.calls.map(\.function.name), ["read_file", "write_file", "read_file"])
        XCTAssertEqual(result.residual, "Let me look. then ")
    }

    func testStartTagDetectionPreservesProseAndFindsLaterTags() {
        let body = "[read_file(path='a.txt')]"
        let complete = tagged(body)
        var cases: [([String], String, Int)] = [
            (["x < y " + complete + " after"], "x < y  after", 1),
            (["prose <", "|wrong " + complete + " tail"], "prose <|wrong  tail", 1),
            (["before " + String(start.prefix(8))], "before " + String(start.prefix(8)), 0),
        ]
        for split in 1..<start.count {
            let first = "first " + String(start.prefix(split))
            let remainder = String(start.dropFirst(split)) + body + end
            let second = remainder + " next " + complete + " last"
            cases.append(([first, second], "first  next  last", 2))
        }
        for (chunks, expectedText, expectedCalls) in cases {
            let processor = ToolCallProcessor(format: .lfm2)
            var residual = chunks.compactMap { processor.processChunk($0) }.joined()
            residual += processor.processEOS(returnBufferedText: true) ?? ""
            XCTAssertEqual(residual, expectedText, "\(chunks)")
            XCTAssertEqual(processor.toolCalls.count, expectedCalls, "\(chunks)")
        }
    }

    func testLargeFileBodyStreamsWithoutRescanningTheBuffer() {
        let content = String(repeating: "a", count: 200_000)
        let wire = tagged("[write_file(path='a.txt', content='" + content + "')]")
        let started = ProcessInfo.processInfo.systemUptime
        let result = stream(wire, tools: agentTools)
        XCTAssertLessThan(ProcessInfo.processInfo.systemUptime - started, 10)
        XCTAssertEqual(result.calls.first?.function.arguments["content"], .string(content))
    }

    func testTagSpellingsInsideArgumentStringsStayLiteral() {
        let content = "before " + start + " and " + end + " after"
        let body = "[read_file(path='a.txt'), write_file(path='b.txt', content='" + content + "')]"
        let wire = tagged(body)
        let groups = [
            parser.parseAll(content: wire, tools: agentTools),
            parser.parseEOS(wire, tools: agentTools),
            stream(wire, tools: agentTools).calls,
            stream(start + body, tools: agentTools).calls,
        ]
        for calls in groups {
            XCTAssertEqual(calls.map(\.function.name), ["read_file", "write_file"])
            XCTAssertEqual(calls.last?.function.arguments["content"], .string(content))
        }
        let tail = tagged("[read_file(path='c.txt')]")
        XCTAssertEqual(parser.parseEOS(wire + " after " + tail, tools: agentTools).count, 3)
        let nested = tagged("[probe(items=[\"" + end + "\"])]")
        XCTAssertEqual(stream(nested, tools: agentTools).calls.first?.function.arguments["items"],
                       .array([.string(end)]))
        for length in 1..<end.count {
            XCTAssertEqual(stream(start + body + end.prefix(length), tools: agentTools).calls.count, 2)
        }
    }

    // MARK: (e) round trip through the template's own encoding rule

    /// Mirrors the template macro `format_arg_value` and the call-list layout.
    private func templateValue(_ value: Any) -> String {
        switch value {
        case let string as String:
            var out = "'"
            for scalar in string.unicodeScalars {
                switch scalar {
                case "\\": out += "\\\\"
                case "'": out += "\\'"
                case "\n": out += "\\n"
                case "\r": out += "\\r"
                default: out.unicodeScalars.append(scalar)
                }
            }
            return out + "'"
        case is [Any], is [String: Any]:
            let data = try! JSONSerialization.data(withJSONObject: value, options: [.sortedKeys, .withoutEscapingSlashes])
            return String(decoding: data, as: UTF8.self)
        case let bool as Bool: return bool ? "True" : "False"
        case is NSNull: return "None"
        default: return "\(value)"
        }
    }

    private func templateCalls(_ calls: [(String, [(String, Any)])]) -> String {
        "[" + calls.map { name, args in
            name + "(" + args.map { $0.0 + "=" + templateValue($0.1) }.joined(separator: ", ") + ")"
        }.joined(separator: ", ") + "]"
    }

    func testTemplateEncodedValuesRoundTripExactly() {
        let strings = [
            "import re\nPAT = re.compile(r'(\\d+)(h|m|s)')\nprint(\"a\\tb\", 'q')\n",
            "xs = [int(p) for p in s.split()]\nprint(a[f(0)]), g(x=1)",
            "a, b, c",
            "tab\there\tand CRLF\r\nline2\r\n",
            "Привет, мир 🙂 é — ü",
            "",
            "  lead and trail  \n\n",
            "backslash at end \\",
            "\\'already escaped\\' \\\\n",
            "brackets ) ] } , = and name( inside a string",
        ]
        let plan: [Any] = [
            ["step": "Write duration.py, then test it", "status": "completed"],
            ["step": "Run \"pytest\" (all) ]", "status": "pending"],
        ]
        var calls: [(String, [(String, Any)])] = []
        for (i, text) in strings.enumerated() {
            calls.append(("probe", [("text", text), ("count", i * 7 + 2), ("flag", i % 2 == 0), ("items", plan)]))
        }
        calls.append(("write_file", [("path", "/w/x.py"), ("content", strings[0])]))
        let wire = tagged(templateCalls(calls))
        let expectedPlan: JSONValue = .array([
            .object(["step": .string("Write duration.py, then test it"), "status": .string("completed")]),
            .object(["step": .string("Run \"pytest\" (all) ]"), "status": .string("pending")]),
        ])
        for result in [stream(wire, tools: agentTools).calls, parser.parseEOS(wire, tools: agentTools)] {
            XCTAssertEqual(result.count, calls.count)
            guard result.count == calls.count else { continue }
            for (i, text) in strings.enumerated() {
                let args = result[i].function.arguments
                XCTAssertEqual(result[i].function.name, "probe")
                XCTAssertEqual(args["text"], .string(text), "value \(i)")
                XCTAssertEqual(args["count"], .int(i * 7 + 2))
                XCTAssertEqual(args["flag"], .bool(i % 2 == 0))
                XCTAssertEqual(args["items"], expectedPlan)
            }
            XCTAssertEqual(result.last?.function.arguments["content"], .string(strings[0]))
        }
    }

    // MARK: Untyped values and None

    func testUntypedJSONValuesAndNone() throws {
        let call = try XCTUnwrap(parser.parse(
            content: tagged(#"[f(items=[2, "a, b)"], opts={"k": [3.5]}, n=12, gone=None, word=True)]"#), tools: nil))
        XCTAssertEqual(call.function.arguments["items"], .array([.int(2), .string("a, b)")]))
        XCTAssertEqual(call.function.arguments["opts"], .object(["k": .array([.double(3.5)])]))
        XCTAssertEqual(call.function.arguments["n"], .string("12"))
        XCTAssertEqual(call.function.arguments["gone"], .null)
        XCTAssertEqual(call.function.arguments["word"], .string("True"))
        // A bracketed value that is not JSON stays text.
        let pythonList = try XCTUnwrap(parser.parse(content: tagged("[f(items=['a', 'b'])]"), tools: nil))
        XCTAssertEqual(pythonList.function.arguments["items"], .string("['a', 'b']"))
    }

    // MARK: (f) the package's existing Pythonic cases (ToolTests.swift), ported

    func testPortedBasic() throws {
        let call = try XCTUnwrap(parser.parse(content: tagged("[get_weather(location='Paris', unit='celsius')]"), tools: nil))
        XCTAssertEqual(call.function.name, "get_weather")
        XCTAssertEqual(call.function.arguments["location"], .string("Paris"))
        XCTAssertEqual(call.function.arguments["unit"], .string("celsius"))
    }

    func testPortedDoubleQuotes() throws {
        let call = try XCTUnwrap(parser.parse(content: tagged("[search(query=\"swift programming\")]"), tools: nil))
        XCTAssertEqual(call.function.name, "search")
        XCTAssertEqual(call.function.arguments["query"], .string("swift programming"))
    }

    func testPortedWithoutBrackets() throws {
        let call = try XCTUnwrap(parser.parse(content: tagged("current_time(timezone='UTC')"), tools: nil))
        XCTAssertEqual(call.function.name, "current_time")
        XCTAssertEqual(call.function.arguments["timezone"], .string("UTC"))
    }

    func testPortedNestedParentheses() throws {
        let content = start + "[run_script(code=\"response = requests.get('https://api.example.com/data')\")] " + end
        let call = try XCTUnwrap(parser.parse(content: content, tools: nil))
        XCTAssertEqual(call.function.name, "run_script")
        XCTAssertEqual(call.function.arguments["code"], .string("response = requests.get('https://api.example.com/data')"))
        let bare = try XCTUnwrap(parser.parse(content: tagged("run_script(code=\"print('hello')\")"), tools: nil))
        XCTAssertEqual(bare.function.name, "run_script")
        XCTAssertEqual(bare.function.arguments["code"], .string("print('hello')"))
    }

    func testPortedNoArguments() throws {
        let call = try XCTUnwrap(parser.parse(content: tagged("[current_time()]"), tools: nil))
        XCTAssertEqual(call.function.name, "current_time")
        XCTAssertTrue(call.function.arguments.isEmpty)
        let untagged = try XCTUnwrap(PythonicToolCallParser().parse(content: "[current_time()]", tools: nil))
        XCTAssertEqual(untagged.function.name, "current_time")
    }

    func testPortedMultipleToolsViaParseEOS() {
        let calls1 = parser.parseEOS(tagged("[get_weather(location='Paris'), current_time(timezone=\"UTC\")]"), tools: nil)
        XCTAssertEqual(calls1.map(\.function.name), ["get_weather", "current_time"])
        XCTAssertEqual(calls1.first?.function.arguments["location"], .string("Paris"))
        XCTAssertEqual(calls1.last?.function.arguments["timezone"], .string("UTC"))
        let calls2 = parser.parseEOS(
            tagged("[get_weather(location='London')]") + " <text> " + tagged("[current_time(timezone='UTC')]"), tools: nil)
        XCTAssertEqual(calls2.map(\.function.name), ["get_weather", "current_time"])
        XCTAssertEqual(calls2.first?.function.arguments["location"], .string("London"))
        XCTAssertEqual(calls2.last?.function.arguments["timezone"], .string("UTC"))
    }

    func testPortedTypeConversion() throws {
        let tools = [schema("set_temperature", ["value": "integer", "enabled": "boolean"])]
        let call = try XCTUnwrap(parser.parse(content: tagged("[set_temperature(value='25', enabled='true')]"), tools: tools))
        XCTAssertEqual(call.function.arguments["value"], .int(25))
        XCTAssertEqual(call.function.arguments["enabled"], .bool(true))
        let unquoted = try XCTUnwrap(parser.parse(content: tagged("[set_temperature(value=25, enabled=False)]"), tools: tools))
        XCTAssertEqual(unquoted.function.arguments["value"], .int(25))
        XCTAssertEqual(unquoted.function.arguments["enabled"], .bool(false))
    }

    func testNumberArgumentsBeyondIntRangeDoNotTrapOrRoundIntegers() {
        let tools = [schema("probe", ["ratio": "number"])]
        let body = "[probe(ratio=1e+308), probe(ratio=-1e+20), probe(ratio=9223372036854775807)]"
        let calls = stream(tagged(body), tools: tools).calls
        XCTAssertEqual(calls.compactMap { $0.function.arguments["ratio"] },
                       [.double(1e308), .double(-1e20), .int(Int.max)])
    }

    func testPortedLFM2FormatProcessor() throws {
        let processor = ToolCallProcessor(format: .lfm2)
        _ = processor.processChunk(tagged("[calculator(expression='2+2')]"))
        XCTAssertEqual(processor.toolCalls.count, 1)
        XCTAssertEqual(processor.toolCalls.first?.function.name, "calculator")
        XCTAssertEqual(processor.toolCalls.first?.function.arguments["expression"], .string("2+2"))
    }

    // MARK: MCP tool names carry `-` and `.` (`mcp__<server>__<original>`)

    func testCallNamesWithDashAndDotAreRead() {
        let tools = agentTools + [schema("mcp__context7__resolve-library-id", ["libraryName": "string"])]
        let body = "[mcp__context7__resolve-library-id(libraryName='react'), mcp__docs.v2__get-page(page-id='a-b', path='x')]"
        let result = stream(tagged(body), tools: tools)
        XCTAssertEqual(result.calls.map(\.function.name), ["mcp__context7__resolve-library-id", "mcp__docs.v2__get-page"])
        XCTAssertEqual(result.calls.first?.function.arguments["libraryName"], .string("react"))
        XCTAssertEqual(result.calls.last?.function.arguments["page-id"], .string("a-b"))
        XCTAssertEqual(result.calls.last?.function.arguments["path"], .string("x"))
        XCTAssertEqual(result.residual.trimmingCharacters(in: .whitespacesAndNewlines), "")
        // Spaces still end a name: no call named "a - b" or "b".
        for bad in ["[a - b(x=1)]", "a - b(x=1)", "[-a(x=1)]", "[.a(x=1)]"] {
            XCTAssertTrue(parser.parseEOS(tagged(bad), tools: nil).isEmpty, bad)
            XCTAssertTrue(stream(tagged(bad)).calls.isEmpty, bad)
        }
    }

    func testDottedAndDecomposedSchemaArgumentNamesAreRead() {
        let name = "mcp__docs__search"
        let decomposed = "cafe\u{301}"
        let tools = [schema(name, ["page.size": "integer", decomposed: "integer"])]
        let body = "[\(name)(page.size=1, \(decomposed)=2)]"
        XCTAssertEqual(stream(tagged(body), tools: tools).calls.first?.function.arguments,
                       ["page.size": .int(1), decomposed: .int(2)])
    }

    // MARK: (g) malformed input: no crash, no half-read call

    func testMalformedInputGivesNoHalfReadCall() {
        let malformed = [
            "[write_file(path='a.py', content='def f():\\n    return 1)]",  // unterminated string
            "[update_plan(steps=[{\"step\": \"a\"})]",  // unbalanced bracket
            "[update_plan(steps=[{\"step\": \"a\"}]",  // list never closed
            "[write_file(path='a.py', content='it's broken')]",  // stray quote ends the string early
            "[f('positional')]",  // an argument without a name
            "no call here (really)",
            "[]",
            "",
            "[",
            "[f(",
            "[f(x=",
            "[f(x='\\",
        ]
        for body in malformed {
            XCTAssertNil(parser.parse(content: tagged(body), tools: agentTools), body)
            XCTAssertTrue(parser.parseEOS(tagged(body), tools: agentTools).isEmpty, body)
            XCTAssertTrue(parser.parseEOS(start + body, tools: agentTools).isEmpty, body)
            let result = stream(tagged(body), tools: agentTools)
            XCTAssertTrue(result.calls.isEmpty, body)
        }
        // A complete call before a broken one is kept; the broken one is not invented.
        let calls = parser.parseEOS(tagged("[read_file(path='ok.txt'), write_file(path='b', content='never closed)]"), tools: agentTools)
        XCTAssertEqual(calls.map(\.function.name), ["read_file"])
        XCTAssertEqual(calls.first?.function.arguments["path"], .string("ok.txt"))
    }

    func testCallRequiresAListSeparatorOrAValidClosingBoundary() {
        for body in ["[f(x='a') junk]", "[f(x='a'))]", "[f(x='a')",
                     "[f(x='a') g()]", "[f(x='a')] junk"] {
            XCTAssertTrue(parser.parseAll(content: tagged(body), tools: nil).isEmpty, body)
            XCTAssertTrue(stream(tagged(body)).calls.isEmpty, body)
            XCTAssertTrue(stream(start + body).calls.isEmpty, body)
        }
    }

    func testAmbiguousKeywordArgumentsAreRejected() {
        for body in ["[f(x='first', x='second')]", "[f(x=1 y=2)]"] {
            XCTAssertTrue(parser.parseAll(content: tagged(body), tools: nil).isEmpty, body)
            XCTAssertTrue(stream(tagged(body)).calls.isEmpty, body)
        }
    }

    func testTruncatedBooleanIsNotCoercedToFalse() {
        let body = "[probe(flag=Tru), probe(flag=False)]"
        let calls = stream(tagged(body), tools: agentTools).calls
        XCTAssertEqual(calls.compactMap { $0.function.arguments["flag"] }, [.string("Tru"), .bool(false)])
    }
}
