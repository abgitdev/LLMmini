import Foundation
import XCTest
import MLXLMCommon

/// JSON numbers 0 and 1 in tool arguments must stay numbers. `JSONSerialization`
/// returns them as `NSNumber`, which also casts to `Bool`; a tool that reads
/// `start_line` with `asInt()` then sees no value at all.
final class ToolArgumentNumberTypingTests: XCTestCase {
    private var tools: [[String: any Sendable]] {
        let properties: [String: any Sendable] = [
            "path": ["type": "string"] as [String: any Sendable],
            "start_line": ["type": "integer"] as [String: any Sendable],
            "line_count": ["type": "integer"] as [String: any Sendable],
            "items": ["type": "array"] as [String: any Sendable],
            "flag": ["type": "boolean"] as [String: any Sendable],
        ]
        let parameters: [String: any Sendable] = ["type": "object", "properties": properties]
        return [["type": "function", "function": ["name": "read_file", "parameters": parameters] as [String: any Sendable]]]
    }

    private func run(_ format: ToolCallFormat, _ text: String) -> [ToolCall] {
        let processor = ToolCallProcessor(format: format, tools: tools)
        _ = processor.processChunk(text)
        processor.processEOS()
        return processor.toolCalls
    }

    func testJSONFormatKeepsZeroAndOneAsIntegers() throws {
        let calls = run(.json, #"<tool_call>{"name": "read_file", "arguments": {"path": "a.txt", "start_line": 1, "line_count": 0, "items": [0, 1, 5], "flag": true}}</tool_call>"#)
        let args = try XCTUnwrap(calls.first?.function.arguments)
        XCTAssertEqual(args["start_line"], .int(1))
        XCTAssertEqual(args["line_count"], .int(0))
        XCTAssertEqual(args["items"], .array([.int(0), .int(1), .int(5)]))
        XCTAssertEqual(args["flag"], .bool(true))
    }

    func testLFM2KeepsZeroAndOneAsIntegers() throws {
        let calls = run(.lfm2, "<|tool_call_start|>[read_file(path='a.txt', start_line=1, line_count=0, items=[0, 1, 5], flag=True)]<|tool_call_end|>")
        let args = try XCTUnwrap(calls.first?.function.arguments)
        XCTAssertEqual(args["start_line"], .int(1))
        XCTAssertEqual(args["line_count"], .int(0))
        XCTAssertEqual(args["items"], .array([.int(0), .int(1), .int(5)]))
        XCTAssertEqual(args["flag"], .bool(true))
    }

    func testMistralKeepsZeroAndOneAsIntegers() throws {
        let calls = run(.mistral, #"[TOOL_CALLS]read_file[ARGS]{"path": "a.txt", "start_line": 1, "line_count": 0, "flag": true}"#)
        let args = try XCTUnwrap(calls.first?.function.arguments)
        XCTAssertEqual(args["start_line"], .int(1))
        XCTAssertEqual(args["line_count"], .int(0))
        XCTAssertEqual(args["flag"], .bool(true))
    }

    func testKimiK2KeepsZeroAndOneAsIntegers() throws {
        let kimi = try XCTUnwrap(KimiK2ToolCallParser().parse(
            content: #"functions.read_file:0<|tool_call_argument_begin|>{"path": "a.txt", "start_line": 1, "line_count": 0}"#,
            tools: tools))
        XCTAssertEqual(kimi.function.arguments["start_line"], .int(1))
        XCTAssertEqual(kimi.function.arguments["line_count"], .int(0))
    }

    func testJSONValueFromKeepsBooleansAndNumbersApart() throws {
        let object = try XCTUnwrap(JSONSerialization.jsonObject(
            with: Data(#"{"t": true, "f": false, "z": 0, "o": 1, "two": 2, "one": 1.0, "half": 1.5}"#.utf8)) as? [String: Any])
        let decoded = JSONValue.from(object)
        XCTAssertEqual(decoded, .object([
            "t": .bool(true), "f": .bool(false), "z": .int(0), "o": .int(1), "two": .int(2),
            "one": .int(1), "half": .double(1.5),
        ]))
        let literals: [Any] = [true, false, 0, 1, 2, 1.0, 1.5]
        XCTAssertEqual(JSONValue.from(literals), .array([
            .bool(true), .bool(false), .int(0), .int(1), .int(2), .double(1.0), .double(1.5),
        ]))
        XCTAssertEqual(JSONValue.from(NSNumber(value: true)), .bool(true))
        XCTAssertEqual(JSONValue.from(NSNumber(value: 1)), .int(1))
    }

    func testJSONValueFromPreservesUnsignedNumbersThatCannotBridgeExactly() throws {
        let digits = "18446744073709551615"
        let json = try JSONSerialization.jsonObject(with: Data("[\(digits)]".utf8))
        XCTAssertEqual(JSONValue.from(json), .array([.string(digits)]))
        XCTAssertEqual(JSONValue.from(NSNumber(value: UInt64.max)), .string(digits))
        XCTAssertEqual(JSONValue.from(NSNumber(value: UInt64(Int.max) + 1)), .double(9_223_372_036_854_775_808))
    }
}
