import Foundation
import MLX
import MLXLMCommon
import XCTest
@testable import LLMini

/// Harness step 6 (spec 7): tool arguments the models send.
final class AgentHarnessToolArgumentTests: XCTestCase {
    func testUTF8EncodingArgumentIsAccepted() throws {
        let definition = AgentRuntime.ToolDefinition(name: "write_file", description: "",
            arguments: ["path": .init(kind: .string, isRequired: true), "content": .init(kind: .string, isRequired: true)],
            permission: .workspaceMutation)
        let call = AgentRuntime.ToolCall(name: "write_file",
            arguments: ["path": .string("a.swift"), "content": .string("x"), "encoding": .string("UTF-8")])
        XCTAssertNoThrow(try definition.validate(call))
        XCTAssertNil(try definition.normalized(call).arguments["encoding"])
        // Another encoding is still refused: the tool cannot honour it.
        let latin = AgentRuntime.ToolCall(name: "write_file",
            arguments: ["path": .string("a.swift"), "content": .string("x"), "encoding": .string("latin1")])
        XCTAssertThrowsError(try definition.validate(latin))
    }
}
