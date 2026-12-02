import Foundation
import MLXLMCommon
import XCTest
@testable import LLMini

/// Always on. Gemma 4 GGUF in Agent mode: after a tool response its template
/// ends the prompt in `<|channel>thought\n`, so the model's pass starts inside
/// that thought. The raw passes below are the shapes a real gemma-4-12B QAT
/// GGUF wrote; before the runtime echoed the opener, every call after the
/// first tool result was refused as unreadable.
final class GGUFGemmaThoughtPrefillTests: XCTestCase {
    private let afterToolResponse = #"<channel|><|tool_call>call:terminal{command:<|"|>git init && echo "__pycache__/ " > .gitignore<|"|>}<tool_call|>"#
    private let thoughtThenCall = #"Wait, I wrote a placeholder. Let me write the actual implementation."# + "\n"
        + #"<channel|><|tool_call>call:write_file{content:<|"|>def parse_duration(text):"# + "\n"
        + #"    return 0"# + "\n" + #"<|"|>,path:<|"|>duration.py<|"|>}<tool_call|>"#

    func testPrefilledOpenerIsEchoedOnlyForGemmaAfterAToolResponse() {
        let prefilled = "<|tool_response>response:terminal{value:<|\"|>ok<|\"|>}<tool_response|><|channel>thought\n"
        XCTAssertEqual(GGUFGemmaThoughtPrefill.echo(family: .gemmaTools, renderedSuffix: prefilled), "<|channel>thought")
        XCTAssertNil(GGUFGemmaThoughtPrefill.echo(family: .gemmaTools, renderedSuffix: "<turn|>\n<|turn>model\n"))
        XCTAssertNil(GGUFGemmaThoughtPrefill.echo(family: .gemmaTools, renderedSuffix: "<|turn>model\n<|channel>thought\n<channel|>"))
        for family in [GGUFPromptFamily.embedded, .generic, .gemmaTurn, .onyxATEM, .inkling] {
            XCTAssertNil(GGUFGemmaThoughtPrefill.echo(family: family, renderedSuffix: prefilled), "\(family)")
        }
    }

    func testCallAfterTheTemplatesThoughtOpenerIsRead() throws {
        // Without the opener the parser sees a reserved `<channel|>` before the call.
        XCTAssertTrue(GGUFToolProtocol.calls(in: afterToolResponse, nativeGemma: true).isEmpty)
        XCTAssertTrue(GGUFToolProtocol.containsMalformedCallIntent(afterToolResponse, nativeGemma: true))
        // With the echoed opener, as the MLX path already reads it.
        let output = GGUFGemmaThoughtPrefill.opener + afterToolResponse
        let calls = GGUFToolProtocol.calls(in: output, nativeGemma: true)
        XCTAssertEqual(calls.map(\.function.name), ["terminal"])
        XCTAssertEqual(calls.first?.function.arguments["command"], .string(#"git init && echo "__pycache__/ " > .gitignore"#))
        XCTAssertFalse(GGUFToolProtocol.containsMalformedCallIntent(output, nativeGemma: true))
    }

    /// The history the GGUF Agent loop builds for a call pass: the thought goes
    /// back only as reasoning, never as the turn's visible text (which Gemma's
    /// template would write after `<tool_response|>`).
    func testThoughtOfACallPassReturnsOnlyAsReasoning() {
        let output = GGUFGemmaThoughtPrefill.opener + thoughtThenCall
        XCTAssertEqual(GGUFToolProtocol.calls(in: output, nativeGemma: true).map(\.function.name), ["write_file"])
        XCTAssertEqual(GGUFToolProtocol.proseBeforeCalls(in: output), "")
        let thought = ToolTurnReasoningCarrier.thought(in: output)
        XCTAssertTrue(thought.contains("Let me write the actual implementation."), thought)
        XCTAssertFalse(thought.contains("tool_call"), thought)
    }
}
