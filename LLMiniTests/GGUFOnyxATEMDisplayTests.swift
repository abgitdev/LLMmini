import Foundation
import XCTest
@testable import LLMini

/// Always on. What the chat shows for an Onyx/ATEM call pass: the call header
/// (`<|start|>assistant to=<tool><|message|>`) is routing, and a thought before
/// the call ends where the call message begins. Without this a real
/// Muse-Glimmer-30B GGUF run showed one "to=write_file" line per call.
final class GGUFOnyxATEMDisplayTests: XCTestCase {
    private let call = """
         to=self<|message|>Need inspect environment, create project, init git.

        Let's create plan.<|eom|><|start|>assistant to=update_plan<|message|><atem:function_calls>
        <atem:invoke name="update_plan">
        <atem:parameter name="explanation">Initial planning</atem:parameter>
        <atem:parameter name="plan">[{"status":"pending","step":"Inspect environment"}, {"status":"pending","step":"Commit to Git"}]</atem:parameter>
        </atem:invoke>
        </atem:function_calls>
        """

    /// The answer text the GGUF Agent loop presents for a pass with calls.
    private func presented(_ raw: String) -> String {
        let visible = ToolCallMarkupPresentationPolicy.visibleText(
            GGUFOutputNormalizer.displayText(from: raw, thinkingEnabled: true),
            toolNames: ["update_plan", "write_file", "terminal"])
        return ThinkingParser.parse(visible).answer.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    func testOnyxCallHeadersAreNotShown() {
        let bare = #" to=write_file<|message|><atem:function_calls>"# + "\n"
            + #"<atem:invoke name="write_file">"# + "\n" + #"<atem:parameter name="path">.gitignore</atem:parameter>"# + "\n"
            + #"<atem:parameter name="content">__pycache__/</atem:parameter>"# + "\n</atem:invoke>\n</atem:function_calls>"
        XCTAssertEqual(GGUFToolProtocol.calls(in: bare).map(\.function.name), ["write_file"])
        XCTAssertEqual(presented(bare), "")
        XCTAssertEqual(presented(call), "")
        let display = GGUFOutputNormalizer.displayText(from: call, thinkingEnabled: true)
        XCTAssertTrue(display.hasPrefix("<think>Need inspect environment"), display)
        let close = try? XCTUnwrap(display.range(of: "</think>"))
        let markup = try? XCTUnwrap(display.range(of: "<atem:function_calls>"))
        XCTAssertNotNil(close); XCTAssertNotNil(markup)
        if let close, let markup { XCTAssertLessThan(close.lowerBound, markup.lowerBound) }
        XCTAssertFalse(display.contains("to=update_plan"))
        XCTAssertEqual(GGUFOutputNormalizer.displayText(from: call, thinkingEnabled: false).hasPrefix("<atem:function_calls>"), true)
    }
}
