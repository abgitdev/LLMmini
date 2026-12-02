import Foundation
import MLXLMCommon
import XCTest
@testable import LLMini

/// Always on. A gpt-oss GGUF: llama.cpp marks `<|start|>`, `<|channel|>`,
/// `<|message|>`, `<|end|>` and `<|constrain|>` user-defined (attribute 16),
/// `<|call|>` and `<|return|>` control. Requiring control tokens left the
/// model outside Harmony, and its Agent passes ended at the derived bare
/// `<|start|>` after the analysis message. The raw pass is what a real
/// gpt-oss-20b GGUF writes for the first pass of a small coding task (the
/// runtime appends `<|call|>` for the Harmony reader).
final class GGUFHarmonyVocabularyTests: XCTestCase {
    private let suffix = "est is trivial or purely informational.<|end|><|start|>assistant"
    private let pass = "<|channel|>analysis<|message|>We need to implement duration.py, run tests, commit."
        + " Check repository contents. Let's list files.<|end|>"
        + #"<|start|>assistant<|channel|>commentary to=functions.search <|constrain|>json<|message|>{"path":"", "query":"test_duration.py"}<|call|>"#
    private let derived = ["<tool_response>", "<|im_start|>", "<|start|>"]

    private func deliver(_ raw: String, markers: [String]) -> (text: String, stopped: Bool) {
        var stream = AgentForeignRoleBoundaryStream(markers: markers, renderedSuffix: suffix)
        var text = ""
        for piece in raw.split(separator: "<", omittingEmptySubsequences: false).enumerated()
            .map({ $0.offset == 0 ? String($0.element) : "<" + $0.element }) where !stream.didStop {
            text += stream.consume(piece)
        }
        if !stream.didStop { text += stream.finish() }
        return (text, stream.didStop)
    }

    func testUserDefinedProtocolTokensCount() {
        XCTAssertTrue(GGUFHarmonyVocabulary.isProtocolToken(control: false, attributes: 16))
        XCTAssertTrue(GGUFHarmonyVocabulary.isProtocolToken(control: true, attributes: 8))
        XCTAssertFalse(GGUFHarmonyVocabulary.isProtocolToken(control: false, attributes: 2))
        XCTAssertFalse(GGUFHarmonyVocabulary.isProtocolToken(control: false, attributes: 0))
    }

    func testDerivedOpenerCutTheCommentaryCall() {
        let cut = deliver(pass, markers: derived)
        XCTAssertTrue(cut.stopped)
        XCTAssertTrue(cut.text.hasSuffix("Let's list files.<|end|>"), cut.text)
        XCTAssertTrue(GGUFToolProtocol.calls(in: cut.text).isEmpty)
    }

    func testHarmonyMarkersLetTheCallThroughAndTheChatShowsNoMarkup() throws {
        let markers = GGUFAgentRoleBoundary.markers(family: .embedded, harmony: true, renderedProbe: nil, renderedToolProbe: nil)
        XCTAssertEqual(markers, HarmonyToolProtocol.foreignRoleMarkers)
        let delivered = deliver(pass, markers: markers)
        XCTAssertFalse(delivered.stopped)
        XCTAssertEqual(delivered.text, pass)
        let calls = GGUFToolProtocol.calls(in: delivered.text)
        XCTAssertEqual(calls.map(\.function.name), ["search"])
        XCTAssertEqual(calls.first?.function.arguments["query"], .string("test_duration.py"))
        let display = GGUFOutputNormalizer.displayText(from: delivered.text, thinkingEnabled: true, harmony: true)
        let visible = ToolCallMarkupPresentationPolicy.visibleText(display, toolNames: ["search"])
        for markup in ["to=functions", "<|channel|>", "<|constrain|>", "<|message|>", "<|start|>", "<|call|>"] {
            XCTAssertFalse(visible.contains(markup), "\(markup) in \(visible)")
        }
        XCTAssertEqual(ThinkingParser.parse(visible).answer.trimmingCharacters(in: .whitespacesAndNewlines), "")
    }

    func testHarmonyFinalAnswerIsShownWithoutMarkup() {
        let raw = "<|channel|>analysis<|message|>All tests pass.<|end|>"
            + "<|start|>assistant<|channel|>final<|message|>DONE: 5 tests passed, commit 1a2b3c4<|return|>"
        let delivered = deliver(raw, markers: HarmonyToolProtocol.foreignRoleMarkers)
        XCTAssertFalse(delivered.stopped)
        let display = GGUFOutputNormalizer.displayText(from: delivered.text, thinkingEnabled: false, harmony: true)
        XCTAssertEqual(ThinkingParser.parse(display).answer.trimmingCharacters(in: .whitespacesAndNewlines),
                       "DONE: 5 tests passed, commit 1a2b3c4")
    }
}
