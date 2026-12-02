import Foundation
import XCTest

@testable import LLMini

final class ReasoningMarkdownPolicyTests: XCTestCase {
    func testParagraphsListsAndInlineCodeKeepTheirMarkdownMeaning() throws {
        let document = ReasoningMarkdownPolicy.parse("First **check** `value`.\n\n- Read the file\n- Check the result")
        XCTAssertEqual(document.blocks.count, 2)
        guard case .prose(let paragraph) = document.blocks[0],
              case .prose(let list) = document.blocks[1] else {
            return XCTFail("Expected separate prose blocks")
        }
        XCTAssertEqual(String(paragraph.characters), "First check value.")
        XCTAssertTrue(paragraph.runs.contains { $0.inlinePresentationIntent?.contains(.code) == true })
        XCTAssertTrue(paragraph.runs.contains { $0.inlinePresentationIntent?.contains(.stronglyEmphasized) == true })
        XCTAssertEqual(String(list.characters), "•\tRead the file\n•\tCheck the result")
        XCTAssertFalse(document.isTruncated)
    }

    func testCodeFenceKeepsLanguageAndLiteralCodeBetweenParagraphs() {
        let document = ReasoningMarkdownPolicy.parse("Before.\n\n```swift\nlet value = \"**literal**\"\n```\n\nAfter.")
        XCTAssertEqual(document.blocks.count, 3)
        XCTAssertEqual(document.blocks[1], .code("let value = \"**literal**\"", language: "swift"))
        guard case .prose(let after) = document.blocks[2] else {
            return XCTFail("Expected prose after code")
        }
        XCTAssertEqual(String(after.characters), "After.")
    }

    func testIncompleteStreamingFenceIsCodeWithoutAnInventedClosingMarker() {
        XCTAssertEqual(ReasoningMarkdownPolicy.parse("```swift\nlet value = 1").blocks,
                       [.code("let value = 1", language: "swift")])
        XCTAssertEqual(ReasoningMarkdownPolicy.parse("```\nvalue").blocks,
                       [.code("value", language: nil)])
    }

    func testLongAndTildeFencesDoNotCloseOnShorterMarkers() {
        XCTAssertEqual(ReasoningMarkdownPolicy.parse("````text\n```\n````").blocks,
                       [.code("```", language: "text")])
        XCTAssertEqual(ReasoningMarkdownPolicy.parse("~~~swift\nlet value = 1\n~~~").blocks,
                       [.code("let value = 1", language: "swift")])
    }

    func testLongReasoningUsesTheExistingHeadAndTailBound() {
        let source = "HEAD " + String(repeating: "word ", count: 10_000) + " TAIL"
        let preview = ToolResultRenderPolicy.preview(source)
        let document = ReasoningMarkdownPolicy.parse(source)
        let rendered = document.blocks.compactMap { block -> String? in
            guard case .prose(let text) = block else { return nil }
            return String(text.characters)
        }.joined(separator: "\n\n")
        XCTAssertTrue(document.isTruncated)
        XCTAssertTrue(rendered.hasPrefix("HEAD "))
        XCTAssertTrue(rendered.hasSuffix(" TAIL"))
        XCTAssertLessThanOrEqual(rendered.utf8.count, preview.text.utf8.count)
    }
}
