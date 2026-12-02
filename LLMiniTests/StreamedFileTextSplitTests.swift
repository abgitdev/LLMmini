import XCTest
@testable import LLMini

/// P1 Fault 2 (24 Nov, screenshot 3): the live pane drew the tree characters
/// of a README (`├──`, `└──`) as "��—" while the file on disk was right.
///
/// The text reaches the pane as decoded fragments; the lexer reads their
/// UTF-8 bytes, unescapes JSON strings (also string-encoded arguments and
/// `\uXXXX` escapes with surrogate pairs) and XML entities, and keeps the
/// bytes in a ring. These tests split a tree at every place a fragment can
/// end — every Unicode scalar of the raw forms, and every byte of the escaped
/// forms, which are ASCII — and compare the pane's text with the whole file.
/// A fragment can only end inside a UTF-8 character if the producer has
/// already replaced the bytes with U+FFFD; that happens before this layer
/// (see RESULTS-p1.md).
final class StreamedFileTextSplitTests: XCTestCase {
    static let tree = """
    # Calculator

    ```
    ├── Package.swift            # SwiftPM manifest
    ├── Sources/
    │   ├── CalculatorCore/
    │   │   └── CalculatorCore.swift  # state machine and logic
    │   └── CalculatorApp/
    └── Tests/ — “all green” 😀 café ½
    ```

    """

    /// A JSON string literal; `asciiOnly` writes every other scalar as
    /// `\\uXXXX`, a scalar outside the BMP as its surrogate pair.
    static func json(_ text: String, asciiOnly: Bool) -> String {
        var out = "\""
        for scalar in text.unicodeScalars {
            switch scalar {
            case "\"": out += "\\\""
            case "\\": out += "\\\\"
            case "\n": out += "\\n"
            case "\t": out += "\\t"
            default:
                if asciiOnly, scalar.value > 0x7E {
                    for unit in String(scalar).utf16 { out += String(format: "\\u%04x", unit) }
                } else { out.unicodeScalars.append(scalar) }
            }
        }
        return out + "\""
    }

    /// The forms a model writes a file in, each up to the end of the file text.
    static var sources: [(name: String, text: String, ascii: Bool)] {
        let inner = #"{"path":"README.md","content":"# + json(tree, asciiOnly: true)
        return [
            ("json-raw", #"<tool_call>{"name":"write_file","arguments":{"path":"README.md","content":"#
                + json(tree, asciiOnly: false), false),
            ("json-escaped", #"<tool_call>{"name":"write_file","arguments":{"path":"README.md","content":"#
                + json(tree, asciiOnly: true), true),
            ("json-string-arguments", #"<tool_call>{"name":"write_file","arguments":"# + json(inner, asciiOnly: true), true),
            ("xml-raw", "<tool_call>\n<function=write_file>\n<parameter=path>README.md</parameter>\n<parameter=content>"
                + tree + "</parameter>", false),
            ("xml-entities", "<tool_call>\n<function=write_file>\n<parameter=path>README.md</parameter>\n<parameter=content>"
                + tree.unicodeScalars.map { $0.value > 0x7E ? String(format: "&#x%X;", $0.value) : String($0) }.joined()
                + "</parameter>", true),
        ]
    }

    private func previewText(_ fragments: [Substring]) -> String? {
        let lexer = StreamedFileTargetLexer()
        for fragment in fragments { lexer.consume(String(fragment)) }
        return lexer.makePreview().document.text
    }

    func testATreeSplitAtEveryBoundaryReadsAsTheWholeFile() {
        for source in Self.sources {
            XCTAssertEqual(previewText([Substring(source.text)]), Self.tree, source.name)
            // Two fragments, split before every scalar (every byte of an ASCII form).
            let view = source.text.unicodeScalars
            if source.ascii { XCTAssertTrue(view.allSatisfy { $0.isASCII }, source.name) }
            var failures = 0
            for index in view.indices where index != view.startIndex {
                let head = Substring(view[..<index]), tail = Substring(view[index...])
                if previewText([head, tail]) != Self.tree { failures += 1 }
            }
            XCTAssertEqual(failures, 0, "\(source.name): splits that changed the text")
            // One scalar per fragment, as a model that writes a token per character.
            XCTAssertEqual(previewText(view.map { Substring(String($0)) }), Self.tree, source.name)
        }
    }

    /// The whole way the pane gets its text: the pass's progress object, its
    /// parser queue and the published preview, a scalar per token.
    func testTheProgressObjectPublishesTheTreeWholeWhateverTheTokens() async throws {
        for source in Self.sources {
            let progress = GenerationTokenProgress()
            defer { progress.finish() }
            for scalar in source.text.unicodeScalars { progress.recordToken(decoded: String(scalar)) }
            // The pane gets a new picture at most once per refresh interval.
            var text: String?
            for _ in 0..<20 where text != Self.tree {
                try await Task.sleep(for: .milliseconds(100))
                progress.flushTargetParserForTesting()
                text = progress.snapshot.filePreview?.document.text
            }
            XCTAssertEqual(text, Self.tree, source.name)
        }
    }

    /// A ring that has dropped its oldest bytes starts on a whole character.
    func testATruncatedTailStartsOnAWholeCharacter() {
        let lexer = StreamedFileTargetLexer()
        lexer.consume(#"<tool_call>{"name":"write_file","arguments":{"path":"README.md","content":""#)
        let line = Self.json("│   ├── CalculatorCore/\n", asciiOnly: false).dropFirst().dropLast()
        for _ in 0..<(StreamedFileContent.maximumBytes / 20) { lexer.consume(String(line)) }
        let text = lexer.makePreview().document.text ?? ""
        XCTAssertTrue(lexer.makePreview().document.isTruncated)
        XCTAssertFalse(text.contains("\u{FFFD}"))
        XCTAssertTrue(text.hasSuffix("│   ├── CalculatorCore/\n"))
    }

    /// Where the "��—" of screenshot 3 comes from: a token that ends inside a
    /// character, decoded on its own (as the native MLX pass decodes each token
    /// for the progress object), is already U+FFFD before the pane reads it.
    /// The bytes are gone at that point; this layer cannot bring them back.
    func testACharacterSplitBetweenTokensArrivesAlreadyReplaced() {
        let bytes = Array("├── Package.swift".utf8)
        // "├──" is E2 94 9C · E2 94 80 · E2 94 80; a token boundary after E2 94.
        let tokens = [bytes[0..<2], bytes[2..<6], bytes[6...]].map { String(decoding: $0, as: UTF8.self) }
        let lexer = StreamedFileTargetLexer()
        lexer.consume("<tool_call>\n<function=write_file>\n<parameter=content>")
        for token in tokens { lexer.consume(token) }
        XCTAssertEqual(lexer.makePreview().document.text, "\u{FFFD}\u{FFFD}── Package.swift")
    }
}

