import XCTest
import os
@testable import LLMini

final class WorkspaceFileSyntaxTests: XCTestCase {
    func testDetectsLanguagesByExtensionAndShellProfile() {
        let samples: [(String, WorkspaceFileLanguage)] = [
            ("Sources/Feature.SWIFT", .swift), ("config.json", .json), ("events.jsonl", .json),
            ("README.md", .markdown), ("notes.markdown", .markdown), ("scripts/run.sh", .shell),
            (".zshrc", .shell), ("main.py", .python), ("types.pyi", .python),
            ("index.js", .javascript), ("view.jsx", .javascript), ("module.mjs", .javascript),
            ("app.tsx", .typescript), ("module.cts", .typescript), ("config.yaml", .yaml),
            ("config.yml", .yaml), ("Cargo.toml", .toml), ("README", .plainText),
            ("notes.txt", .plainText), ("image.png", .plainText)
        ]
        for (path, expected) in samples {
            XCTAssertEqual(WorkspaceFileLanguage.detect(path: path), expected, path)
        }
    }

    func testSwiftKeywordsStringsAndCommentsDoNotOverlap() {
        let text = #"let title = "if \"quoted\" // text" // return 42"# + "\nvar count = 12.5e-2"
        let tokens = WorkspaceFileSyntax.tokens(in: text, language: .swift)
        XCTAssertEqual(tokens.map(\.kind), [.keyword, .string, .comment, .keyword, .number])
        XCTAssertEqual(lexemes(tokens, in: text), [
            "let", #""if \"quoted\" // text""#, "// return 42", "var", "12.5e-2"
        ])
        for pair in zip(tokens, tokens.dropFirst()) {
            XCTAssertLessThanOrEqual(NSMaxRange(pair.0.range), pair.1.range.location)
        }
    }

    func testSwiftNestedCommentConsumesKeywordsAndStringsInsideIt() {
        let text = #"/* outer /* nested */ let value = "text" */ struct Item {}"#
        let tokens = WorkspaceFileSyntax.tokens(in: text, language: .swift)
        XCTAssertEqual(tokens.map(\.kind), [.comment, .keyword, .type])
        XCTAssertEqual(lexemes(tokens, in: text), [#"/* outer /* nested */ let value = "text" */"#, "struct", "Item"])
    }

    func testSwiftMultilineStringAndUnterminatedString() {
        let multiline = "let text = \"\"\"\nreturn 42 // text\n\"\"\""
        let tokens = WorkspaceFileSyntax.tokens(in: multiline, language: .swift)
        XCTAssertEqual(tokens.map(\.kind), [.keyword, .string])
        XCTAssertEqual(lexemes(tokens, in: multiline).last, "\"\"\"\nreturn 42 // text\n\"\"\"")

        let unterminated = "\"unfinished\nlet value = 2"
        let recovered = WorkspaceFileSyntax.tokens(in: unterminated, language: .swift)
        XCTAssertEqual(recovered.map(\.kind), [.string, .keyword, .number])
        XCTAssertEqual(lexemes(recovered, in: unterminated), ["\"unfinished", "let", "2"])
        let trailingEscape = "\"unfinished\\"
        XCTAssertEqual(WorkspaceFileSyntax.tokens(in: trailingEscape, language: .swift), [
            WorkspaceFileToken(range: NSRange(location: 0, length: trailingEscape.utf16.count), kind: .string)
        ])
    }

    func testTokenRangesUseUTF16AndWholeIdentifiers() {
        let text = "let name = \"😀\"; let名 = 3; letter = 4"
        let tokens = WorkspaceFileSyntax.tokens(in: text, language: .swift)
        XCTAssertEqual(lexemes(tokens, in: text), ["let", "\"😀\"", "3", "4"])
        XCTAssertEqual(tokens[1].range.length, 4)
    }

    func testCommonFormatsRecognizeTheirOwnCommentAndStringDelimiters() {
        let samples: [(WorkspaceFileLanguage, String, [WorkspaceFileToken.Kind])] = [
            (.json, #"{"name": "// value", "enabled": true, "count": 5}"#, [.string, .string, .string, .keyword, .string, .number]),
            (.python, "def item(): # comment\n    return 'text'", [.keyword, .function, .comment, .keyword, .string]),
            (.shell, "if true; then # comment\necho \"hello\"; fi", [.keyword, .keyword, .comment, .string, .keyword]),
            (.javascript, "const item = `text`; /* comment */", [.keyword, .string, .comment]),
            (.typescript, "export interface Item { value: 'text' }", [.keyword, .keyword, .type, .string]),
            (.yaml, "enabled: true # comment", [.keyword, .comment]),
            (.toml, "enabled = false # comment", [.keyword, .comment]),
            (.markdown, "# Title\n`code` <!-- comment -->", [.keyword, .string, .comment])
        ]
        for (language, text, expected) in samples {
            XCTAssertEqual(WorkspaceFileSyntax.tokens(in: text, language: language).map(\.kind), expected, text)
        }
        XCTAssertTrue(WorkspaceFileSyntax.tokens(in: "let value = \"text\" // comment", language: .plainText).isEmpty)
    }

    func testMegabyteUnterminatedCommentAndDenseTokensStayBounded() {
        let text = "/*" + String(repeating: "a", count: 1_048_574)
        let started = Date()
        let tokens = WorkspaceFileSyntax.tokens(in: text, language: .swift)
        XCTAssertEqual(tokens, [WorkspaceFileToken(range: NSRange(location: 0, length: 1_048_576), kind: .comment)])

        let dense = String(repeating: "let x = 1\n", count: 110_000)
        let denseTokens = WorkspaceFileSyntax.tokens(in: dense, language: .swift)
        XCTAssertGreaterThan(denseTokens.count, 16_384)
        XCTAssertLessThanOrEqual(denseTokens.count, WorkspaceFileSyntax.maximumTokenCount)
        XCTAssertGreaterThan(NSMaxRange(denseTokens.last!.range), WorkspaceFileSyntax.maximumUTF16Count - 20)
        XCTAssertTrue(denseTokens.allSatisfy { NSMaxRange($0.range) <= WorkspaceFileSyntax.maximumUTF16Count })
        XCTAssertLessThan(Date().timeIntervalSince(started), 5, "The tokenizer must make bounded forward progress")
    }

    func testLineRangesHandleCRLFLoneCRUnicodeAndTrailingEmptyLine() {
        let index = WorkspaceFileLineIndex(text: "😀\r\né\rZ\n")
        XCTAssertEqual(index.starts, [0, 4, 6, 8])
        XCTAssertEqual(index.lineCount, 4)
        XCTAssertEqual(index.range(for: 1), NSRange(location: 0, length: 2))
        XCTAssertEqual(index.range(for: 2), NSRange(location: 4, length: 1))
        XCTAssertEqual(index.range(for: 3), NSRange(location: 6, length: 1))
        XCTAssertEqual(index.range(for: 4), NSRange(location: 8, length: 0))
        XCTAssertEqual(index.range(for: Int.min), index.range(for: 1))
        XCTAssertEqual(index.range(for: Int.max), index.range(for: 4))
        for offset in 0...3 { XCTAssertEqual(index.line(atUTF16Offset: offset), 1) }
        XCTAssertEqual(index.line(atUTF16Offset: 4), 2)
        XCTAssertEqual(index.line(atUTF16Offset: 5), 2)
        XCTAssertEqual(index.line(atUTF16Offset: 6), 3)
        XCTAssertEqual(index.line(atUTF16Offset: 8), 4)
        XCTAssertEqual(index.line(atUTF16Offset: Int.min), 1)
        XCTAssertEqual(index.line(atUTF16Offset: Int.max), 4)
    }

    func testEmptyAndSingleLineFilesHaveOneLine() {
        let empty = WorkspaceFileLineIndex(text: "")
        XCTAssertEqual(empty.lineCount, 1)
        XCTAssertEqual(empty.range(for: 1), NSRange(location: 0, length: 0))
        XCTAssertEqual(empty.line(atUTF16Offset: 0), 1)
        let single = WorkspaceFileLineIndex(text: "text")
        XCTAssertEqual(single.lineCount, 1)
        XCTAssertEqual(single.range(for: 99), NSRange(location: 0, length: 4))
        XCTAssertEqual(single.line(atUTF16Offset: 4), 1)
        let emptyLines = WorkspaceFileLineIndex(text: "\n\n")
        XCTAssertEqual(emptyLines.starts, [0, 1, 2])
        XCTAssertEqual(emptyLines.range(for: 2), NSRange(location: 1, length: 0))
    }

    private func lexemes(_ tokens: [WorkspaceFileToken], in text: String) -> [String] {
        let text = text as NSString
        return tokens.map { text.substring(with: $0.range) }
    }
}


extension WorkspaceFileSyntaxTests {
    func testTypesFunctionsAndMembersHaveDistinctBoundedTokens() {
        let text = "let item = Widget(); item.render(); let x = item.value // Widget()"
        let tokens = WorkspaceFileSyntax.tokens(in: text, language: .swift)
        XCTAssertEqual(lexemes(tokens.filter { $0.kind == .type }, in: text), ["Widget"])
        XCTAssertEqual(lexemes(tokens.filter { $0.kind == .function }, in: text), ["render"])
        XCTAssertEqual(lexemes(tokens.filter { $0.kind == .member }, in: text), ["value"])
        for pair in zip(tokens, tokens.dropFirst()) { XCTAssertLessThanOrEqual(NSMaxRange(pair.0.range), pair.1.range.location) }
    }

    func testProseAndConfigurationDoNotClassifyCodeIdentifiers() {
        for language in [WorkspaceFileLanguage.markdown, .yaml, .toml] {
            let tokens = WorkspaceFileSyntax.tokens(in: "Welcome Widget member.name call()", language: language)
            XCTAssertFalse(tokens.contains { [.type, .function, .member].contains($0.kind) })
        }
    }

    @MainActor func testDocumentTabsReuseIdentityKeepIndependentDocumentsAndClose() async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("tabs-\(UUID())", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        for name in ["One.swift", "Two.swift"] { try Data("struct Item {}\n".utf8).write(to: root.appendingPathComponent(name)) }
        let tabs = WorkspaceDocumentTabs()
        func request(_ path: String) -> WorkspaceFileOpenRequest { .init(path: path, line: nil, rootPath: root.path, threadKey: "fixture") }
        tabs.open(request("One.swift"))
        let firstID = try XCTUnwrap(tabs.selectedID)
        tabs.open(request("Two.swift"))
        for _ in 0..<100 where tabs.tabs.contains(where: { $0.document == nil }) { try await Task.sleep(for: .milliseconds(10)) }
        XCTAssertTrue(tabs.tabs.allSatisfy { $0.document != nil })
        try await Task.sleep(for: .milliseconds(100))
        try Data("struct Updated {}\n".utf8).write(to: root.appendingPathComponent("One.swift"))
        let selected = tabs.selectedID
        for _ in 0..<100 where tabs.tabs.first?.document?.text?.contains("Updated") != true { try await Task.sleep(for: .milliseconds(10)) }
        XCTAssertEqual(tabs.tabs.first?.document?.text, "struct Updated {}\n")
        try Data("struct Atomic {}\n".utf8).write(to: root.appendingPathComponent("One.swift"), options: .atomic)
        for _ in 0..<100 where tabs.tabs.first?.document?.text?.contains("Atomic") != true { try await Task.sleep(for: .milliseconds(10)) }
        XCTAssertEqual(tabs.tabs.first?.document?.text, "struct Atomic {}\n")
        XCTAssertEqual(tabs.tabs.count, 2); XCTAssertEqual(tabs.selectedID, selected)
        tabs.open(request("../Outside.swift"))
        XCTAssertEqual(tabs.tabs.count, 2)
        try FileManager.default.removeItem(at: root.appendingPathComponent("One.swift"))
        for _ in 0..<100 where tabs.tabs.first?.error == nil { try await Task.sleep(for: .milliseconds(10)) }
        XCTAssertNil(tabs.tabs.first?.document)
        XCTAssertNotNil(tabs.tabs.first?.error)
        tabs.close(firstID)
        XCTAssertEqual(tabs.tabs.count, 1)
        tabs.closeAll()
        XCTAssertTrue(tabs.tabs.isEmpty); XCTAssertNil(tabs.selectedID)
    }
    @MainActor func testUnrelatedDirectoryActivityDoesNotReloadUntouchedTabAndWriteReloadsOnce() async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("tab-refresh-\(UUID())", isDirectory: true)
        let sources = root.appendingPathComponent("Sources", isDirectory: true)
        try FileManager.default.createDirectory(at: sources, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let file = sources.appendingPathComponent("Watched.swift")
        try Data("struct Original {}\n".utf8).write(to: file)
        let reads = OSAllocatedUnfairLock(initialState: 0)
        let tabs = WorkspaceDocumentTabs { path, policy in
            reads.withLock { $0 += 1 }
            return try WorkspaceFileDocument.read(path: path, policy: policy)
        }
        defer { tabs.closeAll() }
        tabs.open(.init(path: "Sources/Watched.swift", line: nil, rootPath: root.path, threadKey: "fixture"))
        for _ in 0..<100 where tabs.tabs.first?.document == nil { try await Task.sleep(for: .milliseconds(10)) }
        let tab = try XCTUnwrap(tabs.tabs.first)
        XCTAssertNotNil(tab.document)
        let revision = tab.revision
        for index in 0..<30 {
            let unrelated = root.appendingPathComponent("build-\(index).log")
            try Data("build output".utf8).write(to: unrelated, options: .atomic)
            try FileManager.default.removeItem(at: unrelated)
            try await Task.sleep(for: .milliseconds(100))
        }
        try await Task.sleep(for: .milliseconds(400))
        XCTAssertEqual(reads.withLock { $0 }, 1, "Unrelated root events must only probe metadata")
        XCTAssertEqual(tab.revision, revision)
        try Data("struct Changed {}\n".utf8).write(to: file)
        for _ in 0..<100 where tab.document?.text != "struct Changed {}\n" { try await Task.sleep(for: .milliseconds(10)) }
        try await Task.sleep(for: .milliseconds(450))
        XCTAssertEqual(tab.document?.text, "struct Changed {}\n")
        XCTAssertEqual(reads.withLock { $0 }, 2, "One real write must read/tokenize exactly once")
    }

    @MainActor func testDocumentTabRecoversWhenContainingDirectoryIsRecreated() async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("tab-chain-\(UUID())", isDirectory: true)
        let sources = root.appendingPathComponent("Sources", isDirectory: true)
        try FileManager.default.createDirectory(at: sources, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let file = sources.appendingPathComponent("Watched.swift")
        try Data("struct Before {}\n".utf8).write(to: file)
        let tabs = WorkspaceDocumentTabs()
        defer { tabs.closeAll() }
        tabs.open(.init(path: "Sources/Watched.swift", line: nil, rootPath: root.path, threadKey: "fixture"))
        for _ in 0..<100 where tabs.tabs.first?.document == nil { try await Task.sleep(for: .milliseconds(10)) }
        XCTAssertNotNil(tabs.tabs.first?.document)
        try FileManager.default.removeItem(at: sources)
        for _ in 0..<100 where tabs.tabs.first?.error == nil { try await Task.sleep(for: .milliseconds(10)) }
        XCTAssertNotNil(tabs.tabs.first?.error)
        try FileManager.default.createDirectory(at: sources, withIntermediateDirectories: false)
        try Data("struct After {}\n".utf8).write(to: file)
        for _ in 0..<150 where tabs.tabs.first?.document?.text != "struct After {}\n" { try await Task.sleep(for: .milliseconds(10)) }
        XCTAssertEqual(tabs.tabs.first?.document?.text, "struct After {}\n")
        XCTAssertNil(tabs.tabs.first?.error)
    }

    @MainActor func testTabRetriesFileObserverWhenSameInodeReturnsAfterRegistrationRace() async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("tab-arm-\(UUID())", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let file = root.appendingPathComponent("Watched.swift"), parked = root.appendingPathComponent("Parked.swift")
        try Data("struct Original {}\n".utf8).write(to: file)
        let first = OSAllocatedUnfairLock(initialState: true)
        let tabs = WorkspaceDocumentTabs { path, policy in
            let document = try WorkspaceFileDocument.read(path: path, policy: policy)
            if first.withLock({ value in let wasFirst = value; value = false; return wasFirst }) {
                try FileManager.default.moveItem(at: file, to: parked)
            }
            return document
        }
        defer { tabs.closeAll() }
        tabs.open(.init(path: "Watched.swift", line: nil, rootPath: root.path, threadKey: "fixture"))
        for _ in 0..<100 where tabs.tabs.first?.document == nil { try await Task.sleep(for: .milliseconds(10)) }
        XCTAssertNotNil(tabs.tabs.first?.document)
        try FileManager.default.moveItem(at: parked, to: file)
        try await Task.sleep(for: .milliseconds(500))
        try Data("struct Changed {}\n".utf8).write(to: file)
        for _ in 0..<100 where tabs.tabs.first?.document?.text != "struct Changed {}\n" { try await Task.sleep(for: .milliseconds(10)) }
        XCTAssertEqual(tabs.tabs.first?.document?.text, "struct Changed {}\n")
    }

}
