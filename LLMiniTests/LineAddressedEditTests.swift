import Foundation
import MLXLMCommon
import XCTest

@testable import LLMini

final class ForgivingLineAnchorTests: XCTestCase {
    private func makeRoot() throws -> URL {
        let root = TestFixtureDirectory.root.appendingPathComponent("AnchorAssist-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        return root
    }

    @MainActor
    func testRun393ShiftedRangeIsTheRangeApprovedAndWritten() async throws {
        let root = try makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let excerpt = "    private func handleOperator(_ operator: CalcKey) {\n"
            + "        let currentDouble = getNumber()\n"
            + "\n        if !operatorPending {\n            pendingValue = currentDouble\n"
            + "            operatorPending = true\n        }\n\n        switch operator {\n"
        let source = String(repeating: "// earlier\n", count: 82) + excerpt + "// after\n// after2\n"
        let file = root.appendingPathComponent("Calculator.swift")
        try source.write(to: file, atomically: true, encoding: .utf8)
        var approvalTitle = ""
        var approvalDetail = ""
        let toolbox = AgentToolbox(root: root, requestApproval: { title, detail in
            approvalTitle = title
            approvalDetail = detail
            return true
        }, onEvent: { _, _, _, _ in })
        let result = try await toolbox.dispatch(name: "replace_file_lines", arguments: [
            "path": .string("Calculator.swift"), "start_line": .int(85), "end_line": .int(93),
            "expected_first_line": .string("    private func handleOperator(_ operator: CalcKey) {  \t"),
            "expected_last_line": .string("        switch operator {"),
            "new_text": .string("    private func handleOperator(_ op: CalcKey) {"),
        ])
        XCTAssertTrue(result.contains("OK: applied at lines 83–91 (you said 85–93)"), result)
        XCTAssertEqual(approvalTitle, "Replace lines 83-91 of Calculator.swift?")
        XCTAssertTrue(approvalDetail.contains("requested 85-93"), approvalDetail)
        XCTAssertTrue(approvalDetail.contains("private func handleOperator(_ operator: CalcKey)"), approvalDetail)
        XCTAssertEqual(try String(contentsOf: file, encoding: .utf8), source.replacingOccurrences(
            of: excerpt, with: "    private func handleOperator(_ op: CalcKey) {\n"
        ))
    }

    func testAmbiguousAnchorAndChangedSizeAreRefused() async throws {
        let root = try makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let file = root.appendingPathComponent("Calculator.swift")
        let source = "start\nbody\nend\nstart\nextra\nfinish\n"
        try source.write(to: file, atomically: true, encoding: .utf8)
        let toolbox = AgentToolbox(root: root, requestApproval: { _, _ in
            XCTFail("An ambiguous or differently sized range must not reach approval")
            return true
        }, onEvent: { _, _, _, _ in })
        let ambiguous = try await toolbox.dispatch(name: "replace_file_lines", arguments: [
            "path": .string("Calculator.swift"), "start_line": .int(2), "end_line": .int(2),
            "expected_first_line": .string("start"), "new_text": .string("changed"),
        ])
        XCTAssertTrue(ambiguous.hasPrefix("Error:"), ambiguous)
        let sizeChange = try await toolbox.dispatch(name: "replace_file_lines", arguments: [
            "path": .string("Calculator.swift"), "start_line": .int(3), "end_line": .int(5),
            "expected_first_line": .string("body"), "expected_last_line": .string("finish"),
            "new_text": .string("changed"),
        ])
        XCTAssertTrue(sizeChange.hasPrefix("Error:"), sizeChange)
        XCTAssertEqual(try String(contentsOf: file, encoding: .utf8), source)
    }

    func testCorrectionDoesNotTrimIndentationOrSearchBeyondFiveLines() {
        let source = "    private func handleOperator(_ operator: CalcKey) {\n"
            + String(repeating: "body\n", count: 10)
        XCTAssertNil(AgentToolbox.correctedLineRange(
            text: source, startLine: 3, endLine: 3,
            expectedFirstLine: "private func handleOperator(_ operator: CalcKey) {", expectedLastLine: nil
        ))
        XCTAssertNil(AgentToolbox.correctedLineRange(
            text: source, startLine: 7, endLine: 7,
            expectedFirstLine: "    private func handleOperator(_ operator: CalcKey) {", expectedLastLine: nil
        ))
        XCTAssertNil(AgentToolbox.correctedLineRange(
            text: "head\n    }\nbody\n    }\nafter\n", startLine: 2, endLine: 3,
            expectedFirstLine: "head", expectedLastLine: "    }"
        ))
    }

    @MainActor
    func testCorrectedRangeStillRequiresApprovalAndStableContents() async throws {
        let root = try makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let file = root.appendingPathComponent("Calculator.swift")
        let source = "zero\nfirst\nlast\nafter\n"
        try source.write(to: file, atomically: true, encoding: .utf8)
        let arguments: [String: JSONValue] = [
            "path": .string("Calculator.swift"), "start_line": .int(1), "end_line": .int(2),
            "expected_first_line": .string("first"), "expected_last_line": .string("last"),
            "new_text": .string("changed"),
        ]
        let declined = AgentToolbox(root: root, requestApproval: { _, _ in false }, onEvent: { _, _, _, _ in })
        let denial = try await declined.dispatch(name: "replace_file_lines", arguments: arguments)
        XCTAssertEqual(denial, "The user declined the operation")
        XCTAssertEqual(try String(contentsOf: file, encoding: .utf8), source)
        let concurrent = AgentToolbox(root: root, requestApproval: { _, _ in
            try? "external change\n".write(to: file, atomically: true, encoding: .utf8)
            return true
        }, onEvent: { _, _, _, _ in })
        let conflict = try await concurrent.typedDispatch(name: "replace_file_lines", arguments: arguments)
        XCTAssertEqual(conflict.kind, .conflict)
        XCTAssertEqual(try String(contentsOf: file, encoding: .utf8), "external change\n")
    }

    @MainActor
    func testRepeatedAnchorMissesDoNotInjectToolCoaching() async throws {
        let root = try makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        for path in ["Calculator.swift", "Other.swift"] {
            try "actual\n".write(to: root.appendingPathComponent(path), atomically: true, encoding: .utf8)
        }
        var events: [String] = []
        let toolbox = AgentToolbox(root: root, requestApproval: { _, _ in true }, onEvent: { _, _, text, _ in
            events.append(text)
        })
        var arguments: [String: JSONValue] = [
            "path": .string("Calculator.swift"), "start_line": .int(1), "end_line": .int(1),
            "expected_first_line": .string("missing"), "new_text": .string("changed"),
        ]
        let first = try await toolbox.dispatch(name: "replace_file_lines", arguments: arguments)
        arguments["path"] = .string(WorkspacePathPolicy(rootURL: root).workspaceRoot.appendingPathComponent("Calculator.swift").path)
        let second = try await toolbox.dispatch(name: "replace_file_lines", arguments: arguments)
        XCTAssertFalse(first.contains("Tip:"), first)
        XCTAssertFalse(second.contains("Tip:"), second)
        XCTAssertFalse(events.contains(where: { $0.contains("Tip:") }))
        let nextRun = AgentToolbox(root: root, requestApproval: { _, _ in true }, onEvent: { _, _, _, _ in })
        let reset = try await nextRun.dispatch(name: "replace_file_lines", arguments: arguments)
        XCTAssertFalse(reset.contains("Tip:"), reset)
        arguments["path"] = .string("Other.swift")
        let other = try await toolbox.dispatch(name: "replace_file_lines", arguments: arguments)
        XCTAssertFalse(other.contains("Tip:"), other)
    }

}

final class LineAddressedReadTests: XCTestCase {
    func testQa28ContinuationReconstructsHugeUnicodeLinesAndCRLFWithoutRescan() throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("ReadCursor-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let original = Data((String(repeating: "a🙂e\u{301}", count: 8_192) + "\r\n"
            + String(repeating: "文", count: 8_192) + "\r\nlast-without-newline").utf8)
        let file = root.appendingPathComponent("long.txt"); try original.write(to: file)
        let policy = WorkspacePathPolicy(rootURL: root)
        var receipt: String?, output = Data(), previousSize = 0, pages = 0
        repeat {
            let page = try policy.readFileLines(at: "long.txt", startLine: 1, maximumLines: 2,
                maximumBytes: 1_027, maximumScanBytes: 1_031, continuation: receipt)
            XCTAssertLessThanOrEqual(page.data.count, 1_027)
            XCTAssertNotNil(String(data: page.data, encoding: .utf8))
            XCTAssertFalse(page.hasMore && page.data.last == 0x0D)
            XCTAssertGreaterThan(page.data.count, 0)
            output.append(page.data); pages += 1
            XCTAssertGreaterThan(output.count, previousSize); previousSize = output.count
            if receipt != nil { XCTAssertNotEqual(page.continuation, receipt) }
            receipt = page.continuation
            XCTAssertEqual(page.hasMore, receipt != nil)
        } while receipt != nil
        XCTAssertGreaterThan(pages, 40)
        XCTAssertEqual(output, original, "Every emitted byte, including scalar/CRLF boundaries and final suffix, is accessible exactly once")
    }

    func testQa28ContinuationRejectsSameSizeReplacementAndForgedColumns() throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("ReadCursorIdentity-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let file = root.appendingPathComponent("long.txt")
        try Data(repeating: 65, count: 8_192).write(to: file)
        let policy = WorkspacePathPolicy(rootURL: root)
        let page = try policy.readFileLines(at: "long.txt", startLine: 1, maximumLines: 1,
            maximumBytes: 1_024, maximumScanBytes: 2_048)
        let receipt = try XCTUnwrap(page.continuation)
        let pieces = receipt.split(separator: ".")
        var object = try XCTUnwrap(try JSONSerialization.jsonObject(with: XCTUnwrap(Data(base64Encoded: String(pieces[0])))) as? [String: Any])
        object["column"] = 1
        let forged = try JSONSerialization.data(withJSONObject: object).base64EncodedString() + "." + String(pieces[1])
        XCTAssertThrowsError(try policy.readFileLines(at: "long.txt", startLine: 1, maximumLines: 1,
            maximumBytes: 1_024, maximumScanBytes: 2_048, continuation: forged))
        try Data(repeating: 66, count: 8_192).write(to: file, options: .atomic)
        XCTAssertThrowsError(try policy.readFileLines(at: "long.txt", startLine: 1, maximumLines: 1,
            maximumBytes: 1_024, maximumScanBytes: 2_048, continuation: receipt))
    }

    @MainActor
    func testQa28ActualReadFileDispatchAdvertisesAndConsumesLongLineReceipt() async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("ReadCursorDispatch-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try Data((String(repeating: "a", count: 2_100) + "TAIL\nlast").utf8).write(to: root.appendingPathComponent("long.txt"))
        let toolbox = AgentToolbox(root: root, requestApproval: { _, _ in XCTFail("Read requires no write approval"); return false },
            onEvent: { _, _, _, _ in }, readPageByteBudget: 1_024)
        var arguments: [String: JSONValue] = ["path": .string("long.txt")]
        var pages: [String] = []
        for _ in 0..<4 {
            let page = try await toolbox.dispatch(name: "read_file", arguments: arguments)
            XCTAssertFalse(page.hasPrefix("Error:"), page); pages.append(page)
            guard let start = page.range(of: "continuation=\""), let end = page[start.upperBound...].firstIndex(of: "\"") else { break }
            XCTAssertFalse(page.contains("start_line 2"), "A partial line cannot skip its remaining suffix")
            arguments["continuation"] = .string(String(page[start.upperBound..<end]))
        }
        XCTAssertEqual(pages.count, 3)
        XCTAssertTrue(pages.last?.contains("TAIL") == true)
        XCTAssertTrue(pages.last?.contains("last") == true)
        XCTAssertTrue(pages.last?.contains("[End of file]") == true)
    }

    @MainActor
    func testLineAlignedPageOffersOnlyStartLineAndStaysCompact() async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("ReadCursorAligned-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try Data("first\nsecond\nthird\n".utf8).write(to: root.appendingPathComponent("short.txt"))
        let toolbox = AgentToolbox(root: root, requestApproval: { _, _ in XCTFail("Read requires no write approval"); return false },
            onEvent: { _, _, _, _ in })
        let page = try await toolbox.dispatch(name: "read_file",
            arguments: ["path": .string("short.txt"), "line_count": .int(1)])
        XCTAssertTrue(page.hasSuffix("\n… (more available; file has 3 lines; call read_file with start_line 2)"), page)
        XCTAssertFalse(page.contains("continuation="), "A line boundary inside the scan window needs no receipt")
        XCTAssertLessThan(page.utf8.count, 128)
    }

    func testReceiptReachesALineBeyondTheStartLineScanWindow() throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("ReadCursorWindow-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        // Line 2 starts after the 1 KiB scan window used below.
        let first = String(repeating: "x", count: 1_500) + "\n"
        try Data((first + "beyond\n").utf8).write(to: root.appendingPathComponent("wide.txt"))
        let policy = WorkspacePathPolicy(rootURL: root)
        XCTAssertFalse(try policy.readFileLines(at: "wide.txt", startLine: 2, maximumLines: 1,
            maximumBytes: 1_024, maximumScanBytes: 1_024).reachedStartLine)
        let head = try policy.readFileLines(at: "wide.txt", startLine: 1, maximumLines: 1,
            maximumBytes: 1_024, maximumScanBytes: 1_024)
        let rest = try policy.readFileLines(at: "wide.txt", startLine: 1, maximumLines: 1,
            maximumBytes: 1_024, maximumScanBytes: 1_024, continuation: XCTUnwrap(head.continuation))
        XCTAssertEqual(rest.data.last, 0x0A)
        XCTAssertEqual(rest.nextOffset, Int64(first.utf8.count))
        let beyond = try policy.readFileLines(at: "wide.txt", startLine: 1, maximumLines: 1,
            maximumBytes: 1_024, maximumScanBytes: 1_024, continuation: XCTUnwrap(rest.continuation))
        XCTAssertEqual(beyond.startLine, 2)
        XCTAssertEqual(String(decoding: beyond.data, as: UTF8.self), "beyond\n")
        XCTAssertFalse(beyond.hasMore)
        XCTAssertNil(beyond.continuation)
    }

    @MainActor func testBuild293ExtremeReadRangesProduceBoundedEventsWithoutOverflow() async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("read-range-" + UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try "tiny\n".write(to: root.appendingPathComponent("tiny.txt"), atomically: true, encoding: .utf8)
        var summaries: [String] = []
        let toolbox = AgentToolbox(root: root, requestApproval: { _, _ in true }, onEvent: { _, summary, _, _ in summaries.append(summary) })
        for (start, count) in [(Int.max, 2), (1, Int.max), (Int.min, Int.min)] {
            _ = try await toolbox.typedDispatch(name: "read_file", arguments: ["path": .string("tiny.txt"),
                "start_line": .int(start), "line_count": .int(count)])
        }
        XCTAssertEqual(summaries.count, 3)
        XCTAssertEqual(summaries[0], "tiny.txt · lines \(Int.max)-\(Int.max)")
        XCTAssertTrue(summaries.allSatisfy { $0.utf8.count < 128 })
    }

    func testPageIsNumberedFromTheRequestedStartLine() {
        XCTAssertEqual(
            AgentToolbox.numberedPage("alpha\nbeta\ngamma", startingAt: 7),
            "7 | alpha\n8 | beta\n9 | gamma"
        )
    }

    func testNumbersAreRightAlignedAcrossAWidthChange() {
        let page = AgentToolbox.numberedPage("a\nb", startingAt: 9)
        XCTAssertEqual(page, " 9 | a\n10 | b")
    }

    func testTrailingNewlineDoesNotBecomeAnExtraNumberedLine() {
        XCTAssertEqual(
            AgentToolbox.numberedPage("only\n", startingAt: 1),
            "1 | only"
        )
    }

    func testEmptyLinesKeepTheirNumbers() {
        XCTAssertEqual(
            AgentToolbox.numberedPage("a\n\nb", startingAt: 1),
            "1 | a\n2 | \n3 | b"
        )
    }

    func testGutterRoundTrips() {
        let source = "  guard let value else { return }\n  return value"
        let page = AgentToolbox.numberedPage(source, startingAt: 40)
        XCTAssertEqual(AgentToolbox.strippingLineNumberGutter(page), source)
    }

    func testPlainTextIsNotTreatedAsAGutter() {
        XCTAssertNil(AgentToolbox.strippingLineNumberGutter("let a = 1\nlet b = 2"))
    }

    func testNonConsecutiveNumbersAreNotTreatedAsAGutter() {
        XCTAssertNil(AgentToolbox.strippingLineNumberGutter("1 | a\n3 | b"))
    }

    /// Stripping a single numbered line would silently retarget an edit at
    /// content that legitimately looks like `7 | value`.
    func testSingleNumberedLineIsLeftAlone() {
        XCTAssertNil(AgentToolbox.strippingLineNumberGutter("7 | value"))
    }

    func testLineRangesKeepTerminatorsAndHandleAMissingFinalNewline() {
        let text = "a\nb\nc"
        let ranges = AgentToolbox.lineRanges(in: text)
        XCTAssertEqual(ranges.count, 3)
        XCTAssertEqual(String(text[ranges[0]]), "a\n")
        XCTAssertEqual(String(text[ranges[2]]), "c")
    }

    func testLineBodyDropsCarriageReturns() {
        XCTAssertEqual(AgentToolbox.lineBody("value\r\n"), "value")
    }

    /// Swift clusters "\r\n" into a single Character, so a CRLF file used to
    /// scan as one enormous line and no anchor could ever match.
    func testCRLFFileSplitsIntoLines() {
        let text = "alpha\r\nbeta\r\ngamma"
        let ranges = AgentToolbox.lineRanges(in: text)
        XCTAssertEqual(ranges.count, 3)
        XCTAssertEqual(AgentToolbox.lineBody(text[ranges[1]]), "beta")
    }
}

final class ReplaceFileLinesTests: XCTestCase {
    private func makeRoot() throws -> URL {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("LineEdit-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(
            at: root,
            withIntermediateDirectories: true
        )
        return root
    }

    private func makeToolbox(
        root: URL,
        approves: Bool = true
    ) -> AgentToolbox {
        AgentToolbox(
            root: root,
            requestApproval: { _, _ in approves },
            onEvent: { _, _, _, _ in }
        )
    }

    private let source = """
    struct Board {
        var squares: [Piece?]

        func isEmpty(_ square: Square) -> Bool {
            self[square] == nil
        }
    }

    """

    private func write(_ text: String, to root: URL) throws {
        try Data(text.utf8).write(to: root.appendingPathComponent("Board.swift"))
    }

    private func read(_ root: URL) throws -> String {
        try String(
            contentsOf: root.appendingPathComponent("Board.swift"),
            encoding: .utf8
        )
    }

    func testOversizedReadAndListRequestsAreCappedInsteadOfRefused() async throws {
        let root = try makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        try write(source, to: root)
        let toolbox = makeToolbox(root: root)

        let read = try await toolbox.dispatch(
            name: "read_file",
            arguments: ["path": .string("Board.swift"), "line_count": .int(400)]
        )
        XCTAssertFalse(read.hasPrefix("Error"), read)
        XCTAssertTrue(read.contains("struct Board"), read)

        let list = try await toolbox.dispatch(name: "list_files", arguments: ["limit": .int(500)])
        XCTAssertFalse(list.hasPrefix("Error"), list)
        XCTAssertTrue(list.contains("Board.swift"), list)
    }

    func testUniqueNearbyAnchorCorrectsTheLineNumber() async throws {
        let root = try makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        try write(source, to: root)

        let result = try await makeToolbox(root: root).dispatch(
            name: "replace_file_lines",
            arguments: [
                "path": .string("Board.swift"),
                "start_line": .int(2),
                "end_line": .int(2),
                "new_text": .string("    // moved"),
                "expected_first_line": .string("    func isEmpty(_ square: Square) -> Bool {"),
            ]
        )

        XCTAssertTrue(result.contains("OK: applied at lines 4–4 (you said 2–2)"), result)
        XCTAssertEqual(try read(root), source.replacingOccurrences(
            of: "    func isEmpty(_ square: Square) -> Bool {", with: "    // moved"
        ))
    }

    func testAnchorWithoutItsIndentationShowsTheExactLineToCopy() async throws {
        let root = try makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        try write(source, to: root)

        let result = try await makeToolbox(root: root).dispatch(
            name: "replace_file_lines",
            arguments: [
                "path": .string("Board.swift"),
                "start_line": .int(4),
                "end_line": .int(4),
                "new_text": .string("    func isEmpty(_ square: Square) -> Bool {"),
                "expected_first_line": .string("func isEmpty(_ square: Square) -> Bool {"),
            ]
        )

        XCTAssertTrue(result.contains("Line 4 has that text with different leading or trailing spaces"), result)
        XCTAssertTrue(result.contains("copy it exactly: \"    func isEmpty(_ square: Square) -> Bool {\""), result)
        XCTAssertEqual(try read(root), source)
    }

    func testReplacesExactlyTheAddressedRange() async throws {
        let root = try makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        try write(source, to: root)

        let result = try await makeToolbox(root: root).dispatch(
            name: "replace_file_lines",
            arguments: [
                "path": .string("Board.swift"),
                "start_line": .int(4),
                "end_line": .int(6),
                "new_text": .string("""
                    func isEmpty(_ square: Square) -> Bool {
                        self[square] == nil && !squares.isEmpty
                    }
                """),
                "expected_first_line": .string("    func isEmpty(_ square: Square) -> Bool {"),
                "expected_last_line": .string("    }"),
            ]
        )

        XCTAssertTrue(result.hasPrefix("OK:"), result)
        let updated = try read(root)
        XCTAssertTrue(updated.contains("&& !squares.isEmpty"))
        XCTAssertTrue(updated.hasPrefix("struct Board {\n    var squares: [Piece?]\n"))
        XCTAssertTrue(updated.hasSuffix("}\n"))
    }

    /// A missing anchor must still refuse rather than overwrite the address.
    func testMismatchedAnchorRefusesAndShowsTheRealLines() async throws {
        let root = try makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        try write(source, to: root)

        let result = try await makeToolbox(root: root).dispatch(
            name: "replace_file_lines",
            arguments: [
                "path": .string("Board.swift"),
                "start_line": .int(2),
                "end_line": .int(2),
                "new_text": .string("    var squares: [Piece?] = []"),
                "expected_first_line": .string("    func absent() {"),
            ]
        )

        XCTAssertTrue(result.hasPrefix("Error: expected_first_line does not match"), result)
        // The refusal has to carry what is actually there, or the model has to
        // start another read cycle to recover from it.
        XCTAssertTrue(result.contains("The file currently has:"), result)
        XCTAssertTrue(result.contains("2 | "), result)
        XCTAssertTrue(result.contains("var squares: [Piece?]"), result)
        XCTAssertEqual(try read(root), source)
    }

    func testAnchorMayCarryTheGutterItWasReadWith() async throws {
        let root = try makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        try write(source, to: root)

        let result = try await makeToolbox(root: root).dispatch(
            name: "replace_file_lines",
            arguments: [
                "path": .string("Board.swift"),
                "start_line": .int(2),
                "end_line": .int(2),
                "new_text": .string("    var squares: [Piece?] = []"),
                "expected_first_line": .string("2 |     var squares: [Piece?]"),
            ]
        )

        XCTAssertTrue(result.hasPrefix("OK:"), result)
        XCTAssertTrue(try read(root).contains("var squares: [Piece?] = []"))
    }

    func testMultiLineRangeAllowsMissingClosingAnchor() async throws {
        let root = try makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        try write(source, to: root)

        let result = try await makeToolbox(root: root).dispatch(
            name: "replace_file_lines",
            arguments: [
                "path": .string("Board.swift"),
                "start_line": .int(4),
                "end_line": .int(6),
                "new_text": .string("    // gone"),
                "expected_first_line": .string("    func isEmpty(_ square: Square) -> Bool {"),
            ]
        )

        XCTAssertTrue(result.hasPrefix("OK:"), result)
        XCTAssertTrue(try read(root).contains("// gone"))

    }

    func testExplicitWrongClosingAnchorReportsActualSingleLine() async throws {
        let root = try makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        try write("actual line\n", to: root)
        let result = try await makeToolbox(root: root).dispatch(name: "replace_file_lines", arguments: [
            "path": .string("Board.swift"), "start_line": .int(1), "end_line": .int(1),
            "new_text": .string("changed"), "expected_first_line": .string("actual line"),
            "expected_last_line": .string("wrong line")
        ])
        XCTAssertFalse(result.hasPrefix("OK:"), result)
        XCTAssertTrue(result.contains("actual line"), result)
        XCTAssertEqual(try read(root), "actual line\n")
    }

    func testEmptyNewTextDeletesTheRange() async throws {
        let root = try makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        try write(source, to: root)

        let result = try await makeToolbox(root: root).dispatch(
            name: "replace_file_lines",
            arguments: [
                "path": .string("Board.swift"),
                "start_line": .int(3),
                "end_line": .int(3),
                "new_text": .string(""),
                "expected_first_line": .string(""),
            ]
        )

        XCTAssertTrue(result.hasPrefix("OK:"), result)
        XCTAssertEqual(
            try read(root),
            """
            struct Board {
                var squares: [Piece?]
                func isEmpty(_ square: Square) -> Bool {
                    self[square] == nil
                }
            }

            """
        )
    }

    /// Dropping the terminator would join the following line onto the last
    /// replaced one — a structural change that is easy to miss in a diff.
    func testReplacementWithoutATrailingNewlineDoesNotJoinTheNextLine() async throws {
        let root = try makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        try write(source, to: root)

        _ = try await makeToolbox(root: root).dispatch(
            name: "replace_file_lines",
            arguments: [
                "path": .string("Board.swift"),
                "start_line": .int(1),
                "end_line": .int(1),
                "new_text": .string("public struct Board {"),
                "expected_first_line": .string("struct Board {"),
            ]
        )

        XCTAssertTrue(
            try read(root).hasPrefix("public struct Board {\n    var squares:")
        )
    }

    func testPastTheEndIsRefusedWithTheRealLineCount() async throws {
        let root = try makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        try write(source, to: root)

        let result = try await makeToolbox(root: root).dispatch(
            name: "replace_file_lines",
            arguments: [
                "path": .string("Board.swift"),
                "start_line": .int(1),
                "end_line": .int(99),
                "new_text": .string("x"),
                "expected_first_line": .string("struct Board {"),
                "expected_last_line": .string("}"),
            ]
        )

        XCTAssertTrue(result.contains("has 7 lines"), result)
        XCTAssertEqual(try read(root), source)
    }

    func testDeclinedApprovalWritesNothing() async throws {
        let root = try makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        try write(source, to: root)

        let result = try await makeToolbox(root: root, approves: false).dispatch(
            name: "replace_file_lines",
            arguments: [
                "path": .string("Board.swift"),
                "start_line": .int(1),
                "end_line": .int(1),
                "new_text": .string("public struct Board {"),
                "expected_first_line": .string("struct Board {"),
            ]
        )

        XCTAssertEqual(result, "The user declined the operation")
        XCTAssertEqual(try read(root), source)
    }

    func testAReadPageIsSufficientToBuildAnEdit() async throws {
        let root = try makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        try write(source, to: root)
        let toolbox = makeToolbox(root: root)

        let page = try await toolbox.dispatch(
            name: "read_file",
            arguments: ["path": .string("Board.swift")]
        )
        // Parse the gutter the way a model would.
        var bodies: [Int: String] = [:]
        for line in page.components(separatedBy: "\n") {
            guard let separator = line.range(of: AgentToolbox.lineNumberGutter),
                  let number = Int(
                      line[line.startIndex..<separator.lowerBound]
                          .trimmingCharacters(in: .whitespaces)
                  )
            else { continue }
            bodies[number] = String(line[separator.upperBound...])
        }
        XCTAssertEqual(bodies[1], "struct Board {")
        XCTAssertEqual(bodies[4], "    func isEmpty(_ square: Square) -> Bool {")

        let result = try await toolbox.dispatch(
            name: "replace_file_lines",
            arguments: [
                "path": .string("Board.swift"),
                "start_line": .int(4),
                "end_line": .int(6),
                "new_text": .string("    func isEmpty(_ s: Square) -> Bool { self[s] == nil }"),
                "expected_first_line": .string(bodies[4] ?? ""),
                "expected_last_line": .string(bodies[6] ?? ""),
            ]
        )

        XCTAssertTrue(result.hasPrefix("OK:"), result)
        XCTAssertTrue(try read(root).contains("func isEmpty(_ s: Square) -> Bool { self[s] == nil }"))
    }

    func testEditFileRequiresExactTextWithoutRemovingDisplayGutters() async throws {
        let root = try makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        try write(source, to: root)
        let toolbox = makeToolbox(root: root)

        let result = try await toolbox.dispatch(
            name: "edit_file",
            arguments: [
                "path": .string("Board.swift"),
                "old_string": .string("1 | struct Board {\n2 |     var squares: [Piece?]"),
                "new_string": .string("public struct Board {\n    var squares: [Piece?] = []"),
            ]
        )

        XCTAssertTrue(result.hasPrefix("Error:"), result)
        XCTAssertEqual(try read(root), source)
        XCTAssertFalse(try read(root).contains(" | "))
    }

    func testEditFileWithIdenticalOldAndNewTextWritesNothing() async throws {
        let root = try makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        try write(source, to: root)
        let toolbox = makeToolbox(root: root)
        let before = try read(root)

        let result = try await toolbox.dispatch(
            name: "edit_file",
            arguments: [
                "path": .string("Board.swift"),
                "old_string": .string("struct Board {"),
                "new_string": .string("struct Board {"),
            ]
        )

        XCTAssertTrue(result.hasPrefix("No change:"), result)
        XCTAssertEqual(try read(root), before)
    }
}

@MainActor
final class AgentFileNoChangeTests: XCTestCase {
    private let content = "the same content\n"

    private func makeRoot() throws -> URL {
        let root = TestFixtureDirectory.root.appendingPathComponent("NoChange-\(UUID())", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        return root
    }

    private func arguments(_ tool: String, path: String) -> [String: JSONValue] {
        tool == "write_file"
            ? ["path": .string(path), "content": .string(content)]
            : ["path": .string(path), "old_string": .string(content), "new_string": .string(content)]
    }

    func testIdenticalFileOperationsRequireEachApprovalAndPreserveIdentity() async throws {
        let root = try makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let file = root.appendingPathComponent("note.txt")
        try Data(content.utf8).write(to: file)
        try FileManager.default.setAttributes([.posixPermissions: 0o640], ofItemAtPath: file.path)
        let policy = WorkspacePathPolicy(rootURL: root)
        let before = try policy.readFile(at: "note.txt", maximumBytes: 1_024)
        var approvals = 0, checkpoints = 0
        var approve = true
        let toolbox = AgentToolbox(root: root, requestApproval: { _, _ in
            approvals += 1
            return approve
        }, onEvent: { _, _, _, _ in }, onFileCheckpoint: { _, _, _ in checkpoints += 1 })
        for _ in 0..<2 {
            for tool in ["write_file", "edit_file"] {
                let result = try await toolbox.typedDispatch(name: tool, arguments: arguments(tool, path: "note.txt"))
                XCTAssertEqual(result.kind, .succeeded)
                XCTAssertTrue(result.payload.hasPrefix("No change:"), result.payload)
            }
        }
        XCTAssertEqual(approvals, 4, "Ask mode must approve every invocation, including a no-op")
        approve = false
        for tool in ["write_file", "edit_file"] {
            let denied = try await toolbox.typedDispatch(name: tool, arguments: arguments(tool, path: "note.txt"))
            XCTAssertEqual(denied.kind, .declined)
        }
        XCTAssertEqual(approvals, 6)
        XCTAssertEqual(checkpoints, 0, "A no-op does not publish a file-mutation checkpoint")
        let after = try policy.readFile(at: "note.txt", maximumBytes: 1_024)
        XCTAssertEqual(after.data, before.data)
        XCTAssertTrue(after.identity.matchesContents(of: before.identity), "The inode and modification time must stay unchanged")
        XCTAssertEqual(try FileManager.default.attributesOfItem(atPath: file.path)[.posixPermissions] as? Int, 0o640)
    }

    func testIdenticalFileOperationsStillRejectWorkspaceEscapesAndSymlinks() async throws {
        let root = try makeRoot(), outside = try makeRoot()
        defer { for directory in [root, outside] { try? FileManager.default.removeItem(at: directory) } }
        let target = outside.appendingPathComponent("note.txt")
        try Data(content.utf8).write(to: target)
        try FileManager.default.createSymbolicLink(at: root.appendingPathComponent("link.txt"), withDestinationURL: target)
        let toolbox = AgentToolbox(root: root, requestApproval: { _, _ in
            XCTFail("Invalid workspace paths must not reach approval")
            return true
        }, onEvent: { _, _, _, _ in })
        for tool in ["write_file", "edit_file"] {
            for path in [target.path, "../note.txt", "link.txt"] {
                let result = try await toolbox.typedDispatch(name: tool, arguments: arguments(tool, path: path))
                XCTAssertNotEqual(result.kind, .succeeded, "\(tool): \(path)")
                XCTAssertFalse(result.payload.hasPrefix("No change:"))
            }
        }
        let missing = try await toolbox.typedDispatch(name: "edit_file", arguments: arguments("edit_file", path: "missing.txt"))
        XCTAssertNotEqual(missing.kind, .succeeded)
        XCTAssertEqual(try Data(contentsOf: target), Data(content.utf8))
    }

    func testIdenticalFileOperationsRevalidateChangesDuringApproval() async throws {
        let root = try makeRoot(), outside = try makeRoot()
        defer { for directory in [root, outside] { try? FileManager.default.removeItem(at: directory) } }
        let target = outside.appendingPathComponent("outside.txt")
        try Data(content.utf8).write(to: target)
        for tool in ["write_file", "edit_file"] {
            for substituteSymlink in [false, true] {
                let file = root.appendingPathComponent("\(tool)-\(substituteSymlink).txt")
                try Data(content.utf8).write(to: file)
                let toolbox = AgentToolbox(root: root, requestApproval: { _, _ in
                    do {
                        if substituteSymlink {
                            try FileManager.default.removeItem(at: file)
                            try FileManager.default.createSymbolicLink(at: file, withDestinationURL: target)
                        } else { try Data("owner changed it\n".utf8).write(to: file) }
                    } catch { XCTFail("Approval fixture failed: \(error)") }
                    return true
                }, onEvent: { _, _, _, _ in }, onFileCheckpoint: { _, _, _ in
                    XCTFail("A conflicting no-op must never checkpoint a mutation")
                })
                let result = try await toolbox.typedDispatch(name: tool, arguments: arguments(tool, path: file.lastPathComponent))
                XCTAssertNotEqual(result.kind, .succeeded)
                if !substituteSymlink {
                    XCTAssertEqual(result.kind, .conflict)
                    XCTAssertEqual(try Data(contentsOf: file), Data("owner changed it\n".utf8))
                }
            }
        }
        XCTAssertEqual(try Data(contentsOf: target), Data(content.utf8))
    }

    func testEditNoChangeComparisonUsesBytesRatherThanUnicodeEquivalence() async throws {
        let root = try makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let file = root.appendingPathComponent("unicode.txt")
        let decomposed = "e\u{301}"
        let composed = "\u{e9}"
        try Data(decomposed.utf8).write(to: file)
        let toolbox = AgentToolbox(root: root, requestApproval: { _, _ in true }, onEvent: { _, _, _, _ in })
        let result = try await toolbox.typedDispatch(name: "edit_file", arguments: [
            "path": .string("unicode.txt"), "old_string": .string(decomposed), "new_string": .string(composed),
        ])
        XCTAssertEqual(result.kind, .succeeded)
        XCTAssertFalse(result.payload.hasPrefix("No change:"))
        XCTAssertEqual(try Data(contentsOf: file), Data(composed.utf8))
    }
}

final class ShortenedObservationCoverageTests: XCTestCase {
    private func message(_ content: String) -> Chat.Message {
        .tool(content, id: UUID().uuidString)
    }

    func testUnchangedRenderIsNotReportedAsShortened() {
        let original = [Chat.Message.user("t"), message("full result")]
        XCTAssertFalse(
            MLXFullHistoryTranscriptPolicy.didShortenToolResults(
                original: original,
                rendered: original
            )
        )
    }



    /// The aggregate budget is a real resource bound and stays. What must not
    /// survive is the pairing of a deleted observation with a refusal to fetch
    /// it again — so the deletion has to be observable.


    /// The marker used to end with "do not re-fetch unchanged lines already
    /// returned this run" — an instruction the model could not obey once the
    /// content behind it was gone.
    func testTruncationMarkerInvitesARefetch() {
        let marker = MLXFullHistoryTranscriptPolicy.truncationMarker
        XCTAssertTrue(marker.contains("call the tool again"))
        XCTAssertFalse(marker.contains("do not re-fetch"))
    }

    func testCoverageIsDroppedSoARefusedRangeCanBeFetchedAgain() async {
        let coverage = RunReadCoverage()
        let call = ToolCall(
            function: .init(
                name: "read_file",
                arguments: ["path": .string("A.swift"), "line_count": .int(10)]
            ),
            id: UUID().uuidString
        )
        await coverage.record(result: "[A.swift · lines 1-10]\n1 | x")
        var covered = await coverage.isFullyCovered(call)
        XCTAssertTrue(covered)

        await coverage.invalidateEverything()
        covered = await coverage.isFullyCovered(call)
        XCTAssertFalse(covered, "a shortened render must reopen the range")
    }
}

final class AgentPatchMatchingTests: XCTestCase {
    func testExactMatchTakesPrecedenceOverWhitespaceFallback() {
        let text = "let value = 1\n    let value = 1\n"
        let ranges = AgentPatchMatcher.ranges(in: text, old: "let value = 1\n", tolerant: true)
        XCTAssertEqual(ranges.count, 2)
        XCTAssertEqual(AgentPatchMatcher.ranges(in: text, old: "    let value = 1", tolerant: true).count, 1)
    }

    func testTolerantMultilineMatchingAndDeletion() {
        let text = "before\n    let  value = 1\n\treturn value\nafter\n"
        let old = "let value = 1\nreturn value"
        let ranges = AgentPatchMatcher.ranges(in: text, old: old, tolerant: true)
        XCTAssertEqual(ranges.count, 1)
        var changed = text
        if let range = ranges.first { changed.replaceSubrange(range, with: "") }
        XCTAssertEqual(changed, "before\n\nafter\n")
        XCTAssertTrue(AgentPatchMatcher.ranges(in: text, old: old, tolerant: false).isEmpty)
    }

    func testTolerantCRLFMatchingPreservesAdjacentTerminators() throws {
        let text = "head\r\n    return  value\r\ntail\r\n"
        let range = try XCTUnwrap(AgentPatchMatcher.ranges(in: text, old: "return value", tolerant: true).first)
        XCTAssertEqual(String(text[range]), "    return  value")
        var updated = text
        updated.replaceSubrange(range, with: "    return next")
        XCTAssertEqual(updated, "head\r\n    return next\r\ntail\r\n")
        XCTAssertEqual(AgentPatchMatcher.ranges(in: text, old: "return value\r\n", tolerant: true).count, 1)
        XCTAssertTrue(AgentPatchMatcher.candidates(in: text, old: "return other", matches: []).contains("2 |     return  value"))
    }

    func testTolerantReplacementPreservesRelativeIndentation() {
        let old = "if ready {\n    act()\n}"
        let matched = "    if ready {\n        act()\n    }"
        XCTAssertEqual(AgentPatchMatcher.replacement("if ready {\n    finish()\n}", old: old, matched: matched),
            "    if ready {\n        finish()\n    }")
        XCTAssertEqual(AgentPatchMatcher.replacement("", old: old, matched: matched), "")
        XCTAssertEqual(AgentPatchMatcher.replacement("next", old: old, matched: old), "next")
    }

    func testTolerantAmbiguityAndClosestNumberedCandidates() {
        let text = "head\n  return  value\nother\n\treturn value\n"
        let matches = AgentPatchMatcher.ranges(in: text, old: "return\tvalue", tolerant: true)
        XCTAssertEqual(matches.count, 2)
        let hint = AgentPatchMatcher.candidates(in: text, old: "return value + 1", matches: [])
        XCTAssertTrue(hint.contains("2 |   return  value"))
        XCTAssertTrue(hint.contains("4 | \treturn value"))
        XCTAssertTrue(AgentPatchMatcher.ranges(in: text, old: "return value + 1", tolerant: true).isEmpty)
        XCTAssertTrue(AgentPatchMatcher.ranges(in: text, old: "", tolerant: true).isEmpty)
    }

    @MainActor
    func testPatchDispatchReplaceAllAndAmbiguityWithoutWriting() async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("Patch-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let file = root.appendingPathComponent("value.txt")
        try "one\none\n".write(to: file, atomically: true, encoding: .utf8)
        var approvals = 0
        let toolbox = AgentToolbox(root: root, requestApproval: { _, _ in approvals += 1; return true }, onEvent: { _, _, _, _ in })
        var args: [String: JSONValue] = ["path": .string("value.txt"), "old_string": .string("one"), "new_string": .string("two")]
        let refused = try await toolbox.dispatch(name: "patch", arguments: args)
        XCTAssertTrue(refused.contains("ambiguous"), refused)
        XCTAssertTrue(refused.contains("1 | one"), refused)
        XCTAssertEqual(approvals, 0)
        XCTAssertEqual(try String(contentsOf: file, encoding: .utf8), "one\none\n")
        args["replace_all"] = .bool(true)
        let result = try await toolbox.dispatch(name: "patch", arguments: args)
        XCTAssertTrue(result.hasPrefix("OK:"), result)
        XCTAssertEqual(approvals, 1)
        XCTAssertEqual(try String(contentsOf: file, encoding: .utf8), "two\ntwo\n")
    }

    @MainActor
    func testPatchRetainsBoundarySymlinkAndConcurrentChangeProtection() async throws {
        let parent = TestFixtureDirectory.root.appendingPathComponent("PatchBoundary-\(UUID().uuidString)")
        let root = parent.appendingPathComponent("workspace")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: parent) }
        let outside = parent.appendingPathComponent("outside.txt")
        try "old".write(to: outside, atomically: true, encoding: .utf8)
        try FileManager.default.createSymbolicLink(at: root.appendingPathComponent("link.txt"), withDestinationURL: outside)
        let file = root.appendingPathComponent("inside.txt")
        try "old".write(to: file, atomically: true, encoding: .utf8)
        var approvals = 0
        let toolbox = AgentToolbox(root: root, requestApproval: { _, _ in
            approvals += 1
            try? "owner edit".write(to: file, atomically: true, encoding: .utf8)
            return true
        }, onEvent: { _, _, _, _ in })
        for path in ["../outside.txt", "link.txt"] {
            _ = try? await toolbox.dispatch(name: "patch", arguments: ["path": .string(path), "old_string": .string("old"), "new_string": .string("new")])
        }
        XCTAssertEqual(approvals, 0)
        XCTAssertEqual(try String(contentsOf: outside, encoding: .utf8), "old")
        let conflict = try await toolbox.dispatch(name: "patch", arguments: ["path": .string("inside.txt"), "old_string": .string("old"), "new_string": .string("new")])
        XCTAssertTrue(conflict.contains("Conflict"), conflict)
        XCTAssertEqual(try String(contentsOf: file, encoding: .utf8), "owner edit")
    }
}

extension LineAddressedReadTests {
    @MainActor
    func testP1BLargeLineNumbersKeepEveryByteAndContinuationInsideResultBudget() async throws {
        let root = try p1bRoot(); defer { try? FileManager.default.removeItem(at: root) }
        let prefix = Data(repeating: 10, count: 20_000_000)
        let rows = String(repeating: "row-content-0123456789\n", count: 2_000) + "TAIL"
        try (prefix + Data(rows.utf8)).write(to: root.appendingPathComponent("numbered.txt"))
        let toolbox = AgentToolbox(root: root, requestApproval: { _, _ in false }, onEvent: { _, _, _, _ in })
        let seeking = try await toolbox.dispatch(name: "read_file", arguments: ["path": .string("numbered.txt"), "start_line": .int(20_000_001)])
        var receipt = try p1bReceipt(seeking), offset = prefix.count, line = 20_000_001
        // A page without line_count holds AgentToolbox.defaultReadLineCount lines (spec 6.6: 200).
        for _ in 0..<(2_000 / AgentToolbox.defaultReadLineCount + 10) {
            let outcome = try await toolbox.typedDispatch(name: "read_file", arguments: ["path": .string("numbered.txt"), "continuation": .string(receipt)])
            XCTAssertEqual(outcome.kind, .succeeded)
            XCTAssertLessThanOrEqual(outcome.payload.utf8.count, AgentToolbox.maxToolOutputBytes)
            let finished = outcome.payload.contains("[End of file]")
            let next: Int
            if finished { next = prefix.count + rows.utf8.count }
            else {
                receipt = try p1bReceipt(outcome.payload)
                let object = try XCTUnwrap(try JSONSerialization.jsonObject(with: XCTUnwrap(Data(base64Encoded: String(receipt.split(separator: ".")[0])))) as? [String: Any])
                next = try XCTUnwrap(object["offset"] as? Int)
            }
            let bytes = Data(rows.utf8).subdata(in: (offset - prefix.count)..<(next - prefix.count))
            let text = try XCTUnwrap(String(data: bytes, encoding: .utf8))
            XCTAssertTrue(outcome.payload.contains(AgentToolbox.numberedPage(text, startingAt: line)))
            XCTAssertGreaterThan(next, offset)
            line += bytes.filter { $0 == 10 }.count; offset = next
            if finished { XCTAssertTrue(outcome.payload.contains("TAIL")); return }
        }
        XCTFail("Pagination did not reach the suffix")
    }

    private func p1bRoot() throws -> URL {
        let root = TestFixtureDirectory.root.appendingPathComponent("p1b-read-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        return root
    }
    private func p1bReceipt(_ page: String) throws -> String {
        let start = try XCTUnwrap(page.range(of: "continuation=\""))
        let end = try XCTUnwrap(page[start.upperBound...].firstIndex(of: "\""))
        return String(page[start.upperBound..<end])
    }

    @MainActor
    func testP1BActualReadBeyondOldScanWindowResumesAfterFreshProcessKey() async throws {
        let root = try p1bRoot(); defer { try? FileManager.default.removeItem(at: root) }
        let prefix = String(repeating: "🙂e\u{301}", count: 2_500_000) + "\r\n"
        XCTAssertGreaterThan(prefix.utf8.count, AgentToolbox.maxReadScanBytes)
        try Data((prefix + "TARGET 文🙂\r\nlast suffix").utf8).write(to: root.appendingPathComponent("large.txt"))
        let toolbox = AgentToolbox(root: root, requestApproval: { _, _ in XCTFail("Reads require no approval"); return false }, onEvent: { _, _, _, _ in })
        let first = try await toolbox.dispatch(name: "read_file", arguments: ["path": .string("large.txt"), "start_line": .int(2), "line_count": .int(1)])
        XCTAssertFalse(first.hasPrefix("Error:"), first)
        XCTAssertTrue(first.contains("seeking line 2"))
        let saved = try JSONEncoder().encode(p1bReceipt(first))
        // Persisted result bytes, new toolbox and a completely unrelated process
        // key take the actual app read route used by Resume.
        let resumed = AgentToolbox(root: root, requestApproval: { _, _ in false }, onEvent: { _, _, _, _ in })
        let second = try await BoundedFileReader.$cursorSession.withValue(.init()) {
            try await resumed.dispatch(name: "read_file", arguments: ["path": .string("large.txt"),
                "continuation": .string(try JSONDecoder().decode(String.self, from: saved)), "line_count": .int(1)])
        }
        XCTAssertNotNil(Data(second.utf8).range(of: Data("2 | TARGET 文🙂\r".utf8)), second)
        let final = try await resumed.dispatch(name: "read_file", arguments: ["path": .string("large.txt"), "continuation": .string(p1bReceipt(second))])
        XCTAssertTrue(final.contains("3 | last suffix"), final)
        XCTAssertTrue(final.contains("[End of file]"))
    }

    @MainActor
    func testP1BActualReadResumedFragmentsRetainUnicodeCRLFAndNormalEditRoute() async throws {
        let root = try p1bRoot(); defer { try? FileManager.default.removeItem(at: root) }
        let source = String(repeating: "文🙂e\u{301}", count: 300) + "\r\nold anchor\r\nSUFFIX"
        let file = root.appendingPathComponent("source.txt"); try Data(source.utf8).write(to: file)
        let toolbox = AgentToolbox(root: root, requestApproval: { _, _ in true }, onEvent: { _, _, _, _ in }, readPageByteBudget: 1_024)
        var args: [String: JSONValue] = ["path": .string("source.txt")]
        var previous: Int64 = 0, pages = 0
        repeat {
            let page = try await toolbox.dispatch(name: "read_file", arguments: args)
            XCTAssertFalse(page.hasPrefix("Error:"), page)
            pages += 1
            if page.contains("[End of file]") { XCTAssertTrue(page.contains("SUFFIX")); break }
            let receipt = try p1bReceipt(page)
            let object = try XCTUnwrap(try JSONSerialization.jsonObject(with: XCTUnwrap(Data(base64Encoded: String(receipt.split(separator: ".")[0])))) as? [String: Any])
            let offset = try XCTUnwrap(object["offset"] as? Int64)
            XCTAssertGreaterThan(offset, previous)
            XCTAssertNotNil(String(data: Data(source.utf8).subdata(in: Int(previous)..<Int(offset)), encoding: .utf8))
            previous = offset
            args["continuation"] = .string(receipt)
        } while pages < 10
        XCTAssertGreaterThan(pages, 2)
        let changed = try await toolbox.dispatch(name: "replace_file_lines", arguments: ["path": .string("source.txt"),
            "start_line": .int(2), "end_line": .int(2), "expected_first_line": .string("old anchor"), "new_text": .string("new anchor\r\n")])
        XCTAssertTrue(changed.hasPrefix("OK:"), changed)
        XCTAssertEqual(try Data(contentsOf: file), Data(source.replacingOccurrences(of: "old anchor", with: "new anchor").utf8))
    }

    @MainActor
    func testP1BRestartReceiptsRejectForgedPositionsAndChangedFilesThroughDispatch() async throws {
        let root = try p1bRoot(); defer { try? FileManager.default.removeItem(at: root) }
        let file = root.appendingPathComponent("source.txt")
        try Data((String(repeating: "🙂", count: 500) + "\r\n").utf8).write(to: file)
        let toolbox = AgentToolbox(root: root, requestApproval: { _, _ in false }, onEvent: { _, _, _, _ in }, readPageByteBudget: 1_024)
        let page = try await toolbox.typedDispatch(name: "read_file", arguments: ["path": .string("source.txt")])
        let receipt = try p1bReceipt(page.payload); let pieces = receipt.split(separator: ".")
        var object = try XCTUnwrap(try JSONSerialization.jsonObject(with: XCTUnwrap(Data(base64Encoded: String(pieces[0])))) as? [String: Any])
        object["column"] = 999
        let forged = try JSONSerialization.data(withJSONObject: object).base64EncodedString() + "." + pieces[1]
        let result = try await BoundedFileReader.$cursorSession.withValue(.init()) {
            try await toolbox.typedDispatch(name: "read_file", arguments: ["path": .string("source.txt"), "continuation": .string(forged)])
        }
        XCTAssertEqual(result.kind, .failed, result.payload)
        try Data("changed".utf8).write(to: file)
        let changed = try await toolbox.typedDispatch(name: "read_file", arguments: ["path": .string("source.txt"), "continuation": .string(receipt)])
        XCTAssertEqual(changed.kind, .failed, changed.payload)
    }
}
