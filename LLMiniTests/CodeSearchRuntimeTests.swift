import Foundation
import XCTest
@testable import LLMini

final class CodeSearchRuntimeTests: XCTestCase {
    private var roots: [URL] = []

    override func tearDown() {
        for root in roots {
            try? FileManager.default.removeItem(at: root)
        }
        roots.removeAll()
        super.tearDown()
    }

    func testProductionLimitsExpandUsefulEvidenceWithoutRemovingBounds() {
        let limits = CodeSearchRuntime.Limits.production
        XCTAssertEqual(limits.maximumQueryBytes, 1_024)
        XCTAssertEqual(limits.maximumMatches, 200)
        XCTAssertEqual(limits.maximumPreviewBytes, 512)
        XCTAssertEqual(limits.maximumOutputBytes, AgentToolbox.maxListOutputBytes)
        XCTAssertGreaterThan(limits.timeoutSeconds, 0)
    }

    func testFindsSymbolInUnknownNestedFileAndGroupsLineResult() throws {
        let root = try makeRoot()
        try write("struct AppRoot {}\n", at: "App.swift", root: root)
        try write(
            "enum HiddenDepth {\n    static let needleSymbol = 42\n}\n",
            at: "Sources/Deep/Feature.swift",
            root: root
        )

        let output = try runtime(root: root).search(
            query: #"needleSymbol\s*=\s*42"#,
            path: nil,
            glob: "*.swift"
        )

        XCTAssertTrue(output.contains("Sources/Deep/Feature.swift"), output)
        XCTAssertTrue(output.contains("Line 2:     static let needleSymbol = 42"), output)
        XCTAssertFalse(output.contains("AppRoot"), output)
    }

    func testSearchLineMatchesReadFileLineAfterRemovingItsGutter() async throws {
        let root = try makeRoot()
        let sourceLine = "        let exactAnchor = value + 1"
        // CRLF is deliberate: read/search/edit must agree on the exact line
        // body even though Swift clusters CRLF into one Character.
        try write("struct Example {\r\n\(sourceLine)\r\n}\r\n", at: "Example.swift", root: root)

        let searchOutput = try runtime(root: root).search(
            query: "exactAnchor",
            path: "Example.swift",
            glob: nil
        )
        let searchLine = try XCTUnwrap(
            searchOutput.split(separator: "\n", omittingEmptySubsequences: false)
                .map(String.init)
                .first { $0.contains("Line 2:") }
        )
        let searchSource = try XCTUnwrap(
            searchLine.range(of: "Line 2: ")
        ).upperBound
        let exactSearchSource = String(searchLine[searchSource...])

        let toolbox = AgentToolbox(
            root: root,
            requestApproval: { _, _ in false },
            onEvent: { _, _, _, _ in }
        )
        let readOutput = try await toolbox.dispatch(
            name: "read_file",
            arguments: [
                "path": .string("Example.swift"),
                "start_line": .int(2),
                "line_count": .int(1),
            ]
        )
        let numberedReadLine = try XCTUnwrap(
            AgentToolbox.lineRanges(in: readOutput)
                .map { AgentToolbox.lineBody(readOutput[$0]) }
                .first { $0.contains(AgentToolbox.lineNumberGutter) }
        )
        let gutter = try XCTUnwrap(
            numberedReadLine.range(of: AgentToolbox.lineNumberGutter)
        )
        let exactReadSource = String(numberedReadLine[gutter.upperBound...])

        XCTAssertEqual(exactSearchSource, exactReadSource)
        XCTAssertEqual(exactSearchSource, sourceLine)
    }

    func testFilePathSearchesOnlyThatFileAndBraceGlobIsPositive() throws {
        let root = try makeRoot()
        try write("targetValue\n", at: "one.swift", root: root)
        try write("targetValue\n", at: "two.md", root: root)

        let fileOutput = try runtime(root: root).search(
            query: "targetValue",
            path: "one.swift",
            glob: nil
        )
        XCTAssertTrue(fileOutput.contains("one.swift"), fileOutput)
        XCTAssertFalse(fileOutput.contains("two.md"), fileOutput)

        let globOutput = try runtime(root: root).search(
            query: "targetValue",
            path: nil,
            glob: "*.{swift,md}"
        )
        XCTAssertTrue(globOutput.contains("one.swift"), globOutput)
        XCTAssertTrue(globOutput.contains("two.md"), globOutput)
    }

    func testInvalidEmptyAndLongQueriesAreTypedInvalidArguments() throws {
        let root = try makeRoot()
        let search = runtime(root: root)

        for query in ["", "(", String(repeating: "a", count: 1_025)] {
            XCTAssertThrowsError(
                try search.search(query: query, path: nil, glob: nil)
            ) { error in
                guard case .invalidArguments = error as? AgentRuntime.ToolError else {
                    return XCTFail("Expected typed invalidArguments, got \(error)")
                }
            }
        }
    }

    @MainActor
    func testUnknownArgumentFailsClosedAndPermissionIsReadOnly() async throws {
        let root = try makeRoot()
        let toolbox = AgentToolbox(
            root: root,
            requestApproval: { _, _ in
                XCTFail("search must never request approval")
                return false
            },
            onEvent: { _, _, _, _ in }
        )
        let runtime = try AgentToolRouter(agent: toolbox).makeUnifiedRuntime()
        let permission = await runtime.permission(for: "search")
        XCTAssertEqual(permission, .readOnly)

        let result = await runtime.execute(
            .init(
                name: "search",
                arguments: [
                    "query": .string("needle"),
                    "unknown": .bool(true),
                ]
            ),
            context: .init(taskID: UUID(), workspaceRoot: root)
        )
        guard case .invalidArguments = result.error else {
            return XCTFail("Expected closed-schema invalidArguments")
        }
    }

    func testUnsafeAndEscapingPathsFailThroughWorkspacePolicy() throws {
        let root = try makeRoot()
        let outside = try makeRoot()
        try write("needle\n", at: "secret.swift", root: outside)
        try FileManager.default.createSymbolicLink(
            at: root.appendingPathComponent("escape.swift"),
            withDestinationURL: outside.appendingPathComponent("secret.swift")
        )
        let search = runtime(root: root)

        XCTAssertThrowsError(
            try search.search(query: "needle", path: "../secret.swift", glob: nil)
        ) { error in
            XCTAssertTrue(error is WorkspacePathPolicyError, "\(error)")
        }
        XCTAssertThrowsError(
            try search.search(query: "needle", path: "/tmp/secret.swift", glob: nil)
        ) { error in
            XCTAssertTrue(error is WorkspacePathPolicyError, "\(error)")
        }
        XCTAssertThrowsError(
            try search.search(query: "needle", path: "escape.swift", glob: nil)
        ) { error in
            XCTAssertTrue(error is WorkspacePathPolicyError, "\(error)")
        }
    }

    func testHiddenFilesAreSkippedWithoutMakingTraversalIncomplete() throws {
        let root = try makeRoot()
        try write("needle\n", at: ".hidden.swift", root: root)
        try write("ordinary\n", at: "visible.swift", root: root)

        let output = try runtime(root: root).search(
            query: "needle",
            path: nil,
            glob: "*.swift"
        )

        XCTAssertEqual(output, "No matches found")
    }

    func testBinaryAndOversizedFilesAreSkippedHonestly() throws {
        let root = try makeRoot()
        try Data([0x6E, 0x65, 0x65, 0x64, 0x6C, 0x65, 0x00]).write(
            to: root.appendingPathComponent("binary.swift")
        )
        try write("prefix-prefix-needle", at: "large.swift", root: root)
        let search = runtime(
            root: root,
            limits: limits(maximumFileBytes: 8)
        )

        let output = try search.search(query: "needle", path: nil, glob: "*.swift")

        XCTAssertTrue(output.contains("Search incomplete"), output)
        XCTAssertTrue(output.contains("binary/non-UTF-8"), output)
        XCTAssertTrue(output.contains("oversized"), output)
        XCTAssertFalse(output.contains("No matches found"), output)
    }

    func testBinarySkipIsReportedAlongsideCompleteTextSearch() throws {
        let root = try makeRoot()
        try Data([0x00, 0x01]).write(to: root.appendingPathComponent("binary.dat"))
        try write("ordinary\n", at: "visible.swift", root: root)

        let output = try runtime(root: root).search(
            query: "needle",
            path: nil,
            glob: nil
        )

        XCTAssertTrue(output.hasPrefix("No matches found"), output)
        XCTAssertTrue(output.contains("skipped 1 binary/non-UTF-8"), output)
        XCTAssertFalse(output.contains("Search incomplete"), output)
    }

    func testFileScanLimitWritesTruncatedFooter() throws {
        let root = try makeRoot()
        try write("ordinary\n", at: "a.swift", root: root)
        try write("ordinary\n", at: "b.swift", root: root)

        let output = try runtime(
            root: root,
            limits: limits(maximumFiles: 1)
        ).search(query: "needle", path: nil, glob: nil)

        assertIncomplete(output, reason: "file scan limit")
    }

    func testDirectoryDepthLimitNamesTheCauseAndRecovery() throws {
        let root = try makeRoot()
        try write("needle\n", at: "Nested/Deep.swift", root: root)

        let output = try runtime(
            root: root,
            limits: limits(maximumDepth: 0)
        ).search(query: "needle", path: nil, glob: nil)

        assertIncomplete(output, reason: "directory depth limit")
        XCTAssertTrue(output.contains("search that deeper subdirectory"), output)
    }

    func testTotalByteLimitWritesTruncatedFooter() throws {
        let root = try makeRoot()
        try write("ordinary\n", at: "a.swift", root: root)

        let output = try runtime(
            root: root,
            limits: limits(maximumTotalBytes: 4)
        ).search(query: "needle", path: nil, glob: nil)

        assertIncomplete(output, reason: "byte limit")
    }

    func testMatchLimitWritesTruncatedFooter() throws {
        let root = try makeRoot()
        try write("needle needle\n", at: "a.swift", root: root)

        let output = try runtime(
            root: root,
            limits: limits(maximumMatches: 1)
        ).search(query: "needle", path: nil, glob: nil)

        assertIncomplete(output, reason: "match limit")
        XCTAssertEqual(output.components(separatedBy: "Line 1:").count - 1, 1)
    }

    func testOutputLimitWritesItsOwnTruncatedFooterAndStaysBounded() throws {
        let root = try makeRoot()
        try write(
            "needle " + String(repeating: "x", count: 300) + "\n",
            at: "AReallyLongDirectoryName/AReallyLongSourceFileName.swift",
            root: root
        )
        let maximumOutputBytes = 190

        let output = try runtime(
            root: root,
            limits: limits(maximumOutputBytes: maximumOutputBytes)
        ).search(query: "needle", path: nil, glob: nil)

        assertIncomplete(output, reason: "output limit")
        XCTAssertLessThanOrEqual(output.utf8.count, maximumOutputBytes)
        XCTAssertLessThan(output.utf8.count, AgentToolbox.maxToolOutputBytes)
    }

    func testTruncatedPrefixNeverProducesNoMatchesFound() throws {
        let root = try makeRoot()
        try write("prefix-prefix-needle\n", at: "large.swift", root: root)

        let output = try runtime(
            root: root,
            limits: limits(maximumFileBytes: 6)
        ).search(query: "needle", path: "large.swift", glob: nil)

        assertIncomplete(output, reason: "oversized")
        XCTAssertFalse(output.contains("No matches found"), output)
    }

    func testInvalidNegativeAndCommaListGlobsAreRejected() throws {
        let root = try makeRoot()
        let search = runtime(root: root)

        for glob in ["!*.swift", "*.swift,*.md", "*.{swift}"] {
            XCTAssertThrowsError(
                try search.search(query: "needle", path: nil, glob: glob)
            ) { error in
                guard case .invalidArguments = error as? AgentRuntime.ToolError else {
                    return XCTFail("Expected typed invalidArguments, got \(error)")
                }
            }
        }
    }

    private func assertIncomplete(
        _ output: String,
        reason: String,
        file: StaticString = #filePath,
        line: UInt = #line
    ) {
        XCTAssertTrue(output.contains("Search incomplete"), output, file: file, line: line)
        XCTAssertTrue(output.contains(reason), output, file: file, line: line)
        XCTAssertTrue(output.contains("Narrow path/glob"), output, file: file, line: line)
        XCTAssertTrue(output.contains("read_file"), output, file: file, line: line)
        XCTAssertFalse(output.contains("No matches found"), output, file: file, line: line)
    }

    private func makeRoot() throws -> URL {
        let root = TestFixtureDirectory.root.appendingPathComponent(
            "CodeSearchRuntimeTests-\(UUID().uuidString)",
            isDirectory: true
        )
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        roots.append(root)
        return root
    }

    private func write(_ text: String, at path: String, root: URL) throws {
        let url = root.appendingPathComponent(path)
        try FileManager.default.createDirectory(
            at: url.deletingLastPathComponent(),
            withIntermediateDirectories: true
        )
        try Data(text.utf8).write(to: url)
    }

    private func runtime(
        root: URL,
        limits: CodeSearchRuntime.Limits = .production
    ) -> CodeSearchRuntime {
        CodeSearchRuntime(policy: WorkspacePathPolicy(rootURL: root), limits: limits)
    }

    private func limits(
        maximumFiles: Int = 400,
        maximumDepth: Int = 64,
        maximumTotalBytes: Int = 2 * 1_024 * 1_024,
        maximumFileBytes: Int = 1 * 1_024 * 1_024,
        maximumMatches: Int = 200,
        maximumOutputBytes: Int = AgentToolbox.maxListOutputBytes
    ) -> CodeSearchRuntime.Limits {
        .init(
            maximumQueryBytes: 1_024,
            maximumFiles: maximumFiles,
            maximumDepth: maximumDepth,
            maximumTotalBytes: maximumTotalBytes,
            maximumFileBytes: maximumFileBytes,
            maximumMatches: maximumMatches,
            maximumPreviewBytes: 512,
            maximumOutputBytes: maximumOutputBytes,
            timeoutSeconds: 29
        )
    }
}
