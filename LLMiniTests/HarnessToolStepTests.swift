import Darwin
import Foundation
import MLXLMCommon
import XCTest
@testable import LLMini

/// Harness step 6, the tool level (spec 7.1, 7.4–7.6; N35): clearer
/// `edit_file` errors, the Swift syntax check after edits, `read_files`, the
/// SDK reference and its facts under compiler errors, the terminal's guard for
/// the project folder, and the environment note in the system prompt.
final class HarnessToolStepTests: XCTestCase {
    override class func setUp() {
        super.setUp()
        TestProcessRegistry.shared.install()
    }

    private var workspace: URL!

    override func setUpWithError() throws {
        workspace = TestFixtureDirectory.root
            .appendingPathComponent("HarnessStep6-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: workspace, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: workspace)
    }

    private var policy: WorkspacePathPolicy { WorkspacePathPolicy(rootURL: workspace) }

    private func write(_ relativePath: String, _ contents: String) throws {
        let url = workspace.appendingPathComponent(relativePath)
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try contents.write(to: url, atomically: true, encoding: .utf8)
    }

    private func read(_ relativePath: String) throws -> String {
        try String(contentsOf: workspace.appendingPathComponent(relativePath), encoding: .utf8)
    }

    private func exists(_ relativePath: String) -> Bool {
        FileManager.default.fileExists(atPath: workspace.appendingPathComponent(relativePath).path)
    }

    private static let calculator = (1...20).map { "    let value\($0) = \($0)" }.joined(separator: "\n") + "\n"

    // MARK: - 1. edit_file errors (spec 7.5)

    @MainActor
    func testOldStringNotFoundShowsTheNearestFragmentAndItsFirstDifference() async throws {
        try write("Calc.swift", Self.calculator)
        var approvals = 0
        let toolbox = AgentToolbox(root: workspace, requestApproval: { _, _ in approvals += 1; return true },
                                   onEvent: { _, _, _, _ in })
        let old = "    let value8 = 8\n    let value9 = 9\n    let value10 = 100\n    let value11 = 11\n"
        let result = try await toolbox.typedDispatch(name: "edit_file", arguments: [
            "path": .string("Calc.swift"), "old_string": .string(old), "new_string": .string("    let total = 0\n"),
        ])
        XCTAssertEqual(result.kind, .failed)
        XCTAssertEqual(result.error, .oldStringNotFound)
        XCTAssertTrue(result.payload.hasPrefix("Error: old_string not found in Calc.swift\n"), result.payload)
        XCTAssertTrue(result.payload.contains("Nearest fragment, lines 8–11 (3 of 4 old_string lines match):"), result.payload)
        for line in [" 7 |     let value7 = 7", " 8 |     let value8 = 8", "10 |     let value10 = 10", "12 |     let value12 = 12"] {
            XCTAssertTrue(result.payload.contains(line), line + "\n" + result.payload)
        }
        XCTAssertTrue(result.payload.contains(
            #"First difference: old_string line 3 "    let value10 = 100" differs from file line 10 "    let value10 = 10"."#),
            result.payload)
        XCTAssertFalse(result.payload.contains("Closest candidate lines"), result.payload)
        XCTAssertEqual(AgentToolbox.runtimeError(toolName: "edit_file", output: result.payload), .oldStringNotFound)
        XCTAssertEqual(approvals, 0)
        XCTAssertEqual(try read("Calc.swift"), Self.calculator)
    }

    func testANearestFragmentNamesALineThatDiffersOnlyInWhitespaceOrIsMissing() {
        let text = "func f() {\n\tlet a = 1\n    let b = 2\n    return a + b\n}\n"
        let tabs = AgentPatchMatcher.nearestFragment(in: text, old: "func f() {\n    let a = 1\n", minimumShare: 0.6)
        XCTAssertEqual(tabs?.firstLine, 1)
        XCTAssertEqual(tabs?.difference,
            #"old_string line 2 and file line 2 differ only in spaces or tabs: the file has "\#tlet a = 1"."#)
        let extra = AgentPatchMatcher.nearestFragment(in: text, old: "func f() {\n    let b = 2\n    return a + b\n", minimumShare: 0.6)
        XCTAssertEqual(extra?.matchedLines, 3)
        XCTAssertEqual(extra?.difference, #"file line 2 "\#tlet a = 1" is not in old_string (it comes before old_string line 2)."#)
        XCTAssertNil(AgentPatchMatcher.nearestFragment(in: text, old: "struct S {\n    var x: Int\n    let b = 2\n", minimumShare: 0.6),
                     "One line of three is below 60%")
    }

    func testTheFirstLineMayLeaveOutItsIndentationAndTheLastMayEndEarly() {
        // GLM-4.7-Flash, chat 106: old_string began after the line's two
        // leading spaces, which a substring match allows; the real difference
        // was further down.
        let text = "struct S {\n  public func input() {\n    if ready {\n      go()\n    } else2;\n  }\n}\n"
        let old = "public func input() {\n    if ready {\n      go()\n    } else;\n  }\n"
        let fragment = AgentPatchMatcher.nearestFragment(in: text, old: old, minimumShare: 0.6)
        XCTAssertEqual(fragment?.difference,
            #"old_string line 4 "    } else;" differs from file line 5 "    } else2;"."#)
        // Without a final line break the last line may stop inside its file line.
        let open = "public func input() {\n    if ready {\n      go()\n    } els"
        let prefix = AgentPatchMatcher.nearestFragment(in: text.replacingOccurrences(of: "go()", with: "stop()"), old: open, minimumShare: 0.6)
        XCTAssertEqual(prefix?.difference, #"old_string line 3 "      go()" differs from file line 4 "      stop()"."#)
    }

    @MainActor
    func testWithoutANearFragmentTheClosestLinesStay() async throws {
        try write("Calc.swift", Self.calculator)
        let toolbox = AgentToolbox(root: workspace, requestApproval: { _, _ in true }, onEvent: { _, _, _, _ in })
        let result = try await toolbox.dispatch(name: "edit_file", arguments: [
            "path": .string("Calc.swift"), "old_string": .string("struct Missing {\n    var value3: Int\n}\n"),
            "new_string": .string("x"),
        ])
        XCTAssertTrue(result.contains("Closest candidate lines:"), result)
        XCTAssertFalse(result.contains("Nearest fragment"), result)
    }

    @MainActor
    func testAnEditWhoseReplacementIsAlreadyThereIsReportedAsAlreadyApplied() async throws {
        try write("Calc.swift", Self.calculator.replacingOccurrences(of: "let value5 = 5", with: "let value5 = 50"))
        var approvals = 0, checkpoints = 0
        let toolbox = AgentToolbox(root: workspace, requestApproval: { _, _ in approvals += 1; return true },
                                   onEvent: { _, _, _, _ in }, onFileCheckpoint: { _, _, _ in checkpoints += 1 })
        let result = try await toolbox.typedDispatch(name: "edit_file", arguments: [
            "path": .string("Calc.swift"), "old_string": .string("    let value5 = 5\n"),
            "new_string": .string("    let value5 = 50\n"),
        ])
        XCTAssertEqual(result.kind, .succeeded, result.payload)
        XCTAssertTrue(result.payload.hasPrefix(
            "No change: edit already applied. old_string is not in Calc.swift, but new_string already is, at line 5. Nothing was written."),
            result.payload)
        XCTAssertTrue(result.payload.contains("5 |     let value5 = 50"), result.payload)
        XCTAssertEqual(approvals, 0)
        XCTAssertEqual(checkpoints, 0)
    }

    @MainActor
    func testADeletionOrAHalfMadeEditIsNotCalledApplied() async throws {
        let text = "            Text(display)\n            Button(\"C\") { clear() }\n"
        try write("View.swift", text)
        let toolbox = AgentToolbox(root: workspace, requestApproval: { _, _ in true }, onEvent: { _, _, _, _ in })
        // Removing the button with one word of old_string wrong: what survives
        // the deletion is new_string, and it was always there.
        let deletion = try await toolbox.typedDispatch(name: "edit_file", arguments: [
            "path": .string("View.swift"),
            "old_string": .string("            Text(display)\n            Button(\"C\") { reset() }\n"),
            "new_string": .string("            Text(display)\n"),
        ])
        XCTAssertEqual(deletion.kind, .failed, deletion.payload)
        XCTAssertEqual(deletion.error, .oldStringNotFound)
        XCTAssertTrue(deletion.payload.contains("new_string is already at line 1: if this edit was made before, nothing is left to do."),
                      deletion.payload)
        XCTAssertTrue(deletion.payload.contains(#"2 |             Button("C") { clear() }"#), "the line that stayed is shown\n" + deletion.payload)
        XCTAssertEqual(try read("View.swift"), text, "the button is still there")
        // Half made: new_string is there, and a line old_string has but
        // new_string does not stands right next to it.
        try write("Half.swift", "header\nvalue = 2\nfooter\n")
        let half = try await toolbox.typedDispatch(name: "edit_file", arguments: [
            "path": .string("Half.swift"), "old_string": .string("header\nvalue = 1\n"), "new_string": .string("value = 2\n"),
        ])
        XCTAssertEqual(half.kind, .failed, half.payload)
        XCTAssertTrue(half.payload.contains("new_string is already at line 2"), half.payload)
    }

    @MainActor
    func testAReplacementFoundSeveralTimesIsNotClaimedAsApplied() async throws {
        try write("Calc.swift", "let a = 2\nlet b = 1\nlet a = 2\n")
        let toolbox = AgentToolbox(root: workspace, requestApproval: { _, _ in true }, onEvent: { _, _, _, _ in })
        let result = try await toolbox.typedDispatch(name: "edit_file", arguments: [
            "path": .string("Calc.swift"), "old_string": .string("let a = 1"), "new_string": .string("let a = 2"),
        ])
        XCTAssertEqual(result.kind, .failed)
        XCTAssertTrue(result.payload.contains(
            "new_string is already in the file 2 times, at lines 1 and 3: if this edit was made before, nothing is left to do."),
            result.payload)
    }

    @MainActor
    func testAnAmbiguousOldStringListsTheLineOfEveryMatch() async throws {
        try write("Calc.swift", "x = 1\nreset()\ny = 2\nreset()\nz = 3\nreset()\n")
        var approvals = 0
        let toolbox = AgentToolbox(root: workspace, requestApproval: { _, _ in approvals += 1; return true },
                                   onEvent: { _, _, _, _ in })
        let result = try await toolbox.typedDispatch(name: "edit_file", arguments: [
            "path": .string("Calc.swift"), "old_string": .string("reset()"), "new_string": .string("clear()"),
        ])
        XCTAssertEqual(result.kind, .failed)
        XCTAssertTrue(result.payload.hasPrefix(
            "Error: old_string is ambiguous (3 matches, at lines 2, 4 and 6); include more exact context in Calc.swift"),
            result.payload)
        XCTAssertEqual(result.error, .invalidArguments("old_string is ambiguous (3 matches, at lines 2, 4 and 6); include more exact context"))
        XCTAssertEqual(approvals, 0)
        XCTAssertEqual(AgentPatchMatcher.listed(Array(1...45), maximum: 40), (1...40).map(String.init).joined(separator: ", ") + " and 5 more")
    }

    // MARK: - 2. Swift syntax check after an edit (spec 7.4)

    private actor LintRunner {
        private(set) var sources: [String] = []
        private(set) var arguments: [[String]] = []
        /// An error on every line that holds BROKEN, as swiftc would name it;
        /// REGEX stands for a `/regex/` literal, an error only without Swift 6's flag.
        func run(_ request: SwiftSyntaxCheckService.Request) -> String {
            let text = String(decoding: request.source, as: UTF8.self)
            sources.append(text)
            arguments.append(request.arguments)
            let regexMode = request.arguments.contains("-enable-bare-slash-regex")
            return text.components(separatedBy: "\n").enumerated().compactMap { index, line in
                line.contains("BROKEN") || (line.contains("REGEX") && !regexMode)
                    ? "\(request.relativePath):\(index + 1):5: error: expected expression" : nil
            }.joined(separator: "\n")
        }
    }

    private func lint(_ runner: LintRunner) -> SwiftSyntaxCheckService {
        SwiftSyntaxCheckService(run: { await runner.run($0) }, swiftCompiler: URL(fileURLWithPath: "/fixture/swiftc"),
                                pythonInterpreter: nil, mode: .swiftEditLint)
    }

    @MainActor
    func testAnEditThatBreaksSwiftSyntaxIsRefusedBeforeItIsAskedOrWritten() async throws {
        try write("Sources/Calc.swift", Self.calculator)
        let runner = LintRunner()
        var approvals = 0, checkpoints = 0
        let toolbox = AgentToolbox(root: workspace, requestApproval: { _, _ in approvals += 1; return true },
                                   onEvent: { _, _, _, _ in }, onFileCheckpoint: { _, _, _ in checkpoints += 1 },
                                   syntaxCheck: lint(runner))
        let result = try await toolbox.typedDispatch(name: "edit_file", arguments: [
            "path": .string("Sources/Calc.swift"), "old_string": .string("    let value10 = 10\n"),
            "new_string": .string("    let value10 = BROKEN\n"),
        ])
        XCTAssertEqual(result.kind, .failed)
        XCTAssertEqual(result.error, .invalidArguments(SwiftSyntaxCheckService.refusalReason))
        let text = result.payload
        XCTAssertTrue(text.hasPrefix("Error: the edit was not applied: it adds a Swift syntax error to Sources/Calc.swift, which the file does not have now. The file is unchanged.\n"), text)
        XCTAssertTrue(text.contains("Sources/Calc.swift:10:5: error: expected expression"), text)
        XCTAssertTrue(text.contains("With the edit, lines 7–13 would be:"), text)
        XCTAssertTrue(text.contains("10 |     let value10 = BROKEN"), text)
        XCTAssertTrue(text.contains("Now, lines 7–13 are:"), text)
        XCTAssertTrue(text.contains("10 |     let value10 = 10"), text)
        XCTAssertTrue(text.hasSuffix("Fix the edit and send it again."), text)
        XCTAssertEqual(approvals, 0, "A refused edit is never put to the user")
        XCTAssertEqual(checkpoints, 0)
        XCTAssertEqual(try read("Sources/Calc.swift"), Self.calculator)
        let sources = await runner.sources
        XCTAssertEqual(sources.count, 3, "the edit's result, the file as it is, the result in Swift 6's regex mode")
    }

    @MainActor
    func testAFileThatDoesNotParseGetsTheEditWithItsErrorsNamed() async throws {
        let broken = Self.calculator.replacingOccurrences(of: "let value3 = 3", with: "let value3 = BROKEN")
        try write("Calc.swift", broken)
        let toolbox = AgentToolbox(root: workspace, requestApproval: { _, _ in true }, onEvent: { _, _, _, _ in },
                                   syntaxCheck: lint(LintRunner()))
        let result = try await toolbox.typedDispatch(name: "edit_file", arguments: [
            "path": .string("Calc.swift"), "old_string": .string("let value15 = 15"), "new_string": .string("let value15 = 16"),
        ])
        XCTAssertEqual(result.kind, .succeeded, result.payload)
        XCTAssertTrue(result.payload.hasPrefix("OK: file Calc.swift updated"), result.payload)
        XCTAssertTrue(result.payload.contains("Syntax check failed (the file was saved): Calc.swift:3:5:"), result.payload)
        // An edit that adds an error of its own to a file that does not parse
        // is written too: an open brace can make a correct edit an error.
        let more = try await toolbox.typedDispatch(name: "edit_file", arguments: [
            "path": .string("Calc.swift"), "old_string": .string("let value16 = 16"), "new_string": .string("let value16 = BROKEN"),
        ])
        XCTAssertEqual(more.kind, .succeeded, more.payload)
        XCTAssertTrue(more.payload.contains("Calc.swift:16:5: expected expression"), more.payload)
        XCTAssertTrue(try read("Calc.swift").contains("let value16 = BROKEN"))
    }

    @MainActor
    func testAnEmptiedOrBlankFileIsWrittenLikeANewOne() async throws {
        let toolbox = AgentToolbox(root: workspace, requestApproval: { _, _ in true }, onEvent: { _, _, _, _ in },
                                   syntaxCheck: lint(LintRunner()))
        for (name, original) in [("Empty.swift", ""), ("Blank.swift", "\n  \n")] {
            try write(name, original)
            let content = (1...60).map { "let line\($0) = \($0)" }.joined(separator: "\n") + "\nlet tail = BROKEN\n"
            let result = try await toolbox.typedDispatch(name: "write_file", arguments: [
                "path": .string(name), "content": .string(content),
            ])
            XCTAssertEqual(result.kind, .succeeded, result.payload)
            XCTAssertTrue(result.payload.contains("Syntax check failed (the file was saved): \(name):61:5:"), result.payload)
            XCTAssertEqual(try read(name), content, "the generation is kept, never left empty")
        }
    }

    @MainActor
    func testABareSlashRegexIsNotRefusedAsASyntaxError() async throws {
        try write("Calc.swift", Self.calculator)
        let runner = LintRunner()
        let toolbox = AgentToolbox(root: workspace, requestApproval: { _, _ in true }, onEvent: { _, _, _, _ in },
                                   syntaxCheck: lint(runner))
        let result = try await toolbox.typedDispatch(name: "edit_file", arguments: [
            "path": .string("Calc.swift"), "old_string": .string("let value4 = 4"),
            "new_string": .string("let value4 = REGEX"),
        ])
        XCTAssertEqual(result.kind, .succeeded, result.payload)
        XCTAssertFalse(result.payload.contains("Syntax"), result.payload)
        let arguments = await runner.arguments
        XCTAssertTrue(arguments.contains { $0.contains("-enable-bare-slash-regex") }, "\(arguments)")
    }

    @MainActor
    func testWriteFileThatBreaksAnExistingSwiftFileIsRefusedAndANewFileIsKeptWithItsError() async throws {
        try write("Short.swift", "let a = 1\n")
        let toolbox = AgentToolbox(root: workspace, requestApproval: { _, _ in true }, onEvent: { _, _, _, _ in },
                                   syntaxCheck: lint(LintRunner()))
        let overwrite = try await toolbox.typedDispatch(name: "write_file", arguments: [
            "path": .string("Short.swift"), "content": .string("let a = BROKEN\n"),
        ])
        XCTAssertEqual(overwrite.kind, .failed)
        XCTAssertTrue(overwrite.payload.contains("Short.swift:1:5: error: expected expression"), overwrite.payload)
        XCTAssertTrue(overwrite.payload.contains("Now, lines 1–2 are:\n1 | let a = 1"), overwrite.payload)
        XCTAssertEqual(try read("Short.swift"), "let a = 1\n")
        // A new file is kept: writing it again whole would cost its whole generation.
        let created = try await toolbox.typedDispatch(name: "write_file", arguments: [
            "path": .string("New.swift"), "content": .string("let b = 2\nlet c = BROKEN\n"),
        ])
        XCTAssertEqual(created.kind, .succeeded, created.payload)
        XCTAssertTrue(created.payload.hasPrefix("OK: wrote 25 bytes to New.swift\nSyntax check failed (the file was saved): New.swift:2:5: expected expression"),
                      created.payload)
        XCTAssertTrue(exists("New.swift"))
        var strict = AgentHarnessConfiguration.Tools()
        strict.syntaxLint.rollsBackNewFiles = true
        let strictToolbox = AgentToolbox(root: workspace, requestApproval: { _, _ in true }, onEvent: { _, _, _, _ in },
                                         syntaxCheck: lint(LintRunner()), tools: strict)
        let refused = try await strictToolbox.typedDispatch(name: "write_file", arguments: [
            "path": .string("Other.swift"), "content": .string("let c = BROKEN\n"),
        ])
        XCTAssertEqual(refused.kind, .failed)
        XCTAssertTrue(refused.payload.hasPrefix("Error: the edit was not applied: it adds a Swift syntax error to Other.swift. The file is unchanged."),
                      refused.payload)
        XCTAssertFalse(exists("Other.swift"))
    }

    @MainActor
    func testAMissingOrStoppedParserLetsTheEditStandAndSaysNothing() async throws {
        try write("Calc.swift", Self.calculator)
        let missing = SwiftSyntaxCheckService(run: { _ in XCTFail("no parser, no run"); return "" },
                                              swiftCompiler: nil, pythonInterpreter: nil, mode: .swiftEditLint)
        let stopped = SwiftSyntaxCheckService(run: { _ in throw CancellationError() },
                                              swiftCompiler: URL(fileURLWithPath: "/fixture/swiftc"), pythonInterpreter: nil,
                                              mode: .swiftEditLint)
        for (index, service) in [missing, stopped].enumerated() {
            let toolbox = AgentToolbox(root: workspace, requestApproval: { _, _ in true }, onEvent: { _, _, _, _ in },
                                       syntaxCheck: service)
            let result = try await toolbox.typedDispatch(name: "edit_file", arguments: [
                "path": .string("Calc.swift"), "old_string": .string("let value\(index + 1) = \(index + 1)\n"),
                "new_string": .string("let value\(index + 1) = BROKEN\n"),
            ])
            XCTAssertEqual(result.kind, .succeeded, result.payload)
            XCTAssertFalse(result.payload.contains("Syntax"), result.payload)
            XCTAssertFalse(result.payload.contains("not applied"), result.payload)
        }
        var off = AgentHarnessConfiguration.Tools()
        off.syntaxLint.enabled = false
        let runner = LintRunner()
        let disabled = AgentToolbox(policy: policy, projectMemoryEnabled: true, requestApproval: { _, _ in true },
                                    onEvent: { _, _, _, _ in }, syntaxCheck: lint(runner), tools: off)
        let result = try await disabled.typedDispatch(name: "edit_file", arguments: [
            "path": .string("Calc.swift"), "old_string": .string("let value5 = 5"), "new_string": .string("let value5 = BROKEN"),
        ])
        XCTAssertEqual(result.kind, .succeeded, result.payload)
        let sources = await runner.sources
        XCTAssertTrue(sources.isEmpty, "the configuration turns the check off")
    }

    /// The Agent's toolbox checks Swift edits by default with the installed
    /// swiftc (the toolchain xcode-select names, which the terminal uses).
    func testTheAgentToolboxRefusesARealSyntaxBreakAndKeepsJSONUnchecked() async throws {
        guard await SwiftSyntaxCheckService.swiftEditLint.executable(for: .swift) != nil else {
            throw XCTSkip("No Swift compiler installed")
        }
        let source = "struct Calculator {\n    func add(_ a: Int, _ b: Int) -> Int {\n        a + b\n    }\n}\n"
        try write("Sources/Calculator.swift", source)
        let toolbox = AgentToolbox(policy: policy, projectMemoryEnabled: true, requestApproval: { _, _ in true },
                                   onEvent: { _, _, _, _ in })
        let started = ContinuousClock.now
        let broken = try await toolbox.typedDispatch(name: "edit_file", arguments: [
            "path": .string("Sources/Calculator.swift"), "old_string": .string("        a + b\n    }\n"),
            "new_string": .string("        a + b\n"),
        ])
        let elapsed = started.duration(to: .now)
        XCTAssertEqual(broken.kind, .failed, broken.payload)
        XCTAssertTrue(broken.payload.contains("Sources/Calculator.swift:"), broken.payload)
        XCTAssertTrue(broken.payload.contains("error: expected '}'"), broken.payload)
        XCTAssertEqual(try read("Sources/Calculator.swift"), source)
        XCTAssertLessThan(elapsed, .seconds(3))
        let fine = try await toolbox.typedDispatch(name: "edit_file", arguments: [
            "path": .string("Sources/Calculator.swift"), "old_string": .string("a + b"), "new_string": .string("b + a"),
        ])
        XCTAssertEqual(fine.kind, .succeeded, fine.payload)
        XCTAssertFalse(fine.payload.contains("Syntax"), fine.payload)
        // A Swift 6 package may use a bare `/regex/` literal.
        let regex = try await toolbox.typedDispatch(name: "edit_file", arguments: [
            "path": .string("Sources/Calculator.swift"), "old_string": .string("        b + a\n"),
            "new_string": .string("        guard \"1\".wholeMatch(of: /[0-9.]+/) != nil else { return 0 }\n        return b + a\n"),
        ])
        XCTAssertEqual(regex.kind, .succeeded, regex.payload)
        XCTAssertFalse(regex.payload.contains("Syntax"), regex.payload)
        let json = try await toolbox.typedDispatch(name: "write_file", arguments: [
            "path": .string("broken.json"), "content": .string("{ broken"),
        ])
        XCTAssertEqual(json.payload, "OK: wrote 8 bytes to broken.json")
        print("STEP6_LINT_REAL_SWIFTC_SECONDS=\(elapsed)")
    }

    // MARK: - 3. read_files (spec 7.1)

    @MainActor
    func testReadFilesReadsEachFileAsReadFileDoes() async throws {
        try write("a.txt", "alpha\nbeta\n")
        try write("Sources/b.swift", "let b = 1\n")
        let toolbox = AgentToolbox(root: workspace, requestApproval: { _, _ in XCTFail("reads never ask"); return false },
                                   onEvent: { _, _, _, _ in })
        let single = try await toolbox.dispatch(name: "read_file", arguments: ["path": .string("a.txt")])
        let result = try await toolbox.typedDispatch(name: "read_files", arguments: [
            "paths": .array([.string("a.txt"), .string("Sources/b.swift"), .string("missing.txt"), .string("a.txt")]),
        ])
        XCTAssertEqual(result.kind, .succeeded, result.payload)
        let pages = result.payload.components(separatedBy: "\n\n")
        XCTAssertEqual(pages.count, 3, result.payload)
        XCTAssertEqual(pages[0], single, "the same page read_file gives")
        XCTAssertTrue(pages[1].hasPrefix("[Sources/b.swift · lines 1-1]\n1 | let b = 1"), pages[1])
        XCTAssertTrue(pages[2].hasPrefix("Error reading missing.txt"), pages[2])
        let failed = try await toolbox.typedDispatch(name: "read_files", arguments: ["paths": .array([.string("nope.txt")])])
        XCTAssertEqual(failed.kind, .failed)
        XCTAssertEqual(failed.error, .pathNotFound)
        let escape = try await toolbox.typedDispatch(name: "read_files", arguments: ["paths": .array([.string("../outside.txt")])])
        XCTAssertEqual(escape.kind, .failed, escape.payload)
        for arguments: [String: JSONValue] in [[:], ["paths": .string("a.txt")], ["paths": .array([])],
                                                ["paths": .array([.string("a.txt")]), "path": .string("a.txt")]] {
            let invalid = try await toolbox.typedDispatch(name: "read_files", arguments: arguments)
            XCTAssertEqual(invalid.kind, .failed, "\(arguments)")
        }
    }

    @MainActor
    func testReadFilesSharesOneBudgetAndNamesWhatItDidNotRead() async throws {
        let long = (1...400).map { "line \($0) " + String(repeating: "x", count: 40) }.joined(separator: "\n") + "\n"
        for name in ["one", "two", "three"] { try write("\(name).txt", long) }
        var limits = AgentHarnessConfiguration.Tools()
        limits.readFiles.maximumPaths = 2
        limits.readFiles.maximumTotalBytes = 8_000
        let toolbox = AgentToolbox(root: workspace, requestApproval: { _, _ in true }, onEvent: { _, _, _, _ in }, tools: limits)
        let result = try await toolbox.dispatch(name: "read_files", arguments: [
            "paths": .array([.string("one.txt"), .string("two.txt"), .string("three.txt")]),
        ])
        // The budget is the pages' content, as read_file's own page budget is;
        // line numbers and continuation receipts come on top.
        XCTAssertLessThanOrEqual(result.utf8.count, 8_000 * 11 / 10 + 200, "\(result.utf8.count)")
        XCTAssertTrue(result.contains("[one.txt · lines 1-"), result)
        XCTAssertTrue(result.contains("[two.txt · lines 1-"), result)
        XCTAssertEqual(result.components(separatedBy: "… (more available; ").count - 1, 2, "each page says where to go on\n" + result)
        XCTAssertTrue(result.hasSuffix("[Not read: three.txt. read_files reads up to 2 files per call; read these in another call.]"), result)
    }

    func testReadFilesIsOfferedNextToReadFileAndTheModelMayCallSeveralTools() throws {
        let names = AgentToolbox.toolSpecs.compactMap { ($0["function"] as? [String: any Sendable])?["name"] as? String }
        XCTAssertEqual(names.firstIndex(of: "read_files"), try XCTUnwrap(names.firstIndex(of: "read_file")) + 1)
        let root = workspace!
        let router = AgentToolRouter(agent: AgentToolbox(root: root, requestApproval: { _, _ in false }, onEvent: { _, _, _, _ in }))
        let definition = try XCTUnwrap(router.unifiedDefinitions.first { $0.name == "read_files" })
        XCTAssertEqual(definition.permission, .readOnly)
        XCTAssertEqual(definition.arguments["paths"]?.kind, .array)
        XCTAssertEqual(definition.arguments["paths"]?.isRequired, true)
        XCTAssertTrue(AgentStreamedWriteDetector.readOnlyTools.contains("read_files"))
        XCTAssertTrue(AgentRuntime.InterruptedToolCallPolicy.safelyRepeatableReadTools.contains("read_files"))
        let prompt = AgentSystemPromptPolicy.project(workspace: "/w", permission: "p")
        XCTAssertTrue(prompt.contains("read_files reads several files"), prompt)
        XCTAssertTrue(prompt.contains("You may call several tools in one response."), prompt)
    }

    // MARK: - 4. api_reference by the SDK (spec 7.6) and SDK facts under compiler errors (N35)

    private final class SDKFixture: LocalAPIReferenceSource, @unchecked Sendable {
        func location() -> LocalAPIReferenceLocation? {
            .init(identity: "step6-fixture", sdk: URL(fileURLWithPath: "/fixture.sdk"), toolchain: URL(fileURLWithPath: "/fixture.xctoolchain"))
        }
        func documents(at location: LocalAPIReferenceLocation) -> [LocalAPIReferenceDocument] {
            [.init(framework: "Foundation", filename: "arm64e-apple-macos.swiftinterface", text: """
            @available(macOS 10.10, iOS 8.0, watchOS 2.0, tvOS 9.0, *)
            extension Foundation::Decimal {
              public typealias RoundingMode = Foundation::NSDecimalNumber.Foundation::RoundingMode
              public static let pi: Foundation::Decimal
              @available(*, unavailable, message: "Decimal does not yet fully adopt FloatingPoint.")
              public mutating func formTruncatingRemainder(dividingBy other: Foundation::Decimal)
              public var nextUp: Foundation::Decimal {
                get
              }
              public func distance(to other: Foundation::Decimal) -> Foundation::Decimal
              public init(_ value: Swift::Double)
              public init(_ value: Swift::Int)
            }
            """),
             .init(framework: "Foundation", filename: "NSDecimal.h", text: """
            FOUNDATION_EXPORT void NSDecimalRound(NSDecimal *result, const NSDecimal *number, NSInteger scale, NSRoundingMode roundingMode);
            FOUNDATION_EXPORT NSCalculationError NSDecimalAdd(NSDecimal *result, const NSDecimal *leftOperand, const NSDecimal *rightOperand, NSRoundingMode roundingMode);
            """),
             .init(framework: "SwiftUI", filename: "arm64e-apple-macos.swiftinterface", text: """
            @available(iOS 13.0, macOS 10.15, *)
            public struct KeyEquivalent : Swift::Sendable {
              public static let upArrow: SwiftUI::KeyEquivalent
              public static let escape: SwiftUI::KeyEquivalent
              public static let delete: SwiftUI::KeyEquivalent
              public static let `return`: SwiftUI::KeyEquivalent
              public static let space: SwiftUI::KeyEquivalent
              public static let tab: SwiftUI::KeyEquivalent
              @available(anyAppleOS 27.0, *)
              public static let enterKey: SwiftUI::KeyEquivalent
              public var character: Swift::Character
              public static func == (a: SwiftUI::KeyEquivalent, b: SwiftUI::KeyEquivalent) -> Swift::Bool
            }
            @available(iOS 17.0, macOS 14.0, tvOS 17.0, *)
            @available(watchOS, unavailable)
            extension SwiftUICore.View {
              nonisolated public func onKeyPress(_ key: SwiftUI.KeyEquivalent, action: @escaping () -> SwiftUI.KeyPress.Result) -> some SwiftUICore.View
              nonisolated public func onKeyPress(phases: SwiftUI.KeyPress.Phases = [.down, .repeat], action: @escaping (SwiftUI.KeyPress) -> SwiftUI.KeyPress.Result) -> some SwiftUICore.View
              @_alwaysEmitIntoClient
              nonisolated public func onLongPressGesture(minimumDuration: Swift.Double = 0.5, perform action: @escaping () -> Swift.Void) -> some SwiftUICore.View
            }
            extension SwiftUI.KeyPress {
              public enum Result {
                public var hashValue: Swift::Int {
                  get
                }
              }
            }
            """),
             .init(framework: "Swift", filename: "arm64e-apple-macos.swiftinterface", text: """
            public enum Result<Success, Failure> where Failure : Swift::Error {
              case success(Success)
              public func get() throws -> Success
            }
            """),
             .init(framework: "AppKit", filename: "arm64e-apple-macos.swiftinterface", text: """
            extension AppKit::NSColor {
              @available(macOS, deprecated: 26.0)
              public static let quinaryLabel: AppKit::NSColor
            }
            """)]
        }
    }

    func testTheIndexReadsModuleSelectorsAndKeepsTheMacOSAvailabilityLines() throws {
        let declarations = SDKFixture().documents(at: try XCTUnwrap(SDKFixture().location())).flatMap(LocalAPIReference.parse)
        let distance = try XCTUnwrap(declarations.first { $0.symbol == "distance" })
        XCTAssertEqual(distance.owner, "Decimal")
        XCTAssertEqual(distance.declaration, "public func distance(to other: Decimal) -> Decimal")
        XCTAssertEqual(distance.attributes, ["@available(macOS 10.10, *)"])
        let round = try XCTUnwrap(declarations.first { $0.symbol == "NSDecimalRound" })
        XCTAssertTrue(round.declaration.hasPrefix("void NSDecimalRound(NSDecimal *result"), round.declaration)
        let press = try XCTUnwrap(declarations.first { $0.symbol == "onKeyPress" })
        XCTAssertEqual(press.attributes, ["@available(macOS 14.0, *)"], "watchOS-only rules say nothing on a Mac")
        XCTAssertEqual(LocalAPIReference.strippingModuleSelectors("Swift::Set<SwiftUI::KeyEquivalent> a::b c :: d"),
                       "Set<KeyEquivalent> b c :: d")
    }

    /// The queries Ornith-1.5-35B sent on 21 Nov, which all came back empty: AppKit's
    /// Objective-C classes and Package.swift's API are indexed now.
    func testAppKitClassesAndThePackageManifestAPIAreIndexed() throws {
        // The installed SDK and toolchain, as the tool reads them.
        let source = AppleSDKReferenceSource()
        guard let location = try source.location() else { throw XCTSkip("no installed macOS SDK") }
        let declarations = try source.documents(at: location).flatMap(LocalAPIReference.parse)
        let bestMatch = LocalAPIReference.search("bestMatch(from:) NSAppearance", in: declarations)
        XCTAssertTrue(bestMatch.contains("bestMatchFromAppearancesWithNames"), bestMatch)
        let effective = LocalAPIReference.search("effectiveAppearance bestMatch", in: declarations)
        XCTAssertTrue(effective.contains("effectiveAppearance"), effective)
        let constant = LocalAPIReference.search("NSAppearanceNameDarkAqua", in: declarations)
        XCTAssertTrue(constant.contains("NSAppearanceNameDarkAqua"), constant)
        let type = LocalAPIReference.search("NSAppearance", in: declarations)
        XCTAssertTrue(type.contains("NSAppearanceNameDarkAqua") || type.contains("bestMatchFromAppearancesWithNames"), type)
        let platforms = LocalAPIReference.search("SupportedPlatform macOS", in: declarations)
        XCTAssertTrue(platforms.contains("macOS"), platforms)
        let grid = LocalAPIReference.search("GridItem", in: declarations)
        XCTAssertTrue(grid.contains("GridItem"), grid)
        // Combined API queries still find relevant SDK declarations.
        for query in ["onKeyPress focusable KeyEquivalent SwiftUI macOS", "@Observable macro generic class syntax Observation",
                      "KeyEquivalent backspace delete KeyPress"] {
            let output = LocalAPIReference.search(query, in: declarations)
            XCTAssertFalse(output.hasPrefix("No matching declaration"), query + "\n" + output)
        }
    }

    func testAMemberQueryFindsItsDeclarationsWithTheirAvailability() throws {
        let declarations = SDKFixture().documents(at: try XCTUnwrap(SDKFixture().location())).flatMap(LocalAPIReference.parse)
        for query in ["onKeyPress", "View.onKeyPress", "SwiftUI.View.onKeyPress", "func onKeyPress(_:action:)",
                      ".onKeyPress", "onKeyPress modifier", "SwiftUI onKeyPress keyboard"] {
            let output = LocalAPIReference.search(query, in: declarations)
            XCTAssertEqual(output.components(separatedBy: "func onKeyPress").count - 1, 2, query + "\n" + output)
            XCTAssertTrue(output.contains("@available(macOS 14.0, *)"), query + "\n" + output)
            XCTAssertFalse(output.contains("watchOS"), output)
        }
        let decimal = LocalAPIReference.search("Decimal.distance", in: declarations)
        XCTAssertTrue(decimal.contains("public func distance(to other: Decimal) -> Decimal"), decimal)
        let unavailable = LocalAPIReference.search("formTruncatingRemainder", in: declarations)
        XCTAssertTrue(unavailable.contains(#"@available(*, unavailable, message: "Decimal does not yet fully adopt FloatingPoint.")"#), unavailable)
        let gesture = LocalAPIReference.search("onLongPressGesture", in: declarations)
        XCTAssertTrue(gesture.contains("func onLongPressGesture(minimumDuration:"), gesture)
        XCTAssertFalse(gesture.contains("@_alwaysEmitIntoClient"), "the compiler's own markers say nothing to a caller\n" + gesture)
    }

    func testCompilerMessagesBecomeQuestionsAndAccessLevelsDoNot() {
        typealias Q = CompilerAPIFacts.Question
        let cases: [(String, String?, Int, Q?)] = [
            ("value of type 'Decimal' has no member 'rounded'", nil, 1, .member(type: "Decimal", name: "rounded", isStatic: false)),
            ("value of type 'some View' has no member 'onLongKeyPress'", nil, 1, .member(type: "View", name: "onLongKeyPress", isStatic: false)),
            ("type 'KeyEquivalent' has no member 'enter'", nil, 1, .member(type: "KeyEquivalent", name: "enter", isStatic: true)),
            ("cannot find 'NSDecimalRound' in scope", nil, 1, .missing("NSDecimalRound")),
            ("'integerValue' was obsoleted in Swift 3", nil, 1, .availability("integerValue")),
            ("'init(string:)' is unavailable in macOS", nil, 1, nil),
            ("'subscript(_:)' is unavailable: cannot subscript String with an integer range, use a String.Index range instead.", nil, 1, nil),
            ("no exact matches in call to instance method 'append'", nil, 1, .overloads(name: "append", type: nil)),
            ("no exact matches in call to initializer", "    let d = Decimal(string: text, scale: 2)", 13, .overloads(name: "init", type: "Decimal")),
            ("extra argument 'scale' in call", "    let d = Decimal(string: text, scale: 2)", 35, .overloads(name: "init", type: "Decimal")),
            ("missing argument label 'action:' in call", "        .onKeyPress(.return) { handle() }", 21, .overloads(name: "onKeyPress", type: nil)),
            ("cannot convert value of type 'Double' to expected argument type 'Decimal'", nil, 1, .conversion(from: "Double", to: "Decimal")),
            ("'CalculatorLogic' initializer is inaccessible due to 'internal' protection level", nil, 1, nil),
            ("'value' is inaccessible due to 'private' protection level", nil, 1, nil),
            ("generic parameter 'T' could not be inferred", nil, 1, nil),
        ]
        for (message, line, column, expected) in cases {
            XCTAssertEqual(CompilerAPIFacts.question(for: message, sourceLine: line, column: column), expected, message)
        }
    }

    private func warmFixture() async throws -> LocalAPIReference {
        let reference = LocalAPIReference(source: SDKFixture())
        _ = try await reference.query("Decimal")
        return reference
    }

    private func error(_ message: String, line: Int = 1) -> ModelBuildDiagnostics.Diagnostic {
        .init(path: "Sources/Calc/Logic.swift", line: line, column: 9, message: message)
    }

    func testAnAPIErrorGetsTheRealMembersAndAProjectTypeGetsItsDeclaration() async throws {
        try write("Sources/Calc/Logic.swift", "import Foundation\n" + String(repeating: "let x = 1\n", count: 9))
        try write("Sources/Calc/Engine.swift", "import Foundation\n\n@MainActor final class CalculatorEngine {\n}\n")
        let facts = CompilerAPIFacts(reference: try await warmFixture(), configuration: .init())
        let rounded = error("value of type 'Decimal' has no member 'rounded'")
        let enter = error("type 'KeyEquivalent' has no member 'enter'", line: 2)
        let press = error("value of type 'some View' has no member 'onLongKeyPress'", line: 3)
        let access = error("'CalculatorLogic' initializer is inaccessible due to 'internal' protection level", line: 4)
        let own = error("value of type 'CalculatorEngine' has no member 'evaluate'", line: 5)
        let notes = await facts.annotations(for: [access, rounded, enter, own, press], policy: policy)
        XCTAssertNil(notes[access], "an access level is the project's question")
        let first = try XCTUnwrap(notes[rounded])
        XCTAssertTrue(first.hasPrefix("From the installed SDK: Decimal has no member rounded; nearest members:"), first)
        XCTAssertTrue(first.contains("typealias RoundingMode = NSDecimalNumber.RoundingMode"), first)
        XCTAssertTrue(first.contains("void NSDecimalRound(NSDecimal *result"), first)
        let second = try XCTUnwrap(notes[enter])
        XCTAssertTrue(second.contains("static members: enterKey, delete, escape, return, space, tab, upArrow"), second)
        XCTAssertTrue(second.contains("@available(macOS 27.0, *) static let enterKey: KeyEquivalent"),
                      "a macOS newer than 26 is shown on the fact line\n" + second)
        XCTAssertEqual(notes[own], "CalculatorEngine is this project's own type, declared at Sources/Calc/Engine.swift:3; it is not in the SDK.")
        XCTAssertNil(notes[press], "at most three errors get a note")
        let total = notes.values.reduce(0) { $0 + $1.utf8.count + 1 }
        XCTAssertLessThanOrEqual(total, 1_200)
        XCTAssertTrue(notes.values.allSatisfy { $0.components(separatedBy: "\n").count <= 8 })
        let view = await facts.annotations(for: [press], policy: policy)
        let lines = try XCTUnwrap(view[press]).components(separatedBy: "\n")
        XCTAssertTrue(lines[1].contains("func onKeyPress("), lines.joined(separator: "\n"))
    }

    func testAProjectTypeNamedLikeAnSDKTypeAndObjectiveCClassesGetNoSDKMembers() async throws {
        try write("Sources/Calc/Keys.swift", "enum Mode {}\n\nstruct KeyEquivalent {\n    let name: String\n}\n")
        try write("Sources/Calc/Logic.swift", String(repeating: "let x = 1\n", count: 4))
        let facts = CompilerAPIFacts(reference: try await warmFixture(), configuration: .init())
        let own = error("type 'KeyEquivalent' has no member 'enter'")
        let color = error("type 'NSColor' has no member 'systemGray6'", line: 2)
        let result = error("value of type 'Result<Double, any Error>' has no member 'value'", line: 3)
        let notes = await facts.annotations(for: [own, color, result], policy: policy)
        XCTAssertEqual(notes[own], "KeyEquivalent is this project's own type, declared at Sources/Calc/Keys.swift:3; it is not in the SDK.")
        XCTAssertNil(notes[color], "AppKit's members live in headers the index does not read")
        XCTAssertFalse(notes[result]?.contains("hashValue") ?? false, notes[result] ?? "")
    }

    func testAnyAppleOSAvailabilityIsKeptAsMacOS() throws {
        let declarations = LocalAPIReference.parse(.init(framework: "SwiftUI", filename: "fixture.swiftinterface", text: """
            @available(anyAppleOS 27.0, *)
            extension SwiftUICore.View {
              nonisolated public func alert(error: Swift.Bool) -> some SwiftUICore.View
            }
            @available(anyAppleOS, deprecated: 27.0, message: "Use #Preview instead.")
            public protocol PreviewProvider {
            }
            """))
        XCTAssertEqual(declarations.first { $0.symbol == "alert" }?.attributes, ["@available(macOS 27.0, *)"])
        XCTAssertEqual(declarations.first { $0.symbol == "PreviewProvider" }?.attributes,
                       [#"@available(macOS, deprecated: 27.0, message: "Use #Preview instead.")"#])
    }

    func testAColdIndexIsNotWaitedForAndSaysSoOnce() async throws {
        try write("Sources/Calc/Logic.swift", "let x = 1\nlet y = 2\n")
        let reference = LocalAPIReference(source: SDKFixture())
        let facts = CompilerAPIFacts(reference: reference, configuration: .init())
        let errors = [error("value of type 'Decimal' has no member 'rounded'"),
                      error("type 'KeyEquivalent' has no member 'enter'", line: 2)]
        let started = ContinuousClock.now
        let cold = await facts.annotations(for: errors, policy: policy)
        XCTAssertLessThan(started.duration(to: .now), .milliseconds(300))
        XCTAssertEqual(cold.count, 1)
        XCTAssertEqual(cold[errors[0]], "SDK reference is loading; the next failed build will show SDK facts for errors like this one.")
        let deadline = ContinuousClock.now.advanced(by: .seconds(10))
        while case .loading = await reference.indexState(), ContinuousClock.now < deadline {
            try await Task.sleep(for: .milliseconds(20))
        }
        let warm = await facts.annotations(for: errors, policy: policy)
        XCTAssertEqual(warm.count, 2)
        XCTAssertTrue(warm[errors[0]]?.contains("From the installed SDK") == true)
    }

    func testTheBuildReportPutsFactsUnderTheErrorAndDropsSwiftPMCacheNoise() async throws {
        let source = ["import Foundation", "struct Logic {", "    let total = amount.rounded()", "}", ""].joined(separator: "\n")
        try write("Sources/Calc/Logic.swift", source)
        let noise = [
            "warning: /Users/example/Library/org.swift.swiftpm/configuration is not accessible or not writable, disabling user-level cache features.",
            "warning: /Users/example/Library/Caches/org.swift.swiftpm is not accessible or not writable, disabling user-level cache features.",
            "warning: 'workspace': failed storing manifest for 'workspace' in cache: attempt to write a readonly database",
        ]
        let log = (noise + [
            "warning: 'calc': found 1 file(s) which are unhandled",
            "\(workspace.path)/Sources/Calc/Logic.swift:3:24: error: value of type 'Decimal' has no member 'rounded'",
            "error: fatalError",
        ]).joined(separator: "\n")
        let history = ModelBuildFailureHistory()
        let plain = await history.observation(log: log, command: "swift build", succeeded: false, policy: policy)
        XCTAssertFalse(plain.contains("From the installed SDK"), "no facts unless asked")
        let text = await history.observation(log: log, command: "swift build", succeeded: false, policy: policy,
            apiFacts: CompilerAPIFacts(reference: try await warmFixture(), configuration: .init()))
        let header = "Sources/Calc/Logic.swift:3:24: error: value of type 'Decimal' has no member 'rounded'"
        let facts = "From the installed SDK: Decimal has no member rounded; nearest members:"
        let headerRange = try XCTUnwrap(text.range(of: header), text)
        let caretRange = try XCTUnwrap(text.range(of: "^\n", range: headerRange.upperBound..<text.endIndex), text)
        XCTAssertEqual(text[caretRange.upperBound...].hasPrefix(facts), true, "the facts follow the error's code line\n" + text)
        for line in noise { XCTAssertFalse(text.contains(line), text) }
        XCTAssertTrue(text.contains("found 1 file(s) which are unhandled"), "other warnings stay\n\(text)")
        let saved = try XCTUnwrap(text.components(separatedBy: "Full captured command log: ").last?
            .components(separatedBy: "\n").first)
        let full = try read(saved)
        for line in noise { XCTAssertTrue(full.contains(line), "the full log keeps everything") }
        XCTAssertTrue(ModelBuildDiagnostics.isSwiftPMCacheNoise(noise[0]))
        XCTAssertFalse(ModelBuildDiagnostics.isSwiftPMCacheNoise("warning: unused variable 'x'"))
        let clean = ModelBuildDiagnostics.report(in: "Build complete!", policy: policy, failed: false)
        XCTAssertEqual(clean.text, "Build complete!")
    }

    /// N35's measurement on this Mac, with the installed SDK: a cold index
    /// answers at once, a warm one within the 300 ms budget.
    func testInstalledSDKFactsAreFastColdAndWarm() async throws {
        guard try AppleSDKReferenceSource().location() != nil else { throw XCTSkip("No installed SDK") }
        try write("Sources/Calc/Logic.swift", String(repeating: "let x = 1\n", count: 4))
        let reference = LocalAPIReference()
        let facts = CompilerAPIFacts(reference: reference, configuration: .init())
        let errors = [error("value of type 'Decimal' has no member 'rounded'"),
                      error("type 'KeyEquivalent' has no member 'enter'", line: 2),
                      error("value of type 'some View' has no member 'onLongKeyPress'", line: 3)]
        var started = ContinuousClock.now
        let cold = await facts.annotations(for: errors, policy: policy)
        let coldTime = started.duration(to: .now)
        XCTAssertLessThan(coldTime, .milliseconds(300))
        XCTAssertEqual(cold.values.first, "SDK reference is loading; the next failed build will show SDK facts for errors like this one.")
        started = ContinuousClock.now
        let onKeyPress = try await reference.query("View.onKeyPress")
        let loadTime = started.duration(to: .now)
        XCTAssertTrue(onKeyPress.contains("@available(macOS 14.0"), onKeyPress)
        XCTAssertGreaterThanOrEqual(onKeyPress.components(separatedBy: "func onKeyPress").count - 1, 5, onKeyPress)
        let member = try await reference.query("onKeyPress")
        XCTAssertTrue(member.contains("@available(macOS 14.0"), member)
        let round = try await reference.query("NSDecimalRound")
        XCTAssertTrue(round.contains("NSDecimalRound("), round)
        _ = await facts.annotations(for: errors, policy: policy)
        started = ContinuousClock.now
        let warm = await facts.annotations(for: errors, policy: policy)
        let warmTime = started.duration(to: .now)
        print("N35_TIMING cold=\(coldTime) indexLoad=\(loadTime) warm=\(warmTime)")
        XCTAssertLessThan(warmTime, .milliseconds(300))
        XCTAssertTrue(warm[errors[0]]?.contains("NSDecimalRound") == true, warm[errors[0]] ?? "")
        XCTAssertTrue(warm[errors[1]]?.contains("return") == true, warm[errors[1]] ?? "")
        XCTAssertTrue(warm[errors[2]]?.contains("onKeyPress") == true, warm[errors[2]] ?? "")
        for note in warm.values { print("N35_FACT\n" + note) }
    }

    // MARK: - 5. The terminal does not wipe the project

    private func makeProject() throws {
        try write("Package.swift", """
            // swift-tools-version: 6.0
            import PackageDescription
            let package = Package(name: "App", targets: [
                .executableTarget(name: "App"),
                .testTarget(name: "AppTests", dependencies: ["App"]),
            ])
            """)
        // What the 21 Nov runs left beside the targets: the template target
        // `swift package init` made before the manifest was rewritten, and a
        // scratch folder of the model's own.
        try write("Sources/Qwen_Turbo_calc/Qwen_Turbo_calc.swift", "print(0)\n")
        try write("Tests/Qwen_Turbo_calcTests/Qwen_Turbo_calcTests.swift", "import XCTest\n")
        try write("Tools/trace.swift", "print(2)\n")
        try write("Tools/main.swift", "print(3)\n")
        try write("Sources/App/main.swift", "print(1)\n")
        try write("Sources/App/Model.swift", "struct Model {}\n")
        try write("Tests/AppTests/AppTests.swift", "import XCTest\n")
        try write(".git/HEAD", "ref: refs/heads/main\n")
        try write(".git/objects/info/packs", "\n")
        try write(".git/refs/heads/main", "0\n")
        try write(".llmini/state.json", "{}\n")
        try write(".build/debug/App", "binary\n")
        try write("docs/notes.md", "notes\n")
    }

    private func danger(_ command: String, cwd: String? = nil) -> TerminalProjectGuard.Target? {
        TerminalProjectGuard.danger(in: command, root: workspace, workingDirectory: cwd,
                                    home: workspace.deletingLastPathComponent().path,
                                    configuration: .init())
    }

    func testCommandsThatWipeTheProjectAreRecognised() throws {
        try makeProject()
        let name = workspace.lastPathComponent
        let wiping: [(String, TerminalProjectGuard.Target)] = [
            ("rm -rf .git", .gitData), ("rm -rf ./.git/", .gitData), ("rm -rf .GIT", .gitData),
            ("rm -rf .git/*", .gitData), ("rm -rf .git/objects", .gitData), ("cd Sources && rm -rf ../.git", .gitData),
            ("rm -rf .", .projectFolder), ("rm -rf ./", .projectFolder), ("rm -rf $PWD", .projectFolder),
            (#"rm -rf "$(pwd)""#, .projectFolder), ("cd .. && rm -rf \(name)", .projectFolder),
            ("rm -rf '\(workspace.path)'", .projectFolder), ("rm -rf ~", .projectFolder), ("rm -rf ..", .projectFolder),
            ("find . -delete", .projectFolder), ("git rm -r -q .", .projectFolder),
            ("rm -rf .llmini", .appData), ("rm -rf .llmini/*", .appData), ("rm -rf *", .sourceFolder("Sources")),
            ("git -C Sources rm -r App", .sourceFolder("Sources/App")),
            ("rm -rf Tests", .sourceFolder("Tests")), ("rm -rf Tests Sources/*.swift", .sourceFolder("Tests")),
            ("rm -rf .build Tests && rm -f Sources/*/*.swift", .sourceFolder("Tests")),
            ("rm -rf Sources/*", .sourceFolder("Sources/App")), ("rm -r Sources/App", .sourceFolder("Sources/App")),
            ("rm -fr Sources/{App,Other}", .sourceFolder("Sources/App")), ("rm -rf -- Sources", .sourceFolder("Sources")),
            ("sudo rm -rf Sources", .sourceFolder("Sources")), ("/bin/rm -Rf Sources", .sourceFolder("Sources")),
            ("rm -rf App", .sourceFolder("Sources/App")), ("rm Sources/App/*.swift", .sourceFolder("Sources/App")),
            ("rm -rf **/*.swift", .sourceFolder("Sources/App")), ("find Tests -delete", .sourceFolder("Tests")),
            ("git rm -r Sources", .sourceFolder("Sources")), ("swift build && rm -rf Sources", .sourceFolder("Sources")),
        ]
        for (command, target) in wiping {
            let cwd = command == "rm -rf App" ? "Sources" : nil
            XCTAssertEqual(danger(command, cwd: cwd), target, command)
        }
        for command in ["rm -rf .build", "rm -rf build DerivedData", "rm Sources/App/main.swift", "rm -f .git/index.lock",
                        "rm Sources/App/main.swift Sources/App/Model.swift", "rm -rf docs", "rm -rf Sources/App/Old",
                        "echo rm -rf .git", "rm -rf \"$TARGET\"", "rm -rf /tmp/elsewhere", "git rm -r --cached Sources",
                        "find . -name '*.o' -delete", "rmdir Tests", "ls -la; git status", "rm -rf '*'", "rm -r \\*",
                        "git -C Sources status; rm -rf App",
                        // Removing scratch or obsolete template targets leaves the active targets intact.
                        "rm -rf Tools && set -o pipefail && swift build 2>&1 | tee build.log && swift test 2>&1 | tee test.log",
                        "rm -rf Sources/Qwen_Turbo_calc Tests/Qwen_Turbo_calcTests && mkdir -p Sources/CalcCore Sources/CalcApp Tests/CalcCoreTests",
                        "rm -rf Sources.bak"] {
            XCTAssertNil(danger(command), command)
        }
        XCTAssertEqual(TerminalProjectGuard.buildTargetFolders(project: ProjectTerminalPolicy.canonicalPath(workspace)),
                       ["Sources/App", "Tests/AppTests"])
        var off = AgentHarnessConfiguration.Tools.ProjectGuard()
        off.enabled = false
        XCTAssertNil(TerminalProjectGuard.danger(in: "rm -rf .git", root: workspace, workingDirectory: nil, configuration: off))
    }

    @MainActor
    func testFullAccessRefusesAWipeBeforeItRunsAndAsksNothing() async throws {
        try makeProject()
        let runner = try XCTUnwrap(TerminalRunner.bundledIfAvailable())
        // The approval path is where a mode lets a command through; a refused
        // command never reaches it.
        var approvals = 0
        // Project folder mode confines no command with options or globs, so
        // it asks about every one of these anyway; Full access does not.
        for (mode, commands) in [(WorkspaceAccessMode.fullAccessAndCommands, ["rm -rf Tests", "rm -rf Sources/*", "rm -r -f Sources"])] {
            let toolbox = TerminalToolbox(policy: policy, runner: runner,
                                          requestApproval: { _, _ in approvals += 1; return true },
                                          onEvent: { _, _, _, _ in }, accessMode: mode)
            for command in commands {
                let result = try await toolbox.typedDispatch(arguments: ["command": .string(command)])
                XCTAssertEqual(result.kind, .policyRejected, "\(mode) \(command)")
                XCTAssertFalse(result.processMayHaveStarted)
                XCTAssertTrue(result.payload.hasPrefix("Not run: this command would delete every source file of "), result.payload)
                XCTAssertTrue(result.payload.contains(", which the build compiles."), result.payload)
                XCTAssertTrue(result.payload.contains("delete one file at a time with rm and that file's path"), result.payload)
                XCTAssertEqual(result.error?.recoveryGuidance, .permissionOrPolicy)
            }
        }
        XCTAssertEqual(approvals, 0)
        let full = TerminalToolbox(policy: policy, runner: runner, requestApproval: { _, _ in approvals += 1; return true },
                                   onEvent: { _, _, _, _ in }, accessMode: .fullAccessAndCommands)
        let git = try await full.typedDispatch(arguments: ["command": .string("rm -rf .git")])
        XCTAssertEqual(git.kind, .policyRejected)
        XCTAssertTrue(git.payload.hasPrefix("Not run: this command would delete the project's Git repository (.git) and its whole history."), git.payload)
        XCTAssertEqual(approvals, 0)
        for path in [".git/HEAD", "Sources/App/main.swift", "Tests/AppTests/AppTests.swift"] { XCTAssertTrue(exists(path), path) }
        let build = try await full.typedDispatch(arguments: ["command": .string("rm -rf .build")])
        XCTAssertEqual(build.kind, .succeeded, build.payload)
        XCTAssertEqual(approvals, 1, "an ordinary command goes the usual way")
        XCTAssertFalse(exists(".build"))
    }

    func testAWipeTheUserApprovedRunsAndOneApprovedByAModeSwitchDoesNot() async throws {
        try makeProject()
        let runner = try XCTUnwrap(TerminalRunner.bundledIfAvailable())
        let switched = TerminalToolbox(policy: policy, runner: runner, requestApproval: { _, _ in
            // The user picks Full access while the sheet waits.
            ProjectTerminalApprovalScope.decision?.mode = .fullAccessAndCommands
            return true
        }, onEvent: { _, _, _, _ in }, accessMode: .askEveryTime)
        let refused = try await switched.typedDispatch(arguments: ["command": .string("rm -rf Tests")])
        XCTAssertEqual(refused.kind, .policyRejected, refused.payload)
        XCTAssertTrue(exists("Tests/AppTests/AppTests.swift"))
        let approved = TerminalToolbox(policy: policy, runner: runner, requestApproval: { _, _ in true },
                                       onEvent: { _, _, _, _ in }, accessMode: .askEveryTime)
        let removed = try await approved.typedDispatch(arguments: ["command": .string("rm -rf Tests")])
        XCTAssertEqual(removed.kind, .succeeded, removed.payload)
        XCTAssertFalse(exists("Tests"))
    }

    // MARK: - 6. The environment note

    func testTheSystemPromptNamesThisMacsEnvironmentWithoutATask() {
        let prompt = AgentSystemPromptPolicy.project(workspace: "/workspace",
            permission: WorkspaceAccessMode.fullAccessAndCommands.agentPermissionInstruction)
        let version = ProcessInfo.processInfo.operatingSystemVersion
        XCTAssertTrue(AgentSystemPromptPolicy.hostMacOSVersion.hasPrefix("\(version.majorVersion).\(version.minorVersion)"))
        XCTAssertTrue(prompt.contains("Environment: macOS \(AgentSystemPromptPolicy.hostMacOSVersion)."), prompt)
        for fact in ["The terminal shell is zsh", "${pipestatus[1]}", "there is no cat -A", "sed is BSD sed", "sed -i ''",
                     "SwiftPM products of Xcode 27 are under .build/out/Products/Debug", "swift build --show-bin-path"] {
            XCTAssertTrue(prompt.contains(fact), fact)
        }
        XCTAssertEqual(prompt, AgentSystemPromptPolicy.project(workspace: "/workspace",
            permission: WorkspaceAccessMode.fullAccessAndCommands.agentPermissionInstruction), "the same text every pass")
        XCTAssertTrue(AgentSystemPromptPolicy.project(workspace: "/w", permission: "p", macOSVersion: "99.1")
            .contains("Environment: macOS 99.1."))
        for taskWord in ["Calculator", "calculator", "SwiftUI", "Package.swift", "Today"] {
            XCTAssertFalse(AgentSystemPromptPolicy.environmentNote(macOSVersion: "27.2").contains(taskWord), taskWord)
        }
    }

    // MARK: - Files no build reads

    /// The list is the configuration's, like every other list of the harness:
    /// an experiment's file changes what it names and nothing else.
    func testTheBuildNeutralFilesLiveInTheHarnessConfiguration() throws {
        let neutral = AgentHarnessConfiguration.default.projectState.buildNeutralFiles
        XCTAssertEqual(neutral.gitFileNames, [".gitignore", ".gitattributes"])
        XCTAssertEqual(neutral.proseExtensions, ["md", "txt"])
        XCTAssertTrue(neutral.contains("README.md") && neutral.contains(".gitignore"))
        XCTAssertFalse(neutral.contains("Package.swift"))
        let file = workspace.appendingPathComponent("harness-neutral.json")
        try #"{"projectState": {"buildNeutralFiles": {"proseExtensions": [], "proseNames": []}}}"#
            .write(to: file, atomically: true, encoding: .utf8)
        let loaded = AgentHarnessConfiguration.load(environment: [AgentHarnessConfiguration.environmentKey: file.path])
        XCTAssertEqual(loaded.source, "file")
        let strict = loaded.value.projectState.buildNeutralFiles
        XCTAssertFalse(strict.contains("README.md"))
        XCTAssertFalse(strict.contains("LICENSE"))
        XCTAssertTrue(strict.contains(".gitignore"), "what the file does not name keeps its default")
        XCTAssertEqual(strict.inputFolderNames, neutral.inputFolderNames)
        XCTAssertEqual(loaded.value.projectState.excludedDirectoryNames, AgentHarnessConfiguration.default.projectState.excludedDirectoryNames)
        XCTAssertEqual(loaded.value.detectors, AgentHarnessConfiguration.default.detectors)
    }

    // MARK: - One configuration

    func testTheToolNumbersLiveInTheHarnessConfiguration() throws {
        let tools = AgentHarnessConfiguration.default.tools
        XCTAssertEqual(tools.editErrors.nearestFragmentMinimumLineShare, 0.6)
        XCTAssertEqual(tools.syntaxLint.timeoutSeconds, 2)
        XCTAssertEqual(tools.readFiles.maximumPaths, 8)
        XCTAssertEqual(tools.apiFacts.maximumErrors, 3)
        XCTAssertEqual(tools.apiFacts.maximumLinesPerError, 8)
        XCTAssertEqual(tools.apiFacts.maximumBytes, 1_200)
        XCTAssertEqual(tools.apiFacts.budgetMilliseconds, 300)
        XCTAssertTrue(tools.projectGuard.enabled)
        let file = workspace.appendingPathComponent("harness.json")
        try #"{"tools": {"readFiles": {"maximumPaths": 3}, "syntaxLint": {"enabled": false}}}"#
            .write(to: file, atomically: true, encoding: .utf8)
        let loaded = AgentHarnessConfiguration.load(environment: [AgentHarnessConfiguration.environmentKey: file.path])
        XCTAssertEqual(loaded.source, "file")
        XCTAssertEqual(loaded.value.tools.readFiles.maximumPaths, 3)
        XCTAssertFalse(loaded.value.tools.syntaxLint.enabled)
        XCTAssertEqual(loaded.value.tools.apiFacts, tools.apiFacts)
        XCTAssertEqual(loaded.value.passLog, AgentHarnessConfiguration.default.passLog)
    }
}
