import Foundation
import MLXLMCommon
import XCTest
@testable import LLMini

/// Harness spec 6.6, "Output filters": what the model reads of a
/// command and of a file. Each row of the spec's table goes through the real
/// terminal tool (a stand-in program prints the recorded kind of output and
/// exits as the real one would) or the real `read_file`.
final class CommandOutputFilterTests: XCTestCase {
    private var root: URL!
    private var toolbox: TerminalToolbox!

    override func setUpWithError() throws {
        root = TestFixtureDirectory.root.appendingPathComponent("OutputFilter-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        root = root.resolvingSymlinksInPath()
        toolbox = TerminalToolbox(policy: WorkspacePathPolicy(rootURL: root),
            runner: try XCTUnwrap(TerminalRunner.bundledIfAvailable(), "The bundled helper is required"),
            requestApproval: { _, _ in true }, onEvent: { _, _, _, _ in })
    }

    override func tearDownWithError() throws {
        if let toolbox { try? CommandOutputLog.erase(runIDs: [toolbox.commandLogRunID]) }
        if let root { try? FileManager.default.removeItem(at: root) }
    }

    /// A stand-in for `name` (`./swift`, `./gen`): it prints `output` and exits with `status`.
    private func stage(_ output: String, status: Int32 = 0, as name: String = "swift") throws {
        try Data(output.utf8).write(to: root.appendingPathComponent("\(name).out"))
        let script = root.appendingPathComponent(name)
        try Data("#!/bin/sh\ncat \(name).out\nexit \(status)\n".utf8).write(to: script)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: script.path)
    }

    private func write(_ path: String, _ text: String) throws {
        let url = root.appendingPathComponent(path)
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try Data(text.utf8).write(to: url)
    }

    private func run(_ command: String) async throws -> (outcome: AgentRuntime.ToolOutcome, lines: Lines) {
        let outcome = try await toolbox.typedDispatch(arguments: ["command": .string(command)])
        return (outcome, Lines(outcome.payload))
    }

    /// A result's lines; a line it does not have reads as a note, so a wrong
    /// result fails the test instead of stopping the test process.
    struct Lines: Equatable {
        let all: [String]
        init(_ text: String) { all = text.components(separatedBy: "\n") }
        subscript(index: Int) -> String { all.indices.contains(index) ? all[index] : "<no line \(index)>" }
        subscript(range: ClosedRange<Int>) -> [String] { range.map { self[$0] } }
        subscript(range: PartialRangeFrom<Int>) -> [String] { all.indices.contains(range.lowerBound) ? Array(all[range]) : [] }
        var count: Int { all.count }
        var first: String? { all.first }
        var last: String? { all.last }
        func prefix(_ length: Int) -> ArraySlice<String> { all.prefix(length) }
        func dropFirst() -> ArraySlice<String> { all.dropFirst() }
        func contains(_ line: String) -> Bool { all.contains(line) }
        func filter(_ isIncluded: (String) -> Bool) -> [String] { all.filter(isIncluded) }
        func firstIndex(of line: String) -> Int? { all.firstIndex(of: line) }
    }

    /// The log a result names on its last line, read back.
    private func savedLog(_ payload: String, file: StaticString = #filePath, line: UInt = #line) throws -> String {
        let last = try XCTUnwrap(payload.components(separatedBy: "\n").last, file: file, line: line)
        XCTAssertTrue(last.hasPrefix("Full command output: /"), payload, file: file, line: line)
        let path = String(last.dropFirst("Full command output: ".count))
        XCTAssertTrue(path.hasPrefix(CommandOutputLog.folder(forRun: toolbox.commandLogRunID).path + "/"), path,
                      file: file, line: line)
        return try String(contentsOfFile: path, encoding: .utf8)
    }

    // MARK: swift build

    private static let passingBuild = """
        Building for debugging...
        [1/6] Write sources
        [3/6] Compiling Calc Engine.swift
        /work/Sources/Calc/Engine.swift:12:9: warning: variable 'total' was never mutated; consider changing to 'let' constant [#VariableNeverMutated]
        10 |     func run() {
        11 |         var total = 0
        12 |         var unused = 1
           |         `- warning: variable 'total' was never mutated; consider changing to 'let' constant [#VariableNeverMutated]
        13 |     }

        [#VariableNeverMutated]: <https://docs.swift.org/compiler/documentation/diagnostics/variable-never-mutated>
        /work/Sources/Calc/Engine.swift:12:9: warning: variable 'total' was never mutated; consider changing to 'let' constant [#VariableNeverMutated]
        warning: 'calc': found 1 file(s) which are unhandled; explicitly declare them as resources or exclude from the target
        [5/6] Emitting module Calc
        [6/6] Linking Calc
        Build complete! (12.30s)

        """

    /// `swift build`, success → "BUILD OK (12.3 s, 2 warnings)"; what the line
    /// printed besides the build stays, the full output is in the log.
    func testPassingSwiftBuildReadsBuildOK() async throws {
        try stage(Self.passingBuild)
        let result = try await run(#"./swift build 2>&1; echo "EXIT=$?""#)
        XCTAssertEqual(result.outcome.kind, .succeeded, result.outcome.payload)
        XCTAssertEqual(Array(result.lines.prefix(3)), ["[exit status 0]", "BUILD OK (12.3 s, 2 warnings)", "EXIT=0"],
                       result.outcome.payload)
        XCTAssertEqual(result.lines.count, 4, result.outcome.payload)
        XCTAssertEqual(try savedLog(result.outcome.payload), Self.passingBuild + "EXIT=0\n")
        // The progress line and the finish line read the new summary as a passing build.
        var checks = AgentProgressLinePolicy.Checks()
        checks.consume(result.outcome.payload)
        XCTAssertEqual(checks.build, .init(passed: true))
        XCTAssertEqual(AgentRuntime.TerminalVerificationOutput.classify(result.outcome.payload), .init(kind: .build, passed: true))
    }

    // MARK: swift build with errors

    /// `swift build` with errors → the first 5 distinct errors in the compiler's
    /// order, each `file:line:col: error: …` with its source line and a `^` under
    /// the column, then "N errors total".
    func testFailedSwiftBuildShowsFiveErrorsWithTheirLineAndCaret() async throws {
        let source = (1...20).map { "    let value\($0) = undefined\($0) // ÷ \($0)" }.joined(separator: "\n") + "\n"
        try write("Sources/Calc/Engine.swift", source)
        try write("Sources/Calc/View.swift", "\tlet label = Text(missing)\n")
        let engine = root.appendingPathComponent("Sources/Calc/Engine.swift").path
        let view = root.appendingPathComponent("Sources/Calc/View.swift").path
        // The compiler's order is not the file's: line 9 first. Each error is
        // printed twice (its line and the mark under the source), as Swift 6 does.
        var log = "Building for debugging...\n[1/4] Compiling Calc Engine.swift\n"
        for line in [9, 3, 15, 4, 18, 20] {
            log += "\(engine):\(line):17: error: cannot find 'undefined\(line)' in scope\n"
            log += "\(line) |     let value\(line) = undefined\(line) // ÷ \(line)\n"
            log += "   |                 `- error: cannot find 'undefined\(line)' in scope\n\n"
        }
        log += "\(view):1:19: error: cannot find 'missing' in scope\n"
        log += "\(engine):9:17: error: cannot find 'undefined9' in scope\n"
        log += "error: emit-module command failed with exit code 1 (use -v to see invocation)\n"
        try stage(log, status: 1)
        let result = try await run("./swift build")
        XCTAssertEqual(result.outcome.kind, .failed)
        let lines = result.lines
        XCTAssertEqual(lines[0], "[exit status 1]")
        XCTAssertEqual(lines[1], "Build failed: 7 errors in 2 files.", result.outcome.payload)
        let errors = lines.filter { $0.range(of: #"^\S+:\d+:\d+: error: "#, options: .regularExpression) != nil }
        XCTAssertEqual(errors, [9, 3, 15, 4, 18].map { "Sources/Calc/Engine.swift:\($0):17: error: cannot find 'undefined\($0)' in scope" },
                       result.outcome.payload)
        // The source line as the file has it now, and the mark under column 17.
        let first = try XCTUnwrap(lines.firstIndex(of: errors[0]))
        XCTAssertEqual(lines[first + 1], "    let value9 = undefined9 // ÷ 9")
        XCTAssertEqual(lines[first + 2], String(repeating: " ", count: 16) + "^")
        XCTAssertTrue(lines.contains("7 errors total"), result.outcome.payload)
        XCTAssertFalse(result.outcome.payload.contains("Diagnostic groups"), result.outcome.payload)
        XCTAssertFalse(result.outcome.payload.contains("`- error:"), result.outcome.payload)
        XCTAssertTrue(result.outcome.payload.contains("error: emit-module command failed"), result.outcome.payload)
        // The project keeps its copy; the run's own log keeps the whole output, as
        // for every command, and the result names both.
        XCTAssertTrue(lines[lines.count - 2].hasPrefix("Full captured command log: .llmini-command-logs/"), result.outcome.payload)
        XCTAssertEqual(try savedLog(result.outcome.payload), log)
        XCTAssertEqual(AgentStepFingerprint.errorSignature(kind: .build, output: result.outcome.payload)?.items,
                       ([9, 3, 15, 4, 18].map { "error: Sources/Calc/Engine.swift: cannot find 'undefined\($0)' in scope" }).sorted(),
                       "The source line and the mark under an error are not errors")

        // A tab before the column stays a tab under it; a byte column after a
        // multi-byte character still points at the same character.
        let report = ModelBuildDiagnostics.report(in: "\(view):1:19: error: cannot find 'missing' in scope\n"
            + "\(engine):2:35: error: expected expression\n", policy: WorkspacePathPolicy(rootURL: root), failed: true)
        let reportLines = Lines(report.text)
        let tabbed = try XCTUnwrap(reportLines.firstIndex(of: "Sources/Calc/View.swift:1:19: error: cannot find 'missing' in scope"))
        XCTAssertEqual(reportLines[tabbed + 1], "\tlet label = Text(missing)")
        XCTAssertEqual(reportLines[tabbed + 2], "\t" + String(repeating: " ", count: 17) + "^")
        // Byte 35 of "    let value2 = undefined2 // ÷ 2" is the "2" after "÷ ": 33 characters before it.
        let wide = try XCTUnwrap(reportLines.firstIndex(of: "Sources/Calc/Engine.swift:2:35: error: expected expression"))
        XCTAssertEqual(reportLines[wide + 2], String(repeating: " ", count: 33) + "^")
        XCTAssertEqual(reportLines.last, "2 errors total")
    }

    /// The same error in many places of one file is one entry with where else it is.
    func testRepeatedErrorIsOneEntryAndCountsInTheTotal() throws {
        try write("Sources/App.swift", String(repeating: "x = 1\n", count: 40))
        let path = root.appendingPathComponent("Sources/App.swift").path
        let transcript = (1...12).map { "\(path):\($0 * 3):1: error: cannot assign to value: 'x' is a 'let' constant" }
            .joined(separator: "\n")
        let report = ModelBuildDiagnostics.report(in: transcript, policy: WorkspacePathPolicy(rootURL: root), failed: true)
        XCTAssertEqual(report.text.components(separatedBy: "\n"), [
            "Build failed: 12 errors in 1 file.",
            "Sources/App.swift:3:1: error: cannot assign to value: 'x' is a 'let' constant",
            "x = 1",
            "^",
            "…and 11 more like this at lines 6–36.",
            "12 errors total",
        ])
    }

    // MARK: swift test

    private static let passingTests = """
        Building for debugging...
        [2/5] Compiling CalcTests EngineTests.swift
        Build complete! (0.42s)
        Test Suite 'All tests' started at 2026-11-21 10:00:00.000.
        Test Suite 'CalcPackageTests.xctest' started at 2026-11-21 10:00:00.000.
        Test Suite 'EngineTests' started at 2026-11-21 10:00:00.000.
        Test Case '-[CalcTests.EngineTests testAdd]' started.
        Test Case '-[CalcTests.EngineTests testAdd]' passed (0.001 seconds).
        Test Case '-[CalcTests.EngineTests testDivide]' started.
        Test Case '-[CalcTests.EngineTests testDivide]' passed (0.001 seconds).
        Test Suite 'EngineTests' passed at 2026-11-21 10:00:01.180.
        \t Executed 22 tests, with 0 failures (0 unexpected) in 1.180 (1.198) seconds
        Test Suite 'All tests' passed at 2026-11-21 10:00:01.180.
        \t Executed 22 tests, with 0 failures (0 unexpected) in 1.180 (1.198) seconds
        ◇ Test run started.
        ↳ Testing Library Version: 6.2
        ◇ Test formats() started.
        ✔ Test formats() passed after 0.001 seconds.
        ✔ Test run with 2 tests in 1 suite passed after 0.002 seconds.

        """

    /// `swift test`, success → "TESTS OK: 24 passed (1.2 s)": XCTest's and Swift
    /// Testing's counts added, the runners' own time.
    func testPassingSwiftTestReadsTestsOK() async throws {
        try stage(Self.passingTests)
        let result = try await run("./swift test")
        XCTAssertEqual(result.outcome.kind, .succeeded)
        XCTAssertEqual(Array(result.lines.prefix(2)), ["[exit status 0]", "TESTS OK: 24 passed (1.20 s)"], result.outcome.payload)
        XCTAssertEqual(result.lines.count, 3, result.outcome.payload)
        XCTAssertEqual(try savedLog(result.outcome.payload), Self.passingTests)
        XCTAssertEqual(TestFailureDigest.runnerVerdict(result.outcome.payload), .passed,
                       "A line that hides the status still reads as a passing run")
        var checks = AgentProgressLinePolicy.Checks()
        checks.consume(result.outcome.payload)
        XCTAssertEqual(checks.tests, .init(passed: true))
        XCTAssertEqual(AgentRuntime.TerminalVerificationOutput.classify(result.outcome.payload), .init(kind: .test, passed: true))
    }

    /// `swift test`, failures → at most 10 failing tests with the assertion's
    /// message, then the runner's total; the runner's own lines are gone, the
    /// tests' own output stays.
    func testFailingXCTestRunNamesTenTestsAndTheTotalWithoutTheRunnerLines() async throws {
        var log = "Building for debugging...\nBuild complete! (0.40s)\nTest Suite 'All tests' started at 2026-11-21 10:00:00.000.\n"
        for index in 1...12 {
            log += "Test Case '-[CalcTests.EngineTests test\(index)]' started.\n"
            log += "DEBUG test\(index) display=\(index * 7)\n"
            log += "/work/Tests/CalcTests/EngineTests.swift:\(index * 10): error: -[CalcTests.EngineTests test\(index)] : "
                + "XCTAssertEqual failed: (\"\(index * 7)\") is not equal to (\"\(index)\")\n"
            log += "Test Case '-[CalcTests.EngineTests test\(index)]' failed (0.001 seconds).\n"
        }
        log += "Test Case '-[CalcTests.EngineTests testFine]' started.\nTest Case '-[CalcTests.EngineTests testFine]' passed (0.001 seconds).\n"
        log += "Test Suite 'All tests' failed at 2026-11-21 10:00:00.020.\n"
        log += "\t Executed 30 tests, with 12 failures (0 unexpected) in 0.020 (0.021) seconds\n"
        log += "◇ Test run started.\n✔ Test run with 0 tests in 0 suites passed after 0.001 seconds.\n"
        log += "Note: Some test targets reported failures:\n  - CalcTests (XCTest)\n"
        try stage(log, status: 1)
        let result = try await run(#"set -o pipefail; ./swift test 2>&1 | tee test.log; echo "EXIT=$?""#)
        let lines = result.lines
        XCTAssertEqual(lines[0], "[exit status 0]")
        XCTAssertEqual(lines[1], "Failed tests (12):", result.outcome.payload)
        let named = lines.filter { $0.hasPrefix("- CalcTests.EngineTests/test") }
        XCTAssertEqual(named.count, 10, result.outcome.payload)
        XCTAssertEqual(named.first, "- CalcTests.EngineTests/test1 — XCTAssertEqual failed: (\"7\") is not equal to (\"1\") (EngineTests.swift:10)")
        XCTAssertEqual(lines[12], "…and 2 more.", result.outcome.payload)
        XCTAssertEqual(lines[13], "Executed 30 tests, with 12 failures", result.outcome.payload)
        XCTAssertTrue(TestFailureDigest.leads(result.outcome.payload))
        for raw in ["Test Case '", "Test Suite '", "error: -[", "◇ ", "✔ Test run with 0 tests", "Note: Some test targets"] {
            XCTAssertFalse(result.outcome.payload.contains(raw), raw)
        }
        XCTAssertTrue(lines.contains("DEBUG test12 display=84"), "A test's own output stays")
        XCTAssertTrue(lines.contains("EXIT=1"), result.outcome.payload)
        XCTAssertEqual(try savedLog(result.outcome.payload), log + "EXIT=1\n")
        // What reads the result later still sees which tests failed and how many.
        XCTAssertEqual(AgentStepFingerprint.errorSignature(kind: .test, output: result.outcome.payload)?.items,
                       (1...10).map { "test: CalcTests.EngineTests/test\($0)" }.sorted())
        XCTAssertEqual(TestFailureDigest.runnerVerdict(result.outcome.payload), .failed)
        var checks = AgentProgressLinePolicy.Checks()
        checks.consume(result.outcome.payload)
        XCTAssertEqual(checks.tests, .init(passed: false, failures: 12))
        XCTAssertEqual(AgentRuntime.TerminalVerificationOutput.classify(result.outcome.payload), .init(kind: .test, passed: false))
    }

    /// Swift Testing: the expectation and the value the test got ("↳" lines of an
    /// older Swift Testing), and its own total line.
    func testFailingSwiftTestingRunNamesTheExpectationWithItsValues() async throws {
        let log = """
            Building for debugging...
            Build complete! (0.17 sec)
            ◇ Test run started.
            ↳ Testing Library Version: 2403
            ◇ Test repeatedEquals() started.
            ◇ Test addition() started.
            ✘ Test repeatedEquals() recorded an issue at CalculatorTests.swift:142:5: Expectation failed: calculator.displayValue == "11"
            ↳ // pressing = again repeats the last operation
            ↳ calculator.displayValue == "11" → false
            ↳   calculator.displayValue → "8"
            ✔ Test addition() passed after 0.001 seconds.
            ✘ Test "Division by zero" recorded an issue at CalculatorTests.swift:42:9: Expectation failed: (engine.display → "inf") == "Error"
            ✘ Test repeatedEquals() failed after 0.001 seconds with 1 issue.
            ✘ Test "Division by zero" failed after 0.002 seconds with 1 issue.
            ✘ Test run with 3 tests in 0 suites failed after 0.002 seconds with 2 issues.

            """
        try stage(log, status: 1)
        let result = try await run("./swift test --parallel")
        XCTAssertEqual(Array(result.lines.prefix(5)), [
            "[exit status 1]",
            "Failed tests (2):",
            #"- repeatedEquals() — Expectation failed: calculator.displayValue == "11"; calculator.displayValue → "8" (CalculatorTests.swift:142:5)"#,
            #"- "Division by zero" — Expectation failed: (engine.display → "inf") == "Error" (CalculatorTests.swift:42:9)"#,
            "✘ Test run with 3 tests in 0 suites failed after 0.002 seconds with 2 issues.",
        ], result.outcome.payload)
        XCTAssertEqual(result.lines.count, 6, result.outcome.payload)
        XCTAssertEqual(try savedLog(result.outcome.payload), log)
    }

    // MARK: Any other output

    /// Output over 2k tokens (bytes / 4) → its first 40 and last 80 lines and
    /// "[… N lines skipped; full log: path]"; an error line among the skipped
    /// ones stays in its place.
    func testLongOutputKeepsFortyAndEightyLinesAndNamesTheLog() async throws {
        var log = (1...2_000).map { "progress line \($0) of the long job" }
        log[999] = "error: step 1000 could not open input.txt"
        let text = log.joined(separator: "\n") + "\n"
        try stage(text, as: "gen")
        let result = try await run("./gen")
        let lines = result.lines
        XCTAssertEqual(lines[0], "[exit status 0]")
        XCTAssertEqual(lines[1...40], Array(log[0..<40]))
        let logPath = try XCTUnwrap(CommandOutputLog.folder(forRun: toolbox.commandLogRunID).path)
        XCTAssertTrue(lines[41].hasPrefix("[… 959 lines skipped; full log: \(logPath)/"), lines[41])
        XCTAssertTrue(lines[41].hasSuffix(".log]"), lines[41])
        XCTAssertEqual(lines[42], "error: step 1000 could not open input.txt")
        XCTAssertEqual(lines[43], "[… 920 lines skipped]")
        XCTAssertEqual(lines[44...], Array(log[1_920...]))
        let path = String(lines[41].dropFirst("[… 959 lines skipped; full log: ".count).dropLast())
        XCTAssertEqual(try String(contentsOfFile: path, encoding: .utf8), text)

        // Under the limit the output is shown whole, and still saved.
        let short = (1...100).map { "line \($0) of a short job" }.joined(separator: "\n") + "\n"
        XCTAssertLessThan(short.utf8.count, 8_000)
        try stage(short, as: "gen")
        let whole = try await run("./gen")
        XCTAssertEqual(whole.outcome.payload, "[exit status 0]\n" + short + "Full command output: "
            + (whole.lines.last ?? "").dropFirst("Full command output: ".count))
        XCTAssertEqual(try savedLog(whole.outcome.payload), short)
    }

    /// Long lines are cut, and the two ends of a long output stay within the size
    /// that made it long: fewer lines when they are long, the head a third.
    func testLongLinesAreCutAndTheEndsStayWithinTheLimit() async throws {
        let text = (1...30).map { "\($0): " + String(repeating: "x", count: 1_000) }.joined(separator: "\n") + "\n"
        try stage(text, as: "gen")
        let result = try await run("./gen")
        let shown = Array(result.lines.dropFirst())
        let marks = shown.filter { $0.hasPrefix("[… ") }
        XCTAssertEqual(marks.count, 1, result.outcome.payload)
        let mark = marks.first ?? ""
        XCTAssertTrue(mark.hasPrefix("[… 11 lines skipped; full log: "), mark)
        let cut = shown.filter { !$0.hasPrefix("[… ") }
        XCTAssertEqual(cut.count, 19, result.outcome.payload)
        XCTAssertTrue(cut.allSatisfy { $0.utf8.count == 400 && $0.hasSuffix("…") }, result.outcome.payload)
        XCTAssertEqual(cut.prefix(6).map { $0.prefix(3) }, ["1: ", "2: ", "3: ", "4: ", "5: ", "6: "])
        XCTAssertTrue(cut.last?.hasPrefix("30: ") == true, result.outcome.payload)
        XCTAssertLessThanOrEqual(cut.joined(separator: "\n").utf8.count, 8_000)
        let path = String(mark.dropFirst("[… 11 lines skipped; full log: ".count).dropLast())
        XCTAssertEqual(try String(contentsOfFile: path, encoding: .utf8), text)

        // Long lines that fit once cut are all shown, each cut, and the log closes the result.
        let few = (1...15).map { "\($0): " + String(repeating: "y", count: 1_000) }.joined(separator: "\n") + "\n"
        try stage(few, as: "gen")
        let all = try await run("./gen")
        XCTAssertEqual(all.lines.count, 17, all.outcome.payload)
        XCTAssertTrue(all.lines.dropFirst().dropLast().allSatisfy { $0.utf8.count == 400 && $0.hasSuffix("…") })
        XCTAssertEqual(try savedLog(all.outcome.payload), few)
    }

    /// A short output is shown as it is, and every output is saved: the result names the log.
    func testShortOutputIsWholeAndStillSaved() async throws {
        let result = try await run("echo hello")
        XCTAssertEqual(result.lines.count, 3, result.outcome.payload)
        XCTAssertEqual(Array(result.lines.prefix(2)), ["[exit status 0]", "hello"])
        XCTAssertEqual(try savedLog(result.outcome.payload), "hello\n")
    }

    // MARK: Empty output

    func testEmptyOutputSaysSo() async throws {
        let quiet = try await run("true")
        XCTAssertEqual(quiet.outcome.payload, "[exit status 0]\nCommand succeeded (exit 0) with no output.")
        let failed = try await run("false")
        XCTAssertEqual(failed.outcome.payload, "[exit status 1]\nCommand failed (exit 1) with no output.")
        XCTAssertFalse(FileManager.default.fileExists(atPath: CommandOutputLog.folder(forRun: toolbox.commandLogRunID).path),
                       "Nothing to keep, no log")
    }

    // MARK: Review fixes (harness step 3)

    /// The run's own copy of a result (the tool history a Resume and a canonical
    /// recovery read, and the progress and finish lines) holds the whole result:
    /// a long output's cut with its log, and a whole output just under the limit.
    func testTheRunsOwnCopyKeepsTheWholeResult() async throws {
        let filters = AgentHarnessConfiguration.default.outputFilters
        let long = (1...3_000).map { "step \($0): " + String(repeating: "z", count: 70) }.joined(separator: "\n") + "\n"
        let whole = (1...95).map { "row \($0): " + String(repeating: "w", count: 72) }.joined(separator: "\n") + "\n"
        XCTAssertLessThan(whole.utf8.count, filters.longOutputBytes)
        for (text, status) in [(long, Int32(1)), (whole, Int32(1)), (whole, Int32(0))] {
            try stage(text, status: status, as: "gen")
            let result = try await run("./gen")
            XCTAssertLessThanOrEqual(result.outcome.payload.utf8.count, filters.maximumResultBytes)
            let store = AgentRuntime.StateStore(state: AgentRuntime.AgentState(task: "Run the job"))
            let stored = await store.record(AgentRuntime.ToolResult(
                callID: UUID(), toolName: TerminalToolbox.toolName, content: result.outcome.payload,
                error: result.outcome.error, startedAt: .now, finishedAt: .now, attempt: 1, wasTruncated: false,
                outcomeKind: result.outcome.kind, processMayHaveStarted: true))
            let copy = try XCTUnwrap(stored.toolHistory.last?.content)
            XCTAssertTrue(copy.hasSuffix(result.outcome.payload), String(copy.suffix(300)))
            XCTAssertFalse(copy.contains("middle omitted"), String(copy.prefix(300)))
        }
    }

    /// XCTest's skipped tests are not passed ones: "N passed, K skipped", from the
    /// total that names them; with a failure among them it is a failed run.
    func testSkippedTestsAreCountedApart() async throws {
        let passing = """
            Building for debugging...
            Build complete! (0.30s)
            Test Suite 'All tests' started at 2026-11-22 10:00:00.000.
            Test Case '-[CalcTests.EngineTests testAdd]' started.
            Test Case '-[CalcTests.EngineTests testAdd]' passed (0.001 seconds).
            Test Suite 'All tests' passed at 2026-11-22 10:00:00.020.
            \t Executed 9 tests, with 2 tests skipped and 0 failures (0 unexpected) in 0.020 (0.021) seconds
            ◇ Test run started.
            ✔ Test run with 3 tests in 1 suite passed after 0.003 seconds.

            """
        try stage(passing)
        let ok = try await run("./swift test")
        XCTAssertEqual(Array(ok.lines.prefix(2)), ["[exit status 0]", "TESTS OK: 10 passed, 2 skipped (0.024 s)"], ok.outcome.payload)
        var checks = AgentProgressLinePolicy.Checks()
        checks.consume(ok.outcome.payload)
        XCTAssertEqual(checks.tests, .init(passed: true))

        let failing = """
            Test Suite 'All tests' started at 2026-11-22 10:00:00.000.
            Test Case '-[CalcTests.EngineTests testDivide]' started.
            /work/Tests/CalcTests/EngineTests.swift:7: error: -[CalcTests.EngineTests testDivide] : XCTAssertEqual failed: ("0") is not equal to ("2")
            Test Case '-[CalcTests.EngineTests testDivide]' failed (0.001 seconds).
            Test Suite 'All tests' failed at 2026-11-22 10:00:00.020.
            \t Executed 9 tests, with 2 tests skipped and 1 failure (0 unexpected) in 0.020 (0.021) seconds

            """
        try stage(failing, status: 1)
        let failed = try await run("./swift test")
        XCTAssertEqual(Array(failed.lines.prefix(4)), [
            "[exit status 1]", "Failed tests (1):",
            #"- CalcTests.EngineTests/testDivide — XCTAssertEqual failed: ("0") is not equal to ("2") (EngineTests.swift:7)"#,
            "Executed 9 tests, with 2 tests skipped and 1 failure",
        ], failed.outcome.payload)
        XCTAssertEqual(TestFailureDigest.runnerVerdict(failing), .failed)
        XCTAssertEqual(AgentRuntime.TerminalVerificationOutput.classify(failed.outcome.payload), .init(kind: .test, passed: false))
    }

    /// `swift build && ./calc`: only the build's own lines give way to "BUILD OK";
    /// the program's lines stay as it printed them, and its "warning:" is not the
    /// build's.
    func testBuildOKKeepsWhatTheProgramPrints() async throws {
        // SwiftPM's own warnings before the build belong to it, however they read;
        // its cache noise is not a warning of the build.
        let build = """
            warning: /Users/example/Library/org.swift.swiftpm/configuration is not accessible or not writable, disabling user-level cache features.
            warning: Usage of /Users/example/Library/org.swift.swiftpm/collections.json has been deprecated. Please delete it and use the new /Users/example/Library/org.swift.swiftpm/configuration/collections.json instead.
            warning: 'calc': found 1 file(s) which are unhandled; explicitly declare them as resources or exclude from the target
            Building for debugging...
            [1/3] Write sources
            /work/Sources/Calc/Engine.swift:3:9: warning: variable 'x' was never mutated; consider changing to 'let' constant
            1 | let a = 1
              |     `- warning: variable 'x' was never mutated; consider changing to 'let' constant
            [3/3] Linking calc
            Build complete! (1.50s)

            """
        let program = """
            Write the report to out.txt
            Copying 3 files
            warning: low disk space
            note: 2 rows were empty
            | total | 42 |
            Compiling the summary

            """
        try stage(build)
        try stage(program, as: "calc")
        let result = try await run("./swift build && ./calc")
        XCTAssertEqual(Array(result.lines.prefix(2)), ["[exit status 0]", "BUILD OK (1.50 s, 3 warnings)"], result.outcome.payload)
        let all = result.lines.all
        let shown: [String] = all.count > 3 ? Array(all[2..<(all.count - 1)]) : []
        let printed: [String] = program.components(separatedBy: "\n").filter { !$0.isEmpty }
        XCTAssertEqual(shown, printed, result.outcome.payload)
        // A program's own "Build complete!"-free output is never read as a build.
        XCTAssertNil(ModelBuildDiagnostics.successSummary(of: program))
        XCTAssertEqual(ModelBuildDiagnostics.buildSegments(in: CommandOutputPresentation.plainLines(build + program)), [0...9])
    }

    /// A failed build's whole output is in the run's log too; when the project's
    /// copy cannot be written, the result says so, and still names the full log.
    func testAFailedBuildNamesTheRunsLogWhenTheProjectCopyFails() async throws {
        try write("Sources/App.swift", "let total = missing + 1\n")
        // A file where the log folder would go: the project's copy cannot be made.
        try write(".llmini-command-logs", "")
        let log = "\(root.path)/Sources/App.swift:1:13: error: cannot find 'missing' in scope\n"
        try stage(log, status: 1)
        let result = try await run("./swift build")
        XCTAssertEqual(result.lines[result.lines.count - 2], "Command log could not be saved in the project.", result.outcome.payload)
        XCTAssertEqual(try savedLog(result.outcome.payload), log)
        XCTAssertFalse(result.outcome.payload.contains("remains in the tool result"))
    }

    /// The diagnostic pack of the loop detectors finds a failing test's code
    /// through the place its list names (XCTest's whole path made relative, Swift
    /// Testing's bare file name looked for in the project).
    func testTheDiagnosticPackFindsAFailingTestsCode() async throws {
        try write("Tests/CalcTests/EngineTests.swift", (1...30).map { "    // engine line \($0)" }.joined(separator: "\n") + "\n")
        try write("Tests/CalcTests/DisplayTests.swift", (1...30).map { "    // display line \($0)" }.joined(separator: "\n") + "\n")
        let log = """
            Test Suite 'All tests' started at 2026-11-22 10:00:00.000.
            Test Case '-[CalcTests.EngineTests testAdd]' started.
            \(root.path)/Tests/CalcTests/EngineTests.swift:12: error: -[CalcTests.EngineTests testAdd] : XCTAssertEqual failed: ("3") is not equal to ("5")
            Test Case '-[CalcTests.EngineTests testAdd]' failed (0.001 seconds).
            Test Suite 'All tests' failed at 2026-11-22 10:00:00.020.
            \t Executed 4 tests, with 1 failure (0 unexpected) in 0.020 (0.021) seconds
            ◇ Test run started.
            ✘ Test shows() recorded an issue at DisplayTests.swift:20:5: Expectation failed: display == "5"
            ✘ Test shows() failed after 0.001 seconds with 1 issue.
            ✘ Test run with 1 test in 0 suites failed after 0.001 seconds with 1 issue.

            """
        try stage(log, status: 1)
        let result = try await run("./swift test")
        XCTAssertTrue(result.lines.contains(#"- CalcTests.EngineTests/testAdd — XCTAssertEqual failed: ("3") is not equal to ("5") (Tests/CalcTests/EngineTests.swift:12)"#),
                      result.outcome.payload)
        XCTAssertTrue(result.lines.contains(#"- shows() — Expectation failed: display == "5" (Tests/CalcTests/DisplayTests.swift:20:5)"#),
                      result.outcome.payload)
        let pack = AgentHarnessRunMonitor.codeAround(errors: result.outcome.payload, policy: WorkspacePathPolicy(rootURL: root))
        XCTAssertEqual(pack.map { $0.components(separatedBy: "\n").first ?? "" },
                       ["Code around Tests/CalcTests/EngineTests.swift:12:", "Code around Tests/CalcTests/DisplayTests.swift:20:"])
        XCTAssertTrue(pack.first?.contains("12 |     // engine line 12") == true, pack.first ?? "")
        // The list is read back with its places, also a place with a space in it.
        let listed = TestFailureDigest.listed(in: "[exit status 1]\nFailed tests (2):\n- testA — boom (My Tests/A.swift:3)\n- testB (B.swift:4:2)")
        XCTAssertEqual(listed.failures.map(\.name), ["testA", "testB"])
        XCTAssertEqual(listed.failures.map(\.location), ["My Tests/A.swift:3", "B.swift:4:2"])
        XCTAssertEqual(listed.failures.first?.message, "boom")
    }

    /// A crash after an inner suite passed leaves no passing total in the result:
    /// the progress line and the finish line read a failed run, also from the
    /// run's own copy of the result.
    func testACrashedRunNeverReadsAsPassed() async throws {
        let log = """
            Test Suite 'All tests' started at 2026-11-22 10:00:00.000.
            Test Suite 'MathTests' started at 2026-11-22 10:00:00.000.
            Test Case '-[CalcTests.MathTests testOne]' started.
            Test Case '-[CalcTests.MathTests testOne]' passed (0.001 seconds).
            Test Suite 'MathTests' passed at 2026-11-22 10:00:00.010.
            \t Executed 3 tests, with 0 failures (0 unexpected) in 0.010 (0.011) seconds
            Test Case '-[CalcTests.EngineTests testDivide]' started.
            Fatal error: Division by zero
            error: Exited with unexpected signal code 5

            """
        try stage(log)
        let result = try await run("./swift test; echo done")
        XCTAssertTrue(result.lines[1].hasPrefix(TestFailureDigest.crashLead), result.outcome.payload)
        XCTAssertFalse(result.outcome.payload.contains("Executed 3 tests"), result.outcome.payload)
        let store = AgentRuntime.StateStore(state: AgentRuntime.AgentState(task: "Run the tests"))
        let stored = await store.record(AgentRuntime.ToolResult(
            callID: UUID(), toolName: TerminalToolbox.toolName, content: result.outcome.payload,
            error: .providerFailure("the command ended with exit status 1"), startedAt: .now, finishedAt: .now,
            attempt: 1, wasTruncated: false, outcomeKind: .failed, processMayHaveStarted: true))
        let copy = try XCTUnwrap(stored.toolHistory.last?.content)
        // Even with an inner suite's passing total left under it, the list wins.
        let withInnerTotal = result.outcome.payload + "\nExecuted 3 tests, with 0 failures"
        for content in [result.outcome.payload, copy, withInnerTotal] {
            var checks = AgentProgressLinePolicy.Checks()
            checks.consume(content)
            XCTAssertEqual(checks.tests, .init(passed: false), String(content.prefix(200)))
            XCTAssertEqual(AgentRuntime.TerminalVerificationOutput.classify(content), .init(kind: .test, passed: false),
                           String(content.prefix(200)))
            XCTAssertTrue(TestFailureDigest.leads(content), String(content.prefix(200)))
        }
    }

    /// "TESTS OK" and "BUILD OK" count only right under the status line, where the
    /// terminal puts them; a program that prints the words proves nothing.
    func testSummaryWordsCountOnlyUnderTheStatusLine() {
        let printed = "[exit status 0]\nhello\nTESTS OK: 3 passed (0.1 s)\nBUILD OK (1.00 s, 0 warnings)\nFull command output: /x/1.log"
        XCTAssertNil(TestFailureDigest.runnerVerdict(printed))
        XCTAssertNil(AgentRuntime.TerminalVerificationOutput.classify(printed))
        var checks = AgentProgressLinePolicy.Checks()
        checks.consume(printed)
        XCTAssertNil(checks.tests)
        XCTAssertNil(checks.build)
        XCTAssertNil(TestFailureDigest.runnerVerdict("TESTS OK: 3 passed (0.1 s)\n"), "A raw log has no status line")

        let tests = "[exit status 0]\nTESTS OK: 3 passed (0.1 s)\nFull command output: /x/1.log"
        let build = "[tool-result ref=x status=completed digest=y]\n[exit status 0]\nBUILD OK (1.00 s, 0 warnings)\nFull command output: /x/2.log"
        XCTAssertEqual(TestFailureDigest.runnerVerdict(tests), .passed)
        XCTAssertEqual(AgentRuntime.TerminalVerificationOutput.classify(tests), .init(kind: .test, passed: true))
        XCTAssertEqual(AgentRuntime.TerminalVerificationOutput.classify(build), .init(kind: .build, passed: true))
        checks = AgentProgressLinePolicy.Checks()
        checks.consume(tests)
        checks.consume(build)
        XCTAssertEqual(checks.tests, .init(passed: true))
        XCTAssertEqual(checks.build, .init(passed: true))
    }

    // MARK: read_file

    /// `read_file` → at most 200 numbered lines and "file has N lines" with where
    /// to go on; an explicit range reads as asked.
    func testReadFileShowsTwoHundredLinesAndTheLengthOfTheFile() async throws {
        try write("notes.txt", (1...523).map { "note \($0)" }.joined(separator: "\n") + "\n")
        let files = AgentToolbox(root: root, requestApproval: { _, _ in true }, onEvent: { _, _, _, _ in })
        let page = try await files.typedDispatch(name: "read_file", arguments: ["path": .string("notes.txt")])
        var lines = Lines(page.payload)
        XCTAssertEqual(lines.first, "[notes.txt · lines 1-200]")
        XCTAssertEqual(lines[1], "  1 | note 1")
        XCTAssertEqual(lines[200], "200 | note 200")
        XCTAssertEqual(lines.last, "… (more available; file has 523 lines; call read_file with start_line 201)")
        XCTAssertEqual(lines.count, 202)

        let rest = try await files.typedDispatch(name: "read_file",
            arguments: ["path": .string("notes.txt"), "start_line": .int(201), "line_count": .int(400)])
        lines = Lines(rest.payload)
        XCTAssertEqual(lines.first, "[notes.txt · lines 201-523]")
        XCTAssertEqual(lines.last, "[End of file]")

        let range = try await files.typedDispatch(name: "read_file",
            arguments: ["path": .string("notes.txt"), "start_line": .int(10), "line_count": .int(5)])
        XCTAssertEqual(range.payload, """
            [notes.txt · lines 10-14]
            10 | note 10
            11 | note 11
            12 | note 12
            13 | note 13
            14 | note 14
            … (more available; file has 523 lines; call read_file with start_line 15)
            """)

        // A file without a final newline counts its last line too; a short file is whole.
        try write("short.txt", "a\nb")
        let short = try await files.typedDispatch(name: "read_file", arguments: ["path": .string("short.txt")])
        XCTAssertEqual(short.payload, "[short.txt · lines 1-2]\n1 | a\n2 | b\n[End of file]")
        try write("open.txt", (1...250).map { "row \($0)" }.joined(separator: "\n"))
        let open = try await files.typedDispatch(name: "read_file", arguments: ["path": .string("open.txt")])
        XCTAssertEqual(open.payload.components(separatedBy: "\n").last,
                       "… (more available; file has 250 lines; call read_file with start_line 201)")
    }
}
