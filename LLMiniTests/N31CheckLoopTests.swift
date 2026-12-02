import Foundation
import MLXLMCommon
import XCTest
@testable import LLMini

private actor N31Outcomes {
    private var queue: [AgentRuntime.ToolOutcome] = []
    func push(_ outcome: AgentRuntime.ToolOutcome) { queue.append(outcome) }
    func next() -> AgentRuntime.ToolOutcome { queue.isEmpty ? .success("") : queue.removeFirst() }
}

/// N31 Part C. A failed test run says first what failed, a crashed test
/// process is called a crash, and the same kind of check failing three times
/// in a row earns one notice.
final class N31CheckLoopTests: XCTestCase {
    private static let calculatorAssertions = #"""
        #expect(engine.displayValue == "6")  // 5 × 2 = 10... wait no
        // Actually: 5 was entered, + selected, 3 entered, then × replaces +
        // So it's 5 × 2 = 10
        // Let me reconsider: the display should show "10"
        #expect(engine.displayValue == "10")
        """#

    private func temporaryWorkspace() throws -> WorkspacePathPolicy {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("n31-test-source-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        addTeardownBlock { try FileManager.default.removeItem(at: root) }
        return WorkspacePathPolicy(rootURL: root)
    }

    @discardableResult
    private func writeSource(_ source: String, at path: String, in workspace: WorkspacePathPolicy) throws -> URL {
        let file = workspace.workspaceRoot.appendingPathComponent(path)
        try FileManager.default.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
        try source.write(to: file, atomically: true, encoding: .utf8)
        return file
    }

    func testCalculatorFailureRecordSurvivesResumeAndReachesBothInterventions() async throws {
        let workspace = try temporaryWorkspace()
        try writeSource(String(repeating: "\n", count: 93) + "func testOperationReplacement() {\n"
            + Self.calculatorAssertions + "\n}\n", at: "Tests/CalcCoreTests/CalcEngineTests.swift", in: workspace)
        let task = AgentRuntime.AgentState(task: "Build the calculator with sequential evaluation")
        let monitor = AgentHarnessRunMonitor(runID: UUID(), owner: UUID(), policy: nil, environment: [:])
        let test = AgentRuntime.ToolCall(name: "terminal", arguments: ["command": .string("swift test")])
        let edit = AgentRuntime.ToolCall(name: "edit_file", arguments: ["path": .string("Sources/CalcCore/CalcEngine.swift")])
        let start = Date()
        func result(for call: AgentRuntime.ToolCall, output: String, failed: Bool) -> AgentRuntime.ToolResult {
            .init(callID: call.id, toolName: call.name, content: output, error: failed ? .providerFailure("exit 1") : nil,
                  startedAt: start, finishedAt: start, attempt: 1, wasTruncated: false,
                  outcomeKind: failed ? .failed : .succeeded, processMayHaveStarted: true)
        }
        let first = """
            [exit status 1]
            Failed tests (3):
            - testOperationReplacement() — Expectation failed: engine.displayValue == "6"; engine.displayValue → "16" (Tests/CalcCoreTests/CalcEngineTests.swift:95:9)
            - testSequentialMultipleOperations() — Expectation failed: engine.displayValue == "9"; engine.displayValue → "12" (Tests/CalcCoreTests/CalcEngineTests.swift:81:9)
            - testDecimalAfterOperation() — Expectation failed: engine.displayValue == "1.5"; engine.displayValue → "5" (Tests/CalcCoreTests/CalcEngineTests.swift:455:9)
            """
        let second = """
            [exit status 1]
            Failed tests (2):
            - testOperationReplacement() — Expectation failed: engine.displayValue == "10"; engine.displayValue → "6" (Tests/CalcCoreTests/CalcEngineTests.swift:99:9)
            - testSequentialMultipleOperations() — Expectation failed: engine.displayValue == "9"; engine.displayValue → "5" (Tests/CalcCoreTests/CalcEngineTests.swift:81:9)
            """
        let store = AgentRuntime.StateStore(state: task)
        let failed = await store.recordToolExecution(result(for: test, output: first, failed: true), call: test, forTaskID: task.id,
            workspacePolicy: workspace)
        let resumedState = try JSONDecoder().decode(AgentRuntime.AgentState.self, from: JSONEncoder().encode(failed.state))
        monitor.seedFailedTests(try XCTUnwrap(resumedState.failedTestRunRecord))
        let resumed = AgentRuntime.StateStore(state: resumedState)
        let paths = ["Sources/CalcCore/CalcEngine.swift", "Tests/CalcCoreTests/CalcEngineTests.swift"]
        let changes = paths.map { MutationReceipt(callID: edit.id, relativePath: $0, previousContents: Data("a".utf8),
                                                  resultingContents: Data("b".utf8)) }
        _ = await resumed.recordToolExecution(result(for: edit, output: "OK", failed: false), call: edit,
            forTaskID: task.id, mutations: changes)
        _ = await resumed.recordToolExecution(result(for: edit, output: "Refused", failed: true), call: edit,
            forTaskID: task.id, mutations: changes)
        let red = await resumed.recordToolExecution(result(for: test, output: second, failed: true), call: test, forTaskID: task.id,
            workspacePolicy: workspace)
        let contradiction = #"testOperationReplacement expects both "6" and "10" from engine.displayValue: it cannot pass. Fix the test."#
        let restored = try JSONDecoder().decode(AgentRuntime.AgentState.self, from: JSONEncoder().encode(red.state))
        XCTAssertEqual(restored.failedTestRunRecord?.contradiction, contradiction)
        monitor.recordCall(test, result: red.result, failedTests: restored.failedTestRunRecord)
        let summary = "These tests have failed in 2 test runs in a row while the code was edited 1 times."
        for pass in 1...40 {
            let decision = monitor.passFinished(.init(passIndex: pass, kind: .step, ending: .calls, callCount: 1,
                answerText: "pass \(pass)", inspectionPassID: nil), recorder: nil)
            if pass == 20 {
                let warning = try XCTUnwrap(decision.instruction)
                XCTAssertTrue(warning.hasPrefix(AgentHarnessMessages.prefix + contradiction), warning)
                XCTAssertTrue(warning.contains(summary), warning)
                XCTAssertTrue(warning.contains(#"engine.displayValue == "10" (Tests/CalcCoreTests/CalcEngineTests.swift:99:9)"#), warning)
                XCTAssertTrue(warning.contains("testSequentialMultipleOperations()"), warning)
                XCTAssertFalse(warning.contains("testDecimalAfterOperation()"), warning)
            }
        }
        let reset = try XCTUnwrap(monitor.takeRebaseRequest())
        let note = try XCTUnwrap(reset.notes.first)
        XCTAssertTrue(note.hasPrefix(contradiction), note)
        XCTAssertTrue(note.contains("Before any edit, write one line per listed test giving what the task requires, what the test expects, and whether the test is right."), note)
        XCTAssertTrue(note.contains(summary), note)
        let sessionRecord = AgentSessionRecord.render(.init(), number: 1, planIsKept: false, notes: reset.notes)
        XCTAssertTrue(sessionRecord.contains(AgentSessionRecord.harnessNotesHeading + "\n- " + note), sessionRecord)
        XCTAssertEqual(monitor.phaseForGeneration(kind: .step, firstPass: false), .fix)
        monitor.noteRebase(requested: reset)
        XCTAssertEqual(monitor.phaseForGeneration(kind: .step, firstPass: false), .plan)
        XCTAssertNil(monitor.intercept(edit))
        let green = await resumed.recordToolExecution(result(for: test,
            output: "[exit status 0]\nTESTS OK: 3 passed", failed: false), call: test, forTaskID: task.id)
        XCTAssertNil(green.state.failedTestRunRecord)
    }

    func testMultipleAssertionsInOneRunAndXCTestAssertionsSurviveTheDigest() throws {
        let raw = """
            ✘ Test testOperationReplacement() recorded an issue at CalcEngineTests.swift:99:9: Expectation failed: (engine.displayValue → "6") == "10"
            ✘ Test testOperationReplacement() recorded an issue at CalcEngineTests.swift:95:9: Expectation failed: engine.displayValue == "6"; engine.displayValue → "16"
            /tmp/CalcEngineTests.swift:44: error: -[CalcTests testValue] : XCTAssertEqual failed: ("a") is not equal to ("b") - diagnostic
            """
        let report = try XCTUnwrap(TestFailureDigest.report(in: raw))
        XCTAssertEqual(report.failures.first?.expectations.map(\.value), [#""10""#, #""6""#])
        var record = FailedTestRunRecord()
        record.recordFailure(report.failures)
        XCTAssertNil(record.contradiction, "Runner output without source does not prove a contradiction")
        XCTAssertTrue(record.details.contains(#"CalcTests/testValue — XCTAssertEqual failed: ("a") is not equal to ("b") (CalcEngineTests.swift:44)"#))
        XCTAssertEqual(record.tests.first?.runs, 1)

        record.recordFailure((0..<80).map { .init(name: "test\($0)") })
        XCTAssertEqual(record.tests.count, 64)
        XCTAssertTrue(record.details.isEmpty, "The newly failing cases were absent from the first red run")
        var capped = FailedTestRunRecord()
        capped.recordFailure((0..<9).map { .init(name: "testValue", message: "Expectation failed: value == \($0)") })
        XCTAssertEqual(capped.tests.first?.expectations.count, 4)
        XCTAssertEqual(capped.tests.first?.expectations.last?.value, "8")
        var listing = FailedTestRunRecord()
        listing.recordFailure((0..<8).map { .init(name: "test\($0)") })
        XCTAssertEqual(listing.details.count, 7)
        XCTAssertFalse(FailedTestRunRecord.isTestPath("Sources/Latest.swift"))
        XCTAssertTrue(FailedTestRunRecord.isTestPath("CalcCoreTests/Special.swift"))
    }

    func testContradictionRequiresTwoMatchingAssertionsWithoutInterveningWork() throws {
        let workspace = try temporaryWorkspace()
        let changing = #"""
            engine.inputDigit(5)
            #expect(engine.displayValue == "5")
            engine.inputDigit(3)
            #expect(engine.displayValue == "53")
            """#
        try writeSource(changing, at: "Tests/Changing.swift", in: workspace)
        try writeSource(Self.calculatorAssertions, at: "Tests/First.swift", in: workspace)
        try writeSource(Self.calculatorAssertions, at: "Tests/Second.swift", in: workspace)
        let blocked = workspace.workspaceRoot.appendingPathComponent("Tests/Unreadable.swift")
        try FileManager.default.createSymbolicLink(at: blocked,
            withDestinationURL: workspace.workspaceRoot.appendingPathComponent("Tests/Unreachable.swift"))
        XCTAssertThrowsError(try workspace.readFile(at: "Tests/Unreadable.swift", maximumBytes: 512 * 1_024))
        let assertions = Self.calculatorAssertions.split(separator: "\n")
        try writeSource("\(assertions.first!)\n" + String(repeating: "\n", count: 300) + "\(assertions.last!)\n",
            at: "Tests/Far.swift", in: workspace)
        try writeSource(Self.calculatorAssertions + "\n//" + String(repeating: "x", count: 512 * 1_024),
            at: "Tests/Large.swift", in: workspace)

        func record(_ first: String, _ second: String, values: (String, String) = ("6", "10")) throws -> FailedTestRunRecord {
            let output = """
                ✘ Test testOperationReplacement() recorded an issue at \(second): Expectation failed: engine.displayValue == "\(values.1)"
                ✘ Test testOperationReplacement() recorded an issue at \(first): Expectation failed: engine.displayValue == "\(values.0)"
                """
            let digest = try XCTUnwrap(TestFailureDigest.report(in: output))
            var proof = TestFailureSourceProof(workspace: workspace)
            var record = FailedTestRunRecord()
            record.recordFailure(digest.failures) { proof.orderedValues($0, $1) }
            return record
        }
        let positive = try record("First.swift:1:9", "First.swift:5:9")
        XCTAssertEqual(positive.contradiction, #"testOperationReplacement expects both "6" and "10" from engine.displayValue: it cannot pass. Fix the test."#)
        let sequential = try record("Tests/Changing.swift:2:9", "Tests/Changing.swift:4:9", values: ("5", "53"))
        XCTAssertNil(sequential.contradiction)
        XCTAssertTrue(sequential.details.contains { $0.contains("testOperationReplacement()") })
        XCTAssertNil(try record("Tests/First.swift:1:9", "Tests/Second.swift:5:9").contradiction)
        XCTAssertNil(try record("Tests/Unreadable.swift:1:9", "Tests/Unreadable.swift:5:9").contradiction)
        XCTAssertNil(try record("Tests/Far.swift:1:9", "Tests/Far.swift:302:9").contradiction)
        XCTAssertNil(try record("Tests/Large.swift:1:9", "Tests/Large.swift:5:9").contradiction)
        XCTAssertNil(try record("Tests/First.swift:1:9", "Tests/First.swift:5:9", values: ("6", "12")).contradiction)

        let middle = ["/* A multiline comment", "   with a second line */", "", "#require(engine.isReady)",
                      #"XCTAssertEqual(engine.status, "idle )")  // another assertion"#]
        func writeWithMiddle(_ lines: [String], at path: String) throws {
            try writeSource(([String(assertions.first!)] + lines + [String(assertions.last!)]).joined(separator: "\n"), at: path, in: workspace)
        }
        try writeWithMiddle(middle, at: "Tests/Checks.swift")
        XCTAssertEqual(try record("Tests/Checks.swift:1:9", "Tests/Checks.swift:7:9").contradiction, positive.contradiction)
        try writeWithMiddle(["#expect(engine.isReady); engine.inputDigit(3)"], at: "Tests/TrailingWork.swift")
        XCTAssertNil(try record("Tests/TrailingWork.swift:1:9", "Tests/TrailingWork.swift:3:9").contradiction)
        try writeWithMiddle(["#expect(engine.inputDigit(3) != nil)"], at: "Tests/AssertedCall.swift")
        XCTAssertNil(try record("Tests/AssertedCall.swift:1:9", "Tests/AssertedCall.swift:3:9").contradiction)
        try writeSource("/*\n" + Self.calculatorAssertions + "\n*/", at: "Tests/Commented.swift", in: workspace)
        XCTAssertNil(try record("Tests/Commented.swift:2:9", "Tests/Commented.swift:6:9").contradiction)
    }

    // MARK: What a failed run says first

    private static let swiftTesting = """
        Building for debugging...
        [5/5] Linking CalculatorPackageTests
        Build complete! (2.31s)
        Test Suite 'All tests' started at 2001-01-01 00:00:01.001.
        Test Suite 'All tests' passed at 2001-01-01 00:00:01.002.
        \t Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
        ◇ Test run started.
        ↳ Testing Library Version: 6.2 (arm64e-apple-macos14.0)
        ◇ Suite CalculatorEngineTests started.
        ◇ Test addition() started.
        ✔ Test addition() passed after 0.001 seconds.
        ◇ Test "Division by zero shows an error" started.
        ✘ Test "Division by zero shows an error" recorded an issue at CalculatorEngineTests.swift:42:9: Expectation failed: (engine.display → "inf") == "Error"
        ✘ Test "Division by zero shows an error" failed after 0.002 seconds with 1 issue.
        ◇ Test percent(_:) started.
        ◇ Test case passing 1 argument value → 50 to percent(_:) started.
        ✘ Test percent(_:) recorded an issue with 1 argument value → 50 at CalculatorEngineTests.swift:58:5: Expectation failed: (engine.value → 50.0) == 0.5
        ✘ Test case passing 1 argument value → 50 to percent(_:) failed after 0.001 seconds with 1 issue.
        ✘ Test percent(_:) failed after 0.002 seconds with 1 issue.
        ◇ Test clear() started.
        ✘ Test clear() recorded an issue at CalculatorEngineTests.swift:70:5: Caught error: unexpectedState
        ✘ Test clear() failed after 0.001 seconds with 1 issue.
        ✘ Suite CalculatorEngineTests failed after 0.006 seconds with 3 issues.
        ✘ Test run with 4 tests in 1 suite failed after 0.006 seconds with 3 issues.
        error: fatalError

        """

    private static let xctest = """
        Test Suite 'All tests' started at 2001-01-01 00:00:02.001.
        Test Suite 'CalculatorPackageTests.xctest' started at 2001-01-01 00:00:02.002.
        Test Suite 'CalculatorTests' started at 2001-01-01 00:00:02.002.
        Test Case '-[CalculatorTests.CalculatorTests testAddition]' started.
        Test Case '-[CalculatorTests.CalculatorTests testAddition]' passed (0.001 seconds).
        Test Case '-[CalculatorTests.CalculatorTests testDivision]' started.
        /Users/example/Calc/Tests/CalculatorTests/CalculatorTests.swift:25: error: -[CalculatorTests.CalculatorTests testDivision] : XCTAssertEqual failed: ("2.0") is not equal to ("2.5")
        /Users/example/Calc/Tests/CalculatorTests/CalculatorTests.swift:26: error: -[CalculatorTests.CalculatorTests testDivision] : XCTAssertTrue failed
        Test Case '-[CalculatorTests.CalculatorTests testDivision]' failed (0.002 seconds).
        Test Case '-[CalculatorTests.CalculatorTests testPercent]' started.
        /Users/example/Calc/Tests/CalculatorTests/CalculatorTests.swift:40: error: -[CalculatorTests.CalculatorTests testPercent] : failed: caught error: "The operation couldn’t be completed."
        Test Case '-[CalculatorTests.CalculatorTests testPercent]' failed (0.001 seconds).
        Test Suite 'CalculatorTests' failed at 2001-01-01 00:00:02.003.
        \t Executed 3 tests, with 3 failures (0 unexpected) in 0.004 (0.006) seconds

        """

    private static let pytest = """
        ============================= test session starts ==============================
        platform darwin -- Python 3.11.9, pytest-8.3.3, pluggy-1.5.0
        rootdir: /Users/example/wordstat
        collected 5 items

        tests/test_stats.py ..F.F                                                [100%]

        =================================== FAILURES ===================================
        _______________________________ test_word_count ________________________________

            def test_word_count():
        >       assert count_words("a b  c") == 3
        E       assert 4 == 3
        E        +  where 4 = count_words('a b  c')

        tests/test_stats.py:12: AssertionError
        _____________________________ TestReport.test_top ______________________________

        self = <test_stats.TestReport object at 0x104f3a1d0>

            def test_top(self):
        >       assert top("a a b", 1) == [("a", 2)]
        E       TypeError: top() takes 1 positional argument but 2 were given

        tests/test_stats.py:30: TypeError
        =========================== short test summary info ============================
        FAILED tests/test_stats.py::test_word_count - assert 4 == 3
        FAILED tests/test_stats.py::TestReport::test_top - TypeError: top() takes 1 positional argument but 2 were given
        ========================= 2 failed, 3 passed in 0.04s ==========================

        """

    /// A runner that crashes in a test produces a partial output stream.
    private static let crash = """
        Building for debugging...
        Build complete! (1.02s)
        Test Suite 'All tests' started at 2001-01-01 00:00:03.001.
        Test Suite 'CalculatorPackageTests.xctest' started at 2001-01-01 00:00:03.002.
        Test Suite 'CalculatorTests' started at 2001-01-01 00:00:03.002.
        Test Case '-[CalculatorTests.CalculatorTests testAddition]' started.
        Test Case '-[CalculatorTests.CalculatorTests testAddition]' passed (0.001 seconds).
        Test Case '-[CalculatorTests.CalculatorTests testDivideByZero]' started.
        Swift/IntegerTypes.swift:8835: Fatal error: Double value cannot be converted to Int64 because it is either infinite or NaN
        error: Exited with unexpected signal code 5

        """

    private static let swiftTestingCrash = """
        ◇ Test run started.
        ◇ Suite EngineTests started.
        ◇ Test formatsWholeNumbers() started.
        Calculator/Engine.swift:88: Fatal error: Double value cannot be converted to Int64 because it is either infinite or NaN
        error: Exited with unexpected signal code 5

        """

    private static let passingWithAFatalWord = """
        Test Case '-[LogTests.LogTests testMessage]' started.
        logged: Fatal error: disk full (expected by this test)
        Test Case '-[LogTests.LogTests testMessage]' passed (0.001 seconds).
        \t Executed 1 test, with 0 failures (0 unexpected) in 0.001 (0.001) seconds

        """

    func testAFailedRunNamesItsFailingTestsWithTheirFirstMessageInEveryFramework() {
        XCTAssertEqual(TestFailureDigest.summary(of: Self.swiftTesting), """
            Failed tests (3):
            - "Division by zero shows an error" — Expectation failed: (engine.display → "inf") == "Error" (CalculatorEngineTests.swift:42:9)
            - percent(_:) — Expectation failed: (engine.value → 50.0) == 0.5 (CalculatorEngineTests.swift:58:5)
            - clear() — Caught error: unexpectedState (CalculatorEngineTests.swift:70:5)
            """)
        // XCTest: the first assertion of each test, with the file it is in.
        XCTAssertEqual(TestFailureDigest.summary(of: Self.xctest), """
            Failed tests (2):
            - CalculatorTests.CalculatorTests/testDivision — XCTAssertEqual failed: ("2.0") is not equal to ("2.5") (CalculatorTests.swift:25)
            - CalculatorTests.CalculatorTests/testPercent — failed: caught error: "The operation couldn’t be completed." (CalculatorTests.swift:40)
            """)
        // pytest: the node ids a single test can be run by.
        XCTAssertEqual(TestFailureDigest.summary(of: Self.pytest), """
            Failed tests (2):
            - tests/test_stats.py::test_word_count — assert 4 == 3
            - tests/test_stats.py::TestReport::test_top — TypeError: top() takes 1 positional argument but 2 were given
            """)
        // … and its traceback sections when the short summary was cut off.
        let withoutSummary = Self.pytest.components(separatedBy: "=========================== short test summary info")[0]
        XCTAssertEqual(TestFailureDigest.summary(of: withoutSummary + "2 failed, 3 passed in 0.04s\n"), """
            Failed tests (2):
            - test_word_count — assert 4 == 3
            - TestReport.test_top — TypeError: top() takes 1 positional argument but 2 were given
            """)
        // Colour codes and Windows line ends do not hide a failure.
        let coloured = Self.xctest.replacingOccurrences(of: "\n", with: "\r\n")
            .replacingOccurrences(of: "Test Case '-[CalculatorTests.CalculatorTests testDivision]' failed",
                                  with: "\u{1B}[31mTest Case '-[CalculatorTests.CalculatorTests testDivision]' failed\u{1B}[0m")
        XCTAssertEqual(TestFailureDigest.report(in: coloured)?.failures.map(\.name),
                       ["CalculatorTests.CalculatorTests/testDivision", "CalculatorTests.CalculatorTests/testPercent"])
        // A run with nothing to report gets no summary at all.
        XCTAssertNil(TestFailureDigest.summary(of: "Test Case '-[A.A testOne]' started.\nTest Case '-[A.A testOne]' passed (0.001 seconds).\n"))
        XCTAssertNil(TestFailureDigest.summary(of: "========================= 5 passed in 0.04s =========================\n"))
        XCTAssertNil(TestFailureDigest.summary(of: ""))
    }

    func testACrashedTestProcessIsNamedAsACrashWithTheLineThatReportsIt() throws {
        XCTAssertEqual(TestFailureDigest.summary(of: Self.crash), """
            The test process crashed. This is a crash, not a count of failing tests: the tests after it did not run.
            Reported by: Swift/IntegerTypes.swift:8835: Fatal error: Double value cannot be converted to Int64 because it is either infinite or NaN
            Running when it crashed: CalculatorTests.CalculatorTests/testDivideByZero
            """)
        XCTAssertEqual(TestFailureDigest.summary(of: Self.swiftTestingCrash), """
            The test process crashed. This is a crash, not a count of failing tests: the tests after it did not run.
            Reported by: Calculator/Engine.swift:88: Fatal error: Double value cannot be converted to Int64 because it is either infinite or NaN
            Running when it crashed: formatsWholeNumbers()
            """)
        // The signal alone is enough when the process printed nothing useful.
        XCTAssertEqual(TestFailureDigest.summary(of: "started\n", terminationSignal: 11),
            "The test process crashed (signal 11). This is a crash, not a count of failing tests: the tests after it did not run.")
        // Tests that had already failed are still listed after the crash.
        let failedThenCrashed = Self.xctest.components(separatedBy: "Test Suite 'CalculatorTests' failed")[0]
            + "Test Case '-[CalculatorTests.CalculatorTests testClear]' started.\nFatal error: Index out of range\nerror: Exited with unexpected signal code 5\n"
        let report = try XCTUnwrap(TestFailureDigest.report(in: failedThenCrashed))
        XCTAssertTrue(report.crashed)
        XCTAssertEqual(report.crashLine, "Fatal error: Index out of range")
        XCTAssertEqual(report.unfinished, ["CalculatorTests.CalculatorTests/testClear"])
        XCTAssertEqual(report.failures.count, 2)
        XCTAssertTrue(TestFailureDigest.text(report).hasPrefix("The test process crashed."))
        // A passing test that only prints the words is not a crash.
        XCTAssertNil(TestFailureDigest.summary(of: Self.passingWithAFatalWord))
    }

    func testTheSummaryIsBoundedAndStandsRightUnderTheStatusLine() throws {
        var log = ""
        for index in 1...40 {
            log += "Test Case '-[Suite.Suite test\(index)]' started.\n"
            log += "/tmp/Tests/Suite.swift:\(index): error: -[Suite.Suite test\(index)] : XCTAssertEqual failed: "
                + String(repeating: "x", count: 600) + "\n"
            log += "Test Case '-[Suite.Suite test\(index)]' failed (0.001 seconds).\n"
        }
        let summary = try XCTUnwrap(TestFailureDigest.summary(of: log))
        let filters = AgentHarnessConfiguration.default.outputFilters
        XCTAssertEqual(filters.failingTests, 10)
        XCTAssertEqual(filters.failingTestBytes, 3_000)
        XCTAssertLessThanOrEqual(summary.utf8.count, filters.failingTestBytes)
        XCTAssertTrue(summary.hasPrefix("Failed tests (40):\n- Suite.Suite/test1 — XCTAssertEqual failed: "), summary)
        // Whole entries only, and the rest counted: nothing is cut in the middle of a message.
        let entries = summary.components(separatedBy: "\n")
        let named = entries.filter { $0.hasPrefix("- Suite.Suite/test") }
        XCTAssertGreaterThanOrEqual(named.count, 3)
        XCTAssertTrue(named.allSatisfy { $0.hasSuffix(")") }, summary)
        XCTAssertEqual(entries.last, "…and \(40 - named.count) more.")
        XCTAssertEqual(TestFailureDigest.report(in: log)?.failures.first?.message?.count, 240, "One message cannot crowd out the names")
        // Fewer, shorter failures show the count of the rest.
        var short = ""
        for index in 1...15 { short += "Test Case '-[S.S t\(index)]' failed (0.001 seconds).\n" }
        let listed = try XCTUnwrap(TestFailureDigest.summary(of: short)).components(separatedBy: "\n")
        XCTAssertEqual(listed.count, 12)
        XCTAssertEqual(listed.first, "Failed tests (15):")
        XCTAssertEqual(listed[10], "- S.S/t10")
        XCTAssertEqual(listed.last, "…and 5 more.")

        let payload = "[exit status 1]\nraw line one\nraw line two"
        let led = TestFailureDigest.leading("Failed tests (1):\n- a", in: payload)
        XCTAssertEqual(led, "[exit status 1]\nFailed tests (1):\n- a\nraw line one\nraw line two")
        XCTAssertTrue(TestFailureDigest.leads(led))
        XCTAssertFalse(TestFailureDigest.leads(payload))
        XCTAssertFalse(TestFailureDigest.leads("[exit status 0]\nok\nFailed tests (1): quoted from a log"))
        XCTAssertEqual(TestFailureDigest.leading("Failed tests (1):\n- a", in: "[exit status 1]"), "[exit status 1]\nFailed tests (1):\n- a")
    }

    func testTheTerminalLeadsAFailedTestRunWithWhatFailedAndNamesACrash() async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("n31-terminal-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let workspace = root.resolvingSymlinksInPath()
        // A stand-in for the test runner: it prints a recorded log and exits as the real one did.
        func stage(_ output: String, status: Int) throws {
            try Data(output.utf8).write(to: workspace.appendingPathComponent("output.txt"))
            let script = workspace.appendingPathComponent("pytest")
            try Data("#!/bin/sh\ncat output.txt\nexit \(status)\n".utf8).write(to: script)
            try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: script.path)
        }
        let toolbox = TerminalToolbox(policy: WorkspacePathPolicy(rootURL: workspace),
            runner: try XCTUnwrap(TerminalRunner.bundledIfAvailable(), "The bundled helper is required"),
            requestApproval: { _, _ in true }, onEvent: { _, _, _, _ in })
        func run(_ command: String) async throws -> (outcome: AgentRuntime.ToolOutcome, lines: [String]) {
            let outcome = try await toolbox.typedDispatch(arguments: ["command": .string(command)])
            return (outcome, outcome.payload.components(separatedBy: "\n"))
        }

        try stage(Self.pytest, status: 1)
        let failed = try await run("./pytest tests")
        XCTAssertEqual(failed.outcome.kind, .failed)
        XCTAssertEqual(Array(failed.lines.prefix(4)), ["[exit status 1]", "Failed tests (2):",
            "- tests/test_stats.py::test_word_count — assert 4 == 3",
            "- tests/test_stats.py::TestReport::test_top — TypeError: top() takes 1 positional argument but 2 were given"],
            failed.outcome.payload)
        XCTAssertTrue(failed.outcome.payload.contains("short test summary info"), "The log follows unchanged")

        // The terminal's pipefail keeps a piped run failing, with the same lead.
        let piped = try await run("./pytest tests 2>&1 | cat")
        XCTAssertEqual(piped.outcome.kind, .failed)
        XCTAssertEqual(Array(piped.lines.prefix(2)), ["[exit status 1]", "Failed tests (2):"], piped.outcome.payload)
        // A command line that hides the status still reports what its output shows.
        let hidden = try await run("./pytest tests || true")
        XCTAssertEqual(hidden.outcome.kind, .succeeded)
        XCTAssertEqual(Array(hidden.lines.prefix(2)), ["[exit status 0]", "Failed tests (2):"], hidden.outcome.payload)
        XCTAssertTrue(TestFailureDigest.leads(hidden.outcome.payload))

        try stage(Self.crash, status: 1)
        let crashed = try await run("./pytest tests")
        XCTAssertEqual(Array(crashed.lines.prefix(4)), ["[exit status 1]",
            "The test process crashed. This is a crash, not a count of failing tests: the tests after it did not run.",
            "Reported by: Swift/IntegerTypes.swift:8835: Fatal error: Double value cannot be converted to Int64 because it is either infinite or NaN",
            "Running when it crashed: CalculatorTests.CalculatorTests/testDivideByZero"], crashed.outcome.payload)

        // A passing run and a command that is not a test run read as before.
        try stage("========================= 5 passed in 0.04s ==========================\n", status: 0)
        let passed = try await run("./pytest tests")
        XCTAssertEqual(passed.outcome.kind, .succeeded)
        XCTAssertFalse(passed.outcome.payload.contains("Failed tests"), passed.outcome.payload)
        XCTAssertFalse(TestFailureDigest.leads(passed.outcome.payload))
        try stage(Self.pytest, status: 1)
        let unrelated = try await run("cat output.txt; false")
        XCTAssertEqual(unrelated.outcome.kind, .failed)
        XCTAssertFalse(TestFailureDigest.leads(unrelated.outcome.payload), "Only a test command is read as a test run")
    }

    // MARK: The loop notice

    /// A failed run as the terminal reports it: the failed tests lead (review R4: a bare status is no evidence).
    private static func failed(_ run: Int, started: Bool = true) -> AgentRuntime.ToolOutcome {
        AgentRuntime.ToolOutcome(kind: .failed, payload: "[exit status 1]\nFailed tests (1):\n- CalcTests/testRun\(run)\nrun \(run): 3 tests failed\n",
            error: .providerFailure("the command ended with exit status 1"), processMayHaveStarted: started)
    }

    private static func passed(_ run: Int, payload: String? = nil) -> AgentRuntime.ToolOutcome {
        AgentRuntime.ToolOutcome(kind: .succeeded, payload: payload ?? "[exit status 0]\nrun \(run): all tests passed\n",
                                 error: nil, processMayHaveStarted: true)
    }

    /// A run whose only tool is a terminal that answers with the queued outcomes.
    private func terminal() throws -> (run: (String, AgentRuntime.ToolOutcome) async -> AgentRuntime.ToolResult,
                                       loop: AgentRuntime.AgentLoop) {
        let outcomes = N31Outcomes()
        let provider = AgentRuntime.ClosureToolProvider(definitions: [
            .init(name: TerminalToolbox.toolName, description: "Command",
                  arguments: ["command": .init(kind: .string, isRequired: true)], permission: .processExecution),
        ]) { _, _ in await outcomes.next() }
        let state = AgentRuntime.AgentState(task: "Make the tests pass")
        let loop = AgentRuntime.AgentLoop(toolRuntime: try .init(providers: [provider]), initialState: state)
        let context = AgentRuntime.ToolExecutionContext(taskID: state.id)
        return ({ command, outcome in
            await outcomes.push(outcome)
            return await loop.execute(.init(name: TerminalToolbox.toolName, arguments: ["command": .string(command)]),
                                      context: context)
        }, loop)
    }

    private static func noticed(_ result: AgentRuntime.ToolResult) -> Bool { result.content.contains("Check loop:") }

    func testThreeFailingTestRunsEarnExactlyOneNoticeOnTheThirdAndAPassResetsIt() async throws {
        XCTAssertEqual(AgentDiscipline.failingChecks, 3)
        let (run, loop) = try terminal()
        var results: [AgentRuntime.ToolResult] = []
        for index in 1...5 { results.append(await run("swift test", Self.failed(index))) }
        XCTAssertEqual(results.map(Self.noticed), [false, false, true, false, false], "One notice per streak, on the third failure")
        let notice = AgentCheckDiscipline.notice(kind: "test", failures: 3)
        XCTAssertEqual(results[2].content, "[exit status 1]\nFailed tests (1):\n- CalcTests/testRun3\nrun 3: 3 tests failed\n\n" + notice,
                       "The output is still there, the notice after it")
        XCTAssertTrue(notice.hasPrefix("Check loop: this is failing test run 3 in a row. Stop rewriting files. Read the first failure reported above"), notice)
        XCTAssertTrue(notice.contains("fix that one cause with edit_file"), notice)
        XCTAssertTrue(notice.contains("then run only that test"), notice)
        XCTAssertEqual(results[2].outcomeKind, .failed)

        // A passing run ends the streak; the next three failures are a new one.
        let passing = await run("swift test", Self.passed(6))
        XCTAssertFalse(Self.noticed(passing))
        var second: [AgentRuntime.ToolResult] = []
        for index in 7...9 { second.append(await run("swift test", Self.failed(index))) }
        XCTAssertEqual(second.map(Self.noticed), [false, false, true])

        let snapshot = await loop.productionSnapshot()
        let saved = try XCTUnwrap(snapshot)
        XCTAssertEqual(saved.executionTrace.map(\.summary).filter { $0.hasPrefix("check loop notice") },
                       ["check loop notice: kind=test failures=3", "check loop notice: kind=test failures=3"])
        // The run record keeps the result the model read.
        XCTAssertEqual(saved.toolHistory.filter { $0.loopReminderSuffixStorage?.contains("Check loop:") == true }.count, 2)
    }

    func testAStreakBelongsToOneKindOfCheckAndOnlyRealVerdictsCount() async throws {
        let (run, _) = try terminal()
        // Different commands, the same kind of check: one streak. A failing build between them neither counts nor resets.
        let first = await run("swift test", Self.failed(1))
        let second = await run("swift test --filter CalculatorTests", Self.failed(2))
        let build = await run("swift build", Self.failed(3))
        let listing = await run("ls Sources", Self.failed(4))
        let third = await run("xcodebuild test -scheme Calculator", Self.failed(5))
        XCTAssertEqual([first, second, build, listing].map(Self.noticed), [false, false, false, false])
        XCTAssertTrue(third.content.contains("Check loop: this is failing test run 3 in a row."), third.content)
        // The builds are their own streak, with advice for a build.
        let secondBuild = await run("swift build", Self.failed(6))
        let thirdBuild = await run("xcodebuild build -scheme Calculator", Self.failed(7))
        XCTAssertFalse(Self.noticed(secondBuild))
        XCTAssertTrue(thirdBuild.content.hasSuffix("\n" + AgentCheckDiscipline.notice(kind: "build", failures: 3)), thirdBuild.content)
        XCTAssertTrue(thirdBuild.content.contains("Read the first error above"), thirdBuild.content)
        // A command that is not a check never earns a notice, however often it fails.
        for index in 8...12 {
            let other = await run("cat missing-\(index).txt", Self.failed(index))
            XCTAssertFalse(Self.noticed(other))
        }

        // A run that was declined, timed out or never started says nothing about the tests.
        let (again, _) = try terminal()
        _ = await again("swift test", Self.failed(1))
        _ = await again("swift test", Self.failed(2))
        let declined = await again("swift test", .declined("The user declined the operation"))
        let timedOut = await again("swift test", .timedOut(120, payload: "Error: timed out"))
        let notStarted = await again("swift test", Self.failed(3, started: false))
        XCTAssertEqual([declined, timedOut, notStarted].map(Self.noticed), [false, false, false])
        let stillThird = await again("swift test", Self.failed(4))
        XCTAssertTrue(Self.noticed(stillThird), "Neither a pass nor a failure: the streak stands where it was")

        // A command line that hides the status (`|| true`); what the result leads with decides.
        let (piped, _) = try terminal()
        var pipedResults: [AgentRuntime.ToolResult] = []
        for index in 1...3 {
            pipedResults.append(await piped("swift test 2>&1 || true",
                Self.passed(index, payload: "[exit status 0]\nFailed tests (2):\n- a — run \(index)\n- b\nraw tail \(index)\n")))
        }
        XCTAssertEqual(pipedResults.map(Self.noticed), [false, false, true])
        var builds: [AgentRuntime.ToolResult] = []
        for index in 1...3 {
            builds.append(await piped("swift build 2>&1 || true",
                Self.passed(index, payload: "[exit status 0]\nBuild failed: 1 error in 1 file (attempt \(index))\n")))
        }
        XCTAssertEqual(builds.map(Self.noticed), [false, false, true])
        XCTAssertTrue(builds[2].content.contains("failing build 3 in a row"))
    }

    func testAStreakAndItsNoticeSurviveARestartOfTheRun() throws {
        var streaks = AgentCheckFailureStreaks()
        XCTAssertNil(streaks.record(kind: "test", failed: true))
        XCTAssertNil(streaks.record(kind: "test", failed: true))
        var resumed = try JSONDecoder().decode(AgentCheckFailureStreaks.self, from: JSONEncoder().encode(streaks))
        XCTAssertEqual(resumed, streaks)
        XCTAssertEqual(resumed.record(kind: "test", failed: true), AgentCheckDiscipline.notice(kind: "test", failures: 3))
        var later = try JSONDecoder().decode(AgentCheckFailureStreaks.self, from: JSONEncoder().encode(resumed))
        XCTAssertNil(later.record(kind: "test", failed: true), "The notice of a streak is not repeated after Resume")
        XCTAssertNil(later.record(kind: "test", failed: false))
        XCTAssertEqual(later.failures(of: "test"), 0, "A pass ends the streak")
        XCTAssertNil(later.record(kind: "test", failed: true))
        XCTAssertNil(later.record(kind: "test", failed: true))
        XCTAssertNotNil(later.record(kind: "test", failed: true), "A new streak earns its own notice")

        // The whole run state carries it.
        var state = AgentRuntime.AgentState(task: "Make the tests pass")
        state.checkFailureStreaksStorage = streaks
        let decoded = try JSONDecoder().decode(AgentRuntime.AgentState.self, from: JSONEncoder().encode(state))
        XCTAssertEqual(decoded.checkFailureStreaksStorage, streaks)
        // A run saved before this build has no streaks and reads as before.
        let plain = try JSONDecoder().decode(AgentRuntime.AgentState.self,
            from: JSONEncoder().encode(AgentRuntime.AgentState(task: "Old run")))
        XCTAssertNil(plain.checkFailureStreaksStorage)
        XCTAssertNil(plain.planReplacedReasoningPendingStorage)
    }

    func testAStreakContinuesAcrossAParentAndTheChildItDelegatedTheFailureTo() async throws {
        func result(_ run: Int, failed: Bool) -> (call: AgentRuntime.ToolCall, result: AgentRuntime.ToolResult) {
            let call = AgentRuntime.ToolCall(name: TerminalToolbox.toolName, arguments: ["command": .string("swift test")])
            let now = Date()
            return (call, AgentRuntime.ToolResult(callID: call.id, toolName: call.name,
                content: failed ? "[exit status 1]\nFailed tests (1):\n- CalcTests/testRun\(run)\nrun \(run) failed\n"
                    : "[exit status 0]\nrun \(run) passed\n",
                error: failed ? .providerFailure("the command ended with exit status 1") : nil, startedAt: now, finishedAt: now,
                attempt: 1, wasTruncated: false, outcomeKind: failed ? .failed : .succeeded,
                providerWasInvoked: true, processMayHaveStarted: true))
        }
        let parentState = AgentRuntime.AgentState(task: "Build the calculator")
        let parent = AgentRuntime.StateStore(state: parentState)
        func record(_ store: AgentRuntime.StateStore, _ taskID: UUID, _ run: Int, failed: Bool = true) async
            -> (state: AgentRuntime.AgentState, result: AgentRuntime.ToolResult) {
            let entry = result(run, failed: failed)
            return await store.recordToolExecution(entry.result, call: entry.call, forTaskID: taskID)
        }
        // The parent fails twice and hands the failure to a child.
        _ = await record(parent, parentState.id, 1)
        let second = await record(parent, parentState.id, 2)
        XCTAssertFalse(Self.noticed(second.result))
        var childState = AgentRuntime.AgentState(task: "Fix the failing tests")
        childState.checkFailureStreaksStorage = second.state.checkFailureStreaksStorage?.inheritedByChild
        let child = AgentRuntime.StateStore(state: childState)
        // The child's first failing run is the third of the streak: it gets the notice.
        let third = await record(child, childState.id, 3)
        XCTAssertTrue(third.result.content.contains("Check loop: this is failing test run 3 in a row."), third.result.content)
        let fourth = await record(child, childState.id, 4)
        XCTAssertFalse(Self.noticed(fourth.result))
        // Back in the parent the streak goes on with the child's count; the
        // parent's own transcript was not told, so it is told once (review R3).
        let adopted = await parent.recordSubagentWork(fourth.state)
        XCTAssertEqual(adopted.checkFailureStreaksStorage?.failures(of: "test"), 4)
        let fifth = await record(parent, parentState.id, 5)
        XCTAssertTrue(fifth.result.content.contains("Check loop: this is failing test run 5 in a row."), fifth.result.content)
        let sixth = await record(parent, parentState.id, 6)
        XCTAssertFalse(Self.noticed(sixth.result), "Once per transcript and streak")

        // A child that makes the tests pass ends the streak for the parent too.
        var fixerState = AgentRuntime.AgentState(task: "Fix the failing tests again")
        fixerState.checkFailureStreaksStorage = fifth.state.checkFailureStreaksStorage?.inheritedByChild
        let fixer = AgentRuntime.StateStore(state: fixerState)
        let green = await record(fixer, fixerState.id, 6, failed: false)
        _ = await parent.recordSubagentWork(green.state)
        var afterFix: [Bool] = []
        for run in 7...9 { afterFix.append(Self.noticed(await record(parent, parentState.id, run + 1).result)) }
        XCTAssertEqual(afterFix, [false, false, true])

        // A child that ran no check leaves the parent's streak alone.
        let idle = AgentRuntime.AgentState(task: "Read a file")
        let untouched = await parent.recordSubagentWork(idle)
        XCTAssertNotNil(untouched.checkFailureStreaksStorage)
    }

    // MARK: Review 1

    private static func check(_ command: String, run: Int, failed: Bool,
                              content: String? = nil, receipt: AgentRuntime.ProjectCommandReceipt? = nil)
        -> (call: AgentRuntime.ToolCall, result: AgentRuntime.ToolResult) {
        let call = AgentRuntime.ToolCall(name: TerminalToolbox.toolName, arguments: ["command": .string(command)])
        let now = Date()
        let text = content ?? (failed ? "[exit status 1]\nFailed tests (1):\n- CalcTests/testRun\(run) — boom\nlog \(run)\n"
                                      : "[exit status 0]\nrun \(run) passed\n")
        return (call, AgentRuntime.ToolResult(callID: call.id, toolName: call.name, content: text,
            error: failed ? .providerFailure("the command ended with exit status 1") : nil, startedAt: now, finishedAt: now,
            attempt: 1, wasTruncated: false, outcomeKind: failed ? .failed : .succeeded, projectCommandReceipt: receipt,
            providerWasInvoked: true, processMayHaveStarted: true))
    }

    private static func record(_ store: AgentRuntime.StateStore, _ entry: (call: AgentRuntime.ToolCall, result: AgentRuntime.ToolResult))
        async -> (state: AgentRuntime.AgentState, result: AgentRuntime.ToolResult) {
        await store.recordToolExecution(entry.result, call: entry.call, forTaskID: UUID())
    }

    /// R3 and R12: each transcript is told once, whichever was told first; the trace has the real count.
    func testEachTranscriptIsToldOnceWhetherTheParentOrItsChildWasToldFirst() async throws {
        // The parent is told, then delegates: the child has not been told.
        let parent = AgentRuntime.StateStore(state: AgentRuntime.AgentState(task: "Build the calculator"))
        var told: [Bool] = []
        for run in 1...3 { told.append(Self.noticed(await Self.record(parent, Self.check("swift test", run: run, failed: true)).result)) }
        XCTAssertEqual(told, [false, false, true])
        var childState = AgentRuntime.AgentState(task: "Fix the failing tests")
        childState.checkFailureStreaksStorage = await parent.snapshot().checkFailureStreaksStorage?.inheritedByChild
        let child = AgentRuntime.StateStore(state: childState)
        let fourth = await Self.record(child, Self.check("swift test", run: 4, failed: true))
        XCTAssertTrue(fourth.result.content.contains("Check loop: this is failing test run 4 in a row."), fourth.result.content)
        let fifth = await Self.record(child, Self.check("swift test", run: 5, failed: true))
        XCTAssertFalse(Self.noticed(fifth.result))
        XCTAssertEqual(fifth.state.executionTrace.map(\.summary).filter { $0.hasPrefix("check loop notice") },
                       ["check loop notice: kind=test failures=4"], "The trace writes the count the notice was given at")
        let back = await parent.recordSubagentWork(fifth.state)
        XCTAssertEqual(back.executionTrace.map(\.summary).filter { $0.hasPrefix("check loop notice") },
                       ["check loop notice: kind=test failures=3", "check loop notice: kind=test failures=4 in=child"])
        _ = await parent.recordSubagentWork(fifth.state)
        let sixth = await Self.record(parent, Self.check("swift test", run: 6, failed: true))
        XCTAssertFalse(Self.noticed(sixth.result), "The parent was told about this streak already")
        XCTAssertEqual(sixth.state.executionTrace.map(\.summary).filter { $0.hasPrefix("check loop notice") }.count, 2,
                       "A child state handed back twice is copied once")

        // The child is told first: back in the parent, the parent is told on its next failure.
        let other = AgentRuntime.StateStore(state: AgentRuntime.AgentState(task: "Build the calculator"))
        for run in 1...2 { _ = await Self.record(other, Self.check("swift test", run: run, failed: true)) }
        var secondChild = AgentRuntime.AgentState(task: "Fix the failing tests")
        secondChild.checkFailureStreaksStorage = await other.snapshot().checkFailureStreaksStorage?.inheritedByChild
        let helper = AgentRuntime.StateStore(state: secondChild)
        let third = await Self.record(helper, Self.check("swift test", run: 3, failed: true))
        XCTAssertTrue(Self.noticed(third.result))
        _ = await other.recordSubagentWork(third.state)
        let parentFourth = await Self.record(other, Self.check("swift test", run: 4, failed: true))
        XCTAssertTrue(parentFourth.result.content.contains("Check loop: this is failing test run 4 in a row."), parentFourth.result.content)
        let parentFifth = await Self.record(other, Self.check("swift test", run: 5, failed: true))
        XCTAssertFalse(Self.noticed(parentFifth.result))

        // A child that passed and began a new streak: the parent's notice belonged to the old one.
        let third3 = AgentRuntime.StateStore(state: AgentRuntime.AgentState(task: "Build the calculator"))
        for run in 1...3 { _ = await Self.record(third3, Self.check("swift test", run: run, failed: true)) }
        var fixer = AgentRuntime.AgentState(task: "Fix it")
        fixer.checkFailureStreaksStorage = await third3.snapshot().checkFailureStreaksStorage?.inheritedByChild
        let fixing = AgentRuntime.StateStore(state: fixer)
        _ = await Self.record(fixing, Self.check("swift test", run: 4, failed: false))
        var last = await Self.record(fixing, Self.check("swift test", run: 5, failed: true))
        for run in 6...7 { last = await Self.record(fixing, Self.check("swift test", run: run, failed: true)) }
        _ = await third3.recordSubagentWork(last.state)
        let eighth = await Self.record(third3, Self.check("swift test", run: 8, failed: true))
        XCTAssertTrue(Self.noticed(eighth.result), "A new streak is told in the parent too")
    }

    /// R4: only a check the app saw fail counts.
    func testOnlyAChecksOwnFailureCountsTowardsALoop() async throws {
        func verdict(_ entry: (call: AgentRuntime.ToolCall, result: AgentRuntime.ToolResult)) -> String {
            AgentCheckDiscipline.verdict(call: entry.call, result: entry.result).map { "\($0.kind) \($0.failed ? "failed" : "passed")" } ?? "none"
        }
        func receipt(_ action: String, status: Int32) -> AgentRuntime.ProjectCommandReceipt {
            .init(commandKind: "terminal", action: action, packageManifestPath: nil, testFilter: nil,
                  processExitStatus: status, terminationSignal: nil, executedTests: nil, passedTests: nil)
        }
        // A clean build piped into grep: grep found nothing and failed the line.
        let grep = Self.check(#"swift build 2>&1 | grep -E "error|warning:""#, run: 1, failed: true, content: "[exit status 1]\n")
        XCTAssertEqual(verdict(grep), "none")
        // A program that exits non-zero by design, run by swift run or after swiftc.
        let run = Self.check("swift run wordstat missing.txt", run: 1, failed: true,
            content: "[exit status 1]\nBuilding for debugging...\nBuild complete!\nerror: missing.txt: no such file\n",
            receipt: receipt("build", status: 1))
        XCTAssertEqual(verdict(run), "none")
        let built = Self.check("swiftc main.swift -o app && ./app", run: 1, failed: true,
            content: "[exit status 1]\nusage: app NUMBER\n", receipt: receipt("build", status: 1))
        XCTAssertEqual(verdict(built), "none")
        // The app's own evidence still counts, also for those lines.
        let broken = Self.check("swift run wordstat", run: 1, failed: true,
            content: "[exit status 1]\nBuild failed: 1 error in 1 file. Diagnostic groups:\nSources/main.swift:3:5: error: x\n",
            receipt: receipt("build", status: 1))
        XCTAssertEqual(verdict(broken), "build failed")
        // A strict receipt for a plain build is the build's failure, parsed errors or not (a linker error).
        let linker = Self.check("swift build", run: 1, failed: true, content: "[exit status 1]\nld: symbol(s) not found\n",
            receipt: receipt("build", status: 1))
        XCTAssertEqual(verdict(linker), "build failed")
        // A run that built and ran its program cleanly proves the build.
        let ran = Self.check("swift run wordstat sample.txt", run: 1, failed: false, content: "[exit status 0]\nwords: 3\n",
            receipt: receipt("build", status: 0))
        XCTAssertEqual(verdict(ran), "build passed")

        // Four clean builds through grep and three programs that exit 1 earn no notice …
        let store = AgentRuntime.StateStore(state: AgentRuntime.AgentState(task: "Build the tool"))
        var told: [Bool] = []
        for _ in 1...4 { told.append(Self.noticed(await Self.record(store, grep).result)) }
        for entry in [run, built, run] { told.append(Self.noticed(await Self.record(store, entry).result)) }
        XCTAssertEqual(told, Array(repeating: false, count: 7))
        let buildFailures = await store.snapshot().checkFailureStreaksStorage?.failures(of: "build") ?? 0
        XCTAssertEqual(buildFailures, 0)
        // … three failing builds do.
        var builds: [Bool] = []
        for _ in 1...3 { builds.append(Self.noticed(await Self.record(store, broken).result)) }
        XCTAssertEqual(builds, [false, false, true])
    }

    private static let passingButNoisy = """
        ============================= test session starts ==============================
        collected 3 items

        tests/test_report.py ...                                                 [100%]
        parsed: error: Exited with unexpected signal code 11
        expected message: zsh: abort      ./tool
        FAILED tests/test_x.py::test_a - sample line from a fixture
        ============================== 3 passed in 0.02s ===============================

        """

    /// R10: a run that passed is never reported as failed or crashed, whatever its tests print.
    func testAPassingRunIsNeverReportedFailedWhateverItPrints() async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("n31-r10-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let workspace = root.resolvingSymlinksInPath()
        func stage(_ output: String, status: Int) throws {
            try Data(output.utf8).write(to: workspace.appendingPathComponent("output.txt"))
            let script = workspace.appendingPathComponent("pytest")
            try Data("#!/bin/sh\ncat output.txt\nexit \(status)\n".utf8).write(to: script)
            try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: script.path)
        }
        let toolbox = TerminalToolbox(policy: WorkspacePathPolicy(rootURL: workspace),
            runner: try XCTUnwrap(TerminalRunner.bundledIfAvailable(), "The bundled helper is required"),
            requestApproval: { _, _ in true }, onEvent: { _, _, _, _ in })
        func run(_ command: String) async throws -> AgentRuntime.ToolOutcome {
            try await toolbox.typedDispatch(arguments: ["command": .string(command)])
        }
        try stage(Self.passingButNoisy, status: 0)
        XCTAssertEqual(TestFailureDigest.runnerVerdict(Self.passingButNoisy), .passed)
        for command in ["./pytest tests", "./pytest tests 2>&1 | cat", "./pytest tests || true", "./pytest tests; echo done"] {
            let outcome = try await run(command)
            XCTAssertEqual(outcome.kind, .succeeded, command)
            XCTAssertFalse(TestFailureDigest.leads(outcome.payload), command + "\n" + outcome.payload)
            XCTAssertFalse(outcome.payload.contains("crashed"), command)
        }
        // A hidden status with the runner's own failing summary is still reported.
        let failingSummary = Self.passingButNoisy.replacingOccurrences(of: "3 passed", with: "1 failed, 2 passed")
        try stage(failingSummary, status: 0)
        for command in ["./pytest tests || true", "./pytest tests; echo done"] {
            let outcome = try await run(command)
            XCTAssertTrue(TestFailureDigest.leads(outcome.payload), command + "\n" + outcome.payload)
        }
        let unhidden = try await run("./pytest tests")
        XCTAssertFalse(TestFailureDigest.leads(unhidden.payload), "Status 0 not hidden: the process status decides")
        // A failed run names its failures; lines a test printed mid-line are not a crash.
        try stage(Self.xctest.replacingOccurrences(of: "Test Case '-[CalculatorTests.CalculatorTests testPercent]' started.",
            with: "Test Case '-[CalculatorTests.CalculatorTests testPercent]' started.\nparsed: error: Exited with unexpected signal code 11\n"
                + "expected message: zsh: abort      ./tool"), status: 1)
        let failed = try await run("./pytest tests")
        XCTAssertTrue(failed.payload.hasPrefix("[exit status 1]\nFailed tests (2):"), failed.payload)
        XCTAssertTrue(failed.payload.contains("- CalculatorTests.CalculatorTests/testPercent"), failed.payload)
        XCTAssertFalse(failed.payload.contains("crashed"), failed.payload)
        // The masking test.
        XCTAssertTrue(TerminalVerificationClassifier.masksTestStatus("swift test || true"))
        XCTAssertTrue(TerminalVerificationClassifier.masksTestStatus("cd App && swift test 2>&1 | tail -5; echo done"))
        XCTAssertTrue(TerminalVerificationClassifier.masksTestStatus("swift test &"))
        XCTAssertFalse(TerminalVerificationClassifier.masksTestStatus("swift test 2>&1 | tail -40"))
        XCTAssertFalse(TerminalVerificationClassifier.masksTestStatus("swift build && swift test"))
        XCTAssertFalse(TerminalVerificationClassifier.masksTestStatus("cd App; swift test"))
        XCTAssertFalse(TerminalVerificationClassifier.masksTestStatus("swift test 2>&1 | grep -E 'passed|failed'"))
        XCTAssertFalse(TerminalVerificationClassifier.masksTestStatus("echo 'swift test; true'"))
    }

    /// R10: Python's unittest is read like the other runners.
    func testPythonUnittestOutputIsReadToo() throws {
        let log = """
            F.E
            ======================================================================
            ERROR: test_divide (test_calc.CalcTests.test_divide)
            ----------------------------------------------------------------------
            Traceback (most recent call last):
              File "/p/test_calc.py", line 9, in test_divide
                divide(1, 0)
              File "/p/calc.py", line 4, in divide
                return a / b
            ZeroDivisionError: division by zero

            ======================================================================
            FAIL: test_add (test_calc.CalcTests)
            ----------------------------------------------------------------------
            Traceback (most recent call last):
              File "/p/test_calc.py", line 5, in test_add
                self.assertEqual(add(1, 2), 4)
            AssertionError: 3 != 4

            ----------------------------------------------------------------------
            Ran 3 tests in 0.001s

            FAILED (failures=1, errors=1)

            """
        XCTAssertEqual(TestFailureDigest.summary(of: log), """
            Failed tests (2):
            - test_calc.CalcTests.test_divide — ZeroDivisionError: division by zero (calc.py:4)
            - test_calc.CalcTests.test_add — AssertionError: 3 != 4 (test_calc.py:5)
            """)
        XCTAssertEqual(TestFailureDigest.runnerVerdict(log), .failed)
        XCTAssertEqual(TestFailureDigest.runnerVerdict("..\n----------------------------------------------------------------------\nRan 2 tests in 0.000s\n\nOK\n"), .passed)
        XCTAssertNil(TestFailureDigest.summary(of: "..\n----------------------------------------------------------------------\nRan 2 tests in 0.000s\n\nOK\n"))
        XCTAssertEqual(TestFailureDigest.runnerVerdict(Self.xctest), .failed)
        XCTAssertEqual(TestFailureDigest.runnerVerdict(Self.swiftTesting), .failed)
        XCTAssertEqual(TestFailureDigest.runnerVerdict(Self.pytest), .failed)
        XCTAssertNil(TestFailureDigest.runnerVerdict("Building for debugging...\nerror: no such module 'X'\n"))
    }

    // MARK: A zero-test footer does not indicate success

    /// A clipped terminal result can retain XCTest's empty footer while losing
    /// Swift Testing's summary. It must not reset the failing-run count.
    static let headCutSwiftTesting = """
        [exit status 0]
        Building for debugging...
        Build complete! (0.17 sec)
        Test Suite 'All tests' started at 2001-01-01 00:00:04.001.
        Test Suite 'All tests' passed at 2001-01-01 00:00:04.001.
        \t Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
        ◇ Test run started.
        ↳ Testing Library Version: 2403
        ↳ Target Platform: arm64e-apple-macos14.0
        ◇ Suite CalculatorTests started.
        ◇ Test testSubtraction() started.
        ◇ Test testDivision() started.
        ✘ Test testDivision() recorded an issue at CalculatorTests.swift:55:9: Expectation failed: state.displayText == "2.5"
        ↳ state.displayText == "2.5" → false
        ↳   state.displayText → "0"
        ✘ Test testSubtraction() recorded an issue at CalculatorTests.swift:31:9: Expectation failed: state.displayText == "2"
        ↳ state.displayText == "2" → false
        ↳   state.displayText → "-8"
        ✔ Test testToggleSign() passed after 0.001 seconds.
        TEST_EXIT:
        """

    func testARunOfNoTestsIsNoVerdictAndACutRunWithFailedTestsFailed() async throws {
        func verdict(_ entry: (call: AgentRuntime.ToolCall, result: AgentRuntime.ToolResult)) -> String {
            AgentCheckDiscipline.verdict(call: entry.call, result: entry.result).map { "\($0.kind) \($0.failed ? "failed" : "passed")" } ?? "none"
        }
        // The clipped output names failed tests and omits the total.
        XCTAssertEqual(TestFailureDigest.runnerVerdict(Self.headCutSwiftTesting), .failed)
        let clipped = Self.check(#"swift test 2>&1 | head -80; echo "TEST_EXIT: ${pipestatus[0]}""#, run: 1, failed: false,
                              content: Self.headCutSwiftTesting)
        XCTAssertEqual(verdict(clipped), "test failed")
        // Cut before any test finished: XCTest's empty total alone proves nothing.
        let empty = """
            [exit status 0]
            Build complete! (0.17 sec)
            Test Suite 'All tests' passed at 2001-01-01 00:00:04.001.
            \t Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds
            ◇ Test run started.
            ◇ Test testSubtraction() started.
            """
        XCTAssertNil(TestFailureDigest.runnerVerdict(empty))
        XCTAssertEqual(verdict(Self.check("swift test 2>&1 | head -6; echo done", run: 1, failed: false, content: empty)), "none")
        XCTAssertNil(TestFailureDigest.runnerVerdict("◇ Test run started.\n✔ Test run with 0 tests passed after 0.001 seconds.\n"))
        XCTAssertNil(TestFailureDigest.passSummary(of: empty))
        // A whole Swift Testing run still passes with XCTest's empty total above it.
        let whole = empty + "\n✔ Test testSubtraction() passed after 0.001 seconds.\n✔ Test run with 35 tests passed after 0.012 seconds.\n"
        XCTAssertEqual(TestFailureDigest.runnerVerdict(whole), .passed)
        XCTAssertEqual(verdict(Self.check("swift test; echo done", run: 1, failed: false, content: whole)), "test passed")
        // XCTest's own failed case without its total.
        XCTAssertEqual(TestFailureDigest.runnerVerdict("Test Case '-[CalcTests testAdd]' failed (0.001 seconds).\n"), .failed)
    }

    /// A test's own output and an empty run yield no failure signal.
    func testOnlyTheRunnersOwnLinesFailARunAndAShownStatusIsBelieved() async throws {
        func verdict(_ entry: (call: AgentRuntime.ToolCall, result: AgentRuntime.ToolResult)) -> String {
            AgentCheckDiscipline.verdict(call: entry.call, result: entry.result).map { "\($0.kind) \($0.failed ? "failed" : "passed")" } ?? "none"
        }
        // A test's own output that only sounds like the runner.
        let chatty = """
            [exit status 0]
            Test login failed after 3 attempts
            ✔ Test loginRetries() passed after 0.004 seconds.
            ✔ Test run with 4 tests passed after 0.012 seconds.
            """
        XCTAssertEqual(TestFailureDigest.runnerVerdict(chatty), .passed)
        XCTAssertEqual(verdict(Self.check("swift test; echo done", run: 1, failed: false, content: chatty)), "test passed")
        // pytest: an expected failure belongs to a passing run.
        XCTAssertEqual(TestFailureDigest.runnerVerdict("===== 5 passed, 1 xfailed in 0.12s =====\n"), .passed)
        XCTAssertEqual(TestFailureDigest.runnerVerdict("===== 5 passed, 1 failed in 0.12s =====\n"), .failed)
        XCTAssertEqual(TestFailureDigest.runnerVerdict("===== 2 errors in 0.12s =====\n"), .failed)
        // A line that shows its status and exits zero is believed, whatever a test printed.
        let shown = "[exit status 0]\n✘ Test flaky() recorded an issue at T.swift:3:5: retried\n✔ Test run with 4 tests passed after 0.012 seconds.\n"
        XCTAssertEqual(verdict(Self.check("swift test", run: 1, failed: false, content: shown)), "test passed")
        // An emptied test file: the run exits zero and executed nothing. No verdict, with or without a pipe.
        let nothing = "[exit status 0]\nTest Suite 'All tests' passed at 2001-01-01 00:00:04.001.\n\t Executed 0 tests, with 0 failures (0 unexpected) in 0.000 (0.001) seconds\n"
        XCTAssertTrue(TestFailureDigest.ranNoTests(nothing))
        XCTAssertEqual(verdict(Self.check("swift test 2>&1 | tail -5", run: 1, failed: false, content: nothing)), "none")
        XCTAssertEqual(verdict(Self.check("swift test", run: 1, failed: false, content: nothing)), "none")
        XCTAssertFalse(TestFailureDigest.ranNoTests("[exit status 0]\nTESTS OK: 24 passed (1.2 s)\n"))
        XCTAssertFalse(TestFailureDigest.ranNoTests(nothing + "✔ Test run with 35 tests passed after 0.012 seconds.\n"))
    }

    // MARK: Review 2

    /// S4: the runner's own summary counts a failure a pipe kept; a hidden status proves a pass only with it.
    func testTheRunnersSummaryDecidesWhenTheLineHidesTheListOrTheStatus() async throws {
        func verdict(_ entry: (call: AgentRuntime.ToolCall, result: AgentRuntime.ToolResult)) -> String {
            AgentCheckDiscipline.verdict(call: entry.call, result: entry.result).map { "\($0.kind) \($0.failed ? "failed" : "passed")" } ?? "none"
        }
        let tailed = Self.check("swift test 2>&1 | tail -3", run: 1, failed: true,
            content: "[exit status 1]\n\t Executed 28 tests, with 11 failures (0 unexpected) in 0.120 (0.122) seconds\n")
        XCTAssertEqual(verdict(tailed), "test failed")
        let swiftTesting = Self.check("swift test 2>&1 | tail -2", run: 1, failed: true,
            content: "[exit status 1]\n✘ Test run with 28 tests in 3 suites failed after 0.4 seconds with 11 issues.\n")
        XCTAssertEqual(verdict(swiftTesting), "test failed")
        let silent = Self.check("swift test 2>&1 | tail -1", run: 1, failed: true, content: "[exit status 1]\n")
        XCTAssertEqual(verdict(silent), "none", "A bare status is still no evidence")
        // A hidden status: a pass needs the runner's word.
        let hidden = Self.check("swift test || true", run: 1, failed: false, content: "[exit status 0]\nBuild complete!\n")
        XCTAssertEqual(verdict(hidden), "none")
        let hiddenPass = Self.check("swift test; echo done", run: 1, failed: false,
            content: "[exit status 0]\n\t Executed 3 tests, with 0 failures (0 unexpected) in 0.1 (0.1) seconds\ndone\n")
        XCTAssertEqual(verdict(hiddenPass), "test passed")
        let plain = Self.check("swift test", run: 1, failed: false, content: "[exit status 0]\nBuild complete!\n")
        XCTAssertEqual(verdict(plain), "test passed", "A status that is not hidden is the run's own")
        // So a streak goes on through a hidden-status run that proves nothing.
        let store = AgentRuntime.StateStore(state: AgentRuntime.AgentState(task: "Make the tests pass"))
        var told: [Bool] = []
        for entry in [tailed, hidden, tailed, hidden, tailed] { told.append(Self.noticed(await Self.record(store, entry).result)) }
        XCTAssertEqual(told, [false, false, false, false, true])
    }

    /// S5: unittest's message is the exception line after the last frame, not the diff below it.
    func testUnittestNamesTheExceptionNotTheDiffUnderIt() {
        let log = """
            FE
            ======================================================================
            FAIL: test_list (test_calc.CalcTests.test_list)
            ----------------------------------------------------------------------
            Traceback (most recent call last):
              File "/p/test_calc.py", line 7, in test_list
                self.assertEqual([1, 2], [1, 3])
            AssertionError: Lists differ: [1, 2] != [1, 3]

            First differing element 1:
            2
            3

            - [1, 2]
            ?     ^

            + [1, 3]
            ?     ^

            ======================================================================
            ERROR: test_divide (test_calc.CalcTests.test_divide)
            ----------------------------------------------------------------------
            Traceback (most recent call last):
              File "/p/test_calc.py", line 9, in test_divide
                divide(1, 0)
              File "/p/calc.py", line 4, in divide
                return a / b
                       ~~^~~
            ZeroDivisionError: division by zero

            During handling of the above exception, another exception occurred:

            Traceback (most recent call last):
              File "/p/test_calc.py", line 11, in test_divide
                raise ValueError("bad input")
            ValueError: bad input

            ----------------------------------------------------------------------
            Ran 2 tests in 0.001s

            FAILED (failures=1, errors=1)

            """
        XCTAssertEqual(TestFailureDigest.summary(of: log), """
            Failed tests (2):
            - test_calc.CalcTests.test_list — AssertionError: Lists differ: [1, 2] != [1, 3] (test_calc.py:7)
            - test_calc.CalcTests.test_divide — ValueError: bad input (test_calc.py:11)
            """)
    }
}
