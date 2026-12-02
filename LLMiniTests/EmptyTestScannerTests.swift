import Foundation
import MLXLMCommon
import XCTest
@testable import LLMini

final class EmptyTestScannerTests: XCTestCase {
    func testRun151Fixtures() {
        XCTAssertEqual(EmptyTestScanner.names(in: Self.calculator, path: "Tests/CalculatorCoreTests.swift"), [
            "operationReplacement", "decimalInput", "decimalWithIntegerPart", "noSecondDecimalPoint",
            "signTogglePositive", "signToggleBack", "backspace_removesDigit", "continuingAfterResult",
            "repeatedEqualsBehavior", "numericOverflowHandling", "noLeadingZeros", "leadingZerosMultiple", "justDecimalPoint",
        ])
        XCTAssertEqual(EmptyTestScanner.names(in: Self.requirements, path: "Tests/RequirementTests.swift"), [])
    }

    func testXCTestRequiresAnImportAndTypeScope() {
        let body = """
            func testFreeFunction() {}
            class Fixture: XCTestCase {
                func setUp() {}
                func tearDown() {}
                func helper() { func testLocal() {} }
                func testEmpty() {}
                func testWorks() { XCTAssertEqual(1, 1) }
                class func testTypeMethod() {}
            }
            """
        XCTAssertEqual(EmptyTestScanner.names(in: body + "\nimport XCTest", path: "Tests/Fixture.swift"), ["testEmpty", "testTypeMethod"])
        XCTAssertEqual(EmptyTestScanner.names(in: body, path: "Tests/Fixture.swift"), [])
    }

    func testCommentsRawStringsAndNestedFunctionsDoNotCreateChecksOrScopes() {
        let source = ####"""
            @Test("Example", arguments: [1, 2])
            func quoted(_ n: Int) {
                func testLocal() {}
                /* { /* Nested */ #expect(false) */
                // } XCTAssertEqual(1, 1)
                let name = "#require(false) }"
                let value = "\(String(describing: ["{", "}"]))"
                let raw = ##"A quote " and '}" and #expect(false)"##
                let lines = #"""
                    } { #expect(false)
                    \#(String("}"))
                    """#
            }

            @Test(.disabled("Waiting for inputs")) func ignored() {}
            @Suite(.disabled("Suite is disabled")) struct Disabled {
                @Test func ignoredInSuite() {}
            }
            @MainActor @Test func commentOnly() { /* nothing */ }
            """####
        XCTAssertEqual(EmptyTestScanner.names(in: source, path: "Tests/Fixture.swift"), ["quoted", "commentOnly"])
    }

    func testRecognizedChecksAndSameFileHelpers() {
        let source = """
            @Test func prefixHelper() { assertDisplay(1) }
            @Test func uppercasePrefix() { self.VeRiFyResult() }
            @Test func trailingClosureCheck() { checkOutput { 1 } }
            @Test func optionalCheck() { expectOutput?() }
            @Test func plainHelper() { self.compare() }
            @Test func plainClosureHelper() { compareClosure { 1 } }
            @Test func throwingCall() throws { try open() }
            @Test func forcedTry() { try! open() }
            @Test func optionalTry() { _ = try? open() }
            @Test func checkNameWithoutCall() { let checked = true }
            @Test func oneLevelOnly() { wrapper() }
            @Test func knownIssue() { withKnownIssue {} }
            @Test func confirmationCheck() { confirmation("called") { _ in } }
            @Test func issueRecord() { Issue.record("failure") }
            @Test func crashCheck() { fatalError("unreachable") }
            @Test func checkedPrecondition() { precondition(true) }
            @Test func xctUnwrapped() { XCTUnwrap(true) }
            @Test func assertionFailureCheck() { assertionFailure("unreachable") }
            @Test func assertCheck() { assert(true) }
            @Test func xctFailCheck() { XCTFail("unreachable") }
            @Test func xctExpectedFailureCheck() { XCTExpectFailure("known") }
            @Test func performanceCheck() { measure {} }
            func compare() { #expect(true) }
            func compareClosure(_ body: () -> Int) { #expect(body() == 1) }
            func wrapper() { compare() }
            """
        XCTAssertEqual(EmptyTestScanner.names(in: source, path: "Tests/Fixture.swift"),
                       ["optionalTry", "checkNameWithoutCall", "oneLevelOnly"])
    }

    func testFileLimitsAndLinearScan() {
        let line = "@Test func example() { /* no check */ }\n"
        let large = String(repeating: line, count: 400 * 1_024 / line.utf8.count)
        let start = ContinuousClock.now
        let names = EmptyTestScanner.names(in: large, path: "Tests/Large.swift")
        XCTAssertEqual(names.count, 400 * 1_024 / line.utf8.count)
        XCTAssertLessThan(start.duration(to: .now), .seconds(1))
        let oversized = String(repeating: line, count: 600 * 1_024 / line.utf8.count)
        XCTAssertTrue(EmptyTestScanner.names(in: oversized, path: "Tests/Oversized.swift").isEmpty)
        XCTAssertTrue(EmptyTestScanner.names(in: line, path: "Tests/example.py").isEmpty)
    }

    @MainActor
    func testGreenTerminalResultAddsTheNoteOnlyForThisRunsChangedTests() async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("empty-test-result-\(UUID())")
        let tests = root.appendingPathComponent("Tests")
        try FileManager.default.createDirectory(at: tests, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let changed = "Tests/CurrentTests.swift"
        let legacy = "Tests/LegacyTests.swift"
        try "@Test func first() {}\n@Test func second() {}\n@Test func third() {}".write(
            to: root.appendingPathComponent(changed), atomically: true, encoding: .utf8)
        try "@Test func legacy() {}".write(to: root.appendingPathComponent(legacy), atomically: true, encoding: .utf8)
        let swift = root.appendingPathComponent("swift")
        try "#!/bin/sh\nprintf '%s\n' '✔ Test run with 3 tests passed after 0.010 seconds.'\n".write(
            to: swift, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: swift.path)
        let run = UUID(), otherRun = UUID()
        let runner = try XCTUnwrap(TerminalRunner.bundledIfAvailable())
        let command: [String: JSONValue] = ["command": .string("./swift test")]
        let call = AgentRuntime.ToolCall(name: TerminalToolbox.toolName, arguments: command)
        let checkpoints = [
            FileCheckpointRecord(runIdentifier: run, relativePath: changed, changeKind: .created, resultingSHA256: "current"),
            FileCheckpointRecord(runIdentifier: otherRun, relativePath: legacy, changeKind: .created, resultingSHA256: "legacy"),
            FileCheckpointRecord(runIdentifier: run, relativePath: legacy, changeKind: .modified,
                                 previousSHA256: "legacy", resultingSHA256: "legacy"),
        ]
        let policy = WorkspacePathPolicy(rootURL: root.resolvingSymlinksInPath())
        let toolbox = TerminalToolbox(policy: policy, runner: runner, requestApproval: { _, _ in true },
            onEvent: { _, _, text, _ in XCTAssertFalse(text.contains("contain no assertion")) },
            changedTestPaths: { EmptyTestReport.changedPaths(in: checkpoints, runIdentifier: run.uuidString.lowercased()) })
        let outcome = try await toolbox.typedDispatch(arguments: command)
        let lines = outcome.payload.split(separator: "\n")
        XCTAssertEqual(outcome.kind, .succeeded)
        XCTAssertTrue(lines[1].hasPrefix("TESTS OK: 3 passed"))
        XCTAssertEqual(lines[2], "3 of the test functions written in this run contain no assertion, so they pass with any code: "
            + "first, second, third in Tests/CurrentTests.swift. Put the value the task requires into each (#expect(actual == expected)), then run the tests again.")
        XCTAssertEqual(TestFailureDigest.runnerVerdict(outcome.payload), .passed)
        XCTAssertEqual(AgentRuntime.TerminalVerificationOutput.classify(outcome.payload), .init(kind: .test, passed: true))
        let now = Date()
        let result = AgentRuntime.ToolResult(callID: call.id, toolName: call.name, content: outcome.payload,
            error: nil, startedAt: now, finishedAt: now, attempt: 1, wasTruncated: false,
            outcomeKind: outcome.kind, projectCommandReceipt: outcome.projectCommandReceipt)
        var state = AgentRuntime.AgentState(task: "Make the tests pass")
        state.failedTestRunRecord = FailedTestRunRecord()
        let store = AgentRuntime.StateStore(state: state)
        let green = await store.recordToolExecution(result, call: call, forTaskID: state.id)
        XCTAssertNil(green.state.failedTestRunRecord)

        var untouched = toolbox
        untouched.changedTestPaths = {
            EmptyTestReport.changedPaths(in: checkpoints, runIdentifier: UUID().uuidString.lowercased())
        }
        let untouchedOutcome = try await untouched.typedDispatch(arguments: command)
        XCTAssertEqual(untouchedOutcome.payload.split(separator: "\n").prefix(2), lines.prefix(2))
        XCTAssertFalse(untouchedOutcome.payload.contains("contain no assertion"))
    }

    func testWorkspaceScanCapsFilesAndDisplayedNames() throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("empty-test-bounds-\(UUID())")
        try FileManager.default.createDirectory(at: root.appendingPathComponent("Tests"), withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let paths = (0..<23).map { String(format: "Tests/Case%02d.swift", $0) }
        for (index, path) in paths.enumerated() {
            try "@Test func example\(index)() {}".write(to: root.appendingPathComponent(path), atomically: true, encoding: .utf8)
        }
        let policy = WorkspacePathPolicy(rootURL: root)
        let report = try XCTUnwrap(EmptyTestReport.scan(paths: paths.reversed(), in: policy))
        XCTAssertEqual(report.count, 20)
        XCTAssertTrue(report.note.contains("example11 in Tests/Case11.swift (+8 more)"))
        XCTAssertFalse(report.note.contains("example12"))
    }

    @MainActor
    func testFinishRemindersResetOnProgressSurviveResumeAndEventuallyAllowCompletion() async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("empty-test-finish-\(UUID())")
        try FileManager.default.createDirectory(at: root.appendingPathComponent("Tests"), withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let path = "Tests/CurrentTests.swift"
        let source = root.appendingPathComponent(path)
        try "@Test func first() {}\n@Test func second() {}\n@Test func third() {}".write(
            to: source, atomically: true, encoding: .utf8)
        let workspace = WorkspacePathPolicy(rootURL: root)
        let monitor = AgentHarnessRunMonitor(runID: UUID(), owner: UUID(), policy: workspace,
            environment: [:], logDirectory: root.appendingPathComponent("Log"))
        let toolRuntime = try AgentRuntime.ToolRuntime(providers: [])
        var loop = AgentRuntime.AgentLoop(toolRuntime: toolRuntime, initialState: .init(task: "Add and run calculator tests."))
        var reminders: [String] = []
        var answers = 0
        let adapter = AgentTurnAdapter(generate: { _ in
            answers += 1
            let text = "Calculator tests ran. Candidate finish \(answers)."
            return AgentTurnPassResult(transcriptText: text, visibleText: text, stop: .stop)
        }, apply: { action in
            guard case .planningInstruction(let text) = action else { return }
            reminders.append(text)
            let snapshot = await loop.productionSnapshot()
            let state = try XCTUnwrap(snapshot)
            switch reminders.count {
            case 1:
                XCTAssertEqual(state.emptyTestCompletionStorage, .init(count: 3, reminders: 1))
                try "@Test func first() { #expect(true) }\n@Test func second() { #expect(true) }\n@Test func third() {}"
                    .write(to: source, atomically: true, encoding: .utf8)
            case 2:
                XCTAssertEqual(state.emptyTestCompletionStorage, .init(count: 1, reminders: 1))
                let saved = try JSONDecoder().decode(AgentRuntime.AgentState.self, from: JSONEncoder().encode(state))
                loop = AgentRuntime.AgentLoop(toolRuntime: toolRuntime, initialState: saved)
            case 3:
                XCTAssertEqual(state.emptyTestCompletionStorage, .init(count: 1, reminders: 2))
            default:
                XCTFail("The finish should be accepted after two reminders at the same count")
                throw CancellationError()
            }
        }, finishPass: { _ in })
        let answer = try await AgentTurnDriver.run(profile: .parent(backend: .mlx), adapter: adapter,
            authority: AgentTurnAuthority(dispatch: { _ in XCTFail("No real tools expected"); return "" },
                planFinalReminder: {
                    let review = await loop.reviewEmptyTestCompletion(paths: [path], workspace: workspace)
                    monitor.log?.noteEmptyTestsAtFinish(review.remaining)
                    return review.reminder
                }, passFinished: { report in monitor.passFinished(report, recorder: nil) }
            ))
        XCTAssertEqual(answers, 4)
        XCTAssertTrue(answer.contains("finish 4"))
        XCTAssertEqual(reminders.count, 3)
        XCTAssertTrue(reminders[0].hasPrefix("Before finishing: 3 of the test functions"))
        XCTAssertTrue(reminders[0].contains("first, second, third in " + path))
        XCTAssertTrue(reminders[1].hasPrefix("Before finishing: 1 of the test functions"))
        XCTAssertTrue(reminders[1].contains("third in " + path))
        XCTAssertEqual(reminders[1], reminders[2])
        monitor.finish(status: "completed")
        let log = try XCTUnwrap(monitor.log)
        log.flush()
        let jsonl = try String(contentsOf: log.url, encoding: .utf8).split(separator: "\n")
        XCTAssertEqual(jsonl.filter { $0.contains("\"empty_tests\"") }.count, 1)
        let line = try XCTUnwrap(jsonl.last)
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        let summary = try decoder.decode(AgentPassLogSummary.self, from: Data(line.utf8))
        XCTAssertEqual(summary.emptyTests, 1)
        XCTAssertEqual(summary.status, "completed")
    }

    @MainActor
    func testUntouchedLegacyTestsDoNotAffectFinishOrLog() async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("empty-test-legacy-\(UUID())")
        try FileManager.default.createDirectory(at: root.appendingPathComponent("Tests"), withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let path = "Tests/LegacyTests.swift"
        try "@Test func legacy() {}".write(to: root.appendingPathComponent(path), atomically: true, encoding: .utf8)
        let checkpoint = FileCheckpointRecord(runIdentifier: UUID(), relativePath: path, changeKind: .created, resultingSHA256: "legacy")
        let paths = EmptyTestReport.changedPaths(in: [checkpoint], runIdentifier: UUID().uuidString.lowercased())
        let workspace = WorkspacePathPolicy(rootURL: root)
        XCTAssertTrue(paths.isEmpty)
        let loop = AgentRuntime.AgentLoop(toolRuntime: try AgentRuntime.ToolRuntime(providers: []),
            initialState: .init(task: "Update calculator UI."))
        let review = await loop.reviewEmptyTestCompletion(paths: paths, workspace: workspace)
        XCTAssertNil(review.reminder)
        XCTAssertNil(review.remaining)
        let snapshot = await loop.productionSnapshot()
        XCTAssertNil(snapshot?.emptyTestCompletionStorage)
        let monitor = AgentHarnessRunMonitor(runID: UUID(), owner: UUID(), policy: workspace,
            environment: [:], logDirectory: root.appendingPathComponent("Log"))
        let log = try XCTUnwrap(monitor.log)
        log.noteEmptyTestsAtFinish(review.remaining)
        monitor.finish(status: "completed")
        log.flush()
        XCTAssertFalse(try String(contentsOf: log.url, encoding: .utf8).contains("\"empty_tests\""))
    }

    // Source fixtures from the 23 Nov run and the lead's requirement checks.
    private static let calculator = ####"""
        import Testing
        @testable import CalculatorCore

        @Suite
        struct CalculatorCoreTests {

            // MARK: - Basic arithmetic operations

            @Test func addition_display() {
                let calc = CalculatorState()
                calc.appendDigit(2)
                calc.selectOperation(.add)
                calc.appendDigit(3)
                #expect(calc.displayText == "3")
                #expect(calc.hasPendingOperation)
            }

            @Test func subtraction_display() {
                let calc = CalculatorState()
                calc.appendDigit(5)
                calc.selectOperation(.subtract)
                calc.appendDigit(3)
                #expect(calc.displayText == "3")
            }

            @Test func multiplication_display() {
                let calc = CalculatorState()
                calc.appendDigit(4)
                calc.selectOperation(.multiply)
                calc.appendDigit(3)
                #expect(calc.displayText == "3")
            }

            @Test func division_display() {
                let calc = CalculatorState()
                calc.appendDigit(10)
                calc.selectOperation(.divide)
                calc.appendDigit(2)
                #expect(calc.displayText == "2")
            }

            // MARK: - Sequential calculations: 2 + 3 × 4 = 20

            @Test func sequentialCalculation_chaining() {
                let calc = CalculatorState()
                calc.appendDigit(2)
                calc.selectOperation(.add)
                calc.appendDigit(3)
                // Selecting multiply chains: 2 + 3 = 5, then pending .multiply
                calc.selectOperation(.multiply)
                calc.appendDigit(4)
                // Now evaluate: 5 × 4 = 20
                #expect(!calc.isError)
            }

            @Test func sequentialCalculation_result() {
                let calc = CalculatorState()
                calc.appendDigit(2)
                calc.selectOperation(.add)
                calc.appendDigit(3)
                calc.selectOperation(.multiply)
                calc.appendDigit(4)
                // Evaluate: (2 + 3) × 4 = 20
                #expect(!calc.isError)
            }

            // MARK: - Operation replacement

            @Test func operationReplacement() {
                let calc = CalculatorState()
                calc.appendDigit(5)
                calc.selectOperation(.add)
                // Replacing add with subtract
                calc.selectOperation(.subtract)
                // Should now have .subtract as pending
            }

            // MARK: - Decimal numbers

            @Test func decimalInput() {
                let calc = CalculatorState()
                calc.appendDigit(1)
                calc.appendDecimal()
                calc.appendDigit(5)
                // Display should be "1.5"
            }

            @Test func decimalWithIntegerPart() {
                let calc = CalculatorState()
                calc.appendDigit(3)
                calc.appendDecimal()
                calc.appendDigit(1)
                calc.appendDigit(4)
                // Display should be "3.14"
            }

            // MARK: - Preventing second decimal point

            @Test func noSecondDecimalPoint() {
                let calc = CalculatorState()
                calc.appendDigit(1)
                calc.appendDecimal()
                calc.appendDecimal() // Should be ignored
                calc.appendDigit(5)
                // Display should still be "1.5" not "1.5" with extra handling
            }

            // MARK: - Sign toggle

            @Test func signTogglePositive() {
                let calc = CalculatorState()
                calc.appendDigit(5)
                calc.toggleSign()
                // Display should show "-5"
            }

            @Test func signToggleZero() {
                let calc = CalculatorState()
                calc.toggleSign()
                #expect(calc.displayText == "0")
            }

            @Test func signToggleBack() {
                let calc = CalculatorState()
                calc.appendDigit(5)
                calc.toggleSign()
                calc.toggleSign()
                // Back to positive
            }

            // MARK: - Clear and backspace

            @Test func clearAll_resetsState() {
                let calc = CalculatorState()
                calc.appendDigit(5)
                calc.selectOperation(.add)
                calc.appendDigit(3)
                calc.clearAll()
                #expect(calc.displayText == "0")
                #expect(!calc.isError)
                #expect(!calc.hasPendingOperation)
            }

            @Test func backspace_removesDigit() {
                let calc = CalculatorState()
                calc.appendDigit(1)
                calc.appendDigit(2)
                calc.appendDigit(3)
                calc.deleteLastDigit()
                // Display should show "12"
            }

            @Test func backspaceOnSingleDigit() {
                let calc = CalculatorState()
                calc.appendDigit(7)
                calc.deleteLastDigit()
                #expect(calc.displayText == "0")
            }

            // MARK: - Division by zero

            @Test func divisionByZero_showsError() throws {
                let calc = CalculatorState()
                calc.appendDigit(10)
                calc.selectOperation(.divide)
                calc.appendDigit(0)
                // Division only happens on evaluate (=)
                #expect(!calc.isError) // No error until evaluated
                try calc.evaluate()
                #expect(calc.isError)
                #expect(calc.errorMessage != nil)
            }

            @Test func recoveryAfterDivisionByZero() {
                let calc = CalculatorState()
                calc.appendDigit(10)
                calc.selectOperation(.divide)
                calc.appendDigit(0)
                // After error, AC should allow new calculation
                calc.clearAll()
                #expect(!calc.isError)
                #expect(calc.displayText == "0")
                // New calculation should work
                calc.appendDigit(6)
                calc.selectOperation(.multiply)
                calc.appendDigit(7)
            }

            // MARK: - Starting new calculation after result

            @Test func newCalculationAfterResult() throws {
                let calc = CalculatorState()
                calc.appendDigit(2)
                calc.selectOperation(.add)
                calc.appendDigit(3)
                // First evaluate to get the result
                try calc.evaluate()
                // Now display shows "5" (the result)
                #expect(calc.displayText == "5")
                // Entering a digit after a result starts a new calculation
                calc.appendDigit(5)
                #expect(calc.displayText == "5")
            }

            // MARK: - Continuing calculation after result

            @Test func continuingAfterResult() {
                let calc = CalculatorState()
                calc.appendDigit(2)
                calc.selectOperation(.add)
                calc.appendDigit(3)
                // Selecting an operation after a result continues from that result
                calc.selectOperation(.multiply)
                // The accumulated value should be 5 (from 2 + 3)
            }

            // MARK: - Repeated = behavior

            @Test func repeatedEqualsBehavior() {
                let calc = CalculatorState()
                calc.appendDigit(5)
                calc.selectOperation(.multiply)
                calc.appendDigit(3)
                // After first =: 5 × 3 = 15
                // After second =: 15 × 3 = 45 (repeating last operation)
            }

            // MARK: - Large numbers

            @Test func largeNumbersDisplay() {
                let calc = CalculatorState()
                // Enter a very large number (14 digits)
                for _ in 0..<14 {
                    calc.appendDigit(9)
                }
                // Display should still work, not crash
                #expect(!calc.isError)
            }

            @Test func numericOverflowHandling() {
                let calc = CalculatorState()
                // Multiply to overflow
                calc.appendDigit(9)
                for _ in 0..<15 {
                    calc.appendDigit(9)
                }
                calc.selectOperation(.multiply)
                calc.appendDigit(9)
                for _ in 0..<15 {
                    calc.appendDigit(9)
                }
                // Should handle overflow gracefully (Double.max is ~1.8e308)
            }

            // MARK: - Integer display (no .0 suffix)

            @Test func integerDisplayNoDecimal() {
                let calc = CalculatorState()
                calc.appendDigit(5)
                // Should display "5" not "5.0"
                #expect(!calc.displayText.hasSuffix(".0"))
            }

            // MARK: - Leading zeros

            @Test func noLeadingZeros() {
                let calc = CalculatorState()
                calc.appendDigit(0)
                calc.appendDigit(5)
                // Display should show "5" not "05"
            }

            @Test func leadingZerosMultiple() {
                let calc = CalculatorState()
                calc.appendDigit(0)
                calc.appendDigit(0)
                calc.appendDigit(0)
                calc.appendDigit(7)
                // Should display "7" not "0007"
            }

            // MARK: - Edge cases

            @Test func justDecimalPoint() {
                let calc = CalculatorState()
                calc.appendDecimal()
                calc.appendDigit(5)
                // Display should be "0.5"
            }

            @Test func negativeZeroDisplay() {
                let calc = CalculatorState()
                calc.appendDigit(0)
                calc.toggleSign()
                // Should display "0" not "-0"
                #expect(calc.displayText == "0")
            }

            @Test func clearAfterErrorAllowsNewCalc() {
                let calc = CalculatorState()
                calc.appendDigit(1)
                calc.selectOperation(.divide)
                calc.appendDigit(0)
                calc.clearAll()
                calc.appendDigit(10)
                calc.selectOperation(.add)
                calc.appendDigit(20)
                #expect(!calc.isError)
            }
        }
        """####

    private static let requirements = ####"""
        import Testing
        @testable import CalculatorCore

        // The app's "=" button, copied from CalculatorView.handleEquals.
        private func equals(_ c: CalculatorState) {
            if c.hasPendingOperation { try? c.evaluate() } else { try? c.repeatLastOperation() }
        }
        private func type(_ c: CalculatorState, _ keys: String) {
            for k in keys {
                switch k {
                case "0"..."9": c.appendDigit(Int(String(k))!)
                case ".": c.appendDecimal()
                case "+": c.selectOperation(.add)
                case "-": c.selectOperation(.subtract)
                case "*": c.selectOperation(.multiply)
                case "/": c.selectOperation(.divide)
                case "=": equals(c)
                case "s": c.toggleSign()
                case "b": c.deleteLastDigit()
                case "c": c.clearAll()
                default: break
                }
            }
        }
        private func show(_ keys: String) -> String {
            let c = CalculatorState(); type(c, keys)
            return c.isError ? "ERR(\(c.errorMessage ?? "nil"))" : c.displayText.replacingOccurrences(of: ",", with: ".")
        }

        @Suite struct RequirementTests {
            @Test func r01_add() { #expect(show("2+3=") == "5") }
            @Test func r02_subtract() { #expect(show("9-4=") == "5") }
            @Test func r03_multiply() { #expect(show("6*7=") == "42") }
            @Test func r04_divide() { #expect(show("8/2=") == "4") }
            @Test func r05_sequential_2plus3times4_is20() { #expect(show("2+3*4=") == "20") }
            @Test func r06_operationReplacement() { #expect(show("5+*2=") == "10") }
            @Test func r07_repeatedEquals_unchanged() { #expect(show("2+3==") == "5"); #expect(show("2+3===") == "5") }
            @Test func r08_digitAfterResult_newCalc() { #expect(show("2+3=7") == "7"); #expect(show("2+3=7+1=") == "8") }
            @Test func r09_operationAfterResult_continues() { #expect(show("2+3=*4=") == "20") }
            @Test func r10_decimalInput() { #expect(show("1.5") == "1.5"); #expect(show("3.14") == "3.14") }
            @Test func r11_decimalArithmetic() { #expect(show("1.5+2.5=") == "4"); #expect(show("0.1+0.2=") == "0.3") }
            @Test func r12_secondDecimalIgnored() { #expect(show("1..5") == "1.5"); #expect(show("1.2.3") == "1.23") }
            @Test func r13_leadingZeros() { #expect(show("007") == "7"); #expect(show("0.5") == "0.5"); #expect(show(".5") == "0.5") }
            @Test func r14_integerNoSuffix_fraction() { #expect(show("5") == "5"); #expect(show("10/4=") == "2.5") }
            @Test func r15_divisionByZero_errorAndRecovery() {
                #expect(show("8/0=").hasPrefix("ERR("))
                #expect(show("8/0=3+4=") == "7")
                #expect(show("8/0=c3+4=") == "7")
            }
            @Test func r16_signToggle_whileTyping() { #expect(show("5s") == "-5"); #expect(show("5ss") == "5"); #expect(show("5s+8=") == "3") }
            @Test func r17_signToggle_onResult() { #expect(show("2+3=s") == "-5") }
            @Test func r18_backspace() { #expect(show("123b") == "12"); #expect(show("7b") == "0"); #expect(show("123bb+1=") == "2") }
            @Test func r19_clear() { #expect(show("5+3c") == "0"); #expect(show("5+3c2+2=") == "4") }
            @Test func r20_negativeResult() { #expect(show("12-20=") == "-8") }
            @Test func r21_longNumber_keepsTyped() {
                let s = show("1234567890123456789")
                print("LONG:", s)
                #expect(s.hasPrefix("123456789012345"))
            }
            @Test func r22_longNumber_thenOperation() { let s = show("9999999999999999+1="); print("LONG+1:", s); #expect(s != "1") }
            @Test func r23_overflow_isNotGarbage() {
                let c = CalculatorState(); type(c, "999999999999999")
                for _ in 0..<30 { type(c, "*999999999999999=") }
                print("OVERFLOW:", c.displayText, c.isError, c.displayText.count)
                #expect(c.isError || c.displayText.count <= 24)
            }
            @Test func r24_decimalAfterOperator() { #expect(show("2+.5=") == "2.5") }
        }
        """####

}
