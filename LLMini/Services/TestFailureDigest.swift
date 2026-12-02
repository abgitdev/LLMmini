import Foundation

/// What a failed test run says first: the tests that failed, each with its
/// first message, or that the test process crashed and which line says so.
/// Read from the output of Swift Testing, XCTest and pytest. It leads the
/// log the model already gets; it is never a receipt and closes no gate.
enum TestFailureDigest {
    struct Failure: Codable, Hashable, Sendable {
        let name: String
        var message: String?
        /// The file's name and the line (and column) the runner named.
        var location: String?
        /// The file as the runner printed it: a whole path (XCTest, unittest) or
        /// only its name (Swift Testing).
        var file: String? = nil
        var expectations: [Expectation] = []
    }

    struct Expectation: Codable, Hashable, Sendable {
        let text: String
        let location: String?
        let subject: String?
        let value: String?
    }

    struct Report: Equatable, Sendable {
        var failures: [Failure] = []
        /// The line that reports the crash of the test process.
        var crashLine: String?
        /// Tests that had started and not finished when the process ended.
        var unfinished: [String] = []
        var signal: Int32?
        var crashed = false
    }

    private static let ansi = #"\x1B\[[0-?]*[ -/]*[@-~]"#
    private static func expression(_ pattern: String) -> NSRegularExpression {
        // Fixed patterns of this file; an invalid one is a programming error.
        try! NSRegularExpression(pattern: pattern)
    }
    private static let swiftTestingIssue = expression(
        #"^\W*Test (.+?) recorded an issue(?: with .+?)?(?: at (\S+?:\d+(?::\d+)?))?: (.*)$"#)
    private static let swiftTestingEvent = expression(
        #"^\W*Test (.+?) (started\.?$|passed after|failed after|skipped)"#)
    private static let xctestAssertion = expression(
        #"^(.+?):(\d+): error: -\[(\S+) (\S+)\] : (.*)$"#)
    private static let xctestEvent = expression(
        #"^Test Case '-\[(\S+) (\S+)\]' (started|passed|failed)"#)
    private static let xctestExpectation = expression(#"^(XCTAssert\w* failed: .+?)(?: - .*|$)"#)
    private static let equality = expression(
        #"^(?:\(([\w.]+) → .*?\)|([\w.]+)) == ("(?:[^"\\]|\\.)*"|[-+]?\d+(?:\.\d+)?|true|false|nil)(?:$|; |, | → | - )"#)
    private static let pytestSummary = expression(#"^(?:FAILED|ERROR) (\S+)(?: - (.*))?$"#)
    private static let pytestSection = expression(#"^_{2,} (.+?) _{2,}$"#)
    private static let pytestError = expression(#"^E\s+(\S.*)$"#)
    /// The cause as the runtime printed it.
    private static let crashCause = expression(
        #"Fatal error: |Fatal Python error|Precondition failed|Assertion failed: |EXC_BAD_ACCESS|EXC_BREAKPOINT|Terminating app due to uncaught exception"#)
    /// The consequence as the runner or the shell printed it, at the start of
    /// its own line: a test that prints such words mid-line did not crash.
    private static let crashExit = expression(
        #"^\s*(?:error: )?(?:Exited with (?:unexpected )?signal code \d|Test crashed with signal|Restarting after unexpected exit, crash, or test timeout)|^\s*(?:(?:ba|z)?sh: (?:line \d+: )?)?(?:\d+ )?(?:Illegal instruction|Segmentation fault|Trace/BPT trap|Abort trap|Bus error): \d|^\s*zsh: (?:segmentation fault|abort|illegal hardware instruction|trace trap|bus error)"#)
    /// Python's unittest: "FAIL: test_add (test_calc.CalcTests.test_add)".
    private static let unittestHeader = expression(#"^(FAIL|ERROR): (\S+) \(([^)\s]+)\)"#)
    private static let unittestSeparator = expression(#"^(?:-{20,}|={20,})$"#)
    private static let unittestFrame = expression(#"^\s*File "([^"]+)", line (\d+)"#)

    private static func groups(_ expression: NSRegularExpression, _ line: String) -> [String?]? {
        guard let match = expression.firstMatch(in: line, range: NSRange(line.startIndex..., in: line)) else { return nil }
        return (0..<match.numberOfRanges).map { Range(match.range(at: $0), in: line).map { String(line[$0]) } }
    }

    private static func clipped(_ text: String, _ limit: Int) -> String {
        let trimmed = text.trimmingCharacters(in: .whitespaces)
        return trimmed.count > limit ? String(trimmed.prefix(limit - 1)) + "…" : trimmed
    }

    static func expectation(in message: String, location: String?) -> Expectation? {
        let place = location.map { String(decoding: $0.utf8.suffix(180), as: UTF8.self) }
        let lead = "Expectation failed: "
        if message.hasPrefix(lead) {
            let body = String(message.dropFirst(lead.count))
            if let found = groups(equality, body), let subject = found[1] ?? found[2], let value = found[3],
               subject.utf8.count <= 100, value.utf8.count <= 100 {
                return Expectation(text: lead + subject + " == " + value, location: place, subject: subject, value: value)
            }
            let end = [body.range(of: "; ")?.lowerBound, body.range(of: " → ")?.lowerBound].compactMap { $0 }.min() ?? body.endIndex
            let text = AgentToolbox.boundedUTF8(String(body[..<end]), maximumBytes: 160)
            return Expectation(text: lead + text, location: place, subject: nil, value: nil)
        }
        guard let text = groups(xctestExpectation, message)?[1] else { return nil }
        // XCTest prints two evaluated operands without naming the Swift expression.
        return Expectation(text: AgentToolbox.boundedUTF8(text, maximumBytes: 180), location: place, subject: nil, value: nil)
    }

    static func report(
        in transcript: String, terminationSignal: Int32? = nil,
        messageCharacters: Int = AgentHarnessConfiguration.default.outputFilters.failureMessageCharacters
    ) -> Report? {
        let complete = transcript.utf8.count <= ModelBuildDiagnostics.maximumInputBytes
        let text = complete ? transcript
            : ProjectCommandFeedback.boundedRawLog(transcript, maximumBytes: ModelBuildDiagnostics.maximumInputBytes)
        var order: [String] = []
        var failures: [String: Failure] = [:]
        var trackedNames: Set<String> = []
        func fail(_ name: String, message: String? = nil, location: String? = nil, file: String? = nil) {
            if failures[name] == nil {
                failures[name] = Failure(name: name)
                order.append(name)
                if trackedNames.count < FailedTestRunRecord.maximumTests, name.utf8.count <= 160 { trackedNames.insert(name) }
            }
            if failures[name]?.message == nil, let message, !message.isEmpty {
                failures[name]?.message = clipped(message, max(2, messageCharacters))
                failures[name]?.location = location
                failures[name]?.file = file ?? location.map { String($0.prefix { $0 != ":" }) }
            }
            if trackedNames.contains(name), let message, let expectation = expectation(in: message, location: location) {
                failures[name]?.expectations.remember(expectation)
            }
        }
        // An older Swift Testing prints an expectation without its values and then
        // one "↳" line per part of it, "↳   calculator.display → "8"": the value the
        // test got. The issue waits for those lines, which follow it at once.
        var issue: (name: String, message: String, location: String?, values: [String])?
        func finishIssue() {
            guard let open = issue else { return }
            let values = open.message.contains(" → ") ? [] : open.values
            let parts = (open.message.isEmpty ? [] : [open.message]) + values
            fail(open.name, message: parts.joined(separator: "; "), location: open.location)
            issue = nil
        }
        var running: [String] = []
        var causeLine: String?, exitLine: String?
        // pytest: the summary names whole node ids; a traceback section only the function.
        var pytestNodes: [(id: String, message: String?)] = []
        var pytestSections: [(name: String, message: String?)] = []
        var readsPytestSection = false
        // unittest: the header, a separator, the traceback. The message is the
        // exception line right after the last frame (and its source line);
        // what follows it (a list diff, "?     ^" markers) is detail.
        var unittest: (name: String, separators: Int, message: String?, frame: String?, awaiting: Bool, first: String?,
                       file: String?)?
        func finishUnittest() {
            guard let open = unittest else { return }
            fail(open.name, message: open.message ?? open.first, location: open.frame, file: open.file)
            unittest = nil
        }

        for raw in text.split(omittingEmptySubsequences: false, whereSeparator: \.isNewline) {
            var line = String(raw)
            if line.contains("\u{1B}") { line = line.replacingOccurrences(of: ansi, with: "", options: .regularExpression) }
            guard !line.isEmpty else { continue }
            if issue != nil {
                if line.hasPrefix("↳ ") {
                    // Two spaces per level: the first level names the parts of the expectation.
                    let detail = line.dropFirst(2)
                    let indent = detail.prefix { $0 == " " }.count
                    if indent == 2, detail.contains(" → "), issue!.values.count < 3 {
                        issue!.values.append(clipped(String(detail), 100))
                    }
                    continue
                }
                finishIssue()
            }
            if unittest != nil {
                if groups(unittestSeparator, line) != nil {
                    unittest!.separators += 1
                    if unittest!.separators > 1 { finishUnittest() } else { continue }
                } else if unittest!.separators > 0, !line.allSatisfy(\.isWhitespace) {
                    if let frame = groups(unittestFrame, line), let file = frame[1], let number = frame[2] {
                        unittest!.frame = (file as NSString).lastPathComponent + ":" + number
                        unittest!.file = file
                        unittest!.awaiting = true
                        unittest!.message = nil
                    } else if unittest!.awaiting, line.first?.isWhitespace == false, !line.hasPrefix("Traceback ") {
                        unittest!.message = line
                        unittest!.awaiting = false
                    }
                    if unittest!.first == nil, !line.hasPrefix("Traceback ") { unittest!.first = line }
                    continue
                }
            }
            if line.hasPrefix("FAIL: ") || line.hasPrefix("ERROR: "), let found = groups(unittestHeader, line),
               let method = found[2], let qualified = found[3] {
                finishUnittest()
                let name = qualified.hasSuffix("." + method) ? qualified : qualified + "." + method
                unittest = (name, 0, nil, nil, false, nil, nil)
                continue
            }
            if causeLine == nil, groups(crashCause, line) != nil { causeLine = clipped(line, 300) }
            if exitLine == nil, groups(crashExit, line) != nil { exitLine = clipped(line, 300) }

            if line.contains("Test ") {
                if line.contains(" recorded an issue"), let found = groups(swiftTestingIssue, line), let name = found[1] {
                    finishIssue()
                    issue = (name, found[3] ?? "", found[2], [])
                    continue
                }
                // XCTest first: its "Test Case '…' started." also fits the looser
                // Swift Testing shape.
                if let found = groups(xctestEvent, line), let type = found[1], let method = found[2], let event = found[3] {
                    let name = type + "/" + method
                    if event == "started" { running.append(name) } else { running.removeAll { $0 == name } }
                    if event == "failed" { fail(name) }
                    continue
                }
                // "Test run …" is the whole run; "Test case passing …" one argument
                // set of a test that is named again by its own lines.
                if let found = groups(swiftTestingEvent, line), let name = found[1], let event = found[2],
                   name != "run", !name.hasPrefix("run with "), !name.hasPrefix("Case ") {
                    if event.hasPrefix("started") { running.append(name) } else { running.removeAll { $0 == name } }
                    if event.hasPrefix("failed"), !name.hasPrefix("case passing ") { fail(name) }
                    continue
                }
            }
            if line.contains(": error: -["), let found = groups(xctestAssertion, line),
               let file = found[1], let number = found[2], let type = found[3], let method = found[4] {
                fail(type + "/" + method, message: found[5], location: (file as NSString).lastPathComponent + ":" + number,
                     file: file)
                continue
            }
            if let found = groups(pytestSummary, line), let node = found[1], node.contains("::") || node.hasSuffix(".py") {
                pytestNodes.append((node, found[2]))
                readsPytestSection = false
                continue
            }
            if let found = groups(pytestSection, line), let name = found[1] {
                pytestSections.append((name, nil))
                readsPytestSection = true
                continue
            }
            if readsPytestSection, let last = pytestSections.indices.last, pytestSections[last].message == nil,
               let found = groups(pytestError, line) {
                pytestSections[last].message = found[1]
            }
        }
        finishIssue()
        finishUnittest()
        if pytestNodes.isEmpty {
            // No summary: only sections that carried an error line are failures.
            for section in pytestSections where section.message != nil { fail(section.name, message: section.message) }
        } else {
            for node in pytestNodes {
                let function = node.id.components(separatedBy: "::").dropFirst().joined(separator: ".")
                fail(node.id, message: node.message ?? pytestSections.first { $0.name == function }?.message)
            }
        }

        var report = Report(failures: order.compactMap { failures[$0] }, signal: terminationSignal)
        // A process that only printed "Fatal error" in passing did not crash:
        // the crash needs a signal, the runner's word, or a test left running.
        let unfinished = complete ? running : []
        report.crashed = terminationSignal != nil || exitLine != nil || (causeLine != nil && !unfinished.isEmpty)
        if report.crashed {
            report.crashLine = causeLine ?? exitLine
            report.unfinished = unfinished
        }
        return report.crashed || !report.failures.isEmpty ? report : nil
    }

    enum RunnerVerdict: Equatable, Sendable { case passed, failed }

    /// XCTest's total, also when it skipped tests: "Executed 9 tests, with 2 tests
    /// skipped and 1 failure (0 unexpected) in 0.020 (0.021) seconds".
    private static let xctestTotal = expression(
        #"^\s*(Executed (\d+) tests?, with (?:(\d+) tests? skipped and )?(\d+) failures?)(?:.*? in (\d+(?:\.\d+)?) \((\d+(?:\.\d+)?)\) seconds)?"#)
    private static let swiftTestingTotal = expression(
        #"^\W*Test run with (\d+) tests?\b.*? (passed|failed) after(?: (\d+(?:\.\d+)?) seconds?)?"#)
    private static let pytestTotal = expression(#"^=*\s*((?:\d+ (?:failed|passed|errors?|skipped|xfailed|xpassed|deselected|warnings?)(?:, )?)+) in [\d.]+s\b"#)
    private static let unittestTotal = expression(#"^(?:FAILED \((?:failures|errors)=|OK(?: \(|$))"#)
    private static let runnerCrash = expression(#"^\s*error: Exited with (?:unexpected )?signal code \d|^!+ Interrupted: \d+ errors? during collection"#)
    /// The end of XCTest's outermost suite: the total under it is the whole run's.
    private static let topLevelSuiteEnd = expression(#"^Test Suite '(?:All tests|Selected tests)' (?:passed|failed) at"#)

    /// What the test runner itself concluded, from its own summary lines
    /// (XCTest, Swift Testing, pytest, unittest, SwiftPM's crash line, or the
    /// "TESTS OK" line the terminal puts right under a result's status line in
    /// their place); nil when none was printed. Any failing summary wins over a
    /// passing one.
    ///
    /// A total of no tests is no verdict: a package whose tests are all Swift
    /// Testing's still prints XCTest's "Executed 0 tests, with 0 failures", and
    /// A pipeline can keep an intermediate failure and cut the final total.
    /// Preserve that failure so it cannot reset the count of failing runs.
    static func runnerVerdict(_ transcript: String) -> RunnerVerdict? {
        let text = transcript.utf8.count <= ModelBuildDiagnostics.maximumInputBytes ? transcript
            : ProjectCommandFeedback.boundedRawLog(transcript, maximumBytes: ModelBuildDiagnostics.maximumInputBytes)
        var passed = false
        var afterStatus = false
        for raw in text.split(whereSeparator: \.isNewline) {
            var line = String(raw)
            if line.contains("\u{1B}") { line = line.replacingOccurrences(of: ansi, with: "", options: .regularExpression) }
            defer { afterStatus = isStatusLine(line) }
            if let found = groups(xctestTotal, line), let failures = found[4] {
                if failures != "0" { return .failed }
                if (found[2].flatMap { Int($0) } ?? 0) > 0 { passed = true }
            } else if let found = groups(swiftTestingTotal, line), let verdict = found[2] {
                if verdict == "failed" { return .failed }
                if (found[1].flatMap { Int($0) } ?? 0) > 0 { passed = true }
            } else if line.contains("Test "), isRunnerLine(line), reportsFailedTest(line) {
                return .failed
            } else if line.contains(": error: -["), groups(xctestAssertion, line) != nil {
                return .failed
            } else if let found = groups(pytestTotal, line), let counts = found[1] {
                // "1 xfailed" is an expected failure of a passing run.
                if counts.range(of: #"(?:^|, )\d+ (?:failed|errors?)\b"#, options: .regularExpression) != nil { return .failed }
                if counts.contains("passed") { passed = true }
            } else if groups(unittestTotal, line) != nil {
                if line.hasPrefix("FAILED") { return .failed }
                passed = true
            } else if groups(runnerCrash, line) != nil {
                return .failed
            } else if afterStatus, groups(passLine, line) != nil {
                passed = true
            }
        }
        return passed ? .passed : nil
    }

    /// A runner's own line that says one test failed: Swift Testing's "Test x()
    /// recorded an issue …" and "Test x() failed after …", XCTest's "Test Case
    /// '-[T m]' failed".
    private static func reportsFailedTest(_ line: String) -> Bool {
        if line.contains(" recorded an issue"), groups(swiftTestingIssue, line) != nil { return true }
        if let found = groups(xctestEvent, line) { return found[3] == "failed" }
        if let found = groups(swiftTestingEvent, line), let name = found[1], let event = found[2] {
            return event.hasPrefix("failed") && name != "run" && !name.hasPrefix("run with ")
                && !name.hasPrefix("Case ") && !name.hasPrefix("case passing ")
        }
        return false
    }

    /// The runners printed their totals and none of them names a test: XCTest's
    /// "Executed 0 tests" alone (an emptied test file, or Swift Testing's total cut
    /// off by `| head`), or both totals at zero.
    static func ranNoTests(_ transcript: String) -> Bool {
        let found = totals(in: transcript, onlyTopLevel: false)
        guard found.xctest != nil || found.swiftTesting != nil else { return false }
        return (found.xctest?.executed ?? 0) == 0 && (found.swiftTesting?.executed ?? 0) == 0
    }

    // MARK: What the model reads of a `swift test` run (spec 6.6)

    /// How a passing `swift test` run reads: "TESTS OK: 24 passed (1.2 s)".
    static let passLead = "TESTS OK: "
    private static let passLine = expression(#"^TESTS OK: [1-9]\d* passed\b"#)

    /// A terminal result's first line: "[exit status N]", "[terminated by signal N]".
    static func isStatusLine<Line: StringProtocol>(_ line: Line) -> Bool {
        (line.hasPrefix("[exit status ") || line.hasPrefix("[terminated by signal ")) && line.hasSuffix("]")
    }

    /// The line right under a terminal result's status line, where the terminal
    /// puts its own summary: the failed tests, "TESTS OK", "BUILD OK". The status
    /// line need not be the first: the run's own copy of a result starts with its
    /// header and, for a failure, the error. Without a status line, the second line.
    static func lineUnderStatus(_ content: String) -> Substring? {
        var previous: Substring?
        var second: Substring?
        var index = 0
        for line in content.split(separator: "\n", omittingEmptySubsequences: false) {
            if let previous, isStatusLine(previous) { return line }
            if index == 1 { second = line }
            previous = line
            index += 1
        }
        return content.contains("[exit status ") || content.contains("[terminated by signal ") ? nil : second
    }

    /// A line XCTest, Swift Testing or SwiftPM's test command prints about the
    /// run itself: suites and tests starting and ending, the expectations that
    /// failed (the list of failed tests says them), the totals, SwiftPM's note
    /// on failing targets. Anything else is the tests' own output.
    static func isRunnerLine(_ line: String) -> Bool {
        let trimmed = line.trimmingCharacters(in: .whitespaces)
        guard let first = trimmed.unicodeScalars.first else { return false }
        // Swift Testing: ◇ started, ✔ passed, ✘ failed, ↳ details, ➜/⚠︎ skipped
        // or warned; a newer one draws SF Symbols from the private-use plane.
        if "◇✔✘↳➜⚠".unicodeScalars.contains(first) || (0xF0000...0x10FFFF).contains(first.value) {
            return trimmed.unicodeScalars.dropFirst().drop { $0.value == 0xFE0E || $0.value == 0xFE0F }.first == " "
        }
        if trimmed.hasPrefix("Test Suite '") || trimmed.hasPrefix("Test Case '") { return true }
        if groups(xctestTotal, trimmed) != nil { return true }
        if trimmed.contains(": error: -["), groups(xctestAssertion, trimmed) != nil { return true }
        if trimmed.range(of: #"^.+:\d+: -\[\S+ \S+\] : Test skipped"#, options: .regularExpression) != nil { return true }
        if trimmed == "Note: Some test targets reported failures:" || trimmed == "error: fatalError" { return true }
        return trimmed.range(of: #"^- \S+ \((?:XCTest|Swift Testing)\)$"#, options: .regularExpression) != nil
    }

    /// The totals the runners printed. XCTest's is the one under its outermost
    /// suite, or with `onlyTopLevel` false its last one (a cut log may have lost
    /// the suite line); Swift Testing's "Test run with N tests …" is always the
    /// whole run's.
    struct Totals {
        var xctest: (line: String, executed: Int, skipped: Int, failures: Int, seconds: Double?)?
        var swiftTesting: (line: String, executed: Int, passed: Bool, seconds: Double?)?
    }

    static func totals(in transcript: String, onlyTopLevel: Bool) -> Totals {
        var result = Totals()
        var last: (line: String, executed: Int, skipped: Int, failures: Int, seconds: Double?)?
        var topLevel: (line: String, executed: Int, skipped: Int, failures: Int, seconds: Double?)?
        var underTopLevelSuite = false
        for raw in transcript.split(whereSeparator: \.isNewline) {
            var line = String(raw)
            if line.contains("\u{1B}") { line = line.replacingOccurrences(of: ansi, with: "", options: .regularExpression) }
            if groups(topLevelSuiteEnd, line) != nil { underTopLevelSuite = true; continue }
            if let found = groups(xctestTotal, line), let total = found[1],
               let executed = found[2].flatMap({ Int($0) }), let failures = found[4].flatMap({ Int($0) }) {
                let value = (total, executed, found[3].flatMap { Int($0) } ?? 0, failures,
                             (found[6] ?? found[5]).flatMap { Double($0) })
                last = value
                if underTopLevelSuite { topLevel = value }
            } else if let found = groups(swiftTestingTotal, line), let executed = found[1].flatMap({ Int($0) }) {
                result.swiftTesting = (line.trimmingCharacters(in: .whitespaces), executed, found[2] == "passed",
                                       found[3].flatMap { Double($0) })
            }
            underTopLevelSuite = false
        }
        result.xctest = onlyTopLevel ? topLevel : (topLevel ?? last)
        return result
    }

    /// The runner's own totals as it printed them, for the model: XCTest's
    /// "Executed N tests, with K failures" and Swift Testing's "Test run with N
    /// tests …". A runner that ran no test is left out when the other one ran
    /// some; after a crash only a whole run's total counts, never an inner
    /// suite's that finished before it.
    static func runnerTotals(in transcript: String, onlyTopLevel: Bool = false) -> [String] {
        let found = totals(in: transcript, onlyTopLevel: onlyTopLevel)
        let runs: [(line: String, count: Int)] = [found.xctest.map { ($0.line, $0.executed) },
                                                  found.swiftTesting.map { ($0.line, $0.executed) }].compactMap { $0 }
        let ran = runs.contains { $0.count > 0 }
        return runs.filter { !ran || $0.count > 0 }.map(\.line)
    }

    /// "TESTS OK: N passed (t s)", or "N passed, K skipped", when the runners ran
    /// N > 0 tests and none failed; nil for anything else, a run of no tests
    /// included. The counts come from the runners' own totals, XCTest's skips too.
    static func passSummary(of transcript: String) -> String? {
        guard runnerVerdict(transcript) == .passed, report(in: transcript) == nil else { return nil }
        let found = totals(in: transcript, onlyTopLevel: false)
        guard found.xctest != nil || found.swiftTesting != nil else { return nil }
        if let swiftTesting = found.swiftTesting, !swiftTesting.passed { return nil }
        if let xctest = found.xctest, xctest.failures > 0 { return nil }
        let skipped = found.xctest?.skipped ?? 0
        let passed = (found.xctest.map { max(0, $0.executed - $0.skipped - $0.failures) } ?? 0) + (found.swiftTesting?.executed ?? 0)
        guard passed > 0 else { return nil }
        var seconds: Double?
        if found.xctest?.seconds != nil || found.swiftTesting?.seconds != nil {
            seconds = (found.xctest?.seconds ?? 0) + (found.swiftTesting?.seconds ?? 0)
        }
        return passLead + "\(passed) passed" + (skipped > 0 ? ", \(skipped) skipped" : "")
            + (seconds.map { " (" + CommandOutputPresentation.seconds($0) + " s)" } ?? "")
    }

    /// The failing tests a tool result names in its digest right under the status
    /// line (name, message and place, as `text` wrote them), and the line that
    /// reported a crash: what the result says when the runner's own lines are no
    /// longer in it.
    static func listed(in payload: String) -> (failures: [Failure], crashLine: String?, crashed: Bool) {
        guard leads(payload) else { return ([], nil, false) }
        var failures: [Failure] = []
        var crashLine: String?
        var crashed = false
        var listing = false
        let lines = payload.split(separator: "\n", omittingEmptySubsequences: false).map(String.init)
        let start = (lines.firstIndex(where: isStatusLine) ?? 0) + 1
        for line in lines.dropFirst(start) {
            if line.hasPrefix(crashLead) { crashed = true; continue }
            if line.hasPrefix("Reported by: ") { crashLine = String(line.dropFirst("Reported by: ".count)); continue }
            if line.hasPrefix("Running when it crashed: ") { continue }
            if line.hasPrefix(failuresLead) { listing = true; continue }
            if listing, line.hasPrefix("- ") {
                var rest = String(line.dropFirst(2))
                var location: String?
                if let place = rest.range(of: #" \([^()\n]+:\d+(?::\d+)?\)$"#, options: .regularExpression) {
                    location = String(rest[place].dropFirst(2).dropLast())
                    rest = String(rest[..<place.lowerBound])
                }
                let parts = rest.components(separatedBy: " — ")
                let name = parts[0]
                let message = parts.count > 1 ? parts.dropFirst().joined(separator: " — ") : nil
                if !name.isEmpty { failures.append(Failure(name: name, message: message, location: location)) }
                continue
            }
            if line.hasPrefix("…and ") { continue }
            break
        }
        return (failures, crashLine, crashed)
    }

    /// Room kept for "…and N more." under the list.
    private static let trailerBytes = 32
    /// How the two findings open; a result that leads with either reports a failed run.
    static let crashLead = "The test process crashed"
    static let failuresLead = "Failed tests ("

    /// Whether a tool result carries this digest right under its status line.
    static func leads(_ payload: String) -> Bool {
        guard let line = lineUnderStatus(payload) else { return false }
        return line.hasPrefix(crashLead) || line.hasPrefix(failuresLead)
    }

    /// `locate` names a failing test's place the way the model can open it: the
    /// project-relative file with its line, instead of the file's bare name.
    static func text(
        _ report: Report, filters: AgentHarnessConfiguration.OutputFilters = AgentHarnessConfiguration.default.outputFilters,
        locate: ((Failure) -> String?)? = nil
    ) -> String {
        let maximumBytes = max(64, filters.failingTestBytes)
        var lines: [String] = []
        if report.crashed {
            lines.append(crashLead + (report.signal.map { " (signal \($0))" } ?? "")
                + ". This is a crash, not a count of failing tests: the tests after it did not run.")
            if let line = report.crashLine { lines.append("Reported by: " + line) }
            if !report.unfinished.isEmpty {
                lines.append("Running when it crashed: " + report.unfinished.prefix(3).joined(separator: ", "))
            }
        }
        if !report.failures.isEmpty {
            lines.append(failuresLead + "\(report.failures.count)):")
            // As many tests as the bound allows, each whole, then how many more
            // there are: a list cut in the middle of a message names nothing.
            var used = lines.reduce(0) { $0 + $1.utf8.count + 1 }
            var listed = 0
            for failure in report.failures.prefix(max(1, filters.failingTests)) {
                let line = "- " + failure.name + (failure.message.map { " — " + $0 } ?? "")
                    + ((locate?(failure) ?? failure.location).map { " (" + $0 + ")" } ?? "")
                guard listed == 0 || used + line.utf8.count + 1 + trailerBytes <= maximumBytes else { break }
                lines.append(line)
                used += line.utf8.count + 1
                listed += 1
            }
            let more = report.failures.count - listed
            if more > 0 { lines.append("…and \(more) more.") }
        }
        return AgentToolbox.boundedUTF8(lines.joined(separator: "\n"), maximumBytes: maximumBytes)
    }

    static func summary(
        of transcript: String, terminationSignal: Int32? = nil,
        filters: AgentHarnessConfiguration.OutputFilters = AgentHarnessConfiguration.default.outputFilters,
        locate: ((Failure) -> String?)? = nil
    ) -> String? {
        report(in: transcript, terminationSignal: terminationSignal, messageCharacters: filters.failureMessageCharacters)
            .map { text($0, filters: filters, locate: locate) }
    }

    /// The digest goes right under the status line, ahead of the log.
    static func leading(_ digest: String, in payload: String) -> String {
        guard let newline = payload.firstIndex(of: "\n") else { return payload + "\n" + digest }
        return String(payload[...newline]) + digest + "\n" + String(payload[payload.index(after: newline)...])
    }
}

/// Checks the source when a failed test run is recorded. The resulting sentence
/// is durable, so drawing a warning or resuming a task never needs a file read.
struct TestFailureSourceProof {
    private let workspace: WorkspacePathPolicy
    private var pathsByName: [String: [String]]?
    private var lastRead: (path: String, lines: [Substring]?)?

    init(workspace: WorkspacePathPolicy) { self.workspace = workspace }

    mutating func orderedValues(_ a: TestFailureDigest.Expectation, _ b: TestFailureDigest.Expectation) -> (String, String)? {
        guard let first = Self.location(a.location), let second = Self.location(b.location), first.line != second.line,
              let aValue = a.value, let bValue = b.value, Self.distinctLiterals(aValue, bValue) else { return nil }
        let lower = min(first.line, second.line), upper = max(first.line, second.line)
        guard upper - lower - 1 <= 200, let path = relativePath(first.file), relativePath(second.file) == path,
              let lines = lines(at: path), upper <= lines.count else { return nil }
        let (earlier, later) = first.line < second.line ? (a, b) : (b, a)
        guard Self.matches(earlier, line: lines[lower - 1]), Self.matches(later, line: lines[upper - 1]),
              Self.startsInCode(after: lines.prefix(lower - 1)) else { return nil }
        var commentDepth = 0
        for line in lines[lower..<(upper - 1)] {
            if Self.commentsOnly(line, depth: &commentDepth) { continue }
            guard commentDepth == 0, Self.assertionArguments(line) != nil else { return nil }
        }
        guard commentDepth == 0 else { return nil }
        return first.line < second.line ? (aValue, bValue) : (bValue, aValue)
    }

    private static func location(_ location: String?) -> (file: String, line: Int)? {
        // At the digest's clipping boundary a suffix may be missing its path prefix.
        guard let location, location.utf8.count < 180 else { return nil }
        let parts = location.split(separator: ":", omittingEmptySubsequences: false)
        guard (2...3).contains(parts.count), parts[0].hasSuffix(".swift"), let line = Int(parts[1]), line > 0,
              parts.count == 2 || Int(parts[2]) != nil else { return nil }
        return (String(parts[0]), line)
    }

    private mutating func relativePath(_ file: String) -> String? {
        if file.hasPrefix("/") {
            let roots = [workspace.workspaceRoot.path, workspace.workspaceRoot.resolvingSymlinksInPath().path]
                .map { $0.hasSuffix("/") ? $0 : $0 + "/" }
            guard let root = roots.first(where: { file.hasPrefix($0) }) else { return nil }
            return String(file.dropFirst(root.count))
        }
        if file.contains("/") { return file }
        // Swift Testing often prints only a basename. A truncated inventory or
        // multiple matches cannot establish which file produced the assertion.
        if pathsByName == nil {
            pathsByName = [:]
            let filters = AgentHarnessConfiguration.default.outputFilters
            if let snapshot = try? workspace.enumerateRecursively(maximumEntries: filters.sourceSearchEntries,
                maximumDepth: filters.sourceSearchDepth, skipHidden: false), !snapshot.isTruncated {
                for entry in snapshot.entries where entry.kind == .file && entry.relativePath.hasSuffix(".swift") {
                    pathsByName?[(entry.relativePath as NSString).lastPathComponent, default: []].append(entry.relativePath)
                }
            }
        }
        guard let matches = pathsByName?[file], matches.count == 1 else { return nil }
        return matches[0]
    }

    private mutating func lines(at path: String) -> [Substring]? {
        if lastRead?.path != path {
            lastRead = (path, nil)
            if let snapshot = try? workspace.readFile(at: path, maximumBytes: 512 * 1_024), !snapshot.isTruncated,
               let text = String(data: snapshot.data, encoding: .utf8) {
                lastRead = (path, text.split(omittingEmptySubsequences: false, whereSeparator: \.isNewline))
            }
        }
        return lastRead?.lines
    }

    private static func distinctLiterals(_ first: String, _ second: String) -> Bool {
        if first.first == "\"", second.first == "\"" {
            guard !first.contains("\\"), !second.contains("\\") else { return false }
            return first != second
        }
        if let a = Decimal(string: first, locale: Locale(identifier: "en_US_POSIX")),
           let b = Decimal(string: second, locale: Locale(identifier: "en_US_POSIX")) { return a != b }
        return Set([first, second]) == ["true", "false"]
    }

    private static func matches(_ expectation: TestFailureDigest.Expectation, line: Substring) -> Bool {
        guard let subject = expectation.subject, let value = expectation.value,
              let arguments = assertionArguments(line), arguments.hasPrefix(subject) else { return false }
        let comparison = arguments.dropFirst(subject.count).drop(while: \.isWhitespace)
        return comparison.hasPrefix("==") && comparison.dropFirst(2).trimmingCharacters(in: .whitespaces) == value
    }

    /// A remembered line can be inside a comment or a string in the current
    /// source. Track the lexical spans that can extend across the first assertion.
    private static func startsInCode(after lines: ArraySlice<Substring>) -> Bool {
        var depth = 0
        var stringEnd: String?
        var multiline = false
        for var rest in lines {
            while !rest.isEmpty {
                if depth > 0 {
                    if rest.hasPrefix("/*") { depth += 1; rest = rest.dropFirst(2) }
                    else if rest.hasPrefix("*/") { depth -= 1; rest = rest.dropFirst(2) }
                    else { rest = rest.dropFirst() }
                } else if let end = stringEnd {
                    if rest.hasPrefix(end) { stringEnd = nil; rest = rest.dropFirst(end.count) }
                    else if rest.first == "\\" { rest = rest.dropFirst(2) }
                    else { rest = rest.dropFirst() }
                } else if rest.hasPrefix("//") { break }
                else if rest.hasPrefix("/*") { depth = 1; rest = rest.dropFirst(2) }
                else if rest.first == "\"" || rest.first == "#" {
                    let hashes = rest.prefix { $0 == "#" }
                    let afterHashes = rest.dropFirst(hashes.count)
                    if afterHashes.first == "\"" {
                        multiline = afterHashes.hasPrefix("\"\"\"")
                        let quotes = multiline ? "\"\"\"" : "\""
                        stringEnd = quotes + String(hashes)
                        rest = afterHashes.dropFirst(quotes.count)
                    } else { rest = afterHashes }
                } else { rest = rest.dropFirst() }
            }
            if stringEnd != nil, !multiline { return false }
        }
        return depth == 0 && stringEnd == nil
    }

    /// Only complete, standalone assertions count. The first closing parenthesis
    /// at depth zero must end the statement, apart from a trailing comment.
    private static func assertionArguments(_ line: Substring) -> Substring? {
        let text = line.drop(while: \.isWhitespace)
        guard let start = text.firstIndex(of: "(") else { return nil }
        let name = text[..<start].trimmingCharacters(in: .whitespaces)
        guard name == "#expect" || name == "#require" ||
            (name.hasPrefix("XCTAssert") && name.allSatisfy({ $0.isLetter || $0.isNumber || $0 == "_" })) else { return nil }
        let argumentsStart = text.index(after: start)
        var depth = 1, quoted = false, escaped = false
        var previous: Character?
        for index in text[argumentsStart...].indices {
            let character = text[index]
            if quoted {
                if escaped {
                    if character == "(" { return nil }
                    escaped = false
                }
                else if character == "\\" { escaped = true }
                else if character == "\"" { quoted = false }
                continue
            }
            switch character {
            case "\"": quoted = true
            case "(":
                // An argument may itself invoke a mutating function. Accept grouping.
                guard previous == nil || [",", "(", "=", "&", "|", "!"].contains(previous) else { return nil }
                depth += 1
            case ")":
                depth -= 1
                if depth == 0 {
                    var commentDepth = 0
                    guard commentsOnly(text[text.index(after: index)...], depth: &commentDepth), commentDepth == 0 else { return nil }
                    return text[argumentsStart..<index].drop(while: \.isWhitespace)
                }
            case "/", "#", "{", "}", ";": return nil
            case "=":
                let preceding = index == argumentsStart ? nil : text[text.index(before: index)]
                let following = text[text.index(after: index)...].first
                guard following == "=" || ["=", "!", "<", ">"].contains(preceding) else { return nil }
            default: break
            }
            if !character.isWhitespace { previous = character }
        }
        return nil
    }

    private static func commentsOnly(_ line: Substring, depth: inout Int) -> Bool {
        var rest = line
        while !rest.isEmpty {
            if depth == 0 {
                rest = rest.drop(while: \.isWhitespace)
                if rest.isEmpty || rest.hasPrefix("//") { return true }
            }
            if rest.hasPrefix("/*") { depth += 1; rest = rest.dropFirst(2) }
            else if depth > 0 && rest.hasPrefix("*/") { depth -= 1; rest = rest.dropFirst(2) }
            else if depth > 0 { rest = rest.dropFirst() }
            else { return false }
        }
        return true
    }
}

/// The named failures and edits witnessed since the last passing test run.
struct FailedTestRunRecord: Codable, Hashable, Sendable {
    static let maximumTests = 64
    static let maximumExpectations = 4

    struct Test: Codable, Hashable, Sendable {
        let name: String
        var runs = 0
        var edits = 0
        var expectations: [TestFailureDigest.Expectation] = []

        var contradiction: String?

        func provenContradiction(orderedValues: (TestFailureDigest.Expectation, TestFailureDigest.Expectation) -> (String, String)?) -> String? {
            for (index, first) in expectations.enumerated() {
                guard let subject = first.subject else { continue }
                for other in expectations.dropFirst(index + 1) where other.subject == subject && other.value != first.value {
                    guard let (earlier, later) = orderedValues(first, other) else { continue }
                    let name = name.hasSuffix("()") ? String(name.dropLast(2)) : name
                    return "\(name) expects both \(earlier) and \(later) from \(subject): it cannot pass. Fix the test."
                }
            }
            return nil
        }
    }

    private(set) var runs = 0
    private(set) var tests: [Test] = []

    static func failures(in output: String) -> [TestFailureDigest.Failure] {
        let listed = TestFailureDigest.listed(in: output).failures
        let raw = TestFailureDigest.report(in: output)?.failures ?? []
        return raw.isEmpty ? listed : raw
    }

    mutating func recordFailure(_ failures: [TestFailureDigest.Failure],
        orderedValues: (TestFailureDigest.Expectation, TestFailureDigest.Expectation) -> (String, String)? = { _, _ in nil }) {
        runs += 1
        let previous = Dictionary(uniqueKeysWithValues: tests.map { ($0.name, $0) })
        var current: [Test] = []
        var indices: [String: Int] = [:]
        for failure in failures where failure.name.utf8.count <= 160 {
            let index: Int
            if let existing = indices[failure.name] {
                index = existing
            } else {
                guard current.count < Self.maximumTests else { continue }
                index = current.count
                indices[failure.name] = index
                var test = previous[failure.name] ?? Test(name: failure.name)
                test.runs += 1
                current.append(test)
            }
            if failure.expectations.isEmpty, let message = failure.message,
               let expectation = TestFailureDigest.expectation(in: message, location: failure.location) {
                current[index].expectations.remember(expectation)
            }
            for expectation in failure.expectations { current[index].expectations.remember(expectation) }
        }
        for index in current.indices {
            current[index].contradiction = current[index].provenContradiction(orderedValues: orderedValues)
        }
        for var test in tests where indices[test.name] == nil && current.count < Self.maximumTests {
            test.runs = 0
            test.edits = 0
            current.append(test)
        }
        tests = current
    }

    mutating func recordEdits(paths: [String], observedCommandEdits: Int = 0) {
        guard !tests.isEmpty else { return }
        let edits = Set(paths).filter { !Self.isTestPath($0) }.count + observedCommandEdits
        for index in tests.indices where tests[index].runs > 0 { tests[index].edits += edits }
    }

    static func isTestPath(_ path: String) -> Bool {
        let parts = path.split(separator: "/")
        if parts.dropLast().contains(where: {
            let lower = $0.lowercased()
            return ["test", "tests", "__tests__"].contains(lower) || $0.hasSuffix("Tests") || lower.hasSuffix("_tests")
        }) {
            return true
        }
        guard let filename = parts.last else { return false }
        let name = (String(filename) as NSString).deletingPathExtension
        let lower = name.lowercased()
        return lower.hasPrefix("test_") || lower.hasSuffix("_test") || lower.hasSuffix("_tests")
            || lower.hasSuffix(".test") || lower.hasSuffix(".spec") || name.hasSuffix("Test") || name.hasSuffix("Tests")
    }

    var details: [String] {
        let persistent = tests.filter { $0.runs == runs }
        guard let first = persistent.first else { return [] }
        let listed = persistent.sorted { $0.name < $1.name }.prefix(6)
        return ["These tests have failed in \(runs) test runs in a row while the code was edited \(first.edits) times."]
            + listed.map { test in
                AgentToolbox.boundedUTF8(test.name, maximumBytes: 84) + (test.expectations.last.map { expectation in
                    " — " + AgentToolbox.boundedUTF8(expectation.text, maximumBytes: 96)
                        + (expectation.location.map { " (\(String(decoding: $0.utf8.suffix(72), as: UTF8.self)))" } ?? "")
                } ?? "")
            }
    }

    var contradiction: String? {
        tests.filter { $0.runs > 0 }.sorted { $0.name < $1.name }.lazy.compactMap(\.contradiction).first
    }
}

private extension Array where Element == TestFailureDigest.Expectation {
    mutating func remember(_ expectation: Element) {
        // Repeated observations of the same assertion still make it the latest one.
        removeAll { $0 == expectation }
        append(expectation)
        if count > FailedTestRunRecord.maximumExpectations { removeFirst() }
    }
}
