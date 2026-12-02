import Foundation
import MLXLMCommon
import XCTest
@testable import LLMini

/// Replay of supplied trace snapshots through the output filters (harness spec
/// 9.1, "Output filters"): every terminal result whose raw output is known goes
/// through the filters of spec 6.6 again. Every distinct compiler error and every
/// failing test survives (shown, or counted where the filter caps the list), and
/// what the model reads stays within the limits of 6.6.
///
/// The raw output is the failed build's command log the project kept (`cmdlogs`),
/// a temporary command log the app still has, or the recorded result itself when
/// it was short enough to be the whole output. The replay reads an external
/// snapshot and rewrites paths into a scratch folder before filtering.
final class HarnessOutputFilterReplayTests: XCTestCase {
    func testRecordedOutputsKeepEveryErrorAndFailingTestWithinTheLimits() async throws {
        let traces = try HarnessReplayTraces.require()
        let logs = OutputReplay.commandLogs(in: traces.commandLogs)
        let filters = AgentHarnessConfiguration.default.outputFilters
        var table = ["chat  model                        terminal  replayed (log/tmp/result)  before B  after B  saved"]
        var totals = (terminal: 0, replayed: 0, before: 0, after: 0, allStored: 0)
        var checked = (builds: 0, errors: 0, tests: 0, failingTests: 0)
        var storedViolations = 0
        var kinds: [String: (count: Int, before: Int, after: Int)] = [:]
        var storedCopies = 0
        for chat in traces.cases.chats {
            let trace = try traces.load(chat: chat)
            let replay = try OutputReplay(chat: chat)
            defer { replay.close() }
            // The run's own copy of each result, as the run keeps it.
            let store = AgentRuntime.StateStore(state: AgentRuntime.AgentState(task: "Replay chat \(chat)"))
            var row = (terminal: 0, replayed: 0, before: 0, after: 0, sources: [OutputReplay.Source: Int]())
            for (index, tool) in trace.tools.enumerated() where tool.name == TerminalToolbox.toolName {
                row.terminal += 1
                totals.allStored += tool.content.utf8.count
                guard let command = tool.arguments["command"]?.asString(),
                      let recorded = OutputReplay.recorded(tool.content, logs: logs) else { continue }
                let label = "chat \(chat) result \(index) `\(command.prefix(80))`"
                storedViolations += OutputReplay.violations(tool.content, command: command, filters: filters).count
                let after = await replay.observe(recorded, stored: tool.content, command: command, filters: filters)
                XCTAssertEqual(OutputReplay.violations(after.observation, command: command, filters: filters), [],
                               "\(label)\n\(after.observation)")
                let built = OutputReplay.checkBuildErrors(after, label: label)
                checked.builds += built > 0 ? 1 : 0
                checked.errors += built
                let tests = OutputReplay.checkFailingTests(after, label: label)
                checked.tests += tests > 0 ? 1 : 0
                checked.failingTests += tests
                // The copy a Resume, a canonical recovery and the progress and finish
                // lines read holds the whole result, and reads the same.
                let copy = await OutputReplay.storedCopy(after.observation, recorded: recorded, in: store)
                XCTAssertTrue(copy.hasSuffix(after.observation), "\(label): the stored copy is cut\n\(copy.suffix(400))")
                XCTAssertFalse(copy.contains("middle omitted"), label)
                XCTAssertEqual(AgentRuntime.TerminalVerificationOutput.classify(copy),
                               AgentRuntime.TerminalVerificationOutput.classify(after.observation), label)
                var live = AgentProgressLinePolicy.Checks(), kept = AgentProgressLinePolicy.Checks()
                live.consume(after.observation)
                kept.consume(copy)
                XCTAssertEqual(kept, live, label)
                storedCopies += 1
                let kind = OutputReplay.kind(after.observation)
                kinds[kind, default: (0, 0, 0)].count += 1
                kinds[kind, default: (0, 0, 0)].before += tool.content.utf8.count
                kinds[kind, default: (0, 0, 0)].after += after.observation.utf8.count
                row.replayed += 1
                row.sources[recorded.source, default: 0] += 1
                row.before += tool.content.utf8.count
                row.after += after.observation.utf8.count
            }
            let saved = row.before == 0 ? 0 : 100 - row.after * 100 / row.before
            table.append(String(format: "%4ld  %@  %8ld  %8ld (%ld/%ld/%ld)  %8ld  %7ld  %4ld%%", chat,
                                (trace.model.prefix(28) as Substring).padding(toLength: 28, withPad: " ", startingAt: 0) as NSString,
                                row.terminal, row.replayed, row.sources[.projectLog] ?? 0, row.sources[.temporaryLog] ?? 0,
                                row.sources[.result] ?? 0, row.before, row.after, saved))
            totals.terminal += row.terminal
            totals.replayed += row.replayed
            totals.before += row.before
            totals.after += row.after
        }
        table.append(String(format: "all   %@  %8ld  %8ld                    %8ld  %7ld  %4ld%%",
                            String(repeating: " ", count: 28) as NSString, totals.terminal,
                            totals.replayed, totals.before, totals.after,
                            totals.before == 0 ? 0 : 100 - totals.after * 100 / totals.before))
        table.append("all terminal results as recorded: \(totals.allStored) B; checked \(checked.builds) failed builds "
            + "(\(checked.errors) distinct errors) and \(checked.tests) failed test runs (\(checked.failingTests) failing tests); "
            + "\(storedCopies) stored copies whole")
        for (kind, value) in kinds.sorted(by: { $0.key < $1.key }) {
            table.append(String(format: "  %@: %ld results, %ld B → %ld B", kind as NSString, value.count, value.before, value.after))
        }
        print("OUTPUT FILTER REPLAY\n" + table.joined(separator: "\n"))
        XCTAssertGreaterThan(totals.replayed, 300, "most recorded terminal results replay")
        XCTAssertGreaterThan(checked.builds, 50)
        XCTAssertGreaterThan(checked.tests, 30)
        // What the model read then breaks these limits: the test asserts what changed.
        XCTAssertGreaterThan(storedViolations, 100)
        XCTAssertLessThan(totals.after, totals.before)
    }

    /// `read_file` without `line_count` in the recorded runs: what a page of at most
    /// 200 lines (and the line that says how long the file is) leaves of them.
    func testRecordedDefaultReadsShrinkToTwoHundredLines() throws {
        let traces = try HarnessReplayTraces.require()
        var reads = 0, before = 0, after = 0
        for chat in traces.cases.chats {
            for tool in try traces.load(chat: chat).tools
            where tool.name == "read_file" && tool.arguments["line_count"] == nil {
                var lines = tool.content.components(separatedBy: "\n")
                guard let header = lines.first, header.hasPrefix("["), header.contains(" · lines "),
                      lines.count > 202, lines.last == "[End of file]" else { continue }
                let total = lines.count - 2
                reads += 1
                before += tool.content.utf8.count
                lines = Array(lines.prefix(201)) + ["… (more available; file has \(total) lines; call read_file with start_line 201)"]
                lines[0] = header.replacingOccurrences(of: #"-\d+\]$"#, with: "-200]", options: .regularExpression)
                after += lines.joined(separator: "\n").utf8.count
            }
        }
        print("READ_FILE REPLAY: \(reads) whole-file reads over 200 lines, \(before) B → \(after) B")
        XCTAssertGreaterThan(reads, 5)
        XCTAssertLessThan(after, before)
    }
}

/// Terminal results and raw outputs supplied for replay.
final class OutputReplay {
    enum Source: Hashable { case projectLog, temporaryLog, result }

    struct Recorded {
        let raw: String
        let exitStatus: Int32?
        let signal: Int32?
        let source: Source
        /// The notes the app added after the output ("This command replaced …").
        var notes: [String] = []
    }

    struct After {
        let observation: String
        /// The raw output with recorded paths mapped into the scratch folder.
        let raw: String
        let policy: WorkspacePathPolicy
    }

    /// Every `.llmini-command-logs/<id>.log` of the recorded projects, by id.
    static func commandLogs(in folder: URL) -> [String: URL] {
        var logs: [String: URL] = [:]
        for project in (try? FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)) ?? [] {
            for log in (try? FileManager.default.contentsOfDirectory(at: project, includingPropertiesForKeys: nil)) ?? []
            where log.pathExtension == "log" {
                logs[log.deletingPathExtension().lastPathComponent] = log
            }
        }
        return logs
    }

    /// The status, and the raw output, of a recorded terminal result; nil when the
    /// output is not known (a long result whose log is gone, a refusal, a timeout).
    static func recorded(_ stored: String, logs: [String: URL]) -> Recorded? {
        let lines = stored.components(separatedBy: "\n")
        guard let first = lines.first, first.hasSuffix("]") else { return nil }
        var exitStatus: Int32?, signal: Int32?
        if first.hasPrefix("[exit status ") {
            exitStatus = Int32(first.dropFirst("[exit status ".count).dropLast().prefix { $0 == "-" || $0.isNumber })
        } else if first.hasPrefix("[terminated by signal ") {
            signal = Int32(first.dropFirst("[terminated by signal ".count).dropLast())
        }
        guard exitStatus != nil || signal != nil else { return nil }
        let notes = Array(lines.reversed().prefix { $0.hasPrefix(AgentWriteDiscipline.commandReplacementLead) }.reversed())
        if let range = stored.range(of: #"Full captured command log: \.llmini-command-logs/[0-9a-f-]{36}\.log"#,
                                    options: .regularExpression) {
            let id = String(stored[range].dropFirst("Full captured command log: .llmini-command-logs/".count).dropLast(4))
            guard let url = logs[id], let text = try? String(contentsOf: url, encoding: .utf8) else { return nil }
            return Recorded(raw: text, exitStatus: exitStatus, signal: signal, source: .projectLog, notes: notes)
        }
        if let range = stored.range(of: #"Full command output: /\S+\.log"#, options: .regularExpression) {
            let path = String(stored[range].dropFirst("Full command output: ".count))
            guard let text = try? String(contentsOfFile: path, encoding: .utf8) else { return nil }
            return Recorded(raw: text, exitStatus: exitStatus, signal: signal, source: .temporaryLog, notes: notes)
        }
        // A short result was the whole output, after the failing tests the app put first
        // and before the notes it added at the end.
        guard !stored.contains("\nBuild failed: "), !stored.contains("Files and Folders") else { return nil }
        var body = Array(lines.dropFirst())
        if TestFailureDigest.leads(stored) {
            while let line = body.first, line.hasPrefix(TestFailureDigest.failuresLead) || line.hasPrefix(TestFailureDigest.crashLead)
                    || line.hasPrefix("- ") || line.hasPrefix("…and ") || line.hasPrefix("Reported by: ")
                    || line.hasPrefix("Running when it crashed: ") {
                body.removeFirst()
            }
        }
        body.removeLast(notes.count)
        return Recorded(raw: body.joined(separator: "\n"), exitStatus: exitStatus, signal: signal, source: .result, notes: notes)
    }

    // MARK: One chat's scratch project

    private let root: URL
    private let policy: WorkspacePathPolicy
    private let history = ModelBuildFailureHistory()
    private let runID = UUID()
    /// The recorded project's folder, learnt from the first failed build that names it.
    private var projectRoot: String?
    /// Source lines the recorded build reports showed, by file: the scratch files hold them.
    private var sources: [String: [Int: String]] = [:]
    private let home = FileManager.default.homeDirectoryForCurrentUser.path

    init(chat: Int) throws {
        root = TestFixtureDirectory.root.appendingPathComponent("OutputReplay-\(chat)-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        policy = WorkspacePathPolicy(rootURL: root.resolvingSymlinksInPath())
    }

    func close() {
        try? CommandOutputLog.erase(runIDs: [runID])
        try? FileManager.default.removeItem(at: root)
    }

    /// The recorded output through the filters, as the terminal tool shows it now.
    func observe(_ recorded: Recorded, stored: String, command: String,
                 filters: AgentHarnessConfiguration.OutputFilters) async -> After {
        learnProjectRoot(raw: recorded.raw, stored: stored)
        writeSources(from: stored)
        let raw = movedIntoScratch(recorded.raw)
        let result = TerminalRunner.ExecutionResult(transcript: raw, exitStatus: recorded.exitStatus,
                                                    terminationSignal: recorded.signal)
        let action = TerminalBuildVerification.action(command)
        let counts = action == "test" ? ProjectTestSummaryParser.parse(raw) : nil
        let receipt = action.map {
            AgentRuntime.ProjectCommandReceipt(
                commandKind: "terminal", action: $0, packageManifestPath: nil, testFilter: nil,
                processExitStatus: recorded.exitStatus, terminationSignal: recorded.signal,
                executedTests: counts?.executed, passedTests: counts?.passed, workspaceEffect: .unchanged,
                workspaceObservation: nil)
        }
        let observation = await TerminalToolbox.modelObservation(
            of: result, command: movedIntoScratch(command), policy: policy, buildFailureHistory: history,
            verificationSucceeded: receipt?.verificationSucceeded, runID: runID, apiReferenceAvailable: true,
            filters: filters, notes: recorded.notes)
        return After(observation: observation, raw: raw, policy: policy)
    }

    /// The recorded project folder becomes the scratch folder; any other path in the
    /// recorded home directory becomes one under /private/var/empty, which nothing reads.
    private func movedIntoScratch(_ text: String) -> String {
        var text = text
        if let projectRoot { text = text.replacingOccurrences(of: projectRoot + "/", with: "\u{1}") }
        text = text.replacingOccurrences(of: home + "/", with: "/private/var/empty/replay-home/")
        return text.replacingOccurrences(of: "\u{1}", with: policy.workspaceRoot.path + "/")
    }

    private func learnProjectRoot(raw: String, stored: String) {
        guard projectRoot == nil else { return }
        let located = try! NSRegularExpression(pattern: #"^(?:error: )?(/[^:\n]+\.swift):\d+:\d+"#, options: .anchorsMatchLines)
        let absolutes = located.matches(in: raw, range: NSRange(raw.startIndex..., in: raw))
            .compactMap { Range($0.range(at: 1), in: raw).map { String(raw[$0]) } }
        guard let first = absolutes.first else { return }
        // The recorded report named the same file relative to the project.
        let relatives = stored.components(separatedBy: "\n").compactMap { line -> String? in
            line.range(of: #"^[^\s/][^:]*\.swift:"#, options: .regularExpression).map { String(line[$0].dropLast()) }
        }
        for absolute in absolutes {
            if let relative = relatives.first(where: { absolute.hasSuffix("/" + $0) }) {
                projectRoot = String(absolute.dropLast(relative.count + 1))
                return
            }
        }
        for marker in ["/Sources/", "/Tests/"] {
            if let range = first.range(of: marker) { projectRoot = String(first[..<range.lowerBound]); return }
        }
    }

    /// The source lines a recorded build report showed ("12 | code" under an error,
    /// or under "Same error as the last build"), written into the scratch files.
    private func writeSources(from stored: String) {
        var file: String?
        var touched = Set<String>()
        for line in stored.components(separatedBy: "\n") {
            if let header = line.range(of: #"^[^\s/|][^:|]*\.[A-Za-z0-9]+:\d+:"#, options: .regularExpression) {
                let path = String(line[header].split(separator: ":").first ?? "")
                file = path.split(separator: "/").contains("..") ? nil : path
                continue
            }
            if line.hasPrefix("Same error as the last build"), let at = line.range(of: " It is at ") {
                let path = String(line[at.upperBound...].split(separator: ":").first ?? "")
                file = path.hasPrefix("/") || path.split(separator: "/").contains("..") ? nil : path
                continue
            }
            guard let file, let bar = line.range(of: " | "),
                  let number = Int(line[..<bar.lowerBound].trimmingCharacters(in: .whitespaces)), number > 0, number < 100_000
            else { continue }
            sources[file, default: [:]][number] = String(line[bar.upperBound...])
            touched.insert(file)
        }
        for path in touched {
            guard let lines = sources[path], let last = lines.keys.max() else { continue }
            let text = (1...last).map { lines[$0] ?? "" }.joined(separator: "\n") + "\n"
            let url = policy.workspaceRoot.appendingPathComponent(path)
            try? FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try? Data(text.utf8).write(to: url)
        }
    }

    /// The copy the run keeps of a result (its tool history): what the model reads
    /// after a Resume or a canonical recovery, and what the progress and finish
    /// lines read.
    static func storedCopy(_ observation: String, recorded: Recorded, in store: AgentRuntime.StateStore) async -> String {
        let failed = recorded.signal != nil || (recorded.exitStatus ?? 0) != 0
        let status = recorded.signal.map { "signal \($0)" } ?? "exit status \(recorded.exitStatus ?? -1)"
        let state = await store.record(AgentRuntime.ToolResult(
            callID: UUID(), toolName: TerminalToolbox.toolName, content: observation,
            error: failed ? .providerFailure("the command ended with \(status)") : nil,
            startedAt: .now, finishedAt: .now, attempt: 1, wasTruncated: false,
            outcomeKind: failed ? .failed : .succeeded, processMayHaveStarted: true))
        return state.toolHistory.last?.content ?? ""
    }

    // MARK: Checks

    /// What a result became under the filters, for the measurement.
    static func kind(_ observation: String) -> String {
        let body = observation.components(separatedBy: "\n").dropFirst()
        if observation.contains("\nBuild failed: ") { return "failed build" }
        if TestFailureDigest.leads(observation) { return "failed tests" }
        if body.first?.hasPrefix("BUILD OK (") == true { return "BUILD OK" }
        if body.first?.hasPrefix(TestFailureDigest.passLead) == true { return "TESTS OK" }
        if body.count == 1, body.first?.hasSuffix(" with no output.") == true { return "no output" }
        if observation.contains(" lines skipped; ") { return "long, cut" }
        return "shown whole"
    }

    /// What breaks a limit of spec 6.6 in a result the model reads.
    static func violations(_ observation: String, command: String,
                           filters: AgentHarnessConfiguration.OutputFilters) -> [String] {
        var found: [String] = []
        if observation.utf8.count > filters.maximumResultBytes { found.append("\(observation.utf8.count) bytes") }
        let lines = observation.components(separatedBy: "\n")
        let body = Array(lines.dropFirst())
        let empty = body.count == 1 && body[0].hasSuffix(" with no output.")
        if !empty, !observation.contains("Full command output: "), !observation.contains("; full log: "),
           !observation.contains("Full captured command log: "), !observation.contains("Full command output could not be saved") {
            found.append("names no log of the full output")
        }
        let errors = lines.filter { $0.range(of: #"^[^\s].*?:\d+:\d+: (?:error: )?"#, options: .regularExpression) != nil
            && !$0.hasPrefix("Same error") }
        if observation.contains("\nBuild failed: ") {
            if errors.count > filters.buildErrors { found.append("\(errors.count) errors shown") }
            if !lines.contains(where: { $0.hasSuffix(" errors total") || $0.hasSuffix(" error total") }) {
                found.append("no count of all errors")
            }
            for (index, line) in lines.enumerated() where errors.contains(line) {
                let next = lines[(index + 1)...].prefix { !errors.contains($0) && !$0.hasPrefix("…and ") && !$0.hasSuffix(" total") }
                if next.count > 2 { found.append("\(next.count) lines under an error") }
            }
        }
        if TestFailureDigest.leads(observation) {
            let named = body.prefix { !$0.hasPrefix("…and ") && ($0.hasPrefix("- ") || $0.hasPrefix(TestFailureDigest.failuresLead)
                || $0.hasPrefix(TestFailureDigest.crashLead) || $0.hasPrefix("Reported by: ") || $0.hasPrefix("Running when it crashed: ")) }
                .filter { $0.hasPrefix("- ") }
            if named.count > filters.failingTests { found.append("\(named.count) failing tests named") }
        }
        if TerminalVerificationClassifier.swiftPackageAction(for: command) == "test",
           TestFailureDigest.leads(observation) || body.first?.hasPrefix(TestFailureDigest.passLead) == true {
            let runner = body.filter { TestFailureDigest.isRunnerLine($0)
                && $0.range(of: #"^(?:Executed \d+ tests?, with \d+ failures?|\W*Test run with \d+ tests?\b.*(?:passed|failed) after)"#,
                            options: .regularExpression) == nil }
            if !runner.isEmpty { found.append("\(runner.count) runner lines kept") }
        }
        // A long output: at most the head, the tail, the error lines between and their marks.
        let shown = body.filter { !$0.hasPrefix("Full command output") && !$0.hasPrefix("Full captured command log") }
        if shown.joined(separator: "\n").utf8.count > max(filters.longOutputBytes, 8_000) + 4_000 {
            let cut = shown.contains { $0.hasPrefix("[… ") && $0.contains(" skipped") }
            let limit = filters.headLines + filters.tailLines + 2 * filters.skippedErrorLines + 40
            if !cut && shown.contains(where: { $0.utf8.count > filters.maximumLineBytes }) { found.append("long output shown whole") }
            if shown.count > limit { found.append("\(shown.count) lines shown") }
            if cut, shown.contains(where: { $0.utf8.count > filters.maximumLineBytes && !$0.hasPrefix("[… ") }) {
                found.append("a shown line over \(filters.maximumLineBytes) bytes")
            }
        }
        return found
    }

    /// Every distinct compiler error of the raw output is shown (the first
    /// `buildErrors` in the compiler's order) or counted. Returns how many there were.
    static func checkBuildErrors(_ after: After, label: String, file: StaticString = #filePath, line: UInt = #line) -> Int {
        guard after.observation.contains("\nBuild failed: ") else { return 0 }
        let errors = ModelBuildDiagnostics.report(in: after.raw, policy: after.policy, failed: true).errors
        XCTAssertFalse(errors.isEmpty, label, file: file, line: line)
        var heads: [ModelBuildDiagnostics.Diagnostic] = []
        for error in errors where !heads.contains(where: { $0.path == error.path && $0.message == error.message }) {
            heads.append(error)
        }
        let lines = after.observation.components(separatedBy: "\n")
        // A path may hold spaces ("macro expansion @State"): entries are matched whole.
        let entries = Set(errors.map { "\($0.path):\($0.line):\($0.column): error: \($0.message)" })
        let shown = lines.filter { entries.contains($0) }
        let filters = AgentHarnessConfiguration.default.outputFilters
        XCTAssertEqual(shown, heads.prefix(filters.buildErrors).map { "\($0.path):\($0.line):\($0.column): error: \($0.message)" },
                       "\(label)\n\(after.observation)", file: file, line: line)
        for head in heads.prefix(filters.buildErrors) {
            let more = errors.filter { $0.path == head.path && $0.message == head.message && $0 != head }
            guard let low = more.map(\.line).min(), let high = more.map(\.line).max() else { continue }
            let place = low == high ? "line \(low)" : "lines \(low)–\(high)"
            XCTAssertTrue(lines.contains("…and \(more.count) more like this at \(place)."), "\(label)\n\(after.observation)",
                          file: file, line: line)
        }
        let qualifier = errors.count == ModelBuildDiagnostics.maximumErrors ? "at least " : ""
        let total = lines.contains("\(qualifier)\(errors.count) error\(errors.count == 1 ? "" : "s") total")
            || lines.contains("at least \(errors.count) errors total")
        XCTAssertTrue(total, "\(label)\n\(after.observation)", file: file, line: line)
        // The other error lines (a manifest that does not compile, a failed
        // emit-module job) are shown too; the compiler's per-file job lines are noise.
        let others = Set(after.raw.components(separatedBy: "\n").map { $0.trimmingCharacters(in: .whitespaces) }.filter {
            $0.hasPrefix("error: ") && !$0.contains(".swift:") && !$0.contains("SwiftCompile") && !$0.contains("SwiftDriver")
                && !$0.contains("SwiftEmitModule") && $0 != "error: Build failed"
                && $0.range(of: #"^error: \S+:\d+:\d+ "#, options: .regularExpression) == nil
        })
        for other in others.sorted() {
            XCTAssertTrue(after.observation.contains(other), "\(label): \(other)\n\(after.observation)", file: file, line: line)
        }
        return errors.count
    }

    /// Every failing test of the raw output is named (the first `failingTests`, as
    /// many as fit the byte bound) or counted. Returns how many there were.
    static func checkFailingTests(_ after: After, label: String, file: StaticString = #filePath, line: UInt = #line) -> Int {
        guard TestFailureDigest.leads(after.observation),
              let report = TestFailureDigest.report(in: after.raw), !report.failures.isEmpty else { return 0 }
        let names = report.failures.map(\.name)
        let listed = TestFailureDigest.listed(in: after.observation).failures.map(\.name)
        XCTAssertTrue(after.observation.contains("\n" + TestFailureDigest.failuresLead + "\(names.count)):"),
                      "\(label)\n\(after.observation)", file: file, line: line)
        XCTAssertFalse(listed.isEmpty, label, file: file, line: line)
        XCTAssertEqual(listed, Array(names.prefix(listed.count)), "\(label)\n\(after.observation)", file: file, line: line)
        // The list keeps each message, and the place: the project's own path to the
        // file where it could find it, the runner's file name otherwise.
        let entries = TestFailureDigest.listed(in: after.observation).failures
        for (entry, failure) in zip(entries, report.failures) {
            XCTAssertTrue(failure.location.map { entry.location?.hasSuffix($0) == true } ?? (entry.location == nil),
                          "\(label): \(entry.name) \(entry.location ?? "-") \(failure.location ?? "-")", file: file, line: line)
            XCTAssertEqual(entry.message, failure.message, "\(label): \(entry.name)", file: file, line: line)
        }
        if listed.count < names.count {
            XCTAssertTrue(after.observation.contains("\n…and \(names.count - listed.count) more."),
                          "\(label)\n\(after.observation)", file: file, line: line)
        }
        return names.count
    }
}

extension HarnessReplayTrace.Tool {
    /// The same call with its result as `replacement` reads, or as recorded.
    func with(content replacement: String?) -> Self {
        guard let replacement else { return self }
        return .init(name: name, date: date, outcome: outcome, summary: summary, requestText: requestText,
                     relativePath: relativePath, resultingFileText: resultingFileText, callIdentifier: callIdentifier,
                     content: replacement, passIndex: passIndex)
    }
}

extension HarnessReplay {
    /// The terminal results of a recorded run as the output filters show them now
    /// (spec 6.6), wherever the raw output is known, by the result's place among
    /// the run's tool events; the detectors and fingerprints read these in place
    /// of the recorded text.
    static func filteredContents(_ trace: HarnessReplayTrace, commandLogs: URL) async throws -> [Int: String] {
        let logs = OutputReplay.commandLogs(in: commandLogs)
        let replay = try OutputReplay(chat: trace.chat)
        defer { replay.close() }
        var contents: [Int: String] = [:]
        for (index, tool) in trace.tools.enumerated() where tool.name == TerminalToolbox.toolName {
            guard let command = tool.arguments["command"]?.asString(),
                  let recorded = OutputReplay.recorded(tool.content, logs: logs) else { continue }
            contents[index] = await replay.observe(recorded, stored: tool.content, command: command,
                                                   filters: AgentHarnessConfiguration.default.outputFilters).observation
        }
        return contents
    }
}
