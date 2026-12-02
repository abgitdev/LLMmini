import Foundation
import XCTest
import MLXLMCommon
@testable import LLMini

/// Replays supplied trace events through the harness without loading a model (spec 9.1).
final class HarnessReplayTests: XCTestCase {
    /// Every recorded run loads, and every tool call in it gets a fingerprint,
    /// taken on the terminal results as the output filters show them now (spec 6.6).
    func testEveryRecordedRunReplays() async throws {
        let traces = try HarnessReplayTraces.require()
        var lines: [String] = []
        for chat in traces.cases.chats {
            let trace = try traces.load(chat: chat)
            XCTAssertFalse(trace.passes.isEmpty, "chat \(chat) has passes")
            XCTAssertFalse(trace.metrics.isEmpty, "chat \(chat) has per-pass metrics")
            let contents = try await HarnessReplay.filteredContents(trace, commandLogs: traces.commandLogs)
            let replay = HarnessReplay.fingerprints(trace, contents: contents)
            XCTAssertEqual(replay.steps.count, trace.tools.filter { !$0.isAppNotice }.count, "chat \(chat): one fingerprint per call")
            XCTAssertTrue(replay.steps.allSatisfy { !$0.actionKey.isEmpty && !$0.stateHash.isEmpty && !$0.observationKey.isEmpty })
            lines.append("chat \(chat) \(trace.model): passes=\(trace.passes.count) tools=\(trace.tools.count) "
                + "longestRepeat=\(replay.longestIdenticalRepeat) failedChecks=\(replay.steps.filter { $0.errorSignature != nil }.count)")
        }
        print(lines.joined(separator: "\n"))
    }

    /// Repeated no-op edits produce the same action fingerprint at an unchanged state.
    func testIdenticalLoopIsOneActionAtOneState() throws {
        let traces = try HarnessReplayTraces.require()
        let chat = traces.cases.identicalLoopChat
        let trace = try traces.load(chat: chat)
        let replay = HarnessReplay.fingerprints(trace)
        XCTAssertGreaterThanOrEqual(replay.longestIdenticalRepeat, 100)
        // The successful runs never repeat a call at an unchanged state that long.
        for chat in traces.cases.successfulFingerprintChats {
            let other = HarnessReplay.fingerprints(try traces.load(chat: chat))
            XCTAssertLessThan(other.longestIdenticalRepeat, 4, "chat \(chat)")
        }
    }

    /// A repeatedly failing test has one error signature in the filtered terminal output.
    func testPersistentFailingTestHasOneSignature() async throws {
        let traces = try HarnessReplayTraces.require()
        let trace = try traces.load(chat: traces.cases.failingTestChat)
        let contents = try await HarnessReplay.filteredContents(trace, commandLogs: traces.commandLogs)
        let signatures = HarnessReplay.fingerprints(trace, contents: contents).steps.compactMap(\.errorSignature)
            .filter { $0.kind == .test }
        let items = signatures.flatMap(\.items).filter { $0.contains("testOperationReplacement") }
        // The signature uses the test name and ignores changing values and line numbers.
        XCTAssertGreaterThanOrEqual(items.count, 7)
        XCTAssertEqual(Set(items).count, 1, "\(Set(items))")
    }
}

/// Feeds a recorded run through the harness code. Each step is a tool result with
/// the fingerprint the harness computes for it (spec 5.1).
enum HarnessReplay {
    struct Step {
        let tool: HarnessReplayTrace.Tool
        let minutes: Double
        let actionKey: String
        let observationKey: String
        let errorSignature: AgentStepFingerprint.ErrorSignature?
        let stateHash: String
        let textKey: String
    }

    struct Result {
        let steps: [Step]
        /// The longest run of consecutive calls with the same action at the same state.
        var longestIdenticalRepeat: Int {
            var longest = 0, current = 0
            var previous: (String, String)?
            for step in steps {
                let key = (step.actionKey, step.stateHash)
                if let previous, previous == key { current += 1 } else { current = 1 }
                previous = key
                longest = max(longest, current)
            }
            return longest
        }
    }

    /// `contents`: a terminal result as the output filters show it now, by the
    /// result's place among the run's tool events (`filteredContents`); a result
    /// not in it is read as recorded.
    static func fingerprints(_ trace: HarnessReplayTrace, contents: [Int: String] = [:]) -> Result {
        var state = ReplayProjectState()
        var steps: [Step] = []
        var answers: [Int: String] = [:]
        for case .pass(let pass) in trace.events { answers[pass.index] = pass.answer }
        var callsByPass: [Int: [String]] = [:]
        var toolIndex = -1
        for event in trace.events {
            if case .tool = event { toolIndex += 1 }
            guard case .tool(let recorded) = event, !recorded.isAppNotice else { continue }
            let tool = recorded.with(content: contents[toolIndex])
            let arguments = tool.arguments
            let action = AgentStepFingerprint.actionKey(name: tool.name, arguments: arguments)
            callsByPass[tool.passIndex, default: []].append(action)
            state.apply(tool)
            let kind = checkKind(tool)
            let signature = kind.flatMap { tool.outcome == "succeeded" && !TestFailureDigest.leads(tool.content)
                && !tool.content.contains("\nBuild failed: ") ? nil
                : AgentStepFingerprint.errorSignature(kind: $0, output: tool.content) }
            steps.append(Step(
                tool: tool, minutes: trace.minutes(at: tool.date), actionKey: action,
                observationKey: AgentStepFingerprint.observationKey(tool.content), errorSignature: signature,
                stateHash: state.digest,
                textKey: AgentStepFingerprint.textKey(answer: answers[tool.passIndex] ?? "", actionKeys: callsByPass[tool.passIndex] ?? [])))
        }
        return Result(steps: steps)
    }

    static func checkKind(_ tool: HarnessReplayTrace.Tool) -> AgentStepFingerprint.ErrorSignature.Kind? {
        guard tool.name == TerminalToolbox.toolName || tool.name == WorkspaceCommandToolbox.toolName else { return nil }
        let command = tool.arguments["command"]?.asString() ?? ""
        switch TerminalVerificationClassifier.action(for: command) {
        case "test": return .test
        case "build": return .build
        default: return nil
        }
    }
}

/// The project as a recorded run left it, rebuilt from its tool results: a written
/// file's resulting text is known; anything else a call may have changed counts as
/// a change. Conservative on purpose: a replay must never see a repeat at an
/// unchanged state where the real project may have changed.
struct ReplayProjectState {
    private var files: [String: String] = [:]
    private var unknownChanges = 0

    var digest: String {
        AgentStepFingerprint.digest(files.keys.sorted().map { $0 + "=" + (files[$0] ?? "") }.joined(separator: "\n")
            + "\nunknown=\(unknownChanges)")
    }

    mutating func apply(_ tool: HarnessReplayTrace.Tool) {
        switch tool.name {
        case "write_file", "edit_file", "replace_file_lines", "patch":
            guard tool.outcome == "succeeded" else { return }
            if tool.content.hasPrefix("No change") { return }
            if let path = tool.relativePath, let text = tool.resultingFileText {
                files[AgentStepFingerprint.normalizedPath(path)] = AgentStepFingerprint.digest(text)
            } else {
                unknownChanges += 1
            }
        case TerminalToolbox.toolName, WorkspaceCommandToolbox.toolName:
            let command = tool.arguments["command"]?.asString() ?? ""
            if !Self.readsOnly(command) { unknownChanges += 1 }
        default:
            return
        }
    }

    /// Commands that only read the project (or write ignored output: `.build`, `*.log`).
    static func readsOnly(_ command: String) -> Bool {
        let readers: Set<String> = ["pwd", "ls", "cat", "head", "tail", "grep", "egrep", "rg", "wc", "which", "echo",
            "printf", "file", "stat", "du", "df", "env", "date", "sleep", "true", "ps", "pgrep", "sw_vers", "uname",
            "osascript", "xcrun", "xcodebuild", "swift", "tree", "diff", "awk", "sort", "uniq", "cut", "tr", "nl", "less", "test", "["]
        let gitReaders: Set<String> = ["status", "log", "diff", "show", "branch", "rev-parse", "ls-files", "config"]
        // Redirection to anything but /dev/null or a .log file writes the project.
        if command.range(of: #">>?\s*(?!/dev/null)(?![^\s;&|]*\.log\b)[^\s&|;]"#, options: .regularExpression) != nil { return false }
        if command.range(of: #"\btee\s+(?:-a\s+)?(?![^\s;&|]*\.log\b)\S"#, options: .regularExpression) != nil { return false }
        if command.range(of: #"\b(?:sed|perl)\s+(?:-[a-zA-Z]*i|-i)"#, options: .regularExpression) != nil { return false }
        for segment in command.components(separatedBy: CharacterSet(charactersIn: "|;&\n")) {
            let words = segment.split(whereSeparator: \.isWhitespace).map(String.init)
            guard var first = words.first else { continue }
            if first == "cd" || first == "set" || first == "export" || first.contains("=") { continue }
            if first == "sudo" || first == "time" || first == "command" { first = words.dropFirst().first ?? "" }
            if first == "git" {
                guard let verb = words.dropFirst().first(where: { !$0.hasPrefix("-") }), gitReaders.contains(verb) else { return false }
                if verb == "config", !words.contains("--get") { return false }
                continue
            }
            if first == "swift", let verb = words.dropFirst().first, !["build", "test", "--version", "-version"].contains(verb) { return false }
            if first == "find", words.contains("-delete") || words.contains("-exec") { return false }
            if !readers.contains(first) { return false }
        }
        return true
    }
}

// MARK: - Step 2: the loop detectors on the recorded runs (spec 9.1)

extension HarnessReplay {
    struct Detection {
        struct Fired { let minutes: Double; let event: AgentLoopDetector.Event }
        let fired: [Fired]
        /// When the run would have stopped, if it would have.
        var stop: Fired? { fired.first { $0.event.level == .stop } }
        func count(_ level: AgentLoopDetector.Level) -> Int { fired.filter { $0.event.level == level }.count }
        var worst: AgentLoopDetector.Level { fired.map(\.event.level).max() ?? .none }
        func summary(_ chat: Int) -> String {
            let tags = fired.prefix(12).map { String(format: "%.0fm %@", $0.minutes, $0.event.tag) }.joined(separator: ", ")
            return "chat \(chat): L1=\(count(.warn)) L2=\(count(.intervene)) L2+=\(count(.rollback)) L3=\(count(.stop)) "
                + (stop.map { String(format: "stop %.0fm %@ %@", $0.minutes, $0.event.tag, $0.event.detail) } ?? "no stop")
                + " | " + tags
        }
    }

    /// Plays a recorded run through `AgentLoopDetector` as the run would have fed it.
    /// The recorded events stay as they happened (a replay cannot show how the model
    /// would have answered the harness), so this says when each level is reached.
    static func detect(_ trace: HarnessReplayTrace, contents: [Int: String] = [:],
                       configuration: AgentHarnessConfiguration.Detectors = AgentHarnessConfiguration.default.detectors,
                       stopsAtFirstStop: Bool = true) -> Detection {
        var detector = AgentLoopDetector(startedAt: trace.startedAt)
        var state = ReplayProjectState()
        var fired: [Detection.Fired] = []
        var current: (pass: HarnessReplayTrace.Pass, stateAtStart: String, actions: [String], cut: Bool)?
        // As in the live run: an L2 or L2+ resets the context before the next pass,
        // and only that reset arms D5 with the signatures that asked for it.
        var requestedRebase: Set<String> = []
        func note(_ events: [AgentLoopDetector.Event], at date: Date) {
            fired += events.map { .init(minutes: trace.minutes(at: date), event: $0) }
            for event in events where event.level == .intervene || event.level == .rollback {
                requestedRebase.insert(event.detector.rawValue + "|" + event.signature)
            }
        }
        func finishPass(at date: Date) {
            guard let open = current else { return }
            let key = AgentStepFingerprint.textKey(answer: open.pass.answer, actionKeys: open.actions)
            note(detector.afterPass(textKey: key, stateAtStart: open.stateAtStart, calls: open.actions.count,
                                    repetitionCut: open.cut, now: date, configuration: configuration), at: date)
            current = nil
        }
        var toolIndex = -1
        for event in trace.events {
            if case .tool = event { toolIndex += 1 }
            if stopsAtFirstStop, fired.contains(where: { $0.event.level == .stop }) { break }
            switch event {
            case .user: continue
            case .pass(let pass):
                finishPass(at: pass.date)
                if !requestedRebase.isEmpty {
                    detector.noteRebase(requestedBy: requestedRebase)
                    requestedRebase = []
                }
                current = (pass, state.digest, [], false)
            case .tool(let recordedTool):
                let tool = recordedTool.with(content: contents[toolIndex])
                if tool.name == "generation_notice" { current?.cut = true; continue }
                if tool.name == "agent_completed" { continue }
                let arguments = tool.arguments
                let action = AgentStepFingerprint.actionKey(name: tool.name, arguments: arguments)
                current?.actions.append(action)
                let before = state.digest
                // As the run's monitor builds it (AgentHarnessRunMonitor.detectorCall).
                let canonical = AgentCallClassification.canonicalName(tool.name)
                let call = AgentLoopDetector.Call(
                    action: action, tool: tool.name,
                    deterministic: AgentCallClassification.isDeterministic(name: tool.name, arguments: arguments)
                        && AgentHarnessRunMonitor.statesCover(arguments, root: nil,
                                                               configuration: AgentHarnessConfiguration.default.projectState),
                    gui: AgentCallClassification.isGUICheck(name: tool.name, arguments: arguments), stateBefore: before,
                    counted: !canonical.hasPrefix("computer_") && canonical != AgentPlanning.toolName)
                let recorded = detector.events.count
                let interception = detector.beforeCall(call, now: tool.date, configuration: configuration)
                // Only new decisions are events; a budget refuses many calls with one.
                if detector.events.count > recorded { note(Array(detector.events.suffix(detector.events.count - recorded)), at: tool.date) }
                if case .stop? = interception { continue }
                state.apply(tool)
                let after = state.digest
                let outcome = HarnessReplay.outcome(tool, arguments: arguments, stateAfter: after, changed: after != before)
                var answered = false
                if case .answerFromEarlier? = interception { answered = true }
                note(detector.afterCall(call, outcome: outcome, answeredByHarness: answered, now: tool.date,
                                        configuration: configuration), at: tool.date)
            }
        }
        if !(stopsAtFirstStop && fired.contains(where: { $0.event.level == .stop })) { finishPass(at: trace.endedAt) }
        return Detection(fired: fired)
    }

    /// The outcome the run recorded, judged the way the run judges it.
    static func outcome(_ tool: HarnessReplayTrace.Tool, arguments: [String: JSONValue], stateAfter: String,
                        changed: Bool) -> AgentLoopDetector.Outcome {
        let kind = AgentRuntime.ToolOutcomeKind(rawValue: tool.outcome) ?? .unknown
        let call = AgentRuntime.ToolCall(name: tool.name, arguments: arguments)
        let result = AgentRuntime.ToolResult(callID: call.id, toolName: tool.name, content: tool.content,
            error: kind == .succeeded ? nil : .providerFailure("recorded"), startedAt: tool.date, finishedAt: tool.date,
            attempt: 1, wasTruncated: false, outcomeKind: kind, processMayHaveStarted: true)
        var check: AgentLoopDetector.Check?
        if let checkKind = AgentCallClassification.checkKind(name: tool.name, arguments: arguments) {
            let verdict = AgentCheckDiscipline.verdict(call: call, result: result)
            let failed = verdict?.failed ?? (kind == .failed)
            let items = failed ? (AgentStepFingerprint.errorSignature(
                kind: checkKind == .test ? .test : .build, output: tool.content)?.items ?? []) : []
            check = .init(kind: checkKind, failed: failed, items: items, filtered: AgentCallClassification.isFiltered(arguments))
        }
        return .init(ok: kind == .succeeded && !(check?.failed ?? false), stateAfter: stateAfter, check: check,
                     changedProject: changed,
                     observation: AgentStepFingerprint.observationKey(tool.content, root: nil) + "|" + tool.outcome)
    }
}

final class HarnessDetectorReplayTests: XCTestCase {
    /// The detectors read each terminal result as the output filters show it now
    /// (spec 6.6), wherever its raw output is known, and as recorded otherwise.
    private func detections(_ traces: HarnessReplayTraces) async throws -> [Int: (HarnessReplayTrace, HarnessReplay.Detection)] {
        var result: [Int: (HarnessReplayTrace, HarnessReplay.Detection)] = [:]
        for chat in traces.cases.chats {
            let trace = try traces.load(chat: chat)
            let contents = try await HarnessReplay.filteredContents(trace, commandLogs: traces.commandLogs)
            result[chat] = (trace, HarnessReplay.detect(trace, contents: contents))
        }
        print(result.keys.sorted().map { result[$0]!.1.summary($0) }.joined(separator: "\n"))
        return result
    }

    /// Successful runs receive at most two warnings and finish without intervention (spec 9.1).
    func testSuccessfulRunsAreNotInterrupted() async throws {
        let traces = try HarnessReplayTraces.require()
        let all = try await detections(traces)
        for chat in traces.cases.successfulDetectorChats {
            let detection = try XCTUnwrap(all[chat]).1
            XCTAssertLessThanOrEqual(detection.worst, .warn, detection.summary(chat))
            XCTAssertLessThanOrEqual(detection.count(.warn), 2, detection.summary(chat))
        }
    }

    /// The harness enforces the benchmark's configured three-hour limit (spec 9.3).
    func testWithTheBenchLimitEveryRunEndsWithinThreeHours() async throws {
        let traces = try HarnessReplayTraces.require()
        var limited = AgentHarnessConfiguration.default.detectors
        limited.runSeconds = 3 * 60 * 60
        for (chat, (trace, _)) in try await detections(traces) {
            let minutes = trace.minutes(at: trace.endedAt)
            if minutes > 180 {
                let contents = try await HarnessReplay.filteredContents(trace, commandLogs: traces.commandLogs)
                let detection = HarnessReplay.detect(trace, contents: contents, configuration: limited)
                let stop = try XCTUnwrap(detection.stop, "chat \(chat) ran \(Int(minutes)) min without a stop")
                // The replay sees the clock only at recorded events; the run itself has a
                // timer (AgentHarnessRunMonitor). The stop is due at the first event after 3 h.
                let due = trace.events.map { trace.minutes(at: $0.date) }.first { $0 >= 180 } ?? minutes
                XCTAssertLessThanOrEqual(stop.minutes, due + 0.01, detection.summary(chat))
            }
        }
    }

    /// With other budgets disabled, a repeated no-op warns on the second
    /// occurrence and stops by the fourth (spec 9.1).
    func testIdenticalLoopWarnsAtTheSecondRepeatAndStopsByTheFourth() async throws {
        let traces = try HarnessReplayTraces.require()
        let chat = traces.cases.identicalLoopChat
        let trace = try traces.load(chat: chat)
        var configuration = AgentHarnessConfiguration.default.detectors
        configuration.failedCallBudget = .max
        configuration.runSeconds = .greatestFiniteMagnitude
        let contents = try await HarnessReplay.filteredContents(trace, commandLogs: traces.commandLogs)
        let detection = HarnessReplay.detect(trace, contents: contents, configuration: configuration)
        print(detection.summary(chat))
        let stop = try XCTUnwrap(detection.stop)
        XCTAssertTrue([.d1, .d3, .d4].contains(stop.event.detector), detection.summary(chat))
        XCTAssertLessThanOrEqual(stop.event.count, 4, detection.summary(chat))
        // The repeat that stops it started at most 20 minutes earlier.
        let warning = try XCTUnwrap(detection.fired.last { $0.event.level == .warn && $0.event.signature == stop.event.signature
            && $0.minutes <= stop.minutes })
        XCTAssertLessThanOrEqual(stop.minutes - warning.minutes, 20, detection.summary(chat))
    }

    /// The harness intervenes by the fifth repeat of a failing test and within
    /// 25 minutes of its first appearance (spec 9.1, 9.3).
    func testCirclingWithOneFailingTestIsInterruptedWithinTwentyFiveMinutes() async throws {
        let traces = try HarnessReplayTraces.require()
        let all = try await detections(traces)
        let chat = traces.cases.failingTestChat
        let (trace, detection) = try XCTUnwrap(all[chat])
        let intervention = try XCTUnwrap(detection.fired.first { $0.event.detector == .d2 && $0.event.level >= .intervene },
                                         detection.summary(chat))
        XCTAssertLessThanOrEqual(intervention.event.count, 5, detection.summary(chat))
        let first = try XCTUnwrap(detection.fired.first { $0.event.signature == intervention.event.signature }?.minutes)
        let started = trace.tools.first { $0.content.contains("testOperationReplacement") }
        let startedMinutes = try XCTUnwrap(started.map { trace.minutes(at: $0.date) })
        XCTAssertLessThanOrEqual(intervention.minutes - startedMinutes, 25, detection.summary(chat) + " first warning \(first)")
    }

    /// The GUI phase ends within ten minutes or after five checks (spec 9.1).
    func testGUIPhaseEndsAfterFiveChecks() async throws {
        let traces = try HarnessReplayTraces.require()
        let all = try await detections(traces)
        let chat = traces.cases.guiLoopChat
        let (trace, detection) = try XCTUnwrap(all[chat])
        let refusal = try XCTUnwrap(detection.fired.first { $0.event.signature == "gui-budget" }, detection.summary(chat))
        let firstGUI = try XCTUnwrap(trace.tools.first { AgentCallClassification.isGUICheck(name: $0.name, arguments: $0.arguments) })
        let minutes = refusal.minutes - trace.minutes(at: firstGUI.date)
        XCTAssertTrue(minutes <= 10 || refusal.event.count <= AgentHarnessConfiguration.default.detectors.guiCheckBudget + 1,
                      String(format: "%.1f min, %d checks", minutes, refusal.event.count))
    }
}
