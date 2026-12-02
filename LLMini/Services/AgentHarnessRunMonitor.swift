import Foundation
import MLXLMCommon

/// The harness's phase of a pass (spec 7.2), decided from the run's state, never by
/// the model: `plan` at the start, after a rebase and when the plan is replaced;
/// `fix` while the last build or test failed; `act` otherwise.
enum AgentHarnessPhase: String, Codable, Sendable {
    case plan, fix, act

    static func of(kind: AgentReasoningBudgetKind?, afterRebase: Bool, lastCheckFailed: Bool, firstPass: Bool = false) -> Self {
        if kind == .plan || afterRebase || firstPass { return .plan }
        return lastCheckFailed ? .fix : .act
    }
}

/// How a pass ended, as the pass loop saw it.
struct AgentTurnPassReport: Sendable {
    enum Ending: String, Sendable {
        /// The pass asked for tools and they ran.
        case calls
        /// The pass gave the run's final answer.
        case answer
        /// The pass gave no usable call or answer and the loop asked again.
        case nudge
        /// The pass was cut (Stop, a repetition, a refused write).
        case interrupted
        /// The pass answered, and the loop continued (a steering message, a review).
        case continued
    }

    let passIndex: Int
    let kind: AgentReasoningBudgetKind?
    let ending: Ending
    let callCount: Int
    let answerText: String
    /// The engine receipt of this pass (`ContextInspectionRecorder`).
    let inspectionPassID: UUID?
    /// Digest of the prompt's fixed head this pass was given (system text, tool
    /// schemas, the conversation up to the task): spec 6.1's [A].
    var prefixDigest: String? = nil
    /// The generation repeated itself and the run's cutter ended it (D3s).
    var repetitionCut = false
}

/// What the pass loop does after a pass, as the harness decided.
struct AgentHarnessPassDecision: Sendable, Equatable {
    /// Said to the model before its next pass (an L1 warning).
    var instruction: String?
    /// The run stops with this report (L3).
    var stopReport: String?
    /// The pass's final answer is not taken: the run made no tool call at all.
    var rejectsAnswer = false

    static let proceed = AgentHarnessPassDecision()
}

/// The harness's view of one Agent run (spec 5, 8.3). It sees every call the run
/// executes and every pass the loop finishes, fingerprints them (spec 5.1) and
/// writes the per-pass log. One per run; safe to call from the tool path and the
/// main actor.
final class AgentHarnessRunMonitor: @unchecked Sendable {
    let configuration: AgentHarnessConfiguration
    let log: AgentPassLog?
    private let policy: WorkspacePathPolicy?
    private let hasher: AgentProjectStateHasher
    private let lock = NSLock()
    private var pendingTools: [AgentPassLogRecord.Tool] = []
    private var lastCheckFailed: Bool { buildFailing || testsFailing }
    /// The last full build failed / the last full test run failed. A filtered test
    /// run never clears a failure, and a passing build does not clear failing tests.
    private var buildFailing = false
    private var testsFailing = false
    /// What the failing-passes ladder counts on. Unlike the two above, a passing part of the
    /// tests or of the build ends it: the model then has something that passes, and the
    /// count starts again with the next failing run. (A model that fixed its code and ran
    /// one test alone is not stuck, though the whole suite has not run again.)
    private var testsRed = false
    private var buildRed = false
    /// The state the next pass starts from: its phase is decided before it runs.
    private var checkFailedAtPassStart = false
    private var passStartedAt: Date
    private var loggedPasses = 0
    private var lastStateHash: String?
    /// The same observation without the files no build or test reads (spec 7.3).
    private var lastBuildStateHash: String?
    // Step 2: the loop detectors and what they asked for.
    private var detector: AgentLoopDetector
    private var stateAtPassStart: String?
    /// The output of a deterministic call at a state, to answer a repeat with it.
    private var earlierOutputs: [String: String] = [:]
    private var earlierOrder: [String] = []
    /// What each call at a state returned (step, observation), to say "same result".
    private var earlierObservations: [String: (step: Int, observation: String)] = [:]
    private var earlierObservationOrder: [String] = []
    /// What each recent action was, in words, for the record after a reset.
    private var descriptions: [String: String] = [:]
    private var passFired: [String] = []
    private var passLevel: AgentLoopDetector.Level = .none
    private var pendingInstructions: [String] = []
    private var pendingRebase: RebaseRequest?
    private var pendingRollback = false
    private var pendingStop: String?
    private var callsInRun = 0
    private var greenPointPending = false
    /// Plan steps marked done by the last accepted plan update (spec 7.3).
    private var doneSteps = 0
    /// D6: passes on the current plan item (since a step was last marked done).
    private var planSeen = false
    /// Spec 7.3: a step is done only after a passing check since the last change.
    private var passingCheckSeen = false
    private var changedSincePassingCheck = false
    private var passesOnPlanItem = 0
    private var doneStepsAtItemStart = 0
    private var lastFailedCheckOutput: (kind: AgentLoopDetector.Check.Kind, output: String)?
    private var failedTestRunRecord: FailedTestRunRecord?
    private let startedAt: Date

    /// A clean context the next pass should start from (spec 5.3 L2, 6.3).
    struct RebaseRequest: Sendable, Equatable {
        var reasons: [String]
        /// The record's harness lines: what was tried and failed, the code around errors.
        var notes: [String]
        /// The detector signatures that asked for it (D5 watches for them afterwards).
        var signatures: Set<String> = []
        /// Passes it was carried over because the compaction could not apply it.
        var attempts = 0
    }

    /// What the run does instead of executing a call.
    enum Interception: Sendable, Equatable {
        /// Record this outcome as the call's result without running it.
        case answer(text: String, rejected: Bool)
        /// The run stops with this report.
        case stop(String)
    }

    /// Digests in the log are keyed per run: equal within the run, not guessable
    /// from a path or a test name across runs.
    private let logSalt = UUID().uuidString
    private var rebasedSinceLastPass = false

    func phaseForGeneration(kind: AgentReasoningBudgetKind?, firstPass: Bool) -> AgentHarnessPhase {
        lock.withLock {
            .of(kind: kind, afterRebase: rebasedSinceLastPass, lastCheckFailed: checkFailedAtPassStart, firstPass: firstPass)
        }
    }

    init(runID: UUID, owner: UUID, policy: WorkspacePathPolicy?,
         environment: [String: String] = ProcessInfo.processInfo.environment,
         logDirectory: URL? = nil, task: UUID? = nil, now: Date = .now) {
        let loaded = AgentHarnessConfiguration.load(environment: environment)
        configuration = loaded.value
        self.policy = policy
        hasher = AgentProjectStateHasher(configuration: loaded.value.projectState)
        passStartedAt = now
        startedAt = now
        detector = AgentLoopDetector(startedAt: now)
        var header = ["configuration": loaded.source,
                      "build": Bundle.main.object(forInfoDictionaryKey: "CFBundleVersion") as? String ?? "unknown"]
        if let data = try? JSONEncoder().encode(loaded.value) { header["configuration_sha1"] = AgentStepFingerprint.digest(String(decoding: data, as: UTF8.self)) }
        if let task { header["task"] = task.uuidString.lowercased() }
        log = AgentPassLog.open(runID: runID, owner: owner, configuration: loaded.value.passLog,
                                directory: logDirectory, environment: environment, header: header, now: now)
    }

    /// The project state now: the last observation, or a fresh one when there is none.
    private func currentState() -> String? {
        if let known = lock.withLock({ lastStateHash }) { return known }
        return observeState()
    }

    /// A fresh observation (the hasher reuses what did not change). Nil when the
    /// state cannot be computed: then nothing that needs a known state is counted.
    @discardableResult
    private func observeState() -> String? {
        let observed = policy.flatMap { hasher.observe(policy: $0) }
        lock.withLock { lastStateHash = observed?.digest; lastBuildStateHash = observed?.buildDigest }
        return observed?.digest
    }

    private func detectorCall(_ call: AgentRuntime.ToolCall, actionKey: String, state: String?) -> AgentLoopDetector.Call {
        let tool = AgentCallClassification.canonicalName(call.name)
        // A read of something the state leaves out (logs, build output, a file outside
        // the project) can change without the state changing: it is never a repeat.
        let deterministic = AgentCallClassification.isDeterministic(name: call.name, arguments: call.arguments)
            && Self.statesCover(call.arguments, root: policy?.workspaceRoot.path, configuration: configuration.projectState)
        return AgentLoopDetector.Call(action: actionKey, tool: call.name, deterministic: deterministic,
            gui: AgentCallClassification.isGUICheck(name: call.name, arguments: call.arguments), stateBefore: state,
            counted: !tool.hasPrefix("computer_") && tool != AgentPlanning.toolName)
    }

    /// Whether every path a call names lies inside what the project state hashes.
    static func statesCover(_ arguments: [String: JSONValue], root: String?,
                            configuration: AgentHarnessConfiguration.ProjectState) -> Bool {
        var paths: [String] = []
        for key in ["path", "file_path", "paths"] {
            switch arguments[key] {
            case .string(let path)?: paths.append(path)
            case .array(let values)?: paths += values.compactMap { if case .string(let path) = $0 { path } else { nil } }
            default: break
            }
        }
        for path in paths {
            var relative = path
            if path.hasPrefix("/") || path.hasPrefix("~") {
                guard let root, path.hasPrefix(root + "/") else { return false }
                relative = String(path.dropFirst(root.count + 1))
            }
            let parts = relative.split(separator: "/").map(String.init)
            if parts.contains("..") || parts.contains(where: { configuration.excludedDirectoryNames.contains($0) }) { return false }
            if configuration.excludedFileSuffixes.contains(where: { relative.hasSuffix($0) }) { return false }
        }
        return true
    }

    /// Before a call runs: answer a repeat from its earlier result, refuse a GUI
    /// check over budget, or stop the run (spec 5.5 `before_tool`).
    func intercept(_ call: AgentRuntime.ToolCall, now: Date = .now) -> Interception? {
        let actionKey = AgentStepFingerprint.actionKey(name: call.name, arguments: call.arguments, root: policy?.workspaceRoot.path)
        // Fresh: the owner may have changed a file since the last call.
        let state = observeState()
        let detectorCall = detectorCall(call, actionKey: actionKey, state: state)
        let detectorNow = detectorTime(now)
        return lock.withLock { () -> Interception? in
            if let stop = pendingStop { return .stop(stop) }
            // A plan step is done only after a passing check (spec 7.3).
            if AgentCallClassification.canonicalName(call.name) == AgentPlanning.toolName,
               Self.doneSteps(in: call.arguments) > doneSteps,
               lastCheckFailed || (passingCheckSeen && changedSincePassingCheck) {
                return .answer(text: AgentHarnessMessages.cannotMarkDone, rejected: true)
            }
            switch detector.beforeCall(detectorCall, now: detectorNow, configuration: configuration.detectors) {
            case .answerFromEarlier(let event)?:
                note(event)
                let earlier = state.flatMap { earlierOutputs[actionKey + "@" + $0] }
                return .answer(text: AgentHarnessMessages.sameAsEarlier(step: event.earlierStep ?? event.step, earlierOutput: earlier),
                               rejected: false)
            case .refuse(let event)?:
                note(event)
                return .answer(text: AgentHarnessMessages.guiBudget(used: detector.guiCalls), rejected: true)
            case .stop(let event)?:
                note(event)
                let report = AgentHarnessMessages.stopReport(event, minutes: Int(now.timeIntervalSince(startedAt) / 60))
                pendingStop = report
                return .stop(report)
            case nil:
                return nil
            }
        }
    }

    /// What the model reads instead of, or after, a call's own result.
    struct CallFeedback: Sendable, Equatable {
        /// A short line in place of an output identical to an earlier one at the same state.
        var replacement: String?
        /// An L1 warning after the result.
        var warning: String?

        func applied(to content: String) -> String {
            (replacement ?? content) + (warning.map { "\n" + $0 } ?? "")
        }
    }

    /// Every executed call, as the run recorded it. Returns what the harness adds
    /// to the result the model reads, if anything.
    @discardableResult
    func recordCall(_ call: AgentRuntime.ToolCall, result: AgentRuntime.ToolResult, answeredByHarness: Bool = false,
                    failedTests: FailedTestRunRecord? = nil,
                    now: Date = .now) -> CallFeedback {
        let root = policy?.workspaceRoot.path
        let stateBefore = currentState()
        let buildStateBefore = lock.withLock { lastBuildStateHash }
        let actionKey = AgentStepFingerprint.actionKey(name: call.name, arguments: call.arguments, root: root)
        let verdict = AgentCheckDiscipline.verdict(call: call, result: result)
        let signature = verdict.flatMap { verdict -> AgentStepFingerprint.ErrorSignature? in
            guard verdict.failed else { return nil }
            return AgentStepFingerprint.errorSignature(kind: verdict.kind == "test" ? .test : .build,
                                                       output: result.content, root: root)
        }
        let state = policy.flatMap { hasher.observe(policy: $0) }
        // A README or a line in .gitignore changes the project, but not what the
        // last passing check built and tested: only a build input closes the plan gate.
        let changedBuildInputs = state != nil && buildStateBefore != nil && state?.buildDigest != buildStateBefore
        let shownBytes = result.content.utf8.count
        let rawBytes = Self.rawOutputBytes(content: result.content, root: policy?.workspaceRoot) ?? shownBytes
        let tool = AgentPassLogRecord.Tool(
            name: Self.loggedName(call.name), ok: result.outcomeKind.isSuccess && verdict?.failed != true,
            outcome: result.outcomeKind.rawValue,
            durationSeconds: max(0, result.finishedAt.timeIntervalSince(result.startedAt)),
            outputTokensRaw: Self.estimatedTokens(rawBytes), outputTokensShown: Self.estimatedTokens(shownBytes),
            actionKey: salted(actionKey),
            observationKey: salted(AgentStepFingerprint.observationKey(result.content, root: root)),
            errorSignature: signature.map { $0.items.map(salted) },
            stateHash: state.map { salted($0.digest) })
        let check = verdict.map { verdict in
            AgentLoopDetector.Check(kind: verdict.kind == "test" ? .test : .build, failed: verdict.failed,
                                    items: signature?.items ?? [], filtered: AgentCallClassification.isFiltered(call.arguments))
        }
        let observation = AgentStepFingerprint.observationKey(result.content, root: root)
        let outcome = AgentLoopDetector.Outcome(ok: tool.ok || answeredByHarness, stateAfter: state?.digest,
            check: answeredByHarness ? nil : check,
            changedProject: state != nil && stateBefore != nil && state?.digest != stateBefore,
            observation: observation + "|" + result.outcomeKind.rawValue)
        var detectorCall = detectorCall(call, actionKey: actionKey, state: stateBefore)
        // A check that never started a program (bad arguments, no Accessibility, an
        // unresolved target, a decline) used none of the GUI budget.
        if detectorCall.gui, !answeredByHarness, !result.processMayHaveStarted { detectorCall.gui = false }
        let detectorNow = detectorTime(now)
        return lock.withLock { () -> CallFeedback in
            failedTestRunRecord = failedTests
            var recorded = tool
            if answeredByHarness { recorded.answeredByHarness = "D1" }
            // A note the run state added to a look (AppWindowSizeLooks): its own name in the pass log.
            if !answeredByHarness, result.toolName == AppLaunchObservationPolicy.toolName,
               AppWindowSizeLooks.fired(in: result.content) {
                passFired.append(AppWindowSizeLooks.detectorName)
            }
            pendingTools.append(recorded)
            log?.appendTool(recorded, pass: loggedPasses + 1, at: now)
            callsInRun += 1
            if let verdict, !answeredByHarness, let check {
                switch (check.kind, verdict.failed, check.filtered) {
                case (.build, let failed, false): buildFailing = failed
                case (.build, true, true): buildFailing = true
                case (.build, false, true): break
                case (.test, true, _): testsFailing = true; buildFailing = false
                case (.test, false, false): testsFailing = false; buildFailing = false
                case (.test, false, true): buildFailing = false
                }
                switch check.kind {
                case .test: testsRed = verdict.failed; buildRed = false
                case .build: buildRed = verdict.failed
                }
                if verdict.failed { lastFailedCheckOutput = (check.kind, result.content) }
                // A passing build (or a passing full test run, which builds) is a green point.
                if !verdict.failed, !check.filtered {
                    greenPointPending = true
                    passingCheckSeen = true
                    changedSincePassingCheck = false
                }
            }
            // Unknown after a failed observation: no stale state stands in for it.
            lastStateHash = state?.digest
            lastBuildStateHash = state?.buildDigest
            if changedBuildInputs { changedSincePassingCheck = true }
            if AgentCallClassification.canonicalName(call.name) == AgentPlanning.toolName, result.outcomeKind.isSuccess, !answeredByHarness {
                doneSteps = Self.doneSteps(in: call.arguments)
                planSeen = true
            }
            descriptions[actionKey] = Self.describe(call)
            if !answeredByHarness, detectorCall.deterministic, let stateBefore {
                remember(output: result.content, key: actionKey + "@" + stateBefore)
            }
            // A command that ran again at an unchanged state and printed the same: one line.
            var replacement: String?
            if !answeredByHarness, let stateBefore, AgentCallClassification.canonicalName(call.name) == TerminalToolbox.toolName {
                let key = actionKey + "@" + stateBefore
                if let earlier = earlierObservations[key], earlier.observation == observation, result.content.utf8.count > 200 {
                    replacement = AgentHarnessMessages.sameResult(step: earlier.step, status: Self.statusLine(result.content))
                } else if earlierObservations[key] == nil {
                    earlierObservations[key] = (detector.step + 1, observation)
                    earlierObservationOrder.append(key)
                    if earlierObservationOrder.count > 256 { earlierObservations.removeValue(forKey: earlierObservationOrder.removeFirst()) }
                }
            }
            let events = detector.afterCall(detectorCall, outcome: outcome, answeredByHarness: answeredByHarness, now: detectorNow,
                                            configuration: configuration.detectors)
            var warnings: [String] = []
            for event in events {
                note(event)
                switch event.level {
                case .warn: if let text = warning(for: event) { warnings.append(text) }
                case .intervene: requestRebase(for: event)
                case .rollback: pendingRollback = true; requestRebase(for: event)
                case .stop: pendingStop = AgentHarnessMessages.stopReport(event, minutes: Int(now.timeIntervalSince(startedAt) / 60))
                case .none: break
                }
            }
            return CallFeedback(replacement: replacement, warning: warnings.isEmpty ? nil : warnings.joined(separator: "\n"))
        }
    }

    /// The first line of a command's result ("[exit status 1]"), when it has one.
    static func statusLine(_ content: String) -> String? {
        let first = content.prefix { $0 != "\n" }
        return first.hasPrefix("[") && first.hasSuffix("]") ? String(first) : nil
    }

    // MARK: ladder actions (called under the lock)

    private func note(_ event: AgentLoopDetector.Event) {
        passFired.append(event.tag)
        passLevel = max(passLevel, event.level)
    }

    private func warning(for event: AgentLoopDetector.Event) -> String? {
        switch event.detector {
        case .d1: return AgentHarnessMessages.repeatedCall(step: event.earlierStep ?? event.step)
        case .d2:
            if event.signature == "failing-builds" { return AgentHarnessMessages.failingChecks(kind: "build", count: event.count) }
            return AgentHarnessMessages.sameError(count: event.count, signature: Self.readable(event.signature),
                                                  test: event.signature.hasPrefix("test: "))
        case .d4: return AgentHarnessMessages.pingPong(steps: event.count)
        case .d3: return event.signature == AgentLoopDetector.noToolCallSignature
            ? AgentHarnessMessages.noToolCall(count: event.count)
            : AgentHarnessMessages.repeatedAnswer(pass: event.earlierStep ?? event.step)
        case .d6:
            return event.signature == AgentLoopDetector.failingPassesSignature
                ? AgentHarnessMessages.failingPasses(count: event.count, tests: testsRed, record: failedTestRunRecord) : nil
        case .d3s, .d5: return nil
        }
    }

    private func requestRebase(for event: AgentLoopDetector.Event) {
        var request = pendingRebase ?? RebaseRequest(reasons: [], notes: [])
        request.reasons.append(event.tag)
        request.signatures.insert(event.detector.rawValue + "|" + event.signature)
        let what: String
        switch event.detector {
        case .d1, .d4:
            let action = String(event.signature.prefix { $0 != "@" })
            what = (descriptions[action] ?? "the same call") + " — repeated \(event.count) times without changing the project"
        case .d2:
            what = event.signature == "failing-builds"
                ? "\(event.count) builds in a row failed"
                : "edits since step \(event.earlierStep ?? event.step) did not fix: \(Self.readable(event.signature))"
        case .d3: what = event.signature == AgentLoopDetector.noToolCallSignature ? "\(event.count) responses without a tool call"
            : "the same answer \(event.count) times without a change in the project"
        case .d3s: what = "the generation repeated itself or ran past its limit and was cut \(event.count) times"
        case .d5, .d6: what = event.detail
        }
        let failingPasses = event.detector == .d6 && event.signature == AgentLoopDetector.failingPassesSignature
        if failingPasses {
            let note = AgentHarnessMessages.failingPassesNote(tests: testsRed, record: failedTestRunRecord)
            if !request.notes.contains(note) { request.notes.insert(note, at: 0) }
        }
        // What failed comes before the code excerpts, which are the first to be cut.
        if !request.notes.contains(what) {
            request.notes.insert(what, at: request.notes.firstIndex { $0.hasPrefix("Code around ") } ?? request.notes.endIndex)
        }
        // The code around the errors as it is now; a roll-back changes it, so then the
        // record names what was restored instead (noteRestore).
        if event.detector == .d2 || failingPasses, event.level != .rollback, let failed = lastFailedCheckOutput, let policy {
            for excerpt in Self.codeAround(errors: failed.output, policy: policy) where !request.notes.contains(excerpt) {
                request.notes.append(excerpt)
            }
        }
        pendingRebase = request
    }

    private func remember(output: String, key: String) {
        if earlierOutputs[key] == nil { earlierOrder.append(key) }
        earlierOutputs[key] = output.count > 16_384 ? String(output.prefix(16_384)) + "\n[… the rest of this result is not repeated here]" : output
        while earlierOrder.count > 64 { earlierOutputs.removeValue(forKey: earlierOrder.removeFirst()) }
    }

    /// A call the run could not route (an unknown tool name): it never reached the
    /// run's state, but it was a step all the same.
    func recordUnroutedCall(name: String, arguments: [String: JSONValue]) {
        let tool = AgentPassLogRecord.Tool(
            name: "unknown_tool", ok: false, outcome: "unknown_tool", durationSeconds: 0,
            outputTokensRaw: 0, outputTokensShown: 0,
            actionKey: salted(AgentStepFingerprint.actionKey(name: name, arguments: arguments, root: policy?.workspaceRoot.path)),
            observationKey: nil, errorSignature: nil, stateHash: lock.withLock { lastStateHash }.map(salted))
        lock.withLock {
            pendingTools.append(tool)
            log?.appendTool(tool, pass: loggedPasses + 1, at: Date())
        }
    }

    /// The loop finished a pass; its calls (if any) have run. Returns what the loop
    /// does next as the harness decided (spec 5.5 `after_pass`).
    @discardableResult
    func passFinished(_ report: AgentTurnPassReport, recorder: ContextInspectionRecorder?, now: Date = .now) -> AgentHarnessPassDecision {
        // Only this pass's own receipt: a delegated child records into the same recorder.
        let inspection: ContextPassInspection? = report.inspectionPassID.flatMap { id in
            recorder?.snapshot.passes.first { $0.id == id }
        }
        // The calls with what they returned: a pass that repeats its calls and gets new
        // results (a retry after a timeout, polling) is not a repeated answer.
        let textKey = lock.withLock {
            AgentStepFingerprint.textKey(answer: report.answerText,
                actionKeys: pendingTools.compactMap { tool in tool.actionKey.map { $0 + "=" + (tool.observationKey ?? "") } })
        }
        let detectorNow = detectorTime(now)
        let (tools, failedCheck, started, decision, detectorView) = lock.withLock {
            () -> ([AgentPassLogRecord.Tool], Bool, Date, AgentHarnessPassDecision, AgentPassLogRecord.Detector) in
            let empty = report.callCount == 0 && report.answerText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            let events = detector.afterPass(textKey: textKey, stateAtStart: stateAtPassStart, calls: report.callCount, emptyReply: empty,
                                            interrupted: report.ending == .interrupted, repetitionCut: report.repetitionCut,
                                            checksFailing: testsRed || buildRed, now: detectorNow, configuration: configuration.detectors)
            for event in events {
                note(event)
                switch event.level {
                case .warn: if let text = warning(for: event) { pendingInstructions.append(text) }
                case .intervene: requestRebase(for: event)
                case .rollback: pendingRollback = true; requestRebase(for: event)
                case .stop: pendingStop = AgentHarnessMessages.stopReport(event, minutes: Int(now.timeIntervalSince(startedAt) / 60))
                case .none: break
                }
            }
            // D6: many passes on one plan item (a warning: change the approach or mark it blocked).
            if planSeen {
                if doneSteps != doneStepsAtItemStart { doneStepsAtItemStart = doneSteps; passesOnPlanItem = 0 }
                passesOnPlanItem += 1
                // Said again at every further multiple: one warning at 40 was all a run of 139 passes got.
                if configuration.detectors.passesPerPlanItem > 0,
                   passesOnPlanItem % configuration.detectors.passesPerPlanItem == 0 {
                    pendingInstructions.append(AgentHarnessMessages.longPlanItem(passes: passesOnPlanItem))
                    passFired.append("D6/L1"); passLevel = max(passLevel, .warn)
                }
            }
            var decision = AgentHarnessPassDecision.proceed
            if let stop = pendingStop {
                decision.stopReport = stop
            } else {
                if !pendingInstructions.isEmpty {
                    decision.instruction = pendingInstructions.joined(separator: "\n")
                    pendingInstructions = []
                }
            }
            let view = AgentPassLogRecord.Detector(counts: detector.counts, level: passLevel.rawValue, fired: passFired)
            passFired = []
            passLevel = .none
            let tools = pendingTools
            pendingTools = []
            let started = passStartedAt
            passStartedAt = now
            loggedPasses += 1
            let failedAtStart = checkFailedAtPassStart
            checkFailedAtPassStart = lastCheckFailed
            stateAtPassStart = lastStateHash
            return (tools, failedAtStart, started, decision, view)
        }
        let rebased = lock.withLock { () -> Bool in defer { rebasedSinceLastPass = false }; return rebasedSinceLastPass }
        let afterRebase = inspection?.compactionReuse != nil || rebased
        let phase = AgentHarnessPhase.of(kind: report.kind, afterRebase: afterRebase, lastCheckFailed: failedCheck,
                                         firstPass: report.passIndex == 0)
        var record = AgentPassLogRecord(
            step: report.passIndex + 1, at: now, phase: phase.rawValue,
            contextTokens: inspection?.promptTokens, cachedTokens: inspection?.reusedTokens,
            prefillTokens: inspection?.evaluatedTokens, prefillSeconds: inspection?.prefillSeconds,
            cacheMissReason: inspection.flatMap { AgentPassLogRecord.cacheMissReason($0, afterRebase: rebased) },
            cacheMissDetail: inspection?.cacheInvalidationSegment,
            generatedTokens: inspection?.generationTokens, reasoningTokens: inspection?.reasoningTokens,
            answerTokens: inspection?.answerTokens, reasoningBudget: inspection?.reasoningBudget,
            reasoningEnd: inspection?.reasoningEnd?.rawValue,
            decodeTokensPerSecond: inspection.flatMap { GenerationPassMetrics($0).tokensPerSecond },
            draftedTokens: inspection?.draftedTokens, acceptedTokens: inspection?.acceptedTokens,
            mtpAccept: inspection.flatMap { pass in
                guard let drafted = pass.draftedTokens, drafted > 0, let accepted = pass.acceptedTokens else { return nil }
                return [Double(accepted) / Double(drafted)]
            },
            prefixSHA1: report.prefixDigest.map(salted),
            backend: inspection.map { GenerationPassMetrics($0).backend }, wallSeconds: max(0, now.timeIntervalSince(started)),
            completed: report.ending != .interrupted,
            textKey: salted(textKey),
            tools: tools)
        record.rebase = afterRebase
        record.detector = detectorView
        log?.append(record)
        return decision
    }

    /// A clean context was requested; nil when none is due.
    func takeRebaseRequest() -> RebaseRequest? {
        lock.withLock { defer { pendingRebase = nil }; return pendingRebase }
    }

    /// The context was compacted: on the harness's request (`requested`), or on its
    /// own (an ordinary or a reactive compaction). Only a requested one arms D5.
    func noteRebase(requested: RebaseRequest? = nil) {
        lock.withLock {
            detector.noteRebase(requestedBy: requested?.signatures); rebasedSinceLastPass = true
            // Earlier outputs left the model's view: never answer or abbreviate with them.
            earlierOutputs = [:]; earlierOrder = []
            earlierObservations = [:]; earlierObservationOrder = []
        }
    }

    /// A resumed run's plan: the steps it already marked done are not new.
    func seedPlan(doneSteps count: Int, hasPlan: Bool) {
        lock.withLock {
            doneSteps = max(doneSteps, count)
            doneStepsAtItemStart = doneSteps
            if hasPlan { planSeen = true }
        }
    }

    func seedFailedTests(_ record: FailedTestRunRecord) {
        lock.withLock {
            failedTestRunRecord = record
            testsRed = true
            testsFailing = true
            checkFailedAtPassStart = true
        }
    }

    /// A requested clean context the compaction could not apply: it is tried again
    /// with the next pass, twice at most.
    func rebaseNotApplied(_ request: RebaseRequest) {
        lock.withLock {
            guard request.attempts < 2 else { return }
            var retry = request
            retry.attempts += 1
            if let newer = pendingRebase {
                retry.reasons += newer.reasons; retry.signatures.formUnion(newer.signatures)
                for note in newer.notes where !retry.notes.contains(note) { retry.notes.append(note) }
            }
            pendingRebase = retry
        }
    }

    /// What an L2+ roll-back did, for the record of the clean context that follows
    /// it (the instruction after the pass is dropped with the repeated turns).
    func noteRestore(_ text: String) {
        lock.withLock {
            var request = pendingRebase ?? RebaseRequest(reasons: ["L2+"], notes: [])
            request.notes.removeAll { $0.hasPrefix("Code around ") }
            if !request.notes.contains(text) { request.notes.append(text) }
            pendingRebase = request
        }
    }

    /// The files should go back to the last passing build before the next pass.
    func takeRollbackRequest() -> Bool {
        lock.withLock { defer { pendingRollback = false }; return pendingRollback }
    }

    /// A build passed since the last pass: the run keeps the files as they are now.
    func takeGreenPointRequest() -> Bool {
        lock.withLock { defer { greenPointPending = false }; return greenPointPending }
    }

    /// No passing build to go back to: the ladder's next level is the stop.
    func noGreenPoint(now: Date = .now) -> String {
        lock.withLock {
            let report = "no progress: the same error survived the intervention and no build has passed in this run"
            note(AgentLoopDetector.Event(detector: .d2, level: .stop, count: 0, step: detector.step, earlierStep: nil,
                                         signature: "no-green-point", detail: report))
            pendingStop = pendingStop ?? report
            return pendingStop ?? report
        }
    }

    /// The raised presence penalty the next pass samples with (D3 at L2), if any.
    var raisedPresence: (penalty: Float, contextTokens: Int)? {
        lock.withLock {
            detector.raisedPresencePasses > 0
                ? (configuration.detectors.raisedPresencePenalty, configuration.detectors.raisedPresenceContextTokens) : nil
        }
    }

    /// The run's active seconds (no approval wait, no sleep), when its clock is known.
    private var activeSecondsSource: (@Sendable () -> TimeInterval?)?

    /// The time budget counts the run's active time, not the wall clock.
    func useActiveTime(_ source: @escaping @Sendable () -> TimeInterval?) {
        lock.withLock { activeSecondsSource = source }
    }

    /// The time the detectors see: the run's start plus its active seconds.
    private func detectorTime(_ now: Date) -> Date {
        guard let active = lock.withLock({ activeSecondsSource })?() else { return now }
        return startedAt.addingTimeInterval(active)
    }

    /// The run's budget of time: seconds left, for a timer that stops a pass in progress.
    var secondsLeft: TimeInterval {
        hasTimeLimit ? max(0, configuration.detectors.runSeconds - detectorTime(Date()).timeIntervalSince(startedAt)) : .infinity
    }

    /// Whether a configuration limits the run's time (the app's own default does not).
    var hasTimeLimit: Bool { configuration.detectors.runSeconds > 0 }

    /// The time limit ran out while a pass was generating: the run stops.
    func budgetExpired(now: Date = .now) -> String {
        lock.withLock {
            let event = AgentLoopDetector.Event(detector: .d6, level: .stop,
                count: Int(now.timeIntervalSince(startedAt) / 60), step: detector.step, earlierStep: nil, signature: AgentLoopDetector.runTimeSignature,
                detail: "the run reached its time limit of \(Int(configuration.detectors.runSeconds / 60)) minutes")
            note(event)
            let report = AgentHarnessMessages.stopReport(event, minutes: nil)
            pendingStop = pendingStop ?? report
            return pendingStop ?? report
        }
    }

    /// The last recorded call failed (an error, a refusal, a failed build or test).
    /// The last call failed. A call the harness answered or refused is not a failure
    /// here: skipping the rest of the response for it would skip the very check
    /// that could open the plan gate.
    var lastCallFailed: Bool { lock.withLock { pendingTools.last.map { !$0.ok && $0.answeredByHarness == nil } ?? false } }

    func finish(status: String, now: Date = .now) {
        // Calls of a pass the run left before its end (Stop, an error, the harness's
        // own stop in the middle of a pass) are not lost, nor the detectors' view.
        let (leftover, started, step, view, stopped) = lock.withLock {
            () -> ([AgentPassLogRecord.Tool], Date, Int, AgentPassLogRecord.Detector?, Bool) in
            defer { pendingTools = []; passFired = []; passLevel = .none }
            let view = passFired.isEmpty ? nil
                : AgentPassLogRecord.Detector(counts: detector.counts, level: passLevel.rawValue, fired: passFired)
            return (pendingTools, passStartedAt, loggedPasses + 1, view, pendingStop != nil)
        }
        if !leftover.isEmpty || view != nil {
            var record = AgentPassLogRecord(step: step, at: now, phase: "act",
                wallSeconds: max(0, now.timeIntervalSince(started)), completed: false, tools: leftover)
            if let view { record.detector = view }
            log?.append(record)
        }
        // Spec 5.3: a run the harness stopped ends as "stuck".
        log?.finish(status: stopped ? "stuck" : status, now: now)
    }

    private func salted(_ digest: String) -> String { AgentStepFingerprint.digest(logSalt + digest) }

    /// Tool names in the log: the app's own, or a category (an MCP server's tools,
    /// a name the model made up).
    static let builtInToolNames: Set<String> = ["read_file", "read_files", "write_file", "edit_file", "search", "api_reference",
        "ask_user", "terminal", "launch_app", "verify_app", "update_plan", "read_skill", "delegate_task", "list_files",
        "computer_inspect", "computer_perform_action", "computer_set_text", "schedule_task", "list_scheduled_tasks",
        "cancel_scheduled_task", "run_project_command", "replace_file_lines", "patch", "consult_council", "remember", "forget"]

    static func loggedName(_ name: String) -> String {
        let canonical = AgentCallClassification.canonicalName(name)
        if builtInToolNames.contains(canonical) { return canonical }
        return canonical.hasPrefix("mcp") ? "mcp" : "other"
    }

    // MARK: helpers

    /// The fixed head of the prompt ([A] in spec 6.1): the system text, the tool
    /// schemas and the conversation up to and including the task, as this pass got them.
    static func prefixDigest(system: String, tools: [ToolSpec]?, toolPrompt: String? = nil, head: [(role: String, content: String)]) -> String {
        var text = "system\u{1F}" + system
        if let tools, let data = try? JSONSerialization.data(withJSONObject: tools, options: [.sortedKeys]) {
            text += "\u{1E}tools\u{1F}" + String(decoding: data, as: UTF8.self)
        }
        if let toolPrompt { text += "\u{1E}toolPrompt\u{1F}" + toolPrompt }
        for message in head { text += "\u{1E}" + message.role + "\u{1F}" + message.content }
        return AgentStepFingerprint.digest(text)
    }

    static func estimatedTokens(_ bytes: Int) -> Int { (max(0, bytes) + 3) / 4 }

    /// How many steps a plan update marks done.
    static func doneSteps(in arguments: [String: JSONValue]) -> Int {
        guard let items = try? AgentPlanning.parse(arguments) else { return 0 }
        return items.filter { AgentPlanning.canonicalStatus($0.status) == "done" }.count
    }

    /// A call in a few words, for the record after a reset: the tool and its target.
    static func describe(_ call: AgentRuntime.ToolCall) -> String {
        let arguments = call.arguments
        if let command = arguments["command"]?.asString() {
            let line = AgentStepFingerprint.collapsedWhitespace(command)
            return call.name + " `" + (line.count > 100 ? String(line.prefix(99)) + "…" : line) + "`"
        }
        if let path = arguments["path"]?.asString() { return call.name + " " + path }
        if let query = arguments["query"]?.asString() { return call.name + " \"" + String(query.prefix(60)) + "\"" }
        return call.name
    }

    /// An error item as the model reads it ("test: X" → "failing test X").
    static func readable(_ item: String) -> String {
        if item.hasPrefix("test: ") { return "failing test " + item.dropFirst("test: ".count) }
        if item.hasPrefix("error: ") { return String(item.dropFirst("error: ".count)) }
        return item
    }

    private static let errorLocation = try! NSRegularExpression(pattern: #"(?m)^\s*-?\s*([^\s:][^:\n]*\.[A-Za-z0-9]+):(\d+):"#)
    /// A failing test as the terminal lists it (spec 6.6), its place at the end:
    /// "- AppTests/testAdd — XCTAssertEqual failed: … (Tests/AppTests/AppTests.swift:12)".
    private static let failingTestLocation = try! NSRegularExpression(
        pattern: #"(?m)^- .*\(([^\s():][^():\n]*\.[A-Za-z0-9]+):(\d+)(?::\d+)?\)$"#)

    /// The diagnostic pack of D2 (spec 5.3): the code around each error, ±15
    /// lines, at most three errors.
    /// Small enough that three excerpts fit the record's notes (2 KiB) with the lines
    /// that say what failed.
    static func codeAround(errors output: String, policy: WorkspacePathPolicy, radius: Int = 6, limit: Int = 3) -> [String] {
        var seen: Set<String> = []
        var excerpts: [String] = []
        let range = NSRange(output.startIndex..., in: output)
        let matches = (errorLocation.matches(in: output, range: range) + failingTestLocation.matches(in: output, range: range))
            .sorted { $0.range.location < $1.range.location }
        for match in matches {
            guard excerpts.count < limit,
                  let pathRange = Range(match.range(at: 1), in: output), let lineRange = Range(match.range(at: 2), in: output),
                  let line = Int(output[lineRange]) else { continue }
            var path = String(output[pathRange])
            if path.hasPrefix("/") { path = (try? policy.relativeLabel(path)) ?? path }
            guard !path.hasPrefix("/"), seen.insert(path + ":\(line)").inserted else { continue }
            let start = max(1, line - radius)
            guard let snapshot = try? policy.readFileLines(at: path, startLine: start, maximumLines: 2 * radius + 1,
                    maximumBytes: 560, maximumScanBytes: 512 * 1_024), snapshot.reachedStartLine else { continue }
            var lines = String(decoding: snapshot.data, as: UTF8.self).components(separatedBy: "\n")
            if lines.last == "" { lines.removeLast() }
            let numbered = lines.enumerated().map { "\(start + $0.offset) | \($0.element)" }.joined(separator: "\n")
            excerpts.append("Code around \(path):\(line):\n" + numbered)
        }
        return excerpts
    }

    /// Where a result names its full output, and what ends the path: a line, or
    /// the "]" of a cut output's "[… N lines skipped; full log: path]".
    private static let fullLogMarkers: [(marker: String, end: Character)] = [
        ("Full command output: ", "\n"), ("Full captured command log: ", "\n"), ("; full log: ", "]"),
    ]

    /// The size of the full output a tool result points to, when it points to one.
    static func rawOutputBytes(content: String, root: URL?) -> Int? {
        for (marker, end) in fullLogMarkers {
            guard let range = content.range(of: marker, options: .backwards) else { continue }
            let rest = content[range.upperBound...]
            let path = String(rest.prefix { $0 != end && $0 != "\n" }).trimmingCharacters(in: .whitespaces)
            guard !path.isEmpty else { continue }
            let url = path.hasPrefix("/") ? URL(fileURLWithPath: path) : root?.appendingPathComponent(path)
            if let url, let size = (try? FileManager.default.attributesOfItem(atPath: url.path))?[.size] as? NSNumber {
                return size.intValue
            }
        }
        return nil
    }
}
