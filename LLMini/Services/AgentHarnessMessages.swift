import Foundation

/// What the harness says to the model (spec 5.6). General templates, the same for
/// every model and task: they name steps, calls and errors the run produced, never
/// anything about what the task is. English, like every other model-facing text.
enum AgentHarnessMessages {
    static let prefix = "[harness] "

    /// D1 at L1 for a call the harness answers itself: nothing was run.
    static func sameAsEarlier(step: Int, earlierOutput: String?) -> String {
        var text = prefix + "This call is identical to step \(step) and the project has not changed since. "
            + "It was not run again: the result is the same as at step \(step). Choose a different next action."
        if let earlierOutput, !earlierOutput.isEmpty {
            text += "\nResult of step \(step):\n" + earlierOutput
        }
        return text
    }

    /// A command that ran again at an unchanged state and printed exactly what it printed before.
    static func sameResult(step: Int, status: String?) -> String {
        (status.map { $0 + "\n" } ?? "") + prefix + "Same result as call #\(step): the project has not changed since, "
            + "and the output is identical. Choose a different next action."
    }

    /// D1 at L1 for a call that ran (a command, a write): the warning goes with its result.
    static func repeatedCall(step: Int) -> String {
        prefix + "This call is identical to step \(step) and the project has not changed since. "
            + "Repeating it gives the same result. Choose a different next action."
    }

    /// D2 at L1: the same error keeps coming back.
    static func sameError(count: Int, signature: String, test: Bool) -> String {
        var text = prefix + "The same error appeared \(count) times in a row despite edits: \(signature). "
            + "Read the code around the error and check the API before the next edit."
        if test {
            text += " Re-read the failing test against the requirement; the test itself may be wrong."
        }
        return text
    }

    /// A kind of check failed several times in a row, whatever the errors.
    static func failingChecks(kind: String, count: Int) -> String {
        kind == "test"
            ? prefix + "This is failing test run \(count) in a row. Read the first failure and the code it exercises, "
                + "and re-read that test against the requirement: the test itself may be wrong. Fix one cause, then run only that test before the whole suite."
            : prefix + "This is failing build \(count) in a row. Read the first error and the lines it points at, "
                + "check the API you use, fix that one cause, then build again."
    }

    /// D3 at L1: the answer repeats an earlier pass.
    static func repeatedAnswer(pass: Int) -> String {
        prefix + "Your last message repeats pass \(pass). Continue with the next concrete action."
    }

    /// D3 at L1 for passes without a tool call.
    static func noToolCall(count: Int) -> String {
        prefix + "Your last \(count) responses called no tool. To act, call one of your tools now, "
            + "in the tool-call format from your instructions; if the task is complete, give the final answer."
    }

    /// D4 at L1.
    static func pingPong(steps: Int) -> String {
        prefix + "The last \(steps) calls alternate between the same two actions and the project does not change. "
            + "Stop alternating; choose a different next action."
    }

    /// D6: the GUI check budget is used up; the call was not run.
    static func guiBudget(used: Int) -> String {
        prefix + "The app's window was checked \(used) times and the app has not changed since, so another look would show the same. "
            + "This call was not run. Change the code and build it first, or finish the remaining work and report what the checks showed."
    }

    /// D6: many passes on one plan item.
    static func longPlanItem(passes: Int) -> String {
        prefix + "\(passes) passes went into the current plan item. If the approach does not work, change it or mark the item blocked."
    }

    /// D6: many passes while the last build or test run is failing.
    static func failingPasses(count: Int, tests: Bool, record: FailedTestRunRecord? = nil) -> String {
        let instruction = "\(count) passes went by since \(tests ? "a test run" : "a build") last passed. Stop rewriting whole parts of the code. "
            + (tests
                ? "For each failing test, read what the task requires and what the test expects: a test that contradicts "
                    + "the requirement is wrong, and the test must be fixed, not the code. Then fix one cause and run that test alone."
                : "Read the first error and the lines it points at, fix that one cause, then build again.")
        guard tests, let record else { return prefix + instruction }
        return prefix + ([record.contradiction, instruction].compactMap { $0 } + record.details).joined(separator: "\n")
    }

    /// The same, in the record of the clean context that follows forty such passes.
    static func failingPassesNote(tests: Bool, record: FailedTestRunRecord? = nil) -> String {
        guard tests else { return "Before any edit: read the first build error and the lines it points at, and fix that one cause." }
        let details = record?.details ?? []
        let instruction = details.isEmpty
            ? "Before any edit: for each failing test compare what it expects with what the task requires. A test that "
                + "contradicts the requirement is wrong: fix the test, not the code. Do not rewrite code that other tests pass."
            : "Before any edit, write one line per listed test giving what the task requires, what the test expects, and whether the test is right. Fix a test that contradicts the requirement."
        return ([record?.contradiction, instruction].compactMap { $0 } + details).joined(separator: "\n")
    }

    /// Spec 7.3: a plan step is done only after a passing check.
    static let cannotMarkDone = prefix + "Cannot mark a step done: no build or test has passed since the last change. "
        + "Run the check (fix it if it fails), then mark the step done."

    /// L2: the context was reset (said in the first instruction after it).
    static let contextReset = prefix + "Context was reset because there was no progress. What was tried and failed "
        + "is listed in the session record. Do not repeat those approaches."

    /// L2+: the files went back to the last passing build.
    static func restored(files: Int, kept: [String] = [], skipped: [String] = []) -> String {
        var text = prefix + "Files were restored to the last state where the build passed; \(files) files changed back. "
            + "Changes after it were discarded."
        if !kept.isEmpty {
            text += " Files created after it were kept: " + listed(kept) + ". Remove the ones that are not needed."
        }
        if !skipped.isEmpty {
            text += " Files changed outside this run were left as they are: " + listed(skipped) + "."
        }
        return text
    }

    private static func listed(_ paths: [String]) -> String {
        paths.prefix(12).joined(separator: ", ") + (paths.count > 12 ? " and \(paths.count - 12) more" : "")
    }

    /// L3, for the run's report and the user.
    static func stopReport(_ event: AgentLoopDetector.Event, minutes: Int?) -> String {
        // A time limit is a limit, not a judgement of the work.
        let lead = event.signature == AgentLoopDetector.runTimeSignature ? "time limit" : "no progress"
        var text = "\(lead) (\(event.detector.rawValue)): \(event.detail)"
        if let minutes { text += ", after \(minutes) min" }
        return text
    }
}
