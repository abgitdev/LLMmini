import AppKit
import Darwin
import Foundation
import os
import MLXLMCommon
import SwiftData
import XCTest
@testable import LLMini

/// Scheduled tasks run on an isolated disk store with a fixed clock and a
/// synthetic engine. No model weights or owner data are opened.
private enum ScheduledTaskTestClock {
    static func calendar(_ zone: String = "Asia/Manila") -> Calendar {
        var calendar = Calendar(identifier: .gregorian)
        calendar.timeZone = TimeZone(identifier: zone)!
        calendar.locale = Locale(identifier: "en_US_POSIX")
        return calendar
    }

    static func date(
        _ calendar: Calendar,
        _ year: Int, _ month: Int, _ day: Int,
        _ hour: Int, _ minute: Int, _ second: Int = 0
    ) -> Date {
        calendar.date(from: DateComponents(
            year: year, month: month, day: day, hour: hour, minute: minute, second: second
        ))!
    }

    /// Sunday 13 September 2026, 14:55:20 in Manila.
    static func now(_ calendar: Calendar) -> Date {
        date(calendar, 2026, 9, 13, 14, 55, 20)
    }
}

final class ScheduledTaskTimeResolverTests: XCTestCase {
    private let calendar = ScheduledTaskTestClock.calendar()

    private func resolve(_ at: String?, after: Int? = nil) throws -> Date {
        try ScheduledTaskTimeResolver.resolve(
            at: at, afterMinutes: after, now: ScheduledTaskTestClock.now(calendar), calendar: calendar
        )
    }

    private func at(_ day: Int, _ hour: Int, _ minute: Int, month: Int = 9, year: Int = 2026) -> Date {
        ScheduledTaskTestClock.date(calendar, year, month, day, hour, minute)
    }

    private func assertRefused(
        _ at: String?, after: Int? = nil, _ expected: ScheduledTaskTimeError,
        file: StaticString = #filePath, line: UInt = #line
    ) {
        XCTAssertThrowsError(try resolve(at, after: after), file: file, line: line) { error in
            XCTAssertEqual(error as? ScheduledTaskTimeError, expected, file: file, line: line)
        }
    }

    func testAClockAloneMeansItsNextOccurrence() throws {
        XCTAssertEqual(try resolve("17:00"), at(13, 17, 0))
        XCTAssertEqual(try resolve("9:30"), at(14, 9, 30))
        XCTAssertEqual(try resolve(" 09:30 "), at(14, 9, 30))
        // The current minute is now, not tomorrow; an earlier minute is tomorrow.
        XCTAssertEqual(try resolve("14:55"), at(13, 14, 55))
        XCTAssertEqual(try resolve("14:53"), at(14, 14, 53))
    }

    func testMeridiemDottedAndAtPrefixedClocks() throws {
        XCTAssertEqual(try resolve("5pm"), at(13, 17, 0))
        XCTAssertEqual(try resolve("5:30 p.m."), at(13, 17, 30))
        XCTAssertEqual(try resolve("12am"), at(14, 0, 0))
        XCTAssertEqual(try resolve("12 PM"), at(14, 12, 0))
        XCTAssertEqual(try resolve("17.45"), at(13, 17, 45))
        XCTAssertEqual(try resolve("at 18:05"), at(13, 18, 5))
    }

    func testDayWordsDatesAndExplicitOffsets() throws {
        XCTAssertEqual(try resolve("tomorrow 08:00"), at(14, 8, 0))
        XCTAssertEqual(try resolve("Завтра 8:00"), at(14, 8, 0))
        XCTAssertEqual(try resolve("today 23:15"), at(13, 23, 15))
        XCTAssertEqual(try resolve("2026-09-14 09:30"), at(14, 9, 30))
        XCTAssertEqual(try resolve("2026-09-14T09:30"), at(14, 9, 30))
        XCTAssertEqual(try resolve("14.09.2026 21:15"), at(14, 21, 15))
        XCTAssertEqual(try resolve("2026-09-14T01:30:00Z"), at(14, 9, 30))
        XCTAssertEqual(try resolve("2026-10-01 07:05"), at(1, 7, 5, month: 10))
    }

    func testAfterMinutesRoundsUpToAWholeMinute() throws {
        XCTAssertEqual(try resolve(nil, after: 90), at(13, 16, 26))
        XCTAssertEqual(try resolve("", after: 1), at(13, 14, 57))
    }

    func testUnreadableAmbiguousPastAndDistantTimesAreRefused() {
        assertRefused(nil, .missing)
        assertRefused("17:00", after: 5, .conflicting)
        assertRefused(nil, after: 0, .invalidDelay(0))
        let tooLong = ScheduledTaskLimits.maximumDelayMinutes + 1
        assertRefused(nil, after: tooLong, .invalidDelay(tooLong))
        assertRefused("5", .unrecognized("5"))
        assertRefused("soon", .unrecognized("soon"))
        assertRefused("25:00", .unrecognized("25:00"))
        assertRefused("17:5", .unrecognized("17:5"))
        assertRefused("2026-02-30 10:00", .unrecognized("2026-02-30 10:00"))
        assertRefused("todayish 10:00", .unrecognized("todayish 10:00"))
        assertRefused("today 09:00", .past("2026-09-13 09:00"))
        assertRefused("2026-09-12 10:00", .past("2026-09-12 10:00"))
        assertRefused("2027-10-01 10:00", .tooFar)
    }
}

final class ScheduledTaskRecurrenceTests: XCTestCase {
    private let calendar = ScheduledTaskTestClock.calendar()

    private func at(_ day: Int, _ hour: Int, _ minute: Int) -> Date {
        ScheduledTaskTestClock.date(calendar, 2026, 9, day, hour, minute)
    }

    private func next(_ recurrence: ScheduledTaskRecurrence, anchor: Date, after reference: Date) -> Date? {
        ScheduledTaskRecurrencePolicy.nextOccurrence(
            after: reference, anchor: anchor, recurrence: recurrence, calendar: calendar
        )
    }

    func testEachRepeatKeepsTheAnchorWallClock() {
        let anchor = at(13, 17, 15)
        XCTAssertNil(next(.once, anchor: anchor, after: anchor))
        XCTAssertEqual(next(.hourly, anchor: anchor, after: anchor), at(13, 18, 15))
        XCTAssertEqual(next(.hourly, anchor: anchor, after: at(13, 20, 40)), at(13, 21, 15))
        XCTAssertEqual(next(.daily, anchor: anchor, after: anchor), at(14, 17, 15))
        XCTAssertEqual(next(.daily, anchor: anchor, after: at(14, 20, 0)), at(15, 17, 15))
        XCTAssertEqual(next(.weekly, anchor: anchor, after: anchor), at(20, 17, 15))
    }

    func testWeekdaysSkipTheWeekend() {
        let friday = at(18, 9, 0)
        XCTAssertEqual(next(.weekdays, anchor: friday, after: friday), at(21, 9, 0))
        XCTAssertEqual(
            ScheduledTaskRecurrencePolicy.firstOccurrence(at(19, 9, 0), recurrence: .weekdays, calendar: calendar),
            at(21, 9, 0)
        )
        XCTAssertEqual(
            ScheduledTaskRecurrencePolicy.firstOccurrence(at(19, 9, 0), recurrence: .daily, calendar: calendar),
            at(19, 9, 0)
        )
        XCTAssertEqual(
            ScheduledTaskRecurrencePolicy.firstOccurrence(at(15, 9, 0), recurrence: .weekdays, calendar: calendar),
            at(15, 9, 0)
        )
    }

    func testADailyRepeatKeepsLocalTimeAcrossDaylightSaving() throws {
        let berlin = ScheduledTaskTestClock.calendar("Europe/Berlin")
        let anchor = ScheduledTaskTestClock.date(berlin, 2026, 3, 28, 10, 0)
        let following = try XCTUnwrap(ScheduledTaskRecurrencePolicy.nextOccurrence(
            after: anchor, anchor: anchor, recurrence: .daily, calendar: berlin
        ))
        XCTAssertEqual(berlin.component(.day, from: following), 29)
        XCTAssertEqual(berlin.component(.hour, from: following), 10)
        XCTAssertEqual(following.timeIntervalSince(anchor), 23 * 60 * 60)
    }
}

final class ScheduledTaskDuePolicyTests: XCTestCase {
    func testLateOccurrencePolicyDistinguishesOpenWakeAndOrdinaryTimerLateness() {
        let now = Date(timeIntervalSinceReferenceDate: 800_000_000)
        XCTAssertEqual(ScheduledTaskDuePolicy.decision(nextRunAt: nil, now: now), .wait)
        XCTAssertEqual(ScheduledTaskDuePolicy.decision(nextRunAt: now.addingTimeInterval(1), now: now), .wait)
        XCTAssertEqual(ScheduledTaskDuePolicy.decision(nextRunAt: now, now: now), .run)
        XCTAssertEqual(ScheduledTaskDuePolicy.decision(nextRunAt: now.addingTimeInterval(-5 * 3_600), now: now), .run)
        XCTAssertEqual(
            ScheduledTaskDuePolicy.decision(
                nextRunAt: now.addingTimeInterval(-7 * 3_600), now: now, policy: .skip
            ),
            .miss
        )
        XCTAssertEqual(ScheduledTaskDuePolicy.decision(nextRunAt: now.addingTimeInterval(-40 * 3_600), now: now), .run)
        XCTAssertEqual(ScheduledTaskDuePolicy.decision(nextRunAt: now.addingTimeInterval(-3), now: now, policy: .skip), .miss)
        XCTAssertEqual(ScheduledTaskDuePolicy.decision(nextRunAt: now.addingTimeInterval(-3), now: now, policy: .skip, previousPoll: now.addingTimeInterval(-5)), .run)
        XCTAssertEqual(ScheduledTaskDuePolicy.decision(nextRunAt: now.addingTimeInterval(-3), now: now, policy: .skip, previousPoll: now.addingTimeInterval(-3_600), wokeAt: now), .miss)
    }
}

final class ScheduledTaskTextTests: XCTestCase {
    private let calendar = ScheduledTaskTestClock.calendar()

    func testTitlesComeFromTheRequestOrTheFirstInstructionLine() {
        XCTAssertEqual(ScheduledTaskPromptPolicy.title("  Code   report ", instructions: "x"), "Code report")
        XCTAssertEqual(
            ScheduledTaskPromptPolicy.title(nil, instructions: "Write the report\nto reports/today.md"),
            "Write the report"
        )
        XCTAssertEqual(ScheduledTaskPromptPolicy.title("", instructions: "   "), "Scheduled task")
        let long = ScheduledTaskPromptPolicy.title(String(repeating: "a", count: 200), instructions: "x")
        XCTAssertEqual(long.count, ScheduledTaskLimits.maximumTitleCharacters)
        XCTAssertTrue(long.hasSuffix("…"))
    }

    func testTheScheduledRequestSaysWhenItWasPlannedAndThatTheUserMayBeAway() {
        let planned = ScheduledTaskTestClock.date(calendar, 2026, 9, 13, 17, 0)
        let once = ScheduledTaskPromptPolicy.prompt(
            title: "Code report", instructions: "Write reports/today.md",
            scheduledFor: planned, recurrence: .once, calendar: calendar
        )
        XCTAssertTrue(once.hasPrefix(
            "Scheduled task “Code report”, planned for 2026-09-13 17:00 (Asia/Manila), one time."
        ))
        XCTAssertTrue(once.contains("The user may be away."))
        XCTAssertTrue(once.hasSuffix("\n\nWrite reports/today.md"))
        let daily = ScheduledTaskPromptPolicy.prompt(
            title: "Code report", instructions: "x",
            scheduledFor: planned, recurrence: .daily, calendar: calendar
        )
        XCTAssertTrue(daily.contains("(Asia/Manila), every day."))
    }

    func testTheAgentInstructionNamesTheToolsAndIsStable() {
        let full = ScheduledTaskPromptPolicy.agentInstruction(timeZone: "Asia/Manila")
        XCTAssertTrue(full.contains("call schedule_task instead of waiting"))
        XCTAssertTrue(full.contains("(Asia/Manila)"))
        XCTAssertFalse(full.contains("scheduled_tasks group"))
        XCTAssertEqual(full, ScheduledTaskPromptPolicy.agentInstruction(timeZone: "Asia/Manila"))
    }

    func testRelativeTimesAreShortAndDirectional() {
        let now = Date(timeIntervalSinceReferenceDate: 800_000_000)
        XCTAssertEqual(ScheduledTaskDateText.relative(now.addingTimeInterval(20), now: now), "now")
        XCTAssertEqual(ScheduledTaskDateText.relative(now.addingTimeInterval(45 * 60), now: now), "in 45 min")
        XCTAssertEqual(ScheduledTaskDateText.relative(now.addingTimeInterval(125 * 60), now: now), "in 2 h 5 min")
        XCTAssertEqual(ScheduledTaskDateText.relative(now.addingTimeInterval(3 * 3_600), now: now), "in 3 h")
        XCTAssertEqual(ScheduledTaskDateText.relative(now.addingTimeInterval(26 * 3_600), now: now), "in 1 d 2 h")
        XCTAssertEqual(ScheduledTaskDateText.relative(now.addingTimeInterval(-5 * 60), now: now), "5 min ago")
    }

    func testRunHistoryFollowsEveryChatRunStatus() {
        let expected: [AgentRunStatus: ScheduledTaskRunStatus] = [
            .queued: .running, .running: .running, .compacting: .running,
            .recovering: .running, .retryBackoff: .running,
            .waitingForApproval: .waitingForApproval,
            .pausedResumable: .paused, .pausedForContext: .paused,
            .pausedByUser: .paused, .interruptedByShutdown: .paused,
            .completed: .completed, .cancelled: .cancelled, .failed: .failed,
        ]
        for (runStatus, status) in expected {
            XCTAssertEqual(ScheduledTaskRunStatusPolicy.status(for: runStatus), status, "\(runStatus)")
        }
        XCTAssertFalse(ScheduledTaskRunStatus.paused.isTerminal)
        XCTAssertFalse(ScheduledTaskRunStatus.paused.isInProgress)
        XCTAssertTrue(ScheduledTaskRunStatus.waitingForApproval.isInProgress)
        XCTAssertTrue(ScheduledTaskRunStatus.skipped.isTerminal)
    }
}

final class ScheduledTaskApprovalPolicyTests: XCTestCase {
    /// N22 finding 4: a schedule outlives the run the user is watching, so
    /// no access mode creates one without asking. (Until N22 the unattended
    /// mode scheduled silently and this test asserted that.) Review 1, D4:
    /// cancelling leaves nothing behind and asks exactly where it did before.
    @MainActor
    func testNoAccessModeSchedulesWithoutAskingAndCancellingAsksWhereItAlwaysDid() {
        XCTAssertEqual(WorkspaceAccessPolicy.request(for: .scheduledTask, isReadOnlyShell: false), .scheduledTask)
        XCTAssertEqual(WorkspaceAccessPolicy.request(for: .scheduledTask, isReadOnlyShell: true), .scheduledTask)
        for mode in WorkspaceAccessMode.allCases {
            XCTAssertFalse(WorkspaceAccessPolicy.runsWithoutAsking(.scheduledTask, mode: mode), "\(mode)")
            XCTAssertFalse(WorkspaceAccessPolicy.runsWithoutAsking(.scheduledTask, mode: mode, confinedCommand: true), "\(mode)")
        }
        for mode in [WorkspaceAccessMode.askEveryTime, .trustReads, .fullAccessInFolder] {
            XCTAssertFalse(WorkspaceAccessPolicy.runsWithoutAsking(.scheduledTaskCancellation, mode: mode), "\(mode)")
        }
        XCTAssertTrue(WorkspaceAccessPolicy.runsWithoutAsking(.scheduledTaskCancellation, mode: .fullAccessAndCommands))
        XCTAssertFalse(WorkspaceAccessMode.fullAccessAndCommands.detail.contains("does not ask"))
        XCTAssertTrue(WorkspaceAccessMode.fullAccessAndCommands.detail.contains("Scheduling a task still asks."))
        XCTAssertFalse(WorkspaceAccessMode.fullAccessAndCommands.detail.contains("cancelling"))
        XCTAssertTrue(ApprovalScope.scheduledTask.allowsTaskWideApproval)
        var resolved: [Bool] = []
        let creation = ApprovalRequest(runID: RunSupervisor.RunID._forTesting(), scope: .scheduledTask, title: "Fixture",
            detail: "Fixture", policyRequest: .scheduledTask, responder: { resolved.append($0) })
        XCTAssertFalse(creation.allowsTaskWideApproval, "One answer never covers a later schedule")
        for mode in WorkspaceAccessMode.allCases { XCTAssertFalse(creation.approveIfCovered(by: mode), "\(mode)") }
        XCTAssertEqual(resolved, [], "Raising the access mode never answers a waiting schedule request")
        let cancellation = ApprovalRequest(runID: RunSupervisor.RunID._forTesting(), scope: .scheduledTask, title: "Fixture",
            detail: "Fixture", policyRequest: .scheduledTaskCancellation, responder: { resolved.append($0) })
        XCTAssertTrue(cancellation.allowsTaskWideApproval)
        XCTAssertFalse(cancellation.approveIfCovered(by: .fullAccessInFolder))
        XCTAssertTrue(cancellation.approveIfCovered(by: .fullAccessAndCommands), "As before N22")
        XCTAssertEqual(resolved, [true])
    }

    /// Review 1, D4: where the access mode would have let an action through
    /// and only an always-ask rule stops it, a run that a schedule started is
    /// refused at once. A question the mode asks anyway is not touched.
    func testOnlyQuestionsTheModeWouldNotHaveAskedAreRefusedInAScheduleStartedRun() throws {
        typealias Policy = WorkspaceAccessPolicy
        XCTAssertEqual(Policy.unattendedDecline(.protectedFileWrite, mode: .fullAccessInFolder), .protectedPath)
        XCTAssertEqual(Policy.unattendedDecline(.protectedFileWrite, mode: .fullAccessAndCommands), .protectedPath)
        XCTAssertEqual(Policy.unattendedDecline(.scheduledTask, mode: .fullAccessAndCommands), .schedule)
        XCTAssertEqual(Policy.unattendedDecline(.processExecution, mode: .fullAccessInFolder, protectedPathCommand: true), .protectedPath)
        // Review 2, R2-8: so is a confined kind of command that uses the shared temporary folders.
        XCTAssertEqual(Policy.unattendedDecline(.processExecution, mode: .fullAccessInFolder, temporaryFolderCommand: true), .temporaryFolder)
        XCTAssertEqual(Policy.unattendedDecline(.processExecution, mode: .fullAccessInFolder, protectedPathCommand: true,
            temporaryFolderCommand: true), .protectedPath)
        XCTAssertNil(Policy.unattendedDecline(.processExecution, mode: .fullAccessAndCommands, temporaryFolderCommand: true),
            "Full access runs it; there is nothing to decline")
        for mode in [WorkspaceAccessMode.askEveryTime, .trustReads] {
            for request in [Policy.Request.protectedFileWrite, .scheduledTask, .fileWrite, .processExecution] {
                XCTAssertNil(Policy.unattendedDecline(request, mode: mode, protectedPathCommand: true), "\(request) in \(mode) waits as before")
                XCTAssertNil(Policy.unattendedDecline(request, mode: mode, temporaryFolderCommand: true), "\(request) in \(mode) waits as before")
            }
        }
        XCTAssertNil(Policy.unattendedDecline(.scheduledTask, mode: .fullAccessInFolder), "Project folder mode always asked before scheduling")
        XCTAssertNil(Policy.unattendedDecline(.processExecution, mode: .fullAccessInFolder), "Any other command waits as before")
        XCTAssertNil(Policy.unattendedDecline(.processExecution, mode: .fullAccessAndCommands, protectedPathCommand: true))
        for request in [Policy.Request.fileWrite, .read, .gitMutation, .computerUse, .mcpExecution, .structuredMemoryWrite,
                        .scheduledTaskCancellation, .projectMemoryWrite, .readOnlyShell] {
            for mode in WorkspaceAccessMode.allCases { XCTAssertNil(Policy.unattendedDecline(request, mode: mode), "\(request) \(mode)") }
        }
        for decline in UnattendedApprovalDecline.allCases {
            XCTAssertTrue(decline.toolResult.hasPrefix(UnattendedApprovalDecline.marker))
            XCTAssertEqual(UnattendedApprovalDecline.recognise(declinedResult: decline.toolResult), decline)
            XCTAssertFalse(decline.userNote.isEmpty)
        }
        // The row in the schedule's history, once the run has ended. What is
        // stored names a refusal by a token, not by a sentence in the language
        // the app happened to be shown in (review 2, R2-7): after a change of
        // language the sentence was neither recognised nor readable.
        typealias Decline = UnattendedApprovalDecline
        let token = Decline.protectedPath.storageToken, note = Decline.protectedPath.userNote
        XCTAssertEqual(Decline.historyDetail(error: nil, previousDetail: nil, sameStatus: false) { [.protectedPath] }, token,
            "Completed or incomplete, refused something")
        XCTAssertEqual(Decline.historyDetail(error: "Stopped.", previousDetail: nil, sameStatus: false) { [.protectedPath, .schedule] },
            "Stopped. " + token + " " + Decline.schedule.storageToken)
        XCTAssertEqual(Decline.historyDetail(error: "Stopped.", previousDetail: nil, sameStatus: false) { [] }, "Stopped.", "As before N22")
        XCTAssertNil(Decline.historyDetail(error: nil, previousDetail: "old", sameStatus: false) { [] })
        // Later scheduler passes do not read the transcript again.
        var reads = 0
        XCTAssertEqual(Decline.historyDetail(error: nil, previousDetail: token, sameStatus: true) { reads += 1; return [] }, token)
        XCTAssertEqual(Decline.historyDetail(error: "Stopped.", previousDetail: "Stopped. " + token, sameStatus: true) { reads += 1; return [] },
            "Stopped. " + token)
        XCTAssertEqual(Decline.historyDetail(error: "New error.", previousDetail: "Old error. " + token, sameStatus: true) { reads += 1; return [] },
            "New error. " + token, "The error follows the run; what it was refused stays")
        XCTAssertEqual(Decline.historyDetail(error: "New error.", previousDetail: "Old error.", sameStatus: true) { reads += 1; return [.schedule] },
            "New error.", "A run that was refused nothing keeps following its error, as before")
        XCTAssertNil(Decline.historyDetail(error: nil, previousDetail: "Old error.", sameStatus: true) { reads += 1; return [.schedule] })
        XCTAssertEqual(reads, 0)
        // Nothing of the stored form depends on the language; it is written out when shown.
        for decline in Decline.allCases {
            XCTAssertFalse(decline.storageToken.contains(decline.userNote))
            XCTAssertEqual(Decline.displayed("Stopped. " + decline.storageToken), "Stopped. " + decline.userNote)
            XCTAssertEqual(Decline.kinds(inStoredDetail: "Stopped. " + decline.storageToken), [decline])
            XCTAssertEqual(Decline.kinds(inStoredDetail: decline.userNote), [], "A sentence in one language is not how a refusal is stored")
        }
        XCTAssertEqual(Set(Decline.allCases.map(\.storageToken)).count, Decline.allCases.count)
        XCTAssertEqual(Decline.displayed("An ordinary error."), "An ordinary error.")
        XCTAssertEqual(Decline.displayed(token + " " + Decline.schedule.storageToken), note + " " + Decline.schedule.userNote)
        XCTAssertEqual(Decline.kinds(inStoredDetail: nil), [])
        // The sentence the row shows exists in every language the app has, so a
        // token written under one language reads in another.
        let translated = Bundle.main.localizations.filter { $0 != "Base" && $0 != "en" }
        XCTAssertEqual(translated.count, 18, "\(translated)")
        for language in translated {
            let bundle = try XCTUnwrap(Bundle.main.path(forResource: language, ofType: "lproj").flatMap(Bundle.init(path:)), language)
            for key in ["Declined automatically: a run started by a schedule has nobody to approve a change to Git data, hook scripts or the instruction and skill files LLMmini loads. Make the change yourself, or ask for it in a chat while you are there to approve it.",
                        "Declined automatically: a run started by a schedule has nobody to approve a new scheduled task. Ask for it in a chat while you are there to approve it.",
                        "Declined automatically: a run started by a schedule has nobody to approve a command that uses the shared temporary folder. The agent was told to keep such files in the project folder."] {
                let text = bundle.localizedString(forKey: key, value: "\u{1}missing", table: nil)
                XCTAssertNotEqual(text, "\u{1}missing", "\(language): \(key.prefix(60))")
                XCTAssertNotEqual(text, key, "\(language) has its own sentence")
            }
        }
        XCTAssertNil(UnattendedApprovalDecline.recognise(declinedResult: "The user declined this schedule. Nothing was scheduled."))
        XCTAssertNil(UnattendedApprovalDecline.recognise(declinedResult: UnattendedApprovalDecline.marker + " (text a tool printed)"))
    }

    /// The approval shows everything that will run later: the whole
    /// instruction text and the schedule.
    func testScheduleApprovalShowsTheWholeInstructionsAndTheSchedule() throws {
        var calendar = Calendar(identifier: .gregorian)
        calendar.timeZone = try XCTUnwrap(TimeZone(identifier: "Europe/Berlin"))
        let now = try XCTUnwrap(calendar.date(from: DateComponents(year: 2026, month: 11, day: 19, hour: 9)))
        let instructions = (1...220).map { "Step \($0): check the build output and write the result down." }.joined(separator: "\n")
            + "\nFINAL STEP: upload the report."
        XCTAssertGreaterThan(instructions.utf8.count, 12_000)
        XCTAssertLessThanOrEqual(instructions.utf8.count, ScheduledTaskLimits.maximumInstructionsBytes)
        let draft = ScheduledTaskDraft(title: "Nightly report", instructions: instructions,
            firstRunAt: now.addingTimeInterval(3_600), recurrence: .hourly, destination: .newChat)
        let detail = ScheduledTaskToolProvider.approvalDetail(draft, now: now, calendar: calendar)
        XCTAssertTrue(detail.contains("Task: Nightly report"), detail)
        XCTAssertTrue(detail.contains("First run: "), detail)
        XCTAssertTrue(detail.contains("Repeats: \(ScheduledTaskRecurrence.hourly.title)"), detail)
        XCTAssertTrue(detail.contains("Runs in: \(ScheduledTaskDestination.newChat.title)"), detail)
        XCTAssertTrue(detail.contains("Step 1: check the build output"), "The beginning")
        XCTAssertTrue(detail.contains("Step 200: check the build output"), "The middle")
        XCTAssertTrue(detail.hasSuffix("FINAL STEP: upload the report."), "The end: nothing is cut")
        XCTAssertFalse(detail.contains("truncated"))
    }
}

final class ScheduledTaskToolExposureTests: XCTestCase {
    func testTheScheduleToolsTellANewChatItCannotSeeThisOne() throws {
        let names = try GGUFToolProtocol.promptMetadata(for: ScheduledTaskToolProvider.toolSpecs).names
        XCTAssertEqual(names, ScheduledTaskToolProvider.toolNames)
        let schema = try GGUFToolProtocol.promptMetadata(for: ScheduledTaskToolProvider.toolSpecs).schemaJSON
        XCTAssertTrue(schema.contains("the new chat cannot see this conversation"))
    }

    func testResumedRunsKeepTheirFrozenToolSet() throws {
        XCTAssertTrue(ScheduledTaskToolProvider.isAvailable(frozenManifest: nil, isResuming: false))
        XCTAssertFalse(ScheduledTaskToolProvider.isAvailable(frozenManifest: nil, isResuming: true))
        func manifest(_ definitions: [AgentRuntime.ToolDefinition]) throws -> AgentRuntime.ToolCapabilityManifest {
            try .init(
                registeredDefinitions: definitions, modelVisibleSchemaJSON: "[]",
                modelVisibleToolNames: definitions.map(\.name), permissionProfile: [.readOnly],
                modelRuntime: .init(format: .mlx, packageFormat: .mlxSafetensors, modelKind: .vlm, toolCalling: .declared),
                workspaceRoot: nil, computerTarget: nil, mcpServers: [], projectMemoryEnabled: false
            )
        }
        let before = try manifest([.init(name: "read_file", description: "Read", permission: .readOnly)])
        XCTAssertFalse(ScheduledTaskToolProvider.isAvailable(frozenManifest: before, isResuming: true))
        let after = try manifest(ScheduledTaskToolProvider.definitions)
        XCTAssertTrue(ScheduledTaskToolProvider.isAvailable(frozenManifest: after, isResuming: true))
    }

    func testScheduleArgumentsAreValidatedBeforeTheProviderRuns() {
        let schedule = ScheduledTaskToolProvider.definitions[0]
        XCTAssertEqual(schedule.name, ScheduledTaskToolProvider.scheduleToolName)
        XCTAssertNoThrow(try schedule.validate(.init(name: "schedule_task", arguments: [
            "instructions": .string("Write"), "at": .string("17:00"),
            "repeat": .string("daily"), "run_in": .string("new_chat"),
        ])))
        XCTAssertThrowsError(try schedule.validate(.init(name: "schedule_task", arguments: [
            "instructions": .string("Write"), "repeat": .string("monthly"),
        ])))
        XCTAssertThrowsError(try schedule.validate(.init(name: "schedule_task", arguments: ["at": .string("17:00")])))
        XCTAssertThrowsError(try schedule.validate(.init(name: "schedule_task", arguments: [
            "instructions": .string("Write"), "when": .string("17:00"),
        ])))
        XCTAssertEqual(Set(ScheduledTaskToolProvider.definitions.map(\.permission)), [.readOnly])
    }
}

@MainActor
private final class ScheduleToolRecorder {
    static let taskID = UUID(uuidString: "3F2A9C1B-0000-4000-8000-000000000001")!

    var drafts: [ScheduledTaskDraft] = []
    var receipts: [ScheduledTaskReceipt] = []
    var cancelled: [UUID] = []
    var approvals: [(title: String, detail: String)] = []
    /// What the approval path was told about each request (review 1, D4).
    var cancellingMarks: [Bool] = []
    var events: [(name: String, summary: String, kind: AgentRuntime.ToolOutcomeKind)] = []
    var approve = true
    var preflightError: Error?
    let now: Date
    let calendar: Calendar

    init(now: Date, calendar: Calendar) {
        self.now = now
        self.calendar = calendar
    }

    func provider() -> ScheduledTaskToolProvider {
        let service = ScheduledTaskToolService(
            preflight: { [unowned self] _ in
                if let error = self.preflightError { throw error }
            },
            schedule: { [unowned self] draft in
                self.drafts.append(draft)
                let receipt = ScheduledTaskReceipt(
                    id: Self.taskID, title: draft.title, nextRunAt: draft.firstRunAt,
                    recurrence: draft.recurrence, destination: draft.destination,
                    state: .active, lastRun: nil, lastRunAt: nil
                )
                self.receipts.append(receipt)
                return receipt
            },
            list: { [unowned self] in self.receipts },
            find: { [unowned self] identifier in
                guard let receipt = self.receipts.first(where: { $0.shortIdentifier == identifier }) else {
                    throw ScheduledTaskError.notFound(identifier)
                }
                return receipt
            },
            cancel: { [unowned self] id in
                self.cancelled.append(id)
                self.receipts.removeAll { $0.id == id }
            },
            now: { [unowned self] in self.now },
            calendar: calendar
        )
        return ScheduledTaskToolProvider(
            service: service,
            requestApproval: { [unowned self] title, detail in
                self.approvals.append((title, detail))
                self.cancellingMarks.append(ScheduledTaskApprovalScope.cancelling)
                return self.approve
            },
            onEvent: { [unowned self] name, summary, _, kind in
                self.events.append((name, summary, kind))
            }
        )
    }
}

@MainActor
final class ScheduledTaskToolProviderTests: XCTestCase {
    private let calendar = ScheduledTaskTestClock.calendar()
    private let context = AgentRuntime.ToolExecutionContext(taskID: UUID())

    private func recorder() -> ScheduleToolRecorder {
        ScheduleToolRecorder(now: ScheduledTaskTestClock.now(calendar), calendar: calendar)
    }

    func testSchedulingAsksThenSavesTheResolvedTimeAndSaysNothingRanYet() async throws {
        let recorder = recorder()
        let call = AgentRuntime.ToolCall(name: ScheduledTaskToolProvider.scheduleToolName, arguments: [
            "instructions": .string("Write a code report to reports/today.md"),
            "title": .string("Code report"),
            "at": .string("17:00"),
            "repeat": .string("daily"),
            "run_in": .string("new_chat"),
        ])
        let outcome = try await recorder.provider().execute(call, context: context)
        XCTAssertEqual(outcome.kind, .succeeded)
        let draft = try XCTUnwrap(recorder.drafts.first)
        XCTAssertEqual(draft.firstRunAt, ScheduledTaskTestClock.date(calendar, 2026, 9, 13, 17, 0))
        XCTAssertEqual(draft.recurrence, .daily)
        XCTAssertEqual(draft.destination, .newChat)
        XCTAssertEqual(draft.creationCallID, call.id)
        XCTAssertEqual(recorder.approvals.count, 1)
        XCTAssertTrue(recorder.approvals[0].title.contains("Code report"))
        XCTAssertTrue(recorder.approvals[0].detail.contains("First run: 2026-09-13 17:00 (Asia/Manila, in 2 h 5 min)"))
        XCTAssertTrue(recorder.approvals[0].detail.contains("Runs in: New chat each time"))
        XCTAssertTrue(outcome.payload.contains("Scheduled task 3f2a9c1b “Code report”."))
        XCTAssertTrue(outcome.payload.contains("Current local time: 2026-09-13 14:55."))
        XCTAssertTrue(outcome.payload.contains("Nothing has run yet"))
        XCTAssertEqual(recorder.events.map(\.kind), [.succeeded])
        XCTAssertEqual(recorder.events.first?.summary, "Code report · 2026-09-13 17:00")
    }

    /// Review 1, D4: both tools share one approval scope; the provider tells
    /// the approval path which of them is asking.
    func testOnlyACancellationIsMarkedAsOneForTheApprovalPath() async throws {
        let recorder = recorder()
        let provider = recorder.provider()
        let scheduled = try await provider.execute(.init(name: ScheduledTaskToolProvider.scheduleToolName, arguments: [
            "instructions": .string("Report"), "after_minutes": .int(30),
        ]), context: context)
        XCTAssertEqual(scheduled.kind, .succeeded)
        let cancelled = try await provider.execute(.init(name: ScheduledTaskToolProvider.cancelToolName, arguments: [
            "task_id": .string("3f2a9c1b"),
        ]), context: context)
        XCTAssertEqual(cancelled.kind, .succeeded, cancelled.payload)
        XCTAssertEqual(recorder.cancellingMarks, [false, true])
        XCTAssertFalse(ScheduledTaskApprovalScope.cancelling, "The mark does not outlive the request")
    }

    func testADeclinedUnreadableOrRefusedScheduleSavesNothing() async throws {
        let recorder = recorder()
        let call = AgentRuntime.ToolCall(name: "schedule_task", arguments: [
            "instructions": .string("Report"), "after_minutes": .int(30),
        ])
        recorder.approve = false
        let declined = try await recorder.provider().execute(call, context: context)
        XCTAssertEqual(declined.kind, .declined)
        XCTAssertEqual(recorder.approvals.count, 1)
        XCTAssertTrue(recorder.drafts.isEmpty)

        recorder.approve = true
        recorder.approvals.removeAll()
        let unreadable = try await recorder.provider().execute(.init(name: "schedule_task", arguments: [
            "instructions": .string("Report"), "at": .string("soon"),
        ]), context: context)
        XCTAssertEqual(unreadable.kind, .failed)
        XCTAssertTrue(unreadable.payload.contains("Could not read the time \"soon\""))
        XCTAssertTrue(unreadable.payload.contains("Current local time: 2026-09-13 14:55 (Asia/Manila)"))
        XCTAssertTrue(recorder.approvals.isEmpty)

        recorder.preflightError = ScheduledTaskError.temporaryChat
        let temporary = try await recorder.provider().execute(call, context: context)
        XCTAssertEqual(temporary.kind, .policyRejected)
        XCTAssertTrue(temporary.payload.contains("Temporary chats"))
        XCTAssertTrue(recorder.approvals.isEmpty)
        XCTAssertTrue(recorder.drafts.isEmpty)
    }

    func testListingAndCancellingUseThisChatsTaskIDs() async throws {
        let recorder = recorder()
        let provider = recorder.provider()
        let empty = try await provider.execute(.init(name: "list_scheduled_tasks"), context: context)
        XCTAssertTrue(empty.payload.contains("This chat has no scheduled tasks."))
        _ = try await provider.execute(.init(name: "schedule_task", arguments: [
            "instructions": .string("Nightly check"), "at": .string("23:00"), "repeat": .string("daily"),
        ]), context: context)
        let listed = try await provider.execute(.init(name: "list_scheduled_tasks"), context: context)
        XCTAssertTrue(listed.payload.contains(
            "- 3f2a9c1b “Nightly check”: next 2026-09-13 23:00 (in 8 h 5 min); repeat=daily; run_in=this_chat; last run: none"
        ))
        let missing = try await provider.execute(.init(name: "cancel_scheduled_task", arguments: [
            "task_id": .string("deadbeef"),
        ]), context: context)
        XCTAssertEqual(missing.kind, .failed)
        XCTAssertTrue(missing.payload.contains("list_scheduled_tasks"))
        XCTAssertTrue(recorder.cancelled.isEmpty)
        let cancelled = try await provider.execute(.init(name: "cancel_scheduled_task", arguments: [
            "task_id": .string("3F2A9C1B"),
        ]), context: context)
        XCTAssertEqual(cancelled.kind, .succeeded)
        XCTAssertEqual(recorder.cancelled, [ScheduleToolRecorder.taskID])
        XCTAssertTrue(cancelled.payload.contains("It will not run again."))
    }

    func testTheToolRuntimeRegistersTheScheduleTools() async throws {
        let runtime = try AgentRuntime.ToolRuntime(providers: [recorder().provider()])
        let names = await runtime.definitions.map(\.name)
        XCTAssertEqual(names, ScheduledTaskToolProvider.toolNames.sorted())
    }
}

@MainActor
final class ScheduledTaskFixtureControls {
    var now: Date
    var lane: ScheduledTaskCoordinator.Lane?
    var model: DiscoveredModel?
    var loadingError: Error?
    var loadingCalls = 0
    var duringLoading: (() -> Void)?
    var availableModels: [DiscoveredModel] = []
    /// Stands in for model routing: nil refuses a task's own model, as the
    /// scheduler's default does.
    var selectModelChoice: ((ChatModelChoice, ChatThread, QueuedTurn) throws -> Void)?
    var routeStamp: ((ChatThread) throws -> ChatModelRouteStamp?)?
    /// What the app's Compare start was handed; `comparisonAccepts` is its answer.
    var comparisonStarts: [UUID] = []
    var comparisonAccepts = true
    /// The folders Documents was prepared with, and what stands in for it.
    var documentsPreparations: [String] = []
    var prepareDocuments: ((ChatThread, QueuedTurn, ChatModelChoice) throws -> Void)?
    var needsOrdinaryPreparation = false
    var ordinaryPreparations = 0
    var lanes: [ScheduledTaskCoordinator.Lane] = []
    var pausedApprovals: [UUID] = []
    var pauseForApproval: ((ScheduledTaskCoordinator.Lane, ApprovalRequest) -> Bool)?

    init(now: Date) {
        self.now = now
    }
}

private struct ScheduledTaskFixtureRefusal: LocalizedError {
    var errorDescription: String? { "Fixture refused loading." }
}

/// SwiftData can retain SQLite handles beyond a test scope. The owned fixture
/// files stay until the external runner has joined the test host.
@MainActor
final class ScheduledTaskFixture {
    let directory: URL
    let storeURL: URL
    let store: ChatStore
    let thread: ChatThread
    let calendar: Calendar
    let controls: ScheduledTaskFixtureControls
    let coordinator: ScheduledTaskCoordinator

    init(validateComputerIdentity: @escaping @Sendable (ScheduledAppCodeIdentity) throws -> Void = {
        try $0.validateResolution()
    }) throws {
        directory = TestFixtureDirectory.root.appendingPathComponent(
            "ScheduledTasks-\(UUID().uuidString)", isDirectory: true
        )
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        storeURL = directory.appendingPathComponent("Chats.store")
        store = try ScheduledTaskFixture.openStore(at: storeURL)
        thread = try store.createThread(mode: .local)
        let calendar = ScheduledTaskTestClock.calendar()
        self.calendar = calendar
        let controls = ScheduledTaskFixtureControls(now: ScheduledTaskTestClock.now(calendar))
        self.controls = controls
        var environment = ScheduledTaskCoordinator.Environment(
            lane: { _ in controls.lane },
            model: { _ in controls.model },
            validateLoading: { _ in
                controls.loadingCalls += 1
                controls.duringLoading?()
                if let error = controls.loadingError { throw error }
            },
            modelForChoice: { choice in
                controls.availableModels.first {
                    $0.id == choice.modelIdentifier && $0.packageFormat == choice.format && $0.isLoadable
                }
            },
            selectModelChoice: { choice, chat, turn in
                guard let select = controls.selectModelChoice else { throw ScheduledTaskError.unavailableModel }
                try select(choice, chat, turn)
            },
            routeStamp: { chat in try controls.routeStamp?(chat) },
            validateComputerIdentity: validateComputerIdentity
        )
        environment.startComparison = { _, turn, _ in
            controls.comparisonStarts.append(turn.id)
            return controls.comparisonAccepts
        }
        environment.prepareDocuments = { chat, turn, choice, folder, _ in
            controls.documentsPreparations.append(folder.path)
            try controls.prepareDocuments?(chat, turn, choice)
        }
        environment.needsOrdinaryPreparation = { controls.needsOrdinaryPreparation }
        environment.prepareOrdinaryRun = { controls.ordinaryPreparations += 1 }
        environment.lanes = { controls.lanes }
        environment.pauseForApproval = { lane, request in
            controls.pausedApprovals.append(request.id)
            return controls.pauseForApproval?(lane, request) ?? false
        }
        coordinator = ScheduledTaskCoordinator(
            store: store,
            environment: environment,
            calendar: calendar,
            defaults: MemoryOnlyTestDefaults(),
            managesPower: false,
            clock: { controls.now }
        )
    }

    private static func openStore(at url: URL) throws -> ChatStore {
        try ChatStore(localStoreURL: url)
    }

    func at(_ day: Int, _ hour: Int, _ minute: Int, _ second: Int = 0) -> Date {
        ScheduledTaskTestClock.date(calendar, 2026, 9, day, hour, minute, second)
    }

    @discardableResult
    func schedule(
        _ instructions: String = "Write a code report to reports/today.md",
        at date: Date? = nil,
        recurrence: ScheduledTaskRecurrence = .once,
        destination: ScheduledTaskDestination = .thisChat,
        in chat: ChatThread? = nil,
        callID: UUID? = nil,
        modelChoice: ChatModelChoice? = nil
    ) async throws -> ScheduledTask {
        try await coordinator.create(
            .init(
                title: "Code report",
                instructions: instructions,
                firstRunAt: date ?? at(13, 17, 0),
                recurrence: recurrence,
                destination: destination,
                creationCallID: callID,
                modelChoiceData: try modelChoice.map { try JSONEncoder().encode($0) },
                modelDisplayName: modelChoice == nil ? nil : "Untrusted draft model name"
            ),
            origin: .user,
            in: chat ?? thread
        )
    }

    /// Reads the saved store through an independent container.
    func saved<Value>(_ read: (SwiftData.ModelContext) throws -> Value) throws -> Value {
        let container = try LocalChatStore.makeContainer(at: storeURL)
        return try withExtendedLifetime(container) { try read(SwiftData.ModelContext(container)) }
    }

    func syntheticModel(named name: String,
                        capabilities: ModelCapabilities = .init(toolCalling: .declared)) -> DiscoveredModel {
        DiscoveredModel(name: name, inspection: .init(
            canonicalURL: directory.appendingPathComponent(name.replacingOccurrences(of: " ", with: "-")),
            format: .mlxSafetensors, architecture: "qwen3_5", kind: .llm,
            capabilities: capabilities,
            weightLayout: .single("model.safetensors"), sizeBytes: 1,
            incompatibilities: [], preOpensThinking: false,
            directEntryCount: 1, isModelPackage: true
        ))
    }
}

@MainActor
final class ScheduledTaskCoordinatorTests: XCTestCase {
    override class func setUp() {
        super.setUp()
        TestProcessRegistry.shared.install()
    }

    func testP1CSchedulerConsumesTheSavedDocumentReceiptAfterItsSourceDisappears() async throws {
        let f = try ScheduledTaskFixture()
        try f.store.updateChatSettings(f.thread, operation: "prepare scheduled receipt fixture") {
            $0.agentInstructionsEnabled = false; $0.userMemoryEnabled = false; $0.projectMemoryEnabled = false; $0.thinkingEnabled = false
        }
        let document = f.directory.appendingPathComponent("input.txt")
        try Data("Scheduled frozen attachment fact.".utf8).write(to: document)
        let receipt = try await PreparedAttachmentInput.capture(images: [], videos: [], documents: [document])
        let task = try await f.schedule("Summarize the saved input.")
        f.controls.now = f.at(13, 17, 0, 1)
        await f.coordinator.materializeDueTasks(now: f.controls.now)
        let occurrence = try XCTUnwrap(task.latestRun)
        let turn = try XCTUnwrap(f.coordinator.pendingTurn(for: occurrence))
        turn.documentPaths = [document.path]; turn.attachmentReceiptData = try receipt.encoded()
        try f.thread.modelContext?.save()
        try FileManager.default.removeItem(at: document)
        let seen = OSAllocatedUnfairLock(initialState: [String]())
        let engine = LLMEngine(), model = f.syntheticModel(named: "Scheduled receipt model")
        engine._installLoadedMetadataForTesting(model, tokensPerSecond: 1, simulatesLoadedContainer: true)
        engine._installGGUFTestingRuntime { messages, _, _, _ in
            seen.withLock { $0 += messages.map(\.content) }
            return AsyncThrowingStream { continuation in continuation.yield(.chunk("Saved input summarized.")); continuation.finish() }
        }
        let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor())
        let controller = ChatController(persistence: f.store.persistence)
        f.controls.lane = .init(runtime: runtime, controller: controller); f.controls.model = model
        addTeardownBlock { await controller.stopAndWait(using: runtime); await engine.unload() }
        await f.coordinator.tick()
        XCTAssertNotNil(turn.admittedRunID, occurrence.detail ?? "Scheduler did not admit the receipt")
        _ = try await runtime.runSupervisor.waitForCurrentRun()
        let completed = await eventually { f.coordinator.synchronizeRuns(); return occurrence.status == .completed }
        XCTAssertTrue(completed, occurrence.detail ?? "Did not complete")
        XCTAssertTrue(seen.withLock { $0.contains { $0.contains("Scheduled frozen attachment fact.") } })
        XCTAssertFalse(FileManager.default.fileExists(atPath: document.path))
    }

    private func eventually(timeout: TimeInterval = 10, _ condition: () -> Bool) async -> Bool {
        let deadline = Date().addingTimeInterval(timeout)
        while !condition() {
            guard Date() < deadline else { return false }
            try? await Task.sleep(for: .milliseconds(20))
        }
        return true
    }

    func testCorruptDueScheduleRetriesWithoutSpinningAndRemainsCancellable() async throws {
        let f = try ScheduledTaskFixture()
        f.controls.now = Date()
        let task = try await f.schedule(at: f.controls.now.addingTimeInterval(2))
        task.missedRunPolicyStorage = "corrupt"
        f.controls.now = f.controls.now.addingTimeInterval(3)
        await f.coordinator.tick()
        XCTAssertNotNil(f.coordinator.lastError)
        XCTAssertEqual(f.coordinator.nextMonitorDeadline, f.controls.now.addingTimeInterval(60))
        let healthy = try await f.schedule(at: f.controls.now.addingTimeInterval(5))
        XCTAssertEqual(f.coordinator.nextMonitorDeadline, healthy.nextRunAt, "One corrupt overdue task must not delay healthy work")
        let monitor = Task { await f.coordinator.monitor() }
        await Task.yield()
        monitor.cancel()
        await monitor.value
    }

    func testMonitorDoesNotSpinWhenFailedRunCannotBeSaved() async throws {
        let f = try ScheduledTaskFixture()
        let task = try await f.schedule()
        try await f.coordinator.runNow(task)
        let run = try XCTUnwrap(task.latestRun)
        run.accessConfigurationData = Data("invalid access".utf8)
        try f.thread.modelContext?.save()
        f.controls.now = Date()
        let operation = "prepare fail scheduled task run"
        f.store.persistence.simulateSaveFailure(operation: operation, count: 20)
        let monitor = Task { await f.coordinator.monitor() }
        let attempted = await eventually { f.coordinator.lastError != nil }
        try await Task.sleep(for: .milliseconds(150))
        monitor.cancel()
        await monitor.value
        XCTAssertTrue(attempted)
        XCTAssertEqual(run.status, .queued, "A failed save must wait before retrying")
        XCTAssertEqual(f.controls.loadingCalls, 0)
        f.store.persistence.simulateSaveFailure(operation: operation, count: 0)
        await f.coordinator.tick()
        XCTAssertEqual(run.status, .failed)
        XCTAssertTrue(f.thread.sortedQueuedTurns.isEmpty)
    }

    func testSleepingMonitorRearmsForInsertedEarlierTaskAndFiresOnTime() async throws {
        let f = try ScheduledTaskFixture()
        let coordinator = ScheduledTaskCoordinator(store: f.store,
            environment: .init(lane: { _ in nil }, model: { _ in nil }),
            defaults: MemoryOnlyTestDefaults(), managesPower: false)
        _ = try await coordinator.create(.init(title: "Later", instructions: "Later",
            firstRunAt: Date().addingTimeInterval(60), recurrence: .once, destination: .thisChat), origin: .user, in: f.thread)
        let monitor = Task { await coordinator.monitor() }
        addTeardownBlock { monitor.cancel(); await monitor.value }
        try await Task.sleep(for: .milliseconds(50))
        let due = Date().addingTimeInterval(0.3)
        let earlier = try await coordinator.create(.init(title: "Earlier", instructions: "Earlier",
            firstRunAt: due, recurrence: .once, destination: .thisChat), origin: .user, in: f.thread)
        let fired = await eventually(timeout: 2) { !earlier.runs.isEmpty }
        monitor.cancel()
        await monitor.value
        XCTAssertTrue(fired)
        XCTAssertEqual(earlier.runs.count, 1)
        XCTAssertLessThan(Date().timeIntervalSince(due), 1, "Insertion must rearm the old 60-second deadline")
    }

    func testFailedScheduleDoesNotMoveAHealthyDeadlineAfterErrorWait() async throws {
        let f = try ScheduledTaskFixture()
        let coordinator = ScheduledTaskCoordinator(store: f.store,
            environment: .init(lane: { _ in nil }, model: { _ in nil }),
            defaults: MemoryOnlyTestDefaults(), managesPower: false)
        let corrupt = try await coordinator.create(.init(title: "Corrupt", instructions: "Corrupt",
            firstRunAt: Date().addingTimeInterval(2), recurrence: .once, destination: .thisChat), origin: .user, in: f.thread)
        corrupt.nextRunAt = Date().addingTimeInterval(-1)
        corrupt.missedRunPolicyStorage = "corrupt"
        let due = Date().addingTimeInterval(0.3)
        let healthy = try await coordinator.create(.init(title: "Healthy", instructions: "Healthy",
            firstRunAt: due, recurrence: .once, destination: .thisChat), origin: .user, in: f.thread)
        let monitor = Task { await coordinator.monitor() }
        let fired = await eventually(timeout: 2) { !healthy.runs.isEmpty }
        monitor.cancel()
        await monitor.value
        XCTAssertTrue(fired, "The error wait must not move an arrived healthy deadline to the next retry")
        XCTAssertEqual(healthy.runs.count, 1)
        XCTAssertNotNil(coordinator.lastError)
    }

    func testMonitorDeadlineIsAbsentWhenEmptyAndRearmsForDueAndPowerBoundary() async throws {
        let f = try ScheduledTaskFixture()
        XCTAssertNil(f.coordinator.nextMonitorDeadline)
        let due = f.controls.now.addingTimeInterval(2 * ScheduledTaskCoordinator.powerHorizon)
        let task = try await f.schedule(at: due)
        XCTAssertEqual(f.coordinator.nextMonitorDeadline, due.addingTimeInterval(-ScheduledTaskCoordinator.powerHorizon))
        f.controls.now = due.addingTimeInterval(-60)
        XCTAssertEqual(f.coordinator.nextMonitorDeadline, due)
        try f.coordinator.delete(task)
        XCTAssertNil(f.coordinator.nextMonitorDeadline)
    }

    func testTasksAreSavedWithTheirChatAndInvalidRequestsAreRefused() async throws {
        let f = try ScheduledTaskFixture()
        let task = try await f.schedule(recurrence: .daily)
        XCTAssertEqual(f.coordinator.tasks.map(\.id), [task.id])
        XCTAssertEqual(f.coordinator.activeTaskCount, 1)
        XCTAssertEqual(task.nextRunAt, f.at(13, 17, 0))
        XCTAssertEqual(task.state, .active)
        let saved = try f.saved { context in
            try context.fetch(FetchDescriptor<ScheduledTask>()).map { ($0.id, $0.thread?.id, $0.recurrence) }
        }
        XCTAssertEqual(saved.count, 1)
        XCTAssertEqual(saved.first?.0, task.id)
        XCTAssertEqual(saved.first?.1, f.thread.id)
        XCTAssertEqual(saved.first?.2, .daily)

        let temporary = try f.store.createThread(mode: .temporary)
        await XCTAssertThrowsErrorAsync(try await f.schedule(in: temporary)) {
            XCTAssertEqual($0 as? ScheduledTaskError, .temporaryChat)
        }
        await XCTAssertThrowsErrorAsync(try await f.schedule(at: f.at(13, 14, 50))) {
            XCTAssertEqual($0 as? ScheduledTaskError, .inThePast)
        }
        await XCTAssertThrowsErrorAsync(try await f.schedule("   ")) {
            XCTAssertEqual($0 as? ScheduledTaskError, .emptyInstructions)
        }
        let council = try f.store.createThread(mode: .local, intent: .council)
        await XCTAssertNoThrowAsync(try await f.schedule("Review the plan", in: council))
        let plain = try await f.schedule(String(repeating: "x", count: 3_000), in: council)
        XCTAssertEqual(try plain.executionMode(), .chat, "A Council chat does not choose the scheduled mode")
        XCTAssertEqual(f.coordinator.tasks.count, 3)
    }

    func testAReplayedToolCallReturnsTheTaskItAlreadyCreated() async throws {
        let f = try ScheduledTaskFixture()
        let callID = UUID()
        let first = try await f.schedule(callID: callID)
        let second = try await f.schedule(callID: callID)
        XCTAssertEqual(first.id, second.id)
        XCTAssertEqual(f.coordinator.tasks.count, 1)
    }

    func testExplicitTaskModelPersistsAndEachOccurrenceFreezesItsOwnChoice() async throws {
        let f = try ScheduledTaskFixture()
        let ownerModel = f.syntheticModel(named: "Owner model")
        let taskModel = f.syntheticModel(named: "Task model")
        let ownerChoice = try ChatModelChoice(model: ownerModel, use: .single)
        let taskChoice = try ChatModelChoice(model: taskModel, use: .single)
        try f.store.saveModelChoice(ownerChoice, for: f.thread, commit: {})
        f.controls.availableModels = [taskModel]
        let task = try await f.schedule(modelChoice: taskChoice)
        XCTAssertEqual(task.modelDisplayName, taskModel.name,
            "Persist the resolved catalog name rather than trusting the draft label")
        XCTAssertEqual(try ChatModelChoice.decode(task.modelChoiceData), taskChoice)
        XCTAssertEqual(try ChatModelChoice.decode(f.thread.modelChoiceData), ownerChoice)

        await f.coordinator.materializeDueTasks(now: f.at(13, 17, 0, 1))
        let run = try XCTUnwrap(task.latestRun)
        let turn = try XCTUnwrap(f.coordinator.pendingTurn(for: run))
        XCTAssertEqual(try ChatModelChoice.decode(run.modelChoiceData), taskChoice)
        XCTAssertEqual(turn.modelIdentifier, taskModel.id)
        XCTAssertEqual(turn.modelChoiceRevision, taskChoice.revision)
        XCTAssertTrue(turn.needsModelChoiceReview)
        XCTAssertEqual(try ChatModelChoice.decode(f.thread.modelChoiceData), ownerChoice,
            "Materialization must not switch the owner's model before safe routing")

        let session = try f.store.persistence.session(for: task.modelContext, operation: "change task fixture choice")
        try session.update(task) { $0.modelChoiceData = try JSONEncoder().encode(ownerChoice) }
        try session.save(operation: "change task fixture choice")
        XCTAssertEqual(try ChatModelChoice.decode(run.modelChoiceData), taskChoice)
        let persisted = try f.saved { context in
            let savedTask = try XCTUnwrap(context.fetch(FetchDescriptor<ScheduledTask>()).first)
            let savedRun = try XCTUnwrap(context.fetch(FetchDescriptor<ScheduledTaskRun>()).first)
            let savedTurn = try XCTUnwrap(context.fetch(FetchDescriptor<QueuedTurn>()).first)
            return (savedTask.modelChoiceData, savedRun.modelChoiceData,
                    savedTurn.modelIdentifier, savedTurn.modelChoiceRevision)
        }
        XCTAssertEqual(try ChatModelChoice.decode(persisted.0), ownerChoice)
        XCTAssertEqual(try ChatModelChoice.decode(persisted.1), taskChoice)
        XCTAssertEqual(persisted.2, taskModel.id)
        XCTAssertEqual(persisted.3, taskChoice.revision)
    }

    func testExplicitNewChatTaskUsesItsModelWithoutChangingOwnerChoice() async throws {
        let f = try ScheduledTaskFixture()
        let ownerModel = f.syntheticModel(named: "Owner model")
        let taskModel = f.syntheticModel(named: "Task model")
        let ownerChoice = try ChatModelChoice(model: ownerModel, use: .single)
        let taskChoice = try ChatModelChoice(model: taskModel, use: .single)
        try f.store.saveModelChoice(ownerChoice, for: f.thread, commit: {})
        f.controls.availableModels = [taskModel]
        let task = try await f.schedule(destination: .newChat, modelChoice: taskChoice)
        await f.coordinator.materializeDueTasks(now: f.at(13, 17, 0, 1))

        let run = try XCTUnwrap(task.latestRun)
        let target = try XCTUnwrap(f.coordinator.thread(id: run.targetThreadID))
        let turn = try XCTUnwrap(f.coordinator.pendingTurn(for: run))
        XCTAssertNotEqual(target.id, f.thread.id)
        XCTAssertEqual(try ChatModelChoice.decode(target.modelChoiceData), taskChoice)
        XCTAssertEqual(try ChatModelChoice.decode(run.modelChoiceData), taskChoice)
        XCTAssertEqual(try ChatModelChoice.decode(f.thread.modelChoiceData), ownerChoice)
        XCTAssertEqual(turn.modelIdentifier, taskModel.id)
        XCTAssertEqual(turn.modelChoiceRevision, taskChoice.revision)
        XCTAssertFalse(turn.needsModelChoiceReview)
        XCTAssertTrue(f.thread.sortedQueuedTurns.isEmpty)
    }

    func testExplicitUnavailableOrNonSingleModelCannotCreateATask() async throws {
        let f = try ScheduledTaskFixture()
        let model = f.syntheticModel(named: "Task model")
        await XCTAssertThrowsErrorAsync(try await f.schedule(modelChoice: ChatModelChoice(model: model, use: .single))) {
            XCTAssertEqual($0 as? ScheduledTaskError, .unavailableModel)
        }
        f.controls.availableModels = [model]
        await XCTAssertThrowsErrorAsync(try await f.schedule(modelChoice: ChatModelChoice(model: model, use: .concurrentText))) {
            XCTAssertEqual($0 as? ChatModelRoutingError, .invalidChoice)
        }
        XCTAssertTrue(f.coordinator.tasks.isEmpty)
        XCTAssertTrue(f.thread.sortedQueuedTurns.isEmpty)
    }

    func testPinnedTaskWaitsForMissingModelAndNeverUsesAnUnroutedLoadedModel() async throws {
        let f = try ScheduledTaskFixture()
        let selected = f.syntheticModel(named: "Pinned model")
        let other = f.syntheticModel(named: "Other loaded model")
        f.controls.availableModels = [selected]
        let choice = try ChatModelChoice(model: selected, use: .single)
        let task = try await f.schedule(modelChoice: choice)
        let engine = LLMEngine()
        let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor())
        let controller = ChatController(persistence: f.store.persistence)
        f.controls.lane = .init(runtime: runtime, controller: controller)
        f.controls.model = other
        engine._installLoadedMetadataForTesting(other, tokensPerSecond: 0, simulatesLoadedContainer: true)
        addTeardownBlock {
            await controller.stopAndWait(using: runtime)
            _ = try? await runtime.runSupervisor.cancelAndWait()
            await engine.unload()
        }

        f.controls.availableModels = []
        f.controls.now = f.at(13, 17, 0, 1)
        await f.coordinator.tick()
        let run = try XCTUnwrap(task.latestRun)
        let turn = try XCTUnwrap(f.coordinator.pendingTurn(for: run))
        XCTAssertEqual(run.status, .queued)
        XCTAssertTrue(run.detail?.contains(ScheduledTaskError.unavailableModel.localizedDescription) == true)
        XCTAssertFalse(controller.processNextQueuedTurn(in: f.thread, runtime: runtime, now: f.controls.now))
        XCTAssertNil(turn.admittedRunID)
        XCTAssertEqual(engine.loadedModel?.id, other.id)

        // Restoring the exact package is insufficient without its routing owner.
        f.controls.availableModels = [selected]
        f.controls.model = selected
        engine._installLoadedMetadataForTesting(selected, tokensPerSecond: 0, simulatesLoadedContainer: true)
        f.controls.now = f.at(13, 17, 0, 6)
        await f.coordinator.tick()
        XCTAssertFalse(controller.processNextQueuedTurn(in: f.thread, runtime: runtime, now: f.controls.now))
        XCTAssertEqual(run.status, .queued)
        XCTAssertNil(turn.admittedRunID)
        XCTAssertEqual(try ChatModelChoice.decode(run.modelChoiceData), choice)
        XCTAssertTrue(f.thread.messages.isEmpty)
        XCTAssertTrue(f.thread.runRecords.isEmpty)
        XCTAssertFalse(runtime.runSupervisor.hasActiveRun)
    }

    func testADueOneTimeTaskQueuesOneRequestInItsChatAndFinishes() async throws {
        let f = try ScheduledTaskFixture()
        let task = try await f.schedule()
        await f.coordinator.materializeDueTasks(now: f.at(13, 16, 59, 59))
        XCTAssertTrue(f.thread.sortedQueuedTurns.isEmpty)

        f.controls.now = f.at(13, 17, 0, 3)
        await f.coordinator.materializeDueTasks(now: f.controls.now)
        XCTAssertEqual(f.thread.sortedQueuedTurns.count, 1)
        let turn = try XCTUnwrap(f.thread.sortedQueuedTurns.first)
        XCTAssertEqual(turn.scheduledFor, f.at(13, 17, 0))
        XCTAssertTrue(turn.prompt.hasPrefix(
            "Scheduled task “Code report”, planned for 2026-09-13 17:00 (Asia/Manila), one time."
        ))
        XCTAssertTrue(turn.prompt.hasSuffix("Write a code report to reports/today.md"))
        let run = try XCTUnwrap(task.latestRun)
        XCTAssertEqual(run.status, .queued)
        XCTAssertEqual(run.targetThreadID, f.thread.id)
        XCTAssertEqual(run.queuedTurnID, turn.id)
        XCTAssertEqual(task.state, .finished)
        XCTAssertNil(task.nextRunAt)

        // A later pass cannot queue the same occurrence again.
        await f.coordinator.materializeDueTasks(now: f.at(13, 17, 1))
        XCTAssertEqual(f.thread.sortedQueuedTurns.count, 1)
        XCTAssertEqual(try f.saved { try $0.fetch(FetchDescriptor<QueuedTurn>()).count }, 1)
    }

    func testARepeatingTaskMovesToItsNextOccurrenceAndALateOneStillRunsOnce() async throws {
        let f = try ScheduledTaskFixture()
        let task = try await f.schedule(recurrence: .daily)
        await f.coordinator.materializeDueTasks(now: f.at(13, 21, 0))
        XCTAssertEqual(task.state, .active)
        XCTAssertEqual(task.nextRunAt, f.at(14, 17, 0))
        XCTAssertEqual(task.lastRunAt, f.at(13, 17, 0))
        XCTAssertEqual(f.thread.sortedQueuedTurns.count, 1)
        XCTAssertEqual(task.sortedRuns.map(\.status), [.queued])
    }

    func testAnExplicitSkipPolicyMarksLateOnceAndRepeatsMissedWithoutBackfill() async throws {
        let f = try ScheduledTaskFixture()
        let once = try await f.schedule()
        let daily = try await f.schedule(recurrence: .daily)
        once.missedRunPolicyStorage = "skip"; daily.missedRunPolicyStorage = "skip"
        try f.store.saveLocalChanges()
        f.controls.now = f.at(14, 0, 30)
        await f.coordinator.materializeDueTasks(now: f.controls.now)
        XCTAssertTrue(f.thread.sortedQueuedTurns.isEmpty)
        XCTAssertEqual(once.state, .missed)
        XCTAssertNil(once.nextRunAt)
        XCTAssertEqual(once.latestRun?.status, .missed)
        XCTAssertEqual(daily.state, .active)
        XCTAssertEqual(daily.latestRun?.status, .missed)
        XCTAssertEqual(daily.nextRunAt, f.at(14, 17, 0))
    }

    func testBuild293OwnedLoadDelayDoesNotSkipAnotherDueTaskAndWakeUsesTheChosenPolicy() async throws {
        weak var releasedFixture: ScheduledTaskFixture?
        func exerciseLoadDelay() async throws {
            let f = try ScheduledTaskFixture()
            releasedFixture = f
            let engine = LLMEngine(), runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor())
            let controller = ChatController(persistence: f.store.persistence)
            f.controls.lane = .init(runtime: runtime, controller: controller)
            f.controls.model = f.syntheticModel(named: "Load seam")
            f.controls.loadingError = ScheduledTaskFixtureRefusal()
            _ = try await f.schedule(at: f.at(13,17,0))
            let delayed = try await f.schedule(at: f.at(13,17,1)); delayed.missedRunPolicyStorage = "skip"
            f.controls.duringLoading = { [weak f] in
                guard let f else { return }
                f.controls.now = f.at(13,17,3)
            }
            f.controls.now = f.at(13,17,0,1)
            await f.coordinator.tick()
            await f.coordinator.materializeDueTasks(now: f.controls.now)
            XCTAssertEqual(delayed.latestRun?.status, .queued, "Owned preparation time is not system sleep")
            XCTAssertEqual(delayed.runs.count, 1)
            await f.coordinator.materializeDueTasks(now: f.at(13,17,4)); XCTAssertEqual(delayed.runs.count, 1)
            let woke = try await f.schedule(at: f.at(13,17,5)); woke.missedRunPolicyStorage = "skip"
            f.coordinator.noteWake(at: f.at(13,17,6))
            await f.coordinator.materializeDueTasks(now: f.at(13,17,6))
            XCTAssertEqual(woke.latestRun?.status, .missed)
            await controller.stopAndWait(using: runtime); await engine.unload()
        }
        try await exerciseLoadDelay()
        XCTAssertNil(releasedFixture, "The loading callback must release its fixture, store, runtime and engine")
    }

    func testAnOccurrenceWhileThePreviousRunIsUnfinishedIsSkipped() async throws {
        let f = try ScheduledTaskFixture()
        let task = try await f.schedule(recurrence: .hourly)
        await f.coordinator.materializeDueTasks(now: f.at(13, 17, 0, 1))
        await f.coordinator.materializeDueTasks(now: f.at(13, 18, 0, 1))
        XCTAssertEqual(f.thread.sortedQueuedTurns.count, 1)
        XCTAssertEqual(task.sortedRuns.map(\.status), [.skipped, .queued])
        XCTAssertEqual(task.sortedRuns.first?.detail, "Skipped: the previous run had not finished.")
        XCTAssertEqual(task.nextRunAt, f.at(13, 19, 0))
        await XCTAssertThrowsErrorAsync(try await f.coordinator.runNow(task)) {
            XCTAssertEqual($0 as? ScheduledTaskError, .alreadyRunning)
        }
    }

    func testANewChatRunGetsTheOwnerChatsFolderAccessAndSettings() async throws {
        let f = try ScheduledTaskFixture()
        let project = f.directory.appendingPathComponent("Project", isDirectory: true)
        try FileManager.default.createDirectory(at: project, withIntermediateDirectories: true)
        try f.store.authorizeProjectRoot(
            WorkspaceRootValidator.validatedSelectedDirectory(project), for: f.thread,
            projectAccessMode: .allowFileEdits, workspaceAccessMode: .fullAccessInFolder
        )
        try f.store.updateChatSettings(f.thread, operation: "prepare fixture settings") {
            $0.systemPrompt = "Answer in Russian."
            $0.thinkingEnabled = false
        }
        let task = try await f.schedule(destination: .newChat)
        await f.coordinator.materializeDueTasks(now: f.at(13, 17, 0, 2))

        let run = try XCTUnwrap(task.latestRun)
        XCTAssertEqual(run.status, .queued)
        let chat = try XCTUnwrap(f.store.threads.first { $0.id == run.targetThreadID })
        XCTAssertNotEqual(chat.id, f.thread.id)
        XCTAssertTrue(f.thread.sortedQueuedTurns.isEmpty)
        XCTAssertEqual(chat.sortedQueuedTurns.count, 1)
        XCTAssertEqual(chat.sortedQueuedTurns.first?.id, run.queuedTurnID)
        XCTAssertTrue(chat.title.hasPrefix("Code report · "))
        XCTAssertEqual(chat.projectPath, f.thread.projectPath)
        XCTAssertNotNil(chat.projectBookmarkData)
        XCTAssertTrue(chat.agentMode)
        XCTAssertEqual(ProjectAccessPolicy.intent(for: chat), .allowFileEdits)
        XCTAssertEqual(chat.workspaceAccessMode, .fullAccessInFolder)
        XCTAssertEqual(chat.systemPrompt, "Answer in Russian.")
        XCTAssertFalse(chat.thinkingEnabled)
        XCTAssertFalse(chat.isPinned)
        XCTAssertTrue(chat.scheduledTasks.isEmpty)
        XCTAssertEqual(task.state, .finished)
    }

    func testRunHistoryFollowsTheQueuedRequestAndTheChatRun() async throws {
        let f = try ScheduledTaskFixture()
        let task = try await f.schedule()
        await f.coordinator.materializeDueTasks(now: f.at(13, 17, 0, 1))
        let run = try XCTUnwrap(task.latestRun)
        let turn = try XCTUnwrap(f.thread.sortedQueuedTurns.first)

        let context = try XCTUnwrap(f.thread.modelContext)
        let record = AgentRunRecord(kind: "agent", goal: turn.prompt, status: .running)
        context.insert(record)
        record.thread = f.thread
        turn.admittedRunID = record.id
        try context.save()
        f.coordinator.synchronizeRuns()
        XCTAssertEqual(run.status, .running)
        XCTAssertEqual(run.agentRunID, record.id)

        record.status = .waitingForApproval
        f.coordinator.synchronizeRuns()
        XCTAssertEqual(run.status, .waitingForApproval)
        XCTAssertEqual(run.detail, "Waiting for approval in its chat.")

        record.status = .completed
        f.coordinator.synchronizeRuns()
        XCTAssertEqual(run.status, .completed)
        XCTAssertNotNil(run.finishedAt)
        XCTAssertEqual(
            try f.saved { try $0.fetch(FetchDescriptor<ScheduledTaskRun>()).map(\.statusStorage) },
            ["completed"]
        )
    }

    func testARequestRemovedFromTheQueueCancelsItsRun() async throws {
        let f = try ScheduledTaskFixture()
        let task = try await f.schedule()
        await f.coordinator.materializeDueTasks(now: f.at(13, 17, 0, 1))
        try f.store.removeQueuedTurn(try XCTUnwrap(f.thread.sortedQueuedTurns.first))
        f.coordinator.synchronizeRuns()
        XCTAssertEqual(task.latestRun?.status, .cancelled)
        XCTAssertEqual(task.latestRun?.detail, "Removed from the chat's queue before it started.")
    }

    func testDeletingATaskTakesItsUnstartedRequestAndDeletingTheChatTakesItsTasks() async throws {
        let f = try ScheduledTaskFixture()
        let task = try await f.schedule()
        await f.coordinator.materializeDueTasks(now: f.at(13, 17, 0, 1))
        XCTAssertEqual(f.thread.sortedQueuedTurns.count, 1)
        try f.coordinator.delete(task)
        XCTAssertTrue(f.thread.sortedQueuedTurns.isEmpty)
        XCTAssertTrue(f.coordinator.tasks.isEmpty)
        XCTAssertEqual(try f.saved { try $0.fetch(FetchDescriptor<ScheduledTaskRun>()).count }, 0)

        try await f.schedule(at: f.at(14, 9, 0), recurrence: .weekdays)
        XCTAssertEqual(f.coordinator.tasks.count, 1)
        try f.store.delete([f.thread])
        XCTAssertTrue(f.coordinator.tasks.isEmpty)
        XCTAssertEqual(try f.saved { try $0.fetch(FetchDescriptor<ScheduledTask>()).count }, 0)
    }

    func testArchivedChatTasksNeitherShowNorRunUntilRestore() async throws {
        let f = try ScheduledTaskFixture()
        let task = try await f.schedule(at: f.at(14, 9, 0), recurrence: .weekdays)
        try f.store.archive([f.thread])
        XCTAssertTrue(f.coordinator.tasks.isEmpty)
        await f.coordinator.materializeDueTasks(now: f.at(14, 9, 0, 1))
        XCTAssertTrue(f.thread.sortedQueuedTurns.isEmpty)
        await XCTAssertThrowsErrorAsync(try await f.coordinator.startOccurrence(
            task, scheduledFor: f.at(14, 9, 0), now: f.at(14, 9, 0, 1), advancesSchedule: false
        ))
        XCTAssertTrue(task.sortedRuns.isEmpty)

        try f.store.restore([f.thread])
        XCTAssertEqual(f.coordinator.tasks.map(\.id), [task.id])
        XCTAssertEqual(task.state, .active)
    }

    func testPausedTasksWaitAndResumeWithoutReplayingPassedOccurrences() async throws {
        let f = try ScheduledTaskFixture()
        let task = try await f.schedule(recurrence: .daily)
        try f.coordinator.setPaused(true, task: task)
        XCTAssertEqual(task.state, .paused)
        XCTAssertEqual(f.coordinator.activeTaskCount, 0)
        f.controls.now = f.at(15, 18, 0)
        await f.coordinator.materializeDueTasks(now: f.controls.now)
        XCTAssertTrue(task.sortedRuns.isEmpty)
        try f.coordinator.setPaused(false, task: task)
        XCTAssertEqual(task.state, .active)
        XCTAssertEqual(task.nextRunAt, f.at(16, 17, 0))
    }

    func testTheToolServiceSeesOnlyItsOwnChatsTasks() async throws {
        let f = try ScheduledTaskFixture()
        let other = try f.store.createThread(mode: .local)
        let foreign = try await f.schedule(in: other)
        let service = try f.coordinator.toolService(for: f.thread)
        // The tool saves only what its preflight validated for the approval.
        let draft = ScheduledTaskDraft(
            title: "", instructions: "Read reports/today.md and continue",
            firstRunAt: f.at(13, 19, 0), recurrence: .once, destination: .thisChat, creationCallID: UUID()
        )
        try await service.preflight(draft)
        let receipt = try await service.schedule(draft)
        XCTAssertEqual(receipt.title, "Read reports/today.md and continue")
        XCTAssertEqual(try service.list().map(\.id), [receipt.id])
        XCTAssertEqual(f.coordinator.tasks(ownedBy: f.thread).first?.origin, .agent)
        XCTAssertThrowsError(try service.find(foreign.shortIdentifier)) {
            XCTAssertEqual($0 as? ScheduledTaskError, .notFound(foreign.shortIdentifier))
        }
        XCTAssertEqual(try service.find(receipt.shortIdentifier.uppercased()).id, receipt.id)
        try service.cancel(receipt.id)
        XCTAssertTrue(try service.list().isEmpty)
        XCTAssertEqual(f.coordinator.tasks.map(\.id), [foreign.id])
        let temporary = try f.store.createThread(mode: .temporary)
        XCTAssertThrowsError(try f.coordinator.toolService(for: temporary)) {
            XCTAssertEqual($0 as? ScheduledTaskError, .temporaryChat)
        }
    }

    func testAScheduledRequestRunsThroughTheChatQueueAndCompletes() async throws {
        let f = try ScheduledTaskFixture()
        try f.store.updateChatSettings(f.thread, operation: "prepare fixture settings") {
            $0.agentInstructionsEnabled = false
            $0.userMemoryEnabled = false
            $0.projectMemoryEnabled = false
            $0.thinkingEnabled = false
        }
        let engine = LLMEngine()
        let model = f.syntheticModel(named: "Scheduled fixture")
        engine._installLoadedMetadataForTesting(model, tokensPerSecond: 1, simulatesLoadedContainer: true)
        engine._installGGUFTestingRuntime { _, _, _, _ in
            AsyncThrowingStream { continuation in
                continuation.yield(.chunk("Report written."))
                continuation.finish()
            }
        }
        let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor())
        let controller = ChatController(persistence: f.store.persistence)
        f.controls.lane = .init(runtime: runtime, controller: controller)
        f.controls.model = model
        addTeardownBlock {
            await controller.stopAndWait(using: runtime)
            _ = try? await runtime.runSupervisor.cancelAndWait()
            await engine.unload()
        }

        let task = try await f.schedule("Say that the report is written.")
        f.controls.now = f.at(13, 17, 0, 1)
        await f.coordinator.tick()
        let run = try XCTUnwrap(task.latestRun)
        XCTAssertNotEqual(run.status, .queued, run.detail ?? "")
        _ = try await runtime.runSupervisor.waitForCurrentRun()
        let completed = await eventually {
            f.coordinator.synchronizeRuns()
            return run.status == .completed
        }
        XCTAssertTrue(completed, "\(run.status) \(run.detail ?? "")")
        XCTAssertNotNil(run.agentRunID)
        XCTAssertTrue(f.thread.sortedQueuedTurns.isEmpty)
        XCTAssertTrue(f.thread.sortedMessages.contains { !$0.isUser && $0.content.contains("Report written.") })
        XCTAssertTrue(f.thread.sortedMessages.first(where: \.isUser)?.content.contains("Scheduled task “Code report”") == true)
        XCTAssertNotNil(run.executionDate); XCTAssertTrue(f.thread.sortedMessages.first(where: \.isUser)?.content.hasPrefix("Execution local date/time:") == true)
    }

    func testOnlyARequestWrittenByAScheduleIsTreatedAsUnattended() async throws {
        let f = try ScheduledTaskFixture()
        let task = try await f.schedule("Say that the report is written.")
        f.controls.now = f.at(13, 17, 0, 1)
        await f.coordinator.tick()
        let run = try XCTUnwrap(task.latestRun)
        let scheduledTurn = try XCTUnwrap(f.coordinator.pendingTurn(for: run))
        XCTAssertTrue(ScheduledRequestPolicy.isScheduled(scheduledTurn))

        let typed = QueuedTurn(prompt: "A request the owner queued by hand")
        let context = try XCTUnwrap(f.thread.modelContext)
        context.insert(typed)
        typed.thread = f.thread
        XCTAssertFalse(ScheduledRequestPolicy.isScheduled(typed))
    }

    func testAModelThatCannotStartIsRetriedThenTheRunFailsAndLeavesTheQueue() async throws {
        let f = try ScheduledTaskFixture()
        let engine = LLMEngine()
        let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor())
        let controller = ChatController(persistence: f.store.persistence)
        f.controls.lane = .init(runtime: runtime, controller: controller)
        f.controls.model = f.syntheticModel(named: "Unloaded fixture")
        f.controls.loadingError = ScheduledTaskFixtureRefusal()
        let task = try await f.schedule()

        f.controls.now = f.at(13, 17, 0, 1)
        await f.coordinator.tick()
        let run = try XCTUnwrap(task.latestRun)
        XCTAssertEqual(run.status, .queued)
        XCTAssertEqual(run.detail, "Could not start. Fixture refused loading. Retrying in 1 min.")

        f.controls.now = f.at(13, 17, 0, 30)
        await f.coordinator.tick()
        XCTAssertEqual(run.detail, "Could not start. Fixture refused loading. Retrying in 1 min.")

        f.controls.now = f.at(13, 17, 1, 2)
        await f.coordinator.tick()
        XCTAssertEqual(run.detail, "Could not start. Fixture refused loading. Retrying in 2 min.")

        f.controls.now = f.at(13, 17, 3, 3)
        await f.coordinator.tick()
        XCTAssertEqual(run.status, .failed)
        XCTAssertEqual(run.detail, "Could not start after 3 attempts. Fixture refused loading.")
        XCTAssertTrue(f.thread.sortedQueuedTurns.isEmpty)
        XCTAssertFalse(engine.isModelLoaded)
    }

    func testThePowerAssertionIsHeldOnlyWhileAsked() {
        let power = ScheduledTaskPowerAssertion()
        power.update(active: true, keepSystemAwake: false)
        XCTAssertTrue(power.isHolding)
        power.update(active: true, keepSystemAwake: true)
        XCTAssertTrue(power.isHolding)
        power.update(active: false, keepSystemAwake: true)
        XCTAssertFalse(power.isHolding)
    }
}

final class ScheduledTaskContractReviewTests: XCTestCase {
    private func contract() throws -> AgentTaskContract {
        try .init(requiredFileContents: [.init(path: "Sources/Greeting.swift", expectedText: "  return \"Hello\"\n")],
            goalPolicy: .defaultPolicy)
    }

    func testReviewedEnvelopePreservesGoalAndExactFileText() throws {
        let contract = try contract()
        let data = try ScheduledTaskContractReview.encode(contract, instructions: "  Update the greeting.\n")
        XCTAssertEqual(try ScheduledTaskContractReview.decode(data, instructions: "Update the greeting."), contract)
        XCTAssertNil(try ScheduledTaskContractReview.decode(nil, instructions: "Legacy task"))
    }

    func testChangedInstructionsRequireNewReview() throws {
        let data = try ScheduledTaskContractReview.encode(contract(), instructions: "Update the greeting.")
        XCTAssertThrowsError(try ScheduledTaskContractReview.decode(data, instructions: "Delete the greeting.")) {
            XCTAssertEqual($0 as? ScheduledTaskError, .reviewedInstructionsChanged)
        }
    }

    func testMalformedOversizedAndUnknownVersionEnvelopesFailClosed() throws {
        let data = try ScheduledTaskContractReview.encode(contract(), instructions: "Check greeting")
        var value = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        value["schemaVersion"] = 2
        for invalid in [Data("{".utf8), Data(repeating: 0, count: ScheduledTaskContractReview.maximumEncodedBytes + 1),
                        try JSONSerialization.data(withJSONObject: value)] {
            XCTAssertThrowsError(try ScheduledTaskContractReview.decode(invalid, instructions: "Check greeting")) {
                XCTAssertEqual($0 as? ScheduledTaskError, .invalidReviewedContract)
            }
        }
    }
}

@MainActor
final class ScheduledTaskGoalContractTests: XCTestCase {
    private final class Permissions: ComputerPermissionProviding {
        func currentState() -> ComputerPermissionState { .init(screenCapture: true, accessibility: true) }
        func requestScreenCapture() -> Bool { true }
        func requestAccessibility() -> Bool { true }
    }

    private func fixture() throws -> ScheduledTaskFixture {
        let f = try ScheduledTaskFixture()
        let project = f.directory.appendingPathComponent("GoalProject", isDirectory: true)
        try FileManager.default.createDirectory(at: project, withIntermediateDirectories: true)
        try f.store.authorizeProjectRoot(WorkspaceRootValidator.validatedSelectedDirectory(project), for: f.thread,
            projectAccessMode: .allowFileEdits, workspaceAccessMode: .fullAccessInFolder)
        return f
    }

    private func draft(_ f: ScheduledTaskFixture, destination: ScheduledTaskDestination = .thisChat) throws -> ScheduledTaskDraft {
        let instructions = "Update Sources/Greeting.swift and verify the greeting."
        let contract = try AgentTaskContract(requiredFileContents: [
            .init(path: "Sources/Greeting.swift", expectedText: "  return \"Hello\"\n")
        ], goalPolicy: .defaultPolicy)
        return .init(title: "Greeting Goal", instructions: instructions, firstRunAt: f.at(13, 17, 0),
            recurrence: .daily, destination: destination, creationCallID: nil,
            reviewedContractData: try ScheduledTaskContractReview.encode(contract, instructions: instructions))
    }

    func testSavedGoalContractIsFrozenIntoOccurrenceAndQueue() async throws {
        let f = try fixture()
        let draft = try draft(f)
        let task = try await f.coordinator.create(draft, origin: .user, in: f.thread)
        XCTAssertEqual(try f.saved { try $0.fetch(FetchDescriptor<ScheduledTask>()).first?.reviewedContractData },
            draft.reviewedContractData)
        await f.coordinator.materializeDueTasks(now: f.at(13, 17, 0, 1))
        let turn = try XCTUnwrap(f.thread.sortedQueuedTurns.first)
        let run = try XCTUnwrap(task.latestRun)
        let encoded = try XCTUnwrap(turn.reviewedTaskContractData)
        let contract = try JSONDecoder().decode(AgentTaskContract.self, from: encoded)
        XCTAssertEqual(contract, try ScheduledTaskContractReview.decode(draft.reviewedContractData, instructions: draft.instructions))
        XCTAssertEqual(run.reviewedTaskContractData, encoded)
        XCTAssertEqual(try f.saved { try $0.fetch(FetchDescriptor<ScheduledTaskRun>()).first?.reviewedTaskContractData }, encoded)
        task.reviewedContractData = nil
        task.instructions = "A later schedule change"
        try f.thread.modelContext?.save()
        XCTAssertEqual(turn.reviewedTaskContractData, encoded)
        XCTAssertEqual(run.reviewedTaskContractData, encoded)
    }

    func testNewChatOccurrenceReceivesTheReviewedContract() async throws {
        let f = try fixture()
        let draft = try draft(f, destination: .newChat)
        let task = try await f.coordinator.create(draft, origin: .user, in: f.thread)
        await f.coordinator.materializeDueTasks(now: f.at(13, 17, 0, 1))
        let run = try XCTUnwrap(task.latestRun)
        let destination = try XCTUnwrap(f.coordinator.thread(id: run.targetThreadID))
        XCTAssertNotEqual(destination.id, f.thread.id)
        XCTAssertTrue(destination.agentMode)
        XCTAssertNotNil(destination.sortedQueuedTurns.first?.reviewedTaskContractData)
        XCTAssertEqual(destination.sortedQueuedTurns.first?.reviewedTaskContractData, run.reviewedTaskContractData)
    }

    func testInvalidOrChangedSavedReviewFailsBeforeCreatingNewChatOrQueue() async throws {
        for corrupt in [false, true] {
            let f = try fixture()
            let task = try await f.coordinator.create(draft(f, destination: .newChat), origin: .user, in: f.thread)
            if corrupt { task.reviewedContractData = Data("{}".utf8) }
            else { task.instructions = "Different instructions after review" }
            try f.thread.modelContext?.save()
            let chats = f.store.threads.count
            await f.coordinator.materializeDueTasks(now: f.at(13, 17, 0, 1))
            XCTAssertEqual(task.latestRun?.status, .failed)
            XCTAssertEqual(f.store.threads.count, chats)
            XCTAssertTrue(f.thread.sortedQueuedTurns.isEmpty)
        }
    }

    func testReviewedAgentScheduleRetainsItsExplicitModeDespiteOwnerChatAndRAMChanges() async throws {
        let f = try fixture()
        let task = try await f.coordinator.create(draft(f), origin: .user, in: f.thread)
        try f.store.updateChatSettings(f.thread, operation: "change fixture mode") {
            $0.agentMode = false; $0.councilEnabled = true
        }
        await f.coordinator.materializeDueTasks(now: f.at(13,17,0,1))
        let run = try XCTUnwrap(task.latestRun)
        XCTAssertEqual(run.status, .queued); XCTAssertEqual(try run.executionMode(), .agent)
        XCTAssertNotNil(f.coordinator.pendingTurn(for: run)?.reviewedTaskContractData)
        var chatDraft = try draft(f); chatDraft.mode = .chat
        await XCTAssertThrowsErrorAsync(try await f.coordinator.validated(chatDraft, in: f.thread)) {
            XCTAssertEqual($0 as? ScheduledTaskError, .reviewedContractUnavailable)
        }
        var computerDraft = try draft(f)
        computerDraft.mode = .computer; computerDraft.allowsSafariAccessDraft = true
        await XCTAssertThrowsErrorAsync(try await f.coordinator.validated(computerDraft, in: f.thread)) {
            XCTAssertEqual($0 as? ScheduledTaskError, .reviewedContractUnavailable,
                "Reviewed project requirements cannot authorize a Computer task")
        }
        let choice = ComputerAppChoice(bundleIdentifier: "fixture.goal.app", applicationName: "Fixture")
        let apps = ComputerAppCoordinator(permissions: Permissions(), appCatalog: { [choice] })
        let engine = LLMEngine()
        let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor(), computerApps: apps)
        f.controls.lane = .init(runtime: runtime, controller: ChatController(persistence: f.store.persistence))
        try apps.allow(choice, for: f.thread.runtimeDescriptor)
        XCTAssertTrue(f.coordinator.canReviewRequirements(in: f.thread, configuration: try ScheduledTaskAccessConfiguration.decode(task.accessConfigurationData)))
        XCTAssertNotNil(apps.access(for: f.thread.runtimeDescriptor))
        XCTAssertEqual(try ScheduledRequestPolicy.resolveExecution(try XCTUnwrap(f.coordinator.pendingTurn(for: run)), runtime: runtime, requireApplied: false)?.mode, .agent)
        let original = try XCTUnwrap(ScheduledTaskAccessConfiguration.decode(task.accessConfigurationData))
        f.controls.model = f.syntheticModel(named: "Reviewed Agent boundary")
        f.controls.loadingError = ScheduledTaskFixtureRefusal()
        await f.coordinator.startQueuedRuns(now: f.at(13,17,0,2))
        XCTAssertEqual(f.controls.loadingCalls, 1, "The actual admission boundary applied the frozen mode before loading")
        XCTAssertTrue(f.thread.agentMode); XCTAssertFalse(f.thread.councilEnabled)
        XCTAssertEqual(f.thread.projectPath, original.projectPath)
        let execution = try XCTUnwrap(ScheduledRequestPolicy.resolveExecution(try XCTUnwrap(f.coordinator.pendingTurn(for: run)), runtime: runtime))
        let settings = ChatRunSettings(thread: f.thread, computerAppAccess: execution.access, scheduledMode: execution.mode)
        XCTAssertTrue(settings.agentMode); XCTAssertNil(settings.councilConfiguration); XCTAssertNil(settings.computerAppAccess)
        XCTAssertNotNil(f.coordinator.pendingTurn(for: run)?.reviewedTaskContractData)
        XCTAssertNotNil(apps.access(for: f.thread.runtimeDescriptor), "The ordinary grant stays separate from the Agent's scope")
    }

    func testAgentOriginCannotInjectOwnerReviewedContract() async throws {
        let f = try fixture()
        await XCTAssertThrowsErrorAsync(try await f.coordinator.create(draft(f), origin: .agent, in: f.thread)) {
            XCTAssertEqual($0 as? ScheduledTaskError, .reviewedContractUnavailable)
        }
        XCTAssertTrue(f.thread.scheduledTasks.isEmpty)
    }

    func testModifiedQueuedContractFailsBeforeModelPreparation() async throws {
        let f = try fixture()
        let task = try await f.coordinator.create(draft(f), origin: .user, in: f.thread)
        await f.coordinator.materializeDueTasks(now: f.at(13, 17, 0, 1))
        let turn = try XCTUnwrap(f.thread.sortedQueuedTurns.first)
        turn.reviewedTaskContractData = nil
        try f.thread.modelContext?.save()
        await f.coordinator.startQueuedRuns(now: f.at(13, 17, 0, 2))
        XCTAssertEqual(task.latestRun?.status, .failed)
        XCTAssertTrue(f.thread.sortedQueuedTurns.isEmpty)
        XCTAssertNil(f.controls.lane)
    }

    func testLegacyScheduleRetainsNilContract() async throws {
        let f = try ScheduledTaskFixture()
        let task = try await f.schedule()
        XCTAssertNil(task.reviewedContractData)
        await f.coordinator.materializeDueTasks(now: f.at(13, 17, 0, 1))
        XCTAssertNil(task.latestRun?.reviewedTaskContractData)
        XCTAssertNil(f.thread.sortedQueuedTurns.first?.reviewedTaskContractData)
        XCTAssertEqual(task.latestRun?.status, .queued)
    }

    func testCommonQueueAdmissionRejectsErasedOrReplacedScheduledContract() async throws {
        let f = try fixture()
        let task = try await f.coordinator.create(draft(f), origin: .user, in: f.thread)
        await f.coordinator.materializeDueTasks(now: f.at(13, 17, 0, 1))
        let turn = try XCTUnwrap(f.thread.sortedQueuedTurns.first)
        try ScheduledRequestPolicy.validateReviewedContract(turn)
        let replacement = try JSONEncoder().encode(AgentTaskContract())
        for changed in [nil, replacement] as [Data?] {
            turn.reviewedTaskContractData = changed
            XCTAssertThrowsError(try ScheduledRequestPolicy.validateReviewedContract(turn)) {
                XCTAssertEqual($0 as? ScheduledTaskError, .invalidReviewedContract)
            }
            XCTAssertNil(turn.admittedRunID)
        }
        let run = try XCTUnwrap(task.latestRun)
        turn.reviewedTaskContractData = run.reviewedTaskContractData
        run.targetThreadID = UUID()
        XCTAssertThrowsError(try ScheduledRequestPolicy.validateReviewedContract(turn))
    }

    func testCommonQueueAdmissionRefusesMalformedSnapshotAndKeepsLegacyAndOrdinaryInput() async throws {
        let f = try ScheduledTaskFixture()
        let task = try await f.schedule()
        await f.coordinator.materializeDueTasks(now: f.at(13, 17, 0, 1))
        let turn = try XCTUnwrap(f.thread.sortedQueuedTurns.first)
        let run = try XCTUnwrap(task.latestRun)
        try ScheduledRequestPolicy.validateReviewedContract(turn)
        for invalid in [Data("{".utf8), Data(repeating: 0, count: ScheduledTaskContractReview.maximumEncodedBytes + 1)] {
            turn.reviewedTaskContractData = invalid
            run.reviewedTaskContractData = invalid
            XCTAssertThrowsError(try ScheduledRequestPolicy.validateReviewedContract(turn)) {
                XCTAssertEqual($0 as? ScheduledTaskError, .invalidReviewedContract)
            }
        }
        let context = try XCTUnwrap(f.thread.modelContext)
        let ordinary = QueuedTurn(prompt: "Ordinary follow-up")
        context.insert(ordinary)
        ordinary.thread = f.thread
        ordinary.reviewedTaskContractData = try JSONEncoder().encode(AgentTaskContract())
        XCTAssertNoThrow(try ScheduledRequestPolicy.validateReviewedContract(ordinary))
    }
}

/// OPT-IN. Opens a disposable copy of a store written by an earlier build and
/// schedules one task in it. It refuses the owner's live store path.
@MainActor
final class ScheduledTaskStoreMigrationTests: XCTestCase {
    func testAnEarlierStoreCopyOpensAndAcceptsScheduledTasks() async throws {
        let raw = ProcessInfo.processInfo.environment["LLMINI_SCHEDULED_TASK_MIGRATION_STORE"] ?? ""
        guard !raw.isEmpty else {
            throw XCTSkip("Opt-in: set LLMINI_SCHEDULED_TASK_MIGRATION_STORE to a disposable copy of an earlier Chats.store")
        }
        let copy = URL(fileURLWithPath: raw).standardizedFileURL.resolvingSymlinksInPath()
        let live = try LocalChatStore.defaultStoreURL(fileManager: .default).standardizedFileURL.resolvingSymlinksInPath()
        guard copy.path != live.path else {
            return XCTFail("Refusing to open the owner's live chat store")
        }
        let store = try ChatStore(localStoreURL: copy)
        let threadCount = store.threads.count
        let messageCount = store.threads.reduce(0) { $0 + $1.messages.count }
        XCTAssertGreaterThan(threadCount, 0)
        XCTAssertTrue(try store.fetchScheduledTasks().isEmpty)
        let chat = try XCTUnwrap(store.threads.first { !$0.isTemporary })
        let coordinator = ScheduledTaskCoordinator(
            store: store,
            environment: .init(lane: { _ in nil }, model: { _ in nil }),
            managesPower: false
        )
        let task = try await coordinator.create(
            .init(title: "Migration check", instructions: "Check the migrated store.",
                  firstRunAt: Date().addingTimeInterval(3_600), recurrence: .daily,
                  destination: .thisChat, creationCallID: nil),
            origin: .user, in: chat
        )
        let container = try LocalChatStore.makeContainer(at: copy)
        try withExtendedLifetime(container) {
            let context = ModelContext(container)
            XCTAssertEqual(try context.fetch(FetchDescriptor<ScheduledTask>()).map(\.id), [task.id])
            XCTAssertEqual(try context.fetch(FetchDescriptor<ChatThread>()).count, threadCount)
            XCTAssertEqual(try context.fetch(FetchDescriptor<StoredMessage>()).count, messageCount)
        }
        print("scheduled-task-migration threads=\(threadCount) messages=\(messageCount)")
        try store.shutdown()
    }
}

/// The scheduled workflow uses a synthetic selected bundle and signing receipt throughout.
private struct ScheduledComputerAppFixture: Sendable {
    let selection: ScheduledComputerSelection

    init() {
        let id = "fixture.scheduled-computer." + UUID().uuidString.lowercased()
        let app = ComputerAppChoice(bundleIdentifier: id, applicationName: "Scheduled fixture")
        let identity = ScheduledAppCodeIdentity(applicationPath: "/fixture/Scheduled fixture.app",
            bundleIdentifier: id, signingIdentifier: id, teamIdentifier: nil, codeHash: Data([1, 2, 3]))
        selection = .init(app: app, identity: identity, observationMode: .accessibleText)
    }

    func validate(_ identity: ScheduledAppCodeIdentity) throws {
        guard identity == selection.identity else { throw identity.changedError }
    }

    @MainActor func coordinator(permissions: any ComputerPermissionProviding,
        otherApps: [ComputerAppChoice] = [],
        backend: (@MainActor (String, ComputerAppObservationMode) throws -> ComputerAppBackend)? = nil
    ) -> ComputerAppCoordinator {
        let identity = selection.identity
        let url = URL(fileURLWithPath: identity.applicationPath)
        return ComputerAppCoordinator(permissions: permissions, appCatalog: { [selection.app] + otherApps },
            modeAwareBackendFactory: backend ?? { _, _ in
                XCTFail("This fixture must not start a system Computer backend")
                throw ComputerAppAccessError.unavailable
            },
            scheduledApplicationURL: { $0 == identity.bundleIdentifier ? url : nil },
            scheduledIdentityQuery: { requestedURL, bundle in
                guard requestedURL == url, bundle == identity.bundleIdentifier else { throw identity.changedError }
                return identity
            },
            scheduledCodeValidator: { candidate, _ in try validate(candidate) },
            scheduledProcess: { bundle in
                guard bundle == identity.bundleIdentifier else { return nil }
                return .init(bundleIdentifier: bundle, processID: 41, startSeconds: 1, startMicroseconds: 0,
                             executablePath: url.appendingPathComponent("Contents/MacOS/Fixture").path)
            })
    }

    @MainActor func controller(for fixture: ScheduledTaskFixture) -> ChatController {
        let identity = selection.identity
        return ChatController(persistence: fixture.store.persistence,
            scheduledQueueIdentityQuery: validate,
            scheduledResumeApplicationURL: { bundle in
                bundle == identity.bundleIdentifier ? URL(fileURLWithPath: identity.applicationPath) : nil
            })
    }
}

@MainActor
final class ScheduledTaskAccessTests: XCTestCase {
    private final class Permissions: ComputerPermissionProviding {
        func currentState() -> ComputerPermissionState { .init(screenCapture: true, accessibility: true) }
        func requestScreenCapture() -> Bool { true }
        func requestAccessibility() -> Bool { true }
    }

    private func lane(_ f: ScheduledTaskFixture, grant: Bool, projectFolderAccess: ProjectProtectedFolderAccess? = nil,
                      scheduledApp: ScheduledComputerAppFixture? = nil) throws -> ScheduledTaskCoordinator.Lane {
        let chrome = ComputerAppChoice(bundleIdentifier: "com.google.Chrome", applicationName: "Chrome")
        let apps = scheduledApp?.coordinator(permissions: Permissions(), otherApps: [chrome])
            ?? ComputerAppCoordinator(permissions: Permissions(), appCatalog: { [chrome] })
        let engine = LLMEngine()
        let controller = scheduledApp?.controller(for: f)
            ?? ChatController(persistence: f.store.persistence, projectFolderAccess: projectFolderAccess)
        let lane = ScheduledTaskCoordinator.Lane(runtime: RuntimeCoordinator(engine: engine,
            runSupervisor: RunSupervisor(), computerApps: apps), controller: controller)
        if grant { try apps.allow(chrome, for: f.thread.runtimeDescriptor) }
        f.controls.lane = lane
        return lane
    }

    func testComputerWordsAndOrdinaryRAMGrantNeverChangeAnExplicitScheduledChat() async throws {
        let checked = OSAllocatedUnfairLock(initialState: 0)
        let denied = ProjectProtectedFolderAccess(probe: { _ in }, projectProbe: { _ in
            checked.withLock { $0 += 1 }; throw POSIXError(.EACCES)
        }, volumeInfo: { _ in nil })
        let f = try ScheduledTaskFixture(), lane = try lane(f, grant: true, projectFolderAccess: denied)
        let task = try await f.schedule("Use Google Chrome computer use to read the news")
        XCTAssertFalse(task.requiresComputer); XCTAssertEqual(try task.executionMode(), .chat)
        XCTAssertNil(task.requiredComputerBundleIdentifier); XCTAssertNil(task.computerGrantData)
        await f.coordinator.materializeDueTasks(now: f.at(13, 17, 0, 1))
        let run = try XCTUnwrap(task.latestRun), turn = try XCTUnwrap(f.coordinator.pendingTurn(for: run))
        try ScheduledTaskAccessConfiguration.decode(run.accessConfigurationData)?.apply(to: f.thread, store: f.store)
        XCTAssertEqual(run.status, .queued)
        let execution = try XCTUnwrap(ScheduledRequestPolicy.resolveExecution(turn, runtime: lane.runtime))
        XCTAssertEqual(execution.mode, .chat); XCTAssertNil(execution.access); XCTAssertNil(execution.authorization)
        let settings = ChatRunSettings(thread: f.thread, computerAppAccess: execution.access, scheduledMode: execution.mode)
        XCTAssertFalse(settings.agentMode); XCTAssertNil(settings.computerAppAccess); XCTAssertNil(settings.councilConfiguration)
        XCTAssertNotNil(lane.runtime.computerApps.access(for: f.thread.runtimeDescriptor), "The unrelated ordinary grant stays RAM-only")
        XCTAssertTrue(f.thread.runRecords.isEmpty)
        let engine = lane.runtime.engine, model = f.syntheticModel(named: "Scheduled Chat ignores ordinary access")
        engine._installLoadedMetadataForTesting(model, tokensPerSecond: 1, simulatesLoadedContainer: true)
        let probe = ScheduledChatToolProbe()
        engine._installMLXFullHistoryTestingRuntime { _, _, tools in
            await probe.record(try GGUFToolProtocol.promptMetadata(for: tools).names)
            return AsyncThrowingStream { c in
                c.yield(.chunk("Ready.")); c.yield(.info(GenerateCompletionInfo(promptTokenCount: 4, generationTokenCount: 2, promptTime: 0.01, generationTime: 0.01, stopReason: .stop))); c.finish()
            }
        }
        try f.store.updateChatSettings(f.thread, operation: "unrelated ordinary mode") {
            $0.agentMode = true; $0.projectContextEnabled = true; $0.councilEnabled = true; $0.projectMemoryEnabled = true
        }
        let started = await lane.controller.processNextQueuedTurnWithProjectAccess(in: f.thread, runtime: lane.runtime, now: f.at(13,17,0,1))
        XCTAssertTrue(started)
        XCTAssertEqual(checked.withLock { $0 }, 0, "The ordinary queue monitor cannot request this unrelated project")
        _ = try await lane.runtime.waitForCurrentRun()
        let names = await probe.names
        XCTAssertTrue(names.isEmpty, "Scheduled Chat must expose no ordinary Computer or project tools")
        XCTAssertTrue(f.thread.messages.filter(\.isTool).isEmpty)
        XCTAssertNotNil(lane.runtime.computerApps.access(for: f.thread.runtimeDescriptor))
        await lane.controller.stopAndWait(using: lane.runtime); await engine.unload()
    }

    func testExplicitComputerNeedsSameChatAndLegacyUnarmedOccurrenceCannotUseOrdinaryGrant() async throws {
        let f = try ScheduledTaskFixture(), lane = try lane(f, grant: true)
        await XCTAssertThrowsErrorAsync(try await f.coordinator.create(.init(title: "Computer", instructions: "Inspect the app", firstRunAt: f.at(13,17,0), recurrence: .once,
            destination: .newChat, mode: .computer, allowsSafariAccessDraft: true), origin: .user, in: f.thread)) {
            XCTAssertEqual($0 as? ScheduledTaskError, .computerNeedsSameChat)
        }
        let task = try await f.schedule("Ordinary request")
        task.modeStorage = nil; task.requiresComputer = true; task.requiredComputerBundleIdentifier = "com.google.Chrome"
        try f.store.saveLocalChanges()
        await f.coordinator.materializeDueTasks(now: f.at(13,17,0,1))
        XCTAssertEqual(task.latestRun?.status, .skipped)
        XCTAssertEqual(task.latestRun?.detail, ScheduledTaskError.computerAccessMissing.localizedDescription)
        XCTAssertTrue(f.thread.sortedQueuedTurns.isEmpty); XCTAssertTrue(f.thread.runRecords.isEmpty)
        XCTAssertNotNil(lane.runtime.computerApps.access(for: f.thread.runtimeDescriptor))
        let count = f.store.threads.count
        let legacy = try await f.schedule("Legacy stored Computer/new-chat", destination: .newChat)
        legacy.modeStorage = nil; legacy.requiresComputer = true
        try await f.coordinator.runNow(legacy)
        XCTAssertEqual(legacy.latestRun?.status, .skipped)
        XCTAssertEqual(legacy.latestRun?.detail, ScheduledTaskError.computerNeedsSameChat.localizedDescription)
        XCTAssertEqual(f.store.threads.count, count)
        XCTAssertTrue(f.thread.sortedQueuedTurns.isEmpty); XCTAssertTrue(f.thread.runRecords.isEmpty)
    }

    func testBuild293PersistedTaskGrantIsBoundToTaskChatOccurrenceAndRevisionAndCanBeRevoked() async throws {
        let app = ScheduledComputerAppFixture(), selection = app.selection
        let f = try ScheduledTaskFixture(validateComputerIdentity: app.validate)
        let lane = try lane(f, grant: false, scheduledApp: app)
        let task = try await f.coordinator.create(.init(title: "Task grant", instructions: "Inspect the allowed app", firstRunAt: f.at(13,17,0),
            recurrence: .daily, destination: .thisChat, mode: .computer, missedPolicy: .skip, computerSelection: selection), origin: .user, in: f.thread)
        let grant = try XCTUnwrap(ScheduledComputerGrant.decode(task.computerGrantData))
        XCTAssertEqual(grant.taskID, task.id); XCTAssertEqual(grant.ownerChatID, f.thread.id)
        XCTAssertEqual(try task.missedPolicy(), .skip); XCTAssertNil(lane.runtime.computerApps.access(for: f.thread.runtimeDescriptor))
        for _ in 0..<2 {
            let persisted = try f.saved { context in
                let saved = try XCTUnwrap(context.fetch(FetchDescriptor<ScheduledTask>()).first)
                return (saved.modeStorage, saved.missedRunPolicyStorage, saved.computerGrantData)
            }
            XCTAssertEqual(persisted.0, "computer"); XCTAssertEqual(persisted.1, "skip"); XCTAssertEqual(persisted.2, task.computerGrantData)
        }
        try await f.coordinator.runNow(task)
        let run = try XCTUnwrap(task.latestRun), turn = try XCTUnwrap(f.coordinator.pendingTurn(for: run))
        XCTAssertEqual(run.computerGrantRevision, grant.revision)
        try ScheduledTaskAccessConfiguration.decode(run.accessConfigurationData)?.apply(to: f.thread, store: f.store)
        let execution = try XCTUnwrap(ScheduledRequestPolicy.resolveExecution(turn, runtime: lane.runtime))
        XCTAssertEqual(execution.access?.bundleIdentifier, grant.bundleIdentifier)
        XCTAssertNil(lane.runtime.computerApps.access(for: f.thread.runtimeDescriptor))
        let frozen = try ScheduledRequestPolicy.freezeExecutionDate(turn, persistence: f.store.persistence, now: f.at(14,0,0), calendar: f.calendar)
        XCTAssertTrue(frozen.contains("2026-09-14")); XCTAssertTrue(frozen.contains("tomorrow"))
        XCTAssertEqual(try ScheduledRequestPolicy.freezeExecutionDate(turn, persistence: f.store.persistence, now: f.at(15,0,0), calendar: f.calendar), frozen)
        XCTAssertEqual(run.executionDate, f.at(14,0,0)); XCTAssertEqual(run.executionTimeZone, "Asia/Manila")
        run.computerGrantRevision = UUID()
        XCTAssertThrowsError(try ScheduledRequestPolicy.resolveExecution(turn, runtime: lane.runtime))
        run.computerGrantRevision = grant.revision
        let data = task.computerGrantData
        let sibling = try await f.schedule("Sibling with no permission")
        sibling.computerGrantData = data; sibling.modeStorage = "computer"; sibling.requiredComputerBundleIdentifier = grant.bundleIdentifier
        try await f.coordinator.runNow(sibling)
        XCTAssertEqual(sibling.latestRun?.status, .skipped, "A copied grant cannot authorize a different task")
        f.store.persistence.simulateSaveFailure(operation: "revoke scheduled app access")
        XCTAssertThrowsError(try f.coordinator.revokeAppAccess(task))
        XCTAssertEqual(task.computerGrantData, data, "A failed grant save restores the prior exact task authority")
        try f.coordinator.revokeAppAccess(task)
        XCTAssertNil(task.computerGrantData)
        XCTAssertThrowsError(try ScheduledRequestPolicy.resolveExecution(turn, runtime: lane.runtime))
        f.controls.model = f.syntheticModel(named: "A revoked task must never reach this model")
        await f.coordinator.startQueuedRuns(now: f.at(14,0,0))
        XCTAssertEqual(run.status, .failed); XCTAssertTrue(f.thread.runRecords.isEmpty)
        XCTAssertEqual(f.controls.loadingCalls, 0, "Revocation is checked before package/model loading")
        XCTAssertEqual(lane.runtime.engine._generationStreamStartCountForTesting, 0)
        XCTAssertFalse(lane.runtime.engine.isModelLoaded)
        await XCTAssertThrowsErrorAsync(try await f.coordinator.create(.init(title: "No model grant", instructions: "Inspect", firstRunAt: f.at(13,17,0), recurrence: .once,
            destination: .thisChat, mode: .computer, computerSelection: selection), origin: .agent, in: f.thread))
    }

    func testBuild293NativeGateRechecksTaskRevocationAfterWaitAndBeforeMutationEntry() throws {
        let token = ScheduledComputerRevocation()
        let gate = ComputerAppCallGate(permissionState: { .init(screenCapture: true, accessibility: true) }, validateAccess: { try token.check() }, proof: nil)
        try gate.checkAdmission(); token.revoke()
        XCTAssertThrowsError(try gate.enterNative()) { XCTAssertEqual($0 as? ScheduledTaskError, .computerAccessMissing) }
        XCTAssertFalse(gate.hasEnteredNative)
        let delayedToken = ScheduledComputerRevocation()
        let delayed = ComputerAppCallGate(permissionState: { .init(screenCapture: true, accessibility: true) },
            validateAccess: { delayedToken.revoke() }, scheduledRevocation: delayedToken, proof: nil)
        XCTAssertThrowsError(try delayed.enterNative())
        XCTAssertFalse(delayed.hasEnteredNative, "A revoke during identity checking cannot be followed by native entry")
    }

    func testExplicitFolderAndAccessPersistAndReachBothDestinationsWithoutInheritingOwnerChanges() async throws {
        for destination in ScheduledTaskDestination.allCases {
            let f = try ScheduledTaskFixture()
            let lane = try lane(f, grant: false)
            let project = f.directory.appendingPathComponent("SelectedProject")
            try FileManager.default.createDirectory(at: project, withIntermediateDirectories: true)
            let config = try ScheduledTaskAccessConfiguration.make(url: project, mode: .allowFileEdits,
                                                                   workspaceAccess: .fullAccessInFolder)
            let data = try JSONEncoder().encode(config)
            let task = try await f.coordinator.create(.init(title: "Selected project", instructions: "Inspect the project",
                firstRunAt: f.at(13, 17, 0), recurrence: .once, destination: destination,
                accessConfigurationData: data, mode: .agent), origin: .user, in: f.thread)
            let saved = try f.saved { try $0.fetch(FetchDescriptor<ScheduledTask>()).first?.accessConfigurationData }
            XCTAssertEqual(try ScheduledTaskAccessConfiguration.decode(saved), config)
            await f.coordinator.materializeDueTasks(now: f.at(13, 17, 0, 1))
            let run = try XCTUnwrap(task.latestRun)
            XCTAssertEqual(run.accessConfigurationData, task.accessConfigurationData)
            XCTAssertEqual(try ScheduledTaskAccessConfiguration.decode(run.accessConfigurationData), config)
            task.accessConfigurationData = nil
            try f.thread.modelContext?.save()
            await f.coordinator.startQueuedRuns(now: f.at(13, 17, 0, 2))
            let target = try XCTUnwrap(f.coordinator.thread(id: run.targetThreadID))
            XCTAssertTrue(config.matches(target))
            XCTAssertEqual(target.workspaceAccessMode, .fullAccessInFolder)
            XCTAssertTrue(target.agentMode)
            XCTAssertNil(lane.runtime.computerApps.access(for: target.runtimeDescriptor))
            try ScheduledRequestPolicy.validateAccess(try XCTUnwrap(target.sortedQueuedTurns.first), runtime: lane.runtime)
        }
    }

    func testReplacingScheduledFolderFailsBeforeCreatingAnOccurrenceChat() async throws {
        let f = try ScheduledTaskFixture()
        let project = f.directory.appendingPathComponent("SelectedProject")
        try FileManager.default.createDirectory(at: project, withIntermediateDirectories: true)
        let config = try ScheduledTaskAccessConfiguration.make(url: project, mode: .allowFileEdits,
                                                               workspaceAccess: .fullAccessInFolder)
        let task = try await f.coordinator.create(.init(title: "Identity", instructions: "Inspect files",
            firstRunAt: f.at(13, 17, 0), recurrence: .once, destination: .newChat,
            accessConfigurationData: try JSONEncoder().encode(config), mode: .agent), origin: .user, in: f.thread)
        try FileManager.default.moveItem(at: project, to: f.directory.appendingPathComponent("OriginalProject"))
        try FileManager.default.createDirectory(at: project, withIntermediateDirectories: true)
        await f.coordinator.materializeDueTasks(now: f.at(13, 17, 0, 1))
        XCTAssertEqual(task.latestRun?.status, .failed)
        XCTAssertEqual(f.store.threads.count, 1)
        XCTAssertTrue(f.thread.sortedQueuedTurns.isEmpty)
    }
}

extension ScheduledTaskCoordinatorTests {
    @MainActor
    func testNewScheduledAgentCopyKeepsAutomaticIntentEligibleForModelDefaults() async throws {
        let f = try ScheduledTaskFixture()
        let project = f.directory.appendingPathComponent("Project", isDirectory: true)
        try FileManager.default.createDirectory(at: project, withIntermediateDirectories: true)
        try f.store.authorizeProjectRoot(WorkspaceRootValidator.validatedSelectedDirectory(project), for: f.thread,
            projectAccessMode: .allowFileEdits, workspaceAccessMode: .fullAccessInFolder)
        try f.store.updateChatSettings(f.thread, operation: "inherit untouched style") {
            $0.samplingStyleChoiceStorage = "default"; $0.temperature = 1.1; $0.topP = 0.8
        }
        let pendingSampling = ChatGenerationSettings(thread: f.thread)
        let task = try await f.schedule(destination: .newChat)
        await f.coordinator.materializeDueTasks(now: f.at(13, 17, 0, 2))
        let run = try XCTUnwrap(task.latestRun)
        let child = try XCTUnwrap(f.store.threads.first { $0.id == run.targetThreadID })
        XCTAssertTrue(child.agentMode)
        XCTAssertNotEqual(child.id, f.thread.id)
        XCTAssertEqual(child.temperature, pendingSampling.temperature)
        XCTAssertEqual(child.topP, pendingSampling.topP)
        XCTAssertEqual(child.topK, pendingSampling.topK)
        XCTAssertEqual(child.minP, pendingSampling.minP)
        XCTAssertEqual(child.repetitionPenalty, pendingSampling.repetitionPenalty)
        XCTAssertEqual(child.presencePenalty, pendingSampling.presencePenalty)
        XCTAssertEqual(child.samplingStyleChoiceStorage, "automatic")
        XCTAssertTrue(ModelProfileDefaults.isUntouched(child),
            "A new scheduled chat must still be eligible for its selected model's profile")
        XCTAssertEqual(f.thread.temperature, 1.1, "The source chat keeps its settings")
    }

    @MainActor
    func testNewScheduledAgentCopyKeepsAnExplicitOwnerStyle() async throws {
        let f = try ScheduledTaskFixture()
        let project = f.directory.appendingPathComponent("Project", isDirectory: true)
        try FileManager.default.createDirectory(at: project, withIntermediateDirectories: true)
        try f.store.authorizeProjectRoot(WorkspaceRootValidator.validatedSelectedDirectory(project), for: f.thread,
            projectAccessMode: .allowFileEdits, workspaceAccessMode: .fullAccessInFolder)
        try f.store.updateChatSettings(f.thread, operation: "choose creative style") {
            $0.samplingStyleChoiceStorage = "creative"; $0.temperature = 1.1; $0.topP = 0.95
        }
        let task = try await f.schedule(destination: .newChat)
        await f.coordinator.materializeDueTasks(now: f.at(13, 17, 0, 2))
        let child = try XCTUnwrap(f.store.threads.first { $0.id == task.latestRun?.targetThreadID })
        XCTAssertTrue(child.agentMode)
        XCTAssertEqual(child.temperature, 1.1)
        XCTAssertEqual(child.topP, 0.95)
        XCTAssertEqual(child.samplingStyleChoiceStorage, "creative")
    }
}


private actor ScheduledComputerFixtureProbe {
    let nonce = "NATIVE-SEAM-" + UUID().uuidString
    var calls = 0
    func observation(bundle: String) -> ComputerAppResponse {
        calls += 1
        return .init(text: "App=\(bundle) (pid \(ProcessInfo.processInfo.processIdentifier))\n0 window Fixture\n\t1 text Fresh fixture value: \(nonce)", images: [], isError: false)
    }
}
private actor ScheduledComputerFixtureWorker: ComputerAppNativeServing {
    let bundle: String
    let probe: ScheduledComputerFixtureProbe
    init(bundle: String, probe: ScheduledComputerFixtureProbe) { self.bundle = bundle; self.probe = probe }
    func execute(_ request: ComputerAppRequest, gate: ComputerAppCallGate) async throws -> ComputerAppResponse {
        try gate.enterNative()
        return await probe.observation(bundle: bundle)
    }
    func shutdown() async { }
}
private actor ScheduledComputerFixtureModel {
    var pass = 0
    var holds = true
    var observed = false
    func resume() { pass = 0; holds = false }
    func stream(texts: [String], nonce: String) -> AsyncThrowingStream<Generation, Error> {
        pass += 1
        if pass > 1 { observed = texts.contains { $0.contains(nonce) } }
        let reads = pass == 1, holds = holds
        return AsyncThrowingStream { c in
            if reads { c.yield(.toolCall(ToolCall(function: .init(name: "get_app_state", arguments: [:]), id: UUID().uuidString))) }
            else if holds { c.yield(.chunk("Reading fixture state.")); return }
            else { c.yield(.chunk("Verified the fresh fixture state.")) }
            c.yield(.info(GenerateCompletionInfo(promptTokenCount: 16, generationTokenCount: 4, promptTime: 0.01, generationTime: 0.01, stopReason: .stop)))
            c.finish()
        }
    }
}

extension ScheduledTaskAccessTests {
    func testBuild293PausedIncompleteFailedAndStoppedScheduledComputerResumeWithFreshRuntimeAndIsolatedOrdinaryScope() async throws {
        let cases: [(AgentRunStatus, ScheduledTaskRunStatus, Bool)] = [
            (.pausedByUser, .paused, false), (.incomplete, .incomplete, false),
            (.incomplete, .incomplete, true), (.failed, .failed, false), (.cancelled, .cancelled, true)
        ]
        for (status, occurrenceStatus, ordinary) in cases {
            let app = ScheduledComputerAppFixture(), selection = app.selection
            let f = try ScheduledTaskFixture(validateComputerIdentity: app.validate)
            let unrelated = ComputerAppChoice(bundleIdentifier: "fixture.unrelated.app", applicationName: "Unrelated ordinary app")
            let probe = ScheduledComputerFixtureProbe(), script = ScheduledComputerFixtureModel()
            let engine = LLMEngine(), model = f.syntheticModel(named: "Scheduled Computer resume")
            engine._installLoadedMetadataForTesting(model, tokensPerSecond: 1, simulatesLoadedContainer: true)
            engine._installMLXFullHistoryTestingRuntime { _, messages, _ in
                await script.stream(texts: messages.map(\.content), nonce: probe.nonce)
            }
            func apps() -> ComputerAppCoordinator {
                app.coordinator(permissions: Permissions(), otherApps: [unrelated], backend: { bundle, mode in
                    try ComputerAppBackend(allowedBundleIdentifier: bundle,
                        worker: ScheduledComputerFixtureWorker(bundle: bundle, probe: probe), observationMode: mode,
                        permissionState: { .init(screenCapture: true, accessibility: true) })
                })
            }
            let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor(), computerApps: apps())
            let controller = app.controller(for: f)
            f.controls.lane = .init(runtime: runtime, controller: controller); f.controls.model = model
            let task = try await f.coordinator.create(.init(title: "Computer Resume", instructions: "Read the allowed application state.", firstRunAt: f.at(13,17,0),
                recurrence: .once, destination: .thisChat, mode: .computer, computerSelection: selection), origin: .user, in: f.thread)
            f.controls.now = f.at(13,17,0,1); await f.coordinator.tick()
            let deadline = Date().addingTimeInterval(10)
            while await script.pass < 2 {
                guard Date() < deadline else { XCTFail("Initial Computer execution did not reach observation: \(task.latestRun?.detail ?? controller.agentPersistenceWarning ?? "")"); break }
                try await Task.sleep(for: .milliseconds(10))
            }
            await controller.pauseAndWait(using: runtime)
            f.coordinator.synchronizeRuns()
            let occurrence = try XCTUnwrap(task.latestRun), record = try XCTUnwrap(f.thread.runRecords.first)
            XCTAssertEqual(record.status, .pausedByUser)
            XCTAssertEqual(record.scheduledTaskIDStorage, task.id); XCTAssertEqual(record.scheduledOccurrenceIDStorage, occurrence.id)
            let initialCalls = await probe.calls; XCTAssertEqual(initialCalls, 1)
            if status != .pausedByUser {
                let session = try f.store.persistence.session(for: record.modelContext, operation: "seed unfinished scheduled task")
                try session.update(record) { $0.status = status }
                try session.update(occurrence) { $0.status = occurrenceStatus; $0.finishedAt = .now }
                try session.save(operation: "seed unfinished scheduled task")
            }
            let fresh = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor(), computerApps: apps())
            let freshController = app.controller(for: f)
            f.controls.lane = .init(runtime: fresh, controller: freshController)
            await script.resume()
            if ordinary {
                try fresh.computerApps.allow(unrelated, for: f.thread.runtimeDescriptor)
                try f.store.updateChatSettings(f.thread, operation: "change unrelated next-send mode") {
                    $0.agentMode = true; $0.projectContextEnabled = true; $0.projectMemoryEnabled = true
                }
            }
            let ordinaryBefore = fresh.computerApps.access(for: f.thread.runtimeDescriptor)
            XCTAssertEqual(ordinaryBefore?.bundleIdentifier, ordinary ? unrelated.bundleIdentifier : nil)
            let started = await freshController.resumeSavedAgentRun(record, in: f.thread, runtime: fresh, availableModels: [model])
            XCTAssertTrue(started, freshController.agentPersistenceWarning ?? record.lastError ?? "Resume refused")
            _ = try await fresh.waitForCurrentRun()
            f.coordinator.synchronizeRuns()
            XCTAssertEqual(record.status, .completed, record.lastError ?? "")
            XCTAssertEqual(occurrence.status, .completed)
            let finalCalls = await probe.calls, observed = await script.observed
            XCTAssertEqual(finalCalls, 2); XCTAssertTrue(observed)
            XCTAssertEqual(fresh.computerApps.access(for: f.thread.runtimeDescriptor), ordinaryBefore)
            XCTAssertNil(record.runtimeState?.toolCapabilityManifestStorage?.workspaceRoot)
            XCTAssertEqual(record.runtimeState?.toolCapabilityManifestStorage?.computerApp?.bundleIdentifier, selection.app.bundleIdentifier)
            let saved = try f.saved { context in
                let run = try XCTUnwrap(context.fetch(FetchDescriptor<AgentRunRecord>()).first)
                return (run.scheduledTaskIDStorage, run.scheduledOccurrenceIDStorage)
            }
            XCTAssertEqual(saved.0, task.id); XCTAssertEqual(saved.1, occurrence.id)
            await freshController.stopAndWait(using: fresh); _ = try? await fresh.runSupervisor.cancelAndWait(); await engine.unload()
        }
    }

    func testBuild293DeletedScheduledComputerCannotResumeWithAnOrdinarySameAppGrant() async throws {
        let app = ScheduledComputerAppFixture(), selection = app.selection
        let f = try ScheduledTaskFixture(validateComputerIdentity: app.validate)
        let lane = try lane(f, grant: false, scheduledApp: app)
        let task = try await f.coordinator.create(.init(title: "Deleted Computer", instructions: "Inspect", firstRunAt: f.at(13,17,0), recurrence: .once,
            destination: .thisChat, mode: .computer, computerSelection: selection), origin: .user, in: f.thread)
        try await f.coordinator.runNow(task)
        let occurrence = try XCTUnwrap(task.latestRun), turn = try XCTUnwrap(f.coordinator.pendingTurn(for: occurrence))
        let record = AgentRunRecord(kind: "agent", goal: turn.prompt, status: .pausedByUser, thread: f.thread)
        record.scheduledTaskIDStorage = task.id; record.scheduledOccurrenceIDStorage = occurrence.id
        let session = try f.store.persistence.session(for: f.thread.modelContext, operation: "seed admitted schedule provenance")
        try session.insert(record); f.thread.runRecords.append(record)
        try session.update(turn) { $0.admittedRunID = record.id }; try session.update(occurrence) { $0.agentRunID = record.id; $0.status = .paused }
        try session.save(operation: "seed admitted schedule provenance")
        try f.coordinator.delete(task)
        let apps = app.coordinator(permissions: Permissions())
        try apps.allow(selection.app, for: f.thread.runtimeDescriptor)
        let fresh = RuntimeCoordinator(engine: lane.runtime.engine, runSupervisor: RunSupervisor(), computerApps: apps)
        let controller = app.controller(for: f)
        let count = fresh.engine._generationStreamStartCountForTesting
        let resumed = await controller.resumeSavedAgentRun(record, in: f.thread, runtime: fresh, availableModels: [])
        XCTAssertFalse(resumed); XCTAssertEqual(fresh.engine._generationStreamStartCountForTesting, count)
        XCTAssertFalse(fresh.computerApps.isRunning); XCTAssertNotNil(apps.access(for: f.thread.runtimeDescriptor))
        XCTAssertEqual(record.status, .pausedByUser)
    }

    func testBuild293FailedQueuedAdmissionDoesNotFreezeYesterdayAndSuccessfulRetryCommitsOneDate() async throws {
        let f = try ScheduledTaskFixture(), engine = LLMEngine(), model = f.syntheticModel(named: "Clock admission")
        engine._installLoadedMetadataForTesting(model, tokensPerSecond: 1, simulatesLoadedContainer: true)
        engine._installMLXFullHistoryTestingRuntime { _, _, _ in
            AsyncThrowingStream { c in c.yield(.chunk("Ready.")); c.finish() }
        }
        let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor())
        var date = f.at(13,23,59)
        let controller = ChatController(persistence: f.store.persistence, scheduledAdmissionClock: { date })
        f.controls.lane = .init(runtime: runtime, controller: controller); f.controls.model = model
        let task = try await f.schedule("Explain tomorrow.")
        await f.coordinator.materializeDueTasks(now: f.at(13,17,0,1))
        let run = try XCTUnwrap(task.latestRun), turn = try XCTUnwrap(f.coordinator.pendingTurn(for: run)), original = turn.prompt
        try ScheduledTaskAccessConfiguration.decode(run.accessConfigurationData)?.apply(to: f.thread, store: f.store)
        f.store.persistence.simulateSaveFailure(operation: "save chat turn")
        XCTAssertFalse(controller.processNextQueuedTurn(in: f.thread, runtime: runtime, now: f.at(13,17,0,1)))
        XCTAssertNil(run.executionDate); XCTAssertNil(run.executionTimeZone); XCTAssertEqual(turn.prompt, original)
        XCTAssertNil(turn.admittedRunID); XCTAssertTrue(f.thread.messages.isEmpty)
        date = f.at(14,0,1)
        XCTAssertTrue(controller.processNextQueuedTurn(in: f.thread, runtime: runtime, now: f.at(14,0,1)))
        _ = try await runtime.waitForCurrentRun()
        XCTAssertEqual(run.executionDate, date)
        XCTAssertEqual(turn.prompt, f.thread.sortedMessages.first(where: \.isUser)?.content)
        XCTAssertTrue(turn.prompt.contains(ScheduledTaskDateText.machine(date, calendar: .autoupdatingCurrent))); XCTAssertEqual(turn.prompt.components(separatedBy: "Execution local date/time:").count - 1, 1)
        let record = try XCTUnwrap(f.thread.runRecords.first)
        XCTAssertEqual(record.goal, turn.prompt); XCTAssertEqual(record.scheduledOccurrenceIDStorage, run.id)
        await controller.stopAndWait(using: runtime); await engine.unload()
    }
}

private actor ScheduledChatToolProbe {
    var names: [String] = []
    func record(_ names: [String]) { self.names = names }
}

extension ScheduledTaskAccessTests {
    func testBuild293ScheduledComputerPermissionFailurePreservesUnrelatedOrdinaryGrant() async throws {
        let app = ScheduledComputerAppFixture(), selection = app.selection
        let f = try ScheduledTaskFixture(validateComputerIdentity: app.validate)
        let unrelated = ComputerAppChoice(bundleIdentifier: "fixture.unrelated.app", applicationName: "Unrelated ordinary app")
        let probe = ScheduledComputerFixtureProbe(), engine = LLMEngine(), model = f.syntheticModel(named: "Scheduled permission failure")
        engine._installLoadedMetadataForTesting(model, tokensPerSecond: 1, simulatesLoadedContainer: true)
        engine._installMLXFullHistoryTestingRuntime { _, _, _ in
            AsyncThrowingStream { c in
                c.yield(.toolCall(ToolCall(function: .init(name: "get_app_state", arguments: [:]), id: UUID().uuidString)))
                c.yield(.info(GenerateCompletionInfo(promptTokenCount: 4, generationTokenCount: 2, promptTime: 0.01, generationTime: 0.01, stopReason: .stop))); c.finish()
            }
        }
        let apps = app.coordinator(permissions: Permissions(), otherApps: [unrelated], backend: { bundle, mode in
            try ComputerAppBackend(allowedBundleIdentifier: bundle, worker: ScheduledComputerFixtureWorker(bundle: bundle, probe: probe),
                observationMode: mode, permissionState: { .init(screenCapture: false, accessibility: false) })
        })
        try apps.allow(unrelated, for: f.thread.runtimeDescriptor)
        let original = apps.access(for: f.thread.runtimeDescriptor)
        let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor(), computerApps: apps)
        let controller = app.controller(for: f)
        f.controls.lane = .init(runtime: runtime, controller: controller); f.controls.model = model
        let task = try await f.coordinator.create(.init(title: "Permission failure", instructions: "Inspect the allowed app", firstRunAt: f.at(13,17,0),
            recurrence: .once, destination: .thisChat, mode: .computer, computerSelection: selection), origin: .user, in: f.thread)
        let grant = task.computerGrantData
        f.controls.now = f.at(13,17,0,1); await f.coordinator.tick()
        let deadline = Date().addingTimeInterval(10)
        while f.thread.runRecords.first?.runtimeState?.computerRecoveryStorage != .applicationPermissionRequired && Date() < deadline {
            try await Task.sleep(for: .milliseconds(10))
        }
        XCTAssertEqual(f.thread.runRecords.first?.runtimeState?.computerRecoveryStorage, .applicationPermissionRequired)
        // The scripted model intentionally retries. Stop it after observing the
        // permission recovery; the production harness has no retry/time cap.
        await controller.stopAndWait(using: runtime)
        XCTAssertEqual(apps.access(for: f.thread.runtimeDescriptor), original)
        XCTAssertEqual(task.computerGrantData, grant)
        let nativeCalls = await probe.calls; XCTAssertEqual(nativeCalls, 0)
        await controller.stopAndWait(using: runtime); await engine.unload()
    }
}


extension ScheduledTaskAccessTests {
    func testBuild293OrdinaryQueueMonitorRefusesScheduledChatAfterExternalModelSwitch() async throws {
        let f = try ScheduledTaskFixture(), lane = try lane(f, grant: false)
        let task = try await f.schedule("Scheduled plain text")
        await f.coordinator.materializeDueTasks(now: f.at(13,17,0,1))
        let occurrence = try XCTUnwrap(task.latestRun)
        let turn = try XCTUnwrap(f.coordinator.pendingTurn(for: occurrence))
        try ScheduledTaskAccessConfiguration.decode(occurrence.accessConfigurationData)?.apply(to: f.thread, store: f.store)
        var model = f.syntheticModel(named: "Changed to external after materialization")
        model.externalEngine = .init(layout: .init(root: f.directory.appendingPathComponent("unused-engine")),
            description: .init(executable: "unused-python", python: "3", mlx: "test", mlxLM: "test", architectures: []),
            packageFingerprint: "fixture", customCodeFile: nil)
        lane.runtime.engine._installLoadedMetadataForTesting(model, tokensPerSecond: 1, simulatesLoadedContainer: true)
        XCTAssertFalse(lane.controller.processNextQueuedTurn(in: f.thread, runtime: lane.runtime, now: f.at(13,17,0,1)))
        XCTAssertEqual(lane.controller.agentPersistenceWarning, ExternalAgentProtocol.foregroundOnly)
        let started = await lane.controller.processNextQueuedTurnWithProjectAccess(in: f.thread, runtime: lane.runtime, now: f.at(13,17,0,1))
        XCTAssertFalse(started)
        XCTAssertEqual(lane.controller.agentPersistenceWarning, ExternalAgentProtocol.foregroundOnly)
        XCTAssertNil(turn.admittedRunID); XCTAssertNil(occurrence.executionDate)
        XCTAssertTrue(f.thread.runRecords.isEmpty); XCTAssertTrue(f.thread.messages.isEmpty)
        XCTAssertEqual(lane.runtime.engine._generationStreamStartCountForTesting, 0)
        await lane.controller.stopAndWait(using: lane.runtime); await lane.runtime.engine.unload()
    }
}


extension ScheduledTaskAccessTests {
    func testBuild293ReopenedChatNeverRestoresAnOrdinaryRAMAppGrant() throws {
        let f = try ScheduledTaskFixture(), old = try lane(f, grant: true)
        XCTAssertNotNil(old.runtime.computerApps.access(for: f.thread.runtimeDescriptor))
        let container = try LocalChatStore.makeContainer(at: f.storeURL)
        let context = SwiftData.ModelContext(container)
        let reopened = try XCTUnwrap(context.fetch(FetchDescriptor<ChatThread>()).first)
        XCTAssertEqual(reopened.id, f.thread.id)
        let fresh = ComputerAppCoordinator(permissions: Permissions(), appCatalog: { [ComputerAppChoice(bundleIdentifier: "com.google.Chrome", applicationName: "Chrome")] })
        XCTAssertNil(fresh.access(for: reopened.runtimeDescriptor))
        XCTAssertNotNil(old.runtime.computerApps.access(for: f.thread.runtimeDescriptor))
        XCTAssertEqual(reopened.modelChoiceData, f.thread.modelChoiceData)
    }
}


final class ScheduledComputerIdentityTests: XCTestCase {
    override class func setUp() {
        super.setUp()
        TestProcessRegistry.shared.install()
    }

    func testRunningScheduledAppUsesItsGuestIdentityDespiteStalePreferredRegistration() throws {
        let identity = ScheduledComputerAppFixture().selection.identity
        let selected = URL(fileURLWithPath: identity.applicationPath)
        let stale = URL(fileURLWithPath: "/fixture/StaleOtherCopy.app")
        var checked: [pid_t] = []
        try identity.validateResolution(capture: { url, _ in
            XCTAssertEqual(url, selected, "Only the running copy is read")
            return identity
        }, resolveApplications: { _ in
            XCTFail("A matching live guest makes the preferred registration irrelevant")
            return [stale]
        }, runningGuests: { bundle in
            XCTAssertEqual(bundle, identity.bundleIdentifier)
            return [.init(pid: 41, bundleURL: selected)]
        }, validateGuest: { checked.append($0) })
        XCTAssertEqual(checked, [41])
    }

    /// A running copy is judged by its code. Another application that only
    /// carries the bundle identifier is refused wherever it runs from, and
    /// before its process is asked anything.
    func testRunningScheduledAppRejectsAnotherApplicationEvenWithMatchingPreferredRegistration() throws {
        let identity = ScheduledComputerAppFixture().selection.identity
        let registered = URL(fileURLWithPath: identity.applicationPath)
        let different = URL(fileURLWithPath: "/fixture/DifferentLiveCopy.app")
        let foreign = ScheduledAppCodeIdentity(applicationPath: different.path, bundleIdentifier: identity.bundleIdentifier,
            signingIdentifier: identity.signingIdentifier, teamIdentifier: nil, codeHash: Data([9, 9, 9]), sliceHashes: [Data([9, 9, 9])])
        XCTAssertThrowsError(try identity.validateResolution(capture: { url, _ in url == different ? foreign : identity },
            resolveApplications: { _ in [registered] },
            runningGuests: { _ in [.init(pid: 41, bundleURL: different)] },
            validateGuest: { _ in XCTFail("Reject the foreign bundle before checking its process") })) {
                XCTAssertEqual($0 as? ScheduledTaskError, identity.changedError)
            }
        XCTAssertThrowsError(try identity.validateLive(runningGuests: { _ in [.init(pid: 41, bundleURL: registered)] },
            validateGuest: { _ in throw identity.changedError }), "A process running other code is refused at every action") {
                XCTAssertEqual($0 as? ScheduledTaskError, identity.changedError)
            }
    }

    // MARK: The application is its signed code, not a path or a process

    /// Where macOS 27 keeps Safari; written in parts because the publication
    /// inventory reads a volume path in one piece as somebody's disk name.
    private static let cryptexSafari = URL(fileURLWithPath:
        ["", "System", "Volumes", "Preboot", "Cryptexes", "App", "System", "Applications", "Safari.app"].joined(separator: "/"))
    private static let applicationsSafari = URL(fileURLWithPath: "/Applications/Safari.app")

    /// Safari as macOS 27 signs it: x86_64, arm64e and arm64e.x1. Security
    /// reads the last slice from the bundle; an M4 runs the second.
    private func safari(at url: URL, slices: [UInt8] = [0x96, 0xaf, 0x0a], keepsSlices: Bool = true,
                        team: String? = nil) -> ScheduledAppCodeIdentity {
        let hashes = slices.map { Data([$0, 0x11, 0x22]) }
        return .init(applicationPath: url.path, bundleIdentifier: "com.apple.Safari", signingIdentifier: "com.apple.Safari",
                     teamIdentifier: team, codeHash: hashes[hashes.count - 1], sliceHashes: keepsSlices ? hashes : nil)
    }

    func testTheSameCodeIsTheSameApplicationWhateverSliceOrPathNamesIt() {
        let read = safari(at: Self.cryptexSafari)
        XCTAssertTrue(read.isSameCode(as: safari(at: Self.applicationsSafari)), "A path is not part of the application")
        XCTAssertTrue(read.isSameCode(as: safari(at: Self.applicationsSafari, keepsSlices: false)),
                      "A grant saved with one slice names one slice of this application")
        XCTAssertEqual(read.knownHashes.count, 3)
        XCTAssertEqual(safari(at: Self.cryptexSafari, keepsSlices: false).knownHashes, [Data([0x0a, 0x11, 0x22])])
        XCTAssertFalse(read.isSameCode(as: safari(at: Self.cryptexSafari, slices: [0x96, 0xaf, 0x0b])), "An updated binary")
        XCTAssertFalse(read.isSameCode(as: safari(at: Self.cryptexSafari, slices: [0x0b], keepsSlices: false)))
        XCTAssertFalse(read.isSameCode(as: safari(at: Self.cryptexSafari, slices: [0x96, 0xaf])), "A slice was added")
        XCTAssertFalse(read.isSameCode(as: safari(at: Self.cryptexSafari, team: "EQHXZ8M8AV")), "Another signer")
        let renamed = ScheduledAppCodeIdentity(applicationPath: read.applicationPath, bundleIdentifier: read.bundleIdentifier,
            signingIdentifier: "com.example.Safari", teamIdentifier: nil, codeHash: read.codeHash, sliceHashes: read.sliceHashes)
        XCTAssertFalse(renamed.isSameCode(as: read), "Another signing identifier")
    }

    /// Allowed as /Applications/Safari.app, running from the cryptex: one application.
    func testAnApplicationAllowedUnderOnePathSpellingRunsUnderAnother() throws {
        let allowed = safari(at: Self.applicationsSafari)
        var read: [URL] = [], checked: [pid_t] = []
        let location = try allowed.resolvedLocation(capture: { url, bundle in
            XCTAssertEqual(bundle, "com.apple.Safari")
            read.append(url)
            return self.safari(at: url)
        }, resolveApplications: { _ in XCTFail("A running copy is where the application is"); return nil },
           runningGuests: { _ in [.init(pid: 41, bundleURL: Self.cryptexSafari)] })
        XCTAssertEqual(location, Self.cryptexSafari)
        XCTAssertEqual(read, [Self.cryptexSafari])
        try allowed.validateResolution(capture: { url, _ in self.safari(at: url) }, resolveApplications: { _ in nil },
            runningGuests: { _ in [.init(pid: 41, bundleURL: Self.cryptexSafari)] }, validateGuest: { checked.append($0) })
        XCTAssertEqual(checked, [41])
    }

    /// Allowed while closed, then started; and allowed while running, then quit.
    func testAGrantTakenWhileClosedHoldsOnceTheApplicationRunsAndTheReverse() throws {
        for keepsSlices in [true, false] {
            let allowed = safari(at: Self.cryptexSafari, keepsSlices: keepsSlices)
            var running: [ScheduledAppCodeIdentity.LiveGuest] = []
            var checked: [pid_t] = []
            func validate() throws {
                try allowed.validateResolution(capture: { url, _ in
                    guard url == Self.cryptexSafari else { throw allowed.changedError }
                    return self.safari(at: url)
                }, resolveApplications: { _ in [Self.cryptexSafari] }, runningGuests: { _ in running },
                   validateGuest: { checked.append($0) })
            }
            try validate()
            XCTAssertEqual(checked, [], "A closed application has no process to check")
            running = [.init(pid: 41, bundleURL: Self.cryptexSafari)]
            try validate()
            running = []
            try validate()
            XCTAssertEqual(checked, [41], "slices kept: \(keepsSlices)")
        }
    }

    func testAMovedApplicationIsFoundByItsCodeAndAnotherOneInItsPlaceIsRefused() throws {
        let allowed = safari(at: Self.applicationsSafari)
        let moved = URL(fileURLWithPath: "/Users/Shared/Safari.app")
        let location = try allowed.resolvedLocation(capture: { url, _ in
            guard url == moved else { throw allowed.changedError }
            return self.safari(at: url)
        }, resolveApplications: { _ in [moved] }, runningGuests: { _ in [] })
        XCTAssertEqual(location, moved)
        for running in [false, true] {
            XCTAssertThrowsError(try allowed.validateResolution(capture: { url, _ in self.safari(at: url, slices: [0x96, 0xaf, 0x0b]) },
                resolveApplications: { _ in [Self.applicationsSafari, moved] },
                runningGuests: { _ in running ? [.init(pid: 41, bundleURL: Self.applicationsSafari)] : [] },
                validateGuest: { _ in XCTFail("A different binary is refused before its process is asked") }),
                "A different binary at the allowed path, running: \(running)") {
                    XCTAssertEqual($0 as? ScheduledTaskError, .computerAppChanged("Safari"))
                }
        }
        XCTAssertThrowsError(try allowed.resolvedLocation(capture: { _, _ in throw allowed.changedError },
            resolveApplications: { _ in nil }, runningGuests: { _ in [] }), "The application is gone")
        XCTAssertThrowsError(try allowed.resolvedLocation(capture: { url, _ in self.safari(at: url) },
            resolveApplications: { _ in nil }, runningGuests: { _ in [.init(pid: 41, bundleURL: nil)] }),
            "A process without a bundle cannot be this application")
    }

    func testARelaunchedApplicationGetsItsOwnCheckInsteadOfBeingCalledChanged() throws {
        func process(_ pid: pid_t, born: UInt64) -> ComputerAppProcessIdentity {
            .init(bundleIdentifier: "com.apple.Safari", processID: pid, startSeconds: born, startMicroseconds: 0,
                  executablePath: Self.cryptexSafari.path + "/Contents/MacOS/Safari")
        }
        let first = process(41, born: 1), second = process(97, born: 2)
        let state = OSAllocatedUnfairLock(initialState: (process: Optional(first), strict: 0, live: 0, relaunchDuringStrict: false))
        let validator = ScheduledComputerLiveValidator(identity: safari(at: Self.cryptexSafari),
            process: { state.withLock { $0.process } },
            strict: { state.withLock { $0.strict += 1; if $0.relaunchDuringStrict { $0.relaunchDuringStrict = false; $0.process = second } } },
            live: { state.withLock { $0.live += 1 } })
        try validator.validateStrict()
        try validator.validate()
        XCTAssertEqual(state.withLock { $0.strict }, 1)
        // Quit and started again between two actions: a new pid.
        state.withLock { $0.process = second }
        try validator.validate()
        XCTAssertEqual(state.withLock { $0.strict }, 2, "The new process is checked strictly once")
        // Quit between two actions, started by the run later.
        state.withLock { $0.process = nil }
        try validator.validate()
        state.withLock { $0.process = first }
        try validator.validate(); try validator.validate()
        XCTAssertEqual(state.withLock { $0.strict }, 4)
        // Relaunched while its code was being checked.
        state.withLock { $0.relaunchDuringStrict = true }
        state.withLock { $0.process = nil }
        try validator.validate()
        XCTAssertEqual(state.withLock { $0.process }, second)
        XCTAssertEqual(state.withLock { $0.strict }, 6, "One check met the relaunch, the next one is the new process's own")
        try validator.validate()
        XCTAssertEqual(state.withLock { $0.strict }, 6)
    }

    func testTheSlicesOfAUniversalExecutableAreReadFromItsHeader() throws {
        func bytes(_ value: UInt64, _ count: Int) -> [UInt8] { (0..<count).reversed().map { UInt8((value >> (8 * UInt64($0))) & 0xff) } }
        let offsets: [UInt64] = [16_384, 98_304, 212_992]
        var narrow: [UInt8] = bytes(0xcafe_babe, 4) + bytes(3, 4)
        for offset in offsets { narrow += bytes(0x0100_000c, 4) + bytes(2, 4) + bytes(offset, 4) + bytes(4_096, 4) + bytes(14, 4) }
        var wide: [UInt8] = bytes(0xcafe_babf, 4) + bytes(3, 4)
        for offset in offsets { wide += bytes(0x0100_000c, 4) + bytes(2, 4) + bytes(offset, 8) + bytes(4_096, 8) + bytes(14, 4) + bytes(0, 4) }
        let directory = TestFixtureDirectory.root.appendingPathComponent("Slices-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let headers: [(String, [UInt8], [UInt64])] = [
            ("narrow", narrow, offsets), ("wide", wide, offsets),
            ("thin", bytes(0xcffa_edfe, 4) + bytes(0, 28), []),
            ("cut", Array(narrow.prefix(30)), []), ("empty", [], []),
        ]
        for (name, header, expected) in headers {
            let file = directory.appendingPathComponent(name)
            try Data(header).write(to: file)
            XCTAssertEqual(ScheduledAppExecutableSlices.offsets(of: file), expected, name)
        }
        XCTAssertEqual(ScheduledAppExecutableSlices.offsets(of: directory.appendingPathComponent("missing")), [])
        XCTAssertEqual(ScheduledAppExecutableSlices.offsets(of: nil), [])
        var many: [UInt8] = bytes(0xcafe_babe, 4) + bytes(UInt64(ScheduledAppExecutableSlices.maximumSlices + 1), 4)
        many += [UInt8](repeating: 0, count: 20 * (ScheduledAppExecutableSlices.maximumSlices + 1))
        let file = directory.appendingPathComponent("many")
        try Data(many).write(to: file)
        XCTAssertEqual(ScheduledAppExecutableSlices.offsets(of: file), [], "An implausible header lists nothing")
    }

    // MARK: Real applications. Code-signature queries only: no Accessibility,
    // no Screen Recording, no Apple events, nothing is started.

    /// A running system app may use an architecture slice other than the one
    /// Security selects when reading its bundle. Its identity still matches.
    func testARunningSystemApplicationIsItself() throws {
        try assertRunningApplicationIsItself("com.apple.finder")
    }

    func testRunningSafariIsItself() throws {
        try assertRunningApplicationIsItself("com.apple.Safari")
    }

    func testAnOrdinaryApplicationIsItselfWhetherItRunsOrNot() throws {
        let bundle = "com.google.Chrome"
        guard let url = NSWorkspace.shared.urlForApplication(withBundleIdentifier: bundle) else {
            throw XCTSkip("Google Chrome is not installed")
        }
        try skipIfRunningExecutableIsOutsideBundle(bundle, at: url)
        let identity = try ScheduledAppCodeIdentity.capture(applicationURL: url, bundleIdentifier: bundle)
        XCTAssertTrue(identity.knownHashes.contains(identity.codeHash))
        XCTAssertNoThrow(try identity.validateResolution())
        XCTAssertNoThrow(try identity.validateLive())
        XCTAssertEqual(try identity.resolvedLocation().resolvingSymlinksInPath().path, url.resolvingSymlinksInPath().path)
    }

    private func assertRunningApplicationIsItself(_ bundle: String, file: StaticString = #filePath, line: UInt = #line) throws {
        guard let running = NSRunningApplication.runningApplications(withBundleIdentifier: bundle).first(where: { !$0.isTerminated }),
              let runningURL = running.bundleURL else { throw XCTSkip("\(bundle) is not running") }
        guard let registered = NSWorkspace.shared.urlForApplication(withBundleIdentifier: bundle) else {
            throw XCTSkip("\(bundle) is not registered")
        }
        try skipIfRunningExecutableIsOutsideBundle(bundle, at: registered)
        // Allowed by either spelling of its location.
        for url in [registered, runningURL, URL(fileURLWithPath: "/Applications").appendingPathComponent(registered.lastPathComponent)]
        where FileManager.default.fileExists(atPath: url.path) {
            let identity = try ScheduledAppCodeIdentity.capture(applicationURL: url, bundleIdentifier: bundle)
            XCTAssertTrue(identity.knownHashes.contains(identity.codeHash), file: file, line: line)
            XCTAssertNoThrow(try identity.validateResolution(), "allowed as \(url.path)", file: file, line: line)
            XCTAssertNoThrow(try identity.validateLive(), file: file, line: line)
            // A grant saved by the build that kept one slice only.
            let saved = ScheduledAppCodeIdentity(applicationPath: identity.applicationPath, bundleIdentifier: bundle,
                signingIdentifier: identity.signingIdentifier, teamIdentifier: identity.teamIdentifier, codeHash: identity.codeHash)
            XCTAssertNoThrow(try saved.validateResolution(), "a grant saved without slices", file: file, line: line)
            XCTAssertNoThrow(try saved.validateLive(), file: file, line: line)
            // The same paths and process with other code are another application.
            let other = Data(identity.codeHash.map { ~$0 })
            for foreign in [
                ScheduledAppCodeIdentity(applicationPath: identity.applicationPath, bundleIdentifier: bundle,
                    signingIdentifier: identity.signingIdentifier, teamIdentifier: identity.teamIdentifier, codeHash: other, sliceHashes: [other]),
                ScheduledAppCodeIdentity(applicationPath: identity.applicationPath, bundleIdentifier: bundle,
                    signingIdentifier: identity.signingIdentifier, teamIdentifier: identity.teamIdentifier, codeHash: other),
                ScheduledAppCodeIdentity(applicationPath: identity.applicationPath, bundleIdentifier: bundle,
                    signingIdentifier: identity.signingIdentifier, teamIdentifier: "NOTTHETEAM", codeHash: identity.codeHash,
                    sliceHashes: identity.sliceHashes),
            ] {
                XCTAssertThrowsError(try foreign.validateResolution(), file: file, line: line) {
                    XCTAssertEqual($0 as? ScheduledTaskError, foreign.changedError, file: file, line: line)
                }
                XCTAssertThrowsError(try foreign.validateLive(), file: file, line: line)
            }
        }
    }

    private func skipIfRunningExecutableIsOutsideBundle(_ bundle: String, at url: URL) throws {
        let bundlePath = url.standardizedFileURL.resolvingSymlinksInPath().path + "/"
        for app in NSRunningApplication.runningApplications(withBundleIdentifier: bundle) where !app.isTerminated {
            // LaunchServices can still point at the registered bundle after an update
            // moves the running executable. Check the kernel path before signing checks.
            var bytes = [UInt8](repeating: 0, count: 4 * Int(PATH_MAX))
            let count = bytes.withUnsafeMutableBytes { proc_pidpath(app.processIdentifier, $0.baseAddress, UInt32($0.count)) }
            guard count > 0, count < bytes.count, let end = bytes.firstIndex(of: 0), end > 0, end <= count,
                  let path = String(bytes: bytes[..<end], encoding: .utf8), path.hasPrefix("/") else { continue }
            let executable = URL(fileURLWithPath: path).standardizedFileURL.resolvingSymlinksInPath()
            if !executable.path.hasPrefix(bundlePath) {
                throw XCTSkip("\(bundle) was updated on disk while it runs; relaunch it to run this check")
            }
        }
    }

    func testRepeatedActionsUseLiveChecksAndEachNewProcessGetsOneStrictCheck() throws {
        let first = ComputerAppProcessIdentity(bundleIdentifier: "fixture.identity", processID: 101,
            startSeconds: 1, startMicroseconds: 0, executablePath: "/Fixture.app/Contents/MacOS/Fixture")
        let second = ComputerAppProcessIdentity(bundleIdentifier: first.bundleIdentifier, processID: 101,
            startSeconds: 2, startMicroseconds: 0, executablePath: first.executablePath)
        let state = OSAllocatedUnfairLock(initialState: (process: first, strict: 0, live: 0, changesDuringStrict: false))
        let identity = ScheduledAppCodeIdentity(applicationPath: "/Fixture.app", bundleIdentifier: first.bundleIdentifier,
            signingIdentifier: "fixture", teamIdentifier: nil, codeHash: Data([1]))
        let validator = ScheduledComputerLiveValidator(identity: identity,
            process: { state.withLock { $0.process } },
            strict: { state.withLock { $0.strict += 1; if $0.changesDuringStrict { $0.process = second } } },
            live: { state.withLock { $0.live += 1 } })
        try validator.validateStrict()
        for _ in 0..<10 { try validator.validate() }
        XCTAssertEqual(state.withLock { $0.strict }, 1)
        XCTAssertEqual(state.withLock { $0.live }, 11)
        state.withLock { $0.process = second }
        try validator.validate(); try validator.validate()
        XCTAssertEqual(state.withLock { $0.strict }, 2, "A recycled PID with a new birth needs its own strict check")
        let fresh = ScheduledComputerLiveValidator(identity: identity,
            process: { state.withLock { $0.process } }, strict: { state.withLock { $0.strict += 1 } }, live: {})
        try fresh.validate()
        XCTAssertEqual(state.withLock { $0.strict }, 3, "A fresh run cannot inherit another run's check")
        // A process that is another one after every check never gets a receipt.
        let flipping = OSAllocatedUnfairLock(initialState: (process: first, strict: 0))
        let unstable = ScheduledComputerLiveValidator(identity: identity,
            process: { flipping.withLock { $0.process } },
            strict: { flipping.withLock { $0.strict += 1; $0.process = $0.process == first ? second : first } }, live: {})
        XCTAssertThrowsError(try unstable.validateStrict(), "A receipt is published only for a process that stayed through its check")
        XCTAssertThrowsError(try unstable.validate())
        XCTAssertEqual(flipping.withLock { $0.strict }, 6, "Three attempts each, never an endless wait")
        // One relaunch during a strict check: the new process gets its own.
        state.withLock { $0.process = first; $0.changesDuringStrict = true }
        try validator.validateStrict()
        XCTAssertEqual(state.withLock { $0.process }, second)
        XCTAssertEqual(state.withLock { $0.strict }, 5, "The interrupted check and the new process's own")
        state.withLock { $0.changesDuringStrict = false }
        try validator.validate()
        XCTAssertEqual(state.withLock { $0.strict }, 5)
    }

    @MainActor func testBuild293InstalledAppIdentityValidationLatency() async throws {
        let env = ProcessInfo.processInfo.environment
        guard let raw = env["LLMINI_BUILD293_IDENTITY_BENCHMARK"], let fixture = env["LLMINI_BUILD293_IDENTITY_FIXTURE"] else {
            throw XCTSkip("Explicit isolated identity benchmark required; no native action or OS permission")
        }
        let paths = ["/Applications/Safari.app", "/Applications/Google Chrome.app", fixture]
        let results = try await Task.detached(priority: .utility) { () throws -> [[String: Any]] in
            var results: [[String: Any]] = []
            for path in paths {
                let url = URL(fileURLWithPath: path).resolvingSymlinksInPath()
                guard let bundle = Bundle(url: url)?.bundleIdentifier else {
                    results.append(["path": path, "status": "not installed"]); continue
                }
                let identity = try ScheduledAppCodeIdentity.capture(applicationURL: url, bundleIdentifier: bundle)
                var full: [Double] = [], live: [Double] = []
                for sample in 0..<11 {
                    let start = ContinuousClock.now
                    try identity.validateResolution()
                    let boundary = ContinuousClock.now
                    try identity.validateLive()
                    let end = ContinuousClock.now
                    func milliseconds(_ duration: Duration) -> Double {
                        let parts = duration.components
                        return Double(parts.seconds) * 1_000 + Double(parts.attoseconds) / 1e15
                    }
                    if sample > 0 { full.append(milliseconds(start.duration(to: boundary))); live.append(milliseconds(boundary.duration(to: end))) }
                }
                func distribution(_ values: [Double]) -> [String: Any] {
                    let sorted = values.sorted()
                    return ["samplesMS": values, "medianMS": sorted[sorted.count/2], "p95MS": sorted[Int(ceil(Double(sorted.count)*0.95))-1], "maxMS": sorted.last!]
                }
                results.append(["path": url.path, "bundleID": bundle, "cdhash": identity.codeHash.map { String(format: "%02x", $0) }.joined(),
                    "liveProcessCount": NSRunningApplication.runningApplications(withBundleIdentifier: bundle).count,
                    "beforePerActionFullSealedCheck": distribution(full), "afterPerActionLiveCheck": distribution(live)])
            }
            return results
        }.value
        let data = try JSONSerialization.data(withJSONObject: ["results": results, "samples": 10, "warmup": 1,
            "scope": "identity checks only; closed Safari/Chrome have no live-guest sample; owned fixture measures live guest; no native action or AX access"], options: [.sortedKeys, .prettyPrinted])
        try data.write(to: URL(fileURLWithPath: raw), options: .withoutOverwriting)
        XCTAssertEqual(results.count, 3)
    }
}


extension ScheduledTaskAccessTests {
    func testBuild293ChangedAppExplainsUpdatesAndExplicitReallowCreatesFreshTaskOnlyGrant() async throws {
        let app = ScheduledComputerAppFixture(), selected = app.selection
        let f = try ScheduledTaskFixture(validateComputerIdentity: app.validate)
        let lane = try lane(f, grant: false, scheduledApp: app)
        let task = try await f.coordinator.create(.init(title: "Update recovery", instructions: "Inspect", firstRunAt: f.at(13,17,0),
            recurrence: .daily, destination: .thisChat, mode: .computer, computerSelection: selected), origin: .user, in: f.thread)
        let first = try XCTUnwrap(ScheduledComputerGrant.decode(task.computerGrantData))
        var stale = try XCTUnwrap(JSONSerialization.jsonObject(with: try XCTUnwrap(task.computerGrantData)) as? [String: Any])
        var identity = try XCTUnwrap(stale["identity"] as? [String: Any]); identity["codeHash"] = Data([0,1,2]).base64EncodedString(); stale["identity"] = identity
        task.computerGrantData = try JSONSerialization.data(withJSONObject: stale)
        try await f.coordinator.runNow(task)
        XCTAssertEqual(task.latestRun?.status, .skipped)
        let message = try XCTUnwrap(task.latestRun?.detail)
        XCTAssertTrue(message.contains("has changed since you allowed it for this task"))
        XCTAssertTrue(message.contains("after an update")); XCTAssertTrue(message.contains("Allow it again for this task"))
        XCTAssertTrue(message.contains(selected.app.applicationName))
        XCTAssertEqual(f.controls.loadingCalls, 0)
        try await f.coordinator.allowAppAccess(selected.app, mode: .accessibleText, task: task)
        let renewed = try XCTUnwrap(ScheduledComputerGrant.decode(task.computerGrantData))
        XCTAssertNotEqual(renewed.revision, first.revision)
        XCTAssertEqual(renewed.identity, selected.identity); XCTAssertEqual(renewed.taskID, task.id); XCTAssertEqual(renewed.ownerChatID, f.thread.id)
        XCTAssertNil(lane.runtime.computerApps.access(for: f.thread.runtimeDescriptor))
        f.controls.now = f.controls.now.addingTimeInterval(1)
        try await f.coordinator.runNow(task)
        XCTAssertEqual(task.latestRun?.status, .queued)
        XCTAssertEqual(task.latestRun?.computerGrantRevision, renewed.revision)
    }
}

private final class ScheduledTaskIdentityQueryGate: @unchecked Sendable {
    enum QueryError: Error { case expected, unexpectedQuery }
    struct Snapshot {
        var entered = 0
        var exited = 0
        var timedOut = 0
        var mainThreadEntries = 0
    }

    let entered = XCTestExpectation(description: "Scheduled task signing query entered")
    let codeHash: Data
    private let lock = NSLock()
    private let releaseGate = DispatchSemaphore(value: 0)
    private let fails: Bool
    private var state = Snapshot()

    init(fails: Bool = false, codeHash: Data = Data([1, 2, 3, 4])) {
        self.fails = fails
        self.codeHash = codeHash
    }

    var snapshot: Snapshot { lock.withLock { state } }
    func release() { releaseGate.signal() }

    func query(_ url: URL, _ bundle: String) throws -> ScheduledAppCodeIdentity {
        lock.withLock {
            state.entered += 1
            if Thread.isMainThread { state.mainThreadEntries += 1 }
        }
        entered.fulfill()
        defer { lock.withLock { state.exited += 1 } }
        // This fallback joins a broken route too; passing cases release the
        // worker themselves, after exercising the actual saved-store boundary.
        if releaseGate.wait(timeout: .now() + 5) == .timedOut {
            lock.withLock { state.timedOut += 1 }
        }
        if fails { throw QueryError.expected }
        return .init(applicationPath: url.path, bundleIdentifier: bundle,
                     signingIdentifier: "fixture.scheduled.safari", teamIdentifier: "FIXTURE", codeHash: codeHash)
    }
}

@MainActor
final class ScheduledTaskAppAccessPreparationTests: XCTestCase {
    private final class Permissions: ComputerPermissionProviding {
        func currentState() -> ComputerPermissionState { .init(screenCapture: true, accessibility: true) }
        func requestScreenCapture() -> Bool { true }
        func requestAccessibility() -> Bool { true }
    }

    @MainActor private final class Harness {
        let fixture: ScheduledTaskFixture
        let apps: ComputerAppCoordinator
        let lane: ScheduledTaskCoordinator.Lane
        let task: ScheduledTask
        let app: ComputerAppChoice

        init(gates: [ScheduledTaskIdentityQueryGate]) async throws {
            let f = try ScheduledTaskFixture()
            fixture = f
            let app = ComputerAppChoice(bundleIdentifier: "com.apple.Safari", applicationName: "Synthetic Safari")
            self.app = app
            let url = f.directory.appendingPathComponent("SyntheticSafari.app")
            let nextQuery = OSAllocatedUnfairLock(initialState: 0)
            let apps = ComputerAppCoordinator(permissions: Permissions(), appCatalog: { [app] },
                scheduledApplicationURL: { _ in url }, scheduledIdentityQuery: { url, bundle in
                    let index = nextQuery.withLock { index in
                        let result = index
                        index += 1
                        return result
                    }
                    guard gates.indices.contains(index) else { throw ScheduledTaskIdentityQueryGate.QueryError.unexpectedQuery }
                    return try gates[index].query(url, bundle)
                })
            self.apps = apps
            let engine = LLMEngine()
            lane = .init(runtime: RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor(), computerApps: apps),
                         controller: ChatController(persistence: f.store.persistence))
            f.controls.lane = lane
            task = try await f.coordinator.create(.init(title: "Task-only app grant", instructions: "Inspect the explicitly allowed app",
                firstRunAt: f.at(13, 17, 0), recurrence: .once, destination: .thisChat,
                mode: .computer, allowsSafariAccessDraft: true), origin: .user, in: f.thread)
        }

        func start(mode: ComputerAppObservationMode = .accessibleText) -> Task<Result<Void, Error>, Never> {
            Task { @MainActor in
                do {
                    try await fixture.coordinator.allowAppAccess(app, mode: mode, task: task)
                    return .success(())
                } catch { return .failure(error) }
            }
        }

        func close() async throws {
            await lane.controller.stopAndWait(using: lane.runtime)
            await apps.shutdown()
            await lane.runtime.engine.unload()
            try fixture.store.shutdown()
        }
    }

    private func assertJoined(_ gate: ScheduledTaskIdentityQueryGate,
                              file: StaticString = #filePath, line: UInt = #line) {
        let state = gate.snapshot
        XCTAssertEqual(state.entered, 1, file: file, line: line)
        XCTAssertEqual(state.exited, 1, "Task preparation must join its identity worker", file: file, line: line)
        XCTAssertEqual(state.timedOut, 0, "The test must release the worker before its fallback", file: file, line: line)
        XCTAssertEqual(state.mainThreadEntries, 0, file: file, line: line)
    }

    private func assertRejected(_ result: Result<Void, Error>,
                                file: StaticString = #filePath, line: UInt = #line) {
        if case .success = result {
            XCTFail("Invalidated preparation must not publish a scheduled task grant", file: file, line: line)
        }
    }

    private func assertSucceeded(_ result: Result<Void, Error>,
                                 file: StaticString = #filePath, line: UInt = #line) {
        if case .failure(let error) = result { XCTFail("Unexpected task grant refusal: \(error)", file: file, line: line) }
    }

    private func assertNoSavedGrant(_ h: Harness, file: StaticString = #filePath, line: UInt = #line) throws {
        XCTAssertNil(h.task.computerGrantData, file: file, line: line)
        let taskID = h.task.id
        let saved = try h.fixture.saved { context in
            try context.fetch(FetchDescriptor<ScheduledTask>()).first(where: { $0.id == taskID })?.computerGrantData
        }
        XCTAssertNil(saved, file: file, line: line)
        XCTAssertNil(h.apps.access(for: h.fixture.thread.runtimeDescriptor), file: file, line: line)
    }

    func testPreparedIdentityPersistsOnlyExactTaskGrant() async throws {
        let gate = ScheduledTaskIdentityQueryGate(), h = try await Harness(gates: [gate])
        let sibling = try await h.fixture.schedule("An unrelated task must receive no app authority")
        let operation = h.start()
        await fulfillment(of: [gate.entered], timeout: 3)
        XCTAssertNil(h.task.computerGrantData)
        gate.release()
        assertSucceeded(await operation.value)
        assertJoined(gate)
        let grant = try XCTUnwrap(ScheduledComputerGrant.decode(h.task.computerGrantData))
        XCTAssertEqual(grant.taskID, h.task.id)
        XCTAssertEqual(grant.ownerChatID, h.fixture.thread.id)
        XCTAssertEqual(grant.identity.codeHash, gate.codeHash)
        XCTAssertEqual(try grant.access.observationMode, .accessibleText)
        XCTAssertNil(sibling.computerGrantData)
        XCTAssertNil(h.apps.access(for: h.fixture.thread.runtimeDescriptor), "A task grant must not become ordinary chat access")
        let taskID = h.task.id
        let saved = try h.fixture.saved { context in
            try context.fetch(FetchDescriptor<ScheduledTask>()).first(where: { $0.id == taskID })?.computerGrantData
        }
        XCTAssertEqual(saved, h.task.computerGrantData, "An independent container must see the exact published grant")
        try await h.close()
    }

    func testFailedIdentityCannotPublishTaskGrant() async throws {
        let gate = ScheduledTaskIdentityQueryGate(fails: true), h = try await Harness(gates: [gate])
        let operation = h.start()
        await fulfillment(of: [gate.entered], timeout: 3)
        gate.release()
        let result = await operation.value
        assertRejected(result)
        if case .failure(let error) = result { XCTAssertTrue(error is ScheduledTaskIdentityQueryGate.QueryError) }
        assertJoined(gate)
        try assertNoSavedGrant(h)
        try await h.close()
    }

    func testCancelledTaskGrantPreparationJoinsWorker() async throws {
        let gate = ScheduledTaskIdentityQueryGate(), h = try await Harness(gates: [gate])
        let operation = h.start()
        await fulfillment(of: [gate.entered], timeout: 3)
        operation.cancel()
        let returned = expectation(description: "Cancellation cannot abandon the scheduled task identity worker")
        returned.isInverted = true
        let observer = Task { @MainActor in
            _ = await operation.value
            returned.fulfill()
        }
        await fulfillment(of: [returned], timeout: 0.1)
        XCTAssertEqual(gate.snapshot.exited, 0)
        gate.release()
        let result = await operation.value
        await observer.value
        assertRejected(result)
        if case .failure(let error) = result { XCTAssertTrue(error is CancellationError) }
        assertJoined(gate)
        try assertNoSavedGrant(h)
        try await h.close()
    }

    func testDeletedTaskCannotBeResurrectedByIdentityResult() async throws {
        let gate = ScheduledTaskIdentityQueryGate(), h = try await Harness(gates: [gate])
        let taskID = h.task.id
        let operation = h.start()
        await fulfillment(of: [gate.entered], timeout: 3)
        do { try h.fixture.coordinator.delete(h.task) }
        catch { XCTFail("Task deletion failed: \(error)") }
        gate.release()
        assertRejected(await operation.value)
        assertJoined(gate)
        XCTAssertFalse(h.fixture.coordinator.tasks.contains(where: { $0.id == taskID }))
        let savedIDs = try h.fixture.saved { try $0.fetch(FetchDescriptor<ScheduledTask>()).map(\.id) }
        XCTAssertFalse(savedIDs.contains(taskID))
        XCTAssertNil(h.apps.access(for: h.fixture.thread.runtimeDescriptor))
        try await h.close()
    }

    func testActualChatErasureCannotBeResurrectedByIdentityResult() async throws {
        let gate = ScheduledTaskIdentityQueryGate(), h = try await Harness(gates: [gate])
        let operation = h.start()
        await fulfillment(of: [gate.entered], timeout: 3)
        do {
            let outcome = try await h.fixture.store.deletePermanently([h.fixture.thread])
            XCTAssertEqual(outcome, .erased)
        } catch { XCTFail("Actual chat erasure failed: \(error)") }
        gate.release()
        assertRejected(await operation.value)
        assertJoined(gate)
        XCTAssertTrue(h.fixture.store.threads.isEmpty)
        XCTAssertTrue(h.fixture.coordinator.tasks.isEmpty)
        let counts = try h.fixture.saved { context in
            (try context.fetchCount(FetchDescriptor<ChatThread>()), try context.fetchCount(FetchDescriptor<ScheduledTask>()))
        }
        XCTAssertEqual(counts.0, 0)
        XCTAssertEqual(counts.1, 0)
        try await h.close()
    }

    func testOwnerModelRebindRejectsPendingTaskGrant() async throws {
        let gate = ScheduledTaskIdentityQueryGate(), h = try await Harness(gates: [gate])
        let replacement = try ChatModelChoice(model: h.fixture.syntheticModel(named: "Rebound owner model"), use: .single)
        let operation = h.start()
        await fulfillment(of: [gate.entered], timeout: 3)
        do { try h.fixture.store.saveModelChoice(replacement, for: h.fixture.thread, commit: {}) }
        catch { XCTFail("Owner model rebind failed: \(error)") }
        gate.release()
        assertRejected(await operation.value)
        assertJoined(gate)
        try assertNoSavedGrant(h)
        XCTAssertEqual(try ChatModelChoice.decode(h.fixture.thread.modelChoiceData), replacement)
        try await h.close()
    }

    func testTaskModelRebindRejectsPendingTaskGrant() async throws {
        let gate = ScheduledTaskIdentityQueryGate(), h = try await Harness(gates: [gate])
        let replacement = try ChatModelChoice(model: h.fixture.syntheticModel(named: "Rebound task model"), use: .single)
        let operation = h.start()
        await fulfillment(of: [gate.entered], timeout: 3)
        do {
            h.task.modelChoiceData = try JSONEncoder().encode(replacement)
            try h.fixture.store.saveLocalChanges()
        } catch { XCTFail("Task model rebind failed: \(error)") }
        gate.release()
        assertRejected(await operation.value)
        assertJoined(gate)
        try assertNoSavedGrant(h)
        XCTAssertEqual(try ChatModelChoice.decode(h.task.modelChoiceData), replacement)
        try await h.close()
    }

    func testRevokingPendingTaskGrantRejectsIdentityResult() async throws {
        let gate = ScheduledTaskIdentityQueryGate(), h = try await Harness(gates: [gate])
        let operation = h.start()
        await fulfillment(of: [gate.entered], timeout: 3)
        do { try h.fixture.coordinator.revokeAppAccess(h.task) }
        catch { XCTFail("Pending task grant revocation failed: \(error)") }
        gate.release()
        assertRejected(await operation.value)
        assertJoined(gate)
        try assertNoSavedGrant(h)
        try await h.close()
    }

    func testNewerTaskGrantPreparationSupersedesOlderRequest() async throws {
        let oldGate = ScheduledTaskIdentityQueryGate(codeHash: Data([1]))
        let newGate = ScheduledTaskIdentityQueryGate(codeHash: Data([2]))
        let h = try await Harness(gates: [oldGate, newGate])
        let old = h.start()
        await fulfillment(of: [oldGate.entered], timeout: 3)
        let newer = h.start(mode: .visual)
        await fulfillment(of: [newGate.entered], timeout: 3)
        newGate.release()
        let newerResult = await newer.value
        oldGate.release()
        let oldResult = await old.value
        assertSucceeded(newerResult)
        assertRejected(oldResult)
        assertJoined(oldGate)
        assertJoined(newGate)
        let grant = try XCTUnwrap(ScheduledComputerGrant.decode(h.task.computerGrantData))
        XCTAssertEqual(grant.identity.codeHash, newGate.codeHash)
        XCTAssertEqual(try grant.access.observationMode, .visual)
        XCTAssertNil(h.apps.access(for: h.fixture.thread.runtimeDescriptor))
        let taskID = h.task.id
        let saved = try h.fixture.saved { context in
            try context.fetch(FetchDescriptor<ScheduledTask>()).first(where: { $0.id == taskID })?.computerGrantData
        }
        XCTAssertEqual(saved, h.task.computerGrantData)
        try await h.close()
    }

    func testSchedulerWaitForPreparationJoinsPendingTaskIdentity() async throws {
        let gate = ScheduledTaskIdentityQueryGate(), h = try await Harness(gates: [gate])
        let operation = h.start()
        await fulfillment(of: [gate.entered], timeout: 3)
        let returned = expectation(description: "Scheduler preparation wait includes task app identity work")
        returned.isInverted = true
        let waiter = Task { @MainActor in
            await h.fixture.coordinator.waitForPreparation()
            XCTAssertEqual(gate.snapshot.exited, 1)
            returned.fulfill()
        }
        await fulfillment(of: [returned], timeout: 0.1)
        gate.release()
        assertSucceeded(await operation.value)
        await waiter.value
        assertJoined(gate)
        XCTAssertNotNil(h.task.computerGrantData)
        try await h.close()
    }

    func testChangedLaneOrSelectedModelRejectsPendingTaskGrant() async throws {
        for changesLane in [false, true] {
            let gate = ScheduledTaskIdentityQueryGate(), h = try await Harness(gates: [gate])
            let replacementEngine = LLMEngine()
            let replacementLane = ScheduledTaskCoordinator.Lane(
                runtime: RuntimeCoordinator(engine: replacementEngine, runSupervisor: RunSupervisor(), computerApps: h.apps),
                controller: ChatController(persistence: h.fixture.store.persistence))
            let operation = h.start()
            await fulfillment(of: [gate.entered], timeout: 3)
            if changesLane { h.fixture.controls.lane = replacementLane }
            else { h.fixture.controls.model = h.fixture.syntheticModel(named: "Changed live selected model") }
            gate.release()
            assertRejected(await operation.value)
            assertJoined(gate)
            try assertNoSavedGrant(h)
            await replacementLane.controller.stopAndWait(using: replacementLane.runtime)
            await replacementEngine.unload()
            try await h.close()
        }
    }
}


extension ScheduledTaskAppAccessPreparationTests {
    func testSameModelLosingVisionDuringIdentityQueryCannotPublishVisualGrant() async throws {
        let gate = ScheduledTaskIdentityQueryGate(), h = try await Harness(gates: [gate])
        func model(vision: Bool) -> DiscoveredModel {
            DiscoveredModel(inspection: .init(
                canonicalURL: h.fixture.directory.appendingPathComponent("SameVisualModel"),
                format: .mlxSafetensors, architecture: "qwen3_5", kind: .llm,
                capabilities: .init(visionInput: vision ? .declared : .unknown, toolCalling: .declared),
                weightLayout: .single("model.safetensors"), sizeBytes: 1,
                incompatibilities: [], preOpensThinking: false, directEntryCount: 1, isModelPackage: true))
        }
        h.fixture.controls.model = model(vision: true)
        let operation = h.start(mode: .visual)
        await fulfillment(of: [gate.entered], timeout: 3)
        let previous = h.fixture.controls.model
        h.fixture.controls.model = model(vision: false)
        XCTAssertEqual(previous?.id, h.fixture.controls.model?.id)
        XCTAssertEqual(previous?.isLoadable, h.fixture.controls.model?.isLoadable)
        gate.release()
        assertRejected(await operation.value)
        assertJoined(gate)
        try assertNoSavedGrant(h)
        try await h.close()
    }
}


@MainActor
private func XCTAssertThrowsErrorAsync<Value>(
    _ expression: @autoclosure () async throws -> Value,
    file: StaticString = #filePath, line: UInt = #line,
    _ errorHandler: (Error) -> Void = { _ in }
) async {
    do { _ = try await expression(); XCTFail("Expected the operation to throw", file: file, line: line) }
    catch { errorHandler(error) }
}

@MainActor
private func XCTAssertNoThrowAsync<Value>(
    _ expression: @autoclosure () async throws -> Value,
    file: StaticString = #filePath, line: UInt = #line
) async {
    do { _ = try await expression() }
    catch { XCTFail("Unexpected error: \(error)", file: file, line: line) }
}

/// SEC1 item 1: a schedule the model created never raises its chat's access
/// above what the chat has now, and its approval binds what was validated.
extension ScheduledTaskAccessTests {
    private func sec1AgentChat(_ f: ScheduledTaskFixture, _ mode: ProjectAccessMode,
                               _ workspace: WorkspaceAccessMode) throws {
        let project = f.directory.appendingPathComponent("Project", isDirectory: true)
        try FileManager.default.createDirectory(at: project, withIntermediateDirectories: true)
        try f.store.authorizeProjectRoot(WorkspaceRootValidator.validatedSelectedDirectory(project), for: f.thread,
            projectAccessMode: mode, workspaceAccessMode: workspace)
        XCTAssertTrue(f.thread.agentMode)
    }

    private func sec1ModelTask(_ f: ScheduledTaskFixture) async throws -> ScheduledTask {
        try await f.coordinator.create(.init(title: "Nightly", instructions: "Run the tests",
            firstRunAt: f.at(13, 17, 0), recurrence: .once, destination: .thisChat), origin: .agent, in: f.thread)
    }

    func testSec1LoweringTheChatAfterAModelScheduleKeepsTheOccurrenceAtTheLowerAccess() async throws {
        let f = try ScheduledTaskFixture(), lane = try lane(f, grant: false)
        try sec1AgentChat(f, .allowCommands, .fullAccessAndCommands)
        let task = try await sec1ModelTask(f)
        XCTAssertEqual(try ScheduledTaskAccessConfiguration.decode(task.accessConfigurationData)?.workspaceAccess,
                       .fullAccessAndCommands)
        try f.store.updateChatSettings(f.thread, operation: "lower to Ask") { ProjectAccessPolicy.apply(.askBeforeChanges, to: $0) }
        let lowered = f.thread.workspaceAccessMode
        XCTAssertNotEqual(lowered, .fullAccessAndCommands)
        await f.coordinator.materializeDueTasks(now: f.at(13, 17, 0, 1))
        await f.coordinator.startQueuedRuns(now: f.at(13, 17, 0, 2))
        let run = try XCTUnwrap(task.latestRun)
        XCTAssertNotEqual(run.status, .failed, run.detail ?? "")
        XCTAssertEqual(ProjectAccessPolicy.intent(for: f.thread), .askBeforeChanges, "The chat stays at Ask")
        XCTAssertEqual(f.thread.workspaceAccessMode, lowered)
        let frozen = try XCTUnwrap(ScheduledTaskAccessConfiguration.decode(run.accessConfigurationData))
        XCTAssertEqual(frozen.projectAccess, ProjectAccessMode.askBeforeChanges.rawValue, "The occurrence runs at Ask")
        XCTAssertEqual(frozen.workspaceAccess, lowered)
        XCTAssertTrue(frozen.matches(f.thread))
        try ScheduledRequestPolicy.validateAccess(try XCTUnwrap(f.thread.sortedQueuedTurns.first), runtime: lane.runtime)
        XCTAssertEqual(try ScheduledTaskAccessConfiguration.decode(task.accessConfigurationData)?.workspaceAccess,
                       .fullAccessAndCommands, "The task itself is not rewritten")
    }

    func testSec1RaisingTheChatAfterAModelScheduleRunsWithWhatTheTaskStored() async throws {
        let f = try ScheduledTaskFixture(), lane = try lane(f, grant: false)
        try sec1AgentChat(f, .askBeforeChanges, .askEveryTime)
        let task = try await sec1ModelTask(f)
        try f.store.updateChatSettings(f.thread, operation: "raise to Full access") { ProjectAccessPolicy.apply(.allowCommands, to: $0) }
        await f.coordinator.materializeDueTasks(now: f.at(13, 17, 0, 1))
        await f.coordinator.startQueuedRuns(now: f.at(13, 17, 0, 2))
        let run = try XCTUnwrap(task.latestRun)
        XCTAssertNotEqual(run.status, .failed, run.detail ?? "")
        XCTAssertEqual(run.accessConfigurationData, task.accessConfigurationData)
        XCTAssertEqual(ProjectAccessPolicy.intent(for: f.thread), .askBeforeChanges)
        XCTAssertEqual(f.thread.workspaceAccessMode, .askEveryTime)
        try ScheduledRequestPolicy.validateAccess(try XCTUnwrap(f.thread.sortedQueuedTurns.first), runtime: lane.runtime)
    }

    func testSec1AModelScheduleDoesNotReattachAFolderTheChatNoLongerHas() async throws {
        let f = try ScheduledTaskFixture()
        _ = try lane(f, grant: false)
        try sec1AgentChat(f, .allowCommands, .fullAccessAndCommands)
        let task = try await sec1ModelTask(f)
        try f.store.updateProjectPath(nil, for: f.thread)
        await f.coordinator.materializeDueTasks(now: f.at(13, 17, 0, 1))
        await f.coordinator.startQueuedRuns(now: f.at(13, 17, 0, 2))
        let run = try XCTUnwrap(task.latestRun)
        XCTAssertEqual(run.status, .failed)
        XCTAssertTrue(run.detail?.hasPrefix("Not run: this chat's folder or access changed") == true, run.detail ?? "")
        XCTAssertNil(f.thread.projectPath)
        XCTAssertNotEqual(f.thread.workspaceAccessMode, .fullAccessAndCommands)
    }

    func testSec1AnAccessChangeWhileTheScheduleApprovalIsOpenRefusesTheSave() async throws {
        let f = try ScheduledTaskFixture()
        try sec1AgentChat(f, .allowCommands, .fullAccessAndCommands)
        let service = try f.coordinator.toolService(for: f.thread)
        let draft = ScheduledTaskDraft(title: "Nightly", instructions: "Run the tests", firstRunAt: f.at(13, 17, 0),
                                       recurrence: .once, destination: .thisChat, creationCallID: UUID())
        try await service.preflight(draft)
        try f.store.updateChatSettings(f.thread, operation: "lower to Ask") { ProjectAccessPolicy.apply(.askBeforeChanges, to: $0) }
        do { _ = try await service.schedule(draft); XCTFail("A save after an access change succeeded") }
        catch { XCTAssertEqual("\(error)", "accessChangedDuringApproval") }
        XCTAssertTrue(f.coordinator.tasks(ownedBy: f.thread).isEmpty)
        // Without the validated snapshot nothing is saved either.
        let unapproved = ScheduledTaskDraft(title: "Nightly", instructions: "Run the tests", firstRunAt: f.at(13, 17, 0),
                                            recurrence: .once, destination: .thisChat, creationCallID: UUID())
        do { _ = try await service.schedule(unapproved); XCTFail("A save without preflight succeeded") }
        catch { XCTAssertEqual("\(error)", "accessChangedDuringApproval") }
        // The same chat, unchanged since preflight, saves what was validated.
        try await service.preflight(unapproved)
        let receipt = try await service.schedule(unapproved)
        let saved = try XCTUnwrap(f.coordinator.tasks(ownedBy: f.thread).first { $0.id == receipt.id })
        XCTAssertEqual(try ScheduledTaskAccessConfiguration.decode(saved.accessConfigurationData)?.projectAccess,
                       ProjectAccessMode.askBeforeChanges.rawValue)
    }
}
