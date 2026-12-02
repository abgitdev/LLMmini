import AppKit
import os
import SwiftData
import SwiftUI
import XCTest
@testable import LLMini

/// What the scheduled-task card sets beyond a model and a folder: the six
/// modes of the composer, thinking and its limit, the context cap; and what
/// the card, the list, the chat and the queue say. Everything runs on an
/// isolated store with a fixed clock; no model is loaded.

private let english = Locale(identifier: "en_US")

private func plain(_ text: String) -> String {
    text.replacingOccurrences(of: "\u{202F}", with: " ").replacingOccurrences(of: "\u{00A0}", with: " ")
}

private struct CardFixtureRefusal: LocalizedError {
    var errorDescription: String? { "Card fixture refused loading." }
}

/// The decisions, checked as values.
final class ScheduledTaskCardPolicyTests: XCTestCase {
    private var calendar: Calendar {
        var calendar = Calendar(identifier: .gregorian)
        calendar.timeZone = TimeZone(identifier: "Asia/Manila")!
        return calendar
    }
    private var copy: ScheduledTaskCopy { .init(language: english, calendar: calendar) }

    private func date(_ day: Int, _ hour: Int, _ minute: Int) -> Date {
        calendar.date(from: DateComponents(year: 2026, month: 11, day: day, hour: hour, minute: minute))!
    }
    private var now: Date { date(22, 23, 0) }

    @MainActor
    func testTheCardOffersTheComposersSixModesWithTheirLines() {
        XCTAssertEqual(ScheduledTaskMode.allCases.map(\.rawValue), ComposerWorkMode.allCases.map(\.rawValue),
                       "The card has the composer's modes, in the composer's order")
        for mode in ScheduledTaskMode.allCases {
            XCTAssertEqual(mode.composerMode.rawValue, mode.rawValue)
            XCTAssertEqual(copy.title(mode), mode.composerMode.titleKey, "\(mode)")
            XCTAssertEqual(copy.detail(mode), mode.composerMode.detailKey, "\(mode)")
            XCTAssertEqual(mode.usesProjectFolder, mode == .agent)
            XCTAssertEqual(mode.modelUse, mode == .documents ? .retrievalText : .single)
        }
        let options = ScheduledTaskMode.allCases.map {
            LLMiniDialogSelect<ScheduledTaskMode>.Option(value: $0, title: copy.title($0), subtitle: copy.detail($0),
                                                        isEnabled: $0 != .documents)
        }
        let items = LLMiniDialogSelect<ScheduledTaskMode>.menuItems(options, selection: .council) { _ in }
        XCTAssertEqual(items.map(\.title), ["Chat", "Agent", "Computer", "Council", "Compare", "Documents"])
        XCTAssertEqual(items.map(\.subtitle), [
            "Answer without tools.", "Work in a project folder.", "Read and control an allowed app.",
            "Expert drafts, Critic reviews, Chair answers.", "Compare answers from two local models.",
            "Ask about files in chosen folders.",
        ])
        XCTAssertEqual(items.map(\.isOn), [false, false, false, true, false, false])
        XCTAssertEqual(items.map(\.isEnabled), [true, true, true, true, true, false])
    }

    @MainActor
    func testTheModeMenuShowsEachLineUnderItsMode() {
        let menu = LLMiniMenuPresenter().menu(for: [
            .init(title: "Council", subtitle: "Expert drafts, Critic reviews, Chair answers.", isOn: true),
            .init(title: "Documents", subtitle: "Documents is unavailable.", isEnabled: false),
        ])
        XCTAssertEqual(menu.items.map(\.title), ["Council", "Documents"])
        XCTAssertEqual(menu.items.map(\.subtitle), ["Expert drafts, Critic reviews, Chair answers.", "Documents is unavailable."])
        XCTAssertEqual(menu.items.map(\.isEnabled), [true, false])
        XCTAssertEqual(menu.items[0].state, .on)
    }

    func testSettingsKeepOnlyWhatTheirModeNeeds() throws {
        var settings = ScheduledTaskRunSettings()
        XCTAssertTrue(settings.isEmpty)
        XCTAssertNil(try settings.encoded(), "A task that sets nothing stores nothing")
        XCTAssertNil(try ScheduledTaskRunSettings.decode(nil))

        settings.thinking = ReasoningStrength.high.rawValue
        settings.reasoningLimit = 4_096
        settings.contextCapTokens = 32_768
        settings.council = .init(expert: "general-expert", critic: "critical-reviewer", chair: "synthesis-chair")
        let chat = try settings.normalized(for: .chat)
        XCTAssertEqual(chat.thinkingStrength, .high)
        XCTAssertEqual(chat.reasoningLimit, 4_096)
        XCTAssertEqual(chat.contextCapTokens, 32_768)
        XCTAssertNil(chat.council, "Roles belong to a Council task only")
        XCTAssertEqual(try ScheduledTaskRunSettings.decode(try chat.encoded()), chat)

        XCTAssertEqual(try ScheduledTaskRunSettings().normalized(for: .council).council, .standard,
                       "A Council task without chosen roles has the standard three")
        XCTAssertEqual(try settings.normalized(for: .council).council, settings.council)

        XCTAssertThrowsError(try settings.normalized(for: .comparison)) {
            XCTAssertEqual($0 as? ScheduledTaskError, .comparisonNeedsSecondModel)
        }
        XCTAssertThrowsError(try settings.normalized(for: .documents)) {
            XCTAssertEqual($0 as? ScheduledTaskError, .documentsNeedFolder)
        }
        settings.documents = .init(path: "/tmp/notes", bookmark: Data([1, 2, 3]))
        XCTAssertEqual(try settings.normalized(for: .documents).documents?.path, "/tmp/notes")
        XCTAssertNil(try settings.normalized(for: .agent).documents)

        let changes: [(inout ScheduledTaskRunSettings) -> Void] = [
            { $0.thinking = "enormous" },
            { $0.reasoningLimit = 12 },
            { $0.reasoningLimit = -2 },
            { $0.contextCapTokens = -1 },
            { $0.council = .init(expert: "../x", critic: "critical-reviewer", chair: "synthesis-chair") },
        ]
        for change in changes {
            var invalid = ScheduledTaskRunSettings()
            change(&invalid)
            XCTAssertThrowsError(try invalid.normalized(for: .council)) {
                XCTAssertEqual($0 as? ScheduledTaskError, .invalidRunSettings)
            }
        }
        for limit in [ReasoningBudgetPolicy.automaticLimit, ReasoningBudgetPolicy.unlimited, 2_048, 8_192] {
            var valid = ScheduledTaskRunSettings()
            valid.reasoningLimit = limit
            XCTAssertEqual(try valid.normalized(for: .agent).reasoningLimit, limit)
        }
        XCTAssertThrowsError(try ScheduledTaskRunSettings.decode(Data("{\"version\":2}".utf8))) {
            XCTAssertEqual($0 as? ScheduledTaskError, .invalidRunSettings)
        }
    }

    func testTheRunsOwnLimitHoldsOnlyInsideItsRun() async throws {
        let defaults = MemoryOnlyTestDefaults()
        defaults.set(8_192, forKey: ReasoningBudgetPolicy.limitKey)
        XCTAssertEqual(ReasoningBudgetPolicy.effectiveLimit(defaults), 8_192)
        XCTAssertEqual(ReasoningBudgetPolicy.chatTokens(thinkingEnabled: true, defaults: defaults), 8_192)
        ReasoningRunLimit.$current.withValue(2_048) {
            XCTAssertEqual(ReasoningBudgetPolicy.effectiveLimit(defaults), 2_048)
            XCTAssertEqual(ReasoningBudgetPolicy.chatTokens(thinkingEnabled: true, defaults: defaults), 2_048,
                           "A scheduled run reasons with its task's limit")
            XCTAssertNil(ReasoningBudgetPolicy.chatTokens(thinkingEnabled: false, defaults: defaults))
        }
        ReasoningRunLimit.$current.withValue(ReasoningBudgetPolicy.automaticLimit) {
            XCTAssertNil(ReasoningBudgetPolicy.chatTokens(thinkingEnabled: true, defaults: defaults),
                         "A task set to Automatic is not bound by the limit chosen in the composer")
        }
        XCTAssertEqual(ReasoningBudgetPolicy.chatTokens(thinkingEnabled: true, defaults: defaults), 8_192,
                       "Every other run keeps the limit chosen in the composer")

        let seen = OSAllocatedUnfairLock(initialState: [Int?]())
        let operation: RunSupervisor.Operation = { _ in seen.withLock { $0.append(ReasoningRunLimit.current) } }
        let id = RunSupervisor.RunID._forTesting()
        try await ReasoningRunLimit.scoped(4_096, operation)(id)
        try await ReasoningRunLimit.scoped(nil, operation)(id)
        XCTAssertEqual(seen.withLock { $0 }, [4_096, nil])
    }

    func testTheContextRowOffersAutoAndTheSizesBelowTheModelsWindow() {
        let sizes = [2_048, 4_096, 8_192, 16_384, 32_768, 65_536, 131_072]
        XCTAssertEqual(ScheduledContextPolicy.choices(modelChoices: sizes, selected: 32_768), [0, 2_048, 4_096, 8_192, 16_384],
                       "The cap only lowers the window; raising it stays with the model's memory controls")
        XCTAssertEqual(ScheduledContextPolicy.choices(modelChoices: sizes, selected: 131_072),
                       [0, 2_048, 4_096, 8_192, 16_384, 32_768, 65_536])
        XCTAssertEqual(ScheduledContextPolicy.choices(modelChoices: [], selected: 8_192), [0])
        XCTAssertEqual(ScheduledContextPolicy.choices(model: nil), [0])
        XCTAssertNil(ScheduledContextPolicy.automatic(model: nil))
        XCTAssertEqual(ScheduledContextPolicy.resolved(16_384, choices: [0, 8_192, 16_384]), 16_384)
        XCTAssertEqual(ScheduledContextPolicy.resolved(65_536, choices: [0, 8_192, 16_384]), 0,
                       "A cap the model no longer offers reads as Auto")

        XCTAssertEqual(copy.title(contextCap: 0, automatic: 131_072), "Auto · 128K")
        XCTAssertEqual(copy.title(contextCap: 0, automatic: nil), "Auto")
        XCTAssertEqual(copy.title(contextCap: 32_768, automatic: 131_072), "32K")
        XCTAssertEqual(copy.title(contextCap: 32_768, automatic: 131_072), ContextMeterPresentation.compact(32_768),
                       "The numbers read as the composer's context meter writes them")
    }

    func testThinkingReadsAsItsLevelAndItsLimit() {
        XCTAssertEqual(copy.thinking(.medium, binary: false, limit: 4_096), "Medium · 4K")
        XCTAssertEqual(copy.thinking(.high, binary: false, limit: ReasoningBudgetPolicy.unlimited), "High · No limit")
        XCTAssertEqual(copy.thinking(.medium, binary: false, limit: ReasoningBudgetPolicy.automaticLimit), "Medium")
        XCTAssertEqual(copy.thinking(.medium, binary: false, limit: nil), "Medium")
        XCTAssertEqual(copy.thinking(.none, binary: false, limit: 4_096), "Off", "A model that does not think has no limit to name")
        XCTAssertEqual(copy.thinking(.medium, binary: true, limit: nil), "On")
        XCTAssertEqual(copy.thinking(.none, binary: true, limit: nil), "Off")
        XCTAssertEqual(copy.title(reasoningLimit: ReasoningBudgetPolicy.automaticLimit), "Automatic")
        XCTAssertEqual(copy.title(reasoningLimit: 2_048), "2K")
    }

    @MainActor
    func testTheThinkingWellChoosesLevelAndLimitFromOneMenu() {
        let levels: [LLMiniDialogSelect<ReasoningStrength>.Option] = [.none, .low, .medium, .high].map {
            .init(value: $0, title: copy.title($0))
        }
        let limits = ReasoningBudgetPolicy.limitChoices(including: 4_096).map {
            LLMiniDialogSelect<Int>.Option(value: $0, title: copy.title(reasoningLimit: $0))
        }
        XCTAssertEqual(ScheduledThinkingSelect.value(levels: levels, level: .medium, limits: limits, limit: 4_096), "Medium · 4K")
        XCTAssertEqual(ScheduledThinkingSelect.value(levels: levels, level: .none, limits: limits, limit: 4_096), "Off")
        XCTAssertEqual(ScheduledThinkingSelect.value(levels: levels, level: .high, limits: [], limit: 4_096), "High")
        XCTAssertNil(ScheduledThinkingSelect.value(levels: [], level: .medium, limits: limits, limit: 4_096),
                     "A model without a control has nothing to choose")

        var level = ReasoningStrength.medium, limit = 4_096
        let items = ScheduledThinkingSelect.menuItems(levels: levels, level: level, limits: limits, limit: limit,
            limitHeading: "Reasoning limit", chooseLevel: { level = $0 }, chooseLimit: { limit = $0 })
        let menu = LLMiniMenuPresenter().menu(for: items)
        XCTAssertEqual(menu.items.map(\.title),
                       ["Off", "Low", "Medium", "High", "", "Reasoning limit", "Automatic", "2K", "4K", "8K", "No limit"])
        XCTAssertEqual(menu.items.map { $0.state == .on },
                       [false, false, true, false, false, false, false, false, true, false, false])
        XCTAssertFalse(menu.items[5].isEnabled, "The heading is not a choice")
        menu.performActionForItem(at: 3)
        menu.performActionForItem(at: 7)
        XCTAssertEqual(level, .high)
        XCTAssertEqual(limit, 2_048)
        XCTAssertEqual(ScheduledThinkingSelect.menuItems(levels: levels, level: .low, limits: [], limit: 0,
            limitHeading: "Reasoning limit", chooseLevel: { _ in }, chooseLimit: { _ in }).count, 4,
            "Without a limit to follow the menu is the levels alone")
    }

    func testThePassedTimeHoldsTheMainButtonUnlessTheScheduleIsKept() {
        let tolerance = ScheduledTaskLimits.pastTolerance
        XCTAssertTrue(ScheduledTaskEditPolicy.blocksPastTime(firstRun: now.addingTimeInterval(-600), now: now, keepsSchedule: false))
        XCTAssertFalse(ScheduledTaskEditPolicy.blocksPastTime(firstRun: now.addingTimeInterval(-600), now: now, keepsSchedule: true),
                       "An edit that leaves the time of an ended task alone can still be saved")
        XCTAssertFalse(ScheduledTaskEditPolicy.blocksPastTime(firstRun: now.addingTimeInterval(600), now: now, keepsSchedule: false))
        XCTAssertFalse(ScheduledTaskEditPolicy.blocksPastTime(firstRun: now.addingTimeInterval(-tolerance + 1), now: now, keepsSchedule: false),
                       "The scheduler's own tolerance: a minute ago still counts as now")
        XCTAssertTrue(ScheduledTaskEditPolicy.blocksPastTime(firstRun: now.addingTimeInterval(-tolerance - 1), now: now, keepsSchedule: false))
    }

    func testTheSentenceOfAPassedTimeSaysAgainOnlyForATaskThatRan() {
        var input = ScheduledTaskSummary.Input(firstRun: date(22, 20, 0), recurrence: .once, destination: .thisChat, mode: .chat)
        input.hasRun = false
        var summary = ScheduledTaskSummary.make(input, now: now, copy: copy)
        XCTAssertEqual(summary.sentence, "This time has passed. Choose a later time.")
        XCTAssertEqual(summary.note, "")
        input.hasRun = true
        summary = ScheduledTaskSummary.make(input, now: now, copy: copy)
        XCTAssertEqual(summary.sentence, "This time has passed. Choose a later time to run the task again.")
    }

    func testTheSentenceNamesThinkingAndWhatEachModeNeeds() {
        func sentence(_ change: (inout ScheduledTaskSummary.Input) -> Void) -> ScheduledTaskSummary {
            var input = ScheduledTaskSummary.Input(firstRun: date(23, 4, 0), recurrence: .once, destination: .thisChat,
                                                   mode: .agent, modelName: "Agents-A1-4bit", folderName: "a1-4bit",
                                                   access: .allowCommands)
            change(&input)
            return ScheduledTaskSummary.make(input, now: now, copy: copy)
        }
        XCTAssertEqual(plain(sentence { $0.thinking = "Medium · 4K" }.sentence),
            "Runs tomorrow at 4:00 AM, in 5 h, in this chat: Agent mode with Agents-A1-4bit, full access to a1-4bit, thinking: Medium · 4K.")
        XCTAssertEqual(plain(sentence { $0.thinking = "Off"; $0.mode = .chat; $0.folderName = nil }.sentence),
            "Runs tomorrow at 4:00 AM, in 5 h, in this chat: Chat mode with Agents-A1-4bit, thinking: Off.")
        XCTAssertEqual(plain(sentence { $0.mode = .council; $0.folderName = nil }.sentence),
            "Runs tomorrow at 4:00 AM, in 5 h, in this chat: Council mode with Agents-A1-4bit.")
        let compare = sentence { $0.mode = .comparison; $0.folderName = nil; $0.secondModelName = "Qwen3.8-27B-4bit" }
        XCTAssertEqual(plain(compare.sentence),
            "Runs tomorrow at 4:00 AM, in 5 h, in this chat: Compare mode with Agents-A1-4bit and Qwen3.8-27B-4bit.")
        XCTAssertEqual(compare.note, "LLMmini has to be open. This Mac stays awake until then.",
                       "Only Agent and Computer can ask for an approval")
        XCTAssertEqual(plain(sentence { $0.mode = .documents; $0.folderName = "Contracts"; $0.destination = .newChat }.sentence),
            "Runs tomorrow at 4:00 AM, in 5 h, in a new chat each time: Documents mode with Agents-A1-4bit, answers from Contracts.")
        XCTAssertTrue(sentence { _ in }.note.hasSuffix("Approvals still wait in the chat."))
        XCTAssertTrue(sentence { $0.mode = .computer; $0.appName = "Safari" }.note.hasSuffix("Approvals still wait in the chat."))
    }

    func testATaskPlannedAgainShowsItsNextTimeAndItsLastRunAfterIt() {
        func row(_ facts: ScheduledTaskRowFacts) -> (String, String?, ScheduledTaskRowAction) {
            let status = ScheduledTaskRowPolicy.status(facts)
            let last = ScheduledTaskRowPolicy.lastOutcome(facts)
                .map { ScheduledTaskRowPolicy.lastOutcomeText($0, now: now, copy: copy) }
            return (ScheduledTaskRowPolicy.text(status, now: now, copy: copy), last,
                    ScheduledTaskRowPolicy.action(status, state: facts.state))
        }
        // A one-time task whose run was stopped, then given a new time.
        var result = row(.init(state: .active, nextRunAt: date(23, 4, 0),
                               latest: .init(status: .cancelled, reachedChat: true)))
        XCTAssertEqual(result.0, "in 5 h", "A task that is scheduled again says when")
        XCTAssertEqual(result.1, "last run: Cancelled")
        XCTAssertEqual(result.2, .runNow)

        result = row(.init(state: .active, nextRunAt: date(23, 4, 0),
                           latest: .init(status: .failed, plan: .init(step: 8, total: 12), reachedChat: true)))
        XCTAssertEqual(result.0, "in 5 h")
        XCTAssertEqual(result.1, "last run: Failed at step 8 of 12")
        result = row(.init(state: .active, nextRunAt: date(23, 4, 0),
                           latest: .init(status: .cancelled, reachedChat: false)))
        XCTAssertEqual(result.1, "last run: Cancelled", "After the state the last run is said shortly")
        result = row(.init(state: .active, nextRunAt: date(23, 4, 0), latest: .init(status: .missed)))
        XCTAssertEqual(result.1, "last run: Missed")
        result = row(.init(state: .active, nextRunAt: date(23, 4, 0),
                           latest: .init(status: .failed, reachedChat: false, neededLoadConfirmation: true)))
        XCTAssertEqual(result.1, "last run: Failed to start")
        result = row(.init(state: .paused, nextRunAt: date(23, 4, 0), latest: .init(status: .incomplete, reachedChat: true)))
        XCTAssertEqual(result.0, "Paused")
        XCTAssertEqual(result.1, "last run: Incomplete")

        // A completed run needs no second look, and a run in progress is the state itself.
        result = row(.init(state: .active, nextRunAt: date(23, 4, 0), latest: .init(status: .completed, reachedChat: true)))
        XCTAssertEqual(result.0, "in 5 h")
        XCTAssertNil(result.1)
        let running = ScheduledTaskRowFacts.Run(status: .running, reachedChat: true)
        result = row(.init(state: .active, nextRunAt: date(23, 4, 0), open: running, latest: running))
        XCTAssertEqual(result.0, "Running")
        XCTAssertNil(result.1)

        // A task that ended still shows what became of it, once.
        result = row(.init(state: .finished, latest: .init(status: .cancelled, reachedChat: true)))
        XCTAssertEqual(result.0, "Cancelled")
        XCTAssertNil(result.1)
        result = row(.init(state: .active, nextRunAt: date(23, 4, 0), needsAppAccess: true,
                           latest: .init(status: .skipped)))
        XCTAssertEqual(result.0, "Needs app access")
        XCTAssertEqual(result.1, "last run: Skipped")
    }

    func testARunPausedForAnApprovalSaysSoOnItsRow() {
        var open = ScheduledTaskRowFacts.Run(status: .paused, reachedChat: true)
        var status = ScheduledTaskRowPolicy.status(.init(state: .finished, open: open, latest: open))
        XCTAssertEqual(status, .pausedInChat)
        open.parkedForApproval = true
        status = ScheduledTaskRowPolicy.status(.init(state: .finished, open: open, latest: open))
        XCTAssertEqual(status, .pausedForApproval)
        XCTAssertEqual(ScheduledTaskRowPolicy.text(status, now: now, copy: copy), "Paused · needs your approval in its chat")
        XCTAssertEqual(ScheduledTaskRowPolicy.action(status, state: .finished), .openChat)
        XCTAssertEqual(ScheduledTaskRowPolicy.mark(status), .waitingForUser)

        XCTAssertNil(ScheduledApprovalPark.detail(nil, parked: false))
        XCTAssertEqual(ScheduledApprovalPark.detail(nil, parked: true), ScheduledApprovalPark.storageToken)
        let stored = ScheduledApprovalPark.detail("Paused by the user.", parked: true)
        XCTAssertEqual(stored, "Paused by the user. " + ScheduledApprovalPark.storageToken)
        XCTAssertTrue(ScheduledApprovalPark.isNoted(in: stored))
        XCTAssertEqual(ScheduledApprovalPark.detail(stored, parked: true), stored, "The note is written once")
        XCTAssertEqual(ScheduledApprovalPark.detail(stored, parked: false), "Paused by the user.")
        XCTAssertEqual(ScheduledApprovalPark.displayed(stored ?? ""), "Paused by the user. " + ScheduledApprovalPark.userNote)
        XCTAssertFalse(ScheduledApprovalPark.displayed(stored ?? "").contains("[["))
    }

    func testOnlyAScheduledRunInAnotherChatGivesWayToADueTask() {
        let holder = UUID(), due = UUID()
        XCTAssertTrue(ScheduledApprovalParkPolicy.parks(holderOccurrence: holder, dueOccurrence: due, sameChat: false))
        XCTAssertFalse(ScheduledApprovalParkPolicy.parks(holderOccurrence: nil, dueOccurrence: due, sameChat: false),
                       "A run the user started waits for the user")
        XCTAssertFalse(ScheduledApprovalParkPolicy.parks(holderOccurrence: holder, dueOccurrence: due, sameChat: true),
                       "A newer run in the same chat would retire the paused one")
        XCTAssertFalse(ScheduledApprovalParkPolicy.parks(holderOccurrence: due, dueOccurrence: due, sameChat: false))
    }

    func testAChatIsNamedAfterItsTaskNeverAfterTheSchedulersText() {
        let prompt = ScheduledTaskPromptPolicy.prompt(title: "Run B", instructions: "Build the calculator.",
                                                      scheduledFor: date(22, 23, 20), recurrence: .once, calendar: calendar)
        XCTAssertTrue(ScheduledTaskPromptPolicy.isSchedulerText(prompt))
        XCTAssertTrue(ScheduledTaskPromptPolicy.isSchedulerText(
            "Execution local date/time: 2026-11-22 23:20 (Asia/Manila). Interpret relative dates"))
        XCTAssertFalse(ScheduledTaskPromptPolicy.isSchedulerText("Run B"))
        XCTAssertEqual(ScheduledTaskPromptPolicy.chatTitle(taskTitle: "Run B", instructions: "Build the calculator."), "Run B")
        XCTAssertEqual(ScheduledTaskPromptPolicy.chatTitle(taskTitle: "  ", instructions: "Build the calculator.\nThen test it."),
                       "Build the calculator.", "Without a title the chat takes the start of the instructions")
        let title = ScheduledTaskPromptPolicy.chatTitle(taskTitle: "", instructions: String(repeating: "word ", count: 60))
        XCTAssertLessThanOrEqual(title.count, ScheduledTaskLimits.maximumTitleCharacters)
        XCTAssertFalse(ScheduledTaskPromptPolicy.isSchedulerText(title))
    }

    @MainActor
    func testTheReviewButtonSaysWhatConfirmingDoes() {
        XCTAssertEqual(ScheduleTaskSheet.reviewConfirmation(schedules: true, isEditing: false, copy: copy), "Schedule",
                       "Opened from Schedule, confirming the review also schedules")
        XCTAssertEqual(ScheduleTaskSheet.reviewConfirmation(schedules: true, isEditing: true, copy: copy), "Save changes")
        XCTAssertEqual(ScheduleTaskSheet.reviewConfirmation(schedules: false, isEditing: false, copy: copy), "Save")
        XCTAssertEqual(ScheduleTaskSheet.reviewConfirmation(schedules: false, isEditing: true, copy: copy), "Save")
    }

    func testAChatsCardSaysWhenItsTaskRunsOrWhatItWaitsFor() {
        func time(_ state: ScheduledTaskState, _ next: Date?, _ recurrence: ScheduledTaskRecurrence = .once,
                  waiting: String? = nil) -> String? {
            ScheduledTaskSummary.chatCardTime(state: state, nextRunAt: next, recurrence: recurrence, waiting: waiting,
                                              now: now, copy: copy).map(plain)
        }
        XCTAssertEqual(time(.active, date(22, 23, 11)), "today at 11:11 PM")
        XCTAssertEqual(time(.active, date(23, 4, 0)), "tomorrow at 4:00 AM")
        XCTAssertEqual(time(.active, date(23, 23, 0), .daily), "every day at 11:00 PM")
        XCTAssertEqual(time(.paused, date(23, 2, 0), .weekdays), "Paused · every weekday at 2:00 AM")
        XCTAssertEqual(time(.finished, nil, waiting: "Waiting · another chat is working (Run A)"),
                       "Waiting · another chat is working (Run A)")
        XCTAssertNil(time(.finished, nil))
    }

    func testTheFactsOfATaskNameItsThinking() {
        XCTAssertEqual(
            ScheduledTaskRowPolicy.facts(recurrence: .once, destination: .thisChat, mode: .agent, model: "Agents-A1-4bit",
                place: "a1-4bit", access: .allowCommands, thinking: "Medium · 4K", copy: copy),
            "Once · This chat · Agent · Agents-A1-4bit · Thinking: Medium · 4K · a1-4bit · Full access")
        XCTAssertEqual(
            ScheduledTaskRowPolicy.facts(recurrence: .daily, destination: .newChat, mode: .comparison, model: "Model A",
                place: "Model B", access: nil, thinking: "Off", copy: copy),
            "New chat each time · Compare · Model A · Thinking: Off · Model B")
        XCTAssertEqual(
            ScheduledTaskRowPolicy.facts(recurrence: .once, destination: .thisChat, mode: .council, model: nil,
                place: nil, access: nil, copy: copy),
            "Once · This chat · Council · Chat model at run time", "A task that leaves thinking to its chat does not name it")
    }

    func testEveryNewLineOfTheCardIsWrittenInTheOtherLanguages() {
        let russian = ScheduledTaskCopy(language: Locale(identifier: "ru"), calendar: calendar)
        XCTAssertEqual(russian.title(.comparison), "Сравнение")
        XCTAssertEqual(russian.detail(.documents), "Вопросы о файлах в выбранных папках.")
        XCTAssertEqual(russian.thinking(.medium, binary: false, limit: 4_096), "Средний · 4K")
        XCTAssertEqual(russian.title(contextCap: 0, automatic: 131_072), "Авто · 128K")
        XCTAssertEqual(russian("This time has passed. Choose a later time."), "Это время уже прошло. Выберите более позднее.")
        let english = copy
        for identifier in ["ru", "de", "es", "fr", "it", "pt-BR", "nl", "pl", "uk", "tr",
                           "zh-Hans", "zh-Hant", "ja", "ko", "hi", "id", "vi", "th"] {
            let other = ScheduledTaskCopy(language: Locale(identifier: identifier), calendar: calendar)
            let lines: [(ScheduledTaskCopy) -> String] = [
                { $0("This time has passed. Choose a later time.") },
                { $0("Paused · needs your approval in its chat") },
                { $0("Compare with") }, { $0("Choose a model…") }, { $0("Choose a role…") },
                { $0("Both models answer the same instructions, one after the other.") },
                { $0("Answers come from the files in this folder. The files are only read.") },
                { $0("The most context a run may use. Auto is the window the model loads with.") },
                { $0("Model comparison is unavailable.") }, { $0("Documents is unavailable.") },
                { $0("Thinking: \("Medium")") }, { $0("\("Agent mode"), thinking: \("Medium")") },
                { $0("\("Agent mode"), answers from \("Contracts")") },
            ]
            for (index, line) in lines.enumerated() {
                XCTAssertNotEqual(line(other), line(english), "\(identifier) line \(index)")
                XCTAssertFalse(line(other).contains("%"), "\(identifier) line \(index)")
            }
            XCTAssertTrue(other("\("A") and \("B")").hasPrefix("A"), identifier)
            XCTAssertTrue(other.title(contextCap: 0, automatic: 131_072).hasSuffix("128K"), identifier)
        }
    }
}

/// The scheduler with the new modes and settings, on the shared fixture.
@MainActor
final class ScheduledTaskCardCoordinatorTests: XCTestCase {
    override class func setUp() {
        super.setUp()
        TestProcessRegistry.shared.install()
    }

    private func draft(_ f: ScheduledTaskFixture, mode: ScheduledTaskMode, title: String = "Code report",
                       instructions: String = "Write a code report to reports/today.md", at date: Date? = nil,
                       destination: ScheduledTaskDestination = .thisChat, model: DiscoveredModel? = nil,
                       settings: ScheduledTaskRunSettings? = nil) throws -> ScheduledTaskDraft {
        .init(title: title, instructions: instructions, firstRunAt: date ?? f.at(13, 17, 0), recurrence: .once,
              destination: destination, creationCallID: nil,
              modelChoiceData: try model.map { try JSONEncoder().encode(ChatModelChoice(model: $0, use: .single)) },
              mode: mode, runSettings: settings)
    }

    /// A free lane with nothing loaded, and routing that accepts a task's own model.
    @discardableResult
    private func freeLane(_ f: ScheduledTaskFixture, model: DiscoveredModel) -> ScheduledTaskCoordinator.Lane {
        let runtime = RuntimeCoordinator(engine: LLMEngine(), runSupervisor: RunSupervisor())
        let controller = ChatController(persistence: f.store.persistence)
        let lane = ScheduledTaskCoordinator.Lane(runtime: runtime, controller: controller)
        let laneID = UUID()
        f.controls.lane = lane
        f.controls.model = model
        f.controls.selectModelChoice = { choice, chat, turn in
            chat.modelChoiceData = try JSONEncoder().encode(choice)
            turn.modelChoiceRevision = choice.revision
            turn.modelIdentifier = choice.modelIdentifier
            try chat.modelContext?.save()
        }
        f.controls.routeStamp = { chat in
            let choice = try ChatModelChoice.decode(chat.modelChoiceData)
            return .init(chat: chat.runtimeDescriptor.identity, laneID: laneID, choiceRevision: choice?.revision,
                         modelIdentifier: choice?.modelIdentifier ?? model.id, libraryRevision: nil)
        }
        return lane
    }

    private func due(_ f: ScheduledTaskFixture, _ task: ScheduledTask, at date: Date) async throws -> ScheduledTaskRun {
        f.controls.now = date
        await f.coordinator.materializeDueTasks(now: date)
        return try XCTUnwrap(task.latestRun, "\(task.title) did not become due")
    }

    /// Today a click with a passed time is refused by the scheduler with
    /// "That time has already passed"; the dialog now holds its main button
    /// for exactly the times the scheduler refuses.
    func testTheTimeTheButtonWaitsForIsTheTimeTheSchedulerRefuses() async throws {
        let f = try ScheduledTaskFixture()
        let now = f.controls.now
        let passed = now.addingTimeInterval(-600)
        XCTAssertTrue(ScheduledTaskEditPolicy.blocksPastTime(firstRun: passed, now: now, keepsSchedule: false))
        await assertThrows(.inThePast) {
            try await f.coordinator.create(try self.draft(f, mode: .chat, at: passed), origin: .user, in: f.thread)
        }
        XCTAssertTrue(f.coordinator.tasks.isEmpty, "A refused task is not saved")
        let justNow = now.addingTimeInterval(-30)
        XCTAssertFalse(ScheduledTaskEditPolicy.blocksPastTime(firstRun: justNow, now: now, keepsSchedule: false))
        let task = try await f.coordinator.create(try draft(f, mode: .chat, at: justNow), origin: .user, in: f.thread)

        // An ended task keeps its passed time while only its text is edited.
        await f.coordinator.materializeDueTasks(now: now.addingTimeInterval(1))
        XCTAssertEqual(task.state, .finished)
        f.controls.now = now.addingTimeInterval(3_600)
        let shown = ScheduledTaskEditPolicy.shownRunDate(of: task)
        let keeps = ScheduledTaskEditPolicy.keepsSchedule(of: task, firstRunAt: shown, recurrence: .once, calendar: f.calendar)
        XCTAssertTrue(keeps)
        XCTAssertFalse(ScheduledTaskEditPolicy.blocksPastTime(firstRun: shown, now: f.controls.now, keepsSchedule: keeps))
        var edit = try draft(f, mode: .chat, title: "Renamed", at: shown)
        try await f.coordinator.edit(task, with: edit)
        XCTAssertEqual(task.title, "Renamed")
        edit.firstRunAt = shown.addingTimeInterval(120)
        XCTAssertTrue(ScheduledTaskEditPolicy.blocksPastTime(firstRun: edit.firstRunAt, now: f.controls.now, keepsSchedule: false))
        await assertThrows(.inThePast) { try await f.coordinator.edit(task, with: edit) }
    }

    func testATaskSavedBeforeTheseSettingsStillLoadsAndRunsAsItDid() async throws {
        let f = try ScheduledTaskFixture()
        let task = try await f.schedule()
        XCTAssertNil(task.runSettingsData)
        XCTAssertNil(ScheduledTaskFormSeed.editing(task).runSettings)
        let copy = ScheduledTaskCopy(language: english, calendar: f.calendar)
        XCTAssertNil(ScheduledTaskRowPolicy.thinking(of: task, coordinator: f.coordinator, copy: copy))
        XCTAssertEqual(ScheduledTaskRowPolicy.facts(of: task, coordinator: f.coordinator, copy: copy),
                       "Once · This chat · Chat · Chat model at run time")
        try f.store.updateChatSettings(f.thread, operation: "chat thinks hard") {
            $0.reasoningStrength = .high; $0.contextCapTokens = 16_384
        }
        let model = f.syntheticModel(named: "Fixture model")
        freeLane(f, model: model)
        f.controls.loadingError = CardFixtureRefusal()
        let run = try await due(f, task, at: f.at(13, 17, 0, 1))
        XCTAssertNil(run.runSettingsData)
        await f.coordinator.startQueuedRuns(now: f.controls.now)
        XCTAssertGreaterThan(f.controls.loadingCalls, 0, run.detail ?? "The run did not reach loading")
        XCTAssertEqual(f.thread.reasoningStrength, .high, "A task that sets nothing leaves its chat as it is")
        XCTAssertEqual(f.thread.contextCapTokens, 16_384)
        XCTAssertFalse(f.thread.councilEnabled)
        XCTAssertNotEqual(f.thread.comparisonEnabledStorage, true)
    }

    func testThinkingTheLimitAndTheContextCapAreSavedFrozenAndWrittenToTheChat() async throws {
        let f = try ScheduledTaskFixture()
        var settings = ScheduledTaskRunSettings()
        settings.thinking = ReasoningStrength.high.rawValue
        settings.reasoningLimit = 2_048
        settings.contextCapTokens = 16_384
        let task = try await f.coordinator.create(try draft(f, mode: .chat, settings: settings), origin: .user, in: f.thread)
        XCTAssertEqual(try ScheduledTaskRunSettings.decode(task.runSettingsData), settings)
        XCTAssertEqual(ScheduledTaskFormSeed.editing(task).runSettings, settings)
        let saved = try f.saved { try $0.fetch(FetchDescriptor<ScheduledTask>()).map(\.runSettingsData) }
        XCTAssertEqual(saved, [task.runSettingsData])
        let copy = ScheduledTaskCopy(language: english, calendar: f.calendar)
        XCTAssertEqual(ScheduledTaskRowPolicy.thinking(of: task, coordinator: f.coordinator, copy: copy), "High · 2K")

        try f.store.updateChatSettings(f.thread, operation: "chat thinks little") { $0.reasoningStrength = .low }
        let model = f.syntheticModel(named: "Fixture model")
        let lane = freeLane(f, model: model)
        f.controls.loadingError = CardFixtureRefusal()
        let run = try await due(f, task, at: f.at(13, 17, 0, 1))
        XCTAssertEqual(run.runSettingsData, task.runSettingsData, "The occurrence keeps what it was queued with")

        // An edit after the occurrence was queued does not reach it.
        var changed = settings
        changed.thinking = ReasoningStrength.none.rawValue
        changed.contextCapTokens = 8_192
        var edit = try draft(f, mode: .chat, settings: changed)
        edit.firstRunAt = ScheduledTaskEditPolicy.shownRunDate(of: task)
        try await f.coordinator.edit(task, with: edit)
        XCTAssertEqual(try ScheduledTaskRunSettings.decode(task.runSettingsData), changed)
        XCTAssertEqual(try ScheduledTaskRunSettings.decode(run.runSettingsData), settings)

        XCTAssertEqual(f.thread.reasoningStrength, .low)
        await f.coordinator.startQueuedRuns(now: f.controls.now)
        XCTAssertGreaterThan(f.controls.loadingCalls, 0, run.detail ?? "The run did not reach loading")
        XCTAssertEqual(f.thread.reasoningStrength, .high, "The run starts with its task's thinking")
        XCTAssertTrue(f.thread.thinkingEnabled)
        XCTAssertEqual(f.thread.contextCapTokens, 16_384, "And with its context cap")
        XCTAssertEqual(f.coordinator.pendingTurn(for: run)?.admittedRunID, nil)
        _ = lane

        // The run's own limit is read from its occurrence, also when it resumes.
        let turn = try XCTUnwrap(f.coordinator.pendingTurn(for: run))
        let context = try XCTUnwrap(f.thread.modelContext)
        let record = AgentRunRecord(kind: "chat", goal: turn.prompt, status: .running)
        context.insert(record)
        record.thread = f.thread
        XCTAssertNil(ScheduledRequestPolicy.settings(forRun: record, in: f.thread), "A run no schedule started has no limit of its own")
        record.scheduledOccurrenceIDStorage = run.id
        turn.admittedRunID = record.id
        try context.save()
        XCTAssertEqual(ScheduledRequestPolicy.settings(forRun: record, in: f.thread)?.reasoningLimit, 2_048)
    }

    /// Persist migrated settings for a chat with a fixed 4K limit and a task
    /// frozen at 8K before switching the application default to Automatic.
    func testTheThinkingMigrationConvertsTheStoreOnDiskOnce() async throws {
        let f = try ScheduledTaskFixture()
        var frozen = ScheduledTaskRunSettings()
        frozen.thinking = ReasoningStrength.high.rawValue
        frozen.reasoningLimit = 8_192
        let task = try await f.coordinator.create(try draft(f, mode: .chat, settings: frozen), origin: .user, in: f.thread)
        try f.store.updateChatSettings(f.thread, operation: "seed the chat thinking level") { $0.reasoningStrengthStorage = "medium" }
        let defaults = MemoryOnlyTestDefaults()
        defaults.set(4_096, forKey: ReasoningBudgetPolicy.limitKey)
        f.store.migrateThinkingLimitIfNeeded(defaults: defaults)
        XCTAssertEqual(f.thread.reasoningStrength, .low, "Medium under a fixed 4K thinks with 4K as Low")
        let settings = try XCTUnwrap(ScheduledTaskRunSettings.decode(task.runSettingsData))
        XCTAssertEqual(settings.thinkingStrength, .medium, "A task frozen with 8K is Medium")
        XCTAssertNil(settings.reasoningLimit)
        XCTAssertFalse(f.thread.modelContext?.hasChanges ?? true, "Saved")
        XCTAssertEqual(defaults.object(forKey: ReasoningBudgetPolicy.limitKey) as? Int, ReasoningBudgetPolicy.automaticLimit)
        XCTAssertTrue(defaults.bool(forKey: ThinkingLevelMigration.doneKey))
        // Once: a chat changed later keeps its own level.
        try f.store.updateChatSettings(f.thread, operation: "a later choice") { $0.reasoningStrengthStorage = "high" }
        f.store.migrateThinkingLimitIfNeeded(defaults: defaults)
        XCTAssertEqual(f.thread.reasoningStrength, .high)
    }

    func testTheThinkingRowOffersWhatTheComposerOffersForTheModelAndTheMode() throws {
        let f = try ScheduledTaskFixture()
        let thinker = f.syntheticModel(named: "Thinker", capabilities: .init(toolCalling: .declared, thinkingControl: .declared))
        let plain = f.syntheticModel(named: "Plain")
        for mode in ScheduledTaskMode.allCases {
            for chosen in ReasoningStrength.allCases {
                XCTAssertEqual(
                    ScheduledThinkingPolicy.presentation(model: thinker, mode: mode, chosen: chosen),
                    ComposerThinkingPresentation.make(provider: ScheduledThinkingPolicy.provider(for: thinker),
                        thinking: chosen != .none, level: chosen, mode: mode.composerMode),
                    "\(mode) \(chosen): the card offers what the composer's control offers")
            }
        }
        // Agent: the levels, each with a limit to follow.
        XCTAssertEqual(ScheduledThinkingPolicy.options(model: thinker, mode: .agent, chosen: .medium), ReasoningStrength.allCases)
        XCTAssertFalse(ScheduledThinkingPolicy.isBinary(model: thinker, mode: .agent))
        XCTAssertTrue(ScheduledThinkingPolicy.offersLimit(model: thinker, mode: .agent))
        XCTAssertEqual(ScheduledThinkingPolicy.resolved(.high, model: thinker, mode: .agent), .high)
        XCTAssertEqual(ScheduledThinkingPolicy.resolved(.none, model: thinker, mode: .agent), ReasoningStrength.none)
        // Chat: the same levels, each with its number (D3), no switch.
        XCTAssertEqual(ScheduledThinkingPolicy.options(model: thinker, mode: .chat, chosen: .high), ReasoningStrength.allCases)
        XCTAssertFalse(ScheduledThinkingPolicy.isBinary(model: thinker, mode: .chat))
        XCTAssertTrue(ScheduledThinkingPolicy.offersLimit(model: thinker, mode: .chat))
        XCTAssertEqual(ScheduledThinkingPolicy.resolved(.high, model: thinker, mode: .chat), .high)
        XCTAssertEqual(ScheduledThinkingPolicy.resolved(.none, model: thinker, mode: .chat), ReasoningStrength.none)
        // A model without a control: nothing to choose, so nothing is stored for it.
        XCTAssertTrue(ScheduledThinkingPolicy.options(model: plain, mode: .agent, chosen: .medium).isEmpty)
        XCTAssertTrue(ScheduledThinkingPolicy.options(model: nil, mode: .chat, chosen: .medium).isEmpty)
        XCTAssertFalse(ScheduledThinkingPolicy.offersLimit(model: nil, mode: .agent))

        // Written to the chat as the composer's control writes it.
        ScheduledThinkingPolicy.select(.high, on: f.thread, model: thinker, mode: .agent)
        XCTAssertEqual(ScheduledThinkingPolicy.current(of: f.thread), .high)
        ScheduledThinkingPolicy.select(.none, on: f.thread, model: thinker, mode: .agent)
        XCTAssertFalse(f.thread.thinkingEnabled)
        XCTAssertEqual(ScheduledThinkingPolicy.current(of: f.thread), ReasoningStrength.none)
        ScheduledThinkingPolicy.select(.medium, on: f.thread, model: thinker, mode: .chat)
        XCTAssertTrue(f.thread.thinkingEnabled, "A level chosen again thinks")
        XCTAssertEqual(ScheduledThinkingPolicy.current(of: f.thread), .medium)
    }

    func testACouncilTaskSetsItsChatUpAsCouncilWithItsRoles() async throws {
        let f = try ScheduledTaskFixture()
        var settings = ScheduledTaskRunSettings()
        settings.council = .init(expert: PersonaPresetLibrary.defaultExpertID, critic: PersonaPresetLibrary.defaultExpertID,
                                 chair: PersonaPresetLibrary.defaultChairID)
        try f.store.updateChatSettings(f.thread, operation: "an agent chat") { $0.agentMode = true }
        let task = try await f.coordinator.create(try draft(f, mode: .council, settings: settings), origin: .user, in: f.thread)
        XCTAssertEqual(try task.executionMode(), .council)
        XCTAssertEqual(try ScheduledTaskRunSettings.decode(task.runSettingsData)?.council, settings.council)
        let plain = try await f.coordinator.create(try draft(f, mode: .council, at: f.at(13, 18, 0)), origin: .user, in: f.thread)
        XCTAssertEqual(try ScheduledTaskRunSettings.decode(plain.runSettingsData)?.council, .standard)

        let model = f.syntheticModel(named: "Fixture model")
        freeLane(f, model: model)
        f.controls.loadingError = CardFixtureRefusal()
        let run = try await due(f, task, at: f.at(13, 17, 0, 1))
        XCTAssertEqual(try run.executionMode(), .council)
        let turn = try XCTUnwrap(f.coordinator.pendingTurn(for: run))
        // Until the scheduler has set the chat up, the chat's own queue leaves the request alone.
        XCTAssertThrowsError(try ScheduledRequestPolicy.validateAccess(turn, runtime: try XCTUnwrap(f.controls.lane).runtime)) {
            XCTAssertEqual($0 as? ScheduledTaskError, .scheduledAccessChanged)
        }
        await f.coordinator.startQueuedRuns(now: f.controls.now)
        XCTAssertGreaterThan(f.controls.loadingCalls, 0, run.detail ?? "The run did not reach loading")
        XCTAssertTrue(f.thread.councilEnabled)
        XCTAssertFalse(f.thread.agentMode, "Council is its own mode, not Agent with Council")
        XCTAssertFalse(f.thread.projectContextEnabled)
        XCTAssertEqual(f.thread.councilCriticPresetID, PersonaPresetLibrary.defaultExpertID)
        XCTAssertNoThrow(try ScheduledRequestPolicy.validateAccess(turn, runtime: try XCTUnwrap(f.controls.lane).runtime))

        // The turn the chat then starts is the composer's Council turn.
        let council = ChatRunSettings(thread: f.thread, scheduledMode: .council)
        XCTAssertEqual(council.councilConfiguration?.criticPresetID, PersonaPresetLibrary.defaultExpertID)
        XCTAssertFalse(council.agentMode)
        XCTAssertNil(council.projectPath)
        XCTAssertNil(ChatRunSettings(thread: f.thread, scheduledMode: .chat).councilConfiguration,
                     "A Chat task in a Council chat stays an ordinary answer")
    }

    func testAComparisonTaskIsHandedToTheComparisonStartWithItsPair() async throws {
        let f = try ScheduledTaskFixture()
        let first = f.syntheticModel(named: "Model A"), second = f.syntheticModel(named: "Model B")
        f.controls.availableModels = [first, second]
        await assertThrows(.comparisonNeedsSecondModel) {
            try await f.coordinator.create(try self.draft(f, mode: .comparison, model: first), origin: .user, in: f.thread)
        }
        var settings = ScheduledTaskRunSettings()
        settings.comparison = .init(second: try ChatModelChoice(model: second, use: .single), secondName: "Model B")
        f.controls.availableModels = [first]
        await assertThrows(.unavailableModel) {
            try await f.coordinator.create(try self.draft(f, mode: .comparison, model: first, settings: settings),
                                           origin: .user, in: f.thread)
        }
        f.controls.availableModels = [first, second]
        let task = try await f.coordinator.create(try draft(f, mode: .comparison, model: first, settings: settings),
                                                  origin: .user, in: f.thread)
        let copy = ScheduledTaskCopy(language: english, calendar: f.calendar)
        XCTAssertEqual(ScheduledTaskRowPolicy.facts(of: task, coordinator: f.coordinator, copy: copy),
                       "Once · This chat · Compare · Model A · Model B")

        freeLane(f, model: first)
        let run = try await due(f, task, at: f.at(13, 17, 0, 1))
        let turn = try XCTUnwrap(f.coordinator.pendingTurn(for: run))
        XCTAssertEqual(try ChatModelChoice.decode(run.modelChoiceData)?.modelIdentifier, first.id)

        // Refused once: the request stays queued and the start is tried again.
        f.controls.comparisonAccepts = false
        await f.coordinator.startQueuedRuns(now: f.controls.now)
        XCTAssertEqual(f.controls.comparisonStarts, [turn.id])
        XCTAssertEqual(f.controls.loadingCalls, 0, "A comparison loads its two models itself")
        XCTAssertEqual(run.status, .queued)
        XCTAssertTrue(run.detail?.hasPrefix("Could not start.") == true, run.detail ?? "")
        XCTAssertEqual(f.thread.comparisonEnabledStorage, true)
        XCTAssertFalse(f.thread.agentMode)
        XCTAssertFalse(f.thread.councilEnabled)
        let pair = try ComparisonConfiguration.decode(f.thread.comparisonConfigurationData)
        XCTAssertEqual(pair.left?.modelIdentifier, first.id)
        XCTAssertEqual(pair.right?.modelIdentifier, second.id)

        f.controls.comparisonAccepts = true
        f.controls.now = f.at(13, 17, 2)
        await f.coordinator.startQueuedRuns(now: f.controls.now)
        XCTAssertEqual(f.controls.comparisonStarts, [turn.id, turn.id])
        XCTAssertEqual(try ComparisonConfiguration.decode(f.thread.comparisonConfigurationData), pair,
                       "The same two models keep the pair the chat already has")
    }

    func testADocumentsTaskGetsItsFolderAndItsAnsweringModelBeforeItLoads() async throws {
        let f = try ScheduledTaskFixture()
        let model = f.syntheticModel(named: "Reader")
        f.controls.availableModels = [model]
        await assertThrows(.documentsNeedFolder) {
            try await f.coordinator.create(try self.draft(f, mode: .documents, model: model), origin: .user, in: f.thread)
        }
        var settings = ScheduledTaskRunSettings()
        settings.documents = .init(path: f.directory.appendingPathComponent("Contracts").path, bookmark: Data([7]))
        let task = try await f.coordinator.create(try draft(f, mode: .documents, model: model, settings: settings),
                                                  origin: .user, in: f.thread)
        let copy = ScheduledTaskCopy(language: english, calendar: f.calendar)
        XCTAssertEqual(ScheduledTaskRowPolicy.facts(of: task, coordinator: f.coordinator, copy: copy),
                       "Once · This chat · Documents · Reader · Contracts")

        freeLane(f, model: model)
        var selections = 0
        let select = f.controls.selectModelChoice
        f.controls.selectModelChoice = { choice, chat, turn in selections += 1; try select?(choice, chat, turn) }
        // Stands in for the knowledge owner: the chat's choice becomes Documents' own.
        f.controls.prepareDocuments = { chat, turn, choice in
            XCTAssertEqual(choice.use, .retrievalText)
            XCTAssertFalse(chat.agentMode)
            try select?(choice, chat, turn)
        }
        f.controls.needsOrdinaryPreparation = true
        f.controls.loadingError = CardFixtureRefusal()
        let run = try await due(f, task, at: f.at(13, 17, 0, 1))
        XCTAssertEqual(try ChatModelChoice.decode(run.modelChoiceData)?.use, .retrievalText,
                       "The occurrence is frozen with Documents' kind of model choice")
        await f.coordinator.startQueuedRuns(now: f.controls.now)
        XCTAssertEqual(f.controls.documentsPreparations, [f.directory.appendingPathComponent("Contracts").path])
        XCTAssertEqual(selections, 0, "Documents selects its model with its folder, not as an ordinary model")
        XCTAssertEqual(f.controls.ordinaryPreparations, 0, "A Documents run does not leave the Documents runtime")
        XCTAssertGreaterThan(f.controls.loadingCalls, 0, run.detail ?? "The run did not reach loading")
        XCTAssertEqual(try ChatModelChoice.decode(f.thread.modelChoiceData)?.use, .retrievalText)
    }

    func testAnOrdinaryRunLeavesTheDocumentsRuntimeBeforeItLoads() async throws {
        let f = try ScheduledTaskFixture()
        let task = try await f.schedule()
        freeLane(f, model: f.syntheticModel(named: "Fixture model"))
        f.controls.loadingError = CardFixtureRefusal()
        let run = try await due(f, task, at: f.at(13, 17, 0, 1))
        f.controls.duringLoading = { XCTAssertEqual(f.controls.ordinaryPreparations, 1, "Left before the model loads") }
        f.controls.needsOrdinaryPreparation = true
        await f.coordinator.startQueuedRuns(now: f.controls.now)
        XCTAssertEqual(f.controls.ordinaryPreparations, 1)
        XCTAssertGreaterThan(f.controls.loadingCalls, 0, run.detail ?? "The run did not reach loading")
    }

    func testTheQueueTheChatAndItsTitleShowTheTaskNotTheSchedulersRequest() async throws {
        let f = try ScheduledTaskFixture()
        let task = try await f.coordinator.create(try draft(f, mode: .chat, title: "Run B",
            instructions: "Summarize the saved input.\nKeep it short."), origin: .user, in: f.thread)
        let copy = ScheduledTaskCopy(language: english, calendar: f.calendar)
        XCTAssertEqual(f.coordinator.upcomingTasks(in: f.thread).map(\.id), [task.id],
                       "The chat shows its task from the moment it exists")
        var card = ChatUpcomingScheduledTasks.card(task, in: f.thread, coordinator: f.coordinator, now: f.controls.now, copy: copy)
        XCTAssertEqual(card.title, "Run B")
        XCTAssertEqual(card.started.map(plain), "today at 5:00 PM")
        XCTAssertEqual(card.instructions, "Summarize the saved input.\nKeep it short.")
        XCTAssertEqual(card.facts, ["Once · This chat · Chat · Chat model at run time"])
        let other = try f.store.createThread(mode: .local)
        XCTAssertTrue(f.coordinator.upcomingTasks(in: other).isEmpty)

        let run = try await due(f, task, at: f.at(13, 17, 0, 1))
        let turn = try XCTUnwrap(f.coordinator.pendingTurn(for: run))
        XCTAssertTrue(ScheduledTaskPromptPolicy.isSchedulerText(turn.prompt))
        let queued = try XCTUnwrap(f.coordinator.queuedRequest(for: turn))
        XCTAssertEqual(queued.title, "Run B")
        XCTAssertEqual(queued.instructions, "Summarize the saved input.\nKeep it short.")
        XCTAssertEqual(ScheduledRequestPolicy.chatTitle(forQueued: turn), "Run B")
        XCTAssertEqual(f.coordinator.upcomingTasks(in: f.thread).map(\.id), [task.id], "A due task that waits is still ahead")
        card = ChatUpcomingScheduledTasks.card(task, in: f.thread, coordinator: f.coordinator, now: f.controls.now, copy: copy)
        XCTAssertEqual(card.started, "Waiting · its model is unavailable", "The card says what the due task waits for")

        // The chat runs it: its title is the task's, and the run's own card replaces the upcoming one.
        let seen = OSAllocatedUnfairLock(initialState: [String]())
        let engine = LLMEngine(), model = f.syntheticModel(named: "Scheduled title model")
        engine._installLoadedMetadataForTesting(model, tokensPerSecond: 1, simulatesLoadedContainer: true)
        engine._installGGUFTestingRuntime { messages, _, _, _ in
            seen.withLock { $0 += messages.map(\.content) }
            return AsyncThrowingStream { continuation in continuation.yield(.chunk("Summarized.")); continuation.finish() }
        }
        let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor())
        let controller = ChatController(persistence: f.store.persistence)
        f.controls.lane = .init(runtime: runtime, controller: controller); f.controls.model = model
        addTeardownBlock { await controller.stopAndWait(using: runtime); await engine.unload() }
        XCTAssertEqual(f.thread.displayTitle, String(localized: "New conversation"))
        await f.coordinator.tick()
        XCTAssertNotNil(turn.admittedRunID, run.detail ?? "The scheduler did not admit the request")
        XCTAssertEqual(f.thread.title, "Run B", "The chat is named after its task")
        XCTAssertFalse(ScheduledTaskPromptPolicy.isSchedulerText(f.thread.displayTitle))
        _ = try await runtime.runSupervisor.waitForCurrentRun()
        let completed = await eventually { f.coordinator.synchronizeRuns(); return run.status == .completed }
        XCTAssertTrue(completed, run.detail ?? "Did not complete")
        XCTAssertTrue(seen.withLock { $0.contains { $0.contains("Summarize the saved input.") } })
        XCTAssertTrue(f.coordinator.upcomingTasks(in: f.thread).isEmpty, "A one-time task that ran has nothing ahead")
    }

    func testAnApprovalAScheduledRunWaitsForGivesWayToATaskThatIsDue() async throws {
        let f = try ScheduledTaskFixture()
        let model = f.syntheticModel(named: "Fixture model")
        let lane = freeLane(f, model: model)
        f.controls.lanes = [lane]
        f.controls.loadingError = CardFixtureRefusal()

        // Run A reached its chat and now asks for an approval nobody answers.
        let chatA = try f.store.createThread(mode: .local)
        let taskA = try await f.schedule("Task A", at: f.at(13, 17, 0), in: chatA)
        let runA = try await due(f, taskA, at: f.at(13, 17, 0, 1))
        let turnA = try XCTUnwrap(f.coordinator.pendingTurn(for: runA))
        let context = try XCTUnwrap(chatA.modelContext)
        let record = AgentRunRecord(kind: "agent", goal: turnA.prompt, status: .waitingForApproval)
        record.runtimeState = AgentRuntime.AgentState(task: turnA.prompt)
        context.insert(record)
        record.thread = chatA
        record.scheduledOccurrenceIDStorage = runA.id
        record.scheduledTaskIDStorage = taskA.id
        turnA.admittedRunID = record.id
        try context.save()
        f.coordinator.synchronizeRuns()
        XCTAssertEqual(runA.status, .waitingForApproval)
        let request = ApprovalRequest(runID: RunSupervisor.RunID._forTesting(), title: "Run ls", detail: "ls -la", responder: { _ in })
        lane.controller.pendingApproval = request
        lane.controller.activeThreadReference = try f.store.persistence.reference(to: chatA, operation: "approval chat")

        // Nothing is due behind it: it waits as it always did.
        await f.coordinator.startQueuedRuns(now: f.controls.now)
        XCTAssertTrue(f.controls.pausedApprovals.isEmpty)

        // Task B becomes due in another chat.
        let taskB = try await f.schedule("Task B", at: f.at(13, 17, 5))
        let runB = try await due(f, taskB, at: f.at(13, 17, 5, 1))
        XCTAssertEqual(f.coordinator.hold(for: runB), .approval(chat: chatA.displayTitle))
        f.controls.pauseForApproval = { lane, asked in
            XCTAssertTrue(asked === request)
            lane.controller.pendingApproval = nil
            lane.controller.activeThreadReference = nil
            record.status = .pausedByUser
            return true
        }
        await f.coordinator.startQueuedRuns(now: f.controls.now)
        XCTAssertEqual(f.controls.pausedApprovals, [request.id], "The waiting run is paused for the due task")
        XCTAssertEqual(runA.status, .paused)
        XCTAssertTrue(ScheduledApprovalPark.isNoted(in: runA.detail), runA.detail ?? "")
        XCTAssertEqual(f.controls.loadingCalls, 0, "The due task starts on the next pass")
        f.coordinator.synchronizeRuns()
        XCTAssertTrue(ScheduledApprovalPark.isNoted(in: runA.detail), "The note stays while the run is paused")

        await f.coordinator.startQueuedRuns(now: f.controls.now)
        XCTAssertGreaterThan(f.controls.loadingCalls, 0, runB.detail ?? "Task B did not reach loading")
        XCTAssertEqual(f.controls.pausedApprovals, [request.id])

        // Resumed and finished, the run is an ordinary completed one again.
        record.status = .completed
        f.coordinator.synchronizeRuns()
        XCTAssertEqual(runA.status, .completed)
        XCTAssertFalse(ScheduledApprovalPark.isNoted(in: runA.detail))
    }

    func testAnApprovalOfTheUsersOwnRunOrInTheSameChatIsNotPaused() async throws {
        let f = try ScheduledTaskFixture()
        let lane = freeLane(f, model: f.syntheticModel(named: "Fixture model"))
        f.controls.lanes = [lane]
        f.controls.pauseForApproval = { _, _ in true }
        let context = try XCTUnwrap(f.thread.modelContext)

        // A run the user started asks in another chat: it waits for the user.
        let other = try f.store.createThread(mode: .local)
        let own = AgentRunRecord(kind: "agent", goal: "User task", status: .waitingForApproval)
        context.insert(own)
        own.thread = other
        try context.save()
        let request = ApprovalRequest(runID: RunSupervisor.RunID._forTesting(), title: "Run ls", detail: "ls -la", responder: { _ in })
        lane.controller.pendingApproval = request
        lane.controller.activeThreadReference = try f.store.persistence.reference(to: other, operation: "user chat")
        let task = try await f.schedule()
        let run = try await due(f, task, at: f.at(13, 17, 0, 1))
        await f.coordinator.startQueuedRuns(now: f.controls.now)
        XCTAssertTrue(f.controls.pausedApprovals.isEmpty)
        XCTAssertEqual(run.status, .queued)

        // A scheduled run asks in the chat the due task also runs in: the due task waits behind it.
        own.scheduledOccurrenceIDStorage = UUID()
        own.thread = f.thread
        try context.save()
        lane.controller.activeThreadReference = try f.store.persistence.reference(to: f.thread, operation: "same chat")
        await f.coordinator.startQueuedRuns(now: f.controls.now)
        XCTAssertTrue(f.controls.pausedApprovals.isEmpty)
        XCTAssertEqual(f.coordinator.hold(for: run), .approval(chat: f.thread.displayTitle))
    }

    func testAWorkingChatNamedByAnEarlierBuildReadsAsItsTask() async throws {
        let f = try ScheduledTaskFixture()
        let busy = try f.store.createThread(mode: .local)
        let taskA = try await f.schedule("Task A", at: f.at(13, 17, 0), in: busy)
        let runA = try await due(f, taskA, at: f.at(13, 17, 0, 1))
        let turnA = try XCTUnwrap(f.coordinator.pendingTurn(for: runA))
        let context = try XCTUnwrap(busy.modelContext)
        let record = AgentRunRecord(kind: "chat", goal: turnA.prompt, status: .running)
        context.insert(record)
        record.thread = busy
        turnA.admittedRunID = record.id
        try context.save()
        f.coordinator.synchronizeRuns()
        try f.store.updateChatSettings(busy, operation: "the title an earlier build gave") {
            $0.title = "Execution local date/time: 2026-11-22 23"
            $0.automaticTitleKindStorage = "custom"
        }
        let lane = freeLane(f, model: f.syntheticModel(named: "Fixture model"))
        lane.controller.activeThreadReference = try f.store.persistence.reference(to: busy, operation: "busy chat")
        lane.controller.isGenerating = true
        let taskB = try await f.schedule("Task B", at: f.at(13, 17, 5))
        let runB = try await due(f, taskB, at: f.at(13, 17, 5, 1))
        XCTAssertEqual(f.coordinator.hold(for: runB), .working(chat: "Code report", isOwnChat: false),
                       "The other chat is named by its task, not by the scheduler's own text")
        try f.store.updateChatSettings(busy, operation: "a real title") { $0.title = "Calc Qwen3.6" }
        XCTAssertEqual(f.coordinator.hold(for: runB), .working(chat: "Calc Qwen3.6", isOwnChat: false))
        lane.controller.isGenerating = false
    }

    private func assertThrows<Value>(_ expected: ScheduledTaskError, _ body: @MainActor () async throws -> Value,
                                     file: StaticString = #filePath, line: UInt = #line) async {
        do {
            _ = try await body()
            XCTFail("Expected \(expected)", file: file, line: line)
        } catch {
            XCTAssertEqual(error as? ScheduledTaskError, expected, file: file, line: line)
        }
    }

    private func eventually(timeout: TimeInterval = 10, _ condition: () -> Bool) async -> Bool {
        let deadline = Date().addingTimeInterval(timeout)
        while !condition() {
            guard Date() < deadline else { return false }
            try? await Task.sleep(for: .milliseconds(20))
        }
        return true
    }
}
