import AppKit
import os
import SwiftData
import SwiftUI
import XCTest
@testable import LLMini

/// The scheduled-task screens as the owner drew them: the operations behind
/// Edit and Duplicate, what each row and the dialog's sentence say, and the
/// rendered screens themselves. Everything runs on an isolated store with a
/// fixed clock; no model is loaded and no window is shown.
@MainActor
private func assertThrows<Value>(
    _ expected: ScheduledTaskError, _ body: @MainActor () async throws -> Value,
    file: StaticString = #filePath, line: UInt = #line
) async {
    do {
        _ = try await body()
        XCTFail("Expected \(expected)", file: file, line: line)
    } catch {
        XCTAssertEqual(error as? ScheduledTaskError, expected, file: file, line: line)
    }
}

@MainActor
private func editDraft(of task: ScheduledTask) throws -> ScheduledTaskDraft {
    .init(
        title: task.title,
        instructions: task.instructions,
        firstRunAt: ScheduledTaskEditPolicy.shownRunDate(of: task),
        recurrence: task.recurrence,
        destination: task.destination,
        creationCallID: nil,
        modelChoiceData: task.modelChoiceData,
        modelDisplayName: task.modelDisplayName,
        reviewedContractData: task.reviewedContractData,
        accessConfigurationData: task.accessConfigurationData,
        mode: try task.executionMode(),
        missedPolicy: try task.missedPolicy()
    )
}

private let english = Locale(identifier: "en_US")

/// A Computer coordinator that asks macOS nothing: permissions are granted,
/// the app list is given, code is never read and nothing is ever started.
@MainActor
private enum ScheduleDesignApps {
    final class Permissions: ComputerPermissionProviding {
        func currentState() -> ComputerPermissionState { .init(screenCapture: true, accessibility: true) }
        func requestScreenCapture() -> Bool { true }
        func requestAccessibility() -> Bool { true }
    }

    /// Use a synthetic Safari identity so the test never queries the running app.
    static let safari = ComputerAppChoice(bundleIdentifier: "fixture.schedule-design.safari", applicationName: "Safari")
    static let chrome = ComputerAppChoice(bundleIdentifier: "com.google.Chrome", applicationName: "Google Chrome")

    static func identity(of app: ComputerAppChoice) -> ScheduledAppCodeIdentity {
        .init(applicationPath: "/fixture/\(app.applicationName).app", bundleIdentifier: app.bundleIdentifier,
              signingIdentifier: app.bundleIdentifier, teamIdentifier: nil, codeHash: Data([1, 2, 3]), sliceHashes: [Data([1, 2, 3])])
    }

    static func selection(_ app: ComputerAppChoice? = nil) -> ScheduledComputerSelection {
        let app = app ?? ComputerAppChoice(bundleIdentifier: "fixture.schedule-design." + UUID().uuidString.lowercased(),
                                           applicationName: "Scheduled fixture")
        return .init(app: app, identity: identity(of: app), observationMode: .accessibleText)
    }

    static func coordinator(_ apps: ComputerAppChoice..., installed: [ComputerAppChoice] = [],
                            valid: Bool = true) -> ComputerAppCoordinator {
        ComputerAppCoordinator(
            permissions: Permissions(), appCatalog: { apps },
            modeAwareBackendFactory: { _, _ in throw ComputerAppAccessError.unavailable },
            scheduledApplicationURL: { bundle in
                (apps + installed).first { $0.bundleIdentifier == bundle }.map { URL(fileURLWithPath: "/fixture/\($0.applicationName).app") }
            },
            scheduledIdentityQuery: { url, bundle in
                .init(applicationPath: url.path, bundleIdentifier: bundle, signingIdentifier: bundle, teamIdentifier: nil,
                      codeHash: Data([1, 2, 3]), sliceHashes: [Data([1, 2, 3])])
            },
            scheduledCodeValidator: { identity, _ in if !valid { throw identity.changedError } },
            scheduledProcess: { _ in nil }, scheduledLauncher: { _ in nil },
            installedApplication: { bundle in installed.first { $0.bundleIdentifier == bundle } })
    }
}

/// Formatted times carry a narrow no-break space before AM and PM.
private func plain(_ text: String) -> String {
    text.replacingOccurrences(of: "\u{202F}", with: " ").replacingOccurrences(of: "\u{00A0}", with: " ")
}

@MainActor
final class ScheduledTaskEditingTests: XCTestCase {
    override class func setUp() {
        super.setUp()
        TestProcessRegistry.shared.install()
    }

    func testAnEditIsSavedAndTheNextRunUsesTheNewValues() async throws {
        let f = try ScheduledTaskFixture()
        let task = try await f.schedule(recurrence: .daily)
        let created = task.createdAt
        var draft = try editDraft(of: task)
        draft.title = "Evening report"
        draft.instructions = "Write the evening report to reports/evening.md"
        draft.firstRunAt = f.at(13, 18, 30)
        draft.destination = .newChat
        draft.missedPolicy = .skip
        try await f.coordinator.edit(task, with: draft)

        XCTAssertEqual(task.title, "Evening report")
        XCTAssertEqual(task.instructions, "Write the evening report to reports/evening.md")
        XCTAssertEqual(task.nextRunAt, f.at(13, 18, 30))
        XCTAssertEqual(task.anchorDate, f.at(13, 18, 30))
        XCTAssertEqual(task.destination, .newChat)
        XCTAssertEqual(try task.missedPolicy(), .skip)
        XCTAssertEqual(task.state, .active)
        XCTAssertEqual(task.createdAt, created)
        XCTAssertEqual(f.coordinator.tasks.count, 1, "An edit changes the task; it does not add one")
        let saved = try f.saved { context in
            try context.fetch(FetchDescriptor<ScheduledTask>()).map {
                [$0.title, $0.instructions, $0.destinationStorage, $0.missedRunPolicyStorage ?? ""]
            }
        }
        XCTAssertEqual(saved, [["Evening report", "Write the evening report to reports/evening.md", "new_chat", "skip"]])

        await f.coordinator.materializeDueTasks(now: f.at(13, 17, 0, 1))
        XCTAssertNil(task.latestRun, "The time the task had before the edit starts nothing")

        await f.coordinator.materializeDueTasks(now: f.at(13, 18, 30, 1))
        let run = try XCTUnwrap(task.latestRun)
        let turn = try XCTUnwrap(f.coordinator.pendingTurn(for: run))
        XCTAssertTrue(turn.prompt.contains("Write the evening report to reports/evening.md"))
        XCTAssertTrue(turn.prompt.contains("Evening report"))
        XCTAssertFalse(turn.prompt.contains("reports/today.md"))
        XCTAssertNotEqual(run.targetThreadID, f.thread.id, "The edited task runs in a new chat")
        XCTAssertEqual(task.nextRunAt, f.at(14, 18, 30))
    }

    func testAnEditThatLeavesTheTimeAloneKeepsTheScheduleAndANewTimeRestartsAnEndedTask() async throws {
        let f = try ScheduledTaskFixture()
        let task = try await f.schedule()
        await f.coordinator.materializeDueTasks(now: f.at(13, 17, 0, 1))
        XCTAssertEqual(task.state, .finished)
        f.controls.now = f.at(13, 19, 0)

        var draft = try editDraft(of: task)
        XCTAssertEqual(draft.firstRunAt, f.at(13, 17, 0), "An ended task is shown with the time it ran")
        draft.title = "Renamed"
        try await f.coordinator.edit(task, with: draft)
        XCTAssertEqual(task.title, "Renamed")
        XCTAssertEqual(task.state, .finished, "A new title does not run an ended task again")
        XCTAssertNil(task.nextRunAt)
        XCTAssertEqual(task.runs.count, 1, "Run history stays")

        draft.firstRunAt = f.at(13, 18, 0)
        draft.title = "Too late"
        await assertThrows(.inThePast) { try await f.coordinator.edit(task, with: draft) }
        XCTAssertEqual(task.title, "Renamed", "A refused edit changes nothing")
        XCTAssertEqual(task.state, .finished)

        draft.firstRunAt = f.at(13, 20, 0)
        draft.title = "Renamed"
        try await f.coordinator.edit(task, with: draft)
        XCTAssertEqual(task.state, .active)
        XCTAssertEqual(task.nextRunAt, f.at(13, 20, 0))
        XCTAssertEqual(task.anchorDate, f.at(13, 20, 0))
        XCTAssertEqual(f.coordinator.activeTaskCount, 1)
    }

    func testAPausedTaskStaysPausedAfterItsTimeIsEdited() async throws {
        let f = try ScheduledTaskFixture()
        let task = try await f.schedule(recurrence: .daily)
        try f.coordinator.setPaused(true, task: task)
        var draft = try editDraft(of: task)
        draft.firstRunAt = f.at(13, 21, 15)
        try await f.coordinator.edit(task, with: draft)
        XCTAssertEqual(task.state, .paused)
        XCTAssertEqual(task.nextRunAt, f.at(13, 21, 15))
        await f.coordinator.materializeDueTasks(now: f.at(13, 21, 15, 1))
        XCTAssertNil(task.latestRun)
        try f.coordinator.setPaused(false, task: task)
        XCTAssertEqual(task.state, .active)
    }

    func testAnOccurrenceAlreadyQueuedKeepsWhatItWasQueuedWith() async throws {
        let f = try ScheduledTaskFixture()
        let task = try await f.schedule(recurrence: .daily)
        await f.coordinator.materializeDueTasks(now: f.at(13, 17, 0, 1))
        let run = try XCTUnwrap(task.latestRun)
        let queued = try XCTUnwrap(f.coordinator.pendingTurn(for: run)).prompt

        var draft = try editDraft(of: task)
        draft.instructions = "Write tomorrow's report to reports/next.md"
        try await f.coordinator.edit(task, with: draft)

        XCTAssertEqual(run.status, .queued)
        XCTAssertEqual(f.coordinator.pendingTurn(for: run)?.prompt, queued)
        XCTAssertEqual(task.instructions, "Write tomorrow's report to reports/next.md")
        XCTAssertEqual(task.nextRunAt, f.at(14, 17, 0), "The edit left the time alone")
    }

    func testAnEditedModelIsTheOneTheNextOccurrenceFreezes() async throws {
        let f = try ScheduledTaskFixture()
        let first = f.syntheticModel(named: "Model A"), second = f.syntheticModel(named: "Model B")
        f.controls.availableModels = [first, second]
        let task = try await f.schedule(modelChoice: try ChatModelChoice(model: first, use: .single))
        XCTAssertEqual(task.modelDisplayName, "Model A")

        var draft = try editDraft(of: task)
        let choice = try ChatModelChoice(model: second, use: .single)
        draft.modelChoiceData = try JSONEncoder().encode(choice)
        f.controls.availableModels = [first]
        await assertThrows(.unavailableModel) { try await f.coordinator.edit(task, with: draft) }
        XCTAssertEqual(task.modelDisplayName, "Model A")

        f.controls.availableModels = [first, second]
        try await f.coordinator.edit(task, with: draft)
        XCTAssertEqual(task.modelDisplayName, "Model B")
        await f.coordinator.materializeDueTasks(now: f.at(13, 17, 0, 1))
        XCTAssertEqual(try ChatModelChoice.decode(task.latestRun?.modelChoiceData), choice)

        draft.modelChoiceData = nil
        draft.firstRunAt = ScheduledTaskEditPolicy.shownRunDate(of: task)
        try await f.coordinator.edit(task, with: draft)
        XCTAssertNil(task.modelChoiceData, "The task follows its chat's model again")
        XCTAssertNil(task.modelDisplayName)
    }

    func testAnEditNeedsInstructionsAndDoesNotCountAgainstTheChatsLimit() async throws {
        let f = try ScheduledTaskFixture()
        var tasks: [ScheduledTask] = []
        for minute in 0..<ScheduledTaskLimits.maximumTasksPerChat {
            tasks.append(try await f.schedule(at: f.at(13, 17, minute)))
        }
        await assertThrows(.tooManyInChat(ScheduledTaskLimits.maximumTasksPerChat)) { try await f.schedule() }

        var draft = try editDraft(of: tasks[0])
        draft.title = "Still the same task"
        try await f.coordinator.edit(tasks[0], with: draft)
        XCTAssertEqual(tasks[0].title, "Still the same task")
        XCTAssertEqual(f.coordinator.tasks.count, ScheduledTaskLimits.maximumTasksPerChat)

        draft.instructions = "   "
        await assertThrows(.emptyInstructions) { try await f.coordinator.edit(tasks[0], with: draft) }
        XCTAssertEqual(tasks[0].instructions, "Write a code report to reports/today.md")

        try f.coordinator.delete(tasks[1])
        draft.instructions = "After its neighbour was deleted"
        try await f.coordinator.edit(tasks[0], with: draft)
        XCTAssertEqual(tasks[0].instructions, "After its neighbour was deleted")
        await assertThrows(.chatUnavailable) { try await f.coordinator.edit(tasks[1], with: draft) }
    }

    func testOnlyAnEditedTaskMayKeepItsAppAccess() async throws {
        let f = try ScheduledTaskFixture()
        let task = try await f.schedule()
        var draft = try editDraft(of: task)
        draft.keepsComputerGrant = true
        await assertThrows(.needsTaskAppAccess) { try await f.coordinator.edit(task, with: draft) }
        draft.mode = .computer
        await assertThrows(.needsTaskAppAccess) { try await f.coordinator.edit(task, with: draft) }
        XCTAssertEqual(try task.executionMode(), .chat)
        XCTAssertNil(task.computerGrantData)
    }

    /// An app grant belongs to the selected app and input. Changing the model,
    /// time, title or instructions must preserve it.
    func testAppAccessOutlivesAChangeOfModelTimeTitleAndInstructions() async throws {
        let f = try ScheduledTaskFixture(validateComputerIdentity: { _ in })
        let selection = ScheduleDesignApps.selection()
        let first = f.syntheticModel(named: "Model A"), second = f.syntheticModel(named: "Model B")
        f.controls.availableModels = [first, second]
        f.controls.model = first
        f.controls.lane = .init(
            runtime: RuntimeCoordinator(engine: LLMEngine(), runSupervisor: RunSupervisor(),
                                        computerApps: ScheduleDesignApps.coordinator(selection.app)),
            controller: ChatController(persistence: f.store.persistence))

        // Allowed first, model chosen afterwards: the draft still carries the access.
        var draft = ScheduledTaskDraft(title: "Weather", instructions: "Find tomorrow's weather", firstRunAt: f.at(13, 17, 0),
            recurrence: .once, destination: .thisChat, creationCallID: nil, mode: .computer, computerSelection: selection)
        draft.modelChoiceData = try JSONEncoder().encode(ChatModelChoice(model: second, use: .single))
        let task = try await f.coordinator.create(draft, origin: .user, in: f.thread)
        let saved = try XCTUnwrap(task.computerGrantData)
        XCTAssertEqual(try ScheduledComputerGrant.decode(saved)?.identity, selection.identity)
        XCTAssertEqual(task.modelDisplayName, "Model B")

        var edit = try editDraft(of: task)
        edit.keepsComputerGrant = true
        edit.modelChoiceData = try JSONEncoder().encode(ChatModelChoice(model: first, use: .single))
        edit.firstRunAt = f.at(14, 9, 30)
        edit.title = "Weather tomorrow"
        edit.instructions = "Find tomorrow's weather for Puerto Princesa"
        try await f.coordinator.edit(task, with: edit)
        XCTAssertEqual(task.modelDisplayName, "Model A")
        XCTAssertEqual(task.title, "Weather tomorrow")
        XCTAssertEqual(task.nextRunAt, f.at(14, 9, 30))
        XCTAssertEqual(task.computerGrantData, saved, "The same access, byte for byte")
        XCTAssertEqual(task.requiredComputerBundleIdentifier, selection.app.bundleIdentifier)

        // The chat following its own model again keeps it as well.
        edit.modelChoiceData = nil
        try await f.coordinator.edit(task, with: edit)
        XCTAssertNil(task.modelChoiceData)
        XCTAssertEqual(task.computerGrantData, saved)
    }

    func testATaskMayBeGivenARunningAppAnInstalledBrowserOrAnAppFromTheApplicationsFolder() {
        let notes = ComputerAppChoice(bundleIdentifier: "com.apple.Notes", applicationName: "Notes")
        let password = ComputerAppChoice(bundleIdentifier: "com.1password.1password", applicationName: "1Password")
        let safari = ComputerAppChoice(bundleIdentifier: "com.apple.Safari", applicationName: "Safari")
        let textEdit = ComputerAppChoice(bundleIdentifier: "com.apple.TextEdit", applicationName: "TextEdit")
        let apps = ScheduleDesignApps.coordinator(notes, password,
            installed: [ScheduleDesignApps.chrome, safari, password, textEdit])
        XCTAssertEqual(apps.availableApps().map(\.applicationName), ["Notes"], "A chat still offers the running apps only")
        XCTAssertEqual(apps.schedulableApps().map(\.applicationName), ["Google Chrome", "Notes", "Safari"],
                       "A task also offers the installed browsers, running or not")
        // "Other app…": any installed app, but never one Computer refuses.
        XCTAssertEqual(apps.schedulableApp(bundleIdentifier: "com.apple.TextEdit"), textEdit)
        XCTAssertNil(apps.schedulableApp(bundleIdentifier: "com.1password.1password"))
        XCTAssertNil(apps.schedulableApp(bundleIdentifier: "com.example.not-installed"))
        XCTAssertEqual(apps.schedulableApp(at: URL(fileURLWithPath: "/System/Applications/TextEdit.app")), textEdit)
        XCTAssertNil(apps.schedulableApp(at: URL(fileURLWithPath: "/System/Applications")), "A folder is not an app")
        XCTAssertEqual(ScheduledAppPicker.otherValue.isEmpty, false)
    }

    /// An occurrence that never reached its chat is read back for the chat's card.
    func testASkippedComputerOccurrenceIsReadForTheChatsCardAndRemembersItsAccess() async throws {
        let refused = ScheduledTaskError.computerAppChanged("Scheduled fixture")
        let valid = OSAllocatedUnfairLock(initialState: true)
        let f = try ScheduledTaskFixture(validateComputerIdentity: { _ in if !valid.withLock({ $0 }) { throw refused } })
        let selection = ScheduleDesignApps.selection()
        let apps = ScheduleDesignApps.coordinator(selection.app)
        f.controls.model = f.syntheticModel(named: "Model A")
        f.controls.lane = .init(runtime: RuntimeCoordinator(engine: LLMEngine(), runSupervisor: RunSupervisor(), computerApps: apps),
                                controller: ChatController(persistence: f.store.persistence))
        let task = try await f.coordinator.create(.init(title: "Weather", instructions: "Find tomorrow's weather",
            firstRunAt: f.at(13, 17, 0), recurrence: .daily, destination: .thisChat, creationCallID: nil,
            mode: .computer, computerSelection: selection), origin: .user, in: f.thread)
        let grant = try XCTUnwrap(ScheduledComputerGrant.decode(task.computerGrantData))
        XCTAssertNil(ScheduledTaskNotice.facts(of: task, appName: nil), "A task that has not run says nothing")
        XCTAssertEqual(f.coordinator.computerApp(of: task), selection.app)
        XCTAssertNil(f.coordinator.activeComputerApplicationName(in: f.thread))

        valid.withLock { $0 = false }
        f.controls.now = f.at(13, 17, 0, 1)
        await f.coordinator.materializeDueTasks(now: f.controls.now)
        let run = try XCTUnwrap(task.latestRun)
        XCTAssertEqual(run.status, .skipped)
        XCTAssertEqual(run.detail, refused.localizedDescription)
        XCTAssertEqual(run.computerGrantRevision, grant.revision, "The access it was refused with")
        XCTAssertTrue(f.thread.queuedTurns.isEmpty && f.thread.sortedMessages.isEmpty, "Nothing reached the chat")

        let facts = try XCTUnwrap(ScheduledTaskNotice.facts(of: task, appName: nil))
        XCTAssertEqual(facts.status, .skipped)
        XCTAssertFalse(facts.reachedChat)
        XCTAssertEqual(facts.appName, "Scheduled fixture")
        XCTAssertEqual(facts.grantRevision, facts.refusedGrantRevision)
        let copy = ScheduledTaskCopy(language: english, calendar: f.calendar)
        let notice = try XCTUnwrap(ScheduledTaskNotice.make(facts, now: f.controls.now, copy: copy))
        XCTAssertEqual(notice.reason, refused.localizedDescription)
        XCTAssertEqual(notice.actions, [.allowApp("Scheduled fixture"), .editTask])
        // A daily task is planned again: its row says when, and keeps the
        // skipped run with its reason after that.
        let rowFacts = ScheduledTaskRowFacts(state: task.state, nextRunAt: task.nextRunAt,
            latest: .init(status: run.status, reachedChat: false, note: run.detail))
        guard case .upcoming = ScheduledTaskRowPolicy.status(rowFacts) else { return XCTFail("The task is planned again") }
        let last = try XCTUnwrap(ScheduledTaskRowPolicy.lastOutcome(rowFacts))
        XCTAssertEqual(ScheduledTaskRowPolicy.lastOutcomeText(last, now: f.controls.now, copy: copy),
                       "last run: Skipped · Needs app access")
        // The same run on a task with no time ahead is the row's state.
        let ended = ScheduledTaskRowPolicy.status(.init(state: .finished, nextRunAt: nil,
            latest: .init(status: run.status, reachedChat: false, note: run.detail)))
        XCTAssertEqual(ScheduledTaskRowPolicy.text(ended, now: f.controls.now, copy: copy), "Skipped · Needs app access")

        // "Allow … for this task" on the card gives the task a new access.
        valid.withLock { $0 = true }
        try await f.coordinator.allowAppAccess(selection.app, mode: .accessibleText, task: task)
        let renewed = try XCTUnwrap(ScheduledTaskNotice.facts(of: task, appName: nil))
        XCTAssertNotEqual(renewed.grantRevision, renewed.refusedGrantRevision)
        XCTAssertEqual(ScheduledTaskNotice.make(renewed, now: f.controls.now, copy: copy)?.actions, [.runNow, .editTask])

        // The next occurrence is queued: the card gives way to it, and the
        // chat's mode label names the app the task works in.
        f.controls.now = f.at(14, 17, 0, 1)
        await f.coordinator.materializeDueTasks(now: f.controls.now)
        XCTAssertEqual(task.latestRun?.status, .queued)
        let queued = try XCTUnwrap(ScheduledTaskNotice.facts(of: task, appName: nil))
        XCTAssertNil(ScheduledTaskNotice.make(queued, now: f.controls.now, copy: copy))
        XCTAssertEqual(f.coordinator.activeComputerApplicationName(in: f.thread), "Scheduled fixture")
    }

    func testACopyStartsAsANewTaskAtTheNextTimeOfTheSameClock() async throws {
        let f = try ScheduledTaskFixture()
        let copy = ScheduledTaskCopy(language: english, calendar: f.calendar)
        let daily = try await f.schedule(recurrence: .daily)
        let upcoming = ScheduledTaskFormSeed.duplicate(of: daily, now: f.controls.now, copy: copy)
        XCTAssertEqual(upcoming.title, "Code report copy")
        XCTAssertEqual(upcoming.firstRun, f.at(13, 17, 0))
        XCTAssertEqual(upcoming.recurrence, .daily)
        XCTAssertEqual(upcoming.instructions, daily.instructions)
        XCTAssertNil(upcoming.allowedAppName)

        let once = try await f.schedule("Check the build", at: f.at(13, 16, 0))
        await f.coordinator.materializeDueTasks(now: f.at(13, 16, 0, 1))
        f.controls.now = f.at(13, 18, 0)
        let seed = ScheduledTaskFormSeed.duplicate(of: once, now: f.controls.now, copy: copy)
        XCTAssertEqual(seed.firstRun, f.at(14, 16, 0), "An ended task is copied to the next day at its time")

        let created = try await f.coordinator.create(.init(
            title: seed.title, instructions: seed.instructions, firstRunAt: seed.firstRun,
            recurrence: seed.recurrence, destination: seed.destination, creationCallID: nil,
            mode: seed.mode, missedPolicy: seed.missedPolicy), origin: .user, in: f.thread)
        XCTAssertNotEqual(created.id, once.id)
        XCTAssertEqual(created.instructions, "Check the build")
        XCTAssertEqual(created.state, .active)
        XCTAssertTrue(created.runs.isEmpty, "A copy has no history")
        XCTAssertEqual(once.state, .finished)
        XCTAssertEqual(once.runs.count, 1)
        XCTAssertEqual(f.coordinator.tasks.count, 3)

        let seedOfEdit = ScheduledTaskFormSeed.editing(once)
        XCTAssertEqual(seedOfEdit.title, "Code report")
        XCTAssertEqual(seedOfEdit.firstRun, f.at(13, 16, 0))
        XCTAssertEqual(seedOfEdit.mode, .chat)
        XCTAssertEqual(seedOfEdit.modelIdentifier, "")
    }

    func testRunNowLeavesTheScheduleAndADueTaskStaysCountedWhileItWaits() async throws {
        let f = try ScheduledTaskFixture()
        let daily = try await f.schedule(recurrence: .daily)
        try await f.coordinator.runNow(daily)
        XCTAssertEqual(daily.latestRun?.status, .queued)
        XCTAssertEqual(daily.nextRunAt, f.at(13, 17, 0))
        await assertThrows(.alreadyRunning) { try await f.coordinator.runNow(daily) }

        let chat = try f.store.createThread(mode: .local)
        let once = try await f.schedule(at: f.at(13, 17, 5), in: chat)
        await f.coordinator.materializeDueTasks(now: f.at(13, 17, 5, 1))
        XCTAssertEqual(once.state, .finished)
        XCTAssertEqual(once.inProgressRun?.status, .queued)
        XCTAssertEqual(f.coordinator.activeTaskCount, 1)
        XCTAssertEqual(f.coordinator.openTaskCount, 2, "A due task that waits in its chat's queue is not done")
    }

    func testAStartTheMemoryPolicyRefusedIsToldApartFromOtherFailures() async throws {
        let f = try ScheduledTaskFixture()
        let task = try await f.schedule()
        let context = try XCTUnwrap(task.modelContext)
        let notice = String(localized: "Loading anyway may use swap, slow down this Mac or fail. This confirmation applies to one load only.")
        let refused = ScheduledTaskRun(scheduledFor: f.at(13, 17, 0), status: .failed,
            detail: "Could not start after 3 attempts. Free approximately 3 GB and retry.\n\n" + notice)
        let busy = ScheduledTaskRun(scheduledFor: f.at(13, 17, 0), status: .failed,
            detail: "Could not start after 3 attempts. The model was busy.")
        for run in [refused, busy] { context.insert(run); run.task = task }
        try context.save()
        XCTAssertTrue(f.coordinator.neededLoadConfirmation(refused))
        XCTAssertFalse(f.coordinator.neededLoadConfirmation(busy))
        busy.agentRunID = UUID()
        busy.detail = refused.detail
        XCTAssertFalse(f.coordinator.neededLoadConfirmation(busy), "A run that reached its chat failed there, not at loading")
    }

    func testAWaitingOccurrenceSaysWhatHoldsIt() async throws {
        let f = try ScheduledTaskFixture()
        let task = try await f.schedule()
        await f.coordinator.materializeDueTasks(now: f.at(13, 17, 0, 1))
        let run = try XCTUnwrap(task.latestRun)
        XCTAssertEqual(f.coordinator.hold(for: run), .modelUnavailable, "Without a model for its chat it cannot start")

        let runtime = RuntimeCoordinator(engine: LLMEngine(), runSupervisor: RunSupervisor())
        let controller = ChatController(persistence: f.store.persistence)
        f.controls.lane = .init(runtime: runtime, controller: controller)
        f.controls.model = f.syntheticModel(named: "Fixture model")
        XCTAssertEqual(f.coordinator.hold(for: run), .notHeld)

        let other = try f.store.createThread(mode: .local)
        try f.store.updateChatSettings(other, operation: "name the busy chat") { $0.title = "Calc Qwen3.6" }
        controller.activeThreadReference = try f.store.persistence.reference(to: other, operation: "busy chat")
        controller.isGenerating = true
        XCTAssertEqual(f.coordinator.hold(for: run), .working(chat: "Calc Qwen3.6", isOwnChat: false))

        controller.activeThreadReference = try f.store.persistence.reference(to: f.thread, operation: "own chat")
        XCTAssertEqual(f.coordinator.hold(for: run), .working(chat: f.thread.displayTitle, isOwnChat: true))

        controller.isGenerating = false
        controller.activeThreadReference = nil
        XCTAssertEqual(f.coordinator.hold(for: run), .notHeld)
        XCTAssertEqual(f.coordinator.occurrence(forQueued: try XCTUnwrap(f.coordinator.pendingTurn(for: run)))?.id, run.id)

        // Taken out of its chat's queue, the run is cancelled and says so.
        try f.store.removeQueuedTurn(try XCTUnwrap(f.coordinator.pendingTurn(for: run)))
        f.coordinator.synchronizeRuns()
        XCTAssertEqual(run.status, .cancelled)
        XCTAssertEqual(f.coordinator.hold(for: run), .notHeld)
        let status = ScheduledTaskRowPolicy.status(.init(
            state: task.state, nextRunAt: task.nextRunAt, open: nil,
            latest: .init(status: run.status, reachedChat: run.agentRunID != nil,
                          chatExists: f.coordinator.thread(id: run.targetThreadID) != nil)))
        XCTAssertEqual(status, .cancelled(removedFromQueue: true))
        XCTAssertTrue(f.coordinator.tasks.contains { $0.id == task.id }, "The task stays in the list")
        XCTAssertEqual(f.coordinator.openTaskCount, 0)
    }
}

/// What the rows and the dialog say, checked as text.
final class ScheduledTaskPresentationTests: XCTestCase {
    private var calendar: Calendar {
        var calendar = Calendar(identifier: .gregorian)
        calendar.timeZone = TimeZone(identifier: "Asia/Manila")!
        return calendar
    }
    private var copy: ScheduledTaskCopy { .init(language: english, calendar: calendar) }

    private func date(_ day: Int, _ hour: Int, _ minute: Int) -> Date {
        calendar.date(from: DateComponents(year: 2026, month: 11, day: day, hour: hour, minute: minute))!
    }

    /// Fixed render clock for relative schedule labels.
    private var now: Date { date(20, 23, 20) }

    private func summary(_ change: (inout ScheduledTaskSummary.Input) -> Void = { _ in }) -> ScheduledTaskSummary {
        var input = ScheduledTaskSummary.Input(
            firstRun: date(21, 4, 0), recurrence: .once, destination: .thisChat, mode: .agent,
            modelName: "Agents-A1-4bit", folderName: "a1-4bit", access: .allowCommands)
        change(&input)
        return ScheduledTaskSummary.make(input, now: now, copy: copy)
    }

    func testTheSentenceOfAOneTimeTaskIsTheCanvasSentence() {
        let once = summary()
        XCTAssertEqual(plain(once.sentence),
            "Runs tomorrow at 4:00 AM, in 4 h 40 min, in this chat: Agent mode with Agents-A1-4bit, full access to a1-4bit.")
        XCTAssertEqual(plain(once.emphasis), "tomorrow at 4:00 AM")
        XCTAssertEqual(once.note, "LLMmini has to be open. This Mac stays awake until then. Approvals still wait in the chat.")
        XCTAssertNotNil(once.sentence.range(of: once.emphasis), "The dialog sets the time in bold")

        let today = summary { $0.firstRun = self.date(20, 23, 40) }
        XCTAssertEqual(plain(today.sentence),
            "Runs today at 11:40 PM, in 20 min, in this chat: Agent mode with Agents-A1-4bit, full access to a1-4bit.")

        let later = summary { $0.firstRun = self.date(28, 4, 0) }
        XCTAssertEqual(plain(later.sentence),
            "Runs Sat, Nov 28 at 4:00 AM, in 7 d 4 h, in this chat: Agent mode with Agents-A1-4bit, full access to a1-4bit.")
        XCTAssertEqual(later.note,
            "LLMmini has to be open. This Mac stays awake for the last 24 hours before it. Approvals still wait in the chat.")
        XCTAssertEqual(ScheduledTaskSummary.awakeHorizon, 24 * 60 * 60)
    }

    func testRepeatingTasksSayTheirRepeatAndTheirNextTime() {
        let daily = summary {
            $0.firstRun = self.date(20, 23, 40); $0.recurrence = .daily; $0.destination = .newChat
            $0.modelName = "Qwen3.6-35B-A3B-4bit"; $0.folderName = "Qwen 3.6 Calc test"; $0.access = .askBeforeChanges
        }
        XCTAssertEqual(plain(daily.sentence),
            "Runs every day at 11:40 PM, next in 20 min, in a new chat each time: Agent mode with Qwen3.6-35B-A3B-4bit, asks before changes in Qwen 3.6 Calc test.")
        XCTAssertEqual(plain(daily.emphasis), "every day at 11:40 PM")

        let weekdays = summary {
            $0.firstRun = self.date(23, 2, 0); $0.recurrence = .weekdays; $0.access = .allowFileEdits
        }
        XCTAssertEqual(plain(weekdays.sentence),
            "Runs every weekday at 2:00 AM, next in 2 d 2 h, in this chat: Agent mode with Agents-A1-4bit, works freely in a1-4bit.")

        let weekly = summary { $0.recurrence = .weekly }
        XCTAssertEqual(plain(weekly.emphasis), "every week on Saturday at 4:00 AM")
        let hourly = summary { $0.recurrence = .hourly; $0.firstRun = self.date(21, 0, 0) }
        XCTAssertEqual(plain(hourly.sentence),
            "Runs every hour, next in 40 min, in this chat: Agent mode with Agents-A1-4bit, full access to a1-4bit.")
    }

    func testTheSentenceFollowsTheModeTheChatAndTheMissedPolicy() {
        let chat = summary { $0.mode = .chat; $0.modelName = nil; $0.folderName = nil; $0.destination = .newChat }
        XCTAssertEqual(plain(chat.sentence),
            "Runs tomorrow at 4:00 AM, in 4 h 40 min, in a new chat each time: Chat mode with the chat's model.")
        XCTAssertEqual(chat.note, "LLMmini has to be open. This Mac stays awake until then.")

        let computer = summary { $0.mode = .computer; $0.folderName = nil; $0.appName = "Safari" }
        XCTAssertEqual(plain(computer.sentence),
            "Runs tomorrow at 4:00 AM, in 4 h 40 min, in this chat: Computer mode with Agents-A1-4bit, using Safari.")

        let missed = summary { $0.missedPolicy = .skip; $0.keepsMacAwake = false }
        XCTAssertEqual(missed.note, "LLMmini has to be open. A missed run is skipped. Approvals still wait in the chat.")

        let paused = summary { $0.isPaused = true }
        XCTAssertEqual(plain(paused.sentence),
            "Paused. After Resume it runs tomorrow at 4:00 AM, in this chat: Agent mode with Agents-A1-4bit, full access to a1-4bit.")
        XCTAssertEqual(paused.note, "LLMmini has to be open. Approvals still wait in the chat.")

        let past = summary { $0.firstRun = self.date(20, 3, 0) }
        XCTAssertEqual(past.sentence, "This time has passed. Choose a later time to run the task again.")
        XCTAssertEqual(past.emphasis, "")
        XCTAssertEqual(past.note, "")
    }

    func testEveryReasonADueTaskWaitsHasItsOwnStateLine() {
        let lines: [(ScheduledTaskHold, String)] = [
            (.working(chat: "Calc Qwen3.6", isOwnChat: false), "Waiting · another chat is working (Calc Qwen3.6)"),
            (.working(chat: nil, isOwnChat: false), "Waiting · another chat is working"),
            (.working(chat: "Calc A1-4bit", isOwnChat: true), "Waiting · this chat is still working"),
            (.approval(chat: "Calc Qwen3.6"), "Waiting · an approval is pending (Calc Qwen3.6)"),
            (.approval(chat: nil), "Waiting · an approval is pending"),
            (.modelBusy, "Waiting · a model is loading"),
            (.loading(model: "Agents-A1-4bit"), "Loading Agents-A1-4bit…"),
            (.loadConfirmation(model: "Qwen3.8-27B-4bit"), "Waiting · Qwen3.8-27B-4bit needs your confirmation to load"),
            (.modelUnavailable, "Waiting · its model is unavailable"),
            (.folderDenied, "Waiting · macOS denied access to the folder"),
            (.retrying(date(21, 4, 2)), "Waiting · could not start, trying again"),
            (.notHeld, "Waiting to start"),
        ]
        for (hold, expected) in lines {
            let status = ScheduledTaskRowPolicy.status(.init(
                state: .finished, nextRunAt: nil, open: .init(status: .queued, hold: hold), latest: nil))
            XCTAssertEqual(status, .held(hold))
            XCTAssertEqual(ScheduledTaskRowPolicy.text(status, now: now, copy: copy), expected)
            XCTAssertEqual(ScheduledTaskRowPolicy.action(status, state: .finished), .openChat,
                           "A due task is looked at in its chat")
            XCTAssertEqual(ScheduledTaskRowPolicy.mark(status), ScheduledTaskRowMark.plain,
                           "Nothing is blue while no model works on it")
        }
    }

    func testAReasonOnlyTheSchedulerNotedIsShownAsItNotedIt() {
        let note = "Waiting: Both model slots are assigned. Finish their tasks before choosing another model."
        var status = ScheduledTaskRowPolicy.status(.init(
            state: .finished, open: .init(status: .queued, hold: .notHeld, note: note), latest: nil))
        XCTAssertEqual(status, .waiting(note))
        XCTAssertEqual(ScheduledTaskRowPolicy.text(status, now: now, copy: copy), note)
        XCTAssertEqual(ScheduledTaskRowPolicy.action(status, state: .finished), .openChat)
        // A known cause is said in the row's own words; the note stays in the tooltip.
        status = ScheduledTaskRowPolicy.status(.init(
            state: .finished, open: .init(status: .queued, hold: .modelBusy, note: note), latest: nil))
        XCTAssertEqual(status, .held(.modelBusy))
        status = ScheduledTaskRowPolicy.status(.init(
            state: .finished, open: .init(status: .queued, hold: .notHeld, note: ""), latest: nil))
        XCTAssertEqual(status, .held(.notHeld))
    }

    func testARowSaysTheStateOfTheTaskAndOffersItsAction() {
        func row(_ facts: ScheduledTaskRowFacts) -> (String, ScheduledTaskRowAction, ScheduledTaskRowMark) {
            let status = ScheduledTaskRowPolicy.status(facts)
            return (ScheduledTaskRowPolicy.text(status, now: now, copy: copy),
                    ScheduledTaskRowPolicy.action(status, state: facts.state), ScheduledTaskRowPolicy.mark(status))
        }
        let started = date(20, 23, 0)
        let running = ScheduledTaskRowFacts.Run(status: .running, startedAt: started,
                                                plan: .init(step: 3, total: 14), reachedChat: true)
        var result = row(.init(state: .active, nextRunAt: date(21, 23, 0), open: running, latest: running))
        XCTAssertEqual(result.0, "Running · step 3 of 14 · 20 min")
        XCTAssertEqual(result.1, .openChat)
        XCTAssertEqual(result.2, .working)

        result = row(.init(state: .active, nextRunAt: date(21, 23, 0),
                           open: .init(status: .running, startedAt: started, reachedChat: true), latest: nil))
        XCTAssertEqual(result.0, "Running · 20 min", "A run without a plan has no step to name")

        result = row(.init(state: .active, nextRunAt: date(21, 4, 0)))
        XCTAssertEqual(result.0, "in 4 h 40 min")
        XCTAssertEqual(result.1, .runNow)
        XCTAssertEqual(result.2, ScheduledTaskRowMark.plain)

        result = row(.init(state: .paused, nextRunAt: date(23, 2, 0)))
        XCTAssertEqual(result.0, "Paused")
        XCTAssertEqual(result.1, .resume)
        XCTAssertEqual(result.2, .paused)

        let failed = ScheduledTaskRowFacts.Run(status: .failed, plan: .init(step: 8, total: 12), reachedChat: true)
        result = row(.init(state: .finished, latest: failed))
        XCTAssertEqual(result.0, "Failed at step 8 of 12")
        XCTAssertEqual(result.1, .openChat)
        XCTAssertEqual(result.2, .failed)

        result = row(.init(state: .finished, latest: .init(status: .failed, reachedChat: true)))
        XCTAssertEqual(result.0, "Failed")
        result = row(.init(state: .finished, latest: .init(status: .failed, reachedChat: false)))
        XCTAssertEqual(result.0, "Failed to start")
        XCTAssertEqual(result.1, .runNow)
        result = row(.init(state: .finished, latest: .init(status: .failed, reachedChat: false, neededLoadConfirmation: true)))
        XCTAssertEqual(result.0, "Failed to start · the model needs your confirmation to load")

        result = row(.init(state: .finished, latest: .init(status: .cancelled, reachedChat: false)))
        XCTAssertEqual(result.0, "Cancelled · removed from the queue")
        XCTAssertEqual(result.1, .runNow)
        result = row(.init(state: .finished, latest: .init(status: .cancelled, reachedChat: true)))
        XCTAssertEqual(result.0, "Cancelled")
        result = row(.init(state: .finished, latest: .init(status: .cancelled, reachedChat: false, chatExists: false)))
        XCTAssertEqual(result.0, "Cancelled")

        result = row(.init(state: .finished, latest: .init(status: .completed, reachedChat: true)))
        XCTAssertEqual(result.0, "Completed")
        XCTAssertEqual(result.1, .openChat)
        result = row(.init(state: .active, nextRunAt: date(21, 23, 0), latest: .init(status: .completed, reachedChat: true)))
        XCTAssertEqual(result.0, "in 23 h 40 min", "A repeating task whose last run completed shows its next time")

        result = row(.init(state: .missed, latest: .init(status: .missed)))
        XCTAssertEqual(result.0, "Missed · LLMmini was closed or the Mac was asleep")
        result = row(.init(state: .active, nextRunAt: date(21, 4, 0), needsAppAccess: true))
        XCTAssertEqual(result.0, "Needs app access")
        result = row(.init(state: .active, nextRunAt: date(21, 4, 0),
                           open: .init(status: .waitingForApproval, reachedChat: true), latest: nil))
        XCTAssertEqual(result.0, "Waiting for approval")
        XCTAssertEqual(result.2, .waitingForUser)
        result = row(.init(state: .finished, open: .init(status: .paused, reachedChat: true), latest: nil))
        XCTAssertEqual(result.0, "Paused in its chat")
        XCTAssertEqual(result.1, .openChat)
    }

    // MARK: An occurrence that never started

    private var changedNote: String { ScheduledTaskError.computerAppChanged("Safari").localizedDescription }

    func testARefusalIsRecognisedFromItsSavedNote() {
        XCTAssertEqual(ScheduledRunRefusal.classify(changedNote), .appChanged)
        XCTAssertEqual(ScheduledRunRefusal.classify("Could not start: " + changedNote), .appChanged)
        XCTAssertEqual(ScheduledRunRefusal.classify(ScheduledTaskError.computerAppChanged("Google Chrome").localizedDescription),
                       .appChanged, "Whatever the app is called")
        XCTAssertEqual(ScheduledRunRefusal.classify(AgentRuntime.ComputerRecoveryReason.scheduledApplicationChanged.message), .appChanged)
        XCTAssertEqual(ScheduledRunRefusal.classify(ScheduledTaskError.computerAccessMissing.localizedDescription), .appAccessMissing)
        XCTAssertEqual(ScheduledRunRefusal.classify(ScheduledTaskError.needsTaskAppAccess.localizedDescription), .appAccessMissing)
        XCTAssertEqual(ScheduledRunRefusal.classify(ComputerAppAccessError.permissionRequired.localizedDescription), .permissions)
        for other in ["Skipped: the previous run had not finished.", "Skip missed run", "", "Safari"] {
            XCTAssertEqual(ScheduledRunRefusal.classify(other), .other, other)
        }
        XCTAssertEqual(ScheduledRunRefusal.classify(nil), .other)
        let sentence = ScheduledRunRefusal.firstSentence(changedNote)
        XCTAssertEqual(sentence.map { changedNote.hasPrefix($0) }, true)
        XCTAssertLessThan(sentence?.count ?? .max, changedNote.count, "One sentence of the two")
        XCTAssertEqual(ScheduledRunRefusal.firstSentence("Skipped: the previous run had not finished."),
                       "Skipped: the previous run had not finished.")
        XCTAssertNil(ScheduledRunRefusal.firstSentence(""))
    }

    func testAnAlertAboutAppAccessIsNotAnnouncedAsAStorageProblem() {
        var messages = AgentRuntime.ComputerRecoveryReason.allCases.map(\.message)
            + ComputerAppAccessError.allCases.map(\.localizedDescription)
        messages += [changedNote, ScheduledTaskError.computerAccessMissing.localizedDescription,
                     ScheduledTaskError.computerNeedsSameChat.localizedDescription,
                     "Resume requires the same application access. Allow the original app in Computer, or start a new task. Legacy window tasks cannot be converted into app access."]
        for message in messages { XCTAssertTrue(ScheduledRunRefusal.isAboutComputer(message), message) }
        for message in ["The chat could not be created locally: the disk is full.",
                        "The chat settings could not be saved: the store is read-only.",
                        ScheduledTaskError.unavailableModel.localizedDescription] {
            XCTAssertFalse(ScheduledRunRefusal.isAboutComputer(message), message)
        }
    }

    private func notice(_ change: (inout ScheduledTaskNotice.Facts) -> Void = { _ in }) -> ScheduledTaskNotice? {
        let access = UUID()
        var facts = ScheduledTaskNotice.Facts(runID: UUID(), taskID: UUID(), title: "Weather", status: .skipped,
            reachedChat: false, scheduledFor: date(20, 18, 40), note: changedNote, mode: .computer, appName: "Safari",
            grantRevision: access, refusedGrantRevision: access)
        change(&facts)
        return ScheduledTaskNotice.make(facts, now: now, copy: copy)
    }

    func testASkippedOccurrenceLeavesItsReasonAndItsFixInTheChat() throws {
        // Refused because the app changed: allow it again, or open the task.
        var card = try XCTUnwrap(notice())
        XCTAssertEqual(card.title, "Weather")
        XCTAssertEqual(plain(card.caption), "Skipped · Today, 6:40 PM")
        XCTAssertEqual(card.reason, changedNote)
        XCTAssertEqual(card.actions, [.allowApp("Safari"), .editTask])
        // The task has no access at all.
        card = try XCTUnwrap(notice { $0.grantRevision = nil; $0.refusedGrantRevision = nil
            $0.note = ScheduledTaskError.computerAccessMissing.localizedDescription })
        XCTAssertEqual(card.actions, [.allowApp("Safari"), .editTask])
        card = try XCTUnwrap(notice { $0.grantRevision = nil; $0.refusedGrantRevision = nil
            $0.note = "Skipped: the previous run had not finished." })
        XCTAssertEqual(card.actions, [.allowApp("Safari"), .editTask], "Without access the next run would be skipped too")
        // Allowed again since that occurrence: the card says so and offers the run.
        card = try XCTUnwrap(notice { $0.grantRevision = UUID() })
        XCTAssertEqual(card.reason, "Allowed for this task: Safari")
        XCTAssertEqual(card.actions, [.runNow, .editTask])
        card = try XCTUnwrap(notice { $0.refusedGrantRevision = nil })
        XCTAssertEqual(card.actions, [.runNow, .editTask], "An occurrence saved before its access was kept")
        // Refusals that are not about the app.
        card = try XCTUnwrap(notice { $0.note = "Skipped: the previous run had not finished." })
        XCTAssertEqual(card.reason, "Skipped: the previous run had not finished.")
        XCTAssertEqual(card.actions, [.editTask])
        card = try XCTUnwrap(notice { $0.note = ComputerAppAccessError.permissionRequired.localizedDescription })
        XCTAssertEqual(card.actions, [.editTask], "The dialog offers the macOS settings")
        card = try XCTUnwrap(notice { $0.mode = .agent; $0.appName = nil; $0.status = .failed
            $0.scheduledFor = self.date(19, 3, 0); $0.note = "Could not start: the model is unavailable." })
        XCTAssertEqual(plain(card.caption), "Failed to start · Yesterday, 3:00 AM")
        XCTAssertEqual(card.reason, "Could not start: the model is unavailable.")
        XCTAssertEqual(card.actions, [.editTask])
        card = try XCTUnwrap(notice { $0.note = nil; $0.mode = .chat })
        XCTAssertEqual(card.reason, "Skipped")
        // Nothing to say once the task is at work again, or when a run did reach the chat.
        XCTAssertNil(notice { $0.hasOpenRun = true })
        XCTAssertNil(notice { $0.reachedChat = true; $0.status = .failed })
        for status in [ScheduledTaskRunStatus.completed, .queued, .running, .paused, .missed, .cancelled, .incomplete] {
            XCTAssertNil(notice { $0.status = status }, status.rawValue)
        }
        XCTAssertEqual(FeedScheduledNoticeCard.title(.allowApp("Safari")), String(localized: "Allow \("Safari") for this task"))
        XCTAssertEqual(FeedScheduledNoticeCard.title(.editTask), String(localized: "Edit task"))
        XCTAssertEqual(FeedScheduledNoticeCard.title(.runNow), String(localized: "Run now"))
    }

    func testTheListSaysWhyAnOccurrenceWasSkipped() {
        func row(_ note: String?) -> (String, ScheduledTaskRowAction, ScheduledTaskRowMark) {
            let status = ScheduledTaskRowPolicy.status(.init(state: .finished, latest: .init(status: .skipped, note: note)))
            return (ScheduledTaskRowPolicy.text(status, now: now, copy: copy),
                    ScheduledTaskRowPolicy.action(status, state: .finished), ScheduledTaskRowPolicy.mark(status))
        }
        XCTAssertEqual(row(changedNote).0, "Skipped · Needs app access")
        XCTAssertEqual(row(ScheduledTaskError.computerAccessMissing.localizedDescription).0, "Skipped · Needs app access")
        XCTAssertEqual(row("Skipped: the previous run had not finished.").0, "Skipped: the previous run had not finished.",
                       "A note that already says so is not prefixed again")
        XCTAssertEqual(row(ComputerAppAccessError.permissionRequired.localizedDescription).0,
                       "Skipped · " + ComputerAppAccessError.permissionRequired.localizedDescription)
        XCTAssertEqual(row(nil).0, "Skipped")
        XCTAssertEqual(row(changedNote).1, .runNow)
        XCTAssertEqual(row(changedNote).2, ScheduledTaskRowMark.plain)
    }

    func testTheCardOfARunInItsChatStatesTheTasksOwnModeAndPlace() {
        XCTAssertEqual(ScheduledTaskRowPolicy.cardFacts(recurrence: .once, mode: .computer, model: "Agents-A1-4B",
            folder: "a1-4bit", app: "Safari", copy: copy), ["Once", "Computer", "Agents-A1-4B", "Safari"])
        XCTAssertEqual(ScheduledTaskRowPolicy.cardFacts(recurrence: .daily, mode: .agent, model: "Agents-A1-4bit",
            folder: "a1-4bit", app: "Safari", copy: copy), ["Every day", "Agent", "Agents-A1-4bit", "a1-4bit"])
        XCTAssertEqual(ScheduledTaskRowPolicy.cardFacts(recurrence: nil, mode: .chat, model: nil,
            folder: "a1-4bit", app: "Safari", copy: copy), ["Chat"])
        XCTAssertEqual(ScheduledTaskRowPolicy.cardFacts(recurrence: .once, mode: .computer, model: "", folder: nil, app: nil, copy: copy),
                       ["Once", "Computer"])
        XCTAssertEqual(ComposerWorkMode.title(.chat, scheduledComputerApplication: "Safari"),
                       ComposerWorkMode.computer.title + " · Safari")
        XCTAssertEqual(ComposerWorkMode.title(.agent, scheduledComputerApplication: nil), ComposerWorkMode.agent.title)
        XCTAssertEqual(ComposerWorkMode.title(.chat, scheduledComputerApplication: ""), ComposerWorkMode.chat.title)
    }

    // MARK: The dialog's app access

    func testAnAppPermissionStandsForTheAppAndItsInputNotForTheModel() {
        let chat = ChatRuntimeIdentity(scope: nil, threadID: UUID())
        let scope = ScheduledAppPermissionScope(appID: "com.apple.Safari", observationMode: .accessibleText,
                                                taskMode: .computer, chat: chat)
        XCTAssertEqual(Mirror(reflecting: scope).children.compactMap(\.label), ["appID", "observationMode", "taskMode", "chat"],
                       "The model, the time, the title and the instructions are not part of a permission")
        var other = scope
        other.appID = "com.google.Chrome"
        XCTAssertNotEqual(other, scope)
        other = scope; other.observationMode = .visual
        XCTAssertNotEqual(other, scope)
        other = scope; other.taskMode = .agent
        XCTAssertNotEqual(other, scope)
        other = scope; other.chat = ChatRuntimeIdentity(scope: nil, threadID: UUID())
        XCTAssertNotEqual(other, scope)
    }

    func testTheAppRowsSayOneOfThreeThings() {
        let none = ScheduledAppAccessState.make(appName: nil, isAllowed: false)
        XCTAssertEqual(none, .noApp)
        XCTAssertEqual(ScheduledAppAccessState.make(appName: "", isAllowed: true), .noApp)
        XCTAssertNil(none.allowButtonApp)
        XCTAssertEqual(none.hint(copy: copy), "Choose an app and allow it for this task before scheduling.")
        let needs = ScheduledAppAccessState.make(appName: "Safari", isAllowed: false)
        XCTAssertEqual(needs.allowButtonApp, "Safari")
        XCTAssertEqual(needs.hint(copy: copy), "Needs app access")
        let allowed = ScheduledAppAccessState.make(appName: "Safari", isAllowed: true)
        XCTAssertNil(allowed.allowButtonApp, "An allowed app is one line of text, not a button to allow it")
        XCTAssertEqual(allowed.hint(copy: copy), "Allowed for this task: Safari")
    }

    func testThePlanPositionIsTheRunningStepElseTheFirstUnfinishedOne() {
        func plan(_ statuses: [AgentRuntime.TaskStatus]) -> ScheduledTaskPlanPosition? {
            ScheduledTaskPlanPosition(statuses.enumerated().map { .init(title: "Step \($0.offset + 1)", status: $0.element) })
        }
        XCTAssertNil(plan([]), "A run without a plan has no position")
        XCTAssertEqual(plan([.done, .done, .running, .pending]), .init(step: 3, total: 4))
        XCTAssertEqual(plan([.done, .pending, .pending]), .init(step: 2, total: 3))
        XCTAssertEqual(plan([.done, .blocked]), .init(step: 2, total: 2))
        XCTAssertNil(plan([.done, .done]))
    }

    func testTheFactsTheDayAndTheCountReadAsOnTheCanvas() {
        XCTAssertEqual(
            ScheduledTaskRowPolicy.facts(recurrence: .once, destination: .thisChat, mode: .agent,
                model: "Agents-A1-4bit", place: "a1-4bit", access: .allowCommands, copy: copy),
            "Once · This chat · Agent · Agents-A1-4bit · a1-4bit · Full access")
        // The folder mode label matches the composer.
        XCTAssertEqual(
            ScheduledTaskRowPolicy.facts(recurrence: .once, destination: .thisChat, mode: .agent,
                model: "Agents-A1-4bit", place: "a1-4bit", access: .allowFileEdits, copy: copy),
            "Once · This chat · Agent · Agents-A1-4bit · a1-4bit · Project folder")
        XCTAssertEqual(copy.title(ProjectAccessMode.allowFileEdits), "Project folder", "The Access picker's name")
        XCTAssertEqual(
            ScheduledTaskRowPolicy.facts(recurrence: .daily, destination: .newChat, mode: .agent,
                model: "Qwen3.6-35B-A3B-4bit", place: "Qwen 3.6 Calc test", access: .askBeforeChanges, copy: copy),
            "New chat each time · Agent · Qwen3.6-35B-A3B-4bit · Qwen 3.6 Calc test")
        XCTAssertEqual(
            ScheduledTaskRowPolicy.facts(recurrence: .once, destination: .thisChat, mode: .chat,
                model: nil, place: nil, access: nil, copy: copy),
            "Once · This chat · Chat · Chat model at run time")

        XCTAssertEqual(ScheduledTaskRowPolicy.dayLine(recurrence: .once, date: date(21, 4, 0), now: now, copy: copy), "Tomorrow")
        XCTAssertEqual(ScheduledTaskRowPolicy.dayLine(recurrence: .once, date: date(20, 3, 0), now: now, copy: copy), "Today")
        XCTAssertEqual(ScheduledTaskRowPolicy.dayLine(recurrence: .once, date: date(28, 4, 0), now: now, copy: copy), "Sat, Nov 28")
        XCTAssertEqual(ScheduledTaskRowPolicy.dayLine(recurrence: .daily, date: date(21, 23, 0), now: now, copy: copy), "Every day")
        XCTAssertEqual(ScheduledTaskRowPolicy.dayLine(recurrence: .weekdays, date: date(23, 2, 0), now: now, copy: copy), "Weekdays")
        XCTAssertEqual(plain(copy.time(date(21, 4, 0))), "4:00 AM")
        XCTAssertEqual(copy.shortDate(date(21, 4, 0)), "Sat, Nov 21")

        XCTAssertEqual(ScheduledTaskRowPolicy.count(tasks: 4, running: 1, waiting: 0, copy: copy), "4 tasks · 1 running")
        XCTAssertEqual(ScheduledTaskRowPolicy.count(tasks: 1, running: 0, waiting: 1, copy: copy), "1 task · 1 waiting")
        XCTAssertEqual(ScheduledTaskRowPolicy.count(tasks: 2, running: 0, waiting: 0, copy: copy), "2 tasks")
    }

    func testTheSameSentenceIsWrittenInTheOtherLanguages() throws {
        let russian = ScheduledTaskCopy(language: Locale(identifier: "ru"), calendar: calendar)
        let input = ScheduledTaskSummary.Input(
            firstRun: date(21, 4, 0), recurrence: .once, destination: .thisChat, mode: .agent,
            modelName: "Agents-A1-4bit", folderName: "a1-4bit", access: .allowCommands)
        let summary = ScheduledTaskSummary.make(input, now: now, copy: russian)
        XCTAssertEqual(plain(summary.sentence),
            "Запуск завтра в \(plain(russian.time(date(21, 4, 0)))), через 4 ч 40 мин, в этом чате: режим «Агент» с моделью Agents-A1-4bit, полный доступ к a1-4bit.")
        XCTAssertEqual(summary.note, "LLMmini должен быть открыт. До этого времени этот Mac не засыпает. Подтверждения по-прежнему ждут в чате.")
        XCTAssertNotNil(summary.sentence.range(of: summary.emphasis))
        XCTAssertEqual(ScheduledTaskRowPolicy.count(tasks: 4, running: 1, waiting: 0, copy: russian), "4 задачи · в работе: 1")
        XCTAssertEqual(ScheduledTaskRowPolicy.count(tasks: 5, running: 0, waiting: 0, copy: russian), "5 задач")

        // Every language keeps the four parts of the sentence and its time.
        for identifier in ["de", "es", "fr", "it", "pt-BR", "nl", "pl", "uk", "tr",
                           "zh-Hans", "zh-Hant", "ja", "ko", "hi", "id", "vi", "th"] {
            let copy = ScheduledTaskCopy(language: Locale(identifier: identifier), calendar: calendar)
            let translated = ScheduledTaskSummary.make(input, now: now, copy: copy)
            XCTAssertNotEqual(translated.sentence, ScheduledTaskSummary.make(input, now: now, copy: self.copy).sentence, identifier)
            XCTAssertTrue(translated.sentence.contains("Agents-A1-4bit"), identifier)
            XCTAssertTrue(translated.sentence.contains("a1-4bit"), identifier)
            XCTAssertNotNil(translated.sentence.range(of: translated.emphasis), identifier)
            XCTAssertFalse(translated.emphasis.isEmpty, identifier)
            XCTAssertFalse(translated.sentence.contains("%"), identifier)
            let first = String(translated.sentence.prefix(1))
            XCTAssertEqual(first, first.uppercased(with: copy.locale), identifier)
            XCTAssertFalse(translated.note.contains("。 "), identifier)
        }
    }

    @MainActor
    func testACustomDrawnPopUpOffersItsValuesInANativeMenu() {
        var chosen = ScheduledTaskRecurrence.once
        let items = LLMiniDialogSelect<ScheduledTaskRecurrence>.menuItems(
            ScheduledTaskRecurrence.allCases.map { .init(value: $0, title: copy.title($0), isEnabled: $0 != .hourly) },
            selection: .daily) { chosen = $0 }
        let menu = LLMiniMenuPresenter().menu(for: items + [.separator, .init(title: "Delete") { chosen = .once }])
        XCTAssertEqual(menu.items.map(\.title), ["Once", "Every hour", "Every day", "Every weekday", "Every week", "", "Delete"])
        XCTAssertEqual(menu.items.map { $0.state == .on }, [false, false, true, false, false, false, false])
        XCTAssertFalse(menu.items[1].isEnabled)
        XCTAssertTrue(menu.items[5].isSeparatorItem)
        menu.performActionForItem(at: 4)
        XCTAssertEqual(chosen, .weekly)
        menu.performActionForItem(at: 6)
        XCTAssertEqual(chosen, .once)
    }
}

/// The screens, rendered at the canvas sizes to PNG files the lead and the
/// owner can open. The views are mounted in a window that is never shown.
@MainActor
final class ScheduleDesignRenderTests: XCTestCase {
    override class func setUp() {
        super.setUp()
        TestProcessRegistry.shared.install()
    }

    private static let instructions = """
        You are an autonomous Swift software engineer. Your task is to build a complete native macOS **Calculator** application with a graphical interface using SwiftUI.

        Work directly in the current working directory. Do not create an additional root project folder. All source files, Git data, tests, and build artifacts must remain inside the current directory.

        Complete the entire development cycle autonomously: inspect the environment, create the project, initialize Git, implement the application, write tests, build, fix errors, and prepare the application for launch.

        Do not stop at planning or proposing. Do the work using the available tools.

        ## Working Rules

        - First run pwd, inspect the environment and the available tools.
        """

    private struct Catalog: ModelCatalogScanning {
        let models: [DiscoveredModel]
        func scan(roots: [URL]) async throws -> ModelCatalogSnapshot { .init(models: models) }
    }

    /// The four tasks of the canvas, in an isolated store.
    @MainActor
    private final class Specimen {
        let f: ScheduledTaskFixture
        let library: ModelLibrary
        private let models: [String: DiscoveredModel]
        private(set) var chats: [String: ChatThread] = [:]

        init() async throws {
            // The specimens' apps are fixtures: their code is never read.
            let fixture = try ScheduledTaskFixture(validateComputerIdentity: { _ in })
            var models: [String: DiscoveredModel] = [:]
            // Each fixture model supports tools, thinking and a 128K context window.
            for name in ["Qwen3.6-35B-A3B-4bit", "Agents-A1-4bit", "Qwen3.8-27B-4bit"] {
                models[name] = fixture.syntheticModel(named: name, capabilities: .init(
                    contextWindow: 131_072, toolCalling: .declared, thinkingControl: .declared))
            }
            fixture.controls.availableModels = Array(models.values)
            f = fixture
            self.models = models
            library = ModelLibrary(rootPaths: [], persistRootPaths: false,
                                   scanner: Catalog(models: models.values.sorted { $0.name < $1.name }))
            await library.scan()
        }

        func date(_ day: Int, _ hour: Int, _ minute: Int, _ second: Int = 0) -> Date {
            f.calendar.date(from: DateComponents(year: 2026, month: 11, day: day, hour: hour,
                                                 minute: minute, second: second))!
        }

        /// A chat with its own project folder, as the owner keeps one per test.
        func chat(folder: String) throws -> ChatThread {
            if let chat = chats[folder] { return chat }
            let url = f.directory.appendingPathComponent(folder, isDirectory: true)
            try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
            let chat = try f.store.createThread(mode: .local)
            try f.store.authorizeProjectRoot(WorkspaceRootValidator.validatedDirectory(url), for: chat,
                projectAccessMode: .askBeforeChanges, workspaceAccessMode: .trustReads)
            try f.store.updateChatSettings(chat, operation: "prepare specimen chat") { $0.agentMode = true }
            chats[folder] = chat
            return chat
        }

        func task(_ title: String, instructions: String = ScheduleDesignRenderTests.instructions, at date: Date,
                  recurrence: ScheduledTaskRecurrence = .once, destination: ScheduledTaskDestination = .thisChat,
                  model: String, folder: String, access: ProjectAccessMode = .askBeforeChanges) async throws -> ScheduledTask {
            let chat = try chat(folder: folder)
            let url = f.directory.appendingPathComponent(folder, isDirectory: true)
            let model = try XCTUnwrap(models[model])
            let configuration = try ScheduledTaskAccessConfiguration.make(
                url: url, mode: access,
                workspaceAccess: ProjectAccessPolicy.workspaceMode(for: access, preservingStrictReadsOn: chat),
                agent: true, context: true)
            return try await f.coordinator.create(.init(
                title: title, instructions: instructions, firstRunAt: date, recurrence: recurrence,
                destination: destination, creationCallID: nil,
                modelChoiceData: try JSONEncoder().encode(ChatModelChoice(model: model, use: .single)),
                modelDisplayName: model.name,
                accessConfigurationData: try JSONEncoder().encode(configuration),
                mode: .agent), origin: .user, in: chat)
        }

        /// Queues the task's due occurrence, as the scheduler does at its time.
        @discardableResult
        func due(_ task: ScheduledTask, at date: Date) async throws -> ScheduledTaskRun {
            f.controls.now = date
            await f.coordinator.materializeDueTasks(now: date)
            return try XCTUnwrap(task.latestRun, "\(task.title) did not become due")
        }

        /// Makes the occurrence the run its chat admitted, at a step of a plan.
        @discardableResult
        func admit(_ run: ScheduledTaskRun, status: AgentRunStatus, step: Int, of total: Int,
                   startedAt: Date) throws -> ChatThread {
            let chat = try XCTUnwrap(f.coordinator.thread(id: run.targetThreadID))
            let turn = try XCTUnwrap(f.coordinator.pendingTurn(for: run))
            let context = try XCTUnwrap(chat.modelContext)
            let record = AgentRunRecord(kind: "agent", goal: turn.prompt, status: status)
            var state = AgentRuntime.AgentState(task: turn.prompt)
            state.tasks = (1...total).map {
                .init(title: "Step \($0)", status: $0 < step ? .done : ($0 == step ? .running : .pending))
            }
            record.runtimeState = state
            context.insert(record)
            record.thread = chat
            record.createdAt = startedAt
            turn.admittedRunID = record.id
            try context.save()
            f.coordinator.synchronizeRuns()
            return chat
        }
    }

    /// The canvas artboard: the dialog on the dimmed window behind it.
    private struct Artboard<Content: View>: View {
        let dark: Bool
        @ViewBuilder var content: Content

        var body: some View {
            ZStack {
                Color(nsColor: dark ? NSColor(srgbRed: 0x0f / 255, green: 0x0f / 255, blue: 0x0e / 255, alpha: 1)
                                    : NSColor(srgbRed: 0xd8 / 255, green: 0xd6 / 255, blue: 0xcf / 255, alpha: 1))
                content
                    .fixedSize(horizontal: false, vertical: true)
                    .clipShape(RoundedRectangle(cornerRadius: 16, style: .continuous))
                    .overlay(RoundedRectangle(cornerRadius: 16, style: .continuous).strokeBorder(LLMiniUI.line))
                    .shadow(color: .black.opacity(dark ? 0.55 : 0.18), radius: 32, y: 24)
            }
            .environment(\.colorScheme, dark ? .dark : .light)
        }
    }

    private static var output: URL {
        URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent(".local/verification/schedule-design", isDirectory: true)
    }

    /// Draws the view at two pixels per point and writes it under the clone's
    /// `.local/verification/schedule-design`.
    private func render<V: View>(_ view: V, width: CGFloat, height: CGFloat, dark: Bool, name: String,
                                 file: StaticString = #filePath, line: UInt = #line) async throws {
        let size = CGSize(width: width, height: height)
        let host = NSHostingView(rootView: AnyView(
            Artboard(dark: dark) { view }.frame(width: width, height: height)))
        let window = N30OffscreenWindow.make(width: width, height: height, dark: dark)
        window.contentView = host
        host.frame = CGRect(origin: .zero, size: size)
        defer { window.contentView = nil; window.close() }
        host.layoutSubtreeIfNeeded()
        window.displayIfNeeded()
        try await Task.sleep(for: .milliseconds(350))
        host.layoutSubtreeIfNeeded()
        window.displayIfNeeded()
        let bitmap = try XCTUnwrap(NSBitmapImageRep(
            bitmapDataPlanes: nil, pixelsWide: Int(width * 2), pixelsHigh: Int(height * 2), bitsPerSample: 8,
            samplesPerPixel: 4, hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB,
            bytesPerRow: 0, bitsPerPixel: 0), file: file, line: line)
        bitmap.size = size
        host.cacheDisplay(in: host.bounds, to: bitmap)
        let data = try XCTUnwrap(bitmap.representation(using: .png, properties: [:]), file: file, line: line)
        XCTAssertGreaterThan(data.count, 20_000, "\(name) rendered nothing", file: file, line: line)
        try FileManager.default.createDirectory(at: Self.output, withIntermediateDirectories: true)
        try data.write(to: Self.output.appendingPathComponent(name + ".png"))
    }

    /// Draws a view of the chat itself on the conversation's background.
    private func renderPlain<V: View>(_ view: V, width: CGFloat, height: CGFloat, dark: Bool, name: String,
                                      file: StaticString = #filePath, line: UInt = #line) async throws {
        let size = CGSize(width: width, height: height)
        let host = NSHostingView(rootView: AnyView(
            ZStack(alignment: .top) { LLMiniUI.canvas; view }
                .frame(width: width, height: height)
                .environment(\.colorScheme, dark ? .dark : .light)))
        let window = N30OffscreenWindow.make(width: width, height: height, dark: dark)
        window.contentView = host
        host.frame = CGRect(origin: .zero, size: size)
        defer { window.contentView = nil; window.close() }
        host.layoutSubtreeIfNeeded()
        window.displayIfNeeded()
        try await Task.sleep(for: .milliseconds(350))
        host.layoutSubtreeIfNeeded()
        window.displayIfNeeded()
        let bitmap = try XCTUnwrap(NSBitmapImageRep(
            bitmapDataPlanes: nil, pixelsWide: Int(width * 2), pixelsHigh: Int(height * 2), bitsPerSample: 8,
            samplesPerPixel: 4, hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB,
            bytesPerRow: 0, bitsPerPixel: 0), file: file, line: line)
        bitmap.size = size
        host.cacheDisplay(in: host.bounds, to: bitmap)
        let data = try XCTUnwrap(bitmap.representation(using: .png, properties: [:]), file: file, line: line)
        XCTAssertGreaterThan(data.count, 8_000, "\(name) rendered nothing", file: file, line: line)
        try FileManager.default.createDirectory(at: Self.output, withIntermediateDirectories: true)
        try data.write(to: Self.output.appendingPathComponent(name + ".png"))
    }

    /// The canvas list: one task running, one due tomorrow, one paused, one
    /// that failed today. Returns the task the dialog specimens open.
    private func canvasTasks(_ s: Specimen) async throws -> ScheduledTask {
        // Today 3:00 AM: ran and failed at step 8 of 12.
        s.f.controls.now = s.date(20, 2, 0)
        let check = try await s.task("Build check · A1-4bit",
            instructions: "Run swift build and swift test in this folder. Fix only what fails, then report what changed.",
            at: s.date(20, 3, 0), model: "Agents-A1-4bit", folder: "a1-4bit")
        try s.admit(try await s.due(check, at: s.date(20, 3, 0, 1)), status: .failed, step: 8, of: 12,
                    startedAt: s.date(20, 3, 0, 2))

        // Every day at 11:00 PM: running since 11:00 PM, at step 3 of 14.
        s.f.controls.now = s.date(20, 22, 0)
        let nightly = try await s.task("Nightly calc · Qwen3.6", at: s.date(20, 23, 0), recurrence: .daily,
            destination: .newChat, model: "Qwen3.6-35B-A3B-4bit", folder: "Qwen 3.6 Calc test")
        try s.admit(try await s.due(nightly, at: s.date(20, 23, 0, 1)), status: .running, step: 3, of: 14,
                    startedAt: s.date(20, 23, 0, 2))

        // Weekdays at 2:00 AM, paused.
        let paused = try await s.task("Calc Qwen3.8-27B", at: s.date(23, 2, 0), recurrence: .weekdays,
            destination: .newChat, model: "Qwen3.8-27B-4bit", folder: "Qwen 3.8 27B 4 bit calc")
        try s.f.coordinator.setPaused(true, task: paused)

        // Tomorrow 4:00 AM, once, full access.
        let calc = try await s.task("Calc A1-4bit", at: s.date(21, 4, 0), model: "Agents-A1-4bit",
                                    folder: "a1-4bit", access: .allowCommands)
        s.f.controls.now = s.date(20, 23, 20)
        return calc
    }

    func testTheListRendersTheFourStatesOfTheCanvas() async throws {
        let s = try await Specimen()
        _ = try await canvasTasks(s)
        let now = s.date(20, 23, 20)
        XCTAssertEqual(s.f.coordinator.tasks.count, 4)
        for (dark, language, name) in [(true, "en_US", "tasks-dark"), (false, "en_US", "tasks-light"),
                                       (true, "ru", "tasks-dark-ru")] {
            try await render(
                ScheduledTasksView(coordinator: s.f.coordinator, newTaskThread: s.chats["a1-4bit"], now: now)
                    .environment(\.scheduledTaskLanguage, Locale(identifier: language)),
                width: 936, height: 640, dark: dark, name: name)
        }
    }

    func testTheListShowsWhatADueTaskWaitsFor() async throws {
        let s = try await Specimen()
        let calc = try await canvasTasks(s)
        // 4:00 AM comes while the nightly run is still working in its chat.
        let nightly = try XCTUnwrap(s.f.coordinator.tasks.first { $0.title.hasPrefix("Nightly") })
        let busyChat = try XCTUnwrap(s.f.coordinator.thread(id: nightly.inProgressRun?.targetThreadID))
        try s.f.store.updateChatSettings(busyChat, operation: "name specimen chat") { $0.title = "Nightly calc · Qwen3.6" }
        let runtime = RuntimeCoordinator(engine: LLMEngine(), runSupervisor: RunSupervisor())
        let controller = ChatController(persistence: s.f.store.persistence)
        s.f.controls.lane = .init(runtime: runtime, controller: controller)
        controller.activeThreadReference = try s.f.store.persistence.reference(to: busyChat, operation: "specimen busy chat")
        controller.isGenerating = true
        let waiting = try await s.due(calc, at: s.date(21, 4, 0, 1))
        XCTAssertEqual(waiting.status, .queued)
        XCTAssertEqual(s.f.coordinator.hold(for: waiting), .working(chat: "Nightly calc · Qwen3.6", isOwnChat: false))
        XCTAssertEqual(calc.state, .finished)
        XCTAssertEqual(s.f.coordinator.openTaskCount, 2, "The sidebar counts the running and the waiting task")

        // A third one was taken out of its chat's queue.
        s.f.controls.now = s.date(21, 4, 5)
        let removed = try await s.task("Calc Qwen Coder", at: s.date(21, 4, 10), model: "Qwen3.8-27B-4bit",
                                       folder: "Qwen Coder calc")
        let removedRun = try await s.due(removed, at: s.date(21, 4, 10, 1))
        try s.f.store.removeQueuedTurn(try XCTUnwrap(s.f.coordinator.pendingTurn(for: removedRun)))
        s.f.coordinator.synchronizeRuns()
        XCTAssertEqual(removedRun.status, .cancelled)

        let now = s.date(21, 4, 25)
        s.f.controls.now = now
        for (dark, name) in [(true, "tasks-waiting-dark"), (false, "tasks-waiting-light")] {
            try await render(
                ScheduledTasksView(coordinator: s.f.coordinator, newTaskThread: s.chats["a1-4bit"], now: now)
                    .environment(\.scheduledTaskLanguage, english),
                width: 936, height: 760, dark: dark, name: name)
        }
    }

    func testTheDialogRendersNewAndEditOnOneScreen() async throws {
        let s = try await Specimen()
        let calc = try await canvasTasks(s)
        let now = s.date(20, 23, 20)
        let chat = try XCTUnwrap(calc.thread)
        let seed = ScheduledTaskFormSeed.editing(calc)
        XCTAssertEqual(seed.projectMode, .allowCommands)
        XCTAssertEqual(seed.projectPath.map { URL(fileURLWithPath: $0).lastPathComponent }, "a1-4bit")
        let runtime = RuntimeCoordinator()
        for (dark, language, suffix) in [(true, "en_US", "dark"), (false, "en_US", "light"), (true, "ru", "dark-ru")] {
            let locale = Locale(identifier: language)
            try await render(
                ScheduleTaskSheet(thread: chat, coordinator: s.f.coordinator, seed: seed, now: now, language: locale)
                    .environment(s.library).environment(runtime).environment(\.scheduledTaskLanguage, locale),
                width: 960, height: 1060, dark: dark, name: "schedule-new-" + suffix)
            try await render(
                ScheduleTaskSheet(thread: chat, coordinator: s.f.coordinator, editing: calc, now: now, language: locale)
                    .environment(s.library).environment(runtime).environment(\.scheduledTaskLanguage, locale),
                width: 960, height: 1060, dark: dark, name: "schedule-edit-" + suffix)
        }
    }

    /// The dialog in each of the six modes, at one height: the rows a mode
    /// adds stand in a space every mode has.
    func testTheDialogRendersEveryModeAtOneHeight() async throws {
        let s = try await Specimen()
        let calc = try await canvasTasks(s)
        let now = s.date(20, 23, 20)
        let chat = try XCTUnwrap(calc.thread)
        let runtime = RuntimeCoordinator()
        let personas = AppPersonaLibrary(storageRootURL: s.f.directory.appendingPathComponent("Personas", isDirectory: true))
        let second = try XCTUnwrap(s.library.models.first { $0.name == "Qwen3.8-27B-4bit" })
        let documents = s.f.directory.appendingPathComponent("Contracts 2026", isDirectory: true)
        try FileManager.default.createDirectory(at: documents, withIntermediateDirectories: true)
        XCTAssertTrue(ScheduledTaskMode.allCases.allSatisfy(s.f.coordinator.supports))
        XCTAssertEqual(ScheduledThinkingPolicy.options(model: second, mode: .agent, chosen: .medium), ReasoningStrength.allCases)
        for mode in ScheduledTaskMode.allCases {
            var seed = ScheduledTaskFormSeed.editing(calc)
            seed.mode = mode
            var settings = ScheduledTaskRunSettings()
            settings.thinking = ReasoningStrength.medium.rawValue
            settings.reasoningLimit = 4_096
            settings.contextCapTokens = 0
            switch mode {
            case .agent:
                break
            case .computer:
                seed.projectPath = nil; seed.projectMode = .chatOnly
                seed.appBundleIdentifier = "com.apple.Safari"
            case .council:
                seed.projectPath = nil; seed.projectMode = .chatOnly
                settings.council = .standard
            case .comparison:
                seed.projectPath = nil; seed.projectMode = .chatOnly
                settings.comparison = .init(second: try ChatModelChoice(model: second, use: .single), secondName: second.name)
            case .documents:
                seed.projectPath = nil; seed.projectMode = .chatOnly
                settings.documents = .init(path: documents.path, bookmark: Data([1]))
            case .chat:
                seed.projectPath = nil; seed.projectMode = .chatOnly
            }
            seed.runSettings = settings
            for dark in mode == .agent ? [true, false] : [true] {
                try await render(
                    ScheduleTaskSheet(thread: chat, coordinator: s.f.coordinator, seed: seed, now: now, language: english)
                        .environment(s.library).environment(runtime).environment(personas)
                        .environment(\.scheduledTaskLanguage, english),
                    width: 960, height: 1060, dark: dark,
                    name: "schedule-mode-" + mode.rawValue + (dark ? "-dark" : "-light"))
            }
        }
        // A time that has passed: the sentence says so and the main button waits.
        var passed = ScheduledTaskFormSeed.editing(calc)
        passed.firstRun = s.date(20, 22, 0)
        try await render(
            ScheduleTaskSheet(thread: chat, coordinator: s.f.coordinator, seed: passed, now: now, language: english)
                .environment(s.library).environment(runtime).environment(personas)
                .environment(\.scheduledTaskLanguage, english),
            width: 960, height: 1060, dark: true, name: "schedule-time-passed-dark")
        // The longest strings: Russian, in the mode with the most rows of text.
        var russian = ScheduledTaskFormSeed.editing(calc)
        russian.mode = .comparison
        russian.projectPath = nil; russian.projectMode = .chatOnly
        var settings = ScheduledTaskRunSettings()
        settings.thinking = ReasoningStrength.high.rawValue
        settings.reasoningLimit = ReasoningBudgetPolicy.unlimited
        settings.comparison = .init(second: try ChatModelChoice(model: second, use: .single), secondName: second.name)
        russian.runSettings = settings
        let locale = Locale(identifier: "ru")
        try await render(
            ScheduleTaskSheet(thread: chat, coordinator: s.f.coordinator, seed: russian, now: now, language: locale)
                .environment(s.library).environment(runtime).environment(personas)
                .environment(\.scheduledTaskLanguage, locale),
            width: 960, height: 1060, dark: true, name: "schedule-mode-comparison-dark-ru")
    }

    /// A task given a new time after a run that was stopped or failed says
    /// when it runs next, and keeps that run after it.
    func testTheListShowsTheNextTimeOfATaskPlannedAgain() async throws {
        let s = try await Specimen()
        _ = try await canvasTasks(s)
        let now = s.date(20, 23, 20)
        let check = try XCTUnwrap(s.f.coordinator.tasks.first { $0.title.hasPrefix("Build check") })
        XCTAssertEqual(check.latestRun?.status, .failed)
        var draft = try editDraft(of: check)
        draft.firstRunAt = s.date(21, 3, 0)
        var settings = ScheduledTaskRunSettings()
        settings.thinking = ReasoningStrength.medium.rawValue
        settings.reasoningLimit = 4_096
        draft.runSettings = settings
        try await s.f.coordinator.edit(check, with: draft)
        XCTAssertEqual(check.state, .active)

        // A second one was taken out of its queue and then planned again.
        s.f.controls.now = s.date(20, 23, 5)
        let stopped = try await s.task("Calc Qwen Coder", at: s.date(20, 23, 10), model: "Qwen3.8-27B-4bit",
                                       folder: "Qwen Coder calc")
        let stoppedRun = try await s.due(stopped, at: s.date(20, 23, 10, 1))
        try s.f.store.removeQueuedTurn(try XCTUnwrap(s.f.coordinator.pendingTurn(for: stoppedRun)))
        s.f.coordinator.synchronizeRuns()
        XCTAssertEqual(stoppedRun.status, .cancelled)
        s.f.controls.now = now
        var again = try editDraft(of: stopped)
        again.firstRunAt = s.date(21, 1, 30)
        try await s.f.coordinator.edit(stopped, with: again)

        let copy = ScheduledTaskCopy(language: english, calendar: s.f.calendar)
        for (task, expected) in [(check, "last run: Failed at step 8 of 12"), (stopped, "last run: Cancelled")] {
            let latest = try XCTUnwrap(task.latestRun)
            let facts = ScheduledTaskRowFacts(state: task.state, nextRunAt: task.nextRunAt, latest: .init(
                status: latest.status, plan: ScheduledTaskPlanPosition(s.f.coordinator.planTasks(for: latest)),
                reachedChat: latest.agentRunID != nil, chatExists: s.f.coordinator.thread(id: latest.targetThreadID) != nil))
            guard case .upcoming = ScheduledTaskRowPolicy.status(facts) else { return XCTFail("\(task.title) is not shown as planned") }
            XCTAssertEqual(ScheduledTaskRowPolicy.lastOutcome(facts).map {
                ScheduledTaskRowPolicy.lastOutcomeText($0, now: now, copy: copy)
            }, expected)
        }
        for (dark, name) in [(true, "tasks-replanned-dark"), (false, "tasks-replanned-light")] {
            try await render(
                ScheduledTasksView(coordinator: s.f.coordinator, newTaskThread: s.chats["a1-4bit"], now: now)
                    .environment(\.scheduledTaskLanguage, english),
                width: 936, height: 760, dark: dark, name: name)
        }
    }

    /// A chat with a task ahead shows the task's card before any run: an
    /// empty chat is not "What are we working on?" any more.
    func testAChatShowsItsTaskBeforeItRuns() async throws {
        let s = try await Specimen()
        let calc = try await canvasTasks(s)
        let now = s.date(20, 23, 20)
        let chat = try XCTUnwrap(calc.thread)
        var draft = try editDraft(of: calc)
        var settings = ScheduledTaskRunSettings()
        settings.thinking = ReasoningStrength.medium.rawValue
        settings.reasoningLimit = 4_096
        draft.runSettings = settings
        try await s.f.coordinator.edit(calc, with: draft)
        let upcoming = s.f.coordinator.upcomingTasks(in: chat)
        XCTAssertTrue(upcoming.contains { $0 === calc })
        let copy = ScheduledTaskCopy(language: english, calendar: s.f.calendar)
        let card = ChatUpcomingScheduledTasks.card(calc, in: chat, coordinator: s.f.coordinator, now: now, copy: copy)
        XCTAssertEqual(card.title, "Calc A1-4bit")
        XCTAssertEqual(card.started.map(plain), "tomorrow at 4:00 AM")
        XCTAssertEqual(card.facts, ["Once · This chat · Agent · Agents-A1-4bit · Thinking: Medium · 4K · a1-4bit · Full access"])
        for (dark, name) in [(true, "chat-upcoming-task-dark"), (false, "chat-upcoming-task-light")] {
            try await renderPlain(
                ChatUpcomingScheduledTasks(thread: chat, coordinator: s.f.coordinator, now: now, edit: { _ in })
                    .environment(\.scheduledTaskLanguage, english)
                    .frame(width: 720)
                    .padding(32),
                width: 784, height: 240, dark: dark, name: name)
        }
    }

    /// The Computer rows of the dialog in their three states, and the card a
    /// skipped occurrence leaves in its chat.
    func testTheComputerRowsRenderWithoutAnAppNeedingAccessAndAllowed() async throws {
        let s = try await Specimen()
        _ = try await canvasTasks(s)
        let now = s.date(20, 23, 20)
        let chat = try XCTUnwrap(s.chats["a1-4bit"])
        s.f.controls.now = now
        let apps = ScheduleDesignApps.coordinator(ScheduleDesignApps.safari, installed: [ScheduleDesignApps.chrome])
        XCTAssertEqual(apps.schedulableApps().map(\.applicationName), ["Google Chrome", "Safari"],
                       "Running apps and the installed browsers")
        let runtime = RuntimeCoordinator(engine: LLMEngine(), runSupervisor: RunSupervisor(), computerApps: apps)
        s.f.controls.lane = .init(runtime: runtime, controller: ChatController(persistence: s.f.store.persistence))
        s.f.controls.model = s.f.syntheticModel(named: "Agents-A1-4bit")
        var seed = ScheduledTaskFormSeed.editing(try XCTUnwrap(s.f.coordinator.tasks.first { $0.title == "Calc A1-4bit" }))
        seed.title = "Weather in Puerto Princesa"
        seed.instructions = "In Safari find tomorrow's weather for Puerto Princesa."
        seed.mode = .computer
        seed.projectPath = nil
        seed.appBundleIdentifier = ""
        func sheet(_ seed: ScheduledTaskFormSeed, editing: ScheduledTask? = nil, language: String = "en_US") -> some View {
            let locale = Locale(identifier: language)
            return Group {
                if let editing {
                    ScheduleTaskSheet(thread: chat, coordinator: s.f.coordinator, editing: editing, now: now, language: locale)
                } else {
                    ScheduleTaskSheet(thread: chat, coordinator: s.f.coordinator, seed: seed, now: now, language: locale)
                }
            }
            .environment(s.library).environment(runtime).environment(\.scheduledTaskLanguage, locale)
        }
        try await render(sheet(seed), width: 960, height: 860, dark: false, name: "schedule-computer-no-app-light")
        seed.appBundleIdentifier = ScheduleDesignApps.safari.bundleIdentifier
        try await render(sheet(seed), width: 960, height: 860, dark: false, name: "schedule-computer-needs-access-light")
        try await render(sheet(seed), width: 960, height: 860, dark: true, name: "schedule-computer-needs-access-dark")
        try await render(sheet(seed, language: "ru"), width: 960, height: 860, dark: false, name: "schedule-computer-needs-access-light-ru")

        // Allowed: a saved Computer task, opened for editing.
        let selection = try await apps.scheduledSelection(ScheduleDesignApps.safari, observationMode: .accessibleText)
        let task = try await s.f.coordinator.create(.init(title: seed.title, instructions: seed.instructions,
            firstRunAt: s.date(21, 8, 0), recurrence: .once, destination: .thisChat, creationCallID: nil,
            mode: .computer, computerSelection: selection), origin: .user, in: chat)
        try await render(sheet(seed, editing: task), width: 960, height: 860, dark: false, name: "schedule-computer-allowed-light")
        try await render(sheet(seed, editing: task), width: 960, height: 860, dark: true, name: "schedule-computer-allowed-dark")
        try await render(sheet(seed, editing: task, language: "ru"), width: 960, height: 860, dark: false,
                         name: "schedule-computer-allowed-light-ru")

        // The same task after its app changed: the dialog asks for it again.
        let changed = ScheduleDesignApps.coordinator(ScheduleDesignApps.safari, installed: [ScheduleDesignApps.chrome], valid: false)
        let changedRuntime = RuntimeCoordinator(engine: LLMEngine(), runSupervisor: RunSupervisor(), computerApps: changed)
        s.f.controls.lane = .init(runtime: changedRuntime, controller: ChatController(persistence: s.f.store.persistence))
        try await render(ScheduleTaskSheet(thread: chat, coordinator: s.f.coordinator, editing: task, now: now, language: english)
            .environment(s.library).environment(changedRuntime).environment(\.scheduledTaskLanguage, english),
            width: 960, height: 860, dark: false, name: "schedule-computer-changed-light")

        // The card in the chat, as it stands above the composer.
        let copy = ScheduledTaskCopy(language: english, calendar: s.f.calendar)
        let access = UUID()
        let facts = ScheduledTaskNotice.Facts(runID: UUID(), taskID: task.id, title: seed.title, status: .skipped,
            reachedChat: false, scheduledFor: s.date(20, 18, 40),
            note: ScheduledTaskError.computerAppChanged("Safari").localizedDescription, mode: .computer, appName: "Safari",
            grantRevision: access, refusedGrantRevision: access)
        var renewed = facts
        renewed.grantRevision = UUID()
        let refusedCard = try XCTUnwrap(ScheduledTaskNotice.make(facts, now: now, copy: copy))
        let renewedCard = try XCTUnwrap(ScheduledTaskNotice.make(renewed, now: now, copy: copy))
        for (dark, suffix) in [(false, "light"), (true, "dark")] {
            try await render(VStack(alignment: .leading, spacing: 12) {
                FeedScheduledNoticeCard(notice: refusedCard) { _ in }
                FeedScheduledNoticeCard(notice: renewedCard) { _ in }
                FeedScheduledTaskCard(task: .init(title: seed.title, started: "started 6:40 PM", instructions: seed.instructions,
                    facts: ScheduledTaskRowPolicy.cardFacts(recurrence: .once, mode: .computer, model: "Agents-A1-4B",
                                                            folder: nil, app: "Safari", copy: copy)), edit: {})
            }.padding(24).frame(width: 760).background(LLMiniUI.surfaceBase),
            width: 820, height: 420, dark: dark, name: "schedule-computer-chat-cards-" + suffix)
        }
    }

    func testTheRequirementsSheetRendersInTheSameLanguageOfForm() async throws {
        var draft = AgentTaskContractDraft(prompt: "")
        draft.command = "test"
        for (dark, name) in [(true, "requirements-dark"), (false, "requirements-light")] {
            try await render(
                TaskRequirementsReviewView(draft: draft, confirmationTitle: "Save") { _ in },
                width: 656, height: 1000, dark: dark, name: name)
        }
        draft.goalEnabled = true
        draft.fileContents = [.init(path: "Sources/Greeting.swift", expectedText: "func greeting() -> String { \"Hello\" }\n")]
        try await render(
            TaskRequirementsReviewView(draft: draft, confirmationTitle: "Save") { _ in },
            width: 656, height: 1560, dark: true, name: "requirements-goal-dark")
    }
}
