import Foundation
import Observation
import SwiftData
import SwiftUI

enum ScheduledTaskError: LocalizedError, Equatable {
    case unavailable
    case computerAppChanged(String)
    case scheduledTaskMissing
    case needsTaskAppAccess
    case computerAccessMissing
    case computerNeedsSameChat
    case invalidAccessConfiguration
    case scheduledAccessChanged
    case scheduledAccessLowered
    case accessChangedDuringApproval
    case temporaryChat
    case chatUnavailable
    case unavailableModel
    case emptyInstructions
    case instructionsTooLong(Int)
    case councilQuestionTooLong(Int)
    case inThePast
    case tooFar
    case tooManyInChat(Int)
    case tooManyActive(Int)
    case alreadyRunning
    case invalidReviewedContract
    case reviewedInstructionsChanged
    case reviewedContractUnavailable
    case notFound(String)
    case ambiguous(String)
    case invalidRunSettings
    case comparisonNeedsSecondModel
    case comparisonUnavailable
    case documentsNeedFolder
    case documentsUnavailable

    var errorDescription: String? {
        switch self {
        case .invalidRunSettings:
            String(localized: "The saved settings of this scheduled task are invalid. Open the task and save it again.")
        case .comparisonNeedsSecondModel:
            String(localized: "Choose the second model to compare with.")
        case .comparisonUnavailable:
            String(localized: "Model comparison is unavailable, so this task cannot run in Compare.")
        case .documentsNeedFolder:
            String(localized: "Choose the folder Documents reads.")
        case .documentsUnavailable:
            String(localized: "Documents is unavailable, so this task cannot run in Documents.")
        case .scheduledTaskMissing:
            String(localized: "This schedule or its run is no longer available. Start a new task.")
        case .computerAppChanged(let app):
            String(localized: "\(app) has changed since you allowed it for this task (for example after an update). Allow it again for this task.")
        case .needsTaskAppAccess:
            String(localized: "Choose an app and allow it for this task before scheduling.")
        case .computerAccessMissing:
            String(localized: "Needs app access for this scheduled task. Allow the app on the task card, then run again.")
        case .computerNeedsSameChat:
            String(localized: "Computer tasks must use the original chat. App access cannot be transferred to a new chat.")
        case .invalidAccessConfiguration:
            String(localized: "The scheduled folder or access settings are invalid or the folder was replaced. Select the folder and schedule the task again.")
        case .scheduledAccessChanged:
            String(localized: "Waiting for the scheduled folder and access settings to be applied in this chat.")
        case .scheduledAccessLowered:
            String(localized: "Not run: this chat's folder or access changed after the task was scheduled, and a task the model scheduled does not raise it again. Schedule the task again from this chat.")
        case .accessChangedDuringApproval:
            String(localized: "This chat's folder, access mode or model changed while the approval was open.")
        case .unavailable:
            "Scheduled tasks are unavailable."
        case .temporaryChat:
            "Scheduled tasks need a saved chat. Temporary chats are discarded when LLMmini quits."
        case .chatUnavailable:
            "The chat that owns this task is no longer available."
        case .unavailableModel:
            String(localized: "The model selected for this task is unavailable. Restore it in the model library to continue.")
        case .emptyInstructions:
            "Write what the task should do."
        case .instructionsTooLong(let bytes):
            "The instructions are too long. Keep them under \(bytes / 1_024) KB."
        case .councilQuestionTooLong:
            String(localized: "The scheduled instructions and date exceed the chat input limit. Shorten the instructions.")
        case .inThePast:
            "That time has already passed. Choose a later time."
        case .tooFar:
            "Choose a time within one year."
        case .tooManyInChat(let limit):
            "This chat already has \(limit) scheduled tasks. Delete one first."
        case .tooManyActive(let limit):
            "\(limit) tasks are already scheduled. Pause or delete one first."
        case .alreadyRunning:
            "The previous run of this task has not finished yet."
        case .invalidReviewedContract:
            String(localized: "The saved scheduled requirements are invalid. Review the task requirements again.")
        case .reviewedInstructionsChanged:
            String(localized: "The scheduled instructions changed after review. Review the task requirements again.")
        case .reviewedContractUnavailable:
            String(localized: "Reviewed scheduled requirements need an Agent chat with a project and no Computer or Council.")
        case .notFound(let identifier):
            "No scheduled task \"\(identifier)\" belongs to this chat."
        case .ambiguous(let identifier):
            "\"\(identifier)\" matches more than one task. Use the full 8-character ID."
        }
    }
}

/// Owns scheduled tasks while LLMmini is open. A due occurrence becomes an
/// ordinary queued request in its chat, so admission, approvals, recovery and
/// history stay the chat's own. The coordinator only loads the chat's model
/// when nothing else is using it, and records what became of each run.
@MainActor
@Observable
final class ScheduledTaskCoordinator {
    struct Lane {
        let runtime: RuntimeCoordinator
        let controller: ChatController
    }

    /// What the scheduler needs from model routing. A nil lane or model makes
    /// a run wait visibly instead of guessing another model.
    struct Environment {
        var lane: @MainActor (ChatThread) -> Lane?
        var model: @MainActor (ChatThread) -> DiscoveredModel?
        var validateLoading: @MainActor (ChatThread) throws -> Void = { _ in }
        var validateLoaded: @MainActor (ChatThread) throws -> Void = { _ in }
        var publishRoutes: @MainActor () -> Void = {}
        var beginPreparation: @MainActor (UUID) -> Bool = { _ in true }
        var endPreparation: @MainActor (UUID) -> Void = { _ in }
        var modelForChoice: @MainActor (ChatModelChoice) -> DiscoveredModel? = { _ in nil }
        var selectModelChoice: @MainActor (ChatModelChoice, ChatThread, QueuedTurn) throws -> Void = { _, _, _ in
            throw ScheduledTaskError.unavailableModel
        }
        var routeStamp: @MainActor (ChatThread) throws -> ChatModelRouteStamp? = { _ in nil }
        var validateComputerIdentity: @Sendable (ScheduledAppCodeIdentity) throws -> Void = { try $0.validateResolution() }
        /// Starts the two-model run the composer starts in Compare with the
        /// request a schedule queued. Nil where the app has no comparison.
        var startComparison: (@MainActor (ChatThread, QueuedTurn, ScheduledRequestPolicy.PreparedQueueExecution) throws -> Bool)? = nil
        /// Gives a Documents run its folder and its answering model and gets
        /// the runtime ready for it, as the composer does before it sends.
        /// Nil where the app has no Documents.
        var prepareDocuments: (@MainActor (ChatThread, QueuedTurn, ChatModelChoice, ScheduledTaskRunSettings.Documents,
                                           @escaping @MainActor () -> Bool) async throws -> Void)? = nil
        /// True while the runtime is set up for Documents; an ordinary run
        /// leaves that set-up before it loads its model.
        var needsOrdinaryPreparation: @MainActor () -> Bool = { false }
        var prepareOrdinaryRun: @MainActor () async throws -> Void = {}
        /// Every lane a run can hold while it waits for an approval.
        var lanes: @MainActor () -> [Lane] = { [] }
        /// Pauses the run that asked; it resumes from its chat.
        var pauseForApproval: @MainActor (Lane, ApprovalRequest) async -> Bool = { lane, request in
            await lane.controller.pauseTaskAndWait(for: request, using: lane.runtime)
        }
        /// A task without a model of its own is saved with the model its
        /// chat would run on at that moment, and refused when there is none.
        var namesModelAtCreation = false
    }

    private struct OccurrenceIntent: Equatable {
        let requestID: UUID
        let scheduledFor: Date
        let advancesSchedule: Bool
    }

    private struct StartAttempt {
        var count: Int
        var retryAt: Date
    }

    private struct RunResolution: Equatable {
        let status: ScheduledTaskRunStatus
        let detail: String?
        let agentRunID: UUID?
    }

    static let keepAwakeDefaultsKey = "LLMini.scheduledTasks.keepMacAwake"
    static let maximumStartAttempts = 3
    /// Power is held only for work due within this window.
    static let powerHorizon: TimeInterval = 24 * 60 * 60

    let store: ChatStore
    let calendar: Calendar
    private let environment: Environment
    private let clock: @MainActor () -> Date
    private let defaults: UserDefaults
    private let power: ScheduledTaskPowerAssertion?
    @ObservationIgnored private var startAttempts: [UUID: StartAttempt] = [:]
    @ObservationIgnored private var materializingDueTasks = false
    @ObservationIgnored private var lastMaterialization: Date?
    @ObservationIgnored private var lastWake: Date?
    @ObservationIgnored private var wakeObserver: ScheduledTaskWakeObserver?
    private var wakeRevision: UInt64 = 0
    @ObservationIgnored private var sleepBoundary: Date?
    @ObservationIgnored private var preparingRunID: UUID?
    @ObservationIgnored private var admissionRequest: UUID?
    @ObservationIgnored private let admissionIdentityPreparation = ScheduledComputerIdentityPreparation()
    @ObservationIgnored private let occurrenceIdentityPreparation = ScheduledComputerIdentityPreparation()
    @ObservationIgnored private var occurrenceRequests: [UUID: OccurrenceIntent] = [:]
    @ObservationIgnored private var occurrencePreparations = 0
    @ObservationIgnored private var appAccessPreparations = 0
    @ObservationIgnored private var creationPreparations = 0
    @ObservationIgnored private var creationRequests: [UUID: UUID] = [:]
    @ObservationIgnored private let creationIdentityPreparation = ScheduledComputerIdentityPreparation()
    @ObservationIgnored private var appAccessRequests: [UUID: UUID] = [:]
    /// Occurrences this session paused while they waited for an approval.
    @ObservationIgnored private var parkedRuns: Set<UUID> = []
    private var admissionSuspensionCount = 0
    @ObservationIgnored private var preparationWaiters: [CheckedContinuation<Void, Never>] = []
    @ObservationIgnored private var monitorErrorRevision: UInt64 = 0
    /// The latest scheduler problem that could not be recorded on a run.
    private(set) var lastError: String? {
        didSet { monitorErrorRevision &+= 1 }
    }
    /// Bumped after every saved change so lists re-read the schedule.
    private(set) var revision: UInt64 = 0

    init(
        store: ChatStore,
        environment: Environment,
        calendar: Calendar = .autoupdatingCurrent,
        defaults: UserDefaults = .standard,
        managesPower: Bool = true,
        clock: @escaping @MainActor () -> Date = { Date() }
    ) {
        self.store = store
        self.environment = environment
        self.calendar = calendar
        self.defaults = defaults
        self.power = managesPower ? ScheduledTaskPowerAssertion() : nil
        self.clock = clock
        if !AppLaunchPolicy.isIsolatedTestHost(environment: ProcessInfo.processInfo.environment) {
            wakeObserver = ScheduledTaskWakeObserver(onSleep: { [weak self] in self?.noteSleep(at: self?.clock() ?? .now) },
                onWake: { [weak self] in self?.noteWake(at: self?.clock() ?? .now) },
                onClockChange: { [weak self] in self?.wakeRevision &+= 1 })
        }
    }
    func noteSleep(at date: Date) { sleepBoundary = date; wakeRevision &+= 1 }
    func noteWake(at date: Date) { lastWake = date; wakeRevision &+= 1 }

    // MARK: - Reading

    /// Every task of a saved chat: scheduled ones soonest first, then paused,
    /// missed and done.
    var tasks: [ScheduledTask] {
        _ = revision
        return ((try? store.fetchScheduledTasks()) ?? []).sorted(by: Self.displayOrder)
    }

    var activeTaskCount: Int {
        tasks.filter { $0.state == .active }.count
    }

    /// Tasks that still have something ahead: a next time, or an occurrence
    /// that is due and waits or runs in its chat. A one-time task leaves
    /// `active` the moment its occurrence is queued, and is still not done.
    var openTaskCount: Int {
        tasks.filter { $0.state == .active || $0.inProgressRun != nil }.count
    }

    func tasks(ownedBy thread: ChatThread) -> [ScheduledTask] {
        thread.scheduledTasks.filter { !$0.isDeleted }.sorted(by: Self.displayOrder)
    }

    func thread(id: UUID?) -> ChatThread? {
        guard let id else { return nil }
        return store.threads.first { $0.id == id && !$0.isDeleted }
    }

    /// The not-yet-admitted request an occurrence placed in its chat.
    func pendingTurn(for run: ScheduledTaskRun) -> QueuedTurn? {
        guard let chat = thread(id: run.targetThreadID), let turnID = run.queuedTurnID else { return nil }
        return chat.queuedTurns.first { $0.id == turnID && !$0.isDeleted && $0.admittedRunID == nil }
    }

    /// The occurrence a queued request belongs to, when a schedule placed it.
    func occurrence(forQueued turn: QueuedTurn) -> ScheduledTaskRun? {
        guard !turn.isDeleted, turn.admittedRunID == nil else { return nil }
        return try? ScheduledRequestPolicy.occurrence(for: turn)
    }

    /// True when an occurrence that never started was refused by the memory
    /// policy: the loader's explanation always ends with this notice.
    func neededLoadConfirmation(_ run: ScheduledTaskRun) -> Bool {
        guard run.status == .failed, run.agentRunID == nil, let detail = run.detail else { return false }
        return detail.contains(String(localized: "Loading anyway may use swap, slow down this Mac or fail. This confirmation applies to one load only."))
    }

    /// The chat run an occurrence became, once its chat admitted it.
    func runRecord(for run: ScheduledTaskRun) -> AgentRunRecord? {
        guard let runID = run.agentRunID, let chat = thread(id: run.targetThreadID) else { return nil }
        return chat.runRecords.first { $0.id == runID && !$0.isDeleted }
    }

    /// The plan of an occurrence's run: live while the model works, otherwise
    /// as its chat saved it. Empty when the run has no plan.
    func planTasks(for run: ScheduledTaskRun) -> [AgentRuntime.TaskItem] {
        guard let record = runRecord(for: run), let chat = thread(id: run.targetThreadID) else { return [] }
        if ScheduledTaskRunStatusPolicy.status(for: record.status) == .running,
           let activity = environment.lane(chat)?.controller.presentationActivity(for: chat),
           !activity.state.isCouncil, !activity.tasks.isEmpty {
            return activity.tasks
        }
        guard let state = record.runtimeState, state.councilConfiguration == nil else { return [] }
        return state.tasks
    }

    /// Why a due occurrence is still waiting in its chat's queue. It reads
    /// the same conditions `startQueuedRuns` checks, in the same order, and
    /// changes nothing. `.notHeld` means nothing known holds it: the chat's
    /// queue admits it within a moment, or the run's saved detail says more.
    func hold(for run: ScheduledTaskRun) -> ScheduledTaskHold {
        guard !run.isDeleted, run.status == .queued,
              let chat = thread(id: run.targetThreadID), pendingTurn(for: run) != nil else { return .notHeld }
        let choice = try? ChatModelChoice.decode(run.modelChoiceData)
        if let choice, environment.modelForChoice(choice)?.isLoadable != true { return .modelUnavailable }
        guard let lane = environment.lane(chat) else {
            // With its own model the scheduler first selects it for the chat.
            return choice == nil ? .modelUnavailable : .notHeld
        }
        let model = choice.flatMap { environment.modelForChoice($0) } ?? environment.model(chat)
        let isPreparing = preparingRunID == run.id
        if lane.controller.pendingApproval != nil {
            return .approval(chat: title(ofWorking: lane.controller.activeThread))
        }
        if lane.controller.isGenerating {
            let active = lane.controller.activeThread
            return .working(chat: title(ofWorking: active), isOwnChat: active === chat)
        }
        if lane.runtime.runtimeOperationActive || lane.runtime.runSupervisor.hasActiveRun {
            if isPreparing, let model { return .loading(model: model.name) }
            return .modelBusy
        }
        guard let model, model.isLoadable else { return .modelUnavailable }
        // macOS refused the chat's folder the last time it was opened for a run.
        if lane.controller.projectFolderAccess.presentation(for: chat) != nil { return .folderDenied }
        let engine = lane.runtime.engine
        // A refused load is retried; with nothing loaded the same memory
        // policy the loader applies says whether it needs "Load anyway".
        if startAttempts[run.id] != nil, !engine.isModelLoaded,
           ModelLoadMemory.fittedLoad(model: model, policy: .current(defaults), defaults: defaults)
               .request.needsConfirmation {
            return .loadConfirmation(model: model.name)
        }
        if let retry = startAttempts[run.id]?.retryAt, retry > clock() { return .retrying(retry) }
        return .notHeld
    }

    /// The name a working chat is called by: its own title. A chat an
    /// earlier build named after the scheduler's request reads as its task.
    private func title(ofWorking chat: ChatThread?) -> String? {
        guard let chat else { return nil }
        let title = chat.displayTitle
        guard ScheduledTaskPromptPolicy.isSchedulerText(title) else { return title }
        return tasks.first { task in
            task.runs.contains { !$0.isDeleted && $0.targetThreadID == chat.id && $0.agentRunID != nil && !$0.status.isTerminal }
        }?.title ?? title
    }

    /// What a request a schedule queued says in its chat's queue: the task's
    /// title and the user's instructions, not the request written around them.
    func queuedRequest(for turn: QueuedTurn) -> (title: String, instructions: String)? {
        guard let task = occurrence(forQueued: turn)?.task else { return nil }
        return (task.title, task.instructions)
    }

    /// The tasks a chat shows before they run: the ones it owns that still
    /// have a time ahead, and any whose due occurrence waits in this chat's
    /// queue. Read from the chat's own relationships, so a chat that draws
    /// often does not fetch the schedule each time.
    func upcomingTasks(in thread: ChatThread) -> [ScheduledTask] {
        _ = revision
        guard !thread.isDeleted else { return [] }
        var found = thread.scheduledTasks.filter { !$0.isDeleted && ($0.state == .active || $0.state == .paused) }
        for turn in thread.queuedTurns where !turn.isDeleted && turn.admittedRunID == nil && turn.scheduledFor != nil {
            if let task = occurrence(forQueued: turn)?.task, !task.isDeleted,
               !found.contains(where: { $0 === task }) { found.append(task) }
        }
        // Once its run is in the chat, that run's own card stands for it.
        return found.filter { task in
            !task.runs.contains {
                !$0.isDeleted && $0.targetThreadID == thread.id && $0.agentRunID != nil && !$0.status.isTerminal
            }
        }.sorted(by: Self.displayOrder)
    }

    /// The app list and macOS permissions of the lane a chat's runs use.
    func computerApps(in thread: ChatThread) -> ComputerAppCoordinator? {
        environment.lane(thread)?.runtime.computerApps
    }

    func ownedTask(matching identifier: String, in thread: ChatThread) throws -> ScheduledTask {
        let needle = identifier.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard needle.count >= 4 else { throw ScheduledTaskError.notFound(identifier) }
        let matches = tasks(ownedBy: thread).filter { $0.id.uuidString.lowercased().hasPrefix(needle) }
        guard matches.count <= 1 else { throw ScheduledTaskError.ambiguous(identifier) }
        guard let task = matches.first else { throw ScheduledTaskError.notFound(identifier) }
        return task
    }

    private static func displayOrder(_ lhs: ScheduledTask, _ rhs: ScheduledTask) -> Bool {
        func rank(_ task: ScheduledTask) -> Int {
            switch task.state {
            case .active: 0
            case .paused: 1
            case .missed: 2
            case .finished: 3
            }
        }
        if rank(lhs) != rank(rhs) { return rank(lhs) < rank(rhs) }
        let left = lhs.nextRunAt ?? lhs.lastRunAt ?? lhs.createdAt
        let right = rhs.nextRunAt ?? rhs.lastRunAt ?? rhs.createdAt
        if left != right {
            let upcoming = lhs.state == .active || lhs.state == .paused
            return upcoming ? left < right : left > right
        }
        return lhs.createdAt < rhs.createdAt
    }

    func dismissError() {
        lastError = nil
    }

    // MARK: - Changing the schedule

    @discardableResult
    func create(
        _ draft: ScheduledTaskDraft,
        origin: ScheduledTaskOrigin,
        in thread: ChatThread,
        isCurrent: @escaping @MainActor () -> Bool = { true },
        approved: ScheduledTaskDraft? = nil
    ) async throws -> ScheduledTask {
        try Task.checkCancellation()
        guard isCurrent() else { throw CancellationError() }
        if let callID = draft.creationCallID,
           let existing = thread.scheduledTasks.first(where: {
               !$0.isDeleted && $0.creationCallID == callID
           }) {
            return existing
        }
        return try await withValidatedDraft(draft, in: thread, isCurrent: isCurrent) { accepted in
            guard origin == .user || accepted.reviewedContractData == nil else {
                throw ScheduledTaskError.reviewedContractUnavailable
            }
            if let approved {
                // A model named at creation gets a new revision each time; the
                // model itself must be the one validated.
                func model(_ data: Data?) throws -> [String]? {
                    try ChatModelChoice.decode(data).map {
                        [$0.modelIdentifier, $0.format.rawValue, $0.use.rawValue, String(describing: $0.prefersExternalEngine)]
                    }
                }
                guard let now = try ScheduledTaskAccessConfiguration.decode(accepted.accessConfigurationData),
                      let then = try ScheduledTaskAccessConfiguration.decode(approved.accessConfigurationData),
                      Self.sameAccessBinding(now, then, includingBookmark: thread.projectBookmarkData != nil),
                      accepted.mode == approved.mode,
                      try model(accepted.modelChoiceData) == model(approved.modelChoiceData)
                else { throw ScheduledTaskError.accessChangedDuringApproval }
            }
            let operation = "save scheduled task"
            let session = try store.persistence.session(for: thread.modelContext, operation: operation)
            try session.update(thread) { _ in }
            let task = ScheduledTask(
                title: accepted.title,
                instructions: accepted.instructions,
                firstRunAt: accepted.firstRunAt,
                recurrence: accepted.recurrence,
                destination: accepted.destination,
                origin: origin,
                creationCallID: accepted.creationCallID,
                modelChoiceData: accepted.modelChoiceData,
                modelDisplayName: accepted.modelDisplayName,
                reviewedContractData: accepted.reviewedContractData,
                accessConfigurationData: accepted.accessConfigurationData,
                requiresComputer: accepted.requiresComputer,
                requiredComputerBundleIdentifier: accepted.computerSelection?.app.bundleIdentifier ?? (accepted.allowsSafariAccessDraft ? "com.apple.Safari" : nil),
                mode: accepted.mode, missedPolicy: accepted.missedPolicy,
                runSettingsData: try accepted.runSettings?.encoded(),
                createdAt: clock()
            )
            if let selection = accepted.computerSelection {
                guard origin == .user, accepted.mode == .computer else { throw ScheduledTaskError.needsTaskAppAccess }
                task.computerGrantData = try JSONEncoder().encode(ScheduledComputerGrant(selection: selection, taskID: task.id, ownerChatID: thread.id))
            }
            try session.insert(task)
            do {
                try session.mutate([thread, task]) { task.thread = thread }
                try session.save(operation: operation)
            } catch {
                // A rejected task must not join the schedule on a later autosave.
                try? session.delete(task)
                throw error
            }
            didChange()
            return task
        }
    }

    /// Persistence and draft state stay on MainActor. Only the immutable code
    /// identity enters the joined worker, scoped to this exact save attempt.
    func validated(_ draft: ScheduledTaskDraft, in thread: ChatThread, editing: ScheduledTask? = nil,
                   isCurrent: @escaping @MainActor () -> Bool = { true }) async throws -> ScheduledTaskDraft {
        try await withValidatedDraft(draft, in: thread, editing: editing, isCurrent: isCurrent) { $0 }
    }

    /// Replaces what a task does, where and when. An occurrence that is
    /// already queued or running keeps the values frozen for it; the next
    /// one reads these. Run history stays.
    func edit(_ task: ScheduledTask, with draft: ScheduledTaskDraft,
              isCurrent: @escaping @MainActor () -> Bool = { true }) async throws {
        try Task.checkCancellation()
        guard isCurrent() else { throw CancellationError() }
        guard !task.isDeleted, task.modelContext != nil, let thread = task.thread, !thread.isDeleted,
              tasks.contains(where: { $0 === task }) else { throw ScheduledTaskError.chatUnavailable }
        // Nothing else may have changed the task while an app's identity is
        // checked for it: an occurrence that started meanwhile wins.
        let stamp = task.updatedAt, storedState = task.stateStorage, taskID = task.id
        let taskCurrent: @MainActor () -> Bool = {
            isCurrent() && !task.isDeleted && task.thread === thread
                && task.updatedAt == stamp && task.stateStorage == storedState
        }
        try await withValidatedDraft(draft, in: thread, editing: task, isCurrent: taskCurrent) { accepted in
            guard task.origin == .user || accepted.reviewedContractData == nil else {
                throw ScheduledTaskError.reviewedContractUnavailable
            }
            let keepsSchedule = ScheduledTaskEditPolicy.keepsSchedule(
                of: task, firstRunAt: accepted.firstRunAt, recurrence: accepted.recurrence, calendar: calendar)
            let grantData: Data?
            let requiredBundle: String?
            if accepted.mode != .computer {
                grantData = nil
                requiredBundle = nil
            } else if let selection = accepted.computerSelection {
                grantData = try JSONEncoder().encode(
                    ScheduledComputerGrant(selection: selection, taskID: taskID, ownerChatID: thread.id))
                requiredBundle = selection.app.bundleIdentifier
            } else if accepted.keepsComputerGrant {
                grantData = task.computerGrantData
                requiredBundle = task.requiredComputerBundleIdentifier
            } else {
                grantData = nil
                requiredBundle = accepted.allowsSafariAccessDraft ? "com.apple.Safari" : nil
            }
            // A run of this task that is using the app loses it with its grant.
            if grantData != task.computerGrantData { invalidateActiveComputerTask(task) }
            let settingsData = try accepted.runSettings?.encoded()
            try update(task, operation: "edit scheduled task") { task in
                task.runSettingsData = settingsData
                task.title = accepted.title
                task.instructions = accepted.instructions
                task.recurrence = accepted.recurrence
                task.destination = accepted.destination
                task.modelChoiceData = accepted.modelChoiceData
                task.modelDisplayName = accepted.modelDisplayName
                task.reviewedContractData = accepted.reviewedContractData
                task.accessConfigurationData = accepted.accessConfigurationData
                task.modeStorage = accepted.mode?.rawValue
                task.requiresComputer = accepted.requiresComputer
                task.missedRunPolicyStorage = accepted.missedPolicy.rawValue
                task.computerGrantData = grantData
                task.requiredComputerBundleIdentifier = requiredBundle
                guard !keepsSchedule else { return }
                task.anchorDate = accepted.firstRunAt
                task.nextRunAt = accepted.firstRunAt
                // A new time puts a task that ended back on the schedule; a
                // paused one stays paused until the user resumes it.
                if task.state == .finished || task.state == .missed { task.state = .active }
            }
        }
    }

    private func withValidatedDraft<Value>(_ draft: ScheduledTaskDraft, in thread: ChatThread,
                                          editing: ScheduledTask? = nil,
                                          isCurrent: @escaping @MainActor () -> Bool,
                                          commit: @MainActor (ScheduledTaskDraft) throws -> Value) async throws -> Value {
        try Task.checkCancellation()
        guard admissionSuspensionCount == 0, isCurrent() else { throw CancellationError() }
        let draft = try namingModel(draft, in: thread)
        let accepted = try normalizeDraft(draft, in: thread, editing: editing)
        let reference = try store.persistence.reference(to: thread, operation: "prepare scheduled task")
        guard let context = thread.modelContext else { throw ScheduledTaskError.chatUnavailable }
        let descriptor = thread.runtimeDescriptor, choice = thread.modelChoiceData
        let archived = thread.isArchived
        let ownerAccess = ScheduledPreparationBinding { try ScheduledTaskAccessConfiguration.capture(thread) }
        let ownerBookmark = thread.projectBookmarkData
        let selectedModel = try ChatModelChoice.decode(draft.modelChoiceData)
            .flatMap { environment.modelForChoice($0) } ?? environment.model(thread)
        let route = ScheduledPreparationBinding { try environment.routeStamp(thread) }
        let lane = environment.lane(thread)
        let running = try accepted.computerSelection.map {
            try ScheduledAppRunningSnapshot.capture(bundleIdentifier: $0.identity.bundleIdentifier)
        }
        let permission = lane?.runtime.computerApps.permissionState
        if accepted.computerSelection != nil, permission?.isReady != true {
            throw ComputerAppAccessError.permissionRequired
        }
        let request = UUID(), ownerID = thread.id
        creationRequests[ownerID] = request
        creationPreparations += 1
        defer {
            if creationRequests[ownerID] == request { creationRequests[ownerID] = nil }
            creationPreparations -= 1
            finishPreparationWaiters()
        }
        let current: @MainActor () -> Bool = {
            guard !Task.isCancelled, self.admissionSuspensionCount == 0, isCurrent(),
                  self.creationRequests[ownerID] == request, !thread.isDeleted,
                  thread.modelContext === context, (try? reference.resolve()) === thread,
                  self.store.threads.contains(where: { $0 === thread }), thread.isArchived == archived,
                  thread.runtimeDescriptor == descriptor, thread.modelChoiceData == choice else { return false }
            do {
                let currentLane = self.environment.lane(thread)
                guard currentLane?.runtime === lane?.runtime, currentLane?.controller === lane?.controller,
                      ScheduledPreparationBinding({ try self.environment.routeStamp(thread) }) == route,
                      thread.projectBookmarkData == ownerBookmark,
                      currentLane?.runtime.computerApps.permissionState == permission else { return false }
                let currentOwnerAccess = ScheduledPreparationBinding { try ScheduledTaskAccessConfiguration.capture(thread) }
                switch (ownerAccess, currentOwnerAccess) {
                case (.value(let original), .value(let current)):
                    guard Self.sameAccessBinding(current, original, includingBookmark: ownerBookmark != nil) else { return false }
                case (.failure(let original), .failure(let current)):
                    guard current == original else { return false }
                default: return false
                }
                if let selection = accepted.computerSelection {
                    guard try ScheduledAppRunningSnapshot.capture(bundleIdentifier: selection.identity.bundleIdentifier) == running else { return false }
                }
                let currentModel = try ChatModelChoice.decode(draft.modelChoiceData)
                    .flatMap { self.environment.modelForChoice($0) } ?? self.environment.model(thread)
                guard currentModel == selectedModel else { return false }
                var normalized = try self.normalizeDraft(draft, in: thread, editing: editing)
                let currentAccess = try ScheduledTaskAccessConfiguration.decode(normalized.accessConfigurationData)
                let acceptedAccess = try ScheduledTaskAccessConfiguration.decode(accepted.accessConfigurationData)
                guard let currentAccess, let acceptedAccess,
                      Self.sameAccessBinding(currentAccess, acceptedAccess,
                          includingBookmark: draft.accessConfigurationData != nil || ownerBookmark != nil) else { return false }
                normalized.accessConfigurationData = accepted.accessConfigurationData
                return normalized == accepted
            } catch { return false }
        }
        if let identity = accepted.computerSelection?.identity {
            let query = environment.validateComputerIdentity
            do { try await creationIdentityPreparation.run { try query(identity) } }
            catch {
                // A stale error cannot replace a newer draft's state either.
                guard current() else { throw CancellationError() }
                throw error
            }
        }
        try Task.checkCancellation()
        guard current() else { throw CancellationError() }
        // Keep the request registered through the atomic persistence operation;
        // an async return to create must not open a new actor scheduling point.
        return try commit(accepted)
    }

    /// A legacy owner may have a path without a saved bookmark. Recreating
    /// bookmark bytes is not a new user grant; compare its exact folder identity
    /// and settings, while the raw saved bookmark is independently fenced.
    private static func sameAccessBinding(_ lhs: ScheduledTaskAccessConfiguration,
                                          _ rhs: ScheduledTaskAccessConfiguration,
                                          includingBookmark: Bool) -> Bool {
        lhs.version == rhs.version && lhs.projectPath == rhs.projectPath
            && (!includingBookmark || lhs.bookmark == rhs.bookmark)
            && lhs.device == rhs.device && lhs.inode == rhs.inode
            && lhs.birthSeconds == rhs.birthSeconds && lhs.birthNanoseconds == rhs.birthNanoseconds
            && lhs.projectAccess == rhs.projectAccess && lhs.workspaceAccess == rhs.workspaceAccess
            && lhs.agentEnabled == rhs.agentEnabled && lhs.contextEnabled == rhs.contextEnabled
    }

    /// An empty Model field, in the form or from the tool, takes the model the
    /// chat would run on now, exactly as if it had been picked: a run never
    /// falls to whatever the library selects at its hour.
    private func namingModel(_ draft: ScheduledTaskDraft, in thread: ChatThread) throws -> ScheduledTaskDraft {
        guard environment.namesModelAtCreation, draft.modelChoiceData == nil,
              !thread.isDeleted, thread.modelContext != nil, !thread.isTemporary else { return draft }
        guard let model = environment.model(thread), model.isLoadable else { throw ScheduledTaskError.unavailableModel }
        // An external engine runs only in the foreground; the checks below say so.
        guard model.externalEngine == nil else { return draft }
        let choice = try ChatModelChoice(model: model, use: .single)
        guard environment.modelForChoice(choice) != nil else { throw ScheduledTaskError.unavailableModel }
        var named = draft
        named.modelChoiceData = try JSONEncoder().encode(choice)
        named.modelDisplayName = model.name
        return named
    }

    /// Draft validation contains no code-signing queries. Computer identity is
    /// validated by the owned asynchronous preparation before publication.
    private func normalizeDraft(_ draft: ScheduledTaskDraft, in thread: ChatThread,
                                editing: ScheduledTask? = nil) throws -> ScheduledTaskDraft {
        guard !thread.isDeleted, thread.modelContext != nil else {
            throw ScheduledTaskError.chatUnavailable
        }
        guard !thread.isTemporary else { throw ScheduledTaskError.temporaryChat }
        var accepted = draft
        accepted.mode = draft.mode ?? (draft.requiresComputer ? .computer : (thread.agentMode ? .agent : .chat))
        accepted.requiresComputer = accepted.mode == .computer
        guard !accepted.requiresComputer || draft.destination == .thisChat else { throw ScheduledTaskError.computerNeedsSameChat }
        // An edited task may keep the app access the user already allowed
        // for it. That is never a new grant and never another task's.
        var keptGrant: ScheduledComputerGrant?
        if draft.keepsComputerGrant {
            guard let editing, accepted.mode == .computer, draft.computerSelection == nil, !draft.allowsSafariAccessDraft,
                  let grant = try ScheduledComputerGrant.decode(editing.computerGrantData),
                  grant.taskID == editing.id, grant.ownerChatID == thread.id,
                  grant.bundleIdentifier == editing.requiredComputerBundleIdentifier else {
                throw ScheduledTaskError.needsTaskAppAccess
            }
            keptGrant = grant
        }
        if accepted.mode == .computer {
            if let selection = draft.computerSelection {
                guard selection.identity.bundleIdentifier == selection.app.bundleIdentifier else { throw ScheduledTaskError.computerAppChanged(selection.app.applicationName) }
            } else if keptGrant == nil, !draft.allowsSafariAccessDraft { throw ScheduledTaskError.needsTaskAppAccess }
        } else if draft.computerSelection != nil || draft.allowsSafariAccessDraft { throw ScheduledTaskError.invalidAccessConfiguration }
        let configuration = try ScheduledTaskAccessConfiguration.decode(draft.accessConfigurationData)
            ?? ScheduledTaskAccessConfiguration.capture(thread)
        let accessEncoder = JSONEncoder()
        accessEncoder.outputFormatting = .sortedKeys
        if accepted.mode == .agent {
            guard configuration.agentEnabled, configuration.projectPath != nil else { throw ScheduledTaskError.invalidAccessConfiguration }
            accepted.accessConfigurationData = try accessEncoder.encode(configuration)
        } else {
            accepted.accessConfigurationData = try accessEncoder.encode(ScheduledTaskAccessConfiguration.make(
                url: nil, mode: .chatOnly, workspaceAccess: .askEveryTime, agent: false, context: false))
        }
        if let choice = try ChatModelChoice.decode(draft.modelChoiceData) {
            guard choice.use == .single else { throw ChatModelRoutingError.invalidChoice }
            if environment.modelForChoice(choice)?.externalEngine != nil {
                throw RuntimeCoordinator.LoadError.failed(ExternalAgentProtocol.foregroundOnly)
            }
            guard let model = environment.modelForChoice(choice), model.isLoadable else {
                throw ScheduledTaskError.unavailableModel
            }
            accepted.modelDisplayName = model.name
        } else {
            accepted.modelDisplayName = nil
        }
        let effectiveModel = try ChatModelChoice.decode(draft.modelChoiceData).flatMap { environment.modelForChoice($0) } ?? environment.model(thread)
        if let effectiveModel {
            guard effectiveModel.externalEngine == nil else { throw RuntimeCoordinator.LoadError.failed(ExternalAgentProtocol.foregroundOnly) }
            try ComposerModelCompatibilityPolicy.validate(model: effectiveModel, requiresTools: accepted.mode == .agent,
                requiresComputer: accepted.mode == .computer,
                computerRequiresVision: (draft.computerSelection?.observationMode
                    ?? (try keptGrant?.access.observationMode)) == .visual, hasImages: false, hasVideos: false)
        }
        try normalizeRunSettings(&accepted, draft: draft)
        accepted.instructions = draft.instructions.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !accepted.instructions.isEmpty else { throw ScheduledTaskError.emptyInstructions }
        guard accepted.instructions.utf8.count <= ScheduledTaskLimits.maximumInstructionsBytes else {
            throw ScheduledTaskError.instructionsTooLong(ScheduledTaskLimits.maximumInstructionsBytes)
        }
        if try ScheduledTaskContractReview.decode(accepted.reviewedContractData, instructions: accepted.instructions) != nil {
            guard canReviewRequirements(in: thread, configuration: try ScheduledTaskAccessConfiguration.decode(accepted.accessConfigurationData)),
                  !accepted.requiresComputer else { throw ScheduledTaskError.reviewedContractUnavailable }
        }
        accepted.title = ScheduledTaskPromptPolicy.title(draft.title, instructions: accepted.instructions)
        let now = clock()
        // An edit that leaves the time and repeat alone keeps the schedule as
        // it stands, including a time that has passed for a task that ended.
        let keepsSchedule = editing.map {
            ScheduledTaskEditPolicy.keepsSchedule(of: $0, firstRunAt: accepted.firstRunAt,
                                                  recurrence: accepted.recurrence, calendar: calendar)
        } ?? false
        if !keepsSchedule {
            guard accepted.firstRunAt >= now.addingTimeInterval(-ScheduledTaskLimits.pastTolerance) else {
                throw ScheduledTaskError.inThePast
            }
            guard accepted.firstRunAt.timeIntervalSince(now) <= ScheduledTaskLimits.maximumLeadTime else {
                throw ScheduledTaskError.tooFar
            }
        }
        do {
            let prompt = ScheduledTaskPromptPolicy.prompt(
                title: accepted.title,
                instructions: accepted.instructions,
                scheduledFor: accepted.firstRunAt,
                recurrence: accepted.recurrence,
                calendar: calendar
            )
            guard !prompt.isEmpty, prompt.utf8.count <= ChatContentPolicy.maxUserPromptBytes - 512 else {
                throw ScheduledTaskError.councilQuestionTooLong(ChatContentPolicy.maxUserPromptBytes)
            }
        }
        // An edit adds no task; it counts only when it puts an ended task
        // back on the schedule.
        if editing == nil {
            guard thread.scheduledTasks.filter({ !$0.isDeleted }).count
                    < ScheduledTaskLimits.maximumTasksPerChat else {
                throw ScheduledTaskError.tooManyInChat(ScheduledTaskLimits.maximumTasksPerChat)
            }
        }
        if editing == nil || (!keepsSchedule && editing?.state != .active && editing?.state != .paused) {
            guard activeTaskCount < ScheduledTaskLimits.maximumActiveTasks else {
                throw ScheduledTaskError.tooManyActive(ScheduledTaskLimits.maximumActiveTasks)
            }
        }
        return accepted
    }

    /// Thinking, its limit, the context cap, and what the mode itself needs:
    /// Council its roles, Compare a second model the library can load, and
    /// Documents a folder. A task the agent scheduled sets none of them.
    private func normalizeRunSettings(_ accepted: inout ScheduledTaskDraft, draft: ScheduledTaskDraft) throws {
        let mode = accepted.mode ?? .chat
        let needsSettings = mode == .council || mode == .comparison || mode == .documents
        guard draft.runSettings != nil || needsSettings else { accepted.runSettings = nil; return }
        let settings = try (draft.runSettings ?? .init()).normalized(for: mode)
        switch mode {
        case .comparison:
            guard environment.startComparison != nil else { throw ScheduledTaskError.comparisonUnavailable }
            guard let second = settings.comparison?.second,
                  let model = environment.modelForChoice(second), model.isLoadable else {
                throw ScheduledTaskError.unavailableModel
            }
            guard model.externalEngine == nil else {
                throw RuntimeCoordinator.LoadError.failed(ExternalAgentProtocol.foregroundOnly)
            }
        case .documents:
            guard environment.prepareDocuments != nil else { throw ScheduledTaskError.documentsUnavailable }
        case .chat, .agent, .computer, .council:
            break
        }
        accepted.runSettings = settings.isEmpty ? nil : settings
    }

    func model(in thread: ChatThread) -> DiscoveredModel? { environment.model(thread) }
    var namesModelAtCreation: Bool { environment.namesModelAtCreation }
    /// The model a task's next run uses: its own choice, else its chat's.
    func model(for task: ScheduledTask) -> DiscoveredModel? {
        if let choice = try? ChatModelChoice.decode(task.modelChoiceData) { return environment.modelForChoice(choice) }
        return task.thread.flatMap { environment.model($0) }
    }
    /// The modes this app can run on a schedule; Compare and Documents need
    /// the parts of the app that provide them.
    func supports(_ mode: ScheduledTaskMode) -> Bool {
        switch mode {
        case .comparison: environment.startComparison != nil
        case .documents: environment.prepareDocuments != nil
        case .chat, .agent, .computer, .council: true
        }
    }
    func availableComputerApps(in thread: ChatThread) -> [ComputerAppChoice] {
        environment.lane(thread)?.runtime.computerApps.schedulableApps() ?? []
    }
    /// The app a Computer task names: the one it is allowed, else the one it
    /// still needs allowing, when that app is installed.
    func computerApp(of task: ScheduledTask) -> ComputerAppChoice? {
        if let grant = try? ScheduledComputerGrant.decode(task.computerGrantData) {
            return .init(bundleIdentifier: grant.bundleIdentifier, applicationName: grant.applicationName)
        }
        guard let bundle = task.requiredComputerBundleIdentifier, let owner = task.thread else { return nil }
        return environment.lane(owner)?.runtime.computerApps.schedulableApp(bundleIdentifier: bundle)
    }
    /// An occurrence of a Computer task that waits, runs or is paused in this
    /// chat: the app it works in, for the chat's mode label.
    func activeComputerApplicationName(in thread: ChatThread) -> String? {
        for task in tasks(ownedBy: thread) where (try? task.executionMode()) == .computer {
            guard task.inProgressRun != nil || task.runs.contains(where: { !$0.isDeleted && $0.status == .paused }) else { continue }
            if let name = computerApp(of: task)?.applicationName { return name }
        }
        return nil
    }
    func allowAppAccess(_ app: ComputerAppChoice, mode: ComputerAppObservationMode, task: ScheduledTask) async throws {
        try Task.checkCancellation()
        guard admissionSuspensionCount == 0, !task.isDeleted,
              try task.executionMode() == .computer, task.destination == .thisChat,
              let owner = task.thread, !owner.isDeleted, let context = task.modelContext,
              owner.modelContext === context, let lane = environment.lane(owner) else {
            throw ScheduledTaskError.computerAccessMissing
        }
        let selectedModel = try ChatModelChoice.decode(task.modelChoiceData).flatMap({ environment.modelForChoice($0) }) ?? environment.model(owner)
        if let selected = selectedModel {
            try ComposerModelCompatibilityPolicy.validate(model: selected, requiresTools: false,
                requiresComputer: true, computerRequiresVision: mode == .visual, hasImages: false, hasVideos: false)
        }
        let request = UUID(), taskID = task.id
        let ownerDescriptor = owner.runtimeDescriptor
        let oldGrant = task.computerGrantData, taskChoice = task.modelChoiceData, ownerChoice = owner.modelChoiceData
        let route = try environment.routeStamp(owner)
        appAccessRequests[taskID] = request
        appAccessPreparations += 1
        defer {
            if appAccessRequests[taskID] == request { appAccessRequests[taskID] = nil }
            appAccessPreparations -= 1
            finishPreparationWaiters()
        }
        let isCurrent: @MainActor () -> Bool = {
            guard self.admissionSuspensionCount == 0, self.appAccessRequests[taskID] == request,
                  !task.isDeleted, !owner.isDeleted, task.modelContext === context, owner.modelContext === context,
                  task.thread === owner, task.id == taskID, owner.runtimeDescriptor == ownerDescriptor,
                  task.destination == .thisChat, (try? task.executionMode()) == .computer,
                  task.computerGrantData == oldGrant, task.modelChoiceData == taskChoice,
                  owner.modelChoiceData == ownerChoice, let currentLane = self.environment.lane(owner),
                  currentLane.runtime === lane.runtime, currentLane.controller === lane.controller else { return false }
            do {
                let currentModel = try ChatModelChoice.decode(task.modelChoiceData).flatMap({ self.environment.modelForChoice($0) }) ?? self.environment.model(owner)
                let currentRoute = try self.environment.routeStamp(owner)
                if let currentModel {
                    try ComposerModelCompatibilityPolicy.validate(model: currentModel, requiresTools: false,
                        requiresComputer: true, computerRequiresVision: mode == .visual, hasImages: false, hasVideos: false)
                }
                return currentModel?.id == selectedModel?.id && currentModel?.sourceURL == selectedModel?.sourceURL
                    && currentModel?.packageFormat == selectedModel?.packageFormat
                    && currentModel?.isLoadable == selectedModel?.isLoadable
                    && currentRoute == route
            }
            catch { return false }
        }
        let selection = try await lane.runtime.computerApps.scheduledSelection(app, observationMode: mode, isCurrent: isCurrent)
        try Task.checkCancellation()
        guard isCurrent() else { throw ScheduledTaskError.computerAccessMissing }
        let data = try JSONEncoder().encode(ScheduledComputerGrant(selection: selection, taskID: taskID, ownerChatID: owner.id))
        invalidateActiveComputerTask(task)
        try update(task, operation: "allow app for scheduled task") {
            $0.computerGrantData = data; $0.requiredComputerBundleIdentifier = app.bundleIdentifier
        }
    }

    func canReviewRequirements(in thread: ChatThread, configuration: ScheduledTaskAccessConfiguration? = nil) -> Bool {
        (configuration?.agentEnabled ?? thread.agentMode)
            && ProjectFolderSelection.validatedPath(configuration?.projectPath ?? thread.projectPath) != nil
    }

    func setPaused(_ paused: Bool, task: ScheduledTask) throws {
        switch (paused, task.state) {
        case (true, .active):
            try update(task, operation: "pause scheduled task") { $0.state = .paused }
        case (false, .paused):
            let now = clock()
            let calendar = calendar
            try update(task, operation: "resume scheduled task") { task in
                task.state = .active
                // Resuming never replays occurrences that passed while paused;
                // a one-time task whose time passed runs now.
                if let next = task.nextRunAt, next <= now {
                    task.nextRunAt = ScheduledTaskRecurrencePolicy.nextOccurrence(
                        after: now, anchor: task.anchorDate,
                        recurrence: task.recurrence, calendar: calendar
                    ) ?? now
                }
            }
        default:
            return
        }
    }

    /// Deletes the task with its history. A request that has not started goes
    /// with it; a run that started belongs to its chat and continues there.
    func delete(_ task: ScheduledTask) throws {
        let operation = "delete scheduled task"
        invalidateActiveComputerTask(task)
        guard let context = task.modelContext else { return }
        let session = try store.persistence.session(for: context, operation: operation)
        try session.update(task) { _ in }
        let unstarted = task.runs
            .filter { !$0.isDeleted && $0.status == .queued }
            .compactMap { pendingTurn(for: $0) }
            .filter { $0.modelContext === context }
        let runIDs = task.runs.map(\.id)
        try session.save(operation: "prepare \(operation)")
        do {
            for turn in unstarted { try session.delete(turn) }
            try session.delete(task)
            try session.save(operation: operation)
        } catch {
            // Only this deletion is pending after the preparing save.
            context.rollback()
            throw error
        }
        for id in runIDs { startAttempts[id] = nil }
        didChange()
    }

    func revokeAppAccess(_ task: ScheduledTask) throws {
        invalidateActiveComputerTask(task)
        try update(task, operation: "revoke scheduled app access") { $0.computerGrantData = nil }
    }
    private func invalidateActiveComputerTask(_ task: ScheduledTask) {
        occurrenceRequests[task.id] = nil
        appAccessRequests[task.id] = nil
        guard let owner = task.thread, let lane = environment.lane(owner),
              let runID = lane.runtime.computerApps.revokeScheduledTask(task.id) else { return }
        _ = lane.controller.stop(thread: owner, expectedRunID: runID, using: lane.runtime)
    }

    func runNow(_ task: ScheduledTask) async throws {
        guard occurrenceRequests[task.id] == nil, task.inProgressRun == nil else { throw ScheduledTaskError.alreadyRunning }
        let now = clock()
        try await startOccurrence(task, scheduledFor: now, now: now, advancesSchedule: false)
    }

    private func update(
        _ task: ScheduledTask,
        operation: String,
        _ change: (ScheduledTask) -> Void
    ) throws {
        occurrenceRequests[task.id] = nil
        let session = try store.persistence.session(for: task.modelContext, operation: operation)
        let snapshot = ScheduledTaskSnapshot(task)
        let now = clock()
        try session.update(task) {
            change($0)
            $0.updatedAt = now
        }
        do {
            try session.save(operation: operation)
        } catch {
            try? session.update(task) { snapshot.restore(on: $0) }
            throw error
        }
        didChange()
    }

    // MARK: - Agent tools

    func toolService(for thread: ChatThread,
                     isCurrent: @escaping @MainActor @Sendable () -> Bool = { true }) throws -> ScheduledTaskToolService {
        guard isCurrent(), !Task.isCancelled else { throw CancellationError() }
        guard !thread.isTemporary else { throw ScheduledTaskError.temporaryChat }
        let reference = try store.persistence.reference(to: thread, operation: "bind scheduled task tools")
        // The user approves what preflight validated: the save is refused when
        // the chat's folder, access or model differs from that snapshot.
        let approved = ScheduledApprovalSnapshots()
        return ScheduledTaskToolService(
            preflight: { [weak self] draft in
                guard let self else { throw ScheduledTaskError.unavailable }
                guard isCurrent(), !Task.isCancelled else { throw CancellationError() }
                let accepted = try await self.validated(draft, in: try reference.resolve(), isCurrent: isCurrent)
                if let callID = draft.creationCallID { approved.drafts[callID] = accepted }
            },
            schedule: { [weak self] draft in
                guard let self else { throw ScheduledTaskError.unavailable }
                guard isCurrent(), !Task.isCancelled else { throw CancellationError() }
                guard let callID = draft.creationCallID, let snapshot = approved.drafts.removeValue(forKey: callID) else {
                    throw ScheduledTaskError.accessChangedDuringApproval
                }
                return try await self.create(draft, origin: .agent, in: try reference.resolve(), isCurrent: isCurrent,
                                             approved: snapshot).receipt
            },
            list: { [weak self] in
                guard let self else { throw ScheduledTaskError.unavailable }
                guard isCurrent(), !Task.isCancelled else { throw CancellationError() }
                return self.tasks(ownedBy: try reference.resolve()).map(\.receipt)
            },
            find: { [weak self] identifier in
                guard let self else { throw ScheduledTaskError.unavailable }
                guard isCurrent(), !Task.isCancelled else { throw CancellationError() }
                return try self.ownedTask(matching: identifier, in: try reference.resolve()).receipt
            },
            cancel: { [weak self] id in
                guard let self else { throw ScheduledTaskError.unavailable }
                guard isCurrent(), !Task.isCancelled else { throw CancellationError() }
                guard let task = self.tasks(ownedBy: try reference.resolve()).first(where: { $0.id == id })
                else { throw ScheduledTaskError.notFound(String(id.uuidString.lowercased().prefix(8))) }
                try self.delete(task)
            },
            now: { [weak self] in self?.clock() ?? Date() },
            calendar: calendar
        )
    }

    // MARK: - Scheduler

    // A model load already in flight must return through its frozen checks
    // before deletion can release the chat it captured.
    func suspendAdmission() {
        admissionSuspensionCount += 1
        // Invalidating publication authority is synchronous; the existing
        // preparation join still owns every worker through its actor return.
        occurrenceRequests.removeAll()
        creationRequests.removeAll()
        admissionRequest = nil
        admissionIdentityPreparation.cancel()
    }
    func resumeAdmission() { admissionSuspensionCount = max(0, admissionSuspensionCount - 1) }

    func waitForPreparation() async {
        guard preparingRunID != nil || appAccessPreparations > 0 || occurrencePreparations > 0 || creationPreparations > 0 else { return }
        await withCheckedContinuation { preparationWaiters.append($0) }
    }

    private func finishPreparationWaiters() {
        guard preparingRunID == nil, appAccessPreparations == 0, occurrencePreparations == 0, creationPreparations == 0 else { return }
        let waiters = preparationWaiters
        preparationWaiters.removeAll()
        waiters.forEach { $0.resume() }
    }

    func monitor() async {
        defer { power?.release() }
        while !Task.isCancelled {
            let wakeup = RuntimeMonitorWakeup {
                _ = self.revision; _ = self.wakeRevision; _ = self.admissionSuspensionCount
                for task in self.tasks {
                    _ = task.state; _ = task.nextRunAt
                    for run in task.runs {
                        _ = run.status; _ = run.agentRunID
                        guard let chat = self.thread(id: run.targetThreadID) else { continue }
                        for record in chat.runRecords { _ = record.status; _ = record.updatedAt }
                        for turn in chat.queuedTurns { _ = turn.admittedRunID; _ = turn.isDeleted }
                        _ = self.environment.model(chat)
                        if let lane = self.environment.lane(chat) {
                            _ = lane.runtime.engine.phase
                            _ = lane.runtime.runtimeOperationActive
                            _ = lane.runtime.runSupervisor.state
                            _ = lane.controller.isGenerating
                            _ = lane.controller.pendingApproval
                        }
                    }
                }
            }
            let errorRevision = monitorErrorRevision
            await tick()
            var deadline = nextMonitorDeadline
            if monitorErrorRevision != errorRevision {
                // A failed transaction can notify its own observer through a
                // rollback. Do not let that notification become a busy retry.
                // An earlier healthy due task keeps its original deadline.
                deadline = min(deadline ?? .distantFuture, Date().addingTimeInterval(60))
                let delay = min(1, deadline?.timeIntervalSinceNow ?? 1)
                try? await Task.sleep(for: .seconds(max(0, delay)))
            }
            await wakeup.wait(until: deadline, tolerance: 0.1)
        }
    }

    var nextMonitorDeadline: Date? {
        guard admissionSuspensionCount == 0 else { return nil }
        let now = clock()
        var deadlines: [Date] = []
        for task in tasks {
            if task.state == .active, let due = task.nextRunAt {
                deadlines.append(due)
                let powerAt = due.addingTimeInterval(-Self.powerHorizon)
                if powerAt > now { deadlines.append(powerAt) }
            }
            for run in task.runs where !run.isDeleted && run.status == .queued {
                if let retry = startAttempts[run.id]?.retryAt, retry > now { deadlines.append(retry) }
                if let due = pendingTurn(for: run)?.scheduledFor, due > now { deadlines.append(due) }
            }
        }
        return deadlines.map { $0 <= now ? now.addingTimeInterval(60) : $0 }.min()
    }

    /// One scheduler pass, also driven directly by deterministic tests.
    func tick() async {
        guard admissionSuspensionCount == 0 else { return }
        do {
            _ = try store.fetchScheduledTasks()
        } catch {
            lastError = "Could not read scheduled tasks: \(error.localizedDescription)"
            return
        }
        let now = clock()
        synchronizeRuns()
        await materializeDueTasks(now: now)
        await startQueuedRuns(now: now)
        // A request admitted in this pass shows as running without waiting a tick.
        synchronizeRuns()
        refreshPower()
    }

    func materializeDueTasks(now: Date) async {
        guard admissionSuspensionCount == 0, !materializingDueTasks else { return }
        materializingDueTasks = true
        var completedPoll = false
        let capturedWakeRevision = wakeRevision
        defer {
            materializingDueTasks = false
            if completedPoll {
                lastMaterialization = now
                // A wake observed while signing belongs to the next poll.
                if wakeRevision == capturedWakeRevision { lastWake = nil; sleepBoundary = nil }
            }
        }
        let previousPoll = lastMaterialization
        let wokeAt = lastWake ?? (sleepBoundary == nil ? nil : now)
        for task in tasks where task.state == .active {
            guard admissionSuspensionCount == 0, !Task.isCancelled else { return }
            guard !task.isDeleted, task.state == .active, occurrenceRequests[task.id] == nil,
                  let due = task.nextRunAt else { continue }
            let policy: ScheduledTaskMissedPolicy
            do { policy = try task.missedPolicy() }
            catch { lastError = error.localizedDescription; continue }
            switch ScheduledTaskDuePolicy.decision(nextRunAt: due, now: now, policy: policy, previousPoll: previousPoll, wokeAt: wokeAt) {
            case .wait:
                continue
            case .miss:
                recordOutcome(
                    task, status: .missed, scheduledFor: due,
                    detail: String(localized: "Skip missed run"),
                    now: now
                )
            case .run:
                do {
                    try await startOccurrence(task, scheduledFor: due, now: now, advancesSchedule: true)
                } catch is CancellationError {
                    // A stale preparation has no occurrence and cannot advance
                    // or leave a failure on the current/replacement schedule.
                    continue
                } catch {
                    recordOutcome(
                        task, status: .failed, scheduledFor: due,
                        detail: "Could not start: \(error.localizedDescription)", now: now
                    )
                }
            }
        }
        completedPoll = admissionSuspensionCount == 0 && !Task.isCancelled
    }

    /// Places one occurrence in its chat's queue and moves the schedule on,
    /// in a single save.
    @discardableResult
    func startOccurrence(
        _ task: ScheduledTask,
        scheduledFor: Date,
        now: Date,
        advancesSchedule: Bool
    ) async throws -> ScheduledTaskRun {
        try Task.checkCancellation()
        guard admissionSuspensionCount == 0 else { throw CancellationError() }
        let taskID = task.id
        guard occurrenceRequests[taskID] == nil else { throw CancellationError() }
        guard !task.isDeleted, let owner = task.thread, let context = task.modelContext,
              owner.modelContext === context, !owner.isDeleted, !owner.isTemporary, !owner.isArchived,
              thread(id: owner.id) === owner, tasks.contains(where: { $0 === task }) else {
            throw ScheduledTaskError.chatUnavailable
        }
        guard !advancesSchedule || (task.state == .active && task.nextRunAt == scheduledFor) else { throw CancellationError() }
        let request = OccurrenceIntent(requestID: UUID(), scheduledFor: scheduledFor, advancesSchedule: advancesSchedule)
        occurrenceRequests[taskID] = request
        occurrencePreparations += 1
        defer {
            if occurrenceRequests[taskID] == request { occurrenceRequests[taskID] = nil }
            occurrencePreparations -= 1
            finishPreparationWaiters()
        }
        let mode = try task.executionMode()
        let grant = try ScheduledComputerGrant.decode(task.computerGrantData)
        guard mode == .computer, let grant, task.destination == .thisChat,
              grant.taskID == taskID, grant.ownerChatID == owner.id,
              grant.bundleIdentifier == task.requiredComputerBundleIdentifier else {
            // No signing suspension: preserve the original missing-grant and
            // ordinary-chat materialization/error ordering exactly.
            return try commitOccurrence(task, scheduledFor: scheduledFor, now: now,
                                        advancesSchedule: advancesSchedule, identityResult: nil)
        }
        let frozen = ScheduledOccurrenceSnapshot(task: task, owner: owner)
        let lane = environment.lane(owner)
        // Capturing a missing route must not change the old materialization
        // outcome: admission owns route errors; missing grants still skip first.
        let selectedModel = ScheduledPreparationBinding { try occurrenceModel(task, owner: owner) }
        let route = ScheduledPreparationBinding { try environment.routeStamp(owner) }
        let runningBundle = grant.bundleIdentifier
        let running = ScheduledPreparationBinding { try ScheduledAppRunningSnapshot.capture(bundleIdentifier: runningBundle) }
        let permission = lane?.runtime.computerApps.permissionState
        let isCurrent: @MainActor () -> Bool = {
            guard !Task.isCancelled, self.admissionSuspensionCount == 0,
                  self.occurrenceRequests[taskID] == request,
                  !task.isDeleted, !owner.isDeleted, !owner.isTemporary, !owner.isArchived,
                  task.modelContext === context, owner.modelContext === context, task.thread === owner,
                  self.thread(id: owner.id) === owner, self.tasks.contains(where: { $0 === task }),
                  ScheduledOccurrenceSnapshot(task: task, owner: owner) == frozen else { return false }
            let currentLane = self.environment.lane(owner)
            guard currentLane?.runtime === lane?.runtime, currentLane?.controller === lane?.controller,
                  currentLane?.runtime.computerApps.permissionState == permission else { return false }
            return ScheduledPreparationBinding { try self.occurrenceModel(task, owner: owner) } == selectedModel
                && ScheduledPreparationBinding { try self.environment.routeStamp(owner) } == route
                && ScheduledPreparationBinding { try ScheduledAppRunningSnapshot.capture(bundleIdentifier: runningBundle) } == running
        }
        let identityResult: Result<Void, Error>
        let identity = grant.identity, query = environment.validateComputerIdentity
        do { try await occurrenceIdentityPreparation.run { try query(identity) }; identityResult = .success(()) }
        catch { identityResult = .failure(error) }
        // Resolve the actual persistent graph and every frozen value again;
        // neither success nor an old query error can write a stale row.
        guard isCurrent() else { throw CancellationError() }
        return try commitOccurrence(task, scheduledFor: scheduledFor, now: now,
                                    advancesSchedule: advancesSchedule, identityResult: identityResult)
    }

    private func occurrenceModel(_ task: ScheduledTask, owner: ChatThread) throws -> DiscoveredModel? {
        try ChatModelChoice.decode(task.modelChoiceData).flatMap { environment.modelForChoice($0) } ?? environment.model(owner)
    }

    private func commitOccurrence(_ task: ScheduledTask, scheduledFor: Date, now: Date,
                                  advancesSchedule: Bool, identityResult: Result<Void, Error>?) throws -> ScheduledTaskRun {
        guard let owner = task.thread, !owner.isDeleted, !owner.isTemporary, !owner.isArchived,
              let context = task.modelContext, owner.modelContext === context
        else { throw ScheduledTaskError.chatUnavailable }
        let mode = try task.executionMode()
        let requiresComputer = mode == .computer
        let requiredBundle = task.requiredComputerBundleIdentifier
        let grant = try ScheduledComputerGrant.decode(task.computerGrantData)
        if requiresComputer {
            do {
                guard task.destination == .thisChat else { throw ScheduledTaskError.computerNeedsSameChat }
                guard let grant, grant.taskID == task.id, grant.ownerChatID == owner.id,
                      grant.bundleIdentifier == requiredBundle else { throw ScheduledTaskError.computerAccessMissing }
                guard let identityResult else { throw ScheduledTaskError.computerAccessMissing }
                try identityResult.get()
                guard environment.lane(owner)?.runtime.computerApps.permissionState.isReady == true else { throw ComputerAppAccessError.permissionRequired }
            } catch {
                // The chat's card says "allowed again" only for an app access
                // newer than the one this occurrence was refused with.
                return try record(task, status: .skipped, scheduledFor: scheduledFor,
                    detail: error.localizedDescription, now: now, advancesSchedule: advancesSchedule,
                    refusedGrantRevision: grant?.revision)
            }
        }
        let accessConfiguration = try ScheduledTaskAccessConfiguration.decode(task.accessConfigurationData)
        _ = try accessConfiguration?.resolveRoot()
        let ownerChoice = try ChatModelChoice.decode(owner.modelChoiceData)
        var frozenModelChoice = try ChatModelChoice.decode(task.modelChoiceData) ?? ownerChoice.map { choice in
            if choice.use == .single { return choice }
            guard let model = environment.model(owner) else { throw ScheduledTaskError.unavailableModel }
            return try ChatModelChoice(model: model, use: .single)
        }
        guard frozenModelChoice == nil || frozenModelChoice?.use == .single else {
            throw ChatModelRoutingError.invalidChoice
        }
        // The settings an occurrence is queued with are checked like a new
        // task's: a comparison has its second model, Documents its folder.
        if let settings = try ScheduledTaskRunSettings.decode(task.runSettingsData) {
            _ = try settings.normalized(for: mode)
        } else if mode == .comparison || mode == .documents {
            throw mode == .comparison ? ScheduledTaskError.comparisonNeedsSecondModel : ScheduledTaskError.documentsNeedFolder
        }
        if mode == .comparison || mode == .documents {
            // Both name their model: the left side of the pair, or the one
            // that answers from the folder's files.
            let named = frozenModelChoice.map { environment.modelForChoice($0) } ?? environment.model(owner)
            guard let model = named, model.isLoadable else { throw ScheduledTaskError.unavailableModel }
            if frozenModelChoice == nil || mode == .documents {
                frozenModelChoice = try ChatModelChoice(model: model, use: mode.modelUse)
            }
        }
        let reviewed = try ScheduledTaskContractReview.decode(task.reviewedContractData, instructions: task.instructions)
        if reviewed != nil {
            guard task.origin == .user, canReviewRequirements(in: owner, configuration: accessConfiguration) else {
                throw ScheduledTaskError.reviewedContractUnavailable
            }
        }
        let reviewedData = try reviewed.map { try JSONEncoder().encode($0) }
        let pausedHere = task.destination == .thisChat
            ? task.sortedRuns.first { $0.status == .paused } : nil
        if let blocking = task.inProgressRun ?? pausedHere {
            return try record(
                task, status: .skipped, scheduledFor: scheduledFor,
                detail: blocking.status == .paused
                    ? "Skipped: the previous run is paused in its chat. Resume or stop it there."
                    : "Skipped: the previous run had not finished.",
                now: now, advancesSchedule: advancesSchedule
            )
        }

        var createdChat: ChatThread?
        let destination: ChatThread
        switch task.destination {
        case .thisChat:
            destination = owner
        case .newChat:
            let chat = try makeRunChat(for: task, owner: owner, scheduledFor: scheduledFor)
            createdChat = chat
            destination = chat
        }

        let operation = "start scheduled task"
        let session: ChatPersistenceSession
        do {
            guard destination.modelContext === context else { throw ScheduledTaskError.chatUnavailable }
            session = try store.persistence.session(for: context, operation: operation)
        } catch {
            if let createdChat { _ = try? store.delete([createdChat]) }
            throw error
        }
        let snapshot = ScheduledTaskSnapshot(task)
        let turn = QueuedTurn(
            prompt: ScheduledTaskPromptPolicy.prompt(
                title: task.title,
                instructions: task.instructions,
                scheduledFor: scheduledFor,
                recurrence: task.recurrence,
                calendar: calendar
            ),
            scheduledFor: scheduledFor,
            disposition: .afterCurrentRun
        )
        turn.reviewedTaskContractData = reviewedData
        // Routed chats admit queued input only for the exact saved choice.
        if let choice = frozenModelChoice ?? (try? ChatModelChoice.decode(destination.modelChoiceData)) {
            turn.modelChoiceRevision = choice.revision
            turn.modelIdentifier = choice.modelIdentifier
        }
        let run = ScheduledTaskRun(
            scheduledFor: scheduledFor,
            status: .queued,
            targetThreadID: destination.id,
            queuedTurnID: turn.id,
            modelChoiceData: try frozenModelChoice.map { try JSONEncoder().encode($0) },
            reviewedTaskContractData: reviewedData,
            createdAt: now
        )
        run.modeStorage = mode.rawValue
        run.computerGrantRevision = grant?.revision
        run.requiresComputer = requiresComputer
        run.requiredComputerBundleIdentifier = requiredBundle
        run.accessConfigurationData = task.accessConfigurationData
        run.runSettingsData = task.runSettingsData
        do {
            try session.update(task) { _ in }
            try session.update(destination) { _ in }
            try session.insert(turn)
            try session.insert(run)
            try session.mutate([task, destination, turn, run]) {
                turn.thread = destination
                run.task = task
                task.lastRunAt = scheduledFor
                task.updatedAt = now
                if advancesSchedule { advance(task, after: scheduledFor, now: now, missed: false) }
            }
            try session.save(operation: operation)
        } catch {
            try? session.delete(turn)
            try? session.delete(run)
            try? session.update(task) { snapshot.restore(on: $0) }
            if let createdChat { _ = try? store.delete([createdChat]) }
            throw error
        }
        pruneHistory(of: task)
        didChange()
        return run
    }

    private func recordOutcome(
        _ task: ScheduledTask,
        status: ScheduledTaskRunStatus,
        scheduledFor: Date,
        detail: String,
        now: Date
    ) {
        do {
            try record(task, status: status, scheduledFor: scheduledFor, detail: detail,
                       now: now, advancesSchedule: true)
        } catch {
            lastError = "Could not update “\(task.title)”: \(error.localizedDescription)"
        }
    }

    /// Saves an occurrence that never reached a chat and moves the schedule on.
    @discardableResult
    private func record(
        _ task: ScheduledTask,
        status: ScheduledTaskRunStatus,
        scheduledFor: Date,
        detail: String,
        now: Date,
        advancesSchedule: Bool,
        refusedGrantRevision: UUID? = nil
    ) throws -> ScheduledTaskRun {
        let operation = "record scheduled task run"
        let session = try store.persistence.session(for: task.modelContext, operation: operation)
        let snapshot = ScheduledTaskSnapshot(task)
        try session.update(task) { _ in }
        let run = ScheduledTaskRun(scheduledFor: scheduledFor, status: status, detail: detail, createdAt: now)
        run.computerGrantRevision = refusedGrantRevision
        try session.insert(run)
        do {
            try session.mutate([task, run]) {
                run.task = task
                task.updatedAt = now
                if advancesSchedule {
                    advance(task, after: scheduledFor, now: now, missed: status == .missed)
                }
            }
            try session.save(operation: operation)
        } catch {
            try? session.delete(run)
            try? session.update(task) { snapshot.restore(on: $0) }
            throw error
        }
        pruneHistory(of: task)
        didChange()
        return run
    }

    private func advance(_ task: ScheduledTask, after occurrence: Date, now: Date, missed: Bool) {
        task.lastRunAt = occurrence
        if let next = ScheduledTaskRecurrencePolicy.nextOccurrence(
            after: max(occurrence, now),
            anchor: task.anchorDate,
            recurrence: task.recurrence,
            calendar: calendar
        ) {
            task.nextRunAt = next
        } else {
            task.nextRunAt = nil
            task.state = missed ? .missed : .finished
        }
    }

    private func pruneHistory(of task: ScheduledTask) {
        let removable = task.sortedRuns.dropFirst(ScheduledTaskLimits.maximumRunsPerTask)
            .filter(\.status.isTerminal)
        guard !removable.isEmpty else { return }
        do {
            let session = try store.persistence.session(for: task.modelContext, operation: "trim scheduled task history")
            for run in removable { try session.delete(run) }
            try session.save(operation: "trim scheduled task history")
        } catch {
            lastError = "Could not trim the history of “\(task.title)”: \(error.localizedDescription)"
        }
    }

    /// A new chat for one occurrence, with the owner chat's current settings,
    /// folder authority and model choice.
    private func makeRunChat(
        for task: ScheduledTask,
        owner: ChatThread,
        scheduledFor: Date
    ) throws -> ChatThread {
        let chat = try store.createThread(mode: .local)
        do {
            let settings = ChatSettingsSnapshot(owner)
            let title = "\(task.title) · \(scheduledFor.formatted(date: .abbreviated, time: .shortened))"
            let projectAccess = ProjectAccessPolicy.intent(for: owner)
            let workspaceAccess = owner.workspaceAccessMode
            let modelChoice = task.modelChoiceData ?? owner.modelChoiceData
            try store.updateChatSettings(chat, operation: "prepare scheduled task chat") {
                settings.restore(on: $0)
                $0.isPinnedStorage = nil
                $0.contextTokens = 0
                $0.title = title
                $0.modelChoiceData = modelChoice
                // Folder tools are enabled only by the authorization below.
                $0.agentMode = false
                $0.projectContextEnabled = false
            }
            if let configuration = try ScheduledTaskAccessConfiguration.decode(task.accessConfigurationData) {
                try configuration.apply(to: chat, store: store)
            } else if let path = ProjectFolderSelection.validatedPath(owner.projectPath) {
                let root = try WorkspaceRootValidator.validatedDirectory(
                    URL(fileURLWithPath: path, isDirectory: true)
                )
                try store.authorizeProjectRoot(
                    root, for: chat,
                    projectAccessMode: projectAccess,
                    workspaceAccessMode: workspaceAccess
                )
            }
            environment.publishRoutes()
            return chat
        } catch {
            _ = try? store.delete([chat])
            throw error
        }
    }

    func synchronizeRuns() {
        var changes: [(run: ScheduledTaskRun, resolution: RunResolution)] = []
        for task in tasks {
            for run in task.runs where !run.isDeleted {
                // A linked historical record may be explicitly resumed after
                // failure or Stop. Reconcile its outcome without re-queueing it.
                let resumableOutcome = run.agentRunID != nil && [.incomplete, .failed, .cancelled].contains(run.status)
                guard !run.status.isTerminal || resumableOutcome else { continue }
                let resolution = resolve(run)
                if resolution != RunResolution(status: run.status, detail: run.detail, agentRunID: run.agentRunID) {
                    changes.append((run, resolution))
                }
            }
        }
        guard !changes.isEmpty else { return }
        let now = clock()
        let byContext = Dictionary(grouping: changes) { change in
            change.run.modelContext.map(ObjectIdentifier.init)
        }
        for group in byContext.values {
            do {
                let session = try store.persistence.session(
                    for: group[0].run.modelContext, operation: "update scheduled task runs"
                )
                for change in group {
                    try session.update(change.run) {
                        $0.status = change.resolution.status
                        $0.detail = change.resolution.detail
                        $0.agentRunID = change.resolution.agentRunID
                        $0.updatedAt = now
                        $0.finishedAt = change.resolution.status.isTerminal ? now : nil
                    }
                    if change.resolution.status.isTerminal { startAttempts[change.run.id] = nil }
                    if change.resolution.status != .paused { parkedRuns.remove(change.run.id) }
                }
                try session.save(operation: "update scheduled task runs")
            } catch {
                lastError = "Could not update scheduled task history: \(error.localizedDescription)"
            }
        }
        didChange()
    }

    private func resolve(_ run: ScheduledTaskRun) -> RunResolution {
        guard let chat = thread(id: run.targetThreadID) else {
            let archived = store.archivedThreads.contains { $0.id == run.targetThreadID }
            return .init(status: .cancelled,
                         detail: archived ? "The chat for this run was moved to the Archive." : "The chat for this run was deleted.",
                         agentRunID: run.agentRunID)
        }
        var agentRunID = run.agentRunID
        if agentRunID == nil {
            guard let turnID = run.queuedTurnID,
                  let turn = chat.queuedTurns.first(where: { $0.id == turnID && !$0.isDeleted })
            else {
                return .init(status: .cancelled,
                             detail: "Removed from the chat's queue before it started.", agentRunID: nil)
            }
            guard let admitted = turn.admittedRunID else {
                return .init(status: .queued, detail: run.detail, agentRunID: nil)
            }
            agentRunID = admitted
        }
        guard let record = chat.runRecords.first(where: { $0.id == agentRunID && !$0.isDeleted }) else {
            return .init(status: .failed, detail: "The chat no longer has a record of this run.",
                         agentRunID: agentRunID)
        }
        let status = ScheduledTaskRunStatusPolicy.status(for: record.status)
        let detail: String?
        // A run may have been refused something nobody was there to approve:
        // its history row says so, whether it then finished or not. The
        // run's transcript is read once, when the run reaches the state.
        func ended(error: String?) -> String? {
            UnattendedApprovalDecline.historyDetail(error: error, previousDetail: run.detail, sameStatus: status == run.status) {
                UnattendedApprovalDecline.kinds(in: chat, runID: agentRunID)
            }
        }
        switch status {
        case .waitingForApproval: detail = "Waiting for approval in its chat."
        case .paused:
            // Paused by the scheduler while it waited for an approval: the
            // row says so for as long as it stays paused.
            let parked = parkedRuns.contains(run.id)
                || (run.status == .paused && ScheduledApprovalPark.isNoted(in: run.detail))
            detail = ScheduledApprovalPark.detail(ended(error: record.lastError), parked: parked)
        case .incomplete, .failed, .cancelled: detail = ended(error: record.lastError)
        case .completed: detail = ended(error: nil)
        default: detail = nil
        }
        return .init(status: status, detail: detail, agentRunID: agentRunID)
    }


    /// Loads the occurrence's chosen model for the earliest due request when it is
    /// not loaded and nothing else uses it, then admits it through the same
    /// load-to-send boundary as the composer.
    func startQueuedRuns(now: Date) async {
        guard !Task.isCancelled, admissionSuspensionCount == 0, preparingRunID == nil else { return }
        let queued = tasks.flatMap(\.runs)
            .filter { !$0.isDeleted && $0.status == .queued }
            .sorted { $0.scheduledFor < $1.scheduledFor }
        for run in queued {
            if let attempt = startAttempts[run.id], attempt.retryAt > now { continue }
            guard let chat = thread(id: run.targetThreadID),
                  let turn = pendingTurn(for: run),
                  (turn.scheduledFor ?? .distantPast) <= now
            else { continue }
            // A run a schedule started that waits for an approval holds the
            // model until somebody answers. A later task that is due does
            // not wait for that: the waiting run is paused in its chat,
            // where Resume continues it and asks again.
            if await parkApproval(blocking: run, chat: chat) { return }
            // Own the complete caller before its first identity query. Invalidating
            // admission revokes publication but leaves this caller joinable until
            // its entered worker and every model/folder await have returned.
            guard environment.beginPreparation(chat.id) else { continue }
            let request = UUID(), errorRevision = monitorErrorRevision
            admissionRequest = request
            preparingRunID = run.id
            var laneForCleanup: Lane?
            var controllerIdentity: ChatRuntimeIdentity?
            var ownsProjectPreparation = false
            defer {
                if let lane = laneForCleanup, let identity = controllerIdentity {
                    lane.controller.finishRunControlPreparation(thread: chat, request: request)
                    if lane.controller.scheduledQueueProjectOwner == request {
                        lane.controller.projectFolderAccess.discardPreparedAdmission()
                        lane.controller.scheduledQueueProjectOwner = nil
                    }
                    if lane.controller.scheduledQueueRequests[identity] == request {
                        lane.controller.scheduledQueueRequests[identity] = nil
                    }
                    lane.controller.finishScheduledQueuePreparation()
                }
                environment.endPreparation(chat.id)
                if admissionRequest == request { admissionRequest = nil }
                preparingRunID = nil
                finishPreparationWaiters()
            }
            let ownsAttempt: @MainActor () -> Bool = {
                !Task.isCancelled && self.admissionSuspensionCount == 0
                    && self.admissionRequest == request && self.monitorErrorRevision == errorRevision
                    && self.thread(id: chat.id) === chat && self.pendingTurn(for: run) === turn
                    && !run.isDeleted && run.status == .queued && !chat.isDeleted
                    && (controllerIdentity.map { identity in
                        laneForCleanup?.controller.scheduledQueueRequests[identity] == request
                            && (!ownsProjectPreparation || laneForCleanup?.controller.scheduledQueueProjectOwner == request)
                            && laneForCleanup?.controller.admissionSuspended == false
                            && laneForCleanup?.controller.scheduledQueueDrainCount == 0
                    } ?? true)
            }
            let registerController: @MainActor (Lane) -> Bool = { lane in
                if controllerIdentity != nil {
                    return laneForCleanup?.controller === lane.controller && laneForCleanup?.runtime === lane.runtime && ownsAttempt()
                }
                guard !lane.controller.admissionSuspended, lane.controller.scheduledQueueDrainCount == 0 else { return false }
                let identity = chat.runtimeDescriptor.identity
                laneForCleanup = lane; controllerIdentity = identity
                lane.controller.scheduledQueueRequests[identity] = request
                lane.controller.beginRunControlPreparation(thread: chat, runtime: lane.runtime, request: request, kind: .queue)
                lane.controller.pendingScheduledQueuePreparations += 1
                return true
            }
            var identityProof: ScheduledRequestPolicy.PreparedQueueExecution?
            do {
                try ScheduledRequestPolicy.validateReviewedContract(turn)
                if try run.executionMode() == .computer {
                    guard let lane = environment.lane(chat) else {
                        setDetail(run, ScheduledTaskError.unavailableModel.localizedDescription); continue
                    }
                    guard registerController(lane) else { continue }
                    let routingRevision = lane.controller.modelRoutingRevision
                    let controllerRoute = ScheduledPreparationBinding { try lane.controller.modelRouting?.routeStamp(chat) }
                    let controllerModel = ScheduledPreparationBinding { try lane.controller.modelRouting?.selectedModel(chat) }
                    let selected = ScheduledPreparationBinding { environment.model(chat) }
                    let choiceModel = ScheduledPreparationBinding { try ChatModelChoice.decode(run.modelChoiceData).flatMap { environment.modelForChoice($0) } }
                    let route = ScheduledPreparationBinding { try environment.routeStamp(chat) }
                    identityProof = try await ScheduledRequestPolicy.prepareQueueExecution(turn, runtime: lane.runtime,
                        preparation: admissionIdentityPreparation, persistence: store.persistence,
                        query: environment.validateComputerIdentity, requireApplied: false,
                        isCurrent: {
                            let currentLane = self.environment.lane(chat)
                            return ownsAttempt() && currentLane?.runtime === lane.runtime && currentLane?.controller === lane.controller
                                && lane.controller.modelRoutingRevision == routingRevision
                                && ScheduledPreparationBinding { try lane.controller.modelRouting?.routeStamp(chat) } == controllerRoute
                                && ScheduledPreparationBinding { try lane.controller.modelRouting?.selectedModel(chat) } == controllerModel
                                && ScheduledPreparationBinding { self.environment.model(chat) } == selected
                                && ScheduledPreparationBinding { try ChatModelChoice.decode(run.modelChoiceData).flatMap { self.environment.modelForChoice($0) } } == choiceModel
                                && ScheduledPreparationBinding { try self.environment.routeStamp(chat) } == route
                        })
                }
                _ = try ScheduledTaskAccessConfiguration.decode(run.accessConfigurationData)
                if run.reviewedTaskContractData != nil {
                    guard canReviewRequirements(in: chat, configuration: try ScheduledTaskAccessConfiguration.decode(run.accessConfigurationData)) else { throw ScheduledTaskError.reviewedContractUnavailable }
                }
            } catch {
                guard ownsAttempt(), !(error is CancellationError) else { continue }
                failUnstartedRun(run, detail: error.localizedDescription)
                continue
            }
            guard ownsAttempt() else { continue }
            if environment.needsOrdinaryPreparation(), (try? run.executionMode()) != .documents {
                // The runtime is still set up for Documents. An ordinary run
                // leaves that first: its model cannot be selected or loaded
                // while it holds. A runtime that is busy refuses, and the
                // run waits.
                do { try await environment.prepareOrdinaryRun() }
                catch {
                    guard ownsAttempt(), !(error is CancellationError) else { continue }
                    setDetail(run, String(localized: "Waiting: \(error.localizedDescription)"))
                    continue
                }
                guard ownsAttempt() else { continue }
            }
            let frozenChoiceData = run.modelChoiceData
            let frozenReviewedData = run.reviewedTaskContractData
            let frozenChoice: ChatModelChoice?
            do {
                frozenChoice = try ChatModelChoice.decode(frozenChoiceData)
                let runMode = try run.executionMode()
                guard frozenChoice != nil || (runMode != .comparison && runMode != .documents) else {
                    throw ChatModelRoutingError.invalidChoice
                }
                if let choice = frozenChoice {
                    guard choice.use == runMode.modelUse,
                          run.status == .queued, !run.isDeleted,
                          turn.thread === chat, !turn.isDeleted, turn.admittedRunID == nil,
                          turn.modelIdentifier == choice.modelIdentifier,
                          turn.modelChoiceRevision != nil else {
                        throw ChatModelRoutingError.invalidChoice
                    }
                    guard environment.modelForChoice(choice)?.isLoadable == true else {
                        throw ScheduledTaskError.unavailableModel
                    }
                    // Selection and re-stamping this exact queued request save
                    // together. Other queued input keeps its original choice.
                    // Documents selects its answering model with its folder,
                    // once the model is free.
                    if runMode != .documents { try environment.selectModelChoice(choice, chat, turn) }
                }
            } catch {
                setDetail(run, String(localized: "Waiting: \(error.localizedDescription)"))
                continue
            }
            guard let lane = environment.lane(chat) else {
                setDetail(run, "Waiting: this chat's model is unavailable. Open the chat and choose a model.")
                continue
            }
            guard registerController(lane) else { continue }
            guard lane.controller.pendingApproval == nil,
                  !lane.controller.isGenerating,
                  !lane.runtime.runtimeOperationActive,
                  !lane.runtime.runSupervisor.hasActiveRun,
                  lane.controller.scheduledQueueProjectOwner == nil
            else {
                setDetail(run, "Waiting for the current model work to finish.")
                continue
            }
            lane.controller.scheduledQueueProjectOwner = request
            ownsProjectPreparation = true
            let mode: ScheduledTaskMode
            let settings: ScheduledTaskRunSettings?
            do {
                if var configuration = try ScheduledTaskAccessConfiguration.decode(run.accessConfigurationData) {
                    // A task the model scheduled never raises its chat above
                    // what the chat has now; the run keeps the lowered value.
                    if run.task?.origin == .agent {
                        let capped = try configuration.ceiling(in: chat)
                        if capped != configuration {
                            let encoder = JSONEncoder()
                            encoder.outputFormatting = .sortedKeys
                            let data = try encoder.encode(capped)
                            let session = try store.persistence.session(for: run.modelContext, operation: "lower scheduled access")
                            try session.update(run) { $0.accessConfigurationData = data }
                            try session.save(operation: "lower scheduled access")
                            configuration = capped
                        }
                    }
                    let changesSettings = !configuration.matches(chat)
                    try configuration.apply(to: chat, store: store)
                    if changesSettings { lane.runtime.invalidateSession(for: chat.runtimeDescriptor) }
                }
                mode = try run.executionMode()
                settings = try ScheduledTaskRunSettings.decode(run.runSettingsData)
                let before = ScheduledAppliedSettings(chat)
                let settingsModel = frozenChoice.flatMap { environment.modelForChoice($0) } ?? environment.model(chat)
                var settingsFailure: Error?
                try store.updateChatSettings(chat, operation: "apply scheduled mode") {
                    $0.councilEnabled = mode == .council; $0.comparisonEnabledStorage = mode == .comparison
                    $0.agentMode = mode == .agent; $0.projectContextEnabled = mode == .agent
                    do { try settings?.apply(to: $0, mode: mode, model: settingsModel, first: frozenChoice) }
                    catch { settingsFailure = error }
                }
                if let settingsFailure { throw settingsFailure }
                // A changed thinking level, context cap or Council role starts
                // a fresh model session, as it does from the composer.
                if ScheduledAppliedSettings(chat) != before { lane.runtime.invalidateSession(for: chat.runtimeDescriptor) }
                // The strict proof above is reused only across this synchronous
                // application of the occurrence's frozen settings. A Documents
                // run is applied in full only once its model is selected below.
                if mode != .documents {
                    _ = try ScheduledRequestPolicy.PreparedQueueExecution.capture(turn, runtime: lane.runtime,
                        persistence: store.persistence, isCurrent: ownsAttempt, identityProof: identityProof)
                }
            } catch {
                failUnstartedRun(run, detail: error.localizedDescription)
                continue
            }
            if mode == .documents {
                guard let prepare = environment.prepareDocuments, let folder = settings?.documents,
                      let choice = frozenChoice, let answering = environment.modelForChoice(choice) else {
                    failUnstartedRun(run, detail: ScheduledTaskError.documentsUnavailable.localizedDescription)
                    continue
                }
                do {
                    try await prepare(chat, turn, choice, folder, ownsAttempt)
                    guard ownsAttempt() else { continue }
                    _ = try ScheduledRequestPolicy.PreparedQueueExecution.capture(turn, runtime: lane.runtime,
                        persistence: store.persistence, isCurrent: ownsAttempt, identityProof: identityProof)
                } catch {
                    guard ownsAttempt(), !(error is CancellationError) else { continue }
                    recordStartFailure(run, model: answering, error: error, now: clock())
                    continue
                }
            }
            if environment.model(chat)?.externalEngine != nil {
                failUnstartedRun(run, detail: ExternalAgentProtocol.foregroundOnly)
                continue
            }
            guard let model = environment.model(chat), model.isLoadable else {
                setDetail(run, "Waiting: choose an available model for this chat.")
                continue
            }
            let capturedRoute: ChatModelRouteStamp?
            do {
                capturedRoute = try environment.routeStamp(chat)
                if let choice = frozenChoice {
                    guard model.id == choice.modelIdentifier, model.packageFormat == choice.format,
                          let capturedRoute, turn.matchesModelRoute(capturedRoute) else {
                        throw ChatModelRoutingError.staleRoute
                    }
                }
            } catch {
                setDetail(run, String(localized: "Waiting: \(error.localizedDescription)"))
                continue
            }
            let engine = lane.runtime.engine
            var expectedLoadedModel = engine.loadedModel
            let selectedChoiceModel = ScheduledPreparationBinding { frozenChoice.flatMap { environment.modelForChoice($0) } }
            let routingRevision = lane.controller.modelRoutingRevision
            let controllerRoute = ScheduledPreparationBinding { try lane.controller.modelRouting?.routeStamp(chat) }
            let controllerModel = ScheduledPreparationBinding { try lane.controller.modelRouting?.selectedModel(chat) }
            let baseCurrent: @MainActor () -> Bool = {
                guard ownsAttempt(), self.environment.lane(chat)?.runtime === lane.runtime,
                      self.environment.lane(chat)?.controller === lane.controller,
                      self.environment.model(chat) == model,
                      lane.controller.modelRoutingRevision == routingRevision,
                      ScheduledPreparationBinding({ try lane.controller.modelRouting?.routeStamp(chat) }) == controllerRoute,
                      ScheduledPreparationBinding({ try lane.controller.modelRouting?.selectedModel(chat) }) == controllerModel,
                      ScheduledPreparationBinding({ frozenChoice.flatMap { self.environment.modelForChoice($0) } }) == selectedChoiceModel,
                      frozenReviewedData == nil || self.canReviewRequirements(in: chat),
                      ScheduledPreparationBinding({ try self.environment.routeStamp(chat) }) == .value(capturedRoute) else { return false }
                return capturedRoute.map { turn.matchesModelRoute($0) } ?? (frozenChoice == nil)
            }
            var ticket: ScheduledRequestPolicy.PreparedQueueExecution
            do {
                ticket = try ScheduledRequestPolicy.PreparedQueueExecution.capture(turn, runtime: lane.runtime,
                    persistence: store.persistence, isCurrent: baseCurrent, captureLoadedModel: false, identityProof: identityProof)
            } catch {
                guard ownsAttempt(), !(error is CancellationError) else { continue }
                failUnstartedRun(run, detail: error.localizedDescription); continue
            }
            if mode == .comparison {
                // The comparison loads and releases its two models itself.
                guard let start = environment.startComparison else {
                    failUnstartedRun(run, detail: ScheduledTaskError.comparisonUnavailable.localizedDescription)
                    continue
                }
                do {
                    if try start(chat, turn, ticket) {
                        startAttempts[run.id] = nil
                    } else if ownsAttempt(), pendingTurn(for: run) === turn {
                        recordStartFailure(run, model: model, error: ComposerSubmissionError.rejected, now: clock())
                    }
                } catch {
                    if ownsAttempt(), pendingTurn(for: run) === turn {
                        recordStartFailure(run, model: model, error: error, now: clock())
                    }
                }
                return
            }
            let graphCurrent: @MainActor () -> Bool = { (try? ticket.resolve(turn, runtime: lane.runtime)) != nil }
            let isCurrent: @MainActor () -> Bool = { graphCurrent() && engine.loadedModel == expectedLoadedModel }
            let folderReady = await lane.controller.prepareProjectFolder(in: chat, isCurrent: isCurrent)
            guard isCurrent() else { continue }
            guard folderReady else {
                setDetail(run, lane.controller.projectFolderAccess.presentation(for: chat)?.message
                    ?? String(localized: "Project unavailable. Choose the folder again."))
                continue
            }
            if engine.isModelLoaded, engine.loadedModel == model {
                // The chat's queue normally admits it within a second.
                guard await lane.controller.prepareProjectFolder(in: chat, forAdmission: true, isCurrent: isCurrent), isCurrent() else { continue }
                let receipt: AttachmentAdmissionReceipt?
                do { receipt = try await lane.controller.prepareQueuedAttachmentInput(turn, thread: chat, runtime: lane.runtime, isCurrent: isCurrent) }
                catch { if isCurrent(), !(error is CancellationError) { setDetail(run, error.localizedDescription) }; continue }
                guard isCurrent() else { continue }
                let started = lane.controller.processNextQueuedTurn(
                    in: chat, runtime: lane.runtime, now: now, expectedTurnID: turn.id, preparedScheduledExecution: ticket, attachmentReceipt: receipt)
                if !started, isCurrent(),
                   pendingTurn(for: run) != nil {
                    setDetail(run, waitingReason(chat: chat, model: model))
                }
                continue
            }
            guard isCurrent() else { continue }
            setDetail(run, engine.isModelLoaded ? "Switching to \(model.name)…" : "Loading \(model.name)…")
            do {
                var attachmentReceipt: AttachmentAdmissionReceipt?
                // Only our own synchronous status publication changes the saved
                // snapshot. The immutable strict identity proof is unchanged.
                ticket = try ScheduledRequestPolicy.PreparedQueueExecution.capture(turn, runtime: lane.runtime,
                    persistence: store.persistence, isCurrent: baseCurrent, captureLoadedModel: false, identityProof: identityProof)
                _ = try await ComposerSubmissionCoordinator().submit(
                    model: model,
                    loadedModelIdentifier: { engine.isModelLoaded ? engine.loadedModel?.id : nil },
                    loadedRuntimeMatches: { engine.loadedModel == model },
                    load: {
                        guard isCurrent() else { throw ComposerSubmissionError.changed }
                        try environment.validateLoading(chat)
                        guard graphCurrent(), engine.loadedModel == expectedLoadedModel || engine.loadedModel == model else { throw ComposerSubmissionError.changed }
                        do { try await lane.runtime.load($0) }
                        catch {
                            guard graphCurrent(), engine.loadedModel == nil || engine.loadedModel == model else { throw ComposerSubmissionError.changed }
                            expectedLoadedModel = engine.loadedModel
                            throw error
                        }
                        guard graphCurrent(), engine.loadedModel == model else { throw ComposerSubmissionError.changed }
                        expectedLoadedModel = model
                    },
                    unload: {
                        guard isCurrent() else { throw ComposerSubmissionError.changed }
                        try await lane.runtime.unload()
                        guard graphCurrent(), engine.loadedModel == nil else { throw ComposerSubmissionError.changed }
                        expectedLoadedModel = nil
                    },
                    isCurrent: isCurrent,
                    isRuntimeAvailable: {
                        !lane.runtime.runtimeOperationActive
                            && !lane.runtime.runSupervisor.hasActiveRun
                            && lane.runtime.runSupervisor.state == .idle
                            && !lane.controller.isGenerating
                    },
                    validateSelection: {
                        guard isCurrent() else { throw ComposerSubmissionError.changed }
                        try environment.validateLoading(chat)
                        try ComposerModelCompatibilityPolicy.validate(
                            model: model,
                            requiresTools: try run.executionMode() == .agent,
                            requiresComputer: try run.executionMode() == .computer,
                            computerRequiresVision: (try ticket.resolve(turn, runtime: lane.runtime))?.access?.observationMode == .visual,
                            hasImages: false,
                            hasVideos: false
                        )
                    },
                    validate: {
                        guard isCurrent() else { throw ComposerSubmissionError.changed }
                        guard await lane.controller.prepareProjectFolder(in: chat, forAdmission: true, isCurrent: isCurrent) else { throw ComposerSubmissionError.rejected }
                        guard isCurrent() else { throw ComposerSubmissionError.changed }
                        try environment.validateLoaded(chat)
                        attachmentReceipt = try await lane.controller.prepareQueuedAttachmentInput(turn, thread: chat, runtime: lane.runtime, isCurrent: isCurrent)
                    },
                    send: {
                        isCurrent() && lane.controller.processNextQueuedTurn(
                            in: chat, runtime: lane.runtime, now: now, expectedTurnID: turn.id, preparedScheduledExecution: ticket, attachmentReceipt: attachmentReceipt)
                    }
                )
                startAttempts[run.id] = nil
            } catch {
                // The ordinary queue monitor may have admitted this exact
                // request as loading completed. Never fail an admitted run.
                if isCurrent(), pendingTurn(for: run) === turn {
                    if case .changed? = error as? ComposerSubmissionError {
                        setDetail(run, String(localized: "Waiting: \(error.localizedDescription)"))
                    } else {
                        recordStartFailure(run, model: model, error: error, now: clock())
                    }
                }
            }
            return
        }
    }

    /// Pauses a run a schedule started that waits for an approval on a lane
    /// the due `run` needs. Nobody was asked to be there for such a run, so
    /// it must not hold the tasks behind it; paused, it keeps its work and
    /// its chat, and Resume there continues it and asks again. True when a
    /// run was paused.
    private func parkApproval(blocking run: ScheduledTaskRun, chat: ChatThread) async -> Bool {
        var lanes = environment.lanes()
        if let own = environment.lane(chat), !lanes.contains(where: { $0.controller === own.controller }) {
            lanes.append(own)
        }
        for lane in lanes {
            guard let request = lane.controller.pendingApproval, let holder = lane.controller.activeThread,
                  let record = holder.runRecords.first(where: {
                      !$0.isDeleted && $0.status == .waitingForApproval && $0.scheduledOccurrenceIDStorage != nil
                  }), let occurrence = record.scheduledOccurrenceIDStorage,
                  ScheduledApprovalParkPolicy.parks(holderOccurrence: occurrence, dueOccurrence: run.id,
                                                    sameChat: holder === chat) else { continue }
            parkedRuns.insert(occurrence)
            if await environment.pauseForApproval(lane, request) {
                synchronizeRuns()
                return true
            }
            parkedRuns.remove(occurrence)
        }
        return false
    }

    private func waitingReason(chat: ChatThread, model: DiscoveredModel) -> String {
        if model.externalEngine != nil { return ExternalAgentProtocol.foregroundOnly }
        if ModelCapabilityAdmissionPolicy.failure(
            capabilities: model.capabilities,
            requiresTools: chat.agentMode,
            requiresComputer: false,
            hasImages: false,
            hasVideos: false
        ) != nil {
            return "Waiting: \(model.name) cannot use this chat's tools. Choose another model in the chat."
        }
        if chat.agentMode, ProjectFolderSelection.validatedPath(chat.projectPath) == nil {
            return "Waiting: this chat's folder is unavailable. Open the chat and choose the folder again."
        }
        return "Waiting: the chat did not accept the request. Open the chat to check its folder and model."
    }

    private func recordStartFailure(_ run: ScheduledTaskRun, model: DiscoveredModel, error: Error, now: Date) {
        var attempt = startAttempts[run.id] ?? StartAttempt(count: 0, retryAt: now)
        attempt.count += 1
        let reason = Self.startFailureReason(error, model: model)
        guard attempt.count < Self.maximumStartAttempts else {
            startAttempts[run.id] = nil
            failUnstartedRun(run, detail: "Could not start after \(attempt.count) attempts. \(reason)")
            return
        }
        attempt.retryAt = now.addingTimeInterval(TimeInterval(60 * attempt.count))
        startAttempts[run.id] = attempt
        setDetail(run, "Could not start. \(reason) Retrying in \(attempt.count) min.")
    }

    static func startFailureReason(_ error: Error, model: DiscoveredModel) -> String {
        switch error as? ComposerSubmissionError {
        case .unsupportedTools?:
            "\(model.name) cannot use this chat's file tools."
        case .unsupportedComputerModel?, .unsupportedVisualComputerModel?:
            "\(model.name) cannot use Computer for this chat."
        case .unsupportedAttachments?:
            "\(model.name) cannot read this request's attachments."
        case .unavailable?:
            "\(model.name) is not available."
        case .busy?, .changed?:
            "The model was busy."
        case .replacementRequired?:
            "Another model has to be unloaded first."
        case .rejected?:
            "The chat did not accept the request. Open it to check its folder and model."
        case nil:
            error.localizedDescription
        }
    }

    /// The request leaves the chat's queue with its failed run, so it cannot
    /// start later without its schedule.
    private func failUnstartedRun(_ run: ScheduledTaskRun, detail: String) {
        let operation = "fail scheduled task run"
        guard let context = run.modelContext else { return }
        do {
            let session = try store.persistence.session(for: context, operation: operation)
            let turn = pendingTurn(for: run)
            try session.save(operation: "prepare \(operation)")
            do {
                if let turn, turn.modelContext === context { try session.delete(turn) }
                let now = clock()
                try session.update(run) {
                    $0.status = .failed
                    $0.detail = detail
                    $0.finishedAt = now
                    $0.updatedAt = now
                }
                try session.save(operation: operation)
            } catch {
                context.rollback()
                throw error
            }
        } catch {
            lastError = "Could not record a failed scheduled run: \(error.localizedDescription)"
        }
        didChange()
    }

    private func setDetail(_ run: ScheduledTaskRun, _ detail: String?) {
        guard !run.isDeleted, run.detail != detail else { return }
        do {
            let session = try store.persistence.session(for: run.modelContext, operation: "update scheduled task run")
            let now = clock()
            try session.update(run) {
                $0.detail = detail
                $0.updatedAt = now
            }
            try session.save(operation: "update scheduled task run")
        } catch {
            lastError = "Could not update scheduled task history: \(error.localizedDescription)"
        }
    }

    // MARK: - Power

    var keepsMacAwake: Bool {
        defaults.object(forKey: Self.keepAwakeDefaultsKey) as? Bool ?? true
    }

    /// While work is due within a day, App Nap must not delay the scheduler,
    /// and by default idle sleep must not skip the planned time. The display
    /// may still sleep.
    func refreshPower() {
        guard let power else { return }
        let horizon = clock().addingTimeInterval(Self.powerHorizon)
        let current = tasks
        let due = current.contains { task in
            task.state == .active && (task.nextRunAt.map { $0 <= horizon } ?? false)
        } || current.contains { $0.inProgressRun != nil }
        power.update(active: due, keepSystemAwake: keepsMacAwake)
    }

    private func didChange() {
        revision &+= 1
        refreshPower()
    }
}

private struct ScheduledTaskSnapshot {
    let nextRunAt: Date?
    let lastRunAt: Date?
    let stateStorage: String
    let updatedAt: Date
    let modeStorage: String?
    let missedRunPolicyStorage: String?
    let computerGrantData: Data?
    let requiredComputerBundleIdentifier: String?
    // What an edit replaces; a failed save puts all of it back.
    let title: String
    let instructions: String
    let anchorDate: Date
    let recurrenceStorage: String
    let destinationStorage: String
    let modelChoiceData: Data?
    let modelDisplayName: String?
    let reviewedContractData: Data?
    let accessConfigurationData: Data?
    let requiresComputer: Bool
    let runSettingsData: Data?

    init(_ task: ScheduledTask) {
        nextRunAt = task.nextRunAt
        lastRunAt = task.lastRunAt
        stateStorage = task.stateStorage
        updatedAt = task.updatedAt
        modeStorage = task.modeStorage; missedRunPolicyStorage = task.missedRunPolicyStorage; computerGrantData = task.computerGrantData
        requiredComputerBundleIdentifier = task.requiredComputerBundleIdentifier
        title = task.title; instructions = task.instructions; anchorDate = task.anchorDate
        recurrenceStorage = task.recurrenceStorage; destinationStorage = task.destinationStorage
        modelChoiceData = task.modelChoiceData; modelDisplayName = task.modelDisplayName
        reviewedContractData = task.reviewedContractData; accessConfigurationData = task.accessConfigurationData
        requiresComputer = task.requiresComputer
        runSettingsData = task.runSettingsData
    }

    func restore(on task: ScheduledTask) {
        task.nextRunAt = nextRunAt
        task.lastRunAt = lastRunAt
        task.stateStorage = stateStorage
        task.updatedAt = updatedAt
        task.modeStorage = modeStorage; task.missedRunPolicyStorage = missedRunPolicyStorage; task.computerGrantData = computerGrantData
        task.requiredComputerBundleIdentifier = requiredComputerBundleIdentifier
        task.title = title; task.instructions = instructions; task.anchorDate = anchorDate
        task.recurrenceStorage = recurrenceStorage; task.destinationStorage = destinationStorage
        task.modelChoiceData = modelChoiceData; task.modelDisplayName = modelDisplayName
        task.reviewedContractData = reviewedContractData; task.accessConfigurationData = accessConfigurationData
        task.requiresComputer = requiresComputer
        task.runSettingsData = runSettingsData
    }
}

/// A process activity: while held, App Nap cannot throttle the scheduler and,
/// when asked, the system does not idle-sleep. It never changes a setting.
/// The drafts preflight validated for one chat's schedule tool, by call.
@MainActor
final class ScheduledApprovalSnapshots {
    var drafts: [UUID: ScheduledTaskDraft] = [:]
}

@MainActor
final class ScheduledTaskPowerAssertion {
    private var activity: NSObjectProtocol?
    private var keepsSystemAwake = false

    var isHolding: Bool { activity != nil }

    func update(active: Bool, keepSystemAwake: Bool) {
        guard active else {
            release()
            return
        }
        guard activity == nil || keepsSystemAwake != keepSystemAwake else { return }
        release()
        activity = ProcessInfo.processInfo.beginActivity(
            options: keepSystemAwake ? .userInitiated : .userInitiatedAllowingIdleSystemSleep,
            reason: "LLMmini has a scheduled task due"
        )
        keepsSystemAwake = keepSystemAwake
    }

    func release() {
        if let activity { ProcessInfo.processInfo.endActivity(activity) }
        activity = nil
    }
}

private struct ScheduledTaskCoordinatorEnvironmentKey: EnvironmentKey {
    static let defaultValue: ScheduledTaskCoordinator? = nil
}

extension EnvironmentValues {
    var scheduledTasks: ScheduledTaskCoordinator? {
        get { self[ScheduledTaskCoordinatorEnvironmentKey.self] }
        set { self[ScheduledTaskCoordinatorEnvironmentKey.self] = newValue }
    }
}

/// What of a chat a run's settings can change that its model session depends on.
private struct ScheduledAppliedSettings: Equatable {
    let thinking: Bool
    let strength: ReasoningStrength
    let contextCap: Int
    let council: [String]

    @MainActor init(_ chat: ChatThread) {
        thinking = chat.thinkingEnabled
        strength = chat.reasoningStrength
        contextCap = chat.contextCapTokens
        council = chat.councilEnabled
            ? [chat.councilExpertPresetID, chat.councilCriticPresetID, chat.councilChairPresetID] : []
    }
}

/// When a run that waits for an approval gives way to a task that is due.
enum ScheduledApprovalParkPolicy {
    /// Only a run a schedule started is paused: a run the user started waits
    /// for the user as it always did. A task due in the same chat waits
    /// behind it instead, because a newer run in a chat retires the paused
    /// one, and the due task's own run is never paused for itself.
    static func parks(holderOccurrence: UUID?, dueOccurrence: UUID, sameChat: Bool) -> Bool {
        guard let holderOccurrence, holderOccurrence != dueOccurrence else { return false }
        return !sameChat
    }
}

/// The note on a run the scheduler paused while it waited for an approval,
/// kept in the stored detail as a word that does not depend on the language.
enum ScheduledApprovalPark {
    static let storageToken = "[[llmini-parked:approval]]"

    static var userNote: String {
        String(localized: "Paused while it waited for your approval, so that later scheduled tasks could run. Open its chat and press Resume: it continues and asks again.")
    }

    static func isNoted(in detail: String?) -> Bool { detail?.contains(storageToken) == true }

    static func detail(_ base: String?, parked: Bool) -> String? {
        let text = base?.replacingOccurrences(of: storageToken, with: "").trimmingCharacters(in: .whitespaces)
        guard parked else { return text?.isEmpty == true ? nil : text }
        return [text, storageToken].compactMap { $0 }.filter { !$0.isEmpty }.joined(separator: " ")
    }

    /// A stored detail as the user reads it: declines and this note written out.
    static func displayed(_ stored: String) -> String {
        UnattendedApprovalDecline.displayed(stored).replacingOccurrences(of: storageToken, with: userNote)
    }
}

/// Why a due occurrence has not started. Every case is a state the scheduler
/// or the chat's queue can really be in.
enum ScheduledTaskHold: Equatable {
    /// The model is working in a chat; runs go one at a time.
    case working(chat: String?, isOwnChat: Bool)
    /// A run waits for the user's approval, so the model is not free.
    case approval(chat: String?)
    /// A model is being loaded or unloaded for something else.
    case modelBusy
    /// This occurrence's own model is loading.
    case loading(model: String)
    /// Loading its model was refused by the memory policy and needs the
    /// user's "Load anyway" in the chat.
    case loadConfirmation(model: String)
    /// The model it was scheduled with cannot be loaded.
    case modelUnavailable
    /// macOS denied LLMmini the chat's project folder.
    case folderDenied
    /// A start failed; the scheduler tries again at this time.
    case retrying(Date)
    /// Nothing known holds it.
    case notHeld
}

enum ScheduledRequestPolicy {
    // A literal key path carries the compiler's Sendable proof. Keeping that
    // proof through Predicate's builder avoids erasing it in the optional UUID
    // macro expansion, while retaining SwiftData's bounded SQL fetches.
    static func queuedTurnPredicate(_ id: UUID) -> Predicate<ScheduledTaskRun> {
        let path: KeyPath<ScheduledTaskRun, UUID?> & Sendable = \ScheduledTaskRun.queuedTurnID
        let expected: UUID? = id
        return Predicate<ScheduledTaskRun> { variable in
            PredicateExpressions.build_Equal(
                lhs: PredicateExpressions.build_KeyPath(root: variable, keyPath: path),
                rhs: PredicateExpressions.build_Arg(expected))
        }
    }

    static func agentRunPredicate(_ id: UUID) -> Predicate<ScheduledTaskRun> {
        let path: KeyPath<ScheduledTaskRun, UUID?> & Sendable = \ScheduledTaskRun.agentRunID
        let expected: UUID? = id
        return Predicate<ScheduledTaskRun> { variable in
            PredicateExpressions.build_Equal(
                lhs: PredicateExpressions.build_KeyPath(root: variable, keyPath: path),
                rhs: PredicateExpressions.build_Arg(expected))
        }
    }

    /// Both queue admission paths must compare against the occurrence's freeze;
    /// validating a replaced or erased queued contract alone would lose Goal mode.
    @MainActor
    static func validateReviewedContract(_ turn: QueuedTurn) throws {
        guard let context = turn.modelContext ?? turn.thread?.modelContext else { return }
        let turnID = turn.id
        var query = FetchDescriptor<ScheduledTaskRun>(predicate: queuedTurnPredicate(turnID))
        query.fetchLimit = 2
        let runs = try context.fetch(query)
        guard !runs.isEmpty else { return }
        guard runs.count == 1, let run = runs.first, !run.isDeleted,
              run.status == .queued, let thread = turn.thread,
              run.targetThreadID == thread.id,
              run.reviewedTaskContractData == turn.reviewedTaskContractData else {
            throw ScheduledTaskError.invalidReviewedContract
        }
        if let data = run.reviewedTaskContractData {
            guard data.count <= ScheduledTaskContractReview.maximumEncodedBytes,
                  (try? JSONDecoder().decode(AgentTaskContract.self, from: data)) != nil else {
                throw ScheduledTaskError.invalidReviewedContract
            }
        }
    }

    struct Execution {
        let mode: ScheduledTaskMode
        let access: ComputerAppAccess?
        let authorization: ScheduledComputerRunAuthorization?
    }

    @MainActor
    static func occurrence(for turn: QueuedTurn) throws -> ScheduledTaskRun? {
        guard let context = turn.modelContext ?? turn.thread?.modelContext else { return nil }
        var query = FetchDescriptor<ScheduledTaskRun>(predicate: queuedTurnPredicate(turn.id)); query.fetchLimit = 2
        let runs = try context.fetch(query)
        guard runs.count <= 1 else { throw ScheduledTaskError.invalidAccessConfiguration }
        return runs.first
    }

    @MainActor
    static func resolveExecution(_ turn: QueuedTurn, runtime: RuntimeCoordinator,
                                 requireApplied: Bool = true, admittedRecordID: UUID? = nil, strictCode: Bool = true) throws -> Execution? {
        try bindExecution(turn, runtime: runtime, requireApplied: requireApplied, admittedRecordID: admittedRecordID) { grant in
            try runtime.computerApps.validateScheduledIdentity(grant.identity, strict: strictCode)
        }
    }

    @MainActor
    private static func bindExecution(_ turn: QueuedTurn, runtime: RuntimeCoordinator,
                                      requireApplied: Bool = true, admittedRecordID: UUID? = nil,
                                      validateIdentity: (ScheduledComputerGrant) throws -> Void) throws -> Execution? {
        guard let run = try occurrence(for: turn) else { return nil }
        guard let chat = turn.thread, let task = run.task, let owner = task.thread,
              !task.isDeleted, !run.isDeleted, !chat.isDeleted, !owner.isDeleted, !turn.isDeleted,
              run.targetThreadID == chat.id, run.queuedTurnID == turn.id,
              admittedRecordID.map({ turn.admittedRunID == $0 && (run.agentRunID == nil || run.agentRunID == $0) })
                ?? (run.status == .queued && turn.admittedRunID == nil) else {
            throw ScheduledTaskError.invalidAccessConfiguration
        }
        let mode = try run.executionMode()
        if let config = try ScheduledTaskAccessConfiguration.decode(run.accessConfigurationData) {
            _ = try config.resolveRoot()
            if requireApplied, mode == .agent, !config.matches(chat) { throw ScheduledTaskError.scheduledAccessChanged }
        }
        // Council, Compare and Documents start only in a chat already set
        // up as their occurrence asks; until the scheduler has done that,
        // the chat's own queue leaves the request alone.
        if requireApplied, mode == .council || mode == .comparison || mode == .documents {
            let settings = try ScheduledTaskRunSettings.decode(run.runSettingsData) ?? .init()
            guard settings.isApplied(to: chat, mode: mode) else { throw ScheduledTaskError.scheduledAccessChanged }
        }
        guard mode == .computer else { return Execution(mode: mode, access: nil, authorization: nil) }
        guard owner === chat, task.destination == .thisChat,
              let grant = try ScheduledComputerGrant.decode(task.computerGrantData),
              grant.taskID == task.id, grant.ownerChatID == chat.id,
              run.computerGrantRevision == grant.revision,
              run.requiredComputerBundleIdentifier == grant.bundleIdentifier else {
            throw ScheduledTaskError.computerAccessMissing
        }
        guard runtime.computerApps.permissionState.isReady else { throw ComputerAppAccessError.permissionRequired }
        try validateIdentity(grant)
        let access = try grant.access
        let authorization = ScheduledComputerRunAuthorization(grant: grant,
            liveValidator: runtime.computerApps.scheduledLiveValidator(for: grant.identity),
            launcher: runtime.computerApps.scheduledLauncher(for: grant.identity)) { recordID in
            guard !task.isDeleted, !run.isDeleted, !turn.isDeleted, !chat.isDeleted,
                  task.thread === chat, run.task === task, turn.thread === chat,
                  run.targetThreadID == chat.id, run.queuedTurnID == turn.id,
                  let recordID, turn.admittedRunID == recordID,
                  run.agentRunID == nil || run.agentRunID == recordID,
                  let record = chat.runRecords.first(where: { !$0.isDeleted && $0.thread === chat && $0.id == recordID }),
                  [.queued, .running, .compacting, .recovering, .retryBackoff, .waitingForApproval].contains(record.status),
                  record.scheduledTaskIDStorage == task.id, record.scheduledOccurrenceIDStorage == run.id,
                  let current = try ScheduledComputerGrant.decode(task.computerGrantData),
                  current == grant, run.computerGrantRevision == current.revision else {
                throw ScheduledTaskError.computerAccessMissing
            }
        }
        return Execution(mode: mode, access: access, authorization: authorization)
    }

    /// A queue attempt owns this ticket only through its synchronous claim/send.
    /// Persistent objects remain actor-bound; only the identity reaches the worker.
    @MainActor
    final class PreparedQueueExecution {
        private let turn: QueuedTurn
        private let runtime: RuntimeCoordinator
        private let current: @MainActor () -> Bool
        private let grant: ScheduledComputerGrant?
        private let requireApplied: Bool
        private let permission: ComputerPermissionState
        private let running: [ScheduledAppRunningSnapshot]?
        private var identityChecked = false

        private init(turn: QueuedTurn, runtime: RuntimeCoordinator, current: @escaping @MainActor () -> Bool,
                     grant: ScheduledComputerGrant?, requireApplied: Bool,
                     permission: ComputerPermissionState, running: [ScheduledAppRunningSnapshot]?) {
            self.turn = turn; self.runtime = runtime; self.current = current; self.grant = grant
            self.requireApplied = requireApplied; self.permission = permission; self.running = running
        }

        func resolve(_ turn: QueuedTurn, runtime: RuntimeCoordinator) throws -> Execution? {
            guard self.turn === turn, self.runtime === runtime, current() else { throw CancellationError() }
            try validateReviewedContract(turn)
            return try bindExecution(turn, runtime: runtime, requireApplied: requireApplied) { currentGrant in
                guard currentGrant == self.grant else { throw CancellationError() }
            }
        }

        fileprivate static func capture(_ turn: QueuedTurn, runtime: RuntimeCoordinator,
                                        persistence: ChatPersistenceCoordinator, isCurrent: @escaping @MainActor () -> Bool,
                                        requireApplied: Bool = true, captureLoadedModel: Bool = true,
                                        identityProof: PreparedQueueExecution? = nil) throws -> PreparedQueueExecution {
            guard isCurrent(), !Task.isCancelled else { throw CancellationError() }
            try validateReviewedContract(turn)
            var grant: ScheduledComputerGrant?
            _ = try bindExecution(turn, runtime: runtime, requireApplied: requireApplied) { grant = $0 }
            guard let chat = turn.thread, let context = chat.modelContext,
                  turn.modelContext === context, !chat.isDeleted, !turn.isDeleted else {
                throw ScheduledTaskError.invalidAccessConfiguration
            }
            let run = try occurrence(for: turn), task = run?.task, owner = task?.thread
            let reference = try persistence.reference(to: chat, operation: "prepare scheduled queue admission")
            let ownerReference = try owner.map { try persistence.reference(to: $0, operation: "prepare scheduled queue owner") }
            let snapshot = ScheduledQueueExecutionSnapshot(turn: turn, run: run, task: task, owner: owner, chat: chat)
            let model = runtime.engine.loadedModel, permission = runtime.computerApps.permissionState
            let running = try grant.map { try ScheduledAppRunningSnapshot.capture(bundleIdentifier: $0.bundleIdentifier) }
            // A scheduler may re-freeze after its own synchronous settings/status
            // changes. Only an already checked, identical grant/canonical live
            // copy/permission can carry the signing result into that new phase.
            if let identityProof {
                guard identityProof.identityChecked, identityProof.turn === turn, identityProof.runtime === runtime,
                      identityProof.grant == grant, identityProof.permission == permission,
                      identityProof.running == running else { throw CancellationError() }
            } else if !captureLoadedModel && grant != nil { throw CancellationError() }
            let current: @MainActor () -> Bool = {
                guard isCurrent(), !Task.isCancelled, !turn.isDeleted, !chat.isDeleted,
                      turn.modelContext === context, chat.modelContext === context,
                      (try? reference.resolve()) === chat,
                      ownerReference.map({ (try? $0.resolve()) === owner }) ?? true,
                      turn.thread === chat, chat.queuedTurns.contains(where: { $0 === turn }),
                      (!captureLoadedModel || runtime.engine.loadedModel == model), runtime.computerApps.permissionState == permission,
                      sameOccurrence(turn, expected: run),
                      run?.task === task, task?.thread === owner,
                      run.map({ !$0.isDeleted && $0.modelContext === context }) ?? true,
                      task.map({ !$0.isDeleted && $0.modelContext === context && owner?.scheduledTasks.contains(where: { $0 === task }) == true }) ?? true,
                      owner.map({ !$0.isDeleted && $0.modelContext === context }) ?? true,
                      ScheduledQueueExecutionSnapshot(turn: turn, run: run, task: task, owner: owner, chat: chat) == snapshot else { return false }
                if let grant {
                    guard (try? ScheduledAppRunningSnapshot.capture(bundleIdentifier: grant.bundleIdentifier)) == running else { return false }
                }
                return true
            }
            let ticket = PreparedQueueExecution(turn: turn, runtime: runtime, current: current, grant: grant,
                         requireApplied: requireApplied, permission: permission, running: running)
            ticket.identityChecked = grant == nil || identityProof?.identityChecked == true
            return ticket
        }

        fileprivate func checkIdentity(using preparation: ScheduledComputerIdentityPreparation,
                                       query: @escaping @Sendable (ScheduledAppCodeIdentity) throws -> Void) async throws {
            if let identity = grant?.identity {
                do { try await preparation.run { try query(identity) } }
                catch { guard current() else { throw CancellationError() }; throw error }
            }
            _ = try resolve(turn, runtime: runtime)
            identityChecked = true
        }
    }

    @MainActor
    static func prepareQueueExecution(_ turn: QueuedTurn, runtime: RuntimeCoordinator,
                                      preparation: ScheduledComputerIdentityPreparation,
                                      persistence: ChatPersistenceCoordinator,
                                      query: @escaping @Sendable (ScheduledAppCodeIdentity) throws -> Void,
                                      requireApplied: Bool = true,
                                      isCurrent: @escaping @MainActor () -> Bool) async throws -> PreparedQueueExecution {
        let ticket = try PreparedQueueExecution.capture(turn, runtime: runtime, persistence: persistence, isCurrent: isCurrent, requireApplied: requireApplied)
        try await ticket.checkIdentity(using: preparation, query: query)
        return ticket
    }

    @MainActor
    private static func sameOccurrence(_ turn: QueuedTurn, expected: ScheduledTaskRun?) -> Bool {
        do { return try occurrence(for: turn) === expected } catch { return false }
    }

    @MainActor
    static func resolveResume(_ record: AgentRunRecord, thread: ChatThread, runtime: RuntimeCoordinator) throws -> Execution? {
        try bindResume(record, thread: thread, runtime: runtime) {
            try runtime.computerApps.validateScheduledIdentity($0.identity, strict: true)
        }
    }

    @MainActor
    private static func bindResume(_ record: AgentRunRecord, thread: ChatThread, runtime: RuntimeCoordinator,
                                   validateIdentity: (ScheduledComputerGrant) throws -> Void) throws -> Execution? {
        // Claimed queue rows are durable tombstones and survive normal completion.
        let turns = thread.queuedTurns.filter { !$0.isDeleted && $0.admittedRunID == record.id }
        let matches = try turns.filter { try occurrence(for: $0) != nil }
        guard matches.count <= 1 else { throw ScheduledTaskError.invalidAccessConfiguration }
        if let turn = matches.first {
            guard let run = try occurrence(for: turn),
                  record.scheduledOccurrenceIDStorage == nil || record.scheduledOccurrenceIDStorage == run.id,
                  record.scheduledTaskIDStorage == nil || record.scheduledTaskIDStorage == run.task?.id else { throw ScheduledTaskError.computerAccessMissing }
            return try bindExecution(turn, runtime: runtime, admittedRecordID: record.id, validateIdentity: validateIdentity)
        }
        guard record.scheduledTaskIDStorage == nil, record.scheduledOccurrenceIDStorage == nil else { throw ScheduledTaskError.scheduledTaskMissing }
        if let context = thread.modelContext {
            var query = FetchDescriptor<ScheduledTaskRun>(predicate: agentRunPredicate(record.id)); query.fetchLimit = 1
            guard try context.fetch(query).isEmpty else { throw ScheduledTaskError.computerAccessMissing }
        }
        return nil
    }

    /// Resume owns an already admitted record and tombstone. A queue ticket's
    /// unclaimed/status rules do not apply to this lifecycle.
    @MainActor
    final class PreparedResumeExecution {
        private let record: AgentRunRecord
        private let thread: ChatThread
        private let runtime: RuntimeCoordinator
        private let persistence: ChatPersistenceCoordinator
        private let applicationURL: @MainActor (String) -> URL?
        private let baseCurrent: @MainActor () -> Bool
        private let baseCompensationCurrent: @MainActor () -> Bool
        private var current: @MainActor () -> Bool
        private var compensationCurrent: @MainActor () -> Bool
        private var currentAfterOwnedTargetRevocation: @MainActor (Bool) -> Bool
        private let grant: ScheduledComputerGrant?
        private let permission: ComputerPermissionState
        private let running: [ScheduledAppRunningSnapshot]?
        private var loadedModel: DiscoveredModel?
        private let preferredCopy: String?
        private var modelLoaded: Bool
        private var modelLifecycleRevision: UInt64
        private var nativeSelectionRevision: UUID?
        private var identityChecked = false

        private init(record: AgentRunRecord, thread: ChatThread, runtime: RuntimeCoordinator,
                     persistence: ChatPersistenceCoordinator, applicationURL: @escaping @MainActor (String) -> URL?,
                     baseCurrent: @escaping @MainActor () -> Bool,
                     baseCompensationCurrent: @escaping @MainActor () -> Bool,
                     current: @escaping @MainActor () -> Bool, compensationCurrent: @escaping @MainActor () -> Bool,
                     currentAfterOwnedTargetRevocation: @escaping @MainActor (Bool) -> Bool,
                     grant: ScheduledComputerGrant?,
                     permission: ComputerPermissionState, running: [ScheduledAppRunningSnapshot]?, preferredCopy: String?,
                     nativeSelectionRevision: UUID?) {
            self.record = record; self.thread = thread; self.runtime = runtime; self.persistence = persistence
            self.applicationURL = applicationURL
            self.baseCurrent = baseCurrent; self.baseCompensationCurrent = baseCompensationCurrent
            self.current = current; self.compensationCurrent = compensationCurrent; self.grant = grant
            self.currentAfterOwnedTargetRevocation = currentAfterOwnedTargetRevocation
            self.permission = permission; self.running = running
            self.preferredCopy = preferredCopy
            loadedModel = runtime.engine.loadedModel; modelLoaded = runtime.engine.isModelLoaded
            modelLifecycleRevision = runtime.engine.modelLifecycleRevision
            self.nativeSelectionRevision = nativeSelectionRevision
        }

        func resolve(_ record: AgentRunRecord, thread: ChatThread, runtime: RuntimeCoordinator) throws -> Execution? {
            guard self.record === record, self.thread === thread, self.runtime === runtime, current(),
                  runtime.engine.loadedModel == loadedModel, runtime.engine.isModelLoaded == modelLoaded,
                  runtime.engine.modelLifecycleRevision == modelLifecycleRevision else { throw CancellationError() }
            return try bindResume(record, thread: thread, runtime: runtime) {
                guard $0 == self.grant else { throw CancellationError() }
            }
        }

        /// The only asynchronous model transition this ticket can accept is
        /// its own load from an empty engine to the exact frozen package.
        /// Saved graph, route and request ownership must still be unchanged.
        func finishOwnedModelLoad(_ model: DiscoveredModel, succeeded: Bool) throws {
            guard identityChecked, loadedModel == nil, !modelLoaded, current() else { throw CancellationError() }
            let actual = runtime.engine.loadedModel
            let revision = runtime.engine.modelLifecycleRevision
            if succeeded {
                guard actual == model, runtime.engine.isModelLoaded,
                      revision == modelLifecycleRevision &+ 1 else { throw CancellationError() }
            } else {
                guard actual == nil || actual == model,
                      runtime.engine.isModelLoaded == (actual != nil),
                      revision == modelLifecycleRevision &+ 1
                        || (revision == modelLifecycleRevision && actual == nil) else { throw CancellationError() }
            }
            loadedModel = actual; modelLoaded = runtime.engine.isModelLoaded; modelLifecycleRevision = revision
            _ = try resolve(record, thread: thread, runtime: runtime)
        }

        /// A load or later preparation await may be revoked after our recovery
        /// checkpoint was written. Only the latest attempt's unchanged saved
        /// graph may compensate that checkpoint, including after cancellation
        /// or an extra unload epoch. This never renews identity/model proof.
        func compensateRejectedModelLoad(_ compensation: () -> Void) -> Bool {
            guard identityChecked, compensationCurrent() else { return false }
            compensation()
            return true
        }

        /// Called synchronously only by the native validator that actually
        /// disarmed its own exact selection. A changed record, permission,
        /// route, package or externally replaced selection cannot advance.
        /// Only its synchronous permission refusal also owns the meter's zero.
        /// The native error still refuses Resume; this preserves its reason.
        func finishOwnedComputerTargetRevocation(resettingContextUsage: Bool, previousRevision: UUID) throws {
            guard identityChecked, nativeSelectionRevision == nil || nativeSelectionRevision == previousRevision,
                  currentAfterOwnedTargetRevocation(resettingContextUsage),
                  runtime.engine.loadedModel == loadedModel, runtime.engine.isModelLoaded == modelLoaded,
                  runtime.engine.modelLifecycleRevision == modelLifecycleRevision else { throw CancellationError() }
            let next = try Self.capture(record, thread: thread, runtime: runtime, persistence: persistence,
                applicationURL: applicationURL, isCurrent: baseCurrent, isCompensationCurrent: baseCompensationCurrent, proof: self)
            current = next.current; compensationCurrent = next.compensationCurrent
            currentAfterOwnedTargetRevocation = next.currentAfterOwnedTargetRevocation
            nativeSelectionRevision = next.nativeSelectionRevision
        }

        /// Only this checked synchronous phase may advance the snapshot. No
        /// await or unvalidated rebind can carry a stale signing result forward.
        func updating<Value>(_ change: () throws -> Value) throws -> Value {
            _ = try resolve(record, thread: thread, runtime: runtime)
            let value = try change()
            let next = try Self.capture(record, thread: thread, runtime: runtime, persistence: persistence,
                applicationURL: applicationURL, isCurrent: baseCurrent, isCompensationCurrent: baseCompensationCurrent, proof: self)
            current = next.current; compensationCurrent = next.compensationCurrent
            currentAfterOwnedTargetRevocation = next.currentAfterOwnedTargetRevocation
            nativeSelectionRevision = next.nativeSelectionRevision
            return value
        }

        /// Send is synchronous. A refused admission may have rolled back its
        /// own record/settings fields; retain that exact owned refusal phase
        /// for incomplete-checkpoint compensation. An admitted run consumes
        /// the ticket and has its separate supervisor ownership.
        func admitting(_ send: () -> Bool) throws -> Bool {
            _ = try resolve(record, thread: thread, runtime: runtime)
            let started = send()
            if !started {
                let next = try Self.capture(record, thread: thread, runtime: runtime, persistence: persistence,
                    applicationURL: applicationURL, isCurrent: baseCurrent, isCompensationCurrent: baseCompensationCurrent, proof: self)
                current = next.current; compensationCurrent = next.compensationCurrent
                currentAfterOwnedTargetRevocation = next.currentAfterOwnedTargetRevocation
                nativeSelectionRevision = next.nativeSelectionRevision
            }
            return started
        }

        fileprivate static func capture(_ record: AgentRunRecord, thread: ChatThread, runtime: RuntimeCoordinator,
                                        persistence: ChatPersistenceCoordinator, applicationURL: @escaping @MainActor (String) -> URL?,
                                        isCurrent: @escaping @MainActor () -> Bool,
                                        isCompensationCurrent: @escaping @MainActor () -> Bool,
                                        proof: PreparedResumeExecution? = nil) throws -> PreparedResumeExecution {
            guard isCurrent(), !Task.isCancelled else { throw CancellationError() }
            var grant: ScheduledComputerGrant?
            _ = try bindResume(record, thread: thread, runtime: runtime) { grant = $0 }
            let reference = try persistence.reference(to: thread, operation: "prepare saved task admission")
            let recordReference = reference.run(id: record.id)
            guard let context = thread.modelContext, record.modelContext === context, record.thread === thread,
                  !record.isDeleted, thread.runRecords.contains(where: { $0 === record }),
                  try recordReference.resolve() === record else { throw ChatPersistenceError.foreignModel }
            let turn = thread.queuedTurns.first { !$0.isDeleted && $0.admittedRunID == record.id && (try? occurrence(for: $0)) != nil }
            let run = try turn.flatMap { try occurrence(for: $0) }, task = run?.task, owner = task?.thread
            let ownerReference = try owner.map { try persistence.reference(to: $0, operation: "prepare saved task owner") }
            let snapshot = ScheduledResumeExecutionSnapshot(record)
            let settings = ChatSettingsSnapshot(thread), descriptor = thread.runtimeDescriptor
            let choice = thread.modelChoiceData, bookmark = thread.projectBookmarkData
            let queued = turn.map { ScheduledQueueExecutionSnapshot(turn: $0, run: run, task: task, owner: owner, chat: thread) }
            let permission = runtime.computerApps.permissionState
            let chatAccess = runtime.chatAccess
            let ordinaryAccess = runtime.computerApps.access(for: descriptor)
            let target = runtime.computerUse.target(for: descriptor)
            let selectionRevision = target.map { _ in runtime.computerUse.resumeSelectionRevision }
            let targetPermission = runtime.computerUse.permissionState
            let archived = thread.isArchived, temporary = thread.isTemporary
            let running = try grant.map { try ScheduledAppRunningSnapshot.capture(bundleIdentifier: $0.bundleIdentifier) }
            // With no live guest, the preferred registered copy is the strict
            // worker's selection boundary. Freeze its canonical location too;
            // a path lookup does not perform code-signing work in this callback.
            let preferredCopy = grant.flatMap { grant in
                running?.isEmpty == true ? applicationURL(grant.bundleIdentifier)?.resolvingSymlinksInPath().standardizedFileURL.path : nil
            }
            if let proof {
                guard proof.identityChecked, proof.record === record, proof.thread === thread, proof.runtime === runtime,
                      proof.grant == grant, proof.permission == permission, proof.running == running,
                      proof.preferredCopy == preferredCopy,
                      proof.loadedModel == runtime.engine.loadedModel,
                      proof.modelLoaded == runtime.engine.isModelLoaded,
                      proof.modelLifecycleRevision == runtime.engine.modelLifecycleRevision else { throw CancellationError() }
            }
            let graphCurrent: @MainActor (Bool, Bool, Bool) -> Bool = { compensating, ownedTargetRevocation, ownedContextUsageReset in
                var expectedSettings = settings
                if ownedContextUsageReset { expectedSettings.contextTokens = 0 }
                guard (compensating ? isCompensationCurrent() : isCurrent()), compensating || !Task.isCancelled,
                      !thread.isDeleted, !record.isDeleted,
                      thread.modelContext === context, record.modelContext === context,
                      (try? reference.resolve()) === thread, (try? recordReference.resolve()) === record, record.thread === thread,
                      thread.runRecords.contains(where: { $0 === record }),
                      ScheduledResumeExecutionSnapshot(record) == snapshot,
                      ChatSettingsSnapshot(thread) == expectedSettings, thread.runtimeDescriptor == descriptor,
                      thread.modelChoiceData == choice, thread.projectBookmarkData == bookmark,
                      thread.isArchived == archived, thread.isTemporary == temporary,
                      runtime.chatAccess === chatAccess,
                      runtime.computerApps.permissionState == permission,
                      runtime.computerApps.access(for: descriptor) == ordinaryAccess,
                      (ownedTargetRevocation
                        ? runtime.computerUse.target(for: descriptor) == nil
                        : (runtime.computerUse.target(for: descriptor) == target
                            && (selectionRevision.map { runtime.computerUse.resumeSelectionRevision == $0 } ?? true))),
                      runtime.computerUse.permissionState == targetPermission else { return false }
                if let turn {
                    guard !turn.isDeleted, turn.modelContext === context, turn.thread === thread,
                          thread.queuedTurns.contains(where: { $0 === turn }), sameOccurrence(turn, expected: run),
                          run?.task === task, task?.thread === owner,
                          run.map({ occurrence in !occurrence.isDeleted && occurrence.modelContext === context
                              && task?.runs.contains(where: { $0 === occurrence }) == true }) ?? false,
                          task.map({ !$0.isDeleted && $0.modelContext === context && owner?.scheduledTasks.contains(where: { $0 === task }) == true }) ?? false,
                          ownerReference.map({ (try? $0.resolve()) === owner }) ?? false,
                          ScheduledQueueExecutionSnapshot(turn: turn, run: run, task: task, owner: owner, chat: thread) == queued else { return false }
                }
                if let grant {
                    guard (try? ScheduledAppRunningSnapshot.capture(bundleIdentifier: grant.bundleIdentifier)) == running else { return false }
                    if running?.isEmpty == true,
                       applicationURL(grant.bundleIdentifier)?.resolvingSymlinksInPath().standardizedFileURL.path != preferredCopy { return false }
                }
                // Re-query associations, including a newly inserted occurrence
                // for an initially ordinary record. No signing in this callback.
                do { _ = try bindResume(record, thread: thread, runtime: runtime) {
                    guard $0 == grant else { throw CancellationError() }
                }; return true } catch { return false }
            }
            let ticket = PreparedResumeExecution(record: record, thread: thread, runtime: runtime,
                persistence: persistence, applicationURL: applicationURL, baseCurrent: isCurrent, baseCompensationCurrent: isCompensationCurrent,
                current: { graphCurrent(false, false, false) }, compensationCurrent: { graphCurrent(true, false, false) },
                currentAfterOwnedTargetRevocation: { graphCurrent(false, true, $0) },
                grant: grant, permission: permission, running: running, preferredCopy: preferredCopy,
                nativeSelectionRevision: selectionRevision)
            ticket.identityChecked = grant == nil || proof?.identityChecked == true
            return ticket
        }

        fileprivate func checkIdentity(using preparation: ScheduledComputerIdentityPreparation,
                                       query: @escaping @Sendable (ScheduledAppCodeIdentity) throws -> Void) async throws {
            _ = try resolve(record, thread: thread, runtime: runtime)
            if let identity = grant?.identity {
                do { try await preparation.run { try query(identity) } }
                catch {
                    guard current(), runtime.engine.loadedModel == loadedModel,
                          runtime.engine.isModelLoaded == modelLoaded,
                          runtime.engine.modelLifecycleRevision == modelLifecycleRevision else { throw CancellationError() }
                    throw error
                }
            }
            _ = try resolve(record, thread: thread, runtime: runtime)
            identityChecked = true
        }
    }

    @MainActor
    static func prepareResumeExecution(_ record: AgentRunRecord, thread: ChatThread, runtime: RuntimeCoordinator,
                                       persistence: ChatPersistenceCoordinator, preparation: ScheduledComputerIdentityPreparation,
                                       query: @escaping @Sendable (ScheduledAppCodeIdentity) throws -> Void,
                                       applicationURL: @escaping @MainActor (String) -> URL?,
                                       isCompensationCurrent: @escaping @MainActor () -> Bool = { false },
                                       isCurrent: @escaping @MainActor () -> Bool) async throws -> PreparedResumeExecution {
        let ticket = try PreparedResumeExecution.capture(record, thread: thread, runtime: runtime,
            persistence: persistence, applicationURL: applicationURL, isCurrent: isCurrent, isCompensationCurrent: isCompensationCurrent)
        try await ticket.checkIdentity(using: preparation, query: query)
        return ticket
    }

    struct PreparedExecutionClock {
        let occurrenceID: UUID
        let previousPrompt: String
        let date: Date
        let timeZone: String
        let prompt: String
    }
    @MainActor
    static func prepareExecutionClock(_ turn: QueuedTurn, now: Date = .now,
                                      calendar: Calendar = .autoupdatingCurrent) throws -> PreparedExecutionClock? {
        guard let run = try occurrence(for: turn), run.executionDate == nil else { return nil }
        guard run.status == .queued, turn.admittedRunID == nil else { throw ScheduledTaskError.invalidAccessConfiguration }
        let prompt = "Execution local date/time: \(ScheduledTaskDateText.machine(now, calendar: calendar)) (\(ScheduledTaskDateText.zone(calendar))). Interpret relative dates such as tomorrow from this frozen execution date.\n\n" + turn.prompt
        guard prompt.utf8.count <= ChatContentPolicy.maxUserPromptBytes else { throw ScheduledTaskError.emptyInstructions }
        return .init(occurrenceID: run.id, previousPrompt: turn.prompt, date: now, timeZone: calendar.timeZone.identifier, prompt: prompt)
    }
    @MainActor
    static func commitExecutionClock(_ clock: PreparedExecutionClock, turn: QueuedTurn,
                                     session: ChatPersistenceSession) throws {
        guard let run = try occurrence(for: turn), run.id == clock.occurrenceID,
              run.executionDate == nil, turn.prompt == clock.previousPrompt, turn.admittedRunID == nil else {
            throw ScheduledTaskError.invalidAccessConfiguration
        }
        try session.mutate([run, turn]) {
            run.executionDate = clock.date; run.executionTimeZone = clock.timeZone; turn.prompt = clock.prompt
        }
    }
    @MainActor
    static func restoreUnadmittedClock(_ clock: PreparedExecutionClock, turn: QueuedTurn,
                                       session: ChatPersistenceSession) throws {
        guard let run = try occurrence(for: turn), run.id == clock.occurrenceID,
              run.executionDate == clock.date, turn.prompt == clock.prompt else { return }
        try session.mutate([run, turn]) { run.executionDate = nil; run.executionTimeZone = nil; turn.prompt = clock.previousPrompt }
    }
    @MainActor
    static func freezeExecutionDate(_ turn: QueuedTurn, persistence: ChatPersistenceCoordinator, now: Date = .now,
                                    calendar: Calendar = .autoupdatingCurrent) throws -> String {
        guard let clock = try prepareExecutionClock(turn, now: now, calendar: calendar) else { return turn.prompt }
        let session = try persistence.session(for: turn.modelContext, operation: "freeze scheduled execution date")
        try commitExecutionClock(clock, turn: turn, session: session)
        do { try session.save(operation: "freeze scheduled execution date") }
        catch { try? restoreUnadmittedClock(clock, turn: turn, session: session); throw error }
        return clock.prompt
    }

    /// The settings the occurrence behind a chat's run was queued with; nil
    /// for a run no schedule started. A claimed queue row outlives its run,
    /// so a resumed run finds the same settings.
    @MainActor
    static func settings(forRun record: AgentRunRecord, in thread: ChatThread) -> ScheduledTaskRunSettings? {
        guard record.scheduledOccurrenceIDStorage != nil,
              let turn = thread.queuedTurns.first(where: { !$0.isDeleted && $0.admittedRunID == record.id }),
              let run = try? occurrence(for: turn) else { return nil }
        return try? ScheduledTaskRunSettings.decode(run.runSettingsData)
    }

    /// The title a chat takes when a scheduled request is its first message:
    /// its task's, never the request the scheduler wrote around the
    /// instructions. Nil for a request no schedule queued.
    @MainActor
    static func chatTitle(forQueued turn: QueuedTurn) -> String? {
        guard let task = (try? occurrence(for: turn))?.task else { return nil }
        return ScheduledTaskPromptPolicy.chatTitle(taskTitle: task.title, instructions: task.instructions)
    }

    @MainActor
    static func validateAccess(_ turn: QueuedTurn, runtime: RuntimeCoordinator) throws {
        _ = try resolveExecution(turn, runtime: runtime, strictCode: false)
    }

    @MainActor
    static func isScheduled(_ turn: QueuedTurn) -> Bool {
        let turnID = turn.id
        guard let context = turn.modelContext ?? turn.thread?.modelContext else { return false }
        let count = (try? context.fetchCount(
            FetchDescriptor<ScheduledTaskRun>(predicate: queuedTurnPredicate(turnID))
        )) ?? 0
        return count > 0
    }
}

/// Compare durable bytes as well as their decoded view. A replacement record,
/// raw status or checkpoint edit cannot inherit a pending identity result.
private struct ScheduledResumeExecutionSnapshot: Equatable {
    let ids: [UUID?]
    let strings: [String?]
    let dates: [Date?]
    let bytes: [Data?]
    let numbers: [Int]

    @MainActor init(_ record: AgentRunRecord) {
        ids = [record.id, record.scheduledTaskIDStorage, record.scheduledOccurrenceIDStorage, record.thread?.id]
        strings = [record.parentRunIdentifier, record.kind, record.goal, record.statusStorage,
                   record.lastError, record.modelIdentifier, record.modelSourcePath, record.modelDisplayName]
        dates = [record.createdAt, record.updatedAt, record.nextRetryAt]
        bytes = [record.runtimeStateData, record.generationMetricsData, record.comparisonStateData]
        numbers = [record.attemptNumber, record.maximumAttempts]
    }
}

/// The will-sleep flag is set synchronously before sleep, so a timer that is
/// resumed ahead of didWake delivery cannot launch an explicitly missed run.
private final class ScheduledTaskWakeObserver: @unchecked Sendable {
    private let center: NotificationCenter
    private var tokens: [NSObjectProtocol] = []
    private var clockTokens: [NSObjectProtocol] = []
    @MainActor init(onSleep: @escaping @MainActor @Sendable () -> Void, onWake: @escaping @MainActor @Sendable () -> Void,
                    onClockChange: @escaping @MainActor @Sendable () -> Void) {
        center = NSWorkspace.shared.notificationCenter
        tokens.append(center.addObserver(forName: NSWorkspace.willSleepNotification, object: nil, queue: .main) { _ in
            MainActor.assumeIsolated { onSleep() }
        })
        tokens.append(center.addObserver(forName: NSWorkspace.didWakeNotification, object: nil, queue: .main) { _ in
            MainActor.assumeIsolated { onWake() }
        })
        for name in [Notification.Name.NSSystemClockDidChange, NSLocale.currentLocaleDidChangeNotification,
                     Notification.Name.NSSystemTimeZoneDidChange] {
            clockTokens.append(NotificationCenter.default.addObserver(forName: name, object: nil, queue: .main) { _ in
                MainActor.assumeIsolated { onClockChange() }
            })
        }
    }
    deinit {
        for token in tokens { center.removeObserver(token) }
        for token in clockTokens { NotificationCenter.default.removeObserver(token) }
    }
}

/// MainActor value comparison only. The detached worker receives solely the
/// immutable code identity, never this snapshot or a persistent object.
private struct ScheduledOccurrenceSnapshot: Equatable {
    let taskID: UUID
    let ownerID: UUID
    let strings: [String?]
    let dates: [Date?]
    let bytes: [Data?]
    let ids: [UUID?]
    let requiresComputer: Bool
    let ownerSettings: ChatSettingsSnapshot
    let ownerRuntime: ChatRuntimeDescriptor
    private let runs: [Run]

    private struct Run: Equatable {
        let id: UUID
        let status: String
        let target: UUID?
        let turn: UUID?
        let agent: UUID?
    }

    @MainActor init(task: ScheduledTask, owner: ChatThread) {
        taskID = task.id
        ownerID = owner.id
        strings = [task.title, task.instructions, task.recurrenceStorage, task.destinationStorage,
                   task.stateStorage, task.originStorage, task.modelDisplayName, task.modeStorage,
                   task.missedRunPolicyStorage, task.requiredComputerBundleIdentifier,
                   owner.projectPath, owner.projectIdentifierStorage]
        dates = [task.createdAt, task.updatedAt, task.anchorDate, task.nextRunAt, task.lastRunAt]
        bytes = [task.modelChoiceData, task.reviewedContractData, task.accessConfigurationData,
                 task.computerGrantData, owner.modelChoiceData, owner.projectBookmarkData, task.runSettingsData]
        ids = [task.creationCallID]
        requiresComputer = task.requiresComputer
        ownerSettings = ChatSettingsSnapshot(owner)
        ownerRuntime = owner.runtimeDescriptor
        runs = task.runs.filter { !$0.isDeleted }.map {
            Run(id: $0.id, status: $0.statusStorage, target: $0.targetThreadID,
                turn: $0.queuedTurnID, agent: $0.agentRunID)
        }.sorted { $0.id.uuidString < $1.id.uuidString }
    }
}

/// Failed lookups are frozen too, without moving a later admission error ahead
/// of an existing missing-grant/identity skip. They grant no model authority.
enum ScheduledPreparationBinding<Value: Equatable>: Equatable {
    case value(Value)
    case failure(String)

    init(_ resolve: () throws -> Value) {
        do { self = .value(try resolve()) }
        catch { self = .failure(String(reflecting: type(of: error)) + ":" + String(reflecting: error)) }
    }
}

/// Exact saved input and occurrence fields, independent of the later execution
/// clock transaction. Never sent to a detached task.
private struct ScheduledQueueExecutionSnapshot: Equatable {
    let ids: [UUID?]
    let strings: [String?]
    let dates: [Date?]
    let bytes: [Data?]
    let media: [[String]]
    let flags: [Bool]
    let settings: ChatSettingsSnapshot
    let descriptor: ChatRuntimeDescriptor
    let task: ScheduledOccurrenceSnapshot?

    @MainActor init(turn: QueuedTurn, run: ScheduledTaskRun?, task: ScheduledTask?, owner: ChatThread?, chat: ChatThread) {
        ids = [turn.id, turn.thread?.id, turn.admittedRunID, turn.steeringRunID, turn.modelChoiceRevision,
               run?.id, run?.targetThreadID, run?.queuedTurnID, run?.agentRunID, run?.computerGrantRevision, task?.id, owner?.id]
        strings = [turn.prompt, turn.dispositionStorage, turn.modelIdentifier, run?.statusStorage, run?.detail,
                   run?.modeStorage, run?.requiredComputerBundleIdentifier, run?.executionTimeZone,
                   chat.projectPath, chat.projectIdentifierStorage]
        dates = [turn.createdAt, turn.scheduledFor, run?.scheduledFor, run?.createdAt, run?.updatedAt,
                 run?.finishedAt, run?.executionDate]
        bytes = [turn.reviewedTaskContractData, turn.attachmentReceiptData, run?.modelChoiceData, run?.reviewedTaskContractData,
                 run?.accessConfigurationData, chat.modelChoiceData, chat.projectBookmarkData, run?.runSettingsData]
        media = [turn.imagePaths, turn.videoPaths, turn.documentPaths]
        flags = [turn.isBeingEdited, run?.requiresComputer ?? false, chat.isArchived, chat.isTemporary]
        settings = ChatSettingsSnapshot(chat); descriptor = chat.runtimeDescriptor
        self.task = task.flatMap { task in owner.map { ScheduledOccurrenceSnapshot(task: task, owner: $0) } }
    }
}
