import Foundation
import SwiftData

/// How often a scheduled task repeats. Raw values are stored and are the exact
/// `repeat` values of the agent tool, so they must never be renamed.
enum ScheduledTaskRecurrence: String, Codable, CaseIterable, Identifiable, Sendable {
    case once
    case hourly
    case daily
    case weekdays
    case weekly

    var id: String { rawValue }

    var title: String {
        switch self {
        case .once: "Once"
        case .hourly: "Every hour"
        case .daily: "Every day"
        case .weekdays: "Every weekday"
        case .weekly: "Every week"
        }
    }
}

/// Where each occurrence runs. Raw values are the agent tool's `run_in` values.
enum ScheduledTaskDestination: String, Codable, CaseIterable, Identifiable, Sendable {
    case thisChat = "this_chat"
    case newChat = "new_chat"

    var id: String { rawValue }

    var title: String {
        switch self {
        case .thisChat: "This chat"
        case .newChat: "New chat each time"
        }
    }
}

enum ScheduledTaskMode: String, Codable, CaseIterable, Identifiable, Sendable {
    /// The composer's six modes, under the composer's own raw names.
    case chat, agent, computer, council, comparison, documents
    var id: String { rawValue }
    var title: String {
        switch self {
        case .chat: String(localized: "Chat")
        case .agent: String(localized: "Agent")
        case .computer: String(localized: "Computer")
        case .council: String(localized: "Council")
        case .comparison: String(localized: "Compare")
        case .documents: String(localized: "Documents")
        }
    }
}
enum ScheduledTaskMissedPolicy: String, Codable, CaseIterable, Identifiable, Sendable {
    case runWhenOpen, skip
    var id: String { rawValue }
    var title: String {
        switch self {
        case .runWhenOpen: String(localized: "Run when LLMmini opens")
        case .skip: String(localized: "Skip missed run")
        }
    }
}

enum ScheduledTaskOrigin: String, Codable, Sendable {
    case user
    case agent
}

enum ScheduledTaskState: String, Codable, Sendable {
    /// Waiting for `nextRunAt`.
    case active
    /// Keeps its next time but never starts until resumed.
    case paused
    /// A one-time task whose occurrence was handed to a chat.
    case finished
    /// A one-time task whose time passed while LLMmini could not start it.
    case missed

    var title: String {
        switch self {
        case .active: "Scheduled"
        case .paused: "Paused"
        case .finished: "Done"
        case .missed: "Missed"
        }
    }
}

enum ScheduledTaskRunStatus: String, Codable, Sendable {
    case queued
    case running
    case waitingForApproval
    case paused
    case completed
    case incomplete
    case failed
    case cancelled
    case skipped
    case missed

    var isTerminal: Bool {
        switch self {
        case .queued, .running, .waitingForApproval, .paused: false
        case .completed, .incomplete, .failed, .cancelled, .skipped, .missed: true
        }
    }

    /// Starting or using the model. A paused run keeps its chat's task but
    /// no longer holds the model.
    var isInProgress: Bool {
        self == .queued || self == .running || self == .waitingForApproval
    }

    var title: String {
        switch self {
        case .queued: "Waiting to start"
        case .running: "Running"
        case .waitingForApproval: "Waiting for approval"
        case .paused: "Paused in its chat"
        case .completed: "Completed"
        case .incomplete: "Incomplete"
        case .failed: "Failed"
        case .cancelled: "Cancelled"
        case .skipped: "Skipped"
        case .missed: "Missed"
        }
    }
}

/// A request the agent or the user asked LLMmini to send later. The owning
/// task stores its explicitly selected folder and access mode. An optional
/// explicit model choice belongs to this task, independently of that chat.
@Model
final class ScheduledTask {
    var id: UUID = UUID()
    var title: String = ""
    var instructions: String = ""
    var createdAt: Date = Date()
    var updatedAt: Date = Date()
    /// The first requested occurrence. Repeats keep its wall-clock minute,
    /// hour and weekday in the current calendar.
    var anchorDate: Date = Date()
    var nextRunAt: Date?
    var lastRunAt: Date?
    var recurrenceStorage: String = ScheduledTaskRecurrence.once.rawValue
    var destinationStorage: String = ScheduledTaskDestination.thisChat.rawValue
    var stateStorage: String = ScheduledTaskState.active.rawValue
    var originStorage: String = ScheduledTaskOrigin.user.rawValue
    /// The agent tool call that created the task. Replaying that call returns
    /// this task instead of scheduling a duplicate.
    var creationCallID: UUID?
    /// Nil follows the owning chat's model. An explicit choice never falls
    /// back to another package when the selected model becomes unavailable.
    var modelChoiceData: Data?
    var modelDisplayName: String?
    /// Nil is a legacy or ordinary schedule. An envelope binds reviewed requirements to instructions.
    var reviewedContractData: Data?
    var accessConfigurationData: Data?
    var modeStorage: String?
    var missedRunPolicyStorage: String?
    var computerGrantData: Data?
    /// Thinking, its limit, the context cap and the mode's own configuration
    /// (`ScheduledTaskRunSettings`). Nil in a task saved before these existed.
    var runSettingsData: Data?
    /// Requirements only: neither a grant nor a capability to recreate one.
    var requiresComputer: Bool = false
    var requiredComputerBundleIdentifier: String?
    /// The chat that owns the task. Deleting that chat deletes its tasks.
    var thread: ChatThread?

    @Relationship(deleteRule: .cascade, inverse: \ScheduledTaskRun.task)
    var runs: [ScheduledTaskRun] = []

    init(
        title: String,
        instructions: String,
        firstRunAt: Date,
        recurrence: ScheduledTaskRecurrence,
        destination: ScheduledTaskDestination,
        origin: ScheduledTaskOrigin,
        creationCallID: UUID? = nil,
        modelChoiceData: Data? = nil,
        modelDisplayName: String? = nil,
        reviewedContractData: Data? = nil,
        accessConfigurationData: Data? = nil,
        requiresComputer: Bool = false,
        requiredComputerBundleIdentifier: String? = nil,
        mode: ScheduledTaskMode? = nil,
        missedPolicy: ScheduledTaskMissedPolicy? = nil,
        runSettingsData: Data? = nil,
        createdAt: Date = .now
    ) {
        self.title = title
        self.instructions = instructions
        self.createdAt = createdAt
        self.updatedAt = createdAt
        self.anchorDate = firstRunAt
        self.nextRunAt = firstRunAt
        self.recurrenceStorage = recurrence.rawValue
        self.destinationStorage = destination.rawValue
        self.stateStorage = ScheduledTaskState.active.rawValue
        self.originStorage = origin.rawValue
        self.creationCallID = creationCallID
        self.modelChoiceData = modelChoiceData
        self.modelDisplayName = modelDisplayName
        self.reviewedContractData = reviewedContractData
        self.accessConfigurationData = accessConfigurationData
        self.requiresComputer = requiresComputer
        self.requiredComputerBundleIdentifier = requiredComputerBundleIdentifier
        self.modeStorage = mode?.rawValue
        self.missedRunPolicyStorage = missedPolicy?.rawValue
        self.runSettingsData = runSettingsData
    }

    func executionMode() throws -> ScheduledTaskMode {
        if let modeStorage {
            guard let value = ScheduledTaskMode(rawValue: modeStorage) else { throw ScheduledTaskError.invalidAccessConfiguration }
            return value
        }
        // Legacy stored selections only; instruction text and RAM grants never select a mode.
        return requiresComputer ? .computer : ((try ScheduledTaskAccessConfiguration.decode(accessConfigurationData))?.agentEnabled ?? thread?.agentMode ?? false) ? .agent : .chat
    }
    func missedPolicy() throws -> ScheduledTaskMissedPolicy {
        guard let raw = missedRunPolicyStorage else { return .runWhenOpen }
        guard let value = ScheduledTaskMissedPolicy(rawValue: raw) else { throw ScheduledTaskError.invalidAccessConfiguration }
        return value
    }

    var recurrence: ScheduledTaskRecurrence {
        get { ScheduledTaskRecurrence(rawValue: recurrenceStorage) ?? .once }
        set { recurrenceStorage = newValue.rawValue }
    }

    var destination: ScheduledTaskDestination {
        get { ScheduledTaskDestination(rawValue: destinationStorage) ?? .thisChat }
        set { destinationStorage = newValue.rawValue }
    }

    var state: ScheduledTaskState {
        // An unknown stored value never starts work on its own.
        get { ScheduledTaskState(rawValue: stateStorage) ?? .paused }
        set { stateStorage = newValue.rawValue }
    }

    var origin: ScheduledTaskOrigin {
        get { ScheduledTaskOrigin(rawValue: originStorage) ?? .user }
        set { originStorage = newValue.rawValue }
    }

    /// The identifier shown to the user and accepted by the agent tools.
    var shortIdentifier: String {
        String(id.uuidString.lowercased().prefix(8))
    }

    /// Newest occurrence first.
    var sortedRuns: [ScheduledTaskRun] {
        runs.filter { !$0.isDeleted }.sorted {
            if $0.scheduledFor != $1.scheduledFor { return $0.scheduledFor > $1.scheduledFor }
            return $0.createdAt > $1.createdAt
        }
    }

    var latestRun: ScheduledTaskRun? { sortedRuns.first }

    var inProgressRun: ScheduledTaskRun? {
        sortedRuns.first { $0.status.isInProgress }
    }

    var receipt: ScheduledTaskReceipt {
        let latest = latestRun
        return ScheduledTaskReceipt(
            id: id,
            title: title,
            nextRunAt: nextRunAt,
            recurrence: recurrence,
            destination: destination,
            state: state,
            lastRun: latest?.status,
            lastRunAt: latest?.scheduledFor
        )
    }
}

/// One occurrence of a scheduled task and what became of it.
@Model
final class ScheduledTaskRun {
    var id: UUID = UUID()
    /// The planned time of the occurrence, or the moment of Run now.
    var scheduledFor: Date = Date()
    var createdAt: Date = Date()
    var updatedAt: Date = Date()
    var finishedAt: Date?
    var statusStorage: String = ScheduledTaskRunStatus.queued.rawValue
    var detail: String?
    /// Value identities only: the chat, its queued request and the admitted
    /// run can each be deleted independently of this history row.
    var targetThreadID: UUID?
    var queuedTurnID: UUID?
    var agentRunID: UUID?
    /// Frozen when this occurrence is queued; later changes to its task or
    /// owning chat cannot choose a different model for the pending request.
    var modelChoiceData: Data?
    /// Exact typed requirements handed to this occurrence's queued request.
    var reviewedTaskContractData: Data?
    var accessConfigurationData: Data?
    /// The task's settings as they were when this occurrence was queued.
    var runSettingsData: Data?
    var modeStorage: String?
    var computerGrantRevision: UUID?
    var executionDate: Date?
    var executionTimeZone: String?
    var requiresComputer: Bool = false
    var requiredComputerBundleIdentifier: String?
    var task: ScheduledTask?

    init(
        scheduledFor: Date,
        status: ScheduledTaskRunStatus,
        detail: String? = nil,
        targetThreadID: UUID? = nil,
        queuedTurnID: UUID? = nil,
        modelChoiceData: Data? = nil,
        reviewedTaskContractData: Data? = nil,
        createdAt: Date = .now
    ) {
        self.scheduledFor = scheduledFor
        self.createdAt = createdAt
        self.updatedAt = createdAt
        self.statusStorage = status.rawValue
        self.detail = detail
        self.targetThreadID = targetThreadID
        self.queuedTurnID = queuedTurnID
        self.modelChoiceData = modelChoiceData
        self.reviewedTaskContractData = reviewedTaskContractData
        if status.isTerminal { finishedAt = createdAt }
    }

    func executionMode() throws -> ScheduledTaskMode {
        if let modeStorage {
            guard let value = ScheduledTaskMode(rawValue: modeStorage) else { throw ScheduledTaskError.invalidAccessConfiguration }
            return value
        }
        return requiresComputer ? .computer : ((try ScheduledTaskAccessConfiguration.decode(accessConfigurationData))?.agentEnabled ?? task?.thread?.agentMode ?? false) ? .agent : .chat
    }
    var status: ScheduledTaskRunStatus {
        get { ScheduledTaskRunStatus(rawValue: statusStorage) ?? .failed }
        set { statusStorage = newValue.rawValue }
    }
}

/// A value copy that crosses into the agent's tool results.
struct ScheduledTaskReceipt: Equatable, Sendable {
    let id: UUID
    let title: String
    let nextRunAt: Date?
    let recurrence: ScheduledTaskRecurrence
    let destination: ScheduledTaskDestination
    let state: ScheduledTaskState
    let lastRun: ScheduledTaskRunStatus?
    let lastRunAt: Date?

    var shortIdentifier: String {
        String(id.uuidString.lowercased().prefix(8))
    }
}

/// Explicit schedule-owned folder/access settings. The bookmark is ordinary
/// workspace authority; this value contains no Computer grant or revision.
struct ScheduledTaskAccessConfiguration: Codable, Equatable, Sendable {
    var version = 1
    let projectPath: String?
    let bookmark: Data?
    let device: Int64?
    let inode: UInt64?
    let birthSeconds: Int64?
    let birthNanoseconds: Int64?
    let projectAccess: String
    let workspaceAccess: WorkspaceAccessMode
    let agentEnabled: Bool
    let contextEnabled: Bool

    @MainActor
    static func capture(_ thread: ChatThread) throws -> Self {
        try make(url: thread.projectPath.map { URL(fileURLWithPath: $0, isDirectory: true) },
                 bookmark: thread.projectBookmarkData, mode: ProjectAccessPolicy.intent(for: thread),
                 workspaceAccess: thread.workspaceAccessMode, agent: thread.agentMode, context: thread.projectContextEnabled)
    }

    static func make(url: URL?, bookmark: Data? = nil, mode: ProjectAccessMode,
                     workspaceAccess: WorkspaceAccessMode, agent: Bool? = nil, context: Bool? = nil) throws -> Self {
        let root = try url.map { try WorkspaceRootValidator.validatedSelectedDirectory($0) }
        let data = try url.map { try bookmark ?? $0.bookmarkData(options: WorkspaceBookmarkPolicy.creationOptions,
                                                                includingResourceValuesForKeys: nil, relativeTo: nil) }
        return Self(projectPath: root?.url.path, bookmark: data, device: root?.device, inode: root?.inode,
                    birthSeconds: root?.birthSeconds, birthNanoseconds: root?.birthNanoseconds,
                    projectAccess: mode.rawValue, workspaceAccess: workspaceAccess,
                    agentEnabled: root != nil && (agent ?? (mode != .chatOnly)),
                    contextEnabled: root != nil && (context ?? (mode != .chatOnly)))
    }

    static func decode(_ data: Data?) throws -> Self? {
        guard let data else { return nil }
        guard data.count <= 128 * 1_024,
              let value = try? JSONDecoder().decode(Self.self, from: data), value.version == 1,
              ProjectAccessMode(rawValue: value.projectAccess) != nil,
              (value.projectPath == nil) == (value.bookmark == nil),
              value.projectPath != nil || (!value.agentEnabled && !value.contextEnabled) else {
            throw ScheduledTaskError.invalidAccessConfiguration
        }
        return value
    }

    func resolveRoot() throws -> (ValidatedWorkspaceRoot, URL)? {
        guard let projectPath else { return nil }
        guard let bookmark else { throw ScheduledTaskError.invalidAccessConfiguration }
        var stale = false
        let url = try URL(resolvingBookmarkData: bookmark, options: WorkspaceBookmarkPolicy.resolutionOptions,
                          relativeTo: nil, bookmarkDataIsStale: &stale)
        let opened = url.llminiBeginWorkspaceAccess()
        defer { if opened { url.llminiEndWorkspaceAccess() } }
        let root = try WorkspaceRootValidator.validatedDirectory(url)
        guard root.url.path == projectPath, root.device == device, root.inode == inode,
              root.birthSeconds == birthSeconds, root.birthNanoseconds == birthNanoseconds else {
            throw ScheduledTaskError.invalidAccessConfiguration
        }
        return (root, url)
    }

    @MainActor
    func matches(_ thread: ChatThread) -> Bool {
        thread.projectPath == projectPath && thread.agentMode == agentEnabled
            && thread.projectContextEnabled == contextEnabled
            && ProjectAccessPolicy.intent(for: thread).rawValue == projectAccess
            && thread.workspaceAccessMode == workspaceAccess
    }

    /// What a task the model scheduled may use in `chat` now: never more than
    /// the chat has. Each mode is the lower of the saved one and the chat's
    /// current one; a saved folder the chat no longer has, or a chat lowered
    /// to Chat only, refuses the folder run instead of granting it again.
    @MainActor
    func ceiling(in chat: ChatThread) throws -> Self {
        guard let projectPath else { return self }
        guard chat.projectPath == projectPath,
              let saved = ProjectAccessMode(rawValue: projectAccess) else {
            throw ScheduledTaskError.scheduledAccessLowered
        }
        func rank<Mode: CaseIterable & Equatable>(_ mode: Mode) -> Int {
            Array(Mode.allCases).firstIndex(of: mode) ?? 0
        }
        let current = ProjectAccessPolicy.intent(for: chat)
        let project = rank(current) < rank(saved) ? current : saved
        let workspace = rank(chat.workspaceAccessMode) < rank(workspaceAccess) ? chat.workspaceAccessMode : workspaceAccess
        if project == saved, workspace == workspaceAccess { return self }
        guard project != .chatOnly else { throw ScheduledTaskError.scheduledAccessLowered }
        return Self(version: version, projectPath: projectPath, bookmark: bookmark, device: device, inode: inode,
                    birthSeconds: birthSeconds, birthNanoseconds: birthNanoseconds,
                    projectAccess: project.rawValue, workspaceAccess: workspace,
                    agentEnabled: agentEnabled, contextEnabled: contextEnabled)
    }

    @MainActor
    func apply(to thread: ChatThread, store: ChatStore) throws {
        let root = try resolveRoot()
        if matches(thread) { return }
        if let resolved = root {
            let (root, url) = resolved
            try store.authorizeProjectRoot(root, for: thread,
                projectAccessMode: ProjectAccessMode(rawValue: projectAccess), workspaceAccessMode: workspaceAccess,
                accessURL: url)
        } else {
            try store.updateProjectPath(nil, for: thread)
        }
        try store.updateChatSettings(thread, operation: "apply scheduled access") {
            $0.projectAccessModeStorage = projectAccess
            $0.workspaceAccessMode = workspaceAccess
            $0.agentMode = agentEnabled
            $0.projectContextEnabled = contextEnabled
            $0.contextTokens = 0
        }
    }
}

/// Reads what a schedule-started run was refused from the chat that owns it;
/// the service side only recognises the declined results it is given.
extension UnattendedApprovalDecline {
    /// What the run `runID` was refused without a question, read from its
    /// own transcript cards, in a fixed order.
    @MainActor
    static func kinds(in chat: ChatThread, runID: UUID?) -> [UnattendedApprovalDecline] {
        kinds(declinedResults: declinedResults(in: chat, runID: runID))
    }

    /// The same as one text for the user; nil when the run was refused nothing.
    @MainActor
    static func note(in chat: ChatThread, runID: UUID?) -> String? {
        note(declinedResults: declinedResults(in: chat, runID: runID))
    }

    @MainActor
    private static func declinedResults(in chat: ChatThread, runID: UUID?) -> [String] {
        guard let identifier = runID?.uuidString.lowercased() else { return [] }
        return chat.messages.filter { message in
            message.role == "tool"
                && message.toolOutcomeKindStorage == AgentRuntime.ToolOutcomeKind.declined.rawValue
                && (message.toolTaskIdentifier == identifier || message.toolRunIdentifier == identifier)
        }.map(\.content)
    }
}
