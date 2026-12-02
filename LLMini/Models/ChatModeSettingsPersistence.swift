import Foundation

enum ProjectAccessMode: String, CaseIterable, Identifiable, Sendable {
    case chatOnly, askBeforeChanges, allowFileEdits, allowCommands

    var id: String { rawValue }
    var title: String {
        switch self {
        case .chatOnly: String(localized: "Chat only")
        case .askBeforeChanges: String(localized: "Ask")
        // The mode's name; sentences that describe it ("works freely in …") keep their words.
        case .allowFileEdits: String(localized: "Project folder")
        case .allowCommands: String(localized: "Full access")
        }
    }
    var detail: String {
        switch self {
        case .chatOnly: String(localized: "Answer without tools or automatic folder context. Disconnect any allowed app.")
        case .askBeforeChanges: String(localized: "Read project files. Ask before edits and commands.")
        case .allowFileEdits: String(localized: "Project files and confined commands run freely. Other commands ask.")
            + " " + Self.protectedPathsNote
        case .allowCommands: String(localized: "No prompts for file changes or commands. Commands can change files anywhere on this Mac.")
            + " " + Self.protectedPathsNote + " " + String(localized: "Scheduling a task always asks.")
        }
    }
    /// The two modes that write project files without asking still ask here.
    static var protectedPathsNote: String {
        String(localized: "File tools always ask before changing Git data, hook scripts, or the instruction and skill files LLMmini loads.")
    }
    var symbol: String {
        switch self {
        case .chatOnly: "bubble.left"
        case .askBeforeChanges: "checkmark.shield"
        case .allowFileEdits: "doc.badge.gearshape"
        case .allowCommands: "terminal"
        }
    }
    var isElevated: Bool { self == .allowFileEdits || self == .allowCommands }
}

enum CommandHandlingChoice: String, CaseIterable, Identifiable, Sendable {
    case project, ask, none
    var id: String { rawValue }
    var title: String {
        switch self {
        case .project: String(localized: "Work freely in the project folder")
        case .ask: String(localized: "Ask every time")
        case .none: String(localized: "No commands")
        }
    }
}

enum CommandHandlingPolicy {
    static let refusalInstruction = "Commands are turned off for this chat. Continue with file tools."
    static var refusalMessage: String { String(localized: "Commands are turned off for this chat. Continue with file tools.") }
    static func noticeKey(_ mode: WorkspaceAccessMode, commandsDisabled: Bool) -> String {
        mode.rawValue + (commandsDisabled ? "|commands-disabled" : "")
    }
    static func permissionInstruction(_ mode: WorkspaceAccessMode, commandsDisabled: Bool) -> String {
        mode.agentPermissionInstruction + (commandsDisabled ? "\n" + refusalInstruction : "")
    }
    @MainActor static func wasChosen(in thread: ChatThread) -> Bool {
        // Old saved permissions remain explicit choices. New chats carry a
        // false marker even though their initial file-access backing is Ask.
        thread.commandHandlingChosenStorage
            ?? (thread.projectAccessModeStorage != nil || thread.workspaceAccessModeStorage != nil)
    }
    static func offersChoice(chosen: Bool, attached: Bool, child: Bool, scheduled: Bool, computerOrCouncil: Bool) -> Bool {
        !chosen && attached && !child && !scheduled && !computerOrCouncil
    }
    @MainActor static func apply(_ choice: CommandHandlingChoice, to thread: ChatThread) {
        if choice != .none {
            ProjectAccessPolicy.apply(choice == .project ? .allowFileEdits : .askBeforeChanges, to: thread)
        }
        thread.commandsDisabledStorage = choice == .none
        thread.commandHandlingChosenStorage = true
    }
}

@MainActor
enum ProjectAccessPolicy {
    static func intent(for thread: ChatThread) -> ProjectAccessMode {
        if let raw = thread.projectAccessModeStorage,
           let mode = ProjectAccessMode(rawValue: raw) { return mode }
        // Reading old flags is not a migration or a grant. Preserve every
        // legacy permission until the owner explicitly changes the control.
        guard thread.agentMode else { return .chatOnly }
        switch thread.workspaceAccessMode {
        case .askEveryTime, .trustReads: return .askBeforeChanges
        case .fullAccessInFolder: return .allowFileEdits
        case .fullAccessAndCommands: return .allowCommands
        }
    }

    static func selection(for thread: ChatThread, path: String, switchingFromApp: Bool = false,
                          supportsAgent: Bool = true, modelUse: ChatModelChoice.Use = .single) -> (ProjectAccessMode, WorkspaceAccessMode) {
        let mode: ProjectAccessMode
        if !supportsAgent || modelUse != .single {
            mode = .chatOnly
        } else if switchingFromApp {
            mode = .askBeforeChanges
        } else if thread.projectAccessModeStorage == ProjectAccessMode.chatOnly.rawValue {
            mode = .chatOnly
        } else if thread.projectPath == path, thread.agentMode || thread.projectAccessModeStorage != nil {
            let previous = intent(for: thread)
            // Selecting a path is a fresh authorization. Even the same path
            // may now name a replacement directory with a different identity.
            mode = previous.isElevated ? .askBeforeChanges : previous
        } else {
            // Elevated authority belongs to its previous folder.
            mode = .askBeforeChanges
        }
        return (mode, workspaceMode(for: mode, preservingStrictReadsOn: thread))
    }

    static func workspaceMode(for mode: ProjectAccessMode, preservingStrictReadsOn thread: ChatThread) -> WorkspaceAccessMode {
        switch mode {
        case .chatOnly, .askBeforeChanges:
            let hasUnrecognizedBacking = thread.workspaceAccessModeStorage.map {
                WorkspaceAccessMode(rawValue: $0) == nil
            } ?? false
            let preservesStrict = thread.workspaceAccessModeStorage == WorkspaceAccessMode.askEveryTime.rawValue
                || (thread.projectPath != nil && thread.workspaceAccessMode == .askEveryTime)
                || hasUnrecognizedBacking
            return preservesStrict ? .askEveryTime : .trustReads
        case .allowFileEdits: return .fullAccessInFolder
        case .allowCommands: return .fullAccessAndCommands
        }
    }

    static func apply(_ mode: ProjectAccessMode, to thread: ChatThread) {
        let workspaceMode = workspaceMode(for: mode, preservingStrictReadsOn: thread)
        thread.projectAccessModeStorage = mode.rawValue
        let usesProject = mode != .chatOnly && ProjectFolderSelection.validatedPath(thread.projectPath) != nil
        thread.agentMode = usesProject
        if usesProject { AgentSamplingDefaults.applyIfNeeded(to: thread) }
        thread.projectContextEnabled = usesProject
        thread.workspaceAccessMode = workspaceMode
    }
}

private struct ProjectAccessSaveError: LocalizedError {
    let detail: String
    var errorDescription: String? { detail }
}

/// Composer mode edits save before acknowledging the change or discarding the
/// current model context. Runtime-only permission revocation is forward-only.
@MainActor
enum ChatModeSettingsPersistence {
    static func setPrimaryMode(
        agent: Bool, for thread: ChatThread, store: ChatStore, allowsLongTask: Bool = true,
        defaultThinkingOff: Bool = false,
        model: DiscoveredModel? = nil,
        coordinator: ComputerAppCoordinator, invalidateSession: () -> Void
    ) throws {
        // Mode selection can precede folder selection; submission still requires a validated project.
        try changingProjectAccess(for: thread, store: store, coordinator: coordinator,
                                  invalidateSession: invalidateSession) {
            try store.updateChatSettings(thread, operation: "save primary work mode") {
                // Entering Agent never restores a previously elevated grant.
                ProjectAccessPolicy.apply(agent ? .askBeforeChanges : .chatOnly, to: $0)
                $0.agentMode = agent
                if agent { AgentSamplingDefaults.applyIfNeeded(to: $0, model: model) }
                if !allowsLongTask { $0.automaticLongTaskContinuation = false }
                $0.councilEnabled = false
                $0.comparisonEnabledStorage = false
                $0.contextTokens = 0
            }
        }
    }

    static func setCommandsDisabled(_ disabled: Bool, for thread: ChatThread, store: ChatStore) throws {
        try store.updateChatSettings(thread, operation: "save command handling") {
            $0.commandsDisabledStorage = disabled
            $0.commandHandlingChosenStorage = true
        }
    }

    static func setProjectAccess(
        _ mode: ProjectAccessMode, for thread: ChatThread, store: ChatStore,
        coordinator: ComputerAppCoordinator, duringRun: Bool = false, invalidateSession: () -> Void
    ) throws {
        if duringRun {
            guard mode != .chatOnly, thread.agentMode, coordinator.access(for: thread.runtimeDescriptor) == nil else {
                throw ProjectAccessSaveError(detail: String(localized: "Stop the task to change this."))
            }
            try store.updateChatSettings(thread, operation: "save project access") {
                $0.commandHandlingChosenStorage = true
                if mode == .allowCommands { $0.commandsDisabledStorage = false }
                $0.projectAccessModeStorage = mode.rawValue
                $0.workspaceAccessMode = ProjectAccessPolicy.workspaceMode(for: mode, preservingStrictReadsOn: $0)
            }
            return
        }
        try changingProjectAccess(for: thread, store: store, coordinator: coordinator,
                                  invalidateSession: invalidateSession) {
            try store.updateChatSettings(thread, operation: "save project access") {
                ProjectAccessPolicy.apply(mode, to: $0)
                $0.commandHandlingChosenStorage = true
                if mode == .allowCommands { $0.commandsDisabledStorage = false }
                $0.contextTokens = 0
            }
        }
    }

    /// The menu explicitly disconnects Computer before selecting project/chat
    /// access. A failed setting save cannot recreate a revoked app grant.
    static func changingProjectAccess(
        for thread: ChatThread, store: ChatStore, coordinator: ComputerAppCoordinator,
        invalidateSession: () -> Void, change: () throws -> Void
    ) throws {
        let revoked = coordinator.access(for: thread.runtimeDescriptor) != nil
        if revoked {
            try coordinator.revoke(for: thread.runtimeDescriptor)
            invalidateSession()
        }
        do {
            try change()
            if !revoked { invalidateSession() }
        } catch {
            guard revoked else { throw error }
            let first = error.localizedDescription
            do {
                try store.resetContextUsage(thread, operation: "save context after project access revocation")
            } catch {
                throw ProjectAccessSaveError(detail: "App access is off. \(first) The context reset could not be saved: \(error.localizedDescription)")
            }
            throw ProjectAccessSaveError(detail: "App access is off. \(first)")
        }
    }

    static func save(
        _ thread: ChatThread,
        store: ChatStore,
        operation: String,
        invalidateSession: () -> Void,
        change: (ChatThread) -> Void
    ) throws {
        // The composer adopts the model's automatic settings again whenever its
        // controls become available, after every reply. An edit that leaves
        // every setting as it was changes nothing the model reads: the live
        // cache and its measured count stay.
        let before = ChatSettingsSnapshot(thread)
        var changed = false
        try store.updateChatSettings(thread, operation: operation) {
            change($0)
            changed = ChatSettingsSnapshot($0) != before
            if changed { $0.contextTokens = 0 }
        }
        if changed { invalidateSession() }
    }

    static func allowApplication(
        _ app: ComputerAppChoice,
        for thread: ChatThread,
        store: ChatStore,
        coordinator: ComputerAppCoordinator,
        invalidateSession: () -> Void
    ) throws {
        try coordinator.allow(app, for: thread.runtimeDescriptor) {
            try store.updateChatSettings(thread, operation: "save Computer application mode") {
                $0.councilEnabled = false
                $0.comparisonEnabledStorage = false
                $0.agentMode = false
                $0.projectContextEnabled = false
                $0.projectAccessModeStorage = ProjectAccessMode.chatOnly.rawValue
                $0.contextTokens = 0
            }
        }
        invalidateSession()
    }

    static func revokeApplication(
        for thread: ChatThread,
        store: ChatStore,
        coordinator: ComputerAppCoordinator,
        invalidateSession: () -> Void
    ) throws {
        try coordinator.revoke(for: thread.runtimeDescriptor)
        invalidateSession()
        // Saving cannot recreate the discarded grant or KV cache. Keep the
        // accurate zero live even if the user must retry this meter save.
        try store.resetContextUsage(thread, operation: "save context after turning off app access")
    }
}
