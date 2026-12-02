import Foundation

/// How much of the agent's work runs without asking.
///
/// A mode only removes *questions*. File tools stay workspace-bound through
/// `WorkspacePathPolicy`. A launched program is this Mac user: there is no App
/// Sandbox confinement, and a project executable can read host files. Approving
/// a file operation has never approved running a program.
enum WorkspaceAccessMode: String, Codable, CaseIterable, Hashable, Sendable {
    /// Today's behaviour, and the default for every project.
    case askEveryTime
    /// Reading the folder stops asking; changing it does not.
    case trustReads
    /// Reading and writing inside the folder stop asking; running programs does not.
    case fullAccessInFolder
    /// Dangerous unattended host-level execution. File tools stay
    /// workspace-bound, but project commands, Git mutations and the allowlisted
    /// shell run without asking, with the same host authority as LLMmini.
    ///
    /// Supports unattended project commands without waiting at an approval
    /// dialog. Computer Use, MCP launches and scheduling still ask every time.
    case fullAccessAndCommands

    var agentPermissionInstruction: String {
        switch self {
        case .askEveryTime, .trustReads:
            "Each file change and command requires approval. A denial grants no permission."
        case .fullAccessInFolder:
            "Workspace file changes and commands proven and enforced to stay in the workspace run without asking. Other commands require approval."
        case .fullAccessAndCommands:
            "The user permits workspace file changes and host commands without additional prompts. File tools remain workspace-bound."
        }
    }

    var title: String {
        switch self {
        case .askEveryTime: "Ask every time"
        case .trustReads: "Ask"
        case .fullAccessInFolder: "Work freely in the project folder"
        case .fullAccessAndCommands: "Full access"
        }
    }

    /// Compact form for the always-visible control above the composer, where
    /// the full title does not fit next to the folder path.
    var shortTitle: String {
        switch self {
        case .askEveryTime: "Ask"
        case .trustReads: "Ask"
        case .fullAccessInFolder: "Project folder"
        case .fullAccessAndCommands: "Full access"
        }
    }

    /// Modes that silence a workspace change, and are therefore shown in the
    /// warning colour.
    var isElevated: Bool {
        switch self {
        case .askEveryTime, .trustReads: false
        case .fullAccessInFolder, .fullAccessAndCommands: true
        }
    }

    var detail: String {
        switch self {
        case .askEveryTime:
            "Every file change, command, and Git write asks first."
        case .trustReads:
            "Reading, searching, and Git status run silently. Changes still ask."
        case .fullAccessInFolder:
            "Reading and writing inside this folder run silently. "
                + "Process execution is separate and still asks once per command."
        case .fullAccessAndCommands:
            "Dangerous unattended host-level execution. File tools stay "
                + "workspace-bound, but the terminal, project commands, Git, and the "
                + "allowlisted shell run as this Mac user with the same "
                + "authority as LLMmini. There is no App Sandbox confinement. "
                + "Scheduling a task still asks. "
                + String(localized: "Computer Use and MCP launches still ask every time.")
        }
    }
}

enum WorkspaceAccessPolicy {
    /// The class of work an approval is being requested for. `commandExecution`
    /// alone is too coarse: listing a directory with a read-only allowlisted
    /// program and running the project's own toolchain carry different risk.
    enum Request: Hashable, Sendable {
        case read
        case fileWrite
        /// A file tool changing Git's data or an instruction file
        /// (`ProtectedWorkspacePaths`). No access mode silences it.
        case protectedFileWrite
        case projectMemoryWrite
        case structuredMemoryWrite
        case readOnlyShell
        case processExecution
        case gitMutation
        case computerUse
        case mcpExecution
        /// A new later run of this chat, which starts while the user may be
        /// away. No access mode silences it.
        case scheduledTask
        /// Cancelling one of this chat's scheduled tasks leaves nothing
        /// behind; it asks where it asked before.
        case scheduledTaskCancellation
    }

    /// Maps an approval scope onto the request class. `commandExecution` is the
    /// only scope that needs the extra hint: the read-only allowlisted shell and
    /// the project's own toolchain share it.
    static func request(
        for scope: ApprovalScope,
        isReadOnlyShell: Bool
    ) -> Request {
        switch scope {
        case .fileMutation: return .fileWrite
        case .projectMemoryMutation: return .projectMemoryWrite
        case .structuredMemoryMutation: return .structuredMemoryWrite
        case .gitRead: return .read
        case .gitMutation: return .gitMutation
        case .computerUse: return .computerUse
        case .mcpExecution: return .mcpExecution
        case .commandExecution: return isReadOnlyShell ? .readOnlyShell : .processExecution
        case .scheduledTask: return .scheduledTask
        }
    }

    /// Returns true when the mode lets this request proceed without a prompt.
    ///
    /// Default modes never silence process execution. `fullAccessAndCommands`
    /// is the explicit high-risk opt-in that does. A fixed host toolchain such
    /// as `make` or `python3` executes project-defined code, so its unchanged
    /// system binary proves nothing about what the run will do.
    static func runsWithoutAsking(
        _ request: Request,
        mode: WorkspaceAccessMode, confinedCommand: Bool = false
    ) -> Bool {
        switch mode {
        case .askEveryTime:
            return false
        case .trustReads:
            switch request {
            case .read: return true
            default: return false
            }
        case .fullAccessInFolder:
            switch request {
            case .read, .readOnlyShell, .fileWrite, .projectMemoryWrite, .gitMutation: return true
            case .processExecution: return confinedCommand
            case .computerUse, .mcpExecution, .structuredMemoryWrite,
                 .scheduledTask, .scheduledTaskCancellation, .protectedFileWrite:
                return false
            }
        case .fullAccessAndCommands:
            switch request {
            case .read, .readOnlyShell, .fileWrite, .projectMemoryWrite,
                 .processExecution, .gitMutation, .scheduledTaskCancellation:
                return true
            // A schedule outlives the run the user is watching: each later
            // run starts unattended with this chat's folder and access mode.
            case .computerUse, .mcpExecution, .structuredMemoryWrite, .protectedFileWrite,
                 .scheduledTask:
                return false
            }
        }
    }

    /// A question that the access mode would not have asked before N22: a
    /// change to a protected path where file changes run silently, a new
    /// schedule where everything else runs silently, and in Project folder
    /// mode a command of the confined kind that changes a protected path or
    /// uses the shared temporary folders. A run that a schedule started has
    /// nobody to answer it, so the request is declined at once instead of
    /// holding the run. Questions the mode asked anyway are not touched:
    /// they wait as they always did.
    static func unattendedDecline(
        _ request: Request, mode: WorkspaceAccessMode, protectedPathCommand: Bool = false,
        temporaryFolderCommand: Bool = false
    ) -> UnattendedApprovalDecline? {
        switch request {
        case .protectedFileWrite:
            return runsWithoutAsking(.fileWrite, mode: mode) ? .protectedPath : nil
        case .scheduledTask:
            return runsWithoutAsking(.scheduledTaskCancellation, mode: mode) ? .schedule : nil
        case .processExecution:
            // A command of the kind Project folder mode runs by itself,
            // stopped only because it would change a protected path, or
            // because it uses the temporary folders every program shares.
            guard mode == .fullAccessInFolder else { return nil }
            if protectedPathCommand { return .protectedPath }
            return temporaryFolderCommand ? .temporaryFolder : nil
        default:
            return nil
        }
    }
}

/// Why a schedule-started run was refused something without a question, in
/// words for the model (the tool result) and for the user (the transcript
/// and the run's detail).
enum UnattendedApprovalDecline: String, Sendable, CaseIterable {
    case protectedPath
    case schedule
    case temporaryFolder

    /// The tool result. It starts with a fixed sentence the transcript
    /// recognises on a declined call.
    var toolResult: String {
        switch self {
        case .protectedPath:
            Self.marker + " Changes to Git data, hook scripts and the instruction and skill files LLMmini loads always need the user's approval, and nobody is present to give it. Nothing was changed. Do not try another way to make this change. Finish the rest of the task and say in your answer that this change is waiting for the user, who can make it or ask for it in a chat while present."
        case .schedule:
            Self.marker + " A new scheduled task always needs the user's approval, and nobody is present to give it. Nothing was scheduled. Do not try another way to schedule it. Finish the rest of the task and say in your answer that the user has to create this schedule, from a chat while present."
        case .temporaryFolder:
            Self.marker + " A command that reads or writes the shared temporary folders (/tmp or the user's temporary folder) needs the user's approval in this access mode, and nobody is present to give it. The command was not run. Keep such files inside the project folder and run the command again with those paths."
        }
    }

    static let marker = "Declined automatically: this run was started by a schedule."

    static func recognise(declinedResult text: String) -> UnattendedApprovalDecline? {
        guard text.hasPrefix(marker) else { return nil }
        return allCases.first { text == $0.toolResult }
    }

    var userNote: String {
        switch self {
        case .protectedPath:
            String(localized: "Declined automatically: a run started by a schedule has nobody to approve a change to Git data, hook scripts or the instruction and skill files LLMmini loads. Make the change yourself, or ask for it in a chat while you are there to approve it.")
        case .schedule:
            String(localized: "Declined automatically: a run started by a schedule has nobody to approve a new scheduled task. Ask for it in a chat while you are there to approve it.")
        case .temporaryFolder:
            String(localized: "Declined automatically: a run started by a schedule has nobody to approve a command that uses the shared temporary folder. The agent was told to keep such files in the project folder.")
        }
    }

    /// How a decline is kept in a stored detail: a word that does not depend
    /// on the language the app is shown in. A stored note in one language
    /// could not be recognised, or read, after the language was changed.
    var storageToken: String { "[[llmini-declined:\(rawValue)]]" }

    /// The declines named in a stored detail, in a fixed order.
    static func kinds(inStoredDetail text: String?) -> [UnattendedApprovalDecline] {
        guard let text else { return [] }
        return allCases.filter { text.contains($0.storageToken) }
    }

    /// A stored detail as the user reads it now: every decline in it is
    /// written out as its note in the language the app is shown in.
    static func displayed(_ stored: String) -> String {
        allCases.reduce(stored) { text, decline in
            text.replacingOccurrences(of: decline.storageToken, with: decline.userNote)
        }
    }

    /// What is stored as the detail of a run's row in the schedule's history
    /// once the run has ended: its error, if it has one, followed by a token
    /// for each thing it was refused. `kinds` reads the run's transcript, so
    /// it is asked only when the run has just reached this state; afterwards
    /// the tokens stored then are kept. A run that was refused nothing keeps
    /// following its error exactly as before.
    static func historyDetail(
        error: String?, previousDetail: String?, sameStatus: Bool, kinds: () -> [UnattendedApprovalDecline]
    ) -> String? {
        let declines = sameStatus ? Self.kinds(inStoredDetail: previousDetail) : kinds()
        guard !declines.isEmpty else { return error }
        let parts = [error].compactMap { $0 }.filter { !$0.isEmpty } + declines.map(\.storageToken)
        return parts.joined(separator: " ")
    }

    /// What a run was refused without a question, in a fixed order, from the
    /// results of its declined tool calls. The chat's owner reads those from
    /// the run's own transcript cards (`kinds(in:runID:)` in Models).
    static func kinds(declinedResults: some Sequence<String>) -> [UnattendedApprovalDecline] {
        let found = Set(declinedResults.compactMap(recognise(declinedResult:)))
        return allCases.filter(found.contains)
    }

    /// The same as one text for the user; nil when the run was refused nothing.
    static func note(declinedResults: some Sequence<String>) -> String? {
        let notes = kinds(declinedResults: declinedResults).map(\.userNote)
        return notes.isEmpty ? nil : notes.joined(separator: " ")
    }
}
