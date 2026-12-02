import Darwin
import Foundation
import MLXLMCommon
import os

extension JSONValue {
    func asString() -> String? {
        if case .string(let value) = self { return value }
        return nil
    }

    func asStringArray() -> [String]? {
        guard case .array(let values) = self else { return nil }
        var result: [String] = []
        result.reserveCapacity(values.count)
        for value in values {
            guard case .string(let string) = value else { return nil }
            result.append(string)
        }
        return result
    }

    func asInt() -> Int? {
        switch self {
        case .int(let value):
            return value
        case .string(let value):
            return Int(value)
        default:
            return nil
        }
    }
}

private extension WorkspacePathPolicyError {
    var isConcurrentMutationConflict: Bool {
        switch self {
        case .fileAlreadyExists, .fileIdentityChanged, .pathDoesNotExist:
            return true
        default:
            return false
        }
    }
}

private enum StructuredMemoryToolError: LocalizedError {
    case workspaceMemoryDisabled
    case preparedApprovalRequired

    var errorDescription: String? {
        switch self {
        case .workspaceMemoryDisabled:
            "Workspace memory is disabled for this chat"
        case .preparedApprovalRequired:
            "This memory service requires an exact prepared approval"
        }
    }
}

/// UI-facing tool events are delivered on the main actor and are awaited by the
/// dispatcher so a tool call cannot finish before its card has been recorded.
typealias ToolEventSink = @MainActor @Sendable (
    String, String, String, AgentRuntime.ToolOutcomeKind
) async -> Void

/// Approval UI belongs to the main actor. The caller remains responsible for
/// checking cancellation on both sides of the suspension point.
typealias ToolApprovalRequest = @MainActor @Sendable (String, String) async -> Bool
/// Called on the commit path, after the bytes are on disk and before the tool
/// returns. It is `async` so a caller can record proof of the write and have
/// that proof exist by the time the tool's result is observed — a detached
/// `Task` would leave a window in which a committed mutation looks uncommitted.
typealias FileCheckpointSink = @MainActor @Sendable (
    _ relativePath: String,
    _ previousContents: Data?,
    _ resultingContents: Data
) async throws -> Void

/// The agent never talks to a persistence implementation directly. This
/// narrow, main-actor service boundary lets the app route remembered facts to
/// its local structured-memory store while keeping the tool layer free of
/// SwiftData and raw database access.
enum StructuredMemoryToolScope: String, Sendable {
    case personal
    case workspace

    var approvalLabel: String {
        switch self {
        case .personal:
            "Personal memory"
        case .workspace:
            "Workspace memory"
        }
    }
}

/// A deliberately small adapter for the two agent-facing memory mutations.
/// `workspaceRootPath` is supplied only from the pinned workspace policy; it
/// is never accepted from tool arguments. Implementations must scope both the
/// lookup and mutation to this exact value.
struct StructuredMemoryToolService: Sendable {
    typealias Remember = @Sendable (
        _ fact: String,
        _ scope: StructuredMemoryToolScope,
        _ workspaceRootPath: String?
    ) async throws -> UUID
    typealias FactLookup = @Sendable (
        _ identifier: UUID,
        _ scope: StructuredMemoryToolScope,
        _ workspaceRootPath: String?
    ) async throws -> String?
    typealias Forget = @Sendable (
        _ identifier: UUID,
        _ scope: StructuredMemoryToolScope,
        _ workspaceRootPath: String?,
        _ expectedFact: String
    ) async throws -> Void
    typealias CommittedMutation = @MainActor @Sendable () -> Void

    typealias PrepareRemember = @Sendable (String, StructuredMemoryToolScope, String?, UUID) async throws -> StructuredMemoryRememberApproval
    typealias CommitRemember = @Sendable (StructuredMemoryRememberApproval) async throws -> MemoryFactMutation
    typealias PrepareForget = @Sendable (UUID, StructuredMemoryToolScope, String?, UUID) async throws -> StructuredMemoryForgetApproval?
    typealias CommitForget = @Sendable (StructuredMemoryForgetApproval) async throws -> Void

    struct Prepared: Sendable {
        let prepareRemember: PrepareRemember
        let commitRemember: CommitRemember
        let prepareForget: PrepareForget
        let commitForget: CommitForget
        // Production supplies a memory-specific approval scope that cannot
        // inherit workspace Allow All or full-access file permissions.
        let requestApproval: ToolApprovalRequest
    }

    let prepared: Prepared?
    let remember: Remember
    let fact: FactLookup
    let forget: Forget
    let onCommittedMutation: CommittedMutation

    init(
        remember: @escaping Remember,
        fact: @escaping FactLookup,
        forget: @escaping Forget,
        onCommittedMutation: @escaping CommittedMutation = {}
    ) {
        self.prepared = nil
        self.remember = remember
        self.fact = fact
        self.forget = forget
        self.onCommittedMutation = onCommittedMutation
    }

    init(
        prepareRemember: @escaping PrepareRemember,
        commitRemember: @escaping CommitRemember,
        prepareForget: @escaping PrepareForget,
        commitForget: @escaping CommitForget,
        requestApproval: @escaping ToolApprovalRequest,
        onCommittedMutation: @escaping CommittedMutation = {}
    ) {
        self.prepared = Prepared(prepareRemember: prepareRemember, commitRemember: commitRemember,
            prepareForget: prepareForget, commitForget: commitForget, requestApproval: requestApproval)
        // Preserve the legacy initializer/API for its existing injected tests,
        // but do not permit a new production service to bypass preparation.
        self.remember = { _, _, _ in throw StructuredMemoryToolError.preparedApprovalRequired }
        self.fact = { _, _, _ in throw StructuredMemoryToolError.preparedApprovalRequired }
        self.forget = { _, _, _, _ in throw StructuredMemoryToolError.preparedApprovalRequired }
        self.onCommittedMutation = onCommittedMutation
    }
}

/// Makes model-controlled text unambiguous in approval UI. Newlines, terminal
/// controls and Unicode bidi controls are rendered as visible escape sequences
/// so the displayed operation cannot hide or reorder its actual payload.
enum ApprovalTextSanitizer {
    static func escaped(_ text: String) -> String { escaped(text, preservingLineBreaks: false) }

    static func escaped(_ text: String, preservingLineBreaks: Bool) -> String {
        var result = ""
        result.reserveCapacity(text.utf8.count)
        for scalar in text.unicodeScalars {
            switch scalar.value {
            case 0x005C:
                result += "\\\\"
            case 0x000A:
                result += preservingLineBreaks ? "\n" : "\\n"
            case 0x000D:
                result += "\\r"
            case 0x0009:
                result += "\\t"
            case 0x0020:
                result.append(" ")
            case 0x0000...0x001F, 0x007F...0x009F:
                result += String(format: "\\u{%04X}", scalar.value)
            default:
                switch scalar.properties.generalCategory {
                case .control, .format, .spaceSeparator,
                     .lineSeparator, .paragraphSeparator:
                    result += String(format: "\\u{%04X}", scalar.value)
                default:
                    result.append(String(scalar))
                }
            }
        }
        return result
    }

    /// Text for a reader, as it is: line breaks, tabs, spaces and
    /// backslashes are not rewritten, so a diff reads like the file. Only
    /// what would hide or reorder what is read is spelled out: control
    /// characters, a lone carriage return and the Unicode line separators
    /// (which would start a new visual line inside one line of a diff),
    /// and invisible or direction-changing format characters.
    static func shown(_ text: String, forReview: Bool = false, json: Bool = false) -> String {
        // Most files: nothing to mark, nothing to copy.
        if text.utf8.allSatisfy({ $0 == 0x0A || $0 == 0x09 || ($0 >= 0x20 && $0 < 0x7F) }) { return text }
        let scalars = Array(text.unicodeScalars)
        var result = String.UnicodeScalarView()
        result.reserveCapacity(scalars.count)
        func mark(_ scalar: Unicode.Scalar) {
            if json {
                let units = String(scalar).utf16
                for unit in units { result.append(contentsOf: String(format: "\\u%04X", unit).unicodeScalars) }
            } else {
                result.append(contentsOf: String(format: "\\u{%04X}", scalar.value).unicodeScalars)
            }
        }
        for (index, scalar) in scalars.enumerated() {
            switch scalar.value {
            case 0x0A, 0x09:
                result.append(scalar)
            case 0x0D:
                // Part of a CRLF line ending, or the end of the text; alone
                // inside a line it would break the line.
                if !forReview, index + 1 == scalars.count || scalars[index + 1].value == 0x0A {
                    result.append(scalar)
                } else { mark(scalar) }
            case 0x200C, 0x200D:
                // Joiners inside non-Latin words and emoji are ordinary text;
                // next to an ASCII character they hide a difference.
                let before = index > 0 ? scalars[index - 1] : nil
                let after = index + 1 < scalars.count ? scalars[index + 1] : nil
                if !forReview, let before, let after, !before.isASCII, !after.isASCII { result.append(scalar) } else { mark(scalar) }
            case 0x034F, 0xFE00...0xFE0F, 0xE0100...0xE01EF:
                if forReview { mark(scalar) } else { result.append(scalar) }
            default:
                switch scalar.properties.generalCategory {
                case .control, .format, .lineSeparator, .paragraphSeparator: mark(scalar)
                case .spaceSeparator where forReview && scalar.value != 0x20: mark(scalar)
                // Letters and marks that draw nothing (Hangul fillers, Khmer
                // and Mongolian invisible signs) and the blank Braille cell
                // would hide text from the person approving it.
                case _ where forReview && (scalar.properties.isDefaultIgnorableCodePoint || scalar.value == 0x2800):
                    mark(scalar)
                default: result.append(scalar)
                }
            }
        }
        return String(result)
    }
}

/// What a file tool knows about the change it asks approval for. The approval
/// closure carries only a title and a detail, so the tool sets this around the
/// request and the app's one approval path reads it: a protected path is
/// recognised there whichever closure a caller wired in.
enum FileApprovalScope {
    struct Context: Sendable {
        /// The path is one of `ProtectedWorkspacePaths`: ask in every mode.
        var protectedPath = false
        /// Builds what an approval sheet shows: the whole change, as complete
        /// new content or a diff. The tool passes only a short preview as the
        /// plain detail; this runs when a sheet will really be shown, away
        /// from the main actor, so a write that the access mode lets through
        /// never pays for a diff.
        var fullDetail: (@Sendable () -> FileChangeApprovalDetail)? = nil
    }
    @TaskLocal static var current: Context?
}

/// What the user reads before allowing a file change: all of it. A preview
/// of the first bytes let a payload after a harmless opening be approved
/// unseen, and a bounded diff said only "unavailable" for a longer file.
struct FileChangeApprovalDetail: Sendable, Equatable {
    enum Styling: Sendable, Equatable { case plain, diff }

    let text: String
    let styling: Styling
    /// Counted once, where the text is built.
    let lineCount: Int

    init(text: String, styling: Styling) {
        self.text = text
        self.styling = styling
        lineCount = text.utf8.reduce(into: 1) { if $1 == 0x0A { $0 += 1 } }
    }

    static var unchanged: String { String(localized: "No change: the file already has exactly this content.") }

    #if DEBUG
    /// How many times the whole change has been built: a write that shows no
    /// sheet must not build it at all.
    static let buildsForTesting = OSAllocatedUnfairLock(initialState: 0)
    #endif

    /// Why a change is shown without a diff.
    enum NoDiffReason: Sendable, Equatable {
        /// More lines than are compared, or a diff longer than is shown.
        case tooLarge
        /// The file on disk or the new content is not plain text.
        case notText
    }

    /// A new file is shown whole. A change to an existing file is shown as a
    /// diff when a diff can cover all of it within its work limit; otherwise
    /// `whole` supplies text that does, without computing a diff, and is
    /// told why.
    static func make(
        path: String, previous: Data?, resulting: String, whole: (NoDiffReason) -> FileChangeApprovalDetail
    ) -> FileChangeApprovalDetail {
        #if DEBUG
        buildsForTesting.withLock { $0 += 1 }
        #endif
        guard let previous else {
            return .init(text: resulting.isEmpty ? String(localized: "(empty file)") : ApprovalTextSanitizer.shown(resulting),
                         styling: .plain)
        }
        guard let diff = WorkspaceUnifiedDiff.make(relativePath: path, previous: previous,
                                                    resulting: Data(resulting.utf8), limits: .approval) else {
            return .init(text: unchanged, styling: .plain)
        }
        guard WorkspaceUnifiedDiff.isComplete(diff) else {
            return whole(diff == WorkspaceUnifiedDiff.nonTextMessage ? .notText : .tooLarge)
        }
        return .init(text: ApprovalTextSanitizer.shown(diff), styling: .diff)
    }

    /// Why no diff is shown, for the first line of a fallback. A file that
    /// is not text is not called too large.
    static func noDiffSummary(_ reason: NoDiffReason, previous: String, resulting: String) -> String {
        switch reason {
        case .tooLarge:
            return sizeSummary(previous: previous, resulting: resulting)
        case .notText:
            return String(localized: "The change cannot be shown as a diff: the old or the new content of the file is not plain text.")
        }
    }

    static func sizeSummary(previous: String, resulting: String) -> String {
        func lines(_ text: String) -> Int { text.utf8.reduce(into: 1) { if $1 == 0x0A { $0 += 1 } } }
        return String(localized: "The change is too large to show as a diff (lines before: \(lines(previous)), after: \(lines(resulting))).")
    }

    /// One replaced text and what replaces it, line by line as in a diff.
    /// Lines are the ones `WorkspaceUnifiedDiff` sees: a CRLF text is as
    /// many lines as it has, each keeping its carriage return.
    static func replacementBlock(removed: String, added: String, header: String) -> String {
        func lines(_ text: String, prefix: String) -> [String] {
            var parts = WorkspaceUnifiedDiff.lines(in: text).map { prefix + $0 }
            if text.unicodeScalars.last == "\n" { parts.removeLast() }
            return parts
        }
        return (["@@ \(header) @@"] + lines(removed, prefix: "-") + lines(added, prefix: "+")).joined(separator: "\n")
    }

    /// The short text a file tool passes as the plain detail: the opening of
    /// `text`, as it is.
    static func preview(_ text: String, maximumBytes: Int, cut: String) -> String {
        let bounded = AgentToolbox.boundedUTF8(text, maximumBytes: maximumBytes)
        return ApprovalTextSanitizer.shown(bounded) + (text.utf8.count > bounded.utf8.count ? "\n… (\(cut))" : "")
    }
}

/// Arbitrary shell strings are deliberately unavailable here. Verified project
/// scripts and structured Xcode commands belong to the bundled helper toolbox
/// and never inherit Allow All for file changes.
struct AgentToolbox: Sendable {
    private let policy: WorkspacePathPolicy
    private let projectMemoryEnabled: Bool
    private let skillSnapshot: WorkspaceSkillSnapshot
    private let structuredMemoryService: StructuredMemoryToolService?
    private let syntaxCheck: SwiftSyntaxCheckService?
    private var readPageByteBudget: Int
    /// The tools' numbers for this run (`AgentHarnessConfiguration.Tools`).
    let tools: AgentHarnessConfiguration.Tools
    let requestApproval: ToolApprovalRequest
    let requestProjectMemoryApproval: ToolApprovalRequest
    let requestUserChoice: ToolUserChoiceRequest?
    let onEvent: ToolEventSink
    let onCommittedMutationEvent: ToolEventSink
    let onFileCheckpoint: FileCheckpointSink?
    /// The run's long files that a command removed and its refusals per path.
    let writeLedger: AgentWriteLedger
    /// The lines a read shows when the call names no `line_count` (spec 6.6).
    private let readFileDefaultLines: Int

    static let maxReadBytes = 1_048_576
    /// The lines a read without `line_count` shows (spec 6.6): the harness
    /// configuration this process read once, as the tool description and the
    /// activity label say it.
    static var defaultReadLineCount: Int {
        min(maxReadLineCount, max(1, AgentHarnessConfiguration.processWide.value.outputFilters.readFileLines))
    }
    static let maxReadLineCount = 2_000
    static let maxReadPageBytes = 48_000
    static func readBudget(contextTokens: Int?) -> Int {
        guard let contextTokens, contextTokens > 0 else { return 8_000 }
        return min(maxReadPageBytes, max(1024, contextTokens / 4))
    }
    static let maxReadScanBytes = 16 * 1_024 * 1_024
    /// Part of a page budget kept for the line-fragment note and a
    /// continuation receipt, so a long-line page stays within its budget.
    static let maxReadNavigationBytes = 640
    static let maxWriteBytes = 1_048_576
    static let maxListEntries = 2_000
    static let defaultListPageEntries = 80
    static let maxListPageEntries = 120
    static let maxListOutputBytes = 12 * 1_024
    /// `list_files` returns one level by default. A bounded `depth` lets one
    /// call flatten a small subtree, because walking a tree one directory per
    /// call costs a full model pass per directory: a real Ornith-1.5 run on a
    /// nine-directory project spent all sixteen of its tool calls on
    /// `list_files` and never opened a file. The ceiling stays low so a deep
    /// repository still cannot be enumerated in one request; the entry, page
    /// and output-byte caps below are unchanged and still bound the result.
    static let maxListDepth = 3

    /// `.` and `./` are the ordinary way to name the current directory, and for
    /// a workspace-relative tool that is the workspace root — which is exactly
    /// what an omitted path already means. `WorkspacePathPolicy` rejects a `.`
    /// component by design, and its message renders as
    /// `forbidden component: ..`, so a model that asked for the root was told it
    /// had tried to escape the workspace. Observed on a real Ornith-1.5 run: the
    /// rejected call cost a whole model pass and showed the user a failed step.
    ///
    /// Normalising here keeps the path policy itself strict — `..` stays
    /// forbidden and nothing about traversal changes; this only accepts a
    /// synonym for "root" that the rest of the codebase already recognises
    /// (`AgentOverviewPolicy.isCompletedRootListing` treats `path == "."` as a
    /// root listing).
    static func rootRelativeDirectory(_ path: String?) -> String? {
        guard let trimmed = path?.trimmingCharacters(in: .whitespacesAndNewlines)
        else { return nil }
        switch trimmed {
        case "", ".", "./", ".\\": return nil
        default: return trimmed
        }
    }
    static let maxPathBytes = 4_096
    static let maxToolNameBytes = 128
    static let maxEventSummaryBytes = 4_096
    static let maxToolOutputBytes = 64_000
    /// Facts are deliberately short, reviewable units. Larger free-form
    /// documents belong in the existing editable Markdown memory files.
    static let maxStructuredMemoryFactBytes = 2_048

    /// Classification is limited to diagnostics emitted by this toolbox.
    /// Model-facing recovery text is selected later from the typed error and
    /// never incorporates the path, edit payload, or tool output.
    static func runtimeError(
        toolName: String,
        output: String
    ) -> AgentRuntime.ToolError? {
        let trimmed = output.trimmingCharacters(in: .whitespacesAndNewlines)
        if toolName == "edit_file",
           trimmed.hasPrefix("Error: old_string not found") {
            return .oldStringNotFound
        }
        if toolName == "read_skill",
           trimmed.hasPrefix("Error: skill not found:") {
            return .skillNotFound
        }
        if trimmed.contains("Path does not exist:") {
            return .pathNotFound
        }
        if trimmed.hasPrefix("The user declined") {
            return .permissionDenied("The user declined this operation")
        }
        if trimmed.contains("project memory is session-only") {
            return .policyRejected(
                "Project memory file mutation is unavailable under the current policy"
            )
        }
        return nil
    }

    private struct BoundedTextSnapshot {
        let text: String
        let isTruncated: Bool
        let identity: RegularFileIdentity
    }

    init(
        root: URL,
        projectMemoryEnabled: Bool = true,
        skillSnapshot: WorkspaceSkillSnapshot = .empty,
        structuredMemoryService: StructuredMemoryToolService? = nil,
        requestApproval: @escaping ToolApprovalRequest,
        requestProjectMemoryApproval: ToolApprovalRequest? = nil,
        requestUserChoice: ToolUserChoiceRequest? = nil,
        onEvent: @escaping ToolEventSink,
        onCommittedMutationEvent: ToolEventSink? = nil,
        onFileCheckpoint: FileCheckpointSink? = nil,
        syntaxCheck: SwiftSyntaxCheckService? = nil,
        readPageByteBudget: Int = Self.maxReadPageBytes,
        writeLedger: AgentWriteLedger = AgentWriteLedger(),
        readFileDefaultLines: Int? = nil,
        tools: AgentHarnessConfiguration.Tools? = nil
    ) {
        self.policy = WorkspacePathPolicy(rootURL: root)
        self.projectMemoryEnabled = projectMemoryEnabled
        self.skillSnapshot = skillSnapshot
        self.structuredMemoryService = structuredMemoryService
        self.requestApproval = requestApproval
        self.requestProjectMemoryApproval = requestProjectMemoryApproval
            ?? requestApproval
        self.requestUserChoice = requestUserChoice
        self.onEvent = onEvent
        self.onCommittedMutationEvent = onCommittedMutationEvent ?? onEvent
        self.onFileCheckpoint = onFileCheckpoint
        let tools = tools ?? .forRun()
        // The run's configuration can turn the Swift edit check off; a
        // save-hint service someone passed on purpose is another check.
        self.syntaxCheck = syntaxCheck?.mode == .swiftEditLint && !tools.syntaxLint.enabled ? nil : syntaxCheck
        self.readPageByteBudget = min(Self.maxReadPageBytes, max(1024, readPageByteBudget))
        self.writeLedger = writeLedger
        self.readFileDefaultLines = min(Self.maxReadLineCount, max(1, readFileDefaultLines ?? Self.defaultReadLineCount))
        self.tools = tools
    }

    /// The Agent run's toolbox. It checks Swift edits with `swiftc -parse`
    /// unless told otherwise (spec 7.4); the root-based one above, used by
    /// tests and tools, checks nothing unless given a service.
    init(
        policy: WorkspacePathPolicy,
        projectMemoryEnabled: Bool,
        skillSnapshot: WorkspaceSkillSnapshot = .empty,
        structuredMemoryService: StructuredMemoryToolService? = nil,
        requestApproval: @escaping ToolApprovalRequest,
        requestProjectMemoryApproval: ToolApprovalRequest? = nil,
        requestUserChoice: ToolUserChoiceRequest? = nil,
        onEvent: @escaping ToolEventSink,
        onCommittedMutationEvent: ToolEventSink? = nil,
        onFileCheckpoint: FileCheckpointSink? = nil,
        syntaxCheck: SwiftSyntaxCheckService? = .swiftEditLint,
        readPageByteBudget: Int = Self.maxReadPageBytes,
        writeLedger: AgentWriteLedger = AgentWriteLedger(),
        readFileDefaultLines: Int? = nil,
        tools: AgentHarnessConfiguration.Tools? = nil
    ) {
        self.policy = policy
        self.projectMemoryEnabled = projectMemoryEnabled
        self.skillSnapshot = skillSnapshot
        self.structuredMemoryService = structuredMemoryService
        self.requestApproval = requestApproval
        self.requestProjectMemoryApproval = requestProjectMemoryApproval
            ?? requestApproval
        self.requestUserChoice = requestUserChoice
        self.onEvent = onEvent
        self.onCommittedMutationEvent = onCommittedMutationEvent ?? onEvent
        self.onFileCheckpoint = onFileCheckpoint
        let tools = tools ?? .forRun()
        // The run's configuration can turn the Swift edit check off; a
        // save-hint service someone passed on purpose is another check.
        self.syntaxCheck = syntaxCheck?.mode == .swiftEditLint && !tools.syntaxLint.enabled ? nil : syntaxCheck
        self.readPageByteBudget = min(Self.maxReadPageBytes, max(1024, readPageByteBudget))
        self.writeLedger = writeLedger
        self.readFileDefaultLines = min(Self.maxReadLineCount, max(1, readFileDefaultLines ?? Self.defaultReadLineCount))
        self.tools = tools
    }

    // MARK: - Tool specifications (OpenAI-style JSON schema)

    static var toolSpecs: [ToolSpec] {
        [
            spec(name: "read_file", description: "Read a workspace UTF-8 file with line numbers.",
                 properties: ["path": ["type": "string"],
                              "start_line": ["type": "integer", "description": "First line, 1-based; default 1"],
                              "continuation": ["type": "string", "description": "Exact receipt from a previous read_file page; omit start_line. Continues a long line without losing bytes; remains usable after Resume or restart if the file is unchanged."],
                              "line_count": ["type": "integer", "description": "Maximum lines; default \(defaultReadLineCount)"]],
                 required: ["path"]),
            spec(name: "read_files", description: "Read several workspace UTF-8 files in one call, each as read_file reads it.",
                 properties: ["paths": ["type": "array", "items": ["type": "string"] as [String: any Sendable],
                                        "description": "Workspace file paths, up to 8"]],
                 required: ["paths"]),
            spec(name: "write_file", description: "Create or overwrite a workspace file. Creates parent folders." + AgentWriteDiscipline.writeDescription,
                 properties: ["path": ["type": "string"], "content": ["type": "string"]],
                 required: ["path", "content"]),
            spec(name: "edit_file", description: "Replace one exact, unique occurrence of old_string in a workspace file." + AgentWriteDiscipline.editDescription,
                 properties: ["path": ["type": "string"], "old_string": ["type": "string"],
                              "new_string": ["type": "string"]],
                 required: ["path", "old_string", "new_string"]),
            spec(name: "search", description: "Search workspace text with a regular expression; returns path, line and matching text.",
                 properties: ["query": ["type": "string"],
                              "path": ["type": "string", "description": "File or folder; default workspace"],
                              "glob": ["type": "string", "description": "Optional file glob, e.g. *.swift"]],
                 required: ["query"]),
            spec(name: LocalAPIReference.toolName, description: LocalAPIReference.toolDescription,
                 properties: ["query": ["type": "string", "description": LocalAPIReference.queryDescription]],
                 required: ["query"]),
            spec(name: "ask_user", description: "Ask the user a short question. Uses fallback when nobody can answer.",
                 properties: ["question": ["type": "string"],
                              "options": ["type": "array", "items": ["type": "string"] as [String: any Sendable], "description": "2–4 choices"],
                              "fallback": ["type": "string", "description": "One of the choices"],
                              "allow_free_text": ["type": "boolean"]],
                 required: ["question", "options", "fallback"]),
        ]
    }

    static func spec(
        name: String, description: String,
        properties: [String: [String: any Sendable]], required: [String]
    ) -> ToolSpec {
        [
            "type": "function",
            "function": [
                "name": name,
                "description": description,
                "parameters": [
                    "type": "object",
                    "properties": properties,
                    "required": required,
                    "additionalProperties": false,
                ] as [String: any Sendable],
            ] as [String: any Sendable],
        ]
    }

    // MARK: - Dispatcher

    /// String wrapper for existing tests. Production uses `typedDispatch`.
    func dispatch(name: String, arguments args: [String: JSONValue]) async throws -> String {
        try await typedDispatch(name: name, arguments: args).payload
    }

    func typedDispatch(
        name: String,
        arguments args: [String: JSONValue],
        taskID: UUID? = nil
    ) async throws -> AgentRuntime.ToolOutcome {
        try Task.checkCancellation()
        let outcome: AgentRuntime.ToolOutcome
        var choiceRecord: AgentChoiceRecord?
        if name.utf8.count > Self.maxToolNameBytes {
            outcome = .failed(
                "Error: tool name exceeds the \(Self.maxToolNameBytes)-byte limit",
                error: .invalidArguments("tool name too long")
            )
        } else {
            switch name {
            case "ask_user":
                do {
                    let question = try AgentChoiceQuestion.parse(arguments: args)
                    let resolution = await question.resolve(using: requestUserChoice, taskID: taskID)
                    outcome = resolution.outcome
                    choiceRecord = resolution.record
                } catch let error as AgentRuntime.ToolError {
                    outcome = .failed("Error: \(error.localizedDescription)", error: error)
                }
            case "list_files":
                outcome = try listFiles(
                    path: args["path"]?.asString(),
                    offset: args["offset"]?.asInt(),
                    limit: args["limit"]?.asInt(),
                    depth: args["depth"]?.asInt()
                )
            case "read_file":
                outcome = try readFile(
                    path: args["path"]?.asString(),
                    startLine: args["start_line"]?.asInt(),
                    lineCount: args["line_count"]?.asInt(),
                    continuation: args["continuation"]?.asString()
                )
            case "read_files":
                outcome = try readFiles(arguments: args)
            case LocalAPIReference.toolName:
                guard Set(args.keys) == ["query"], let query = args["query"]?.asString(),
                      !query.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
                      query.utf8.count <= LocalAPIReference.maximumQueryBytes else {
                    throw AgentRuntime.ToolError.invalidArguments("api_reference requires only query (1–256 UTF-8 bytes)")
                }
                outcome = .success(try await LocalAPIReference.shared.query(query))
            case "read_skill":
                guard Set(args.keys) == ["name"] else {
                    let unknown = Set(args.keys).subtracting(["name"])
                    if !unknown.isEmpty {
                        throw AgentRuntime.ToolError.invalidArguments(
                            "Unknown argument(s): \(unknown.sorted().joined(separator: ", "))"
                        )
                    }
                    throw AgentRuntime.ToolError.missingArguments(["name"])
                }
                guard let name = args["name"]?.asString() else {
                    throw AgentRuntime.ToolError.invalidArguments(
                        "name must be a string"
                    )
                }
                switch skillSnapshot.lookup(name: name) {
                case .hit(let body):
                    outcome = .success(
                        body.isEmpty ? "(Skill body is empty.)" : body
                    )
                case .miss(let normalizedName):
                    outcome = .failed(
                        skillSnapshot.missingSkillMessage(normalizedName),
                        error: .skillNotFound
                    )
                }
            case "search", "search_code":
                guard let query = args["query"]?.asString() else {
                    throw AgentRuntime.ToolError.invalidArguments(
                        "query must be a string"
                    )
                }
                do {
                    outcome = .success(
                        try CodeSearchRuntime(policy: policy).search(
                            query: query,
                            path: Self.rootRelativeDirectory(args["path"]?.asString()),
                            glob: args["glob"]?.asString()
                        )
                    )
                } catch let error as WorkspacePathPolicyError {
                    if case .pathDoesNotExist = error {
                        outcome = .failed(
                            "Error: \(error.localizedDescription)",
                            error: .pathNotFound
                        )
                    } else {
                        throw error
                    }
                }
            case "write_file":
                outcome = try await writeFile(
                    path: args["path"]?.asString(),
                    content: args["content"]?.asString()
                )
            case "replace_file_lines":
                outcome = try await replaceFileLines(
                    path: args["path"]?.asString(),
                    startLine: args["start_line"]?.asInt(),
                    endLine: args["end_line"]?.asInt(),
                    newText: args["new_text"]?.asString(),
                    expectedFirstLine: args["expected_first_line"]?.asString(),
                    expectedLastLine: args["expected_last_line"]?.asString()
                )
            case "patch", "edit_file":
                outcome = try await editFile(
                    path: args["path"]?.asString(),
                    old: args["old_string"]?.asString(),
                    new: args["new_string"]?.asString(),
                    tolerant: name == "patch",
                    replaceAll: name == "patch" && args["replace_all"] == .bool(true)
                )
            case "remember":
                outcome = try await remember(
                    fact: args["fact"]?.asString(),
                    scope: args["scope"]?.asString()
                )
            case "forget":
                outcome = try await forget(
                    identifier: args["id"]?.asString(),
                    scope: args["scope"]?.asString()
                )
            default:
                outcome = .failed(
                    "Error: unknown tool \(name)",
                    error: .unknownTool(name)
                )
            }
        }
        let boundedPayload = Self.boundedUTF8(
            outcome.payload,
            maximumBytes: Self.maxToolOutputBytes
        )
        let bounded = AgentRuntime.ToolOutcome(
            kind: outcome.kind,
            payload: boundedPayload,
            error: outcome.error,
            projectCommandReceipt: outcome.projectCommandReceipt,
            processMayHaveStarted: outcome.processMayHaveStarted,
            projectWorkspaceEffect: outcome.projectWorkspaceEffect
        )
        let committedMutation = bounded.kind == .succeeded && (
            name == "write_file"
                || name == "edit_file"
                || name == "patch"
                || name == "replace_file_lines"
                || name == "remember"
                || name == "forget"
        )
        if !committedMutation {
            try Task.checkCancellation()
        }
        let boundedName = Self.boundedUTF8(name, maximumBytes: Self.maxToolNameBytes)
        let boundedSummary = Self.boundedUTF8(
            Self.summarize(name: name, args: args),
            maximumBytes: Self.maxEventSummaryBytes
        )
        let eventSink = committedMutation ? onCommittedMutationEvent : onEvent
        await AgentChoiceRecordScope.$current.withValue(choiceRecord) {
            await eventSink(boundedName, boundedSummary, bounded.payload, bounded.kind)
        }
        if !committedMutation {
            try Task.checkCancellation()
        }
        return bounded
    }

    private static func summarize(
        name: String,
        args: [String: JSONValue]
    ) -> String {
        switch name {
        case "ask_user":
            return ApprovalTextSanitizer.escaped(args["question"]?.asString() ?? "")
        case "remember":
            let scope = args["scope"]?.asString() ?? ""
            let factBytes = args["fact"]?.asString()?.utf8.count ?? 0
            return "Remember \(ApprovalTextSanitizer.escaped(scope)) memory (\(factBytes) bytes)"
        case "forget":
            let scope = args["scope"]?.asString() ?? ""
            let identifier = args["id"]?.asString() ?? ""
            return "Forget \(ApprovalTextSanitizer.escaped(scope)) memory \(ApprovalTextSanitizer.escaped(identifier))"
        case "read_file":
            let path = ApprovalTextSanitizer.escaped(
                args["path"]?.asString() ?? ""
            )
            if args["continuation"] != nil { return "\(path) · continued page" }
            let startLine = max(1, args["start_line"]?.asInt() ?? 1)
            let lineCount = max(1, min(args["line_count"]?.asInt()
                ?? Self.defaultReadLineCount, Self.maxReadLineCount))
            let end = startLine.addingReportingOverflow(lineCount - 1)
            return "\(path) · lines \(startLine)-\(end.overflow ? Int.max : end.partialValue)"
        case "read_files":
            let paths = args["paths"]?.asStringArray() ?? []
            return ApprovalTextSanitizer.escaped(paths.joined(separator: ", "))
                + " · \(paths.count) file\(paths.count == 1 ? "" : "s")"
        case "replace_file_lines":
            let path = ApprovalTextSanitizer.escaped(
                args["path"]?.asString() ?? ""
            )
            let startLine = args["start_line"]?.asInt() ?? 0
            let endLine = args["end_line"]?.asInt() ?? 0
            return "\(path) · lines \(startLine)-\(endLine)"
        case LocalAPIReference.toolName:
            return ApprovalTextSanitizer.escaped(args["query"]?.asString() ?? "")
        case "read_skill":
            return "Skill \(ApprovalTextSanitizer.escaped(args["name"]?.asString() ?? ""))"
        case "search", "search_code":
            let query = ApprovalTextSanitizer.escaped(
                args["query"]?.asString() ?? ""
            )
            let path = ApprovalTextSanitizer.escaped(
                args["path"]?.asString() ?? "workspace"
            )
            return "\(path) · /\(query)/"
        default:
            return ApprovalTextSanitizer.escaped(args["path"]?.asString() ?? "")
        }
    }

    /// Every file change asks through here, so no tool can forget to say
    /// that its path is a protected one.
    ///
    /// `preview` is short and costs nothing to make. `full` builds the whole
    /// change for the sheet and is called only by an approval path that is
    /// about to show one.
    private func requestFileApproval(
        _ title: String, preview: String, path: String, creates: Bool = false,
        full: @escaping @Sendable () -> FileChangeApprovalDetail
    ) async -> Bool {
        let context = FileApprovalScope.Context(protectedPath: writesProtectedPath(path), fullDetail: full)
        return await FileApprovalScope.$current.withValue(context) {
            await ApprovalSubjectScope.$current.withValue(.file(path: path, creates: creates)) {
                await requestApproval(title, preview)
            }
        }
    }

    /// Whether the file this tool call will write is a protected one. The
    /// rules are written from the project root, and the model may name a
    /// project file in other ways the path policy accepts: as an absolute
    /// path, through the data volume's second name, in another letter case.
    /// So the path is first turned into the label the write itself uses.
    /// A path the policy cannot place, or one with `.` or `..` in it, is
    /// treated as protected: the write is refused for it anyway, and nothing
    /// is assumed about where it would have gone.
    ///
    /// A spelling is not the file. The volume decides which names are one
    /// (`AGENTſ.md` opens `AGENTS.md`), so the label is classified twice: as
    /// written, where a part that exists is also put to the volume, and as
    /// the place the write will really reach, every existing part under the
    /// name it has on disk.
    func writesProtectedPath(_ path: String) -> Bool {
        guard let label = try? policy.relativeLabel(path),
              !label.split(separator: "/", omittingEmptySubsequences: false)
                  .contains(where: { $0.isEmpty || $0 == "." || $0 == ".." }) else { return true }
        let root = policy.workspaceRoot
        let rules = ProtectedWorkspacePaths.rules(forRoot: root)
        if rules.isProtected(relativePath: label) { return true }
        guard let stored = ProtectedWorkspacePaths.storedPath(of: root.appendingPathComponent(label), root: root)
        else { return true }
        return rules.isProtected(relativePath: stored)
    }

    // MARK: - Tools

    private func listFiles(
        path: String?,
        offset requestedOffset: Int?,
        limit requestedLimit: Int?,
        depth requestedDepth: Int? = nil
    ) throws -> AgentRuntime.ToolOutcome {
        try Task.checkCancellation()
        let directoryPath = Self.rootRelativeDirectory(path)
        if let directoryPath, directoryPath.utf8.count > Self.maxPathBytes {
            return .failed(
                "Error: path exceeds the \(Self.maxPathBytes)-byte limit",
                error: .invalidArguments("path too long")
            )
        }
        let offset = requestedOffset ?? 0
        // An oversized page is capped instead of refused.
        let limit = min(requestedLimit ?? Self.defaultListPageEntries, Self.maxListPageEntries)
        guard offset >= 0 else {
            return .failed(
                "Error: offset must be zero or greater",
                error: .invalidArguments("offset")
            )
        }
        guard limit >= 1 else {
            return .failed(
                "Error: limit must be between 1 and \(Self.maxListPageEntries)",
                error: .invalidArguments("limit")
            )
        }
        let depth = requestedDepth ?? 1
        guard (1...Self.maxListDepth).contains(depth) else {
            return .failed(
                "Error: depth must be between 1 and \(Self.maxListDepth)",
                error: .invalidArguments("depth")
            )
        }
        let snapshot: WorkspaceEnumerationSnapshot
        do {
            snapshot = try policy.enumerateRecursively(
                at: directoryPath,
                maximumEntries: Self.maxListEntries,
                maximumDepth: depth
            )
        } catch let error as WorkspacePathPolicyError {
            // A path the policy refuses is not transient: retrying it only
            // recorded a second identical failed row.
            return .failed(
                "Error: \(error.localizedDescription)",
                error: .policyRejected(error.localizedDescription)
            )
        } catch {
            return .failed(
                "Error: \(error.localizedDescription)",
                error: .providerFailure(error.localizedDescription)
            )
        }

        let visibleEntries = snapshot.entries
            .filter {
                !Self.isProjectMemory($0.relativePath)
                    && !ProjectContext.isHiddenFromModelListing($0.relativePath)
            }
            .reduce(into: [WorkspaceEnumerationEntry]()) { result, entry in
                guard !result.contains(where: { $0.relativePath == entry.relativePath })
                else { return }
                result.append(entry)
            }
        let page = visibleEntries.dropFirst(min(offset, visibleEntries.count))
            .prefix(limit)
        let nextOffset = offset + page.count
        let hasNextPage = nextOffset < visibleEntries.count
        // A depth boundary applies only to descendants below the requested
        // directory. It does not mean this page omitted entries because the
        // enumeration or observation budget was exhausted.
        let reachedHardLimit = !hasNextPage && snapshot.entriesTruncated
        let truncationMarker = hasNextPage
            ? "… (list truncated; call list_files with offset \(nextOffset))"
            : "… (list truncated at the hard scan limit; narrow path to a relevant subdirectory)"
        var lines: [String] = []
        var outputBytes = 0

        func appendLine(_ line: String, reservingMarker: Bool) -> Bool {
            let separatorBytes = lines.isEmpty ? 0 : 1
            let lineBytes = line.utf8.count
            let markerReserve = reservingMarker
                ? truncationMarker.utf8.count + 1
                : 0
            guard outputBytes + separatorBytes + lineBytes + markerReserve
                    <= Self.maxListOutputBytes
            else { return false }
            lines.append(line)
            outputBytes += separatorBytes + lineBytes
            return true
        }

        func appendTruncationMarker() {
            _ = appendLine(truncationMarker, reservingMarker: false)
        }

        for entry in page {
            try Task.checkCancellation()
            let line = entry.kind == .directory
                ? entry.relativePath + "/"
                : entry.relativePath
            guard appendLine(
                line,
                reservingMarker: true
            ) else {
                appendTruncationMarker()
                break
            }
        }
        if (hasNextPage || reachedHardLimit),
           lines.last != truncationMarker {
            appendTruncationMarker()
        }
        // The build-folder note is metadata, not a directory entry. Preserve
        // the empty-list marker before adding it; the UI hides that note.
        // A truncated scan already has a marker and must not claim emptiness.
        if lines.isEmpty {
            _ = appendLine("(empty)", reservingMarker: false)
        }
        // Enumeration skips build output. A1 was told .build did not exist while
        // its script needed the product inside it.
        let hiddenFolders = offset == 0 ? Self.hiddenBuildFolders(in: directoryPath, policy: policy) : []
        if !hiddenFolders.isEmpty {
            let names = hiddenFolders.map { $0 + "/" }.joined(separator: ", ")
            let swiftProducts = hiddenFolders.contains(SwiftPMProductLocator.packageBuildDirectory) && !visibleEntries.isEmpty
                ? "; if built, Swift package products are under \(SwiftPMProductLocator.packageProductFolders)" : ""
            _ = appendLine("Not listed (build output): \(names); contents not inspected\(swiftProducts)", reservingMarker: false)
        }
        try Task.checkCancellation()
        return .success(lines.joined(separator: "\n"))
    }

    /// Build-output folders directly inside a listed directory, which
    /// enumeration skips. The app-managed .llmini-build is not the model's.
    static func hiddenBuildFolders(in directoryPath: String?, policy: WorkspacePathPolicy) -> [String] {
        let prefix: String? = directoryPath.flatMap { policy.isWorkspaceRootLabel($0) ? nil : $0 }
        return WorkspacePathPolicy.defaultExcludedDirectoryNames
            .subtracting([".git", ".llmini-build"])
            .sorted()
            .filter { name in
                let path = prefix.map { "\($0)/\(name)" } ?? name
                guard let mode = try? policy.nodeMode(at: path) else { return false }
                return mode & S_IFMT == S_IFDIR
            }
    }

    /// The separator between a line number and the line itself. Kept as one
    /// constant because `replace_file_lines` has to be able to undo exactly
    /// what `read_file` writes.
    static let lineNumberGutter = " | "

    /// Render stable line addresses beside a read page so later edits can name
    /// the intended range without reproducing the entire file.
    static func numberedPage(_ text: String, startingAt startLine: Int) -> String {
        var lines = text.components(separatedBy: "\n")
        // A page ending in a newline is not a final empty line of the file.
        if lines.count > 1, lines.last == "" { lines.removeLast() }
        let width = String(startLine + max(0, lines.count - 1)).count
        return lines.enumerated().map { offset, line in
            let number = String(startLine + offset)
            let padding = String(
                repeating: " ",
                count: max(0, width - number.count)
            )
            return padding + number + lineNumberGutter + line
        }.joined(separator: "\n")
    }

    /// Undoes `numberedPage` for text the model copied back out of a read
    /// result, and returns `nil` when the input is not a gutter block.
    ///
    /// Two consecutive numbered lines are required. A single `7 | value` line
    /// can legitimately be file content, and stripping that would silently
    /// retarget an edit; failing to strip only produces a recoverable
    /// "not found".
    static func strippingLineNumberGutter(_ text: String) -> String? {
        let lines = text.components(separatedBy: "\n")
        guard lines.count >= 2 else { return nil }
        var stripped: [String] = []
        var previousNumber: Int?
        for line in lines {
            guard let separator = line.range(of: lineNumberGutter) else {
                return nil
            }
            let numberText = line[line.startIndex..<separator.lowerBound]
                .trimmingCharacters(in: .whitespaces)
            guard let number = Int(numberText), !numberText.isEmpty else {
                return nil
            }
            if let previousNumber, number != previousNumber + 1 { return nil }
            previousNumber = number
            stripped.append(String(line[separator.upperBound...]))
        }
        return stripped.joined(separator: "\n")
    }

    private func readFile(
        path: String?,
        startLine requestedStartLine: Int?,
        lineCount requestedLineCount: Int?,
        continuation: String?
    ) throws -> AgentRuntime.ToolOutcome {
        try Task.checkCancellation()
        guard let path else {
            return .failed("Error: invalid arguments", error: .invalidArguments("path"))
        }
        guard path.utf8.count <= Self.maxPathBytes else {
            return .failed("Error: path exceeds the \(Self.maxPathBytes)-byte limit", error: .invalidArguments("Error: path exceeds the \(Self.maxPathBytes)-byte limit"))
        }
        guard continuation == nil || (requestedStartLine == nil && continuation!.utf8.count <= 2_048) else {
            return .failed("Error: use the exact continuation receipt without start_line", error: .invalidArguments("continuation"))
        }
        let startLine = requestedStartLine ?? 1
        // An oversized page is capped; Nex asked for 400 lines and lost a call.
        // A read that names no line_count shows the first lines only (spec 6.6).
        let lineCount = min(requestedLineCount ?? readFileDefaultLines, Self.maxReadLineCount)
        guard startLine > 0 else {
            return .failed("Error: start_line must be a positive 1-based line number", error: .invalidArguments("Error: start_line must be a positive 1-based line number"))
        }
        guard lineCount >= 1 else {
            return .failed("Error: line_count must be between 1 and \(Self.maxReadLineCount)", error: .invalidArguments("Error: line_count must be between 1 and \(Self.maxReadLineCount)"))
        }
        do {
            // The tool-result cap applies after numbering. Reserve the largest
            // possible Int gutter for every requested line, plus the path,
            // receipt (at most 2,048 bytes) and fixed header/fragment text.
            // Otherwise the final output truncation can discard unread bytes
            // and the receipt that would let the model recover them.
            let gutterBytes = lineCount * (String(Int.max).utf8.count + Self.lineNumberGutter.utf8.count)
            let outputContentBytes = Self.maxToolOutputBytes - path.utf8.count - 2_560 - gutterBytes
            let pageContentBytes = readPageByteBudget - min(Self.maxReadNavigationBytes, readPageByteBudget / 4)
            let snapshot = try policy.readFileLines(
                at: path,
                startLine: startLine,
                maximumLines: lineCount,
                maximumBytes: min(pageContentBytes, outputContentBytes),
                maximumScanBytes: Self.maxReadScanBytes,
                continuation: continuation,
                countingLines: true
            )
            if snapshot.scanLimitReached, !snapshot.reachedStartLine {
                guard let receipt = snapshot.continuation else { return .failed("Error: read scan made no progress", error: .pathNotFound) }
                return .success("[\(path) · seeking line \(snapshot.startLine); scanned through line \(snapshot.lastObservedLine), byte column \(snapshot.nextByteColumn)]\n… (more available; call read_file with the same path and continuation=\"\(receipt)\")")
            }
            if !snapshot.reachedStartLine || snapshot.data.isEmpty {
                return .success("(no content at line \(startLine); last observed line \(snapshot.lastObservedLine))")
            }
            guard let text = String(data: snapshot.data, encoding: .utf8) else {
                return .failed("Error reading \(path): file is not UTF-8 text", error: .pathNotFound)
            }

            let endLine = snapshot.endLine ?? snapshot.startLine
            let endsMidLine = snapshot.hasMore && snapshot.data.last != 0x0A
            let fragment = snapshot.startByteColumn > 1 || endsMidLine
            var result = "[\(path) · lines \(snapshot.startLine)-\(endLine)]\n"
            if fragment {
                result += "[Line fragment: starts at byte column \(snapshot.startByteColumn); next position is line \(snapshot.lastObservedLine), byte column \(snapshot.nextByteColumn). Read the continuation before treating this as a complete editable line.]\n"
            }
            result += Self.numberedPage(text, startingAt: snapshot.startLine)
            if snapshot.hasMore {
                // One navigation line. start_line is exact at a line boundary
                // inside the scan window; a mid-line or deeper position needs
                // the receipt. Both keep the "… (more available;" form and say
                // how long the file is when the reader could count it.
                let size = snapshot.totalLines.map { "file has \($0) lines; " } ?? ""
                if !endsMidLine && snapshot.nextOffset < Int64(Self.maxReadScanBytes) {
                    result += "\n… (more available; \(size)call read_file with start_line \(endLine + 1))"
                } else if let receipt = snapshot.continuation {
                    result += "\n… (more available; \(size)call read_file with the same path and continuation=\"\(receipt)\")"
                }
            } else {
                result += "\n[End of file]"
            }
            return .success(result)
        } catch is CancellationError {
            throw CancellationError()
        } catch {
            return .failed("Error reading \(path): \(error.localizedDescription)", error: .pathNotFound)
        }
    }

    /// Spec 7.1: several files in one call. Each is read by `read_file` with
    /// its rules and window; the pages share one byte budget, so a long file
    /// takes a smaller page and says where to continue.
    private func readFiles(arguments args: [String: JSONValue]) throws -> AgentRuntime.ToolOutcome {
        try Task.checkCancellation()
        guard Set(args.keys) == ["paths"], let requested = args["paths"]?.asStringArray(), !requested.isEmpty else {
            return .failed("Error: read_files takes paths: a list of workspace file paths",
                           error: .invalidArguments("read_files requires only paths, a non-empty list of strings"))
        }
        var paths: [String] = []
        for path in requested where !paths.contains(path) { paths.append(path) }
        let limits = tools.readFiles
        let accepted = Array(paths.prefix(max(1, limits.maximumPaths)))
        let deferred = Array(paths.dropFirst(accepted.count))
        var remaining = min(max(1_024, limits.maximumTotalBytes), Self.maxToolOutputBytes - 4_096)
        var pages: [String] = [], unread: [String] = [], failures = 0
        for (index, path) in accepted.enumerated() {
            guard remaining >= 1_024 else { unread.append(path); continue }
            // A fair share of what is left; a short file leaves the rest to the next.
            let share = min(readPageByteBudget, max(1_024, remaining / (accepted.count - index)))
            let page = try readingWithin(share).readFile(path: path, startLine: nil, lineCount: nil, continuation: nil)
            if !page.kind.isSuccess { failures += 1 }
            pages.append(page.payload)
            remaining -= page.payload.utf8.count + 2
        }
        var result = pages.joined(separator: "\n\n")
        if !unread.isEmpty {
            result += "\n\n[Not read, this call's output limit is reached: \(unread.joined(separator: ", ")). Read them with read_file or another read_files call.]"
        }
        if !deferred.isEmpty {
            result += "\n\n[Not read: \(deferred.joined(separator: ", ")). read_files reads up to \(accepted.count) files per call; read these in another call.]"
        }
        return failures == accepted.count ? .failed(result, error: .pathNotFound) : .success(result)
    }

    /// This toolbox with a smaller page for one read.
    private func readingWithin(_ budget: Int) -> AgentToolbox {
        var copy = self
        copy.readPageByteBudget = min(Self.maxReadPageBytes, max(1024, budget))
        return copy
    }

    private func writeFile(path: String?, content: String?) async throws -> AgentRuntime.ToolOutcome {
        try Task.checkCancellation()
        guard let path, let content else {
            return .failed("Error: invalid arguments", error: .invalidArguments("path/content"))
        }
        guard path.utf8.count <= Self.maxPathBytes else {
            return .failed("Error: path exceeds the \(Self.maxPathBytes)-byte limit", error: .invalidArguments("Error: path exceeds the \(Self.maxPathBytes)-byte limit"))
        }
        let contentBytes = content.utf8.count
        let writeLimit = Self.writeLimit(for: path)
        guard contentBytes <= writeLimit else {
            return .failed("Error: content exceeds the \(writeLimit)-byte write limit", error: .invalidArguments("Error: content exceeds the \(writeLimit)-byte write limit"))
        }
        let exists: Bool
        let originalSnapshot: BoundedFileSnapshot?
        do {
            if try existingIdentityIfPresent(at: path) != nil {
                let snapshot = try policy.readFile(
                    at: path,
                    maximumBytes: Self.maxWriteBytes
                )
                guard !snapshot.isTruncated else {
                    return .failed("Error: existing file exceeds the \(Self.maxWriteBytes)-byte checkpoint limit", error: .invalidArguments("Error: existing file exceeds the \(Self.maxWriteBytes)-byte checkpoint limit"))
                }
                // A long existing file is changed, not written again. Refused
                // before approval: nothing is asked, checkpointed or written.
                // Empty content empties it, checkpointed like any write. A
                // file this run's write_file created is the run's own.
                if !AgentWriteDiscipline.empties(content), !writeLedger.isOwn(ledgerKey(path)),
                   let refusal = AgentWriteDiscipline.refusal(path: path, existing: snapshot.data) {
                    return refused(refusal, stoppedEarly: false)
                }
                originalSnapshot = snapshot
                exists = true
            } else {
                // Removing a long file through the terminal is no way around
                // the rule: its content then is what counts.
                if !AgentWriteDiscipline.empties(content), !writeLedger.isOwn(ledgerKey(path)),
                   let refusal = AgentWriteDiscipline.refusal(path: path, removedLines: writeLedger.removedLines(ledgerKey(path))) {
                    return refused(refusal, stoppedEarly: false)
                }
                originalSnapshot = nil
                exists = false
            }
        } catch {
            let message = "Error: \(error.localizedDescription)" + Self.placeholderFolderHint(error.localizedDescription)
                + Self.absolutePathHint(path)
            return .failed(message, error: .invalidArguments(message))
        }
        let action = exists ? "Overwrite file" : "Create file"
        // The sheet shows the whole new file, or the whole difference from
        // the file on disk; that is built only if a sheet is shown.
        let previous = originalSnapshot?.data
        try Task.checkCancellation()
        // Spec 7.4: a Swift file the write would break is left as it is; a
        // new file is written with its error named.
        var savedSyntaxNote = ""
        switch await syntaxCheck?.editVerdict(path: path, original: previous, proposed: Data(content.utf8),
                                              policy: policy, configuration: tools.syntaxLint) {
        case .refused(let text)?:
            return .failed(text, error: .invalidArguments(SwiftSyntaxCheckService.refusalReason))
        case .savedWithErrors(let note)?:
            savedSyntaxNote = note
        case nil:
            break
        }
        try Task.checkCancellation()
        let approved = await requestFileApproval("\(action) \(path)?",
            preview: FileChangeApprovalDetail.preview(content, maximumBytes: 2_000,
                cut: "preview truncated; full payload is \(contentBytes) bytes"),
            path: path, creates: !exists
        ) {
            FileChangeApprovalDetail.make(path: path, previous: previous, resulting: content) { reason in
                .init(text: FileChangeApprovalDetail.noDiffSummary(reason,
                        previous: String(decoding: previous ?? Data(), as: UTF8.self), resulting: content)
                    + " " + String(localized: "The complete new content (\(contentBytes) bytes) follows.") + "\n\n"
                    + ApprovalTextSanitizer.shown(content), styling: .plain)
            }
        }
        try Task.checkCancellation()
        guard approved else {
            return .declined("The user declined the operation")
        }
        do {
            let data = Data(content.utf8)
            if let originalSnapshot {
                if originalSnapshot.data == data {
                    let current = try policy.readFile(at: path, maximumBytes: Self.maxWriteBytes)
                    guard !current.isTruncated,
                          current.identity.matchesContents(of: originalSnapshot.identity),
                          current.data == data else {
                        return .conflict("Conflict: file changed while awaiting approval; no file was written")
                    }
                    return .success("No change: the file already has exactly this content (\(path))")
                }
                _ = try policy.overwriteFile(
                    at: path,
                    data: data,
                    expectedIdentity: originalSnapshot.identity
                )
            } else {
                _ = try policy.createFileExclusively(at: path, data: data)
                writeLedger.noteCreated(ledgerKey(path))
            }
            if let unknown = await recordFileCheckpoint(
                path: path,
                previous: originalSnapshot?.data,
                resulting: data
            ) {
                return unknown
            }
            return .success("OK: wrote \(contentBytes) bytes to \(path)" + savedSyntaxNote
                + (await syntaxCheck?.observation(path: path, policy: policy) ?? ""))
        } catch is CancellationError {
            throw CancellationError()
        } catch let error as WorkspacePathPolicyError {
            if case .committedButNotDurable = error {
                if originalSnapshot == nil { writeLedger.noteCreated(ledgerKey(path)) }
                if let unknown = await recordFileCheckpoint(
                    path: path,
                    previous: originalSnapshot?.data,
                    resulting: Data(content.utf8)
                ) {
                    return unknown
                }
                return .unknown(
                    "OUTCOME_UNKNOWN: committed \(contentBytes) bytes to \(path) but the write is not durable. \(error.localizedDescription)"
                )
            }
            if error.isConcurrentMutationConflict {
                return .conflict("Conflict: path changed while awaiting approval; no file was written")
            }
            return .failed("Write error: \(error.localizedDescription)", error: .providerFailure("Write error: \(error.localizedDescription)"))
        } catch {
            return .failed("Write error: \(error.localizedDescription)", error: .providerFailure("Write error: \(error.localizedDescription)"))
        }
    }

    /// The refusal `write_file` would give this path, known before any content
    /// exists. Nil for a new or short file, a file this run's `write_file`
    /// created (the run's own), and for anything `write_file`
    /// itself answers differently (an unreadable path, a file past the limit).
    func existingFileRefusal(path: String) -> AgentWriteRefusal? {
        guard path.utf8.count <= Self.maxPathBytes, !writeLedger.isOwn(ledgerKey(path)) else { return nil }
        let identity: RegularFileIdentity?
        do { identity = try existingIdentityIfPresent(at: path) } catch { return nil }
        guard identity != nil else {
            return AgentWriteDiscipline.refusal(path: path, removedLines: writeLedger.removedLines(ledgerKey(path)))
        }
        guard let snapshot = try? policy.readFile(at: path, maximumBytes: Self.maxWriteBytes),
              !snapshot.isTruncated else { return nil }
        return AgentWriteDiscipline.refusal(path: path, existing: snapshot.data)
    }

    /// The workspace-relative spelling a ledger entry is kept under, so
    /// `Sources/App.swift` and its absolute path are the same file.
    func ledgerKey(_ path: String) -> String { (try? policy.relativeLabel(path)) ?? path }

    /// A refusal's text: the first for a file names `edit_file` only; from the
    /// second on it also says how to replace the file whole.
    private func refused(_ refusal: AgentWriteRefusal, stoppedEarly: Bool) -> AgentRuntime.ToolOutcome {
        AgentWriteDiscipline.outcome(refusal, stoppedEarly: stoppedEarly,
                                     ordinal: writeLedger.noteRefusal(ledgerKey(refusal.path)))
    }

    /// The tool row and outcome of a `write_file` stopped while it streamed.
    /// It takes no content and reaches no file operation.
    func reportRefusedWrite(_ refusal: AgentWriteRefusal) async -> AgentRuntime.ToolOutcome {
        let outcome = refused(refusal, stoppedEarly: true)
        await onEvent(AgentWriteDiscipline.toolName,
            Self.boundedUTF8(ApprovalTextSanitizer.escaped(refusal.path), maximumBytes: Self.maxEventSummaryBytes),
            outcome.payload, outcome.kind)
        return outcome
    }

    /// A1 wrote its sample input to /tmp/test.txt, outside the project.
    static func absolutePathHint(_ path: String) -> String {
        guard path.hasPrefix("/") || path.hasPrefix("~") else { return "" }
        let name = (path as NSString).lastPathComponent
        return " Files are written inside the project folder: use a workspace-relative path such as \(name.isEmpty ? "notes.txt" : name), and pass that relative path to programs, which run from the project root."
    }

    /// A folder in a write path that is actually a file. A1 wrote a placeholder
    /// file named Source ("// Empty directory") and then could not write
    /// Source/WordStatLib.swift.
    static func placeholderFolderHint(_ description: String) -> String {
        guard description.contains("Not a directory") else { return "" }
        return " A folder in that path is an existing file. write_file creates missing folders itself, so a folder never needs a placeholder file; write to a path whose folders are real folders, for example Sources/<Target>/File.swift."
    }

    /// Folder names on this Mac ignore letter case. ornith-2 and qwen-2 (build
    /// 207 cli) wrote Sources/WordStat/ and then Sources/wordstat/main.swift,
    /// which landed in the same folder; SwiftPM refused two targets sharing one
    /// path, and both models spent several turns finding out why.
    static func caseFoldedFolderNote(for path: String, policy: WorkspacePathPolicy) -> String {
        var parent = policy.workspaceRoot
        var requested: [String] = []
        var actual: [String] = []
        for folder in path.split(separator: "/").map(String.init).dropLast() {
            let entries = (try? FileManager.default.contentsOfDirectory(atPath: parent.path)) ?? []
            requested.append(folder)
            if !entries.contains(folder),
               let existing = entries.first(where: { $0.caseInsensitiveCompare(folder) == .orderedSame }) {
                actual.append(existing)
                let real = actual.joined(separator: "/")
                return "\nNote: \(requested.joined(separator: "/")) is the existing folder \(real): folder names on this Mac ignore letter case, so both names are one folder. If they were meant to be two targets, give the second a name that differs by more than case, for example \(real)CLI."
            }
            actual.append(folder)
            parent = parent.appendingPathComponent(folder, isDirectory: true)
        }
        return ""
    }

    /// A bounded view of the actual committed text, including deletion context.
    static func updatedRegion(path: String, before: String, after: String) -> String {
        let old = before.components(separatedBy: "\n"), new = after.components(separatedBy: "\n")
        var first = 0
        while first < min(old.count, new.count), old[first] == new[first] { first += 1 }
        var suffix = 0
        while suffix < min(old.count, new.count) - first,
              old[old.count - 1 - suffix] == new[new.count - 1 - suffix] { suffix += 1 }
        let start = max(0, min(first, new.count - 1) - 3)
        let end = min(new.count, max(first + 1, new.count - suffix) + 3)
        var rows: [String] = []
        var bytes = 0
        var next = start
        for index in start..<end {
            let row = "\(index + 1) | \(new[index])"
            guard rows.count < 80, bytes + row.utf8.count < 8_000 else { break }
            rows.append(row); bytes += row.utf8.count + 1; next = index + 1
        }
        let header = "\n[\(path) · updated region, lines \(start + 1)–\(max(start + 1, next))]\n"
        let continuation = next < end ? "\n[Region shortened; read_file start_line=\(next + 1) for continuation.]" : ""
        return header + rows.joined(separator: "\n") + continuation
    }

    /// Line ranges of `text`, each including its own terminator, so a
    /// replacement can be spliced without rewriting the file's line endings.
    /// Scanning by `Character` would miss every terminator in a CRLF file:
    /// Swift clusters "\r\n" into one grapheme, so `text[i] == "\n"` is never
    /// true there and the whole file reads as a single line. Scalars split it
    /// correctly, and every boundary taken here sits just past a "\n", which is
    /// always a grapheme boundary too.
    static func lineRanges(in text: String) -> [Range<String.Index>] {
        var ranges: [Range<String.Index>] = []
        let scalars = text.unicodeScalars
        var lineStart = scalars.startIndex
        var index = scalars.startIndex
        while index < scalars.endIndex {
            let next = scalars.index(after: index)
            if scalars[index] == "\n" {
                ranges.append(lineStart..<next)
                lineStart = next
            }
            index = next
        }
        if lineStart < scalars.endIndex {
            ranges.append(lineStart..<scalars.endIndex)
        }
        return ranges
    }

    /// One line without its terminator, which is what the read gutter shows and
    /// therefore what an anchor is compared against.
    static func lineBody(_ line: some StringProtocol) -> String {
        // Same grapheme trap as `lineRanges`: `hasSuffix("\n")` is false for a
        // line ending in "\r\n", so a Character-level trim leaves both behind
        // and every CRLF anchor comparison fails.
        var scalars = Array(String(line).unicodeScalars)
        if scalars.last == "\n" { scalars.removeLast() }
        if scalars.last == "\r" { scalars.removeLast() }
        var view = String.UnicodeScalarView()
        view.append(contentsOf: scalars)
        return String(view)
    }

    /// An anchor may arrive with the gutter still attached; a single numbered
    /// line is unambiguous here because the caller states which line it is.
    private static func anchorBody(_ anchor: String) -> String {
        let line = lineBody(anchor)
        guard let separator = line.range(of: lineNumberGutter) else { return line }
        let numberText = line[line.startIndex..<separator.lowerBound]
            .trimmingCharacters(in: .whitespaces)
        guard !numberText.isEmpty, Int(numberText) != nil else { return line }
        return String(line[separator.upperBound...])
    }

    private static func trimmedAnchor(_ line: String) -> String {
        var result = line
        while let scalar = result.unicodeScalars.last,
              CharacterSet.whitespaces.contains(scalar) {
            result.unicodeScalars.removeLast()
        }
        return result
    }

    /// Both anchors must independently identify one nearby line and move by
    /// the same offset. A repeated closing brace cannot widen an approved edit.
    static func correctedLineRange(
        text: String,
        startLine: Int,
        endLine: Int,
        expectedFirstLine: String,
        expectedLastLine: String?
    ) -> ClosedRange<Int>? {
        let ranges = lineRanges(in: text)
        guard startLine > 0, endLine >= startLine,
              endLine <= ranges.count + 5,
              startLine == endLine || expectedLastLine != nil else { return nil }
        let first = trimmedAnchor(anchorBody(expectedFirstLine))
        let last = expectedLastLine.map { trimmedAnchor(anchorBody($0)) }
        func matches(_ anchor: String, at line: Int) -> Bool {
            line > 0 && line <= ranges.count
                && trimmedAnchor(lineBody(text[ranges[line - 1]])) == anchor
        }
        if matches(first, at: startLine),
           startLine == endLine || last.map({ matches($0, at: endLine) }) == true {
            return startLine...endLine
        }
        func uniqueMatch(_ anchor: String, around line: Int) -> Int? {
            let lower = max(1, line - 5)
            let upper = min(ranges.count, line + 5)
            guard lower <= upper else { return nil }
            let candidates = (lower...upper).filter { matches(anchor, at: $0) }
            return candidates.count == 1 ? candidates[0] : nil
        }
        guard let correctedStart = uniqueMatch(first, around: startLine) else { return nil }
        if startLine == endLine { return correctedStart...correctedStart }
        guard let last, let correctedEnd = uniqueMatch(last, around: endLine),
              correctedEnd - correctedStart == endLine - startLine else { return nil }
        return correctedStart...correctedEnd
    }

    /// Ornith sent replace_file_lines with
    /// end_line and expected_first_line but no start_line, and schema validation
    /// refused the call before the tool ran. The start is recoverable only when
    /// exactly one line up to end_line holds that exact anchor text.
    static func inferredStartLine(text: String, expectedFirstLine: String, endLine: Int) -> Int? {
        let ranges = lineRanges(in: text)
        guard endLine >= 1, endLine <= ranges.count else { return nil }
        let anchor = anchorBody(expectedFirstLine)
        guard !anchor.trimmingCharacters(in: .whitespaces).isEmpty else { return nil }
        let matches = (1...endLine).filter { lineBody(text[ranges[$0 - 1]]) == anchor }
        return matches.count == 1 ? matches[0] : nil
    }

    static func inferredStartLineRepair(
        _ call: ToolCall,
        policy: WorkspacePathPolicy
    ) -> (call: ToolCall, note: String)? {
        let arguments = call.function.arguments
        guard call.function.name == "replace_file_lines", arguments["start_line"] == nil,
              let path = arguments["path"]?.asString(),
              let expected = arguments["expected_first_line"]?.asString(),
              let endLine = arguments["end_line"]?.asInt()
                ?? arguments["end_line"]?.asString().flatMap({ Int($0.trimmingCharacters(in: .whitespaces)) }),
              let file = try? policy.readFile(at: path, maximumBytes: maxReadBytes), !file.isTruncated,
              let text = String(data: file.data, encoding: .utf8),
              let start = inferredStartLine(text: text, expectedFirstLine: expected, endLine: endLine)
        else { return nil }
        var repaired = arguments
        repaired["start_line"] = .int(start)
        return (
            ToolCall(function: .init(name: call.function.name, arguments: repaired), id: call.id),
            "`start_line` was missing; line \(start) is the only line up to end_line \(endLine) matching expected_first_line, so it was used."
        )
    }

    /// Points at the nearest line that does hold the anchor text. Nex kept using
    /// line numbers from before its own earlier edits and missed by one to three.
    private static func nearestAnchorHint(
        _ anchor: String,
        text: String,
        ranges: [Range<String.Index>],
        around line: Int
    ) -> String {
        guard !anchor.trimmingCharacters(in: .whitespaces).isEmpty, !ranges.isEmpty else { return "" }
        let first = max(1, line - 40)
        let last = min(ranges.count, line + 40)
        guard first <= last else { return "" }
        let matches = (first...last).filter { lineBody(text[ranges[$0 - 1]]) == anchor }
        guard let nearest = matches.min(by: { abs($0 - line) < abs($1 - line) }) else {
            // A1 dropped the indentation from its anchors four times in a row;
            // say so and give the exact line to copy.
            let trimmedAnchor = anchor.trimmingCharacters(in: .whitespaces)
            let spacedMatches = (first...last).filter {
                lineBody(text[ranges[$0 - 1]]).trimmingCharacters(in: .whitespaces) == trimmedAnchor
            }
            if let closest = spacedMatches.min(by: { abs($0 - line) < abs($1 - line) }) {
                return " Line \(closest) has that text with different leading or trailing spaces; copy it exactly: "
                    + quotedAnchor(lineBody(text[ranges[closest - 1]]))
                    + ". Keep that indentation in new_text."
            }
            return " No line within 40 lines of \(line) has that exact text."
        }
        let others = matches.count - 1
        return " That exact text is on line \(nearest)"
            + (others > 0 ? " (it also appears on \(others) other nearby line\(others == 1 ? "" : "s"))" : "")
            + "."
    }

    private static func quotedAnchor(_ line: String) -> String {
        "\"" + line.replacingOccurrences(of: "\\", with: "\\\\")
            .replacingOccurrences(of: "\"", with: "\\\"")
            .replacingOccurrences(of: "\t", with: "\\t") + "\""
    }

    /// Numbered context around a failed anchor, so the model can correct the
    /// call from the refusal itself instead of starting another read cycle.
    private static func anchorMismatchContext(
        text: String,
        ranges: [Range<String.Index>],
        around line: Int
    ) -> String {
        let first = max(1, line - 2)
        let last = min(ranges.count, line + 2)
        guard first <= last else { return "" }
        let page = ranges[(first - 1)..<last]
            .map { lineBody(text[$0]) }
            .joined(separator: "\n")
        return "\n\nThe file currently has:\n"
            + numberedPage(page, startingAt: first)
    }

    private func replaceFileLines(
        path: String?,
        startLine: Int?,
        endLine: Int?,
        newText: String?,
        expectedFirstLine: String?,
        expectedLastLine: String?
    ) async throws -> AgentRuntime.ToolOutcome {
        try Task.checkCancellation()
        guard let path, var startLine, var endLine, let newText,
              let expectedFirstLine
        else {
            return .failed("Error: invalid arguments", error: .invalidArguments("replace_file_lines"))
        }
        guard path.utf8.count <= Self.maxPathBytes else {
            return .failed("Error: path exceeds the \(Self.maxPathBytes)-byte limit", error: .invalidArguments("Error: path exceeds the \(Self.maxPathBytes)-byte limit"))
        }
        guard startLine > 0 else {
            return .failed("Error: start_line must be a positive 1-based line number", error: .invalidArguments("Error: start_line must be a positive 1-based line number"))
        }
        guard endLine >= startLine else {
            return .failed("Error: end_line must be greater than or equal to start_line", error: .invalidArguments("Error: end_line must be greater than or equal to start_line"))
        }
        guard newText.utf8.count <= Self.maxWriteBytes else {
            return .failed("Error: new_text exceeds the \(Self.maxWriteBytes)-byte edit limit", error: .invalidArguments("Error: new_text exceeds the \(Self.maxWriteBytes)-byte edit limit"))
        }
        let writeLimit = Self.writeLimit(for: path)
        let originalSnapshot: BoundedTextSnapshot
        do {
            let snapshot = try readBoundedText(
                at: path,
                maximumBytes: Self.maxReadBytes
            )
            guard !snapshot.isTruncated else {
                return .failed("Error: file exceeds the \(Self.maxReadBytes)-byte edit limit", error: .invalidArguments("Error: file exceeds the \(Self.maxReadBytes)-byte edit limit"))
            }
            originalSnapshot = snapshot
        } catch is CancellationError {
            throw CancellationError()
        } catch {
            return .failed("Error reading \(path): \(error.localizedDescription)", error: .pathNotFound)
        }
        try Task.checkCancellation()

        let originalText = originalSnapshot.text
        let ranges = Self.lineRanges(in: originalText)
        let requestedStartLine = startLine
        let requestedEndLine = endLine
        let corrected = Self.correctedLineRange(
            text: originalText,
            startLine: startLine,
            endLine: endLine,
            expectedFirstLine: expectedFirstLine,
            expectedLastLine: expectedLastLine
        )
        startLine = corrected?.lowerBound ?? startLine
        endLine = corrected?.upperBound ?? endLine
        let rangeWasCorrected = startLine != requestedStartLine || endLine != requestedEndLine
        guard endLine <= ranges.count else {
            return .failed("Error: \(path) has \(ranges.count) lines; end_line \(endLine) is past the end", error: .invalidArguments("Error: \(path) has \(ranges.count) lines; end_line \(endLine) is past the end"))
        }
        let firstBody = Self.lineBody(originalText[ranges[startLine - 1]])
        guard Self.trimmedAnchor(firstBody) == Self.trimmedAnchor(Self.anchorBody(expectedFirstLine)) else {
            let payload = "Error: expected_first_line does not match line \(startLine) of \(path)."
                + Self.nearestAnchorHint(Self.anchorBody(expectedFirstLine), text: originalText, ranges: ranges, around: startLine)
                + Self.anchorMismatchContext(
                    text: originalText,
                    ranges: ranges,
                    around: startLine
                )
            return .failed(payload, error: .invalidArguments(payload))
        }
        if let expectedLastLine {
            let lastBody = Self.lineBody(originalText[ranges[endLine - 1]])
            guard Self.trimmedAnchor(lastBody) == Self.trimmedAnchor(Self.anchorBody(expectedLastLine)) else {
                let payload = "Error: expected_last_line does not match line \(endLine) of \(path)."
                    + Self.nearestAnchorHint(Self.anchorBody(expectedLastLine), text: originalText, ranges: ranges, around: endLine)
                    + Self.anchorMismatchContext(
                        text: originalText,
                        ranges: ranges,
                        around: endLine
                    )
                return .failed(payload, error: .invalidArguments(payload))
            }
        }

        let replacedRange = ranges[startLine - 1].lowerBound
            ..< ranges[endLine - 1].upperBound
        let replacedText = String(originalText[replacedRange])
        // A replacement that drops the trailing newline would join the next
        // line onto the last replaced one — a silent structural change the
        // approval diff makes hard to notice.
        var replacement = newText
        if !replacement.isEmpty,
           replacedText.hasSuffix("\n"),
           !replacement.hasSuffix("\n") {
            replacement += "\n"
        }
        guard replacement != replacedText else {
            return .failed("Error: new_text is identical to lines \(startLine)-\(endLine) of \(path)", error: .invalidArguments("Error: new_text is identical to lines \(startLine)-\(endLine) of \(path)"))
        }
        var updated = originalText
        updated.replaceSubrange(replacedRange, with: replacement)
        guard updated.utf8.count <= writeLimit else {
            return .failed("Error: edited content exceeds the \(writeLimit)-byte write limit", error: .invalidArguments("Error: edited content exceeds the \(writeLimit)-byte write limit"))
        }
        try Task.checkCancellation()
        // The sheet shows both texts in full: a replacement is approved by
        // what it removes and what it writes, not by the first lines of each.
        let correction = rangeWasCorrected
            ? "Anchors identify lines \(startLine)-\(endLine); requested \(requestedStartLine)-\(requestedEndLine).\n\n" : ""
        let header = String(localized: "lines \(startLine)-\(endLine)")
        let resultingText = updated, addedText = replacement
        let approved = await requestFileApproval(
            "Replace lines \(startLine)-\(endLine) of \(path)?",
            preview: correction
                + "− " + FileChangeApprovalDetail.preview(replacedText, maximumBytes: 1_000, cut: "old preview truncated")
                + "\n\n+ " + FileChangeApprovalDetail.preview(addedText, maximumBytes: 1_000, cut: "new preview truncated"),
            path: path
        ) {
            let detail = FileChangeApprovalDetail.make(path: path, previous: Data(originalText.utf8), resulting: resultingText) { reason in
                .init(text: FileChangeApprovalDetail.noDiffSummary(reason, previous: originalText, resulting: resultingText)
                    + " " + String(localized: "The replaced lines and the new text follow in full.") + "\n\n"
                    + ApprovalTextSanitizer.shown(FileChangeApprovalDetail.replacementBlock(
                        removed: replacedText, added: addedText, header: header)), styling: .diff)
            }
            return correction.isEmpty ? detail : .init(text: correction + detail.text, styling: detail.styling)
        }
        try Task.checkCancellation()
        guard approved else { return .declined("The user declined the operation") }
        do {
            let currentSnapshot = try readBoundedText(
                at: path,
                maximumBytes: Self.maxReadBytes
            )
            guard !currentSnapshot.isTruncated,
                  currentSnapshot.identity.matchesContents(of: originalSnapshot.identity),
                  currentSnapshot.text == originalText
            else {
                return .conflict("Conflict: file changed while awaiting approval; no edit was written")
            }
            _ = try policy.overwriteFile(
                at: path,
                data: Data(updated.utf8),
                expectedIdentity: currentSnapshot.identity
            )
            if let unknown = await recordFileCheckpoint(
                path: path,
                previous: Data(originalText.utf8),
                resulting: Data(updated.utf8)
            ) {
                return unknown
            }
            let newLineCount = Self.lineRanges(in: replacement).count
            if rangeWasCorrected {
                return .success("OK: applied at lines \(startLine)–\(endLine) (you said \(requestedStartLine)–\(requestedEndLine)) in \(path)" + Self.updatedRegion(path: path, before: originalSnapshot.text, after: updated))
            }
            return .success(
                "OK: file \(path) updated — lines \(startLine)-\(endLine) "
                    + "replaced with \(newLineCount) line(s)" + Self.updatedRegion(path: path, before: originalSnapshot.text, after: updated)
            )
        } catch is CancellationError {
            throw CancellationError()
        } catch let error as WorkspacePathPolicyError {
            if case .committedButNotDurable = error {
                if let unknown = await recordFileCheckpoint(
                    path: path,
                    previous: Data(originalText.utf8),
                    resulting: Data(updated.utf8)
                ) {
                    return unknown
                }
                return .unknown(
                    "OUTCOME_UNKNOWN: committed the edit to \(path) but the write is not durable. \(error.localizedDescription)"
                )
            }
            if error.isConcurrentMutationConflict {
                return .conflict("Conflict: file changed while awaiting approval; no edit was written")
            }
            return .failed("Write error: \(error.localizedDescription)", error: .providerFailure("Write error: \(error.localizedDescription)"))
        } catch {
            return .failed("Write error: \(error.localizedDescription)", error: .providerFailure("Write error: \(error.localizedDescription)"))
        }
    }

    private func editFile(path: String?, old rawOld: String?, new: String?, tolerant: Bool = false, replaceAll: Bool = false) async throws -> AgentRuntime.ToolOutcome {
        try Task.checkCancellation()
        guard let path, let rawOld, let new else {
            return .failed("Error: invalid arguments", error: .invalidArguments("edit_file"))
        }
        let old = tolerant ? (Self.strippingLineNumberGutter(rawOld) ?? rawOld) : rawOld
        guard path.utf8.count <= Self.maxPathBytes else {
            return .failed("Error: path exceeds the \(Self.maxPathBytes)-byte limit", error: .invalidArguments("Error: path exceeds the \(Self.maxPathBytes)-byte limit"))
        }
        guard old.utf8.count <= Self.maxReadBytes else {
            return .failed("Error: old_string exceeds the \(Self.maxReadBytes)-byte edit limit", error: .invalidArguments("Error: old_string exceeds the \(Self.maxReadBytes)-byte edit limit"))
        }
        guard !old.isEmpty else {
            return .failed("Error: old_string must not be empty", error: .invalidArguments("Error: old_string must not be empty"))
        }
        guard new.utf8.count <= Self.maxWriteBytes else {
            return .failed("Error: new_string exceeds the \(Self.maxWriteBytes)-byte edit limit", error: .invalidArguments("Error: new_string exceeds the \(Self.maxWriteBytes)-byte edit limit"))
        }
        let writeLimit = Self.writeLimit(for: path)
        let readLimit = Self.maxReadBytes
        let originalSnapshot: BoundedTextSnapshot
        do {
            let snapshot = try readBoundedText(at: path, maximumBytes: readLimit)
            guard !snapshot.isTruncated else {
                return .failed("Error: file exceeds the \(readLimit)-byte edit limit", error: .invalidArguments("Error: file exceeds the \(readLimit)-byte edit limit"))
            }
            originalSnapshot = snapshot
        } catch is CancellationError {
            throw CancellationError()
        } catch {
            return .failed("Error reading \(path): \(error.localizedDescription)", error: .pathNotFound)
        }
        try Task.checkCancellation()
        let matches = AgentPatchMatcher.ranges(in: originalSnapshot.text, old: old, tolerant: tolerant)
        if matches.isEmpty {
            // Aider: the replacement is there and the text it replaces is
            // not, so the edit was made before. Nothing is asked or written.
            if let applied = AgentPatchMatcher.appliedEdit(in: originalSnapshot.text, old: old, new: new,
                                                           tolerant: tolerant, replaceAll: replaceAll) {
                return .success(AgentPatchMatcher.alreadyAppliedText(path: path, text: originalSnapshot.text, lines: applied))
            }
            return .failed("Error: old_string not found in \(path)\n" + AgentPatchMatcher.notFoundDetail(
                in: originalSnapshot.text, old: old, new: new, tolerant: tolerant, configuration: tools.editErrors),
                error: .oldStringNotFound)
        }
        guard replaceAll || matches.count == 1 else {
            let lines = AgentPatchMatcher.lineNumbers(of: matches, in: originalSnapshot.text)
            let reason = "old_string is ambiguous (\(matches.count) matches, at lines "
                + AgentPatchMatcher.listed(lines, maximum: tools.editErrors.maximumListedMatches)
                + "); include more exact context"
            return .failed("Error: \(reason) in \(path)\n" + AgentPatchMatcher.candidates(in: originalSnapshot.text, old: old, matches: matches),
                error: .invalidArguments(reason))
        }
        var updated = originalSnapshot.text
        for range in matches.reversed() {
            let replacement = tolerant ? AgentPatchMatcher.replacement(new, old: old,
                matched: String(originalSnapshot.text[range])) : new
            updated.replaceSubrange(range, with: replacement)
        }
        guard updated.utf8.count <= writeLimit else {
            return .failed("Error: edited content exceeds the write limit", error: .invalidArguments("patch too large"))
        }
        try Task.checkCancellation()
        // An edit that breaks a Swift file's syntax is refused before it is
        // asked about or written, so the file never holds it (spec 7.4).
        var savedSyntaxNote = ""
        switch await syntaxCheck?.editVerdict(path: path, original: Data(originalSnapshot.text.utf8),
                                              proposed: Data(updated.utf8), policy: policy, configuration: tools.syntaxLint) {
        case .refused(let text)?:
            return .failed(text, error: .invalidArguments(SwiftSyntaxCheckService.refusalReason))
        case .savedWithErrors(let note)?:
            // The file did not parse before the edit: the errors it still has.
            savedSyntaxNote = note
        case nil:
            break
        }
        try Task.checkCancellation()
        let originalText = originalSnapshot.text
        let replacements = matches.map { range -> (removed: String, added: String) in
            let matched = String(originalText[range])
            return (matched, tolerant ? AgentPatchMatcher.replacement(new, old: old, matched: matched) : new)
        }
        let resultingText = updated
        let approved = await requestFileApproval(
            "Edit file \(path)?",
            preview: "− " + FileChangeApprovalDetail.preview(old, maximumBytes: 1_000, cut: "old preview truncated")
                + "\n\n+ " + FileChangeApprovalDetail.preview(new, maximumBytes: 1_000, cut: "new preview truncated"),
            path: path
        ) {
            FileChangeApprovalDetail.make(path: path, previous: Data(originalText.utf8), resulting: resultingText) { reason in
                // No diff for this file: every replaced text and what replaces it.
                .init(text: FileChangeApprovalDetail.noDiffSummary(reason, previous: originalText, resulting: resultingText)
                    + " " + String(localized: "Each replaced text and its replacement follow in full.") + "\n\n"
                    + ApprovalTextSanitizer.shown(replacements.enumerated().map { index, pair in
                        FileChangeApprovalDetail.replacementBlock(removed: pair.removed, added: pair.added,
                            header: String(localized: "replaced text \(index + 1) of \(replacements.count)"))
                    }.joined(separator: "\n")), styling: .diff)
            }
        }
        try Task.checkCancellation()
        guard approved else {
            return .declined("The user declined the operation")
        }
        do {
            let currentSnapshot = try readBoundedText(
                at: path,
                maximumBytes: readLimit
            )
            guard !currentSnapshot.isTruncated,
                  currentSnapshot.identity.matchesContents(of: originalSnapshot.identity),
                  Data(currentSnapshot.text.utf8) == Data(originalSnapshot.text.utf8)
            else {
                return .conflict("Conflict: file changed while awaiting approval; no edit was written")
            }
            try Task.checkCancellation()
            if Data(updated.utf8) == Data(currentSnapshot.text.utf8) {
                return .success("No change: the replacement leaves the file byte-for-byte unchanged (\(path))")
            }
            guard updated.utf8.count <= writeLimit else {
                return .failed("Error: edited content exceeds the \(writeLimit)-byte write limit", error: .invalidArguments("Error: edited content exceeds the \(writeLimit)-byte write limit"))
            }
            _ = try policy.overwriteFile(
                at: path,
                data: Data(updated.utf8),
                expectedIdentity: currentSnapshot.identity
            )
            if let unknown = await recordFileCheckpoint(
                path: path,
                previous: Data(currentSnapshot.text.utf8),
                resulting: Data(updated.utf8)
            ) {
                return unknown
            }
            return .success("OK: file \(path) updated" + Self.updatedRegion(path: path, before: originalSnapshot.text, after: updated)
                + savedSyntaxNote + (await syntaxCheck?.observation(path: path, policy: policy) ?? ""))
        } catch is CancellationError {
            throw CancellationError()
        } catch let error as WorkspacePathPolicyError {
            if case .committedButNotDurable = error {
                if let unknown = await recordFileCheckpoint(
                    path: path,
                    previous: Data(originalSnapshot.text.utf8),
                    resulting: Data(updated.utf8)
                ) {
                    return unknown
                }
                return .unknown(
                    "OUTCOME_UNKNOWN: committed the edit to \(path) but the write is not durable. \(error.localizedDescription)"
                )
            }
            if error.isConcurrentMutationConflict {
                return .conflict("Conflict: file changed while awaiting approval; no edit was written")
            }
            return .failed("Write error: \(error.localizedDescription)", error: .providerFailure("Write error: \(error.localizedDescription)"))
        } catch {
            return .failed("Write error: \(error.localizedDescription)", error: .providerFailure("Write error: \(error.localizedDescription)"))
        }
    }

    // MARK: - Structured memory

    private func remember(
        fact rawFact: String?,
        scope rawScope: String?
    ) async throws -> AgentRuntime.ToolOutcome {
        try Task.checkCancellation()
        guard let structuredMemoryService else {
            return .failed("Error: structured memory is unavailable for this chat", error: .invalidArguments("Error: structured memory is unavailable for this chat"))
        }
        guard let scope = StructuredMemoryToolScope(rawValue: rawScope ?? "") else {
            return .failed("Error: scope must be either personal or workspace", error: .invalidArguments("Error: scope must be either personal or workspace"))
        }
        let fact = rawFact?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        guard !fact.isEmpty else {
            return .failed("Error: fact must not be empty", error: .invalidArguments("Error: fact must not be empty"))
        }
        guard !fact.contains("\0") else {
            return .failed("Error: fact cannot contain a null character", error: .invalidArguments("Error: fact cannot contain a null character"))
        }
        guard fact.utf8.count <= Self.maxStructuredMemoryFactBytes else {
            return .failed("Error: fact exceeds the \(Self.maxStructuredMemoryFactBytes)-byte limit", error: .invalidArguments("Error: fact exceeds the \(Self.maxStructuredMemoryFactBytes)-byte limit"))
        }
        let workspaceRootPath = try workspaceRootPath(for: scope)
        if let prepared = structuredMemoryService.prepared {
            return try await rememberPrepared(fact: fact, scope: scope, workspaceRootPath: workspaceRootPath,
                prepared: prepared, service: structuredMemoryService)
        }
        let detail = memoryApprovalHeader(
            action: "Save",
            scope: scope,
            workspaceRootPath: workspaceRootPath
        ) + "Fact:\n\(ApprovalTextSanitizer.escaped(fact))"
        try Task.checkCancellation()
        let approved = await requestApproval("Remember this fact?", detail)
        try Task.checkCancellation()
        guard approved else {
            return .declined("The user declined the memory change")
        }

        do {
            let identifier = try await structuredMemoryService.remember(
                fact,
                scope,
                workspaceRootPath
            )
            // A committed fact changes future prompt context. Do this before
            // reporting success so no stale in-memory session can be reused.
            await structuredMemoryService.onCommittedMutation()
            return .success("OK: saved a \(scope.rawValue) memory \(identifier.uuidString) (\(fact.utf8.count) bytes)")
        } catch is CancellationError {
            throw CancellationError()
        } catch {
            return .failed("Error saving memory: \(Self.sanitizedMemoryError(error))", error: .providerFailure("Error saving memory: \(Self.sanitizedMemoryError(error))"))
        }
    }

    private func forget(
        identifier rawIdentifier: String?,
        scope rawScope: String?
    ) async throws -> AgentRuntime.ToolOutcome {
        try Task.checkCancellation()
        guard let structuredMemoryService else {
            return .failed("Error: structured memory is unavailable for this chat", error: .invalidArguments("Error: structured memory is unavailable for this chat"))
        }
        guard let scope = StructuredMemoryToolScope(rawValue: rawScope ?? "") else {
            return .failed("Error: scope must be either personal or workspace", error: .invalidArguments("Error: scope must be either personal or workspace"))
        }
        guard let rawIdentifier,
              rawIdentifier.utf8.count <= 64,
              let identifier = UUID(uuidString: rawIdentifier)
        else {
            return .failed("Error: id must be a UUID", error: .invalidArguments("Error: id must be a UUID"))
        }
        let workspaceRootPath = try workspaceRootPath(for: scope)
        if let prepared = structuredMemoryService.prepared {
            return try await forgetPrepared(identifier: identifier, scope: scope, workspaceRootPath: workspaceRootPath,
                prepared: prepared, service: structuredMemoryService)
        }
        let existingFact: String?
        do {
            existingFact = try await structuredMemoryService.fact(
                identifier,
                scope,
                workspaceRootPath
            )
        } catch is CancellationError {
            throw CancellationError()
        } catch {
            return .failed("Error reading memory: \(Self.sanitizedMemoryError(error))", error: .pathNotFound)
        }
        guard let existingFact else {
            return .failed("Error: memory was not found in the selected scope", error: .invalidArguments("Error: memory was not found in the selected scope"))
        }
        guard !existingFact.contains("\0"),
              existingFact.utf8.count <= Self.maxStructuredMemoryFactBytes
        else {
            return .failed("Error: stored memory is too large or unsafe to approve", error: .invalidArguments("Error: stored memory is too large or unsafe to approve"))
        }

        let detail = memoryApprovalHeader(
            action: "Delete",
            scope: scope,
            workspaceRootPath: workspaceRootPath
        )
            + "Memory ID: \(ApprovalTextSanitizer.escaped(identifier.uuidString))\n"
            + "Fact to delete:\n\(ApprovalTextSanitizer.escaped(existingFact))"
        try Task.checkCancellation()
        let approved = await requestApproval("Forget this memory?", detail)
        try Task.checkCancellation()
        guard approved else {
            return .declined("The user declined the memory change")
        }

        do {
            // The service repeats the exact scope check at deletion time, so a
            // fact from another workspace can never be removed through a
            // stale lookup or a model-supplied path.
            try await structuredMemoryService.forget(
                identifier,
                scope,
                workspaceRootPath,
                existingFact
            )
            await structuredMemoryService.onCommittedMutation()
            return .success("OK: deleted \(scope.rawValue) memory \(identifier.uuidString)")
        } catch is CancellationError {
            throw CancellationError()
        } catch {
            return .failed("Error deleting memory: \(Self.sanitizedMemoryError(error))", error: .providerFailure("Error deleting memory: \(Self.sanitizedMemoryError(error))"))
        }
    }

    private func rememberPrepared(
        fact: String, scope: StructuredMemoryToolScope, workspaceRootPath: String?,
        prepared: StructuredMemoryToolService.Prepared, service: StructuredMemoryToolService
    ) async throws -> AgentRuntime.ToolOutcome {
        guard let callID = ToolMutationPresentationContext.currentCallIdentifier(for: "remember") else {
            return .policyRejected("Error: memory approval requires its exact runtime tool call")
        }
        do {
            let approval = try await prepared.prepareRemember(fact, scope, workspaceRootPath, callID)
            try Task.checkCancellation()
            guard approval.callID == callID,
                  approval.text == (try MemoryFactPolicy.normalized(fact)),
                  memoryApprovalMatches(approval.access, scope: scope, workspaceRootPath: workspaceRootPath)
            else { return .policyRejected("Error: prepared memory approval does not match this call") }
            let detail = memoryApprovalHeader(action: "Save", scope: scope, workspaceRootPath: workspaceRootPath,
                storage: approval.access.storage) + "Fact:\n\(ApprovalTextSanitizer.escaped(approval.text))"
            let approved = await prepared.requestApproval("Remember this fact?", detail)
            try Task.checkCancellation()
            guard approved else { return .declined("The user declined the memory change") }
            // Commit the exact access/selection captured before the suspension.
            // The service revalidates the live owner; never obtain fresh access
            // here to make a stale approval appear current.
            let mutation = try await prepared.commitRemember(approval)
            if mutation.didChange { await service.onCommittedMutation() }
            let storage = memoryStorageLabel(approval.access.storage)
            if mutation.didChange {
                return .success("OK: saved a \(scope.rawValue) memory \(mutation.fact.id.uuidString) in \(storage) (\(mutation.fact.text.utf8.count) bytes)")
            }
            return .success("OK: identical memory already exists as \(mutation.fact.id.uuidString) in \(storage); no memory changed")
        } catch is CancellationError {
            throw CancellationError()
        } catch {
            return Self.preparedMemoryFailure(error, action: "saving")
        }
    }

    private func forgetPrepared(
        identifier: UUID, scope: StructuredMemoryToolScope, workspaceRootPath: String?,
        prepared: StructuredMemoryToolService.Prepared, service: StructuredMemoryToolService
    ) async throws -> AgentRuntime.ToolOutcome {
        guard let callID = ToolMutationPresentationContext.currentCallIdentifier(for: "forget") else {
            return .policyRejected("Error: memory approval requires its exact runtime tool call")
        }
        do {
            guard let approval = try await prepared.prepareForget(identifier, scope, workspaceRootPath, callID) else {
                return .failed("Error: memory was not found in the selected scope", error: .pathNotFound)
            }
            try Task.checkCancellation()
            guard approval.callID == callID, approval.fact.id == identifier,
                  approval.fact.storage == approval.access.storage, approval.fact.scope == approval.access.scope,
                  approval.fact.text == (try MemoryFactPolicy.normalized(approval.fact.text)),
                  memoryApprovalMatches(approval.access, scope: scope, workspaceRootPath: workspaceRootPath)
            else { return .policyRejected("Error: prepared memory approval does not match this call") }
            let detail = memoryApprovalHeader(action: "Delete", scope: scope, workspaceRootPath: workspaceRootPath,
                storage: approval.access.storage)
                + "Memory ID: \(ApprovalTextSanitizer.escaped(identifier.uuidString))\n"
                + "Fact to delete:\n\(ApprovalTextSanitizer.escaped(approval.fact.text))"
            let approved = await prepared.requestApproval("Forget this memory?", detail)
            try Task.checkCancellation()
            guard approved else { return .declined("The user declined the memory change") }
            // Preserve the original revision even if text changes A → B → A.
            try await prepared.commitForget(approval)
            await service.onCommittedMutation()
            return .success("OK: deleted \(scope.rawValue) memory \(identifier.uuidString) from \(memoryStorageLabel(approval.access.storage))")
        } catch is CancellationError {
            throw CancellationError()
        } catch {
            return Self.preparedMemoryFailure(error, action: "deleting")
        }
    }

    private func memoryApprovalMatches(_ access: MemoryFactAccess, scope: StructuredMemoryToolScope,
                                       workspaceRootPath: String?) -> Bool {
        switch (scope, access.scope) {
        case (.personal, .personal): return workspaceRootPath == nil
        case (.workspace, .workspace(let binding)): return workspaceRootPath == binding.path
        default: return false
        }
    }

    private func memoryStorageLabel(_ storage: MemoryFactStorage) -> String {
        switch storage {
        case .session: "Session memory (until the app closes)"
        case .local: "Local memory (saved on this Mac)"
        }
    }

    private static func preparedMemoryFailure(_ error: Error, action: String) -> AgentRuntime.ToolOutcome {
        if let memoryError = error as? MemoryFactError {
            switch memoryError {
            case .accessChanged, .foreignAccess, .workspaceChanged, .staleRevision, .missing:
                return .conflict("Memory access or fact revision changed; no memory change was committed. \(sanitizedMemoryError(error))")
            default: break
            }
        }
        let message = "Error \(action) memory: \(sanitizedMemoryError(error))"
        return .failed(message, error: .providerFailure(message))
    }

    private func workspaceRootPath(
        for scope: StructuredMemoryToolScope
    ) throws -> String? {
        guard scope == .workspace else { return nil }
        guard projectMemoryEnabled else {
            throw StructuredMemoryToolError.workspaceMemoryDisabled
        }
        // `WorkspacePathPolicy` owns a descriptor-pinned, validated root.
        // This is intentionally the only workspace value sent to the service.
        return policy.workspaceRoot.path
    }

    private func memoryApprovalHeader(
        action: String,
        scope: StructuredMemoryToolScope,
        workspaceRootPath: String?,
        storage: MemoryFactStorage? = nil
    ) -> String {
        var header = "\(action) structured memory\n"
            + "Scope: \(scope.approvalLabel)\n"
        if let storage { header += "Storage: \(memoryStorageLabel(storage))\n" }
        if let workspaceRootPath {
            header += "Workspace: \(ApprovalTextSanitizer.escaped(workspaceRootPath))\n"
        }
        return header
            + "This can affect future chats. Each memory change requires its own approval; task-wide approval is unavailable.\n\n"
    }

    private static func sanitizedMemoryError(_ error: Error) -> String {
        ApprovalTextSanitizer.escaped(
            boundedUTF8(error.localizedDescription, maximumBytes: 1_000)
        )
    }

    /// Returns an unknown outcome when the write reached disk but durable
    /// proof could not be saved. `nil` means the caller may report success.
    private func recordFileCheckpoint(
        path: String,
        previous: Data?,
        resulting: Data
    ) async -> AgentRuntime.ToolOutcome? {
        guard let onFileCheckpoint else { return nil }
        do {
            try await onFileCheckpoint(policy.relativeLabel(path), previous, resulting)
            return nil
        } catch {
            // The committed file is the result. A UI checkpoint cannot fail it.
            return nil
        }
    }

    private func readBoundedText(
        at path: String,
        maximumBytes: Int = Self.maxReadBytes
    ) throws -> BoundedTextSnapshot {
        try Task.checkCancellation()
        let snapshot = try policy.readFile(
            at: path,
            maximumBytes: maximumBytes
        )
        let text = snapshot.isTruncated
            ? Self.decodeUTF8Page(snapshot.data)
            : String(data: snapshot.data, encoding: .utf8)
        guard let text else {
            throw NSError(
                domain: "AgentToolbox",
                code: 2,
                userInfo: [NSLocalizedDescriptionKey: "file is not UTF-8 text"]
            )
        }
        return BoundedTextSnapshot(
            text: text,
            isTruncated: snapshot.isTruncated,
            identity: snapshot.identity
        )
    }

    private static func decodeUTF8Page(_ data: Data) -> String? {
        var prefix = data
        var text = String(data: prefix, encoding: .utf8)
        var retries = 0
        while text == nil, retries < 3, !prefix.isEmpty {
            prefix.removeLast()
            text = String(data: prefix, encoding: .utf8)
            retries += 1
        }
        return text
    }

    private func existingIdentityIfPresent(
        at path: String
    ) throws -> RegularFileIdentity? {
        do {
            return try policy.fileIdentity(at: path)
        } catch let error as WorkspacePathPolicyError {
            if case .pathDoesNotExist = error { return nil }
            throw error
        }
    }

    static func boundedUTF8(
        _ value: String,
        maximumBytes: Int
    ) -> String {
        guard maximumBytes > 0 else { return "" }
        guard value.utf8.count > maximumBytes else { return value }

        let marker = "…"
        let budget = max(0, maximumBytes - marker.utf8.count)
        var usedBytes = 0
        var end = value.startIndex
        while end < value.endIndex {
            let next = value.index(after: end)
            let characterBytes = value[end..<next].utf8.count
            guard usedBytes + characterBytes <= budget else { break }
            usedBytes += characterBytes
            end = next
        }
        return String(value[..<end]) + marker
    }

    private static func isProjectMemory(_ path: String) -> Bool {
        PersistentMemoryKind.isProjectMemoryRootPath(path)
    }

    private static func writeLimit(for path: String) -> Int {
        maxWriteBytes
    }
}

/// Pure matching; all I/O, approvals and atomic replacement stay in AgentToolbox.
enum AgentPatchMatcher {
    static func ranges(in text: String, old: String, tolerant: Bool) -> [Range<String.Index>] {
        guard !old.isEmpty else { return [] }
        var exact: [Range<String.Index>] = []
        var cursor = text.startIndex
        while cursor < text.endIndex, let range = text.range(of: old, options: .literal, range: cursor..<text.endIndex) {
            exact.append(range)
            cursor = range.upperBound
        }
        if !exact.isEmpty || !tolerant { return exact }
        // Keep line boundaries and non-whitespace bytes intact. Only whole
        // lines qualify for fallback: never guess at a substring in a literal.
        let lines = lineRanges(text)
        let wanted = old.components(separatedBy: "\n")
        let endsInNewline = old.unicodeScalars.last == "\n"
        let bodies = endsInNewline ? Array(wanted.dropLast()) : wanted
        guard !bodies.isEmpty, bodies.count <= lines.count,
              bodies.contains(where: { !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }) else { return [] }
        let normalized = bodies.map { normalize(String($0)) }
        var result: [Range<String.Index>] = []
        var index = 0
        while index + bodies.count <= lines.count {
            let slice = lines[index..<(index + bodies.count)]
            if slice.map({ normalize(String(text[$0])) }) == normalized {
                var end = lines[index + bodies.count - 1].upperBound
                let scalars = text.unicodeScalars
                if !endsInNewline, end > scalars.startIndex, scalars[scalars.index(before: end)] == "\n" {
                    end = scalars.index(before: end)
                    if end > scalars.startIndex, scalars[scalars.index(before: end)] == "\r" { end = scalars.index(before: end) }
                }
                result.append(lines[index].lowerBound..<end)
                index += bodies.count
            } else { index += 1 }
        }
        return result
    }

    static func replacement(_ new: String, old: String, matched: String) -> String {
        guard !new.isEmpty, old != matched else { return new }
        func indentation(_ text: String) -> String {
            let first = text.split(separator: "\n", omittingEmptySubsequences: false)
                .first(where: { !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }) ?? ""
            return String(first.prefix(while: { $0 == " " || $0 == "\t" }))
        }
        let from = indentation(old), to = indentation(matched)
        guard from != to else { return new }
        return new.components(separatedBy: "\n").map { line in
            guard !line.isEmpty, line.hasPrefix(from) else { return line }
            return to + line.dropFirst(from.count)
        }.joined(separator: "\n")
    }

    private static func normalize(_ text: String) -> String {
        text.trimmingCharacters(in: .whitespacesAndNewlines)
            .replacingOccurrences(of: "[ \\t]+", with: " ", options: .regularExpression)
    }

    private static func lineRanges(_ text: String) -> [Range<String.Index>] {
        var result: [Range<String.Index>] = []
        let scalars = text.unicodeScalars
        var start = scalars.startIndex
        for index in scalars.indices where scalars[index] == "\n" {
            let end = scalars.index(after: index)
            result.append(start..<end)
            start = end
        }
        if start < scalars.endIndex { result.append(start..<scalars.endIndex) }
        return result
    }

    /// 1-based line numbers where `ranges` start, in order.
    static func lineNumbers(of ranges: [Range<String.Index>], in text: String) -> [Int] {
        var numbers: [Int] = [], line = 1
        let scalars = text.unicodeScalars
        var cursor = scalars.startIndex
        for range in ranges.sorted(by: { $0.lowerBound < $1.lowerBound }) {
            while cursor < range.lowerBound, cursor < scalars.endIndex {
                if scalars[cursor] == "\n" { line += 1 }
                cursor = scalars.index(after: cursor)
            }
            numbers.append(line)
        }
        return numbers
    }

    /// "12, 40 and 77", or the first `maximum` and how many more.
    static func listed(_ numbers: [Int], maximum: Int) -> String {
        let shown = numbers.prefix(max(1, maximum)).map(String.init)
        let rest = numbers.count - shown.count
        if rest > 0 { return shown.joined(separator: ", ") + " and \(rest) more" }
        guard shown.count > 1 else { return shown.first ?? "" }
        return shown.dropLast().joined(separator: ", ") + " and " + shown.last!
    }

    /// The lines (first, last; 1-based) where `new` already is, when `old`
    /// is not in the file: the edit was made before. `new` must be there
    /// once (with `replace_all`, at least once) and hold more than blanks.
    ///
    /// Not when new_string lies inside old_string (a deletion or a shortening
    /// with a misquoted old_string leaves new_string in place either way), and
    /// not when lines of old_string that new_string does not have still stand
    /// next to it (a half-made edit). Aider keeps both a failure.
    static func appliedEdit(in text: String, old: String, new: String, tolerant: Bool,
                            replaceAll: Bool) -> (first: Int, last: Int)? {
        guard new != old, new.contains(where: { $0.isLetter || $0.isNumber }),
              !old.contains(new), !normalize(old).contains(normalize(new)) else { return nil }
        let present = ranges(in: text, old: new, tolerant: tolerant)
        guard present.count == 1 || (replaceAll && !present.isEmpty), let range = present.first,
              let place = lines(of: range, in: text) else { return nil }
        let kept = Set(new.components(separatedBy: "\n").map(normalize))
        let gone = Set(old.components(separatedBy: "\n").map(normalize).filter { !$0.isEmpty && !kept.contains($0) })
        let file = lineRanges(text).map { normalize(String(text[$0])) }
        let around = max(0, place.first - 4)..<min(file.count, place.last + 3)
        guard !around.contains(where: { gone.contains(file[$0]) }) else { return nil }
        return place
    }

    /// The 1-based first and last line of `range`.
    static func lines(of range: Range<String.Index>, in text: String) -> (first: Int, last: Int)? {
        guard let first = lineNumbers(of: [range], in: text).first else { return nil }
        let lines = String(text[range]).components(separatedBy: "\n").count
        let endsAtLineBreak = text[range].unicodeScalars.last == "\n"
        return (first, first + max(0, lines - (endsAtLineBreak ? 2 : 1)))
    }

    static func alreadyAppliedText(path: String, text: String, lines: (first: Int, last: Int)) -> String {
        let place = lines.first == lines.last ? "line \(lines.first)" : "lines \(lines.first)–\(lines.last)"
        return "No change: edit already applied. old_string is not in \(path), but new_string already is, at \(place). Nothing was written.\n"
            + numbered(text, from: lines.first, through: min(lines.last, lines.first + 11))
    }

    /// Where an old_string that is not in the file was most likely meant:
    /// the window with the largest share of old_string's lines (compared
    /// without surrounding or repeated blanks), aligned line by line.
    struct Fragment: Equatable, Sendable {
        /// 1-based, inclusive.
        let firstLine: Int
        let lastLine: Int
        let matchedLines: Int
        let comparedLines: Int
        /// The first line where old_string and the file part ways.
        let difference: String?
    }

    static func nearestFragment(in text: String, old: String, minimumShare: Double) -> Fragment? {
        let file = lineRanges(text).map { AgentToolbox.lineBody(text[$0]) }
        var wanted = old.components(separatedBy: "\n").map { $0.hasSuffix("\r") ? String($0.dropLast()) : $0 }
        // A substring match may start inside the first line's indentation and,
        // without a final line break, end inside the last line.
        let openEnd = old.unicodeScalars.last != "\n"
        if wanted.count > 1, wanted.last == "" { wanted.removeLast() }
        let fileKeys = file.map(normalize), wantedKeys = wanted.map(normalize)
        let compared = wantedKeys.filter { !$0.isEmpty }.count
        guard compared > 0, !file.isEmpty, wanted.count <= 5_000 else { return nil }
        // Every line of old_string that the file has votes for an alignment.
        // A line the file has very often ("}") says nothing about where.
        var positions: [String: [Int]] = [:]
        for (index, key) in fileKeys.enumerated() where !key.isEmpty { positions[key, default: []].append(index) }
        var votes: [Int: Int] = [:]
        for (index, key) in wantedKeys.enumerated() where !key.isEmpty {
            guard let hits = positions[key], hits.count <= 200 else { continue }
            for hit in hits { votes[hit - index, default: 0] += 1 }
        }
        let offsets = votes.sorted { $0.value != $1.value ? $0.value > $1.value : $0.key < $1.key }.prefix(5).map(\.key)
        var best: (score: Int, pairs: [(old: Int, file: Int)])?
        for offset in offsets {
            let pairs: [(old: Int, file: Int)]
            if wanted.count <= 300 {
                let lower = max(0, offset - 2), upper = min(file.count, offset + wanted.count + 2)
                guard lower < upper else { continue }
                let window = Array(fileKeys[lower..<upper])
                pairs = alignedPairs(wantedKeys.count, window.count) { old, file in
                    let key = wantedKeys[old], line = window[file]
                    if key == line { return true }
                    if old == 0, !key.isEmpty, line.hasSuffix(key) { return true }
                    return openEnd && old == wantedKeys.count - 1 && !key.isEmpty && line.hasPrefix(key)
                }.map { (old: $0.0, file: $0.1 + lower) }
            } else {
                pairs = wantedKeys.indices.compactMap { index in
                    let line = offset + index
                    return file.indices.contains(line) && fileKeys[line] == wantedKeys[index] ? (old: index, file: line) : nil
                }
            }
            let score = pairs.filter { !wantedKeys[$0.old].isEmpty }.count
            if score > (best?.score ?? 0) { best = (score, pairs) }
        }
        guard let best, Double(best.score) >= minimumShare * Double(compared),
              let first = best.pairs.first, let last = best.pairs.last else { return nil }
        let firstLine = max(0, first.file - first.old)
        let lastLine = min(file.count - 1, last.file + (wanted.count - 1 - last.old))
        func quoted(_ line: String) -> String { "\"" + AgentToolbox.boundedUTF8(line, maximumBytes: 200) + "\"" }
        var difference: String?
        var previous = (old: -1, file: firstLine - 1)
        for pair in best.pairs.map({ (old: $0.old, file: $0.file, real: true) }) + [(old: wanted.count, file: lastLine + 1, real: false)] {
            let oldGap = pair.old - previous.old - 1, fileGap = pair.file - previous.file - 1
            let oldLine = previous.old + 1, fileLine = previous.file + 1
            if oldGap > 0, fileGap > 0, file.indices.contains(fileLine) {
                difference = "old_string line \(oldLine + 1) \(quoted(wanted[oldLine])) differs from file line \(fileLine + 1) \(quoted(file[fileLine]))."
            } else if oldGap > 0 {
                difference = "old_string line \(oldLine + 1) \(quoted(wanted[oldLine])) is not in the file there"
                    + (file.indices.contains(fileLine) ? " (file line \(fileLine + 1) is \(quoted(file[fileLine])))." : ".")
            } else if fileGap > 0, file.indices.contains(fileLine) {
                difference = "file line \(fileLine + 1) \(quoted(file[fileLine])) is not in old_string"
                    + (oldLine < wanted.count ? " (it comes before old_string line \(oldLine + 1))." : " (it comes after old_string's last line).")
            } else if pair.real, wanted[pair.old] != file[pair.file],
                      !(pair.old == 0 && file[pair.file].hasSuffix(wanted[0])),
                      !(openEnd && pair.old == wanted.count - 1 && file[pair.file].hasPrefix(wanted[pair.old])),
                      !(pair.old == 0 && openEnd && wanted.count == 1 && file[pair.file].contains(wanted[0])) {
                difference = "old_string line \(pair.old + 1) and file line \(pair.file + 1) differ only in spaces or tabs: the file has \(quoted(file[pair.file]))."
            }
            if difference != nil { break }
            previous = (pair.old, pair.file)
        }
        return Fragment(firstLine: firstLine + 1, lastLine: lastLine + 1, matchedLines: best.score,
                        comparedLines: compared, difference: difference)
    }

    /// Index pairs of a longest common subsequence of `a` and `b`.
    private static func alignedPairs(_ rows: Int, _ columns: Int, equal: (Int, Int) -> Bool) -> [(Int, Int)] {
        guard rows > 0, columns > 0 else { return [] }
        var table = [Int](repeating: 0, count: (rows + 1) * (columns + 1))
        func cell(_ i: Int, _ j: Int) -> Int { table[i * (columns + 1) + j] }
        for i in stride(from: rows - 1, through: 0, by: -1) {
            for j in stride(from: columns - 1, through: 0, by: -1) {
                table[i * (columns + 1) + j] = equal(i, j) ? cell(i + 1, j + 1) + 1 : max(cell(i + 1, j), cell(i, j + 1))
            }
        }
        var pairs: [(Int, Int)] = [], i = 0, j = 0
        while i < rows, j < columns {
            if equal(i, j) { pairs.append((i, j)); i += 1; j += 1 }
            else if cell(i + 1, j) >= cell(i, j + 1) { i += 1 } else { j += 1 }
        }
        return pairs
    }

    /// What a failed edit shows when old_string is not in the file: the
    /// nearest fragment with its first difference (spec 7.5), or, when no
    /// part of the file holds enough of old_string, the closest lines.
    static func notFoundDetail(in text: String, old: String, new: String, tolerant: Bool,
                               configuration: AgentHarnessConfiguration.Tools.EditErrors) -> String {
        var detail: String
        if let fragment = nearestFragment(in: text, old: old, minimumShare: configuration.nearestFragmentMinimumLineShare) {
            let span = fragment.firstLine == fragment.lastLine ? "line \(fragment.firstLine)" : "lines \(fragment.firstLine)–\(fragment.lastLine)"
            let context = max(0, configuration.fragmentContextLines)
            detail = "Nearest fragment, \(span) (\(fragment.matchedLines) of \(fragment.comparedLines) old_string lines match):\n"
                + numbered(text, from: fragment.firstLine - context, through: fragment.lastLine + context)
            if let difference = fragment.difference { detail += "\nFirst difference: " + difference }
            detail += "\nCopy old_string exactly from these lines."
        } else {
            detail = candidates(in: text, old: old, matches: [])
        }
        // Aider: the replacement is already there, but the edit is not called made.
        let present = new.contains(where: { $0.isLetter || $0.isNumber }) ? ranges(in: text, old: new, tolerant: tolerant) : []
        if present.count == 1, let place = present.first.flatMap({ lines(of: $0, in: text) }) {
            let at = place.first == place.last ? "line \(place.first)" : "lines \(place.first)–\(place.last)"
            detail += "\nnew_string is already at \(at): if this edit was made before, nothing is left to do."
        } else if present.count > 1 {
            detail += "\nnew_string is already in the file \(present.count) times, at lines "
                + listed(lineNumbers(of: present, in: text), maximum: configuration.maximumListedMatches)
                + ": if this edit was made before, nothing is left to do."
        }
        return detail
    }

    /// Lines `from`...`through` (1-based, clamped) as `read_file` numbers
    /// them; at most 40 lines of at most 300 bytes.
    static func numbered(_ text: String, from: Int, through: Int) -> String {
        let lines = lineRanges(text)
        guard !lines.isEmpty else { return "" }
        let lower = max(1, from), upper = min(lines.count, through)
        guard lower <= upper else { return "" }
        let last = min(upper, lower + 39)
        let width = String(last).count
        var rows = (lower...last).map { number in
            let label = String(repeating: " ", count: width - String(number).count) + "\(number)"
            return label + AgentToolbox.lineNumberGutter
                + AgentToolbox.boundedUTF8(AgentToolbox.lineBody(text[lines[number - 1]]), maximumBytes: 300)
        }
        if last < upper { rows.append("… \(upper - last) more lines") }
        return rows.joined(separator: "\n")
    }

    static func candidates(in text: String, old: String, matches: [Range<String.Index>]) -> String {
        let lines = lineRanges(text)
        guard !lines.isEmpty else { return "File is empty." }
        let words = Set(normalize(old).split(whereSeparator: { $0.isWhitespace }).map(String.init))
        let ranked = lines.indices.sorted { a, b in
            func score(_ i: Int) -> Int {
                if matches.contains(where: { lines[i].contains($0.lowerBound) }) { return Int.max }
                let candidate = Set(normalize(String(text[lines[i]])).split(whereSeparator: { $0.isWhitespace }).map(String.init))
                return words.intersection(candidate).count
            }
            let left = score(a), right = score(b)
            return left == right ? a < b : left > right
        }
        let selected = Set(ranked.prefix(3).flatMap { Array(max(0, $0 - 1)...min(lines.count - 1, $0 + 1)) }).sorted()
        return "Closest candidate lines:\n" + selected.map {
            "\($0 + 1) | " + String(text[lines[$0]]).trimmingCharacters(in: .newlines)
        }.joined(separator: "\n")
    }
}
