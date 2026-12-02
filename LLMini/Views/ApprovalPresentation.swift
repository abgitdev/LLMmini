import Foundation
import MLXLMCommon

/// What the permission window says about one request: one plain sentence
/// (who wants to do what), one quiet line, the content shown as what it is
/// (code, a diff, arguments, a command) and the buttons.
///
/// Every word comes from the request itself: its kind, its title and the
/// detail the requesting code wrote. Nothing is written per server or per
/// tool; a request this reader does not recognise keeps its own title and
/// shows its detail as it is.
struct ApprovalPresentation: Equatable, Sendable {
    enum Kind: String, Equatable, CaseIterable, Sendable {
        case mcpLaunch, mcpTool, command, appLaunch, appCheck
        case fileCreate, fileChange, protectedFile
        case memoryRemember, memoryForget
        case computerRead, computerAction, computerText
        case schedule, scheduleCancel, projectProgress, other
    }

    enum Content: Equatable, Sendable {
        case none
        /// A command or a program with its arguments: one line of code.
        case commandLine(String)
        case code(ApprovalCode)
        case diff(ApprovalDiff)
        /// Ordinary text the user reads as it is (a fact, typed text, instructions).
        case text(String)
        /// Steps or other short items, one per line.
        case list([String])
    }

    var kind: Kind
    var sentence: String
    var subline: String?
    /// The quiet half-line under the sentence: what happens, how long it holds.
    var note: String?
    /// Plain arguments as "name  value" lines, shown above the content.
    var arguments: [ApprovalArgument] = []
    var content: Content = .none
    var mainTitle: String
    /// A refusal that is a visible button and not an item under "…".
    var declineTitle: String? = nil
    /// The other answers live under "…"; false where the sketch shows none.
    var offersMenu = true
    /// "Allow in this chat" for an MCP request that carries a chat grant.
    var offersChatGrant = false
    /// Said plainly when a value is longer than the window keeps.
    var omissionNote: String? = nil
    /// "Always allow for this server": the runtime made the offer for this request.
    var offersAlwaysAllow = false
    var fullReview: FullReview?
    fileprivate var completeText: String?

    struct FullReview: Equatable, Sendable {
        let text: String
        let isDiff: Bool
        let styling: PreparedTranscriptDetail

        static func == (lhs: Self, rhs: Self) -> Bool { lhs.isDiff == rhs.isDiff && lhs.text == rhs.text }
    }
}

struct ApprovalArgument: Equatable, Sendable {
    let name: String
    let value: String
    var completeValue: String? = nil
}

/// Code shown with its line numbers: the first lines folded, the whole on request.
struct ApprovalCode: Equatable, Sendable {
    /// The first lines, each bounded, at most `ApprovalPresentation.foldedLines`.
    let head: [String]
    let lineCount: Int
    /// The whole text for "Show all"; bounded by what the request carries.
    let full: String
    /// Bytes of the real value beyond what `full` keeps.
    var omittedBytes = 0
    var shortenedRow = false
    var folds: Bool { lineCount > head.count || shortenedRow }
}

/// A unified diff read as rows, with its counts.
struct ApprovalDiff: Equatable, Sendable {
    struct Row: Equatable, Sendable {
        enum Mark: Equatable, Sendable { case context, added, removed, gap }
        let mark: Mark
        /// The line number in the new file (old file for a removed line).
        let number: Int?
        let text: String
    }
    let rows: [Row]
    let added: Int
    let removed: Int
    /// Rows of the whole diff, file headers left out.
    let rowCount: Int
    let full: String
    var shortenedRow = false
    var folds: Bool { rowCount > rows.count || shortenedRow }
}

extension ApprovalPresentation {
    /// Lines a folded code block or diff shows before "Show all N lines".
    static let foldedLines = 14
    /// A longer line still wraps, but no more of it is kept for the folded view.
    static let maximumLineCharacters = 400
    /// One argument value: enough to read, never a page.
    static let maximumValueCharacters = 600
    static let maximumValueLines = 6
    static let maximumArgumentRows = 12
    /// The longest code value the window keeps (a longer one says how much is not shown).
    static let maximumCodeBytes = 1024 * 1024
    /// The language of the window's own words; tests read other languages.
    @TaskLocal static var bundle: Bundle = .main

    @MainActor
    static func make(_ request: ApprovalRequest) -> ApprovalPresentation {
        request.presentation
    }

    static func make(scope: ApprovalScope, title: String, detail: String,
                     policyRequest: WorkspaceAccessPolicy.Request? = nil,
                     fullDetailStyling: FileChangeApprovalDetail.Styling? = nil,
                     offersChatGrant: Bool = false, subject: ApprovalSubject? = nil,
                     offersAlwaysAllow: Bool = false) -> ApprovalPresentation {
        var result = subject.map { typed($0, detail: detail, styling: fullDetailStyling,
                                         protected: policyRequest == .protectedFileWrite) }
            ?? parsed(scope: scope, title: title, detail: detail, policyRequest: policyRequest,
                      fullDetailStyling: fullDetailStyling)
        if result.kind == .mcpLaunch || result.kind == .mcpTool {
            result.offersChatGrant = offersChatGrant
            result.offersAlwaysAllow = offersAlwaysAllow
        }
        result.sentence = reviewText(result.sentence)
        result.subline = result.subline.map(reviewText)
        result.note = result.note.map(reviewText)
        result.arguments = result.arguments.map { ApprovalArgument(name: reviewText($0.name), value: reviewText($0.value),
            completeValue: $0.completeValue.map(reviewText)) }
        switch result.content {
        case .none: break
        case .commandLine(let line):
            let safe = reviewText(line)
            let preview = ApprovalDetailReader.bounded(safe)
            result.content = .commandLine(preview)
            if preview != safe { result.completeText = safe }
        case .text(let text): result.content = .text(reviewText(text))
        case .list(let items): result.content = .list(items.map(reviewText))
        case .code(let code):
            result.content = .code(.init(head: code.head.map(reviewText), lineCount: code.lineCount,
                full: reviewText(code.full), omittedBytes: code.omittedBytes, shortenedRow: code.shortenedRow))
        case .diff(let diff):
            result.content = .diff(.init(rows: diff.rows.map { .init(mark: $0.mark, number: $0.number, text: reviewText($0.text)) },
                added: diff.added, removed: diff.removed, rowCount: diff.rowCount, full: reviewText(diff.full),
                shortenedRow: diff.shortenedRow))
        }
        result.prepareFullReview(subject: subject)
        result.completeText = nil
        return result
    }

    static func reviewText(_ text: String) -> String { ApprovalTextSanitizer.shown(text, forReview: true) }

    private mutating func prepareFullReview(subject: ApprovalSubject?) {
        let hidesArguments = arguments.count > Self.maximumArgumentRows || arguments.contains { $0.completeValue != nil }
        let visibleText: String
        let isDiff: Bool
        let clippedContent: Bool
        switch content {
        case .none: (visibleText, isDiff, clippedContent) = ("", false, false)
        case .commandLine(let text), .text(let text): (visibleText, isDiff, clippedContent) = (text, false, false)
        case .list(let items): (visibleText, isDiff, clippedContent) = (items.joined(separator: "\n"), false, false)
        case .code(let code): (visibleText, isDiff, clippedContent) = (code.full, false, code.folds)
        case .diff(let diff): (visibleText, isDiff, clippedContent) = (diff.full, true, diff.folds)
        }
        let shortenedSubline = subline.map { ApprovalDetailReader.bounded($0, characters: 140, lines: 2) }
        let hidesSubline = shortenedSubline != subline
        guard hidesArguments || clippedContent || completeText != nil || hidesSubline else { return }

        var sections: [String] = []
        if hidesSubline, let subline {
            sections.append(subline)
            self.subline = shortenedSubline
        }
        if hidesArguments, case .mcpTool(_, _, _, let values) = subject,
           let json = ApprovalArgumentReader.encoded(.object(values), formatted: true) {
            sections.append(json)
        } else if !arguments.isEmpty {
            sections.append(arguments.map { "\($0.name): \($0.completeValue ?? $0.value)" }.joined(separator: "\n"))
        }
        let value = completeText.map(Self.reviewText) ?? visibleText
        if !value.isEmpty { sections.append(value) }
        let text = sections.joined(separator: "\n\n")
        fullReview = FullReview(text: text, isDiff: isDiff,
            styling: PreparedTranscriptDetail(text: text, monospaced: true, styling: isDiff ? .diff : .plain))
    }

    /// The request's own fields: the same sentence in every language,
    /// whatever its title says.
    private static func typed(_ subject: ApprovalSubject, detail: String, styling: FileChangeApprovalDetail.Styling?,
                              protected: Bool) -> ApprovalPresentation {
        switch subject {
        case .mcpLaunch(let server, let command, let environment):
            let paragraphs = ApprovalDetailReader.fields(detail).paragraphs
                .filter { $0 != MCPApprovalPresentationPolicy.supportedFeatures }.joined(separator: " ")
            var result = ApprovalPresentation(kind: .mcpLaunch,
                sentence: String(localized: "LLMmini wants to start \(server).", bundle: ApprovalPresentation.bundle),
                subline: String(localized: "MCP server · runs with your Mac user permissions", bundle: ApprovalPresentation.bundle),
                note: paragraphs.isEmpty ? nil : paragraphs,
                content: .commandLine(ApprovalDetailReader.commandLine(command)), mainTitle: allow)
            // Every variable the server starts with, by name; see MCPLaunchEnvironment.
            result.arguments = MCPLaunchEnvironment.rows(environment)
            return result
        case .mcpTool(let server, let tool, let title, let arguments):
            let shown = title ?? tool
            var result = ApprovalPresentation(kind: .mcpTool,
                sentence: String(localized: "\(server) wants to use \(shown).", bundle: ApprovalPresentation.bundle),
                subline: nil, mainTitle: allow)
            let (rows, code, completeCode) = ApprovalArgumentReader.read(values: arguments)
            result.arguments = rows
            result.completeText = completeCode
            if let code {
                result.content = .code(code)
                result.subline = lineCountText(code.lineCount) + " · "
                    + ByteCountFormatter.string(fromByteCount: Int64(code.full.utf8.count + code.omittedBytes), countStyle: .file)
                if code.omittedBytes > 0 {
                    result.omissionNote = String(localized: "Showing the first \(ByteCountFormatter.string(fromByteCount: Int64(code.full.utf8.count), countStyle: .file)); \(ByteCountFormatter.string(fromByteCount: Int64(code.omittedBytes), countStyle: .file)) more is not shown.", bundle: ApprovalPresentation.bundle)
                }
            }
            return result
        case .file(let path, let creates):
            return file(path: path, creates: creates, detail: detail, styling: styling, protected: protected)
        case .program(let name, let command, let checks):
            let (fields, _) = ApprovalDetailReader.fields(detail)
            let steps = ApprovalDetailReader.bullets(detail)
            let explanation = ApprovalDetailReader.freeLines(detail).filter { !$0.hasPrefix("• ") }.joined(separator: " ")
            let line = ApprovalDetailReader.commandLine(command)
            var result = ApprovalPresentation(kind: checks ? .appCheck : .appLaunch,
                sentence: checks ? String(localized: "The agent wants to open and check \(name).", bundle: ApprovalPresentation.bundle)
                    : String(localized: "The agent wants to open \(name) and look at its window.", bundle: ApprovalPresentation.bundle),
                subline: fields["Workspace"].map { String(localized: "Runs as your Mac user · started from \(ApprovalDetailReader.folderName(ApprovalDetailReader.unescaped($0)))", bundle: ApprovalPresentation.bundle) },
                note: explanation.isEmpty ? nil : explanation,
                content: steps.isEmpty ? .commandLine(line) : .list(steps), mainTitle: allow)
            if !steps.isEmpty { result.arguments = [ApprovalArgument(name: String(localized: "Program", bundle: ApprovalPresentation.bundle), value: line)] }
            return result
        case .progressNote(let path):
            var result = progress(title: "", detail: detail)
            result.subline = path
            return result
        }
    }

    /// A request without fields: read from its title and its detail text.
    private static func parsed(scope: ApprovalScope, title: String, detail: String,
                               policyRequest: WorkspaceAccessPolicy.Request?,
                               fullDetailStyling: FileChangeApprovalDetail.Styling?) -> ApprovalPresentation {
        var result: ApprovalPresentation
        switch scope {
        case .mcpExecution:
            result = mcp(title: title, detail: detail)
        case .commandExecution:
            result = command(title: title, detail: detail)
        case .fileMutation:
            result = file(title: title, detail: detail, styling: fullDetailStyling,
                          protected: policyRequest == .protectedFileWrite)
        case .structuredMemoryMutation:
            result = memory(title: title, detail: detail)
        case .computerUse:
            result = computer(title: title, detail: detail)
        case .scheduledTask:
            result = schedule(title: title, detail: detail, cancelling: policyRequest == .scheduledTaskCancellation)
        case .projectMemoryMutation:
            result = progress(title: title, detail: detail)
        case .gitRead, .gitMutation:
            result = other(title: title, detail: detail)
        }
        return result
    }
}

// MARK: - Kinds

private extension ApprovalPresentation {
    static var allow: String { String(localized: "Allow", bundle: ApprovalPresentation.bundle) }

    static func mcp(title: String, detail: String) -> ApprovalPresentation {
        let (fields, paragraphs) = ApprovalDetailReader.fields(detail)
        let server = fields["Server"].map(ApprovalDetailReader.unescaped) ?? String(localized: "An MCP server", bundle: ApprovalPresentation.bundle)
        if let tool = fields["Tool"].map(ApprovalDetailReader.unescaped) {
            var result = ApprovalPresentation(kind: .mcpTool,
                sentence: String(localized: "\(server) wants to use \(tool).", bundle: ApprovalPresentation.bundle),
                subline: nil, mainTitle: allow)
            if let raw = fields["Arguments"] {
                let (arguments, code) = ApprovalArgumentReader.read(raw)
                result.arguments = arguments
                if let code {
                    result.content = .code(code)
                    result.subline = lineCountText(code.lineCount)
                }
            }
            return result
        }
        guard let executable = fields["Executable"] else { return other(title: title, detail: detail) }
        let arguments = fields["Arguments"].map(ApprovalDetailReader.launchArguments) ?? []
        let line = ApprovalDetailReader.commandLine([ApprovalDetailReader.unescaped(executable)] + arguments)
        let note = paragraphs.filter { $0 != MCPApprovalPresentationPolicy.supportedFeatures }.joined(separator: " ")
        return ApprovalPresentation(kind: .mcpLaunch,
            sentence: String(localized: "LLMmini wants to start \(server).", bundle: ApprovalPresentation.bundle),
            subline: String(localized: "MCP server · runs with your Mac user permissions", bundle: ApprovalPresentation.bundle),
            note: note.isEmpty ? nil : note, content: .commandLine(line), mainTitle: allow)
    }

    static func command(title: String, detail: String) -> ApprovalPresentation {
        let (fields, paragraphs) = ApprovalDetailReader.fields(detail)
        if let program = fields["Program"] {
            // A program the agent opens and looks at (and maybe checks).
            let name = ApprovalDetailReader.launchName(title: title, program: program)
            let checks = ApprovalDetailReader.isCheckTitle(title)
            let rawArguments = fields["Arguments"]
            let arguments = rawArguments.map { $0.hasPrefix("\"")
                ? ApprovalDetailReader.launchArguments($0) : [ApprovalDetailReader.unescaped($0)] } ?? []
            let line = ApprovalDetailReader.commandLine([ApprovalDetailReader.unescaped(program)] + arguments)
            let steps = ApprovalDetailReader.bullets(detail)
            let explanation = ApprovalDetailReader.freeLines(detail).filter { !$0.hasPrefix("• ") }
                .joined(separator: " ")
            return ApprovalPresentation(kind: checks ? .appCheck : .appLaunch,
                sentence: checks ? String(localized: "The agent wants to open and check \(name).", bundle: ApprovalPresentation.bundle)
                    : String(localized: "The agent wants to open \(name) and look at its window.", bundle: ApprovalPresentation.bundle),
                subline: fields["Workspace"].map { String(localized: "Runs as your Mac user · started from \(ApprovalDetailReader.folderName(ApprovalDetailReader.unescaped($0)))", bundle: ApprovalPresentation.bundle) },
                note: explanation.isEmpty ? nil : explanation,
                content: steps.isEmpty ? .commandLine(line) : .list(steps),
                mainTitle: allow)
                .withCommandLine(steps.isEmpty ? nil : line)
        }
        guard let command = fields["Command"], fields["Workspace"] != nil, fields["Operation"] == nil else {
            return other(title: title, detail: detail)
        }
        let workspace = ApprovalDetailReader.unescaped(fields["Workspace"] ?? "")
        let directory = fields["Working directory"].flatMap { $0 == "." ? nil : ApprovalDetailReader.unescaped($0) }
            .map { $0.hasPrefix("/") ? $0 : (workspace as NSString).appendingPathComponent($0) }
        var notes: [String] = []
        if let risk = fields["Risk"] {
            if risk == TerminalToolbox.hostLevelApprovalRisk {
                notes.append(String(localized: "Host-level process execution as this Mac user. The command can read and change files outside the project, use the network and start programs.", bundle: ApprovalPresentation.bundle))
            } else {
                notes.append(ApprovalDetailReader.sentenceCase(risk))
            }
        }
        notes += ApprovalDetailReader.freeLines(detail).filter { $0 != "Stdin is closed and output is bounded." }
        notes += paragraphs
        return ApprovalPresentation(kind: .command,
            sentence: String(localized: "The agent wants to run a command in \(ApprovalDetailReader.folderName(workspace)).", bundle: ApprovalPresentation.bundle),
            subline: String(localized: "One command · \(ApprovalDetailReader.abbreviatingHome(directory ?? workspace))", bundle: ApprovalPresentation.bundle),
            note: notes.isEmpty ? nil : notes.joined(separator: " "),
            content: .commandLine(ApprovalDetailReader.unescaped(command)), mainTitle: allow)
    }

    static func file(title: String, detail: String, styling: FileChangeApprovalDetail.Styling?,
                     protected: Bool) -> ApprovalPresentation {
        guard let target = ApprovalDetailReader.fileTarget(title) else { return other(title: title, detail: detail) }
        return file(path: target.path, creates: target.creates, detail: detail, styling: styling, protected: protected)
    }

    static func file(path: String, creates: Bool, detail: String, styling: FileChangeApprovalDetail.Styling?,
                     protected: Bool) -> ApprovalPresentation {
        let target = (path: path, creates: creates)
        let name = (target.path as NSString).lastPathComponent
        var result: ApprovalPresentation
        if styling == .diff, let diff = ApprovalDiffReader.read(detail) {
            result = ApprovalPresentation(kind: .fileChange,
                sentence: String(localized: "The agent wants to change \(name).", bundle: ApprovalPresentation.bundle),
                subline: target.path + " · " + String(localized: "\(diff.added) added, \(diff.removed) removed", bundle: ApprovalPresentation.bundle),
                content: .diff(diff), mainTitle: allow)
        } else {
            let code = ApprovalCodeReader.read(detail)
            result = ApprovalPresentation(kind: target.creates ? .fileCreate : .fileChange,
                sentence: target.creates ? String(localized: "The agent wants to create \(name).", bundle: ApprovalPresentation.bundle)
                    : String(localized: "The agent wants to change \(name).", bundle: ApprovalPresentation.bundle),
                subline: target.path + " · " + lineCountText(code.lineCount),
                content: .code(code), mainTitle: allow)
        }
        if protected {
            result.kind = .protectedFile
            result.note = String(localized: "This file can change what later commands and runs do, so it asks in every access mode.", bundle: ApprovalPresentation.bundle)
        }
        return result
    }

    static func memory(title: String, detail: String) -> ApprovalPresentation {
        let (fields, _) = ApprovalDetailReader.fields(detail)
        let forgets = detail.hasPrefix("Delete ")
        let fact = ApprovalDetailReader.block(after: forgets ? "Fact to delete:" : "Fact:", in: detail)
            .map(ApprovalDetailReader.unescaped)
        guard let fact else { return other(title: title, detail: detail) }
        let place = [fields["Scope"], fields["Storage"]].compactMap { $0 }.joined(separator: " · ")
        let note = ApprovalDetailReader.freeLines(detail).first { $0.hasPrefix("This can affect") }
        return ApprovalPresentation(kind: forgets ? .memoryForget : .memoryRemember,
            sentence: forgets ? String(localized: "The agent wants to forget a fact.", bundle: ApprovalPresentation.bundle)
                : String(localized: "The agent wants to remember a fact.", bundle: ApprovalPresentation.bundle),
            subline: place.isEmpty ? nil : place, note: note,
            content: .text(ApprovalDetailReader.bounded(fact)),
            mainTitle: forgets ? String(localized: "Forget", bundle: ApprovalPresentation.bundle) : String(localized: "Remember", bundle: ApprovalPresentation.bundle))
            .withCompleteText(fact)
    }

    static func computer(title: String, detail: String) -> ApprovalPresentation {
        let (fields, _) = ApprovalDetailReader.fields(detail)
        guard let target = fields["Target"] else { return other(title: title, detail: detail) }
        let window = ApprovalDetailReader.unescaped(target)
        let element = fields["Element"].map(ApprovalDetailReader.element)
        let elementTitle = element?.title ?? ""
        let place = String(localized: "Selected window only", bundle: ApprovalPresentation.bundle)
        if let text = fields["Exact text"] {
            return ApprovalPresentation(kind: .computerText,
                sentence: String(localized: "The agent wants to type into “\(elementTitle)” in \(window).", bundle: ApprovalPresentation.bundle),
                subline: [place, element?.role].compactMap { $0 }.joined(separator: " · "),
                content: .text(ApprovalDetailReader.bounded(ApprovalDetailReader.unescaped(text))), mainTitle: allow)
                .withCompleteText(ApprovalDetailReader.unescaped(text))
        }
        if let action = fields["Action"] {
            let sentence: String
            switch ComputerAXAction(rawValue: action) {
            case .confirm?: sentence = String(localized: "The agent wants to confirm “\(elementTitle)” in \(window).", bundle: ApprovalPresentation.bundle)
            case .increment?: sentence = String(localized: "The agent wants to increase “\(elementTitle)” in \(window).", bundle: ApprovalPresentation.bundle)
            case .decrement?: sentence = String(localized: "The agent wants to decrease “\(elementTitle)” in \(window).", bundle: ApprovalPresentation.bundle)
            case .press?, nil: sentence = String(localized: "The agent wants to press “\(elementTitle)” in \(window).", bundle: ApprovalPresentation.bundle)
            }
            return ApprovalPresentation(kind: .computerAction, sentence: sentence,
                subline: [place, element?.role].compactMap { $0 }.joined(separator: " · "), mainTitle: allow)
        }
        let note = ApprovalDetailReader.freeLines(detail).joined(separator: " ")
        return ApprovalPresentation(kind: .computerRead,
            sentence: String(localized: "The agent wants to read the \(window) window.", bundle: ApprovalPresentation.bundle),
            subline: place, note: note.isEmpty ? nil : note, mainTitle: allow)
    }

    static func schedule(title: String, detail: String, cancelling: Bool) -> ApprovalPresentation {
        let (fields, _) = ApprovalDetailReader.fields(detail)
        let free = ApprovalDetailReader.freeLines(detail)
        let when = [fields["First run"] ?? fields["Next run"], fields["Repeats"], fields["Runs in"]]
            .compactMap { $0 }.joined(separator: " · ")
        if cancelling {
            let name = ApprovalDetailReader.quoted(in: title) ?? fields["Task"] ?? ""
            return ApprovalPresentation(kind: .scheduleCancel,
                sentence: String(localized: "The agent wants to cancel “\(ApprovalDetailReader.unescaped(name))”.", bundle: ApprovalPresentation.bundle),
                subline: when.isEmpty ? nil : when, note: free.first,
                mainTitle: String(localized: "Cancel task", bundle: ApprovalPresentation.bundle))
        }
        let name = fields["Task"] ?? ApprovalDetailReader.quoted(in: title) ?? ""
        let instructions = ApprovalDetailReader.block(after: "Instructions:", in: detail).map(ApprovalDetailReader.unescaped)
        return ApprovalPresentation(kind: .schedule,
            sentence: String(localized: "The agent wants to schedule “\(ApprovalDetailReader.unescaped(name))”.", bundle: ApprovalPresentation.bundle),
            subline: when.isEmpty ? nil : when, note: free.first,
            content: instructions.map { .text(ApprovalDetailReader.bounded($0)) } ?? .none,
            mainTitle: String(localized: "Schedule", bundle: ApprovalPresentation.bundle))
            .withCompleteText(instructions)
    }

    static func progress(title: String, detail: String) -> ApprovalPresentation {
        ApprovalPresentation(kind: .projectProgress,
            sentence: String(localized: "Keep a short progress note for this project?", bundle: ApprovalPresentation.bundle),
            subline: ApprovalDetailReader.markdownPath(in: title),
            note: String(localized: "It helps later sessions pick up where this one stopped. The rest of AGENTS.md stays as it is; deleting a chat does not delete this file.", bundle: ApprovalPresentation.bundle),
            mainTitle: String(localized: "Keep progress", bundle: ApprovalPresentation.bundle),
            declineTitle: String(localized: "Not in this project", bundle: ApprovalPresentation.bundle), offersMenu: false)
    }

    /// A request this reader does not know: its own title, its detail as it is.
    static func other(title: String, detail: String) -> ApprovalPresentation {
        let (fields, paragraphs) = ApprovalDetailReader.fields(detail)
        let free = ApprovalDetailReader.freeLines(detail) + paragraphs
        var result = ApprovalPresentation(kind: .other, sentence: title, subline: nil, mainTitle: allow)
        if fields.isEmpty {
            result.content = .code(ApprovalCodeReader.read(detail))
        } else {
            result.arguments = ApprovalDetailReader.orderedFields(detail).map {
                let preview = ApprovalDetailReader.bounded($0.value)
                return ApprovalArgument(name: $0.name, value: preview, completeValue: preview == $0.value ? nil : $0.value)
            }
            result.note = free.isEmpty ? nil : free.joined(separator: " ")
            result.completeText = detail
        }
        return result
    }

    static func lineCountText(_ count: Int) -> String {
        String(localized: "\(count) lines", bundle: ApprovalPresentation.bundle)
    }

    func withCommandLine(_ line: String?) -> ApprovalPresentation {
        guard let line else { return self }
        var copy = self
        copy.arguments = [ApprovalArgument(name: String(localized: "Program", bundle: ApprovalPresentation.bundle), value: line)]
        return copy
    }

    func withCompleteText(_ text: String?) -> ApprovalPresentation {
        guard let text, ApprovalDetailReader.bounded(text) != text else { return self }
        var copy = self
        copy.completeText = text
        return copy
    }
}

// MARK: - Reading the detail a request carries

/// The requesting code writes its detail as "Name: value" lines, free
/// sentences and, after a blank line, paragraphs. These readers take it apart
/// again without assuming more than that shape.
enum ApprovalDetailReader {
    /// Names the detail writers use; a line that starts with one of them is a field.
    static let fieldNames: Set<String> = [
        "Server", "Executable", "Arguments", "Tool", "Workspace", "Working directory", "Command", "Risk",
        "Program", "Target", "Element", "Action", "Exact text", "Scope", "Storage", "Memory ID",
        "Task", "First run", "Next run", "Repeats", "Runs in", "Operation", "Variables",
    ]

    /// The fields of the first block and the paragraphs after its first blank line.
    static func fields(_ detail: String) -> (fields: [String: String], paragraphs: [String]) {
        var fields: [String: String] = [:]
        for field in orderedFields(detail) where fields[field.name] == nil { fields[field.name] = field.value }
        return (fields, paragraphs(detail))
    }

    static func orderedFields(_ detail: String) -> [(name: String, value: String)] {
        firstBlock(detail).compactMap { line in
            guard let colon = line.range(of: ": ") else { return nil }
            let name = String(line[..<colon.lowerBound])
            guard fieldNames.contains(name) else { return nil }
            return (name, String(line[colon.upperBound...]))
        }
    }

    /// Lines of the first block that are not fields: sentences such as "This can affect future chats."
    static func freeLines(_ detail: String) -> [String] {
        firstBlock(detail).filter { line in
            guard !line.isEmpty else { return false }
            if let colon = line.range(of: ": "), fieldNames.contains(String(line[..<colon.lowerBound])) { return false }
            if line.hasSuffix(":") { return false }
            return !(line.hasSuffix(" structured memory"))
        }
    }

    static func bullets(_ detail: String) -> [String] {
        detail.split(separator: "\n", omittingEmptySubsequences: true).map(String.init)
            .filter { $0.hasPrefix("• ") }.map { unescaped(String($0.dropFirst(2))) }
    }

    /// The text after a line such as "Fact:" up to the end of the detail.
    static func block(after header: String, in detail: String) -> String? {
        guard let range = detail.range(of: "\n" + header + "\n") ?? (detail.hasPrefix(header + "\n")
            ? detail.range(of: header + "\n") : nil) else { return nil }
        return String(detail[range.upperBound...])
    }

    private static func firstBlock(_ detail: String) -> [String] {
        let head = detail.prefix(64 * 1024)
        let block = head.range(of: "\n\n").map { head[..<$0.lowerBound] } ?? head
        return block.split(separator: "\n", omittingEmptySubsequences: false).map(String.init)
    }

    private static func paragraphs(_ detail: String) -> [String] {
        let head = detail.prefix(64 * 1024)
        guard let range = head.range(of: "\n\n") else { return [] }
        return head[range.upperBound...].components(separatedBy: "\n\n")
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty && !$0.hasSuffix(":") && !$0.contains(":\n") }
    }

    /// Undoes `ApprovalTextSanitizer.escaped`: `\\`, `\n`, `\r`, `\t` and `\u{XXXX}`.
    static func unescaped(_ text: String) -> String {
        guard text.contains("\\") else { return text }
        var result = ""
        result.reserveCapacity(text.utf8.count)
        var iterator = Array(text.unicodeScalars)[...]
        while let scalar = iterator.popFirst() {
            guard scalar == "\\", let next = iterator.first else { result.unicodeScalars.append(scalar); continue }
            switch next {
            case "\\": result.append("\\"); iterator.removeFirst()
            case "n": result.append("\n"); iterator.removeFirst()
            case "r": result.append("\r"); iterator.removeFirst()
            case "t": result.append("\t"); iterator.removeFirst()
            case "u":
                let rest = String(String.UnicodeScalarView(iterator.prefix(9)))
                if rest.hasPrefix("u{"), let close = rest.firstIndex(of: "}"),
                   let value = UInt32(rest[rest.index(rest.startIndex, offsetBy: 2)..<close], radix: 16),
                   let decoded = Unicode.Scalar(value) {
                    result.unicodeScalars.append(decoded)
                    iterator.removeFirst(rest.distance(from: rest.startIndex, to: close) + 1)
                } else { result.append("\\") }
            default: result.append("\\")
            }
        }
        return result
    }

    /// Quote each argv element as a shell literal, including the executable.
    static func commandLine(_ parts: [String]) -> String {
        parts.map { "'" + $0.replacingOccurrences(of: "'", with: "'\\''") + "'" }.joined(separator: " ")
    }

    /// Decode the separately quoted argument fields written by the provider.
    static func launchArguments(_ text: String) -> [String] {
        var parts: [String] = []
        var current = "", inQuote = false, escaping = false, any = false
        for character in text {
            if escaping { current.append(character == "\"" ? "\"" : "\\"); if character != "\"" { current.append(character) }; escaping = false; continue }
            switch character {
            case "\\" where inQuote: escaping = true
            case "\"": inQuote.toggle(); any = true
            case " " where !inQuote:
                if any || !current.isEmpty { parts.append(current); current = ""; any = false }
            default: current.append(character)
            }
        }
        if any || !current.isEmpty { parts.append(current) }
        return parts.map(unescaped)
    }

    static func abbreviatingHome(_ path: String) -> String {
        let home = NSHomeDirectory()
        guard !home.isEmpty, path == home || path.hasPrefix(home + "/") else { return path }
        return "~" + path.dropFirst(home.count)
    }

    static func folderName(_ path: String) -> String {
        let name = (path as NSString).lastPathComponent
        return name.isEmpty ? path : name
    }

    static func sentenceCase(_ text: String) -> String {
        guard let first = text.first else { return text }
        return first.uppercased() + text.dropFirst()
    }

    /// "Create file X?", "Overwrite file X?", "Edit file X?", "Replace lines a-b of X?".
    static func fileTarget(_ title: String) -> (path: String, creates: Bool)? {
        guard title.hasSuffix("?") else { return nil }
        let body = String(title.dropLast())
        for (prefix, creates) in [("Create file ", true), ("Overwrite file ", false), ("Edit file ", false)]
        where body.hasPrefix(prefix) {
            return (String(body.dropFirst(prefix.count)), creates)
        }
        if body.hasPrefix("Replace lines "), let of = body.range(of: " of ") {
            return (String(body[of.upperBound...]), false)
        }
        return nil
    }

    /// The program's name from "Launch X?" or the check title, else the program's file name.
    static func launchName(title: String, program: String) -> String {
        if let name = checkName(title) { return name }
        if title.hasPrefix("Launch "), title.hasSuffix("?") {
            return unescaped(String(title.dropFirst("Launch ".count).dropLast()))
        }
        return ((program as NSString).lastPathComponent as NSString).deletingPathExtension
    }

    static func isCheckTitle(_ title: String) -> Bool { checkName(title) != nil }

    private static func checkName(_ title: String) -> String? {
        let marker = "LLMMINIAPPROVALNAME"
        let template = AppVerificationPolicy.approvalTitle(marker)
        guard let range = template.range(of: marker) else { return nil }
        let prefix = template[..<range.lowerBound], suffix = template[range.upperBound...]
        guard title.hasPrefix(prefix), title.hasSuffix(suffix), title.count > prefix.count + suffix.count else { return nil }
        return unescaped(String(title.dropFirst(prefix.count).dropLast(suffix.count)))
    }

    /// "role — title" of a Computer Use element.
    static func element(_ value: String) -> (role: String, title: String) {
        guard let range = value.range(of: " — ") else { return (unescaped(value), "") }
        return (unescaped(String(value[..<range.lowerBound])), unescaped(String(value[range.upperBound...])))
    }

    static func quoted(in title: String) -> String? {
        guard let open = title.firstIndex(of: "“"), let close = title.lastIndex(of: "”"), open < close else { return nil }
        return String(title[title.index(after: open)..<close])
    }

    static func markdownPath(in title: String) -> String? {
        title.split(separator: " ").map { $0.trimmingCharacters(in: CharacterSet(charactersIn: "?,!¿¡«»“”\"")) }
            .first { $0.hasSuffix(".md") && $0.contains("/") }
    }

    /// A value a reader can take in: a few lines, a few hundred characters.
    static func bounded(_ text: String, characters: Int = ApprovalPresentation.maximumValueCharacters,
                        lines: Int = ApprovalPresentation.maximumValueLines) -> String {
        var result = Substring(text.prefix(characters))
        var cut = result.count < text.count
        var newlines = 0
        if let index = result.utf8.firstIndex(where: { byte in
            if byte == 0x0A { newlines += 1 }
            return newlines >= lines
        }) {
            let end = index > result.utf8.startIndex && result.utf8[result.utf8.index(before: index)] == 0x0D
                ? result.utf8.index(before: index) : index
            result = result[..<end]; cut = true
        }
        return cut ? String(result) + " …" : String(result)
    }
}

// MARK: - Code and diffs

enum ApprovalCodeReader {
    /// The whole value's true line count, its text kept up to `keeping` bytes
    /// (cut at a line, or at a character when one line is longer).
    static func read(whole text: String, keeping limit: Int) -> ApprovalCode {
        guard text.utf8.count > limit else { return read(text) }
        var end = text.utf8.index(text.utf8.startIndex, offsetBy: limit)
        while end > text.startIndex, end < text.endIndex, text.utf8[end] & 0xC0 == 0x80 { end = text.utf8.index(before: end) }
        var kept = String(decoding: text.utf8[..<end], as: UTF8.self)
        if let newline = kept.utf8.lastIndex(of: 0x0A), kept.utf8.distance(from: newline, to: kept.utf8.endIndex) < 4096 {
            let end = newline > kept.utf8.startIndex && kept.utf8[kept.utf8.index(before: newline)] == 0x0D
                ? kept.utf8.index(before: newline) : newline
            kept = String(decoding: kept.utf8[..<end], as: UTF8.self)
        }
        let shown = read(kept)
        return ApprovalCode(head: shown.head, lineCount: lineCount(text), full: kept,
                            omittedBytes: text.utf8.count - kept.utf8.count, shortenedRow: shown.shortenedRow)
    }

    static func read(_ text: String) -> ApprovalCode {
        let count = lineCount(text)
        var head: [String] = []
        var shortenedRow = false
        var start = text.startIndex
        while head.count < ApprovalPresentation.foldedLines, start < text.utf8.endIndex {
            let end = text.utf8[start...].firstIndex(of: 0x0A) ?? text.utf8.endIndex
            let line = String(decoding: text.utf8[start..<end], as: UTF8.self)
            if needsHorizontalDisclosure(line) { shortenedRow = true }
            head.append(String(line.prefix(ApprovalPresentation.maximumLineCharacters)))
            start = end < text.utf8.endIndex ? text.utf8.index(after: end) : end
        }
        if head.isEmpty { head = [""] }
        // A trailing line break does not make one more line.
        return ApprovalCode(head: head, lineCount: max(head.count, count), full: text, shortenedRow: shortenedRow)
    }

    /// Conservative width check for a four-line preview, including wide
    /// graphemes, visible escapes and tab stops.
    static func needsHorizontalDisclosure(_ line: String) -> Bool {
        line.utf8.count > 96 || line.utf8.contains(0x09)
            || ApprovalPresentation.reviewText(line).utf8.count > 96
    }

    static func lineCount(_ text: String) -> Int {
        guard !text.isEmpty else { return 1 }
        var lines = 1
        for byte in text.utf8 where byte == 0x0A { lines += 1 }
        if text.utf8.last == 0x0A { lines -= 1 }
        return max(1, lines)
    }
}

enum ApprovalDiffReader {
    /// Rows of a unified diff, file headers left out; nil when it is not one.
    static func read(_ text: String) -> ApprovalDiff? {
        var rows: [ApprovalDiff.Row] = []
        var added = 0, removed = 0, rowCount = 0
        var shortenedRow = false
        var oldLine = 0, newLine = 0, sawHunk = false, numbered = true
        for bytes in text.utf8.split(separator: 0x0A, omittingEmptySubsequences: false) {
            let line = String(decoding: bytes, as: UTF8.self)[...]
            if line.hasPrefix("@@") {
                sawHunk = true
                let label: String
                if let numbers = hunkStarts(line) {
                    oldLine = numbers.old; newLine = numbers.new; numbered = true
                    label = rowCount == 0 && newLine > 1 ? String(localized: "\(newLine - 1) unchanged lines", bundle: ApprovalPresentation.bundle) : "⋯"
                } else {
                    // A replacement block names its own lines ("@@ lines 4-9 @@").
                    numbered = false
                    label = line.trimmingCharacters(in: CharacterSet(charactersIn: "@ "))
                }
                let row = ApprovalDiff.Row(mark: .gap, number: nil, text: label)
                rowCount += 1
                if rows.count < ApprovalPresentation.foldedLines { rows.append(row) }
                continue
            }
            guard sawHunk else { continue }
            let row: ApprovalDiff.Row
            let keep = rows.count < ApprovalPresentation.foldedLines
            let text = line.first == "+" || line.first == "-" || line.first == " " ? line.dropFirst() : line
            let body = keep ? String(text.prefix(ApprovalPresentation.maximumLineCharacters)) : ""
            if keep, ApprovalCodeReader.needsHorizontalDisclosure(String(text)) { shortenedRow = true }
            switch line.first {
            case "+": row = .init(mark: .added, number: numbered ? newLine : nil, text: body); newLine += 1; added += 1
            case "-": row = .init(mark: .removed, number: numbered ? oldLine : nil, text: body); oldLine += 1; removed += 1
            case " ": row = .init(mark: .context, number: numbered ? newLine : nil, text: body); newLine += 1; oldLine += 1
            case "\\": continue
            default:
                if line.isEmpty { continue }
                row = .init(mark: .context, number: nil, text: body)
            }
            rowCount += 1
            if rows.count < ApprovalPresentation.foldedLines { rows.append(row) }
        }
        guard sawHunk else { return nil }
        return ApprovalDiff(rows: rows, added: added, removed: removed, rowCount: rowCount, full: text, shortenedRow: shortenedRow)
    }

    /// "@@ -12,5 +12,6 @@": where the hunk starts in the old and the new file.
    private static func hunkStarts(_ line: Substring) -> (old: Int, new: Int)? {
        let parts = line.split(separator: " ")
        guard parts.count >= 3, parts[1].hasPrefix("-"), parts[2].hasPrefix("+"),
              let old = Int(parts[1].dropFirst().prefix { $0.isNumber }),
              let new = Int(parts[2].dropFirst().prefix { $0.isNumber }) else { return nil }
        return (old, new)
    }
}

// MARK: - MCP arguments

/// MCP arguments arrive as sorted JSON, cut at a byte limit and escaped for
/// the approval. They are read back as "name  value" lines; the longest
/// multi-line string is shown as code.
enum ApprovalArgumentReader {
    static func read(_ escapedJSON: String) -> (arguments: [ApprovalArgument], code: ApprovalCode?) {
        let json = ApprovalDetailReader.unescaped(escapedJSON)
        var scanner = TolerantJSONScanner(json)
        guard let members = scanner.objectMembers() else {
            let preview = ApprovalDetailReader.bounded(json)
            return ([ApprovalArgument(name: String(localized: "Arguments", bundle: ApprovalPresentation.bundle),
                value: preview, completeValue: preview == json ? nil : json)], nil)
        }
        let codeIndex = members.indices
            .filter { if case .string(let text, _) = members[$0].value { return text.utf8.contains(0x0A) } else { return false } }
            .max { lhs, rhs in members[lhs].value.length < members[rhs].value.length }
        var arguments: [ApprovalArgument] = []
        var code: ApprovalCode?
        for (index, member) in members.enumerated() {
            if index == codeIndex, case .string(let text, let cut) = member.value {
                let kept = cut && text.hasSuffix("…") ? String(text.dropLast()) : text
                code = ApprovalCodeReader.read(cut ? kept + "\n…" : kept)
                if members.count > 1 { arguments.append(ApprovalArgument(name: member.name, value: lineCount(code!))) }
                continue
            }
            let preview = member.value.display
            let complete = member.value.complete
            arguments.append(ApprovalArgument(name: member.name, value: preview, completeValue: preview == complete ? nil : complete))
        }
        return (arguments, code)
    }

    /// The call's own values: nothing cut but what the window bounds, and it says so.
    static func read(values: [String: JSONValue]) -> (arguments: [ApprovalArgument], code: ApprovalCode?, completeCode: String?) {
        let keys = values.keys.sorted()
        let codeKey = keys.filter { if case .string(let text) = values[$0]! { return text.utf8.contains(0x0A) } else { return false } }
            .max { lhs, rhs in
                guard case .string(let left) = values[lhs]!, case .string(let right) = values[rhs]! else { return false }
                return left.utf8.count < right.utf8.count
            }
        var arguments: [ApprovalArgument] = []
        var code: ApprovalCode?
        var completeCode: String?
        for key in keys {
            let value = values[key]!
            if key == codeKey, case .string(let text) = value {
                code = ApprovalCodeReader.read(whole: text, keeping: ApprovalPresentation.maximumCodeBytes)
                arguments.append(ApprovalArgument(name: key, value: lineCount(code!)))
                if code!.omittedBytes > 0 { completeCode = text }
                continue
            }
            let text = display(value)
            let preview = boundedDisplay(text)
            arguments.append(ApprovalArgument(name: key, value: preview, completeValue: text == preview ? nil : text))
        }
        return (arguments, code, completeCode)
    }

    /// The serialized text shown when the entire value is inspected.
    static func display(_ value: JSONValue) -> String {
        let text: String
        switch value {
        case .string(let string): text = string
        case .null: text = "null"
        case .bool(let bool): text = bool ? "true" : "false"
        case .int(let int): text = String(int)
        case .double(let double): text = String(double)
        case .array, .object:
            return encoded(value) ?? ""
        }
        return ApprovalPresentation.reviewText(text)
    }

    static func encoded(_ value: JSONValue, formatted: Bool = false) -> String? {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        if formatted { encoder.outputFormatting.insert(.prettyPrinted) }
        return (try? encoder.encode(value)).map {
            ApprovalTextSanitizer.shown(String(decoding: $0, as: UTF8.self), forReview: true, json: true)
        }
    }

    private static func boundedDisplay(_ text: String) -> String {
        let shown = ApprovalDetailReader.bounded(text)
        guard shown != text else { return text }
        let kept = shown.hasSuffix(" …") ? shown.dropLast(2) : Substring(shown)
        let left = text.count - kept.count
        return kept + " … " + String(localized: "(\(left) more characters)", bundle: ApprovalPresentation.bundle)
    }

    private static func lineCount(_ code: ApprovalCode) -> String {
        String(localized: "\(code.lineCount) lines, below", bundle: ApprovalPresentation.bundle)
    }
}

/// Reads a JSON object member by member and keeps what it has when the text
/// ends early (an approval keeps only the first 8 KB of the arguments).
struct TolerantJSONScanner {
    enum Value: Equatable {
        case string(String, cut: Bool)
        case raw(String, cut: Bool)

        var length: Int {
            switch self { case .string(let text, _), .raw(let text, _): text.utf8.count }
        }

        var complete: String {
            switch self {
            case .string(let text, let cut): return cut ? text + " …" : text
            case .raw(let text, let cut):
                let value = Self.compact(text) ?? text
                return cut ? value + " …" : value
            }
        }

        var display: String {
            switch self {
            case .string(let text, let cut):
                let shown = ApprovalDetailReader.bounded(text)
                return cut && shown == text ? shown + " …" : shown
            case .raw(let text, let cut):
                let compact = Self.compact(text) ?? text
                let shown = ApprovalDetailReader.bounded(compact, lines: 3)
                return cut && shown == compact ? shown + " …" : shown
            }
        }

        private static func compact(_ text: String) -> String? {
            guard let data = text.data(using: .utf8),
                  let object = try? JSONSerialization.jsonObject(with: data, options: [.fragmentsAllowed]),
                  let again = try? JSONSerialization.data(withJSONObject: object, options: [.sortedKeys, .fragmentsAllowed, .withoutEscapingSlashes])
            else { return nil }
            return String(data: again, encoding: .utf8).map {
                ApprovalTextSanitizer.shown($0, forReview: true, json: true)
            }
        }
    }

    private let scalars: [Unicode.Scalar]
    private var index = 0

    init(_ text: String) { scalars = Array(text.unicodeScalars) }

    private var atEnd: Bool { index >= scalars.count }

    private mutating func skipSpace() {
        while !atEnd, CharacterSet.whitespacesAndNewlines.contains(scalars[index]) { index += 1 }
    }

    mutating func objectMembers() -> [(name: String, value: Value)]? {
        skipSpace()
        guard !atEnd, scalars[index] == "{" else { return nil }
        index += 1
        var members: [(name: String, value: Value)] = []
        while true {
            skipSpace()
            if atEnd { return members }
            if scalars[index] == "}" { return members }
            if scalars[index] == "," { index += 1; continue }
            guard scalars[index] == "\"" else { return members.isEmpty ? nil : members }
            let (name, nameCut) = string()
            if nameCut { return members }
            skipSpace()
            guard !atEnd, scalars[index] == ":" else { return members }
            index += 1
            skipSpace()
            if atEnd { members.append((name, .raw("", cut: true))); return members }
            if scalars[index] == "\"" {
                let (text, cut) = string()
                members.append((name, .string(text, cut: cut)))
                if cut { return members }
            } else {
                let (text, cut) = rawValue()
                members.append((name, .raw(text, cut: cut)))
                if cut { return members }
            }
        }
    }

    private mutating func string() -> (String, cut: Bool) {
        index += 1
        var result = String.UnicodeScalarView()
        while !atEnd {
            let scalar = scalars[index]
            index += 1
            if scalar == "\"" { return (String(result), false) }
            guard scalar == "\\" else { result.append(scalar); continue }
            guard !atEnd else { break }
            let escape = scalars[index]
            index += 1
            switch escape {
            case "n": result.append("\n")
            case "t": result.append("\t")
            case "r": result.append("\r")
            case "b": result.append("\u{8}")
            case "f": result.append("\u{C}")
            case "u":
                guard index + 4 <= scalars.count,
                      let high = UInt32(String(String.UnicodeScalarView(scalars[index..<index + 4])), radix: 16) else {
                    return (String(result), true)
                }
                index += 4
                if (0xD800...0xDBFF).contains(high), index + 6 <= scalars.count, scalars[index] == "\\", scalars[index + 1] == "u",
                   let low = UInt32(String(String.UnicodeScalarView(scalars[index + 2..<index + 6])), radix: 16),
                   (0xDC00...0xDFFF).contains(low),
                   let combined = Unicode.Scalar(0x10000 + ((high - 0xD800) << 10) + (low - 0xDC00)) {
                    result.append(combined); index += 6
                } else if let decoded = Unicode.Scalar(high) {
                    result.append(decoded)
                }
            default: result.append(escape)
            }
        }
        return (String(result), true)
    }

    private mutating func rawValue() -> (String, cut: Bool) {
        let start = index
        var depth = 0, inString = false, escaping = false
        while !atEnd {
            let scalar = scalars[index]
            if inString {
                if escaping { escaping = false } else if scalar == "\\" { escaping = true } else if scalar == "\"" { inString = false }
            } else {
                switch scalar {
                case "\"": inString = true
                case "{", "[": depth += 1
                case "}", "]":
                    if depth == 0 { return (String(String.UnicodeScalarView(scalars[start..<index])), false) }
                    depth -= 1
                case ",": if depth == 0 { return (String(String.UnicodeScalarView(scalars[start..<index])), false) }
                default: break
                }
            }
            index += 1
        }
        let text = String(String.UnicodeScalarView(scalars[start..<index]))
        // A number or a word that the text ends on was cut only if it ends with the "…" mark.
        return (text.hasSuffix("…") ? String(text.dropLast()) : text, depth > 0 || inString || text.hasSuffix("…"))
    }
}
