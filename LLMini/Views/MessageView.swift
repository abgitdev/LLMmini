import SwiftUI
import AppKit
import CoreGraphics
import CryptoKit

/// Identity of the exact tool text retained in the transcript, including old
/// runs. Never consult today's library to label an earlier skill read.
enum SkillReadFingerprint {
    static func digest(toolName: String?, content: String, outcome: AgentRuntime.ToolOutcomeKind?) -> String? {
        guard toolName == "read_skill",
              outcome.map(\.isSuccess) ?? !ToolActivityPresentation.isFailure(content) else { return nil }
        return SHA256.hash(data: Data(content.utf8)).map { String(format: "%02x", $0) }.joined()
    }
}

/// Counts only hunk bodies. Header-like source lines (for example `+++value`)
/// are additions when a hunk still expects them, never mistaken for file headers.
struct UnifiedDiffStatistics: Equatable {
    var added = 0
    var removed = 0
    var isPartial = false

    init(_ diff: String?) {
        guard let diff, !diff.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return }
        let header = try! NSRegularExpression(pattern: "^@@ -[0-9]+(?:,([0-9]+))? \\+[0-9]+(?:,([0-9]+))? @@")
        var oldRemaining = 0, newRemaining = 0
        var foundHunk = false
        for line in diff.components(separatedBy: "\n") {
            if line == WorkspaceUnifiedDiff.truncationMarker { isPartial = true; continue }
            if line.hasPrefix("@@") {
                if oldRemaining != 0 || newRemaining != 0 { isPartial = true }
                let value = line as NSString
                guard let match = header.firstMatch(in: line, range: NSRange(location: 0, length: value.length)) else {
                    isPartial = true; oldRemaining = 0; newRemaining = 0; continue
                }
                func count(_ index: Int) -> Int {
                    let range = match.range(at: index)
                    return range.location == NSNotFound ? 1 : (Int(value.substring(with: range)) ?? 0)
                }
                oldRemaining = count(1); newRemaining = count(2); foundHunk = true
                continue
            }
            guard oldRemaining > 0 || newRemaining > 0 else { continue }
            if line.hasPrefix("\\ No newline") { continue }
            switch line.first {
            case "+":
                guard newRemaining > 0 else { isPartial = true; continue }
                added += 1; newRemaining -= 1
            case "-":
                guard oldRemaining > 0 else { isPartial = true; continue }
                removed += 1; oldRemaining -= 1
            case " ":
                guard oldRemaining > 0, newRemaining > 0 else { isPartial = true; continue }
                oldRemaining -= 1; newRemaining -= 1
            default: isPartial = true
            }
        }
        isPartial = isPartial || !foundHunk || oldRemaining != 0 || newRemaining != 0
    }

    var label: String {
        "+\(added.formatted()) −\(removed.formatted())"
            + (isPartial ? " · " + String(localized: "Partial counts") : "")
    }
}

/// A read projection of durable records. Rendering never reads today's files
/// or turns a model's final prose into mutation or verification evidence.
extension UnifiedDiffStatistics {
    init(previous: Data?, resulting: Data?) {
        self.init(nil)
        guard previous.map(WorkspaceChangeSnapshot.isText) != false,
              resulting.map(WorkspaceChangeSnapshot.isText) != false else { isPartial = true; return }
        func lines(_ data: Data?) -> [Substring] {
            guard let data, !data.isEmpty else { return [] }
            var rows = String(decoding: data, as: UTF8.self).split(separator: "\n", omittingEmptySubsequences: false)
            if rows.last?.isEmpty == true { rows.removeLast() }
            return rows
        }
        var old = lines(previous)[...], new = lines(resulting)[...]
        while let first = old.first, first == new.first { old.removeFirst(); new.removeFirst() }
        while let last = old.last, last == new.last { old.removeLast(); new.removeLast() }
        // Bound quadratic diff work for unrelated or adversarial megabyte
        // files. Replacing the remaining block is still a valid exact edit.
        guard old.count <= 4_000_000 / max(1, new.count) else {
            removed = old.count; added = new.count; return
        }
        for change in Array(new).difference(from: Array(old)) {
            switch change {
            case .insert: added += 1
            case .remove: removed += 1
            }
        }
    }
}

struct AgentRunSummary {
    struct File: Identifiable {
        let path: String
        let diff: String?
        let statistics: UnifiedDiffStatistics
        let restored: Bool
        var id: String { path }
    }
    struct Command: Identifiable {
        let id: String
        let text: String
        let result: String
        let failed: Bool
    }
    let files: [File]
    let commands: [Command]
    let reads: Int
    let status: AgentRunStatus
    let unconfirmed: [String]
    let terminalChangesUntracked: Bool
    var added: Int { files.reduce(0) { $0 + $1.statistics.added } }
    var removed: Int { files.reduce(0) { $0 + $1.statistics.removed } }
    var countsAvailable: Bool { files.allSatisfy { !$0.statistics.isPartial } }

    @MainActor
    init(record: AgentRunRecord, checkpoints: [FileCheckpointRecord], messages: [StoredMessage]) {
        let run = record.id.uuidString.lowercased()
        let state = record.runtimeState
        // Earlier builds used a supervisor-attempt ID for tool cards but the
        // durable task ID for summaries. Saved mutation rows retain the bridge.
        let legacyRuns = Set(messages.filter { $0.toolTaskIdentifier == run }.compactMap(\.toolRunIdentifier))
        let runIdentifiers = legacyRuns.union([run])
        let rows = messages.filter { $0.isTool && runIdentifiers.contains($0.toolRunIdentifier ?? "") }
            .sorted { $0.timestamp < $1.timestamp }
        status = record.status
        unconfirmed = state?.unconfirmedAtFinishStorage ?? []
        terminalChangesUntracked = rows.contains { $0.toolWorkspaceChangesIncomplete == true }
            || (state?.terminalChangedWorkspaceStorage == true && !rows.contains { $0.toolProcessMayHaveStarted != nil })
        reads = Set(rows.filter { $0.toolName == "read_file" && $0.toolOutcomeKind == .succeeded }
            .compactMap { row -> String? in
                let arguments = row.toolRequestText.flatMap { text in
                    (try? JSONSerialization.jsonObject(with: Data(text.utf8))) as? [String: Any]
                }
                guard let path = arguments?["path"] as? String ?? row.toolRelativePath
                    ?? row.toolSummary?.components(separatedBy: " · ").first, !path.isEmpty else { return nil }
                return TerminalDetailPolicy.relative(path, root: row.thread?.projectPath)
            }).count
        var seen = Set<String>()
        commands = rows.compactMap { row in
            guard [TerminalToolbox.toolName, WorkspaceCommandToolbox.toolName, SafeShellToolbox.toolName].contains(row.toolName ?? ""),
                  row.toolProcessMayHaveStarted != false, row.toolOutcomeKind != .declined,
                  seen.insert(row.toolCallIdentifier ?? String(describing: row.persistentModelID)).inserted else { return nil }
            let call = row.toolCallIdentifier ?? String(describing: row.persistentModelID)
            let command = row.toolName == TerminalToolbox.toolName
                ? TerminalDetailPolicy.originalCommand(row.toolRequestText ?? row.toolSummary ?? "")
                : TerminalDetailPolicy.arguments(row.toolRequestText ?? row.toolSummary ?? "")
            let result: String
            if let feedback = row.toolCommandFeedback { result = feedback.cardResult }
            else { result = ToolActivityPresentation.label(for: row.toolOutcomeKind ?? .unknown) }
            return Command(id: call, text: command, result: result,
                failed: row.toolOutcomeKind.map { !$0.isSuccess } ?? false)
        }
        files = checkpoints.filter { runIdentifiers.contains($0.runIdentifier) && $0.previousSHA256 != $0.resultingSHA256 }
            .sorted { $0.relativePath < $1.relativePath }.map { checkpoint in
                let last = rows.last { $0.toolRelativePath == checkpoint.relativePath }
                let displayPath = TerminalDetailPolicy.relative(checkpoint.relativePath, root: record.thread?.projectPath)
                var diff: String?
                var resulting: Data?
                var complete = false
                if let saved = checkpoint.resultingContents,
                   Self.digest(saved) == checkpoint.resultingSHA256 {
                    resulting = saved; complete = true
                } else if checkpoint.changeKind == .deleted, checkpoint.resultingSHA256 == nil {
                    complete = true
                } else if let last, last.toolResultingFileTruncated != true,
                          let text = last.toolResultingFileText,
                          Self.digest(Data(text.utf8)) == checkpoint.resultingSHA256 {
                    resulting = Data(text.utf8); complete = true
                }
                complete = complete && checkpoint.previousContents.map(Self.digest) == checkpoint.previousSHA256
                var statistics = UnifiedDiffStatistics(nil)
                if complete {
                    diff = WorkspaceUnifiedDiff.make(relativePath: displayPath,
                        previous: checkpoint.previousContents, resulting: resulting ?? Data()) ?? ""
                    statistics = UnifiedDiffStatistics(previous: checkpoint.previousContents, resulting: resulting)
                } else { statistics.isPartial = true }
                return File(path: displayPath, diff: diff,
                    statistics: statistics, restored: checkpoint.restoredAt != nil)
            }
    }
    private static func digest(_ data: Data) -> String {
        SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }
    var statusText: String {
        switch status {
        case .completed: String(localized: "Completed")
        case .incomplete: String(localized: "Incomplete")
        case .failed: String(localized: "Failed")
        case .cancelled: String(localized: "Cancelled")
        default: String(localized: "Task paused")
        }
    }
    static func isFinished(_ status: AgentRunStatus) -> Bool {
        switch status {
        case .completed, .incomplete, .failed, .cancelled, .pausedByUser, .interruptedByShutdown: true
        default: false
        }
    }
}

struct AgentRunSummaryCard: View {
    let summary: AgentRunSummary
    var canUndo = false
    var undo: () -> Void = {}
    @State private var changesVisible = false
    @State private var expandedFiles: Set<String> = []
    @State private var commandsVisible = false
    @Environment(\.openWorkspaceFile) private var openFile

    init(summary: AgentRunSummary, canUndo: Bool = false, initiallyExpanded: Bool = false, undo: @escaping () -> Void = {}) {
        self.summary = summary; self.canUndo = canUndo; self.undo = undo
        self._changesVisible = State(initialValue: true)
        self._expandedFiles = State(initialValue: initiallyExpanded ? Set(summary.files.map(\.path)) : [])
        self._commandsVisible = State(initialValue: initiallyExpanded)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: LLMiniUI.Space.md) {
            HStack(spacing: LLMiniUI.Space.sm) {
                if !summary.files.isEmpty {
                    Text("Changed \(summary.files.count) files").font(LLMiniType.body)
                    if summary.countsAvailable {
                        Text(verbatim: "+\(summary.added)").foregroundStyle(LLMiniUI.diffAdded)
                        Text(verbatim: "−\(summary.removed)").foregroundStyle(LLMiniUI.diffRemoved)
                    } else { Text("Counts unavailable").font(LLMiniType.caption).foregroundStyle(LLMiniUI.inkMuted) }
                    Spacer(minLength: 0)
                    Button("View changes") { changesVisible.toggle() }.buttonStyle(.plain)
                    Button("Undo", action: undo).buttonStyle(.plain).disabled(!canUndo)
                } else if summary.terminalChangesUntracked {
                    Text("Counts unavailable").foregroundStyle(LLMiniUI.inkMuted)
                } else {
                    Text("No files changed").foregroundStyle(LLMiniUI.inkMuted)
                }
            }
            if changesVisible {
                ForEach(summary.files) { file in
                    DisclosureGroup(isExpanded: Binding(get: { expandedFiles.contains(file.path) }, set: { expanded in
                        if expanded { expandedFiles.insert(file.path) } else { expandedFiles.remove(file.path) }
                    })) {
                        if let diff = file.diff {
                            TranscriptDetailText(text: ToolDiffPreviewPolicy.numbered(diff), monospaced: true,
                                maximumHeight: LLMiniUI.detailMaximumHeight, styling: .diff)
                        } else { Text("No complete diff was saved.").foregroundStyle(LLMiniUI.inkMuted) }
                    } label: {
                        HStack {
                            Button(file.path) { openFile(file.path) }.buttonStyle(.plain)
                            Spacer(minLength: 0)
                            if file.restored { Text("Restored").foregroundStyle(LLMiniUI.inkMuted) }
                            if file.statistics.isPartial { Text("Counts unavailable").foregroundStyle(LLMiniUI.inkMuted) }
                            else { DiffCountLabel(statistics: file.statistics) }
                        }
                    }
                }
            }
            HStack {
                Text("Files read: \(summary.reads) · Commands run: \(summary.commands.count)")
                    .foregroundStyle(LLMiniUI.inkMuted)
                Spacer(minLength: 0)
                Text(verbatim: summary.statusText)
                    .foregroundStyle(summary.status == .failed ? LLMiniUI.danger : LLMiniUI.inkMuted)
            }.font(LLMiniType.caption)
            if !summary.commands.isEmpty {
                DisclosureGroup("Commands and tests", isExpanded: $commandsVisible) {
                    ForEach(summary.commands) { command in
                        HStack(alignment: .top) {
                            Text(verbatim: command.text).font(LLMiniType.monoSmall).textSelection(.enabled)
                                .frame(maxWidth: .infinity, alignment: .leading)
                            Text(verbatim: ToolActivityPresentation.localized(command.result))
                                .foregroundStyle(command.failed ? LLMiniUI.danger : LLMiniUI.inkMuted)
                        }.font(LLMiniType.caption)
                    }
                }
            }
            if !summary.unconfirmed.isEmpty {
                Text(verbatim: summary.unconfirmed.map(AgentRuntime.AgentCompletionGate.unconfirmedPhrase).joined(separator: ", "))
                    .font(LLMiniType.caption).foregroundStyle(LLMiniUI.inkMuted)
            }
            if summary.terminalChangesUntracked {
                Text("Some command changes could not be recorded within the snapshot limits.")
                    .font(LLMiniType.caption).foregroundStyle(LLMiniUI.inkMuted)
            }
        }
        .font(LLMiniType.body)
        .padding(LLMiniUI.Space.lg)
        // A soft block without a border, like the user's message.
        .background(LLMiniUI.surfaceRaised, in: RoundedRectangle(cornerRadius: LLMiniUI.Radius.md, style: .continuous))
        .accessibilityIdentifier("agent-run-summary")
    }
}

struct FileAfterEditPreview: View {
    let text: String?
    let truncated: Bool
    var body: some View {
        DisclosureGroup("File after edit") {
            if let text {
                if truncated {
                    Text("Preview shortened to 64 KiB.")
                        .font(LLMiniType.caption).foregroundStyle(LLMiniUI.textSecondary)
                }
                TranscriptDetailText(text: text.isEmpty ? String(localized: "Empty file") : text,
                    monospaced: true, maximumHeight: LLMiniUI.detailMaximumHeight)
            } else {
                Text("No text preview was saved for this change.")
                    .font(LLMiniType.caption).foregroundStyle(LLMiniUI.textSecondary)
            }
        }
        .font(LLMiniType.caption)
        .accessibilityIdentifier("diff.filePreview")
    }
}

struct ToolActivityPresentation: Equatable, Sendable {
    enum ResultTone: Equatable, Sendable {
        case success
        case neutral
        case failure
    }

    let action: String
    let target: String?
    let result: String?
    let systemImage: String
    let targetSystemImage: String?
    let resultTone: ResultTone

    init(
        action: String,
        target: String?,
        result: String?,
        systemImage: String,
        targetSystemImage: String?,
        resultTone: ResultTone? = nil
    ) {
        self.action = action
        self.target = target
        self.result = result
        self.systemImage = systemImage
        self.targetSystemImage = targetSystemImage
        // Preserve existing non-command presentation; command callers supply
        // their tone from the typed outcome and evidence below.
        let failureLabels = [
            "failed", "conflict", "declined", "rejected", "timed out",
            "cancelled", "unknown",
        ]
        self.resultTone = resultTone
            ?? (failureLabels.contains(result ?? "") ? .failure : .success)
    }

    static func make(
        toolName: String?,
        summary: String?,
        result rawResult: String? = nil,
        outcomeKind: AgentRuntime.ToolOutcomeKind? = nil,
        commandFeedback: ProjectCommandFeedback? = nil
    ) -> Self {
        let name = toolName ?? "tool"
        let trimmed = summary?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        let result = rawResult ?? ""
        let resolvedKind = outcomeKind
            ?? (isFailure(result) ? .failed : .succeeded)
        if let tool = MCPToolLabels.shared.tool(name, summary: trimmed) {
            return Self(action: tool.server, target: tool.action.map { "· " + $0 },
                result: resolvedKind.isSuccess ? nil : label(for: resolvedKind),
                systemImage: "wrench.and.screwdriver", targetSystemImage: nil)
        }
        switch name {
        case "list_files":
            let items = ToolResultDisplay.listedEntries(result).count
            return Self(action: "Listed", target: trimmed.isEmpty || trimmed == "project" ? "./" : trimmed, result: !resolvedKind.isSuccess ? label(for: resolvedKind) : (items > 0 ? String(localized: "\(items) items") : nil), systemImage: "list.bullet", targetSystemImage: "folder")
        case "api_reference":
            return Self(action: "Read", target: optional(trimmed), result: !resolvedKind.isSuccess ? label(for: resolvedKind) : nil,
                systemImage: "book", targetSystemImage: nil)
        case "search_code":
            return Self(action: "Searched", target: optional(trimmed), result: !resolvedKind.isSuccess ? label(for: resolvedKind) : nil, systemImage: "magnifyingglass", targetSystemImage: "doc.text.magnifyingglass")
        case "read_files":
            // The summary is "a.swift, b.swift · 2 files"; the paths are the target.
            let paths = trimmed.split(separator: "·", maxSplits: 1).first.map {
                $0.trimmingCharacters(in: .whitespacesAndNewlines)
            }
            return Self(action: "Read", target: paths.flatMap(optional),
                result: !resolvedKind.isSuccess ? label(for: resolvedKind) : nil,
                systemImage: "doc.on.doc", targetSystemImage: nil)
        case "read_file", "read_skill":
            let parts = trimmed.split(separator: "·", maxSplits: 1).map {
                $0.trimmingCharacters(in: .whitespacesAndNewlines)
            }
            return Self(
                action: "Read",
                target: parts.first.flatMap(optional),
                result: !resolvedKind.isSuccess ? label(for: resolvedKind)
                    : (SkillReadFingerprint.digest(toolName: name, content: result, outcome: resolvedKind)
                        .map { "SHA-256 " + $0.prefix(12) }
                        ?? ToolResultDisplay.readRange(result).map {
                            String(localized: "lines \($0.lowerBound)–\($0.upperBound)")
                        }
                        ?? (parts.count > 1 ? optional(parts[1]) : nil)),
                systemImage: "doc.text",
                targetSystemImage: nil
            )
        case "write_file":
            return Self(action: "Edited", target: optional(trimmed), result: mutationResult(result, kind: resolvedKind), systemImage: "square.and.pencil", targetSystemImage: "doc")
        case "patch", "edit_file":
            return Self(action: "Edited", target: optional(trimmed), result: mutationResult(result, kind: resolvedKind), systemImage: "pencil.line", targetSystemImage: "doc")
        case "replace_file_lines":
            let parts = trimmed.split(separator: "·", maxSplits: 1).map {
                $0.trimmingCharacters(in: .whitespacesAndNewlines)
            }
            return Self(
                action: "Edited",
                target: parts.first.flatMap(optional),
                result: mutationResult(result, kind: resolvedKind)
                    ?? (parts.count > 1 ? optional(parts[1]) : nil),
                systemImage: "pencil.line",
                targetSystemImage: "doc"
            )
        case "git_status":
            return Self(action: "Checked", target: "git status", result: !resolvedKind.isSuccess ? label(for: resolvedKind) : (result.contains("clean") ? "clean" : "changes found"), systemImage: "point.3.connected.trianglepath.dotted", targetSystemImage: nil)
        case "git_diff":
            return Self(action: "Checked", target: "git diff", result: !resolvedKind.isSuccess ? label(for: resolvedKind) : (result.contains("No ") ? "no changes" : "changes found"), systemImage: "doc.text.magnifyingglass", targetSystemImage: nil)
        case "git_repository_info":
            return Self(action: "Searched", target: "repository", result: !resolvedKind.isSuccess ? label(for: resolvedKind) : "ready", systemImage: "shippingbox", targetSystemImage: nil)
        case TerminalToolbox.toolName:
            return Self(
                action: "Ran",
                target: optional(trimmed),
                result: resolvedKind.isSuccess ? "done" : label(for: resolvedKind),
                systemImage: "terminal",
                targetSystemImage: nil,
                resultTone: resolvedKind.isSuccess ? .success : .failure
            )
        case "run_project_command", "run_command":
            if name == WorkspaceCommandToolbox.toolName, let commandFeedback,
               outcomeKind == nil || outcomeKind == commandFeedback.outcomeKind {
                let action = commandFeedback.cardAction
                return Self(
                    action: action,
                    target: optional(trimmed),
                    result: commandFeedback.cardResult,
                    systemImage: action == "Tested" ? "checkmark.seal" : (action == "Built" ? "hammer" : "terminal"),
                    targetSystemImage: nil,
                    resultTone: commandResultTone(commandFeedback)
                )
            }
            return commandPresentation(summary: trimmed, kind: resolvedKind)
        case "delegate_task":
            if trimmed.hasPrefix("unconfirmed:") {
                return Self(action: "Delegated", target: nil, result: String(localized: "Incomplete"),
                    systemImage: "person.2", targetSystemImage: nil, resultTone: .neutral)
            }
            return Self(action: "Delegated", target: optional(trimmed), result: resolvedKind.isSuccess ? "completed" : label(for: resolvedKind), systemImage: "person.2", targetSystemImage: nil)
        case "consult_council":
            return Self(action: "Consulted", target: "council", result: resolvedKind.isSuccess ? optional(trimmed) : label(for: resolvedKind), systemImage: "person.3.sequence", targetSystemImage: nil)
        case "context_compaction":
            return Self(action: "Compacted", target: "context", result: optional(trimmed.replacingOccurrences(of: "Context compacted · ", with: "")), systemImage: "rectangle.compress.vertical", targetSystemImage: nil)
        case "agent_completed":
            if trimmed.hasPrefix("unconfirmed:") {
                return Self(action: String(localized: "Incomplete"), target: nil, result: optional(trimmed),
                    systemImage: "exclamationmark.circle", targetSystemImage: nil, resultTone: .neutral)
            }
            return Self(action: "Completed", target: nil, result: optional(trimmed), systemImage: "checkmark.circle.fill", targetSystemImage: nil)
        case "checkpoint_rollback":
            return Self(action: "Restored", target: optional(trimmed), result: nil, systemImage: "clock.arrow.circlepath", targetSystemImage: nil)
        case "remember":
            return Self(action: "Remembered", target: optional(trimmed), result: nil, systemImage: LLMiniUI.memorySymbol, targetSystemImage: nil)
        case "forget":
            return Self(action: "Forgot", target: optional(trimmed), result: nil, systemImage: "trash", targetSystemImage: nil)
        case ScheduledTaskToolProvider.scheduleToolName:
            return Self(action: "Scheduled", target: optional(trimmed), result: resolvedKind.isSuccess ? nil : label(for: resolvedKind), systemImage: "calendar.badge.clock", targetSystemImage: nil)
        case ScheduledTaskToolProvider.listToolName:
            return Self(action: "Checked", target: "schedule", result: resolvedKind.isSuccess ? optional(trimmed) : label(for: resolvedKind), systemImage: "calendar", targetSystemImage: nil)
        case ScheduledTaskToolProvider.cancelToolName:
            return Self(action: "Cancelled", target: optional(trimmed), result: resolvedKind.isSuccess ? nil : label(for: resolvedKind), systemImage: "calendar.badge.minus", targetSystemImage: nil)
        case AppLaunchObservationPolicy.toolName:
            return Self(action: "Launched", target: optional(trimmed),
                result: resolvedKind.isSuccess ? nil : label(for: resolvedKind),
                systemImage: "macwindow", targetSystemImage: nil)
        case ComputerAppBrowserPolicy.openURLToolName:
            return Self(action: "Open URL", target: optional(trimmed), result: resolvedKind.isSuccess ? nil : label(for: resolvedKind), systemImage: "globe", targetSystemImage: nil)
        case "computer_preparation":
            return Self(action: String(localized: "Computer"), target: nil, result: label(for: resolvedKind),
                        systemImage: "desktopcomputer", targetSystemImage: nil)
        default:
            return Self(
                action: name.replacingOccurrences(of: "_", with: " ").capitalized,
                target: optional(trimmed),
                result: resolvedKind.isSuccess ? nil : label(for: resolvedKind),
                systemImage: "wrench.and.screwdriver",
                targetSystemImage: nil
            )
        }
    }

    private static func commandResultTone(_ feedback: ProjectCommandFeedback) -> ResultTone {
        guard feedback.outcomeKind.isSuccess else { return .failure }
        guard feedback.encodedForStorage() != nil,
              let receipt = feedback.receipt else { return .neutral }
        if receipt.action == "test" {
            return feedback.testCountSource == .swiftPMStructuredArtifacts
                && receipt.testSucceeded ? .success : .neutral
        }
        return receipt.processSucceeded ? .success : .neutral
    }

    private static func commandPresentation(
        summary: String,
        kind: AgentRuntime.ToolOutcomeKind
    ) -> Self {
        let lower = summary.lowercased()
        if lower.contains("test") {
            return Self(
                action: "Tested",
                target: optional(summary),
                result: kind.isSuccess ? "counts unavailable" : label(for: kind),
                systemImage: "checkmark.seal",
                targetSystemImage: nil,
                resultTone: kind.isSuccess ? .neutral : .failure
            )
        }
        if lower.contains("xcodebuild") || lower.contains("build") {
            return Self(
                action: "Built",
                target: optional(summary) ?? "project",
                result: kind.isSuccess
                    ? "finished"
                    : label(for: kind),
                systemImage: "hammer",
                targetSystemImage: nil,
                resultTone: kind.isSuccess ? .success : .failure
            )
        }
        return Self(
            action: "Ran",
            target: optional(summary),
            result: kind.isSuccess ? "finished" : label(for: kind),
            systemImage: "terminal",
            targetSystemImage: nil,
            resultTone: kind.isSuccess ? .success : .failure
        )
    }

    static func label(for kind: AgentRuntime.ToolOutcomeKind) -> String {
        switch kind {
        case .succeeded: "completed"
        case .conflict: "conflict"
        case .declined: "declined"
        case .policyRejected: "rejected"
        case .timedOut: "timed out"
        case .cancelled: "cancelled"
        case .failed: "failed"
        case .unknown: "unknown"
        }
    }

    /// A tool result that did not do what was asked. Every refusal the runtime
    /// can produce counts, not only the `Error:` prefix: a card that renders a
    /// declined or rejected call as a successful count is a lie the model and
    /// the reader both act on.
    static func isFailure(_ result: String) -> Bool {
        let trimmed = result.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return false }
        let failurePrefixes = [
            "Error:", "Conflict:", "Refused:", "Denied:", "Blocked:",
        ]
        if failurePrefixes.contains(where: trimmed.hasPrefix) { return true }
        return trimmed.hasPrefix("The user declined")
    }

    private static func mutationResult(
        _ result: String,
        kind: AgentRuntime.ToolOutcomeKind
    ) -> String? {
        if !kind.isSuccess { return label(for: kind) }
        if result.hasPrefix("Warning:") { return "saved with warning" }
        return result.isEmpty ? nil : "saved"
    }

    private static func optional(_ value: String) -> String? {
        value.isEmpty ? nil : value
    }
}

extension ToolActivityPresentation {
    /// Verbs and fixed result words are stored in English (tone detection and
    /// tests compare them); the transcript shows the interface language.
    static func localized(_ value: String) -> String {
        Bundle.main.localizedString(forKey: value, value: value, table: nil)
    }
}

/// What a person reads in an opened tool call. The stored result, which the
/// model saw, keeps every byte; guidance written only for the model and the
/// page header already shown on the line are left out here.
enum ToolResultDisplay {
    struct Content: Equatable {
        let text: String
        let styling: TranscriptDetailStyling
    }

    static let listNotePrefix = "Not listed (build output):"

    static func make(toolName: String?, content: String, diff: String?, userInstruction: String? = nil) -> Content {
        if let userInstruction {
            return Content(text: content + "\n\n" + String(localized: "Your instruction")
                + "\n" + userInstruction, styling: .plain)
        }
        if let diff, !diff.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            return Content(text: diff, styling: .diff)
        }
        let ownerText = toolName == TerminalToolbox.toolName ? terminalResponse(content) : content
        switch toolName {
        case "read_file":
            var lines = ownerText.components(separatedBy: "\n")
            if let first = lines.first, readHeader(first) != nil { lines.removeFirst() }
            if lines.last == "[End of file]" { lines.removeLast() }
            return Content(text: lines.joined(separator: "\n"), styling: .numberedLines)
        case "list_files":
            let lines = ownerText.components(separatedBy: "\n").filter { !$0.hasPrefix(listNotePrefix) }
            return Content(text: lines.joined(separator: "\n"), styling: .plain)
        case "write_file" where ownerText.hasPrefix("OK:"):
            let resultLine = ownerText.components(separatedBy: "\n").first ?? ownerText
            return Content(text: resultLine.replacingOccurrences(
                of: " If a command still fails, this file needs a different change.", with: ""), styling: .plain)
        case let name? where MCPResultDisplay.isMCP(name):
            return Content(text: MCPResultDisplay.text(ownerText), styling: .plain)
        default:
            return Content(text: ownerText, styling: .plain)
        }
    }

    /// Remove only known app-added guidance in its appended position. Real
    /// compiler output, including a program's own "Hint:" lines, stays intact.
    static func terminalResponse(_ content: String) -> String {
        var text = content
        let missing = CommandFailureHints.missingPaths(in: content)
        let missingSuffix = "Build folders such as .build are real even though list_files does not list them, and commands run from the project root."
        let hintLines = text.components(separatedBy: "\n").reversed().prefix(3).prefix { line in
            line.hasSuffix(missingSuffix) && missing.contains { path in
                line.hasPrefix("Hint: \(path) does not exist; a file named \((path as NSString).lastPathComponent) is at ")
            }
        }
        if !hintLines.isEmpty {
            let suffix = "\n\n" + hintLines.reversed().joined(separator: "\n")
            if text.hasSuffix(suffix) { text.removeLast(suffix.count) }
        }
        for hint in [
            ProjectCommandDiagnosticHints.availability(in: text),
            ProjectCommandDiagnosticHints.manifest(in: text),
            ProjectCommandDiagnosticHints.swiftCompiler(in: text),
        ] where !hint.isEmpty {
            if text.hasSuffix(hint) { text.removeLast(hint.count) }
        }
        var lines = text.components(separatedBy: "\n")
        let noTestCount = "No test count above zero (such as \"Executed 3 tests, with 0 failures\" or \"Ran 3 tests … OK\") was found, so this does not count as a passing test run. Run the tests again without cutting off their final summary."
        if lines.count > 1, lines[0].hasPrefix("[exit status "), lines[1] == noTestCount {
            lines.remove(at: 1)
        }
        let timeoutAdvice = " For a long build or test pass a larger timeout_seconds (at most 3600); never start a program that waits for input or keeps running."
        if lines[0].hasPrefix("Error:"), lines[0].hasSuffix(timeoutAdvice) {
            lines[0].removeLast(timeoutAdvice.count)
        }
        return lines.joined(separator: "\n")
    }

    /// Entries only: the truncation marker, the empty marker and the note to
    /// the model about hidden build folders are not files.
    static func listedEntries(_ content: String) -> [Substring] {
        content.split(separator: "\n").filter {
            !$0.hasPrefix("…") && !$0.hasPrefix(listNotePrefix) && $0 != "(empty)"
        }
    }

    /// The range actually returned, which may be shorter than the request.
    static func readRange(_ content: String) -> ClosedRange<Int>? {
        guard let first = content.split(separator: "\n", maxSplits: 1).first else { return nil }
        return readHeader(String(first))
    }

    private static func readHeader(_ line: String) -> ClosedRange<Int>? {
        guard line.hasPrefix("["), line.hasSuffix("]"),
              let marker = line.range(of: " · lines ", options: .backwards) else { return nil }
        let bounds = line[marker.upperBound..<line.index(before: line.endIndex)].split(separator: "-")
        guard bounds.count == 2, let low = Int(bounds[0]), let high = Int(bounds[1]), low <= high else { return nil }
        return low...high
    }

    /// Edits already show their line counts; a word next to them adds noise.
    static func headerResult(_ presentation: ToolActivityPresentation, diff: String?) -> String? {
        if diff != nil, presentation.resultTone != .failure, presentation.result == "saved" { return nil }
        return presentation.result
    }
}

/// An MCP result as its card shows it. The client gives the model each text
/// block and, on a last line, the structured content as compact JSON
/// (`MCPClient.callToolResult`). When both carry the same data — the same
/// value, the JSON text of it, or it wrapped in a single `result` or
/// `content` key — the card shows it once, pretty-printed; different data
/// shows both as the model read them. Display only: the stored text and what
/// the model reads are never changed.
enum MCPResultDisplay {
    static func isMCP(_ toolName: String?) -> Bool {
        guard let toolName else { return false }
        return toolName == "mcp" || toolName.hasPrefix("mcp__") || toolName.hasPrefix("mcp_h_")
    }

    static func text(_ content: String) -> String {
        guard let split = content.lastIndex(of: "\n") else { return content }
        let head = content[..<split].trimmingCharacters(in: .whitespacesAndNewlines)
        let last = content[content.index(after: split)...]
        guard !head.isEmpty, last.hasPrefix("{"), let structured = json(last), structured is NSDictionary else { return content }
        let written = json(head)
        let value = normalized(written ?? head)
        guard isSame(value, normalized(structured)) else { return content }
        // Text the server already laid out as JSON stays as it wrote it.
        if let written, written is NSDictionary || written is NSArray, head.contains("\n") { return head }
        return pretty(value) ?? head
    }

    private static func json<S: StringProtocol>(_ text: S) -> Any? {
        try? JSONSerialization.jsonObject(with: Data(text.utf8), options: [.fragmentsAllowed])
    }

    /// The data itself: a JSON text is read, a single `result` or `content` key is opened.
    private static func normalized(_ value: Any) -> Any {
        var value = value
        for _ in 0..<4 {
            if let text = value as? String {
                let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
                guard trimmed.hasPrefix("{") || trimmed.hasPrefix("["), let read = json(trimmed) else { return trimmed }
                value = read
            } else if let object = value as? NSDictionary, object.count == 1,
                      let key = object.allKeys.first as? String, key == "result" || key == "content",
                      let inner = object[key] {
                value = inner
            } else {
                return value
            }
        }
        return value
    }

    /// Equal as JSON: `true` is not `1`; 2 and 2.0 are one number.
    private static func isSame(_ lhs: Any, _ rhs: Any) -> Bool {
        switch (lhs, rhs) {
        case let (left as NSDictionary, right as NSDictionary):
            return left.count == right.count && left.allSatisfy { key, value in
                right[key].map { isSame(value, $0) } ?? false
            }
        case let (left as NSArray, right as NSArray):
            return left.count == right.count && zip(left, right).allSatisfy { isSame($0, $1) }
        case let (left as NSNumber, right as NSNumber):
            return isBoolean(left) == isBoolean(right) && left.isEqual(to: right)
        default:
            return (lhs as AnyObject).isEqual(rhs as AnyObject)
        }
    }

    private static func isBoolean(_ number: NSNumber) -> Bool {
        CFGetTypeID(number) == CFBooleanGetTypeID()
    }

    private static func pretty(_ value: Any) -> String? {
        if let text = value as? String { return text }
        guard let data = try? JSONSerialization.data(withJSONObject: value,
                options: [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]) else { return nil }
        return String(data: data, encoding: .utf8)
    }
}

/// Presentation reads only explicit tool evidence; a failed command is not
/// enough to invent an exit code or infer that a target is a project file.
enum ToolRowPresentationPolicy {
    struct Path: Equatable {
        let value: String
        let isDirectory: Bool
        let fullPath: String
        var label: String {
            let name = value.hasPrefix("/") ? (value as NSString).lastPathComponent : value
            return name.isEmpty ? value : name
        }
    }

    static func path(toolName: String?, relativePath: String?, target: String?, projectRoot: String? = nil) -> Path? {
        let directories: Set<String> = ["list_files"]
        let files: Set<String> = ["read_file", "write_file", "edit_file", "replace_file_lines", "patch"]
        guard relativePath != nil || files.contains(toolName ?? "") || directories.contains(toolName ?? ""),
              let value = relativePath ?? target, !value.isEmpty else { return nil }
        let fullPath = if !value.hasPrefix("/"), let projectRoot {
            URL(fileURLWithPath: projectRoot).appendingPathComponent(value).path
        } else { value }
        return Path(value: value, isDirectory: directories.contains(toolName ?? ""), fullPath: fullPath)
    }

    static func nonzeroExitCode(toolName: String?, output: String,
                                feedback: ProjectCommandFeedback? = nil) -> Int? {
        if toolName == WorkspaceCommandToolbox.toolName,
           let feedback, feedback.encodedForStorage() != nil,
           feedback.receipt?.terminationSignal == nil,
           let code = feedback.receipt?.processExitStatus {
            return code > 0 ? Int(code) : nil
        }
        guard toolName == TerminalToolbox.toolName,
              let firstLine = output.split(separator: "\n", maxSplits: 1).first,
              firstLine.hasPrefix("[exit status "), firstLine.hasSuffix("]") else { return nil }
        let status = firstLine.dropFirst("[exit status ".count).dropLast()
        let parts = status.components(separatedBy: " · ")
        guard let value = parts.first, !value.isEmpty,
              value.allSatisfy(\.isNumber), let code = Int(value), code > 0,
              parts.count == 1 || (parts.count == 2 && parts[1].hasPrefix("tests ")) else { return nil }
        return code
    }

    static func request(saved: String?, summary: String?) -> String {
        let text = saved ?? summary ?? ""
        return text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            ? String(localized: "No request details were saved.")
            : ToolResultRenderPolicy.preview(text).text
    }

    /// A finished MCP call is titled like the activity line, "<server> · <Tool
    /// Name>", in one label; nil when the tool's own name cannot be resolved.
    static func mcpTitle(toolName: String?, summary: String?) -> String? {
        guard let tool = MCPToolLabels.shared.tool(toolName ?? "", summary: summary), tool.action != nil else { return nil }
        return tool.label
    }

    static func action(_ presentation: ToolActivityPresentation, diff: String?, toolName: String? = nil) -> String {
        if [TerminalToolbox.toolName, "run_command", "run_project_command"].contains(toolName ?? "") {
            return "Ran"
        }
        if presentation.action == "Edited", presentation.resultTone != .failure,
           diff?.hasPrefix("--- /dev/null\n") == true { return "Created" }
        return presentation.action
    }
}

/// Preserve the unified diff signs for the native colour treatment. Number
/// additions by their new file positions and removals by their old positions.
enum ToolDiffPreviewPolicy {
    private static let hunk = try! NSRegularExpression(pattern: #"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@"#)

    static func numbered(_ diff: String) -> String {
        let bounded = ToolResultRenderPolicy.preview(diff).text
        var oldLine: Int?, newLine: Int?
        var oldRemaining = 0, newRemaining = 0
        let numbered = bounded.components(separatedBy: "\n").compactMap { line -> String? in
            if oldRemaining == 0, newRemaining == 0, line.hasPrefix("--- ") || line.hasPrefix("+++ ") { return nil }
            let value = line as NSString
            if let match = hunk.firstMatch(in: line, range: NSRange(location: 0, length: value.length)) {
                oldLine = Int(value.substring(with: match.range(at: 1)))
                newLine = Int(value.substring(with: match.range(at: 3)))
                oldRemaining = match.range(at: 2).location == NSNotFound ? 1 : Int(value.substring(with: match.range(at: 2))) ?? 0
                newRemaining = match.range(at: 4).location == NSNotFound ? 1 : Int(value.substring(with: match.range(at: 4))) ?? 0
                return nil
            }
            guard let old = oldLine, let new = newLine, old < Int.max, new < Int.max else { return line }
            let number: Int
            switch line.first {
            case "+": number = new; newLine = new + 1; newRemaining = max(0, newRemaining - 1)
            case "-": number = old; oldLine = old + 1; oldRemaining = max(0, oldRemaining - 1)
            case " ": number = new; oldLine = old + 1; newLine = new + 1
                oldRemaining = max(0, oldRemaining - 1); newRemaining = max(0, newRemaining - 1)
            default:
                if !line.hasPrefix("\\ No newline") { oldLine = nil; newLine = nil }
                return line
            }
            return String(line.prefix(1)) + String(format: "%5ld | ", number) + String(line.dropFirst())
        }.joined(separator: "\n")
        return ToolResultRenderPolicy.preview(numbered).text
    }
}

/// The end of a finished Agent run: one quiet line, not a result card.
struct AgentCompletionLine: View {
    let summary: String?
    var body: some View {
        HStack(spacing: ConversationLayoutMetrics.railSpacing) {
            Image(systemName: unconfirmed.isEmpty ? "checkmark" : "exclamationmark.circle")
                .font(.system(size: unconfirmed.isEmpty ? 10 : 13, weight: unconfirmed.isEmpty ? .semibold : .regular))
                .foregroundStyle(unconfirmed.isEmpty ? LLMiniUI.inkMuted : LLMiniUI.ink)
                .frame(width: ConversationLayoutMetrics.railWidth)
            Text(verbatim: label)
                .font(LLMiniType.body)
                .foregroundStyle(LLMiniUI.inkMuted)
            Spacer(minLength: 0)
        }
        .frame(minHeight: 28)
        .help(unconfirmed.isEmpty ? "" : String(localized: "Not an app failure: the model ended its turn before this was done. Write \"continue\" to let it go on."))
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("agent-completion-line")
    }

    /// Work the app could not confirm when the model stopped.
    private var unconfirmed: [String] {
        guard let summary, summary.hasPrefix("unconfirmed:") else { return [] }
        return summary.dropFirst("unconfirmed:".count).split(separator: ",").map(String.init)
    }
    /// "Ended · no successful tests" read as a crash to the owner.
    var label: String {
        if !unconfirmed.isEmpty {
            return AgentRuntime.AgentCompletionGate.unconfirmedMessage(unconfirmed)
        }
        guard let summary, summary != "Task finished",
              let count = Int(summary.split(separator: " ").first ?? "") else {
            return String(localized: "Finished")
        }
        return String(localized: "Finished · \(count) files changed")
    }
}

struct ToolResultPreview: Equatable, Sendable {
    let text: String
    let fullByteCount: Int
    let omittedByteCount: Int

    var isTruncated: Bool { omittedByteCount > 0 }
}

struct ToolResultDetailViewport: View {
    let preview: ToolResultPreview
    var diff: String? = nil

    var body: some View {
        TranscriptDetailText(
            text: detailText,
            monospaced: true,
            maximumHeight: LLMiniUI.detailMaximumHeight
        )
        .frame(maxWidth: .infinity, alignment: .leading)
        .accessibilityIdentifier("agent-tool-detail-viewport")
    }

    private var detailText: String {
        let parts = [diff.map { ToolResultRenderPolicy.preview($0).text }, preview.text]
            .compactMap { $0 }
            .filter { !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }
        return parts.isEmpty ? String(localized: "No text was returned.") : parts.joined(separator: "\n\n")
    }
}

struct TranscriptFullText: Identifiable {
    let id = UUID()
    let title: String
    let text: String
    var monospaced = false
    var styling: TranscriptDetailStyling = .plain
}

/// A full-text reading surface outside the scrolling conversation. Capture a
/// snapshot on opening so ongoing generation cannot move the selected passage.
struct TranscriptFullTextSheet: View {
    let detail: TranscriptFullText
    @Environment(\.dismiss) private var dismiss
    @State private var copied = false

    var body: some View {
        VStack(spacing: 0) {
            LLMiniSheetHeader(title: detail.title)
            Divider()
            TranscriptDetailText(
                text: detail.text,
                monospaced: detail.monospaced,
                maximumHeight: 400,
                minimumHeight: 400,
                styling: detail.styling
            )
            .padding(12)
            LLMiniSheetFooter(note: String(localized: "Text captured when opened")) {
                Button {
                    NSPasteboard.general.clearContents()
                    NSPasteboard.general.setString(detail.text, forType: .string)
                    copied = true
                } label: {
                    Label(copied ? String(localized: "Copied") : String(localized: "Copy"),
                          systemImage: copied ? "checkmark" : "doc.on.doc")
                }
                LLMiniPrimaryButton(title: String(localized: "Done")) { dismiss() }
                    .keyboardShortcut(.defaultAction)
            }
        }
        .frame(width: 640)
        .background(LLMiniUI.surfaceBase)
    }
}

/// Group headers expand in the main transcript. Long text leaves retain their
/// bounded native readers, without another fixed-height scroll around the group.
struct ToolResultSectionViewport<Content: View>: View {
    let content: Content
    var maximumHeight: CGFloat?

    init(maximumHeight: CGFloat? = nil, @ViewBuilder content: () -> Content) {
        self.maximumHeight = maximumHeight
        self.content = content()
    }

    var body: some View {
        if let maximumHeight {
            ScrollView { content.frame(maxWidth: .infinity, alignment: .leading) }
                .frame(height: maximumHeight)
        } else {
            content.frame(maxWidth: .infinity, alignment: .leading)
        }
    }
}

/// Tool headers include the shared service rail; expanded surfaces begin at
/// the content axis. No second trailing spacer narrows their right border.
struct StandardToolCardLayout<Content: View>: View {
    let content: Content
    init(@ViewBuilder content: () -> Content) { self.content = content() }
    var body: some View {
        content
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(LLMiniUI.field)
            .clipShape(RoundedRectangle(cornerRadius: LLMiniUI.Radius.md))
            .overlay {
                RoundedRectangle(cornerRadius: LLMiniUI.Radius.md)
                    .strokeBorder(LLMiniUI.line, lineWidth: 1)
            }
    }
}

struct ToolHeaderAction: Identifiable {
    let id: String
    let symbol: String
    let help: String
    var disabled = false
    let perform: () -> Void
}

/// One tool call is one muted transcript line: a chevron on the rail, the
/// verb, the target and the result. Only the opened call gets a surface, and
/// its actions sit on this line instead of a separate row of text buttons.
/// A failed step keeps its red result; nothing else on the line has a colour.
private struct ToolActivityHeader: View {
    let expanded: Bool
    var expandable = true
    let action: String
    var target: String?
    var path: ToolRowPresentationPolicy.Path?
    var exitCode: Int?
    var statistics: UnifiedDiffStatistics?
    var result: String?
    var tone: ToolActivityPresentation.ResultTone = .neutral
    var actions: [ToolHeaderAction] = []
    var identifier = "agent-tool-disclosure"
    /// Paths and commands are data (mono); counts such as "2 files" are prose.
    var targetIsData = true
    var showsLiveReasoning = false
    var streamActivity: (@MainActor () -> GenerationTokenProgress.Snapshot?)? = nil
    let onToggle: () -> Void
    @State private var hovering = false
    @Environment(\.colorSchemeContrast) private var contrast

    private var muted: Color {
        hovering && expandable ? LLMiniUI.textSecondary
            : RunMarkPalette.mutedText(increasedContrast: contrast == .increased)
    }

    var body: some View {
        HStack(spacing: LLMiniUI.Space.sm) {
            Button(action: onToggle) {
                HStack(spacing: ConversationLayoutMetrics.railSpacing) {
                    if showsLiveReasoning {
                        // The model is reasoning right now: the eye looks up and
                        // lights.
                        EyeMark(behaviour: .thinking, side: ConversationLayoutMetrics.railWidth)
                            .frame(width: ConversationLayoutMetrics.railWidth, height: ConversationLayoutMetrics.railWidth)
                            .accessibilityHidden(true)
                        PromptProcessingStatusText(state: .reasoning, streamActivity: streamActivity, hasSweep: true,
                            trimsEllipsis: true)
                            .frame(height: 18)
                            .frame(maxWidth: .infinity, alignment: .leading)
                    } else {
                        Image(systemName: "chevron.right")
                            .font(.system(size: 9, weight: .semibold))
                            .rotationEffect(.degrees(expanded ? 90 : 0))
                            .opacity(expandable ? 1 : 0)
                            .foregroundStyle(muted)
                            .frame(width: ConversationLayoutMetrics.railWidth)
                        Text(verbatim: ToolActivityPresentation.localized(action))
                            .font(LLMiniType.body)
                            .foregroundStyle(muted)
                            .lineLimit(1)
                            .layoutPriority(1)
                    }
                }
                .frame(minHeight: 28)
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .disabled(!expandable)
            .accessibilityIdentifier(identifier)
            .conversationGeometrySurface(identifier)
            .accessibilityValue(expanded ? String(localized: "Expanded") : String(localized: "Collapsed"))
            if let path {
                WorkspaceFileChip(path: path)
            } else if let target {
                Button(action: onToggle) {
                    Text(verbatim: target)
                        .font(targetIsData ? LLMiniType.toolTarget : LLMiniType.body)
                        .foregroundStyle(LLMiniUI.textSecondary)
                        .lineLimit(1).truncationMode(.middle)
                        .help(target)
                }
                .buttonStyle(.plain)
                .disabled(!expandable)
                .layoutPriority(-1)
            }
            Button(action: onToggle) {
                HStack(spacing: LLMiniUI.Space.sm) {
                    if let statistics, statistics.added + statistics.removed > 0 || statistics.isPartial {
                        DiffCountLabel(statistics: statistics)
                    }
                    Spacer(minLength: 0)
                    if let result {
                        Text(verbatim: ToolActivityPresentation.localized(result))
                            .font(LLMiniType.caption)
                            .foregroundStyle(tone == .failure ? LLMiniUI.danger : muted)
                            .lineLimit(1)
                    }
                    if let exitCode {
                        Text("Exit code \(exitCode)")
                            .font(LLMiniType.caption)
                            .foregroundStyle(LLMiniUI.danger)
                            .lineLimit(1)
                            .fixedSize()
                    }
                }
                .frame(minHeight: 28)
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .disabled(!expandable)
            if expanded {
                ForEach(actions) { item in
                    TranscriptIconButton(symbol: item.symbol, help: item.help,
                        disabled: item.disabled, action: item.perform)
                }
            }
        }
        .onHover { hovering = $0 }
        .conversationGeometrySurface("tool-header")
    }
}

private struct WorkspaceFileChip: View {
    let path: ToolRowPresentationPolicy.Path
    @Environment(\.openWorkspaceFile) private var openWorkspaceFile

    var body: some View {
        Group {
            if path.isDirectory {
                label
            } else {
                Button { openWorkspaceFile(path.value) } label: { label }
                    .buttonStyle(.plain)
            }
        }
        .help(path.fullPath)
        .accessibilityIdentifier("agent-tool-path")
    }

    private var label: some View {
        Text(verbatim: path.label)
            .lineLimit(1).truncationMode(.middle)
            .font(LLMiniType.toolTarget)
            .foregroundStyle(LLMiniUI.textSecondary)
            .frame(minHeight: 28)
            .contentShape(Rectangle())
    }
}

private struct DiffCountLabel: View {
    let statistics: UnifiedDiffStatistics
    var body: some View {
        HStack(spacing: LLMiniUI.Space.xs) {
            Text(verbatim: "+\(statistics.added.formatted())").foregroundStyle(LLMiniUI.diffAdded)
            Text(verbatim: "\u{2212}\(statistics.removed.formatted())").foregroundStyle(LLMiniUI.diffRemoved)
        }
        .font(LLMiniType.caption.monospacedDigit())
        .help(statistics.isPartial ? String(localized: "Partial counts") : "")
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(statistics.label)
        .accessibilityIdentifier("diff.counts")
    }
}

/// An opened tool call: one bordered surface that starts at the text axis and
/// holds only what a person reads. Extras appear under a hairline if present.
enum TerminalDetailPolicy {
    struct Command: Equatable {
        let shell: String
        let directory: String?
    }
    static func originalCommand(_ request: String) -> String {
        let object = (try? JSONSerialization.jsonObject(with: Data(request.utf8))) as? [String: Any]
        return object?["command"] as? String ?? request
    }
    static func command(_ request: String) -> Command {
        let object = (try? JSONSerialization.jsonObject(with: Data(request.utf8))) as? [String: Any]
        let command = object?["command"] as? String ?? request
        let cwd = (object?["cwd"] as? String).flatMap { $0.isEmpty ? nil : $0 }
        // Fold only an unambiguous, literal leading cd. Shell expansions and
        // compound expressions must remain visible exactly as submitted.
        let pattern = #"^cd\s+(?:'([^']+)'|"([^"$`]+)"|([A-Za-z0-9_./-]+))\s*&&\s*(.+)$"#
        if let regex = try? NSRegularExpression(pattern: pattern),
           let match = regex.firstMatch(in: command, range: NSRange(command.startIndex..., in: command)),
           let tail = Range(match.range(at: 4), in: command) {
            let directory = (1...3).compactMap { Range(match.range(at: $0), in: command).map { String(command[$0]) } }.first
            let resolved = directory.map { path in
                guard let cwd, !path.hasPrefix("/") else { return path }
                return (cwd as NSString).appendingPathComponent(path)
            }
            return Command(shell: String(command[tail]), directory: resolved)
        }
        return Command(shell: command, directory: cwd)
    }
    static func relative(_ text: String, root: String?) -> String {
        guard let root, root != "/", !root.isEmpty else { return text }
        if text == root { return "." }
        let prefix = root.hasSuffix("/") ? root : root + "/"
        guard let regex = try? NSRegularExpression(pattern: #"(^|[\s\"'(])"# + NSRegularExpression.escapedPattern(for: prefix)) else { return text }
        return regex.stringByReplacingMatches(in: text, range: NSRange(text.startIndex..., in: text), withTemplate: "$1")
    }
    static func output(_ text: String) -> (body: String, status: String?) {
        let lines = text.components(separatedBy: "\n")
        if let first = lines.first,
           first.range(of: #"^\[exit status [0-9]+(?: · tests [0-9]+/[0-9]+ passed)?\]$"#, options: .regularExpression) != nil {
            return (lines.dropFirst().joined(separator: "\n"), first)
        }
        return (text, nil)
    }
    static func diagnostics(_ text: String, root: String?, directory: String?) -> String {
        guard let root, let directory else { return relative(text, root: root) }
        let base = directory.hasPrefix("/") ? URL(fileURLWithPath: directory)
            : URL(fileURLWithPath: root).appendingPathComponent(directory)
        let prefix = base.standardizedFileURL.path + "/"
        let lines = text.components(separatedBy: "\n").map { line in
            guard line.range(of: #"^(?!/)[^:\n]+\.[A-Za-z0-9_]+:[0-9]+:"#, options: .regularExpression) != nil else { return line }
            return prefix + line
        }
        return relative(lines.joined(separator: "\n"), root: root)
    }
    static func tail(_ text: String) -> String {
        let lines = text.components(separatedBy: "\n")
        return ToolResultRenderPolicy.preview(lines.suffix(40).joined(separator: "\n")).text
    }
    static func arguments(_ request: String) -> String {
        guard let object = (try? JSONSerialization.jsonObject(with: Data(request.utf8))) as? [String: Any] else { return request }
        if let path = object["path"] as? String {
            func integer(_ key: String) -> Int? {
                (object[key] as? Int) ?? (object[key] as? String).flatMap(Int.init)
            }
            if let start = integer("start_line"), start > 0 {
                let count = integer("line_count")
                let end = integer("end_line") ?? count.flatMap {
                    $0 > 0 && start <= Int.max - ($0 - 1) ? start + $0 - 1 : nil
                }
                if let end, end > start { return "\(path) · lines \(start)–\(end)" }
                return "\(path) · line \(start)"
            }
            return path
        }
        return object.keys.sorted().map { key in
            let value = object[key]!
            return key.replacingOccurrences(of: "_", with: " ") + ": " + ((value as? String) ?? String(describing: value))
        }.joined(separator: "\n")
    }
}

struct ToolDetailSurface<Footer: View>: View {
    let request: String
    let text: String
    let styling: TranscriptDetailStyling
    var terminal = false
    var projectRoot: String?
    var duration: TimeInterval?
    let footer: Footer
    @State private var showAll = false

    init(request: String, text: String, styling: TranscriptDetailStyling,
         terminal: Bool = false, projectRoot: String? = nil, duration: TimeInterval? = nil,
         @ViewBuilder footer: () -> Footer) {
        self.request = request; self.text = text; self.styling = styling
        self.terminal = terminal; self.projectRoot = projectRoot; self.duration = duration
        self.footer = footer()
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            if terminal {
                terminalContent
            } else {
                TranscriptDetailText(text: TerminalDetailPolicy.arguments(request), monospaced: true,
                    maximumHeight: 120, minimumHeight: 28)
                Divider()
                TranscriptDetailText(text: text, monospaced: true,
                    maximumHeight: LLMiniUI.detailMaximumHeight, minimumHeight: 28, styling: styling)
                footer
            }
            DisclosureGroup("Raw") {
                TranscriptDetailText(text: request, monospaced: true)
            }
            .font(LLMiniType.caption)
            .foregroundStyle(LLMiniUI.inkMuted)
            .padding(LLMiniUI.Space.md)
        }
        .accessibilityIdentifier("agent-tool-detail-viewport")
        .background(LLMiniUI.field, in: RoundedRectangle(cornerRadius: LLMiniUI.Radius.md))
        .overlay { RoundedRectangle(cornerRadius: LLMiniUI.Radius.md).strokeBorder(LLMiniUI.line, lineWidth: 1) }
        .conversationGeometrySurface("tool-detail")
        .padding(.top, LLMiniUI.Space.xxs)
        .padding(.bottom, LLMiniUI.Space.md)
    }

    private var terminalContent: some View {
        let command = TerminalDetailPolicy.command(request)
        let output = TerminalDetailPolicy.output(ToolResultDisplay.terminalResponse(text))
        let body = TerminalDetailPolicy.diagnostics(output.body, root: projectRoot, directory: command.directory)
        let tail = TerminalDetailPolicy.tail(body)
        return VStack(alignment: .leading, spacing: LLMiniUI.Space.sm) {
            if let directory = command.directory {
                Label(TerminalDetailPolicy.relative(directory, root: projectRoot), systemImage: "folder")
                    .font(LLMiniType.caption).foregroundStyle(LLMiniUI.inkMuted)
                    .padding(.horizontal, LLMiniUI.Space.lg).padding(.top, LLMiniUI.Space.md)
            }
            HStack(alignment: .top) {
                Text(verbatim: "$ " + command.shell).font(LLMiniType.monoSmall).textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
                copyButton(TerminalDetailPolicy.originalCommand(request), help: String(localized: "Copy command"))
            }.padding(.horizontal, LLMiniUI.Space.lg).padding(.top, LLMiniUI.Space.sm)
            Divider()
            TranscriptDetailText(text: showAll ? body : tail, monospaced: true,
                maximumHeight: LLMiniUI.detailMaximumHeight, minimumHeight: 28, styling: .terminal)
            HStack(spacing: LLMiniUI.Space.md) {
                if let status = output.status {
                    Text("Exit code \(Int(status.dropFirst(13).prefix(while: { $0.isNumber })) ?? 0)")
                        .font(LLMiniType.caption.monospacedDigit())
                        .padding(.horizontal, 6).padding(.vertical, 2)
                        .background(LLMiniUI.canvas, in: Capsule())
                }
                if let duration, duration.isFinite, duration >= 0 {
                    Text(Duration.seconds(duration).formatted(.units(allowed: [.minutes, .seconds], width: .abbreviated)))
                        .font(LLMiniType.caption.monospacedDigit())
                }
                if tail != body {
                    Button(showAll ? String(localized: "Show less") : String(localized: "Show all")) { showAll.toggle() }
                        .buttonStyle(.plain).font(LLMiniType.caption)
                }
                Spacer()
                copyButton(output.body, help: String(localized: "Copy output"))
            }.foregroundStyle(LLMiniUI.inkMuted).padding(.horizontal, LLMiniUI.Space.lg)
        }
    }
    private func copyButton(_ text: String, help: String) -> some View {
        Button { NSPasteboard.general.clearContents(); NSPasteboard.general.setString(text, forType: .string) } label: {
            Image(systemName: "doc.on.doc")
        }.buttonStyle(.plain).help(help).accessibilityLabel(help)
    }
}

/// Keeps complete verified tool output in the conversation record without
/// asking SwiftUI/TextKit to lay out an arbitrarily large string. Long output
/// is represented by a bounded head/tail preview; the full value remains
/// available to Copy and to the Agent transcript policy.
enum ToolResultRenderPolicy {
    static let maximumPreviewBytes = 12_000
    private static let headBytes = 8_000
    private static let tailBytes = 4_000

    static func preview(_ value: String) -> ToolResultPreview {
        let fullByteCount = value.utf8.count
        guard fullByteCount > maximumPreviewBytes else {
            return ToolResultPreview(
                text: value,
                fullByteCount: fullByteCount,
                omittedByteCount: 0
            )
        }

        let head = boundedPrefix(value, maximumBytes: headBytes)
        let tail = boundedSuffix(value, maximumBytes: tailBytes)
        let retainedBytes = head.utf8.count + tail.utf8.count
        let omittedBytes = max(0, fullByteCount - retainedBytes)
        let marker = "\n\n" + String(localized: "… the middle part is hidden here …") + "\n\n"
        return ToolResultPreview(
            text: head + marker + tail,
            fullByteCount: fullByteCount,
            omittedByteCount: omittedBytes
        )
    }

    private static func boundedPrefix(
        _ value: String,
        maximumBytes: Int
    ) -> String {
        guard value.utf8.count > maximumBytes else { return value }
        var usedBytes = 0
        var end = value.startIndex
        while end < value.endIndex {
            let next = value.index(after: end)
            let bytes = value[end..<next].utf8.count
            guard usedBytes + bytes <= maximumBytes else { break }
            usedBytes += bytes
            end = next
        }
        return String(value[..<end])
    }

    private static func boundedSuffix(
        _ value: String,
        maximumBytes: Int
    ) -> String {
        guard value.utf8.count > maximumBytes else { return value }
        var usedBytes = 0
        var start = value.endIndex
        while start > value.startIndex {
            let previous = value.index(before: start)
            let bytes = value[previous..<start].utf8.count
            guard usedBytes + bytes <= maximumBytes else { break }
            usedBytes += bytes
            start = previous
        }
        return String(value[start...])
    }
}

struct CouncilRoleSummary: Equatable, Identifiable, Sendable {
    enum Role: String, CaseIterable, Sendable {
        case expert = "Expert"
        case critic = "Critic"
        case chair = "Chair"
    }

    let role: Role
    let personaName: String
    let summary: String

    var id: Role { role }
}

/// Turns the durable Council receipt into a small, human-readable disclosure.
/// The complete receipt stays in `StoredMessage.content` for copying and model
/// recovery; the transcript only lays out three bounded prose summaries.
struct CouncilResultPresentation: Equatable, Sendable {
    static let rolePath = "Expert → Critic → Chair"
    static let maximumRoleSummaryBytes = 1_600

    let isComplete: Bool
    let roles: [CouncilRoleSummary]
    /// Human-readable full receipt used by Copy details. Version metadata is
    /// intentionally kept out of the clipboard even when the stored card uses
    /// the typed envelope for unambiguous role boundaries.
    let copyText: String

    var headline: String {
        "Council \(isComplete ? "complete" : "incomplete") · 1 model · 3 roles"
    }

    static func make(
        content: String,
        outcomeKind: AgentRuntime.ToolOutcomeKind?
    ) -> Self {
        let complete = outcomeKind?.isSuccess
            ?? !ToolActivityPresentation.isFailure(content)
        if let envelope = CouncilResultEnvelope.decode(from: content) {
            return Self(
                isComplete: complete,
                roles: [
                    CouncilRoleSummary(
                        role: .expert,
                        personaName: envelope.expertName,
                        summary: boundedSummary(envelope.expertAnswer)
                    ),
                    CouncilRoleSummary(
                        role: .critic,
                        personaName: envelope.criticName,
                        summary: boundedSummary(envelope.criticAnswer)
                    ),
                    CouncilRoleSummary(
                        role: .chair,
                        personaName: envelope.chairName,
                        summary: boundedSummary(envelope.chairAnswer)
                    ),
                ],
                copyText: envelope.displayTranscript
            )
        }
        let parsed = parseRoles(content)
        return Self(
            isComplete: complete,
            roles: parsed.isEmpty
                ? [
                    CouncilRoleSummary(
                        role: .chair,
                        personaName: "Details",
                        summary: boundedSummary(content)
                    ),
                ]
                : parsed,
            copyText: content
        )
    }

    private static func parseRoles(_ content: String) -> [CouncilRoleSummary] {
        let markers: [(CouncilRoleSummary.Role, String)] = [
            (.expert, "Expert —"),
            (.critic, "Critic —"),
            (.chair, "Chair —"),
        ]
        let lines = content.split(
            separator: "\n",
            omittingEmptySubsequences: false
        ).map(String.init)
        let headings: [(index: Int, role: CouncilRoleSummary.Role, marker: String)] =
            lines.enumerated().compactMap { index, line in
                let trimmed = line.trimmingCharacters(in: .whitespaces)
                guard let marker = markers.first(where: {
                    trimmed.hasPrefix($0.1)
                }) else { return nil }
                return (index, marker.0, marker.1)
            }

        // Legacy receipts had prose-delimited headings. Select a single
        // ordered Expert/Critic/Chair chain from the end so a Critic sentence
        // beginning with `Chair —` cannot create duplicate SwiftUI row IDs or
        // replace the real final Chair heading that follows it.
        let chair = headings.last(where: { $0.role == .chair })
        let criticBoundary = chair?.index ?? lines.count
        let critic = headings.last(where: {
            $0.role == .critic && $0.index < criticBoundary
        })
        let expertBoundary = critic?.index ?? chair?.index ?? lines.count
        let expert = headings.last(where: {
            $0.role == .expert && $0.index < expertBoundary
        })
        let selected = [expert, critic, chair]
            .compactMap { $0 }
            .sorted { $0.index < $1.index }

        return selected.enumerated().map { offset, heading in
            let end = offset + 1 < selected.count
                ? selected[offset + 1].index
                : lines.count
            let trimmedHeading = lines[heading.index]
                .trimmingCharacters(in: .whitespaces)
            let name = String(trimmedHeading.dropFirst(heading.marker.count))
                .trimmingCharacters(in: .whitespacesAndNewlines)
            let rawSummary = lines[(heading.index + 1)..<end]
                .joined(separator: "\n")
                .trimmingCharacters(in: .whitespacesAndNewlines)
            return CouncilRoleSummary(
                role: heading.role,
                personaName: name.isEmpty ? heading.role.rawValue : name,
                summary: boundedSummary(rawSummary)
            )
        }
    }

    private static func boundedSummary(_ value: String) -> String {
        let trimmed = value.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return String(localized: "No summary was returned.") }
        return AgentToolbox.boundedUTF8(
            trimmed,
            maximumBytes: maximumRoleSummaryBytes
        )
    }
}

enum AssistantMessagePresentation: Hashable, Sendable {
    case complete
    case thinkingOnly
    case answerOnly
}

enum AssistantReasoningText {
    static func value(_ content: String) -> String {
        value(ThinkingParser.parse(content))
    }

    static func value(_ parsed: ThinkingParser.Result) -> String {
        guard let thinking = parsed.thinking else { return "" }
        return AgentUXPresentationPolicy.textRemovingTerminalMarker(thinking)
            .trimmingCharacters(in: .whitespacesAndNewlines)
    }
}

enum AssistantTranscriptPresentationPolicy {
    static func reasoningOwnsLiveStatus(content: String?, activityState: RunActivityState?) -> Bool {
        guard AgentActivityPresentationPolicy.isReasoning(activityState), let content else { return false }
        let parsed = ThinkingParser.parse(content)
        return reasoningOwnsLiveStatus(parsed: parsed, activityState: activityState)
    }

    static func reasoningOwnsLiveStatus(parsed: ThinkingParser.Result?, activityState: RunActivityState?) -> Bool {
        guard AgentActivityPresentationPolicy.isReasoning(activityState), let parsed else { return false }
        return !parsed.isThinkingFinished && !AssistantReasoningText.value(parsed).isEmpty
    }

    static func visibleAnswer(_ answer: String) -> String {
        AgentUXPresentationPolicy.textRemovingTerminalMarker(answer)
            .trimmingCharacters(in: .whitespacesAndNewlines)
    }

    /// Empty tool-call passes have no answer to copy or attribute.
    static func showsFooter(answer: String, isActiveAgentRun: Bool) -> Bool {
        !isActiveAgentRun && !visibleAnswer(answer).isEmpty
    }
}

struct GroupedToolActivityPresentation: Equatable, Sendable {
    let savedCount: Int
    let issueCount: Int
    let actionCount: Int

    init(results: [ToolActivityPresentation]) {
        actionCount = results.count
        issueCount = results.count { $0.resultTone == .failure }
        savedCount = results.count {
            $0.resultTone != .failure && ($0.result?.hasPrefix("saved") == true)
        }
    }

    var summary: String {
        var parts: [String] = []
        if savedCount > 0 { parts.append("\(savedCount) saved") }
        if issueCount > 0 {
            parts.append("\(issueCount) \(issueCount == 1 ? "issue" : "issues")")
        }
        let otherCount = actionCount - savedCount - issueCount
        if otherCount > 0 { parts.append("\(otherCount) results") }
        return parts.joined(separator: " · ")
    }
}

/// A long prompt folds to its first lines with "Show more".
enum UserPromptPresentation {
    static func isLong(_ content: String) -> Bool {
        UserMessageCollapsePolicy.collapses(content) || content.count > 280
            || content.filter(\.isNewline).count > 3
    }

    static func inlineText(_ content: String) -> AttributedString {
        // A prompt can hold pasted text; its links follow the same rule.
        (try? AttributedString(markdown: content, options: .init(
            allowsExtendedAttributes: false, interpretedSyntax: .inlineOnlyPreservingWhitespace
        ))).map(MarkdownLinkPolicy.sanitized) ?? AttributedString(content)
    }
}

enum UserMessageCollapsePolicy {
    static let collapsedLines = 8
    static let maximumUncollapsedCharacters = 800

    static func collapses(_ content: String) -> Bool {
        if content.count > maximumUncollapsedCharacters { return true }
        var lines = 1
        for character in content where character.isNewline {
            lines += 1
            if lines > collapsedLines + 2 { return true }
        }
        return false
    }
}

enum AgentUXPresentationPolicy {
    enum Detail: Sendable {
        case reasoning
        case toolResult
    }

    static func initiallyExpanded(_ detail: Detail) -> Bool {
        switch detail {
        case .reasoning, .toolResult: false
        }
    }

    /// Chat generation is short enough to use the animated mark. An Agent
    /// pass can remain visible for hours, so its transcript must not own a
    /// perpetual animation that invalidates the surrounding layout graph.
    static func animatesApplicationMark(
        hasGeneratingActivity: Bool,
        isActiveAgentRun: Bool
    ) -> Bool {
        hasGeneratingActivity && !isActiveAgentRun
    }

    /// The placeholder shown before an Agent has emitted its first assistant
    /// message can remain mounted for the whole prefill. Its app mark stays
    /// inert; visible motion is isolated to the tiny AppKit dots leaf.
    static let animatesStandaloneAgentPlaceholder = false

    enum ThinkingPhase: Equatable, Sendable {
        case working
        case reasoned
        case stopped
        case paused
        case failed
        case interrupted

        var label: String {
            switch self {
            case .working: String(localized: "Working…")
            case .reasoned: String(localized: "Reasoned")
            case .stopped: String(localized: "Stopped")
            case .paused: String(localized: "Paused")
            case .failed: String(localized: "Failed")
            case .interrupted: String(localized: "Interrupted")
            }
        }

        func label(receipts: [ReasoningLimitReceipt]) -> String {
            guard self == .reasoned, let caption = ReasoningLimitReceipt.cutCaption(receipts) else { return label }
            return label + " · " + caption
        }

        var animates: Bool { self == .working }
    }

    /// Fixed disclosure geometry keeps expanded copy on the same text axis as
    /// its label. Native DisclosureGroup indents only its label, which made the
    /// reasoning body jump left when opened.
    static let detailChevronWidth: CGFloat = 10
    static let detailIndicatorWidth: CGFloat = 12
    static let detailHeaderSpacing: CGFloat = 7
    static var detailBodyLeadingInset: CGFloat {
        detailChevronWidth
            + detailHeaderSpacing
            + detailIndicatorWidth
            + detailHeaderSpacing
    }

    static func thinkingPhase(
        isFinished: Bool,
        isLive: Bool,
        runStatus: AgentRunStatus?,
        content: String
    ) -> ThinkingPhase {
        // The run can pause at a later tool or approval after this pass ended.
        if isFinished { return .reasoned }
        let terminalContent = content.trimmingCharacters(
            in: .whitespacesAndNewlines
        )
        if terminalContent.hasSuffix("_(paused)_") {
            return .paused
        }
        if terminalContent.hasSuffix("_(stopped)_") {
            return .stopped
        }

        if let runStatus {
            switch runStatus {
            case .failed:
                return .failed
            case .cancelled:
                return .stopped
            case .pausedResumable, .pausedForContext, .pausedByUser:
                return .paused
            case .interruptedByShutdown:
                return .interrupted
            case .completed, .incomplete:
                return .reasoned
            case .queued, .running, .compacting, .recovering, .retryBackoff,
                 .waitingForApproval:
                break
            }
        }

        if isFinished {
            return .reasoned
        }
        if isLive {
            return .working
        }
        // An unfinished block without a live producer is terminal, not an
        // endless activity indicator. This also covers older persisted chats
        // that predate the canonical stop marker.
        return .interrupted
    }

    /// Stop/pause markers are persistence delimiters, not assistant prose.
    /// The status header already communicates them, so do not duplicate the
    /// raw underscore marker in expanded reasoning.
    static func terminalMarkerCaption(_ text: String) -> String? {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.hasSuffix("_(stopped)_") { return String(localized: "Stopped before an answer.") }
        if trimmed.hasSuffix("_(paused)_") { return String(localized: "Paused before an answer.") }
        return nil
    }

    static func textRemovingTerminalMarker(_ text: String) -> String {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        for marker in ["_(paused)_", "_(stopped)_"] where trimmed.hasSuffix(marker) {
            return String(trimmed.dropLast(marker.count))
                .trimmingCharacters(in: .whitespacesAndNewlines)
        }
        return text
    }

    static func showsWorkingPlaceholder(
        isAgentRunActive: Bool,
        assistantContent: String?
    ) -> Bool {
        guard isAgentRunActive else { return false }
        guard let assistantContent else { return true }
        let parsed = ThinkingParser.parse(assistantContent)
        let thinking = parsed.thinking?
            .trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        let answer = parsed.answer.trimmingCharacters(in: .whitespacesAndNewlines)
        return thinking.isEmpty && answer.isEmpty
    }
}

enum ResponseDurationPresentationPolicy {
    static func duration(seconds: Double?) -> String? {
        guard let seconds, seconds.isFinite, seconds > 0 else { return nil }
        let totalSeconds = max(1, Int(seconds.rounded()))
        let hours = totalSeconds / 3_600
        let minutes = (totalSeconds % 3_600) / 60
        let remainder = totalSeconds % 60
        if hours > 0 {
            return "\(hours)h \(minutes)m \(remainder)s"
        }
        if minutes > 0 {
            return "\(minutes)m \(remainder)s"
        }
        return "\(remainder)s"
    }

    /// The owner-facing duration ends at the terminal response/run state. It
    /// must never continue through the model's unrelated idle-unload window.
    static func completedRunCaption(seconds: Double?) -> String? {
        duration(seconds: seconds).map { String(localized: "Worked for \($0)") }
    }

    static func generationDuration(seconds: Double?) -> String? {
        guard let seconds, seconds.isFinite, seconds > 0 else { return nil }
        if seconds < 60 {
            return String(format: "%.1fs", seconds)
        }
        return duration(seconds: seconds)
    }

    static func completionMetricsCaption(tokensPerSecond: Double) -> String {
        String(format: "%.1f tok/s", tokensPerSecond)
    }

    static func activeRunCaption(startedAt: Date, now: Date) -> String {
        let elapsed = max(0, now.timeIntervalSince(startedAt))
        return String(localized: "Worked for \(durationIncludingZero(seconds: elapsed))")
    }

    private static func durationIncludingZero(seconds: Double) -> String {
        let totalSeconds = max(0, Int(seconds.rounded(.down)))
        let hours = totalSeconds / 3_600
        let minutes = (totalSeconds % 3_600) / 60
        let remainder = totalSeconds % 60
        if hours > 0 {
            return "\(hours)h \(minutes)m \(remainder)s"
        }
        if minutes > 0 {
            return "\(minutes)m \(remainder)s"
        }
        return "\(remainder)s"
    }
}

/// What the tile of a sent image shows once its file has been read.
struct SentImageThumbnail: @unchecked Sendable {
    let image: CGImage?
    /// The file is gone. Messages sent before images were kept with their
    /// chat hold only the path of a file that could be removed later.
    let isMissing: Bool

    static func load(path: String) -> Self {
        let image = AttachmentPolicy.thumbnail(at: URL(fileURLWithPath: path), maximumPixelSize: 144)
        return .init(image: image, isMissing: image == nil && !FileManager.default.fileExists(atPath: path))
    }
}

struct BoundedAttachmentThumbnail: View {
    let path: String
    @State private var image: NSImage?
    @State private var isMissing = false

    var body: some View {
        Group {
            if let image {
                Image(nsImage: image)
                    .resizable()
                    .aspectRatio(contentMode: .fill)
            } else if isMissing {
                VStack(spacing: LLMiniUI.Space.xs) {
                    Image(systemName: "photo")
                    Text("Image no longer available")
                        .font(LLMiniType.caption)
                        .multilineTextAlignment(.center)
                        .lineLimit(3)
                        .minimumScaleFactor(0.8)
                }
                .foregroundStyle(LLMiniUI.textSecondary)
                .padding(.horizontal, LLMiniUI.Space.sm)
                .accessibilityElement(children: .combine)
            } else {
                Image(systemName: "photo")
            }
        }
        .frame(width: isMissing ? 104 : 72, height: 72)
        .background(RoundedRectangle(cornerRadius: LLMiniUI.Radius.md).fill(LLMiniUI.subtleFill))
        .clipShape(RoundedRectangle(cornerRadius: LLMiniUI.Radius.md))
        .task(id: path) {
            let selectedPath = path
            let worker = Task.detached(priority: .utility) { SentImageThumbnail.load(path: selectedPath) }
            let thumbnail = await withTaskCancellationHandler(
                operation: { await worker.value },
                onCancel: { worker.cancel() }
            )
            guard !Task.isCancelled else { return }
            image = thumbnail.image.map { NSImage(cgImage: $0, size: .zero) }
            isMissing = thumbnail.isMissing
        }
    }
}

/// Cache identifiers only, once per run revision. A transcript render must not
/// decode the complete runtime snapshot separately for every assistant row.
@MainActor
private enum MessageRunToolNameCache {
    private struct Projection: Decodable {
        struct Manifest: Decodable { let modelVisibleToolNames: [String] }
        struct HistoryEntry: Decodable { let toolName: String }
        let toolCapabilityManifestStorage: Manifest?
        let toolHistory: [HistoryEntry]?
    }

    private struct Entry {
        let updatedAt: Date
        let names: Set<String>
    }
    private static var entries: [UUID: Entry] = [:]

    static func names(for run: AgentRunRecord?) -> Set<String> {
        guard let run else { return [] }
        let id = run.id
        let updatedAt = run.updatedAt
        if let entry = entries[id], entry.updatedAt == updatedAt { return entry.names }
        let projection = run.runtimeStateData.flatMap { try? JSONDecoder().decode(Projection.self, from: $0) }
        let names = Set(projection?.toolCapabilityManifestStorage?.modelVisibleToolNames ?? [])
            .union(projection?.toolHistory?.map(\.toolName) ?? [])
        if entries[id] == nil, entries.count >= 128,
           let oldest = entries.min(by: { $0.value.updatedAt < $1.value.updatedAt })?.key {
            entries[oldest] = nil
        }
        entries[id] = Entry(updatedAt: updatedAt, names: names)
        return names
    }
}

/// SwiftUI may evaluate retained layout and action closures after a row's
/// SwiftData object has been deleted. Capture display values while attached;
/// deferred rendering must never fault properties on that invalidated object.
@MainActor
struct MessageDisplaySnapshot: Identifiable {
    let source: StoredMessage
    let id: ObjectIdentifier
    let projectPath: String?
    let knowledgeIdentity: ChatRuntimeIdentity?
    let duration: TimeInterval?
    let role: String
    let content: String
    let chatOutputLimit: String?
    let reasoningLimitReceipts: [ReasoningLimitReceipt]
    let deliveredAfterStep: Int?
    let parsedThinking: ThinkingParser.Result
    let imagePaths: [String]
    let docPaths: [String]
    let tokensPerSecond: Double
    let modelName: String?
    let toolName: String?
    let toolSummary: String?
    let toolScreenRecordingNotice: Bool
    let toolRequestText: String?
    let toolApprovalGranted: Bool?
    let toolOutcomeKind: AgentRuntime.ToolOutcomeKind?
    let toolUserInstruction: String?
    let toolChoiceRecord: AgentChoiceRecord?
    let toolCommandFeedback: ProjectCommandFeedback?
    let toolComputerDiagnostic: ComputerAppOwnerDiagnostic?
    let toolDiffText: String?
    let toolResultingFileText: String?
    let toolResultingFileTruncated: Bool?
    let toolRelativePath: String?
    let toolRunIdentifier: String?
    let agentToolNames: Set<String>
    let subagentTitle: String?
    let subagentStepCount: Int
    let subagentStatus: AgentRunStatus?
    let subagentReport: String?
    let subagentTools: [MessageDisplaySnapshot]
    let subagentHistory: [AgentRuntime.ToolResult]
    let knowledgeCitationData: Data?

    static func isReadable(_ message: StoredMessage) -> Bool {
        !message.isDeleted && (message.modelContext != nil || message.persistentModelID.storeIdentifier == nil)
    }

    init?(_ message: StoredMessage, liveComputerResult: String? = nil) {
        guard Self.isReadable(message) else { return nil }
        source = message
        id = ObjectIdentifier(message)
        role = message.role
        content = liveComputerResult ?? message.stoppedAgentPassDisplayText ?? message.content
        chatOutputLimit = message.chatOutputLimitStorage
        reasoningLimitReceipts = message.reasoningLimitReceipts
        deliveredAfterStep = message.deliveredAfterStepStorage
        parsedThinking = message.thinking(for: content)
        imagePaths = message.imagePaths
        docPaths = message.docPaths
        tokensPerSecond = message.tokensPerSecond
        modelName = message.modelName
        toolName = message.toolName
        toolSummary = message.toolSummary
        toolScreenRecordingNotice = message.toolScreenRecordingNotice == true
        toolRequestText = message.toolRequestText
        toolApprovalGranted = message.toolApprovalGranted
        toolOutcomeKind = message.toolOutcomeKind
        toolUserInstruction = message.toolUserInstruction
        toolChoiceRecord = message.toolChoiceRecord
        toolCommandFeedback = message.toolCommandFeedback
        toolComputerDiagnostic = message.toolComputerDiagnostic
        toolDiffText = message.toolDiffText
        toolResultingFileText = message.toolResultingFileText
        toolResultingFileTruncated = message.toolResultingFileTruncated
        toolRelativePath = message.toolRelativePath
        toolRunIdentifier = message.toolRunIdentifier
        knowledgeCitationData = message.knowledgeCitationData
        let thread = message.thread
        let presentationRun = message.toolRunIdentifier.flatMap { identifier in
            thread?.runRecords.first { $0.id.uuidString.lowercased() == identifier }
        }
        agentToolNames = MessageRunToolNameCache.names(for: presentationRun)
        projectPath = thread?.projectPath
        knowledgeIdentity = thread?.runtimeIdentity
        if message.toolName == SubagentToolProvider.toolName {
            let childIdentifier = message.toolChildRunIdentifier
            let record = childIdentifier.flatMap { identifier in
                thread?.runRecords.first {
                    $0.kind == "subagent"
                        && $0.runtimeState?.id.uuidString.lowercased() == identifier
                }
            }
            let state = record?.runtimeState
            let task = message.toolSummary ?? record?.goal ?? ""
            subagentTitle = String(task.split(whereSeparator: \.isNewline).first.map(String.init)?.prefix(80) ?? "")
            subagentStepCount = state?.currentStep ?? 0
            subagentStatus = record?.status
            subagentReport = message.content.isEmpty ? nil : message.content
            subagentTools = childIdentifier.map { identifier in
                (thread?.sortedMessages ?? []).filter {
                    $0.isTool && $0.toolChildRunIdentifier == identifier
                        && $0.toolName != SubagentToolProvider.toolName
                }.compactMap { MessageDisplaySnapshot($0) }
            } ?? []
            subagentHistory = state?.toolHistory ?? []
        } else {
            subagentTitle = nil
            subagentStepCount = 0
            subagentStatus = nil
            subagentReport = nil
            subagentTools = []
            subagentHistory = []
        }
        if let runID = message.toolRunIdentifier, let callID = message.toolCallIdentifier,
           let run = thread?.runRecords.first(where: { $0.id.uuidString.lowercased() == runID }),
           let result = run.runtimeState?.toolHistory.first(where: { $0.callID.uuidString.lowercased() == callID }) {
            duration = result.finishedAt.timeIntervalSince(result.startedAt)
        } else { duration = nil }
    }

    var isUser: Bool { role == "user" }
    var isTool: Bool { role == "tool" }
}

// No custom equality: message/toolGroup/reasoningGroup observe their models.
// generatingActivity/promptPercentage/streamActivity/liveReasoningActivity: live inputs.
// canRegenerate/onRegenerate/onEdit/rewindAllowed/canRewindTool/onRewindTool: affordances/actions.
// assistantPresentation/showsAssistantAvatar/showsAssistantFooter: row presentation.
// isActiveAgentRun/agentRunStatus/reasoningExpansion/reasoningCaption: live/disclosure state.
// Every stored input is forwarded to the snapshot leaf; no opaque callback or
// dynamic Binding getter is used to skip an update.
private struct TranscriptCopyActionKey: EnvironmentKey {
    static let defaultValue: @MainActor @Sendable (String) -> Void = { text in
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(text, forType: .string)
    }
}

extension EnvironmentValues {
    var copyTranscriptText: @MainActor @Sendable (String) -> Void {
        get { self[TranscriptCopyActionKey.self] }
        set { self[TranscriptCopyActionKey.self] = newValue }
    }
}

struct MessageView: View {
    let message: StoredMessage
    var computerApps: ComputerAppCoordinator? = nil
    var toolGroup: [StoredMessage] = []
    var reasoningGroup: [StoredMessage] = []
    var generatingActivity: RunActivityPresentation?
    var promptPercentage: (@MainActor () -> Int?)? = nil
    var streamActivity: (@MainActor () -> GenerationTokenProgress.Snapshot?)? = nil
    var canRegenerate = false
    var onContinue: (() -> Void)?
    var onRegenerate: (() -> Void)?
    var onEdit: (() -> Void)?
    var rewindAllowed = true
    var canRewindTool: (StoredMessage) -> Bool = { _ in false }
    var onRewindTool: ((StoredMessage) -> Void)?
    var assistantPresentation: AssistantMessagePresentation = .complete
    var showsAssistantAvatar = true
    var showsAssistantFooter = true
    var isActiveAgentRun = false
    var agentRunStatus: AgentRunStatus? = nil
    var reasoningExpansion: Binding<Bool>? = nil
    var reasoningCaption: String? = nil
    /// Only the current reasoning disclosure owns the Agent's live indicator.
    var liveReasoningActivity: RunActivityPresentation? = nil
    var showsLiveReasoningStatus = true
    /// The size of the model's text: 15 in the feed.
    var proseFontSize: CGFloat = 15
    /// A tool row drawn as its opened detail alone, under a feed row that
    /// already names it.
    var presentsDetailOnly = false
    /// A note the user added during a run: its caption, instead of the prompt's look.
    var noteCaption: String? = nil

    var body: some View {
        #if DEBUG
        let _ = ConversationRenderProbe.record("row." + String(describing: ObjectIdentifier(message)))
        #endif
        if let snapshot = displaySnapshot(message) {
            MessageSnapshotView(
                message: snapshot,
                toolGroup: toolGroup.compactMap(displaySnapshot),
                reasoningGroup: reasoningGroup.compactMap { MessageDisplaySnapshot($0) },
                generatingActivity: generatingActivity,
                promptPercentage: promptPercentage.map { callback in
                    { MessageDisplaySnapshot.isReadable(snapshot.source) ? callback() : nil }
                },
                streamActivity: streamActivity.map { callback in
                    { MessageDisplaySnapshot.isReadable(snapshot.source) ? callback() : nil }
                },
                canRegenerate: canRegenerate,
                onContinue: onContinue.map { callback in
                    { if MessageDisplaySnapshot.isReadable(snapshot.source) { callback() } }
                },
                onRegenerate: onRegenerate.map { callback in
                    { if MessageDisplaySnapshot.isReadable(snapshot.source) { callback() } }
                },
                onEdit: onEdit.map { callback in
                    { if MessageDisplaySnapshot.isReadable(snapshot.source) { callback() } }
                },
                rewindAllowed: rewindAllowed,
                canRewindTool: { value in
                    MessageDisplaySnapshot.isReadable(value.source) && canRewindTool(value.source)
                },
                onRewindTool: onRewindTool.map { callback in
                    { value in
                        guard MessageDisplaySnapshot.isReadable(value.source) else { return }
                        callback(value.source)
                    }
                },
                assistantPresentation: assistantPresentation, showsAssistantAvatar: showsAssistantAvatar,
                showsAssistantFooter: showsAssistantFooter, isActiveAgentRun: isActiveAgentRun,
                agentRunStatus: agentRunStatus, reasoningExpansion: reasoningExpansion,
                reasoningCaption: reasoningCaption, liveReasoningActivity: liveReasoningActivity,
                showsLiveReasoningStatus: showsLiveReasoningStatus,
                proseFontSize: proseFontSize, presentsDetailOnly: presentsDetailOnly, noteCaption: noteCaption
            )
            .conversationGeometrySurface("message." + String(describing: ObjectIdentifier(message)))
        }
    }

    private func displaySnapshot(_ message: StoredMessage) -> MessageDisplaySnapshot? {
        guard MessageDisplaySnapshot.isReadable(message) else { return nil }
        let live = message.thread.flatMap {
            computerApps?.liveResult(callIdentifier: message.toolCallIdentifier, for: $0.runtimeDescriptor)
        }
        return MessageDisplaySnapshot(message, liveComputerResult: live)
    }
}

private struct MessageSnapshotView: View {
    let message: MessageDisplaySnapshot
    var toolGroup: [MessageDisplaySnapshot] = []
    var reasoningGroup: [MessageDisplaySnapshot] = []
    var generatingActivity: RunActivityPresentation?
    var promptPercentage: (@MainActor () -> Int?)? = nil
    var streamActivity: (@MainActor () -> GenerationTokenProgress.Snapshot?)? = nil
    var canRegenerate = false
    var onContinue: (() -> Void)?
    var onRegenerate: (() -> Void)?
    var onEdit: (() -> Void)?
    var rewindAllowed = true
    var canRewindTool: (MessageDisplaySnapshot) -> Bool = { _ in false }
    var onRewindTool: ((MessageDisplaySnapshot) -> Void)?
    var assistantPresentation: AssistantMessagePresentation = .complete
    var showsAssistantAvatar = true
    var showsAssistantFooter = true
    var isActiveAgentRun = false
    var agentRunStatus: AgentRunStatus? = nil
    var reasoningExpansion: Binding<Bool>? = nil
    var reasoningCaption: String? = nil
    /// Only the current reasoning disclosure owns the Agent's live indicator.
    var liveReasoningActivity: RunActivityPresentation? = nil
    var showsLiveReasoningStatus = true
    var proseFontSize: CGFloat = 15
    var presentsDetailOnly = false
    var noteCaption: String? = nil

    @Environment(\.copyTranscriptText) private var copyTranscriptText
    @State private var copiedMessage = false
    @State private var userMessageExpanded = false
    @State private var userMessageHovering = false
    @AppStorage(SpeechPlayback.voiceKey) private var speechVoice = ""
    @State private var speechErrorShown = false
    @State private var toolExpanded = AgentUXPresentationPolicy.initiallyExpanded(.toolResult)
    @State private var expandedToolIDs: Set<ObjectIdentifier> = []
    @State private var copiedToolID: ObjectIdentifier?
    @State private var copiedCouncilDetails = false
    @State private var thinkingExpanded = AgentUXPresentationPolicy.initiallyExpanded(.reasoning)
    @State private var fullText: TranscriptFullText?

    private var presentedAssistant: ThinkingParser.Result {
        var parsed = message.parsedThinking
        if isActiveAgentRun || message.toolRunIdentifier != nil {
            parsed.answer = ToolCallMarkupPresentationPolicy.visibleText(parsed.answer, toolNames: message.agentToolNames)
        }
        return parsed
    }

    /// A pass that has produced nothing yet adds only a second mark above
    /// the live status row; it appears once it has text or reasoning.
    private var isEmptyLiveAssistant: Bool {
        guard isActiveAgentRun else { return false }
        let parsed = presentedAssistant
        let answer = AgentUXPresentationPolicy.textRemovingTerminalMarker(parsed.answer)
        guard answer.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return false }
        let passes = reasoningGroup.isEmpty ? [message] : reasoningGroup
        return passes.allSatisfy { reasoningText(for: $0).trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }
    }

    private var isReasoningExpanded: Bool {
        reasoningExpansion?.wrappedValue ?? thinkingExpanded
    }

    var body: some View {
        Group {
            if message.isUser {
                userBubble
            } else if message.isTool, presentsDetailOnly {
                toolDetail(for: message)
            } else if message.isTool {
                if toolGroup.count > 1 {
                    toolGroupCard
                } else {
                    toolCard
                }
            } else if isEmptyLiveAssistant {
                EmptyView()
            } else {
                assistantRow
            }
        }
        .sheet(item: $fullText) {
            TranscriptFullTextSheet(detail: $0)
                .closesForQuitRequest { fullText = nil }
        }
        .onChange(of: toolGroup.count) { oldCount, newCount in
            if oldCount <= 1, newCount > 1, toolExpanded {
                expandedToolIDs.insert(message.id)
            }
        }
    }

    private var toolGroupCard: some View {
        let summary = GroupedToolActivityPresentation(results: toolGroup.map {
            ToolActivityPresentation.make(
                toolName: $0.toolName,
                summary: $0.toolSummary,
                result: $0.content,
                outcomeKind: $0.toolOutcomeKind,
                commandFeedback: $0.toolCommandFeedback
            )
        })
        var lines = UnifiedDiffStatistics(nil)
        for tool in toolGroup {
            let value = UnifiedDiffStatistics(tool.toolDiffText)
            lines.added += value.added; lines.removed += value.removed
            lines.isPartial = lines.isPartial || (tool.toolDiffText != nil && value.isPartial)
        }
        let files = Set(toolGroup.compactMap { $0.toolRelativePath ?? $0.toolSummary }).count
        return VStack(alignment: .leading, spacing: 0) {
            ToolActivityHeader(expanded: toolExpanded,
                action: "Edited", target: String(localized: "\(files) files"),
                statistics: lines, result: summary.issueCount > 0 ? summary.summary : nil,
                tone: summary.issueCount > 0 ? .failure : .neutral,
                identifier: "agent-grouped-tools-disclosure", targetIsData: false) { toolExpanded.toggle() }
            if toolExpanded {
                VStack(alignment: .leading, spacing: 0) {
                    ForEach(toolGroup, id: \.id) { tool in
                        groupedToolRow(tool)
                    }
                }
                .padding(.leading, ConversationLayoutMetrics.contentInset)
                .accessibilityIdentifier("agent-grouped-tools-viewport")
            }
        }
        .accessibilityElement(children: .contain)
        .accessibilityLabel("File edits, \(summary.summary)")
    }

    @ViewBuilder
    private func groupedToolRow(_ tool: MessageDisplaySnapshot) -> some View {
        let presentation = ToolActivityPresentation.make(
            toolName: tool.toolName,
            summary: tool.toolSummary,
            result: tool.content,
            outcomeKind: tool.toolOutcomeKind,
            commandFeedback: tool.toolCommandFeedback
        )
        let identity = tool.id
        let isExpanded = expandedToolIDs.contains(identity)
        let exitCode = ToolRowPresentationPolicy.nonzeroExitCode(toolName: tool.toolName,
            output: tool.content, feedback: tool.toolCommandFeedback)
        let mcpTitle = ToolRowPresentationPolicy.mcpTitle(toolName: tool.toolName, summary: tool.toolSummary)
        VStack(alignment: .leading, spacing: 0) {
            if tool.toolApprovalGranted == true { grantedRow(for: tool, presentation: presentation) }
            ToolActivityHeader(expanded: isExpanded,
                action: mcpTitle ?? ToolRowPresentationPolicy.action(presentation, diff: tool.toolDiffText, toolName: tool.toolName),
                target: mcpTitle == nil ? tool.toolRelativePath ?? presentation.target : nil,
                path: ToolRowPresentationPolicy.path(toolName: tool.toolName,
                    relativePath: tool.toolRelativePath, target: presentation.target, projectRoot: tool.projectPath),
                exitCode: exitCode,
                statistics: tool.toolDiffText.map { UnifiedDiffStatistics($0) },
                result: (toolExpanded && message.toolName == TerminalToolbox.toolName) || (exitCode != nil && presentation.result == "failed") ? nil
                    : ToolResultDisplay.headerResult(presentation, diff: tool.toolDiffText),
                tone: presentation.resultTone, actions: toolHeaderActions(for: tool),
                identifier: "agent-grouped-tool-disclosure") {
                if isExpanded {
                    expandedToolIDs.remove(identity)
                } else {
                    expandedToolIDs.insert(identity)
                }
            }
            if let instruction = tool.toolUserInstruction {
                declinedInstructionRow(instruction) {
                    if isExpanded {
                        expandedToolIDs.remove(identity)
                    } else {
                        expandedToolIDs.insert(identity)
                    }
                }
            }
            automaticDeclineRow(for: tool)
            if isExpanded {
                toolDetail(for: tool)
            }
        }
    }

    @ViewBuilder
    private var toolCard: some View {
        if let record = message.toolChoiceRecord {
            Text(verbatim: record.lineText)
                .font(LLMiniType.body)
                .foregroundStyle(LLMiniUI.inkMuted)
                .lineLimit(1)
                .truncationMode(.tail)
                .frame(maxWidth: .infinity, minHeight: 28, alignment: .leading)
                .help(record.lineText)
                .accessibilityLabel(record.lineText)
                .accessibilityIdentifier("agent-question-record")
        } else if message.toolName == "generation_notice" || message.toolName == MCPSkillBindingPolicy.noticeToolName {
            Text(verbatim: message.content)
                .font(LLMiniType.caption)
                .foregroundStyle(LLMiniUI.textSecondary)
                .fixedSize(horizontal: false, vertical: true)
                .frame(maxWidth: .infinity, minHeight: 28, alignment: .leading)
                .accessibilityIdentifier(message.toolName == "generation_notice" ? "generation-repetition-notice" : "mcp-skill-notice")
        } else if message.toolName == "media_preparation" {
            mediaPreparationCard
        } else if message.toolName == CouncilToolProvider.toolName {
            councilToolCard
        } else if message.toolName == SubagentToolProvider.toolName {
            subagentToolCard
        } else {
            standardToolCard
        }
    }

    private var subagentResultLabel: String {
        switch message.subagentStatus {
        case .completed: String(localized: "Completed")
        case .incomplete: String(localized: "Incomplete")
        case .cancelled: String(localized: "Cancelled")
        case .failed: String(localized: "Failed")
        case .pausedResumable, .pausedForContext, .pausedByUser, .interruptedByShutdown:
            String(localized: "Paused")
        case .queued: String(localized: "Running")
        case .running, .compacting, .recovering, .retryBackoff, .waitingForApproval:
            String(localized: "Running")
        case nil:
            message.content.isEmpty ? String(localized: "Running")
                : ToolActivityPresentation.label(for: message.toolOutcomeKind ?? .unknown)
        }
    }

    private var subagentToolCard: some View {
        let label = [String(localized: "Subagent"), message.subagentTitle ?? "",
            String(localized: "Step \(message.subagentStepCount)"), subagentResultLabel]
            .filter { !$0.isEmpty }.joined(separator: " · ")
        return VStack(alignment: .leading, spacing: 0) {
            Button { toolExpanded.toggle() } label: {
                HStack(spacing: ConversationLayoutMetrics.railSpacing) {
                    Image(systemName: "person.2")
                        .font(.system(size: 13))
                        .frame(width: ConversationLayoutMetrics.railWidth)
                    Text(verbatim: label)
                        .font(LLMiniType.body)
                        .lineLimit(1).truncationMode(.middle)
                        .frame(maxWidth: .infinity, alignment: .leading)
                    Image(systemName: "chevron.right")
                        .font(.system(size: 9, weight: .semibold))
                        .rotationEffect(.degrees(toolExpanded ? 90 : 0))
                        .frame(width: 24)
                }
                .foregroundStyle(LLMiniUI.inkMuted)
                .frame(minHeight: 28)
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .help(label)
            .accessibilityLabel(label)
            .accessibilityValue(toolExpanded ? String(localized: "Expanded") : String(localized: "Collapsed"))
            .accessibilityIdentifier("agent-subagent-disclosure")
            if toolExpanded {
                VStack(alignment: .leading, spacing: LLMiniUI.Space.sm) {
                    ForEach(message.subagentTools) { tool in
                        groupedToolRow(tool)
                    }
                    if message.subagentTools.isEmpty {
                        ForEach(message.subagentHistory, id: \.callID) { result in
                            DisclosureGroup {
                                ToolResultDetailViewport(preview: ToolResultRenderPolicy.preview(result.content))
                            } label: {
                                Text(verbatim: (MCPToolLabels.shared.tool(result.toolName)?.label ?? result.toolName) + " · " + ToolActivityPresentation.label(for: result.outcomeKind))
                                    .font(LLMiniType.caption)
                                    .foregroundStyle(LLMiniUI.inkMuted)
                            }
                        }
                    }
                    if let report = message.subagentReport {
                        Text(verbatim: report)
                            .font(LLMiniType.caption)
                            .foregroundStyle(LLMiniUI.textSecondary)
                            .fixedSize(horizontal: false, vertical: true)
                            .textSelection(.enabled)
                    }
                }
                .padding(.leading, ConversationLayoutMetrics.contentInset)
                .padding(.vertical, LLMiniUI.Space.sm)
                .accessibilityIdentifier("agent-subagent-steps")
            }
        }
    }

    /// An app-owned notice about supplied media, not a model analysis or tool
    /// completion. Keep the size change visible without opening a disclosure.
    private var mediaPreparationCard: some View {
        StandardToolCardLayout {
            HStack(alignment: .top, spacing: 8) {
                Image(systemName: "photo.on.rectangle.angled")
                    .foregroundStyle(LLMiniUI.textSecondary)
                    .accessibilityHidden(true)
                VStack(alignment: .leading, spacing: 4) {
                    Text("Image preparation")
                        .font(LLMiniType.captionStrong)
                    Text(verbatim: message.content)
                        .font(LLMiniType.caption)
                        .foregroundStyle(LLMiniUI.textSecondary)
                        .fixedSize(horizontal: false, vertical: true)
                        .textSelection(.enabled)
                }
                .frame(maxWidth: .infinity, alignment: .leading)
            }
            .padding(.vertical, 6)
        }
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("media-preparation-notice")
    }

    /// An ordinary Agent tool call.
    @ViewBuilder
    private var standardToolCard: some View {
        let presentation = ToolActivityPresentation.make(
            toolName: message.toolName,
            summary: message.toolSummary,
            result: message.content,
            outcomeKind: message.toolOutcomeKind,
            commandFeedback: message.toolCommandFeedback
        )
        if message.toolName == "agent_completed" {
            AgentCompletionLine(summary: message.toolSummary)
        } else {
            let exitCode = ToolRowPresentationPolicy.nonzeroExitCode(toolName: message.toolName,
                output: message.content, feedback: message.toolCommandFeedback)
            let mcpTitle = ToolRowPresentationPolicy.mcpTitle(toolName: message.toolName, summary: message.toolSummary)
            VStack(alignment: .leading, spacing: 0) {
                if message.toolApprovalGranted == true { grantedRow(for: message, presentation: presentation) }
                ToolActivityHeader(expanded: toolExpanded,
                    action: mcpTitle ?? ToolRowPresentationPolicy.action(presentation, diff: message.toolDiffText, toolName: message.toolName),
                    target: mcpTitle == nil ? message.toolRelativePath ?? presentation.target : nil,
                    path: ToolRowPresentationPolicy.path(toolName: message.toolName,
                        relativePath: message.toolRelativePath, target: presentation.target, projectRoot: message.projectPath),
                    exitCode: toolExpanded && message.toolName == TerminalToolbox.toolName ? nil : exitCode,
                    statistics: message.toolDiffText.map { UnifiedDiffStatistics($0) },
                    result: (toolExpanded && message.toolName == TerminalToolbox.toolName) || (exitCode != nil && presentation.result == "failed") ? nil
                        : ToolResultDisplay.headerResult(presentation, diff: message.toolDiffText),
                    tone: presentation.resultTone, actions: toolHeaderActions(for: message)) {
                    toolExpanded.toggle()
                }
                if message.toolName == AppLaunchObservationPolicy.toolName,
                   message.toolScreenRecordingNotice {
                    AppObservationPermissionNoticeView(missing: AppObservationPermissions.missing(
                        in: SystemComputerPermissionClient.shared.currentState()))
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding(.leading, ConversationLayoutMetrics.contentInset)
                }
                if let instruction = message.toolUserInstruction {
                    declinedInstructionRow(instruction) { toolExpanded.toggle() }
                }
                automaticDeclineRow(for: message)
                if toolExpanded {
                    toolDetail(for: message)
                }
            }
        }
    }

    private func grantedRow(for tool: MessageDisplaySnapshot, presentation: ToolActivityPresentation) -> some View {
        HStack(spacing: LLMiniUI.Space.sm) {
            Image(systemName: "checkmark")
                .font(.system(size: 13, weight: .regular))
                .frame(width: ConversationLayoutMetrics.railWidth)
                .padding(.trailing, ConversationLayoutMetrics.railSpacing - LLMiniUI.Space.sm)
            Text("Granted").font(LLMiniType.body)
            if let path = ToolRowPresentationPolicy.path(toolName: tool.toolName,
                relativePath: tool.toolRelativePath, target: presentation.target, projectRoot: tool.projectPath) {
                WorkspaceFileChip(path: path)
            } else if let target = MCPToolLabels.shared.tool(tool.toolName ?? "", summary: tool.toolSummary)?.server ?? presentation.target {
                Text(verbatim: target)
                    .font(LLMiniType.body)
                    .lineLimit(1).truncationMode(.middle)
                    .help(target)
            }
            Spacer(minLength: 0)
        }
        .foregroundStyle(LLMiniUI.inkMuted)
        .frame(minHeight: 28)
        .accessibilityIdentifier("agent-tool-granted")
    }

    private func declinedInstructionRow(_ instruction: String, onToggle: @escaping () -> Void) -> some View {
        let firstLine = instruction.trimmingCharacters(in: .whitespacesAndNewlines)
            .split(whereSeparator: \.isNewline).first.map(String.init) ?? ""
        return Button(action: onToggle) {
            Text("Declined — \(firstLine)")
                .font(LLMiniType.caption)
                .foregroundStyle(LLMiniUI.inkMuted)
                .lineLimit(1)
                .truncationMode(.tail)
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(.leading, ConversationLayoutMetrics.contentInset)
                .padding(.bottom, LLMiniUI.Space.xs)
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityIdentifier("agent-tool-user-response")
    }

    /// A call refused without a question in a run a schedule started: the
    /// reason and what the user can do, in the user's language.
    @ViewBuilder
    private func automaticDeclineRow(for tool: MessageDisplaySnapshot) -> some View {
        if tool.toolOutcomeKind == .declined,
           let decline = UnattendedApprovalDecline.recognise(declinedResult: tool.content) {
            Text(decline.userNote)
                .font(LLMiniType.caption)
                .foregroundStyle(LLMiniUI.inkMuted)
                .fixedSize(horizontal: false, vertical: true)
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(.leading, ConversationLayoutMetrics.contentInset)
                .padding(.bottom, LLMiniUI.Space.xs)
                .accessibilityIdentifier("agent-tool-automatic-decline")
        }
    }

    private func toolDetail(for tool: MessageDisplaySnapshot) -> some View {
        let display = ToolResultDisplay.make(toolName: tool.toolName, content: tool.content,
            diff: tool.toolDiffText, userInstruction: tool.toolUserInstruction)
        let preview = display.styling == .diff ? ToolDiffPreviewPolicy.numbered(display.text)
            : ToolResultRenderPolicy.preview(display.text).text
        let text = MCPToolResultText.display(preview, toolName: tool.toolName)
        return ToolDetailSurface(
            request: ToolRowPresentationPolicy.request(saved: tool.toolRequestText, summary: tool.toolSummary.map { MCPToolLabels.shared.displayText($0) }),
            text: tool.toolName == TerminalToolbox.toolName ? tool.content : (text.isEmpty ? String(localized: "No text was returned.") : text),
            styling: display.styling, terminal: tool.toolName == TerminalToolbox.toolName,
            projectRoot: tool.projectPath, duration: toolDuration(tool)) {
            toolDetailFooter(for: tool)
        }
    }

    private func toolDuration(_ tool: MessageDisplaySnapshot) -> TimeInterval? {
        tool.duration
    }

    @ViewBuilder
    private func toolDetailFooter(for tool: MessageDisplaySnapshot) -> some View {
        let fingerprint = SkillReadFingerprint.digest(
            toolName: tool.toolName, content: tool.content, outcome: tool.toolOutcomeKind)
        let reviewText = tool.toolUserInstruction.map {
            ToolResultDisplay.make(toolName: tool.toolName, content: tool.content,
                diff: tool.toolDiffText, userInstruction: $0).text
        } ?? tool.content
        let truncated = ToolResultRenderPolicy.preview(reviewText).isTruncated
        let rewind = tool.toolRelativePath != nil && tool.toolRunIdentifier != nil && onRewindTool != nil
        if tool.toolComputerDiagnostic != nil || fingerprint != nil || truncated || rewind
            || tool.toolRelativePath != nil {
            VStack(alignment: .leading, spacing: LLMiniUI.Space.sm) {
                if let diagnostic = tool.toolComputerDiagnostic {
                    DisclosureGroup("Failure details") {
                        VStack(alignment: .leading, spacing: 4) {
                            Text(diagnostic.stage.explanation)
                                .fixedSize(horizontal: false, vertical: true)
                            Text(verbatim: diagnostic.storageToken)
                                .font(LLMiniType.monoSmall)
                        }
                        .textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading)
                    }
                    .accessibilityIdentifier("computer.failureDetails")
                }
                if let fingerprint {
                    Text("Skill fingerprint (SHA-256): \(fingerprint)")
                        .font(LLMiniType.monoSmall)
                        .textSelection(.enabled)
                        .fixedSize(horizontal: false, vertical: true)
                        .accessibilityIdentifier("skill.fingerprint")
                }
                if truncated {
                    Text("Showing a bounded preview of \(reviewText.utf8.count.formatted()) bytes.")
                        .fixedSize(horizontal: false, vertical: true)
                }
                if tool.toolRelativePath != nil {
                    FileAfterEditPreview(text: tool.toolResultingFileText,
                        truncated: tool.toolResultingFileTruncated == true)
                }
                if rewind, let onRewindTool {
                    Button("Rewind this file") { onRewindTool(tool) }
                        .accessibilityIdentifier("agent.rewindFile")
                        .conversationGeometrySurface(rewindAllowed && canRewindTool(tool) ? "rewind-enabled" : "rewind-disabled")
                        .buttonStyle(.plain)
                        .foregroundStyle(LLMiniUI.textPrimary)
                        .disabled(!rewindAllowed || !canRewindTool(tool))
                }
            }
            .font(LLMiniType.caption)
            .foregroundStyle(LLMiniUI.inkMuted)
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(.horizontal, LLMiniUI.Space.lg)
            .padding(.vertical, LLMiniUI.Space.md)
            .overlay(alignment: .top) { Rectangle().fill(LLMiniUI.line).frame(height: 1) }
        }
    }

    private func toolHeaderActions(for tool: MessageDisplaySnapshot) -> [ToolHeaderAction] {
        let copied = copiedToolID == tool.id
        let display = ToolResultDisplay.make(toolName: tool.toolName, content: tool.content,
            diff: tool.toolDiffText, userInstruction: tool.toolUserInstruction)
        let empty = display.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        return [
            ToolHeaderAction(id: "copy", symbol: copied ? "checkmark" : "doc.on.doc",
                help: copied ? String(localized: "Copied") : String(localized: "Copy"), disabled: empty) {
                NSPasteboard.general.clearContents()
                NSPasteboard.general.setString(display.text, forType: .string)
                copiedToolID = tool.id
                Task {
                    try? await Task.sleep(for: .seconds(2))
                    if copiedToolID == tool.id { copiedToolID = nil }
                }
            },
            ToolHeaderAction(id: "open", symbol: "arrow.up.left.and.arrow.down.right",
                help: String(localized: "Open in a window"), disabled: empty) {
                fullText = TranscriptFullText(
                    title: MCPToolLabels.shared.tool(tool.toolName ?? "", summary: tool.toolSummary)?.label
                        ?? tool.toolRelativePath ?? tool.toolSummary ?? String(localized: "Tool result"),
                    text: display.text, monospaced: true, styling: display.styling)
            },
        ]
    }

    /// Council is product output, not a terminal command. Keep the three role
    /// hand-offs behind one collapsed, vertically readable disclosure while
    /// the Chair's final answer remains the prominent assistant message.
    private var councilToolCard: some View {
        let presentation = CouncilResultPresentation.make(
            content: message.content,
            outcomeKind: message.toolOutcomeKind
        )
        return StandardToolCardLayout {
            VStack(alignment: .leading, spacing: 4) {
                Button {
                    toolExpanded.toggle()
                } label: {
                    HStack(spacing: 9) {
                        Image(systemName: "person.3.sequence")
                            .font(.system(size: 12, weight: .medium))
                            .symbolRenderingMode(.monochrome)
                            .frame(width: 14)
                            .foregroundStyle(LLMiniUI.textSecondary)
                        Text(presentation.isComplete ? String(localized: "Council complete") : String(localized: "Council incomplete"))
                            .font(LLMiniType.control)
                            .foregroundStyle(LLMiniUI.textPrimary)
                            .lineLimit(1)
                        Spacer(minLength: 8)
                        Text("View stages")
                            .font(LLMiniType.micro)
                            .foregroundStyle(LLMiniUI.textTertiary)
                        Image(systemName: "chevron.right")
                            .font(.system(size: 9, weight: .semibold))
                            .rotationEffect(.degrees(toolExpanded ? 90 : 0))
                            .foregroundStyle(LLMiniUI.textTertiary)
                    }
                    .padding(.horizontal, 8)
                    .padding(.vertical, 5)
                    .frame(minHeight: LLMiniUI.agentRowHeight)
                }
                .buttonStyle(.plain)
                .accessibilityIdentifier("council-result-disclosure")
                .accessibilityValue(toolExpanded ? "Expanded" : "Collapsed")

                if toolExpanded {
                    VStack(alignment: .leading, spacing: 10) {
                        Text("1 model · \(CouncilResultPresentation.rolePath)")
                            .font(LLMiniType.micro)
                            .foregroundStyle(LLMiniUI.textSecondary)

                        ToolResultSectionViewport(maximumHeight: LLMiniUI.detailMaximumHeight) {
                            VStack(alignment: .leading, spacing: 12) {
                                ForEach(presentation.roles) { role in
                                    councilRoleSummary(role)
                                }
                            }
                        }
                        .accessibilityIdentifier("council-result-viewport")

                        HStack {
                            Spacer(minLength: 0)
                            Button {
                                NSPasteboard.general.clearContents()
                                NSPasteboard.general.setString(
                                    presentation.copyText,
                                    forType: .string
                                )
                                copiedCouncilDetails = true
                                Task {
                                    try? await Task.sleep(for: .seconds(2))
                                    copiedCouncilDetails = false
                                }
                            } label: {
                                Label(
                                    copiedCouncilDetails ? "Copied" : "Copy details",
                                    systemImage: copiedCouncilDetails
                                        ? "checkmark"
                                        : "doc.on.doc"
                                )
                            }
                            .buttonStyle(.plain)
                        }
                        .font(LLMiniType.micro)
                    }
                    .padding(10)
                    .llminiSurface(cornerRadius: LLMiniUI.Radius.sm)
                }
            }
        }
        .accessibilityElement(children: .contain)
        .accessibilityLabel(presentation.headline)
    }

    private func councilRoleSummary(_ role: CouncilRoleSummary) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 6) {
                Text(role.role.rawValue)
                    .font(LLMiniType.captionStrong)
                    .foregroundStyle(LLMiniUI.textPrimary)
                if role.personaName != role.role.rawValue {
                    Text(role.personaName)
                        .font(LLMiniType.caption)
                        .foregroundStyle(LLMiniUI.textTertiary)
                        .lineLimit(1)
                }
            }
            Text(role.summary)
                .font(LLMiniType.body)
                .foregroundStyle(LLMiniUI.textSecondary)
                .textSelection(.enabled)
                .fixedSize(horizontal: false, vertical: true)
                .frame(maxWidth: .infinity, alignment: .leading)
        }
    }

    private var userBubble: some View {
        let prompt = UserPromptPresentation.inlineText(message.content)
        let collapses = UserPromptPresentation.isLong(message.content)
        return VStack(alignment: .trailing, spacing: LLMiniUI.Space.sm) {
            if !message.imagePaths.isEmpty {
                attachmentsView
            }
            if !message.docPaths.isEmpty {
                docChips
            }
            if let noteCaption {
                FeedNoteBubble(caption: noteCaption, text: prompt)
                    .opensLinks(in: prompt)
                    .confirmsLinkOpening()
                    .conversationGeometrySurface("user")
            } else {
                FeedPromptBubble(text: prompt, collapses: collapses, expanded: $userMessageExpanded) { EmptyView() }
                    .opensLinks(in: prompt)
                    .confirmsLinkOpening()
                    .conversationGeometrySurface("user")
                if let step = message.deliveredAfterStep {
                    Text(String(localized: "Delivered after step \(step)"))
                        .font(FeedType.small).foregroundStyle(LLMiniUI.textMuted)
                        .accessibilityIdentifier("user-message-delivered")
                }
            }
            // Copy and Edit appear under the pointer, in the gap below the
            // prompt: the feed keeps the canvas rhythm and loses neither.
            HStack(spacing: LLMiniUI.Space.xxs) {
                TranscriptIconButton(symbol: copiedMessage ? "checkmark" : "doc.on.doc",
                    help: copiedMessage ? String(localized: "Copied") : String(localized: "Copy")) {
                    copyMessage(message.content)
                }
                .accessibilityIdentifier("user-message-copy")
                .conversationGeometrySurface("user-message-copy")
                if let onEdit {
                    TranscriptIconButton(symbol: "pencil",
                        help: String(localized: "Edit this message and regenerate the following response"),
                        action: onEdit)
                        .conversationGeometrySurface("edit-message")
                }
            }
            .opacity(userMessageHovering || copiedMessage ? 1 : 0)
            .padding(.top, -4)
        }
        .frame(maxWidth: .infinity, alignment: .trailing)
        // The hover region spans the prompt, the gap and the buttons, so the
        // pointer can move down onto Copy or Edit without hiding them. Only
        // the layout box gives the hanging row back to the gap below: all of
        // it but the 4 pt it rises into the prompt's spacing, exactly as the
        // row's own clamped height did before.
        .contentShape(Rectangle())
        .onHover { userMessageHovering = $0 }
        .conversationGeometrySurface("user-hover-region")
        .padding(.bottom, -20)
    }

    private var assistantRow: some View {
        let parsed = presentedAssistant
        let visibleNotes = AgentUXPresentationPolicy.textRemovingTerminalMarker(parsed.answer)
        let hasVisibleAnswer = !visibleNotes.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        let reasoningPasses = reasoningGroup.isEmpty ? [message] : reasoningGroup
        // No avatar: the answer starts at the column's left edge, like the
        // composer and every tool row above it.
        return HStack(alignment: .top, spacing: 0) {
            VStack(alignment: .leading, spacing: LLMiniUI.Space.md) {
                if assistantPresentation != .answerOnly,
                   reasoningPasses.contains(where: { pass in
                       !reasoningText(for: pass).isEmpty
                   }) {
                    thinkingCard(
                        parsed: (reasoningGroup.last ?? message).parsedThinking
                    )
                }

                if let limit = message.chatOutputLimit,
                   assistantPresentation != .thinkingOnly || !hasVisibleAnswer {
                    VStack(alignment: .leading, spacing: LLMiniUI.Space.xs) {
                        Text(limit == "reasoning"
                            ? String(localized: "The output limit was reached during reasoning.")
                            : String(localized: "The response reached the output limit."))
                            .font(LLMiniType.caption)
                            .foregroundStyle(LLMiniUI.textSecondary)
                        if let onContinue {
                            Button("Continue", action: onContinue)
                                .accessibilityIdentifier("chat-continue-response")
                        }
                    }
                }
                if assistantPresentation != .thinkingOnly {
                    answerCard(parsed: parsed)
                    if hasVisibleAnswer,
                       let generatingActivity {
                        activityView(generatingActivity)
                    }
                    if hasVisibleAnswer { KnowledgeCitationButtons(data: message.knowledgeCitationData, identity: message.knowledgeIdentity) }
                    if showsAssistantFooter,
                       AssistantTranscriptPresentationPolicy.showsFooter(
                        answer: parsed.answer,
                        isActiveAgentRun: isActiveAgentRun
                    ) {
                        assistantFooter(parsed: parsed)
                    }
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .conversationGeometrySurface("assistant-content")
        }
    }

    private func reasoningText(for pass: MessageDisplaySnapshot) -> String {
        AssistantReasoningText.value(pass.parsedThinking)
    }

    private func thinkingCard(
        parsed: ThinkingParser.Result
    ) -> some View {
        let ownsLiveStatus = AssistantTranscriptPresentationPolicy.reasoningOwnsLiveStatus(
            parsed: parsed, activityState: liveReasoningActivity?.state)
        let liveActivity = ownsLiveStatus ? liveReasoningActivity : nil
        let phase = AgentUXPresentationPolicy.thinkingPhase(
            isFinished: parsed.isThinkingFinished || (isActiveAgentRun && liveActivity == nil),
            isLive: liveActivity != nil || generatingActivity != nil,
            runStatus: agentRunStatus,
            content: reasoningGroup.last?.content ?? message.content
        )
        let passes = reasoningGroup.isEmpty ? [message] : reasoningGroup
        let fullReasoning = { () -> String in
            passes.enumerated().compactMap { index, pass -> String? in
                let value = self.reasoningText(for: pass)
                guard !value.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return nil }
                return passes.count > 1 ? String(localized: "Pass \(index + 1)") + "\n" + value : value
            }.joined(separator: "\n\n")
        }
        return VStack(alignment: .leading, spacing: 0) {
            ToolActivityHeader(
                expanded: isReasoningExpanded,
                action: phase == .working ? (showsLiveReasoningStatus ? String(localized: "Reasoning…") : String(localized: "Reasoning")) : phase.label(receipts: passes.flatMap(\.reasoningLimitReceipts)),
                result: reasoningCaption ?? (reasoningGroup.count > 1 ? String(localized: "\(reasoningGroup.count) passes") : nil),
                actions: [
                    ToolHeaderAction(id: "copy", symbol: copiedMessage ? "checkmark" : "doc.on.doc",
                        help: copiedMessage ? String(localized: "Copied") : String(localized: "Copy reasoning")) {
                        copyMessage(passes.map { self.reasoningText(for: $0) }.filter { !$0.isEmpty }
                            .joined(separator: "\n\n"))
                    },
                    ToolHeaderAction(id: "open", symbol: "arrow.up.left.and.arrow.down.right",
                        help: String(localized: "Open in a window")) {
                        fullText = TranscriptFullText(title: String(localized: "Reasoning"), text: fullReasoning())
                    },
                ],
                identifier: "agent-thinking-toggle",
                showsLiveReasoning: phase == .working && ownsLiveStatus && showsLiveReasoningStatus,
                streamActivity: streamActivity
            ) {
                if let reasoningExpansion {
                    reasoningExpansion.wrappedValue.toggle()
                } else {
                    thinkingExpanded.toggle()
                }
            }

            if isReasoningExpanded {
                // Hidden token-invalidated text previously exhausted
                // AttributeGraph. Mount only the expanded, throttled reader.
                ReasoningMarkdownDetail(text: fullReasoning())
            }
        }
        .accessibilityIdentifier("agent-thinking-disclosure")
    }

    @ViewBuilder
    private func answerCard(parsed: ThinkingParser.Result) -> some View {
        let visibleAnswer = AgentUXPresentationPolicy.textRemovingTerminalMarker(
            parsed.answer
        )
        if visibleAnswer.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            if parsed.thinking?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty != false {
                // A running Agent task shows its live status once, at the
                // bottom of the transcript (AgentLiveStatusRow).
                if !isActiveAgentRun, let generatingActivity {
                    activityView(generatingActivity)
                } else if generatingActivity == nil,
                          let marker = AgentUXPresentationPolicy.terminalMarkerCaption(parsed.answer) {
                    // A run stopped before its first word used to leave
                    // "Worked for 5m 18s" above an empty row.
                    Text(marker)
                        .font(LLMiniType.body)
                        .foregroundStyle(LLMiniUI.textSecondary)
                }
            }
        } else {
            MarkdownText(
                text: visibleAnswer,
                projectPath: message.projectPath
            )
            .font(.system(size: proseFontSize))
            .environment(\.markdownProseSize, proseFontSize)
            .padding(.vertical, proseFontSize >= 15 ? 0 : 2)
        }
    }

    private func activityView(
        _ activity: RunActivityPresentation
    ) -> some View {
        VStack(alignment: .leading, spacing: 7) {
            HStack(spacing: 9) {
                // Only the text leaf polls prefill; the surrounding transcript
                // and its elapsed clock do not depend on token callbacks.
                RunEyeView(behaviour: RunMarkPolicy.behaviour(for: activity.state), side: 16)
                PromptProcessingStatusText(state: activity.state, promptPercentage: promptPercentage, streamActivity: streamActivity)
                if let step = activity.step,
                   let maximum = activity.maximumSteps {
                    Text("\(step)/\(maximum)")
                        .monospacedDigit()
                        .foregroundStyle(LLMiniUI.textTertiary)
                }
            }
            if !activity.tasks.isEmpty {
                VStack(alignment: .leading, spacing: 4) {
                    ForEach(activity.tasks.suffix(5)) { task in
                        HStack(spacing: 6) {
                            Image(systemName: taskStatusIcon(task.status))
                                .foregroundStyle(taskStatusColor(task.status))
                                .frame(width: 12)
                            Text(MCPToolLabels.shared.displayText(task.title))
                                .lineLimit(1)
                            if !task.dependencies.isEmpty {
                                Image(systemName: "arrow.turn.down.right")
                                    .font(.system(size: 8))
                                    .foregroundStyle(LLMiniUI.textTertiary)
                            }
                        }
                    }
                }
                .padding(.leading, 22)
            }
        }
        .font(LLMiniType.caption)
        .foregroundStyle(LLMiniUI.textSecondary)
        .accessibilityElement(children: .combine)
    }

    private func taskStatusIcon(_ status: AgentRuntime.TaskStatus) -> String {
        switch status {
        case .pending: "circle"
        case .running: "circle.dotted"
        case .done: "checkmark.circle.fill"
        case .blocked: "exclamationmark.triangle.fill"
        }
    }

    private func taskStatusColor(_ status: AgentRuntime.TaskStatus) -> Color {
        switch status {
        case .pending, .done: LLMiniUI.inkMuted
        case .running, .blocked: LLMiniUI.ink
        }
    }

    private func assistantFooter(parsed: ThinkingParser.Result) -> some View {
        let speaking = SpeechPlayback.shared.messageID == message.id
        return HStack(spacing: LLMiniUI.Space.xxs) {
            TranscriptIconButton(symbol: copiedMessage ? "checkmark" : "doc.on.doc",
                help: copiedMessage ? String(localized: "Copied") : String(localized: "Copy"),
                disabled: parsed.answer.isEmpty && message.content.isEmpty) {
                copyMessage(AssistantTranscriptPresentationPolicy.visibleAnswer(parsed.answer))
            }
            TranscriptIconButton(symbol: speaking ? "stop.fill" : "speaker.wave.2",
                help: speaking ? String(localized: "Stop speaking")
                    : String(localized: "Read aloud") + " — " + String(localized: "right-click for voice"),
                disabled: isActiveAgentRun || generatingActivity != nil
                    || parsed.answer.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty) {
                if speaking { SpeechPlayback.shared.stop() }
                else {
                    SpeechPlayback.shared.speak(parsed.answer, messageID: message.id, voiceIdentifier: speechVoice)
                    speechErrorShown = SpeechPlayback.shared.error != nil
                }
            }
            .contextMenu {
                Picker("Voice and language", selection: $speechVoice) {
                    Text("Match answer language").tag("")
                    ForEach(SpeechPlayback.shared.voiceChoices, id: \.identifier) { voice in
                        Text(verbatim: "\(voice.name) — \(DictationLanguagePolicy.displayName(voice.language))").tag(voice.identifier)
                    }
                }
            }
            .alert("Read aloud", isPresented: $speechErrorShown) {
                Button("OK", role: .cancel) {}
            } message: { Text(SpeechPlayback.shared.error ?? "") }
            .onChange(of: speechVoice) { SpeechPlayback.shared.stop() }
            .onAppear { SpeechPlayback.shared.loadVoiceChoices() }
            if canRegenerate, let onRegenerate {
                TranscriptIconButton(symbol: "arrow.clockwise",
                    help: String(localized: "Regenerate this response"), action: onRegenerate)
                    .conversationGeometrySurface("regenerate-message")
            }
            let details = [
                message.tokensPerSecond > 0 ? completionMetricsCaption : nil,
                message.modelName.flatMap { $0.isEmpty ? nil : $0 },
            ].compactMap { $0 }
            if !details.isEmpty {
                Text(verbatim: details.joined(separator: " · "))
                    .font(LLMiniType.caption)
                    .monospacedDigit()
                    .foregroundStyle(LLMiniUI.inkFaint)
                    .lineLimit(1)
                    .truncationMode(.middle)
                    .padding(.leading, LLMiniUI.Space.sm)
            }
        }
        .padding(.leading, -LLMiniUI.Space.sm)
    }

    private var completionMetricsCaption: String {
        ResponseDurationPresentationPolicy.completionMetricsCaption(
            tokensPerSecond: message.tokensPerSecond
        )
    }

    private var docChips: some View {
        HStack(spacing: 6) {
            ForEach(message.docPaths, id: \.self) { path in
                HStack(spacing: 4) {
                    Image(systemName: "doc.text")
                    Text(URL(fileURLWithPath: path).lastPathComponent)
                        .lineLimit(1)
                }
                .font(LLMiniType.caption)
                .padding(.horizontal, 8)
                .frame(height: 24)
                .background(
                    RoundedRectangle(cornerRadius: LLMiniUI.Radius.sm)
                        .fill(LLMiniUI.subtleFill)
                        .overlay(
                            RoundedRectangle(cornerRadius: LLMiniUI.Radius.sm)
                                .strokeBorder(LLMiniUI.divider)
                        )
                )
            }
        }
    }

    private var attachmentsView: some View {
        HStack(spacing: 6) {
            ForEach(message.imagePaths, id: \.self) { path in
                BoundedAttachmentThumbnail(path: path)
            }
        }
    }

    private func copyMessage(_ text: String) {
        guard !text.isEmpty else { return }
        copyTranscriptText(text)
        copiedMessage = true
        Task {
            try? await Task.sleep(for: .seconds(2))
            copiedMessage = false
        }
    }
}

/// Paragraphs are parsed inline-only, so list markers would stay literal
/// hyphens. They become a bullet or number followed by a tab, which the
/// paragraph renderer gives a hanging indent.
enum MarkdownListMarkers {
    static func normalized(_ text: String) -> String {
        guard text.contains("- ") || text.contains("* ") || text.contains("+ ") || text.contains(". ") else {
            return text
        }
        var inFence = false
        return text.components(separatedBy: "\n").map { line -> String in
            if line.hasPrefix("```") { inFence.toggle(); return line }
            guard !inFence else { return line }
            let indentCount = line.prefix { $0 == " " }.count
            let body = line.dropFirst(indentCount)
            let indent = String(repeating: "\t", count: min(3, indentCount / 2))
            for marker in ["- ", "* ", "+ "] where body.hasPrefix(marker) {
                return indent + "\u{2022}\t" + body.dropFirst(marker.count)
            }
            let digits = body.prefix { $0.isNumber }
            if !digits.isEmpty, digits.count <= 3 {
                let rest = body.dropFirst(digits.count)
                if rest.hasPrefix(". ") || rest.hasPrefix(") ") {
                    return indent + digits + ".\t" + rest.dropFirst(2)
                }
            }
            return line
        }.joined(separator: "\n")
    }
}

enum ThinkingParser {
    struct Result {
        var thinking: String?
        var isThinkingFinished: Bool
        var answer: String
    }

    static func parse(_ content: String) -> Result {
        parse(content, preservingAnswerIndentation: false)
    }

    static func parse(_ content: String, preservingAnswerIndentation: Bool) -> Result {
        var cursor = content.startIndex
        var depth = 0
        var reasoning: [String] = []
        var answers: [String] = []
        var pending = ""
        var sawMarker = false
        func append(_ text: String, to blocks: inout [String], preserveIndentation: Bool = false) {
            let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmed.isEmpty {
                blocks.append(preserveIndentation ? text.trimmingCharacters(in: .newlines) : trimmed)
            }
        }
        while cursor < content.endIndex {
            let opening = content.range(of: "<think>", range: cursor..<content.endIndex)
            let closing = content.range(of: "</think>", range: cursor..<content.endIndex)
            let isOpening = opening != nil && (closing == nil || opening!.lowerBound < closing!.lowerBound)
            guard let marker = isOpening ? opening : closing else { break }
            sawMarker = true
            pending += content[cursor..<marker.lowerBound]
            if isOpening {
                if depth == 0 {
                    append(pending, to: &answers, preserveIndentation: preservingAnswerIndentation)
                    pending = ""
                }
                depth += 1
            } else {
                // An unmatched close ends an implicit block pre-opened by the
                // model's template. Explicit nested blocks share one body.
                depth = max(0, depth - 1)
                if depth == 0 {
                    append(pending, to: &reasoning)
                    pending = ""
                }
            }
            cursor = marker.upperBound
        }
        guard sawMarker else { return Result(thinking: nil, isThinkingFinished: true, answer: content) }
        pending += content[cursor...]
        if depth > 0 { append(pending, to: &reasoning) }
        else { append(pending, to: &answers, preserveIndentation: preservingAnswerIndentation) }
        return Result(thinking: reasoning.joined(separator: "\n\n"),
            isThinkingFinished: depth == 0, answer: answers.joined(separator: "\n\n"))
    }
}

struct MarkdownTableBlock: Equatable, Sendable {
    enum Alignment: Equatable, Sendable {
        case leading, center, trailing
    }

    let headers: [String]
    let rows: [[String]]
    let alignments: [Alignment]

    init(headers: [String], rows: [[String]], alignments: [Alignment]? = nil) {
        self.headers = headers
        self.rows = rows
        self.alignments = alignments ?? headers.map { _ in .leading }
    }
}

/// GitHub-flavoured tables: optional outer pipes, `\|` and pipes inside code
/// spans as cell text, alignment colons, short rows padded and extra cells
/// dropped. A line without a pipe ends a table. The header that ends a message
/// is a table while it is written, and a row that has only begun is not drawn.
enum MarkdownTableParsingPolicy {
    enum Block: Equatable, Sendable {
        case text(String)
        case table(MarkdownTableBlock)
    }

    static let maximumColumns = 32
    /// A longer table continues as another table under the same header.
    static let maximumRows = 100

    static func blocks(in source: String) -> [Block] {
        let lines = source.split(
            separator: "\n",
            omittingEmptySubsequences: false
        ).map(String.init)
        var result: [Block] = []
        var pendingText: [String] = []
        var index = 0

        func flushText() {
            let value = pendingText.joined(separator: "\n")
                .trimmingCharacters(in: .whitespacesAndNewlines)
            if !value.isEmpty {
                result.append(.text(value))
            }
            pendingText.removeAll(keepingCapacity: true)
        }

        while index < lines.count {
            if index + 1 == lines.count, let headers = startedHeader(lines[index]) {
                flushText()
                result.append(.table(.init(headers: headers, rows: [])))
                break
            }
            guard index + 1 < lines.count,
                  let headers = cells(in: lines[index]),
                  !headers.isEmpty, headers.count <= maximumColumns,
                  let alignments = alignments(
                      in: lines[index + 1],
                      columns: headers.count,
                      isLastLine: index + 2 == lines.count
                  )
            else {
                pendingText.append(lines[index])
                index += 1
                continue
            }

            flushText()
            index += 2
            var rows: [[String]] = []
            while index < lines.count, let row = cells(in: lines[index]) {
                index += 1
                if index == lines.count, row.allSatisfy(\.isEmpty) { break }
                if rows.count == maximumRows {
                    result.append(.table(.init(headers: headers, rows: rows, alignments: alignments)))
                    rows.removeAll(keepingCapacity: true)
                }
                rows.append(
                    Array(row.prefix(headers.count))
                        + repeatElement("", count: max(0, headers.count - row.count))
                )
            }
            result.append(.table(.init(headers: headers, rows: rows, alignments: alignments)))
        }
        flushText()
        return result
    }

    /// The last line of a message that starts like a table header: while it
    /// is written it is drawn as the header, not as a line of pipes.
    private static func startedHeader(_ line: String) -> [String]? {
        guard line.trimmingCharacters(in: .whitespaces).hasPrefix("|"),
              let headers = cells(in: line), !headers.isEmpty, headers.count <= maximumColumns,
              headers.contains(where: { !$0.isEmpty }), !headers.allSatisfy(isSeparatorCell) else { return nil }
        return headers
    }

    /// The cells of a table line, or nil when the line has no pipe that
    /// separates cells. Quote markers in front of the line are set aside.
    private static func cells(in line: String) -> [String]? {
        var value = Substring(line.trimmingCharacters(in: .whitespaces))
        while value.hasPrefix(">") {
            value = value.dropFirst().drop { $0 == " " || $0 == "\t" }
        }
        let characters = Array(value)
        var cells: [String] = []
        var current = ""
        var separated = false
        var endsWithSeparator = false
        var openTicks = 0
        var position = 0
        while position < characters.count {
            let character = characters[position]
            endsWithSeparator = false
            if character == "\\", position + 1 < characters.count {
                let next = characters[position + 1]
                if next == "|", openTicks > 0 {
                    current.append("|")
                } else {
                    current.append(character)
                    current.append(next)
                }
                position += 2
                continue
            }
            if character == "`" {
                var run = 1
                while position + run < characters.count, characters[position + run] == "`" { run += 1 }
                if openTicks == 0 {
                    if closingRun(of: run, in: characters, after: position + run) { openTicks = run }
                } else if run == openTicks {
                    openTicks = 0
                }
                current += String(repeating: "`", count: run)
                position += run
                continue
            }
            if character == "|", openTicks == 0 {
                cells.append(current)
                current = ""
                separated = true
                endsWithSeparator = true
            } else {
                current.append(character)
            }
            position += 1
        }
        guard separated else { return nil }
        if !endsWithSeparator { cells.append(current) }
        if value.hasPrefix("|") { cells.removeFirst() }
        return cells.map { $0.trimmingCharacters(in: .whitespaces) }
    }

    private static func closingRun(of length: Int, in characters: [Character], after start: Int) -> Bool {
        var position = start
        while position < characters.count {
            guard characters[position] == "`" else { position += 1; continue }
            var run = 0
            while position < characters.count, characters[position] == "`" { run += 1; position += 1 }
            if run == length { return true }
        }
        return false
    }

    /// The alignments a delimiter row gives, or nil when the line is not
    /// one. The last line of a message may be a delimiter row still being
    /// written: its finished cells count and the rest stay leading.
    private static func alignments(
        in line: String,
        columns: Int,
        isLastLine: Bool
    ) -> [MarkdownTableBlock.Alignment]? {
        guard let cells = cells(in: line) else { return nil }
        if cells.count == columns, cells.allSatisfy(isSeparatorCell) {
            return cells.map(alignment)
        }
        let body = line.trimmingCharacters(in: .whitespaces)
        guard isLastLine, cells.count <= columns,
              body.allSatisfy({ "|-: ".contains($0) }) else { return nil }
        let finished = cells.filter(isSeparatorCell).map(alignment)
        return finished + repeatElement(.leading, count: columns - finished.count)
    }

    private static func isSeparatorCell(_ value: String) -> Bool {
        let dashes = value.trimmingCharacters(
            in: CharacterSet(charactersIn: ":")
        )
        return !dashes.isEmpty && value.count - dashes.count <= 2 && dashes.allSatisfy { $0 == "-" }
    }

    private static func alignment(_ value: String) -> MarkdownTableBlock.Alignment {
        switch (value.hasPrefix(":"), value.hasSuffix(":")) {
        case (true, true): .center
        case (false, true): .trailing
        default: .leading
        }
    }
}

/// Column widths of a Markdown table. Every column gets at least the width of
/// its longest unbreakable word; then all columns grow together up to one
/// common width, each stopping where its cells fit on one line. Short
/// columns therefore stay on one line and long text wraps.
enum MarkdownTableLayoutPolicy {
    static let cellHorizontalPadding: CGFloat = 10
    /// A narrow column, padding included, unless its text is narrower still.
    static let minimumColumnWidth: CGFloat = 44
    /// A column whose text wraps keeps at least this width, so that a long
    /// sentence is never squeezed into a few words per line.
    static let narrowestWrappingColumnWidth: CGFloat = 96
    /// Longer words, addresses and paths break inside the cell.
    static let maximumUnbreakableWidth: CGFloat = 160
    /// A column of a table that scrolls sideways wraps at this width.
    static let scrollingColumnWidth: CGFloat = 280
    /// Room under a sideways-scrolling table for a scroll bar that takes space.
    @MainActor static let scrollerAllowance = NSScroller.scrollerWidth(for: .regular, scrollerStyle: .legacy)

    /// The widths for a table given `available` points, or its narrowest
    /// widths when no width is given. Never less than `minimum`, so a table
    /// whose minimum is wider than `available` is wider than it.
    static func columnWidths(minimum: [CGFloat], natural: [CGFloat], available: CGFloat?) -> [CGFloat] {
        let minimum = zip(minimum, natural).map { minimum, natural in
            natural > narrowestWrappingColumnWidth ? max(minimum, narrowestWrappingColumnWidth) : min(minimum, natural)
        }
        guard let available, available.isFinite else { return minimum }
        let naturalTotal = natural.reduce(0, +)
        if naturalTotal <= available { return natural }
        guard minimum.reduce(0, +) < available else { return minimum }
        func widths(upTo limit: CGFloat) -> [CGFloat] {
            zip(minimum, natural).map { min($1, max($0, limit)) }
        }
        var low: CGFloat = 0, high = natural.max() ?? 0
        for _ in 0..<40 {
            let limit = (low + high) / 2
            if widths(upTo: limit).reduce(0, +) <= available { low = limit } else { high = limit }
        }
        return widths(upTo: low).map { floor($0 + 0.01) }
    }

    /// The widths of a table that scrolls: one line where that is short
    /// enough, readable wrapped columns otherwise.
    static func scrollingColumnWidths(minimum: [CGFloat], natural: [CGFloat]) -> [CGFloat] {
        zip(minimum, natural).map { minimum, natural in
            min(natural, max(minimum, scrollingColumnWidth))
        }
    }

    /// The narrowest width a cell can take without breaking a word, padding
    /// included. Text without spaces between its words (Chinese, Japanese)
    /// may break between any two characters.
    static func minimumCellWidth(_ text: String) -> CGFloat {
        let words = text.split(whereSeparator: \.isWhitespace)
        guard let longest = words.max(by: { $0.count < $1.count }) else { return 0 }
        let size = NSFont.preferredFont(forTextStyle: .callout).pointSize
        let font = longest.contains("`")
            ? NSFont.monospacedSystemFont(ofSize: size, weight: .semibold)
            : NSFont.systemFont(ofSize: size, weight: .semibold)
        let unbreakable = longest.unicodeScalars.contains(where: { $0.properties.isIdeographic })
            ? String(longest.prefix(2)) : String(longest)
        let width = ceil((unbreakable as NSString).size(withAttributes: [.font: font]).width)
        return min(maximumUnbreakableWidth, max(minimumColumnWidth, width + 2 * cellHorizontalPadding + 2))
    }
}

enum MarkdownTableSlot: Equatable {
    case row(Int)
    case cell(row: Int, column: Int)
}

struct MarkdownTableSlotKey: LayoutValueKey {
    static let defaultValue = MarkdownTableSlot.row(0)
}

struct MarkdownTableMinimumWidthKey: LayoutValueKey {
    static let defaultValue: CGFloat = 0
}

/// Places a table's row backgrounds and cells. Its size follows only from the
/// width it is offered, so a lazy transcript measures it once and right.
struct MarkdownTableLayout: Layout {
    let columns: Int
    /// Takes the offered width; otherwise the table scrolls and sets its own.
    let fitsProposedWidth: Bool

    struct Cache {
        var minimum: [CGFloat]
        var natural: [CGFloat]
        var measured: (width: CGFloat?, columns: [CGFloat], rows: [CGFloat])?
    }

    func makeCache(subviews: Subviews) -> Cache {
        var minimum = Array(repeating: CGFloat(0), count: columns)
        var natural = minimum
        for subview in subviews {
            guard case let .cell(_, column) = subview[MarkdownTableSlotKey.self], column < columns else { continue }
            natural[column] = max(natural[column], ceil(subview.sizeThatFits(.unspecified).width))
            minimum[column] = max(minimum[column], subview[MarkdownTableMinimumWidthKey.self])
        }
        return Cache(minimum: minimum, natural: natural)
    }

    func updateCache(_ cache: inout Cache, subviews: Subviews) {
        cache = makeCache(subviews: subviews)
    }

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout Cache) -> CGSize {
        let (widths, heights) = measure(proposal.width, subviews: subviews, cache: &cache)
        return CGSize(width: widths.reduce(0, +), height: heights.reduce(0, +))
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout Cache) {
        let (widths, heights) = measure(proposal.width, subviews: subviews, cache: &cache)
        var lefts: [CGFloat] = [bounds.minX]
        for width in widths.dropLast() { lefts.append(lefts[lefts.count - 1] + width) }
        var tops: [CGFloat] = [bounds.minY]
        for height in heights.dropLast() { tops.append(tops[tops.count - 1] + height) }
        let total = widths.reduce(0, +)
        for subview in subviews {
            switch subview[MarkdownTableSlotKey.self] {
            case .row(let row) where row < heights.count:
                subview.place(at: CGPoint(x: bounds.minX, y: tops[row]), anchor: .topLeading,
                              proposal: ProposedViewSize(width: total, height: heights[row]))
            case .cell(let row, let column) where row < heights.count && column < widths.count:
                subview.place(at: CGPoint(x: lefts[column], y: tops[row]), anchor: .topLeading,
                              proposal: ProposedViewSize(width: widths[column], height: nil))
            default:
                subview.place(at: CGPoint(x: bounds.minX, y: bounds.minY), proposal: .zero)
            }
        }
    }

    private func measure(_ offered: CGFloat?, subviews: Subviews, cache: inout Cache) -> ([CGFloat], [CGFloat]) {
        let available = fitsProposedWidth ? offered : nil
        if let measured = cache.measured, measured.width == available { return (measured.columns, measured.rows) }
        let widths = fitsProposedWidth
            ? MarkdownTableLayoutPolicy.columnWidths(minimum: cache.minimum, natural: cache.natural, available: available)
            : MarkdownTableLayoutPolicy.scrollingColumnWidths(minimum: cache.minimum, natural: cache.natural)
        var heights: [CGFloat] = []
        for subview in subviews {
            guard case let .cell(row, column) = subview[MarkdownTableSlotKey.self], column < widths.count else { continue }
            while heights.count <= row { heights.append(0) }
            let height = subview.sizeThatFits(ProposedViewSize(width: widths[column], height: nil)).height
            heights[row] = max(heights[row], ceil(height))
        }
        cache.measured = (available, widths, heights)
        return (widths, heights)
    }
}

enum MarkdownProseParsingPolicy {
    enum Block: Equatable, Sendable {
        case heading(level: Int, text: String)
        case paragraph(String)
    }

    /// Turns the text between code/table blocks into compact visual blocks.
    /// Blank source lines define separation but are not rendered as their own
    /// lines, and ATX heading markers are presentation syntax rather than text.
    static func blocks(in source: String) -> [Block] {
        let lines = source.split(
            separator: "\n",
            omittingEmptySubsequences: false
        ).map(String.init)
        var result: [Block] = []
        var paragraphLines: [String] = []

        func flushParagraph() {
            let value = paragraphLines.joined(separator: "\n")
                .trimmingCharacters(in: .whitespacesAndNewlines)
            if !value.isEmpty {
                result.append(.paragraph(value))
            }
            paragraphLines.removeAll(keepingCapacity: true)
        }

        for line in lines {
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            if trimmed.isEmpty {
                flushParagraph()
                continue
            }
            if let heading = heading(in: trimmed) {
                flushParagraph()
                result.append(.heading(level: heading.level, text: heading.text))
            } else {
                paragraphLines.append(line)
            }
        }
        flushParagraph()
        return result
    }

    private static func heading(in line: String) -> (level: Int, text: String)? {
        let level = line.prefix { $0 == "#" }.count
        guard (1...6).contains(level) else { return nil }
        let markerEnd = line.index(line.startIndex, offsetBy: level)
        guard markerEnd < line.endIndex, line[markerEnd].isWhitespace else {
            return nil
        }
        let text = line[markerEnd...]
            .trimmingCharacters(in: .whitespaces)
        return text.isEmpty ? nil : (level, text)
    }
}

/// Lightweight native Markdown with fenced code and bounded GFM-style tables.
struct MarkdownText: View {
    let text: String
    var projectPath: String? = nil

    var body: some View {
        VStack(alignment: .leading, spacing: LLMiniUI.Space.lg) {
            ForEach(Array(segments.enumerated()), id: \.offset) { _, segment in
                switch segment {
                case .text(let body):
                    SelectableMarkdownParagraph(text: attributed(body))
                        .frame(maxWidth: .infinity, alignment: .leading)
                case .heading(let level, let body):
                    linked(attributed(body))
                        .font(headingFont(level: level))
                        .textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading)
                case .code(let code, let language):
                    codeBlock(code: code, language: language)
                case .table(let table):
                    markdownTable(table)
                }
            }
        }
        .confirmsLinkOpening()
    }

    /// SwiftUI text that tells the link handling what each link shows.
    private func linked(_ value: AttributedString) -> some View {
        Text(value).opensLinks(in: value)
    }

    @ViewBuilder
    private func codeBlock(code: String, language: String?) -> some View {
        CodeBlockView(code: code, language: language, projectPath: projectPath)
    }

    /// The table at the width it needs, up to the width it is given; a table
    /// that cannot fit even with wrapped cells scrolls sideways, header and
    /// all rows kept whole.
    private func markdownTable(_ table: MarkdownTableBlock) -> some View {
        ViewThatFits(in: .horizontal) {
            tableGrid(table, fitsProposedWidth: true)
            ScrollView(.horizontal) {
                tableGrid(table, fitsProposedWidth: false)
                    .padding(.bottom, MarkdownTableLayoutPolicy.scrollerAllowance)
            }
            .fixedSize(horizontal: false, vertical: true)
        }
        .background(LLMiniUI.field)
        .clipShape(RoundedRectangle(cornerRadius: LLMiniUI.Radius.md, style: .continuous))
        .overlay {
            RoundedRectangle(cornerRadius: LLMiniUI.Radius.md, style: .continuous)
                .strokeBorder(.quaternary)
        }
    }

    private func tableGrid(_ table: MarkdownTableBlock, fitsProposedWidth: Bool) -> some View {
        let rows = [table.headers] + table.rows
        return MarkdownTableLayout(columns: table.headers.count, fitsProposedWidth: fitsProposedWidth) {
            ForEach(rows.indices, id: \.self) { row in
                Rectangle()
                    .fill(row == 0 ? LLMiniUI.control : (row.isMultiple(of: 2) ? LLMiniUI.field : .clear))
                    .overlay(alignment: .bottom) {
                        Rectangle()
                            .fill(LLMiniUI.line)
                            .frame(height: 0.5)
                    }
                    .layoutValue(key: MarkdownTableSlotKey.self, value: .row(row))
                ForEach(rows[row].indices, id: \.self) { column in
                    tableCell(rows[row][column], isHeader: row == 0, alignment: table.alignments[column])
                        .layoutValue(key: MarkdownTableSlotKey.self, value: .cell(row: row, column: column))
                }
            }
        }
    }

    private func tableCell(
        _ value: String,
        isHeader: Bool,
        alignment: MarkdownTableBlock.Alignment
    ) -> some View {
        let text = attributed(value)
        let textAlignment: TextAlignment = switch alignment {
        case .leading: .leading
        case .center: .center
        case .trailing: .trailing
        }
        let frameAlignment: SwiftUI.Alignment = switch alignment {
        case .leading: .topLeading
        case .center: .top
        case .trailing: .topTrailing
        }
        return linked(text)
            .font(isHeader ? .callout.weight(.semibold) : .callout)
            .textSelection(.enabled)
            .multilineTextAlignment(textAlignment)
            .padding(.horizontal, MarkdownTableLayoutPolicy.cellHorizontalPadding)
            .padding(.vertical, isHeader ? 7 : 6)
            .frame(maxWidth: .infinity, alignment: frameAlignment)
            .layoutValue(
                key: MarkdownTableMinimumWidthKey.self,
                value: MarkdownTableLayoutPolicy.minimumCellWidth(String(text.characters))
            )
    }

    private func headingFont(level: Int) -> Font {
        switch level {
        case 1: .title3.weight(.semibold)
        case 2: .headline
        default: .callout.weight(.semibold)
        }
    }
}

/// Code block with Copy and Save. Save writes straight into the project folder;
/// the save panel is only a fallback.
struct CodeBlockView: View {
    let code: String
    let language: String?
    let projectPath: String?

    @State private var copied = false
    @State private var savedName: String?
    @State private var saveFailed = false
    @State private var isSaving = false

    var body: some View {
        let fileName = Self.guessFileName(code: code, language: language)
        VStack(alignment: .leading, spacing: 0) {
            HStack(spacing: LLMiniUI.Space.xxs) {
                if let title = Self.headerTitle(code: code, language: language) {
                    Text(verbatim: title)
                        .font(LLMiniType.metric)
                        .foregroundStyle(LLMiniUI.inkMuted)
                        .lineLimit(1).truncationMode(.middle)
                }
                Spacer(minLength: LLMiniUI.Space.md)
                TranscriptIconButton(symbol: copied ? "checkmark" : "doc.on.doc",
                    help: copied ? String(localized: "Copied") : String(localized: "Copy")) {
                    NSPasteboard.general.clearContents()
                    NSPasteboard.general.setString(code, forType: .string)
                    copied = true
                    Task {
                        try? await Task.sleep(for: .seconds(2))
                        copied = false
                    }
                }
                TranscriptIconButton(
                    symbol: saveFailed ? "exclamationmark.triangle"
                        : (savedName != nil ? "checkmark.circle" : "square.and.arrow.down"),
                    help: saveFailed ? String(localized: "Failed")
                        : savedName.map { String(localized: "Saved \($0)") }
                        ?? (projectPath?.isEmpty == false
                            ? String(localized: "Save into the project folder")
                            : String(localized: "Save to a file (choose location)")),
                    tint: saveFailed || savedName != nil ? LLMiniUI.ink : LLMiniUI.inkMuted
                ) { save(fileName: fileName) }
                .disabled(isSaving)
            }
            .padding(.leading, LLMiniUI.Space.lg)
            .padding(.trailing, LLMiniUI.Space.xs)
            .frame(height: 30)

            ScrollView(.horizontal) {
                Text(code)
                    .font(.system(size: 12, design: .monospaced))
                    .lineSpacing(2)
                    .foregroundStyle(LLMiniUI.ink)
                    .textSelection(.enabled)
                    .fixedSize(horizontal: true, vertical: false)
                    .padding(.horizontal, LLMiniUI.Space.lg)
                    .padding(.top, LLMiniUI.Space.xxs)
                    .padding(.bottom, LLMiniUI.Space.lg)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .conversationGeometrySurface("code")
        .background(LLMiniUI.field)
        .clipShape(RoundedRectangle(cornerRadius: LLMiniUI.Radius.md, style: .continuous))
        .overlay {
            RoundedRectangle(cornerRadius: LLMiniUI.Radius.md, style: .continuous)
                .strokeBorder(LLMiniUI.line)
        }
    }

    /// A named file only when the block says so; otherwise its language.
    static func headerTitle(code: String, language: String?) -> String? {
        if let named = explicitFileName(code: code, language: language) { return named }
        guard let language = language?.trimmingCharacters(in: .whitespaces).lowercased(),
              !language.isEmpty, !language.hasPrefix("save:") else { return nil }
        return language
    }

    /// Writes into the project folder. If the name is taken, writes name-2.ext; never
    /// overwrites. The panel appears only when there is no folder.
    private func save(fileName: String?) {
        guard !isSaving else { return }
        let name = fileName ?? "snippet.txt"
        guard let projectPath, !projectPath.isEmpty else {
            savePanel(name: name)
            return
        }
        let directive = CodeSaver.Directive(path: name, code: code)
        isSaving = true
        Task { @MainActor in
            defer { isSaving = false }
            let result = await CodeSaver.writeResultAsync(directive, projectRoot: projectPath)
            switch result {
            case .saved(let relativePath, _):
                showSaved((relativePath as NSString).lastPathComponent)
            case .failure:
                saveFailed = true
                Task {
                    try? await Task.sleep(for: .seconds(3))
                    saveFailed = false
                }
            }
        }
    }

    private func savePanel(name: String) {
        guard code.utf8.count <= CodeSaver.maxWriteBytes else {
            saveFailed = true
            Task {
                try? await Task.sleep(for: .seconds(3))
                saveFailed = false
            }
            return
        }
        let panel = NSSavePanel()
        panel.nameFieldStringValue = name
        panel.canCreateDirectories = true
        panel.message = "Save the code block to a file"
        if let projectPath, !projectPath.isEmpty {
            panel.directoryURL = URL(fileURLWithPath: (projectPath as NSString).expandingTildeInPath, isDirectory: true)
        }
        panel.begin { response in
            guard response == .OK, let url = panel.url else { return }
            do {
                try code.write(to: url, atomically: true, encoding: .utf8)
            } catch {
                Task { @MainActor in
                    saveFailed = true
                    try? await Task.sleep(for: .seconds(3))
                    saveFailed = false
                }
                return
            }
            Task { @MainActor in
                showSaved(url.lastPathComponent)
            }
        }
    }

    private func showSaved(_ name: String) {
        savedName = name
        Task {
            try? await Task.sleep(for: .seconds(3))
            savedName = nil
        }
    }

    static func guessFileName(code: String, language: String?) -> String? {
        if let named = explicitFileName(code: code, language: language) { return named }
        if let language, let ext = languageToExt[language.lowercased()] {
            return "snippet.\(ext)"
        }
        return nil
    }

    /// `save:path` or a first-line comment naming the file (`# calc.py`,
    /// `// App.swift`). A bare file name on the first line is content, e.g. a
    /// listing that starts with `Package.swift`, never a save destination.
    static func explicitFileName(code: String, language: String?) -> String? {
        if let language, language.hasPrefix("save:") {
            let path = String(language.dropFirst("save:".count)).trimmingCharacters(in: .whitespaces)
            if !path.isEmpty { return path }
        }
        let firstLine = (code.split(separator: "\n", maxSplits: 1).first.map(String.init) ?? "")
            .trimmingCharacters(in: .whitespaces)
        guard ["#", "//", "/*", "<!--", "--"].contains(where: firstLine.hasPrefix) else { return nil }
        let trimmed = firstLine.trimmingCharacters(in: CharacterSet(charactersIn: " #/*<!->"))
        let words = trimmed.split(separator: " ")
        if words.count == 1, let match = words.first.map(String.init),
           match.contains("."),
           let ext = match.split(separator: ".").last.map(String.init),
           knownExtensions.contains(ext.lowercased()) {
            return match
        }
        return nil
    }

    private static let languageToExt: [String: String] = [
        "python": "py", "swift": "swift", "javascript": "js", "js": "js", "typescript": "ts",
        "ts": "ts", "bash": "sh", "shell": "sh", "sh": "sh", "zsh": "sh", "json": "json",
        "yaml": "yaml", "yml": "yaml", "html": "html", "css": "css", "java": "java", "kotlin": "kt",
        "go": "go", "rust": "rs", "c": "c", "cpp": "cpp", "ruby": "rb", "php": "php", "sql": "sql",
        "markdown": "md", "md": "md", "xml": "xml", "toml": "toml",
    ]
    private static let knownExtensions: Set<String> = Set(languageToExt.values)
}

extension MarkdownText {
    private enum Segment {
        case text(String)
        case heading(level: Int, text: String)
        case code(String, language: String?)
        case table(MarkdownTableBlock)
    }

    private var segments: [Segment] {
        var result: [Segment] = []
        var remaining = Substring(text)

        while let fenceStart = remaining.range(of: "```") {
            let before = remaining[..<fenceStart.lowerBound]
            if !before.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                appendRichText(String(before), to: &result)
            }
            let afterFence = remaining[fenceStart.upperBound...]
            let firstLineEnd = afterFence.firstIndex(of: "\n") ?? afterFence.endIndex
            let language = String(afterFence[..<firstLineEnd]).trimmingCharacters(in: .whitespaces)
            let codeStart = firstLineEnd < afterFence.endIndex
                ? afterFence.index(after: firstLineEnd) : afterFence.endIndex
            let codeBody = afterFence[codeStart...]

            if let fenceEnd = codeBody.range(of: "```") {
                result.append(.code(
                    String(codeBody[..<fenceEnd.lowerBound]).trimmingCharacters(in: .newlines),
                    language: language.isEmpty ? nil : language
                ))
                remaining = codeBody[fenceEnd.upperBound...]
            } else {
                result.append(.code(
                    String(codeBody).trimmingCharacters(in: .newlines),
                    language: language.isEmpty ? nil : language
                ))
                remaining = Substring("")
            }
        }
        if !remaining.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            appendRichText(String(remaining), to: &result)
        }
        return result
    }

    private func appendRichText(_ value: String, to result: inout [Segment]) {
        for block in MarkdownTableParsingPolicy.blocks(in: value) {
            switch block {
            case .text(let body):
                for prose in MarkdownProseParsingPolicy.blocks(in: body) {
                    switch prose {
                    case .heading(let level, let text):
                        result.append(.heading(level: level, text: text))
                    case .paragraph(let text):
                        result.append(.text(text))
                    }
                }
            case .table(let table):
                result.append(.table(table))
            }
        }
    }

    private func attributed(_ string: String) -> AttributedString {
        let string = MarkdownListMarkers.normalized(string)
        return (try? AttributedString(
            markdown: string,
            options: .init(
                allowsExtendedAttributes: false,
                interpretedSyntax: .inlineOnlyPreservingWhitespace
            )
        )).map(MarkdownLinkPolicy.sanitized) ?? AttributedString(string)
    }
}
