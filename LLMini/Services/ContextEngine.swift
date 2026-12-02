import Foundation

/// Selective, bounded project context for Agent mode. Unlike the chat folder
/// snapshot, this builds a repository map first and reads only the small set of
/// files that are relevant to the current task or were active in durable state.
enum AgentContextEngine {
    struct Snapshot: Sendable {
        let signature: String
        let promptBlock: String
        let selectedFiles: [String]
        let mappedEntryCount: Int
        let wasTruncated: Bool
    }

    static let maximumEntries = 2_000
    static let maximumMapEntries = 700
    static let maximumMapBytes = 12 * 1_024
    static let maximumSelectedFiles = 8
    static let maximumFileReadBytes = 32 * 1_024
    static let maximumSnippetCharacters = 1_600
    static let maximumPromptBytes = 24 * 1_024
    static let maximumActiveFiles = 12
    static let maximumToolSummaryBytes = 4 * 1_024
    /// The Council combines three already-bounded 2 KiB role hand-offs. Keep
    /// the complete Chair evidence instead of routing it through the generic
    /// 4 KiB diagnostic summary used by unbounded command output.
    static let maximumCouncilToolSummaryBytes = 8 * 1_024
    static let maximumOverviewToolSummaryBytes = AgentToolbox.maxToolOutputBytes
    static let maximumCompactionSummaryBytes = 6 * 1_024

    /// Tools that already return one bounded page, and are therefore handed to
    /// the model whole.
    ///
    /// File tools already own their page bounds. Re-summarizing a bounded
    /// page can remove source lines and make the displayed line count appear
    /// to describe the file. Whole-context overflow is handled separately by
    /// `ContextCompactionPolicy`.
    ///
    /// Unbounded command diagnostics retain a head/tail/key-diagnostics summary.
    static let boundedPageToolNames: Set<String> = [
        "read_file", "read_files", "patch", "edit_file", "replace_file_lines",
        "read_skill",
        "list_files",
        "search_code",
    ]
    /// Above `AgentToolbox.maxListOutputBytes` (12 KB, the largest of those
    /// pages) with room for the `[tool-result …]` header line.
    static let maximumBoundedPageToolBytes = AgentToolbox.maxToolOutputBytes

    static func observationLimit(forToolNamed name: String) -> Int {
        if name == CouncilToolProvider.toolName {
            return maximumCouncilToolSummaryBytes
        }
        return boundedPageToolNames.contains(name)
            ? maximumBoundedPageToolBytes
            : maximumToolSummaryBytes
    }

    static func observationLimit(for result: AgentRuntime.ToolResult) -> Int {
        if result.toolPresentationKindStorage == .directory { return 8 * 1_024 }
        if case .frozenFocusedCommandMismatch = result.error {
            // Preserve either the complete correction or its explicit omission
            // message through GGUF's normal 8 KiB per-result boundary.
            return min(AgentTaskContract.FocusedCommandCorrection.maximumObservationBytes, 8 * 1_024)
        }
        if result.toolName == WorkspaceCommandToolbox.toolName,
           result.projectCommandReceipt != nil {
            // Total header plus JSON must fit the normal GGUF transcript's
            // per-result allowance. A larger valid observation would be
            // dropped whole before the model's next pass.
            return 8 * 1_024
        }
        if result.toolName == TerminalToolbox.toolName {
            // Compiler errors and the test summary need more than the generic
            // 4 KiB; 8 KiB still fits GGUF's per-result allowance.
            return 8 * 1_024
        }
        return observationLimit(forToolNamed: result.toolName)
    }

    /// The user's task is already durable before the first tool result. Early
    /// recovery can serialize a task-only or single-exchange transcript.
    static func hasMinimumDurableState(
        _ state: AgentRuntime.AgentState
    ) -> Bool {
        !state.contextState.originalTask.trimmingCharacters(
            in: .whitespacesAndNewlines
        ).isEmpty
    }

    /// Stable within one run and intentionally excludes compaction counters and
    /// summaries. Re-serializing the same task/tool checkpoint is no progress.
    static func compactionProgressKey(
        for state: AgentRuntime.AgentState
    ) -> String {
        var parts = [
            state.contextState.originalTask,
            "step=\(state.currentStep)",
            "tasks=" + state.tasks.map {
                "\($0.id.uuidString.lowercased()):\($0.status.rawValue)"
            }.joined(separator: ","),
            "files=" + state.activeFiles.joined(separator: ","),
            "errors=" + state.errors.map {
                "\($0.step):\($0.message)"
            }.joined(separator: "|"),
        ]
        parts.append(contentsOf: state.contextState.exchanges.map { exchange in
            let result = exchange.result.map {
                "\($0.callID.uuidString.lowercased()):\(observationDigest(for: $0))"
            } ?? "pending"
            return "\(exchange.call.id.uuidString.lowercased()):\(result)"
        })
        return parts.joined(separator: "\u{1f}")
    }

    /// Agent compaction is a serialization boundary, not a second inference
    /// task. The canonical durable state already contains the verified task
    /// graph, permissions, recovery counters, tool checkpoints, and bounded
    /// observations needed to continue. Rendering that state deterministically
    /// avoids creating a competing model-authored snapshot and makes recovery
    /// independent of whether the loaded model happens to finish a long
    /// summarization pass.
    static func canonicalCompactionSummary(
        for state: AgentRuntime.AgentState
    ) -> String {
        let context = state.contextState
        var lines = [
            "# Canonical Agent continuation",
            "originalTask: \(AgentToolbox.boundedUTF8(context.originalTask, maximumBytes: 2 * 1_024))",
            "phaseBeforeCompaction: \(state.phase.rawValue)",
            "currentStep: \(state.currentStep) / \(state.maximumSteps)",
            "progress: \(AgentToolbox.boundedUTF8(state.progressSummary, maximumBytes: 768))",
            "recoveries: \(state.recoveryCount) / \(state.maximumRecoveries)",
            "compactions: \(state.contextCompactionCount)",
            "replans: \(state.replanningCount)",
            "permissions: \(state.permissionProfile.map(\.rawValue).sorted().joined(separator: ", "))",
        ]

        if !state.tasks.isEmpty {
            lines.append("taskGraph:")
            lines.append(contentsOf: state.tasks.prefix(16).map { task in
                let dependencies = task.dependencies.isEmpty
                    ? "none"
                    : task.dependencies.prefix(8).map {
                        $0.uuidString.lowercased()
                    }.joined(separator: ",")
                return "- [\(task.status.rawValue)] \(AgentToolbox.boundedUTF8(task.title, maximumBytes: 384)) dependencies=\(dependencies)"
            })
        }
        if !state.activeFiles.isEmpty {
            lines.append("activeFiles:")
            lines.append(contentsOf: state.activeFiles.map { "- \($0)" })
        }
        if let prior = context.compactedSummary, !prior.isEmpty {
            lines.append("priorContinuation:")
            lines.append(AgentToolbox.boundedUTF8(prior, maximumBytes: 1_024))
        }
        if !context.relevantObservations.isEmpty {
            lines.append("verifiedObservations:")
            lines.append(contentsOf: context.relevantObservations.suffix(12).map {
                "- " + AgentToolbox.boundedUTF8($0, maximumBytes: 320)
            })
        }
        if !context.exchanges.isEmpty {
            lines.append("toolCheckpoints:")
            lines.append(contentsOf: context.exchanges.suffix(16).map { exchange in
                let status = exchange.result == nil ? "pending" : "completed"
                return "- [\(status)] \(AgentToolbox.boundedUTF8(exchange.call.reliabilitySignature, maximumBytes: 320)) #\(exchange.call.id.uuidString.lowercased())"
            })
        }
        if !state.errors.isEmpty {
            lines.append("recentErrors:")
            lines.append(contentsOf: state.errors.suffix(6).map {
                "- step \($0.step): "
                    + AgentToolbox.boundedUTF8($0.message, maximumBytes: 384)
            })
        }
        lines.append("Continue from the same task and next unfinished step. Treat only completed tool checkpoints as verified.")
        return AgentToolbox.boundedUTF8(
            lines.joined(separator: "\n"),
            maximumBytes: maximumCompactionSummaryBytes
        )
    }

    static func modelObservation(for result: AgentRuntime.ToolResult) -> String {
        modelObservation(for: result, maximumBytes: result.toolPresentationKindStorage == .directory
            ? 8 * 1_024 : maximumToolSummaryBytes)
    }

    static func modelObservation(
        for result: AgentRuntime.ToolResult,
        maximumBytes: Int
    ) -> String {
        let reference = result.callID.uuidString.lowercased()
        let status = result.modelVisibleStatus
        let source = observationSource(for: result)
        let digest = observationDigest(for: result)
        let header = "[tool-result ref=\(reference) status=\(status) digest=\(digest)]\n"
        if result.toolPresentationKindStorage == .directory, result.succeeded {
            if let payload = completeDirectoryPayload(result), header.utf8.count + payload.utf8.count <= maximumBytes {
                return header + payload
            }
            return AgentToolbox.boundedUTF8(header
                + "The complete local tool directory does not fit this observation or its typed metadata is invalid. No partial page or cursor is provided. Request the directory again within its normal page limit.",
                maximumBytes: maximumBytes)
        }
        if result.toolName == WorkspaceCommandToolbox.toolName,
           result.projectCommandReceipt != nil {
            // A receipt remains the authority. This only re-renders a complete
            // app-owned wrapper so generic head/tail summarization cannot cut
            // its JSON or turn an escaped process log into top-level fields.
            let payloadBudget = max(0, maximumBytes - header.utf8.count)
            if let wrapper = ProjectCommandFeedback.reboundedModelObservation(
                result.content, maximumBytes: payloadBudget
            ) {
                return header + wrapper
            }
            if ProjectCommandFeedback.reboundedModelObservation(
                result.content, maximumBytes: AgentToolbox.maxToolOutputBytes
            ) != nil {
                return AgentToolbox.boundedUTF8(
                    header + "The complete typed command result exceeds this observation's display limit. No partial result is provided.",
                    maximumBytes: maximumBytes
                )
            }
        }
        // A smaller explicit caller allowance still applies. Never turn a
        // complete typed correction into JSON with its middle cut out.
        if case .frozenFocusedCommandMismatch = result.error,
           source.utf8.count + 160 > maximumBytes {
            return AgentToolbox.boundedUTF8(
                header
                    + "The frozen focused-test request was rejected before execution. "
                    + "The complete typed correction exceeds this observation's display limit. "
                    + "Use the original frozen contract; no partial call is provided.",
                maximumBytes: maximumBytes
            )
        }
        let summary = summarizedToolContent(source, maximumBytes: maximumBytes)
        return AgentToolbox.boundedUTF8(
            header + summary,
            maximumBytes: maximumBytes
        )
    }

    static func observationDigest(for result: AgentRuntime.ToolResult) -> String {
        // A stable, non-security digest lets durable state identify repeated
        // observations even though every tool call has a distinct reference.
        var hash: UInt64 = 14_695_981_039_346_656_037
        for byte in observationSource(for: result).utf8 {
            hash ^= UInt64(byte)
            hash &*= 1_099_511_628_211
        }
        return String(format: "%016llx", hash)
    }

    private static func observationSource(for result: AgentRuntime.ToolResult) -> String {
        if let payload = completeDirectoryPayload(result) { return payload }
        guard let error = result.error else { return result.content }
        if result.toolName == SubagentToolProvider.toolName {
            return result.content.hasPrefix("Delegation failed because ")
                ? result.content : SubagentToolProvider.failureMessage(error)
        }
        var source = "Error: \(error.localizedDescription)"
        if let guidance = error.recoveryGuidance {
            source += "\n[app-recovery-guidance]\n\(guidance.modelInstruction)"
        }
        // This pre-provider refusal has no provider diagnostic. Durable
        // summaries can be shorter than its typed payload; regenerate the
        // complete correction from that payload instead of duplicating text.
        if case .frozenFocusedCommandMismatch = error { return source }
        if !result.content.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            source += "\nDiagnostic:\n\(result.content)"
        }
        return source
    }

    /// Directory pages of the removed tool groups are never continued.
    private static func completeDirectoryPayload(_ result: AgentRuntime.ToolResult) -> String? { nil }

    private static let skippedDirectories = ProjectContext.skipDirs
    private static let sourceExtensions = ProjectContext.textExtensions
    private static let declarationPrefixes = [
        "class ", "struct ", "enum ", "protocol ", "actor ", "func ",
        "extension ", "typealias ", "interface ", "function ", "def ",
    ]

    static func snapshot(
        policy: WorkspacePathPolicy,
        query: String,
        activeFiles: [String] = [],
        promptByteLimit: Int = maximumPromptBytes,
        includesSnippets: Bool = true
    ) async throws -> Snapshot {
        let worker = Task.detached(priority: .userInitiated) {
            try buildSnapshot(
                policy: policy,
                query: query,
                activeFiles: activeFiles,
                promptByteLimit: promptByteLimit,
                includesSnippets: includesSnippets
            )
        }
        return try await withTaskCancellationHandler(
            operation: { try await worker.value },
            onCancel: { worker.cancel() }
        )
    }

    static func paths(in call: AgentRuntime.ToolCall) -> [String] {
        var candidates: [String] = []
        for key in ["path", "file", "container_path"] {
            if let value = call.arguments[key]?.asString() {
                candidates.append(value)
            }
        }
        if let values = call.arguments["paths"]?.asStringArray() {
            candidates.append(contentsOf: values)
        }
        return candidates.filter(isSafeRelativeDisplayPath)
    }

    static func updatingActiveFiles(
        _ current: [String],
        with call: AgentRuntime.ToolCall
    ) -> [String] {
        var result = current.filter(isSafeRelativeDisplayPath)
        for path in paths(in: call) {
            result.removeAll { $0 == path }
            result.append(path)
        }
        return Array(result.suffix(maximumActiveFiles))
    }

    /// The full bounded tool result remains in the conversation. Durable Agent
    /// state keeps a deterministic semantic digest so 20–50 calls do not crowd
    /// out the task, active files, and recent failures after compaction.
    static func summarizedToolContent(
        _ content: String,
        maximumBytes: Int = maximumToolSummaryBytes
    ) -> String {
        guard content.utf8.count > maximumBytes else { return content }
        let lines = content.split(separator: "\n", omittingEmptySubsequences: false)
        let diagnosticLines = lines.filter {
            let lowered = $0.lowercased()
            return lowered.contains("error:")
                || lowered.contains("warning:")
                || lowered.contains("failed")
                || lowered.contains("test case")
        }.prefix(24)
        let diagnostics = diagnosticLines.joined(separator: "\n")
        // Never a line count. The old marker reported the line count of this
        // result string, and a model reading a source file took it for the
        // file's length and started hunting ranges that did not exist.
        let marker = "\n\n… middle omitted: this tool result was "
            + "\(content.utf8.count) bytes and was cut to about \(maximumBytes) "
            + "for the conversation. This is the size of the result, not of any "
            + "file. Ask the tool for its next page instead of re-reading. …\n\n"
        let diagnosticBudget = min(1_536, maximumBytes / 2)
        let boundedDiagnostics = AgentToolbox.boundedUTF8(
            String(diagnostics),
            maximumBytes: diagnosticBudget
        )
        let remaining = max(
            0,
            maximumBytes - marker.utf8.count
                - boundedDiagnostics.utf8.count
        )
        let head = AgentToolbox.boundedUTF8(content, maximumBytes: remaining / 2)
        let tail = boundedSuffix(content, maximumBytes: remaining - head.utf8.count)
        let summary = head + marker
            + (boundedDiagnostics.isEmpty ? "" : "Key diagnostics:\n\(boundedDiagnostics)\n\n")
            + tail
        return AgentToolbox.boundedUTF8(
            summary,
            maximumBytes: maximumBytes
        )
    }

    private struct Candidate {
        let path: String
        let identity: RegularFileIdentity
        let score: Int
    }

    private static func buildSnapshot(
        policy: WorkspacePathPolicy,
        query: String,
        activeFiles: [String],
        promptByteLimit: Int,
        includesSnippets: Bool
    ) throws -> Snapshot {
        let promptLimit = min(max(promptByteLimit, 4 * 1_024), maximumPromptBytes)
        let mapLimit = min(maximumMapBytes, max(2 * 1_024, promptLimit / 2))
        try Task.checkCancellation()
        let enumeration = try policy.enumerateRecursively(
            maximumEntries: maximumEntries,
            maximumDepth: 64,
            skipHidden: true,
            excludedDirectoryNames: skippedDirectories
        )
        let normalizedQuery = query.lowercased()
        let active = Set(activeFiles.filter(isSafeRelativeDisplayPath))
        var signature = Hasher()
        var mapLines: [String] = []
        var mapBytes = 0
        var mapWasTruncated = enumeration.isTruncated
        var candidates: [Candidate] = []

        for entry in enumeration.entries {
            try Task.checkCancellation()
            let path = sanitized(entry.relativePath)
            guard !PersistentMemoryKind.isProjectMemoryRootPath(path) else { continue }
            signature.combine(path)
            signature.combine(entry.kind == .file)

            if mapLines.count < maximumMapEntries {
                let line = entry.kind == .directory ? "\(path)/" : path
                let added = line.utf8.count + 1
                if mapBytes + added <= mapLimit {
                    mapLines.append(line)
                    mapBytes += added
                } else {
                    mapWasTruncated = true
                }
            } else {
                mapWasTruncated = true
            }

            guard entry.kind == .file,
                  !path.isEmpty,
                  let identity = try? policy.fileIdentity(at: path)
            else { continue }
            signature.combine(identity.device)
            signature.combine(identity.inode)
            signature.combine(identity.size)
            signature.combine(identity.modificationSeconds)
            let ext = (path as NSString).pathExtension.lowercased()
            guard sourceExtensions.contains(ext) || ext.isEmpty else { continue }
            candidates.append(Candidate(
                path: path,
                identity: identity,
                score: relevance(
                    path: path,
                    query: normalizedQuery,
                    isActive: active.contains(path)
                )
            ))
        }

        candidates.sort {
            $0.score == $1.score
                ? $0.path.localizedStandardCompare($1.path) == .orderedAscending
                : $0.score > $1.score
        }
        let selected = Array(candidates.prefix(maximumSelectedFiles))
        var prompt = "\n\n# Agent repository map\n"
        prompt += mapLines.isEmpty ? "(empty workspace)" : mapLines.joined(separator: "\n")
        if mapWasTruncated { prompt += "\n… repository map truncated …" }
        guard includesSnippets else {
            return Snapshot(signature: String(signature.finalize()), promptBlock: prompt,
                            selectedFiles: selected.map(\.path), mappedEntryCount: mapLines.count,
                            wasTruncated: mapWasTruncated)
        }
        prompt += "\n\nOnly task-relevant files are sampled below. Use list_files/read_file for exact current contents; never infer omitted files."

        for candidate in selected {
            try Task.checkCancellation()
            guard let snapshot = try? policy.readFile(
                at: candidate.path,
                maximumBytes: maximumFileReadBytes
            ), snapshot.identity.matchesContents(of: candidate.identity),
                let decoded = String(data: snapshot.data, encoding: .utf8)
            else { continue }
            let declarations = declarationSummary(decoded)
            let snippet = String(decoded.prefix(maximumSnippetCharacters))
            var section = "\n\n## \(candidate.path)"
            if !declarations.isEmpty {
                section += "\nSymbols:\n" + declarations.joined(separator: "\n")
            }
            section += "\n```\n\(snippet)"
            if snapshot.isTruncated || decoded.count > maximumSnippetCharacters {
                section += "\n… selected snippet truncated …"
            }
            section += "\n```"
            guard prompt.utf8.count + section.utf8.count <= promptLimit else {
                mapWasTruncated = true
                break
            }
            prompt += section
        }

        return Snapshot(
            signature: String(signature.finalize()),
            promptBlock: prompt,
            selectedFiles: selected.map(\.path),
            mappedEntryCount: mapLines.count,
            wasTruncated: mapWasTruncated
        )
    }

    private static func relevance(path: String, query: String, isActive: Bool) -> Int {
        let lowered = path.lowercased()
        let name = (lowered as NSString).lastPathComponent
        let stem = (name as NSString).deletingPathExtension
        var score = isActive ? 50_000 : 0
        if query.contains(lowered) { score += 30_000 }
        if query.contains(name) { score += 20_000 }
        if stem.count >= 3, query.contains(stem) { score += 8_000 }
        let queryWords = Set(words(in: query))
        let pathWords = Set(words(in: lowered))
        score += queryWords.intersection(pathWords).count * 1_000
        score += max(0, 300 - path.split(separator: "/").count * 20)
        switch name {
        case "agents.md", "design_brief.md", "roadmap.md": score += 7_000
        case "readme.md": score += 5_000
        case "package.swift", "project.yml", "package.json": score += 4_000
        default: break
        }
        return score
    }

    private static func words(in value: String) -> [String] {
        value.split { !$0.isLetter && !$0.isNumber }
            .filter { $0.count >= 3 }
            .map(String.init)
    }

    private static func declarationSummary(_ text: String) -> [String] {
        var output: [String] = []
        for rawLine in text.split(separator: "\n") {
            let line = rawLine.trimmingCharacters(in: .whitespaces)
            let searchable = line
                .replacingOccurrences(of: "public ", with: "")
                .replacingOccurrences(of: "private ", with: "")
                .replacingOccurrences(of: "internal ", with: "")
                .replacingOccurrences(of: "static ", with: "")
            guard declarationPrefixes.contains(where: searchable.hasPrefix) else {
                continue
            }
            output.append(String(line.prefix(180)))
            if output.count == 12 { break }
        }
        return output
    }

    private static func isSafeRelativeDisplayPath(_ path: String) -> Bool {
        guard !path.isEmpty,
              path.utf8.count <= AgentToolbox.maxPathBytes,
              !path.hasPrefix("/"),
              !path.contains("\0")
        else { return false }
        return path.split(separator: "/", omittingEmptySubsequences: false).allSatisfy {
            !$0.isEmpty && $0 != "." && $0 != ".."
        }
    }

    private static func sanitized(_ path: String) -> String {
        path.replacingOccurrences(of: "\n", with: "�")
            .replacingOccurrences(of: "\r", with: "�")
    }

    private static func boundedSuffix(_ value: String, maximumBytes: Int) -> String {
        guard maximumBytes > 0, value.utf8.count > maximumBytes else {
            return maximumBytes > 0 ? value : ""
        }
        var data = Data(value.utf8.suffix(maximumBytes))
        while !data.isEmpty, String(data: data, encoding: .utf8) == nil {
            data.removeFirst()
        }
        return String(data: data, encoding: .utf8) ?? ""
    }
}

/// An internal plan derived from actual runtime actions. The model does not
/// need to spend response tokens narrating a plan for the UI.
enum AgentTaskBoard {
    static let maximumItems = 24

    static func prepare(
        call: AgentRuntime.ToolCall,
        state: inout AgentRuntime.AgentState
    ) {
        guard state.planningEnabledStorage != true else { return }
        let title = title(for: call.name)
        if let index = state.tasks.lastIndex(where: {
            $0.title == title
                && ($0.status == .pending || $0.status == .blocked)
                && ($0.callID == nil || $0.callID == call.id)
        }) {
            state.tasks[index].status = .running
            state.tasks[index].callID = call.id
        } else if state.tasks.last?.title != title
            || state.tasks.last?.status == .done
            || state.tasks.last?.callID != call.id {
            let dependency = state.tasks.last(where: { $0.status == .done })?.id
            state.tasks.append(.init(
                title: title,
                status: .running,
                dependencies: dependency.map { [$0] } ?? [],
                callID: call.id
            ))
            if state.tasks.count > maximumItems {
                state.tasks.removeFirst(state.tasks.count - maximumItems)
            }
        } else if let last = state.tasks.indices.last {
            state.tasks[last].status = .running
            state.tasks[last].callID = call.id
        }
    }

    static func observe(
        _ result: AgentRuntime.ToolResult,
        state: inout AgentRuntime.AgentState
    ) {
        guard state.planningEnabledStorage != true else { return }
        let index = state.tasks.lastIndex(where: { $0.callID == result.callID })
            ?? state.tasks.lastIndex(where: {
                $0.status == .running && $0.callID == nil
            })
        guard let index else { return }
        state.tasks[index].callID = result.callID
        state.tasks[index].status = completed(result, in: state) ? .done : .blocked
        if !completed(result, in: state) {
            state.replanningCountStorage = (state.replanningCountStorage ?? 0) + 1
        }
    }

    /// Completion summaries distinguish confirmed mutations from failed or unverified attempts.
    private static func completed(
        _ result: AgentRuntime.ToolResult,
        in state: AgentRuntime.AgentState
    ) -> Bool {
        guard result.succeeded else { return false }
        if result.toolName == "git_add" || result.toolName == "git_commit" {
            // Index/HEAD operations have no worktree-byte MutationReceipt.
            // Complete only this task row from explicit provider evidence;
            // they still cannot satisfy workspace-mutation or test requirements.
            return result.outcomeKindStorage == .succeeded
                && result.error == nil && result.providerWasInvokedStorage == true
        }
        guard AgentRuntime.AgentCompletionGate.mutationTools
            .contains(result.toolName)
        else { return true }
        return state.committedMutation(for: result.callID)
    }

    private static func title(for tool: String) -> String {
        switch tool {
        case "list_files", "read_file", "read_files", "git_repository_info", "git_status":
            "Inspect project"
        case "write_file", "edit_file", "replace_file_lines", "patch":
            "Apply code changes"
        case "git_diff":
            "Review changes"
        case "run_project_command", "run_command":
            "Build and test"
        case TerminalToolbox.toolName:
            "Run terminal commands"
        case AppLaunchObservationPolicy.toolName:
            "Check the app window"
        case "delegate_task":
            "Delegate investigation"
        case "consult_council":
            "Consult Expert, Critic, and Chair"
        case "git_add":
            "Stage approved files"
        case "git_commit":
            "Commit approved changes"
        case "git_restore":
            "Recover files from checkpoint"
        default:
            "Run \(tool.replacingOccurrences(of: "_", with: " "))"
        }
    }
}
