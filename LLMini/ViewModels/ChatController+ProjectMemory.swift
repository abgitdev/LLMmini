import Foundation
import SwiftData

/// A read belongs to its initiating controller until the worker has actually
/// returned, including when cancellation arrives during a blocked filesystem
/// call. Cancellation revokes publication immediately, but never drops a join.
@MainActor
final class ProjectProgressReadPreparation {
    private var workers: [UUID: Task<String?, Never>] = [:]
    private var generation = UUID()
    private var drains = 0
    private var joins: [UUID: Task<Void, Never>] = [:]
    var isDraining: Bool { drains > 0 }
    let read: @Sendable (WorkspacePathPolicy) -> String?

    init(read: @escaping @Sendable (WorkspacePathPolicy) -> String? = { WorkspaceProgressMemory.read(policy: $0) }) {
        self.read = read
    }

    func prepare(policy: WorkspacePathPolicy) async throws -> String? {
        try Task.checkCancellation()
        guard drains == 0 else { throw CancellationError() }
        let request = UUID(), expected = generation, read = read
        let worker = Task.detached(priority: .utility) {
            guard !Task.isCancelled else { return nil as String? }
            let result = read(policy)
            return Task.isCancelled ? nil : result
        }
        workers[request] = worker
        defer { workers[request] = nil }
        let result = await withTaskCancellationHandler { await worker.value } onCancel: { worker.cancel() }
        guard !Task.isCancelled, expected == generation else { throw CancellationError() }
        return result
    }

    func cancel() {
        generation = UUID()
        for worker in workers.values { worker.cancel() }
    }

    /// Start the join synchronously with revocation, including for synchronous
    /// UI selection callbacks. The owner retains it until every read returns.
    @discardableResult
    func cancelAndJoin() -> Task<Void, Never> {
        let identifier = UUID()
        let pending = Array(workers.values)
        let previous = Array(joins.values)
        cancel()
        guard !pending.isEmpty || !previous.isEmpty else { return Task {} }
        drains += 1
        let join = Task { @MainActor in
            defer { drains -= 1; joins[identifier] = nil }
            for task in previous { await task.value }
            for worker in pending { _ = await worker.value }
        }
        joins[identifier] = join
        return join
    }

    func cancelAndWait() async {
        await cancelAndJoin().value
    }
}

/// FIFO local writes run outside the inference task's cancellation context.
/// Stop only enqueues a bounded checkpoint; joined cleanup flushes it.
final class AgentProjectProgressWriter: @unchecked Sendable {
    private let queue = DispatchQueue(label: "io.github.abgitdev.llmmini.project-progress", qos: .utility)
    let policy: WorkspacePathPolicy

    init(policy: WorkspacePathPolicy) { self.policy = policy }

    func save(_ progress: WorkspaceProgressSnapshot,
              completion: @escaping @Sendable (String?) -> Void) {
        queue.async { [policy] in
            do {
                _ = try WorkspaceProgressMemory.write(policy: policy, progress: progress)
                completion(nil)
            } catch {
                completion("Project progress skipped: \(error.localizedDescription)")
            }
        }
    }

    func flush() async {
        await withCheckedContinuation { continuation in
            queue.async { continuation.resume() }
        }
    }
}

@MainActor
final class AgentProjectProgressSession {
    let writer: AgentProjectProgressWriter
    let chat: ChatRuntimeIdentity
    let taskID: UUID
    let model: String
    let threadReference: ChatThreadReference
    let runID: RunSupervisor.RunID
    weak var runtime: RuntimeCoordinator?
    var state: AgentRuntime.AgentState?
    var lastPlan: [AgentRuntime.TaskItem]?
    var lastPlanCallID: UUID?
    var notes: [String] = []
    var lastDiagnostic: String?
    var cachedProgress: WorkspaceProgressSnapshot?
    var previousProgress: WorkspaceProgressSnapshot?
    var commands: [String: String] = [:]
    var commandOrder: [String] = []
    var commandErrors: [String: [String]] = [:]
    var consent: Bool?
    var awaitingConsent = false
    var hasWork = false
    var hasExistingProgress = false
    var pendingProgress: WorkspaceProgressSnapshot?
    var lastFileCallID: UUID?
    var lastCommandCallID: UUID?

    init(policy: WorkspacePathPolicy, chat: ChatRuntimeIdentity, taskID: UUID, model: String,
         threadReference: ChatThreadReference, runID: RunSupervisor.RunID, runtime: RuntimeCoordinator) {
        writer = AgentProjectProgressWriter(policy: policy)
        self.chat = chat
        self.taskID = taskID
        self.model = model
        self.threadReference = threadReference
        self.runID = runID
        self.runtime = runtime
    }
}

extension ChatController {
    func cancelUnselectedProjectProgressRead(keeping identities: Set<ChatRuntimeIdentity>) {
        attachmentReadPreparation.cancelAndJoin(keeping: identities)
        if let session = projectProgressSession, !identities.contains(session.chat) {
            projectProgressReadPreparation.cancelAndJoin()
        }
    }

    func projectProgressRootDidChange(in thread: ChatThread) {
        attachmentReadPreparation.cancelAndJoin(owner: thread.runtimeDescriptor.identity)
        guard let session = projectProgressSession, session.chat == thread.runtimeDescriptor.identity,
              session.writer.policy.workspaceRoot.path != thread.projectPath else { return }
        projectProgressReadPreparation.cancelAndJoin()
    }

    func beginProjectProgress(policy: WorkspacePathPolicy?, settings: ChatRunSettings,
                              context: ChatRunContext, runID: RunSupervisor.RunID,
                              runtime: RuntimeCoordinator) async {
        projectProgressSession = nil
        guard settings.projectMemoryEnabled, let policy else { return }
        guard let reference = try? persistence.reference(to: context.thread, operation: "bind project progress") else { return }
        let session = AgentProjectProgressSession(policy: policy,
            chat: context.thread.runtimeDescriptor.identity,
            taskID: context.runRecord?.id ?? runID.uuid,
            model: runtime.engine.loadedModel?.name ?? "Unknown", threadReference: reference,
            runID: runID, runtime: runtime)
        session.consent = UserDefaults.standard.dictionary(forKey: "agentProjectProgressWorkspaceConsent")?[
            policy.workspaceRoot.path] as? Bool
        session.state = context.runRecord?.runtimeState ?? AgentRuntime.AgentState(
            id: session.taskID, task: context.runRecord?.goal ?? "", maximumSteps: RunToolCallBudget.defaultLimit)
        // Publish the owner before the first await. A Stop/erase can now find
        // and revoke this read while the filesystem is blocked.
        projectProgressSession = session
        let previous: String?
        do { previous = try await projectProgressReadPreparation.prepare(policy: policy) }
        catch {
            if projectProgressSession === session { projectProgressSession = nil }
            return
        }
        guard !Task.isCancelled, projectProgressSession === session,
              activeHandle?.id == runID, runtime.performIfRunning(runID, {}),
              let current = try? reference.resolve(), current.projectMemoryEnabled,
              current.runtimeDescriptor.identity == session.chat,
              current.projectPath == settings.projectPath,
              current.projectPath == policy.workspaceRoot.path else {
            if projectProgressSession === session { projectProgressSession = nil }
            return
        }
        if let previous {
            session.hasExistingProgress = true
            session.previousProgress = WorkspaceProgressMemory.snapshot(from: previous, model: session.model)
            for command in session.previousProgress?.commands.prefix(8) ?? [] {
                let key = String(command.components(separatedBy: " — ").first ?? command)
                session.commandOrder.append(key)
                session.commands[key] = command
            }
        }
    }

    /// Only active work may introduce a consent prompt. Stop and joined
    /// cleanup use the decision already obtained here, never a new request.
    func authorizePendingProjectProgress() async {
        guard let session = projectProgressSession, session.hasWork,
              session.pendingProgress != nil, !session.awaitingConsent,
              !Task.isCancelled, activeHandle?.id == session.runID,
              let runtime = session.runtime,
              runtime.performIfRunning(session.runID, {}),
              let thread = try? session.threadReference.resolve(),
              thread.projectMemoryEnabled else { return }
        if !projectProgressWriteAllowed(session, thread: thread) {
            guard session.consent == nil else { session.pendingProgress = nil; return }
            session.awaitingConsent = true
            defer { session.awaitingConsent = false }
            let allowed = await ApprovalSubjectScope.$current.withValue(.progressNote(path: WorkspaceProgressMemory.progressPath)) {
                await requestApproval(
                    title: String(localized: "Keep progress in .llmini/local/progress.md?"),
                    detail: String(localized: "Keep a compact progress section in this project for future sessions. Other AGENTS.md content stays unchanged; deleting a chat does not delete this project file."),
                    scope: .projectMemoryMutation, runID: session.runID, runtime: runtime)
            }
            guard !Task.isCancelled, projectProgressSession === session,
                  activeHandle?.id == session.runID else { return }
            session.consent = allowed
            var decisions = UserDefaults.standard.dictionary(forKey: "agentProjectProgressWorkspaceConsent") ?? [:]
            decisions[session.writer.policy.workspaceRoot.path] = allowed
            UserDefaults.standard.set(decisions, forKey: "agentProjectProgressWorkspaceConsent")
            guard allowed else { session.pendingProgress = nil; return }
        }
        guard let progress = session.pendingProgress else { return }
        session.pendingProgress = nil
        enqueueProjectProgress(progress, session: session, thread: thread, reason: nil)
    }

    private func projectProgressWriteAllowed(_ session: AgentProjectProgressSession,
                                             thread: ChatThread) -> Bool {
        thread.workspaceAccessMode == .fullAccessInFolder
            || thread.workspaceAccessMode == .fullAccessAndCommands || session.consent == true
    }

    func checkpointProjectProgress(_ state: AgentRuntime.AgentState? = nil,
                                   thread: ChatThread? = nil, reason: String? = nil,
                                   planUpdateOnly: Bool = false, cachedOnly: Bool = false) {
        guard let session = projectProgressSession,
              let thread = thread ?? activeThread,
              thread.runtimeDescriptor.identity == session.chat,
              thread.projectMemoryEnabled,
              thread.projectPath == session.writer.policy.workspaceRoot.path else { return }
        if let state {
            guard state.id == session.taskID else { return }
            session.state = state
        }
        if cachedOnly {
            guard session.hasWork || session.hasExistingProgress,
                  projectProgressWriteAllowed(session, thread: thread),
                  let cached = session.cachedProgress ?? session.previousProgress else { return }
            enqueueProjectProgress(cached, session: session, thread: thread, reason: reason)
            return
        }
        guard let state = session.state else { return }
        let hadWork = session.hasWork
        var shouldWrite = !planUpdateOnly
        if planUpdateOnly {
            let callID = state.toolHistory.last {
                $0.toolName == AgentPlanning.toolName && $0.succeeded && $0.providerWasInvoked
            }?.callID
            shouldWrite = state.planCreatedStorage == true
                && (session.lastPlan != state.tasks || callID != session.lastPlanCallID)
            session.lastPlanCallID = callID
        }
        session.lastPlan = state.tasks
        let identifier = session.taskID.uuidString.lowercased()
        // Fetch only this task's evidence in its owner's context. Relationship
        // arrays may hydrate unrelated transcripts and full checkpoint contents.
        guard let context = thread.modelContext else {
            noteProjectProgressCollectionFailure(ChatPersistenceError.detachedModel, session: session)
            return
        }
        let threadID: UUID? = thread.id
        let taskIdentifier: String? = identifier
        let files: [String]
        let commandRows: [StoredMessage]
        do {
            _ = try persistence.reference(to: thread, operation: "collect project progress")
            var bridge = FetchDescriptor<StoredMessage>(predicate: #Predicate { row in
                row.thread?.id == threadID && row.toolTaskIdentifier == taskIdentifier
            }, sortBy: [SortDescriptor(\.timestamp), SortDescriptor(\.toolCallIdentifier)])
            bridge.propertiesToFetch = [\.toolRunIdentifier, \.timestamp, \.toolCallIdentifier]
            bridge.includePendingChanges = true
            bridge.fetchLimit = 256
            var legacy: Set<String> = []
            var offset = 0
            while true {
                bridge.fetchOffset = offset
                let page = try context.fetch(bridge)
                for row in page where !row.isDeleted {
                    if let attempt = row.toolRunIdentifier { legacy.insert(attempt) }
                }
                guard page.count == 256 else { break }
                offset += page.count
            }
            let identifiers = Array(legacy.union([identifier]))
            let checkpointOwner = #Predicate<FileCheckpointRecord> { row in
                row.thread?.id == threadID && identifiers.contains(row.runIdentifier)
            }
            // SQL inequality excludes NULL hashes for created and deleted files.
            let checkpointChanged = #Predicate<FileCheckpointRecord> { row in
                row.previousSHA256 == nil || row.resultingSHA256 == nil
                    || row.previousSHA256 != row.resultingSHA256
            }
            var checkpoints = FetchDescriptor<FileCheckpointRecord>(predicate: #Predicate { row in
                checkpointOwner.evaluate(row) && checkpointChanged.evaluate(row)
            }, sortBy: [SortDescriptor(\.createdAt, order: .reverse), SortDescriptor(\.relativePath)])
            checkpoints.propertiesToFetch = [\.runIdentifier, \.relativePath, \.previousSHA256,
                \.resultingSHA256, \.restoredAt, \.createdAt]
            checkpoints.includePendingChanges = true
            checkpoints.fetchLimit = 32
            files = try context.fetch(checkpoints).filter { !$0.isDeleted }
                .map { $0.relativePath + ($0.restoredAt == nil ? "" : " (restored)") }.sorted()
            let optionalIdentifiers: [String?] = identifiers.map { Optional($0) }
            var commands = FetchDescriptor<StoredMessage>(predicate: #Predicate { row in
                row.thread?.id == threadID && row.role == "tool"
                    && (row.toolTaskIdentifier == taskIdentifier || optionalIdentifiers.contains(row.toolRunIdentifier))
            }, sortBy: [SortDescriptor(\.timestamp, order: .reverse), SortDescriptor(\.toolCallIdentifier)])
            commands.propertiesToFetch = [\.role, \.timestamp, \.toolName, \.toolSummary, \.toolRequestText,
                \.toolOutcomeKindStorage, \.toolCommandFeedbackStorage, \.toolCallIdentifier, \.toolProcessMayHaveStarted]
            commands.includePendingChanges = true
            commands.fetchLimit = 256
            let commandNames = [TerminalToolbox.toolName, WorkspaceCommandToolbox.toolName, SafeShellToolbox.toolName]
            commandRows = Array(try context.fetch(commands).filter {
                !$0.isDeleted && commandNames.contains($0.toolName ?? "")
                    && $0.toolProcessMayHaveStarted != false && $0.toolOutcomeKind != .declined
            }.reversed())
        } catch {
            noteProjectProgressCollectionFailure(error, session: session)
            return
        }
        var lastCommands: [String: StoredMessage] = [:]
        var order: [String] = []
        for row in commandRows {
            let text = row.toolName == TerminalToolbox.toolName
                ? TerminalDetailPolicy.originalCommand(row.toolRequestText ?? row.toolSummary ?? "")
                : TerminalDetailPolicy.arguments(row.toolRequestText ?? row.toolSummary ?? "")
            if lastCommands[text] == nil { order.append(text) }
            lastCommands[text] = row
        }
        func diagnostics(_ text: String) -> [String] {
            let bounded = ChatContentPolicy.boundedFragment(text, maximumBytes: 8_192).value
            let lines = bounded.split(separator: "\n").map(String.init)
            let errors = lines.filter {
                let line = $0.lowercased()
                return line.contains("error:") || line.contains("fatal error") || line.contains("error[")
            }
            return Array((errors.isEmpty ? lines : errors).suffix(3))
        }
        for text in order {
            guard let row = lastCommands[text] else { continue }
            let action = row.toolCommandFeedback?.receipt?.action
                ?? TerminalVerificationClassifier.action(for: text)
            guard action == "build" || action == "test" else { continue }
            session.hasWork = true
            let key = ChatContentPolicy.boundedFragment(text, maximumBytes: 512).value
            let result = row.toolCommandFeedback?.cardResult
                ?? ToolActivityPresentation.label(for: row.toolOutcomeKind ?? .unknown)
            let exit = row.toolCommandFeedback?.receipt?.processExitStatus.map { " (exit \($0))" } ?? ""
            session.commandOrder.removeAll { $0 == key }
            session.commandOrder.append(key)
            session.commands[key] = "\(key) — \(result)\(exit)"
            session.commandErrors[key] = row.toolOutcomeKind.map { !$0.isSuccess } == true
                ? diagnostics(row.content) : []
        }
        let fileCallID = state.mutationReceipts.last(where: \.changedContents)?.callID
        let commandCallID = state.toolHistory.last {
            $0.projectCommandReceipt?.action == "build" || $0.projectCommandReceipt?.action == "test"
        }?.callID
        if !files.isEmpty || fileCallID != nil || commandCallID != nil
            || (state.planCreatedStorage == true && !state.tasks.isEmpty) {
            session.hasWork = true
        }
        if !hadWork && session.hasWork { shouldWrite = true }
        if fileCallID != session.lastFileCallID || commandCallID != session.lastCommandCallID {
            shouldWrite = true
            session.lastFileCallID = fileCallID
            session.lastCommandCallID = commandCallID
        }
        if !session.hasWork, var previous = session.previousProgress {
            previous.notes = session.notes
            session.cachedProgress = previous
            if !planUpdateOnly {
                enqueueProjectProgress(previous, session: session, thread: thread, reason: reason)
            }
            return
        }
        while session.commandOrder.count > 8 {
            let removed = session.commandOrder.removeFirst()
            session.commands.removeValue(forKey: removed)
            session.commandErrors.removeValue(forKey: removed)
        }
        let commands = session.commandOrder.compactMap { session.commands[$0] }
        var errors = Array(session.commandOrder.flatMap { session.commandErrors[$0] ?? [] }.suffix(6))
        if let result = state.toolHistory.last, !result.succeeded {
            errors.append(contentsOf: diagnostics(result.content))
        }
        if state.phase == .failed, let error = state.errors.last { errors.append(error.message) }
        let next = state.tasks.first { $0.status == .running }
            ?? state.tasks.first { $0.status != .done }
        let nextStep: String
        if let next { nextStep = next.title }
        else if !errors.isEmpty { nextStep = "Resolve the last error and repeat the recorded command." }
        else if state.phase == .finished { nextStep = "Review the result with the user." }
        else { nextStep = session.previousProgress?.nextStep
            ?? "Continue the task from the recorded files and command results." }
        let plan = state.planCreatedStorage == true || state.phase == .finished
            ? state.tasks.map { "[\($0.status.rawValue)] \($0.title)" }
            : session.previousProgress?.plan ?? []
        let progress = WorkspaceProgressSnapshot(task: state.task, plan: plan,
            changedFiles: files, commands: commands, errors: errors, nextStep: nextStep,
            model: session.model, notes: session.notes)
        session.cachedProgress = progress
        guard shouldWrite, session.hasWork || session.hasExistingProgress else { return }
        enqueueProjectProgress(progress, session: session, thread: thread, reason: reason)
    }

    private func enqueueProjectProgress(_ snapshot: WorkspaceProgressSnapshot,
                                        session: AgentProjectProgressSession,
                                        thread: ChatThread, reason: String?) {
        guard session.hasWork || session.hasExistingProgress else { return }
        var progress = snapshot
        progress.timestamp = .now
        progress.lastRun = reason ?? progress.lastRun ?? "Working"
        if let reason, reason.hasPrefix("Failed: ") {
            progress.errors.append(String(reason.dropFirst("Failed: ".count)))
        }
        guard projectProgressWriteAllowed(session, thread: thread) else {
            session.pendingProgress = progress
            return
        }
        let destination = try? persistence.reference(to: thread, operation: "bind project progress trace")
        session.writer.save(progress) { [weak self, weak session] diagnostic in
            guard let diagnostic else { return }
            Task { @MainActor in
                guard let self, let session, session.lastDiagnostic != diagnostic else { return }
                session.lastDiagnostic = diagnostic
                if let thread = try? destination?.resolve(),
                   let record = thread.runRecords.first(where: { $0.id == session.taskID }),
                   var current = record.runtimeState {
                    current.noteDiagnostic(diagnostic)
                    self.updateOwnedModel(record) { $0.runtimeState = current }
                    self.savePersistedContext(failing: "save project progress diagnostic") {
                        try self.saveContext(record.modelContext, operation: "save project progress diagnostic")
                    }
                }
            }
        }
    }

    private func noteProjectProgressCollectionFailure(_ error: Error,
                                                      session: AgentProjectProgressSession) {
        let diagnostic = "Project progress skipped: could not read task records: \(error.localizedDescription)"
        guard session.lastDiagnostic != diagnostic else { return }
        session.lastDiagnostic = diagnostic
        if var state = session.state {
            state.noteDiagnostic(diagnostic)
            session.state = state
        }
        guard let record = try? session.threadReference.run(id: session.taskID).resolve(),
              var current = record.runtimeState else { return }
        current.noteDiagnostic(diagnostic)
        updateOwnedModel(record) { $0.runtimeState = current }
        savePersistedContext(failing: "save project progress diagnostic") {
            try saveContext(record.modelContext, operation: "save project progress diagnostic")
        }
    }

    func checkpointProjectProgressBeforeCompaction(thread: ChatThread) async {
        checkpointProjectProgress(thread: thread, reason: "Before context compaction")
        await authorizePendingProjectProgress()
        await projectProgressSession?.writer.flush()
    }

    func saveProjectProgressNotes(_ response: String, chat: ChatRuntimeIdentity, taskID: UUID?) async {
        guard !Task.isCancelled, let session = projectProgressSession, session.chat == chat,
              taskID == session.taskID,
              let thread = try? persistence.runtimeDescriptor(for: chat), thread.projectMemoryEnabled,
              thread.projectPath == session.writer.policy.workspaceRoot.path else { return }
        struct Review: Decodable { let project: [String] }
        let answer = ThinkingParser.parse(response).answer
        guard let start = answer.firstIndex(of: "{"), let end = answer.lastIndex(of: "}"),
              let review = try? JSONDecoder().decode(Review.self, from: Data(answer[start...end].utf8)) else { return }
        for note in review.project.prefix(5) {
            let note = note.split(whereSeparator: \.isWhitespace).joined(separator: " ")
            guard !note.isEmpty, note.utf8.count <= 256, !session.notes.contains(note) else { continue }
            session.notes.append(note)
        }
        session.notes = Array(session.notes.suffix(5))
        if let thread = try? session.threadReference.resolve(),
           var progress = session.cachedProgress ?? session.previousProgress {
            progress.notes = session.notes
            session.cachedProgress = progress
            enqueueProjectProgress(progress, session: session, thread: thread, reason: nil)
            await session.writer.flush()
        }
    }
}
