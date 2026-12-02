import Foundation
import Observation
import CryptoKit
import SwiftData
import CoreImage

extension ChatController {

    private func startBackgroundStop(runID: RunSupervisor.RunID, taskID: UUID?,
                                     runtime: RuntimeCoordinator) -> Task<Bool, Never> {
        let task: Task<Bool, Never>
#if DEBUG
        if let backgroundStopForTesting { task = backgroundStopForTesting(runID.uuid, taskID) }
        else { task = TerminalBackgroundProcesses.shared.stop(runID: runID.uuid, taskID: taskID) }
#else
        task = TerminalBackgroundProcesses.shared.stop(runID: runID.uuid, taskID: taskID)
#endif
        runtime.runSupervisor.retainCleanupTask(task, for: runID)
        return task
    }

    func cancelAgentMemoryReviewAndWait() async {
        let review = agentMemoryReviewTask
        agentMemoryReviewTask = nil
        agentMemoryReviewID = nil
        review?.cancel()
        await review?.value
    }

    func discardDeletedChatContinuations(_ identities: Set<ChatRuntimeIdentity>, erasingAll: Bool = false) {
        if erasingAll { attachmentReadPreparation.cancelAndJoin() }
        else { for identity in identities { attachmentReadPreparation.cancelAndJoin(owner: identity) } }
        if let identity = activeThread?.runtimeDescriptor.identity, identities.contains(identity) {
            activeDiagnosticLane?.cancelAndDrop()
        }
        if erasingAll {
            projectProgressReadPreparation.cancel()
            projectProgressSession = nil
            agentContinuationCache.invalidate(nil)
            questionPresentationChats.removeAll()
        } else if let session = projectProgressSession, identities.contains(session.chat) {
            projectProgressReadPreparation.cancel()
            projectProgressSession = nil
        }
        questionPresentationChats.subtract(identities)
        for identity in identities {
            agentTranscriptContinuations.removeValue(forKey: identity)
            ggufAgentTranscriptContinuations.removeValue(forKey: identity)
        }
    }

    /// Requests cancellation for this controller's exact run. State remains busy
    /// until the supervisor has joined operation and cleanup.
    @discardableResult
    func stop(using runtime: RuntimeCoordinator) -> Bool {
        let stoppedAttachments = attachmentReadPreparation.hasPending
        attachmentReadPreparation.cancelAndJoin()
        projectProgressReadPreparation.cancel()
        let stoppedReview = agentMemoryReviewTask != nil
        let stoppedPreparation = pendingScheduledQueuePreparations + pendingResumePreparations > 0
        cancelScheduledQueuePreparations()
        agentMemoryReviewTask?.cancel()
        guard let runID = activeHandle?.id else { return stoppedReview || stoppedPreparation || stoppedAttachments }
        backgroundStopTask = startBackgroundStop(runID: runID,
            taskID: (try? activeRunReference?.resolve())?.id, runtime: runtime)
        checkpointProjectProgress(reason: "Stopped by user", cachedOnly: true)
        handoffPauseIntentRunID = nil
        if userPauseIntentRunID == runID {
            // A hard Stop may intentionally override a Pause while the joined
            // cancellation is still draining.
            userPauseIntentRunID = nil
        }
        contextCancellationReason("Stopped by user.")
        setRunActivity(.stopping)
        return runtime.cancel(runID: runID)
    }

    func stopAndWait(using runtime: RuntimeCoordinator) async {
        // Close admission before any teardown await, including a memory review
        // that may keep running after cancellation.
        scheduledQueueDrainCount += 1
        projectFolderAccess.suspendRequests()
        defer {
            projectFolderAccess.resumeRequests()
            scheduledQueueDrainCount -= 1
        }
        cancelScheduledQueuePreparations()
        agentMemoryReviewTask?.cancel()
        checkpointProjectProgress(reason: "Cancelled", cachedOnly: true)
        projectProgressReadPreparation.cancel()
        if let handle = activeHandle {
            backgroundStopTask = startBackgroundStop(runID: handle.id,
                taskID: (try? activeRunReference?.resolve())?.id, runtime: runtime)
            _ = runtime.cancel(runID: handle.id)
        }
        let stoppingBackground = backgroundStopTask
        await cancelAgentMemoryReviewAndWait()
        await projectProgressReadPreparation.cancelAndWait()
        await attachmentReadPreparation.cancelAndWait()
        await cancelScheduledQueuePreparationsAndWait()
        await projectFolderAccess.waitForRequests()
        await waitForResumePreparation()
        guard let handle = activeHandle else { _ = await stoppingBackground?.value; return }
        handoffPauseIntentRunID = nil
        if userPauseIntentRunID == handle.id {
            userPauseIntentRunID = nil
        }
        _ = runtime.cancel(runID: handle.id)
        _ = try? await runtime.wait(for: handle)
        _ = await stoppingBackground?.value
    }

    /// Cooperatively pauses the exact active Agent run. The supervisor's
    /// cancellation path is still joined; `finishRun` alone publishes the
    /// durable `pausedByUser` state after generation and cleanup have exited.
    @discardableResult
    func pause(using runtime: RuntimeCoordinator) -> Bool {
        guard let handle = activeHandle,
              activeRunUsesStructuredRuntime
        else { return false }
        if userPauseIntentRunID == handle.id {
            return true
        }
        userPauseIntentRunID = handle.id
        checkpointProjectProgress(reason: "Paused by user", cachedOnly: true)
        setRunActivity(.pausing)
        guard runtime.cancel(runID: handle.id) else {
            if userPauseIntentRunID == handle.id {
                userPauseIntentRunID = nil
            }
            return false
        }
        return true
    }

    /// UI convenience that does not report the run paused until its owned
    /// operation, generator synchronization, cleanup, and persistence joined.
    func pauseAndWait(using runtime: RuntimeCoordinator) async {
        guard let handle = activeHandle,
              pause(using: runtime)
        else { return }
        _ = try? await runtime.wait(for: handle)
    }

    /// The modal may outlive its rendered request. Never let a stale approval
    /// pause a different run, or turn an ordinary chat into a resumable task.
    func canPauseTask(for request: ApprovalRequest) -> Bool {
        pendingApproval === request
            && activeHandle?.id == request.runID
            && activeRunUsesStructuredRuntime
    }

    /// Shares Pause's cancellation and joined cleanup; it does not grant or
    /// deny permission through the UI response path. Cancellation alone clears
    /// the pending request before the provider can perform its operation.
    @discardableResult
    func pauseTaskAndWait(
        for request: ApprovalRequest,
        using runtime: RuntimeCoordinator
    ) async -> Bool {
        guard canPauseTask(for: request), let handle = activeHandle else { return false }
        // Capture and cancellation share this MainActor turn. No approval can
        // be granted in between, and no cancelled-history heuristic is used.
        if request.scope == .gitRead, let binding = request.gitReadBinding {
            pausedGitReadIntent = (handle.id, binding.pending(approvalID: request.id))
        }
        guard pause(using: runtime) else {
            pausedGitReadIntent = nil
            return false
        }
        _ = try? await runtime.wait(for: handle)
        return true
    }

    func isActive(thread: ChatThread) -> Bool {
        activeThread === thread && activeHandle != nil
    }

    func resumableRun(for thread: ChatThread) -> AgentRunRecord? {
        guard let record = latestTaskRun(in: thread),
              !Self.userPauseWasSuperseded(record, in: thread),
              ([.pausedByUser, .interruptedByShutdown, .incomplete, .pausedResumable, .pausedForContext, .failed].contains(record.status)
                || Self.isStoppedNativeMLXRun(record)),
              record.runtimeState != nil, Self.savedRunResumeFailure(in: record) == nil,
              record.kind == "agent" || record.kind == "agent-resume"
        else { return nil }
        return record
    }

    /// Recovery belongs to the newest foreground task, including a newer Chat
    /// turn. Historical records remain intact for their own timeline.
    func latestTaskRun(in thread: ChatThread) -> AgentRunRecord? {
        thread.runRecords.filter { $0.parentRunIdentifier == nil }
            .max { $0.createdAt < $1.createdAt }
    }

    static func requestAfterUserPause(_ record: AgentRunRecord, in thread: ChatThread) -> StoredMessage? {
        guard record.status == .pausedByUser else { return nil }
        let users = thread.sortedMessages.filter(\.isUser)
        // Admission creates the run before its initiating message. Legacy
        // stores can also save that message after the paused state itself.
        // Use the same exact-goal/nearest-time ownership as the timeline.
        let original = users.filter { $0.content == record.goal }.min {
            abs($0.timestamp.timeIntervalSince(record.createdAt))
                < abs($1.timestamp.timeIntervalSince(record.createdAt))
        }
        return users.first { $0 !== original && $0.timestamp > record.updatedAt }
    }

    static func userPauseWasSuperseded(_ record: AgentRunRecord, in thread: ChatThread) -> Bool {
        record.status == .pausedByUser && (requestAfterUserPause(record, in: thread) != nil
            || thread.runRecords.contains {
                $0.parentRunIdentifier == nil && $0.createdAt > record.createdAt
            })
    }

    private static func isStoppedNativeMLXRun(_ record: AgentRunRecord) -> Bool {
        guard record.status == .cancelled,
              let model = record.runtimeState?.toolCapabilityManifestStorage?.modelRuntime else { return false }
        return model.format == .mlx && model.externalBindingDigest == nil
    }

    /// A legacy all-nil snapshot may receive one capability freeze. Any other
    /// saved lifecycle must already contain a complete, authentic frozen
    /// manifest before the UI can offer Resume or Compact and Continue.
    static func capabilityManifestResumeFailure(
        in state: AgentRuntime.AgentState
    ) -> AgentRuntime.ToolCapabilityManifestError? {
        switch (
            state.toolCapabilityManifestPreparationStorage,
            state.toolCapabilityManifestStorage,
            state.toolCapabilityManifestSHA256Storage
        ) {
        case (nil, nil, nil):
            return nil
        case (.pending?, nil, nil):
            return .incompleteFreeze
        case (.failed?, _, _):
            return .failedFreeze
        case (.frozen?, let manifest?, let digest?):
            guard AgentRuntime.ToolCapabilityManifest.isSHA256(digest),
                  (try? manifest.canonicalSHA256()) == digest
            else { return .corruptSnapshot }
            return nil
        default:
            return .corruptSnapshot
        }
    }

    /// One terminal transition for every setup exit, including cancellation
    /// before the supervisor invokes the operation. Never alter a freeze that
    /// already succeeded or grant a legacy snapshot a new capability surface.
    @discardableResult
    private static func failPendingCapabilityManifest(
        in state: inout AgentRuntime.AgentState
    ) -> Bool {
        guard state.toolCapabilityManifestPreparationStorage == .pending
        else { return false }
        state.toolCapabilityManifestPreparationStorage = .failed
        state.toolCapabilityManifestStorage = nil
        state.toolCapabilityManifestSHA256Storage = nil
        return true
    }

    static func canRetryUnstartedPreparation(_ record: AgentRunRecord) -> Bool {
        guard [.failed, .pausedResumable, .pausedByUser, .interruptedByShutdown, .recovering]
            .contains(record.status) else { return false }
        return hasUnstartedPreparation(record)
    }

    private static func hasUnstartedPreparation(_ record: AgentRunRecord) -> Bool {
        guard record.kind == "agent" || record.kind == "agent-resume",
              record.parentRunIdentifier == nil,
              !record.hasCorruptRuntimeState, let state = record.runtimeState,
              state.id == record.id, state.task == record.goal,
              AgentRuntime.ToolCapabilityManifestResumePolicy.permitsUnstartedPreparationRetry(state),
              let thread = record.thread else { return false }
        let identifier = record.id.uuidString.lowercased()
        // Disk checkpoints and independently stored tool rows can outlive an
        // interrupted state save. Their presence prevents a fresh preparation.
        return !thread.fileCheckpoints.contains { $0.runIdentifier == identifier }
            && !thread.messages.contains {
                ($0.toolRunIdentifier == identifier || $0.toolTaskIdentifier == identifier)
                    && ($0.toolCallIdentifier != nil
                        || ($0.isTool && !["agent_failed", "agent_completed"].contains($0.toolName ?? "")))
            }
    }

    /// Rendering recovery controls must remain read-only, even before the
    /// presentation task has quarantined an unsafe checkpoint.
    private static func savedRunResumeFailure(in record: AgentRunRecord) -> String? {
        if record.hasCorruptRuntimeState {
            return "Resume was refused because the saved Agent state is corrupt or unreadable. Start a new task."
        }
        return nil
    }

    /// An explicit presentation/command lifecycle boundary, never a getter.
    /// Validate the complete mutation set before changing it. A failed save
    /// retains the in-memory refusal and visible warning without rolling back
    /// unrelated changes; pure recovery queries never retry persistence.
    @discardableResult
    func prepareSavedTaskRecovery(in thread: ChatThread) -> Bool {
        let suspendedStatuses: Set<AgentRunStatus> = [
            .pausedByUser,
            .interruptedByShutdown,
            .pausedResumable,
            .pausedForContext,
        ]
        let unsafe = thread.runRecords.compactMap { record -> (AgentRunRecord, String)? in
            guard suspendedStatuses.contains(record.status) || Self.isStoppedNativeMLXRun(record),
                  record.kind == "agent" || record.kind == "agent-resume"
            else { return nil }
            guard let failure = Self.savedRunResumeFailure(in: record)
            else { return nil }
            return (record, failure)
        }
        guard !unsafe.isEmpty else { return true }
        var models: [any PersistentModel] = [thread]
        models.append(contentsOf: unsafe.map { $0.0 })
        return savePersistedContext(failing: "save unsafe Agent state quarantine") {
            try mutateOwnedModels(models, operation: "save unsafe Agent state quarantine") {
                guard unsafe.allSatisfy({ $0.0.thread === thread }) else {
                    throw ChatPersistenceError.foreignModel
                }
                for (record, message) in unsafe {
                    if var state = record.runtimeState,
                       Self.failPendingCapabilityManifest(in: &state) {
                        record.runtimeState = state
                    }
                    record.lastError = message
                    record.status = .failed
                }
            }
            try saveContext(thread.modelContext, operation: "save unsafe Agent state quarantine")
        } == nil
    }

    func interruptedRunRequiresManualReview(
        _ record: AgentRunRecord
    ) -> Bool {
        false
    }

    func contextPausedRun(for thread: ChatThread) -> AgentRunRecord? {
        // Old context pauses resume through the ordinary loop; it compacts only
        // after measuring that the next pass cannot fit.
        nil
    }

    @discardableResult
    func compactAndContinuePausedRun(
        in thread: ChatThread,
        runtime: RuntimeCoordinator,
        availableModels: [DiscoveredModel] = []
    ) async -> Bool {
        guard !isGenerating,
              prepareSavedTaskRecovery(in: thread),
              let record = contextPausedRun(for: thread)
        else { return false }
        updateOwnedModel(thread) {
            $0.automaticCompactionEnabled = true
        }
        return await resumeSavedAgentRun(
            record,
            in: thread,
            runtime: runtime,
            availableModels: availableModels,
            explicitForegroundSegmentGrant: true
        )
    }

    @discardableResult
    func resumeInterruptedRun(
        in thread: ChatThread,
        runtime: RuntimeCoordinator,
        availableModels: [DiscoveredModel] = [],
        goalClarification: String? = nil,
        expectedRunID: UUID? = nil
    ) async -> Bool {
        guard !isGenerating,
              prepareSavedTaskRecovery(in: thread),
              let record = resumableRun(for: thread),
              expectedRunID == nil || expectedRunID == record.id
        else { return false }
        return await resumeSavedAgentRun(
            record,
            in: thread,
            runtime: runtime,
            availableModels: availableModels,
            goalClarification: goalClarification,
            explicitForegroundSegmentGrant: true
        )
    }

    func resumeSavedAgentRun(
        _ record: AgentRunRecord,
        in thread: ChatThread,
        runtime: RuntimeCoordinator,
        availableModels: [DiscoveredModel],
        goalClarification: String? = nil,
        explicitForegroundSegmentGrant: Bool = false
    ) async -> Bool {
        guard !Task.isCancelled, !admissionSuspended, scheduledQueueDrainCount == 0, scheduledQueueProjectOwner == nil,
              !isGenerating, !runtime.runtimeOperationActive,
              !runtime.runSupervisor.hasActiveRun, runtime.runSupervisor.state == .idle else { return false }
        // Admission is owned before even the first saved-graph lookup or
        // immutable identity query. Invalidated workers remain counted until
        // this invocation returns, including their final MainActor drain.
        let identity = thread.runtimeDescriptor.identity, request = UUID()
        resumePreparationRequests[identity] = request
        resumePreparationGenerations[identity] = request
        beginRunControlPreparation(thread: thread, runtime: runtime, request: request, kind: .resume)
        pendingResumePreparations += 1
        defer {
            finishRunControlPreparation(thread: thread, request: request)
            if scheduledQueueProjectOwner == request {
                projectFolderAccess.discardPreparedAdmission()
                scheduledQueueProjectOwner = nil
            }
            if resumePreparationRequests[identity] == request { resumePreparationRequests[identity] = nil }
            if resumePreparationGenerations[identity] == request { resumePreparationGenerations[identity] = nil }
            finishResumePreparation()
        }
        var expectedWarning = agentPersistenceWarning
        let routingRevision = modelRoutingRevision
        let route = ScheduledPreparationBinding { try modelRouting?.routeStamp(thread) }
        let selectedModel = ScheduledPreparationBinding { try modelRouting?.selectedModel(thread) }
        let routePermitsResume = modelRouting?.prepareResume(thread, runtime, record) ?? true
        let sameRoute: @MainActor () -> Bool = {
            self.modelRoutingRevision == routingRevision
                && ScheduledPreparationBinding({ try self.modelRouting?.routeStamp(thread) }) == route
                && ScheduledPreparationBinding({ try self.modelRouting?.selectedModel(thread) }) == selectedModel
                && (self.modelRouting?.prepareResume(thread, runtime, record) ?? true) == routePermitsResume
        }
        let ownsRequest: @MainActor () -> Bool = {
            !Task.isCancelled && !self.admissionSuspended && self.scheduledQueueDrainCount == 0
                && self.resumePreparationRequests[identity] == request
                && !self.isGenerating && !runtime.runtimeOperationActive
                && !runtime.runSupervisor.hasActiveRun && runtime.runSupervisor.state == .idle && sameRoute()
        }
        let ownsCompensation: @MainActor () -> Bool = {
            self.resumePreparationGenerations[identity] == request
                && (self.resumePreparationRequests[identity] == nil || self.resumePreparationRequests[identity] == request)
                && !self.isGenerating && !runtime.runtimeOperationActive
                && !runtime.runSupervisor.hasActiveRun && runtime.runSupervisor.state == .idle && sameRoute()
        }
        let prepared: ScheduledRequestPolicy.PreparedResumeExecution
        let scheduledResume: ScheduledRequestPolicy.Execution?
        do {
            prepared = try await ScheduledRequestPolicy.prepareResumeExecution(record, thread: thread, runtime: runtime,
                persistence: persistence, preparation: scheduledQueueIdentityPreparation,
                query: scheduledQueueIdentityQuery, applicationURL: scheduledResumeApplicationURL,
                isCompensationCurrent: ownsCompensation, isCurrent: ownsRequest)
            scheduledResume = try prepared.resolve(record, thread: thread, runtime: runtime)
        } catch {
            guard ownsRequest(), !(error is CancellationError), agentPersistenceWarning == expectedWarning else { return false }
            agentPersistenceWarning = error.localizedDescription
            return false
        }
        let isCurrent: @MainActor () -> Bool = {
            do { _ = try prepared.resolve(record, thread: thread, runtime: runtime); return true }
            catch { return false }
        }
        // Advance only our own synchronous state changes. A fresh snapshot
        // after an arbitrary await would adopt someone else's edits or record.
        func changing<Value>(_ change: () throws -> Value) throws -> Value {
            guard isCurrent() else { throw CancellationError() }
            let previousWarning = agentPersistenceWarning
            defer {
                if previousWarning != expectedWarning { agentPersistenceWarning = previousWarning }
                else { expectedWarning = agentPersistenceWarning }
            }
            return try prepared.updating(change)
        }
        guard scheduledQueueProjectOwner == nil else { return false }
        scheduledQueueProjectOwner = request
        if scheduledResume?.mode != .chat && scheduledResume?.mode != .computer {
            guard await prepareProjectFolder(in: thread, resumedState: record.runtimeState, isCurrent: isCurrent),
                  isCurrent() else { return false }
        }
        guard isCurrent() else { return false }
        if record.runtimeState?.toolCapabilityManifestStorage?.modelRuntime.externalBindingDigest != nil
            || availableModels.contains(where: { $0.id == record.modelIdentifier && $0.externalEngine != nil }) {
            if agentPersistenceWarning == expectedWarning { agentPersistenceWarning = ExternalAgentProtocol.foregroundOnly }
            return false
        }
        guard routePermitsResume else { return false }
        do {
            try changing {
                let destination = try persistence.reference(to: thread, operation: "prepare task resume")
                guard try destination.run(id: record.id).resolve() === record else { throw ChatPersistenceError.foreignModel }
                try destination.session.update(record) { _ in }
                if runtime.chatAccess == nil { runtime.chatAccess = persistence }
            }
        } catch {
            if isCurrent() {
                _ = try? changing { savePersistedContext(failing: "prepare task resume") { throw error } }
            }
            return false
        }
        guard (try? changing({ prepareSavedTaskRecovery(in: thread) })) == true else {
            if isCurrent() { runtime.releaseAgentContinuity(runID: record.id) }
            return false
        }
        let suspendedStatus = record.status
        let unfinishedStateData = suspendedStatus == .incomplete ? record.runtimeStateData : nil
        var admittedUnfinishedResume = false
        var modelRecoveryCheckpoint: (data: Data?, error: String?)?
        defer {
            if !admittedUnfinishedResume, let checkpoint = modelRecoveryCheckpoint {
                let previousWarning = agentPersistenceWarning
                _ = prepared.compensateRejectedModelLoad {
                    guard record.status == .recovering else { return }
                    updateOwnedModel(record) {
                        $0.runtimeStateData = checkpoint.data
                        $0.lastError = checkpoint.error
                    }
                    updateAgentRunStatus(record, status: suspendedStatus, runtime: runtime)
                    savePersistedContext(failing: "restore task after rejected model preparation") {
                        try saveContext(record.modelContext, operation: "restore task after rejected model preparation")
                    }
                }
                if previousWarning != expectedWarning { agentPersistenceWarning = previousWarning }
                else { expectedWarning = agentPersistenceWarning }
            }
        }
        defer {
            if let unfinishedStateData, !admittedUnfinishedResume, isCurrent(), record.status != .failed {
                // Preserve the exact bytes and only the still-owned record.
                // Supersession, deletion or a newer failed state revokes this.
                _ = try? changing {
                    updateOwnedModel(record) {
                        $0.runtimeStateData = unfinishedStateData
                        $0.status = .incomplete
                    }
                    savePersistedContext(failing: "restore unfinished task after resume preparation refusal") {
                        try saveContext(record.modelContext, operation: "restore unfinished task after resume preparation refusal")
                    }
                }
            }
        }
        let resumeFailureStatus: AgentRunStatus = suspendedStatus == .pausedByUser
            || suspendedStatus == .interruptedByShutdown || suspendedStatus == .incomplete
            ? suspendedStatus : .pausedResumable
        func refuse(_ message: String, operation: String, status: AgentRunStatus? = nil) {
            _ = try? changing {
                updateOwnedModel(record) { $0.lastError = message }
                updateAgentRunStatus(record, status: status ?? resumeFailureStatus, runtime: runtime)
                savePersistedContext(failing: operation) { try saveContext(record.modelContext, operation: operation) }
            }
        }
        if let state = record.runtimeState, !CouncilExecutionPolicy.canResumeSavedRun(state: state) {
            refuse("Council cannot resume because its exact frozen context is unavailable. Start a new Council.",
                   operation: "save unsafe Council resume refusal", status: .failed)
            return false
        }
        if let state = record.runtimeState, !CouncilExecutionPolicy.isGeneralCouncilState(state),
           let frozenBinding = state.workspaceRootBindingStorage {
            let currentBinding = ProjectFolderSelection.validatedPath(thread.projectPath)
                .flatMap { try? AgentRuntime.WorkspaceRootBinding.capture(path: $0) }
            guard currentBinding == frozenBinding else {
                refuse("Resume refused because the selected Folder no longer matches the saved Agent workspace. Select the original Folder or start a new task.",
                       operation: "save workspace-mismatch resume refusal")
                return false
            }
        }
        if !runtime.engine.isModelLoaded {
            let checkpointBeforeModelLoad = record.runtimeStateData
            let errorBeforeModelLoad = record.lastError
            modelRecoveryCheckpoint = (checkpointBeforeModelLoad, errorBeforeModelLoad)
            func restoreRejectedModelLoad(_ error: Error? = nil) {
                let previousWarning = agentPersistenceWarning
                _ = prepared.compensateRejectedModelLoad {
                    updateOwnedModel(record) {
                        $0.runtimeStateData = checkpointBeforeModelLoad
                        $0.lastError = error is CancellationError ? errorBeforeModelLoad : error?.localizedDescription ?? errorBeforeModelLoad
                    }
                    updateAgentRunStatus(record, status: resumeFailureStatus, runtime: runtime)
                    savePersistedContext(failing: "restore task after rejected model preparation") {
                        try saveContext(record.modelContext, operation: "restore task after rejected model preparation")
                    }
                }
                if previousWarning != expectedWarning { agentPersistenceWarning = previousWarning }
                else { expectedWarning = agentPersistenceWarning }
            }
            let needsManualModelRecovery = record.runtimeState?.executionTrace.reversed().compactMap(\.stopReason).first == .modelRestoreLimitReached
            do {
                let failure = try changing {
                    recordContinuityTransition(in: record, phase: .recovering,
                        summary: "Reloading the saved model before Agent resume",
                        stopReason: needsManualModelRecovery ? .modelRestoreLimitReached : .modelUnloaded)
                }
                if failure != nil { return false }
                try changing { updateAgentRunStatus(record, status: .recovering, runtime: runtime) }
            } catch { return false }
            guard let model = availableModels.first(where: { $0.id == record.modelIdentifier || $0.sourceURL.path == record.modelSourcePath }) else {
                refuse("Could not find \(record.modelDisplayName ?? "the saved local model") in the current model library.",
                       operation: "save missing-model resume")
                return false
            }
            do {
                try await runtime.load(model)
            } catch {
                // The runtime owns its load; accept only its exact immutable
                // result (or empty failure), after the whole graph still fits.
                guard (try? prepared.finishOwnedModelLoad(model, succeeded: false)) != nil, isCurrent() else {
                    restoreRejectedModelLoad(error)
                    return false
                }
                refuse(error.localizedDescription, operation: "save failed-model resume")
                return false
            }
            guard (try? prepared.finishOwnedModelLoad(model, succeeded: true)) != nil, isCurrent() else {
                restoreRejectedModelLoad()
                return false
            }
        } else if let expected = record.modelIdentifier, runtime.engine.loadedModel?.id != expected {
            refuse(AgentContinuityError.modelUnavailable(
                "Unload the current model so LLMmini can restore \(record.modelDisplayName ?? "the saved model").").localizedDescription,
                operation: "save model-mismatch resume")
            return false
        }
        if let manifest = record.runtimeState?.toolCapabilityManifestStorage {
            do {
                let scheduled = try prepared.resolve(record, thread: thread, runtime: runtime)
                let access = scheduled != nil ? scheduled?.access : runtime.computerApps.access(for: thread.runtimeDescriptor)
                let currentApp = access.map(ComputerAppToolProvider.binding)
                guard currentApp == manifest.computerApp else {
                    throw AgentRuntime.ToolError.policyRejected(
                        ChatModelRoutingError.sameComputerApplicationRequired.localizedDescription
                            + " Legacy window tasks cannot be converted into app access.")
                }
                if manifest.computerApp != nil, !runtime.computerApps.permissionState.isReady {
                    throw AgentRuntime.ToolError.computerRecoveryRequired(.applicationPermissionRequired)
                }
                if scheduled == nil {
                    try await runtime.validateComputerUseForResume(for: thread.runtimeDescriptor, frozenTarget: manifest.computerTarget,
                        didRevokeSelection: { resetContextUsage, previousRevision in
                            _ = try? prepared.finishOwnedComputerTargetRevocation(resettingContextUsage: resetContextUsage,
                                previousRevision: previousRevision)
                        })
                    guard isCurrent() else { return false }
                } else if manifest.computerTarget != nil { throw ScheduledTaskError.invalidAccessConfiguration }
            } catch {
                guard isCurrent() else { return false }
                refuse(ChatContentPolicy.boundedFragment(error.localizedDescription, maximumBytes: ChatContentPolicy.maxErrorBytes).value,
                       operation: "save Computer Use resume preparation")
                return false
            }
        }
        if record.runtimeState?.goalProgress?.outcome?.kind == .blocked {
            do {
                let failure = try changing {
                    updateAgentRunStatus(record, status: resumeFailureStatus, runtime: runtime)
                    return savePersistedContext(failing: "save prepared Goal resume") {
                        try saveContext(record.modelContext, operation: "save prepared Goal resume")
                    }
                }
                if failure != nil { return false }
            } catch { return false }
        }
        guard isCurrent(), modelRouting?.prepareResume(thread, runtime, record) ?? true else { return false }
        if scheduledResume?.mode != .chat && scheduledResume?.mode != .computer {
            guard await prepareProjectFolder(in: thread, resumedState: record.runtimeState, forAdmission: true, isCurrent: isCurrent),
                  isCurrent() else { return false }
        }
        guard isCurrent() else { return false }
        var attachmentReceipt: AttachmentAdmissionReceipt?
        var resumedImages: [URL] = [], resumedVideos: [URL] = [], resumedDocuments: [URL] = []
        if let frozen = record.runtimeState?.attachmentSnapshotStorage {
            guard let source = thread.sortedMessages.last(where: { $0.isUser && (try? Self.attachmentMessageID($0)) == frozen.sourceUserMessageID }) else {
                refuse("The original attached message is unavailable. Start a new task and attach the files again.", operation: "save missing attachment source resume refusal")
                return false
            }
            let sourcePaths = source.docPaths, sourceBlock = source.attachmentPromptBlock
            resumedImages = frozen.imageURLs; resumedVideos = frozen.videoURLs
            resumedDocuments = sourcePaths.map { URL(fileURLWithPath: $0) }
            let currentInput: @MainActor () -> Bool = {
                isCurrent() && !source.isDeleted && source.thread === thread && source.docPaths == sourcePaths
                    && source.attachmentPromptBlock == sourceBlock
                    && (try? Self.attachmentMessageID(source)) == frozen.sourceUserMessageID
            }
            do {
                attachmentReceipt = try await prepareAttachmentInput(images: resumedImages, videos: resumedVideos,
                    documents: resumedDocuments, thread: thread, runtime: runtime,
                    existing: PreparedAttachmentInput(snapshot: frozen, documentPaths: sourcePaths), isCurrent: currentInput)
            } catch {
                guard isCurrent() else { return false }
                if !(error is CancellationError) { refuse(error.localizedDescription, operation: "save attachment resume refusal") }
                return false
            }
        }
        guard isCurrent() else { return false }
        let previousWarning = agentPersistenceWarning
        let started = (try? prepared.admitting {
            send(prompt: record.goal, images: resumedImages, videos: resumedVideos, docs: resumedDocuments, thread: thread, runtime: runtime,
                resumingRunRecord: record, explicitForegroundSegmentGrant: explicitForegroundSegmentGrant,
                preparedScheduledResume: prepared, attachmentReceipt: attachmentReceipt)
        }) ?? false
        if previousWarning != expectedWarning { agentPersistenceWarning = previousWarning }
        else { expectedWarning = agentPersistenceWarning }
        admittedUnfinishedResume = started
        return started
    }

    func activity(for thread: ChatThread) -> RunActivityPresentation? {
        guard isGenerating, activeThread === thread else { return nil }
        return runActivity
    }

    func setRunActivity(_ state: RunActivityState) {
        guard runActivity?.state != state else { return }
        let startedATool = state.isExecutingTool
        runActivity = RunActivityPresentation(
            state: state,
            // The progress strip is the Agent's one live clock. Keep the
            // whole-run origin instead of restarting it on every phase label.
            startedAt: runActivity?.startedAt ?? activeRunStartedAt ?? .now,
            lastToolActivityAt: startedATool
                ? .now
                : runActivity?.lastToolActivityAt,
            step: runActivity?.step,
            maximumSteps: runActivity?.maximumSteps,
            tasks: runActivity?.tasks ?? [], planningEnabled: runActivity?.planningEnabled ?? false,
            planStepsSinceUpdate: runActivity?.planStepsSinceUpdate ?? 0,
            filesCreated: runActivity?.filesCreated ?? 0, filesEdited: runActivity?.filesEdited ?? 0
        )
    }

    func updateAgentRunStatus(
        _ record: AgentRunRecord,
        status: AgentRunStatus,
        runtime: RuntimeCoordinator
    ) {
        // RuntimeCoordinator is the sole source read by idle-unload. Publish
        // there first so a SwiftData save or UI refresh can never leave a stale
        // unload-eligible window between Agent phases.
        updateOwnedModel(record) {
            runtime.updateAgentContinuity(runID: $0.id, status: status)
            $0.status = status
        }
    }

    @discardableResult
    func recordContinuityTransition(
        in record: AgentRunRecord?,
        phase: AgentRuntime.AgentPhase,
        summary: String,
        stopReason: AgentRuntime.TraceStopReason? = nil,
        compactionCount: Int? = nil
    ) -> AgentPersistenceIntegrityError? {
        guard let record, var state = record.runtimeState else { return nil }
        if let compactionCount {
            state.contextCompactionCount = compactionCount
        }
        state.transition(
            to: phase,
            summary: summary,
            stopReason: stopReason
        )
        updateOwnedModel(record) {
            $0.runtimeState = state
        }
        return saveRequiredModelContext(
            record.modelContext,
            failing: "save agent continuity transition"
        )
    }

    func publishAgentState(_ state: AgentRuntime.AgentState) {
        let current = runActivity
        let activity: RunActivityState
        if case .editingFiles = current?.state, !state.activeFiles.isEmpty {
            activity = .editingFiles(state.activeFiles.count)
        } else {
            activity = current?.state ?? .text(state.progressSummary)
        }
        let fileCounts = planFileCountCache.value(state, thread: activeThread)
        runActivity = RunActivityPresentation(
            state: activity,
            startedAt: current?.startedAt ?? state.updatedAt,
            lastToolActivityAt: current?.lastToolActivityAt,
            step: state.currentStep,
            maximumSteps: state.maximumSteps == RunToolCallBudget.unlimited ? nil : state.maximumSteps,
            tasks: state.tasks, planningEnabled: state.planningEnabledStorage == true,
            planStepsSinceUpdate: AgentPlanning.stepsSinceUpdate(state),
            filesCreated: fileCounts.created,
            filesEdited: fileCounts.edited
        )
    }

    private func contextCancellationReason(_ reason: String) {
        let record = activeThread?.runRecords
            .filter { $0.status == .running || $0.status == .waitingForApproval }
            .max(by: { $0.updatedAt < $1.updatedAt })
        updateOwnedModel(record) { $0.lastError = reason }
    }

    /// Context pressure is an internal phase of one Agent task. The same
    /// durable task graph and tool snapshot are rehydrated on every pass; a
    /// user-visible pause is reserved for an actual compaction failure.
    func performAgentRunWithContinuity(
        prompt: String,
        projectPath: String?,
        settings: ChatRunSettings,
        context: ChatRunContext,
        runID: RunSupervisor.RunID,
        runtime: RuntimeCoordinator
    ) async throws {
        try bindRunMutationOwnership(context)
        try await performAgentRun(prompt: prompt, projectPath: projectPath,
            settings: settings, context: context, runID: runID, runtime: runtime)
    }

    func finishRun(
        runID: RunSupervisor.RunID,
        outcome: RunSupervisor.Outcome,
        context: ChatRunContext,
        runtime: RuntimeCoordinator
    ) async {
        defer {
            // The per-pass log ends with the run's own status, once it is decided.
            context.harnessDeadline?.cancel()
            context.harnessDeadline = nil
            if let harness = context.harness {
                let fallback: String
                switch outcome {
                case .completed: fallback = "completed"
                case .cancelled: fallback = "cancelled"
                case .failed: fallback = "failed"
                }
                let status = context.runRecord?.status
                let settled = status.map { ![.queued, .running, .compacting, .retryBackoff, .waitingForApproval].contains($0) } ?? false
                harness.finish(status: settled ? status?.rawValue ?? fallback : fallback)
                context.harness = nil
            }
            // Failed/paused/incomplete tasks remain resumable and keep copies.
            if context.runRecord?.status == .completed {
                try? context.agentAttachments?.removeOwnedCopies()
            }
            context.releaseFinishedRunCallbacks()
            if outcome != .completed { context.agentMemoryReview = nil }
        }
        _ = await backgroundStopTask?.value
        backgroundStopTask = nil
        var mcpCleanupFailure: String?
        if let provider = context.mcpProvider {
            context.mcpProvider = nil
            do { try await provider.finishRun() }
            catch { mcpCleanupFailure = error.localizedDescription }
        }
        // The supervisor joined the producer before calling run cleanup.
        // Join any terminal hand-offs before publishing the final state.
        _ = await TerminalBackgroundProcesses.shared.stop(runID: runID.uuid,
            taskID: context.runRecord?.id, fenceFutureLaunches: outcome != .completed).value
        guard activeHandle?.id == runID else {
            await AppLaunchSessions.shared.finishRun(runID.uuid, completed: false)
            return
        }
        let finalInspection = await runtime.engine.finishGenerationAndTakeInspection(runID: runID.uuid, cancelDiagnostics: outcome == .cancelled)
        // Producers never join diagnostics. Cleanup drains accepted lines before
        // reading or persisting terminal state; cancellation has already closed delivery.
        if outcome == .cancelled { context.diagnosticLane.cancelAndDrop() }
        await context.diagnosticLane.finishAndFlush()
        let checkpointTask = context.streamCheckpointTask
        context.streamCheckpointTask = nil
        checkpointTask?.cancel()
        await checkpointTask?.value
        _ = try? bindRunMutationOwnership(context)
        let invalidatesComputerAppGrant: Bool = {
            guard !context.startedBySchedule else { return false }
            switch context.runRecord?.runtimeState?.computerRecoveryStorage {
            case .applicationPermissionRequired?, .applicationAccessChanged?:
                return true
            default:
                return false
            }
        }()
        let pausedRead = pausedGitReadIntent.flatMap {
            $0.runID == runID ? $0.pending : nil
        }
        if pausedGitReadIntent?.runID == runID { pausedGitReadIntent = nil }

        // Only a real producer or persistence error changes the terminal result.
        let effectiveOutcome: RunSupervisor.Outcome
        if let failure = context.streamPersistenceFailure ?? ownedMutationFailure {
            effectiveOutcome = .failed(failure.localizedDescription)
        } else if let mcpCleanupFailure {
            effectiveOutcome = .failed(mcpCleanupFailure)
        } else {
            effectiveOutcome = outcome
        }
        if var state = context.runRecord?.runtimeState {
            state.goalProgress = nil
            if effectiveOutcome == .completed {
                let ordinaryAgent = context.runRecord.map {
                    ($0.kind == "agent" || $0.kind == "agent-resume") && state.councilConfiguration == nil
                } == true
                if ordinaryAgent {
                    let evidence = AgentRuntime.AgentCompletionGate.finishEvidenceState(state)
                    if !evidence.requiredArtifactPaths.isEmpty || !evidence.verificationReceipts.isEmpty {
                        // A joined, read-only observation affects the finish
                        // label only. Missing/unreadable evidence never retries
                        // generation or turns a completed producer into failure.
                        let refreshed = await Task.detached(priority: .utility) {
                            () -> ([AgentRequiredArtifactReceipt], AgentRuntime.WorkspaceVerificationObservation?) in
                            guard let binding = evidence.workspaceRootBindingStorage,
                                  evidence.workspaceRootPathStorage == binding.path,
                                  let root = try? WorkspaceRootValidator.validatedDirectory(
                                    URL(fileURLWithPath: binding.path, isDirectory: true)),
                                  AgentRuntime.WorkspaceRootBinding(validatedRoot: root) == binding
                            else { return ([], nil) }
                            let policy = WorkspacePathPolicy(rootURL: root.url)
                            guard policy.matchesValidatedRoot(root) else { return ([], nil) }
                            let artifacts = (try? AgentRequiredArtifactVerifier.capture(state: evidence, policy: policy)) ?? []
                            let observation = evidence.verificationReceipts.isEmpty ? nil
                                : WorkspaceDigestObserver.capture(policy: policy)
                            return (artifacts, observation)
                        }.value
                        state.requiredArtifactReceipts = refreshed.0
                        if !state.verificationReceipts.isEmpty {
                            state.noteWorkspaceObservation(refreshed.1 ?? .unverifiable(reason: "finish workspace unavailable"), binding: nil)
                        }
                    }
                }
                AgentRuntime.AgentCompletionGate.finish(
                    answer: context.currentMessage?.content ?? context.assistantMessage?.content ?? state.finalAnswer,
                    state: &state, includeActionClaims: ordinaryAgent)
            }
            updateOwnedModel(context.runRecord) { $0.runtimeState = state }
        }
        let isUserPause = effectiveOutcome == .cancelled
            && userPauseIntentRunID == runID
            && context.runRecord.map {
                $0.kind == "agent" || $0.kind == "agent-resume"
            } == true
        let runtimeIsShuttingDown: Bool
        switch runtime.runSupervisor.state {
        case .shuttingDown, .shutDown:
            runtimeIsShuttingDown = true
        default:
            runtimeIsShuttingDown = false
        }
        let isShutdownInterruption = effectiveOutcome == .cancelled
            && !isUserPause
            && runtimeIsShuttingDown
            && context.runRecord?.runtimeState != nil
            && context.runRecord.map {
                $0.kind == "agent" || $0.kind == "agent-resume"
            } == true
        let councilPreparationCannotResume = effectiveOutcome == .cancelled
            && context.runRecord?.runtimeState.map { state in
                CouncilExecutionPolicy.isGeneralCouncilState(state)
                    && state.councilRoleContextPreparationStorage != .frozen
            } == true
        let preparationCannotResume = councilPreparationCannotResume
        let preparationFailureMessage = "Council stopped before its exact context was frozen. Start a new Council."
        if userPauseIntentRunID == runID {
            userPauseIntentRunID = nil
        }
        if handoffPauseIntentRunID == runID { handoffPauseIntentRunID = nil }

        let terminalAt = Date()
        if let terminalMessage = context.currentMessage
            ?? context.assistantMessage {
            let duration = terminalAt.timeIntervalSince(context.startedAt)
            if duration.isFinite, duration > 0 {
                updateOwnedModel(terminalMessage) {
                    $0.totalDurationSeconds = duration
                }
            }
        }

        cancelApproval(for: runID)
        await runtime.computerUse.finish(
            runID: runID,
            thread: context.thread.runtimeDescriptor
        )
        await runtime.computerApps.finish(runID: runID)
        if invalidatesComputerAppGrant {
            // A vanished app or revoked native permission ends the RAM-only
            // grant that admitted this run. Resume must obtain a fresh grant
            // for the same frozen bundle after the app/access is restored.
            try? runtime.computerApps.revoke(for: context.thread.runtimeDescriptor)
        }
        context.computerBackend = nil
        context.computerObservation = nil
        context.computerReportObservation = nil
        context.computerEvidence = .init()
        // ChatSession owns an internal producer Task. Its stream termination
        // cancels that Task; synchronize joins its cache owner before the run
        // slot is released or model memory can be cleared.
        if let inspection = finalInspection {
            let previous = context.runRecord?.generationMetricsData
            let previousContext = context.thread.contextInspectionData
            let owner = context.thread.runtimeDescriptor.identity.threadID
            let prepared = await Task.detached(priority: .utility) {
                ContextEvidencePersistence.prepare(inspection, previousData: previous, previousContextData: previousContext, owner: owner)
            }.value
            updateOwnedModel(context.thread, operation: "save context inspection") { $0.contextInspectionData = prepared.inspection }
            if let record = context.runRecord, let data = prepared.metrics {
                updateOwnedModel(record, operation: "save generation measurements") { $0.generationMetricsData = data }
            }
        }
        if !runtime.engine.isGGUFLoaded, !runtime.engine.isExternalMLXLoaded,
           !context.thread.isTemporary, let record = context.runRecord,
           record.kind == "agent" || record.kind == "agent-resume" {
            let keepsPromptCache: Bool
            switch effectiveOutcome {
            case .cancelled:
                keepsPromptCache = !preparationCannotResume
            case .failed:
                keepsPromptCache = [.pausedResumable, .pausedForContext, .pausedByUser].contains(record.status)
            case .completed:
                keepsPromptCache = false
            }
            // Producers have joined, but invalidation below has not discarded
            // their exact checkpoint. Quit waits for this same cleanup path.
            await runtime.engine.finishAgentPromptCache(chatID: context.thread.id, taskID: record.id,
                resumable: keepsPromptCache)
        }
        var completionCard: StoredMessage?
        var retainedStoppedPass = false
        let retainsIncompletePass: Bool
        switch effectiveOutcome {
        case .cancelled:
            retainsIncompletePass = true
        case .failed:
            retainsIncompletePass = context.runRecord.map {
                [.pausedResumable, .pausedForContext, .pausedByUser].contains($0.status)
            } ?? false
        case .completed:
            retainsIncompletePass = false
        }
        if retainsIncompletePass,
           let capture = context.stoppedAgentPassCapture,
           let current = context.currentMessage ?? context.assistantMessage {
            let text = capture.snapshot
            if !text.isEmpty {
                let marker = effectiveOutcome == .cancelled
                    ? "\n\n_(stopped)_" : "\n\n_(incomplete — task paused)_"
                // Display was filtered while the full envelope was available.
                // The raw byte tail may start halfway through an argument.
                let display = capture.displaySnapshot ?? context.stoppedAgentPassDisplayText ?? ""
                let oldBytes = current.content.utf8.count
                updateOwnedModel(current) {
                    $0.content = text + marker
                    $0.stoppedAgentPassDisplayText = display + marker
                }
                context.assistantOutputBytes = max(0, context.assistantOutputBytes - oldBytes)
                    + current.content.utf8.count
                context.displayTranscriptDivergedFromModelCache = true
                retainedStoppedPass = true
            }
        }
        completeStoppedAgentPassCapture(context: context, runtime: runtime)
        if effectiveOutcome == .cancelled {
            if let record = context.runRecord {
                updateAgentRunStatus(
                    record,
                    status: preparationCannotResume
                        ? .failed
                        : (isUserPause
                            ? .pausedByUser
                            : (isShutdownInterruption
                                ? .interruptedByShutdown
                                : .cancelled)),
                    runtime: runtime
                )
                if preparationCannotResume {
                    updateOwnedModel(record) {
                        $0.lastError = preparationFailureMessage
                    }
                } else if let unknown = record.runtimeState?.computerUnknownOutcomeStorage {
                    updateOwnedModel(record) {
                        $0.lastError = AgentRuntime.InterruptedToolCallPolicy.manualReviewMessage(for: unknown)
                    }
                } else if isUserPause {
                    updateOwnedModel(record) {
                        $0.lastError = nil
                    }
                } else if isShutdownInterruption {
                    updateOwnedModel(record) {
                        $0.lastError = record.runtimeState?.councilConfiguration != nil
                            ? (record.runtimeState?.councilFlowStorage != nil ? String(localized: "Resume continues the first unfinished role.") : "The application closed before this Council completed. Resume restarts its three saved roles safely.")
                            : "LLMmini closed before this task completed. Resume continues from its saved state."
                    }
                }
                runtime.releaseAgentContinuity(runID: record.id)
            }
            runtime.invalidateSession(for: context.thread.runtimeDescriptor)
            if !retainedStoppedPass, let current = context.currentMessage,
               !current.content.hasSuffix(
                    isUserPause
                        ? "_(paused)_"
                        : (isShutdownInterruption
                            ? "_(interrupted by app shutdown)_"
                            : "_(stopped)_")
               ) {
                let remaining = max(
                    0,
                    ChatContentPolicy.maxAssistantOutputBytes
                        - context.assistantOutputBytes
                )
                let marker = preparationCannotResume
                    ? "_(\(preparationFailureMessage))_"
                    : (isUserPause
                        ? "_(paused)_"
                        : (isShutdownInterruption
                            ? "_(interrupted by app shutdown)_"
                            : "_(stopped)_"))
                let fragment = ChatContentPolicy.boundedFragment(
                    current.content.isEmpty ? marker : "\n\n\(marker)",
                    maximumBytes: remaining
                )
                updateOwnedModel(current) {
                    $0.content += fragment.value
                }
                context.assistantOutputBytes += fragment.value.utf8.count
            }
        } else if case .failed = effectiveOutcome {
            if let record = context.runRecord,
               let goal = record.runtimeState?.goalProgress?.outcome,
               goal.kind != .blocked || context.startedBySchedule {
                updateAgentRunStatus(record, status: .failed, runtime: runtime)
            }
            if let record = context.runRecord,
               record.status != .pausedResumable
                    && record.status != .pausedForContext
                    && record.status != .pausedByUser {
                updateAgentRunStatus(record, status: .failed, runtime: runtime)
                runtime.releaseAgentContinuity(runID: record.id, keepsModelForFollowUp: !context.startedBySchedule)
            }
            if case .failed(let message) = effectiveOutcome {
                updateOwnedModel(context.runRecord) {
                    $0.lastError = ChatContentPolicy.boundedFragment(
                        message,
                        maximumBytes: ChatContentPolicy.maxErrorBytes
                    ).value
                }
            }
            runtime.invalidateSession(for: context.thread.runtimeDescriptor)
        } else {
            if let record = context.runRecord {
                let missing = record.runtimeState?.unconfirmedAtFinishStorage ?? []
                if (record.kind == "agent" || record.kind == "agent-resume"),
                   record.runtimeState?.councilConfiguration == nil {
                    let runIdentifier = runID.uuid.uuidString.lowercased()
                    let changedFiles = Set(context.thread.fileCheckpoints
                        .filter { $0.runIdentifier == runIdentifier }
                        .map(\.relativePath))
                    completionCard = appendToolCard(
                        name: "agent_completed",
                        summary: missing.isEmpty
                            ? (changedFiles.isEmpty ? "Task finished" : "\(changedFiles.count) files changed")
                            : "unconfirmed:" + missing.joined(separator: ","),
                        result: missing.isEmpty ? "The Agent finished its response."
                            : AgentRuntime.AgentCompletionGate.unconfirmedMessage(missing),
                        thread: context.thread,
                        runIdentifier: runID.uuid
                    )
                }
                updateAgentRunStatus(record, status: missing.isEmpty ? .completed : .incomplete, runtime: runtime)
                updateOwnedModel(record) { $0.lastError = nil }
                runtime.releaseAgentContinuity(runID: record.id, keepsModelForFollowUp: !context.startedBySchedule)
            }
        }

        if var agentState = context.runRecord?.runtimeState {
            agentState.pendingGitReadApprovalStorage = nil
            switch effectiveOutcome {
            case .completed:
                break // Already assessed once, before publishing the finish line.
            case .cancelled:
                if preparationCannotResume {
                    let summary = preparationFailureMessage
                    agentState.finalAnswer = nil
                    agentState.stopReason = .failure
                    agentState.errors.append(.init(
                        step: agentState.currentStep,
                        message: summary,
                        occurredAt: .now
                    ))
                    agentState.transition(
                        to: .failed,
                        summary: summary,
                        stopReason: .toolFailure
                    )
                } else if isUserPause {
                    // Preserve the active phase, task board, receipts, and any
                    // in-flight side-effect evidence for the existing resume
                    // gate. A diagnostic is additive and non-terminal.
                    agentState.finalAnswer = nil
                    agentState.noteDiagnostic("Paused by user after active work joined")
                    if let pausedRead {
                        do {
                            _ = try pausedRead.validatedCall(in: agentState)
                            agentState.pendingGitReadApprovalStorage = pausedRead
                            agentState.noteDiagnostic("Saved exact paused Git read for fresh approval on Resume")
                        } catch {
                            agentState.stopReason = .failure
                            agentState.transition(to: .failed, summary: error.localizedDescription, stopReason: .toolFailure)
                            if let record = context.runRecord {
                                updateAgentRunStatus(record, status: .failed, runtime: runtime)
                                updateOwnedModel(record) {
                                    $0.lastError = error.localizedDescription
                                }
                            }
                        }
                    }
                } else if isShutdownInterruption {
                    // Graceful app shutdown uses cancellation as transport.
                    // Keep the frozen Council configuration and partial
                    // durable evidence resumable instead of misclassifying it
                    // as an explicit user Stop.
                    agentState.finalAnswer = nil
                    agentState.stopReason = nil
                    agentState.noteDiagnostic(
                        "Interrupted by application shutdown after active work joined"
                    )
                    agentState.transition(
                        to: .recovering,
                        summary: "Interrupted by application shutdown"
                    )
                } else {
                    agentState.stopReason = .userCancelled
                    agentState.transition(
                        to: .cancelled,
                        summary: "Stopped by user",
                        stopReason: .cancelled
                    )
                }
            case .failed(let message):
                let isPausedForRecovery = context.runRecord?.status == .pausedResumable
                        || context.runRecord?.status == .pausedForContext
                        || context.runRecord?.status == .pausedByUser
                if !isPausedForRecovery {
                    agentState.errors.append(
                        .init(
                            step: agentState.currentStep,
                            message: message,
                            occurredAt: .now
                        )
                    )
                    if agentState.stopReason != .maximumSteps,
                       agentState.stopReason != .unverifiedCompletion {
                        agentState.stopReason = .failure
                        agentState.transition(
                            to: .failed,
                            summary: message,
                            stopReason: .toolFailure
                        )
                    }
                }
            }
            updateOwnedModel(context.runRecord) {
                $0.runtimeState = agentState
            }
        }

        let progressReason: String
        switch effectiveOutcome {
        case .completed: progressReason = "Finished"
        case .cancelled: progressReason = isUserPause ? "Paused by user" : "Cancelled"
        case .failed(let message): progressReason = "Failed: \(message)"
        }
        checkpointProjectProgress(context.runRecord?.runtimeState, thread: context.thread, reason: progressReason)
        await projectProgressSession?.writer.flush()
        if projectProgressSession?.runID == runID { projectProgressSession?.state = nil }

        var finalModels: [any PersistentModel] = [context.thread]
        if let message = context.currentMessage ?? context.assistantMessage { finalModels.append(message) }
        if let record = context.runRecord { finalModels.append(record) }
        let finalPersistenceFailure = savePersistedContext(failing: "save finished agent run") {
            try mutateOwnedModels(finalModels, operation: "save finished agent run") {
                try requireModelContext(context.thread.modelContext, operation: "save finished agent run")
            }
        }
        if finalPersistenceFailure == nil, effectiveOutcome == .completed,
           let completedMessage = context.currentMessage ?? context.assistantMessage {
            // A continuation may have been inserted during streaming. Bind
            // its owner reference only after the final save made its ID stable.
            observeAutomaticUnload(
                for: completedMessage, startedAt: context.startedAt,
                completedAt: terminalAt, runtime: runtime
            )
        }
        if let failure = finalPersistenceFailure,
           let record = context.runRecord {
            let message = ChatContentPolicy.boundedFragment(
                failure.localizedDescription,
                maximumBytes: ChatContentPolicy.maxErrorBytes
            ).value
            updateAgentRunStatus(record, status: .failed, runtime: runtime)
            updateOwnedModel(record) {
                $0.lastError = message
            }
            if var state = record.runtimeState {
                if var progress = state.goalProgress {
                    progress.invalidateAchievement(reason: message, at: .now)
                    state.goalProgress = progress
                }
                state.finalAnswer = nil
                state.pendingGitReadApprovalStorage = nil
                state.stopReason = .failure
                state.errors.append(.init(
                    step: state.currentStep,
                    message: message,
                    occurredAt: .now
                ))
                state.transition(
                    to: .failed,
                    summary: isUserPause
                        ? "Paused approval could not be saved durably"
                        : "Completion could not be saved durably",
                    stopReason: .toolFailure
                )
                updateOwnedModel(record) {
                    $0.runtimeState = state
                }
            }
            if let card = completionCard {
                updateOwnedModel(card) {
                    $0.toolName = "agent_failed"
                    $0.toolSummary = "Completion not saved"
                    $0.toolOutcomeKindStorage = AgentRuntime.ToolOutcomeKind.unknown.rawValue
                    $0.content = message
                }
            }
            if let finalMessage = context.currentMessage ?? context.assistantMessage {
                let fragment = ChatContentPolicy.boundedFragment(
                    finalMessage.content.isEmpty ? message : "\n\n_(\(message))_",
                    maximumBytes: max(0, ChatContentPolicy.maxAssistantOutputBytes - finalMessage.content.utf8.count)
                )
                updateOwnedModel(finalMessage) {
                    $0.content += fragment.value
                }
                context.assistantOutputBytes = finalMessage.content.utf8.count
            }
            automaticUnloadObservation?.cancel()
            automaticUnloadObservation = nil
            // Keep the UI failed regardless; this retry only makes the
            // OUTCOME_UNKNOWN downgrade durable when the first save failure
            // was transient.
            _ = saveRequiredModelContext(
                context.thread.modelContext,
                failing: "save OUTCOME_UNKNOWN final state"
            )
            runtime.invalidateSession(for: context.thread.runtimeDescriptor)
            runtime.releaseAgentContinuity(runID: record.id)
        }
        await AppLaunchSessions.shared.finishRun(runID.uuid,
            completed: AppLaunchSessions.keepsRetainedPrograms(outcome: effectiveOutcome,
                status: context.runRecord?.status, saved: finalPersistenceFailure == nil))
        _ = await backgroundStopTask?.value
        if effectiveOutcome != .completed || finalPersistenceFailure != nil || backgroundStopTask != nil {
            _ = await TerminalBackgroundProcesses.shared.sweepWhenIdleAndWait(excludingRunID: runID.uuid)
        }
        backgroundStopTask = nil
        autoApprovals.reset()
    }

    func completeRun(runID: RunSupervisor.RunID) {
        guard activeHandle?.id == runID else { return }
        activeHandle = nil
        activeRunUsesStructuredRuntime = false
        activeThreadReference = nil
        activeRunReference = nil
        runtimeMutationOwners.removeAll()
        activeRunStartedAt = nil
        isGenerating = false
        runActivity = nil
    }

    /// The owner distinguishes answer-ready time from the complete local-model
    /// lifecycle ending at the real automatic unload. Observe that bounded
    /// two-minute tail without extending the unload deadline or inventing a
    /// completion when another run cancels it.
    private func observeAutomaticUnload(
        for message: StoredMessage,
        startedAt: Date,
        completedAt: Date,
        runtime: RuntimeCoordinator
    ) {
        guard let thread = message.thread,
              let reference = try? persistence.reference(to: thread, operation: "observe completed message") else { return }
        let destination = ChatMessageReference(thread: reference, id: message.persistentModelID)
        automaticUnloadObservation = Task { @MainActor [weak self, destination, weak runtime] in
            let deadline = completedAt.addingTimeInterval(
                RuntimeCoordinator.modelIdleUnloadInterval + 10
            )
            while !Task.isCancelled, Date() <= deadline {
                guard let runtime else { return }
                // Install observation before checking the value. A completed
                // run needs no store fetch or periodic timer while the model
                // remains loaded; unload, wake and cancellation are events.
                let wakeup = RuntimeMonitorWakeup { _ = runtime.lastAutomaticUnloadAt }
                if let unloadedAt = runtime.lastAutomaticUnloadAt,
                   unloadedAt >= completedAt {
                    guard let message = try? destination.resolve() else { return }
                    let duration = unloadedAt.timeIntervalSince(startedAt)
                    if duration.isFinite, duration > 0 {
                        self?.savePersistedContext(failing: "save lifecycle duration") {
                            try destination.thread.session.update(message) { $0.fullLifecycleDurationSeconds = duration }
                            try destination.thread.session.save(operation: "save lifecycle duration")
                        }
                    }
                    return
                }
                await wakeup.wait(until: deadline, tolerance: 1)
            }
        }
    }

    nonisolated static func activityToolName(_ name: String) -> String {
        if let tool = MCPToolLabels.shared.tool(name) { return tool.label }
        switch name {
        case "list_files": return "folder listing"
        case "read_file", "read_files", "read_skill": return "file read"
        case "search_code": return "code search"
        case "write_file": return "file write"
        case "patch", "edit_file": return "file edit"
        case "replace_file_lines": return "file edit"
        case "git_repository_info": return "Git repository inspection"
        case "git_status": return "Git status"
        case "git_diff": return "Git diff"
        case "git_add": return "Git stage"
        case "git_commit": return "Git commit"
        case "git_restore": return "Git restore"
        case "run_project_command": return "project command"
        case TerminalToolbox.toolName: return "terminal command"
        case AppLaunchObservationPolicy.toolName: return "app launch"
        default: return name.replacingOccurrences(of: "_", with: " ")
        }
    }

    static func friendlyError(_ error: Error, usedTools: Bool, state: AgentRuntime.AgentState? = nil) -> String {
        if error is AgentRepetitionPause {
            return "\n\n" + error.localizedDescription
        }
        if case .computerRecoveryRequired(let reason) = error as? ToolExecutionError {
            return "\n\n\(reason.message)"
        }
        if case .computerOutcomeUnknown(let detail) = error as? ToolExecutionError {
            return "\n\n\(detail)"
        }
        if let toolError = error as? ToolExecutionError,
           case .requiredCouncilReviewFailed = toolError {
            if state?.councilFlowStorage != nil {
                return "\n\n" + String(localized: "Council paused") + ". " + String(localized: "Resume continues the first unfinished role.")
            }
            return """


                **Council paused before Chair completed**

                Use **Resume Council** to restart the safe read-only review from Expert, then continue through Critic and Chair.
                """
        }
        if usedTools,
           case .callLimitReached = error as? ToolExecutionError {
            if let state, let explanation = AgentActionBudgetPolicy.segmentStopExplanation(state) {
                return "\n\n" + explanation
            }
            return "\n\n" + String(localized: "The task's action limit was reached. This saved task cannot receive another action segment; its progress and limits remain saved.")
        }
        if usedTools,
           case .contextMemoryShortage(_, let needed, let available) = error as? ChatContentLimitError {
            let title = String(localized: "Agent paused — not enough memory")
            let shortage = AgentRuntime.ContextMemoryShortage(neededBytes: needed, availableBytes: available)
            return "\n\n**\(title)**\n\n\(shortage.detail)"
        }
        if usedTools, let memoryPause = error as? AgentMemoryRetryPause {
            return "\n\n**Agent paused — memory allocation failed**\n\n" + memoryPause.localizedDescription
        }
        if usedTools, isContextLimitError(error) {
            return """


                **Agent paused — context limit reached**

                Use **Compact & Continue** below to preserve the task state, compact older context, and resume.
                """
        }
        let text = ChatContentPolicy.boundedFragment(
            error.localizedDescription,
            maximumBytes: ChatContentPolicy.maxErrorBytes
        ).value
        return "\n\n⚠️ " + String(localized: "Error: \(text)")
    }

    static func isContextLimitError(_ error: Error) -> Bool {
        if error is AgentMemoryRetryPause { return true }
        // A GGUF prompt that outgrew the window is the same condition: compact
        // and continue instead of failing the task.
        if case .promptTooLong? = error as? GGUFRuntimeError { return true }
        guard let error = error as? ChatContentLimitError else { return false }
        switch error {
        case .contextWindowExceeded, .modelPrefillSafetyLimitExceeded,
             .agentEffectiveBudgetExceeded, .contextMemoryShortage:
            return true
        default:
            return false
        }
    }
}
