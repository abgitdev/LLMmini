import Foundation
import Observation
import MLXLMCommon
import CryptoKit
import SwiftData
import CoreImage

extension ChatController {
    func prepareQueuedAttachmentInput(_ turn: QueuedTurn, thread: ChatThread, runtime: RuntimeCoordinator,
                                      isCurrent: @escaping @MainActor () -> Bool) async throws -> AttachmentAdmissionReceipt? {
        let images = turn.imagePaths, videos = turn.videoPaths, documents = turn.documentPaths
        let encodedReceipt = turn.attachmentReceiptData
        let current: @MainActor () -> Bool = {
            !turn.isDeleted && turn.thread === thread && turn.admittedRunID == nil && isCurrent()
                && turn.imagePaths == images && turn.videoPaths == videos && turn.documentPaths == documents
                && turn.attachmentReceiptData == encodedReceipt
        }
        guard current() else { throw CancellationError() }
        let existing = try turn.attachmentReceiptData.map(PreparedAttachmentInput.decode)
        let result = try await prepareAttachmentInput(images: images.map { URL(fileURLWithPath: $0) },
            videos: videos.map { URL(fileURLWithPath: $0) }, documents: documents.map { URL(fileURLWithPath: $0) },
            thread: thread, runtime: runtime, existing: existing, isCurrent: current)
        guard current() else { throw CancellationError() }
        return result
    }

    @discardableResult
    func enqueue(
        prompt: String,
        images: [URL],
        videos: [URL],
        docs: [URL],
        scheduledFor: Date?,
        disposition: QueuedTurnDisposition,
        thread: ChatThread,
        runtime: RuntimeCoordinator,
        reviewedTaskContract: AgentTaskContract? = nil,
        attachmentReceipt: AttachmentAdmissionReceipt? = nil
    ) -> Bool {
        guard !admissionSuspended, attachmentReceipt?.permits(controller: self, thread: thread, runtime: runtime) ?? true else { return false }
        if disposition == .steerCurrentRun {
            return enqueueSteering(prompt: prompt, images: images, videos: videos, docs: docs,
                scheduledFor: scheduledFor, thread: thread, runtime: runtime)
        }
        if thread.agentMode, runtime.engine.isExternalMLXLoaded {
            agentPersistenceWarning = ExternalAgentProtocol.foregroundOnly
            return false
        }
        guard thread.comparisonEnabledStorage != true else { return false }
        guard modelRouting?.authorize(thread, runtime, nil, nil,
            !images.isEmpty || !videos.isEmpty || !docs.isEmpty) ?? true else { return false }
        let trimmed = prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        let councilHasAttachments = thread.councilEnabled
            && (!images.isEmpty || !videos.isEmpty || !docs.isEmpty)
        let councilQuestionIsValid = !thread.councilEnabled
            || !trimmed.isEmpty && trimmed.utf8.count <= ChatContentPolicy.maxUserPromptBytes
        guard runtime.engine.isModelLoaded,
              let loadedModel = runtime.engine.loadedModel,
              ModelCapabilityAdmissionPolicy.failure(
                capabilities: loadedModel.capabilities,
                requiresTools: thread.agentMode,
                requiresComputer: runtime.computerApps.access(for: thread.runtimeDescriptor) != nil
                    || runtime.computerUse.target(for: thread.runtimeDescriptor) != nil,
                computerRequiresVision: runtime.computerApps.access(for: thread.runtimeDescriptor)?.observationMode == .visual
                    || runtime.computerUse.target(for: thread.runtimeDescriptor) != nil,
                hasImages: !images.isEmpty,
                hasVideos: !videos.isEmpty
              ) == nil,
              !trimmed.isEmpty,
              !councilHasAttachments,
              councilQuestionIsValid,
              ChatContentPolicy.isWithin(
                trimmed,
                maximumBytes: ChatContentPolicy.maxUserPromptBytes
              ),
              (attachmentReceipt?.matches(images: images, videos: videos, documents: docs) ?? (AttachmentPolicy.fileValidationError(
                images: images,
                videos: videos,
                documents: docs
              ) == nil)),
              let modelContext = thread.modelContext
        else { return false }

        let session: ChatPersistenceSession
        do { session = try persistenceSession(modelContext, operation: "enqueue chat turn") }
        catch {
            _ = savePersistedContext(failing: "enqueue chat turn") { throw error }
            return false
        }
        // A queued image belongs to its chat like a sent one: the turn waits
        // with the chat's own copy, whatever happens to the file it came from.
        let kept: ChatImageStore.Kept
        do { kept = try ChatImageStore.shared.keep(images, accepted: attachmentReceipt?.input, chatID: thread.id) }
        catch { agentPersistenceWarning = error.localizedDescription; return false }
        let turn = QueuedTurn(
            prompt: trimmed,
            imagePaths: kept.images.map(\.path),
            videoPaths: videos.map(\.path),
            documentPaths: docs.map(\.path),
            scheduledFor: scheduledFor,
            disposition: disposition
        )
        do { turn.attachmentReceiptData = try kept.input?.encoded() }
        catch { return false }
        if let reviewedTaskContract {
            do { turn.reviewedTaskContractData = try JSONEncoder().encode(reviewedTaskContract) }
            catch { return false }
        }
        if let modelRouting {
            do {
                let choice = try modelRouting.queueChoice(thread)
                turn.modelChoiceRevision = choice?.revision
                turn.modelIdentifier = choice?.modelIdentifier
            } catch { return false }
        }
        let failure = savePersistedContext(failing: "enqueue chat turn") {
            try session.insert(turn)
            try session.mutate([thread, turn]) { turn.thread = thread }
            try session.save(operation: "enqueue chat turn")
        }
        if failure != nil {
            _ = savePersistedContext(failing: "discard unqueued turn") { try session.delete(turn) }
            return false
        }
        // The saved turn reads the chat's own copies; a pasted image's file can go.
        kept.releaseImportedSources()
        observeConversationCacheActivity(for: thread, engine: runtime.engine)
        if disposition == .interruptAndApply {
            _ = stop(using: runtime)
        }
        return true
    }

    nonisolated static func steeringInstruction(_ texts: [String]) -> String {
        texts.map {
            "The user sent this message while you were working:\n" + $0
                + "\nIf it asks something, answer briefly in plain text first. If it changes the task, adjust the remaining work. Then continue the task. Retain completed work and receipts. The workspace boundary and permission grants remain unchanged."
        }.joined(separator: "\n\n")
    }

    func commitSteeringDelivery(_ proposed: AgentRuntime.AgentState, turns: [QueuedTurn],
                                in thread: ChatThread, record: AgentRunRecord) throws {
        let session = try persistenceSession(thread.modelContext, operation: "deliver run message")
        let previousState = record.runtimeState
        let admissions = turns.map { ($0, $0.admittedRunID) }
        var inserted: [StoredMessage] = []
        do {
            for turn in turns {
                guard turn.admittedRunID == nil, turn.steeringRunID == proposed.id else {
                    throw AgentRuntime.ToolError.policyRejected("This message was already delivered or belongs to another task.")
                }
                let timestamp = max(Date.now, (thread.messages.map(\.timestamp).max() ?? .distantPast).addingTimeInterval(0.001))
                let message = StoredMessage(role: "user", content: turn.prompt, timestamp: timestamp)
                try session.insert(message); inserted.append(message)
                try session.mutate([thread, turn, message]) {
                    message.thread = thread; turn.admittedRunID = proposed.id
                    message.turnModeStorage = proposed.councilConfiguration != nil ? "council"
                        : proposed.toolCapabilityManifestStorage?.computerApp != nil ? "computer" : "agent"
                    message.deliveredAfterStepStorage = proposed.steeringCorrectionsStorage?
                        .first(where: { $0.id == turn.id })?.appliedAfterStep
                }
            }
            var durable = previousState ?? proposed
            durable.steeringCorrectionsStorage = proposed.steeringCorrectionsStorage
            durable.updatedAt = proposed.updatedAt
            durable.publicationRevisionStorage = max(durable.publicationRevisionStorage ?? 0, proposed.publicationRevisionStorage ?? 0)
            try session.update(record) { $0.runtimeState = durable }
            try session.save(operation: "deliver run message")
        } catch {
            // No model input is published until this save succeeds. Restore
            // only this delivery, preserving sibling chats and existing work.
            for (turn, admitted) in admissions { try? session.update(turn) { $0.admittedRunID = admitted } }
            for message in inserted {
                try? session.mutate([thread, message]) { message.thread = nil; thread.messages.removeAll { $0 === message } }
                try? session.delete(message)
            }
            try? session.update(record) { $0.runtimeState = previousState }
            throw error
        }
    }

    func presentationSteeringRun(in thread: ChatThread) -> AgentRunRecord? {
        guard presentationIsGenerating(thread: thread), activeRunUsesStructuredRuntime, !thread.councilEnabled else { return nil }
        return steerableRun(in: thread)
    }

    func steeringRun(in thread: ChatThread) -> AgentRunRecord? {
        guard isGenerating(thread: thread), activeRunUsesStructuredRuntime, !thread.councilEnabled else { return nil }
        return steerableRun(in: thread)
    }

    private func steerableRun(in thread: ChatThread) -> AgentRunRecord? {
        thread.runRecords.filter {
            ($0.kind == "agent" || $0.kind == "agent-resume")
                && [.running, .waitingForApproval, .recovering].contains($0.status)
                && $0.runtimeState?.toolCapabilityManifestStorage?.computerApp == nil
                && $0.runtimeState?.toolCapabilityManifestStorage?.computerTarget == nil
        }.max { $0.createdAt < $1.createdAt }
    }

    private func enqueueSteering(prompt: String, images: [URL], videos: [URL], docs: [URL],
        scheduledFor: Date?, thread: ChatThread, runtime: RuntimeCoordinator) -> Bool {
        let text = prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let record = steeringRun(in: thread), let state = record.runtimeState,
              runtime.computerApps.access(for: thread.runtimeDescriptor) == nil,
              runtime.computerUse.target(for: thread.runtimeDescriptor) == nil,
              images.isEmpty, videos.isEmpty, docs.isEmpty, scheduledFor == nil,
              !text.isEmpty, !text.contains("\0"), text.utf8.count <= 4096,
              AgentRuntime.InterruptedToolCallPolicy.firstUnknownSideEffect(in: state) == nil,
              Set((state.steeringCorrectionsStorage ?? []).map(\.id))
                .union(thread.queuedTurns.filter { $0.steeringRunID == record.id }.map(\.id)).count < 16,
              let context = thread.modelContext else {
            agentPersistenceWarning = String(localized: "Correction unavailable. Use text only (up to 4096 bytes) in an active project Agent task; Computer and Council are excluded. Maximum 16 corrections per task.")
            return false
        }
        let turn = QueuedTurn(prompt: text, disposition: .steerCurrentRun)
        turn.steeringRunID = record.id
        let failure = savePersistedContext(failing: "receive task correction") {
            let session = try persistenceSession(context, operation: "receive task correction")
            try session.insert(turn)
            try session.mutate([turn, thread]) { turn.thread = thread }
            try session.save(operation: "receive task correction")
        }
        if failure != nil {
            _ = savePersistedContext(failing: "discard unsaved correction") {
                try persistenceSession(context, operation: "discard unsaved correction").delete(turn)
            }
            return false
        }
        return true
    }

    func removeQueuedTurn(_ turn: QueuedTurn) {
        guard let modelContext = turn.modelContext else { return }
        savePersistedContext(failing: "remove queued turn") {
            try persistenceSession(modelContext, operation: "remove queued turn").removeQueuedTurn(turn)
        }
    }

    /// Complete durable removal before handing input back to the draft. A failed
    /// save leaves both the queue and the existing draft available for retry.
    @discardableResult
    func editQueuedTurn(_ turn: QueuedTurn, into draft: ComposerDraft) -> Bool {
        guard let context = turn.modelContext, !turn.isDeleted,
              turn.admittedRunID == nil else { return false }
        // A request a schedule queued goes back as what the user wrote, not
        // as the request the scheduler wrote around it.
        let prompt = (try? ScheduledRequestPolicy.occurrence(for: turn))?.task?.instructions ?? turn.prompt
        let images = turn.imagePaths.map { URL(fileURLWithPath: $0) }
        let videos = turn.videoPaths.map { URL(fileURLWithPath: $0) }
        let documents = turn.documentPaths.map { URL(fileURLWithPath: $0) }
        let failure = savePersistedContext(failing: "edit queued turn") {
            try persistenceSession(context, operation: "edit queued turn").removeQueuedTurn(turn)
        }
        guard failure == nil else { return false }
        draft.text = draft.text.isEmpty ? prompt : prompt + "\n\n" + draft.text
        // Preserve attachments; normal submission checks still validate every file.
        draft.images = images + draft.images.filter { !images.contains($0) }
        draft.videos = videos + draft.videos.filter { !videos.contains($0) }
        draft.documents = documents + draft.documents.filter { !documents.contains($0) }
        return true
    }

    func isGenerating(thread: ChatThread) -> Bool {
        isGenerating && activeThread === thread
    }

    /// Starts at most one due follow-up. Its durable claim is saved atomically
    /// with admission; a failed start leaves the queue available for retry.
    private func nextEligibleQueuedTurn(in thread: ChatThread, runtime: RuntimeCoordinator,
                                        now: Date, expectedTurnID: UUID?) -> QueuedTurn? {
        guard !admissionSuspended, !isGenerating, !thread.isDeleted,
              runtime.engine.isModelLoaded else { return nil }
        return thread.sortedQueuedTurns.first { candidate in
            guard expectedTurnID == nil || candidate.id == expectedTurnID else { return false }
            if modelRouting == nil,
               candidate.modelChoiceRevision != nil || candidate.modelIdentifier != nil { return false }
            guard (candidate.scheduledFor ?? .distantPast) <= now else { return false }
            return modelRouting?.authorize(thread, runtime, candidate, nil,
                !candidate.imagePaths.isEmpty || !candidate.videoPaths.isEmpty
                    || !candidate.documentPaths.isEmpty) ?? true
        }
    }

    /// Check queue eligibility before any filesystem/privacy work. Send repeats
    /// admission after the await and consumes this attempt's fresh access check.
    @discardableResult
    func processNextQueuedTurnWithProjectAccess(in thread: ChatThread, runtime: RuntimeCoordinator,
                                               now: Date = .now, expectedTurnID: UUID? = nil,
                                               isCurrent: @escaping () -> Bool = { true }) async -> Bool {
        guard !Task.isCancelled, !admissionSuspended, scheduledQueueDrainCount == 0, scheduledQueueProjectOwner == nil,
              !runtime.runtimeOperationActive, !runtime.runSupervisor.hasActiveRun,
              runtime.runSupervisor.state == .idle, isCurrent() else { return false }
        guard let turn = nextEligibleQueuedTurn(in: thread, runtime: runtime, now: now, expectedTurnID: expectedTurnID) else { return false }
        let identity = thread.runtimeDescriptor.identity, request = UUID()
        scheduledQueueRequests[identity] = request
        beginRunControlPreparation(thread: thread, runtime: runtime, request: request, kind: .queue)
        pendingScheduledQueuePreparations += 1
        defer {
            finishRunControlPreparation(thread: thread, request: request)
            if scheduledQueueProjectOwner == request {
                projectFolderAccess.discardPreparedAdmission()
                scheduledQueueProjectOwner = nil
            }
            if scheduledQueueRequests[identity] == request { scheduledQueueRequests[identity] = nil }
            finishScheduledQueuePreparation()
        }
        let routingRevision = modelRoutingRevision
        let route = ScheduledPreparationBinding { try modelRouting?.routeStamp(thread) }
        let selectedModel = ScheduledPreparationBinding { try modelRouting?.selectedModel(thread) }
        let current: @MainActor () -> Bool = {
            self.modelRoutingRevision == routingRevision
                && ScheduledPreparationBinding { try self.modelRouting?.routeStamp(thread) } == route
                && ScheduledPreparationBinding { try self.modelRouting?.selectedModel(thread) } == selectedModel
                && !Task.isCancelled && !self.admissionSuspended && isCurrent()
                && self.scheduledQueueRequests[identity] == request
                && self.nextEligibleQueuedTurn(in: thread, runtime: runtime, now: now, expectedTurnID: turn.id) === turn
                && !runtime.runtimeOperationActive && !runtime.runSupervisor.hasActiveRun
                && runtime.runSupervisor.state == .idle
        }
        let prepared: ScheduledRequestPolicy.PreparedQueueExecution
        let scheduled: ScheduledRequestPolicy.Execution?
        do {
            prepared = try await ScheduledRequestPolicy.prepareQueueExecution(turn, runtime: runtime,
                preparation: scheduledQueueIdentityPreparation, persistence: persistence, query: scheduledQueueIdentityQuery, isCurrent: current)
            guard current() else { return false }
            scheduled = try prepared.resolve(turn, runtime: runtime)
        } catch {
            guard current(), !(error is CancellationError) else { return false }
            agentPersistenceWarning = error.localizedDescription; return false
        }
        if (scheduled != nil && runtime.engine.loadedModel?.externalEngine != nil)
            || (thread.agentMode && runtime.engine.isExternalMLXLoaded) {
            agentPersistenceWarning = ExternalAgentProtocol.foregroundOnly; return false
        }
        // Identity attempts may supersede one another, but privacy preparation
        // has one owner so an old defer cannot discard a newer folder grant.
        guard scheduledQueueProjectOwner == nil else { return false }
        scheduledQueueProjectOwner = request
        if scheduled.map({ $0.mode.usesProjectFolder }) ?? true {
            guard await prepareProjectFolder(in: thread, forAdmission: true) else { return false }
        }
        guard current() else { return false }
        let receipt: AttachmentAdmissionReceipt?
        do {
            receipt = try await prepareQueuedAttachmentInput(turn, thread: thread, runtime: runtime, isCurrent: current)
        } catch {
            if current(), !(error is CancellationError) { agentPersistenceWarning = error.localizedDescription }
            return false
        }
        guard current() else { return false }
        return processNextQueuedTurn(in: thread, runtime: runtime, now: now, expectedTurnID: turn.id,
                                     preparedScheduledExecution: prepared, attachmentReceipt: receipt)
    }

    @discardableResult
    func processNextQueuedTurn(
        in thread: ChatThread,
        runtime: RuntimeCoordinator,
        now: Date = .now,
        expectedTurnID: UUID? = nil,
        preparedScheduledExecution: ScheduledRequestPolicy.PreparedQueueExecution? = nil,
        attachmentReceipt: AttachmentAdmissionReceipt? = nil
    ) -> Bool {
        guard let turn = nextEligibleQueuedTurn(in: thread, runtime: runtime, now: now, expectedTurnID: expectedTurnID)
        else { return false }

        // Finishing any foreground turn checks this queue. An empty or not-yet-
        // due queue is a no-op, not an unsupported recovery request.
        if thread.agentMode, runtime.engine.isExternalMLXLoaded {
            agentPersistenceWarning = ExternalAgentProtocol.foregroundOnly
            return false
        }

        let reviewed: AgentTaskContract?
        let acceptedAttachments: AttachmentAdmissionReceipt?
        do {
            acceptedAttachments = try attachmentReceipt ?? turn.attachmentReceiptData.map {
                let input = try PreparedAttachmentInput.decode($0)
                return AttachmentAdmissionReceipt(input: input, controller: ObjectIdentifier(self), thread: ObjectIdentifier(thread),
                    runtime: ObjectIdentifier(runtime), isCurrent: { !turn.isDeleted && turn.thread === thread && turn.admittedRunID == nil })
            }
            try ScheduledRequestPolicy.validateReviewedContract(turn)
            if let preparedScheduledExecution {
                _ = try preparedScheduledExecution.resolve(turn, runtime: runtime)
            } else {
                try ScheduledRequestPolicy.validateAccess(turn, runtime: runtime)
            }
            reviewed = try turn.reviewedTaskContractData.map { try JSONDecoder().decode(AgentTaskContract.self, from: $0) }
        }
        catch {
            agentPersistenceWarning = error.localizedDescription
            return false
        }
        let started = send(
            prompt: turn.prompt,
            images: turn.imagePaths.map { URL(fileURLWithPath: $0) },
            videos: turn.videoPaths.map { URL(fileURLWithPath: $0) },
            docs: turn.documentPaths.map { URL(fileURLWithPath: $0) },
            thread: thread,
            runtime: runtime,
            consumingQueuedTurn: turn,
            reviewedTaskContract: reviewed,
            preparedScheduledExecution: preparedScheduledExecution,
            attachmentReceipt: acceptedAttachments
        )
        // Keep the claim as a tombstone. Relaunch and later scheduler ticks
        // exclude it even if a later transcript/finalization save fails.
        return started
    }

    func monitorQueuedTurns(
        threads: @escaping @MainActor () -> [ChatThread],
        availableModels: @escaping @MainActor () -> [DiscoveredModel] = { [] },
        runtime: RuntimeCoordinator
    ) async {
        var continuityRunIDs: Set<UUID> = []
        while !Task.isCancelled {
            var current: [ChatThread] = []
            var models: [DiscoveredModel] = []
            let wakeup = RuntimeMonitorWakeup {
                current = threads()
                models = availableModels()
                _ = self.isGenerating
                _ = self.admissionSuspended
                _ = runtime.engine.phase
                _ = runtime.engine.loadedModel
                _ = runtime.runtimeOperationActive
                _ = runtime.runSupervisor.state
                for thread in current {
                    for turn in thread.queuedTurns {
                        _ = turn.scheduledFor; _ = turn.admittedRunID; _ = turn.isDeleted
                    }
                    for record in thread.runRecords {
                        _ = record.status; _ = record.nextRetryAt; _ = record.updatedAt
                        _ = record.attemptNumber; _ = record.maximumAttempts
                        _ = record.modelIdentifier; _ = record.modelSourcePath
                    }
                }
            }
            let failedSave = await processQueuedTurnMonitorTick(
                threads: current, availableModels: models, runtime: runtime,
                previousContinuityRunIDs: &continuityRunIDs)
            if failedSave {
                // Restoring an unsuccessful attempt also wakes Observation.
                // Retry at the existing work interval, never in a tight loop.
                try? await Task.sleep(for: .seconds(1))
            }
            let queued = current.contains { !$0.sortedQueuedTurns.isEmpty }
            let recoveryDeadline = current.flatMap(\.runRecords).filter { record in
                guard let thread = record.thread,
                      shouldAutomaticallyResumeAfterModelUnload(record, now: .distantFuture),
                      canAttemptAutomaticModelResume(record, runtime: runtime, availableModels: models) else { return false }
                return modelRouting?.prepareResume(thread, runtime, record) ?? true
            }.map { max($0.nextRetryAt ?? .distantPast, Date().addingTimeInterval(1)) }.min()
            let deadline = queued ? min(Date().addingTimeInterval(1), recoveryDeadline ?? .distantFuture) : recoveryDeadline
            await wakeup.wait(until: deadline, tolerance: 0.2)
        }
    }

    /// One scheduler poll, also exercised directly by deterministic tests.
    /// The monitor owns only its reconciled registrations, not saved tasks.
    @discardableResult
    func processQueuedTurnMonitorTick(
        threads currentThreads: [ChatThread],
        availableModels models: [DiscoveredModel],
        runtime: RuntimeCoordinator,
        previousContinuityRunIDs: inout Set<UUID>
    ) async -> Bool {
        // Live controller transitions own their exact continuity lease. A
        // focus/library change must not release it in the middle of a run.
        guard !admissionSuspended, !isGenerating else { return false }
        var failedSave = false
        let records = currentThreads.flatMap { thread in
            thread.runRecords.filter { $0.thread === thread }
        }
        let eligibleRecords = records.filter { record in
            // Finished and user-paused history cannot retain a model or be
            // automatically resumed. Keep its IDs for lease reconciliation,
            // but do not issue owner/route fetches for it on every idle tick.
            guard record.status.retainsLoadedModel,
                  let thread = record.thread else { return false }
            return modelRouting?.prepareResume(thread, runtime, record) ?? true
        }
        let retained = eligibleRecords.filter { $0.status.retainsLoadedModel }
        let retainedIDs = Set(retained.map(\.id))
        // Include currently refused IDs even on the first poll: the prior
        // controller lifecycle may have registered them before mode changed.
        let noLongerRetained = previousContinuityRunIDs
            .union(records.map(\.id)).subtracting(retainedIDs)
        for id in noLongerRetained { runtime.releaseAgentContinuity(runID: id) }
        for record in retained {
            runtime.updateAgentContinuity(runID: record.id, status: record.status)
        }
        previousContinuityRunIDs = retainedIDs

        if let interruptedByUnload = eligibleRecords
            .filter({ shouldAutomaticallyResumeAfterModelUnload($0)
                && canAttemptAutomaticModelResume($0, runtime: runtime, availableModels: models) })
            .max(by: { $0.updatedAt < $1.updatedAt }),
           let resumeThread = interruptedByUnload.thread {
            // No await separates route eligibility, candidate selection and
            // the durable attempt. Missing discovery also consumes no attempt.
            let previousAttemptNumber = interruptedByUnload.attemptNumber
            let previousNextRetryAt = interruptedByUnload.nextRetryAt
            let failure = savePersistedContext(failing: "save automatic resume attempt") {
                try mutateOwnedModels([interruptedByUnload], operation: "save automatic resume attempt") {
                    interruptedByUnload.attemptNumber += 1
                    interruptedByUnload.nextRetryAt = Date(
                        timeIntervalSinceNow: TimeInterval(
                            1 << max(0, interruptedByUnload.attemptNumber - 1)
                        )
                    )
                }
                try saveContext(interruptedByUnload.modelContext, operation: "save automatic resume attempt")
            }
            if failure != nil {
                failedSave = true
                // Compensate only this failed transaction's fields. Keep the
                // failure visible and leave sibling pending changes intact.
                updateOwnedModel(interruptedByUnload) {
                    $0.attemptNumber = previousAttemptNumber
                    $0.nextRetryAt = previousNextRetryAt
                }
            } else {
                _ = await resumeSavedAgentRun(interruptedByUnload, in: resumeThread,
                    runtime: runtime, availableModels: models)
            }
        }
        if !isGenerating {
            for thread in currentThreads where !thread.sortedQueuedTurns.isEmpty {
                if await processNextQueuedTurnWithProjectAccess(in: thread, runtime: runtime) { break }
            }
        }
        return failedSave
    }

    private func shouldAutomaticallyResumeAfterModelUnload(
        _ record: AgentRunRecord,
        now: Date = .now
    ) -> Bool {
        guard record.status == .pausedResumable,
              record.thread != nil,
              record.attemptNumber < record.maximumAttempts,
              (record.nextRetryAt ?? .distantPast) <= now,
              let state = record.runtimeState,
              state.goalProgress?.outcome == nil,
              Self.capabilityManifestResumeFailure(in: state) == nil
        else { return false }
        let reason = state.executionTrace.reversed()
            .compactMap(\.stopReason)
            .first
        return reason == .modelUnloaded
    }

    private func canAttemptAutomaticModelResume(
        _ record: AgentRunRecord,
        runtime: RuntimeCoordinator,
        availableModels: [DiscoveredModel]
    ) -> Bool {
        if let loaded = runtime.engine.loadedModel {
            return loaded.id == record.modelIdentifier
                || loaded.sourceURL.path == record.modelSourcePath
        }
        return availableModels.contains {
            $0.id == record.modelIdentifier
                || $0.sourceURL.path == record.modelSourcePath
        }
    }
}
