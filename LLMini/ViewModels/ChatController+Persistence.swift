import Foundation
import Observation
import CryptoKit
import SwiftData
import CoreImage

extension ChatController {

    func persistenceSession(
        _ context: SwiftData.ModelContext?, operation: String
    ) throws -> ChatPersistenceSession {
        try persistence.session(for: context, operation: operation)
    }

    @discardableResult
    func mutateOwnedModels<Value>(
        _ models: [any PersistentModel], operation: String,
        _ change: () throws -> Value
    ) throws -> Value {
        guard let first = models.first else {
            throw ChatPersistenceError.contextUnavailable(operation: operation)
        }
        let session = try persistenceSession(first.modelContext, operation: operation)
        return try session.mutate(models) {
            for model in models { try validateRuntimeOwnership(model) }
            return try change()
        }
    }

    func validateRuntimeOwnership(_ model: any PersistentModel) throws {
        guard let owner = runtimeMutationOwners[ObjectIdentifier(model)] else { return }
        try validateRuntimeOwnership(model, owner: owner)
    }

    func validateRuntimeOwnership(
        _ model: any PersistentModel, owner: ChatThreadReference
    ) throws {
        let thread = try owner.resolve()
        try owner.session.mutate([thread, model]) {
            let belongs: Bool
            switch model {
            case let candidate as ChatThread: belongs = candidate === thread
            case let message as StoredMessage: belongs = message.thread === thread
            case let record as AgentRunRecord: belongs = record.thread === thread
            case let checkpoint as FileCheckpointRecord: belongs = checkpoint.thread === thread
            case let record as ContextCompactionRecord: belongs = record.thread === thread
            default: belongs = false
            }
            guard belongs else { throw ChatPersistenceError.foreignModel }
        }
    }

    func bindRunMutationOwnership(_ context: ChatRunContext) throws {
        do {
            guard let owner = context.mutationOwner ?? activeThreadReference else {
                throw ChatPersistenceError.missingModel
            }
            var models: [any PersistentModel] = [context.thread]
            if let record = context.runRecord { models.append(record) }
            if let message = context.userMessage { models.append(message) }
            if let message = context.currentMessage ?? context.assistantMessage { models.append(message) }
            // Retain the original ownership even if validation discovers a
            // reparented destination; cleanup must never adopt its new chat.
            for model in models {
                runtimeMutationOwners[ObjectIdentifier(model)] = owner
            }
            context.mutationOwner = owner
            for model in models { try validateRuntimeOwnership(model, owner: owner) }
        } catch {
            let failure = AgentPersistenceIntegrityError(operation: "resolve task mutation destination", detail: error.localizedDescription)
            if ownedMutationFailure == nil { ownedMutationFailure = failure }
            agentPersistenceWarning = failure.localizedDescription
            throw failure
        }
    }

    func bindInsertedRuntimeModel(_ model: any PersistentModel, in thread: ChatThread) throws {
        guard let owner = runtimeMutationOwners[ObjectIdentifier(thread)] else { return }
        try validateRuntimeOwnership(model, owner: owner)
        runtimeMutationOwners[ObjectIdentifier(model)] = owner
    }

    /// Nonthrowing callback owners retain the first refusal until this run
    /// ends. Later saves may retain diagnostic/effect evidence but cannot
    /// restore permission to execute or report successful completion.
    func updateOwnedModel<Model: PersistentModel>(
        _ model: Model?, operation: String = "update task state",
        _ change: (Model) -> Void
    ) {
        guard let model else { return }
        do {
            let session = try persistenceSession(model.modelContext, operation: operation)
            try session.update(model) {
                try validateRuntimeOwnership($0)
                change($0)
            }
        } catch {
            let failure = AgentPersistenceIntegrityError(operation: operation, detail: error.localizedDescription)
            if ownedMutationFailure == nil { ownedMutationFailure = failure }
            agentPersistenceWarning = failure.localizedDescription
        }
    }

    func persistCompletionMetrics(
        _ metrics: GenerationCompletionMetrics, to message: StoredMessage,
        runtime: RuntimeCoordinator
    ) {
        do {
            let session = try persistenceSession(message.modelContext, operation: "update generation metrics")
            try validateRuntimeOwnership(message)
            try metrics.persist(to: message, engine: runtime.engine, session: session)
        } catch {
            let failure = AgentPersistenceIntegrityError(operation: "update generation metrics", detail: error.localizedDescription)
            if ownedMutationFailure == nil { ownedMutationFailure = failure }
            agentPersistenceWarning = failure.localizedDescription
        }
    }

    func beginStoppedAgentPassCapture(context: ChatRunContext, runtime: RuntimeCoordinator) {
        let capture = AgentStoppedPassCapture()
        context.stoppedAgentPassCapture = capture
        context.stoppedAgentPassDisplayText = nil
        runtime.engine.agentStoppedPassCapture = capture
    }

    func completeStoppedAgentPassCapture(context: ChatRunContext, runtime: RuntimeCoordinator) {
        if runtime.engine.agentStoppedPassCapture === context.stoppedAgentPassCapture {
            runtime.engine.agentStoppedPassCapture = nil
        }
        context.stoppedAgentPassCapture = nil
        context.stoppedAgentPassDisplayText = nil
    }

    func checkpointStream(
        context: ChatRunContext, bytes: Int = 0, force: Bool = false,
        marksMutation: Bool = true
    ) throws {
        if let failure = context.streamPersistenceFailure ?? ownedMutationFailure {
            context.streamPersistenceFailure = failure
            throw failure
        }
        if marksMutation { context.streamCheckpoint.noteMutation(bytes: bytes) }
        let now = ContinuousClock.now
        guard context.streamCheckpoint.needsSave(at: now, force: force) else { return }
        do {
            var models: [any PersistentModel] = [context.thread]
            if let message = context.currentMessage ?? context.assistantMessage { models.append(message) }
            if let record = context.runRecord { models.append(record) }
            try mutateOwnedModels(models, operation: "save streaming progress") {
                try saveContext(context.thread.modelContext, operation: "save streaming progress")
            }
            context.streamCheckpoint.didSave(at: now)
        } catch {
            let failure = AgentPersistenceIntegrityError(operation: "save streaming progress", detail: error.localizedDescription)
            context.streamPersistenceFailure = failure
            if ownedMutationFailure == nil { ownedMutationFailure = failure }
            agentPersistenceWarning = failure.localizedDescription
            throw failure
        }
    }

    func startStreamCheckpoints(
        context: ChatRunContext, runID: RunSupervisor.RunID, runtime: RuntimeCoordinator
    ) throws {
        try bindRunMutationOwnership(context)
        guard context.streamCheckpointTask == nil else { return }
        let interval: Duration
#if DEBUG
        interval = streamCheckpointIntervalForTesting ?? StreamPersistenceCheckpoint.maximumInterval
        activeStreamCheckpointTimersForTesting += 1
#else
        interval = StreamPersistenceCheckpoint.maximumInterval
#endif
        context.streamCheckpointTask = Task { @MainActor [weak self, weak context, weak runtime] in
            defer {
#if DEBUG
                self?.activeStreamCheckpointTimersForTesting -= 1
#endif
            }
            while !Task.isCancelled {
                do { try await Task.sleep(for: interval) } catch { return }
                guard let self, let context, let runtime,
                      self.activeHandle?.id == runID,
                      runtime.performIfRunning(runID, {}) else { return }
                guard context.streamCheckpoint.hasUnsavedChanges
                    || self.ownedMutationFailure != nil
                    || context.streamPersistenceFailure != nil else { continue }
                do {
                    try self.checkpointStream(context: context, force: true, marksMutation: false)
                } catch {
                    // checkpointStream latched the original storage refusal.
                    // Cancellation joins the producer and preserves failure
                    // authority in cleanup; it cannot authorize another pass.
                    _ = runtime.cancel(runID: runID)
                    return
                }
            }
        }
    }

    func saveContext(_ context: SwiftData.ModelContext?, operation: String) throws {
        try persistenceSession(context, operation: operation).save(operation: operation)
    }

    @discardableResult
    func savePersistedContext(
        failing operation: String,
        _ save: () throws -> Void
    ) -> AgentPersistenceIntegrityError? {
        do {
            try save()
            return nil
        } catch {
            let failure = AgentPersistenceIntegrityError(
                operation: operation,
                detail: error.localizedDescription
            )
            agentPersistenceWarning = ChatContentPolicy.boundedFragment(
                failure.localizedDescription,
                maximumBytes: ChatContentPolicy.maxErrorBytes
            ).value
            return failure
        }
    }

    @discardableResult
    func saveRequiredModelContext(
        _ modelContext: SwiftData.ModelContext?,
        failing operation: String
    ) -> AgentPersistenceIntegrityError? {
        guard let modelContext else {
            let failure = AgentPersistenceIntegrityError(
                operation: operation,
                detail: "SwiftData model context is unavailable"
            )
            agentPersistenceWarning = ChatContentPolicy.boundedFragment(
                failure.localizedDescription,
                maximumBytes: ChatContentPolicy.maxErrorBytes
            ).value
            return failure
        }
        let failure = savePersistedContext(failing: operation) {
            try saveContext(modelContext, operation: operation)
        }
        return failure ?? ownedMutationFailure
    }

    func requireModelContext(
        _ modelContext: SwiftData.ModelContext?,
        operation: String
    ) throws {
        if let failure = saveRequiredModelContext(
            modelContext,
            failing: operation
        ) {
            throw failure
        }
    }

    @discardableResult
    func persistAgentRuntimeState(
        _ state: AgentRuntime.AgentState,
        reference: ChatRunReference?
    ) -> AgentPersistenceIntegrityError? {
        do {
            let record = try reference?.resolve()
            return persistAgentRuntimeState(state, on: record)
        } catch {
            let failure = AgentPersistenceIntegrityError(
                operation: "resolve agent state destination", detail: error.localizedDescription
            )
            agentPersistenceWarning = failure.localizedDescription
            return failure
        }
    }

    @discardableResult
    func persistAgentRuntimeState(
        _ state: AgentRuntime.AgentState,
        on record: AgentRunRecord?
    ) -> AgentPersistenceIntegrityError? {
        guard let record else {
            publishAgentState(state)
            return nil
        }
        if let saved = record.runtimeState, saved.id == state.id,
           let incoming = state.publicationRevisionStorage, let current = saved.publicationRevisionStorage,
           incoming < current { return nil }
        checkpointProjectProgress(state, thread: record.thread, planUpdateOnly: true)
        var snapshot = state
        let consumesPausedApproval = record.runtimeState?.pendingGitReadApprovalStorage != nil
            && snapshot.pendingGitReadApprovalStorage == nil
        updateOwnedModel(record) {
            // Before the state replaces the saved one: a run from an earlier
            // build seeds its journal from the tool history saved so far.
            $0.recordPlan(of: snapshot)
            $0.runtimeState = snapshot
        }
        if let failure = saveRequiredModelContext(
            record.modelContext,
            failing: consumesPausedApproval ? "consume paused Git approval" : "save agent state"
        ) {
            let message = ChatContentPolicy.boundedFragment(
                failure.localizedDescription,
                maximumBytes: ChatContentPolicy.maxErrorBytes
            ).value
            updateOwnedModel(record) {
                $0.lastError = message
            }
            snapshot.noteDiagnostic(message)
            snapshot.errors.append(.init(
                step: snapshot.currentStep,
                message: message,
                occurredAt: .now
            ))
            snapshot.stopReason = .failure
            snapshot.transition(
                to: .failed,
                summary: "Durable Agent state is unavailable",
                stopReason: .toolFailure
            )
            updateOwnedModel(record) {
                $0.runtimeState = snapshot
            }
            agentPersistenceWarning = message
            // The original transition was not durable. If the failure was
            // transient, make one best-effort attempt to persist the poisoned
            // state itself. The caller still receives the original failure and
            // its run-scoped fence remains latched even when this retry works.
            _ = saveRequiredModelContext(
                record.modelContext,
                failing: "save OUTCOME_UNKNOWN agent state"
            )
            publishAgentState(snapshot)
            checkpointProjectProgress(snapshot, thread: record.thread, reason: "State persistence failed")
            return failure
        }
        if agentPersistenceWarning != nil { agentPersistenceWarning = nil }
        publishAgentState(snapshot)
        return nil
    }
}
