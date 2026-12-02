import Foundation
import SwiftData

extension ChatController {
    /// A single supervisor owns both loads and all producer joins. The saved
    /// primary route never changes to B while this operation is active.
    @discardableResult
    func sendComparison(prompt: String, pair: ComparisonConfiguration, models: [DiscoveredModel],
                        in thread: ChatThread, runtime: RuntimeCoordinator,
                        consumingQueuedTurn: QueuedTurn? = nil,
                        preparedScheduledExecution: ScheduledRequestPolicy.PreparedQueueExecution? = nil) -> Bool {
        // A request a schedule queued starts here only with the scheduler's
        // own ticket, and brings its frozen execution time like any other
        // scheduled turn.
        let scheduledClock: ScheduledRequestPolicy.PreparedExecutionClock?
        let scheduledSettings: ScheduledTaskRunSettings?
        do {
            if let consumingQueuedTurn {
                guard prompt == consumingQueuedTurn.prompt, consumingQueuedTurn.thread === thread,
                      consumingQueuedTurn.admittedRunID == nil, !consumingQueuedTurn.isDeleted,
                      let preparedScheduledExecution,
                      try preparedScheduledExecution.resolve(consumingQueuedTurn, runtime: runtime)?.mode == .comparison,
                      let occurrence = try ScheduledRequestPolicy.occurrence(for: consumingQueuedTurn) else { return false }
                scheduledSettings = try ScheduledTaskRunSettings.decode(occurrence.runSettingsData)
                scheduledClock = try ScheduledRequestPolicy.prepareExecutionClock(consumingQueuedTurn, now: scheduledAdmissionClock())
            } else {
                guard preparedScheduledExecution == nil else { return false }
                scheduledClock = nil; scheduledSettings = nil
            }
        } catch { agentPersistenceWarning = error.localizedDescription; return false }
        let question = (scheduledClock?.prompt ?? prompt).trimmingCharacters(in: .whitespacesAndNewlines)
        guard !admissionSuspended, !isGenerating, runtime.canStartMemorySave,
              models.count == 2, pair.left?.modelIdentifier == models[0].id,
              pair.right?.modelIdentifier == models[1].id,
              [pair.left, pair.right].enumerated().allSatisfy({ index, choice in
                  let actual = try? ChatModelChoice(model: models[index], use: .single)
                  return choice?.format == actual?.format && choice?.prefersExternalEngine == actual?.prefersExternalEngine
              }),
              models.allSatisfy({ $0.canLoadInChat }), !question.isEmpty,
              question.utf8.count <= ChatContentPolicy.maxUserPromptBytes,
              thread.comparisonEnabledStorage == true, !thread.agentMode,
              !thread.councilEnabled, !thread.projectContextEnabled,
              runtime.computerApps.access(for: thread.runtimeDescriptor) == nil,
              runtime.computerUse.target(for: thread.runtimeDescriptor) == nil else { return false }
        if runtime.chatAccess == nil { runtime.chatAccess = persistence }
        agentMemoryReviewTask?.cancel()
        let pendingReview = agentMemoryReviewTask
        let settings = models.map { ChatRunSettings(thread: thread, model: $0) }
        let context = ChatRunContext(thread: thread, resumesPersistedRun: false)
        ownedMutationFailure = nil
        let oldTitle = thread.title, oldKind = thread.automaticTitleKindStorage
        var admitted: [StoredMessage] = []
        var inserted: AgentRunRecord?
        do {
            try pair.validate()
            let owner = try persistence.reference(to: thread, operation: "prepare comparison")
            let session = owner.session
            let priorComparisons = thread.runRecords.filter { $0.kind == "comparison" }
            let rebuildSideHistory = thread.activeCompactionSummary?.isEmpty == false && priorComparisons.contains {
                $0.createdAt <= (thread.compactedThroughTimestamp ?? .distantFuture)
            }
            // A shared summary cannot attribute earlier Compare answers to A/B.
            // Rebuild from stored turns under the ordinary history bounds instead.
            let frozenCompaction = rebuildSideHistory ? "" : compactedSessionPromptBlock(for: thread)
            let comparisonRecords = Dictionary(grouping: priorComparisons,
                by: { $0.id.uuidString.lowercased() })
            let frozenHistory = try settings.indices.map { side in
                var overrides: [ObjectIdentifier: String] = [:]
                var excluded: Set<ObjectIdentifier> = []
                for message in thread.messages where !message.isUser && !message.isTool {
                    guard let identifier = message.toolRunIdentifier,
                          let records = comparisonRecords[identifier] else { continue }
                    // The stored assistant body is a presentation transcript.
                    // Only the persisted answer belonging to this side is history.
                    if records.count == 1, let flow = records[0].comparisonState, flow.isValid,
                       flow.sides.indices.contains(side), !flow.sides[side].answer.isEmpty {
                        overrides[ObjectIdentifier(message)] = flow.sides[side].answer
                    } else { excluded.insert(ObjectIdentifier(message)) }
                }
                return try rehydrationHistory(thread: thread, excludingUserMessage: nil, excluding: nil,
                    limit: settings[side].historyLimit, excludingAdditionalMessages: excluded,
                    assistantContentOverrides: overrides, ignoringCompactionBoundary: rebuildSideHistory).ggufMessages.map { TextAnswerMessage(role: $0.role, content: $0.content) }
            }
            let record = AgentRunRecord(kind: "comparison", goal: question, status: .running, thread: thread)
            inserted = record
            try session.insert(record)
            try session.update(thread) { $0.runRecords.append(record) }
            record.comparisonState = .init(pair: pair, question: question, models: models, settings: settings.map(TextAnswerSettings.init))
            let turn = try appendTurn(prompt: question, images: [], videos: [], docs: [], thread: thread,
                                      modelName: nil, deferringSave: true,
                                      title: consumingQueuedTurn.flatMap(ScheduledRequestPolicy.chatTitle(forQueued:)),
                                      turnMode: .comparison)
            admitted = [turn.user, turn.assistant]
            let identifier = record.id.uuidString.lowercased()
            try session.mutate(admitted) { for message in admitted { message.toolRunIdentifier = identifier } }
            if let consumingQueuedTurn {
                // The clock, the run's link to its occurrence and the queue
                // claim are saved with the turn, before any model work.
                if let scheduledClock {
                    try ScheduledRequestPolicy.commitExecutionClock(scheduledClock, turn: consumingQueuedTurn, session: session)
                }
                if let occurrence = try ScheduledRequestPolicy.occurrence(for: consumingQueuedTurn) {
                    try session.update(record) {
                        $0.scheduledTaskIDStorage = occurrence.task?.id; $0.scheduledOccurrenceIDStorage = occurrence.id
                    }
                }
                try session.update(consumingQueuedTurn) { $0.admittedRunID = record.id }
            }
            context.userMessage = turn.user; context.assistantMessage = turn.assistant; context.currentMessage = turn.assistant
            context.runRecord = record; context.mutationOwner = owner
            let handle = try runtime.startRun(beforeStart: {
                try session.save(operation: "save comparison turn")
                runtime.engine.contextCapTokens = thread.contextCapTokens
            }, operation: ReasoningRunLimit.scoped(scheduledSettings?.reasoningLimit) { [self] runID in
                await pendingReview?.value
                try Task.checkCancellation()
                try bindRunMutationOwnership(context)
                try await performComparison(context: context, models: models, settings: settings[0], history: frozenHistory, compaction: frozenCompaction, runtime: runtime)
            }, cleanup: { [self] runID, outcome in
                // Cleanup also covers cancellation before operation admission.
                _ = await backgroundStopTask?.value
                backgroundStopTask = nil
                await runtime.engine.finishAgentPass(cancel: true)
                await runtime.engine.unload()
                do {
                    try bindRunMutationOwnership(context)
                    var flow = record.comparisonState
                    if case .cancelled = outcome {
                        for index in flow?.sides.indices ?? 0..<0 {
                            if flow?.sides[index].status == .loading || flow?.sides[index].status == .running {
                                flow?.sides[index].status = .interrupted
                                flow?.sides[index].released = runtime.engine.isModelLifecycleFullyReleased
                            }
                        }
                    }
                    if !runtime.engine.isModelLifecycleFullyReleased { flow?.fatalError = TextAnswerError.release.localizedDescription }
                    if case .failed(let error) = outcome, flow?.fatalError == nil,
                       flow?.sides.contains(where: { $0.error != nil }) != true { flow?.fatalError = error }
                    try session.update(record) {
                        $0.comparisonState = flow
                        $0.status = outcome == .cancelled ? .cancelled
                            : (flow?.fatalError != nil || flow?.sides.contains(where: { $0.status == .failed }) == true) ? .failed
                            : flow?.sides.allSatisfy({ $0.status == .completed }) == true ? .completed : .incomplete
                    }
                    try session.update(turn.assistant) {
                        $0.content = flow?.transcript ?? ""
                        $0.totalDurationSeconds = Date().timeIntervalSince(context.startedAt)
                    }
                    try session.save(operation: "finish comparison")
                } catch {
                    agentPersistenceWarning = error.localizedDescription
                    try? session.update(record) {
                        var flow = $0.comparisonState
                        flow?.fatalError = error.localizedDescription
                        $0.comparisonState = flow
                        $0.status = .failed; $0.lastError = error.localizedDescription
                    }
                    try? session.save(operation: "save comparison persistence failure")
                }
            }, onCancel: { _ in },
               onCompletion: { [weak self] id, _ in self?.completeRun(runID: id) })
            activeThreadReference = owner
            activeRunReference = owner.run(id: record.id)
            automaticUnloadObservation?.cancel(); automaticUnloadObservation = nil
            agentMemoryReviewTask = nil; activeRunUsesStructuredRuntime = false
            activeHandle = handle; activeRunStartedAt = context.startedAt; isGenerating = true
            agentPersistenceWarning = nil
            return true
        } catch {
            agentPersistenceWarning = error.localizedDescription
            if let session = try? persistenceSession(thread.modelContext, operation: "restore refused comparison") {
                try? session.update(thread) {
                    $0.messages.removeAll { message in admitted.contains { $0 === message } }
                    if let inserted { $0.runRecords.removeAll { $0 === inserted } }
                    $0.title = oldTitle; $0.automaticTitleKindStorage = oldKind
                }
                for message in admitted { try? session.delete(message) }
                if let inserted { try? session.delete(inserted) }
                if let consumingQueuedTurn {
                    // A refused start leaves the request in the queue as it was.
                    try? session.update(consumingQueuedTurn) { $0.admittedRunID = nil }
                    if let scheduledClock {
                        try? ScheduledRequestPolicy.restoreUnadmittedClock(scheduledClock, turn: consumingQueuedTurn, session: session)
                    }
                }
                try? session.save(operation: "restore refused comparison")
            }
            return false
        }
    }

    @discardableResult
    func stopComparisonSide(thread: ChatThread, recordID: UUID, side: Int,
                            expectedRunID: RunSupervisor.RunID?, using runtime: RuntimeCoordinator) -> Bool {
        guard let expectedRunID, runControlID(for: thread) == expectedRunID,
              runtime.runSupervisor.currentRunID == expectedRunID,
              let control = activeComparisonSide, control.recordID == recordID, control.side == side,
              !control.task.isCancelled else { return false }
        control.task.cancel()
        return true
    }

    private func performComparison(context: ChatRunContext, models: [DiscoveredModel], settings: ChatRunSettings,
                                   history: [[TextAnswerMessage]], compaction: String, runtime: RuntimeCoordinator) async throws {
        guard let record = context.runRecord, var flow = record.comparisonState else { throw ChatModelRoutingError.invalidChoice }
        let session = try persistenceSession(record.modelContext, operation: "save comparison")
        var checkpoint = StreamPersistenceCheckpoint()
        func save(force: Bool = true) throws {
            try validateRuntimeOwnership(record)
            try session.update(record) { $0.comparisonState = flow; $0.status = .running }
            checkpoint.noteMutation(bytes: 0)
            if checkpoint.needsSave(at: .now, force: force) {
                try session.save(operation: "save comparison progress")
                checkpoint.didSave(at: .now)
            }
        }
        let memory = try await runtime.memoryPromptSnapshot(for: context.thread.runtimeDescriptor,
            selection: settings.memorySelection, projectPolicy: nil)
        try Task.checkCancellation()
        flow.system = settings.systemPrompt + memory.promptBlock + compaction
            + ThinkingModePolicy.responseInstruction(thinkingEnabled: settings.thinkingEnabled)
        for index in flow.sides.indices {
            flow.sides[index].messages = history[index] + [.init(role: "user", content: flow.question)]
        }
        flow.messages = flow.sides.first?.messages
        try save()
        await runtime.engine.unload()
        guard runtime.engine.isModelLifecycleFullyReleased else { throw TextAnswerError.release }
        for index in models.indices {
            try Task.checkCancellation()
            flow.sides[index].status = .loading
            try save()
            let sideTask = Task { @MainActor in
                let start = Date()
                let loaded = await runtime.engine.load(models[index], from: models[index].sourceURL,
                    memoryConfirmation: ModelMemoryConfirmation.present)
                flow.sides[index].loadSeconds = Date().timeIntervalSince(start)
                try Task.checkCancellation()
                guard loaded else { throw RuntimeCoordinator.LoadError.failed(runtime.engine.errorMessage ?? ChatModelRoutingError.unavailableModel.localizedDescription) }
                flow.sides[index].status = .running
                flow.sides[index].contextLimit = runtime.engine.effectiveContextTokens
                runtime.engine.beginContextInspection(runID: record.id, threadID: context.thread.runtimeDescriptor.identity.threadID)
                try save()
                return try await TextAnswerWorkflow.pass(engine: runtime.engine, chat: context.thread.runtimeDescriptor.identity,
                    system: flow.system ?? "", messages: flow.sides[index].messages ?? [], settings: flow.sides[index].settings,
                    onMetrics: { metrics in flow.sides[index].metrics = metrics; try save() }) { raw, phase in
                        let previousBytes = flow.sides[index].raw.utf8.count
                        flow.sides[index].raw = raw; flow.sides[index].phase = phase
                        checkpoint.noteMutation(bytes: max(0, raw.utf8.count - previousBytes))
                        try save(force: false)
                    }
            }
            activeComparisonSide = .init(recordID: record.id, side: index, task: sideTask)
            do {
                let result = try await withTaskCancellationHandler {
                    try await sideTask.value
                } onCancel: { sideTask.cancel() }
                flow.sides[index].raw = result.raw; flow.sides[index].metrics = result.metrics
                flow.sides[index].status = result.complete ? .completed : .incomplete
                if !result.complete { flow.sides[index].error = TextAnswerError.incomplete.localizedDescription }
            } catch is CancellationError {
                if let live = ComparisonRuntimePresentation.latest(thread: context.thread, engine: runtime.engine), live.id == index {
                    flow.sides[index].metrics = live.metrics
                }
                flow.sides[index].status = .interrupted
                if Task.isCancelled || !sideTask.isCancelled {
                    activeComparisonSide = nil
                    _ = await runtime.engine.finishGenerationAndTakeInspection(runID: record.id, cancelDiagnostics: true)
                    await runtime.engine.unload()
                    flow.sides[index].released = runtime.engine.isModelLifecycleFullyReleased
                    try save()
                    throw CancellationError()
                }
            } catch {
                flow.sides[index].status = .failed
                flow.sides[index].error = ChatContentPolicy.boundedFragment(error.localizedDescription, maximumBytes: ChatContentPolicy.maxErrorBytes).value
            }
            activeComparisonSide = nil
            _ = await runtime.engine.finishGenerationAndTakeInspection(runID: record.id, cancelDiagnostics: true)
            await runtime.engine.unload()
            flow.sides[index].released = runtime.engine.isModelLifecycleFullyReleased
            if !flow.sides[index].released {
                flow.sides[index].status = .incomplete
                flow.sides[index].error = TextAnswerError.release.localizedDescription
            }
            try save()
            guard flow.sides[index].released else { throw TextAnswerError.release }
        }
    }
}

@MainActor
enum ComparisonRuntimePresentation {
    static func latest(thread: ChatThread, engine: LLMEngine? = nil) -> ComparisonFlowState.Side? {
        guard let record = thread.runRecords.max(by: { $0.createdAt < $1.createdAt }),
              record.kind == "comparison", let flow = record.comparisonState, flow.isValid else { return nil }
        guard var side = flow.sides.last(where: { $0.metrics != nil || !$0.raw.isEmpty || $0.status == .running }) else { return nil }
        if let engine {
            _ = engine.contextInspectionRevision
            if side.status == .running, let recorder = engine.contextInspection,
               recorder.runID == record.id, recorder.threadID == thread.runtimeDescriptor.identity.threadID,
               let pass = recorder.snapshot.passes.last {
                var metrics = side.metrics ?? .init()
                metrics.promptTokens = pass.promptTokens ?? metrics.promptTokens
                metrics.generatedTokens = pass.generationTokens ?? metrics.generatedTokens
                metrics.prefillSeconds = pass.prefillSeconds ?? metrics.prefillSeconds
                metrics.decodeSeconds = pass.decodeSeconds ?? metrics.decodeSeconds
                side.metrics = metrics
            }
        }
        return side
    }
    static func contextUsed(_ side: ComparisonFlowState.Side) -> Int {
        (side.metrics?.promptTokens ?? 0) + (side.metrics?.generatedTokens ?? 0)
    }
    static func speed(_ side: ComparisonFlowState.Side) -> Double? {
        guard let tokens = side.metrics?.generatedTokens, tokens >= 0,
              let seconds = side.metrics?.decodeSeconds, seconds.isFinite, seconds > 0 else { return nil }
        return Double(tokens) / seconds
    }
}
