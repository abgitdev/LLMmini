import Foundation
import Observation
import MLXLMCommon
import CryptoKit
import SwiftData
import CoreImage

extension ChatController {

    // MARK: - Council mode

    /// Runs the app-owned three-role Council without entering the parent Agent
    /// loop. A selected Folder contributes one bounded read-only snapshot; it
    /// never grants child tools unless the user separately enabled Agent mode.
    func performGeneralCouncilRun(
        prompt: String,
        settings: ChatRunSettings,
        context: ChatRunContext,
        runID: RunSupervisor.RunID,
        runtime: RuntimeCoordinator
    ) async throws {
        try bindRunMutationOwnership(context)
        guard let assistantMessage = context.assistantMessage else {
            throw CancellationError()
        }
        let thread = context.thread
        _ = try persistence.reference(to: thread, operation: "bind agent callbacks")
        let frozenConfiguration = context.runRecord?.runtimeState?
            .councilConfigurationStorage
            ?? settings.councilConfiguration
        guard let frozenConfiguration else {
            throw ToolExecutionError.requiredCouncilReviewFailed(
                "the Council configuration is unavailable"
            )
        }
        var initialState = context.runRecord?.runtimeState
            ?? AgentRuntime.AgentState(
                id: runID.uuid,
                task: prompt,
                maximumSteps: 1
            )
        initialState.councilConfiguration = frozenConfiguration
        initialState.permissionProfile = [.readOnly]
        // General Council is an answer-only workflow. Words such as "create"
        // in a brainstorming question must not accidentally arm mutation gates.
        initialState.completionRequirements = []
        initialState.migrateCouncilReviewReceiptIfNeeded()
        if initialState.councilFlowStorage == nil, initialState.councilReviewReceipt == nil {
            initialState.councilFlowStorage = CouncilFlowState(question: initialState.contextState.originalTask,
                settings: TextAnswerSettings(settings), configuration: frozenConfiguration,
                model: runtime.engine.loadedModel?.name ?? "")
        }
        let persistenceFence = AgentPersistenceFence()
        if let failure = persistAgentRuntimeState(
            initialState,
            on: context.runRecord
        ) {
            persistenceFence.record(failure)
        }
        try persistenceFence.requireHealthy()

        // General Council never owns file tools. A selected Folder contributes
        // only a bounded snapshot on the first attempt; the durable snapshot
        // below is reused byte-for-byte on Pause/relaunch/Resume even if the
        // live Folder or other controls have changed.
        let repositoryContext: String
        if let frozenContext = try CouncilRoleContextPolicy.validatedSnapshot(
            initialState.councilRoleContextSnapshotStorage
        ) {
            repositoryContext = frozenContext
            if initialState.councilRoleContextPreparationStorage != .frozen {
                // Migrates a valid snapshot written before the lifecycle flag
                // existed without changing the role input bytes.
                initialState.councilRoleContextPreparationStorage = .frozen
                if let failure = persistAgentRuntimeState(
                    initialState,
                    on: context.runRecord
                ) {
                    persistenceFence.record(failure)
                }
                try persistenceFence.requireHealthy()
            }
        } else {
            if context.requiresCanonicalRecovery,
               initialState.councilRoleContextPreparationStorage != nil {
                // A Build-163+ pending/failed state proves that no exact
                // snapshot was committed. Rebuilding from today's Folder,
                // history, system prompt, or memory would silently change the
                // three-role review. Legacy nil lifecycle states may migrate.
                throw ToolExecutionError.requiredCouncilReviewFailed(
                    "the frozen Council context was not completed; start a new Council"
                )
            }
            // This unstructured task is a small cancellation shield around a
            // bounded, read-only snapshot. Pause and graceful shutdown wait for
            // these exact bytes to become durable instead of abandoning a nil
            // snapshot that Resume would rebuild from changed live controls.
            let freezeTask = Task { @MainActor [self, runtime] () async throws -> String in
                let projectContext: String
                let workspacePolicy: WorkspacePathPolicy?
                if settings.projectContextEnabled,
                   let projectPath = settings.projectPath {
                    let policy = try await runtime.memoryStore.projectPolicy(
                        for: projectPath
                    )
                    let snapshot = try await ProjectContext.snapshot(
                        policy: policy,
                        query: prompt
                    )
                    workspacePolicy = policy
                    projectContext = snapshot.promptBlock
                    runtime.engine.refreshFolderSessionIfNeeded(
                        for: thread.runtimeDescriptor,
                        signature: snapshot.signature
                    )
                } else {
                    workspacePolicy = nil
                    projectContext = """

                        No project folder was supplied. Answer only from the Council
                        question and the bounded hand-offs between roles. File, search,
                        process, network, and mutation tools are unavailable.
                        """
                }
                let recoveryTurnMessages: Set<ObjectIdentifier>
                if context.requiresCanonicalRecovery,
                   let userMessage = context.userMessage {
                    recoveryTurnMessages = Set(
                        ConversationTurnPolicy.suffixStartingAt(
                            userMessage,
                            in: thread
                        ).map(ObjectIdentifier.init)
                    )
                } else {
                    recoveryTurnMessages = []
                }
                let history = try rehydrationHistory(
                    thread: thread,
                    excludingUserMessage: context.userMessage,
                    excluding: assistantMessage,
                    limit: settings.historyLimit,
                    excludingAdditionalMessages: recoveryTurnMessages
                )
                let memorySnapshot = try await runtime.memoryPromptSnapshot(
                    for: thread.runtimeDescriptor,
                    selection: settings.memorySelection,
                    projectPolicy: workspacePolicy
                )
                runtime.engine.refreshMemorySessionIfNeeded(
                    for: thread.runtimeDescriptor,
                    signature: memorySnapshot.signature
                )
                return CouncilRoleContextPolicy.promptBlock(
                    systemPrompt: settings.systemPrompt,
                    history: history.ggufMessages,
                    userMemory: memorySnapshot.memoryContextBlock,
                    compactionContext: compactedSessionPromptBlock(for: thread),
                    projectContext: projectContext
                )
            }
            do {
                repositoryContext = try await freezeTask.value
                initialState.councilRoleContextSnapshotStorage = try
                    CouncilRoleContextPolicy.validatedSnapshot(repositoryContext)
                initialState.councilRoleContextPreparationStorage = .frozen
            } catch {
                initialState.councilRoleContextSnapshotStorage = nil
                initialState.councilRoleContextPreparationStorage = .failed
                if let failure = persistAgentRuntimeState(
                    initialState,
                    on: context.runRecord
                ) {
                    persistenceFence.record(failure)
                }
                try persistenceFence.requireHealthy()
                throw ToolExecutionError.requiredCouncilReviewFailed(
                    "the Council context could not be frozen: "
                        + ChatContentPolicy.boundedFragment(
                            error.localizedDescription,
                            maximumBytes: 512
                        ).value
                )
            }
            if let failure = persistAgentRuntimeState(
                initialState,
                on: context.runRecord
            ) {
                persistenceFence.record(failure)
            }
            try persistenceFence.requireHealthy()
        }
        // A cancellation that arrived before context preparation deliberately
        // waited for the bounded snapshot above. Stop before Expert only after
        // the exact Resume input is durable.
        try Task.checkCancellation()

        // A successful historical receipt is reconciliation only. New runs
        // never manufacture tool cards or child Agent runs.
        if let receipt = initialState.councilReviewReceipt,
           let result = receipt.result,
           let answer = CouncilToolProvider.chairAnswer(from: result.content, chairName: frozenConfiguration.chair.name) {
            updateOwnedModel(assistantMessage) { $0.content = answer }
            context.currentMessage = assistantMessage
            return
        }
        guard var flow = initialState.councilFlowStorage, flow.isValid else {
            throw ToolExecutionError.requiredCouncilReviewFailed("the saved Council stages are invalid")
        }
        var state = initialState
        var checkpoint = StreamPersistenceCheckpoint()
        var checkpointBytes = 0
        func save(force: Bool = true) throws {
            state.updatedAt = .now
            state.councilFlowStorage = flow
            state.publicationRevisionStorage = max(state.publicationRevisionStorage ?? 0,
                context.runRecord?.runtimeState?.publicationRevisionStorage ?? 0) + 1
            let bytes = flow.stages.reduce(0) { $0 + $1.raw.utf8.count }
            checkpoint.noteMutation(bytes: max(0, bytes - checkpointBytes))
            checkpointBytes = bytes
            if checkpoint.needsSave(at: .now, force: force) {
                if let failure = persistAgentRuntimeState(state, on: context.runRecord) { persistenceFence.record(failure) }
                checkpoint.didSave(at: .now)
            } else {
                updateOwnedModel(context.runRecord) { $0.runtimeState = state }
                publishAgentState(state)
            }
            try persistenceFence.requireHealthy()
        }
        for index in flow.stages.indices where flow.stages[index].status != .completed {
            try Task.checkCancellation()
            let attempt = UUID()
            let attemptStarted = Date()
            let previousActive = flow.stages[index].activeSeconds
            flow.stages[index].attempt = attempt
            flow.stages[index].status = .running
            flow.stages[index].phase = .reading
            flow.stages[index].startedAt = attemptStarted
            flow.stages[index].endedAt = nil
            flow.stages[index].error = nil
            flow.stages[index].raw = CouncilFlowState.Stage.merged(flow.stages[index].outputs)
            let role = flow.stages[index].id
            setRunActivity(.council(RunActivityState.CouncilStage(rawValue: role.rawValue)!))
            do {
                // Persist the running stage before inference, and bring a
                // failed start through the same durable failure boundary.
                try save()
                var consecutiveNoAnswerPasses = 0
                while flow.stages[index].status != .completed {
                    var messages = [TextAnswerMessage(role: "user", content: flow.prompt(role))]
                    for output in flow.stages[index].outputs {
                        let safeText = CouncilFlowState.Stage.continuationText(output)
                        guard !safeText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { continue }
                        messages.append(.init(role: "assistant", content: safeText))
                        messages.append(.init(role: "user", content: "Continue this role's response from the saved text. Finish the answer to the Council question."))
                    }
                    let output = try await TextAnswerWorkflow.pass(engine: runtime.engine,
                        chat: thread.runtimeDescriptor.identity,
                        system: repositoryContext + "\n\n" + flow.persona(role).systemPrompt,
                        messages: messages, settings: flow.settings, retainsProducerCancellation: true) { partial, phase in
                            guard flow.stages[index].attempt == attempt else { throw CancellationError() }
                            try flow.stages[index].requireFits(partial)
                            flow.stages[index].raw = CouncilFlowState.Stage.merged(flow.stages[index].outputs + [partial])
                            flow.stages[index].phase = phase
                            flow.stages[index].activeSeconds = previousActive + Date().timeIntervalSince(attemptStarted)
                            try save(force: false)
                        }
                    try Task.checkCancellation()
                    try flow.stages[index].requireFits(output.raw)
                    flow.stages[index].outputs.append(output.raw)
                    flow.stages[index].passes.append(output.metrics)
                    flow.stages[index].raw = CouncilFlowState.Stage.merged(flow.stages[index].outputs)
                    flow.stages[index].activeSeconds = previousActive + Date().timeIntervalSince(attemptStarted)
                    if output.complete {
                        flow.stages[index].status = .completed
                        flow.stages[index].endedAt = .now
                    }
                    try save()
                    if output.answer.isEmpty {
                        consecutiveNoAnswerPasses += 1
                        if consecutiveNoAnswerPasses == 2 { throw CouncilNoAnswerError(role: role) }
                    } else {
                        if output.metrics.endedByCancellation { throw TextAnswerError.incomplete }
                        consecutiveNoAnswerPasses = 0
                    }
                }
            } catch {
                // TextAnswerWorkflow has already cancelled and joined. No late
                // callback can overwrite this boundary or a resumed attempt.
                flow.stages[index].activeSeconds = previousActive + Date().timeIntervalSince(attemptStarted)
                flow.stages[index].endedAt = .now
                flow.stages[index].status = (error is CancellationError || Task.isCancelled) ? .interrupted : .failed
                flow.stages[index].error = error is CancellationError ? nil : error.localizedDescription
                if (try? flow.stages[index].requireFits(flow.stages[index].raw)) != nil {
                    flow.stages[index].interruptedOutputs.append(flow.stages[index].raw)
                }
                try save()
                throw error
            }
        }
        try Task.checkCancellation()
        guard let chairAnswer = flow.chairAnswer else {
            throw ToolExecutionError.requiredCouncilReviewFailed("the Chair has not completed")
        }
        guard runtime.performIfRunning(runID, {
            updateOwnedModel(assistantMessage) { $0.content = chairAnswer }
            context.currentMessage = assistantMessage
            context.assistantOutputBytes = chairAnswer.utf8.count
        }) else { throw CancellationError() }
    }

    func performIsolatedSubagent(
        childID: UUID,
        request: SubagentRequest,
        parentRunID: RunSupervisor.RunID,
        settings: ChatRunSettings,
        thread: ChatThread,
        runtime: RuntimeCoordinator,
        toolRuntime: AgentRuntime.ToolRuntime,
        availableToolSpecs: [ToolSpec],
        repositoryContext: String,
        workspaceRoot: URL?,
        forcesSingleToolFreePass: Bool = false,
        mutationLedger: RunMutationLedger? = nil,
        sharedRepetition: AgentRepetitionAuthority? = nil,
        inheritedCheckStreaks: AgentCheckFailureStreaks? = nil,
        streamedWrite: AgentStreamedWriteRefusals? = nil,
        onState: @escaping @MainActor @Sendable (AgentRuntime.AgentState) async -> Void = { _ in }
    ) async throws -> SubagentResult {
        try Task.checkCancellation()
        let checkpointDigests = Dictionary(uniqueKeysWithValues: thread.fileCheckpoints.map {
            ($0.id, $0.resultingSHA256 ?? "deleted")
        })
        guard let persistenceContext = thread.modelContext else {
            let failure = AgentPersistenceIntegrityError(
                operation: "save subagent start",
                detail: "SwiftData model context is unavailable"
            )
            agentPersistenceWarning = ChatContentPolicy.boundedFragment(
                failure.localizedDescription,
                maximumBytes: ChatContentPolicy.maxErrorBytes
            ).value
            throw failure
        }
        let runtimeDefinitions = await toolRuntime.definitions
        let allowedNames = Set(runtimeDefinitions.compactMap { definition in
            request.permissions.contains(definition.permission)
                ? definition.name : nil
        })
        let childSpecs = availableToolSpecs.filter {
            guard let function = $0["function"] as? [String: any Sendable],
                  let name = function["name"] as? String
            else { return false }
            // Delegation is a one-level boundary. The child system prompt also
            // says this, but the enforced tool surface must agree even when a
            // small model ignores prose.
            return name != SubagentToolProvider.toolName
                && (!request.isOrdinaryDelegation || name != "update_plan")
                && allowedNames.contains(name)
                && (request.allowedToolNames?.contains(name) ?? true)
        }
        // The app-selected persona name restriction is also a dispatch boundary.
        let declaredChildToolNames = Set(try GGUFToolProtocol.promptMetadata(for: childSpecs).names)
        let childToolRuntime = toolRuntime
        let childRegisteredNames = declaredChildToolNames
        let childSession = try persistenceSession(persistenceContext, operation: "save subagent start")
        let record = AgentRunRecord(
            parentRunIdentifier: parentRunID.uuid,
            kind: "subagent",
            goal: request.task,
            status: .running,
            maximumAttempts: 1,
            thread: thread
        )
        try childSession.insert(record)
        try bindInsertedRuntimeModel(record, in: thread)
        var initialState = AgentRuntime.AgentState(
            id: childID,
            task: request.task,
            maximumSteps: request.stepLimit
        )
        // Only the app's Council coordinator supplies these role instructions.
        // The role reviews the owner's request; its read-only completion duty
        // is the review, while the parent retains the requested file/build work.
        let isCouncilReviewRole = request.roleInstructions != nil && request.permissions == [.readOnly]
        if isCouncilReviewRole { initialState.completionRequirements = [] }
        initialState.activeFiles = []
        initialState.stopsOnRepeatedToolCallsStorage = true
        if request.isOrdinaryDelegation { initialState.planningEnabledStorage = false }
        // The parent's failing build and test runs count on in the child; the
        // child has not been told about the streak yet, so it may be once.
        initialState.checkFailureStreaksStorage = inheritedCheckStreaks?.inheritedByChild
        initialState.permissionProfile = request.permissions
        initialState.tokenBudget = runtime.engine.effectiveContextTokens
        updateOwnedModel(record) {
            $0.runtimeState = initialState
        }
        let persistenceFence = AgentPersistenceFence()
        let loop = AgentRuntime.AgentLoop(
            toolRuntime: childToolRuntime,
            initialState: initialState
        )
        let executionContext = AgentRuntime.ToolExecutionContext(
            taskID: childID,
            workspaceRoot: workspaceRoot,
            permissionProfile: request.permissions
        )
        let childReference = ChatThreadReference(session: childSession, id: thread.id).run(id: record.id)
        let persist: @MainActor @Sendable (AgentRuntime.AgentState) async -> Void = {
            [weak self, childReference] state in
            guard let self else { return }
            let failure = self.savePersistedContext(failing: "save subagent state") {
                let record = try childReference.resolve()
                try childReference.thread.session.update(record) { $0.runtimeState = state }
                try childReference.thread.session.save(operation: "save subagent state")
            }
            if let failure { persistenceFence.record(failure) }
            await onState(state)
        }
        let dispatch: @Sendable (ToolCall) async throws -> String = { call in
            let runtimeCall = AgentRuntime.ToolCall(call)
            let automaticAttempts = await childToolRuntime.permission(for: runtimeCall.name) == .readOnly ? 2 : 1
            let result = await loop.execute(
                runtimeCall,
                context: executionContext,
                maximumAttempts: automaticAttempts,
                onState: { state in await persist(state) },
                beforeProvider: {
                    try persistenceFence.requireHealthy()
                    guard childRegisteredNames.contains(runtimeCall.name) else {
                        throw AgentRuntime.ToolError.policyRejected(
                            "This tool is outside the child's exact assigned tool set."
                        )
                    }
                }
            )
            if let mutationLedger {
                await loop.recordMutationReceipts(await mutationLedger.receipts(for: result.callID),
                                                  onState: { state in await persist(state) })
            }
            try persistenceFence.requireHealthy()
            if result.error == .cancelled { throw CancellationError() }
            if let state = await loop.productionSnapshot(),
               state.repeatedToolCallStorage?.consecutive == 3 {
                throw SubagentStuckError.repeated(call: runtimeCall, result: result)
            }
            // The same result the parent would read: a failed command's output,
            // the failing tests ahead of it and any notice. An error without a
            // payload already carries its description as content.
            return result.content
        }
        // A child that may write files refuses a streamed write_file the way
        // its parent does; one without write_file keeps its own tool boundary.
        let childWrites = childRegisteredNames.contains(AgentWriteDiscipline.toolName) ? streamedWrite : nil
        let refuseStreamedWrite: (@Sendable (ToolCall, AgentWriteRefusal) async throws -> String)?
        if let refusals = childWrites {
            refuseStreamedWrite = { call, refusal in
                let runtimeCall = AgentRuntime.ToolCall(call)
                let result = await loop.execute(
                    runtimeCall,
                    context: executionContext,
                    maximumAttempts: 1,
                    onState: { state in await persist(state) },
                    beforeProvider: { try persistenceFence.requireHealthy() },
                    refusal: { effective in
                        await ToolMutationPresentationContext.withCall(
                            identifier: effective.id, toolName: effective.name,
                            requestText: ToolMutationPresentationContext.requestText(
                                toolName: effective.name, arguments: effective.arguments)
                        ) { await refusals.report(refusal) }
                    }
                )
                try persistenceFence.requireHealthy()
                if result.error == .cancelled { throw CancellationError() }
                // The same refused write three times in a row is the loop every
                // other repeated child call is stopped for.
                if let state = await loop.productionSnapshot(),
                   state.repeatedToolCallStorage?.consecutive == 3 {
                    throw SubagentStuckError.repeated(call: runtimeCall, result: result)
                }
                return result.content
            }
        } else {
            refuseStreamedWrite = nil
        }
        // A delegated child does the parent's acting work: its first pass,
        // which reads the task, plans, and so does the pass after a loop
        // notice; the rest act. Every pass, and a Council role throughout,
        // reasons with the chosen limit.
        let reasoningBudgetKind: (@MainActor @Sendable (Bool, Bool) async -> AgentReasoningBudgetKind?)?
        if request.isOrdinaryDelegation {
            reasoningBudgetKind = { firstPass, _ in
                await loop.takeDelegatedReasoningBudgetKind(firstPass: firstPass)
            }
        } else {
            reasoningBudgetKind = nil
        }
        let actionRecovery = AgentActionRecoveryAuthority(loop: loop, onState: persist,
            checkPersistence: { try persistenceFence.requireHealthy() }, checksToolObligations: !isCouncilReviewRole)
        let repetition = AgentRepetitionAuthority(
            progress: { if let sharedRepetition { return await sharedRepetition.progress() }
                return await loop.productionSnapshot()?.successfulGenerationProgressStorage ?? 0 },
            record: { [weak self] passID, progress, receipt, history in
                let count: Int
                if let sharedRepetition {
                    count = try await sharedRepetition.record(passID, progress, receipt, "")
                    await loop.mirrorRepetitiveGeneration(passID: passID, count: count, history: history,
                        receipt: receipt.trace, onState: persist)
                } else {
                    count = await loop.noteRepetitiveGeneration(passID: passID, startedAtProgress: progress,
                        receipt: receipt.trace, history: history, onState: persist)
                    try self?.recordRepetitionNotice(passID: passID, thread: thread, runID: parentRunID, runtime: runtime,
                                                     reachedLimit: receipt.reachedLimit)
                }
                try persistenceFence.requireHealthy()
                return count
            }, takeInstruction: {
                if let sharedRepetition { return try await sharedRepetition.takeInstruction() }
                let instruction = await loop.takeGenerationRecoveryInstruction(onState: persist)
                try persistenceFence.requireHealthy()
                return instruction
            }, acknowledge: {
                if let sharedRepetition { try await sharedRepetition.acknowledge() }
                else { await loop.acknowledgeGenerationRecovery(onState: persist) }
                try persistenceFence.requireHealthy()
            })
        var system = """
            You are an isolated LLMmini child agent. Complete only the delegated
            task below and return its requested result to the parent.
            \(IsolatedSubagentFinalizationPolicy.explicitOutputFormatInstruction)
            If no explicit output format was requested, return a concise result
            summary. You do not have the parent's transcript. Use only the provided tools and
            permissions and never delegate again.
            Workspace: \(workspaceRoot?.path ?? "none")
            \(repositoryContext)
            """
        if request.isOrdinaryDelegation {
            system += """

                Planning is off for this child. Finish the delegated task, then
                answer with a short report (about 2,000 characters): what you
                did, files changed, commands and their results, and open problems.
                """
        } else {
            system += "\nDo not exceed the assigned step limit."
        }
        if let roleInstructions = request.roleInstructions {
            system += """

                App-selected role instructions:
                \(roleInstructions)

                These instructions shape analysis only. They do not add tools,
                permissions, process access, or authority to modify files.
                """
        }

        do {
            try requireModelContext(persistenceContext, operation: "save subagent start")
            await onState(initialState)
            let summary: String
            if runtime.engine.isGGUFLoaded {
                summary = try await performIsolatedGGUFSubagent(
                    task: request.task,
                    system: system,
                    tools: childSpecs,
                    settings: settings,
                    engine: runtime.engine,
                    stepLimit: request.stepLimit,
                    maximumOutputTokens: request.maximumOutputTokens,
                    forcesDirectAnswer: request.forcesDirectAnswer,
                    disablesThinking: request.disablesThinking,
                    forcesSingleToolFreePass: forcesSingleToolFreePass,
                    diagnostic: { line in await loop.noteDiagnostic(line, onState: { await persist($0) }) },
                    dispatch: dispatch, repetition: repetition, actionRecovery: actionRecovery,
                    reasoningBudgetKind: reasoningBudgetKind
                )
            } else {
                summary = try await performIsolatedMLXSubagent(
                    task: request.task,
                    system: system,
                    tools: childSpecs,
                    settings: settings,
                    engine: runtime.engine,
                    stepLimit: request.stepLimit,
                    maximumOutputTokens: request.maximumOutputTokens,
                    forcesDirectAnswer: request.forcesDirectAnswer,
                    disablesThinking: request.disablesThinking,
                    forcesSingleToolFreePass: forcesSingleToolFreePass,
                    diagnostic: { line in await loop.noteDiagnostic(line, onState: { await persist($0) }) },
                    dispatch: dispatch, repetition: repetition, actionRecovery: actionRecovery,
                    reasoningBudgetKind: reasoningBudgetKind,
                    streamedWriteGuard: childWrites?.check, refuseStreamedWrite: refuseStreamedWrite
                )
            }
            var state = await loop.productionSnapshot() ?? initialState
            let validatesClaims = !isCouncilReviewRole
                && CouncilExecutionPolicy.shouldValidateActionClaims(state: state)
            AgentRuntime.AgentCompletionGate.finish(answer: summary, state: &state,
                includeActionClaims: validatesClaims,
                delegatedVisibleTools: request.isOrdinaryDelegation && !isCouncilReviewRole ? declaredChildToolNames : nil)
            updateOwnedModel(record) {
                $0.runtimeState = state
            }
            updateOwnedModel(record) {
                let missing = state.unconfirmedAtFinishStorage ?? []
                $0.status = missing.isEmpty ? .completed : .incomplete
                $0.lastError = missing.isEmpty ? nil
                    : AgentRuntime.AgentCompletionGate.unconfirmedMessage(missing)
            }
            try requireModelContext(
                persistenceContext,
                operation: "save completed subagent"
            )
            await onState(state)
            let changedPaths = thread.fileCheckpoints.compactMap { checkpoint -> String? in
                let priorDigest = checkpointDigests[checkpoint.id] ?? checkpoint.previousSHA256
                let resultingDigest = checkpoint.resultingSHA256 ?? "deleted"
                return priorDigest != resultingDigest ? checkpoint.relativePath : nil
            }
            return SubagentResult(childID: childID,
                summary: request.isOrdinaryDelegation
                    ? SubagentReportPolicy.summary(answer: summary, state: state,
                                                   changedFilePaths: changedPaths) : summary,
                state: state)
        } catch {
            var state = await loop.productionSnapshot() ?? initialState
            state.errors.append(.init(
                step: state.currentStep,
                message: error.localizedDescription,
                occurredAt: .now
            ))
            state.stopReason = error is CancellationError ? .userCancelled : (error is AgentRepetitionPause ? nil : .failure)
            state.transition(
                to: error is CancellationError ? .cancelled : (error is AgentRepetitionPause ? .recovering : .failed),
                summary: error.localizedDescription,
                stopReason: error is AgentRepetitionPause ? .repetitiveGeneration : nil
            )
            updateOwnedModel(record) {
                $0.runtimeState = state
            }
            updateOwnedModel(record) {
                $0.lastError = error.localizedDescription
            }
            updateOwnedModel(record) {
                $0.status = error is CancellationError ? .cancelled : (error is AgentRepetitionPause ? .pausedResumable : .failed)
            }
            savePersistedContext(failing: "save failed subagent") {
                try saveContext(persistenceContext, operation: "save failed subagent")
            }
            await onState(state)
            if let stuck = error as? SubagentStuckError {
                // A child whose context filled says what it did before that.
                guard case .contextFull = stuck else {
                    return SubagentResult(childID: childID, summary: stuck.report, state: state)
                }
                let changedPaths = thread.fileCheckpoints.compactMap { checkpoint -> String? in
                    let priorDigest = checkpointDigests[checkpoint.id] ?? checkpoint.previousSHA256
                    return priorDigest != (checkpoint.resultingSHA256 ?? "deleted") ? checkpoint.relativePath : nil
                }
                return SubagentResult(childID: childID, summary: SubagentReportPolicy.summary(
                    answer: stuck.report, state: state, changedFilePaths: changedPaths), state: state)
            }
            throw error
        }
    }

    private func performIsolatedMLXSubagent(
        task: String,
        system: String,
        tools: [ToolSpec],
        settings: ChatRunSettings,
        engine: LLMEngine,
        stepLimit: Int,
        maximumOutputTokens: Int?,
        forcesDirectAnswer: Bool,
        disablesThinking: Bool,
        forcesSingleToolFreePass: Bool,
        diagnostic: @escaping @Sendable (String) async -> Void,
        dispatch: @escaping @Sendable (ToolCall) async throws -> String,
        repetition: AgentRepetitionAuthority,
        actionRecovery: AgentActionRecoveryAuthority,
        reasoningBudgetKind: (@MainActor @Sendable (Bool, Bool) async -> AgentReasoningBudgetKind?)? = nil,
        streamedWriteGuard: AgentStreamedWriteGuard? = nil,
        refuseStreamedWrite: (@Sendable (ToolCall, AgentWriteRefusal) async throws -> String)? = nil
    ) async throws -> String {
        let backend = IsolatedMLXAgentTurnAdapter(
            task: task, system: system, tools: tools,
            generationSettings: settings.generationSettings,
            thinkingEnabled: settings.thinkingEnabled,
            reasoningStrength: settings.reasoningStrength,
            maximumOutputTokens: maximumOutputTokens, engine: engine, diagnostic: diagnostic
        )
        return try await AgentTurnDriver.run(
            profile: .child(stepLimit: stepLimit,
                            forcesDirectAnswer: forcesDirectAnswer,
                            disablesThinking: disablesThinking,
                            forcesSingleToolFreePass: forcesSingleToolFreePass),
            adapter: backend.adapter,
            authority: AgentTurnAuthority(dispatch: dispatch, generationProgress: repetition.progress,
                recordRepetition: repetition.record, takeRepetitionInstruction: repetition.takeInstruction,
                acknowledgeRepetitionInstruction: repetition.acknowledge,
                reasoningBudgetKind: reasoningBudgetKind,
                streamedWriteGuard: streamedWriteGuard,
                refuseStreamedWrite: refuseStreamedWrite.map { refuse in
                    { call, refusal in try await refuse(call, refusal) }
                }, actionRecovery: actionRecovery)
        )
    }

    private func performIsolatedGGUFSubagent(
        task: String,
        system: String,
        tools: [ToolSpec],
        settings: ChatRunSettings,
        engine: LLMEngine,
        stepLimit: Int,
        maximumOutputTokens: Int?,
        forcesDirectAnswer: Bool,
        disablesThinking: Bool,
        forcesSingleToolFreePass: Bool,
        diagnostic: @escaping @Sendable (String) async -> Void,
        dispatch: @escaping @Sendable (ToolCall) async throws -> String,
        repetition: AgentRepetitionAuthority,
        actionRecovery: AgentActionRecoveryAuthority,
        reasoningBudgetKind: (@MainActor @Sendable (Bool, Bool) async -> AgentReasoningBudgetKind?)? = nil
    ) async throws -> String {
        let backend = try IsolatedGGUFAgentTurnAdapter(
            task: task, system: system, tools: tools,
            generationSettings: settings.generationSettings,
            thinkingEnabled: settings.thinkingEnabled,
            reasoningStrength: settings.reasoningStrength,
            maximumOutputTokens: maximumOutputTokens, engine: engine, diagnostic: diagnostic
        )
        return try await AgentTurnDriver.run(
            profile: .child(stepLimit: stepLimit,
                            forcesDirectAnswer: forcesDirectAnswer,
                            disablesThinking: disablesThinking,
                            forcesSingleToolFreePass: forcesSingleToolFreePass),
            adapter: backend.adapter,
            authority: AgentTurnAuthority(dispatch: dispatch, generationProgress: repetition.progress,
                recordRepetition: repetition.record, takeRepetitionInstruction: repetition.takeInstruction,
                acknowledgeRepetitionInstruction: repetition.acknowledge,
                reasoningBudgetKind: reasoningBudgetKind, actionRecovery: actionRecovery)
        )
    }
}
