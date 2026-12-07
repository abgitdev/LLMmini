import Foundation
import Observation
import MLXLMCommon
import CryptoKit
import SwiftData
import CoreImage

extension ChatController {

    /// The static floor contains the current full instructions and exact task.
    /// Earlier exchanges remain in the execution transcript, where ordinary
    /// overflow recovery may compact them without changing this floor.
    static func immutableGGUFAgentMessages(from messages: [GGUFChatMessage],
                                          originalPrompt: String) -> [GGUFChatMessage] {
        [GGUFChatMessage(role: "system", content: messages.first(where: { $0.role == "system" })?.content ?? ""),
         GGUFChatMessage(role: "user", content: originalPrompt)]
    }

    /// Tokenization only: no task admission, provider dispatch or generation.
    /// Computer's initial prompt uses the same blocks and catalog as execution.
    /// Project Agent checks a lower bound; project/MCP preparation remains at
    /// its existing authority boundary and every actual pass is checked again.
    func preflightSubmissionContext(prompt: String, thread: ChatThread,
                                    runtime: RuntimeCoordinator) async throws {
        let engine = runtime.engine
        let access = runtime.computerApps.access(for: thread.runtimeDescriptor)
        guard engine.isGGUFLoaded, thread.agentMode || access != nil else { return }
        let settings = ChatRunSettings(thread: thread, model: engine.loadedModel, computerAppAccess: access,
            personaLibrary: appPersonaLibrary)
        let reserve = GenerationPolicy.agentPassMaxTokens(settings.generationSettings.maxTokens, isGGUF: true)
        var system = settings.systemPrompt.trimmingCharacters(in: .whitespacesAndNewlines)
        var tools: [ToolSpec] = []
        if let access, !settings.agentMode {
            let memory = try await runtime.memoryPromptSnapshot(for: thread.runtimeDescriptor,
                selection: PersistentMemorySelection(agentMode: false,
                    agentInstructionsEnabled: settings.agentInstructionsEnabled,
                    userMemoryEnabled: settings.userMemoryEnabled, projectMemoryEnabled: false,
                    projectRootPath: nil), projectPolicy: nil)
            let discoveredSkills = WorkspaceSkillRuntime.snapshot(frozen: nil, hasExistingRunState: false,
                policy: nil, appLibrary: appSkillLibrary)
            let skillBudget = AgentContextBudget.calibrated(modelMaximumTokens: engine.effectiveContextTokens,
                backendSafePrefillTokens: engine.maximumSafePrefillTokens, generationReserveTokens: reserve)
            let skills = try await SkillPromptPolicy.freeze(discoveredSkills, userPrompt: prompt,
                promptAllowance: skillBudget.effectivePromptTokens, count: { await engine.retainedAgentTextTokenCount($0) })
            system = AgentSystemPromptPolicy.computerBase
                + memory.agentInstructionsBlock + memory.memoryContextBlock
                + skills.promptBlock + compactedSessionPromptBlock(for: thread)
                + AgentSystemPromptPolicy.additionalInstructions(system)
                + ThinkingModePolicy.agentResponseInstruction(thinkingEnabled: settings.thinkingEnabled)
                + AgentSystemPromptPolicy.computerAccessInstruction(access)
            tools = try ComputerAppToolProvider.catalog(observationMode: access.observationMode,
                bundleIdentifier: access.bundleIdentifier).specs
            if !skills.availableSkills.isEmpty { tools += FrozenSkillToolProvider.toolSpecs(for: skills) }
            tools = ComputerAppObservationPrompt.toolsForPass(tools, enabled: true, hasObservation: false)
        }
        system += AgentAnswerLanguagePolicy.instruction(AgentAnswerLanguagePolicy.language(for: prompt))
        if !tools.isEmpty {
            system += engine.usesNativeGemmaTools ? GemmaToolProtocol.instructions
                : try GGUFToolProtocol.instructions(for: tools)
        }
        let messages = Self.immutableGGUFAgentMessages(from: [GGUFChatMessage(role: "system", content: system)],
            originalPrompt: prompt.trimmingCharacters(in: .whitespacesAndNewlines))
        let tokens = try await preflightGGUFAgentContext(messages: messages, maximumOutputTokens: reserve,
            reasoningStrength: settings.reasoningStrength,
            toolPrompt: tools.isEmpty ? nil : try GGUFToolProtocol.promptMetadata(for: tools),
            runtime: runtime)
        try Task.checkCancellation()
        if let tokens {
            _ = try GGUFAgentOutputBudgetPolicy.resolve(
                requestedOutputTokens: settings.generationSettings.maxTokens,
                immutablePromptTokens: tokens, contextTokens: engine.effectiveContextTokens)
        }
    }

    /// Presentation-only preprocessing evidence. Keep it before the assistant
    /// in the turn so replay removes the notice with its source attachments.
    func recordMediaPreparationNotice(
        context: ChatRunContext,
        runID: RunSupervisor.RunID,
        runtime: RuntimeCoordinator
    ) async throws {
        guard let notice = await runtime.engine.mediaSafetySummary()?.resizeNotice else { return }
        try Task.checkCancellation()
        guard activeHandle?.id == runID,
              runtime.performIfRunning(runID, {}),
              let user = context.userMessage,
              let assistant = context.assistantMessage else { throw CancellationError() }
        try bindRunMutationOwnership(context)
        let thread = context.thread
        let identifier = runID.uuid.uuidString.lowercased()
        guard !thread.messages.contains(where: {
            $0.isTool && $0.toolName == "media_preparation"
                && $0.toolRunIdentifier == identifier
        }) else { return }

        let midpoint = (user.timestamp.timeIntervalSinceReferenceDate
            + assistant.timestamp.timeIntervalSinceReferenceDate) / 2
        let event = StoredMessage(
            role: "tool",
            content: ChatContentPolicy.boundedFragment(
                notice, maximumBytes: ChatContentPolicy.maxErrorBytes
            ).value,
            timestamp: Date(timeIntervalSinceReferenceDate: midpoint)
        )
        event.toolName = "media_preparation"
        event.toolSummary = String(localized: "Image preparation")
        event.toolOutcomeKindStorage = AgentRuntime.ToolOutcomeKind.succeeded.rawValue
        event.toolRunIdentifier = identifier
        let session = try persistenceSession(thread.modelContext, operation: "save media preparation notice")
        try session.insert(event)
        do {
            try session.mutate([thread, event]) {
                event.thread = thread
                thread.messages.append(event)
            }
            try bindInsertedRuntimeModel(event, in: thread)
            try session.save(operation: "save media preparation notice")
        } catch {
            try session.update(thread) { $0.messages.removeAll { $0 === event } }
            try session.delete(event)
            throw error
        }
    }

    func compactContextIfNeeded(
        settings: ChatRunSettings,
        context: ChatRunContext,
        runID: RunSupervisor.RunID,
        runtime: RuntimeCoordinator,
        projectedPromptTokens: Int? = nil,
        usesStructuredRuntime: Bool
    ) async throws -> Bool {
        let thread = context.thread
        guard settings.automaticCompactionEnabled else { return false }
        let cutoff = thread.compactedThroughTimestamp
        let sourceMessages = thread.sortedMessages.filter { message in
            guard message !== context.userMessage,
                  message !== context.assistantMessage,
                  !(message.isTool && (message.toolName == "media_preparation" || message.toolName == "generation_notice"))
            else { return false }
            return cutoff.map { message.timestamp > $0 } ?? true
        }
        let maximumOutputTokens = min(
            4_096,
            max(512, GenerationPolicy.boundedMaxTokens(
                settings.generationSettings.maxTokens
            ))
        )
        if !usesStructuredRuntime {
            runtime.engine.contextInspection?.setCompactionTrigger(ContextCompactionCountdown.chat(
                window: runtime.engine.effectiveContextTokens, enabled: settings.automaticCompactionEnabled,
                ratio: settings.automaticCompactionTriggerRatio, reservedOutput: maximumOutputTokens,
                sourceMessages: sourceMessages.count))
        }
        let shouldCompact: Bool
        if usesStructuredRuntime, let projectedPromptTokens {
            let budget = AgentContextBudget.calibrated(
                modelMaximumTokens: runtime.engine.effectiveContextTokens,
                backendSafePrefillTokens: runtime.engine.maximumSafePrefillTokens,
                generationReserveTokens: maximumOutputTokens
            )
            shouldCompact = context.forceCompactionBeforeInference
                || budget.requiresCompaction(
                    currentPromptTokens: projectedPromptTokens
                )
        } else {
            shouldCompact = ContextCompactionPolicy.shouldCompact(
                usedTokens: thread.contextTokens,
                contextLimit: runtime.engine.effectiveContextTokens,
                triggerRatio: settings.automaticCompactionTriggerRatio,
                reservedOutputTokens: maximumOutputTokens,
                sourceMessageCount: sourceMessages.count
            )
        }
        let durableAgentState = context.runRecord?.runtimeState
        let hasDurableAgentContext = usesStructuredRuntime
            && durableAgentState.map { state in
                AgentContextEngine.hasMinimumDurableState(state)
                    && (!state.contextState.exchanges.isEmpty || !state.toolHistory.isEmpty)
            } == true
        guard shouldCompact,
              let sourceThrough = sourceMessages.last?.timestamp
                ?? (hasDurableAgentContext
                    ? (cutoff ?? context.userMessage?.timestamp)
                    : nil)
        else { return false }

        if usesStructuredRuntime {
            await checkpointProjectProgressBeforeCompaction(thread: thread)
        }
        let compactionReason = context.forceCompactionBeforeInference
            ? (context.forcedCompactionReason ?? .budgetExceeded)
            : .budgetExceeded

        if usesStructuredRuntime,
           let state = context.runRecord?.runtimeState {
            let progressKey = AgentContextEngine.compactionProgressKey(for: state)
            guard let backoffLevel = context.compactionLoopGuard.register(
                progressKey: progressKey
            ) else {
                throw AgentContinuityError.compactionFailed(
                    "Repeated compaction made no durable task progress; the finite recovery cap stopped the loop."
                )
            }
            context.canonicalRecoveryBackoffLevel = backoffLevel
        }

        if usesStructuredRuntime, let runRecord = context.runRecord {
            updateAgentRunStatus(
                runRecord,
                status: .compacting,
                runtime: runtime
            )
            if let failure = recordContinuityTransition(
                in: runRecord,
                phase: .compacting,
                summary: compactionReason == .compactionFailed
                    ? "Retrying canonical context compaction after a resumable failure"
                    : "Compacting context before the budget is exhausted",
                stopReason: compactionReason
            ) {
                throw failure
            }
            setRunActivity(.text("Compacting context…"))
        }

#if DEBUG
        if usesStructuredRuntime, compactionFaultInjector.consume() {
            throw AgentContinuityError.compactionFailed(
                "Injected compaction failure for deterministic recovery testing."
            )
        }
#endif

        var summary = ""
        var compactionPromptTokens = 0
        var outputTokenCount = 0
        if usesStructuredRuntime,
           let canonicalState = context.runRecord?.runtimeState {
            // Agent continuity is derived from the single durable state. Do
            // not ask the model to author a second transcript snapshot.
            summary = AgentContextEngine.canonicalCompactionSummary(
                for: canonicalState
            )
            compactionPromptTokens = max(
                1,
                projectedPromptTokens ?? canonicalState.tokenUsage
            )
            outputTokenCount = max(1, (summary.utf8.count + 3) / 4)
        } else {
            // Ordinary chat compaction remains a semantic model summary.
            var segments: [String] = []
            var remainingBytes = ChatContentPolicy.maxHistoryBytes
            for message in sourceMessages.reversed() {
                let role = message.isTool
                    ? "tool \(message.toolName ?? "unknown")"
                    : (message.isUser ? "user" : "assistant")
                let compactableContent = message.isTool
                    ? PromptMarkerBoundary.inert(AgentContextEngine.summarizedToolContent(message.content))
                    : AgentToolbox.boundedUTF8(
                        message.chatHistoryContent,
                        maximumBytes: 12 * 1_024
                    )
                guard !compactableContent.isEmpty else { continue }
                let segment = "\n\n[\(role)]\n\(compactableContent)"
                let bytes = segment.utf8.count
                guard bytes <= remainingBytes else { continue }
                segments.append(segment)
                remainingBytes -= bytes
            }
            segments.reverse()
            var transcriptPrefix = "Compact the following verified session state for continuation."
            if let prior = thread.activeCompactionSummary, !prior.isEmpty {
                transcriptPrefix += "\n\n[previous compacted state]\n\(prior)"
            }
            var retainedSegments = segments
            var transcript = transcriptPrefix + retainedSegments.joined()
            guard transcript.utf8.count <= ChatContentPolicy.maxHistoryBytes
                    + ChatContentPolicy.maxSystemPromptBytes
            else { return false }

            // The compaction request itself must fit the model's real
            // single-pass prefill ceiling.
            if runtime.engine.provider?.supportsExactPrefillPreflight == true,
               let safePrefillLimit = runtime.engine.maximumSafePrefillTokens {
                let target = max(512, Int(Double(safePrefillLimit) * 0.90))
                var exactTokens = try await runtime.engine.preflightCompactionContext(
                    transcript: transcript
                )
                while exactTokens > target, !retainedSegments.isEmpty {
                    retainedSegments.removeFirst()
                    transcript = transcriptPrefix + retainedSegments.joined()
                    exactTokens = try await runtime.engine.preflightCompactionContext(
                        transcript: transcript
                    )
                }
                guard exactTokens <= safePrefillLimit else {
                    throw ChatContentLimitError.modelPrefillSafetyLimitExceeded(
                        promptTokens: exactTokens,
                        limit: safePrefillLimit
                    )
                }
            }

            do {
                try await runtime.waitForHeavyOperation()
                if runtime.engine.isGGUFLoaded {
                    let stream = try runtime.engine.ggufStream(
                        messages: [
                            GGUFChatMessage(
                                role: "system",
                                content: "Summarize session state for exact continuation. Preserve goals, constraints, paths, edits, command and test outcomes, blockers, assumptions, and the next step. Return concise Markdown only."
                            ),
                            GGUFChatMessage(role: "user", content: transcript),
                        ],
                        temperature: 0.1,
                        topP: 0.9,
                        maximumOutputTokens: maximumOutputTokens,
                        reasoningStrength: .none
                    )
                    for try await event in stream {
                        try Task.checkCancellation()
                        switch event {
                        case .chunk(let chunk):
                            summary += chunk
                        case .progress:
                            break
                        case .info(let info):
                            compactionPromptTokens = max(0, info.promptTokenCount)
                            outputTokenCount = max(0, info.generationTokenCount)
                        }
                    }
                } else {
                    var normalizer = MLXOutputNormalizer.Stream()
                    let stream: AsyncThrowingStream<Generation, Error>
                    if runtime.engine.isExternalMLXLoaded {
                        var parameters = settings.parameters
                        parameters.maxTokens = maximumOutputTokens
                        parameters.temperature = 0.1
                        let system = "Summarize session state for exact continuation. Preserve goals, constraints, facts, and the next step. Return concise Markdown only."
                        // The summary must also fit the external tokenizer's actual
                        // template. Drop oldest segments before starting generation.
                        let maximum = runtime.engine.effectiveContextTokens ?? 8192
                        while try await runtime.engine.externalPromptTokenCount(messages: [
                            ["role": "system", "content": system], ["role": "user", "content": transcript]],
                            thinkingEnabled: false, reasoningStrength: .none) + maximumOutputTokens > maximum,
                              !retainedSegments.isEmpty {
                            retainedSegments.removeFirst()
                            transcript = transcriptPrefix + retainedSegments.joined()
                        }
                        (_, stream) = try await runtime.engine.externalChatStream(messages: [
                            ["role": "system", "content": system], ["role": "user", "content": transcript]],
                            parameters: parameters, thinkingEnabled: false, reasoningStrength: .none,
                            chat: thread.runtimeDescriptor.identity)
                    } else {
                        stream = try runtime.engine.compactionStream(transcript: transcript,
                            maximumOutputTokens: maximumOutputTokens)
                    }
                    for try await generation in stream {
                        try Task.checkCancellation()
                        switch generation {
                        case .chunk(let chunk):
                            summary += normalizer.consume(chunk)
                        case .toolCall:
                            break
                        case .info(let info):
                            compactionPromptTokens = max(0, info.promptTokenCount)
                            outputTokenCount = max(0, info.generationTokenCount)
                        }
                    }
                    summary += normalizer.finish()
                }
                await runtime.engine.generationFinished()
                // The answer pass follows under the same run clock; without
                // this both passes would report the whole run.
                if let timing = AgentPassTimingScope.current, let recorder = runtime.engine.contextInspection {
                    recorder.finishWallInterval(timing, passID: recorder.currentPassID)
                }
            } catch {
                await runtime.engine.generationFinished()
                if usesStructuredRuntime, !runtime.engine.isModelLoaded {
                    throw AgentContinuityError.modelUnloaded(
                        error.localizedDescription
                    )
                }
                if !(error is CancellationError),
                   usesStructuredRuntime,
                   let runRecord = context.runRecord {
                    updateAgentRunStatus(
                        runRecord,
                        status: .pausedResumable,
                        runtime: runtime
                    )
                    if let failure = recordContinuityTransition(
                        in: runRecord,
                        phase: .recovering,
                        summary: "Automatic context compaction failed",
                        stopReason: .compactionFailed
                    ) {
                        throw failure
                    }
                }
                throw error
            }
        }

        summary = MLXOutputNormalizer.sanitizedText(summary)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        if let thinkingEnd = summary.range(of: "</think>") {
            summary = String(summary[thinkingEnd.upperBound...])
                .trimmingCharacters(in: .whitespacesAndNewlines)
        }
        guard !summary.isEmpty,
              ChatContentPolicy.isWithin(
                summary,
                maximumBytes: ChatContentPolicy.maxUserPromptBytes
              ),
              runtime.performIfRunning(runID, {})
        else {
            throw NSError(
                domain: "ChatController.ContextCompaction",
                code: 1,
                userInfo: [NSLocalizedDescriptionKey:
                    "The local model did not produce a valid continuation summary."]
            )
        }

        guard let modelContext = thread.modelContext else {
            throw CancellationError()
        }
        let previousSummary = thread.activeCompactionSummary
        let previousCutoff = thread.compactedThroughTimestamp
        let previousCount = thread.compactionCount
        let previousTokens = thread.contextTokens
        let compactionSession = try persistenceSession(modelContext, operation: "save context compaction")
        try compactionSession.update(thread) { _ in }
        let record = ContextCompactionRecord(
            sourceThroughTimestamp: sourceThrough,
            summary: summary,
            inputTokenEstimate: compactionPromptTokens,
            outputTokenCount: outputTokenCount
        )
        let event = StoredMessage(
            role: "tool",
            content: "Compacted \(sourceMessages.count) transcript entries into a continuation snapshot."
        )
        event.toolName = "context_compaction"
        event.toolSummary = "Context compacted · recovery preflight pending"
        if let user = context.userMessage,
           let assistant = context.assistantMessage {
            let midpoint = (user.timestamp.timeIntervalSinceReferenceDate
                + assistant.timestamp.timeIntervalSinceReferenceDate) / 2
            event.timestamp = Date(timeIntervalSinceReferenceDate: midpoint)
        }
        try compactionSession.insert(record)
        try compactionSession.insert(event)
        try compactionSession.mutate([thread, record, event]) {
            record.thread = thread
            event.thread = thread
        }
        updateOwnedModel(thread) {
            $0.activeCompactionSummary = summary
        }
        updateOwnedModel(thread) {
            $0.compactedThroughTimestamp = sourceThrough
        }
        updateOwnedModel(thread) {
            $0.compactionCount = previousCount + 1
        }
        // Keep the meter non-zero while recovery rebuilds the exact prompt.
        // The next tokenizer preflight replaces this summary-token count.
        updateOwnedModel(thread) {
            $0.contextTokens = max(1, outputTokenCount)
        }
        do {
            try compactionSession.save(operation: "save context compaction")
        } catch {
            updateOwnedModel(thread) {
                $0.activeCompactionSummary = previousSummary
            }
            updateOwnedModel(thread) {
                $0.compactedThroughTimestamp = previousCutoff
            }
            updateOwnedModel(thread) {
                $0.compactionCount = previousCount
            }
            updateOwnedModel(thread) {
                $0.contextTokens = previousTokens
            }
            try compactionSession.delete(record)
            try compactionSession.delete(event)
            throw error
        }
        runtime.invalidateSession(for: thread.runtimeDescriptor)
        if usesStructuredRuntime, let runRecord = context.runRecord {
            if var state = runRecord.runtimeState {
                var canonicalContext = state.contextState
                canonicalContext.compact(
                    summary: summary,
                    promptTokens: max(1, outputTokenCount),
                    reason: compactionReason
                )
                state.contextState = canonicalContext
                state.contextCompactionCount = thread.compactionCount
                state.tokenUsage = max(1, outputTokenCount)
                state.transition(
                    to: .recovering,
                    summary: "Context compacted; rebuilding canonical Agent state"
                )
                updateOwnedModel(runRecord) {
                    $0.runtimeState = state
                }
            }
            updateAgentRunStatus(
                runRecord,
                status: .recovering,
                runtime: runtime
            )
            try requireModelContext(
                runRecord.modelContext,
                operation: "save compacted agent state"
            )
            context.requiresCanonicalRecovery = true
            context.forceCompactionBeforeInference = false
            context.forcedCompactionReason = nil
        }
        return true
    }

    func compactedSessionPromptBlock(for thread: ChatThread) -> String {
        guard let summary = thread.activeCompactionSummary,
              !summary.isEmpty
        else { return "" }
        return """


            # Compacted session state
            This snapshot replaces only older model context. The original local
            transcript remains available to the user. Continue from this state:
            \(summary)
            """
    }

    struct RehydrationHistory {
        let messages: [Chat.Message]
        let ggufMessages: [GGUFChatMessage]
        let wasTruncated: Bool
        let hasDuplicateTimestamps: Bool
        let containsDocumentContext: Bool
    }

    /// A context-meter reset is a visible state mutation, so fence it to the
    /// exact supervised run just like streamed chunks. A cancelled/stale run
    /// must never erase the selected chat's current meter.
    func beginFullHistoryContextMeter(
        for thread: ChatThread,
        runID: RunSupervisor.RunID,
        runtime: RuntimeCoordinator
    ) throws {
        guard runtime.performIfRunning(runID, {
            updateOwnedModel(thread) {
                $0.contextTokens = ContextMeterPresentation.startingTokenCount(
                    current: thread.contextTokens,
                    source: .rebuiltFullHistory
                )
            }
        }) else {
            throw CancellationError()
        }
    }

    /// Whether the loaded model's next Chat request carries the thought of an
    /// earlier reply. Templates differ (Qwen3.5's drops it, Qwen4's keeps it
    /// unless `preserve_thinking` is false), and the GGUF prompt families decide
    /// in the app. Measured once per package and thinking mode: the same short
    /// conversation is counted by the request's own preflight, with and without
    /// a thought in its earlier reply. Nil while that cannot be measured.
    func chatCarriesEarlierThoughts(engine: LLMEngine, thinkingEnabled: Bool,
                                    reasoningStrength: ReasoningStrength) async throws -> Bool? {
        let key = engine.chatThoughtRetentionKey(thinkingEnabled: thinkingEnabled)
        if let known = engine.chatThoughtRetention[key] { return known }
        let thought = String(repeating: "Checking the earlier step once more before answering. ", count: 8)
        let question = "What is the first step?", answer = "The first step is to read the notes.",
            followUp = "And the second step?"
        func reply(_ withThought: Bool) -> String {
            (withThought ? "<think>\n" + thought + "\n</think>\n\n" : "") + answer
        }
        func count(_ withThought: Bool) async throws -> Int? {
            if engine.isExternalMLXLoaded {
                return try await engine.externalPromptTokenCount(messages: [["role": "user", "content": question],
                    ["role": "assistant", "content": reply(withThought)], ["role": "user", "content": followUp]],
                    thinkingEnabled: thinkingEnabled, reasoningStrength: reasoningStrength)
            }
            if engine.isGGUFLoaded {
                let history = GemmaChatHistoryPolicy.ggufMessages([GGUFChatMessage(role: "user", content: question),
                    GGUFChatMessage(role: "assistant", content: reply(withThought))], isGemma: engine.usesNativeGemmaTools)
                return try await engine.preflightGGUFContext(messages: history + [GGUFChatMessage(role: "user", content: followUp)],
                    maximumOutputTokens: 1, reasoningStrength: reasoningStrength)
            }
            let history = GemmaChatHistoryPolicy.modelMessages([.user(question), .assistant(reply(withThought))],
                isGemma: MLXToolCallFormatPolicy.usesStrictGemmaReader(architecture: engine.loadedModel?.architecture))
            return try await engine.preflightTextContext(messages: history + [.user(followUp)], tools: nil,
                thinkingEnabled: thinkingEnabled, reasoningStrength: reasoningStrength)
        }
        guard let with = try await count(true), let without = try await count(false) else { return nil }
        // The thought is about 80 tokens; a dropped one leaves at most its empty tags.
        let carried = with - without > 16
        engine.chatThoughtRetention[key] = carried
        return carried
    }

    /// The thought tokens of the pass that just ended, as the producer counted
    /// them, when the next request leaves them out; nil when it carries them.
    func droppedReasoningTokens(of passID: UUID?, recorder: ContextInspectionRecorder?, thread: ChatThread,
                                engine: LLMEngine, thinkingEnabled: Bool) -> Int? {
        guard engine.chatDropsEarlierThoughts(thinkingEnabled: thinkingEnabled),
              let recorder, recorder.threadID == thread.id else { return nil }
        let passes = recorder.snapshot.passes
        return (passID.flatMap { id in passes.first { $0.id == id } } ?? passes.last)?.reasoningTokens
    }

    func replaceContextMeter(
        with exactPromptTokenCount: Int,
        for thread: ChatThread,
        runID: RunSupervisor.RunID,
        runtime: RuntimeCoordinator
    ) throws {
        guard runtime.performIfRunning(runID, {
            updateOwnedModel(thread) {
                $0.contextTokens = max(0, exactPromptTokenCount)
            }
        }) else {
            throw CancellationError()
        }
    }

    func rehydrationHistory(
        thread: ChatThread,
        excludingUserMessage userMessage: StoredMessage?,
        excluding assistantMessage: StoredMessage?,
        limit: Int,
        includingCanonicalAgentTools: Bool = false,
        excludingAdditionalMessages: Set<ObjectIdentifier> = [],
        assistantContentOverrides: [ObjectIdentifier: String] = [:],
        ignoringCompactionBoundary: Bool = false
    ) throws -> RehydrationHistory {
        let countLimit = limit > 0
            ? min(limit, ChatContentPolicy.maxHistoryMessages)
            : ChatContentPolicy.maxHistoryMessages
        // A new request supersedes a user pause. Preserve prior observations,
        // but describe that task as history rather than unfinished current work.
        let pausedRecords = thread.runRecords.filter {
            Self.userPauseWasSuperseded($0, in: thread) && $0.parentRunIdentifier == nil
        }
        var assistantContentOverrides = assistantContentOverrides
        let sorted = thread.sortedMessages
        for record in pausedRecords {
            let nextUser = Self.requestAfterUserPause(record, in: thread)
            guard let nextUser,
                  let lastPass = sorted.last(where: {
                      !$0.isUser && !$0.isTool && $0.timestamp >= record.createdAt
                          && $0.timestamp < nextUser.timestamp
                  }) else { continue }
            let identity = ObjectIdentifier(lastPass)
            var text = assistantContentOverrides[identity] ?? lastPass.chatHistoryContent
            for marker in ["_(incomplete — task paused)_", "_(stopped)_", "_(paused)_"] {
                if text.hasSuffix(marker) { text.removeLast(marker.count) }
            }
            assistantContentOverrides[identity] = text.trimmingCharacters(in: .whitespacesAndNewlines)
                + "\n\n[The user paused this earlier task and then sent a new request.]"
        }
        var eligibleCount = 0
        var recent: [(offset: Int, message: StoredMessage)] = []
        var latestUser: (offset: Int, message: StoredMessage)?
        let compactedThrough = ignoringCompactionBoundary ? nil : thread.compactedThroughTimestamp
        // UI request/diff/file previews are deliberately not model history.
        // Only the durable call and matching result can restore an old tool.
        var canonicalTools: [ObjectIdentifier: AgentRuntime.DurableToolExchange] = [:]
        if includingCanonicalAgentTools, let path = thread.projectPath {
            let candidates = thread.sortedMessages.suffix(countLimit).filter { $0.isTool }
            var matches: [ObjectIdentifier: [AgentRuntime.DurableToolExchange]] = [:]
            for record in thread.runRecords where (record.kind == "agent" || record.kind == "agent-resume")
                && record.createdAt < (userMessage?.timestamp ?? .distantFuture) {
                guard let state = record.runtimeState,
                      let root = state.workspaceRootPathStorage,
                      URL(fileURLWithPath: root).standardizedFileURL.path
                        == URL(fileURLWithPath: path).standardizedFileURL.path else { continue }
                for message in candidates where message.timestamp >= record.createdAt {
                    // Only mutation cards have a task ID. Other cards must have
                    // one unambiguous matching canonical call across prior runs.
                    if let task = message.toolTaskIdentifier,
                       UUID(uuidString: task) != record.id { continue }
                    guard let callID = message.toolCallIdentifier.flatMap(UUID.init(uuidString:)) else { continue }
                    for exchange in state.canonicalToolExchanges where exchange.call.id == callID {
                        guard let result = exchange.result,
                              result.callID == callID, result.toolName == exchange.call.name,
                              message.toolName == exchange.call.name else { continue }
                        matches[ObjectIdentifier(message), default: []].append(exchange)
                    }
                }
            }
            for (identity, exchanges) in matches where exchanges.count == 1 {
                canonicalTools[identity] = exchanges[0]
            }
        }

        for (offset, message) in thread.messages.enumerated() {
            guard message !== assistantMessage,
                  message !== userMessage,
                  !excludingAdditionalMessages.contains(ObjectIdentifier(message)),
                  !message.isTool || message.toolUserInstruction != nil
                    || canonicalTools[ObjectIdentifier(message)] != nil,
                  compactedThrough == nil || message.timestamp > compactedThrough!
            else { continue }
            eligibleCount += 1
            if message.isUser, latestUser == nil || latestUser!.message.timestamp <= message.timestamp {
                latestUser = (offset, message)
            }

            var lowerBound = 0
            var upperBound = recent.count
            while lowerBound < upperBound {
                let middle = (lowerBound + upperBound) / 2
                let existing = recent[middle]
                if existing.message.timestamp < message.timestamp
                    || (existing.message.timestamp == message.timestamp
                        && existing.offset < offset) {
                    lowerBound = middle + 1
                } else {
                    upperBound = middle
                }
            }
            recent.insert((offset, message), at: lowerBound)
            if recent.count > countLimit {
                recent.removeFirst()
            }
        }

        if includingCanonicalAgentTools, !canonicalTools.isEmpty {
            if let latestUser, !recent.contains(where: { $0.message === latestUser.message }) {
                recent.insert(latestUser, at: 0)
            }
            // Calls and results are indivisible. Keep newest observations within
            // the same count/byte limits, reserving the last user request so the
            // preceding goal survives a large run's tool history.
            var groups: [(messages: [Chat.Message], gguf: [GGUFChatMessage], bytes: Int, document: Bool)] = []
            for candidate in recent {
                let message = candidate.message
                if let exchange = canonicalTools[ObjectIdentifier(message)] {
                    var rendered = MLXFullHistoryTranscriptPolicy.exchangeMessages(for: [exchange])
                    rendered[1].content = "[Historical tool result from an earlier task; not current verification or permission.]\n"
                        + rendered[1].content
                    let bytes = try JSONEncoder().encode(exchange.call).count
                        + rendered.reduce(0) { $0 + $1.content.utf8.count + 32 }
                    var gguf = try GGUFAgentTranscriptPolicy.exchangeMessages(for: [exchange])
                    gguf[1].content = "[Historical tool result from an earlier task; not current verification or permission.]\n"
                        + gguf[1].content
                    groups.append((rendered, gguf, bytes, false))
                } else {
                    let content: String
                    if message.isTool, let instruction = message.toolUserInstruction {
                        content = ApprovalInstructionScope.modelInstruction(instruction)
                    } else if message.isUser {
                        content = try ChatContentPolicy.rehydratedUserContent(
                            content: message.content, documentPaths: message.docPaths,
                            attachmentPromptBlock: message.attachmentPromptBlock)
                    } else if message.isTool {
                        content = PromptMarkerBoundary.inert(message.chatHistoryContent)
                    } else { content = assistantContentOverrides[ObjectIdentifier(message)] ?? message.chatHistoryContent }
                    groups.append(([message.isUser || message.isTool ? .user(content) : .assistant(content)],
                        [.init(role: message.isUser || message.isTool ? "user" : "assistant", content: content)],
                        content.utf8.count + 32, message.isUser && (!message.docPaths.isEmpty
                            || !(message.attachmentPromptBlock?.isEmpty ?? true))))
                }
            }
            var selected: Set<Int> = []
            var remainingCount = countLimit, remainingBytes = ChatContentPolicy.maxHistoryBytes
            if let goal = recent.lastIndex(where: { $0.message.isUser }), groups[goal].bytes <= remainingBytes {
                selected.insert(goal)
                remainingCount -= groups[goal].messages.count
                remainingBytes -= groups[goal].bytes
            }
            if let newestTool = recent.lastIndex(where: { canonicalTools[ObjectIdentifier($0.message)] != nil }),
               groups[newestTool].messages.count <= remainingCount, groups[newestTool].bytes <= remainingBytes {
                selected.insert(newestTool)
                remainingCount -= groups[newestTool].messages.count
                remainingBytes -= groups[newestTool].bytes
            }
            for index in groups.indices.reversed() where !selected.contains(index) {
                let group = groups[index]
                guard group.messages.count <= remainingCount, group.bytes <= remainingBytes else { continue }
                selected.insert(index)
                remainingCount -= group.messages.count
                remainingBytes -= group.bytes
            }
            let retained = groups.indices.filter { selected.contains($0) }
            let messages = retained.flatMap { groups[$0].messages }
            return RehydrationHistory(messages: messages, ggufMessages: retained.flatMap { groups[$0].gguf },
                wasTruncated: eligibleCount > recent.count || retained.count < groups.count,
                hasDuplicateTimestamps: zip(recent, recent.dropFirst()).contains {
                    $0.message.timestamp == $1.message.timestamp
                }, containsDocumentContext: retained.contains { groups[$0].document })
        }

        let items = try recent.map { candidate in
            let message = candidate.message
            let content: String
            if let instruction = message.toolUserInstruction, message.isTool {
                content = ApprovalInstructionScope.modelInstruction(instruction)
            } else if message.isUser {
                content = try ChatContentPolicy.rehydratedUserContent(
                    content: message.content,
                    documentPaths: message.docPaths,
                    attachmentPromptBlock: message.attachmentPromptBlock
                )
            } else {
                content = assistantContentOverrides[ObjectIdentifier(message)] ?? message.chatHistoryContent
            }
            return ChatContentPolicy.HistoryItem(
                role: message.isUser || message.isTool ? .user : .assistant,
                content: content,
                containsDocumentContext: message.isUser
                    && (!message.docPaths.isEmpty
                        || !(message.attachmentPromptBlock?.isEmpty ?? true))
            )
        }
        let selection = ChatContentPolicy.boundedHistory(
            items,
            requestedLimit: countLimit,
            earlierMessagesWereOmitted: eligibleCount > recent.count
        )
        let duplicateTimestamps = zip(recent, recent.dropFirst()).contains {
            $0.message.timestamp == $1.message.timestamp
        }
        return RehydrationHistory(
            messages: selection.items.map { item in
                item.role == .user
                    ? .user(item.content)
                    : .assistant(item.content)
            },
            ggufMessages: selection.items.map { item in
                GGUFChatMessage(
                    role: item.role == .user ? "user" : "assistant",
                    content: item.content
                )
            },
            wasTruncated: selection.wasTruncated,
            hasDuplicateTimestamps: duplicateTimestamps,
            containsDocumentContext: selection.items.contains {
                $0.containsDocumentContext
            }
        )
    }

    // MARK: - Agent mode

    nonisolated static func attachmentError(_ message: String) -> NSError {
        NSError(domain: "ChatController.AgentAttachments", code: 1,
                userInfo: [NSLocalizedDescriptionKey: message])
    }

    static func attachmentMessageID(_ message: StoredMessage) throws -> String {
        if let identifier = message.attachmentSourceIdentifier { return identifier }
        let encoder = JSONEncoder()
        encoder.outputFormatting = .sortedKeys
        return try encoder.encode(message.persistentModelID).base64EncodedString()
    }

    /// User-selected attachments grant access to these inputs only. They do
    /// not extend the workspace authority of any Agent file or command tool.
    func prepareAgentAttachments(
        context: ChatRunContext,
        runtime: RuntimeCoordinator,
        reusingDocumentPromptBlock: String?
    ) async throws {
        try bindRunMutationOwnership(context)
        guard let record = context.runRecord, let user = context.userMessage else {
            throw CancellationError()
        }
        let frozen = record.runtimeState?.attachmentSnapshotStorage
        let images = frozen?.imageURLs ?? user.imagePaths.map(URL.init(fileURLWithPath:))
        let videos = frozen?.videoURLs ?? user.videoPaths.map(URL.init(fileURLWithPath:))
        let documents = user.docPaths.map(URL.init(fileURLWithPath:))
        guard frozen != nil || !images.isEmpty || !videos.isEmpty || !documents.isEmpty
                || !(reusingDocumentPromptBlock?.isEmpty ?? true) else { return }
        if !images.isEmpty,
           runtime.engine.loadedModel?.capabilities.visionInput != .declared {
            throw Self.attachmentError("The loaded model cannot receive image attachments. Choose a model with Vision support.")
        }
        if !videos.isEmpty,
           runtime.engine.loadedModel?.capabilities.videoInput != .declared {
            throw Self.attachmentError("The loaded model cannot receive video attachments. Choose a model with Video support.")
        }
        let snapshot: AgentAttachmentSnapshot
        if let frozen {
            try await frozen.validateSourcesAsync()
            snapshot = frozen
        } else {
            guard !context.resumesPersistedRun else {
                throw Self.attachmentError("This older task did not preserve its attachment context. Start a new task and attach the files again.")
            }
            setRunActivity(.preparingFiles(.attachments))
            try requireModelContext(user.modelContext, operation: "save attached Agent message")
            snapshot = try await AgentAttachmentSnapshot.capture(
                sourceUserMessageID: Self.attachmentMessageID(user),
                images: images,
                videos: videos,
                documents: documents,
                reusingDocumentPromptBlock: reusingDocumentPromptBlock
            )
            try Task.checkCancellation()
            guard var state = record.runtimeState else { throw CancellationError() }
            state.attachmentSnapshotStorage = snapshot
            updateOwnedModel(record) {
                $0.runtimeState = state
            }
            updateOwnedModel(user) {
                $0.attachmentPromptBlock = snapshot.documentPromptBlock.isEmpty
                    ? nil : snapshot.documentPromptBlock
            }
            try requireModelContext(record.modelContext, operation: "save frozen Agent attachments")
        }
        context.agentAttachments = snapshot
        showUnavailableAttachmentNotice(snapshot, context: context)
        if runtime.engine.isGGUFLoaded { try await prepareGGUFAttachmentMedia(snapshot, context: context) }
    }

    func showUnavailableAttachmentNotice(_ snapshot: AgentAttachmentSnapshot, context: ChatRunContext) {
        guard !snapshot.unavailableMediaNote.isEmpty, !context.attachmentNoticeShown else { return }
        context.attachmentNoticeShown = true
        appendToolCard(name: "attachment_notice", summary: AgentAttachmentSnapshot.unavailableMediaNotice,
            result: AgentAttachmentSnapshot.unavailableMediaNotice, thread: context.thread,
            runIdentifier: context.runRecord?.id)
    }

    private func prepareGGUFAttachmentMedia(_ snapshot: AgentAttachmentSnapshot, context: ChatRunContext) async throws {
        let images = snapshot.availableImages.map(\.url), videos = snapshot.availableVideos.map(\.url)
        if context.agentPreparedImageURLs != images {
            let worker = Task.detached(priority: .userInitiated) {
                try images.map { try BoundedFileReader.completeData(at: $0, maximumBytes: AttachmentPolicy.maxImageBytes) }
            }
            context.agentImageData = try await withTaskCancellationHandler { try await worker.value } onCancel: { worker.cancel() }
            context.agentPreparedImageURLs = images
        }
        if context.agentPreparedVideoURLs != videos {
            if videos.isEmpty { context.agentVideoFrameData = [] }
            else {
                setRunActivity(.preparingFiles(.videoFrames))
                context.agentVideoFrameData = try await GGUFVideoFrameExtractor.extract(from: videos).frameData
            }
            context.agentPreparedVideoURLs = videos
        }
        try await snapshot.validateSourcesAsync()
    }

    /// The latest native observation is RAM-only. It is rendered whole beside
    /// the durable tool transcript, so generic historical-result compaction
    /// cannot turn a current AX index into an index from a different snapshot.
    /// Without one, a launch_app window screenshot takes its place for the
    /// single pass after the launch.
    func computerMLXObservation(context: ChatRunContext, maximumHistoryBytes: Int? = nil,
                                        includesHistory: Bool = true) throws -> Chat.Message? {
        if let response = context.computerObservation {
            return try ComputerAppObservationPrompt.mlxMessage(for: response,
                evidence: includesHistory ? context.computerEvidence : .init(),
                maximumHistoryBytes: maximumHistoryBytes ?? context.computerHistoryPromptBytes)
        }
        return try context.appLaunchObservation?.mlxMessage()
    }

    func computerGGUFObservation(context: ChatRunContext, maximumHistoryBytes: Int? = nil) -> GGUFChatMessage? {
        if let response = context.computerObservation {
            return ComputerAppObservationPrompt.ggufMessage(for: response, evidence: context.computerEvidence,
                maximumHistoryBytes: maximumHistoryBytes ?? context.computerHistoryPromptBytes)
        }
        return context.appLaunchObservation?.ggufMessage
    }

    /// An over-long prompt comes back as its token count, so the caller can
    /// shorten tool results or compact the history and continue. Only Computer
    /// runs did this before ; a coding run failed once its history
    /// outgrew the GGUF window (gemma-4 agentic, 18,900 of 18,432 tokens).
    func preflightGGUFAgentContext(messages: [GGUFChatMessage], maximumOutputTokens: Int,
        reasoningStrength: ReasoningStrength, toolPrompt: GGUFToolPromptMetadata?,
        runtime: RuntimeCoordinator) async throws -> Int? {
        do {
            return try await runtime.engine.preflightGGUFContext(messages: messages,
                maximumOutputTokens: maximumOutputTokens, reasoningStrength: reasoningStrength, toolPrompt: toolPrompt)
        } catch {
            if let tokens = ComputerAppPromptBudgetPolicy.promptTokens(from: error,
                maximumOutputTokens: maximumOutputTokens) { return tokens }
            throw error
        }
    }

    func agentMLXAttachmentMessages(
        _ messages: [Chat.Message], taskIndex: Int, context: ChatRunContext
    ) async throws -> [Chat.Message] {
        guard let snapshot = context.agentAttachments else { return messages }
        try await snapshot.validateSourcesAsync()
        guard messages.indices.contains(taskIndex), messages[taskIndex].role == .user else {
            throw Self.attachmentError("The attached Agent task could not be reconstructed.")
        }
        showUnavailableAttachmentNotice(snapshot, context: context)
        let content = messages[taskIndex].content + snapshot.documentPromptBlock + snapshot.unavailableMediaNote
        guard ChatContentPolicy.isWithin(content, maximumBytes: ChatContentPolicy.maxEffectivePromptBytes) else {
            throw ChatContentLimitError.effectivePromptTooLarge(ChatContentPolicy.maxEffectivePromptBytes)
        }
        var result = messages
        result[taskIndex] = .user(content,
            images: snapshot.availableImages.map { .url($0.url) },
            videos: snapshot.availableVideos.map { .url($0.url) })
        return result
    }

    func agentGGUFAttachmentMessages(
        _ messages: [GGUFChatMessage], taskIndex: Int, context: ChatRunContext
    ) async throws -> [GGUFChatMessage] {
        guard let snapshot = context.agentAttachments else { return messages }
        try await snapshot.validateSourcesAsync()
        guard messages.indices.contains(taskIndex), messages[taskIndex].role == "user" else {
            throw Self.attachmentError("The attached Agent task could not be reconstructed.")
        }
        try await prepareGGUFAttachmentMedia(snapshot, context: context)
        showUnavailableAttachmentNotice(snapshot, context: context)
        guard context.agentImageData.count == snapshot.availableImages.count else {
            throw Self.attachmentError("The attached images could not be prepared for this task.")
        }
        var content = messages[taskIndex].content + snapshot.documentPromptBlock + snapshot.unavailableMediaNote
        if !context.agentPreparedVideoURLs.isEmpty {
            guard !context.agentVideoFrameData.isEmpty else {
                throw Self.attachmentError("The attached video did not produce any readable frames.")
            }
            content += ggufVideoAttachmentNote(context)
        }
        guard ChatContentPolicy.isWithin(content, maximumBytes: ChatContentPolicy.maxEffectivePromptBytes) else {
            throw ChatContentLimitError.effectivePromptTooLarge(ChatContentPolicy.maxEffectivePromptBytes)
        }
        var result = messages
        result[taskIndex] = GGUFChatMessage(role: "user", content: content,
            mediaData: context.agentImageData + context.agentVideoFrameData)
        return result
    }

    /// Refresh the active media turn after every tool call. Preserve text that
    /// transcript compaction or plan delivery may have added to that turn.
    func refreshAgentAttachments(_ messages: [Chat.Message], context: ChatRunContext) async throws -> [Chat.Message] {
        guard let snapshot = context.agentAttachments, !snapshot.unavailableMediaNote.isEmpty else { return messages }
        let paths = Set(snapshot.imageURLs + snapshot.videoURLs)
        guard let index = messages.firstIndex(where: { message in
            message.role == .user && (message.images.contains { if case .url(let url) = $0 { return paths.contains(url) }; return false }
                || message.videos.contains { if case .url(let url) = $0 { return paths.contains(url) }; return false })
        }) else { return messages }
        showUnavailableAttachmentNotice(snapshot, context: context)
        var refreshed = messages
        let content = messages[index].content
        refreshed[index] = .user(content + (content.contains(snapshot.unavailableMediaNote) ? "" : snapshot.unavailableMediaNote),
            images: snapshot.availableImages.map { .url($0.url) }, videos: snapshot.availableVideos.map { .url($0.url) })
        return refreshed
    }

    func refreshAgentAttachments(_ messages: [GGUFChatMessage], context: ChatRunContext) async throws -> [GGUFChatMessage] {
        guard let snapshot = context.agentAttachments, !snapshot.unavailableMediaNote.isEmpty else { return messages }
        let data = context.agentImageData + context.agentVideoFrameData
        guard !data.isEmpty, let index = messages.firstIndex(where: { $0.role == "user" && $0.mediaData == data }) else { return messages }
        var content = messages[index].content
        // Remove the prior app-owned video annotation before regenerating it.
        if !context.agentPreparedVideoURLs.isEmpty {
            content = content.replacingOccurrences(of: ggufVideoAttachmentNote(context), with: "")
        }
        try await prepareGGUFAttachmentMedia(snapshot, context: context)
        showUnavailableAttachmentNotice(snapshot, context: context)
        if !content.contains(snapshot.unavailableMediaNote) { content += snapshot.unavailableMediaNote }
        if !context.agentPreparedVideoURLs.isEmpty { content += ggufVideoAttachmentNote(context) }
        var refreshed = messages
        refreshed[index] = .init(role: "user", content: content, mediaData: context.agentImageData + context.agentVideoFrameData)
        return refreshed
    }

    private func ggufVideoAttachmentNote(_ context: ChatRunContext) -> String {
        "\n\n[Local video preprocessing]\nLLMmini supplied \(context.agentVideoFrameData.count) sampled frames from \(context.agentPreparedVideoURLs.count) video file(s), in attachment and time order. Brief events may be missed; no audio was supplied."
    }

    /// New runs re-read the Folder. The same run, including resume and
    /// compaction re-entry, keeps the frozen snapshot and never consults disk.
    /// A pre-Build-93 resumed state has a nil storage field and freezes empty
    /// so old prompts are not rewritten mid-task.
    func resolveWorkspaceInstructions(
        for context: ChatRunContext,
        policy: WorkspacePathPolicy
    ) throws -> WorkspaceInstructionSnapshot {
        var skipped: [String] = []
        let hasEarlierRuns = context.thread.runRecords.contains { $0 !== context.runRecord }
        let hasEarlierMessages = context.thread.messages.contains {
            $0 !== context.userMessage && $0 !== context.assistantMessage && $0 !== context.currentMessage
        }
        let resolved = try WorkspaceInstructionRuntime.snapshot(
            frozen: context.runRecord?.runtimeState?
                .workspaceInstructionSnapshotStorage,
            hasExistingRunState: context.resumesPersistedRun,
            policy: policy,
            tolerateInvalidAgents: true,
            includeProjectProgress: !hasEarlierRuns && !hasEarlierMessages,
            onSkip: { skipped.append($0) }
        )
        if !skipped.isEmpty {
            if var state = context.runRecord?.runtimeState {
                for diagnostic in skipped { state.noteDiagnostic(diagnostic) }
                updateOwnedModel(context.runRecord) { $0.runtimeState = state }
            }
            for diagnostic in skipped { projectProgressSession?.state?.noteDiagnostic(diagnostic) }
        }
        if context.runRecord?.runtimeState != nil,
           context.runRecord?.runtimeState?.workspaceInstructionSnapshotStorage == nil,
           var state = context.runRecord?.runtimeState
        {
            state.workspaceInstructionSnapshotStorage = resolved
            updateOwnedModel(context.runRecord) {
                $0.runtimeState = state
            }
            try requireModelContext(
                context.runRecord?.modelContext,
                operation: "save frozen workspace instructions"
            )
        }
        return resolved
    }

    /// Available app/project skill metadata and bounded bodies follow the same durable
    /// per-run freeze as workspace instructions. A pre-Build-96 resumed state
    /// freezes empty and never gains disk content mid-task.
    func resolveWorkspaceSkills(
        for context: ChatRunContext,
        policy: WorkspacePathPolicy?,
        userPrompt: String,
        promptAllowance: Int?,
        count: SkillPromptPolicy.TokenCounter
    ) async throws -> WorkspaceSkillSnapshot {
        let frozen = context.runRecord?.runtimeState?
            .workspaceSkillSnapshotStorage
        let hasExistingRunState = context.resumesPersistedRun
        var resolved = WorkspaceSkillRuntime.snapshot(
            frozen: frozen, hasExistingRunState: hasExistingRunState,
            policy: policy, appLibrary: appSkillLibrary
        )
        if !hasExistingRunState, frozen == nil {
            let preferred = policy.flatMap(AgentLanguageGuidePolicy.entries(in:))
                .map(AgentLanguageGuidePolicy.rankedLanguages(in:))?.prefix(AgentLanguageGuidePolicy.maximumGuides).map(\.skillName) ?? []
            resolved.resourceRootsStorage = WorkspaceSkillRuntime.resourceRoots(in: resolved, policy: policy, appLibrary: appSkillLibrary)
            resolved = try await SkillPromptPolicy.freeze(resolved, userPrompt: userPrompt,
                promptAllowance: promptAllowance, preferredNames: preferred, count: count)
        } else if let index = resolved.indexStorage {
            // Preserve frozen text on Resume/model handoff; refuse a changed
            // tokenizer that can no longer honor the original hard budget.
            try await SkillPromptPolicy.validateFrozenIndex(index, count: count)
        }
        if context.runRecord?.runtimeState != nil,
           context.runRecord?.runtimeState?.workspaceSkillSnapshotStorage == nil,
           var state = context.runRecord?.runtimeState
        {
            state.workspaceSkillSnapshotStorage = resolved
            updateOwnedModel(context.runRecord) {
                $0.runtimeState = state
            }
            try requireModelContext(
                context.runRecord?.modelContext,
                operation: "save frozen workspace skills"
            )
        }
        return resolved
    }

    /// The newest user turn the history of this run is built from, matching
    /// `rehydrationHistory`: text messages only, after the compaction boundary.
    static func latestHistoryUserTurn(
        in thread: ChatThread,
        excludingUserMessage userMessage: StoredMessage?,
        excluding assistantMessage: StoredMessage
    ) -> (timestamp: Date, content: String)? {
        let compactedThrough = thread.compactedThroughTimestamp
        return thread.messages
            .filter { message in
                message.isUser && message !== userMessage && message !== assistantMessage
                    && (compactedThrough == nil || message.timestamp > compactedThrough!)
            }
            .max { $0.timestamp < $1.timestamp }
            .map { ($0.timestamp, $0.content) }
    }
}
