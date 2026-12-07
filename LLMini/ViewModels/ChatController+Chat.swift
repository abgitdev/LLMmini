import Foundation
import Observation
import MLXLMCommon
import CryptoKit
import SwiftData
import CoreImage

/// Only immutable CIImage graphs cross this worker boundary; the foreign
/// UserInput.Image enum also has mutable tensor cases and is not Sendable.
private struct PreparedChatImage: @unchecked Sendable {
    let image: CIImage
    init(_ url: URL) throws {
        guard case .ciImage(let image) = try BoundedMLXMediaProcessor.imageSnapshot(at: url) else {
            throw MLXMediaSafetyError.invalidImage
        }
        self.image = image
    }
}

extension ChatController {

    /// Regenerates the latest completed assistant response by removing its
    /// originating user turn and any tool/continuation cards that followed it,
    /// then submitting an identical fresh turn. The original transcript is
    /// restored if a new run cannot start.
    @discardableResult
    func regenerateLastResponse(
        in thread: ChatThread,
        runtime: RuntimeCoordinator
    ) -> Bool {
        guard !isGenerating else { return false }
        guard let assistant = thread.sortedMessages.last,
              let user = ConversationTurnPolicy.userForRegeneratingLastResponse(
                assistant,
                in: thread
              )
        else { return false }

        return replay(
            userMessage: user,
            replacementPrompt: user.content,
            in: thread,
            runtime: runtime
        )
    }

    func canContinueResponse(_ message: StoredMessage, in thread: ChatThread) -> Bool {
        !isGenerating && message.chatOutputLimitStorage != nil && !thread.agentMode
            && !thread.councilEnabled && thread.comparisonEnabledStorage != true
            && ConversationTurnPolicy.userForRegeneratingLastResponse(message, in: thread) != nil
    }

    @discardableResult
    func continueResponse(_ message: StoredMessage, in thread: ChatThread, runtime: RuntimeCoordinator) -> Bool {
        guard canContinueResponse(message, in: thread) else { return false }
        // A new user turn keeps the interrupted response visible. Rebuild from
        // its answer projection rather than replaying a truncated thought/cache.
        runtime.engine.invalidateSession(for: thread.runtimeDescriptor)
        return send(prompt: String(localized: "Continue"), images: [], videos: [], docs: [], thread: thread, runtime: runtime)
    }

    func canRegenerate(_ message: StoredMessage, in thread: ChatThread) -> Bool {
        !isGenerating
            && ConversationTurnPolicy.userForRegeneratingLastResponse(message, in: thread) != nil
    }

    func canEdit(_ message: StoredMessage, in thread: ChatThread) -> Bool {
        guard !isGenerating,
              message.isUser,
              message.thread === thread
        else { return false }
        return ConversationTurnPolicy.isLatestUser(message, in: thread)
    }

    /// Replaces a user turn and all later transcript entries with a newly
    /// generated turn. This deliberately invalidates the in-memory KV session:
    /// it may contain the removed wording or tool results.
    @discardableResult
    func editAndRegenerate(
        _ message: StoredMessage,
        replacementPrompt: String,
        in thread: ChatThread,
        runtime: RuntimeCoordinator
    ) -> Bool {
        guard canEdit(message, in: thread) else { return false }
        let trimmed = replacementPrompt.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty,
              ChatContentPolicy.isWithin(
                trimmed,
                maximumBytes: ChatContentPolicy.maxUserPromptBytes
              )
        else { return false }
        return replay(
            userMessage: message,
            replacementPrompt: trimmed,
            in: thread,
            runtime: runtime
        )
    }

    // MARK: - Normal chat

    private func persistKnowledgeReference(_ pass: KnowledgePreparedPass, assistant: StoredMessage,
        runID: RunSupervisor.RunID, runtime: RuntimeCoordinator) throws {
        guard runtime.runSupervisor.performIfRunning(runID, {}), pass.receipt.runID == runID.uuid,
              assistant.thread?.runtimeDescriptor.identity.threadID == pass.receipt.threadID else { throw KnowledgeError.stale }
        let data = try KnowledgeHash.encode(KnowledgeCitationReference(receipt: pass.receipt))
        guard data.count <= 32_768 else { throw KnowledgeError.bounds }
        let session = try persistenceSession(assistant.modelContext, operation: "save Knowledge source labels")
        let previous = assistant.knowledgeCitationData
        try session.update(assistant) { $0.knowledgeCitationData = data }
        do { try session.save(operation: "save Knowledge source labels") }
        catch { try session.update(assistant) { $0.knowledgeCitationData = previous }; throw error }
    }

    func performChatRun(
        prompt: String,
        images: [URL],
        videos: [URL],
        docs: [URL],
        reusingAttachmentPromptBlock: String?,
        settings: ChatRunSettings,
        context: ChatRunContext,
        runID: RunSupervisor.RunID,
        runtime: RuntimeCoordinator
    ) async throws {
        let timing = AgentPassTiming()
        try await AgentPassTimingScope.$current.withValue(timing) {
            defer {
                let wall = timing.advance()
                let recorder = runtime.engine.contextInspection
                recorder?.recordWallTime(wall, passID: recorder?.currentPassID)
            }
            try await performTimedChatRun(prompt: prompt, images: images, videos: videos, docs: docs,
                reusingAttachmentPromptBlock: reusingAttachmentPromptBlock, settings: settings,
                context: context, runID: runID, runtime: runtime)
        }
    }

    private func performTimedChatRun(
        prompt: String,
        images: [URL],
        videos: [URL],
        docs: [URL],
        reusingAttachmentPromptBlock: String?,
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
        let engine = runtime.engine

        _ = try await compactContextIfNeeded(
            settings: settings,
            context: context,
            runID: runID,
            runtime: runtime,
            projectedPromptTokens: thread.contextTokens,
            usesStructuredRuntime: false
        )

        let attachmentsBlock: String
        if let reusingAttachmentPromptBlock {
            guard FileTextExtractor.isValidPromptBlock(reusingAttachmentPromptBlock) else {
                throw ChatContentLimitError.invalidAttachmentPromptBlock
            }
            attachmentsBlock = reusingAttachmentPromptBlock
        } else {
            attachmentsBlock = try await FileTextExtractor.promptBlock(for: docs)
        }
        try Task.checkCancellation()
        let effectivePrompt = prompt + attachmentsBlock
        guard ChatContentPolicy.isWithin(
            effectivePrompt,
            maximumBytes: ChatContentPolicy.maxEffectivePromptBytes
        ) else {
            throw ChatContentLimitError.effectivePromptTooLarge(
                ChatContentPolicy.maxEffectivePromptBytes
            )
        }
        if !attachmentsBlock.isEmpty {
            guard let userMessage = context.userMessage,
                  let modelContext = thread.modelContext
            else { throw CancellationError() }
            let previousSnapshot = userMessage.attachmentPromptBlock
            updateOwnedModel(userMessage) { $0.attachmentPromptBlock = attachmentsBlock }
            do {
                try saveContext(modelContext, operation: "save document attachment context")
            } catch {
                updateOwnedModel(userMessage) { $0.attachmentPromptBlock = previousSnapshot }
                throw NSError(
                    domain: "ChatController.Attachments",
                    code: 2,
                    userInfo: [NSLocalizedDescriptionKey:
                        "LLMmini could not save the document context locally. Reattach the document and try again."]
                )
            }
        }
        let historySelection = try rehydrationHistory(
            thread: thread,
            excludingUserMessage: context.userMessage,
            excluding: assistantMessage,
            limit: settings.historyLimit
        )
        if historySelection.wasTruncated || thread.sortedMessages.contains(where: { $0.chatOutputLimitStorage == "reasoning" }) {
            // A cached session would otherwise retain history that the hard
            // byte/count policy deliberately dropped.
            engine.invalidateSession(for: thread.runtimeDescriptor)
        }
        let history = GemmaChatHistoryPolicy.modelMessages(historySelection.messages,
            isGemma: !engine.isGGUFLoaded && !engine.isExternalMLXLoaded
                && MLXToolCallFormatPolicy.usesStrictGemmaReader(architecture: engine.loadedModel?.architecture))

        let projectPolicy: WorkspacePathPolicy?
        if settings.projectContextEnabled,
           let projectPath = settings.projectPath {
            projectPolicy = try await runtime.memoryStore.projectPolicy(
                for: projectPath
            )
        } else {
            projectPolicy = nil
        }
        let memorySnapshot = try await runtime.memoryPromptSnapshot(
            for: thread.runtimeDescriptor,
            selection: settings.memorySelection,
            projectPolicy: projectPolicy
        )
        try Task.checkCancellation()
        engine.refreshMemorySessionIfNeeded(
            for: thread.runtimeDescriptor,
            signature: memorySnapshot.signature
        )

        engine.contextInspection?.attribute([
            .init(text: settings.systemPrompt, kind: .system, source: .owner, originalBytes: settings.systemPrompt.utf8.count),
            .init(text: memorySnapshot.promptBlock, kind: .memory, source: .memory),
            .init(text: compactedSessionPromptBlock(for: thread), kind: .history, source: .memory, shortened: thread.compactionCount > 0),
            .init(text: attachmentsBlock, kind: .knowledge, source: .project, role: "user")
        ], omittedHistoryMessages: max(0, thread.sortedMessages.filter {
            $0 !== context.userMessage && $0 !== assistantMessage
        }.count - history.count))
        var instructions = settings.systemPrompt
        instructions += memorySnapshot.promptBlock
        instructions += compactedSessionPromptBlock(for: thread)
        instructions += ThinkingModePolicy.responseInstruction(
            thinkingEnabled: settings.thinkingEnabled
        )

        var folderSignature: String?
        if settings.projectContextEnabled,
           let path = settings.projectPath,
           !path.isEmpty {
            try Task.checkCancellation()
            let projectSnapshot: ProjectContext.Snapshot
            if let projectPolicy {
                projectSnapshot = try await ProjectContext.snapshot(
                    policy: projectPolicy,
                    query: prompt
                )
            } else {
                projectSnapshot = try await ProjectContext.snapshot(
                    rootPath: path,
                    query: prompt
                )
            }
            try Task.checkCancellation()
            engine.contextInspection?.attribute([
                .init(text: projectSnapshot.promptBlock, kind: .repository, source: .project)
            ])
            folderSignature = projectSnapshot.signature
            engine.refreshFolderSessionIfNeeded(
                for: thread.runtimeDescriptor,
                signature: projectSnapshot.signature
            )
            instructions += """


                The user is working in the project folder below. Read its files to answer                 questions and write code that fits the project.

                You CAN save files into the project folder: when the user asks you to                 create or save a file, output it as a code block whose fence info string                 is save:<relative path>, for example:

                ```save:utils/helpers.py
                def greet():
                    return "hi"
                ```

                The app shows an explicit Save button for these blocks; it does not write                 them automatically. Use save: ONLY when the user wants a file prepared for                 saving, and use normal code fences for examples and explanations.
                \(projectSnapshot.promptBlock)
                """
        }

        guard ChatContentPolicy.isWithin(
            instructions,
            maximumBytes: ChatContentPolicy.maxInstructionsBytes
        ) else {
            throw ChatContentLimitError.instructionsTooLarge(
                ChatContentPolicy.maxInstructionsBytes
            )
        }

        try Task.checkCancellation()
        var knowledgePass = try await knowledge?.prepare(thread.runtimeDescriptor.identity, runID, prompt, !attachmentsBlock.isEmpty)
        try Task.checkCancellation()
        let initialKnowledgeBlock = try knowledgePass?.receipt.sourceBlock
        let instructionsWithoutKnowledge = instructions
        if let pass = knowledgePass {
            guard (engine.usesManagedTextGeneration || pass.receipt.backend == .lexical), images.isEmpty, videos.isEmpty, docs.isEmpty,
                  reusingAttachmentPromptBlock == nil || reusingAttachmentPromptBlock?.isEmpty == true else {
                throw ManagedModelMemoryError.textOnly
            }
            let sourceBlock = try pass.receipt.sourceBlock
            engine.contextInspection?.attribute([.init(text: sourceBlock, kind: .knowledge, source: .project)])
            instructions = instructionsWithoutKnowledge + "\n\n" + sourceBlock
            engine.invalidateSession(for: thread.runtimeDescriptor)
        }
        let automaticOutput = settings.generationSettings.maxTokens <= 0
        var maximumOutputTokens = automaticOutput ? 1 : GenerationPolicy.boundedMaxTokens(settings.generationSettings.maxTokens)
        let reservedOutputTokens = 1
        var parameters = settings.parameters
        func resolveOutput(_ count: Int?) throws {
            parameters.maxTokens = try GenerationPolicy.chatOutputLimit(requested: settings.generationSettings.maxTokens,
                promptTokens: count ?? 0, contextTokens: count == nil ? nil : engine.effectiveContextTokens)
            maximumOutputTokens = parameters.maxTokens ?? 0
        }
        let requiresExternalContextPreflight = !attachmentsBlock.isEmpty
            || historySelection.containsDocumentContext
        // Build the exact current user message once, before either the
        // context preflight or the stream. A text-only model deliberately gets
        // empty media arrays just as it does in `streamDetails` below.
        let supportsImages = engine.loadedModel?.capabilities.visionInput == .declared
        let supportsVideo = engine.loadedModel?.capabilities.videoInput == .declared
        let imageInputs: [UserInput.Image]
        if !supportsImages {
            imageInputs = []
        } else if engine.isGGUFLoaded {
            imageInputs = images.map { .url($0) }
        } else {
            // Freeze the actual bytes once for both preparation passes. An
            // external file change must not replace what passed preflight.
            let worker = Task.detached(priority: .userInitiated) { try images.map(PreparedChatImage.init) }
            let snapshots = try await withTaskCancellationHandler { try await worker.value } onCancel: { worker.cancel() }
            imageInputs = snapshots.map { .ciImage($0.image) }
        }
        let videoInputs: [UserInput.Video] = supportsVideo
            ? videos.map { .url($0) }
            : []
        if requiresExternalContextPreflight,
           let attachmentError = try await AttachmentPolicy.validationError(
                images: images,
                videos: videos,
                // Immutable replay snapshots deliberately never re-open an
                // old document path. Images/videos are still revalidated
                // before `prepare` reads them.
                documents: reusingAttachmentPromptBlock == nil ? docs : []
           ) {
            throw NSError(
                domain: "ChatController.Attachments",
                code: 3,
                userInfo: [NSLocalizedDescriptionKey: attachmentError]
            )
        }
        // A prior Agent turn can leave tool-call and result tokens in a
        // live ChatSession although tool cards are intentionally not part of
        // the user-visible history. Prior visual turns are likewise restored
        // as bounded text only. Rebuild before an exact document preflight so
        // the cache that will generate next exactly matches the messages
        // tokenized below.
        if requiresExternalContextPreflight,
           ChatContentPolicy.requiresSessionResetForExactDocumentPreflight(
                messages: thread.sortedMessages,
                excludingUserMessage: context.userMessage,
                excludingAssistantMessage: assistantMessage
           ) {
            engine.invalidateSession(for: thread.runtimeDescriptor)
        }
        // Once per package: whether the meter keeps a finished reply's thought.
        _ = try? await chatCarriesEarlierThoughts(engine: engine, thinkingEnabled: settings.thinkingEnabled,
            reasoningStrength: settings.reasoningStrength)
        try Task.checkCancellation()
        if engine.isExternalMLXLoaded {
            guard images.isEmpty, videos.isEmpty, knowledgePass == nil else {
                throw RuntimeCoordinator.LoadError.failed(ExternalMLXEngine.textChatOnly)
            }
            var messages = historySelection.ggufMessages.map { ["role": $0.role, "content": $0.content] }
            if !instructions.isEmpty { messages.insert(["role": "system", "content": instructions], at: 0) }
            messages.append(["role": "user", "content": effectivePrompt])
            try await runtime.waitForHeavyOperation()
            try beginFullHistoryContextMeter(for: thread, runID: runID, runtime: runtime)
            let exactCount = try await engine.externalPromptTokenCount(messages: messages,
                thinkingEnabled: settings.thinkingEnabled, reasoningStrength: settings.reasoningStrength)
            try resolveOutput(exactCount)
            let (count, stream) = try await engine.externalChatStream(messages: messages,
                parameters: parameters, thinkingEnabled: settings.thinkingEnabled,
                reasoningStrength: settings.reasoningStrength, chat: thread.runtimeDescriptor.identity)
            try replaceContextMeter(with: count, for: thread, runID: runID, runtime: runtime)
            try await consume(stream, settings: settings, context: context, runID: runID, runtime: runtime,
                generationMeasurement: ModelGenerationMeasurement(), firstPromptAlreadyIncluded: true,
                producer: .engineNormalized)
            return
        }
        if engine.isGGUFLoaded {
            guard videos.isEmpty || supportsVideo else {
                throw NSError(
                    domain: "ChatController.GGUF",
                    code: 1,
                    userInfo: [NSLocalizedDescriptionKey:
                        "The loaded GGUF package does not declare a supported video-frame input path."]
                )
            }
            let videoFrames = videos.isEmpty
                ? nil
                : try await GGUFVideoFrameExtractor.extract(from: videos)
            let videoFrameData = videoFrames?.frameData ?? []
            let ggufPrompt: String
            if videoFrameData.isEmpty {
                ggufPrompt = effectivePrompt
            } else {
                ggufPrompt = effectivePrompt + """


                    [Local video preprocessing]
                    LLMmini uniformly sampled \(videoFrameData.count) ordered frames from \(videos.count) attached video file(s). Interpret them in attachment order as a temporal sequence.
                    """
            }
            // Gemma 4 on GGUF: the same history policy as on MLX, for the prompt
            // and for every preflight that counts it.
            let ggufHistory = GemmaChatHistoryPolicy.ggufMessages(historySelection.ggufMessages,
                isGemma: engine.usesNativeGemmaTools)
            var messages: [GGUFChatMessage] = []
            if !instructions.isEmpty {
                messages.append(GGUFChatMessage(role: "system", content: instructions))
            }
            messages.append(contentsOf: ggufHistory)
            messages.append(GGUFChatMessage(
                role: "user",
                content: ggufPrompt,
                mediaPaths: images.map(\.path),
                mediaData: videoFrameData
            ))
            let exactPromptTokenCount: Int?
            if knowledgePass != nil {
                let fitted = try await KnowledgePromptFitter.fit(initial: knowledgePass!, baseInstructions: instructionsWithoutKnowledge) { candidate in
                    let rows = [GGUFChatMessage(role: "system", content: candidate)]
                        + ggufHistory + [GGUFChatMessage(role: "user", content: effectivePrompt)]
                    guard let count = try await engine.preflightGGUFContext(messages: rows,
                        maximumOutputTokens: 1, reasoningStrength: settings.reasoningStrength) else { throw KnowledgeError.unavailable }
                    return try KnowledgePromptFitter.requireFits(count: count, outputTokens: reservedOutputTokens, contextTokens: engine.effectiveContextTokens)
                }
                knowledgePass = fitted.pass; instructions = fitted.instructions; exactPromptTokenCount = fitted.promptTokens
                engine.contextInspection?.attribute([.init(text: try fitted.pass.receipt.sourceBlock,
                    kind: .knowledge, source: .project, originalBytes: initialKnowledgeBlock?.utf8.count,
                    shortened: try fitted.pass.receipt.sourceBlock != initialKnowledgeBlock)])
                messages = [GGUFChatMessage(role: "system", content: instructions)]
                    + ggufHistory + [GGUFChatMessage(role: "user", content: effectivePrompt)]
                try persistKnowledgeReference(fitted.pass, assistant: assistantMessage, runID: runID, runtime: runtime)
            } else {
                exactPromptTokenCount = try await engine.preflightGGUFContext(messages: messages,
                    maximumOutputTokens: 1, reasoningStrength: settings.reasoningStrength)
            }
            try Task.checkCancellation()
            // GGUFRuntime deliberately clears llama.cpp's KV state for every
            // bounded full-history prompt, so this report replaces rather than
            // extends the previous turn's meter value. It is reset only now:
            // while the prompt is counted the meter keeps the conversation's size.
            try beginFullHistoryContextMeter(
                for: thread,
                runID: runID,
                runtime: runtime
            )
            if let exactPromptTokenCount {
                if case let .exceeds(requiredTokens, limit) = ContextBudgetPolicy.decision(
                    promptTokens: exactPromptTokenCount,
                    reservedOutputTokens: reservedOutputTokens,
                    contextLimit: engine.effectiveContextTokens
                ) {
                    throw ChatContentLimitError.contextWindowExceeded(
                        requiredTokens: requiredTokens,
                        limit: limit
                    )
                }
                try replaceContextMeter(
                    with: exactPromptTokenCount,
                    for: thread,
                    runID: runID,
                    runtime: runtime
                )
            }
            try resolveOutput(exactPromptTokenCount)
#if DEBUG
            try engine._bindRealManagedProducerRunForTesting(chat: thread.runtimeDescriptor.identity, runID: runID.uuid)
#endif
            let generationMeasurement = ModelGenerationMeasurement()
            try await runtime.waitForHeavyOperation()
            let stream = try engine.ggufStream(
                messages: messages,
                temperature: Double(GenerationPolicy.boundedTemperature(
                    settings.generationSettings.temperature
                )),
                topP: Double(GenerationPolicy.boundedTopP(
                    settings.generationSettings.topP
                )),
                topK: GenerationPolicy.boundedTopK(
                    settings.generationSettings.topK
                ),
                sampling: parameters,
                maximumOutputTokens: maximumOutputTokens,
                reasoningStrength: settings.reasoningStrength,
                chatIdentity: thread.runtimeDescriptor.identity,
                // One thought of a reply, as in an Agent step (D3).
                reasoningBudget: engine.chatReasoningBudget(thinkingEnabled: settings.reasoningStrength != .none,
                    reasoningStrength: settings.reasoningStrength),
                validatePreparedInput: knowledgePass?.validatePreparedInput,
                validateSourceImmediatelyBeforeDispatch: knowledgePass?.validateSourceImmediatelyBeforeDispatch
            )
            try await consumeGGUF(
                stream,
                settings: settings,
                context: context,
                runID: runID,
                runtime: runtime,
                generationMeasurement: generationMeasurement,
                firstPromptAlreadyIncluded: exactPromptTokenCount != nil
            )
            return
        }
        let preflightMessages = ChatContentPolicy.contextPreflightMessages(
            instructions: instructions,
            history: history,
            prompt: effectivePrompt,
            images: imageInputs,
            videos: videoInputs
        )
        let exactPromptTokenCount: Int
        if let pass = knowledgePass {
            let fitted = try await KnowledgePromptFitter.fit(initial: pass, baseInstructions: instructionsWithoutKnowledge) { candidate in
                let rows = ChatContentPolicy.contextPreflightMessages(instructions: candidate,
                    history: history, prompt: effectivePrompt, images: [], videos: [])
                let count = try await engine.preflightTextContext(messages: rows, tools: nil,
                    thinkingEnabled: settings.thinkingEnabled, reasoningStrength: settings.reasoningStrength)
                return try KnowledgePromptFitter.requireFits(count: count, outputTokens: reservedOutputTokens, contextTokens: engine.effectiveContextTokens)
            }
            knowledgePass = fitted.pass; instructions = fitted.instructions; exactPromptTokenCount = fitted.promptTokens
                engine.contextInspection?.attribute([.init(text: try fitted.pass.receipt.sourceBlock,
                    kind: .knowledge, source: .project, originalBytes: initialKnowledgeBlock?.utf8.count,
                    shortened: try fitted.pass.receipt.sourceBlock != initialKnowledgeBlock)])
            try persistKnowledgeReference(fitted.pass, assistant: assistantMessage, runID: runID, runtime: runtime)
        } else {
            exactPromptTokenCount = try await engine.preflightTextContext(messages: preflightMessages,
                tools: nil, thinkingEnabled: settings.thinkingEnabled, reasoningStrength: settings.reasoningStrength)
        }
        try Task.checkCancellation()
        try enforceMLXPrefillSafety(
            promptTokens: exactPromptTokenCount,
            engine: engine
        )
        if case let .exceeds(requiredTokens, limit) = ContextBudgetPolicy.decision(
            promptTokens: exactPromptTokenCount,
            reservedOutputTokens: reservedOutputTokens,
            contextLimit: engine.effectiveContextTokens
        ) {
            throw ChatContentLimitError.contextWindowExceeded(
                requiredTokens: requiredTokens,
                limit: limit
            )
        }
        try resolveOutput(exactPromptTokenCount)
        if !imageInputs.isEmpty || !videoInputs.isEmpty {
            try await recordMediaPreparationNotice(
                context: context, runID: runID, runtime: runtime
            )
        }
        let isDocumentsMode = (try ChatModelChoice.decode(thread.modelChoiceData))?.use == .retrievalText
        if engine.usesManagedTextGeneration || knowledgePass != nil || isDocumentsMode {
            guard images.isEmpty, videos.isEmpty,
                  docs.isEmpty || !attachmentsBlock.isEmpty else { throw ManagedModelMemoryError.textOnly }
            try beginFullHistoryContextMeter(for: thread, runID: runID, runtime: runtime)
            try replaceContextMeter(with: exactPromptTokenCount, for: thread, runID: runID, runtime: runtime)
            engine.noteMemorySignature(memorySnapshot.signature, for: thread.runtimeDescriptor)
            try Task.checkCancellation()
#if DEBUG
            try engine._bindRealManagedProducerRunForTesting(chat: thread.runtimeDescriptor.identity, runID: runID.uuid)
#endif
            let measurement = ModelGenerationMeasurement()
            var stream: AsyncThrowingStream<Generation, Error>?
            do {
                if engine.usesManagedTextGeneration {
                    stream = try await engine.managedTextPassStream(
                        chat: thread.runtimeDescriptor.identity, system: instructions,
                        messages: history + [.user(effectivePrompt)], parameters: parameters,
                        thinkingEnabled: settings.thinkingEnabled, reasoningStrength: settings.reasoningStrength,
                        validatePreparedInput: knowledgePass?.validatePreparedInput,
                        validateSourceImmediatelyBeforeDispatch: knowledgePass?.validateSourceImmediatelyBeforeDispatch)
                } else {
                    stream = try await engine.fullHistoryChatPassStream(system: instructions,
                        messages: history + [.user(effectivePrompt)], parameters: parameters,
                        thinkingEnabled: settings.thinkingEnabled, reasoningStrength: settings.reasoningStrength,
                        validatePreparedInput: knowledgePass?.validatePreparedInput,
                        validateSourceImmediatelyBeforeDispatch: knowledgePass?.validateSourceImmediatelyBeforeDispatch)
                }
                try await consume(stream!, settings: settings, context: context, runID: runID,
                    runtime: runtime, generationMeasurement: measurement, firstPromptAlreadyIncluded: true,
                    producer: .engineNormalized)
                stream = nil
                await engine.finishAgentPass(cancel: false)
                try Task.checkCancellation()
            } catch {
                stream = nil
                await engine.finishAgentPass(cancel: true)
                throw error
            }
            return
        }

        // Automatic is resolved against this exact full-history producer,
        // rather than a ChatSession whose appended cache may have a different
        // token count from the newly rendered transcript. Prefix reuse remains
        // owned and validated by the full-history runtime.
        if AppSettings.speculativeDecoding || automaticOutput {
            engine.prepareFullHistoryChat(for: thread.runtimeDescriptor)
            try beginFullHistoryContextMeter(for: thread, runID: runID, runtime: runtime)
            try replaceContextMeter(with: exactPromptTokenCount, for: thread, runID: runID, runtime: runtime)
            let messages = history + [.user(effectivePrompt, images: imageInputs, videos: videoInputs)]
            var stream: AsyncThrowingStream<Generation, Error>?
            do {
                stream = try await engine.fullHistoryChatPassStream(system: instructions,
                    messages: messages, parameters: parameters,
                    thinkingEnabled: settings.thinkingEnabled, reasoningStrength: settings.reasoningStrength)
                try await consume(stream!, settings: settings, context: context, runID: runID,
                    runtime: runtime, generationMeasurement: ModelGenerationMeasurement(),
                    firstPromptAlreadyIncluded: true, producer: .engineNormalized)
                stream = nil
                await engine.finishAgentPass(cancel: false)
                try Task.checkCancellation()
            } catch {
                stream = nil
                await engine.finishAgentPass(cancel: true)
                throw error
            }
            return
        }

        guard let sessionResult = engine.chatSession(
            for: thread.runtimeDescriptor,
            history: history,
            thinkingEnabled: settings.thinkingEnabled,
            reasoningStrength: settings.reasoningStrength,
            instructions: instructions,
            tools: nil,
            toolDispatch: nil
        ) else {
            throw NSError(
                domain: "ChatController",
                code: 1,
                userInfo: [NSLocalizedDescriptionKey: "Model is not loaded"]
            )
        }
        let session = sessionResult.session
        switch sessionResult.source {
        case .reused:
            break
        case .rehydratedHistory:
            try beginFullHistoryContextMeter(
                for: thread,
                runID: runID,
                runtime: runtime
            )
            engine.noteMemorySignature(memorySnapshot.signature, for: thread.runtimeDescriptor)
            if let folderSignature {
                engine.noteFolderSignature(folderSignature, for: thread.runtimeDescriptor)
            }
        }
        try replaceContextMeter(
            with: exactPromptTokenCount,
            for: thread,
            runID: runID,
            runtime: runtime
        )
        session.generateParameters = engine.parametersApplyingRuntimePrefillPolicy(
            parameters
        )
        let nativeWindow = engine.effectiveContextTokens
        let requestedOutput = settings.generationSettings.maxTokens
        session.outputLimitForPreparedInput = { inputTokens, offsets in
            let cached = max(0, offsets.max() ?? 0)
            let (prompt, overflow) = cached.addingReportingOverflow(max(0, inputTokens))
            return try GenerationPolicy.chatOutputLimit(requested: requestedOutput,
                promptTokens: overflow ? Int.max : prompt, contextTokens: nativeWindow)
        }

        // Re-open metadata at the point of use so a replacement during document
        // extraction or folder snapshotting cannot bypass media resource caps.
        if let attachmentError = try await AttachmentPolicy.validationError(
            images: images,
            videos: videos,
            documents: reusingAttachmentPromptBlock == nil ? docs : []
        ) {
            throw NSError(
                domain: "ChatController.Attachments",
                code: 1,
                userInfo: [NSLocalizedDescriptionKey: attachmentError]
            )
        }
        try Task.checkCancellation()
        try await runtime.waitForHeavyOperation()
        try await context.agentAttachments?.validateSourcesAsync()
        try engine.beginGenerating(session: session)
        let generationMeasurement = ModelGenerationMeasurement()
        var activeStream: AsyncThrowingStream<Generation, Error>? = engine.inspectedChatStream(
            session: session, source: sessionResult.source, prompt: effectivePrompt,
            images: imageInputs,
            videos: videoInputs
        )
        do {
            try await consume(
                activeStream!,
                settings: settings,
                context: context,
                runID: runID,
                runtime: runtime,
                generationMeasurement: generationMeasurement,
                firstPromptAlreadyIncluded: true
            )
            activeStream = nil
            await session.synchronize()
            try Task.checkCancellation()
            if context.displayTranscriptDivergedFromModelCache {
                // The on-screen transcript is the durable source of truth.
                // Never retain an in-memory prefix for different raw model
                // text; the next turn safely rehydrates instead.
                engine.invalidateSession(for: thread.runtimeDescriptor)
            }
        } catch {
            // Dropping the final stream value invokes ChatSession.onTermination,
            // which cancels its internal producer. Then join the cache owner.
            activeStream = nil
            await session.synchronize()
            throw error
        }
    }

    // MARK: - Message helpers

    func appendTurn(
        prompt: String,
        images: [URL],
        videos: [URL],
        docs: [URL],
        thread: ChatThread,
        modelName: String?,
        deferringSave: Bool = false,
        title: String? = nil,
        turnMode: ComposerWorkMode? = nil
    ) throws -> (user: StoredMessage, assistant: StoredMessage) {
        let session = try persistenceSession(thread.modelContext, operation: "save chat turn")
        let previousTitle = thread.title
        let previousTitleKind = thread.automaticTitleKindStorage
        let replacesAutomaticTitle = thread.isAutomaticTitlePlaceholder
        let userMessage = StoredMessage(role: "user", content: prompt,
            imagePaths: images.map(\.path), videoPaths: videos.map(\.path))
        userMessage.docPaths = docs.map(\.path)
        userMessage.turnModeStorage = turnMode?.rawValue
        let assistantMessage = StoredMessage(role: "assistant", content: "",
            timestamp: .now.addingTimeInterval(0.001))
        assistantMessage.modelName = modelName
        do {
            try session.insert(userMessage)
            try session.insert(assistantMessage)
            try session.mutate([thread, userMessage, assistantMessage]) {
                userMessage.thread = thread
                thread.messages.append(userMessage)
                assistantMessage.thread = thread
                thread.messages.append(assistantMessage)
                if replacesAutomaticTitle {
                    // A run a schedule started names its chat after the task,
                    // not after the request the scheduler wrote around it.
                    thread.title = title ?? String(prompt.prefix(40))
                    thread.automaticTitleKindStorage = "custom"
                }
            }
            if !deferringSave {
                try requireModelContext(thread.modelContext, operation: "save chat turn")
            }
            return (userMessage, assistantMessage)
        } catch {
            // Restore only this unsent turn. Rolling back the shared context
            // could erase another task's pending state or mutation receipts.
            try session.update(thread) {
                $0.messages.removeAll { $0 === userMessage || $0 === assistantMessage }
                $0.title = previousTitle
                $0.automaticTitleKindStorage = previousTitleKind
            }
            try session.delete(userMessage)
            try session.delete(assistantMessage)
            throw error
        }
    }

    func appendAssistantContinuation(
        thread: ChatThread,
        modelName: String?
    ) throws -> StoredMessage {
        let session = try persistenceSession(thread.modelContext, operation: "save assistant continuation")
        let assistantMessage = StoredMessage(role: "assistant", content: "",
            timestamp: .now.addingTimeInterval(0.001))
        assistantMessage.modelName = modelName
        do {
            try session.update(thread) { _ in }
            try session.insert(assistantMessage)
            try session.mutate([thread, assistantMessage]) {
                assistantMessage.thread = thread
                thread.messages.append(assistantMessage)
            }
            try requireModelContext(thread.modelContext, operation: "save assistant continuation")
            return assistantMessage
        } catch {
            try session.update(thread) { $0.messages.removeAll { $0 === assistantMessage } }
            try session.delete(assistantMessage)
            throw error
        }
    }

    struct ChunkAppendResult {
        let bytes: Int
        let wasTruncated: Bool
    }

    func appendChunk(
        _ chunk: String,
        to message: StoredMessage,
        thinkingEnabled: Bool,
        preOpensThinking: Bool,
        remainingRunBytes: Int
    ) -> ChunkAppendResult {
        let value = MLXAgentThinkingPresentationPolicy.presentedChunk(
            chunk,
            messageIsEmpty: message.content.isEmpty,
            presentationThinkingEnabled: thinkingEnabled,
            preOpensThinking: preOpensThinking
        )
        let fragment = ChatContentPolicy.boundedFragment(
            value,
            maximumBytes: remainingRunBytes,
            marker: ChatContentPolicy.outputLimitMarker
        )
        updateOwnedModel(message, operation: "append streaming text") { $0.content += fragment.value }
        return ChunkAppendResult(
            bytes: fragment.value.utf8.count,
            wasTruncated: fragment.wasTruncated
        )
    }

    func continuation(
        after current: StoredMessage,
        thread: ChatThread
    ) -> StoredMessage {
        let next = StoredMessage(role: "assistant", content: "")
        next.modelName = current.modelName
        next.toolRunIdentifier = current.toolRunIdentifier
        do {
            let session = try persistenceSession(thread.modelContext, operation: "append assistant segment")
            try mutateOwnedModels([thread, current], operation: "append assistant segment") {
                if current.content.isEmpty {
                    thread.messages.removeAll { $0 === current }
                    try session.delete(current)
                }
                try session.insert(next)
                try session.mutate([thread, next]) {
                    next.thread = thread
                    thread.messages.append(next)
                }
            }
            try bindInsertedRuntimeModel(next, in: thread)
            return next
        } catch {
            let failure = AgentPersistenceIntegrityError(operation: "append assistant segment", detail: error.localizedDescription)
            if ownedMutationFailure == nil { ownedMutationFailure = failure }
            agentPersistenceWarning = failure.localizedDescription
            return current
        }
    }

    func replay(
        userMessage: StoredMessage,
        replacementPrompt: String,
        in thread: ChatThread,
        runtime: RuntimeCoordinator
    ) -> Bool {
        guard !isGenerating,
              userMessage.isUser,
              userMessage.thread === thread,
              !ConversationTurnPolicy.suffixStartingAt(userMessage, in: thread).isEmpty
        else { return false }

        let removed = ConversationTurnPolicy.suffixStartingAt(userMessage, in: thread)
        let previousContextTokens = thread.contextTokens
        let images = userMessage.imagePaths.map(URL.init(fileURLWithPath:))
        let videos = userMessage.videoPaths.map(URL.init(fileURLWithPath:))
        let documents = userMessage.docPaths.map(URL.init(fileURLWithPath:))
        let attachmentPromptBlock = ChatContentPolicy.replayAttachmentPromptBlock(
            documentPaths: userMessage.docPaths,
            attachmentPromptBlock: userMessage.attachmentPromptBlock
        )
        do {
            try mutateOwnedModels([thread, userMessage] + removed, operation: "prepare replayed turn") {
                thread.messages.removeAll { candidate in
                    removed.contains { $0 === candidate }
                }
                thread.contextTokens = 0
            }
        } catch {
            _ = savePersistedContext(failing: "prepare replayed turn") { throw error }
            return false
        }
        // The live session is stale after removing this suffix.
        runtime.engine.invalidateSession(for: thread.runtimeDescriptor)

        guard send(
            prompt: replacementPrompt,
            images: images,
            videos: videos,
            docs: documents,
            thread: thread,
            runtime: runtime,
            reusingAttachmentPromptBlock: attachmentPromptBlock
        ) else {
            savePersistedContext(failing: "restore replayed messages") {
                try mutateOwnedModels([thread] + removed, operation: "restore replayed messages") {
                    thread.messages.append(contentsOf: removed)
                    thread.contextTokens = previousContextTokens
                }
                try saveContext(thread.modelContext, operation: "restore replayed messages")
            }
            return false
        }

        savePersistedContext(failing: "save replayed turn") {
            for message in removed {
                try persistenceSession(message.modelContext, operation: "save replayed turn").delete(message)
            }
            try saveContext(thread.modelContext, operation: "save replayed turn")
        }
        return true
    }
}
