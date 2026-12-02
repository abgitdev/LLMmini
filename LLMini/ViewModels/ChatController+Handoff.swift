import Foundation
import MLXLMCommon

extension ChatController {
    func canPauseForHandoff(_ thread: ChatThread) -> Bool {
        guard let record = steeringRun(in: thread), let state = record.runtimeState,
              (try? AgentModelHandoffPolicy.validate(state)) != nil else { return false }
        return true
    }

    func pauseForHandoff(in thread: ChatThread, expectedRunID: RunSupervisor.RunID?,
                         runtime: RuntimeCoordinator) async {
        guard let expectedRunID, let handle = activeHandle, handle.id == expectedRunID,
              runControlID(for: thread) == expectedRunID, canPauseForHandoff(thread),
              runtime.runSupervisor.currentRunID == expectedRunID else { return }
        handoffPauseIntentRunID = expectedRunID
        setRunActivity(.waitingForHandoff)
        _ = try? await runtime.wait(for: handle)
    }

    func handoffState(_ record: AgentRunRecord, thread: ChatThread,
                      runtime: RuntimeCoordinator) throws -> AgentRuntime.AgentState {
        guard !isGenerating, !runtime.runtimeOperationActive, !runtime.runSupervisor.hasActiveRun,
              runtime.runSupervisor.state == .idle, record.thread === thread,
              record.status == .pausedByUser || record.status == .interruptedByShutdown,
              let state = record.runtimeState else { throw ChatModelRoutingError.busy }
        _ = try persistence.reference(to: thread, operation: "prepare model handoff")
        try AgentModelHandoffPolicy.validate(state)
        guard runtime.computerApps.access(for: thread.runtimeDescriptor) == nil,
              runtime.computerUse.target(for: thread.runtimeDescriptor) == nil,
              let root = state.workspaceRootBindingStorage,
              let path = ProjectFolderSelection.validatedPath(thread.projectPath),
              try AgentRuntime.WorkspaceRootBinding.capture(path: path) == root else {
            throw AgentModelHandoffError.unavailable(String(localized: "The saved workspace or application access changed."))
        }
        return state
    }

    /// Explicit preparation loads only the owner-selected candidate. Normal
    /// runtime admission owns memory checks; tokenizer/template preparation does
    /// not evaluate weights or copy any source-model KV state.
    func prepareModelHandoff(_ record: AgentRunRecord, in thread: ChatThread,
                             to model: DiscoveredModel, runtime: RuntimeCoordinator) async throws -> AgentModelHandoffPreview {
        guard await prepareProjectFolder(in: thread, resumedState: record.runtimeState) else { throw ComposerSubmissionError.rejected }
        let state = try handoffState(record, thread: thread, runtime: runtime)
        guard model.isLoadable, model.id != record.modelIdentifier,
              modelRouting?.handoffAdmission?(thread, runtime, record, model) ?? (modelRouting == nil) else {
            throw ChatModelRoutingError.savedTaskNeedsOriginalModel
        }
        guard model.packageFormat == state.toolCapabilityManifestStorage?.modelRuntime.packageFormat,
              model.kind == state.toolCapabilityManifestStorage?.modelRuntime.modelKind,
              model.capabilities.toolCalling == .declared else {
            throw AgentModelHandoffError.unavailable(String(localized: "Choose a different model with compatible tools, model kind and runtime dialect."))
        }
        let original = record.runtimeStateData!
        let choice = thread.modelChoiceData
        let descriptor = thread.runtimeDescriptor
        if runtime.engine.loadedModel?.id != model.id {
            if runtime.engine.isModelLoaded { try await runtime.unload() }
            _ = try handoffState(record, thread: thread, runtime: runtime)
            try Task.checkCancellation()
            try await runtime.load(model)
        }
        _ = try handoffState(record, thread: thread, runtime: runtime)
        guard let provider = runtime.engine.provider, runtime.engine.loadedModel?.id == model.id else {
            throw ChatModelRoutingError.unavailableModel
        }
        let package = try await runtime.engine.revalidateLoadedModelContinuity()
        let binding = AgentRuntime.ModelRuntimeBinding(provider: provider, modelIdentifier: model.id,
            architecture: model.architecture, packageFingerprint: package)
        var candidate = try AgentModelHandoffPolicy.replacingModel(in: state, with: binding)
        guard let frozen = state.handoffContextStorage,
              frozen.thinkingEnabled == thread.thinkingEnabled,
              frozen.reasoningStrength == thread.reasoningStrength,
              frozen.maxTokens == thread.maxTokens,
              let limit = runtime.engine.effectiveContextTokens, limit > 0 else {
            throw AgentModelHandoffError.unavailable(String(localized: "The context limit or saved generation settings are unavailable or changed."))
        }
        let identity = try AgentModelHandoffPolicy.fingerprint(state)
        let receipt = AgentModelHandoffReceipt(from: state.toolCapabilityManifestStorage!.modelRuntime,
            to: binding, afterStep: state.currentStep, promptTokens: 0, contextLimit: limit,
            stateFingerprint: identity, createdAt: .now)
        candidate.modelHandoffsStorage = (state.modelHandoffsStorage ?? []) + [receipt]
        let manifest = candidate.toolCapabilityManifestStorage!
        let system = frozen.system
        let count: Int
        if runtime.engine.isGGUFLoaded {
            guard let measured = try await runtime.engine.preflightGGUFContext(
                messages: [GGUFChatMessage(role: "system", content: system)]
                    + GGUFAgentTranscriptPolicy.boundedCanonicalMessages(from: candidate),
                maximumOutputTokens: GenerationPolicy.agentPassMaxTokens(thread.maxTokens, isGGUF: true),
                reasoningStrength: frozen.reasoningStrength,
                toolPrompt: .init(schemaJSON: manifest.modelVisibleSchemaJSON, names: manifest.modelVisibleToolNames)) else {
                throw AgentModelHandoffError.unavailable(String(localized: "The target model did not provide an exact context measurement."))
            }
            count = measured
            let initial = [GGUFChatMessage(role: "system", content: system),
                GGUFChatMessage(role: "user", content: "LLMminiHandoffTaskProbe")]
            let probe = AgentRuntime.DurableToolExchange(call: .init(name: "read_file", arguments: ["path": .string("handoff-probe.txt")]))
            var resultProbe = probe
            resultProbe.result = .init(callID: probe.call.id, toolName: probe.call.name, content: "LLMminiHandoffReceiptProbe",
                error: nil, startedAt: .now, finishedAt: .now, attempt: 1, wasTruncated: false)
            let exchange = try initial + GGUFAgentTranscriptPolicy.exchangeMessages(for: [resultProbe])
            for shape in [initial, exchange, exchange + [GGUFChatMessage(role: "user", content: "Continue within the frozen contract.")]] {
                _ = try await runtime.engine.preflightGGUFContext(messages: shape,
                    maximumOutputTokens: GenerationPolicy.agentPassMaxTokens(thread.maxTokens, isGGUF: true),
                    reasoningStrength: frozen.reasoningStrength,
                    toolPrompt: .init(schemaJSON: manifest.modelVisibleSchemaJSON, names: manifest.modelVisibleToolNames),
                    requiredLiteralMarkers: shape.count > 2 ? ["LLMminiHandoffTaskProbe", "LLMminiHandoffReceiptProbe"] : ["LLMminiHandoffTaskProbe"])
            }
            _ = try await runtime.engine.preflightGGUFContext(messages: exchange,
                maximumOutputTokens: GenerationPolicy.agentPassMaxTokens(thread.maxTokens, isGGUF: true),
                reasoningStrength: .none, toolPrompt: nil,
                requiredLiteralMarkers: ["LLMminiHandoffTaskProbe", "LLMminiHandoffReceiptProbe"])
        } else {
            let specs = try JSONDecoder().decode([JSONValue].self, from: Data(manifest.modelVisibleSchemaJSON.utf8))
                .map { value -> ToolSpec in
                    guard case .object(let fields) = value else { throw AgentRuntime.ToolCapabilityManifestError.invalidCandidate }
                    return fields.mapValues(AgentRuntime.ToolCapabilityManifest.toolSchemaValue)
                }
            guard specs.count == manifest.modelVisibleToolNames.count else {
                throw AgentRuntime.ToolCapabilityManifestError.invalidCandidate
            }
            count = try await runtime.engine.preflightTextContext(
                messages: [.system(system)] + MLXFullHistoryTranscriptPolicy.boundedCanonicalMessages(from: candidate),
                tools: specs, thinkingEnabled: frozen.thinkingEnabled, reasoningStrength: frozen.reasoningStrength)
            // Exercise the same initial/result/instruction/final shapes as the
            // package conformance test through the loaded production tokenizer.
            let probeCall = ToolCall(function: .init(name: "read_file", arguments: ["path": .string("handoff-probe.txt")]), id: "handoff-probe")
            let initial: [Chat.Message] = [.system(system), .user("LLMminiHandoffTaskProbe")]
            let exchange = initial + [.assistant("", toolCalls: [probeCall]), .tool("LLMminiHandoffReceiptProbe", id: probeCall.id)]
            for shape in [initial, exchange, exchange + [.user("Continue within the frozen contract.")]] {
                _ = try await runtime.engine.preflightTextContext(messages: shape, tools: specs,
                    thinkingEnabled: frozen.thinkingEnabled, reasoningStrength: frozen.reasoningStrength,
                    requiredLiteralMarkers: shape.count > 2 ? ["LLMminiHandoffTaskProbe", "LLMminiHandoffReceiptProbe"] : ["LLMminiHandoffTaskProbe"])
            }
            _ = try await runtime.engine.preflightTextContext(messages: exchange, tools: nil,
                thinkingEnabled: false, reasoningStrength: .none,
                requiredLiteralMarkers: ["LLMminiHandoffTaskProbe", "LLMminiHandoffReceiptProbe"])
            try enforceMLXPrefillSafety(promptTokens: count, engine: runtime.engine)
        }
        if case let .exceeds(required, limit) = ContextBudgetPolicy.decision(promptTokens: count,
            reservedOutputTokens: GenerationPolicy.agentPassMaxTokens(thread.maxTokens, isGGUF: runtime.engine.isGGUFLoaded), contextLimit: limit) {
            throw ChatContentLimitError.contextWindowExceeded(requiredTokens: required, limit: limit)
        }
        candidate.modelHandoffsStorage = (state.modelHandoffsStorage ?? []) + [AgentModelHandoffReceipt(
            from: receipt.from, to: receipt.to, afterStep: receipt.afterStep, promptTokens: count,
            contextLimit: limit, stateFingerprint: identity, createdAt: receipt.createdAt)]
        _ = try handoffState(record, thread: thread, runtime: runtime)
        guard record.runtimeStateData == original, thread.modelChoiceData == choice,
              thread.runtimeDescriptor == descriptor else { throw ChatModelRoutingError.staleRoute }
        return AgentModelHandoffPreview(recordID: record.id, originalStateData: original,
            originalChoiceData: choice, originalDescriptor: descriptor, target: model,
            state: candidate, packageFingerprint: package, promptTokens: count, contextLimit: limit)
    }

    /// Commit only after the owner reviews the measured preview. One context
    /// save publishes both model identities and the unchanged durable task.
    func commitModelHandoff(_ preview: AgentModelHandoffPreview, record: AgentRunRecord,
                            thread: ChatThread, runtime: RuntimeCoordinator) async throws {
        _ = try handoffState(record, thread: thread, runtime: runtime)
        guard record.id == preview.recordID, record.runtimeStateData == preview.originalStateData,
              thread.modelChoiceData == preview.originalChoiceData, thread.runtimeDescriptor == preview.originalDescriptor,
              runtime.engine.loadedModel?.id == preview.target.id,
              modelRouting?.handoffAdmission?(thread, runtime, record, preview.target) ?? (modelRouting == nil) else {
            throw ChatModelRoutingError.staleRoute
        }
        let package = try await runtime.engine.revalidateLoadedModelContinuity()
        _ = try handoffState(record, thread: thread, runtime: runtime)
        guard package == preview.packageFingerprint, runtime.engine.loadedModel?.id == preview.target.id,
              runtime.engine.effectiveContextTokens == preview.contextLimit, record.runtimeStateData == preview.originalStateData,
              thread.modelChoiceData == preview.originalChoiceData, thread.runtimeDescriptor == preview.originalDescriptor else {
            throw ChatModelRoutingError.staleRoute
        }
        let session = try persistence.session(for: thread.modelContext, operation: "commit model handoff")
        try session.save(operation: "prepare model handoff save")
        let oldModel = record.modelIdentifier, oldPath = record.modelSourcePath, oldName = record.modelDisplayName
        let oldTokens = thread.contextTokens
        let stateData = try JSONEncoder().encode(preview.state)
        let newChoice = try JSONEncoder().encode(ChatModelChoice(model: preview.target, use: .single))
        do {
            try session.update(record) {
                $0.runtimeStateData = stateData; $0.modelIdentifier = preview.target.id
                $0.modelSourcePath = preview.target.sourceURL.path; $0.modelDisplayName = preview.target.name
            }
            try session.update(thread) { $0.modelChoiceData = newChoice; $0.contextTokens = 0 }
            try session.save(operation: "commit model handoff")
        } catch {
            try session.update(record) {
                $0.runtimeStateData = preview.originalStateData; $0.modelIdentifier = oldModel
                $0.modelSourcePath = oldPath; $0.modelDisplayName = oldName
            }
            try session.update(thread) { $0.modelChoiceData = preview.originalChoiceData; $0.contextTokens = oldTokens }
            throw error
        }
        runtime.engine.invalidateSession(for: thread.runtimeDescriptor)
        agentTranscriptContinuations.removeValue(forKey: thread.runtimeDescriptor.identity)
        ggufAgentTranscriptContinuations.removeValue(forKey: thread.runtimeDescriptor.identity)
        modelRouting?.handoffCommitted?()
    }
}
