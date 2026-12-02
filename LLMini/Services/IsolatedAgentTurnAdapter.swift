import Foundation
import MLXLMCommon

enum SubagentStuckError: LocalizedError {
    case silent
    case loop(tool: String, arguments: String, lastResult: String)
    /// The next prompt did not fit, also after `reduced` older failed check
    /// outputs were cut to their summaries.
    case contextFull(reduced: Int)

    static func repeated(call: AgentRuntime.ToolCall, result: AgentRuntime.ToolResult) -> Self {
        let args = AgentToolbox.boundedUTF8(String(call.reliabilitySignature.dropFirst(call.name.count + 1))
            .replacingOccurrences(of: "\n", with: " "), maximumBytes: 160)
        let output = [result.error?.localizedDescription, result.content].compactMap { $0 }.joined(separator: "\n")
        let lines = output.split(separator: "\n").suffix(6).joined(separator: "\n")
        return .loop(tool: call.name, arguments: args,
                     lastResult: AgentToolbox.boundedUTF8(lines, maximumBytes: 1_024))
    }

    var report: String {
        switch self {
        case .silent: return "Stuck: no output for 8 minutes"
        case let .loop(tool, arguments, lastResult):
            return "Stuck: repeated \(tool) \(arguments) 3 times; last result: \(lastResult)"
        case let .contextFull(reduced):
            return "Stuck: the context was full"
                + (reduced > 0 ? " after \(reduced) older failed check output"
                    + (reduced == 1 ? " was cut to its summary" : "s were cut to their summaries") : "")
                + "; the child stopped here."
        }
    }

    var errorDescription: String? {
        switch self {
        case .silent: return String(localized: "Stuck: no output for 8 minutes")
        case let .loop(tool, arguments, lastResult):
            return String(localized: "Stuck: repeated \(tool) \(arguments) 3 times; last result: \(lastResult)")
        case .contextFull:
            return String(localized: "Stuck: the context was full")
        }
    }
}

/// A delegated child has no compaction. When its next prompt does not fit, it
/// cuts every failed check output except the last two to the status line and
/// the app's summary, once (one rewrite, one re-read); history is never
/// rewritten between ordinary passes. If the prompt still does not fit, the
/// child ends with a report of what it did.
struct SubagentContextRelief {
    /// Tool results that came from a command, by transcript index.
    private var commands: [(index: Int, command: String)] = []
    private var used = false
    private(set) var reduced = 0

    mutating func noteResult(at index: Int, of call: ToolCall) {
        if let command = call.function.arguments["command"]?.asString() { commands.append((index, command)) }
    }

    /// Nil when the error is not a full context; otherwise the replacement
    /// contents to apply, or a thrown report when the one reduction is spent
    /// or finds nothing to cut.
    mutating func reductions(for error: Error, contents: (Int) -> String) throws -> [(index: Int, content: String)]? {
        guard AgentMeasuredTranscriptPolicy.overflowMeasurement(error) != nil else { return nil }
        guard !used else { throw SubagentStuckError.contextFull(reduced: reduced) }
        used = true
        let failed = commands.compactMap { entry in
            AgentCheckDiscipline.reducedFailedCheck(command: entry.command, output: contents(entry.index))
                .map { (index: entry.index, content: $0) }
        }
        let cut = Array(failed.dropLast(AgentDiscipline.keptFailedCheckOutputs))
        reduced = cut.count
        guard !cut.isEmpty else { throw SubagentStuckError.contextFull(reduced: 0) }
        return cut
    }
}

@MainActor
private enum IsolatedAgentStreamWatchdog {
    static func run(engine: LLMEngine,
                    operation: @escaping @MainActor @Sendable () async throws -> AgentTurnPassResult) async throws -> AgentTurnPassResult {
        let started = ProcessInfo.processInfo.systemUptime
        let initialNative = engine.liveGenerationTokenProgress
        let initialExternal = engine.liveExternalGenerationProgress
        let initialPrompt = engine.livePromptProcessingProgress
        let observe: @MainActor @Sendable () async throws -> AgentTurnPassResult = {
            while true {
                try Task.checkCancellation()
                let native = engine.liveGenerationTokenProgress
                let external = engine.liveExternalGenerationProgress
                let prompt = engine.livePromptProcessingProgress
                let lastNative = native === initialNative ? nil : native.snapshot.lastEventAt
                let lastExternal = external === initialExternal ? nil : external.activity.snapshot.lastEventAt
                let lastPrompt = prompt === initialPrompt ? nil : prompt.lastProgressAt
                let lastActivity = max(started, max(lastPrompt ?? started,
                    max(lastNative ?? started, lastExternal ?? started)))
                if ProcessInfo.processInfo.systemUptime - lastActivity
                    >= AgentGenerationWatchdogPolicy.maximumIsolatedChildSilentPassSeconds {
                    throw SubagentStuckError.silent
                }
                try await Task.sleep(for: .seconds(1))
            }
        }
        return try await withThrowingTaskGroup(of: AgentTurnPassResult.self) { group in
            group.addTask { try await operation() }
            group.addTask { try await observe() }
            do {
                guard let result = try await group.next() else { throw CancellationError() }
                group.cancelAll()
                return result
            } catch {
                group.cancelAll()
                // Join the producer before the parent can reuse the loaded model.
                await engine.finishAgentPass(cancel: true)
                throw error
            }
        }
    }
}

/// The child transcript and backend rendering live here. The shared driver
/// alone decides whether another pass is permitted and which tools execute.
@MainActor
final class IsolatedMLXAgentTurnAdapter {
    struct PreparedPass {
        let system: String
        let messages: [Chat.Message]
        let tools: [ToolSpec]
        let parameters: GenerateParameters
        let thinkingEnabled: Bool
        let reasoningStrength: ReasoningStrength
    }

    private let system: String
    private let tools: [ToolSpec]
    private let generationSettings: ChatGenerationSettings
    private let thinkingEnabled: Bool
    private let reasoningStrength: ReasoningStrength
    private let maximumOutputTokens: Int?
    private let diagnostic: @Sendable (String) async -> Void
    private let engine: LLMEngine
    private var transcript: [Chat.Message]
    private var relief = SubagentContextRelief()

    init(
        task: String,
        system: String,
        tools: [ToolSpec],
        generationSettings: ChatGenerationSettings,
        thinkingEnabled: Bool,
        reasoningStrength: ReasoningStrength,
        maximumOutputTokens: Int?,
        engine: LLMEngine,
        diagnostic: @escaping @Sendable (String) async -> Void = { _ in }
    ) {
        self.system = system
        self.tools = tools
        self.generationSettings = generationSettings
        self.thinkingEnabled = thinkingEnabled
        self.reasoningStrength = reasoningStrength
        self.maximumOutputTokens = maximumOutputTokens
        self.engine = engine
        self.diagnostic = diagnostic
        transcript = [.user(task)]
    }

    var adapter: AgentTurnAdapter {
        AgentTurnAdapter(
            toolNames: ToolCallMarkupPresentationPolicy.names(in: tools),
            generate: { [self] request in try await generate(request) },
            apply: { [self] event in try apply(event) },
            finishPass: { [engine] cancel in await engine.finishAgentPass(cancel: cancel) },
            recordWallTime: { [engine, diagnostic] timing in
                if let pass = engine.contextInspection?.snapshot.passes.last,
                   pass.wallTime?.intervalID == timing.intervalID, let line = pass.coldPrefillLine {
                    await diagnostic(line)
                }
                engine.contextInspection?.recordWallTime(timing, passID: engine.contextInspection?.currentPassID)
                await diagnostic(timing.line)
            }, recoverContextOverflow: { [self] error in try relieveFullContext(error)
            }, interruptedPass: { [engine, tools] capture, _ in
                try AgentRepetitionRetention.pass(capture, tools: tools,
                    nativeGemma: engine.usesNativeGemmaTools, external: engine.isExternalMLXLoaded)
            }
        )
    }

    private func relieveFullContext(_ error: Error) throws -> Bool {
        guard let cuts = try relief.reductions(for: error, contents: { transcript[$0].content }) else { return false }
        for cut in cuts { transcript[cut.index].content = cut.content }
        return true
    }

    func preparedPass(for request: AgentTurnPassRequest) -> PreparedPass {
        var messages = MLXFullHistoryTranscriptPolicy.modelMessages(
            from: transcript,
            aggregateToolResultBytes: MLXFullHistoryTranscriptPolicy.compactAggregateToolResultBytes,
            singleToolResultBytes: MLXFullHistoryTranscriptPolicy.compactSingleToolResultBytes
        )
        var parameters = GenerationPolicy.parameters(for: generationSettings)
        if let maximumOutputTokens {
            parameters.maxTokens = min(parameters.maxTokens ?? maximumOutputTokens, maximumOutputTokens)
        }
        if request.directAnswer {
            messages.append(.user(IsolatedSubagentFinalizationPolicy.prompt))
        }
        parameters = IsolatedSubagentFinalizationPolicy.mlxParameters(
            configured: parameters,
            architecture: engine.loadedModel?.architecture,
            finalizing: request.directAnswer
        )
        return PreparedPass(
            system: request.directAnswer
                ? system + "\n\n" + IsolatedSubagentFinalizationPolicy.instruction : system,
            messages: messages,
            tools: request.terminalPass ? [] : tools,
            parameters: parameters,
            thinkingEnabled: IsolatedSubagentFinalizationPolicy.thinkingEnabled(
                configured: thinkingEnabled, finalizing: request.reasoningDisabled
            ),
            reasoningStrength: IsolatedSubagentFinalizationPolicy.reasoningStrength(
                configured: reasoningStrength, finalizing: request.reasoningDisabled
            )
        )
    }

    private func generate(_ request: AgentTurnPassRequest) async throws -> AgentTurnPassResult {
        try await IsolatedAgentStreamWatchdog.run(engine: engine) { [self] in
            try await generateUnwatched(request)
        }
    }

    private func generateUnwatched(_ request: AgentTurnPassRequest) async throws -> AgentTurnPassResult {
        let contextTiming = AgentPassTimingScope.current?.clock.begin(.contextBuild)
        defer { contextTiming?.end() }
        let pass = preparedPass(for: request)
        var parameters = pass.parameters
        if !request.directAnswer {
            let promptTokens = try await engine.preflightTextContext(
                messages: [.system(pass.system)] + pass.messages, tools: pass.tools,
                thinkingEnabled: pass.thinkingEnabled, reasoningStrength: pass.reasoningStrength)
            let limits = [generationSettings.maxTokens, maximumOutputTokens ?? 0].filter { $0 > 0 }
            parameters.maxTokens = try GenerationPolicy.agentOutputLimit(requested: limits.min() ?? 0,
                promptTokens: promptTokens, contextTokens: engine.effectiveContextTokens)
        }
        contextTiming?.end()
        let stream = try await engine.fullHistoryAgentPassStream(
            system: pass.system,
            messages: pass.messages,
            tools: pass.tools,
            parameters: parameters,
            thinkingEnabled: pass.thinkingEnabled,
            reasoningStrength: pass.reasoningStrength
        )
        if let reasoning = engine.lastAgentPassReasoning { await diagnostic(reasoning.traceSummary) }
        var calls: [ToolCall] = []
        var gemma = engine.usesStrictGemmaToolReader(tools: pass.tools) ? GemmaToolProtocol.MLXStream() : nil
        var normalizer = MLXOutputNormalizer.Stream(mapsThoughtChannel: gemma != nil)
        var visible = ""
        var stopReason: GenerateStopReason?
        var completionInfo: GenerateCompletionInfo?
        var pendingCallText = ""
        var callTextStartsInsideReasoning = engine.currentMLXPassStartsInsideReasoning
        var malformedTextCall = false
        func collectTextCalls() {
            guard gemma == nil else { return }
            let extraction = FunctionXMLToolCallPolicy.extract(from: pendingCallText,
                initiallyInsideReasoning: callTextStartsInsideReasoning)
            calls.append(contentsOf: extraction.calls)
            malformedTextCall = malformedTextCall
                || ToolCallMarkupPresentationPolicy.containsMarkup(in: extraction.remainingText,
                    toolNames: ToolCallMarkupPresentationPolicy.names(in: pass.tools), initiallyInsideReasoning: callTextStartsInsideReasoning)
            visible += ToolCallMarkupPresentationPolicy.visibleText(extraction.remainingText,
                toolNames: ToolCallMarkupPresentationPolicy.names(in: pass.tools), initiallyInsideReasoning: callTextStartsInsideReasoning)
            pendingCallText = ""
            callTextStartsInsideReasoning = false
        }
        for try await generation in stream {
            try Task.checkCancellation()
            engine.liveGenerationTokenProgress.recordStreamEvent()
            switch generation {
            case .chunk(let chunk):
                if AgentPassScope.current?.observeFallback(chunk) == true { throw CancellationError() }
                let text = gemma?.consume(chunk) ?? chunk
                let normalized = normalizer.consume(text)
                if gemma == nil { pendingCallText += normalized }
                else { visible += normalized }
            case .toolCall(let call):
                if gemma != nil {
                    gemma?.rejectParsedCall()
                    continue
                }
                collectTextCalls()
                calls.append(call)
            case .info(let info):
                completionInfo = info
                stopReason = info.stopReason
            }
        }
        try Task.checkCancellation()
        let tail = gemma?.finish() ?? ""
        let finalText = normalizer.consume(tail) + normalizer.finish()
        if gemma == nil { pendingCallText += finalText }
        else { visible += finalText }
        let gemmaResult = gemma?.result(stopReason: stopReason)
        if let gemmaResult { calls = gemmaResult.calls }
        collectTextCalls()
        let sanitized = MLXOutputNormalizer.sanitizedText(visible)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let answer: String
        if gemma != nil {
            // Keep the narrated prefix exactly as streamed, including the
            // whitespace separating it from the call that follows.
            if let end = visible.range(of: "</think>", options: .backwards) {
                answer = String(visible[end.upperBound...])
            } else {
                answer = visible.contains("<think>") ? "" : visible
            }
        } else {
            answer = ThinkingParser.parse(sanitized).answer.trimmingCharacters(in: .whitespacesAndNewlines)
        }
        let diagnosticAnswerBytes = calls.isEmpty
            ? answer.utf8.count : ThinkingParser.parse(visible).answer.utf8.count
        return AgentTurnPassResult(
            calls: NativeToolCallArgumentPolicy.typed(calls, tools: pass.tools),
            transcriptText: gemmaResult?.malformed == true ? (gemma?.retainedRaw ?? visible) : (gemma != nil ? answer : visible),
            visibleText: gemma != nil ? answer : visible,
            answerText: answer,
            stop: .init(mlx: stopReason),
            malformedToolIntent: gemmaResult?.malformed == true || malformedTextCall,
            malformedToolCorrection: gemma?.correctiveInstruction,
            failureDetail: IsolatedSubagentFinalizationPolicy.mlxFailureDetail(
                stopReason: stopReason,
                promptTokens: completionInfo?.promptTokenCount,
                generatedTokens: completionInfo?.generationTokenCount,
                rawBytes: visible.utf8.count,
                answerBytes: diagnosticAnswerBytes,
                toolCalls: calls.count
            ),
            reasoningText: pass.thinkingEnabled
                ? ToolTurnReasoningCarrier.thought(in: visible, verbatim: true) : "",
            endedInsideReasoning: AgentReasoningRecoveryPolicy.endsInsideReasoning(
                visible, initiallyOpen: engine.currentMLXPassStartsInsideReasoning)
        )
    }

    private func apply(_ event: AgentTurnEvent) throws {
        switch event {
        case .assistantPass(let result):
            transcript.append(.assistant(result.calls.isEmpty ? result.transcriptText
                : ToolTurnReasoningCarrier.wrap(result.reasoningText, content: result.transcriptText, verbatim: true),
                toolCalls: result.calls))
        case .toolRequest(let call, let generatedInPass):
            if !generatedInPass { transcript.append(.assistant("", toolCalls: [call])) }
        case .toolResponse(let call, let result):
            relief.noteResult(at: transcript.count, of: call)
            transcript.append(.tool(result, id: call.id))
        case .instruction(let instruction):
            AgentMeasuredTranscriptPolicy.appendNotice(instruction, to: &transcript)
        case .ownerInstruction(let instruction), .planningInstruction(let instruction):
            transcript.append(.user(instruction))
        case .beginResponseSegment, .discardResponseAttempt, .restoreInterruptedPass, .publishFallback:
            break
        }
    }
}

@MainActor
final class IsolatedGGUFAgentTurnAdapter {
    struct PreparedPass {
        let messages: [GGUFChatMessage]
        let temperature: Double
        let topP: Double
        let topK: Int
        let maximumOutputTokens: Int
        let reasoningStrength: ReasoningStrength
        let finalAnswerOnly: Bool
        let toolPrompt: GGUFToolPromptMetadata?
    }

    private let system: String
    private let thinkingEnabled: Bool
    private let metadata: GGUFToolPromptMetadata
    private let tools: [ToolSpec]
    private let generationSettings: ChatGenerationSettings
    private let reasoningStrength: ReasoningStrength
    private let maximumOutputTokens: Int?
    private let diagnostic: @Sendable (String) async -> Void
    private let engine: LLMEngine
    private var transcript: [GGUFChatMessage]
    private var pendingToolReasoning: String?
    private var pendingToolContent = ""
    private var relief = SubagentContextRelief()

    init(
        task: String,
        system: String,
        tools: [ToolSpec],
        generationSettings: ChatGenerationSettings,
        thinkingEnabled: Bool,
        reasoningStrength: ReasoningStrength,
        maximumOutputTokens: Int?,
        engine: LLMEngine,
        diagnostic: @escaping @Sendable (String) async -> Void = { _ in }
    ) throws {
        self.system = system
        self.thinkingEnabled = thinkingEnabled
        metadata = try GGUFToolProtocol.promptMetadata(for: tools)
        self.tools = tools
        self.generationSettings = generationSettings
        self.reasoningStrength = reasoningStrength
        self.maximumOutputTokens = maximumOutputTokens
        self.engine = engine
        self.diagnostic = diagnostic
        transcript = [
            GGUFChatMessage(role: "system", content: system + (engine.usesNativeGemmaTools
                ? GemmaToolProtocol.instructions : try GGUFToolProtocol.instructions(for: tools))),
            GGUFChatMessage(role: "user", content: task),
        ]
    }

    var adapter: AgentTurnAdapter {
        AgentTurnAdapter(
            toolNames: ToolCallMarkupPresentationPolicy.names(in: tools),
            generate: { [self] request in try await generate(request) },
            apply: { [self] event in try apply(event) },
            finishPass: { [engine] cancel in await engine.finishAgentPass(cancel: cancel) },
            recordWallTime: { [engine, diagnostic] timing in
                if let pass = engine.contextInspection?.snapshot.passes.last,
                   pass.wallTime?.intervalID == timing.intervalID, let line = pass.coldPrefillLine {
                    await diagnostic(line)
                }
                engine.contextInspection?.recordWallTime(timing, passID: engine.contextInspection?.currentPassID)
                await diagnostic(timing.line)
            }, recoverContextOverflow: { [self] error in try relieveFullContext(error)
            }, interruptedPass: { [engine, tools] capture, _ in
                try AgentRepetitionRetention.pass(capture, tools: tools,
                    nativeGemma: engine.usesNativeGemmaTools, external: engine.isExternalMLXLoaded)
            }
        )
    }

    private func relieveFullContext(_ error: Error) throws -> Bool {
        guard let cuts = try relief.reductions(for: error, contents: { transcript[$0].nativeContent ?? transcript[$0].content })
        else { return false }
        for cut in cuts {
            transcript[cut.index].content = cut.content
            if transcript[cut.index].nativeContent != nil { transcript[cut.index].nativeContent = cut.content }
        }
        return true
    }

    func preparedPass(for request: AgentTurnPassRequest) -> PreparedPass {
        var messages = transcript
        if request.directAnswer {
            messages[0] = GGUFChatMessage(
                role: "system", content: system + "\n\n" + IsolatedSubagentFinalizationPolicy.instruction
            )
            messages.append(GGUFChatMessage(role: "user", content: IsolatedSubagentFinalizationPolicy.prompt))
        }
        return PreparedPass(
            messages: messages,
            temperature: IsolatedSubagentFinalizationPolicy.ggufTemperature(
                configured: Double(GenerationPolicy.boundedTemperature(generationSettings.temperature)),
                finalizing: request.directAnswer
            ),
            topP: Double(GenerationPolicy.boundedTopP(generationSettings.topP)),
            topK: GenerationPolicy.boundedTopK(generationSettings.topK),
            maximumOutputTokens: IsolatedSubagentFinalizationPolicy.ggufMaximumOutputTokens(
                configured: generationSettings.maxTokens,
                maximumOutputTokens: maximumOutputTokens,
                finalizing: request.directAnswer
            ),
            reasoningStrength: IsolatedSubagentFinalizationPolicy.ggufReasoningStrength(
                configured: reasoningStrength,
                finalizing: request.reasoningDisabled || (engine.usesNativeGemmaTools && !thinkingEnabled),
                provider: engine.provider
            ),
            finalAnswerOnly: request.directAnswer,
            toolPrompt: request.terminalPass ? nil : metadata
        )
    }

    private func generate(_ request: AgentTurnPassRequest) async throws -> AgentTurnPassResult {
        try await IsolatedAgentStreamWatchdog.run(engine: engine) { [self] in
            try await generateUnwatched(request)
        }
    }

    private func generateUnwatched(_ request: AgentTurnPassRequest) async throws -> AgentTurnPassResult {
        let contextTiming = AgentPassTimingScope.current?.clock.begin(.contextBuild)
        defer { contextTiming?.end() }
        let pass = preparedPass(for: request)
        var outputLimit = pass.maximumOutputTokens
        if !request.directAnswer,
           let promptTokens = try await engine.preflightGGUFContext(messages: pass.messages,
                maximumOutputTokens: 1, reasoningStrength: pass.reasoningStrength, toolPrompt: pass.toolPrompt) {
            let limits = [generationSettings.maxTokens, maximumOutputTokens ?? 0].filter { $0 > 0 }
            outputLimit = try GenerationPolicy.agentOutputLimit(requested: limits.min() ?? 0,
                promptTokens: promptTokens, contextTokens: engine.effectiveContextTokens) ?? Int.max
        }
        contextTiming?.end()
        let stream = try engine.ggufStream(
            messages: pass.messages,
            temperature: pass.temperature,
            topP: pass.topP,
            topK: pass.topK,
            sampling: GenerationPolicy.parameters(for: generationSettings),
            maximumOutputTokens: outputLimit,
            reasoningStrength: pass.reasoningStrength,
            finalAnswerOnly: pass.finalAnswerOnly,
            toolPrompt: pass.toolPrompt,
            reasoningBudget: engine.agentReasoningBudget(thinkingEnabled: thinkingEnabled,
                reasoningStrength: pass.reasoningStrength),
            isAgentPass: true
        )
        if let reasoning = engine.lastAgentPassReasoning { await diagnostic(reasoning.traceSummary) }
        var output = ""
        var stopReason: GGUFGenerationStopReason?
        var completionInfo: GGUFGenerationInfo?
        for try await event in stream {
            try Task.checkCancellation()
            engine.liveGenerationTokenProgress.recordStreamEvent()
            if case .chunk(let chunk) = event {
                if AgentPassScope.current?.observeFallback(chunk) == true { throw CancellationError() }
                output += chunk
            } else if case .info(let info) = event {
                completionInfo = info
                stopReason = info.stopReason
            }
        }
        try Task.checkCancellation()
        let nativeGemma = engine.usesNativeGemmaTools
        let own = GGUFToolProtocol.calls(in: output, nativeGemma: nativeGemma)
        let extraction = own.isEmpty && !nativeGemma && !InklingToolProtocol.hasRouting(output)
            ? FunctionXMLToolCallPolicy.extract(from: output) : nil
        let calls = own.isEmpty ? extraction?.calls ?? [] : own
        let names = ToolCallMarkupPresentationPolicy.names(in: tools)
        let malformed = calls.isEmpty && (InklingToolProtocol.attemptedCall(in: output, toolNames: names)
            ?? ToolCallMarkupPresentationPolicy.containsMarkup(in: output, toolNames: names))
        let visible = ToolCallMarkupPresentationPolicy.visibleText(nativeGemma
            ? GemmaToolProtocol.displayText(output, thinkingEnabled: false)
            : GGUFOutputNormalizer.displayText(from: output, thinkingEnabled: false, harmony: engine.usesNativeHarmonyTools),
            toolNames: ToolCallMarkupPresentationPolicy.names(in: tools))
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let answer = ThinkingParser.parse(visible).answer
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return AgentTurnPassResult(
            calls: NativeToolCallArgumentPolicy.typed(calls, tools: tools),
            transcriptText: output,
            visibleText: visible,
            answerText: answer,
            stop: .init(gguf: stopReason),
            malformedToolIntent: malformed,
            failureDetail: IsolatedSubagentFinalizationPolicy.ggufFailureDetail(
                stopReason: stopReason,
                promptTokens: completionInfo?.promptTokenCount,
                generatedTokens: completionInfo?.generationTokenCount,
                rawBytes: output.utf8.count,
                answerBytes: calls.isEmpty && !malformed ? answer.utf8.count : 0,
                toolCalls: calls.count
            ),
            endedInsideReasoning: completionInfo?.endedInsideReasoning ?? false
        )
    }

    private func apply(_ event: AgentTurnEvent) throws {
        switch event {
        case .assistantPass(let result):
            pendingToolReasoning = result.calls.isEmpty ? nil : ToolTurnReasoningCarrier.bounded(
                ToolTurnReasoningCarrier.thought(in: result.transcriptText))
            pendingToolContent = result.calls.isEmpty ? "" : GGUFToolProtocol.proseBeforeCalls(in: result.transcriptText)
            if result.calls.isEmpty {
                transcript.append(GGUFChatMessage(role: "assistant", content: result.transcriptText))
            }
        case .toolRequest(let call, _):
            var message = GGUFChatMessage(role: "assistant",
                content: try GGUFToolProtocol.atemEnvelope(for: call), recipient: call.function.name)
            message.toolCalls = [call]; message.nativeContent = pendingToolContent
            message.reasoningContent = pendingToolReasoning
            pendingToolReasoning = nil
            pendingToolContent = ""
            transcript.append(message)
        case .toolResponse(let call, let result):
            relief.noteResult(at: transcript.count, of: call)
            var message = GGUFChatMessage(role: "tool", content: result, name: call.function.name)
            message.toolCallID = call.id; message.nativeContent = result
            transcript.append(message)
        case .instruction(let instruction):
            AgentMeasuredTranscriptPolicy.appendNotice(instruction, to: &transcript)
        case .ownerInstruction(let instruction), .planningInstruction(let instruction):
            transcript.append(GGUFChatMessage(role: "user", content: instruction))
        case .beginResponseSegment, .discardResponseAttempt, .restoreInterruptedPass, .publishFallback:
            break
        }
    }
}
