import Foundation
import Observation
import MLXLMCommon
import CryptoKit
import SwiftData
import CoreImage


/// Model-independent tool envelope used by the GGUF runtime. llama.cpp's C
/// chat-template API does not accept tool schemas, so schemas are injected as
/// bounded system text and calls are parsed before any model-controlled action
/// reaches a toolbox. Onyx/ATEM is accepted as a native compatibility format.
enum GGUFToolProtocol {
    static let maximumEnvelopeBytes = 256 * 1_024
    static let maximumMalformedCallRecoveries = 3

    private struct JSONEnvelope: Decodable {
        let name: String
        let arguments: [String: JSONValue]
    }

    static func promptMetadata(
        for toolSpecs: [ToolSpec]
    ) throws -> GGUFToolPromptMetadata {
        let object = toolSpecs.map { JSONValue.from($0).anyValue }
        guard JSONSerialization.isValidJSONObject(object) else {
            throw NSError(domain: "GGUFToolProtocol", code: 1, userInfo: [
                NSLocalizedDescriptionKey: "The GGUF tool schema is invalid."
            ])
        }
        let data = try JSONSerialization.data(
            withJSONObject: object,
            options: [.sortedKeys]
        )
        guard data.count <= maximumEnvelopeBytes,
              let schemas = String(data: data, encoding: .utf8)
        else {
            throw NSError(domain: "GGUFToolProtocol", code: 2, userInfo: [
                NSLocalizedDescriptionKey: "The GGUF tool schema is too large."
            ])
        }
        let names = toolSpecs.compactMap { spec -> String? in
            guard let function = spec["function"] as? [String: any Sendable],
                  let name = function["name"] as? String,
                  validToolName(name)
            else { return nil }
            return name
        }
        guard names.count == toolSpecs.count else {
            throw NSError(domain: "GGUFToolProtocol", code: 3, userInfo: [
                NSLocalizedDescriptionKey: "The GGUF tool names are invalid."
            ])
        }
        return GGUFToolPromptMetadata(
            schemaJSON: schemas,
            names: names,
            lazyGrammar: constrainedGrammar(toolNames: names)
        )
    }

    static func instructions(for toolSpecs: [ToolSpec]) throws -> String {
        let metadata = try promptMetadata(for: toolSpecs)
        return """


            You can use the tools listed below. When a tool is needed, reply with exactly one call and no other text:
            <llmini_tool_call>{"name":"tool_name","arguments":{"key":"value"}}</llmini_tool_call>
            After receiving a tool result, either call another tool or answer the user normally. Never invent a tool result. Never claim that an action was completed unless both the matching tool call and its successful tool_result were received.
            Onyx/ATEM calls using <atem:function_calls> are also accepted.
            Available tools (JSON Schema):
            \(metadata.schemaJSON)
            """
    }

    static func atemEnvelope(for call: ToolCall) throws -> String {
        guard validToolName(call.function.name) else {
            throw NSError(domain: "GGUFToolProtocol", code: 4, userInfo: [
                NSLocalizedDescriptionKey: "The GGUF tool call name is invalid."
            ])
        }
        var output = "<atem:function_calls>\n<atem:invoke name=\"\(call.function.name)\">\n"
        for key in call.function.arguments.keys.sorted() {
            guard validToolName(key), let value = call.function.arguments[key] else {
                throw NSError(domain: "GGUFToolProtocol", code: 5, userInfo: [
                    NSLocalizedDescriptionKey: "The GGUF tool argument name is invalid."
                ])
            }
            let data = try JSONSerialization.data(
                withJSONObject: value.anyValue,
                options: [.fragmentsAllowed, .sortedKeys]
            )
            guard let encoded = String(data: data, encoding: .utf8) else {
                throw NSError(domain: "GGUFToolProtocol", code: 6, userInfo: [
                    NSLocalizedDescriptionKey: "The GGUF tool argument is invalid."
                ])
            }
            output += "<atem:parameter name=\"\(key)\">\(encoded)</atem:parameter>\n"
        }
        output += "</atem:invoke>\n</atem:function_calls>"
        return output
    }

    static func calls(in output: String, nativeGemma: Bool = false) -> [ToolCall] {
        // Inkling first: its turn opens with its own header, and a call argument
        // may spell Harmony's `<|channel|>` (an agent editing that protocol).
        if InklingToolProtocol.hasRouting(output) { return InklingToolProtocol.decoded(output).calls }
        if HarmonyToolProtocol.hasRouting(output) { return HarmonyToolProtocol.decoded(output).calls }
        if nativeGemma { return (try? GemmaToolProtocol.parseGeneratedOutput(output)) ?? [] }
        var jsonCalls: [ToolCall] = []
        var atem: [ToolCall] = []
        for span in ToolCallScanner.scan(output) where span.complete && span.executable {
            let envelope = String(output[span.range])
            if envelope.hasPrefix("<llmini_tool_call>") {
                let payload = String(envelope.dropFirst("<llmini_tool_call>".count).dropLast("</llmini_tool_call>".count))
                guard let parsed = try? JSONDecoder().decode(JSONEnvelope.self, from: Data(payload.utf8)),
                      validToolName(parsed.name) else { continue }
                jsonCalls.append(ToolCall(function: .init(name: parsed.name, arguments: parsed.arguments)))
            } else if envelope.hasPrefix("<atem:function_calls>") {
                atem += atemCalls(in: String(envelope.dropFirst("<atem:function_calls>".count).dropLast("</atem:function_calls>".count)))
            } else if envelope.hasPrefix("<atem:invoke") { atem += atemCalls(in: envelope) }
        }
        return jsonCalls.isEmpty ? atem : jsonCalls
    }

    /// Only use after calls were parsed successfully. Keep the assistant's
    /// preceding prose separately from the structured calls and reasoning.
    static func proseBeforeCalls(in output: String) -> String {
        if InklingToolProtocol.hasRouting(output) { return ThinkingParser.parse(InklingToolProtocol.decoded(output).text).answer }
        if HarmonyToolProtocol.hasRouting(output) { return ThinkingParser.parse(HarmonyToolProtocol.decoded(output).text).answer }
        var normalizer = MLXOutputNormalizer.Stream(mapsThoughtChannel: true)
        let normalized = normalizer.consume(output) + normalizer.finish()
        let markers = [GemmaToolProtocol.callStart, DefaultToolProtocol.opening,
            "<llmini_tool_call>", "<atem:function_calls", "<atem:invoke",
            "<tool_call>", "<function name=", "<function="]
        let firstCall = markers.compactMap { normalized.range(of: $0)?.lowerBound }.min() ?? normalized.endIndex
        let firstThought = normalized.range(of: "<think>", range: normalized.startIndex..<firstCall)
        let implicitEnd = normalized.range(of: "</think>", range: normalized.startIndex..<firstCall)
        let thoughtEnd = firstThought.flatMap {
            normalized.range(of: "</think>", range: $0.upperBound..<normalized.endIndex)
        } ?? implicitEnd
        let searchStart = thoughtEnd?.upperBound ?? normalized.startIndex
        let start = markers.compactMap {
            normalized.range(of: $0, range: searchStart..<normalized.endIndex)?.lowerBound
        }.min()
        return ThinkingParser.parse(String(normalized[..<(start ?? normalized.endIndex)])).answer
            .trimmingCharacters(in: .whitespacesAndNewlines)
    }

    static func containsMalformedCallIntent(_ output: String, nativeGemma: Bool = false) -> Bool {
        if InklingToolProtocol.hasRouting(output) { return InklingToolProtocol.decoded(output).malformed }
        if HarmonyToolProtocol.hasRouting(output) { return HarmonyToolProtocol.decoded(output).malformed }
        if nativeGemma {
            do { _ = try GemmaToolProtocol.parseGeneratedOutput(output); return false }
            catch { return GemmaToolProtocol.containsCallIntent(output) }
        }
        guard calls(in: output, nativeGemma: nativeGemma).isEmpty else { return false }
        let lowered = output.lowercased()
        return lowered.contains("<llmini_tool_call")
            || lowered.contains("</llmini_tool_call>")
            || lowered.contains("<atem:function_calls")
            || lowered.contains("<atem:invoke")
    }

    /// llama.cpp's lazy grammar remains dormant for normal prose. As soon as
    /// the model emits the LLMmini call marker, it constrains the complete
    /// envelope to valid JSON and one of the registered tool names. Runtime
    /// schema validation still enforces the exact arguments for that tool.
    static func constrainedGrammar(toolNames: [String]) -> String {
        let alternatives = toolNames.sorted().map {
            "\"\\\"\($0)\\\"\""
        }.joined(separator: " | ")
        return #"""
            root ::= "<llmini_tool_call>" ws "{" ws "\"name\"" ws ":" ws name ws "," ws "\"arguments\"" ws ":" ws object ws "}" ws "</llmini_tool_call>"
            name ::= \#(alternatives)
            value ::= object | array | string | number | "true" | "false" | "null"
            object ::= "{" ws (string ws ":" ws value (ws "," ws string ws ":" ws value)*)? ws "}"
            array ::= "[" ws (value (ws "," ws value)*)? ws "]"
            string ::= "\"" characters "\""
            characters ::= ([^"\\\x7F\x00-\x1F] | "\\" (["\\/bfnrt] | "u" hex hex hex hex))*
            number ::= "-"? ("0" | [1-9] [0-9]*) ("." [0-9]+)? ([eE] [+-]? [0-9]+)?
            hex ::= [0-9a-fA-F]
            ws ::= [ \t\n\r]*
            """#
    }

    private static func atemCalls(in output: String) -> [ToolCall] {
        ToolCallScanner.scan(output).compactMap { span in
            guard span.complete, span.executable,
                  let function = FunctionXMLToolCallPolicy.xmlFunction(String(output[span.range]), atem: true),
                  validToolName(function.name) else { return nil }
            let arguments = function.arguments.mapValues { value in
                if case .string(let text) = value { return jsonValue(from: text) }
                return value
            }
            return ToolCall(function: .init(name: function.name, arguments: arguments))
        }
    }

    private static func jsonValue(from text: String) -> JSONValue {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        if let data = trimmed.data(using: .utf8),
           let value = try? JSONDecoder().decode(JSONValue.self, from: data) {
            // Preserve JSON's numeric/Boolean distinction recursively. Passing
            // JSONSerialization's NSNumber through JSONValue.from(Any) can
            // bridge 0/1 to Bool, turning valid ATEM read_file line arguments
            // into false/true before the strict runtime schema sees them.
            return value
        }
        return .string(text)
    }

    private static func validToolName(_ name: String) -> Bool {
        !name.isEmpty
            && name.utf8.count <= AgentToolbox.maxToolNameBytes
            && name.unicodeScalars.allSatisfy {
                CharacterSet.alphanumerics.union(
                    CharacterSet(charactersIn: "_.-")
                ).contains($0)
            }
    }
}

enum GGUFOutputNormalizer {
    private static let selfMarker = "to=self<|message|>"
    private static let userMarker = "to=user<|message|>"
    private static let fullUserMarker = "<|start|>assistant to=user<|message|>"
    /// An Onyx/ATEM call is its own message addressed to the tool:
    /// `<|start|>assistant to=<tool><|message|>`, or ` to=<tool><|message|>`
    /// when it opens the turn. Its header is routing, never display text.
    private static let callHeader = try! NSRegularExpression(
        pattern: #"(?:<\|start\|>assistant)?[ \t]*to=(?!self<\|message\|>|user<\|message\|>)[A-Za-z_][A-Za-z0-9_.\-]*<\|message\|>"#)

    static func displayText(
        from raw: String,
        thinkingEnabled: Bool,
        preservingLeadingWhitespace: Bool = false,
        harmony: Bool = false
    ) -> String {
        if InklingToolProtocol.hasRouting(raw) { return InklingToolProtocol.visibleText(raw) }
        if harmony || HarmonyToolProtocol.hasRouting(raw) { return HarmonyToolProtocol.decoded(raw).text }
        let ns = raw as NSString
        if raw.contains("<|message|>"),
           let call = callHeader.firstMatch(in: raw, range: NSRange(location: 0, length: ns.length)) {
            // A thought before the call ends where the call message begins.
            var shown = displayText(from: ns.substring(to: call.range.location), thinkingEnabled: thinkingEnabled,
                                    preservingLeadingWhitespace: preservingLeadingWhitespace)
            if shown.hasPrefix("<think>"), !shown.contains("</think>") { shown += "</think>\n" }
            let rest = ns.substring(from: NSMaxRange(call.range))
            let calls = callHeader.stringByReplacingMatches(in: rest, range: NSRange(location: 0, length: (rest as NSString).length),
                                                            withTemplate: "")
            return shown + cleaned(calls, preservingLeadingWhitespace: preservingLeadingWhitespace)
        }
        if let finalRange = raw.range(of: fullUserMarker, options: .backwards) {
            let answer = cleaned(
                String(raw[finalRange.upperBound...]),
                preservingLeadingWhitespace: preservingLeadingWhitespace
            )
            guard thinkingEnabled else { return answer }
            let prefix = String(raw[..<finalRange.lowerBound])
            let reasoning = reasoningText(from: prefix)
            guard !reasoning.isEmpty else { return answer }
            return "<think>\(reasoning)</think>\n\(answer)"
        }
        if let userRange = raw.range(of: userMarker) {
            return cleaned(
                String(raw[userRange.upperBound...]),
                preservingLeadingWhitespace: preservingLeadingWhitespace
            )
        }
        if let selfRange = raw.range(of: selfMarker) {
            guard thinkingEnabled else { return "" }
            let reasoning = cleaned(String(raw[selfRange.upperBound...]))
            return reasoning.isEmpty ? "<think>" : "<think>\(reasoning)"
        }
        return cleaned(
            raw,
            preservingLeadingWhitespace: preservingLeadingWhitespace
        )
    }

    private static func reasoningText(from prefix: String) -> String {
        guard let range = prefix.range(of: selfMarker) else { return "" }
        return cleaned(String(prefix[range.upperBound...]))
    }

    private static func cleaned(
        _ value: String,
        preservingLeadingWhitespace: Bool = false
    ) -> String {
        // Structural routing (`to=self`/`to=user`) has already been resolved by
        // the caller, so anything left here is protocol noise. Reuse
        // `MLXOutputNormalizer.sanitizedText` rather than keeping a second
        // marker list: this path had its own shorter list, which is exactly why
        // Gemma's `<|channel>thought` / `<channel|>` reached the user in Build
        // 121 even though those markers were already handled on the MLX path.
        let withoutMarkers = MLXOutputNormalizer
            .sanitizedText(value)
            .replacingOccurrences(of: "<|eom|>", with: "")
            .replacingOccurrences(of: "<|eot|>", with: "")
        guard preservingLeadingWhitespace else {
            return withoutMarkers.trimmingCharacters(in: .whitespacesAndNewlines)
        }
        var trailingTrimmed = withoutMarkers
        while trailingTrimmed.last?.isWhitespace == true {
            trailingTrimmed.removeLast()
        }
        return trailingTrimmed
    }
}
extension ChatController {

    func consumeGGUF(
        _ stream: AsyncThrowingStream<GGUFGenerationEvent, Error>,
        settings: ChatRunSettings,
        context: ChatRunContext,
        runID: RunSupervisor.RunID,
        runtime: RuntimeCoordinator,
        generationMeasurement: ModelGenerationMeasurement,
        firstPromptAlreadyIncluded: Bool = false
    ) async throws {
        try startStreamCheckpoints(context: context, runID: runID, runtime: runtime)
        guard let current = context.assistantMessage else {
            throw CancellationError()
        }
        let receiptRecorder = runtime.engine.contextInspection
        let receiptPassID = receiptRecorder?.currentPassID
        defer { persistReasoningReceipt(passID: receiptPassID, recorder: receiptRecorder, message: current) }
        let priorAssistantBytes = context.assistantOutputBytes
        var endedByLength = false
        var endedInsideReasoning = false
        var rawOutput = ""
        var rawOutputBytes = 0
        var presentedRawOutputBytes = 0
        // Native Gemma can omit a thought-channel opener and supply only its
        // closing marker later. An incomplete prefix cannot safely be shown
        // or checkpointed as an answer, even when Thinking is enabled.
        let buffersNativeGemmaOutput = runtime.engine.usesNativeGemmaTools
        let clock = ContinuousClock()
        var lastPresentation = clock.now
        var lastTelemetryPresentation = clock.now
        var contextMeter = ContextMeterLiveAccumulator(
            currentTokens: context.thread.contextTokens,
            firstPromptAlreadyIncluded: firstPromptAlreadyIncluded
        )

        func presentRawOutput() throws {
            guard rawOutputBytes != presentedRawOutputBytes else { return }
            let visible = buffersNativeGemmaOutput
                ? GemmaToolProtocol.displayText(rawOutput, thinkingEnabled: settings.thinkingEnabled)
                : GGUFOutputNormalizer.displayText(from: rawOutput, thinkingEnabled: settings.thinkingEnabled, harmony: runtime.engine.usesNativeHarmonyTools)
            let boundedVisible = ChatContentPolicy.boundedFragment(
                visible,
                maximumBytes: max(
                    0,
                    ChatContentPolicy.maxAssistantOutputBytes - priorAssistantBytes
                ),
                marker: ChatContentPolicy.outputLimitMarker
            )
            guard runtime.performIfRunning(runID, {
                updateOwnedModel(current) {
                    $0.content = boundedVisible.value
                }
                context.assistantOutputBytes = priorAssistantBytes
                    + boundedVisible.value.utf8.count
            }) else { throw CancellationError() }
            persistReasoningReceipt(passID: receiptPassID, recorder: receiptRecorder, message: current, onlyIfCut: true)
            try checkpointStream(context: context, bytes: rawOutputBytes - presentedRawOutputBytes)
            presentedRawOutputBytes = rawOutputBytes
            lastPresentation = clock.now
            if boundedVisible.wasTruncated {
                guard runtime.performIfRunning(runID, {
                    updateOwnedModel(current) { $0.chatOutputLimitStorage = current.chatOutputEndedInsideReasoning ? "reasoning" : "answer" }
                }) else { throw CancellationError() }
                try checkpointStream(context: context, force: true)
                throw ChatContentLimitError.assistantOutputTooLarge(
                    ChatContentPolicy.maxAssistantOutputBytes
                )
            }
        }

        for try await event in stream {
            try Task.checkCancellation()
            switch event {
            case .chunk(let chunk):
                if AgentPassScope.current?.observeFallback(chunk) == true { throw CancellationError() }
                let liveContextTokens = contextMeter.recordGeneratedUnit()
                if StreamPresentationPolicy.shouldPublishTelemetry(
                    elapsed: lastTelemetryPresentation.duration(to: clock.now)
                ) {
                    guard runtime.performIfRunning(runID, {
                        updateOwnedModel(context.thread) {
                            $0.contextTokens = liveContextTokens
                        }
                    }) else { throw CancellationError() }
                    lastTelemetryPresentation = clock.now
                    try checkpointStream(context: context)
                }
                let rawFragment = ChatContentPolicy.boundedFragment(
                    chunk,
                    maximumBytes: max(
                        0,
                        ChatContentPolicy.maxAssistantOutputBytes - rawOutputBytes
                    ),
                    marker: ChatContentPolicy.outputLimitMarker
                )
                rawOutput += rawFragment.value
                rawOutputBytes += rawFragment.value.utf8.count
                if !buffersNativeGemmaOutput, StreamPresentationPolicy.shouldFlush(
                    elapsed: lastPresentation.duration(to: clock.now),
                    bufferedBytes: rawOutputBytes - presentedRawOutputBytes
                ) || StreamPresentationPolicy.leavesThought(rawOutput, recentCharacters: rawFragment.value.count) {
                    try presentRawOutput()
                }
                if rawFragment.wasTruncated {
                    try presentRawOutput()
                    guard runtime.performIfRunning(runID, {
                        updateOwnedModel(current) { $0.chatOutputLimitStorage = current.chatOutputEndedInsideReasoning
                            || (buffersNativeGemmaOutput && current.content.isEmpty && settings.thinkingEnabled) ? "reasoning" : "answer" }
                    }) else { throw CancellationError() }
                    try checkpointStream(context: context, force: true)
                    throw ChatContentLimitError.assistantOutputTooLarge(
                        ChatContentPolicy.maxAssistantOutputBytes
                    )
                }
            case .progress(let tokensPerSecond):
                guard runtime.performIfRunning(runID, {
                    runtime.engine.publishLiveTokensPerSecond(tokensPerSecond)
                }) else { throw CancellationError() }
            case .info(let info):
                endedByLength = info.stopReason == .length
                endedInsideReasoning = info.endedInsideReasoning
                let completionMetrics = generationMeasurement.completed(
                    tokensPerSecond: info.tokensPerSecond,
                    at: clock.now
                )
                let completedContextTokens = ContextMeterPresentation.carriedTokenCount(
                    completed: contextMeter.recordCompletion(
                        promptTokenCount: info.promptTokenCount,
                        generationTokenCount: info.generationTokenCount),
                    reasoningTokens: droppedReasoningTokens(of: receiptPassID, recorder: receiptRecorder,
                        thread: context.thread, engine: runtime.engine, thinkingEnabled: settings.thinkingEnabled))
                guard runtime.performIfRunning(runID, {
                    persistCompletionMetrics(completionMetrics, to: current, runtime: runtime)
                    updateOwnedModel(context.thread) {
                        $0.contextTokens = completedContextTokens
                    }
                }) else { throw CancellationError() }
            }
        }
        // A cancelled AsyncThrowingStream may end without throwing. Do not
        // publish its unfinished channel while joining the cancelled run.
        try Task.checkCancellation()
        try presentRawOutput()
        if endedByLength {
            let insideReasoning = endedInsideReasoning || current.chatOutputEndedInsideReasoning
            guard runtime.performIfRunning(runID, {
                updateOwnedModel(current) { $0.chatOutputLimitStorage = insideReasoning ? "reasoning" : "answer" }
            }) else { throw CancellationError() }
        }
        try checkpointStream(context: context, force: true)
    }

    func performGGUFAgentTurns(
        messages baseMessages: [GGUFChatMessage],
        originalPrompt: String,
        overviewRequest: Bool,
        noToolCallLimits: AgentGenerationWatchdogPolicy.Limits,
        keepsTranscriptForFollowUp: Bool = false,
        tools: [ToolSpec],
        settings: ChatRunSettings,
        context: ChatRunContext,
        runID: RunSupervisor.RunID,
        runtime: RuntimeCoordinator,
        reviewTextCompletion: @escaping @Sendable (
            String
        ) async -> AgentRuntime.CompletionReview,
        reviewToolPassAnswer: @escaping @Sendable (
            String
        ) async -> AgentRuntime.CompletionReview,
        forceCouncilSynthesis: Bool = false,
        requestPostVerificationFinalization: @escaping @Sendable () async
            -> AgentRuntime.PostVerificationFinalizationReview,
        onToolOutputShortened: @escaping @Sendable (String) async -> Void,
        onContextCompacted: @escaping @Sendable (String, Int, Bool) async -> Void,
        notePassDiagnostic: @escaping @Sendable (String) async -> Void = { _ in },
        reasoningRecoveryBudget: AgentReasoningRecoveryBudget,
        dispatch: @escaping @Sendable (ToolCall) async throws -> String,
        goalControl: AgentGoalTurnControl? = nil,
        steeringBoundary: (@MainActor () async throws -> String?)? = nil,
        refreshSystem: (@MainActor @Sendable () async throws -> String)? = nil,
        currentPlan: (@MainActor @Sendable () async -> String?)? = nil,
        planReminder: (@MainActor @Sendable () async -> String?)? = nil,
        planFinalReminder: (@MainActor @Sendable () async -> String?)? = nil,
        currentAgentState: (@MainActor @Sendable () async -> AgentRuntime.AgentState?)? = nil,
        beforeContextCompaction: (@MainActor @Sendable () async -> Void)? = nil,
        reasoningBudgetKind: (@MainActor @Sendable (Bool, Bool) async -> AgentReasoningBudgetKind?)? = nil
    ) async throws {
        try startStreamCheckpoints(context: context, runID: runID, runtime: runtime)
        guard var current = context.currentMessage ?? context.assistantMessage else {
            throw CancellationError()
        }
        var messages = baseMessages
        let useDefaultProtocol = runtime.engine.usesDefaultToolProtocol

        try beginFullHistoryContextMeter(
            for: context.thread,
            runID: runID,
            runtime: runtime
        )

        var contentBeforePass = ""
        var reasoningReceiptsBeforePass: Data?
        var outputBytesBeforePass = 0
        var pendingToolReasoning: String?
        var pendingToolContent = ""
        var lastAnswerOutput: String?
        var frozenMessageCount = 0
        var pendingPromptCostPassID: UUID?
        var prefixObservation = AgentPrefixStabilityObservation()
        var planDelivery = AgentPlanning.Delivery(resuming: context.resumesPersistedRun)
        var contextCompactionAttempted = false
        var lastCompactedPromptTokens = (await currentAgentState?())?.lastCompactedPromptTokensStorage
            ?? context.runRecord?.runtimeState?.lastCompactedPromptTokensStorage
        var lastPromptObservation: GGUFChatMessage?
        let memoryReviewWorkspace = context.runRecord?.runtimeState?.workspaceRootBindingStorage
        let adapter = AgentTurnAdapter(
            toolNames: ToolCallMarkupPresentationPolicy.names(in: tools),
            generate: { [self] request in
                let contextTiming = AgentPassTimingScope.current?.clock.begin(.contextBuild)
                defer { contextTiming?.end() }
                pendingPromptCostPassID = nil
                let deliveredPlan = await currentPlan?()
                if let deliveredPlan {
                    runtime.engine.contextInspection?.attribute([
                        .init(text: deliveredPlan, kind: .system, source: .application, role: "user", tokenCategory: .plan),
                        .init(text: deliveredPlan, kind: .system, source: .application, role: "tool", tokenCategory: .plan)
                    ])
                }
                planDelivery.deliver(deliveredPlan, into: &messages)
                contentBeforePass = current.content
                reasoningReceiptsBeforePass = current.reasoningLimitData
                outputBytesBeforePass = context.assistantOutputBytes
                runtime.engine.contextInspection?.setCompactionTrigger(ContextCompactionCountdown.agent(
                    window: runtime.engine.effectiveContextTokens, ratio: settings.automaticCompactionTriggerRatio,
                    lastCompactedPromptTokens: lastCompactedPromptTokens))
                try await runtime.waitForHeavyOperation()
                try Task.checkCancellation()
                if request.partialReport { context.computerPartialReportRequested = true }
                var passMaximumOutputTokens = 1
                try await context.agentAttachments?.validateSourcesAsync()
                messages = try await refreshAgentAttachments(messages, context: context)
                let passReasoningStrength = settings.reasoningStrength
                let passTools = tools
                let passToolPrompt = useDefaultProtocol ? nil : try GGUFToolProtocol.promptMetadata(for: passTools)
                var transcriptMessages = messages
                var modelMessages = transcriptMessages
                var reportObservation = request.partialReport
                    ? ComputerAppObservationPrompt.reportText(evidence: context.computerEvidence,
                        lastObservation: context.computerReportObservation,
                        maximumHistoryBytes: context.computerHistoryPromptBytes).map { GGUFChatMessage(role: "user", content: $0) }
                    : computerGGUFObservation(context: context)
                if !request.partialReport {
                    reportObservation = context.mcpImageObservation.merging(reportObservation)
                }
                lastPromptObservation = reportObservation
                if let observation = reportObservation {
                    modelMessages.append(observation)
                }
                if useDefaultProtocol { modelMessages = try DefaultToolProtocol.ggufMessages(modelMessages) }
                var exactPromptTokenCount = try await preflightGGUFAgentContext(
                    messages: modelMessages,
                    maximumOutputTokens: passMaximumOutputTokens,
                    reasoningStrength: passReasoningStrength,
                    toolPrompt: passToolPrompt,
                    runtime: runtime
                )
                // A clean context the harness asked for (spec 5.3 L2).
                let harnessRebase = context.harness?.takeRebaseRequest()
                if let harnessRebase, exactPromptTokenCount == nil || runtime.engine.effectiveContextTokens == nil {
                    context.harness?.rebaseNotApplied(harnessRebase)
                }
                if !contextCompactionAttempted || harnessRebase != nil, let projected = exactPromptTokenCount,
                   let contextWindow = runtime.engine.effectiveContextTokens,
                   harnessRebase != nil || AgentMeasuredTranscriptPolicy.shouldCompact(tokens: projected,
                       window: contextWindow, ratio: settings.automaticCompactionTriggerRatio,
                       lastCompactedPromptTokens: lastCompactedPromptTokens) {
                    contextCompactionAttempted = true
                    let measureCandidate: @MainActor ([GGUFChatMessage]) async throws -> Int? = { candidate in
                        var prompt = candidate
                        if let observation = reportObservation { prompt.append(observation) }
                        if useDefaultProtocol { prompt = try DefaultToolProtocol.ggufMessages(prompt) }
                        return try await preflightGGUFAgentContext(messages: prompt, maximumOutputTokens: 1,
                            reasoningStrength: passReasoningStrength, toolPrompt: passToolPrompt, runtime: runtime)
                    }
                    let workingTarget = AgentMeasuredTranscriptPolicy.workingTarget(window: contextWindow,
                        ratio: settings.automaticCompactionTriggerRatio) ?? contextWindow
                    let recordTarget = AgentSessionRecord.targetTokens(window: contextWindow)
                    // As in the MLX loop. llama.cpp renders the model's own
                    // template, which may insist on alternating roles: the record
                    // goes behind the task text.
                    let number = ((await currentAgentState?())?.contextCompactionCount ?? 0) + 1
                    let record = try await AgentMeasuredTranscriptPolicy.compactToSessionRecord(messages, task: originalPrompt,
                        number: number, placement: .behindTask, target: recordTarget,
                        hardLimit: harnessRebase != nil ? contextWindow : (projected >= contextWindow ? workingTarget : nil),
                        softLimit: harnessRebase != nil || projected >= contextWindow ? nil
                            : AgentMeasuredTranscriptPolicy.softRecordLimit(window: contextWindow,
                                ratio: settings.automaticCompactionTriggerRatio, prompt: projected),
                        maximumKeptTurns: harnessRebase != nil ? 0 : nil, notes: harnessRebase?.notes ?? [],
                        measure: measureCandidate)
                    var fitting: (messages: [GGUFChatMessage], tokens: Int?)?
                    var compactionDiagnostic = "Working context compacted: current files, plan, requirements, errors and recent turns retained"
                    switch record {
                    case .rewrite(let candidate, let tokens, let plan)?:
                        fitting = (candidate, tokens)
                        compactionDiagnostic = AgentMeasuredTranscriptPolicy.sessionRecordDiagnostic(plan, tokens: tokens,
                            before: projected, target: recordTarget)
                    case .retain?:
                        fitting = nil
                    case nil:
                        fitting = try await AgentMeasuredTranscriptPolicy.compactToFit(messages, task: originalPrompt,
                            contextLimit: workingTarget, measure: measureCandidate)
                    }
                    let compacted = fitting?.messages ?? messages
                    var candidateMessages = compacted
                    if let observation = reportObservation { candidateMessages.append(observation) }
                    if useDefaultProtocol { candidateMessages = try DefaultToolProtocol.ggufMessages(candidateMessages) }
                    // A clean context the harness asked for is taken whenever it fits the window.
                    if let compactedTokens = fitting?.tokens,
                       compactedTokens < projected || (harnessRebase != nil && record != nil && compactedTokens < contextWindow) {
                        // Review current results before replacing the live history.
                        await self.reviewAgentMemory(messages: compacted, tools: tools,
                            settings: settings, runtime: runtime, chat: context.thread.runtimeDescriptor.identity, beforeCompaction: true,
                            expectedWorkspace: memoryReviewWorkspace, diagnostic: notePassDiagnostic)
                        await beforeContextCompaction?()
                        try Task.checkCancellation()
                        messages = compacted
                        modelMessages = candidateMessages
                        context.harness?.noteRebase(requested: harnessRebase)
                        exactPromptTokenCount = compactedTokens
                        lastCompactedPromptTokens = compactedTokens
                        await onContextCompacted(compactionDiagnostic, compactedTokens, true)
                    } else {
                        // Protected content may already be irreducible, or no record
                        // reaches the target. Remember this measured attempt
                        // without rewriting history or running a memory turn again on
                        // the next small append. A clean context the harness asked for and
                        // could not get is tried again.
                        if let harnessRebase {
                            context.harness?.rebaseNotApplied(harnessRebase)
                        } else {
                            lastCompactedPromptTokens = projected
                        }
                        if case .retain(let smallest, let target)? = record {
                            await onContextCompacted(AgentMeasuredTranscriptPolicy.sessionRecordRetained(
                                smallest: smallest, target: target, prompt: projected), projected, false)
                        } else {
                            await onContextCompacted("Working context retained; protected content is already compact",
                                                     projected, false)
                        }
                    }
                }
                if let exactPromptTokenCount {
                    if case let .exceeds(requiredTokens, limit) = ContextBudgetPolicy.decision(
                        promptTokens: exactPromptTokenCount,
                        reservedOutputTokens: passMaximumOutputTokens,
                        contextLimit: runtime.engine.effectiveContextTokens
                    ) {
                        throw ChatContentLimitError.contextWindowExceeded(
                            requiredTokens: requiredTokens,
                            limit: limit
                        )
                    }
                    try replaceContextMeter(
                        with: exactPromptTokenCount,
                        for: context.thread,
                        runID: runID,
                        runtime: runtime
                    )
                }
                var passSampling = settings.parameters
                // D3 at L2: a raised presence penalty over a wide window for a few passes.
                if let raised = context.harness?.raisedPresence {
                    passSampling.presencePenalty = max(passSampling.presencePenalty ?? 0, raised.penalty)
                    passSampling.presenceContextSize = max(passSampling.presenceContextSize, raised.contextTokens)
                }
                await notePassDiagnostic(AgentPassSampling(passSampling, source: settings.generationSettings.samplingSource, fieldSources: settings.generationSettings.samplingFieldSources).traceSummary)
                runtime.engine.contextInspection?.attributeRenderedTools(
                    original: transcriptMessages.map { ($0.role, $0.content) },
                    rendered: modelMessages.map { ($0.role, $0.content) })
                if let observation = reportObservation {
                    runtime.engine.contextInspection?.attribute([.init(text: observation.content,
                        kind: .observations, source: settings.computerAppAccess.map { ComputerAppBrowserPolicy.isBrowser($0.bundleIdentifier) } == true ? .browser : .tool, role: observation.role)])
                }
                frozenMessageCount = messages.count
                if let exactPromptTokenCount {
                    // The production GGUF preflight always tokenizes. Nil is
                    // exclusive to the DEBUG model-free stream test seam.
                    passMaximumOutputTokens = try GenerationPolicy.agentOutputLimit(
                        requested: settings.generationSettings.maxTokens,
                        promptTokens: exactPromptTokenCount,
                        contextTokens: runtime.engine.effectiveContextTokens
                    ) ?? Int.max
                }
                await notePassDiagnostic(prefixObservation.record(system: modelMessages.first(where: { $0.role == "system" })?.content ?? "", tools: passTools, messages: modelMessages))
                while let tail = try await request.preGeneration?() {
                    await notePassDiagnostic("message delivered before generation: pass=\(request.passIndex)")
                    // Canonical history was appended by the driver callback;
                    // these are the already assembled engine/cache copies.
                    transcriptMessages.append(.init(role: "user", content: tail))
                    modelMessages.append(.init(role: "user", content: tail))
                    contentBeforePass = current.content
                    reasoningReceiptsBeforePass = current.reasoningLimitData
                    outputBytesBeforePass = context.assistantOutputBytes
                    frozenMessageCount = messages.count
                    exactPromptTokenCount = try await preflightGGUFAgentContext(messages: modelMessages,
                        maximumOutputTokens: 1, reasoningStrength: passReasoningStrength,
                        toolPrompt: passToolPrompt, runtime: runtime)
                    if let count = exactPromptTokenCount {
                        if case let .exceeds(requiredTokens, limit) = ContextBudgetPolicy.decision(
                            promptTokens: count, reservedOutputTokens: 1,
                            contextLimit: runtime.engine.effectiveContextTokens) {
                            throw ChatContentLimitError.contextWindowExceeded(requiredTokens: requiredTokens, limit: limit)
                        }
                        try replaceContextMeter(with: count, for: context.thread, runID: runID, runtime: runtime)
                        passMaximumOutputTokens = try GenerationPolicy.agentOutputLimit(
                            requested: settings.generationSettings.maxTokens, promptTokens: count,
                            contextTokens: runtime.engine.effectiveContextTokens) ?? Int.max
                    }
                    runtime.engine.contextInspection?.attributeRenderedTools(
                        original: transcriptMessages.map { ($0.role, $0.content) },
                        rendered: modelMessages.map { ($0.role, $0.content) })
                    await notePassDiagnostic(prefixObservation.record(system: modelMessages.first(where: { $0.role == "system" })?.content ?? "",
                        tools: passTools, messages: modelMessages))
                }
                var contextMeter = ContextMeterLiveAccumulator(currentTokens: exactPromptTokenCount ?? 0,
                    firstPromptAlreadyIncluded: exactPromptTokenCount != nil)
                let generationMeasurement = ModelGenerationMeasurement()
                beginStoppedAgentPassCapture(context: context, runtime: runtime)
                contextTiming?.end()
                runtime.engine.contextInspection?.setCompactionTrigger(ContextCompactionCountdown.agent(
                    window: runtime.engine.effectiveContextTokens, ratio: settings.automaticCompactionTriggerRatio,
                    lastCompactedPromptTokens: lastCompactedPromptTokens))
                let stream = try runtime.engine.ggufStream(
                    messages: modelMessages,
                    temperature: Double(passSampling.temperature),
                    topP: Double(passSampling.topP),
                    topK: passSampling.topK,
                    sampling: passSampling,
                    maximumOutputTokens: passMaximumOutputTokens,
                    reasoningStrength: passReasoningStrength,
                    toolPrompt: passToolPrompt,
                    reasoningBudget: runtime.engine.agentReasoningBudget(thinkingEnabled: settings.thinkingEnabled,
                        reasoningStrength: passReasoningStrength),
                    isAgentPass: true
                )
                if let reasoning = runtime.engine.lastAgentPassReasoning {
                    await notePassDiagnostic(reasoning.traceSummary)
                }
                // The pass this stream belongs to; its cost appears only at the join.
                let promptCostPassID = runtime.engine.promptCostPassID
                pendingPromptCostPassID = promptCostPassID
                let receiptRecorder = runtime.engine.contextInspection
                let receiptPassID = receiptRecorder?.currentPassID
                defer { persistReasoningReceipt(passID: receiptPassID, recorder: receiptRecorder, message: current) }
                var output = ""
                var outputBytes = 0
                var stopReason: GGUFGenerationStopReason?
                var endedInsideReasoning = false
                // The pass's thought as it is written: shown in the answer while
                // the pass runs, as an MLX pass shows it, and taken back before
                // the finished pass is projected. Only the thought: protocol
                // text and calls never reach the message this way.
                var presentedThought = ""
                let showsLiveThought = !request.finalizing && settings.thinkingEnabled
                var lastThoughtPresentation = ContinuousClock().now
                @MainActor func presentLiveThought() throws {
                    let display = runtime.engine.usesNativeGemmaTools
                        ? GemmaToolProtocol.displayText(output, thinkingEnabled: true)
                        : GGUFOutputNormalizer.displayText(from: output, thinkingEnabled: true,
                            preservingLeadingWhitespace: request.continuesResponse, harmony: runtime.engine.usesNativeHarmonyTools)
                    let thought = LiveThoughtProjection.block(display)
                    lastThoughtPresentation = ContinuousClock().now
                    guard thought != presentedThought else { return }
                    presentedThought = thought
                    guard runtime.performIfRunning(runID, {
                        updateOwnedModel(current) { $0.content = contentBeforePass + thought }
                    }) else { throw CancellationError() }
                }
                // A pass that ends before its projection (Stop, an error, a
                // limit) leaves the message as it was before the pass, as a
                // pass without a live thought does.
                var liveThoughtTakenBack = false
                defer {
                    if !presentedThought.isEmpty, !liveThoughtTakenBack {
                        updateOwnedModel(current) { $0.content = contentBeforePass }
                    }
                }
                defer {
                    if context.stoppedAgentPassCapture != nil {
                        let normalized = runtime.engine.usesNativeGemmaTools
                            ? GemmaToolProtocol.displayText(output, thinkingEnabled: settings.thinkingEnabled)
                            : GGUFOutputNormalizer.displayText(from: output,
                                thinkingEnabled: settings.thinkingEnabled,
                                preservingLeadingWhitespace: request.continuesResponse, harmony: runtime.engine.usesNativeHarmonyTools)
                        let display = ToolCallMarkupPresentationPolicy.visibleText(
                            (presentedThought.isEmpty ? current.content : contentBeforePass) + normalized,
                            toolNames: ToolCallMarkupPresentationPolicy.names(in: passTools))
                        context.stoppedAgentPassDisplayText = AgentStoppedPassCapture.displaySuffix(display)
                    }
                }
                defer {
                    RawProtocolTrace.shared.record(output, backend: useDefaultProtocol ? "gguf-default" : "gguf-native",
                        finishReason: stopReason.map { String(describing: $0) })
                }
                let reasoningWatchdogInterruption: AgentGenerationWatchdogPolicy.Interruption? = nil
                var watchdog = AgentGenerationWatchdogPolicy(stopsComputerWhitespace: true /* Build245: any Agent run; Gemma 4 blank lines */)
                let clock = ContinuousClock()
                var lastTelemetryPresentation = clock.now
                var generationStartedAt: ContinuousClock.Instant?
                defer {
                    if let capture = AgentPassScope.current, capture.wasRequested {
                        capture.record(AgentCompletedCallPrefix.calls(in: output, tools: passTools,
                            nativeGemma: runtime.engine.usesNativeGemmaTools))
                    }
                }
                generationLoop: for try await event in stream {
                    if case .chunk(let chunk) = event {
                        context.stoppedAgentPassCapture?.appendFallback(chunk)
                    }
                    try Task.checkCancellation()
                    switch event {
                    case .chunk(let chunk):
                if AgentPassScope.current?.observeFallback(chunk) == true { throw CancellationError() }
                        let startedAt = generationStartedAt ?? clock.now
                        generationStartedAt = startedAt
                        watchdog.observe(chunk)
                        let liveContextTokens = contextMeter.recordGeneratedUnit()
                        if StreamPresentationPolicy.shouldPublishTelemetry(
                            elapsed: lastTelemetryPresentation.duration(to: clock.now)
                        ) {
                            guard runtime.performIfRunning(runID, {
                                updateOwnedModel(context.thread) {
                                    $0.contextTokens = liveContextTokens
                                }
                            }) else { throw CancellationError() }
                            lastTelemetryPresentation = clock.now
                            try checkpointStream(context: context)
                        }
                        output += chunk
                        outputBytes += chunk.utf8.count
                        if showsLiveThought, StreamPresentationPolicy.shouldFlush(
                            elapsed: lastThoughtPresentation.duration(to: ContinuousClock().now), bufferedBytes: 0)
                            || StreamPresentationPolicy.leavesThought(output, recentCharacters: chunk.count) {
                            try presentLiveThought()
                        }
                    case .progress(let tokensPerSecond):
                        guard runtime.performIfRunning(runID, {
                            runtime.engine.publishLiveTokensPerSecond(tokensPerSecond)
                        }) else { throw CancellationError() }
                    case .info(let info):
                        stopReason = info.stopReason
                        endedInsideReasoning = info.endedInsideReasoning
                        let completionMetrics = generationMeasurement.completed(
                            tokensPerSecond: info.tokensPerSecond,
                            at: ContinuousClock().now
                        )
                        let completedContextTokens = contextMeter.recordCompletion(
                            promptTokenCount: info.promptTokenCount,
                            generationTokenCount: info.generationTokenCount
                        )
                        guard runtime.performIfRunning(runID, {
                            persistCompletionMetrics(completionMetrics, to: current, runtime: runtime)
                            updateOwnedModel(context.thread) {
                                $0.contextTokens = completedContextTokens
                            }
                        }) else { throw CancellationError() }
                    }
                }

                if !Task.isCancelled {
                    completeStoppedAgentPassCapture(context: context, runtime: runtime)
                }
                if runtime.engine.lastAgentPassEndedAtForeignRoleMarker {
                    await notePassDiagnostic("pass ended at a foreign role marker")
                }
                let nativeGemma = runtime.engine.usesNativeGemmaTools
                let calls: [ToolCall]
                var malformed: Bool
                if useDefaultProtocol {
                    let raw = nativeGemma ? GemmaToolProtocol.displayText(output, thinkingEnabled: true) : output
                    do {
                        let parsed = try DefaultToolProtocol.parse(raw, tools: passTools, generationID: UUID().uuidString,
                            finishReason: stopReason == .stop ? "stop" : "length").calls
                        // A model under the default protocol may still answer in
                        // its own format (MiMo GGUF: <tool_call><function=…>).
                        calls = parsed.isEmpty ? FunctionXMLToolCallPolicy.extract(from: raw).calls : parsed
                        malformed = false
                    } catch {
                        // Any unreadable call is a malformed attempt the model
                        // retries; the parse error never ends the task.
                        calls = []; malformed = true
                    }
                } else {
                    let own = GGUFToolProtocol.calls(in: output, nativeGemma: nativeGemma)
                    // The same text reader as MLX: a model answering in its
                    // own format (MiMo's <tool_call><function=…>{json}) is read,
                    // not taken for a final answer.
                    // Inkling executes only its own call blocks; raw output
                    // would also expose calls drafted inside its thinking.
                    let extracted = own.isEmpty && !nativeGemma && !InklingToolProtocol.hasRouting(output)
                        ? FunctionXMLToolCallPolicy.extract(from: output).calls : []
                    calls = own.isEmpty ? extracted : own
                    malformed = calls.isEmpty
                        && GGUFToolProtocol.containsMalformedCallIntent(output, nativeGemma: nativeGemma)
                }
                if calls.isEmpty {
                    let names = ToolCallMarkupPresentationPolicy.names(in: passTools)
                    malformed = InklingToolProtocol.attemptedCall(in: output, toolNames: names)
                        ?? ToolCallMarkupPresentationPolicy.containsMarkup(in: output, toolNames: names)
                }
                let visible = ToolCallMarkupPresentationPolicy.visibleText(nativeGemma
                    ? GemmaToolProtocol.displayText(output,
                        thinkingEnabled: !request.finalizing && settings.thinkingEnabled,
                        preservingLeadingWhitespace: request.continuesResponse)
                    : GGUFOutputNormalizer.displayText(
                        from: output,
                        thinkingEnabled: !request.finalizing && settings.thinkingEnabled,
                        preservingLeadingWhitespace: request.continuesResponse, harmony: runtime.engine.usesNativeHarmonyTools
                    ), toolNames: ToolCallMarkupPresentationPolicy.names(in: passTools))
                // Protocol output remains private. Only a usable text pass is
                // projected into the current answer; driver decides its acceptance.
                if !presentedThought.isEmpty {
                    // The live thought gives way to the finished pass below.
                    guard runtime.performIfRunning(runID, {
                        updateOwnedModel(current) { $0.content = contentBeforePass }
                    }) else { throw CancellationError() }
                    liveThoughtTakenBack = true
                }
                if !malformed, reasoningWatchdogInterruption == nil {
                    let presented = calls.isEmpty ? visible : ThinkingParser.parse(visible).answer
                    guard runtime.performIfRunning(runID, {
                        let appended = appendChunk(
                            presented, to: current,
                            thinkingEnabled: !request.finalizing && settings.thinkingEnabled,
                            preOpensThinking: false,
                            remainingRunBytes: max(0, ChatContentPolicy.maxAssistantOutputBytes - current.content.utf8.count)
                        )
                        context.assistantOutputBytes += appended.bytes
                    }) else { throw CancellationError() }
                }
                try checkpointStream(context: context, force: true)
                context.appLaunchObservation = nil
                context.mcpImageObservation = MCPImageObservation()
                contextCompactionAttempted = false
                lastAnswerOutput = calls.isEmpty && !malformed && reasoningWatchdogInterruption == nil
                    ? output : nil
                return AgentTurnPassResult(
                    // Same typing as MLX: "3" for an integer argument is 3.
                    calls: NativeToolCallArgumentPolicy.typed(calls, tools: passTools),
                    transcriptText: output, visibleText: visible,
                    answerText: current.content,
                    stop: AgentTurnStopReason(gguf: stopReason),
                    malformedToolIntent: malformed,
                    interruption: reasoningWatchdogInterruption,
                    endedInsideReasoning: endedInsideReasoning,
                    promptCostPassID: promptCostPassID,
                    inspectionPassID: receiptPassID,
                    prefixDigest: context.harness == nil ? nil : {
                        let rows = AgentMeasuredTranscriptPolicy.sessionRecordRows(modelMessages)
                        let count = AgentSessionRecord.headRowCount(rows, task: originalPrompt) ?? 0
                        return AgentHarnessRunMonitor.prefixDigest(system: "", tools: nil, toolPrompt: passToolPrompt?.schemaJSON,
                            head: modelMessages.prefix(count).map { (role: $0.role,
                                content: AgentSessionRecord.splitRecord($0.content).base) })
                    }()
                )
            },
            apply: { [self] event in
                switch event {
                case .assistantPass(let pass):
                    pendingToolReasoning = pass.calls.isEmpty ? nil : ToolTurnReasoningCarrier.bounded(
                        ToolTurnReasoningCarrier.thought(in: pass.transcriptText))
                    pendingToolContent = pass.calls.isEmpty ? "" : GGUFToolProtocol.proseBeforeCalls(in: pass.transcriptText)
                    if pass.calls.isEmpty { messages.append(.init(role: "assistant", content: pass.transcriptText)) }
                case .toolRequest(let call, _):
                    var request = GGUFChatMessage(role: "assistant", content: try useDefaultProtocol
                        ? DefaultToolProtocol.requestText(call) : GGUFToolProtocol.atemEnvelope(for: call),
                        recipient: useDefaultProtocol ? nil : call.function.name)
                    // A model's own template renders this structured call instead.
                    request.toolCalls = [call]; request.nativeContent = pendingToolContent
                    request.reasoningContent = pendingToolReasoning
                    if useDefaultProtocol {
                        let thought = pendingToolReasoning.map { $0.isEmpty ? "" : "<think>" + $0 + "</think>\n" } ?? ""
                        request.content = thought + pendingToolContent + request.content
                    }
                    pendingToolReasoning = nil
                    pendingToolContent = ""
                    messages.append(request)
                case .toolResponse(let call, let result):
                    runtime.engine.contextInspection?.attribute([.init(text: result, kind: .observations,
                        source: .tool(call.function.name, browser: settings.computerAppAccess.map { ComputerAppBrowserPolicy.isBrowser($0.bundleIdentifier) } == true), role: "tool")])
                    var response = GGUFChatMessage(role: "tool", content: try useDefaultProtocol
                        ? DefaultToolProtocol.resultText(call, content: result) : result, name: call.function.name)
                    response.toolCallID = call.id; response.nativeContent = result
                    messages.append(response)
                case .instruction(let text):
                    AgentMeasuredTranscriptPolicy.appendNotice(text, to: &messages, frozenCount: frozenMessageCount)
                case .ownerInstruction(let text), .planningInstruction(let text):
                    messages.append(.init(role: "user", content: text))
                case .beginResponseSegment:
                    try beginAgentResponseSegment(context: context, runID: runID, runtime: runtime)
                    guard let next = context.currentMessage else { throw CancellationError() }
                    current = next
                case .discardResponseAttempt:
                    try discardAgentResponseAttempt(context: context, runID: runID, runtime: runtime)
                    guard let next = context.currentMessage else { throw CancellationError() }
                    current = next
                case .publishFallback(let text):
                    guard runtime.performIfRunning(runID, {}) else { throw CancellationError() }
                    try discardAgentResponseAttempt(context: context, runID: runID, runtime: runtime)
                    guard let destination = context.currentMessage else { throw CancellationError() }
                    let fragment = ChatContentPolicy.boundedFragment(text, maximumBytes: ChatContentPolicy.maxAssistantOutputBytes)
                    guard !fragment.wasTruncated else {
                        throw ChatContentLimitError.assistantOutputTooLarge(ChatContentPolicy.maxAssistantOutputBytes)
                    }
                    updateOwnedModel(destination) {
                        $0.content = fragment.value
                    }
                    context.assistantOutputBytes += fragment.value.utf8.count
                case .restoreInterruptedPass:
                    updateOwnedModel(current) {
                        $0.content = contentBeforePass
                        $0.reasoningLimitData = reasoningReceiptsBeforePass
                    }
                    context.assistantOutputBytes = outputBytesBeforePass
                    context.displayTranscriptDivergedFromModelCache = true
                }
            },
            finishPass: { cancel in
                let expectedPassID = pendingPromptCostPassID
                pendingPromptCostPassID = nil
                await runtime.engine.finishAgentPass(cancel: cancel)
                guard !cancel, !Task.isCancelled, let expectedPassID,
                      let cost = runtime.engine.completedPromptCost,
                      cost.passID == expectedPassID else {
                    return
                }
                await notePassDiagnostic(Self.agentPromptCostDiagnostic(cost))
                if let interruptedID = context.pendingDeliverNowReceipt {
                    context.pendingDeliverNowReceipt = nil
                    await notePassDiagnostic("deliver_now first_completed_pass interruptedPassID=\(interruptedID) passID=\(cost.passID) cachedTokens=\(cost.cachedTokens.map(String.init) ?? "unmeasured") prefixReuseSupported=\(cost.prefixReuseSupported.map(String.init) ?? "unmeasured")")
                }
            },
            observePass: { runtime.observeModelPass($0) },
            recordWallTime: { timing in
                if let pass = runtime.engine.contextInspection?.snapshot.passes.last,
                   pass.wallTime?.intervalID == timing.intervalID,
                   pass.backend != "MLX", let line = pass.coldPrefillLine {
                    await notePassDiagnostic(line)
                }
                runtime.engine.contextInspection?.recordWallTime(timing,
                    passID: runtime.engine.contextInspection?.currentPassID)
                await notePassDiagnostic(timing.line)
            },
            recoverContextOverflow: { error in
                guard !contextCompactionAttempted,
                      let measured = AgentMeasuredTranscriptPolicy.overflowMeasurement(error) else { return false }
                contextCompactionAttempted = true
                let measureCandidate: @MainActor ([GGUFChatMessage]) async throws -> Int? = { candidate in
                    var prompt = candidate
                    if let observation = lastPromptObservation { prompt.append(observation) }
                    if useDefaultProtocol { prompt = try DefaultToolProtocol.ggufMessages(prompt) }
                    return try await self.preflightGGUFAgentContext(messages: prompt, maximumOutputTokens: 1,
                        reasoningStrength: settings.reasoningStrength,
                        toolPrompt: useDefaultProtocol ? nil : try GGUFToolProtocol.promptMetadata(for: tools),
                        runtime: runtime)
                }
                // The session record first, at the measured limit.
                let number = ((await currentAgentState?())?.contextCompactionCount ?? 0) + 1
                let record = try await AgentMeasuredTranscriptPolicy.compactToSessionRecord(messages, task: originalPrompt,
                    number: number, placement: .behindTask,
                    target: AgentSessionRecord.targetTokens(window: runtime.engine.effectiveContextTokens ?? measured.limit),
                    hardLimit: measured.limit, measure: measureCandidate)
                let fitting: (messages: [GGUFChatMessage], tokens: Int?)
                if case .rewrite(let candidate, let tokens, _)? = record {
                    fitting = (candidate, tokens)
                } else {
                    fitting = try await AgentMeasuredTranscriptPolicy.compactToFit(messages, task: originalPrompt,
                        contextLimit: measured.limit, measure: measureCandidate)
                }
                guard let compactedTokens = fitting.tokens, compactedTokens < measured.tokens else { return false }
                let compacted = fitting.messages
                await self.reviewAgentMemory(messages: compacted, tools: tools,
                    settings: settings, runtime: runtime, chat: context.thread.runtimeDescriptor.identity, beforeCompaction: true,
                    expectedWorkspace: memoryReviewWorkspace, diagnostic: notePassDiagnostic)
                await beforeContextCompaction?()
                try Task.checkCancellation()
                messages = compacted
                lastCompactedPromptTokens = compactedTokens
                // Earlier results left the model's view: the harness must not point at them.
                context.harness?.noteRebase()
                await onContextCompacted("Reactive context recovery: measured \(measured.tokens) tokens / \(measured.limit); summarized earlier exchanges; requirements, errors and recent turns retained",
                                         compactedTokens, true)
                return true
            },
            onPassControl: { [self] control in
                activeAgentPassRunID = control == nil ? nil : runID
                activeAgentPass = control
                if let control { installDeliverNowTrace(control, context: context) }
            },
            interruptedPass: { [self] capture, previous in
                try await retainInterruptedPass(capture, previous: previous, tools: tools,
                    context: context, runID: runID, runtime: runtime)
            }
        )
        let harnessPassFinished: @MainActor (AgentTurnPassReport) async -> AgentHarnessPassDecision = { [weak self, weak context] report in
            guard let self, let context else { return .proceed }
            return await self.harnessPassFinished(report, context: context, runtime: runtime)
        }
        let harnessLastCallFailed: (@MainActor () -> Bool)? = context.harness.map { harness in { harness.lastCallFailed } }
        let finalAnswer = try await AgentTurnDriver.run(
            profile: .parent(backend: .gguf, prompt: originalPrompt,
                             overviewRequest: overviewRequest,
                             forceCouncilSynthesis: forceCouncilSynthesis,
                             allowsComputerPartialReport: settings.computerAppAccess != nil),
            adapter: adapter,
            authority: AgentTurnAuthority(
                dispatch: dispatch,
                reviewTextCompletion: reviewTextCompletion,
                reviewWindowCompletion: reviewTextCompletion,
                requestPostVerificationFinalization: requestPostVerificationFinalization,
                reasoningRecoveryBudget: reasoningRecoveryBudget,
                onActivity: { [self] state, diagnostic in
                    setRunActivity(state)
                    await notePassDiagnostic(diagnostic)
                },
                reviewToolPassAnswer: reviewToolPassAnswer,
                goalControl: goalControl,
                steeringBoundary: steeringBoundary,
                runControlBoundary: { try context.runControlBoundary?() },
                planFreshnessReminder: planReminder,
                planFinalReminder: planFinalReminder,
                generationProgress: context.generationProgress, recordRepetition: context.recordRepetition,
                takeRepetitionInstruction: context.takeRepetitionInstruction,
                acknowledgeRepetitionInstruction: context.acknowledgeRepetitionInstruction,
                reasoningBudgetKind: reasoningBudgetKind,
                harness: context.harness,
                passFinished: harnessPassFinished,
                lastCallFailed: harnessLastCallFailed,
                actionRecovery: context.actionRecovery
            ),
            activeClock: context.planningClock,
            checkpointActiveTime: context.checkpointPlanningTime
        )
        let appOwnedWindowReport = finalAnswer.hasPrefix(String(localized: "Not finished. Known window issues:"))
        if appOwnedWindowReport {
            if let current = context.currentMessage ?? context.assistantMessage {
                updateOwnedModel(current) { $0.content = finalAnswer }
            }
            lastAnswerOutput = finalAnswer
            context.displayTranscriptDivergedFromModelCache = true
            ggufAgentTranscriptContinuations.removeValue(forKey: context.thread.runtimeDescriptor.identity)
            runtime.engine.invalidateSession(for: context.thread.runtimeDescriptor)
        }
        // Keep optional post-answer inference and its captured prompt opt-in.
        if settings.agentMemoryReviewEnabled {
            let reviewMessages = messages + [GGUFChatMessage(role: "assistant", content: lastAnswerOutput ?? finalAnswer)]
            let reviewChat = context.thread.runtimeDescriptor.identity
            context.agentMemoryReview = { [weak self] in
                guard let self else { return }
                await self.reviewAgentMemory(messages: reviewMessages, tools: tools, settings: settings,
                    runtime: runtime, chat: reviewChat,
                    expectedWorkspace: memoryReviewWorkspace, diagnostic: notePassDiagnostic)
            }
        }
        if keepsTranscriptForFollowUp, !forceCouncilSynthesis, !appOwnedWindowReport {
            ggufAgentTranscriptContinuations[context.thread.runtimeDescriptor.identity] =
                GGUFAgentTranscriptContinuationPolicy.continuation(
                    messages: messages,
                    finalOutput: lastAnswerOutput,
                    modelIdentifier: runtime.engine.loadedModel?.id,
                    userMessage: context.userMessage.map { ($0.timestamp, $0.content) },
                    compactionCount: context.thread.compactionCount
                )
        }
    }
}
