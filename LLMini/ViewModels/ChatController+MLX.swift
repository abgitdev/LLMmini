import Foundation
import Observation
import MLXLMCommon
import CryptoKit
import SwiftData
import CoreImage

/// The cache's exact text transcript accompanies its token prefix. Canonical
/// recovery omits assistant prose and earlier conversation, so rebuilding it
/// would invalidate an otherwise reusable checkpoint after a relaunch.
struct AgentPromptCacheTranscript: Codable {
    static let maximumBytes = 32 * 1_024 * 1_024

    struct Row: Codable {
        let role: String
        let content: String
        let calls: [ToolCall]?
        let resultID: String?

        init?(_ message: Chat.Message) {
            guard message.images.isEmpty, message.videos.isEmpty, message.audios.isEmpty else { return nil }
            role = message.role.rawValue
            content = message.content
            let raw = DefaultMessageGenerator().generate(message: message)
            resultID = raw["tool_call_id"] as? String
            if let entries = raw["tool_calls"] as? [[String: any Sendable]] {
                var parsed: [ToolCall] = []
                for entry in entries {
                    guard let function = entry["function"] as? [String: any Sendable],
                          let name = function["name"] as? String,
                          let arguments = function["arguments"] as? [String: any Sendable] else { return nil }
                    parsed.append(ToolCall(function: .init(name: name, arguments: arguments,
                        argumentOrder: function[ToolCall.Function.argumentOrderKey] as? [String]), id: entry["id"] as? String))
                }
                calls = parsed
            } else {
                calls = nil
            }
        }

        var message: Chat.Message? {
            guard let role = Chat.Message.Role(rawValue: role) else { return nil }
            let metadata = calls.map { Chat.Message.Tool.calls($0) }
                ?? resultID.map { Chat.Message.Tool.result(id: $0) }
            return Chat.Message(role: role, content: content, tool: metadata)
        }
    }

    let version: Int
    let system: String
    let rows: [Row]
    let originalTask: String
    let steering: String
    let handoff: String
    let exchanges: [AgentRuntime.DurableToolExchange]

    static func encoded(system: String, messages: [Chat.Message], state: AgentRuntime.AgentState?) -> Data? {
        guard let state else { return nil }
        let rows = messages.compactMap(Row.init)
        guard rows.count == messages.count else { return nil }
        let transcript = Self(version: 1, system: system, rows: rows,
            originalTask: state.contextState.originalTask, steering: state.steeringPromptSuffix,
            handoff: state.handoffPromptSuffix, exchanges: state.canonicalToolExchanges)
        guard let data = try? JSONEncoder().encode(transcript), data.count <= maximumBytes else { return nil }
        return data
    }

    static func restored(_ data: Data, system: String, state: AgentRuntime.AgentState) -> [Chat.Message]? {
        guard data.count <= maximumBytes,
              let saved = try? JSONDecoder().decode(Self.self, from: data), saved.version == 1,
              saved.system == system, saved.originalTask == state.contextState.originalTask,
              saved.steering == state.steeringPromptSuffix, saved.handoff == state.handoffPromptSuffix,
              state.canonicalToolExchanges.starts(with: saved.exchanges) else { return nil }
        let messages = saved.rows.compactMap(\.message)
        guard messages.count == saved.rows.count else { return nil }
        // Calls completed after the last evaluated prompt form a new suffix;
        // their observations must never be lost or executed for a second time.
        return messages + MLXFullHistoryTranscriptPolicy.exchangeMessages(
            for: Array(state.canonicalToolExchanges.dropFirst(saved.exchanges.count)))
    }
}


enum MLXOutputNormalizer {
    enum ChatProducer {
        case rawSession, engineNormalized
    }

    /// Session generation exposes raw tokens; managed and full-history engines
    /// have already routed their channels before emitting Generation events.
    struct ChatStream {
        private var harmony: HarmonyToolProtocol.Stream?
        private var defensive = Stream(harmonyOnly: true)
        /// Gemma 4 opens its output with its thought channel, `<|channel>`
        /// (Harmony's is `<|channel|>`), with the Thinking switch on or off and
        /// from either producer. Its thought becomes the message's `<think>`
        /// block, never answer text; any other output passes through as before.
        private var gemma: Stream?
        private var leading = ""
        private var decided = false
        private static let gemmaOpener = "<|channel>"

        init(harmony: Bool, producer: ChatProducer) {
            self.harmony = harmony && producer == .rawSession ? HarmonyToolProtocol.Stream() : nil
        }

        mutating func consume(_ chunk: String) -> String {
            if harmony != nil { return Self.text(harmony!.consume(chunk)) }
            if gemma != nil { return gemma!.consume(chunk) }
            if decided { return defensive.consume(chunk) }
            leading += chunk
            let start = leading.drop { $0.isWhitespace }
            if start.hasPrefix(Self.gemmaOpener) {
                var reader = Stream(mapsThoughtChannel: true)
                let output = reader.consume(leading)
                gemma = reader; decided = true; leading = ""
                return output
            }
            // Wait while the output so far could still be the opener.
            if Self.gemmaOpener.hasPrefix(start) { return "" }
            decided = true
            defer { leading = "" }
            return defensive.consume(leading)
        }

        mutating func finish() -> String {
            if harmony != nil { return Self.text(harmony!.finish()) }
            if gemma != nil { return gemma!.finish() }
            let held = decided ? "" : defensive.consume(leading)
            decided = true; leading = ""
            return held + defensive.finish()
        }

        private static func text(_ events: [Generation]) -> String {
            events.compactMap { if case .chunk(let text) = $0 { text } else { nil } }.joined()
        }
    }

    private static let protocolMarkers = [
        "<|channel>thought",
        "<|channel>analysis",
        "<|channel>final",
        "<|channel>",
        "<channel|>",
        // Observed verbatim in a real Muse-Glimmer-30B GGUF run: its answer
        // arrived as `<|start|>assistant to=user<|message|>…`, and none of the
        // channel markers above matched, so the routing tokens reached the user
        // ahead of the answer. These are control tokens of that template, never
        // prose.
        "<|message|>",
        "<|start|>",
        "<|end|>",
        "<|return|>",
        "<|constrain|>",
        "<|channel|>",
    ]

    /// Channel-routing tokens from the same family. They are stripped only as
    /// whole words so ordinary text containing "to" is untouched.
    private static let routingTokens = [
        "assistant to=user",
        "to=user",
        "to=self",
        "to=assistant",
    ]

    /// Final defensive cleanup for processors that deliver a cumulative or
    /// otherwise non-token-aligned protocol fragment. Streaming cleanup keeps
    /// the UI quiet; this pass also prevents protocol-only output from being
    /// mistaken for a usable assistant answer.
    static func sanitizedText(_ raw: String) -> String {
        if InklingToolProtocol.hasRouting(raw) { return InklingToolProtocol.decoded(raw).text }
        if HarmonyToolProtocol.hasRouting(raw) { return HarmonyToolProtocol.decoded(raw).text }
        let withoutMarkers = protocolMarkers.reduce(raw) { value, marker in
            value.replacingOccurrences(of: marker, with: "")
        }
        let sanitized = routingTokens.reduce(withoutMarkers) { value, token in
            value.replacingOccurrences(of: token, with: "")
        }
        let labels: Set<String> = ["thought", "analysis", "final"]
        return sanitized
            .split(separator: "\n", omittingEmptySubsequences: false)
            .filter { !labels.contains($0.trimmingCharacters(in: .whitespaces)) }
            .joined(separator: "\n")
    }

    /// Model token streams may split `<|channel>` and `thought` into separate
    /// chunks. Keep a tiny suffix buffer so protocol markers are removed even
    /// when they cross chunk boundaries.
    struct Stream {
        private var pending = ""
        private var harmony: HarmonyToolProtocol.Stream?
        private var expectsChannelLabel = false
        /// Display only: Gemma 4's thought channel becomes the app's reasoning
        /// block instead of reaching the answer as plain text. History keeps
        /// the stripping stream, so reasoning never returns to the model.
        private let mapsThoughtChannel: Bool
        private let harmonyOnly: Bool
        private var thoughtOpen = false
        /// A thought has closed in this stream: a later close with no opener
        /// ends more thought (the code guard closed the first one early).
        private var thoughtClosed = false

        init(mapsThoughtChannel: Bool = false, harmonyOnly: Bool = false) {
            self.mapsThoughtChannel = mapsThoughtChannel
            self.harmonyOnly = harmonyOnly
        }

        mutating func consume(_ raw: String) -> String {
            if harmony != nil { return Self.text(harmony!.consume(raw)) }
            pending += raw
            if HarmonyToolProtocol.hasRouting(pending) {
                var reader = HarmonyToolProtocol.Stream()
                let output = Self.text(reader.consume(pending))
                harmony = reader; pending = ""
                return output
            }
            // A complete role header may precede its channel in separate
            // chunks. Decide at the channel/content delimiter, never on the
            // shared assistant-role prefix used by other protocols.
            if pending.hasPrefix("<|start|>"), !pending.contains("<|message|>") { return "" }
            if harmonyOnly {
                let stems = ["<|channel|>", "<|start|>assistant"]
                let limit = min(pending.count, stems.map(\.count).max() ?? 0)
                let held = limit > 0 ? (1...limit).reversed().first(where: { count in
                    stems.contains { $0.hasPrefix(pending.suffix(count)) }
                }) ?? 0 : 0
                let output = String(pending.dropLast(held)); pending = String(pending.suffix(held))
                return output
            }
            removeCompleteMarkers()

            // A channel label may arrive in pieces after its `<|channel>`.
            if expectsChannelLabel, ["thought", "analysis", "final"].contains(where: { $0.hasPrefix(pending) }) {
                return ""
            }
            // In a mapped thought stream these words are ordinary text: the
            // label after `<|channel>` is consumed above.
            if !mapsThoughtChannel, ["thought", "analysis", "final"].contains(
                pending.trimmingCharacters(in: .whitespacesAndNewlines)
            ) {
                pending = ""
                return ""
            }

            let heldCount = longestProtocolPrefixSuffixLength()
            guard heldCount > 0 else {
                defer { pending = "" }
                return pending
            }
            let split = pending.index(pending.endIndex, offsetBy: -heldCount)
            let visible = String(pending[..<split])
            pending = String(pending[split...])
            return visible
        }

        private static func text(_ events: [Generation]) -> String {
            events.compactMap { if case .chunk(let text) = $0 { text } else { nil } }.joined()
        }

        mutating func finish() -> String {
            if harmony != nil { return Self.text(harmony!.finish()) }
            if harmonyOnly { pending = ""; return "" }
            removeCompleteMarkers()
            defer { pending = "" }
            if Self.isProtocolPrefix(pending) { return "" }
            return pending
        }

        private mutating func removeCompleteMarkers() {
            if mapsThoughtChannel { mapThoughtChannel() }
            for marker in MLXOutputNormalizer.protocolMarkers.prefix(3) {
                pending = pending.replacingOccurrences(of: marker, with: "")
            }
            if pending.contains("<|channel>") {
                pending = pending.replacingOccurrences(of: "<|channel>", with: "")
                expectsChannelLabel = true
            }
            if expectsChannelLabel {
                for label in ["thought", "analysis", "final"] {
                    if pending == label {
                        pending = ""
                        expectsChannelLabel = false
                        if mapsThoughtChannel, label == "thought", !thoughtOpen {
                            pending = "<think>"
                            thoughtOpen = true
                        }
                        break
                    }
                    if pending.hasPrefix(label) {
                        pending.removeFirst(label.count)
                        expectsChannelLabel = false
                        if mapsThoughtChannel, label == "thought", !thoughtOpen {
                            pending = "<think>" + pending
                            thoughtOpen = true
                        }
                        break
                    }
                    if label.hasPrefix(pending) {
                        return
                    }
                }
            }
            pending = pending.replacingOccurrences(of: "<channel|>", with: "")
        }

        /// Opens and closes the reasoning block in order, so an empty thought
        /// between tool calls stays an empty block and never swallows text.
        private mutating func mapThoughtChannel() {
            var output = ""
            var rest = Substring(pending)
            while true {
                let open = rest.range(of: "<|channel>thought")
                let close = rest.range(of: "<channel|>")
                switch (open, close) {
                case let (open?, close?) where open.lowerBound < close.lowerBound:
                    output += rest[..<open.lowerBound]
                    if !thoughtOpen { output += "<think>"; thoughtOpen = true }
                    rest = rest[open.upperBound...]
                case let (_, close?):
                    output += rest[..<close.lowerBound]
                    // An unmatched close after a closed thought keeps its text
                    // in reasoning: ThinkingParser reads it as an implicit block.
                    if thoughtOpen || thoughtClosed { output += "</think>"; thoughtOpen = false; thoughtClosed = true }
                    rest = rest[close.upperBound...]
                case let (open?, nil):
                    output += rest[..<open.lowerBound]
                    if !thoughtOpen { output += "<think>"; thoughtOpen = true }
                    rest = rest[open.upperBound...]
                case (nil, nil):
                    pending = output + rest
                    return
                }
            }
        }

        private func longestProtocolPrefixSuffixLength() -> Int {
            let maximum = MLXOutputNormalizer.protocolMarkers
                .map(\.count)
                .max() ?? 0
            let upperBound = min(pending.count, maximum)
            guard upperBound > 0 else { return 0 }
            for length in stride(from: upperBound, through: 1, by: -1) {
                let suffix = String(pending.suffix(length))
                if Self.isProtocolPrefix(suffix) { return length }
            }
            return 0
        }

        private static func isProtocolPrefix(_ value: String) -> Bool {
            !value.isEmpty && MLXOutputNormalizer.protocolMarkers.contains {
                $0.hasPrefix(value)
            }
        }
    }
}

/// Ordinary Chat stores a Gemma 4 thought as the message's `<think>` block.
/// Gemma's MLX template drops only its own thought channel from earlier turns,
/// and the app's GGUF Gemma renderer writes an assistant text verbatim, so on
/// both backends earlier answers go back to the model without their thought.
/// Other families' templates decide for themselves and are not touched.
enum GemmaChatHistoryPolicy {
    static func answerOnly(_ content: String) -> String? {
        content.contains("</think>") ? ThinkingParser.parse(content).answer : nil
    }

    static func modelMessages(_ messages: [Chat.Message], isGemma: Bool) -> [Chat.Message] {
        guard isGemma else { return messages }
        return messages.map { message in
            guard message.role == .assistant, let answer = answerOnly(message.content) else { return message }
            var copy = message
            copy.content = answer
            return copy
        }
    }

    static func ggufMessages(_ messages: [GGUFChatMessage], isGemma: Bool) -> [GGUFChatMessage] {
        guard isGemma else { return messages }
        return messages.map { message in
            guard message.role == "assistant", let answer = answerOnly(message.content) else { return message }
            var copy = message
            copy.content = answer
            return copy
        }
    }
}

/// Keeps the display-only thinking wrapper aligned with the effective mode of
/// the current model pass. Agent finalization deliberately disables thinking
/// even when the chat itself is configured for XHigh, so it must not inherit
/// the chat-wide presentation flag.
enum MLXAgentThinkingPresentationPolicy {
    private static let openingMarker = "<think>"
    private static let closingMarker = "</think>"

    static func presentedChunk(
        _ chunk: String,
        messageIsEmpty: Bool,
        presentationThinkingEnabled: Bool,
        preOpensThinking: Bool
    ) -> String {
        guard messageIsEmpty,
              presentationThinkingEnabled,
              preOpensThinking,
              !chunk.hasPrefix(openingMarker)
        else { return chunk }
        return openingMarker + chunk
    }

    /// A thinking-disabled pass should never leave its completed answer behind
    /// an unmatched model-emitted marker. Scope the repair to a pass that began
    /// with an empty display message so earlier reasoning is never rewritten.
    static func repairedContentAfterPass(
        _ content: String,
        presentationThinkingEnabled: Bool,
        contentWasEmptyAtPassStart: Bool
    ) -> String {
        guard !presentationThinkingEnabled,
              contentWasEmptyAtPassStart,
              content.hasPrefix(openingMarker),
              !content.contains(closingMarker)
        else { return content }
        return String(content.dropFirst(openingMarker.count))
    }

    /// Presentation may remove an unmatched opener when Thinking is off.
    /// The producer's normalized transcript still witnesses that interrupted
    /// channel, regardless of whether it was shown as a reasoning block.
    static func endedInsideReasoning(presentedPass: String, transcriptPass: String,
                                     startsInsideReasoning: Bool) -> Bool {
        AgentReasoningRecoveryPolicy.endsInsideReasoning(presentedPass, initiallyOpen: startsInsideReasoning)
            || AgentReasoningRecoveryPolicy.endsInsideReasoning(transcriptPass)
    }
}
extension ChatController {

    // MARK: - Streaming and cleanup

    func performMLXAgentTurns(
        system: String,
        history: [Chat.Message],
        prompt: String,
        overviewRequest: Bool,
        noToolCallLimits: AgentGenerationWatchdogPolicy.Limits,
        canonicalRecoveryState: AgentRuntime.AgentState?,
        restoredPromptMessages: [Chat.Message]? = nil,
        appOwnedCouncilReceipt: AgentRuntime.DurableToolExchange? = nil,
        forceCouncilSynthesis: Bool = false,
        canonicalRecoveryBackoffLevel: Int,
        tools: [ToolSpec],
        parameters: GenerateParameters,
        settings: ChatRunSettings,
        context: ChatRunContext,
        runID: RunSupervisor.RunID,
        runtime: RuntimeCoordinator,
        dispatchGate: MLXAgentToolDispatchGate,
        reviewTextCompletion: @escaping @Sendable (
            String
        ) async -> AgentRuntime.CompletionReview,
        reviewToolPassAnswer: @escaping @Sendable (
            String
        ) async -> AgentRuntime.CompletionReview,
        requestPostVerificationFinalization: @escaping @Sendable () async
            -> AgentRuntime.PostVerificationFinalizationReview,
        onToolOutputShortened: @escaping @Sendable (String) async -> Void,
        onContextCompacted: @escaping @Sendable (String, Int, Bool) async throws -> Void,
        notePassDiagnostic: @escaping @Sendable (String) async -> Void,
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
        reasoningBudgetKind: (@MainActor @Sendable (Bool, Bool) async -> AgentReasoningBudgetKind?)? = nil,
        streamedWriteGuard: AgentStreamedWriteGuard? = nil,
        refuseStreamedWrite: (@Sendable (ToolCall, AgentWriteRefusal) async throws -> String)? = nil
    ) async throws {
        var messages: [Chat.Message]
        if let restoredPromptMessages {
            messages = restoredPromptMessages
        } else if forceCouncilSynthesis,
           let appOwnedCouncilReceipt {
            messages = [.user(prompt)]
            let exchangeMessageOffset = messages.count
            messages.append(contentsOf: MLXFullHistoryTranscriptPolicy
                .exchangeMessages(for: [appOwnedCouncilReceipt]))
            _ = MLXFullHistoryTranscriptPolicy
                .councilToolResultMessageIndices(
                    for: [appOwnedCouncilReceipt],
                    exchangeMessageOffset: exchangeMessageOffset
                )
        } else if let canonicalRecoveryState {
            messages = MLXFullHistoryTranscriptPolicy.boundedCanonicalMessages(
                from: canonicalRecoveryState,
                backoffLevel: canonicalRecoveryBackoffLevel
            )
            _ = MLXFullHistoryTranscriptPolicy
                .councilToolResultMessageIndices(
                    for: canonicalRecoveryState.canonicalToolExchanges,
                    exchangeMessageOffset: 1
                )
            // Recovery rebuilds the transcript from durable state and bounds
            // every observation, so nothing in it can be treated as already
            // held by the model.
            await onToolOutputShortened("canonical recovery render")
        } else {
            messages = history
            messages.append(.user(prompt))
            if let appOwnedCouncilReceipt {
                let exchangeMessageOffset = messages.count
                messages.append(contentsOf: MLXFullHistoryTranscriptPolicy
                    .exchangeMessages(for: [appOwnedCouncilReceipt]))
                _ = MLXFullHistoryTranscriptPolicy
                    .councilToolResultMessageIndices(
                        for: [appOwnedCouncilReceipt],
                        exchangeMessageOffset: exchangeMessageOffset
                )
            }
        }
        if context.resumesPersistedRun, let state = context.runRecord?.runtimeState,
           state.generationRecoveryPendingStorage == true, let text = state.generationRecoveryTextStorage, !text.isEmpty {
            messages.append(.assistant(text))
        }
        messages = try await agentMLXAttachmentMessages(
            messages,
            taskIndex: canonicalRecoveryState == nil ? history.count : 0,
            context: context
        )
        var prefillRate = MLXPrefillRateEstimator()
        /// Prompt plus generated tokens of the previous step: the cached prefix.
        var cachedAfterPass: Int?
        var contentBeforePass = ""
        var reasoningReceiptsBeforePass: Data?
        var outputBytesBeforePass = 0
        var lastPassForContinuation: (finalizing: Bool, compactRender: Bool, transcript: String)?
        var inlineComputer = ComputerInlineObservationLedger()
        var frozenMessageCount = 0
        var pendingPromptCostPassID: UUID?
        var pendingWallPassID: UUID?
        var prefixObservation = AgentPrefixStabilityObservation()
        let diagnosticLane = context.diagnosticLane
        var planDelivery = AgentPlanning.Delivery(resuming: context.resumesPersistedRun)
        var contextCompactionAttempted = false
        var lastCompactedPromptTokens = (await currentAgentState?())?.lastCompactedPromptTokensStorage
            ?? context.runRecord?.runtimeState?.lastCompactedPromptTokensStorage
        // Where this template family takes the session record, and
        // whether the next pass is the first after a compaction (its receipt
        // then says what it read again and why).
        let recordPlacement: AgentSessionRecord.Placement = runtime.engine.isExternalMLXLoaded
            ? .behindTask : .nativeMLX(architecture: runtime.engine.loadedModel?.architecture)
        var nextPassFollowsCompaction = false
        var lastPromptComputerObservation: Chat.Message?
        var lastPromptComputerSequence: Int?
        var compactedComputerObservation: (sequence: Int, observation: Chat.Message)?
        let memoryReviewWorkspace = context.runRecord?.runtimeState?.workspaceRootBindingStorage
        let adapter = AgentTurnAdapter(
            toolNames: ToolCallMarkupPresentationPolicy.names(in: tools),
            generate: { [self] request in
                var memoryRetries = 0
                var retryAdmission: AgentMemoryRetryAdmission?
                var pendingRetryTokens = 1
                while true {
                pendingWallPassID = nil
                do {
                let buildingContext = AgentPassTimingScope.current?.clock.begin(.contextBuild)
                defer { buildingContext?.end() }
                pendingPromptCostPassID = nil
                let deliveredPlan = await currentPlan?()
                if let deliveredPlan {
                    runtime.engine.contextInspection?.attribute([
                        .init(text: deliveredPlan, kind: .system, source: .application, role: "user", tokenCategory: .plan),
                        .init(text: deliveredPlan, kind: .system, source: .application, role: "tool", tokenCategory: .plan)
                    ])
                }
                planDelivery.deliver(deliveredPlan, into: &messages)
                contentBeforePass = context.currentMessage?.content ?? ""
                reasoningReceiptsBeforePass = context.currentMessage?.reasoningLimitData
                outputBytesBeforePass = context.assistantOutputBytes
                runtime.engine.contextInspection?.setCompactionTrigger(ContextCompactionCountdown.agent(
                    window: runtime.engine.effectiveContextTokens, ratio: settings.automaticCompactionTriggerRatio,
                    lastCompactedPromptTokens: lastCompactedPromptTokens))
                try await runtime.waitForHeavyOperation()
                try Task.checkCancellation()
                if request.partialReport { context.computerPartialReportRequested = true }
                try await context.agentAttachments?.validateSourcesAsync()
                messages = try await refreshAgentAttachments(messages, context: context)
                setRunActivity(.preparingNextStep)
                let passTools = tools
                let passThinkingEnabled = settings.thinkingEnabled
                let passReasoningStrength = settings.reasoningStrength
                // The system and tool prefix is frozen for this entire turn.
                let passSystem = system
                var passParameters = parameters
                // D3 at L2: a few passes sample with a raised presence penalty over a
                // wide window (the chat's own window is 20 tokens).
                if let raised = context.harness?.raisedPresence {
                    passParameters.presencePenalty = max(passParameters.presencePenalty ?? 0, raised.penalty)
                    passParameters.presenceContextSize = max(passParameters.presenceContextSize, raised.contextTokens)
                }
                let passOutputReserve = 1
                var transcriptMessages = messages
                let inlinesComputer = settings.computerAppAccess != nil && !request.partialReport
                    && !request.verifiedResultsFinalization
                var modelMessages = transcriptMessages
                var computerObservation: Chat.Message?
                if request.partialReport {
                    computerObservation = ComputerAppObservationPrompt.reportText(evidence: context.computerEvidence,
                        lastObservation: context.computerReportObservation,
                        maximumHistoryBytes: context.computerHistoryPromptBytes).map { Chat.Message.user($0) }
                } else if inlinesComputer {
                    // Earlier pages are already in the transcript, so the new
                    // page travels without the evidence history. A screenshot
                    // cannot be inlined and keeps the history-carrying render.
                    if inlineComputer.isPlaced(context.computerObservationSequence) {
                        computerObservation = nil
                    } else if let restored = compactedComputerObservation,
                              context.computerObservation != nil,
                              restored.sequence == context.computerObservationSequence {
                        computerObservation = restored.observation
                    } else if let page = try computerMLXObservation(context: context, includesHistory: false),
                              page.images.isEmpty {
                        computerObservation = page
                    } else {
                        computerObservation = try computerMLXObservation(context: context)
                    }
                } else {
                    computerObservation = try computerMLXObservation(context: context)
                }
                if !request.partialReport {
                    computerObservation = try context.mcpImageObservation.merging(computerObservation)
                }
                lastPromptComputerObservation = computerObservation
                lastPromptComputerSequence = inlinesComputer && context.computerObservation != nil
                    ? context.computerObservationSequence : nil
                var preflightMessages = [Chat.Message.system(passSystem)]
                preflightMessages.append(contentsOf: modelMessages)
                var promptTokenCount = try await runtime.engine.preflightTextContext(
                    messages: preflightMessages,
                    tools: passTools,
                    thinkingEnabled: passThinkingEnabled,
                    reasoningStrength: passReasoningStrength,
                    computerObservation: computerObservation
                )
                var usedCompactRender = false
                let ownsNativePages = inlineComputer.hasInlinedPages
                // The harness asks for a clean context when a run makes no progress
                // (spec 5.3 L2): the record without the repeated turns.
                let harnessRebase = ownsNativePages ? nil : context.harness?.takeRebaseRequest()
                if let harnessRebase, runtime.engine.effectiveContextTokens == nil {
                    context.harness?.rebaseNotApplied(harnessRebase)
                }
                if (!contextCompactionAttempted || harnessRebase != nil), let contextWindow = runtime.engine.effectiveContextTokens,
                   harnessRebase != nil || (ownsNativePages ? promptTokenCount >= contextWindow
                    : AgentMeasuredTranscriptPolicy.shouldCompact(tokens: promptTokenCount, window: contextWindow, ratio: settings.automaticCompactionTriggerRatio,
                        lastCompactedPromptTokens: lastCompactedPromptTokens)) {
                    contextCompactionAttempted = true
                    // Inlined pages keep their source indices while the next
                    // pass fits. At the real limit, reduce only ledger-owned
                    // history and keep the exact live page outside compaction.
                    let projection = inlineComputer.compactionProjection(messages,
                        currentSequence: lastPromptComputerSequence,
                        currentObservation: computerObservation)
                    let projectedObservation = projection.currentObservation
                    // Tool arguments live outside content. Only the tokenizer can
                    // tell whether this candidate actually reduces the next input.
                    let measureCandidate: @MainActor ([Chat.Message]) async throws -> Int? = { candidate in
                        try await runtime.engine.preflightTextContext(
                            messages: [.system(passSystem)] + candidate, tools: passTools,
                            thinkingEnabled: passThinkingEnabled, reasoningStrength: passReasoningStrength,
                            computerObservation: projectedObservation)
                    }
                    let workingTarget = AgentMeasuredTranscriptPolicy.workingTarget(window: contextWindow,
                        ratio: settings.automaticCompactionTriggerRatio) ?? contextWindow
                    let recordTarget = AgentSessionRecord.targetTokens(window: contextWindow)
                    // The head (system, tools, the task) stays; what follows becomes a
                    // session record and the last turns. Below the window, where the answer
                    // reserve lowered the first trigger, a compaction that cannot reach the
                    // target takes the smallest record that frees the minimum growth under
                    // that trigger and leaves half the window free; otherwise it waits for
                    // the window to fill. At the window it takes the smallest record that
                    // fits, or the projection below.
                    var record: AgentSessionRecordOutcome<Chat.Message>?
                    if !ownsNativePages {
                        let number = ((await currentAgentState?())?.contextCompactionCount ?? 0) + 1
                        record = try await AgentMeasuredTranscriptPolicy.compactToSessionRecord(projection.messages, task: prompt,
                            number: number, placement: recordPlacement, target: recordTarget,
                            hardLimit: harnessRebase != nil ? contextWindow : (promptTokenCount >= contextWindow ? workingTarget : nil),
                            softLimit: harnessRebase != nil || promptTokenCount >= contextWindow ? nil
                                : AgentMeasuredTranscriptPolicy.softRecordLimit(window: contextWindow,
                                    ratio: settings.automaticCompactionTriggerRatio, prompt: promptTokenCount),
                            maximumKeptTurns: harnessRebase != nil ? 0 : nil, notes: harnessRebase?.notes ?? [],
                            measure: measureCandidate)
                    }
                    var fitting: (messages: [Chat.Message], tokens: Int?)?
                    var compactionDiagnostic = "Working context compacted: current files, plan, requirements, errors and recent turns retained"
                    switch record {
                    case .rewrite(let candidate, let tokens, let plan)?:
                        fitting = (candidate, tokens)
                        compactionDiagnostic = AgentMeasuredTranscriptPolicy.sessionRecordDiagnostic(plan, tokens: tokens,
                            before: promptTokenCount, target: recordTarget)
                    case .retain?:
                        fitting = nil
                    case nil:
                        let nativeProjectionTokens = ownsNativePages ? try await measureCandidate(projection.messages) : nil
                        if let nativeProjectionTokens, nativeProjectionTokens < contextWindow {
                            fitting = (projection.messages, nativeProjectionTokens)
                        } else {
                            fitting = try await AgentMeasuredTranscriptPolicy.compactToFit(projection.messages, task: prompt,
                                contextLimit: ownsNativePages ? contextWindow : workingTarget, measure: measureCandidate)
                        }
                    }
                    // A clean context the harness asked for is taken whenever it fits the
                    // window, even when it is not smaller than a short history.
                    if let fitting, let compactedTokens = fitting.tokens,
                       compactedTokens < promptTokenCount || (harnessRebase != nil && record != nil && compactedTokens < contextWindow),
                       !ownsNativePages || compactedTokens < contextWindow {
                        let compacted = fitting.messages
                        // Review current results before replacing the live history.
                        await self.reviewAgentMemory(system: system, messages: compacted,
                            tools: tools, settings: settings, runtime: runtime,
                            chat: context.thread.runtimeDescriptor.identity, beforeCompaction: true,
                            expectedWorkspace: memoryReviewWorkspace, diagnostic: notePassDiagnostic)
                        await beforeContextCompaction?()
                        try Task.checkCancellation()
                        if ownsNativePages {
                            try await onContextCompacted(compactionDiagnostic, compactedTokens, true)
                        }
                        // For native pages, the checkpoint is the acceptance point. Commit
                        // its RAM history and provenance together before observing
                        // cancellation again; a failed save never reaches here.
                        messages = compacted
                        nextPassFollowsCompaction = true
                        inlineComputer = ComputerInlineObservationLedger()
                        computerObservation = projectedObservation
                        lastPromptComputerObservation = projectedObservation
                        compactedComputerObservation = nil
                        if let observation = projectedObservation, let sequence = lastPromptComputerSequence {
                            compactedComputerObservation = (sequence, observation)
                        }
                        transcriptMessages = compacted
                        modelMessages = compacted
                        promptTokenCount = compactedTokens
                        usedCompactRender = true
                        lastCompactedPromptTokens = compactedTokens
                        context.harness?.noteRebase(requested: harnessRebase)
                        try Task.checkCancellation()
                        if !ownsNativePages {
                            try await onContextCompacted(compactionDiagnostic, compactedTokens, true)
                        }
                    } else {
                        // Protected content may already be irreducible, or no record
                        // reaches the target. Remember this measured attempt
                        // without rewriting history or running a memory turn again on
                        // the next small append: the next attempt is at the window. A clean
                        // context the harness asked for and could not get is tried again.
                        if let harnessRebase {
                            context.harness?.rebaseNotApplied(harnessRebase)
                        } else {
                            lastCompactedPromptTokens = promptTokenCount
                        }
                        if case .retain(let smallest, let target)? = record {
                            try await onContextCompacted(AgentMeasuredTranscriptPolicy.sessionRecordRetained(
                                smallest: smallest, target: target, prompt: promptTokenCount), promptTokenCount, false)
                        } else {
                            try await onContextCompacted("Working context retained; protected content is already compact",
                                                     promptTokenCount, false)
                        }
                    }
                }
                try enforceMLXPrefillSafety(
                    promptTokens: promptTokenCount,
                    engine: runtime.engine
                )
                if case let .exceeds(requiredTokens, limit) = ContextBudgetPolicy.decision(
                    promptTokens: promptTokenCount,
                    reservedOutputTokens: passOutputReserve,
                    contextLimit: runtime.engine.effectiveContextTokens
                ) {
                    throw ChatContentLimitError.contextWindowExceeded(
                        requiredTokens: requiredTokens,
                        limit: limit
                    )
                }
                try replaceContextMeter(
                    with: promptTokenCount,
                    for: context.thread,
                    runID: runID,
                    runtime: runtime
                )
                pendingRetryTokens = promptTokenCount
                context.lastAgentPromptTokens = promptTokenCount
                setRunActivity(AgentPrefillTimePolicy.activityState(
                    promptTokens: promptTokenCount,
                    tokensPerSecond: prefillRate.tokensPerSecond,
                    cachedTokens: cachedAfterPass
                ))
                frozenMessageCount = messages.count
                try await context.agentAttachments?.validateSourcesAsync()
                if inlinesComputer {
                    let integrates = computerObservation.flatMap {
                        MLXGemmaComputerObservationPolicy.integrating($0, into: modelMessages,
                            architecture: runtime.engine.loadedModel?.architecture)
                    } != nil
                    inlineComputer.prepare(computerObservation, sequence: context.computerObservationSequence,
                                           integratesIntoTool: integrates)
                } else {
                    inlineComputer.prepare(nil, sequence: 0, integratesIntoTool: false)
                }
                runtime.engine.contextInspection?.attributeRenderedTools(
                    original: transcriptMessages.map { ($0.role.rawValue, ToolTurnReasoningCarrier.split($0.content).content) },
                    rendered: modelMessages.map { ($0.role.rawValue, ToolTurnReasoningCarrier.split($0.content).content) })
                if let observation = computerObservation {
                    runtime.engine.contextInspection?.attribute([.init(text: observation.content,
                        kind: .observations, source: settings.computerAppAccess.map { ComputerAppBrowserPolicy.isBrowser($0.bundleIdentifier) } == true ? .browser : .tool, role: observation.role.rawValue)])
                }
                do {
                    passParameters.maxTokens = try GenerationPolicy.agentOutputLimit(
                        requested: settings.generationSettings.maxTokens,
                        promptTokens: promptTokenCount,
                        contextTokens: runtime.engine.effectiveContextTokens
                    )
                }
                await notePassDiagnostic(prefixObservation.record(system: passSystem, tools: passTools, messages: modelMessages))
                if !runtime.engine.isExternalMLXLoaded, !context.thread.isTemporary {
                    runtime.engine.setAgentPromptCacheTranscript(AgentPromptCacheTranscript.encoded(
                        system: passSystem, messages: modelMessages,
                        state: await currentAgentState?() ?? context.runRecord?.runtimeState))
                }
                // Recheck after every awaited preparation step. Recounting an
                // appended tail can itself yield, so recheck after that too.
                while let tail = try await request.preGeneration?() {
                    await notePassDiagnostic("message delivered before generation: pass=\(request.passIndex)")
                    transcriptMessages.append(.user(tail))
                    modelMessages.append(.user(tail))
                    contentBeforePass = context.currentMessage?.content ?? ""
                    reasoningReceiptsBeforePass = context.currentMessage?.reasoningLimitData
                    outputBytesBeforePass = context.assistantOutputBytes
                    frozenMessageCount = messages.count
                    promptTokenCount = try await runtime.engine.preflightTextContext(
                        messages: [.system(passSystem)] + modelMessages, tools: passTools,
                        thinkingEnabled: passThinkingEnabled, reasoningStrength: passReasoningStrength,
                        computerObservation: computerObservation)
                    try enforceMLXPrefillSafety(promptTokens: promptTokenCount, engine: runtime.engine)
                    if case let .exceeds(requiredTokens, limit) = ContextBudgetPolicy.decision(
                        promptTokens: promptTokenCount, reservedOutputTokens: passOutputReserve,
                        contextLimit: runtime.engine.effectiveContextTokens) {
                        throw ChatContentLimitError.contextWindowExceeded(requiredTokens: requiredTokens, limit: limit)
                    }
                    try replaceContextMeter(with: promptTokenCount, for: context.thread, runID: runID, runtime: runtime)
                    pendingRetryTokens = promptTokenCount
                    context.lastAgentPromptTokens = promptTokenCount
                    setRunActivity(AgentPrefillTimePolicy.activityState(promptTokens: promptTokenCount,
                        tokensPerSecond: prefillRate.tokensPerSecond, cachedTokens: cachedAfterPass))
                    passParameters.maxTokens = try GenerationPolicy.agentOutputLimit(
                        requested: settings.generationSettings.maxTokens, promptTokens: promptTokenCount,
                        contextTokens: runtime.engine.effectiveContextTokens)
                    runtime.engine.contextInspection?.attributeRenderedTools(
                        original: transcriptMessages.map { ($0.role.rawValue, ToolTurnReasoningCarrier.split($0.content).content) },
                        rendered: modelMessages.map { ($0.role.rawValue, ToolTurnReasoningCarrier.split($0.content).content) })
                    await notePassDiagnostic(prefixObservation.record(system: passSystem, tools: passTools, messages: modelMessages))
                    if !runtime.engine.isExternalMLXLoaded, !context.thread.isTemporary {
                        runtime.engine.setAgentPromptCacheTranscript(AgentPromptCacheTranscript.encoded(
                            system: passSystem, messages: modelMessages,
                            state: await currentAgentState?() ?? context.runRecord?.runtimeState))
                    }
                }
                let generationMeasurement = ModelGenerationMeasurement()
                let passStartedAt = ContinuousClock().now
                beginStoppedAgentPassCapture(context: context, runtime: runtime)
                let diagnosticActivity = AgentPassDiagnosticActivity()
                defer { diagnosticActivity.close() }
                buildingContext?.end()
                runtime.engine.contextInspection?.setCompactionTrigger(ContextCompactionCountdown.agent(
                    window: runtime.engine.effectiveContextTokens, ratio: settings.automaticCompactionTriggerRatio,
                    lastCompactedPromptTokens: lastCompactedPromptTokens))
                // The head the engine keeps a checkpoint at, and whether this
                // pass is the first after a compaction.
                let stableHead = AgentMeasuredTranscriptPolicy.stableHead(modelMessages, task: prompt).map {
                    AgentStableHead(messages: $0, followsCompaction: nextPassFollowsCompaction,
                                    systemBlocks: context.frozenAgentSystemBlocks ?? [])
                }
                let stream = try await runtime.engine.fullHistoryAgentPassStream(
                    system: passSystem,
                    messages: modelMessages,
                    tools: passTools,
                    parameters: passParameters,
                    thinkingEnabled: passThinkingEnabled,
                    reasoningStrength: passReasoningStrength,
                    computerObservation: computerObservation,
                    validateInput: { [snapshot = context.agentAttachments] in
                        try await snapshot?.validateSourcesAsync()
                    },
                    stableHead: stableHead,
                    diagnosticLane: diagnosticLane,
                    memoryStatusSink: { [weak self] status in
                        await MainActor.run { [weak self] in
                            guard diagnosticActivity.isActive, !Task.isCancelled, self?.activeHandle?.id == runID else { return }
                            switch status {
                            case .waiting: self?.setRunActivity(.waitingForMemory)
                            case .resumed: self?.setRunActivity(.composing)
                            }
                        }
                    }
                )
                if let model = runtime.engine.loadedModel, !runtime.engine.isExternalMLXLoaded {
                    let previous = context.nativeMemoryAdaptation
                    context.nativeMemoryAdaptation = AgentRuntime.NativeMemoryAdaptation(
                        modelIdentifier: model.id, settings: settings.generationSettings,
                        effectiveKVBits: runtime.engine.agentEffectiveKVBits)
                    if context.nativeMemoryAdaptation != previous {
                        await notePassDiagnostic("Native Agent memory adaptation saved for this run")
                    }
                }
                // The pass after a launch_app says what became of its window picture:
                // withheld, or in this prompt. It stays until this pass has completed,
                // so an attempt that is started again says it again. The decision was
                // made at the launch; if this pass read everything all the same (memory
                // admission refused it, its cache was lost), its receipt says why.
                if let launchImage = AppLaunchImagePolicy.receipt(context.appLaunchImageDecision,
                    pictureInPrompt: context.appLaunchObservation != nil && context.computerObservation == nil
                        && !request.partialReport && computerObservation?.images.isEmpty == false) {
                    // This pass's own plan: the engine sets it before it hands over the stream.
                    let fullRead = runtime.engine.isExternalMLXLoaded ? nil : runtime.engine.lastQwenPassMetrics.flatMap {
                        AppLaunchImagePolicy.fullRead(reusedPrefixTokens: $0.reusedPrefixTokens,
                                                      invalidationReason: $0.invalidationReason)
                    }
                    if let recorder = runtime.engine.contextInspection, let passID = recorder.currentPassID {
                        recorder.update(passID) { $0.launchImage = launchImage; $0.launchImageFullRead = fullRead }
                    }
                    await notePassDiagnostic(AppLaunchImagePolicy.traceLine(launchImage, fullRead: fullRead))
                }
                // The pass this stream belongs to; its cost appears only at the join.
                let promptCostPassID = runtime.engine.promptCostPassID
                if let reasoning = runtime.engine.lastAgentPassReasoning {
                    await notePassDiagnostic(reasoning.traceSummary)
                }
                if let sampling = runtime.engine.lastAgentPassSampling {
                    await notePassDiagnostic(sampling.withSource(settings.generationSettings.samplingSource, fieldSources: settings.generationSettings.samplingFieldSources).traceSummary)
                }
                pendingPromptCostPassID = promptCostPassID
                pendingWallPassID = runtime.engine.contextInspection?.currentPassID
                let presenting = AgentPassTimingScope.current?.clock.begin(.waitingForUI)
                defer { presenting?.end() }
                let pass = try await consumeMLXAgentPass(
                    stream,
                    presentationThinkingEnabled: passThinkingEnabled,
                    readsGemmaCalls: runtime.engine.usesStrictGemmaToolReader(tools: passTools),
                    toolNames: ToolCallMarkupPresentationPolicy.names(in: passTools),
                    context: context,
                    runID: runID,
                    runtime: runtime,
                    generationMeasurement: generationMeasurement,
                    firstPromptAlreadyIncluded: true,
                    returnOnReasoningWatchdog: true,
                    stopsComputerWhitespace: true /* Build245: any Agent run; Gemma 4 blank lines */,
                    noToolCallLimits: noToolCallLimits,
                    passStartedAt: passStartedAt
                )
                // A pass the app stopped at a refused write_file is complete: the
                // driver turns it into an ordinary pass with a failed call.
                if pass.stopReason != .cancelled || AgentPassScope.current?.streamedWriteRefusal != nil, !Task.isCancelled {
                    completeStoppedAgentPassCapture(context: context, runtime: runtime)
                }
                if runtime.engine.lastAgentPassEndedAtForeignRoleMarker {
                    await notePassDiagnostic("pass ended at a foreign role marker")
                }
                // The model has seen a launch_app screenshot; later passes keep its text result.
                context.appLaunchObservation = nil
                context.appLaunchImageDecision = nil
                context.mcpImageObservation = MCPImageObservation()
                if let seconds = pass.prefillSeconds {
                    prefillRate.record(
                        promptTokens: promptTokenCount,
                        seconds: seconds
                    )
                }
                cachedAfterPass = pass.generatedTokens.map { promptTokenCount + $0 }
                // Recorded per pass so a run's cost can be split into prefill and
                // decode straight from the store. Every prior investigation had to
                // infer this from gaps between tool calls.
                await notePassDiagnostic(
                    AgentPassDiagnostic.summary(
                        promptTokens: promptTokenCount,
                        prefillSeconds: pass.prefillSeconds,
                        generatedTokens: pass.generatedTokens,
                        tokensPerSecond: pass.tokensPerSecond,
                        toolCalls: pass.calls.count,
                        receivedChunks: pass.receivedChunks
                    )
                )
                if let budget = runtime.engine.lastAgentPassReasoning?.budget,
                   let last = runtime.engine.contextInspection?.snapshot.passes.last,
                   let thought = last.reasoningTokens {
                    await notePassDiagnostic(AgentPassDiagnostic.reasoningSummary(tokens: thought,
                        seconds: last.reasoningSeconds, budget: budget, end: last.reasoningEnd))
                }
                if let qwen = runtime.engine.lastQwenPassMetrics {
                    await notePassDiagnostic(qwen.line)
                }
                if case .silentPassSeconds(let seconds) = pass.reasoningWatchdogInterruption {
                    prefillRate.record(
                        promptTokens: promptTokenCount,
                        seconds: AgentPrefillTimePolicy.unfinishedPrefillSeconds(waited: Double(seconds))
                    )
                }
                let passCalls = pass.calls
                let passText = pass.visibleText
                contextCompactionAttempted = false
                nextPassFollowsCompaction = false
                lastPassForContinuation = (
                    request.finalizing || request.verifiedResultsFinalization, usedCompactRender, passText
                )
                let answerText = context.currentMessage?.content ?? passText
                let presentedPass = answerText.hasPrefix(contentBeforePass)
                    ? String(answerText.dropFirst(contentBeforePass.count)) : answerText
                return AgentTurnPassResult(
                    calls: NativeToolCallArgumentPolicy.typed(passCalls, tools: passTools),
                    transcriptText: pass.malformedToolOutput ?? passText,
                    visibleText: passText,
                    answerText: answerText,
                    stop: AgentTurnStopReason(mlx: pass.stopReason),
                    malformedToolIntent: pass.malformedToolOutput != nil || pass.malformedToolCorrection != nil,
                    malformedToolCorrection: pass.malformedToolCorrection,
                    interruption: pass.reasoningWatchdogInterruption,
                    reasoningText: passThinkingEnabled
                        ? pass.reasoningText : "",
                    // Native template reasoning can reopen at a continuation
                    // whose existing display row is no longer empty. External
                    // transport supplies its own normalized explicit opener.
                    endedInsideReasoning: MLXAgentThinkingPresentationPolicy.endedInsideReasoning(
                        presentedPass: presentedPass, transcriptPass: passText,
                        startsInsideReasoning: !runtime.engine.isExternalMLXLoaded
                            && runtime.engine.currentMLXPassStartsInsideReasoning),
                    promptCostPassID: promptCostPassID,
                    inspectionPassID: pendingWallPassID,
                    prefixDigest: context.harness == nil ? nil : AgentHarnessRunMonitor.prefixDigest(
                        system: passSystem, tools: passTools,
                        head: (AgentMeasuredTranscriptPolicy.stableHead(modelMessages, task: prompt) ?? [])
                            .map { (role: $0.role.rawValue, content: $0.content) })
                )
                } catch {
                    try Task.checkCancellation()
                    guard AgentMemoryFailure.isRecoverable(error) else { throw error }
                    memoryRetries += 1
                    let clock = AgentPassTimingScope.current
                    if let timing = clock?.advance() {
                        let passID = pendingWallPassID ?? runtime.engine.contextInspection?.currentPassID
                        runtime.engine.contextInspection?.recordWallTime(timing, passID: passID)
                        await notePassDiagnostic(timing.line)
                    }
                    pendingWallPassID = nil
                    let waiting = clock?.clock.begin(.memoryWait)
                    defer { waiting?.end() }
                    diagnosticLane.record("Memory waiting: recovering the pending inference; executed tools are retained.", sink: nil, category: .memory)
                    setRunActivity(.waitingForMemory)
                    let recoveryReceipt = try await runtime.engine.recoverAgentMemoryFailure(error,
                        allowAutomatic8Bit: parameters.kvBits == nil && parameters.kvScheme == nil)
                    diagnosticLane.record(recoveryReceipt, sink: nil, category: .memory)
                    updateOwnedModel(context.currentMessage) {
                        $0.content = contentBeforePass
                        $0.reasoningLimitData = reasoningReceiptsBeforePass
                        $0.stoppedAgentPassDisplayText = nil
                    }
                    context.assistantOutputBytes = outputBytesBeforePass
                    context.displayTranscriptDivergedFromModelCache = true
                    if retryAdmission == nil {
                        retryAdmission = runtime.engine.agentMemoryRetryAdmission(parameters: parameters, promptTokens: pendingRetryTokens)
                    }
                    try await retryAdmission!.wait(failures: memoryRetries,
                        snapshot: { try await runtime.engine.agentMemoryRetrySnapshot() },
                        validate: { @MainActor in
                            try Task.checkCancellation()
                            guard self.userPauseIntentRunID != runID, runtime.performIfRunning(runID, {}) else { throw CancellationError() }
                        })
                    try Task.checkCancellation()
                    guard userPauseIntentRunID != runID, runtime.performIfRunning(runID, {}) else { throw CancellationError() }
                    diagnosticLane.record("Memory resumed: retrying the same pending step from saved history.", sink: nil, category: .memory)
                }
                }
            },
            apply: { [self] event in
                switch event {
                case .assistantPass(let pass):
                    inlineComputer.materialize(into: &messages)
                    messages.append(.assistant(pass.calls.isEmpty ? pass.transcriptText
                        : ToolTurnReasoningCarrier.wrap(pass.reasoningText, content: pass.transcriptText, verbatim: true),
                        toolCalls: pass.calls))
                    if settings.computerAppAccess != nil {
                        compactedComputerObservation = nil
                    }
                case .toolRequest(let call, let generatedInPass):
                    if !generatedInPass {
                        inlineComputer.materialize(into: &messages)
                        messages.append(.assistant("", toolCalls: [call]))
                    }
                case .toolResponse(let call, let result):
                    runtime.engine.contextInspection?.attribute([.init(text: result, kind: .observations,
                        source: .tool(call.function.name, browser: settings.computerAppAccess.map { ComputerAppBrowserPolicy.isBrowser($0.bundleIdentifier) } == true), role: "tool")])
                    messages.append(.tool(result, id: call.id))
                case .instruction(let text):
                    inlineComputer.materialize(into: &messages)
                    AgentMeasuredTranscriptPolicy.appendNotice(text, to: &messages, frozenCount: frozenMessageCount)
                case .ownerInstruction(let text), .planningInstruction(let text):
                    inlineComputer.materialize(into: &messages)
                    messages.append(.user(text))
                case .beginResponseSegment:
                    try beginAgentResponseSegment(context: context, runID: runID, runtime: runtime)
                case .discardResponseAttempt:
                    try discardAgentResponseAttempt(context: context, runID: runID, runtime: runtime)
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
                    updateOwnedModel(context.currentMessage) {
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
                if let model = runtime.engine.loadedModel, !runtime.engine.isExternalMLXLoaded {
                    let previous = context.nativeMemoryAdaptation
                    context.nativeMemoryAdaptation = AgentRuntime.NativeMemoryAdaptation(
                        modelIdentifier: model.id, settings: settings.generationSettings,
                        effectiveKVBits: runtime.engine.agentEffectiveKVBits)
                    if context.nativeMemoryAdaptation != previous {
                        await notePassDiagnostic("Native Agent memory adaptation saved for this run")
                    }
                }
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
                    passID: pendingWallPassID ?? runtime.engine.contextInspection?.currentPassID)
                pendingWallPassID = nil
                await notePassDiagnostic(timing.line)
            },
            recoverContextOverflow: { error in
                guard !contextCompactionAttempted,
                      let measured = AgentMeasuredTranscriptPolicy.overflowMeasurement(error) else { return false }
                contextCompactionAttempted = true
                let ownsNativePages = inlineComputer.hasInlinedPages
                let projection = inlineComputer.compactionProjection(messages,
                    currentSequence: lastPromptComputerSequence,
                    currentObservation: lastPromptComputerObservation)
                let nativeProjectionTokens = ownsNativePages ? try await runtime.engine.preflightTextContext(
                    messages: [.system(system)] + projection.messages, tools: tools,
                    thinkingEnabled: settings.thinkingEnabled, reasoningStrength: settings.reasoningStrength,
                    computerObservation: projection.currentObservation) : nil
                let measureCandidate: @MainActor ([Chat.Message]) async throws -> Int? = { candidate in
                    try await runtime.engine.preflightTextContext(
                        messages: [.system(system)] + candidate, tools: tools,
                        thinkingEnabled: settings.thinkingEnabled, reasoningStrength: settings.reasoningStrength,
                        computerObservation: projection.currentObservation)
                }
                // The same session record as the soft trigger, here at the hard limit.
                var record: AgentSessionRecordOutcome<Chat.Message>?
                if !ownsNativePages {
                    let number = ((await currentAgentState?())?.contextCompactionCount ?? 0) + 1
                    record = try await AgentMeasuredTranscriptPolicy.compactToSessionRecord(projection.messages, task: prompt,
                        number: number, placement: recordPlacement,
                        target: AgentSessionRecord.targetTokens(window: runtime.engine.effectiveContextTokens ?? measured.limit),
                        hardLimit: measured.limit, measure: measureCandidate)
                }
                let fitting: (messages: [Chat.Message], tokens: Int?)
                if case .rewrite(let candidate, let tokens, _)? = record {
                    fitting = (candidate, tokens)
                } else if let nativeProjectionTokens, nativeProjectionTokens < measured.limit {
                    fitting = (projection.messages, nativeProjectionTokens)
                } else {
                    fitting = try await AgentMeasuredTranscriptPolicy.compactToFit(projection.messages, task: prompt,
                        contextLimit: measured.limit, measure: measureCandidate)
                }
                guard let compactedTokens = fitting.tokens, compactedTokens < measured.tokens,
                      !ownsNativePages || compactedTokens < measured.limit else { return false }
                let compacted = fitting.messages
                await self.reviewAgentMemory(system: system, messages: compacted,
                    tools: tools, settings: settings, runtime: runtime,
                    chat: context.thread.runtimeDescriptor.identity, beforeCompaction: true,
                    expectedWorkspace: memoryReviewWorkspace, diagnostic: notePassDiagnostic)
                await beforeContextCompaction?()
                try Task.checkCancellation()
                if ownsNativePages {
                    try await onContextCompacted("Reactive context recovery: measured \(measured.tokens) tokens / \(measured.limit); summarized earlier exchanges; requirements, errors and recent turns retained",
                                             compactedTokens, true)
                }
                messages = compacted
                nextPassFollowsCompaction = true
                inlineComputer = ComputerInlineObservationLedger()
                lastPromptComputerObservation = projection.currentObservation
                compactedComputerObservation = nil
                if let observation = projection.currentObservation, let sequence = lastPromptComputerSequence {
                    compactedComputerObservation = (sequence, observation)
                }
                lastCompactedPromptTokens = compactedTokens
                // Earlier results left the model's view: the harness must not point at them.
                context.harness?.noteRebase()
                try Task.checkCancellation()
                if !ownsNativePages {
                    try await onContextCompacted("Reactive context recovery: measured \(measured.tokens) tokens / \(measured.limit); summarized earlier exchanges; requirements, errors and recent turns retained",
                                             compactedTokens, true)
                }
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
            profile: .parent(backend: .mlx, prompt: prompt,
                             overviewRequest: overviewRequest,
                             forceCouncilSynthesis: forceCouncilSynthesis,
                             allowsComputerPartialReport: settings.computerAppAccess != nil),
            adapter: adapter,
            authority: AgentTurnAuthority(
                dispatch: { call in try await dispatchGate.dispatch(call, using: dispatch) },
                reviewTextCompletion: reviewTextCompletion,
                reviewWindowCompletion: reviewTextCompletion,
                requestPostVerificationFinalization: requestPostVerificationFinalization,
                reasoningRecoveryBudget: reasoningRecoveryBudget,
                onActivity: { [self] state, diagnostic in
                    setRunActivity(state)
                    await notePassDiagnostic(diagnostic)
                },
                cachedFinalizationPrompt: { await dispatchGate.finalizationPrompt(for: prompt) },
                verifiedResultsFallback: { await dispatchGate.verifiedResultsFallback() },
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
                streamedWriteGuard: streamedWriteGuard,
                refuseStreamedWrite: refuseStreamedWrite.map { refuse in
                    { call, refusal in try await refuse(call, refusal) }
                },
                passFinished: harnessPassFinished,
                lastCallFailed: harnessLastCallFailed,
                actionRecovery: context.actionRecovery
            ),
            activeClock: context.planningClock,
            checkpointActiveTime: context.checkpointPlanningTime
        )
        let appOwnedWindowReport = finalAnswer.hasPrefix(String(localized: "Not finished. Known window issues:"))
        if appOwnedWindowReport {
            // The streamed model verdict differs from the durable app-owned
            // report. Never carry its old "ready" prefix into a follow-up.
            context.displayTranscriptDivergedFromModelCache = true
            lastPassForContinuation = nil
            agentTranscriptContinuations.removeValue(forKey: context.thread.runtimeDescriptor.identity)
            runtime.engine.invalidateSession(for: context.thread.runtimeDescriptor)
        }
        if let current = context.currentMessage ?? context.assistantMessage,
           ThinkingParser.parse(current.content).answer.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            || appOwnedWindowReport {
            updateOwnedModel(current) { $0.content = finalAnswer }
        }
        // Keep optional post-answer inference and its captured prompt opt-in.
        if settings.agentMemoryReviewEnabled {
            let reviewMessages = messages + [.assistant(lastPassForContinuation?.transcript ?? finalAnswer)]
            let reviewChat = context.thread.runtimeDescriptor.identity
            context.agentMemoryReview = { [weak self] in
                guard let self else { return }
                await self.reviewAgentMemory(system: system, messages: reviewMessages, tools: tools,
                    settings: settings, runtime: runtime, chat: reviewChat,
                    expectedWorkspace: memoryReviewWorkspace, diagnostic: notePassDiagnostic)
            }
        }
        // Keep the transcript this run's cache ends with for the next message:
        // only an ordinary final pass rendered from `messages` matches it.
        if canonicalRecoveryState == nil, appOwnedCouncilReceipt == nil, !forceCouncilSynthesis,
           context.agentAttachments == nil, settings.computerAppAccess == nil,
           let lastPass = lastPassForContinuation, !lastPass.finalizing, !lastPass.compactRender,
           let sessionID = runtime.engine.liveAgentContinuationSessionID,
           let modelIdentifier = runtime.engine.loadedModel?.id {
            agentTranscriptContinuations[context.thread.runtimeDescriptor.identity] = AgentTranscriptContinuation(
                sessionID: sessionID,
                modelIdentifier: modelIdentifier,
                messages: messages + [.assistant(lastPass.transcript)]
            )
        }
    }

    func persistReasoningReceipt(passID: UUID?, recorder: ContextInspectionRecorder?, message: StoredMessage?, onlyIfCut: Bool = false) {
        guard let passID, let message, !message.isDeleted,
              let pass = recorder?.snapshot.generationMetrics?.first(where: { $0.id == passID }),
              pass.reasoningBudget != nil, !onlyIfCut || pass.reasoningCutAtToken != nil else { return }
        let receipt = ReasoningLimitReceipt(pass)
        guard message.reasoningLimitReceipts.last != receipt else { return }
        var receipts = message.reasoningLimitReceipts.filter { $0.passID != passID }
        receipts.append(receipt)
        guard let data = try? JSONEncoder().encode(receipts) else { return }
        updateOwnedModel(message) { $0.reasoningLimitData = data }
    }

    func enforceMLXPrefillSafety(
        promptTokens: Int,
        engine: LLMEngine
    ) throws {
        if let limit = engine.maximumSafePrefillTokens, limit > 0, max(0, promptTokens) > limit {
            throw ChatContentLimitError.modelPrefillSafetyLimitExceeded(
                promptTokens: promptTokens,
                limit: limit
            )
        }
        // Native MLX admits actual incremental allocations after choosing its
        // live/disk/cold cache path, then renews admission at safe boundaries.
    }

    private struct MLXAgentPassResult {
        let calls: [ToolCall]
        let visibleText: String
        let malformedToolOutput: String?
        let malformedToolCorrection: String?
        let stopReason: GenerateStopReason?
        let reasoningWatchdogInterruption: AgentGenerationWatchdogPolicy.Interruption?
        /// Time from creating the session to the first generated unit, which on
        /// a cold `ChatSession` is the prefill.
        let prefillSeconds: Double?
        let generatedTokens: Int?
        let receivedChunks: Int
        let tokensPerSecond: Double?
        /// The pass's thought as the model wrote it, reasoning tags removed.
        let reasoningText: String
    }

    /// The last assistant segment is the final-answer candidate. Earlier
    /// segments remain in their original timeline position before the tools
    /// they introduced, instead of being concatenated into the copied answer.
    func beginAgentResponseSegment(
        context: ChatRunContext,
        runID: RunSupervisor.RunID,
        runtime: RuntimeCoordinator
    ) throws {
        guard let current = context.currentMessage ?? context.assistantMessage else {
            throw CancellationError()
        }
        guard runtime.performIfRunning(runID, {
            if !current.content.isEmpty {
                context.currentMessage = continuation(after: current, thread: context.thread)
                if let next = context.currentMessage,
                   let latest = context.thread.messages.filter({ $0.isTool || $0.isUser }).map(\.timestamp).max(), next.timestamp <= latest {
                    updateOwnedModel(next) { $0.timestamp = latest.addingTimeInterval(0.001) }
                }
                context.displayTranscriptDivergedFromModelCache = true
            } else {
                // A call-only pass reuses the initial empty placeholder. Its
                // original timestamp predates the tool, so move that same
                // message after the tool before storing the final synthesis.
                if let latestToolTimestamp = context.thread.messages.lazy
                    .filter({ $0.isTool || $0.isUser }).map(\.timestamp).max(),
                   current.timestamp <= latestToolTimestamp {
                    updateOwnedModel(current) {
                        $0.timestamp = latestToolTimestamp.addingTimeInterval(0.001)
                    }
                }
                context.currentMessage = current
            }
        }) else { throw CancellationError() }
    }

    /// A rejected synthesis is one response attempt, even when output-length
    /// continuation produced it over several passes. Do not retain its prefix
    /// as part of the corrected answer or erase preceding tool narration.
    func discardAgentResponseAttempt(
        context: ChatRunContext,
        runID: RunSupervisor.RunID,
        runtime: RuntimeCoordinator
    ) throws {
        guard let current = context.currentMessage ?? context.assistantMessage else {
            throw CancellationError()
        }
        guard runtime.performIfRunning(runID, {
            context.assistantOutputBytes = max(
                0, context.assistantOutputBytes - current.content.utf8.count
            )
            updateOwnedModel(current) {
                $0.content = ""
                $0.reasoningLimitData = nil
            }
            context.displayTranscriptDivergedFromModelCache = true
        }) else { throw CancellationError() }
    }

    private func consumeMLXAgentPass(
        _ stream: AsyncThrowingStream<Generation, Error>,
        presentationThinkingEnabled: Bool,
        readsGemmaCalls: Bool,
        toolNames: Set<String>,
        context: ChatRunContext,
        runID: RunSupervisor.RunID,
        runtime: RuntimeCoordinator,
        generationMeasurement: ModelGenerationMeasurement,
        firstPromptAlreadyIncluded: Bool = false,
        segmentsNativeToolContinuations: Bool = false,
        returnOnReasoningWatchdog: Bool = false,
        stopsComputerWhitespace: Bool = false,
        noToolCallLimits: AgentGenerationWatchdogPolicy.Limits = .default,
        passStartedAt: ContinuousClock.Instant? = nil
    ) async throws -> MLXAgentPassResult {
        try startStreamCheckpoints(context: context, runID: runID, runtime: runtime)
        guard var current = context.currentMessage ?? context.assistantMessage else {
            throw CancellationError()
        }
        let reasoningMessage = current
        let receiptRecorder = runtime.engine.contextInspection
        let receiptPassID = receiptRecorder?.currentPassID
        defer { persistReasoningReceipt(passID: receiptPassID, recorder: receiptRecorder, message: reasoningMessage) }
        var contentWasEmptyAtPassStart = current.content.isEmpty
        var pendingSegmentBreak = false
        var calls: [ToolCall] = []
        var gemma = readsGemmaCalls ? GemmaToolProtocol.MLXStream() : nil
        var visibleFragments: [String] = []
        var generatedTokens: Int?
        var reportedDecodeSeconds: Double?
        var decodeTokensPerSecond: Double?
        var pendingVisibleText = ""
        var outputNormalizer = MLXOutputNormalizer.Stream()
        var displayNormalizer = MLXOutputNormalizer.Stream(mapsThoughtChannel: presentationThinkingEnabled)
        var reasoningNormalizer = MLXOutputNormalizer.Stream(mapsThoughtChannel: true)
        var reasoningSource = ""
        var pendingCallText = ""
        var callTextStartsInsideReasoning = runtime.engine.currentMLXPassStartsInsideReasoning
        var residualTextFragments: [String] = []
        var malformedTextCall = false
        var stopReason: GenerateStopReason?
        defer {
            if context.stoppedAgentPassCapture != nil {
                let display = ToolCallMarkupPresentationPolicy.visibleText(
                    MLXOutputNormalizer.sanitizedText(current.content + pendingVisibleText),
                    toolNames: toolNames)
                context.stoppedAgentPassDisplayText = AgentStoppedPassCapture.displaySuffix(display)
            }
        }
        let traceNativeOutput = RawProtocolTrace.shared.isEnabled && !runtime.engine.isExternalMLXLoaded
        var diagnosticOutput = ""
        var diagnosticBytes = 0
        var diagnosticTruncated = false
        defer {
            if traceNativeOutput {
                RawProtocolTrace.shared.record(diagnosticOutput, backend: "native-mlx-post-parser",
                    finishReason: stopReason.map { String(describing: $0) },
                    failure: diagnosticTruncated ? "Diagnostic stream exceeded the retained byte limit" : nil)
            }
        }
        var watchdog = AgentGenerationWatchdogPolicy(stopsComputerWhitespace: stopsComputerWhitespace)
        let reasoningWatchdogInterruption: AgentGenerationWatchdogPolicy.Interruption? = nil
        let clock = ContinuousClock()
        var lastPresentation = clock.now
        var lastTelemetryPresentation = clock.now
        // Timed from the first generated unit, so a long prefill is never
        // charged to the model's reasoning budget. Prefill gets its own
        // measurement instead of being invisible.
        var generationStartedAt: ContinuousClock.Instant?
        var prefillSeconds: Double?
        // API3 buffers all output until Done validates the entire response.
        // Observe validated raw-token activity and its channel metadata while
        // keeping partial response text and executable calls private.
        let bufferedProgress = runtime.engine.liveExternalGenerationProgress
        let bufferedActivity: Task<Void, Never>? = runtime.engine.isExternalMLXLoaded ? Task { @MainActor [weak self] in
            while !Task.isCancelled {
                guard let self, self.activeHandle?.id == runID,
                      runtime.engine.liveExternalGenerationProgress === bufferedProgress else { return }
                if bufferedProgress.hasStarted {
                    runtime.performIfRunning(runID) {
                        switch bufferedProgress.activity.snapshot.channel {
                        case .reasoning: self.setRunActivity(.reasoning)
                        case .tool: self.setRunActivity(.preparingToolCall)
                        case .answer, .unknown: self.setRunActivity(.composing)
                        }
                    }
                }
                do { try await Task.sleep(for: .milliseconds(250)) }
                catch { return }
            }
        } : nil
        defer { bufferedActivity?.cancel() }
        var contextMeter = ContextMeterLiveAccumulator(
            currentTokens: context.thread.contextTokens,
            firstPromptAlreadyIncluded: firstPromptAlreadyIncluded
        )

        func collectTextCalls() {
            guard gemma == nil else { return }
            let extraction = FunctionXMLToolCallPolicy.extract(from: pendingCallText,
                initiallyInsideReasoning: callTextStartsInsideReasoning)
            calls.append(contentsOf: extraction.calls)
            malformedTextCall = malformedTextCall
                || ToolCallMarkupPresentationPolicy.containsMarkup(in: extraction.remainingText, toolNames: toolNames,
                    initiallyInsideReasoning: callTextStartsInsideReasoning)
            residualTextFragments.append(ToolCallMarkupPresentationPolicy.visibleText(extraction.remainingText, toolNames: toolNames,
                initiallyInsideReasoning: callTextStartsInsideReasoning))
            pendingCallText = ""
            callTextStartsInsideReasoning = false
        }

        func flushPendingText() throws {
            guard !pendingVisibleText.isEmpty else { return }
            if pendingSegmentBreak {
                try beginAgentResponseSegment(context: context, runID: runID, runtime: runtime)
                guard let next = context.currentMessage else { throw CancellationError() }
                current = next
                contentWasEmptyAtPassStart = current.content.isEmpty
                pendingSegmentBreak = false
            }
            let presented = pendingVisibleText
            pendingVisibleText.removeAll(keepingCapacity: true)
            let applied = runtime.performIfRunning(runID) {
                let appended = appendChunk(
                    presented,
                    to: current,
                    thinkingEnabled: presentationThinkingEnabled,
                    preOpensThinking: runtime.engine.currentMLXPassStartsInsideReasoning,
                    remainingRunBytes: max(
                        0,
                        ChatContentPolicy.maxAssistantOutputBytes
                            - current.content.utf8.count
                    )
                )
                context.assistantOutputBytes += appended.bytes
            }
            guard applied else { throw CancellationError() }
            // Channels may reopen after a tool/continuation. The watchdog's
            // historical "answer reached" latch is not the current UI phase.
            setRunActivity(AgentActivityPresentationPolicy.generationPhase(parsed: current.parsedThinking))
            persistReasoningReceipt(passID: receiptPassID, recorder: receiptRecorder, message: reasoningMessage, onlyIfCut: true)
            try checkpointStream(context: context, bytes: presented.utf8.count)
            lastPresentation = clock.now
        }

        defer {
            if let capture = AgentPassScope.current, capture.wasRequested {
                collectTextCalls()
                if let raw = gemma?.retainedRaw {
                    calls = AgentCompletedCallPrefix.calls(in: raw, tools: [], nativeGemma: true)
                }
                capture.record(calls)
            }
        }
        generationLoop: for try await generation in stream {
            if case .chunk(let chunk) = generation {
                context.stoppedAgentPassCapture?.appendFallback(chunk)
            }
            try Task.checkCancellation()
            switch generation {
            case .chunk(let chunk):
                if AgentPassScope.current?.observeFallback(chunk) == true { throw CancellationError() }
                if traceNativeOutput {
                    let fragment = ChatContentPolicy.boundedFragment(chunk,
                        maximumBytes: max(0, ExternalAgentProtocol.maximumTraceBytes - diagnosticBytes))
                    diagnosticOutput += fragment.value
                    diagnosticBytes += fragment.value.utf8.count
                    diagnosticTruncated = diagnosticTruncated || fragment.wasTruncated
                }
                let isFirstUnit = generationStartedAt == nil
                let startedAt = generationStartedAt ?? clock.now
                generationStartedAt = startedAt
                if isFirstUnit, let passStartedAt {
                    prefillSeconds = AgentGenerationWatchdogPolicy.seconds(
                        passStartedAt.duration(to: startedAt)
                    )
                }
                watchdog.observe(chunk)
                let liveContextTokens = contextMeter.recordGeneratedUnit()
                let publishesTelemetry = StreamPresentationPolicy
                    .shouldPublishTelemetry(
                        elapsed: lastTelemetryPresentation.duration(to: clock.now)
                    )
                guard runtime.performIfRunning(runID, {
                    runtime.engine.recordGeneratedChunk()
                    if publishesTelemetry {
                        updateOwnedModel(context.thread) {
                            $0.contextTokens = liveContextTokens
                        }
                    }
                }) else { throw CancellationError() }
                if publishesTelemetry {
                    lastTelemetryPresentation = clock.now
                    try checkpointStream(context: context)
                }
                let text = gemma?.consume(chunk) ?? chunk
                let visibleChunk = outputNormalizer.consume(text)
                let displayChunk = displayNormalizer.consume(text)
                pendingCallText += visibleChunk
                if reasoningSource.utf8.count < ToolTurnReasoningCarrier.maximumSourceBytes {
                    reasoningSource += ChatContentPolicy.boundedFragment(reasoningNormalizer.consume(text),
                        maximumBytes: ToolTurnReasoningCarrier.maximumSourceBytes - reasoningSource.utf8.count).value
                }
                guard !visibleChunk.isEmpty || !displayChunk.isEmpty else { continue }
                if !visibleChunk.isEmpty { visibleFragments.append(visibleChunk) }
                pendingVisibleText += displayChunk
                if StreamPresentationPolicy.shouldFlush(
                    elapsed: lastPresentation.duration(to: clock.now),
                    bufferedBytes: pendingVisibleText.utf8.count
                ) || StreamPresentationPolicy.leavesThought(pendingVisibleText, recentCharacters: displayChunk.count) {
                    try flushPendingText()
                }
            case .toolCall(let call):
                if gemma != nil {
                    gemma?.rejectParsedCall()
                    continue generationLoop
                }
                try flushPendingText()
                // A native event and text fallback may occur in the same
                // response. Drain preceding text first to preserve call order.
                collectTextCalls()
                // The upstream parser hides the tool payload until it is
                // complete. Its arrival is output, not a silent prefill.
                generationStartedAt = generationStartedAt ?? clock.now
                watchdog.observeToolCall()
                calls.append(call)
                pendingSegmentBreak = segmentsNativeToolContinuations
                setRunActivity(.preparing(tool: call.function.name))
            case .info(let info):
                runtime.engine.inspectMLXCompletion(info)
                stopReason = info.stopReason
                generatedTokens = max(0, info.generationTokenCount)
                decodeTokensPerSecond = info.tokensPerSecond
                prefillSeconds = AgentPassDiagnostic.completedPrefillSeconds(
                    observed: prefillSeconds, reported: info.promptTime,
                    buffersProtocolOutput: runtime.engine.isExternalMLXLoaded
                        || runtime.engine.usesDefaultToolProtocol
                )
                if info.generateTime.isFinite, info.generateTime >= 0 {
                    reportedDecodeSeconds = info.generateTime
                    if prefillSeconds == nil, let passStartedAt {
                        let elapsed = AgentGenerationWatchdogPolicy.seconds(passStartedAt.duration(to: clock.now))
                        prefillSeconds = max(0, elapsed - info.generateTime)
                    }
                }
                let completionMetrics = generationMeasurement.completed(
                    tokensPerSecond: info.tokensPerSecond,
                    at: clock.now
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
        let tail = gemma?.finish() ?? ""
        let finalChunk = outputNormalizer.consume(tail) + outputNormalizer.finish()
        if !finalChunk.isEmpty { visibleFragments.append(finalChunk) }
        pendingCallText += finalChunk
        reasoningSource += ChatContentPolicy.boundedFragment(
            reasoningNormalizer.consume(tail) + reasoningNormalizer.finish(),
            maximumBytes: max(0, ToolTurnReasoningCarrier.maximumSourceBytes - reasoningSource.utf8.count)).value
        pendingVisibleText += displayNormalizer.consume(tail) + displayNormalizer.finish()
        let gemmaResult = gemma?.result(stopReason: stopReason)
        if let gemmaResult { calls = gemmaResult.calls }
        collectTextCalls()
        try flushPendingText()
        try Task.checkCancellation()
        if pendingSegmentBreak {
            // A tool-only terminal pass has no answer. Leave an empty final
            // candidate so the existing verified finalizer/failure handles it.
            try beginAgentResponseSegment(context: context, runID: runID, runtime: runtime)
            guard let next = context.currentMessage else { throw CancellationError() }
            current = next
            contentWasEmptyAtPassStart = current.content.isEmpty
        }
        let repairedContent = ToolCallMarkupPresentationPolicy.visibleText(MLXAgentThinkingPresentationPolicy
            .repairedContentAfterPass(
                current.content,
                presentationThinkingEnabled: presentationThinkingEnabled,
                contentWasEmptyAtPassStart: contentWasEmptyAtPassStart
            ), toolNames: toolNames)
        if repairedContent != current.content {
            let removedBytes = current.content.utf8.count - repairedContent.utf8.count
            guard runtime.performIfRunning(runID, {
                updateOwnedModel(current) {
                    $0.content = repairedContent
                }
                context.assistantOutputBytes = max(
                    0,
                    context.assistantOutputBytes - removedBytes
                )
                context.displayTranscriptDivergedFromModelCache = true
            }) else { throw CancellationError() }
        }
        try checkpointStream(context: context, force: true)
        if let interruption = reasoningWatchdogInterruption,
           !returnOnReasoningWatchdog {
            throw ToolExecutionError.generationWatchdogReached(interruption)
        }
        let decodeSeconds = reportedDecodeSeconds ?? generationStartedAt.map {
            AgentGenerationWatchdogPolicy.seconds($0.duration(to: clock.now))
        }
        runtime.engine.completeLastQwenPass(
            generatedTokens: generatedTokens,
            prefillSeconds: prefillSeconds,
            decodeSeconds: decodeSeconds,
            toolCallCount: calls.count
        )
        return MLXAgentPassResult(
            calls: calls,
            // Gemma's thought text reaches the history as the turn's reasoning only. With
            // its channel markers stripped it would also be the turn's visible text, which
            // the template writes after the tool response, closing the turn.
            visibleText: gemma == nil ? residualTextFragments.joined(separator: "\n")
                : ThinkingParser.parse(reasoningSource).answer,
            malformedToolOutput: gemmaResult?.malformed == true ? gemma?.retainedRaw
                : (malformedTextCall ? visibleFragments.joined() : nil),
            malformedToolCorrection: gemma?.correctiveInstruction,
            stopReason: stopReason,
            reasoningWatchdogInterruption: reasoningWatchdogInterruption,
            prefillSeconds: prefillSeconds,
            generatedTokens: generatedTokens,
            receivedChunks: watchdog.generatedUnits,
            tokensPerSecond: decodeTokensPerSecond,
            reasoningText: ToolTurnReasoningCarrier.thought(in: reasoningSource,
                preOpened: presentationThinkingEnabled && runtime.engine.currentMLXPassStartsInsideReasoning,
                verbatim: true)
        )
    }

    func consume(
        _ stream: AsyncThrowingStream<Generation, Error>,
        settings: ChatRunSettings,
        context: ChatRunContext,
        runID: RunSupervisor.RunID,
        runtime: RuntimeCoordinator,
        generationMeasurement: ModelGenerationMeasurement,
        firstPromptAlreadyIncluded: Bool = false,
        producer: MLXOutputNormalizer.ChatProducer = .rawSession
    ) async throws {
        try startStreamCheckpoints(context: context, runID: runID, runtime: runtime)
        guard var current = context.assistantMessage else {
            throw CancellationError()
        }
        let preOpensThinking = producer == .engineNormalized && !runtime.engine.isExternalMLXLoaded
            ? runtime.engine.currentMLXPassStartsInsideReasoning
            : runtime.engine.loadedModel?.preOpensThinking == true
        var endedByLength = false
        let reasoningMessage = current
        let receiptRecorder = runtime.engine.contextInspection
        let receiptPassID = producer == .engineNormalized ? receiptRecorder?.currentPassID : nil
        defer { persistReasoningReceipt(passID: receiptPassID, recorder: receiptRecorder, message: reasoningMessage) }
        var contentWasEmptyAtPassStart = current.content.isEmpty
        var pendingSegmentBreak = false
        var pendingText = ""
        var textNormalizer = MLXOutputNormalizer.ChatStream(
            harmony: await runtime.engine.hasNativeHarmonyTokenizer(), producer: producer)
        var assistantBytes = context.assistantOutputBytes
        let clock = ContinuousClock()
        var lastPresentation = clock.now
        var lastTelemetryPresentation = clock.now
        var contextMeter = ContextMeterLiveAccumulator(
            currentTokens: context.thread.contextTokens,
            firstPromptAlreadyIncluded: firstPromptAlreadyIncluded
        )

        func flushPendingText() throws {
            guard !pendingText.isEmpty else { return }
            let presented = pendingText
            pendingText.removeAll(keepingCapacity: true)
            var outputLimitReached = false
            let applied = runtime.performIfRunning(runID) {
                if pendingSegmentBreak {
                    pendingSegmentBreak = false
                    current = continuation(after: current, thread: context.thread)
                    contentWasEmptyAtPassStart = current.content.isEmpty
                    context.currentMessage = current
                }
                let appended = appendChunk(
                    presented,
                    to: current,
                    thinkingEnabled: settings.thinkingEnabled,
                    preOpensThinking: preOpensThinking,
                    remainingRunBytes: max(
                        0,
                        ChatContentPolicy.maxAssistantOutputBytes - assistantBytes
                    )
                )
                assistantBytes += appended.bytes
                context.assistantOutputBytes = assistantBytes
                outputLimitReached = appended.wasTruncated
            }
            guard applied else { throw CancellationError() }
            if outputLimitReached {
                guard runtime.performIfRunning(runID, {
                    updateOwnedModel(current) { $0.chatOutputLimitStorage = current.chatOutputEndedInsideReasoning ? "reasoning" : "answer" }
                    context.displayTranscriptDivergedFromModelCache = true
                }) else { throw CancellationError() }
                try checkpointStream(context: context, force: true)
                throw ChatContentLimitError.assistantOutputTooLarge(ChatContentPolicy.maxAssistantOutputBytes)
            }
            persistReasoningReceipt(passID: receiptPassID, recorder: receiptRecorder, message: reasoningMessage, onlyIfCut: true)
            try checkpointStream(context: context, bytes: presented.utf8.count)
            lastPresentation = clock.now
        }

        for try await generation in stream {
            try Task.checkCancellation()
            switch generation {
            case .chunk(let chunk):
                let liveContextTokens = contextMeter.recordGeneratedUnit()
                let publishesTelemetry = StreamPresentationPolicy
                    .shouldPublishTelemetry(
                        elapsed: lastTelemetryPresentation.duration(to: clock.now)
                    )
                guard runtime.performIfRunning(runID, {
                    runtime.engine.recordGeneratedChunk()
                    if publishesTelemetry {
                        updateOwnedModel(context.thread) {
                            $0.contextTokens = liveContextTokens
                        }
                    }
                }) else { throw CancellationError() }
                if publishesTelemetry {
                    lastTelemetryPresentation = clock.now
                    try checkpointStream(context: context)
                }
                let normalized = textNormalizer.consume(chunk)
                pendingText += normalized
                if StreamPresentationPolicy.shouldFlush(
                    elapsed: lastPresentation.duration(to: clock.now),
                    bufferedBytes: pendingText.utf8.count
                ) || StreamPresentationPolicy.leavesThought(pendingText, recentCharacters: normalized.count) {
                    try flushPendingText()
                }
            case .toolCall:
                try flushPendingText()
                pendingSegmentBreak = true
            case .info(let info):
                endedByLength = info.stopReason == .length
                runtime.engine.inspectMLXCompletion(info)
                let completionMetrics = generationMeasurement.completed(
                    tokensPerSecond: info.tokensPerSecond,
                    at: clock.now
                )
                let completedContextTokens = ContextMeterPresentation.carriedTokenCount(
                    completed: contextMeter.recordCompletion(
                        promptTokenCount: info.promptTokenCount,
                        generationTokenCount: info.generationTokenCount),
                    reasoningTokens: droppedReasoningTokens(of: receiptPassID ?? receiptRecorder?.currentPassID,
                        recorder: receiptRecorder, thread: context.thread, engine: runtime.engine,
                        thinkingEnabled: settings.thinkingEnabled))
                guard runtime.performIfRunning(runID, {
                    persistCompletionMetrics(completionMetrics, to: current, runtime: runtime)
                    updateOwnedModel(context.thread) {
                        $0.contextTokens = completedContextTokens
                    }
                }) else { throw CancellationError() }
            }
        }
        pendingText += textNormalizer.finish()
        try flushPendingText()
        try Task.checkCancellation()

        let repaired = MLXAgentThinkingPresentationPolicy.repairedContentAfterPass(
            current.content,
            presentationThinkingEnabled: settings.thinkingEnabled,
            contentWasEmptyAtPassStart: contentWasEmptyAtPassStart
        )
        if repaired != current.content {
            guard runtime.performIfRunning(runID, {
                updateOwnedModel(current) { $0.content = repaired }
                context.displayTranscriptDivergedFromModelCache = true
            }) else { throw CancellationError() }
        }

        if endedByLength {
            let insideReasoning = current.chatOutputEndedInsideReasoning
            guard runtime.performIfRunning(runID, {
                updateOwnedModel(current) { $0.chatOutputLimitStorage = insideReasoning ? "reasoning" : "answer" }
                if insideReasoning { context.displayTranscriptDivergedFromModelCache = true }
            }) else { throw CancellationError() }
        }
        try checkpointStream(context: context, force: true)
    }
}
