import Foundation
import MLXLMCommon

/// Immutable text-only input shared by Council and explicit comparisons. It has
/// no tool catalog, Agent loop, model-family recipe, or role output limit.
struct TextAnswerSettings: Codable, Hashable, Sendable {
    let generation: ChatGenerationSettings
    let thinking: Bool
    let strength: ReasoningStrength

    init(_ settings: ChatRunSettings) {
        generation = settings.generationSettings
        thinking = settings.thinkingEnabled
        strength = settings.reasoningStrength
    }
}

struct TextAnswerMessage: Codable, Hashable, Sendable {
    let role: String
    let content: String
    var mlx: Chat.Message { .init(role: Chat.Message.Role(rawValue: role) ?? .user, content: content) }
    var gguf: GGUFChatMessage { .init(role: role, content: content) }
}

struct TextAnswerMetrics: Codable, Hashable, Sendable {
    var promptTokens: Int?
    var generatedTokens: Int?
    var prefillSeconds: Double?
    var decodeSeconds: Double?
    var wallSeconds: Double = 0
    var endedByLength = false
    var endedByCancellation = false
    var endedInsideReasoning = false
}

enum TextAnswerPhase: String, Codable, Hashable, Sendable {
    case reading, reasoning, answering
    var title: String {
        switch self {
        case .reading: String(localized: "Reading context…")
        case .reasoning: String(localized: "Reasoning…")
        case .answering: String(localized: "Composing the response…")
        }
    }
}

struct TextAnswerOutput: Sendable {
    let raw: String
    let metrics: TextAnswerMetrics
    var answer: String { ThinkingParser.parse(raw).answer.trimmingCharacters(in: .whitespacesAndNewlines) }
    var complete: Bool {
        !metrics.endedByLength && !metrics.endedByCancellation && !metrics.endedInsideReasoning
            && ThinkingParser.parse(raw).isThinkingFinished && !answer.isEmpty
    }
}

@MainActor
enum TextAnswerWorkflow {
    #if DEBUG
    @TaskLocal static var normalizationObserver: (@MainActor @Sendable () -> Void)?
    #endif
    /// Every path joins the actual producer before a caller may save a final
    /// stage, unload, or begin another model. Automatic output uses the exact
    /// remaining context; explicit user output settings remain in force.
    static func pass(engine: LLMEngine, chat: ChatRuntimeIdentity, system: String,
        messages: [TextAnswerMessage], settings: TextAnswerSettings,
        retainsProducerCancellation: Bool = false,
        onMetrics: (TextAnswerMetrics) throws -> Void = { _ in },
        onUpdate: (String, TextAnswerPhase) throws -> Void
    ) async throws -> TextAnswerOutput {
        let started = Date()
        var raw = ""
        var metrics = TextAnswerMetrics()
        var lastPublication = Date.distantPast
        var publishedBytes = 0
        var ggufSource: String?
        var ggufUsesGemmaTools = false
        var ggufUsesHarmonyTools = false
        var normalizedSourceBytes = -1
        var startsInsideReasoning = false
        func normalizeGGUF() throws {
            guard let source = ggufSource, source.utf8.count != normalizedSourceBytes else { return }
            #if DEBUG
            normalizationObserver?()
            #endif
            raw = ggufUsesGemmaTools
                ? GemmaToolProtocol.displayText(source, thinkingEnabled: settings.thinking)
                : GGUFOutputNormalizer.displayText(from: source, thinkingEnabled: settings.thinking, harmony: ggufUsesHarmonyTools)
            guard raw.utf8.count <= ChatContentPolicy.maxAssistantOutputBytes else {
                throw ChatContentLimitError.assistantOutputTooLarge(ChatContentPolicy.maxAssistantOutputBytes)
            }
            normalizedSourceBytes = source.utf8.count
        }
        func publish(force: Bool = false) throws {
            let sourceBytes = ggufSource?.utf8.count ?? raw.utf8.count
            guard force || (publishedBytes == 0 && sourceBytes > 0) || Date().timeIntervalSince(lastPublication) >= 1
                    || sourceBytes - publishedBytes >= StreamPresentationPolicy.maximumBufferedBytes else { return }
            try normalizeGGUF()
            let parsed = ThinkingParser.parse(raw)
            try onUpdate(raw, raw.isEmpty ? .reading : parsed.isThinkingFinished ? .answering : .reasoning)
            lastPublication = .now
            publishedBytes = sourceBytes
        }
        func append(_ chunk: String) throws {
            guard !chunk.isEmpty else { return }
            let presented = MLXAgentThinkingPresentationPolicy.presentedChunk(chunk, messageIsEmpty: raw.isEmpty,
                presentationThinkingEnabled: startsInsideReasoning, preOpensThinking: startsInsideReasoning)
            guard raw.utf8.count + presented.utf8.count <= ChatContentPolicy.maxAssistantOutputBytes else {
                throw ChatContentLimitError.assistantOutputTooLarge(ChatContentPolicy.maxAssistantOutputBytes)
            }
            raw += presented
            try publish()
        }
        var parameters = GenerationPolicy.parameters(for: settings.generation)
        let rows = (system.isEmpty ? [] : [TextAnswerMessage(role: "system", content: system)]) + messages
        try publish(force: true)
        do {
            let count: Int?
            if engine.isExternalMLXLoaded {
                count = try await engine.externalPromptTokenCount(messages: rows.map { ["role": $0.role, "content": $0.content] },
                    thinkingEnabled: settings.thinking, reasoningStrength: settings.strength)
            } else if engine.isGGUFLoaded {
                count = try await engine.preflightGGUFContext(messages: rows.map(\.gguf),
                    maximumOutputTokens: 1, reasoningStrength: settings.strength)
            } else {
                count = try await engine.preflightTextContext(messages: rows.map(\.mlx), tools: nil,
                    thinkingEnabled: settings.thinking, reasoningStrength: settings.strength)
            }
            metrics.promptTokens = count
            try onMetrics(metrics)
            if let count, let contextLimit = engine.effectiveContextTokens {
                let remaining = contextLimit - count
                let requested = settings.generation.maxTokens
                let output = requested > 0 ? min(requested, remaining) : remaining
                guard remaining > 0 else {
                    throw ChatContentLimitError.contextWindowExceeded(requiredTokens: count + max(1, output), limit: contextLimit)
                }
                parameters.maxTokens = output
                metrics.promptTokens = count
            } else if settings.generation.maxTokens <= 0 {
                // Tokenizer-free test producers have no context receipt.
                parameters.maxTokens = nil
            }
            try Task.checkCancellation()
            if engine.isGGUFLoaded {
                ggufSource = ""
                ggufUsesGemmaTools = engine.usesNativeGemmaTools
                ggufUsesHarmonyTools = engine.usesNativeHarmonyTools
                let stream = try engine.ggufStream(messages: rows.map(\.gguf),
                    temperature: Double(parameters.temperature), topP: Double(parameters.topP), topK: parameters.topK,
                    sampling: parameters, maximumOutputTokens: parameters.maxTokens ?? engine.effectiveContextTokens ?? Int.max,
                    reasoningStrength: settings.strength, chatIdentity: chat,
                    reasoningBudget: engine.chatReasoningBudget(thinkingEnabled: settings.thinking,
                        reasoningStrength: settings.strength))
                for try await event in stream {
                    try Task.checkCancellation()
                    switch event {
                    case .chunk(let chunk):
                        guard (ggufSource?.utf8.count ?? 0) + chunk.utf8.count <= ChatContentPolicy.maxAssistantOutputBytes else {
                            throw ChatContentLimitError.assistantOutputTooLarge(ChatContentPolicy.maxAssistantOutputBytes)
                        }
                        ggufSource? += chunk
                        try publish()
                    case .progress: break
                    case .info(let info):
                        metrics.promptTokens = info.promptTokenCount
                        metrics.generatedTokens = info.generationTokenCount
                        metrics.prefillSeconds = info.prefillSeconds
                        metrics.decodeSeconds = info.tokensPerSecond > 0 ? Double(info.generationTokenCount) / info.tokensPerSecond : nil
                        metrics.endedByLength = info.stopReason == .length
                        metrics.endedInsideReasoning = info.endedInsideReasoning
                        try onMetrics(metrics)
                    }
                }
            } else {
                let stream: AsyncThrowingStream<Generation, Error>
                if engine.isExternalMLXLoaded {
                    (_, stream) = try await engine.externalChatStream(messages: rows.map { ["role": $0.role, "content": $0.content] },
                        parameters: parameters, thinkingEnabled: settings.thinking, reasoningStrength: settings.strength, chat: chat)
                } else if engine.usesManagedTextGeneration {
                    stream = try await engine.managedTextPassStream(chat: chat, system: system, messages: messages.map(\.mlx),
                        parameters: parameters, thinkingEnabled: settings.thinking, reasoningStrength: settings.strength)
                } else {
                    stream = try await engine.fullHistoryChatPassStream(system: system, messages: messages.map(\.mlx),
                        parameters: parameters, thinkingEnabled: settings.thinking, reasoningStrength: settings.strength)
                }
                startsInsideReasoning = engine.isExternalMLXLoaded
                    ? settings.thinking && engine.loadedModel?.preOpensThinking == true
                    : engine.currentMLXPassStartsInsideReasoning
                // These producers already route their protocol channels. The
                // actual rendered native prefix supplies implicit thought state.
                var normalizer = MLXOutputNormalizer.ChatStream(harmony: false, producer: .engineNormalized)
                for try await event in stream {
                    try Task.checkCancellation()
                    switch event {
                    case .chunk(let chunk): try append(normalizer.consume(chunk))
                    case .info(let info):
                        metrics.promptTokens = info.promptTokenCount
                        metrics.generatedTokens = info.generationTokenCount
                        metrics.prefillSeconds = info.promptTime
                        metrics.decodeSeconds = info.generateTime
                        metrics.endedByLength = info.stopReason == .length
                        metrics.endedByCancellation = info.stopReason == .cancelled
                        // External workers finalize their own optional measurements.
                        if !engine.isExternalMLXLoaded { engine.inspectMLXCompletion(info) }
                        try onMetrics(metrics)
                    case .toolCall: throw TextAnswerError.toolCall
                    }
                }
                try append(normalizer.finish())
            }
            if metrics.endedByCancellation && !retainsProducerCancellation { throw CancellationError() }
            await engine.finishAgentPass(cancel: metrics.endedByCancellation)
            try Task.checkCancellation()
            try normalizeGGUF()
            metrics.endedInsideReasoning = metrics.endedInsideReasoning || !ThinkingParser.parse(raw).isThinkingFinished
            metrics.wallSeconds = Date().timeIntervalSince(started)
            try publish(force: true)
            return TextAnswerOutput(raw: raw, metrics: metrics)
        } catch {
            await engine.finishAgentPass(cancel: true)
            try publish(force: true)
            if retainsProducerCancellation, error is CancellationError, !Task.isCancelled {
                metrics.endedByCancellation = true
                metrics.endedInsideReasoning = !ThinkingParser.parse(raw).isThinkingFinished
                metrics.wallSeconds = Date().timeIntervalSince(started)
                return TextAnswerOutput(raw: raw, metrics: metrics)
            }
            throw error
        }
    }
}

struct CouncilFlowState: Codable, Hashable, Sendable {
    enum Role: String, Codable, Hashable, CaseIterable, Sendable {
        case expert, critic, chair
        var title: String {
            switch self {
            case .expert: String(localized: "Expert")
            case .critic: String(localized: "Critic")
            case .chair: String(localized: "Chair")
            }
        }
    }
    enum Status: String, Codable, Hashable, Sendable { case waiting, running, completed, interrupted, failed }
    struct Stage: Codable, Hashable, Identifiable, Sendable {
        var id: Role
        var status: Status = .waiting
        var phase: TextAnswerPhase = .reading
        var model: String
        var attempt: UUID?
        var startedAt: Date?
        var endedAt: Date?
        var activeSeconds: Double = 0
        var raw = ""
        var error: String?
        var passes: [TextAnswerMetrics] = []
        var outputs: [String] = []
        var interruptedOutputs: [String] = []
        func requireFits(_ additional: String) throws {
            let bytes = (outputs + interruptedOutputs).reduce(0) { $0 + $1.utf8.count } + additional.utf8.count
            guard bytes <= ChatContentPolicy.maxAssistantOutputBytes else {
                throw ChatContentLimitError.assistantOutputTooLarge(ChatContentPolicy.maxAssistantOutputBytes)
            }
        }
        static func continuationText(_ raw: String) -> String {
            let parsed = ThinkingParser.parse(raw)
            // Length-cut thought remains evidence, never a verbatim next-pass
            // instruction. A completed answer can safely continue as text.
            return parsed.isThinkingFinished ? parsed.answer : ""
        }
        static func merged(_ outputs: [String]) -> String {
            let parts = outputs.map(ThinkingParser.parse)
            let reasoning = parts.compactMap(\.thinking).filter { !$0.isEmpty }.joined(separator: "\n\n")
            let answers = parts.map(\.answer).filter { !$0.isEmpty }.joined(separator: "\n\n")
            return (reasoning.isEmpty ? "" : "<think>" + reasoning + "</think>\n") + answers
        }
        var reasoning: String { ThinkingParser.parse(raw).thinking ?? "" }
        var answer: String { ThinkingParser.parse(raw).answer.trimmingCharacters(in: .whitespacesAndNewlines) }
    }
    let version: Int
    let question: String
    let settings: TextAnswerSettings
    let configuration: CouncilConfiguration
    var stages: [Stage]
    init(question: String, settings: TextAnswerSettings, configuration: CouncilConfiguration, model: String) {
        version = 1
        self.question = question
        self.settings = settings
        self.configuration = configuration
        stages = Role.allCases.map { Stage(id: $0, model: model) }
    }
    var isValid: Bool {
        version == 1 && !question.isEmpty && question.utf8.count <= ChatContentPolicy.maxUserPromptBytes
            && stages.map(\.id) == Role.allCases
            && stages.allSatisfy { stage in
                guard stage.outputs.count == stage.passes.count else { return false }
                guard stage.status == .completed else { return true }
                guard let output = stage.outputs.last, let metrics = stage.passes.last else { return false }
                return stage.raw == Stage.merged(stage.outputs) && TextAnswerOutput(raw: output, metrics: metrics).complete
            }
            && stages.enumerated().allSatisfy { index, stage in
                stage.status != .completed || stages.prefix(index).allSatisfy { $0.status == .completed }
            }
    }
    var chairAnswer: String? { isValid ? stages.last.flatMap { $0.status == .completed ? $0.answer : nil } : nil }
    func persona(_ role: Role) -> PersonaPreset {
        switch role { case .expert: configuration.expert; case .critic: configuration.critic; case .chair: configuration.chair }
    }
    func prompt(_ role: Role) -> String {
        let questionBlock = "Council question:\n\(question)"
        switch role {
        case .expert: return questionBlock + "\n\nDevelop an independent recommendation for the chair."
        case .critic: return questionBlock + "\n\nExpert candidate:\n\(stages[0].answer)\n\nAudit the candidate for mistakes, unsupported assumptions, and missing requirements."
        case .chair: return questionBlock + "\n\nExpert candidate:\n\(stages[0].answer)\n\nCritic review:\n\(stages[1].answer)\n\nSynthesize the final recommendation for the user. Resolve disagreements, follow the requested format, and do not invent evidence."
        }
    }
}

struct CouncilNoAnswerError: LocalizedError {
    let role: CouncilFlowState.Role
    var errorDescription: String? {
        String(localized: "\(role.title) returned no answer. Resume to try again.")
    }
}
