import Foundation
import MLXLLM
import MLXLMCommon
import MLXVLM

enum ModelKind: String, Codable, Hashable, Sendable {
    case llm
    case vlm

    var label: String {
        switch self {
        case .llm: return "Text"
        case .vlm: return "Text + Vision"
        }
    }
}

/// `declared` means only positive evidence in metadata, not a guarantee of
/// compatibility with the current MLX runtime.
enum ModelCapabilityState: String, Codable, Hashable, Sendable {
    case declared
    case unavailable
    case unknown
}

struct ModelSamplingRecommendations: Codable, Hashable, Sendable {
    let temperature: Double?
    let topP: Double?
    let topK: Int?
    let minimumOutputTokens: Int?
    let presencePenalty: Double?

    init(
        temperature: Double? = nil,
        topP: Double? = nil,
        topK: Int? = nil,
        minimumOutputTokens: Int? = nil,
        presencePenalty: Double? = nil
    ) {
        self.temperature = temperature
        self.topP = topP
        self.topK = topK
        self.minimumOutputTokens = minimumOutputTokens
        self.presencePenalty = presencePenalty
    }

    /// Qwen3.5-family packages that ship no generation_config. Every local
    /// family package that does ship one asks for top-p 0.95 and top-k 20;
    /// Agents-A1-4B's card adds temperature 0.85 and presence penalty 1.1.
    /// Without them A1 looped "Wait, I need to check…" in its reasoning for
    /// five minutes; with them it read the project and answered.
    static let qwen35Family = ModelSamplingRecommendations(
        temperature: 0.85, topP: 0.95, topK: 20, presencePenalty: 1.1)

    static func familyDefault(architecture: String?) -> ModelSamplingRecommendations? {
        guard let architecture = architecture?.lowercased() else { return nil }
        return ["qwen3_5", "qwen3_5_moe", "qwen3_5_text", "prism_hadamard_qwen35"]
            .contains(architecture) ? qwen35Family : nil
    }
}

struct ModelCapabilities: Codable, Hashable, Sendable {
    let contextWindow: Int?
    let visionInput: ModelCapabilityState
    /// Positive package metadata plus an app-supported local preprocessing
    /// route show that the model can consume sampled video frames.
    let videoInput: ModelCapabilityState
    /// Positive projector metadata shows native audio input support. This is
    /// deliberately separate from speech transcription performed by the app.
    let audioInput: ModelCapabilityState
    let toolCalling: ModelCapabilityState
    let thinkingControl: ModelCapabilityState
    /// The chat template accepts a model-specific reasoning-effort value in
    /// addition to the basic thinking on/off flag.
    let reasoningEffortControl: ModelCapabilityState
    /// Exact levels accepted by the detected template. An empty array means
    /// the package did not declare enough information to constrain the UI.
    let reasoningStrengths: [ReasoningStrength]
    /// The chat template explicitly carries prior reasoning content into later
    /// turns (for example through Qwen's `preserve_thinking` switch, enabled
    /// on Agent renders to keep the prompt prefix stable across notices).
    let thinkingHistory: ModelCapabilityState
    /// Model-card/runtime recommendations derived from a positively identified
    /// architecture. These are offered to the user and never silently replace
    /// existing per-chat choices.
    let recommendedSampling: ModelSamplingRecommendations?
    /// The template declares MiniCPM's `<function name=…>` call dialect, which
    /// the app parses itself. Nil for every other package, so existing encoded
    /// capabilities are unchanged.
    let functionXMLToolCalls: Bool?

    init(
        contextWindow: Int? = nil,
        visionInput: ModelCapabilityState = .unknown,
        videoInput: ModelCapabilityState = .unknown,
        audioInput: ModelCapabilityState = .unknown,
        toolCalling: ModelCapabilityState = .unknown,
        thinkingControl: ModelCapabilityState = .unknown,
        reasoningEffortControl: ModelCapabilityState = .unknown,
        reasoningStrengths: [ReasoningStrength] = [],
        thinkingHistory: ModelCapabilityState = .unknown,
        recommendedSampling: ModelSamplingRecommendations? = nil,
        functionXMLToolCalls: Bool? = nil
    ) {
        self.contextWindow = contextWindow
        self.visionInput = visionInput
        self.videoInput = videoInput
        self.audioInput = audioInput
        self.toolCalling = toolCalling
        self.thinkingControl = thinkingControl
        self.reasoningEffortControl = reasoningEffortControl
        self.reasoningStrengths = reasoningStrengths
        self.thinkingHistory = thinkingHistory
        self.recommendedSampling = recommendedSampling
        self.functionXMLToolCalls = functionXMLToolCalls
    }

    static let unknown = ModelCapabilities()
}

/// One fail-closed capability decision shared by the selected-model composer
/// and the loaded-model controller boundary. A model may enter a tool run only
/// when package inspection positively declared every capability that run will
/// expose; `unknown` is not treated as implicit support.
enum ModelCapabilityAdmissionPolicy {
    enum Failure: Equatable, Sendable {
        case computerRequiresTools
        case computerRequiresToolsAndVision
        case toolCallingRequired
        case imageInputRequired
        case videoInputRequired
    }

    static func failure(
        capabilities: ModelCapabilities,
        requiresTools: Bool,
        requiresComputer: Bool = false,
        computerRequiresVision: Bool = false,
        hasImages: Bool,
        hasVideos: Bool
    ) -> Failure? {
        if requiresComputer, capabilities.toolCalling != .declared {
            return .computerRequiresTools
        }
        if requiresComputer, computerRequiresVision,
           capabilities.visionInput != .declared {
            return .computerRequiresToolsAndVision
        }
        if requiresTools, capabilities.toolCalling != .declared {
            return .toolCallingRequired
        }
        if hasImages, capabilities.visionInput != .declared {
            return .imageInputRequired
        }
        if hasVideos, capabilities.videoInput != .declared {
            return .videoInputRequired
        }
        return nil
    }
}

/// Which in-process runtime is hosting the loaded model.
enum ModelRuntimeFormat: String, Codable, Hashable, Sendable {
    case mlx
    case gguf
}

/// The single place that answers "what can the runtime hosting *this* model
/// actually do?".
///
/// The two runtimes are not interchangeable: the MLX path owns a tokenizer and
/// can preflight an exact prompt, and only its Safetensors LLM packages have a
/// persistable prompt cache, while the GGUF path renders prompts through
/// `llama_chat_apply_template` and has neither. Those differences used to be
/// re-derived at each call site as `engine.isGGUFLoaded == false` plus whatever
/// extra conditions that site happened to remember, which is why the same rule
/// was spelled differently in different places and why every new capability had
/// to be taught the difference again.
///
/// Naming each difference once, as a question about capability rather than
/// about format, is what lets a third runtime be added later without revisiting
/// every consumer — and it makes the rules testable as plain values, with no
/// loaded model required.
struct ModelRuntimeProvider: Equatable, Sendable {
    let format: ModelRuntimeFormat
    let packageFormat: ModelPackageFormat
    let kind: ModelKind
    let capabilities: ModelCapabilities
    /// The GGUF prompt family, when the GGUF runtime is hosting the model.
    /// `nil` on the MLX path, which has no equivalent concept.
    let promptFamily: GGUFPromptFamily?
    let externalMLX: Bool
    let externalBindingDigest: String?

    init(
        format: ModelRuntimeFormat,
        packageFormat: ModelPackageFormat,
        kind: ModelKind,
        capabilities: ModelCapabilities,
        promptFamily: GGUFPromptFamily? = nil,
        externalMLX: Bool = false,
        externalBindingDigest: String? = nil
    ) {
        self.format = format
        self.packageFormat = packageFormat
        self.kind = kind
        self.capabilities = capabilities
        self.promptFamily = promptFamily
        self.externalMLX = externalMLX
        self.externalBindingDigest = externalBindingDigest
    }

    /// An exact, tokenizer-backed count of the prompt about to be generated.
    /// The GGUF runtime owns a separate tokenizer and context and cannot
    /// answer for the MLX prefill ceiling, so callers that size a request
    /// against that ceiling must skip it rather than guess.
    var supportsExactPrefillPreflight: Bool {
        format == .mlx && !externalMLX
    }

    /// Whether the runtime passes `reasoning_effort` to the template.
    var supportsTemplateReasoningEffort: Bool {
        (format == .mlx || promptFamily == .inkling || promptFamily == .qwen4)
            && capabilities.reasoningEffortControl == .declared
    }

    /// External workers keep their current route; native effort controls take
    /// precedence over the Agent's soft token budget.
    var usesAgentReasoningBudget: Bool {
        guard !externalMLX, capabilities.thinkingControl == .declared else { return false }
        switch format {
        case .mlx: return !supportsTemplateReasoningEffort
        case .gguf: return promptFamily != .onyxATEM && promptFamily != .qwen4
        }
    }

    var selectableAgentReasoningStrengths: [ReasoningStrength] {
        guard usesAgentReasoningBudget else { return selectableReasoningStrengths }
        return ReasoningStrength.allCases.filter {
            $0 != .none || templateDeclaresThinkingSwitch || selectableReasoningStrengths.contains(.none)
        }
    }

    /// Whether the chat template has its own `enable_thinking` switch, which
    /// is then the only value known to turn its reasoning off safely.
    var templateDeclaresThinkingSwitch: Bool {
        capabilities.thinkingControl == .declared
    }

    /// Whether the active prompt route can express the user's reasoning level.
    var supportsReasoningStrengthSelection: Bool {
        supportsTemplateReasoningEffort || format == .gguf && promptFamily == .onyxATEM
    }

    /// The reasoning vocabulary this model's own metadata enumerates. See
    /// `ThinkingModePolicy.templateReasoningEffort(for:declared:)`.
    var declaredReasoningStrengths: [ReasoningStrength] {
        // Older saved capabilities may already contain a duplicate Off. Keep
        // the declared order while giving every picker one row per identity.
        var seen = Set<ReasoningStrength>()
        return capabilities.reasoningStrengths.filter { seen.insert($0).inserted }
    }

    /// The levels worth putting in front of the user.
    ///
    /// Both reasoning surfaces used to fall back to every representable level
    /// whenever the model declared none, which offers a four-position control
    /// where the choice reaches nothing — the user picks `Extra High` and the
    /// runtime sends no effort at all. Prefer what the model declares; failing
    /// that, offer a choice only where one is genuinely known to exist.
    var selectableReasoningStrengths: [ReasoningStrength] {
        let declared = declaredReasoningStrengths
        if !declared.isEmpty { return declared }
        // The Onyx/Muse family always reasons and rejects `none`, so a level
        // still means something there even without declared metadata. The exact
        // vocabulary this family accepts is not published in its GGUF metadata;
        // until a real run confirms it, offer the full reasoning scale minus
        // the value the family is known to reject.
        if promptFamily == .onyxATEM {
            // Minimal is offered only to a model that declares it.
            return ReasoningStrength.allCases.filter { $0 != .none && $0 != .minimal }
        }
        return []
    }

    var recommendedSampling: ModelSamplingRecommendations? {
        capabilities.recommendedSampling
    }

    var contextWindow: Int? {
        capabilities.contextWindow
    }
}

/// Presentation-independent state for the context-window meter. Keeping the
/// thresholds and formatting outside SwiftUI makes the toolbar behaviour
/// deterministic and directly testable.
enum ContextMeterSeverity: Equatable, Sendable {
    case normal
    case warning
    case critical
    case unavailable
}

enum ContextMeterSessionSource: Equatable, Sendable {
    /// The live MLX `ChatSession` retains its KV cache, so a later completion
    /// extends the count already shown in the toolbar.
    case persistentPromptCache
    /// GGUF and agent runs rebuild a bounded complete history before each run;
    /// their next completion must replace, not add to, the old count.
    case rebuiltFullHistory
}

/// Exact tokenizer preflight results are compared with the declared model
/// window before a document-bearing run creates a session or starts streaming.
/// The arithmetic lives here so malformed persisted values cannot overflow a
/// context check into an accidental allow.
enum ContextBudgetDecision: Equatable, Sendable {
    case unavailable
    case fits(requiredTokens: Int, limit: Int)
    case exceeds(requiredTokens: Int, limit: Int)
}

enum ContextBudgetPolicy {
    static func decision(
        promptTokens: Int,
        reservedOutputTokens: Int,
        contextLimit: Int?
    ) -> ContextBudgetDecision {
        guard let contextLimit, contextLimit > 0 else { return .unavailable }
        let safePromptTokens = max(0, promptTokens)
        let safeReservedOutputTokens = max(0, reservedOutputTokens)
        let (requiredTokens, overflow) = safePromptTokens.addingReportingOverflow(
            safeReservedOutputTokens
        )
        // The mathematical sum is larger than any representable context
        // length, so a saturated value must fail closed rather than become an
        // accidental exact fit at `Int.max`.
        if overflow {
            return .exceeds(requiredTokens: Int.max, limit: contextLimit)
        }
        let required = requiredTokens
        return required <= contextLimit
            ? .fits(requiredTokens: required, limit: contextLimit)
            : .exceeds(requiredTokens: required, limit: contextLimit)
    }
}

/// The measured prompt cost of one completed model pass, for any backend.
/// The engine publishes it only after the matching pass ended with its final
/// completion info and its producer joined; a failed, cancelled or interrupted
/// pass publishes nothing, and each new pass clears the previous sample.
/// A value the backend did not measure stays nil and is never reported as
/// zero; no checkpoint decision is inferred from low reuse. This is separate
/// from ContextInspection, which stays diagnostic only.
struct ModelPassPromptCost: Codable, Hashable, Sendable {
    enum Backend: String, Codable, Hashable, Sendable {
        case mlx
        case externalMLX
        case gguf
    }

    /// The native MLX exact-prefix checkpoint decision this pass actually made.
    /// Other backends do not measure one and report nil.
    enum Checkpoint: String, Codable, Hashable, Sendable {
        /// The live cache can rewind; no snapshot is needed.
        case notNeeded
        /// Nothing was evaluated past the reused prefix or retained snapshot.
        case unchanged
        /// A snapshot at `checkpointTokens` replaced any older one.
        case advanced
        /// Admission refused the snapshot; an older one, if any, is kept.
        case refused
        /// The live cache was not aligned at the boundary; nothing was taken.
        case unaligned
    }

    /// Unique per engine pass; a consumer takes each sample once by this.
    let passID: UUID
    /// Increases with every pass the engine starts, across all backends.
    let generation: UInt64
    let backend: Backend
    let promptTokens: Int?
    /// Prompt tokens served from a retained cache or checkpoint.
    let cachedTokens: Int?
    /// Prompt tokens this pass evaluated.
    let evaluatedTokens: Int?
    /// Prefill of this pass only; an external action selection is excluded.
    let prefillSeconds: Double?
    /// Whether the backend could reuse a prompt prefix for this pass.
    let prefixReuseSupported: Bool?
    let checkpoint: Checkpoint?
    /// Tokens held by the snapshot retained after this pass.
    let checkpointTokens: Int?
    /// Exact token prefix shared by the submitted and no-generation renders.
    let stablePrefixTokens: Int?
    /// The last admission decision's logical snapshot size and its limit.
    let checkpointRequestedBytes: Int?
    let checkpointAdmissionBytes: Int?

    init(
        passID: UUID,
        generation: UInt64,
        backend: Backend,
        promptTokens: Int? = nil,
        cachedTokens: Int? = nil,
        evaluatedTokens: Int? = nil,
        prefillSeconds: Double? = nil,
        prefixReuseSupported: Bool? = nil,
        checkpoint: Checkpoint? = nil,
        checkpointTokens: Int? = nil,
        stablePrefixTokens: Int? = nil,
        checkpointRequestedBytes: Int? = nil,
        checkpointAdmissionBytes: Int? = nil
    ) {
        self.passID = passID
        self.generation = generation
        self.backend = backend
        self.promptTokens = promptTokens
        self.cachedTokens = cachedTokens
        self.evaluatedTokens = evaluatedTokens
        self.prefillSeconds = prefillSeconds.flatMap { $0.isFinite && $0 >= 0 ? $0 : nil }
        self.prefixReuseSupported = prefixReuseSupported
        self.checkpoint = checkpoint
        self.checkpointTokens = checkpointTokens
        self.stablePrefixTokens = stablePrefixTokens
        self.checkpointRequestedBytes = checkpointRequestedBytes
        self.checkpointAdmissionBytes = checkpointAdmissionBytes
    }
}

/// Qwen 3.5/3.6 and packed Bonsai prompts use the windowed prefill path added upstream
/// in mlx-swift-lm commit 65be34c. A 2K query window keeps the transient
/// attention shape bounded while the full prompt is accumulated into KV state.
/// GGUF owns its own 2K/512 logical/physical llama.cpp batch plan.
enum MLXPromptSafetyPolicy {
    static let qwen35IncrementalPrefillStepTokens = 2_048

    /// Qwen4 MoE attends with head dimension 256. With the pinned MLX, M5 GPUs
    /// fail to build that attention kernel for 1,024 or more queries at once.
    static let qwen4MaximumPrefillStepTokens = 512

    static func incrementalPrefillStepTokens(
        architecture: String?,
        isGGUF: Bool
    ) -> Int? {
        guard !isGGUF, let architecture = architecture?.lowercased() else { return nil }
        if ["qwen3_5", "prism_hadamard_qwen35"].contains(architecture) {
            return qwen35IncrementalPrefillStepTokens
        }
        return architecture == "qwen4_moe" ? qwen4MaximumPrefillStepTokens : nil
    }

    /// Qwen4's sparse attention runs its decode and prefill kernels only on a
    /// plain floating-point cache. On a quantized cache it falls back to dense
    /// attention over every cached key, so decode and prefill slow down as the
    /// context grows. Its KV cache is never quantized: not by the KV setting,
    /// not by Agent memory recovery, not by a run's saved adaptation.
    static let unquantizedKVCacheArchitectures: Set<String> = ["qwen4_moe", "qwen4_moe_text", "qwen4_exp"]

    static func keepsUnquantizedKVCache(architecture: String?) -> Bool {
        architecture.map { unquantizedKVCacheArchitectures.contains($0.lowercased()) } ?? false
    }

    /// Qwen4 MoE's sparse-attention indexer needs every past key, so it
    /// refuses a bounded (rolling window) cache; it runs with the full cache.
    static func runtimeParameters(
        _ parameters: GenerateParameters, architecture: String?, isGGUF: Bool
    ) -> GenerateParameters {
        var resolved = parameters
        if let step = incrementalPrefillStepTokens(architecture: architecture, isGGUF: isGGUF) {
            resolved.prefillStepSize = step
        }
        if !isGGUF, architecture?.lowercased() == "qwen4_moe" { resolved.maxKVSize = nil }
        if !isGGUF, keepsUnquantizedKVCache(architecture: architecture) {
            resolved.kvBits = nil
            resolved.kvScheme = nil
        }
        return resolved
    }

    /// Memory admission may grant a whole prompt remainder; one forward still
    /// takes no more than the step the architecture requires.
    static func iteratorPrefillStepTokens(admitted: Int, configured: Int?) -> Int {
        min(admitted, configured ?? admitted)
    }

    /// Windowed prefill removes the old empirically conservative 8K
    /// single-allocation ceiling. Context enforcement now belongs to the
    /// model's advertised window plus explicit generation/tool reserves.
    static func maximumPrefillTokens(
        architecture: String?,
        modelKind: ModelKind?,
        isGGUF: Bool
    ) -> Int? {
        nil
    }
}

enum ContextCompactionPolicy {
    static let maximumWorkingTokens = 64 * 1_024
    static let defaultTriggerRatio = 0.85
    /// Agent runs reserve more headroom than ordinary chat because one tool
    /// observation can add thousands of tokens before the next exact preflight.
    static let proactiveAgentTriggerRatio = 0.50
    static let minimumSourceMessages = 4

    static func triggerTokenLimit(
        contextLimit: Int?,
        triggerRatio: Double,
        reservedOutputTokens: Int
    ) -> Int? {
        guard let contextLimit, contextLimit > 0 else { return nil }
        let ratio = triggerRatio.isFinite
            ? min(max(triggerRatio, 0.50), 0.98)
            : defaultTriggerRatio
        let ratioLimit = Int((Double(contextLimit) * ratio).rounded(.down))
        let reserve = min(max(0, reservedOutputTokens), contextLimit)
        return max(1, min(maximumWorkingTokens, ratioLimit, contextLimit - reserve))
    }

    static func shouldCompact(
        usedTokens: Int,
        contextLimit: Int?,
        triggerRatio: Double,
        reservedOutputTokens: Int,
        sourceMessageCount: Int
    ) -> Bool {
        guard sourceMessageCount >= minimumSourceMessages,
              let trigger = triggerTokenLimit(
                contextLimit: contextLimit,
                triggerRatio: triggerRatio,
                reservedOutputTokens: reservedOutputTokens
              )
        else { return false }
        return max(0, usedTokens) >= trigger
    }

    static func shouldProactivelyCompactAgent(
        projectedPromptTokens: Int,
        contextLimit: Int?,
        reservedOutputTokens: Int,
        sourceMessageCount: Int
    ) -> Bool {
        shouldCompact(
            usedTokens: projectedPromptTokens,
            contextLimit: contextLimit,
            triggerRatio: proactiveAgentTriggerRatio,
            reservedOutputTokens: reservedOutputTokens,
            sourceMessageCount: sourceMessageCount
        )
    }

    static func shouldReduceAgentTranscript(
        projectedPromptTokens: Int,
        contextLimit: Int?,
        reservedOutputTokens: Int,
        safePrefillLimit: Int?
    ) -> Bool {
        if let safePrefillLimit,
           safePrefillLimit > 0,
           max(0, projectedPromptTokens) > safePrefillLimit {
            return true
        }
        guard let trigger = triggerTokenLimit(
            contextLimit: contextLimit,
            triggerRatio: proactiveAgentTriggerRatio,
            reservedOutputTokens: reservedOutputTokens
        ) else { return false }
        return max(0, projectedPromptTokens) >= trigger
    }
}

/// The prompt must fit the model/backend ceiling after reserving the next tool
/// observation and generation. The former 8% calibration margin was layered
/// on top of an already conservative 8K crash guard; windowed prefill removes
/// that guard, so retaining the extra margin would double-count headroom.
struct AgentContextBudget: Codable, Hashable, Sendable {
    static let defaultExpectedToolOutputTokens = 0

    let modelMaximumTokens: Int?
    let backendSafePrefillTokens: Int?
    let effectivePromptTokens: Int?
    let generationReserveTokens: Int
    let expectedToolOutputTokens: Int
    let safetyMarginTokens: Int

    static func calibrated(
        modelMaximumTokens: Int?,
        backendSafePrefillTokens: Int?,
        generationReserveTokens: Int,
        expectedToolOutputTokens: Int = defaultExpectedToolOutputTokens
    ) -> Self {
        let modelMaximum = modelMaximumTokens.flatMap { $0 > 0 ? $0 : nil }
        let backendMaximum = backendSafePrefillTokens.flatMap { $0 > 0 ? $0 : nil }
        let generationReserve = 1
        let expectedToolOutput = 0
        let modelPromptCeiling = modelMaximum.map {
            max(1, $0 - min(generationReserve, max(0, $0 - 1)))
        }
        let promptCeiling = [modelPromptCeiling, backendMaximum]
            .compactMap { $0 }
            .min()
        let effective = promptCeiling.map {
            max(1, $0 - min(expectedToolOutput, max(0, $0 - 1)))
        }
        return Self(
            modelMaximumTokens: modelMaximum,
            backendSafePrefillTokens: backendMaximum,
            effectivePromptTokens: effective,
            generationReserveTokens: generationReserve,
            expectedToolOutputTokens: expectedToolOutput,
            safetyMarginTokens: 0
        )
    }

    func requiresCompaction(currentPromptTokens: Int) -> Bool {
        guard let effectivePromptTokens else { return false }
        return max(0, currentPromptTokens) > effectivePromptTokens
    }
}

struct AgentSubmissionBudgetError: LocalizedError, Equatable {
    let promptTokens: Int
    let budget: AgentContextBudget

    var errorDescription: String? {
        let context = budget.modelMaximumTokens ?? 0
        let available = budget.effectivePromptTokens ?? 0
        let output = budget.generationReserveTokens
        let tools = budget.expectedToolOutputTokens
        return String(localized: "Task input needs at least \(promptTokens) tokens; this mode has \(available) available (context \(context), answer reserve \(output), tool reserve \(tools)). Shorten the input, reduce the answer limit, or choose a larger GGUF context in Settings and reload if memory permits. Your draft is saved.")
    }
}

enum AgentSubmissionBudgetPolicy {
    static func validate(promptTokens: Int, budget: AgentContextBudget) throws {
        if budget.requiresCompaction(currentPromptTokens: promptTokens) {
            throw AgentSubmissionBudgetError(promptTokens: promptTokens, budget: budget)
        }
    }
}

/// Fit the automatic answer reserve to the immutable, exactly tokenized task.
/// History may be compacted; the system instructions, full tool catalog and
/// user task cannot. Explicit answer/context choices remain authoritative.
enum GGUFAgentOutputBudgetPolicy {
    static func resolve(requestedOutputTokens: Int, immutablePromptTokens: Int,
                        contextTokens: Int?) throws -> AgentContextBudget {
        let budget = AgentContextBudget.calibrated(modelMaximumTokens: contextTokens,
            backendSafePrefillTokens: nil, generationReserveTokens: 1)
        try AgentSubmissionBudgetPolicy.validate(promptTokens: immutablePromptTokens, budget: budget)
        return budget
    }
}

struct ContextMeterPresentation: Equatable, Sendable {
    static let warningThreshold = 0.60
    static let criticalThreshold = 0.85

    let usedTokens: Int
    let contextLimit: Int?
    /// A Chat with thinking: the meter counts each finished reply without its thought.
    var leavesOutEarlierReasoning = false

    init(usedTokens: Int, contextLimit: Int?, leavesOutEarlierReasoning: Bool = false) {
        self.usedTokens = max(0, usedTokens)
        self.leavesOutEarlierReasoning = leavesOutEarlierReasoning
        if let contextLimit, contextLimit > 0 {
            self.contextLimit = contextLimit
        } else {
            self.contextLimit = nil
        }
    }

    /// The visual share is intentionally bounded, while `severity` still
    /// exposes an over-limit context as critical.
    var progress: Double? {
        guard let contextLimit else { return nil }
        return min(1, Double(usedTokens) / Double(contextLimit))
    }

    var severity: ContextMeterSeverity {
        guard let contextLimit else { return .unavailable }
        let ratio = Double(usedTokens) / Double(contextLimit)
        if ratio > Self.criticalThreshold { return .critical }
        if ratio > Self.warningThreshold { return .warning }
        return .normal
    }

    var label: String {
        "\(Self.compact(usedTokens)) / \(contextLimit.map(Self.compact) ?? "—")"
    }

    /// The composer shows the model's window from the start and the used part
    /// once a reply has measured it; before any limit is known it shows nothing.
    var composerLabel: String? {
        guard let contextLimit else { return usedTokens > 0 ? label : nil }
        return usedTokens > 0 ? label : Self.compact(contextLimit)
    }

    /// The used part alone, for a composer with no room for the window's size.
    var composerUsedLabel: String? {
        contextLimit != nil && usedTokens > 0 ? Self.compact(usedTokens) : nil
    }

    var composerHelp: String {
        guard let contextLimit else { return String(localized: "Context used by this conversation") }
        guard usedTokens > 0 else {
            return String(localized: "Context window: \(contextLimit.formatted()) tokens. Usage appears after the first reply.")
        }
        let used = String(localized: "Context: \(usedTokens.formatted()) of \(contextLimit.formatted()) tokens used. Click for details.")
        return leavesOutEarlierReasoning
            ? used + "\n" + String(localized: "The reasoning of a finished reply is not sent again, so it leaves the count when the reply ends.")
            : used
    }

    var accessibilityLabel: String {
        if let contextLimit {
            return "Context \(usedTokens) of \(contextLimit) tokens"
        }
        return "Context \(usedTokens) tokens; model limit unavailable"
    }

    static func startingTokenCount(
        current: Int,
        source: ContextMeterSessionSource
    ) -> Int {
        switch source {
        case .persistentPromptCache:
            return max(0, current)
        case .rebuiltFullHistory:
            return 0
        }
    }

    /// Adds one completion report to a session-backed cache meter. MLX reports
    /// prompt and generated tokens separately, and malformed or legacy stored
    /// values must never overflow the UI counter.
    static func updatedTokenCount(
        current: Int,
        promptTokenCount: Int,
        generationTokenCount: Int
    ) -> Int {
        let safeCurrent = max(0, current)
        let safePrompt = max(0, promptTokenCount)
        let safeGeneration = max(0, generationTokenCount)
        let (afterPrompt, promptOverflow) = safeCurrent.addingReportingOverflow(safePrompt)
        guard !promptOverflow else { return Int.max }
        let (result, generationOverflow) = afterPrompt.addingReportingOverflow(safeGeneration)
        return generationOverflow ? Int.max : result
    }

    /// What a finished Chat reply leaves in the conversation: the request and
    /// the reply, without its thought when the model's next request leaves
    /// that out (Qwen3.5's template does; Qwen4's keeps it by default), so the
    /// next request starts from this size instead of falling below it.
    static func carriedTokenCount(completed: Int, reasoningTokens: Int?) -> Int {
        max(0, completed - min(max(0, reasoningTokens ?? 0), max(0, completed)))
    }

    static func compact(_ value: Int) -> String {
        let safeValue = max(0, value)
        // Context windows are powers of two; 32,768 is "32K", not "32.8K".
        if safeValue >= 1_024, safeValue % 1_024 == 0, safeValue < 1_048_576 {
            return "\(safeValue / 1_024)K"
        }
        // 1,048,576 is "1M", as 524,288 is "512K".
        if safeValue >= 1_048_576, safeValue % 1_048_576 == 0 {
            return "\(safeValue / 1_048_576)M"
        }
        switch safeValue {
        case ..<1_000:
            return "\(safeValue)"
        case ..<1_000_000:
            return String(
                format: "%.1fK",
                locale: Locale(identifier: "en_US_POSIX"),
                Double(safeValue) / 1_000
            )
        default:
            return String(
                format: "%.1fM",
                locale: Locale(identifier: "en_US_POSIX"),
                Double(safeValue) / 1_000_000
            )
        }
    }
}

/// Keeps the toolbar responsive while a model is streaming, then replaces the
/// live approximation with the runtime's exact completion counts. A generation
/// chunk is the smallest live unit exposed by MLX; GGUF publishes similarly
/// bounded decoded fragments. Arithmetic remains saturating for malformed
/// runtime metadata.
struct ContextMeterLiveAccumulator: Equatable, Sendable {
    private(set) var completedTokens: Int
    private(set) var liveGeneratedUnits = 0
    private var firstPromptAlreadyIncluded: Bool

    init(
        currentTokens: Int,
        firstPromptAlreadyIncluded: Bool = false
    ) {
        completedTokens = max(0, currentTokens)
        self.firstPromptAlreadyIncluded = firstPromptAlreadyIncluded
    }

    mutating func recordGeneratedUnit() -> Int {
        let (nextUnits, unitsOverflow) = liveGeneratedUnits.addingReportingOverflow(1)
        liveGeneratedUnits = unitsOverflow ? Int.max : nextUnits
        let (liveTotal, totalOverflow) = completedTokens.addingReportingOverflow(
            liveGeneratedUnits
        )
        return totalOverflow ? Int.max : liveTotal
    }

    mutating func recordCompletion(
        promptTokenCount: Int,
        generationTokenCount: Int
    ) -> Int {
        let prompt = firstPromptAlreadyIncluded ? 0 : promptTokenCount
        firstPromptAlreadyIncluded = false
        completedTokens = ContextMeterPresentation.updatedTokenCount(
            current: completedTokens,
            promptTokenCount: prompt,
            generationTokenCount: generationTokenCount
        )
        liveGeneratedUnits = 0
        return completedTokens
    }
}

/// Qwen-style templates distinguish the absence of `enable_thinking` from an
/// explicit `true`. Only send the supported false flag when the user disables
/// thinking; enabled keeps the model's native default behaviour.
enum ThinkingModePolicy {
    static func templateContext(thinkingEnabled: Bool) -> [String: Bool]? {
        thinkingEnabled ? nil : ["enable_thinking": false]
    }

    /// Not inlined: Swift 6.4 (Xcode 27.0) aborts Release builds with "Found a
    /// leak due to a consuming post-dominance failure" when this body is
    /// inlined into LLMEngine.templateAdditionalContext.
    @inline(never)
    static func runtimeAdditionalContext(
        thinkingEnabled: Bool,
        reasoningStrength: ReasoningStrength = .high,
        supportsReasoningEffort: Bool = false,
        declaredReasoningStrengths: [ReasoningStrength] = [],
        declaresThinkingSwitch: Bool = true
    ) -> [String: any Sendable]? {
        if !thinkingEnabled {
            // A template with its own `enable_thinking` switch is turned off
            // with that switch; its `.none` level exists only because the
            // switch does. Qwen3.8 accepts low/medium/xhigh and raises on
            // reasoning_effort "none". Templates without the switch (Nex)
            // close reasoning only for reasoning_effort == "none".
            if supportsReasoningEffort, !declaresThinkingSwitch,
               declaredReasoningStrengths.contains(.none) {
                return ["reasoning_effort": "none"]
            }
            return ["enable_thinking": false]
        }
        var context: [String: any Sendable] = declaresThinkingSwitch ? ["enable_thinking": true] : [:]
        if supportsReasoningEffort,
           let effort = templateReasoningEffort(for: reasoningStrength, declared: declaredReasoningStrengths) {
            context["reasoning_effort"] = effort
        }
        return context.isEmpty ? nil : context
    }

    /// Maps the app's fixed reasoning scale onto the vocabulary the loaded
    /// model's own chat template accepts.
    ///
    /// A template that enumerates its values raises an exception on anything
    /// else, and the sets genuinely differ between families: Qwen3.8 accepts
    /// `low|medium|xhigh` and has no `high` at all, while other templates
    /// accept `high` and have no `xhigh`. Sending a fixed string therefore
    /// either fails the render or silently selects the wrong level, which is
    /// what made the earlier Qwen-only mapping unusable for any other model.
    ///
    /// Rules, in order:
    /// 1. `none` is not a reasoning level — it means thinking is disabled and
    ///    is handled by `enable_thinking: false` before this point. It never
    ///    participates as a candidate.
    /// 2. An empty declared set means the model published no vocabulary. Send
    ///    nothing and let the template apply its own default rather than
    ///    guessing a value that may not render.
    /// 3. An exact match is always used.
    /// 4. Otherwise the nearest declared level by position wins, and a tie
    ///    resolves **downwards**. Escalating a user's choice to a stronger
    ///    level costs generated tokens and wall time without being asked;
    ///    quietly picking the weaker neighbour is the recoverable direction.
    static func templateReasoningEffort(
        for strength: ReasoningStrength,
        declared: [ReasoningStrength]
    ) -> String? {
        let scale = ReasoningStrength.allCases.filter { $0 != .none }
        let candidates = scale.filter(declared.contains)
        guard !candidates.isEmpty else { return nil }
        if candidates.contains(strength) { return strength.rawValue }

        // `none` reaching here means an old chat persisted it while the model
        // cannot disable thinking; treat it as the weakest available level.
        guard let requested = scale.firstIndex(of: strength) else {
            return candidates[0].rawValue
        }
        let nearest = candidates.min { lhs, rhs in
            let left = abs(scale.firstIndex(of: lhs)! - requested)
            let right = abs(scale.firstIndex(of: rhs)! - requested)
            if left != right { return left < right }
            // Equal distance: the earlier entry is the weaker level.
            return scale.firstIndex(of: lhs)! < scale.firstIndex(of: rhs)!
        }
        return nearest?.rawValue
    }

    /// The word a template receives for a level: its own word, or for
    /// Minimal, which few templates know, the lowest level the model declares
    /// (Low when it declares none). No template receives a word it does not know.
    static func templateWord(for strength: ReasoningStrength, declared: [ReasoningStrength]) -> String {
        guard strength == .minimal else { return strength.rawValue }
        return templateReasoningEffort(for: .minimal, declared: declared) ?? ReasoningStrength.low.rawValue
    }

    static func responseInstruction(thinkingEnabled: Bool) -> String {
        guard !thinkingEnabled else { return "" }
        return """


            Answer directly and concisely. Do not narrate your reasoning, plans,
            or self-corrections — output only the final answer.
            """
    }

    static func agentResponseInstruction(thinkingEnabled: Bool) -> String {
        guard !thinkingEnabled else { return "" }
        return """


            Use tools as needed to complete the task. Do not narrate hidden reasoning,
            plans, or self-corrections in user-facing text; after tool work, provide only
            a concise final answer.
            """
    }
}

struct ModelConfigInspection: Hashable, Sendable {
    let kind: ModelKind
    let capabilities: ModelCapabilities
    let architecture: String?
    let quantizationBits: Int?
    /// The package's own loader file, when its configuration says the weights
    /// can only be built by code shipped beside them: `model_file` is the
    /// mlx-lm contract, `requires_runtime` is used by rotated-quantisation packs.
    let customModelCode: String?
    /// Whether the configuration describes a text model at all. A package with
    /// none of these keys is something else — a speech or diffusion package.
    let declaresLanguageModel: Bool
    let requiresDedicatedRuntime: Bool

    init(
        kind: ModelKind,
        capabilities: ModelCapabilities,
        architecture: String? = nil,
        quantizationBits: Int? = nil,
        customModelCode: String? = nil,
        declaresLanguageModel: Bool = true,
        requiresDedicatedRuntime: Bool = false
    ) {
        self.kind = kind
        self.capabilities = capabilities
        self.architecture = architecture
        self.quantizationBits = quantizationBits
        self.customModelCode = customModelCode
        self.declaresLanguageModel = declaresLanguageModel
        self.requiresDedicatedRuntime = requiresDedicatedRuntime
    }

    static let unknown = ModelConfigInspection(
        kind: .llm,
        capabilities: .unknown,
        architecture: nil,
        quantizationBits: nil
    )
}

enum ModelConfigDecodingError: Error, Equatable, Sendable {
    case oversized
    case malformed
}

/// Conservatively reads only provable capabilities from the bounded config.json.
enum ModelConfigDecoder {
    static let maximumConfigBytes = 2 * 1024 * 1024
    static let maximumArchitectureCharacters = 256

    static func decode(contentsOf url: URL) -> ModelConfigInspection {
        do {
            let values = try url.resourceValues(forKeys: [
                .isRegularFileKey,
                .isSymbolicLinkKey,
                .fileSizeKey,
            ])
            guard values.isSymbolicLink != true,
                  values.isRegularFile == true
            else { return .unknown }
            if let fileSize = values.fileSize, fileSize > maximumConfigBytes {
                return .unknown
            }

            let handle = try FileHandle(forReadingFrom: url)
            defer { try? handle.close() }

            var data = Data()
            while data.count <= maximumConfigBytes {
                let remaining = maximumConfigBytes + 1 - data.count
                guard remaining > 0,
                      let chunk = try handle.read(upToCount: remaining),
                      !chunk.isEmpty
                else { break }
                data.append(chunk)
            }

            guard data.count <= maximumConfigBytes else { return .unknown }
            return decode(data)
        } catch {
            return .unknown
        }
    }

    static func decode(_ data: Data) -> ModelConfigInspection {
        (try? inspect(data)) ?? .unknown
    }

    static func inspect(_ data: Data) throws -> ModelConfigInspection {
        guard data.count <= maximumConfigBytes else {
            throw ModelConfigDecodingError.oversized
        }

        let raw: RawModelConfig
        do {
            raw = try JSONDecoder().decode(RawModelConfig.self, from: data)
        } catch {
            throw ModelConfigDecodingError.malformed
        }

        let contextWindow = [
            positive(raw.maxPositionEmbeddings),
            positive(raw.textConfig?.maxPositionEmbeddings),
        ].compactMap { $0 }.min()

        let architecture = normalizedArchitecture(raw.modelType)
        let quantizationBits = normalizedQuantizationBits(
            raw.quantization?.bits,
            raw.quantizationConfig?.bits
        )

        // model_type is only a hint for choosing the MLX factory, not a promise of vision input.
        let modelType = architecture?.lowercased() ?? ""
        let nativeTextOnly = modelType == BonsaiNativeLoader.modelType
        let visionKindHint = !nativeTextOnly && (raw.visionConfigurationDeclared
            || modelType.contains("vl")
            || modelType.contains("vision")
            || modelType.contains("llava")
            || modelType.contains("paligemma"))

        return ModelConfigInspection(
            kind: visionKindHint ? .vlm : .llm,
            capabilities: ModelCapabilities(
                contextWindow: contextWindow,
                visionInput: nativeTextOnly ? .unavailable : raw.visionConfigurationDeclared ? .declared : .unknown,
                videoInput: nativeTextOnly ? .unavailable : raw.videoTokenDeclared ? .declared : .unknown
            ),
            architecture: architecture,
            quantizationBits: quantizationBits,
            customModelCode: normalizedCodeFile(raw.modelFile ?? raw.requiresRuntime),
            declaresLanguageModel: raw.languageModelDeclared,
            requiresDedicatedRuntime: raw.modelFile == nil && raw.requiresRuntime != nil
        )
    }

    private static func positive(_ value: Int?) -> Int? {
        guard let value, value > 0 else { return nil }
        return value
    }

    /// A loader path is only reported when it is a plain relative file name, so
    /// a hostile configuration cannot put an absolute path in the interface.
    private static func normalizedCodeFile(_ value: String?) -> String? {
        guard let value else { return nil }
        let trimmed = value.trimmingCharacters(in: .whitespacesAndNewlines)
        guard value == trimmed, !trimmed.isEmpty, trimmed.count <= 120,
              trimmed.hasSuffix(".py"), !trimmed.hasPrefix("/"),
              !trimmed.contains(".."), !trimmed.contains("\\")
        else { return nil }
        return trimmed
    }

    private static func normalizedArchitecture(_ value: String?) -> String? {
        guard let value else { return nil }
        let normalized = value.trimmingCharacters(in: .whitespacesAndNewlines)
        guard value == normalized,
              !normalized.isEmpty,
              normalized.count <= maximumArchitectureCharacters
        else { return nil }
        return normalized
    }

    private static func normalizedQuantizationBits(
        _ primary: Int?,
        _ compatibility: Int?
    ) -> Int? {
        let declared = [primary, compatibility]
            .compactMap { $0 }
        guard !declared.isEmpty,
              declared.allSatisfy({ (1...16).contains($0) }),
              Set(declared).count == 1
        else { return nil }
        return declared[0]
    }

    private struct RawModelConfig: Decodable {
        let maxPositionEmbeddings: Int?
        let textConfig: RawTextConfig?
        let modelType: String?
        let quantization: RawQuantization?
        let quantizationConfig: RawQuantization?
        let visionConfigurationDeclared: Bool
        let videoTokenDeclared: Bool
        let modelFile: String?
        let requiresRuntime: String?
        let languageModelDeclared: Bool

        private enum CodingKeys: String, CodingKey {
            case maxPositionEmbeddings = "max_position_embeddings"
            case textConfig = "text_config"
            case modelType = "model_type"
            case quantization
            case quantizationConfig = "quantization_config"
            case visionConfig = "vision_config"
            case videoTokenID = "video_token_id"
            case modelFile = "model_file"
            case requiresRuntime = "requires_runtime"
            case hiddenSize = "hidden_size"
            case numHiddenLayers = "num_hidden_layers"
            case vocabSize = "vocab_size"
            case numAttentionHeads = "num_attention_heads"
        }

        init(from decoder: Decoder) throws {
            let container = try decoder.container(keyedBy: CodingKeys.self)
            maxPositionEmbeddings = try? container.decode(Int.self, forKey: .maxPositionEmbeddings)
            textConfig = try? container.decode(RawTextConfig.self, forKey: .textConfig)
            modelType = try? container.decode(String.self, forKey: .modelType)
            quantization = try? container.decode(RawQuantization.self, forKey: .quantization)
            quantizationConfig = try? container.decode(
                RawQuantization.self,
                forKey: .quantizationConfig
            )
            visionConfigurationDeclared =
                (try? container.decode(JSONObject.self, forKey: .visionConfig)) != nil
            videoTokenDeclared = (try? container.decode(Int.self, forKey: .videoTokenID))
                .map { $0 >= 0 } ?? false
            modelFile = try? container.decode(String.self, forKey: .modelFile)
            requiresRuntime = try? container.decode(String.self, forKey: .requiresRuntime)
            let textKeys: [CodingKeys] = [.hiddenSize, .numHiddenLayers, .vocabSize, .numAttentionHeads]
            languageModelDeclared = textConfig != nil
                || textKeys.contains { (try? container.decode(Int.self, forKey: $0)) != nil }
        }
    }

    private struct RawQuantization: Decodable {
        let bits: Int?
    }

    private struct RawTextConfig: Decodable {
        let maxPositionEmbeddings: Int?

        private enum CodingKeys: String, CodingKey {
            case maxPositionEmbeddings = "max_position_embeddings"
        }

        init(from decoder: Decoder) throws {
            let container = try decoder.container(keyedBy: CodingKeys.self)
            maxPositionEmbeddings = try? container.decode(Int.self, forKey: .maxPositionEmbeddings)
        }
    }

    private struct JSONObject: Decodable {
        init(from decoder: Decoder) throws {
            _ = try decoder.container(keyedBy: AnyCodingKey.self)
        }
    }

    private struct AnyCodingKey: CodingKey {
        let stringValue: String
        let intValue: Int?

        init?(stringValue: String) {
            self.stringValue = stringValue
            self.intValue = nil
        }

        init?(intValue: Int) {
            self.stringValue = String(intValue)
            self.intValue = intValue
        }
    }
}

/// Result of a narrow negative-only check against the pinned MLX runtime.
///
/// `.notRejected` means only that no known structural conflict was found; it does
/// not promise that the tokenizer, weights and package will load.
enum RuntimeModelPreflightVerdict: Hashable, Sendable {
    case notRejected
    case incompatible(RuntimeModelPreflightFailure)
    case unknown
}

enum RuntimeModelPreflightFailure: Error, Hashable, Sendable {
    case oversizedConfiguration(limit: Int)
    case missingRequiredConfigurationField(architecture: String, field: String)
    case invalidConfigurationField(architecture: String, field: String)
    case nonPositiveConfigurationValue(architecture: String, field: String)
    case incompatibleConfigurationValues(architecture: String, fields: [String])
    case configurationArithmeticOverflow(architecture: String, fields: [String])
    case emptyTensorManifest
    case placeholderTensorManifest(name: String)
}

extension RuntimeModelPreflightFailure: LocalizedError {
    var errorDescription: String? {
        switch self {
        case .oversizedConfiguration(let limit):
            return "config.json exceeds the \(limit)-byte runtime preflight limit."
        case .missingRequiredConfigurationField(let architecture, let field):
            return "\(architecture) config.json is missing required field \(field)."
        case .invalidConfigurationField(let architecture, let field):
            return "\(architecture) config.json has an invalid value for \(field)."
        case .nonPositiveConfigurationValue(let architecture, let field):
            return "\(architecture) config.json requires a positive value for \(field)."
        case .incompatibleConfigurationValues(let architecture, let fields):
            return "\(architecture) config.json has incompatible values for \(fields.joined(separator: ", "))."
        case .configurationArithmeticOverflow(let architecture, let fields):
            return "\(architecture) config.json overflows while combining \(fields.joined(separator: ", "))."
        case .emptyTensorManifest:
            return "The Safetensors manifest contains no model tensors."
        case .placeholderTensorManifest(let name):
            return "The Safetensors manifest contains only the placeholder tensor \(name)."
        }
    }
}

/// Checks only incompatibilities provable without creating an MLX model.
///
/// `ModelTypeRegistry.createModel` decodes the config and builds the graph
/// together, so it cannot serve as a cheap preflight: untrusted sizes can cause
/// large allocations or a precondition failure. Architectures without a separate
/// safe decoder return `.unknown`.
enum RuntimeModelPreflight {
    static func inspect(
        configuration data: Data,
        architecture: String,
        tensorNames: Set<String>
    ) -> RuntimeModelPreflightVerdict {
        let manifestVerdict = inspectTensorManifest(tensorNames)
        if case .incompatible = manifestVerdict {
            return manifestVerdict
        }

        return inspectConfiguration(data, architecture: architecture)
    }

    static func inspectConfiguration(
        _ data: Data,
        architecture: String
    ) -> RuntimeModelPreflightVerdict {
        guard data.count <= ModelConfigDecoder.maximumConfigBytes else {
            return .incompatible(
                .oversizedConfiguration(limit: ModelConfigDecoder.maximumConfigBytes)
            )
        }

        // Keep this switch intentionally narrow. Each case must mirror a public,
        // decode-only configuration type from the exact pinned MLXLM version.
        switch architecture {
        case "qwen3":
            return inspectQwen3Configuration(data)
        case "qwen2_5_vl":
            return inspectQwen25VLConfiguration(data)
        default:
            return .unknown
        }
    }

    static func inspectTensorManifest(
        _ tensorNames: Set<String>
    ) -> RuntimeModelPreflightVerdict {
        guard !tensorNames.isEmpty else {
            return .incompatible(.emptyTensorManifest)
        }

        // This exact singleton is the synthetic fixture that previously passed
        // structural Safetensors checks. Do not generalize this to common suffixes
        // such as `weight`: real MLX parameter names legitimately use that suffix.
        if tensorNames == ["weight"] {
            return .incompatible(.placeholderTensorManifest(name: "weight"))
        }

        return .notRejected
    }

    private static func inspectQwen25VLConfiguration(
        _ data: Data
    ) -> RuntimeModelPreflightVerdict {
        let architecture = "qwen2_5_vl"
        let configuration: Qwen25VLConfiguration
        do {
            configuration = try JSONDecoder.json5().decode(
                Qwen25VLConfiguration.self,
                from: data
            )
            try configuration.validateModelConfiguration()
        } catch {
            return .incompatible(decodingFailure(error, architecture: architecture))
        }

        let text = configuration.textConfiguration
        let vision = configuration.visionConfiguration
        let positiveIntegers: [(String, Int)] = [
            ("hidden_size", text.hiddenSize),
            ("num_hidden_layers", text.hiddenLayers),
            ("intermediate_size", text.intermediateSize),
            ("num_attention_heads", text.attentionHeads),
            ("vocab_size", text.vocabularySize),
            ("num_key_value_heads", text.kvHeads),
            ("vision_config.depth", vision.depth),
            ("vision_config.hidden_size", vision.hiddenSize),
            ("vision_config.intermediate_size", vision.intermediateSize),
            ("vision_config.out_hidden_size", vision.outHiddenSize),
            ("vision_config.num_heads", vision.numHeads),
            ("vision_config.patch_size", vision.patchSize),
            ("vision_config.in_chans", vision.inChannels),
            ("vision_config.spatial_merge_size", vision.spatialMergeSize),
            ("vision_config.temporal_patch_size", vision.temporalPatchSize),
            ("vision_config.window_size", vision.windowSize),
        ]
        if let invalid = positiveIntegers.first(where: { $0.1 <= 0 }) {
            return .incompatible(
                .nonPositiveConfigurationValue(
                    architecture: architecture,
                    field: invalid.0
                )
            )
        }
        guard text.rmsNormEps.isFinite, text.rmsNormEps > 0 else {
            return .incompatible(
                .nonPositiveConfigurationValue(
                    architecture: architecture,
                    field: "rms_norm_eps"
                )
            )
        }
        guard text.ropeTheta.isFinite, text.ropeTheta > 0 else {
            return .incompatible(
                .nonPositiveConfigurationValue(
                    architecture: architecture,
                    field: "rope_theta"
                )
            )
        }

        let textHeadDimension = text.hiddenSize / text.attentionHeads
        guard textHeadDimension > 0 else {
            return .incompatible(
                .incompatibleConfigurationValues(
                    architecture: architecture,
                    fields: ["hidden_size", "num_attention_heads"]
                )
            )
        }
        let visionHeadDimension = vision.hiddenSize / vision.numHeads
        guard visionHeadDimension / 2 > 0 else {
            return .incompatible(
                .incompatibleConfigurationValues(
                    architecture: architecture,
                    fields: ["vision_config.hidden_size", "vision_config.num_heads"]
                )
            )
        }
        let mergerWindowSize = vision.windowSize
            / vision.spatialMergeSize
            / vision.patchSize
        guard mergerWindowSize > 0 else {
            return .incompatible(
                .incompatibleConfigurationValues(
                    architecture: architecture,
                    fields: [
                        "vision_config.window_size",
                        "vision_config.spatial_merge_size",
                        "vision_config.patch_size",
                    ]
                )
            )
        }

        let products: [([String], [Int])] = [
            (["vocab_size", "hidden_size"],
             [text.vocabularySize, text.hiddenSize]),
            (["intermediate_size", "hidden_size"],
             [text.intermediateSize, text.hiddenSize]),
            (["num_key_value_heads", "text_head_dimension"],
             [text.kvHeads, textHeadDimension]),
            (["vision_config.hidden_size", "vision_config.intermediate_size"],
             [vision.hiddenSize, vision.intermediateSize]),
            (["vision_config.hidden_size", "qkv_multiplier"],
             [vision.hiddenSize, 3]),
            (["vision_config.spatial_merge_size", "vision_config.spatial_merge_size"],
             [vision.spatialMergeSize, vision.spatialMergeSize]),
            ([
                "vision_config.hidden_size",
                "vision_config.spatial_merge_size",
                "vision_config.spatial_merge_size",
            ], [vision.hiddenSize, vision.spatialMergeSize, vision.spatialMergeSize]),
            ([
                "vision_config.in_chans",
                "vision_config.temporal_patch_size",
                "vision_config.patch_size",
                "vision_config.patch_size",
            ], [
                vision.inChannels,
                vision.temporalPatchSize,
                vision.patchSize,
                vision.patchSize,
            ]),
        ]
        for (fields, values) in products where multiplicationOverflows(values) {
            return .incompatible(
                .configurationArithmeticOverflow(
                    architecture: architecture,
                    fields: fields
                )
            )
        }

        return .notRejected
    }

    private static func inspectQwen3Configuration(
        _ data: Data
    ) -> RuntimeModelPreflightVerdict {
        let architecture = "qwen3"
        let decoder = JSONDecoder.json5()

        do {
            let configuration = try decoder.decode(Qwen3Configuration.self, from: data)
            try configuration.validateModelConfiguration()
        } catch {
            return .incompatible(decodingFailure(error, architecture: architecture))
        }

        let dimensions: Qwen3CriticalDimensions
        do {
            dimensions = try JSONDecoder.json5().decode(Qwen3CriticalDimensions.self, from: data)
        } catch {
            return .incompatible(decodingFailure(error, architecture: architecture))
        }

        let positiveIntegers: [(String, Int)] = [
            ("hidden_size", dimensions.hiddenSize),
            ("num_hidden_layers", dimensions.hiddenLayers),
            ("intermediate_size", dimensions.intermediateSize),
            ("num_attention_heads", dimensions.attentionHeads),
            ("vocab_size", dimensions.vocabularySize),
            ("num_key_value_heads", dimensions.kvHeads),
            ("head_dim", dimensions.headDimension),
        ]
        if let invalid = positiveIntegers.first(where: { $0.1 <= 0 }) {
            return .incompatible(
                .nonPositiveConfigurationValue(
                    architecture: architecture,
                    field: invalid.0
                )
            )
        }
        guard dimensions.rmsNormEpsilon.isFinite,
              dimensions.rmsNormEpsilon > 0
        else {
            return .incompatible(
                .nonPositiveConfigurationValue(
                    architecture: architecture,
                    field: "rms_norm_eps"
                )
            )
        }
        if let ropeTheta = dimensions.ropeTheta,
           !ropeTheta.isFinite || ropeTheta <= 0 {
            return .incompatible(
                .nonPositiveConfigurationValue(
                    architecture: architecture,
                    field: "rope_theta"
                )
            )
        }
        if let maximumPositions = dimensions.maximumPositions,
           maximumPositions <= 0 {
            return .incompatible(
                .nonPositiveConfigurationValue(
                    architecture: architecture,
                    field: "max_position_embeddings"
                )
            )
        }

        let products: [(String, Int, String, Int)] = [
            ("num_attention_heads", dimensions.attentionHeads,
             "head_dim", dimensions.headDimension),
            ("num_key_value_heads", dimensions.kvHeads,
             "head_dim", dimensions.headDimension),
            ("vocab_size", dimensions.vocabularySize,
             "hidden_size", dimensions.hiddenSize),
            ("intermediate_size", dimensions.intermediateSize,
             "hidden_size", dimensions.hiddenSize),
        ]
        for (leftName, left, rightName, right) in products {
            if left.multipliedReportingOverflow(by: right).overflow {
                return .incompatible(
                    .configurationArithmeticOverflow(
                        architecture: architecture,
                        fields: [leftName, rightName]
                    )
                )
            }
        }

        return .notRejected
    }

    private static func decodingFailure(
        _ error: Error,
        architecture: String
    ) -> RuntimeModelPreflightFailure {
        guard let error = error as? DecodingError else {
            return .invalidConfigurationField(
                architecture: architecture,
                field: "<root>"
            )
        }

        switch error {
        case .keyNotFound(let key, let context):
            return .missingRequiredConfigurationField(
                architecture: architecture,
                field: codingPath(context.codingPath + [key])
            )
        case .typeMismatch(_, let context),
             .valueNotFound(_, let context),
             .dataCorrupted(let context):
            return .invalidConfigurationField(
                architecture: architecture,
                field: codingPath(context.codingPath)
            )
        @unknown default:
            return .invalidConfigurationField(
                architecture: architecture,
                field: "<root>"
            )
        }
    }

    private static func codingPath(_ path: [CodingKey]) -> String {
        let value = path.map(\.stringValue).joined(separator: ".")
        return value.isEmpty ? "<root>" : value
    }

    private static func multiplicationOverflows(_ values: [Int]) -> Bool {
        var product = 1
        for value in values {
            let result = product.multipliedReportingOverflow(by: value)
            guard !result.overflow else { return true }
            product = result.partialValue
        }
        return false
    }

    /// Mirrors only values used in Qwen3 model construction that can trap or
    /// overflow. Required-key/type semantics still come from Qwen3Configuration.
    private struct Qwen3CriticalDimensions: Decodable {
        let hiddenSize: Int
        let hiddenLayers: Int
        let intermediateSize: Int
        let attentionHeads: Int
        let rmsNormEpsilon: Float
        let vocabularySize: Int
        let kvHeads: Int
        let headDimension: Int
        let ropeTheta: Float?
        let maximumPositions: Int?

        private enum CodingKeys: String, CodingKey {
            case hiddenSize = "hidden_size"
            case hiddenLayers = "num_hidden_layers"
            case intermediateSize = "intermediate_size"
            case attentionHeads = "num_attention_heads"
            case rmsNormEpsilon = "rms_norm_eps"
            case vocabularySize = "vocab_size"
            case kvHeads = "num_key_value_heads"
            case headDimension = "head_dim"
            case ropeTheta = "rope_theta"
            case maximumPositions = "max_position_embeddings"
        }
    }
}
