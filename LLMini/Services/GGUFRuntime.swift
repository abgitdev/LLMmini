import Accelerate
import Foundation
import Metal
import os
@preconcurrency import AVFoundation
import ImageIO
import UniformTypeIdentifiers
import MLXLMCommon
import Tokenizers
import llama

struct GGUFChatMessage: Sendable {
    let role: String
    var content: String
    let name: String?
    let recipient: String?
    let mediaPaths: [String]
    let mediaData: [Data]
    /// Structured tool history for a model's own template: the
    /// calls an assistant turn made, the call a tool result answers, and the
    /// content that template should show in place of an app envelope.
    var toolCalls: [ToolCall] = []
    var toolCallID: String?
    var nativeContent: String?
    var reasoningContent: String?

    init(
        role: String,
        content: String,
        name: String? = nil,
        recipient: String? = nil,
        mediaPaths: [String] = [],
        mediaData: [Data] = []
    ) {
        self.role = role
        self.content = content
        self.name = name
        self.recipient = recipient
        self.mediaPaths = mediaPaths
        self.mediaData = mediaData
    }
}

extension GGUFChatMessage {
    static func templateMessages(_ messages: [GGUFChatMessage], fields: [String],
                                 mediaMarker: String? = nil, escapeProtocolMarkers: Bool = false) -> [MLXLMCommon.Message] {
        let converted: [MLXLMCommon.Message] = messages.map { message in
            var content = message.nativeContent ?? message.content
            var reasoningContent = message.reasoningContent
            // Qwen4 renders an earlier thought only from its reasoning field; a
            // stored Chat reply keeps it inline, which escaping would make text.
            if escapeProtocolMarkers, message.role == "assistant", reasoningContent == nil,
               let lifted = ToolTurnReasoningCarrier.leadingThought(content) {
                reasoningContent = lifted.reasoning; content = lifted.content
            }
            if escapeProtocolMarkers { content = PromptMarkerBoundary.inert(content) }
            let mediaCount = message.mediaPaths.count + message.mediaData.count
            if let mediaMarker, mediaCount > 0 {
                content = Array(repeating: mediaMarker, count: mediaCount).joined(separator: "\n") + "\n" + content
            }
            var entry: MLXLMCommon.Message = ["role": message.role, "content": content]
            if let reasoning = reasoningContent {
                entry["content"] = ToolTurnReasoningCarrier.wrap(
                    escapeProtocolMarkers ? PromptMarkerBoundary.inert(reasoning) : reasoning, content: content)
            }
            if !message.toolCalls.isEmpty {
                // GGUF history keeps its alphabetical argument order.
                let generated = DefaultMessageGenerator().generate(message: .assistant("", toolCalls: message.toolCalls.map {
                    let call = escapeProtocolMarkers ? PromptMarkerBoundary.inert($0) : $0
                    return ToolCall(function: call.function.withoutArgumentOrder, id: call.id)
                }))["tool_calls"] as? [MLXLMCommon.Message]
                entry["tool_calls"] = generated?.map { call in
                    var value = call
                    value["id"] = value["id"] ?? ""
                    return value
                }
            }
            if let id = message.toolCallID { entry["tool_call_id"] = id }
            if message.role == "tool", let name = message.name { entry["name"] = name }
            return entry
        }
        return ToolTurnReasoningCarrier.project(converted, fields: fields)
    }
}

enum GGUFPromptFamily: Sendable, Equatable {
    case onyxATEM
    case gemmaTurn
    case gemmaTools
    case qwen4
    case embedded
    case generic
    /// An embedded template read through `InklingToolProtocol`; its level is
    /// the template's `reasoning_effort` keyword (see `ModelRuntimeProvider`).
    case inkling
}

/// What ends a GGUF Agent pass when the model starts writing a message that
/// only the runtime may write (`GGUFRuntime.generate`).
enum GGUFAgentRoleBoundary {
    /// Every Onyx/ATEM message opens with `<|start|>`, the model's own ones
    /// included: its thought (`<|start|>assistant to=self<|message|>…<|eom|>`)
    /// is followed in the same turn by its call
    /// (`<|start|>assistant to=<tool><|message|><atem:function_calls>…`) or its
    /// answer (`… to=user`). The bare opener derived from the rendered probe
    /// ended every pass right after the thought, before any call. Only the
    /// headers of the roles the template gives the runtime end the pass.
    static let onyxATEMForeignRoleMarkers = ["<|start|>system", "<|start|>user", "<|start|>tool"]

    static func markers(family: GGUFPromptFamily, harmony: Bool,
                        renderedProbe: String?, renderedToolProbe: String?) -> [String] {
        if harmony { return HarmonyToolProtocol.foreignRoleMarkers }
        // Inkling's tool probe ends in `<|content_text|>`, the model's own text
        // block opener; derived markers would stop every answer. Its roles stop
        // the pass by token id, so no spelling stops it here.
        if family == .inkling { return [] }
        if family == .onyxATEM { return onyxATEMForeignRoleMarkers }
        return AgentForeignRoleBoundaryPolicy.markers(renderedProbe: renderedProbe ?? "",
                                                      renderedToolProbe: renderedToolProbe)
    }
}

/// Gemma 4's template opens the thought channel for the model when its turn
/// continues after a tool response (the prompt ends in `<|channel>thought\n`).
/// That opener is the prompt's, not generated, so the call reader saw the
/// thought's close without its start (`<channel|><|tool_call>call:…`) and
/// refused every call after the first tool result as unreadable. The MLX
/// path echoes the opener the same way (LLMEngine).
enum GGUFGemmaThoughtPrefill {
    static let opener = "<|channel>thought"

    static func echo(family: GGUFPromptFamily, renderedSuffix: String) -> String? {
        family == .gemmaTools && renderedSuffix.trimmingCharacters(in: .whitespacesAndNewlines).hasSuffix(opener)
            ? opener : nil
    }
}

/// llama.cpp marks gpt-oss's `<|start|>`, `<|channel|>`, `<|message|>`,
/// `<|end|>` and `<|constrain|>` user-defined so that they are always rendered;
/// `<|call|>` and `<|return|>` stay control tokens. Both kinds are single
/// special tokens of the vocabulary, which is what the Harmony reader needs.
/// Requiring control tokens only had left every gpt-oss GGUF outside Harmony:
/// its Agent passes then ended at the derived bare `<|start|>` right after the
/// analysis message, before the commentary call.
enum GGUFHarmonyVocabulary {
    static func isProtocolToken(control: Bool, attributes: UInt32) -> Bool {
        control || attributes & UInt32(truncatingIfNeeded: LLAMA_TOKEN_ATTR_USER_DEFINED.rawValue) != 0
    }
}

struct GGUFToolPromptMetadata: Sendable {
    let schemaJSON: String
    let names: [String]
    let lazyGrammar: String

    init(
        schemaJSON: String,
        names: [String],
        lazyGrammar: String = ""
    ) {
        self.schemaJSON = schemaJSON
        self.names = names
        self.lazyGrammar = lazyGrammar
    }
}

/// Agent decoding is limited by the actual native context after tokenization,
/// including multimodal positions. Int.max means uncapped by the caller, not
/// an allocation or an arithmetic operand added to the prompt size.
enum GGUFGenerationOutputPolicy {
    static func outputLimit(requested: Int, promptPositions: Int, contextTokens: Int,
                            isAgentPass: Bool) throws -> Int {
        if isAgentPass {
            return try agentOutputLimit(requested: requested, promptPositions: promptPositions,
                contextTokens: contextTokens)
        }
        guard promptPositions >= 0, contextTokens > 0, promptPositions < contextTokens else {
            let (required, overflow) = max(0, promptPositions).addingReportingOverflow(1)
            throw GGUFRuntimeError.promptTooLong(tokens: overflow ? Int.max : required, context: contextTokens)
        }
        let remaining = contextTokens - promptPositions
        return requested > 0 ? min(requested, remaining) : remaining
    }

    static func agentOutputLimit(requested: Int, promptPositions: Int, contextTokens: Int) throws -> Int {
        guard promptPositions >= 0, contextTokens > 0, promptPositions < contextTokens else {
            let (required, overflow) = max(0, promptPositions).addingReportingOverflow(1)
            throw GGUFRuntimeError.promptTooLong(tokens: overflow ? Int.max : required, context: contextTokens)
        }
        let remaining = contextTokens - promptPositions
        return remaining
    }
}

struct GGUFPromptOptions: Sendable {
    var contextInspection: ContextInspectionPass? = nil
    var wallClock: AgentPassWallClock? = nil
    var generationTokenProgress: GenerationTokenProgress? = nil
    var promptProcessingProgress: PromptProcessingProgress? = nil
    /// Tokens an Agent step may reason before its reasoning is closed for it;
    /// nil leaves reasoning unbounded (see `ReasoningBudgetPolicy`).
    var reasoningBudget: Int? = nil
    var isAgentPass = false
    var isAgentMemoryReview = false
    /// Background review uses the Agent's unconstrained decoding with a small
    /// output budget. Only foreground Agent passes consume all remaining context.
    var usesAgentDecoding: Bool { isAgentPass || isAgentMemoryReview }

    func toolGrammar(for family: GGUFPromptFamily) -> String? {
        // The app envelope's grammar never triggers on Inkling's own calls.
        guard !usesAgentDecoding, family != .inkling else { return nil }
        return family == .gemmaTools
            ? tools.map { GemmaToolProtocol.constrainedGrammar(toolNames: $0.names) }
            : tools?.lazyGrammar
    }
    var stoppedPassCapture: AgentStoppedPassCapture? = nil
    var passCapture: AgentPassCapture? = nil
    var foreignRoleBoundaryState: AgentForeignRoleBoundaryState? = nil
    // App-owned receipt checks; neither field changes the native chat template.
    var validatePreparedInput: (@Sendable () async throws -> Void)? = nil
    var validateSourceImmediatelyBeforeDispatch: (@Sendable () throws -> Void)? = nil
#if DEBUG
    var realManagedProducerSpan: RealManagedTextProducerSpan? = nil
#endif
    let reasoningStrength: ReasoningStrength
    let tools: GGUFToolPromptMetadata?
    /// Terminal synthesis restricts the visible result and recipients, without
    /// changing the reasoning modes supported by the prompt family.
    let finalAnswerOnly: Bool
    /// Monotonically changes whenever application state invalidates a chat
    /// session. Prefix reuse is allowed only inside the same epoch.
    let cacheEpoch: UInt64
    /// The reasoning vocabulary this model's own metadata enumerates.
    let declaredReasoningStrengths: [ReasoningStrength]

    init(
        reasoningStrength: ReasoningStrength,
        tools: GGUFToolPromptMetadata?,
        finalAnswerOnly: Bool = false,
        declaredReasoningStrengths: [ReasoningStrength] = [],
        cacheEpoch: UInt64 = 0
    ) {
        self.reasoningStrength = reasoningStrength
        self.tools = tools
        self.finalAnswerOnly = finalAnswerOnly
        self.declaredReasoningStrengths = declaredReasoningStrengths
        self.cacheEpoch = cacheEpoch
    }

    static let standard = GGUFPromptOptions(
        reasoningStrength: .high,
        tools: nil
    )
}

enum GGUFGenerationStopReason: Sendable {
    case stop
    case length
}

#if DEBUG
/// Passive token tape for physical warm/cold parity tests; production does not collect it.
enum GGUFTokenObserverForTesting {
    @TaskLocal static var sampled: (@Sendable (Int) -> Void)?
    /// Tokens actually evaluated, for comparing prompts across separate test runs.
    @TaskLocal static var evaluated: (@Sendable ([Int32], [Int32]) -> Void)?
}
#endif

struct GGUFGenerationInfo: Sendable {
    let promptTokenCount: Int
    let generationTokenCount: Int
    let tokensPerSecond: Double
    let stopReason: GGUFGenerationStopReason
    /// Measured by the native pass; nil where it was not (media prompts have
    /// no token-exact reuse, so their counts stay unknown).
    let cachedPromptTokens: Int?
    let evaluatedPromptTokens: Int?
    let prefillSeconds: Double?
    let prefixReuseSupported: Bool?
    /// Proposals evaluated and proposals the target sampled, at the verify
    /// boundary; nil when the pass ran without speculation.
    let draftedTokens: Int?
    let acceptedTokens: Int?
    /// Includes template-opened channels and special closing tokens that the
    /// display stream may omit. Only native Agent passes measure this state.
    let endedInsideReasoning: Bool

    init(
        promptTokenCount: Int,
        generationTokenCount: Int,
        tokensPerSecond: Double,
        stopReason: GGUFGenerationStopReason = .stop,
        cachedPromptTokens: Int? = nil,
        evaluatedPromptTokens: Int? = nil,
        prefillSeconds: Double? = nil,
        prefixReuseSupported: Bool? = nil,
        draftedTokens: Int? = nil,
        acceptedTokens: Int? = nil,
        endedInsideReasoning: Bool = false
    ) {
        self.promptTokenCount = promptTokenCount
        self.generationTokenCount = generationTokenCount
        self.tokensPerSecond = tokensPerSecond
        self.stopReason = stopReason
        self.cachedPromptTokens = cachedPromptTokens
        self.evaluatedPromptTokens = evaluatedPromptTokens
        self.prefillSeconds = prefillSeconds
        self.prefixReuseSupported = prefixReuseSupported
        self.draftedTokens = draftedTokens
        self.acceptedTokens = acceptedTokens
        self.endedInsideReasoning = endedInsideReasoning
    }
}

enum GGUFGenerationEvent: Sendable {
    case chunk(String)
    case progress(tokensPerSecond: Double)
    case info(GGUFGenerationInfo)
}

private enum GGUFWorkerTaskContext {
    @TaskLocal static var identifier: UUID?
}

/// The stream may terminate as soon as its consumer is cancelled, while a
/// synchronous native decode is still running. Keep its task separately owned
/// so callers can cancel and JOIN the actual native worker before releasing
/// the context, starting another pass or reporting unload complete.
final class GGUFGeneration: Sendable {
    typealias Continuation = AsyncThrowingStream<GGUFGenerationEvent, Error>.Continuation
    let stream: AsyncThrowingStream<GGUFGenerationEvent, Error>
    private let identifier: UUID
    private let task: Task<Void, Never>
    private let afterCompletion: (@Sendable () -> Void)?

    init(afterCompletion: (@Sendable () -> Void)? = nil, operation: @escaping @Sendable (Continuation) async throws -> Void) {
        let identifier = UUID()
        let pair = AsyncThrowingStream<GGUFGenerationEvent, Error>.makeStream()
        self.identifier = identifier
        self.afterCompletion = afterCompletion
        stream = pair.stream
        let task = Task {
            await GGUFWorkerTaskContext.$identifier.withValue(identifier) {
                do {
                    try Task.checkCancellation()
                    try await operation(pair.continuation)
                    pair.continuation.finish()
                } catch {
                    pair.continuation.finish(throwing: error)
                }
            }
        }
        self.task = task
        pair.continuation.onTermination = { termination in
            if case .cancelled = termination { task.cancel() }
        }
    }

    func cancel() { task.cancel() }

    /// A worker must never await itself; false keeps its caller from treating
    /// a self-join attempt as a completed resource drain.
    @discardableResult
    func waitForCompletion() async -> Bool {
        guard GGUFWorkerTaskContext.identifier != identifier else { return false }
        await task.value
        if !task.isCancelled { afterCompletion?() }
        return true
    }
}

enum GGUFSamplingPolicy {
    enum Mode: Equatable, Sendable {
        case greedy
        case stochastic
    }

    static func mode(temperature: Float) -> Mode {
        temperature <= 0 ? .greedy : .stochastic
    }

    static func topK(_ value: Int) -> Int32? {
        value > 0 ? Int32(clamping: value) : nil
    }

    static func seed(_ configured: UInt64?) -> UInt32 {
        guard let configured else { return UInt32.max }
        // Fold wide seeds into llama's 32-bit domain. Its all-ones value is
        // reserved for randomness, so a specified seed must avoid that value.
        let folded = UInt32(truncatingIfNeeded: configured ^ (configured >> 32))
        return folded == UInt32.max ? UInt32.max - 1 : folded
    }

    #if DEBUG
    static func sampleSequenceForTesting(seed configured: UInt64) -> [Int32] {
        guard let sampler = llama_sampler_init_dist(seed(configured)) else { return [] }
        defer { llama_sampler_free(sampler) }
        return (0..<30).map { _ in
            var tokens = (0..<8).map { llama_token_data(id: Int32($0), logit: Float($0) / 10, p: 0) }
            return tokens.withUnsafeMutableBufferPointer { buffer in
                var data = llama_token_data_array(data: buffer.baseAddress, size: buffer.count, selected: -1, sorted: false)
                llama_sampler_apply(sampler, &data)
                return buffer[Int(data.selected)].id
            }
        }
    }
    #endif
}

/// Where GGUF weights are read from. Mapped weights are file pages: under
/// memory pressure macOS drops them and reads them again from the model's
/// disk. From a network share (a 1 Gbit/s NAS reads ~110 MB/s) that turns into
/// stalls in the middle of an answer, so such a model is read into memory once.
/// A local or Thunderbolt disk keeps the default mapping.
enum GGUFLoadPolicy {
    private static let lazyEmbeddingArchitectures: Set<String> = ["qwen4exp", "gemma4", "deepseek41", "hy_v4_flash"]

    static func isLocalVolume(_ url: URL) -> Bool {
        (try? url.resourceValues(forKeys: [.volumeIsLocalKey]))?.volumeIsLocal ?? true
    }

    static func readsWholeModel(isLocalVolume: Bool) -> Bool {
        !isLocalVolume
    }

    static func supportsLazyEmbeddings(architecture: String) -> Bool {
        lazyEmbeddingArchitectures.contains(architecture)
    }

    static func mappedEmbeddingBytes(architecture: String?, tableBytes: UInt64) -> UInt64 {
        // These architectures mark this tensor for lazy reads. Match the
        // native automatic threshold so smaller tables keep their default path.
        guard let architecture, supportsLazyEmbeddings(architecture: architecture),
              tableBytes > 4 * ModelLoadMemory.gib else { return 0 }
        return tableBytes
    }

    static func modelParameters(isLocalVolume: Bool, mappedEmbeddingBytes: UInt64) -> llama_model_params {
        var parameters = llama_model_default_params()
        parameters.n_gpu_layers = 999
        if readsWholeModel(isLocalVolume: isLocalVolume) {
            parameters.load_mode = LLAMA_LOAD_MODE_NONE
            // The native loader can map lazy tensors separately from the
            // eagerly loaded weights, including on a network volume.
            if mappedEmbeddingBytes > 0 { parameters.lazy_mode = LLAMA_LAZY_MODE_ON }
        } else if mappedEmbeddingBytes > 0 {
            parameters.load_mode = LLAMA_LOAD_MODE_MMAP
        }
        return parameters
    }

    static func residentWeightBytes(_ total: UInt64, mappedEmbeddingBytes: UInt64) -> UInt64 {
        total > mappedEmbeddingBytes ? total - mappedEmbeddingBytes : total
    }
}

enum GGUFRuntimeError: LocalizedError {
    case noPrimaryModel
    case modelLoadFailed(String)
    case contextCreationFailed
    case contextSizingMetadataUnavailable
    case contextMemoryBudgetExceeded(
        requestedTokens: Int,
        estimatedBytes: UInt64,
        availableBytes: UInt64
    )
    case contextAllocationFailed(tokens: Int)
    /// No window down to the floor ran a decode on this Mac's GPU.
    case contextDoesNotFitGPU(tokens: Int, neededBytes: UInt64?, limitBytes: UInt64?)
    /// Weights, compute buffers and the smallest window exceed Metal's working
    /// set: no context makes this model load on this Mac.
    case modelDoesNotFitGPU(neededBytes: UInt64, limitBytes: UInt64)
    case chatTemplateUnavailable
    case invalidChatRole(String)
    case formattedPromptTooLarge(Int)
    case promptTooLong(tokens: Int, context: Int)
    case tokenizeFailed
    case decodeFailed(Int32)
    /// A fatal decode while a reply was generated, in words (G1).
    case generationDecodeFailed(code: Int32, contextTokens: Int, gpuMemory: Bool)
    case toolGrammarInitializationFailed
    case visionProjectorUnavailable
    case visionProjectorLoadFailed
    case imageLoadFailed(String)
    case videoFrameExtractionFailed(String)
    case multimodalTokenizeFailed(Int32)

    var errorDescription: String? {
        switch self {
        case .noPrimaryModel:
            return "No primary GGUF model file was found."
        case .modelLoadFailed(let path):
            return "llama.cpp could not load the GGUF model at \(path)."
        case .contextCreationFailed:
            return "llama.cpp could not create an inference context."
        case .contextSizingMetadataUnavailable:
            return "LLMmini could not derive a safe GGUF context size from the model metadata."
        case .contextMemoryBudgetExceeded(
            let requestedTokens,
            let estimatedBytes,
            let availableBytes
        ):
            return String(localized: "The requested \(requestedTokens.formatted())-token GGUF context needs about \(Self.gibibytes(estimatedBytes)) GB of KV memory, but the current safe budget is \(Self.gibibytes(availableBytes)) GB. Choose Automatic or a smaller GGUF context in Settings.")
        case .contextAllocationFailed(let tokens):
            return "llama.cpp could not allocate the selected \(tokens.formatted())-token GGUF context. Choose a smaller GGUF context in Settings and load the model again."
        case .contextDoesNotFitGPU(let tokens, let needed?, let limit?) where needed > limit:
            return String(localized: "This model needs about \(Self.gigabytes(needed)) GB of GPU memory with a \(tokens.formatted())-token context, but this Mac allows \(Self.gigabytes(limit)) GB. Choose a smaller Context for the model and load it again, or choose a smaller model.")
        case .modelDoesNotFitGPU(let needed, let limit):
            return String(localized: "This model does not fit this Mac's GPU memory: the weights and working buffers need about \(Self.gigabytes(needed)) GB, and this Mac allows \(Self.gigabytes(limit)) GB. A smaller context cannot help; choose a smaller model.")
        case .contextDoesNotFitGPU(let tokens, _, let limit):
            return String(localized: "The GPU ran out of memory with a \(tokens.formatted())-token context (this Mac allows \(limit.map(Self.gigabytes) ?? "?") GB, and other apps use GPU memory too). Quit other apps or choose a smaller Context for the model, then load it again.")
        case .chatTemplateUnavailable:
            return "The GGUF model does not contain a chat template supported by llama.cpp."
        case .invalidChatRole(let role):
            return "The GGUF chat message role is invalid: \(role)."
        case .formattedPromptTooLarge(let limit):
            return "The formatted GGUF prompt exceeds the \(limit)-byte safety limit."
        case .promptTooLong(let tokens, let context):
            return "The formatted prompt requires \(tokens) tokens, exceeding the \(context)-token GGUF context."
        case .tokenizeFailed:
            return "llama.cpp could not tokenize the formatted prompt."
        case .decodeFailed(let code):
            return "llama.cpp decode failed with code \(code)."
        case .generationDecodeFailed(let code, let tokens, true):
            return String(localized: "The GPU ran out of memory for this model with its \(tokens.formatted())-token context. Choose a smaller Context for the model and load it again. (llama.cpp code \(String(code)))")
        case .generationDecodeFailed(let code, let tokens, false):
            return String(localized: "The GPU reported an error while this model was answering with its \(tokens.formatted())-token context. Choose a smaller Context for the model and load it again. (llama.cpp code \(String(code)))")
        case .toolGrammarInitializationFailed:
            return String(localized: "llama.cpp could not initialize the required tool grammar. No generation was started.")
        case .visionProjectorUnavailable:
            return "This GGUF package does not contain a compatible vision projector."
        case .visionProjectorLoadFailed:
            return "llama.cpp could not load the detected GGUF vision projector."
        case .imageLoadFailed(let name):
            return "The GGUF vision runtime could not decode image \(name)."
        case .videoFrameExtractionFailed(let name):
            return "LLMmini could not extract bounded local frames from video \(name)."
        case .multimodalTokenizeFailed(let code):
            return "The GGUF vision runtime could not prepare the image prompt (code \(code))."
        }
    }

    private static func gibibytes(_ bytes: UInt64) -> String {
        String(format: "%.1f", Double(bytes) / 1_073_741_824)
    }

    /// A fatal decode result as the reply's error. -2 is a failed allocation;
    /// -3 is how Metal's "Insufficient Memory" arrives, and it is called
    /// memory when the load's own allocation was within 1 GiB of the GPU
    /// limit (or unmeasured), as the G1 probe's failures all were.
    static func generationDecodeFailure(code: Int32, contextTokens: Int, ownBytes: UInt64?,
                                        limitBytes: UInt64?) -> GGUFRuntimeError {
        let memory = code == -2 || GGUFContextFitPolicy.isNearLimit(ownBytes: ownBytes, limitBytes: limitBytes)
        return .generationDecodeFailed(code: code, contextTokens: contextTokens, gpuMemory: memory)
    }

    /// The number the memory dialog shows (`ModelLoadMemory.size`) in GB,
    /// without its unit: one Mac's GPU limit reads the same everywhere.
    static func gigabytes(_ bytes: UInt64) -> String {
        let formatter = ByteCountFormatter()
        formatter.countStyle = .memory
        formatter.allowedUnits = .useGB
        formatter.includesUnit = false
        return formatter.string(fromByteCount: Int64(clamping: bytes))
    }
}

/// Creating a GGUF context does not establish that it fits on the GPU.
/// Metal can report an allocation failure during the next decode, even
/// below the reported working-set recommendation. Probe each candidate
/// window with a full batch before accepting it.
/// The allocation is a delta from before the model: a previous model still
/// being freed can shrink it, so it may only ever turn a window down.
enum GGUFContextFitPolicy {
    enum Verdict: Equatable, Sendable {
        case fits
        /// `ownBytes`: Metal memory llama.cpp held for weights plus this context.
        case doesNotFit(ownBytes: UInt64?)
    }
    enum Check: Equatable, Sendable { case doesNotFit, probeDecode }

    /// Kept free under the limit even when the probe decode passes: what else
    /// holds GPU memory changes during a long run (failures were at most
    /// 92.5 MB under the limit). A window this close is not decoded at all.
    static let headroomBytes: UInt64 = 268_435_456
    /// A decode failure this close to the limit is called memory (part B).
    static let memoryNearLimitBytes: UInt64 = 1_073_741_824
    static let stepTokens = 1_024

    static func check(ownBytes: UInt64?, limitBytes: UInt64?) -> Check {
        guard let own = ownBytes, let limit = limitBytes, limit > headroomBytes else { return .probeDecode }
        return own > limit - headroomBytes ? .doesNotFit : .probeDecode
    }

    static func isNearLimit(ownBytes: UInt64?, limitBytes: UInt64?) -> Bool {
        guard let own = ownBytes, let limit = limitBytes, limit > 0 else { return true }
        return own > limit || limit - own <= memoryNearLimitBytes
    }

    /// llama.cpp's Metal allocation: now minus before the model. A delta below
    /// the expected Metal allocation can indicate memory freed by other work.
    static func ownBytes(allocatedNow: UInt64?, allocatedBefore: UInt64?, modelFileBytes: UInt64) -> UInt64? {
        guard let now = allocatedNow, let before = allocatedBefore, now > before,
              now - before >= modelFileBytes else { return nil }
        return now - before
    }

    /// The next smaller window after `tokens` did not fit, nil once `floor`
    /// itself failed. With a measurement it aims at the headroom line,
    /// counting the measured per-token cost over the weights (fixed buffers
    /// included, so the guess errs small); it always drops at least one step.
    static func nextTokens(after tokens: Int, ownBytes: UInt64?, baseBytes: UInt64?,
                           limitBytes: UInt64?, floor: Int) -> Int? {
        guard tokens > floor else { return nil }
        var next = tokens - max(stepTokens, tokens / 16)
        if let own = ownBytes, let base = baseBytes, let limit = limitBytes, own > base, tokens > 0 {
            let perToken = max(1, (own - base) / UInt64(tokens))
            let target = limit > headroomBytes ? limit - headroomBytes : 0
            let room = target > base ? target - base : 0
            next = min(next, Int(min(UInt64(Int.max), room / perToken)))
        }
        return max(floor, next / stepTokens * stepTokens)
    }

    /// Tries `start`, then smaller windows down to `floor`, until `attempt`
    /// (which creates the context and checks it) says it fits.
    static func fit(start: Int, floor: Int, baseBytes: UInt64?, limitBytes: UInt64?,
                    attempt: (Int) throws -> Verdict) throws -> Int {
        var tokens = start
        while true {
            guard case .doesNotFit(let own) = try attempt(tokens) else { return tokens }
            guard let next = nextTokens(after: tokens, ownBytes: own, baseBytes: baseBytes,
                                        limitBytes: limitBytes, floor: floor) else {
                throw GGUFRuntimeError.contextDoesNotFitGPU(tokens: tokens, neededBytes: own, limitBytes: limitBytes)
            }
            tokens = next
        }
    }

    /// Metal memory this process holds now; nil when no device answers.
    static func allocatedBytes() -> UInt64? {
        MTLCreateSystemDefaultDevice().map { UInt64($0.currentAllocatedSize) }
    }

    /// One decode of a full micro-batch (the largest graph a prompt runs),
    /// a sync, then one token whose decode reports an asynchronous GPU
    /// failure. The memory is cleared afterwards: the context is as fresh as
    /// before (same greedy tokens measured with and without this probe).
    static func probeDecodeSucceeds(context: OpaquePointer, model: OpaquePointer,
                                    cancellation: GGUFLoadCancellation) throws -> Bool {
        let count = Int32(max(1, min(llama_n_ubatch(context), llama_n_batch(context))))
        guard let batch = llama_batch_ext_init(context) else {
            throw GGUFRuntimeError.contextCreationFailed
        }
        defer { llama_batch_ext_free(batch) }
        defer { llama_memory_clear(llama_get_memory(context), true) }
        let bos = llama_vocab_bos(llama_model_get_vocab(model))
        let token = bos >= 0 ? bos : 0
        var results: [Int32] = []
        for (start, length) in [(Int32(0), count), (count, Int32(1))] {
            llama_batch_ext_clear(batch)
            for index in 0..<length {
                try ggufBatchAdd(batch, token: token, position: start + index, logits: index == length - 1 && length == 1)
            }
            results.append(llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch))
            llama_synchronize(context)
            try cancellation.check()
            if results.last != 0 { break }
        }
        guard let failed = results.first(where: { $0 != 0 }) else { return true }
        if failed == 2 { throw CancellationError() }
        // -1 (invalid batch) and 1 (no slot) are not memory answers.
        guard failed < -1 else { throw GGUFRuntimeError.decodeFailed(failed) }
        return false
    }
}

enum GGUFContextPreference {
    static let key = "gguf.contextTokens"
    static let automatic = 0
}

struct GGUFContextLayerShape: Equatable, Sendable {
    let headCountKV: Int
    let keyLength: Int
    let valueLength: Int
    /// A sliding-window layer: with reduced caches it keeps a fixed number of
    /// cells whatever the context.
    var isSliding = false
}

struct GGUFContextModelShape: Equatable, Sendable {
    let trainingContextTokens: Int
    let modelBytes: UInt64
    let layers: [GGUFContextLayerShape]
    /// `attention.sliding_window` when some layer slides and the runtime keeps
    /// that layer's cache reduced (`reducedSlidingWindowArchitectures`).
    var slidingWindowTokens: Int? = nil
    /// A sparse-attention indexer's own per-token cache beside the KV cache:
    /// Qwen4 keeps a raw and a pooled indexer key per token in each
    /// full-attention layer.
    var indexerBytesPerToken: UInt64 = 0
    /// `general.architecture`; only `qwen4exp` gets a window above 128K.
    var architecture: String? = nil
}

struct GGUFContextSizingResult: Equatable, Sendable {
    let selectedTokens: Int
    let estimatedKVBytes: UInt64
    let safeKVBytes: UInt64
    let wasAutomaticallyReduced: Bool
    /// The window is below the one asked for because Metal's working set
    /// holds no larger one beside these weights.
    var limitedByGPU = false
}

enum GGUFContextSizingPolicy {
    static let minimumContextTokens = 2_048
    static let maximumContextTokens = 131_072
    /// The window of `qwen4exp`, which declares 1M; `ModelLoadMemory.maximumContext`
    /// offers only what fits this Mac. Every other architecture keeps 128K.
    static let extendedContextTokens = ModelLoadMemory.extendedContextCeilingTokens

    static func contextCeiling(trainingContextTokens: Int, architecture: String?) -> Int {
        guard trainingContextTokens > ModelLoadMemory.standardContextCeilingTokens,
              let architecture = architecture?.lowercased(),
              ModelLoadMemory.extendedContextArchitectures.contains(architecture) else { return maximumContextTokens }
        return extendedContextTokens
    }
    static let minimumSystemReserveBytes: UInt64 = 8 * 1_073_741_824
    /// Automatic sizing stays conservative even on large-memory machines. A
    /// user can request a larger window explicitly when the full safe budget
    /// permits it.
    static let automaticKVLimitBytes: UInt64 = 8 * 1_073_741_824
    static let kvScalarBytes: UInt64 = 2
    /// Compute buffers beside weights and KV (Xortron measured 633 MiB).
    static let gpuComputeReserveBytes: UInt64 = 3 * 512 * 1_048_576

    static func select(
        shape: GGUFContextModelShape,
        physicalMemoryBytes: UInt64,
        requestedTokens: Int?,
        maximumKVBytes: UInt64? = nil,
        memoryPolicy: ModelMemoryPolicy? = nil,
        allowMemoryOvercommit: Bool = false,
        gpuWorkingSetBytes: UInt64? = nil
    ) throws -> GGUFContextSizingResult {
        guard shape.trainingContextTokens > 0,
              !shape.layers.isEmpty,
              shape.layers.allSatisfy({
                  $0.headCountKV > 0 && $0.keyLength > 0 && $0.valueLength > 0
              }),
              let layout = kvLayout(shape)
        else {
            throw GGUFRuntimeError.contextSizingMetadataUnavailable
        }

        let systemReserve = memoryPolicy?.reserve(physicalBytes: physicalMemoryBytes) ?? max(
            minimumSystemReserveBytes, physicalMemoryBytes / 4
        )
        let reservedBytes = shape.modelBytes.addingReportingOverflow(
            systemReserve
        )
        guard !reservedBytes.overflow else {
            throw GGUFRuntimeError.contextSizingMetadataUnavailable
        }
        let fullSafeKVBytes = physicalMemoryBytes > reservedBytes.partialValue
            ? physicalMemoryBytes - reservedBytes.partialValue
            : 0
        // A managed engine receives its own share of the aggregate process
        // reservation. Nil preserves the existing single-engine calculation;
        // a populated zero ceiling refuses allocation rather than falling back.
        // "Load anyway" may overcommit system memory, never the GPU: weights,
        // KV and compute buffers must fit Metal's working set, or the first
        // decode fails (Xortron at 131,072 tokens on 32 GB, ).
        let gpuKVBytes = gpuWorkingSetBytes.map { limit -> UInt64 in
            let used = shape.modelBytes.addingReportingOverflow(gpuComputeReserveBytes)
            return !used.overflow && limit > used.partialValue ? limit - used.partialValue : 0
        } ?? UInt64.max
        if let limit = gpuWorkingSetBytes, layout.maximumTokens(withinBytes: gpuKVBytes) < minimumContextTokens {
            // Every path below would refuse too, but with advice to shrink a
            // context that cannot help: the weights alone leave no window.
            let base = shape.modelBytes.addingReportingOverflow(gpuComputeReserveBytes)
            let needed = base.partialValue.addingReportingOverflow(
                estimatedKVBytes(tokens: minimumContextTokens, layout: layout))
            throw GGUFRuntimeError.modelDoesNotFitGPU(
                neededBytes: base.overflow || needed.overflow ? .max : needed.partialValue, limitBytes: limit)
        }
        let systemKVBytes = allowMemoryOvercommit && maximumKVBytes == nil ? UInt64.max : fullSafeKVBytes
        let allowedKVBytes = min(systemKVBytes, gpuKVBytes)
        let boundedKVBytes = maximumKVBytes.map { min(allowedKVBytes, $0) }
            ?? allowedKVBytes
        let safeKVBytes = requestedTokens == nil
            ? min(boundedKVBytes, automaticKVLimitBytes)
            : boundedKVBytes
        let maximumByMemory = layout.maximumTokens(withinBytes: safeKVBytes)
        let modelMaximum = min(
            max(minimumContextTokens, shape.trainingContextTokens),
            contextCeiling(trainingContextTokens: shape.trainingContextTokens, architecture: shape.architecture)
        )

        let selectedTokens: Int
        if let requestedTokens, requestedTokens > 0 {
            let boundedRequest = min(requestedTokens, modelMaximum)
            guard boundedRequest >= minimumContextTokens else {
                throw GGUFRuntimeError.contextMemoryBudgetExceeded(
                    requestedTokens: requestedTokens,
                    estimatedBytes: estimatedKVBytes(
                        tokens: requestedTokens,
                        layout: layout
                    ),
                    availableBytes: safeKVBytes
                )
            }
            let estimatedBytes = estimatedKVBytes(
                tokens: boundedRequest,
                layout: layout
            )
            if boundedRequest > maximumByMemory, allowMemoryOvercommit, maximumKVBytes == nil,
               maximumByMemory >= minimumContextTokens {
                // The person chose to load anyway; the largest window this
                // GPU holds is the useful answer, not a decode failure.
                selectedTokens = maximumByMemory / minimumContextTokens * minimumContextTokens
                return GGUFContextSizingResult(selectedTokens: selectedTokens,
                    estimatedKVBytes: estimatedKVBytes(tokens: selectedTokens, layout: layout),
                    safeKVBytes: safeKVBytes, wasAutomaticallyReduced: true, limitedByGPU: true)
            }
            guard boundedRequest <= maximumByMemory else {
                throw GGUFRuntimeError.contextMemoryBudgetExceeded(
                    requestedTokens: boundedRequest,
                    estimatedBytes: estimatedBytes,
                    availableBytes: safeKVBytes
                )
            }
            selectedTokens = boundedRequest
        } else {
            let safeMaximum = min(modelMaximum, maximumByMemory)
            guard safeMaximum >= minimumContextTokens else {
                throw GGUFRuntimeError.contextMemoryBudgetExceeded(
                    requestedTokens: minimumContextTokens,
                    estimatedBytes: estimatedKVBytes(
                        tokens: minimumContextTokens,
                        layout: layout
                    ),
                    availableBytes: safeKVBytes
                )
            }
            // Context allocation accepts non-power-of-two windows. Round down
            // inside the same memory ceiling instead of discarding up to half
            // the already reserved KV budget.
            selectedTokens = safeMaximum / minimumContextTokens * minimumContextTokens
        }

        return GGUFContextSizingResult(
            selectedTokens: selectedTokens,
            estimatedKVBytes: estimatedKVBytes(
                tokens: selectedTokens,
                layout: layout
            ),
            safeKVBytes: safeKVBytes,
            wasAutomaticallyReduced: requestedTokens == nil
                && selectedTokens < modelMaximum,
            // The automatic window stopped below the model's own because
            // Metal's room was the smallest of the bounds.
            limitedByGPU: requestedTokens == nil && selectedTokens < modelMaximum
                && gpuKVBytes < min(systemKVBytes, maximumKVBytes ?? .max, automaticKVLimitBytes)
        )
    }

    static func estimatedKVBytesPerToken(
        _ layers: [GGUFContextLayerShape]
    ) -> UInt64? {
        var total: UInt64 = 0
        for layer in layers {
            let dimensions = UInt64(layer.keyLength + layer.valueLength)
            let (headsAndDimensions, firstOverflow) = UInt64(layer.headCountKV)
                .multipliedReportingOverflow(by: dimensions)
            let (layerBytes, secondOverflow) = headsAndDimensions
                .multipliedReportingOverflow(by: kvScalarBytes)
            let (newTotal, sumOverflow) = total.addingReportingOverflow(layerBytes)
            guard !firstOverflow, !secondOverflow, !sumOverflow else { return nil }
            total = newTotal
        }
        return total > 0 ? total : nil
    }

    private static func estimatedKVBytes(
        tokens: Int,
        layout: KVLayout
    ) -> UInt64 {
        layout.bytes(tokens: tokens)
    }

    /// The micro-batch the runtime decodes with (`n_ubatch`).
    static let decodeMicroBatchTokens = 512

    /// Cells llama.cpp gives a reduced sliding-window cache: the window plus
    /// one micro-batch, padded to 256, never more than the context (1,536
    /// for a 1,024-token window, measured on Inkling-2-Mini and gemma-4-12B).
    static func slidingCacheCells(window: Int, contextTokens: Int) -> Int {
        min(max(0, contextTokens), (window + decodeMicroBatchTokens + 255) / 256 * 256)
    }

    /// KV bytes: full-attention layers per token, sliding-window layers per
    /// cell of their reduced cache. Without a known window every layer
    /// counts per token, as before.
    struct KVLayout: Equatable, Sendable {
        let perToken: UInt64
        let slidingPerCell: UInt64
        let slidingWindow: Int?

        func bytes(tokens: Int) -> UInt64 {
            let cells = slidingWindow.map { GGUFContextSizingPolicy.slidingCacheCells(window: $0, contextTokens: tokens) } ?? 0
            let full = UInt64(max(0, tokens)).multipliedReportingOverflow(by: perToken)
            let sliding = UInt64(cells).multipliedReportingOverflow(by: slidingPerCell)
            let total = full.partialValue.addingReportingOverflow(sliding.partialValue)
            return full.overflow || sliding.overflow || total.overflow ? UInt64.max : total.partialValue
        }

        /// The sliding part at its largest: what a window above it adds nothing to.
        var fixedBytes: UInt64 {
            guard let window = slidingWindow else { return 0 }
            let result = UInt64(GGUFContextSizingPolicy.slidingCacheCells(window: window, contextTokens: .max))
                .multipliedReportingOverflow(by: slidingPerCell)
            return result.overflow ? .max : result.partialValue
        }

        func maximumTokens(withinBytes budget: UInt64) -> Int {
            guard budget > fixedBytes else { return 0 }
            guard perToken > 0 else { return Int.max }
            return Int(min(UInt64(Int.max), (budget - fixedBytes) / perToken))
        }
    }

    static func kvLayout(_ shape: GGUFContextModelShape) -> KVLayout? {
        func withIndexer(_ perToken: UInt64) -> UInt64? {
            let total = perToken.addingReportingOverflow(shape.indexerBytesPerToken)
            return total.overflow ? nil : total.partialValue
        }
        guard let window = shape.slidingWindowTokens, window > 0,
              shape.layers.contains(where: \.isSliding) else {
            return estimatedKVBytesPerToken(shape.layers).flatMap(withIndexer)
                .map { .init(perToken: $0, slidingPerCell: 0, slidingWindow: nil) }
        }
        let full = shape.layers.filter { !$0.isSliding }, sliding = shape.layers.filter(\.isSliding)
        guard let perCell = estimatedKVBytesPerToken(sliding) else { return nil }
        let perToken = full.isEmpty ? 0 : estimatedKVBytesPerToken(full)
        guard let perToken, let total = withIndexer(perToken) else { return nil }
        return .init(perToken: total, slidingPerCell: perCell, slidingWindow: window)
    }

    /// llama.cpp's Qwen4 indexer cache (`llama_memory_hybrid_idx`): one key
    /// head per full-attention layer, its row the raw key and the pooled key
    /// side by side, at the KV cache's scalar size.
    static func indexerBytesPerToken(architecture: String, keyLength: Int?, compressRatios: [UInt32]?,
                                     fullAttentionLayers: Int) -> UInt64 {
        guard architecture == "qwen4exp", let keyLength, keyLength > 0, fullAttentionLayers > 0 else { return 0 }
        let pooled = compressRatios?.contains { $0 > 1 } ?? false
        let row = UInt64(keyLength) * (pooled ? 2 : 1) * kvScalarBytes
        let total = row.multipliedReportingOverflow(by: UInt64(fullAttentionLayers))
        return total.overflow ? 0 : total.partialValue
    }

}

enum GGUFContextMetadataReader {
    // Scalar geometry expands into one entry per layer just like array-valued
    // metadata. Enforce the same bound before any repeated allocation.
    static let maximumLayerCount = 4_096

    static func shape(
        modelURL: URL,
        model: OpaquePointer?
    ) throws -> GGUFContextModelShape {
        let validated = try GGUFValidatedMetadata.read(at: modelURL)
        return try shape(validated: validated, model: model)
    }

    static func shape(validated: GGUFValidatedMetadata, model: OpaquePointer?,
                      residentModelBytes: UInt64? = nil) throws -> GGUFContextModelShape {
        let metadata = try validated.nativeContext()
        defer { gguf_free(metadata) }

        guard let architecture = stringValue(
            "general.architecture",
            in: metadata
        ) else {
            throw GGUFRuntimeError.contextSizingMetadataUnavailable
        }

        let layerCount = intValue("\(architecture).block_count", in: metadata)
            ?? model.map { Int(llama_model_n_layer($0)) } ?? 0
        let trainingContext = intValue(
            "\(architecture).context_length",
            in: metadata
        ) ?? model.map { Int(llama_model_n_ctx_train($0)) } ?? 0
        guard layerCount > 0, layerCount <= maximumLayerCount, trainingContext > 0 else {
            throw GGUFRuntimeError.contextSizingMetadataUnavailable
        }

        let headCounts = normalizedLayerValues(
            values: unsigned32Values(
                "\(architecture).attention.head_count_kv",
                in: metadata
            ),
            layerCount: layerCount,
            fallback: model.map { Int(llama_model_n_head_kv($0)) } ?? intValue("\(architecture).attention.head_count", in: metadata) ?? 0
        )
        let fallbackHeadDimension: Int = {
            let headCount = model.map { Int(llama_model_n_head($0)) } ?? intValue("\(architecture).attention.head_count", in: metadata) ?? 0
            guard headCount > 0 else { return 0 }
            let embedding = model.map { Int(llama_model_n_embd($0)) } ?? intValue("\(architecture).embedding_length", in: metadata) ?? 0
            return embedding / headCount
        }()
        let keyLengths = normalizedLayerValues(
            values: unsigned32Values(
                "\(architecture).attention.key_length",
                in: metadata
            ),
            layerCount: layerCount,
            fallback: fallbackHeadDimension
        )
        let valueLengths = normalizedLayerValues(
            values: unsigned32Values(
                "\(architecture).attention.value_length",
                in: metadata
            ),
            layerCount: layerCount,
            fallback: fallbackHeadDimension
        )
        let slidingLayers = slidingLayerValues(
            "\(architecture).attention.sliding_window_pattern",
            in: metadata, layerCount: layerCount
        )
        let slidingKeyLengths = normalizedLayerValues(
            values: unsigned32Values("\(architecture).attention.key_length_swa", in: metadata),
            layerCount: layerCount, fallback: 0
        )
        let slidingValueLengths = normalizedLayerValues(
            values: unsigned32Values("\(architecture).attention.value_length_swa", in: metadata),
            layerCount: layerCount, fallback: 0
        )
        let fullAttentionInterval = min(layerCount,
            intValue("\(architecture).full_attention_interval", in: metadata) ?? 1)
        guard headCounts.count == layerCount,
              keyLengths.count == layerCount,
              valueLengths.count == layerCount
        else {
            throw GGUFRuntimeError.contextSizingMetadataUnavailable
        }

        let weightBytes = residentModelBytes ?? GGUFLoadPolicy.residentWeightBytes(
            model.map { llama_model_size($0) } ?? UInt64(max(0, validated.identity.size)),
            mappedEmbeddingBytes: GGUFLoadPolicy.mappedEmbeddingBytes(
                architecture: architecture, tableBytes: validated.perLayerEmbeddingBytes))
        var shape = GGUFContextModelShape(
            trainingContextTokens: trainingContext,
            modelBytes: weightBytes,
            layers: cacheSlots(layerCount: layerCount, loopStart: intValue("\(architecture).loop.start", in: metadata),
                               loopEnd: intValue("\(architecture).loop.end", in: metadata),
                               loopCount: intValue("\(architecture).loop.count", in: metadata)).compactMap { index in
                // Hybrid models (Qwen3.5, Qwen3-Next) keep KV only in every
                // Nth layer; the rest are recurrent. Counting every layer made
                // Xortron's window four times too small.
                guard fullAttentionInterval <= 1 || (index + 1) % fullAttentionInterval == 0 else { return nil }
                // Sliding layers use their own head dimensions (Gemma) and,
                // with reduced caches, a fixed number of cells (`kvLayout`).
                let isSliding = slidingLayers?[index] == true
                let keyLength = isSliding && slidingKeyLengths.count == layerCount && slidingKeyLengths[index] > 0
                    ? slidingKeyLengths[index] : keyLengths[index]
                let valueLength = isSliding && slidingValueLengths.count == layerCount && slidingValueLengths[index] > 0
                    ? slidingValueLengths[index] : valueLengths[index]
                return GGUFContextLayerShape(
                    headCountKV: headCounts[index],
                    keyLength: keyLength,
                    valueLength: valueLength,
                    isSliding: isSliding
                )
            },
            slidingWindowTokens: slidingLayers?.contains(true) == true
                && !GGUFTextPrefixReusePolicy.keepsFullSlidingWindowCache(architecture: architecture)
                ? intValue("\(architecture).attention.sliding_window", in: metadata).flatMap { $0 > 0 ? $0 : nil } : nil
        )
        shape.architecture = architecture
        shape.indexerBytesPerToken = GGUFContextSizingPolicy.indexerBytesPerToken(
            architecture: architecture,
            keyLength: intValue("\(architecture).attention.indexer.key_length", in: metadata),
            compressRatios: unsigned32Values("\(architecture).attention.compress_ratios", in: metadata),
            fullAttentionLayers: shape.layers.filter { !$0.isSliding }.count)
        return shape
    }

    private static func stringValue(
        _ key: String,
        in context: OpaquePointer
    ) -> String? {
        let index = key.withCString { gguf_find_key(context, $0) }
        guard index >= 0,
              gguf_get_kv_type(context, index) == GGUF_TYPE_STRING,
              let value = gguf_get_val_str(context, index)
        else { return nil }
        return String(cString: value)
    }

    private static func intValue(
        _ key: String,
        in context: OpaquePointer
    ) -> Int? {
        guard let value = unsigned32Values(key, in: context)?.first else {
            return nil
        }
        return Int(exactly: value)
    }

    /// The physical layer behind every KV cache slot. A looped core
    /// (`inkling2_loop`: layers [start, end) run `count` times) shares its
    /// weights, but llama.cpp gives each further pass its own KV cache slots,
    /// so Inkling-2-Mini keeps 48 caches for 24 layers. Counting the 24 alone
    /// allowed a window that needed twice the memory the budget had checked.
    static func cacheSlots(layerCount: Int, loopStart: Int?, loopEnd: Int?, loopCount: Int?) -> [Int] {
        let physical = Array(0..<layerCount)
        guard let start = loopStart, let end = loopEnd, let count = loopCount,
              0 < start, start < end, end <= layerCount, count >= 2 else { return physical }
        let extra = (count - 1) * (end - start)
        guard layerCount + extra <= maximumLayerCount else { return physical }
        return physical + (0..<extra).map { start + $0 % (end - start) }
    }

    static func unsigned32Values(
        _ key: String,
        in context: OpaquePointer
    ) -> [UInt32]? {
        let index = key.withCString { gguf_find_key(context, $0) }
        guard index >= 0 else { return nil }
        switch gguf_get_kv_type(context, index) {
        case GGUF_TYPE_UINT32:
            return [gguf_get_val_u32(context, index)]
        case GGUF_TYPE_INT32:
            return UInt32(exactly: gguf_get_val_i32(context, index)).map { [$0] }
        case GGUF_TYPE_ARRAY:
            guard let data = gguf_get_arr_data(context, index)
            else { return nil }
            let count = gguf_get_arr_n(context, index)
            guard count <= 4096 else { return nil }
            switch gguf_get_arr_type(context, index) {
            case GGUF_TYPE_UINT32:
                let values = data.assumingMemoryBound(to: UInt32.self)
                return (0..<count).map { values[$0] }
            case GGUF_TYPE_INT32:
                // Gemma packages declare per-layer heads as signed integers.
                // Falling back to the model's largest head count overstates
                // KV allocation for the global-attention layers.
                let values = data.assumingMemoryBound(to: Int32.self)
                return nonnegativeValues((0..<count).map { values[$0] })
            default: return nil
            }
        default:
            return nil
        }
    }

    static func nonnegativeValues(_ values: [Int32]) -> [UInt32]? {
        let result = values.compactMap(UInt32.init(exactly:))
        return result.count == values.count ? result : nil
    }

    private static func slidingLayerValues(
        _ key: String,
        in context: OpaquePointer,
        layerCount: Int
    ) -> [Bool]? {
        let index = key.withCString { gguf_find_key(context, $0) }
        guard index >= 0, layerCount <= 4096,
              gguf_get_kv_type(context, index) == GGUF_TYPE_ARRAY,
              gguf_get_arr_type(context, index) == GGUF_TYPE_BOOL,
              gguf_get_arr_n(context, index) == layerCount,
              let data = gguf_get_arr_data(context, index) else { return nil }
        // GGUF exposes boolean arrays as one byte per element on every platform.
        let values = data.assumingMemoryBound(to: UInt8.self)
        guard (0..<layerCount).allSatisfy({ values[$0] <= 1 }) else { return nil }
        return (0..<layerCount).map { values[$0] != 0 }
    }

    private static func normalizedLayerValues(
        values: [UInt32]?,
        layerCount: Int,
        fallback: Int
    ) -> [Int] {
        if let values, values.count == layerCount {
            return values.compactMap(Int.init(exactly:))
        }
        if let value = values?.first, values?.count == 1,
           let exact = Int(exactly: value) {
            return Array(repeating: exact, count: layerCount)
        }
        guard fallback > 0 else { return [] }
        return Array(repeating: fallback, count: layerCount)
    }
}

private func ggufBatchAdd(
    _ batch: OpaquePointer,
    token: llama_token,
    position: llama_pos,
    logits: Bool
) throws {
    let index = llama_batch_ext_add_token(batch, 0, token)
    var position = position
    guard index >= 0, llama_batch_ext_set_pos(batch, index, &position),
          llama_batch_ext_set_output_logits(batch, index, logits) else {
        throw GGUFRuntimeError.decodeFailed(-1)
    }
}

/// `llama_process` accepts at most `llama_n_batch(context)` logical tokens per
/// call even when the KV context is much larger. Keep prompt ingestion split
/// on that boundary so a valid long-context prompt cannot trip llama.cpp's
/// process-fatal batch assertion.
enum GGUFDecodeBatchPlan {
    static func ranges(
        tokenCount: Int,
        maximumBatchTokens: Int
    ) -> [Range<Int>] {
        guard tokenCount > 0, maximumBatchTokens > 0 else { return [] }
        var ranges: [Range<Int>] = []
        ranges.reserveCapacity(
            (tokenCount + maximumBatchTokens - 1) / maximumBatchTokens
        )
        var lowerBound = 0
        while lowerBound < tokenCount {
            let upperBound = min(tokenCount, lowerBound + maximumBatchTokens)
            ranges.append(lowerBound..<upperBound)
            lowerBound = upperBound
        }
        return ranges
    }
}

/// The partial state llama.cpp saves for sequence 0 with
/// `LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY`: reduced sliding-window positions
/// and recurrent state. The full-attention prefix stays in memory.
struct GGUFPromptCheckpoint: Sendable {
    let tokenCount: Int
    let data: Data
    private static let partial = llama_state_seq_flags(LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)

    /// Prompt tokens re-decoded after a restore: room for a generation prompt
    /// the next pass renders differently (gemma: 4 tokens).
    static let marginTokens = 32

    /// Where a prompt's checkpoint is taken; nil for a prompt too short.
    static func position(promptTokens: Int) -> Int? {
        promptTokens > marginTokens ? promptTokens - marginTokens : nil
    }

    static func save(context: OpaquePointer, tokenCount: Int) -> Self? {
        let size = llama_state_seq_get_size_ext(context, 0, partial)
        guard size > 0, tokenCount > 0 else { return nil }
        var data = Data(count: size)
        let copied = data.withUnsafeMutableBytes { bytes in
            llama_state_seq_get_data_ext(context, bytes.bindMemory(to: UInt8.self).baseAddress, size, 0, partial)
        }
        return copied == size ? Self(tokenCount: tokenCount, data: data) : nil
    }

    /// Restores the saved caches, then removes every later position of the
    /// full-attention cache: the state is the one at the end of that prompt.
    func restore(context: OpaquePointer) -> Bool {
        let read = data.withUnsafeBytes { bytes in
            llama_state_seq_set_data_ext(context, bytes.bindMemory(to: UInt8.self).baseAddress, data.count, 0, Self.partial)
        }
        let memory = llama_get_memory(context)
        guard read == data.count, llama_memory_seq_rm(memory, 0, Int32(tokenCount), -1) else { return false }
        return llama_memory_seq_pos_max(memory, 0) == Int32(tokenCount - 1)
    }
}

struct GGUFTextPrefixReusePlan: Equatable, Sendable {
    let retainedTokenCount: Int
    let decodeStartIndex: Int

    var attemptsReuse: Bool { retainedTokenCount > 0 }

    static let cold = GGUFTextPrefixReusePlan(
        retainedTokenCount: 0,
        decodeStartIndex: 0
    )
}

/// Conservative llama.cpp KV reuse for a text prompt that extends what the
/// cache already holds. On by default: the follow-up canary on
/// gemma-4-12B gave identical answers at temperature 0 and a 0.8 s first chunk
/// instead of 12-13 s. `LLMINI_GGUF_KV_REUSE=0`
/// turns it off; any trim or decode inconsistency still falls back to a cold
/// prefill.
enum GGUFTextPrefixReusePolicy {
    static let isEnabled = ProcessInfo.processInfo
        .environment["LLMINI_GGUF_KV_REUSE"] != "0"

    /// Families whose sliding-window layers keep only their window, as
    /// llama-server (and Bionic) do by default. This list alone decides
    /// the cache mode; whether a cache may be trimmed or checkpointed is
    /// `GGUFCacheReuseRule`'s business (recurrent: continue only).
    /// - gemma4: the same greedy tokens as with full caches (probe), and a
    ///   continued or restored cache gives the cold replies (product run).
    /// - not inkling2_loop: with reduced caches its logits differ from
    ///   full caches after the first dropped cell (position 1,536), and in the
    ///   product an Agent pass that continued a 3,184-token reduced cache gave
    ///   another reply than the same prompt cold. Adding it is one line here.
    static let reducedSlidingWindowArchitectures: Set<String> = ["gemma4"]

    /// Whether llama.cpp keeps the full cache of sliding-window layers.
    static func keepsFullSlidingWindowCache(architecture: String?) -> Bool {
        !(architecture.map(reducedSlidingWindowArchitectures.contains) ?? false)
    }

    /// `general.architecture` of a loaded model.
    static func architecture(of model: OpaquePointer) -> String? {
        var buffer = [CChar](repeating: 0, count: 128)
        let length = llama_model_meta_val_str(model, "general.architecture", &buffer, buffer.count)
        guard length > 0, Int(length) < buffer.count else { return nil }
        return String(cString: buffer)
    }

    /// `extendsOnly`: the model keeps a recurrent state (Inkling 2's short
    /// convolutions), which llama.cpp cannot rewind. Its cache is reused only
    /// when the new prompt continues exactly where the cache ends — an Agent
    /// pass appends the previous output and the tool result — and nothing has
    /// to be removed; any other prompt is evaluated cold, as before.
    static func plan(
        cachedEvaluatedTokens: [llama_token],
        promptTokens: [llama_token],
        enabled: Bool,
        supported: Bool,
        sameEpoch: Bool,
        extendsOnly: Bool = false
    ) -> GGUFTextPrefixReusePlan {
        guard enabled,
              supported,
              sameEpoch,
              !cachedEvaluatedTokens.isEmpty,
              promptTokens.count > 1
        else { return .cold }

        let commonPrefix = GGUFPrefixTrace.commonPrefixLength(
            cachedEvaluatedTokens,
            promptTokens
        )
        // Re-decode at least the prompt's final token. When the new prompt is
        // entirely contained in the old cache, this guarantees fresh logits
        // for the exact new end position instead of sampling from stale logits.
        let retained = min(commonPrefix, promptTokens.count - 1)
        guard retained > 0 else { return .cold }
        guard !extendsOnly || retained == cachedEvaluatedTokens.count else { return .cold }
        return GGUFTextPrefixReusePlan(
            retainedTokenCount: retained,
            decodeStartIndex: retained
        )
    }
}

/// What the next text prompt keeps of the cache when sliding-window caches are
/// reduced to their window (proven on the probe with Inkling-2-Mini and
/// gemma-4-12B: every accepted case gives the cold run's greedy tokens).
enum GGUFCacheReuseRule {
    enum Action: Equatable, Sendable {
        case cold
        /// Keep this many evaluated tokens, removing any tail, and decode on.
        case keep(Int)
        /// Restore the sliding-window and recurrent caches saved at the end of
        /// the previous prompt (this many tokens), remove the rest, decode on.
        case restoreCheckpoint(Int)
    }

    /// Recurrent states continued exactly where the cache ends (nothing is
    /// removed or rewound): Inkling's tool loop and Qwen4's hybrid cache,
    /// whose n-gram embedding reads its predecessors from the kept cells.
    static func continuesRecurrentState(architecture: String?, inklingProtocol: Bool) -> Bool {
        inklingProtocol || architecture == "qwen4exp"
    }

    /// Only the hybrid architecture measured against a cold Agent prefill.
    static func allowsRecurrentCheckpoint(architecture: String?, inklingProtocol: Bool) -> Bool {
        architecture == "qwen35" && !inklingProtocol
    }

    /// Removing everything from `keep` on is exact when the cache still holds
    /// every position the window of position `keep` reads (keys after
    /// `keep − window`): a full cache starts at 0; a reduced sliding-window
    /// cache must start at `keep − window + 1` or earlier. Probe, gemma-4-12B,
    /// 4,600 cached tokens (cache from 3,064): trims of 4 / 256 / 512 / 513
    /// tokens gave the cold tokens, 600 and 1,024 did not; an emptied
    /// sequence (`positionMin` −1) is never kept.
    static func trimIsExact(keep: Int, positionMin: Int, slidingWindow: Int?) -> Bool {
        guard keep > 0, positionMin >= 0 else { return false }
        guard let window = slidingWindow, window > 0 else { return positionMin == 0 }
        return positionMin <= max(0, keep - window + 1)
    }

    /// A recurrent state can continue at the cache end. A rewind needs a
    /// checkpoint within the known common prefix.
    static func action(plan: GGUFTextPrefixReusePlan, cachedTokens: Int, recurrent: Bool, positionMin: Int,
                       slidingWindow: Int?, checkpointTokens: Int?, allowRecurrentCheckpoint: Bool = false) -> Action {
        guard plan.attemptsReuse else { return .cold }
        let keep = plan.retainedTokenCount
        if keep == cachedTokens { return .keep(keep) }
        if !recurrent, trimIsExact(keep: keep, positionMin: positionMin, slidingWindow: slidingWindow) {
            return .keep(keep)
        }
        guard !recurrent || allowRecurrentCheckpoint else { return .cold }
        if let checkpoint = checkpointTokens, checkpoint > 0, checkpoint <= keep { return .restoreCheckpoint(checkpoint) }
        return .cold
    }
}

#if DEBUG
/// One observation of how much of a pass's prompt the previous pass had already
/// decoded into the llama.cpp KV cache. The trace is passive; when experimental
/// reuse is disabled, the cache is still cleared exactly as before.
///
/// Two separate common-prefix lengths matter and answer different questions.
/// `commonPrefixWithPreviousPrompt` is how much of the *rendered prompt* is
/// stable, which is what the transcript policy controls.
/// `commonPrefixWithPreviousEvaluated` is how much of everything actually
/// present in the cache — the previous prompt plus the tokens generated on top
/// of it — a `llama_memory_seq_rm` could keep, which is the number any reuse
/// design would have to live with.
struct GGUFPrefixTraceRecord: Sendable {
    let passIndex: Int
    let previousPromptTokens: Int
    let previousEvaluatedTokens: Int
    let newPromptTokens: Int
    let commonPrefixWithPreviousPrompt: Int
    let commonPrefixWithPreviousEvaluated: Int
    let multimodal: Bool

    var line: String {
        """
        pass=\(passIndex) prevPrompt=\(previousPromptTokens) \
        prevEvaluated=\(previousEvaluatedTokens) new=\(newPromptTokens) \
        lcpPrompt=\(commonPrefixWithPreviousPrompt) \
        lcpEvaluated=\(commonPrefixWithPreviousEvaluated) \
        multimodal=\(multimodal)
        """
    }
}

#endif

/// Research-only sink for `GGUFPrefixTraceRecord`. Off unless
/// `LLMINI_GGUF_PREFIX_TRACE=1` is in the environment, so a normal app run
/// retains nothing and behaves exactly as before.
enum GGUFPrefixTrace {
#if DEBUG
    private static let lock = NSLock()
    nonisolated(unsafe) private static var records: [GGUFPrefixTraceRecord] = []

    static let isEnabled = ProcessInfo.processInfo
        .environment["LLMINI_GGUF_PREFIX_TRACE"] == "1"

    static func record(_ record: GGUFPrefixTraceRecord) {
        lock.lock()
        defer { lock.unlock() }
        records.append(record)
    }

    static func snapshot() -> [GGUFPrefixTraceRecord] {
        lock.lock()
        defer { lock.unlock() }
        return records
    }

    static func reset() {
        lock.lock()
        defer { lock.unlock() }
        records.removeAll()
    }

#else
    static let isEnabled = false
#endif

    static func commonPrefixLength(_ lhs: [llama_token], _ rhs: [llama_token]) -> Int {
        var index = 0
        let limit = min(lhs.count, rhs.count)
        while index < limit, lhs[index] == rhs[index] {
            index += 1
        }
        return index
    }
}

/// Evaluates borrowed multimodal chunks serially without suspending the runtime.
/// Cancellation is observable between chunks, not inside one native evaluation.
enum GGUFMultimodalChunkEvaluator {
    static func evaluate(
        chunkCount: Int,
        initialPosition: Int32 = 0,
        logitsLast: Bool = true,
        decode: (Int, Int32, Bool, inout Int32) -> Int32
    ) throws -> Int32 {
        try Task.checkCancellation()
        guard chunkCount >= 0 else {
            throw GGUFRuntimeError.decodeFailed(-1)
        }
        var position = initialPosition
        for index in 0..<chunkCount {
            try Task.checkCancellation()
            let chunkStart = position
            // The pinned text-chunk helper increments this output in place;
            // image chunks return their actual positional span instead.
            var nextPosition = chunkStart
            let result = decode(
                index, chunkStart, logitsLast && index == chunkCount - 1,
                &nextPosition
            )
            guard result == 0 else {
                throw GGUFRuntimeError.decodeFailed(result)
            }
            try Task.checkCancellation()
            position = nextPosition
        }
        return position
    }
}

private final class GGUFPreparedMultimodalPrompt {
    let chunks: OpaquePointer
    let bitmaps: [OpaquePointer]
    let tokenCount: Int
    let positionCount: Int32

    init(
        chunks: OpaquePointer,
        bitmaps: [OpaquePointer],
        tokenCount: Int,
        positionCount: Int32
    ) {
        self.chunks = chunks
        self.bitmaps = bitmaps
        self.tokenCount = tokenCount
        self.positionCount = positionCount
    }

    deinit {
        mtmd_input_chunks_free(chunks)
        for bitmap in bitmaps {
            mtmd_bitmap_free(bitmap)
        }
    }
}

private struct GGUFPreparedPrompt {
#if DEBUG
    var realCompactFormattedPromptForTesting: String? = nil
#endif
    let tokens: [llama_token]
    let multimodal: GGUFPreparedMultimodalPrompt?
    let promptTokenCount: Int
    let outputLimit: Int
    /// The end of the rendered prompt; tells whether it opens reasoning.
    var renderedSuffix = ""
    var inspectionRendered: String? = nil
    var inspectionMarker: String? = nil
}

/// A short-lived set of uniformly sampled JPEG frames held only in RAM.
struct GGUFVideoFrames: Sendable {
    let frameData: [Data]
    let sourceVideoCount: Int
}

enum GGUFVideoFrameExtractor {
    static let maximumFramesPerVideo = 8
    static let maximumFramesPerMessage = 16
    static let targetSecondsPerFrame = 5.0
    static let maximumPixelDimension = 1_536

    static func frameCounts(for durations: [Double]) -> [Int] {
        guard !durations.isEmpty else { return [] }
        var counts = durations.map { duration in
            let safeDuration = duration.isFinite ? max(0, duration) : 0
            return min(
                maximumFramesPerVideo,
                max(1, Int(ceil(safeDuration / targetSecondsPerFrame)))
            )
        }
        while counts.reduce(0, +) > maximumFramesPerMessage {
            guard let index = counts.indices
                .filter({ counts[$0] > 1 })
                .max(by: { counts[$0] < counts[$1] })
            else { break }
            counts[index] -= 1
        }
        return counts
    }

    static func timestamps(duration: Double, frameCount: Int) -> [Double] {
        guard duration.isFinite, duration > 0, frameCount > 0 else { return [] }
        return (0..<frameCount).map { index in
            duration * (Double(index) + 0.5) / Double(frameCount)
        }
    }

    static func extract(from videoURLs: [URL]) async throws -> GGUFVideoFrames {
        guard !videoURLs.isEmpty else {
            return GGUFVideoFrames(frameData: [], sourceVideoCount: 0)
        }
        try Task.checkCancellation()
        // Enforce the same source limits for direct runtime calls as the
        // composer. AVFoundation decodes selected frames from the URL; the
        // source container is never copied into a Data buffer here.
        guard videoURLs.allSatisfy({
            $0.isFileURL && ($0.host == nil || $0.host == "" || $0.host == "localhost")
        }), try await AttachmentPolicy.validationError(images: [], videos: videoURLs, documents: []) == nil else {
            throw GGUFRuntimeError.videoFrameExtractionFailed(videoURLs[0].lastPathComponent)
        }

        var assets: [AVURLAsset] = []
        var durations: [Double] = []
        for url in videoURLs {
            try Task.checkCancellation()
            let asset = AVURLAsset(
                url: url,
                options: [AVURLAssetPreferPreciseDurationAndTimingKey: false]
            )
            let duration = try await asset.load(.duration).seconds
            guard duration.isFinite, duration > 0 else {
                throw GGUFRuntimeError.videoFrameExtractionFailed(url.lastPathComponent)
            }
            assets.append(asset)
            durations.append(duration)
        }

        do {
            let counts = frameCounts(for: durations)
            var output: [Data] = []
            output.reserveCapacity(counts.reduce(0, +))
            for (videoIndex, asset) in assets.enumerated() {
                let generator = AVAssetImageGenerator(asset: asset)
                generator.appliesPreferredTrackTransform = true
                generator.maximumSize = CGSize(
                    width: maximumPixelDimension,
                    height: maximumPixelDimension
                )
                generator.requestedTimeToleranceBefore = .positiveInfinity
                generator.requestedTimeToleranceAfter = .positiveInfinity
                for (_, seconds) in timestamps(
                    duration: durations[videoIndex],
                    frameCount: counts[videoIndex]
                ).enumerated() {
                    try Task.checkCancellation()
                    let (image, _) = try await generator.image(
                        at: CMTime(seconds: seconds, preferredTimescale: 600)
                    )
                    let encoded = NSMutableData()
                    guard let destination = CGImageDestinationCreateWithData(
                        encoded,
                        UTType.jpeg.identifier as CFString,
                        1,
                        nil
                    ) else {
                        throw GGUFRuntimeError.videoFrameExtractionFailed(
                            videoURLs[videoIndex].lastPathComponent
                        )
                    }
                    CGImageDestinationAddImage(
                        destination,
                        image,
                        [kCGImageDestinationLossyCompressionQuality: 0.88] as CFDictionary
                    )
                    guard CGImageDestinationFinalize(destination) else {
                        throw GGUFRuntimeError.videoFrameExtractionFailed(
                            videoURLs[videoIndex].lastPathComponent
                        )
                    }
                    output.append(encoded as Data)
                }
            }
            return GGUFVideoFrames(frameData: output, sourceVideoCount: videoURLs.count)
        } catch {
            if error is CancellationError { throw error }
            if error is GGUFRuntimeError { throw error }
            throw GGUFRuntimeError.videoFrameExtractionFailed(
                videoURLs.first?.lastPathComponent ?? "video"
            )
        }
    }
}

enum GGUFBackendLifetime {
    private static let lock = NSLock()
    nonisolated(unsafe) private static var initialized = false

    static func initializeOnce() {
        lock.lock()
        defer { lock.unlock() }
        guard !initialized else { return }
        // Pinned ggml's device-global residency collection runs a 5 ms
        // heartbeat forever, even after every context/buffer is released.
        // Its supported fallback keeps normal Metal resource declarations
        // without that optional memory-wiring worker. Set this before the
        // first backend/device discovery, including lazily created devices.
        setenv("GGML_METAL_NO_RESIDENCY", "1", 1)
        llama_backend_init()
        initialized = true
    }

#if DEBUG
    static func _makeMetalBackendForTesting() -> OpaquePointer? { ggml_backend_metal_init() }
    static func _freeBackendForTesting(_ backend: OpaquePointer) { ggml_backend_free(backend) }
#endif
}

#if DEBUG
/// Test seam: one package's metadata and tokenizer through the embedded
/// llama.cpp, without loading tensors (a metadata-only copy also loads).
final class GGUFVocabularyOnlyModelForTesting {
    private let model: OpaquePointer
    private let vocab: OpaquePointer

    init?(path: String) {
        GGUFBackendLifetime.initializeOnce()
        var parameters = llama_model_default_params()
        parameters.vocab_only = true
        guard let model = path.withCString({ llama_model_load_from_file($0, parameters) }) else { return nil }
        guard let vocab = llama_model_get_vocab(model) else { llama_model_free(model); return nil }
        self.model = model
        self.vocab = vocab
    }

    deinit { llama_model_free(model) }

    var endOfSequence: Int32 { llama_vocab_eos(vocab) }
    var chatTemplate: String? { llama_model_chat_template(model, nil).map { String(cString: $0) } }
    func endsGeneration(_ token: Int32) -> Bool { llama_vocab_is_eog(vocab, token) }
    func isControl(_ token: Int32) -> Bool { llama_vocab_is_control(vocab, token) }
    func attributes(_ token: Int32) -> UInt32 { UInt32(truncatingIfNeeded: llama_vocab_get_attr(vocab, token).rawValue) }

    /// Control-token spellings are parsed, as in the runtime's prompt tokenizer
    /// (which also adds the vocabulary's own special tokens: `addSpecial`).
    func tokens(_ text: String, addSpecial: Bool = false) -> [Int32] {
        var ids = [llama_token](repeating: 0, count: text.utf8.count + 8)
        let count = text.withCString {
            llama_tokenize(vocab, $0, Int32(text.utf8.count), &ids, Int32(ids.count), addSpecial, true)
        }
        return Array(ids.prefix(Int(max(0, count))))
    }

    /// A token's text with special tokens spelled out, as the runtime renders it.
    func piece(_ token: Int32) -> String {
        var output = [CChar](repeating: 0, count: 64)
        var count = llama_token_to_piece(vocab, token, &output, Int32(output.count), 0, true)
        if count < 0 {
            output = [CChar](repeating: 0, count: Int(-count))
            count = llama_token_to_piece(vocab, token, &output, Int32(output.count), 0, true)
        }
        return String(decoding: output.prefix(Int(max(0, count))).map { UInt8(bitPattern: $0) }, as: UTF8.self)
    }
}
#endif

enum GGUFPromptFormatter {
    static let maximumFormattedPromptBytes = 8 * 1024 * 1024
    private static let allowedRoles = Set(["system", "user", "assistant", "tool"])

    static func supportsQwen4(_ template: String) -> Bool {
        template.contains("Reasoning effort is set to ")
            && template.contains("reasoning_effort") && template.contains("enable_thinking")
            && template.contains("<|im_start|>") && template.contains("<think>")
    }

    /// Render every published tool template through the same Jinja path.
    /// Protocol recognition selects a parser, never a replacement chat template.
    static func embeddedToolPrompt(_ messages: [GGUFChatMessage], template: String,
        options: GGUFPromptOptions, eosToken: String, mediaMarker: String? = nil,
        reasoningFields: [String]? = nil) throws -> String? {
        // llama.cpp's built-in templates do not know Inkling: it always renders here.
        let inkling = InklingToolProtocol.supports(template: template)
        let qwen4 = supportsQwen4(template)
        guard options.tools != nil || HarmonyToolProtocol.supports(template: template) || inkling || qwen4
            || options.isAgentPass && template.contains("preserve_thinking") else { return nil }
        let schema: Any = try options.tools.map { try JSONSerialization.jsonObject(with: Data($0.schemaJSON.utf8)) } ?? []
        let fields = reasoningFields ?? ToolTurnReasoningCarrier.fields(in: template)
        let raw = GGUFChatMessage.templateMessages(messages, fields: fields, mediaMarker: mediaMarker,
            escapeProtocolMarkers: qwen4)
        let converted = HarmonyToolProtocol.supports(template: template) ? HarmonyToolProtocol.project(raw, fields: fields)
            : inkling ? InklingToolProtocol.project(raw, fields: fields) : raw
        var context: [String: Any] = [
            "messages": converted, "tools": inkling ? InklingToolProtocol.escapedSchema(schema) : schema,
            "add_generation_prompt": true,
            "bos_token": "", "eos_token": eosToken,
            "enable_thinking": options.reasoningStrength != .none,
            "reasoning_strength": ThinkingModePolicy.templateWord(for: options.reasoningStrength,
                declared: options.declaredReasoningStrengths),
        ]
        if inkling {
            context.merge(InklingToolProtocol.templateContext(strength: options.reasoningStrength,
                declared: options.declaredReasoningStrengths)) { _, new in new }
        }
        if qwen4 {
            let levels: [ReasoningStrength] = [.low, .high, .xhigh]
            let declared = levels.filter(options.declaredReasoningStrengths.contains)
            context["reasoning_effort"] = options.reasoningStrength == .none ? "off"
                : ThinkingModePolicy.templateReasoningEffort(for: options.reasoningStrength,
                    declared: declared.isEmpty ? levels : declared)
        }
        context.merge(ToolTurnReasoningCarrier.retentionContext(template: template, agentMode: options.isAgentPass)) { _, new in new }
        let prompt = try ChatTemplateRenderer.render(template: template, context: context)
        try enforcePromptLimit(prompt)
        return prompt
    }

    static func gemmaTurnPrompt(_ messages: [GGUFChatMessage]) throws -> String {
        let messages = try sanitizedMessages(messages)
        var prompt = ""
        for message in messages {
            let role = message.role == "assistant" ? "model" : message.role
            let content = message.content.trimmingCharacters(in: .whitespacesAndNewlines)
            prompt += "<|turn>\(role)\n\(content)<turn|>\n"
            guard prompt.utf8.count <= maximumFormattedPromptBytes else {
                throw GGUFRuntimeError.formattedPromptTooLarge(maximumFormattedPromptBytes)
            }
        }
        prompt += "<|turn>model\n"
        guard prompt.utf8.count <= maximumFormattedPromptBytes else {
            throw GGUFRuntimeError.formattedPromptTooLarge(maximumFormattedPromptBytes)
        }
        return prompt
    }

    /// Onyx/Muse checkpoints ship a complete Hugging Face Jinja template that
    /// is newer than the subset understood by some llama.cpp builds. Preserve
    /// the model's documented wire format without modifying its GGUF metadata.
    static func onyxATEMPrompt(
        _ messages: [GGUFChatMessage],
        options: GGUFPromptOptions = .standard,
        mediaMarker: String? = nil
    ) throws -> String {
        let messages = try sanitizedMessages(messages)
        var prompt = ""
        if !messages.contains(where: { $0.role == "system" }) {
            prompt += "<|start|>system<|message|>You are a helpful AI assistant."
            prompt += onyxSystemMetadata(options: options)
            prompt += "<|eot|>"
        }
        for message in messages {
            let content = mediaPrefix(for: message, marker: mediaMarker)
                + message.content.trimmingCharacters(in: .whitespacesAndNewlines)
            switch message.role {
            case "system":
                prompt += "<|start|>system<|message|>\(content)"
                prompt += onyxSystemMetadata(options: options)
                prompt += "<|eot|>"
            case "user":
                prompt += "<|start|>user<|message|>\(content)<|eot|>"
            case "assistant":
                let recipient = message.recipient ?? "user"
                prompt += "<|start|>assistant to=\(recipient)<|message|>\(content)"
                prompt += recipient == "user" ? "<|eot|>" : "<|eom|>"
            case "tool":
                guard let name = message.name, isSafeToolName(name) else {
                    throw GGUFRuntimeError.invalidChatRole("tool without a safe name")
                }
                prompt += "<|start|>tool \(name)<|message|><tool_output name=\"\(name)\">\n"
                prompt += content
                prompt += "\n</tool_output><|eot|>"
            default:
                throw GGUFRuntimeError.invalidChatRole(message.role)
            }
            try enforcePromptLimit(prompt)
        }
        prompt += "<|start|>assistant"
        try enforcePromptLimit(prompt)
        return prompt
    }

    /// Last-resort instruct format for GGUF models with no embedded template
    /// Template-free base models deliberately use a plain role prompt. A model
    /// that does publish a template must not silently fall back when that
    /// template is unsupported: surface the compatibility error instead.
    static func genericRolePrompt(
        _ messages: [GGUFChatMessage],
        mediaMarker: String?
    ) throws -> String {
        let messages = try sanitizedMessages(messages)
        var prompt = ""
        for message in messages {
            let label: String
            switch message.role {
            case "system": label = "System"
            case "user": label = "User"
            case "assistant": label = "Assistant"
            case "tool": label = "Tool \(message.name ?? "result")"
            default: throw GGUFRuntimeError.invalidChatRole(message.role)
            }
            let content = mediaPrefix(for: message, marker: mediaMarker)
                + message.content.trimmingCharacters(in: .whitespacesAndNewlines)
            prompt += "\(label):\n\(content)\n\n"
            try enforcePromptLimit(prompt)
        }
        prompt += "Assistant:\n"
        try enforcePromptLimit(prompt)
        return prompt
    }

    static func fallbackPrompt(
        for templateSource: String?,
        messages: [GGUFChatMessage],
        options: GGUFPromptOptions = .standard,
        mediaMarker: String? = nil
    ) throws -> String {
        guard let templateSource else {
            return try genericRolePrompt(messages, mediaMarker: mediaMarker)
        }
        if templateSource.contains("<atem:function_calls>")
            && templateSource.contains("<|start|>")
            && templateSource.contains("<|message|>") {
            return try onyxATEMPrompt(
                messages,
                options: options,
                mediaMarker: mediaMarker
            )
        }
        if templateSource.contains("<|turn>") && templateSource.contains("<turn|>") {
            if GemmaToolProtocol.supports(template: templateSource) {
                return try GemmaToolProtocol.formattedPrompt(
                    messages: messages, options: options, mediaMarker: mediaMarker
                )
            }
            return try gemmaTurnPrompt(messages)
        }
        throw GGUFRuntimeError.chatTemplateUnavailable
    }

    static func sanitizedMessages(_ messages: [GGUFChatMessage]) throws -> [GGUFChatMessage] {
        var totalBytes = 0
        return try messages.map { message in
            guard allowedRoles.contains(message.role) else {
                throw GGUFRuntimeError.invalidChatRole(message.role)
            }
            if message.role == "tool",
               (message.name == nil || !isSafeToolName(message.name ?? "")) {
                throw GGUFRuntimeError.invalidChatRole(message.role)
            }
            let content = PromptMarkerBoundary.inert(message.content)
            totalBytes += message.role.utf8.count + content.utf8.count
            guard totalBytes <= maximumFormattedPromptBytes else {
                throw GGUFRuntimeError.formattedPromptTooLarge(maximumFormattedPromptBytes)
            }
            return GGUFChatMessage(
                role: message.role,
                content: content,
                name: message.name,
                recipient: message.recipient,
                mediaPaths: message.mediaPaths,
                mediaData: message.mediaData
            )
        }
    }

    private static func onyxSystemMetadata(options: GGUFPromptOptions) -> String {
        // Muse/Onyx always reasons; `none` is not a valid template value. Old
        // chats may still persist it, so fail safe to the model's documented
        // default instead of emitting an unsupported instruction.
        let reasoningStrength = options.reasoningStrength == .none
            ? ReasoningStrength.high
            : options.reasoningStrength
        // Constrain the stated level to what this model actually enumerates;
        // fall back to the family's documented default when it enumerates
        // nothing. See `GGUFPromptOptions.declaredReasoningStrengths`.
        let statedStrength = ThinkingModePolicy.templateReasoningEffort(
            for: reasoningStrength,
            declared: options.declaredReasoningStrengths
        ) ?? ThinkingModePolicy.templateWord(for: reasoningStrength, declared: [])
        var block = "\n\nReasoning strength: \(statedStrength)."
        if options.finalAnswerOnly {
            return block + """


                Response mode: final answer only. Output only the user-visible final result in the explicitly requested format, without analysis, reasoning markup, or tool calls.

                # Valid recipients: "user".
                """
        }
        if let tools = options.tools {
            block += """


                In this environment you have access to tools. Invoke exactly one tool with this ATEM format and no prose in the same turn:
                <atem:function_calls>
                <atem:invoke name="$FUNCTION_NAME">
                <atem:parameter name="$PARAMETER_NAME">$PARAMETER_VALUE</atem:parameter>
                </atem:invoke>
                </atem:function_calls>

                Available functions (JSON Schema):
                \(tools.schemaJSON)
                """
        }
        var recipients = ["\"self\""]
        recipients.append(contentsOf: options.tools?.names.map { "\"\($0)\"" } ?? [])
        recipients.append("\"user\"")
        block += "\n\n# Valid recipients: \(recipients.joined(separator: ", "))."
        return block
    }

    private static func isSafeToolName(_ name: String) -> Bool {
        !name.isEmpty
            && name.utf8.count <= 128
            && name.unicodeScalars.allSatisfy {
                CharacterSet.alphanumerics.union(
                    CharacterSet(charactersIn: "_.-")
                ).contains($0)
            }
    }

    private static func mediaPrefix(
        for message: GGUFChatMessage,
        marker: String?
    ) -> String {
        let mediaCount = message.mediaPaths.count + message.mediaData.count
        guard let marker, !marker.isEmpty, mediaCount > 0 else {
            return ""
        }
        return Array(repeating: marker, count: mediaCount)
            .joined(separator: "\n") + "\n"
    }

    static func escapedSpecialMarkers(_ content: String) -> String {
        content
            .replacingOccurrences(of: "<|", with: "<\u{2060}|")
            .replacingOccurrences(of: "|>", with: "|\u{2060}>")
    }

    private static func enforcePromptLimit(_ prompt: String) throws {
        guard prompt.utf8.count <= maximumFormattedPromptBytes else {
            throw GGUFRuntimeError.formattedPromptTooLarge(maximumFormattedPromptBytes)
        }
    }
}

/// Thin in-process wrapper around the official llama.cpp C API.
///
/// One actor owns the model, Metal context, sampler and KV cache. LLMmini currently
/// rebuilds the bounded chat prompt for every turn. A detected `mmproj` is
/// loaded lazily through llama.cpp's in-process mtmd API for still images and
/// the bounded local frames prepared from supported video attachments.
/// Native allocations have one lexical ARC owner. They are never exported:
/// only the runtime actor reads or mutates this object, and its final release
/// happens after the generation owner has joined. A plain class destructor
/// releases C pointers without accessing actor state from a nonisolated deinit.
final class GGUFLoadCancellation: @unchecked Sendable {
    private let lock = NSLock()
    private var cancelled = false
    func cancel() { lock.withLock { cancelled = true } }
    var isCancelled: Bool { lock.withLock { cancelled } }
    func installingAbortCallback(in parameters: llama_context_params) -> llama_context_params {
        var parameters = parameters
        parameters.abort_callback_data = Unmanaged.passUnretained(self).toOpaque()
        parameters.abort_callback = { context in
            guard let context else { return true }
            return Unmanaged<GGUFLoadCancellation>.fromOpaque(context).takeUnretainedValue().isCancelled
        }
        return parameters
    }
    func check() throws {
        if isCancelled || Task.isCancelled { throw CancellationError() }
    }
}

enum GGUFNativeModelLoad {
    private static func loadFile(_ path: String, _ parameters: llama_model_params) -> OpaquePointer? {
        guard let owner = try? GGUFValidatedFiles.open(primary: URL(fileURLWithPath: path)) else { return nil }
        return loadFiles(owner, parameters)
    }

    static func loadFiles(_ owner: GGUFValidatedFiles, _ parameters: llama_model_params) -> OpaquePointer? {
        do {
            try owner.validateUnchanged()
            let loaded: OpaquePointer?
            if owner.files.count == 1 {
                let duplicate = Darwin.dup(owner.files[0].descriptor)
                guard duplicate >= 0 else { return nil }
                guard let stream = fdopen(duplicate, "rb") else { Darwin.close(duplicate); return nil }
                defer { fclose(stream) }
                loaded = llama_model_load_from_file_ptr(stream, parameters)
            } else {
                let paths = owner.files.map { strdup("/dev/fd/\($0.descriptor)") }
                defer { for path in paths { free(path) } }
                guard paths.allSatisfy({ $0 != nil }) else { return nil }
                var pointers = paths.map { $0.map { UnsafePointer($0) } }
                loaded = llama_model_load_from_splits(&pointers, pointers.count, parameters)
            }
            do { try owner.validateUnchanged() }
            catch { if let loaded { llama_model_free(loaded) }; throw error }
            return loaded
        } catch { return nil }
    }

    /// The C callback may run on a native worker without any Swift task
    /// context. Retain its owner until the synchronous loader has returned.
    static func load(url: URL, parameters: llama_model_params = llama_model_default_params(), cancellation: GGUFLoadCancellation,
                     loader: (String, llama_model_params) -> OpaquePointer? = { loadFile($0, $1) },
                     free: (OpaquePointer) -> Void = { llama_model_free($0) }) throws -> OpaquePointer {
        try cancellation.check()
        let retained = Unmanaged.passRetained(cancellation)
        defer { retained.release() }
        var parameters = parameters
        parameters.progress_callback_user_data = retained.toOpaque()
        parameters.progress_callback = { _, context in
            guard let context else { return false }
            return !Unmanaged<GGUFLoadCancellation>.fromOpaque(context).takeUnretainedValue().isCancelled
        }
        let model = loader(url.path, parameters)
        do { try cancellation.check() }
        catch { if let model { free(model) }; throw error }
        guard let model else { throw GGUFRuntimeError.modelLoadFailed(url.path) }
        return model
    }
}

/// Native frees are injectable at the actual ownership boundary, so failures
/// and cancellation run the shipping cleanup path without loading model weights.
struct GGUFNativeRelease: Sendable {
    var model: @Sendable (OpaquePointer) -> Void = { llama_model_free($0) }
    var context: @Sendable (OpaquePointer) -> Void = { llama_free($0) }
    var batch: @Sendable (OpaquePointer) -> Void = { llama_batch_ext_free($0) }
}

/// Lexical owner of partial allocations. Every acquired pointer is registered
/// before checking cancellation; only transfer() can move them to the actor.
final class GGUFNativeLoadOwner {
    static func contextParameters() -> llama_context_params { llama_context_default_params() }
    let cancellation: GGUFLoadCancellation
    private let release: GGUFNativeRelease
    private var model: OpaquePointer?
    private var context: OpaquePointer?
    private var vocab: OpaquePointer? // borrowed from model, never freed separately
    private var batch: OpaquePointer?
    private var draft: GGUFDraftResources?
    private var transferred = false

    init(cancellation: GGUFLoadCancellation, release: GGUFNativeRelease = .init()) {
        self.cancellation = cancellation; self.release = release
    }
    deinit {
        // The draft context reads the target context and may share its model.
        draft?.releaseNow()
        if let batch { release.batch(batch) }
        if let context { release.context(context) }
        if let model { release.model(model) }
    }
    func acquireModel(_ allocate: () throws -> OpaquePointer?) throws -> OpaquePointer {
        guard model == nil, !transferred else { throw GGUFRuntimeError.contextCreationFailed }
        try cancellation.check()
        model = try allocate()
        try cancellation.check()
        guard let model else { throw GGUFRuntimeError.contextCreationFailed }
        return model
    }
    func acquireContext(_ allocate: () throws -> OpaquePointer?) throws -> OpaquePointer {
        guard model != nil, context == nil, !transferred else { throw GGUFRuntimeError.contextCreationFailed }
        try cancellation.check()
        context = try allocate()
        try cancellation.check()
        guard let context else { throw GGUFRuntimeError.contextCreationFailed }
        return context
    }
    /// Frees a context that did not fit, so a smaller one can be acquired.
    func releaseContext() {
        guard let context, vocab == nil, draft == nil, !transferred else { return }
        release.context(context)
        self.context = nil
    }
    func acquireVocab(_ lookup: () -> OpaquePointer?) throws -> OpaquePointer {
        guard context != nil, vocab == nil, !transferred else { throw GGUFRuntimeError.contextCreationFailed }
        try cancellation.check()
        vocab = lookup()
        try cancellation.check()
        guard let vocab else { throw GGUFRuntimeError.contextCreationFailed }
        return vocab
    }
    func acquireBatch(_ allocate: () -> OpaquePointer?) throws {
        guard vocab != nil, batch == nil, !transferred else { throw GGUFRuntimeError.contextCreationFailed }
        try cancellation.check()
        batch = allocate()
        try cancellation.check()
        guard batch != nil else { throw GGUFRuntimeError.contextCreationFailed }
    }
    /// Registered as soon as it exists, so cancellation frees it first.
    func attachDraft(_ resources: GGUFDraftResources) throws {
        guard context != nil, draft == nil, !transferred else {
            resources.releaseNow()
            throw GGUFRuntimeError.contextCreationFailed
        }
        draft = resources
        try cancellation.check()
    }
    /// Plain decoding after all: free the draft before anything else.
    func discardDraft() {
        draft?.releaseNow()
        draft = nil
    }
    func transfer() throws -> GGUFNativeResources {
        try cancellation.check()
        guard !transferred, let model, let context, let vocab, let batch else { throw GGUFRuntimeError.contextCreationFailed }
        let result = GGUFNativeResources(model: model, context: context, vocab: vocab, batch: batch, draft: draft,
                                         cancellation: cancellation, release: release)
        transferred = true
        self.batch = nil; self.context = nil; self.model = nil; self.vocab = nil; self.draft = nil
        return result
    }
}

/// Exclusively held by the loader until transfer, then accessed only by the
/// runtime actor. The lifetime owner crosses isolation as one object; raw
/// pointers are never sent while a loader's cleanup can still free them.
final class GGUFNativeResources: @unchecked Sendable {
    let model: OpaquePointer
    let context: OpaquePointer
    let vocab: OpaquePointer
    var sampler: UnsafeMutablePointer<llama_sampler>?
    let batch: OpaquePointer
    var multimodalContext: OpaquePointer?
    /// Present only when speculative decoding was on at load and a matching
    /// trained head was found and set up.
    let draft: GGUFDraftResources?

    // Context abort_callback_user_data borrows this owner until after llama_free.
    private let cancellation: GGUFLoadCancellation
    private let release: GGUFNativeRelease
    fileprivate init(model: OpaquePointer, context: OpaquePointer, vocab: OpaquePointer, batch: OpaquePointer,
                     draft: GGUFDraftResources? = nil,
                     cancellation: GGUFLoadCancellation, release: GGUFNativeRelease) {
        self.model = model; self.context = context; self.vocab = vocab; self.batch = batch; self.draft = draft
        self.cancellation = cancellation; self.release = release
    }

    deinit {
        // Before the target context and model it reads.
        draft?.releaseNow()
        if let sampler { llama_sampler_free(sampler) }
        if let multimodalContext { mtmd_free(multimodalContext) }
        release.batch(batch)
        release.context(context)
        release.model(model)
        withExtendedLifetime(cancellation) {}
    }
}


/// A trained next-token (NextN/MTP) head that can draft for a GGUF model:
/// appended to the main file, or in a separate file beside it. Recognized
/// from GGUF metadata only: the same architecture and trunk depth, the same
/// embedding width and the identical vocabulary. A missing, ambiguous or
/// mismatching head means plain decoding, never an error.
struct GGUFMTPHead: Equatable, Sendable {
    enum Location: Equatable, Sendable {
        case inline
        case separate(URL)
    }

    let location: Location
    /// Weights a load adds to the main model: an appended head is already
    /// part of the main file, a separate head adds its own file.
    let additionalWeightBytes: UInt64

    /// Architectures whose single trained head and recurrent rollback were
    /// measured through this runtime against upstream's own driver.
    static let architectures: Set<String> = ["qwen4exp"]
    /// Proposals per verification step. Upstream's guide recommends 2; through
    /// this runtime 1 was as fast or faster on both published quantizations
    /// (code and prose prompts), with fewer rejected evaluations.
    static let draftDepth = 1
    /// The head's own context: one attention block's cache over the target
    /// window, its compute buffers and the target's device rows (measured
    /// about 90-115 MiB of Metal memory at 8K-16K tokens; twice that, plus margin).
    static let contextAllowanceBytes: UInt64 = 256 * 1_048_576
#if DEBUG
    nonisolated(unsafe) static var draftDepthOverrideForTesting: Int?
    nonisolated(unsafe) static var hostRowsForTesting = false
#endif
    static var configuredDepth: Int {
#if DEBUG
        if let depth = draftDepthOverrideForTesting { return max(1, min(4, depth)) }
#endif
        return draftDepth
    }

    static func matches(head: GGUFValidatedMetadata, target: GGUFValidatedMetadata) -> Bool {
        guard let architecture = target.architecture, architectures.contains(architecture),
              head.architecture == architecture, head.isNextNHeadOnly,
              let headBlocks = head.nextN.blockCount, let targetBlocks = target.nextN.blockCount,
              headBlocks > head.nextN.layers, targetBlocks >= target.nextN.layers,
              headBlocks - head.nextN.layers == targetBlocks - target.nextN.layers,
              let width = target.nextN.embeddingLength, head.nextN.embeddingLength == width,
              let vocabulary = target.vocabularyDigest, head.vocabularyDigest == vocabulary
        else { return false }
        return true
    }

    /// `main` holds the model's validated parts in split order; `candidates`
    /// are the other files of its folder.
    static func discover(main: [GGUFValidatedMetadata], mainURLs: [URL], candidates: [URL]) -> GGUFMTPHead? {
        guard let target = main.first, let architecture = target.architecture,
              architectures.contains(architecture) else { return nil }
        if target.nextN.layers > 0, main.reduce(0, { $0 + $1.nextN.tensorCount }) > 0 {
            return GGUFMTPHead(location: .inline, additionalWeightBytes: 0)
        }
        let excluded = Set(mainURLs.map(\.standardizedFileURL))
        let heads = candidates.filter {
            $0.pathExtension.lowercased() == "gguf" && !GGUFValidatedFiles.isProjector($0)
                && !excluded.contains($0.standardizedFileURL)
        }.sorted { $0.lastPathComponent < $1.lastPathComponent }.compactMap { url -> GGUFMTPHead? in
            guard let head = try? GGUFValidatedMetadata.read(at: url, requirePayload: true),
                  matches(head: head, target: target) else { return nil }
            return GGUFMTPHead(location: .separate(url), additionalWeightBytes: UInt64(max(0, head.identity.size)))
        }
        // Two matching heads would be a guess.
        return heads.count == 1 ? heads[0] : nil
    }

    static func discover(in directory: URL, files: [URL]? = nil) -> GGUFMTPHead? {
        guard let urls = files ?? (try? FileManager.default.contentsOfDirectory(at: directory,
            includingPropertiesForKeys: [.fileSizeKey], options: [.skipsHiddenFiles])) else { return nil }
        let heads = GGUFValidatedFiles.nextNHeadFiles(among: urls)
        let weights: [URL] = urls.filter {
            $0.pathExtension.lowercased() == "gguf" && !GGUFValidatedFiles.isProjector($0) && !heads.contains($0)
        }
        let sized: [(url: URL, size: Int)] = weights.map { url in
            (url, (try? url.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0)
        }
        let largest = sized.sorted { lhs, rhs in
            lhs.size == rhs.size ? lhs.url.lastPathComponent < rhs.url.lastPathComponent : lhs.size > rhs.size
        }.first?.url
        guard let largest, let files = try? GGUFValidatedFiles.open(primary: largest, candidates: urls) else { return nil }
        let metadata: [GGUFValidatedMetadata] = files.files.map { $0.metadata }
        let locations: [URL] = files.files.map { $0.url }
        return discover(main: metadata, mainURLs: locations, candidates: urls)
    }
}

/// The draft side of speculative decoding, owned with the target's native
/// resources and released before them: the draft context reads the target
/// context's device rows, and an appended head is part of the target model.
struct GGUFDraftConfiguration: Equatable, Sendable {
    let separateHead: Bool
    let depth: Int
    let deviceRows: Bool
}

final class GGUFDraftResources: @unchecked Sendable {
    /// A separately loaded head; nil when the head is part of the target model.
    let model: OpaquePointer?
    let context: OpaquePointer
    let batch: OpaquePointer
    let depth: Int
    let width: Int
    let deviceRows: Bool
    let separateHead: Bool
    private let release: GGUFNativeRelease
    private var released = false

    init(model: OpaquePointer?, context: OpaquePointer, batch: OpaquePointer, depth: Int, width: Int,
         deviceRows: Bool, release: GGUFNativeRelease) {
        self.model = model; self.context = context; self.batch = batch
        self.depth = depth; self.width = width; self.deviceRows = deviceRows
        self.separateHead = model != nil
        self.release = release
    }

    func releaseNow() {
        guard !released else { return }
        released = true
        release.batch(batch)
        release.context(context)
        if let model { release.model(model) }
    }

    deinit { releaseNow() }
}

/// The native operations one verification step needs. The runtime's
/// implementation drives llama.cpp; tests script it.
protocol GGUFDraftBackend: AnyObject {
    /// Up to `count` greedy proposals after `token` at `position`. The draft
    /// cache is left exactly as it was.
    func propose(after token: llama_token, at position: Int32, count: Int) throws -> [llama_token]
    /// Evaluates `tokens` from `position` in the target (logits for every
    /// entry) and brings the draft cache up to the same positions.
    func evaluate(_ tokens: [llama_token], at position: Int32) throws
    /// Removes every position from `position` on in both caches; the next
    /// proposal starts from hidden row `row` of the last evaluation.
    func rewind(to position: Int32, hiddenRow: Int) -> Bool
}

/// Sample-and-match verification, as upstream's server drives it
/// (`common_sampler_sample_and_accept_n`): every emitted token is sampled
/// from the target at the batch index of its predecessor, so the sampler
/// and everything after it see exactly the accepted tokens. A proposal only
/// decides whether that token's cache entry already exists.
struct GGUFSpeculation {
    enum Commit: Equatable { case alreadyEvaluated, evaluated }

    let depth: Int
    /// Evaluated proposals nobody has verified yet, in order.
    private(set) var pending: [llama_token] = []
    /// The target batch index whose logits sample the next token.
    private(set) var sampleIndex: Int32 = -1
    private(set) var drafted = 0
    private(set) var accepted = 0
    private(set) var rewinds = 0

    init(depth: Int) { self.depth = max(0, depth) }

    var hasUnverifiedTail: Bool { !pending.isEmpty }

    /// Puts `token`, sampled at `sampleIndex`, into both caches at
    /// `position`. `remaining` is how many tokens the pass may still emit
    /// after this one; nothing is drafted past it.
    mutating func commit(_ token: llama_token, at position: Int32, remaining: Int,
                         backend: GGUFDraftBackend) throws -> Commit {
        if let next = pending.first {
            if next == token {
                pending.removeFirst()
                sampleIndex += 1
                accepted += 1
                return .alreadyEvaluated
            }
            let row = Int(sampleIndex)
            pending = []
            sampleIndex = -1
            rewinds += 1
            guard backend.rewind(to: position, hiddenRow: row) else { throw GGUFRuntimeError.decodeFailed(-1) }
        }
        sampleIndex = -1
        let proposals = try backend.propose(after: token, at: position, count: min(depth, max(0, remaining)))
        try backend.evaluate([token] + proposals, at: position)
        drafted += proposals.count
        pending = proposals
        sampleIndex = 0
        return .evaluated
    }

    /// Removes evaluated proposals that were never verified, so both caches
    /// end at `position` (the committed tokens) before they are kept.
    mutating func settle(at position: Int32, backend: GGUFDraftBackend) -> Bool {
        guard !pending.isEmpty else { return true }
        let row = Int(sampleIndex)
        pending = []
        sampleIndex = -1
        return backend.rewind(to: position, hiddenRow: row)
    }
}

/// The llama.cpp side of `GGUFSpeculation`, mirroring upstream's MTP driver
/// (`common/speculative.cpp`, `common_speculative_impl_draft_mtp`): the
/// draft cache is caught up with every target batch, each token paired with
/// the target's hidden row of the token before it; proposals run greedily
/// on the head and their scratch positions are removed again.
final class GGUFNativeDraftBackend: GGUFDraftBackend {
    private let target: OpaquePointer
    private let targetBatch: OpaquePointer
    private let draft: GGUFDraftResources
    private let vocabularySize: Int
    private let reservedRow: Int32
    /// The target's hidden row of the last token in both caches.
    private var pendingHidden: [Float]

    init(target: OpaquePointer, targetBatch: OpaquePointer, draft: GGUFDraftResources, vocabularySize: Int) {
        self.target = target; self.targetBatch = targetBatch; self.draft = draft
        self.vocabularySize = vocabularySize
        self.reservedRow = Int32(llama_n_batch(target))
        self.pendingHidden = [Float](repeating: 0, count: draft.width)
    }

    var depth: Int { draft.depth }

    /// Empties the draft cache, as a cold target prefill does with its own.
    func reset() {
        llama_memory_clear(llama_get_memory(draft.context), true)
        for index in pendingHidden.indices { pendingHidden[index] = 0 }
    }

    var draftPositionMax: Int32 { llama_memory_seq_pos_max(llama_get_memory(draft.context), 0) }

    /// After a target decode of `tokens` from `position`: decode the same
    /// tokens in the draft context with the target rows shifted by one.
    func catchUp(_ tokens: ArraySlice<llama_token>, at position: Int32) throws {
        guard !tokens.isEmpty else { return }
        let batch = draft.batch, width = draft.width
        llama_batch_ext_clear(batch)
        let result: Int32
        if draft.deviceRows {
            guard pendingHidden.withUnsafeBufferPointer({
                llama_set_embeddings_nextn_rows(target, Int64(reservedRow), 1, $0.baseAddress)
            }) else { throw GGUFRuntimeError.decodeFailed(-1) }
            for (offset, token) in tokens.enumerated() {
                let index = llama_batch_ext_add_token(batch, 0, token)
                var pos = position + Int32(offset)
                guard index >= 0, llama_batch_ext_set_pos(batch, index, &pos),
                      llama_batch_ext_set_output_logits(batch, index, false),
                      llama_batch_ext_set_embd_state_row(batch, index, offset == 0 ? reservedRow : Int32(offset - 1))
                else { throw GGUFRuntimeError.decodeFailed(-1) }
            }
            result = llama_process(draft.context, LLAMA_PROCESS_TYPE_DECODE, batch)
            guard result == 0 else { throw GGUFRuntimeError.decodeFailed(result) }
            guard pendingHidden.withUnsafeMutableBufferPointer({
                llama_get_embeddings_nextn_rows(target, Int64(tokens.count - 1), 1, $0.baseAddress)
            }) else { throw GGUFRuntimeError.decodeFailed(-1) }
        } else {
            guard let rows = llama_get_embeddings_nextn(target) else { throw GGUFRuntimeError.decodeFailed(-1) }
            result = try pendingHidden.withUnsafeBufferPointer { pending -> Int32 in
                for (offset, token) in tokens.enumerated() {
                    let index = llama_batch_ext_add_token(batch, 0, token)
                    var pos = position + Int32(offset)
                    let row = offset == 0 ? UnsafePointer(pending.baseAddress!) : UnsafePointer(rows + (offset - 1) * width)
                    guard index >= 0, llama_batch_ext_set_pos(batch, index, &pos),
                          llama_batch_ext_set_output_logits(batch, index, false),
                          llama_batch_ext_set_embd_state(batch, index, llama_embd(data: row, n_rows: 1, n_embd: width))
                    else { throw GGUFRuntimeError.decodeFailed(-1) }
                }
                return llama_process(draft.context, LLAMA_PROCESS_TYPE_DECODE, batch)
            }
            guard result == 0 else { throw GGUFRuntimeError.decodeFailed(result) }
            let last = rows + (tokens.count - 1) * width
            pendingHidden.withUnsafeMutableBufferPointer { $0.baseAddress!.update(from: last, count: width) }
        }
    }

    func propose(after token: llama_token, at position: Int32, count: Int) throws -> [llama_token] {
        guard count > 0 else { return [] }
        let batch = draft.batch, width = draft.width
        var hidden = pendingHidden
        var input = token
        var proposals: [llama_token] = []
        proposals.reserveCapacity(count)
        defer { _ = llama_memory_seq_rm(llama_get_memory(draft.context), 0, position, -1) }
        for step in 0..<count {
            llama_batch_ext_clear(batch)
            let result = try hidden.withUnsafeBufferPointer { state -> Int32 in
                let index = llama_batch_ext_add_token(batch, 0, input)
                var pos = position + Int32(step)
                guard index >= 0, llama_batch_ext_set_pos(batch, index, &pos),
                      llama_batch_ext_set_output_logits(batch, index, true),
                      llama_batch_ext_set_embd_state(batch, index,
                        llama_embd(data: state.baseAddress, n_rows: 1, n_embd: width))
                else { throw GGUFRuntimeError.decodeFailed(-1) }
                return llama_process(draft.context, LLAMA_PROCESS_TYPE_DECODE, batch)
            }
            guard result == 0 else { throw GGUFRuntimeError.decodeFailed(result) }
            guard let logits = llama_get_logits_ith(draft.context, -1) else { throw GGUFRuntimeError.decodeFailed(-1) }
            var best: Float = 0
            var bestIndex: vDSP_Length = 0
            vDSP_maxvi(logits, 1, &best, &bestIndex, vDSP_Length(vocabularySize))
            input = llama_token(bestIndex)
            proposals.append(input)
            if step + 1 < count {
                guard let next = llama_get_embeddings_nextn_ith(draft.context, -1) else { throw GGUFRuntimeError.decodeFailed(-1) }
                hidden.withUnsafeMutableBufferPointer { $0.baseAddress!.update(from: next, count: width) }
            }
        }
        return proposals
    }

    func evaluate(_ tokens: [llama_token], at position: Int32) throws {
        llama_batch_ext_clear(targetBatch)
        for (offset, token) in tokens.enumerated() {
            try ggufBatchAdd(targetBatch, token: token, position: position + Int32(offset), logits: true)
        }
        let result = llama_process(target, LLAMA_PROCESS_TYPE_DECODE, targetBatch)
        guard result == 0 else { throw GGUFRuntimeError.decodeFailed(result) }
        try catchUp(tokens[...], at: position)
    }

    func rewind(to position: Int32, hiddenRow: Int) -> Bool {
        let targetMemory = llama_get_memory(target), draftMemory = llama_get_memory(draft.context)
        guard position > 0, hiddenRow >= 0,
              llama_memory_seq_rm(targetMemory, 0, position, -1),
              llama_memory_seq_rm(draftMemory, 0, position, -1),
              llama_memory_seq_pos_max(targetMemory, 0) == position - 1,
              llama_memory_seq_pos_max(draftMemory, 0) == position - 1 else { return false }
        if draft.deviceRows {
            return pendingHidden.withUnsafeMutableBufferPointer {
                llama_get_embeddings_nextn_rows(target, Int64(hiddenRow), 1, $0.baseAddress)
            }
        }
        guard let rows = llama_get_embeddings_nextn(target) else { return false }
        let row = rows + hiddenRow * draft.width
        pendingHidden.withUnsafeMutableBufferPointer { $0.baseAddress!.update(from: row, count: draft.width) }
        return true
    }
}

actor GGUFRuntime {
#if DEBUG
    private var realCompactPreparedInputObserverForTesting: RealCompactPreparedInputRegistration?
    private var hasStartedRealGenerationForCompactObservation = false

    func _installRealCompactPreparedInputObserverForTesting(_ observer: RealCompactPreparedInputRegistration) throws {
        try Task.checkCancellation()
        guard !hasStartedRealGenerationForCompactObservation, realCompactPreparedInputObserverForTesting == nil,
              observer.backend == .gguf else { throw RealCompactPreparedInputError.installationUnavailable }
        try observer.requireValid()
        realCompactPreparedInputObserverForTesting = observer
    }

    func _clearRealCompactPreparedInputObserverForTesting(_ observer: RealCompactPreparedInputRegistration) {
        if realCompactPreparedInputObserverForTesting === observer {
            observer.invalidate()
            realCompactPreparedInputObserverForTesting = nil
        }
    }
#endif
    static let defaultMaximumOutputTokens = 4_096
    static let maximumOutputTokens = 32_768

    private let native: GGUFNativeResources
    private var model: OpaquePointer { native.model }
    private var context: OpaquePointer { native.context }
    private var vocab: OpaquePointer { native.vocab }
    private var sampler: UnsafeMutablePointer<llama_sampler>? {
        get { native.sampler }
        set { native.sampler = newValue }
    }
    private var batch: OpaquePointer { native.batch }
    private let contextTokens: Int
    nonisolated let configuredContextTokens: Int
    nonisolated let loadedWeightBytes: UInt64
    /// llama.cpp's own Metal allocation after the load and the GPU limit it
    /// was checked against: whether a later decode failure is plausibly memory.
    nonisolated let gpuOwnBytes: UInt64?
    /// The sliding window when the context keeps reduced sliding-window caches.
    nonisolated let slidingWindowTokens: Int?
    nonisolated let gpuLimitBytes: UInt64?
    nonisolated let contextSizing: GGUFContextSizingResult
    private let managedInputBudget: ManagedModelInputBudget?
    private let maximumDecodeBatchTokens: Int
    nonisolated let promptFamily: GGUFPromptFamily
    private let templateSource: String?
    nonisolated private let harmonyProtocol: Bool
    nonisolated var usesHarmonyProtocol: Bool { harmonyProtocol }
    /// Inkling's blocks are read from their control markers, which stay in the output.
    nonisolated private let inklingProtocol: Bool
    nonisolated var usesInklingProtocol: Bool { inklingProtocol }
    /// Another role's header ends an Inkling turn. Only the sampled control
    /// token counts; the same spelling inside a JSON argument is text.
    private let inklingForeignRoleTokens: Set<llama_token>
    private let reasoningFields: [String]
    private let projectorURL: URL?
    private var multimodalContext: OpaquePointer? {
        get { native.multimodalContext }
        set { native.multimodalContext = newValue }
    }
    private var multimodalMarker: String?
#if DEBUG
    /// Passive KV-prefix study state (`GGUFPrefixTrace`). Never read by
    /// generation — only compared against the next pass's prompt. Retained
    /// solely when the trace is enabled.
    private var tracePreviousPromptTokens: [llama_token] = []
    private var tracePreviousEvaluatedTokens: [llama_token] = []
    private var tracePassIndex = 0
#endif
    /// Committed only after a successful text-only generation. Empty metadata
    /// always means the live memory must be treated as unusable.
    private var reusableEvaluatedTokens: [llama_token] = []
    /// The sliding-window cache at the end of the prompt of the pass whose
    /// tokens `reusableEvaluatedTokens` holds. A reduced cache cannot be
    /// trimmed back that far; this rejoins there. Not for recurrent models.
    private var promptCheckpoint: GGUFPromptCheckpoint?
    private var reusableCacheEpoch: UInt64?
    private var inspectedPromptTokens: [llama_token] = []
    private var inspectedRunID: UUID?
    /// The draft side of speculative decoding, when it was set up at load.
    private let draftBackend: GGUFNativeDraftBackend?
    nonisolated let draftConfiguration: GGUFDraftConfiguration?
    /// Positions the draft cache shares with `reusableEvaluatedTokens`,
    /// committed together with them; nil means the draft must start cold.
    private var draftSyncedTokens: Int?

    struct AgentContinuationCheckpoint: Sendable {
        let data: Data
        let promptCheckpoint: GGUFPromptCheckpoint?
        let evaluatedTokens: [llama_token]
        let cacheEpoch: UInt64?
#if DEBUG
        let tracePromptTokens: [llama_token]
        let traceEvaluatedTokens: [llama_token]
        let tracePassIndex: Int
#endif
        let inspectedPromptTokens: [llama_token]
        let inspectedRunID: UUID?
    }

    /// Called only after the producer joins. The snapshot remains in RAM and
    /// admission uses the same available-memory budget as native checkpoints.
    func preserveAgentContinuation(maximumBytes: Int) -> AgentContinuationCheckpoint? {
        guard !reusableEvaluatedTokens.isEmpty else { return nil }
        let size = llama_state_get_size(context)
        guard size > 0, size + (promptCheckpoint?.data.count ?? 0) <= maximumBytes else { return nil }
        var data = Data(count: size)
        let copied = data.withUnsafeMutableBytes { bytes in
            llama_state_get_data(context, bytes.bindMemory(to: UInt8.self).baseAddress, size)
        }
        guard copied == size else { return nil }
#if DEBUG
        return AgentContinuationCheckpoint(data: data, promptCheckpoint: promptCheckpoint, evaluatedTokens: reusableEvaluatedTokens,
            cacheEpoch: reusableCacheEpoch, tracePromptTokens: tracePreviousPromptTokens,
            traceEvaluatedTokens: tracePreviousEvaluatedTokens, tracePassIndex: tracePassIndex,
            inspectedPromptTokens: inspectedPromptTokens, inspectedRunID: inspectedRunID)
#else
        return AgentContinuationCheckpoint(data: data, promptCheckpoint: promptCheckpoint, evaluatedTokens: reusableEvaluatedTokens,
            cacheEpoch: reusableCacheEpoch, inspectedPromptTokens: inspectedPromptTokens,
            inspectedRunID: inspectedRunID)
#endif
    }

    func restoreAgentContinuation(_ checkpoint: AgentContinuationCheckpoint) -> Bool {
        let restored = checkpoint.data.withUnsafeBytes { bytes in
            llama_state_set_data(context, bytes.bindMemory(to: UInt8.self).baseAddress, checkpoint.data.count)
        }
        guard restored == checkpoint.data.count else {
            clearSessionMemory()
            return false
        }
        // The snapshot holds the target only; a speculative pass restarts cold.
        draftSyncedTokens = nil
        reusableEvaluatedTokens = checkpoint.evaluatedTokens
        reusableCacheEpoch = checkpoint.cacheEpoch
        promptCheckpoint = checkpoint.promptCheckpoint
#if DEBUG
        tracePreviousPromptTokens = checkpoint.tracePromptTokens
        tracePreviousEvaluatedTokens = checkpoint.traceEvaluatedTokens
        tracePassIndex = checkpoint.tracePassIndex
#endif
        inspectedPromptTokens = checkpoint.inspectedPromptTokens
        inspectedRunID = checkpoint.inspectedRunID
        return true
    }

    /// Called after the owning generation joins; erase the actual native
    /// buffers as well as the metadata that otherwise permits prefix reuse.
    func clearSessionMemory() {
        llama_memory_clear(llama_get_memory(context), true)
        draftBackend?.reset()
        draftSyncedTokens = nil
        reusableEvaluatedTokens = []
        reusableCacheEpoch = nil
        promptCheckpoint = nil
#if DEBUG
        tracePreviousPromptTokens = []
        tracePreviousEvaluatedTokens = []
        tracePassIndex = 0
#endif
        inspectedPromptTokens = []
        inspectedRunID = nil
        if let sampler { llama_sampler_reset(sampler) }
    }

    private init(
        native: GGUFNativeResources,
        contextTokens: Int,
        contextSizing: GGUFContextSizingResult,
        maximumDecodeBatchTokens: Int,
        promptFamily: GGUFPromptFamily,
        templateSource: String?,
        projectorURL: URL?,
        managedInputBudget: ManagedModelInputBudget?,
        loadedWeightBytes: UInt64,
        gpuOwnBytes: UInt64?,
        gpuLimitBytes: UInt64?
    ) {
        self.native = native
        self.gpuOwnBytes = gpuOwnBytes
        let window = Int(llama_model_n_swa(native.model))
        self.slidingWindowTokens = window > 0 && !GGUFTextPrefixReusePolicy.keepsFullSlidingWindowCache(
            architecture: GGUFTextPrefixReusePolicy.architecture(of: native.model)) ? window : nil
        self.gpuLimitBytes = gpuLimitBytes
        let model = native.model, vocab = native.vocab
        self.contextTokens = contextTokens
        self.contextSizing = contextSizing
        self.configuredContextTokens = contextTokens
        self.loadedWeightBytes = loadedWeightBytes
        self.managedInputBudget = managedInputBudget
        self.maximumDecodeBatchTokens = maximumDecodeBatchTokens
        self.templateSource = templateSource
        let specialToken: (String, Bool) -> llama_token? = { marker, acceptsUserDefined in
            var ids = [llama_token](repeating: 0, count: 16)
            let count = marker.withCString { llama_tokenize(vocab, $0, Int32(marker.utf8.count), &ids, 16, false, true) }
            guard count == 1 else { return nil }
            let special = acceptsUserDefined
                ? GGUFHarmonyVocabulary.isProtocolToken(control: llama_vocab_is_control(vocab, ids[0]),
                                                        attributes: UInt32(truncatingIfNeeded: llama_vocab_get_attr(vocab, ids[0]).rawValue))
                : llama_vocab_is_control(vocab, ids[0])
            guard special else { return nil }
            var piece = [CChar](repeating: 0, count: 48)
            let bytes = llama_token_to_piece(vocab, ids[0], &piece, 48, 0, true)
            guard bytes == marker.utf8.count,
                  String(decoding: piece.prefix(Int(bytes)).map { UInt8(bitPattern: $0) }, as: UTF8.self) == marker
            else { return nil }
            return ids[0]
        }
        let controlToken: (String) -> llama_token? = { specialToken($0, false) }
        self.harmonyProtocol = HarmonyToolProtocol.supports(template: templateSource)
            && HarmonyToolProtocol.markers.allSatisfy { specialToken($0, true) != nil }
        let inklingRoles = InklingToolProtocol.foreignRoleMarkers.compactMap(controlToken)
        let inkling = InklingToolProtocol.supports(template: templateSource)
            && InklingToolProtocol.markers.allSatisfy { controlToken($0) != nil }
            && inklingRoles.count == InklingToolProtocol.foreignRoleMarkers.count
        self.inklingProtocol = inkling
        self.inklingForeignRoleTokens = inkling ? Set(inklingRoles) : []
        self.promptFamily = inkling ? .inkling : promptFamily
        self.reasoningFields = ToolTurnReasoningCarrier.fields(in: templateSource)
        self.projectorURL = projectorURL
        self.draftBackend = native.draft.map {
            GGUFNativeDraftBackend(target: native.context, targetBatch: native.batch, draft: $0,
                                   vocabularySize: Int(llama_vocab_n_tokens(vocab)))
        }
        self.draftConfiguration = native.draft.map {
            GGUFDraftConfiguration(separateHead: $0.separateHead, depth: $0.depth, deviceRows: $0.deviceRows)
        }
    }

    static func load(
        from directory: URL,
        requestedContextTokens: Int? = nil,
        maximumKVBytes: UInt64? = nil,
        managedInputBudget: ManagedModelInputBudget? = nil,
        memoryPolicy: ModelMemoryPolicy? = nil,
        allowMemoryOvercommit: Bool = false,
        speculativeDecoding: Bool = false,
        cancellation: GGUFLoadCancellation = .init()
    ) throws -> GGUFRuntime {
        try cancellation.check()
        if let managedInputBudget {
            guard requestedContextTokens == managedInputBudget.maximumSequenceTokens,
                  let maximumKVBytes, maximumKVBytes > 0 else { throw ManagedModelMemoryError.invalidBudget }
        }
        let files = try FileManager.default.contentsOfDirectory(
            at: directory,
            includingPropertiesForKeys: [.fileSizeKey, .isRegularFileKey],
            options: [.skipsHiddenFiles]
        )
        let nextNHeads = GGUFValidatedFiles.nextNHeadFiles(among: files)
        let allGGUF = files.filter {
            $0.pathExtension.lowercased() == "gguf" && !nextNHeads.contains($0)
        }
        let projectorURL = allGGUF
            .filter(GGUFValidatedFiles.isProjector)
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
            .first
        let nonProjectors = allGGUF.filter { !GGUFValidatedFiles.isProjector($0) }
        let candidates = try (nonProjectors.isEmpty ? allGGUF : nonProjectors)
            .map { url -> (URL, Int64) in
                let values = try url.resourceValues(forKeys: [.fileSizeKey, .isRegularFileKey])
                guard values.isRegularFile == true else { return (url, 0) }
                return (url, Int64(values.fileSize ?? 0))
            }
            .filter { $0.1 > 0 }
            .sorted { lhs, rhs in
                if lhs.1 == rhs.1 { return lhs.0.lastPathComponent < rhs.0.lastPathComponent }
                return lhs.1 > rhs.1
            }
        guard let modelURL = candidates.first?.0 else {
            throw GGUFRuntimeError.noPrimaryModel
        }
        // Validate typed metadata and the declared payload extent before any
        // native weight allocation. Native metadata readers consume the frozen
        // header, not a later path reopen.
        let weights = try GGUFValidatedFiles.open(primary: modelURL)
        let validated = weights.files[0].metadata
        let mappedEmbeddingBytes = weights.mappedEmbeddingBytes
        // A managed budget admits exact native buffers; the head is outside it.
        let head = speculativeDecoding && managedInputBudget == nil
            ? GGUFMTPHead.discover(main: weights.files.map(\.metadata), mainURLs: weights.files.map(\.url),
                                   candidates: files) : nil
        let draftDepth = head == nil ? 0 : GGUFMTPHead.configuredDepth
        try cancellation.check()

        // llama_backend_init/free are process-global. LLMmini initializes once
        // and intentionally leaves cleanup to process teardown so a stale actor
        // deinit can never invalidate another runtime or smoke task.
        GGUFBackendLifetime.initializeOnce()
        var modelParameters = GGUFLoadPolicy.modelParameters(isLocalVolume: GGUFLoadPolicy.isLocalVolume(modelURL),
            mappedEmbeddingBytes: mappedEmbeddingBytes)
        if head?.location == .inline { modelParameters.load_mtp = true }
        // llama.cpp's own Metal allocation is measured from here; other
        // engines' buffers do not count (a 4.5 GB unrelated buffer did not
        // fail the decode it pushed past the limit).
        let allocatedBeforeModel = GGUFContextFitPolicy.allocatedBytes()
        let ownership = GGUFNativeLoadOwner(cancellation: cancellation)
        let model = try ownership.acquireModel {
            try GGUFNativeModelLoad.load(url: modelURL, parameters: modelParameters, cancellation: cancellation,
                loader: { _, parameters in GGUFNativeModelLoad.loadFiles(weights, parameters) })
        }
        try cancellation.check()
        let modelBytes = GGUFLoadPolicy.residentWeightBytes(llama_model_size(model),
            mappedEmbeddingBytes: mappedEmbeddingBytes)
        let modelFileBytes = UInt64(max(0, candidates.first?.1 ?? 0))
        let metalWeightBytes: UInt64
        if mappedEmbeddingBytes > 0 {
            // The weight estimate also includes CPU buffers and, for some
            // models, draft weights the target did not load.
            let measured = GGUFContextFitPolicy.ownBytes(allocatedNow: GGUFContextFitPolicy.allocatedBytes(),
                allocatedBefore: allocatedBeforeModel, modelFileBytes: 0)
            metalWeightBytes = min(modelBytes, measured ?? modelBytes)
        } else {
            metalWeightBytes = modelFileBytes
        }
        let ownBytes = { GGUFContextFitPolicy.ownBytes(allocatedNow: GGUFContextFitPolicy.allocatedBytes(),
            allocatedBefore: allocatedBeforeModel, modelFileBytes: metalWeightBytes) }

        let sizing: GGUFContextSizingResult
        do {
            let shape = try GGUFContextMetadataReader.shape(validated: validated, model: model, residentModelBytes: modelBytes)
            sizing = try GGUFContextSizingPolicy.select(
                shape: shape,
                physicalMemoryBytes: HostMemory.physicalBytes,
                requestedTokens: requestedContextTokens,
                maximumKVBytes: maximumKVBytes,
                memoryPolicy: memoryPolicy,
                allowMemoryOvercommit: allowMemoryOvercommit,
                gpuWorkingSetBytes: HostMemory.recommendedWorkingSetBytes
            )
            // The normal preference may clamp to the model's training limit.
            // Shared admission promised an exact context; fail before native
            // allocation, through the same model-freeing error path.
            try managedInputBudget?.validateNativeContextTokens(sizing.selectedTokens)
        } catch {
            throw error
        }
        let threads = Int32(max(1, min(8, ProcessInfo.processInfo.processorCount - 2)))
        func contextParameters(_ tokens: Int) -> llama_context_params {
            let requestedContext = UInt32(tokens)
            var contextParameters = llama_context_default_params()
            contextParameters.n_ctx = requestedContext
            contextParameters.n_batch = min(requestedContext, 2_048)
            contextParameters.n_ubatch = min(requestedContext, 512)
            contextParameters.n_threads = threads
            contextParameters.n_threads_batch = threads
            contextParameters.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO
            // Recurrent snapshots that let a rejected proposal be removed
            // exactly (upstream: `need_n_rs_seq()`, the draft depth).
            contextParameters.n_rs_seq = UInt32(draftDepth)
            contextParameters.swa_full = GGUFTextPrefixReusePolicy.keepsFullSlidingWindowCache(
                architecture: GGUFTextPrefixReusePolicy.architecture(of: model))
            return cancellation.installingAbortCallback(in: contextParameters)
        }
        // The window must also run a decode on this GPU (G1): a smaller one
        // is the useful answer, not "decode failed with code -3" at the first
        // reply. Automatic and chosen windows step down to 16K, a smaller own
        // choice is kept as it is, and a managed budget keeps its exact window.
        let limitBytes = HostMemory.recommendedWorkingSetBytes
        // Keep the per-token estimate anchored to the size of the resident
        // weights rather than the potentially shared Metal counter.
        let floor = managedInputBudget == nil
            ? min(sizing.selectedTokens, ModelLoadMemory.automaticFitFloorTokens) : sizing.selectedTokens
        let fitLog = Logger(subsystem: "io.github.abgitdev.llmmini", category: "GGUFContextFit")
        var fittedContext: OpaquePointer?
        let fittedTokens = try GGUFContextFitPolicy.fit(start: sizing.selectedTokens, floor: floor,
                                                        baseBytes: modelBytes, limitBytes: limitBytes) { tokens in
            try cancellation.check()
            let context = try ownership.acquireContext {
                guard let context = llama_init_from_model(model, contextParameters(tokens)) else {
                    try cancellation.check()
                    throw GGUFRuntimeError.contextAllocationFailed(tokens: tokens)
                }
                return context
            }
            let own = ownBytes()
            // Within the headroom (or above the limit) no decode can make it acceptable.
            let fits = try GGUFContextFitPolicy.check(ownBytes: own, limitBytes: limitBytes) == .probeDecode
                && GGUFContextFitPolicy.probeDecodeSucceeds(context: context, model: model, cancellation: cancellation)
            fitLog.info("context \(tokens, privacy: .public) tokens: own \(own ?? 0, privacy: .public) B, GPU limit \(limitBytes ?? 0, privacy: .public) B, fits \(fits, privacy: .public)")
            guard fits else { ownership.releaseContext(); return .doesNotFit(ownBytes: own) }
            fittedContext = context
            return .fits
        }
        guard let context = fittedContext else { throw GGUFRuntimeError.contextCreationFailed }
        let gpuOwnBytes = ownBytes()
        let allocatedContext = Int(llama_n_ctx(context))
        guard allocatedContext >= fittedTokens else {
            throw GGUFRuntimeError.contextAllocationFailed(tokens: fittedTokens)
        }
        let fittedSizing = fittedTokens == sizing.selectedTokens ? sizing : GGUFContextSizingResult(
            selectedTokens: fittedTokens,
            estimatedKVBytes: sizing.estimatedKVBytes / UInt64(max(1, sizing.selectedTokens)) * UInt64(fittedTokens),
            safeKVBytes: sizing.safeKVBytes, wasAutomaticallyReduced: true, limitedByGPU: true)
        _ = try ownership.acquireVocab { llama_model_get_vocab(model) }
        let templateSource = llama_model_chat_template(model, nil).map {
            String(cString: $0)
        }
        let promptFamily: GGUFPromptFamily
        if let templateSource,
           templateSource.contains("<atem:function_calls>"),
           templateSource.contains("reasoning_strength") {
            promptFamily = .onyxATEM
        } else if let templateSource, GemmaToolProtocol.supports(template: templateSource) {
            promptFamily = .gemmaTools
        } else if let templateSource, GGUFPromptFormatter.supportsQwen4(templateSource) {
            promptFamily = .qwen4
        } else if let templateSource,
                  templateSource.contains("<|turn>"),
                  templateSource.contains("<turn|>") {
            promptFamily = .gemmaTurn
        } else if templateSource != nil {
            promptFamily = .embedded
        } else {
            promptFamily = .generic
        }
        let maximumDecodeBatchTokens = Int(llama_n_batch(context))
        guard maximumDecodeBatchTokens > 0,
              maximumDecodeBatchTokens <= Int(Int32.max)
        else {
            throw GGUFRuntimeError.contextCreationFailed
        }
        try ownership.acquireBatch { llama_batch_ext_init(context) }
        if let head, draftDepth > 0 {
            if let draft = try makeDraft(head: head, depth: draftDepth, model: model, context: context,
                                         vocabularySize: llama_vocab_n_tokens(llama_model_get_vocab(model)),
                                         parameters: contextParameters(allocatedContext), cancellation: cancellation) {
                try ownership.attachDraft(draft)
                if GGUFContextFitPolicy.check(ownBytes: ownBytes(), limitBytes: limitBytes) == .doesNotFit {
                    ownership.discardDraft()
                    llama_set_embeddings_nextn(context, false, false)
                }
            }
        }
        let resources = try ownership.transfer()
        try cancellation.check()
        return GGUFRuntime(
            native: resources,
            contextTokens: allocatedContext,
            contextSizing: fittedSizing,
            maximumDecodeBatchTokens: maximumDecodeBatchTokens,
            promptFamily: promptFamily,
            templateSource: templateSource,
            projectorURL: projectorURL,
            managedInputBudget: managedInputBudget,
            loadedWeightBytes: modelBytes,
            gpuOwnBytes: gpuOwnBytes,
            gpuLimitBytes: limitBytes
        )
    }

    /// Builds the draft side the way upstream does
    /// (`common_speculative_init_result`, `common_speculative_impl_draft_mtp`):
    /// an MTP context on the head's model sized like the target, target rows
    /// on the device when possible, host rows otherwise. Any mismatch or
    /// failure returns nil and the target runs plain; only cancellation throws.
    private static func makeDraft(head: GGUFMTPHead, depth: Int, model: OpaquePointer, context: OpaquePointer,
                                  vocabularySize: Int32, parameters: llama_context_params,
                                  cancellation: GGUFLoadCancellation) throws -> GGUFDraftResources? {
        let log = Logger(subsystem: "io.github.abgitdev.llmmini", category: "GGUFSpeculative")
        let recurrent = llama_model_is_recurrent(model) || llama_model_is_hybrid(model)
        guard !recurrent || llama_n_rs_seq(context) >= UInt32(depth) else {
            log.info("draft disabled: no recurrent rollback")
            return nil
        }
        var headModel: OpaquePointer?
        var draftContext: OpaquePointer?
        var built = false
        defer {
            if !built {
                if let draftContext { llama_free(draftContext) }
                if let headModel { llama_model_free(headModel) }
                llama_set_embeddings_nextn(context, false, false)
            }
        }
        if case .separate(let url) = head.location {
            guard let files = try? GGUFValidatedFiles.open(primary: url) else { return nil }
            var headParameters = GGUFLoadPolicy.modelParameters(isLocalVolume: GGUFLoadPolicy.isLocalVolume(url),
                                                                mappedEmbeddingBytes: 0)
            headParameters.load_mtp = true
            do {
                headModel = try GGUFNativeModelLoad.load(url: url, parameters: headParameters, cancellation: cancellation,
                    loader: { _, parameters in GGUFNativeModelLoad.loadFiles(files, parameters) })
            } catch is CancellationError {
                throw CancellationError()
            } catch {
                log.info("draft disabled: separate head did not load")
                return nil
            }
        }
        let draftModel = headModel ?? model
        let width = llama_model_n_embd_out(draftModel)
        guard llama_model_n_layer_nextn(draftModel) == 1, width > 0, width == llama_model_n_embd_out(model),
              llama_vocab_n_tokens(llama_model_get_vocab(draftModel)) == vocabularySize else {
            log.info("draft disabled: head does not match the model")
            return nil
        }
        llama_set_embeddings_nextn(context, true, false)
        var deviceRows = llama_set_embeddings_nextn_dev(context, true)
#if DEBUG
        if GGUFMTPHead.hostRowsForTesting, deviceRows { llama_set_embeddings_nextn_dev(context, false); deviceRows = false }
#endif
        var draftParameters = parameters
        draftParameters.ctx_type = LLAMA_CONTEXT_TYPE_MTP
        draftParameters.n_rs_seq = 0
        draftParameters.ctx_other = context
        try cancellation.check()
        draftContext = llama_init_from_model(draftModel, draftParameters)
        try cancellation.check()
        guard let draftContext, llama_get_ctx_other(draftContext) != context else {
            log.info("draft disabled: no separate draft context")
            return nil
        }
        llama_set_embeddings_nextn(draftContext, true, true)
        if deviceRows { deviceRows = llama_set_ctx_state_src(draftContext, context) }
        if !deviceRows {
            _ = llama_set_ctx_state_src(draftContext, nil)
            _ = llama_set_embeddings_nextn_dev(context, false)
        }
        guard let batch = llama_batch_ext_init(draftContext) else { return nil }
        built = true
        log.info("draft ready: depth \(depth, privacy: .public), rows \(deviceRows ? "device" : "host", privacy: .public)")
        return GGUFDraftResources(model: headModel, context: draftContext, batch: batch, depth: depth,
                                  width: Int(width), deviceRows: deviceRows, release: .init())
    }

    func generate(
        messages: [GGUFChatMessage],
        temperature: Float,
        topP: Float,
        topK: Int,
        sampling: GenerateParameters? = nil,
        maximumOutputTokens: Int,
        options: GGUFPromptOptions = .standard
    ) -> GGUFGeneration {
        let inspection = options.contextInspection
        return GGUFGeneration(afterCompletion: {
            if let inspection { inspection.recorder.startMeasurement(inspection.id) }
        }) { continuation in
            do {
                try await self.runGeneration(
                    messages: messages,
                    temperature: temperature,
                    topP: topP,
                    topK: topK,
                    sampling: sampling,
                    maximumOutputTokens: maximumOutputTokens,
                    options: options,
                    continuation: continuation
                )
            } catch GGUFRuntimeError.decodeFailed(let code) where code < -1 {
                throw GGUFRuntimeError.generationDecodeFailure(code: code, contextTokens: self.configuredContextTokens,
                    ownBytes: self.gpuOwnBytes, limitBytes: self.gpuLimitBytes)
            }
        }
    }

    /// Formats and tokenizes a complete text conversation without clearing the
    /// live KV state or decoding a token. This lets the UI reject an attachment
    /// that cannot leave room for its requested answer before generation starts.
    @discardableResult
    func preflight(
        messages: [GGUFChatMessage],
        maximumOutputTokens: Int,
        options: GGUFPromptOptions = .standard,
        requiredLiteralMarkers: [String] = []
    ) throws -> Int {
        try Task.checkCancellation()
        let prepared = try preparedPrompt(
            messages: messages,
            maximumOutputTokens: maximumOutputTokens,
            options: options
        )
        if !requiredLiteralMarkers.isEmpty {
            try AgentModelHandoffPolicy.validateRenderedTemplate(
                formattedPrompt(messages, options: options), markers: requiredLiteralMarkers)
        }
        return prepared.promptTokenCount
    }

    /// The exact prompt token identifiers a pass would decode, without clearing
    /// memory, decoding, or generating anything. Research seam for the KV-reuse
    /// study: it makes the "is the next prompt an extension of the last one"
    /// question answerable from the real template and vocabulary in
    /// milliseconds, instead of only from a multi-minute physical run.
    func promptTokenIdentifiers(
        messages: [GGUFChatMessage],
        maximumOutputTokens: Int,
        options: GGUFPromptOptions = .standard
    ) throws -> [Int32] {
        try Task.checkCancellation()
        return try preparedPrompt(
            messages: messages,
            maximumOutputTokens: maximumOutputTokens,
            options: options
        ).tokens
    }

    /// Debug-only, and **not** passive: unlike the trace, this clears and
    /// refills the live KV cache. It must never be reachable from a shipping
    /// build, which is what the `#if DEBUG` below is for.
    ///
    /// Whether this model's memory can actually give a tail back. A prefix-reuse
    /// design rests on `llama_memory_seq_rm` returning true for a *partial*
    /// removal, which the headers document as allowed to fail — recurrent and
    /// sliding-window memories are the documented cases. Nothing here is reused:
    /// the probe decodes a short prompt, asks for its tail back, reports the
    /// answer, and clears the memory exactly as a normal pass would.
#if DEBUG
    func partialTailRemovalProbe(
        messages: [GGUFChatMessage],
        maximumOutputTokens: Int,
        options: GGUFPromptOptions = .standard
    ) throws -> String {
        let prepared = try preparedPrompt(
            messages: messages,
            maximumOutputTokens: maximumOutputTokens,
            options: options
        )
        guard prepared.tokens.count > 8 else {
            throw GGUFRuntimeError.tokenizeFailed
        }
        let memory = llama_get_memory(context)
        reusableEvaluatedTokens = []
        reusableCacheEpoch = nil
        draftSyncedTokens = nil
        tracePreviousPromptTokens = []
        tracePreviousEvaluatedTokens = []
        llama_memory_clear(memory, true)
        defer {
            llama_memory_clear(memory, true)
            reusableEvaluatedTokens = []
            reusableCacheEpoch = nil
        }

        let prefillStarted = ContinuousClock.now
        for range in GGUFDecodeBatchPlan.ranges(
            tokenCount: prepared.tokens.count,
            maximumBatchTokens: maximumDecodeBatchTokens
        ) {
            llama_batch_ext_clear(batch)
            for index in range {
                try ggufBatchAdd(
                    batch,
                    token: prepared.tokens[index],
                    position: Int32(index),
                    logits: index == prepared.tokens.count - 1
                )
            }
            let decode = llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch)
            guard decode == 0 else {
                throw GGUFRuntimeError.decodeFailed(decode)
            }
        }

        let prefillSeconds = prefillStarted.duration(to: .now).seconds
        let filled = prepared.tokens.count
        let posMinBefore = llama_memory_seq_pos_min(memory, 0)
        let posMaxBefore = llama_memory_seq_pos_max(memory, 0)
        let keep = Int32(filled - 4)
        let removed = llama_memory_seq_rm(memory, 0, keep, -1)
        let posMaxAfter = llama_memory_seq_pos_max(memory, 0)

        return """
        decodedTokens=\(filled)
        prefillSeconds=\(String(format: "%.2f", prefillSeconds))
        prefillTokensPerSecond=\(String(format: "%.1f", Double(filled) / max(0.001, prefillSeconds)))
        isRecurrent=\(llama_model_is_recurrent(model))
        isHybrid=\(llama_model_is_hybrid(model))
        canShift=\(llama_memory_can_shift(memory))
        posBefore=[\(posMinBefore)...\(posMaxBefore)]
        partialSeqRm(keep=\(keep))=\(removed)
        posMaxAfter=\(posMaxAfter)
        """
    }
#endif

    private func runGeneration(
        messages: [GGUFChatMessage],
        temperature: Float,
        topP: Float,
        topK: Int,
        sampling: GenerateParameters?,
        maximumOutputTokens: Int,
        options: GGUFPromptOptions,
        continuation: AsyncThrowingStream<GGUFGenerationEvent, Error>.Continuation
    ) async throws {
        let contextTiming = options.wallClock?.begin(.contextBuild)
        defer { contextTiming?.end() }
        defer {
            options.promptProcessingProgress?.finish()
            options.generationTokenProgress?.finish()
        }
        try Task.checkCancellation()
#if DEBUG
        hasStartedRealGenerationForCompactObservation = true
        if let observer = realCompactPreparedInputObserverForTesting {
            try observer.requireValid()
            guard messages.allSatisfy({ $0.mediaPaths.isEmpty && $0.mediaData.isEmpty })
            else { throw RealCompactPreparedInputError.invalidInput }
        }
#endif
        let prepared = try preparedPrompt(
            messages: messages,
            maximumOutputTokens: maximumOutputTokens,
            options: options
        )

#if DEBUG
        if let observer = realCompactPreparedInputObserverForTesting {
            guard prepared.multimodal == nil, let formatted = prepared.realCompactFormattedPromptForTesting
            else { throw RealCompactPreparedInputError.invalidInput }
            let logical = try RealCompactPreparedInputEncoding.gguf(messages: messages,
                temperature: temperature, topP: topP, topK: topK, requestedOutputTokens: maximumOutputTokens,
                actualOutputLimit: prepared.outputLimit, options: options)
            try observer.record(logicalInputJSON: logical, toolSchemaJSON: options.tools?.schemaJSON ?? "[]",
                toolNames: options.tools?.names ?? [], preparedTokenIDs: prepared.tokens,
                preparedTokenShape: [prepared.tokens.count], formattedPromptUTF8: Data(formatted.utf8), hasMedia: false)
            try Task.checkCancellation()
        }
#endif
#if DEBUG
        if GGUFPrefixTrace.isEnabled {
            GGUFPrefixTrace.record(GGUFPrefixTraceRecord(
                passIndex: tracePassIndex,
                previousPromptTokens: tracePreviousPromptTokens.count,
                previousEvaluatedTokens: tracePreviousEvaluatedTokens.count,
                newPromptTokens: prepared.tokens.count,
                commonPrefixWithPreviousPrompt: GGUFPrefixTrace.commonPrefixLength(
                    tracePreviousPromptTokens,
                    prepared.tokens
                ),
                commonPrefixWithPreviousEvaluated: GGUFPrefixTrace.commonPrefixLength(
                    tracePreviousEvaluatedTokens,
                    prepared.tokens
                ),
                multimodal: prepared.multimodal != nil
            ))
            tracePassIndex += 1
            // A pass that throws leaves a partially filled cache, so the
            // retained state is dropped now and only rebuilt on success.
            tracePreviousPromptTokens = []
            tracePreviousEvaluatedTokens = []
        }

#endif

        if let validate = options.validatePreparedInput {
            guard prepared.multimodal == nil,
                  options.tools?.names.isEmpty != false,
                  let validateSource = options.validateSourceImmediatelyBeforeDispatch else { throw KnowledgeError.stale }
            try await validate()
            try Task.checkCancellation()
            // This runs on the native worker actor after its last suspension.
            // No await is permitted between this exact-source check and prefill.
            try validateSource()
            try managedInputBudget?.validatePreparedTokenCount(prepared.tokens.count)
        } else if options.validateSourceImmediatelyBeforeDispatch != nil { throw KnowledgeError.stale }
        let memory = llama_get_memory(context)
        let architecture = GGUFTextPrefixReusePolicy.architecture(of: model)
        let recurrentState = llama_model_is_recurrent(model) || llama_model_is_hybrid(model)
        let recurrentCheckpoint = recurrentState
            && GGUFCacheReuseRule.allowsRecurrentCheckpoint(architecture: architecture, inklingProtocol: inklingProtocol)
        let recurrentAppend = recurrentState
            && GGUFCacheReuseRule.continuesRecurrentState(architecture: architecture, inklingProtocol: inklingProtocol)
        // A reduced sliding-window cache cannot shift (llama.cpp reports
        // can_shift false for it), but trims and checkpoints are exact by
        // `GGUFCacheReuseRule`; nothing here shifts positions.
        let reuseSupported = prepared.multimodal == nil
            && (recurrentAppend || recurrentCheckpoint
                || !recurrentState && (llama_memory_can_shift(memory) || slidingWindowTokens != nil))
        if let inspection = options.contextInspection, prepared.multimodal == nil {
            let runID = inspection.recorder.snapshot.runID
            if inspectedRunID == runID, !inspectedPromptTokens.isEmpty {
                let common = GGUFPrefixTrace.commonPrefixLength(inspectedPromptTokens, prepared.tokens)
                if common < inspectedPromptTokens.count {
                    inspection.recorder.update(inspection.id) { $0.cacheBreakAtToken = common }
                    Logger(subsystem: "io.github.abgitdev.llmmini", category: "PromptCheckpoint").info(
                        "GGUF cache break at \(common) tokens")
                }
            }
            inspectedPromptTokens = prepared.tokens
            inspectedRunID = runID
        } else {
            inspectedPromptTokens = []
            inspectedRunID = nil
        }
        let reusePlan = GGUFTextPrefixReusePolicy.plan(
            cachedEvaluatedTokens: reusableEvaluatedTokens,
            promptTokens: prepared.tokens,
            enabled: GGUFTextPrefixReusePolicy.isEnabled,
            supported: reuseSupported,
            sameEpoch: reusableCacheEpoch == options.cacheEpoch
        )
        let cachedTokenCount = reusableEvaluatedTokens.count
        let previousCheckpoint = promptCheckpoint
        let reuseAction = GGUFCacheReuseRule.action(plan: reusePlan, cachedTokens: cachedTokenCount,
            recurrent: recurrentState, positionMin: Int(llama_memory_seq_pos_min(memory, 0)),
            slidingWindow: slidingWindowTokens, checkpointTokens: previousCheckpoint?.tokenCount,
            allowRecurrentCheckpoint: recurrentCheckpoint)

        // Speculation only on text turns, with the head set up at load and
        // the setting still on; a draft cache out of step means a cold start.
        let speculating = draftBackend != nil && AppSettings.speculativeDecoding && prepared.multimodal == nil
        let draftReady = speculating ? draftSyncedTokens : nil
        let mtpStatus: MTPPassStatus? = draftBackend == nil ? nil
            : !AppSettings.speculativeDecoding ? .disabled : prepared.multimodal != nil ? .visualInput : .ready

        // Transactional invalidation: cancellation or any failure leaves no
        // metadata that could make the next pass trust a partial cache.
        reusableEvaluatedTokens = []
        reusableCacheEpoch = nil
        promptCheckpoint = nil
        draftSyncedTokens = nil

        var decodeStartIndex = 0
        switch reuseAction {
        case .keep(let keep) where (!speculating
                || draftReady == keep && draftBackend?.draftPositionMax == Int32(keep - 1))
            && retainMemoryPrefix(tokenCount: keep, previousTokenCount: cachedTokenCount, extendsOnly: recurrentState):
            decodeStartIndex = keep
        case .restoreCheckpoint(let tokens) where !speculating && previousCheckpoint?.restore(context: context) == true:
            decodeStartIndex = tokens
        default:
            llama_memory_clear(memory, true)
        }
        if speculating, decodeStartIndex == 0 { draftBackend?.reset() }
        let promptDraft = speculating ? draftBackend : nil
        let softInterruption = options.passCapture
        var safelyEvaluatedPrompt = decodeStartIndex
        var safelyEvaluatedGenerated: [llama_token] = []
        var cacheIsValid = true
        var newPromptCheckpoint: GGUFPromptCheckpoint?
        defer {
            if softInterruption?.wasRequested == true, cacheIsValid,
               GGUFTextPrefixReusePolicy.isEnabled, reuseSupported, prepared.multimodal == nil {
                reusableEvaluatedTokens = Array(prepared.tokens.prefix(safelyEvaluatedPrompt)) + safelyEvaluatedGenerated
                reusableCacheEpoch = options.cacheEpoch
                promptCheckpoint = newPromptCheckpoint
                if speculating { draftSyncedTokens = reusableEvaluatedTokens.count }
            }
            if softInterruption?.wasRequested == true {
                softInterruption?.recordCacheRetention(reusableEvaluatedTokens.isEmpty ? "discarded_or_unsupported" : "gguf_evaluated_prefix",
                    tokens: reusableEvaluatedTokens.count)
            }
        }
        try configureSampler(
            temperature: temperature,
            topP: topP,
            topK: topK,
            sampling: sampling,
            promptTokens: prepared.tokens,
            // An Agent may mention tool syntax while reasoning. A lazy grammar
            // cannot distinguish that text from an intended call and would
            // force its remaining answer into a tool. Parse the model's own
            // output after generation instead.
            toolGrammar: options.toolGrammar(for: promptFamily),
            toolGrammarTrigger: promptFamily == .gemmaTools
                ? "(<\\|tool_call>)" : "(<llmini_tool_call>)"
        )
        if let inspection = options.contextInspection {
            inspection.recorder.update(inspection.id) {
                $0.prepared = true
                $0.promptTokens = prepared.promptTokenCount
                if prepared.multimodal == nil {
                    $0.reusedTokens = decodeStartIndex
                    $0.evaluatedTokens = prepared.tokens.count - decodeStartIndex
                    $0.cache = decodeStartIndex > 0 ? .reused : .fresh
                    if decodeStartIndex == 0 {
                        $0.cacheInvalidationSegment = !reuseSupported ? "cache/reuse-unsupported"
                            : !GGUFTextPrefixReusePolicy.isEnabled ? "cache/reuse-disabled"
                            : cachedTokenCount == 0 ? "cache/checkpoint-unavailable"
                            : $0.cacheBreakAtToken != nil ? "template/rendered-history" : "cache/epoch-or-retain-failed"
                    }
                }
            }
        }
        let prefillStarted = ContinuousClock.now
        contextTiming?.end()
        let prefillTiming = options.wallClock?.begin(.prefill)
        defer { prefillTiming?.end() }
        var position: Int32
        if let multimodal = prepared.multimodal {
            llama_memory_clear(memory, true)
            guard let multimodalContext else {
                throw GGUFRuntimeError.visionProjectorLoadFailed
            }
            position = try GGUFMultimodalChunkEvaluator.evaluate(
                chunkCount: mtmd_input_chunks_size(multimodal.chunks)
            ) { index, chunkStart, logitsLast, nextPosition in
                guard let chunk = mtmd_input_chunks_get(multimodal.chunks, index) else {
                    return -1
                }
                return mtmd_helper_eval_chunk_single(
                    multimodalContext,
                    context,
                    chunk,
                    chunkStart,
                    0,
                    Int32(maximumDecodeBatchTokens),
                    logitsLast,
                    &nextPosition
                )
            }
        } else {
            // The caches a trim cannot bring back, saved where the next pass
            // still matches: before the generation prompt's last tokens, which
            // the history rendering does not repeat (gemma: the last 4 of 4,298
            // differed in the product run), then the rest of the prompt.
            let checkpointAt = (recurrentCheckpoint || (slidingWindowTokens != nil && !recurrentState))
                && GGUFTextPrefixReusePolicy.isEnabled
                && reuseSupported ? GGUFPromptCheckpoint.position(promptTokens: prepared.tokens.count) : nil
            do {
                if let checkpointAt, checkpointAt > decodeStartIndex {
                    try decodeTextPrompt(Array(prepared.tokens.prefix(checkpointAt)), startingAt: decodeStartIndex,
                        progress: options.promptProcessingProgress, draft: promptDraft,
                        evaluated: { safelyEvaluatedPrompt = $0 })
                    newPromptCheckpoint = GGUFPromptCheckpoint.save(context: context, tokenCount: checkpointAt)
                    try decodeTextPrompt(prepared.tokens, startingAt: checkpointAt, draft: promptDraft,
                        evaluated: { safelyEvaluatedPrompt = $0 })
                } else {
                    try decodeTextPrompt(
                        prepared.tokens,
                        startingAt: decodeStartIndex,
                        progress: options.promptProcessingProgress,
                        draft: promptDraft,
                        evaluated: { safelyEvaluatedPrompt = $0 }
                    )
                }
            } catch is CancellationError {
                throw CancellationError()
            } catch where decodeStartIndex > 0 {
                // Reuse is only an optimization. If the retained state is
                // rejected by llama.cpp, clear it and retry the full prefill.
                // The cold retry has a different denominator; discard the
                // measurement instead of moving its percentage backwards.
                options.promptProcessingProgress?.finish()
                llama_memory_clear(memory, true)
                promptDraft?.reset()
                decodeStartIndex = 0
                safelyEvaluatedPrompt = 0
                newPromptCheckpoint = nil
                if let inspection = options.contextInspection {
                    inspection.recorder.update(inspection.id) {
                        $0.reusedTokens = 0; $0.evaluatedTokens = prepared.tokens.count
                        $0.cache = .fresh; $0.cacheInvalidationSegment = "cache/retain-failed"
                    }
                }
                do {
                    try decodeTextPrompt(prepared.tokens, startingAt: 0, draft: promptDraft,
                        evaluated: { safelyEvaluatedPrompt = $0 })
                } catch { if !(error is CancellationError) { cacheIsValid = false }; throw error }
            } catch { cacheIsValid = false; throw error }
            position = Int32(prepared.tokens.count)
        }
        let prefillSeconds = ContextInspectionRecorder.seconds(prefillStarted.duration(to: .now))
        prefillTiming?.end()
        let decodeTiming = options.wallClock?.begin(.decode)
        defer { decodeTiming?.end() }
        if let inspection = options.contextInspection {
            inspection.recorder.update(inspection.id) { $0.prefillSeconds = prefillSeconds }
        }
        let start = ContinuousClock.now
        var generated = 0
        var evaluatedGeneratedTokens: [llama_token] = []
        var reachedEndOfGeneration = false
        var lastProgressSeconds = 0.0
        var pendingUTF8: [UInt8] = []
        var nativeToolOutput = ""
        var nativeCallComplete = false
        let roleProbeMessages = AgentForeignRoleBoundaryPolicy.probeMessages.compactMap { message -> GGUFChatMessage? in
            guard let role = message["role"] as? String, let content = message["content"] as? String else { return nil }
            return GGUFChatMessage(role: role, content: content)
        }
        let roleProbe = options.isAgentPass ? (try? formattedPrompt(roleProbeMessages, options: options)) : nil
        let probeToolName = options.tools?.names.sorted().first
        let toolRoleProbe = options.isAgentPass ? probeToolName.flatMap { name -> String? in
            var toolMessages = roleProbeMessages.prefix(1).map { $0 }
            var assistant = GGUFChatMessage(role: "assistant", content: "")
            assistant.toolCalls = [ToolCall(function: .init(name: name, arguments: [:] as [String: JSONValue]),
                                            id: "role_boundary_probe")]
            toolMessages.append(assistant)
            var tool = GGUFChatMessage(role: "tool", content: "LLMiniRoleBoundaryProbeTool", name: name)
            tool.toolCallID = "role_boundary_probe"
            toolMessages.append(tool)
            return try? formattedPrompt(toolMessages, options: options)
        } : nil
        var foreignRoleBoundary = options.isAgentPass ? AgentForeignRoleBoundaryStream(markers:
            GGUFAgentRoleBoundary.markers(family: promptFamily, harmony: harmonyProtocol,
                renderedProbe: roleProbe, renderedToolProbe: toolRoleProbe),
            renderedSuffix: prepared.renderedSuffix) : nil
        var pendingProtocolUTF8: [UInt8] = []
        var pendingRepetitionUTF8: [UInt8] = []
        var pendingForeignVisibleBytes: [UInt8] = []
        var safeForeignText = ""
        let reasoningBudget = options.isAgentPass ? options.reasoningBudget
            : ReasoningBudgetPolicy.fittedChatTokens(options.reasoningBudget, outputLimit: prepared.outputLimit)
        let budget = reasoningBudgetTracker(reasoningBudget, renderedSuffix: prepared.renderedSuffix,
            isAgentPass: options.usesAgentDecoding, level: options.reasoningStrength,
            codeGuard: options.isAgentPass && AgentReasoningDiscipline.guardsCode(
                kind: options.passCapture?.reasoningBudgetKind, phase: options.passCapture?.reasoningPhase))
        budget?.recordLimit(budget: reasoningBudget, inspection: options.contextInspection)
        var measuredSegment = ReasoningSegmentTracker(renderedSuffix: prepared.renderedSuffix)
        var inklingSpeller = InklingToolProtocol.SegmentSpeller()
        options.generationTokenProgress?.prepare(renderedSuffix: prepared.renderedSuffix)
        let startedInsideReasoning = measuredSegment.isReasoning
        let repetition = options.isAgentPass ? options.passCapture.map {
            $0.markProducerObservation()
            return AgentRepetitionStream(capture: $0, renderedSuffix: prepared.renderedSuffix)
        } : nil
        // Keep special tokens and UTF-8 pieces private until the pass ends.
        // Display omits some special closers; the Agent's actual context
        // bounds this temporary tape without imposing another output cap.
        var agentReasoningBytes: [UInt8] = []
        var harmonyBoundary = harmonyProtocol ? HarmonyToolProtocol.Stream(renderedSuffix: prepared.renderedSuffix) : nil
        var harmonyBoundaryUTF8: [UInt8] = []
        if promptFamily == .qwen4, prepared.renderedSuffix.hasSuffix("<think>") {
            continuation.yield(.chunk("<think>"))
        } else if let opener = GGUFGemmaThoughtPrefill.echo(family: promptFamily, renderedSuffix: prepared.renderedSuffix) {
            continuation.yield(.chunk(opener))
            nativeToolOutput = opener
        }
        if let inspection = options.contextInspection, let mtpStatus {
            inspection.recorder.update(inspection.id) { $0.mtpStatus = mtpStatus }
        }
        var speculation = speculating ? GGUFSpeculation(depth: draftBackend?.depth ?? 0) : nil
        // Cancellation, a stop or an error between verifications: no
        // unverified proposal stays in either cache.
        defer {
            if speculation?.hasUnverifiedTail == true, let draftBackend,
               speculation?.settle(at: position, backend: draftBackend) != true { cacheIsValid = false }
        }
        while generated < prepared.outputLimit {
            let tokenStarted = ContinuousClock.now
            try Task.checkCancellation()
            guard let sampler else { throw GGUFRuntimeError.contextCreationFailed }
            let token: llama_token
            let sampleIndex = speculation?.sampleIndex ?? -1
            if let forced = budget?.nextForcedToken() {
                // The sampler chain (grammar included) must see the forced
                // token as if it had chosen it.
                token = llama_token(forced)
                llama_sampler_accept(sampler, token)
            } else {
                if let budget, budget.refusesOpening, let logits = llama_get_logits_ith(context, sampleIndex) {
                    for id in budget.openIDs { logits[id] = -.infinity }
                }
                token = llama_sampler_sample(sampler, context, sampleIndex)
            }
#if DEBUG
            GGUFTokenObserverForTesting.sampled?(Int(token))
#endif
            if generated == 0 { options.promptProcessingProgress?.finish() }
            budget?.observe(Int(token), text: budget?.readsReasoningText == true
                ? String(decoding: tokenBytes(token, special: true), as: UTF8.self) : nil)
            let endingBytes = harmonyProtocol ? tokenBytes(token, special: true) : []
            let ending = String(decoding: endingBytes, as: UTF8.self)
            let literalTerminal = harmonyBoundary?.insideToolString == true && ["<|call|>", "<|return|>"].contains(ending)
            if harmonyBoundary != nil {
                harmonyBoundaryUTF8 += endingBytes
                if let text = String(bytes: harmonyBoundaryUTF8, encoding: .utf8) {
                    _ = harmonyBoundary!.consume(text); harmonyBoundaryUTF8.removeAll(keepingCapacity: true)
                }
            }
            if !literalTerminal && (llama_vocab_is_eog(vocab, token) || (harmonyProtocol && ending == "<|call|>")) {
                if harmonyProtocol, ["<|call|>", "<|return|>"].contains(ending) {
                    // The strict reader needs the actual terminator, not a
                    // generic successful-stop flag or merely balanced JSON.
                    continuation.yield(.chunk(ending))
                    options.stoppedPassCapture?.append(ending)
                    if options.isAgentPass { agentReasoningBytes.append(contentsOf: ending.utf8) }
                }
                reachedEndOfGeneration = true
                break
            }
            if inklingForeignRoleTokens.contains(token) {
                // The model opened a user, system or tool message: its turn is over.
                options.foreignRoleBoundaryState?.recordStop()
                reachedEndOfGeneration = true
                break
            }

            if generated == 0, let inspection = options.contextInspection {
                inspection.recorder.firstOutput(inspection.id)
            }
            let protocolBytes = tokenBytes(token, special: true)
            pendingRepetitionUTF8.append(contentsOf: protocolBytes)
            let repetitionText = String(bytes: pendingRepetitionUTF8, encoding: .utf8)
            if repetitionText != nil { pendingRepetitionUTF8.removeAll(keepingCapacity: true) }
            if repetition?.consumeToken(Int(token), text: repetitionText ?? "",
                                        reasoning: measuredSegment.isReasoning) == true { throw CancellationError() }
            if options.isAgentPass { agentReasoningBytes.append(contentsOf: protocolBytes) }
            let protocolToken = String(decoding: protocolBytes, as: UTF8.self)
            let decodedToken = inklingProtocol ? inklingSpeller.spell(protocolToken) : protocolToken
            options.generationTokenProgress?.recordToken(decoded: decodedToken)
            let wasReasoning = measuredSegment.isReasoning
            measuredSegment.consume(decodedToken)
            if let inspection = options.contextInspection {
                inspection.recorder.recordToken(inspection.id,
                    reasoning: wasReasoning || measuredSegment.isReasoning,
                    seconds: ContextInspectionRecorder.seconds(tokenStarted.duration(to: .now)))
            }
            if foreignRoleBoundary != nil {
                pendingProtocolUTF8.append(contentsOf: protocolBytes)
                pendingForeignVisibleBytes.append(contentsOf: tokenBytes(token))
                if let raw = String(bytes: pendingProtocolUTF8, encoding: .utf8) {
                    pendingProtocolUTF8.removeAll(keepingCapacity: true)
                    options.stoppedPassCapture?.append(raw)
                    safeForeignText += foreignRoleBoundary!.consume(raw)
                    if foreignRoleBoundary!.didStop {
                        options.foreignRoleBoundaryState?.recordStop()
                        // Usually the opener occupies its own tokens. A piece
                        // may also contain preceding safe text; preserve it.
                        if !safeForeignText.isEmpty,
                           let prefix = try? tokenize(safeForeignText, addSpecial: false) {
                            let visible = prefix.flatMap { tokenBytes($0) }
                            if !visible.isEmpty { continuation.yield(.chunk(String(decoding: visible, as: UTF8.self))) }
                        }
                        pendingForeignVisibleBytes.removeAll()
                        safeForeignText = ""
                        reachedEndOfGeneration = true
                        break
                    }
                    if !foreignRoleBoundary!.hasPending {
                        pendingUTF8.append(contentsOf: pendingForeignVisibleBytes)
                        pendingForeignVisibleBytes.removeAll(keepingCapacity: true)
                        safeForeignText = ""
                    }
                }
            } else {
                pendingUTF8.append(contentsOf: tokenBytes(token))
            }
            if let chunk = String(bytes: pendingUTF8, encoding: .utf8) {
                pendingUTF8.removeAll(keepingCapacity: true)
                if !chunk.isEmpty {
                    continuation.yield(.chunk(chunk))
                    if !options.isAgentPass, promptFamily == .gemmaTools, options.tools != nil {
                        nativeToolOutput += chunk
                        if nativeToolOutput.hasSuffix(GemmaToolProtocol.callEnd),
                           let calls = try? GemmaToolProtocol.parseGeneratedOutput(nativeToolOutput), calls.count == 1 {
                            nativeCallComplete = true
                        }
                    }
                }
            }

            let decodeStarted = ContinuousClock.now
            var decode: Int32 = 0
            if speculation != nil, let draftBackend {
                // Only this verified token is committed; proposals evaluated
                // with it stay unverified until the sampler emits them.
                do {
                    _ = try speculation!.commit(token, at: position,
                        remaining: prepared.outputLimit - generated - 1, backend: draftBackend)
                } catch { cacheIsValid = false; throw error }
            } else {
                llama_batch_ext_clear(batch)
                do {
                    try ggufBatchAdd(batch, token: token, position: position, logits: true)
                } catch {
                    cacheIsValid = false
                    throw error
                }
                decode = llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch)
            }
            if let inspection = options.contextInspection {
                let elapsed = ContextInspectionRecorder.seconds(decodeStarted.duration(to: .now))
                inspection.recorder.recordDecodeTime(inspection.id,
                    reasoning: wasReasoning || measuredSegment.isReasoning, seconds: elapsed)
            }
            guard decode == 0 else { cacheIsValid = false; throw GGUFRuntimeError.decodeFailed(decode) }
            safelyEvaluatedGenerated.append(token)
#if DEBUG
            options.realManagedProducerSpan?.sampled()
#endif
            if GGUFPrefixTrace.isEnabled || GGUFTextPrefixReusePolicy.isEnabled {
                evaluatedGeneratedTokens.append(token)
            }
            position += 1
            generated += 1
            // Gemma's closing call marker is not an EOG token. Stop only once
            // the complete call has validated and this token's KV accounting
            // has joined, before the model can fabricate its own tool result.
            if nativeCallComplete { reachedEndOfGeneration = true; break }
            let liveElapsed = max(0.001, start.duration(to: .now).seconds)
            if liveElapsed >= 0.2,
               liveElapsed - lastProgressSeconds >= 0.2 {
                lastProgressSeconds = liveElapsed
                continuation.yield(.progress(
                    tokensPerSecond: Double(generated) / liveElapsed
                ))
            }
        }
        if foreignRoleBoundary?.didStop != true {
            pendingUTF8.append(contentsOf: pendingForeignVisibleBytes)
        }
        if !pendingUTF8.isEmpty {
            continuation.yield(.chunk(String(decoding: pendingUTF8, as: UTF8.self)))
        }
#if DEBUG
        if prepared.multimodal == nil {
            GGUFTokenObserverForTesting.evaluated?(prepared.tokens, evaluatedGeneratedTokens)
        }
        if GGUFPrefixTrace.isEnabled, prepared.multimodal == nil {
            // Exactly what sequence 0 now holds: the decoded prompt plus every
            // generated token that was decoded. The sampled end-of-generation
            // token breaks the loop before its own decode, so it is absent here
            // for the same reason it is absent from the cache.
            tracePreviousPromptTokens = prepared.tokens
            tracePreviousEvaluatedTokens = prepared.tokens + evaluatedGeneratedTokens
        }
#endif

        // A stop between verifications leaves proposals after the last
        // emitted token; both caches must end at that token before reuse.
        var settled = true
        if speculation?.hasUnverifiedTail == true, let draftBackend {
            settled = speculation!.settle(at: position, backend: draftBackend)
            if !settled { cacheIsValid = false }
        }
        if GGUFTextPrefixReusePolicy.isEnabled,
           reuseSupported, settled,
           prepared.multimodal == nil {
            reusableEvaluatedTokens = prepared.tokens + evaluatedGeneratedTokens
            reusableCacheEpoch = options.cacheEpoch
            promptCheckpoint = newPromptCheckpoint
            if speculating { draftSyncedTokens = reusableEvaluatedTokens.count }
        }
        let elapsed = max(0.001, start.duration(to: .now).seconds)
        if let inspection = options.contextInspection {
            inspection.recorder.update(inspection.id) {
                $0.decodeSeconds = ContextInspectionRecorder.seconds(start.duration(to: .now))
                $0.generationTokens = generated
                $0.draftedTokens = speculation?.drafted ?? 0; $0.acceptedTokens = speculation?.accepted ?? 0
                $0.completed = true
            }
        }
        continuation.yield(.info(GGUFGenerationInfo(
            promptTokenCount: prepared.promptTokenCount,
            generationTokenCount: generated,
            tokensPerSecond: Double(generated) / elapsed,
            stopReason: reachedEndOfGeneration ? .stop : .length,
            cachedPromptTokens: prepared.multimodal == nil ? decodeStartIndex : nil,
            evaluatedPromptTokens: prepared.multimodal == nil ? prepared.tokens.count - decodeStartIndex : nil,
            prefillSeconds: prefillSeconds,
            prefixReuseSupported: GGUFTextPrefixReusePolicy.isEnabled && reuseSupported,
            draftedTokens: speculation?.drafted,
            acceptedTokens: speculation?.accepted,
            endedInsideReasoning: options.isAgentPass && AgentReasoningRecoveryPolicy.endsInsideReasoning(
                inklingProtocol ? InklingToolProtocol.visibleText(String(decoding: agentReasoningBytes, as: UTF8.self))
                    : String(decoding: agentReasoningBytes, as: UTF8.self), initiallyOpen: startedInsideReasoning)
        )))
        if let inspection = options.contextInspection, let text = prepared.inspectionRendered, !Task.isCancelled {
            var copied = GGUFPromptOptions(reasoningStrength: options.reasoningStrength, tools: options.tools,
                finalAnswerOnly: options.finalAnswerOnly, declaredReasoningStrengths: options.declaredReasoningStrengths)
            copied.isAgentPass = options.isAgentPass; copied.isAgentMemoryReview = options.isAgentMemoryReview
            copied.reasoningBudget = options.reasoningBudget
            let renderingOptions = copied, count = prepared.promptTokenCount
            let marker = prepared.inspectionMarker, media = prepared.multimodal != nil
            let snippets = inspection.recorder.tokenSnippetsForWorker(inspection.id)
            // The generation owner starts this separate actor job only AFTER
            // producer/cache cleanup joins. No C pointer leaves this actor.
            inspection.recorder.stageMeasurement(inspection.id) { [weak self] in
                await self?.measureContext(text: text, tokens: count, messages: messages,
                    options: renderingOptions, marker: marker, media: media, snippets: snippets)
            }
        }

    }

    private func measureContext(text: String, tokens: Int, messages: [GGUFChatMessage],
                                options: GGUFPromptOptions, marker: String?, media: Bool,
                                snippets: [ContextTokenSnippet]) -> ContextTokenBreakdown? {
        guard !Task.isCancelled else { return nil }
        let canRender = text.utf8.count <= ContextTokenMeasurement.maximumCounterfactualBytes
        var comparison = GGUFPromptOptions(reasoningStrength: options.reasoningStrength,
            tools: options.tools.map { _ in GGUFToolPromptMetadata(schemaJSON: "[]", names: []) },
            finalAnswerOnly: options.finalAnswerOnly, declaredReasoningStrengths: options.declaredReasoningStrengths)
        comparison.isAgentPass = options.isAgentPass; comparison.isAgentMemoryReview = options.isAgentMemoryReview
        comparison.reasoningBudget = options.reasoningBudget
        let withoutTools = canRender && options.tools != nil
            ? try? formattedPrompt(messages, options: comparison, mediaMarker: marker) : nil
        let textTokens = !media ? tokens : min(tokens, (try? tokenize(text).count) ?? tokens)
        return ContextTokenMeasurement.measure(rendered: text, promptTokens: textTokens,
            withoutTools: withoutTools, snippets: snippets, withoutReasoning: {
                let stripped = messages.map { original -> GGUFChatMessage in
                    guard original.role == "assistant" else { return original }
                    var message = original
                    message.reasoningContent = message.reasoningContent.map { _ in "" }
                    message.content = ContextTokenMeasurement.withoutThinkingBodies(message.content)
                    message.nativeContent = message.nativeContent.map(ContextTokenMeasurement.withoutThinkingBodies)
                    return message
                }
                return try? self.formattedPrompt(stripped, options: options, mediaMarker: marker)
            }, encode: { (try? self.tokenize($0, addSpecial: false).count) ?? 0 },
            unprovenTools: options.tools != nil && withoutTools == nil)?
            .addingSystemOverhead(tokens - textTokens)
    }

    private func retainMemoryPrefix(
        tokenCount: Int,
        previousTokenCount: Int,
        extendsOnly: Bool = false
    ) -> Bool {
        guard tokenCount > 0,
              tokenCount <= previousTokenCount,
              previousTokenCount <= Int(Int32.max)
        else { return false }

        let memory = llama_get_memory(context)
        if extendsOnly {
            // A hybrid cache reports its recurrent cell, the last position, as
            // its minimum. Nothing is removed: the cache must end exactly at
            // the last token it was given.
            return tokenCount == previousTokenCount
                && llama_memory_seq_pos_max(memory, 0) == Int32(previousTokenCount - 1)
        }
        guard llama_memory_seq_pos_max(memory, 0) == Int32(previousTokenCount - 1) else { return false }

        if tokenCount < previousTokenCount,
           !llama_memory_seq_rm(memory, 0, Int32(tokenCount), -1) {
            return false
        }
        // A full cache starts at 0; a reduced sliding-window cache must still
        // hold the window of the next position.
        return llama_memory_seq_pos_max(memory, 0) == Int32(tokenCount - 1)
            && GGUFCacheReuseRule.trimIsExact(keep: tokenCount, positionMin: Int(llama_memory_seq_pos_min(memory, 0)),
                                              slidingWindow: slidingWindowTokens)
    }

    private func decodeTextPrompt(
        _ tokens: [llama_token],
        startingAt startIndex: Int,
        progress: PromptProcessingProgress? = nil,
        draft: GGUFNativeDraftBackend? = nil,
        evaluated: ((Int) -> Void)? = nil
    ) throws {
        guard startIndex >= 0, startIndex < tokens.count else {
            throw GGUFRuntimeError.tokenizeFailed
        }
        // Cached tokens need no decode; the measured work is only this suffix.
        let remainingTokens = tokens.count - startIndex
        let promptBatches = GGUFDecodeBatchPlan.ranges(
            tokenCount: remainingTokens,
            maximumBatchTokens: maximumDecodeBatchTokens
        )
        guard !promptBatches.isEmpty else {
            throw GGUFRuntimeError.tokenizeFailed
        }
        var lastProgressTime = ProcessInfo.processInfo.systemUptime
        progress?.record(processedTokens: 0, totalTokens: remainingTokens, now: lastProgressTime)
        for relativeRange in promptBatches {
            try Task.checkCancellation()
            llama_batch_ext_clear(batch)
            for relativeIndex in relativeRange {
                let index = startIndex + relativeIndex
                try ggufBatchAdd(
                    batch,
                    token: tokens[index],
                    position: Int32(index),
                    logits: index == tokens.count - 1
                )
            }
            let promptDecode = llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch)
            guard promptDecode == 0 else {
                throw GGUFRuntimeError.decodeFailed(promptDecode)
            }
            // The draft cache follows every target batch (upstream: process()).
            try draft?.catchUp(tokens[(startIndex + relativeRange.lowerBound)..<(startIndex + relativeRange.upperBound)],
                               at: Int32(startIndex + relativeRange.lowerBound))
            evaluated?(startIndex + relativeRange.upperBound)
            if relativeRange.upperBound < remainingTokens, let progress,
               ProcessInfo.processInfo.systemUptime - lastProgressTime >= PromptProcessingProgress.refreshInterval {
                // Decode may only enqueue GPU work. Synchronize only at a
                // reporting boundary; the final batch uses the sampler's wait.
                llama_synchronize(context)
                lastProgressTime = ProcessInfo.processInfo.systemUptime
                progress.record(
                    processedTokens: relativeRange.upperBound,
                    totalTokens: remainingTokens,
                    now: lastProgressTime
                )
            }
        }
    }

    private func preparedPrompt(
        messages: [GGUFChatMessage],
        maximumOutputTokens: Int,
        options: GGUFPromptOptions
    ) throws -> GGUFPreparedPrompt {
        if let managedInputBudget {
            try managedInputBudget.validateOutput(
                ModelLoadMemory.admissionOutputTokens(maximumOutputTokens, isAgentPass: options.isAgentPass))
            guard messages.allSatisfy({ $0.mediaPaths.isEmpty && $0.mediaData.isEmpty }),
                  options.tools?.names.isEmpty != false else { throw ManagedModelMemoryError.textOnly }
        }
        let mediaPaths = messages.flatMap(\.mediaPaths)
        let mediaData = messages.flatMap(\.mediaData)
        let multimodalRuntime = mediaPaths.isEmpty && mediaData.isEmpty
            ? nil
            : try ensureMultimodalRuntime()
        let prompt = try formattedPrompt(
            messages,
            options: options,
            mediaMarker: multimodalRuntime?.marker
        )
        let multimodal = try multimodalRuntime.map { runtime in
            try prepareMultimodalPrompt(
                prompt,
                mediaPaths: mediaPaths,
                mediaData: mediaData,
                context: runtime.context
            )
        }
        let tokens = multimodal == nil ? try tokenize(prompt) : []
        let promptTokenCount = multimodal?.tokenCount ?? tokens.count
        let promptPositionCount = Int(multimodal?.positionCount ?? Int32(tokens.count))

        let outputLimit: Int
        if let budget = managedInputBudget, budget.sharesSequenceBudget {
            outputLimit = try budget.resolvedOutputTokens(requested: maximumOutputTokens, promptTokens: promptPositionCount)
        } else {
            outputLimit = try GGUFGenerationOutputPolicy.outputLimit(requested: maximumOutputTokens,
                promptPositions: promptPositionCount, contextTokens: contextTokens, isAgentPass: options.isAgentPass)
        }
        // Use exactly the tokens prepared by this native template/tokenizer.
        try managedInputBudget?.validatePreparedTokenCount(promptPositionCount)
        let (requiredTokens, overflow) = promptPositionCount.addingReportingOverflow(outputLimit)
        guard !overflow, requiredTokens <= contextTokens else {
            throw GGUFRuntimeError.promptTooLong(
                tokens: overflow ? Int.max : requiredTokens,
                context: contextTokens
            )
        }
#if DEBUG
        var prepared = GGUFPreparedPrompt(
            tokens: tokens,
            multimodal: multimodal,
            promptTokenCount: promptTokenCount,
            outputLimit: outputLimit
        )
        if realCompactPreparedInputObserverForTesting != nil {
            prepared.realCompactFormattedPromptForTesting = prompt
        }
        prepared.inspectionRendered = options.contextInspection == nil ? nil : prompt
        prepared.inspectionMarker = multimodalRuntime?.marker
        prepared.renderedSuffix = String(prompt.suffix(64))
        return prepared
#else
        return GGUFPreparedPrompt(
            tokens: tokens,
            multimodal: multimodal,
            promptTokenCount: promptTokenCount,
            outputLimit: outputLimit,
            renderedSuffix: String(prompt.suffix(64)),
            inspectionRendered: options.contextInspection == nil ? nil : prompt,
            inspectionMarker: multimodalRuntime?.marker
        )
#endif
    }

    private func ensureMultimodalRuntime() throws -> (
        context: OpaquePointer,
        marker: String
    ) {
        if let multimodalContext, let multimodalMarker {
            return (multimodalContext, multimodalMarker)
        }
        guard let projectorURL else {
            throw GGUFRuntimeError.visionProjectorUnavailable
        }
        var parameters = mtmd_context_params_default()
        parameters.use_gpu = true
        parameters.print_timings = false
        parameters.n_threads = Int32(max(
            1,
            min(8, ProcessInfo.processInfo.processorCount - 2)
        ))
        parameters.warmup = false
        let descriptor = try GGUFValidatedMetadata.open(at: projectorURL)
        defer { Darwin.close(descriptor) }
        let validated = try GGUFValidatedMetadata.read(descriptor: descriptor, requirePayload: true)
        let anchoredPath = "/dev/fd/\(descriptor)"
        guard let loaded = anchoredPath.withCString({ mtmd_init_from_file($0, model, parameters) }) else {
            throw GGUFRuntimeError.visionProjectorLoadFailed
        }
        do {
            guard try BoundedFileReader.identity(fileDescriptor: descriptor) == validated.identity else { throw GGUFValidatedMetadata.Failure.changed }
        } catch {
            mtmd_free(loaded)
            throw error
        }
        guard mtmd_support_vision(loaded) else {
            mtmd_free(loaded)
            throw GGUFRuntimeError.visionProjectorLoadFailed
        }
        let marker = mtmd_get_marker(loaded).map(String.init(cString:))
            ?? String(cString: mtmd_default_marker())
        multimodalContext = loaded
        multimodalMarker = marker
        return (loaded, marker)
    }

    private func prepareMultimodalPrompt(
        _ prompt: String,
        mediaPaths: [String],
        mediaData: [Data],
        context multimodalContext: OpaquePointer
    ) throws -> GGUFPreparedMultimodalPrompt {
        var bitmaps: [OpaquePointer] = []
        do {
            var encodedImages = mediaData
            for path in mediaPaths {
                let snapshot = try BoundedFileReader.read(
                    at: URL(fileURLWithPath: path),
                    maximumBytes: AttachmentPolicy.maxImageBytes
                )
                guard !snapshot.isTruncated else {
                    throw GGUFRuntimeError.imageLoadFailed(
                        URL(fileURLWithPath: path).lastPathComponent
                    )
                }
                encodedImages.append(snapshot.data)
            }
            for data in encodedImages {
                let wrapper = data.withUnsafeBytes { buffer in
                    mtmd_helper_bitmap_init_from_buf(
                        multimodalContext,
                        buffer.bindMemory(to: UInt8.self).baseAddress,
                        buffer.count,
                        false,
                        mtmd_helper_init_opt_default()
                    )
                }
                guard let bitmap = wrapper.bitmap, wrapper.video_ctx == nil else {
                    if let bitmap = wrapper.bitmap {
                        mtmd_bitmap_free(bitmap)
                    }
                    if let videoContext = wrapper.video_ctx {
                        mtmd_helper_video_free(videoContext)
                    }
                    throw GGUFRuntimeError.imageLoadFailed(
                        "attached image"
                    )
                }
                bitmaps.append(bitmap)
            }
            guard let chunks = mtmd_input_chunks_init() else {
                throw GGUFRuntimeError.multimodalTokenizeFailed(-1)
            }
            var bitmapArguments = bitmaps.map(Optional.some)
            let result = prompt.withCString { textPointer -> Int32 in
                var input = mtmd_input_text(
                    text: textPointer,
                    text_len: prompt.utf8.count,
                    add_special: true,
                    parse_special: true
                )
                return bitmapArguments.withUnsafeMutableBufferPointer { bitmapBuffer in
                    mtmd_tokenize(
                        multimodalContext,
                        chunks,
                        &input,
                        bitmapBuffer.baseAddress,
                        bitmapBuffer.count
                    )
                }
            }
            guard result == 0 else {
                mtmd_input_chunks_free(chunks)
                throw GGUFRuntimeError.multimodalTokenizeFailed(result)
            }
            return GGUFPreparedMultimodalPrompt(
                chunks: chunks,
                bitmaps: bitmaps,
                tokenCount: mtmd_helper_get_n_tokens(chunks),
                positionCount: mtmd_helper_get_n_pos(chunks)
            )
        } catch {
            for bitmap in bitmaps {
                mtmd_bitmap_free(bitmap)
            }
            throw error
        }
    }

    private func configureSampler(
        temperature: Float,
        topP: Float,
        topK: Int,
        sampling: GenerateParameters?,
        promptTokens: [llama_token],
        toolGrammar: String?,
        toolGrammarTrigger: String
    ) throws {
        if let sampler { llama_sampler_free(sampler) }
        sampler = nil
        guard let chain = llama_sampler_chain_init(llama_sampler_chain_default_params()) else {
            throw GGUFRuntimeError.contextCreationFailed
        }
        if let toolGrammar, !toolGrammar.isEmpty {
            let triggerPattern = toolGrammarTrigger
            let grammarSampler = toolGrammar.withCString { grammarPointer in
                "root".withCString { rootPointer in
                    triggerPattern.withCString { triggerPointer in
                        var triggers: [UnsafePointer<CChar>?] = [triggerPointer]
                        return triggers.withUnsafeMutableBufferPointer { buffer in
                            llama_sampler_init_grammar_lazy_patterns(
                                vocab,
                                grammarPointer,
                                rootPointer,
                                buffer.baseAddress,
                                buffer.count,
                                nil,
                                0
                            )
                        }
                    }
                }
            }
            guard let grammarSampler else {
                // A requested constraint must not silently disappear. The old
                // sampler was released, so leave no dangling owner on failure.
                llama_sampler_free(chain)
                throw GGUFRuntimeError.toolGrammarInitializationFailed
            }
            llama_sampler_chain_add(chain, grammarSampler)
        }
        if let sampling {
            func addPenalty(context: Int, repetition: Float = 1, presence: Float = 0, frequency: Float = 0) throws {
                guard context > 0, repetition != 1 || presence != 0 || frequency != 0 else { return }
                let count = min(context, Int(Int32.max))
                guard let penalty = llama_sampler_init_penalties(llama_vocab_n_tokens(vocab),
                    Int32(count), repetition, frequency, presence) else {
                    llama_sampler_free(chain); throw GGUFRuntimeError.contextCreationFailed
                }
                // Only penalty samplers consume prompt history. Feeding prompt
                // tokens to the grammar would change its tool-call framing.
                for token in promptTokens.suffix(count) { llama_sampler_accept(penalty, token) }
                llama_sampler_chain_add(chain, penalty)
            }
            try addPenalty(context: sampling.repetitionContextSize, repetition: sampling.repetitionPenalty ?? 1)
            try addPenalty(context: sampling.presenceContextSize, presence: sampling.presencePenalty ?? 0)
            try addPenalty(context: sampling.frequencyContextSize, frequency: sampling.frequencyPenalty ?? 0)
        }
        switch GGUFSamplingPolicy.mode(temperature: temperature) {
        case .greedy:
            // Temperature zero is a real deterministic finalization mode. A
            // 0.01 temperature followed by a random distribution sampler is
            // still stochastic and can keep a child in tool/reasoning syntax.
            llama_sampler_chain_add(chain, llama_sampler_init_greedy())
        case .stochastic:
            if let topK = GGUFSamplingPolicy.topK(topK) {
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(topK))
            }
            llama_sampler_chain_add(
                chain,
                llama_sampler_init_top_p(max(0.01, min(1, topP)), 1)
            )
            llama_sampler_chain_add(
                chain,
                llama_sampler_init_min_p(sampling?.minP ?? 0, 1)
            )
            llama_sampler_chain_add(
                chain,
                llama_sampler_init_temp(max(0.01, temperature))
            )
            llama_sampler_chain_add(
                chain,
                llama_sampler_init_dist(
                    GGUFSamplingPolicy.seed(sampling?.seed)
                )
            )
        }
        sampler = chain
    }

    func rawTextTokenCount(_ text: String) throws -> Int {
        try tokenize(text, addSpecial: false).count
    }

    private func tokenize(_ text: String, addSpecial: Bool = true) throws -> [llama_token] {
        // A token covers at least one byte, so bytes plus special tokens always
        // fit. The buffer used to stop at four context windows, and a long GGUF
        // Agent prompt then failed as "could not tokenize" instead of being
        // measured, found too long and compacted (Muse-Glimmer, run).
        var capacity = max(32, text.utf8.count + 8)
        for _ in 0..<3 {
            var output = [llama_token](repeating: 0, count: capacity)
            let count = text.withCString { pointer in
                llama_tokenize(
                    vocab,
                    pointer,
                    Int32(text.utf8.count),
                    &output,
                    Int32(capacity),
                    addSpecial,
                    true
                )
            }
            if count >= 0 { return Array(output.prefix(Int(count))) }
            capacity = max(capacity * 2, Int(-count))
        }
        throw GGUFRuntimeError.tokenizeFailed
    }

    /// The GGUF side of `ReasoningBudgetProcessor`: the same tags, closing
    /// note and counting, applied in the sample-decode loop.
    private func reasoningBudgetTracker(_ budget: Int?, renderedSuffix: String,
                                       isAgentPass: Bool, level: ReasoningStrength,
                                       codeGuard: Bool = false) -> ReasoningBudgetTracker? {
        func single(_ text: String) -> llama_token? {
            let tokens = try? tokenize(text, addSpecial: false)
            return tokens?.count == 1 ? tokens?.first : nil
        }
        // Inkling thinks in a `<|content_thinking|>` block that `<|end_message|>`
        // closes; the forced close then opens the next block for the model.
        let pairs = inklingProtocol ? [(InklingToolProtocol.thinking, InklingToolProtocol.end)]
            : [("<think>", "</think>"), ("<|channel>", "<channel|>")]
        return ReasoningBudgetPolicy.tracker(budget: budget, renderedSuffix: renderedSuffix,
            isAgentPass: isAgentPass, level: level, codeGuard: codeGuard, tags: {
                for (open, close) in pairs {
                    if let openID = single(open), let closeID = single(close), openID != closeID {
                        return ([Int(openID)], Int(closeID), close == "<channel|>")
                    }
                }
                return nil
            }, encode: { try? tokenize($0, addSpecial: false).map(Int.init) },
            tail: inklingProtocol ? InklingToolProtocol.header : "\n\n")
    }

    private func tokenBytes(_ token: llama_token, special: Bool = false) -> [UInt8] {
        var output = [CChar](repeating: 0, count: 16)
        let preserveSpecialMarkers = special || promptFamily == .gemmaTools || harmonyProtocol || inklingProtocol
        var count = llama_token_to_piece(vocab, token, &output, Int32(output.count), 0, preserveSpecialMarkers)
        if count < 0 {
            output = [CChar](repeating: 0, count: Int(-count))
            count = llama_token_to_piece(vocab, token, &output, Int32(output.count), 0, preserveSpecialMarkers)
        }
        if count == 0, promptFamily == .qwen4, !preserveSpecialMarkers {
            // The stream needs both thought markers to separate reasoning from
            // the answer, even when the vocabulary marks them as control tokens.
            let marker = tokenBytes(token, special: true)
            if marker == Array("<think>".utf8) || marker == Array("</think>".utf8) { return marker }
        }
        guard count > 0 else { return [] }
        return output.prefix(Int(count)).map { UInt8(bitPattern: $0) }
    }

    /// The model's published template owns formatting for every tool dialect.
    /// A rendering error is reported instead of silently changing its protocol.
    private func nativeToolPrompt(_ messages: [GGUFChatMessage], options: GGUFPromptOptions,
                                  mediaMarker: String?) throws -> String? {
        guard let templateSource, options.tools != nil || harmonyProtocol || inklingProtocol || promptFamily == .qwen4
            || options.isAgentPass && templateSource.contains("preserve_thinking") else { return nil }
        let eos = llama_vocab_eos(vocab)
        let eosText = eos >= 0 ? String(decoding: tokenBytes(eos, special: true), as: UTF8.self) : ""
        return try GGUFPromptFormatter.embeddedToolPrompt(messages, template: templateSource,
            options: options, eosToken: eosText, mediaMarker: mediaMarker, reasoningFields: reasoningFields)
    }

    private func formattedPrompt(
        _ messages: [GGUFChatMessage],
        options: GGUFPromptOptions,
        mediaMarker: String? = nil
    ) throws -> String {
        if let native = try nativeToolPrompt(messages, options: options, mediaMarker: mediaMarker) {
            return native
        }
        if promptFamily == .gemmaTools {
            let projected = messages.map { message in
                var copy = message
                if reasoningFields.isEmpty { copy.reasoningContent = nil }
                return copy
            }
            return try GemmaToolProtocol.formattedPrompt(
                messages: projected, options: options, mediaMarker: mediaMarker
            )
        }
        if promptFamily == .onyxATEM {
            return try GGUFPromptFormatter.onyxATEMPrompt(
                messages,
                options: options,
                mediaMarker: mediaMarker
            )
        }
        guard let template = llama_model_chat_template(model, nil) else {
            return try GGUFPromptFormatter.fallbackPrompt(
                for: nil,
                messages: messages,
                options: options,
                mediaMarker: mediaMarker
            )
        }
        let safeMessages = try GGUFPromptFormatter.sanitizedMessages(messages)
        let allocated = safeMessages.map { message in
            let mediaPrefix: String
            let mediaCount = message.mediaPaths.count + message.mediaData.count
            if let mediaMarker, mediaCount > 0 {
                mediaPrefix = Array(
                    repeating: mediaMarker,
                    count: mediaCount
                ).joined(separator: "\n") + "\n"
            } else {
                mediaPrefix = ""
            }
            return llama_chat_message(
                role: strdup(message.role),
                content: strdup(mediaPrefix + message.content)
            )
        }
        defer {
            for message in allocated {
                free(UnsafeMutablePointer(mutating: message.role))
                free(UnsafeMutablePointer(mutating: message.content))
            }
        }
        var output = [CChar](
            repeating: 0,
            count: min(
                GGUFPromptFormatter.maximumFormattedPromptBytes,
                max(4_096, safeMessages.reduce(0) { $0 + $1.content.utf8.count * 2 })
            )
        )
        var count = llama_chat_apply_template(template, allocated, allocated.count, true, &output, Int32(output.count))
        if count < 0 {
            let source = String(cString: template)
            return try GGUFPromptFormatter.fallbackPrompt(
                for: source,
                messages: messages,
                options: options,
                mediaMarker: mediaMarker
            )
        }
        if count > output.count {
            guard count <= GGUFPromptFormatter.maximumFormattedPromptBytes else {
                throw GGUFRuntimeError.formattedPromptTooLarge(
                    GGUFPromptFormatter.maximumFormattedPromptBytes
                )
            }
            output = [CChar](repeating: 0, count: Int(count) + 1)
            count = llama_chat_apply_template(template, allocated, allocated.count, true, &output, Int32(output.count))
        }
        guard count >= 0, count <= output.count else {
            return try GGUFPromptFormatter.fallbackPrompt(
                for: templateSource ?? String(cString: template),
                messages: messages,
                options: options,
                mediaMarker: mediaMarker
            )
        }
        return String(decoding: output.prefix(Int(count)).map { UInt8(bitPattern: $0) }, as: UTF8.self)
    }

}

private extension Duration {
    var seconds: Double {
        let components = self.components
        return Double(components.seconds) + Double(components.attoseconds) / 1e18
    }
}
