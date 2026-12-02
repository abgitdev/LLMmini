// Copyright © 2026 Apple Inc.
// Local Qwen hybrid MTP experiment; architecture cross-checked against upstream
// mlx-swift-lm f5b0677f6b52b81d068871611cfcb82d1e7a0005 (Qwen35MTP.swift).
import Foundation
import MLX
import MLXNN

/// Explicit SDK head loading. App generation remains controlled by its existing opt-in toggle.
public enum QwenHybridMTPRuntime {
    @TaskLocal public static var loadHeads = false
}

/// Target owns weights; every generation owns independent draft KV state.
public let mtpInputTokensKey = LMOutput.Key<MLXArray>("qwenMTP.inputTokens")

public protocol HybridMTPModel: LanguageModel {
    var hasMTPHead: Bool { get }
    func mtpLogits(tokens: MLXArray, hidden: MLXArray, cache: [KVCache]) -> MLXArray
    func newMTPCache() -> [KVCache]
}

public struct QwenMTPHeadConfiguration {
    let hiddenSize: Int, intermediateSize: Int, attentionHeads: Int, kvHeads: Int
    let headDim: Int?, rmsNormEps: Float, attentionBias: Bool
    let partialRotaryFactor: Float, ropeTheta: Float, maxPositionEmbeddings: Int
    let ropeScaling: [String: StringOrNumber]?
    /// Zero experts selects the dense head; otherwise the head mirrors the
    /// target's sparse block (routed experts plus the gated shared expert).
    let numExperts: Int, numExpertsPerTok: Int, moeIntermediateSize: Int
    let sharedExpertIntermediateSize: Int, normTopkProb: Bool
    public init(hiddenSize: Int, intermediateSize: Int, attentionHeads: Int, kvHeads: Int,
                headDim: Int?, rmsNormEps: Float, attentionBias: Bool,
                partialRotaryFactor: Float, ropeTheta: Float, maxPositionEmbeddings: Int,
                ropeScaling: [String: StringOrNumber]?,
                numExperts: Int = 0, numExpertsPerTok: Int = 0, moeIntermediateSize: Int = 0,
                sharedExpertIntermediateSize: Int = 0, normTopkProb: Bool = true) {
        self.hiddenSize = hiddenSize; self.intermediateSize = intermediateSize
        self.attentionHeads = attentionHeads; self.kvHeads = kvHeads; self.headDim = headDim
        self.rmsNormEps = rmsNormEps; self.attentionBias = attentionBias
        self.partialRotaryFactor = partialRotaryFactor; self.ropeTheta = ropeTheta
        self.maxPositionEmbeddings = maxPositionEmbeddings; self.ropeScaling = ropeScaling
        self.numExperts = numExperts; self.numExpertsPerTok = numExpertsPerTok
        self.moeIntermediateSize = moeIntermediateSize
        self.sharedExpertIntermediateSize = sharedExpertIntermediateSize; self.normTopkProb = normTopkProb
    }

    var isSparse: Bool { numExperts > 0 }
}

public final class QwenHybridMTPHead: Module {
    @ModuleInfo(key: "fc") var fc: Linear
    @ModuleInfo(key: "pre_fc_norm_embedding") var embeddingNorm: RMSNorm
    @ModuleInfo(key: "pre_fc_norm_hidden") var hiddenNorm: RMSNorm
    let layers: [QwenMTPLayer]
    let norm: RMSNorm

    public init(_ args: QwenMTPHeadConfiguration) {
        _fc.wrappedValue = Linear(2 * args.hiddenSize, args.hiddenSize, bias: false)
        _embeddingNorm.wrappedValue = RMSNorm(dimensions: args.hiddenSize, eps: args.rmsNormEps)
        _hiddenNorm.wrappedValue = RMSNorm(dimensions: args.hiddenSize, eps: args.rmsNormEps)
        layers = [QwenMTPLayer(args)]
        norm = RMSNorm(dimensions: args.hiddenSize, eps: args.rmsNormEps)
        super.init()
    }

    public func callAsFunction(embedding: MLXArray, hidden: MLXArray, cache: [KVCache]) -> MLXArray {
        var x = fc(concatenated([embeddingNorm(embedding), hiddenNorm(hidden)], axis: -1))
        for (layer, kv) in zip(layers, cache) { x = layer(x, cache: kv) }
        return norm(x)
    }

    /// An incomplete/unsupported head retains the existing base-model loader.
    /// Complete heads are verified by the normal loadWeights shape/key checks.
    /// Sparse heads accept only the converted `switch_mlp` expert layout;
    /// any other layout keeps the base model without a head.
    public static func containsHead(_ weights: [String: MLXArray], prefix: String, sparse: Bool = false) -> Bool {
        let mlp = sparse
            ? ["layers.0.mlp.gate.weight", "layers.0.mlp.switch_mlp.gate_proj.weight",
               "layers.0.mlp.switch_mlp.up_proj.weight", "layers.0.mlp.switch_mlp.down_proj.weight",
               "layers.0.mlp.shared_expert.gate_proj.weight", "layers.0.mlp.shared_expert.up_proj.weight",
               "layers.0.mlp.shared_expert.down_proj.weight", "layers.0.mlp.shared_expert_gate.weight"]
            : ["layers.0.mlp.gate_proj.weight", "layers.0.mlp.up_proj.weight", "layers.0.mlp.down_proj.weight"]
        let keys = ["fc.weight", "pre_fc_norm_embedding.weight", "pre_fc_norm_hidden.weight",
                    "norm.weight", "layers.0.self_attn.q_proj.weight", "layers.0.self_attn.k_proj.weight",
                    "layers.0.self_attn.v_proj.weight", "layers.0.self_attn.o_proj.weight",
                    "layers.0.self_attn.q_norm.weight", "layers.0.self_attn.k_norm.weight",
                    "layers.0.input_layernorm.weight", "layers.0.post_attention_layernorm.weight"] + mlp
        return keys.allSatisfy { weights[prefix + $0] != nil }
    }
}

final class QwenMTPMLP: Module, UnaryLayer {
    @ModuleInfo(key: "gate_proj") var gate: Linear
    @ModuleInfo(key: "up_proj") var up: Linear
    @ModuleInfo(key: "down_proj") var down: Linear
    convenience init(_ args: QwenMTPHeadConfiguration) {
        self.init(hiddenSize: args.hiddenSize, intermediateSize: args.intermediateSize)
    }
    init(hiddenSize: Int, intermediateSize: Int) {
        _gate.wrappedValue = Linear(hiddenSize, intermediateSize, bias: false)
        _up.wrappedValue = Linear(hiddenSize, intermediateSize, bias: false)
        _down.wrappedValue = Linear(intermediateSize, hiddenSize, bias: false)
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray { down(silu(gate(x)) * up(x)) }
}

/// Same routing as the target's Qwen 3.5 sparse block, so a head trained
/// against that block sees identical expert selection and weighting.
final class QwenMTPSparseMoE: Module, UnaryLayer {
    let topK: Int
    let normTopkProb: Bool
    @ModuleInfo(key: "gate") var gate: Linear
    @ModuleInfo(key: "switch_mlp") var switchMLP: SwitchGLU
    @ModuleInfo(key: "shared_expert") var sharedExpert: QwenMTPMLP
    @ModuleInfo(key: "shared_expert_gate") var sharedExpertGate: Linear
    init(_ args: QwenMTPHeadConfiguration) {
        topK = args.numExpertsPerTok
        normTopkProb = args.normTopkProb
        _gate.wrappedValue = Linear(args.hiddenSize, args.numExperts, bias: false)
        _switchMLP.wrappedValue = SwitchGLU(inputDims: args.hiddenSize,
            hiddenDims: args.moeIntermediateSize, numExperts: args.numExperts)
        _sharedExpert.wrappedValue = QwenMTPMLP(hiddenSize: args.hiddenSize,
            intermediateSize: args.sharedExpertIntermediateSize)
        _sharedExpertGate.wrappedValue = Linear(args.hiddenSize, 1, bias: false)
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let gates = MLX.softmax(gate(x), axis: -1, precise: true)
        let kth = gates.dim(-1) - topK
        let indices = MLX.argPartition(gates, kth: kth, axis: -1)[.ellipsis, kth...]
        var scores = MLX.takeAlong(gates, indices, axis: -1)
        if normTopkProb { scores = scores / scores.sum(axis: -1, keepDims: true) }
        let routed = weightedExpertSum(switchMLP(x, indices), scores)
        return routed + sigmoid(sharedExpertGate(x)) * sharedExpert(x)
    }
}

final class QwenMTPLayer: Module {
    @ModuleInfo(key: "self_attn") var attention: QwenMTPAttention
    @ModuleInfo(key: "input_layernorm") var inputNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postNorm: RMSNorm
    @ModuleInfo(key: "mlp") var mlp: Module
    init(_ args: QwenMTPHeadConfiguration) {
        _attention.wrappedValue = QwenMTPAttention(args)
        _inputNorm.wrappedValue = RMSNorm(dimensions: args.hiddenSize, eps: args.rmsNormEps)
        _postNorm.wrappedValue = RMSNorm(dimensions: args.hiddenSize, eps: args.rmsNormEps)
        _mlp.wrappedValue = args.isSparse ? QwenMTPSparseMoE(args) as Module : QwenMTPMLP(args)
    }
    func callAsFunction(_ x: MLXArray, cache: KVCache) -> MLXArray {
        let h = x + attention(inputNorm(x), mask: createAttentionMask(h: x, cache: cache), cache: cache)
        return h + (mlp as! UnaryLayer)(postNorm(h))
    }
}

final class QwenMTPAttention: Module {
    let attentionHeads: Int
    let kvHeads: Int
    let scale: Float

    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear

    @ModuleInfo(key: "q_norm") var qNorm: RMSNorm
    @ModuleInfo(key: "k_norm") var kNorm: RMSNorm

    let rope: RoPELayer

    init(_ args: QwenMTPHeadConfiguration) {
        let headDim = args.headDim ?? (args.hiddenSize / args.attentionHeads)
        self.attentionHeads = args.attentionHeads
        self.kvHeads = args.kvHeads
        self.scale = pow(Float(headDim), -0.5)

        _qProj.wrappedValue = Linear(
            args.hiddenSize, args.attentionHeads * headDim * 2, bias: args.attentionBias)
        _kProj.wrappedValue = Linear(
            args.hiddenSize, args.kvHeads * headDim, bias: args.attentionBias)
        _vProj.wrappedValue = Linear(
            args.hiddenSize, args.kvHeads * headDim, bias: args.attentionBias)
        _oProj.wrappedValue = Linear(
            args.attentionHeads * headDim, args.hiddenSize, bias: args.attentionBias)

        _qNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: args.rmsNormEps)
        _kNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: args.rmsNormEps)

        let ropeDims = Int(Float(headDim) * args.partialRotaryFactor)
        self.rope = initializeRope(
            dims: max(1, ropeDims),
            base: args.ropeTheta,
            traditional: false,
            scalingConfig: args.ropeScaling,
            maxPositionEmbeddings: args.maxPositionEmbeddings
        )

        super.init()
    }

    func callAsFunction(
        _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?
    ) -> MLXArray {
        let B = x.dim(0)
        let L = x.dim(1)

        let qProjOutput = qProj(x)
        let qSplit = qProjOutput.reshaped(B, L, attentionHeads, -1).split(parts: 2, axis: -1)
        var queries = qSplit[0]
        let gate = qSplit[1].reshaped(B, L, -1)

        var keys = kProj(x)
        var values = vProj(x)

        queries = qNorm(queries).transposed(0, 2, 1, 3)
        keys = kNorm(keys.reshaped(B, L, kvHeads, -1)).transposed(0, 2, 1, 3)
        values = values.reshaped(B, L, kvHeads, -1).transposed(0, 2, 1, 3)

        let offset = cache?.ropeOffset
        queries = applyRotaryPosition(rope, to: queries, offset: offset)
        keys = applyRotaryPosition(rope, to: keys, offset: offset)

        let output = attentionWithCacheUpdate(
            queries: queries,
            keys: keys,
            values: values,
            cache: cache,
            scale: scale,
            mask: mask
        )
        .transposed(0, 2, 1, 3)
        .reshaped(B, L, -1)

        return oProj(output * sigmoid(gate))
    }
}


/// Proposals are deterministic (q is a point mass). The target sampler alone
/// consumes RNG. Accepting X~p iff X==d is standard speculative rejection:
/// P(accept)=p(d), and X|X!=d is the normalized residual max(p-q,0).
final class HybridMTPProposal {
    let model: any HybridMTPModel
    var cache: [KVCache]
    var queuedTokens: [Int] = []
    var queuedHidden: MLXArray?
    init(_ model: any HybridMTPModel, state: LMOutput.State?) {
        self.model = model; cache = model.newMTPCache()
        if let tokens = state?[mtpInputTokensKey], let hidden = state?[mtpLastHiddenStatesKey],
           tokens.size > 1, hidden.dim(1) == tokens.size {
            queuedTokens = Array(tokens.flattened().asArray(Int32.self).map(Int.init).dropFirst())
            queuedHidden = hidden[0..., ..<(tokens.size - 1), 0...]
        }
    }

    func draft(after token: Int, state: LMOutput.State?) -> [Int] {
        guard let hidden = state?[mtpLastHiddenStatesKey] else { return [] }
        var h = hidden[0..., (-1)..., 0...]
        if let queuedHidden { h = concatenated([queuedHidden, h], axis: 1) }
        let tokens = MLXArray(queuedTokens + [token])[.newAxis, 0...]
        let logits = model.mtpLogits(tokens: tokens, hidden: h, cache: cache)
        queuedTokens = []; queuedHidden = nil
        return [argMax(logits[0..., -1, 0...], axis: -1).item(Int.self)]
    }

    func verified(input: [Int], hidden: MLXArray?, accepted: Int) {
        guard accepted > 0, let hidden else { return }
        // Replace predicted conditioning with actual target hidden states.
        queuedTokens = Array(input.dropFirst().prefix(accepted))
        queuedHidden = hidden[0..., ..<accepted, 0...]
    }
}

extension TokenIterator {
    /// Call with mtpEmitFlagKey in the initial state, after cancellable prefill.
    /// A missing head, opaque state or SDK-owned precision transition leaves
    /// plain decoding. Already quantized affine leaves can be copied/restored;
    /// their precision stays fixed for the entire verification transaction.
    @discardableResult public mutating func enableMTP(
        commit: (([KVCache], LMOutput.State?) -> Void)? = nil
    ) -> Bool {
        guard let target = model as? any HybridMTPModel, target.hasMTPHead,
              kvBits == nil, kvScheme == nil,
              state?[mtpLastHiddenStatesKey] != nil, state?.speculativeSnapshot() != nil else { return false }
        promptLookup = PromptLookupDecoder(model: model, cache: cache, state: state,
            processor: processor, sampler: sampler, token: y.tokens.item(Int.self), context: [], fed: fed,
            quantize: { _ in }, commit: commit)
        promptLookup?.mtp = HybridMTPProposal(target, state: state)
        return true
    }
}
