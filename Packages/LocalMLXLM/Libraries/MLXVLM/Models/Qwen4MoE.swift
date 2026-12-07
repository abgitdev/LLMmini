// Copyright © 2026 Apple Inc.
//
// Qwen4 MoE with image and video input: the Qwen4Exp language model (MLXLMCommon
// `Models/Qwen4Exp.swift`) with the Qwen3.5 vision tower, as in transformers'
// `Qwen4ExpForConditionalGeneration` and ml-explore/mlx-lm#2141 (9e1accb7).

import Foundation
import MLX
import MLXLMCommon
import MLXNN

public struct Qwen4MoEConfiguration: Decodable, Sendable {
    let text: Qwen4ExpConfiguration
    let vision: Qwen3VLConfiguration.VisionConfiguration
    let imageTokenId: Int
    let videoTokenId: Int
    let visionStartTokenId: Int

    enum CodingKeys: String, CodingKey {
        case vision = "vision_config"
        case imageTokenId = "image_token_id"
        case videoTokenId = "video_token_id"
        case visionStartTokenId = "vision_start_token_id"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        text = try Qwen4ExpConfiguration(from: decoder)
        vision = try c.decode(Qwen3VLConfiguration.VisionConfiguration.self, forKey: .vision)
        imageTokenId = try c.decodeIfPresent(Int.self, forKey: .imageTokenId) ?? 248_056
        videoTokenId = try c.decodeIfPresent(Int.self, forKey: .videoTokenId) ?? 248_057
        visionStartTokenId =
            try c.decodeIfPresent(Int.self, forKey: .visionStartTokenId) ?? 248_053
    }

    /// The GELU of the vision tower's MLPs, as `hidden_act` names it.
    var visionGELUApproximation: GELU.Approximation {
        switch vision.hiddenAct {
        case "gelu_pytorch_tanh", "gelu_new": .tanh
        case "gelu_fast": .fast
        default: .none
        }
    }
}

extension Qwen4MoEConfiguration: ModelConfigurationValidating {
    public func validateModelConfiguration() throws {
        try text.validateModelConfiguration()
        let vocabulary = text.text.vocabularySize
        guard vision.outHiddenSize == text.text.hiddenSize,
            vision.deepstackVisualIndexes.isEmpty,
            [imageTokenId, videoTokenId, visionStartTokenId].allSatisfy({
                (0 ..< vocabulary).contains($0)
            })
        else {
            throw ModelFactoryError.invalidConfiguration(
                "qwen4_moe: the vision tower must output hidden_size rows without deepstack "
                    + "features, and the media tokens must be in the vocabulary")
        }
    }
}

public final class Qwen4MoE: Module, VLMModel, KVCacheDimensionProvider,
    QuantizedKVCacheSupporting
{
    @ModuleInfo(key: "vision_tower") private var visionModel: Qwen3VLVision.VisionModel
    @ModuleInfo(key: "model") var model: Qwen4ExpModelInner
    @ModuleInfo(key: "lm_head") private var lmHead: Linear?

    let config: Qwen4MoEConfiguration

    public let vocabularySize: Int
    public let kvHeads: [Int]

    /// Why the last ``sanitize(weights:)`` could not prepare its checkpoint, thrown by the
    /// next ``update(parameters:verify:path:modulePath:)``, as the loader makes it.
    private let checkpointFailure = Qwen4ExpCheckpointFailure()

    public init(_ config: Qwen4MoEConfiguration) {
        self.config = config
        let text = config.text.text
        vocabularySize = text.vocabularySize
        kvHeads = Array(repeating: text.kvHeads, count: text.hiddenLayers)
        _visionModel.wrappedValue = Self.visionTower(config)
        _model.wrappedValue = Qwen4ExpModelInner(text)
        if !text.tieWordEmbeddings {
            _lmHead.wrappedValue = Linear(text.hiddenSize, text.vocabularySize, bias: false)
        }
        super.init()
    }

    /// The Qwen3-VL vision tower with the GELU of `config`.
    static func visionTower(_ config: Qwen4MoEConfiguration) -> Qwen3VLVision.VisionModel {
        Qwen3VLVision.VisionModel(
            config.vision, mlpApproximation: config.visionGELUApproximation)
    }

    public var loraLayers: [Module] { model.decoderLayers }

    /// Attention layers keep a `CacheList` of their keys and values, then the indexer keys
    /// and positions. Linear layers keep the deltanet and n-gram states. The QSA indexer
    /// needs every past key: `maxKVSize` is not applied.
    public func newCache(parameters: GenerateParameters?) -> [KVCache] {
        model.newCache(parameters: parameters)
    }

    /// Fuse the quantized projections that read the same input, for decoding.
    public func prepare() throws {
        try model.prepareFusedProjections()
    }

    private func logits(_ hidden: MLXArray) -> MLXArray {
        if let lmHead {
            return lmHead(hidden)
        }
        return model.embedTokens.asLinear(hidden)
    }

    /// Text continues one past the last position the cache keeps, so decoding needs no state.
    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        logits(model(inputs.ndim == 1 ? expandedDimensions(inputs, axis: 0) : inputs, cache: cache))
    }

    public func nextTokenLogits(
        _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?
    ) -> LMOutput {
        let tokens =
            input.tokens.ndim == 1 ? expandedDimensions(input.tokens, axis: 0) : input.tokens
        let hidden = model(tokens, cache: cache)
        let projection: Module = lmHead ?? model.embedTokens
        return .init(
            logits: logits(quantizedVocabularyProjectionInput(hidden, projection: projection)))
    }

    /// Throws a failed read of n-gram tables kept on disk, as well as invalid input.
    public func prepare(
        _ input: LMInput, cache: [KVCache], state: LMOutput.State?, windowSize: Int?
    ) throws -> PrepareResult {
        try model.checkNGramTables()
        let result = try prepareInput(input, cache: cache, state: state, windowSize: windowSize)
        try model.checkNGramTables()
        return result
    }

    private func prepareInput(
        _ input: LMInput, cache: [KVCache], state: LMOutput.State?, windowSize: Int?
    ) throws -> PrepareResult {
        guard input.audio == nil else {
            throw VLMError.processing("Qwen4 MoE does not support audio input")
        }

        let stepSize = max(1, windowSize ?? 512)
        guard input.image != nil || input.video != nil else {
            let tokens = input.text.tokens
            if any((tokens .== config.imageTokenId) .|| (tokens .== config.videoTokenId))
                .item(Bool.self)
            {
                throw VLMError.processing("Qwen4 MoE prompt has media tokens without media")
            }
            // The iterator adds the batch axis to the tokens a text prompt leaves to it.
            var text = input.text
            if text.tokens.ndim == 2, text.tokens.dim(0) == 1 {
                text = LMInput.Text(tokens: text.tokens[0], mask: text.mask?[0])
            }
            return try prepareText(text, cache: cache, state: state, stepSize: stepSize)
        }

        let tokens =
            input.text.tokens.ndim == 1
            ? input.text.tokens.expandedDimensions(axis: 0) : input.text.tokens
        guard tokens.dim(0) == 1, tokens.dim(1) > 0, Self.masksNothing(input.text) else {
            throw VLMError.processing("Qwen4 MoE takes one unpadded prompt with images or video")
        }

        // Each image and video row replaces one of its placeholder tokens, in order.
        let ids = tokens.asArray(Int.self)
        let embeddings = model.embedTokens(tokens)
        func insert(pixels: MLXArray?, frames: [THW]?, token: Int) throws {
            let indices = ids.indices.filter { ids[$0] == token }
            guard let pixels, let frames else {
                guard indices.isEmpty else {
                    throw VLMError.processing("Qwen4 MoE prompt has media tokens without media")
                }
                return
            }
            let (features, _) = visionModel(
                pixels.asType(visionModel.patchEmbed.proj.weight.dtype), gridTHW: frames)
            guard indices.count == features.dim(0) else {
                throw VLMError.processing(
                    "Qwen4 MoE prompt has \(indices.count) media tokens for "
                        + "\(features.dim(0)) media features")
            }
            embeddings[0, MLXArray(indices), 0...] = features.asType(embeddings.dtype)
        }
        try insert(
            pixels: input.image?.pixels, frames: input.image?.frames, token: config.imageTokenId)
        try insert(
            pixels: input.video?.pixels, frames: input.video?.frames, token: config.videoTokenId)

        // The (t, h, w) positions of the prompt, after the ones the cache holds.
        let (positionIds, _) = Qwen3VLLanguage.getRopeIndex(
            inputIds: tokens,
            imageGridTHW: input.image?.frames,
            videoGridTHW: input.video?.frames,
            spatialMergeSize: config.vision.spatialMergeSize,
            imageTokenId: config.imageTokenId,
            videoTokenId: config.videoTokenId,
            visionStartTokenId: config.visionStartTokenId,
            positionOffset: cache.isEmpty ? 0 : model.nextPosition(cache: cache))
        let positions = positionIds.transposed(1, 2, 0)

        let cache = cache.isEmpty ? nil : cache
        func forward(_ range: Range<Int>) -> MLXArray {
            model(
                tokens[0..., range], embeddings: embeddings[0..., range, 0...], cache: cache,
                positions: positions[0..., range, 0...])
        }
        // Without a cache, chunks would not see each other: one forward takes the prompt.
        // With one, chunks of `stepSize` leave at least the last token to the forward that
        // gives the logits.
        let total = tokens.dim(1)
        var consumed = 0
        if let cache {
            while total - consumed > 1 {
                try Task.checkCancellation()
                let n = min(stepSize, total - consumed - 1)
                _ = forward(consumed ..< (consumed + n))
                consumed += n
                asyncEval(cache)
                Memory.clearCache()
            }
            if consumed > 0 {
                eval(cache)
            }
        }
        let hidden = forward(consumed ..< total)
        let projection: Module = lmHead ?? model.embedTokens
        let logits = logits(quantizedVocabularyProjectionInput(hidden, projection: projection))
        return .logits(LMOutput(logits: logits[0..., (-1)..., 0...]))
    }

    /// A text prompt, in chunks as an `LLMModel` prefills it.
    private func prepareText(
        _ text: LMInput.Text, cache: [KVCache], state: LMOutput.State?, stepSize: Int
    ) throws -> PrepareResult {
        var text = text
        guard !cache.isEmpty, text.tokens.size > stepSize else { return .tokens(text) }

        try withPreparedCache(cache, lengths: text.sequenceLengths) {
            var state = state
            while text.tokens.size > stepSize {
                try Task.checkCancellation()
                let output = self(text[.newAxis, ..<stepSize], cache: cache, state: state)
                state = output.state
                asyncEval(cache)
                Memory.clearCache()
                text = text[stepSize...]
            }
            eval(cache)
        }
        return .tokens(text)
    }

    /// Whether the prompt's mask keeps every token.
    private static func masksNothing(_ text: LMInput.Text) -> Bool {
        guard let mask = text.mask else { return true }
        return mask.size == text.tokens.size && (mask .== 1).all().item(Bool.self)
    }

    /// The checkpoint `weights` as this model's parameters.
    ///
    /// - Throws: `ModelFactoryError.invalidConfiguration` for a checkpoint that does not fit
    ///   the configuration, such as n-gram hash constants built from another `seed`.
    public func prepareCheckpoint(_ weights: [String: MLXArray]) throws -> [String: MLXArray] {
        var weights = try model.prepareCheckpoint(weights, vision: true)
        // mlx-lm stores the Conv3d patch embedding as a Linear over (C, T, H, W).
        let patch = "vision_tower.patch_embed.proj.weight"
        if let weight = weights[patch], weight.ndim == 2 {
            let v = config.vision
            weights[patch] = weight.reshaped(
                weight.dim(0), v.inChannels, v.temporalPatchSize, v.patchSize, v.patchSize)
        }
        return visionModel.sanitize(weights: weights)
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        checkpointFailure.prepare(weights, with: prepareCheckpoint)
    }

    @discardableResult
    public override func update(
        parameters: ModuleParameters, verify: VerifyUpdate, path: [String] = [],
        modulePath: [String] = []
    ) throws -> Self {
        try checkpointFailure.throwPending()
        return try super.update(
            parameters: parameters, verify: verify, path: path, modulePath: modulePath)
    }
}

extension Qwen4MoE: InferencePreparingModel {}

extension Qwen4MoE: CheckpointFileReadingModel, DiskBackedParametersModel {
    /// Reads the n-gram tables from `files` in place, unless ``Qwen4ExpRuntime/ngramTableStorage``
    /// is `.memory` or the checkpoint stores them in a layout that needs loading.
    public func attachCheckpointFiles(_ files: [URL]) throws {
        try model.bindNGramTables(files: files, storage: Qwen4ExpRuntime.ngramTableStorage)
    }

    public var diskBackedParameterBytes: Int { model.ngramTableBytesOnDisk }

    public func checkDiskBackedParameters() throws {
        try model.checkNGramTables()
    }
}

extension Qwen4MoE: Qwen4ExpMTPTarget {
    package var qwen4ExpModel: Qwen4ExpModelInner { model }
    package var qwen4ExpLMHead: Linear? { lmHead }
}
