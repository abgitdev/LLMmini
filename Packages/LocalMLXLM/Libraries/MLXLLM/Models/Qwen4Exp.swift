// Copyright © 2026 Apple Inc.
//
// Port of https://github.com/ml-explore/mlx-lm/blob/c4c9c762cc797fd979fc98645f5db5112753bbe9/mlx_lm/models/qwen4_exp.py
//
// Qwen3.8-Flash-Next and Qwen4 MoE, text only. The configuration and backbone are in
// MLXLMCommon (`Models/Qwen4Exp.swift`).

import Foundation
import MLX
import MLXLMCommon
import MLXNN

public typealias Qwen4ExpConfiguration = MLXLMCommon.Qwen4ExpConfiguration

public final class Qwen4ExpModel: Module, LLMModel, KVCacheDimensionProvider,
    QuantizedKVCacheSupporting
{
    public let vocabularySize: Int
    public let kvHeads: [Int]

    let configuration: Qwen4ExpTextConfiguration
    @ModuleInfo(key: "model") private var model: Qwen4ExpModelInner
    @ModuleInfo(key: "lm_head") private var lmHead: Linear?

    /// Why the last ``sanitize(weights:)`` could not prepare its checkpoint, thrown by the
    /// next ``update(parameters:verify:path:modulePath:)``, as the loader makes it.
    private let checkpointFailure = Qwen4ExpCheckpointFailure()

    public init(_ args: Qwen4ExpConfiguration) {
        let text = args.text
        configuration = text
        vocabularySize = text.vocabularySize
        kvHeads = Array(repeating: text.kvHeads, count: text.hiddenLayers)
        _model.wrappedValue = Qwen4ExpModelInner(text)
        if !text.tieWordEmbeddings {
            _lmHead.wrappedValue = Linear(text.hiddenSize, text.vocabularySize, bias: false)
        }
        super.init()
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        logits(model(inputs, cache: cache))
    }

    public func nextTokenLogits(
        _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?
    ) -> LMOutput {
        let hidden = model(input.tokens, cache: cache)
        let projection: Module = lmHead ?? model.embedTokens
        return .init(
            logits: logits(quantizedVocabularyProjectionInput(hidden, projection: projection)))
    }

    private func logits(_ hidden: MLXArray) -> MLXArray {
        if let lmHead {
            return lmHead(hidden)
        }
        return model.embedTokens.asLinear(hidden)
    }

    /// Attention layers keep a `CacheList` of their keys and values, then the indexer keys.
    /// Linear layers keep the deltanet conv and recurrent state; a PLE layer adds its conv
    /// state and n-gram context. The QSA indexer needs every past key: `maxKVSize` is not
    /// applied.
    public func newCache(parameters: GenerateParameters?) -> [KVCache] {
        model.newCache(parameters: parameters)
    }

    /// The default chunked prefill; throws a failed read of n-gram tables kept on disk.
    public func prepare(
        _ input: LMInput, cache: [KVCache], state: LMOutput.State?, windowSize: Int?
    ) throws -> PrepareResult {
        try model.checkNGramTables()
        let result = try prepareInChunks(input, cache: cache, state: state, windowSize: windowSize)
        try model.checkNGramTables()
        return result
    }

    /// Fuse the quantized projections that read the same input, for decoding.
    public func prepare() throws {
        try model.prepareFusedProjections()
    }

    /// The checkpoint `weights` as this model's parameters.
    ///
    /// - Throws: `ModelFactoryError.invalidConfiguration` for a checkpoint that does not fit
    ///   the configuration, such as n-gram hash constants built from another `seed`.
    public func prepareCheckpoint(_ weights: [String: MLXArray]) throws -> [String: MLXArray] {
        try model.prepareCheckpoint(weights, vision: false)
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

// MARK: - LoRA

extension Qwen4ExpModel: LoRAModel {
    public var loraLayers: [Module] {
        model.decoderLayers
    }
}

extension Qwen4ExpModel: InferencePreparingModel {}

extension Qwen4ExpModel: CheckpointFileReadingModel, DiskBackedParametersModel {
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

extension Qwen4ExpModel: Qwen4ExpMTPTarget {
    package var qwen4ExpModel: Qwen4ExpModelInner { model }
    package var qwen4ExpLMHead: Linear? { lmHead }
}
