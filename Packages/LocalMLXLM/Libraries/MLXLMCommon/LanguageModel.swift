// Copyright © 2024 Apple Inc.

import Foundation
import MLX
import MLXNN

/// Abstract form of a model that processes language.
public protocol BaseLanguageModel: Module {
    /// Optionally preprocess the weights and modify / remove values as needed.
    func sanitize(weights: [String: MLXArray]) -> [String: MLXArray]

    /// Optionally preprocess the weights with access to safetensor metadata.
    ///
    /// The default implementation forwards to ``sanitize(weights:)``.
    /// Models can override this to inspect metadata (e.g. check `metadata["format"] == "mlx"`)
    /// and skip or customize sanitization accordingly.
    func sanitize(weights: [String: MLXArray], metadata: [String: String]) -> [String: MLXArray]
}

/// Optional metadata a model wants written into converted safetensors.
///
/// Model-specific metadata lets future loaders distinguish transformed MLX-native
/// checkpoints from original upstream checkpoints without relying only on tensor shapes.
public protocol ModelConversionMetadataProvider {
    var modelConversionMetadata: [String: String] { get }
}

extension BaseLanguageModel {
    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        weights
    }

    public func sanitize(weights: [String: MLXArray], metadata: [String: String]) -> [String:
        MLXArray]
    {
        sanitize(weights: weights)
    }
}

package func filterLMHeadWeights(
    from weights: [String: MLXArray], tiedWordEmbeddings: Bool
) -> [String: MLXArray] {
    guard tiedWordEmbeddings else { return weights }

    return weights.filter { key, _ in
        !key.split(separator: ".").contains("lm_head")
    }
}

/// Time/Height/Width struct to represent information about input images.
public struct THW: Sendable {

    public let t: Int
    public let h: Int
    public let w: Int

    public init(_ t: Int, _ h: Int, _ w: Int) {
        self.t = t
        self.h = h
        self.w = w
    }

    public var values: (Int, Int, Int) {
        (t, h, w)
    }

    public var product: Int { t * h * w }
}

/// Representation of ``LanguageModel`` input.
///
/// This can contain text (tokens), prepared images (`MLXArray`), or other media as
/// needed. ``LMInput`` is produced by ``UserInputProcessor`` in response
/// to ``UserInput``.
///
/// The ``ModelContext`` holds the ``UserInputProcessor`` associated with a
/// ``LanguageModel``.
public struct LMInput {
    public let text: Text
    public let image: ProcessedImage?
    public let video: ProcessedVideo?
    public let audio: ProcessedAudio?

    /// Representation of tokenized input text.
    public struct Text {

        /// input token array
        public let tokens: MLXArray

        /// optional mask array
        public let mask: MLXArray?

        public init(tokens: MLXArray, mask: MLXArray? = nil) {
            self.tokens = tokens
            self.mask = mask
        }

        public subscript(
            indices: MLXArrayIndex..., stream stream: StreamOrDevice = .default
        ) -> Text {
            Text(tokens: tokens[indices, stream: stream], mask: mask?[indices, stream: stream])
        }

        public subscript(
            text indices: MLXArrayIndex..., stream stream: StreamOrDevice = .default
        ) -> Text {
            Text(tokens: tokens[indices, stream: stream], mask: mask)
        }

        /// Per-batch sequence lengths derived from the optional attention mask.
        public var sequenceLengths: [Int]? {
            if let mask {
                return mask.asType(.int32).sum(axis: -1).asArray(Int.self)
            }
            guard tokens.ndim == 2 else { return nil }
            return Array(repeating: tokens.dim(1), count: tokens.dim(0))
        }
    }

    /// Representation of prepared input image(s).
    public struct ProcessedImage {

        /// Concatenated pixels from one or more images
        public let pixels: MLXArray
        /// Optional per-patch position ids for encoder-free vision embedders.
        public let positionIds: MLXArray?
        /// Time, height, and width of the images
        public let frames: [THW]?

        public init(
            pixels: MLXArray, positionIds: MLXArray? = nil, frames: [THW]? = nil
        ) {
            self.pixels = pixels
            self.positionIds = positionIds
            self.frames = frames
        }
    }

    /// Representation of prepared input video(s).
    /// For now, this is virtually identical to ProcessedImage.
    public struct ProcessedVideo {

        public let pixels: MLXArray
        public let positionIds: MLXArray?
        public let frames: [THW]?

        public init(
            pixels: MLXArray, positionIds: MLXArray? = nil, frames: [THW]? = nil
        ) {
            self.pixels = pixels
            self.positionIds = positionIds
            self.frames = frames
        }
    }

    /// Representation of prepared audio features.
    public struct ProcessedAudio {
        public let features: MLXArray
        public let mask: MLXArray?

        public init(features: MLXArray, mask: MLXArray? = nil) {
            self.features = features
            self.mask = mask
        }

        public init(samples: MLXArray) {
            self.init(features: samples)
        }
    }

    public init(tokens: MLXArray, mask: MLXArray? = nil) {
        self.init(text: .init(tokens: tokens, mask: mask))
    }

    public init(
        text: LMInput.Text,
        image: LMInput.ProcessedImage? = nil,
        video: LMInput.ProcessedVideo? = nil,
        audio: LMInput.ProcessedAudio? = nil
    ) {
        self.text = text
        self.image = image
        self.video = video
        self.audio = audio
    }
}

/// ``LanguageModel`` step output. This is consumed internally
/// by the ``TokenIterator``.
public struct LMOutput {

    /// logits (one hot vector of probabilities for tokens)
    public let logits: MLXArray

    /// optional ``State`` to carry forward into the next step
    public let state: State?

    /// typed key for use in ``State``
    public struct Key<T>: Identifiable, Sendable {
        public let id: String

        public init(_ id: String) {
            self.id = id
        }
    }

    /// Dictionary of typed ``Key`` to carry state between steps.
    public struct State {
        private var contents: [String: Any]

        public init() {
            self.contents = [:]
        }

        /// Exact value snapshot for transactional decoding. Unknown reference
        /// types must opt out instead of sharing mutable model state.
        public func speculativeSnapshot() -> State? {
            var result = State()
            for (key, value) in contents {
                switch value {
                case let array as MLXArray: result.contents[key] = array[.ellipsis]
                case let arrays as [MLXArray]: result.contents[key] = arrays.map { $0[.ellipsis] }
                case is Int, is Int32, is Int64, is UInt, is Float, is Double, is Bool, is String,
                     is [Int], is [Float], is [Double]: result.contents[key] = value
                default: return nil
                }
            }
            return result
        }

        private struct PromptCacheEntry: Codable {
            let key: String
            let kind: String
            let start: Int
            let count: Int
            let scalar: Data?
        }

        /// Preserve typed auxiliary model state alongside a disk KV cache.
        /// Unsupported values refuse persistence rather than silently losing state.
        public func promptCacheRepresentation() throws -> (arrays: [MLXArray], schema: String) {
            guard contents.count <= 10_000 else { throw CocoaError(.coderInvalidValue) }
            var arrays: [MLXArray] = []
            var entries: [PromptCacheEntry] = []
            let encoder = JSONEncoder()
            for key in contents.keys.sorted() {
                let start = arrays.count
                var kind: String
                var scalar: Data?
                switch contents[key]! {
                case let value as MLXArray: kind = "array"; arrays.append(value)
                case let value as [MLXArray]: kind = "arrays"; arrays.append(contentsOf: value)
                case let value as Int: kind = "int"; scalar = try encoder.encode(value)
                case let value as Int32: kind = "int32"; scalar = try encoder.encode(value)
                case let value as Int64: kind = "int64"; scalar = try encoder.encode(value)
                case let value as UInt: kind = "uint"; scalar = try encoder.encode(value)
                case let value as Float: kind = "float"; scalar = try encoder.encode(value)
                case let value as Double: kind = "double"; scalar = try encoder.encode(value)
                case let value as Bool: kind = "bool"; scalar = try encoder.encode(value)
                case let value as String: kind = "string"; scalar = try encoder.encode(value)
                case let value as [Int]: kind = "ints"; scalar = try encoder.encode(value)
                case let value as [Float]: kind = "floats"; scalar = try encoder.encode(value)
                case let value as [Double]: kind = "doubles"; scalar = try encoder.encode(value)
                default: throw CocoaError(.coderInvalidValue)
                }
                entries.append(PromptCacheEntry(key: key, kind: kind, start: start,
                                                count: arrays.count - start, scalar: scalar))
            }
            return (arrays, String(decoding: try encoder.encode(entries), as: UTF8.self))
        }

        public static func fromPromptCacheRepresentation(arrays: [MLXArray], schema: String) throws -> State {
            let decoder = JSONDecoder()
            let entries = try decoder.decode([PromptCacheEntry].self, from: Data(schema.utf8))
            guard entries.count <= 10_000 else { throw CocoaError(.coderInvalidValue) }
            var result = State()
            var nextArray = 0
            for entry in entries {
                guard result.contents[entry.key] == nil, entry.start == nextArray, entry.count >= 0,
                      entry.count <= arrays.count - nextArray else { throw CocoaError(.coderInvalidValue) }
                let values = Array(arrays[nextArray..<(nextArray + entry.count)])
                nextArray += entry.count
                if entry.kind == "array" {
                    guard values.count == 1, entry.scalar == nil else { throw CocoaError(.coderInvalidValue) }
                    result.contents[entry.key] = values[0]
                } else if entry.kind == "arrays" {
                    guard entry.scalar == nil else { throw CocoaError(.coderInvalidValue) }
                    result.contents[entry.key] = values
                } else {
                    guard values.isEmpty, let data = entry.scalar else { throw CocoaError(.coderInvalidValue) }
                    switch entry.kind {
                    case "int": result.contents[entry.key] = try decoder.decode(Int.self, from: data)
                    case "int32": result.contents[entry.key] = try decoder.decode(Int32.self, from: data)
                    case "int64": result.contents[entry.key] = try decoder.decode(Int64.self, from: data)
                    case "uint": result.contents[entry.key] = try decoder.decode(UInt.self, from: data)
                    case "float": result.contents[entry.key] = try decoder.decode(Float.self, from: data)
                    case "double": result.contents[entry.key] = try decoder.decode(Double.self, from: data)
                    case "bool": result.contents[entry.key] = try decoder.decode(Bool.self, from: data)
                    case "string": result.contents[entry.key] = try decoder.decode(String.self, from: data)
                    case "ints": result.contents[entry.key] = try decoder.decode([Int].self, from: data)
                    case "floats": result.contents[entry.key] = try decoder.decode([Float].self, from: data)
                    case "doubles": result.contents[entry.key] = try decoder.decode([Double].self, from: data)
                    default: throw CocoaError(.coderInvalidValue)
                    }
                }
            }
            guard nextArray == arrays.count else { throw CocoaError(.coderInvalidValue) }
            return result
        }

        /// Tensor storage retained by per-call model state, without serializing
        /// scalar metadata or evaluating/allocating another tensor graph.
        var residentArrayBytes: Int {
            contents.values.reduce(0) { total, value in
                if let array = value as? MLXArray { return total + array.nbytes }
                if let arrays = value as? [MLXArray] {
                    return arrays.reduce(total) { $0 + $1.nbytes }
                }
                return total
            }
        }

        public subscript<T>(_ key: Key<T>) -> T? {
            get {
                contents[key.id] as? T
            }
            set {
                contents[key.id] = newValue
            }
        }
    }

    public init(logits: MLXArray, state: LMOutput.State? = nil) {
        self.logits = logits
        self.state = state
    }
}

/// The result of the call to ``LanguageModel/prepare(_:cache:state:windowSize:)``
public enum PrepareResult {
    /// tokens to process by the ``TokenIterator``
    case tokens(LMInput.Text)

    /// logits representing the next token
    case logits(LMOutput)
}

/// Interface for all Language Models (e.g. LLM, VLM).
///
/// The language model is typically called by the ``TokenIterator`` and it:
///
/// - consumes the ``LMInput``
/// - calls ``prepare(_:cache:state:windowSize:)`` to initialize the KVCache and consume the prompt
/// - calls ``callAsFunction(_:cache:state:)-9kuvf`` for each token, producing an ``LMOutput``
/// - the ``TokenIterator`` accumulates this information into a ``GenerateResult``
public protocol LanguageModel: BaseLanguageModel {

    /// Prepare the cache state and consume the ``LMInput``.
    ///
    /// `state` is the ``LMOutput/state`` a caller carried over from earlier
    /// evaluation against the same `cache` — present when `cache` is already
    /// warm (a multi-turn chat, a tool-call restart, a restored prompt
    /// cache). Models that keep per-call positional state (e.g. the M-RoPE
    /// `ropeDeltas` of the Qwen VLM families) use it to anchor the new
    /// tokens' positions at the cache offset; models without such state can
    /// ignore it. In the typical cold call it is `nil`.
    ///
    /// This can return:
    /// - ``PrepareResult/tokens(_:)`` if the caller should evaluate the (remaining) tokens normally
    /// - ``PrepareResult/logits(_:)`` to produce the next token from the prompt
    func prepare(_ input: LMInput, cache: [KVCache], state: LMOutput.State?, windowSize: Int?)
        throws -> PrepareResult

    /// Primary entry point to produce a step (single token) from the model
    func callAsFunction(_ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?)
        -> LMOutput

    /// Evaluate all cache positions while allowing unused logit rows to be omitted.
    /// Scoring and speculative verification continue to use the regular forward.
    func nextTokenLogits(_ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?) -> LMOutput

    /// Models may implement this simplified interface if they do not produce any ``LMOutput/State``
    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray

    /// create a new array of ``KVCache``: automatic implementation if self
    /// implements ``KVCacheDimensionProvider``
    func newCache(parameters: GenerateParameters?) -> [KVCache]
}

/// Opt-in for models whose attention layers accept ``QuantizedKVCacheProtocol``.
///
/// A plain ``KVCacheSimple`` does not establish this capability: some attention
/// implementations call its floating-point `update` method directly. Memory
/// recovery must require this contract before replacing any cache. Recurrent,
/// rotating and other unsupported cache leaves remain in their original form.
public protocol QuantizedKVCacheSupporting: LanguageModel {}

extension LanguageModel {
    public func nextTokenLogits(
        _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?
    ) -> LMOutput {
        callAsFunction(input, cache: cache, state: state)
    }

    public func callAsFunction(_ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?)
        -> LMOutput
    {
        let logits = callAsFunction(input.tokens, cache: cache)
        return .init(logits: logits)
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        fatalError("callAsFunction(inputs:cache:) not implemented for \(Self.self)")
    }
}

/// Optional protocol that can be implemented by ``LanguageModel`` and will
/// provide an automatic implementation of ``LanguageModel/newCache(parameters:)``
public protocol KVCacheDimensionProvider {
    var kvHeads: [Int] { get }
}

extension LanguageModel where Self: KVCacheDimensionProvider {
    public func newCache(parameters: GenerateParameters?) -> [KVCache] {
        // Create one cache per layer (kvHeads.count = number of layers)
        // The number of heads per layer (kvHeads[i]) is not used for cache creation
        let numLayers = kvHeads.count

        // Follow Python logic: use RotatingKVCache if maxKVSize is provided
        if let maxKVSize = parameters?.maxKVSize {
            return (0 ..< numLayers).map { _ in
                RotatingKVCache(maxSize: maxKVSize, keep: 4)
            }
        } else {
            return (0 ..< numLayers).map { _ in KVCacheSimple() }
        }
    }
}

/// Optional capability for language models whose forward pass is a final-hidden-state
/// stack followed by a vocabulary projection.
///
/// Callers can select positions before projecting, for example to score only the last
/// token of each row. The model keeps ownership of normalization, masking, and the cache;
/// pass ragged batches through ``withPreparedCache(_:lengths:_:)`` as for any forward pass.
package protocol HiddenStateLanguageModel: LanguageModel {
    /// Returns final, normalized hidden states `[batch, sequence, hidden]`.
    func hiddenStates(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray

    /// Projects hidden states `[..., hidden]` to vocabulary logits `[..., vocabulary]`.
    ///
    /// Include any logit scaling or soft-capping, so that projecting all positions gives the
    /// same logits as ``LanguageModel/callAsFunction(_:cache:)``.
    func projectLogits(_ hiddenStates: MLXArray) -> MLXArray
}
