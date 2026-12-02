import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

struct BonsaiNativeError: LocalizedError, Equatable {
    let code: String

    var errorDescription: String? {
        String(format: String(localized: "This Bonsai package is not compatible with native loading (%@)."), code)
    }
}

struct BonsaiPackedModule: Decodable, Equatable {
    let path: String
    let block: Int
    let embedding: Bool
    let dtype: String

    func validate() throws {
        let parts = path.split(separator: ".", omittingEmptySubsequences: false)
        guard !parts.isEmpty, path.utf8.count <= 256,
              parts.allSatisfy({ !$0.isEmpty && $0.allSatisfy { $0.isASCII && ($0.isLetter || $0.isNumber || $0 == "_") } }),
              dtype == "float16", [0, 512, 1024, 2048, 4096].contains(block),
              embedding == (path == "model.embed_tokens") else {
            throw BonsaiNativeError(code: "module-record")
        }
    }
}

struct BonsaiNativeConfiguration: Decodable {
    let modelType: String
    let schemaVersion: Int
    let baseModelType: String
    let tensorNamespace: String
    let gdnActivationLayout: String
    let hadamardConfig: String
    let components: Components
    let quantization: Quantization
    let modules: [BonsaiPackedModule]
    let textConfiguration: Qwen35TextConfiguration

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case schemaVersion = "schema_version"
        case baseModelType = "base_model_type"
        case tensorNamespace = "tensor_namespace"
        case gdnActivationLayout = "gdn_activation_layout"
        case hadamardConfig = "hadamard_config"
        case textConfiguration = "text_config"
        case components, quantization, modules
    }

    struct Components: Decodable {
        let text: Bool
        let vision: Bool
        let mtp: Bool
    }

    struct Quantization: Decodable {
        let bits: Int
        let groupSize: Int
        let mode: String

        enum CodingKeys: String, CodingKey {
            case bits, mode
            case groupSize = "group_size"
        }
    }

    static func decode(_ data: Data) throws -> Self {
        // Validate before the pinned decoder, which derives headDim by division.
        let object = try JSONSerialization.jsonObject(with: data) as? [String: Any]
        guard let text = object?["text_config"] as? [String: Any] else {
            throw BonsaiNativeError(code: "text-configuration")
        }
        let dimensions = ["hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads",
                          "num_key_value_heads", "head_dim", "vocab_size", "linear_num_value_heads",
                          "linear_num_key_heads", "linear_key_head_dim", "linear_value_head_dim",
                          "linear_conv_kernel_dim", "full_attention_interval"]
        guard dimensions.allSatisfy({ key in
            guard let value = text[key] as? Int else { return false }
            return value > 0 && value <= 1_048_576
        }), let valueHeads = text["linear_num_value_heads"] as? Int,
              let keyHeads = text["linear_num_key_heads"] as? Int, valueHeads % keyHeads == 0,
              let attentionHeads = text["num_attention_heads"] as? Int,
              let kvHeads = text["num_key_value_heads"] as? Int, attentionHeads % kvHeads == 0,
              let layers = text["num_hidden_layers"] as? Int, (2...1024).contains(layers),
              let interval = text["full_attention_interval"] as? Int, (2...layers).contains(interval),
              let convolution = text["linear_conv_kernel_dim"] as? Int, convolution >= 2,
              text["model_type"] as? String == "qwen3_5_text",
              text["tie_word_embeddings"] as? Bool == false,
              (text["num_experts"] as? Int ?? 0) == 0 else {
            throw BonsaiNativeError(code: "text-configuration")
        }
        if let layerTypes = text["layer_types"] as? [String] {
            guard layerTypes == (0..<layers).map({ ($0 + 1) % interval == 0 ? "full_attention" : "linear_attention" }) else {
                throw BonsaiNativeError(code: "layer-layout")
            }
        }
        let result = try JSONDecoder().decode(Self.self, from: data)
        guard result.modelType == BonsaiNativeLoader.modelType,
              result.schemaVersion == 2, result.baseModelType == "qwen3_5",
              result.tensorNamespace == "mlx-vlm-qwen3_5",
              result.gdnActivationLayout == "grouped", result.hadamardConfig == "hadamard.json",
              result.components.text, !result.components.mtp,
              result.quantization.bits == 2, result.quantization.groupSize == 128,
              result.quantization.mode == "affine",
              !result.modules.isEmpty, result.modules.count <= 8192,
              Set(result.modules.map(\.path)).count == result.modules.count,
              result.modules.contains(where: { $0.embedding }),
              result.modules.contains(where: { $0.path == "lm_head" }) else {
            throw BonsaiNativeError(code: "configuration")
        }
        // Mirror the pinned decoder's effective override through its public
        // value decoder; model configuration storage is internal to the SDK.
        struct RotaryMetadata: Decodable {
            let head: Int
            let factor: Float
            enum CodingKeys: String, CodingKey { case head_dim, partial_rotary_factor, rope_parameters }
            init(from decoder: any Decoder) throws {
                let values = try decoder.container(keyedBy: CodingKeys.self)
                head = try values.decode(Int.self, forKey: .head_dim)
                if let parameters = try values.decodeIfPresent([String: StringOrNumber].self, forKey: .rope_parameters) {
                    factor = parameters["partial_rotary_factor"]?.asFloat() ?? 0.25
                } else { factor = try values.decodeIfPresent(Float.self, forKey: .partial_rotary_factor) ?? 0.25 }
            }
        }
        let rotaryMetadata = try JSONDecoder().decode(RotaryMetadata.self,
            from: JSONSerialization.data(withJSONObject: text))
        let factor = rotaryMetadata.factor
        let head = rotaryMetadata.head
        let rotary = Float(head) * factor
        guard factor.isFinite, factor > 0, factor <= 1,
              let dimensions = Int(exactly: rotary.rounded(.towardZero)), dimensions > 0,
              dimensions <= head, dimensions.isMultiple(of: 2) else {
            throw BonsaiNativeError(code: "rotary-dimensions")
        }
        try result.modules.forEach { try $0.validate() }
        return result
    }

    func validateHadamard(_ data: Data) throws {
        guard let object = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              object["prism.hadamard.version"] as? Int == 1,
              let block = object["prism.hadamard.block_size"] as? Int,
              object["prism.hadamard.transform"] as? String == "normalized-sylvester-walsh-hadamard",
              object["prism.hadamard.axis"] as? String == "input-last-dimension",
              object["prism.hadamard.sign_mode"] as? String == "explicit",
              object["prism.hadamard.gdn_v_grouped"] as? Bool == true,
              let forward = object["prism.hadamard.weight_names"] as? [String],
              let inverse = object["prism.hadamard.inverse_weight_names"] as? [String],
              forward.count == Set(forward).count, inverse.count == Set(inverse).count,
              modules.allSatisfy({ $0.block == 0 || $0.block == block }),
              Set(forward) == Set(modules.filter { !$0.embedding && $0.block > 0 }.map { "language_model.\($0.path).weight" }),
              Set(inverse) == Set(modules.filter { $0.embedding && $0.block > 0 }.map { "language_model.\($0.path).weight" }) else {
            throw BonsaiNativeError(code: "hadamard-manifest")
        }
    }
}

enum BonsaiHadamard {
    static func validateSigns(_ values: [Float]?, width: Int, block: Int) throws {
        guard block > 0, block <= 4096, block.nonzeroBitCount == 1,
              width > 0, width % block == 0 else {
            throw BonsaiNativeError(code: "rotation-shape")
        }
        guard let values, values.count == width, values.allSatisfy({ $0 == -1 || $0 == 1 }) else {
            throw BonsaiNativeError(code: "signs")
        }
    }

    static func rotate(_ input: MLXArray, signs: MLXArray, block: Int, embedding: Bool) -> MLXArray {
        var value = input.asType(.float32)
        if !embedding { value = value * signs }
        value = hadamardTransform(value.reshaped(-1, block), scale: 1 / sqrt(Float(block)))
            .reshaped(input.shape)
        if embedding { value = value * signs }
        return value.asType(input.dtype)
    }
}

// Holding the signs inside a value keeps them out of Module's trainable parameter
// tree. They are validated metadata, not extra weights for strict update().
private struct BonsaiRotation {
    let signs: MLXArray
    let block: Int

    func apply(_ input: MLXArray, embedding: Bool) -> MLXArray {
        BonsaiHadamard.rotate(input, signs: signs, block: block, embedding: embedding)
    }
}

private final class BonsaiLinear: Linear {
    let scales: MLXArray
    let biases: MLXArray
    private let rotation: BonsaiRotation?

    init(weight: MLXArray, scales: MLXArray, biases: MLXArray, rotation: BonsaiRotation?) {
        self.scales = scales
        self.biases = biases
        self.rotation = rotation
        super.init(weight: weight)
    }

    override var shape: (Int, Int) { (weight.dim(0), weight.dim(1) * 16) }

    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        quantizedMM(rotation?.apply(x, embedding: false) ?? x, weight,
                    scales: scales, biases: biases, transpose: true, groupSize: 128, bits: 2)
    }
}

private final class BonsaiEmbedding: Embedding {
    let scales: MLXArray
    let biases: MLXArray
    private let rotation: BonsaiRotation?

    init(weight: MLXArray, scales: MLXArray, biases: MLXArray, rotation: BonsaiRotation?) {
        self.scales = scales
        self.biases = biases
        self.rotation = rotation
        super.init(weight: weight)
    }

    override var shape: (Int, Int) { (weight.dim(0), weight.dim(1) * 16) }

    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let indices = x.flattened()
        let rows = dequantized(weight[indices], scales: scales[indices], biases: biases[indices],
                               groupSize: 128, bits: 2)
            .reshaped(x.shape + [-1]).asType(.float16)
        return rotation?.apply(rows, embedding: true) ?? rows
    }

    override func asLinear(_ x: MLXArray) -> MLXArray {
        quantizedMM(rotation?.apply(x, embedding: false) ?? x, weight,
                    scales: scales, biases: biases, transpose: true, groupSize: 128, bits: 2)
    }
}

struct BonsaiTextInputProcessor: UserInputProcessor {
    let tokenizer: any MLXLMCommon.Tokenizer

    func prepare(input: UserInput) throws -> LMInput {
        guard input.images.isEmpty, input.videos.isEmpty, input.audios.isEmpty else {
            throw ComposerSubmissionError.unsupportedAttachments
        }
        let messages = DefaultMessageGenerator().generate(from: input)
        return try LMInput(tokens: MLXArray(tokenizer.applyChatTemplate(
            messages: messages, tools: input.tools, additionalContext: input.additionalContext)))
    }
}

enum BonsaiNativeLoader {
    static let modelType = "prism_hadamard_qwen35"

    static func loadContainer(directory: URL, tokenizerLoader: any TokenizerLoader) async throws -> ModelContainer {
        let config = try BonsaiNativeConfiguration.decode(metadata("config.json", in: directory))
        try config.validateHadamard(metadata("hadamard.json", in: directory))
        let tokenizer = try await tokenizerLoader.load(from: directory)
        let generation = try JSONDecoder().decode(GenerationConfigFile.self,
            from: metadata("generation_config.json", in: directory))
        // The text config names endoftext; the pack's chat template ends at im_end.
        guard let eos = tokenizer.eosToken, let eosID = tokenizer.convertTokenToId(eos) else {
            throw BonsaiNativeError(code: "chat-eos")
        }
        var eosIDs = Set(generation.eosTokenIds?.values ?? [])
        eosIDs.insert(eosID)
        guard let format = (tokenizer as? any LocalTokenizerToolFormatProviding)?.declaredToolCallFormat,
              format == .xmlFunction else { throw BonsaiNativeError(code: "chat-template") }
        let configuration = ModelConfiguration(directory: directory, stopStrings: generation.stopStrings,
                                               eosTokenIds: eosIDs, toolCallFormat: format)
        let model = try loadModel(config: config, directory: directory,
                                  loadsMTPHead: AppSettings.speculativeDecoding)
        return ModelContainer(context: .init(configuration: configuration, model: model,
            processor: BonsaiTextInputProcessor(tokenizer: tokenizer), tokenizer: tokenizer))
    }

    static let mtpHeadPath = "mtp/mtp-v2-head.safetensors"
    static let mtpHeadStemPrefix = "blk.64."

    /// Sidecar stems (GGUF block names) and the shared Qwen head's own keys.
    static let mtpHeadModules: [(stem: String, key: String, quantized: Bool)] = [
        ("nextn.eh_proj", "fc", true),
        ("nextn.enorm", "pre_fc_norm_embedding", false),
        ("nextn.hnorm", "pre_fc_norm_hidden", false),
        ("nextn.shared_head_norm", "norm", false),
        ("attn_norm", "layers.0.input_layernorm", false),
        ("post_attention_norm", "layers.0.post_attention_layernorm", false),
        ("attn_q", "layers.0.self_attn.q_proj", true),
        ("attn_k", "layers.0.self_attn.k_proj", true),
        ("attn_v", "layers.0.self_attn.v_proj", true),
        ("attn_output", "layers.0.self_attn.o_proj", true),
        ("attn_q_norm", "layers.0.self_attn.q_norm", false),
        ("attn_k_norm", "layers.0.self_attn.k_norm", false),
        ("ffn_gate", "layers.0.mlp.gate_proj", true),
        ("ffn_up", "layers.0.mlp.up_proj", true),
        ("ffn_down", "layers.0.mlp.down_proj", true),
    ]

    /// Maps every sidecar tensor exactly once. Packed weights are 4-bit affine
    /// words with FP16 group-32 scales and biases; norms are FP32 and run in
    /// FP16 like the reference loader. Shapes are checked against the head.
    static func mtpHeadWeights(_ arrays: [String: MLXArray]) throws -> [String: MLXArray] {
        var mapped: [String: MLXArray] = [:]
        var consumed = Set<String>()
        let prefix = arrays.keys.allSatisfy { $0.hasPrefix(mtpHeadStemPrefix) } ? mtpHeadStemPrefix : ""
        func take(_ stem: String, _ dtype: DType) throws -> MLXArray {
            let name = prefix + stem
            guard let value = arrays[name], value.dtype == dtype, value.ndim == (name.hasSuffix(".weight") && dtype == .float32 ? 1 : 2) else {
                throw BonsaiNativeError(code: "mtp-head")
            }
            consumed.insert(name)
            return value
        }
        for module in mtpHeadModules {
            if module.quantized {
                mapped[module.key + ".weight"] = try take(module.stem + ".weight", .uint32)
                mapped[module.key + ".scales"] = try take(module.stem + ".scales", .float16)
                mapped[module.key + ".biases"] = try take(module.stem + ".biases", .float16)
            } else {
                mapped[module.key + ".weight"] = try take(module.stem + ".weight", .float32).asType(.float16)
            }
        }
        guard consumed == Set(arrays.keys) else { throw BonsaiNativeError(code: "mtp-head") }
        return mapped
    }

    /// The head is optional. Only an admitted sidecar is read; a head that does
    /// not validate leaves the base model unchanged and running without it.
    @discardableResult
    static func installMTPHead(into model: Qwen35TextModel, directory: URL) throws -> Bool {
        guard (try ModelPackageProbe.inspectBonsaiMTPHead(at: directory)) != nil else { return false }
        do {
            let weights = try mtpHeadWeights(loadArrays(url: directory.appendingPathComponent(mtpHeadPath)))
            try Task.checkCancellation()
            try MLX.withError { try model.installSeparateMTPHead(weights: weights, groupSize: 32, bits: 4) }
        } catch is CancellationError {
            throw CancellationError()
        } catch {
            return false
        }
        return model.hasMTPHead
    }

    private static func metadata(_ name: String, in directory: URL) throws -> Data {
        let snapshot = try BoundedFileReader.read(at: directory.appendingPathComponent(name),
            maximumBytes: ModelPackageProbe.maximumRuntimeConfigurationBytes)
        guard !snapshot.isTruncated else { throw BonsaiNativeError(code: "metadata-size") }
        return snapshot.data
    }

    static func loadModel(config: BonsaiNativeConfiguration, directory: URL,
                          loadsMTPHead: Bool) throws -> Qwen35TextModel {
        let model = Qwen35TextModel(config.textConfiguration)
        var weights: [String: MLXArray] = [:]
        // loadArrays is lazy. Discard the vision graph before evaluating any tensors.
        for (key, value) in try loadArrays(url: directory.appendingPathComponent("model.safetensors")) {
            try Task.checkCancellation()
            if key.hasPrefix("vision_tower.") { continue }
            guard key.hasPrefix("language_model.") else { throw BonsaiNativeError(code: "tensor-namespace") }
            weights[String(key.dropFirst("language_model.".count))] = value
        }
        let leaves = Dictionary(uniqueKeysWithValues: model.leafModules().flattened())
        var replacements: [(String, Module)] = []
        for entry in config.modules {
            try Task.checkCancellation()
            guard let original = leaves[entry.path],
                  let weight = weights[entry.path + ".weight"],
                  let scales = weights[entry.path + ".scales"],
                  let biases = weights[entry.path + ".biases"] else {
                throw BonsaiNativeError(code: "module-weights")
            }
            let shape: (Int, Int)
            if entry.embedding, let embedding = original as? Embedding {
                shape = embedding.shape
            } else if !entry.embedding, let linear = original as? Linear, linear.bias == nil {
                shape = linear.shape
            } else {
                throw BonsaiNativeError(code: "module-type")
            }
            guard shape.1 % 128 == 0, weight.dtype == .uint32,
                  weight.shape == [shape.0, shape.1 / 16],
                  scales.shape == [shape.0, shape.1 / 128], biases.shape == scales.shape,
                  scales.dtype == .float16, biases.dtype == .float16 else {
                throw BonsaiNativeError(code: "affine-shape")
            }
            let signs = weights.removeValue(forKey: entry.path + ".signs")
            let rotation: BonsaiRotation?
            if entry.block > 0 {
                guard let signs, signs.shape == [shape.1],
                      [.float16, .float32, .bfloat16].contains(signs.dtype) else {
                    throw BonsaiNativeError(code: "signs")
                }
                let floatSigns = signs.asType(.float32)
                try BonsaiHadamard.validateSigns(floatSigns.asArray(Float.self), width: shape.1, block: entry.block)
                rotation = BonsaiRotation(signs: floatSigns, block: entry.block)
            } else {
                guard signs == nil else { throw BonsaiNativeError(code: "unused-signs") }
                rotation = nil
            }
            let replacement: Module = entry.embedding
                ? BonsaiEmbedding(weight: weight, scales: scales, biases: biases, rotation: rotation)
                : BonsaiLinear(weight: weight, scales: scales, biases: biases, rotation: rotation)
            replacements.append((entry.path, replacement))
        }
        try model.update(modules: ModuleChildren.unflattened(replacements), verify: [.noUnusedKeys])
        // The pack is already in MLX layout, including shifted norms and conv1d.
        // Strict verification rejects missing modules and any unconsumed signs.
        try model.update(parameters: ModuleParameters.unflattened(weights), verify: [.all])
        model.train(false)
        try Task.checkCancellation()
        eval(model)
        if loadsMTPHead { try installMTPHead(into: model, directory: directory) }
        return model
    }
}
