import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import XCTest
@testable import LLMini

/// A tiny package in the native Bonsai layout (Hadamard-rotated 2-bit embedding
/// and output projection) with an optional sidecar head in the shipped stem
/// names and 4-bit / group-32 packing. Everything is written to a temporary folder.
final class BonsaiMTPHeadTests: XCTestCase {
    private static let honestNote =
        "Local MTP head weights were detected. This trained head is not supported by the current runtime; prompt lookup remains available."
    private let hidden = 512, intermediate = 256, heads = 2, kvHeads = 1, headDim = 128, vocabulary = 64
    private var root: URL!
    private var previousArguments: [String: Any] = [:]

    override class func setUp() { super.setUp(); TestProcessRegistry.shared.install() }

    override func setUpWithError() throws {
        root = FileManager.default.temporaryDirectory
            .appendingPathComponent("bonsai-mtp-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        previousArguments = UserDefaults.standard.volatileDomain(forName: UserDefaults.argumentDomain)
    }

    override func tearDownWithError() throws {
        UserDefaults.standard.setVolatileDomain(previousArguments, forName: UserDefaults.argumentDomain)
        if let root { try? FileManager.default.removeItem(at: root) }
    }

    func testAdmittedHeadLoadsWithMappedWeightsAndReportsReadyWhenSpeculativeDecodingIsOn() async throws {
        try writePackage()
        let head = try writeHead(namespaced: true)
        setSpeculativeDecoding(true)

        let container = try await BonsaiNativeLoader.loadContainer(directory: root, tokenizerLoader: StubTokenizerLoader())
        let loaded = await container.perform { context -> (Bool, [String: [Float]], [String: [UInt32]]) in
            let parameters = Dictionary(uniqueKeysWithValues: context.model.parameters().flattened())
            let heads = parameters.filter { $0.key.hasPrefix("mtp.") }
            return ((context.model as? any HybridMTPModel)?.hasMTPHead == true,
                    heads.filter { $0.value.dtype != .uint32 }.mapValues { $0.asType(.float32).asArray(Float.self) },
                    heads.filter { $0.value.dtype == .uint32 }.mapValues { $0.asArray(UInt32.self) })
        }
        XCTAssertTrue(loaded.0, "An admitted head must be bound to the native Bonsai model")
        XCTAssertEqual(loaded.1.count + loaded.2.count, 31)
        // Compare by value but report only the stem: array dumps would flood the log.
        for (stem, key, quantized) in BonsaiMTPHeadTests.expectedMapping {
            if quantized {
                let words = try XCTUnwrap(head[stem + ".weight"], stem).asArray(UInt32.self)
                XCTAssertTrue(loaded.2["mtp." + key + ".weight"] == words, stem)
                for suffix in ["scales", "biases"] {
                    let values = try XCTUnwrap(head[stem + "." + suffix], stem).asType(.float32).asArray(Float.self)
                    XCTAssertTrue(loaded.1["mtp." + key + "." + suffix] == values, stem + "." + suffix)
                }
            } else {
                let norm = try XCTUnwrap(head[stem + ".weight"], stem).asType(.float16).asType(.float32).asArray(Float.self)
                XCTAssertTrue(loaded.1["mtp." + key + ".weight"] == norm, stem)
            }
        }

        // The engine binds runtime evidence exactly like this after a native load.
        var capability = try MTPPackageCapability.inspect(package: root)
        capability.runtimeLoaded = loaded.0
        XCTAssertEqual(capability.evidence, .declaredWithMatchingWeights)
        XCTAssertTrue(capability.runtimeAvailable)
        XCTAssertEqual(capability.runtimeReason, String(localized: "MTP head ready"))
    }

    func testGreedyTokensWithTheHeadAreIdenticalToDecodingWithoutIt() async throws {
        try writePackage()
        try writeHead()
        setSpeculativeDecoding(false)
        let plainContainer = try await BonsaiNativeLoader.loadContainer(directory: root, tokenizerLoader: StubTokenizerLoader())
        setSpeculativeDecoding(true)
        let headContainer = try await BonsaiNativeLoader.loadContainer(directory: root, tokenizerLoader: StubTokenizerLoader())
        let prompt = [3, 17, 42, 5, 9, 28, 61, 7]
        let parameters = GenerateParameters(maxTokens: 32, temperature: 0)

        let plain = try await plainContainer.perform { context -> (Bool, [Int]) in
            var iterator = try TokenIterator(input: .init(tokens: MLXArray(prompt)), model: context.model,
                                             parameters: parameters)
            var tokens: [Int] = []
            while let token = iterator.next() { tokens.append(token) }
            return ((context.model as? any HybridMTPModel)?.hasMTPHead == true, tokens)
        }
        XCTAssertFalse(plain.0, "With speculative decoding off the sidecar stays unread")
        XCTAssertEqual(plain.1.count, 32)

        let drafted = try await headContainer.perform { context -> ([Int], [Int], Bool, SpeculativeDecodingTelemetry?) in
            try withError { _ in
                var ordinary = try TokenIterator(input: .init(tokens: MLXArray(prompt)), model: context.model,
                                                 parameters: parameters)
                var ordinaryTokens: [Int] = []
                while let token = ordinary.next() { ordinaryTokens.append(token) }
                var state = LMOutput.State(); state[mtpEmitFlagKey] = true
                var iterator = try TokenIterator(input: .init(tokens: MLXArray(prompt)), model: context.model,
                                                 state: state, parameters: parameters)
                let enabled = iterator.enableMTP()
                var tokens: [Int] = []
                while let token = iterator.next() { tokens.append(token) }
                iterator.finishGeneration()
                return (ordinaryTokens, tokens, enabled, iterator.speculativeDecodingTelemetry)
            }
        }
        XCTAssertEqual(drafted.0, plain.1, "Binding the head must not change the target model")
        XCTAssertTrue(drafted.2, "The native Bonsai model must draft with its head")
        XCTAssertEqual(drafted.1, plain.1, "Greedy output must be identical with and without the head")
        let telemetry = try XCTUnwrap(drafted.3)
        XCTAssertGreaterThan(telemetry.draftModelCallCount, 0)
        XCTAssertGreaterThan(telemetry.draftTokenCount, 0)
        XCTAssertEqual(telemetry.targetModelCallCount, telemetry.roundCount)
        XCTAssertLessThanOrEqual(telemetry.acceptedDraftTokenCount, telemetry.draftTokenCount)
    }

    func testDisabledHeadKeepsTheNoteAndInvalidHeadsDoNotEarnIt() async throws {
        try writePackage()
        try writeHead()
        setSpeculativeDecoding(false)
        try await assertRunsWithoutHead()

        setSpeculativeDecoding(true)
        // A matching rank cannot make the wrong packed shape admissible.
        try writeHead(attentionQueryWords: hidden / 8 - 1)
        try await assertRunsWithoutHead(admitted: false)

        // Not admitted: a norm stored in the wrong precision.
        try writeHead(normType: .float16)
        try await assertRunsWithoutHead(admitted: false)

        // Not admitted: no manifest.
        try writeHead()
        try FileManager.default.removeItem(at: root.appendingPathComponent("mtp/head-manifest.json"))
        try await assertRunsWithoutHead(admitted: false)
    }

    @MainActor
    func testRowNoteForAnAdmittedHeadFollowsTheSettingAndNeverClaimsTheRuntimeCannotRunIt() throws {
        let capability = MTPPackageCapability(evidence: .declaredWithMatchingWeights, configuredLayers: 1,
                                              matchedLayers: [0], tensorCount: 31, separateHead: true)
        func row(architecture: String) -> ModelPickerRow {
            ModelPickerRow(model: DiscoveredModel(name: "Head fixture", inspection: .init(
                canonicalURL: root.appendingPathComponent(architecture, isDirectory: true),
                format: .mlxSafetensors, architecture: architecture, quantizationLabel: "2bit", kind: .llm,
                capabilities: .init(toolCalling: .declared), weightLayout: .single("model.safetensors"),
                sizeBytes: 8_600_000_000, incompatibilities: [], preOpensThinking: false,
                directEntryCount: 1, isModelPackage: true, mtpCapability: capability)),
                isSelected: false, isUnavailable: false, select: {})
        }
        let available = "MTP head available when Speculative decoding is on."
        setSpeculativeDecoding(true)
        XCTAssertEqual(row(architecture: BonsaiNativeLoader.modelType).speculativeDecodingNote,
                       String(localized: "MTP head ready"))
        setSpeculativeDecoding(false)
        XCTAssertEqual(row(architecture: BonsaiNativeLoader.modelType).speculativeDecodingNote,
                       String(localized: String.LocalizationValue(available)))
        // A head this runtime cannot run keeps the honest note in both states.
        for enabled in [true, false] {
            setSpeculativeDecoding(enabled)
            XCTAssertEqual(row(architecture: "qwen3_5").speculativeDecodingNote, Self.honestNote)
        }
        for language in ["ru", "de", "es", "fr", "it", "pt-BR", "nl", "pl", "uk", "tr", "zh-Hans", "zh-Hant",
                         "ja", "ko", "hi", "id", "vi", "th"] {
            let bundle = try XCTUnwrap(Bundle.main.url(forResource: language, withExtension: "lproj")
                .flatMap(Bundle.init(url:)))
            let translated = bundle.localizedString(forKey: available, value: "MISSING", table: nil)
            XCTAssertNotEqual(translated, "MISSING", language)
            XCTAssertNotEqual(translated, available, language)
        }
    }

    // MARK: - Fixture

    private static let expectedMapping: [(String, String, Bool)] = [
        ("nextn.eh_proj", "fc", true), ("nextn.enorm", "pre_fc_norm_embedding", false),
        ("nextn.hnorm", "pre_fc_norm_hidden", false), ("nextn.shared_head_norm", "norm", false),
        ("attn_norm", "layers.0.input_layernorm", false),
        ("post_attention_norm", "layers.0.post_attention_layernorm", false),
        ("attn_q", "layers.0.self_attn.q_proj", true), ("attn_k", "layers.0.self_attn.k_proj", true),
        ("attn_v", "layers.0.self_attn.v_proj", true), ("attn_output", "layers.0.self_attn.o_proj", true),
        ("attn_q_norm", "layers.0.self_attn.q_norm", false), ("attn_k_norm", "layers.0.self_attn.k_norm", false),
        ("ffn_gate", "layers.0.mlp.gate_proj", true), ("ffn_up", "layers.0.mlp.up_proj", true),
        ("ffn_down", "layers.0.mlp.down_proj", true),
    ]

    private func assertRunsWithoutHead(admitted: Bool = true, file: StaticString = #filePath, line: UInt = #line) async throws {
        let container = try await BonsaiNativeLoader.loadContainer(directory: root, tokenizerLoader: StubTokenizerLoader())
        let result = try await container.perform { context -> (Bool, Int, Bool) in
            var state = LMOutput.State(); state[mtpEmitFlagKey] = true
            var iterator = try TokenIterator(input: .init(tokens: MLXArray([3, 17, 42])), model: context.model,
                                             state: state, parameters: GenerateParameters(maxTokens: 4, temperature: 0))
            let enabled = iterator.enableMTP()
            var count = 0
            while iterator.next() != nil { count += 1 }
            return ((context.model as? any HybridMTPModel)?.hasMTPHead == true, count, enabled)
        }
        XCTAssertFalse(result.0, file: file, line: line)
        XCTAssertFalse(result.2, file: file, line: line)
        XCTAssertEqual(result.1, 4, file: file, line: line)
        var capability = try MTPPackageCapability.inspect(package: root)
        capability.runtimeLoaded = result.0
        XCTAssertEqual(capability.evidence, admitted ? .declaredWithMatchingWeights : .notDeclared, file: file, line: line)
        if admitted { XCTAssertEqual(capability.runtimeReason, Self.honestNote, file: file, line: line) }
    }

    private func setSpeculativeDecoding(_ enabled: Bool) {
        var arguments = previousArguments
        arguments[AppSettings.speculativeDecodingKey] = enabled
        UserDefaults.standard.setVolatileDomain(arguments, forName: UserDefaults.argumentDomain)
        XCTAssertEqual(AppSettings.speculativeDecoding, enabled)
    }

    private func normal(_ shape: [Int], seed: UInt64, scale: Float) -> MLXArray {
        MLXRandom.normal(shape, key: MLXRandom.key(seed)) * scale
    }

    private func signs(width: Int, seed: UInt64) -> MLXArray {
        MLXArray((0 ..< width).map { Float(($0 * 7 + Int(seed % 5)) % 3 == 0 ? -1 : 1) }).asType(.float16)
    }

    private func writeJSON(_ object: [String: Any], to name: String) throws {
        try JSONSerialization.data(withJSONObject: object, options: [.sortedKeys])
            .write(to: root.appendingPathComponent(name))
    }

    private func writePackage() throws {
        let modules: [[String: Any]] = [
            ["path": "model.embed_tokens", "block": 512, "embedding": true, "dtype": "float16"],
            ["path": "lm_head", "block": 512, "embedding": false, "dtype": "float16"],
        ]
        let text: [String: Any] = [
            "model_type": "qwen3_5_text", "hidden_size": hidden, "intermediate_size": intermediate,
            "num_hidden_layers": 2, "num_attention_heads": heads, "num_key_value_heads": kvHeads,
            "head_dim": headDim, "vocab_size": vocabulary, "linear_num_value_heads": 2,
            "linear_num_key_heads": 1, "linear_key_head_dim": 128, "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4, "full_attention_interval": 2, "tie_word_embeddings": false,
            "attention_bias": false, "rms_norm_eps": 1e-6, "max_position_embeddings": 4096,
            "mtp_num_hidden_layers": 0, "mtp_use_dedicated_embeddings": false,
            "rope_parameters": ["rope_type": "default", "rope_theta": 10_000_000,
                                "partial_rotary_factor": 0.25, "mrope_section": [6, 5, 5],
                                "mrope_interleaved": true],
        ]
        let configuration: [String: Any] = [
            "model_type": BonsaiNativeLoader.modelType, "schema_version": 2,
            "base_model_type": "qwen3_5", "tensor_namespace": "mlx-vlm-qwen3_5",
            "gdn_activation_layout": "grouped", "hadamard_config": "hadamard.json",
            "components": ["text": true, "vision": false, "mtp": false],
            "quantization": ["bits": 2, "group_size": 128, "mode": "affine"],
            "modules": modules, "text_config": text,
        ]
        try writeJSON(configuration, to: "config.json")
        try writeJSON([
            "prism.hadamard.version": 1, "prism.hadamard.block_size": 512,
            "prism.hadamard.transform": "normalized-sylvester-walsh-hadamard",
            "prism.hadamard.axis": "input-last-dimension", "prism.hadamard.sign_mode": "explicit",
            "prism.hadamard.gdn_v_grouped": true,
            "prism.hadamard.weight_names": ["language_model.lm_head.weight"],
            "prism.hadamard.inverse_weight_names": ["language_model.model.embed_tokens.weight"],
        ], to: "hadamard.json")
        try writeJSON(["eos_token_id": [vocabulary - 1]], to: "generation_config.json")

        let decoded = try BonsaiNativeConfiguration.decode(
            Data(contentsOf: root.appendingPathComponent("config.json")))
        let template = Qwen35TextModel(decoded.textConfiguration)
        var arrays: [String: MLXArray] = [:]
        var seed: UInt64 = 100
        for (name, value) in template.parameters().flattened() {
            seed += 1
            if name.hasPrefix("model.embed_tokens.") || name.hasPrefix("lm_head.") { continue }
            if value.ndim == 1 {
                arrays["language_model." + name] = (1 + normal(value.shape, seed: seed, scale: 0.05)).asType(.float32)
            } else {
                let fanIn = value.shape.dropFirst().reduce(1, *)
                arrays["language_model." + name] = normal(value.shape, seed: seed,
                    scale: 1 / Float(fanIn).squareRoot()).asType(.float16)
            }
        }
        for (path, scale) in [("model.embed_tokens", Float(1)), ("lm_head", Float(4) / Float(hidden).squareRoot())] {
            seed += 1
            let packed = quantized(normal([vocabulary, hidden], seed: seed, scale: scale).asType(.float16),
                                   groupSize: 128, bits: 2)
            arrays["language_model.\(path).weight"] = packed.wq
            arrays["language_model.\(path).scales"] = packed.scales
            arrays["language_model.\(path).biases"] = packed.biases!
            arrays["language_model.\(path).signs"] = signs(width: hidden, seed: seed + 500)
        }
        try MLX.save(arrays: arrays, metadata: ["format": "mlx"], url: root.appendingPathComponent("model.safetensors"))
    }

    @discardableResult
    private func writeHead(attentionQueryWords: Int? = nil, normType: DType = .float32,
                           namespaced: Bool = false) throws -> [String: MLXArray] {
        let folder = root.appendingPathComponent("mtp")
        try? FileManager.default.removeItem(at: folder)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        try JSONSerialization.data(withJSONObject: [
            "source_revision": "fixture-revision", "source_file": "Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf",
            "source_tensors": 15, "output_tensors": 31, "sha256": String(repeating: "a", count: 64),
            "head_output_weights": "shared target lm_head required",
        ]).write(to: folder.appendingPathComponent("head-manifest.json"))
        var arrays: [String: MLXArray] = [:]
        var seed: UInt64 = 900
        for (stem, output, input) in [
            ("attn_q", heads * headDim * 2, hidden), ("attn_k", kvHeads * headDim, hidden),
            ("attn_v", kvHeads * headDim, hidden), ("attn_output", hidden, heads * headDim),
            ("ffn_gate", intermediate, hidden), ("ffn_up", intermediate, hidden),
            ("ffn_down", hidden, intermediate), ("nextn.eh_proj", hidden, 2 * hidden),
        ] {
            seed += 1
            let packed = quantized(normal([output, input], seed: seed, scale: 1 / Float(input).squareRoot())
                .asType(.float16), groupSize: 32, bits: 4)
            var words = packed.wq
            if stem == "attn_q", let attentionQueryWords { words = words[0..., ..<attentionQueryWords] }
            arrays[stem + ".weight"] = words
            arrays[stem + ".scales"] = packed.scales
            arrays[stem + ".biases"] = packed.biases!
        }
        for (stem, width) in [
            ("attn_norm", hidden), ("attn_q_norm", headDim), ("attn_k_norm", headDim),
            ("post_attention_norm", hidden), ("nextn.enorm", hidden), ("nextn.hnorm", hidden),
            ("nextn.shared_head_norm", hidden),
        ] {
            seed += 1
            arrays[stem + ".weight"] = (1 + normal([width], seed: seed, scale: 0.05)).asType(normType)
        }
        let stored = namespaced ? Dictionary(uniqueKeysWithValues: arrays.map { ("blk.64." + $0.key, $0.value) }) : arrays
        try MLX.save(arrays: stored, metadata: [
            "namespace": "GGUF block 64 stems", "format": "mlx", "group_size": "32", "bits": "4",
        ], url: folder.appendingPathComponent("mtp-v2-head.safetensors"))
        return arrays
    }
}

private struct StubTokenizerLoader: TokenizerLoader {
    func load(from directory: URL) async throws -> any MLXLMCommon.Tokenizer { StubTokenizer() }
}

private struct StubTokenizer: MLXLMCommon.Tokenizer, LocalTokenizerToolFormatProviding {
    var declaredToolCallFormat: ToolCallFormat? { .xmlFunction }
    var bosToken: String? { nil }
    var eosToken: String? { "<eos>" }
    var unknownToken: String? { nil }
    func encode(text: String, addSpecialTokens: Bool) -> [Int] { text.unicodeScalars.map { Int($0.value) % 63 } }
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { tokenIds.map(String.init).joined(separator: ",") }
    func convertTokenToId(_ token: String) -> Int? { token == "<eos>" ? 63 : nil }
    func convertIdToToken(_ id: Int) -> String? { id == 63 ? "<eos>" : String(id) }
    func applyChatTemplate(messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
                           additionalContext: [String: any Sendable]?) throws -> [Int] { [3, 17, 42] }
}
