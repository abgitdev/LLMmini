import Foundation
import MLX
import MLXLMCommon
import XCTest
@testable import LLMini

final class BonsaiNativeLoaderTests: XCTestCase {
    private var moduleRecords: [[String: Any]] {
        [
            ["path": "model.embed_tokens", "block": 1024, "embedding": true, "dtype": "float16"],
            ["path": "lm_head", "block": 1024, "embedding": false, "dtype": "float16"],
            ["path": "model.layers.0.linear_attn.in_proj_a", "block": 0, "embedding": false, "dtype": "float16"],
        ]
    }

    private var configurationObject: [String: Any] {
        [
            "model_type": "prism_hadamard_qwen35", "schema_version": 2,
            "base_model_type": "qwen3_5", "tensor_namespace": "mlx-vlm-qwen3_5",
            "gdn_activation_layout": "grouped", "hadamard_config": "hadamard.json",
            "components": ["text": true, "vision": true, "mtp": false],
            "quantization": ["bits": 2, "group_size": 128, "mode": "affine"],
            "modules": moduleRecords,
            "text_config": [
                "model_type": "qwen3_5_text", "hidden_size": 1024,
                "intermediate_size": 2048, "num_hidden_layers": 4,
                "num_attention_heads": 8, "num_key_value_heads": 2, "head_dim": 128,
                "vocab_size": 128, "linear_num_value_heads": 4, "linear_num_key_heads": 2,
                "linear_key_head_dim": 128, "linear_value_head_dim": 128,
                "linear_conv_kernel_dim": 4, "full_attention_interval": 4,
                "tie_word_embeddings": false,
            ],
        ]
    }

    private var hadamardObject: [String: Any] {
        [
            "prism.hadamard.version": 1, "prism.hadamard.block_size": 1024,
            "prism.hadamard.transform": "normalized-sylvester-walsh-hadamard",
            "prism.hadamard.axis": "input-last-dimension", "prism.hadamard.sign_mode": "explicit",
            "prism.hadamard.gdn_v_grouped": true,
            "prism.hadamard.weight_names": ["language_model.lm_head.weight"],
            "prism.hadamard.inverse_weight_names": ["language_model.model.embed_tokens.weight"],
        ]
    }

    private func data(_ object: [String: Any]) throws -> Data {
        try JSONSerialization.data(withJSONObject: object, options: [.sortedKeys])
    }

    func testConfigurationParsesPackedModulesAndRejectsIncompleteOrDuplicateRecords() throws {
        let configuration = try BonsaiNativeConfiguration.decode(data(configurationObject))
        XCTAssertEqual(configuration.modules.map(\.path), [
            "model.embed_tokens", "lm_head", "model.layers.0.linear_attn.in_proj_a",
        ])
        XCTAssertEqual(configuration.modules.map(\.block), [1024, 1024, 0])
        XCTAssertEqual(configuration.modules.map(\.embedding), [true, false, false])

        var duplicate = configurationObject
        duplicate["modules"] = moduleRecords + [moduleRecords[0]]
        XCTAssertThrowsError(try BonsaiNativeConfiguration.decode(data(duplicate)))
        var missingHead = configurationObject
        missingHead["modules"] = [moduleRecords[0]]
        XCTAssertThrowsError(try BonsaiNativeConfiguration.decode(data(missingHead)))
        var missingEmbedding = configurationObject
        missingEmbedding["modules"] = [moduleRecords[1]]
        XCTAssertThrowsError(try BonsaiNativeConfiguration.decode(data(missingEmbedding)))
        var missingField = configurationObject
        var records = moduleRecords
        records[0]["embedding"] = nil
        missingField["modules"] = records
        XCTAssertThrowsError(try BonsaiNativeConfiguration.decode(data(missingField)))
    }

    func testConfigurationRejectsUnsupportedPackingContracts() throws {
        let invalidFields: [(String, Any)] = [
            ("schema_version", 1), ("base_model_type", "qwen3"),
            ("gdn_activation_layout", "ungrouped"), ("hadamard_config", "../hadamard.json"),
            ("quantization", ["bits": 4, "group_size": 128, "mode": "affine"]),
            ("quantization", ["bits": 2, "group_size": 64, "mode": "affine"]),
            ("components", ["text": true, "vision": true, "mtp": true]),
        ]
        for (key, value) in invalidFields {
            var object = configurationObject
            object[key] = value
            XCTAssertThrowsError(try BonsaiNativeConfiguration.decode(data(object)), key)
        }
        let invalidDimensions: [(String, Any)] = [
            ("num_hidden_layers", 1), ("num_hidden_layers", 1025),
            ("full_attention_interval", 1), ("full_attention_interval", 5),
            ("linear_conv_kernel_dim", 1),
            ("layer_types", ["linear_attention", "full_attention"]),
            ("layer_types", ["full_attention", "linear_attention", "linear_attention", "linear_attention"]),
        ]
        for (key, value) in invalidDimensions {
            var object = configurationObject
            var text = try XCTUnwrap(object["text_config"] as? [String: Any])
            text[key] = value
            object["text_config"] = text
            XCTAssertThrowsError(try BonsaiNativeConfiguration.decode(data(object)), key)
        }
        var minimum = configurationObject
        var text = try XCTUnwrap(minimum["text_config"] as? [String: Any])
        text["num_hidden_layers"] = 2
        text["full_attention_interval"] = 2
        text["linear_conv_kernel_dim"] = 2
        text["layer_types"] = ["linear_attention", "full_attention"]
        minimum["text_config"] = text
        XCTAssertNoThrow(try BonsaiNativeConfiguration.decode(data(minimum)))
        text["num_attention_heads"] = 0
        text["head_dim"] = nil
        minimum["text_config"] = text
        XCTAssertThrowsError(try BonsaiNativeConfiguration.decode(data(minimum)))
    }

    func testBuild293ConfigurationRejectsUnsafeEffectiveRotaryDimensions() throws {
        for factor in [Double(1e20), -1, 0, 0.001, 1.5, 0.2578125] {
            for nested in [false, true] {
                var object = configurationObject
                var text = try XCTUnwrap(object["text_config"] as? [String: Any])
                text["partial_rotary_factor"] = nested ? 0.25 : factor
                if nested { text["rope_parameters"] = ["partial_rotary_factor": factor] }
                object["text_config"] = text
                XCTAssertThrowsError(try BonsaiNativeConfiguration.decode(data(object)), "factor \(factor), nested \(nested)")
            }
        }
        for factor in [0.25, 0.3, 0.5, 1] {
            var object = configurationObject
            var text = try XCTUnwrap(object["text_config"] as? [String: Any])
            text["partial_rotary_factor"] = factor
            object["text_config"] = text
            XCTAssertNoThrow(try BonsaiNativeConfiguration.decode(data(object)))
        }
    }

    func testPackedModuleAcceptsOnlyValidatedBlockSizesAndPaths() throws {
        for block in [0, 512, 1024, 2048, 4096] {
            XCTAssertNoThrow(try BonsaiPackedModule(path: "lm_head", block: block,
                embedding: false, dtype: "float16").validate())
        }
        for block in [-1, 4, 128, 768, 8192] {
            XCTAssertThrowsError(try BonsaiPackedModule(path: "lm_head", block: block,
                embedding: false, dtype: "float16").validate())
        }
        for path in ["", "model..lm_head", "../lm_head", "/lm_head", "model.layers.-1.mlp"] {
            XCTAssertThrowsError(try BonsaiPackedModule(path: path, block: 1024,
                embedding: false, dtype: "float16").validate())
        }
        XCTAssertThrowsError(try BonsaiPackedModule(path: "lm_head", block: 1024,
            embedding: true, dtype: "float16").validate())
        XCTAssertThrowsError(try BonsaiPackedModule(path: "model.embed_tokens", block: 1024,
            embedding: false, dtype: "float16").validate())
        XCTAssertThrowsError(try BonsaiPackedModule(path: "lm_head", block: 1024,
            embedding: false, dtype: "bfloat16").validate())
    }

    func testSignVectorsMustExistMatchTheWidthAndContainOnlyPlusOrMinusOne() throws {
        XCTAssertNoThrow(try BonsaiHadamard.validateSigns([1, -1, 1, -1], width: 4, block: 4))
        XCTAssertThrowsError(try BonsaiHadamard.validateSigns(nil, width: 4, block: 4))
        XCTAssertThrowsError(try BonsaiHadamard.validateSigns([1, -1], width: 4, block: 4))
        for invalid in [Float(0), 0.5, -2, .nan, .infinity] {
            XCTAssertThrowsError(try BonsaiHadamard.validateSigns([1, -1, invalid, -1], width: 4, block: 4))
        }
        for block in [0, -1, 3, 8192] {
            XCTAssertThrowsError(try BonsaiHadamard.validateSigns([1, -1, 1, -1], width: 4, block: block))
        }
        XCTAssertThrowsError(try BonsaiHadamard.validateSigns([], width: 0, block: 4))
        XCTAssertThrowsError(try BonsaiHadamard.validateSigns([1, 1, 1, 1, 1, 1], width: 6, block: 4))
    }

    func testProjectionAndEmbeddingUseOppositeRotationOrderOnEachBlock() {
        Device.withDefaultDevice(.cpu) {
            let input = MLXArray([Float(1), 2, 3, 4, 1, 2, 3, 4]).reshaped(1, 1, 8).asType(.float16)
            let signs = MLXArray([Float(1), -1, 1, -1, -1, 1, -1, 1])
            let projection = BonsaiHadamard.rotate(input, signs: signs, block: 4, embedding: false)
            let embedding = BonsaiHadamard.rotate(input, signs: signs, block: 4, embedding: true)
            XCTAssertEqual(projection.shape, input.shape)
            XCTAssertEqual(embedding.shape, input.shape)
            XCTAssertEqual(projection.dtype, .float16)
            XCTAssertEqual(embedding.dtype, .float16)
            // H4 is divided by two: the first signed block [1,-2,3,-4]
            // becomes [-1,5,0,-2], while H4([1,2,3,4]) is [5,-1,-2,0].
            XCTAssertEqual(projection.asType(.float32).asArray(Float.self), [-1, 5, 0, -2, 1, -5, 0, 2])
            XCTAssertEqual(embedding.asType(.float32).asArray(Float.self), [5, 1, -2, 0, -5, -1, 2, 0])
            let restored = BonsaiHadamard.rotate(projection, signs: signs, block: 4, embedding: true)
            XCTAssertEqual(restored.asType(.float32).asArray(Float.self), input.asType(.float32).asArray(Float.self))
        }
    }

    func testHadamardManifestMustExactlyDescribeTheRotatedModules() throws {
        let configuration = try BonsaiNativeConfiguration.decode(data(configurationObject))
        XCTAssertNoThrow(try configuration.validateHadamard(data(hadamardObject)))
        let invalidFields: [(String, Any)] = [
            ("prism.hadamard.block_size", 512),
            ("prism.hadamard.sign_mode", "implicit"),
            ("prism.hadamard.gdn_v_grouped", false),
            ("prism.hadamard.weight_names", [String]()),
            ("prism.hadamard.weight_names", ["language_model.lm_head.weight", "language_model.lm_head.weight"]),
            ("prism.hadamard.inverse_weight_names", ["language_model.lm_head.weight"]),
        ]
        for (key, value) in invalidFields {
            var object = hadamardObject
            object[key] = value
            XCTAssertThrowsError(try configuration.validateHadamard(data(object)), key)
        }
    }

    func testTextProcessorRefusesImagesBeforeTokenization() {
        let processor = BonsaiTextInputProcessor(tokenizer: BonsaiRefusalTokenizer())
        let image = UserInput.Image.url(URL(fileURLWithPath: "/unopened-bonsai-image.png"))
        XCTAssertThrowsError(try processor.prepare(input: UserInput(prompt: "Describe this image", images: [image]))) { error in
            guard case ComposerSubmissionError.unsupportedAttachments = error else {
                return XCTFail("Expected the translated attachment refusal, received \(error)")
            }
            XCTAssertEqual(error.localizedDescription,
                String(localized: "The selected model cannot read these image or video attachments. Choose a compatible model or remove them. Your draft is saved."))
        }
    }
}

private struct BonsaiRefusalTokenizer: MLXLMCommon.Tokenizer {
    var bosToken: String? { unexpected(nil) }
    var eosToken: String? { unexpected(nil) }
    var unknownToken: String? { unexpected(nil) }
    func encode(text: String, addSpecialTokens: Bool) -> [Int] { unexpected([]) }
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { unexpected("") }
    func convertTokenToId(_ token: String) -> Int? { unexpected(nil) }
    func convertIdToToken(_ id: Int) -> String? { unexpected(nil) }
    func applyChatTemplate(messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
                           additionalContext: [String: any Sendable]?) throws -> [Int] {
        unexpected([])
    }

    private func unexpected<T>(_ result: T) -> T {
        XCTFail("Images must be refused before accessing the tokenizer")
        return result
    }
}
