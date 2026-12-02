// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXNN
import XCTest

@testable import MLXLLM
@testable import MLXLMCommon
@testable import MLXVLM

final class Qwen35PrefillLogitsTests: XCTestCase {
    private func configuration(tied: Bool = false, moe: Bool = false) -> Data {
        Data(
            """
            {
                "model_type": "qwen3_5", "vocab_size": 512,
                "image_token_id": 500, "video_token_id": 501,
                "vision_start_token_id": 502, "vision_end_token_id": 503,
                "text_config": {
                    "model_type": "qwen3_5_text", "hidden_size": 64,
                    "num_hidden_layers": 2, "intermediate_size": 128,
                    "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 32,
                    "vocab_size": 512, "full_attention_interval": 2,
                    "tie_word_embeddings": \(tied), "linear_num_value_heads": 2,
                    "linear_num_key_heads": 1, "linear_key_head_dim": 32,
                    "linear_value_head_dim": 32, "linear_conv_kernel_dim": 4,
                    "num_experts": \(moe ? 4 : 0), "num_experts_per_tok": 2,
                    "moe_intermediate_size": 64, "shared_expert_intermediate_size": 64,
                    "max_position_embeddings": 4096,
                    "rope_parameters": {"mrope_section": [8,4,4], "rope_theta": 100000,
                        "partial_rotary_factor": 1.0, "type": "default"}
                },
                "vision_config": {"model_type": "qwen3_vl", "depth": 1,
                    "hidden_size": 32, "intermediate_size": 64, "out_hidden_size": 64,
                    "num_heads": 2, "patch_size": 16, "spatial_merge_size": 2,
                    "temporal_patch_size": 2, "num_position_embeddings": 64}
            }
            """.utf8)
    }

    private func prepareWeights(_ model: Module, bits: Int? = 4, dtype: DType = .bfloat16) {
        if let bits { quantize(model: model, groupSize: 32, bits: bits) }
        model.apply { $0.dtype == .float32 ? $0.asType(dtype) : $0 }
        eval(model)
    }

    private func text(_ count: Int, batch: Int = 1) -> LMInput.Text {
        .init(
            tokens: MLXArray((0 ..< count * batch).map { ($0 * 13 + 7) % 480 }).reshaped(
                batch, count))
    }

    private func equal(
        _ a: MLXArray, _ b: MLXArray, file: StaticString = #filePath, line: UInt = #line
    ) {
        XCTAssertEqual(a.shape, b.shape, file: file, line: line)
        XCTAssertEqual(a.dtype, b.dtype, file: file, line: line)
        XCTAssertTrue(allClose(a, b, rtol: 0, atol: 0).item(Bool.self), file: file, line: line)
    }

    private func equalCache(
        _ a: [KVCache], _ b: [KVCache], file: StaticString = #filePath, line: UInt = #line
    ) {
        XCTAssertEqual(a.count, b.count, file: file, line: line)
        for (x, y) in zip(a, b) {
            XCTAssertEqual(x.offset, y.offset, file: file, line: line)
            XCTAssertEqual(x.state.count, y.state.count, file: file, line: line)
            for (u, v) in zip(x.state, y.state) { equal(u, v, file: file, line: line) }
        }
    }

    func testTextDenseAndMoEPreserveLogitsAndRecurrentCache() throws {
        for tied in [false, true] {
            for moe in [false, true] {
                for dtype: DType in [.float32, .float16, .bfloat16] {
                    let config = try JSONDecoder().decode(
                        MLXLLM.Qwen35Configuration.self, from: configuration(tied: tied, moe: moe))
                    let model = withRandomState(MLXRandom.RandomState(seed: 17)) {
                        Qwen35Model(config)
                    }
                    prepareWeights(model, dtype: dtype)
                    for count in [
                        1, 31, 32, 63, 64, 65, 95, 96, 97, 127, 128, 129, 255, 256, 257, 511, 512,
                        513, 1024, 1025,
                    ] {
                        try autoreleasepool {
                            let a = try model.newCache(parameters: nil)
                            let b = try model.newCache(parameters: nil)
                            let expected = model(text(count), cache: a, state: nil).logits
                            let actual = model.nextTokenLogits(text(count), cache: b, state: nil)
                                .logits
                            XCTAssertEqual(expected.dim(1), count)
                            if count >= 97 && count <= 512 {
                                XCTAssertLessThanOrEqual(actual.dim(1), 96)
                            } else if count == 513 {
                                XCTAssertEqual(actual.dim(1), count)
                            }
                            equal(actual[0..., -1, 0...], expected[0..., -1, 0...])
                            equalCache(a, b)
                        }
                    }
                }
            }
        }
    }

    func testTextWarmContinuationAndMTPState() throws {
        let model = Qwen35Model(
            try JSONDecoder().decode(MLXLLM.Qwen35Configuration.self, from: configuration()))
        prepareWeights(model, bits: 8)
        for parameters in [
            GenerateParameters(), GenerateParameters(maxKVSize: 128),
            GenerateParameters(kvBits: 4, kvGroupSize: 32, quantizedKVStart: 0),
        ] {
            let prefix = try model.newCache(parameters: parameters)
            eval(model(text(97), cache: prefix, state: nil).logits, prefix)
            let a = prefix.map { $0.copy() }
            let b = prefix.map { $0.copy() }
            for count in [129, 1, 1, 96, 1] {
                let expected = model(text(count), cache: a, state: nil).logits
                let actual = model.nextTokenLogits(text(count), cache: b, state: nil).logits
                equal(actual[0..., -1, 0...], expected[0..., -1, 0...])
                equalCache(a, b)
            }
        }
        var state = LMOutput.State()
        state[mtpEmitFlagKey] = true
        let a = try model.newCache(parameters: nil)
        let b = try model.newCache(parameters: nil)
        let expected = model(text(128), cache: a, state: state)
        let actual = model.nextTokenLogits(text(128), cache: b, state: state)
        equal(actual.logits, expected.logits)
        equal(
            try XCTUnwrap(actual.state?[mtpLastHiddenStatesKey]),
            try XCTUnwrap(expected.state?[mtpLastHiddenStatesKey]))
        equal(try XCTUnwrap(actual.state?[mtpInputTokensKey]), try XCTUnwrap(expected.state?[mtpInputTokensKey]))
        equalCache(a, b)
    }

    func testTextFallbacksKeepFullLogits() throws {
        for (bits, batch) in [(nil, 1), (Optional(2), 1), (Optional(4), 2)] {
            let model = Qwen35Model(
                try JSONDecoder().decode(MLXLLM.Qwen35Configuration.self, from: configuration()))
            prepareWeights(model, bits: bits)
            equal(
                model.nextTokenLogits(text(128, batch: batch), cache: nil, state: nil).logits,
                model(text(128, batch: batch), cache: nil, state: nil).logits)
        }
    }

}
