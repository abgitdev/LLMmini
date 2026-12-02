// Copyright © 2026 Apple Inc.
// Tiny image-prefill dtype coverage adapted from upstream mlx-swift-lm #766.

import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXVLM
import XCTest

final class QwenLegacyVLMPrecisionTests: XCTestCase {
    private func makeTinyQwen25VL() throws -> Qwen25VL {
        let json = """
            {
                "model_type": "qwen2_5_vl",
                "hidden_size": 64,
                "num_hidden_layers": 2,
                "intermediate_size": 128,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "rms_norm_eps": 1e-6,
                "vocab_size": 512,
                "max_position_embeddings": 4096,
                "rope_theta": 1000000.0,
                "rope_traditional": false,
                "tie_word_embeddings": false,
                "sliding_window": 32768,
                "use_sliding_window": false,
                "max_window_layers": 2,
                "image_token_id": 500,
                "video_token_id": 501,
                "vision_start_token_id": 502,
                "vision_end_token_id": 503,
                "vision_token_id": 504,
                "rope_scaling": {
                    "type": "mrope",
                    "mrope_section": [2, 3, 3]
                },
                "vision_config": {
                    "depth": 2,
                    "hidden_size": 32,
                    "intermediate_size": 64,
                    "out_hidden_size": 64,
                    "num_heads": 2,
                    "patch_size": 16,
                    "spatial_patch_size": 16,
                    "spatial_merge_size": 2,
                    "temporal_patch_size": 2,
                    "window_size": 64,
                    "fullatt_block_indexes": [1],
                    "tokens_per_second": 2,
                    "in_chans": 3
                }
            }
            """
        let config = try JSONDecoder().decode(
            Qwen25VLConfiguration.self, from: Data(json.utf8))
        return Qwen25VL(config)
    }

    private func makeTinyQwen2VL() throws -> Qwen2VL {
        let json = """
            {
                "model_type": "qwen2_vl",
                "hidden_size": 64,
                "num_hidden_layers": 2,
                "intermediate_size": 128,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "rms_norm_eps": 1e-6,
                "vocab_size": 512,
                "max_position_embeddings": 4096,
                "rope_theta": 1000000.0,
                "rope_traditional": false,
                "tie_word_embeddings": false,
                "image_token_id": 500,
                "video_token_id": 501,
                "rope_scaling": {
                    "type": "mrope",
                    "mrope_section": [2, 3, 3]
                },
                "vision_config": {
                    "depth": 2,
                    "embed_dim": 32,
                    "hidden_size": 64,
                    "num_heads": 2,
                    "patch_size": 16,
                    "mlp_ratio": 2.0,
                    "spatial_patch_size": 16,
                    "spatial_merge_size": 2,
                    "temporal_patch_size": 2,
                    "in_channels": 3
                }
            }
            """
        let config = try JSONDecoder().decode(
            Qwen2VLConfiguration.self, from: Data(json.utf8))
        return Qwen2VL(config)
    }

    func testQwen2VLRetainsHalfPrecisionCache() throws {
        try checkImageCacheDtype(makeTinyQwen2VL())
    }

    func testQwen25VLRetainsHalfPrecisionCache() throws {
        try checkImageCacheDtype(makeTinyQwen25VL())
    }

    private func checkImageCacheDtype(_ model: any LanguageModel) throws {
        let tokens = MLXArray([Int32(15), 16, 502, 500, 500, 500, 500, 503, 17, 18]).reshaped([1, 10])
        let image = LMInput.ProcessedImage(pixels: MLXRandom.normal([16, 1536]), frames: [THW(1, 4, 4)])
        for dtype: DType in [.float16, .bfloat16] {
            model.apply { $0.dtype.isFloatingPoint ? $0.asType(dtype) : $0 }
            let cache = model.newCache(parameters: nil)
            let prepared = try model.prepare(LMInput(text: .init(tokens: tokens), image: image),
                cache: cache, state: nil, windowSize: nil)
            guard case .logits(let first) = prepared else { return XCTFail("Expected image prefill logits") }
            eval(first.logits)
            for layer in cache { XCTAssertEqual(layer.state.map(\.dtype), [dtype, dtype]) }
            let next = model(.init(tokens: MLXArray([Int32(19)]).reshaped([1, 1])), cache: cache, state: first.state)
            eval(next.logits)
            for layer in cache { XCTAssertEqual(layer.state.map(\.dtype), [dtype, dtype]) }
        }
    }
}
