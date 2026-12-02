// Copyright © 2026 Apple Inc.
//
// Equivalence tests for Qwen3.5 windowed prefill and warm (cached-prefix)
// continuation, on a tiny random-weight model so they run in CI without
// downloads. The invariant under test: however a prompt reaches the KV cache
// — one shot, windowed chunks, or split across a warm continuation — the
// next-token logits must match, because M-RoPE positions must be anchored at
// the cache offset (plus the carried rope delta), never restarted at zero.

import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXVLM
import XCTest

final class Qwen35ContinuationTests: XCTestCase {

    // MARK: - Tiny model

    private func makeTinyModel() throws -> Qwen35 {
        let json = """
            {
                "model_type": "qwen3_5_vl",
                "image_token_id": 500,
                "video_token_id": 501,
                "vision_start_token_id": 502,
                "vision_end_token_id": 503,
                "vocab_size": 512,
                "text_config": {
                    "model_type": "qwen3_5",
                    "hidden_size": 64,
                    "num_hidden_layers": 4,
                    "intermediate_size": 128,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "head_dim": 32,
                    "vocab_size": 512,
                    "full_attention_interval": 2,
                    "linear_num_value_heads": 4,
                    "linear_num_key_heads": 2,
                    "linear_key_head_dim": 32,
                    "linear_value_head_dim": 32,
                    "linear_conv_kernel_dim": 4,
                    "max_position_embeddings": 4096,
                    "rope_parameters": {
                        "type": "default",
                        "mrope_section": [8, 4, 4],
                        "rope_theta": 100000.0,
                        "partial_rotary_factor": 1.0
                    }
                },
                "vision_config": {
                    "model_type": "qwen3_vl",
                    "depth": 2,
                    "hidden_size": 32,
                    "intermediate_size": 64,
                    "out_hidden_size": 64,
                    "num_heads": 2,
                    "patch_size": 16,
                    "spatial_merge_size": 2,
                    "temporal_patch_size": 2,
                    "num_position_embeddings": 64
                }
            }
            """
        let config = try JSONDecoder().decode(
            Qwen35Configuration.self, from: Data(json.utf8))
        return Qwen35(config)
    }

    private func makeTinyQwen3VL() throws -> Qwen3VL {
        let json = """
            {
                "model_type": "qwen3_vl",
                "image_token_id": 500,
                "video_token_id": 501,
                "vision_start_token_id": 502,
                "vision_end_token_id": 503,
                "vocab_size": 512,
                "text_config": {
                    "model_type": "qwen3_vl",
                    "hidden_size": 64,
                    "num_hidden_layers": 4,
                    "intermediate_size": 128,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "head_dim": 16,
                    "vocab_size": 512,
                    "max_position_embeddings": 4096,
                    "rms_norm_eps": 1e-6,
                    "rope_theta": 100000.0,
                    "rope_scaling": {
                        "type": "default",
                        "mrope_section": [4, 2, 2]
                    }
                },
                "vision_config": {
                    "model_type": "qwen3_vl",
                    "depth": 2,
                    "hidden_size": 32,
                    "intermediate_size": 64,
                    "out_hidden_size": 64,
                    "num_heads": 2,
                    "patch_size": 16,
                    "spatial_merge_size": 2,
                    "temporal_patch_size": 2,
                    "num_position_embeddings": 64,
                    "deepstack_visual_indexes": [0, 1]
                }
            }
            """
        let config = try JSONDecoder().decode(
            Qwen3VLConfiguration.self, from: Data(json.utf8))
        return Qwen3VL(config)
    }

    /// Deterministic pseudo-random plain-text tokens, away from the special
    /// ids (500...503).
    private func textTokens(_ count: Int, seed: Int32 = 0) -> MLXArray {
        var values: [Int32] = []
        for i in 0 ..< count {
            let value: Int = (i * 13 + 7 + Int(seed)) % 480
            values.append(Int32(value))
        }
        let array = MLXArray(values)
        return array.expandedDimensions(axis: 0)
    }

    private func lastLogits(_ result: PrepareResult) throws -> (MLXArray, LMOutput.State?) {
        let output: LMOutput?
        if case .logits(let value) = result { output = value }
        else { output = nil }
        let out = try XCTUnwrap(output, "Expected .logits from prepare")
        return (out.logits[0..., -1, 0...], out.state)
    }

    private func maxAbsDiff(_ a: MLXArray, _ b: MLXArray) -> Float {
        abs(a - b).max().item(Float.self)
    }

    // MARK: - Tests

    /// A warm continuation (prefix already in the cache, remainder prefilled
    /// on top — the ChatSession cross-turn / tool-restart flow) must produce
    /// the same next-token logits as one cold prefill of the concatenation.
    /// The decode path (token-by-token with state threaded) is the
    /// offset-correct control that bounds the numerical noise floor.
    func testWarmTextContinuationMatchesFullPrefill() throws {
        MLXRandom.seed(7)
        let model = try makeTinyModel()
        let t1 = textTokens(40)
        let t2 = textTokens(8, seed: 3)
        let full = concatenated([t1, t2], axis: 1)

        // Reference: one cold prefill of the whole sequence.
        let cacheF = model.newCache(parameters: nil)
        let (logitsF, _) = try lastLogits(
            model.prepare(
                LMInput(text: .init(tokens: full)), cache: cacheF, state: nil, windowSize: nil))

        // Control: decode path, token by token, state threaded. Correct by
        // construction; its divergence from F is the numerical noise floor.
        let cacheD = model.newCache(parameters: nil)
        let (_, s0) = try lastLogits(
            model.prepare(
                LMInput(text: .init(tokens: t1)), cache: cacheD, state: nil, windowSize: nil))
        var state = s0
        var logitsD = MLXArray(0)
        for j in 0 ..< t2.dim(1) {
            let out = model(
                LMInput.Text(tokens: t2[0..., j ..< (j + 1)]), cache: cacheD, state: state)
            state = out.state
            logitsD = out.logits[0..., -1, 0...]
        }
        let noiseFloor = maxAbsDiff(logitsD, logitsF)

        // Warm continuation via prepare, no carried state — the direct
        // TokenIterator flow. The anchored windowed path must place the new
        // tokens at the cache offset, not back at zero.
        let cacheW = model.newCache(parameters: nil)
        _ = try lastLogits(
            model.prepare(
                LMInput(text: .init(tokens: t1)), cache: cacheW, state: nil, windowSize: nil))
        let (logitsW, _) = try lastLogits(
            model.prepare(
                LMInput(text: .init(tokens: t2)), cache: cacheW, state: nil, windowSize: nil))

        let drift = maxAbsDiff(logitsW, logitsF)
        XCTAssertLessThanOrEqual(
            drift, max(noiseFloor * 10, 1e-3),
            "warm continuation diverged from full prefill (noise floor \(noiseFloor))")
    }

    /// With an image in turn 1, the rope delta the image accumulated must be
    /// carried into turn 2's prefill (the ChatSession cross-turn state
    /// threading): two-turn with threaded state ≡ one-shot full prefill.
    func testWarmImageContinuationMatchesFullPrefill() throws {
        MLXRandom.seed(5)
        let model = try makeTinyModel()

        // One image: grid THW (1, 4, 4), merge 2 → 4 merged tokens in text.
        // pixels: [t*h*w, channels * temporalPatch * patch * patch].
        let pixels = MLXRandom.normal([16, 3 * 2 * 16 * 16])
        let image = LMInput.ProcessedImage(pixels: pixels, frames: [THW(1, 4, 4)])

        let visionStart = MLXArray([Int32(502)]).expandedDimensions(axis: 0)
        let imageRun = MLXArray([Int32](repeating: 500, count: 4)).expandedDimensions(axis: 0)
        let t1 = concatenated(
            [textTokens(10), visionStart, imageRun, textTokens(8, seed: 5)], axis: 1)
        let t2 = textTokens(8, seed: 9)
        let full = concatenated([t1, t2], axis: 1)

        // Reference: one cold prefill of the whole image-bearing sequence.
        let cacheF = model.newCache(parameters: nil)
        let (logitsF, _) = try lastLogits(
            model.prepare(
                LMInput(text: .init(tokens: full), image: image), cache: cacheF, state: nil,
                windowSize: nil))

        // Two turns with the prefill state threaded, as ChatSession does.
        let cacheW = model.newCache(parameters: nil)
        let (_, s1) = try lastLogits(
            model.prepare(
                LMInput(text: .init(tokens: t1), image: image), cache: cacheW, state: nil,
                windowSize: nil))
        let (logitsW, _) = try lastLogits(
            model.prepare(
                LMInput(text: .init(tokens: t2)), cache: cacheW, state: s1, windowSize: nil))

        XCTAssertLessThanOrEqual(
            maxAbsDiff(logitsW, logitsF), 1e-3,
            "state-threaded warm continuation diverged from full prefill")
    }

    /// The full three-turn round trip: a warm continuation whose remainder
    /// itself contains a new image must compute that image's positions from
    /// the anchor AND hand back a resume state that positions the following
    /// turn correctly — turn 3 reads back the delta turn 2 produced.
    func testImageMidContinuationResumeState() throws {
        MLXRandom.seed(3)
        let model = try makeTinyModel()

        let pixels = MLXRandom.normal([16, 3 * 2 * 16 * 16])
        let image = LMInput.ProcessedImage(pixels: pixels, frames: [THW(1, 4, 4)])
        let visionStart = MLXArray([Int32(502)]).expandedDimensions(axis: 0)
        let imageRun = MLXArray([Int32](repeating: 500, count: 4)).expandedDimensions(axis: 0)

        let t1 = textTokens(12)
        let t2 = concatenated(
            [textTokens(4, seed: 2), visionStart, imageRun, textTokens(6, seed: 4)], axis: 1)
        let t3 = textTokens(8, seed: 6)
        let full = concatenated([t1, t2, t3], axis: 1)

        // Reference: everything cold in one shot.
        let cacheF = model.newCache(parameters: nil)
        let (logitsF, _) = try lastLogits(
            model.prepare(
                LMInput(text: .init(tokens: full), image: image), cache: cacheF, state: nil,
                windowSize: nil))

        // Three turns, state threaded turn-to-turn: text, then image, then text.
        let cacheW = model.newCache(parameters: nil)
        let (_, s1) = try lastLogits(
            model.prepare(
                LMInput(text: .init(tokens: t1)), cache: cacheW, state: nil, windowSize: nil))
        let (_, s2) = try lastLogits(
            model.prepare(
                LMInput(text: .init(tokens: t2), image: image), cache: cacheW, state: s1,
                windowSize: nil))
        let (logitsW, _) = try lastLogits(
            model.prepare(
                LMInput(text: .init(tokens: t3)), cache: cacheW, state: s2, windowSize: nil))

        XCTAssertLessThanOrEqual(
            maxAbsDiff(logitsW, logitsF), 1e-3,
            "post-image resume state positioned the following turn wrong")
    }

    func testQwen3VLTwoImagesAfterRestoringPositionState() throws {
        MLXRandom.seed(19)
        try assertTwoImagesAfterCheckpoint(makeTinyQwen3VL(), ropeKey: "qwen35vl.ropeDeltas")
    }

    func testQwen35TwoImagesAfterRestoringPositionState() throws {
        MLXRandom.seed(19)
        try assertTwoImagesAfterCheckpoint(makeTinyModel(), ropeKey: "qwen35.ropeDeltas")
    }

    private func assertTwoImagesAfterCheckpoint(_ model: any LanguageModel, ropeKey: String) throws {
        let rope = LMOutput.Key<MLXArray>(ropeKey)
        let first = LMInput.ProcessedImage(pixels: MLXRandom.normal([16, 1536]), frames: [THW(1, 4, 4)])
        let second = LMInput.ProcessedImage(pixels: MLXRandom.normal([24, 1536]), frames: [THW(1, 4, 6)])
        let combined = LMInput.ProcessedImage(
            pixels: concatenated([first.pixels, second.pixels]), frames: [THW(1, 4, 4), THW(1, 4, 6)])
        func block(_ length: Int) -> MLXArray {
            MLXArray([Int32(502)] + Array(repeating: 500, count: length) + [503]).expandedDimensions(axis: 0)
        }
        let a = concatenated([textTokens(9), block(4), textTokens(3, seed: 44)], axis: 1)
        let middle = textTokens(7, seed: 23)
        let b = concatenated([textTokens(3, seed: 71), block(6), textTokens(4, seed: 34)], axis: 1)
        let tail = textTokens(6, seed: 81)
        let full = concatenated([a, middle, b, tail], axis: 1)
        let coldCache = model.newCache(parameters: nil)
        let (expected, coldState) = try lastLogits(model.prepare(
            LMInput(text: .init(tokens: full), image: combined),
            cache: coldCache, state: nil, windowSize: nil))
        XCTAssertEqual(coldState?[rope]?.item(Int.self), -5)

        let live = model.newCache(parameters: nil)
        let (_, stateA) = try lastLogits(model.prepare(LMInput(text: .init(tokens: a), image: first),
            cache: live, state: nil, windowSize: 8))
        let restoredState = try XCTUnwrap(stateA?.speculativeSnapshot())
        XCTAssertEqual(restoredState[rope]?.item(Int.self), -2)
        eval(live)
        let restoredCache = live.map { $0.copy() }
        // Decode a provisional tail before restoring the exact checkpoint.
        eval(model(.init(tokens: textTokens(2)), cache: live, state: stateA).logits)
        let (_, stateText) = try lastLogits(model.prepare(LMInput(tokens: middle),
            cache: restoredCache, state: restoredState, windowSize: 8))
        XCTAssertEqual(stateText?[rope]?.item(Int.self), -2)
        let (_, stateB) = try lastLogits(model.prepare(LMInput(text: .init(tokens: b), image: second),
            cache: restoredCache, state: stateText, windowSize: 8))
        let secondCheckpoint = try XCTUnwrap(stateB?.speculativeSnapshot())
        XCTAssertEqual(secondCheckpoint[rope]?.item(Int.self), -5)
        let (actual, _) = try lastLogits(model.prepare(LMInput(tokens: tail),
            cache: restoredCache, state: secondCheckpoint, windowSize: 8))
        XCTAssertLessThanOrEqual(maxAbsDiff(expected, actual), 2e-3)
        XCTAssertEqual(argMax(expected, axis: -1).item(Int.self), argMax(actual, axis: -1).item(Int.self))
    }

    /// Windowed (chunked) prefill must produce the same first-token logits as
    /// the single-shot forward — on plain text and on an image-bearing prompt
    /// whose image straddles a window boundary.
    func testWindowedPrefillMatchesSingleShot() throws {
        MLXRandom.seed(11)
        let model = try makeTinyModel()
        let prompt = textTokens(40)

        let cacheS = model.newCache(parameters: nil)
        let (logitsS, _) = try lastLogits(
            model.prepare(
                LMInput(text: .init(tokens: prompt)), cache: cacheS, state: nil, windowSize: nil))

        let cacheC = model.newCache(parameters: nil)
        let (logitsC, _) = try lastLogits(
            model.prepare(
                LMInput(text: .init(tokens: prompt)), cache: cacheC, state: nil, windowSize: 8))

        XCTAssertLessThanOrEqual(
            maxAbsDiff(logitsC, logitsS), 1e-3,
            "windowed prefill diverged from single-shot")
    }

    func testWindowedImagePrefillMatchesSingleShot() throws {
        MLXRandom.seed(13)
        let model = try makeTinyModel()

        let pixels = MLXRandom.normal([16, 3 * 2 * 16 * 16])
        let image = LMInput.ProcessedImage(pixels: pixels, frames: [THW(1, 4, 4)])
        let visionStart = MLXArray([Int32(502)]).expandedDimensions(axis: 0)
        let imageRun = MLXArray([Int32](repeating: 500, count: 4)).expandedDimensions(axis: 0)
        // Image tokens sit at positions 10...14 — straddling the 8-token
        // window boundary, the hard case for chunked slicing.
        let prompt = concatenated(
            [textTokens(10), visionStart, imageRun, textTokens(12, seed: 7)], axis: 1)

        let cacheS = model.newCache(parameters: nil)
        let (logitsS, _) = try lastLogits(
            model.prepare(
                LMInput(text: .init(tokens: prompt), image: image), cache: cacheS, state: nil,
                windowSize: nil))

        let cacheC = model.newCache(parameters: nil)
        let (logitsC, _) = try lastLogits(
            model.prepare(
                LMInput(text: .init(tokens: prompt), image: image), cache: cacheC, state: nil,
                windowSize: 8))

        XCTAssertLessThanOrEqual(
            maxAbsDiff(logitsC, logitsS), 1e-3,
            "windowed image prefill diverged from single-shot")
    }
}


extension Qwen35ContinuationTests {
    func testN11QuantizedVLMProjectionPreservesWarmCacheAndMTPRows() throws {
        let model = try makeTinyModel()
        quantize(model: model, groupSize: 32, bits: 4)
        model.apply { $0.dtype == .float32 ? $0.asType(.float16) : $0 }
        eval(model)
        let fullCache = model.newCache(parameters: nil)
        let reducedCache = model.newCache(parameters: nil)
        for count in [129, 97, 1] {
            let input = LMInput.Text(tokens: textTokens(count))
            let full = model(input, cache: fullCache, state: nil)
            let reduced = model.nextTokenLogits(input, cache: reducedCache, state: nil)
            XCTAssertTrue(allClose(full.logits[0..., -1, 0...], reduced.logits[0..., -1, 0...], rtol: 0, atol: 0).item(Bool.self))
            if count > 96 { XCTAssertLessThan(reduced.logits.dim(1), count) }
            for (a, b) in zip(fullCache, reducedCache) {
                XCTAssertEqual(a.offset, b.offset)
                for (x, y) in zip(a.state, b.state) {
                    XCTAssertTrue(allClose(x, y, rtol: 0, atol: 0).item(Bool.self))
                }
            }
        }
        var state = LMOutput.State()
        state[mtpEmitFlagKey] = true
        let input = LMInput.Text(tokens: textTokens(129))
        let full = model(input, cache: model.newCache(parameters: nil), state: state)
        let reduced = model.nextTokenLogits(input, cache: model.newCache(parameters: nil), state: state)
        XCTAssertEqual(reduced.logits.shape, full.logits.shape)
        XCTAssertEqual(reduced.logits.dim(1), 129)
        XCTAssertTrue(allClose(full.logits, reduced.logits, rtol: 0, atol: 0).item(Bool.self))
        let hidden = try XCTUnwrap(reduced.state?[mtpLastHiddenStatesKey])
        XCTAssertEqual(hidden.dim(1), 129)
        XCTAssertTrue(allClose(hidden, try XCTUnwrap(full.state?[mtpLastHiddenStatesKey]), rtol: 0, atol: 0).item(Bool.self))
    }

    func testN11QuantizedImagePrefillPreservesFinalLogits() throws {
        let model = try makeTinyModel()
        quantize(model: model, groupSize: 32, bits: 4)
        model.apply { $0.dtype == .float32 ? $0.asType(.float16) : $0 }
        eval(model)
        let pixels = MLXRandom.normal([16, 3 * 2 * 16 * 16]).asType(.float16)
        let image = LMInput.ProcessedImage(pixels: pixels, frames: [THW(1, 4, 4)])
        let tokens = concatenated([textTokens(10), MLXArray([Int32(502)]).reshaped(1, 1),
            MLXArray([Int32](repeating: 500, count: 4)).reshaped(1, 4), textTokens(113)], axis: 1)
        let input = LMInput(text: .init(tokens: tokens), image: image)
        var emit = LMOutput.State()
        emit[mtpEmitFlagKey] = true
        guard case .logits(let full) = try model.prepare(input, cache: model.newCache(parameters: nil), state: emit, windowSize: 512),
              case .logits(let reduced) = try model.prepare(input, cache: model.newCache(parameters: nil), state: nil, windowSize: 512)
        else { return XCTFail("Expected prepared image logits") }
        XCTAssertEqual(full.logits.dim(1), 128)
        XCTAssertLessThan(reduced.logits.dim(1), 128)
        XCTAssertTrue(allClose(full.logits[0..., -1, 0...], reduced.logits[0..., -1, 0...], rtol: 0, atol: 0).item(Bool.self))
    }
}
