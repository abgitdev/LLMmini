import Foundation
import MLX
import XCTest

@testable import MLXLMCommon

final class N11UpstreamTests: XCTestCase {
    func testPinnedPrefixSurvivesMultiTokenMasksAndCacheListOverloads() {
        let cache = RotatingKVCache(maxSize: 6, keep: 2, step: 2)
        for i in 0..<10 {
            let x = MLXArray([Float(i)]).reshaped(1, 1, 1, 1)
            let (k, v) = cache.update(keys: x, values: x)
            eval(k, v)
        }
        guard case .array(let mask) = cache.makeMask(n: 3, windowSize: nil, returnArray: true) else {
            return XCTFail("Expected explicit retained-window mask")
        }
        XCTAssertEqual(mask.shape, [3, 8])
        XCTAssertEqual(mask.asArray(Bool.self), [
            true, true, true, true, true, true, false, false,
            true, true, false, true, true, true, true, false,
            true, true, false, false, true, true, true, true,
        ])
        let h = MLXArray.zeros([1, 3, 4])
        let arrayMask: MLXArray? = createAttentionMask(h: h, cache: [cache])
        XCTAssertEqual(arrayMask?.shape, mask.shape)
        XCTAssertEqual(arrayMask?.asArray(Bool.self), mask.asArray(Bool.self))
        guard case .array(let other) = createAttentionMask(h: h, cache: [cache], returnArray: true) else {
            return XCTFail("Expected explicit cache-list mask")
        }
        XCTAssertEqual(other.asArray(Bool.self), mask.asArray(Bool.self))
        guard case .array(let narrow) = cache.makeMask(n: 3, windowSize: 3, returnArray: true) else {
            return XCTFail("Expected narrower window mask")
        }
        XCTAssertFalse(narrow.asArray(Bool.self)[0])
    }

    func testQuantizedPrefillMatchesDequantizedFusedReference() {
        withRandomState(MLXRandom.RandomState(seed: 11)) {
            let q = MLXRandom.normal([1, 4, 64, 64]).asType(.float16)
            let k = MLXRandom.normal([1, 2, 64, 64]).asType(.float16)
            let v = MLXRandom.normal([1, 2, 64, 64]).asType(.float16)
            let referenceCache = QuantizedKVCache(groupSize: 32, bits: 4)
            let (qk, qv) = referenceCache.updateQuantized(keys: k, values: v)
            let dk = dequantized(qk.0, scales: qk.1, biases: qk.2, groupSize: 32, bits: 4, dtype: q.dtype)
            let dv = dequantized(qv.0, scales: qv.1, biases: qv.2, groupSize: 32, bits: 4, dtype: q.dtype)
            let expected = MLXFast.scaledDotProductAttention(queries: q, keys: dk, values: dv, scale: 0.125, mask: .causal)
            let cache = QuantizedKVCache(groupSize: 32, bits: 4)
            let actual = attentionWithCacheUpdate(queries: q, keys: k, values: v, cache: cache, scale: 0.125, mask: .causal)
            XCTAssertTrue(usesDequantizedPrefillAttention(queries: q, valueHeadDim: 64))
            XCTAssertFalse(usesDequantizedPrefillAttention(queries: q, valueHeadDim: 32))
            XCTAssertFalse(usesDequantizedPrefillAttention(queries: q[0..., 0..., ..<1, 0...], valueHeadDim: 64))
            XCTAssertTrue(allClose(actual, expected, rtol: 0, atol: 0).item(Bool.self))
            XCTAssertEqual(cache.offset, 64)
        }
    }

    func testFastGatedDeltaPreservesFloat32DecayAndState() {
        for dtype: DType in [.float32, .bfloat16] {
            withRandomState(MLXRandom.RandomState(seed: 12)) {
                let q = (MLXRandom.normal([1, 4, 16, 128]) * 0.01).asType(dtype)
                let k = (MLXRandom.normal([1, 4, 16, 128]) * 0.01).asType(dtype)
                let v = MLXRandom.normal([1, 4, 16, 128]).asType(dtype)
                let a = MLXArray.full([1, 4, 16], values: MLXArray(-7)).asType(dtype)
                let b = MLXArray.zeros([1, 4, 16], dtype: dtype)
                let aLog = MLXArray.zeros([16], dtype: dtype)
                let bias = MLXArray.zeros([16], dtype: dtype)
                let initial = MLXArray.ones([1, 16, 128, 128], dtype: .float32)
                let (actual, state) = gatedDeltaUpdate(q: q, k: k, v: v, a: a, b: b, aLog: aLog, dtBias: bias, state: initial)
                let (expected, expectedState) = gatedDeltaOps(q: q, k: k, v: v,
                    g: computeGatedDeltaG(aLog, a, bias), beta: sigmoid(b).asType(.float32), state: initial)
                XCTAssertEqual(state.dtype, .float32)
                XCTAssertEqual(actual.dtype, dtype)
                XCTAssertTrue(allClose(actual, expected, rtol: 0.02, atol: 0.002).item(Bool.self))
                XCTAssertTrue(allClose(state, expectedState, rtol: 0.002, atol: 0.002).item(Bool.self))
                XCTAssertLessThan(state.mean().item(Float.self), 0.999)
            }
        }
    }
}
