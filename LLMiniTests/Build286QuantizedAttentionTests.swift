import Foundation
import MLX
import MLXLMCommon
import MLXNN
import XCTest

/// Tiny, deterministic tensors exercise the same public attention entry point
/// used by the loaded models without loading any owner model or downloading data.
final class Build286QuantizedAttentionTests: XCTestCase {
    private typealias Quantized = (MLXArray, MLXArray, MLXArray?)

    private func fixture(
        dtype: DType = .float32, batch: Int = 1, queryHeads: Int = 4,
        kvHeads: Int = 2, queryLength: Int = 2, keyLength: Int = 5,
        valueDimension: Int = 32
    ) -> (MLXArray, Quantized, Quantized, MLXArray, MLXArray) {
        // Zero queries make every allowed key equiprobable. An accidental
        // non-negative masked score therefore causes a large, visible error.
        let queries = MLXArray.zeros([batch, queryHeads, queryLength, 32], dtype: dtype)
        let keys = MLXArray.ones([batch, kvHeads, keyLength, 32], dtype: dtype)
        let count = batch * kvHeads * keyLength * valueDimension
        let values = (MLXArray(0 ..< count).asType(dtype) / Float(count))
            .reshaped([batch, kvHeads, keyLength, valueDimension])
        let k = quantized(keys, groupSize: 32, bits: 8)
        let v = quantized(values, groupSize: 32, bits: 8)
        let restoredKeys = dequantized(k.0, scales: k.1, biases: k.2, groupSize: 32, bits: 8)
        let restoredValues = dequantized(v.0, scales: v.1, biases: v.2, groupSize: 32, bits: 8)
        return (queries, k, v, restoredKeys, restoredValues)
    }

    private func assertAttention(
        _ fixture: (MLXArray, Quantized, Quantized, MLXArray, MLXArray),
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        referenceMask: MLXFast.ScaledDotProductAttentionMaskMode? = nil,
        file: StaticString = #filePath, line: UInt = #line
    ) {
        let (queries, keys, values, restoredKeys, restoredValues) = fixture
        let actual = quantizedScaledDotProductAttention(
            queries: queries, quantizedKeys: keys, quantizedValues: values,
            scale: 0.25, mask: mask, groupSize: 32, bits: 8)
        let expected = MLXFast.scaledDotProductAttention(
            queries: queries, keys: restoredKeys, values: restoredValues,
            scale: 0.25, mask: referenceMask ?? mask)
        eval(actual, expected)
        XCTAssertEqual(actual.shape, expected.shape, file: file, line: line)
        XCTAssertEqual(actual.dtype, queries.dtype, file: file, line: line)
        let maxError = abs(actual.asType(.float32) - expected.asType(.float32)).max().item(Float.self)
        XCTAssertLessThan(maxError, 0.02, file: file, line: line)
    }

    func testCausalSuffixUsesExistingPrefixAndMasksFutureKeysInEveryFloatingDType() {
        for dtype in [DType.float32, .float16, .bfloat16] {
            assertAttention(fixture(dtype: dtype), mask: .causal)
        }
    }

    func testBooleanBatchMaskBroadcastsAcrossGroupedQueryHeads() {
        let mask = MLXArray([
            true, true, true, false, false,
            true, true, true, true, false,
            false, false, true, true, true,
            false, true, true, true, true,
        ]).reshaped([2, 1, 2, 5])
        assertAttention(fixture(batch: 2), mask: .array(mask))
        assertAttention(fixture(batch: 2), mask: .arrays([mask]))
    }

    func testBooleanPerQueryHeadMaskRetainsHeadIdentityInGQA() {
        let mask = MLXArray((0 ..< 40).map { index in
            let head = index / 10
            let key = index % 5
            return key <= head + 1
        }).reshaped([1, 4, 2, 5])
        assertAttention(fixture(), mask: .array(mask))
        assertAttention(
            fixture(), mask: .array(mask.reshaped([4, 2, 5])),
            referenceMask: .array(mask))
    }

    func testAdditiveMaskHasTheSameBatchAndHeadBroadcastingAsBooleanMask() {
        let allowed = MLXArray((0 ..< 80).map { index in
            let batch = index / 40
            let head = (index / 10) % 4
            return index % 5 <= head + batch
        }).reshaped([2, 4, 2, 5])
        let additive = MLX.where(allowed, MLXArray(Float(0)), MLXArray(Float(-10_000)))
        assertAttention(fixture(batch: 2), mask: .array(additive))
        assertAttention(fixture(batch: 2), mask: .arrays([additive]))
    }

    func testUnmaskedAttentionSupportsDistinctValueHeadDimension() {
        assertAttention(fixture(valueDimension: 64), mask: .none)
        assertAttention(fixture(queryHeads: 2, kvHeads: 2), mask: .causal)
    }

    func testRecoveryConvertsNestedPlainAttentionAndPreservesRecurrentAndRotatingState() throws {
        let ordinary = KVCacheSimple()
        let keys = MLXArray.ones([1, 1, 3, 32], dtype: .float16)
        _ = ordinary.update(keys: keys, values: keys * 2)
        let recurrent = MambaCache()
        recurrent[0] = MLXArray.ones([1, 8], dtype: .float16)
        let rotating = RotatingKVCache(maxSize: 8)
        _ = rotating.update(keys: keys, values: keys)
        let chunked = ChunkedKVCache(chunkSize: 16)
        _ = chunked.update(keys: keys, values: keys)
        let nested = CacheList(ordinary, CacheList(recurrent, rotating, chunked))
        var cache: [KVCache] = [nested]
        let result = quantizeKVCacheForMemoryRecovery(cache: &cache)

        XCTAssertEqual(result.convertedLayerCount, 1)
        XCTAssertEqual(result.skippedLayerCount, 3)
        let compressed = try XCTUnwrap(nested[0] as? QuantizedKVCache)
        XCTAssertEqual(compressed.bits, 8)
        XCTAssertEqual(compressed.groupSize, 32)
        XCTAssertEqual(compressed.offset, 3)
        let rest = try XCTUnwrap(nested[1] as? CacheList)
        XCTAssertTrue((rest[0] as AnyObject) === recurrent)
        XCTAssertTrue((rest[1] as AnyObject) === rotating)
        XCTAssertTrue((rest[2] as AnyObject) === chunked)
        XCTAssertTrue(allClose(recurrent[0]!, MLXArray.ones([1, 8], dtype: .float16)).item(Bool.self))
        let tail = MLXArray.ones([1, 1, 2, 32], dtype: .float16)
        _ = compressed.updateQuantized(keys: tail, values: tail)
        XCTAssertEqual(compressed.offset, 5)
    }

    func testRecoveryNeverExpandsExistingFourBitCacheAndSkipsUnsupportedDimensions() {
        let fourBit = QuantizedKVCache(groupSize: 32, bits: 4)
        let keys = MLXArray.ones([1, 1, 3, 32], dtype: .float16)
        _ = fourBit.updateQuantized(keys: keys, values: keys)
        let unsupported = KVCacheSimple()
        let odd = MLXArray.ones([1, 1, 3, 31], dtype: .float16)
        _ = unsupported.update(keys: odd, values: odd)
        let empty = KVCacheSimple()
        var cache: [KVCache] = [fourBit, unsupported, empty]

        let result = quantizeKVCacheForMemoryRecovery(cache: &cache)

        XCTAssertEqual(result.convertedLayerCount, 0)
        XCTAssertEqual(result.alreadyQuantizedLayerCount, 1)
        XCTAssertEqual(result.skippedLayerCount, 2)
        XCTAssertTrue((cache[0] as AnyObject) === fourBit)
        XCTAssertEqual(fourBit.bits, 4)
        XCTAssertTrue((cache[1] as AnyObject) === unsupported)
        XCTAssertTrue((cache[2] as AnyObject) === empty)
    }

    func testModelCapabilityRequiresAnExplicitAttentionContract() {
        // The same cache shape is not sufficient to opt a model in. A direct
        // floating-point update implementation must remain unsupported.
        let ordinary: any LanguageModel = FloatingPointOnlyModel()
        let aware: any LanguageModel = QuantizationAwareModel()
        XCTAssertFalse(ordinary is any QuantizedKVCacheSupporting)
        XCTAssertTrue(aware is any QuantizedKVCacheSupporting)
        XCTAssertTrue(ordinary.newCache(parameters: nil)[0] is KVCacheSimple)
        XCTAssertTrue(aware.newCache(parameters: nil)[0] is KVCacheSimple)
    }

    private class FloatingPointOnlyModel: Module, LanguageModel {
        func prepare(_ input: LMInput, cache: [KVCache], state: LMOutput.State?, windowSize: Int?) throws -> PrepareResult {
            .tokens(input.text)
        }
        func newCache(parameters: GenerateParameters?) -> [KVCache] { [KVCacheSimple()] }
    }

    private final class QuantizationAwareModel: FloatingPointOnlyModel, QuantizedKVCacheSupporting {}
}
