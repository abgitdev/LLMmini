// Local item11 draft. No native model allocation is performed by these tests.
import XCTest
@testable import LLMini

final class GGUFSharedMemoryCeilingTests: XCTestCase {
    func testBuild293OrdinaryAndManagedLoadsRespectTheGPUWorkingSet() throws {
        let gib: UInt64 = 1_073_741_824
        let large = GGUFContextModelShape(trainingContextTokens: 262_144, modelBytes: 18 * gib,
            layers: Array(repeating: .init(headCountKV: 4, keyLength: 256, valueLength: 256), count: 16))
        for managedCeiling: UInt64? in [nil, 12 * gib] {
            XCTAssertThrowsError(try GGUFContextSizingPolicy.select(shape: large,
                physicalMemoryBytes: 32 * gib, requestedTokens: 131_072,
                maximumKVBytes: managedCeiling, memoryPolicy: .balanced,
                gpuWorkingSetBytes: 25 * gib)) { error in
                guard case GGUFRuntimeError.contextMemoryBudgetExceeded(_, _, let available) = error else {
                    return XCTFail("Unexpected error: \(error)")
                }
                XCTAssertEqual(available, 25 * gib - 18 * gib - GGUFContextSizingPolicy.gpuComputeReserveBytes)
            }
            let automatic = try GGUFContextSizingPolicy.select(shape: large,
                physicalMemoryBytes: 32 * gib, requestedTokens: nil,
                maximumKVBytes: managedCeiling, memoryPolicy: .balanced,
                gpuWorkingSetBytes: 25 * gib)
            XCTAssertLessThanOrEqual(large.modelBytes + automatic.estimatedKVBytes
                + GGUFContextSizingPolicy.gpuComputeReserveBytes, 25 * gib)
        }
    }

    func testExplicitOvercommitRetainsManagedCeilingAndContextBounds() throws {
        let large = GGUFContextModelShape(trainingContextTokens: 32768,
            modelBytes: 31 * 1_073_741_824,
            layers: [.init(headCountKV: 8, keyLength: 128, valueLength: 128)])
        XCTAssertThrowsError(try GGUFContextSizingPolicy.select(shape: large,
            physicalMemoryBytes: 32 * 1_073_741_824, requestedTokens: 4096, memoryPolicy: .balanced))
        let allowed = try GGUFContextSizingPolicy.select(shape: large,
            physicalMemoryBytes: 32 * 1_073_741_824, requestedTokens: 4096,
            memoryPolicy: .balanced, allowMemoryOvercommit: true)
        XCTAssertEqual(allowed.selectedTokens, 4096)
        XCTAssertThrowsError(try GGUFContextSizingPolicy.select(shape: large,
            physicalMemoryBytes: 32 * 1_073_741_824, requestedTokens: 4096,
            maximumKVBytes: 0, memoryPolicy: .off, allowMemoryOvercommit: true))
    }
    private let shape = GGUFContextModelShape(trainingContextTokens: 32_768,
        modelBytes: 4 * 1_073_741_824,
        layers: [.init(headCountKV: 4, keyLength: 128, valueLength: 128)])

    func testNilCeilingPreservesExactSingleEngineResult() throws {
        let old = try GGUFContextSizingPolicy.select(shape: shape,
            physicalMemoryBytes: 32 * 1_073_741_824, requestedTokens: nil)
        let explicit = try GGUFContextSizingPolicy.select(shape: shape,
            physicalMemoryBytes: 32 * 1_073_741_824, requestedTokens: nil, maximumKVBytes: nil)
        XCTAssertEqual(old, explicit)
        XCTAssertEqual(explicit.selectedTokens, 32_768)
        XCTAssertEqual(explicit.safeKVBytes, 8 * 1_073_741_824)
    }

    func testAutomaticContextHonorsOwnShareInsteadOfWholeMachineRAM() throws {
        // This shape consumes 2,048 KV bytes per token. The other slot owns
        // the remaining process budget; exactly 4,096 tokens fit this share.
        let result = try GGUFContextSizingPolicy.select(shape: shape,
            physicalMemoryBytes: 128 * 1_073_741_824, requestedTokens: nil,
            maximumKVBytes: 4_096 * 2_048)
        XCTAssertEqual(result.selectedTokens, 4_096)
        XCTAssertEqual(result.safeKVBytes, 4_096 * 2_048)
        XCTAssertTrue(result.wasAutomaticallyReduced)
    }

    func testExplicitContextCannotSilentlyUseSiblingReservation() throws {
        XCTAssertThrowsError(try GGUFContextSizingPolicy.select(shape: shape,
            physicalMemoryBytes: 128 * 1_073_741_824, requestedTokens: 8_192,
            maximumKVBytes: 4_096 * 2_048)) { error in
            guard case GGUFRuntimeError.contextMemoryBudgetExceeded(
                let requested, let estimated, let available
            ) = error else { return XCTFail("Unexpected error: \(error)") }
            XCTAssertEqual(requested, 8_192)
            XCTAssertEqual(estimated, 8_192 * 2_048)
            XCTAssertEqual(available, 4_096 * 2_048)
        }
    }

    func testPopulatedZeroNeverFallsBackAndLargeShareCannotRaiseExistingCap() throws {
        XCTAssertThrowsError(try GGUFContextSizingPolicy.select(shape: shape,
            physicalMemoryBytes: 32 * 1_073_741_824, requestedTokens: nil, maximumKVBytes: 0))
        let result = try GGUFContextSizingPolicy.select(shape: shape,
            physicalMemoryBytes: 32 * 1_073_741_824, requestedTokens: nil, maximumKVBytes: .max)
        XCTAssertEqual(result.safeKVBytes, 8 * 1_073_741_824)
    }
}
