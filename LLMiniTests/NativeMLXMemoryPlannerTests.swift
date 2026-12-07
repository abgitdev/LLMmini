import CryptoKit
import MLX
import MLXLMCommon
import XCTest
@testable import LLMini

final class NativeMLXMemoryPlannerTests: XCTestCase {
    private func snapshot(physical: UInt64 = 10_000, used: UInt64? = 8_000,
                          active: UInt64 = 6_000, cached: UInt64 = 0,
                          reserve: UInt64 = 1_000, recommendation: UInt64? = nil,
                          footprint: UInt64? = 6_500, pressure: NativeMLXMemoryPlanner.Pressure = .normal) -> NativeMLXMemoryPlanner.Snapshot {
        .init(physicalBytes: physical, usedPhysicalBytes: used,
              allocatorActiveBytes: active, allocatorCacheBytes: cached, reserveBytes: reserve,
              recommendedWorkingSetBytes: recommendation ?? physical,
              processFootprintBytes: footprint.map { min($0, physical) }, pressure: pressure)
    }

    func testWarmResidentCacheIsNotChargedAgain() {
        // 6,000 bytes of live arrays (including the old KV) are already in the
        // system's 8,000 used bytes. The next step needs only 900 new bytes.
        let demand = NativeMLXMemoryPlanner.Demand(additionalCacheBytes: 400, workspaceBytes: 500)
        XCTAssertEqual(NativeMLXMemoryPlanner.plan(snapshot: snapshot(), demand: demand), .proceed)
        XCTAssertEqual(snapshot().availableBytes, 2_000)
        XCTAssertEqual(snapshot().legacyAvailableBytes, 1_000)
    }

    func testColdCacheReceivesNoFictionalLoadAdmissionCredit() {
        let cold = NativeMLXMemoryPlanner.CacheAllocation(bytesPerToken: 10,
            currentTokens: 0, capacityTokens: 0)
        let demand = cold.growth(additionalTokens: 100)
        XCTAssertEqual(demand.additionalCacheBytes, 2_560)
        XCTAssertEqual(demand.transitionBytes, 0)
        XCTAssertEqual(NativeMLXMemoryPlanner.plan(
            snapshot: snapshot(physical: 5_000, used: 2_600, active: 1_000, reserve: 500), demand: demand),
            .insufficient(needed: 2_560, available: 2_400))
    }

    func testWarmCapacityCoversNextTokensAndResizeIncludesTransition() {
        let live = NativeMLXMemoryPlanner.CacheAllocation(bytesPerToken: 16,
            currentTokens: 1_000, capacityTokens: 1_024)
        XCTAssertEqual(live.growth(additionalTokens: 8).peakAdditionalBytes, 0)
        let resize = live.growth(additionalTokens: 40)
        XCTAssertEqual(resize.additionalCacheBytes, 3_712)
        XCTAssertEqual(resize.transitionBytes, 16_384)
        XCTAssertEqual(resize.peakAdditionalBytes, 20_096)
    }

    func testResizeMatchesPartialConversionAndAlignedRewindCapacity() {
        let converted = NativeMLXMemoryPlanner.CacheAllocation(bytesPerToken: 16,
            currentTokens: 4, capacityTokens: 4)
        XCTAssertEqual(converted.growth(additionalTokens: 4).additionalCacheBytes, 256 * 16)
        let rewound = NativeMLXMemoryPlanner.CacheAllocation(bytesPerToken: 16,
            currentTokens: 512, capacityTokens: 768)
        XCTAssertEqual(rewound.growth(additionalTokens: 300).additionalCacheBytes, 512 * 16)
    }

    func testSequentialLayersDoNotReserveASecondWholeCache() {
        let allocations = [
            NativeMLXMemoryPlanner.CacheAllocation(bytesPerToken: 16, currentTokens: 256, capacityTokens: 256),
            NativeMLXMemoryPlanner.CacheAllocation(bytesPerToken: 32, currentTokens: 256, capacityTokens: 256)
        ]
        let demand = NativeMLXMemoryPlanner.cacheGrowth(allocations, additionalTokens: 1)
        XCTAssertEqual(demand.additionalCacheBytes, 12_288)
        XCTAssertEqual(demand.transitionBytes, 8_192)
    }

    func testEightBitCacheIncludesScalesBiasesAndPacking() {
        let bytes = NativeMLXMemoryPlanner.quantizedStorageBytes(elementCount: 128, bits: 8, groupSize: 64)
        XCTAssertEqual(bytes, 136, "8-bit attention is not precisely half the FP16 storage")
        XCTAssertEqual(NativeMLXMemoryPlanner.quantizedStorageBytes(elementCount: 65, bits: 8, groupSize: 64), 136)
        XCTAssertNil(NativeMLXMemoryPlanner.quantizedStorageBytes(elementCount: 128, bits: 7, groupSize: 64))
        XCTAssertNil(NativeMLXMemoryPlanner.quantizedStorageBytes(elementCount: 128, bits: 8, groupSize: 0))
    }

    func testQuantizedAttentionScratchScalesWithBothContextAndChunk() {
        let one = NativeMLXMemoryPlanner.quantizedAttentionWorkspaceBytes(heads: 32,
            keyTokens: 50_000, queryTokens: 1)
        let chunk = NativeMLXMemoryPlanner.quantizedAttentionWorkspaceBytes(heads: 32,
            keyTokens: 50_000, queryTokens: 32)
        XCTAssertEqual(one, 19_200_000)
        XCTAssertEqual(chunk, one * 32)
    }

    func testFloatingAttentionUsesThePinnedKernelGeometryInsteadOfAssumingAllPrefillIsFused() {
        func scratch(_ dimension: Int?, _ queries: Int, value: Int? = nil, kvHeads: UInt64? = 2) -> UInt64 {
            NativeMLXMemoryPlanner.floatingAttentionWorkspaceBytes(heads: 16,
                keyTokens: 65_536, queryTokens: queries, headDimension: dimension,
                valueHeadDimension: value ?? dimension, kvHeads: kvHeads, scalarBytes: 2)
        }
        for dimension in [64, 80, 128] { XCTAssertEqual(scratch(dimension, 512), 0) }
        XCTAssertEqual(scratch(256, 1), 0)
        XCTAssertGreaterThan(scratch(256, 8), 0, "Q times the GQA factor exceeds the vector kernel limit")
        XCTAssertGreaterThan(scratch(96, 32), 0, "The vector-only head dimension is not fused prefill")
        XCTAssertGreaterThan(scratch(64, 512, value: 128), 0)
        XCTAssertGreaterThan(scratch(nil, 1, kvHeads: nil), 0, "Unknown geometry cannot claim fused execution")
        let queries: UInt64 = 512, keys: UInt64 = 65_536
        let expected = 2 * 2 * 16 * queries * keys + queries * keys
            + 2 * 16 * queries * (256 + 256) + 4 * (queries + keys)
        XCTAssertEqual(scratch(256, 512), expected)
        XCTAssertGreaterThan(scratch(256, 2_048), scratch(256, 512) * 3)
        XCTAssertEqual(NativeMLXMemoryPlanner.floatingAttentionWorkspaceBytes(heads: .max,
            keyTokens: .max, queryTokens: .max, headDimension: nil,
            valueHeadDimension: nil, kvHeads: nil), .max)
    }

    /// Qwen4 reads at most its token budget plus one block per query; only
    /// its indexer's block scores grow with the context, a quarter as fast.
    func testQwen4SparseAttentionIsChargedForTheKeysItReads() throws {
        let sparse = try XCTUnwrap(NativeMLXMemoryPlanner.SparseAttention(
            tokenBudget: 2_048, compressRatio: 4, indexerHeads: 4))
        XCTAssertNil(NativeMLXMemoryPlanner.SparseAttention(tokenBudget: 0, compressRatio: 4, indexerHeads: 4))
        XCTAssertNil(NativeMLXMemoryPlanner.SparseAttention(tokenBudget: 2_048, compressRatio: 0, indexerHeads: 4))
        XCTAssertEqual(sparse.attendedKeyTokens(1_000), 1_000, "Within the budget all keys are read")
        XCTAssertEqual(sparse.attendedKeyTokens(2_048), 2_048)
        XCTAssertEqual(sparse.attendedKeyTokens(2_049), 2_049)
        for keys in [2_052, 10_752, 31_232, 61_952] { XCTAssertEqual(sparse.attendedKeyTokens(keys), 2_052) }
        XCTAssertEqual(sparse.indexerWorkspaceBytes(keyTokens: 2_048, queryTokens: 512), 0)
        XCTAssertEqual(sparse.indexerWorkspaceBytes(keyTokens: 61_952, queryTokens: 512), 512 * 15_488 * 4 * 12)
        func qwen4(_ keys: Int) -> UInt64 {
            NativeMLXMemoryPlanner.floatingAttentionWorkspaceBytes(heads: 16,
                keyTokens: sparse.attendedKeyTokens(keys), queryTokens: 512, headDimension: 256,
                valueHeadDimension: 256, kvHeads: 2, scalarBytes: 2)
                + sparse.indexerWorkspaceBytes(keyTokens: keys, queryTokens: 512)
        }
        func dense(_ keys: Int) -> UInt64 {
            NativeMLXMemoryPlanner.floatingAttentionWorkspaceBytes(heads: 16, keyTokens: keys, queryTokens: 512,
                headDimension: 256, valueHeadDimension: 256, kvHeads: 2, scalarBytes: 2)
        }
        XCTAssertEqual(qwen4(1_536), dense(1_536))
        XCTAssertLessThan(qwen4(10_752), 160 * 1_024 * 1_024)
        XCTAssertLessThan(qwen4(61_952), 512 * 1_024 * 1_024)
        XCTAssertGreaterThan(dense(61_952), 1_900 * 1_024 * 1_024)
        let configuration: [String: Any] = ["model_type": "qwen4_moe", "text_config": [
            "num_attention_heads": 16, "indexer_budget": 2_048, "indexer_compress_ratio": 4, "indexer_n_heads": 4]]
        XCTAssertEqual(ModelLoadMemory.sparseAttention(config: configuration), sparse)
        XCTAssertNil(ModelLoadMemory.sparseAttention(config: ["num_attention_heads": 16, "head_dim": 256]))
    }

    func testSmallerChunkFitsWithoutUnnecessaryReclamation() {
        let result = NativeMLXMemoryPlanner.selectChunk(maximumTokens: 512,
            snapshot: snapshot(cached: 2_000)) { tokens in
                .init(additionalCacheBytes: 100, workspaceBytes: UInt64(tokens) * 10)
            }
        XCTAssertEqual(result.tokens, 128)
        XCTAssertEqual(result.decision, .proceed)
    }

    func testReclamationRequiresFreshMeasurementAndCannotLoop() {
        let demand = NativeMLXMemoryPlanner.Demand(additionalCacheBytes: 1_100, workspaceBytes: 1_100,
                                                 reclaimableOwnedBytes: 100)
        let before = snapshot(cached: 500)
        XCTAssertEqual(NativeMLXMemoryPlanner.plan(snapshot: before, demand: demand),
                       .reclaim(needed: 2_200, available: 2_000))
        // ClearCache is not an assumed physical credit: an unchanged reading
        // must stop trying, while a genuinely lower fresh reading can proceed.
        XCTAssertEqual(NativeMLXMemoryPlanner.plan(snapshot: before, demand: demand, alreadyReclaimed: true),
                       .insufficient(needed: 2_200, available: 2_000))
        XCTAssertEqual(NativeMLXMemoryPlanner.plan(snapshot: snapshot(used: 7_500), demand: demand,
                                                  alreadyReclaimed: true), .proceed)
        var recovery = NativeMLXMemoryPlanner.RecoveryState()
        XCTAssertTrue(recovery.takeReclamation())
        XCTAssertFalse(recovery.takeReclamation())
        XCTAssertTrue(recovery.takeQuantization())
        XCTAssertFalse(recovery.takeQuantization())
    }

    func testUnknownSystemUsageDoesNotInventFreeRAMFromMLXArrays() {
        let demand = NativeMLXMemoryPlanner.Demand(additionalCacheBytes: 1, workspaceBytes: 0)
        XCTAssertEqual(NativeMLXMemoryPlanner.plan(snapshot: snapshot(used: nil, active: 1), demand: demand),
                       .measurementUnavailable)
    }

    func testDemandOverflowAndExtremeGeometryCannotPassAdmission() {
        let demand = NativeMLXMemoryPlanner.Demand(additionalCacheBytes: .max, workspaceBytes: 1)
        XCTAssertEqual(demand.peakAdditionalBytes, .max)
        XCTAssertEqual(NativeMLXMemoryPlanner.plan(
            snapshot: snapshot(physical: .max, used: 0, active: 0, reserve: 0), demand: demand),
            .insufficient(needed: .max, available: .max))
        let enormous = NativeMLXMemoryPlanner.CacheAllocation(bytesPerToken: .max,
            currentTokens: Int.max, capacityTokens: 0)
        XCTAssertEqual(enormous.growth(additionalTokens: Int.max).peakAdditionalBytes, .max)
    }

    func testDecodeAndPrefillCandidatesReachOneTokenInFiniteSteps() {
        for maximum in [0, 1, 3, 32, 512, Int.max] {
            let candidates = NativeMLXMemoryPlanner.chunkCandidates(maximumTokens: maximum)
            XCTAssertEqual(candidates.last, 1)
            XCTAssertLessThanOrEqual(candidates.count, Int.bitWidth)
            for (larger, smaller) in zip(candidates, candidates.dropFirst()) {
                XCTAssertGreaterThan(larger, smaller)
            }
        }
    }

    func testStandardReserveIsUnchangedAndHeadGeometryRejectsInvalidValues() {
        let gib = ModelLoadMemory.gib
        XCTAssertEqual(ModelMemoryPolicy.balanced.reserve(physicalBytes: 32 * gib), 32 * gib / 10)
        XCTAssertEqual(ModelMemoryPolicy.relaxed.reserve(physicalBytes: 32 * gib), 32 * gib / 20)
        XCTAssertEqual(ModelLoadMemory.attentionHeadCount(config: ["num_attention_heads": 32]), 32)
        XCTAssertEqual(ModelLoadMemory.attentionHeadCount(config: ["text_config": ["num_attention_heads": 16]]), 16)
        XCTAssertNil(ModelLoadMemory.attentionHeadCount(config: ["num_attention_heads": true]))
        XCTAssertNil(ModelLoadMemory.attentionHeadCount(config: ["num_attention_heads": 1.5]))
        XCTAssertNil(ModelLoadMemory.attentionHeadCount(config: ["num_attention_heads": 0]))
    }
    func testExecutionReserveCoversWorkspaceOnceWithoutBecomingAHostFreeFloor() {
        let gib: UInt64 = 1_024 * 1_024 * 1_024
        var observation = snapshot(physical: 32 * gib, used: 30 * gib, active: 20 * gib,
            reserve: 32 * gib / 10, recommendation: 24 * gib, footprint: 22 * gib)
        observation.runtimeReserveBytes = 3 * gib
        // 1 GiB transformer workspace is inside the reserve; explicit
        // attention, cache growth and replacement storage remain outside it.
        let demand = NativeMLXMemoryPlanner.Demand(additionalCacheBytes: gib / 2,
            workspaceBytes: 5 * gib / 4, workspaceCoveredByRuntimeReserveBytes: gib,
            transitionBytes: gib / 4)
        XCTAssertEqual(demand.peakAdditionalBytes, 2 * gib)
        XCTAssertEqual(demand.metalPeakAdditionalBytes(runtimeReserveBytes: observation.runtimeReserveBytes), 4 * gib)
        XCTAssertEqual(observation.hostHeadroomBytes, 2 * gib)
        XCTAssertEqual(observation.legacyAvailableBytes, 0)
        XCTAssertEqual(NativeMLXMemoryPlanner.plan(snapshot: observation, demand: demand), .proceed)
        // Charging the entire 3 GiB reserve in addition to all scratch would
        // wrongly reject this exact Metal boundary.
        XCTAssertGreaterThan(demand.peakAdditionalBytes + observation.runtimeReserveBytes,
            observation.allocatorHeadroomBytes!)
    }

    func testWorkspaceAboveExecutionReservePaysOnlyItsActualLargerBound() {
        var observation = snapshot(physical: 20_000, used: 12_000, active: 10_000,
            recommendation: 16_500, footprint: 11_000)
        observation.runtimeReserveBytes = 3_000
        let demand = NativeMLXMemoryPlanner.Demand(additionalCacheBytes: 1_000,
            workspaceBytes: 5_000, workspaceCoveredByRuntimeReserveBytes: 4_000,
            transitionBytes: 500)
        XCTAssertEqual(demand.metalPeakAdditionalBytes(runtimeReserveBytes: 3_000), 6_500)
        XCTAssertEqual(NativeMLXMemoryPlanner.plan(snapshot: observation, demand: demand), .proceed)
        observation.recommendedWorkingSetBytes = 16_499
        XCTAssertEqual(NativeMLXMemoryPlanner.plan(snapshot: observation, demand: demand),
            .insufficient(needed: 6_500, available: 6_499))
    }

    func testExecutionReserveCannotPassThroughClampedZeroHeadroom() {
        var observation = snapshot(physical: 20_000, used: 10_000, active: 12_001,
            recommendation: 15_000, footprint: 13_000)
        observation.runtimeReserveBytes = 3_000
        let demand = NativeMLXMemoryPlanner.Demand(additionalCacheBytes: 0, workspaceBytes: 0)
        XCTAssertEqual(NativeMLXMemoryPlanner.plan(snapshot: observation, demand: demand),
            .insufficient(needed: 3_000, available: 2_999))
        observation.runtimeReserveBytes = 0
        observation.recommendedWorkingSetBytes = 12_000
        XCTAssertNotEqual(NativeMLXMemoryPlanner.plan(snapshot: observation, demand: demand), .proceed,
            "An already over-budget allocator cannot use zero demand as permission")
    }

    func testReserveOnlyShortfallAdmitsTheMeasuredStepInsteadOfWaitingForever() {
        func observation(used: UInt64 = 30_552_637_440, recommendation: UInt64 = 26_800_603_136,
                         pressure: NativeMLXMemoryPlanner.Pressure = .normal) -> NativeMLXMemoryPlanner.Snapshot {
            .init(physicalBytes: 34_359_738_368, usedPhysicalBytes: used,
                allocatorActiveBytes: 23_532_331_496, allocatorCacheBytes: 0,
                reserveBytes: 0, runtimeReserveBytes: 3_221_225_472,
                recommendedWorkingSetBytes: recommendation,
                processFootprintBytes: 23_815_013_920, pressure: pressure)
        }
        let demand = NativeMLXMemoryPlanner.Demand(additionalCacheBytes: 8_912_896,
            workspaceBytes: 86_831_224, workspaceCoveredByRuntimeReserveBytes: 81_881_944,
            transitionBytes: 37_392_384)
        XCTAssertEqual(demand.peakAdditionalBytes, 133_136_504)
        XCTAssertEqual(NativeMLXMemoryPlanner.plan(snapshot: observation(), demand: demand, alreadyReclaimed: true),
            .insufficient(needed: 3_272_480_032, available: 3_268_271_640))
        func select(_ snapshot: NativeMLXMemoryPlanner.Snapshot, maximumTokens: Int = 1,
                    requested: ((Int) -> Void)? = nil) -> NativeMLXMemoryPlanner.ChunkPlan? {
            NativeMLXMemoryPlanner.selectReserveExhaustedChunk(maximumTokens: maximumTokens,
                snapshot: snapshot) { count in requested?(count); return demand }
        }
        XCTAssertEqual(select(observation()), .init(tokens: 1, demand: demand, decision: .proceed))

        var counts: [Int] = []
        _ = select(observation(), maximumTokens: 512) { counts.append($0) }
        XCTAssertEqual(counts, [32], "A step admitted without the reserve stays a bounded chunk")

        XCTAssertNil(select(observation(used: 34_359_738_368 - 133_136_503)),
            "Free RAM still decides; another process can release it, so that wait is real")
        XCTAssertNil(select(observation(recommendation: 23_532_331_496 + 133_136_503)),
            "The step's own measured demand must still fit Metal's recommendation")
        XCTAssertNil(select(observation(pressure: .critical)))
        XCTAssertNil(select(observation(pressure: .unknown)))
    }

    func testExecutionReserveCreditCannotCoverCacheGrowthOrTransition() {
        let demand = NativeMLXMemoryPlanner.Demand(additionalCacheBytes: 500,
            workspaceBytes: 200, workspaceCoveredByRuntimeReserveBytes: .max,
            transitionBytes: 300)
        XCTAssertEqual(demand.metalPeakAdditionalBytes(runtimeReserveBytes: 1_000), 1_800)
        let overflow = NativeMLXMemoryPlanner.Demand(additionalCacheBytes: .max - 1,
            workspaceBytes: 0)
        XCTAssertEqual(overflow.metalPeakAdditionalBytes(runtimeReserveBytes: 2), .max)
    }

    func testHostAndMetalRefusalsReportTheirOwnUncoveredRequirements() {
        var observation = snapshot(physical: 20_000, used: 18_500, active: 10_000,
            recommendation: 14_000, footprint: 11_000)
        observation.runtimeReserveBytes = 3_000
        let demand = NativeMLXMemoryPlanner.Demand(additionalCacheBytes: 500,
            workspaceBytes: 1_500, workspaceCoveredByRuntimeReserveBytes: 1_500)
        XCTAssertEqual(NativeMLXMemoryPlanner.plan(snapshot: observation, demand: demand),
            .insufficient(needed: 2_000, available: 1_500))
        observation.recommendedWorkingSetBytes = 13_000
        let receipt = NativeMLXMemoryPlanner.DecisionReceipt(stage: "decode", pendingTokens: 1,
            cacheTokens: 100, effectiveKVBits: nil, snapshot: observation, demand: demand,
            decision: NativeMLXMemoryPlanner.plan(snapshot: observation, demand: demand), recoveryActions: [])
        XCTAssertEqual(receipt.decision, .insufficient(needed: 3_500, available: 3_000))
        XCTAssertEqual(receipt.reason, "allocatorBudget", "Raw host headroom alone is not the reserve-aware limiter")
    }

    func testExecutionReserveReceiptPreservesInputsForIndependentRecalculation() throws {
        var observation = snapshot()
        observation.runtimeReserveBytes = 300
        let demand = NativeMLXMemoryPlanner.Demand(additionalCacheBytes: 100,
            workspaceBytes: 200, workspaceCoveredByRuntimeReserveBytes: 150, transitionBytes: 50)
        let receipt = NativeMLXMemoryPlanner.DecisionReceipt(stage: "prefill", pendingTokens: 32,
            cacheTokens: 512, effectiveKVBits: nil, snapshot: observation, demand: demand,
            decision: NativeMLXMemoryPlanner.plan(snapshot: observation, demand: demand), recoveryActions: [])
        let restored = try JSONDecoder().decode(NativeMLXMemoryPlanner.DecisionReceipt.self,
            from: JSONEncoder().encode(receipt))
        XCTAssertEqual(restored, receipt)
        XCTAssertEqual(restored.snapshot.runtimeReserveBytes, 300)
        XCTAssertEqual(restored.demand.workspaceCoveredByRuntimeReserveBytes, 150)
        XCTAssertEqual(restored.demand.metalPeakAdditionalBytes(runtimeReserveBytes: restored.snapshot.runtimeReserveBytes), 500)
    }

    func testLowHostFreeDoesNotFailOnlyBecauseOfHistoricalReserve() {
        let observation = snapshot(physical: 32_000, used: 30_000, active: 20_000,
            reserve: 3_200, recommendation: 25_000, footprint: 22_000)
        XCTAssertEqual(observation.legacyAvailableBytes, 0)
        XCTAssertEqual(observation.availableBytes, 2_000)
        XCTAssertEqual(NativeMLXMemoryPlanner.plan(snapshot: observation,
            demand: .init(additionalCacheBytes: 200, workspaceBytes: 800)), .proceed)
    }

    func testNormalPressureCannotOverrideAllocatorBudget() {
        let observation = snapshot(physical: 32_000, used: 10_000, active: 24_500,
            cached: 200, reserve: 3_200, recommendation: 25_000, footprint: 25_000)
        let demand = NativeMLXMemoryPlanner.Demand(additionalCacheBytes: 200, workspaceBytes: 200)
        XCTAssertEqual(observation.availableBytes, 300)
        XCTAssertEqual(observation.limitingReason, "allocatorBudget")
        XCTAssertEqual(NativeMLXMemoryPlanner.plan(snapshot: observation, demand: demand, alreadyReclaimed: true),
                       .insufficient(needed: 400, available: 300))
    }

    func testMetalRecommendationCannotOverrideHostHeadroom() {
        let observation = snapshot(physical: 32_000, used: 31_900, active: 10_000,
            recommendation: 25_000, footprint: 12_000)
        let demand = NativeMLXMemoryPlanner.Demand(additionalCacheBytes: 20, workspaceBytes: 100)
        XCTAssertEqual(observation.limitingReason, "hostHeadroom")
        XCTAssertEqual(NativeMLXMemoryPlanner.plan(snapshot: observation, demand: demand),
                       .insufficient(needed: 120, available: 100))
    }

    func testCriticalAndUnknownPressureCannotAllocate() {
        // Warning now uses measured budgets; WarningAdmissionTests
        // exercises its successful admission and both actual budget failures.
        let observation = snapshot(pressure: .critical)
        XCTAssertEqual(NativeMLXMemoryPlanner.plan(snapshot: observation,
            demand: .init(additionalCacheBytes: 1, workspaceBytes: 1)),
            .insufficient(needed: 2, available: 0))
        XCTAssertNotEqual(NativeMLXMemoryPlanner.plan(snapshot: observation,
            demand: .init(additionalCacheBytes: 0, workspaceBytes: 0)), .proceed)
        XCTAssertEqual(NativeMLXMemoryPlanner.plan(snapshot: snapshot(pressure: .unknown),
            demand: .init(additionalCacheBytes: 1, workspaceBytes: 1)), .measurementUnavailable)
    }

    func testUnknownBudgetOrFootprintIsNotZeroCost() {
        var observation = snapshot()
        observation.recommendedWorkingSetBytes = nil
        let demand = NativeMLXMemoryPlanner.Demand(additionalCacheBytes: 1, workspaceBytes: 1)
        XCTAssertEqual(NativeMLXMemoryPlanner.plan(snapshot: observation, demand: demand), .measurementUnavailable)
        observation = snapshot(footprint: nil)
        XCTAssertEqual(NativeMLXMemoryPlanner.plan(snapshot: observation, demand: demand), .measurementUnavailable)
        XCTAssertEqual(NativeMLXMemoryPlanner.plan(snapshot: snapshot(used: 10_001), demand: demand),
                       .measurementUnavailable)
    }

    func testAllocatorPoolReclamationRequiresObservedRelease() {
        let before = snapshot(used: 5_000, active: 8_000, cached: 1_000)
        let demand = NativeMLXMemoryPlanner.Demand(additionalCacheBytes: 600, workspaceBytes: 600,
            reclaimableOwnedBytes: 2_000)
        XCTAssertEqual(NativeMLXMemoryPlanner.plan(snapshot: before, demand: demand),
                       .reclaim(needed: 1_200, available: 1_000))
        XCTAssertEqual(NativeMLXMemoryPlanner.plan(snapshot: before, demand: demand, alreadyReclaimed: true),
                       .insufficient(needed: 1_200, available: 1_000))
        let after = snapshot(used: 5_000, active: 8_000, cached: 0)
        XCTAssertEqual(NativeMLXMemoryPlanner.plan(snapshot: after, demand: demand, alreadyReclaimed: true), .proceed)
    }

    func testDecisionReceiptRetainsNumbersAndHistoricalFloor() throws {
        var observation = snapshot(used: 9_200, recommendation: 9_000)
        observation.sampledAt = Date(timeIntervalSince1970: 1_000)
        let demand = NativeMLXMemoryPlanner.Demand(additionalCacheBytes: 100, workspaceBytes: 200, transitionBytes: 300)
        let receipt = NativeMLXMemoryPlanner.DecisionReceipt(stage: "decode", pendingTokens: 1,
            cacheTokens: 23_321, effectiveKVBits: 8, snapshot: observation, demand: demand,
            decision: NativeMLXMemoryPlanner.plan(snapshot: observation, demand: demand), recoveryActions: ["poolCleared"])
        let restored = try JSONDecoder().decode(NativeMLXMemoryPlanner.DecisionReceipt.self,
            from: JSONEncoder().encode(receipt))
        XCTAssertEqual(restored, receipt)
        XCTAssertEqual(restored.snapshot.legacyAvailableBytes, 0)
        XCTAssertEqual(restored.snapshot.availableBytes, 800)
        XCTAssertEqual(restored.demand.peakAdditionalBytes, 600)
    }

    func testMeasuredWorkspacePreservesBootstrapAndSeparatesPrecision() throws {
        var calibration = NativeMLXMemoryPlanner.WorkspaceCalibration()
        let sample = try XCTUnwrap(calibration.record(stage: .prefill, effectiveKVBits: nil, groupSize: 64,
            queryTokens: 32, keyTokens: 23_552, baselineActiveBytes: 10_000,
            peakActiveBytes: 14_000, endingActiveBytes: 12_000,
            cacheGrowthBytes: 2_000, transitionBytes: 500))
        XCTAssertEqual(sample.measuredPersistentGrowthBytes, 2_000)
        XCTAssertEqual(sample.workspaceResidualBytes, 2_000)
        XCTAssertEqual(calibration.workspaceBytes(bootstrapBytes: 2_000, stage: .prefill,
            effectiveKVBits: nil, groupSize: 64, queryTokens: 32), 2_000)
        _ = calibration.record(stage: .prefill, effectiveKVBits: nil, groupSize: 64,
            queryTokens: 32, keyTokens: 23_584, baselineActiveBytes: 10_000,
            peakActiveBytes: 16_500, endingActiveBytes: 12_000,
            cacheGrowthBytes: 2_000, transitionBytes: 500)
        XCTAssertEqual(calibration.workspaceBytes(bootstrapBytes: 2_000, stage: .prefill,
            effectiveKVBits: nil, groupSize: 64, queryTokens: 32), 4_500)
        XCTAssertEqual(calibration.workspaceBytes(bootstrapBytes: 2_000, stage: .prefill,
            effectiveKVBits: 8, groupSize: 64, queryTokens: 32), 2_000)
        XCTAssertEqual(calibration.workspaceBytes(bootstrapBytes: 2_000, stage: .decode,
            effectiveKVBits: nil, groupSize: 64, queryTokens: 1), 2_000)
    }

    func testMeasuredLargePieceDoesNotPreventSmallerPrefillOrDecodeAdmission() throws {
        var calibration = NativeMLXMemoryPlanner.WorkspaceCalibration()
        for (queries, peak) in [(512, UInt64(4_000)), (2_048, UInt64(40_000)), (512, UInt64(3_000))] {
            _ = try XCTUnwrap(calibration.record(stage: .prefill, effectiveKVBits: nil, groupSize: 64,
                queryTokens: queries, keyTokens: 65_536, baselineActiveBytes: 10_000,
                peakActiveBytes: 10_000 + peak, endingActiveBytes: 10_000,
                cacheGrowthBytes: 0, transitionBytes: 0))
        }
        let smaller = calibration.workspaceBytes(bootstrapBytes: 2_000, stage: .prefill,
            effectiveKVBits: nil, groupSize: 64, queryTokens: 512)
        let larger = calibration.workspaceBytes(bootstrapBytes: 3_000, stage: .prefill,
            effectiveKVBits: nil, groupSize: 64, queryTokens: 2_048)
        XCTAssertEqual(smaller, 4_000, "Only samples of the same query length contribute to its maximum")
        XCTAssertEqual(larger, 40_000)
        XCTAssertEqual(calibration.workspaceBytes(bootstrapBytes: 500, stage: .prefill,
            effectiveKVBits: nil, groupSize: 64, queryTokens: 1), 500)
        XCTAssertEqual(calibration.workspaceBytes(bootstrapBytes: 800, stage: .decode,
            effectiveKVBits: nil, groupSize: 64, queryTokens: 1), 800)
        _ = try XCTUnwrap(calibration.record(stage: .decode, effectiveKVBits: nil, groupSize: 64,
            queryTokens: 1, keyTokens: 65_536, baselineActiveBytes: 10_000,
            peakActiveBytes: 11_200, endingActiveBytes: 10_000,
            cacheGrowthBytes: 0, transitionBytes: 0))
        XCTAssertEqual(calibration.workspaceBytes(bootstrapBytes: 800, stage: .decode,
            effectiveKVBits: nil, groupSize: 64, queryTokens: 1), 1_200)
        XCTAssertEqual(calibration.workspaceBytes(bootstrapBytes: 500, stage: .prefill,
            effectiveKVBits: nil, groupSize: 64, queryTokens: 1), 500)
        let selected = NativeMLXMemoryPlanner.selectChunk(maximumTokens: 2_048,
            snapshot: snapshot(used: 6_000, active: 0, cached: 0)) { tokens in
                .init(additionalCacheBytes: 0, workspaceBytes: calibration.workspaceBytes(
                    bootstrapBytes: UInt64(tokens) * 4, stage: .prefill,
                    effectiveKVBits: nil, groupSize: 64, queryTokens: tokens))
            }
        XCTAssertEqual(selected.tokens, 512)
        XCTAssertEqual(selected.decision, .proceed,
            "A measured large-piece peak must still allow an independently bounded smaller piece")
    }

    func testOverestimatedTransitionCannotHideObservedTransientWorkspace() throws {
        var calibration = NativeMLXMemoryPlanner.WorkspaceCalibration()
        let sample = try XCTUnwrap(calibration.record(stage: .decode, effectiveKVBits: 8, groupSize: 64,
            queryTokens: 1, keyTokens: 23_297, baselineActiveBytes: 10_000,
            peakActiveBytes: 16_000, endingActiveBytes: 12_000,
            cacheGrowthBytes: 2_000, transitionBytes: 10_000))
        XCTAssertEqual(sample.workspaceResidualBytes, 4_000)
        XCTAssertEqual(sample.transitionBytes, 10_000, "Keep prediction separately for comparison")
        XCTAssertEqual(calibration.workspaceBytes(bootstrapBytes: 500, stage: .decode,
            effectiveKVBits: 8, groupSize: 64, queryTokens: 1), 4_000,
            "A subsequent boundary without resize still retains observed transient protection")
    }

    func testSpeculativeCalibrationCoversMeasuredPeakWithoutChargingSnapshotTwiceOrPollutingOrdinaryDecode() throws {
        var calibration = NativeMLXMemoryPlanner.WorkspaceCalibration()
        let sample = try XCTUnwrap(calibration.record(stage: .speculativeDecode, effectiveKVBits: 8, groupSize: 64,
            queryTokens: 2, keyTokens: 64_000, baselineActiveBytes: 10_000,
            peakActiveBytes: 12_500, endingActiveBytes: 10_100,
            cacheGrowthBytes: 2_000, transitionBytes: 0))
        XCTAssertEqual(sample.workspaceResidualBytes, 2_400, "Keep the measured combined transient peak intact")
        let cases: [(UInt64, UInt64)] = [(2_000, 500), (1_000, 1_400), (3_000, 500)]
        for (snapshot, expectedWorkspace) in cases {
            let workspace = calibration.workspaceBytes(bootstrapBytes: 500, stage: .speculativeDecode,
                effectiveKVBits: 8, groupSize: 64, queryTokens: 2,
                separatelyBudgetedTransientBytes: snapshot)
            XCTAssertEqual(workspace, expectedWorkspace)
            XCTAssertGreaterThanOrEqual(snapshot + workspace, sample.workspaceResidualBytes)
            XCTAssertGreaterThanOrEqual(snapshot + workspace, snapshot + 500)
        }
        XCTAssertEqual(calibration.workspaceBytes(bootstrapBytes: 500, stage: .decode,
            effectiveKVBits: 8, groupSize: 64, queryTokens: 2), 500,
            "An ordinary retry must not inherit the snapshot's transient peak")
        XCTAssertEqual(calibration.workspaceBytes(bootstrapBytes: 500, stage: .speculativeDecode,
            effectiveKVBits: 8, groupSize: 64, queryTokens: 1), 500,
            "A smaller speculative block keeps its own measured bound")
    }

    func testInvalidPeakSamplesCannotCalibrateAZeroCostOperation() {
        var calibration = NativeMLXMemoryPlanner.WorkspaceCalibration()
        XCTAssertNil(calibration.record(stage: .decode, effectiveKVBits: 8, groupSize: 64,
            queryTokens: 1, keyTokens: 32, baselineActiveBytes: 10_000,
            peakActiveBytes: 9_999, endingActiveBytes: 9_000,
            cacheGrowthBytes: 0, transitionBytes: 0))
        XCTAssertTrue(calibration.profiles.isEmpty)
        XCTAssertEqual(calibration.workspaceBytes(bootstrapBytes: 500, stage: .decode,
            effectiveKVBits: 8, groupSize: 64, queryTokens: 1), 500)
    }

}

/// Opt-in calibration of the actual production kernels at model-configured
/// dimensions. This is supplementary evidence, never whole-Agent acceptance.
final class NativeMLXProductionMemoryCalibrationTests: XCTestCase {
    private struct Measurement: Codable {
        let operation: String
        let queryTokens: Int
        let keyTokens: Int
        let effectiveBits: Int?
        let baselineBytes: Int
        let peakBytes: Int
        let endingBytes: Int
        let predictedIncrementBytes: UInt64
        var measuredIncrementBytes: UInt64 { UInt64(max(0, peakBytes - baselineBytes)) }
    }
    private struct Receipt: Codable {
        let configSHA256: String
        let heads: Int
        let kvHeads: Int
        let headDimension: Int
        let completedAllMeasurements: Bool
        let allPredictedPeaksFit: Bool
        let measurements: [Measurement]
    }

    /// Drain random-generation/cast temporaries before sampling resident memory.
    /// Only the evaluated FP16 result may escape this pool.
    private func residentNormal(_ shape: [Int]) -> MLXArray {
        autoreleasepool {
            let result = MLXRandom.normal(shape).asType(.float16)
            eval(result)
            return result
        }
    }

    func testProductionAttentionResizeAndConversionPeaks() throws {
        let environment = ProcessInfo.processInfo.environment
        guard environment["LLMINI_RUN_MEMORY_KERNEL_CALIBRATION"] == "1",
              let configPath = environment["LLMINI_MEMORY_KERNEL_CONFIG"],
              let receiptPath = environment["LLMINI_MEMORY_KERNEL_RECEIPT"] else {
            throw XCTSkip("Requires explicitly enabled isolated production-kernel calibration.")
        }
        let configData = try Data(contentsOf: URL(fileURLWithPath: configPath))
        let root = try XCTUnwrap(JSONSerialization.jsonObject(with: configData) as? [String: Any])
        let config = root["text_config"] as? [String: Any] ?? root
        let heads = try XCTUnwrap(config["num_attention_heads"] as? Int)
        let kvHeads = try XCTUnwrap(config["num_key_value_heads"] as? Int)
        let hidden = try XCTUnwrap(config["hidden_size"] as? Int)
        guard heads > 0 else { return XCTFail("Invalid attention head count") }
        let dimension = config["head_dim"] as? Int ?? hidden / heads
        XCTAssertTrue(heads > 0 && kvHeads > 0 && heads % kvHeads == 0 && dimension % 64 == 0)
        guard heads > 0, kvHeads > 0, heads <= 128, kvHeads <= 128,
              heads % kvHeads == 0, dimension > 0, dimension <= 512, dimension % 64 == 0 else { return }
        var measurements: [Measurement] = []
        var completedAllMeasurements = false
        let configSHA256 = SHA256.hash(data: configData).map { String(format: "%02x", $0) }.joined()
        func persistReceipt() throws {
            let receipt = Receipt(configSHA256: configSHA256, heads: heads, kvHeads: kvHeads,
                headDimension: dimension, completedAllMeasurements: completedAllMeasurements,
                allPredictedPeaksFit: measurements.allSatisfy { $0.measuredIncrementBytes <= $0.predictedIncrementBytes },
                measurements: measurements)
            let encoder = JSONEncoder(); encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            try encoder.encode(receipt).write(to: URL(fileURLWithPath: receiptPath), options: .atomic)
        }
        // Verify output permission before kernels, and retain every measured
        // peak before assertions so partial failures still have evidence.
        try persistReceipt()
        defer {
            do { try persistReceipt() }
            catch { XCTFail("Unable to persist final memory calibration receipt: \(error)") }
        }
        // The owner checks competing model runs before enabling this test.
        // Retain the load policy reserve for this disposable calibration lane.
        let telemetry = NativeMLXRuntimeTelemetry.snapshot(reserveBytes: 0)
        guard telemetry.pressure == .normal, let available = telemetry.availableBytes else {
            throw XCTSkip("Calibration requires known normal pressure and measured host/Metal headroom.")
        }
        let physical = telemetry.physicalBytes
        let reserve = ModelMemoryPolicy.balanced.reserve(physicalBytes: physical)
        let largestScratch = max(NativeMLXMemoryPlanner.quantizedAttentionWorkspaceBytes(
            heads: UInt64(heads), keyTokens: 65_536, queryTokens: 32),
            NativeMLXMemoryPlanner.floatingAttentionWorkspaceBytes(heads: UInt64(heads),
                keyTokens: 65_536, queryTokens: 2_048, headDimension: dimension,
                valueHeadDimension: dimension, kvHeads: UInt64(kvHeads), scalarBytes: 2))
        let largestWorkspace = UInt64(64 * 1_024 * 1_024 + 2_048 * 512 * 1_024) + largestScratch
        let cacheElements = UInt64(2 * kvHeads * 65_536 * dimension)
        let floatingPairBytes = cacheElements * 2
        let packedPairBytes = try XCTUnwrap(NativeMLXMemoryPlanner.quantizedStorageBytes(
            elementCount: cacheElements, bits: 8, groupSize: 64))
        // Source/control FP16 and possible FP32 conversion storage, plus
        // packed storage and the largest query. Derive from actual geometry.
        let fixtureBytes = 3 * floatingPairBytes + packedPairBytes + UInt64(heads * 2_048 * dimension * 2)
        guard available > reserve + largestWorkspace + fixtureBytes else {
            throw XCTSkip("Insufficient measured headroom for isolated calibration.")
        }
        MLXRandom.seed(287)
        for keyCount in [23_322, 65_536] {
            try autoreleasepool {
                let keys = residentNormal([1, kvHeads, keyCount, dimension])
                let values = residentNormal([1, kvHeads, keyCount, dimension])
                Stream.gpu.synchronize()
                Memory.clearCache()
                let conversionBaseline = Memory.activeMemory
                Memory.peakMemory = 0
                let (packedKeys, packedValues) = autoreleasepool {
                    let packedKeys = quantized(keys, groupSize: 64, bits: 8)
                    let packedValues = quantized(values, groupSize: 64, bits: 8)
                    eval(packedKeys.0, packedKeys.1, packedKeys.2!, packedValues.0, packedValues.1, packedValues.2!)
                    Stream.gpu.synchronize()
                    return (packedKeys, packedValues)
                }
                let packedBytes = UInt64(packedKeys.0.nbytes + packedKeys.1.nbytes + packedKeys.2!.nbytes
                    + packedValues.0.nbytes + packedValues.1.nbytes + packedValues.2!.nbytes)
                let conversion = Measurement(operation: "conversion", queryTokens: keyCount,
                    keyTokens: keyCount, effectiveBits: 8, baselineBytes: conversionBaseline,
                    peakBytes: max(conversionBaseline, Memory.peakMemory), endingBytes: Memory.activeMemory,
                    predictedIncrementBytes: packedBytes + UInt64(keys.size + values.size) * 4)
                measurements.append(conversion)
                try persistReceipt()
                XCTAssertLessThanOrEqual(conversion.measuredIncrementBytes, conversion.predictedIncrementBytes)
                XCTAssertGreaterThanOrEqual(conversionBaseline, keys.nbytes + values.nbytes)
                XCTAssertGreaterThanOrEqual(conversion.endingBytes - conversionBaseline, Int(packedBytes),
                    "Retained packed arrays must add their storage above the resident FP16 source baseline.")
                for queryCount in [1, 32, 512, 2_048] {
                    try autoreleasepool {
                        let queries = residentNormal([1, heads, queryCount, dimension])
                        let precisions: [Int?] = queryCount > 32 ? [nil] : [nil, 8]
                        for bits in precisions {
                            try autoreleasepool {
                                Stream.gpu.synchronize()
                                Memory.clearCache()
                                let baseline = Memory.activeMemory
                                Memory.peakMemory = 0
                                let output: MLXArray
                                if bits == nil {
                                    output = MLXFast.scaledDotProductAttention(queries: queries, keys: keys, values: values,
                                        scale: 1 / sqrt(Float(dimension)), mask: .causal)
                                } else {
                                    output = quantizedScaledDotProductAttention(queries: queries,
                                        quantizedKeys: packedKeys, quantizedValues: packedValues,
                                        scale: 1 / sqrt(Float(dimension)), mask: .causal, groupSize: 64, bits: 8)
                                }
                                eval(output)
                                Stream.gpu.synchronize()
                                let scratch = bits == nil
                                    ? NativeMLXMemoryPlanner.floatingAttentionWorkspaceBytes(heads: UInt64(heads),
                                        keyTokens: keyCount, queryTokens: queryCount, headDimension: dimension,
                                        valueHeadDimension: dimension, kvHeads: UInt64(kvHeads), scalarBytes: 2)
                                    : NativeMLXMemoryPlanner.quantizedAttentionWorkspaceBytes(
                                        heads: UInt64(heads), keyTokens: keyCount, queryTokens: queryCount)
                                let prediction = UInt64(64 * 1_024 * 1_024 + queryCount * 512 * 1_024) + scratch
                                let sample = Measurement(operation: queryCount == 1 ? "decode" : "prefill",
                                    queryTokens: queryCount, keyTokens: keyCount, effectiveBits: bits,
                                    baselineBytes: baseline, peakBytes: max(baseline, Memory.peakMemory),
                                    endingBytes: Memory.activeMemory, predictedIncrementBytes: prediction)
                                measurements.append(sample)
                                try persistReceipt()
                                XCTAssertLessThanOrEqual(sample.measuredIncrementBytes, prediction)
                                XCTAssertEqual(output.shape, [1, heads, queryCount, dimension])
                                XCTAssertTrue(abs(output).max().item(Float.self).isFinite)
                                if bits != nil {
                                    let restoredKeys = dequantized(packedKeys.0, scales: packedKeys.1,
                                        biases: packedKeys.2, groupSize: 64, bits: 8)
                                    let restoredValues = dequantized(packedValues.0, scales: packedValues.1,
                                        biases: packedValues.2, groupSize: 64, bits: 8)
                                    let control = MLXFast.scaledDotProductAttention(queries: queries,
                                        keys: restoredKeys, values: restoredValues,
                                        scale: 1 / sqrt(Float(dimension)), mask: .causal)
                                    eval(control)
                                    // Compare equal effective precision; no claim that
                                    // FP16 and KV8 produce identical output tokens.
                                    let error = abs(output.asType(.float32) - control.asType(.float32)).max().item(Float.self)
                                    XCTAssertLessThan(error, 0.02)
                                }
                            }
                        }
                    }
                }
            }
            Stream.gpu.synchronize()
            Memory.clearCache()
        }
        for bits in [nil, 8] as [Int?] {
            try autoreleasepool {
                var cache: [KVCache] = [KVCacheSimple()]
                let prefix = residentNormal([1, kvHeads, 23_296, dimension])
                _ = cache[0].update(keys: prefix, values: prefix)
                eval(cache)
                if bits != nil {
                    _ = quantizeKVCacheForMemoryRecovery(cache: &cache, bits: 8, groupSize: 64)
                }
                let inner = (cache[0] as! BaseKVCache).innerState()
                let capacity = inner[0].dim(2)
                let bytesPerToken = inner.reduce(UInt64(0)) { $0 + UInt64($1.nbytes) } / UInt64(capacity)
                let next = residentNormal([1, kvHeads, 1, dimension])
                Stream.gpu.synchronize()
                Memory.clearCache()
                let baseline = Memory.activeMemory
                Memory.peakMemory = 0
                if let packed = cache[0] as? QuantizedKVCache {
                    _ = packed.updateQuantized(keys: next, values: next)
                } else { _ = cache[0].update(keys: next, values: next) }
                eval(cache)
                Stream.gpu.synchronize()
                let growth = NativeMLXMemoryPlanner.CacheAllocation(bytesPerToken: bytesPerToken,
                    currentTokens: 23_296, capacityTokens: capacity).growth(additionalTokens: 1)
                let sample = Measurement(operation: "resize", queryTokens: 1, keyTokens: 23_297,
                    effectiveBits: bits, baselineBytes: baseline, peakBytes: max(baseline, Memory.peakMemory),
                    endingBytes: Memory.activeMemory,
                    predictedIncrementBytes: growth.peakAdditionalBytes + 64 * 1_024 * 1_024)
                measurements.append(sample)
                try persistReceipt()
                XCTAssertLessThanOrEqual(sample.measuredIncrementBytes, sample.predictedIncrementBytes)
            }
            Stream.gpu.synchronize()
            Memory.clearCache()
        }
        XCTAssertEqual(measurements.count, 16)
        completedAllMeasurements = measurements.count == 16
        try persistReceipt()
    }
}
