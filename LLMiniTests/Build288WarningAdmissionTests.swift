import Foundation
import MLX
import MLXLMCommon
import XCTest
@testable import LLMini

private enum WarningAdmissionReceipt {
    static func snapshot(pressure: NativeMLXMemoryPlanner.Pressure = .warning)
        -> NativeMLXMemoryPlanner.Snapshot {
        .init(physicalBytes: 34_359_738_368, usedPhysicalBytes: 28_508_012_544,
            allocatorActiveBytes: 20_402_616_052, allocatorCacheBytes: 0,
            reserveBytes: 0, runtimeReserveBytes: 3_221_225_472,
            recommendedWorkingSetBytes: 26_800_603_136,
            processFootprintBytes: 20_640_136_696, pressure: pressure,
            sampledAt: Date(timeIntervalSince1970: 1_792_247_318),
            swapUsedBytes: 4_104_060_928, compressorBytes: 18_053_021_696)
    }

    static let demand = NativeMLXMemoryPlanner.Demand(
        additionalCacheBytes: 256_901_120, workspaceBytes: 67_633_289,
        workspaceCoveredByRuntimeReserveBytes: 67_633_152,
        transitionBytes: 0, reclaimableOwnedBytes: 0)
}

/// A failing implementation must finish the test instead of waiting forever.
/// The fuse changes only later readings; the passing path uses exactly one
/// unchanged warning reading at every boundary and never reaches the fuse.
private final class WarningAdmissionScript: @unchecked Sendable {
    private let lock = NSLock()
    private var reads = 0
    private var names: [String] = []
    private let pressures: [NativeMLXMemoryPlanner.Pressure]

    init(expectedBoundaries: Int) { pressures = Array(repeating: .warning, count: expectedBoundaries) }
    init(pressures: [NativeMLXMemoryPlanner.Pressure]) { self.pressures = pressures }

    func snapshot() -> NativeMLXMemoryPlanner.Snapshot {
        lock.withLock {
            reads += 1
            return WarningAdmissionReceipt.snapshot(pressure: pressures.indices.contains(reads - 1)
                ? pressures[reads - 1] : .normal)
        }
    }

    func event(_ name: String) { lock.withLock { names.append(name) } }
    var readCount: Int { lock.withLock { reads } }
    var events: [String] { lock.withLock { names } }
}

private final class ReserveShortfallScript: @unchecked Sendable {
    private let lock = NSLock()
    private var reads = 0
    private var names: [String] = []
    private let fuseAfterReads: Int

    init(fuseAfterReads: Int = 6) { self.fuseAfterReads = fuseAfterReads }

    func snapshot() -> NativeMLXMemoryPlanner.Snapshot {
        lock.withLock {
            reads += 1
            let active: UInt64 = 23_532_331_496
            return .init(physicalBytes: 34_359_738_368, usedPhysicalBytes: 30_552_637_440,
                allocatorActiveBytes: active, allocatorCacheBytes: 0,
                reserveBytes: 0, runtimeReserveBytes: 3_221_225_472,
                recommendedWorkingSetBytes: reads > fuseAfterReads ? 34_359_738_368 : active + 1_610_612_736,
                processFootprintBytes: 23_815_013_920, pressure: .normal)
        }
    }

    func event(_ name: String) { lock.withLock { names.append(name) } }
    var readCount: Int { lock.withLock { reads } }
    var events: [String] { lock.withLock { names } }
}

final class Build288WarningAdmissionTests: XCTestCase {
    func testCapturedWarningReceiptAdmitsItsMeasuredAllocationWithMetalReserveIntact() {
        let observation = WarningAdmissionReceipt.snapshot()
        let demand = WarningAdmissionReceipt.demand
        XCTAssertEqual(observation.hostHeadroomBytes, 5_851_725_824)
        XCTAssertEqual(observation.allocatorHeadroomBytes, 6_397_987_084)
        XCTAssertEqual(demand.peakAdditionalBytes, 324_534_409)
        XCTAssertEqual(demand.metalPeakAdditionalBytes(runtimeReserveBytes: observation.runtimeReserveBytes),
            3_478_126_729)
        XCTAssertEqual(NativeMLXMemoryPlanner.plan(snapshot: observation, demand: demand,
            alreadyReclaimed: true), .proceed,
            "A measured warning is not itself proof that these otherwise sufficient budgets are zero.")
        let receipt = NativeMLXMemoryPlanner.DecisionReceipt(stage: "admission", pendingTokens: 1,
            cacheTokens: 0, effectiveKVBits: nil, snapshot: observation, demand: demand,
            decision: .proceed, recoveryActions: [])
        XCTAssertEqual(observation.limitingReason, "hostHeadroom")
        XCTAssertEqual(receipt.reason, "hostHeadroom",
            "A fitting warning must remain telemetry, not a false refusal reason.")
    }

    func testWarningStillRejectsAnAdditionalHostAllocationOneByteBeyondHeadroom() {
        var observation = WarningAdmissionReceipt.snapshot()
        observation = .init(physicalBytes: observation.physicalBytes,
            usedPhysicalBytes: 34_035_203_960,
            allocatorActiveBytes: observation.allocatorActiveBytes, allocatorCacheBytes: 0,
            reserveBytes: 0, runtimeReserveBytes: 3_221_225_472,
            recommendedWorkingSetBytes: observation.recommendedWorkingSetBytes,
            processFootprintBytes: observation.processFootprintBytes, pressure: .warning)
        XCTAssertEqual(observation.hostHeadroomBytes, 324_534_408)
        XCTAssertEqual(NativeMLXMemoryPlanner.plan(snapshot: observation,
            demand: WarningAdmissionReceipt.demand, alreadyReclaimed: true),
            .insufficient(needed: 324_534_409, available: 324_534_408))
        let receipt = NativeMLXMemoryPlanner.DecisionReceipt(stage: "admission", pendingTokens: 1,
            cacheTokens: 0, effectiveKVBits: nil, snapshot: observation,
            demand: WarningAdmissionReceipt.demand,
            decision: .insufficient(needed: 324_534_409, available: 324_534_408), recoveryActions: [])
        XCTAssertEqual(observation.limitingReason, "hostHeadroom")
        XCTAssertEqual(receipt.reason, "hostHeadroom")
    }

    func testWarningStillRejectsMetalPeakIncludingReserveOneByteBeyondItsBudget() {
        var observation = WarningAdmissionReceipt.snapshot()
        observation.recommendedWorkingSetBytes = 23_880_742_780
        XCTAssertEqual(observation.allocatorHeadroomBytes, 3_478_126_728)
        XCTAssertEqual(NativeMLXMemoryPlanner.plan(snapshot: observation,
            demand: WarningAdmissionReceipt.demand, alreadyReclaimed: true),
            .insufficient(needed: 3_478_126_729, available: 3_478_126_728))
        let receipt = NativeMLXMemoryPlanner.DecisionReceipt(stage: "admission", pendingTokens: 1,
            cacheTokens: 0, effectiveKVBits: nil, snapshot: observation,
            demand: WarningAdmissionReceipt.demand,
            decision: .insufficient(needed: 3_478_126_729, available: 3_478_126_728), recoveryActions: [])
        XCTAssertEqual(observation.limitingReason, "allocatorBudget")
        XCTAssertEqual(receipt.reason, "allocatorBudget")
    }

    func testCriticalAndUnknownMeasurementsCannotUseTheWarningAdmissionPath() {
        let demand = WarningAdmissionReceipt.demand
        let critical = WarningAdmissionReceipt.snapshot(pressure: .critical)
        XCTAssertEqual(NativeMLXMemoryPlanner.plan(snapshot: critical, demand: demand,
            alreadyReclaimed: true), .insufficient(needed: 324_534_409, available: 0))
        XCTAssertNotEqual(NativeMLXMemoryPlanner.plan(snapshot: critical,
            demand: .init(additionalCacheBytes: 0, workspaceBytes: 0), alreadyReclaimed: true), .proceed)
        let unknown = WarningAdmissionReceipt.snapshot(pressure: .unknown)
        XCTAssertEqual(NativeMLXMemoryPlanner.plan(snapshot: unknown, demand: demand), .measurementUnavailable)
        var missingRecommendation = WarningAdmissionReceipt.snapshot()
        missingRecommendation.recommendedWorkingSetBytes = nil
        XCTAssertEqual(NativeMLXMemoryPlanner.plan(snapshot: missingRecommendation, demand: demand),
            .measurementUnavailable)
        var missingFootprint = WarningAdmissionReceipt.snapshot()
        missingFootprint.processFootprintBytes = nil
        XCTAssertEqual(NativeMLXMemoryPlanner.plan(snapshot: missingFootprint, demand: demand),
            .measurementUnavailable)
        let missingHost = NativeMLXMemoryPlanner.Snapshot(physicalBytes: 34_359_738_368,
            usedPhysicalBytes: nil, allocatorActiveBytes: 20_402_616_052, allocatorCacheBytes: 0,
            reserveBytes: 0, runtimeReserveBytes: 3_221_225_472,
            recommendedWorkingSetBytes: 26_800_603_136, processFootprintBytes: 20_640_136_696,
            pressure: .warning)
        XCTAssertEqual(NativeMLXMemoryPlanner.plan(snapshot: missingHost, demand: demand), .measurementUnavailable)
    }

    func testWarningSelectsTheLargestMeasuredFittingChunkInsteadOfBlanketWaiting() {
        func observation(_ pressure: NativeMLXMemoryPlanner.Pressure) -> NativeMLXMemoryPlanner.Snapshot {
            .init(physicalBytes: 10_000, usedPhysicalBytes: 8_000,
                allocatorActiveBytes: 6_000, allocatorCacheBytes: 2_000, reserveBytes: 0,
                recommendedWorkingSetBytes: 10_000, processFootprintBytes: 6_500, pressure: pressure)
        }
        for pressure in [NativeMLXMemoryPlanner.Pressure.normal, .warning] {
            let chunk = NativeMLXMemoryPlanner.selectChunk(maximumTokens: 512, snapshot: observation(pressure)) {
                .init(additionalCacheBytes: 100, workspaceBytes: UInt64($0) * 10)
            }
            XCTAssertEqual(chunk.tokens, 128)
            XCTAssertEqual(chunk.decision, .proceed)
        }
    }

    func testWarningReclamationRequiresActualFreshHeadroomRatherThanCreditingPoolBytes() {
        let demand = NativeMLXMemoryPlanner.Demand(additionalCacheBytes: 1_100, workspaceBytes: 1_100,
            reclaimableOwnedBytes: 100)
        let before = NativeMLXMemoryPlanner.Snapshot(physicalBytes: 10_000, usedPhysicalBytes: 8_000,
            allocatorActiveBytes: 6_000, allocatorCacheBytes: 500, reserveBytes: 0,
            recommendedWorkingSetBytes: 10_000, processFootprintBytes: 6_500, pressure: .warning)
        XCTAssertEqual(NativeMLXMemoryPlanner.plan(snapshot: before, demand: demand),
            .reclaim(needed: 2_200, available: 2_000))
        XCTAssertEqual(NativeMLXMemoryPlanner.plan(snapshot: before, demand: demand, alreadyReclaimed: true),
            .insufficient(needed: 2_200, available: 2_000))
        let after = NativeMLXMemoryPlanner.Snapshot(physicalBytes: 10_000, usedPhysicalBytes: 7_500,
            allocatorActiveBytes: 6_000, allocatorCacheBytes: 0, reserveBytes: 0,
            recommendedWorkingSetBytes: 10_000, processFootprintBytes: 6_500, pressure: .warning)
        XCTAssertEqual(NativeMLXMemoryPlanner.plan(snapshot: after, demand: demand, alreadyReclaimed: true), .proceed)
    }

    func testRepeatedPrefillAndDecodeBoundariesProceedOnUnchangedWarningWithoutPollingOrStateMutation() async throws {
        try await withDeterministicMemory(simulateBackoff: true) { [self] in
            let recurrent = MambaCache()
            recurrent[0] = MLXArray(Int32(73))
            recurrent[1] = MLXArray(Int32(9))
            let attention = KVCacheSimple()
            let entries = MLXArray.ones([1, 1, 9, 32], dtype: .float16)
            _ = attention.update(keys: entries, values: entries)
            var cache: [KVCache] = [recurrent, attention]
            eval(cache)
            let fingerprint = QwenStructuredContinuationPolicy.Fingerprint(system: "warning288 fixture",
                toolsSignature: "", thinkingEnabled: false, reasoningStrength: .none)
            let live = QwenContinuationBox(sessionID: UUID(), cache: cache,
                promptTokens: Array(1...9), fingerprint: fingerprint)
            let stateKey = LMOutput.Key<Int>("warning288.carried-state")
            var modelState = LMOutput.State()
            modelState[stateKey] = 91
            live.modelState = modelState
            let checkpoint = try MLXPromptCheckpoint(cache: cache, tokenCount: 9, state: modelState)
            live.checkpoint = checkpoint
            let identities = cache.map { ObjectIdentifier($0 as AnyObject) }
            let arrays = cache.flatMap(\.state).map { $0.asType(.float32).flattened().asArray(Float.self) }
            let recovery = MLXAgentMemoryRecovery(parameters: GenerateParameters(temperature: 0),
                supportsQuantization: false, fallbackBytesPerToken: 0, fallbackFixedBytes: 0,
                attentionHeads: 1, reserveBytes: 0, diagnostics: nil, managesQuantization: false)
            let stages: [NativeMLXMemoryPlanner.WorkspaceCalibration.Stage] = [.prefill, .decode, .prefill, .decode]
            let script = WarningAdmissionScript(expectedBoundaries: stages.count)
            try await MLXAgentMemoryRecovery.$snapshotProviderForTesting.withValue({ _ in script.snapshot() }) {
                try await MLXAgentMemoryRecovery.$eventForTesting.withValue({ name, _ in script.event(name) }) {
                    for stage in stages {
                        let admitted = try await recovery.prepareWhenAvailable(cache: &cache, live: live,
                            maximumTokens: stage == .prefill ? 4 : 1, stage: stage)
                        XCTAssertEqual(admitted, stage == .prefill ? 4 : 1)
                    }
                }
            }
            XCTAssertEqual(script.readCount, stages.count,
                "Each fitting warning boundary must admit its first measurement; the normal-pressure fuse must remain unused.")
            XCTAssertEqual(script.events, [], "Sufficient warning budgets must never enter memory polling or synthetic resume.")
            XCTAssertEqual(cache.map { ObjectIdentifier($0 as AnyObject) }, identities)
            XCTAssertEqual(cache.flatMap(\.state).map { $0.asType(.float32).flattened().asArray(Float.self) }, arrays)
            XCTAssertEqual(attention.offset, 9)
            XCTAssertEqual(live.modelState?[stateKey], 91)
            XCTAssertEqual(live.checkpoint?.tokenCount, 9)
            XCTAssertEqual(live.checkpoint?.state?[stateKey], 91)
            XCTAssertNil(recovery.failure)
            XCTAssertNil(recovery.effectiveBits)
        }
    }

    func testCriticalWaitResumesWhenPressureBecomesWarningWithoutWaitingForNormal() async throws {
        try await withDeterministicMemory(simulateBackoff: true) { [self] in
            let recurrent = MambaCache()
            recurrent[0] = MLXArray(Int32(73))
            recurrent[1] = MLXArray(Int32(9))
            var cache: [KVCache] = [recurrent]
            eval(cache)
            let fingerprint = QwenStructuredContinuationPolicy.Fingerprint(system: "warning288 recovery",
                toolsSignature: "", thinkingEnabled: false, reasoningStrength: .none)
            let live = QwenContinuationBox(sessionID: UUID(), cache: cache,
                promptTokens: Array(1...9), fingerprint: fingerprint)
            let stateKey = LMOutput.Key<Int>("warning288.recovered-state")
            var carriedState = LMOutput.State()
            carriedState[stateKey] = 91
            live.modelState = carriedState
            let script = WarningAdmissionScript(pressures: [.critical, .critical, .critical, .warning])
            let recovery = MLXAgentMemoryRecovery(parameters: GenerateParameters(temperature: 0),
                supportsQuantization: false, fallbackBytesPerToken: 0, fallbackFixedBytes: 0,
                attentionHeads: 1, reserveBytes: 0, diagnostics: nil, managesQuantization: false)
            let identity = ObjectIdentifier(recurrent)
            try await MLXAgentMemoryRecovery.$snapshotProviderForTesting.withValue({ _ in script.snapshot() }) {
                try await MLXAgentMemoryRecovery.$eventForTesting.withValue({ name, _ in script.event(name) }) {
                    let admitted = try await recovery.prepareWhenAvailable(cache: &cache, live: live,
                        maximumTokens: 1, stage: .decode)
                    XCTAssertEqual(admitted, 1)
                }
            }
            XCTAssertEqual(script.readCount, 4,
                "The fourth snapshot is sufficient warning; a fifth normal-pressure fuse must not be needed.")
            XCTAssertEqual(script.events, ["waiting", "resumed"])
            XCTAssertEqual(ObjectIdentifier(cache[0] as AnyObject), identity)
            XCTAssertEqual(recurrent[0]?.item(Int.self), 73)
            XCTAssertEqual(recurrent[1]?.item(Int.self), 9)
            XCTAssertEqual(live.modelState?[stateKey], 91)
            XCTAssertNil(recovery.failure)
        }
    }

    func testReserveOnlyShortfallRunsTheMinimumStepInsteadOfPolling() async throws {
        try await withDeterministicMemory(simulateBackoff: true) { [self] in
            let recurrent = MambaCache()
            recurrent[0] = MLXArray(Int32(73))
            recurrent[1] = MLXArray(Int32(9))
            var cache: [KVCache] = [recurrent]
            eval(cache)
            let fingerprint = QwenStructuredContinuationPolicy.Fingerprint(system: "reserve293 recovery",
                toolsSignature: "", thinkingEnabled: false, reasoningStrength: .none)
            let live = QwenContinuationBox(sessionID: UUID(), cache: cache,
                promptTokens: Array(1...9), fingerprint: fingerprint)
            let script = ReserveShortfallScript()
            let recovery = MLXAgentMemoryRecovery(parameters: GenerateParameters(temperature: 0),
                supportsQuantization: false, fallbackBytesPerToken: 0, fallbackFixedBytes: 0,
                attentionHeads: 1, reserveBytes: 0, diagnostics: nil, managesQuantization: false)
            try await MLXAgentMemoryRecovery.$snapshotProviderForTesting.withValue({ _ in script.snapshot() }) {
                try await MLXAgentMemoryRecovery.$eventForTesting.withValue({ name, _ in script.event(name) }) {
                    let admitted = try await recovery.prepareWhenAvailable(cache: &cache, live: live,
                        maximumTokens: 1, stage: .decode)
                    XCTAssertEqual(admitted, 1)
                }
            }
            XCTAssertEqual(script.events, [], "A shortfall that waiting cannot change must not enter memory polling")
            XCTAssertLessThanOrEqual(script.readCount, 6, "The fuse must remain unused")
            XCTAssertNil(recovery.failure)
        }
    }

    func testReserveOnlyShortfallTriesARefusedCheckpointOncePerPass() async throws {
        try await withDeterministicMemory(simulateBackoff: true) { [self] in
            // Qwen3.8 is hybrid: the checkpoint references attention but copies
            // the recurrent state, and only that copy is reclaimable.
            let attention = KVCacheSimple()
            let input = MLXArray((0..<(1 * 2 * 9 * 8)).map(Float.init)).reshaped([1, 2, 9, 8])
            _ = attention.update(keys: input, values: input)
            let recurrent = MambaCache()
            recurrent[0] = MLXArray(Int32(73))
            recurrent[1] = MLXArray(Int32(9))
            var cache: [KVCache] = [CacheList(recurrent, CacheList(attention))]
            eval(cache)
            let fingerprint = QwenStructuredContinuationPolicy.Fingerprint(system: "reserve293 checkpoint",
                toolsSignature: "", thinkingEnabled: false, reasoningStrength: .none)
            let live = QwenContinuationBox(sessionID: UUID(), cache: cache,
                promptTokens: Array(1...9), fingerprint: fingerprint)
            live.checkpoint = try MLXPromptCheckpoint(cache: cache, tokenCount: 9, state: nil)
            XCTAssertGreaterThan(try XCTUnwrap(live.checkpoint).retainedBytes, 0)
            let recovery = MLXAgentMemoryRecovery(parameters: GenerateParameters(temperature: 0),
                supportsQuantization: false, fallbackBytesPerToken: 0, fallbackFixedBytes: 0,
                attentionHeads: 1, reserveBytes: 0, diagnostics: nil, managesQuantization: false)
            let exports = ReserveShortfallScript()
            recovery.preserveCheckpoint = { _, _ in exports.event("export"); return false }
            // The fuse only ends an unexpected wait; three admitted steps read far fewer.
            let script = ReserveShortfallScript(fuseAfterReads: 60)
            try await MLXAgentMemoryRecovery.$snapshotProviderForTesting.withValue({ _ in script.snapshot() }) {
                try await MLXAgentMemoryRecovery.$eventForTesting.withValue({ name, _ in script.event(name) }) {
                    for _ in 0..<3 {
                        let admitted = try await recovery.prepareWhenAvailable(cache: &cache, live: live,
                            maximumTokens: 1, stage: .decode)
                        XCTAssertEqual(admitted, 1)
                    }
                }
            }
            XCTAssertEqual(script.events, [], "Reserve-only steps run without memory polling")
            XCTAssertLessThanOrEqual(script.readCount, 60, "The fuse must remain unused")
            XCTAssertEqual(exports.events, ["export"], "A checkpoint the disk refused is not exported again in the same pass")
            XCTAssertNotNil(live.checkpoint, "The refused checkpoint stays in RAM")
            XCTAssertNil(recovery.failure)
        }
    }
}
