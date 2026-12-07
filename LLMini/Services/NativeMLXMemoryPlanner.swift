import Foundation

/// Native MLX admission at an evaluated cache boundary. Weights, the live cache,
/// and every other live MLX array are already included in active usage. Only
/// the next allocation peak belongs in Demand; a load-time context is no credit.
enum NativeMLXMemoryPlanner {
    enum Pressure: String, Equatable, Sendable, Codable {
        case normal, warning, critical, unknown

        /// Warning is a pressure signal, not a measurement of the next
        /// allocation's capacity. It still requires both measured budgets,
        /// including execution reserve and simultaneous transient storage.
        var permitsBudgetedAllocation: Bool {
            self == .normal || self == .warning
        }
    }

    struct Snapshot: Equatable, Sendable, Codable {
        let physicalBytes: UInt64
        let usedPhysicalBytes: UInt64?
        let allocatorActiveBytes: UInt64
        let allocatorCacheBytes: UInt64
        /// The user's load-time reserve is recorded, not deducted a second
        /// time from runtime headroom after the model has been loaded.
        let reserveBytes: UInt64
        /// Execution workspace reserved inside Metal's recommendation. This
        /// is independent of the historical host-free load policy above.
        var runtimeReserveBytes: UInt64 = 0
        var recommendedWorkingSetBytes: UInt64? = nil
        var processFootprintBytes: UInt64? = nil
        var pressure: Pressure = .unknown
        var sampledAt: Date = Date()
        var swapUsedBytes: UInt64? = nil
        var compressorBytes: UInt64? = nil

        var hostHeadroomBytes: UInt64? {
            guard physicalBytes > 0, let usedPhysicalBytes,
                  usedPhysicalBytes <= physicalBytes else { return nil }
            return physicalBytes - usedPhysicalBytes
        }

        var legacyAvailableBytes: UInt64? {
            hostHeadroomBytes.map { $0 > reserveBytes ? $0 - reserveBytes : 0 }
        }

        var allocatorHeadroomBytes: UInt64? {
            guard let recommendedWorkingSetBytes, recommendedWorkingSetBytes > 0,
                  recommendedWorkingSetBytes <= physicalBytes else { return nil }
            let committed = allocatorActiveBytes.addingReportingOverflow(allocatorCacheBytes)
            guard !committed.overflow else { return nil }
            return recommendedWorkingSetBytes > committed.partialValue
                ? recommendedWorkingSetBytes - committed.partialValue : 0
        }

        var allocatorBaselineFits: Bool {
            guard let recommendedWorkingSetBytes else { return false }
            let committed = allocatorActiveBytes.addingReportingOverflow(allocatorCacheBytes)
            return !committed.overflow && committed.partialValue <= recommendedWorkingSetBytes
        }

        /// Both bounds are necessary. Metal's recommendation is not free RAM,
        /// and normal pressure does not grant unlimited allocator growth.
        var availableBytes: UInt64? {
            guard let host = hostHeadroomBytes, let allocator = allocatorHeadroomBytes,
                  let footprint = processFootprintBytes, footprint <= physicalBytes,
                  pressure != .unknown else { return nil }
            guard pressure.permitsBudgetedAllocation else { return 0 }
            return min(host, allocator)
        }

        var limitingReason: String {
            guard let host = hostHeadroomBytes else { return "hostMeasurementUnavailable" }
            guard let allocator = allocatorHeadroomBytes else { return "allocatorBudgetUnavailable" }
            guard let footprint = processFootprintBytes, footprint <= physicalBytes else {
                return "processMeasurementUnavailable"
            }
            switch pressure {
            case .unknown: return "pressureMeasurementUnavailable"
            case .critical: return "systemPressureCritical"
            case .normal, .warning: return host <= allocator ? "hostHeadroom" : "allocatorBudget"
            }
        }
    }

    struct Demand: Equatable, Sendable, Codable {
        /// Growth beyond actual allocated capacity, not the whole prompt cache.
        var additionalCacheBytes: UInt64
        /// Additional simultaneous scratch above the evaluated allocator state.
        var workspaceBytes: UInt64
        /// The part of workspace already covered by the execution reserve.
        /// Explicit attention matrices, cache growth and replacement storage
        /// remain outside this coverage unless the caller proves otherwise.
        var workspaceCoveredByRuntimeReserveBytes: UInt64 = 0
        /// Old storage retained while a replacement/conversion is evaluated.
        var transitionBytes: UInt64 = 0
        /// Optional owned snapshots that the caller can retire before retrying.
        var reclaimableOwnedBytes: UInt64 = 0

        var peakAdditionalBytes: UInt64 {
            add(add(additionalCacheBytes, workspaceBytes), transitionBytes)
        }

        /// Compare against raw Metal headroom instead of subtracting the
        /// reserve from headroom and clamping at zero. The latter can admit a
        /// zero incremental demand when the baseline already exceeds its
        /// reserved ceiling. Host admission still uses peakAdditionalBytes.
        func metalPeakAdditionalBytes(runtimeReserveBytes: UInt64) -> UInt64 {
            let covered = min(workspaceCoveredByRuntimeReserveBytes, workspaceBytes, runtimeReserveBytes)
            return add(peakAdditionalBytes, runtimeReserveBytes - covered)
        }
    }

    enum Decision: Equatable, Sendable, Codable {
        case proceed
        /// This is permission to attempt reclamation, never a promise that all
        /// allocator bytes are resident physical pages. Remeasure afterwards.
        case reclaim(needed: UInt64, available: UInt64)
        case insufficient(needed: UInt64, available: UInt64)
        case measurementUnavailable
    }

    static func plan(snapshot: Snapshot, demand: Demand, alreadyReclaimed: Bool = false) -> Decision {
        let hostNeeded = demand.peakAdditionalBytes
        let metalNeeded = demand.metalPeakAdditionalBytes(runtimeReserveBytes: snapshot.runtimeReserveBytes)
        guard let available = snapshot.availableBytes,
              let hostAvailable = snapshot.hostHeadroomBytes,
              let metalAvailable = snapshot.allocatorHeadroomBytes else { return .measurementUnavailable }
        // Saturation denotes unrepresentable demand, never a fit even for an
        // artificial UInt64.max machine supplied by a caller or fixture.
        if hostNeeded == .max || metalNeeded == .max {
            return .insufficient(needed: .max, available: available)
        }
        if snapshot.pressure.permitsBudgetedAllocation, snapshot.allocatorBaselineFits,
           hostNeeded <= hostAvailable, metalNeeded <= metalAvailable { return .proceed }
        // Report the actual failing constraint: the Metal requirement includes
        // its uncovered execution reserve, while the host requirement does not.
        let needed: UInt64
        let refusedAvailable: UInt64
        if !snapshot.pressure.permitsBudgetedAllocation {
            needed = hostNeeded
            refusedAvailable = 0
        } else if !snapshot.allocatorBaselineFits || metalNeeded > metalAvailable {
            needed = metalNeeded
            refusedAvailable = metalAvailable
        } else {
            needed = hostNeeded
            refusedAvailable = hostAvailable
        }
        if !alreadyReclaimed,
           add(snapshot.allocatorCacheBytes, demand.reclaimableOwnedBytes) > 0 {
            return .reclaim(needed: needed, available: refusedAvailable)
        }
        return .insufficient(needed: needed, available: refusedAvailable)
    }

    /// The cache's actual capacity can cover several further tokens. A cold
    /// cache has capacity zero even when the model was admitted for 32K tokens.
    struct CacheAllocation: Equatable, Sendable {
        let bytesPerToken: UInt64
        let currentTokens: Int
        let capacityTokens: Int
        let allocationStepTokens: Int

        init(bytesPerToken: UInt64, currentTokens: Int, capacityTokens: Int,
             allocationStepTokens: Int = 256) {
            self.bytesPerToken = bytesPerToken
            self.currentTokens = max(0, currentTokens)
            self.capacityTokens = max(0, capacityTokens)
            self.allocationStepTokens = max(1, allocationStepTokens)
        }

        func growth(additionalTokens: Int) -> Demand {
            let target = add(UInt64(currentTokens), UInt64(max(0, additionalTokens)))
            let capacity = UInt64(capacityTokens)
            guard target > capacity else {
                return Demand(additionalCacheBytes: 0, workspaceBytes: 0)
            }
            // Both ordinary and quantized SDK caches append a rounded NEW
            // chunk. A partial prefix is trimmed first; an aligned prefix can
            // retain spare capacity left by a rewind. Rounding the final token
            // count alone underestimates partial capacities after conversion.
            let step = UInt64(allocationStepTokens)
            let prefix = currentTokens % allocationStepTokens == 0
                ? max(capacity, UInt64(currentTokens)) : UInt64(currentTokens)
            let roundedNew = multiply(ceilingDivide(UInt64(max(0, additionalTokens)), by: step), step)
            let newCapacity = add(prefix, roundedNew)
            let growth = multiply(newCapacity > capacity ? newCapacity - capacity : 0, bytesPerToken)
            return Demand(additionalCacheBytes: growth, workspaceBytes: 0,
                          transitionBytes: multiply(capacity, bytesPerToken))
        }
    }

    /// Layer updates are sequential. Their net growth accumulates, but the old
    /// storage needed during a single replacement is the largest layer, not a
    /// second copy of the entire model's live attention cache.
    static func cacheGrowth(_ allocations: [CacheAllocation], additionalTokens: Int) -> Demand {
        allocations.reduce(into: Demand(additionalCacheBytes: 0, workspaceBytes: 0)) { total, cache in
            let next = cache.growth(additionalTokens: additionalTokens)
            total.additionalCacheBytes = add(total.additionalCacheBytes, next.additionalCacheBytes)
            total.transitionBytes = max(total.transitionBytes, next.transitionBytes)
        }
    }

    /// Packed weights plus per-group scales and biases. Returning nil for an
    /// unsupported layout prevents pretending every cache can be quantized.
    static func quantizedStorageBytes(elementCount: UInt64, bits: Int, groupSize: Int,
                                      metadataScalarBytes: UInt64 = 2) -> UInt64? {
        guard [2, 3, 4, 5, 6, 8].contains(bits), [32, 64, 128].contains(groupSize),
              metadataScalarBytes > 0 else { return nil }
        let groups = ceilingDivide(elementCount, by: UInt64(groupSize))
        // Quantization packs into UInt32 words. Round partial groups upwards.
        let packedPerGroup = multiply(ceilingDivide(multiply(UInt64(groupSize), UInt64(bits)), by: 32), 4)
        return multiply(groups, add(packedPerGroup, multiply(metadataScalarBytes, 2)))
    }

    /// Quantized attention uses an explicit [heads, query, key] score matrix;
    /// unlike fused attention its temporary peak grows with the prefill chunk.
    /// The caller adds its non-attention transformer workspace separately.
    static func quantizedAttentionWorkspaceBytes(heads: UInt64, keyTokens: Int, queryTokens: Int,
                                                scalarBytes: UInt64 = 4,
                                                simultaneousBuffers: UInt64 = 3) -> UInt64 {
        multiply(multiply(multiply(multiply(heads, UInt64(max(0, keyTokens))),
                                   UInt64(max(0, queryTokens))), scalarBytes), simultaneousBuffers)
    }

    /// The pinned Metal inference backend has two fused SDPA paths. Its
    /// vector kernel supports D=256, but its full prefill kernel does not.
    /// Unsupported or unknown geometry materializes [heads, query, key].
    /// Account for input/output score buffers even when donation usually
    /// removes one, the causal bool mask, scaled queries/output and indices.
    /// The caller also charges its transformer workspace. In particular that
    /// charge must cover linear tensors whose head dimensions are unknown.
    static func floatingAttentionWorkspaceBytes(heads: UInt64, keyTokens: Int, queryTokens: Int,
                                                headDimension: Int?, valueHeadDimension: Int?,
                                                kvHeads: UInt64?, scalarBytes: UInt64 = 4) -> UInt64 {
        guard keyTokens > 0, queryTokens > 0 else { return 0 }
        let keys = UInt64(keyTokens), queries = UInt64(queryTokens)
        if let headDimension, let valueHeadDimension,
           headDimension == valueHeadDimension, queryTokens <= keyTokens {
            // All ordinary inference mask modes supported by the native
            // callers are accepted by full SDPA; causal requires Q <= K.
            if queryTokens > 8, [64, 80, 128].contains(headDimension) { return 0 }
            if queryTokens <= 8, [64, 96, 128, 256].contains(headDimension),
               let kvHeads, kvHeads > 0, heads >= kvHeads, heads % kvHeads == 0,
               multiply(queries, heads / kvHeads) <= 32 { return 0 }
        }
        let scores = multiply(multiply(multiply(heads, queries), keys), multiply(max(1, scalarBytes), 2))
        let causalMask = multiply(queries, keys)
        let dimensions = add(UInt64(max(0, headDimension ?? 0)), UInt64(max(0, valueHeadDimension ?? 0)))
        let linearTensors = multiply(multiply(multiply(heads, queries), dimensions), max(1, scalarBytes))
        let indices = multiply(add(queries, keys), 4)
        return add(add(scores, causalMask), add(linearTensors, indices))
    }

    /// Qwen4's sparse attention, from its config. While every key fits the
    /// token budget a query attends all of them as ordinary causal attention.
    /// Beyond it, an indexer scores the cache's blocks of `compressRatio` keys
    /// and each query reads only `tokenBudget / compressRatio` picked blocks
    /// plus its own block, by index, without a score matrix over all keys.
    struct SparseAttention: Hashable, Sendable {
        let tokenBudget: Int
        let compressRatio: Int
        let indexerHeads: Int

        init?(tokenBudget: Int, compressRatio: Int, indexerHeads: Int) {
            guard tokenBudget > 0, compressRatio > 0, tokenBudget >= compressRatio, indexerHeads > 0 else { return nil }
            self.tokenBudget = tokenBudget
            self.compressRatio = compressRatio
            self.indexerHeads = indexerHeads
        }

        /// Keys one query reads; charged as if it built their score matrix,
        /// which also covers the selection's index and mask tensors.
        func attendedKeyTokens(_ keyTokens: Int) -> Int {
            guard keyTokens > tokenBudget else { return keyTokens }
            return min(keyTokens, (tokenBudget / compressRatio + 1) * compressRatio)
        }

        /// The indexer's float32 block scores per head and their ReLU, then
        /// the head sum, its mask, negation and partition indices.
        func indexerWorkspaceBytes(keyTokens: Int, queryTokens: Int) -> UInt64 {
            guard keyTokens > tokenBudget, queryTokens > 0 else { return 0 }
            let blocks = UInt64(keyTokens / compressRatio)
            return multiply(multiply(UInt64(queryTokens), blocks), multiply(4, add(multiply(2, UInt64(indexerHeads)), 4)))
        }
    }

    struct ChunkPlan: Equatable, Sendable {
        let tokens: Int
        let demand: Demand
        let decision: Decision
    }

    /// Prefer a chunk that fits now before asking the owner to reclaim memory.
    /// Every candidate is a strict reduction and one token is the final choice.
    static func selectChunk(maximumTokens: Int, snapshot: Snapshot, alreadyReclaimed: Bool = false,
                            demandForTokens: (Int) -> Demand) -> ChunkPlan {
        let candidates = chunkCandidates(maximumTokens: maximumTokens)
        var smallest: ChunkPlan?
        var reclaimable: ChunkPlan?
        for tokens in candidates {
            let demand = demandForTokens(tokens)
            let decision = plan(snapshot: snapshot, demand: demand, alreadyReclaimed: alreadyReclaimed)
            let candidate = ChunkPlan(tokens: tokens, demand: demand, decision: decision)
            if decision == .proceed { return candidate }
            if case .reclaim = decision { reclaimable = candidate }
            smallest = candidate
        }
        // The smallest chunk leaves the largest headroom for the retry. The
        // caller performs at most one reclamation per measured boundary.
        return reclaimable ?? smallest!
    }

    /// Upper bound for a step admitted without the execution reserve; it
    /// matches the prefill chunk used once the KV cache is compressed.
    static let reserveExhaustedChunkTokens = 32

    /// For the minimum-step recheck only: chunk shrinking, KV compression and
    /// reclamation have run, and in this process nothing else shrinks the
    /// allocator while the step waits. When the execution reserve is all that
    /// no longer fits under Metal's recommendation, waiting cannot reclaim it.
    /// Admit a bounded chunk whose measured demand fits Metal's recommendation and
    /// free RAM; pressure and host headroom still decide.
    static func selectReserveExhaustedChunk(maximumTokens: Int, snapshot: Snapshot,
                                            demandForTokens: (Int) -> Demand) -> ChunkPlan? {
        guard snapshot.availableBytes != nil, snapshot.pressure.permitsBudgetedAllocation,
              snapshot.allocatorBaselineFits,
              let host = snapshot.hostHeadroomBytes,
              let metal = snapshot.allocatorHeadroomBytes else { return nil }
        for tokens in chunkCandidates(maximumTokens: min(maximumTokens, reserveExhaustedChunkTokens)) {
            let demand = demandForTokens(tokens)
            let needed = demand.peakAdditionalBytes
            if needed != .max, needed <= host, needed <= metal {
                return ChunkPlan(tokens: tokens, demand: demand, decision: .proceed)
            }
        }
        return nil
    }

    static func chunkCandidates(maximumTokens: Int) -> [Int] {
        var result = [max(1, maximumTokens)]
        while let last = result.last, last > 1 { result.append(max(1, last / 2)) }
        return result
    }

    /// Recovery belongs to one pending inference boundary, not a new Agent run.
    /// A changed memory reading cannot reset these attempts and create a loop.
    struct RecoveryState: Equatable, Sendable {
        private(set) var reclaimed = false
        private(set) var quantized = false
        mutating func takeReclamation() -> Bool {
            guard !reclaimed else { return false }
            reclaimed = true
            return true
        }
        mutating func takeQuantization() -> Bool {
            guard !quantized else { return false }
            quantized = true
            return true
        }
    }

    struct DecisionReceipt: Equatable, Sendable, Codable {
        let stage: String
        let pendingTokens: Int
        let cacheTokens: Int
        let effectiveKVBits: Int?
        let snapshot: Snapshot
        let demand: Demand
        let decision: Decision
        let recoveryActions: [String]

        var reason: String {
            guard snapshot.pressure.permitsBudgetedAllocation, snapshot.availableBytes != nil,
                  let allocator = snapshot.allocatorHeadroomBytes else { return snapshot.limitingReason }
            if !snapshot.allocatorBaselineFits
                || demand.metalPeakAdditionalBytes(runtimeReserveBytes: snapshot.runtimeReserveBytes) > allocator {
                return "allocatorBudget"
            }
            return snapshot.limitingReason
        }
    }

    /// Measurements are made by the sole inference owner around evaluated
    /// production operations. They can increase an existing conservative bound;
    /// an observed peak alone cannot prove a lower bound for unseen geometry.
    struct WorkspaceCalibration: Equatable, Sendable {
        enum Stage: String, Hashable, Sendable, Codable { case prefill, decode, speculativeDecode, conversion }
        struct Key: Hashable, Sendable, Codable {
            let stage: Stage
            let effectiveKVBits: Int?
            let groupSize: Int
            let queryTokens: Int
        }
        struct Sample: Equatable, Sendable, Codable {
            let key: Key
            let queryTokens: Int
            let keyTokens: Int
            let baselineActiveBytes: UInt64
            let peakActiveBytes: UInt64
            let endingActiveBytes: UInt64
            let cacheGrowthBytes: UInt64
            let transitionBytes: UInt64
            let measuredPersistentGrowthBytes: UInt64
            let workspaceResidualBytes: UInt64
        }
        struct Profile: Equatable, Sendable, Codable {
            var sampleCount: UInt64
            var maximumWorkspaceResidualBytes: UInt64
            var maximumPeakIncrementBytes: UInt64
            var minimumKeyTokens: Int
            var maximumKeyTokens: Int
            var maximumQueryTokens: Int
        }
        private(set) var profiles: [Key: Profile] = [:]

        @discardableResult
        mutating func record(stage: Stage, effectiveKVBits: Int?, groupSize: Int,
                             queryTokens: Int, keyTokens: Int,
                             baselineActiveBytes: UInt64, peakActiveBytes: UInt64,
                             endingActiveBytes: UInt64, cacheGrowthBytes: UInt64,
                             transitionBytes: UInt64) -> Sample? {
            guard queryTokens > 0, keyTokens >= queryTokens, groupSize > 0,
                  effectiveKVBits == nil || [2, 3, 4, 5, 6, 8].contains(effectiveKVBits!),
                  peakActiveBytes >= baselineActiveBytes, peakActiveBytes >= endingActiveBytes else { return nil }
            let accounted = cacheGrowthBytes.addingReportingOverflow(transitionBytes)
            guard !accounted.overflow else { return nil }
            let increment = peakActiveBytes - baselineActiveBytes
            let persistentGrowth = endingActiveBytes > baselineActiveBytes
                ? endingActiveBytes - baselineActiveBytes : 0
            // Predicted resize/transition bytes are not measurements. Deduct
            // only observed retained growth so an overestimated replacement
            // cannot hide real scratch later needed on a no-resize boundary.
            let residual = increment > persistentGrowth ? increment - persistentGrowth : 0
            let key = Key(stage: stage, effectiveKVBits: effectiveKVBits, groupSize: groupSize,
                queryTokens: queryTokens)
            // Group sizes are supplied by runtime capability detection. Bound
            // telemetry if a custom implementation invents unbounded variants.
            guard profiles[key] != nil || profiles.count < 64 else { return nil }
            var profile = profiles[key] ?? Profile(sampleCount: 0,
                maximumWorkspaceResidualBytes: 0, maximumPeakIncrementBytes: 0,
                minimumKeyTokens: keyTokens, maximumKeyTokens: keyTokens,
                maximumQueryTokens: queryTokens)
            profile.sampleCount = add(profile.sampleCount, 1)
            profile.maximumWorkspaceResidualBytes = max(profile.maximumWorkspaceResidualBytes, residual)
            profile.maximumPeakIncrementBytes = max(profile.maximumPeakIncrementBytes, increment)
            profile.minimumKeyTokens = min(profile.minimumKeyTokens, keyTokens)
            profile.maximumKeyTokens = max(profile.maximumKeyTokens, keyTokens)
            profile.maximumQueryTokens = max(profile.maximumQueryTokens, queryTokens)
            profiles[key] = profile
            return Sample(key: key, queryTokens: queryTokens, keyTokens: keyTokens,
                baselineActiveBytes: baselineActiveBytes, peakActiveBytes: peakActiveBytes,
                endingActiveBytes: endingActiveBytes, cacheGrowthBytes: cacheGrowthBytes,
                transitionBytes: transitionBytes, measuredPersistentGrowthBytes: persistentGrowth,
                workspaceResidualBytes: residual)
        }

        func workspaceBytes(bootstrapBytes: UInt64, stage: Stage,
                            effectiveKVBits: Int?, groupSize: Int, queryTokens: Int,
                            separatelyBudgetedTransientBytes: UInt64 = 0) -> UInt64 {
            // A large measured piece must not force its peak onto a smaller
            // retry. Each exact query length keeps its own bootstrap and peak.
            let key = Key(stage: stage, effectiveKVBits: effectiveKVBits, groupSize: groupSize,
                queryTokens: queryTokens)
            let measured = profiles[key]?.maximumWorkspaceResidualBytes ?? 0
            // A speculative sample includes copy-on-write snapshot storage.
            // Admission already charges that storage separately: the combined
            // allowance must cover both the estimated snapshot + bootstrap and
            // the measured total transient peak, without adding the copy twice.
            let uncovered = measured > separatelyBudgetedTransientBytes
                ? measured - separatelyBudgetedTransientBytes : 0
            return max(bootstrapBytes, uncovered)
        }
    }

    private static func ceilingDivide(_ value: UInt64, by divisor: UInt64) -> UInt64 {
        value / divisor + (value % divisor == 0 ? 0 : 1)
    }
    private static func add(_ a: UInt64, _ b: UInt64) -> UInt64 {
        let result = a.addingReportingOverflow(b)
        return result.overflow ? .max : result.partialValue
    }
    private static func multiply(_ a: UInt64, _ b: UInt64) -> UInt64 {
        let result = a.multipliedReportingOverflow(by: b)
        return result.overflow ? .max : result.partialValue
    }
}
