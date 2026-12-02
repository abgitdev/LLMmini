// Local item11 draft. Admission is mandatory in engines constructed with a bridge.
import Foundation
import Metal
import MLX

private struct ManagedWiredLimitPolicy: WiredMemoryPolicy, Hashable, Sendable {
    let identifier: UUID
    let maximumBytes: Int
    func limit(baseline: Int, activeSizes: [Int]) -> Int { maximumBytes }
}

@MainActor
final class ManagedModelMemoryLease {
    let residency: ModelRuntimeAdmissionLedger.Residency
    let plan: ManagedModelMemoryPlan
    let input: ManagedModelInputLease
    fileprivate let engineID: UUID
    fileprivate var nativeLoadStarted = false
    fileprivate var preparationCount = 0
    fileprivate var generationActive = false
    fileprivate var operation: ModelRuntimeAdmissionLedger.Operation?
    fileprivate init(residency: ModelRuntimeAdmissionLedger.Residency,
                     plan: ManagedModelMemoryPlan, engineID: UUID) {
        self.residency = residency; self.plan = plan; self.engineID = engineID
        input = ManagedModelInputLease(budget: plan.input)
    }
}

/// Immutable engine-slot binding, including all automatic recovery loads.
@MainActor
final class ManagedModelMemoryBridge {
    private let owner: ManagedModelMemoryOwner
    let slot: ModelRuntimeAdmissionLedger.Slot
    private var boundEngineID: UUID?
    fileprivate init(owner: ManagedModelMemoryOwner, slot: ModelRuntimeAdmissionLedger.Slot) {
        self.owner = owner; self.slot = slot
    }
    var isComparisonMode: Bool { owner.isComparisonMode }
    var isAccountedModelMode: Bool { owner.isAccountedModelMode }
    var isRetrievalTextMode: Bool { owner.isRetrievalTextMode }
    var sharedCacheLimitBytes: Int { owner.sharedCacheBytes }
    func validateMode(lease: ManagedModelMemoryLease?) throws {
        if owner.isAccountedModelMode {
            guard let lease, boundEngineID == lease.engineID, slot == lease.residency.slot else {
                throw ManagedModelMemoryError.staleLease
            }
            try owner.validate(lease)
        } else {
            guard slot == .primary, lease == nil, owner.permitsLegacyPrimaryEntry else { throw ManagedModelMemoryError.staleLease }
        }
    }
    /// Nil is permitted only by the explicit primary-exclusive mode. It is not
    /// a fallback from a failed shared admission.
    func prepare(inspection: ModelPackageInspection, fingerprint: String,
                 engineID: UUID) async throws -> ManagedModelMemoryLease? {
        if let boundEngineID, boundEngineID != engineID { throw ManagedModelMemoryError.staleLease }
        boundEngineID = engineID
        if !owner.isAccountedModelMode {
            guard slot == .primary, owner.permitsLegacyPrimaryEntry else { throw ManagedModelMemoryError.staleLease }
            return nil
        }
        return try await owner.prepare(slot: slot, inspection: inspection,
            fingerprint: fingerprint, engineID: engineID)
    }
    func validate(_ lease: ManagedModelMemoryLease, outputTokens: Int?) throws {
        try validateMode(lease: lease)
        try lease.plan.input.validateOutput(outputTokens)
    }
    func beginNativeLoad(_ lease: ManagedModelMemoryLease) throws {
        try owner.validate(lease, requiresResident: false)
        guard boundEngineID == lease.engineID else { throw ManagedModelMemoryError.staleLease }
        lease.nativeLoadStarted = true
    }
    func completeLoadAfterJoin(_ lease: ManagedModelMemoryLease, measuredWeightBytes: UInt64) throws {
        try owner.completeLoadAfterJoin(lease, measuredWeightBytes: measuredWeightBytes)
    }
    func beginPreparation(_ lease: ManagedModelMemoryLease) throws {
        try validateMode(lease: lease)
        try owner.checkGenerationHeadroom()
        lease.preparationCount += 1
    }
    func endPreparation(_ lease: ManagedModelMemoryLease) {
        precondition(lease.preparationCount > 0)
        lease.preparationCount -= 1
    }
    func beginGeneration(_ lease: ManagedModelMemoryLease, chat: ChatRuntimeIdentity,
                         outputTokens: Int?) throws {
        try validate(lease, outputTokens: outputTokens)
        try owner.beginGeneration(lease, chat: chat)
    }
    func finishGenerationAfterJoin(_ lease: ManagedModelMemoryLease) throws {
        guard lease.preparationCount == 0 else { throw ManagedModelMemoryError.staleLease }
        if let operation = lease.operation { try owner.ledger.finishGenerationAfterJoin(operation) }
        lease.operation = nil
        lease.generationActive = false
    }
    func releaseAfterNativeJoin(_ lease: ManagedModelMemoryLease) async throws {
        guard boundEngineID == lease.engineID else { throw ManagedModelMemoryError.staleLease }
        try await owner.releaseAfterJoin(lease)
    }
    func requestCacheClear() {
        if owner.isAccountedModelMode || owner.hasReservations { owner.requestCacheClear() }
        else if slot == .primary, owner.permitsLegacyPrimaryEntry { Memory.clearCache() }
    }
}


@MainActor
private final class ManagedEncoderLease {
    let token: KnowledgeEncoderReservation
    let residency: ModelRuntimeAdmissionLedger.AuxiliaryResidency
    let package: KnowledgeEmbeddingPackage
    let budget: KnowledgeEncoderBudget
    let purpose: KnowledgeEncoderPurpose
    var nativeLoadStarted = false
    var operation: ModelRuntimeAdmissionLedger.AuxiliaryOperation?
    var cancelled = false
    init(token: KnowledgeEncoderReservation, residency: ModelRuntimeAdmissionLedger.AuxiliaryResidency,
         package: KnowledgeEmbeddingPackage, budget: KnowledgeEncoderBudget, purpose: KnowledgeEncoderPurpose) {
        self.token = token; self.residency = residency; self.package = package
        self.budget = budget; self.purpose = purpose
    }
}

/// The app can obtain this adapter exactly once from its actual shared owner.
/// No default or synthetic encoder admission is used by the concrete service.
@MainActor
final class ManagedEncoderMemoryBridge: KnowledgeEncoderAdmission {
    private let owner: ManagedModelMemoryOwner
    fileprivate init(owner: ManagedModelMemoryOwner) { self.owner = owner }
    func reserve(package: KnowledgeEmbeddingPackage, budget: KnowledgeEncoderBudget,
                 purpose: KnowledgeEncoderPurpose) async throws -> KnowledgeEncoderReservation {
        try await owner.prepareEncoder(package: package, budget: budget, purpose: purpose)
    }
    func beginNativeLoad(_ token: KnowledgeEncoderReservation) throws {
        try owner.beginEncoderNativeLoad(token)
    }
    func completeLoadAfterJoin(_ token: KnowledgeEncoderReservation, measuredWeightBytes: UInt64) throws {
        try owner.completeEncoderLoadAfterJoin(token, measuredWeightBytes: measuredWeightBytes)
    }
    func beginQuery(_ token: KnowledgeEncoderReservation) throws { try owner.beginEncoderQuery(token) }
    func finishQueryAfterJoin(_ token: KnowledgeEncoderReservation) throws { try owner.finishEncoderQueryAfterJoin(token) }
    func releaseAfterNativeJoin(_ token: KnowledgeEncoderReservation) async throws {
        try await owner.releaseEncoderAfterNativeJoin(token)
    }
}

@MainActor
final class ManagedModelMemoryOwner {
    typealias Slot = ModelRuntimeAdmissionLedger.Slot
    let ledger = ModelRuntimeAdmissionLedger()
    let sharedCacheBytes: Int
    private let physicalBytes: UInt64
    private let maximumOwnedBytes: UInt64
    private let systemReserveBytes: UInt64
    private let policy: ManagedWiredLimitPolicy
    private let usedPhysicalBytes: () -> UInt64?
    private weak var chatAccess: (any ChatRuntimeAccess)?
    var cancelOwnedRunsForPressure: (@MainActor () -> Void)?
    var cancelEncoderForPressure: (@MainActor () -> Void)?
    enum Mode: Equatable { case exclusiveLegacy, comparison, retrievalText }
    private(set) var mode: Mode = .exclusiveLegacy
    private let encoderOwnerID = UUID()
    private var issuedEncoderBridge = false
    private var encoderLease: ManagedEncoderLease?
    private var retrievalEncoderPackage: KnowledgeEmbeddingPackage?
    private var retrievalEncoderKey: ModelRuntimeAdmissionLedger.ModelKey?
    private var issuedSlots: Set<Slot> = []
    private var leases: [Slot: ManagedModelMemoryLease] = [:]
    private var plannedModels: [Slot: (identifier: String, configuration: String)]?
    /// The shared context chosen when the mode began; every load in the mode
    /// reads its plan at exactly this size.
    private(set) var plannedSequenceTokens = ManagedModelMemoryPlan.standardSequenceTokens
    private var wiredTicket: WiredMemoryTicket?
    private var wiredTransitionInFlight = false
    private var pressureSource: DispatchSourceMemoryPressure?
    var memoryPressureDidChange: (@MainActor (Bool) -> Void)?
    private(set) var hasMemoryPressure = false
    var requireResourceAdmission: @MainActor () throws -> Void = {}
    var isComparisonMode: Bool { mode == .comparison }
    var isRetrievalTextMode: Bool { mode == .retrievalText }
    var isAccountedModelMode: Bool { mode != .exclusiveLegacy }
    var permitsLegacyPrimaryEntry: Bool { mode == .exclusiveLegacy && !ledger.hasAuxiliaryReservation && encoderLease == nil }
    var hasReservations: Bool { !leases.isEmpty || encoderLease != nil || ledger.hasAuxiliaryReservation || wiredTicket != nil || wiredTransitionInFlight }

    init(physicalBytes: UInt64 = HostMemory.physicalBytes,
         recommendedWorkingSetBytes: UInt64? = HostMemory.recommendedWorkingSetBytes,
         usedPhysicalBytes: @escaping () -> UInt64? = { SystemMemoryMetrics.usedPhysicalBytes() },
         chatAccess: (any ChatRuntimeAccess)? = nil) throws {
        let reserve = max(8 * ManagedModelMemoryPlan.gib, physicalBytes / 4)
            + KnowledgeStorageQuota.retainedAndStagingAllowanceBytes
        let cache = MLXBufferCachePolicy.limitBytes(physicalMemory: physicalBytes)
        // Lack of a dual budget disables comparison, never ordinary primary
        // inference. Existing single-model architecture/memory policy survives.
        let usable = physicalBytes > reserve ? physicalBytes - reserve : 0
        let upper = min(usable, recommendedWorkingSetBytes ?? 0)
        self.physicalBytes = physicalBytes; systemReserveBytes = reserve
        sharedCacheBytes = cache
        maximumOwnedBytes = upper > UInt64(cache) && upper <= UInt64(Int.max)
            ? upper - UInt64(cache) : 0
        self.usedPhysicalBytes = usedPhysicalBytes
        self.chatAccess = chatAccess
        policy = ManagedWiredLimitPolicy(identifier: UUID(), maximumBytes: max(1, Int(clamping: upper)))
    }
    func bridge(for slot: Slot) throws -> ManagedModelMemoryBridge {
        guard issuedSlots.insert(slot).inserted else { throw ManagedModelMemoryError.staleLease }
        return ManagedModelMemoryBridge(owner: self, slot: slot)
    }
    /// App owner additionally proves both actual engines and supervisors fully
    /// unloaded and idle. No native call or saved-chat mutation occurs here.
    func enterComparisonMode(models: [Slot: DiscoveredModel]) throws {
        guard mode == .exclusiveLegacy, !hasReservations, models.count == 2,
              let left = models[.primary], let right = models[.secondary], left.id != right.id else {
            throw ManagedModelMemoryError.staleLease
        }
        // The standard size keeps its original errors; larger ones are tried
        // first and skipped when they do not fit or exceed a model's window.
        func fitting(_ tokens: Int) throws -> [Slot: ManagedModelMemoryPlan]? {
            let plans = try models.mapValues { try ManagedModelMemoryPlan.precheck(model: $0, sequenceTokens: tokens) }
            var combined: UInt64 = 0
            for plan in plans.values {
                guard let bytes = try plan.budget().generationReservationBytes else {
                    throw ManagedModelMemoryError.invalidBudget
                }
                let next = combined.addingReportingOverflow(bytes)
                guard !next.overflow else { throw ManagedModelMemoryError.invalidBudget }
                combined = next.partialValue
            }
            return maximumOwnedBytes > 0 && combined <= maximumOwnedBytes ? plans : nil
        }
        var chosen: (tokens: Int, plans: [Slot: ManagedModelMemoryPlan])?
        for tokens in ManagedModelMemoryPlan.sequenceSteps where tokens > ManagedModelMemoryPlan.standardSequenceTokens {
            if let plans = try? fitting(tokens) { chosen = (tokens, plans); break }
        }
        if chosen == nil {
            guard let plans = try fitting(ManagedModelMemoryPlan.standardSequenceTokens) else {
                throw ManagedModelMemoryError.memoryUnavailable
            }
            chosen = (ManagedModelMemoryPlan.standardSequenceTokens, plans)
        }
        let plans = chosen!.plans
        try requireFreeHeadroom(additional: 0)
        plannedSequenceTokens = chosen!.tokens
        // Exact dictionary keys, never model-name or enumeration-order pairing.
        plannedModels = Dictionary(uniqueKeysWithValues: models.map { slot, model in
            (slot, (model.id, plans[slot]!.configurationFingerprint))
        })
        mode = .comparison
    }
    func leaveComparisonMode() throws {
        guard mode == .comparison, !hasReservations else { throw ManagedModelMemoryError.staleLease }
        plannedModels = nil; mode = .exclusiveLegacy
        plannedSequenceTokens = ManagedModelMemoryPlan.standardSequenceTokens
    }
    func validatePlannedModel(slot: Slot, modelIdentifier: String) throws {
        if let expected = plannedModels {
            guard expected[slot]?.identifier == modelIdentifier else { throw ManagedModelMemoryError.staleLease }
        } else if slot != .primary { throw ManagedModelMemoryError.staleLease }
    }
    func startPressureMonitoring() {
        guard pressureSource == nil else { return }
        let source = DispatchSource.makeMemoryPressureSource(eventMask: [.normal, .warning, .critical], queue: .main)
        source.setEventHandler { [weak self, weak source] in
            guard let source else { return }
            let pressure = source.data.contains(.warning) || source.data.contains(.critical)
            Task { @MainActor [weak self] in self?.noteMemoryPressure(pressure) }
        }
        pressureSource = source
        source.resume()
    }
    func stopPressureMonitoringAfterJoin() {
        precondition(!hasReservations)
        pressureSource?.cancel()
        pressureSource = nil
    }
    func noteMemoryPressure(_ value: Bool) {
        hasMemoryPressure = value
        memoryPressureDidChange?(value)
        if value, isAccountedModelMode {
            for lease in leases.values {
                if let operation = lease.operation { _ = try? ledger.requestCancellation(operation) }
            }
            // Cooperative Stop only. Native handles, task joins and both
            // reservations remain owned until their normal cleanup boundaries.
            if let encoderLease {
                encoderLease.cancelled = true
                if let operation = encoderLease.operation { _ = try? ledger.requestAuxiliaryCancellation(operation) }
            }
            cancelOwnedRunsForPressure?()
            cancelEncoderForPressure?()
        }
    }

    fileprivate func prepare(slot: Slot, inspection: ModelPackageInspection, fingerprint: String,
                             engineID: UUID) async throws -> ManagedModelMemoryLease {
        guard leases[slot] == nil, encoderLease == nil, !ledger.hasAuxiliaryReservation, !wiredTransitionInFlight,
              !leases.values.contains(where: { $0.generationActive || $0.preparationCount > 0 }) else {
            throw ManagedModelMemoryError.memoryUnavailable
        }
        let basePlan = try ManagedModelMemoryPlan.read(for: inspection, sequenceTokens: plannedSequenceTokens)
        let plan = mode == .retrievalText ? try basePlan.sharingSequenceBudget() : basePlan
        guard let expected = plannedModels?[slot], expected.identifier == inspection.canonicalURL.path,
              expected.configuration == plan.configurationFingerprint else { throw ManagedModelMemoryError.staleLease }
        let budget = try plan.budget()
        // Fresh machine free memory must cover the incoming peak plus existing
        // resident models' not-yet-allocated KV/workspace. No logical-weight
        // subtraction or invented per-GGUF allocation credit is used.
        let pending = try pendingGenerationBytes()
        let need = pending.addingReportingOverflow(budget.loadPeakBytes)
        guard !need.overflow else { throw ManagedModelMemoryError.invalidBudget }
        try requireFreeHeadroom(additional: need.partialValue)
        let now = DispatchTime.now().uptimeNanoseconds
        let key = ModelRuntimeAdmissionLedger.ModelKey(identifier: inspection.canonicalURL.path,
            packageFingerprint: fingerprint, configurationFingerprint: plan.configurationFingerprint, backend: plan.backend)
        let residency = try ledger.reserveLoad(slot: slot, model: key, budget: budget,
            capacity: capacity(now: now), now: now)
        let lease = ManagedModelMemoryLease(residency: residency, plan: plan, engineID: engineID)
        leases[slot] = lease
        do {
            try await startSharedTicketIfNeeded()
            try Task.checkCancellation()
            try validate(lease, requiresResident: false)
            Memory.cacheLimit = sharedCacheBytes
            return lease
        } catch {
            wiredTransitionInFlight = false
            try await releaseAfterJoin(lease) // No native loader has entered.
            throw error
        }
    }
    fileprivate func validate(_ lease: ManagedModelMemoryLease, requiresResident: Bool = true) throws {
        guard leases[lease.residency.slot] === lease, !wiredTransitionInFlight, isAccountedModelMode else {
            throw ManagedModelMemoryError.staleLease
        }
        try lease.input.requireValid()
        if let operation = lease.operation { try ledger.validateRunning(operation) }
        let phase = ledger.phase(of: lease.residency.slot)
        guard phase != .releasing, (!requiresResident || phase == .resident), !hasMemoryPressure else {
            throw ManagedModelMemoryError.memoryUnavailable
        }
    }
    fileprivate func completeLoadAfterJoin(_ lease: ManagedModelMemoryLease, measuredWeightBytes: UInt64) throws {
        guard leases[lease.residency.slot] === lease, lease.nativeLoadStarted,
              measuredWeightBytes > 0, measuredWeightBytes <= lease.plan.estimatedWeightBytes else {
            throw ManagedModelMemoryError.modelBudgetUnavailable
        }
        try ledger.completeLoadAfterJoin(lease.residency, observedModel: lease.residency.model,
            measuredResidentBytes: measuredWeightBytes)
        try validate(lease)
        try checkGenerationHeadroom()
    }
    fileprivate func beginGeneration(_ lease: ManagedModelMemoryLease, chat: ChatRuntimeIdentity) throws {
        guard !lease.generationActive, lease.operation == nil,
              chat.scope != nil, let chatAccess else { throw ManagedModelMemoryError.staleLease }
        let current = try chatAccess.runtimeDescriptor(for: chat)
        guard current.identity == chat, !current.agentMode else { throw ManagedModelMemoryError.textOnly }
        try checkGenerationHeadroom()
        let selection = try ledger.assign(chat, to: lease.residency)
        let now = DispatchTime.now().uptimeNanoseconds
        lease.operation = try ledger.beginGeneration(selection, capacity: capacity(now: now), now: now)
        lease.generationActive = true
    }
    fileprivate func checkGenerationHeadroom() throws {
        guard encoderLease == nil, !ledger.hasAuxiliaryReservation,
              !leases.values.contains(where: { ledger.phase(of: $0.residency.slot) == .loading }) else {
            throw ManagedModelMemoryError.memoryUnavailable
        }
        try requireFreeHeadroom(additional: pendingGenerationBytes())
    }
    private func pendingGenerationBytes(includeEncoder: Bool = true) throws -> UInt64 {
        let encoderWorkspace = includeEncoder ? (encoderLease?.budget.queryWorkspaceBytes ?? 0) : 0
        return try leases.values.reduce(encoderWorkspace) { total, lease in
            let remaining = lease.plan.maximumKVBytes.addingReportingOverflow(lease.plan.generationScratchBytes)
            let sum = total.addingReportingOverflow(remaining.partialValue)
            guard !remaining.overflow, !sum.overflow else { throw ManagedModelMemoryError.invalidBudget }
            return sum.partialValue
        }
    }
    private func requireFreeHeadroom(additional: UInt64) throws {
        guard !hasMemoryPressure, let used = usedPhysicalBytes(), used <= physicalBytes else {
            throw ManagedModelMemoryError.memoryUnavailable
        }
        let reserve = systemReserveBytes.addingReportingOverflow(UInt64(sharedCacheBytes))
        let need = additional.addingReportingOverflow(reserve.partialValue)
        guard !reserve.overflow, !need.overflow, physicalBytes - used >= need.partialValue else {
            throw ManagedModelMemoryError.memoryUnavailable
        }
    }
    private func capacity(now: UInt64) -> ModelRuntimeAdmissionLedger.Capacity {
        .init(ledgerRevision: ledger.revision, maximumOwnedBytes: maximumOwnedBytes,
              sampledUptimeNanoseconds: now)
    }
    fileprivate func releaseAfterJoin(_ lease: ManagedModelMemoryLease) async throws {
        guard leases[lease.residency.slot] === lease,
              lease.preparationCount == 0, !lease.generationActive else { throw ManagedModelMemoryError.staleLease }
        lease.input.invalidate()
        _ = try ledger.beginRelease(lease.residency)
        try ledger.finishReleaseAfterJoin(lease.residency)
        leases.removeValue(forKey: lease.residency.slot)
        try await endSharedTicketIfIdle()
    }
    fileprivate func requestCacheClear() {
        guard !hasReservations, ledger.mayPurgeProcessWideCache else { return }
        Memory.clearCache()
    }

    /// App additionally proves BOTH native engines fully released and both
    /// supervisors idle. There is no conversion of an already resident model.
    func enterRetrievalTextMode(answerModel: DiscoveredModel, encoderPackage: KnowledgeEmbeddingPackage?) throws {
        guard mode == .exclusiveLegacy, !hasReservations else { throw ManagedModelMemoryError.staleLease }
        let budget = KnowledgeEncoderBudget()
        let encoderKey = try encoderPackage.map { try self.encoderKey($0, budget: budget) }
        func fitting(_ tokens: Int) throws -> ManagedModelMemoryPlan? {
            let answerPlan = try ManagedModelMemoryPlan.precheck(model: answerModel, sequenceTokens: tokens).sharingSequenceBudget()
            let answerBudget = try answerPlan.budget()
            guard let answerResident = answerBudget.generationReservationBytes,
                  let answerPeak = answerBudget.reservationBytes,
                  let encoderPeak = (encoderPackage == nil ? UInt64(KnowledgeLimits.maximumSnapshotBytes) : encoderBudget(budget).reservationBytes) else { throw ManagedModelMemoryError.invalidBudget }
            let overlap = answerResident.addingReportingOverflow(encoderPeak)
            guard !overlap.overflow, max(answerPeak, overlap.partialValue) <= maximumOwnedBytes,
                  maximumOwnedBytes > 0 else { return nil }
            return answerPlan
        }
        var chosen: (tokens: Int, plan: ManagedModelMemoryPlan)?
        for tokens in ManagedModelMemoryPlan.sequenceSteps where tokens > ManagedModelMemoryPlan.standardSequenceTokens {
            if let plan = try? fitting(tokens) { chosen = (tokens, plan); break }
        }
        if chosen == nil {
            guard let plan = try fitting(ManagedModelMemoryPlan.standardSequenceTokens) else {
                throw ManagedModelMemoryError.memoryUnavailable
            }
            chosen = (ManagedModelMemoryPlan.standardSequenceTokens, plan)
        }
        let answerPlan = chosen!.plan
        try requireFreeHeadroom(additional: 0)
        plannedSequenceTokens = chosen!.tokens
        plannedModels = [.primary: (answerModel.id, answerPlan.configurationFingerprint)]
        retrievalEncoderPackage = encoderPackage
        retrievalEncoderKey = encoderKey
        mode = .retrievalText
    }
    func matchesRetrievalConfiguration(answerModel: DiscoveredModel, encoderPackage: KnowledgeEmbeddingPackage?) -> Bool {
        mode == .retrievalText && plannedModels?[.primary]?.0 == answerModel.id && retrievalEncoderPackage == encoderPackage
    }
    func leaveRetrievalTextMode() throws {
        guard mode == .retrievalText, !hasReservations else { throw ManagedModelMemoryError.staleLease }
        plannedModels = nil; retrievalEncoderPackage = nil; retrievalEncoderKey = nil
        mode = .exclusiveLegacy
        plannedSequenceTokens = ManagedModelMemoryPlan.standardSequenceTokens
    }
    func makeTransientEncoderBridge() throws -> ManagedEncoderMemoryBridge {
        guard !issuedEncoderBridge else { throw ManagedModelMemoryError.staleLease }
        issuedEncoderBridge = true
        return ManagedEncoderMemoryBridge(owner: self)
    }
    private func encoderBudget(_ budget: KnowledgeEncoderBudget) -> ModelRuntimeAdmissionLedger.Budget {
        .init(residentBytes: budget.residentBytes, loadPeakBytes: budget.loadPeakBytes,
              generationWorkspaceBytes: budget.queryWorkspaceBytes)
    }
    private func encoderKey(_ package: KnowledgeEmbeddingPackage, budget: KnowledgeEncoderBudget) throws -> ModelRuntimeAdmissionLedger.ModelKey {
        let expected = KnowledgeEncoderBudget()
        guard budget.residentBytes == expected.residentBytes,
              budget.loadPeakBytes == expected.loadPeakBytes,
              budget.queryWorkspaceBytes == expected.queryWorkspaceBytes,
              package.weightBytes > 0, package.weightBytes <= budget.residentBytes,
              [package.fingerprint, package.profile.fingerprint].allSatisfy({
                  $0.utf8.count == 64 && $0.utf8.allSatisfy({ (48...57).contains($0) || (97...102).contains($0) })
              }) else { throw ManagedModelMemoryError.invalidBudget }
        return .init(identifier: package.root.path, packageFingerprint: package.fingerprint,
            configurationFingerprint: KnowledgeHash.text([
                package.profile.fingerprint, String(budget.residentBytes),
                String(budget.loadPeakBytes), String(budget.queryWorkspaceBytes), "transient-encoder-v1"
            ].joined(separator: "\n")), backend: .mlx)
    }
    private func encoderLease(for token: KnowledgeEncoderReservation) throws -> ManagedEncoderLease {
        guard token.ownerID == encoderOwnerID, let encoderLease,
              encoderLease.token == token else { throw ManagedModelMemoryError.staleLease }
        return encoderLease
    }
    private func validateEncoder(_ lease: ManagedEncoderLease, resident: Bool) throws {
        guard encoderLease === lease, mode == .retrievalText, !wiredTransitionInFlight,
              retrievalEncoderPackage == lease.package, !lease.cancelled,
              !hasMemoryPressure, ledger.auxiliaryPhase != .releasing,
              !resident || ledger.auxiliaryPhase == .resident else { throw ManagedModelMemoryError.staleLease }
        if let operation = lease.operation { try ledger.validateAuxiliaryRunning(operation) }
    }
    private func requireChatNativeIdle() throws {
        guard !leases.values.contains(where: {
            $0.generationActive || $0.preparationCount > 0 || ledger.phase(of: $0.residency.slot) != .resident
        }) else { throw ManagedModelMemoryError.memoryUnavailable }
    }
    fileprivate func prepareEncoder(package: KnowledgeEmbeddingPackage, budget: KnowledgeEncoderBudget,
        purpose: KnowledgeEncoderPurpose) async throws -> KnowledgeEncoderReservation {
        guard mode == .retrievalText, encoderLease == nil, !wiredTransitionInFlight,
              retrievalEncoderPackage == package, let expected = retrievalEncoderKey else {
            throw ManagedModelMemoryError.staleLease
        }
        try requireChatNativeIdle()
        let key = try encoderKey(package, budget: budget)
        guard key == expected else { throw ManagedModelMemoryError.staleLease }
        let pending = try pendingGenerationBytes()
        let need = pending.addingReportingOverflow(budget.loadPeakBytes)
        guard !need.overflow else { throw ManagedModelMemoryError.invalidBudget }
        try requireFreeHeadroom(additional: need.partialValue)
        let now = DispatchTime.now().uptimeNanoseconds
        let residency = try ledger.reserveAuxiliaryLoad(model: key, budget: encoderBudget(budget),
            capacity: capacity(now: now), now: now)
        let token = KnowledgeEncoderReservation(ownerID: encoderOwnerID, leaseID: UUID())
        let lease = ManagedEncoderLease(token: token, residency: residency, package: package, budget: budget, purpose: purpose)
        encoderLease = lease
        do {
            try await startSharedTicketIfNeeded()
            try Task.checkCancellation()
            try validateEncoder(lease, resident: false)
            try requireChatNativeIdle()
            // Fresh headroom after the asynchronous shared ticket transition.
            try requireFreeHeadroom(additional: need.partialValue)
            Memory.cacheLimit = sharedCacheBytes
            return token
        } catch {
            try await releaseEncoderAfterNativeJoin(token) // No native encoder entered.
            throw error
        }
    }
    fileprivate func beginEncoderNativeLoad(_ token: KnowledgeEncoderReservation) throws {
        try requireResourceAdmission()
        let lease = try encoderLease(for: token)
        try validateEncoder(lease, resident: false)
        guard !lease.nativeLoadStarted, ledger.auxiliaryPhase == .loading else { throw ManagedModelMemoryError.staleLease }
        try requireChatNativeIdle()
        let need = try pendingGenerationBytes(includeEncoder: false).addingReportingOverflow(lease.budget.loadPeakBytes)
        guard !need.overflow else { throw ManagedModelMemoryError.invalidBudget }
        try requireFreeHeadroom(additional: need.partialValue)
        lease.nativeLoadStarted = true
    }
    fileprivate func completeEncoderLoadAfterJoin(_ token: KnowledgeEncoderReservation, measuredWeightBytes: UInt64) throws {
        let lease = try encoderLease(for: token)
        try validateEncoder(lease, resident: false)
        guard lease.nativeLoadStarted else { throw ManagedModelMemoryError.staleLease }
        try ledger.completeAuxiliaryLoadAfterJoin(lease.residency,
            observedModel: lease.residency.model, measuredResidentBytes: measuredWeightBytes)
        try validateEncoder(lease, resident: true)
        try requireFreeHeadroom(additional: pendingGenerationBytes())
    }
    fileprivate func beginEncoderQuery(_ token: KnowledgeEncoderReservation) throws {
        try requireResourceAdmission()
        let lease = try encoderLease(for: token)
        try validateEncoder(lease, resident: true)
        guard lease.operation == nil else { throw ManagedModelMemoryError.staleLease }
        try requireChatNativeIdle()
        try requireFreeHeadroom(additional: pendingGenerationBytes())
        let now = DispatchTime.now().uptimeNanoseconds
        lease.operation = try ledger.beginAuxiliaryQuery(lease.residency, capacity: capacity(now: now), now: now)
    }
    fileprivate func finishEncoderQueryAfterJoin(_ token: KnowledgeEncoderReservation) throws {
        // Cleanup is allowed after cancellation/pressure, retaining exact token
        // and native join requirements. It cannot accidentally clear replacement.
        let lease = try encoderLease(for: token)
        guard let operation = lease.operation else { throw ManagedModelMemoryError.staleLease }
        try ledger.finishAuxiliaryQueryAfterJoin(operation)
        lease.operation = nil
    }
    fileprivate func releaseEncoderAfterNativeJoin(_ token: KnowledgeEncoderReservation) async throws {
        let lease = try encoderLease(for: token)
        guard lease.operation == nil else { throw ManagedModelMemoryError.staleLease }
        try ledger.beginAuxiliaryRelease(lease.residency)
        try ledger.finishAuxiliaryReleaseAfterJoin(lease.residency)
        encoderLease = nil
        try await endSharedTicketIfIdle()
    }
    private func startSharedTicketIfNeeded() async throws {
        guard !wiredTransitionInFlight else { throw ManagedModelMemoryError.staleLease }
        if wiredTicket == nil {
            wiredTransitionInFlight = true
            let ticket = WiredMemoryTicket(size: 0, policy: policy, kind: .active)
            _ = await ticket.start()
            wiredTicket = ticket; wiredTransitionInFlight = false
        }
    }
    private func endSharedTicketIfIdle() async throws {
        guard !wiredTransitionInFlight else { throw ManagedModelMemoryError.staleLease }
        if leases.isEmpty, encoderLease == nil, let ticket = wiredTicket {
            wiredTransitionInFlight = true
            _ = await ticket.end()
            wiredTicket = nil; wiredTransitionInFlight = false
            requestCacheClear()
        }
    }
}
