// Local item11 draft. Not admitted, compiled, or a claim of two-model support.
import Foundation

/// Process-local accounting and routing. It neither loads a model nor proves a
/// native join: only the actual owner may call the two `AfterJoin` methods.
@MainActor
final class ModelRuntimeAdmissionLedger {
    enum Slot: Int, CaseIterable, Hashable, Sendable { case primary, secondary }
    enum Backend: String, Hashable, Sendable { case mlx, gguf }
    enum Failure: Error, Equatable {
        case invalidInput, staleCapacity, memoryUnavailable, occupied, loading
        case staleLease, unregisteredChat, busy, measuredBudgetExceeded
    }

    struct ModelKey: Hashable, Sendable {
        let identifier: String
        let packageFingerprint: String
        let configurationFingerprint: String
        let backend: Backend

        fileprivate var isValid: Bool {
            !identifier.isEmpty && identifier.utf8.count <= 4_096
                && identifier.first == "/" && !identifier.utf8.contains(0)
                && URL(fileURLWithPath: identifier).standardizedFileURL.path == identifier
                && [packageFingerprint, configurationFingerprint].allSatisfy {
                    $0.utf8.count == 64 && $0.utf8.allSatisfy {
                        (48...57).contains($0) || (97...102).contains($0)
                    }
                }
        }
    }

    /// Backend-produced bounds for the frozen configuration, not package size.
    /// Reserve the larger load/generation peak until the load producer joins;
    /// then retain the full generation peak until final model release.
    struct Budget: Equatable, Sendable {
        let residentBytes: UInt64
        let loadPeakBytes: UInt64
        let generationWorkspaceBytes: UInt64

        var generationReservationBytes: UInt64? {
            guard residentBytes > 0, loadPeakBytes >= residentBytes else { return nil }
            let sum = residentBytes.addingReportingOverflow(generationWorkspaceBytes)
            return sum.overflow ? nil : sum.partialValue
        }
        var reservationBytes: UInt64? {
            generationReservationBytes.map { max(loadPeakBytes, $0) }
        }
    }

    /// The app memory owner creates this after reading fresh system/MLX/native
    /// telemetry. `maximumOwnedBytes` already excludes OS, other apps, shared
    /// MLX cache and app baseline. Unknown/non-normal pressure cannot mint it.
    struct Capacity: Sendable {
        let ledgerRevision: UUID
        let maximumOwnedBytes: UInt64
        let sampledUptimeNanoseconds: UInt64
    }

    struct Residency: Hashable, Sendable {
        fileprivate let owner: UUID
        let id: UUID
        let slot: Slot
        let model: ModelKey
    }

    struct Selection: Hashable, Sendable {
        fileprivate let owner: UUID
        let id: UUID
        let chat: ChatRuntimeIdentity
        let residency: Residency
    }

    struct Operation: Hashable, Sendable {
        fileprivate let owner: UUID
        let id: UUID
        let selection: Selection
    }

    enum Phase: Equatable { case loading, resident, releasing }
    private struct Entry {
        let residency: Residency
        let budget: Budget
        var phase: Phase
        var retainedReservationBytes: UInt64
        var operation: Operation?
        var cancellationRequested = false
    }

    private let owner = UUID()
    private(set) var revision = UUID()
    private var entries: [Slot: Entry] = [:]
    private var selections: [ChatRuntimeIdentity: Selection] = [:]
    static let maximumSelectionCount = 512
    static let maximumCapacityAgeNanoseconds: UInt64 = 2_000_000_000

    var reservedBytes: UInt64 {
        // Each admitted sum was checked for overflow and only removal can
        // decrease it. Do not expose a wrapping or clamped admission total.
        entries.values.reduce(auxiliary?.retainedReservationBytes ?? 0) { $0 + $1.retainedReservationBytes }
    }
    var mayPurgeProcessWideCache: Bool { entries.isEmpty && auxiliary == nil }
    func phase(of slot: Slot) -> Phase? { entries[slot]?.phase }

    func reserveLoad(slot: Slot, model: ModelKey, budget: Budget,
                     capacity: Capacity, now: UInt64) throws -> Residency {
        guard model.isValid, let bytes = budget.reservationBytes else {
            throw Failure.invalidInput
        }
        guard entries[slot] == nil else { throw Failure.occupied }
        guard auxiliary == nil else { throw Failure.busy }
        // Initial implementation serializes heavy loads. Already resident
        // engines may coexist, but loading is not silently parallelized.
        guard !entries.values.contains(where: { $0.phase == .loading }) else {
            throw Failure.loading
        }
        try validate(capacity, now: now, adding: bytes)
        let residency = Residency(owner: owner, id: UUID(), slot: slot, model: model)
        entries[slot] = Entry(residency: residency, budget: budget, phase: .loading,
            retainedReservationBytes: bytes)
        revision = UUID()
        return residency
    }

    /// Call only after the actual loader producer joined and released its
    /// transient load buffers; storing a container or setting ready is not enough.
    func completeLoadAfterJoin(_ residency: Residency, observedModel: ModelKey,
                      measuredResidentBytes: UInt64) throws {
        var entry = try entry(for: residency)
        guard entry.phase == .loading, observedModel == residency.model else {
            throw Failure.staleLease
        }
        guard measuredResidentBytes > 0,
              measuredResidentBytes <= entry.budget.residentBytes else {
            // Reservation is retained. Caller must cancel/join/release the
            // actual rejected container, then finishReleaseAfterJoin.
            throw Failure.measuredBudgetExceeded
        }
        entry.phase = .resident
        entry.retainedReservationBytes = entry.budget.generationReservationBytes!
        entries[residency.slot] = entry
        revision = UUID()
    }

    /// Session routing only. The later persistence owner must commit durable
    /// model choice before calling this synchronous method, without an await
    /// between its admission checks/save and this commit.
    func assign(_ chat: ChatRuntimeIdentity, to residency: Residency) throws -> Selection {
        guard chat.scope != nil else { throw Failure.unregisteredChat }
        let entry = try entry(for: residency)
        guard entry.phase == .resident else { throw Failure.busy }
        guard !entries.values.contains(where: { $0.operation?.selection.chat == chat }) else {
            throw Failure.busy
        }
        guard selections[chat] != nil || selections.count < Self.maximumSelectionCount else {
            throw Failure.invalidInput
        }
        // Even A→A reselection gets a new revision: old queued/approval work
        // may never regain authority after A→B→A.
        let selection = Selection(owner: owner, id: UUID(), chat: chat, residency: residency)
        selections[chat] = selection
        revision = UUID()
        return selection
    }

    func currentSelection(for chat: ChatRuntimeIdentity) -> Selection? { selections[chat] }

    func validate(_ selection: Selection) throws {
        guard selection.owner == owner, selections[selection.chat] == selection else {
            throw Failure.staleLease
        }
        guard try entry(for: selection.residency).phase == .resident else { throw Failure.busy }
    }

    func beginGeneration(_ selection: Selection, capacity: Capacity,
                         now: UInt64) throws -> Operation {
        try validate(selection)
        var entry = try entry(for: selection.residency)
        guard entry.operation == nil, auxiliary == nil else { throw Failure.busy }
        try validate(capacity, now: now, adding: 0)
        let operation = Operation(owner: owner, id: UUID(), selection: selection)
        entry.operation = operation
        entry.cancellationRequested = false
        entries[selection.residency.slot] = entry
        revision = UUID()
        return operation
    }

    @discardableResult
    func requestCancellation(_ operation: Operation) throws -> Bool {
        var entry = try entry(for: operation.selection.residency)
        guard operation.owner == owner, entry.operation == operation else {
            throw Failure.staleLease
        }
        guard !entry.cancellationRequested else { return false }
        entry.cancellationRequested = true
        entries[operation.selection.residency.slot] = entry
        revision = UUID()
        return true
    }

    func validateRunning(_ operation: Operation) throws {
        let entry = try entry(for: operation.selection.residency)
        guard operation.owner == owner, entry.operation == operation,
              entry.phase == .resident, !entry.cancellationRequested else {
            throw Failure.staleLease
        }
        try validate(operation.selection)
    }

    func finishGenerationAfterJoin(_ operation: Operation) throws {
        var entry = try entry(for: operation.selection.residency)
        guard operation.owner == owner, entry.operation == operation else {
            throw Failure.staleLease
        }
        entry.operation = nil
        entry.cancellationRequested = false
        entries[operation.selection.residency.slot] = entry
        revision = UUID()
    }

    /// Begin invalidates new dispatch immediately, but retains the entire
    /// reservation through producer join and subsequent native model release.
    func beginRelease(_ residency: Residency) throws -> Operation? {
        var entry = try entry(for: residency)
        entry.phase = .releasing
        if entry.operation != nil { entry.cancellationRequested = true }
        entries[residency.slot] = entry
        revision = UUID()
        return entry.operation
    }

    func finishReleaseAfterJoin(_ residency: Residency) throws {
        let entry = try entry(for: residency)
        guard entry.phase == .releasing, entry.operation == nil else { throw Failure.busy }
        entries.removeValue(forKey: residency.slot)
        selections = selections.filter { $0.value.residency != residency }
        revision = UUID()
    }

    private func entry(for residency: Residency) throws -> Entry {
        guard residency.owner == owner, let entry = entries[residency.slot],
              entry.residency == residency else { throw Failure.staleLease }
        return entry
    }

    private func validate(_ capacity: Capacity, now: UInt64, adding bytes: UInt64) throws {
        guard capacity.ledgerRevision == revision,
              now >= capacity.sampledUptimeNanoseconds,
              now - capacity.sampledUptimeNanoseconds <= Self.maximumCapacityAgeNanoseconds else {
            throw Failure.staleCapacity
        }
        let total = reservedBytes.addingReportingOverflow(bytes)
        guard capacity.maximumOwnedBytes > 0, !total.overflow,
              total.partialValue <= capacity.maximumOwnedBytes else {
            throw Failure.memoryUnavailable
        }
    }

    /// One independently typed encoder residency. It is not a third chat slot
    /// and can never be assigned to a conversation or decoded as an answer.
    struct AuxiliaryResidency: Hashable, Sendable {
        fileprivate let owner: UUID
        let id: UUID
        let model: ModelKey
    }
    struct AuxiliaryOperation: Hashable, Sendable {
        fileprivate let owner: UUID
        let id: UUID
        let residency: AuxiliaryResidency
    }
    private struct AuxiliaryEntry {
        let residency: AuxiliaryResidency
        let budget: Budget
        var phase: Phase
        var retainedReservationBytes: UInt64
        var operation: AuxiliaryOperation?
        var cancellationRequested = false
    }
    private var auxiliary: AuxiliaryEntry?
    var auxiliaryPhase: Phase? { auxiliary?.phase }
    var hasAuxiliaryReservation: Bool { auxiliary != nil }

    func reserveAuxiliaryLoad(model: ModelKey, budget: Budget,
                              capacity: Capacity, now: UInt64) throws -> AuxiliaryResidency {
        guard model.isValid, model.backend == .mlx, let bytes = budget.reservationBytes else {
            throw Failure.invalidInput
        }
        guard auxiliary == nil else { throw Failure.occupied }
        guard entries.values.allSatisfy({ $0.phase == .resident && $0.operation == nil }) else {
            throw Failure.busy
        }
        try validate(capacity, now: now, adding: bytes)
        let residency = AuxiliaryResidency(owner: owner, id: UUID(), model: model)
        auxiliary = AuxiliaryEntry(residency: residency, budget: budget, phase: .loading,
            retainedReservationBytes: bytes)
        revision = UUID()
        return residency
    }
    func completeAuxiliaryLoadAfterJoin(_ residency: AuxiliaryResidency,
        observedModel: ModelKey, measuredResidentBytes: UInt64) throws {
        var entry = try auxiliaryEntry(for: residency)
        guard entry.phase == .loading, observedModel == residency.model else { throw Failure.staleLease }
        guard measuredResidentBytes > 0, measuredResidentBytes <= entry.budget.residentBytes else {
            throw Failure.measuredBudgetExceeded
        }
        entry.phase = .resident
        entry.retainedReservationBytes = entry.budget.generationReservationBytes!
        auxiliary = entry; revision = UUID()
    }
    func beginAuxiliaryQuery(_ residency: AuxiliaryResidency,
        capacity: Capacity, now: UInt64) throws -> AuxiliaryOperation {
        var entry = try auxiliaryEntry(for: residency)
        guard entry.phase == .resident, entry.operation == nil,
              entries.values.allSatisfy({ $0.phase == .resident && $0.operation == nil }) else {
            throw Failure.busy
        }
        try validate(capacity, now: now, adding: 0)
        let operation = AuxiliaryOperation(owner: owner, id: UUID(), residency: residency)
        entry.operation = operation; entry.cancellationRequested = false
        auxiliary = entry; revision = UUID()
        return operation
    }
    @discardableResult
    func requestAuxiliaryCancellation(_ operation: AuxiliaryOperation) throws -> Bool {
        var entry = try auxiliaryEntry(for: operation.residency)
        guard operation.owner == owner, entry.operation == operation else { throw Failure.staleLease }
        guard !entry.cancellationRequested else { return false }
        entry.cancellationRequested = true; auxiliary = entry; revision = UUID()
        return true
    }
    func validateAuxiliaryRunning(_ operation: AuxiliaryOperation) throws {
        let entry = try auxiliaryEntry(for: operation.residency)
        guard operation.owner == owner, entry.operation == operation,
              entry.phase == .resident, !entry.cancellationRequested else { throw Failure.staleLease }
    }
    func finishAuxiliaryQueryAfterJoin(_ operation: AuxiliaryOperation) throws {
        var entry = try auxiliaryEntry(for: operation.residency)
        guard operation.owner == owner, entry.operation == operation else { throw Failure.staleLease }
        entry.operation = nil; entry.cancellationRequested = false
        auxiliary = entry; revision = UUID()
    }
    func beginAuxiliaryRelease(_ residency: AuxiliaryResidency) throws {
        var entry = try auxiliaryEntry(for: residency)
        entry.phase = .releasing
        if entry.operation != nil { entry.cancellationRequested = true }
        auxiliary = entry; revision = UUID()
    }
    func finishAuxiliaryReleaseAfterJoin(_ residency: AuxiliaryResidency) throws {
        let entry = try auxiliaryEntry(for: residency)
        guard entry.phase == .releasing, entry.operation == nil else { throw Failure.busy }
        auxiliary = nil; revision = UUID()
    }
    private func auxiliaryEntry(for residency: AuxiliaryResidency) throws -> AuxiliaryEntry {
        guard residency.owner == owner, let auxiliary,
              auxiliary.residency == residency else { throw Failure.staleLease }
        return auxiliary
    }
}
