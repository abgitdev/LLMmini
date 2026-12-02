// Local item11 draft. Pure policy tests; no model, native join, or UI claim.
import XCTest
@testable import LLMini

final class ModelRuntimeAdmissionLedgerTests: XCTestCase {
    private typealias Ledger = ModelRuntimeAdmissionLedger
    @MainActor private func capacity(_ ledger: Ledger, bytes: UInt64 = 1_000) -> Ledger.Capacity {
        .init(ledgerRevision: ledger.revision, maximumOwnedBytes: bytes,
              sampledUptimeNanoseconds: 100)
    }
    private func key(_ suffix: String = "A", backend: Ledger.Backend = .mlx,
                     configuration: String = "b") -> Ledger.ModelKey {
        .init(identifier: "/fixture/\(suffix)", packageFingerprint: String(repeating: "a", count: 64),
              configurationFingerprint: String(repeating: configuration, count: 64), backend: backend)
    }
    @MainActor private func loaded(_ ledger: Ledger, slot: Ledger.Slot = .primary,
                                  bytes: UInt64 = 100) throws -> Ledger.Residency {
        let model = key(slot == .primary ? "A" : "B")
        let residency = try ledger.reserveLoad(slot: slot, model: model,
            budget: .init(residentBytes: bytes, loadPeakBytes: bytes + 20, generationWorkspaceBytes: 30),
            capacity: capacity(ledger), now: 100)
        try ledger.completeLoadAfterJoin(residency, observedModel: model, measuredResidentBytes: bytes)
        return residency
    }
    private func chat(scope: UUID? = UUID()) -> ChatRuntimeIdentity {
        .init(scope: scope, threadID: UUID())
    }

    @MainActor func testTwoIndependentResidentSlotsCanOwnTwoConcurrentOperations() throws {
        let ledger = Ledger()
        let first = try loaded(ledger)
        let second = try loaded(ledger, slot: .secondary)
        let left = try ledger.assign(chat(), to: first)
        let right = try ledger.assign(chat(), to: second)
        let a = try ledger.beginGeneration(left, capacity: capacity(ledger), now: 100)
        let b = try ledger.beginGeneration(right, capacity: capacity(ledger), now: 100)
        try ledger.validateRunning(a)
        try ledger.validateRunning(b)
        XCTAssertEqual(ledger.reservedBytes, 260)
        XCTAssertFalse(ledger.mayPurgeProcessWideCache)
    }

    @MainActor func testCancellingOneSlotDoesNotInvalidateOtherSlotOperation() throws {
        let ledger = Ledger()
        let first = try loaded(ledger)
        let second = try loaded(ledger, slot: .secondary)
        let left = try ledger.assign(chat(), to: first)
        let right = try ledger.assign(chat(), to: second)
        let a = try ledger.beginGeneration(left, capacity: capacity(ledger), now: 100)
        let b = try ledger.beginGeneration(right, capacity: capacity(ledger), now: 100)
        XCTAssertTrue(try ledger.requestCancellation(a))
        XCTAssertFalse(try ledger.requestCancellation(a))
        XCTAssertThrowsError(try ledger.validateRunning(a))
        try ledger.validateRunning(b)
        XCTAssertEqual(ledger.reservedBytes, 260)
    }

    @MainActor func testSameChatCannotMoveBetweenSlotsWhileItsOperationIsUnjoined() throws {
        let ledger = Ledger()
        let first = try loaded(ledger)
        let second = try loaded(ledger, slot: .secondary)
        let identity = chat()
        let selected = try ledger.assign(identity, to: first)
        let operation = try ledger.beginGeneration(selected, capacity: capacity(ledger), now: 100)
        _ = try ledger.requestCancellation(operation)
        XCTAssertThrowsError(try ledger.assign(identity, to: second))
        try ledger.finishGenerationAfterJoin(operation)
        let moved = try ledger.assign(identity, to: second)
        XCTAssertThrowsError(try ledger.validate(selected))
        try ledger.validate(moved)
    }

    @MainActor func testSelectionABAAndSameSlotReselectionRejectOldQueuedWork() throws {
        let ledger = Ledger()
        let first = try loaded(ledger)
        let second = try loaded(ledger, slot: .secondary)
        let identity = chat()
        let original = try ledger.assign(identity, to: first)
        _ = try ledger.assign(identity, to: second)
        let latest = try ledger.assign(identity, to: first)
        XCTAssertNotEqual(original.id, latest.id)
        XCTAssertThrowsError(try ledger.beginGeneration(original, capacity: capacity(ledger), now: 100))
        let repeated = try ledger.assign(identity, to: first)
        XCTAssertThrowsError(try ledger.validate(latest))
        try ledger.validate(repeated)
    }

    @MainActor func testSameUUIDInAnotherPersistenceContextIsSeparateAndNilContextRefuses() throws {
        let ledger = Ledger()
        let residency = try loaded(ledger)
        let identity = chat()
        let other = ChatRuntimeIdentity(scope: UUID(), threadID: identity.threadID)
        let first = try ledger.assign(identity, to: residency)
        let second = try ledger.assign(other, to: residency)
        XCTAssertNotEqual(first.chat, second.chat)
        XCTAssertThrowsError(try ledger.assign(chat(scope: nil), to: residency))
    }

    @MainActor func testFullPeakReservationPreventsSecondLoadDespiteSmallResidentBytes() throws {
        let ledger = Ledger()
        _ = try loaded(ledger)
        XCTAssertThrowsError(try ledger.reserveLoad(slot: .secondary, model: key("B"),
            budget: .init(residentBytes: 10, loadPeakBytes: 900, generationWorkspaceBytes: 0),
            capacity: capacity(ledger), now: 100)) { XCTAssertEqual($0 as? Ledger.Failure, .memoryUnavailable) }
        XCTAssertEqual(ledger.reservedBytes, 130)
        XCTAssertNil(ledger.phase(of: .secondary))
    }

    @MainActor func testStaleOrFutureCapacityCannotAdmitAndRefusalDoesNotMutateRevision() throws {
        let ledger = Ledger()
        let old = capacity(ledger)
        _ = try loaded(ledger)
        let revision = ledger.revision
        let budget = Ledger.Budget(residentBytes: 100, loadPeakBytes: 120, generationWorkspaceBytes: 30)
        XCTAssertThrowsError(try ledger.reserveLoad(slot: .secondary, model: key("B"), budget: budget,
            capacity: old, now: 100))
        XCTAssertThrowsError(try ledger.reserveLoad(slot: .secondary, model: key("B"), budget: budget,
            capacity: capacity(ledger), now: 99))
        XCTAssertThrowsError(try ledger.reserveLoad(slot: .secondary, model: key("B"), budget: budget,
            capacity: capacity(ledger), now: 2_000_000_101))
        XCTAssertEqual(ledger.revision, revision)
    }

    @MainActor func testGenerationRechecksAggregateCapacityAfterPressureChange() throws {
        let ledger = Ledger()
        let residency = try loaded(ledger)
        let selection = try ledger.assign(chat(), to: residency)
        XCTAssertThrowsError(try ledger.beginGeneration(selection, capacity: capacity(ledger, bytes: 129), now: 100))
        try ledger.validate(selection)
        let operation = try ledger.beginGeneration(selection, capacity: capacity(ledger, bytes: 130), now: 100)
        try ledger.validateRunning(operation)
    }

    @MainActor func testOverflowAndUnknownBudgetRefuseWithoutReservation() throws {
        let ledger = Ledger()
        for budget in [Ledger.Budget(residentBytes: 0, loadPeakBytes: 0, generationWorkspaceBytes: 0),
                       .init(residentBytes: .max, loadPeakBytes: .max, generationWorkspaceBytes: 1),
                       .init(residentBytes: 10, loadPeakBytes: 9, generationWorkspaceBytes: 0)] {
            XCTAssertThrowsError(try ledger.reserveLoad(slot: .primary, model: key(), budget: budget,
                capacity: capacity(ledger), now: 100))
        }
        XCTAssertEqual(ledger.reservedBytes, 0)
    }

    @MainActor func testMeasuredOvershootRetainsReservationUntilExplicitReleaseJoin() throws {
        let ledger = Ledger()
        let residency = try ledger.reserveLoad(slot: .primary, model: key(),
            budget: .init(residentBytes: 100, loadPeakBytes: 120, generationWorkspaceBytes: 30),
            capacity: capacity(ledger), now: 100)
        XCTAssertThrowsError(try ledger.completeLoadAfterJoin(residency, observedModel: key(), measuredResidentBytes: 101))
        XCTAssertThrowsError(try ledger.assign(chat(), to: residency))
        XCTAssertEqual(ledger.reservedBytes, 130)
        _ = try ledger.beginRelease(residency)
        try ledger.finishReleaseAfterJoin(residency)
        XCTAssertEqual(ledger.reservedBytes, 0)
        XCTAssertTrue(ledger.mayPurgeProcessWideCache)
    }

    @MainActor func testReleaseRetainsBudgetUntilBothOperationAndModelJoins() throws {
        let ledger = Ledger()
        let residency = try loaded(ledger)
        let selection = try ledger.assign(chat(), to: residency)
        let operation = try ledger.beginGeneration(selection, capacity: capacity(ledger), now: 100)
        XCTAssertEqual(try ledger.beginRelease(residency), operation)
        XCTAssertThrowsError(try ledger.finishReleaseAfterJoin(residency))
        XCTAssertThrowsError(try ledger.validateRunning(operation))
        try ledger.finishGenerationAfterJoin(operation)
        XCTAssertEqual(ledger.reservedBytes, 130)
        try ledger.finishReleaseAfterJoin(residency)
        XCTAssertEqual(ledger.reservedBytes, 0)
        XCTAssertNil(ledger.currentSelection(for: selection.chat))
    }

    @MainActor func testOldResidencyCannotReleaseReplacementAndForeignOwnerCannotUseLease() throws {
        let ledger = Ledger()
        let old = try loaded(ledger)
        _ = try ledger.beginRelease(old)
        try ledger.finishReleaseAfterJoin(old)
        let current = try loaded(ledger)
        XCTAssertNotEqual(old.id, current.id)
        XCTAssertThrowsError(try ledger.beginRelease(old))
        let foreign = Ledger()
        XCTAssertThrowsError(try foreign.assign(chat(), to: current))
        XCTAssertEqual(ledger.phase(of: .primary), .resident)
    }

    @MainActor func testSerialHeavyLoadAndExactPackageConfigurationAdmission() throws {
        let ledger = Ledger()
        let budget = Ledger.Budget(residentBytes: 100, loadPeakBytes: 120, generationWorkspaceBytes: 30)
        let residency = try ledger.reserveLoad(slot: .primary, model: key(), budget: budget,
            capacity: capacity(ledger), now: 100)
        XCTAssertThrowsError(try ledger.reserveLoad(slot: .secondary, model: key("B"), budget: budget,
            capacity: capacity(ledger), now: 100)) { XCTAssertEqual($0 as? Ledger.Failure, .loading) }
        XCTAssertThrowsError(try ledger.completeLoadAfterJoin(residency,
            observedModel: key(configuration: "c"), measuredResidentBytes: 100))
        XCTAssertThrowsError(try ledger.completeLoadAfterJoin(residency,
            observedModel: key(backend: .gguf), measuredResidentBytes: 100))
        XCTAssertEqual(ledger.phase(of: .primary), .loading)
    }
    @MainActor func testLoadPeakRemainsUntilActualJoinThenShrinksToFullGenerationPeak() throws {
        let ledger = Ledger()
        let first = try ledger.reserveLoad(slot: .primary, model: key(),
            budget: .init(residentBytes: 100, loadPeakBytes: 900, generationWorkspaceBytes: 30),
            capacity: capacity(ledger), now: 100)
        XCTAssertEqual(ledger.reservedBytes, 900)
        XCTAssertThrowsError(try ledger.completeLoadAfterJoin(first, observedModel: key("wrong"), measuredResidentBytes: 100))
        XCTAssertEqual(ledger.reservedBytes, 900)
        try ledger.completeLoadAfterJoin(first, observedModel: key(), measuredResidentBytes: 100)
        XCTAssertEqual(ledger.reservedBytes, 130)
        _ = try ledger.reserveLoad(slot: .secondary, model: key("B"),
            budget: .init(residentBytes: 100, loadPeakBytes: 850, generationWorkspaceBytes: 30),
            capacity: capacity(ledger), now: 100)
        XCTAssertEqual(ledger.reservedBytes, 980)
    }

}
