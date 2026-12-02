import Foundation
import XCTest
@testable import LLMini

/// Pure owner/accounting fixtures. AfterJoin calls here assert policy, not a
/// native join. No package/tensor/model is created or loaded by these tests.
@MainActor
final class ManagedEncoderAdmissionTests: XCTestCase {
    private typealias Ledger = ModelRuntimeAdmissionLedger
    private func key(_ path: String = "/fixture/encoder") -> Ledger.ModelKey {
        .init(identifier: path, packageFingerprint: String(repeating: "a", count: 64),
            configurationFingerprint: String(repeating: "b", count: 64), backend: .mlx)
    }
    private func cap(_ ledger: Ledger, _ size: UInt64 = 1_000) -> Ledger.Capacity {
        .init(ledgerRevision: ledger.revision, maximumOwnedBytes: size, sampledUptimeNanoseconds: 100)
    }
    private let encoderBudget = Ledger.Budget(residentBytes: 100, loadPeakBytes: 200, generationWorkspaceBytes: 30)
    private func primary(_ ledger: Ledger) throws -> Ledger.Residency {
        let model = key("/fixture/answer")
        let result = try ledger.reserveLoad(slot: .primary, model: model,
            budget: .init(residentBytes: 100, loadPeakBytes: 150, generationWorkspaceBytes: 30),
            capacity: cap(ledger), now: 100)
        try ledger.completeLoadAfterJoin(result, observedModel: model, measuredResidentBytes: 100)
        return result
    }
    private func encoder(_ ledger: Ledger) throws -> Ledger.AuxiliaryResidency {
        try ledger.reserveAuxiliaryLoad(model: key(), budget: encoderBudget, capacity: cap(ledger), now: 100)
    }
    func testEncoderLoadPeakIncludesResidentAnswerAndRefusesOneByteOverWithoutMutation() throws {
        let ledger = Ledger(); _ = try primary(ledger)
        let before = ledger.revision
        XCTAssertThrowsError(try ledger.reserveAuxiliaryLoad(model: key(), budget: encoderBudget,
            capacity: cap(ledger, 329), now: 100))
        XCTAssertEqual(ledger.revision, before)
        XCTAssertEqual(ledger.reservedBytes, 130)
        XCTAssertFalse(ledger.hasAuxiliaryReservation)
        let auxiliary = try ledger.reserveAuxiliaryLoad(model: key(), budget: encoderBudget,
            capacity: cap(ledger, 330), now: 100)
        XCTAssertEqual(ledger.reservedBytes, 330)
        try ledger.completeAuxiliaryLoadAfterJoin(auxiliary, observedModel: key(), measuredResidentBytes: 100)
        XCTAssertEqual(ledger.reservedBytes, 260)
    }
    func testAnswerCannotBeginUntilEncoderContainerReleaseAfterItsQueryJoins() throws {
        let ledger = Ledger(), answer = try primary(ledger)
        let selected = try ledger.assign(.init(scope: UUID(), threadID: UUID()), to: answer)
        let auxiliary = try encoder(ledger)
        XCTAssertThrowsError(try ledger.beginGeneration(selected, capacity: cap(ledger), now: 100))
        try ledger.completeAuxiliaryLoadAfterJoin(auxiliary, observedModel: key(), measuredResidentBytes: 100)
        XCTAssertThrowsError(try ledger.beginGeneration(selected, capacity: cap(ledger), now: 100))
        let operation = try ledger.beginAuxiliaryQuery(auxiliary, capacity: cap(ledger), now: 100)
        try ledger.finishAuxiliaryQueryAfterJoin(operation)
        // Finishing eval does not release the still-owned encoder container.
        XCTAssertThrowsError(try ledger.beginGeneration(selected, capacity: cap(ledger), now: 100))
        try ledger.beginAuxiliaryRelease(auxiliary)
        XCTAssertThrowsError(try ledger.beginGeneration(selected, capacity: cap(ledger), now: 100))
        try ledger.finishAuxiliaryReleaseAfterJoin(auxiliary)
        XCTAssertNoThrow(try ledger.beginGeneration(selected, capacity: cap(ledger), now: 100))
    }
    func testEncoderCannotBeginHeavyLoadWhileAnswerOperationIsUnjoined() throws {
        let ledger = Ledger(), answer = try primary(ledger)
        let selected = try ledger.assign(.init(scope: UUID(), threadID: UUID()), to: answer)
        let operation = try ledger.beginGeneration(selected, capacity: cap(ledger), now: 100)
        XCTAssertThrowsError(try encoder(ledger))
        _ = try ledger.requestCancellation(operation)
        XCTAssertThrowsError(try encoder(ledger))
        try ledger.finishGenerationAfterJoin(operation)
        XCTAssertNoThrow(try encoder(ledger))
    }
    func testCancelledAuxiliaryRetainsBytesUntilQueryAndContainerJoin() throws {
        let ledger = Ledger(), auxiliary = try encoder(ledger)
        try ledger.completeAuxiliaryLoadAfterJoin(auxiliary, observedModel: key(), measuredResidentBytes: 100)
        let operation = try ledger.beginAuxiliaryQuery(auxiliary, capacity: cap(ledger), now: 100)
        XCTAssertTrue(try ledger.requestAuxiliaryCancellation(operation))
        XCTAssertFalse(try ledger.requestAuxiliaryCancellation(operation))
        XCTAssertThrowsError(try ledger.validateAuxiliaryRunning(operation))
        XCTAssertEqual(ledger.reservedBytes, 130)
        try ledger.beginAuxiliaryRelease(auxiliary)
        XCTAssertThrowsError(try ledger.finishAuxiliaryReleaseAfterJoin(auxiliary))
        XCTAssertFalse(ledger.mayPurgeProcessWideCache)
        try ledger.finishAuxiliaryQueryAfterJoin(operation)
        try ledger.finishAuxiliaryReleaseAfterJoin(auxiliary)
        XCTAssertEqual(ledger.reservedBytes, 0)
        XCTAssertTrue(ledger.mayPurgeProcessWideCache)
    }
    func testForeignAndRetiredAuxiliaryTokensCannotReleaseReplacement() throws {
        let ledger = Ledger(), first = try encoder(ledger)
        let foreign = try encoder(Ledger())
        XCTAssertThrowsError(try ledger.beginAuxiliaryRelease(foreign))
        try ledger.beginAuxiliaryRelease(first)
        try ledger.finishAuxiliaryReleaseAfterJoin(first)
        let replacement = try encoder(ledger)
        XCTAssertNotEqual(first.id, replacement.id)
        XCTAssertThrowsError(try ledger.beginAuxiliaryRelease(first))
        XCTAssertEqual(ledger.reservedBytes, 200)
        XCTAssertEqual(ledger.auxiliaryPhase, .loading)
    }
    func testAuxiliaryMeasuredOvershootAndChangedPackageKeepOriginalLoadPeak() throws {
        let ledger = Ledger(), auxiliary = try encoder(ledger)
        for observed in [key(), key("/fixture/other")] {
            XCTAssertThrowsError(try ledger.completeAuxiliaryLoadAfterJoin(auxiliary,
                observedModel: observed, measuredResidentBytes: 101))
            XCTAssertEqual(ledger.reservedBytes, 200)
            XCTAssertEqual(ledger.auxiliaryPhase, .loading)
        }
        try ledger.beginAuxiliaryRelease(auxiliary)
        try ledger.finishAuxiliaryReleaseAfterJoin(auxiliary)
    }
    func testStaleCapacityAndOverflowCannotMintAuxiliaryEntry() throws {
        let ledger = Ledger(), stale = cap(ledger)
        _ = try primary(ledger)
        let before = ledger.revision
        XCTAssertThrowsError(try ledger.reserveAuxiliaryLoad(model: key(), budget: encoderBudget,
            capacity: stale, now: 100))
        XCTAssertThrowsError(try ledger.reserveAuxiliaryLoad(model: key(),
            budget: .init(residentBytes: .max, loadPeakBytes: .max, generationWorkspaceBytes: 1),
            capacity: cap(ledger), now: 100))
        XCTAssertEqual(ledger.revision, before)
        XCTAssertFalse(ledger.hasAuxiliaryReservation)
    }
    func testEncoderBlocksEveryAnswerLoadAndSharedCachePurge() throws {
        let ledger = Ledger(), auxiliary = try encoder(ledger)
        for slot in Ledger.Slot.allCases {
            XCTAssertThrowsError(try ledger.reserveLoad(slot: slot, model: key("/fixture/answer"),
                budget: encoderBudget, capacity: cap(ledger), now: 100))
        }
        XCTAssertFalse(ledger.mayPurgeProcessWideCache)
        XCTAssertThrowsError(try encoder(ledger))
        try ledger.beginAuxiliaryRelease(auxiliary)
        try ledger.finishAuxiliaryReleaseAfterJoin(auxiliary)
        XCTAssertTrue(ledger.mayPurgeProcessWideCache)
    }
    private func package(_ fingerprint: String = "a") throws -> KnowledgeEmbeddingPackage {
        // Explicit metadata only; KnowledgeEncoderService.revalidate would refuse
        // this nonexistent fixture before native entry. No package inspection.
        let data = Data(#"{"path":"/fixture/encoder","device":1,"inode":1,"birthSeconds":1,"birthNanoseconds":0}"#.utf8)
        return .init(root: try JSONDecoder().decode(KnowledgeRoot.self, from: data),
            profile: .init(modelType: "bert", paddingTokenID: 0, vocabularySize: 30_000,
                positionCount: 512, fingerprint: String(repeating: "b", count: 64)),
            fingerprint: String(repeating: fingerprint, count: 64), weightBytes: 1_000_000)
    }
    private func model(_ path: String = "/fixture/answer", bytes: Int64 = 1_000_000) -> DiscoveredModel {
        .init(inspection: .init(canonicalURL: URL(fileURLWithPath: path), format: .gguf,
            architecture: nil, kind: .llm, capabilities: .init(), weightLayout: nil,
            sizeBytes: bytes, incompatibilities: [], preOpensThinking: false,
            directEntryCount: 1, isModelPackage: true))
    }
    private func owner(used: UInt64 = 0, physical: UInt64 = 64) throws -> ManagedModelMemoryOwner {
        let gib = ManagedModelMemoryPlan.gib
        return try .init(physicalBytes: physical * gib, recommendedWorkingSetBytes: physical * gib * 3 / 4,
            usedPhysicalBytes: { used })
    }
    func testExplicitRetrievalModeRequiresAccountedPrimaryAndRejectsSecondaryAndNilFallback() throws {
        let owner = try owner(), primary = try owner.bridge(for: .primary), secondary = try owner.bridge(for: .secondary)
        try owner.enterRetrievalTextMode(answerModel: model(), encoderPackage: package())
        XCTAssertTrue(owner.isRetrievalTextMode)
        XCTAssertFalse(owner.isComparisonMode)
        XCTAssertTrue(primary.isAccountedModelMode)
        XCTAssertThrowsError(try primary.validateMode(lease: nil))
        XCTAssertThrowsError(try secondary.validateMode(lease: nil))
        XCTAssertNoThrow(try owner.validatePlannedModel(slot: .primary, modelIdentifier: "/fixture/answer"))
        XCTAssertThrowsError(try owner.validatePlannedModel(slot: .secondary, modelIdentifier: "/fixture/answer"))
        XCTAssertThrowsError(try owner.leaveComparisonMode())
        try owner.leaveRetrievalTextMode()
        XCTAssertNoThrow(try primary.validateMode(lease: nil))
    }
    func testMissingPhysicalHeadroomOrAggregateEncoderEnvelopeDoesNotChangeLegacyMode() throws {
        let gib = ManagedModelMemoryPlan.gib
        let pressured = try owner(used: 63 * gib)
        XCTAssertThrowsError(try pressured.enterRetrievalTextMode(answerModel: model(), encoderPackage: package()))
        XCTAssertFalse(pressured.isAccountedModelMode)
        let small = try owner(physical: 16)
        XCTAssertThrowsError(try small.enterRetrievalTextMode(
            answerModel: model(bytes: Int64(6 * gib)), encoderPackage: package()))
        XCTAssertFalse(small.isAccountedModelMode)
        XCTAssertEqual(small.ledger.reservedBytes, 0)
    }
    func testEncoderAdapterIsSingleIssuedAndRefusesUnaccountedLegacyBeforeAnyNativeWork() async throws {
        let owner = try owner(), bridge = try owner.makeTransientEncoderBridge()
        XCTAssertThrowsError(try owner.makeTransientEncoderBridge())
        do {
            _ = try await bridge.reserve(package: package(), budget: .init(), purpose: .query)
            XCTFail("Legacy primary is deliberately not an encoder coexistence budget")
        } catch { XCTAssertEqual(error as? ManagedModelMemoryError, .staleLease) }
        XCTAssertFalse(owner.hasReservations)
        XCTAssertEqual(owner.ledger.reservedBytes, 0)
    }
    func testPackageSubstitutionRefusesBeforeTicketOrNativeEntry() async throws {
        let owner = try owner(), bridge = try owner.makeTransientEncoderBridge()
        try owner.enterRetrievalTextMode(answerModel: model(), encoderPackage: package())
        do {
            _ = try await bridge.reserve(package: package("c"), budget: .init(), purpose: .indexBuild)
            XCTFail("Changed package must require a new explicit unloaded mode")
        } catch { XCTAssertEqual(error as? ManagedModelMemoryError, .staleLease) }
        XCTAssertFalse(owner.hasReservations)
        XCTAssertEqual(owner.ledger.reservedBytes, 0)
    }
}

extension ManagedEncoderAdmissionTests {
    func testBuild293LexicalReservesNoEncoderAndRequiresExplicitReconfigurationForE5() async throws {
        let owner = try owner(), bridge = try owner.makeTransientEncoderBridge(), answer = model()
        try owner.enterRetrievalTextMode(answerModel: answer, encoderPackage: nil)
        XCTAssertTrue(owner.matchesRetrievalConfiguration(answerModel: answer, encoderPackage: nil))
        XCTAssertFalse(try owner.matchesRetrievalConfiguration(answerModel: answer, encoderPackage: package()))
        XCTAssertFalse(owner.ledger.hasAuxiliaryReservation)
        do { _ = try await bridge.reserve(package: package(), budget: .init(), purpose: .query); XCTFail("Lexical mode admitted an encoder") }
        catch { XCTAssertEqual(error as? ManagedModelMemoryError, .staleLease) }
        try owner.leaveRetrievalTextMode()
        try owner.enterRetrievalTextMode(answerModel: answer, encoderPackage: package())
        XCTAssertTrue(try owner.matchesRetrievalConfiguration(answerModel: answer, encoderPackage: package()))
        XCTAssertFalse(owner.matchesRetrievalConfiguration(answerModel: answer, encoderPackage: nil))
        XCTAssertFalse(try owner.matchesRetrievalConfiguration(answerModel: answer, encoderPackage: package("c")))
        try owner.leaveRetrievalTextMode()
    }
}
