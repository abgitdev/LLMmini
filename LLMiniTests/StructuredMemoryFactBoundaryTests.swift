// LOCAL IMPLEMENTATION TEST DRAFT; not compiled or run.
import Foundation
import SwiftData
import XCTest
@testable import LLMini

#if DEBUG
@MainActor
final class StructuredMemoryFactBoundaryTests: XCTestCase {
    private func context() throws -> ModelContext {
        let schema = Schema([StoredMemoryFact.self])
        let container = try ModelContainer(for: schema,
            configurations: [ModelConfiguration(schema: schema, isStoredInMemoryOnly: true)])
        let context = ModelContext(container)
        context.autosaveEnabled = false
        return context
    }

    private func record(text: String = "Fact") throws -> StoredMemoryFact {
        let encoder = JSONEncoder()
        return StoredMemoryFact(id: UUID(), revision: UUID(), text: text,
            createdAt: Date(timeIntervalSince1970: 100), updatedAt: Date(timeIntervalSince1970: 100),
            scopeData: try encoder.encode(MemoryFactScope.personal),
            originData: try encoder.encode(MemoryFactOrigin.manual))
    }

    private func snapshot(_ text: String, id: UUID = UUID(),
                          createdAt: Date = Date(timeIntervalSince1970: 100),
                          updatedAt: Date = Date(timeIntervalSince1970: 100)) -> MemoryFactSnapshot {
        .init(id: id, revision: UUID(), storage: .local, scope: .personal, text: text,
            createdAt: createdAt, updatedAt: updatedAt, origin: .manual)
    }

    func testRepositoryRequiresRegisteredExactContext() throws {
        let owned = try context(), foreign = try context()
        let persistence = ChatPersistenceCoordinator(contexts: [owned])
        XCTAssertThrowsError(try StructuredMemoryFactRepository(context: foreign,
            persistence: persistence, validateAccess: { _ in })) {
            XCTAssertEqual($0 as? ChatPersistenceError,
                .foreignContext(operation: "register structured memory owner"))
        }
        XCTAssertFalse(owned.hasChanges)
        XCTAssertFalse(foreign.hasChanges)
    }

    func testDirtyContextRefusesTransactionWithoutDiscardingPendingChanges() throws {
        let context = try context()
        let persistence = ChatPersistenceCoordinator(contexts: [context])
        let session = try persistence.session(for: context, operation: "unit fact owner")
        let pending = try record()
        try session.insert(pending)
        var entered = false
        XCTAssertThrowsError(try session.cleanFactTransaction(operation: "must not save") {
            entered = true
        }) { XCTAssertEqual($0 as? MemoryFactError, .contextNotClean) }
        XCTAssertFalse(entered)
        XCTAssertTrue(context.hasChanges)
        XCTAssertTrue(pending.modelContext === context)
        XCTAssertFalse(pending.isDeleted)
    }

    func testAutosaveContextIsRefusedEvenWhenInitiallyClean() throws {
        let context = try context()
        context.autosaveEnabled = true
        let persistence = ChatPersistenceCoordinator(contexts: [context])
        XCTAssertThrowsError(try StructuredMemoryFactRepository(context: context,
            persistence: persistence, validateAccess: { _ in })) {
            XCTAssertEqual($0 as? MemoryFactError, .contextNotClean)
        }
    }

    func testSaveFailureRollsBackOwnedDeltaBeforeAnyLaterSave() throws {
        let context = try context()
        let persistence = ChatPersistenceCoordinator(contexts: [context])
        let session = try persistence.session(for: context, operation: "unit fact owner")
        persistence.simulateSaveFailure(operation: "unit fact commit")
        XCTAssertThrowsError(try session.cleanFactTransaction(operation: "unit fact commit") {
            try session.insert(record())
        }) {
            XCTAssertEqual($0 as? ChatPersistenceError, .injectedSaveFailure(operation: "unit fact commit"))
        }
        XCTAssertFalse(context.hasChanges)
        try session.save(operation: "later unrelated save")
        XCTAssertTrue(try context.fetch(FetchDescriptor<StoredMemoryFact>()).isEmpty)
    }

    func testMutationFailureRollsBackOnlyAnInitiallyCleanOwnedContext() throws {
        enum Failure: Error { case expected }
        let context = try context()
        let persistence = ChatPersistenceCoordinator(contexts: [context])
        let session = try persistence.session(for: context, operation: "unit fact owner")
        XCTAssertThrowsError(try session.cleanFactTransaction(operation: "unreached save") {
            try session.insert(record())
            throw Failure.expected
        }) { XCTAssertTrue($0 is Failure) }
        XCTAssertFalse(context.hasChanges)
        XCTAssertTrue(try context.fetch(FetchDescriptor<StoredMemoryFact>()).isEmpty)
    }

    func testCollectionRejectsDuplicateIdentityDuplicateTextAndInvalidDates() throws {
        let id = UUID()
        let corrupt: [[MemoryFactSnapshot]] = [
            [snapshot("A", id: id), snapshot("B", id: id)],
            [snapshot("A"), snapshot("A")],
            [snapshot(" A ")],
            [snapshot("A", createdAt: Date(timeIntervalSince1970: 101))],
            [snapshot("A", updatedAt: Date(timeIntervalSinceReferenceDate: .infinity))]
        ]
        for facts in corrupt {
            XCTAssertThrowsError(try MemoryFactPolicy.validateCollection(facts)) {
                XCTAssertEqual($0 as? MemoryFactError, .corruptRecord)
            }
        }
        XCTAssertNoThrow(try MemoryFactPolicy.validateCollection([snapshot("A"), snapshot("a")]))
    }

    func testCollectionBoundsCountAndAggregateBytesWithoutDiskWrites() throws {
        let countOverflow = (0...MemoryFactPolicy.maximumFacts).map { snapshot("Fact \($0)") }
        XCTAssertThrowsError(try MemoryFactPolicy.validateCollection(countOverflow)) {
            XCTAssertEqual($0 as? MemoryFactError, .capacityExceeded)
        }
        let bytesOverflow = (0..<300).map { index in
            let prefix = "Fact \(index): "
            return snapshot(prefix + String(repeating: "x", count: MemoryFactPolicy.maximumFactBytes - prefix.utf8.count))
        }
        XCTAssertThrowsError(try MemoryFactPolicy.validateCollection(bytesOverflow)) {
            XCTAssertEqual($0 as? MemoryFactError, .capacityExceeded)
        }
    }
}
#endif
