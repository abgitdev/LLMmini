import Foundation
import XCTest
@testable import LLMini

@MainActor
final class KnowledgeStorageQuotaTests: XCTestCase {
    func testAggregateByteBoundaryReplacementAndOverflowAreCheckedWithoutLargeAllocations() throws {
        let maximum = KnowledgeStorageQuota.maximumTemporaryBytes
        XCTAssertEqual(try KnowledgeStorageQuota.projectedBytes(storage: .temporary,
            currentBytes: maximum - 10, currentChats: 2, previousSize: nil, incomingSize: 10), maximum)
        XCTAssertThrowsError(try KnowledgeStorageQuota.projectedBytes(storage: .temporary,
            currentBytes: maximum - 10, currentChats: 2, previousSize: nil, incomingSize: 11))
        XCTAssertEqual(try KnowledgeStorageQuota.projectedBytes(storage: .temporary,
            currentBytes: maximum, currentChats: 32, previousSize: 20, incomingSize: 10), maximum - 10)
        XCTAssertThrowsError(try KnowledgeStorageQuota.projectedBytes(storage: .temporary,
            currentBytes: maximum, currentChats: 32, previousSize: nil, incomingSize: 1))
        XCTAssertThrowsError(try KnowledgeStorageQuota.projectedBytes(storage: .temporary,
            currentBytes: 0, currentChats: 0, previousSize: nil, incomingSize: Int.max))
    }
    func testTemporaryChatQuotaUsesActualEncodedSizesAndRefusedSaveRetainsOldState() throws {
        let database = try KnowledgeIndexDatabase(storage: .temporary)
        let values = (0..<KnowledgeStorageQuota.maximumChats).map { _ in KnowledgeStoredState(threadID: UUID()) }
        for value in values { try database.save(value) }
        let exact = try values.reduce(0) { $0 + (try KnowledgeHash.encode($1).count) }
        XCTAssertEqual(database.retainedEncodedBytes, exact)
        XCTAssertEqual(database.retainedChatCount, values.count)
        XCTAssertThrowsError(try database.save(.init(threadID: UUID())))
        XCTAssertEqual(database.retainedEncodedBytes, exact)
        XCTAssertEqual(try database.read(values[0].threadID), values[0])
        try database.delete(values[0].threadID)
        XCTAssertEqual(database.retainedChatCount, values.count - 1)
        XCTAssertEqual(database.retainedEncodedBytes, exact - (try KnowledgeHash.encode(values[0]).count))
        XCTAssertNoThrow(try database.save(.init(threadID: UUID())))
        try database.closeAfterJoin()
        XCTAssertEqual(database.retainedEncodedBytes, 0)
    }
    func testFailedTemporaryDeleteKeepsExactStateAndUsageUntilSuccessfulRetry() throws {
        var fail = false
        let database = try KnowledgeIndexDatabase(storage: .temporary, beforeCommit: { if fail { throw KnowledgeError.storage } })
        let value = KnowledgeStoredState(threadID: UUID())
        try database.save(value)
        let usage = database.retainedEncodedBytes
        fail = true
        XCTAssertThrowsError(try database.delete(value.threadID))
        XCTAssertEqual(try database.read(value.threadID), value)
        XCTAssertEqual(database.retainedEncodedBytes, usage)
        XCTAssertEqual(database.retainedChatCount, 1)
        fail = false
        try database.delete(value.threadID)
        XCTAssertEqual(database.retainedEncodedBytes, 0)
        XCTAssertEqual(database.retainedChatCount, 0)
        try database.closeAfterJoin()
    }
    func testLocalUsageReopensExactlyAndDeleteFailureDoesNotFreeQuotaOrRemoveRow() throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("KnowledgeQuota-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true,
            attributes: [.posixPermissions: 0o700])
        var fail = false
        let database = try KnowledgeIndexDatabase(storage: .local, ownedDirectory: root,
            beforeCommit: { if fail { throw KnowledgeError.storage } })
        let a = KnowledgeStoredState(threadID: UUID()), b = KnowledgeStoredState(threadID: UUID())
        try database.save(a); try database.save(b)
        let usage = database.retainedEncodedBytes
        fail = true
        XCTAssertThrowsError(try database.delete(a.threadID))
        XCTAssertEqual(database.retainedEncodedBytes, usage)
        try database.closeAfterJoin()
        let reopened = try KnowledgeIndexDatabase(storage: .local, ownedDirectory: root)
        XCTAssertEqual(reopened.retainedEncodedBytes, usage)
        XCTAssertEqual(reopened.retainedChatCount, 2)
        XCTAssertEqual(try reopened.read(a.threadID), a)
        try reopened.delete(a.threadID)
        XCTAssertEqual(reopened.retainedEncodedBytes, try KnowledgeHash.encode(b).count)
        try reopened.closeAfterJoin()
        try FileManager.default.removeItem(at: root)
    }
}
