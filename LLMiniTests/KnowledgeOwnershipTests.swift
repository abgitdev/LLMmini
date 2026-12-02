import Foundation
import XCTest
@testable import LLMini

private actor UnusedKnowledgeEncoder: KnowledgeEncoding {
    func execute(_ request: KnowledgeEncoderService.Request, package: KnowledgeEmbeddingPackage) async throws -> KnowledgeEncoderService.Output { throw KnowledgeError.unavailable }
    func cancelAndJoin() async {}
}
final class KnowledgeOwnershipTests: XCTestCase {
    private func folder() throws -> URL {
        let root = TestFixtureDirectory.root.appendingPathComponent("Knowledge-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
        return root
    }
    private func binding(_ root: URL, storage: KnowledgeStorage = .temporary, threadID: UUID = UUID()) throws -> KnowledgeBinding {
        .init(id: UUID(), revision: UUID(), threadID: threadID, storage: storage,
            root: .init(selected: try WorkspaceRootValidator.validatedDirectory(root)),
            bookmark: try root.bookmarkData(options: WorkspaceBookmarkPolicy.creationOptions, includingResourceValuesForKeys: nil, relativeTo: nil))
    }
    func testChangedSourceCannotBeReopenedAsOriginalEvidence() throws {
        let root = try folder(); defer { try? FileManager.default.removeItem(at: root) }
        let url = root.appendingPathComponent("fact.txt")
        try Data("alpha".utf8).write(to: url)
        let reader = KnowledgeSourceReader(binding: try binding(root)), (document, _) = try reader.read("fact.txt")
        try Data("omega".utf8).write(to: url)
        XCTAssertThrowsError(try reader.verify(document))
    }
    func testSymlinkAndRelativeEscapeCannotReadUnselectedSibling() throws {
        let root = try folder(); defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(at: root.appendingPathComponent("selected"), withIntermediateDirectories: false)
        try Data("private fixture".utf8).write(to: root.appendingPathComponent("outside.txt"))
        try FileManager.default.createSymbolicLink(at: root.appendingPathComponent("selected/link.txt"), withDestinationURL: root.appendingPathComponent("outside.txt"))
        let reader = KnowledgeSourceReader(binding: try binding(root.appendingPathComponent("selected")))
        XCTAssertThrowsError(try reader.read("link.txt"))
        XCTAssertThrowsError(try reader.read("../outside.txt"))
    }
    @MainActor func testTemporaryNeverAcceptsDiskPathAndClearsOnClose() throws {
        let root = try folder(); defer { try? FileManager.default.removeItem(at: root) }
        XCTAssertThrowsError(try KnowledgeIndexDatabase(storage: .temporary, ownedDirectory: root))
        let database = try KnowledgeIndexDatabase(storage: .temporary), b = try binding(root)
        let state = KnowledgeStoredState(threadID: b.threadID, binding: b)
        try database.save(state); XCTAssertEqual(try database.read(b.threadID), state)
        try database.closeAfterJoin()
        XCTAssertThrowsError(try database.read(b.threadID))
        XCTAssertFalse(FileManager.default.fileExists(atPath: root.appendingPathComponent("Knowledge.sqlite").path))
    }
    @MainActor func testLocalFailedCommitPreservesPriorStateAcrossActualReopen() throws {
        // Retain failed disk fixtures until host join; never unlink an open database.
        let root = try folder()
        var fail = false
        let database = try KnowledgeIndexDatabase(storage: .local, ownedDirectory: root, beforeCommit: { if fail { throw KnowledgeError.storage } })
        let b = try binding(root, storage: .local), state = KnowledgeStoredState(threadID: b.threadID, binding: b)
        try database.save(state)
        fail = true
        XCTAssertThrowsError(try database.save(.init(threadID: b.threadID)))
        XCTAssertEqual(try database.read(b.threadID), state)
        try database.closeAfterJoin()
        let reopened = try KnowledgeIndexDatabase(storage: .local, ownedDirectory: root)
        XCTAssertEqual(try reopened.read(b.threadID), state)
        try reopened.closeAfterJoin()
        try FileManager.default.removeItem(at: root)
    }
    @MainActor func testSelectionABARetiresOldAccessAndFailedSaveKeepsCurrent() async throws {
        let root = try folder(); defer { try? FileManager.default.removeItem(at: root) }
        let a = root.appendingPathComponent("a"), b = root.appendingPathComponent("b")
        for url in [a, b] { try FileManager.default.createDirectory(at: url, withIntermediateDirectories: false) }
        let store = try ChatStore(unavailableReason: "Knowledge ownership unit fixture")
        let thread = try store.createThread(mode: .temporary), chat = thread.runtimeDescriptor.identity
        var fail = false, invalidations = 0
        let ram = try KnowledgeIndexDatabase(storage: .temporary, beforeCommit: { if fail { throw KnowledgeError.storage } })
        let owner = try KnowledgeOwnerCoordinator(store: store, local: nil, temporary: ram,
            encoder: UnusedKnowledgeEncoder(), invalidateSessions: { invalidations += 1 })
        _ = try owner.selectFolder(a, for: chat)
        let original = try owner.access(for: chat)
        _ = try owner.selectFolder(b, for: chat)
        _ = try owner.selectFolder(a, for: chat)
        XCTAssertThrowsError(try owner.validate(original))
        let current = try owner.access(for: chat)
        fail = true
        XCTAssertThrowsError(try owner.removeFolder(for: chat))
        XCTAssertNoThrow(try owner.validate(current)); XCTAssertEqual(invalidations, 3)
        await XCTAssertNoThrowAsync { try await owner.shutdown() }
        try store.shutdown()
    }
    @MainActor private func XCTAssertNoThrowAsync(_ body: () async throws -> Void) async { do { try await body() } catch { XCTFail("Unexpected error: \(error)") } }
}

extension KnowledgeOwnershipTests {
    func testBuild293LexicalFiveFormatsSkipsAndExactWordBoundary() throws {
        let root = try folder(); defer { try? FileManager.default.removeItem(at: root) }
        let facts = try Build293DocumentsFixture.write(to: root)
        try Data().write(to: root.appendingPathComponent("empty.txt"))
        try Data([0, 0xff]).write(to: root.appendingPathComponent("binary.txt"))
        try Data("bad PDF".utf8).write(to: root.appendingPathComponent("broken.pdf"))
        try Data([1]).write(to: root.appendingPathComponent("image.png"))
        try Data(repeating: 65, count: KnowledgeLimits.maximumTextBytes + 1).write(to: root.appendingPathComponent("large.txt"))
        try FileManager.default.createSymbolicLink(at: root.appendingPathComponent("link.txt"), withDestinationURL: root.appendingPathComponent("notes.txt"))
        let b = try binding(root), generation = try KnowledgeLexicalRetrieval.build(b)
        XCTAssertEqual(Set(generation.documents.map(\.path)), Set(facts.keys))
        XCTAssertEqual(generation.retrievalBackend, .lexical); XCTAssertTrue(generation.profile.isEmpty)
        XCTAssertTrue(generation.chunks.allSatisfy { $0.vector.isEmpty })
        XCTAssertNoThrow(try KnowledgeIndexValidation.generation(generation, binding: b))
        let reasons = Dictionary(uniqueKeysWithValues: generation.skipped.map { ($0.path, $0.reason) })
        XCTAssertEqual(reasons, ["empty.txt":"empty-file", "binary.txt":"unreadable-document", "broken.pdf":"unreadable-document", "image.png":"unsupported-format", "large.txt":"file-too-large", "link.txt":"symbolic-link"])
        XCTAssertEqual(try KnowledgeLexicalRetrieval.top(generation.chunks, query: "archive access code").count, 5)
        XCTAssertTrue(try KnowledgeLexicalRetrieval.top(generation.chunks, query: "nonexistentword").isEmpty)
        let region = KnowledgeRegion(locator: .textLine(1), text: String(repeating: " ", count: 4093) + "calibration café source_id")
        let spans = KnowledgeLexicalRetrieval.split(region)
        let chunks = spans.enumerated().map { KnowledgeChunk(id: String($0.offset), documentID: "unit", span: $0.element, vector: []) }
        XCTAssertEqual(try KnowledgeLexicalRetrieval.top(chunks, query: "CALIBRATION cafe source_id").count, 1)
        XCTAssertEqual(KnowledgeLexicalRetrieval.skipReason(WorkspacePathPolicyError.operationFailed(path: "x", operation: "read", code: EACCES)), "access-denied")
        XCTAssertEqual(KnowledgeLexicalRetrieval.skipReason(NSError(domain: "other", code: Int(EACCES))), "unreadable-document")
    }
    @MainActor func testBuild293LexicalSQLiteReopenReceiptAuthorityAndErasure() async throws {
        let root = try folder(), disk = try folder()
        defer { try? FileManager.default.removeItem(at: root); try? FileManager.default.removeItem(at: disk) }
        _ = try Build293DocumentsFixture.write(to: root)
        let b = try binding(root, storage: .local), generation = try KnowledgeLexicalRetrieval.build(b)
        let database = try KnowledgeIndexDatabase(storage: .local, ownedDirectory: disk)
        let receipt = KnowledgeRetrievalReceipt(id: UUID(), runID: UUID(), threadID: b.threadID, bindingID: b.id, bindingRevision: b.revision, generationID: generation.id, querySHA256: KnowledgeHash.text("archive"), profile: "", packageSHA256: "", createdAt: Date(), hits: [], backend: .lexical)
        let state = KnowledgeStoredState(threadID: b.threadID, binding: b, generation: generation, receipts: [receipt])
        try database.save(state); try database.closeAfterJoin()
        let reopened = try KnowledgeIndexDatabase(storage: .local, ownedDirectory: disk)
        XCTAssertEqual(try reopened.read(b.threadID), state)
        XCTAssertEqual(try reopened.read(b.threadID).backend, .lexical)
        try reopened.delete(b.threadID); XCTAssertNil(try reopened.read(b.threadID).generation)
        try reopened.save(state); try reopened.eraseAll(); XCTAssertNil(try reopened.read(b.threadID).binding)
        try reopened.closeAfterJoin()
        let store = try ChatStore(unavailableReason: "Build293 lexical owner test")
        let thread = try store.createThread(mode: .temporary)
        let owner = try KnowledgeOwnerCoordinator(store: store, local: nil, temporary: KnowledgeIndexDatabase(storage: .temporary), encoder: UnusedKnowledgeEncoder(), invalidateSessions: {})
        _ = try owner.selectFolder(root, for: thread.runtimeDescriptor.identity)
        _ = try await owner.refreshLexical(owner.access(for: thread.runtimeDescriptor.identity))
        let access = try owner.access(for: thread.runtimeDescriptor.identity), run = UUID()
        let answerReceipt = try await owner.retrieveLexical("archive access code", runID: run, access: access)
        XCTAssertEqual(answerReceipt.hits.count, 5)
        try await owner.validatePreparedReceipt(answerReceipt, runID: run, access: access)
        try Data("changed".utf8).write(to: root.appendingPathComponent("notes.txt"))
        do { try await owner.validatePreparedReceipt(answerReceipt, runID: run, access: access); XCTFail("Changed source admitted") } catch { XCTAssertEqual(error as? KnowledgeError, .stale) }
        try owner.deleteIndex(for: access.chat)
        XCTAssertThrowsError(try owner.validate(access))
        XCTAssertTrue(try owner.state(for: access.chat).receipts.isEmpty)
        try owner.removeFolder(for: access.chat)
        XCTAssertNil(try owner.state(for: access.chat).binding)
        try await owner.shutdown(); try store.shutdown()
    }
    func testBuild293LegacySemanticEncodingAndPartialScanRemainHonest() async throws {
        let root = try folder(); defer { try? FileManager.default.removeItem(at: root) }
        for index in 0...KnowledgeLimits.maximumEntries { try Data("fact".utf8).write(to: root.appendingPathComponent("\(index).txt")) }
        let generation = try KnowledgeLexicalRetrieval.build(binding(root))
        XCTAssertEqual(generation.scanIncomplete, true)
        XCTAssertEqual(generation.documents.count, KnowledgeLimits.maximumEntries)
        let receipt = KnowledgeRetrievalReceipt(id: UUID(), runID: UUID(), threadID: UUID(), bindingID: UUID(), bindingRevision: UUID(), generationID: UUID(), querySHA256: String(repeating: "a", count: 64), profile: String(repeating: "b", count: 64), packageSHA256: String(repeating: "c", count: 64), createdAt: Date(), hits: [])
        let bytes = try KnowledgeHash.encode(receipt), digest = try receipt.digest
        XCTAssertNil((try JSONSerialization.jsonObject(with: bytes) as? [String: Any])?["backend"])
        let decoded = try JSONDecoder().decode(KnowledgeRetrievalReceipt.self, from: bytes)
        XCTAssertEqual(try KnowledgeHash.encode(decoded), bytes); XCTAssertEqual(try decoded.digest, digest)
        XCTAssertEqual(KnowledgeStoredState(threadID: UUID()).backend, .lexical)
        let b = try binding(root)
        let cancelled = Task.detached { try Task.checkCancellation(); return try KnowledgeLexicalRetrieval.build(b) }
        cancelled.cancel()
        do { _ = try await cancelled.value; XCTFail("Cancelled indexing published a generation") }
        catch { XCTAssertTrue(error is CancellationError) }
    }
}

extension KnowledgeOwnershipTests {
    func testBuild293UnreadableChildIsSkippedOnlyByExplicitTolerantScan() throws {
        let root = try folder(); defer { try? FileManager.default.removeItem(at: root) }
        let denied = root.appendingPathComponent("denied")
        try FileManager.default.createDirectory(at: denied, withIntermediateDirectories: false)
        try Data("private fixture".utf8).write(to: denied.appendingPathComponent("hidden.txt"))
        try Data("readable sibling".utf8).write(to: root.appendingPathComponent("sibling.txt"))
        try FileManager.default.setAttributes([.posixPermissions: 0o000], ofItemAtPath: denied.path)
        defer { try? FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: denied.path) }
        let policy = WorkspacePathPolicy(rootURL: root)
        XCTAssertThrowsError(try policy.enumerateRecursively(maximumEntries: 20))
        let generation = try KnowledgeLexicalRetrieval.build(binding(root))
        XCTAssertEqual(generation.documents.map(\.path), ["sibling.txt"])
        XCTAssertEqual(generation.skipped, [.init(path: "denied", reason: "access-denied")])
    }
}
