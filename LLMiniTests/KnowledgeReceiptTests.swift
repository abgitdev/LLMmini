import Foundation
import Darwin
import XCTest
@testable import LLMini

private actor ReceiptNoEncoder: KnowledgeEncoding {
    func execute(_ request: KnowledgeEncoderService.Request, package: KnowledgeEmbeddingPackage) async throws -> KnowledgeEncoderService.Output { throw KnowledgeError.unavailable }
    func cancelAndJoin() async {}
}
final class KnowledgeReceiptTests: XCTestCase {
    @MainActor private struct Fixture {
        let root: URL, store: ChatStore, database: KnowledgeIndexDatabase, owner: KnowledgeOwnerCoordinator
        let access: KnowledgeAccess, receipt: KnowledgeRetrievalReceipt
        init(encoder: any KnowledgeEncoding = ReceiptNoEncoder(),
             observeSourceWork: @escaping @Sendable (String) throws -> Void = { _ in }) throws {
            root = TestFixtureDirectory.root.appendingPathComponent("KnowledgeReceipt-\(UUID())")
            try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
            try Data("exact fixture fact\nnext line".utf8).write(to: root.appendingPathComponent("source.txt"))
            store = try ChatStore(unavailableReason: "RAM knowledge receipt fixture")
            let chat = try store.createThread(mode: .temporary).runtimeDescriptor.identity
            database = try KnowledgeIndexDatabase(storage: .temporary)
            owner = try KnowledgeOwnerCoordinator(store: store, local: nil, temporary: database,
                encoder: encoder, invalidateSessions: {}, observeSourceWork: observeSourceWork)
            let binding = try owner.selectFolder(root, for: chat)
            let (document, regions) = try KnowledgeSourceReader(binding: binding).read("source.txt")
            let text = regions[0].text, generationID = UUID()
            let span = KnowledgeSpan(locator: regions[0].locator, lowerScalar: 0, upperScalar: text.unicodeScalars.count, text: text)
            let chunkID = KnowledgeHash.text(generationID.uuidString + document.id + KnowledgeHash.data(try KnowledgeHash.encode(span)))
            let generation = KnowledgeGeneration(id: generationID, bindingRevision: binding.revision,
                profile: String(repeating: "a", count: 64), packageSHA256: String(repeating: "b", count: 64), createdAt: Date(),
                documents: [document], chunks: [.init(id: chunkID, documentID: document.id, span: span, vector: [1] + Array(repeating: 0, count: 383))], skipped: [],
                extractorVersion: KnowledgeDocumentExtractor.version, chunkerVersion: KnowledgeChunker.version)
            receipt = .init(id: UUID(), runID: UUID(), threadID: chat.threadID, bindingID: binding.id,
                bindingRevision: binding.revision, generationID: generationID, querySHA256: String(repeating: "c", count: 64),
                profile: generation.profile, packageSHA256: generation.packageSHA256, createdAt: Date(),
                hits: [.init(citationID: "K1", chunkID: chunkID, document: document, span: span, score: 1)])
            try database.save(.init(threadID: chat.threadID, binding: binding, generation: generation, receipts: [receipt]))
            access = try owner.access(for: chat)
        }
        func close() async throws { try await owner.shutdown(); try store.shutdown(); try FileManager.default.removeItem(at: root) }
    }
    @MainActor func testBuild293KnowledgePreparedAndPreviewSourceWorkIsOffMain() async throws {
        let events = KnowledgeWorkEvents()
        let f = try Fixture(observeSourceWork: { events.append($0) })
        try await f.owner.validatePreparedReceipt(f.receipt, runID: f.receipt.runID, access: f.access)
        _ = try await f.owner.preview(receiptID: f.receipt.id, citationID: "K1", for: f.access.chat)
        XCTAssertFalse(events.values.isEmpty)
        XCTAssertTrue(events.values.allSatisfy { !$0.1 }, "Source reads, hashes and extraction must run outside the UI thread")
        try await f.close()
    }
    @MainActor func testBuild293KnowledgeIdentityCacheSurvivesRepeatedValidationAndPreview() async throws {
        let events = KnowledgeWorkEvents()
        let f = try Fixture(observeSourceWork: { events.append($0) })
        for _ in 0..<3 {
            try await f.owner.validatePreparedReceipt(f.receipt, runID: f.receipt.runID, access: f.access)
            _ = try await f.owner.preview(receiptID: f.receipt.id, citationID: "K1", for: f.access.chat)
        }
        XCTAssertEqual(events.values.filter { $0.0 == "extract" }.count, 1)
        XCTAssertEqual(events.values.filter { $0.0 == "read" }.count, 1)
        try await f.close()
    }
    @MainActor func testBuild293WarmKnowledgeCacheRejectsRestoredMtimeAndDispatchOnlyStats() async throws {
        let events = KnowledgeWorkEvents(), f = try Fixture(observeSourceWork: { events.append($0) })
        let fence = try await f.owner.validatePreparedReceipt(f.receipt, runID: f.receipt.runID, access: f.access)
        try fence()
        XCTAssertEqual(events.values.filter { $0.0 == "read" }.count, 1)
        let path = f.root.appendingPathComponent("source.txt").path
        var status = stat(); XCTAssertEqual(stat(path, &status), 0)
        try Data("false fixture fact\nnext line".utf8).write(to: URL(fileURLWithPath: path))
        var times = [status.st_atimespec, status.st_mtimespec]
        XCTAssertEqual(utimensat(AT_FDCWD, path, &times, 0), 0)
        XCTAssertThrowsError(try fence())
        await assertThrowsAsync { try await f.owner.validatePreparedReceipt(f.receipt, runID: f.receipt.runID, access: f.access) }
        try await f.close()
    }
    @MainActor func testBuild293WarmKnowledgeCacheStillChecksExactDerivedQuotation() async throws {
        let f = try Fixture()
        try await f.owner.validatePreparedReceipt(f.receipt, runID: f.receipt.runID, access: f.access)
        let hit = try XCTUnwrap(f.receipt.hits.first)
        let forged = KnowledgeRetrievalReceipt(id: UUID(), runID: f.receipt.runID, threadID: f.receipt.threadID,
            bindingID: f.receipt.bindingID, bindingRevision: f.receipt.bindingRevision, generationID: f.receipt.generationID,
            querySHA256: f.receipt.querySHA256, profile: f.receipt.profile, packageSHA256: f.receipt.packageSHA256,
            createdAt: Date(), hits: [.init(citationID: hit.citationID, chunkID: hit.chunkID, document: hit.document,
                span: .init(locator: hit.span.locator, lowerScalar: hit.span.lowerScalar, upperScalar: hit.span.upperScalar,
                    text: "X" + hit.span.text.dropFirst()), score: hit.score)])
        var state = try f.database.read(f.access.chat.threadID); state.receipts.append(forged); try f.database.save(state)
        do { try await f.owner.validatePreparedReceipt(forged, runID: forged.runID, access: f.access); XCTFail("Forged warm quotation admitted") }
        catch { XCTAssertEqual(error as? KnowledgeError, .corrupt) }
        try await f.close()
    }
    @MainActor func testBuild293KnowledgeCancellationJoinsSourceWorkerAndDoesNotCacheResult() async throws {
        let entered = expectation(description: "source worker entered"), gate = DispatchSemaphore(value: 0)
        let events = KnowledgeWorkEvents()
        let f = try Fixture(observeSourceWork: { event in
            events.append(event)
            if event == "read", events.values.filter({ $0.0 == "read" }).count == 1 {
                entered.fulfill(); _ = gate.wait(timeout: .now() + 10); try Task.checkCancellation()
            }
        })
        let task = Task { try await f.owner.validatePreparedReceipt(f.receipt, runID: f.receipt.runID, access: f.access) }
        await fulfillment(of: [entered], timeout: 5)
        XCTAssertTrue(f.owner.hasActiveSourceWork)
        task.cancel(); gate.signal()
        do { _ = try await task.value; XCTFail("Cancelled source verification published") } catch { XCTAssertTrue(error is CancellationError) }
        XCTAssertFalse(f.owner.hasActiveSourceWork)
        try await f.owner.validatePreparedReceipt(f.receipt, runID: f.receipt.runID, access: f.access)
        XCTAssertEqual(events.values.filter { $0.0 == "read" }.count, 2)
        try await f.close()
    }
    @MainActor func testBuild293SuspendedKnowledgePreviewCannotRepublishAfterSourceRemoval() async throws {
        let entered = expectation(description: "preview worker entered"), gate = DispatchSemaphore(value: 0)
        let f = try Fixture(observeSourceWork: { event in
            if event == "read" { entered.fulfill(); _ = gate.wait(timeout: .now() + 10) }
        })
        let task = Task { try await f.owner.preview(receiptID: f.receipt.id, citationID: "K1", for: f.access.chat) }
        await fulfillment(of: [entered], timeout: 5)
        try f.owner.removeFolder(for: f.access.chat); gate.signal()
        await assertThrowsAsync { try await task.value }
        XCTAssertFalse(f.owner.hasActiveSourceWork)
        XCTAssertNil(try f.owner.state(for: f.access.chat).binding)
        try await f.close()
    }
    @MainActor func testBuild293KnowledgePreviewSerializesWithPreparedInputAndCancelsQueuedWaiter() async throws {
        let entered = expectation(description: "first source worker entered"), gate = DispatchSemaphore(value: 0)
        let events = KnowledgeWorkEvents()
        let f = try Fixture(observeSourceWork: { event in
            events.append(event)
            if event == "read" { entered.fulfill(); _ = gate.wait(timeout: .now() + 10) }
        })
        let first = Task { try await f.owner.preview(receiptID: f.receipt.id, citationID: "K1", for: f.access.chat) }
        await fulfillment(of: [entered], timeout: 5)
        let prepared = Task { try await f.owner.validatePreparedReceipt(f.receipt, runID: f.receipt.runID, access: f.access) }
        let cancelled = Task { try await f.owner.preview(receiptID: f.receipt.id, citationID: "K1", for: f.access.chat) }
        await Task.yield(); cancelled.cancel()
        do { _ = try await cancelled.value; XCTFail("Queued cancelled preview returned") } catch { XCTAssertTrue(error is CancellationError) }
        gate.signal()
        _ = try await first.value; _ = try await prepared.value
        XCTAssertEqual(events.values.filter { $0.0 == "read" }.count, 1, "Waiting callers reuse the joined result")
        XCTAssertFalse(f.owner.hasActiveSourceWork)
        try await f.close()
    }
    @MainActor func testBuild293KnowledgeLifecycleJoinCancelsActiveAndQueuedSourceOperations() async throws {
        let entered = expectation(description: "owned source worker entered"), gate = DispatchSemaphore(value: 0)
        let f = try Fixture(observeSourceWork: { event in
            if event == "read" { entered.fulfill(); _ = gate.wait(timeout: .now() + 10) }
        })
        let first = Task { try await f.owner.preview(receiptID: f.receipt.id, citationID: "K1", for: f.access.chat) }
        await fulfillment(of: [entered], timeout: 5)
        let queued = Task { try await f.owner.validatePreparedReceipt(f.receipt, runID: f.receipt.runID, access: f.access) }
        for _ in 0..<100 {
            if f.owner._queuedSourceVerificationCountForTesting == 1 { break }
            await Task.yield()
        }
        XCTAssertEqual(f.owner._queuedSourceVerificationCountForTesting, 1)
        f.owner.requestSourceCancellation(ifChat: [f.access.chat])
        let join = Task { await f.owner.cancelSourceWorkAndJoin(ifChat: [f.access.chat]) }
        gate.signal(); await join.value
        await assertThrowsAsync { try await first.value }
        await assertThrowsAsync { try await queued.value }
        XCTAssertFalse(f.owner.hasActiveSourceWork)
        try await f.close()
    }
    @MainActor func testExactReceiptPreviewAndPreparedRunFence() async throws {
        let f = try Fixture()
        try await f.owner.validatePreparedReceipt(f.receipt, runID: f.receipt.runID, access: f.access)
        await assertThrowsAsync { try await f.owner.validatePreparedReceipt(f.receipt, runID: UUID(), access: f.access) }
        if case .text(let text, let locator) = try await f.owner.preview(receiptID: f.receipt.id, citationID: "K1", for: f.access.chat) {
            XCTAssertEqual(text, "exact fixture fact"); XCTAssertEqual(locator, .textLine(1))
        } else { XCTFail("Wrong preview") }
        await assertThrowsAsync { try await f.owner.preview(receiptID: f.receipt.id, citationID: "../../outside", for: f.access.chat) }
        try await f.close()
    }
    @MainActor func testChangedBytesAndRevocationRejectHistoricalReopen() async throws {
        let f = try Fixture()
        try Data("changed fixture fact\nnext line".utf8).write(to: f.root.appendingPathComponent("source.txt"))
        await assertThrowsAsync { try await f.owner.validatePreparedReceipt(f.receipt, runID: f.receipt.runID, access: f.access) }
        await assertThrowsAsync { try await f.owner.preview(receiptID: f.receipt.id, citationID: "K1", for: f.access.chat) }
        try f.owner.removeFolder(for: f.access.chat)
        await assertThrowsAsync { try await f.owner.preview(receiptID: f.receipt.id, citationID: "K1", for: f.access.chat) }
        try await f.close()
    }
    @MainActor func testSuspendedRefreshCannotRepublishAfterFolderRemoval() async throws {
        let encoder = ControlledKnowledgeEncoder(), f = try Fixture(encoder: encoder)
        let oldGeneration = try XCTUnwrap(f.database.read(f.access.chat.threadID).generation)
        // Explicit test-only package DTO: this injected encoder performs no MLX work.
        let profile = KnowledgeEmbeddingProfile(modelType: "bert", paddingTokenID: 0, vocabularySize: 30_522,
            positionCount: 512, fingerprint: oldGeneration.profile)
        let package = KnowledgeEmbeddingPackage(root: f.access.binding.root, profile: profile,
            fingerprint: oldGeneration.packageSHA256, weightBytes: 1)
        let task = Task { try await f.owner.refresh(f.access, package: package) }
        await encoder.waitUntilEntered()
        try f.owner.removeFolder(for: f.access.chat)
        await encoder.finish(oldGeneration)
        do { _ = try await task.value; XCTFail("Stale refresh published") }
        catch { XCTAssertEqual(error as? KnowledgeError, .unavailable) }
        XCTAssertNil(try f.owner.state(for: f.access.chat).generation)
        try await f.close()
    }
    @MainActor func testSourceBlockIsWholeJSONAndLocatorCannotBeSpoofed() async throws {
        let f = try Fixture()
        let block = try f.receipt.sourceBlock
        XCTAssertLessThanOrEqual(block.utf8.count, KnowledgeLimits.maximumRetrievalBytes)
        let separator = try XCTUnwrap(block.firstIndex(of: "\n"))
        let json = String(block[block.index(after: separator)...])
        XCTAssertEqual(try JSONDecoder().decode([KnowledgeHit].self, from: Data(json.utf8)), f.receipt.hits)
        let hit = try XCTUnwrap(f.receipt.hits.first)
        XCTAssertThrowsError(try KnowledgeIndexValidation.span(.init(locator: .pdfPage(99), lowerScalar: 0, upperScalar: hit.span.upperScalar, text: hit.span.text), document: hit.document))
        try await f.close()
    }
    @MainActor func testCorruptQuotationWithAuthenticSourceHashRefusesInjectionAndPreview() async throws {
        let f = try Fixture(encoder: ReceiptVectorEncoder())
        var stored = try f.database.read(f.access.chat.threadID)
        let generation = try XCTUnwrap(stored.generation), hit = try XCTUnwrap(f.receipt.hits.first)
        let forgedText = "X" + hit.span.text.dropFirst()
        let span = KnowledgeSpan(locator: hit.span.locator, lowerScalar: hit.span.lowerScalar,
            upperScalar: hit.span.upperScalar, text: forgedText)
        let chunkID = KnowledgeHash.text(generation.id.uuidString + hit.document.id + KnowledgeHash.data(try KnowledgeHash.encode(span)))
        let forged = KnowledgeRetrievalReceipt(id: f.receipt.id, runID: f.receipt.runID,
            threadID: f.receipt.threadID, bindingID: f.receipt.bindingID, bindingRevision: f.receipt.bindingRevision,
            generationID: f.receipt.generationID, querySHA256: f.receipt.querySHA256,
            profile: f.receipt.profile, packageSHA256: f.receipt.packageSHA256, createdAt: f.receipt.createdAt,
            hits: [.init(citationID: "K1", chunkID: chunkID, document: hit.document, span: span, score: 1)])
        stored.generation = .init(id: generation.id, bindingRevision: generation.bindingRevision,
            profile: generation.profile, packageSHA256: generation.packageSHA256, createdAt: generation.createdAt,
            documents: generation.documents,
            chunks: [.init(id: chunkID, documentID: hit.document.id, span: span, vector: [1] + Array(repeating: 0, count: 383))],
            skipped: [], extractorVersion: generation.extractorVersion, chunkerVersion: generation.chunkerVersion)
        stored.receipts = [forged]
        try f.database.save(stored) // Structurally valid derived corruption; original bytes unchanged.
        await assertThrowsAsync { try await f.owner.validatePreparedReceipt(forged, runID: forged.runID, access: f.access) }
        await assertThrowsAsync { try await f.owner.preview(receiptID: forged.id, citationID: "K1", for: f.access.chat) }
        let profile = KnowledgeEmbeddingProfile(modelType: "bert", paddingTokenID: 0, vocabularySize: 30_522,
            positionCount: 512, fingerprint: generation.profile)
        let package = KnowledgeEmbeddingPackage(root: f.access.binding.root, profile: profile,
            fingerprint: generation.packageSHA256, weightBytes: 1)
        do {
            _ = try await f.owner.retrieve("Read this fact", runID: UUID(), access: f.access, package: package)
            XCTFail("Authentic file hash cannot authorize a quotation absent from the file")
        } catch { XCTAssertEqual(error as? KnowledgeError, .corrupt) }
        try await f.close()
    }
    @MainActor func testDeleteIndexAndRemoveFolderEraseQuotedReceiptsButLabelsContainNoExcerpts() async throws {
        for remove in [false, true] {
            let f = try Fixture()
            let reference = try KnowledgeCitationReference(receipt: f.receipt)
            let encoded = try KnowledgeHash.encode(reference)
            XCTAssertFalse(String(decoding: encoded, as: UTF8.self).contains("exact fixture fact"))
            if remove { try f.owner.removeFolder(for: f.access.chat) }
            else { try f.owner.deleteIndex(for: f.access.chat) }
            let after = try f.database.read(f.access.chat.threadID)
            XCTAssertNil(after.generation)
            XCTAssertTrue(after.receipts.isEmpty)
            XCTAssertEqual(after.binding == nil, remove)
            await assertThrowsAsync { try await f.owner.preview(reference: reference, citationID: "K1", for: f.access.chat) }
            try await f.close()
        }
    }
    @MainActor func testExplicitDerivedChatEraseActuallyDropsRowAndUsageWithoutDeletingChat() async throws {
        let f = try Fixture()
        XCTAssertGreaterThan(f.database.retainedEncodedBytes, 0)
        try f.owner.eraseForDeletedChat(f.access.chat)
        XCTAssertEqual(f.database.retainedChatCount, 0)
        XCTAssertEqual(f.database.retainedEncodedBytes, 0)
        let state = try f.database.read(f.access.chat.threadID)
        XCTAssertNil(state.binding); XCTAssertNil(state.generation); XCTAssertTrue(state.receipts.isEmpty)
        XCTAssertTrue(f.store.threads.contains(where: { $0.runtimeDescriptor.identity == f.access.chat }))
        try await f.close()
    }

    @MainActor private func assertThrowsAsync<T>(_ operation: () async throws -> T,
        file: StaticString = #filePath, line: UInt = #line) async {
        do { _ = try await operation(); XCTFail("Expected failure", file: file, line: line) } catch {}
    }
    @MainActor private static func preparedPass(_ f: Fixture, receipt: KnowledgeRetrievalReceipt) async throws -> KnowledgePreparedPass {
        let owner = f.owner, access = f.access
        let fence = try await owner.validatePreparedReceipt(receipt, runID: receipt.runID, access: access)
        return .init(receipt: receipt, validatePreparedInput: {
            _ = try await owner.validatePreparedReceipt(receipt, runID: receipt.runID, access: access)
        }, validateSourceImmediatelyBeforeDispatch: fence, reducingToHitCount: { count in
            let next = try await f.owner.narrowReceipt(receipt, hitCount: count, runID: receipt.runID, access: f.access)
            return try await Self.preparedPass(f, receipt: next)
        })
    }
    @MainActor func testUnknownOrInvalidContextBudgetRefusesAndKnownBoundaryRemainsExact() throws {
        for limit: Int? in [nil, 0, -1] {
            XCTAssertThrowsError(try KnowledgePromptFitter.requireFits(count: 120, outputTokens: 20, contextTokens: limit)) {
                XCTAssertEqual($0 as? KnowledgeError, .unavailable)
            }
        }
        XCTAssertEqual(try KnowledgePromptFitter.requireFits(count: 120, outputTokens: 20, contextTokens: 140), 120)
        XCTAssertThrowsError(try KnowledgePromptFitter.requireFits(count: 120, outputTokens: 20, contextTokens: 139))
        XCTAssertThrowsError(try KnowledgePromptFitter.requireFits(count: Int.max, outputTokens: 1, contextTokens: Int.max))
    }
    @MainActor func testUnknownContextDoesNotDropSourcesOrRetryPreparedReceipt() async throws {
        let f = try Fixture(); let pass = try await Self.preparedPass(f, receipt: f.receipt)
        var attempts = 0
        do {
            _ = try await KnowledgePromptFitter.fit(initial: pass, baseInstructions: "System") { _ in
                attempts += 1
                return try KnowledgePromptFitter.requireFits(count: 120, outputTokens: 20, contextTokens: nil)
            }
            XCTFail("Unknown context was admitted")
        } catch { XCTAssertEqual(error as? KnowledgeError, .unavailable) }
        XCTAssertEqual(attempts, 1)
        XCTAssertEqual(try f.database.read(f.access.chat.threadID).receipts, [f.receipt])
        try await f.close()
    }
    @MainActor func testTokenizerBudgetReductionCommitsWholeReceiptAndRetiresOldID() async throws {
        let f = try Fixture(); let pass = try await Self.preparedPass(f, receipt: f.receipt)
        var attempts = 0
        let fitted = try await KnowledgePromptFitter.fit(initial: pass, baseInstructions: "System") { text in
            attempts += 1
            if attempts == 1 { throw ManagedModelMemoryError.sequenceTooLarge }
            XCTAssertFalse(text.contains("exact fixture fact")); return 80
        }
        XCTAssertEqual(attempts, 2); XCTAssertTrue(fitted.pass.receipt.hits.isEmpty)
        XCTAssertNotEqual(fitted.pass.receipt.id, f.receipt.id)
        XCTAssertEqual(fitted.pass.receipt.runID, f.receipt.runID)
        let saved = try f.database.read(f.access.chat.threadID)
        XCTAssertEqual(saved.receipts, [fitted.pass.receipt])
        await assertThrowsAsync { try await f.owner.validatePreparedReceipt(f.receipt, runID: f.receipt.runID, access: f.access) }
        try await f.close()
    }
    @MainActor func testChangedSourceDuringActualPreflightRejectsRatherThanShrinksOrDispatches() async throws {
        let f = try Fixture(); let pass = try await Self.preparedPass(f, receipt: f.receipt)
        var dispatches = 0, attempts = 0
        do {
            _ = try await KnowledgePromptFitter.fit(initial: pass, baseInstructions: "System") { _ in
                attempts += 1
                try Data("substituted source".utf8).write(to: f.root.appendingPathComponent("source.txt"))
                return 90
            }
            dispatches += 1; XCTFail("Changed source admitted")
        } catch { XCTAssertEqual(error as? KnowledgeError, .stale) }
        XCTAssertEqual(dispatches, 0); XCTAssertEqual(attempts, 1)
        XCTAssertEqual(try f.database.read(f.access.chat.threadID).receipts, [f.receipt])
        try await f.close()
    }
    @MainActor func testSourceFenceAfterAsyncOwnerHopRejectsForgedDerivedSpanBeforeDispatch() async throws {
        let f = try Fixture(); let pass = try await Self.preparedPass(f, receipt: f.receipt)
        try await pass.validatePreparedInput()
        try Data("changed after owner hop".utf8).write(to: f.root.appendingPathComponent("source.txt"))
        var dispatches = 0
        do { try pass.validateSourceImmediatelyBeforeDispatch(); dispatches += 1; XCTFail("Stale native source entry") }
        catch { XCTAssertEqual(error as? KnowledgeError, .stale) }
        XCTAssertEqual(dispatches, 0)
        try await f.close()
    }
    @MainActor func testDeletionHookRunsBeforeActualChatDeletionAndRefusesWithoutLosingChat() async throws {
        let f = try Fixture(), thread = try f.store.knowledgeThread(for: f.access.chat)
        var refuse = true
        try f.store.bindKnowledgeDeletion { identities in
            XCTAssertEqual(identities, [f.access.chat])
            if refuse { throw KnowledgeError.storage }
            for identity in identities { try f.owner.eraseForDeletedChat(identity) }
        }
        XCTAssertThrowsError(try f.store.delete([thread]))
        XCTAssertTrue(f.store.threads.contains { $0 === thread })
        XCTAssertNotNil(try f.database.read(thread.id).generation)
        refuse = false
        try f.store.delete([thread])
        XCTAssertFalse(f.store.threads.contains { $0 === thread })
        XCTAssertNil(try f.database.read(thread.id).generation)
        XCTAssertEqual(f.database.retainedEncodedBytes, 0)
        try await f.close()
    }
    @MainActor func testAgentModeChangedChatStillErasesItsOldDerivedStateOnDelete() async throws {
        let f = try Fixture(), thread = try f.store.knowledgeThread(for: f.access.chat)
        thread.agentMode = true
        try f.owner.eraseForDeletedChat(f.access.chat)
        XCTAssertEqual(f.database.retainedChatCount, 0)
        try await f.close()
    }

}
private actor ControlledKnowledgeEncoder: KnowledgeEncoding {
    private var entered = false
    private var waiters: [CheckedContinuation<Void, Never>] = []
    private var pending: CheckedContinuation<KnowledgeEncoderService.Output, Error>?
    func execute(_ request: KnowledgeEncoderService.Request, package: KnowledgeEmbeddingPackage) async throws -> KnowledgeEncoderService.Output {
        try await withCheckedThrowingContinuation { continuation in
            pending = continuation; entered = true
            waiters.forEach { $0.resume() }; waiters.removeAll()
        }
    }
    func waitUntilEntered() async {
        if entered { return }
        await withCheckedContinuation { waiters.append($0) }
    }
    func finish(_ generation: KnowledgeGeneration) { pending?.resume(returning: .generation(generation)); pending = nil }
    func cancelAndJoin() async { pending?.resume(throwing: CancellationError()); pending = nil }

}

private actor ReceiptVectorEncoder: KnowledgeEncoding {
    func execute(_ request: KnowledgeEncoderService.Request, package: KnowledgeEmbeddingPackage) async throws -> KnowledgeEncoderService.Output {
        guard case .query = request else { throw KnowledgeError.unsupported }
        return .vector([1] + Array(repeating: 0, count: 383))
    }
    func cancelAndJoin() async {}
}

private final class KnowledgeWorkEvents: @unchecked Sendable {
    private let lock = NSLock()
    private var storage: [(String, Bool)] = []
    func append(_ event: String) { lock.withLock { storage.append((event, Thread.isMainThread)) } }
    var values: [(String, Bool)] { lock.withLock { storage } }
}
