import Foundation
import SwiftData
import XCTest
@testable import LLMini

final class ChatRuntimeDescriptorTests: XCTestCase {
    @MainActor
    func testDescriptorKeepsFrozenSettingsAfterLiveModelChanges() throws {
        let context = ModelContext(try TemporaryChatStore.makeContainer())
        let thread = ChatThread(systemPrompt: "Original instructions")
        thread.temperature = 0.25
        thread.topK = 12
        thread.historyLimit = 10
        thread.reasoningStrength = .medium
        thread.kvCacheMode = .quantized8Bit
        thread.projectPath = "/fixture/original"
        thread.projectContextEnabled = true
        thread.workspaceAccessMode = .trustReads
        thread.agentInstructionsEnabled = false
        thread.userMemoryEnabled = true
        thread.projectMemoryEnabled = false
        context.insert(thread)
        let snapshot = thread.runtimeDescriptor

        thread.systemPrompt = "Changed instructions"
        thread.temperature = 1.5
        thread.topK = 99
        thread.historyLimit = 50
        thread.reasoningStrength = .none
        thread.kvCacheMode = .off
        thread.projectPath = "/fixture/changed"
        thread.projectContextEnabled = false
        thread.workspaceAccessMode = .askEveryTime
        thread.agentInstructionsEnabled = true
        thread.userMemoryEnabled = false
        thread.projectMemoryEnabled = true

        XCTAssertEqual(snapshot.systemPrompt, "Original instructions")
        XCTAssertEqual(snapshot.generationSettings.temperature, 0.25)
        XCTAssertEqual(snapshot.generationSettings.topK, 12)
        XCTAssertEqual(snapshot.historyLimit, 10)
        XCTAssertEqual(snapshot.reasoningStrength, .medium)
        XCTAssertTrue(snapshot.thinkingEnabled)
        XCTAssertEqual(snapshot.kvCacheMode, .quantized8Bit)
        XCTAssertEqual(snapshot.projectPath, "/fixture/original")
        XCTAssertTrue(snapshot.projectContextEnabled)
        XCTAssertEqual(snapshot.workspaceAccessMode, .trustReads)
        XCTAssertFalse(snapshot.agentInstructionsEnabled)
        XCTAssertTrue(snapshot.userMemoryEnabled)
        XCTAssertFalse(snapshot.projectMemoryEnabled)
        XCTAssertEqual(snapshot.identity, thread.runtimeDescriptor.identity)
        XCTAssertNotEqual(snapshot, thread.runtimeDescriptor)

        let parameters = LLMEngine().parameters(for: snapshot)
        XCTAssertEqual(parameters.topK, 12)
    }

    @MainActor
    func testInsertedIdentityAndEngineSignaturesSurviveFirstSave() throws {
        let context = ModelContext(try TemporaryChatStore.makeContainer())
        let thread = ChatThread()
        context.insert(thread)
        let beforeSave = thread.runtimeDescriptor
        XCTAssertNotNil(beforeSave.identity.scope)
        let engine = LLMEngine()
        engine.noteMemorySignature("before first save", for: beforeSave)
        try context.save()

        let afterSave = thread.runtimeDescriptor
        XCTAssertEqual(beforeSave.identity, afterSave.identity)
        XCTAssertEqual(ChatRuntimeScope.identity(for: context), afterSave.identity.scope)
        XCTAssertEqual(engine._memorySignatureForTesting(for: afterSave), "before first save")
        let fetched = try XCTUnwrap(context.fetch(FetchDescriptor<ChatThread>()).first)
        XCTAssertEqual(fetched.runtimeDescriptor.identity, afterSave.identity)
    }

    @MainActor
    func testFreshContextGetsDistinctNamespaceForSamePersistedThread() throws {
        let container = try TemporaryChatStore.makeContainer()
        let firstContext = ModelContext(container)
        let thread = ChatThread()
        firstContext.insert(thread)
        try firstContext.save()
        let original = thread.runtimeDescriptor
        let freshContext = ModelContext(container)
        let reloaded = try XCTUnwrap(freshContext.fetch(FetchDescriptor<ChatThread>()).first)
        let fresh = reloaded.runtimeDescriptor

        XCTAssertEqual(original.identity.threadID, fresh.identity.threadID)
        XCTAssertNotEqual(original.identity.scope, fresh.identity.scope)
        let engine = LLMEngine()
        engine.noteMemorySignature("owned original", for: original)
        XCTAssertNil(engine._memorySignatureForTesting(for: fresh))
        engine.noteMemorySignature("owned fresh", for: fresh)
        engine.invalidateSession(for: original)
        XCTAssertNil(engine._memorySignatureForTesting(for: original))
        XCTAssertEqual(engine._memorySignatureForTesting(for: fresh), "owned fresh")
    }

    @MainActor
    func testSiblingThreadsHaveIndependentSignaturesWithinOneContext() throws {
        let context = ModelContext(try TemporaryChatStore.makeContainer())
        let first = ChatThread()
        let second = ChatThread()
        context.insert(first)
        context.insert(second)
        let firstSnapshot = first.runtimeDescriptor
        let secondSnapshot = second.runtimeDescriptor
        XCTAssertEqual(firstSnapshot.identity.scope, secondSnapshot.identity.scope)
        XCTAssertNotEqual(firstSnapshot.identity.threadID, secondSnapshot.identity.threadID)
        let engine = LLMEngine()
        engine.noteWorkspaceInstructionSignature("first rules", for: firstSnapshot)
        engine.noteWorkspaceInstructionSignature("second rules", for: secondSnapshot)
        engine.invalidateSession(for: firstSnapshot)

        XCTAssertNil(engine._workspaceInstructionSignatureForTesting(for: firstSnapshot))
        XCTAssertEqual(engine._workspaceInstructionSignatureForTesting(for: secondSnapshot), "second rules")
    }

    @MainActor
    func testLocalAndTemporaryIdentitiesStaySeparateEvenWithEqualThreadUUIDs() throws {
        let directory = TestFixtureDirectory.root.appendingPathComponent(
            "RuntimeIdentity-\(UUID().uuidString)", isDirectory: true
        )
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let store = try ChatStore(localStoreURL: directory.appendingPathComponent("Chats.store"))
        let local = try store.createThread(mode: .local)
        let temporary = try store.createThread(mode: .temporary)
        temporary.id = local.id
        let localSnapshot = local.runtimeDescriptor
        let temporarySnapshot = temporary.runtimeDescriptor

        XCTAssertEqual(localSnapshot.identity.threadID, temporarySnapshot.identity.threadID)
        XCTAssertNotNil(localSnapshot.identity.scope)
        XCTAssertNotNil(temporarySnapshot.identity.scope)
        XCTAssertNotEqual(localSnapshot.identity, temporarySnapshot.identity)
        let engine = LLMEngine()
        engine.noteMemorySignature("local memory", for: localSnapshot)
        engine.noteMemorySignature("temporary memory", for: temporarySnapshot)
        engine.invalidateSession(for: localSnapshot)
        XCTAssertNil(engine._memorySignatureForTesting(for: localSnapshot))
        XCTAssertEqual(engine._memorySignatureForTesting(for: temporarySnapshot), "temporary memory")
    }

    @MainActor
    func testDetachedFixturesHaveNoOwnedScopeAndGainOneOnlyAfterInsertion() throws {
        let thread = ChatThread()
        let detached = thread.runtimeDescriptor
        XCTAssertNil(detached.identity.scope)
        XCTAssertEqual(detached.identity, thread.runtimeDescriptor.identity)
        let context = ModelContext(try TemporaryChatStore.makeContainer())
        context.insert(thread)
        let inserted = thread.runtimeDescriptor
        XCTAssertEqual(inserted.identity.threadID, detached.identity.threadID)
        XCTAssertNotNil(inserted.identity.scope)
        XCTAssertNotEqual(inserted.identity, detached.identity)
    }
}
