import Foundation
import SwiftData
import XCTest
@testable import LLMini

final class ChatPersistenceCoordinatorTests: XCTestCase {
    @MainActor
    func testCompoundMutationValidatesAllModelsBeforeFirstChange() throws {
        let context = ModelContext(try TemporaryChatStore.makeContainer())
        let foreignContext = ModelContext(try TemporaryChatStore.makeContainer())
        let owner = ChatPersistenceCoordinator(contexts: [context, foreignContext])
        let session = try owner.session(for: context, operation: "compound fixture")
        let thread = ChatThread(title: "Original")
        let message = StoredMessage(role: "assistant", content: "Foreign")
        try session.insert(thread)
        foreignContext.insert(message)
        var entered = false
        XCTAssertThrowsError(try session.mutate([thread, message]) {
            entered = true
            thread.title = "Unexpected"
            message.content = "Unexpected"
        }) {
            XCTAssertEqual($0 as? ChatPersistenceError, .foreignModel)
        }
        XCTAssertFalse(entered)
        XCTAssertEqual(thread.title, "Original")
        XCTAssertEqual(message.content, "Foreign")
    }

    @MainActor
    func testDeletedModelRefusesUpdateAndCompoundMutationBeforeSave() throws {
        let context = ModelContext(try TemporaryChatStore.makeContainer())
        let owner = ChatPersistenceCoordinator(contexts: [context])
        let session = try owner.session(for: context, operation: "deleted fixture")
        let thread = ChatThread(title: "Kept")
        let removed = StoredMessage(role: "assistant", content: "Deleted")
        try session.insert(thread)
        try session.insert(removed)
        try session.save(operation: "fixture")
        try session.delete(removed)
        XCTAssertThrowsError(try session.update(removed) { $0.content = "Resurrected" })
        XCTAssertThrowsError(try session.mutate([thread, removed]) { thread.title = "Unexpected" })
        XCTAssertEqual(thread.title, "Kept")
    }

    @MainActor
    func testGenerationMetricsRefuseForeignMessageBeforeUpdatingEngine() throws {
        let context = ModelContext(try TemporaryChatStore.makeContainer())
        let owner = ChatPersistenceCoordinator(contexts: [context])
        let session = try owner.session(for: context, operation: "metric fixture")
        let message = StoredMessage(role: "assistant", content: "Detached")
        let engine = LLMEngine()
        let previousSpeed = engine.lastTokensPerSecond
        let metrics = GenerationCompletionMetrics.completed(tokensPerSecond: 25, elapsed: .seconds(1))
        XCTAssertThrowsError(try metrics.persist(to: message, engine: engine, session: session))
        XCTAssertEqual(message.tokensPerSecond, 0)
        XCTAssertNil(message.generationDurationSeconds)
        XCTAssertEqual(engine.lastTokensPerSecond, previousSpeed)
    }

    func testStreamCheckpointBatchesSmallChunksAndFlushesTimeBytesAndFinalBoundary() {
        var checkpoint = StreamPersistenceCheckpoint()
        let start = checkpoint.lastSavedAt
        for _ in 0..<1_000 { checkpoint.noteMutation(bytes: 1) }
        XCTAssertFalse(checkpoint.needsSave(at: start.advanced(by: .seconds(4)), force: false))
        XCTAssertTrue(checkpoint.needsSave(at: start.advanced(by: .seconds(5)), force: false))
        checkpoint.noteMutation(bytes: StreamPersistenceCheckpoint.maximumUnsavedBytes)
        XCTAssertTrue(checkpoint.needsSave(at: start, force: false))
        checkpoint.didSave(at: start)
        XCTAssertEqual(checkpoint.unsavedBytes, 0)
        XCTAssertFalse(checkpoint.needsSave(at: start, force: false))
        XCTAssertFalse(checkpoint.needsSave(at: start, force: true))
        checkpoint.noteMutation(bytes: 0)
        XCTAssertTrue(checkpoint.needsSave(at: start, force: true))
    }

    @MainActor
    func testOnlyExactRegisteredContextIsAdmitted() throws {
        let container = try TemporaryChatStore.makeContainer()
        let owned = ModelContext(container)
        let sibling = ModelContext(container)
        let coordinator = ChatPersistenceCoordinator(contexts: [owned])

        XCTAssertNoThrow(try coordinator.session(for: owned, operation: "owned"))
        XCTAssertThrowsError(try coordinator.session(for: sibling, operation: "foreign")) {
            XCTAssertEqual($0 as? ChatPersistenceError, .foreignContext(operation: "foreign"))
        }
        XCTAssertThrowsError(try coordinator.session(for: nil, operation: "detached")) {
            XCTAssertEqual($0 as? ChatPersistenceError, .contextUnavailable(operation: "detached"))
        }
        XCTAssertThrowsError(try ChatPersistenceCoordinator().session(for: owned, operation: "unconfigured"))
    }

    @MainActor
    func testForeignModelsCannotBeInsertedDeletedOrUpdated() throws {
        let container = try TemporaryChatStore.makeContainer()
        let owned = ModelContext(container)
        let foreign = ModelContext(container)
        let owner = ChatPersistenceCoordinator(contexts: [owned, foreign])
        let ownedSession = try owner.session(for: owned, operation: "owned")
        let foreignSession = try owner.session(for: foreign, operation: "foreign")
        let thread = ChatThread(title: "Foreign original")
        try foreignSession.insert(thread)
        try foreignSession.save(operation: "fixture")

        XCTAssertThrowsError(try ownedSession.insert(thread)) {
            XCTAssertEqual($0 as? ChatPersistenceError, .foreignModel)
        }
        XCTAssertThrowsError(try ownedSession.delete(thread)) {
            XCTAssertEqual($0 as? ChatPersistenceError, .foreignModel)
        }
        XCTAssertThrowsError(try ownedSession.update(thread) { $0.title = "Wrong context" }) {
            XCTAssertEqual($0 as? ChatPersistenceError, .foreignModel)
        }
        XCTAssertEqual(thread.title, "Foreign original")
        XCTAssertTrue(thread.modelContext === foreign)
    }

    @MainActor
    func testDetachedModelMustBeInsertedBeforeUpdateOrDelete() throws {
        let context = ModelContext(try TemporaryChatStore.makeContainer())
        let coordinator = ChatPersistenceCoordinator(contexts: [context])
        let session = try coordinator.session(for: context, operation: "fixture")
        let thread = ChatThread(title: "Detached")

        XCTAssertThrowsError(try session.update(thread) { $0.title = "Unexpected" }) {
            XCTAssertEqual($0 as? ChatPersistenceError, .detachedModel)
        }
        XCTAssertThrowsError(try session.delete(thread)) {
            XCTAssertEqual($0 as? ChatPersistenceError, .detachedModel)
        }
        XCTAssertEqual(thread.title, "Detached")
        try session.insert(thread)
        try session.update(thread) { $0.title = "Attached" }
        try session.save(operation: "attach and update")
        XCTAssertEqual(thread.title, "Attached")
        try session.delete(thread)
        try session.save(operation: "delete")
        XCTAssertTrue(try context.fetch(FetchDescriptor<ChatThread>()).isEmpty)
    }

    @MainActor
    func testSessionRetainsContextAndCoordinatorForDelegatedWork() throws {
        weak var retainedContext: ModelContext?
        weak var retainedCoordinator: ChatPersistenceCoordinator?
        let session: ChatPersistenceSession
        let thread = ChatThread(title: "Child run")
        do {
            let container = try TemporaryChatStore.makeContainer()
            let context = ModelContext(container)
            let coordinator = ChatPersistenceCoordinator(contexts: [context])
            retainedContext = context
            retainedCoordinator = coordinator
            session = try coordinator.session(for: context, operation: "delegate")
            try session.insert(thread)
        }

        XCTAssertNotNil(retainedContext)
        XCTAssertNotNil(retainedCoordinator)
        try session.update(thread) { $0.title = "Child completed" }
        try session.save(operation: "save child")
        XCTAssertEqual(try retainedContext?.fetch(FetchDescriptor<ChatThread>()).first?.title,
                       "Child completed")
    }

    @MainActor
    func testSaveFailureIsOneShotAndDoesNotRollbackOtherChanges() throws {
        let container = try TemporaryChatStore.makeContainer()
        let context = ModelContext(container)
        context.autosaveEnabled = false
        var completedSaves = 0
        let coordinator = ChatPersistenceCoordinator(contexts: [context], didSave: { completedSaves += 1 })
        let session = try coordinator.session(for: context, operation: "fixture")
        let first = ChatThread(title: "First original")
        let second = ChatThread(title: "Second original")
        try session.insert(first)
        try session.insert(second)
        try session.save(operation: "fixture")
        try session.update(first) { $0.title = "First pending" }
        try session.update(second) { $0.title = "Second pending" }
        coordinator.simulateSaveFailure(operation: "required checkpoint")

        XCTAssertThrowsError(try session.save(operation: "required checkpoint")) {
            XCTAssertEqual($0 as? ChatPersistenceError,
                           .injectedSaveFailure(operation: "required checkpoint"))
        }
        XCTAssertEqual(completedSaves, 1)
        XCTAssertEqual(first.title, "First pending")
        XCTAssertEqual(second.title, "Second pending")
        XCTAssertTrue(context.hasChanges)
        try session.save(operation: "required checkpoint")
        XCTAssertEqual(completedSaves, 2)
        let fresh = ModelContext(container)
        XCTAssertEqual(Set(try fresh.fetch(FetchDescriptor<ChatThread>()).map(\.title)),
                       ["First pending", "Second pending"])
    }

    @MainActor
    func testFailureSeamOnlyConsumesMatchingOperationAcrossSessions() throws {
        let container = try TemporaryChatStore.makeContainer()
        let first = ModelContext(container)
        let second = ModelContext(container)
        let coordinator = ChatPersistenceCoordinator(contexts: [first, second])
        let firstSession = try coordinator.session(for: first, operation: "first")
        let secondSession = try coordinator.session(for: second, operation: "second")
        coordinator.simulateSaveFailure(operation: "target")

        XCTAssertNoThrow(try firstSession.save(operation: "other operation"))
        XCTAssertThrowsError(try secondSession.save(operation: "target"))
        XCTAssertNoThrow(try firstSession.save(operation: "target"))
    }

    @MainActor
    func testIsolatedTestCoordinatorAdmitsExplicitFixtureContextsOnly() throws {
        let context = ModelContext(try TemporaryChatStore.makeContainer())
        let coordinator = ChatPersistenceCoordinator.isolatedTestCoordinator(
            environment: [AppLaunchPolicy.testHostEnvironmentKey: "1"]
        )
        XCTAssertNoThrow(try coordinator.session(for: context, operation: "fixture"))
        XCTAssertThrowsError(try coordinator.session(for: nil, operation: "missing fixture"))
    }

    @MainActor
    func testStoreQueueAndThreadOperationsUseCoordinatorFailureSeam() throws {
        let store = try ChatStore(unavailableReason: "Explicit RAM-only coordinator fixture")
        store.persistence.simulateSaveFailure(operation: "create chat")
        XCTAssertThrowsError(try store.createThread(mode: .local))
        XCTAssertTrue(store.threads.isEmpty)
        let thread = try store.createThread(mode: .local)

        store.persistence.simulateSaveFailure(operation: "enqueue turn")
        XCTAssertThrowsError(try store.enqueue(
            prompt: "Queued", images: [], videos: [], documents: [], in: thread
        ))
        XCTAssertTrue(thread.sortedQueuedTurns.isEmpty)
        let turn = try store.enqueue(prompt: "Accepted queue", images: [], videos: [], documents: [], in: thread)
        store.persistence.simulateSaveFailure(operation: "remove queued turn")
        XCTAssertThrowsError(try store.removeQueuedTurn(turn))
        store.persistence.simulateSaveFailure(operation: "save local chats")
        XCTAssertThrowsError(try store.saveLocalChanges())
        try store.saveLocalChanges()

        store.persistence.simulateSaveFailure(operation: "delete local chats")
        XCTAssertThrowsError(try store.delete([thread]))
        XCTAssertEqual(store.threads.count, 1)
        try store.delete([thread])
        XCTAssertTrue(store.threads.isEmpty)
    }

    @MainActor
    func testLocalAndTemporaryStoresStaySeparateAndDeletionUsesActualContext() throws {
        let directory = TestFixtureDirectory.root.appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let url = directory.appendingPathComponent("Chats.store")
        do {
            let store = try ChatStore(localStoreURL: url)
            let local = try store.createThread(mode: .local)
            let temporary = try store.createThread(mode: .temporary)
            XCTAssertFalse(local.modelContext === temporary.modelContext)
            _ = try store.enqueue(prompt: "Local queue", images: [], videos: [], documents: [], in: local)
            _ = try store.enqueue(prompt: "Temporary queue", images: [], videos: [], documents: [], in: temporary)
            let localSession = try store.persistence.session(for: local.modelContext, operation: "local")
            XCTAssertThrowsError(try localSession.update(temporary) { $0.title = "Leaked" })

            // Metadata cannot reroute a model into the other graph.
            temporary.isTemporaryStorage = false
            try store.delete([temporary])
            XCTAssertEqual(store.threads.map(\.id), [local.id])
            try store.saveLocalChanges()
        }
        let relaunched = try ChatStore(localStoreURL: url)
        XCTAssertEqual(relaunched.threads.count, 1)
        XCTAssertEqual(relaunched.threads.first?.sortedQueuedTurns.map(\.prompt), ["Local queue"])
    }

    @MainActor
    func testStoreRejectsForeignThreadBeforeMutatingEitherGraph() throws {
        let store = try ChatStore(unavailableReason: "First explicit RAM fixture")
        let foreign = try ChatStore(unavailableReason: "Second explicit RAM fixture")
        let ownedThread = try store.createThread(mode: .local)
        let foreignThread = try foreign.createThread(mode: .local)
        XCTAssertThrowsError(try store.enqueue(
            prompt: "Unexpected", images: [], videos: [], documents: [], in: foreignThread
        ))
        XCTAssertThrowsError(try store.delete([ownedThread, foreignThread]))
        XCTAssertEqual(store.threads.map(\.id), [ownedThread.id])
        XCTAssertEqual(foreign.threads.map(\.id), [foreignThread.id])
        XCTAssertTrue(foreignThread.sortedQueuedTurns.isEmpty)
    }
}
