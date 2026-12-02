import Foundation
import SwiftData
import XCTest
@testable import LLMini

final class StoreMutationFailureTests: XCTestCase {
    @MainActor
    func testFailedLocalDeletionPreservesPendingTemporarySiblingAnswer() throws {
        let store = try ChatStore(unavailableReason: "Explicit cross-context deletion fixture")
        let local = try store.createThread(mode: .local)
        let temporary = try store.createThread(mode: .temporary)
        let session = try store.persistence.session(for: temporary.modelContext, operation: "seed temporary answer")
        let answer = StoredMessage(role: "assistant", content: "Saved")
        try session.insert(answer)
        try session.update(answer) { $0.thread = temporary }
        try session.save(operation: "seed temporary answer")
        answer.content = "Pending temporary answer"
        store.persistence.simulateSaveFailure(operation: "delete local chats")
        XCTAssertThrowsError(try store.delete([local]))
        XCTAssertEqual(answer.content, "Pending temporary answer")
        XCTAssertTrue(store.threads.contains { $0 === local })
        XCTAssertTrue(store.threads.contains { $0 === temporary })
        try session.save(operation: "save temporary answer")
        XCTAssertEqual(answer.content, "Pending temporary answer")
    }

    @MainActor
    func testDeletedThreadCannotAcquireQueuedInput() throws {
        let store = try ChatStore(unavailableReason: "Explicit deleted queue fixture")
        let thread = try store.createThread(mode: .local)
        let context = try XCTUnwrap(thread.modelContext)
        let session = try store.persistence.session(for: context, operation: "delete fixture")
        try session.delete(thread)
        XCTAssertThrowsError(try store.enqueue(prompt: "Do not revive chat", images: [], videos: [], documents: [], in: thread))
        try session.save(operation: "finish deletion")
        XCTAssertTrue(try context.fetch(FetchDescriptor<QueuedTurn>()).isEmpty)
        XCTAssertTrue(try context.fetch(FetchDescriptor<ChatThread>()).isEmpty)
    }

    @MainActor
    func testFailedChatCreationPreservesSiblingPendingAnswer() throws {
        let store = try ChatStore(unavailableReason: "Explicit mutation failure fixture")
        let thread = try store.createThread(mode: .local)
        let session = try store.persistence.session(for: thread.modelContext, operation: "seed answer")
        let answer = StoredMessage(role: "assistant", content: "Saved")
        try session.insert(answer)
        try session.update(answer) { $0.thread = thread }
        try session.save(operation: "seed answer")
        answer.content = "Pending response"
        store.persistence.simulateSaveFailure(operation: "create chat")
        XCTAssertThrowsError(try store.createThread(mode: .local))
        XCTAssertEqual(answer.content, "Pending response")
        try session.save(operation: "later save")
        let context = try XCTUnwrap(thread.modelContext)
        XCTAssertEqual(try context.fetch(FetchDescriptor<ChatThread>()).map(\.id), [thread.id])
        XCTAssertEqual(answer.content, "Pending response")
    }

    @MainActor
    func testFailedEnqueueCannotBecomeQueuedByLaterSave() throws {
        let store = try ChatStore(unavailableReason: "Explicit failed enqueue fixture")
        let thread = try store.createThread(mode: .local)
        store.persistence.simulateSaveFailure(operation: "enqueue turn")
        XCTAssertThrowsError(try store.enqueue(prompt: "Rejected input", images: [], videos: [], documents: [], in: thread))
        let session = try store.persistence.session(for: thread.modelContext, operation: "unrelated save")
        try session.save(operation: "unrelated save")
        XCTAssertTrue(thread.sortedQueuedTurns.isEmpty)
        let context = try XCTUnwrap(thread.modelContext)
        XCTAssertTrue(try context.fetch(FetchDescriptor<QueuedTurn>()).isEmpty)
    }

    @MainActor
    func testFailedQueueRemovalRestoresOnlyThatInput() throws {
        let store = try ChatStore(unavailableReason: "Explicit failed dequeue fixture")
        let thread = try store.createThread(mode: .local)
        let turn = try store.enqueue(prompt: "Keep this input", images: [], videos: [], documents: [], in: thread)
        thread.systemPrompt = "Unrelated pending setting"
        store.persistence.simulateSaveFailure(operation: "remove queued turn")
        XCTAssertThrowsError(try store.removeQueuedTurn(turn))
        XCTAssertEqual(thread.systemPrompt, "Unrelated pending setting")
        let session = try store.persistence.session(for: thread.modelContext, operation: "unrelated save")
        try session.save(operation: "unrelated save")
        XCTAssertEqual(thread.sortedQueuedTurns.map(\.id), [turn.id])
        try store.removeQueuedTurn(turn)
        XCTAssertTrue(thread.sortedQueuedTurns.isEmpty)
    }
}
