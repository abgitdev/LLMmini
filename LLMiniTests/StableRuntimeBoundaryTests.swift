import Foundation
import SwiftData
import XCTest
@testable import LLMini

final class StableRuntimeBoundaryTests: XCTestCase {
    func testServiceSourcesDoNotDependOnPersistenceModelsOrIdentities() throws {
        let repository = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent()
        let services = repository.appendingPathComponent("LLMini/Services", isDirectory: true)
        let enumerator = try XCTUnwrap(FileManager.default.enumerator(
            at: services,
            includingPropertiesForKeys: [.isRegularFileKey],
            options: [.skipsHiddenFiles]
        ))
        let sources = enumerator.compactMap { $0 as? URL }
            .filter { $0.pathExtension == "swift" }
            .sorted { $0.path < $1.path }
        XCTAssertFalse(sources.isEmpty, "The guard must inspect the real service sources")

        // Owner adapters belong in Models/ViewModels. New service files, such
        // as a shared turn driver, inherit the same boundary automatically.
        // Bare ModelContainer and ObjectIdentifier are deliberately allowed.
        // The fully qualified MLX context is inference state, not SwiftData;
        // unqualified and SwiftData-qualified ModelContext remain forbidden.
        let forbidden = Set([
            "SwiftData", "ChatThread", "StoredMessage", "AgentRunRecord",
            "QueuedTurn", "FileCheckpointRecord", "ContextCompactionRecord",
            "ProjectRecord", "ModelContext",
            "PersistentIdentifier", "persistentModelID", "PersistentModel",
            "FetchDescriptor", "ChatStore", "ChatPersistenceCoordinator",
            "ChatPersistenceSession", "ChatThreadReference", "ChatRunReference",
        ])
        let identifier = try NSRegularExpression(pattern: #"\b[A-Za-z_][A-Za-z_0-9]*\b"#)
        for url in sources {
            let source = try String(contentsOf: url, encoding: .utf8)
            let code = Self.removingComments(from: source).replacingOccurrences(
                of: #"\bMLXLMCommon\s*\.\s*ModelContext\b"#,
                with: "NativeInferenceContext", options: .regularExpression)
            let matches = identifier.matches(in: code, range: NSRange(code.startIndex..., in: code))
            let violations = Set(matches.compactMap { match -> String? in
                guard let range = Range(match.range, in: code) else { return nil }
                let token = String(code[range])
                return forbidden.contains(token) ? token : nil
            })
            XCTAssertTrue(
                violations.isEmpty,
                "\(url.lastPathComponent) crosses the owner boundary: \(violations.sorted().joined(separator: ", "))"
            )
        }
    }

    @MainActor
    func testRuntimeAccessRejectsDetachedAndForeignScopesWithoutChangingTheChat() throws {
        let container = try TemporaryChatStore.makeContainer()
        let context = ModelContext(container)
        context.autosaveEnabled = false
        let thread = ChatThread(systemPrompt: "Owned instructions")
        thread.contextTokens = 73
        context.insert(thread)
        try context.save()
        let owner: any ChatRuntimeAccess = ChatPersistenceCoordinator(contexts: [context])
        let owned = thread.runtimeDescriptor
        let freshContext = ModelContext(container)
        let freshThread = try XCTUnwrap(freshContext.fetch(FetchDescriptor<ChatThread>()).first)
        let identities = [
            ChatRuntimeIdentity(scope: nil, threadID: thread.id),
            freshThread.runtimeDescriptor.identity,
        ]

        for identity in identities {
            XCTAssertEqual(identity.threadID, owned.identity.threadID)
            XCTAssertNotEqual(identity.scope, owned.identity.scope)
            XCTAssertThrowsError(try owner.runtimeDescriptor(for: identity)) {
                XCTAssertEqual($0 as? ChatPersistenceError,
                               .foreignContext(operation: "resolve runtime chat"))
            }
            XCTAssertThrowsError(try owner.resetContextUsage(for: identity)) {
                XCTAssertEqual($0 as? ChatPersistenceError,
                               .foreignContext(operation: "resolve runtime chat"))
            }
        }

        XCTAssertEqual(try owner.runtimeDescriptor(for: owned.identity), owned)
        XCTAssertEqual(thread.contextTokens, 73)
        XCTAssertFalse(context.hasChanges)
    }

    @MainActor
    func testDeletedRuntimeIdentityCannotFallBackToEqualUUIDInAnotherRegisteredContext() throws {
        let firstContext = ModelContext(try TemporaryChatStore.makeContainer())
        let secondContainer = try TemporaryChatStore.makeContainer()
        let secondContext = ModelContext(secondContainer)
        firstContext.autosaveEnabled = false
        secondContext.autosaveEnabled = false
        let original = ChatThread(systemPrompt: "Original")
        let other = ChatThread(systemPrompt: "Other store")
        other.id = original.id
        other.contextTokens = 91
        firstContext.insert(original)
        secondContext.insert(other)
        try firstContext.save()
        try secondContext.save()
        let owner: any ChatRuntimeAccess = ChatPersistenceCoordinator(contexts: [firstContext, secondContext])
        let identity = original.runtimeDescriptor.identity
        let otherSnapshot = other.runtimeDescriptor
        firstContext.delete(original)
        try firstContext.save()

        XCTAssertThrowsError(try owner.runtimeDescriptor(for: identity)) {
            XCTAssertEqual($0 as? ChatPersistenceError, .missingModel)
        }
        XCTAssertThrowsError(try owner.resetContextUsage(for: identity)) {
            XCTAssertEqual($0 as? ChatPersistenceError, .missingModel)
        }
        XCTAssertEqual(try owner.runtimeDescriptor(for: otherSnapshot.identity), otherSnapshot)
        XCTAssertEqual(other.contextTokens, 91)
        let verification = ModelContext(secondContainer)
        XCTAssertEqual(try verification.fetch(FetchDescriptor<ChatThread>()).first?.contextTokens, 91)
    }

    @MainActor
    func testRunReferenceRejectsAnotherChatsRunAndADeletedRun() throws {
        let context = ModelContext(try TemporaryChatStore.makeContainer())
        let owner = ChatPersistenceCoordinator(contexts: [context])
        let session = try owner.session(for: context, operation: "reference fixture")
        let first = ChatThread(title: "First")
        let second = ChatThread(title: "Second")
        try session.insert(first)
        try session.insert(second)
        let record = AgentRunRecord(goal: "Second chat task", thread: second)
        try session.insert(record)
        try session.save(operation: "reference fixture")
        let wrong = try owner.reference(to: first, operation: "first callback").run(id: record.id)
        let correct = try owner.reference(to: second, operation: "second callback").run(id: record.id)

        XCTAssertThrowsError(try wrong.resolve()) {
            XCTAssertEqual($0 as? ChatPersistenceError, .missingModel)
        }
        XCTAssertEqual(try correct.resolve().goal, "Second chat task")
        XCTAssertEqual(try correct.resolve().thread?.id, second.id)
        try session.delete(record)
        try session.save(operation: "delete reference fixture")
        XCTAssertThrowsError(try correct.resolve()) {
            XCTAssertEqual($0 as? ChatPersistenceError, .missingModel)
        }
    }

    @MainActor
    func testDuplicateThreadUUIDRejectsRuntimeAccessAndAnExistingReference() throws {
        let context = ModelContext(try TemporaryChatStore.makeContainer())
        let owner = ChatPersistenceCoordinator(contexts: [context])
        let first = ChatThread(systemPrompt: "First")
        first.contextTokens = 11
        context.insert(first)
        let reference = try owner.reference(to: first, operation: "callback")
        let identity = first.runtimeDescriptor.identity
        let duplicate = ChatThread(systemPrompt: "Duplicate")
        duplicate.id = first.id
        duplicate.contextTokens = 22
        context.insert(duplicate)
        try context.save()

        XCTAssertThrowsError(try reference.resolve()) {
            XCTAssertEqual($0 as? ChatPersistenceError, .ambiguousIdentity)
        }
        XCTAssertThrowsError(try owner.runtimeDescriptor(for: identity)) {
            XCTAssertEqual($0 as? ChatPersistenceError, .ambiguousIdentity)
        }
        XCTAssertThrowsError(try owner.resetContextUsage(for: identity)) {
            XCTAssertEqual($0 as? ChatPersistenceError, .ambiguousIdentity)
        }
        XCTAssertEqual(first.contextTokens, 11)
        XCTAssertEqual(duplicate.contextTokens, 22)
    }

    @MainActor
    func testDeferredOwnerCallbackRetainsScopeAcrossFirstSaveAndResolvesCurrentValues() async throws {
        weak var retainedContext: ModelContext?
        weak var retainedOwner: ChatPersistenceCoordinator?
        let callback: @MainActor () async throws -> ChatRuntimeDescriptor
        let originalIdentity: ChatRuntimeIdentity
        do {
            let context = ModelContext(try TemporaryChatStore.makeContainer())
            let owner = ChatPersistenceCoordinator(contexts: [context])
            let thread = ChatThread(systemPrompt: "Before save")
            context.insert(thread)
            let reference = try owner.reference(to: thread, operation: "deferred callback")
            originalIdentity = thread.runtimeDescriptor.identity
            retainedContext = context
            retainedOwner = owner
            // The suspended callback captures only the stable owner handle,
            // then resolves at delivery. It never retains a live chat model.
            callback = { [reference] in
                await Task.yield()
                return try reference.resolve().runtimeDescriptor
            }
            try context.save()
            thread.systemPrompt = "Changed before callback delivery"
            try context.save()
        }

        XCTAssertNotNil(retainedContext)
        XCTAssertNotNil(retainedOwner)
        let delivered = try await callback()
        XCTAssertEqual(delivered.identity, originalIdentity)
        XCTAssertEqual(delivered.systemPrompt, "Changed before callback delivery")
    }

    /// Keep newlines and token boundaries while excluding line and nested
    /// block comments. Runtime type names in explanations are not dependencies.
    private static func removingComments(from source: String) -> String {
        let characters = Array(source)
        var output = [Character]()
        output.reserveCapacity(characters.count)
        var index = 0
        var blockDepth = 0
        var lineComment = false
        var quoted = false
        var escaped = false
        while index < characters.count {
            let current = characters[index]
            let next: Character? = index + 1 < characters.count ? characters[index + 1] : nil
            if lineComment {
                output.append(current == "\n" ? "\n" : " ")
                lineComment = current != "\n"
            } else if blockDepth > 0 {
                if current == "/", next == "*" {
                    blockDepth += 1
                    output.append(contentsOf: [" ", " "])
                    index += 1
                } else if current == "*", next == "/" {
                    blockDepth -= 1
                    output.append(contentsOf: [" ", " "])
                    index += 1
                } else {
                    output.append(current == "\n" ? "\n" : " ")
                }
            } else if quoted {
                output.append(current)
                if escaped { escaped = false }
                else if current == "\\" { escaped = true }
                else if current == "\"" { quoted = false }
            } else if current == "/", next == "/" {
                lineComment = true
                output.append(contentsOf: [" ", " "])
                index += 1
            } else if current == "/", next == "*" {
                blockDepth = 1
                output.append(contentsOf: [" ", " "])
                index += 1
            } else {
                output.append(current)
                if current == "\"" { quoted = true }
            }
            index += 1
        }
        return String(output)
    }
}
