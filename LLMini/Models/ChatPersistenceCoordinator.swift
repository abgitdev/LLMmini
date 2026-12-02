import Foundation
import SwiftData

enum ChatPersistenceError: LocalizedError, Equatable {
    case contextUnavailable(operation: String)
    case foreignContext(operation: String)
    case foreignModel
    case detachedModel
    case missingModel
    case ambiguousIdentity
#if DEBUG
    case injectedSaveFailure(operation: String)
#endif

    var errorDescription: String? {
        switch self {
        case .contextUnavailable:
            "SwiftData model context is unavailable"
        case .foreignContext:
            "The model context does not belong to this chat store"
        case .foreignModel:
            "The model belongs to a different chat context"
        case .detachedModel:
            "The model is not attached to a chat context"
        case .missingModel:
            "The chat or task no longer exists in its original store"
        case .ambiguousIdentity:
            "More than one record has the requested identity"
#if DEBUG
        case .injectedSaveFailure(let operation):
            "Injected save failure: \(operation)"
#endif
        }
    }
}

/// The only boundary that inserts, deletes or explicitly saves chat models.
/// Store identity follows the actual context, never mutable storage metadata.
@MainActor
final class ChatPersistenceCoordinator {
    private var contexts: [ModelContext]
    private let didSave: (() -> Void)?
    private var admitsIsolatedTestContexts = false
#if DEBUG
    private var simulatedSaveFailureOperation: String?
    private var simulatedSaveFailureCount = 0
#endif

    init(contexts: [ModelContext] = [], didSave: (() -> Void)? = nil) {
        self.contexts = contexts
        self.didSave = didSave
    }

    func session(
        for context: ModelContext?,
        operation: String
    ) throws -> ChatPersistenceSession {
        guard let context else {
            throw ChatPersistenceError.contextUnavailable(operation: operation)
        }
        if !contexts.contains(where: { $0 === context }) {
            guard admitsIsolatedTestContexts else {
                throw ChatPersistenceError.foreignContext(operation: operation)
            }
            contexts.append(context)
        }
        return ChatPersistenceSession(context: context, coordinator: self)
    }

#if DEBUG
    /// Explicit fixture contexts only. This does not resolve or open a store.
    static func isolatedTestCoordinator(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> ChatPersistenceCoordinator {
        precondition(AppLaunchPolicy.isIsolatedTestHost(environment: environment))
        let coordinator = ChatPersistenceCoordinator()
        coordinator.admitsIsolatedTestContexts = true
        return coordinator
    }

    func simulateSaveFailure(operation: String, count: Int = 1) {
        simulatedSaveFailureOperation = operation
        simulatedSaveFailureCount = count
    }
#endif

    fileprivate func save(_ context: ModelContext, operation: String) throws {
#if DEBUG
        if simulatedSaveFailureOperation == operation, simulatedSaveFailureCount > 0 {
            simulatedSaveFailureCount -= 1
            if simulatedSaveFailureCount == 0 { simulatedSaveFailureOperation = nil }
            throw ChatPersistenceError.injectedSaveFailure(operation: operation)
        }
#endif
        try context.save()
        didSave?()
    }

    fileprivate func insert<T: PersistentModel>(_ model: T, in context: ModelContext) throws {
        if let existingContext = model.modelContext, existingContext !== context {
            throw ChatPersistenceError.foreignModel
        }
        context.insert(model)
    }

    fileprivate func delete<T: PersistentModel>(_ model: T, in context: ModelContext) throws {
        try validate(model, in: context)
        context.delete(model)
    }

    fileprivate func update<T: PersistentModel, Value>(
        _ model: T,
        in context: ModelContext,
        _ change: (T) throws -> Value
    ) throws -> Value {
        try validate(model, in: context)
        return try change(model)
    }

    fileprivate func validate<T: PersistentModel>(_ model: T, in context: ModelContext) throws {
        guard let modelContext = model.modelContext else {
            throw ChatPersistenceError.detachedModel
        }
        guard modelContext === context else {
            throw ChatPersistenceError.foreignModel
        }
        guard !model.isDeleted else {
            throw ChatPersistenceError.missingModel
        }
    }
}

/// Pins both the exact context and its owner while a delegated run is active.
/// No context escapes through this handle, and saves never roll back siblings.
@MainActor
final class ChatPersistenceSession {
    private let context: ModelContext
    private let coordinator: ChatPersistenceCoordinator

    fileprivate init(context: ModelContext, coordinator: ChatPersistenceCoordinator) {
        self.context = context
        self.coordinator = coordinator
    }

    func isReadableForPresentation(_ thread: ChatThread) -> Bool {
        !thread.isDeleted && thread.modelContext === context
    }

    func save(operation: String) throws {
        try coordinator.save(context, operation: operation)
    }

    /// Only an exclusively owned, autosave-disabled fact context may use this
    /// synchronous save/rollback boundary. A dirty starting context is refused.
    func requireCleanFactContext() throws {
        guard !context.autosaveEnabled && !context.hasChanges else {
            throw MemoryFactError.contextNotClean
        }
    }

    @discardableResult
    func cleanFactTransaction<Value>(operation: String, _ change: () throws -> Value) throws -> Value {
        try requireCleanFactContext()
        do {
            let result = try change()
            try save(operation: operation)
            return result
        } catch {
            context.rollback()
            throw error
        }
    }

    func insert<T: PersistentModel>(_ model: T) throws {
        try coordinator.insert(model, in: context)
    }

    func delete<T: PersistentModel>(_ model: T) throws {
        try coordinator.delete(model, in: context)
    }

    /// Queue removal is synchronous. First preserve all already-pending
    /// owner changes, then delete. A failed deletion can roll back only the
    /// deletion delta: no other task can interleave between these saves.
    func removeQueuedTurn(_ turn: QueuedTurn) throws {
        try coordinator.validate(turn, in: context)
        let attachments = turn.attachmentReceiptData.flatMap { try? PreparedAttachmentInput.decode($0).snapshot }
        let admitted = turn.admittedRunID != nil
        try save(operation: "prepare queued turn removal")
        try delete(turn)
        do {
            try save(operation: "remove queued turn")
            if !admitted { try? attachments?.removeOwnedCopies() }
        } catch {
            context.rollback()
            throw error
        }
    }

    @discardableResult
    func update<T: PersistentModel, Value>(_ model: T, _ change: (T) throws -> Value) throws -> Value {
        try coordinator.update(model, in: context, change)
    }

    /// Validate the complete mutation set before changing its first field.
    /// This is an in-memory ownership boundary; callers choose when to save.
    @discardableResult
    func mutate<Value>(
        _ models: [any PersistentModel],
        _ change: () throws -> Value
    ) throws -> Value {
        for model in models {
            try coordinator.validate(model, in: context)
        }
        return try change()
    }

    /// Resolve at the owner boundary after an await. Never search another
    /// store or silently bind a duplicate UUID to a different conversation.
    func thread(id: UUID) throws -> ChatThread {
#if DEBUG
        ConversationRenderProbe.record("persistence.thread")
#endif
        var query = FetchDescriptor<ChatThread>(predicate: #Predicate { $0.id == id })
        query.fetchLimit = 2
        let matches = try context.fetch(query).filter { !$0.isDeleted }
        guard matches.count <= 1 else { throw ChatPersistenceError.ambiguousIdentity }
        guard let thread = matches.first else { throw ChatPersistenceError.missingModel }
        return thread
    }

    func run(id: UUID, threadID: UUID) throws -> AgentRunRecord {
        _ = try thread(id: threadID)
        var query = FetchDescriptor<AgentRunRecord>(predicate: #Predicate { $0.id == id })
        query.fetchLimit = 2
        let matches = try context.fetch(query).filter { !$0.isDeleted }
        guard matches.count <= 1 else { throw ChatPersistenceError.ambiguousIdentity }
        guard let record = matches.first, record.thread?.id == threadID else {
            throw ChatPersistenceError.missingModel
        }
        return record
    }

    func message(id: PersistentIdentifier, threadID: UUID) throws -> StoredMessage {
        let thread = try thread(id: threadID)
        guard let message = thread.messages.first(where: { $0.persistentModelID == id && !$0.isDeleted }) else {
            throw ChatPersistenceError.missingModel
        }
        return message
    }
}

/// Context lifetime belongs to this owner handle; asynchronous services receive
/// value identities and resolve only when delivering a result to the owner.
@MainActor
struct ChatThreadReference {
    let session: ChatPersistenceSession
    let id: UUID

    func resolve() throws -> ChatThread { try session.thread(id: id) }

    func isReadableForPresentation(_ thread: ChatThread) -> Bool {
        thread.id == id && session.isReadableForPresentation(thread)
    }

    func run(id: UUID) -> ChatRunReference {
        ChatRunReference(thread: self, id: id)
    }
}

@MainActor
struct ChatRunReference {
    let thread: ChatThreadReference
    let id: UUID

    func resolve() throws -> AgentRunRecord {
        try thread.session.run(id: id, threadID: thread.id)
    }
}

/// Private persistence identity is confined to the owner, after admission has
/// been saved. It is never handed to inference or native tool services.
@MainActor
struct ChatMessageReference {
    let thread: ChatThreadReference
    let id: PersistentIdentifier

    func resolve() throws -> StoredMessage {
        try thread.session.message(id: id, threadID: thread.id)
    }
}

extension ChatPersistenceCoordinator {
    func reference(to thread: ChatThread, operation: String) throws -> ChatThreadReference {
        let session = try session(for: thread.modelContext, operation: operation)
        try session.update(thread) { _ in }
        guard !thread.isDeleted else { throw ChatPersistenceError.missingModel }
        return ChatThreadReference(session: session, id: thread.id)
    }
}

extension ChatPersistenceCoordinator: ChatRuntimeAccess {
    private func runtimeSession(for identity: ChatRuntimeIdentity) throws -> ChatPersistenceSession {
        guard let scope = identity.scope,
              let context = contexts.first(where: { ChatRuntimeScope.identity(for: $0) == scope }) else {
            throw ChatPersistenceError.foreignContext(operation: "resolve runtime chat")
        }
        return try session(for: context, operation: "resolve runtime chat")
    }

    func runtimeDescriptor(for identity: ChatRuntimeIdentity) throws -> ChatRuntimeDescriptor {
        try runtimeSession(for: identity).thread(id: identity.threadID).runtimeDescriptor
    }

    func resetContextUsage(for identity: ChatRuntimeIdentity) throws {
        let session = try runtimeSession(for: identity)
        let thread = try session.thread(id: identity.threadID)
        // Native authority/session invalidation has already happened. Preserve
        // the truthful live zero even when its durable metadata save fails.
        try session.update(thread) { $0.contextTokens = 0 }
        try session.save(operation: "save runtime context reset")
    }
}
