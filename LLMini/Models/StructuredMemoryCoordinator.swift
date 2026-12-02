import Foundation
import Observation

struct StructuredMemoryRememberApproval: Sendable {
    let access: MemoryFactAccess
    let text: String
    let callID: UUID
}

struct StructuredMemoryForgetApproval: Sendable {
    let access: MemoryFactAccess
    let fact: MemoryFactSnapshot
    let callID: UUID
}

struct MemoryFactCommit<Value> {
    let value: Value
    // A separate chat-meter save may fail after the fact itself committed.
    // The UI must keep the new fact/storage and offer a meter-save retry.
    let contextResetError: String?
}

@MainActor
@Observable
final class StructuredMemoryCoordinator {
    private let store: ChatStore
    @ObservationIgnored private let invalidateSessions: @MainActor () -> Void
    private(set) var revision = UUID()

    init(store: ChatStore, invalidateSessions: @escaping @MainActor () -> Void) {
        self.store = store
        self.invalidateSessions = invalidateSessions
    }

    func storage(for chat: ChatRuntimeIdentity) throws -> MemoryFactStorage {
        try store.memoryFactStorage(for: chat)
    }

    func localAvailable(for chat: ChatRuntimeIdentity) throws -> Bool {
        try store.canUseLocalMemoryFacts(for: chat)
    }

    func access(for chat: ChatRuntimeIdentity, scope: MemoryFactScope) throws -> MemoryFactAccess {
        try store.memoryFactAccess(for: chat, scope: scope)
    }

    func list(_ access: MemoryFactAccess) throws -> [MemoryFactSnapshot] {
        try store.structuredMemoryFacts.list(access)
    }

    func selectStorage(_ storage: MemoryFactStorage, for chat: ChatRuntimeIdentity) throws -> MemoryFactCommit<MemoryFactStorage> {
        let previous = try self.storage(for: chat)
        try store.setMemoryFactStorage(storage, for: chat)
        guard previous != storage else { return .init(value: storage, contextResetError: nil) }
        return .init(value: storage, contextResetError: changed(chat))
    }

    func remember(_ text: String, access: MemoryFactAccess, origin: MemoryFactOrigin = .manual) throws -> MemoryFactCommit<MemoryFactMutation> {
        let mutation = try store.structuredMemoryFacts.remember(text, access: access, origin: origin)
        return .init(value: mutation, contextResetError: mutation.didChange ? changed(access.chat) : nil)
    }

    func update(_ fact: MemoryFactSnapshot, text: String, access: MemoryFactAccess) throws -> MemoryFactCommit<MemoryFactMutation> {
        guard fact.scope == access.scope, fact.storage == access.storage else { throw MemoryFactError.foreignAccess }
        let mutation = try store.structuredMemoryFacts.update(id: fact.id, expectedRevision: fact.revision,
            text: text, access: access)
        return .init(value: mutation, contextResetError: mutation.didChange ? changed(access.chat) : nil)
    }

    func delete(_ fact: MemoryFactSnapshot, access: MemoryFactAccess) throws -> MemoryFactCommit<Void> {
        guard fact.scope == access.scope, fact.storage == access.storage else { throw MemoryFactError.foreignAccess }
        try store.structuredMemoryFacts.delete(id: fact.id, expectedRevision: fact.revision, access: access)
        return .init(value: (), contextResetError: changed(access.chat))
    }

    func retryContextReset(for chat: ChatRuntimeIdentity) throws {
        try store.persistence.resetContextUsage(for: chat)
    }

    private func changed(_ chat: ChatRuntimeIdentity) -> String? {
        // These happen only after the repository/selection commit returned.
        revision = UUID()
        invalidateSessions()
        do { try retryContextReset(for: chat); return nil }
        catch { return error.localizedDescription }
    }

    /// Harness review writes are bounded and do not invalidate the live prefix.
    /// The newly saved facts enter the next ordinary user turn.
    func saveAgentReview(_ response: String, chat: ChatRuntimeIdentity,
                         userEnabled: Bool, projectEnabled: Bool, projectPath: String?,
                         expectedWorkspace: AgentRuntime.WorkspaceRootBinding? = nil) throws {
        struct Review: Decodable { var user: [String]; var project: [String] }
        let answer = ThinkingParser.parse(response).answer
        guard let start = answer.firstIndex(of: "{"), let end = answer.lastIndex(of: "}"),
              let review = try? JSONDecoder().decode(Review.self, from: Data(answer[start...end].utf8)) else { return }
        var remaining = 1_024
        func save(_ facts: [String], scope: MemoryFactScope) throws {
            let access = try self.access(for: chat, scope: scope)
            for text in facts.prefix(8) {
                try Task.checkCancellation()
                let text = text.trimmingCharacters(in: .whitespacesAndNewlines)
                guard !text.isEmpty, text.count <= remaining, text.utf8.count <= 2_048 else { continue }
                _ = try store.structuredMemoryFacts.remember(text, access: access,
                    origin: .agentReview(threadID: chat.threadID))
                remaining -= text.count
            }
        }
        let current = try store.persistence.runtimeDescriptor(for: chat)
        if userEnabled, current.userMemoryEnabled { try save(review.user, scope: .personal) }
        if projectEnabled, current.projectMemoryEnabled, current.projectPath == projectPath,
           let projectPath, let expectedWorkspace,
           let currentWorkspace = try? AgentRuntime.WorkspaceRootBinding.capture(path: projectPath),
           currentWorkspace == expectedWorkspace {
            try save(review.project, scope: .workspace(expectedWorkspace))
        }
        revision = UUID()
    }

    func prepareRemember(_ text: String, scope: StructuredMemoryToolScope,
                         workspaceRootPath: String?, callID: UUID,
                         chat: ChatRuntimeIdentity,
                         expectedWorkspace: AgentRuntime.WorkspaceRootBinding? = nil) throws -> StructuredMemoryRememberApproval {
        let access = try toolAccess(chat: chat, scope: scope, path: workspaceRootPath, expectedWorkspace: expectedWorkspace)
        // Forces exact live owner validation before the approval is displayed.
        _ = try list(access)
        return .init(access: access, text: try MemoryFactPolicy.normalized(text), callID: callID)
    }

    func prepareForget(_ id: UUID, scope: StructuredMemoryToolScope,
                       workspaceRootPath: String?, callID: UUID,
                       chat: ChatRuntimeIdentity,
                       expectedWorkspace: AgentRuntime.WorkspaceRootBinding? = nil) throws -> StructuredMemoryForgetApproval? {
        let access = try toolAccess(chat: chat, scope: scope, path: workspaceRootPath, expectedWorkspace: expectedWorkspace)
        guard let fact = try list(access).first(where: { $0.id == id }) else { return nil }
        return .init(access: access, fact: fact, callID: callID)
    }

    // Tools retain their existing committed-context-meter callback. Do not
    // swallow a second persistence failure or report an uncommitted mutation.
    func commitRemember(_ approval: StructuredMemoryRememberApproval) throws -> MemoryFactMutation {
        try Task.checkCancellation()
        try validatePreparedAccess(approval.access)
        let mutation = try store.structuredMemoryFacts.remember(approval.text, access: approval.access,
            origin: .agentTool(threadID: approval.access.chat.threadID, callID: approval.callID))
        if mutation.didChange { revision = UUID(); invalidateSessions() }
        return mutation
    }

    func commitForget(_ approval: StructuredMemoryForgetApproval) throws {
        try Task.checkCancellation()
        try validatePreparedAccess(approval.access)
        guard approval.fact.storage == approval.access.storage,
              approval.fact.scope == approval.access.scope else { throw MemoryFactError.foreignAccess }
        try store.structuredMemoryFacts.delete(id: approval.fact.id,
            expectedRevision: approval.fact.revision, access: approval.access)
        revision = UUID()
        invalidateSessions()
    }

    private func validatePreparedAccess(_ approved: MemoryFactAccess) throws {
        let current: MemoryFactAccess
        switch approved.scope {
        case .personal:
            current = try toolAccess(chat: approved.chat, scope: .personal, path: nil, expectedWorkspace: nil)
        case .workspace(let binding):
            current = try toolAccess(chat: approved.chat, scope: .workspace, path: binding.path, expectedWorkspace: binding)
        }
        guard current == approved else { throw MemoryFactError.accessChanged }
    }

    private func toolAccess(chat: ChatRuntimeIdentity, scope: StructuredMemoryToolScope,
                            path: String?, expectedWorkspace: AgentRuntime.WorkspaceRootBinding?) throws -> MemoryFactAccess {
        let current = try store.persistence.runtimeDescriptor(for: chat)
        let factScope: MemoryFactScope
        switch scope {
        case .personal:
            guard path == nil else { throw MemoryFactError.accessChanged }
            factScope = .personal
        case .workspace:
            guard current.projectMemoryEnabled, current.agentMode,
                  let path, path == current.projectPath,
                  let expectedWorkspace, expectedWorkspace.path == path,
                  try AgentRuntime.WorkspaceRootBinding.capture(path: path) == expectedWorkspace else {
                throw MemoryFactError.workspaceChanged
            }
            factScope = .workspace(expectedWorkspace)
        }
        return try access(for: chat, scope: factScope)
    }

    func promptSnapshot(for chat: ChatRuntimeIdentity,
                        selection: PersistentMemorySelection) throws -> StructuredMemoryPromptSnapshot {
        let descriptor = try store.persistence.runtimeDescriptor(for: chat)
        let selection = try StructuredMemoryPromptSelection.resolve(frozen: selection, current: descriptor)
        // Prepared settings cannot silently attach another selected project.
        guard descriptor.projectPath == selection.projectRootPath
            || (!selection.projectMemoryEnabled && selection.projectRootPath == nil) else {
            throw MemoryFactError.workspaceChanged
        }
        var accesses: [MemoryFactAccess] = []
        var facts: [MemoryFactSnapshot] = []
        if selection.userMemoryEnabled {
            let personal = try access(for: chat, scope: .personal)
            accesses.append(personal); facts += try list(personal)
        }
        if selection.projectMemoryEnabled {
            guard selection.agentMode || descriptor.projectContextEnabled,
                  let path = selection.projectRootPath else { throw MemoryFactError.workspaceChanged }
            let workspace = try access(for: chat,
                scope: .workspace(AgentRuntime.WorkspaceRootBinding.capture(path: path)))
            accesses.append(workspace); facts += try list(workspace)
        }
        return try StructuredMemoryPromptSnapshot.make(facts: facts, accesses: accesses,
            storage: storage(for: chat))
    }
}

extension MemoryFactError: LocalizedError {
    var errorDescription: String? {
        switch self {
        case .localUnavailable: "Local memory is available only in a Local conversation with working local storage."
        case .invalidStorageSelection: "The memory storage selection is invalid."
        case .foreignAccess, .accessChanged: "Memory access changed. Reload the list and review your change again."
        case .workspaceChanged: "The selected project changed or is unavailable. Reload memory for the current project."
        case .missing: "This fact was deleted. Reload the list."
        case .staleRevision: "This fact changed after you opened it. Your draft is preserved; reload before saving."
        case .duplicateOf: "Another fact already has this text in the selected scope. No facts were merged."
        case .invalidText: "Enter a nonempty fact of at most 2,048 UTF-8 bytes, without null characters."
        case .capacityExceeded: "Memory has reached its size limit. Delete an unneeded fact before adding another."
        case .corruptRecord: "The memory store contains an invalid record. No change was saved."
        case .contextNotClean: "Memory storage has pending changes. No new change was saved."
        }
    }
}

// Persistence assembly stays with the registered owner adapter. Services receive
// the coordinator's immutable access/DTO interface rather than a ChatStore.
@MainActor
extension RuntimeCoordinator {
    func bindStructuredMemory(to store: ChatStore) {
        bindStructuredMemory(StructuredMemoryCoordinator(store: store, invalidateSessions: { [weak self] in
            self?.invalidateAllSessions()
        }))
    }
}
