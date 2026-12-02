import Foundation
import SwiftData

enum MemoryFactStorage: String, Codable, Hashable, Sendable {
    case session
    case local
}

enum MemoryFactScope: Codable, Hashable, Sendable {
    case personal
    case workspace(AgentRuntime.WorkspaceRootBinding)
}

enum MemoryFactOrigin: Codable, Hashable, Sendable {
    case manual
    // Supplied by the actual approved call's owner, never parsed from model text.
    case agentTool(threadID: UUID, callID: UUID)
    /// Saved by the memory review of a chat (the "Review memory after answers"
    /// setting): the model chose the text and the person did not review it.
    case agentReview(threadID: UUID)

    /// The chat whose deletion takes the fact with it.
    var savingChat: UUID? {
        switch self {
        case .manual: nil
        case .agentTool(let threadID, _), .agentReview(let threadID): threadID
        }
    }

    var isUnreviewed: Bool { if case .agentReview = self { true } else { false } }
}

struct MemoryFactSnapshot: Codable, Equatable, Sendable, Identifiable {
    let id: UUID
    let revision: UUID
    let storage: MemoryFactStorage
    let scope: MemoryFactScope
    let text: String
    let createdAt: Date
    let updatedAt: Date
    let origin: MemoryFactOrigin
}

struct MemoryFactMutation: Equatable, Sendable {
    let fact: MemoryFactSnapshot
    let didChange: Bool
}

// Construction belongs to ChatStore, which revalidates every operation against
// its current exact registered chat context and current explicit storage choice.
// This module-internal value is not a security token supplied by model text;
// ChatStore and the approved-call adapter own its construction.
struct MemoryFactAccess: Hashable, Sendable {
    let repositoryID: UUID
    let chat: ChatRuntimeIdentity
    let storage: MemoryFactStorage
    let scope: MemoryFactScope
    let selectionRevision: UUID?
}

enum MemoryFactError: Error, Equatable {
    case localUnavailable
    case invalidStorageSelection
    case foreignAccess
    case accessChanged
    case workspaceChanged
    case missing
    case staleRevision
    case duplicateOf(UUID)
    case invalidText
    case capacityExceeded
    case corruptRecord
    case contextNotClean
}

// Dedicated private Local fact context uses the same ChatStore Local container.
// Origin records ownership without a SwiftData relation. ChatStore applies the
// deletion policy to both Local and session facts; manual facts are independent.
@Model
final class StoredMemoryFact {
    var id: UUID
    var revision: UUID
    var text: String
    var createdAt: Date
    var updatedAt: Date
    var scopeData: Data
    var originData: Data

    init(id: UUID, revision: UUID, text: String, createdAt: Date,
         updatedAt: Date, scopeData: Data, originData: Data) {
        self.id = id
        self.revision = revision
        self.text = text
        self.createdAt = createdAt
        self.updatedAt = updatedAt
        self.scopeData = scopeData
        self.originData = originData
    }
}

// ChatStore owns the concrete instance. No ModelContext/PersistentModel leaves
// this owner boundary through runtime/tool service responses.
@MainActor
protocol StructuredMemoryFactRepositoryContract: AnyObject {
    func list(_ access: MemoryFactAccess) throws -> [MemoryFactSnapshot]
    func remember(_ text: String, access: MemoryFactAccess,
                  origin: MemoryFactOrigin) throws -> MemoryFactMutation
    func update(id: UUID, expectedRevision: UUID, text: String,
                access: MemoryFactAccess) throws -> MemoryFactMutation
    func delete(id: UUID, expectedRevision: UUID,
                access: MemoryFactAccess) throws
    func clearSession()
}
