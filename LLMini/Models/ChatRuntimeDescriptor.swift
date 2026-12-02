import Foundation
import SwiftData

/// A conversation's durable UUID within one exact persistence context. The
/// scope is process-local; reacquiring a store creates a new runtime namespace.
struct ChatRuntimeIdentity: Hashable, Sendable {
    let scope: UUID?
    let threadID: UUID
}

/// Services can revalidate an identity after suspension without retaining or
/// fetching a persistence model themselves. Implemented by the registered owner.
@MainActor
protocol ChatRuntimeAccess: AnyObject {
    func runtimeDescriptor(for identity: ChatRuntimeIdentity) throws -> ChatRuntimeDescriptor
    func resetContextUsage(for identity: ChatRuntimeIdentity) throws
}

/// Immutable input to inference and Computer services. No live persistence
/// objects or framework identifiers leave the main-actor mapping boundary.
struct ChatRuntimeDescriptor: Equatable, Sendable {
    let identity: ChatRuntimeIdentity
    let systemPrompt: String
    let generationSettings: ChatGenerationSettings
    let historyLimit: Int
    let thinkingEnabled: Bool
    let reasoningStrength: ReasoningStrength
    let agentMode: Bool
    let projectContextEnabled: Bool
    let projectPath: String?
    let workspaceAccessMode: WorkspaceAccessMode
    let agentInstructionsEnabled: Bool
    let userMemoryEnabled: Bool
    let projectMemoryEnabled: Bool
    let agentMemoryReviewEnabled: Bool

    var id: UUID { identity.threadID }
    var kvCacheMode: KVCacheMode { generationSettings.kvCacheMode }
    var kvGroupSize: Int { generationSettings.kvGroupSize }
    var quantizedKVStart: Int { generationSettings.quantizedKVStart }
    var maxKVSize: Int { generationSettings.maxKVSize }
}

/// Retain namespace values, never contexts. Object addresses are only local
/// lookup accelerators and cannot escape as runtime conversation identity.
@MainActor
enum ChatRuntimeScope {
    private final class Entry {
        weak var context: ModelContext?
        let scope = UUID()

        init(context: ModelContext) {
            self.context = context
        }
    }

    private static var entries: [ObjectIdentifier: Entry] = [:]

    static func identity(for context: ModelContext) -> UUID {
        entries = entries.filter { $0.value.context != nil }
        let key = ObjectIdentifier(context)
        if let entry = entries[key], entry.context === context {
            return entry.scope
        }
        let entry = Entry(context: context)
        entries[key] = entry
        return entry.scope
    }
}

@MainActor
extension ChatThread {
    var runtimeIdentity: ChatRuntimeIdentity {
        ChatRuntimeIdentity(scope: modelContext.map { ChatRuntimeScope.identity(for: $0) }, threadID: id)
    }

    var runtimeDescriptor: ChatRuntimeDescriptor {
        ChatRuntimeDescriptor(
            identity: ChatRuntimeIdentity(
                scope: modelContext.map { ChatRuntimeScope.identity(for: $0) },
                threadID: id
            ),
            systemPrompt: systemPrompt,
            generationSettings: ChatGenerationSettings(thread: self),
            historyLimit: historyLimit,
            thinkingEnabled: thinkingEnabled,
            reasoningStrength: reasoningStrength,
            agentMode: agentMode,
            projectContextEnabled: projectContextEnabled,
            projectPath: projectPath,
            workspaceAccessMode: workspaceAccessMode,
            agentInstructionsEnabled: agentInstructionsEnabled,
            userMemoryEnabled: userMemoryEnabled,
            projectMemoryEnabled: projectMemoryEnabled,
            agentMemoryReviewEnabled: agentMemoryReviewEnabled
        )
    }
}
