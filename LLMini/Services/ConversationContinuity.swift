import Foundation
import MLXLMCommon

/// The repository snapshot a run put into its system prompt.
struct AgentFolderContextSnapshot: Codable, Hashable, Sendable {
    let rootPath: String
    let promptBlock: String
}

/// The exact MLX transcript an Agent run ended with. The next message in the
/// same chat extends it while the engine still holds that run's cache, so only
/// the final answer and the new message are prefilled.
struct AgentTranscriptContinuation {
    let sessionID: UUID
    let modelIdentifier: String
    let messages: [Chat.Message]
}

enum AgentTranscriptContinuationPolicy {
    /// Nil unless the live engine cache is exactly the one this transcript
    /// ended with and the first pass of the new run renders the same system
    /// prompt, tools and reasoning settings.
    static func usableMessages(
        _ continuation: AgentTranscriptContinuation?,
        loadedModelIdentifier: String?,
        liveSessionID: UUID?,
        fingerprintMatches: Bool,
        isEligibleRun: Bool
    ) -> [Chat.Message]? {
        guard isEligibleRun, fingerprintMatches, let continuation,
              continuation.modelIdentifier == loadedModelIdentifier,
              continuation.sessionID == liveSessionID
        else { return nil }
        return continuation.messages
    }
}

/// The GGUF Agent transcript a run ended with, without its system message.
/// Chat history keeps only user and assistant text, so a GGUF follow-up lost
/// the previous run's tool calls and results: the model no longer knew which
/// files it had read or what its commands printed. The next message in the same
/// chat continues this transcript instead, and llama.cpp reuses the cached
/// prefix wherever the rendered prompt still matches.
struct GGUFAgentTranscriptContinuation {
    let modelIdentifier: String
    /// The user turn that started the run. Edit, regenerate and every newer
    /// message change the latest user turn, which retires the transcript.
    let userMessageTimestamp: Date
    let userMessageContent: String
    let compactionCount: Int
    let messages: [GGUFChatMessage]
}

enum GGUFAgentTranscriptContinuationPolicy {
    static func usableMessages(
        _ continuation: GGUFAgentTranscriptContinuation?,
        loadedModelIdentifier: String?,
        latestHistoryUser: (timestamp: Date, content: String)?,
        compactionCount: Int,
        isEligibleRun: Bool
    ) -> [GGUFChatMessage]? {
        guard isEligibleRun, let continuation, let latestHistoryUser,
              continuation.modelIdentifier == loadedModelIdentifier,
              continuation.compactionCount == compactionCount,
              continuation.userMessageTimestamp == latestHistoryUser.timestamp,
              continuation.userMessageContent == latestHistoryUser.content,
              !continuation.messages.isEmpty
        else { return nil }
        return continuation.messages
    }

    /// The transcript to keep after a successful run: every message after the
    /// leading system prompt, then the final answer exactly as generated.
    static func continuation(
        messages: [GGUFChatMessage],
        finalOutput: String?,
        modelIdentifier: String?,
        userMessage: (timestamp: Date, content: String)?,
        compactionCount: Int
    ) -> GGUFAgentTranscriptContinuation? {
        guard let finalOutput, !finalOutput.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
              let modelIdentifier, let userMessage
        else { return nil }
        let conversation = Array(messages.drop { $0.role == "system" })
        guard conversation.contains(where: { $0.role == "user" }) else { return nil }
        return GGUFAgentTranscriptContinuation(
            modelIdentifier: modelIdentifier,
            userMessageTimestamp: userMessage.timestamp,
            userMessageContent: userMessage.content,
            compactionCount: compactionCount,
            messages: conversation + [GGUFChatMessage(role: "assistant", content: finalOutput)]
        )
    }
}

/// Weak activity registrations let caches recognize a queued turn even while
/// another conversation owns the engine. Retained inactive entries keep their
/// observer so a later queue insertion is visible without polling or a task.
@MainActor
final class ConversationCacheActivity {
    private struct Entry {
        weak var owner: AnyObject?
        let isLiveOrQueued: @MainActor () -> Bool
    }
    private var entries: [ChatRuntimeIdentity: Entry] = [:]

    func observe(_ identity: ChatRuntimeIdentity, owner: AnyObject,
                 isLiveOrQueued: @escaping @MainActor () -> Bool) {
        entries[identity] = .init(owner: owner, isLiveOrQueued: isLiveOrQueued)
    }

    func protectedIdentities(retaining identities: Set<ChatRuntimeIdentity>) -> Set<ChatRuntimeIdentity> {
        prune(retaining: identities)
        return Set(entries.compactMap { $0.value.isLiveOrQueued() ? $0.key : nil })
    }

    func prune(retaining identities: Set<ChatRuntimeIdentity>) {
        entries = entries.filter { $0.value.owner != nil
            && (identities.contains($0.key) || $0.value.isLiveOrQueued()) }
    }

    func invalidate(_ identity: ChatRuntimeIdentity?, preservingLiveOrQueued: Bool = false) {
        if let identity {
            if preservingLiveOrQueued, let entry = entries[identity], entry.owner != nil,
               entry.isLiveOrQueued() { return }
            entries.removeValue(forKey: identity)
        }
        else { entries.removeAll() }
    }
}

/// Optional follow-up transcripts share one budget for inactive conversations.
/// The latest thread and any live/queued thread keep their exact transcript,
/// including oversized text; a running turn consumes it before using it.
@MainActor
final class AgentContinuationCache {
    static let maximumCount = 8
    static let maximumBytes = 4 * 1_024 * 1_024
    private enum Key: Hashable {
        case native(ChatRuntimeIdentity), gguf(ChatRuntimeIdentity)
        var identity: ChatRuntimeIdentity {
            switch self { case .native(let id), .gguf(let id): return id }
        }
    }
    private var nativeValues: [ChatRuntimeIdentity: AgentTranscriptContinuation] = [:]
    private var ggufValues: [ChatRuntimeIdentity: GGUFAgentTranscriptContinuation] = [:]
    private var costs: [Key: Int] = [:]
    private var recency: [Key] = []
    private let countLimit: Int
    private let byteLimit: Int
    private let activity = ConversationCacheActivity()
    private(set) var totalBytes = 0

    init(maximumCount: Int = AgentContinuationCache.maximumCount,
         maximumBytes: Int = AgentContinuationCache.maximumBytes) {
        countLimit = max(0, maximumCount)
        byteLimit = max(0, maximumBytes)
    }

    @MainActor
    struct Native {
        fileprivate let cache: AgentContinuationCache
        var count: Int { cache.nativeValues.count }
        subscript(_ identity: ChatRuntimeIdentity) -> AgentTranscriptContinuation? {
            get { cache.touch(.native(identity)); return cache.nativeValues[identity] }
            nonmutating set { cache.insert(newValue, for: identity) }
        }
        @discardableResult
        func removeValue(forKey identity: ChatRuntimeIdentity) -> AgentTranscriptContinuation? {
            let value = cache.nativeValues[identity]
            cache.remove(.native(identity))
            return value
        }
    }

    @MainActor
    struct GGUF {
        fileprivate let cache: AgentContinuationCache
        var count: Int { cache.ggufValues.count }
        subscript(_ identity: ChatRuntimeIdentity) -> GGUFAgentTranscriptContinuation? {
            get { cache.touch(.gguf(identity)); return cache.ggufValues[identity] }
            nonmutating set { cache.insert(newValue, for: identity) }
        }
        @discardableResult
        func removeValue(forKey identity: ChatRuntimeIdentity) -> GGUFAgentTranscriptContinuation? {
            let value = cache.ggufValues[identity]
            cache.remove(.gguf(identity))
            return value
        }
    }

    var native: Native { .init(cache: self) }
    var gguf: GGUF { .init(cache: self) }

    func observeActivity(for identity: ChatRuntimeIdentity, owner: AnyObject,
                         isLiveOrQueued: @escaping @MainActor () -> Bool) {
        activity.prune(retaining: retainedIdentities)
        activity.observe(identity, owner: owner, isLiveOrQueued: isLiveOrQueued)
    }

    private var retainedIdentities: Set<ChatRuntimeIdentity> { Set(costs.keys.map(\.identity)) }

    private var protectedIdentities: Set<ChatRuntimeIdentity> {
        var protected = activity.protectedIdentities(retaining: retainedIdentities)
        if let recent = recency.last?.identity { protected.insert(recent) }
        return protected
    }

    var inactiveBytes: Int {
        let protected = protectedIdentities
        return costs.reduce(0) { $0 + (protected.contains($1.key.identity) ? 0 : $1.value) }
    }

    var inactiveCount: Int {
        let protected = protectedIdentities
        return costs.keys.filter { !protected.contains($0.identity) }.count
    }

    func invalidate(_ identity: ChatRuntimeIdentity?) {
        // A policy change drops old content, but its replacement still belongs
        // to this queued/live turn. Deletion's predicate is false; a full model
        // unload or Erase All discards all registrations unconditionally.
        activity.invalidate(identity, preservingLiveOrQueued: identity != nil)
        if let identity {
            remove(.native(identity)); remove(.gguf(identity))
        } else {
            nativeValues.removeAll(); ggufValues.removeAll()
            costs.removeAll(); recency.removeAll(); totalBytes = 0
        }
    }

    private func touch(_ key: Key) {
        guard costs[key] != nil else { return }
        recency.removeAll { $0 == key }
        recency.append(key)
        trim()
    }

    private func remove(_ key: Key) {
        if let cost = costs.removeValue(forKey: key) { totalBytes -= cost }
        recency.removeAll { $0 == key }
        switch key {
        case .native(let identity): nativeValues.removeValue(forKey: identity)
        case .gguf(let identity): ggufValues.removeValue(forKey: identity)
        }
    }

    private func trim() {
        let protected = protectedIdentities
        var inactive = recency.filter { !protected.contains($0.identity) }
        var inactiveBytes = inactive.reduce(0) { $0 + (costs[$1] ?? 0) }
        while inactive.count > countLimit || inactiveBytes > byteLimit {
            guard !inactive.isEmpty else { break }
            let oldest = inactive.removeFirst()
            inactiveBytes -= costs[oldest] ?? 0
            remove(oldest)
        }
        activity.prune(retaining: retainedIdentities)
    }

    private func admit(_ key: Key, bytes: Int) {
        remove(key)
        costs[key] = bytes; totalBytes += bytes; recency.append(key)
    }

    private func insert(_ value: AgentTranscriptContinuation?, for identity: ChatRuntimeIdentity) {
        guard let value else { remove(.native(identity)); return }
        var bytes = value.modelIdentifier.utf8.count + 128
        let generator = DefaultMessageGenerator()
        for message in value.messages {
            // Media can own tensors or external resources whose resident size
            // cannot be inferred from a transcript's text representation.
            guard message.images.isEmpty, message.videos.isEmpty, message.audios.isEmpty,
                  let data = try? JSONSerialization.data(withJSONObject: generator.generate(message: message)) else {
                remove(.native(identity)); return
            }
            bytes += data.count + 64
        }
        admit(.native(identity), bytes: bytes)
        nativeValues[identity] = value
        trim()
    }

    private func insert(_ value: GGUFAgentTranscriptContinuation?, for identity: ChatRuntimeIdentity) {
        guard let value else { remove(.gguf(identity)); return }
        var bytes = value.modelIdentifier.utf8.count + value.userMessageContent.utf8.count + 128
        for message in value.messages {
            guard message.mediaPaths.isEmpty, message.mediaData.isEmpty,
                  let calls = try? JSONEncoder().encode(message.toolCalls) else {
                remove(.gguf(identity)); return
            }
            let strings = [message.role, message.content, message.name ?? "", message.recipient ?? "",
                message.toolCallID ?? "", message.nativeContent ?? "", message.reasoningContent ?? ""]
            let cost = strings.reduce(calls.count + 64) { $0 + $1.utf8.count }
            bytes += cost
        }
        admit(.gguf(identity), bytes: bytes)
        ggufValues[identity] = value
        trim()
    }
}
