import Foundation

extension AgentUXPresentationPolicy {
    static func offersRetry(
        status: AgentRunStatus?,
        canRegenerate: Bool,
        hasSafeReplay: Bool
    ) -> Bool {
        status == .failed && canRegenerate && hasSafeReplay
    }
}

enum AgentRetryPresentationPolicy {
    /// Regenerate submits the original user wording as a new turn. It cannot
    /// preserve separately reviewed requirements or resolve uncertain effects.
    static func canReplay(
        prompt: String,
        state: AgentRuntime.AgentState?,
        hasCorruptState: Bool
    ) -> Bool {
        guard !hasCorruptState else { return false }
        guard let state else { return true }
        guard AgentRuntime.InterruptedToolCallPolicy.firstUnknownSideEffect(in: state) == nil,
              state.computerRecoveryStorage == nil,
              state.goalProgress == nil,
              state.councilConfiguration == nil
        else { return false }
        do {
            return state.taskContract == (try AgentTaskContractResolver.resolve(
                explicitUserPrompt: prompt
            ))
        } catch {
            return false
        }
    }
}

extension ChatController {
    func canRetryFailedAgentRun(in thread: ChatThread) -> Bool {
        guard !isGenerating,
              let assistant = thread.sortedMessages.last,
              let user = ConversationTurnPolicy.userForRegeneratingLastResponse(assistant, in: thread),
              let record = thread.runRecords
                .filter({ $0.parentRunIdentifier == nil })
                .max(by: { $0.updatedAt < $1.updatedAt }),
              record.kind == "agent" || record.kind == "agent-resume",
              record.status == .failed,
              record.goal == user.content,
              record.updatedAt >= user.timestamp
        else { return false }
        let state = record.runtimeState
        if let sourceID = state?.attachmentSnapshotStorage?.sourceUserMessageID,
           (try? Self.attachmentMessageID(user)) != sourceID {
            return false
        }
        return AgentUXPresentationPolicy.offersRetry(
            status: record.status,
            canRegenerate: canRegenerate(assistant, in: thread),
            hasSafeReplay: AgentRetryPresentationPolicy.canReplay(
                prompt: user.content,
                state: state,
                hasCorruptState: record.hasCorruptRuntimeState
            )
        )
    }
}
