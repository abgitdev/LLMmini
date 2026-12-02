import Foundation
import MLXLMCommon

extension ChatController {
    func canDeliverNow(_ turn: QueuedTurn, in thread: ChatThread) -> Bool {
        guard !admissionSuspended, pendingApproval == nil, pendingQuestion == nil,
              userPauseIntentRunID == nil, handoffPauseIntentRunID == nil,
              let control = activeAgentPass, control.isOpen, !control.interruptionRequested, !control.capture.wasRequested,
              activeAgentPassRunID == activeHandle?.id,
              turn.disposition == .steerCurrentRun, turn.admittedRunID == nil,
              let record = steeringRun(in: thread), record.id == turn.steeringRunID else { return false }
        return true
    }

    func presentationCanDeliverNow(_ turn: QueuedTurn, in thread: ChatThread) -> Bool {
        guard !admissionSuspended, pendingApproval == nil, pendingQuestion == nil,
              userPauseIntentRunID == nil, handoffPauseIntentRunID == nil,
              let control = activeAgentPass, control.isOpen, !control.interruptionRequested, !control.capture.wasRequested,
              activeAgentPassRunID == activeHandle?.id,
              turn.disposition == .steerCurrentRun, turn.admittedRunID == nil,
              let record = presentationSteeringRun(in: thread), record.id == turn.steeringRunID else { return false }
        return true
    }

    @discardableResult
    func deliverNow(_ turn: QueuedTurn, in thread: ChatThread) -> Bool {
        guard canDeliverNow(turn, in: thread) else { return false }
        return activeAgentPass?.interrupt() ?? false
    }

    func installDeliverNowTrace(_ control: AgentPassControl, context: ChatRunContext) {
        let capture = control.capture
        control.onRequest = {
            if let prior = context.pendingDeliverNowReceipt {
                context.diagnosticLane.record("deliver_now reuse_unmeasured interruptedPassID=\(prior) reason=another_interruption", sink: nil)
            }
            context.pendingDeliverNowReceipt = capture.passID
            context.diagnosticLane.record("deliver_now requested who=user passIndex=\(capture.passIndex) passID=\(capture.passID)", sink: nil)
        }
        // This receipt precedes Stop/handoff/error checks, even when no output
        // is admitted to history after the producer has joined.
        control.onJoin = {
            context.diagnosticLane.record("deliver_now joined passIndex=\(capture.passIndex) passID=\(capture.passID) cache=\(capture.cacheRetention)", sink: nil)
        }
    }

    func recordRepetitionNotice(passID: UUID, thread: ChatThread, runID: RunSupervisor.RunID,
                                runtime: RuntimeCoordinator, reachedLimit: Bool = false) throws {
        guard userPauseIntentRunID != runID, runtime.performIfRunning(runID, {}) else { throw CancellationError() }
        let identifier = passID.uuidString.lowercased()
        guard !thread.messages.contains(where: { $0.toolName == "generation_notice" && $0.toolRunIdentifier == identifier }) else { return }
        let notice = StoredMessage(role: "tool", content: reachedLimit
            ? String(localized: "The response reached the output limit.")
            : String(localized: "The model started repeating itself; the repeated part was cut."))
        notice.toolName = "generation_notice"; notice.toolRunIdentifier = identifier
        let session = try persistenceSession(thread.modelContext, operation: "save repetition notice")
        try session.insert(notice)
        do {
            try session.mutate([thread, notice]) { notice.thread = thread; thread.messages.append(notice) }
            try bindInsertedRuntimeModel(notice, in: thread)
            try session.save(operation: "save repetition notice")
        } catch {
            try session.update(thread) { $0.messages.removeAll { $0 === notice } }
            try session.delete(notice)
            throw error
        }
    }

    func retainInterruptedPass(_ capture: AgentPassCapture, previous: AgentTurnPassResult?,
        tools: [ToolSpec], context: ChatRunContext, runID: RunSupervisor.RunID,
        runtime: RuntimeCoordinator) async throws -> AgentTurnPassResult {
        guard userPauseIntentRunID != runID, runtime.performIfRunning(runID, {}) else { throw CancellationError() }
        let repeated = capture.repetition
        let completeCalls = repeated == nil ? previous?.calls ?? capture.calls
            : AgentRepetitionRetention.calls(capture, tools: tools, nativeGemma: runtime.engine.usesNativeGemmaTools,
                external: runtime.engine.isExternalMLXLoaded)
        let raw = repeated?.retained ?? context.stoppedAgentPassCapture?.snapshot ?? previous?.transcriptText ?? ""
        let display: String
        if repeated != nil {
            display = try AgentRepetitionRetention.pass(capture, tools: tools,
                nativeGemma: runtime.engine.usesNativeGemmaTools, external: runtime.engine.isExternalMLXLoaded).transcriptText
        } else {
            display = context.stoppedAgentPassCapture?.displaySnapshot ?? context.stoppedAgentPassDisplayText
                ?? ToolCallMarkupPresentationPolicy.visibleText(raw, toolNames: ToolCallMarkupPresentationPolicy.names(in: tools))
        }
        let retained = AgentStoppedPassCapture.displaySuffix(display)
        let parsed = ThinkingParser.parse(retained)
        // A fresh, closed history turn keeps the interrupted thought in its
        // original channel; raw incomplete tool markup never becomes a call.
        let thought = parsed.thinking ?? ""
        let history = (thought.isEmpty ? "" : "<think>" + thought + "</think>\n") + parsed.answer
        let textTokens = !capture.repetitionCountsAsStop ? await runtime.engine.retainedAgentTextTokenCount(history) : nil
        try Task.checkCancellation()
        guard userPauseIntentRunID != runID, runtime.performIfRunning(runID, {}) else { throw CancellationError() }
        if !capture.repetitionCountsAsStop {
        context.diagnosticLane.record("deliver_now retained passIndex=\(capture.passIndex) passID=\(capture.passID) tokensKept=\(textTokens.map(String.init) ?? "unmeasured") tokenCountBasis=retained_history_text_reencoded sampledIdsKept=unmeasured retainedRawBytes=\(AgentStoppedPassCapture.suffix(raw).utf8.count) retainedHistoryBytes=\(history.utf8.count) completeCallsKept=\(completeCalls.count) cache=\(capture.cacheRetention)", sink: nil)
        }
        if let current = context.currentMessage, !raw.isEmpty || !retained.isEmpty {
            let marker = "\n\n_(" + String(localized: "Interrupted") + ")_"
            let oldBytes = current.content.utf8.count
            updateOwnedModel(current) {
                $0.content = repeated == nil ? AgentStoppedPassCapture.suffix(raw) : history
                $0.stoppedAgentPassDisplayText = history + marker
            }
            context.assistantOutputBytes = max(0, context.assistantOutputBytes - oldBytes) + current.content.utf8.count
            context.displayTranscriptDivergedFromModelCache = true
        }
        completeStoppedAgentPassCapture(context: context, runtime: runtime)
        return AgentTurnPassResult(calls: NativeToolCallArgumentPolicy.typed(completeCalls, tools: tools),
            transcriptText: history, visibleText: history, stop: .cancelled,
            reasoningText: thought, wasInterrupted: true)
    }
}
