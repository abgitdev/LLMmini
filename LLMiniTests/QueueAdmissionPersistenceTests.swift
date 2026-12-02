import Foundation
import MLXLMCommon
import SwiftData
import XCTest
import os
@testable import LLMini

final class QueueAdmissionPersistenceTests: XCTestCase {
    @MainActor
    func testEditQueuedRequestMovesTextToEmptyDraftAndRemovesItDurably() throws {
        let f = try makeFixture(), draft = ComposerDraft()
        let turn = try f.enqueue(prompt: "Review the café layout. 😀")
        XCTAssertTrue(f.controller.editQueuedTurn(turn, into: draft))
        XCTAssertEqual(draft.text, "Review the café layout. 😀")
        XCTAssertTrue(f.thread.visibleQueuedTurns.isEmpty)
        XCTAssertTrue(try f.freshThread().visibleQueuedTurns.isEmpty)
    }

    @MainActor
    func testEditQueuedRequestPrependsWithoutChangingDraftOrLosingAttachments() throws {
        let f = try makeFixture(), draft = ComposerDraft()
        let turn = try f.enqueue(prompt: "First request\nKeep this line.")
        let image = f.directory.appendingPathComponent("image.png")
        let video = f.directory.appendingPathComponent("video.mov")
        let document = f.directory.appendingPathComponent("notes.txt")
        let existing = f.directory.appendingPathComponent("draft.txt")
        turn.imagePaths = [image.path]; turn.videoPaths = [video.path]; turn.documentPaths = [document.path]
        draft.text = "  Existing draft\nwith trailing space "
        draft.images = [image]; draft.documents = [existing]
        XCTAssertTrue(f.controller.editQueuedTurn(turn, into: draft))
        XCTAssertEqual(draft.text, "First request\nKeep this line.\n\n  Existing draft\nwith trailing space ")
        XCTAssertEqual(draft.images, [image]); XCTAssertEqual(draft.videos, [video])
        XCTAssertEqual(draft.documents, [document, existing])
        XCTAssertTrue(try f.freshThread().visibleQueuedTurns.isEmpty)
    }

    @MainActor
    func testEditQueuedRequestSaveFailuresLeaveQueueAndDraftIntact() throws {
        for operation in ["prepare queued turn removal", "remove queued turn"] {
            let f = try makeFixture(), draft = ComposerDraft()
            let turn = try f.enqueue(prompt: "Do not lose this request.")
            draft.text = "Keep my draft"; draft.documents = [f.directory.appendingPathComponent("draft.txt")]
            let before = draft.snapshot, id = turn.id
            f.persistence.simulateSaveFailure(operation: operation)
            XCTAssertFalse(f.controller.editQueuedTurn(turn, into: draft), operation)
            XCTAssertEqual(draft.snapshot, before)
            XCTAssertEqual(f.thread.visibleQueuedTurns.map(\.id), [id])
            XCTAssertEqual(try f.freshThread().visibleQueuedTurns.map(\.id), [id])
            XCTAssertNotNil(f.controller.agentPersistenceWarning)
        }
    }

    @MainActor
    func testEditQueuedRequestRejectsAdmittedDeletedAndUnpersistedInputs() throws {
        let f = try makeFixture(), draft = ComposerDraft()
        draft.text = "Keep my draft"
        let turn = try f.enqueue()
        turn.admittedRunID = UUID(); try f.context.save()
        XCTAssertFalse(f.controller.editQueuedTurn(turn, into: draft))
        let removed = try f.enqueue(); f.controller.removeQueuedTurn(removed)
        XCTAssertFalse(f.controller.editQueuedTurn(removed, into: draft))
        XCTAssertFalse(f.controller.editQueuedTurn(QueuedTurn(prompt: "Unsaved"), into: draft))
        XCTAssertEqual(draft.text, "Keep my draft")
    }

    @MainActor
    func testEditQueuedRequestSupportsScheduledInterruptAndSteeringInputs() throws {
        let f = try makeFixture()
        for disposition: QueuedTurnDisposition in [.afterCurrentRun, .interruptAndApply, .steerCurrentRun] {
            let draft = ComposerDraft()
            let turn = QueuedTurn(prompt: disposition.rawValue, scheduledFor: .distantFuture,
                disposition: disposition, thread: f.thread)
            f.context.insert(turn); try f.context.save()
            XCTAssertTrue(f.controller.editQueuedTurn(turn, into: draft))
            XCTAssertEqual(draft.text, disposition.rawValue)
            XCTAssertTrue(try f.freshThread().visibleQueuedTurns.isEmpty)
        }
    }

    @MainActor
    func testFailedSteeringDeliveryCannotBecomeAdmittedAfterLaterSaveOrResume() async throws {
        let f = try makeFixture()
        defer { withExtendedLifetime(f) {} }
        let record = AgentRunRecord(kind: "agent", goal: "Inspect", status: .running, thread: f.thread)
        let state = AgentRuntime.AgentState(id: record.id, task: "Inspect")
        record.runtimeState = state
        f.context.insert(record)
        let turn = QueuedTurn(prompt: "What stage are you at?", disposition: .steerCurrentRun, thread: f.thread)
        turn.steeringRunID = state.id
        f.context.insert(turn); try f.context.save()
        var proposed = state
        proposed.steeringCorrectionsStorage = [.init(id: turn.id, text: turn.prompt, appliedAfterStep: 0)]
        f.persistence.simulateSaveFailure(operation: "deliver run message")
        XCTAssertThrowsError(try f.controller.commitSteeringDelivery(proposed, turns: [turn], in: f.thread, record: record))
        try f.context.save()
        let saved = try f.freshThread()
        XCTAssertNil(saved.queuedTurns.first?.admittedRunID)
        XCTAssertFalse(saved.messages.contains { $0.isUser && $0.content == turn.prompt })
        XCTAssertTrue(saved.runRecords.first?.runtimeState?.steeringCorrectionsStorage?.isEmpty ?? true)
        let actor = AgentRuntime.StateStore(state: state)
        do {
            try await actor.commitSteering(proposed.steeringCorrectionsStorage!) { _ in throw CocoaError(.fileWriteNoPermission) }
            XCTFail("Injected save failure must propagate")
        } catch { }
        let snapshot = await actor.snapshot()
        XCTAssertTrue(snapshot.steeringCorrectionsStorage?.isEmpty ?? true)
        await f.stop()
    }

    @MainActor
    func testMessagesDuringPreflightAndAwaitedRecountReachTheSameEnginePass() async throws {
        for native in [true, false] {
            let f = try makeFixture(native: native)
            f.thread.agentMode = true; f.thread.projectPath = f.directory.path
            f.thread.workspaceAccessMode = .fullAccessAndCommands
            try Data("fixture".utf8).write(to: f.directory.appendingPathComponent("input.txt"))
            let question = "What stage are you at?"
            let secondMessage = "Keep the existing layout."
            var calls = 0, queued = false, recountEntered = false, releaseRecount = false
            var prefix: [Data] = []
            func queueDuringPreparation(_ rows: [(String, String)]) async throws {
                if calls == 1, !queued {
                    prefix = rows.map { Data(($0.0 + "\0" + $0.1).utf8) }
                    queued = true
                    XCTAssertTrue(f.controller.enqueue(prompt: question, images: [], videos: [], docs: [], scheduledFor: nil,
                        disposition: .steerCurrentRun, thread: f.thread, runtime: f.runtime))
                }
                if calls == 1, rows.contains(where: { $0.1.contains(question) }), !recountEntered {
                    recountEntered = true
                    while !releaseRecount { try await Task.sleep(for: .milliseconds(5)) }
                }
            }
            func checkEngineInput(_ rows: [(String, String)]) {
                calls += 1
                if calls == 2 {
                    XCTAssertTrue(queued)
                    XCTAssertEqual(rows.prefix(prefix.count).map { Data(($0.0 + "\0" + $0.1).utf8) }, prefix)
                    let first = rows.indices.filter { rows[$0].1.contains(question) }
                    let second = rows.indices.filter { rows[$0].1.contains(secondMessage) }
                    XCTAssertEqual(first.count, 1); XCTAssertEqual(second.count, 1)
                    XCTAssertLessThan(first.first ?? Int.max, second.first ?? -1)
                    XCTAssertTrue(rows.last?.1.contains(secondMessage) == true)
                }
            }
            if native {
                f.engine._installMLXFullHistoryTestingRuntime(preflight: { rows, _ in
                    try await queueDuringPreparation(rows.map { ($0.role.rawValue, $0.content) }); return 64
                }) { system, rows, _ in
                    checkEngineInput([("system", system)] + rows.map { ($0.role.rawValue, $0.content) })
                    return AsyncThrowingStream { continuation in
                        if calls <= 2 {
                            if calls == 2 { continuation.yield(.chunk("I am checking the remaining tests.")) }
                            continuation.yield(.toolCall(ToolCall(function: .init(name: "read_file", arguments: ["path": .string("input.txt")]))))
                        } else { continuation.yield(.chunk("The original inspection is complete.")) }
                        continuation.yield(.info(GenerateCompletionInfo(promptTokenCount: 64,
                            generationTokenCount: 8, promptTime: 0.01, generationTime: 0.01)))
                        continuation.finish()
                    }
                }
            } else {
                f.engine._installGGUFTestingRuntime(preflight: { rows, _ in
                    try await queueDuringPreparation(rows.map { ($0.role, $0.content) }); return 64
                }) { rows, _, _, _ in
                    AsyncThrowingStream { continuation in
                        Task { @MainActor in
                            checkEngineInput(rows.map { ($0.role, $0.content) })
                            let call = #"<llmini_tool_call>{"name":"read_file","arguments":{"path":"input.txt"}}</llmini_tool_call>"#
                            continuation.yield(.chunk(calls == 1 ? call : calls == 2
                                ? "I am checking the remaining tests.\n" + call : "The original inspection is complete."))
                            continuation.yield(.info(GGUFGenerationInfo(promptTokenCount: 64, generationTokenCount: 8, tokensPerSecond: 10)))
                            continuation.finish()
                        }
                    }
                }
            }
            XCTAssertTrue(f.controller.send(prompt: "Inspect the fixture.", images: [], videos: [], docs: [], thread: f.thread, runtime: f.runtime))
            for _ in 0..<500 where !recountEntered { try await Task.sleep(for: .milliseconds(5)) }
            XCTAssertTrue(recountEntered, "The adapter must be suspended in the recount after the first tail")
            XCTAssertEqual(calls, 1)
            XCTAssertTrue(f.controller.enqueue(prompt: secondMessage, images: [], videos: [], docs: [], scheduledFor: nil,
                disposition: .steerCurrentRun, thread: f.thread, runtime: f.runtime))
            releaseRecount = true
            for _ in 0..<500 where f.controller.isActive(thread: f.thread) { try await Task.sleep(for: .milliseconds(10)) }
            await f.stop()
            XCTAssertTrue(queued); XCTAssertEqual(calls, 3)
            let saved = try f.freshThread()
            XCTAssertEqual(saved.messages.filter { $0.isUser && $0.content == question }.count, 1)
            XCTAssertEqual(saved.queuedTurns.filter { $0.prompt == question && $0.admittedRunID != nil }.count, 1)
            XCTAssertEqual(saved.messages.filter { $0.isUser && $0.content == secondMessage }.count, 1)
            XCTAssertEqual(saved.queuedTurns.filter { $0.prompt == secondMessage && $0.admittedRunID != nil }.count, 1)
            let trace = saved.runRecords.first?.runtimeState?.executionTrace.map(\.summary) ?? []
            XCTAssertEqual(trace.filter { $0 == "message delivered before generation: pass=1" }.count, 2)
        }
    }

    @MainActor
    func testDeliverNowIsUnavailableThroughoutADelegatedGeneration() async throws {
        for native in [true, false] {
            let f = try makeFixture(native: native), cancelled = GenerationProbe()
            f.thread.agentMode = true; f.thread.projectPath = f.directory.path
            f.thread.workspaceAccessMode = .fullAccessAndCommands; f.thread.subagentsEnabled = true
            let message = "What did the delegated inspection find?"
            var streams = 0, childEntered = false
            var releaseChild: (() -> Void)?
            if native {
                f.engine._installMLXFullHistoryTestingRuntime(preflight: { _, _ in 64 }) { _, rows, _ in
                    streams += 1
                    if streams == 1 {
                        XCTAssertTrue(f.controller.enqueue(prompt: message, images: [], videos: [], docs: [], scheduledFor: nil,
                            disposition: .steerCurrentRun, thread: f.thread, runtime: f.runtime))
                    }
                    if streams == 3 { XCTAssertEqual(rows.filter { $0.role == .user && $0.content.contains(message) }.count, 1) }
                    return AsyncThrowingStream { continuation in
                        if streams == 2 {
                            childEntered = true
                            continuation.onTermination = { reason in if case .cancelled = reason { cancelled.record() } }
                            releaseChild = {
                                continuation.yield(.chunk("The delegated fixture inspection found no changes to make."))
                                continuation.yield(.info(GenerateCompletionInfo(promptTokenCount: 64, generationTokenCount: 8, promptTime: 0.01, generationTime: 0.01)))
                                continuation.finish()
                            }
                        } else {
                            if streams == 1 {
                                continuation.yield(.toolCall(ToolCall(function: .init(name: "delegate_task", arguments: ["task": .string("Inspect the synthetic fixture and report.")]))))
                            } else { continuation.yield(.chunk("The delegated inspection is complete; no file was changed.")) }
                            continuation.yield(.info(GenerateCompletionInfo(promptTokenCount: 64, generationTokenCount: 8, promptTime: 0.01, generationTime: 0.01)))
                            continuation.finish()
                        }
                    }
                }
            } else {
                f.engine._installGGUFTestingRuntime(preflight: { _, _ in 64 }) { rows, _, _, _ in
                    AsyncThrowingStream { continuation in
                        Task { @MainActor in
                            streams += 1
                            if streams == 1 {
                                XCTAssertTrue(f.controller.enqueue(prompt: message, images: [], videos: [], docs: [], scheduledFor: nil,
                                    disposition: .steerCurrentRun, thread: f.thread, runtime: f.runtime))
                            }
                            if streams == 3 { XCTAssertEqual(rows.filter { $0.role == "user" && $0.content.contains(message) }.count, 1) }
                            if streams == 2 {
                                childEntered = true
                                continuation.onTermination = { reason in if case .cancelled = reason { cancelled.record() } }
                                releaseChild = {
                                    continuation.yield(.chunk("The delegated fixture inspection found no changes to make."))
                                    continuation.yield(.info(GGUFGenerationInfo(promptTokenCount: 64, generationTokenCount: 8, tokensPerSecond: 10)))
                                    continuation.finish()
                                }
                            } else {
                                continuation.yield(.chunk(streams == 1
                                    ? #"<llmini_tool_call>{"name":"delegate_task","arguments":{"task":"Inspect the synthetic fixture and report."}}</llmini_tool_call>"#
                                    : "The delegated inspection is complete; no file was changed."))
                                continuation.yield(.info(GGUFGenerationInfo(promptTokenCount: 64, generationTokenCount: 8, tokensPerSecond: 10)))
                                continuation.finish()
                            }
                        }
                    }
                }
            }
            do {
                XCTAssertTrue(f.controller.send(prompt: "Delegate the fixture inspection.", images: [], videos: [], docs: [], thread: f.thread, runtime: f.runtime))
                for _ in 0..<400 where !childEntered { try await Task.sleep(for: .milliseconds(5)) }
                XCTAssertTrue(childEntered); XCTAssertEqual(streams, 2)
                XCTAssertNil(f.controller.activeAgentPass)
                // Admission during a pending side-effecting tool keeps the
                // existing refusal; it must not fall through to its child run.
                XCTAssertFalse(f.controller.enqueue(prompt: "A later delegated message", images: [], videos: [], docs: [], scheduledFor: nil,
                    disposition: .steerCurrentRun, thread: f.thread, runtime: f.runtime))
                let queued = try XCTUnwrap(f.thread.visibleQueuedTurns.first)
                XCTAssertEqual(queued.steeringRunID, f.thread.runRecords.first { $0.kind == "agent" }?.id,
                    "A message queued during delegation still belongs to the parent")
                XCTAssertFalse(f.controller.canDeliverNow(queued, in: f.thread))
                XCTAssertFalse(f.controller.deliverNow(queued, in: f.thread))
                try await Task.sleep(for: .milliseconds(30))
                XCTAssertEqual(cancelled.calls, 0); XCTAssertEqual(streams, 2); XCTAssertNil(queued.admittedRunID)
                try XCTUnwrap(releaseChild)(); releaseChild = nil
                for _ in 0..<600 where f.controller.isGenerating { try await Task.sleep(for: .milliseconds(10)) }
                XCTAssertFalse(f.controller.isGenerating); XCTAssertEqual(cancelled.calls, 0)
                let saved = try f.freshThread()
                XCTAssertEqual(saved.messages.filter { $0.isUser && $0.content == message }.count, 1)
                XCTAssertFalse(saved.messages.contains { $0.stoppedAgentPassDisplayText != nil })
                await f.stop()
            } catch { releaseChild?(); await f.stop(); throw error }
        }
    }

    @MainActor
    func testDelegatedTerminalUsesTheParentsNoCommandsClosure() async throws {
        for native in [true, false] {
            let f = try makeFixture(native: native)
            f.thread.agentMode = true; f.thread.projectPath = f.directory.path
            f.thread.workspaceAccessMode = .fullAccessAndCommands
            f.thread.subagentsEnabled = true
            CommandHandlingPolicy.apply(.none, to: f.thread)
            var passes = 0, childSawRefusal = false
            func next(_ rows: [(String, String)]) throws -> String {
                passes += 1
                guard passes <= 10 else { throw CocoaError(.coderInvalidValue) }
                if passes == 1 {
                    return #"<llmini_tool_call>{"name":"delegate_task","arguments":{"task":"Try the fixture terminal once, then report the refusal."}}</llmini_tool_call>"#
                }
                if passes == 2 {
                    XCTAssertNil(f.controller.activeAgentPass, "A child must not publish a parent pass control")
                    return #"<llmini_tool_call>{"name":"terminal","arguments":{"command":"touch child-forbidden.txt"}}</llmini_tool_call>"#
                }
                if passes == 3 {
                    childSawRefusal = rows.contains { $0.1.contains(CommandHandlingPolicy.refusalInstruction) }
                    XCTAssertTrue(childSawRefusal, "The child must receive the actual terminal refusal")
                }
                return "The command was refused; no command was executed."
            }
            if native {
                f.engine._installMLXFullHistoryTestingRuntime(preflight: { _, _ in 64 }) { _, rows, _ in
                    let raw = try next(rows.map { ($0.role.rawValue, $0.content) })
                    return AsyncThrowingStream { continuation in
                        if passes <= 2 {
                            for call in AgentCompletedCallPrefix.calls(in: raw, tools: []) { continuation.yield(.toolCall(call)) }
                        } else { continuation.yield(.chunk(raw)) }
                        continuation.yield(.info(GenerateCompletionInfo(promptTokenCount: 64, generationTokenCount: 8,
                            promptTime: 0.01, generationTime: 0.01)))
                        continuation.finish()
                    }
                }
            } else {
                f.engine._installGGUFTestingRuntime(preflight: { _, _ in 64 }) { rows, _, _, _ in
                    AsyncThrowingStream { continuation in
                        Task { @MainActor in
                            do {
                                continuation.yield(.chunk(try next(rows.map { ($0.role, $0.content) })))
                                continuation.yield(.info(GGUFGenerationInfo(promptTokenCount: 64, generationTokenCount: 8, tokensPerSecond: 10)))
                                continuation.finish()
                            } catch { continuation.finish(throwing: error) }
                        }
                    }
                }
            }
            XCTAssertTrue(f.controller.send(prompt: "Delegate the fixture command check.", images: [], videos: [], docs: [],
                thread: f.thread, runtime: f.runtime))
            for _ in 0..<600 where f.controller.isGenerating { try await Task.sleep(for: .milliseconds(10)) }
            XCTAssertFalse(f.controller.isGenerating); XCTAssertTrue(childSawRefusal)
            XCTAssertNil(f.controller.pendingApproval)
            XCTAssertFalse(FileManager.default.fileExists(atPath: f.directory.appendingPathComponent("child-forbidden.txt").path))
            let saved = try f.freshThread()
            XCTAssertFalse(saved.runRecords.first?.runtimeState?.subagentStepsStorage?.isEmpty ?? true)
            await f.stop()
        }
    }

    @MainActor
    func testDeliverNowThroughNativeAndGGUFAdaptersRetainsPartialAndCompleteWork() async throws {
        for native in [true, false] {
            for phase in ["prefill", "reasoning", "answer"] {
                let f = try makeFixture(native: native)
                f.thread.agentMode = true; f.thread.projectPath = f.directory.path
                f.thread.workspaceAccessMode = .fullAccessAndCommands
                f.thread.thinkingEnabled = phase == "reasoning"
                var passes = 0, entered = false
                let complete = ToolCall(function: .init(name: "write_file", arguments: ["path": .string("complete.txt"), "content": .string("kept")]))
                let partial = phase == "reasoning" ? "<think>Retain this partial thought." : "Retain this partial answer."
                if native {
                    f.engine._installMLXFullHistoryTestingRuntime(preflight: { _, _ in 64 }) { _, _, _ in
                        passes += 1
                        return AsyncThrowingStream { continuation in
                            if passes == 1 {
                                if phase != "prefill" {
                                    continuation.yield(.chunk(partial))
                                    if phase != "reasoning" { continuation.yield(.toolCall(complete)) }
                                    continuation.yield(.chunk("<tool_call><function=write_file>{"))
                                }
                                entered = true
                            } else {
                                continuation.yield(.chunk(passes == 2 ? "I have retained the completed work." : "The requested work is complete."))
                                continuation.yield(.info(GenerateCompletionInfo(promptTokenCount: 64,
                                    generationTokenCount: 8, promptTime: 0.01, generationTime: 0.01)))
                                continuation.finish()
                            }
                        }
                    }
                } else {
                    f.engine._installGGUFTestingRuntime(preflight: { _, _ in 64 }) { _, _, _, _ in
                        AsyncThrowingStream { continuation in
                            Task { @MainActor in
                                passes += 1
                                if passes == 1 {
                                    if phase != "prefill" {
                                        let call = #"<llmini_tool_call>{"name":"write_file","arguments":{"path":"complete.txt","content":"kept"}}</llmini_tool_call>"#
                                        continuation.yield(.chunk(partial + (phase == "answer" ? call : "")
                                            + "<llmini_tool_call>{"))
                                    }
                                    entered = true
                                } else {
                                    continuation.yield(.chunk(passes == 2 ? "I have retained the completed work." : "The requested work is complete."))
                                    continuation.yield(.info(GGUFGenerationInfo(promptTokenCount: 64, generationTokenCount: 8, tokensPerSecond: 10)))
                                    continuation.finish()
                                }
                            }
                        }
                    }
                }
                XCTAssertTrue(f.controller.send(prompt: "Inspect and update the fixture.", images: [], videos: [], docs: [], thread: f.thread, runtime: f.runtime))
                for _ in 0..<200 where !entered { try await Task.sleep(for: .milliseconds(5)) }
                try await Task.sleep(for: .milliseconds(30))
                XCTAssertTrue(entered)
                for text in ["First message", "Second message", "Third message"] {
                    XCTAssertTrue(f.controller.enqueue(prompt: text, images: [], videos: [], docs: [], scheduledFor: nil,
                        disposition: .steerCurrentRun, thread: f.thread, runtime: f.runtime))
                }
                let pending = try XCTUnwrap(f.thread.visibleQueuedTurns.first)
                let oldControl = try XCTUnwrap(f.controller.activeAgentPass)
                XCTAssertTrue(f.controller.canDeliverNow(pending, in: f.thread))
                XCTAssertTrue(f.controller.deliverNow(pending, in: f.thread))
                XCTAssertFalse(f.controller.deliverNow(pending, in: f.thread))
                for _ in 0..<500 where f.controller.isGenerating { try await Task.sleep(for: .milliseconds(10)) }
                XCTAssertFalse(f.controller.isGenerating); XCTAssertFalse(oldControl.interrupt())
                XCTAssertEqual(passes, 3)
                let saved = try f.freshThread()
                let messages = saved.sortedMessages.filter { $0.isUser && $0.content.hasSuffix("message") }.map(\.content)
                XCTAssertEqual(messages, ["First message", "Second message", "Third message"])
                let receipts = saved.sortedMessages.filter { $0.isUser && $0.content.hasSuffix("message") }
                XCTAssertEqual(receipts.map(\.deliveredAfterStepStorage), Array(repeating: phase == "answer" ? 1 : 0, count: 3))
                for message in receipts {
                    XCTAssertEqual(MessageDisplaySnapshot(message)?.deliveredAfterStep, message.deliveredAfterStepStorage)
                }
                XCTAssertEqual(saved.queuedTurns.filter { $0.admittedRunID != nil }.count, 3)
                let interrupted = saved.messages.filter { $0.stoppedAgentPassDisplayText?.contains(String(localized: "Interrupted")) == true }
                XCTAssertEqual(interrupted.count, phase == "prefill" ? 0 : 1)
                if phase != "prefill" {
                    XCTAssertTrue(interrupted.first?.stoppedAgentPassDisplayText?.contains("Retain this partial") == true)
                    XCTAssertLessThanOrEqual(interrupted.first?.content.utf8.count ?? 0, AgentStoppedPassCapture.maximumBytes + 64)
                }
                // Reopen the actual disk store. Both ordinary history and
                // canonical Agent Resume reconstruction must ignore display copy.
                let reopenedContext = SwiftData.ModelContext(try LocalChatStore.makeContainer(at: f.storeURL))
                let reopened = try XCTUnwrap(reopenedContext.fetch(FetchDescriptor<ChatThread>()).first { $0.id == f.thread.id })
                let trace = reopened.runRecords.first { $0.kind == "agent" }?.runtimeState?.executionTrace.map(\.summary) ?? []
                let eventID = "passID=\(oldControl.passID)"
                XCTAssertEqual(trace.filter { $0.hasPrefix("deliver_now requested who=user passIndex=0 ") && $0.contains(eventID) }.count, 1)
                XCTAssertEqual(trace.filter { $0.hasPrefix("deliver_now joined ") && $0.contains(eventID) && $0.hasSuffix("cache=unmeasured") }.count, 1)
                let kept = trace.filter { $0.hasPrefix("deliver_now retained ") && $0.contains(eventID) }
                XCTAssertEqual(kept.count, 1)
                XCTAssertTrue(kept.first?.contains("tokensKept=unmeasured tokenCountBasis=retained_history_text_reencoded sampledIdsKept=unmeasured") == true)
                XCTAssertTrue(kept.first?.contains("completeCallsKept=\(phase == "answer" ? 1 : 0)") == true)
                XCTAssertFalse(trace.filter { $0.hasPrefix("deliver_now ") }.contains { $0.contains("Retain this partial") })
                let forbidden = ["_(Interrupted)_", "_(" + String(localized: "Interrupted") + ")_", "_(Прервано)_"]
                for canonical in [false, true] {
                    let history = try f.controller.rehydrationHistory(thread: reopened, excludingUserMessage: nil,
                        excluding: nil, limit: 0, includingCanonicalAgentTools: canonical)
                    let texts = history.messages.map(\.content) + history.ggufMessages.map(\.content)
                    for marker in forbidden { XCTAssertFalse(texts.contains { $0.contains(marker) }, marker) }
                    XCTAssertTrue(texts.contains { $0.contains("First message") })
                }
                for marker in forbidden {
                    XCTAssertFalse(reopened.messages.contains { $0.content.contains(marker) })
                }
                if phase != "prefill" {
                    XCTAssertTrue(reopened.messages.contains { $0.stoppedAgentPassDisplayText?.contains(forbidden[1]) == true })
                }
                XCTAssertEqual(FileManager.default.fileExists(atPath: f.directory.appendingPathComponent("complete.txt").path), phase == "answer")
                XCTAssertFalse(FileManager.default.fileExists(atPath: f.directory.appendingPathComponent("incomplete.txt").path))
                XCTAssertFalse(f.controller.canDeliverNow(pending, in: f.thread))
                await f.stop()
            }
        }
    }

    @MainActor
    func testDeliverNowDuringAdapterPreparationNeedsNoResume() async throws {
        for native in [true, false] {
            let f = try makeFixture(native: native)
            f.thread.agentMode = true; f.thread.projectPath = f.directory.path
            f.thread.workspaceAccessMode = .fullAccessAndCommands
            var held = false, entered = false, streams = 0
            func preflight() async throws -> Int {
                if f.controller.activeAgentPass != nil, !held {
                    held = true; entered = true
                    while true { try await Task.sleep(for: .milliseconds(10)) }
                }
                return 64
            }
            if native {
                f.engine._installMLXFullHistoryTestingRuntime(preflight: { _, _ in try await preflight() }) { _, _, _ in
                    streams += 1
                    return AsyncThrowingStream { continuation in
                        continuation.yield(.chunk(streams == 1 ? "I will retain the work." : "The requested work is complete."))
                        continuation.yield(.info(GenerateCompletionInfo(promptTokenCount: 64, generationTokenCount: 8, promptTime: 0.01, generationTime: 0.01)))
                        continuation.finish()
                    }
                }
            } else {
                f.engine._installGGUFTestingRuntime(preflight: { _, _ in try await preflight() }) { _, _, _, _ in
                    AsyncThrowingStream { continuation in
                        Task { @MainActor in
                            streams += 1
                            continuation.yield(.chunk(streams == 1 ? "I will retain the work." : "The requested work is complete."))
                            continuation.yield(.info(GGUFGenerationInfo(promptTokenCount: 64, generationTokenCount: 8, tokensPerSecond: 10)))
                            continuation.finish()
                        }
                    }
                }
            }
            XCTAssertTrue(f.controller.send(prompt: "Inspect the fixture.", images: [], videos: [], docs: [], thread: f.thread, runtime: f.runtime))
            for _ in 0..<200 where !entered { try await Task.sleep(for: .milliseconds(5)) }
            XCTAssertTrue(entered); XCTAssertEqual(streams, 0)
            XCTAssertTrue(f.controller.enqueue(prompt: "Keep working", images: [], videos: [], docs: [], scheduledFor: nil,
                disposition: .steerCurrentRun, thread: f.thread, runtime: f.runtime))
            let queued = try XCTUnwrap(f.thread.visibleQueuedTurns.first)
            let run = try XCTUnwrap(f.controller.activeHandle?.id)
            f.controller.userPauseIntentRunID = run
            XCTAssertFalse(f.controller.deliverNow(queued, in: f.thread))
            f.controller.userPauseIntentRunID = nil
            XCTAssertTrue(f.controller.deliverNow(queued, in: f.thread))
            for _ in 0..<500 where f.controller.isGenerating { try await Task.sleep(for: .milliseconds(10)) }
            XCTAssertFalse(f.controller.isGenerating); XCTAssertEqual(streams, 2)
            XCTAssertEqual(try f.freshThread().messages.filter { $0.isUser && $0.content == "Keep working" }.count, 1)
            await f.stop()
        }
    }

    @MainActor
    func testGGUFSteeringAnswerWithNextCallIsVisibleInDeliveredTimeline() async throws {
        let f = try makeFixture()
        f.thread.agentMode = true; f.thread.projectPath = f.directory.path
        f.thread.workspaceAccessMode = .fullAccessAndCommands
        try Data("fixture".utf8).write(to: f.directory.appendingPathComponent("input.txt"))
        let question = "What stage are you at?"
        var pass = 0
        f.engine._installGGUFTestingRuntime { messages, _, _, _ in
            AsyncThrowingStream { continuation in
                Task { @MainActor in
                    pass += 1
                    guard pass <= 3 else { continuation.finish(throwing: CocoaError(.coderInvalidValue)); return }
                    if pass == 1 {
                        XCTAssertTrue(f.controller.enqueue(prompt: question, images: [], videos: [], docs: [], scheduledFor: nil,
                            disposition: .steerCurrentRun, thread: f.thread, runtime: f.runtime))
                    }
                    if pass == 2 { XCTAssertTrue(messages.last?.content.contains(question) == true) }
                    let call = #"<llmini_tool_call>{"name":"read_file","arguments":{"path":"input.txt"}}</llmini_tool_call>"#
                    continuation.yield(.chunk(pass == 1 ? call : pass == 2
                        ? "<think>Private reasoning.</think>I am checking the remaining tests.\n" + call : "The inspection is complete."))
                    continuation.yield(.info(GGUFGenerationInfo(promptTokenCount: 16, generationTokenCount: 8, tokensPerSecond: 10)))
                    continuation.finish()
                }
            }
        }

        XCTAssertTrue(f.controller.send(prompt: "Inspect the fixture.", images: [], videos: [], docs: [], thread: f.thread, runtime: f.runtime))
        for _ in 0..<500 where f.controller.isActive(thread: f.thread) { try await Task.sleep(for: .milliseconds(10)) }
        await f.stop()
        XCTAssertEqual(pass, 3)
        let timeline = f.thread.sortedMessages
        let userIndex = try XCTUnwrap(timeline.firstIndex { $0.isUser && $0.content == question })
        let answerIndex = try XCTUnwrap(timeline.firstIndex { $0.role == "assistant" && $0.content.contains("I am checking") })
        XCTAssertGreaterThan(answerIndex, userIndex)
        XCTAssertEqual(timeline[answerIndex].content.trimmingCharacters(in: .whitespacesAndNewlines), "I am checking the remaining tests.")
        XCTAssertFalse(timeline[answerIndex].content.contains("Private reasoning"))
        XCTAssertFalse(timeline[answerIndex].content.contains("llmini_tool_call"))
        XCTAssertTrue(timeline.dropFirst(answerIndex + 1).contains(where: \.isTool))
    }

    @MainActor
    func testProtectedParentDenialBlocksSendAndResumeBeforeAnyRunOrInference() async throws {
        for folder in [ProjectProtectedFolderAccess.Folder.desktop, .documents, .downloads] {
            for code in [EPERM, EACCES] {
                let home = TestFixtureDirectory.root.appendingPathComponent("AdmissionHome-\(UUID())")
                let project = home.appendingPathComponent(folder.rawValue + "/Project")
                try FileManager.default.createDirectory(at: project, withIntermediateDirectories: true)
                let parents = OSAllocatedUnfairLock(initialState: [URL]())
                let access = ProjectProtectedFolderAccess(homeURL: home, probe: { parent in
                    parents.withLock { $0.append(parent) }
                    throw POSIXError(POSIXErrorCode(rawValue: code)!)
                }, projectProbe: { _ in throw POSIXError(POSIXErrorCode(rawValue: code)!) }, volumeInfo: { _ in nil })
                let f = try makeFixture(projectFolderAccess: access)
                f.thread.agentMode = true; f.thread.projectPath = project.path
                f.thread.workspaceAccessMode = .fullAccessAndCommands
                try f.context.save()
                XCTAssertFalse(f.controller.send(prompt: "Inspect this project", images: [], videos: [], docs: [], thread: f.thread, runtime: f.runtime))
                XCTAssertEqual(f.probe.calls, 0)
                XCTAssertFalse(f.controller.isGenerating)
                XCTAssertNil(f.runtime.runSupervisor.currentRunID)
                let saved = try f.freshThread()
                XCTAssertTrue(saved.messages.isEmpty); XCTAssertTrue(saved.runRecords.isEmpty)
                XCTAssertEqual(saved.projectPath, project.path)
                XCTAssertEqual(saved.workspaceAccessMode, .fullAccessAndCommands)
                XCTAssertNotNil(access.presentation(for: f.thread))
                let record = AgentRunRecord(kind: "agent", goal: "Inspect", status: .pausedByUser, thread: f.thread)
                var state = AgentRuntime.AgentState(id: record.id, task: "Inspect")
                state.workspaceRootBindingStorage = try .capture(path: project.path)
                record.runtimeState = state
                f.context.insert(record); try f.context.save()
                let originalState = record.runtimeStateData
                let resumed = await f.controller.resumeSavedAgentRun(record, in: f.thread, runtime: f.runtime,
                    availableModels: [try XCTUnwrap(f.engine.loadedModel)])
                XCTAssertFalse(resumed)
                XCTAssertEqual(record.status, .pausedByUser)
                XCTAssertEqual(record.runtimeStateData, originalState)
                XCTAssertNil(record.lastError)
                XCTAssertEqual(f.probe.calls, 0)
                XCTAssertEqual(parents.withLock { $0 }, [project.deletingLastPathComponent(), project.deletingLastPathComponent()])
                await f.stop()
            }
        }
    }

    @MainActor
    func testProtectedParentGrantOnRetryClearsCardAndAdmitsRun() async throws {
        let home = TestFixtureDirectory.root.appendingPathComponent("AdmissionHome-\(UUID())")
        let project = home.appendingPathComponent("Desktop/Project")
        try FileManager.default.createDirectory(at: project, withIntermediateDirectories: true)
        let allowed = OSAllocatedUnfairLock(initialState: false)
        let access = ProjectProtectedFolderAccess(homeURL: home, probe: { _ in
            if !allowed.withLock({ $0 }) { throw POSIXError(.EACCES) }
        }, projectProbe: { _ in
            if !allowed.withLock({ $0 }) { throw POSIXError(.EACCES) }
        }, volumeInfo: { _ in nil })
        let f = try makeFixture(projectFolderAccess: access)
        f.thread.agentMode = true; f.thread.projectPath = project.path
        XCTAssertFalse(f.controller.send(prompt: "Inspect", images: [], videos: [], docs: [], thread: f.thread, runtime: f.runtime))
        XCTAssertNotNil(access.presentation(for: f.thread))
        allowed.withLock { $0 = true }
        XCTAssertTrue(f.controller.send(prompt: "Inspect", images: [], videos: [], docs: [], thread: f.thread, runtime: f.runtime))
        XCTAssertNil(access.presentation(for: f.thread))
        for _ in 0..<200 where f.probe.calls == 0 { try await Task.sleep(for: .milliseconds(10)) }
        XCTAssertGreaterThan(f.probe.calls, 0)
        await f.stop()
    }

    @MainActor
    func testEveryLocationDenialBlocksRealControllerAndUnloadedResumeBeforeModelLoading() async throws {
        typealias Access = ProjectProtectedFolderAccess
        let home = TestFixtureDirectory.root.appendingPathComponent("AllLocationsHome-\(UUID())")
        let volume = TestFixtureDirectory.root.appendingPathComponent("FakeVolumes-\(UUID())")
        let cases: [(URL, Access.Volume?, Bool)] = [
            (home.appendingPathComponent("Desktop/Project"), nil, false),
            (home.appendingPathComponent("Documents/Project"), nil, false),
            (home.appendingPathComponent("Downloads/Project"), nil, false),
            (home.appendingPathComponent("Library/Mobile Documents/com~apple~CloudDocs/Project"), nil, false),
            (home.appendingPathComponent("Library/CloudStorage/Provider/Project"), nil, false),
            (volume.appendingPathComponent("NAS/Project"), .init(root: volume.appendingPathComponent("NAS"), isLocal: false), false),
            (volume.appendingPathComponent("USB/Project"), .init(root: volume.appendingPathComponent("USB"), isLocal: true, isRemovable: true), false),
            (home.appendingPathComponent("Library/Mail/Project"), nil, true),
            (home.appendingPathComponent("Library/Safari/Project"), nil, true),
            (home.appendingPathComponent("Library/Containers/other.app/Data/Project"), nil, true),
            (home.appendingPathComponent("Developer/Project"), nil, false)
        ]
        for (project, volumeInfo, fullDisk) in cases {
            try FileManager.default.createDirectory(at: project, withIntermediateDirectories: true)
            let checked = OSAllocatedUnfairLock(initialState: 0)
            let access = Access(homeURL: home, probe: { _ in }, projectProbe: { _ in
                checked.withLock { $0 += 1 }; throw POSIXError(.EACCES)
            }, volumeInfo: { _ in volumeInfo })
            let f = try makeFixture(projectFolderAccess: access)
            f.thread.agentMode = true; f.thread.projectPath = project.path
            try f.context.save()
            XCTAssertFalse(f.controller.send(prompt: "Inspect", images: [], videos: [], docs: [], thread: f.thread, runtime: f.runtime))
            XCTAssertEqual(f.probe.calls, 0)
            XCTAssertNil(f.runtime.runSupervisor.currentRunID)
            XCTAssertTrue(try f.freshThread().runRecords.isEmpty)
            XCTAssertTrue(try f.freshThread().messages.isEmpty)
            XCTAssertEqual(access.presentation(for: f.thread)?.fullDiskAccess, fullDisk)
            let model = try XCTUnwrap(f.engine.loadedModel)
            await f.engine.unload()
            let record = AgentRunRecord(kind: "agent", goal: "Inspect", status: .pausedByUser,
                modelIdentifier: model.id, thread: f.thread)
            var state = AgentRuntime.AgentState(id: record.id, task: record.goal)
            state.workspaceRootBindingStorage = try .capture(path: project.path)
            record.runtimeState = state
            f.context.insert(record); try f.context.save()
            let resumed = await f.controller.resumeSavedAgentRun(record, in: f.thread, runtime: f.runtime, availableModels: [model])
            XCTAssertFalse(resumed)
            XCTAssertEqual(f.loadProbe.calls, 0, "Privacy denial must precede even package probing/model preparation")
            XCTAssertEqual(f.probe.calls, 0)
            XCTAssertEqual(record.status, .pausedByUser)
            XCTAssertEqual(checked.withLock { $0 }, 2)
            await f.stop()
        }
    }

    @MainActor
    func testAbortedAdmissionCannotReuseAccessAfterRevocation() async throws {
        let allowed = OSAllocatedUnfairLock(initialState: true)
        let checked = OSAllocatedUnfairLock(initialState: 0)
        let access = ProjectProtectedFolderAccess(probe: { _ in }, projectProbe: { _ in
            checked.withLock { $0 += 1 }
            if !allowed.withLock({ $0 }) { throw POSIXError(.EACCES) }
        }, volumeInfo: { _ in nil })
        let f = try makeFixture(projectFolderAccess: access)
        f.thread.agentMode = true; f.thread.projectPath = f.directory.path
        let ready = await f.controller.prepareProjectFolder(in: f.thread, forAdmission: true)
        XCTAssertTrue(ready)
        f.controller.suspendAdmission()
        XCTAssertFalse(f.controller.send(prompt: "Inspect", images: [], videos: [], docs: [], thread: f.thread, runtime: f.runtime))
        f.controller.resumeAdmission()
        allowed.withLock { $0 = false }
        XCTAssertFalse(f.controller.send(prompt: "Inspect", images: [], videos: [], docs: [], thread: f.thread, runtime: f.runtime))
        XCTAssertEqual(checked.withLock { $0 }, 2)
        XCTAssertEqual(f.probe.calls, 0)
        XCTAssertNotNil(access.presentation(for: f.thread))
        await f.stop()
    }

    @MainActor
    func testEmptyFutureAndIneligibleQueuesDoNotProbeProjectAccess() async throws {
        let checked = OSAllocatedUnfairLock(initialState: 0)
        let access = ProjectProtectedFolderAccess(probe: { _ in }, projectProbe: { _ in
            checked.withLock { $0 += 1 }; throw POSIXError(.EACCES)
        }, volumeInfo: { _ in nil })
        let f = try makeFixture(projectFolderAccess: access)
        f.thread.agentMode = true; f.thread.projectPath = f.directory.path
        var started = await f.controller.processNextQueuedTurnWithProjectAccess(in: f.thread, runtime: f.runtime)
        XCTAssertFalse(started)
        let future = QueuedTurn(prompt: "Later", scheduledFor: .distantFuture, thread: f.thread)
        f.context.insert(future)
        started = await f.controller.processNextQueuedTurnWithProjectAccess(in: f.thread, runtime: f.runtime)
        XCTAssertFalse(started)
        let stale = QueuedTurn(prompt: "Old route", thread: f.thread)
        stale.modelIdentifier = "missing route"
        f.context.insert(stale)
        started = await f.controller.processNextQueuedTurnWithProjectAccess(in: f.thread, runtime: f.runtime)
        XCTAssertFalse(started)
        XCTAssertEqual(checked.withLock { $0 }, 0)
        XCTAssertNil(access.presentation(for: f.thread))
        await f.stop()
    }

    @MainActor
    func testErasureSuspensionCancelsAndJoinsProjectPreparationWithoutLateWarning() async throws {
        let entered = OSAllocatedUnfairLock(initialState: false), release = DispatchSemaphore(value: 0)
        let access = ProjectProtectedFolderAccess(probe: { _ in }, projectProbe: { _ in
            entered.withLock { $0 = true }
            _ = release.wait(timeout: .now() + 3)
            throw POSIXError(.EACCES)
        }, volumeInfo: { _ in nil })
        let f = try makeFixture(projectFolderAccess: access)
        f.thread.agentMode = true; f.thread.projectPath = f.directory.path
        let pending = Task { await f.controller.prepareProjectFolder(in: f.thread, forAdmission: true) }
        for _ in 0..<100 where !entered.withLock({ $0 }) { try await Task.sleep(for: .milliseconds(10)) }
        XCTAssertTrue(entered.withLock { $0 })
        f.controller.suspendAdmission()
        var joined = false
        let join = Task { await f.controller.waitForResumePreparation(); joined = true }
        try await Task.sleep(for: .milliseconds(30))
        XCTAssertFalse(joined, "Erasure must join the worker's helper cleanup")
        release.signal()
        await join.value
        await f.controller.waitForResumePreparation()
        let accepted = await pending.value
        XCTAssertFalse(accepted)
        f.context.delete(f.thread); try f.context.save()
        await Task.yield()
        XCTAssertNil(f.controller.agentPersistenceWarning)
        XCTAssertEqual(f.probe.calls, 0)
        let fresh = SwiftData.ModelContext(try LocalChatStore.makeContainer(at: f.storeURL))
        XCTAssertTrue(try fresh.fetch(FetchDescriptor<ChatThread>()).isEmpty)
    }

    @MainActor
    func testQueuedAccessPreparationSkipsOccupiedRuntimeAndRechecksFrozenCaller() async throws {
        let checked = OSAllocatedUnfairLock(initialState: 0)
        let entered = OSAllocatedUnfairLock(initialState: false), release = DispatchSemaphore(value: 0)
        let access = ProjectProtectedFolderAccess(probe: { _ in }, projectProbe: { _ in
            checked.withLock { $0 += 1 }; entered.withLock { $0 = true }
            _ = release.wait(timeout: .now() + 3)
        }, volumeInfo: { _ in nil })
        let f = try makeFixture(projectFolderAccess: access)
        f.thread.agentMode = true; f.thread.projectPath = f.directory.path
        let queued = try f.enqueue()
        let occupied = try f.runtime.startRun(operation: { _ in try await Task.sleep(for: .seconds(30)) })
        let busy = await f.controller.processNextQueuedTurnWithProjectAccess(in: f.thread, runtime: f.runtime)
        XCTAssertFalse(busy)
        XCTAssertEqual(checked.withLock { $0 }, 0)
        _ = f.runtime.cancel(runID: occupied.id)
        _ = try await f.runtime.wait(for: occupied)
        var current = true
        let preparation = Task { await f.controller.processNextQueuedTurnWithProjectAccess(
            in: f.thread, runtime: f.runtime, isCurrent: { current }) }
        for _ in 0..<100 where !entered.withLock({ $0 }) { try await Task.sleep(for: .milliseconds(10)) }
        XCTAssertTrue(entered.withLock { $0 })
        current = false; release.signal()
        let started = await preparation.value
        XCTAssertFalse(started)
        XCTAssertNil(queued.admittedRunID)
        XCTAssertEqual(f.thread.sortedQueuedTurns.map(\.id), [queued.id])
        XCTAssertEqual(f.probe.calls, 0)
        await f.stop()
    }

    private final class GenerationProbe: @unchecked Sendable {
        private let lock = NSLock()
        private var count = 0
        func record() { lock.lock(); defer { lock.unlock() }; count += 1 }
        var calls: Int { lock.lock(); defer { lock.unlock() }; return count }
    }

    @MainActor
    private final class Fixture {
        let directory: URL
        let storeURL: URL
        let container: SwiftData.ModelContainer
        let context: SwiftData.ModelContext
        let persistence: ChatPersistenceCoordinator
        let thread: ChatThread
        let engine: LLMEngine
        let runtime: RuntimeCoordinator
        let controller: ChatController
        let probe: GenerationProbe
        let loadProbe: GenerationProbe
        private var verificationContexts: [SwiftData.ModelContext] = []

        init(council: Bool = false, projectFolderAccess: ProjectProtectedFolderAccess? = nil, native: Bool = false,
             mcpRegistry: MCPAppRegistry? = nil) throws {
            directory = TestFixtureDirectory.root.appendingPathComponent(
                "QueueAdmission-\(UUID().uuidString)", isDirectory: true
            )
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            storeURL = directory.appendingPathComponent("Chats.store")
            container = try LocalChatStore.makeContainer(at: storeURL)
            context = SwiftData.ModelContext(container)
            context.autosaveEnabled = false
            persistence = ChatPersistenceCoordinator(contexts: [context])
            thread = ChatThread()
            if council { ChatCreationIntent.council.apply(to: thread) }
            thread.isTemporaryStorage = false
            thread.agentInstructionsEnabled = false
            thread.userMemoryEnabled = false
            thread.projectMemoryEnabled = false
            thread.thinkingEnabled = false
            context.insert(thread)
            try context.save()
            let loads = GenerationProbe()
            loadProbe = loads
            let fixtureEngine = LLMEngine(packageProbe: { _ in
                loads.record(); throw CocoaError(.coderInvalidValue)
            }, modelLoader: { _ in
                loads.record(); throw CocoaError(.coderInvalidValue)
            })
            engine = fixtureEngine
            let model = DiscoveredModel(name: "Queue admission fixture", inspection: .init(
                canonicalURL: directory.appendingPathComponent("SyntheticModel"),
                format: .mlxSafetensors, architecture: "qwen3_5", kind: .llm,
                capabilities: .init(toolCalling: .declared),
                weightLayout: .single("model.safetensors"), sizeBytes: 1,
                incompatibilities: [], preOpensThinking: false,
                directEntryCount: 1, isModelPackage: true
            ))
            fixtureEngine._installLoadedMetadataForTesting(model, tokensPerSecond: 1, simulatesLoadedContainer: true)
            let generationProbe = GenerationProbe()
            probe = generationProbe
            if !native {
            fixtureEngine._installGGUFTestingRuntime { _, _, _, _ in
                generationProbe.record()
                return AsyncThrowingStream { continuation in
                    continuation.yield(.chunk("One admitted answer."))
                    continuation.finish()
                }
            }
            }
            runtime = RuntimeCoordinator(engine: fixtureEngine, runSupervisor: RunSupervisor(),
                mcpProjectSettings: mcpRegistry.map { MCPProjectSettings(registry: $0) })
            controller = ChatController(persistence: persistence, projectFolderAccess: projectFolderAccess)
        }

        func enqueue(prompt: String = "Admit this request once.", scheduledFor: Date? = nil) throws -> QueuedTurn {
            XCTAssertTrue(controller.enqueue(
                prompt: prompt, images: [], videos: [], docs: [], scheduledFor: scheduledFor,
                disposition: .afterCurrentRun, thread: thread, runtime: runtime
            ))
            return try XCTUnwrap(thread.sortedQueuedTurns.last)
        }

        func freshThread() throws -> ChatThread {
            let verification = SwiftData.ModelContext(container)
            verification.autosaveEnabled = false
            verificationContexts.append(verification)
            return try XCTUnwrap(verification.fetch(FetchDescriptor<ChatThread>()).first { $0.id == thread.id })
        }

        func stop() async {
            await controller.stopAndWait(using: runtime)
            _ = try? await runtime.runSupervisor.cancelAndWait()
            await engine.unload()
        }
    }

    @MainActor
    private func makeFixture(council: Bool = false, projectFolderAccess: ProjectProtectedFolderAccess? = nil, native: Bool = false,
                             mcpRegistry: MCPAppRegistry? = nil) throws -> Fixture {
        let fixture = try Fixture(council: council, projectFolderAccess: projectFolderAccess, native: native, mcpRegistry: mcpRegistry)
        addTeardownBlock {
            await fixture.stop()
            // Stop inference/supervisor work here; SwiftData's fixture files
            // remain until the external runner has joined the test host.
        }
        return fixture
    }

    @MainActor
    func testSteeringPersistsOnOriginalRunAndNeverBecomesANewQueuedTask() async throws {
        let fixture = try makeFixture()
        fixture.thread.projectPath = fixture.directory.path
        fixture.thread.projectContextEnabled = true
        fixture.thread.agentMode = true
        XCTAssertTrue(fixture.controller.send(prompt: "Read the selected project", images: [], videos: [], docs: [],
            thread: fixture.thread, runtime: fixture.runtime))
        let running = fixture.runtime.runSupervisor.currentRunID
        let record = try XCTUnwrap(fixture.thread.runRecords.first)
        XCTAssertTrue(fixture.controller.enqueue(prompt: "Explain in Russian", images: [], videos: [], docs: [],
            scheduledFor: nil, disposition: .steerCurrentRun, thread: fixture.thread, runtime: fixture.runtime))
        XCTAssertEqual(fixture.runtime.runSupervisor.currentRunID, running)
        XCTAssertTrue(fixture.controller.isGenerating)
        let saved = try fixture.freshThread()
        XCTAssertEqual(saved.visibleQueuedTurns.count, 1)
        XCTAssertTrue(saved.sortedQueuedTurns.isEmpty)
        XCTAssertEqual(saved.queuedTurns.first?.steeringRunID, record.id)
        XCTAssertNil(saved.queuedTurns.first?.admittedRunID)
        await fixture.stop()
        XCTAssertFalse(fixture.controller.processNextQueuedTurn(in: fixture.thread, runtime: fixture.runtime))
        XCTAssertEqual(fixture.thread.runRecords.count, 1)
    }

    @MainActor
    func testFailedCorrectionSaveCannotBePublishedByLaterUnrelatedSave() async throws {
        let fixture = try makeFixture()
        fixture.thread.projectPath = fixture.directory.path
        fixture.thread.projectContextEnabled = true
        fixture.thread.agentMode = true
        XCTAssertTrue(fixture.controller.send(prompt: "Read project", images: [], videos: [], docs: [],
            thread: fixture.thread, runtime: fixture.runtime))
        fixture.persistence.simulateSaveFailure(operation: "receive task correction")
        XCTAssertFalse(fixture.controller.enqueue(prompt: "Unsaved correction", images: [], videos: [], docs: [],
            scheduledFor: nil, disposition: .steerCurrentRun, thread: fixture.thread, runtime: fixture.runtime))
        try fixture.context.save()
        XCTAssertTrue(try fixture.freshThread().queuedTurns.isEmpty)
        await fixture.stop()
    }

    @MainActor
    func testStopAndReplaceStillCancelsTheOriginalRun() async throws {
        let fixture = try makeFixture()
        XCTAssertTrue(fixture.controller.send(prompt: "Original task", images: [], videos: [], docs: [],
            thread: fixture.thread, runtime: fixture.runtime))
        XCTAssertTrue(fixture.controller.enqueue(prompt: "Replacement", images: [], videos: [], docs: [],
            scheduledFor: nil, disposition: .interruptAndApply, thread: fixture.thread, runtime: fixture.runtime))
        await fixture.controller.stopAndWait(using: fixture.runtime)
        XCTAssertFalse(fixture.controller.isGenerating)
        XCTAssertEqual(fixture.thread.sortedQueuedTurns.first?.prompt, "Replacement")
    }

    @MainActor
    func testReviewedQueueContractPersistsAndCorruptionCannotStartInference() async throws {
        let fixture = try makeFixture()
        let contract = try AgentTaskContract(exactAllowedMutationPaths: ["Sources/Allowed.swift"], requiredReadPaths: ["README.md"])
        XCTAssertTrue(fixture.controller.enqueue(prompt: "Edit the project", images: [], videos: [], docs: [],
            scheduledFor: nil, disposition: .afterCurrentRun, thread: fixture.thread, runtime: fixture.runtime,
            reviewedTaskContract: contract))
        let saved = try fixture.freshThread()
        let data = try XCTUnwrap(saved.sortedQueuedTurns.first?.reviewedTaskContractData)
        XCTAssertEqual(try JSONDecoder().decode(AgentTaskContract.self, from: data), contract)
        let queued = try XCTUnwrap(fixture.thread.sortedQueuedTurns.first)
        queued.reviewedTaskContractData = Data("corrupt".utf8)
        try fixture.context.save()
        XCTAssertFalse(fixture.controller.processNextQueuedTurn(in: fixture.thread, runtime: fixture.runtime))
        XCTAssertEqual(fixture.probe.calls, 0)
        XCTAssertNil(queued.admittedRunID)
        XCTAssertNotNil(fixture.controller.agentPersistenceWarning)
    }

    @MainActor
    func testAdmissionCommitsClaimRunAndMessagesBeforeTaskCanExecute() async throws {
        let fixture = try makeFixture()
        let queued = try fixture.enqueue()
        XCTAssertTrue(fixture.controller.processNextQueuedTurn(in: fixture.thread, runtime: fixture.runtime))

        // No actor suspension has occurred: this is the crash boundary after
        // the atomic save but before the supervisor operation first executes.
        XCTAssertEqual(fixture.probe.calls, 0)
        let saved = try fixture.freshThread()
        let claim = try XCTUnwrap(saved.queuedTurns.first { $0.id == queued.id })
        let run = try XCTUnwrap(saved.runRecords.first)
        XCTAssertEqual(claim.admittedRunID, run.id)
        XCTAssertEqual(run.status, .running)
        XCTAssertEqual(saved.messages.filter(\.isUser).map(\.content), [queued.prompt])
        XCTAssertEqual(saved.messages.count, 2)
        XCTAssertTrue(saved.sortedQueuedTurns.isEmpty)

        // An independent restarted scheduler cannot consume the retained claim.
        let verificationContext = try XCTUnwrap(saved.modelContext)
        let restarted = ChatController(persistence: ChatPersistenceCoordinator(contexts: [verificationContext]))
        let restartedRuntime = RuntimeCoordinator(engine: fixture.engine, runSupervisor: RunSupervisor())
        XCTAssertFalse(restarted.processNextQueuedTurn(in: saved, runtime: restartedRuntime))
        XCTAssertFalse(restartedRuntime.runSupervisor.hasActiveRun)
        await fixture.controller.stopAndWait(using: fixture.runtime)
        XCTAssertFalse(fixture.controller.processNextQueuedTurn(in: fixture.thread, runtime: fixture.runtime))
        XCTAssertEqual(try fixture.freshThread().runRecords.count, 1)
        await fixture.engine.unload()
    }

    @MainActor
    func testFailedAdmissionSaveKeepsQueueAndDiscardsOnlyItsPendingTurn() async throws {
        let fixture = try makeFixture()
        let queued = try fixture.enqueue()
        let sibling = ChatThread(title: "Saved sibling")
        fixture.context.insert(sibling)
        try fixture.context.save()
        sibling.title = "Keep unrelated pending edit"
        fixture.persistence.simulateSaveFailure(operation: "save chat turn")

        XCTAssertFalse(fixture.controller.processNextQueuedTurn(in: fixture.thread, runtime: fixture.runtime))
        XCTAssertEqual(fixture.runtime.runSupervisor.state, .idle)
        XCTAssertEqual(fixture.probe.calls, 0)
        XCTAssertNil(queued.admittedRunID)
        XCTAssertEqual(fixture.thread.sortedQueuedTurns.map(\.id), [queued.id])
        XCTAssertTrue(fixture.thread.messages.isEmpty)
        XCTAssertTrue(fixture.thread.runRecords.isEmpty)
        XCTAssertEqual(sibling.title, "Keep unrelated pending edit")
        XCTAssertTrue(fixture.controller.agentPersistenceWarning?.contains("save chat turn") == true)

        // A later unrelated save must not resurrect the rejected admission.
        try fixture.persistence.session(for: fixture.context, operation: "later unrelated save")
            .save(operation: "later unrelated save")
        let saved = try fixture.freshThread()
        XCTAssertEqual(saved.sortedQueuedTurns.map(\.id), [queued.id])
        XCTAssertTrue(saved.messages.isEmpty)
        XCTAssertTrue(saved.runRecords.isEmpty)
        XCTAssertTrue(fixture.controller.processNextQueuedTurn(in: fixture.thread, runtime: fixture.runtime))
        await fixture.stop()
        XCTAssertEqual(try fixture.freshThread().runRecords.count, 1)
    }

    @MainActor
    func testSupervisorRefusalNeverCommitsAdmissionEvenWhenCleanupSaveFails() async throws {
        for failCleanup in [false, true] {
            let fixture = try makeFixture()
            let queued = try fixture.enqueue()
            let occupied = try fixture.runtime.startRun(operation: { _ in
                try await Task.sleep(for: .seconds(30))
            })
            if failCleanup { fixture.persistence.simulateSaveFailure(operation: "save discarded agent run") }

            XCTAssertFalse(fixture.controller.processNextQueuedTurn(in: fixture.thread, runtime: fixture.runtime))
            XCTAssertEqual(fixture.probe.calls, 0)
            XCTAssertTrue(fixture.runtime.runtimeOperationActive)
            XCTAssertFalse(fixture.runtime.canStartMemorySave)
            XCTAssertEqual(fixture.runtime.runSupervisor.currentRunID, occupied.id)
            XCTAssertNil(queued.admittedRunID)
            XCTAssertEqual(fixture.thread.sortedQueuedTurns.map(\.id), [queued.id])
            let saved = try fixture.freshThread()
            XCTAssertNil(saved.queuedTurns.first?.admittedRunID)
            XCTAssertTrue(saved.messages.isEmpty)
            XCTAssertTrue(saved.runRecords.isEmpty)
            try fixture.persistence.session(for: fixture.context, operation: "later save")
                .save(operation: "later save")
            XCTAssertTrue(try fixture.freshThread().runRecords.isEmpty)
            XCTAssertTrue(try fixture.freshThread().messages.isEmpty)

            _ = fixture.runtime.cancel(runID: occupied.id)
            _ = try await fixture.runtime.wait(for: occupied)
            XCTAssertTrue(fixture.controller.processNextQueuedTurn(in: fixture.thread, runtime: fixture.runtime))
            await fixture.stop()
            XCTAssertEqual(try fixture.freshThread().runRecords.count, 1)
        }
    }

    @MainActor
    func testClaimedRunSurvivesRestartAsInterruptedWithoutReenteringQueue() async throws {
        let fixture = try makeFixture()
        let queued = try fixture.enqueue()
        XCTAssertTrue(fixture.controller.processNextQueuedTurn(in: fixture.thread, runtime: fixture.runtime))

        // Opening a separate owner exercises the actual launch recovery path
        // while still at the pre-Task durable snapshot above.
        let reopened = try ChatStore(localStoreURL: fixture.storeURL)
        let thread = try XCTUnwrap(reopened.threads.first { $0.id == fixture.thread.id })
        XCTAssertTrue(thread.sortedQueuedTurns.isEmpty)
        XCTAssertEqual(thread.queuedTurns.first?.admittedRunID, thread.runRecords.first?.id)
        XCTAssertEqual(thread.runRecords.first?.status, .interruptedByShutdown)
        XCTAssertEqual(thread.messages.filter(\.isUser).map(\.content), [queued.prompt])
        let restartedController = ChatController(persistence: reopened.persistence)
        let restartedRuntime = RuntimeCoordinator(engine: fixture.engine, runSupervisor: RunSupervisor())
        XCTAssertFalse(restartedController.processNextQueuedTurn(in: thread, runtime: restartedRuntime))
        XCTAssertEqual(fixture.probe.calls, 0)
        await fixture.stop()
    }

    @MainActor
    func testForeignQueuedTurnIsRejectedWithoutChangingEitherOwner() async throws {
        let owner = try makeFixture()
        let foreign = try makeFixture()
        let foreignQueue = try foreign.enqueue()
        XCTAssertFalse(owner.controller.send(
            prompt: foreignQueue.prompt, images: [], videos: [], docs: [],
            thread: owner.thread, runtime: owner.runtime, consumingQueuedTurn: foreignQueue
        ))
        XCTAssertNil(foreignQueue.admittedRunID)
        XCTAssertTrue(owner.thread.messages.isEmpty)
        XCTAssertTrue(owner.thread.runRecords.isEmpty)
        XCTAssertTrue(foreign.thread.messages.isEmpty)
        XCTAssertTrue(foreign.thread.runRecords.isEmpty)
        XCTAssertEqual(foreign.thread.sortedQueuedTurns.map(\.id), [foreignQueue.id])
        XCTAssertFalse(owner.context.hasChanges)
        XCTAssertFalse(foreign.context.hasChanges)
        await owner.stop()
        await foreign.stop()
        XCTAssertEqual(owner.probe.calls + foreign.probe.calls, 0)
    }

    @MainActor
    func testFutureQueueRemainsPendingAndCannotBeAdmittedEarly() async throws {
        let fixture = try makeFixture()
        let now = Date()
        let queued = try fixture.enqueue(scheduledFor: now.addingTimeInterval(60))
        XCTAssertFalse(fixture.controller.processNextQueuedTurn(in: fixture.thread, runtime: fixture.runtime, now: now))
        XCTAssertNil(queued.admittedRunID)
        XCTAssertTrue(try fixture.freshThread().messages.isEmpty)
        XCTAssertEqual(fixture.probe.calls, 0)
        await fixture.stop()
    }

    @MainActor
    func testStructuredSaveFailureLeavesNoEarlierCapabilityFenceOrClaim() async throws {
        let fixture = try makeFixture(council: true)
        let queued = try fixture.enqueue()
        fixture.persistence.simulateSaveFailure(operation: "save chat turn")
        XCTAssertFalse(fixture.controller.processNextQueuedTurn(in: fixture.thread, runtime: fixture.runtime))
        let saved = try fixture.freshThread()
        XCTAssertEqual(saved.sortedQueuedTurns.map(\.id), [queued.id])
        XCTAssertNil(saved.queuedTurns.first?.admittedRunID)
        XCTAssertTrue(saved.messages.isEmpty)
        XCTAssertTrue(saved.runRecords.isEmpty)
        XCTAssertEqual(fixture.runtime.runSupervisor.state, .idle)
        XCTAssertEqual(fixture.probe.calls, 0)
    }

    @MainActor
    func testLaterFinalizationFailureDoesNotReleaseConsumedQueueClaim() async throws {
        let fixture = try makeFixture()
        let queued = try fixture.enqueue()
        fixture.persistence.simulateSaveFailure(operation: "save finished agent run")
        XCTAssertTrue(fixture.controller.processNextQueuedTurn(in: fixture.thread, runtime: fixture.runtime))
        _ = try await fixture.runtime.runSupervisor.waitForCurrentRun()
        XCTAssertEqual(fixture.probe.calls, 1)
        XCTAssertFalse(fixture.controller.processNextQueuedTurn(in: fixture.thread, runtime: fixture.runtime))
        let saved = try fixture.freshThread()
        XCTAssertEqual(saved.runRecords.count, 1)
        XCTAssertEqual(saved.messages.filter(\.isUser).map(\.content), [queued.prompt])
        XCTAssertEqual(saved.queuedTurns.first?.admittedRunID, saved.runRecords.first?.id)
        XCTAssertTrue(saved.sortedQueuedTurns.isEmpty)
    }

    @MainActor
    func testSupervisorBeforeStartRunsAfterRefusalGuardsAndBeforeOperation() async throws {
        let supervisor = RunSupervisor()
        addTeardownBlock { _ = try? await supervisor.cancelAndWait() }
        var admissions = 0
        var operations = 0
        let handle = try supervisor.start(
            beforeStart: { admissions += 1 },
            operation: { _ in operations += 1 }
        )
        XCTAssertEqual(admissions, 1)
        XCTAssertEqual(operations, 0)
        XCTAssertThrowsError(try supervisor.start(
            beforeStart: { admissions += 1 }, operation: { _ in operations += 1 }
        )) { XCTAssertEqual($0 as? RunSupervisor.StartError, .alreadyRunning) }
        XCTAssertEqual(admissions, 1)
        _ = try await supervisor.wait(for: handle)
        XCTAssertEqual(operations, 1)
    }

    @MainActor
    func testSupervisorFailedBeforeStartCreatesNoTaskAndReleasesSlot() async throws {
        enum AdmissionFailure: Error { case injected }
        let supervisor = RunSupervisor()
        addTeardownBlock { _ = try? await supervisor.cancelAndWait() }
        var operations = 0
        XCTAssertThrowsError(try supervisor.start(
            beforeStart: { throw AdmissionFailure.injected },
            operation: { _ in operations += 1 }
        ))
        XCTAssertEqual(supervisor.state, .idle)
        XCTAssertFalse(supervisor.hasActiveRun)
        XCTAssertEqual(operations, 0)
        let handle = try supervisor.start(operation: { _ in operations += 1 })
        _ = try await supervisor.wait(for: handle)
        XCTAssertEqual(operations, 1)
    }

    @MainActor
    func testBeforeStartCannotReenterSupervisorBeforeSlotPublication() async throws {
        let supervisor = RunSupervisor()
        addTeardownBlock { _ = try? await supervisor.cancelAndWait() }
        var nestedAdmissions = 0
        let handle = try supervisor.start(
            beforeStart: {
                XCTAssertThrowsError(try supervisor.start(
                    beforeStart: { nestedAdmissions += 1 }, operation: { _ in }
                )) { XCTAssertEqual($0 as? RunSupervisor.StartError, .transitionInProgress) }
            },
            operation: { _ in }
        )
        XCTAssertEqual(nestedAdmissions, 0)
        XCTAssertEqual(supervisor.state, .running(handle.id))
        _ = try await supervisor.wait(for: handle)
    }
}


extension QueueAdmissionPersistenceTests {
    @MainActor
    func testRepetitionPersistsThirdStrikeNoticesAndLatestTailAcrossFreshSQLiteResume() async throws {
        for native in [true, false] {
            let f = try makeFixture(native: native)
            f.thread.agentMode = true; f.thread.projectPath = f.directory.path
            f.thread.workspaceAccessMode = .fullAccessAndCommands
            try Data("Actual fixture read".utf8).write(to: f.directory.appendingPathComponent("note.txt"))
            var calls = 0
            @Sendable func loopText(_ index: Int) -> String {
                "Safe prefix \(index)\n" + #"<tool_call><function=write_file><parameter=content>"# + String(repeating: "abcde", count: 2600)
            }
            if native {
                f.engine._installMLXFullHistoryTestingRuntime(preflight: { _, _ in 64 }) { _, _, _ in
                    calls += 1
                    return AsyncThrowingStream { stream in stream.yield(.chunk(loopText(calls))); stream.finish() }
                }
            } else {
                f.engine._installGGUFTestingRuntime { _, _, _, _ in
                    calls += 1
                    return AsyncThrowingStream { stream in stream.yield(.chunk(loopText(calls))); stream.finish() }
                }
            }
            let model = try XCTUnwrap(f.engine.loadedModel)
            XCTAssertTrue(f.controller.send(prompt: "Read the fixture and report.", images: [], videos: [], docs: [], thread: f.thread, runtime: f.runtime))
            for _ in 0..<2000 where f.controller.isActive(thread: f.thread) { try await Task.sleep(for: .milliseconds(10)) }
            XCTAssertEqual(calls, 3)
            XCTAssertFalse(f.controller.isActive(thread: f.thread))
            let saved = try f.freshThread()
            let record = try XCTUnwrap(saved.runRecords.first { $0.kind == "agent" })
            XCTAssertEqual(record.status, .pausedResumable)
            XCTAssertEqual(record.runtimeState?.repetitiveGenerationPassesStorage, 3)
            XCTAssertTrue(record.runtimeState?.generationRecoveryPendingStorage == true)
            XCTAssertEqual(saved.messages.filter { $0.toolName == "generation_notice" }.count, 3)
            XCTAssertEqual(Set(saved.messages.filter { $0.toolName == "generation_notice" }.compactMap(\.toolRunIdentifier)).count, 3)
            XCTAssertEqual(record.runtimeState?.executionTrace.filter { $0.summary.hasPrefix("repetition_cut ") }.count, 3)
            XCTAssertFalse(saved.messages.contains { $0.isTool && $0.toolName == "write_file" })
            await f.stop()

            let reopened = try LocalChatStore.makeContainer(at: f.storeURL)
            let reopenedContext = ModelContext(reopened); reopenedContext.autosaveEnabled = false
            let thread = try XCTUnwrap(reopenedContext.fetch(FetchDescriptor<ChatThread>()).first { $0.id == f.thread.id })
            let resumeRecord = try XCTUnwrap(thread.runRecords.first { $0.id == record.id })
            let persistence = ChatPersistenceCoordinator(contexts: [reopenedContext])
            let engine = LLMEngine()
            engine._installLoadedMetadataForTesting(model, tokensPerSecond: 1, simulatesLoadedContainer: true)
            let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor())
            runtime.chatAccess = persistence
            let controller = ChatController(persistence: persistence)
            var resumedPasses = 0
            @Sendable func checkPrompt(_ values: [String]) {
                let input = values.joined(separator: "\n")
                XCTAssertTrue(input.contains("Safe prefix 3"))
                XCTAssertEqual(input.components(separatedBy: AgentRepetitionReceipt.instruction).count - 1, 1)
                XCTAssertFalse(input.contains(String(localized: "The model started repeating itself; the repeated part was cut.")))
                XCTAssertFalse(input.contains("<parameter=content>"))
            }
            if native {
                engine._installMLXFullHistoryTestingRuntime(preflight: { _, _ in 64 }) { system, rows, _ in
                    resumedPasses += 1
                    if resumedPasses == 1 { checkPrompt([system] + rows.map(\.content)) }
                    return AsyncThrowingStream { stream in
                        if resumedPasses == 1 { stream.yield(.toolCall(ToolCall(function: .init(name: "read_file", arguments: ["path": .string("note.txt")])))) }
                        else { stream.yield(.chunk(resumedPasses == 2 ? loopText(4) : "The fixture read was observed.")) }
                        stream.finish()
                    }
                }
            } else {
                engine._installGGUFTestingRuntime { rows, _, _, _ in
                    resumedPasses += 1
                    if resumedPasses == 1 { checkPrompt(rows.map(\.content)) }
                    let text = resumedPasses == 1
                        ? try GGUFToolProtocol.atemEnvelope(for: ToolCall(function: .init(name: "read_file", arguments: ["path": .string("note.txt")])))
                        : resumedPasses == 2 ? loopText(4) : "The fixture read was observed."
                    return AsyncThrowingStream { stream in stream.yield(.chunk(text)); stream.finish() }
                }
            }
            let resumed = await controller.resumeSavedAgentRun(resumeRecord, in: thread, runtime: runtime, availableModels: [model])
            XCTAssertTrue(resumed)
            for _ in 0..<2000 where controller.isActive(thread: thread) { try await Task.sleep(for: .milliseconds(10)) }
            XCTAssertEqual(resumedPasses, 3)
            XCTAssertEqual(resumeRecord.runtimeState?.repetitiveGenerationPassesStorage, 1)
            XCTAssertGreaterThan(resumeRecord.runtimeState?.successfulGenerationProgressStorage ?? 0, 0)
            XCTAssertEqual(thread.messages.filter { $0.toolName == "generation_notice" }.count, 4)
            XCTAssertTrue(resumeRecord.runtimeState?.toolHistory.contains { $0.toolName == "read_file" && $0.succeeded && $0.providerWasInvoked } == true)
            await controller.stopAndWait(using: runtime)
            try await runtime.shutdown()
        }
    }
}


extension QueueAdmissionPersistenceTests {
    @MainActor
    func testChildRepetitionSharesParentDurableThirdStrikeAndIsNeverRetried() async throws {
        for native in [true, false] {
            let f = try makeFixture(native: native)
            f.thread.agentMode = true; f.thread.projectPath = f.directory.path
            f.thread.workspaceAccessMode = .fullAccessAndCommands; f.thread.subagentsEnabled = true
            var passes = 0
            let loop = "Child partial " + String(repeating: "01234", count: 2600)
            let request = ToolCall(function: .init(name: "delegate_task", arguments: ["task": .string("Inspect the fixture and report.")]))
            if native {
                f.engine._installMLXFullHistoryTestingRuntime(preflight: { _, _ in 64 }) { _, _, _ in
                    passes += 1
                    return AsyncThrowingStream { stream in
                        if passes == 1 { stream.yield(.toolCall(request)) }
                        else { stream.yield(.chunk(loop)) }
                        stream.finish()
                    }
                }
            } else {
                f.engine._installGGUFTestingRuntime(preflight: { _, _ in 64 }) { _, _, _, _ in
                    passes += 1
                    let text = passes == 1 ? try GGUFToolProtocol.atemEnvelope(for: request) : loop
                    return AsyncThrowingStream { stream in stream.yield(.chunk(text)); stream.finish() }
                }
            }
            XCTAssertTrue(f.controller.send(prompt: "Delegate an inspection of this fixture.", images: [], videos: [], docs: [], thread: f.thread, runtime: f.runtime))
            for _ in 0..<2000 where f.controller.isActive(thread: f.thread) { try await Task.sleep(for: .milliseconds(10)) }
            XCTAssertEqual(passes, 4, "One parent pass plus three child passes; no automatic retry")
            let saved = try f.freshThread()
            let parent = try XCTUnwrap(saved.runRecords.first { $0.kind == "agent" })
            let child = try XCTUnwrap(saved.runRecords.first { $0.kind == "subagent" })
            XCTAssertEqual(parent.status, .pausedResumable); XCTAssertEqual(child.status, .pausedResumable)
            XCTAssertEqual(parent.runtimeState?.repetitiveGenerationPassesStorage, 3)
            XCTAssertEqual(child.runtimeState?.repetitiveGenerationPassesStorage, 3)
            XCTAssertEqual(parent.runtimeState?.generationRecoveryTextStorage, "", "Child reasoning must never become parent assistant history")
            XCTAssertTrue(child.runtimeState?.generationRecoveryTextStorage?.contains("Child partial") == true)
            XCTAssertEqual(parent.runtimeState?.toolHistory.last?.error, .repetitiveGenerationPause)
            XCTAssertEqual(parent.runtimeState?.toolHistory.last?.attempt, 1)
            XCTAssertEqual(saved.messages.filter { $0.toolName == "generation_notice" }.count, 3)
            await f.stop()
        }
    }
}


extension QueueAdmissionPersistenceTests {
    @MainActor
    private func installMCP292(_ f: Fixture, mode: String = "normal") throws {
        let source = URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent("Fixtures/MCP/server.py")
        let target = f.directory.appendingPathComponent("server.py")
        try FileManager.default.copyItem(at: source, to: target)
        XCTAssertEqual(chmod(target.path, 0o700), 0)
        try FileManager.default.createDirectory(at: f.directory.appendingPathComponent(".llmini"), withIntermediateDirectories: true)
        try JSONSerialization.data(withJSONObject: ["servers": [["name": "fixture", "executable": "server.py", "arguments": [mode]]]])
            .write(to: f.directory.appendingPathComponent(".llmini/mcp.json"))
    }

    @MainActor
    private func mcpEvents292(_ f: Fixture) throws -> [[String: Any]] {
        let path = f.directory.appendingPathComponent("mcp-events.jsonl")
        guard FileManager.default.fileExists(atPath: path.path) else { return [] }
        return try String(contentsOf: path, encoding: .utf8).split(separator: "\n").compactMap {
            try JSONSerialization.jsonObject(with: Data($0.utf8)) as? [String: Any]
        }
    }

    @MainActor
    private func appMCPPermissionFixture(_ choice: String?) async throws -> (URL, MCPTestSecrets, MCPAppServer) {
        let root = TestFixtureDirectory.root.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let command = root.appendingPathComponent("server.py"), storage = root.appendingPathComponent("registry.json")
        let source = URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent("Fixtures/MCP/server.py")
        try FileManager.default.copyItem(at: source, to: command)
        XCTAssertEqual(chmod(command.path, 0o700), 0)
        let secrets = MCPTestSecrets(), registry = MCPAppRegistry(storage: storage, secrets: secrets)
        try await registry.save(name: "Local tools", command: command.path, arguments: [], environment: [:], path: "/usr/bin:/bin")
        let server = try XCTUnwrap(registry.servers.first)
        await MCPConnectionTest.run(server: server, registry: registry)
        let catalog = try XCTUnwrap(registry.toolCatalog(scope: server.routeName))
        try MCPPermissionFixture.store(choice, for: server, at: storage, catalog: choice == "alwaysAllow" ? catalog : nil)
        return (storage, secrets, server)
    }

    @MainActor
    private func runAppMCP(_ f: Fixture, runtime: RuntimeCoordinator, server: MCPAppServer,
                           handleApproval: ((ApprovalRequest, Int) -> Bool)? = nil) async throws -> Int {
        let registry = runtime.mcpProjectSettings.registry
        if !registry.selected(server.routeName, chat: f.thread.id) {
            try registry.select(true, key: server.routeName, chat: f.thread.id)
        }
        f.thread.agentMode = true
        f.thread.projectPath = f.directory.path
        let name = MCPToolProvider.exposedName(serverName: server.routeName, originalName: "echo")
        let call = ToolCall(function: .init(name: name, arguments: ["value": .string("fixture response")]))
        var passes = 0
        f.engine._installMLXFullHistoryTestingRuntime(preflight: { _, _ in 64 }) { _, _, tools in
            passes += 1
            XCTAssertTrue(try GGUFToolProtocol.promptMetadata(for: tools).names.contains(name))
            return AsyncThrowingStream { stream in
                if passes == 1 { stream.yield(.toolCall(call)) }
                else { stream.yield(.chunk("The MCP echo tool finished.")) }
                stream.finish()
            }
        }
        let before = try mcpEvents292(f).filter { $0["method"] as? String == "tools/call" }.count
        XCTAssertTrue(f.controller.send(prompt: "Call the MCP echo tool and report its result.", images: [], videos: [], docs: [],
            thread: f.thread, runtime: runtime))
        var approvals = 0
        for _ in 0..<1000 where f.controller.isActive(thread: f.thread) {
            if let request = f.controller.pendingApproval {
                approvals += 1
                XCTAssertEqual(request.scope, .mcpExecution)
                if handleApproval?(request, approvals) != true { f.controller.respond(to: request, approved: true) }
            }
            try await Task.sleep(for: .milliseconds(10))
        }
        XCTAssertFalse(f.controller.isActive(thread: f.thread))
        XCTAssertEqual(try mcpEvents292(f).filter { $0["method"] as? String == "tools/call" }.count, before + 1)
        return approvals
    }

    @MainActor
    func testAppMCPPermissionAsksOncePerChatUntilRegistryReload() async throws {
        let (storage, secrets, server) = try await appMCPPermissionFixture("allowInThisChat")
        let registry = MCPAppRegistry(storage: storage, secrets: secrets)
        let a = try makeFixture(native: true, mcpRegistry: registry)
        let b = try makeFixture(native: true, mcpRegistry: registry)
        let first = try await runAppMCP(a, runtime: a.runtime, server: server)
        let second = try await runAppMCP(a, runtime: a.runtime, server: server)
        let other = try await runAppMCP(b, runtime: b.runtime, server: server)
        let restarted = RuntimeCoordinator(engine: a.engine, runSupervisor: RunSupervisor(),
            mcpProjectSettings: MCPProjectSettings(registry: MCPAppRegistry(storage: storage, secrets: secrets)))
        let afterReload = try await runAppMCP(a, runtime: restarted, server: server)
        await a.controller.stopAndWait(using: restarted)
        XCTAssertEqual([first, second, other, afterReload], [1, 0, 1, 1])
    }

    @MainActor
    func testDefaultAppMCPCanGrantLaunchAndToolsToJustThisChat() async throws {
        let (storage, secrets, server) = try await appMCPPermissionFixture(nil)
        let registry = MCPAppRegistry(storage: storage, secrets: secrets)
        let a = try makeFixture(native: true, mcpRegistry: registry)
        let b = try makeFixture(native: true, mcpRegistry: registry)
        let first = try await runAppMCP(a, runtime: a.runtime, server: server) { request, ordinal in
            if ordinal == 1 {
                XCTAssertNotNil(request.mcpServerGrant)
                request.selectMCPServerGrant()
            }
            return false
        }
        let again = try await runAppMCP(a, runtime: a.runtime, server: server)
        let other = try await runAppMCP(b, runtime: b.runtime, server: server)
        try await registry.save(id: server.id, name: server.name, command: server.command,
            arguments: ["normal"], environment: [:], path: "/usr/bin:/bin")
        let edited = try await runAppMCP(a, runtime: a.runtime, server: server)
        XCTAssertEqual([first, again, other, edited], [1, 0, 2, 2])
        XCTAssertEqual(registry.permission(for: server), .askEveryTime)
    }

    @MainActor
    func testAppMCPDefaultAsksAndAlwaysAllowSurvivesReloadAndByteUpdate() async throws {
        for choice in [nil, "alwaysAllow"] as [String?] {
            let (storage, secrets, server) = try await appMCPPermissionFixture(choice)
            let registry = MCPAppRegistry(storage: storage, secrets: secrets)
            let f = try makeFixture(native: true, mcpRegistry: registry)
            let first = try await runAppMCP(f, runtime: f.runtime, server: server)
            let command = URL(fileURLWithPath: server.command)
            if choice == "alwaysAllow" {
                try await registry.save(id: server.id, name: "Renamed local tools", command: command.path,
                    arguments: [], environment: [:], path: "/usr/bin:/bin")
            }
            try Data((String(contentsOf: command, encoding: .utf8) + "\n# updated launcher\n").utf8).write(to: command)
            let restarted = RuntimeCoordinator(engine: f.engine, runSupervisor: RunSupervisor(),
                mcpProjectSettings: MCPProjectSettings(registry: MCPAppRegistry(storage: storage, secrets: secrets)))
            let afterReload = try await runAppMCP(f, runtime: restarted, server: server)
            await f.controller.stopAndWait(using: restarted)
            XCTAssertEqual([first, afterReload], choice == nil ? [2, 2] : [0, 0])
        }
    }

    @MainActor
    func testAppMCPAlwaysAllowRepromptsAfterASettingsEdit() async throws {
        let (storage, secrets, server) = try await appMCPPermissionFixture("alwaysAllow")
        let registry = MCPAppRegistry(storage: storage, secrets: secrets)
        let f = try makeFixture(native: true, mcpRegistry: registry)
        try await registry.save(id: server.id, name: server.name, command: server.command,
            arguments: ["normal"], environment: [:], path: "/usr/bin:/bin")
        let count = try await runAppMCP(f, runtime: f.runtime, server: server)
        XCTAssertEqual(count, 2)
        XCTAssertEqual(try MCPPermissionFixture.storedChoice(at: storage), "askEveryTime")
    }

    @MainActor
    func testAppMCPAlwaysAllowButtonResolvesLaunchAndToolApproval() async throws {
        for requestToConfirm in [1, 2] {
            let (storage, secrets, server) = try await appMCPPermissionFixture(nil)
            let registry = MCPAppRegistry(storage: storage, secrets: secrets)
            let f = try makeFixture(native: true, mcpRegistry: registry)
            let count = try await runAppMCP(f, runtime: f.runtime, server: server) { request, ordinal in
                XCTAssertTrue(request.canOfferMCPAlwaysAllow)
                XCTAssertEqual(request.mcpAlwaysAllowConfirmation?.serverName, server.name)
                guard requestToConfirm == ordinal else { return false }
                XCTAssertTrue(request.selectMCPAlwaysAllow())
                XCTAssertFalse(request.selectMCPAlwaysAllow())
                return true
            }
            XCTAssertEqual(count, requestToConfirm)
            XCTAssertEqual(registry.permission(for: server), .alwaysAllow)
            let after = try await runAppMCP(f, runtime: f.runtime, server: server)
            XCTAssertEqual(after, 0)
        }
    }

    @MainActor
    func testMCP292ProductionNativeAndGGUFAlwaysAskForLaunchAndEachIdenticalCall() async throws {
        for native in [true, false] {
            for mode in [WorkspaceAccessMode.askEveryTime, .fullAccessInFolder, .fullAccessAndCommands] {
                let f = try makeFixture(native: native)
                try installMCP292(f)
                f.thread.agentMode = true; f.thread.projectPath = f.directory.path; f.thread.workspaceAccessMode = mode
                let name = MCPToolProvider.exposedName(serverName: "fixture", originalName: "echo")
                let call = ToolCall(function: .init(name: name, arguments: ["value": .string("fixture-controller")]))
                var passes = 0
                if native {
                    f.engine._installMLXFullHistoryTestingRuntime(preflight: { _, _ in 64 }) { _, _, tools in
                        passes += 1
                        XCTAssertTrue(try GGUFToolProtocol.promptMetadata(for: tools).names.contains(name))
                        return AsyncThrowingStream { stream in
                            if passes <= 2 { stream.yield(.toolCall(call)) }
                            else { stream.yield(.chunk("The first MCP request was approved and the second was declined.")) }
                            stream.finish()
                        }
                    }
                } else {
                    f.engine._installGGUFTestingRuntime(preflight: { _, _ in 64 }) { _, _, _, _ in
                        passes += 1
                        let text = passes <= 2 ? try GGUFToolProtocol.atemEnvelope(for: call)
                            : "The first MCP request was approved and the second was declined."
                        return AsyncThrowingStream { stream in stream.yield(.chunk(text)); stream.finish() }
                    }
                }
                XCTAssertTrue(f.controller.send(prompt: "Call the MCP echo tool twice and report both results.", images: [], videos: [], docs: [], thread: f.thread, runtime: f.runtime))
                var approvals = 0
                for _ in 0..<1500 where f.controller.isActive(thread: f.thread) {
                    if let request = f.controller.pendingApproval {
                        approvals += 1; XCTAssertEqual(request.scope, .mcpExecution)
                        XCTAssertFalse(request.allowsTaskWideApproval)
                        XCTAssertFalse(request.canOfferMCPAlwaysAllow)
                        if approvals == 1 { XCTAssertNil(request.mcpServerGrant) }
                        f.controller.respond(to: request, approved: approvals < 3, allowAll: true)
                    }
                    try await Task.sleep(for: .milliseconds(10))
                }
                XCTAssertFalse(f.controller.isActive(thread: f.thread)); XCTAssertEqual(approvals, 3)
                XCTAssertEqual(passes, 3)
                let events = try mcpEvents292(f)
                XCTAssertEqual(events.filter { $0["method"] as? String == "tools/call" }.count, 1)
                let started = try XCTUnwrap(events.first { $0["event"] as? String == "start" })
                XCTAssertEqual(started["cwd"] as? String, f.directory.path)
                let environment = try XCTUnwrap(started["environment"] as? [String: String])
                XCTAssertEqual(environment["PATH"], "/usr/bin:/bin"); XCTAssertEqual(environment["LANG"], "C")
                XCTAssertEqual(environment["LC_ALL"], "C"); XCTAssertEqual(environment["LLMINI_WORKSPACE"], f.directory.path)
                #if DEBUG
                let inherited = ProcessInfo.processInfo.environment
                let isolated = AppLaunchPolicy.isIsolatedTestHost(environment: inherited)
                    && inherited["LLMINI_TEST_PREF_ISOLATION"] == "1"
                for key in ["HOME", "CFFIXED_USER_HOME", "LLMINI_TEST_HOST", "LLMINI_TEST_PREF_ISOLATION", "LLMINI_TEST_FS_SANDBOX_PROFILE"] {
                    XCTAssertEqual(environment[key], isolated ? inherited[key] : nil,
                        "The owned-exec child must retain the exact accepted test isolation, without ambient production values")
                }
                #else
                XCTAssertNil(environment["HOME"]); XCTAssertNil(environment["LLMINI_TEST_HOST"])
                #endif
                if let pid = started["pid"] as? Int32 { XCTAssertNil(MCPProcessTree.identity(of: pid)) }
                let saved = try f.freshThread()
                let results = try XCTUnwrap(saved.runRecords.first { $0.kind == "agent" }?.runtimeState).toolHistory.filter { $0.toolName == name }
                XCTAssertEqual(results.count, 2); XCTAssertTrue(results[0].succeeded); XCTAssertEqual(results[1].outcomeKind, .declined)
                let cards = saved.sortedMessages.filter { $0.toolName == name }
                XCTAssertEqual(cards.count, 2)
                XCTAssertEqual(cards.map(\.toolCallIdentifier), results.map { Optional($0.callID.uuidString.lowercased()) })
                XCTAssertEqual(cards.first?.toolApprovalGranted, true); XCTAssertNil(cards.last?.toolApprovalGranted)
                let history = try f.controller.rehydrationHistory(thread: saved, excludingUserMessage: nil,
                    excluding: nil, limit: 0, includingCanonicalAgentTools: true)
                XCTAssertTrue(history.messages.contains { $0.role == .tool && $0.content.contains("fixture-controller") })
                await f.stop()
            }
        }
    }

    @MainActor
    func testMCP292LaunchDenialStartsNoServerEvenInFullAccess() async throws {
        let f = try makeFixture(native: true)
        try installMCP292(f)
        f.thread.agentMode = true; f.thread.projectPath = f.directory.path; f.thread.workspaceAccessMode = .fullAccessAndCommands
        f.engine._installMLXFullHistoryTestingRuntime(preflight: { _, _ in 64 }) { _, _, tools in
            XCTAssertFalse(try GGUFToolProtocol.promptMetadata(for: tools).names.contains { $0.hasPrefix("mcp__") })
            return AsyncThrowingStream { stream in stream.yield(.chunk("The MCP server launch was declined.")); stream.finish() }
        }
        XCTAssertTrue(f.controller.send(prompt: "Inspect the MCP tool availability.", images: [], videos: [], docs: [], thread: f.thread, runtime: f.runtime))
        var approvals = 0
        for _ in 0..<1000 where f.controller.isActive(thread: f.thread) {
            if let request = f.controller.pendingApproval {
                approvals += 1; XCTAssertEqual(request.scope, .mcpExecution); f.controller.respond(to: request, approved: false)
            }
            try await Task.sleep(for: .milliseconds(10))
        }
        XCTAssertEqual(approvals, 1); XCTAssertTrue(try mcpEvents292(f).isEmpty)
        await f.stop()
    }

    @MainActor
    func testMCP292StopJoinsTheServerAndItsTERMResistantHelperBeforeReturning() async throws {
        let f = try makeFixture(native: true)
        try installMCP292(f, mode: "helpers")
        f.thread.agentMode = true; f.thread.projectPath = f.directory.path; f.thread.workspaceAccessMode = .fullAccessAndCommands
        let name = MCPToolProvider.exposedName(serverName: "fixture", originalName: "echo")
        f.engine._installMLXFullHistoryTestingRuntime(preflight: { _, _ in 64 }) { _, _, _ in
            AsyncThrowingStream { stream in stream.yield(.toolCall(ToolCall(function: .init(name: name, arguments: [:])))); stream.finish() }
        }
        XCTAssertTrue(f.controller.send(prompt: "Call the fixture MCP echo.", images: [], videos: [], docs: [], thread: f.thread, runtime: f.runtime))
        var approvals = 0
        for _ in 0..<1000 {
            if let request = f.controller.pendingApproval { approvals += 1; f.controller.respond(to: request, approved: true) }
            if try mcpEvents292(f).contains(where: { $0["method"] as? String == "tools/call" }) { break }
            try await Task.sleep(for: .milliseconds(10))
        }
        XCTAssertEqual(approvals, 2)
        await f.controller.stopAndWait(using: f.runtime)
        let pids = try mcpEvents292(f).filter { ["start", "helper"].contains($0["event"] as? String ?? "") }.compactMap { $0["pid"] as? Int32 }
        XCTAssertEqual(pids.count, 2)
        for pid in pids { XCTAssertNil(MCPProcessTree.identity(of: pid)) }
        await f.stop()
    }
}


extension QueueAdmissionPersistenceTests {
    @MainActor
    func testMCP292DelegatedCallsKeepChildAndCallAttributionWithFreshApprovals() async throws {
        for native in [true, false] {
            let f = try makeFixture(native: native)
            try installMCP292(f)
            f.thread.agentMode = true; f.thread.projectPath = f.directory.path
            f.thread.workspaceAccessMode = .fullAccessAndCommands; f.thread.subagentsEnabled = true
            let name = MCPToolProvider.exposedName(serverName: "fixture", originalName: "echo")
            var passes = 0
            @Sendable func callForPass(_ pass: Int) -> ToolCall? {
                if pass == 1 { return ToolCall(function: .init(name: "delegate_task", arguments: ["task": .string("Use MCP echo twice, then report.")])) }
                if pass == 2 || pass == 3 { return ToolCall(function: .init(name: name, arguments: ["value": .string("child-echo")])) }
                return nil
            }
            if native {
                f.engine._installMLXFullHistoryTestingRuntime(preflight: { _, _ in 64 }) { _, _, tools in
                    passes += 1
                    if passes == 2 || passes == 3 { XCTAssertTrue(try GGUFToolProtocol.promptMetadata(for: tools).names.contains(name)) }
                    return AsyncThrowingStream { stream in
                        if let call = callForPass(passes) { stream.yield(.toolCall(call)) }
                        else { stream.yield(.chunk("One MCP call succeeded and the other was declined.")) }
                        stream.finish()
                    }
                }
            } else {
                f.engine._installGGUFTestingRuntime(preflight: { _, _ in 64 }) { _, _, _, _ in
                    passes += 1
                    let text = try callForPass(passes).map { try GGUFToolProtocol.atemEnvelope(for: $0) }
                        ?? "One MCP call succeeded and the other was declined."
                    return AsyncThrowingStream { stream in stream.yield(.chunk(text)); stream.finish() }
                }
            }
            XCTAssertTrue(f.controller.send(prompt: "Delegate the fixture MCP inspection.", images: [], videos: [], docs: [], thread: f.thread, runtime: f.runtime))
            var approvals = 0
            for _ in 0..<1500 where f.controller.isActive(thread: f.thread) {
                if let request = f.controller.pendingApproval {
                    approvals += 1; XCTAssertEqual(request.scope, .mcpExecution); XCTAssertFalse(request.allowsTaskWideApproval)
                    f.controller.respond(to: request, approved: approvals < 3, allowAll: true)
                }
                try await Task.sleep(for: .milliseconds(10))
            }
            XCTAssertEqual(approvals, 3); XCTAssertEqual(passes, 5)
            let saved = try f.freshThread()
            let child = try XCTUnwrap(saved.runRecords.first { $0.kind == "subagent" }?.runtimeState)
            let cards = saved.sortedMessages.filter { $0.toolName == name }
            XCTAssertEqual(cards.count, 2)
            XCTAssertTrue(cards.allSatisfy { $0.toolChildRunIdentifier == child.id.uuidString.lowercased() })
            XCTAssertEqual(cards.map(\.toolCallIdentifier), child.toolHistory.map { Optional($0.callID.uuidString.lowercased()) })
            XCTAssertEqual(cards.first?.toolApprovalGranted, true)
            let events = try mcpEvents292(f)
            XCTAssertEqual(events.filter { $0["method"] as? String == "tools/call" }.count, 1)
            for event in events where event["event"] as? String == "start" {
                XCTAssertNil(MCPProcessTree.identity(of: try XCTUnwrap(event["pid"] as? Int32)))
            }
            await f.stop()
        }
    }
}

extension QueueAdmissionPersistenceTests {
    @MainActor func testUpdatePauseUsesTheExactRunAndLeavesHistoricalPausedRecordsUntouched() async throws {
        let f = try makeFixture()
        f.thread.agentMode = true; f.thread.projectPath = f.directory.path; f.thread.workspaceAccessMode = .fullAccessAndCommands
        let history = AgentRunRecord(kind: "agent", goal: "Earlier work", status: .pausedResumable, thread: f.thread)
        f.context.insert(history); try f.context.save()
        var entered = false
        f.engine._installGGUFTestingRuntime { _, _, _, _ in
            entered = true
            return AsyncThrowingStream { $0.yield(.chunk("Inspecting the fixture.")) }
        }
        XCTAssertTrue(f.controller.send(prompt: "Inspect the fixture.", images: [], videos: [], docs: [], thread: f.thread, runtime: f.runtime))
        for _ in 0..<500 where !entered { try await Task.sleep(for: .milliseconds(5)) }
        XCTAssertTrue(entered)
        let active = try XCTUnwrap(f.controller.activeRunReference)
        let lease = try await AppUpdateWorkLease.acquire(lanes: [(f.controller, f.runtime)], scheduler: nil, knowledge: nil, owners: nil)
        XCTAssertTrue(f.controller.admissionSuspended); XCTAssertTrue(f.runtime.updateAdmissionSuspended)
        XCTAssertFalse(f.runtime.canStartMemorySave)
        XCTAssertThrowsError(try f.runtime.startRun(operation: { _ in XCTFail("Update lease admitted another run") }))
        XCTAssertEqual(try active.resolve().status, .pausedByUser)
        XCTAssertEqual(history.status, .pausedResumable)
        XCTAssertEqual(try f.freshThread().runRecords.first { $0.id == active.id }?.status, .pausedByUser)
        lease.release(); lease.release()
        XCTAssertFalse(f.controller.admissionSuspended); XCTAssertFalse(f.runtime.updateAdmissionSuspended)
        await f.stop()
    }

    @MainActor func testFailedUpdatePauseStillJoinsTheOtherLaneBeforeReleasingAdmission() async throws {
        let left = try makeFixture(), right = try makeFixture(native: true)
        for f in [left, right] { f.thread.agentMode = true; f.thread.projectPath = f.directory.path; f.thread.workspaceAccessMode = .fullAccessAndCommands }
        var leftEntered = false, rightEntered = false, rightRelease: CheckedContinuation<Void, Never>?
        left.engine._installGGUFTestingRuntime { _, _, _, _ in
            leftEntered = true; return AsyncThrowingStream { $0.yield(.chunk("Working.")) }
        }
        right.engine._installMLXFullHistoryTestingRuntime(preflight: { _, _ in
            rightEntered = true
            await withCheckedContinuation { rightRelease = $0 }
            return 64
        }) { _, _, _ in AsyncThrowingStream { $0.finish() } }
        defer { rightRelease?.resume(); rightRelease = nil }
        for f in [left, right] { XCTAssertTrue(f.controller.send(prompt: "Inspect.", images: [], videos: [], docs: [], thread: f.thread, runtime: f.runtime)) }
        for _ in 0..<500 where !(leftEntered && rightEntered) { try await Task.sleep(for: .milliseconds(5)) }
        XCTAssertTrue(leftEntered && rightEntered)
        left.persistence.simulateSaveFailure(operation: "save finished agent run")
        var finished = false
        let preparation = Task { @MainActor in
            defer { finished = true }
            return try await AppUpdateWorkLease.acquire(lanes: [(left.controller, left.runtime), (right.controller, right.runtime)], scheduler: nil, knowledge: nil, owners: nil)
        }
        for _ in 0..<500 where left.controller.isGenerating { try await Task.sleep(for: .milliseconds(5)) }
        XCTAssertFalse(left.controller.isGenerating); XCTAssertFalse(finished)
        XCTAssertTrue(left.controller.admissionSuspended); XCTAssertTrue(right.controller.admissionSuspended)
        XCTAssertTrue(left.runtime.updateAdmissionSuspended); XCTAssertTrue(right.runtime.updateAdmissionSuspended)
        rightRelease?.resume(); rightRelease = nil
        do { let lease = try await preparation.value; lease.release(); XCTFail("A failed durable save must refuse handoff") } catch {}
        XCTAssertFalse(left.controller.admissionSuspended); XCTAssertFalse(right.controller.admissionSuspended)
        XCTAssertFalse(right.controller.isGenerating); XCTAssertFalse(right.runtime.runSupervisor.hasActiveRun)
        await left.stop(); await right.stop()
    }
}

extension QueueAdmissionPersistenceTests {
    @MainActor func testBuild293MCPProjectOverrideFiltersProductionNativeAndGGUFBeforeManifestAndStillAsksWhenEnabled() async throws {
        for native in [true, false] {
            let f = try makeFixture(native: native)
            try installMCP292(f)
            f.thread.agentMode = true; f.thread.projectPath = f.directory.path; f.thread.workspaceAccessMode = .fullAccessAndCommands
            let file = f.directory.appendingPathComponent(".llmini/mcp.json"), original = try Data(contentsOf: file)
            let name = MCPToolProvider.exposedName(serverName: "fixture", originalName: "echo")
            f.runtime.mcpProjectSettings.setEnabled(false, server: "fixture", project: f.directory)
            if native {
                f.engine._installMLXFullHistoryTestingRuntime(preflight: { _, tools in
                    XCTAssertFalse(try GGUFToolProtocol.promptMetadata(for: tools ?? []).names.contains(name)); return 64
                }) { _, _, _ in AsyncThrowingStream { $0.yield(.chunk("The project server is disabled.")); $0.finish() } }
            } else {
                f.engine._installGGUFTestingRuntime(preflight: { _, _ in 64 }) { messages, _, _, _ in
                    XCTAssertFalse(messages.contains { $0.content.contains(name) })
                    return AsyncThrowingStream { $0.yield(.chunk("The project server is disabled.")); $0.finish() }
                }
            }
            XCTAssertTrue(f.controller.send(prompt: "Inspect project tool availability.", images: [], videos: [], docs: [], thread: f.thread, runtime: f.runtime))
            for _ in 0..<1000 where f.controller.isActive(thread: f.thread) {
                XCTAssertNil(f.controller.pendingApproval); try await Task.sleep(for: .milliseconds(10))
            }
            XCTAssertFalse(f.controller.isActive(thread: f.thread)); XCTAssertTrue(try mcpEvents292(f).isEmpty)
            f.runtime.mcpProjectSettings.setEnabled(true, server: "fixture", project: f.directory)
            let call = ToolCall(function: .init(name: name, arguments: ["value": .string("enabled")]))
            final class Counter: @unchecked Sendable {
                private let lock = NSLock()
                private var value = 0
                func next() -> Int { lock.withLock { value += 1; return value } }
            }
            let counter = Counter()
            if native {
                f.engine._installMLXFullHistoryTestingRuntime(preflight: { _, _ in 64 }) { _, _, tools in
                    XCTAssertTrue(try GGUFToolProtocol.promptMetadata(for: tools).names.contains(name)); let pass = counter.next()
                    return AsyncThrowingStream { stream in
                        if pass == 1 { stream.yield(.toolCall(call)) } else { stream.yield(.chunk("The approved tool returned enabled.")) }
                        stream.finish()
                    }
                }
            } else {
                f.engine._installGGUFTestingRuntime(preflight: { _, _ in 64 }) { _, _, _, _ in
                    let pass = counter.next()
                    let text = pass == 1 ? try GGUFToolProtocol.atemEnvelope(for: call) : "The approved tool returned enabled."
                    return AsyncThrowingStream { $0.yield(.chunk(text)); $0.finish() }
                }
            }
            XCTAssertTrue(f.controller.send(prompt: "Call the enabled project tool.", images: [], videos: [], docs: [], thread: f.thread, runtime: f.runtime))
            var approvals = 0
            for _ in 0..<1500 where f.controller.isActive(thread: f.thread) {
                if let request = f.controller.pendingApproval {
                    approvals += 1; XCTAssertEqual(request.scope, .mcpExecution)
                    f.controller.respond(to: request, approved: true)
                }
                try await Task.sleep(for: .milliseconds(10))
            }
            XCTAssertFalse(f.controller.isActive(thread: f.thread)); XCTAssertEqual(approvals, 2)
            XCTAssertEqual(try mcpEvents292(f).filter { $0["method"] as? String == "tools/call" }.count, 1)
            XCTAssertEqual(try Data(contentsOf: file), original)
            await f.stop()
        }
    }
}
