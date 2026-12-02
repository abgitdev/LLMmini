@preconcurrency import AVFoundation
import CoreImage
import Foundation
import MLXLMCommon
import SwiftData
import XCTest
import AppKit
import SwiftUI

@testable import LLMini

final class AgentAttachmentWorkflowTests: XCTestCase {
    private enum Backend: CaseIterable, Sendable { case mlx, gguf }
    private enum Action: Sendable { case read, finish, hold }
    private enum HarnessError: Error { case deadline, fixture }

    private struct CapturedMessage: Sendable {
        let role: String
        let text: String
        let imagePaths: [String]
        let videoPaths: [String]
        let frameData: [Data]
    }

    private final class Script: @unchecked Sendable {
        private let lock = NSLock()
        private var captured: [[CapturedMessage]] = []
        private var action: Action
        private var removalAfterFirstPass: URL?
        let documentToRemoveAfterFirstPass: URL?

        init(action: Action, documentToRemoveAfterFirstPass: URL? = nil) {
            self.action = action
            self.documentToRemoveAfterFirstPass = documentToRemoveAfterFirstPass
        }

        var passes: [[CapturedMessage]] {
            lock.lock(); defer { lock.unlock() }
            return captured
        }

        func finishOnResume() {
            lock.lock(); defer { lock.unlock() }
            action = .finish
        }

        func removeAfterFirstPass(_ url: URL) {
            lock.lock(); defer { lock.unlock() }
            removalAfterFirstPass = url
        }

        func record(_ messages: [CapturedMessage]) throws -> Action {
            lock.lock()
            captured.append(messages)
            let count = captured.count
            let next = action == .read && count > 1 ? .finish : action
            let removal = removalAfterFirstPass
            lock.unlock()
            if count == 1, let removal { try FileManager.default.removeItem(at: removal) }
            if count == 1, let documentToRemoveAfterFirstPass {
                try FileManager.default.removeItem(at: documentToRemoveAfterFirstPass)
            }
            return next
        }
    }

    @MainActor
    private final class Harness {
        let root: URL
        let workspace: URL
        let image: URL
        let video: URL
        let document: URL
        let backend: Backend
        let model: DiscoveredModel
        let thread: ChatThread
        let container: SwiftData.ModelContainer
        let persistence: SwiftData.ModelContext
        let engine: LLMEngine
        let runtime: RuntimeCoordinator
        let controller = ChatController()
        let script: Script

        init(root: URL, backend: Backend, supportsMedia: Bool, action: Action,
             freezeDocument: Bool) throws {
            self.root = root
            self.backend = backend
            let workspace = root.appendingPathComponent("workspace", isDirectory: true)
            self.workspace = workspace
            image = root.appendingPathComponent("attachments/image.png")
            video = root.appendingPathComponent("attachments/video.mov")
            let document = root.appendingPathComponent("attachments/document.txt")
            self.document = document
            let model = DiscoveredModel(name: "Agent attachment test", inspection: .init(
                canonicalURL: root.appendingPathComponent("synthetic-model"),
                format: .mlxSafetensors, architecture: "qwen3_5",
                kind: supportsMedia ? .vlm : .llm,
                capabilities: .init(
                    visionInput: supportsMedia ? .declared : .unavailable,
                    videoInput: supportsMedia ? .declared : .unavailable,
                    toolCalling: .declared
                ),
                weightLayout: .single("model.safetensors"), sizeBytes: 1,
                incompatibilities: [], preOpensThinking: false,
                directEntryCount: 1, isModelPackage: true
            ))
            self.model = model
            let thread = ChatThread()
            self.thread = thread
            thread.agentMode = true
            thread.projectContextEnabled = true
            thread.projectPath = workspace.path
            thread.workspaceAccessMode = .trustReads
            thread.thinkingEnabled = false
            thread.agentInstructionsEnabled = false
            thread.userMemoryEnabled = false
            thread.projectMemoryEnabled = false
            let container = try TemporaryChatStore.makeContainer()
            self.container = container
            let persistence = SwiftData.ModelContext(container)
            self.persistence = persistence
            persistence.insert(thread)
            try persistence.save()
            let engine = LLMEngine()
            self.engine = engine
            engine._installLoadedMetadataForTesting(model, tokensPerSecond: 1, simulatesLoadedContainer: true)
            let script = Script(action: action,
                                documentToRemoveAfterFirstPass: freezeDocument ? document : nil)
            self.script = script
            if backend == .mlx {
                engine._installMLXFullHistoryTestingRuntime { _, messages, _ in
                    let action = try script.record(messages.map { message in
                        CapturedMessage(role: message.role.rawValue, text: message.content,
                            imagePaths: message.images.map {
                                if case .url(let url) = $0 { return url.path }
                                return "unexpected-image-representation"
                            }, videoPaths: message.videos.map {
                                if case .url(let url) = $0 { return url.path }
                                return "unexpected-video-representation"
                            }, frameData: [])
                    })
                    return AsyncThrowingStream { continuation in
                        switch action {
                        case .read:
                            continuation.yield(.toolCall(ToolCall(function: .init(
                                name: "read_file", arguments: ["path": .string("note.txt")]
                            ), id: UUID().uuidString)))
                        case .finish: continuation.yield(.chunk("Analysis complete."))
                        case .hold:
                            continuation.yield(.chunk("Inspecting attachments."))
                            return
                        }
                        continuation.yield(.info(GenerateCompletionInfo(
                            promptTokenCount: 16, generationTokenCount: 4,
                            promptTime: 0.01, generationTime: 0.01, stopReason: .stop)))
                        continuation.finish()
                    }
                }
            } else {
                engine._installGGUFTestingRuntime { messages, _, _, _ in
                    let action = try script.record(messages.map {
                        CapturedMessage(role: $0.role, text: $0.content,
                            imagePaths: $0.mediaPaths, videoPaths: [], frameData: $0.mediaData)
                    })
                    return AsyncThrowingStream { continuation in
                        switch action {
                        case .read:
                            continuation.yield(.chunk(
                                #"<llmini_tool_call>{"name":"read_file","arguments":{"path":"note.txt"}}</llmini_tool_call>"#))
                        case .finish: continuation.yield(.chunk("Analysis complete."))
                        case .hold:
                            continuation.yield(.chunk("Inspecting attachments."))
                            return
                        }
                        continuation.yield(.info(GGUFGenerationInfo(
                            promptTokenCount: 16, generationTokenCount: 4,
                            tokensPerSecond: 10, stopReason: .stop)))
                        continuation.finish()
                    }
                }
            }
            runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor())
        }

        func send(_ prompt: String, allAttachments: Bool = true) -> Bool {
            controller.send(prompt: prompt, images: [image],
                videos: allAttachments ? [video] : [], docs: allAttachments ? [document] : [],
                thread: thread, runtime: runtime)
        }

        func waitForFirstPass() async throws {
            for _ in 0..<1_000 where script.passes.isEmpty && controller.isActive(thread: thread) {
                try await Task.sleep(nanoseconds: 10_000_000)
            }
            guard !script.passes.isEmpty else {
                XCTFail("The Agent did not reach its first backend pass")
                throw HarnessError.deadline
            }
        }

        func waitForCompletion() async throws {
            for _ in 0..<1_000 where controller.isActive(thread: thread) {
                try await Task.sleep(nanoseconds: 10_000_000)
            }
            guard !controller.isActive(thread: thread) else {
                XCTFail("The Agent attachment run did not terminate")
                throw HarnessError.deadline
            }
        }
    }

    @MainActor
    func testDeletedOriginalImageSurvivesPreparedSendNextPassAndResume() async throws {
        for backend in Backend.allCases {
            try await withHarness(backend, action: .read) { h in
                let prepared = try await h.controller.prepareAttachmentInput(images: [h.image], videos: [],
                    documents: [], thread: h.thread, runtime: h.runtime)
                let receipt = try XCTUnwrap(prepared)
                let originalBytes = try Data(contentsOf: h.image)
                let taskCopy = try XCTUnwrap(receipt.snapshot.imageURLs.first)
                try FileManager.default.removeItem(at: h.image)
                XCTAssertTrue(h.controller.send(prompt: "Read note.txt, then analyze the image.", images: [h.image], videos: [], docs: [],
                    thread: h.thread, runtime: h.runtime, attachmentReceipt: receipt))
                try await h.waitForCompletion()
                XCTAssertEqual(h.script.passes.count, 2)
                let stored = try XCTUnwrap(h.thread.messages.first(where: \.isUser)?.imagePaths.first)
                XCTAssertTrue(ChatImageStore.shared.contains(URL(fileURLWithPath: stored), chatID: h.thread.id))
                for pass in h.script.passes {
                    if backend == .mlx { XCTAssertTrue(pass.contains { $0.imagePaths == [stored] }) }
                    else { XCTAssertTrue(pass.contains { $0.frameData == [originalBytes] }) }
                }
                XCTAssertFalse(FileManager.default.fileExists(atPath: taskCopy.path), "The task's private copy became the chat's image")
                XCTAssertTrue(FileManager.default.fileExists(atPath: stored), "A sent image stays with its chat after the task completes")
            }
            try await withHarness(backend, action: .hold) { h in
                XCTAssertTrue(h.send("Analyze the image.", allAttachments: false))
                try await h.waitForFirstPass()
                await h.controller.pauseAndWait(using: h.runtime)
                let record = try XCTUnwrap(h.thread.runRecords.first)
                let copy = try XCTUnwrap(record.runtimeState?.attachmentSnapshotStorage?.imageURLs.first)
                try FileManager.default.removeItem(at: h.image)
                XCTAssertTrue(FileManager.default.fileExists(atPath: copy.path))
                h.script.finishOnResume()
                let resumed = await h.controller.resumeInterruptedRun(in: h.thread, runtime: h.runtime, availableModels: [h.model])
                XCTAssertTrue(resumed)
                try await h.waitForCompletion()
                XCTAssertEqual(h.script.passes.count, 2)
                XCTAssertEqual(record.status, .completed)
            }
        }
    }

    @MainActor
    func testMissingOversizeReferenceVideoContinuesNextPassAndResumeWithNotice() async throws {
        for backend in Backend.allCases {
            try await withHarness(backend, action: .hold) { h in
                // A valid short video can have a large container without exceeding duration limits.
                let handle = try FileHandle(forWritingTo: h.video)
                try handle.truncate(atOffset: UInt64(AgentAttachmentStore.maximumFileBytes + 1)); try handle.close()
                XCTAssertTrue(h.send("Analyze the attached files."))
                try await h.waitForFirstPass()
                await h.controller.pauseAndWait(using: h.runtime)
                let record = try XCTUnwrap(h.thread.runRecords.first)
                let snapshot = try XCTUnwrap(record.runtimeState?.attachmentSnapshotStorage)
                XCTAssertEqual(snapshot.videoURLs, [h.video])
                try FileManager.default.removeItem(at: h.video)
                h.script.finishOnResume()
                let resumed = await h.controller.resumeInterruptedRun(in: h.thread, runtime: h.runtime, availableModels: [h.model])
                XCTAssertTrue(resumed)
                try await h.waitForCompletion()
                XCTAssertEqual(record.status, .completed)
                XCTAssertEqual(h.script.passes.count, 2)
                XCTAssertTrue(h.script.passes.last?.contains { $0.text.contains("no longer available") } == true)
                XCTAssertTrue(h.thread.messages.contains { $0.toolName == "attachment_notice" })
            }
        }
    }

    @MainActor
    func testDeletedOversizeVideoBetweenToolPassesContinuesWithoutStaleMedia() async throws {
        for backend in Backend.allCases {
            try await withHarness(backend, action: .read) { h in
                let handle = try FileHandle(forWritingTo: h.video)
                try handle.truncate(atOffset: UInt64(AgentAttachmentStore.maximumFileBytes + 1)); try handle.close()
                h.script.removeAfterFirstPass(h.video)
                XCTAssertTrue(h.send("Read note.txt, then analyze attachments."))
                try await h.waitForCompletion()
                XCTAssertEqual(h.thread.runRecords.first?.status, .completed)
                XCTAssertEqual(h.script.passes.count, 2)
                let last = try XCTUnwrap(h.script.passes.last)
                XCTAssertTrue(last.contains { $0.text.contains("no longer available") })
                XCTAssertFalse(last.contains { !$0.videoPaths.isEmpty })
                if backend == .gguf {
                    XCTAssertTrue(last.contains { $0.frameData.count == 1 }, "Only the image remains")
                    XCTAssertFalse(last.contains { $0.text.contains("[Local video preprocessing]") })
                }
                XCTAssertEqual(h.thread.messages.filter { $0.toolName == "attachment_notice" }.count, 1)
            }
        }
    }

    @MainActor
    func testOldReferenceOnlySnapshotResumesAfterItsOriginalImageIsDeleted() async throws {
        for backend in Backend.allCases {
            try await withHarness(backend, action: .hold) { h in
                XCTAssertTrue(h.send("Analyze the attached image.", allAttachments: false))
                try await h.waitForFirstPass()
                await h.controller.pauseAndWait(using: h.runtime)
                let record = try XCTUnwrap(h.thread.runRecords.first)
                var state = try XCTUnwrap(record.runtimeState)
                try state.attachmentSnapshotStorage?.removeOwnedCopies()
                let reference = AgentAttachmentSnapshot.FileBinding(url: h.image, identity: try BoundedFileReader.identity(at: h.image))
                state.attachmentSnapshotStorage = .init(sourceUserMessageID: try XCTUnwrap(state.attachmentSnapshotStorage?.sourceUserMessageID),
                    images: [reference], videos: [], documentPromptBlock: "", documentCount: 0)
                record.runtimeState = state
                try h.persistence.save()
                try FileManager.default.removeItem(at: h.image)
                h.script.finishOnResume()
                let resumed = await h.controller.resumeInterruptedRun(in: h.thread, runtime: h.runtime, availableModels: [h.model])
                XCTAssertTrue(resumed)
                try await h.waitForCompletion()
                XCTAssertEqual(record.status, .completed)
                XCTAssertEqual(h.script.passes.count, 2)
                XCTAssertTrue(h.script.passes.last?.contains { $0.text.contains("no longer available") } == true)
                XCTAssertTrue(h.thread.messages.contains { $0.toolName == "attachment_notice" })
            }
        }
    }

    @MainActor
    func testChatDeletionRemovesCopiedAttachmentsOfPausedTask() async throws {
        try await withHarness(.mlx, action: .hold) { h in
            XCTAssertTrue(h.send("Analyze the attached files."))
            try await h.waitForFirstPass()
            await h.controller.pauseAndWait(using: h.runtime)
            let state = try XCTUnwrap(h.thread.runRecords.first?.runtimeState)
            // The image belongs to its own chat; a task still owns its copy of a video.
            let image = try XCTUnwrap(state.attachmentSnapshotStorage?.imageURLs.first)
            XCTAssertTrue(ChatImageStore.shared.contains(image, chatID: h.thread.id))
            let copy = try XCTUnwrap(state.attachmentSnapshotStorage?.videoURLs.first)
            XCTAssertNotEqual(copy, h.video)
            let store = try ChatStore(unavailableReason: "Test isolation")
            let thread = try store.createThread(mode: .temporary)
            let record = AgentRunRecord(kind: "agent", goal: "Analyze", status: .pausedByUser)
            let context = try XCTUnwrap(thread.modelContext)
            context.insert(record); record.thread = thread; record.runtimeState = state
            try context.save()
            _ = try store.delete([thread])
            XCTAssertFalse(FileManager.default.fileExists(atPath: copy.path))
            XCTAssertTrue(FileManager.default.fileExists(atPath: image.path), "Another chat's image is not this chat's to remove")
            XCTAssertTrue(FileManager.default.fileExists(atPath: h.video.path))
        }
    }

    @MainActor
    func testP1CPreparedSendFreezesDocumentsAndBindsTheActualMessageOnBothBackends() async throws {
        for backend in Backend.allCases {
            try await withHarness(backend) { h in
                let prepared = try await h.controller.prepareAttachmentInput(images: [h.image], videos: [h.video],
                    documents: [h.document], thread: h.thread, runtime: h.runtime)
                let receipt = try XCTUnwrap(prepared)
                try FileManager.default.removeItem(at: h.document)
                XCTAssertTrue(h.controller.send(prompt: "Analyze the prepared attachments.", images: [h.image], videos: [h.video],
                    docs: [h.document], thread: h.thread, runtime: h.runtime, attachmentReceipt: receipt))
                try await h.waitForCompletion()
                XCTAssertEqual(h.script.passes.count, 1)
                let record = try XCTUnwrap(h.thread.runRecords.first), user = try XCTUnwrap(h.thread.messages.first(where: \.isUser))
                let saved = try XCTUnwrap(record.runtimeState?.attachmentSnapshotStorage)
                XCTAssertEqual(saved.sourceUserMessageID, try ChatController.attachmentMessageID(user))
                XCTAssertTrue(saved.documentPromptBlock.contains("Frozen attachment fact."))
                XCTAssertEqual(saved.documentPromptBlock, user.attachmentPromptBlock)
                let pass = try XCTUnwrap(h.script.passes.first)
                XCTAssertTrue(pass.contains { $0.text.contains("Frozen attachment fact.") })
            }
        }
    }

    private final class P1CBlockedAttachment: @unchecked Sendable {
        let entered: XCTestExpectation
        let release = DispatchSemaphore(value: 0)
        private let lock = NSLock()
        private var main = false
        init(_ entered: XCTestExpectation) { self.entered = entered }
        func wait() { lock.withLock { main = Thread.isMainThread }; entered.fulfill(); release.wait() }
        var onMain: Bool { lock.withLock { main } }
    }

    @MainActor
    func testP1CAttachmentPreparationRejectsStaleDraftThreadModelRoutingAndCompletedAdmission() async throws {
        for change in ["draft", "thread", "model", "routing", "admission"] {
            try await withHarness(.mlx) { h in
                let ready = try await PreparedAttachmentInput.capture(images: [h.image], videos: [], documents: [h.document])
                let gate = P1CBlockedAttachment(expectation(description: "blocked attachment \(change)"))
                h.controller.attachmentReadPreparation = .init(read: { _, _, _ in gate.wait(); return ready })
                var current = true
                let task = Task { try await h.controller.prepareAttachmentInput(images: [h.image], videos: [], documents: [h.document],
                    thread: h.thread, runtime: h.runtime, isCurrent: { current }) }
                defer { gate.release.signal(); task.cancel() }
                await fulfillment(of: [gate.entered], timeout: 5)
                XCTAssertFalse(gate.onMain)
                switch change {
                case "draft": current = false
                case "thread": h.thread.systemPrompt = "Changed while validating"
                case "model":
                    await h.engine.unload()
                    h.engine._installLoadedMetadataForTesting(h.model, tokensPerSecond: 1, simulatesLoadedContainer: true)
                case "routing": h.controller.modelRoutingRevision = UUID()
                default:
                    let run = try h.runtime.runSupervisor.start(operation: { _ in })
                    _ = try await h.runtime.runSupervisor.wait(for: run)
                    XCTAssertNil(h.runtime.runSupervisor.currentRunID, "The completed admission returned to idle")
                }
                gate.release.signal()
                do { _ = try await task.value; XCTFail("Stale \(change) must not publish a receipt") }
                catch { XCTAssertTrue(error is CancellationError, "\(error)") }
                XCTAssertTrue(h.script.passes.isEmpty)
                XCTAssertTrue(h.thread.messages.isEmpty)
            }
        }
    }

    @MainActor
    func testP1CAttachmentStopEraseChatAndRootReplacementJoinBlockedReaders() async throws {
        for change in ["stop", "erase", "chat", "root"] {
            try await withHarness(.mlx) { h in
                let ready = try await PreparedAttachmentInput.capture(images: [h.image], videos: [], documents: [])
                let gate = P1CBlockedAttachment(expectation(description: "owned attachment \(change)"))
                h.controller.attachmentReadPreparation = .init(read: { _, _, _ in gate.wait(); return ready })
                let task = Task { try await h.controller.prepareAttachmentInput(images: [h.image], videos: [], documents: [],
                    thread: h.thread, runtime: h.runtime) }
                defer { gate.release.signal(); task.cancel() }
                await fulfillment(of: [gate.entered], timeout: 5)
                if change == "erase" {
                    h.controller.suspendAdmission()
                    h.controller.discardDeletedChatContinuations([h.thread.runtimeDescriptor.identity])
                } else if change == "chat" { h.controller.cancelUnselectedProjectProgressRead(keeping: []) }
                else if change == "root" {
                    h.thread.projectPath = h.root.appendingPathComponent("other").path
                    h.controller.projectProgressRootDidChange(in: h.thread)
                }
                var joined = false
                let join = Task {
                    if change == "stop" { await h.controller.stopAndWait(using: h.runtime) }
                    else { await h.controller.waitForResumePreparation() }
                    joined = true
                }
                await Task.yield(); XCTAssertFalse(joined)
                gate.release.signal(); await join.value
                do { _ = try await task.value; XCTFail("Cancelled attachment cannot publish") }
                catch { XCTAssertTrue(error is CancellationError) }
                XCTAssertFalse(h.controller.attachmentReadPreparation.hasPending)
                XCTAssertTrue(h.script.passes.isEmpty)
                if change == "erase" { h.controller.resumeAdmission() }
            }
        }
    }

    @MainActor
    func testP1CQueueReceiptSurvivesStoreReloadDeletedDocumentAndResume() async throws {
        for backend in Backend.allCases {
            try await withHarness(backend, action: .hold) { h in
                let prepared = try await h.controller.prepareAttachmentInput(images: [h.image], videos: [h.video],
                    documents: [h.document], thread: h.thread, runtime: h.runtime)
                let receipt = try XCTUnwrap(prepared)
                XCTAssertTrue(h.controller.enqueue(prompt: "Analyze the queued attachments.", images: [h.image], videos: [h.video], docs: [h.document],
                    scheduledFor: nil, disposition: .afterCurrentRun, thread: h.thread, runtime: h.runtime, attachmentReceipt: receipt))
                let turn = try XCTUnwrap(h.thread.queuedTurns.first)
                let restored = try XCTUnwrap(ModelContext(h.container).fetch(FetchDescriptor<QueuedTurn>()).first)
                let saved = try PreparedAttachmentInput.decode(XCTUnwrap(restored.attachmentReceiptData))
                XCTAssertEqual(saved.snapshot.imageURLs.map(\.path), restored.imagePaths, "A queued image waits in its chat")
                XCTAssertTrue(ChatImageStore.shared.contains(try XCTUnwrap(saved.snapshot.imageURLs.first), chatID: h.thread.id))
                XCTAssertEqual(saved.snapshot.videos, receipt.snapshot.videos)
                XCTAssertEqual(saved.snapshot.documentPromptBlock, receipt.snapshot.documentPromptBlock)
                XCTAssertEqual(saved.documentPaths, receipt.input.documentPaths)
                try FileManager.default.removeItem(at: h.document)
                let started = await h.controller.processNextQueuedTurnWithProjectAccess(in: h.thread, runtime: h.runtime)
                XCTAssertTrue(started)
                try await h.waitForFirstPass()
                XCTAssertNotNil(turn.admittedRunID)
                await h.controller.pauseAndWait(using: h.runtime)
                h.script.finishOnResume()
                let resumed = await h.controller.resumeInterruptedRun(in: h.thread, runtime: h.runtime, availableModels: [h.model])
                XCTAssertTrue(resumed)
                try await h.waitForCompletion()
                XCTAssertEqual(h.script.passes.count, 2)
                for pass in h.script.passes { XCTAssertTrue(pass.contains { $0.text.contains("Frozen attachment fact.") }) }
            }
        }
    }

    @MainActor
    func testQueuedMediaUsesCopyAfterOriginalChanges() async throws {
        try await withHarness(.mlx) { h in
            let prepared = try await h.controller.prepareAttachmentInput(images: [h.image], videos: [], documents: [],
                thread: h.thread, runtime: h.runtime)
            let receipt = try XCTUnwrap(prepared)
            XCTAssertTrue(h.controller.enqueue(prompt: "Analyze this image.", images: [h.image], videos: [], docs: [], scheduledFor: nil,
                disposition: .afterCurrentRun, thread: h.thread, runtime: h.runtime, attachmentReceipt: receipt))
            let turn = try XCTUnwrap(h.thread.queuedTurns.first)
            try Self.png(color: .blue).write(to: h.image, options: .atomic)
            let started = await h.controller.processNextQueuedTurnWithProjectAccess(in: h.thread, runtime: h.runtime)
            XCTAssertTrue(started)
            try await h.waitForCompletion()
            XCTAssertNotNil(turn.admittedRunID)
            XCTAssertEqual(h.script.passes.count, 1)
        }
    }

    @MainActor
    func testP1CResumeOwnsAttachmentValidationAndRejectsBlockedStaleStateWithoutAnotherPass() async throws {
        for change in ["stop", "thread", "model", "record"] {
            try await withHarness(.mlx, action: .hold) { h in
                XCTAssertTrue(h.send("Analyze the attached files."))
                try await h.waitForFirstPass()
                await h.controller.pauseAndWait(using: h.runtime)
                let record = try XCTUnwrap(h.thread.runRecords.first)
                XCTAssertEqual(record.status, .pausedByUser)
                let gate = P1CBlockedAttachment(expectation(description: "Resume attachment validation held"))
                h.controller.attachmentReadPreparation = .init(validate: { input in gate.wait(); try await input.validateFresh() })
                let resume = Task { await h.controller.resumeInterruptedRun(in: h.thread, runtime: h.runtime, availableModels: [h.model]) }
                defer { gate.release.signal(); resume.cancel() }
                await fulfillment(of: [gate.entered], timeout: 5)
                XCTAssertFalse(gate.onMain); XCTAssertFalse(h.runtime.runSupervisor.hasActiveRun)
                var stop: Task<Void, Never>?, replacement: Data?
                if change == "stop" {
                    XCTAssertTrue(h.controller.stop(using: h.runtime))
                    stop = Task { await h.controller.stopAndWait(using: h.runtime) }
                } else if change == "thread" { h.thread.systemPrompt = "Changed while Resume validates files" }
                else if change == "model" { await h.engine.unload() }
                else {
                    replacement = try XCTUnwrap(record.runtimeStateData) + Data([32])
                    record.runtimeStateData = replacement
                    try h.persistence.save()
                }
                gate.release.signal()
                let started = await resume.value
                await stop?.value
                XCTAssertFalse(started); XCTAssertEqual(h.script.passes.count, 1)
                XCTAssertEqual(record.status, .pausedByUser)
                if let replacement { XCTAssertEqual(record.runtimeStateData, replacement) }
            }
        }
    }

    @MainActor
    func testP1CObsoleteAttachmentErrorsAreCancelledInsteadOfPublishedToChangedOwners() async throws {
        for change in ["draft", "thread", "model", "stop"] {
            try await withHarness(.mlx) { h in
                let gate = P1CBlockedAttachment(expectation(description: "held metadata error"))
                h.controller.attachmentReadPreparation = .init(read: { _, _, _ in gate.wait(); throw HarnessError.fixture })
                var current = true
                let task = Task { try await h.controller.prepareAttachmentInput(images: [h.image], videos: [], documents: [],
                    thread: h.thread, runtime: h.runtime, isCurrent: { current }) }
                defer { gate.release.signal(); task.cancel() }
                await fulfillment(of: [gate.entered], timeout: 5)
                var stop: Task<Void, Never>?
                if change == "draft" { current = false }
                else if change == "thread" { h.thread.systemPrompt = "Changed owner" }
                else if change == "model" { await h.engine.unload() }
                else {
                    let stopped = expectation(description: "Stop revokes metadata publication")
                    stop = Task {
                        XCTAssertTrue(h.controller.stop(using: h.runtime))
                        stopped.fulfill()
                        await h.controller.stopAndWait(using: h.runtime)
                    }
                    await fulfillment(of: [stopped], timeout: 5)
                }
                gate.release.signal()
                do { _ = try await task.value; XCTFail("An obsolete error cannot publish a receipt") }
                catch { XCTAssertTrue(error is CancellationError, "Obsolete \(change) error escaped: \(error)") }
                await stop?.value
                XCTAssertTrue(h.thread.messages.isEmpty); XCTAssertTrue(h.script.passes.isEmpty)
            }
        }
    }

    @MainActor
    func testP1CPreparedReceiptCannotBeBorrowedByAnotherThreadOrChangedSettings() async throws {
        for foreignThread in [false, true] {
            try await withHarness(.mlx) { h in
                let prepared = try await h.controller.prepareAttachmentInput(images: [h.image], videos: [], documents: [], thread: h.thread, runtime: h.runtime)
                let receipt = try XCTUnwrap(prepared)
                let target: ChatThread
                if foreignThread {
                    target = ChatThread(); target.agentMode = true; target.projectContextEnabled = true; target.projectPath = h.workspace.path
                    target.agentInstructionsEnabled = false; target.userMemoryEnabled = false; target.projectMemoryEnabled = false; target.thinkingEnabled = false
                    h.persistence.insert(target); try h.persistence.save()
                } else { target = h.thread; target.systemPrompt = "Changed after preparation returned" }
                XCTAssertFalse(h.controller.send(prompt: "Analyze this image", images: [h.image], videos: [], docs: [],
                    thread: target, runtime: h.runtime, attachmentReceipt: receipt))
                XCTAssertFalse(h.controller.enqueue(prompt: "Analyze this image", images: [h.image], videos: [], docs: [], scheduledFor: nil,
                    disposition: .afterCurrentRun, thread: target, runtime: h.runtime, attachmentReceipt: receipt))
                XCTAssertTrue(target.messages.isEmpty); XCTAssertTrue(target.queuedTurns.isEmpty)
                XCTAssertTrue(h.script.passes.isEmpty)
            }
        }
    }

    @MainActor
    func testP1CQueuedInputAndReceiptEditsCannotBorrowBlockedPreparation() async throws {
        for editReceipt in [false, true] {
            try await withHarness(.mlx) { h in
                let ready = try await PreparedAttachmentInput.capture(images: [h.image], videos: [], documents: [])
                XCTAssertTrue(h.controller.enqueue(prompt: "Analyze queued image", images: [h.image], videos: [], docs: [], scheduledFor: nil,
                    disposition: .afterCurrentRun, thread: h.thread, runtime: h.runtime))
                let turn = try XCTUnwrap(h.thread.queuedTurns.first)
                let gate = P1CBlockedAttachment(expectation(description: "queue input held"))
                h.controller.attachmentReadPreparation = .init(read: { _, _, _ in gate.wait(); return ready })
                let task = Task { try await h.controller.prepareQueuedAttachmentInput(turn, thread: h.thread, runtime: h.runtime, isCurrent: { true }) }
                defer { gate.release.signal(); task.cancel() }
                await fulfillment(of: [gate.entered], timeout: 5)
                if editReceipt { turn.attachmentReceiptData = try ready.encoded() }
                else { turn.imagePaths = [h.root.appendingPathComponent("other.png").path] }
                gate.release.signal()
                do { _ = try await task.value; XCTFail("Edited queue input cannot borrow old validation") }
                catch { XCTAssertTrue(error is CancellationError) }
                XCTAssertNil(turn.admittedRunID)
                XCTAssertTrue(h.script.passes.isEmpty)
            }
        }
    }

    @MainActor
    func testP1CNativeComposerSendUsesPreparedReceiptAndNeverSynchronousFileAdmission() async throws {
        try await withHarness(.mlx) { h in
            let draft = ComposerDraft(); draft.text = "Analyze the native composer attachments."
            draft.images = [h.image]; draft.documents = [h.document]
            let accepted = expectation(description: "native composer admitted")
            let reads = P1CNativeReads()
            let field = PromptField(isGenerating: false, isModelLoaded: true, isInputEnabled: true, disabledPlaceholder: "",
                supportsImages: true, supportsVideo: true, attachmentsEnabled: true, maximumPromptBytes: ChatContentPolicy.maxUserPromptBytes,
                queuedTurns: [], onSend: { _, _, _, _ in XCTFail("Prepared Send must own admission"); return false },
                onQueue: { _, _, _, _, _, _ in XCTFail("Unexpected Queue"); return false }, onRemoveQueuedTurn: { _ in }, onStop: {},
                draft: draft, onPrepareAndSend: { text, images, videos, documents, current in
                    let input = try await h.controller.prepareAttachmentInput(images: images, videos: videos, documents: documents,
                        thread: h.thread, runtime: h.runtime, isCurrent: current)
                    try FileManager.default.removeItem(at: h.document)
                    let result = h.controller.send(prompt: text, images: images, videos: videos, docs: documents,
                        thread: h.thread, runtime: h.runtime, attachmentReceipt: input)
                    XCTAssertTrue(result); accepted.fulfill(); return result
                })
            let host = NSHostingView(rootView: field.frame(width: 800).padding(12))
            let window = NSWindow(contentRect: .init(x: 0, y: 0, width: 840, height: 300), styleMask: [.titled], backing: .buffered, defer: false)
            window.isReleasedWhenClosed = false; window.contentView = host
            window.setFrameOrigin(.init(x: (NSScreen.screens.map { $0.frame.maxX }.max() ?? 2000) + 100, y: 100))
            if !NSRunningApplication.current.isFinishedLaunching { NSApp.finishLaunching() }
            NSApp.accessibilitySetValue(true, forAttribute: .init(rawValue: "AXManualAccessibility"))
            NSApp.accessibilitySetValue(true, forAttribute: .init(rawValue: "AXEnhancedUserInterface"))
            defer {
                window.contentView = nil; window.close()
                NSApp.accessibilitySetValue(false, forAttribute: .init(rawValue: "AXManualAccessibility"))
                NSApp.accessibilitySetValue(false, forAttribute: .init(rawValue: "AXEnhancedUserInterface"))
            }
            window.orderFrontRegardless(); host.layoutSubtreeIfNeeded()
            try await Task.sleep(for: .milliseconds(150))
            let send = try XCTUnwrap(p1cAXNodes(host).first { $0.identifier == "composer.send" })
            await AttachmentPolicy.$fileValidationObserver.withValue({ if Thread.isMainThread { reads.record() } }) {
                XCTAssertTrue(send.press())
                await fulfillment(of: [accepted], timeout: 10)
            }
            try await h.waitForCompletion()
            XCTAssertEqual(reads.count, 0)
            XCTAssertTrue(draft.text.isEmpty); XCTAssertTrue(draft.images.isEmpty)
            XCTAssertEqual(h.script.passes.count, 1)
            let pass = try XCTUnwrap(h.script.passes.first)
            XCTAssertTrue(pass.contains { $0.text.contains("Frozen attachment fact.") })
        }
    }

    private final class P1CNativeReads: @unchecked Sendable {
        private let lock = NSLock(); private var storage = 0
        func record() { lock.withLock { storage += 1 } }
        var count: Int { lock.withLock { storage } }
    }

    private struct P1CAXNode {
        let object: NSObject
        var modern: (any NSAccessibilityProtocol)? { object as? any NSAccessibilityProtocol }
        func getter(_ name: String) -> Any? {
            let selector = NSSelectorFromString(name)
            return object.responds(to: selector) ? object.perform(selector)?.takeUnretainedValue() : nil
        }
        var identifier: String? { modern?.accessibilityIdentifier() ?? getter("accessibilityIdentifier") as? String }
        var children: [Any] { modern?.accessibilityChildren() ?? getter("accessibilityChildren") as? [Any] ?? [] }
        func press() -> Bool {
            if let modern { return modern.accessibilityPerformPress() }
            let selector = NSSelectorFromString("accessibilityPerformPress")
            guard object.responds(to: selector), let method = object.method(for: selector) else { return false }
            typealias Press = @convention(c) (AnyObject, Selector) -> Bool
            return unsafeBitCast(method, to: Press.self)(object, selector)
        }
    }

    @MainActor private func p1cAXNodes(_ host: NSView) -> [P1CAXNode] {
        var pending: [Any] = [host], seen = Set<ObjectIdentifier>(), result: [P1CAXNode] = []
        while !pending.isEmpty, result.count < 10_000 {
            guard let object = pending.removeLast() as? NSObject, seen.insert(ObjectIdentifier(object)).inserted else { continue }
            let node = P1CAXNode(object: object); result.append(node); pending += node.children
            if let view = object as? NSView { pending += view.subviews }
        }
        return result
    }

    @MainActor
    func testMLXAgentReceivesImageVideoAndFrozenDocumentAcrossReadTool() async throws {
        try await assertToolContinuation(.mlx)
    }

    @MainActor
    func testGGUFAgentReceivesImageAndVideoFramesAndFrozenDocumentAcrossReadTool() async throws {
        try await assertToolContinuation(.gguf)
    }

    @MainActor
    private func assertToolContinuation(_ backend: Backend) async throws {
        try await withHarness(backend, action: .read, freezeDocument: true) { h in
            let prompt = "Call read_file for note.txt, then analyze the attached files."
            XCTAssertTrue(h.send(prompt))
            try await h.waitForCompletion()
            XCTAssertEqual(h.script.passes.count, 2)
            XCTAssertFalse(FileManager.default.fileExists(atPath: h.document.path))
            for pass in h.script.passes { try self.assertMedia(pass, harness: h, prompt: prompt) }
            XCTAssertTrue(h.thread.messages.contains { $0.isTool && $0.toolName == "read_file" })
            let record = try XCTUnwrap(h.thread.runRecords.first)
            XCTAssertEqual(record.status, .completed)
            let state = try XCTUnwrap(record.runtimeState)
            XCTAssertEqual(state.task, prompt)
            XCTAssertNil(state.taskContract, "Agent instructions stay in the transcript, without a second contract gate")
            let frozen = try XCTUnwrap(state.attachmentSnapshotStorage)
            XCTAssertEqual(frozen.videos.map(\.originalPath), [h.video.path])
            XCTAssertTrue(frozen.documentPromptBlock.contains("Frozen attachment fact."))
            let user = try XCTUnwrap(h.thread.sortedMessages.first { $0.isUser })
            let stored = URL(fileURLWithPath: try XCTUnwrap(user.imagePaths.first))
            XCTAssertTrue(ChatImageStore.shared.contains(stored, chatID: h.thread.id))
            XCTAssertEqual(stored.lastPathComponent, h.image.lastPathComponent)
            XCTAssertEqual(frozen.imageURLs.map(\.path), user.imagePaths, "The task reads the chat's own copy")
            XCTAssertEqual(user.videoPaths, [h.video.path])
            XCTAssertEqual(user.docPaths, [h.document.path])
            let freshContext = SwiftData.ModelContext(h.container)
            let saved = try XCTUnwrap(freshContext.fetch(FetchDescriptor<AgentRunRecord>()).first)
            XCTAssertEqual(saved.runtimeState?.attachmentSnapshotStorage, frozen)
        }
    }

    @MainActor
    func testPauseResumeWithDeletedOriginalVideoUsesCopy() async throws {
        try await assertInvalidSourceOnResume(deleteVideo: true)
    }

    @MainActor
    func testPauseResumeWithChangedOriginalImageUsesCopy() async throws {
        try await assertInvalidSourceOnResume(deleteVideo: false)
    }

    @MainActor
    private func assertInvalidSourceOnResume(deleteVideo: Bool) async throws {
        for backend in Backend.allCases {
            try await withHarness(backend, action: .hold) { h in
                XCTAssertTrue(h.send("Analyze the attached files."))
                try await h.waitForFirstPass()
                await h.controller.pauseAndWait(using: h.runtime)
                let record = try XCTUnwrap(h.thread.runRecords.first)
                XCTAssertEqual(record.status, .pausedByUser)
                XCTAssertNotNil(record.runtimeState?.attachmentSnapshotStorage)
                if deleteVideo {
                    try FileManager.default.removeItem(at: h.video)
                } else {
                    try Self.png(color: .blue).write(to: h.image, options: .atomic)
                }
                h.script.finishOnResume()
                _ = await h.controller.resumeInterruptedRun(in: h.thread, runtime: h.runtime, availableModels: [h.model])
                try await h.waitForCompletion()
                XCTAssertEqual(h.script.passes.count, 2)
                XCTAssertEqual(record.status, .completed)
                XCTAssertNil(record.lastError)
            }
        }
    }

    @MainActor
    func testResumeKeepsOriginalAttachmentsWhenPrePauseSteeringRepeatsThePrompt() async throws {
        for backend in Backend.allCases {
            try await withHarness(backend, action: .hold) { h in
                let prompt = "Analyze the attached files."
                XCTAssertTrue(h.send(prompt))
                try await h.waitForFirstPass()
                let duplicate = StoredMessage(role: "user", content: prompt,
                    timestamp: Date(),
                    imagePaths: [h.root.appendingPathComponent("unrelated-missing.png").path])
                duplicate.thread = h.thread
                h.thread.messages.append(duplicate)
                try h.persistence.save()
                await h.controller.pauseAndWait(using: h.runtime)
                let record = try XCTUnwrap(h.thread.runRecords.first)
                let frozen = try XCTUnwrap(record.runtimeState?.attachmentSnapshotStorage)
                try FileManager.default.removeItem(at: h.document)
                h.script.finishOnResume()
                let started = await h.controller.resumeInterruptedRun(in: h.thread, runtime: h.runtime, availableModels: [h.model])
                XCTAssertTrue(started)
                try await h.waitForCompletion()
                XCTAssertEqual(h.script.passes.count, 2)
                try self.assertMedia(try XCTUnwrap(h.script.passes.last), harness: h, prompt: prompt)
                XCTAssertEqual(record.status, .completed)
                XCTAssertEqual(record.runtimeState?.attachmentSnapshotStorage, frozen)
                XCTAssertEqual(h.thread.messages.filter(\.isUser).count, 2)
            }
        }
    }

    @MainActor
    func testNewMessageAfterPauseRetiresResumeWithoutReusingFrozenAttachments() async throws {
        for backend in Backend.allCases {
            try await withHarness(backend, action: .hold) { h in
                let prompt = "Analyze the attached files."
                XCTAssertTrue(h.send(prompt))
                try await h.waitForFirstPass()
                await h.controller.pauseAndWait(using: h.runtime)
                let record = try XCTUnwrap(h.thread.runRecords.first)
                let frozen = try XCTUnwrap(record.runtimeState?.attachmentSnapshotStorage)
                let duplicate = StoredMessage(role: "user", content: prompt,
                    timestamp: Date().addingTimeInterval(1),
                    imagePaths: [h.root.appendingPathComponent("unrelated-missing.png").path])
                duplicate.thread = h.thread; h.thread.messages.append(duplicate)
                try h.persistence.save()
                h.script.finishOnResume()
                XCTAssertNil(h.controller.resumableRun(for: h.thread))
                let started = await h.controller.resumeInterruptedRun(in: h.thread, runtime: h.runtime, availableModels: [h.model])
                XCTAssertFalse(started)
                try await h.waitForCompletion()
                XCTAssertEqual(h.script.passes.count, 1, "A new message cannot Resume the superseded task or its attachments")
                XCTAssertEqual(record.status, .pausedByUser)
                XCTAssertEqual(record.runtimeState?.attachmentSnapshotStorage, frozen)
                XCTAssertEqual(h.thread.messages.filter(\.isUser).count, 2)
            }
        }
    }

    @MainActor
    func testResumeRejectsMissingOriginalMessageEvenWhenAnotherPromptMatches() async throws {
        for backend in Backend.allCases {
            try await withHarness(backend, action: .hold) { h in
                let prompt = "Analyze the attached files."
                XCTAssertTrue(h.send(prompt))
                try await h.waitForFirstPass()
                await h.controller.pauseAndWait(using: h.runtime)
                let original = try XCTUnwrap(h.thread.messages.first { $0.isUser })
                let duplicate = StoredMessage(role: "user", content: prompt,
                    timestamp: Date().addingTimeInterval(1))
                duplicate.thread = h.thread
                h.thread.messages.append(duplicate)
                h.thread.messages.removeAll { $0 === original }
                h.persistence.delete(original)
                try h.persistence.save()
                h.script.finishOnResume()
                let resumed = await h.controller.resumeInterruptedRun(in: h.thread, runtime: h.runtime, availableModels: [h.model])
                XCTAssertFalse(resumed)
                try await h.waitForCompletion()
                XCTAssertEqual(h.script.passes.count, 1)
                let record = try XCTUnwrap(h.thread.runRecords.first)
                XCTAssertNotEqual(record.status, .completed)
                XCTAssertTrue(record.lastError?.contains("The original attached message is unavailable") == true,
                    record.lastError ?? "Missing Resume refusal")
                XCTAssertFalse(record.lastError?.contains("OUTCOME_UNKNOWN") == true)
                let verification = SwiftData.ModelContext(h.container)
                let saved = try XCTUnwrap(verification.fetch(FetchDescriptor<AgentRunRecord>())
                    .first { $0.id == record.id })
                XCTAssertEqual(saved.lastError, record.lastError)
                XCTAssertEqual(saved.status, record.status)
                XCTAssertEqual(saved.runtimeStateData, record.runtimeStateData)
            }
        }
    }

    @MainActor
    func testTextOnlyAgentRejectsVisualAttachmentsBeforeInference() async throws {
        for backend in Backend.allCases {
            for videoOnly in [false, true] {
                try await withHarness(backend, supportsMedia: false) { h in
                    _ = h.controller.send(prompt: "Analyze the attached file.",
                        images: videoOnly ? [] : [h.image], videos: videoOnly ? [h.video] : [], docs: [],
                        thread: h.thread, runtime: h.runtime)
                    try await h.waitForCompletion()
                    XCTAssertTrue(h.script.passes.isEmpty)
                    XCTAssertFalse(h.thread.runRecords.contains { $0.status == .completed })
                }
            }
        }
    }

    @MainActor
    func testCouncilStillRejectsAttachmentsBeforeCreatingOrRunningATask() async throws {
        for backend in Backend.allCases {
            try await withHarness(backend) { h in
                h.thread.councilEnabled = true
                XCTAssertFalse(h.send("Analyze the attached files."))
                XCTAssertTrue(h.script.passes.isEmpty)
                XCTAssertTrue(h.thread.messages.isEmpty)
                XCTAssertTrue(h.thread.runRecords.isEmpty)
            }
        }
    }

    @MainActor
    private func assertMedia(_ pass: [CapturedMessage], harness h: Harness, prompt: String) throws {
        let attached = pass.filter { !$0.imagePaths.isEmpty || !$0.videoPaths.isEmpty || !$0.frameData.isEmpty }
        XCTAssertEqual(attached.count, 1)
        let message = try XCTUnwrap(attached.first)
        XCTAssertEqual(message.role, "user")
        XCTAssertTrue(message.text.hasPrefix(prompt))
        XCTAssertTrue(message.text.contains("Frozen attachment fact."))
        if h.backend == .mlx {
            let snapshot = try XCTUnwrap(h.thread.runRecords.first?.runtimeState?.attachmentSnapshotStorage)
            XCTAssertEqual(message.imagePaths, snapshot.imageURLs.map(\.path))
            XCTAssertEqual(message.videoPaths, snapshot.videoURLs.map(\.path))
        } else {
            // GGUF receives immutable encoded media: the original PNG first,
            // followed by the bounded sampled video frames. No image path is
            // deferred until the backend's later asynchronous preparation.
            XCTAssertTrue(message.imagePaths.isEmpty)
            XCTAssertTrue(message.videoPaths.isEmpty)
            let imageData = try XCTUnwrap(message.frameData.first)
            XCTAssertEqual(imageData, try Data(contentsOf: h.image))
            let videoFrames = message.frameData.dropFirst()
            XCTAssertFalse(videoFrames.isEmpty)
            XCTAssertLessThanOrEqual(videoFrames.count, GGUFVideoFrameExtractor.maximumFramesPerMessage)
            XCTAssertTrue(videoFrames.allSatisfy { CIImage(data: $0) != nil })
        }
    }

    @MainActor
    private func withHarness(_ backend: Backend, supportsMedia: Bool = true,
                             action: Action = .finish, freezeDocument: Bool = false,
                             body: (Harness) async throws -> Void) async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("LLMini-AgentAttachments-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root.appendingPathComponent("workspace"), withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(at: root.appendingPathComponent("attachments"), withIntermediateDirectories: true)
        try Data("Workspace note.\n".utf8).write(to: root.appendingPathComponent("workspace/note.txt"))
        try Data("Frozen attachment fact.\n".utf8).write(to: root.appendingPathComponent("attachments/document.txt"))
        try Self.png(color: .red).write(to: root.appendingPathComponent("attachments/image.png"))
        try await Self.writeVideo(to: root.appendingPathComponent("attachments/video.mov"))
        let harness = try Harness(root: root, backend: backend, supportsMedia: supportsMedia,
                                  action: action, freezeDocument: freezeDocument)
        do {
            try await body(harness)
        } catch {
            await harness.controller.pauseAndWait(using: harness.runtime)
            await harness.engine.unload()
            throw error
        }
        await harness.controller.pauseAndWait(using: harness.runtime)
        await harness.engine.unload()
    }

    private static func png(color: CIColor) throws -> Data {
        let image = CIImage(color: color).cropped(to: CGRect(x: 0, y: 0, width: 64, height: 64))
        guard let data = CIContext().pngRepresentation(of: image, format: .RGBA8,
            colorSpace: CGColorSpaceCreateDeviceRGB()) else { throw HarnessError.fixture }
        return data
    }

    private static func writeVideo(to url: URL) async throws {
        let writer = try AVAssetWriter(outputURL: url, fileType: .mov)
        let input = AVAssetWriterInput(mediaType: .video, outputSettings: [
            AVVideoCodecKey: AVVideoCodecType.jpeg, AVVideoWidthKey: 64, AVVideoHeightKey: 64,
        ])
        let adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: input,
            sourcePixelBufferAttributes: [
                kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
                kCVPixelBufferWidthKey as String: 64, kCVPixelBufferHeightKey as String: 64,
            ])
        guard writer.canAdd(input) else { throw HarnessError.fixture }
        writer.add(input)
        guard writer.startWriting() else { throw writer.error ?? HarnessError.fixture }
        writer.startSession(atSourceTime: .zero)
        for index in 0..<2 {
            var buffer: CVPixelBuffer?
            guard CVPixelBufferCreate(kCFAllocatorDefault, 64, 64, kCVPixelFormatType_32BGRA,
                nil, &buffer) == kCVReturnSuccess, let buffer else { throw HarnessError.fixture }
            CVPixelBufferLockBaseAddress(buffer, [])
            if let bytes = CVPixelBufferGetBaseAddress(buffer) {
                memset(bytes, index == 0 ? 0x22 : 0xCC, CVPixelBufferGetDataSize(buffer))
            }
            CVPixelBufferUnlockBaseAddress(buffer, [])
            guard adaptor.append(buffer, withPresentationTime: CMTime(value: Int64(index), timescale: 1)) else {
                throw writer.error ?? HarnessError.fixture
            }
        }
        writer.endSession(atSourceTime: CMTime(value: 2, timescale: 1))
        input.markAsFinished()
        await writer.finishWriting()
        guard writer.status == .completed else { throw writer.error ?? HarnessError.fixture }
    }
}
