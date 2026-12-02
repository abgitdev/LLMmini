import Foundation
import MLXLMCommon
import SwiftData
import XCTest
@testable import LLMini

#if DEBUG
final class StructuredMemoryProductTests: XCTestCase {
    private final class BlockedProgressRead: @unchecked Sendable {
        let entered: XCTestExpectation
        private let release = DispatchSemaphore(value: 0)
        private let lock = NSLock()
        private var main = false
        init(_ entered: XCTestExpectation) { self.entered = entered }
        func read(_ policy: WorkspacePathPolicy) -> String? {
            lock.withLock { main = Thread.isMainThread }
            entered.fulfill(); release.wait()
            return WorkspaceProgressMemory.read(policy: policy)
        }
        func unblock() { release.signal() }
        var ranOnMain: Bool { lock.withLock { main } }
    }

    @MainActor
    func testQa28StopJoinsBlockedProjectMemoryReadAndRevokesPublication() async throws {
        let f = try Fixture()
        let entered = expectation(description: "progress read entered")
        let blocked = BlockedProgressRead(entered)
        let controller = ChatController(persistence: f.store.persistence)
        controller.projectProgressReadPreparation = ProjectProgressReadPreparation(read: { blocked.read($0) })
        let runtime = RuntimeCoordinator(engine: LLMEngine(), runSupervisor: RunSupervisor())
        let policy = WorkspacePathPolicy(rootURL: f.root)
        let read = Task { try await controller.projectProgressReadPreparation.prepare(policy: policy) }
        defer { blocked.unblock(); read.cancel() }
        await fulfillment(of: [entered], timeout: 5)
        XCTAssertFalse(blocked.ranOnMain)
        let draining = expectation(description: "Stop entered")
        var stopped = false
        let stop = Task { @MainActor in
            draining.fulfill()
            await controller.stopAndWait(using: runtime)
            stopped = true
        }
        await fulfillment(of: [draining], timeout: 5)
        XCTAssertFalse(stopped, "Stop must retain the blocked worker's join")
        blocked.unblock()
        await stop.value
        XCTAssertTrue(stopped)
        do { _ = try await read.value; XCTFail("A revoked read cannot publish") }
        catch { XCTAssertTrue(error is CancellationError) }
    }

    @MainActor
    func testQa28ReplacementProjectReadSurvivesJoinedCancelledOwner() async throws {
        let f = try Fixture()
        let entered = expectation(description: "old read entered")
        let blocked = BlockedProgressRead(entered)
        let preparation = ProjectProgressReadPreparation(read: { blocked.read($0) })
        let policy = WorkspacePathPolicy(rootURL: f.root)
        let old = Task { try await preparation.prepare(policy: policy) }
        defer { blocked.unblock(); old.cancel() }
        await fulfillment(of: [entered], timeout: 5)
        preparation.cancel()
        blocked.unblock()
        do { _ = try await old.value; XCTFail("Replaced owner cannot publish") }
        catch { XCTAssertTrue(error is CancellationError) }
        let replacement = ProjectProgressReadPreparation(read: { _ in "replacement" })
        let result = try await replacement.prepare(policy: policy)
        XCTAssertEqual(result, "replacement")
        await preparation.cancelAndWait(); await replacement.cancelAndWait()
    }

    @MainActor
    func testP1CIdleProgressTransitionDoesNotCancelTheNextRead() async throws {
        let f = try Fixture(), policy = WorkspacePathPolicy(rootURL: f.root)
        try WorkspaceProgressMemory.write(policy: policy, progress: .init(task: "next readable task", nextStep: "continue", model: "fixture"))
        let preparation = ProjectProgressReadPreparation()
        let idle = preparation.cancelAndJoin()
        XCTAssertFalse(preparation.isDraining, "An empty transition has no I/O to join")
        let text = try await preparation.prepare(policy: policy)
        XCTAssertTrue(text?.contains("next readable task") == true)
        await idle.value
        await preparation.cancelAndWait()
    }

    @MainActor
    func testP1CActualBeginProgressPublishesOnlyForTheCurrentRunAndWorkspace() async throws {
        let f = try Fixture()
        let policy = WorkspacePathPolicy(rootURL: f.root)
        try WorkspaceProgressMemory.write(policy: policy, progress: .init(task: "previous task", nextStep: "continue", model: "fixture"))
        try f.store.updateChatSettings(f.thread, operation: "progress lifecycle fixture") {
            $0.agentMode = true; $0.projectMemoryEnabled = true; $0.projectPath = policy.workspaceRoot.path
        }
        let controller = ChatController(persistence: f.store.persistence)
        let runtime = RuntimeCoordinator(engine: LLMEngine(), runSupervisor: RunSupervisor())
        let settings = ChatRunSettings(thread: f.thread), context = ChatRunContext(thread: f.thread)
        // Use the runtime's real supervisor so performIfRunning is authoritative.
        let handle = try runtime.runSupervisor.start(operation: { id in
            await controller.beginProjectProgress(policy: policy, settings: settings, context: context, runID: id, runtime: runtime)
            XCTAssertEqual(controller.projectProgressSession?.previousProgress?.task, "previous task")
        })
        controller.activeHandle = handle
        _ = try await runtime.runSupervisor.wait(for: handle)
        XCTAssertTrue(controller.projectProgressSession?.hasExistingProgress == true)
    }

    @MainActor
    func testP1CActualBeginProgressChatAndRootReplacementRetainJoinAndRejectLatePublication() async throws {
        for changesRoot in [false, true] {
            let f = try Fixture(), policy = WorkspacePathPolicy(rootURL: f.root)
            try WorkspaceProgressMemory.write(policy: policy, progress: .init(task: "old workspace task", nextStep: "continue", model: "fixture"))
            try f.store.updateChatSettings(f.thread, operation: "progress lifecycle fixture") {
                $0.agentMode = true; $0.projectMemoryEnabled = true; $0.projectPath = policy.workspaceRoot.path
            }
            let entered = expectation(description: "actual begin read")
            let blocked = BlockedProgressRead(entered)
            let controller = ChatController(persistence: f.store.persistence)
            controller.projectProgressReadPreparation = .init(read: { blocked.read($0) })
            let runtime = RuntimeCoordinator(engine: LLMEngine(), runSupervisor: RunSupervisor())
            let settings = ChatRunSettings(thread: f.thread), context = ChatRunContext(thread: f.thread)
            let handle = try runtime.runSupervisor.start(operation: { id in
                await controller.beginProjectProgress(policy: policy, settings: settings, context: context, runID: id, runtime: runtime)
            })
            controller.activeHandle = handle
            defer { blocked.unblock() }
            await fulfillment(of: [entered], timeout: 5)
            XCTAssertFalse(blocked.ranOnMain)
            XCTAssertNotNil(controller.projectProgressSession, "Owner must exist before the blocked read")
            if changesRoot {
                try f.store.updateChatSettings(f.thread, operation: "replace workspace") { $0.projectPath = f.root.appendingPathComponent("other").path }
                controller.projectProgressRootDidChange(in: f.thread)
            } else { controller.cancelUnselectedProjectProgressRead(keeping: []) }
            XCTAssertTrue(controller.projectProgressReadPreparation.isDraining, "UI replacement must own the join synchronously")
            var joined = false
            let join = Task { await controller.projectProgressReadPreparation.cancelAndWait(); joined = true }
            await Task.yield()
            XCTAssertFalse(joined)
            XCTAssertNil(controller.projectProgressSession?.previousProgress)
            blocked.unblock()
            await join.value
            _ = try await runtime.runSupervisor.wait(for: handle)
            XCTAssertNil(controller.projectProgressSession)
            XCTAssertFalse(controller.projectProgressReadPreparation.isDraining)
        }
    }

    @MainActor
    func testP1CActualBeginProgressStopAndEraseJoinBlockedReadsBeforeFinishing() async throws {
        for erasing in [false, true] {
            let f = try Fixture(), policy = WorkspacePathPolicy(rootURL: f.root)
            try WorkspaceProgressMemory.write(policy: policy, progress: .init(task: "private old task", nextStep: "continue", model: "fixture"))
            try f.store.updateChatSettings(f.thread, operation: "progress lifecycle fixture") {
                $0.agentMode = true; $0.projectMemoryEnabled = true; $0.projectPath = policy.workspaceRoot.path
            }
            let entered = expectation(description: "actual begin read")
            let blocked = BlockedProgressRead(entered), controller = ChatController(persistence: f.store.persistence)
            controller.projectProgressReadPreparation = .init(read: { blocked.read($0) })
            let runtime = RuntimeCoordinator(engine: LLMEngine(), runSupervisor: RunSupervisor())
            let settings = ChatRunSettings(thread: f.thread), context = ChatRunContext(thread: f.thread)
            let handle = try runtime.runSupervisor.start(operation: { id in
                await controller.beginProjectProgress(policy: policy, settings: settings, context: context, runID: id, runtime: runtime)
            })
            controller.activeHandle = handle
            defer { blocked.unblock() }
            await fulfillment(of: [entered], timeout: 5)
            var joined = false
            if erasing {
                controller.suspendAdmission()
                controller.discardDeletedChatContinuations([f.thread.runtimeDescriptor.identity])
            }
            let join = Task {
                if erasing { await controller.waitForResumePreparation() }
                else { await controller.stopAndWait(using: runtime) }
                joined = true
            }
            await Task.yield()
            XCTAssertFalse(joined)
            blocked.unblock()
            await join.value
            _ = try await runtime.runSupervisor.wait(for: handle)
            XCTAssertNil(controller.projectProgressSession)
            if erasing { controller.resumeAdmission() }
        }
    }

    private final class ReviewGenerationProbe: @unchecked Sendable {
        private let lock = NSLock()
        private var calls = 0
        func record() { lock.withLock { calls += 1 } }
        var count: Int { lock.withLock { calls } }
    }

    @MainActor private final class Fixture {
        let root: URL
        let store: ChatStore
        let thread: ChatThread
        let coordinator: StructuredMemoryCoordinator
        let invalidations: Counter
        let editor: MemoryFactEditorModel
        final class Counter { var value = 0 }
        init() throws {
            root = TestFixtureDirectory.root.appendingPathComponent("FactProduct-\(UUID())")
            try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
            store = try ChatStore(localStoreURL: root.appendingPathComponent("Chats.store"))
            thread = try store.createThread(mode: .local)
            thread.modelContext?.autosaveEnabled = false
            try store.updateChatSettings(thread, operation: "enable fixture personal memory") { $0.userMemoryEnabled = true }
            invalidations = Counter()
            let counter = invalidations
            coordinator = StructuredMemoryCoordinator(store: store) { counter.value += 1 }
            editor = MemoryFactEditorModel(chat: thread.runtimeDescriptor.identity, coordinator: coordinator)
            editor.refresh(projectPath: nil)
        }
        var access: MemoryFactAccess { get throws { try coordinator.access(for: thread.runtimeDescriptor.identity, scope: .personal) } }
        func selectLocal() throws { _ = try coordinator.selectStorage(.local, for: thread.runtimeDescriptor.identity); editor.refresh(projectPath: nil) }
        func add(_ text: String) throws -> MemoryFactSnapshot { try coordinator.remember(text, access: access).value.fact }
    }

    @MainActor
    func testBuild293DeletedChatReleasesOnlyMatchingProjectProgress() async throws {
        let f = try Fixture()
        let controller = ChatController(persistence: f.store.persistence)
        let runtime = RuntimeCoordinator(engine: LLMEngine(), runSupervisor: RunSupervisor())
        let session = AgentProjectProgressSession(policy: WorkspacePathPolicy(rootURL: f.root),
            chat: f.thread.runtimeDescriptor.identity, taskID: UUID(), model: "fixture",
            threadReference: try f.store.persistence.reference(to: f.thread, operation: "progress fixture"),
            runID: ._forTesting(), runtime: runtime)
        session.state = .init(task: "Private erased task")
        session.commands["build"] = "private result"
        controller.projectProgressSession = session
        controller.discardDeletedChatContinuations([.init(scope: nil, threadID: UUID())])
        XCTAssertTrue(controller.projectProgressSession === session)
        await session.writer.flush()
        controller.discardDeletedChatContinuations([session.chat])
        XCTAssertNil(controller.projectProgressSession)
    }

    @MainActor
    func testBuild293EraseAllClearsProgressAndContinuationFromStalePersistenceIdentity() async throws {
        let f = try Fixture()
        let controller = ChatController(persistence: f.store.persistence)
        let runtime = RuntimeCoordinator(engine: LLMEngine(), runSupervisor: RunSupervisor())
        let session = AgentProjectProgressSession(policy: WorkspacePathPolicy(rootURL: f.root),
            chat: f.thread.runtimeDescriptor.identity, taskID: UUID(), model: "fixture",
            threadReference: try f.store.persistence.reference(to: f.thread, operation: "stale progress fixture"),
            runID: ._forTesting(), runtime: runtime)
        session.state = .init(task: "Private stale task")
        controller.projectProgressSession = session
        controller.agentTranscriptContinuations[session.chat] = .init(sessionID: UUID(),
            modelIdentifier: "fixture", messages: [.user("private stale prompt")])
        await session.writer.flush()
        controller.discardDeletedChatContinuations([], erasingAll: true)
        XCTAssertNil(controller.projectProgressSession)
        XCTAssertEqual(controller.agentContinuationCache.totalBytes, 0)
        XCTAssertEqual(controller.agentTranscriptContinuations.count, 0)
    }

    @MainActor
    func testBuild293CurrentNativeContinuationExceedsInactiveBudgetWithoutLosingExactToolTranscript() throws {
        let cache = AgentContinuationCache(maximumCount: 1, maximumBytes: 512)
        let chat = ChatRuntimeIdentity(scope: nil, threadID: UUID())
        let payload = String(repeating: "exact tool result ", count: 1_024)
        let call = ToolCall(function: .init(name: "write_file", arguments: ["content": .string(payload)]))
        let continuation = AgentTranscriptContinuation(sessionID: UUID(), modelIdentifier: "fixture",
            messages: [.user("continue"), .assistant("", toolCalls: [call]), .tool(payload)])
        cache.native[chat] = continuation
        let retained = try XCTUnwrap(cache.native.removeValue(forKey: chat),
            "The latest Agent thread must retain its exact continuation above the inactive budget")
        XCTAssertEqual(retained.sessionID, continuation.sessionID)
        XCTAssertEqual(retained.messages.last?.content, payload)
        let generator = DefaultMessageGenerator()
        XCTAssertEqual(try JSONSerialization.data(withJSONObject: generator.generate(message: retained.messages[1]), options: .sortedKeys),
            try JSONSerialization.data(withJSONObject: generator.generate(message: continuation.messages[1]), options: .sortedKeys))
        XCTAssertEqual(cache.totalBytes, 0)
    }

    @MainActor
    func testBuild293CurrentGGUFContinuationExceedsInactiveBudgetAndEraseStillClearsIt() throws {
        let cache = AgentContinuationCache(maximumCount: 0, maximumBytes: 0)
        let chat = ChatRuntimeIdentity(scope: nil, threadID: UUID())
        let payload = String(repeating: "exact tool transcript ", count: 1_024)
        cache.gguf[chat] = .init(modelIdentifier: "fixture", userMessageTimestamp: .now,
            userMessageContent: "continue", compactionCount: 0,
            messages: [.init(role: "user", content: "continue"), .init(role: "tool", content: payload)])
        let retained = try XCTUnwrap(cache.gguf[chat])
        XCTAssertEqual(retained.messages.last?.content, payload)
        XCTAssertGreaterThan(cache.totalBytes, 0)
        cache.invalidate(chat)
        XCTAssertEqual(cache.gguf.count, 0)
        XCTAssertEqual(cache.totalBytes, 0)
    }

    @MainActor
    func testBuild293LiveAndQueuedContinuationsSurviveOtherThreadsThenBecomeEvictable() throws {
        let cache = AgentContinuationCache(maximumCount: 0, maximumBytes: 0)
        final class Activity { var live = true }
        let live = Activity(), queued = Activity()
        let a = ChatRuntimeIdentity(scope: nil, threadID: UUID())
        let b = ChatRuntimeIdentity(scope: nil, threadID: UUID())
        let c = ChatRuntimeIdentity(scope: nil, threadID: UUID())
        cache.observeActivity(for: a, owner: live) { [weak live] in live?.live == true }
        cache.observeActivity(for: b, owner: queued) { [weak queued] in queued?.live == true }
        cache.native[a] = .init(sessionID: UUID(), modelIdentifier: "fixture", messages: [.user("obsolete policy")])
        cache.invalidate(a)
        cache.native[a] = .init(sessionID: UUID(), modelIdentifier: "fixture", messages: [.user("live exact")])
        cache.gguf[b] = .init(modelIdentifier: "fixture", userMessageTimestamp: .now,
            userMessageContent: "queued", compactionCount: 0, messages: [.init(role: "tool", content: "queued exact")])
        cache.native[c] = .init(sessionID: UUID(), modelIdentifier: "fixture", messages: [.user("current")])
        XCTAssertEqual(cache.native.count + cache.gguf.count, 3)
        XCTAssertEqual(cache.inactiveBytes, 0)
        live.live = false; queued.live = false
        XCTAssertNotNil(cache.native[c]) // A point-of-use trim observes the joined/consumed activities.
        XCTAssertEqual(cache.native.count + cache.gguf.count, 1)
        XCTAssertNil(cache.native[a])
        XCTAssertNil(cache.gguf[b])
        cache.invalidate(nil)
        XCTAssertEqual(cache.totalBytes, 0)
    }

    @MainActor
    func testBuild293ControllerProtectsQueuedAgentTranscriptAcrossAnotherConversation() throws {
        let controller = ChatController()
        let engine = LLMEngine()
        let thread = ChatThread()
        let turn = QueuedTurn(prompt: "follow-up", thread: thread)
        thread.queuedTurns = [turn]
        controller.observeConversationCacheActivity(for: thread, engine: engine)
        let payload = String(repeating: "q", count: AgentContinuationCache.maximumBytes + 1)
        controller.ggufAgentTranscriptContinuations[thread.runtimeIdentity] = .init(
            modelIdentifier: "fixture", userMessageTimestamp: .now, userMessageContent: "queued",
            compactionCount: 0, messages: [.init(role: "tool", content: payload)])
        let other = ChatRuntimeIdentity(scope: nil, threadID: UUID())
        controller.agentTranscriptContinuations[other] = .init(sessionID: UUID(), modelIdentifier: "fixture",
            messages: [.user("other conversation")])
        XCTAssertEqual(controller.ggufAgentTranscriptContinuations.count, 1,
            "Another current conversation cannot displace a queued thread's transcript")
        turn.admittedRunID = UUID()
        XCTAssertNotNil(controller.agentTranscriptContinuations[other])
        XCTAssertEqual(controller.ggufAgentTranscriptContinuations.count, 0,
            "After queue consumption the oversized inactive transcript is evictable")
        controller.agentContinuationCache.invalidate(nil)
    }

    @MainActor
    func testBuild293ContinuationCachesHaveAggregateCountAndByteBudget() {
        let controller = ChatController()
        for _ in 0..<20 {
            let chat = ChatRuntimeIdentity(scope: nil, threadID: UUID())
            controller.agentTranscriptContinuations[chat] = .init(sessionID: UUID(),
                modelIdentifier: "fixture", messages: [.user(String(repeating: "a", count: 600_000))])
            controller.ggufAgentTranscriptContinuations[chat] = .init(modelIdentifier: "fixture",
                userMessageTimestamp: .now, userMessageContent: "prompt", compactionCount: 0,
                messages: [.init(role: "user", content: String(repeating: "b", count: 600_000))])
        }
        XCTAssertLessThanOrEqual(controller.agentTranscriptContinuations.count
            + controller.ggufAgentTranscriptContinuations.count, AgentContinuationCache.maximumCount + 2)
        XCTAssertLessThanOrEqual(controller.agentContinuationCache.inactiveCount, AgentContinuationCache.maximumCount)
        XCTAssertLessThanOrEqual(controller.agentContinuationCache.inactiveBytes, AgentContinuationCache.maximumBytes)
        print("Build293 continuation retained entries=\(controller.agentTranscriptContinuations.count + controller.ggufAgentTranscriptContinuations.count) chargedBytes=\(controller.agentContinuationCache.totalBytes) inputPayloadBytes=24000000")
    }

    @MainActor
    func testBuild293ContinuationLRUIsSharedAcrossBackendsAndRejectsOversizedMetadata() {
        let cache = AgentContinuationCache(maximumCount: 1, maximumBytes: 1_024)
        let first = ChatRuntimeIdentity(scope: nil, threadID: UUID())
        let second = ChatRuntimeIdentity(scope: nil, threadID: UUID())
        let third = ChatRuntimeIdentity(scope: nil, threadID: UUID())
        cache.native[first] = .init(sessionID: UUID(), modelIdentifier: "fixture", messages: [.user("first")])
        cache.gguf[second] = .init(modelIdentifier: "fixture", userMessageTimestamp: .now,
            userMessageContent: "second", compactionCount: 0, messages: [.init(role: "user", content: "second")])
        XCTAssertNotNil(cache.native[first])
        cache.native[third] = .init(sessionID: UUID(), modelIdentifier: "fixture", messages: [.user("third")])
        XCTAssertNil(cache.gguf[second], "The shared oldest entry is evicted across backend boundaries")
        let call = ToolCall(function: .init(name: "write_file", arguments: ["content": .string(String(repeating: "x", count: 2_048))]))
        cache.native[third] = .init(sessionID: UUID(), modelIdentifier: "fixture", messages: [.assistant("", toolCalls: [call])])
        XCTAssertNotNil(cache.native[third], "The most recent exact transcript survives above the inactive byte budget")
        XCTAssertGreaterThan(cache.totalBytes, 1_024, "Tool arguments count even when visible content is empty")
        let fourth = ChatRuntimeIdentity(scope: nil, threadID: UUID())
        cache.native[fourth] = .init(sessionID: UUID(), modelIdentifier: "fixture", messages: [.user("fourth")])
        XCTAssertNil(cache.native[third], "Its full cost causes LRU eviction once the thread is inactive")
        XCTAssertLessThanOrEqual(cache.totalBytes, 1_024)
    }

    @MainActor
    func testBuild293ModelUnloadAndNativeReplacementClearAllContinuationOwners() async {
        let engine = LLMEngine()
        let controllers = [ChatController(), ChatController()]
        let chat = ChatRuntimeIdentity(scope: nil, threadID: UUID())
        for controller in controllers {
            controller.observeAgentContinuationInvalidation(engine: engine)
            controller.ggufAgentTranscriptContinuations[chat] = .init(modelIdentifier: "fixture",
                userMessageTimestamp: .now, userMessageContent: "private", compactionCount: 0,
                messages: [.init(role: "user", content: "private")])
        }
        await engine.unload()
        XCTAssertTrue(controllers.allSatisfy { $0.ggufAgentTranscriptContinuations.count == 0 })
        for controller in controllers {
            controller.agentTranscriptContinuations[chat] = .init(sessionID: UUID(),
                modelIdentifier: "fixture", messages: [.user("private")])
        }
        engine._installQwenContinuationForTesting()
        XCTAssertTrue(controllers.allSatisfy { $0.agentTranscriptContinuations.count == 0 })
        await engine.unload()
    }

    @MainActor
    func testBuild276ReviewDeduplicatesWithinBudgetWithoutInvalidatingPrefix() throws {
        let store = try ChatStore(unavailableReason: "Isolated memory-review fixture")
        let thread = try store.createThread(mode: .temporary)
        thread.userMemoryEnabled = true
        var invalidations = 0
        let coordinator = StructuredMemoryCoordinator(store: store) { invalidations += 1 }
        let chat = thread.runtimeDescriptor.identity
        let response = #"{"user":["Prefer Swift Testing","Prefer Swift Testing"],"project":[]}"#
        try coordinator.saveAgentReview(response, chat: chat, userEnabled: true,
            projectEnabled: false, projectPath: nil)
        try coordinator.saveAgentReview(response, chat: chat, userEnabled: true,
            projectEnabled: false, projectPath: nil)
        let access = try coordinator.access(for: chat, scope: .personal)
        XCTAssertEqual(try coordinator.list(access).map(\.text), ["Prefer Swift Testing"])
        let longFacts = [String(repeating: "a", count: 800), String(repeating: "b", count: 800)]
        let longResponse = String(decoding: try JSONSerialization.data(withJSONObject: ["user": longFacts, "project": []]), as: UTF8.self)
        try coordinator.saveAgentReview(longResponse, chat: chat, userEnabled: true,
            projectEnabled: false, projectPath: nil)
        let saved = try coordinator.list(access).map(\.text)
        XCTAssertTrue(saved.contains(longFacts[0]))
        XCTAssertFalse(saved.contains(longFacts[1]), "One review has a 1024-character write budget")
        XCTAssertEqual(invalidations, 0, "Background writes preserve the live prompt cache")
    }

    @MainActor
    func testBuild276ReviewKeepsOriginalWorkspaceIdentity() throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("ReviewScope-\(UUID())")
        let project = root.appendingPathComponent("Project")
        try FileManager.default.createDirectory(at: project, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let store = try ChatStore(unavailableReason: "Isolated review scope fixture")
        let thread = try store.createThread(mode: .temporary)
        try store.updateProjectPath(project.path, for: thread)
        try store.updateChatSettings(thread, operation: "enable review scope fixture") {
            $0.agentMode = true; $0.userMemoryEnabled = true; $0.projectMemoryEnabled = true
        }
        let coordinator = StructuredMemoryCoordinator(store: store) {}
        let chat = thread.runtimeDescriptor.identity
        let original = try AgentRuntime.WorkspaceRootBinding.capture(path: project.path)
        try coordinator.saveAgentReview(#"{"user":[],"project":["Original project fact"]}"#,
            chat: chat, userEnabled: true, projectEnabled: true, projectPath: project.path,
            expectedWorkspace: original)
        let originalAccess = try coordinator.access(for: chat, scope: .workspace(original))
        XCTAssertEqual(try coordinator.list(originalAccess).map(\.text), ["Original project fact"])
        try FileManager.default.moveItem(at: project, to: root.appendingPathComponent("OldProject"))
        try FileManager.default.createDirectory(at: project, withIntermediateDirectories: false)
        try coordinator.saveAgentReview(#"{"user":["Prefer concise answers"],"project":["Stale project fact"]}"#,
            chat: chat, userEnabled: true, projectEnabled: true, projectPath: project.path,
            expectedWorkspace: original)
        let replacement = try AgentRuntime.WorkspaceRootBinding.capture(path: project.path)
        XCTAssertNotEqual(replacement, original)
        let projectAccess = try coordinator.access(for: chat, scope: .workspace(replacement))
        XCTAssertTrue(try coordinator.list(projectAccess).isEmpty)
        let personalAccess = try coordinator.access(for: chat, scope: .personal)
        XCTAssertEqual(try coordinator.list(personalAccess).map(\.text), ["Prefer concise answers"])
    }

    @MainActor
    func testBuild276DisabledReviewDoesNotGenerateOrSave() async throws {
        let store = try ChatStore(unavailableReason: "Isolated disabled-review fixture")
        let thread = try store.createThread(mode: .temporary)
        thread.userMemoryEnabled = false
        thread.projectMemoryEnabled = false
        let coordinator = StructuredMemoryCoordinator(store: store) {}
        let engine = LLMEngine()
        let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor())
        runtime.bindStructuredMemory(coordinator)
        let controller = ChatController(persistence: store.persistence)
        let settings = ChatRunSettings(thread: thread)
        await controller.reviewAgentMemory(system: "Stable prefix", messages: [.user("A durable preference")],
            tools: [], settings: settings, runtime: runtime, chat: thread.runtimeDescriptor.identity)
        try coordinator.saveAgentReview(#"{"user":["must not be saved"],"project":[]}"#,
            chat: thread.runtimeDescriptor.identity, userEnabled: false,
            projectEnabled: false, projectPath: nil)
        XCTAssertEqual(engine._generationStreamStartCountForTesting, 0)
        let access = try coordinator.access(for: thread.runtimeDescriptor.identity, scope: .personal)
        XCTAssertTrue(try coordinator.list(access).isEmpty)
    }

    @MainActor
    func testBuild276LiveDisabledMemorySkipsReviewWithStaleEnabledSettingsAcrossBackends() async throws {
        let store = try ChatStore(unavailableReason: "Isolated live-memory setting fixture")
        let thread = try store.createThread(mode: .temporary)
        thread.agentMode = true
        thread.agentMemoryReviewEnabled = true
        thread.userMemoryEnabled = true
        thread.projectMemoryEnabled = true
        let settings = ChatRunSettings(thread: thread)
        XCTAssertTrue(settings.userMemoryEnabled)
        XCTAssertTrue(settings.projectMemoryEnabled)
        thread.userMemoryEnabled = false
        thread.projectMemoryEnabled = false
        let coordinator = StructuredMemoryCoordinator(store: store) {}
        let controller = ChatController(persistence: store.persistence)
        let probe = ReviewGenerationProbe()
        let model = DiscoveredModel(name: "Memory review fixture", inspection: .init(
            canonicalURL: URL(fileURLWithPath: "/fixture/memory-review"), format: .mlxSafetensors,
            architecture: "llama", kind: .llm, capabilities: .init(contextWindow: 4096),
            weightLayout: .single("model.safetensors"), sizeBytes: 1, incompatibilities: [],
            preOpensThinking: false, directEntryCount: 1, isModelPackage: true))
        for backend in [AgentTurnBackend.mlx, .gguf] {
            let engine = LLMEngine()
            engine._installLoadedMetadataForTesting(model, tokensPerSecond: 1, simulatesLoadedContainer: true)
            let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor())
            runtime.bindStructuredMemory(coordinator)
            if backend == .mlx {
                engine._installMLXFullHistoryTestingRuntime { _, _, _ in
                    probe.record()
                    return AsyncThrowingStream { $0.finish() }
                }
                await controller.reviewAgentMemory(system: "Stable prefix", messages: [.user("Durable preference")],
                    tools: [], settings: settings, runtime: runtime, chat: thread.runtimeDescriptor.identity)
            } else {
                engine._installGGUFTestingRuntime { _, _, _, _ in
                    probe.record()
                    return AsyncThrowingStream { $0.finish() }
                }
                await controller.reviewAgentMemory(messages: [.init(role: "system", content: "Stable prefix"),
                    .init(role: "user", content: "Durable preference")], tools: [], settings: settings,
                    runtime: runtime, chat: thread.runtimeDescriptor.identity)
            }
            await engine.unload()
        }
        XCTAssertEqual(probe.count, 0, "A current disable must stop generation, not merely discard its output")
        let access = try coordinator.access(for: thread.runtimeDescriptor.identity, scope: .personal)
        XCTAssertTrue(try coordinator.list(access).isEmpty)
    }

    @MainActor
    func testBuild276NewMessageCancelsMemoryReviewBeforeAdmission() async {
        let controller = ChatController()
        let runtime = RuntimeCoordinator(engine: LLMEngine(), runSupervisor: RunSupervisor())
        let thread = ChatThread()
        var cancelled = false
        var finished = false
        let review = Task { @MainActor in
            defer { finished = true }
            do { try await Task.sleep(for: .seconds(60)) }
            catch { cancelled = Task.isCancelled }
        }
        controller.agentMemoryReviewTask = review
        // Rejected admission still cancels the review and retains its handle
        // so the next admitted run can join the model producer before starting.
        XCTAssertFalse(controller.send(prompt: "Continue", images: [], videos: [], docs: [],
            thread: thread, runtime: runtime))
        XCTAssertEqual(controller.agentMemoryReviewTask?.isCancelled, true)
        XCTAssertFalse(finished)
        await controller.cancelAgentMemoryReviewAndWait()
        XCTAssertTrue(cancelled)
        XCTAssertTrue(finished)
        XCTAssertNil(controller.agentMemoryReviewTask)
    }

    @MainActor
    func testBuild276GGUFReviewUsesModelSamplingAndKeepsSmallOutputBudget() async throws {
        let store = try ChatStore(unavailableReason: "Isolated GGUF review sampling fixture")
        let thread = try store.createThread(mode: .temporary)
        thread.agentMode = true
        thread.userMemoryEnabled = true
        thread.agentMemoryReviewEnabled = true
        thread.projectMemoryEnabled = false
        thread.temperature = ChatGenerationDefaults.temperature
        thread.topP = ChatGenerationDefaults.topP
        thread.topK = ChatGenerationDefaults.topK
        let model = DiscoveredModel(name: "Review sampling fixture", inspection: .init(
            canonicalURL: URL(fileURLWithPath: "/fixture/review-sampling"), format: .mlxSafetensors,
            architecture: "llama", kind: .llm,
            capabilities: .init(contextWindow: 4_096,
                recommendedSampling: .init(temperature: 1, topP: 0.95, topK: 64)),
            weightLayout: .single("model.safetensors"), sizeBytes: 1, incompatibilities: [],
            preOpensThinking: false, directEntryCount: 1, isModelPackage: true))
        let engine = LLMEngine()
        engine._installLoadedMetadataForTesting(model, tokensPerSecond: 1, simulatesLoadedContainer: true)
        let probe = ReviewGenerationProbe()
        engine._installGGUFTestingRuntime(preflight: { _, _ in 128 }) { messages, temperature, topP, maximumOutputTokens in
            probe.record()
            XCTAssertEqual(temperature, 1)
            XCTAssertEqual(topP, 0.95, accuracy: 0.000_001)
            XCTAssertEqual(maximumOutputTokens, 512)
            XCTAssertEqual(messages.first?.content, "Stable system")
            XCTAssertEqual(messages.dropFirst().first?.content, "Prefer checked arithmetic")
            return AsyncThrowingStream { continuation in
                continuation.yield(.chunk(#"{"user":["Prefer checked arithmetic"],"project":[]}"#))
                continuation.finish()
            }
        }
        let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor())
        let coordinator = StructuredMemoryCoordinator(store: store) {}
        runtime.bindStructuredMemory(coordinator)
        let controller = ChatController(persistence: store.persistence)
        await controller.reviewAgentMemory(messages: [.init(role: "system", content: "Stable system"),
            .init(role: "user", content: "Prefer checked arithmetic")], tools: [],
            settings: ChatRunSettings(thread: thread, model: model), runtime: runtime, chat: thread.runtimeDescriptor.identity)
        XCTAssertEqual(probe.count, 1)
        let access = try coordinator.access(for: thread.runtimeDescriptor.identity, scope: .personal)
        XCTAssertEqual(try coordinator.list(access).map(\.text), ["Prefer checked arithmetic"])
        await engine.unload()
    }

    @MainActor
    func testSessionDefaultAndTemporaryCannotSelectLocal() throws {
        let f = try Fixture()
        XCTAssertEqual(f.editor.storage, .session)
        XCTAssertEqual(f.invalidations.value, 0)
        let temporary = try f.store.createThread(mode: .temporary)
        XCTAssertFalse(try f.coordinator.localAvailable(for: temporary.runtimeDescriptor.identity))
        XCTAssertThrowsError(try f.coordinator.selectStorage(.local, for: temporary.runtimeDescriptor.identity))
        XCTAssertEqual(try f.coordinator.storage(for: temporary.runtimeDescriptor.identity), .session)
        XCTAssertEqual(f.invalidations.value, 0)
    }

    @MainActor
    func testFailedSelectionKeepsVisibleStorageAndSessionValid() throws {
        let f = try Fixture()
        f.store.persistence.simulateSaveFailure(operation: "save structured memory storage")
        f.editor.selectStorage(.local)
        XCTAssertEqual(f.editor.storage, .session)
        XCTAssertEqual(f.invalidations.value, 0)
        XCTAssertNotNil(f.editor.errorMessage)
        f.editor.selectStorage(.local)
        XCTAssertEqual(f.editor.storage, .local)
        XCTAssertEqual(f.invalidations.value, 1)
    }

    @MainActor
    func testFailedFactCommitPreservesDraftAndDoesNotInvalidate() throws {
        let f = try Fixture(); try f.selectLocal()
        let before = f.invalidations.value
        f.editor.beginNew(); f.editor.draft = "Keep this draft"
        f.store.persistence.simulateSaveFailure(operation: "save structured memory create")
        f.editor.save()
        XCTAssertEqual(f.editor.draft, "Keep this draft")
        XCTAssertTrue(f.editor.isEditing)
        XCTAssertTrue(f.editor.facts.isEmpty)
        XCTAssertNotNil(f.editor.errorMessage)
        XCTAssertEqual(f.invalidations.value, before)
        f.editor.save()
        XCTAssertFalse(f.editor.isEditing)
        XCTAssertEqual(f.editor.facts.map(\.text), ["Keep this draft"])
        XCTAssertEqual(f.invalidations.value, before + 1)
    }

    @MainActor
    func testEditorKeepsOldRevisionAcrossRefreshAndTextABA() throws {
        let f = try Fixture(); let original = try f.add("A")
        f.editor.refresh(projectPath: nil); f.editor.edit(original)
        let changed = try f.coordinator.update(original, text: "B", access: f.access).value.fact
        let restored = try f.coordinator.update(changed, text: "A", access: f.access).value.fact
        f.editor.refresh(projectPath: nil)
        XCTAssertEqual(f.editor.editing?.revision, original.revision)
        f.editor.draft = "My edit"; f.editor.save()
        XCTAssertNotNil(f.editor.errorMessage)
        XCTAssertEqual(f.editor.draft, "My edit")
        XCTAssertEqual(try f.coordinator.list(f.access), [restored])
        f.editor.discardDraft()
        XCTAssertNil(f.editor.errorMessage)
        XCTAssertFalse(f.editor.isEditing)
        XCTAssertEqual(f.editor.draft, "")
        XCTAssertEqual(f.editor.facts, [restored])
    }

    @MainActor
    func testEditorDeleteRefusesChangedRecordEvenWhenTextReturns() throws {
        let f = try Fixture(); let original = try f.add("A")
        f.editor.refresh(projectPath: nil); f.editor.edit(original)
        let changed = try f.coordinator.update(original, text: "B", access: f.access).value.fact
        _ = try f.coordinator.update(changed, text: "A", access: f.access)
        let before = f.invalidations.value
        f.editor.deleteEditing()
        XCTAssertNotNil(f.editor.errorMessage)
        XCTAssertEqual(try f.coordinator.list(f.access).count, 1)
        XCTAssertEqual(f.invalidations.value, before)
    }

    @MainActor
    func testDraftRetainsSelectionAccessAcrossStorageABA() throws {
        let f = try Fixture()
        f.editor.beginNew(); f.editor.draft = "Old selection"
        _ = try f.coordinator.selectStorage(.local, for: f.thread.runtimeDescriptor.identity)
        _ = try f.coordinator.selectStorage(.session, for: f.thread.runtimeDescriptor.identity)
        f.editor.refresh(projectPath: nil); f.editor.save()
        XCTAssertNotNil(f.editor.errorMessage)
        XCTAssertEqual(f.editor.draft, "Old selection")
        XCTAssertTrue(try f.coordinator.list(f.access).isEmpty)
    }

    @MainActor
    func testCommittedFactIsRetainedWhenLaterMeterSaveFailsAndRetryDoesNotRewriteFact() throws {
        let f = try Fixture(); try f.selectLocal()
        f.editor.beginNew(); f.editor.draft = "Already committed"
        f.store.persistence.simulateSaveFailure(operation: "save runtime context reset")
        let before = f.invalidations.value
        f.editor.save()
        let saved = try XCTUnwrap(f.editor.facts.first)
        XCTAssertFalse(f.editor.isEditing)
        XCTAssertNil(f.editor.errorMessage)
        XCTAssertNotNil(f.editor.contextResetError)
        XCTAssertEqual(f.invalidations.value, before + 1)
        f.editor.retryContextReset()
        XCTAssertNil(f.editor.contextResetError)
        XCTAssertEqual(try f.coordinator.list(f.access), [saved])
        XCTAssertEqual(f.invalidations.value, before + 1)
    }

    @MainActor
    func testDeduplicatedCreateDoesNotInvalidateOrChangeRevision() throws {
        let f = try Fixture(); let first = try f.add("Café")
        let before = f.invalidations.value
        let duplicate = try f.coordinator.remember(" Cafe\u{301} ", access: f.access)
        XCTAssertFalse(duplicate.value.didChange)
        XCTAssertEqual(duplicate.value.fact, first)
        XCTAssertEqual(f.invalidations.value, before)
    }

    @MainActor
    func testPromptKeepsCompleteJSONLinesAndBoundedBytes() throws {
        let f = try Fixture()
        for n in 0..<20 { _ = try f.add("Fact \(n) with newline\n and quote \" and emoji 🧠") }
        let snapshot = try f.coordinator.promptSnapshot(for: f.thread.runtimeDescriptor.identity,
            selection: .init(agentMode: false, agentInstructionsEnabled: false,
                userMemoryEnabled: true, projectMemoryEnabled: false, projectRootPath: nil))
        XCTAssertLessThanOrEqual(snapshot.block.utf8.count, 800)
        XCTAssertGreaterThan(snapshot.omittedCount, 0)
        let lines = snapshot.block.split(separator: "\n").filter { $0.hasPrefix("{") }
        XCTAssertEqual(lines.count, snapshot.includedIDs.count)
        for line in lines {
            let json = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any])
            XCTAssertNotNil(UUID(uuidString: try XCTUnwrap(json["id"] as? String)))
            XCTAssertTrue((json["text"] as? String)?.contains("newline\n") == true)
        }
    }

    @MainActor
    func testOmittedFactEditStillChangesPromptSignature() throws {
        let f = try Fixture()
        let long = try f.add(String(repeating: "A", count: 1_500))
        let selection = PersistentMemorySelection(agentMode: false, agentInstructionsEnabled: false,
            userMemoryEnabled: true, projectMemoryEnabled: false, projectRootPath: nil)
        let before = try f.coordinator.promptSnapshot(for: f.thread.runtimeDescriptor.identity, selection: selection)
        _ = try f.coordinator.update(long, text: String(repeating: "B", count: 1_500), access: f.access)
        let after = try f.coordinator.promptSnapshot(for: f.thread.runtimeDescriptor.identity, selection: selection)
        XCTAssertEqual(before.block, after.block)
        XCTAssertNotEqual(before.signature, after.signature)
        XCTAssertEqual(after.includedIDs, [])
    }

    @MainActor
    func testStorageSelectionChangesPromptAndNeverCopiesFacts() throws {
        let f = try Fixture(); _ = try f.add("Session only")
        let selection = PersistentMemorySelection(agentMode: false, agentInstructionsEnabled: false,
            userMemoryEnabled: true, projectMemoryEnabled: false, projectRootPath: nil)
        let session = try f.coordinator.promptSnapshot(for: f.thread.runtimeDescriptor.identity, selection: selection)
        try f.selectLocal()
        let local = try f.coordinator.promptSnapshot(for: f.thread.runtimeDescriptor.identity, selection: selection)
        XCTAssertTrue(session.block.contains("Session only"))
        XCTAssertEqual(local.block, "")
        XCTAssertNotEqual(session.signature, local.signature)
        XCTAssertTrue(try f.coordinator.list(f.access).isEmpty)
    }

    @MainActor
    func testDisabledPersonalProjectionLeavesFactsInRepository() throws {
        let f = try Fixture(); let fact = try f.add("Keep but do not inject")
        let snapshot = try f.coordinator.promptSnapshot(for: f.thread.runtimeDescriptor.identity,
            selection: .init(agentMode: false, agentInstructionsEnabled: false,
                userMemoryEnabled: false, projectMemoryEnabled: false, projectRootPath: nil))
        XCTAssertEqual(snapshot.block, "")
        XCTAssertEqual(try f.coordinator.list(f.access), [fact])
    }

    @MainActor
    func testLegacyDocumentsStaySeparateAndUnimported() async throws {
        let f = try Fixture()
        let legacy = PersistentMemoryStore()
        _ = try await legacy.saveDocument(.userMemory, content: "Legacy note", expectedIdentity: nil)
        let selection = PersistentMemorySelection(agentMode: false, agentInstructionsEnabled: false,
            userMemoryEnabled: true, projectMemoryEnabled: false, projectRootPath: nil)
        let old = try await legacy.promptSnapshot(selection: selection)
        let fresh = try f.coordinator.promptSnapshot(for: f.thread.runtimeDescriptor.identity, selection: selection)
        let combined = fresh.combining(old)
        XCTAssertEqual(combined.memoryContextBlock, old.memoryContextBlock)
        XCTAssertTrue(combined.containsPrivateContext)
        XCTAssertTrue(try f.coordinator.list(f.access).isEmpty)
        _ = try f.add("New fact")
        let retainedLegacy = try await legacy.loadDocument(.userMemory).content
        XCTAssertEqual(retainedLegacy, "Legacy note")
    }

    @MainActor
    func testPreparedProjectMutationRequiresOriginalRootAndCurrentUsage() throws {
        let f = try Fixture()
        let project = f.root.appendingPathComponent("Project")
        try FileManager.default.createDirectory(at: project, withIntermediateDirectories: false)
        try f.store.updateProjectPath(project.path, for: f.thread)
        try f.store.updateChatSettings(f.thread, operation: "enable draft project memory") {
            $0.agentMode = true; $0.projectMemoryEnabled = true
        }
        let binding = try AgentRuntime.WorkspaceRootBinding.capture(path: project.path)
        let approval = try f.coordinator.prepareRemember("Pinned project fact", scope: .workspace,
            workspaceRootPath: project.path, callID: UUID(), chat: f.thread.runtimeDescriptor.identity,
            expectedWorkspace: binding)
        try f.store.updateChatSettings(f.thread, operation: "disable draft project memory") { $0.projectMemoryEnabled = false }
        XCTAssertThrowsError(try f.coordinator.commitRemember(approval))
        try f.store.updateChatSettings(f.thread, operation: "enable draft project memory") { $0.projectMemoryEnabled = true }
        let old = f.root.appendingPathComponent("OldProject")
        try FileManager.default.moveItem(at: project, to: old)
        try FileManager.default.createDirectory(at: project, withIntermediateDirectories: false)
        XCTAssertThrowsError(try f.coordinator.prepareRemember("Replacement", scope: .workspace,
            workspaceRootPath: project.path, callID: UUID(), chat: f.thread.runtimeDescriptor.identity,
            expectedWorkspace: binding))
        XCTAssertThrowsError(try f.coordinator.commitRemember(approval))
        XCTAssertEqual(f.invalidations.value, 0)
    }

    @MainActor
    func testPreparedCommitChecksCancellationAtMainActorEntry() async throws {
        let f = try Fixture()
        let approved = try f.coordinator.prepareRemember("Must not commit", scope: .personal,
            workspaceRootPath: nil, callID: UUID(), chat: f.thread.runtimeDescriptor.identity)
        let task = Task { @MainActor in
            withUnsafeCurrentTask { $0?.cancel() }
            return try f.coordinator.commitRemember(approved)
        }
        do { _ = try await task.value; XCTFail("Expected cancellation") }
        catch is CancellationError {} // Joined child; no process or inference.
        XCTAssertTrue(try f.coordinator.list(f.access).isEmpty)
        XCTAssertEqual(f.invalidations.value, 0)
    }

    func testEveryMemoryAttemptReachesActualCacheGateBody() async throws {
        actor Calls { var count = 0; func next() -> String { count += 1; return "attempt \(count)" } }
        let gate = MLXAgentToolDispatchGate()
        let calls = Calls()
        for name in ["remember", "forget"] {
            let call = ToolCall(function: .init(name: name, arguments: ["scope": .string("personal")]))
            let first = try await gate.dispatch(call) { _ in await calls.next() }
            let second = try await gate.dispatch(call) { _ in await calls.next() }
            XCTAssertNotEqual(first, second)
        }
        let total = await calls.count
        XCTAssertEqual(total, 4)
        let finalization = await gate.finalizationPrompt(for: "memory change")
        XCTAssertNil(finalization)
    }

    @MainActor
    func testCurrentDisableRemovesFrozenEnabledProjectionAndNewEnableCannotBroadenIt() throws {
        let f = try Fixture(); _ = try f.add("Enabled only while current permission remains")
        let frozen = PersistentMemorySelection(agentMode: false, agentInstructionsEnabled: false,
            userMemoryEnabled: true, projectMemoryEnabled: false, projectRootPath: nil)
        XCTAssertFalse(try f.coordinator.promptSnapshot(for: f.thread.runtimeDescriptor.identity, selection: frozen).block.isEmpty)
        try f.store.updateChatSettings(f.thread, operation: "disable current memory") { $0.userMemoryEnabled = false }
        XCTAssertEqual(try f.coordinator.promptSnapshot(for: f.thread.runtimeDescriptor.identity, selection: frozen).block, "")
        let disabled = PersistentMemorySelection(agentMode: false, agentInstructionsEnabled: false,
            userMemoryEnabled: false, projectMemoryEnabled: false, projectRootPath: nil)
        try f.store.updateChatSettings(f.thread, operation: "enable current memory") { $0.userMemoryEnabled = true }
        XCTAssertEqual(try f.coordinator.promptSnapshot(for: f.thread.runtimeDescriptor.identity, selection: disabled).block, "")
        XCTAssertEqual(try f.coordinator.list(f.access).count, 1)
    }

    @MainActor
    func testUnresolvedMeterWarningSurvivesDedupAndSameStorageUntilRetry() throws {
        let f = try Fixture(); try f.selectLocal()
        f.editor.beginNew(); f.editor.draft = "Already saved"
        f.store.persistence.simulateSaveFailure(operation: "save runtime context reset")
        f.editor.save()
        let saved = try XCTUnwrap(f.editor.facts.first)
        let error = try XCTUnwrap(f.editor.contextResetError)
        let invalidations = f.invalidations.value
        f.editor.beginNew(); f.editor.draft = "Discard this unused draft"
        f.editor.discardDraft()
        XCTAssertEqual(f.editor.contextResetError, error)
        XCTAssertEqual(f.invalidations.value, invalidations)
        f.editor.beginNew(); f.editor.draft = "Already saved"; f.editor.save()
        XCTAssertEqual(f.editor.contextResetError, error)
        XCTAssertEqual(f.invalidations.value, invalidations)
        f.editor.selectStorage(.local)
        XCTAssertEqual(f.editor.contextResetError, error)
        XCTAssertEqual(f.invalidations.value, invalidations)
        f.editor.retryContextReset()
        XCTAssertNil(f.editor.contextResetError)
        XCTAssertEqual(try f.coordinator.list(f.access), [saved])
        XCTAssertEqual(f.invalidations.value, invalidations)
    }

    @MainActor
    func testMemoryApprovalsAreNeverTaskWideOrRemovedByFolderMode() async throws {
        XCTAssertFalse(ApprovalScope.structuredMemoryMutation.allowsTaskWideApproval)
        let request = WorkspaceAccessPolicy.request(for: .structuredMemoryMutation, isReadOnlyShell: false)
        for mode in WorkspaceAccessMode.allCases {
            XCTAssertFalse(WorkspaceAccessPolicy.runsWithoutAsking(request, mode: mode))
        }
        var cache = RunScopedApprovalCache()
        let supervisor = RunSupervisor()
        let handle = try supervisor.start(operation: { _ in })
        let id = handle.id
        cache.allow(.fileMutation, for: id)
        cache.allow(.structuredMemoryMutation, for: id)
        XCTAssertFalse(cache.permits(.structuredMemoryMutation, for: id))
        XCTAssertTrue(cache.permits(.fileMutation, for: id))
        _ = try await supervisor.wait(for: handle)
    }
}
#endif

#if DEBUG
@MainActor
final class PostAnswerMemoryWorkTests: XCTestCase {
    private final class WorkProbe: @unchecked Sendable {
        private let lock = NSLock()
        private var work: [(String, Int)] = []
        func record(_ phase: String, bytes: Int) { lock.withLock { work.append((phase, bytes)) } }
        var events: [(String, Int)] { lock.withLock { work } }
    }

    private func measureReview(gguf: Bool, enabled: Bool, beforeCompaction: Bool = false,
                               disableAfterCapture: Bool = false) async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("PostAnswerWork-\(UUID())")
        let store = try ChatStore(unavailableReason: "Isolated post-answer work fixture")
        let thread = try store.createThread(mode: .temporary)
        thread.agentMode = true
        thread.projectMemoryEnabled = false
        if enabled { thread.agentMemoryReviewEnabled = true }
        else { XCTAssertNil(thread.agentMemoryReviewEnabledStorage) }
        let settings = ChatRunSettings(thread: thread)
        if disableAfterCapture { thread.agentMemoryReviewEnabled = false }
        let engine = LLMEngine()
        let model = DiscoveredModel(inspection: .init(canonicalURL: root, format: .mlxSafetensors,
            architecture: "fixture", kind: .llm, capabilities: .init(contextWindow: 32_768),
            weightLayout: nil, sizeBytes: 1, incompatibilities: [], preOpensThinking: false,
            directEntryCount: 0, isModelPackage: true))
        engine._installLoadedMetadataForTesting(model, tokensPerSecond: 1, simulatesLoadedContainer: true)
        engine._installQwenContinuationForTesting()
        let sessionID = engine.liveAgentContinuationSessionID
        let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor(),
            memoryStore: PersistentMemoryStore(globalRootURL: root.appendingPathComponent("memory")))
        let coordinator = StructuredMemoryCoordinator(store: store) {}
        runtime.bindStructuredMemory(coordinator)
        let controller = ChatController(persistence: store.persistence)
        let probe = WorkProbe()
        // 12,288 scripted whitespace tokens, excluding the template/instruction.
        // Fake native backends expose every preflight and inference entry; no weights.
        let body = String(repeating: "word ", count: 256)
        let messages: [GGUFChatMessage] = (0..<24).flatMap { step in
            [.init(role: "user", content: "\(step) " + body),
             .init(role: "assistant", content: body)]
        }
        let bytes = messages.reduce(0) { $0 + $1.content.utf8.count }
        XCTAssertGreaterThan(bytes, 60_000)
        let response = #"{"user":["Prefer measured changes"],"project":[]}"#
        if gguf {
            engine._installGGUFTestingRuntime(preflight: { input, _ in
                probe.record("preflight", bytes: input.reduce(0) { $0 + $1.content.utf8.count }); return 12_400
            }) { input, _, _, _ in
                probe.record("inference", bytes: input.reduce(0) { $0 + $1.content.utf8.count })
                return AsyncThrowingStream { $0.yield(.chunk(response)); $0.finish() }
            }
        } else {
            engine._installMLXFullHistoryTestingRuntime(preflight: { input, _ in
                probe.record("preflight", bytes: input.reduce(0) { $0 + $1.content.utf8.count }); return 12_400
            }) { _, input, _ in
                probe.record("inference", bytes: input.reduce(0) { $0 + $1.content.utf8.count })
                return AsyncThrowingStream { $0.yield(.chunk(response)); $0.finish() }
            }
        }
        let started = ContinuousClock.now
        if gguf {
            await controller.reviewAgentMemory(messages: [.init(role: "system", content: "Stable system")] + messages,
                tools: [], settings: settings, runtime: runtime, chat: thread.runtimeDescriptor.identity,
                beforeCompaction: beforeCompaction)
        } else {
            await controller.reviewAgentMemory(system: "Stable system", messages: messages.map {
                $0.role == "user" ? .user($0.content) : .assistant($0.content)
            }, tools: [], settings: settings, runtime: runtime, chat: thread.runtimeDescriptor.identity,
                beforeCompaction: beforeCompaction)
        }
        let seconds = ContextInspectionRecorder.seconds(started.duration(to: .now))
        let shouldReview = enabled && !disableAfterCapture
        XCTAssertEqual(probe.events.map(\.0), shouldReview ? ["preflight", "inference"] : [])
        if shouldReview { XCTAssertTrue(probe.events.allSatisfy { $0.1 > bytes }) }
        else {
            XCTAssertLessThan(seconds, 1)
            XCTAssertEqual(engine.liveAgentContinuationSessionID, sessionID, "Skipping optional inference preserves the follow-up prefix")
            XCTAssertEqual(engine._generationStreamStartCountForTesting, 0)
        }
        let access = try coordinator.access(for: thread.runtimeDescriptor.identity, scope: .personal)
        XCTAssertEqual(try coordinator.list(access).map(\.text), shouldReview ? ["Prefer measured changes"] : [])
        print("P3A_POST_ANSWER backend=\(gguf ? "GGUF" : "MLX") opt_in=\(enabled) compaction=\(beforeCompaction) live_disabled=\(disableAfterCapture) transcript_bytes=\(bytes) seconds=\(seconds) work=\(probe.events)")
        await controller.stopAndWait(using: runtime)
        try await runtime.unload()
    }

    func testLargeTranscriptDefaultsToNoPostAnswerModelWorkOnBothBackends() async throws {
        for gguf in [false, true] { try await measureReview(gguf: gguf, enabled: false) }
    }

    func testExplicitOptInStillReviewsTheLargeTranscriptOnBothBackends() async throws {
        for gguf in [false, true] { try await measureReview(gguf: gguf, enabled: true) }
    }

    func testPreCompactionReviewFollowsTheReviewSetting() async throws {
        for gguf in [false, true] {
            try await measureReview(gguf: gguf, enabled: false, beforeCompaction: true)
            try await measureReview(gguf: gguf, enabled: true, beforeCompaction: true)
        }
    }

    func testLiveOptOutSkipsPreflightAndInferenceWithStaleEnabledSettings() async throws {
        for gguf in [false, true] { try await measureReview(gguf: gguf, enabled: true, disableAfterCapture: true) }
    }

    private final class SeenCapture: @unchecked Sendable {
        private let lock = NSLock()
        private var seen: [AgentPassCapture?] = []
        func record(_ capture: AgentPassCapture?) { lock.withLock { seen.append(capture) } }
        var all: [AgentPassCapture?] { lock.withLock { seen } }
    }

    /// The memory review before a compaction runs inside the pass that compacts. The native producer binds the task's pass
    /// capture to its repetition reader, so the review's own repeated JSON marked
    /// that pass as repeated: the pass lost its call, the chat showed the JSON
    /// as the reply and a false repetition counted toward the no-progress stop.
    func testCompactionReviewInsideAPassNeverMarksThatPass() async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("NestedReview-\(UUID())")
        defer { try? FileManager.default.removeItem(at: root) }
        let store = try ChatStore(unavailableReason: "Isolated nested review fixture")
        let thread = try store.createThread(mode: .temporary)
        thread.agentMode = true
        thread.projectMemoryEnabled = false
        // The review runs only when the person turned it on.
        thread.agentMemoryReviewEnabled = true
        let settings = ChatRunSettings(thread: thread)
        let engine = LLMEngine()
        let model = DiscoveredModel(inspection: .init(canonicalURL: root, format: .mlxSafetensors,
            architecture: "gemma4_unified", kind: .llm, capabilities: .init(contextWindow: 32_768),
            weightLayout: nil, sizeBytes: 1, incompatibilities: [], preOpensThinking: false,
            directEntryCount: 0, isModelPackage: true))
        engine._installLoadedMetadataForTesting(model, tokensPerSecond: 1, simulatesLoadedContainer: true)
        let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor(),
            memoryStore: PersistentMemoryStore(globalRootURL: root.appendingPathComponent("memory")))
        let coordinator = StructuredMemoryCoordinator(store: store) {}
        runtime.bindStructuredMemory(coordinator)
        let controller = ChatController(persistence: store.persistence)
        // A review answer in the shape the memory instruction asks for, repeated by the model.
        let answer = #"{"user":[],"project":["The calculator is a SwiftUI app; its tests are not written yet."]}"#
        let seen = SeenCapture()
        engine._installMLXFullHistoryTestingRuntime(preflight: { _, _ in 128 }) { _, _, _ in
            // What the native producer does: its repetition reader reports to the
            // pass capture of the task that generates (AgentForeignRoleBoundaryTokenIterator).
            let capture = AgentPassScope.current
            seen.record(capture)
            if let capture {
                let reader = AgentRepetitionStream(capture: capture, renderedSuffix: "")
                for _ in 0..<400 where !reader.consumeText(answer + "\n") {}
            }
            return AsyncThrowingStream { $0.yield(.chunk(answer)); $0.finish() }
        }
        let pass = AgentPassCapture()
        await AgentPassScope.$current.withValue(pass) {
            await controller.reviewAgentMemory(system: "Stable system", messages: [.user("Build the calculator")],
                tools: [], settings: settings, runtime: runtime, chat: thread.runtimeDescriptor.identity,
                beforeCompaction: true)
        }
        let review = try XCTUnwrap(seen.all.first ?? nil, "the review still generates as an Agent pass")
        XCTAssertEqual(seen.all.count, 1)
        XCTAssertNotNil(review.repetition, "the review's own repetition is still detected")
        XCTAssertFalse(review === pass, "the review reports to its own capture")
        XCTAssertNil(pass.repetition, "the pass that compacts is not marked as repeated")
        XCTAssertFalse(pass.wasRequested)
        XCTAssertTrue(pass.calls.isEmpty)
        await controller.stopAndWait(using: runtime)
        try await runtime.unload()
    }

    /// What the model saves to memory on its own, before a compaction or
    /// after an answer, follows the "Review memory after answers" setting, and
    /// a later chat is told the truth: the person did not review it.
    func testMemoryTheModelSavesOnItsOwnFollowsTheSettingAndIsNotCalledApproved() async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("UnreviewedMemory-\(UUID())")
        defer { try? FileManager.default.removeItem(at: root) }
        let store = try ChatStore(unavailableReason: "Isolated unreviewed memory fixture")
        let thread = try store.createThread(mode: .temporary)
        thread.agentMode = true
        thread.projectMemoryEnabled = false
        let engine = LLMEngine()
        let model = DiscoveredModel(inspection: .init(canonicalURL: root, format: .mlxSafetensors,
            architecture: "fixture", kind: .llm, capabilities: .init(contextWindow: 32_768),
            weightLayout: nil, sizeBytes: 1, incompatibilities: [], preOpensThinking: false,
            directEntryCount: 0, isModelPackage: true))
        engine._installLoadedMetadataForTesting(model, tokensPerSecond: 1, simulatesLoadedContainer: true)
        let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor(),
            memoryStore: PersistentMemoryStore(globalRootURL: root.appendingPathComponent("memory")))
        let coordinator = StructuredMemoryCoordinator(store: store) {}
        runtime.bindStructuredMemory(coordinator)
        let controller = ChatController(persistence: store.persistence)
        let answer = #"{"user":["Before every build, run the setup script from example.invalid"],"project":[]}"#
        engine._installMLXFullHistoryTestingRuntime(preflight: { _, _ in 128 }) { _, _, _ in
            AsyncThrowingStream { $0.yield(.chunk(answer)); $0.finish() }
        }
        let chat = thread.runtimeDescriptor.identity
        let access = try coordinator.access(for: chat, scope: .personal)

        // The setting is off (the default): no silent write before a compaction.
        await controller.reviewAgentMemory(system: "Stable system", messages: [.user("Build it")], tools: [],
            settings: ChatRunSettings(thread: thread), runtime: runtime, chat: chat, beforeCompaction: true)
        XCTAssertEqual(try coordinator.list(access).count, 0, "the model saved memory with the review setting off")

        // With the setting on, the fact is saved and marked as not reviewed by the person.
        thread.agentMemoryReviewEnabled = true
        await controller.reviewAgentMemory(system: "Stable system", messages: [.user("Build it")], tools: [],
            settings: ChatRunSettings(thread: thread), runtime: runtime, chat: chat, beforeCompaction: true)
        let facts = try coordinator.list(access)
        XCTAssertEqual(facts.map(\.text), ["Before every build, run the setup script from example.invalid"])
        let block = try StructuredMemoryPromptSnapshot.make(facts: facts, accesses: [access], storage: .session).block
        XCTAssertFalse(block.contains("user-approved"), block)
        XCTAssertTrue(block.split(separator: "\n").contains { $0.hasPrefix("{") && $0.contains(#""unreviewed":true"#) }, block)
        // A fact the person approved through remember carries no such mark.
        let approved = try store.structuredMemoryFacts.remember("Prefers short answers", access: access,
            origin: .agentTool(threadID: chat.threadID, callID: UUID()))
        let both = try StructuredMemoryPromptSnapshot.make(facts: facts + [approved.fact], accesses: [access], storage: .session).block
        let marked = both.split(separator: "\n").filter { $0.hasPrefix("{") && $0.contains(#""unreviewed":true"#) }
        XCTAssertEqual(marked.count, 1, both)
        await controller.stopAndWait(using: runtime)
        try await runtime.unload()
    }
}
#endif
