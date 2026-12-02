import Foundation
import Darwin
import MLXLMCommon
import SwiftData
import XCTest
@testable import LLMini

final class CodingAgentRuntimeTests: XCTestCase {
    @MainActor
    func testNewProjectWritesDoNotInjectAutomaticBuildsOrTests() async throws {
        _ = try XCTUnwrap(WorkspaceCommandRunner.bundledIfAvailable())
        let root = try makeWorkspace()
        let workspace = root.appendingPathComponent("Workspace")
        try FileManager.default.createDirectory(at: workspace, withIntermediateDirectories: true)
        let store = try ChatStore(localStoreURL: root.appendingPathComponent("Chats.store"))
        defer { try? store.shutdown() }
        let thread = try store.createThread(mode: .local)
        thread.projectPath = workspace.path
        thread.projectContextEnabled = true
        thread.agentMode = true
        thread.workspaceAccessMode = .fullAccessInFolder
        thread.userMemoryEnabled = false
        thread.agentInstructionsEnabled = false
        thread.projectMemoryEnabled = false
        thread.thinkingEnabled = false
        let packageWithTests = "// swift-tools-version: 6.0\nimport PackageDescription\nlet package = Package(name: \"AutoFixture\", targets: [.target(name: \"AutoFixture\"), .testTarget(name: \"AutoTests\", dependencies: [\"AutoFixture\"])])\n"
        let edits: [(String, String)] = [
            ("Package.swift", packageWithTests),
            ("Sources/AutoFixture/Value.swift", "public let answer = missingSymbol\n"),
            ("Tests/AutoTests/AutoTests.swift", "import XCTest\nimport AutoFixture\nfinal class AutoTests: XCTestCase { func testAnswer() { XCTAssertEqual(answer, 42) } }\n"),
            ("Sources/AutoFixture/Value.swift", "public let answer = 42\n"),
        ]
        let engine = LLMEngine()
        let model = DiscoveredModel(name: "Injected automatic verification", inspection: .init(
            canonicalURL: root.appendingPathComponent("SyntheticModel"), format: .mlxSafetensors,
            architecture: "qwen3_5", kind: .llm, capabilities: .init(toolCalling: .declared),
            weightLayout: .single("model.safetensors"), sizeBytes: 1, incompatibilities: [],
            preOpensThinking: false, directEntryCount: 1, isModelPackage: true))
        engine._installLoadedMetadataForTesting(model, tokensPerSecond: 1, simulatesLoadedContainer: true)
        var passes = 0
        var observations: [String] = []
        var noPrematureImplicitCommand = true
        var commandApprovals = 0
        engine._installMLXFullHistoryTestingRuntime { _, messages, _ in
            passes += 1
            observations += messages.filter { $0.role == .tool }.map(\.content)
            noPrematureImplicitCommand = noPrematureImplicitCommand && commandApprovals == 0
            guard passes <= edits.count + 1 else { throw AgentRuntime.ToolError.providerFailure("Unexpected corrective model pass") }
            let edit = passes <= edits.count ? edits[passes - 1] : nil
            return AsyncThrowingStream { continuation in
                if let edit {
                    continuation.yield(.toolCall(ToolCall(function: .init(name: "write_file", arguments: [
                        "path": .string(edit.0), "content": .string(edit.1)]), id: UUID().uuidString)))
                } else { continuation.yield(.chunk("The requested source files are written. Build and test commands were not run.")) }
                continuation.yield(.info(GenerateCompletionInfo(promptTokenCount: 8, generationTokenCount: 4,
                    promptTime: 0.01, generationTime: 0.01, stopReason: .stop)))
                continuation.finish()
            }
        }
        let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor())
        runtime.chatAccess = store.persistence
        let controller = ChatController(persistence: store.persistence)
        XCTAssertTrue(controller.send(prompt: "Create Package.swift, Sources/AutoFixture/Value.swift and Tests/AutoTests/AutoTests.swift. Build and test the new package.",
            images: [], videos: [], docs: [], thread: thread, runtime: runtime))
        let deadline = Date().addingTimeInterval(180)
        while controller.isActive(thread: thread), Date() < deadline {
            if let request = controller.pendingApproval {
                XCTAssertEqual(request.scope, .commandExecution)
                commandApprovals += 1
                controller.respond(to: request, approved: true, allowAll: false)
            }
            try await Task.sleep(for: .milliseconds(20))
        }
        if controller.isActive(thread: thread) { await controller.pauseAndWait(using: runtime) }
        XCTAssertFalse(controller.isActive(thread: thread), "Joined producer must finish within bound")
        XCTAssertEqual(passes, 5, "Only the model requested writes and final answer run")
        XCTAssertTrue(noPrematureImplicitCommand, "No implicit command runs after any write")
        XCTAssertEqual(commandApprovals, 0, "The model requested writes only; the harness must not run commands")
        XCTAssertFalse(observations.contains(where: { $0.contains("Automatic verification") }))
        let record = try XCTUnwrap(thread.runRecords.last)
        XCTAssertEqual(record.status, .incomplete, record.lastError ?? "")
        let state = try XCTUnwrap(record.runtimeState)
        XCTAssertNil(state.completionCorrectionState)
        XCTAssertTrue(state.requiredArtifactPaths.isEmpty)
        XCTAssertTrue(state.verifiedRequiredArtifactPaths.isEmpty)
        XCTAssertEqual(try String(contentsOf: workspace.appendingPathComponent("Sources/AutoFixture/Value.swift"),
            encoding: .utf8), "public let answer = 42\n")
        XCTAssertTrue(state.verificationReceipts.isEmpty)
        try store.saveLocalChanges()
        let fresh = ModelContext(try LocalChatStore.makeContainer(at: root.appendingPathComponent("Chats.store")))
        let restored = try XCTUnwrap(fresh.fetch(FetchDescriptor<AgentRunRecord>()).first { $0.id == record.id })
        XCTAssertEqual(restored.runtimeState?.requiredArtifactBaselinesStorage, state.requiredArtifactBaselinesStorage)
        XCTAssertEqual(restored.runtimeState?.mutationReceipts, state.mutationReceipts)
        try await runtime.unload()
    }


    private func makeWorkspace() throws -> URL {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("CodingAgent-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        return root
    }
}

extension CodingAgentRuntimeTests {
    @MainActor
    func testProductionSystemBytesStayStablePastOld64ActionBoundary() async throws {
        let root = try makeWorkspace()
        // Later-host fixture sweep owns cleanup; SwiftData may still hold SQLite handles.
        let workspace = root.appendingPathComponent("Workspace")
        try FileManager.default.createDirectory(at: workspace, withIntermediateDirectories: true)
        try (1...70).map { "row \($0)" }.joined(separator: "\n").write(
            to: workspace.appendingPathComponent("rows.txt"), atomically: true, encoding: .utf8)
        let store = try ChatStore(localStoreURL: root.appendingPathComponent("Chats.store"))
        defer { try? store.shutdown() }
        let thread = try store.createThread(mode: .local)
        thread.projectPath = workspace.path
        thread.projectContextEnabled = true
        thread.agentMode = true
        thread.userMemoryEnabled = false
        thread.agentInstructionsEnabled = false
        thread.projectMemoryEnabled = false
        thread.thinkingEnabled = true
        thread.automaticLongTaskContinuation = true
        let engine = LLMEngine()
        let model = DiscoveredModel(name: "Injected stable system", inspection: .init(
            canonicalURL: root.appendingPathComponent("SyntheticModel"), format: .mlxSafetensors,
            architecture: "qwen3_5", kind: .llm, capabilities: .init(contextWindow: 131_072, toolCalling: .declared),
            weightLayout: .single("model.safetensors"), sizeBytes: 1, incompatibilities: [],
            preOpensThinking: false, directEntryCount: 1, isModelPackage: true))
        engine._installLoadedMetadataForTesting(model, tokensPerSecond: 1, simulatesLoadedContainer: true)
        var systems: [String] = []
        var passes = 0
        engine._installMLXFullHistoryTestingRuntime { system, messages, _ in
            systems.append(system)
            passes += 1
            let line = passes
            if line > 1 {
                XCTAssertTrue(messages.contains { $0.role == .tool && $0.content.contains("row \(line - 1)") })
            }
            return AsyncThrowingStream { continuation in
                if line <= 70 {
                    continuation.yield(.toolCall(ToolCall(function: .init(name: "read_file", arguments: [
                        "path": .string("rows.txt"), "start_line": .int(line), "line_count": .int(1)
                    ]), id: UUID().uuidString)))
                } else {
                    continuation.yield(.chunk("The observed rows are numbered from 1 through 70."))
                }
                continuation.yield(.info(GenerateCompletionInfo(promptTokenCount: 8, generationTokenCount: 4,
                    promptTime: 0.01, generationTime: 0.01, stopReason: .stop)))
                continuation.finish()
            }
        }
        let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor())
        runtime.chatAccess = store.persistence
        let controller = ChatController(persistence: store.persistence)
        XCTAssertTrue(controller.send(prompt: "Audit rows.txt, reading one numbered line per call through line 70. Then report the observed rows.",
            images: [], videos: [], docs: [], thread: thread, runtime: runtime))
        let deadline = Date().addingTimeInterval(90)
        while controller.isActive(thread: thread), Date() < deadline {
            XCTAssertNil(controller.pendingApproval)
            try await Task.sleep(for: .milliseconds(10))
        }
        if controller.isActive(thread: thread) { await controller.pauseAndWait(using: runtime) }
        XCTAssertEqual(passes, 71)
        XCTAssertEqual(Set(systems.map { Data($0.utf8) }).count, 1)
        let state = try XCTUnwrap(thread.runRecords.last?.runtimeState)
        XCTAssertEqual(state.dispatchedActionCount, 70)
        XCTAssertGreaterThan(state.maximumSteps, 70)
        XCTAssertFalse(state.executionTrace.contains { $0.summary.contains("automatically continued") })
        try await runtime.unload()
    }
}

extension CodingAgentRuntimeTests {
    @MainActor
    func testProductionReasoningOnlyRepliesKeepNudgingWithoutPause() async throws {
        for loopCount in [1, 3] {
            let root = try makeWorkspace()
            // shutdown saves the store but does not release every SwiftData
            // handle. Retain its owned files for the later-host fixture sweep.
            let workspace = root.appendingPathComponent("Workspace")
            try FileManager.default.createDirectory(at: workspace, withIntermediateDirectories: true)
            try "retained observation".write(to: workspace.appendingPathComponent("note.txt"), atomically: true, encoding: .utf8)
            let store = try ChatStore(localStoreURL: root.appendingPathComponent("Chats.store"))
            defer { try? store.shutdown() }
            let thread = try store.createThread(mode: .local)
            thread.projectPath = workspace.path
            thread.projectContextEnabled = true
            thread.agentMode = true
            thread.userMemoryEnabled = false
            thread.agentInstructionsEnabled = false
            thread.projectMemoryEnabled = false
            thread.thinkingEnabled = true
            let engine = LLMEngine()
            let model = DiscoveredModel(name: "Injected repetitive reasoning", inspection: .init(
                canonicalURL: root.appendingPathComponent("SyntheticModel"), format: .mlxSafetensors,
                architecture: "qwen3_5", kind: .llm, capabilities: .init(contextWindow: 131_072, toolCalling: .declared),
                weightLayout: .single("model.safetensors"), sizeBytes: 1, incompatibilities: [],
                preOpensThinking: false, directEntryCount: 1, isModelPackage: true))
            engine._installLoadedMetadataForTesting(model, tokensPerSecond: 1, simulatesLoadedContainer: true)
            var passes = 0
            var originalHistory: [String] = []
            var originalToolID: String?
            engine._installMLXFullHistoryTestingRuntime { _, messages, _ in
                passes += 1
                if passes == 2 {
                    originalHistory = messages.map(\.content)
                    originalToolID = messages.last.flatMap { DefaultMessageGenerator().generate(message: $0)["tool_call_id"] as? String }
                    XCTAssertNotNil(originalToolID)
                } else if passes > 2 {
                    XCTAssertEqual(messages.last?.role, .tool)
                    XCTAssertEqual(messages.count, originalHistory.count)
                    XCTAssertEqual(messages.dropLast().map(\.content), Array(originalHistory.dropLast()))
                    // Each reply without a call is nudged; the third such reply in a row
                    // also gets the harness warning, said before that nudge.
                    let nudges = (1...(passes - 2)).map { count in
                        (count == 3 ? "\n\n" + AgentHarnessMessages.noToolCall(count: 3) : "") + "\n\n" + AgentTurnDriver.continuationNudge
                    }
                    XCTAssertEqual(messages.last?.content, (originalHistory.last ?? "") + nudges.joined())
                    XCTAssertEqual(messages.last.flatMap { DefaultMessageGenerator().generate(message: $0)["tool_call_id"] as? String }, originalToolID)
                    XCTAssertTrue(messages.contains { $0.role == .tool && $0.content.contains("retained observation") })
                }
                let pass = passes
                return AsyncThrowingStream { continuation in
                    if pass == 1 {
                        continuation.yield(.toolCall(ToolCall(function: .init(name: "read_file", arguments: ["path": .string("note.txt")]), id: "saved-read")))
                    } else if pass <= loopCount + 1 {
                        continuation.yield(.chunk("<think>"))
                        for index in 0..<200 {
                            continuation.yield(.chunk("Reasoning point \(index) in pass \(pass): inspect this distinct detail. "))
                        }
                    } else {
                        continuation.yield(.chunk("<think>The observation is available.</think>The file contains retained observation."))
                    }
                    continuation.yield(.info(GenerateCompletionInfo(promptTokenCount: 8, generationTokenCount: 4,
                        promptTime: 0.01, generationTime: 0.01, stopReason: .stop)))
                    continuation.finish()
                }
            }
            let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor())
            runtime.chatAccess = store.persistence
            let controller = ChatController(persistence: store.persistence)
            XCTAssertTrue(controller.send(prompt: "Read note.txt and report its contents.", images: [], videos: [], docs: [], thread: thread, runtime: runtime))
            let deadline = Date().addingTimeInterval(45)
            while controller.isActive(thread: thread), Date() < deadline {
                try await Task.sleep(for: .milliseconds(10))
            }
            if controller.isActive(thread: thread) { await controller.pauseAndWait(using: runtime); XCTFail("Timed out") }
            let record = try XCTUnwrap(thread.runRecords.last)
            XCTAssertEqual(passes, loopCount + 2)
            XCTAssertNotEqual(record.status, .failed)
            XCTAssertEqual(record.runtimeState?.dispatchedActionCount, 1)
            XCTAssertEqual(runtime.consecutiveWatchdogInterruptions, 0)
            XCTAssertNil(runtime.watchdogNotice)
            XCTAssertTrue(thread.thinkingEnabled)
            XCTAssertEqual(record.status, .completed)
            XCTAssertEqual(record.runtimeState?.phase, .finished)
            XCTAssertNil(controller.resumableRun(for: thread))
            XCTAssertNil(record.lastError)
            XCTAssertFalse(thread.messages.contains { $0.content.contains("⚠️ Error:") })
            try await runtime.unload()
        }
    }
}


extension CodingAgentRuntimeTests {
    @MainActor
    /// The harness watches production runs: its D3s ladder (spec 5.3: L1 at the first
    /// cut, a clean context at the second, the stop at the fourth) replaces the older
    /// pause after three cuts. Either way no tool receipt is lost.
    func testProductionRepeatedProseRecoversWithoutLosingToolReceipts() async throws {
        for loopCount in [1, 3] {
            let root = try makeWorkspace()
            // Later-host fixture sweep owns cleanup; SwiftData may still hold SQLite handles.
            let workspace = root.appendingPathComponent("Workspace")
            try FileManager.default.createDirectory(at: workspace, withIntermediateDirectories: true)
            try "retained observation".write(to: workspace.appendingPathComponent("note.txt"), atomically: true, encoding: .utf8)
            let store = try ChatStore(localStoreURL: root.appendingPathComponent("Chats.store"))
            defer { try? store.shutdown() }
            let thread = try store.createThread(mode: .local)
            thread.projectPath = workspace.path
            thread.projectContextEnabled = true
            thread.agentMode = true
            thread.userMemoryEnabled = false
            thread.agentInstructionsEnabled = false
            thread.projectMemoryEnabled = false
            thread.thinkingEnabled = true
            let engine = LLMEngine()
            let model = DiscoveredModel(name: "Injected repetitive reasoning", inspection: .init(
                canonicalURL: root.appendingPathComponent("SyntheticModel"), format: .mlxSafetensors,
                architecture: "qwen3_5", kind: .llm, capabilities: .init(contextWindow: 131_072, toolCalling: .declared),
                weightLayout: .single("model.safetensors"), sizeBytes: 1, incompatibilities: [],
                preOpensThinking: false, directEntryCount: 1, isModelPackage: true))
            engine._installLoadedMetadataForTesting(model, tokensPerSecond: 1, simulatesLoadedContainer: true)
            var passes = 0
            var originalHistory: [String] = []
            var originalToolID: String?
            engine._installMLXFullHistoryTestingRuntime { _, messages, _ in
                passes += 1
                if passes == 2 {
                    originalHistory = messages.map(\.content)
                    originalToolID = messages.last.flatMap { DefaultMessageGenerator().generate(message: $0)["tool_call_id"] as? String }
                    XCTAssertNotNil(originalToolID)
                } else if passes == 3 {
                    // After the first cut; a later pass may follow the harness's clean context.
                    XCTAssertEqual(messages.prefix(originalHistory.count).map(\.content), originalHistory)
                    XCTAssertEqual(messages.last?.role, .user)
                    XCTAssertEqual(messages.last?.content, AgentRepetitionReceipt.instruction)
                    let observation = try XCTUnwrap(messages.first { $0.role == .tool && $0.content.contains("retained observation") })
                    XCTAssertEqual(DefaultMessageGenerator().generate(message: observation)["tool_call_id"] as? String, originalToolID)
                    XCTAssertTrue(messages.contains { $0.role == .tool && $0.content.contains("retained observation") })
                }
                let pass = passes
                return AsyncThrowingStream { continuation in
                    if pass == 1 {
                        continuation.yield(.toolCall(ToolCall(function: .init(name: "read_file", arguments: ["path": .string("note.txt")]), id: "saved-read")))
                    } else if pass <= loopCount + 1 {
                        continuation.yield(.chunk("<think>"))
                        for _ in 0..<200 { continuation.yield(.chunk("I should inspect the same thing again. ")) }
                    } else {
                        continuation.yield(.chunk("<think>The observation is available.</think>The file contains retained observation."))
                    }
                    continuation.yield(.info(GenerateCompletionInfo(promptTokenCount: 8, generationTokenCount: 4,
                        promptTime: 0.01, generationTime: 0.01, stopReason: .stop)))
                    continuation.finish()
                }
            }
            let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor())
            runtime.chatAccess = store.persistence
            let controller = ChatController(persistence: store.persistence)
            XCTAssertTrue(controller.send(prompt: "Read note.txt and report its contents.", images: [], videos: [], docs: [], thread: thread, runtime: runtime))
            let deadline = Date().addingTimeInterval(45)
            while controller.isActive(thread: thread), Date() < deadline {
                try await Task.sleep(for: .milliseconds(10))
            }
            if controller.isActive(thread: thread) { await controller.pauseAndWait(using: runtime); XCTFail("Timed out") }
            let record = try XCTUnwrap(thread.runRecords.last)
            XCTAssertEqual(passes, loopCount + 2)
            XCTAssertNotEqual(record.status, .failed)
            XCTAssertEqual(record.runtimeState?.dispatchedActionCount, 1)
            XCTAssertEqual(runtime.consecutiveWatchdogInterruptions, 0)
            XCTAssertNil(runtime.watchdogNotice)
            XCTAssertTrue(thread.thinkingEnabled)
            XCTAssertEqual(thread.messages.filter { $0.toolName == "generation_notice" }.count, loopCount)
            // Three cuts reach the harness's clean context, not its stop: the run finishes.
            XCTAssertEqual(record.status, .completed, record.lastError ?? "")
            XCTAssertEqual(record.runtimeState?.phase, .finished)
            XCTAssertNil(controller.resumableRun(for: thread))
            XCTAssertNil(record.lastError)
            XCTAssertFalse(thread.messages.contains { $0.content.contains("⚠️ Error:") })
            try await runtime.unload()
        }
    }
}


extension CodingAgentRuntimeTests {
    @MainActor
    func testLiveHelloFileRemainsConfirmedAfterCommandsInWorkspaceWithSpaces() async throws {
        let root = try makeWorkspace()
        let workspace = root.appendingPathComponent("Workspace with spaces")
        try FileManager.default.createDirectory(at: workspace, withIntermediateDirectories: true)
        let store = try ChatStore(localStoreURL: root.appendingPathComponent("Chats.store"))
        defer { try? store.shutdown() }
        let thread = try store.createThread(mode: .local)
        thread.projectPath = workspace.path
        thread.projectContextEnabled = true
        thread.agentMode = true
        thread.workspaceAccessMode = .fullAccessAndCommands
        thread.userMemoryEnabled = false
        thread.agentInstructionsEnabled = false
        thread.projectMemoryEnabled = false
        thread.thinkingEnabled = false
        let engine = LLMEngine()
        let model = DiscoveredModel(name: "Scripted live findings", inspection: .init(
            canonicalURL: root.appendingPathComponent("SyntheticModel"), format: .mlxSafetensors,
            architecture: "qwen3_5", kind: .llm, capabilities: .init(toolCalling: .declared),
            weightLayout: .single("model.safetensors"), sizeBytes: 1, incompatibilities: [],
            preOpensThinking: false, directEntryCount: 1, isModelPackage: true))
        engine._installLoadedMetadataForTesting(model, tokensPerSecond: 1, simulatesLoadedContainer: true)
        var passes = 0
        var observations: [String] = []
        var backgroundPID: pid_t?
        var liveBackground: TerminalBackgroundProcesses.Identity?
        engine._installMLXFullHistoryTestingRuntime { _, messages, _ in
            passes += 1
            observations = messages.filter { $0.role == .tool }.map(\.content)
            guard passes <= 4 else { throw AgentRuntime.ToolError.providerFailure("Unexpected extra pass") }
            let pass = passes
            if pass == 4 {
                backgroundPID = messages.last(where: { $0.role == .tool })?.content
                    .components(separatedBy: .newlines).compactMap {
                        Int32($0.trimmingCharacters(in: .whitespaces))
                    }.first
                liveBackground = backgroundPID.flatMap(TerminalBackgroundProcesses.Identity.capture)
            }
            let answer = "Created hello.py. Output: hello from agent. Background PID: \(backgroundPID.map(String.init) ?? "unavailable")."
            return AsyncThrowingStream { continuation in
                switch pass {
                case 1:
                    continuation.yield(.toolCall(ToolCall(function: .init(name: "write_file", arguments: [
                        "path": .string("hello.py"), "content": .string("print(\"hello from agent\")\n")]), id: "hello-write")))
                case 2:
                    continuation.yield(.toolCall(ToolCall(function: .init(name: "terminal", arguments: [
                        "command": .string("python3 hello.py")]), id: "hello-run")))
                case 3:
                    continuation.yield(.toolCall(ToolCall(function: .init(name: "terminal", arguments: [
                        "command": .string("sleep 300 >/dev/null 2>&1 & echo $!")]), id: "hello-background")))
                default: continuation.yield(.chunk(answer))
                }
                continuation.yield(.info(GenerateCompletionInfo(promptTokenCount: 32, generationTokenCount: 17,
                    promptTime: 0.01, generationTime: 0.01, stopReason: .stop)))
                continuation.finish()
            }
        }
        let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor())
        runtime.chatAccess = store.persistence
        let controller = ChatController(persistence: store.persistence)
        XCTAssertTrue(controller.send(prompt: "Create hello.py that prints \"hello from agent\". Run it with python3 and show the output. Then start `sleep 300` in the background and tell me its PID.",
            images: [], videos: [], docs: [], thread: thread, runtime: runtime))
        let deadline = Date().addingTimeInterval(60)
        while controller.isActive(thread: thread), Date() < deadline {
            if let request = controller.pendingApproval { controller.respond(to: request, approved: true) }
            try await Task.sleep(for: .milliseconds(20))
        }
        if controller.isActive(thread: thread) { await controller.pauseAndWait(using: runtime); XCTFail("Timed out") }
        let record = try XCTUnwrap(thread.runRecords.last)
        let state = try XCTUnwrap(record.runtimeState)
        XCTAssertEqual(passes, 4)
        XCTAssertTrue(observations.contains { $0.contains("hello from agent") })
        XCTAssertEqual(try String(contentsOf: workspace.appendingPathComponent("hello.py"), encoding: .utf8), "print(\"hello from agent\")\n")
        XCTAssertEqual(state.mutationReceipts.map(\.relativePath), ["hello.py"])
        let backgroundIdentity = try XCTUnwrap(liveBackground, "The reported PID must identify a live process during the run")
        XCTAssertFalse(backgroundIdentity.matches(), "The finished run must join its background process")
        if let backgroundPID { XCTAssertTrue(state.finalAnswer?.contains(String(backgroundPID)) == true) }
        XCTAssertNil(state.unconfirmedAtFinishStorage)
        XCTAssertEqual(record.status, .completed)
        XCTAssertEqual(state.phase, .finished)
        XCTAssertEqual(state.stopReason, .success)
        XCTAssertTrue(state.completionRequirements.isEmpty)
        XCTAssertTrue(state.requiredArtifactPaths.isEmpty)
        XCTAssertNotNil(controller.automaticUnloadObservation)
        let monitors = [
            Task { await runtime.monitorSystemMemory() },
            Task { await runtime.monitorModelIdleUnload() },
            Task { await controller.monitorQueuedTurns(threads: { [thread] }, runtime: runtime) },
        ]
        defer { for monitor in monitors { monitor.cancel() } }
        try await Task.sleep(for: .milliseconds(200))
        ConversationRenderProbe.enabled = true
        ConversationRenderProbe.counts = [:]
        try await Task.sleep(for: .milliseconds(1400))
        let idleReads = ConversationRenderProbe.counts["persistence.thread", default: 0]
        ConversationRenderProbe.enabled = false
        XCTAssertEqual(idleReads, 0, "Completed-message tracking must await unload events without fetching the store each second")
        func cpuNanoseconds() throws -> UInt64 {
            var info = proc_taskinfo()
            let size = Int32(MemoryLayout<proc_taskinfo>.size)
            XCTAssertEqual(proc_pidinfo(getpid(), PROC_PIDTASKINFO, 0, &info, size), size)
            return info.pti_total_user + info.pti_total_system
        }
        let idleStart = ContinuousClock.now
        var cpuPercent = Double.infinity
        repeat {
            let before = try cpuNanoseconds(), start = ProcessInfo.processInfo.systemUptime
            try await Task.sleep(for: .seconds(1))
            cpuPercent = Double(try cpuNanoseconds() - before) / 1e9 / (ProcessInfo.processInfo.systemUptime - start) * 100
        } while cpuPercent > 5 && idleStart.duration(to: .now) < .seconds(9)
        print("P2D_POSTRUN cpuPercent=\(cpuPercent) idleLatency=\(idleStart.duration(to: .now)) loaded=\(engine.isModelLoaded) checkpoints=\(controller.activeStreamCheckpointTimersForTesting)")
        XCTAssertLessThanOrEqual(cpuPercent, 5, "Scripted controller and production idle monitors must settle within ten seconds")
        XCTAssertEqual(controller.activeStreamCheckpointTimersForTesting, 0)
        XCTAssertTrue(engine.isModelLoaded)
        let unloaded = await runtime.unloadModelIfIdle(now: Date().addingTimeInterval(10_000))
        XCTAssertTrue(unloaded)
        let finalMessage = thread.sortedMessages.last(where: { !$0.isUser && !$0.isTool })
        for _ in 0..<100 where finalMessage?.fullLifecycleDurationSeconds == nil {
            try await Task.sleep(for: .milliseconds(10))
        }
        XCTAssertGreaterThan(finalMessage?.fullLifecycleDurationSeconds ?? 0, 0,
            "An actual automatic-unload event must still save the completed message duration")
        controller.automaticUnloadObservation?.cancel()
        await controller.automaticUnloadObservation?.value
        for monitor in monitors { monitor.cancel(); await monitor.value }
        let stopped = await TerminalBackgroundProcesses.shared.stop(runID: UUID(), taskID: record.id).value
        XCTAssertTrue(stopped)
        XCTAssertFalse(backgroundIdentity.matches())
        try await runtime.unload()
    }
}
