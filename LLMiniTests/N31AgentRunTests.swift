import Foundation
import MLXLMCommon
import SwiftData
import XCTest
@testable import LLMini

/// N31 through the production controller. A scripted engine stands in for the
/// model; the run, its tools, its transcript and its record are the real ones.
final class N31AgentRunTests: XCTestCase {
    private enum Backend: String { case mlx, gguf }

    /// What each pass was given, as the model would see it.
    private final class Script: @unchecked Sendable {
        struct Pass: Sendable {
            let kind: AgentReasoningBudgetKind?
            let contents: [String]
        }
        private let lock = NSLock()
        private var seen: [Pass] = []
        private var earlyStops = 0
        /// Records the pass and returns its number, starting at 1.
        func begin(kind: AgentReasoningBudgetKind?, contents: [String]) -> Int {
            lock.withLock { seen.append(.init(kind: kind, contents: contents)); return seen.count }
        }
        func noteEarlyStop() { lock.withLock { earlyStops += 1 } }
        var passes: [Pass] { lock.withLock { seen } }
        var stoppedEarly: Int { lock.withLock { earlyStops } }
    }

    private actor States {
        private(set) var last: AgentRuntime.AgentState?
        func record(_ state: AgentRuntime.AgentState) { last = state }
    }

    private static let path = "Sources/App.swift"
    private static let original = (1...60).map { "let value\($0) = \($0)" }.joined(separator: "\n") + "\n"
    private static let writeHead = "I will rewrite the view.\n<tool_call>\n<function=write_file>\n<parameter=path>\nSources/App.swift\n</parameter>"
    private static let writeContent = "\n<parameter=content>\nimport SwiftUI\nstruct App {}\n</parameter>\n</function>\n</tool_call>"

    private static func model(_ name: String) -> DiscoveredModel {
        DiscoveredModel(name: name, inspection: .init(
            canonicalURL: URL(fileURLWithPath: "/tmp/llmini-n31-\(name)"),
            format: .mlxSafetensors, architecture: "qwen3_5", kind: .llm,
            capabilities: .init(toolCalling: .declared), weightLayout: .single("model.safetensors"),
            sizeBytes: 1, incompatibilities: [], preOpensThinking: false,
            directEntryCount: 1, isModelPackage: true))
    }

    private static func mlxInfo(_ stop: GenerateStopReason = .stop) -> Generation {
        .info(GenerateCompletionInfo(promptTokenCount: 8, generationTokenCount: 4,
                                     promptTime: 0.01, generationTime: 0.01, stopReason: stop))
    }

    private static func plan(_ status: String) -> [String: JSONValue] {
        ["plan": .array([.object(["step": .string("Look at the view"), "status": .string(status)])])]
    }

    /// The producer's part of an early refusal: read what the model writes and
    /// stop where the pass's guard says. Returns the text that was produced.
    private static func produceWrite(script: Script) -> (text: String, stopped: Bool) {
        guard let detector = AgentStreamedWriteDetector(capture: AgentPassScope.current, renderedSuffix: "") else {
            return (writeHead + writeContent, false)
        }
        var produced = ""
        for character in writeHead + writeContent {
            if detector.consume(String(character)) {
                script.noteEarlyStop()
                return (produced, true)
            }
            produced.append(character)
        }
        return (produced, false)
    }

    // MARK: The parent run

    @MainActor
    func testAProjectRunPlansThenActsAndRefusesToRewriteALongFileWithoutAskingAnyone() async throws {
        for backend in [Backend.mlx, .gguf] {
            let workspace = TestFixtureDirectory.root.appendingPathComponent("n31-run-\(UUID().uuidString)", isDirectory: true)
            try FileManager.default.createDirectory(at: workspace.appendingPathComponent("Sources"), withIntermediateDirectories: true)
            defer { try? FileManager.default.removeItem(at: workspace) }
            let file = workspace.appendingPathComponent(Self.path)
            try Data(Self.original.utf8).write(to: file)
            let model = Self.model("N31-\(backend.rawValue)")
            let thread = ChatThread()
            thread.agentMode = true
            thread.councilEnabled = false
            thread.projectContextEnabled = true
            thread.projectPath = workspace.path
            // Reads are trusted, every change asks: a refused write must not ask.
            thread.workspaceAccessMode = .trustReads
            thread.thinkingEnabled = false
            thread.agentInstructionsEnabled = false
            thread.userMemoryEnabled = false
            thread.projectMemoryEnabled = false
            let container = try TemporaryChatStore.makeContainer()
            let persistence = ModelContext(container)
            persistence.insert(thread)
            try persistence.save()
            defer { withExtendedLifetime((container, persistence)) {} }
            let engine = LLMEngine()
            engine._installLoadedMetadataForTesting(model, tokensPerSecond: 1, simulatesLoadedContainer: true)
            let script = Script()
            let answer = "Sources/App.swift declares sixty values."
            if backend == .mlx {
                engine._installMLXFullHistoryTestingRuntime { _, messages, _ in
                    let number = script.begin(kind: AgentPassScope.reasoningBudgetKind, contents: messages.map(\.content))
                    let write = number == 2 ? Self.produceWrite(script: script) : nil
                    return AsyncThrowingStream { continuation in
                        switch number {
                        case 1, 3:
                            continuation.yield(.toolCall(ToolCall(function: .init(name: "update_plan",
                                arguments: Self.plan(number == 1 ? "in_progress" : "completed")), id: UUID().uuidString)))
                            continuation.yield(Self.mlxInfo())
                        case 2:
                            continuation.yield(.chunk(write?.text ?? ""))
                            continuation.yield(Self.mlxInfo(write?.stopped == true ? .cancelled : .stop))
                        default:
                            continuation.yield(.chunk(answer))
                            continuation.yield(Self.mlxInfo())
                        }
                        continuation.finish()
                    }
                }
            } else {
                engine._installGGUFTestingRuntime { messages, _, _, _ in
                    let number = script.begin(kind: AgentPassScope.reasoningBudgetKind, contents: messages.map(\.content))
                    let text: String
                    switch number {
                    case 1: text = #"<llmini_tool_call>{"name":"update_plan","arguments":{"plan":[{"step":"Look at the view","status":"in_progress"}]}}</llmini_tool_call>"#
                    case 2: text = "I will rewrite the view.\n" + #"<llmini_tool_call>{"name":"write_file","arguments":{"content":"import SwiftUI\nstruct App {}\n","path":"Sources/App.swift"}}</llmini_tool_call>"#
                    case 3: text = #"<llmini_tool_call>{"name":"update_plan","arguments":{"plan":[{"step":"Look at the view","status":"completed"}]}}</llmini_tool_call>"#
                    default: text = answer
                    }
                    return AsyncThrowingStream { continuation in
                        continuation.yield(.chunk(text))
                        continuation.yield(.info(GGUFGenerationInfo(promptTokenCount: 8, generationTokenCount: 4,
                                                                    tokensPerSecond: 10, stopReason: .stop)))
                        continuation.finish()
                    }
                }
            }
            let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor())
            let persistenceOwner = ChatPersistenceCoordinator(contexts: [persistence])
            runtime.chatAccess = persistenceOwner
            let controller = ChatController(persistence: persistenceOwner)
            XCTAssertTrue(controller.send(prompt: "What does Sources/App.swift declare? Answer in one sentence.",
                                          images: [], videos: [], docs: [], thread: thread, runtime: runtime))
            for _ in 0..<800 where controller.isActive(thread: thread) {
                try? await Task.sleep(nanoseconds: 10_000_000)
            }
            let label = backend.rawValue
            guard !controller.isActive(thread: thread) else {
                XCTFail("\(label): the run did not end after \(script.passes.count) passes; pending approval: \(controller.pendingApproval != nil)")
                await controller.pauseAndWait(using: runtime)
                await engine.unload()
                continue
            }
            let record = try XCTUnwrap(thread.runRecords.first { $0.kind == "agent" }, label)
            let state = try XCTUnwrap(record.runtimeState, label)
            let passes = script.passes

            // Part A: the first pass plans; once update_plan has made a plan, passes act.
            XCTAssertGreaterThanOrEqual(passes.count, 4, label)
            XCTAssertEqual(Array(passes.prefix(4).map(\.kind)), [.plan, .step, .step, .step], label)
            let trace = state.executionTrace.map(\.summary)
            XCTAssertTrue(trace.contains { $0.hasPrefix("Agent reasoning: ") && $0.hasSuffix(" kind=plan") }, "\(label): \(trace)")
            XCTAssertTrue(trace.contains { $0.hasPrefix("Agent reasoning: ") && $0.hasSuffix(" kind=step") }, "\(label): \(trace)")

            // Part B: the long file is untouched, nobody was asked, and the model was told what to do.
            XCTAssertEqual(try Data(contentsOf: file), Data(Self.original.utf8), label)
            XCTAssertNil(controller.pendingApproval, label)
            XCTAssertTrue(state.mutationReceipts.isEmpty, label)
            XCTAssertTrue(thread.fileCheckpoints.isEmpty, "\(label): a refused write leaves no checkpoint")
            let refusal = try XCTUnwrap(state.toolHistory.first { $0.toolName == "write_file" }, label)
            XCTAssertTrue(AgentWriteDiscipline.isRefusal(refusal), "\(label): \(refusal.content)")
            XCTAssertEqual(refusal.outcomeKind, .failed, label)
            let shown = try XCTUnwrap(passes.dropFirst(2).first?.contents.joined(separator: "\n"), label)
            XCTAssertTrue(shown.contains("Refused: Sources/App.swift already exists (60 lines)"), "\(label): \(shown)")
            XCTAssertTrue(shown.contains("Change it with edit_file"), label)
            if backend == .mlx {
                // The pass was stopped where the path ended: no content was ever generated.
                XCTAssertEqual(script.stoppedEarly, 1, label)
                XCTAssertTrue(shown.contains("The write_file call was stopped before its content was generated."), shown)
                XCTAssertFalse(passes.contains { $0.contents.contains { $0.contains("import SwiftUI") } }, label)
                XCTAssertFalse(refusal.providerWasInvoked, label)
                XCTAssertTrue(trace.contains("write refused: early=true"), "\(label): \(trace)")
            } else {
                // No streaming guard in this backend: the complete call is refused.
                XCTAssertEqual(script.stoppedEarly, 0, label)
                XCTAssertFalse(shown.contains("stopped before"), shown)
                XCTAssertTrue(refusal.providerWasInvoked, label)
                XCTAssertTrue(trace.contains("write refused: early=false"), "\(label): \(trace)")
            }
            // The user sees a failed write_file row, and no cut-off markup anywhere.
            let messages = thread.sortedMessages
            let row = try XCTUnwrap(messages.first { $0.isTool && $0.toolName == "write_file" }, label)
            XCTAssertEqual(row.toolOutcomeKind, .failed, label)
            XCTAssertTrue(row.content.contains("Refused: Sources/App.swift already exists"), "\(label): \(row.content)")
            XCTAssertFalse(messages.contains { !$0.isTool && ($0.content.contains("<tool_call>") || $0.content.contains("<function=")) }, label)
            XCTAssertTrue(messages.contains { !$0.isUser && !$0.isTool && $0.content.contains("I will rewrite the view.") }, label)

            XCTAssertEqual(record.status, .completed, "\(label): \(String(describing: record.lastError))")
            XCTAssertEqual(state.finalAnswer, answer, label)
            await engine.unload()
        }
    }

    // MARK: The delegated child

    @MainActor
    func testADelegatedChildReadsFailedOutputCountsOnTheParentsStreakAndRefusesTheSameWrite() async throws {
        for backend in [Backend.mlx, .gguf] {
            let directory = TestFixtureDirectory.root.appendingPathComponent("n31-child-" + UUID().uuidString, isDirectory: true)
            let workspace = directory.appendingPathComponent("Project", isDirectory: true)
            try FileManager.default.createDirectory(at: workspace.appendingPathComponent("Sources"), withIntermediateDirectories: true)
            defer { try? FileManager.default.removeItem(at: directory) }
            let file = workspace.appendingPathComponent(Self.path)
            try Data(Self.original.utf8).write(to: file)
            let container = try LocalChatStore.makeContainer(at: directory.appendingPathComponent("Chats.store"))
            let context = ModelContext(container)
            context.autosaveEnabled = false
            let thread = ChatThread()
            thread.thinkingEnabled = false
            thread.agentInstructionsEnabled = false
            thread.userMemoryEnabled = false
            thread.projectMemoryEnabled = false
            context.insert(thread)
            try context.save()
            let persistence = ChatPersistenceCoordinator(contexts: [context])
            let controller = ChatController(persistence: persistence)
            let engine = LLMEngine()
            engine._installLoadedMetadataForTesting(Self.model("N31-child-\(backend.rawValue)"),
                                                    tokensPerSecond: 1, simulatesLoadedContainer: true)
            let script = Script()
            let test = ToolCall(function: .init(name: "terminal", arguments: ["command": .string("swift test")]), id: UUID().uuidString)
            let finished = "The tests still fail in testDivide; the view was not rewritten."
            if backend == .mlx {
                engine._installMLXFullHistoryTestingRuntime { _, messages, _ in
                    let number = script.begin(kind: AgentPassScope.reasoningBudgetKind, contents: messages.map(\.content))
                    let write = number == 2 ? Self.produceWrite(script: script) : nil
                    return AsyncThrowingStream { continuation in
                        switch number {
                        case 1:
                            continuation.yield(.toolCall(test))
                            continuation.yield(Self.mlxInfo())
                        case 2:
                            continuation.yield(.chunk(write?.text ?? ""))
                            continuation.yield(Self.mlxInfo(write?.stopped == true ? .cancelled : .stop))
                        default:
                            continuation.yield(.chunk(finished))
                            continuation.yield(Self.mlxInfo())
                        }
                        continuation.finish()
                    }
                }
            } else {
                let write = ToolCall(function: .init(name: "write_file", arguments: [
                    "path": .string(Self.path), "content": .string("import SwiftUI\nstruct App {}\n")]))
                engine._installGGUFTestingRuntime { messages, _, _, _ in
                    let number = script.begin(kind: AgentPassScope.reasoningBudgetKind, contents: messages.map(\.content))
                    let text = try number == 1 ? GGUFToolProtocol.atemEnvelope(for: test)
                        : number == 2 ? GGUFToolProtocol.atemEnvelope(for: write) : finished
                    return AsyncThrowingStream { continuation in
                        continuation.yield(.chunk(text))
                        continuation.yield(.info(GGUFGenerationInfo(promptTokenCount: 8, generationTokenCount: 4,
                                                                    tokensPerSecond: 10, stopReason: .stop)))
                        continuation.finish()
                    }
                }
            }
            // The child's tools: a terminal whose test run fails, and the real file toolbox.
            let toolbox = AgentToolbox(root: workspace, projectMemoryEnabled: false,
                requestApproval: { _, _ in true }, onEvent: { _, _, _, _ in })
            let failedRun = "[exit status 1]\nFailed tests (1):\n- CalculatorTests/testDivide — XCTAssertEqual failed: (\"2.0\") is not equal to (\"2.5\")\nraw log line\n"
            let provider = AgentRuntime.ClosureToolProvider(definitions: [
                .init(name: "terminal", description: "Command",
                      arguments: ["command": .init(kind: .string, isRequired: true)], permission: .processExecution),
                .init(name: "write_file", description: "Write", arguments: ["path": .init(kind: .string, isRequired: true),
                      "content": .init(kind: .string, isRequired: true)], permission: .workspaceMutation),
            ]) { call, _ in
                if call.name == "write_file" { return try await toolbox.typedDispatch(name: call.name, arguments: call.arguments) }
                return AgentRuntime.ToolOutcome(kind: .failed, payload: failedRun,
                    error: .providerFailure("the command ended with exit status 1"), processMayHaveStarted: true)
            }
            let specs: [ToolSpec] = ["terminal", "write_file"].map { name in
                let parameters: [String: any Sendable] = ["type": "object", "properties": [String: String]()]
                let function: [String: any Sendable] = ["name": name, "description": "Fixture", "parameters": parameters]
                return ["type": "function", "function": function]
            }
            // The parent has already failed the tests twice before it delegates.
            var inherited = AgentCheckFailureStreaks()
            XCTAssertNil(inherited.record(kind: "test", failed: true))
            XCTAssertNil(inherited.record(kind: "test", failed: true))
            let states = States()
            let toolRuntime = try AgentRuntime.ToolRuntime(providers: [provider])
            let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor())
            runtime.chatAccess = persistence
            let label = backend.rawValue
            var child: SubagentResult?
            do {
                let request = try SubagentRequest(task: "Make the failing test pass and report what you did.",
                    ordinaryDelegation: true, inheritedPermissions: Set(AgentRuntime.ToolPermission.allCases))
                let refusals = AgentStreamedWriteRefusals(check: { toolbox.existingFileRefusal(path: $0) },
                                                          report: { await toolbox.reportRefusedWrite($0) })
                let streaks = inherited
                let handle = try runtime.runSupervisor.start(operation: { parentID in
                    child = try await controller.performIsolatedSubagent(childID: UUID(), request: request,
                        parentRunID: parentID, settings: ChatRunSettings(thread: thread), thread: thread,
                        runtime: runtime, toolRuntime: toolRuntime, availableToolSpecs: specs,
                        repositoryContext: "", workspaceRoot: workspace, inheritedCheckStreaks: streaks,
                        streamedWrite: refusals, onState: { state in await states.record(state) })
                })
                let outcome = try await runtime.runSupervisor.wait(for: handle)
                XCTAssertEqual(outcome, .completed, label)
                let result = try XCTUnwrap(child, label)
                let passes = script.passes
                XCTAssertEqual(passes.count, 3, label)
                // Its first pass, which reads the task, plans, and so does the pass
                // after its loop notice (review R6); the rest act.
                XCTAssertEqual(passes.map(\.kind), [.plan, .plan, .step], label)

                // Part C in the child: it reads the failed run itself, not only that it failed,
                // and the third failure of the streak it inherited earns the notice.
                let afterTest = try XCTUnwrap(passes.dropFirst().first?.contents.joined(separator: "\n"), label)
                XCTAssertTrue(afterTest.contains("Failed tests (1):"), "\(label): \(afterTest)")
                XCTAssertTrue(afterTest.contains("- CalculatorTests/testDivide — XCTAssertEqual failed"), "\(label): \(afterTest)")
                XCTAssertTrue(afterTest.contains("Check loop: this is failing test run 3 in a row."), "\(label): \(afterTest)")

                // Part B in the child: the same refusal, early where the backend can stop the pass.
                let afterWrite = try XCTUnwrap(passes.last?.contents.joined(separator: "\n"), label)
                XCTAssertTrue(afterWrite.contains("Refused: Sources/App.swift already exists (60 lines)"), "\(label): \(afterWrite)")
                XCTAssertEqual(afterWrite.contains("stopped before its content was generated"), backend == .mlx, label)
                XCTAssertEqual(script.stoppedEarly, backend == .mlx ? 1 : 0, label)
                XCTAssertEqual(try Data(contentsOf: file), Data(Self.original.utf8), label)
                XCTAssertEqual(result.state.toolHistory.map(\.toolName), ["terminal", "write_file"], label)
                let refusal = try XCTUnwrap(result.state.toolHistory.last, label)
                XCTAssertTrue(AgentWriteDiscipline.isRefusal(refusal), label)
                XCTAssertEqual(refusal.providerWasInvoked, backend == .gguf, label)

                // The streak goes back to the parent with the child's count. The child was
                // told; the parent's own transcript was not, so it is told once (review R3).
                let handedBack = await states.last
                let returned = try XCTUnwrap(handedBack?.checkFailureStreaksStorage, label)
                XCTAssertEqual(returned, result.state.checkFailureStreaksStorage, label)
                var parentStreaks = inherited
                parentStreaks.takeBack(returned)
                XCTAssertEqual(parentStreaks.failures(of: "test"), 3, label)
                XCTAssertNotNil(parentStreaks.record(kind: "test", failed: true), label)
                XCTAssertNil(parentStreaks.record(kind: "test", failed: true), label)
                await controller.stopAndWait(using: runtime)
                try await runtime.shutdown()
            } catch {
                await controller.stopAndWait(using: runtime)
                try? await runtime.shutdown()
                throw error
            }
        }
    }
}
