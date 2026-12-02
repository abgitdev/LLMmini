import Foundation
import MLXLMCommon
import SwiftData
import XCTest
@testable import LLMini

/// The actual controller child path with substituted engine output and provider
/// counters. These tests exercise admission/persistence, not physical inference.
final class ChildDeclaredToolAuthorityTests: XCTestCase {
    private final class Script: @unchecked Sendable {
        private let lock = NSLock()
        private let names: [String]
        private var index = 0
        private(set) var firstMLXNames: [String]?
        private(set) var firstGGUFSystem: String?
        init(names: [String]) { self.names = names }
        func next(mlxNames: [String]? = nil, ggufSystem: String? = nil) -> ToolCall? {
            lock.lock(); defer { lock.unlock() }
            if index == 0 { firstMLXNames = mlxNames; firstGGUFSystem = ggufSystem }
            defer { index += 1 }
            guard index < names.count else { return nil }
            return ToolCall(function: .init(name: names[index], arguments: [:]))
        }
    }

    private actor Effects {
        var names: [String] = []
        func enter(_ name: String) { names.append(name) }
    }

    @MainActor
    func testBothControllerChildBackendsRefuseUndeclaredNamesBeforeProviderAndPersistEveryAttempt() async throws {
        let names = ["read_file", "search_code", "delegate_task", "get_app_state", "mcp__fixture__read"]
        for gguf in [false, true] {
            let result = try await run(gguf: gguf, declared: ["read_file"], emitted: names)
            XCTAssertEqual(result.effects, ["read_file"])
            XCTAssertEqual(result.state.toolHistory.map(\.toolName), names)
            XCTAssertTrue(try XCTUnwrap(result.state.toolHistory.first).succeeded)
            for refusal in result.state.toolHistory.dropFirst() {
                XCTAssertFalse(refusal.succeeded)
                guard case .policyRejected = refusal.error else { XCTFail("Expected declared-name policy refusal"); continue }
                XCTAssertEqual(refusal.providerWasInvokedStorage, false)
                XCTAssertEqual(refusal.processMayHaveStartedStorage, false)
                XCTAssertEqual(refusal.attempt, 0)
            }
            XCTAssertEqual(result.state.currentStep, names.count)
            XCTAssertEqual(result.persisted.toolHistory, result.state.toolHistory)
        }
    }

    @MainActor
    func testEmptyRoleCannotGuessReadToolEvenWhenItsRuntimePermissionIsReadOnly() async throws {
        for gguf in [false, true] {
            let result = try await run(gguf: gguf, declared: [], emitted: ["read_file"])
            XCTAssertTrue(result.effects.isEmpty)
            XCTAssertEqual(result.state.currentStep, 1)
            XCTAssertEqual(result.state.toolHistory.first?.providerWasInvokedStorage, false)
            XCTAssertEqual(result.persisted.toolHistory, result.state.toolHistory)
        }
    }

    private struct Row {
        let effects: [String]
        let state: AgentRuntime.AgentState
        let persisted: AgentRuntime.AgentState
    }

    @MainActor
    private func run(gguf: Bool, declared: Set<String>, emitted: [String]) async throws -> Row {
        let directory = TestFixtureDirectory.root.appendingPathComponent("ChildAuthority-" + UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: directory) }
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
        engine._installLoadedMetadataForTesting(DiscoveredModel(name: "Child authority fixture", inspection: .init(
            canonicalURL: directory.appendingPathComponent("SyntheticModel"),
            format: .mlxSafetensors, architecture: "fixture", kind: .llm,
            capabilities: .init(toolCalling: .declared), weightLayout: .single("model.safetensors"),
            sizeBytes: 1, incompatibilities: [], preOpensThinking: false,
            directEntryCount: 1, isModelPackage: true
        )), tokensPerSecond: 1, simulatesLoadedContainer: true)
        let script = Script(names: emitted)
        if gguf {
            engine._installGGUFTestingRuntime { messages, _, _, _ in
                let call = script.next(ggufSystem: messages.first(where: { $0.role == "system" })?.content)
                let text = try call.map { try GGUFToolProtocol.atemEnvelope(for: $0) } ?? "Finished the assigned inspection."
                return AsyncThrowingStream { stream in
                    stream.yield(.chunk(text))
                    stream.yield(.info(.init(promptTokenCount: 10, generationTokenCount: 3,
                                            tokensPerSecond: 10, stopReason: .stop)))
                    stream.finish()
                }
            }
        } else {
            engine._installMLXFullHistoryTestingRuntime { _, _, tools in
                let call = script.next(mlxNames: try GGUFToolProtocol.promptMetadata(for: tools).names)
                return AsyncThrowingStream { stream in
                    if let call { stream.yield(.toolCall(call)) }
                    else { stream.yield(.chunk("Finished the assigned inspection.")) }
                    stream.yield(.info(GenerateCompletionInfo(promptTokenCount: 10, generationTokenCount: 3,
                        promptTime: 0.01, generationTime: 0.01, stopReason: .stop)))
                    stream.finish()
                }
            }
        }
        let names = ["read_file", "search_code", "delegate_task", "get_app_state", "mcp__fixture__read"]
        let specs: [ToolSpec] = names.map { name in
            let parameters: [String: any Sendable] = ["type": "object", "properties": [String: String]()]
            let function: [String: any Sendable] = ["name": name, "description": "Counter-only provider",
                "parameters": parameters]
            return ["type": "function", "function": function]
        }
        let effects = Effects()
        // Equal permissions make the exact name restriction decisive. These
        // test providers never touch files, processes, applications or MCP.
        let provider = AgentRuntime.ClosureToolProvider(definitions: names.map {
            .init(name: $0, description: "Counter-only provider", permission: .readOnly)
        }) { call, _ in
            await effects.enter(call.name)
            return .success("Observed test read")
        }
        let toolRuntime = try AgentRuntime.ToolRuntime(providers: [provider])
        let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor())
        runtime.chatAccess = persistence
        var child: SubagentResult?
        do {
            let request = try SubagentRequest(task: "Inspect only the assigned tool and return a short result.",
                                              stepLimit: emitted.count, allowedToolNames: declared)
            let handle = try runtime.runSupervisor.start(operation: { parentID in
                child = try await controller.performIsolatedSubagent(childID: UUID(), request: request,
                    parentRunID: parentID, settings: ChatRunSettings(thread: thread), thread: thread,
                    runtime: runtime, toolRuntime: toolRuntime, availableToolSpecs: specs,
                    repositoryContext: "", workspaceRoot: directory)
            })
            let outcome = try await runtime.runSupervisor.wait(for: handle)
            XCTAssertEqual(outcome, .completed)
            let result = try XCTUnwrap(child)
            if gguf {
                let expected = try GGUFToolProtocol.instructions(for: specs.filter {
                    declared.contains(($0["function"] as? [String: any Sendable])?["name"] as? String ?? "")
                })
                XCTAssertTrue(try XCTUnwrap(script.firstGGUFSystem).hasSuffix(expected))
            } else { XCTAssertEqual(script.firstMLXNames, declared.sorted()) }
            let verifier = ModelContext(container)
            let saved = try XCTUnwrap(verifier.fetch(FetchDescriptor<AgentRunRecord>()).first)
            XCTAssertEqual(saved.kind, "subagent")
            XCTAssertEqual(saved.status, .completed)
            let durable = try XCTUnwrap(saved.runtimeState)
            await controller.stopAndWait(using: runtime)
            try await runtime.shutdown()
            return Row(effects: await effects.names, state: result.state, persisted: durable)
        } catch {
            await controller.stopAndWait(using: runtime)
            try? await runtime.shutdown()
            throw error
        }
    }
}
