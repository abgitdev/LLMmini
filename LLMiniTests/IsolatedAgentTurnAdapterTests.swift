import Foundation
import MLXLMCommon
import XCTest
@testable import LLMini

final class IsolatedAgentTurnAdapterTests: XCTestCase {
    private actor ReasoningDiagnostics {
        var lines: [String] = []
        func append(_ line: String) { lines.append(line) }
    }

    @MainActor
    func testBuild293ChildReasoningTraceRecordsDispatchedLevelBudgetAndFinalization() async throws {
        let defaults = UserDefaults.standard
        let savedArguments = defaults.volatileDomain(forName: UserDefaults.argumentDomain)
        defer { defaults.setVolatileDomain(savedArguments, forName: UserDefaults.argumentDomain) }
        var arguments = savedArguments
        arguments[ReasoningBudgetPolicy.limitKey] = ReasoningBudgetPolicy.automaticLimit
        defaults.setVolatileDomain(arguments, forName: UserDefaults.argumentDomain)

        for backend in ["mlx", "gguf", "native-effort"] {
            for (level, budget) in [(ReasoningStrength.low, "4096"), (.medium, "8192"), (.high, "16384"), (.xhigh, "none")] {
                let engine = LLMEngine()
                let model = DiscoveredModel(inspection: .init(canonicalURL: TestFixtureDirectory.root.appendingPathComponent("reasoning-metadata"),
                    format: backend == "gguf" ? .gguf : .mlxSafetensors, architecture: "fixture", kind: .llm,
                    capabilities: .init(contextWindow: 32768, toolCalling: .declared, thinkingControl: .declared,
                        reasoningEffortControl: backend == "native-effort" ? .declared : .unavailable,
                        reasoningStrengths: backend == "native-effort" ? [.low, .medium, .high, .xhigh] : []),
                    weightLayout: nil, sizeBytes: 1, incompatibilities: [], preOpensThinking: false,
                    directEntryCount: 0, isModelPackage: true))
                engine._installLoadedMetadataForTesting(model, tokensPerSecond: 1, simulatesLoadedContainer: true)
                let diagnostics = ReasoningDiagnostics()
                let settings = ChatGenerationSettings(thread: ChatThread())
                let adapter: AgentTurnAdapter
                if backend == "gguf" {
                    engine._installGGUFTestingRuntime { _, _, _, _ in
                        AsyncThrowingStream { c in
                            c.yield(.chunk("Finite answer."))
                            c.yield(.info(.init(promptTokenCount: 12, generationTokenCount: 2, tokensPerSecond: 1)))
                            c.finish()
                        }
                    }
                    adapter = try IsolatedGGUFAgentTurnAdapter(task: "Explain the source", system: "Read-only instructions",
                        tools: [Self.tool], generationSettings: settings, thinkingEnabled: true, reasoningStrength: level,
                        maximumOutputTokens: 32, engine: engine, diagnostic: { await diagnostics.append($0) }).adapter
                } else {
                    engine._installMLXFullHistoryTestingRuntime(preflight: { _, _ in 12 }) { _, _, _ in
                        AsyncThrowingStream { c in
                            c.yield(.chunk("Finite answer."))
                            c.yield(.info(.init(promptTokenCount: 12, generationTokenCount: 2, promptTime: 0.01,
                                generationTime: 0.01, stopReason: .stop)))
                            c.finish()
                        }
                    }
                    adapter = IsolatedMLXAgentTurnAdapter(task: "Explain the source", system: "Read-only instructions",
                        tools: [Self.tool], generationSettings: settings, thinkingEnabled: true, reasoningStrength: level,
                        maximumOutputTokens: 32, engine: engine, diagnostic: { await diagnostics.append($0) }).adapter
                }
                do {
                    _ = try await adapter.generate(request())
                    await adapter.finishPass(false)
                    _ = try await adapter.generate(request(terminal: true, direct: true))
                    await adapter.finishPass(false)
                    let lines = await diagnostics.lines.filter { $0.hasPrefix("Agent reasoning:") }
                    // D3 (a): a native effort-word model thinks as long as its level's number too.
                    XCTAssertEqual(lines, ["Agent reasoning: level=\(level.rawValue) budget=\(budget)",
                        "Agent reasoning: level=none budget=none"], backend)
                    await engine.unload()
                } catch { await adapter.finishPass(true); await engine.unload(); throw error }
            }
        }
    }

    private actor TextPasses {
        private let outputs: [String]
        private(set) var count = 0

        init(_ outputs: [String]) { self.outputs = outputs }

        func next() throws -> String {
            guard count < outputs.count else { throw SubagentRuntimeError.noFinalResult }
            defer { count += 1 }
            return outputs[count]
        }
    }

    private static let tool: ToolSpec = [
        "type": "function",
        "function": [
            "name": "read_file",
            "description": "Read a bounded file",
            "parameters": [
                "type": "object",
                "properties": ["path": ["type": "string"]],
                "required": ["path"],
            ] as [String: any Sendable],
        ] as [String: any Sendable],
    ]
    private static let callEnvelope = #"<llmini_tool_call>{"name":"read_file","arguments":{"path":"main.swift"}}</llmini_tool_call>"#

    @MainActor
    func testMLXTerminalRenderingKeepsQwenSamplerAndExplicitRoleCap() {
        let engine = makeEngine(architecture: "qwen3_5")
        let thread = ChatThread()
        thread.temperature = 0
        thread.maxTokens = 8_192
        let backend = makeMLX(engine: engine, settings: ChatGenerationSettings(thread: thread), maximumOutputTokens: 321)

        let ordinary = backend.preparedPass(for: request())
        XCTAssertEqual(ordinary.tools.count, 1)
        XCTAssertEqual(ordinary.parameters.temperature, 0)
        XCTAssertEqual(ordinary.parameters.maxTokens, 321)
        XCTAssertTrue(ordinary.thinkingEnabled)
        XCTAssertEqual(ordinary.messages.count, 1)

        let terminal = backend.preparedPass(for: request(terminal: true, direct: true))
        XCTAssertTrue(terminal.tools.isEmpty)
        XCTAssertEqual(terminal.parameters.maxTokens, 321)
        XCTAssertEqual(terminal.parameters.temperature, 0.7)
        XCTAssertEqual(terminal.parameters.topP, 0.8)
        XCTAssertEqual(terminal.parameters.topK, 20)
        XCTAssertEqual(terminal.parameters.presencePenalty, 1.5)
        XCTAssertFalse(terminal.thinkingEnabled)
        XCTAssertEqual(terminal.reasoningStrength, .none)
        XCTAssertEqual(terminal.messages.last?.content, IsolatedSubagentFinalizationPolicy.prompt)
        XCTAssertTrue(terminal.system.hasSuffix(IsolatedSubagentFinalizationPolicy.instruction))
        XCTAssertEqual(backend.preparedPass(for: request()).messages.count, 1,
                       "Rendering terminal instructions must not alter the stored transcript")
    }

    @MainActor
    func testForcedToolFreePassDoesNotImplicitlyChangeSamplingOrPrompt() throws {
        let engine = makeEngine()
        let settings = ChatGenerationSettings(thread: ChatThread())
        let mlx = makeMLX(engine: engine, settings: settings)
        let gguf = try makeGGUF(engine: engine, settings: settings)
        let pass = request(terminal: true, direct: false)

        let mlxPass = mlx.preparedPass(for: pass)
        XCTAssertTrue(mlxPass.tools.isEmpty)
        XCTAssertEqual(mlxPass.messages.count, 1)
        XCTAssertEqual(mlxPass.system, "Child instructions")
        XCTAssertTrue(mlxPass.thinkingEnabled)
        let ggufPass = gguf.preparedPass(for: pass)
        XCTAssertNil(ggufPass.toolPrompt)
        XCTAssertFalse(ggufPass.finalAnswerOnly)
        XCTAssertEqual(ggufPass.messages.count, 2)
        XCTAssertFalse(ggufPass.messages[0].content.contains(IsolatedSubagentFinalizationPolicy.instruction))
    }

    @MainActor
    func testGGUFTerminalRenderRemovesProtocolAndPreservesExactObservations() async throws {
        let engine = makeEngine()
        let thread = ChatThread()
        thread.temperature = 0
        thread.maxTokens = 8_192
        let backend = try makeGGUF(engine: engine, settings: ChatGenerationSettings(thread: thread), maximumOutputTokens: 333)
        let call = try XCTUnwrap(GGUFToolProtocol.calls(in: Self.callEnvelope).first)
        let adapter = backend.adapter
        let pass = AgentTurnPassResult(calls: [call], transcriptText: Self.callEnvelope,
                                      visibleText: "", stop: .stop)
        try await adapter.apply(.assistantPass(pass))
        try await adapter.apply(.toolRequest(call, generatedInPass: true))
        try await adapter.apply(.toolResponse(call, "Exact read evidence <tag>42</tag>"))

        let terminal = backend.preparedPass(for: request(terminal: true, direct: true))
        XCTAssertNil(terminal.toolPrompt)
        XCTAssertTrue(terminal.finalAnswerOnly)
        XCTAssertEqual(terminal.maximumOutputTokens, 333)
        XCTAssertEqual(terminal.temperature, 0.7)
        XCTAssertEqual(terminal.messages.map(\.role), ["system", "user", "assistant", "tool", "user"])
        XCTAssertEqual(terminal.messages[0].content, "Child instructions\n\n" + IsolatedSubagentFinalizationPolicy.instruction)
        XCTAssertEqual(terminal.messages[2].content, try GGUFToolProtocol.atemEnvelope(for: call))
        XCTAssertEqual(terminal.messages[2].recipient, "read_file")
        XCTAssertEqual(terminal.messages[3].content, "Exact read evidence <tag>42</tag>")
        XCTAssertEqual(terminal.messages[3].name, "read_file")
        XCTAssertEqual(terminal.messages.last?.content, IsolatedSubagentFinalizationPolicy.prompt)
    }

    @MainActor
    func testMLXOnePassPreservesStructuredCallsAndMissingStopWithoutDispatch() async throws {
        let engine = makeEngine(architecture: "qwen3_5")
        let call = try XCTUnwrap(GGUFToolProtocol.calls(in: Self.callEnvelope).first)
        engine._installMLXFullHistoryTestingRuntime { _, _, _ in
            AsyncThrowingStream { continuation in
                continuation.yield(.chunk("Inspecting the file."))
                continuation.yield(.toolCall(call))
                continuation.finish()
            }
        }
        let backend = makeMLX(engine: engine, settings: ChatGenerationSettings(thread: ChatThread()))
        let adapter = backend.adapter
        let result = try await adapter.generate(request())
        await adapter.finishPass(false)
        XCTAssertEqual(result.stop, .missing)
        XCTAssertEqual(result.calls.count, 1)
        XCTAssertEqual(result.calls.first, call)
        XCTAssertEqual(result.transcriptText, "Inspecting the file.")
        XCTAssertEqual(result.visibleText, "Inspecting the file.")

        try await adapter.apply(.assistantPass(result))
        try await adapter.apply(.toolRequest(call, generatedInPass: true))
        try await adapter.apply(.toolResponse(call, IsolatedSubagentFinalizationPolicy.declinedToolObservation))
        let next = backend.preparedPass(for: request())
        XCTAssertEqual(next.messages.count, 3, "Generated calls belong to one structured assistant batch")
        XCTAssertEqual(next.messages[1].content, "Inspecting the file.")
        XCTAssertEqual(next.messages[2].content, IsolatedSubagentFinalizationPolicy.declinedToolObservation)
    }

    @MainActor
    func testGemmaMLXPreservesLiteralSourceAndCarriesThoughtToNextTemplate() async throws {
        let content = "import SwiftUI, Foundation\nlet title = \"Привет: {мир}, друзья\"\nlet values = [\"one\": 1, \"two\": 2]\n"
        let raw = "<|channel>thought\nWrite the exact source.<channel|>"
            + #"<|tool_call>call:write_file{path: <|"|>Sources/App.swift<|"|>, content: <|"|>"#
            + content + #"<|"|>}<tool_call|>"#
        let engine = makeEngine(architecture: "gemma4")
        installMLXChunks(raw, engine: engine)
        let backend = makeMLX(engine: engine, settings: ChatGenerationSettings(thread: ChatThread()),
                              tools: AgentToolbox.toolSpecs)
        let adapter = backend.adapter
        let result = try await adapter.generate(request())
        await adapter.finishPass(false)

        XCTAssertEqual(result.stop, .stop)
        XCTAssertFalse(result.malformedToolIntent)
        XCTAssertEqual(result.calls.count, 1)
        let call = try XCTUnwrap(result.calls.first)
        XCTAssertEqual(call.function.name, "write_file")
        XCTAssertEqual(call.function.arguments, ["path": .string("Sources/App.swift"), "content": .string(content)])
        XCTAssertEqual(result.answerText, "")
        XCTAssertEqual(result.reasoningText, "Write the exact source.")
        XCTAssertFalse(result.visibleText.contains("<|tool_call>"))
        XCTAssertFalse(result.visibleText.contains("<tool_call|>"))

        try await adapter.apply(.assistantPass(result))
        try await adapter.apply(.toolRequest(call, generatedInPass: true))
        try await adapter.apply(.toolResponse(call, "Created Sources/App.swift"))
        let next = backend.preparedPass(for: request())
        let messages = try XCTUnwrap(ToolTurnReasoningCarrier.templateMessages(next.messages))
        XCTAssertEqual(messages.count, 3)
        XCTAssertEqual(messages[1]["reasoning_content"] as? String, "Write the exact source.")
        XCTAssertEqual(messages[1]["content"] as? String, "")
        XCTAssertNotNil(messages[1]["tool_calls"])
        XCTAssertEqual(messages[2]["tool_call_id"] as? String, call.id)
    }

    @MainActor
    func testGemmaMLXKeepsNestedTypesAndAppliesToolSchemaToTextNumbers() async throws {
        let properties: [String: any Sendable] = [
            "options": ["type": "object"], "count": ["type": "integer"],
            "ratio": ["type": "number"], "enabled": ["type": "boolean"],
        ]
        let parameters: [String: any Sendable] = ["type": "object", "properties": properties,
            "required": ["options", "count", "ratio", "enabled"]]
        let function: [String: any Sendable] = ["name": "inspect", "parameters": parameters]
        let tool: ToolSpec = [
            "type": "function",
            "function": function,
        ]
        let raw = #"<|tool_call>call:inspect{options:{items:[{label:<|"|>a,b:c{} Кириллица<|"|>,score:2.5},false,7],flags:{ready:true,missing:null}},count:<|"|>12<|"|>,ratio:<|"|>0.75<|"|>,enabled:<|"|>true<|"|>}<tool_call|>"#
        let engine = makeEngine(architecture: "gemma4_unified")
        installMLXChunks(raw, engine: engine)
        let backend = makeMLX(engine: engine, settings: ChatGenerationSettings(thread: ChatThread()), tools: [tool])
        let result = try await backend.adapter.generate(request())
        await backend.adapter.finishPass(false)

        XCTAssertFalse(result.malformedToolIntent)
        let call = try XCTUnwrap(result.calls.first)
        XCTAssertEqual(result.calls.count, 1)
        XCTAssertEqual(call.function.arguments, [
            "options": .object([
                "items": .array([.object(["label": .string("a,b:c{} Кириллица"), "score": .double(2.5)]), .bool(false), .int(7)]),
                "flags": .object(["ready": .bool(true), "missing": .null]),
            ]),
            "count": .int(12), "ratio": .double(0.75), "enabled": .bool(true),
        ])
        XCTAssertEqual(result.visibleText, "")
        XCTAssertEqual(result.answerText, "")
    }

    @MainActor
    func testGemmaMLXReturnsTwoCallsFromOneFragmentedTurn() async throws {
        let raw = #"<|tool_call>call:read_file{path:<|"|>first,one.swift<|"|>}<tool_call|>"#
            + "\n" + #"<|tool_call>call:read_file{path:<|"|>второй.swift<|"|>}<tool_call|>"#
        let engine = makeEngine(architecture: "gemma4_text")
        installMLXChunks(raw, engine: engine)
        let backend = makeMLX(engine: engine, settings: ChatGenerationSettings(thread: ChatThread()))
        let result = try await backend.adapter.generate(request())
        await backend.adapter.finishPass(false)

        XCTAssertFalse(result.malformedToolIntent)
        XCTAssertEqual(result.calls.map(\.function.name), ["read_file", "read_file"])
        XCTAssertEqual(result.calls.map(\.function.arguments), [
            ["path": .string("first,one.swift")], ["path": .string("второй.swift")],
        ])
        XCTAssertEqual(result.visibleText, "")
        XCTAssertEqual(result.answerText, "")
    }

    @MainActor
    func testGemmaMLXPreservesProseBeforeCallExactly() async throws {
        let prose = "  I'll inspect the model now.\n\n"
        let raw = prose + #"<|tool_call>call:read_file{path:<|"|>main.swift<|"|>}<tool_call|>"#
        let engine = makeEngine(architecture: "gemma4")
        installMLXChunks(raw, engine: engine)
        let backend = makeMLX(engine: engine, settings: ChatGenerationSettings(thread: ChatThread()))
        let result = try await backend.adapter.generate(request())
        await backend.adapter.finishPass(false)

        XCTAssertEqual(result.stop, .stop)
        XCTAssertFalse(result.malformedToolIntent)
        XCTAssertEqual(result.calls.count, 1)
        XCTAssertEqual(result.calls.first?.function.arguments, ["path": .string("main.swift")])
        XCTAssertEqual(result.transcriptText, prose)
        XCTAssertEqual(result.visibleText, prose)
        XCTAssertEqual(result.answerText, prose)
    }

    @MainActor
    func testGemmaMLXPreservesThoughtAndProseBeforeCallInNextTemplate() async throws {
        let prose = "\n  I'll inspect the model now.\n"
        let raw = "<|channel>thought\nRead the existing source first.<channel|>" + prose
            + #"<|tool_call>call:read_file{path:<|"|>main.swift<|"|>}<tool_call|>"#
        let engine = makeEngine(architecture: "gemma4")
        installMLXChunks(raw, engine: engine)
        let backend = makeMLX(engine: engine, settings: ChatGenerationSettings(thread: ChatThread()))
        let adapter = backend.adapter
        let result = try await adapter.generate(request())
        await adapter.finishPass(false)

        XCTAssertFalse(result.malformedToolIntent)
        XCTAssertEqual(result.calls.count, 1)
        XCTAssertEqual(result.transcriptText, prose)
        XCTAssertEqual(result.visibleText, prose)
        XCTAssertEqual(result.answerText, prose)
        XCTAssertEqual(result.reasoningText, "Read the existing source first.")
        let call = try XCTUnwrap(result.calls.first)
        try await adapter.apply(.assistantPass(result))
        try await adapter.apply(.toolRequest(call, generatedInPass: true))
        try await adapter.apply(.toolResponse(call, "Existing source"))
        let next = backend.preparedPass(for: request())
        let messages = try XCTUnwrap(ToolTurnReasoningCarrier.templateMessages(next.messages))
        XCTAssertEqual(messages[1]["reasoning_content"] as? String, "Read the existing source first.")
        XCTAssertEqual(messages[1]["content"] as? String, prose)
        XCTAssertEqual(messages[2]["tool_call_id"] as? String, call.id)
    }

    @MainActor
    func testGemmaMLXGeneratedCallExceedingStoredInputLimitIsAcceptedIntact() async throws {
        let prefix = #"<|tool_call>call:write_file{path:<|"|>main.swift<|"|>,content:<|"|>"#
        let content = String(repeating: "x", count: GemmaToolProtocol.maximumBytes + 1)
        let engine = makeEngine(architecture: "gemma4")
        engine._installMLXFullHistoryTestingRuntime { _, _, _ in
            AsyncThrowingStream { continuation in
                continuation.yield(.chunk(prefix))
                continuation.yield(.chunk(content))
                continuation.yield(.chunk(#"<|"|>}<tool_call|>"#))
                continuation.yield(.info(GenerateCompletionInfo(
                    promptTokenCount: 12, generationTokenCount: 7,
                    promptTime: 0.01, generationTime: 0.01, stopReason: .stop
                )))
                continuation.finish()
            }
        }
        let backend = makeMLX(engine: engine, settings: ChatGenerationSettings(thread: ChatThread()),
                              tools: AgentToolbox.toolSpecs)
        let result = try await backend.adapter.generate(request())
        await backend.adapter.finishPass(false)

        XCTAssertEqual(result.stop, .stop)
        XCTAssertFalse(result.malformedToolIntent)
        XCTAssertEqual(result.calls.count, 1)
        XCTAssertEqual(result.calls.first?.function.name, "write_file")
        XCTAssertEqual(result.calls.first?.function.arguments["content"], .string(content))
        XCTAssertEqual(result.transcriptText, "")
        XCTAssertEqual(result.visibleText, "")
        XCTAssertEqual(result.answerText, "")
        XCTAssertNil(result.malformedToolCorrection)

        let call = try XCTUnwrap(result.calls.first)
        try await backend.adapter.apply(.assistantPass(result))
        try await backend.adapter.apply(.toolRequest(call, generatedInPass: true))
        try await backend.adapter.apply(.toolResponse(call, "OK: wrote content"))
        let messages = DefaultMessageGenerator().generate(messages: backend.preparedPass(for: request()).messages)
        let calls = try XCTUnwrap(messages[1]["tool_calls"] as? [[String: Any]])
        let function = try XCTUnwrap(calls.first?["function"] as? [String: Any])
        let arguments = try XCTUnwrap(function["arguments"] as? [String: Any])
        XCTAssertEqual(arguments["content"] as? String, content)
    }

    @MainActor
    func testGemmaMLXUnexpectedParsedCallRejectsPassAndDrainsCompletion() async throws {
        let call = try XCTUnwrap(GGUFToolProtocol.calls(in: Self.callEnvelope).first)
        let raw = #"<|tool_call>call:read_file{path:<|"|>main.swift<|"|>}<tool_call|>"#
        let engine = makeEngine(architecture: "gemma4")
        engine._installMLXFullHistoryTestingRuntime { _, _, _ in
            AsyncThrowingStream { continuation in
                continuation.yield(.toolCall(call))
                continuation.yield(.chunk(raw))
                continuation.yield(.info(GenerateCompletionInfo(
                    promptTokenCount: 12, generationTokenCount: 7,
                    promptTime: 0.01, generationTime: 0.01, stopReason: .stop
                )))
                continuation.finish()
            }
        }
        let backend = makeMLX(engine: engine, settings: ChatGenerationSettings(thread: ChatThread()))
        let result = try await backend.adapter.generate(request())
        await backend.adapter.finishPass(false)

        XCTAssertEqual(result.stop, .stop, "An unexpected parsed event must not interrupt generation cleanup")
        XCTAssertTrue(result.malformedToolIntent)
        XCTAssertTrue(result.calls.isEmpty, "Neither the upstream event nor the later raw call can escape a malformed pass")
        XCTAssertEqual(result.transcriptText, raw)
        XCTAssertEqual(result.visibleText, "")
        XCTAssertEqual(result.answerText, "")
    }

    @MainActor
    func testGemmaMLXUnquotedStringsStayUndispatchedWithSpecificCorrection() async throws {
        let raw = #"<|tool_call>call:write_file{path:<|"|>Sources/App.swift<|"|>,content:import SwiftUI, Foundation}<tool_call|>"#
        let engine = makeEngine(architecture: "gemma4")
        installMLXChunks(raw, engine: engine)
        let backend = makeMLX(engine: engine, settings: ChatGenerationSettings(thread: ChatThread()),
                              tools: AgentToolbox.toolSpecs)
        let result = try await backend.adapter.generate(request())
        await backend.adapter.finishPass(false)

        XCTAssertTrue(result.calls.isEmpty)
        XCTAssertTrue(result.malformedToolIntent)
        XCTAssertEqual(result.transcriptText, raw)
        XCTAssertEqual(result.visibleText, "")
        XCTAssertEqual(result.answerText, "")
        for isChild in [false, true] {
            let correction = AgentTurnDriver.malformedPrompt(isChild: isChild, output: result.transcriptText)
            XCTAssertTrue(correction.contains("<|tool_call>"))
            XCTAssertTrue(correction.contains(GemmaToolProtocol.stringMarker))
            XCTAssertTrue(correction.contains("literal"))
            XCTAssertFalse(correction.contains("valid JSON arguments"))
        }
    }

    @MainActor
    func testGGUFMalformedPassKeepsExactRawEvidenceForCorrection() async throws {
        let raw = "<think>hidden</think>\n<llmini_tool_call>{broken}</llmini_tool_call>"
        let engine = makeEngine()
        engine._installGGUFTestingRuntime { _, _, _, _ in
            AsyncThrowingStream { continuation in
                continuation.yield(.chunk(raw))
                continuation.finish()
            }
        }
        let backend = try makeGGUF(engine: engine, settings: ChatGenerationSettings(thread: ChatThread()))
        let adapter = backend.adapter
        let result = try await adapter.generate(request())
        await adapter.finishPass(false)
        XCTAssertTrue(result.calls.isEmpty)
        XCTAssertTrue(result.malformedToolIntent)
        XCTAssertEqual(result.stop, .missing)
        XCTAssertEqual(result.transcriptText, raw)
        XCTAssertTrue(result.failureDetail?.contains("answerBytes=0") == true,
                      "Malformed protocol output cannot supply a final-answer diagnostic")
        try await adapter.apply(.assistantPass(result))
        try await adapter.apply(.instruction("Correct the envelope"))
        let next = backend.preparedPass(for: request())
        XCTAssertEqual(next.messages.count, 4)
        XCTAssertEqual(next.messages[2].content, raw)
        XCTAssertEqual(next.messages.last?.role, "user")
        XCTAssertEqual(next.messages.last?.content, "Correct the envelope")
    }

    @MainActor
    func testMLXCancelledCompletionRemainsDistinctFromUsefulText() async throws {
        let engine = makeEngine()
        engine._installMLXFullHistoryTestingRuntime { _, _, _ in
            AsyncThrowingStream { continuation in
                continuation.yield(.chunk("Partial visible answer"))
                continuation.yield(.info(GenerateCompletionInfo(
                    promptTokenCount: 7, generationTokenCount: 3,
                    promptTime: 0.01, generationTime: 0.01, stopReason: .cancelled
                )))
                continuation.finish()
            }
        }
        let backend = makeMLX(engine: engine, settings: ChatGenerationSettings(thread: ChatThread()))
        let adapter = backend.adapter
        let result = try await adapter.generate(request(terminal: true, direct: true))
        await adapter.finishPass(true)
        XCTAssertEqual(result.stop, .cancelled)
        XCTAssertEqual(result.answerText, "Partial visible answer")
        XCTAssertTrue(result.failureDetail?.contains("stop=cancelled") == true)
        XCTAssertTrue(result.failureDetail?.contains("prompt=7 generated=3") == true)
    }

    @MainActor
    func testGGUFLengthPreservesRawBytesAndSeparateVisibleAnswer() async throws {
        let raw = "<think>Private reasoning</think>\nUseful bounded conclusion"
        let engine = makeEngine()
        engine._installGGUFTestingRuntime { _, _, _, _ in
            AsyncThrowingStream { continuation in
                continuation.yield(.chunk(raw))
                continuation.yield(.info(GGUFGenerationInfo(
                    promptTokenCount: 9, generationTokenCount: 5,
                    tokensPerSecond: 10, stopReason: .length
                )))
                continuation.finish()
            }
        }
        let backend = try makeGGUF(engine: engine, settings: ChatGenerationSettings(thread: ChatThread()))
        let adapter = backend.adapter
        let result = try await adapter.generate(request(terminal: true, direct: true))
        await adapter.finishPass(false)
        XCTAssertEqual(result.stop, .length)
        XCTAssertEqual(result.transcriptText, raw)
        XCTAssertEqual(result.answerText, "Useful bounded conclusion")
        XCTAssertTrue(result.failureDetail?.contains("stop=length prompt=9 generated=5") == true)
        XCTAssertFalse(result.malformedToolIntent)
    }

    @MainActor
    func testChildDriverNudgesReasoningOnlyPassWithUnchangedToolsAndSystem() async throws {
        let script = TextPasses([
            "<think>Only private analysis, with no user-visible answer.</think>",
            "<think>Internal terminal reasoning.</think>\nThe final conclusion.",
        ])
        let engine = makeEngine()
        engine._installMLXFullHistoryTestingRuntime { _, _, _ in
            let output = try await script.next()
            return AsyncThrowingStream { continuation in
                continuation.yield(.chunk(output))
                continuation.yield(.info(GenerateCompletionInfo(
                    promptTokenCount: 4, generationTokenCount: 3,
                    promptTime: 0.01, generationTime: 0.01, stopReason: .stop
                )))
                continuation.finish()
            }
        }
        let backend = makeMLX(engine: engine, settings: ChatGenerationSettings(thread: ChatThread()))
        let result = try await AgentTurnDriver.run(
            profile: .child(stepLimit: 2), adapter: backend.adapter,
            authority: .init(dispatch: { _ in
                XCTFail("The reasoning-only child did not request any tool")
                throw SubagentRuntimeError.noFinalResult
            })
        )
        XCTAssertEqual(result, "The final conclusion.")
        let count = await script.count
        XCTAssertEqual(count, 2)
        let rendered = backend.preparedPass(for: request())
        XCTAssertEqual(rendered.messages.count, 3)
        XCTAssertEqual(rendered.messages[1].content, "<think>Only private analysis, with no user-visible answer.</think>")
        XCTAssertEqual(rendered.messages.last?.role, .user)
        XCTAssertEqual(rendered.messages.last?.content, AgentTurnDriver.continuationNudge)
        XCTAssertEqual(rendered.tools.count, 1)
        XCTAssertEqual(rendered.system, "Child instructions")
    }

    @MainActor
    func testGemmaChildUsesNativeCallsAndMatchedHistoryThenToolFreeFinalization() async throws {
        let raw = #"<|tool_call>call:read_file{path:<|"|>main.swift<|"|>}<tool_call|>"#
        let engine = makeEngine(architecture: "gemma4")
        engine._installGGUFTestingRuntime(promptFamily: .gemmaTools) { messages, _, _, _ in
            XCTAssertTrue(messages[0].content.contains("native Gemma tool declarations"))
            XCTAssertFalse(messages[0].content.contains("<llmini_tool_call>"))
            return AsyncThrowingStream { continuation in
                continuation.yield(.chunk("<|channel>thought\nInspect the file.<channel|>"))
                continuation.yield(.chunk(raw))
                continuation.yield(.info(.init(promptTokenCount: 12, generationTokenCount: 7,
                    tokensPerSecond: 10, stopReason: .stop)))
                continuation.finish()
            }
        }
        let backend = try makeGGUF(engine: engine, settings: ChatGenerationSettings(thread: ChatThread()))
        let adapter = backend.adapter
        let result = try await adapter.generate(request())
        await adapter.finishPass(false)
        XCTAssertFalse(result.malformedToolIntent)
        XCTAssertEqual(result.calls.count, 1)
        let call = try XCTUnwrap(result.calls.first)
        XCTAssertEqual(call.function.name, "read_file")
        XCTAssertEqual(call.function.arguments, ["path": .string("main.swift")])
        XCTAssertEqual(result.answerText, "")
        try await adapter.apply(.assistantPass(result))
        try await adapter.apply(.toolRequest(call, generatedInPass: true))
        try await adapter.apply(.toolResponse(call, "Actual file evidence"))
        let next = backend.preparedPass(for: request())
        let prompt = try GemmaToolProtocol.formattedPrompt(messages: next.messages, options: .init(
            reasoningStrength: .none, tools: next.toolPrompt))
        XCTAssertTrue(prompt.contains("<|tool>declaration:read_file"))
        XCTAssertTrue(prompt.contains(raw + #"<|tool_response>response:read_file{value:<|"|>Actual file evidence<|"|>}<tool_response|>"#))
        XCTAssertFalse(prompt.contains("<atem:"))
        let terminal = backend.preparedPass(for: request(terminal: true, direct: true))
        XCTAssertNil(terminal.toolPrompt)
        XCTAssertFalse(terminal.messages[0].content.contains("native Gemma tool declarations"))
        let finalPrompt = try GemmaToolProtocol.formattedPrompt(messages: terminal.messages, options: .init(
            reasoningStrength: terminal.reasoningStrength, tools: terminal.toolPrompt, finalAnswerOnly: terminal.finalAnswerOnly))
        XCTAssertFalse(finalPrompt.contains("<|tool>declaration:"))
        XCTAssertTrue(finalPrompt.contains("Actual file evidence"))
    }

    @MainActor
    func testGGUFProseThoughtAndCallsReachNextTemplateOnce() async throws {
        let thought = "All steps done, tests green, and code committed."
        let prose = "I created the package, built and tested it, and committed the source."
        let raw = "<|channel>thought\n" + thought + "<channel|>" + prose + "\n\n"
            + #"<|tool_call>call:read_file{path:<|"|>Package.swift<|"|>}<tool_call|>"#
            + #"<|tool_call>call:read_file{path:<|"|>README.md<|"|>}<tool_call|>"#
        let engine = makeEngine(architecture: "gemma4")
        engine._installGGUFTestingRuntime(promptFamily: .gemmaTools) { _, _, _, _ in
            AsyncThrowingStream { continuation in
                continuation.yield(.chunk(raw))
                continuation.yield(.info(.init(promptTokenCount: 12, generationTokenCount: 7,
                    tokensPerSecond: 10, stopReason: .stop)))
                continuation.finish()
            }
        }
        let backend = try makeGGUF(engine: engine, settings: ChatGenerationSettings(thread: ChatThread()))
        let adapter = backend.adapter
        let result = try await adapter.generate(request())
        await adapter.finishPass(false)
        XCTAssertEqual(result.calls.count, 2)
        XCTAssertFalse(result.malformedToolIntent)
        try await adapter.apply(.assistantPass(result))
        for (index, parsed) in result.calls.enumerated() {
            let call = ToolCall(function: parsed.function, id: "call-\(index)")
            try await adapter.apply(.toolRequest(call, generatedInPass: true))
            try await adapter.apply(.toolResponse(call, "result-\(index)"))
        }
        let messages = backend.preparedPass(for: request()).messages
        let rendered = GGUFChatMessage.templateMessages(messages, fields: ["reasoning_content"])
        XCTAssertEqual(rendered.count, 6)
        XCTAssertEqual(rendered[2]["content"] as? String, prose)
        XCTAssertEqual(rendered[2]["reasoning_content"] as? String, thought)
        XCTAssertNotNil(rendered[2]["tool_calls"])
        XCTAssertEqual(rendered[3]["tool_call_id"] as? String, "call-0")
        XCTAssertEqual(rendered[4]["content"] as? String, "")
        XCTAssertNil(rendered[4]["reasoning_content"])
        XCTAssertNotNil(rendered[4]["tool_calls"])
        XCTAssertEqual(rendered[5]["tool_call_id"] as? String, "call-1")
        XCTAssertFalse(messages[2].nativeContent?.contains("<|tool_call>") ?? true)
    }

    func testGGUFProseExtractionUsesAllAcceptedProtocolsAndSkipsThoughtExamples() {
        let envelopes = [
            Self.callEnvelope,
            #"<llmmini_tool_calls>[{"name":"read_file","arguments":{"path":"main.swift"}}]</llmmini_tool_calls>"#,
            #"<atem:function_calls><atem:invoke name="read_file"></atem:invoke></atem:function_calls>"#,
            #"<tool_call><function=read_file>{"path":"main.swift"}</function></tool_call>"#,
        ]
        for envelope in envelopes {
            let raw = "<think>An example <tool_call> stays in thought.</think>Verified source.\n" + envelope
            XCTAssertEqual(GGUFToolProtocol.proseBeforeCalls(in: raw), "Verified source.")
        }
        let literalSource = #"Verified source.<tool_call>{"name":"write_file","arguments":{"content":"<think>literal</think>"}}</tool_call>"#
        XCTAssertEqual(GGUFToolProtocol.proseBeforeCalls(in: literalSource), "Verified source.")
    }

    @MainActor
    func testGemmaChildRejectsPartialMalformedCallsAndDoesNotExposeNativeThoughts() async throws {
        let cases: [(String, Bool, String)] = [
            (#"<|tool_call>call:read_file{path:<|"|>main.swift<|"|>}<tool_call|><|tool_call>call:read_file{broken:}<tool_call|>"#, true, ""),
            ("<|channel>thought\nPrivate chain<channel|>Useful conclusion", false, "Useful conclusion"),
            ("<|channel>thought\nPrivate incomplete chain", false, ""),
        ]
        for (raw, malformed, answer) in cases {
            let engine = makeEngine(architecture: "gemma4")
            engine._installGGUFTestingRuntime(promptFamily: .gemmaTools) { _, _, _, _ in
                AsyncThrowingStream { continuation in
                    continuation.yield(.chunk(raw)); continuation.finish()
                }
            }
            let backend = try makeGGUF(engine: engine, settings: ChatGenerationSettings(thread: ChatThread()))
            let result = try await backend.adapter.generate(request())
            await backend.adapter.finishPass(false)
            XCTAssertTrue(result.calls.isEmpty)
            XCTAssertEqual(result.malformedToolIntent, malformed)
            XCTAssertEqual(result.answerText, answer)
            XCTAssertFalse(result.visibleText.contains("Private"))
        }
    }

    @MainActor
    func testGemmaChildDisabledThinkingKeepsNativePromptOutOfThinkingMode() throws {
        let engine = makeEngine(architecture: "gemma4")
        engine._installGGUFTestingRuntime(promptFamily: .gemmaTools) { _, _, _, _ in
            AsyncThrowingStream { $0.finish() }
        }
        let backend = try IsolatedGGUFAgentTurnAdapter(
            task: "Inspect", system: "Policy", tools: [Self.tool],
            generationSettings: ChatGenerationSettings(thread: ChatThread()),
            thinkingEnabled: false, reasoningStrength: .high, maximumOutputTokens: 128,
            engine: engine)
        let pass = backend.preparedPass(for: request())
        XCTAssertEqual(pass.reasoningStrength, .none)
        let prompt = try GemmaToolProtocol.formattedPrompt(messages: pass.messages, options: .init(
            reasoningStrength: pass.reasoningStrength, tools: pass.toolPrompt))
        XCTAssertFalse(prompt.contains("<|think|>"))
        XCTAssertTrue(prompt.hasSuffix("<|channel>thought\n<channel|>"))
    }

    @MainActor
    func testInterleavedMLXChildCarriesImplicitThoughtWithToolCall() async throws {
        for architecture in ["qwen3_5", "qwen3_5_moe"] {
            let engine = makeEngine(architecture: architecture)
            let call = ToolCall(function: .init(name: "read_file", arguments: ["path": .string("main.swift")]), id: "c1")
            engine._installMLXFullHistoryTestingRuntime { _, _, _ in
                AsyncThrowingStream { continuation in
                    continuation.yield(.chunk("Read the source first.</think>"))
                    continuation.yield(.toolCall(call))
                    continuation.finish()
                }
            }
            let backend = makeMLX(engine: engine, settings: ChatGenerationSettings(thread: ChatThread()))
            let adapter = backend.adapter
            let result = try await adapter.generate(request())
            await adapter.finishPass(false)
            XCTAssertEqual(result.reasoningText, "Read the source first.")
            try await adapter.apply(.assistantPass(result))
            try await adapter.apply(.toolRequest(call, generatedInPass: true))
            try await adapter.apply(.toolResponse(call, "let value = 1"))
            let raw = try XCTUnwrap(ToolTurnReasoningCarrier.templateMessages(backend.preparedPass(for: request()).messages))
            XCTAssertEqual(raw[1]["reasoning_content"] as? String, "Read the source first.")
            XCTAssertEqual(raw[1]["content"] as? String, "")
        }
    }

    @MainActor
    func testGGUFChildForwardsEverySamplingValue() async throws {
        let engine = makeEngine()
        engine._installGGUFTestingRuntime { _, _, _, _ in AsyncThrowingStream { $0.yield(.chunk("Fixture answer.")); $0.finish() } }
        let thread = ChatThread(); thread.samplingStyleChoiceStorage = "custom"
        thread.temperature = 0.85; thread.topP = 0.95; thread.topK = 20
        thread.minP = 0.23; thread.repetitionPenalty = 1.1; thread.presencePenalty = 0.7
        let settings = ChatGenerationSettings(thread: thread)
        let backend = try makeGGUF(engine: engine, settings: settings)
        _ = try await backend.adapter.generate(request())
        await backend.adapter.finishPass(false)
        XCTAssertEqual(engine.lastGGUFPassSampling, AgentPassSampling(GenerationPolicy.parameters(for: settings)))
        await engine.unload()
    }

    @MainActor
    func testGGUFChildRetainsThoughtAndStructuredCallResult() async throws {
        let engine = makeEngine(architecture: "qwen3_5_moe")
        let backend = try IsolatedGGUFAgentTurnAdapter(task: "Inspect", system: "Policy", tools: [Self.tool],
            generationSettings: ChatGenerationSettings(thread: ChatThread()), thinkingEnabled: true,
            reasoningStrength: .high, maximumOutputTokens: 128, engine: engine)
        let call = ToolCall(function: .init(name: "read_file", arguments: ["path": .string("main.swift")]), id: "c1")
        let adapter = backend.adapter
        try await adapter.apply(.assistantPass(.init(calls: [call], transcriptText: "plan</think>",
            visibleText: "", answerText: "", stop: .stop)))
        try await adapter.apply(.toolRequest(call, generatedInPass: true))
        try await adapter.apply(.toolResponse(call, "source"))
        let messages = backend.preparedPass(for: request()).messages
        let raw = GGUFChatMessage.templateMessages(messages, fields: ["reasoning_content"])
        XCTAssertEqual(raw[2]["reasoning_content"] as? String, "plan")
        XCTAssertNotNil(raw[2]["tool_calls"])
        XCTAssertEqual(raw[3]["tool_call_id"] as? String, "c1")
        XCTAssertEqual(raw[3]["content"] as? String, "source")
    }

    private func request(terminal: Bool = false, direct: Bool = false) -> AgentTurnPassRequest {
        AgentTurnPassRequest(
            finalizing: direct, terminalPass: terminal, directAnswer: direct,
            reasoningDisabled: direct, reasoningRecovery: false,
            councilFinalization: false, overviewFinalization: false,
            continuesResponse: false, passIndex: 1
        )
    }

    @MainActor
    private func makeMLX(engine: LLMEngine, settings: ChatGenerationSettings,
                         maximumOutputTokens: Int? = nil, tools: [ToolSpec]? = nil) -> IsolatedMLXAgentTurnAdapter {
        IsolatedMLXAgentTurnAdapter(
            task: "Inspect main.swift", system: "Child instructions", tools: tools ?? [Self.tool],
            generationSettings: settings, thinkingEnabled: true, reasoningStrength: .high,
            maximumOutputTokens: maximumOutputTokens, engine: engine
        )
    }

    @MainActor
    private func installMLXChunks(_ raw: String, engine: LLMEngine) {
        engine._installMLXFullHistoryTestingRuntime { _, _, _ in
            AsyncThrowingStream { continuation in
                for character in raw { continuation.yield(.chunk(String(character))) }
                continuation.yield(.info(GenerateCompletionInfo(
                    promptTokenCount: 12, generationTokenCount: 7,
                    promptTime: 0.01, generationTime: 0.01, stopReason: .stop
                )))
                continuation.finish()
            }
        }
    }

    @MainActor
    private func makeGGUF(engine: LLMEngine, settings: ChatGenerationSettings,
                          maximumOutputTokens: Int? = nil) throws -> IsolatedGGUFAgentTurnAdapter {
        try IsolatedGGUFAgentTurnAdapter(
            task: "Inspect main.swift", system: "Child instructions", tools: [Self.tool],
            generationSettings: settings, thinkingEnabled: true, reasoningStrength: .high,
            maximumOutputTokens: maximumOutputTokens, engine: engine
        )
    }

    @MainActor
    private func makeEngine(architecture: String = "fixture") -> LLMEngine {
        let engine = LLMEngine()
        engine._installLoadedMetadataForTesting(DiscoveredModel(name: "Child adapter fixture", inspection: .init(
            canonicalURL: URL(fileURLWithPath: "/fixture/child-adapter"),
            format: .mlxSafetensors, architecture: architecture, kind: .llm,
            capabilities: .init(toolCalling: .declared), weightLayout: .single("model.safetensors"),
            sizeBytes: 1, incompatibilities: [], preOpensThinking: false,
            directEntryCount: 1, isModelPackage: true
        )), tokensPerSecond: 1, simulatesLoadedContainer: true)
        return engine
    }

    // MARK: N31 review 1 (R5): a child whose next prompt does not fit

    private static let terminalTool: ToolSpec = TerminalToolbox.toolSpecs[0]
    private static func command(_ text: String) -> ToolCall {
        ToolCall(function: .init(name: TerminalToolbox.toolName, arguments: ["command": .string(text)]))
    }
    private static let noise = String(repeating: "noise from the test log\n", count: 120)
    private static func failingRun(_ run: Int) -> String {
        "[exit status 1]\nFailed tests (1):\n- CalcTests/testRun\(run) — boom\n" + noise
    }

    @MainActor
    func testAChildAtAFullContextReducesOlderFailedChecksOnceThenReportsIt() async throws {
        let engine = makeEngine(architecture: "qwen3_5")
        engine._installMLXFullHistoryTestingRuntime { _, _, _ in AsyncThrowingStream { $0.finish() } }
        let backend = makeMLX(engine: engine, settings: ChatGenerationSettings(thread: ChatThread()), tools: [Self.terminalTool])
        let adapter = backend.adapter
        func exchange(_ command: String, _ output: String) async throws {
            let call = Self.command(command)
            try await adapter.apply(.assistantPass(AgentTurnPassResult(calls: [call], transcriptText: "", visibleText: "", stop: .stop)))
            try await adapter.apply(.toolRequest(call, generatedInPass: true))
            try await adapter.apply(.toolResponse(call, output))
        }
        for run in 1...4 { try await exchange("swift test", Self.failingRun(run)) }
        let listing = "[exit status 1]\nls: Missing: No such file or directory\n" + Self.noise
        try await exchange("ls Missing", listing)
        let built = "[exit status 0]\nBuild complete!\n" + Self.noise
        try await exchange("swift build", built)
        let before = backend.preparedPass(for: request()).messages.filter { $0.role == .tool }.map(\.content)

        // Ordinary passes never rewrite history; only a full context does, once.
        let other = try await adapter.recoverContextOverflow(CancellationError())
        XCTAssertFalse(other)
        XCTAssertEqual(backend.preparedPass(for: request()).messages.filter { $0.role == .tool }.map(\.content), before)
        let overflow = ChatContentLimitError.contextWindowExceeded(requiredTokens: 40_000, limit: 32_768)
        let relieved = try await adapter.recoverContextOverflow(overflow)
        XCTAssertTrue(relieved)
        let after = backend.preparedPass(for: request()).messages.filter { $0.role == .tool }.map(\.content)
        XCTAssertEqual(after, [
            "[exit status 1]\nFailed tests (1):\n- CalcTests/testRun1 — boom\n" + AgentCheckDiscipline.reducedMarker,
            "[exit status 1]\nFailed tests (1):\n- CalcTests/testRun2 — boom\n" + AgentCheckDiscipline.reducedMarker,
            Self.failingRun(3), Self.failingRun(4), listing, built,
        ], "The last two failed checks, other commands and passing checks stay whole")
        // A second full context ends the child with its report.
        do {
            _ = try await adapter.recoverContextOverflow(overflow)
            XCTFail("The reduction happens once")
        } catch let stuck as SubagentStuckError {
            guard case .contextFull(let reduced) = stuck else { return XCTFail("\(stuck)") }
            XCTAssertEqual(reduced, 2)
            XCTAssertEqual(stuck.report, "Stuck: the context was full after 2 older failed check outputs were cut to their summaries; the child stopped here.")
        }
    }

    @MainActor
    func testAChildDriverAtAFullContextGoesOnOnceThenEndsWithAReport() async throws {
        actor Passes {
            var count = 0
            func next() -> Int { count += 1; return count }
        }
        for (limit, finishes, cut) in [(9_000, true, 2), (8_000, false, 1)] {
            let engine = makeEngine(architecture: "qwen3_5")
            let passes = Passes()
            engine._installMLXFullHistoryTestingRuntime(preflight: { messages, _ in
                let bytes = messages.reduce(0) { $0 + $1.content.utf8.count }
                if bytes > limit { throw ChatContentLimitError.contextWindowExceeded(requiredTokens: bytes, limit: limit) }
                return 10
            }) { _, _, _ in
                let pass = await passes.next()
                return AsyncThrowingStream { continuation in
                    if pass <= 4 { continuation.yield(.toolCall(Self.command("swift test"))) }
                    else { continuation.yield(.chunk("The tests still fail at testRun4.")) }
                    continuation.yield(.info(GenerateCompletionInfo(promptTokenCount: 4, generationTokenCount: 3,
                        promptTime: 0.01, generationTime: 0.01, stopReason: .stop)))
                    continuation.finish()
                }
            }
            let backend = makeMLX(engine: engine, settings: ChatGenerationSettings(thread: ChatThread()), tools: [Self.terminalTool])
            let outputs = Passes()
            do {
                let answer = try await AgentTurnDriver.run(profile: .child(stepLimit: 8), adapter: backend.adapter,
                    authority: .init(dispatch: { _ in Self.failingRun(await outputs.next()) }))
                XCTAssertTrue(finishes, "limit \(limit)")
                XCTAssertEqual(answer, "The tests still fail at testRun4.")
                let tools = backend.preparedPass(for: request()).messages.filter { $0.role == .tool }.map(\.content)
                XCTAssertEqual(tools.filter { $0.hasSuffix(AgentCheckDiscipline.reducedMarker) }.count, cut)
            } catch let stuck as SubagentStuckError {
                XCTAssertFalse(finishes, "limit \(limit): \(stuck)")
                guard case .contextFull(let reduced) = stuck else { return XCTFail("\(stuck)") }
                XCTAssertEqual(reduced, cut, "limit \(limit)")
            }
        }
    }
}
