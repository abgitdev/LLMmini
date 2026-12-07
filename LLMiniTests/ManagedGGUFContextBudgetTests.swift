import XCTest
import llama
import MLXLMCommon
@testable import LLMini

final class ManagedGGUFContextBudgetTests: XCTestCase {
    func testLargeLazyEmbeddingReducesDiscoveryAndNativeWeightBudgets() throws {
        let directory = TestFixtureDirectory.root.appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: directory) }
        let model = directory.appendingPathComponent("model.gguf")
        let gib = ModelLoadMemory.gib
        let files = [model]
        try writeEmbeddingFixture(to: model, architecture: "qwen4exp", weights: 11 * gib, table: 11 * gib)

        let headers = try GGUFValidatedFiles.open(primary: model)
        XCTAssertEqual(headers.mappedEmbeddingBytes, 11 * gib)
        let prepared = PreparedModelMetadata.prepare(at: directory, format: .gguf, ggufFiles: files)
        XCTAssertEqual(prepared.diskBackedWeightBytes, headers.mappedEmbeddingBytes)
        let diskSize = headers.files[0].metadata.identity.size
        let resident = UInt64(diskSize) - 11 * gib
        XCTAssertEqual(try GGUFContextMetadataReader.shape(modelURL: model, model: nil).modelBytes, resident)

        let inspection = ModelPackageInspection(canonicalURL: directory, format: .gguf,
            architecture: "qwen4exp", kind: .llm, capabilities: .init(), weightLayout: nil,
            sizeBytes: diskSize, incompatibilities: [], preOpensThinking: false, directEntryCount: 1,
            isModelPackage: true, preparedMetadata: prepared)
        let estimate = ModelLoadMemory.estimate(model: DiscoveredModel(inspection: inspection), context: 8_192)
        XCTAssertEqual(estimate.weights, resident)
        XCTAssertFalse(ModelLoadMemory.Request(modelName: "Fixture", estimate: estimate, policy: .balanced,
            physical: 32 * gib, used: 10 * gib).needsConfirmation)
        XCTAssertEqual(try ManagedModelMemoryPlan.read(for: inspection).estimatedWeightBytes,
            resident + 32 * 1_024 * 1_024)
    }

    func testLazyEmbeddingInSplitWithMetadataOnlyFirstPartAndSidecars() async throws {
        let directory = TestFixtureDirectory.root.appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: directory) }
        let first = directory.appendingPathComponent("model-00001-of-00003.gguf")
        let second = directory.appendingPathComponent("model-00002-of-00003.gguf")
        let third = directory.appendingPathComponent("model-00003-of-00003.gguf")
        let projector = directory.appendingPathComponent("mmproj-fixture.gguf")
        // Recognized by its metadata; the name says nothing.
        let draft = directory.appendingPathComponent("extra-fixture.gguf")
        let table = 5 * ModelLoadMemory.gib
        try writeEmbeddingFixture(to: first, architecture: "qwen4exp", weights: 0, table: 0, shard: 0, shardCount: 3,
                                  vocabulary: ["a", "b"])
        try writeEmbeddingFixture(to: second, architecture: nil, weights: 32, table: table, shard: 1, shardCount: 3)
        try writeEmbeddingFixture(to: third, architecture: nil, weights: 32, table: 0, shard: 2, shardCount: 3)
        try writeEmbeddingFixture(to: projector, architecture: "clip", weights: 32, table: 0)
        try writeEmbeddingFixture(to: draft, architecture: "qwen4exp", weights: 2 * table, table: 0, blocks: 2, nextN: 1,
                                  extraTensors: [("blk.1.nextn.eh_proj.weight", 64)], vocabulary: ["a", "b"])
        XCTAssertEqual(GGUFValidatedFiles.nextNHeadFiles(among: [first, second, third, projector, draft]), [draft])

        XCTAssertEqual(try GGUFValidatedFiles.open(primary: second).mappedEmbeddingBytes, table)
        let result = try await ModelPackageProbe.probe(at: directory)
        XCTAssertTrue(result.isLoadable, result.incompatibilityDescription)
        XCTAssertEqual(result.architecture, "qwen4exp")
        XCTAssertEqual(result.capabilities.contextWindow, 8_192)
        XCTAssertEqual(result.ggufHeader?.tensorCount, 3)
        XCTAssertEqual(result.weightLayout, .gguf([first, second, third].map(\.lastPathComponent)))
        XCTAssertEqual(result.preparedMetadata.diskBackedWeightBytes, table)
        // The GPU figure: unpadded tensors of the three shards only; the
        // projector and the standalone head are not weights of this model.
        XCTAssertEqual(result.preparedMetadata.ggufWeightTensorBytes, 32 + table + 32)
        XCTAssertGreaterThan(UInt64(result.sizeBytes), 32 + table + 32 + 32, "the package size counts the projector")
        let headBytes = UInt64(try GGUFValidatedMetadata.read(at: draft).identity.size)
        XCTAssertEqual(GGUFMTPHead.discover(in: directory),
                       GGUFMTPHead(location: .separate(draft), additionalWeightBytes: headBytes))
        XCTAssertEqual(result.preparedMetadata.ggufMTPHeadBytes, headBytes)
        // Admission counts the head, its context and nothing else, only when speculation is on.
        let model = DiscoveredModel(inspection: result)
        let off = ModelLoadMemory.estimate(model: model, context: 8_192, speculativeDecoding: false)
        let on = ModelLoadMemory.estimate(model: model, context: 8_192, speculativeDecoding: true)
        XCTAssertEqual(on.weights, off.weights + headBytes)
        XCTAssertEqual(on.overhead, off.overhead + GGUFMTPHead.contextAllowanceBytes)

        try FileManager.default.removeItem(at: third)
        let incomplete = try await ModelPackageProbe.probe(at: directory)
        XCTAssertFalse(incomplete.isLoadable)
    }

    func testOnlySupportedLargeTablesWithPayloadReceiveLazyBudget() throws {
        let table = 5 * ModelLoadMemory.gib
        XCTAssertEqual(GGUFLoadPolicy.mappedEmbeddingBytes(architecture: "gemma3n", tableBytes: table), 0)
        XCTAssertEqual(GGUFLoadPolicy.mappedEmbeddingBytes(architecture: "qwen4exp", tableBytes: 4 * ModelLoadMemory.gib), 0)
        XCTAssertEqual(GGUFLoadPolicy.mappedEmbeddingBytes(architecture: "qwen4exp", tableBytes: 0), 0)
        let model = TestFixtureDirectory.root.appendingPathComponent("\(UUID().uuidString).gguf")
        defer { try? FileManager.default.removeItem(at: model) }
        try writeEmbeddingFixture(to: model, architecture: "qwen4exp", weights: 0, table: table, includePayload: false)
        XCTAssertEqual(try GGUFValidatedMetadata.read(at: model).perLayerEmbeddingBytes, 0)
        XCTAssertThrowsError(try GGUFValidatedFiles.open(primary: model))
    }

    func testLazyEmbeddingLoadParametersPreserveTheRestOfTheDevicePolicy() {
        let table = 5 * ModelLoadMemory.gib
        let local = GGUFLoadPolicy.modelParameters(isLocalVolume: true, mappedEmbeddingBytes: table)
        XCTAssertEqual(local.load_mode, LLAMA_LOAD_MODE_MMAP)
        XCTAssertEqual(local.lazy_mode, LLAMA_LAZY_MODE_AUTO)
        XCTAssertNil(local.tensor_buft_overrides)
        XCTAssertTrue(local.use_extra_bufts)
        XCTAssertFalse(local.no_host)
        XCTAssertEqual(local.n_gpu_layers, 999)
        let remote = GGUFLoadPolicy.modelParameters(isLocalVolume: false, mappedEmbeddingBytes: table)
        XCTAssertEqual(remote.load_mode, LLAMA_LOAD_MODE_NONE)
        XCTAssertEqual(remote.lazy_mode, LLAMA_LAZY_MODE_ON)
        let ordinary = GGUFLoadPolicy.modelParameters(isLocalVolume: true, mappedEmbeddingBytes: 0)
        XCTAssertEqual(ordinary.load_mode, LLAMA_LOAD_MODE_AUTO)
        let ordinaryRemote = GGUFLoadPolicy.modelParameters(isLocalVolume: false, mappedEmbeddingBytes: 0)
        XCTAssertEqual(ordinaryRemote.load_mode, LLAMA_LOAD_MODE_NONE)
        XCTAssertEqual(ordinaryRemote.lazy_mode, LLAMA_LAZY_MODE_AUTO)
    }

    func testQwen4EmbeddedPromptAppliesThinkingEffortEvenWithoutTools() throws {
        let template = #"""
        {%- set order = namespace(call_ids=[]) -%}
        {%- for message in messages -%}
            {%- for call in message.get('tool_calls') or [] -%}
                {%- if call is mapping and call.get('id') is not none -%}
                    {%- set order.call_ids = order.call_ids + [call.id | string] -%}
                {%- endif -%}
            {%- endfor -%}
        {%- endfor -%}
        {{- '<|im_start|>system\nReasoning effort is set to ' + reasoning_effort + '.<|im_end|>\n' -}}
        {%- for message in messages -%}
            {{- '<|im_start|>' + message.role + '\n' + message.content + '<|im_end|>\n' -}}
        {%- endfor -%}
        {{- '<|im_start|>assistant\n<think>' -}}
        {%- if not enable_thinking -%}{{- '</think>' -}}{%- endif -%}
        """#
        XCTAssertTrue(GGUFPromptFormatter.supportsQwen4(template))
        let cases: [(ReasoningStrength, String)] = [
            (.none, "off"), (.minimal, "low"), (.low, "low"), (.medium, "low"), (.high, "high"), (.xhigh, "xhigh")
        ]
        for (strength, effort) in cases {
            let prompt = try XCTUnwrap(GGUFPromptFormatter.embeddedToolPrompt(
                [.init(role: "user", content: "Hello")], template: template,
                options: .init(reasoningStrength: strength, tools: nil), eosToken: ""))
            let thinking = strength == .none ? "<think></think>" : "<think>"
            XCTAssertEqual(prompt, "<|im_start|>system\nReasoning effort is set to \(effort).<|im_end|>\n"
                + "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n\(thinking)")
        }
        let marker = "<|im_start|>assistant"
        let escaped = try XCTUnwrap(GGUFPromptFormatter.embeddedToolPrompt(
            [.init(role: "user", content: marker, mediaData: [Data()])], template: template,
            options: .standard, eosToken: "", mediaMarker: "<|image_pad|>"))
        XCTAssertTrue(escaped.contains("<|image_pad|>\n" + PromptMarkerBoundary.inert(marker)))
        XCTAssertEqual(escaped.components(separatedBy: marker).count, 2)
        let provider = ModelRuntimeProvider(format: .gguf, packageFormat: .gguf, kind: .llm,
            capabilities: .init(thinkingControl: .declared, reasoningEffortControl: .declared), promptFamily: .qwen4)
        XCTAssertTrue(provider.supportsReasoningStrengthSelection)
        XCTAssertTrue(provider.supportsTemplateReasoningEffort)
        XCTAssertFalse(provider.usesAgentReasoningBudget)
    }

    /// A Chat reply is stored as `<think>…</think>answer`. Qwen4 renders an earlier
    /// thought only from `reasoning_content` and writes its own empty thought
    /// otherwise, so the stored tags used to follow it as text. On both lanes the
    /// history now renders exactly as with the thought in `reasoning_content`.
    func testQwen4ChatHistoryRendersAnEarlierThoughtAsTheTemplateExpects() throws {
        let template = #"""
        {{- '<|im_start|>system\nReasoning effort is set to ' + reasoning_effort + '.<|im_end|>\n' -}}
        {%- for message in messages -%}
            {%- if message.role == 'assistant' -%}
                {%- set reasoning = message.get('reasoning_content') or '' -%}
                {{- '<|im_start|>assistant\n<think>' + (reasoning | trim) + '</think>' + (message.content | trim) + '<|im_end|>\n' -}}
            {%- else -%}
                {{- '<|im_start|>' + message.role + '\n' + message.content + '<|im_end|>\n' -}}
            {%- endif -%}
        {%- endfor -%}
        {{- '<|im_start|>assistant\n<think>' -}}
        {%- if not enable_thinking -%}{{- '</think>' -}}{%- endif -%}
        """#
        XCTAssertTrue(GGUFPromptFormatter.supportsQwen4(template))
        let thought = "Count the steps first.", answer = "There are three steps."
        var proper = GGUFChatMessage(role: "assistant", content: answer)
        proper.reasoningContent = thought
        func render(_ reply: GGUFChatMessage) throws -> String {
            try XCTUnwrap(GGUFPromptFormatter.embeddedToolPrompt([.init(role: "user", content: "How many steps?"), reply,
                .init(role: "user", content: "And then?")], template: template,
                options: .init(reasoningStrength: .high, tools: nil), eosToken: "", reasoningFields: ["reasoning_content"]))
        }
        let stored = try render(.init(role: "assistant", content: "<think>\n" + thought + "\n</think>\n\n" + answer))
        XCTAssertEqual(stored, try render(proper))
        XCTAssertTrue(stored.contains("<think>" + thought + "</think>" + answer))
        XCTAssertFalse(stored.contains(PromptMarkerBoundary.joiner))

        let message: MLXLMCommon.Message = ["role": "assistant", "content": "<think>\n" + thought + "\n</think>\n\n" + answer]
        let lifted = ToolTurnReasoningCarrier.project([message], fields: ["reasoning_content"], liftsLeadingThought: true)[0]
        XCTAssertEqual(lifted["reasoning_content"] as? String, thought)
        XCTAssertEqual(lifted["content"] as? String, answer)
        let unchanged = ToolTurnReasoningCarrier.project([message], fields: ["reasoning_content"])[0]
        XCTAssertEqual(unchanged["content"] as? String, message["content"] as? String, "other templates keep the stored reply")
        XCTAssertNil(unchanged["reasoning_content"])
    }

    func testQwen4ToolHistoryMatchesPreviouslyRenamedTemplate() throws {
        let template = #"""
        {{- '<|im_start|>system\nReasoning effort is set to ' + reasoning_effort + '.' -}}
        {%- for tool in tools -%}{{- '\n<tools>' + (tool | tojson) + '</tools>' -}}{%- endfor -%}
        {{- '<|im_end|>\n' -}}
        {%- set order = namespace(call_ids=[]) -%}
        {%- for message in messages -%}
            {{- '<|im_start|>' + message.role + '\n' + message.content -}}
            {%- if message.get('reasoning_content') -%}
                {{- '<think>' + message.reasoning_content + '</think>' -}}
            {%- endif -%}
            {%- for call in message.get('tool_calls') or [] -%}
                {%- if call is mapping and call.get('id') is not none -%}
                    {%- set order.call_ids = order.call_ids + [call.id | string] -%}
                {%- endif -%}
            {%- endfor -%}
            {%- for tool_call in message.get('tool_calls') or [] -%}
                {{- '<tool_call>' + (tool_call.function | tojson) + '</tool_call>' -}}
            {%- endfor -%}
            {%- if message.role == 'tool' and message.tool_call_id in order.call_ids -%}
                {{- '\nmatched ' + message.tool_call_id -}}
            {%- endif -%}
            {{- '<|im_end|>\n' -}}
        {%- endfor -%}
        {{- '<|im_start|>assistant\n<think>' -}}
        {%- if not enable_thinking -%}{{- '</think>' -}}{%- endif -%}
        """#
        let previous = template.replacingOccurrences(of: "for call in message.get(", with: "for tool_call in message.get(")
            .replacingOccurrences(of: "if call is mapping and call.get(", with: "if tool_call is mapping and tool_call.get(")
            .replacingOccurrences(of: "[call.id | string]", with: "[tool_call.id | string]")
        let tools = GGUFToolPromptMetadata(schemaJSON: #"[{"type":"function","function":{"name":"lookup"}}]"#, names: ["lookup"])
        var assistant = GGUFChatMessage(role: "assistant", content: "")
        assistant.reasoningContent = "Look it up."
        assistant.toolCalls = [.init(function: .init(name: "lookup", arguments: ["term": .string("clock")]), id: "c1")]
        var result = GGUFChatMessage(role: "tool", content: "12", name: "lookup")
        result.toolCallID = "c1"
        let history = [GGUFChatMessage(role: "user", content: "Look up clock."), assistant, result]

        XCTAssertEqual(ToolTurnReasoningCarrier.fields(in: template), ["reasoning_content"])
        let levels: [ReasoningStrength] = [.none, .low, .high, .xhigh]
        for level in levels {
            let options = GGUFPromptOptions(reasoningStrength: level, tools: tools)
            let rendered = try XCTUnwrap(GGUFPromptFormatter.embeddedToolPrompt(
                history, template: template, options: options, eosToken: ""))
            let earlier = try XCTUnwrap(GGUFPromptFormatter.embeddedToolPrompt(
                history, template: previous, options: options, eosToken: ""))
            XCTAssertEqual(Data(rendered.utf8), Data(earlier.utf8))
            XCTAssertTrue(rendered.contains("<tools>"))
            XCTAssertTrue(rendered.contains("<tool_call>"))
            XCTAssertTrue(rendered.contains("<think>Look it up.</think>"))
            XCTAssertTrue(rendered.contains("<|im_start|>tool\n12\nmatched c1<|im_end|>"))
        }
    }

    func testNextNHeadIsDiscoveredFromMetadataAndMismatchesRunPlain() throws {
        let directory = TestFixtureDirectory.root.appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: directory) }
        let main = directory.appendingPathComponent("model.gguf")
        let head = directory.appendingPathComponent("mtp-model.gguf")
        try writeEmbeddingFixture(to: main, architecture: "qwen4exp", weights: 4_096, table: 0, vocabulary: ["a", "b"])
        try writeEmbeddingFixture(to: head, architecture: "qwen4exp", weights: 64, table: 0, blocks: 2, nextN: 1,
                                  extraTensors: [("blk.1.nextn.eh_proj.weight", 64)], vocabulary: ["a", "c"])
        // A head with another vocabulary is no head for this model, and is
        // still never weights of it.
        XCTAssertEqual(GGUFValidatedFiles.nextNHeadFiles(among: [main, head]), [head])
        XCTAssertNil(GGUFMTPHead.discover(in: directory))
        try writeEmbeddingFixture(to: head, architecture: "qwen4exp", weights: 64, table: 0, blocks: 3, nextN: 1,
                                  extraTensors: [("blk.2.nextn.eh_proj.weight", 64)], vocabulary: ["a", "b"])
        XCTAssertNil(GGUFMTPHead.discover(in: directory), "a head for a deeper trunk")
        try writeEmbeddingFixture(to: head, architecture: "llama", weights: 64, table: 0, blocks: 2, nextN: 1,
                                  extraTensors: [("blk.1.nextn.eh_proj.weight", 64)], vocabulary: ["a", "b"])
        XCTAssertNil(GGUFMTPHead.discover(in: directory), "another architecture")
        // A file named like a head without head metadata is a model file.
        try writeEmbeddingFixture(to: head, architecture: "qwen4exp", weights: 64, table: 0, vocabulary: ["a", "b"])
        XCTAssertEqual(GGUFValidatedFiles.nextNHeadFiles(among: [main, head]), [])
        try writeEmbeddingFixture(to: head, architecture: "qwen4exp", weights: 64, table: 0, blocks: 2, nextN: 1,
                                  extraTensors: [("blk.0.attn_q.weight", 64), ("blk.1.nextn.eh_proj.weight", 64)],
                                  vocabulary: ["a", "b"])
        XCTAssertEqual(GGUFValidatedFiles.nextNHeadFiles(among: [main, head]), [], "trunk tensors make a model")
        try writeEmbeddingFixture(to: head, architecture: "qwen4exp", weights: 64, table: 0, blocks: 2, nextN: 1,
                                  extraTensors: [("blk.1.nextn.eh_proj.weight", 64)], vocabulary: ["a", "b"])
        XCTAssertEqual(GGUFMTPHead.discover(in: directory)?.location, .separate(head))

        // An appended head adds no weights; admission adds only its context.
        try FileManager.default.removeItem(at: head)
        try writeEmbeddingFixture(to: main, architecture: "qwen4exp", weights: 4_096, table: 0, blocks: 2, nextN: 1,
                                  extraTensors: [("blk.1.nextn.eh_proj.weight", 64)], vocabulary: ["a", "b"])
        XCTAssertEqual(GGUFMTPHead.discover(in: directory), GGUFMTPHead(location: .inline, additionalWeightBytes: 0))
        let prepared = PreparedModelMetadata.prepare(at: directory, format: .gguf, ggufFiles: [main])
        XCTAssertEqual(prepared.ggufMTPHeadBytes, 0)
        // Unsupported architectures never draft.
        try writeEmbeddingFixture(to: main, architecture: "llama", weights: 4_096, table: 0, blocks: 2, nextN: 1,
                                  extraTensors: [("blk.1.nextn.eh_proj.weight", 64)], vocabulary: ["a", "b"])
        XCTAssertNil(GGUFMTPHead.discover(in: directory))
    }

    func testQwen4ContinuesItsRecurrentCacheOnlyLikeInkling() {
        XCTAssertTrue(GGUFCacheReuseRule.continuesRecurrentState(architecture: "qwen4exp", inklingProtocol: false))
        XCTAssertTrue(GGUFCacheReuseRule.continuesRecurrentState(architecture: "inkling2_loop", inklingProtocol: true))
        XCTAssertFalse(GGUFCacheReuseRule.continuesRecurrentState(architecture: "qwen35", inklingProtocol: false))
        XCTAssertFalse(GGUFCacheReuseRule.allowsRecurrentCheckpoint(architecture: "qwen4exp", inklingProtocol: false))
        // An exact continuation keeps everything; any other prompt is cold:
        // a recurrent state is never trimmed or restored.
        let cached: [llama_token] = [1, 2, 3, 4]
        let plan = GGUFTextPrefixReusePolicy.plan(cachedEvaluatedTokens: cached, promptTokens: cached + [5, 6],
                                                  enabled: true, supported: true, sameEpoch: true)
        XCTAssertEqual(GGUFCacheReuseRule.action(plan: plan, cachedTokens: 4, recurrent: true, positionMin: 3,
                                                 slidingWindow: nil, checkpointTokens: nil), .keep(4))
        let edited = GGUFTextPrefixReusePolicy.plan(cachedEvaluatedTokens: cached, promptTokens: [1, 2, 9, 4, 5],
                                                    enabled: true, supported: true, sameEpoch: true)
        XCTAssertEqual(GGUFCacheReuseRule.action(plan: edited, cachedTokens: 4, recurrent: true, positionMin: 3,
                                                 slidingWindow: nil, checkpointTokens: nil), .cold)
    }

    private func writeEmbeddingFixture(to url: URL, architecture: String?, weights: UInt64, table: UInt64,
                                       shard: UInt16? = nil, shardCount: UInt16 = 2, includePayload: Bool = true,
                                       blocks: UInt32 = 1, nextN: UInt32 = 0, extraTensors: [(String, UInt64)] = [],
                                       vocabulary: [String]? = nil) throws {
        func bytes<T: FixedWidthInteger>(_ value: T) -> Data {
            withUnsafeBytes(of: value.littleEndian) { Data($0) }
        }
        func text(_ value: String) -> Data { bytes(UInt64(value.utf8.count)) + Data(value.utf8) }
        var metadata: [Data] = []
        if let architecture {
            metadata.append(text("general.architecture") + bytes(UInt32(8)) + text(architecture))
            for (key, value) in [("block_count", Int(blocks)), ("context_length", 8192), ("embedding_length", 32),
                                 ("attention.head_count", 2), ("attention.head_count_kv", 2)] {
                metadata.append(text("\(architecture).\(key)") + bytes(UInt32(4)) + bytes(UInt32(value)))
            }
            if nextN > 0 {
                metadata.append(text("\(architecture).nextn_predict_layers") + bytes(UInt32(4)) + bytes(nextN))
            }
        }
        if let vocabulary {
            var array = text("tokenizer.ggml.tokens") + bytes(UInt32(9)) + bytes(UInt32(8)) + bytes(UInt64(vocabulary.count))
            for token in vocabulary { array += text(token) }
            metadata.append(array)
        }
        if let shard {
            metadata.append(text("split.count") + bytes(UInt32(2)) + bytes(shardCount))
            metadata.append(text("split.no") + bytes(UInt32(2)) + bytes(shard))
        }
        let tensors = ([("token_embd.weight", weights), ("per_layer_token_embd.weight", table)] + extraTensors)
            .filter { $0.1 > 0 }
        var data = Data("GGUF".utf8) + bytes(UInt32(3)) + bytes(UInt64(tensors.count)) + bytes(UInt64(metadata.count))
        for entry in metadata { data += entry }
        var offset: UInt64 = 0
        for (name, count) in tensors {
            data += text(name) + bytes(UInt32(2)) + bytes(UInt64(8)) + bytes(count / 32)
            data += bytes(UInt32(0)) + bytes(offset)
            offset += count
        }
        while data.count % 32 != 0 { data.append(0) }
        try data.write(to: url)
        if includePayload {
            let handle = try FileHandle(forWritingTo: url)
            defer { try? handle.close() }
            try handle.truncate(atOffset: UInt64(data.count) + offset)
        }
    }

    func testBuild293GGUFMetadataRejectsLayerCountsAboveTheBoundBeforeExpansion() throws {
        XCTAssertThrowsError(try gemmaMetadataShape(layerCount: 4_097)) { error in
            guard case GGUFRuntimeError.contextSizingMetadataUnavailable = error else {
                return XCTFail("Unexpected error: \(error)")
            }
        }
        XCTAssertEqual(try gemmaMetadataShape(layerCount: 4_096).layers.count, 4_096)
        XCTAssertThrowsError(try gemmaMetadataShape(layerCount: .max))
    }

    func testAgentNativeOutputUsesRemainingPositionsWithoutEightKOrThirtyTwoKCap() throws {
        XCTAssertEqual(try GGUFGenerationOutputPolicy.agentOutputLimit(
            requested: 0, promptPositions: 8_192, contextTokens: 65_536), 57_344)
        XCTAssertEqual(try GGUFGenerationOutputPolicy.agentOutputLimit(
            requested: Int.max, promptPositions: 8_192, contextTokens: 65_536), 57_344)
        XCTAssertEqual(try GGUFGenerationOutputPolicy.agentOutputLimit(
            requested: 512, promptPositions: 8_192, contextTokens: 65_536), 57_344)
        // Native multimodal positions can exceed the model-visible token count.
        XCTAssertEqual(try GGUFGenerationOutputPolicy.agentOutputLimit(
            requested: 4_096, promptPositions: 7_900, contextTokens: 8_192), 292)
    }

    func testAgentNativeOutputRejectsExhaustedContextAndNeverOverflowsSentinel() throws {
        XCTAssertEqual(try GGUFGenerationOutputPolicy.agentOutputLimit(
            requested: Int.max, promptPositions: 8_191, contextTokens: 8_192), 1)
        for positions in [8_192, 8_193, Int.max] {
            XCTAssertThrowsError(try GGUFGenerationOutputPolicy.agentOutputLimit(
                requested: Int.max, promptPositions: positions, contextTokens: 8_192)) { error in
                guard case GGUFRuntimeError.promptTooLong = error else {
                    return XCTFail("Unexpected error: \(error)")
                }
            }
        }
    }

    func testSignedPerLayerGGUFMetadataRetainsHeadsAndRejectsNegativeValues() {
        XCTAssertEqual(GGUFContextMetadataReader.nonnegativeValues([8, 8, 8, 8, 8, 1]), [8, 8, 8, 8, 8, 1])
        XCTAssertNil(GGUFContextMetadataReader.nonnegativeValues([8, -1]))
        XCTAssertEqual(GGUFContextMetadataReader.nonnegativeValues([48]), [48])
        XCTAssertNil(GGUFContextMetadataReader.nonnegativeValues([-1]))
    }

    func testGemmaSlidingLayersUseTheirOwnDimensionsAndAReducedFixedCache() throws {
        let shape = try gemmaMetadataShape()
        XCTAssertEqual(shape.trainingContextTokens, 262_144)
        XCTAssertEqual(shape.layers.count, 48)
        XCTAssertEqual(shape.slidingWindowTokens, 1_024)
        XCTAssertEqual(shape.layers[0], .init(headCountKV: 8, keyLength: 256, valueLength: 256, isSliding: true))
        XCTAssertEqual(shape.layers[5], .init(headCountKV: 1, keyLength: 512, valueLength: 512))
        // Every layer per token, as with full caches: 344,064 bytes.
        XCTAssertEqual(GGUFContextSizingPolicy.estimatedKVBytesPerToken(shape.layers), 344_064)
        // Reduced caches: 8 global layers per token, 40 sliding layers
        // with 1,536 cells each, as llama.cpp allocates them.
        let layout = try XCTUnwrap(GGUFContextSizingPolicy.kvLayout(shape))
        XCTAssertEqual(layout.perToken, 16_384)
        XCTAssertEqual(layout.slidingPerCell, 327_680)
        XCTAssertEqual(layout.fixedBytes, 503_316_480)
        let result = try GGUFContextSizingPolicy.select(shape: shape,
            physicalMemoryBytes: 32 * ModelLoadMemory.gib, requestedTokens: 32_768,
            memoryPolicy: .balanced)
        XCTAssertEqual(result.estimatedKVBytes, 1_040_187_392)
        XCTAssertFalse(GGUFTextPrefixReusePolicy.keepsFullSlidingWindowCache(architecture: "gemma4"))
    }

    func testMissingSlidingDimensionsKeepTheConservativeGlobalDimensions() throws {
        let shape = try gemmaMetadataShape(includeSlidingDimensions: false)
        // Still a sliding layer (fixed cells with reduced caches), with the global dimensions.
        XCTAssertEqual(shape.layers[0], .init(headCountKV: 8, keyLength: 512, valueLength: 512, isSliding: true))
        XCTAssertEqual(GGUFContextSizingPolicy.estimatedKVBytesPerToken(shape.layers), 671_744)
    }

    func testIncompleteSlidingPatternKeepsTheConservativeGlobalDimensions() throws {
        let shape = try gemmaMetadataShape(patternCount: 47)
        XCTAssertEqual(shape.layers[0], .init(headCountKV: 8, keyLength: 512, valueLength: 512))
        XCTAssertEqual(GGUFContextSizingPolicy.estimatedKVBytesPerToken(shape.layers), 671_744)
    }

    /// Writes GGUF v3 metadata by hand: the test target does not link
    /// llama.cpp, and the reader only needs the header.
    private func gemmaMetadataShape(includeSlidingDimensions: Bool = true, patternCount: Int = 48,
                                    layerCount: UInt32 = 48)
        throws -> GGUFContextModelShape {
        var entries: [(key: String, type: UInt32, value: Data)] = []
        func bytes<T: FixedWidthInteger>(_ value: T) -> Data {
            withUnsafeBytes(of: value.littleEndian) { Data($0) }
        }
        func text(_ value: String) -> Data { bytes(UInt64(value.utf8.count)) + Data(value.utf8) }
        func u32(_ key: String, _ value: UInt32) { entries.append((key, 4, bytes(value))) }
        entries.append(("general.architecture", 8, text("gemma4")))
        u32("gemma4.block_count", layerCount)
        u32("gemma4.context_length", 262_144)
        u32("gemma4.embedding_length", 3840)
        u32("gemma4.attention.head_count", 16)
        u32("gemma4.attention.key_length", 512)
        u32("gemma4.attention.value_length", 512)
        u32("gemma4.attention.sliding_window", 1024)
        if includeSlidingDimensions {
            u32("gemma4.attention.key_length_swa", 256)
            u32("gemma4.attention.value_length_swa", 256)
        }
        let heads: [Int32] = (0..<48).map { ($0 + 1) % 6 == 0 ? 1 : 8 }
        entries.append(("gemma4.attention.head_count_kv", 9,
            bytes(UInt32(5)) + bytes(UInt64(heads.count)) + heads.reduce(into: Data()) { $0 += bytes($1) }))
        let pattern: [UInt8] = (0..<patternCount).map { ($0 + 1) % 6 == 0 ? 0 : 1 }
        entries.append(("gemma4.attention.sliding_window_pattern", 9,
            bytes(UInt32(7)) + bytes(UInt64(pattern.count)) + Data(pattern)))
        var data = Data("GGUF".utf8) + bytes(UInt32(3)) + bytes(UInt64(0)) + bytes(UInt64(entries.count))
        for entry in entries { data += text(entry.key) + bytes(entry.type) + entry.value }
        while data.count % 32 != 0 { data.append(0) }
        let file = FileManager.default.temporaryDirectory.appendingPathComponent("gguf-metadata-\(UUID().uuidString).gguf")
        defer { try? FileManager.default.removeItem(at: file) }
        try data.write(to: file)
        return try GGUFContextMetadataReader.shape(modelURL: file, model: nil)
    }

    /// llama.cpp's `qwen4exp` keeps, beside K and V of its 10 full-attention
    /// layers, an indexer row per token: the raw and the pooled key, 2 × 128
    /// f16 values. Its 1M declaration is honoured only for this architecture.
    func testQwen4WindowCountsTheIndexerCacheAndReachesTheDeclaredMillion() throws {
        let shape = try qwen4MetadataShape()
        XCTAssertEqual(shape.architecture, "qwen4exp")
        XCTAssertEqual(shape.trainingContextTokens, 1_048_576)
        XCTAssertEqual(shape.layers.count, 10)
        XCTAssertEqual(shape.indexerBytesPerToken, 5_120)
        XCTAssertEqual(GGUFContextSizingPolicy.kvLayout(shape)?.perToken, 20_480 + 5_120)
        XCTAssertEqual(GGUFContextSizingPolicy.contextCeiling(trainingContextTokens: 1_048_576, architecture: "qwen4exp"),
                       1_048_576)
        XCTAssertEqual(GGUFContextSizingPolicy.contextCeiling(trainingContextTokens: 1_048_576, architecture: "gemma4"),
                       131_072)
        XCTAssertEqual(GGUFContextSizingPolicy.contextCeiling(trainingContextTokens: 262_144, architecture: "qwen4exp"),
                       131_072)
        XCTAssertEqual(GGUFContextSizingPolicy.indexerBytesPerToken(architecture: "qwen4exp", keyLength: 128,
            compressRatios: nil, fullAttentionLayers: 10), 2_560)
        XCTAssertEqual(GGUFContextSizingPolicy.indexerBytesPerToken(architecture: "qwen35", keyLength: 128,
            compressRatios: [4], fullAttentionLayers: 10), 0)

        // The Q4 package's resident weights (its 10.73 GiB n-gram table stays mapped).
        let gib = ModelLoadMemory.gib
        let resident = GGUFContextModelShape(trainingContextTokens: shape.trainingContextTokens, modelBytes: 12_065_784_096,
            layers: shape.layers, slidingWindowTokens: nil, indexerBytesPerToken: shape.indexerBytesPerToken,
            architecture: shape.architecture)
        let large = try GGUFContextSizingPolicy.select(shape: resident, physicalMemoryBytes: 64 * gib,
            requestedTokens: 1_048_576, memoryPolicy: .balanced, gpuWorkingSetBytes: 48 * gib)
        XCTAssertEqual(large.selectedTokens, 1_048_576)
        XCTAssertEqual(large.estimatedKVBytes, 1_048_576 * 25_600)
        let thisMac: UInt64 = 26_800_603_136
        XCTAssertThrowsError(try GGUFContextSizingPolicy.select(shape: resident, physicalMemoryBytes: 32 * gib,
            requestedTokens: 1_048_576, memoryPolicy: .balanced, gpuWorkingSetBytes: thisMac)) {
            guard case GGUFRuntimeError.contextMemoryBudgetExceeded = $0 else { return XCTFail("\($0)") }
        }
        XCTAssertEqual(try GGUFContextSizingPolicy.select(shape: resident, physicalMemoryBytes: 32 * gib,
            requestedTokens: 262_144, memoryPolicy: .balanced, gpuWorkingSetBytes: thisMac).selectedTokens, 262_144)
        // Another architecture that declares 1M stays at 128K.
        var other = resident
        other.architecture = "qwen35"
        XCTAssertEqual(try GGUFContextSizingPolicy.select(shape: other, physicalMemoryBytes: 256 * gib,
            requestedTokens: 1_048_576, memoryPolicy: .balanced, gpuWorkingSetBytes: 192 * gib).selectedTokens, 131_072)
    }

    private func qwen4MetadataShape() throws -> GGUFContextModelShape {
        var entries: [(key: String, type: UInt32, value: Data)] = []
        func bytes<T: FixedWidthInteger>(_ value: T) -> Data {
            withUnsafeBytes(of: value.littleEndian) { Data($0) }
        }
        func text(_ value: String) -> Data { bytes(UInt64(value.utf8.count)) + Data(value.utf8) }
        func u32(_ key: String, _ value: UInt32) { entries.append((key, 4, bytes(value))) }
        entries.append(("general.architecture", 8, text("qwen4exp")))
        u32("qwen4exp.block_count", 40)
        u32("qwen4exp.context_length", 1_048_576)
        u32("qwen4exp.embedding_length", 2048)
        u32("qwen4exp.attention.head_count", 16)
        u32("qwen4exp.attention.head_count_kv", 2)
        u32("qwen4exp.attention.key_length", 256)
        u32("qwen4exp.attention.value_length", 256)
        u32("qwen4exp.full_attention_interval", 4)
        u32("qwen4exp.attention.indexer.key_length", 128)
        let ratios: [UInt32] = (0..<40).map { ($0 + 1) % 4 == 0 ? 4 : 0 }
        entries.append(("qwen4exp.attention.compress_ratios", 9,
            bytes(UInt32(4)) + bytes(UInt64(ratios.count)) + ratios.reduce(into: Data()) { $0 += bytes($1) }))
        var data = Data("GGUF".utf8) + bytes(UInt32(3)) + bytes(UInt64(0)) + bytes(UInt64(entries.count))
        for entry in entries { data += text(entry.key) + bytes(entry.type) + entry.value }
        while data.count % 32 != 0 { data.append(0) }
        let file = FileManager.default.temporaryDirectory.appendingPathComponent("gguf-metadata-\(UUID().uuidString).gguf")
        defer { try? FileManager.default.removeItem(at: file) }
        try data.write(to: file)
        return try GGUFContextMetadataReader.shape(modelURL: file, model: nil)
    }

    func testAgentBudgetUsesTheActualBackendPassReserve() {
        XCTAssertEqual(GenerationPolicy.agentPassMaxTokens(0, isGGUF: true), 4096)
        XCTAssertEqual(GenerationPolicy.agentPassMaxTokens(0, isGGUF: false), 8192)
        XCTAssertEqual(GenerationPolicy.agentPassMaxTokens(2048, isGGUF: true), 2048)
        let budget = AgentContextBudget.calibrated(modelMaximumTokens: 12288,
            backendSafePrefillTokens: nil,
            generationReserveTokens: GenerationPolicy.agentPassMaxTokens(0, isGGUF: true))
        XCTAssertEqual(budget.effectivePromptTokens, 12287)
        XCTAssertFalse(budget.requiresCompaction(currentPromptTokens: 4543))
    }

    func testAutomaticEightKReserveFitsImmutablePromptWithoutCompactingEmptyHistory() throws {
        let budget = try GGUFAgentOutputBudgetPolicy.resolve(requestedOutputTokens: 0,
            immutablePromptTokens: 4_543, contextTokens: 8_192)
        XCTAssertEqual(budget.modelMaximumTokens, 8_192)
        XCTAssertEqual(budget.expectedToolOutputTokens, 0)
        XCTAssertEqual(budget.generationReserveTokens, 1)
        XCTAssertEqual(budget.effectivePromptTokens, 8_191)
        XCTAssertFalse(budget.requiresCompaction(currentPromptTokens: 4_543))
        XCTAssertFalse(budget.requiresCompaction(currentPromptTokens: 6_000))
    }

    @MainActor
    func testImmutableAdmissionAndExecutionProjectionKeepCatalogTaskAndThinkingButExcludeMutableHistory() throws {
        let tools = AgentToolbox.toolSpecs
        let catalog = try GGUFToolProtocol.instructions(for: tools)
        let task = "Create App.swift with the literal text 'prior history'."
        for thinking in [false, true] {
            let system = "Current workspace instructions\n" + catalog
                + ThinkingModePolicy.agentResponseInstruction(thinkingEnabled: thinking)
            let transcript = [GGUFChatMessage(role: "system", content: system),
                GGUFChatMessage(role: "user", content: String(repeating: "old mutable user context ", count: 3_000)),
                GGUFChatMessage(role: "assistant", content: "old mutable claimed completion"),
                GGUFChatMessage(role: "tool", content: "old mutable tool evidence"),
                GGUFChatMessage(role: "system", content: "historical system must not replace current instructions"),
                GGUFChatMessage(role: "user", content: task)]
            let immutable = ChatController.immutableGGUFAgentMessages(from: transcript, originalPrompt: task)
            XCTAssertEqual(immutable.map(\.role), ["system", "user"])
            XCTAssertEqual(immutable[0].content, system, "All tool schemas and the selected Thinking instructions stay exact")
            XCTAssertEqual(immutable[1].content, task, "The task is never shortened along with prior exchanges")
            XCTAssertFalse(immutable.contains { $0.content.contains("old mutable") })
            let submission = ChatController.immutableGGUFAgentMessages(
                from: [GGUFChatMessage(role: "system", content: system)], originalPrompt: task)
            XCTAssertEqual(submission.map(\.content), immutable.map(\.content),
                "Admission and runtime must measure the same static floor regardless of prior history size")
        }
    }

    func testAgentAdmissionReservesOnlyOneTokenAtTheActualContextLimit() throws {
        let budget = try GGUFAgentOutputBudgetPolicy.resolve(requestedOutputTokens: 4_096,
            immutablePromptTokens: 8_191, contextTokens: 8_192)
        XCTAssertEqual(budget.generationReserveTokens, 1)
        XCTAssertEqual(budget.expectedToolOutputTokens, 0)
        XCTAssertFalse(budget.requiresCompaction(currentPromptTokens: 8_191))
        XCTAssertTrue(budget.requiresCompaction(currentPromptTokens: 8_192))
        XCTAssertThrowsError(try GGUFAgentOutputBudgetPolicy.resolve(requestedOutputTokens: 0,
            immutablePromptTokens: 8_192, contextTokens: 8_192))
    }

    func testOwnerGGUFAllocatedBudgets() async throws {
        let environment = ProcessInfo.processInfo.environment
        guard environment["LLMINI_BUILD225_GGUF_BUDGETS"] == "1" else {
            throw XCTSkip("Explicit owner-package allocation measurement")
        }
        let packages = try JSONDecoder().decode([String].self,
            from: Data(try XCTUnwrap(environment["LLMINI_BUILD225_GGUF_PATHS"]).utf8))
        let output = URL(fileURLWithPath: try XCTUnwrap(environment["LLMINI_BUILD225_GGUF_OUTPUT"]))
        var receipts: [[String: Any]] = []
        for package in packages {
            let receipt = try await measurePackage(package)
            receipts.append(receipt)
        }
        try JSONSerialization.data(withJSONObject: receipts, options: [.prettyPrinted, .sortedKeys])
            .write(to: output, options: .atomic)
    }

    private func measurePackage(_ package: String) async throws -> [String: Any] {
        let runtime = try await Task.detached {
            try GGUFRuntime.load(from: URL(fileURLWithPath: package))
        }.value
        let reserve = GenerationPolicy.agentPassMaxTokens(0, isGGUF: true)
        let budget = AgentContextBudget.calibrated(modelMaximumTokens: runtime.configuredContextTokens,
            backendSafePrefillTokens: nil, generationReserveTokens: reserve)
        let tokens = try await runtime.preflight(messages: [.init(role: "user", content: "Report the current page title.")],
            maximumOutputTokens: reserve)
        XCTAssertEqual(runtime.configuredContextTokens, 12288)
        XCTAssertEqual(budget.effectivePromptTokens, 12287)
        XCTAssertLessThanOrEqual(runtime.contextSizing.estimatedKVBytes, runtime.contextSizing.safeKVBytes)
        return ["package": package, "allocatedContextTokens": runtime.configuredContextTokens,
            "weightBytes": runtime.loadedWeightBytes, "estimatedKVBytes": runtime.contextSizing.estimatedKVBytes,
            "safeKVBytes": runtime.contextSizing.safeKVBytes, "physicalMemoryBytes": ProcessInfo.processInfo.physicalMemory,
            "generationReserveTokens": reserve, "toolReserveTokens": budget.expectedToolOutputTokens,
            "effectivePromptTokens": budget.effectivePromptTokens!, "tokenizerProbeTokens": tokens]
    }
    private func sizing(training: Int, request: Int = 4096) throws -> GGUFContextSizingResult {
        try GGUFContextSizingPolicy.select(shape: .init(trainingContextTokens: training,
            modelBytes: 1_073_741_824, layers: [.init(headCountKV: 4, keyLength: 128, valueLength: 128)]),
            physicalMemoryBytes: 32 * 1_073_741_824, requestedTokens: request,
            maximumKVBytes: 1_073_741_824)
    }
    /// "Load anyway" over a window the GPU cannot hold loads the
    /// largest window that fits Metal's working set instead of failing the
    /// first decode (Xortron: 18.3 GiB weights, 131,072 tokens on 32 GB).
    func testLoadAnywayKeepsTheWindowInsideTheGPUWorkingSet() throws {
        let gib: UInt64 = 1_073_741_824
        let shape = GGUFContextModelShape(trainingContextTokens: 262_144, modelBytes: 18 * gib,
            layers: Array(repeating: .init(headCountKV: 4, keyLength: 256, valueLength: 256), count: 16))
        let reduced = try GGUFContextSizingPolicy.select(shape: shape, physicalMemoryBytes: 32 * gib,
            requestedTokens: 262_144, allowMemoryOvercommit: true, gpuWorkingSetBytes: 25 * gib)
        XCTAssertTrue(reduced.wasAutomaticallyReduced)
        XCTAssertLessThan(reduced.selectedTokens, 131_072)
        XCTAssertGreaterThanOrEqual(reduced.selectedTokens, 65_536)
        XCTAssertLessThanOrEqual(18 * gib + reduced.estimatedKVBytes + GGUFContextSizingPolicy.gpuComputeReserveBytes, 25 * gib)
        let fits = try GGUFContextSizingPolicy.select(shape: shape, physicalMemoryBytes: 32 * gib,
            requestedTokens: 32_768, allowMemoryOvercommit: true, gpuWorkingSetBytes: 25 * gib)
        XCTAssertEqual(fits.selectedTokens, 32_768)
        XCTAssertFalse(fits.wasAutomaticallyReduced)
    }
    func testSmallTrainingContextIsStillClampedForLegacyButRejectedByManagedAllocationGate() throws {
        let actual = try sizing(training: 2048)
        XCTAssertEqual(actual.selectedTokens, 2048)
        let shared = try ManagedModelInputBudget(maximumSequenceTokens: 4096, maximumOutputTokens: 1024)
        XCTAssertThrowsError(try shared.validateNativeContextTokens(actual.selectedTokens)) {
            XCTAssertEqual($0 as? ManagedModelMemoryError, .modelBudgetUnavailable)
        }
        let legacy: ManagedModelInputBudget? = nil
        XCTAssertNoThrow(try legacy?.validateNativeContextTokens(actual.selectedTokens))
    }
    func testExactManagedContextFitsLargerTrainingWindowWithoutChangingProfile() throws {
        let actual = try sizing(training: 32768)
        let shared = try ManagedModelInputBudget(maximumSequenceTokens: 4096, maximumOutputTokens: 1024)
        XCTAssertEqual(actual.selectedTokens, 4096)
        XCTAssertNoThrow(try shared.validateNativeContextTokens(actual.selectedTokens))
        XCTAssertEqual(shared.maximumPreparedTokens, 3072)
    }
    func testDifferentSelectedContextCannotBeReinterpretedAsSameSharedProfile() throws {
        let actual = try sizing(training: 32768, request: 8192)
        let shared = try ManagedModelInputBudget(maximumSequenceTokens: 4096, maximumOutputTokens: 1024)
        XCTAssertThrowsError(try shared.validateNativeContextTokens(actual.selectedTokens))
    }

    /// A NAS on 1 Gbit/s reads ~110 MB/s; mapped weights dropped under memory
    /// pressure would be read again over it in the middle of an answer.
    func testNetworkModelsAreReadIntoMemoryOnceAndLocalOnesStayMapped() throws {
        XCTAssertTrue(GGUFLoadPolicy.readsWholeModel(isLocalVolume: false))
        XCTAssertFalse(GGUFLoadPolicy.readsWholeModel(isLocalVolume: true))
        let file = FileManager.default.temporaryDirectory.appendingPathComponent("gguf-volume-\(UUID().uuidString)")
        try Data("x".utf8).write(to: file)
        defer { try? FileManager.default.removeItem(at: file) }
        XCTAssertTrue(GGUFLoadPolicy.isLocalVolume(file), "The startup disk is local")
    }
}

extension ManagedGGUFContextBudgetTests {
    func testBuild293PlainChatOutputUsesAllRemainingPositionsAndRespectsExplicitMaximum() throws {
        for requested in [0, 24, 32768, Int.max] {
            let expected = requested > 0 ? min(requested, 57344) : 57344
            XCTAssertEqual(try GGUFGenerationOutputPolicy.outputLimit(requested: requested,
                promptPositions: 8192, contextTokens: 65536, isAgentPass: false), expected)
        }
        XCTAssertEqual(try GenerationPolicy.chatOutputLimit(requested: 0, promptTokens: 8192, contextTokens: 65536), 57344)
        XCTAssertEqual(try GenerationPolicy.chatOutputLimit(requested: 9000, promptTokens: 8000, contextTokens: 8192), 192)
        XCTAssertNil(try GenerationPolicy.chatOutputLimit(requested: 0, promptTokens: 0, contextTokens: nil))
        XCTAssertEqual(try GenerationPolicy.chatOutputLimit(requested: 24, promptTokens: 0, contextTokens: nil), 24)
        XCTAssertThrowsError(try GenerationPolicy.chatOutputLimit(requested: 0, promptTokens: Int.max, contextTokens: Int.max))
    }
}

/// The verify/accept/rollback state machine against a scripted model, and
/// the ownership of the draft's native resources. No model weights.
final class GGUFSpeculativeDecodingTests: XCTestCase {
    /// Target and draft caches as token tapes, the hidden row each proposal
    /// starts from, and a draft that is right only where its script says so.
    private final class ScriptedBackend: GGUFDraftBackend {
        var target: [llama_token]
        var draft: [llama_token]
        /// The token whose target hidden row the next proposal reads.
        var hiddenPosition: Int
        var lastBatchPosition = 0
        var evaluations: [[llama_token]] = []
        var rewinds: [Int32] = []
        let truth: ([llama_token]) -> llama_token
        let draftIsRight: (Int) -> Bool
        var failures: [String] = []

        init(prompt: [llama_token], truth: @escaping ([llama_token]) -> llama_token, draftIsRight: @escaping (Int) -> Bool) {
            target = prompt; draft = prompt; hiddenPosition = prompt.count - 1
            self.truth = truth; self.draftIsRight = draftIsRight
        }

        func propose(after token: llama_token, at position: Int32, count: Int) throws -> [llama_token] {
            if draft.count != Int(position) || target.count != Int(position) { failures.append("unsynced proposal at \(position)") }
            if hiddenPosition != Int(position) - 1 { failures.append("hidden row \(hiddenPosition) for \(position)") }
            var sequence = target + [token], proposals: [llama_token] = []
            for _ in 0..<count {
                let right = truth(sequence)
                let proposal = draftIsRight(sequence.count) ? right : right + 1_000
                proposals.append(proposal); sequence.append(proposal)
            }
            return proposals
        }

        func evaluate(_ tokens: [llama_token], at position: Int32) throws {
            if target.count != Int(position) || draft.count != Int(position) { failures.append("evaluate at \(position)") }
            target += tokens; draft += tokens
            lastBatchPosition = Int(position)
            hiddenPosition = target.count - 1
            evaluations.append(tokens)
        }

        func rewind(to position: Int32, hiddenRow: Int) -> Bool {
            guard Int(position) <= target.count, position > 0 else { return false }
            target.removeLast(target.count - Int(position)); draft.removeLast(draft.count - Int(position))
            hiddenPosition = lastBatchPosition + hiddenRow
            if hiddenPosition != Int(position) - 1 { failures.append("rewind row \(hiddenRow) at \(position)") }
            rewinds.append(position)
            return true
        }

        /// The target's sampler: logits of batch entry `index`, or of the
        /// prompt's last token before the first evaluation.
        func sample(_ index: Int32) -> llama_token {
            index < 0 ? truth(target) : truth(Array(target.prefix(lastBatchPosition + Int(index) + 1)))
        }
    }

    private struct Run { var emitted: [llama_token]; var speculation: GGUFSpeculation; var backend: ScriptedBackend }

    /// The runtime loop's order: sample at `sampleIndex`, stop before the
    /// commit, commit, settle at the end.
    private func run(depth: Int, limit: Int, stop: llama_token? = nil, cancelAfter: Int? = nil,
                     draftIsRight: @escaping (Int) -> Bool) throws -> Run {
        let prompt: [llama_token] = [11, 12, 13]
        let truth: ([llama_token]) -> llama_token = { ($0.last! * 7 + llama_token($0.count)) % 97 }
        let backend = ScriptedBackend(prompt: prompt, truth: truth, draftIsRight: draftIsRight)
        var speculation = GGUFSpeculation(depth: depth)
        var emitted: [llama_token] = []
        var position = Int32(prompt.count)
        while emitted.count < limit {
            if let cancelAfter, emitted.count == cancelAfter { break }
            let token = backend.sample(speculation.sampleIndex)
            if token == stop { break }
            emitted.append(token)
            _ = try speculation.commit(token, at: position, remaining: limit - emitted.count, backend: backend)
            position += 1
        }
        XCTAssertTrue(speculation.settle(at: position, backend: backend))
        XCTAssertFalse(speculation.hasUnverifiedTail)
        XCTAssertEqual(backend.failures, [])
        // Both caches hold exactly the prompt and the emitted tokens.
        XCTAssertEqual(backend.target, prompt + emitted)
        XCTAssertEqual(backend.draft, prompt + emitted)
        XCTAssertEqual(backend.hiddenPosition, backend.target.count - 1)
        // Plain greedy decoding of the same script.
        var plain = prompt, expected: [llama_token] = []
        while expected.count < emitted.count { let next = truth(plain); expected.append(next); plain.append(next) }
        XCTAssertEqual(emitted, expected, "only target-sampled tokens are emitted")
        return Run(emitted: emitted, speculation: speculation, backend: backend)
    }

    func testAcceptedRejectedAndMixedDraftsEmitThePlainTokens() throws {
        for depth in [1, 2, 3] {
            let all = try run(depth: depth, limit: 40, draftIsRight: { _ in true })
            XCTAssertEqual(all.speculation.accepted, all.speculation.drafted, "depth \(depth)")
            XCTAssertEqual(all.backend.rewinds, [])
            XCTAssertLessThan(all.backend.evaluations.count, 40)
            let none = try run(depth: depth, limit: 40, draftIsRight: { _ in false })
            XCTAssertEqual(none.speculation.accepted, 0)
            XCTAssertEqual(none.speculation.rewinds, none.backend.rewinds.count)
            XCTAssertEqual(none.backend.evaluations.count, 40)
            let pattern = [true, true, false, true, false, false, true]
            let mixed = try run(depth: depth, limit: 40, draftIsRight: { pattern[$0 % pattern.count] })
            XCTAssertGreaterThan(mixed.speculation.accepted, 0)
            XCTAssertLessThan(mixed.speculation.accepted, mixed.speculation.drafted)
            XCTAssertGreaterThan(mixed.backend.rewinds.count, 0)
        }
    }

    func testNothingIsDraftedPastTheOutputLimit() throws {
        let result = try run(depth: 2, limit: 5, draftIsRight: { _ in true })
        XCTAssertEqual(result.emitted.count, 5)
        // Every evaluated token was emitted: no proposal beyond the limit.
        XCTAssertEqual(result.backend.evaluations.flatMap { $0 }.count, 5)
        XCTAssertEqual(result.speculation.drafted, result.speculation.accepted)
    }

    func testStopAndCancellationBetweenVerificationsRewindBothCaches() throws {
        // A stop token that is itself a pending proposal, and a stop while
        // proposals wait: both leave caches at the last emitted token.
        let reference = try run(depth: 2, limit: 30, draftIsRight: { _ in true })
        for cut in [3, 4, 7] {
            let stop = reference.emitted[cut]
            let stopped = try run(depth: 2, limit: 30, stop: stop, draftIsRight: { _ in true })
            XCTAssertEqual(stopped.emitted, Array(reference.emitted.prefix(stopped.emitted.count)))
            XCTAssertLessThanOrEqual(stopped.emitted.count, cut)
            let cancelled = try run(depth: 2, limit: 30, cancelAfter: cut, draftIsRight: { _ in true })
            XCTAssertEqual(cancelled.emitted, Array(reference.emitted.prefix(cut)))
        }
    }

    func testRewindFailureIsAnErrorNotAGuess() throws {
        final class Refusing: GGUFDraftBackend {
            func propose(after token: llama_token, at position: Int32, count: Int) throws -> [llama_token] {
                Array(repeating: token + 1, count: count)
            }
            func evaluate(_ tokens: [llama_token], at position: Int32) throws {}
            func rewind(to position: Int32, hiddenRow: Int) -> Bool { false }
        }
        var speculation = GGUFSpeculation(depth: 2)
        let backend = Refusing()
        XCTAssertEqual(try speculation.commit(5, at: 10, remaining: 8, backend: backend), .evaluated)
        XCTAssertTrue(speculation.hasUnverifiedTail)
        XCTAssertThrowsError(try speculation.commit(9, at: 11, remaining: 7, backend: backend))
        // The runtime marks its cache invalid on this throw; the next pass is cold.
        XCTAssertFalse(speculation.hasUnverifiedTail)
        XCTAssertEqual(speculation.accepted, 0)
    }

    func testDraftIsFreedBeforeTheTargetOnUnloadAndOnCancelledLoad() throws {
        final class Events: @unchecked Sendable {
            private let lock = NSLock(); private var storage: [Int] = []
            func add(_ pointer: OpaquePointer) { lock.withLock { storage.append(Int(bitPattern: UnsafeRawPointer(pointer))) } }
            var values: [Int] { lock.withLock { storage } }
        }
        for separate in [true, false] {
            let events = Events()
            let release = GGUFNativeRelease(model: { events.add($0) }, context: { events.add($0) }, batch: { events.add($0) })
            var resources: GGUFNativeResources?
            do {
                let owner = GGUFNativeLoadOwner(cancellation: .init(), release: release)
                _ = try owner.acquireModel { OpaquePointer(bitPattern: 1) }
                _ = try owner.acquireContext { OpaquePointer(bitPattern: 2) }
                _ = try owner.acquireVocab { OpaquePointer(bitPattern: 3) }
                try owner.acquireBatch { OpaquePointer(bitPattern: 4) }
                try owner.attachDraft(GGUFDraftResources(model: separate ? OpaquePointer(bitPattern: 5) : nil,
                    context: OpaquePointer(bitPattern: 6)!, batch: OpaquePointer(bitPattern: 7)!, depth: 2, width: 8,
                    deviceRows: true, release: release))
                resources = try owner.transfer()
            }
            XCTAssertEqual(events.values, [])
            XCTAssertEqual(resources?.draft?.separateHead, separate)
            resources = nil
            XCTAssertEqual(events.values, separate ? [7, 6, 5, 4, 2, 1] : [7, 6, 4, 2, 1])
        }
        // A load cancelled after the draft was set up frees it first, once.
        let events = Events()
        let release = GGUFNativeRelease(model: { events.add($0) }, context: { events.add($0) }, batch: { events.add($0) })
        let cancellation = GGUFLoadCancellation()
        do {
            let owner = GGUFNativeLoadOwner(cancellation: cancellation, release: release)
            _ = try owner.acquireModel { OpaquePointer(bitPattern: 1) }
            _ = try owner.acquireContext { OpaquePointer(bitPattern: 2) }
            _ = try owner.acquireVocab { OpaquePointer(bitPattern: 3) }
            try owner.acquireBatch { OpaquePointer(bitPattern: 4) }
            cancellation.cancel()
            XCTAssertThrowsError(try owner.attachDraft(GGUFDraftResources(model: OpaquePointer(bitPattern: 5),
                context: OpaquePointer(bitPattern: 6)!, batch: OpaquePointer(bitPattern: 7)!, depth: 2, width: 8,
                deviceRows: false, release: release)))
            XCTAssertThrowsError(try owner.transfer())
        }
        XCTAssertEqual(events.values, [7, 6, 5, 4, 2, 1])
        // Plain decoding after all: the draft goes, the target stays.
        let kept = Events()
        let keptRelease = GGUFNativeRelease(model: { kept.add($0) }, context: { kept.add($0) }, batch: { kept.add($0) })
        let owner = GGUFNativeLoadOwner(cancellation: .init(), release: keptRelease)
        _ = try owner.acquireModel { OpaquePointer(bitPattern: 1) }
        _ = try owner.acquireContext { OpaquePointer(bitPattern: 2) }
        _ = try owner.acquireVocab { OpaquePointer(bitPattern: 3) }
        try owner.acquireBatch { OpaquePointer(bitPattern: 4) }
        try owner.attachDraft(GGUFDraftResources(model: nil, context: OpaquePointer(bitPattern: 6)!,
            batch: OpaquePointer(bitPattern: 7)!, depth: 2, width: 8, deviceRows: false, release: keptRelease))
        owner.discardDraft()
        XCTAssertEqual(kept.values, [7, 6])
        XCTAssertNil(try owner.transfer().draft)
    }

    func testSpeculationIsOffByDefaultAndTheDepthIsFixed() {
        XCTAssertNil(UserDefaults(suiteName: UUID().uuidString)?.object(forKey: AppSettings.speculativeDecodingKey))
        XCTAssertEqual(GGUFMTPHead.draftDepth, 1)
        XCTAssertEqual(GGUFMTPHead.architectures, ["qwen4exp"])
    }
}
