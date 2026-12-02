import Foundation
import Tokenizers
import CryptoKit
import XCTest
import MLX
@testable import MLXLMCommon
import MLXLLM
@testable import MLXVLM
import MLXNN
@testable import LLMini

private struct Build290ScalarTokenizer: MLXLMCommon.Tokenizer {
    let bosToken: String? = nil
    let eosToken: String? = nil
    let unknownToken: String? = nil
    func encode(text: String, addSpecialTokens: Bool) -> [Int] { [] }
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        switch tokenIds.count {
        case 1: return "a"
        case 2: return "a\u{301}"
        default: return "a\u{301}b"
        }
    }
    func convertTokenToId(_ token: String) -> Int? { nil }
    func convertIdToToken(_ id: Int) -> String? { nil }
    func applyChatTemplate(messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?) throws -> [Int] { [] }
}

private final class Build290PrefillModel: Module, LLMModel, @unchecked Sendable {
    var loraLayers: [Module] { [] }
    func newCache(parameters: GenerateParameters?) -> [KVCache] { [] }
    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        XCTFail("A cancelled prefill must not evaluate the fixture model")
        return MLXArray.zeros([1, 1, 8])
    }
}

final class Build290EngineTests: XCTestCase {
    func testQ7MLXQwen35VLMPackageLoadsWithSeparateMTPShard() throws {
        try assertQ7PackageLoads(vlm: true, metadata: ["format": "mlx"])
    }

    func testQ7MLXQwen35LLMPackageLoadsWithSeparateMTPShard() throws {
        try assertQ7PackageLoads(vlm: false, metadata: ["format": "mlx"])
    }

    func testQ7Qwen35PackagesWithoutMLXMetadataAlsoDiscardMTP() throws {
        try assertQ7PackageLoads(vlm: true, metadata: [:])
        try assertQ7PackageLoads(vlm: false, metadata: [:])
    }

    private func assertQ7PackageLoads(vlm: Bool, metadata: [String: String], partial: Bool = false,
        indexed: Bool = true, includesHead: Bool = true) throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("q7-qwen35-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        // Two tiny hybrid text layers and one vision layer; never use owner weights.
        let config = Data(#"{"model_type":"qwen3_5","text_config":{"model_type":"qwen3_5_text","hidden_size":8,"num_hidden_layers":2,"intermediate_size":16,"num_attention_heads":1,"num_key_value_heads":1,"linear_num_value_heads":1,"linear_num_key_heads":1,"linear_key_head_dim":8,"linear_value_head_dim":8,"linear_conv_kernel_dim":4,"vocab_size":32,"full_attention_interval":2,"mtp_num_hidden_layers":1,"tie_word_embeddings":false},"vision_config":{"model_type":"qwen3_5","depth":1,"hidden_size":8,"intermediate_size":16,"out_hidden_size":8,"num_heads":1,"patch_size":2,"spatial_merge_size":1,"temporal_patch_size":1,"num_position_embeddings":4}}"#.utf8)
        try config.write(to: root.appendingPathComponent("config.json"))
        func makeModel() throws -> any BaseLanguageModel {
            if vlm {
                return MLXVLM.Qwen35(try JSONDecoder().decode(MLXVLM.Qwen35Configuration.self, from: config))
            }
            return MLXLLM.Qwen35Model(try JSONDecoder().decode(MLXLLM.Qwen35Configuration.self, from: config))
        }
        let source = try makeModel()
        // Distinct, non-default values prove that loading really updated every
        // tensor and that converted norms/convolutions were not transformed twice.
        let base = Dictionary(uniqueKeysWithValues: source.parameters().flattened().enumerated().map {
            ($0.element.0, MLXArray.ones($0.element.1.shape) * Float($0.offset + 1) / 100)
        })
        let heads = ["language_model.mtp.layers.0.self_attn.q_proj.weight": MLXArray.ones([8, 8]),
                     "language_model.mtp.norm.weight": MLXArray.ones([8])]
        let logical = "model-00001-of-00001.safetensors"
        let filename = partial ? (indexed ? logical + ".part" : "downloading_external_model.safetensors.part") : logical
        let baseURL = root.appendingPathComponent(filename)
        if partial { try saveToData(arrays: base, metadata: metadata).write(to: baseURL) }
        else { try save(arrays: base, metadata: metadata, url: baseURL) }
        if includesHead { try save(arrays: heads, metadata: metadata, url: root.appendingPathComponent("model-mtp.safetensors")) }
        var map = base.mapValues { _ in "model-00001-of-00001.safetensors" }
        if includesHead { map.merge(heads.mapValues { _ in "model-mtp.safetensors" }) { _, new in new } }
        if indexed {
            try JSONSerialization.data(withJSONObject: ["weight_map": map])
                .write(to: root.appendingPathComponent("model.safetensors.index.json"))
        }
        let originalNames = try FileManager.default.contentsOfDirectory(atPath: root.path).sorted()
        let identityBefore = try BoundedFileReader.identity(at: baseURL)
        let target = try makeModel()
        try loadWeights(modelDirectory: root, model: target)
        let actual = Dictionary(uniqueKeysWithValues: target.parameters().flattened())
        XCTAssertEqual(Set(actual.keys), Set(base.keys))
        for (key, expected) in base {
            let loaded = try XCTUnwrap(actual[key], key)
            XCTAssertEqual(loaded.shape, expected.shape, key)
            XCTAssertEqual(loaded.asArray(Float.self), expected.asArray(Float.self), key)
        }
        let capability = try MTPPackageCapability.inspect(package: root)
        XCTAssertEqual(capability.evidence, includesHead ? .declaredWithMatchingWeights : .declaredWithoutMatchingWeights)
        XCTAssertFalse(capability.runtimeAvailable, "Metadata alone must not claim a loaded runtime adapter")
        XCTAssertEqual(try BoundedFileReader.identity(at: baseURL), identityBefore)
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: root.path).sorted(), originalNames)
    }

    func testCompositeEOSRespectsRootOverride() throws {
        let nested = try JSONDecoder().decode(BaseConfiguration.self,
            from: Data(#"{"model_type":"fixture","text_config":{"eos_token_id":[2,7]}}"#.utf8))
        XCTAssertEqual(nested.effectiveEOSTokenIds, [2, 7])
        let root = try JSONDecoder().decode(BaseConfiguration.self,
            from: Data(#"{"model_type":"fixture","eos_token_id":9,"text_config":{"eos_token_id":[2,7]}}"#.utf8))
        XCTAssertEqual(root.effectiveEOSTokenIds, [9])
    }

    func testToolJSONPreservesLiteralWrapperMarkersInArguments() throws {
        let parser = JSONToolCallParser(startTag: "<call>", endTag: "</call>")
        let body = #"{"name":"write_file","arguments":{"content":"literal <call> and </call> remain"}}"#
        for text in [body, "<call>" + body + "</call>"] {
            let call = try XCTUnwrap(parser.parse(content: text, tools: nil))
            XCTAssertEqual(call.function.name, "write_file")
            XCTAssertEqual(call.function.arguments["content"], .string("literal <call> and </call> remain"))
        }
    }

    func testStreamingDetokenizationKeepsCombiningScalar() {
        var detokenizer = NaiveStreamingDetokenizer(tokenizer: Build290ScalarTokenizer())
        detokenizer.append(token: 1); XCTAssertEqual(detokenizer.next(), "a")
        detokenizer.append(token: 2); XCTAssertEqual(detokenizer.next(), "\u{301}")
        detokenizer.append(token: 3); XCTAssertEqual(detokenizer.next(), "b")
    }

    func testRotatingWrapTrimCopyAndLegacyMetadataPreserveLiveRows() throws {
        let cache = RotatingKVCache(maxSize: 8, step: 4)
        func append(_ position: Int, to cache: RotatingKVCache) {
            let key = MLXArray([Float(position)]).reshaped([1, 1, 1, 1])
            _ = cache.update(keys: key, values: -key)
            eval(cache)
        }
        for position in 0..<20 { append(position, to: cache) }
        for count in [5, 6, 7] {
            let restored = RotatingKVCache(maxSize: 8, step: 4)
            restored.metaState = Array(cache.metaState.prefix(count))
            restored.state = cache.state.map { $0[.ellipsis] }
            XCTAssertEqual(restored.trim(3), 3)
            XCTAssertEqual(restored.offset, 17)
            XCTAssertEqual(restored.state[0].flattened().asArray(Float.self), [12,13,14,15,16])
            append(17, to: restored)
            XCTAssertEqual(restored.state[0].flattened().asArray(Float.self), [12,13,14,15,16,17])
        }
        let copied = cache.copy()
        XCTAssertEqual(copied.trim(2), 2)
        XCTAssertEqual(copied.trim(2), 2)
        XCTAssertEqual(copied.state[0].flattened().asArray(Float.self), [12,13,14,15])
        XCTAssertEqual(cache.offset, 20)
    }

    func testConvertedQwenNormsAndTiedQuantizedHeadsAreSanitized() throws {
        let json = #"{"model_type":"qwen3_5","hidden_size":8,"num_hidden_layers":1,"intermediate_size":16,"num_attention_heads":1,"num_key_value_heads":1,"linear_num_value_heads":1,"linear_num_key_heads":1,"linear_key_head_dim":8,"linear_value_head_dim":8,"linear_conv_kernel_dim":4,"vocab_size":32,"full_attention_interval":2,"tie_word_embeddings":true}"#
        let configuration = try JSONDecoder().decode(MLXLLM.Qwen35TextConfiguration.self, from: Data(json.utf8))
        let model = MLXLLM.Qwen35TextModel(configuration)
        let norm = MLXArray([Float(0.25), 0.5])
        let weights = ["model.layers.0.input_layernorm.weight": norm,
            "model.layers.0.linear_attn.conv1d.weight": MLXArray.zeros([2, 4, 1]),
            "mtp.norm.weight": norm, "lm_head.weight": norm, "lm_head.scales": norm,
            "lm_head.biases": norm, "wrapper.lm_head.scales": norm, "not_lm_head.weight": norm]
        let sanitized = model.sanitize(weights: weights)
        XCTAssertEqual(try XCTUnwrap(sanitized["model.layers.0.input_layernorm.weight"]).asArray(Float.self), [0.25, 0.5])
        for key in ["mtp.norm.weight", "lm_head.weight", "lm_head.scales", "lm_head.biases", "wrapper.lm_head.scales"] {
            XCTAssertNil(sanitized[key], key)
        }
        XCTAssertNotNil(sanitized["not_lm_head.weight"])
    }

    func testGemmaSharedAttentionDeclaresOnlyItsOwnedProjectionWeights() throws {
        let json = #"{"model_type":"gemma4_text","hidden_size":8,"num_hidden_layers":4,"intermediate_size":16,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":4,"global_head_dim":4,"vocab_size":12,"vocab_size_per_layer_input":12,"num_kv_shared_layers":2,"hidden_size_per_layer_input":0,"sliding_window":8,"sliding_window_pattern":1,"max_position_embeddings":32,"rms_norm_eps":0.000001,"rope_traditional":false,"use_double_wide_mlp":false,"enable_moe_block":false,"attention_k_eq_v":false,"layer_types":["full_attention","full_attention","full_attention","full_attention"],"rope_parameters":{},"tie_word_embeddings":true}"#
        let configuration = try JSONDecoder().decode(MLXVLM.Gemma4TextConfiguration.self, from: Data(json.utf8))
        let owning = MLXVLM.Gemma4TextAttention(config: configuration, layerIdx: 0)
        let shared = MLXVLM.Gemma4TextAttention(config: configuration, layerIdx: 3)
        let owningKeys = owning.parameters().flattened().map(\.0)
        let sharedKeys = shared.parameters().flattened().map(\.0)
        XCTAssertTrue(owningKeys.contains { $0.hasPrefix("k_proj.") })
        XCTAssertTrue(sharedKeys.contains { $0.hasPrefix("q_proj.") })
        XCTAssertFalse(sharedKeys.contains { $0.hasPrefix("k_proj.") || $0.hasPrefix("v_proj.") || $0.hasPrefix("k_norm.") })
    }

    func testStaleShardIndexFallsBackToActualTopLevelModelFiles() throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("shards-\(UUID())")
        try FileManager.default.createDirectory(at: root.appendingPathComponent("aux"), withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        for name in ["model-00001.safetensors", "weight.safetensors", "projector.safetensors", "aux/model.safetensors"] {
            try Data().write(to: root.appendingPathComponent(name))
        }
        try #"{"weight_map":{"layer":"missing.safetensors"}}"#.write(to: root.appendingPathComponent("model.safetensors.index.json"), atomically: true, encoding: .utf8)
        XCTAssertEqual(try safetensorWeightURLs(in: root).map(\.lastPathComponent), ["model-00001.safetensors"])
        try #"{"weight_map":{"layer":"aux/model.safetensors"}}"#.write(to: root.appendingPathComponent("model.safetensors.index.json"), atomically: true, encoding: .utf8)
        XCTAssertEqual(try safetensorWeightURLs(in: root), [root.appendingPathComponent("aux/model.safetensors")])
    }

    @MainActor
    func testGenericPrefillChecksCancellationBeforeTheFirstChunk() async {
        let model = Build290PrefillModel()
        let task = Task { () -> Bool in
            do {
                _ = try model.prepare(.init(tokens: MLXArray(Array(0..<32))), cache: [], state: nil, windowSize: 4)
                return false
            } catch { return error is CancellationError }
        }
        task.cancel()
        let cancelled = await task.value
        XCTAssertTrue(cancelled)
    }

    func testGatedDeltaUsesCompleteNonAlignedHeadDimensions() {
        let q = MLXArray.ones([1, 2, 1, 8]) * 0.1
        let k = MLXArray.ones([1, 2, 1, 8]) * 0.2
        let v = MLXArray.ones([1, 2, 1, 4])
        let (output, state) = gatedDeltaUpdate(q: q, k: k, v: v,
            a: MLXArray.zeros([1, 2, 1]), b: MLXArray.zeros([1, 2, 1]),
            aLog: MLXArray.zeros([1]), dtBias: MLXArray.zeros([1]))
        eval(output, state)
        XCTAssertEqual(output.shape, [1, 2, 1, 4])
        XCTAssertEqual(state.shape, [1, 1, 4, 8])
        XCTAssertTrue(output.asArray(Float.self).allSatisfy { $0.isFinite && $0 > 0 })
    }
}


extension Build290EngineTests {
    func testN11PartialSafetensorsLoadsWithScopedByteProgress() throws {
        try withLoadProgressHandler({ _ in }) {
            for vlm in [false, true] {
                try assertQ7PackageLoads(vlm: vlm, metadata: ["format": "mlx"], partial: true,
                    indexed: true, includesHead: true)
            }
        }
    }

    func testQ11RealMLXAndVLMLoadersReadCompletePartsInPlaceWithAndWithoutMTP() throws {
        for vlm in [false, true] {
            for indexed in [false, true] {
                for includesHead in [false, true] {
                    try assertQ7PackageLoads(vlm: vlm, metadata: ["format": "mlx"], partial: true,
                        indexed: indexed, includesHead: includesHead)
                }
            }
        }
    }
}

private struct P1ATokenIterator: TokenIteratorProtocol {
    let tokens: [Int]
    var tokenCount = 0
    var maxTokens: Int? { tokens.count }
    let promptPrefillTime: TimeInterval = 0
    mutating func next() -> Int? {
        guard tokenCount < tokens.count else { return nil }
        defer { tokenCount += 1 }; return tokens[tokenCount]
    }
}

extension Build290EngineTests {
    private func p1aTokenizer(decoder: [String: Any]?, cleanup: Bool = true) async throws -> any MLXLMCommon.Tokenizer {
        let root = TestFixtureDirectory.root.appendingPathComponent("p1a-tokenizer-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let visibleBytes = Array(33...126) + Array(161...172) + Array(174...255)
        var alphabet: [String] = []; var extensionIndex = 0
        for byte in 0...255 {
            if visibleBytes.contains(byte) { alphabet.append(String(UnicodeScalar(byte)!)) }
            else { alphabet.append(String(UnicodeScalar(256 + extensionIndex)!)); extensionIndex += 1 }
        }
        // GPT-2 byte mapping assigns missing bytes in ascending order.
        var vocab = Dictionary(uniqueKeysWithValues: alphabet.enumerated().map { ($0.element, $0.offset) })
        vocab["▁Hello"] = 300; vocab["▁world"] = 301; vocab["<special>"] = 302
        for byte in 0...255 { vocab[String(format: "<0x%02X>", byte)] = 400 + byte }
        var data: [String: Any] = ["version": "1.0", "model": ["type": "BPE", "vocab": vocab, "merges": []],
            "added_tokens": [["id": 302, "content": "<special>", "special": true]]]
        if let decoder { data["decoder"] = decoder }
        try JSONSerialization.data(withJSONObject: data).write(to: root.appendingPathComponent("tokenizer.json"))
        try JSONSerialization.data(withJSONObject: ["tokenizer_class": "PreTrainedTokenizer", "clean_up_tokenization_spaces": cleanup])
            .write(to: root.appendingPathComponent("tokenizer_config.json"))
        return try await LocalTokenizerLoader().load(from: root)
    }

    func testIncrementalFactoryUnicodeCleanupSpecialsAndConfigParity() async throws {
        let byteLevel: [String: Any] = ["type": "ByteLevel"]
        for decoder in [byteLevel, ["type": "Sequence", "decoders": [byteLevel]], ["type": "ByteFallback"]] {
            for cleanup in [false, true] {
                let tokenizer = try await p1aTokenizer(decoder: decoder, cleanup: cleanup)
                let fallback = decoder["type"] as? String == "ByteFallback"
                let samples = ["Hello . I 'm here , are n't you ?", "🙂e\u{301}中文\r\n👩🏽‍💻", "\u{fffd}", " ' m 's 've 're !", "line\nline", ""]
                for text in samples {
                    var ids = text.utf8.map { Int($0) + (fallback ? 400 : 0) }
                    ids += [302, fallback ? 400 + 0xF0 : 0xF0, fallback ? 400 + 0x9F : 0x9F]
                    for skip in [false, true] {
                        var stream = try XCTUnwrap(tokenizer.makeIncrementalDecoder(skipSpecialTokens: skip))
                        var output = ""
                        for id in ids { output += stream.append(token: id) }
                        output += stream.finish()
                        XCTAssertEqual(output, tokenizer.decode(tokenIds: ids, skipSpecialTokens: skip), "\(decoder), \(cleanup), \(skip), \(text)")
                        XCTAssertEqual(stream.finish(), "")
                        XCTAssertEqual(stream.append(token: 65), "")
                    }
                }
            }
        }
        for decoder: [String: Any]? in [nil, ["type": "Metaspace", "replacement": "▁", "prepend_scheme": "always"],
                                       ["type": "Metaspace", "replacement": "▁", "prepend_scheme": "never"]] {
            let tokenizer = try await p1aTokenizer(decoder: decoder)
            var stream = try XCTUnwrap(tokenizer.makeIncrementalDecoder(skipSpecialTokens: false))
            let ids = [300, 301, 302]
            XCTAssertEqual(ids.map { stream.append(token: $0) }.joined() + stream.finish(), tokenizer.decode(tokenIds: ids))
        }
        let unsupported = try await p1aTokenizer(decoder: ["type": "WordPiece", "prefix": "##", "cleanup": true])
        XCTAssertNil(unsupported.makeIncrementalDecoder(skipSpecialTokens: false))
        var empty = NaiveStreamingDetokenizer(tokenizer: unsupported)
        XCTAssertNil(empty.finish(), "Unsupported decoders need no empty decode at terminal")
        var compatibility = NaiveStreamingDetokenizer(tokenizer: unsupported)
        XCTAssertFalse(compatibility.usesIncrementalDecoding)
        XCTAssertNotNil(compatibility.incrementalDecodingUnsupportedReason)
        compatibility.append(token: 65)
        XCTAssertEqual(compatibility.next(), "A")
    }

    func testIncrementalObserverForwardsFactoryWithoutGrowingTokenHistory() async throws {
        let base = try await p1aTokenizer(decoder: ["type": "ByteLevel"])
        let recorder = MLXRawXMLRecorder()
        let observed = MLXObservingTokenizer(base: base, observe: { recorder.observe($0) })
        _ = observed.eosToken
        var detokenizer = NaiveStreamingDetokenizer(tokenizer: observed)
        XCTAssertTrue(detokenizer.usesIncrementalDecoding)
        var output = ""
        for token in "🙂e\u{301} .".utf8 {
            detokenizer.append(token: Int(token)); output += detokenizer.next() ?? ""
        }
        output += detokenizer.finish() ?? ""
        XCTAssertEqual(output, "🙂e\u{301}.")
        XCTAssertEqual(MLXRawXMLReconstruction.replay(recorder.snapshot()).passes.first?.text, output)
        XCTAssertTrue(MLXRawXMLReconstruction.replay(recorder.snapshot()).isComplete)
        var long = NaiveStreamingDetokenizer(tokenizer: base)
        var bytes = 0
        for _ in 0..<100_000 { long.append(token: 97); bytes += long.next()?.utf8.count ?? 0 }
        bytes += long.finish()?.utf8.count ?? 0
        XCTAssertEqual(bytes, 100_000)
        XCTAssertTrue(long.segmentTokens.isEmpty, "Supported decoding never stores the growing line")
    }

    func testActualTokenLoopFlushesCleanupAndIncompleteUnicodeAtTerminal() async throws {
        let tokenizer = try await p1aTokenizer(decoder: ["type": "ByteLevel"])
        for ids in [[65, 32], [65, 0xF0, 0x9F], Array("Hello '".utf8).map(Int.init)] {
            let (stream, producer) = MLXLMCommon.generateTask(promptTokenCount: 1,
                modelConfiguration: .init(id: "p1a-no-weights"), tokenizer: tokenizer,
                iterator: P1ATokenIterator(tokens: ids))
            var output = ""; var ended = false
            for await event in stream {
                if case .chunk(let text) = event { XCTAssertFalse(ended); output += text }
                if case .info = event { ended = true }
            }
            await producer.value
            XCTAssertTrue(ended)
            XCTAssertEqual(output, tokenizer.decode(tokenIds: ids), "\(ids)")
        }
    }
}

extension Build290EngineTests {
    func testBoundaryObserverFlushesTerminalTextInSyncAndAsyncIterators() async throws {
        let tokenizer = try await p1aTokenizer(decoder: ["type": "ByteLevel"])
        for ids in [[65, 32], [65, 0xF0, 0x9F], [65, 32, 999], [65, 0xF0, 0x9F, 999]] {
            for asynchronous in [false, true] {
                let capture = AgentStoppedPassCapture()
                let pass = AgentPassCapture()
                var iterator = AgentPassScope.$current.withValue(pass) {
                    AgentForeignRoleBoundaryTokenIterator(P1ATokenIterator(tokens: ids), tokenizer: tokenizer,
                        markers: ["<foreign>"], state: .init(), capture: capture, stopToken: nil, terminalTokenIDs: [999])
                }
                var sampled: [Int] = []
                if asynchronous { while let token = await iterator.nextAsync() { sampled.append(token) } }
                else { while let token = iterator.next() { sampled.append(token) } }
                XCTAssertEqual(sampled, ids)
                XCTAssertEqual(capture.snapshot, tokenizer.decode(tokenIds: ids))
                XCTAssertEqual(pass.producerByteEnd, capture.snapshot.utf8.count)
            }
        }
    }
}

final class QwenHybridMTPLoaderTests: XCTestCase {
    override class func setUp() { super.setUp(); TestProcessRegistry.shared.install() }
    private let config = Data(#"{"model_type":"qwen3_5","text_config":{"model_type":"qwen3_5_text","hidden_size":8,"num_hidden_layers":2,"intermediate_size":16,"num_attention_heads":1,"num_key_value_heads":1,"head_dim":8,"partial_rotary_factor":0.5,"linear_num_value_heads":1,"linear_num_key_heads":1,"linear_key_head_dim":8,"linear_value_head_dim":8,"linear_conv_kernel_dim":4,"vocab_size":32,"full_attention_interval":2,"mtp_num_hidden_layers":1,"tie_word_embeddings":false},"vision_config":{"model_type":"qwen3_5","depth":1,"hidden_size":8,"intermediate_size":16,"out_hidden_size":8,"num_heads":1,"patch_size":2,"spatial_merge_size":1,"temporal_patch_size":1,"num_position_embeddings":4}}"#.utf8)
    private func model(vlm: Bool, wide: Bool = false) throws -> any HybridMTPModel {
        let config = wide ? Data(String(decoding: self.config, as: UTF8.self)
            .replacingOccurrences(of: ":8", with: ":32").replacingOccurrences(of: ":16", with: ":64").utf8) : self.config
        if vlm { return MLXVLM.Qwen35(try JSONDecoder().decode(MLXVLM.Qwen35Configuration.self, from: config)) }
        return MLXLLM.Qwen35Model(try JSONDecoder().decode(MLXLLM.Qwen35Configuration.self, from: config))
    }
    func testVLMWindowedAndWarmPreparePreserveMTPAndAuxiliaryState() throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("n6-warm-mtp-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let source = try model(vlm: true)
        let head = QwenHybridMTPHead(.init(hiddenSize: 8, intermediateSize: 16,
            attentionHeads: 1, kvHeads: 1, headDim: 8, rmsNormEps: 1e-6,
            attentionBias: false, partialRotaryFactor: 0.5, ropeTheta: 100000,
            maxPositionEmbeddings: 128, ropeScaling: nil))
        var weights = Dictionary(uniqueKeysWithValues: source.parameters().flattened())
        weights.merge(Dictionary(uniqueKeysWithValues: head.parameters().flattened().map {
            ("language_model.mtp." + $0.0, $0.1)
        })) { _, b in b }
        try save(arrays: weights, metadata: ["format": "mlx"], url: root.appendingPathComponent("model.safetensors"))
        let target = try model(vlm: true)
        try QwenHybridMTPRuntime.$loadHeads.withValue(true) { try loadWeights(modelDirectory: root, model: target) }
        let sentinel = LMOutput.Key<String>("n6.auxiliary")
        for warm in [false, true] {
            let cache = target.newCache(parameters: nil)
            var state = LMOutput.State(); state[mtpEmitFlagKey] = true; state[sentinel] = "preserved"
            if warm {
                let prefix = target(.init(tokens: MLXArray([[2, 5, 1, 7]])), cache: cache, state: state)
                state = try XCTUnwrap(prefix.state)
                eval(cache)
            }
            // Rank two plus a warm cache takes the production Agent tail route;
            // the cold case also exercises multiple internal prefill windows.
            var iterator = try TokenIterator(input: .init(tokens: MLXArray([[3, 4, 6, 2]])),
                model: target, cache: cache, state: state,
                parameters: .init(maxTokens: 8, temperature: 0, prefillStepSize: 2))
            XCTAssertEqual(iterator.state?[sentinel], "preserved")
            XCTAssertEqual(iterator.state?[mtpEmitFlagKey], true)
            XCTAssertEqual(iterator.state?[mtpInputTokensKey]?.size, 2)
            XCTAssertEqual(iterator.state?[mtpLastHiddenStatesKey]?.dim(1), 2)
            XCTAssertNotNil(iterator.state?.speculativeSnapshot())
            XCTAssertTrue(iterator.enableMTP())
            XCTAssertNotNil(iterator.next())
            iterator.finishGeneration()
            XCTAssertGreaterThan(iterator.speculativeDecodingTelemetry?.draftModelCallCount ?? 0, 0)
        }
    }

    func testSeparateAndIndexedCompletedPartLoadEveryHeadTensorAndLeaveBaseUnchanged() throws {
        for vlm in [false, true] {
            for indexed in [false, true] {
                for partial in [false, true] {
                    for indexIncludesHead in (indexed ? [false, true] : [false]) {
                    let root = TestFixtureDirectory.root.appendingPathComponent("p7-head-\(UUID())")
                    try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
                    defer { try? FileManager.default.removeItem(at: root) }
                    let source = try model(vlm: vlm)
                    let head = QwenHybridMTPHead(.init(hiddenSize: 8, intermediateSize: 16,
                        attentionHeads: 1, kvHeads: 1, headDim: 8, rmsNormEps: 1e-6,
                        attentionBias: false, partialRotaryFactor: 0.5, ropeTheta: 100000,
                        maxPositionEmbeddings: 128, ropeScaling: nil))
                    let base = Dictionary(uniqueKeysWithValues: source.parameters().flattened())
                    let heads = Dictionary(uniqueKeysWithValues: head.parameters().flattened().enumerated().map {
                        ("language_model.mtp." + $0.element.0,
                         MLXArray.ones($0.element.1.shape) * Float($0.offset + 1) / 100)
                    })
                    let name = "model.safetensors", baseURL = root.appendingPathComponent(name + (partial ? ".part" : ""))
                    try saveToData(arrays: base, metadata: ["format": "mlx"]).write(to: baseURL)
                    try save(arrays: heads, metadata: ["format": "mlx"], url: root.appendingPathComponent("model-mtp.safetensors"))
                    if indexed {
                        var map = base.mapValues { _ in name }
                        if indexIncludesHead { map.merge(heads.mapValues { _ in "model-mtp.safetensors" }) { _, b in b } }
                        try JSONSerialization.data(withJSONObject: ["weight_map": map]).write(to: root.appendingPathComponent("model.safetensors.index.json"))
                    }
                    let identity = try BoundedFileReader.identity(at: baseURL)
                    let target = try model(vlm: vlm)
                    try QwenHybridMTPRuntime.$loadHeads.withValue(true) { try loadWeights(modelDirectory: root, model: target) }
                    XCTAssertTrue(target.hasMTPHead)
                    let actual = Dictionary(uniqueKeysWithValues: target.parameters().flattened())
                    XCTAssertEqual(Set(actual.keys), Set(base.keys).union(heads.keys))
                    for (key, expected) in base.merging(heads, uniquingKeysWith: { _, b in b }) {
                        let loaded = try XCTUnwrap(actual[key], key)
                        XCTAssertEqual(loaded.asArray(Float.self), expected.asArray(Float.self), key)
                    }
                    XCTAssertEqual(try BoundedFileReader.identity(at: baseURL), identity)
                    // A real tiny GDN + full-attention model, using the loaded
                    // trained-head module, must match an independent batched reference.
                    let params = GenerateParameters(maxTokens: 48, temperature: 0)
                    let input = LMInput(tokens: MLXArray([2, 5, 1, 7]))
                    var state = LMOutput.State(); state[mtpEmitFlagKey] = true
                    let reference = try batchedGreedyReference(target, prompt: [2, 5, 1, 7], count: 48)
                    var b = try TokenIterator(input: input, model: target, state: state, parameters: params)
                    XCTAssertTrue(b.enableMTP())
                    var mtp: [Int] = []
                    while let t = b.next() { mtp.append(t) }; b.finishGeneration()
                    XCTAssertEqual(mtp.count, 48)
                    XCTAssertEqual(mtp, reference)
                    XCTAssertGreaterThan(b.speculativeDecodingTelemetry?.draftModelCallCount ?? 0, 0)
                    }
                }
            }
        }
    }
    /// Direct target/head calls provide the reference without using TokenIterator
    /// or its verifier. Each rejected two-token block restores the committed cache.
    private func batchedGreedyReference(_ model: any HybridMTPModel, prompt: [Int], count: Int, kvBits: Int? = nil) throws -> [Int] {
        var cache = model.newCache(parameters: nil)
        let headCache = model.newMTPCache()
        var state = LMOutput.State(); state[mtpEmitFlagKey] = true
        let initial: LMOutput
        switch try model.prepare(.init(tokens: MLXArray(prompt)), cache: cache, state: state, windowSize: nil) {
        case .logits(let output): initial = output
        case .tokens(let text): initial = model(text[.newAxis], cache: cache, state: state)
        }
        state = try XCTUnwrap(initial.state)
        if let kvBits {
            XCTAssertGreaterThan(quantizeKVCacheForMemoryRecovery(cache: &cache, bits: kvBits, groupSize: 32).convertedLayerCount, 0)
        }
        var pending = argMax(initial.logits[0..., -1, 0...], axis: -1).item(Int.self)
        var hidden = try XCTUnwrap(state[mtpLastHiddenStatesKey])
        let prefillTokens = try XCTUnwrap(state[mtpInputTokensKey]).flattened().asArray(Int32.self).map(Int.init)
        var conditioningTokens = Array(prefillTokens.dropFirst())
        var conditioningHidden: MLXArray? = prefillTokens.count > 1 ? hidden[0..., ..<(prefillTokens.count - 1), 0...] : nil
        var tokens: [Int] = []
        while tokens.count < count {
            let current = pending
            if tokens.count + 1 == count { tokens.append(current); break }
            var headHidden = hidden[0..., (-1)..., 0...]
            if let conditioningHidden { headHidden = concatenated([conditioningHidden, headHidden], axis: 1) }
            let draft = argMax(model.mtpLogits(tokens: MLXArray(conditioningTokens + [current])[.newAxis, 0...],
                hidden: headHidden, cache: headCache)[0..., -1, 0...], axis: -1).item(Int.self)
            let snapshot = cache.map { $0.copy() }
            eval(snapshot)
            let snapshotState = try XCTUnwrap(state.speculativeSnapshot())
            let output = model(.init(tokens: MLXArray([[current, draft]])), cache: cache, state: state)
            eval(output.logits)
            let next = argMax(output.logits[0..., 0, 0...], axis: -1).item(Int.self)
            tokens.append(current)
            if next == draft {
                tokens.append(draft)
                state = try XCTUnwrap(output.state)
                hidden = try XCTUnwrap(state[mtpLastHiddenStatesKey])
                conditioningTokens = [draft]
                conditioningHidden = hidden[0..., ..<1, 0...]
                pending = argMax(output.logits[0..., 1, 0...], axis: -1).item(Int.self)
            } else {
                cache = snapshot
                let replay = model(.init(tokens: MLXArray([[current]])), cache: cache, state: snapshotState)
                eval(replay.logits, cache)
                state = try XCTUnwrap(replay.state)
                hidden = try XCTUnwrap(state[mtpLastHiddenStatesKey])
                conditioningTokens = []; conditioningHidden = nil
                pending = next
            }
        }
        return tokens
    }
    func testMixedQuantizedHeadKeepsFP16ProjectionAndLoadsQuantizedAttention() throws {
        for vlm in [false, true] {
            let root = TestFixtureDirectory.root.appendingPathComponent("p7-quant-head-\(UUID())")
            try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
            defer { try? FileManager.default.removeItem(at: root) }
            let source = try model(vlm: vlm, wide: true)
            let head = QwenHybridMTPHead(.init(hiddenSize: 32, intermediateSize: 64,
                attentionHeads: 1, kvHeads: 1, headDim: 32, rmsNormEps: 1e-6,
                attentionBias: false, partialRotaryFactor: 0.5, ropeTheta: 100000,
                maxPositionEmbeddings: 128, ropeScaling: nil))
            let projection = try XCTUnwrap(Dictionary(uniqueKeysWithValues: head.parameters().flattened())["fc.weight"])
            try head.update(parameters: ModuleParameters.unflattened(["fc.weight": projection.asType(.float16)]))
            quantize(model: head) { path, _ in path == "fc" ? nil : (groupSize: 32, bits: 4, mode: .affine) }
            var weights = Dictionary(uniqueKeysWithValues: source.parameters().flattened())
            let heads = Dictionary(uniqueKeysWithValues: head.parameters().flattened().map { ("language_model.mtp." + $0.0, $0.1) })
            weights.merge(heads) { _, b in b }
            try save(arrays: weights, metadata: ["format": "mlx"], url: root.appendingPathComponent("model.safetensors"))
            let target = try model(vlm: vlm, wide: true)
            try QwenHybridMTPRuntime.$loadHeads.withValue(true) {
                try loadWeights(modelDirectory: root, model: target, quantization: .init(groupSize: 32, bits: 4))
            }
            let loaded = Dictionary(uniqueKeysWithValues: target.parameters().flattened())
            XCTAssertNil(loaded["language_model.mtp.fc.scales"])
            XCTAssertEqual(loaded["language_model.mtp.fc.weight"]?.dtype, .float16)
            XCTAssertNotNil(loaded["language_model.mtp.layers.0.self_attn.q_proj.scales"])
            for (key, expected) in heads {
                XCTAssertEqual(try XCTUnwrap(loaded[key]).asType(.float32).asArray(Float.self), expected.asType(.float32).asArray(Float.self), key)
            }
            var state = LMOutput.State(); state[mtpEmitFlagKey] = true
            var iterator = try TokenIterator(input: .init(tokens: MLXArray([2, 5, 1, 7])), model: target,
                state: state, parameters: .init(maxTokens: 8, temperature: 0))
            XCTAssertTrue(iterator.enableMTP())
            XCTAssertNotNil(iterator.next()); iterator.finishGeneration()

            // Exercise actual GDN + attention kernels with frozen affine KV,
            // rather than inferring compatibility from tensor-copy fixtures.
            let reference = try batchedGreedyReference(target, prompt: [2, 5, 1, 7], count: 24, kvBits: 8)
            var quantized = try TokenIterator(input: .init(tokens: MLXArray([2, 5, 1, 7])), model: target,
                state: state, parameters: .init(maxTokens: 24, temperature: 0))
            XCTAssertTrue(quantized.prepareCacheForNextToken {
                XCTAssertGreaterThan(quantizeKVCacheForMemoryRecovery(cache: &$0, bits: 8, groupSize: 32).convertedLayerCount, 0)
            })
            XCTAssertTrue(quantized.enableMTP())
            var tokens: [Int] = []
            while let token = quantized.next() { tokens.append(token) }
            quantized.finishGeneration()
            XCTAssertEqual(tokens, reference, "Frozen quantized KV uses the P7 batched target distribution")
            XCTAssertGreaterThan(quantized.speculativeDecodingTelemetry?.draftModelCallCount ?? 0, 0)
        }
    }
    /// qwen3_5_moe packages (Qwen3.6-35B-A3B) ship a head whose MLP is the
    /// target's sparse block: router, switch_mlp experts and gated shared expert.
    private func sparseModel(vlm: Bool) throws -> any HybridMTPModel {
        let config = Data(String(decoding: self.config, as: UTF8.self)
            .replacingOccurrences(of: #""model_type":"qwen3_5","text_config""#, with: #""model_type":"qwen3_5_moe","text_config""#)
            .replacingOccurrences(of: #""model_type":"qwen3_5_text""#, with: #""model_type":"qwen3_5_moe_text","num_experts":4,"num_experts_per_tok":2,"moe_intermediate_size":8,"shared_expert_intermediate_size":8"#)
            .utf8)
        if vlm { return MLXVLM.Qwen35MoE(try JSONDecoder().decode(MLXVLM.Qwen35Configuration.self, from: config)) }
        return MLXLLM.Qwen35MoEModel(try JSONDecoder().decode(MLXLLM.Qwen35Configuration.self, from: config))
    }
    private func sparseHead() -> QwenHybridMTPHead {
        QwenHybridMTPHead(.init(hiddenSize: 8, intermediateSize: 16, attentionHeads: 1, kvHeads: 1, headDim: 8,
            rmsNormEps: 1e-6, attentionBias: false, partialRotaryFactor: 0.5, ropeTheta: 100000,
            maxPositionEmbeddings: 128, ropeScaling: nil, numExperts: 4, numExpertsPerTok: 2,
            moeIntermediateSize: 8, sharedExpertIntermediateSize: 8, normTopkProb: true))
    }

    func testN7SparseHeadLoadsEveryExpertTensorAndMatchesGreedyReference() throws {
        for vlm in [false, true] {
            let root = TestFixtureDirectory.root.appendingPathComponent("n7-moe-head-\(UUID())")
            try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
            defer { try? FileManager.default.removeItem(at: root) }
            let source = try sparseModel(vlm: vlm)
            let base = Dictionary(uniqueKeysWithValues: source.parameters().flattened())
            XCTAssertTrue(base.keys.contains { $0.contains("layers.0.mlp.switch_mlp.gate_proj") }, "fixture must be sparse")
            let heads = Dictionary(uniqueKeysWithValues: sparseHead().parameters().flattened().map {
                ("language_model.mtp." + $0.0, $0.1)
            })
            for name in ["layers.0.mlp.gate.weight", "layers.0.mlp.switch_mlp.down_proj.weight",
                         "layers.0.mlp.shared_expert.up_proj.weight", "layers.0.mlp.shared_expert_gate.weight"] {
                XCTAssertNotNil(heads["language_model.mtp." + name], name)
            }
            try save(arrays: base.merging(heads) { _, b in b }, metadata: ["format": "mlx"],
                url: root.appendingPathComponent("model.safetensors"))
            let target = try sparseModel(vlm: vlm)
            try QwenHybridMTPRuntime.$loadHeads.withValue(true) { try loadWeights(modelDirectory: root, model: target) }
            XCTAssertTrue(target.hasMTPHead)
            let actual = Dictionary(uniqueKeysWithValues: target.parameters().flattened())
            XCTAssertEqual(Set(actual.keys), Set(base.keys).union(heads.keys))
            for (key, expected) in heads {
                XCTAssertEqual(try XCTUnwrap(actual[key], key).asArray(Float.self), expected.asArray(Float.self), key)
            }
            let reference = try batchedGreedyReference(target, prompt: [2, 5, 1, 7], count: 32)
            var state = LMOutput.State(); state[mtpEmitFlagKey] = true
            var iterator = try TokenIterator(input: .init(tokens: MLXArray([2, 5, 1, 7])), model: target,
                state: state, parameters: .init(maxTokens: 32, temperature: 0))
            XCTAssertTrue(iterator.enableMTP())
            var tokens: [Int] = []
            while let token = iterator.next() { tokens.append(token) }
            iterator.finishGeneration()
            XCTAssertEqual(tokens, reference)
            XCTAssertGreaterThan(iterator.speculativeDecodingTelemetry?.draftModelCallCount ?? 0, 0)
        }
    }

    func testN7SparseTargetWithDenseOrPartialHeadKeepsBaseModelLoadable() throws {
        let dense = QwenHybridMTPHead(.init(hiddenSize: 8, intermediateSize: 16, attentionHeads: 1, kvHeads: 1,
            headDim: 8, rmsNormEps: 1e-6, attentionBias: false, partialRotaryFactor: 0.5, ropeTheta: 100000,
            maxPositionEmbeddings: 128, ropeScaling: nil))
        let sparse = Dictionary(uniqueKeysWithValues: sparseHead().parameters().flattened())
        let candidates: [[String: MLXArray]] = [
            Dictionary(uniqueKeysWithValues: dense.parameters().flattened()),
            sparse.filter { !$0.key.contains("switch_mlp") },
        ]
        for vlm in [false, true] {
            for candidate in candidates {
                let root = TestFixtureDirectory.root.appendingPathComponent("n7-moe-mismatch-\(UUID())")
                try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
                defer { try? FileManager.default.removeItem(at: root) }
                let base = Dictionary(uniqueKeysWithValues: try sparseModel(vlm: vlm).parameters().flattened())
                let heads = Dictionary(uniqueKeysWithValues: candidate.map { ("language_model.mtp." + $0.key, $0.value) })
                try save(arrays: base.merging(heads) { _, b in b }, metadata: ["format": "mlx"],
                    url: root.appendingPathComponent("model.safetensors"))
                let target = try sparseModel(vlm: vlm)
                try QwenHybridMTPRuntime.$loadHeads.withValue(true) { try loadWeights(modelDirectory: root, model: target) }
                XCTAssertFalse(target.hasMTPHead)
                XCTAssertEqual(Set(target.parameters().flattened().map(\.0)), Set(base.keys))
            }
        }
    }

    func testUnknownOptionalHeadMetadataKeepsBaseModelsLoadable() throws {
        let data = Data(String(decoding: config, as: UTF8.self)
            .replacingOccurrences(of: "\"mtp_num_hidden_layers\":1", with: "\"mtp_num_hidden_layers\":\"unknown\",\"mtp_use_dedicated_embeddings\":[]").utf8)
        let a = MLXLLM.Qwen35Model(try JSONDecoder().decode(MLXLLM.Qwen35Configuration.self, from: data))
        let b = MLXVLM.Qwen35(try JSONDecoder().decode(MLXVLM.Qwen35Configuration.self, from: data))
        XCTAssertFalse(a.hasMTPHead); XCTAssertFalse(b.hasMTPHead)
    }

    func testSDKHeadLoadingRequiresExplicitOptIn() throws {
        XCTAssertFalse(QwenHybridMTPRuntime.loadHeads)
        XCTAssertFalse(try model(vlm: false).hasMTPHead)
        XCTAssertFalse(try model(vlm: true).hasMTPHead)
    }
}

/// Metadata-only parity against installed packages. No model loader or weights
/// are involved; the normal suite skips this machine-dependent matrix.
final class RealTokenizerParityTests: XCTestCase {
    override class func setUp() { super.setUp(); TestProcessRegistry.shared.install() }

    func testInstalledTokenizerStreamingParity() async throws {
        let environment = ProcessInfo.processInfo.environment
        guard environment["LLMINI_TOKENIZER_PARITY"] == "1" else {
            throw XCTSkip("Set LLMINI_TOKENIZER_PARITY=1 for installed tokenizer JSON parity (no weights)")
        }
        guard let configuredRoots = environment["LLMINI_TOKENIZER_PARITY_ROOTS"],
              !configuredRoots.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw XCTSkip("Set LLMINI_TOKENIZER_PARITY_ROOTS to newline-separated tokenizer search roots")
        }
        let roots = configuredRoots.components(separatedBy: "\n")
        var packages = Set<URL>()
        for root in roots where !root.isEmpty {
            var discoveryError: Error?
            let files = try XCTUnwrap(FileManager.default.enumerator(at: URL(fileURLWithPath: root),
                includingPropertiesForKeys: [.isRegularFileKey], options: [.skipsHiddenFiles],
                errorHandler: { _, error in discoveryError = error; return true }), "Cannot enumerate tokenizer root: \(root)")
            for case let file as URL in files {
                if file.lastPathComponent == "tokenizer.json",
                   try file.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile == true {
                    packages.insert(file.deletingLastPathComponent().standardizedFileURL)
                }
            }
            if let discoveryError { throw discoveryError }
        }
        XCTAssertFalse(packages.isEmpty, "Opted-in roots must contain real tokenizer JSON packages")
        var results: [[String: Any]] = []
        for package in packages.sorted(by: { $0.path < $1.path }) {
            // One package per autorelease pool at load time, and no retained
            // tokenizer across packages. Only these two owner files are read.
            do {
                let result = try await checkPackage(package)
                results.append(result)
                print("TOKENIZER PARITY \(package.path): \(result)")
            } catch {
                results.append(["package": package.path, "error": String(describing: error)])
                XCTFail("\(package.path): \(error)")
            }
        }
        if let output = environment["LLMINI_TOKENIZER_PARITY_OUTPUT"] {
            try JSONSerialization.data(withJSONObject: results, options: [.prettyPrinted, .sortedKeys])
                .write(to: URL(fileURLWithPath: output), options: .atomic)
        }
    }

    private func checkPackage(_ package: URL) async throws -> [String: Any] {
        let staging = TestFixtureDirectory.root.appendingPathComponent("tokenizer-parity-\(UUID())")
        try FileManager.default.createDirectory(at: staging, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: staging) }
        var hashes: [String: String] = [:]
        var metadata = Data()
        for name in ["tokenizer.json", "tokenizer_config.json"] {
            let bytes = try Data(contentsOf: package.appendingPathComponent(name))
            hashes[name] = SHA256.hash(data: bytes).map { String(format: "%02x", $0) }.joined()
            try bytes.write(to: staging.appendingPathComponent(name))
            if name == "tokenizer.json" { metadata = bytes }
        }
        // Staging prevents LocalTokenizerLoader from reading optional Jinja or
        // any other files in the owner's package.
        let tokenizer = try await LocalTokenizerLoader().load(from: staging)
        let json = try XCTUnwrap(JSONSerialization.jsonObject(with: metadata) as? [String: Any])
        let added = json["added_tokens"] as? [[String: Any]] ?? []
        let specials = added.filter { $0["special"] as? Bool == true }.compactMap { $0["content"] as? String }
        let corpus: [(String, String)] = [
            ("russian", "Съешь ещё этих мягких французских булок, да выпей чаю. ё Й е\u{301}"),
            ("chinese", "中文简体與繁體：你好，世界！龘𠮷"),
            ("japanese", "日本語の文章。ひらがな、カタカナ、漢字。辻󠄀"),
            ("emoji-zwj", "👩🏽‍💻👨‍👩‍👧‍👦🏳️‍🌈🧑🏿‍🚀❤️‍🔥🇵🇭"),
            ("arabic-rtl", "مرحبا بالعالم، العربية ١٢٣ \u{202B}RTL: نص\u{202C} \u{2067}اختبار\u{2069}"),
            ("code-crlf", "func test() {\r\n\tlet x = \"中文🙂\"\r\n\t// tab\tend\r\n}\r\n"),
            ("long-line", String(repeating: "ab Я中🙂e\u{301}\t", count: 1024)),
            ("controls", "A\0B\u{01}\u{07}\u{1B}\t\r\n\r Z"),
            ("special-tokens", "before" + specials.joined(separator: " x ") + "after"),
            ("rare-byte-pieces", "𐍈𠮷🫠\u{10FFFD}\u{0378}e\u{301}\u{200D}"),
            ("cleanup", "Hello . I 'm here , are n't you ? ' ve ' re ! \n"),
            ("empty", "")
        ]
        let failuresBefore = testRun?.failureCount ?? 0
        var streams = 0, tokens = 0, fallbackStreams = 0, byteLevelStreams = 0
        for (name, text) in corpus {
            for addSpecial in [false, true] {
                let ids = tokenizer.encode(text: text, addSpecialTokens: addSpecial)
                if !text.isEmpty { XCTAssertFalse(ids.isEmpty, "\(package.lastPathComponent)/\(name)") }
                tokens += ids.count
                try checkStream(ids, tokenizer: tokenizer, context: "\(package.lastPathComponent)/\(name)/special=\(addSpecial)")
                streams += 2 // Actual app detokenizer plus skip-special factory.
            }
        }
        // Explicit complete UTF-8 byte-fallback sequences supplement encode:
        // common characters can otherwise be represented entirely by merges.
        let bytePieces = "🙂𠮷e\u{301}".utf8.map { String(format: "<0x%02X>", $0) }
        let byteIDs = bytePieces.compactMap { piece -> Int? in
            guard let id = tokenizer.convertTokenToId(piece), tokenizer.convertIdToToken(id) == piece else { return nil }
            return id
        }
        if byteIDs.count == bytePieces.count {
            try checkStream(byteIDs, tokenizer: tokenizer, context: "\(package.lastPathComponent)/explicit-byte-fallback")
            streams += 2; tokens += byteIDs.count; fallbackStreams = 2
        }
        // ByteLevel packages represent fallback bytes with GPT-2's alphabet
        // rather than <0xNN>. Force one token per byte, including split ZWJ and
        // combining sequences, independently of each package's learned merges.
        if (json["decoder"] as? [String: Any])?["type"] as? String == "ByteLevel" {
            let visible = Set(Array(33...126) + Array(161...172) + Array(174...255))
            var alphabet: [String] = [], extensionIndex = 0
            for byte in 0...255 {
                let scalar = visible.contains(byte) ? byte : 256 + extensionIndex
                alphabet.append(String(UnicodeScalar(scalar)!))
                if !visible.contains(byte) { extensionIndex += 1 }
            }
            let pieces = "👩🏽‍💻𠮷e\u{301}".utf8.map { alphabet[Int($0)] }
            let byteIDs = try pieces.map { piece in
                let id = try XCTUnwrap(tokenizer.convertTokenToId(piece), "Missing byte piece: \(package.path)")
                XCTAssertEqual(tokenizer.convertIdToToken(id), piece)
                return id
            }
            try checkStream(byteIDs, tokenizer: tokenizer, context: "\(package.lastPathComponent)/explicit-byte-level")
            streams += 2; tokens += byteIDs.count; byteLevelStreams = 2
        }
        for (name, hash) in hashes {
            let bytes = try Data(contentsOf: package.appendingPathComponent(name))
            XCTAssertEqual(SHA256.hash(data: bytes).map { String(format: "%02x", $0) }.joined(), hash,
                "Owner tokenizer metadata changed during parity run")
        }
        return ["package": package.path, "sha256": hashes, "corpusCases": corpus.count,
                "streams": streams, "encodedTokens": tokens, "explicitByteFallbackStreams": fallbackStreams,
                "explicitByteLevelStreams": byteLevelStreams,
                "failures": (testRun?.failureCount ?? 0) - failuresBefore]
    }

    private func checkStream(_ ids: [Int], tokenizer: any MLXLMCommon.Tokenizer, context: String) throws {
        for skipSpecial in [false, true] {
            let expected = tokenizer.decode(tokenIds: ids, skipSpecialTokens: skipSpecial)
            let expectedBytes = Array(expected.utf8)
            XCTAssertFalse(expected.contains("\u{FFFD}"), "Full decode contains replacement: \(context)")
            var output = ""
            func consume(_ chunk: String) {
                XCTAssertNotNil(String(bytes: chunk.utf8, encoding: .utf8), context)
                XCTAssertFalse(chunk.contains("\u{FFFD}"), "Replacement emitted: \(context)")
                let start = output.utf8.count
                let bytes = Array(chunk.utf8)
                XCTAssertEqual(bytes, Array(expectedBytes.dropFirst(start).prefix(bytes.count)),
                    "Unstable emitted prefix: \(context), skip=\(skipSpecial), byte=\(start)")
                output += chunk
            }
            if skipSpecial {
                var decoder = try XCTUnwrap(tokenizer.makeIncrementalDecoder(skipSpecialTokens: true), context)
                for id in ids { consume(decoder.append(token: id)) }
                consume(decoder.finish())
                XCTAssertEqual(decoder.finish(), "", context)
                XCTAssertEqual(decoder.append(token: ids.first ?? 0), "", context)
            } else {
                var decoder = NaiveStreamingDetokenizer(tokenizer: tokenizer)
                XCTAssertTrue(decoder.usesIncrementalDecoding, "Unsupported incremental decoder: \(context)")
                for id in ids { decoder.append(token: id); consume(decoder.next() ?? "") }
                consume(decoder.finish() ?? "")
                XCTAssertNil(decoder.finish(), context)
                XCTAssertNil(decoder.next(), context)
            }
            XCTAssertEqual(Array(output.utf8), expectedBytes, "Full/stream byte parity: \(context), skip=\(skipSpecial)")
        }
    }
}

extension Build290EngineTests {
    func testN16CompactionPreservesRenderedSystemToolsAndFirstTaskPrefix() async throws {
        let tokenizer = try await p1aTokenizer(decoder: ["type": "ByteLevel"], cleanup: false)
        let task = "Implement the calculator e\u{301}"
        let first = task + "\n\n" + AgentPlanning.planHeader + "1. [>] Create Package.swift"
        let latest = "\n\n" + AgentPlanning.planHeader + "1. [x] Create Package.swift\n2. [>] Build"
        let messages: [Chat.Message] = [.system("Frozen system e\u{301}"), .user(first)]
            + (0..<12).flatMap { i in [Chat.Message.assistant("Reading \(i)"), .tool(String(repeating: "observation \(i) ", count: 400) + (i == 11 ? latest : ""))] }
        let compacted = AgentMeasuredTranscriptPolicy.compact(messages, task: task)
        XCTAssertEqual(compacted[0].content, messages[0].content)
        XCTAssertEqual(compacted[1].content, first, "Even an old plan suffix on the first task is immutable")
        let schema = #"[{"type":"function","function":{"name":"read_file","parameters":{"type":"object"}}}]"#
        let template = "{{ tools }}{% for m in messages %}<turn>{{ m.role }}\n{{ m.content }}<end>\n{% endfor %}"
        func render(_ rows: [Chat.Message]) throws -> [Int] {
            let text = try ChatTemplateRenderer.render(template: template,
                context: ["tools": schema, "messages": DefaultMessageGenerator().generate(messages: rows), "add_generation_prompt": false])
            return tokenizer.encode(text: text, addSpecialTokens: false)
        }
        let before = try render(messages), after = try render(compacted)
        let common = zip(before, after).prefix { $0 == $1 }.count
        let head = try render(Array(messages.prefix(2)))
        print("N16 compaction commonPrefixTokens=\(common) immutableHeadTokens=\(head.count)")
        XCTAssertGreaterThan(head.count, 100)
        XCTAssertGreaterThanOrEqual(common, head.count, "Rendered common prefix must cover schemas, system and the full first task")
        XCTAssertLessThan(after.count, before.count)
        let gguf = messages.map { GGUFChatMessage(role: $0.role.rawValue, content: $0.content) }
        XCTAssertEqual(AgentMeasuredTranscriptPolicy.compact(gguf, task: task).prefix(2).map(\.content), [messages[0].content, first])
    }
}
