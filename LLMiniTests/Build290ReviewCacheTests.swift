import Foundation
import XCTest
import MLX
import MLXNN
@testable import MLXLMCommon
@testable import LLMini

final class Build290ReviewCacheTests: XCTestCase {
    private func root() throws -> URL {
        let url = TestFixtureDirectory.root.appendingPathComponent("CacheReview290-\(UUID())")
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }
    private func state() -> [MLXArray] {
        let values = MLXArray([Float(0), 1, 2]).reshaped([1, 1, 3, 1])
        return [values, -values]
    }
    private func archive(at root: URL, type: String, fields: [String], arrays: [MLXArray]? = nil) throws -> URL {
        let url = root.appendingPathComponent("\(UUID()).safetensors")
        var metadata = ["2.0": type]
        for (index, value) in fields.enumerated() { metadata["0.0.\(index)"] = value }
        let arrays = arrays ?? state()
        try save(arrays: Dictionary(uniqueKeysWithValues: arrays.enumerated().map { ("0.\($0.offset)", $0.element) }),
            metadata: metadata, url: url)
        return url
    }

    func testMalformedFiveSixSevenFieldRotatingMetadataIsRejectedThroughRealDiskLoader() throws {
        let root = try root(); defer { try? FileManager.default.removeItem(at: root) }
        let base = ["0", "8", "4", "3", "3"]
        var cases: [[String]] = [Array(base.prefix(4)), base + ["modelNative", "false", "extra"]]
        for (index, value) in [(0,"-1"),(0,"8"),(1,"None"),(1,"0"),(2,"0"),(2,"-1"),(3,String(Int.max)),(1,String(Int.max)),(2,String(Int.max)),(3,"bad"),(3,"-1"),(3,"2"),(4,"4")] {
            var bad = base; bad[index] = value; cases.append(bad)
        }
        cases += [base + ["foreign"], base + ["modelNative", "notBool"], base + ["modelNative", "true"],
            ["0","8","4","3","2","requested","false"]]
        for fields in cases {
            let url = try archive(at: root, type: "RotatingKVCache", fields: fields)
            XCTAssertThrowsError(try loadPromptCache(url: url), fields.joined(separator: ","))
        }
        for fields in [base, base + ["requested"], base + ["requested", "false"]] {
            XCTAssertThrowsError(try loadPromptCache(url: archive(at: root, type: "RotatingKVCache", fields: fields, arrays: [])))
        }
        let full = MLXArray.zeros([1, 1, 8, 1])
        for suffix in [[], ["requested"], ["requested", "true"]] {
            XCTAssertThrowsError(try loadPromptCache(url: archive(at: root, type: "RotatingKVCache",
                fields: ["0","8","4","3","2"] + suffix, arrays: [full, full])))
        }
        for arrays in [[state()[0]], [MLXArray([Float(1)]), MLXArray([Float(1)])]] {
            XCTAssertThrowsError(try loadPromptCache(url: archive(at: root, type: "RotatingKVCache", fields: base, arrays: arrays)))
        }
    }

    func testLegacyAndCurrentRotatingMetadataRestoreAndContinueThroughDiskLoader() throws {
        let root = try root(); defer { try? FileManager.default.removeItem(at: root) }
        let base = ["0", "8", "4", "3", "3"]
        for fields in [base, base + ["requested"], base + ["modelNative", "false"]] {
            let (layers, _) = try loadPromptCache(url: archive(at: root, type: "RotatingKVCache", fields: fields))
            let cache = try XCTUnwrap(layers.first as? RotatingKVCache)
            XCTAssertEqual(cache.offset, 3)
            XCTAssertEqual(Array(cache.metaState.prefix(5)), base)
            let next = MLXArray([Float(3)]).reshaped([1, 1, 1, 1])
            _ = cache.update(keys: next, values: -next); eval(cache)
            XCTAssertEqual(cache.offset, 4)
            XCTAssertEqual(cache.state[0].flattened().asArray(Float.self), [0,1,2,3])
        }
    }

    func testEveryDiskCacheClassRejectsMalformedMetadataBeforeItsSetters() throws {
        let root = try root(); defer { try? FileManager.default.removeItem(at: root) }
        var cases: [(String,[String])] = [
            ("KVCache",["foreign"]), ("ChunkedKVCache",["None","-1"]), ("ChunkedKVCache",["4","bad"]),
            ("ChunkedKVCache",["4","1"]), ("QuantizedKVCache",["4","3","64"]),
            ("QuantizedKVCache",["4","3","64","7"]), ("QuantizedKVCache",["4","bad","64","4"]),
            ("ArraysCache",["-1",""]), ("ArraysCache",["2","-1,1"]), ("ArraysCache",["2","0,0"]),
            ("ArraysCache",["2","0,1",String(Int.max)]), ("ArraysCache",["2","0,1","",String(Int.min)]),
            ("ArraysCache",["2","0,2"]), ("ArraysCache",["2","0,1","1,no"]), ("MambaCache",["3","0,1"]),
            ("CacheList",["-1"]), ("CacheList",["1","KVCache","-1","1",""]),
            ("CacheList",["1","KVCache","2","-1"]), ("CacheList",["1","KVCache","2","1"]),
            ("foreign",[""])]
        var deep = ["1","KVCache","2","1",""]
        for _ in 0..<65 { deep = ["1","CacheList","2",String(deep.count)] + deep }
        cases.append(("CacheList",deep))
        let quantized = QuantizedKVCache(groupSize: 32, bits: 4)
        let input = MLXArray.zeros([1, 1, 3, 32])
        _ = quantized.updateQuantized(keys: input, values: input); eval(quantized)
        for (type, fields) in cases {
            XCTAssertThrowsError(try loadPromptCache(url: archive(at: root, type: type, fields: fields,
                arrays: type == "QuantizedKVCache" ? quantized.state : nil)), type + fields.joined())
        }
        for position in [1, 2, 4, 5] {
            var arrays = quantized.state; arrays[position] = arrays[position].asType(.int32)
            XCTAssertThrowsError(try loadPromptCache(url: archive(at: root, type: "QuantizedKVCache",
                fields: quantized.metaState, arrays: arrays)))
        }
        let shallow = ["1","CacheList","2","5","1","KVCache","2","1",""]
        let (valid, _) = try loadPromptCache(url: archive(at: root, type: "CacheList", fields: shallow))
        XCTAssertEqual(valid.count, 1)
        let (empty, _) = try loadPromptCache(url: archive(at: root, type: "ArraysCache", fields: ["2",""], arrays: []))
        XCTAssertEqual(empty.first?.state.count, 0)
        XCTAssertThrowsError(try loadPromptCache(url: archive(at: root, type: "MambaCache", fields: [""], arrays: [state()[0]])))
    }

    func testFlattenedDiskKeysRejectNegativeSparseHugeAndAliasedIndexes() throws {
        let root = try root(); defer { try? FileManager.default.removeItem(at: root) }
        let valid = ["2.0":"KVCache", "0.0.0":""]
        for key in ["-1.0", "0.-1", "999999999999.0", "0.1", "0.00", "0.0.extra"] {
            let url = root.appendingPathComponent("\(UUID()).safetensors")
            try save(arrays: [key:state()[0]], metadata: valid, url: url)
            XCTAssertThrowsError(try loadPromptCache(url: url), key)
        }
        for bad in [["2.-1":"KVCache","0.0.0":""], ["2.1":"KVCache","0.1.0":""],
            ["2.0":"KVCache","0.0.-1":""], ["2.0":"KVCache","0.0.999999999999":""],
            ["2.0":"KVCache","0.0.1":""], ["2.0":"KVCache","0.0.00":""], ["garbage":"KVCache"]] {
            let url = root.appendingPathComponent("\(UUID()).safetensors")
            try save(arrays: ["0.0":state()[0], "0.1":state()[1]], metadata: bad, url: url)
            XCTAssertThrowsError(try loadPromptCache(url: url))
        }
    }
}


private struct Audit293CacheTokenizer: MLXLMCommon.Tokenizer {
    let bosToken: String? = nil
    let eosToken: String? = nil
    let unknownToken: String? = nil
    func encode(text: String, addSpecialTokens: Bool) -> [Int] { [1, 2, 3] }
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        tokenIds.map(String.init).joined(separator: ",")
    }
    func convertTokenToId(_ token: String) -> Int? { nil }
    func convertIdToToken(_ id: Int) -> String? { String(id) }
    func applyChatTemplate(messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?) throws -> [Int] { [1, 2, 3] }
}

private struct Audit293CacheProcessor: UserInputProcessor {
    func prepare(input: UserInput) throws -> LMInput { LMInput(tokens: MLXArray([1, 2, 3])) }
}

private final class Audit293CacheModel: Module, LanguageModel, @unchecked Sendable {
    static let positionKey = LMOutput.Key<Int>("audit293.position")
    static let tensorKey = LMOutput.Key<MLXArray>("audit293.tensor")
    weak var originalCache: KVCacheSimple?
    var fullPrecisionBytes = 0
    var preparedOffsets: [Int] = []
    var preparedStates: [Int] = []
    func newCache(parameters: GenerateParameters?) -> [KVCache] {
        let cache = KVCacheSimple()
        originalCache = cache
        return [cache]
    }
    func prepare(_ input: LMInput, cache: [KVCache], state: LMOutput.State?, windowSize: Int?) throws -> PrepareResult {
        preparedOffsets.append(cache[0].offset)
        preparedStates.append(state?[Self.positionKey] ?? 0)
        return .tokens(input.text)
    }
    func callAsFunction(_ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?) -> LMOutput {
        let cache = cache![0]
        let count = input.tokens.size
        let tensors = MLXArray.ones([1, 1, count, 64])
        if let quantized = cache as? QuantizedKVCacheProtocol {
            _ = quantized.updateQuantized(keys: tensors, values: tensors)
        } else {
            _ = cache.update(keys: tensors, values: tensors)
            fullPrecisionBytes = cache.innerState().reduce(0) { $0 + $1.nbytes }
        }
        let position = (state?[Self.positionKey] ?? 0) + count
        var next = LMOutput.State(); next[Self.positionKey] = position
        next[Self.tensorKey] = MLXArray([Int32(position)])
        let token = (position + cache.offset) % 31 + 1
        let logits = (0..<32).map { $0 == token ? Float(100) : Float(-100) }
        return LMOutput(logits: MLXArray(logits).reshaped([1, 1, 32]), state: next)
    }
}

final class Build293LowLevelResourceTests: XCTestCase {
    func testQuantizedChatSessionOwnsFinalCacheAndMatchingStateAcrossTurns() async throws {
        func makeSession(bits: Int?) -> (ChatSession, Audit293CacheModel) {
            let model = Audit293CacheModel()
            let context = ModelContext(configuration: ModelConfiguration(id: "audit293-cache"), model: model,
                processor: Audit293CacheProcessor(), tokenizer: Audit293CacheTokenizer())
            let parameters = GenerateParameters(maxTokens: 4, kvBits: bits,
                kvGroupSize: 64, quantizedKVStart: 0, temperature: 0)
            return (ChatSession(context, generateParameters: parameters), model)
        }
        let (full, fullModel) = makeSession(bits: nil)
        let (quantized, quantizedModel) = makeSession(bits: 4)
        for turn in 1...3 {
            let expected = try await full.respond(to: "turn \(turn)")
            let actual = try await quantized.respond(to: "turn \(turn)")
            XCTAssertEqual(actual, expected, "Quantization must preserve multi-turn model state")
            let cacheBytes = await quantized.withCache { cache in
                XCTAssertTrue(cache?.first is QuantizedKVCache)
                XCTAssertEqual(cache?.first?.offset, turn * 7)
                let bytes = cache?.reduce(0) { sum, layer in sum + layer.innerState().reduce(0) { $0 + $1.nbytes } } ?? 0
                XCTAssertLessThan(bytes, fullModel.fullPrecisionBytes)
                print("AUDIT293 quantizedTurn=\(turn) quantizedBytes=\(bytes) fullBytes=\(fullModel.fullPrecisionBytes)")
                return bytes
            }
            let retainedBytes = await quantized.residentCacheBytes()
            XCTAssertEqual(retainedBytes, (cacheBytes ?? 0) + 4,
                "Include quantized cache capacity and four bytes of auxiliary model state")
            XCTAssertNil(quantizedModel.originalCache, "The obsolete full-precision cache must be released")
        }
        XCTAssertEqual(quantizedModel.preparedOffsets, [0, 7, 14])
        XCTAssertEqual(quantizedModel.preparedStates, [0, 7, 14], "State must be read after decode joins")
        await full.clear(); await quantized.clear()
        let clearedBytes = await quantized.residentCacheBytes()
        XCTAssertEqual(clearedBytes, 0)
    }
}
