import Foundation
import CryptoKit
import MLX
import MLXLMCommon
import XCTest
@testable import LLMini

final class Build287PromptCacheTests: XCTestCase {
    private func fixture() throws -> (URL, AgentPromptCacheStore, AgentPromptCacheIdentity) {
        let root = TestFixtureDirectory.root.appendingPathComponent("Prompt287-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        return (root, AgentPromptCacheStore(rootURL: root), AgentPromptCacheIdentity(chatID: UUID(), taskID: UUID(),
            modelPath: "/fixture/model", modelFingerprint: "model-digest", templateSHA256: "template-digest",
            settings: ["effectiveKVBits": "8"]))
    }

    private func append(_ count: Int, start: Int = 0, to cache: KVCache) {
        let array = MLXArray((start..<(start + count * 32)).map(Float.init)).reshaped([1, 1, count, 32])
        if let quantized = cache as? QuantizedKVCache { _ = quantized.updateQuantized(keys: array, values: array) }
        else { _ = cache.update(keys: array, values: array) }
        eval(cache)
    }

    private func values(_ cache: [KVCache]) -> [[Float]] {
        cache.flatMap(\.state).map { $0.flattened().asType(.float32).asArray(Float.self) }
    }

    func testQwen4MoEPromptCacheStaysInMemory() {
        XCTAssertFalse(AgentPromptCacheStore.persists(architecture: "qwen4_moe"))
        XCTAssertTrue(AgentPromptCacheStore.persists(architecture: "qwen3_5"))
        XCTAssertTrue(AgentPromptCacheStore.persists(architecture: nil))
    }

    func testPlainAndQuantizedHybridExportRoundTripPreservesEveryLiveTailAndCheckpointState() throws {
        for quantized in [false, true] {
            let (root, store, identity) = try fixture()
            defer { try? FileManager.default.removeItem(at: root) }
            let attention: KVCache = quantized ? QuantizedKVCache(groupSize: 32, bits: 8) : KVCacheSimple()
            let recurrent = MambaCache()
            recurrent[0] = MLXArray(Int32(73)); recurrent[1] = MLXArray(Int32(9))
            append(9, to: attention)
            let live: [KVCache] = [CacheList(recurrent, CacheList(attention))]
            let key = LMOutput.Key<Int>("checkpoint-state")
            var state = LMOutput.State(); state[key] = 73
            let checkpoint = try MLXPromptCheckpoint(cache: live, tokenCount: 9, state: state)
            let prefixValues = values(live)
            append(5, start: 400, to: attention)
            recurrent[0] = MLXArray(Int32(999)); state[key] = 999
            let liveValues = values(live), liveMeta = live.map(\.metaState)
            let exported = try checkpoint.exportedCache(from: live)
            XCTAssertEqual(values(exported), prefixValues)
            XCTAssertEqual(values(live), liveValues)
            XCTAssertEqual(live.map(\.metaState), liveMeta)
            XCTAssertEqual(attention.offset, 14)
            XCTAssertEqual(checkpoint.state?[key], 73)
            XCTAssertEqual(state[key], 999)

            let tokens = Array(1...9), ticket = store.beginSnapshot(chatID: identity.chatID)
            _ = try store.save(cache: exported, state: checkpoint.state, prefixTokens: tokens,
                               identity: identity, ticket: ticket)
            XCTAssertTrue(store.containsCommittedSnapshot(identity: identity, prefixTokens: tokens))
            let candidate = try XCTUnwrap(store.inspect(identity: identity, promptTokens: tokens + [10]))
            let restored = try store.load(candidate)
            XCTAssertEqual(values(restored.cache), prefixValues)
            XCTAssertEqual(restored.state?[key], 73)
            XCTAssertEqual(values(live), liveValues, "Serialization must preserve the decoded tail")
            XCTAssertEqual(live.map(\.metaState), liveMeta)
            append(1, start: 800, to: attention)
            XCTAssertEqual(attention.offset, 15, "The live producer can continue from its original position")
        }
    }

    func testRotatingCheckpointPersistsNewAndLegacyMetadataThroughDisk() throws {
        func legacyMetadata(_ metadata: [String], type: String, fields: Int) -> [String] {
            if type == "RotatingKVCache" { return Array(metadata.prefix(fields)) }
            guard type == "CacheList", let count = metadata.first.flatMap(Int.init) else { return metadata }
            var result = [String(count)], cursor = 1
            for _ in 0..<count {
                let childType = metadata[cursor], arrays = metadata[cursor + 1]
                let length = Int(metadata[cursor + 2])!
                cursor += 3
                let child = legacyMetadata(Array(metadata[cursor..<(cursor + length)]), type: childType, fields: fields)
                result += [childType, arrays, String(child.count)] + child
                cursor += length
            }
            return result
        }
        for nested in [false, true] {
            let (root, store, identity) = try fixture()
            defer { try? FileManager.default.removeItem(at: root) }
            let cache = RotatingKVCache(maxSize: 8, step: 4)
            for position in 0..<20 { append(1, start: position * 32, to: cache) }
            let layer: KVCache = nested ? CacheList(CacheList(cache)) : cache
            let tokens = Array(0..<20)
            _ = try store.save(cache: [layer], state: nil, prefixTokens: tokens, identity: identity,
                ticket: store.beginSnapshot(chatID: identity.chatID))
            let files = try FileManager.default.subpathsOfDirectory(atPath: root.path)
            let url = root.appendingPathComponent(try XCTUnwrap(files.first { $0.hasSuffix(".safetensors") }))
            let original = try Data(contentsOf: url)
            for fields in [7, 6, 5] {
                if fields < 7 {
                    // Rewrite only the fixture's envelope and SDK metadata to a
                    // genuine legacy wire format. Tensor payload stays byte exact.
                    let oldLength = original.prefix(8).enumerated().reduce(UInt64(0)) { $0 | UInt64($1.element) << (8 * $1.offset) }
                    var header = try XCTUnwrap(JSONSerialization.jsonObject(with: original.subdata(in: 8..<(8 + Int(oldLength)))) as? [String: Any])
                    var metadata = try XCTUnwrap(header["__metadata__"] as? [String: String])
                    var envelope = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(try XCTUnwrap(metadata["1.llmini.prompt.v1"]).utf8)) as? [String: Any])
                    var layers = try XCTUnwrap(envelope["layers"] as? [[String: Any]])
                    let oldMeta = try XCTUnwrap(layers[0]["metadata"] as? [String])
                    let newMeta = legacyMetadata(oldMeta, type: try XCTUnwrap(layers[0]["type"] as? String), fields: fields)
                    layers[0]["metadata"] = newMeta
                    envelope["layers"] = layers
                    let encoded = String(decoding: try JSONSerialization.data(withJSONObject: envelope, options: [.sortedKeys]), as: UTF8.self)
                    metadata["1.llmini.prompt.v1"] = encoded
                    metadata["1.llmini.prompt.sha256"] = SHA256.hash(data: Data(encoded.utf8)).map { String(format: "%02x", $0) }.joined()
                    for key in Array(metadata.keys) where key.hasPrefix("0.0.") { metadata[key] = nil }
                    for (index, value) in newMeta.enumerated() { metadata["0.0.\(index)"] = value }
                    header["__metadata__"] = metadata
                    var bytes = try JSONSerialization.data(withJSONObject: header, options: [.sortedKeys])
                    while bytes.count % 8 != 0 { bytes.append(32) }
                    var length = UInt64(bytes.count).littleEndian
                    var replacement = withUnsafeBytes(of: &length) { Data($0) }
                    replacement.append(bytes); replacement.append(original.dropFirst(8 + Int(oldLength)))
                    try replacement.write(to: url)
                }
                let restored = try store.load(XCTUnwrap(store.inspect(identity: identity, promptTokens: tokens + [20])))
                var first = try XCTUnwrap(restored.cache.first)
                while let list = first as? CacheList { first = list[0] }
                let rotating = try XCTUnwrap(first as? RotatingKVCache)
                XCTAssertEqual(rotating.offset, 20)
                XCTAssertEqual(rotating.trim(3), 3)
                let raw = rotating.state[0].flattened().asArray(Float.self)
                XCTAssertEqual(stride(from: 0, to: raw.count, by: 32).map { raw[$0] / 32 }, [12,13,14,15,16])
            }
            XCTAssertEqual(cache.offset, 20)
        }
    }

    func testImpossibleRotatingLayoutIsRefusedBeforeSerialization() throws {
        let (root, store, identity) = try fixture()
        defer { try? FileManager.default.removeItem(at: root) }
        for (rows, index, wrapped) in [(1, 7, true), (3, 2, false)] {
            let cache = RotatingKVCache(maxSize: 8, step: 4)
            cache.metaState = ["0", "8", "4", "20", String(index), "modelNative", String(wrapped)]
            cache.state = [MLXArray.zeros([1, 1, rows, 32]), MLXArray.zeros([1, 1, rows, 32])]
            // For the nonwrapped case the getter correctly slices live rows;
            // an explicit wrapped flag on a partial ring must be refused.
            if wrapped {
                XCTAssertThrowsError(try store.save(cache: [cache], state: nil, prefixTokens: Array(0..<20),
                    identity: identity, ticket: store.beginSnapshot(chatID: identity.chatID)))
            } else {
                XCTAssertNoThrow(try store.save(cache: [cache], state: nil, prefixTokens: Array(0..<20),
                    identity: identity, ticket: store.beginSnapshot(chatID: identity.chatID)))
            }
        }
    }

    func testStridedLargePrefixUsesBoundedWriterAndRestoresExactBytes() throws {
        let (root, store, identity) = try fixture()
        defer { try? FileManager.default.removeItem(at: root) }
        let cache = KVCacheSimple()
        let input = MLXArray((0..<(2 * 4 * 517 * 32)).map(Int32.init)).reshaped([2, 4, 517, 32])
        _ = cache.update(keys: input, values: input)
        eval(cache)
        let checkpoint = try MLXPromptCheckpoint(cache: [cache], tokenCount: 517, state: nil)
        let tail = MLXArray.zeros([2, 4, 3, 32], dtype: .int32)
        _ = cache.update(keys: tail, values: tail); eval(cache)
        let exported = try checkpoint.exportedCache(from: [cache])
        let tokens = Array(1...517)
        _ = try store.save(cache: exported, state: nil, prefixTokens: tokens, identity: identity,
                           ticket: store.beginSnapshot(chatID: identity.chatID))
        let restored = try store.load(XCTUnwrap(store.inspect(identity: identity, promptTokens: tokens + [518])))
        XCTAssertEqual(values(exported), values(restored.cache))
        XCTAssertEqual(cache.offset, 520)
        let workspace = try XCTUnwrap(AgentPromptCacheStore.serializationWorkspaceBytes(
            cache: exported, state: nil, transcript: nil, identity: identity))
        XCTAssertLessThan(workspace, exported.reduce(0) { $0 + $1.state.reduce(0) { $0 + $1.nbytes } },
                          "Tensor length must not be charged as a full serialization duplicate")
    }

    func testDiskFullDoesNotPublishPartialPrefixOrDestroyPreviousCommittedPrefix() throws {
        let (root, store, identity) = try fixture()
        defer { try? FileManager.default.removeItem(at: root) }
        let cache = KVCacheSimple(); append(2, to: cache)
        let ticket = store.beginSnapshot(chatID: identity.chatID)
        _ = try store.save(cache: [cache], state: nil, prefixTokens: [1, 2], identity: identity, ticket: ticket)
        append(3, start: 400, to: cache)
        XCTAssertThrowsError(try AgentPromptCacheStore.$writeFaultForTesting.withValue({ _ in
            throw POSIXError(.ENOSPC)
        }) {
            try store.save(cache: [cache], state: nil, prefixTokens: [1, 2, 3, 4, 5], identity: identity, ticket: ticket)
        })
        XCTAssertTrue(store.containsCommittedSnapshot(identity: identity, prefixTokens: [1, 2]))
        XCTAssertFalse(store.containsCommittedSnapshot(identity: identity, prefixTokens: [1, 2, 3, 4, 5]))
        XCTAssertEqual(cache.offset, 5)
        let files = try FileManager.default.subpathsOfDirectory(atPath: root.path)
        XCTAssertFalse(files.contains { $0.contains(".pending-") })
    }

    func testEraseDuringWriteAndNewOwnerRevokePublication() throws {
        for clearAll in [false, true] {
            let (root, store, identity) = try fixture()
            defer { try? FileManager.default.removeItem(at: root) }
            let cache = KVCacheSimple(); append(3, to: cache)
            let ticket = store.beginSnapshot(chatID: identity.chatID)
            XCTAssertThrowsError(try AgentPromptCacheStore.$writeFaultForTesting.withValue({ _ in
                if clearAll { try store.clearAll() } else { try store.delete(chatID: identity.chatID) }
            }) {
                try store.save(cache: [cache], state: nil, prefixTokens: [1, 2, 3], identity: identity, ticket: ticket)
            })
            XCTAssertNil(try store.inspect(identity: identity, promptTokens: [1, 2, 3, 4]))
        }
        let (root, store, identity) = try fixture()
        defer { try? FileManager.default.removeItem(at: root) }
        let cache = KVCacheSimple(); append(3, to: cache)
        let stale = store.beginSnapshot(chatID: identity.chatID)
        let current = store.beginSnapshot(chatID: identity.chatID)
        XCTAssertThrowsError(try store.save(cache: [cache], state: nil, prefixTokens: [1, 2, 3],
                                            identity: identity, ticket: stale))
        _ = try store.save(cache: [cache], state: nil, prefixTokens: [1, 2, 3], identity: identity, ticket: current)
        let changed = AgentPromptCacheIdentity(chatID: identity.chatID, taskID: identity.taskID,
            modelPath: identity.modelPath, modelFingerprint: identity.modelFingerprint,
            templateSHA256: identity.templateSHA256, settings: ["effectiveKVBits": "4"])
        XCTAssertFalse(store.containsCommittedSnapshot(identity: changed, prefixTokens: [1, 2, 3]))
        XCTAssertThrowsError(try store.inspect(identity: changed, promptTokens: [1, 2, 3, 4]))
    }

    func testInvalidExportDoesNotTrimOtherValidLiveLayers() throws {
        let first = KVCacheSimple(), second = KVCacheSimple()
        append(8, to: first); append(8, to: second)
        let checkpoint = try MLXPromptCheckpoint(cache: [first, second], tokenCount: 8, state: nil)
        append(5, to: first)
        XCTAssertThrowsError(try checkpoint.exportedCache(from: [first, second.copy()]))
        XCTAssertEqual(first.offset, 13)
    }

    func testCorruptedTensorIsRefusedBeforeSDKRestore() throws {
        let (root, store, identity) = try fixture()
        defer { try? FileManager.default.removeItem(at: root) }
        let cache = KVCacheSimple(); append(3, to: cache)
        _ = try store.save(cache: [cache], state: nil, prefixTokens: [1, 2, 3], identity: identity,
                           ticket: store.beginSnapshot(chatID: identity.chatID))
        let candidate = try XCTUnwrap(store.inspect(identity: identity, promptTokens: [1, 2, 3, 4]))
        let file = root.appendingPathComponent(identity.chatID.uuidString.lowercased())
            .appendingPathComponent("cache.safetensors")
        let handle = try FileHandle(forUpdating: file)
        let size = try handle.seekToEnd()
        try handle.seek(toOffset: size - 1)
        let last = try XCTUnwrap(handle.read(upToCount: 1)?.first)
        try handle.seek(toOffset: size - 1)
        try handle.write(contentsOf: Data([last ^ 0x01]))
        try handle.close()
        XCTAssertFalse(store.containsCommittedSnapshot(identity: identity, prefixTokens: [1, 2, 3]),
                       "An old header is insufficient proof to release the RAM checkpoint")
        XCTAssertThrowsError(try store.load(candidate))
        XCTAssertFalse(store.containsCommittedSnapshot(identity: identity, prefixTokens: [1, 2, 3]))
    }

    func testAuxiliaryStateArraysAreSnapshottedAdmittedAndRestoredWithThePrefix() throws {
        let (root, store, identity) = try fixture()
        defer { try? FileManager.default.removeItem(at: root) }
        let attention = KVCacheSimple(); append(3, to: attention)
        let recurrent = MambaCache(); recurrent[0] = MLXArray(Int32(7))
        let caches: [KVCache] = [recurrent, attention]
        let key = LMOutput.Key<MLXArray>("auxiliary-array")
        let array = MLXArray([Int32(11), 12, 13, 14])
        var state = LMOutput.State(); state[key] = array
        let expectedBytes = MLXPromptCheckpointPolicy.snapshotBytes(caches) + array.nbytes
        XCTAssertEqual(MLXPromptCheckpointPolicy.snapshotBytes(caches, state: state), expectedBytes)
        let refused = MLXPromptCheckpointPolicy.$budgetForTesting.withValue(expectedBytes - 1) {
            MLXPromptCheckpointPolicy.admission(caches, replacingBytes: 0, state: state)
        }
        XCTAssertFalse(refused.allowed)
        XCTAssertEqual(refused.size, expectedBytes)
        let checkpoint = try MLXPromptCheckpoint(cache: caches, tokenCount: 3, state: state)
        XCTAssertEqual(checkpoint.retainedBytes, expectedBytes)
        array[0] = MLXArray(Int32(999)); eval(array)
        append(2, start: 400, to: attention)
        recurrent[0] = MLXArray(Int32(80))
        XCTAssertEqual(checkpoint.state?[key]?.asArray(Int32.self), [11, 12, 13, 14])
        let exported = try checkpoint.exportedCache(from: caches)
        _ = try store.save(cache: exported, state: checkpoint.state, prefixTokens: [1, 2, 3], identity: identity,
                           ticket: store.beginSnapshot(chatID: identity.chatID))
        let restored = try store.load(XCTUnwrap(store.inspect(identity: identity, promptTokens: [1, 2, 3, 4])))
        XCTAssertEqual(restored.state?[key]?.asArray(Int32.self), [11, 12, 13, 14])
        XCTAssertEqual((restored.cache[0] as? MambaCache)?[0]?.item(Int.self), 7)
        XCTAssertEqual(attention.offset, 5)
        XCTAssertEqual(state[key]?.asArray(Int32.self), [999, 12, 13, 14])
    }

    func testUnknownMutableAuxiliaryStateRefusesCheckpointWithoutTrimmingLiveCache() throws {
        let attention = KVCacheSimple(); append(3, to: attention)
        let key = LMOutput.Key<NSObject>("unknown-reference")
        var state = LMOutput.State(); state[key] = NSObject()
        XCTAssertEqual(MLXPromptCheckpointPolicy.snapshotBytes([attention], state: state), Int.max)
        XCTAssertThrowsError(try MLXPromptCheckpoint(cache: [attention], tokenCount: 3, state: state))
        XCTAssertEqual(attention.offset, 3)
    }
}

// MARK: SEC1 item 7a — prompt cache maintenance logs no error text

final class PromptCacheMaintenanceNoteSec1Tests: XCTestCase {
    func testSec1MaintenanceNoteHasStageDomainAndCodeButNoPath() {
        let path = "/Users/example/Library/Application Support/io.github.abgitdev.llmmini/PromptCache/secret-chat/cache.safetensors"
        let error = CocoaError(.fileReadNoPermission, userInfo: [NSFilePathErrorKey: path])
        XCTAssertTrue(String(describing: error).contains("secret-chat") || (error as NSError).description.contains("secret-chat"),
                      "The fixture error does carry the path")
        let note = AgentPromptCacheStore.maintenanceNote(stage: "prune", error: error)
        XCTAssertEqual(note, "maintenance skipped: stage=prune domain=NSCocoaErrorDomain code=257")
        XCTAssertFalse(note.contains("secret-chat"))
        XCTAssertFalse(note.contains("/Users/"))
    }
}
