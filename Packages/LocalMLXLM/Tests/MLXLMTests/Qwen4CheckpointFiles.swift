// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXNN
import XCTest

@testable import MLXLMCommon

/// Checkpoint directories written for the Qwen4 tests, with tensors at odd file offsets as in
/// the released checkpoints.
enum Qwen4CheckpointFiles {
    private static let dtypeNames: [DType: String] = [
        .float32: "F32", .float16: "F16", .bfloat16: "BF16", .uint32: "U32", .int32: "I32",
        .int64: "I64", .uint8: "U8",
    ]

    /// Write `tensors` as one safetensors file whose tensor data starts `misalignment` bytes
    /// past a multiple of 4. A tensor in `sparse` is declared with that shape and dtype and left
    /// as a hole in the file, which reads as zeros.
    static func write(
        _ tensors: [String: MLXArray], to url: URL, misalignment: Int = 1,
        sparse: [String: ([Int], DType)] = [:]
    ) throws {
        var entries = [(String, [String: Any])]()
        var payload = Data()
        var offset = 0
        for name in tensors.keys.sorted() {
            let array = tensors[name]!
            let data = array.asData(access: .copy).data
            entries.append(
                (
                    name,
                    [
                        "dtype": dtypeNames[array.dtype]!, "shape": array.shape,
                        "data_offsets": [offset, offset + data.count],
                    ]
                ))
            payload.append(data)
            offset += data.count
        }
        let dataEnd = offset
        for name in sparse.keys.sorted() {
            let (shape, dtype) = sparse[name]!
            let count = shape.reduce(dtype.size, *)
            entries.append(
                (
                    name,
                    [
                        "dtype": dtypeNames[dtype]!, "shape": shape,
                        "data_offsets": [offset, offset + count],
                    ]
                ))
            offset += count
        }
        var header = try JSONSerialization.data(
            withJSONObject: Dictionary(uniqueKeysWithValues: entries), options: [.sortedKeys])
        // Space padding is valid JSON whitespace.
        while (8 + header.count) % 4 != misalignment % 4 {
            header.append(0x20)
        }
        var file = Data()
        withUnsafeBytes(of: UInt64(header.count).littleEndian) { file.append(contentsOf: $0) }
        file.append(header)
        file.append(payload)
        try file.write(to: url)
        if offset > dataEnd {
            let handle = try FileHandle(forWritingTo: url)
            try handle.truncate(atOffset: UInt64(file.count + offset - dataEnd))
            try handle.close()
        }
    }

    /// A temporary checkpoint directory of `weights` in `shards` files, removed when `testCase`
    /// ends.
    static func directory(
        _ weights: [String: MLXArray], shards: Int = 2, misalignment: Int = 1,
        testCase: XCTestCase
    ) throws -> URL {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("qwen4-checkpoint-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        testCase.addTeardownBlock { try? FileManager.default.removeItem(at: directory) }
        let names = weights.keys.sorted()
        for shard in 0 ..< shards {
            var part = [String: MLXArray]()
            for (i, name) in names.enumerated() where i % shards == shard {
                part[name] = weights[name]
            }
            try write(
                part,
                to: directory.appendingPathComponent(
                    "model-\(shard + 1)-of-\(shards).safetensors"),
                misalignment: misalignment + 2 * shard)
        }
        return directory
    }

    /// Load `directory` into `model` with `loadWeights`, the n-gram tables kept in `storage`;
    /// the layers stored with scales are quantized with `quantization`.
    static func load(
        _ directory: URL, into model: BaseLanguageModel, storage: Qwen4ExpNGramTableStorage,
        quantization: BaseConfiguration.Quantization? = nil
    ) throws {
        try Qwen4ExpRuntime.$ngramTableStorage.withValue(storage) {
            try loadWeights(
                modelDirectory: directory, model: model,
                perLayerQuantization: quantization.map {
                    .init(quantization: $0, perLayerQuantization: [:])
                })
        }
    }
}
