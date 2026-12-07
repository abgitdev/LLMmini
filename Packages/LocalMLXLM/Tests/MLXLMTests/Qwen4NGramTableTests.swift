// Copyright © 2026 Apple Inc.

import Darwin
import Foundation
import MLX
import MLXNN
import XCTest

@testable import MLXLLM
@testable import MLXLMCommon

/// The n-gram tables read from the checkpoint files against the tables in memory.
final class Qwen4NGramTableTests: XCTestCase {

    private func configuration() throws -> Qwen4ExpConfiguration {
        try JSONDecoder.json5().decode(
            Qwen4ExpConfiguration.self, from: Data(Qwen4ExpReferenceValues.configuration.utf8))
    }

    /// The weights of `tools/qwen4-exp-reference.py`, in `dtype`.
    private func checkpoint(_ dtype: DType) throws -> [String: MLXArray] {
        let model = Qwen4ExpModel(try configuration())
        var weights = [String: MLXArray]()
        let parameters = model.parameters().flattened().sorted { $0.0 < $1.0 }
        for (i, (name, parameter)) in parameters.enumerated() {
            let indices = MLXArray(Int32(0) ..< Int32(parameter.size))
            var values = ((indices * 7 + Int32(i * 13)) % 97 - 48).asType(.float32) / 256
            if parameter.ndim == 1 && name.hasSuffix(".weight") {
                values = values + 1
            }
            weights[name] = values.reshaped(parameter.shape).asType(dtype)
        }
        return weights
    }

    private static func isTable(_ name: String) -> Bool {
        name.contains(".ngram_embedding.")
    }

    /// `weights` with the n-gram tables quantized.
    private func quantizingTables(
        _ weights: [String: MLXArray], groupSize: Int, bits: Int
    ) -> [String: MLXArray] {
        var result = weights
        for (name, value) in weights where Self.isTable(name) {
            let base = String(name.dropLast(".weight".count))
            let (w, s, b) = MLX.quantized(value, groupSize: groupSize, bits: bits)
            result[base + ".weight"] = w
            result[base + ".scales"] = s
            result[base + ".biases"] = b
        }
        return result
    }

    private var tokens: MLXArray {
        let rows = Qwen4ExpReferenceValues.tokens
        return MLXArray(rows.flatMap { $0 }).reshaped(rows.count, -1)
    }

    private func assertEqual(
        _ actual: MLXArray, _ expected: MLXArray, _ label: String,
        file: StaticString = #filePath, line: UInt = #line
    ) {
        XCTAssertEqual(actual.shape, expected.shape, label, file: file, line: line)
        XCTAssertTrue(arrayEqual(actual, expected).item(Bool.self), label, file: file, line: line)
    }

    // MARK: - Models

    /// Disk and memory models of one checkpoint compute the same logits, bit for bit: a batch
    /// of two rows, prefill chunks and single-token decoding, for float and quantized tables
    /// in three shard files at odd offsets.
    func testDiskTablesMatchMemory() throws {
        let cases: [(String, DType, (groupSize: Int, bits: Int)?)] = [
            ("float32", .float32, nil), ("bfloat16", .bfloat16, nil),
            ("4-bit", .bfloat16, (32, 4)), ("3-bit", .float32, (32, 3)),
        ]
        for (label, dtype, quantization) in cases {
            var weights = try checkpoint(dtype)
            if let quantization {
                weights = quantizingTables(
                    weights, groupSize: quantization.groupSize, bits: quantization.bits)
            }
            let directory = try Qwen4CheckpointFiles.directory(weights, shards: 3, testCase: self)
            let settings = quantization.map {
                BaseConfiguration.Quantization(groupSize: $0.groupSize, bits: $0.bits)
            }
            let memory = Qwen4ExpModel(try configuration())
            try Qwen4CheckpointFiles.load(
                directory, into: memory, storage: .memory, quantization: settings)
            let disk = Qwen4ExpModel(try configuration())
            try Qwen4CheckpointFiles.load(
                directory, into: disk, storage: .disk, quantization: settings)

            let tableBytes = weights.filter { Self.isTable($0.key) }.values
                .reduce(0) { $0 + $1.nbytes }
            XCTAssertEqual(memory.diskBackedParameterBytes, 0, label)
            XCTAssertEqual(disk.diskBackedParameterBytes, tableBytes, label)
            XCTAssertFalse(
                disk.parameters().flattened().contains { Self.isTable($0.0) }, label)
            XCTAssertEqual(
                memory.parameters().flattened().filter { Self.isTable($0.0) }.count,
                weights.keys.filter(Self.isTable).count, label)

            assertEqual(disk(tokens, cache: nil), memory(tokens, cache: nil), "\(label) batch")

            let row = tokens[0 ..< 1]
            let diskCache = disk.newCache(parameters: nil)
            let memoryCache = memory.newCache(parameters: nil)
            var start = 0
            for size in [5, 9] + Array(repeating: 1, count: row.dim(1) - 14) {
                let chunk = row[0..., start ..< (start + size)]
                assertEqual(
                    disk(chunk, cache: diskCache), memory(chunk, cache: memoryCache),
                    "\(label) tokens \(start) ..< \(start + size)")
                start += size
            }
            XCTAssertNoThrow(try disk.checkDiskBackedParameters(), label)
        }
    }

    /// The text model reads the tables in place through the token iterator's prefill and decode.
    func testDiskTablesGenerateTheTokensOfMemory() throws {
        let weights = quantizingTables(try checkpoint(.bfloat16), groupSize: 32, bits: 4)
        let directory = try Qwen4CheckpointFiles.directory(weights, testCase: self)
        let settings = BaseConfiguration.Quantization(groupSize: 32, bits: 4)
        var generated = [[Int]]()
        for storage in [Qwen4ExpNGramTableStorage.memory, .disk] {
            let model = Qwen4ExpModel(try configuration())
            try Qwen4CheckpointFiles.load(
                directory, into: model, storage: storage, quantization: settings)
            var parameters = GenerateParameters(maxTokens: 8, temperature: 0)
            parameters.prefillStepSize = 4
            var iterator = try TokenIterator(
                input: LMInput(tokens: tokens[0]), model: model, parameters: parameters)
            generated.append(Array(AnyIterator { iterator.next() }))
        }
        XCTAssertEqual(generated[0].count, 8)
        XCTAssertEqual(generated[1], generated[0])
    }

    /// A checkpoint that stores the tables as row shards of all heads, as some conversions do.
    func testRowShardsMatchMemory() throws {
        var weights = try checkpoint(.float32)
        for layer in [0, 1] {
            let prefix = "model.layers.\(layer).ple.ple_embedding.ngram_embedding."
            let tables = (0 ..< 4).map { weights.removeValue(forKey: "\(prefix)\($0).weight")! }
            let all = concatenated(tables)
            let rows = (all.dim(0) + 3) / 4 * 4
            let padded = concatenated([
                all, MLXArray.zeros([rows - all.dim(0), all.dim(1)], dtype: all.dtype),
            ])
            for (i, part) in padded.split(parts: 4).enumerated() {
                weights["\(prefix)shards.\(i).weight"] = part
            }
        }
        let directory = try Qwen4CheckpointFiles.directory(weights, testCase: self)
        let memory = Qwen4ExpModel(try configuration())
        try Qwen4CheckpointFiles.load(directory, into: memory, storage: .memory)
        let disk = Qwen4ExpModel(try configuration())
        try Qwen4CheckpointFiles.load(directory, into: disk, storage: .disk)
        XCTAssertGreaterThan(disk.diskBackedParameterBytes, 0)
        assertEqual(disk(tokens, cache: nil), memory(tokens, cache: nil), "shards")
    }

    /// A shared table scale needs the load-time transform: the tables load into memory.
    func testSharedTableScaleKeepsTheTablesInMemory() throws {
        var weights = try checkpoint(.float32)
        for layer in [0, 1] {
            weights["model.layers.\(layer).ple.ple_embedding.ngram_embedding.weight_scale"] =
                MLXArray([Float(1)])
        }
        let directory = try Qwen4CheckpointFiles.directory(weights, testCase: self)
        let model = Qwen4ExpModel(try configuration())
        try Qwen4CheckpointFiles.load(directory, into: model, storage: .disk)
        XCTAssertEqual(model.diskBackedParameterBytes, 0)
        XCTAssertTrue(model.parameters().flattened().contains { Self.isTable($0.0) })
    }

    // MARK: - Tables

    private func directory() throws -> URL {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("qwen4-tables-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: directory) }
        return directory
    }

    /// The first, last and middle rows of each head, read from tables per head and from row
    /// shards spread over two files at odd offsets, equal the rows of the tables in memory.
    func testRowsAtTheTableEdges() throws {
        let sizes = [5, 7, 3]
        let dimensions = 64
        for quantization in [nil, (64, 3), (32, 4), (64, 8)] as [(Int, Int)?] {
            MLXRandom.seed(3)
            let tables = sizes.map { MLXRandom.normal([$0, dimensions]).asType(.bfloat16) }
            var stored = [String: MLXArray]()
            var embeddings = [Embedding]()
            for (h, table) in tables.enumerated() {
                if let (groupSize, bits) = quantization {
                    let (w, s, b) = MLX.quantized(table, groupSize: groupSize, bits: bits)
                    stored["\(h).weight"] = w
                    stored["\(h).scales"] = s
                    stored["\(h).biases"] = b
                    embeddings.append(
                        QuantizedEmbedding(
                            weight: w, scales: s, biases: b, groupSize: groupSize, bits: bits))
                } else {
                    stored["\(h).weight"] = table
                    embeddings.append(Embedding(weight: table))
                }
            }
            // The same rows as row shards: all heads' rows one after the other, in 4 shards.
            var shards = [String: MLXArray]()
            for name in ["weight", "scales", "biases"] where stored["0.\(name)"] != nil {
                let all = concatenated(sizes.indices.map { stored["\($0).\(name)"]! })
                for (i, part) in all.split(indices: [4, 8, 13]).enumerated() {
                    shards["shards.\(i).\(name)"] = part
                }
            }

            let rows = sizes.map { [0, $0 - 1, $0 / 2] }
            let ids = MLXArray(
                (0 ..< 3).flatMap { i in sizes.indices.map { Int64(rows[$0][i]) } }
            ).reshaped(1, 3, sizes.count)
            let expected = concatenated(
                embeddings.enumerated().map { h, table in table(ids[.ellipsis, h]) }, axis: -1)

            let label = quantization.map { "\($0.1)-bit group \($0.0)" } ?? "bfloat16"
            for (layout, tensors) in [("per head", stored), ("shards", shards)] {
                let directory = try directory()
                let names = tensors.keys.sorted()
                let files = [0, 1].map { directory.appendingPathComponent("part-\($0).safetensors") }
                for (i, url) in files.enumerated() {
                    try Qwen4CheckpointFiles.write(
                        tensors.filter { names.firstIndex(of: $0.key)! % 2 == i }, to: url,
                        misalignment: 2 * i + 1)
                }
                let table = try XCTUnwrap(
                    try Qwen4ExpNGramDiskTables.make(
                        Qwen4ExpCheckpointIndex.tensors(in: files), sizes: sizes,
                        dimensions: dimensions))
                assertEqual(table(ids), expected, "\(label) \(layout)")
                XCTAssertNoThrow(try table.throwIfFailed())
            }
        }
    }

    /// Tables far larger than memory, as holes in a sparse file: reading rows never brings the
    /// tables into memory.
    func testTablesAreNotMaterialized() throws {
        let rows = 400_000_000
        let dimensions = 64
        let url = try directory().appendingPathComponent("tables.safetensors")
        // Two heads of 100 GB each, in float32.
        try Qwen4CheckpointFiles.write(
            [:], to: url,
            sparse: [
                "0.weight": ([rows, dimensions], .float32),
                "1.weight": ([rows, dimensions], .float32),
            ])
        let table = try XCTUnwrap(
            try Qwen4ExpNGramDiskTables.make(
                Qwen4ExpCheckpointIndex.tensors(in: [url]), sizes: [rows, rows],
                dimensions: dimensions))
        XCTAssertEqual(table.byteCount, 2 * rows * dimensions * 4)

        Memory.clearCache()
        Memory.peakMemory = 0
        let footprint = Self.physicalFootprint()
        let ids = MLXArray([Int64(0), Int64(rows - 1), Int64(rows / 2), Int64(7)]).reshaped(
            1, 2, 2)
        let embeddings = table(ids)
        eval(embeddings)
        XCTAssertNoThrow(try table.throwIfFailed())
        XCTAssertEqual(embeddings.shape, [1, 2, 2 * dimensions])
        XCTAssertEqual(abs(embeddings).max().item(Float.self), 0)
        XCTAssertLessThan(Memory.peakMemory, 16 << 20)
        XCTAssertLessThan(Self.physicalFootprint() - footprint, 256 << 20)
    }

    private static func physicalFootprint() -> Int {
        var information = task_vm_info_data_t()
        var count = mach_msg_type_number_t(
            MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
        let result = withUnsafeMutablePointer(to: &information) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        return result == KERN_SUCCESS ? Int(information.phys_footprint) : 0
    }

    // MARK: - Errors

    private func smallTable(_ url: URL) throws -> Qwen4ExpNGramDiskTables {
        try Qwen4CheckpointFiles.write(
            ["0.weight": MLXArray.ones([16, 32])], to: url, misalignment: 3)
        return try XCTUnwrap(
            try Qwen4ExpNGramDiskTables.make(
                Qwen4ExpCheckpointIndex.tensors(in: [url]), sizes: [16], dimensions: 32))
    }

    /// A file truncated after the tables opened fails the read with an error and zeros.
    func testTruncatedFileIsAnError() throws {
        let url = try directory().appendingPathComponent("tables.safetensors")
        let table = try smallTable(url)
        let handle = try FileHandle(forWritingTo: url)
        try handle.truncate(atOffset: 200)
        try handle.close()
        let embeddings = table(MLXArray([Int64(15)]).reshaped(1, 1, 1))
        XCTAssertEqual(abs(embeddings).max().item(Float.self), 0)
        XCTAssertThrowsError(try table.throwIfFailed())
        // Reported once.
        XCTAssertNoThrow(try table.throwIfFailed())
    }

    /// A file rewritten after the tables opened fails the read.
    func testRewrittenFileIsAnError() throws {
        let url = try directory().appendingPathComponent("tables.safetensors")
        let table = try smallTable(url)
        let attributes = [FileAttributeKey.modificationDate: Date(timeIntervalSinceNow: 60)]
        try FileManager.default.setAttributes(attributes, ofItemAtPath: url.path)
        _ = table(MLXArray([Int64(0)]).reshaped(1, 1, 1))
        XCTAssertThrowsError(try table.throwIfFailed())
    }

    /// A header that runs past the end of its file, or tables with too few rows or other
    /// dimensions, are errors when the tables open.
    func testInvalidTablesAreRejected() throws {
        let directory = try directory()
        let url = directory.appendingPathComponent("tables.safetensors")
        _ = try smallTable(url)
        let tensors = try Qwen4ExpCheckpointIndex.tensors(in: [url])
        XCTAssertThrowsError(
            try Qwen4ExpNGramDiskTables.make(tensors, sizes: [17], dimensions: 32))
        XCTAssertThrowsError(
            try Qwen4ExpNGramDiskTables.make(tensors, sizes: [16], dimensions: 64))

        let short = directory.appendingPathComponent("short.safetensors")
        try FileManager.default.copyItem(at: url, to: short)
        let handle = try FileHandle(forWritingTo: short)
        try handle.truncate(atOffset: 100)
        try handle.close()
        XCTAssertThrowsError(try Qwen4ExpCheckpointIndex.tensors(in: [short]))
    }

    /// A model whose checkpoint tables do not match its configuration fails to load.
    func testModelWithMismatchedTablesFailsToLoad() throws {
        var weights = try checkpoint(.float32)
        let name = "model.layers.0.ple.ple_embedding.ngram_embedding.2.weight"
        weights[name] = weights[name]![..<50]
        let directory = try Qwen4CheckpointFiles.directory(weights, testCase: self)
        XCTAssertThrowsError(
            try Qwen4CheckpointFiles.load(
                directory, into: Qwen4ExpModel(try configuration()), storage: .disk))
    }
}
