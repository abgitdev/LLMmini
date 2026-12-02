import Foundation
import Cmlx
import MLX
import MLXLMCommon
import MLXNN
import XCTest

/// Synthetic tensors only. Measure unreachable C++ descriptors, rather than
/// Metal's allocator cache or process footprint, which may legitimately grow.
final class MLXArrayCycleTests: XCTestCase {
    private struct Snapshot {
        let descriptors: Int
        let bytes: Int
    }

    private func scan(_ arguments: [String]) throws -> Data {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/leaks")
        process.arguments = arguments + [String(ProcessInfo.processInfo.processIdentifier)]
        let pipe = Pipe()
        process.standardOutput = pipe
        process.standardError = pipe
        let lease = registerOwnedProcess(process)
        try process.run()
        let data = pipe.fileHandleForReading.readDataToEndOfFile()
        process.waitUntilExit()
        XCTAssertTrue(lease.cleanupSynchronously())
        let output = String(decoding: data, as: UTF8.self)
        // leaks returns 1 when it finds leaks, including unrelated AppKit ones.
        guard [0, 1].contains(process.terminationStatus), output.contains("total leaked bytes."),
              !output.contains("not debuggable") else {
            throw NSError(domain: "MLXArrayCycleTests", code: 1,
                userInfo: [NSLocalizedDescriptionKey: output])
        }
        return data
    }

    private func snapshot(_ label: String) throws -> Snapshot {
        Stream.defaultStream.synchronize()
        let data = try scan(["--list", "--nostacks"])
        let output = String(decoding: data, as: UTF8.self)
        let lines = output.split(separator: "\n").filter {
            $0.hasPrefix("Leak:") && $0.contains("<mlx::core::array::ArrayDesc>")
        }
        let bytes = lines.reduce(0) { total, line in
            total + (line.components(separatedBy: "size=").last?
                .split(separator: " ").first.flatMap { Int($0) } ?? 0)
        }
        let result = Snapshot(descriptors: lines.count, bytes: bytes)
        print("MLX CYCLE \(label) descriptors=\(result.descriptors) bytes=\(result.bytes)")
        if let root = ProcessInfo.processInfo.environment["LLMINI_MLX_LEAK_EVIDENCE"] {
            try data.write(to: URL(fileURLWithPath: root).appendingPathComponent(label + ".txt"))
            if label.hasSuffix("-50") {
                try scan(["--fullStacks"]).write(to: URL(fileURLWithPath: root)
                    .appendingPathComponent(label + "-stacks.txt"))
            }
        }
        return result
    }

    private func assertFlat(_ label: String, generation: () throws -> Void) throws {
        // Warm up kernels/runtime before measuring. Do not subtract an allowed
        // per-generation slope: every checkpoint must equal the initial count.
        try autoreleasepool(invoking: generation)
        let baseline = try snapshot(label + "-0")
        for index in 1...50 {
            try autoreleasepool(invoking: generation)
            if [1, 10, 50].contains(index) {
                let current = try snapshot(label + "-\(index)")
                XCTAssertEqual(current.descriptors, baseline.descriptors, label + " generation \(index)")
                XCTAssertEqual(current.bytes, baseline.bytes, label + " generation \(index)")
            }
        }
    }

    func testReplacingUnevaluatedQuantizationOutputsReleasesCycles() throws {
        try assertFlat("replace") {
            let q = quantized(MLXArray.ones([4, 32]), groupSize: 32, bits: 4)
            // Same C++ copy assignment used by indexed KV writes and Module
            // parameter updates. Replacing all outputs must destroy the old graph.
            for output in [q.wq, q.scales, q.biases!] {
                output._updateInternal(MLXArray.zeros(output.shape, dtype: output.dtype))
            }
        }
    }

    func testMovingOverUnevaluatedQuantizationOutputsReleasesCycles() throws {
        try assertFlat("move") {
            let q = quantized(MLXArray.ones([4, 32]), groupSize: 32, bits: 4)
            for output in [q.wq, q.scales, q.biases!] {
                // Scalar setters take the C++ rvalue assignment overload.
                var context = output.ctx
                XCTAssertEqual(mlx_array_set_int(&context, 7), 0)
                XCTAssertEqual(output.item(Int.self), 7)
            }
        }
    }

    func testReplacingOneSiblingPreservesOtherOwnersAndSelfAssignment() {
        let q = quantized(MLXArray.ones([4, 32]), groupSize: 32, bits: 4)
        var context = mlx_array_new()
        XCTAssertEqual(mlx_array_set(&context, q.scales.ctx), 0)
        let alias = MLXArray(context)
        q.scales._updateInternal(q.scales)
        q.wq._updateInternal(q.scales)
        q.scales._updateInternal(MLXArray.zeros(q.scales.shape))
        q.biases!._updateInternal(MLXArray.zeros(q.biases!.shape))
        XCTAssertEqual(alias.asArray(Float.self), q.wq.asArray(Float.self))
        XCTAssertEqual(alias.shape, [4, 1])
    }

    func testFullQuantizedCacheGenerationReleasesCycles() throws {
        try assertFlat("full-cache") { try self.generate(promptCount: 256) }
    }

    func testPartialQuantizedCacheGenerationReleasesCycles() throws {
        try assertFlat("partial-cache") { try self.generate(promptCount: 3) }
    }

    func testDiscardedQuantizedCacheReleasesUnevaluatedGraphs() throws {
        try assertFlat("discard-cache") {
            let cache = QuantizedKVCache(groupSize: 32, bits: 4)
            let input = MLXArray.ones([1, 1, 256, 32])
            _ = cache.updateQuantized(keys: input, values: input)
        }
    }

    private func generate(promptCount: Int) throws {
        let model = CycleModel()
        let cache = model.newCache(parameters: nil)
        var iterator = try TokenIterator(input: LMInput(tokens: MLXArray(Array(repeating: 1, count: promptCount))),
            model: model, cache: cache, parameters: .init(maxTokens: 8, temperature: 0))
        var tokens: [Int] = []
        while let token = iterator.next() { tokens.append(token) }
        iterator.finishGeneration()
        Stream.defaultStream.synchronize()
        eval(cache)
        XCTAssertEqual(tokens, Array(repeating: 0, count: 8))
        XCTAssertEqual(cache[0].offset, promptCount + 8)
    }
}

private final class CycleModel: Module, LanguageModel {
    func newCache(parameters: GenerateParameters?) -> [KVCache] {
        [QuantizedKVCache(groupSize: 32, bits: 4)]
    }

    func prepare(_ input: LMInput, cache: [KVCache], state: LMOutput.State?, windowSize: Int?) throws -> PrepareResult {
        .tokens(input.text)
    }

    func callAsFunction(_ input: MLXArray, cache: [KVCache]?) -> MLXArray {
        let input = broadcast(input.reshaped([1, 1, -1, 1]).asType(.float32),
            to: [1, 1, input.size, 32])
        let (keys, values) = (cache![0] as! QuantizedKVCache).updateQuantized(keys: input, values: input)
        // Consume all quantization outputs as attention would. Equal logits
        // make greedy tokens deterministic without real weights or a tokenizer.
        let k = dequantized(keys.0, scales: keys.1, biases: keys.2, groupSize: 32, bits: 4)
        let v = dequantized(values.0, scales: values.1, biases: values.2, groupSize: 32, bits: 4)
        return broadcast((k.sum() + v.sum()).reshaped([1, 1, 1]), to: [1, 1, 8])
    }
}
