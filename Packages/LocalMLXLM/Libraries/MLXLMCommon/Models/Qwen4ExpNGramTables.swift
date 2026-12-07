// Copyright © 2026 Apple Inc.
//
// The n-gram (PLE) embedding tables of Qwen4 MoE, read from the checkpoint files at run time.
//
// The tables of the released checkpoints hold about 10 million rows per head, a third of the
// weights, and each token reads one row per head. In disk mode the loader never reads them:
// each lookup reads its rows with `pread` from the safetensors files and dequantizes them with
// the operation `QuantizedEmbedding` runs, so the embeddings are bit-identical to the tables in
// memory.

import Foundation
import MLX

#if canImport(Darwin)
    import Darwin
#else
    import Glibc
#endif

/// Where a Qwen4 model keeps its n-gram (PLE) embedding tables.
public enum Qwen4ExpNGramTableStorage: Sendable, Equatable {
    /// Read the rows each forward needs from the checkpoint files; the tables never enter
    /// memory. Each forward reads its row ids back from the GPU.
    case disk
    /// Load the tables with the other weights, as parameters.
    case memory
}

/// Load options of Qwen4 models, read while ``loadWeights(modelDirectory:model:quantization:perLayerQuantization:)``
/// loads one.
public enum Qwen4ExpRuntime {
    /// The n-gram table storage of the models loaded in this task.
    ///
    /// `.disk` reads tables stored per head or as row shards, affine-quantized or as float
    /// rows, in place. A checkpoint whose tables need a load-time transform (FP8 tables, a
    /// shared table scale) keeps them in memory.
    @TaskLocal public static var ngramTableStorage: Qwen4ExpNGramTableStorage = .disk
}

/// A failure to read n-gram rows from a checkpoint file.
struct Qwen4ExpNGramTableError: LocalizedError {
    let message: String

    var errorDescription: String? { "Qwen4 n-gram tables: \(message)" }
}

// MARK: - Checkpoint files

/// A checkpoint file opened for positional reads.
///
/// The file is checked against the size and modification time it had when it was opened
/// before every batch of reads, and every read must return all its bytes: a file truncated or
/// rewritten in place is an error. A file replaced by rename keeps being read from the open
/// descriptor, so it still returns the original contents. A rewrite of the same bytes that
/// keeps the modification time is not detected.
final class Qwen4ExpCheckpointFile: @unchecked Sendable {
    let url: URL
    private let descriptor: Int32
    let size: Int
    private let modified: timespec

    init(_ url: URL) throws {
        self.url = url
        let descriptor = url.path.withCString { open($0, O_RDONLY | O_CLOEXEC) }
        guard descriptor >= 0 else {
            throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
        }
        var information = stat()
        guard fstat(descriptor, &information) == 0 else {
            let error = POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
            close(descriptor)
            throw error
        }
        self.descriptor = descriptor
        size = Int(information.st_size)
        #if canImport(Darwin)
            modified = information.st_mtimespec
        #else
            modified = information.st_mtim
        #endif
    }

    deinit {
        close(descriptor)
    }

    /// Throws unless the file still has the size and modification time it was opened with.
    func checkUnchanged() throws {
        var information = stat()
        guard fstat(descriptor, &information) == 0 else {
            throw Qwen4ExpNGramTableError(message: "\(url.lastPathComponent) can not be read")
        }
        #if canImport(Darwin)
            let now = information.st_mtimespec
        #else
            let now = information.st_mtim
        #endif
        guard Int(information.st_size) == size, now.tv_sec == modified.tv_sec,
            now.tv_nsec == modified.tv_nsec
        else {
            throw Qwen4ExpNGramTableError(
                message: "\(url.lastPathComponent) changed after the model loaded")
        }
    }

    /// Read `count` bytes at `offset` into `buffer`.
    func read(_ buffer: UnsafeMutableRawPointer, count: Int, at offset: Int) throws {
        var done = 0
        while done < count {
            let n = pread(descriptor, buffer + done, count - done, off_t(offset + done))
            if n < 0, errno == EINTR { continue }
            guard n > 0 else {
                throw Qwen4ExpNGramTableError(
                    message: "\(url.lastPathComponent) ended before byte \(offset + count)")
            }
            done += n
        }
    }
}

/// A tensor of a checkpoint file: its absolute byte offset, shape and dtype.
struct Qwen4ExpCheckpointTensor {
    let file: Qwen4ExpCheckpointFile
    let offset: Int
    let shape: [Int]
    /// `nil` for a dtype the tables can not be read in.
    let dtype: DType?
    let byteCount: Int

    var rows: Int { shape.first ?? 0 }
    var rowBytes: Int { shape.count == 2 && rows > 0 ? byteCount / rows : 0 }
}

/// The tensors of a set of safetensors files, from their headers.
enum Qwen4ExpCheckpointIndex {
    private static let dtypes: [String: (DType?, Int)] = [
        "U32": (.uint32, 4), "F32": (.float32, 4), "F16": (.float16, 2), "BF16": (.bfloat16, 2),
        "U8": (nil, 1), "I8": (nil, 1), "F8_E4M3": (nil, 1), "BOOL": (nil, 1), "U16": (nil, 2),
        "I16": (nil, 2), "I32": (nil, 4), "I64": (nil, 8), "U64": (nil, 8), "F64": (nil, 8),
    ]

    /// Every tensor of `files` by name.
    ///
    /// - Throws: for a header that does not parse or a tensor past the end of its file.
    static func tensors(in files: [URL]) throws -> [String: Qwen4ExpCheckpointTensor] {
        var result = [String: Qwen4ExpCheckpointTensor]()
        for url in files {
            let file = try Qwen4ExpCheckpointFile(url)
            func invalid(_ message: String) -> Qwen4ExpNGramTableError {
                .init(message: "\(url.lastPathComponent): \(message)")
            }
            var prefix = [UInt8](repeating: 0, count: 8)
            try prefix.withUnsafeMutableBytes { try file.read($0.baseAddress!, count: 8, at: 0) }
            let length = prefix.enumerated().reduce(0) { $0 | Int($1.element) << (8 * $1.offset) }
            guard length > 0, length <= 100_000_000, 8 + length <= file.size else {
                throw invalid("invalid safetensors header")
            }
            var header = Data(count: length)
            try header.withUnsafeMutableBytes {
                try file.read($0.baseAddress!, count: length, at: 8)
            }
            guard
                let entries = try? JSONSerialization.jsonObject(with: header) as? [String: Any]
            else {
                throw invalid("invalid safetensors header")
            }
            let dataStart = 8 + length
            for (name, entry) in entries where name != "__metadata__" {
                guard let entry = entry as? [String: Any],
                    let dtypeName = entry["dtype"] as? String,
                    let (dtype, width) = dtypes[dtypeName],
                    let shape = entry["shape"] as? [Int],
                    let offsets = entry["data_offsets"] as? [Int], offsets.count == 2,
                    shape.allSatisfy({ $0 >= 0 }), offsets[0] >= 0, offsets[1] >= offsets[0]
                else {
                    throw invalid("invalid entry for \(name)")
                }
                let byteCount = offsets[1] - offsets[0]
                guard byteCount == shape.reduce(width, *) else {
                    throw invalid("\(name) holds \(byteCount) bytes for shape \(shape)")
                }
                guard dataStart + offsets[1] <= file.size else {
                    throw invalid("\(name) runs past the end of the file")
                }
                result[name] = Qwen4ExpCheckpointTensor(
                    file: file, offset: dataStart + offsets[0], shape: shape, dtype: dtype,
                    byteCount: byteCount)
            }
        }
        return result
    }
}

// MARK: - Tables

/// The n-gram tables of one PLE layer, read from the checkpoint files.
final class Qwen4ExpNGramDiskTables: @unchecked Sendable {
    /// The rows of one checkpoint tensor (with its scales and biases when quantized) that a
    /// head reads, from head row `start` on.
    struct Segment {
        let start: Int
        let weight: Qwen4ExpCheckpointTensor
        let scales: Qwen4ExpCheckpointTensor?
        let biases: Qwen4ExpCheckpointTensor?
    }

    enum Format {
        /// Affine-quantized rows, dequantized as `QuantizedEmbedding` does.
        case quantized(bits: Int, groupSize: Int, scales: DType)
        /// Unquantized rows of `dtype`.
        case float(DType)
    }

    let heads: [[Segment]]
    let sizes: [Int]
    let dimensions: Int
    let format: Format
    /// The bytes of every tensor the tables read.
    let byteCount: Int
    private let files: [Qwen4ExpCheckpointFile]

    private let lock = NSLock()
    private var failure: (any Error)?

    /// - Parameters:
    ///   - heads: per head, the segments that hold its rows.
    ///   - sizes: the rows of each head's table.
    ///   - dimensions: the embedding dimensions of a row.
    init(heads: [[Segment]], sizes: [Int], dimensions: Int) throws {
        func invalid(_ message: String) -> Qwen4ExpNGramTableError { .init(message: message) }
        let segments = heads.flatMap { $0 }
        guard heads.count == sizes.count, heads.allSatisfy({ !$0.isEmpty }),
            let first = segments.first
        else {
            throw invalid("one table per head is needed")
        }
        // Every segment stores its rows alike.
        let quantized = first.scales != nil
        for segment in segments {
            let tensors = [segment.weight, segment.scales, segment.biases].compactMap { $0 }
            guard (segment.scales != nil) == quantized, (segment.biases != nil) == quantized,
                tensors.allSatisfy({ $0.shape.count == 2 && $0.rows == segment.weight.rows }),
                segment.weight.shape[1] == first.weight.shape[1],
                segment.weight.dtype == first.weight.dtype,
                segment.scales?.shape[1] == first.scales?.shape[1],
                segment.scales?.dtype == first.scales?.dtype,
                segment.biases?.shape == segment.scales?.shape,
                segment.biases?.dtype == segment.scales?.dtype
            else {
                throw invalid("the table tensors differ in shape or dtype")
            }
        }
        let format: Format
        if quantized {
            let packed = first.weight.shape[1]
            let groups = first.scales!.shape[1]
            guard first.weight.dtype == .uint32, let scales = first.scales!.dtype,
                scales != .uint32, groups > 0, dimensions % groups == 0,
                (packed * 32) % dimensions == 0, [2, 3, 4, 5, 6, 8].contains(packed * 32 / dimensions)
            else {
                throw invalid("quantized tables of \(dimensions) dimensions do not match")
            }
            format = .quantized(
                bits: packed * 32 / dimensions, groupSize: dimensions / groups, scales: scales)
        } else {
            guard let dtype = first.weight.dtype, dtype != .uint32,
                first.weight.shape[1] == dimensions
            else {
                throw invalid("float tables of \(dimensions) dimensions do not match")
            }
            format = .float(dtype)
        }
        // Each head's rows are covered.
        for (h, segments) in heads.enumerated() {
            var covered = 0
            for segment in segments.sorted(by: { $0.start < $1.start }) {
                guard segment.start <= covered else { break }
                covered = Swift.max(covered, segment.start + segment.weight.rows)
            }
            guard covered >= sizes[h] else {
                throw invalid("table \(h) holds \(covered) of its \(sizes[h]) rows")
            }
        }
        self.heads = heads
        self.sizes = sizes
        self.dimensions = dimensions
        self.format = format
        struct Location: Hashable {
            let file: ObjectIdentifier
            let offset: Int
        }
        var seen = Set<Location>()
        var bytes = 0
        var files = [ObjectIdentifier: Qwen4ExpCheckpointFile]()
        for segment in segments {
            for tensor in [segment.weight, segment.scales, segment.biases].compactMap({ $0 }) {
                let file = ObjectIdentifier(tensor.file)
                // Shards shared by several heads count once.
                if seen.insert(Location(file: file, offset: tensor.offset)).inserted {
                    bytes += tensor.byteCount
                }
                files[file] = tensor.file
            }
        }
        byteCount = bytes
        self.files = Array(files.values)
    }

    /// The tables in `tensors`, named relative to the layer's `ngram_embedding.`: one table
    /// per head (`{h}.weight`, `{h}.scales`, `{h}.biases`) or row shards of the tables of all
    /// heads one after the other (`shards.{i}.…`); `nil` for any other tensor, such as a shared
    /// `weight_scale` or FP8 rows, which need loading.
    ///
    /// - Throws: for tables that do not hold the rows of `sizes` at `dimensions`.
    static func make(
        _ tensors: [String: Qwen4ExpCheckpointTensor], sizes: [Int], dimensions: Int
    ) throws -> Qwen4ExpNGramDiskTables? {
        let perHead = /^(\d+)\.(weight|scales|biases)$/
        let shard = /^shards\.(\d+)\.(weight|scales|biases)$/
        guard !tensors.isEmpty,
            tensors.allSatisfy({ name, tensor in
                tensor.dtype != nil
                    && (name.wholeMatch(of: perHead) != nil || name.wholeMatch(of: shard) != nil)
            })
        else { return nil }
        func segment(_ base: String, start: Int) -> Segment? {
            tensors["\(base).weight"].map {
                Segment(
                    start: start, weight: $0, scales: tensors["\(base).scales"],
                    biases: tensors["\(base).biases"])
            }
        }
        var heads = [[Segment]]()
        if tensors["0.weight"] != nil {
            for h in sizes.indices {
                guard let table = segment("\(h)", start: 0) else {
                    throw Qwen4ExpNGramTableError(message: "table \(h) is missing")
                }
                guard table.weight.rows == sizes[h] else {
                    throw Qwen4ExpNGramTableError(
                        message: "table \(h) has \(table.weight.rows) rows, not \(sizes[h])")
                }
                heads.append([table])
            }
        } else {
            var shards = [Segment]()
            var start = 0
            while let next = segment("shards.\(shards.count)", start: start) {
                shards.append(next)
                start += next.weight.rows
            }
            var offset = 0
            for size in sizes {
                heads.append(
                    shards.filter { $0.start < offset + size && $0.start + $0.weight.rows > offset }
                        .map {
                            Segment(
                                start: $0.start - offset, weight: $0.weight, scales: $0.scales,
                                biases: $0.biases)
                        })
                offset += size
            }
        }
        return try Qwen4ExpNGramDiskTables(heads: heads, sizes: sizes, dimensions: dimensions)
    }

    /// The first read failure, once.
    func throwIfFailed() throws {
        let error = lock.withLock {
            defer { failure = nil }
            return failure
        }
        if let error { throw error }
    }

    private var outputDType: DType {
        switch format {
        case .quantized(_, _, let scales): scales
        case .float(let dtype): dtype
        }
    }

    /// The embeddings `[..., heads * dimensions]` of the rows `rows` `[..., heads]` (int64):
    /// head `h` reads its table at `rows[..., h]`.
    ///
    /// Reads the row ids back from the GPU. A read that fails gives zeros and records the error
    /// for ``throwIfFailed()``.
    func callAsFunction(_ rows: MLXArray) -> MLXArray {
        let prefix = Array(rows.shape.dropLast())
        let count = prefix.reduce(1, *)
        let ids = rows.asType(.int64).asArray(Int64.self)
        do {
            let parts = try read(ids, count: count)
            return concatenated(
                parts.map { $0.reshaped(prefix + [dimensions]) }, axis: -1)
        } catch {
            lock.withLock {
                if failure == nil { failure = error }
            }
            return MLXArray.zeros(prefix + [heads.count * dimensions], dtype: outputDType)
        }
    }

    /// Per head, the embeddings `[count, dimensions]` of its rows in `ids`.
    private func read(_ ids: [Int64], count: Int) throws -> [MLXArray] {
        for file in files {
            try file.checkUnchanged()
        }
        let headCount = heads.count
        let first = heads[0][0]
        let rowBytes = [first.weight.rowBytes, first.scales?.rowBytes ?? 0, first.biases?.rowBytes ?? 0]
        var buffers = (0 ..< headCount).map { _ in
            rowBytes.map { [UInt8](repeating: 0, count: $0 * count) }
        }
        var errors = [(any Error)?](repeating: nil, count: headCount)
        buffers.withUnsafeMutableBufferPointer { buffers in
            errors.withUnsafeMutableBufferPointer { errors in
                // Each head fills its own buffers.
                DispatchQueue.concurrentPerform(iterations: headCount) { h in
                    do {
                        try readHead(h, ids: ids, count: count, into: &buffers[h])
                    } catch {
                        errors[h] = error
                    }
                }
            }
        }
        if let error = errors.compactMap({ $0 }).first {
            throw error
        }
        return buffers.map { buffer in
            switch format {
            case .quantized(let bits, let groupSize, let scales):
                let packed = rowBytes[0] / 4
                let groups = rowBytes[1] / scales.size
                let weight = buffer[0].withUnsafeBytes {
                    MLXArray($0, [count, packed], type: UInt32.self)
                }
                return dequantized(
                    weight, scales: Self.array(buffer[1], [count, groups], scales),
                    biases: Self.array(buffer[2], [count, groups], scales), groupSize: groupSize,
                    bits: bits, mode: .affine)
            case .float(let dtype):
                return Self.array(buffer[0], [count, dimensions], dtype)
            }
        }
    }

    /// The rows of head `h` at `ids[i * heads + h]` into `buffer` (weight, scales, biases).
    private func readHead(_ h: Int, ids: [Int64], count: Int, into buffer: inout [[UInt8]]) throws {
        let headCount = heads.count
        let segments = heads[h]
        for i in 0 ..< count {
            let row = Int(ids[i * headCount + h])
            guard row >= 0, row < sizes[h],
                let segment = segments.first(where: {
                    row >= $0.start && row < $0.start + $0.weight.rows
                })
            else {
                throw Qwen4ExpNGramTableError(message: "row \(row) is outside table \(h)")
            }
            let local = row - segment.start
            let tensors = [segment.weight, segment.scales, segment.biases]
            for (slot, tensor) in tensors.enumerated() {
                guard let tensor else { continue }
                let width = tensor.rowBytes
                try buffer[slot].withUnsafeMutableBytes {
                    try tensor.file.read(
                        $0.baseAddress! + i * width, count: width, at: tensor.offset + local * width)
                }
            }
        }
    }

    /// `bytes` as an array of `shape` and `dtype`.
    private static func array(_ bytes: [UInt8], _ shape: [Int], _ dtype: DType) -> MLXArray {
        bytes.withUnsafeBytes { raw in
            switch dtype {
            case .float32: MLXArray(raw, shape, type: Float.self)
            case .float16: MLXArray(raw, shape, type: Float16.self)
            default: MLXArray(raw, shape, type: UInt16.self).view(dtype: .bfloat16)
            }
        }
    }
}
