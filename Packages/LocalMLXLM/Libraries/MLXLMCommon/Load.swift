// Copyright © 2024 Apple Inc.

import Foundation
#if canImport(Darwin)
import Darwin
#else
import Glibc
#endif
import MLX
import MLXNN

/// A downloader suffix is not a completeness signal. Read only the bounded
/// header, validate the exact payload extent and retain the opened file identity.
/// Discovery and the real LLM/VLM loader use the same admission rule.
public enum CompletedSafetensorsPart {
    public enum Failure: Error { case invalidHeader, incomplete, changed, notRegularFile }
    public static let maximumHeaderBytes = 8 * 1024 * 1024

    public struct Snapshot: Sendable {
        public let url: URL
        public let headerData: Data
        public let sizeBytes: Int64
        fileprivate let identity: Identity

        /// No tensor/header read: catches a replacement, growth or rewrite
        /// later in discovery or while the lazy MLX arrays are evaluated.
        public func isUnchanged() throws -> Bool {
            let handle = try CompletedSafetensorsPart.open(url)
            defer { try? handle.close() }
            return try CompletedSafetensorsPart.identity(handle.fileDescriptor) == identity
        }
    }

    fileprivate struct Identity: Equatable, Sendable {
        let device: UInt64, inode: UInt64
        let size: Int64, seconds: Int64, nanoseconds: Int64
    }

    #if DEBUG
    @TaskLocal public static var afterHeaderReadForTesting: (@Sendable (Snapshot) throws -> Void)?
    #endif

    public static func isCandidate(_ url: URL) -> Bool {
        url.lastPathComponent.hasSuffix(".safetensors.part")
    }

    public static func read(at url: URL) throws -> Snapshot {
        try Task.checkCancellation()
        guard isCandidate(url) else { throw Failure.invalidHeader }
        let handle = try open(url)
        defer { try? handle.close() }
        let before = try identity(handle.fileDescriptor)
        guard before.size >= 8 else { throw Failure.incomplete }
        let prefix = try readExactly(8, from: handle)
        guard prefix.count == 8 else { throw Failure.incomplete }
        let length = prefix.enumerated().reduce(UInt64(0)) { $0 | UInt64($1.element) << (8 * $1.offset) }
        guard length > 0, length <= UInt64(maximumHeaderBytes), length <= UInt64(before.size - 8) else {
            throw Failure.invalidHeader
        }
        let data = try readExactly(Int(length), from: handle)
        guard data.count == Int(length), data.first == 0x7B else { throw Failure.invalidHeader }
        let header = try JSONDecoder().decode(Header.self, from: data)
        guard !header.tensors.isEmpty, header.tensors.count <= 100_000 else { throw Failure.invalidHeader }
        let payload = UInt64(before.size - 8) - length
        var ranges: [(UInt64, UInt64)] = []
        var hasPayload = false
        for tensor in header.tensors {
            try Task.checkCancellation()
            guard let bits = bitsPerElement[tensor.dtype], tensor.offsets.count == 2,
                  tensor.offsets[0] <= tensor.offsets[1], tensor.offsets[1] <= payload else { throw Failure.incomplete }
            var elements: UInt64 = 1
            for dimension in tensor.shape {
                guard dimension <= UInt64(Int32.max) else { throw Failure.invalidHeader }
                let product = elements.multipliedReportingOverflow(by: dimension)
                guard !product.overflow else { throw Failure.invalidHeader }
                elements = product.partialValue
            }
            let size = elements.multipliedReportingOverflow(by: bits)
            guard !size.overflow, size.partialValue.isMultiple(of: 8),
                  tensor.offsets[1] - tensor.offsets[0] == size.partialValue / 8 else { throw Failure.invalidHeader }
            hasPayload = hasPayload || elements > 0
            ranges.append((tensor.offsets[0], tensor.offsets[1]))
        }
        ranges.sort { $0.0 == $1.0 ? $0.1 < $1.1 : $0.0 < $1.0 }
        guard hasPayload, ranges.first?.0 == 0, ranges.last?.1 == payload else { throw Failure.incomplete }
        for index in ranges.indices.dropFirst() {
            guard ranges[index - 1].1 == ranges[index].0 else { throw Failure.invalidHeader }
        }
        let snapshot = Snapshot(url: url, headerData: data, sizeBytes: before.size, identity: before)
        #if DEBUG
        try afterHeaderReadForTesting?(snapshot)
        #endif
        guard try identity(handle.fileDescriptor) == before, try snapshot.isUnchanged() else { throw Failure.changed }
        return snapshot
    }

    private static let bitsPerElement: [String: UInt64] = [
        "BOOL": 8, "U8": 8, "I8": 8, "F8_E4M3": 8,
        "U16": 16, "I16": 16, "F16": 16, "BF16": 16,
        "U32": 32, "I32": 32, "F32": 32,
        "U64": 64, "I64": 64, "C64": 64,
    ]
    private struct Tensor: Decodable {
        let dtype: String
        let shape: [UInt64]
        let offsets: [UInt64]
        enum CodingKeys: String, CodingKey { case dtype, shape; case offsets = "data_offsets" }
    }
    private struct Header: Decodable {
        let tensors: [Tensor]
        init(from decoder: Decoder) throws {
            let values = try decoder.container(keyedBy: Key.self)
            var result: [Tensor] = []
            for key in values.allKeys {
                if key.stringValue == "__metadata__" {
                    _ = try values.decodeIfPresent([String: String].self, forKey: key)
                } else {
                    guard !key.stringValue.isEmpty else { throw Failure.invalidHeader }
                    result.append(try values.decode(Tensor.self, forKey: key))
                }
            }
            tensors = result
        }
    }
    private struct Key: CodingKey {
        let stringValue: String
        let intValue: Int? = nil
        init?(stringValue: String) { self.stringValue = stringValue }
        init?(intValue: Int) { return nil }
    }
    private static func open(_ url: URL) throws -> FileHandle {
        let descriptor = url.path.withCString {
            #if canImport(Darwin)
            Darwin.open($0, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK)
            #else
            Glibc.open($0, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK)
            #endif
        }
        guard descriptor >= 0 else { throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
        let handle = FileHandle(fileDescriptor: descriptor, closeOnDealloc: true)
        do { _ = try identity(descriptor); return handle }
        catch { try? handle.close(); throw error }
    }
    private static func identity(_ descriptor: Int32) throws -> Identity {
        var information = stat()
        guard fstat(descriptor, &information) == 0 else { throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
        guard information.st_mode & S_IFMT == S_IFREG, information.st_size >= 0 else { throw Failure.notRegularFile }
        #if canImport(Darwin)
        let modified = information.st_mtimespec
        #else
        let modified = information.st_mtim
        #endif
        return Identity(device: UInt64(truncatingIfNeeded: information.st_dev), inode: UInt64(information.st_ino),
            size: Int64(information.st_size), seconds: Int64(modified.tv_sec), nanoseconds: Int64(modified.tv_nsec))
    }
    private static func readExactly(_ count: Int, from handle: FileHandle) throws -> Data {
        var data = Data()
        while data.count < count {
            try Task.checkCancellation()
            let chunk = try handle.read(upToCount: min(256 * 1024, count - data.count)) ?? Data()
            guard !chunk.isEmpty else { break }
            data.append(chunk)
        }
        return data
    }
}

private struct SafetensorsIndex: Decodable {
    let weightMap: [String: String]

    enum CodingKeys: String, CodingKey {
        case weightMap = "weight_map"
    }
}

private struct SafetensorSelection {
    let urls: [URL]
    let parts: [CompletedSafetensorsPart.Snapshot]
}

package func safetensorWeightURLs(in modelDirectory: URL) throws -> [URL] {
    try safetensorSelection(in: modelDirectory).urls
}

private func safetensorSelection(in modelDirectory: URL) throws -> SafetensorSelection {
    let manager = FileManager.default
    let entries = try manager.contentsOfDirectory(at: modelDirectory, includingPropertiesForKeys: [.isDirectoryKey])
    var parts: [URL: CompletedSafetensorsPart.Snapshot] = [:]
    var metadataBytes = 0
    for url in entries where CompletedSafetensorsPart.isCandidate(url)
        && (try? url.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) != true {
        let part = try CompletedSafetensorsPart.read(at: url)
        metadataBytes += part.headerData.count
        guard metadataBytes <= 32 * 1024 * 1024 else { throw CompletedSafetensorsPart.Failure.invalidHeader }
        parts[url] = part
    }
    let indexURL = modelDirectory.appendingPathComponent("model.safetensors.index.json")
    if manager.fileExists(atPath: indexURL.path) {
        let index = try JSONDecoder().decode(SafetensorsIndex.self, from: Data(contentsOf: indexURL))
        var indexed = Set(index.weightMap.values).sorted().map { name in
            let exact = modelDirectory.appendingPathComponent(name)
            if manager.fileExists(atPath: exact.path) { return exact }
            let partial = modelDirectory.appendingPathComponent(name + ".part")
            return parts[partial] == nil ? exact : partial
        }
        // Some converters keep the trained head in a standalone shard without
        // listing it in the base index. Read it only for explicit head loading.
        if QwenHybridMTPRuntime.loadHeads {
            for name in ["model-mtp.safetensors", "model-mtp.safetensors.part"] {
                let head = modelDirectory.appendingPathComponent(name)
                if entries.contains(head), !indexed.contains(head),
                   head.pathExtension == "safetensors" || parts[head] != nil {
                    indexed.append(head)
                }
            }
        }
        if !indexed.isEmpty, indexed.allSatisfy({ manager.fileExists(atPath: $0.path) }) {
            return SafetensorSelection(urls: indexed, parts: indexed.compactMap { parts[$0] })
        }
    }
    let present = entries.filter { $0.pathExtension == "safetensors" }.sorted { $0.lastPathComponent < $1.lastPathComponent }
    // A downloader may use any basename. In particular, model-mtp must not
    // win the legacy model/weight prefix heuristic over the actual base part.
    if !parts.isEmpty {
        return SafetensorSelection(urls: (present + Array(parts.keys)).sorted { $0.lastPathComponent < $1.lastPathComponent },
            parts: Array(parts.values))
    }
    for prefix in ["model", "weight"] {
        let matches = present.filter { $0.lastPathComponent.hasPrefix(prefix) }
        if !matches.isEmpty { return SafetensorSelection(urls: matches, parts: []) }
    }
    return SafetensorSelection(urls: present, parts: [])
}

/// A model that builds derived inference state, such as fused projections, from its loaded
/// weights. ``loadWeights(modelDirectory:model:quantization:perLayerQuantization:)`` prepares
/// it after the update and before it evaluates the weights.
public protocol InferencePreparingModel {
    func prepare() throws
}

/// A model that reads some of its weights from the checkpoint files while it runs, instead of
/// loading them. ``loadWeights(modelDirectory:model:quantization:perLayerQuantization:)`` gives
/// it the selected safetensors files before it reads any weight; `sanitize` then drops the
/// tensors the model reads in place.
public protocol CheckpointFileReadingModel {
    func attachCheckpointFiles(_ files: [URL]) throws
}

/// A model with weights that stay in its checkpoint files.
public protocol DiskBackedParametersModel {
    /// The bytes of the weights read from the checkpoint files, which the model's parameters
    /// and memory do not hold.
    var diskBackedParameterBytes: Int { get }

    /// Throws the first failed read of those weights since the last call. A forward whose read
    /// failed computed with zeros in their place.
    func checkDiskBackedParameters() throws
}

/// Load model weights.
///
/// This is typically called via ``GenericModelFactory/load(from:using:configuration:useLatest:progressHandler:)``.
/// This function loads model weight `safetensor` files in the given `modelDirectory`,
/// calls ``BaseLanguageModel/sanitize(weights:metadata:)`` to allow per-model preprocessing,
/// applies optional quantization, and
/// updates the model with the weights.
public func loadWeights(
    modelDirectory: URL, model: BaseLanguageModel,
    quantization: BaseConfiguration.Quantization? = nil,
    perLayerQuantization: BaseConfiguration.PerLayerQuantization? = nil
) throws {
    // load the weights and collect metadata from the first safetensor file
    var weights = [String: MLXArray]()
    var metadata = [String: String]()
    let selection = try safetensorSelection(in: modelDirectory)
    try (model as? CheckpointFileReadingModel)?.attachCheckpointFiles(selection.urls)
    for url in selection.urls {
        let w: [String: MLXArray]
        let m: [String: String]
        if CompletedSafetensorsPart.isCandidate(url) {
            guard let part = selection.parts.first(where: { $0.url == url }), try part.isUnchanged() else {
                throw CompletedSafetensorsPart.Failure.changed
            }
            // Explicit format: the C++ reader opens this validated pathname
            // in place. Other files retain the existing extension checks.
            (w, m) = try loadSafetensors(url: url)
        } else {
            (w, m) = try loadArraysAndMetadata(url: url)
        }
        for (key, value) in w {
            weights[key] = value
        }
        if metadata.isEmpty {
            metadata = m
        }
    }

    // per-model cleanup (models can inspect metadata to customize behavior)
    weights = model.sanitize(weights: weights, metadata: metadata)

    // quantize if needed
    if quantization != nil || perLayerQuantization != nil {
        quantize(model: model) { path, module in
            if weights["\(path).scales"] != nil {
                if let perLayerQuantization {
                    return perLayerQuantization.quantization(layer: path)?.asTuple
                } else {
                    return quantization?.asTuple
                }
            } else {
                return nil
            }
        }
    }

    // apply the loaded weights
    let parameters = ModuleParameters.unflattened(weights)
    try model.update(parameters: parameters, verify: [.all])
    try (model as? InferencePreparingModel)?.prepare()

    eval(model)
    for part in selection.parts {
        guard try part.isUnchanged() else { throw CompletedSafetensorsPart.Failure.changed }
    }
}
