import Darwin
import CoreFoundation
import CryptoKit
import Foundation
import MLXLLM
import MLXLMCommon
import MLXVLM
import llama

/// Validates the pinned GGUF wire grammar before the native parser can allocate
/// its strings, arrays or tensor descriptors. Only metadata is read into RAM;
/// tensor payload extent is checked with descriptor-derived file size.
struct GGUFValidatedMetadata: Sendable {
    enum Failure: Error, Equatable { case truncated, grammar, budget, overflow, changed }
    /// The charge counts every retained header byte once plus the native
    /// gguf objects built from it, so it bounds what one header can make the
    /// app hold. Gemma 4's 262,144 tokens and 514,906 merges charge 72 MiB
    /// (15 MiB of it header bytes), which 64 MiB refused; the other GGUFs
    /// measured charge 48-60 MiB. 256 MiB keeps room for such vocabularies while a hostile
    /// header still stops at a quarter of a GiB (about 1.6% of a 16 GB Mac),
    /// for one file and for all shards of one package together.
    static let maximumAllocationBytes: UInt64 = 256 * 1_024 * 1_024
    let bytes: Data
    let identity: RegularFileIdentity
    let payloadOffset: UInt64
    let payloadBytes: UInt64
    /// Unpadded bytes of the tensors outside the NextN blocks: the weights
    /// llama.cpp counts for this file without alignment or draft layers.
    let trunkTensorBytes: UInt64
    let tensorCount: UInt64
    let allocationBytes: UInt64
    let splitCount: UInt16?
    let splitNumber: UInt16?
    let architecture: String?
    let perLayerEmbeddingBytes: UInt64
    let projectorVision: Bool
    let projectorAudio: Bool
    /// The trained next-token (NextN/MTP) blocks this file describes, read
    /// from `<architecture>.*` metadata and the tensor directory, never from
    /// a file name. Only the first part of a split carries the metadata.
    struct NextN: Equatable, Sendable {
        var blockCount: UInt64?
        var layers: UInt64 = 0
        var embeddingLength: UInt64?
        var tensorCount: UInt64 = 0
        var tensorBytes: UInt64 = 0
        /// Tensors of blocks below `blockCount - layers`: the model trunk.
        var trunkTensorCount: UInt64 = 0
        /// Byte range of the `tokenizer.ggml.tokens` value inside `bytes`.
        var vocabularyRange: Range<Int>?
    }
    let nextN: NextN

    private init(bytes: Data, identity: RegularFileIdentity, payloadOffset: UInt64, payloadBytes: UInt64,
                 trunkTensorBytes: UInt64, tensorCount: UInt64, allocationBytes: UInt64, splitCount: UInt16?, splitNumber: UInt16?,
                 architecture: String?, perLayerEmbeddingBytes: UInt64, projectorVision: Bool, projectorAudio: Bool,
                 nextN: NextN) {
        self.bytes = bytes; self.identity = identity; self.payloadOffset = payloadOffset; self.payloadBytes = payloadBytes
        self.trunkTensorBytes = trunkTensorBytes; self.tensorCount = tensorCount
        self.allocationBytes = allocationBytes; self.splitCount = splitCount; self.splitNumber = splitNumber
        self.architecture = architecture; self.perLayerEmbeddingBytes = perLayerEmbeddingBytes
        self.projectorVision = projectorVision; self.projectorAudio = projectorAudio
        self.nextN = nextN
    }

    /// A standalone trained head: declared NextN blocks, their tensors, and
    /// no trunk block. Such a file can never be a model or a model's shard.
    var isNextNHeadOnly: Bool {
        architecture != nil && splitCount == nil && nextN.layers > 0 && nextN.tensorCount > 0
            && nextN.trunkTensorCount == 0
    }

    /// SHA-256 of the vocabulary's token strings as stored on disk.
    var vocabularyDigest: Data? {
        guard let range = nextN.vocabularyRange, range.lowerBound >= 0, range.upperBound <= bytes.count else { return nil }
        return Data(SHA256.hash(data: bytes[range]))
    }

    static func validateAggregate(_ files: [Self]) throws {
        var allocation: UInt64 = 0
        for file in files {
            allocation = try add(allocation, file.allocationBytes)
            guard allocation <= maximumAllocationBytes else { throw Failure.budget }
        }
    }

    static func read(at url: URL, requirePayload: Bool = false) throws -> Self {
        let descriptor = try open(at: url)
        defer { Darwin.close(descriptor) }
        return try read(descriptor: descriptor, requirePayload: requirePayload)
    }

    static func open(at url: URL) throws -> Int32 {
        do { return try BoundedFileReader.openRegularFile(at: url) }
        catch {
            guard let blob = ModelPackageProbe.huggingFaceCacheBlob(for: url) else { throw error }
            return try BoundedFileReader.openRegularFile(at: blob)
        }
    }

    static func read(descriptor: Int32, requirePayload: Bool = false) throws -> Self {
        let identity = try BoundedFileReader.identity(fileDescriptor: descriptor)
        let reader = Reader(descriptor: descriptor, size: UInt64(identity.size))
        guard try reader.take(4) == Data("GGUF".utf8) else { throw Failure.grammar }
        let version = try reader.integer(4)
        guard version == 2 || version == 3 else { throw Failure.grammar }
        let tensors = try reader.integer(8), keys = try reader.integer(8)
        // These charges cover native descriptor/node storage as well as wire
        // bytes. Counts are not used as a substitute for typed validation.
        try reader.charge(try multiply(tensors, 512))
        try reader.charge(try multiply(keys, 128))
        var names = Set<Data>()
        var alignment: UInt64 = 32
        var splitCount: UInt16?, splitNumber: UInt16?
        var architecture: String?
        var projectorVision = false, projectorAudio = false
        var nextN = NextN()
        var shapeValues: [Data: UInt64] = [:]
        let shapeSuffixes = [".block_count", ".nextn_predict_layers", ".embedding_length"].map { Data($0.utf8) }
        for _ in 0..<keys {
            try Task.checkCancellation()
            let key = try reader.string()
            guard !key.isEmpty, !key.contains(0), names.insert(key).inserted else { throw Failure.grammar }
            let type = try reader.integer(4)
            if key == Data("general.architecture".utf8), type == 8 {
                architecture = String(data: try reader.string(), encoding: .utf8)
            } else if key == Data("general.alignment".utf8) {
                guard type == 4 else { throw Failure.grammar }
                alignment = try reader.integer(4)
                guard alignment > 0, alignment & (alignment - 1) == 0 else { throw Failure.grammar }
            } else if key == Data("split.count".utf8) || key == Data("split.no".utf8) {
                guard type == 2 else { throw Failure.grammar }
                let value = UInt16(try reader.integer(2))
                if key == Data("split.count".utf8) { guard value > 0 else { throw Failure.grammar }; splitCount = value }
                else { splitNumber = value }
            } else if key == Data("clip.has_vision_encoder".utf8) || key == Data("clip.has_audio_encoder".utf8) {
                guard type == 7 else { throw Failure.grammar }
                let value = try reader.integer(1) != 0
                if key == Data("clip.has_vision_encoder".utf8) { projectorVision = value } else { projectorAudio = value }
            } else if [4, 5, 10, 11].contains(type), shapeSuffixes.contains(where: { key.count > $0.count && key.suffix($0.count) == $0 }) {
                shapeValues[key] = try reader.integer(type == 4 || type == 5 ? 4 : 8)
            } else if key == Data("tokenizer.ggml.tokens".utf8) {
                let start = reader.bytes.count
                try reader.value(type: type)
                nextN.vocabularyRange = start..<reader.bytes.count
            } else { try reader.value(type: type) }
        }
        if let architecture {
            nextN.blockCount = shapeValues[Data("\(architecture).block_count".utf8)]
            nextN.layers = shapeValues[Data("\(architecture).nextn_predict_layers".utf8)] ?? 0
            nextN.embeddingLength = shapeValues[Data("\(architecture).embedding_length".utf8)]
        }
        shapeValues.removeAll()
        let trunkBlocks = nextN.blockCount.map { $0 > nextN.layers ? $0 - nextN.layers : 0 }
        guard (splitCount == nil) == (splitNumber == nil),
              splitCount.map({ splitNumber! < $0 }) ?? true else { throw Failure.grammar }
        names.removeAll(keepingCapacity: false)
        var payload: UInt64 = 0, requiredPayload: UInt64 = 0, perLayerEmbeddingBytes: UInt64 = 0, trunkBytes: UInt64 = 0
        for _ in 0..<tensors {
            try Task.checkCancellation()
            let name = try reader.string(maximum: 63)
            guard !name.contains(0), names.insert(name).inserted else { throw Failure.grammar }
            let dimensions = try reader.integer(4)
            guard dimensions <= 4 else { throw Failure.grammar }
            var shape: [UInt64] = [1, 1, 1, 1]
            for i in 0..<Int(dimensions) {
                let n = try reader.integer(8)
                guard n <= UInt64(Int64.max) else { throw Failure.grammar }
                shape[i] = n
            }
            var elements: UInt64 = 1
            // Validate intermediate products too: a later zero dimension cannot
            // make an already overflowing native stride calculation safe.
            for n in shape {
                elements = try multiply(elements, n)
                guard elements <= UInt64(Int64.max) else { throw Failure.overflow }
            }
            let rawType = try reader.integer(4)
            // Removed enum holes have no supported block layout. Never call a
            // native type helper on unchecked input (some builds assert).
            guard rawType < 43, ![4, 5, 31, 32, 33, 36, 37, 38].contains(rawType) else { throw Failure.grammar }
            let type = ggml_type(rawValue: UInt32(rawType))
            let block = ggml_blck_size(type), width = ggml_type_size(type)
            guard block > 0, width > 0, shape[0] % UInt64(block) == 0 else { throw Failure.grammar }
            var stride = try multiply(shape[0] / UInt64(block), UInt64(width))
            for dimension in shape.dropFirst() { stride = try multiply(stride, dimension) }
            let count = try multiply(elements / UInt64(block), UInt64(width))
            guard try reader.integer(8) == payload else { throw Failure.grammar }
            requiredPayload = try add(payload, count)
            payload = try add(payload, padded(count, alignment: alignment))
            if name == Data("per_layer_token_embd.weight".utf8) { perLayerEmbeddingBytes = count }
            if name.range(of: Data(".nextn.".utf8)) != nil {
                nextN.tensorCount += 1
                nextN.tensorBytes = try add(nextN.tensorBytes, count)
                continue
            }
            trunkBytes = try add(trunkBytes, count)
            if let trunkBlocks, name.starts(with: Data("blk.".utf8)),
               let block = UInt64(String(decoding: name.dropFirst(4).prefix { $0 != UInt8(ascii: ".") }, as: UTF8.self)),
               block < trunkBlocks {
                nextN.trunkTensorCount += 1
            }
        }
        let offset = tensors == 0 ? UInt64(reader.bytes.count) : try padded(UInt64(reader.bytes.count), alignment: alignment)
        if offset > UInt64(reader.bytes.count) { _ = try reader.take(offset - UInt64(reader.bytes.count)) }
        // Native tensor loading reads the actual last tensor, with no required
        // trailing alignment padding. Inter-tensor offsets still include it.
        let payloadFits = try add(offset, requiredPayload) <= UInt64(identity.size)
        if requirePayload, !payloadFits { throw Failure.truncated }
        guard try BoundedFileReader.identity(fileDescriptor: descriptor) == identity else { throw Failure.changed }
        return Self(bytes: reader.bytes, identity: identity, payloadOffset: offset, payloadBytes: payload,
            trunkTensorBytes: trunkBytes, tensorCount: tensors, allocationBytes: reader.allocation, splitCount: splitCount, splitNumber: splitNumber,
            architecture: architecture, perLayerEmbeddingBytes: payloadFits ? perLayerEmbeddingBytes : 0,
            projectorVision: projectorVision, projectorAudio: projectorAudio, nextN: nextN)
    }

    func nativeContext() throws -> OpaquePointer {
        // Native consumption sees exactly the validated immutable bytes, never
        // a pathname reopened after validation or a concurrently edited header.
        guard let context = bytes.withUnsafeBytes({ raw in
            gguf_init_from_buffer(raw.baseAddress, raw.count, gguf_init_params(no_alloc: true, ctx: nil))
        }) else { throw Failure.grammar }
        return context
    }

    private static func add(_ a: UInt64, _ b: UInt64) throws -> UInt64 {
        let r = a.addingReportingOverflow(b)
        guard !r.overflow, r.partialValue <= UInt64(Int64.max) else { throw Failure.overflow }
        return r.partialValue
    }
    private static func multiply(_ a: UInt64, _ b: UInt64) throws -> UInt64 {
        let r = a.multipliedReportingOverflow(by: b)
        guard !r.overflow else { throw Failure.overflow }; return r.partialValue
    }
    private static func padded(_ n: UInt64, alignment: UInt64) throws -> UInt64 {
        try add(n, alignment - 1) & ~(alignment - 1)
    }

    private final class Reader {
        let descriptor: Int32
        let size: UInt64
        var bytes = Data()
        var allocation: UInt64 = 0
        init(descriptor: Int32, size: UInt64) { self.descriptor = descriptor; self.size = size }
        func charge(_ n: UInt64) throws {
            allocation = try GGUFValidatedMetadata.add(allocation, n)
            guard allocation <= maximumAllocationBytes else { throw Failure.budget }
        }
        func take(_ count: UInt64) throws -> Data {
            try Task.checkCancellation()
            let end = try GGUFValidatedMetadata.add(UInt64(bytes.count), count)
            guard end <= size else { throw Failure.truncated }
            try charge(count)
            var result = Data(); result.reserveCapacity(Int(count))
            while result.count < Int(count) {
                try Task.checkCancellation()
                var buffer = [UInt8](repeating: 0, count: min(64 * 1_024, Int(count) - result.count))
                let n = buffer.withUnsafeMutableBytes { raw in
                    pread(descriptor, raw.baseAddress, raw.count, off_t(bytes.count + result.count))
                }
                if n < 0 { if errno == EINTR { continue }; throw NSError(domain: NSPOSIXErrorDomain, code: Int(errno)) }
                guard n > 0 else { throw Failure.truncated }
                result.append(contentsOf: buffer.prefix(n))
            }
            bytes.append(result)
            return result
        }
        func integer(_ width: UInt64) throws -> UInt64 {
            let data = try take(width)
            return data.enumerated().reduce(0) { $0 | UInt64($1.element) << (8 * $1.offset) }
        }
        func string(maximum: UInt64 = 1_024 * 1_024 * 1_024) throws -> Data {
            let count = try integer(8)
            guard count <= maximum else { throw Failure.grammar }
            // std::string allocation and the retained validation snapshot.
            try charge(try GGUFValidatedMetadata.add(count, 32))
            return try take(count)
        }
        func value(type: UInt64) throws {
            if type == 8 { _ = try string(); return }
            if type == 9 {
                let element = try integer(4), count = try integer(8)
                guard element != 9, element < 13, count <= 1_024 * 1_024 * 1_024 else { throw Failure.grammar }
                if element == 8 {
                    try charge(try GGUFValidatedMetadata.multiply(count, 32))
                    // Check the minimum wire extent before iterating strings.
                    guard try GGUFValidatedMetadata.add(UInt64(bytes.count), GGUFValidatedMetadata.multiply(count, 8)) <= size else { throw Failure.truncated }
                    for _ in 0..<count { _ = try string() }
                } else {
                    let length = try GGUFValidatedMetadata.multiply(count, scalarWidth(element))
                    try charge(length); _ = try take(length)
                }
                return
            }
            _ = try take(scalarWidth(type))
        }
        func scalarWidth(_ type: UInt64) throws -> UInt64 {
            switch type {
            case 0, 1, 7: return 1
            case 2, 3: return 2
            case 4, 5, 6: return 4
            case 10, 11, 12: return 8
            default: throw Failure.grammar
            }
        }
    }
}

/// Keeps validated split descriptors alive until the synchronous native loader
/// returns. All shards are typed and aggregate-budgeted before native entry.
final class GGUFValidatedFiles {
    static func isProjector(_ url: URL) -> Bool {
        url.lastPathComponent.lowercased().contains("mmproj")
    }

    /// Standalone trained-head files among a package's GGUF files, recognized
    /// by their metadata (`GGUFValidatedMetadata.isNextNHeadOnly`). A package
    /// with one non-projector GGUF file has no sidecar to look for.
    static func nextNHeadFiles(among urls: [URL]) -> Set<URL> {
        let candidates = urls.filter { $0.pathExtension.lowercased() == "gguf" && !isProjector($0) }
        guard candidates.count > 1 else { return [] }
        return Set(candidates.filter { (try? GGUFValidatedMetadata.read(at: $0))?.isNextNHeadOnly == true })
    }

    struct File {
        let url: URL
        let descriptor: Int32
        let metadata: GGUFValidatedMetadata
    }
    private(set) var files: [File] = []
    var mappedEmbeddingBytes: UInt64 {
        guard let primary = files.first?.metadata else { return 0 }
        let sizes = files.map { $0.metadata.perLayerEmbeddingBytes }.filter { $0 > 0 }
        guard sizes.count == 1 else { return 0 }
        return GGUFLoadPolicy.mappedEmbeddingBytes(architecture: primary.architecture, tableBytes: sizes[0])
    }
    private init() {}
    deinit { for file in files { Darwin.close(file.descriptor) } }

    static func open(primary: URL, candidates: [URL]? = nil) throws -> GGUFValidatedFiles {
        let owner = GGUFValidatedFiles()
        var allocation: UInt64 = 0
        func append(_ url: URL) throws -> File {
            let descriptor = try GGUFValidatedMetadata.open(at: url)
            do {
                let metadata = try GGUFValidatedMetadata.read(descriptor: descriptor, requirePayload: true)
                let file = File(url: url, descriptor: descriptor, metadata: metadata)
                owner.files.append(file)
                let sum = allocation.addingReportingOverflow(metadata.allocationBytes)
                guard !sum.overflow, sum.partialValue <= GGUFValidatedMetadata.maximumAllocationBytes else { throw GGUFValidatedMetadata.Failure.budget }
                allocation = sum.partialValue
                return file
            } catch {
                if !owner.files.contains(where: { $0.descriptor == descriptor }) { Darwin.close(descriptor) }
                throw error
            }
        }
        let first = try append(primary)
        let count = Int(first.metadata.splitCount ?? 1)
        guard count > 1 else { try owner.validateUnchanged(); return owner }
        guard let number = first.metadata.splitNumber, Int(number) < count else { throw GGUFValidatedMetadata.Failure.grammar }
        var ordered: [UInt16: File] = [number: first]
        let prefix = primary.deletingPathExtension().lastPathComponent
            .replacingOccurrences(of: #"-[0-9]{5}-of-[0-9]{5}$"#, with: "", options: .regularExpression)
        let standardName = prefix != primary.deletingPathExtension().lastPathComponent
        let urls = try candidates ?? FileManager.default.contentsOfDirectory(at: primary.deletingLastPathComponent(), includingPropertiesForKeys: nil)
        for url in urls.sorted(by: { $0.lastPathComponent < $1.lastPathComponent }) where url != primary
            && url.pathExtension.lowercased() == "gguf" && !isProjector(url) {
            try Task.checkCancellation()
            if standardName, !url.lastPathComponent.hasPrefix(prefix + "-") { continue }
            if (try? GGUFValidatedMetadata.read(at: url))?.isNextNHeadOnly == true { continue }
            let file = try append(url)
            guard file.metadata.splitCount == UInt16(count), let index = file.metadata.splitNumber,
                  Int(index) < count, ordered[index] == nil else { throw GGUFValidatedMetadata.Failure.grammar }
            ordered[index] = file
        }
        guard ordered.count == count else { throw GGUFValidatedMetadata.Failure.truncated }
        owner.files = (0..<count).map { ordered[UInt16($0)]! }
        try owner.validateUnchanged()
        return owner
    }

    func validateUnchanged() throws {
        for file in files {
            guard try BoundedFileReader.identity(fileDescriptor: file.descriptor) == file.metadata.identity else { throw GGUFValidatedMetadata.Failure.changed }
            let current = try GGUFValidatedMetadata.open(at: file.url)
            defer { Darwin.close(current) }
            guard try BoundedFileReader.identity(fileDescriptor: current) == file.metadata.identity else { throw GGUFValidatedMetadata.Failure.changed }
        }
    }
}

enum ModelPackageFormat: String, Codable, Hashable, Sendable {
    case mlxSafetensors
    case gguf
    case unknown
}

enum ModelWeightLayout: Hashable, Sendable {
    case single(String)
    case sharded(index: String?, shards: [String])
    case gguf([String])
}

enum ModelIncompatibilityReason: Error, Hashable, Sendable {
    case notDirectory
    case unreadableDirectory
    case tooManyDirectoryEntries(limit: Int)
    case tooManyPackageEntries(limit: Int)
    case packageTreeTooDeep(limit: Int)
    case tooManyDiagnostics(limit: Int)
    case unsafeSymbolicLink(String)
    case unsupportedBonsaiCacheLinks
    case notRegularFile(String)
    case unreadableFile(String)
    case missingConfiguration
    case emptyConfiguration
    case oversizedMetadata(file: String, limit: Int)
    case malformedConfiguration
    case runtimeModelPreflight(RuntimeModelPreflightFailure)
    case missingRuntimeMetadata(String)
    case malformedRuntimeMetadata(String)
    case unsupportedTokenizerClass(String)
    case unsupportedProcessorClass(String)
    case missingModelType
    case unsupportedArchitecture(String)
    case requiresCustomModelCode(String)
    case requiresDedicatedRuntime(String)
    case notALanguageModel
    case mixedWeightFormats
    case missingWeights
    case incompleteDownload
    case duplicateShardTensor(String)
    case multipleShardIndexes
    case emptyShardIndex
    case malformedShardIndex
    case unsafeShardPath(String)
    case tooManyShards(limit: Int)
    case missingShard(String)
    case shardIndexTensorMismatch(String)
    case invalidWeightFilename(String)
    case nestedWeight(String)
    case unreferencedWeight(String)
    case emptyWeight(String)
    case invalidSafetensorsHeader(String)
    case invalidSafetensorsMetadata(String)
    case unsupportedSafetensorsDType(file: String, dtype: String)
    case oversizedSafetensorsMetadata(file: String, limit: Int)
    case metadataBudgetExceeded(limit: Int)
    case runtimeMetadataBudgetExceeded(limit: Int)
    case truncatedGGUFHeader(file: String, expectedBytes: Int, actualBytes: Int)
    case invalidGGUFMagic(String)
    case unsupportedGGUFVersion(file: String, version: UInt32)
    case zeroGGUFTensorCount(String)
    case excessiveGGUFTensorCount(file: String, count: UInt64, limit: UInt64)
    case zeroGGUFMetadataCount(String)
    case excessiveGGUFMetadataCount(file: String, count: UInt64, limit: UInt64)
    case sizeOverflow
    case unsupportedRuntimeFormat(ModelPackageFormat)
    case packageIdentityChanged
}

extension ModelIncompatibilityReason: LocalizedError {
    var isIncompleteDownload: Bool {
        switch self {
        case .incompleteDownload, .missingShard: true
        default: false
        }
    }

    var errorDescription: String? {
        switch self {
        case .notDirectory:
            return String(localized: "The model package is not a directory.")
        case .unreadableDirectory:
            return String(localized: "The model package directory cannot be read.")
        case .tooManyDirectoryEntries(let limit):
            return String(localized: "The model package contains more than \(limit) direct entries.")
        case .tooManyPackageEntries(let limit):
            return String(localized: "The model package tree contains more than \(limit) entries.")
        case .packageTreeTooDeep(let limit):
            return String(localized: "The model package tree exceeds \(limit) nested levels.")
        case .tooManyDiagnostics(let limit):
            return String(localized: "The model package produced more than \(limit) validation diagnostics.")
        case .unsafeSymbolicLink(let file):
            return String(localized: "The model package contains an unsafe symbolic link: \(Self.safe(file)).")
        case .unsupportedBonsaiCacheLinks:
            return String(localized: "Bonsai cannot load the symbolic links in Hugging Face cache snapshots. Use a folder with regular model files.")
        case .notRegularFile(let file):
            return String(localized: "Model package entry is not a regular file: \(Self.safe(file)).")
        case .unreadableFile(let file):
            return String(localized: "Required model file cannot be read: \(Self.safe(file)).")
        case .missingConfiguration:
            return String(localized: "config.json is missing.")
        case .emptyConfiguration:
            return String(localized: "config.json is empty.")
        case .oversizedMetadata(let file, let limit):
            return String(localized: "\(Self.safe(file)) exceeds the \(limit)-byte metadata limit.")
        case .malformedConfiguration:
            return String(localized: "config.json is malformed.")
        case .runtimeModelPreflight(let failure):
            return failure.localizedDescription
        case .missingRuntimeMetadata(let file):
            return String(localized: "Required runtime metadata is missing: \(Self.safe(file)).")
        case .malformedRuntimeMetadata(let file):
            return String(localized: "Runtime metadata is malformed: \(Self.safe(file)).")
        case .unsupportedTokenizerClass(let name):
            return String(localized: "The pinned tokenizer runtime does not support \(Self.safe(name)).")
        case .unsupportedProcessorClass(let name):
            return String(localized: "The pinned vision processor runtime does not support \(Self.safe(name)).")
        case .missingModelType:
            return String(localized: "config.json does not declare a usable top-level model_type.")
        case .unsupportedArchitecture(let architecture):
            return String(localized: "The current MLX runtime does not support model_type \(Self.safe(architecture)).")
        case .requiresCustomModelCode(let file):
            return String(localized: "This package runs only through its own code file \(Self.safe(file)).")
        case .requiresDedicatedRuntime(let file):
            return String(localized: "This package requires a separate runtime (\(Self.safe(file))).")
        case .notALanguageModel:
            return String(localized: "This package is not a language model.")
        case .mixedWeightFormats:
            return String(localized: "Safetensors and GGUF weights are mixed in one package.")
        case .missingWeights:
            return String(localized: "No model weights were found.")
        case .incompleteDownload:
            return String(localized: "Base model weights are incomplete. Finish the download in the app that started it, then refresh the model list.")
        case .duplicateShardTensor(let tensor):
            return String(localized: "Two Safetensors files declare the same tensor \(Self.safe(tensor)).")
        case .multipleShardIndexes:
            return String(localized: "More than one Safetensors shard index was found.")
        case .emptyShardIndex:
            return String(localized: "The Safetensors shard index has an empty weight_map.")
        case .malformedShardIndex:
            return String(localized: "The Safetensors shard index is malformed.")
        case .unsafeShardPath(let path):
            return String(localized: "The shard index contains an unsafe path: \(Self.safe(path)).")
        case .tooManyShards(let limit):
            return String(localized: "The shard index references more than \(limit) files.")
        case .missingShard(let file):
            return String(localized: "A referenced Safetensors shard is missing: \(Self.safe(file)).")
        case .shardIndexTensorMismatch(let file):
            return String(localized: "The shard index tensor map does not match \(Self.safe(file)).")
        case .invalidWeightFilename(let file):
            return String(localized: "The runtime requires a lowercase .safetensors filename: \(Self.safe(file)).")
        case .nestedWeight(let file):
            return String(localized: "Nested Safetensors files are not accepted: \(Self.safe(file)).")
        case .unreferencedWeight(let file):
            return String(localized: "A Safetensors file is not referenced by the shard index: \(Self.safe(file)).")
        case .emptyWeight(let file):
            return String(localized: "A model weight file is empty: \(Self.safe(file)).")
        case .invalidSafetensorsHeader(let file):
            return String(localized: "A Safetensors header is truncated or invalid: \(Self.safe(file)).")
        case .invalidSafetensorsMetadata(let file):
            return String(localized: "Safetensors metadata is malformed: \(Self.safe(file)).")
        case .unsupportedSafetensorsDType(let file, let dtype):
            return String(localized: "Safetensors dtype \(Self.safe(dtype)) in \(Self.safe(file)) is not supported by the current MLX runtime.")
        case .oversizedSafetensorsMetadata(let file, let limit):
            return String(localized: "Safetensors metadata in \(Self.safe(file)) exceeds \(limit) bytes.")
        case .metadataBudgetExceeded(let limit):
            return String(localized: "Aggregate model metadata exceeds the \(limit)-byte limit.")
        case .runtimeMetadataBudgetExceeded(let limit):
            return String(localized: "Aggregate runtime metadata exceeds the \(limit)-byte limit.")
        case .truncatedGGUFHeader(let file, let expectedBytes, let actualBytes):
            return String(localized: "The GGUF header in \(Self.safe(file)) is truncated (\(actualBytes) of \(expectedBytes) bytes).")
        case .invalidGGUFMagic(let file):
            return String(localized: "The GGUF magic is invalid: \(Self.safe(file)).")
        case .unsupportedGGUFVersion(let file, let version):
            return String(localized: "GGUF version \(version) in \(Self.safe(file)) is not supported; only versions 2 and 3 are recognized.")
        case .zeroGGUFTensorCount(let file):
            return String(localized: "The GGUF header declares no tensors: \(Self.safe(file)).")
        case .excessiveGGUFTensorCount(let file, let count, let limit):
            return String(localized: "The GGUF header in \(Self.safe(file)) declares \(count) tensors, exceeding the \(limit)-tensor limit.")
        case .zeroGGUFMetadataCount(let file):
            return String(localized: "The GGUF header declares no metadata entries: \(Self.safe(file)).")
        case .excessiveGGUFMetadataCount(let file, let count, let limit):
            return String(localized: "The GGUF header in \(Self.safe(file)) declares \(count) metadata entries, exceeding the \(limit)-entry limit.")
        case .sizeOverflow:
            return String(localized: "The model package size cannot be represented safely.")
        case .unsupportedRuntimeFormat(.gguf):
            return String(localized: "GGUF is recognized, but mlx-swift 0.31.6 and mlx-swift-lm 3.31.4 expose no GGUF model loader.")
        case .unsupportedRuntimeFormat(let format):
            return String(localized: "The current MLX runtime does not support \(format.rawValue).")
        case .packageIdentityChanged:
            return String(localized: "The model package path changed since the catalog scan.")
        }
    }

    private static func safe(_ value: String) -> String {
        let cleaned = value.filter { character in
            !character.unicodeScalars.contains {
                CharacterSet.controlCharacters.contains($0)
            }
        }
        return String(cleaned.prefix(160))
    }
}

struct GGUFHeaderSummary: Hashable, Sendable {
    let version: UInt32
    let tensorCount: UInt64
    let metadataCount: UInt64
}

struct ModelPackageInspection: Hashable, Sendable {
    let canonicalURL: URL
    let format: ModelPackageFormat
    let architecture: String?
    let quantizationLabel: String?
    let kind: ModelKind
    let capabilities: ModelCapabilities
    let weightLayout: ModelWeightLayout?
    let ggufHeader: GGUFHeaderSummary?
    let sizeBytes: Int64
    let incompatibilities: [ModelIncompatibilityReason]
    let preOpensThinking: Bool
    let directEntryCount: Int
    let isModelPackage: Bool
    let samplingMetadata: ModelSamplingMetadata
    let preparedMetadata: PreparedModelMetadata
    let mtpCapability: MTPPackageCapability?

    init(
        canonicalURL: URL,
        format: ModelPackageFormat,
        architecture: String?,
        quantizationLabel: String? = nil,
        kind: ModelKind,
        capabilities: ModelCapabilities,
        weightLayout: ModelWeightLayout?,
        ggufHeader: GGUFHeaderSummary? = nil,
        sizeBytes: Int64,
        incompatibilities: [ModelIncompatibilityReason],
        preOpensThinking: Bool,
        directEntryCount: Int,
        isModelPackage: Bool,
        samplingMetadata: ModelSamplingMetadata = .empty,
        preparedMetadata: PreparedModelMetadata? = nil,
        mtpCapability: MTPPackageCapability? = nil
    ) {
        self.canonicalURL = canonicalURL
        self.format = format
        self.architecture = architecture
        self.quantizationLabel = quantizationLabel
        self.kind = kind
        self.capabilities = capabilities
        self.weightLayout = weightLayout
        self.ggufHeader = ggufHeader
        self.sizeBytes = sizeBytes
        self.incompatibilities = incompatibilities
        self.preOpensThinking = preOpensThinking
        self.directEntryCount = directEntryCount
        self.isModelPackage = isModelPackage
        self.samplingMetadata = samplingMetadata
        self.mtpCapability = mtpCapability
        // Compatibility construction belongs to the inspection/service layer.
        // Production discovery passes its already-read configuration below.
        self.preparedMetadata = preparedMetadata ?? .prepare(at: canonicalURL, format: format)
    }

    var isLoadable: Bool {
        isModelPackage
            && (format == .mlxSafetensors || format == .gguf)
            && incompatibilities.isEmpty
    }

    var incompatibilityDescription: String {
        if incompatibilities.contains(where: \.isIncompleteDownload) {
            return ModelIncompatibilityReason.incompleteDownload.localizedDescription
        }
        if incompatibilities.contains(.unsupportedBonsaiCacheLinks) {
            return ModelIncompatibilityReason.unsupportedBonsaiCacheLinks.localizedDescription
        }
        return incompatibilities
            .prefix(3)
            .compactMap(\.errorDescription)
            .joined(separator: " ")
    }
}

/// Bounded, read-only inspection of a local model package.
/// The probe opens metadata, Safetensors headers, and fixed GGUF headers only;
/// tensor payloads are never read.
enum ModelPackageProbe {
    static let maximumDirectoryEntries = 10_000
    static let maximumPackageEntries = 50_000
    static let maximumPackageDepth = 16
    static let maximumShardIndexBytes = 4 * 1024 * 1024
    static let maximumSafetensorsHeaderBytes = 8 * 1024 * 1024
    static let maximumAggregateMetadataBytes = 32 * 1024 * 1024
    static let maximumOptionalTemplateBytes = 1024 * 1024
    static let maximumRuntimeConfigurationBytes = 8 * 1024 * 1024
    static let maximumRuntimeJSONBytes = 64 * 1024 * 1024
    static let maximumAggregateRuntimeMetadataBytes = 128 * 1024 * 1024
    static let maximumShards = 1_024
    static let maximumTensorsPerFile = 100_000
    static let maximumDiagnostics = 128
    static let maximumTokenizerVocabularyEntries = 1_000_000
    static let maximumTokenizerMerges = 1_000_000
    static let maximumAddedTokens = 100_000
    static let maximumTokenizerTokenBytes = 16 * 1024

    static let maximumTokenizerComponentDepth = 128
    static let ggufHeaderByteCount = 24
    static let maximumGGUFTensorCount: UInt64 = 1_000_000
    static let maximumGGUFMetadataCount: UInt64 = 1_000_000

    static func probe(at packageURL: URL) async throws -> ModelPackageInspection {
        #if DEBUG
        let observer = CompletedSafetensorsPart.afterHeaderReadForTesting
        let worker = Task.detached(priority: .userInitiated) {
            try await CompletedSafetensorsPart.$afterHeaderReadForTesting.withValue(observer) {
                try await probeDetached(at: packageURL)
            }
        }
        #else
        let worker = Task.detached(priority: .userInitiated) { try await probeDetached(at: packageURL) }
        #endif
        return try await withTaskCancellationHandler(operation: { try await worker.value }, onCancel: { worker.cancel() })
    }

    private static func probeDetached(at packageURL: URL) async throws -> ModelPackageInspection {
        try Task.checkCancellation()

        let canonicalURL = packageURL.standardizedFileURL.resolvingSymlinksInPath()
        guard let packageValues = try? canonicalURL.resourceValues(forKeys: [.isDirectoryKey]),
              packageValues.isDirectory == true
        else {
            return failedInspection(
                canonicalURL: canonicalURL,
                reason: .notDirectory
            )
        }

        let entries: [URL]
        do {
            entries = try immediateEntries(in: canonicalURL)
        } catch is CancellationError {
            throw CancellationError()
        } catch let error as DirectoryReadError {
            let reason: ModelIncompatibilityReason = switch error {
            case .unreadable: .unreadableDirectory
            case .tooManyEntries: .tooManyDirectoryEntries(limit: maximumDirectoryEntries)
            }
            return failedInspection(canonicalURL: canonicalURL, reason: reason)
        }

        var entriesByName = Dictionary(
            entries.map { ($0.lastPathComponent, $0) },
            uniquingKeysWith: { first, _ in first }
        )
        var reasons: [ModelIncompatibilityReason] = []
        var completedParts: [URL: CompletedSafetensorsPart.Snapshot] = [:]
        var partMetadataBytes = 0
        for file in entries where CompletedSafetensorsPart.isCandidate(file)
            && (try? file.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) != true {
            do {
                let part = try CompletedSafetensorsPart.read(at: file)
                partMetadataBytes += part.headerData.count
                guard partMetadataBytes <= maximumAggregateMetadataBytes else {
                    append(.metadataBudgetExceeded(limit: maximumAggregateMetadataBytes), to: &reasons)
                    break
                }
                completedParts[file] = part
                let logical = String(file.lastPathComponent.dropLast(".part".count))
                if entriesByName[logical] == nil { entriesByName[logical] = file }
            } catch is CancellationError { throw CancellationError() }
            catch { append(.incompleteDownload, to: &reasons) }
        }
        let configURL = entriesByName["config.json"]
        let safetensorCandidates = entries.filter {
            $0.lastPathComponent.lowercased().hasSuffix(".safetensors")
                || ($0.lastPathComponent.lowercased().hasSuffix(".safetensors.part")
                    && (try? $0.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) != true)
        }
        let safetensors = safetensorCandidates.filter {
            $0.lastPathComponent.hasSuffix(".safetensors") || completedParts[$0] != nil
        }
        let shardIndexCandidates = entries.filter {
            $0.lastPathComponent.lowercased().hasSuffix(".safetensors.index.json")
        }
        let shardIndexes = shardIndexCandidates.filter {
            $0.lastPathComponent.hasSuffix(".safetensors.index.json")
        }
        let nextNHeads = GGUFValidatedFiles.nextNHeadFiles(among: entries)
        let ggufWeights = entries.filter {
            $0.pathExtension.lowercased() == "gguf" && !nextNHeads.contains($0)
        }
        // A loose downloader file must not turn a library root into a model
        // and hide its children. Part-only packages qualify through their
        // usable config below, preserving the Q7 traversal behavior.
        let hasWeightMarker = safetensorCandidates.contains {
            $0.lastPathComponent.lowercased().hasSuffix(".safetensors")
        } || !shardIndexCandidates.isEmpty || !ggufWeights.isEmpty

        let strictSafetensors = Set(safetensors)
        for file in safetensorCandidates where !strictSafetensors.contains(file)
            && !CompletedSafetensorsPart.isCandidate(file) {
            append(.invalidWeightFilename(file.lastPathComponent), to: &reasons)
        }
        let strictShardIndexes = Set(shardIndexes)
        for file in shardIndexCandidates where !strictShardIndexes.contains(file) {
            append(.invalidWeightFilename(file.lastPathComponent), to: &reasons)
        }
        var inspection = ModelConfigInspection.unknown
        var configurationData: Data?
        var configurationIdentity: RegularFileIdentity?
        var weightLayout: ModelWeightLayout?
        var ggufHeader: GGUFHeaderSummary?
        var tensorNames = Set<String>()
        var ngramTableBytes: UInt64 = 0
        var sizeBytes: Int64 = 0
        var metadataBytes = 0

        let format: ModelPackageFormat
        if (!safetensors.isEmpty || !shardIndexes.isEmpty) && !ggufWeights.isEmpty {
            format = .unknown
            append(.mixedWeightFormats, to: &reasons)
        } else if !safetensorCandidates.isEmpty || !shardIndexCandidates.isEmpty {
            format = .mlxSafetensors
        } else if !ggufWeights.isEmpty {
            format = .gguf
        } else {
            format = .unknown
        }

        if let configURL {
            switch readMetadataFile(
                configURL,
                label: "config.json",
                maximumBytes: ModelConfigDecoder.maximumConfigBytes,
                didRead: { configurationIdentity = $0 }
            ) {
            case .success(let data):
                if data.isEmpty {
                    append(.emptyConfiguration, to: &reasons)
                } else if !jsonObjectHasUniqueKeys(data) {
                    append(.malformedConfiguration, to: &reasons)
                } else {
                    do {
                        inspection = try ModelConfigDecoder.inspect(data)
                        configurationData = data
                        if format == .mlxSafetensors,
                           inspection.architecture == nil {
                            append(.missingModelType, to: &reasons)
                        }
                    } catch ModelConfigDecodingError.oversized {
                        append(
                            .oversizedMetadata(
                                file: "config.json",
                                limit: ModelConfigDecoder.maximumConfigBytes
                            ),
                            to: &reasons
                        )
                    } catch {
                        append(.malformedConfiguration, to: &reasons)
                    }
                }
            case .failure(let reason):
                append(reason, to: &reasons)
            }
        } else if format != .gguf {
            append(.missingConfiguration, to: &reasons)
        }

        // A random folder containing an unrelated config.json must not hide nested models.
        // Config-only directories become catalog entries only when model_type is usable.
        let isModelPackage = hasWeightMarker
            || (configURL != nil && inspection.architecture != nil)
        let isNativeBonsai = format == .mlxSafetensors && inspection.architecture == BonsaiNativeLoader.modelType
        // The native loader seals the package tree before allocating weights.
        // Cache links can supply bounded discovery metadata but fail that seal.
        let hasBonsaiCacheLinks = isNativeBonsai && entries.contains { entry in
            (try? entry.resourceValues(forKeys: [.isSymbolicLinkKey]).isSymbolicLink) == true
                && huggingFaceCacheBlob(for: entry) != nil
        }
        if hasBonsaiCacheLinks { append(.unsupportedBonsaiCacheLinks, to: &reasons) }
        let mtpCapability: MTPPackageCapability? = if isNativeBonsai, !hasBonsaiCacheLinks, entriesByName["mtp"] != nil {
            try inspectBonsaiMTPHead(at: canonicalURL, configuration: configurationData)
        } else {
            nil
        }
        if isModelPackage {
            for reason in try auditPackageTree(at: canonicalURL, completedParts: Set(completedParts.keys),
                                               acceptsBonsaiMTPHead: mtpCapability != nil) {
                append(reason, to: &reasons)
            }
        }

        switch format {
        case .mlxSafetensors:
            inspectSafetensors(
                files: safetensors,
                completedParts: completedParts,
                shardIndexes: shardIndexes,
                entriesByName: entriesByName,
                reasons: &reasons,
                layout: &weightLayout,
                sizeBytes: &sizeBytes,
                metadataBytes: &metadataBytes,
                tensorNames: &tensorNames,
                ngramTableBytes: &ngramTableBytes
            )
            // Inspect validated header names, never filenames or tensor payloads.
            // An optional head alone is not a complete base-model checkpoint.
            if !tensorNames.isEmpty, tensorNames.allSatisfy({ name in
                name.split(separator: ".").contains {
                    $0 == "mtp" || $0 == "mtp_layers" || $0 == "nextn_predict_layers"
                }
            }) {
                append(.incompleteDownload, to: &reasons)
            }
        case .gguf:
            inspectGGUF(
                files: ggufWeights,
                reasons: &reasons,
                layout: &weightLayout,
                sizeBytes: &sizeBytes,
                headerSummary: &ggufHeader
            )
        case .unknown:
            if configURL != nil && ggufWeights.isEmpty && safetensorCandidates.isEmpty {
                append(.missingWeights, to: &reasons)
            }
        }

        if format == .mlxSafetensors,
           let architecture = inspection.architecture {
            let isSupported: Bool
            if architecture == BonsaiNativeLoader.modelType {
                isSupported = true
            } else {
                switch inspection.kind {
                case .llm:
                    isSupported = await LLMTypeRegistry.shared.contains(architecture)
                case .vlm:
                    isSupported = await VLMTypeRegistry.shared.contains(architecture)
                }
            }
            if !isSupported {
                if let codeFile = inspection.customModelCode {
                    append(inspection.requiresDedicatedRuntime
                        ? .requiresDedicatedRuntime(codeFile) : .requiresCustomModelCode(codeFile), to: &reasons)
                } else if !inspection.declaresLanguageModel {
                    append(.notALanguageModel, to: &reasons)
                } else {
                    append(.unsupportedArchitecture(architecture), to: &reasons)
                }
            }
        }

        if format == .mlxSafetensors,
           let architecture = inspection.architecture,
           let configurationData,
           !tensorNames.isEmpty,
           case .incompatible(let failure) = RuntimeModelPreflight.inspect(
               configuration: configurationData,
               architecture: architecture,
               tensorNames: tensorNames
           ) {
            append(.runtimeModelPreflight(failure), to: &reasons)
        }

        let runtimeMetadata = isModelPackage && format == .mlxSafetensors
            && !reasons.contains(.notALanguageModel)
            ? inspectRuntimeMetadata(
                entriesByName: entriesByName,
                kind: inspection.kind,
                architecture: inspection.architecture,
                declaresVideoToken: inspection.capabilities.videoInput == .declared,
                reasons: &reasons
            )
            : RuntimeMetadataInspection.unknown
        let ggufMetadata = isModelPackage && format == .gguf
            ? inspectGGUFRuntimeMetadata(files: ggufWeights)
            : GGUFMetadataInspection.unknown
        let sampling = isModelPackage ? try await ModelSamplingMetadata.load(at: canonicalURL, format: format,
            architecture: ggufMetadata.architecture ?? inspection.architecture, gguf: ggufMetadata.sampling) : .empty
        let finalCanonicalURL = packageURL.standardizedFileURL.resolvingSymlinksInPath()
        if finalCanonicalURL.path != canonicalURL.path {
            append(.packageIdentityChanged, to: &reasons)
        }
        if let configurationIdentity, let configURL,
           (try? BoundedFileReader.identity(at: huggingFaceCacheBlob(for: configURL) ?? configURL)) != configurationIdentity {
            append(.packageIdentityChanged, to: &reasons)
        }
        for part in completedParts.values where (try? part.isUnchanged()) != true {
            append(.incompleteDownload, to: &reasons)
        }
        try Task.checkCancellation()
        return ModelPackageInspection(
            canonicalURL: canonicalURL,
            format: format,
            architecture: ggufMetadata.architecture ?? inspection.architecture,
            quantizationLabel: ggufMetadata.quantizationLabel
                ?? inspection.quantizationBits.map { "\($0)bit" },
            kind: ggufMetadata.visionInput == .declared ? .vlm : inspection.kind,
            capabilities: ModelCapabilities(
                contextWindow: ggufMetadata.contextWindow
                    ?? inspection.capabilities.contextWindow,
                visionInput: ggufMetadata.visionInput == .unknown
                    ? inspection.capabilities.visionInput
                    : ggufMetadata.visionInput,
                videoInput: format == .gguf
                    ? ggufMetadata.videoInput
                    : inspection.architecture == BonsaiNativeLoader.modelType ? .unavailable : runtimeMetadata.videoInput,
                audioInput: ggufMetadata.audioInput,
                toolCalling: ggufMetadata.toolCalling == .unknown
                    ? runtimeMetadata.toolCalling
                    : ggufMetadata.toolCalling,
                thinkingControl: ggufMetadata.thinkingControl == .unknown
                    ? runtimeMetadata.thinkingControl
                    : ggufMetadata.thinkingControl,
                reasoningEffortControl: ggufMetadata.reasoningEffortControl == .unknown
                    ? runtimeMetadata.reasoningEffortControl
                    : ggufMetadata.reasoningEffortControl,
                reasoningStrengths: ggufMetadata.reasoningStrengths.isEmpty
                    ? runtimeMetadata.reasoningStrengths
                    : ggufMetadata.reasoningStrengths,
                thinkingHistory: runtimeMetadata.thinkingHistory,
                recommendedSampling: ggufMetadata.recommendedSampling
                    ?? runtimeMetadata.recommendedSampling
                    ?? ModelSamplingRecommendations.familyDefault(
                        architecture: ggufMetadata.architecture ?? inspection.architecture),
                functionXMLToolCalls: format == .gguf || !runtimeMetadata.functionXMLToolCalls ? nil : true
            ),
            weightLayout: weightLayout,
            ggufHeader: ggufHeader,
            sizeBytes: sizeBytes,
            incompatibilities: reasons,
            preOpensThinking: runtimeMetadata.preOpensThinking,
            directEntryCount: entries.count,
            isModelPackage: isModelPackage,
            samplingMetadata: sampling,
            preparedMetadata: .prepare(at: canonicalURL, format: format,
                configuration: configurationData, configurationIdentity: configurationIdentity, ggufFiles: ggufWeights, allowCompatibilityRead: false,
                diskBackedTableBytes: MLXDiskBackedTables.onDiskBytes(architecture: inspection.architecture,
                                                                     tableBytes: ngramTableBytes)),
            mtpCapability: mtpCapability
        )
    }

    /// Shared bounded tree/shard/tokenizer validation for native encoders. This
    /// does not run LLM/VLM architecture admission or label an encoder a chat model.
    static func embeddingStructure(at directory: URL) throws -> Int64 {
        let root = try WorkspaceRootValidator.validatedDirectory(directory)
        let entries = try immediateEntries(in: root.url)
        let names = Dictionary(entries.map { ($0.lastPathComponent, $0) }, uniquingKeysWith: { a, _ in a })
        var reasons = try auditPackageTree(at: root.url)
        var layout: ModelWeightLayout?, bytes: Int64 = 0, metadataBytes = 0, tensors = Set<String>(), tables: UInt64 = 0
        inspectSafetensors(files: entries.filter { $0.pathExtension == "safetensors" },
            shardIndexes: entries.filter { $0.lastPathComponent.hasSuffix(".safetensors.index.json") },
            entriesByName: names, reasons: &reasons, layout: &layout, sizeBytes: &bytes,
            metadataBytes: &metadataBytes, tensorNames: &tensors, ngramTableBytes: &tables)
        func object(_ relative: String, maximum: Int) throws -> [String: Any] {
            let policy = WorkspacePathPolicy(rootURL: root.url)
            let snapshot = try policy.readFile(at: relative, maximumBytes: maximum)
            guard !snapshot.isTruncated, jsonObjectHasUniqueKeys(snapshot.data),
                  let object = try JSONSerialization.jsonObject(with: snapshot.data) as? [String: Any] else { throw KnowledgeError.corrupt }
            return object
        }
        let config = try object("config.json", maximum: 65_536)
        guard config["quantization"] == nil, config["quantization_config"] == nil,
              config["per_layer_quantization"] == nil else { throw KnowledgeError.unsupported }
        _ = try object("1_Pooling/config.json", maximum: 16_384)
        let tokenizer = try object("tokenizer.json", maximum: maximumRuntimeJSONBytes)
        let configuration = try object("tokenizer_config.json", maximum: maximumRuntimeConfigurationBytes)
        if let reason = validateTokenizerMetadata(tokenizerData: tokenizer, tokenizerConfiguration: configuration) { reasons.append(reason) }
        // The native factory recognizes only this exact index basename.
        guard !entries.contains(where: { $0.lastPathComponent.hasSuffix(".safetensors.index.json") && $0.lastPathComponent != "model.safetensors.index.json" }),
              !entries.contains(where: { $0.pathExtension.lowercased() == "gguf" }),
              reasons.isEmpty, !tensors.isEmpty, layout != nil,
              try WorkspaceRootValidator.validatedDirectory(root.url) == root else { throw KnowledgeError.unsupported }
        return bytes
    }

    private static func inspectSafetensors(
        files: [URL],
        completedParts: [URL: CompletedSafetensorsPart.Snapshot] = [:],
        shardIndexes: [URL],
        entriesByName: [String: URL],
        reasons: inout [ModelIncompatibilityReason],
        layout: inout ModelWeightLayout?,
        sizeBytes: inout Int64,
        metadataBytes: inout Int,
        tensorNames: inout Set<String>,
        ngramTableBytes: inout UInt64
    ) {
        var tables: UInt64 = 0
        defer { ngramTableBytes = tables }
        func tableBytes(_ header: SafetensorsHeader) -> UInt64 {
            header.tensors.reduce(0) { total, tensor in
                guard MLXDiskBackedTables.isNGramTable(tensor.name), tensor.descriptor.dataOffsets.count == 2 else { return total }
                return ModelLoadMemory.add(total, tensor.descriptor.dataOffsets[1] - tensor.descriptor.dataOffsets[0])
            }
        }
        guard !files.isEmpty || !shardIndexes.isEmpty else {
            append(.missingWeights, to: &reasons)
            return
        }

        if shardIndexes.count > 1 {
            append(.multipleShardIndexes, to: &reasons)
            return
        }

        if let indexURL = shardIndexes.first {
            let indexName = indexURL.lastPathComponent
            let indexData: Data
            switch readMetadataFile(
                indexURL,
                label: indexName,
                maximumBytes: maximumShardIndexBytes
            ) {
            case .success(let data):
                indexData = data
            case .failure(let reason):
                append(reason, to: &reasons)
                return
            }

            guard !indexData.isEmpty else {
                append(.emptyShardIndex, to: &reasons)
                return
            }
            guard jsonObjectHasUniqueKeys(indexData) else {
                append(.malformedShardIndex, to: &reasons)
                return
            }

            let rawIndex: RawShardIndex
            do {
                rawIndex = try JSONDecoder().decode(RawShardIndex.self, from: indexData)
            } catch {
                append(.malformedShardIndex, to: &reasons)
                return
            }

            let shardNames = Array(Set(rawIndex.weightMap.values)).sorted()
            guard !shardNames.isEmpty else {
                append(.emptyShardIndex, to: &reasons)
                return
            }
            guard shardNames.count <= maximumShards else {
                append(.tooManyShards(limit: maximumShards), to: &reasons)
                return
            }

            let indexedFiles = Set(shardNames.compactMap { entriesByName[$0] })
            for file in files where !indexedFiles.contains(file) {
                append(.unreferencedWeight(file.lastPathComponent), to: &reasons)
            }
            layout = .sharded(index: indexName, shards: shardNames.map { entriesByName[$0]?.lastPathComponent ?? $0 })
            var indexedTensorNamesByShard: [String: Set<String>] = [:]
            indexedTensorNamesByShard.reserveCapacity(shardNames.count)
            for (tensorName, shardName) in rawIndex.weightMap {
                indexedTensorNamesByShard[shardName, default: []].insert(tensorName)
            }
            var validatedTensorNames: [String: Set<String>] = [:]
            for shardName in shardNames {
                if Task.isCancelled { return }
                guard isSafeShardName(shardName) else {
                    append(.unsafeShardPath(shardName), to: &reasons)
                    continue
                }
                guard let shardURL = entriesByName[shardName] else {
                    append(.missingShard(shardName), to: &reasons)
                    continue
                }
                validateSafetensors(
                    shardURL,
                    label: shardName,
                    completedPart: completedParts[shardURL],
                    reasons: &reasons,
                    sizeBytes: &sizeBytes,
                    metadataBytes: &metadataBytes,
                    onValidated: { header in
                        validatedTensorNames[shardName] = Set(header.tensors.map(\.name))
                        tables = ModelLoadMemory.add(tables, tableBytes(header))
                    }
                )
            }
            for shardName in shardNames {
                guard let actualNames = validatedTensorNames[shardName] else { continue }
                tensorNames.formUnion(actualNames)
                let indexedTensorNames = indexedTensorNamesByShard[shardName] ?? []
                if actualNames != indexedTensorNames {
                    append(.shardIndexTensorMismatch(shardName), to: &reasons)
                }
            }
            return
        }

        if files.count > 1 {
            let sorted = files.sorted { $0.lastPathComponent < $1.lastPathComponent }
            var duplicates = Set<String>()
            for file in sorted {
                var validatedNames = Set<String>()
                validateSafetensors(
                    file,
                    label: file.lastPathComponent,
                    completedPart: completedParts[file],
                    reasons: &reasons,
                    sizeBytes: &sizeBytes,
                    metadataBytes: &metadataBytes,
                    onValidated: {
                        validatedNames = Set($0.tensors.map(\.name))
                        tables = ModelLoadMemory.add(tables, tableBytes($0))
                    }
                )
                duplicates.formUnion(tensorNames.intersection(validatedNames))
                tensorNames.formUnion(validatedNames)
            }
            // An index would have resolved this; enumeration silently keeps one copy.
            for tensor in duplicates.sorted() {
                append(.duplicateShardTensor(tensor), to: &reasons)
            }
            layout = .sharded(index: nil, shards: sorted.map(\.lastPathComponent))
            return
        }

        guard let file = files.first else {
            append(.missingWeights, to: &reasons)
            return
        }
        layout = .single(file.lastPathComponent)
        var validatedNames = Set<String>()
        validateSafetensors(
            file,
            label: file.lastPathComponent,
            completedPart: completedParts[file],
            reasons: &reasons,
            sizeBytes: &sizeBytes,
            metadataBytes: &metadataBytes,
            onValidated: {
                validatedNames = Set($0.tensors.map(\.name))
                tables = ModelLoadMemory.add(tables, tableBytes($0))
            }
        )
        tensorNames.formUnion(validatedNames)
    }

    private static func validateSafetensors(
        _ url: URL,
        label: String,
        completedPart: CompletedSafetensorsPart.Snapshot? = nil,
        borrowedFile: OpenedRegularFile? = nil,
        reasons: inout [ModelIncompatibilityReason],
        sizeBytes: inout Int64,
        metadataBytes: inout Int,
        onValidated: ((SafetensorsHeader) -> Void)? = nil
    ) {
        let handle: FileHandle?
        let fileSize: Int64
        if let completedPart {
            // Discovery already read this exact bounded header. Reuse it so
            // the owner file is opened for its header only once per probe.
            handle = nil
            fileSize = completedPart.sizeBytes
        } else if let borrowedFile {
            handle = borrowedFile.handle
            fileSize = borrowedFile.size
        } else {
            switch openRegularFile(url, label: label) {
            case .success(let file): handle = file.handle; fileSize = file.size
            case .failure(let reason): append(reason, to: &reasons); return
            }
        }
        defer { if borrowedFile == nil { try? handle?.close() } }

        guard fileSize > 0 else {
            append(.emptyWeight(label), to: &reasons)
            return
        }
        guard fileSize >= 8 else {
            append(.invalidSafetensorsHeader(label), to: &reasons)
            return
        }

        do {
            let lengthData: Data
            if let completedPart {
                var count = UInt64(completedPart.headerData.count).littleEndian
                lengthData = withUnsafeBytes(of: &count) { Data($0) }
            } else {
                // The non-cached branch above always owns a regular-file FD.
                lengthData = try readExactly(8, from: handle!)
            }
            guard lengthData.count == 8 else {
                append(.invalidSafetensorsHeader(label), to: &reasons)
                return
            }

            var headerLength: UInt64 = 0
            for (offset, byte) in lengthData.enumerated() {
                headerLength |= UInt64(byte) << UInt64(offset * 8)
            }
            guard headerLength > 0 else {
                append(.invalidSafetensorsHeader(label), to: &reasons)
                return
            }
            guard headerLength <= UInt64(maximumSafetensorsHeaderBytes) else {
                append(
                    .oversizedSafetensorsMetadata(
                        file: label,
                        limit: maximumSafetensorsHeaderBytes
                    ),
                    to: &reasons
                )
                return
            }
            guard headerLength <= UInt64(fileSize - 8),
                  let headerCount = Int(exactly: headerLength)
            else {
                append(.invalidSafetensorsHeader(label), to: &reasons)
                return
            }

            let (newMetadataBytes, overflow) = metadataBytes.addingReportingOverflow(headerCount)
            guard !overflow,
                  newMetadataBytes <= maximumAggregateMetadataBytes
            else {
                append(
                    .metadataBudgetExceeded(limit: maximumAggregateMetadataBytes),
                    to: &reasons
                )
                return
            }
            metadataBytes = newMetadataBytes

            let headerData = try completedPart?.headerData ?? readExactly(headerCount, from: handle!)
            guard headerData.count == headerCount,
                  headerData.first == 0x7B,
                  jsonObjectHasUniqueKeys(headerData)
            else {
                append(.invalidSafetensorsHeader(label), to: &reasons)
                return
            }

            let header = try JSONDecoder().decode(SafetensorsHeader.self, from: headerData)
            guard !header.tensors.isEmpty,
                  header.tensors.count <= maximumTensorsPerFile
            else {
                append(.invalidSafetensorsMetadata(label), to: &reasons)
                return
            }

            let payloadSize = UInt64(fileSize - 8) - headerLength
            var ranges: [(start: UInt64, end: UInt64)] = []
            var containsPayloadTensor = false
            for namedTensor in header.tensors {
                let tensor = namedTensor.descriptor
                guard let bitsPerElement = runtimeBitsPerElement(for: tensor.dtype) else {
                    append(
                        .unsupportedSafetensorsDType(file: label, dtype: tensor.dtype),
                        to: &reasons
                    )
                    return
                }
                guard tensor.dataOffsets.count == 2,
                      tensor.dataOffsets[0] <= tensor.dataOffsets[1],
                      tensor.dataOffsets[1] <= payloadSize,
                      let expectedByteCount = tensorByteCount(
                          tensor,
                          bitsPerElement: bitsPerElement
                      ),
                      tensor.dataOffsets[1] - tensor.dataOffsets[0] == expectedByteCount
                else {
                    append(.invalidSafetensorsMetadata(label), to: &reasons)
                    return
                }
                containsPayloadTensor = containsPayloadTensor || expectedByteCount > 0
                ranges.append((tensor.dataOffsets[0], tensor.dataOffsets[1]))
            }
            ranges.sort {
                if $0.start == $1.start { return $0.end < $1.end }
                return $0.start < $1.start
            }
            guard ranges.first?.start == 0,
                  ranges.last?.end == payloadSize,
                  containsPayloadTensor
            else {
                append(.invalidSafetensorsMetadata(label), to: &reasons)
                return
            }
            for index in ranges.indices.dropFirst() {
                guard ranges[index].start == ranges[index - 1].end else {
                    append(.invalidSafetensorsMetadata(label), to: &reasons)
                    return
                }
            }
            addFileSize(fileSize, reasons: &reasons, total: &sizeBytes)
            onValidated?(header)
        } catch is CancellationError {
            return
        } catch {
            append(.invalidSafetensorsMetadata(label), to: &reasons)
        }
    }

    private static func inspectGGUF(
        files: [URL],
        reasons: inout [ModelIncompatibilityReason],
        layout: inout ModelWeightLayout?,
        sizeBytes: inout Int64,
        headerSummary: inout GGUFHeaderSummary?
    ) {
        let sortedFiles = files.sorted { $0.lastPathComponent < $1.lastPathComponent }
        let mainFiles = sortedFiles.filter { !GGUFValidatedFiles.isProjector($0) }
        layout = .gguf((mainFiles.isEmpty ? sortedFiles : mainFiles).map(\.lastPathComponent))
        let inspectionOrder = sortedFiles.sorted { lhs, rhs in
            let lhsIsProjector = lhs.lastPathComponent.lowercased().contains("mmproj")
            let rhsIsProjector = rhs.lastPathComponent.lowercased().contains("mmproj")
            if lhsIsProjector != rhsIsProjector {
                return !lhsIsProjector
            }
            return lhs.lastPathComponent < rhs.lastPathComponent
        }
        for file in inspectionOrder {
            let label = file.lastPathComponent
            let opened: OpenedRegularFile
            switch openRegularFile(file, label: label) {
            case .success(let openedFile):
                opened = openedFile
            case .failure(let reason):
                append(reason, to: &reasons)
                continue
            }
            let handle = opened.handle
            defer { try? handle.close() }
            let fileSize = opened.size
            guard fileSize > 0 else {
                append(.emptyWeight(label), to: &reasons)
                continue
            }
            do {
                let header = try readExactly(ggufHeaderByteCount, from: handle)
                guard header.count == ggufHeaderByteCount else {
                    append(
                        .truncatedGGUFHeader(
                            file: label,
                            expectedBytes: ggufHeaderByteCount,
                            actualBytes: header.count
                        ),
                        to: &reasons
                    )
                    addFileSize(fileSize, reasons: &reasons, total: &sizeBytes)
                    continue
                }
                guard header.prefix(4) == Data([0x47, 0x47, 0x55, 0x46]) else {
                    append(.invalidGGUFMagic(label), to: &reasons)
                    addFileSize(fileSize, reasons: &reasons, total: &sizeBytes)
                    continue
                }

                let version = littleEndianUInt32(header, offset: 4)
                guard version == 2 || version == 3 else {
                    append(
                        .unsupportedGGUFVersion(file: label, version: version),
                        to: &reasons
                    )
                    addFileSize(fileSize, reasons: &reasons, total: &sizeBytes)
                    continue
                }

                var tensorCount = littleEndianUInt64(header, offset: 8)
                let metadataCount = littleEndianUInt64(header, offset: 16)
                if tensorCount == 0,
                   let root = try? GGUFValidatedMetadata.read(descriptor: handle.fileDescriptor),
                   root.splitNumber == 0, (root.splitCount ?? 1) > 1,
                   let split = try? GGUFValidatedFiles.open(primary: file, candidates: files),
                   split.files[0].metadata.identity == root.identity {
                    // A complete split can store vocabulary and metadata in
                    // part zero and all tensor payloads in the later parts.
                    tensorCount = split.files.reduce(0) { $0 + $1.metadata.tensorCount }
                }
                var validCounts = true
                if tensorCount == 0 {
                    append(.zeroGGUFTensorCount(label), to: &reasons)
                    validCounts = false
                } else if tensorCount > maximumGGUFTensorCount {
                    append(
                        .excessiveGGUFTensorCount(
                            file: label,
                            count: tensorCount,
                            limit: maximumGGUFTensorCount
                        ),
                        to: &reasons
                    )
                    validCounts = false
                }
                if metadataCount == 0 {
                    append(.zeroGGUFMetadataCount(label), to: &reasons)
                    validCounts = false
                } else if metadataCount > maximumGGUFMetadataCount {
                    append(
                        .excessiveGGUFMetadataCount(
                            file: label,
                            count: metadataCount,
                            limit: maximumGGUFMetadataCount
                        ),
                        to: &reasons
                    )
                    validCounts = false
                }
                if validCounts, headerSummary == nil {
                    headerSummary = GGUFHeaderSummary(
                        version: version,
                        tensorCount: tensorCount,
                        metadataCount: metadataCount
                    )
                }
                addFileSize(fileSize, reasons: &reasons, total: &sizeBytes)
            } catch is CancellationError {
                return
            } catch {
                append(.unreadableFile(label), to: &reasons)
            }
        }
    }

    /// Reads capability-bearing GGUF metadata without allocating tensor data.
    /// Header validation remains independent so malformed optional metadata can
    /// never turn a recognized package scan into an unsafe weight load.
    private static let ggufMetadataCache = ModelMetadataCache<[ModelMetadataFileStamp], GGUFMetadataInspection>()

    private static func inspectGGUFRuntimeMetadata(
        files: [URL]
    ) -> GGUFMetadataInspection {
        let regularFiles = files.compactMap { url -> (URL, Int64)? in
            guard let values = try? url.resourceValues(
                forKeys: [.isRegularFileKey, .fileSizeKey]
            ), values.isRegularFile == true
            else { return nil }
            return (url, Int64(values.fileSize ?? 0))
        }
        let projectorFiles = regularFiles.filter {
            $0.0.lastPathComponent.lowercased().contains("mmproj")
        }
        let primaryCandidates = regularFiles.filter {
            !$0.0.lastPathComponent.lowercased().contains("mmproj")
        }
        guard let primary = (primaryCandidates.isEmpty ? regularFiles : primaryCandidates)
            .max(by: { lhs, rhs in
                if lhs.1 == rhs.1 {
                    return lhs.0.lastPathComponent > rhs.0.lastPathComponent
                }
                return lhs.1 < rhs.1
            })?.0
        else { return .unknown }

        let stamps = regularFiles.sorted { $0.0.path < $1.0.path }.compactMap { ModelMetadataFileStamp.read($0.0) }
        let cacheable = stamps.count == regularFiles.count
        if cacheable, let cached = ggufMetadataCache.value(for: stamps) { return cached }
        let opened: OpenedRegularFile
        switch openRegularFile(primary, label: primary.lastPathComponent) {
        case .success(let value): opened = value
        case .failure: return .unknown
        }
        defer { try? opened.handle.close() }
        guard let selected = try? GGUFValidatedMetadata.read(descriptor: opened.handle.fileDescriptor) else { return .unknown }
        let validated: GGUFValidatedMetadata
        if (selected.splitCount ?? 1) > 1 {
            guard let split = try? GGUFValidatedFiles.open(primary: primary, candidates: files) else { return .unknown }
            validated = split.files[0].metadata
        } else {
            validated = selected
        }
        guard let context = try? validated.nativeContext() else { return .unknown }
        defer { gguf_free(context) }

        func stringValue(_ key: String) -> String? {
            let index = key.withCString { gguf_find_key(context, $0) }
            guard index >= 0,
                  gguf_get_kv_type(context, index) == GGUF_TYPE_STRING,
                  let value = gguf_get_val_str(context, index)
            else { return nil }
            return String(cString: value)
        }
        func unsigned32Value(_ key: String) -> UInt32? {
            let index = key.withCString { gguf_find_key(context, $0) }
            guard index >= 0,
                  gguf_get_kv_type(context, index) == GGUF_TYPE_UINT32
            else { return nil }
            return gguf_get_val_u32(context, index)
        }
        func numericValue(_ key: String) -> NSNumber? {
            let index = key.withCString { gguf_find_key(context, $0) }
            guard index >= 0 else { return nil }
            switch gguf_get_kv_type(context, index) {
            case GGUF_TYPE_FLOAT32: return NSNumber(value: ModelProfileLibrary.roundedGGUFFloat32(gguf_get_val_f32(context, index)))
            case GGUF_TYPE_FLOAT64: return NSNumber(value: gguf_get_val_f64(context, index))
            case GGUF_TYPE_INT32: return NSNumber(value: gguf_get_val_i32(context, index))
            case GGUF_TYPE_UINT32: return NSNumber(value: gguf_get_val_u32(context, index))
            case GGUF_TYPE_INT64: return NSNumber(value: gguf_get_val_i64(context, index))
            case GGUF_TYPE_UINT64: return NSNumber(value: gguf_get_val_u64(context, index))
            default: return nil
            }
        }

        let architecture = stringValue("general.architecture")
        let quantizationLabel = unsigned32Value("general.file_type")
            .flatMap(ggufQuantizationLabel)
        let contextWindow = architecture.flatMap {
            unsigned32Value("\($0).context_length")
        } ?? unsigned32Value("context_length")
        let template = stringValue("tokenizer.chat_template") ?? ""
        let declaresATEM = template.contains("<atem:function_calls>")
            && template.contains("<atem:invoke")
            && template.contains("<tool_output")
        let declaresReasoningStrength = template.contains("reasoning_strength")
        let declaresReasoningEffort = template.contains("reasoning_effort")
        let canDisableThinking = template.contains("enable_thinking")

        // Capability discovery needs only typed scalar flags. Never hand an
        // unchecked projector path to mtmd's independent native metadata parser.
        let projectorCapabilities = projectorFiles.compactMap { try? GGUFValidatedMetadata.read(at: $0.0) }
        let projectorSupportsVision = projectorCapabilities.contains( where: \.projectorVision)
        let projectorSupportsAudio = projectorCapabilities.contains( where: \.projectorAudio)
        let isMuseGlimmer = architecture == "muse-glimmer"
        let recommendations: ModelSamplingRecommendations?
        let declaredSampling = samplingRecommendations(in: [
            "temperature": numericValue("general.sampling.temp"),
            "top_p": numericValue("general.sampling.top_p"),
            "top_k": numericValue("general.sampling.top_k"),
        ].compactMapValues { $0 })
        if let declaredSampling {
            recommendations = declaredSampling
        } else if architecture == "muse-glimmer" || declaresATEM && declaresReasoningStrength {
            recommendations = ModelSamplingRecommendations(
                temperature: 1,
                topP: 0.95,
                topK: 64,
                minimumOutputTokens: 1_024
            )
        } else {
            recommendations = nil
        }

        var sampling = ModelProfile.Sampling()
        for field in SamplingField.allCases {
            let aliases = field == .temperature ? ["temperature", "temp"]
                : field == .repetition ? ["repetition_penalty", "repeat_penalty"] : [field.rawValue]
            for key in aliases {
                if let value = numericValue("general.sampling." + key)?.doubleValue, field.valid(value) {
                    field.set(value, in: &sampling); break
                }
            }
        }
        let result = GGUFMetadataInspection(
            architecture: architecture,
            quantizationLabel: quantizationLabel,
            contextWindow: contextWindow.flatMap(Int.init(exactly:)),
            // Inkling's template gives an image its own message block, which
            // the app's media marker (inside a text block) does not produce
            // yet (llama.cpp's `inkling_split_media`), so no vision for it.
            visionInput: projectorSupportsVision && !InklingToolProtocol.supports(template: template)
                ? .declared : .unavailable,
            videoInput: isMuseGlimmer && projectorSupportsVision
                ? .declared
                : .unavailable,
            audioInput: projectorSupportsAudio ? .declared : .unavailable,
            // A template that renders tools, calls and results gets the model's
            // own format through that template, not the app protocol.
            toolCalling: declaresATEM || GemmaToolProtocol.supports(template: template)
                || templateDeclaresTools(template)
                ? .declared : .unknown,
            thinkingControl: declaresReasoningStrength || declaresReasoningEffort
                ? (canDisableThinking ? .declared : .unavailable)
                : .unknown,
            reasoningEffortControl: declaresReasoningStrength || declaresReasoningEffort
                ? .declared
                : .unknown,
            // Read the levels the embedded template actually names. The
            // previous fixed lists asserted that every such model accepts
            // `xhigh`, which is a claim about a file nobody had read. When the
            // template enumerates nothing, `orderedReasoningStrengths` still
            // yields exactly those former lists, so this narrows the answer
            // only where there is real evidence to narrow it by.
            reasoningStrengths: declaresReasoningStrength || declaresReasoningEffort
                ? orderedReasoningStrengths(
                    reasoningStrengths(in: template),
                    canDisableThinking: canDisableThinking
                )
                : [],
            recommendedSampling: recommendations,
            sampling: sampling
        )
        if cacheable, stamps == regularFiles.sorted(by: { $0.0.path < $1.0.path }).compactMap({ ModelMetadataFileStamp.read($0.0) }) {
            ggufMetadataCache.insert(result, for: stamps)
        }
        return result
    }

    private static func ggufQuantizationLabel(_ fileType: UInt32) -> String? {
        switch fileType {
        case 0: "F32"
        case 1: "F16"
        case 2: "Q4_0"
        case 3: "Q4_1"
        case 7: "Q8_0"
        case 8: "Q5_0"
        case 9: "Q5_1"
        case 10: "Q2_K"
        case 11: "Q3_K_S"
        case 12: "Q3_K_M"
        case 13: "Q3_K_L"
        case 14: "Q4_K_S"
        case 15: "Q4_K_M"
        case 16: "Q5_K_S"
        case 17: "Q5_K_M"
        case 18: "Q6_K"
        case 19: "IQ2_XXS"
        case 20: "IQ2_XS"
        case 21: "Q2_K_S"
        case 22: "IQ3_XS"
        case 23: "IQ3_XXS"
        case 24: "IQ1_S"
        case 25: "IQ4_NL"
        case 26: "IQ3_S"
        case 27: "IQ3_M"
        case 28: "IQ2_S"
        case 29: "IQ2_M"
        case 30: "IQ4_XS"
        case 31: "IQ1_M"
        case 32: "BF16"
        case 36: "TQ1_0"
        case 37: "TQ2_0"
        case 38: "MXFP4_MOE"
        case 39: "NVFP4"
        case 40: "Q1_0"
        case 41: "Q2_0"
        default: nil
        }
    }

    private static func littleEndianUInt32(_ data: Data, offset: Int) -> UInt32 {
        var value: UInt32 = 0
        for index in 0..<MemoryLayout<UInt32>.size {
            value |= UInt32(data[offset + index]) << UInt32(index * 8)
        }
        return value
    }

    private static func littleEndianUInt64(_ data: Data, offset: Int) -> UInt64 {
        var value: UInt64 = 0
        for index in 0..<MemoryLayout<UInt64>.size {
            value |= UInt64(data[offset + index]) << UInt64(index * 8)
        }
        return value
    }

    private static func readMetadataFile(
        _ url: URL,
        label: String,
        maximumBytes: Int,
        didRead: ((RegularFileIdentity) -> Void)? = nil
    ) -> Result<Data, ModelIncompatibilityReason> {
        let opened: OpenedRegularFile
        switch openRegularFile(url, label: label) {
        case .failure(let reason):
            return .failure(reason)
        case .success(let openedFile):
            opened = openedFile
        }
        guard opened.size <= Int64(maximumBytes) else {
            try? opened.handle.close()
            return .failure(.oversizedMetadata(file: label, limit: maximumBytes))
        }

        do {
            let handle = opened.handle
            defer { try? handle.close() }
            let identity = try BoundedFileReader.identity(fileDescriptor: handle.fileDescriptor)
            let data = try readExactly(maximumBytes + 1, from: handle)
            guard data.count <= maximumBytes else {
                return .failure(.oversizedMetadata(file: label, limit: maximumBytes))
            }
            guard try BoundedFileReader.identity(fileDescriptor: handle.fileDescriptor) == identity else {
                return .failure(.packageIdentityChanged)
            }
            didRead?(identity)
            return .success(data)
        } catch {
            return .failure(.unreadableFile(label))
        }
    }

    /// `hf download` stores every snapshot file as a link into the repository's
    /// blobs directory, so refusing every link refused the standard cache layout.
    /// Only that exact shape is accepted: the file sits in `<repo>/snapshots/<revision>`
    /// under a `models--…` repository and resolves to a regular file in `<repo>/blobs`.
    /// Any other link still fails, including one that merely points near the cache.
    static func huggingFaceCacheBlob(for url: URL) -> URL? {
        let snapshot = url.deletingLastPathComponent()
        let snapshots = snapshot.deletingLastPathComponent()
        let repository = snapshots.deletingLastPathComponent()
        guard snapshots.lastPathComponent == "snapshots",
              repository.lastPathComponent.hasPrefix("models--")
        else { return nil }
        let blobs = repository.appendingPathComponent("blobs")
            .standardizedFileURL.resolvingSymlinksInPath()
        let resolved = url.resolvingSymlinksInPath().standardizedFileURL
        guard resolved.path != url.standardizedFileURL.path,
              resolved.deletingLastPathComponent().path == blobs.path,
              let values = try? resolved.resourceValues(forKeys: [.isRegularFileKey]),
              values.isRegularFile == true
        else { return nil }
        return resolved
    }

    /// Opens once without following the final path component, then validates the same fd.
    /// O_NONBLOCK prevents a malicious FIFO/device from blocking before fstat rejects it.
    private static func openRegularFile(
        _ url: URL,
        label: String
    ) -> Result<OpenedRegularFile, ModelIncompatibilityReason> {
        var descriptor = url.path.withCString { path in
            Darwin.open(path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK)
        }
        if descriptor < 0, errno == ELOOP, let blob = huggingFaceCacheBlob(for: url) {
            // The link was already confined to this repository's blobs directory;
            // the blob itself is opened without following anything further.
            descriptor = blob.path.withCString { path in
                Darwin.open(path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK)
            }
        }
        guard descriptor >= 0 else {
            if errno == ELOOP {
                return .failure(.unsafeSymbolicLink(label))
            }
            return .failure(.unreadableFile(label))
        }

        var information = stat()
        guard Darwin.fstat(descriptor, &information) == 0 else {
            Darwin.close(descriptor)
            return .failure(.unreadableFile(label))
        }
        guard (information.st_mode & S_IFMT) == S_IFREG else {
            Darwin.close(descriptor)
            return .failure(.notRegularFile(label))
        }
        guard information.st_size >= 0 else {
            Darwin.close(descriptor)
            return .failure(.unreadableFile(label))
        }

        return .success(OpenedRegularFile(
            handle: FileHandle(fileDescriptor: descriptor, closeOnDealloc: true),
            size: Int64(information.st_size)
        ))
    }

    private static func readExactly(
        _ count: Int,
        from handle: FileHandle
    ) throws -> Data {
        var result = Data()
        while result.count < count {
            try Task.checkCancellation()
            let remaining = count - result.count
            let chunkSize = min(remaining, 64 * 1024)
            guard let chunk = try handle.read(upToCount: chunkSize),
                  !chunk.isEmpty
            else { break }
            result.append(chunk)
        }
        return result
    }

    private static func immediateEntries(in directory: URL) throws -> [URL] {
        let errors = DirectoryEnumerationErrorBox()
        guard let enumerator = FileManager.default.enumerator(
            at: directory,
            includingPropertiesForKeys: [
                .isDirectoryKey,
                .isRegularFileKey,
                .isSymbolicLinkKey,
                .fileSizeKey,
            ],
            options: [
                .skipsPackageDescendants,
                .skipsSubdirectoryDescendants,
            ],
            errorHandler: { _, _ in
                errors.markFailed()
                return false
            }
        ) else {
            throw DirectoryReadError.unreadable
        }

        var entries: [URL] = []
        while let entry = enumerator.nextObject() as? URL {
            try Task.checkCancellation()
            guard entries.count < maximumDirectoryEntries else {
                throw DirectoryReadError.tooManyEntries
            }
            entries.append(entry)
        }
        guard !errors.hasFailed else { throw DirectoryReadError.unreadable }
        return entries.sorted { $0.lastPathComponent < $1.lastPathComponent }
    }

    private static let bonsaiMTPHeadPath = BonsaiNativeLoader.mtpHeadPath

    /// The native Bonsai loader reads only the base weights. Admit the unused
    /// sidecar by its manifest and bounded header, without reading the payload.
    static func inspectBonsaiMTPHead(at packageURL: URL, configuration: Data? = nil) throws -> MTPPackageCapability? {
        let policy = WorkspacePathPolicy(rootURL: packageURL)
        do {
            let manifest = try policy.readFile(at: "mtp/head-manifest.json", maximumBytes: 16_384)
            guard !manifest.isTruncated, jsonObjectHasUniqueKeys(manifest.data),
                  try JSONDecoder().decode(BonsaiMTPManifest.self, from: manifest.data).isValid else { return nil }
            let config = packageURL.appendingPathComponent("config.json")
            let data: Data
            if let configuration {
                data = configuration
            } else if case .success(let contents) = readMetadataFile(
                config, label: "config.json", maximumBytes: ModelConfigDecoder.maximumConfigBytes
            ), jsonObjectHasUniqueKeys(contents) {
                data = contents
            } else {
                return nil
            }
            guard let shapes = try JSONDecoder().decode(BonsaiMTPDimensions.self, from: data).expectedTensors else { return nil }
            return try policy.withReadOnlyFileDescriptor(at: bonsaiMTPHeadPath) { descriptor in
                let identity = try BoundedFileReader.identity(fileDescriptor: descriptor)
                let file = OpenedRegularFile(handle: FileHandle(fileDescriptor: descriptor, closeOnDealloc: false),
                                             size: identity.size)
                var reasons: [ModelIncompatibilityReason] = []
                var sizeBytes: Int64 = 0
                var metadataBytes = 0
                var detected = false
                validateSafetensors(packageURL.appendingPathComponent(bonsaiMTPHeadPath), label: bonsaiMTPHeadPath,
                                    borrowedFile: file, reasons: &reasons, sizeBytes: &sizeBytes,
                                    metadataBytes: &metadataBytes) { header in
                    let metadata = header.metadata
                    let stemPrefix = BonsaiNativeLoader.mtpHeadStemPrefix
                    let prefix = header.tensors.first?.name.hasPrefix(stemPrefix) == true ? stemPrefix : ""
                    detected = metadata?["namespace"] == "GGUF block 64 stems" && metadata?["format"] == "mlx"
                        && metadata?["bits"] == "4" && metadata?["group_size"] == "32"
                        && header.tensors.count == shapes.count
                        && header.tensors.allSatisfy { tensor in
                            guard tensor.name.hasPrefix(prefix),
                                  let expected = shapes[String(tensor.name.dropFirst(prefix.count))] else { return false }
                            return tensor.descriptor.dtype == expected.dtype && tensor.descriptor.shape == expected.shape
                        }
                }
                try Task.checkCancellation()
                guard reasons.isEmpty, detected,
                      try BoundedFileReader.identity(fileDescriptor: descriptor) == identity else { return nil }
                return .init(evidence: .declaredWithMatchingWeights, configuredLayers: 1,
                             matchedLayers: [0], tensorCount: 31, separateHead: true)
            }
        } catch {
            try Task.checkCancellation()
            return nil
        }
    }

    private struct BonsaiMTPDimensions: Decodable {
        let modelType: String
        let text: Text

        enum CodingKeys: String, CodingKey {
            case modelType = "model_type"
            case text = "text_config"
        }

        struct Text: Decodable {
            let hidden: UInt64
            let intermediate: UInt64
            let heads: UInt64
            let kvHeads: UInt64
            let headWidth: UInt64

            enum CodingKeys: String, CodingKey {
                case hidden = "hidden_size"
                case intermediate = "intermediate_size"
                case heads = "num_attention_heads"
                case kvHeads = "num_key_value_heads"
                case headWidth = "head_dim"
            }
        }

        var expectedTensors: [String: (dtype: String, shape: [UInt64])]? {
            let (hidden, intermediate, heads, kvHeads, width) =
                (text.hidden, text.intermediate, text.heads, text.kvHeads, text.headWidth)
            guard modelType == BonsaiNativeLoader.modelType,
                  [hidden, intermediate, heads, kvHeads, width].allSatisfy({ (1...1_048_576).contains($0) }),
                  heads.isMultiple(of: kvHeads) else { return nil }
            let attention = heads * width
            let keyValue = kvHeads * width
            var expected: [String: (dtype: String, shape: [UInt64])] = [:]
            for (stem, output, input) in [
                ("attn_q", 2 * attention, hidden), ("attn_k", keyValue, hidden), ("attn_v", keyValue, hidden),
                ("attn_output", hidden, attention), ("ffn_gate", intermediate, hidden), ("ffn_up", intermediate, hidden),
                ("ffn_down", hidden, intermediate), ("nextn.eh_proj", hidden, 2 * hidden),
            ] {
                guard input.isMultiple(of: 32) else { return nil }
                expected[stem + ".weight"] = ("U32", [output, input / 8])
                expected[stem + ".scales"] = ("F16", [output, input / 32])
                expected[stem + ".biases"] = ("F16", [output, input / 32])
            }
            for (stem, size) in [
                ("attn_norm", hidden), ("attn_q_norm", width), ("attn_k_norm", width), ("post_attention_norm", hidden),
                ("nextn.enorm", hidden), ("nextn.hnorm", hidden), ("nextn.shared_head_norm", hidden),
            ] {
                expected[stem + ".weight"] = ("F32", [size])
            }
            return expected
        }
    }

    private struct BonsaiMTPManifest: Decodable {
        let sourceRevision: String
        let sourceFile: String
        let sourceTensors: Int
        let outputTensors: Int
        let sha256: String
        let headOutputWeights: String

        enum CodingKeys: String, CodingKey {
            case sourceRevision = "source_revision"
            case sourceFile = "source_file"
            case sourceTensors = "source_tensors"
            case outputTensors = "output_tensors"
            case sha256
            case headOutputWeights = "head_output_weights"
        }

        var isValid: Bool {
            !sourceRevision.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                && sourceFile == "Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf"
                && sourceTensors == 15 && outputTensors == 31
                && StableDigest.isSHA256Digest(sha256)
                && headOutputWeights == "shared target lm_head required"
        }
    }

    private static func auditPackageTree(
        at packageURL: URL,
        completedParts: Set<URL> = [],
        acceptsBonsaiMTPHead: Bool = false
    ) throws -> [ModelIncompatibilityReason] {
        let errors = DirectoryEnumerationErrorBox()
        guard let enumerator = FileManager.default.enumerator(
            at: packageURL,
            includingPropertiesForKeys: [
                .isDirectoryKey,
                .isRegularFileKey,
                .isSymbolicLinkKey,
            ],
            options: [],
            errorHandler: { _, _ in
                errors.markFailed()
                return false
            }
        ) else {
            return [.unreadableDirectory]
        }

        var entryCount = 0
        var reasons: [ModelIncompatibilityReason] = []
        while let entry = enumerator.nextObject() as? URL {
            try Task.checkCancellation()
            if reasons.contains(.tooManyDiagnostics(limit: maximumDiagnostics)) {
                break
            }
            entryCount += 1
            guard entryCount <= maximumPackageEntries else {
                append(
                    .tooManyPackageEntries(limit: maximumPackageEntries),
                    to: &reasons
                )
                break
            }

            let depth = enumerator.level
            let relativeComponents = entry.pathComponents.suffix(depth)
            let relativePath = relativeComponents.joined(separator: "/")
            let values: URLResourceValues
            do {
                values = try entry.resourceValues(forKeys: [
                    .isDirectoryKey,
                    .isRegularFileKey,
                    .isSymbolicLinkKey,
                ])
            } catch {
                append(.unreadableFile(relativePath), to: &reasons)
                enumerator.skipDescendants()
                continue
            }

            let isLink = values.isSymbolicLink == true
            let isCacheBlob = isLink && depth == 1 && huggingFaceCacheBlob(for: entry) != nil
            if isLink, !isCacheBlob {
                append(.unsafeSymbolicLink(relativePath), to: &reasons)
                enumerator.skipDescendants()
                continue
            }
            if depth > maximumPackageDepth {
                append(.packageTreeTooDeep(limit: maximumPackageDepth), to: &reasons)
                if values.isDirectory == true {
                    enumerator.skipDescendants()
                }
                continue
            }
            // An accepted cache link was already resolved to a regular blob.
            guard isCacheBlob || values.isDirectory == true || values.isRegularFile == true else {
                append(.notRegularFile(relativePath), to: &reasons)
                enumerator.skipDescendants()
                continue
            }
            if values.isDirectory != true, entry.pathExtension.lowercased() == "part", !completedParts.contains(entry) {
                append(.incompleteDownload, to: &reasons)
            }
            if depth > 1,
               entry.pathExtension == "safetensors",
               !(acceptsBonsaiMTPHead && relativePath == bonsaiMTPHeadPath && values.isRegularFile == true) {
                append(.nestedWeight(relativePath), to: &reasons)
            }
        }
        if errors.hasFailed {
            append(.unreadableDirectory, to: &reasons)
        }
        return reasons
    }

    private static func isSafeShardName(_ name: String) -> Bool {
        guard !name.isEmpty,
              name.utf8.count <= 255,
              name.hasSuffix(".safetensors") || name.hasSuffix(".safetensors.part"),
              !name.contains("/"),
              !name.contains("\\"),
              name != ".",
              name != "..",
              !name.unicodeScalars.contains(where: {
                  CharacterSet.controlCharacters.contains($0)
              })
        else { return false }
        return URL(fileURLWithPath: name).lastPathComponent == name
    }

    private static func tensorByteCount(
        _ tensor: TensorDescriptor,
        bitsPerElement: UInt64
    ) -> UInt64? {
        var elementCount: UInt64 = 1
        for dimension in tensor.shape {
            guard dimension <= UInt64(Int32.max) else { return nil }
            let (next, overflow) = elementCount.multipliedReportingOverflow(by: dimension)
            guard !overflow else { return nil }
            elementCount = next
        }
        let (bitCount, overflow) = elementCount.multipliedReportingOverflow(
            by: bitsPerElement
        )
        guard !overflow, bitCount.isMultiple(of: 8) else { return nil }
        return bitCount / 8
    }

    /// Mirrors the dtype cases accepted by the pinned MLX Safetensors loader.
    private static func runtimeBitsPerElement(for dtype: String) -> UInt64? {
        switch dtype {
        case "BOOL", "U8", "I8", "F8_E4M3":
            return 8
        case "U16", "I16", "F16", "BF16":
            return 16
        case "U32", "I32", "F32":
            return 32
        case "U64", "I64", "C64":
            return 64
        default:
            return nil
        }
    }

    private static func jsonObjectHasUniqueKeys(_ data: Data) -> Bool {
        guard let object = try? JSONSerialization.jsonObject(with: data) else {
            return false
        }
        return syntacticJSONKeyCount(data) == uniqueJSONKeyCount(object)
    }

    private static func syntacticJSONKeyCount(_ data: Data) -> Int {
        let bytes = Array(data)
        var index = 0
        var keyCount = 0
        while index < bytes.count {
            guard bytes[index] == 0x22 else {
                index += 1
                continue
            }

            index += 1
            while index < bytes.count {
                if bytes[index] == 0x5C {
                    index += 2
                    continue
                }
                if bytes[index] == 0x22 { break }
                index += 1
            }
            guard index < bytes.count else { return keyCount }
            index += 1
            var lookahead = index
            while lookahead < bytes.count,
                  [0x09, 0x0A, 0x0D, 0x20].contains(bytes[lookahead]) {
                lookahead += 1
            }
            if lookahead < bytes.count, bytes[lookahead] == 0x3A {
                keyCount += 1
            }
        }
        return keyCount
    }

    private static func uniqueJSONKeyCount(_ object: Any) -> Int {
        if let dictionary = object as? [String: Any] {
            return dictionary.count + dictionary.values.reduce(0) {
                $0 + uniqueJSONKeyCount($1)
            }
        }
        if let array = object as? [Any] {
            return array.reduce(0) { $0 + uniqueJSONKeyCount($1) }
        }
        return 0
    }

    private static func inspectRuntimeMetadata(
        entriesByName: [String: URL],
        kind: ModelKind,
        architecture: String?,
        declaresVideoToken: Bool,
        reasons: inout [ModelIncompatibilityReason]
    ) -> RuntimeMetadataInspection {
        for requiredName in ["tokenizer.json", "tokenizer_config.json"] {
            if entriesByName[requiredName] == nil {
                append(.missingRuntimeMetadata(requiredName), to: &reasons)
            }
        }

        let processorName: String?
        switch kind {
        case .llm:
            processorName = nil
        case .vlm:
            if entriesByName["preprocessor_config.json"] != nil {
                processorName = "preprocessor_config.json"
            } else if entriesByName["processor_config.json"] != nil {
                processorName = "processor_config.json"
            } else {
                processorName = nil
                append(
                    .missingRuntimeMetadata(
                        "preprocessor_config.json or processor_config.json"
                    ),
                    to: &reasons
                )
            }
        }

        var specifications: [RuntimeMetadataSpecification] = [
            .init("tokenizer.json", maximumRuntimeJSONBytes, .json),
            .init("tokenizer_config.json", maximumRuntimeConfigurationBytes, .json),
            .init("generation_config.json", maximumRuntimeConfigurationBytes, .json),
        ]
        if let processorName {
            specifications.append(
                .init(processorName, maximumRuntimeConfigurationBytes, .json)
            )
        }
        if entriesByName["chat_template.jinja"] != nil {
            specifications.append(
                .init("chat_template.jinja", maximumOptionalTemplateBytes, .text)
            )
        } else if entriesByName["chat_template.json"] != nil {
            specifications.append(
                .init("chat_template.json", maximumRuntimeConfigurationBytes, .json)
            )
        }

        var aggregateBytes = 0
        var tokenizerTemplateOpensThinking: Bool?
        var externalTemplateOpensThinking: Bool?
        var templateDeclaresTools = false
        var templateDeclaresLiteralToolProtocol = false
        var templateDeclaresFunctionXMLToolCalls = false
        var templateDeclaresThinkingControl = false
        var templateDeclaresReasoningEffort = false
        var templateDeclaresThinkingHistory = false
        var detectedReasoningStrengths = Set<ReasoningStrength>()
        var tokenizerDeclaresToolProtocol = false
        var detectedSampling: ModelSamplingRecommendations?
        var detectedVideoInput: ModelCapabilityState = .unknown
        var tokenizerData: [String: Any]?
        var tokenizerConfiguration: [String: Any]?
        for specification in specifications {
            guard let url = entriesByName[specification.name] else { continue }
            if Task.isCancelled { break }

            let data: Data
            switch readMetadataFile(
                url,
                label: specification.name,
                maximumBytes: specification.maximumBytes
            ) {
            case .success(let contents):
                data = contents
            case .failure(let reason):
                append(reason, to: &reasons)
                continue
            }

            let (newAggregate, overflow) = aggregateBytes.addingReportingOverflow(data.count)
            guard !overflow,
                  newAggregate <= maximumAggregateRuntimeMetadataBytes
            else {
                append(
                    .runtimeMetadataBudgetExceeded(
                        limit: maximumAggregateRuntimeMetadataBytes
                    ),
                    to: &reasons
                )
                break
            }
            aggregateBytes = newAggregate

            switch specification.kind {
            case .json:
                guard !data.isEmpty,
                      // Tokenizer vocabularies intentionally use canonically
                      // equivalent Unicode strings as distinct tokens. macOS
                      // JSONSerialization normalizes dictionary keys and can
                      // make a valid Gemma tokenizer look like it contains
                      // duplicate JSON keys. The runtime tokenizer remains the
                      // authority for this one large vocabulary document.
                      (specification.name == "tokenizer.json"
                          || jsonObjectHasUniqueKeys(data)),
                      let object = try? JSONSerialization.jsonObject(with: data),
                      let dictionary = object as? [String: Any]
                else {
                    append(.malformedRuntimeMetadata(specification.name), to: &reasons)
                    continue
                }
                if specification.name == "tokenizer.json",
                   dictionary["model"] as? [String: Any] == nil {
                    append(.malformedRuntimeMetadata(specification.name), to: &reasons)
                    continue
                }
                if specification.name == "tokenizer.json" {
                    tokenizerData = dictionary
                } else if specification.name == "tokenizer_config.json" {
                    tokenizerConfiguration = dictionary
                    tokenizerDeclaresToolProtocol =
                        dictionary["tool_calls"] != nil
                        || ((dictionary["stc_token"] as? String)?.contains("tool_call") == true
                            && (dictionary["str_token"] as? String)?.contains("tool_response") == true)
                } else if specification.name == "generation_config.json" {
                    detectedSampling = samplingRecommendations(in: dictionary)
                }
                if ["processor_config.json", "preprocessor_config.json"].contains(
                    specification.name
                ) {
                    let processorClass: String
                    if dictionary["processor_class"] == nil,
                       let implied = ModelProcessorConfigurationAdapter.impliedProcessorClass(
                           architecture: architecture
                       ) {
                        processorClass = implied
                    } else {
                        guard let declared = dictionary["processor_class"] as? String else {
                            append(.malformedRuntimeMetadata(specification.name), to: &reasons)
                            continue
                        }
                        let trimmedClass = declared.trimmingCharacters(
                            in: .whitespacesAndNewlines
                        )
                        guard !trimmedClass.isEmpty, declared == trimmedClass
                        else {
                            append(.malformedRuntimeMetadata(specification.name), to: &reasons)
                            continue
                        }
                        processorClass = declared
                    }
                    let effectiveClass: String
                    switch architecture {
                    case "mistral3": effectiveClass = "Mistral3Processor"
                    case "gemma4_unified": effectiveClass = "Gemma4UnifiedProcessor"
                    default: effectiveClass = processorClass
                    }
                    if !supportedProcessorClasses.contains(effectiveClass) {
                        append(.unsupportedProcessorClass(effectiveClass), to: &reasons)
                        continue
                    }
                    guard decodesProcessorConfiguration(
                        effectiveClass,
                        dictionary: dictionary,
                        from: ModelProcessorConfigurationAdapter.runtimeData(
                            processorClass: effectiveClass,
                            dictionary: dictionary,
                            originalData: data
                        )
                    ) else {
                        append(.malformedRuntimeMetadata(specification.name), to: &reasons)
                        continue
                    }
                    if videoCapableProcessorClasses.contains(effectiveClass),
                       !imageOnlyArchitectures.contains(architecture ?? "") {
                        // Qwen processors require the matching model token,
                        // while SmolVLM's validated processor configuration
                        // carries its own explicit video sampling contract.
                        detectedVideoInput = (declaresVideoToken
                            || effectiveClass == "SmolVLMProcessor")
                            ? .declared
                            : .unknown
                    } else {
                        detectedVideoInput = .unavailable
                    }
                }
                if specification.name == "tokenizer_config.json",
                   let template = dictionary["chat_template"] {
                    tokenizerTemplateOpensThinking = containsThinkingMarker(in: template)
                    if let text = template as? String {
                        templateDeclaresTools = templateDeclaresTools
                            || Self.templateDeclaresTools(text)
                        templateDeclaresLiteralToolProtocol =
                            templateDeclaresLiteralToolProtocol
                            || Self.templateDeclaresLiteralToolProtocol(text)
                        templateDeclaresFunctionXMLToolCalls = templateDeclaresFunctionXMLToolCalls
                            || Self.templateDeclaresFunctionXMLToolCalls(text)
                        templateDeclaresThinkingControl =
                            templateDeclaresThinkingControl
                            || text.contains("enable_thinking")
                        templateDeclaresReasoningEffort =
                            templateDeclaresReasoningEffort
                            || text.contains("reasoning_effort")
                        templateDeclaresThinkingHistory =
                            templateDeclaresThinkingHistory
                            || text.contains("preserve_thinking")
                        detectedReasoningStrengths.formUnion(
                            reasoningStrengths(in: text)
                        )
                    }
                } else if specification.name == "chat_template.json" {
                    guard let template = dictionary["chat_template"] as? String else {
                        append(.malformedRuntimeMetadata(specification.name), to: &reasons)
                        continue
                    }
                    externalTemplateOpensThinking = containsThinkingMarker(in: template)
                    templateDeclaresTools = templateDeclaresTools
                        || Self.templateDeclaresTools(template)
                    templateDeclaresLiteralToolProtocol =
                        templateDeclaresLiteralToolProtocol
                        || Self.templateDeclaresLiteralToolProtocol(template)
                    templateDeclaresFunctionXMLToolCalls = templateDeclaresFunctionXMLToolCalls
                        || Self.templateDeclaresFunctionXMLToolCalls(template)
                    templateDeclaresThinkingControl =
                        templateDeclaresThinkingControl
                        || template.contains("enable_thinking")
                    templateDeclaresReasoningEffort =
                        templateDeclaresReasoningEffort
                        || template.contains("reasoning_effort")
                    templateDeclaresThinkingHistory =
                        templateDeclaresThinkingHistory
                        || template.contains("preserve_thinking")
                    detectedReasoningStrengths.formUnion(
                        reasoningStrengths(in: template)
                    )
                }
            case .text:
                guard let contents = String(data: data, encoding: .utf8) else {
                    append(.malformedRuntimeMetadata(specification.name), to: &reasons)
                    continue
                }
                if specification.name == "chat_template.jinja" {
                    externalTemplateOpensThinking = contents.contains("<think>")
                    templateDeclaresTools = templateDeclaresTools
                        || Self.templateDeclaresTools(contents)
                    templateDeclaresLiteralToolProtocol =
                        templateDeclaresLiteralToolProtocol
                        || Self.templateDeclaresLiteralToolProtocol(contents)
                    templateDeclaresFunctionXMLToolCalls = templateDeclaresFunctionXMLToolCalls
                        || Self.templateDeclaresFunctionXMLToolCalls(contents)
                    templateDeclaresThinkingControl =
                        templateDeclaresThinkingControl
                        || contents.contains("enable_thinking")
                    templateDeclaresReasoningEffort =
                        templateDeclaresReasoningEffort
                        || contents.contains("reasoning_effort")
                    templateDeclaresThinkingHistory =
                        templateDeclaresThinkingHistory
                        || contents.contains("preserve_thinking")
                    detectedReasoningStrengths.formUnion(
                        reasoningStrengths(in: contents)
                    )
                }
            }
        }
        if let tokenizerData, let tokenizerConfiguration,
           let reason = validateTokenizerMetadata(
               tokenizerData: tokenizerData,
               tokenizerConfiguration: tokenizerConfiguration
           ) {
            append(reason, to: &reasons)
        }
        return RuntimeMetadataInspection(
            preOpensThinking: externalTemplateOpensThinking
                ?? tokenizerTemplateOpensThinking
                ?? false,
            videoInput: detectedVideoInput,
            toolCalling: templateDeclaresTools
                && (tokenizerDeclaresToolProtocol
                    || templateDeclaresLiteralToolProtocol)
                ? .declared
                : .unknown,
            thinkingControl: templateDeclaresThinkingControl ? .declared : .unknown,
            reasoningEffortControl: templateDeclaresReasoningEffort
                ? .declared
                : .unknown,
            reasoningStrengths: templateDeclaresReasoningEffort
                ? orderedReasoningStrengths(
                    detectedReasoningStrengths,
                    canDisableThinking: templateDeclaresThinkingControl
                )
                : [],
            // A declared preserve_thinking switch is enabled on Agent render paths;
            // plain Chat still follows the template’s default retention policy.
            thinkingHistory: templateDeclaresThinkingHistory ? .declared : .unknown,
            recommendedSampling: detectedSampling,
            functionXMLToolCalls: templateDeclaresFunctionXMLToolCalls
        )
    }

    /// Reads the literal contract shipped with the model instead of guessing
    /// from its family name. This keeps Qwen's low/medium/xhigh set distinct
    /// from templates that genuinely accept a separate high value.
    static func reasoningStrengths(
        in template: String
    ) -> Set<ReasoningStrength> {
        // Two spellings are in the wild for the same idea: `reasoning_effort`
        // in Qwen-style Jinja templates and `reasoning_strength` in the
        // Onyx/Muse GGUF templates.
        guard template.contains("reasoning_effort")
                || template.contains("reasoning_strength")
        else { return [] }
        return Set(ReasoningStrength.allCases.filter { strength in
            let raw = strength.rawValue
            return template.contains("'\(raw)'")
                || template.contains("\"\(raw)\"")
        })
    }

    #if DEBUG
    /// Test seam for the enumeration-versus-default rule. The detector itself
    /// is exercised through real packages; this covers the decision in
    /// isolation, including the shapes no installed model happens to have.
    static func _orderedReasoningStrengthsForTesting(
        _ detected: Set<ReasoningStrength>,
        canDisableThinking: Bool
    ) -> [ReasoningStrength] {
        orderedReasoningStrengths(detected, canDisableThinking: canDisableThinking)
    }
    #endif

    private static func orderedReasoningStrengths(
        _ detected: Set<ReasoningStrength>,
        canDisableThinking: Bool
    ) -> [ReasoningStrength] {
        var levels = ReasoningStrength.allCases.filter(detected.contains)
        // A template may forward the value without enumerating its choices. One
        // literal is not an enumeration — it is almost always the default in a
        // pass-through expression, as in Muse's
        // `reasoning_strength if ... else 'high'`, which accepts any string and
        // simply interpolates it. Treating that single literal as the whole
        // vocabulary would hide every other level from the user. Require at
        // least two distinct values before believing the template is declaring
        // a set; otherwise keep every representable level.
        if levels.count < 2 {
            levels = [.low, .medium, .high, .xhigh]
        }
        if canDisableThinking, !levels.contains(.none) {
            levels.insert(.none, at: 0)
        }
        return levels
    }

    private static func samplingRecommendations(
        in dictionary: [String: Any]
    ) -> ModelSamplingRecommendations? {
        func finiteDouble(_ key: String, range: ClosedRange<Double>) -> Double? {
            guard let number = dictionary[key] as? NSNumber,
                  CFGetTypeID(number) != CFBooleanGetTypeID()
            else { return nil }
            let value = number.doubleValue
            return value.isFinite && range.contains(value) ? value : nil
        }
        func boundedInteger(_ key: String) -> Int? {
            guard let number = dictionary[key] as? NSNumber,
                  CFGetTypeID(number) != CFBooleanGetTypeID()
            else { return nil }
            let value = number.doubleValue
            guard value.isFinite, (0...1_000_000).contains(value),
                  value.rounded(.towardZero) == value else { return nil }
            return Int(value)
        }

        let temperature = finiteDouble("temperature", range: 0...2)
        let topP = finiteDouble("top_p", range: 0...1)
        let topK = boundedInteger("top_k")
        let presencePenalty = finiteDouble("presence_penalty", range: -2...2)
        guard temperature != nil || topP != nil || topK != nil || presencePenalty != nil else { return nil }
        return ModelSamplingRecommendations(
            temperature: temperature,
            topP: topP,
            topK: topK,
            presencePenalty: presencePenalty
        )
    }

    private static func templateDeclaresTools(_ template: String) -> Bool {
        let hasDefinitions = template.contains("tools")
            || template.contains("tool_data")
        let hasCalls = template.contains("tool_calls")
            || template.contains("tool_call")
        let hasResponses = template.contains("tool_response")
            || template.contains("role'] == 'tool")
            || template.contains("role\"] == \"tool")
            || template.contains("<|im_start|>tool")
        return (hasDefinitions && hasCalls && hasResponses) || HarmonyToolProtocol.supports(template: template)
            || InklingToolProtocol.supports(template: template)
    }

    /// Some Qwen-family templates express tool calls entirely with literal
    /// XML-like delimiters and therefore need no dedicated tokenizer fields.
    /// Require both directions plus a function envelope so a prose mention of
    /// "tool_call" cannot accidentally enable Agent mode. Qwen4 returns results
    /// in a `tool` turn instead of `<tool_response>`.
    private static func templateDeclaresLiteralToolProtocol(
        _ template: String
    ) -> Bool {
        HarmonyToolProtocol.supports(template: template) || (template.contains("<tool_call>")
            && template.contains("<tool_response>")
            && (template.contains("<function=")
                || template.contains("tool_call.function")))
            || (template.contains("<tool_call>") && template.contains("<|im_start|>tool")
                && template.contains("<function=") && template.contains("<parameter="))
            || templateDeclaresFunctionXMLToolCalls(template)
    }

    /// MiniCPM 5 declares `<function name="…"><param name="…">value</param></function>`
    /// calls. The pinned MLX runtime has no parser for this dialect, so the app
    /// extracts complete calls itself (`FunctionXMLToolCallPolicy`).
    private static func templateDeclaresFunctionXMLToolCalls(_ template: String) -> Bool {
        template.contains("<function name=\"") && template.contains("<param name=\"")
            && template.contains("tool_calls") && template.contains("tool_response")
    }

    private static func validateTokenizerMetadata(
        tokenizerData: [String: Any],
        tokenizerConfiguration: [String: Any]
    ) -> ModelIncompatibilityReason? {
        guard let rawClass = tokenizerConfiguration["tokenizer_class"] as? String else {
            return .malformedRuntimeMetadata("tokenizer_config.json")
        }
        let tokenizerClass = rawClass.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !tokenizerClass.isEmpty, rawClass == tokenizerClass else {
            return .malformedRuntimeMetadata("tokenizer_config.json")
        }
        let normalizedClass = tokenizerClass.replacingOccurrences(of: "Fast", with: "")
        guard supportedTokenizerClasses.contains(normalizedClass) else {
            return .unsupportedTokenizerClass(tokenizerClass)
        }
        guard let model = tokenizerData["model"] as? [String: Any],
              let modelType = model["type"] as? String,
              !modelType.isEmpty
        else {
            return .malformedRuntimeMetadata("tokenizer.json")
        }

        var combinedVocabulary: [String: Int] = [:]
        if unigramTokenizerClasses.contains(normalizedClass) {
            guard modelType == "Unigram",
                  let vocabulary = model["vocab"] as? [Any],
                  !vocabulary.isEmpty,
                  vocabulary.count <= maximumTokenizerVocabularyEntries,
                  let unknownID = integerValue(model["unk_id"] ?? model["unkId"]),
                  unknownID >= 0,
                  unknownID < vocabulary.count
            else {
                return .malformedRuntimeMetadata("tokenizer.json")
            }
            combinedVocabulary.reserveCapacity(vocabulary.count)
            for (identifier, entry) in vocabulary.enumerated() {
                guard isValidUnigramVocabularyEntry(entry),
                      let pair = entry as? [Any],
                      let token = pair.first as? String,
                      tokenizerTokenIsBounded(token),
                      combinedVocabulary[token] == nil
                else {
                    return .malformedRuntimeMetadata("tokenizer.json")
                }
                combinedVocabulary[token] = identifier
            }
        } else {
            guard let vocabulary = model["vocab"] as? [String: Any],
                  !vocabulary.isEmpty,
                  vocabulary.count <= maximumTokenizerVocabularyEntries
            else {
                return .malformedRuntimeMetadata("tokenizer.json")
            }
            combinedVocabulary.reserveCapacity(vocabulary.count)
            for (token, rawIdentifier) in vocabulary {
                guard tokenizerTokenIsBounded(token),
                      let identifier = integerValue(rawIdentifier),
                      identifier >= 0
                else {
                    return .malformedRuntimeMetadata("tokenizer.json")
                }
                combinedVocabulary[token] = identifier
            }
        }

        guard let addedTokens = addedTokenVocabulary(from: tokenizerData) else {
            return .malformedRuntimeMetadata("tokenizer.json")
        }
        for (token, identifier) in addedTokens {
            combinedVocabulary[token] = identifier
        }
        guard combinedVocabulary.count
                <= maximumTokenizerVocabularyEntries + maximumAddedTokens
        else {
            return .malformedRuntimeMetadata("tokenizer.json")
        }

        guard tokenizerConfigurationSpecialTokensAreSafe(
            tokenizerConfiguration,
            vocabulary: combinedVocabulary
        ) else {
            return .malformedRuntimeMetadata("tokenizer_config.json")
        }
        guard tokenizerComponentsAreSafe(
            tokenizerData,
            vocabulary: combinedVocabulary
        ) else {
            return .malformedRuntimeMetadata("tokenizer.json")
        }
        if unigramTokenizerClasses.contains(normalizedClass) {
            return nil
        }
        if wordPieceTokenizerClasses.contains(normalizedClass) {
            guard modelType == "WordPiece",
                  combinedVocabulary["[UNK]"] != nil
            else {
                return .malformedRuntimeMetadata("tokenizer.json")
            }
            return nil
        }

        guard modelType == "BPE",
              let merges = model["merges"] as? [Any],
              merges.count <= maximumTokenizerMerges
        else {
            return .malformedRuntimeMetadata("tokenizer.json")
        }
        for merge in merges {
            guard let pair = bpeMergePair(merge),
                  tokenizerTokenIsBounded(pair.left),
                  tokenizerTokenIsBounded(pair.right),
                  bpeMergeResultIsKnown(
                      pair,
                      vocabulary: combinedVocabulary
                  )
            else {
                return .malformedRuntimeMetadata("tokenizer.json")
            }
        }
        return nil
    }

    private static func bpeMergeResultIsKnown(
        _ pair: (left: String, right: String),
        vocabulary: [String: Int]
    ) -> Bool {
        if vocabulary[pair.left + pair.right] != nil { return true }
        // JSONSerialization strips U+FEFF from object keys but preserves it in
        // array strings. Gemma 4 uses that character in both its vocabulary
        // and BPE merge list, so an exact dictionary lookup is impossible
        // after Foundation has normalized the otherwise valid metadata.
        return pair.left.unicodeScalars.contains { $0.value == 0xFEFF }
            || pair.right.unicodeScalars.contains { $0.value == 0xFEFF }
    }

    private static func bpeMergePair(_ value: Any) -> (left: String, right: String)? {
        if let pair = value as? [Any] {
            guard pair.count == 2,
                  let left = pair[0] as? String,
                  let right = pair[1] as? String
            else { return nil }
            return (left, right)
        }
        if let legacy = value as? String {
            let parts = legacy.unicodeScalars.split(
                separator: " ",
                omittingEmptySubsequences: false
            ).map { String($0) }
            guard parts.count == 2 else { return nil }
            return (parts[0], parts[1])
        }
        return nil
    }

    private static func addedTokenVocabulary(
        from tokenizerData: [String: Any]
    ) -> [String: Int]? {
        let snakeCase = tokenizerData["added_tokens"]
        let camelCase = tokenizerData["addedTokens"]
        guard snakeCase == nil || camelCase == nil else { return nil }
        guard let value = snakeCase ?? camelCase else { return [:] }
        if value is NSNull { return [:] }
        guard let entries = value as? [Any],
              entries.count <= maximumAddedTokens
        else { return nil }

        var result: [String: Int] = [:]
        result.reserveCapacity(entries.count)
        for entry in entries {
            guard let dictionary = entry as? [String: Any],
                  let token = dictionary["content"] as? String,
                  tokenizerTokenIsBounded(token),
                  let identifier = integerValue(dictionary["id"]),
                  identifier >= 0
            else { return nil }
            result[token] = identifier
        }
        return result
    }

    private static func tokenizerConfigurationSpecialTokensAreSafe(
        _ configuration: [String: Any],
        vocabulary: [String: Int]
    ) -> Bool {
        for (key, value) in configuration where key.hasSuffix("_token") {
            if value is NSNull { continue }
            if key.hasPrefix("add_"),
               let boolean = value as? NSNumber,
               isJSONBoolean(boolean)
            {
                continue
            }
            guard let token = configuredSpecialTokenString(value),
                  vocabulary[token] != nil
            else { return false }
        }

        if let value = configuration["additional_special_tokens"], !(value is NSNull) {
            guard let tokens = value as? [Any],
                  tokens.count <= maximumAddedTokens,
                  tokens.allSatisfy({ rawToken in
                      guard let token = configuredSpecialTokenString(rawToken) else {
                          return false
                      }
                      return vocabulary[token] != nil
                  })
            else { return false }
        }

        if let value = configuration["added_tokens_decoder"], !(value is NSNull) {
            guard let entries = value as? [String: Any],
                  entries.count <= maximumAddedTokens
            else { return false }
            // The runtime tokenizer reads added tokens from tokenizer.json only.
            // A config entry that tokenizer.json lacks entirely (e.g. audio/TTS
            // tokens in the Qwen3.6-35B-A3B oQ4e package) is inert; a token
            // with another ID, or an ID owned by another token, still rejects.
            var usedIdentifiers: Set<Int>?
            for (rawIdentifier, rawToken) in entries {
                guard let identifier = Int(rawIdentifier),
                      identifier >= 0,
                      let token = configuredSpecialTokenString(rawToken)
                else { return false }
                if let known = vocabulary[token] {
                    guard known == identifier else { return false }
                    continue
                }
                if usedIdentifiers == nil { usedIdentifiers = Set(vocabulary.values) }
                guard usedIdentifiers?.contains(identifier) == false else { return false }
            }
        }
        return true
    }

    private static func configuredSpecialTokenString(_ value: Any) -> String? {
        let token: String?
        if let string = value as? String {
            token = string
        } else if let dictionary = value as? [String: Any] {
            token = dictionary["content"] as? String
        } else {
            token = nil
        }
        guard let token, tokenizerTokenIsBounded(token) else { return nil }
        return token
    }

    private static func tokenizerTokenIsBounded(_ token: String) -> Bool {
        // Foundation normalizes U+FEFF JSON object keys to an empty Swift
        // String. Gemma 4 legitimately assigns that tokenizer token an ID;
        // rejecting the normalized representation makes a valid package look
        // corrupt before swift-transformers can parse the original bytes.
        token.utf8.count <= maximumTokenizerTokenBytes
    }

    private static func isValidUnigramVocabularyEntry(_ value: Any) -> Bool {
        guard let pair = value as? [Any],
              pair.count >= 2,
              pair.first is String,
              let score = pair.last
        else { return false }
        guard let number = score as? NSNumber else { return false }
        return !isJSONBoolean(number)
    }

    private static func integerValue(_ value: Any?) -> Int? {
        guard let number = value as? NSNumber,
              !isJSONBoolean(number)
        else { return nil }
        return Int(number.stringValue)
    }

    private static func isJSONBoolean(_ number: NSNumber) -> Bool {
        CFGetTypeID(number) == CFBooleanGetTypeID()
    }

    private static func decodesProcessorConfiguration(
        _ processorClass: String,
        dictionary: [String: Any],
        from data: Data
    ) -> Bool {
        let decoder = JSONDecoder()
        switch processorClass {
        case "PaliGemmaProcessor":
            guard let configuration = try? decoder.decode(
                PaliGemmaProcessorConfiguration.self,
                from: data
            ) else { return false }
            return imageNormalizationIsSafe(
                mean: configuration.imageMean,
                standardDeviation: configuration.imageStd
            )
                && boundedImageDimension(configuration.size.width)
                && boundedImageDimension(configuration.size.height)
                && boundedPositive(configuration.imageSequenceLength)
        case "Qwen2VLProcessor":
            guard let configuration = try? decoder.decode(
                Qwen2VLProcessorConfiguration.self,
                from: data
            ) else { return false }
            return qwenProcessorValuesAreSafe(
                mean: configuration.imageMean,
                standardDeviation: configuration.imageStd,
                minimumPixels: configuration.minPixels,
                maximumPixels: configuration.maxPixels,
                mergeSize: configuration.mergeSize,
                patchSize: configuration.patchSize,
                temporalPatchSize: configuration.temporalPatchSize
            )
        case "Qwen2_5_VLProcessor":
            guard let configuration = try? decoder.decode(
                Qwen25VLProcessorConfiguration.self,
                from: data
            ) else { return false }
            return qwenProcessorValuesAreSafe(
                mean: configuration.imageMean,
                standardDeviation: configuration.imageStd,
                minimumPixels: configuration.minPixels,
                maximumPixels: configuration.maxPixels,
                mergeSize: configuration.mergeSize,
                patchSize: configuration.patchSize,
                temporalPatchSize: configuration.temporalPatchSize
            )
                && !configuration.imageProcessorType.isEmpty
        case "Qwen3VLProcessor":
            guard let configuration = try? decoder.decode(
                Qwen3VLProcessorConfiguration.self,
                from: data
            ) else { return false }
            return qwenProcessorValuesAreSafe(
                mean: configuration.imageMean,
                standardDeviation: configuration.imageStd,
                minimumPixels: configuration.minPixels,
                maximumPixels: configuration.maxPixels,
                mergeSize: configuration.mergeSize,
                patchSize: configuration.patchSize,
                temporalPatchSize: configuration.temporalPatchSize
            )
                && !configuration.imageProcessorType.isEmpty
        case "Idefics3Processor":
            guard let configuration = try? decoder.decode(
                Idefics3ProcessorConfiguration.self,
                from: data
            ) else { return false }
            return imageNormalizationIsSafe(
                mean: configuration.imageMean,
                standardDeviation: configuration.imageStd
            )
                && boundedImageDimension(configuration.size.longestEdge)
                && configuration.imageSequenceLength.map(boundedPositive) != false
        case "Gemma3Processor":
            guard let configuration = try? decoder.decode(
                Gemma3ProcessorConfiguration.self,
                from: data
            ) else { return false }
            return imageNormalizationIsSafe(
                mean: configuration.imageMean,
                standardDeviation: configuration.imageStd
            )
                && boundedImageDimension(configuration.size.width)
                && boundedImageDimension(configuration.size.height)
                && boundedPositive(configuration.imageSeqLength)
                && configuration.rescaleFactor.isFinite
        case "Gemma4Processor":
            guard let configuration = try? decoder.decode(
                Gemma4ProcessorConfiguration.self,
                from: data
            ) else { return false }
            return imageNormalizationIsSafe(
                mean: configuration.imageMean,
                standardDeviation: configuration.imageStd
            )
                && boundedPositive(configuration.imageSeqLength)
                && configuration.size.map {
                    boundedImageDimension($0.width) && boundedImageDimension($0.height)
                } != false
        case "Gemma4UnifiedProcessor":
            guard rawGemma4UnifiedValuesAreSafe(dictionary) else { return false }
            guard let configuration = try? decoder.decode(
                Gemma4UnifiedProcessorConfiguration.self,
                from: data
            ) else { return false }
            return imageNormalizationIsSafe(
                mean: configuration.imageMean,
                standardDeviation: configuration.imageStd
            )
                && configuration.rescaleFactor.isFinite
                && boundedPositive(configuration.imageSeqLength)
                && boundedPositive(configuration.audioSeqLength)
                && boundedPositive(configuration.audioMsPerToken)
                && boundedPositive(configuration.patchSize)
                && boundedPositive(configuration.poolingKernelSize)
                && boundedPositive(configuration.modelPatchSize)
                && configuration.modelPatchSize
                    == configuration.patchSize * configuration.poolingKernelSize
                && boundedPositive(configuration.maxSoftTokens)
                && integerProductFits([
                    configuration.maxSoftTokens,
                    configuration.patchSize,
                    configuration.poolingKernelSize,
                    configuration.patchSize,
                    configuration.poolingKernelSize,
                ])
                && configuration.size.map {
                    boundedImageDimension($0.width) && boundedImageDimension($0.height)
                } != false
        case "SmolVLMProcessor":
            guard let configuration = try? decoder.decode(
                SmolVLMProcessorConfiguration.self,
                from: data
            ) else { return false }
            return imageNormalizationIsSafe(
                mean: configuration.imageMean,
                standardDeviation: configuration.imageStd
            )
                && boundedImageDimension(configuration.size.longestEdge)
                && boundedImageDimension(configuration.maxImageSize.longestEdge)
                && boundedPositive(configuration.videoSampling.fps)
                && boundedPositive(configuration.videoSampling.maxFrames)
                && boundedPositive(configuration.imageSequenceLength)
        case "FastVLMProcessor":
            guard let configuration = try? decoder.decode(
                FastVLMProcessorConfiguration.self,
                from: data
            ) else { return false }
            return imageNormalizationIsSafe(
                mean: configuration.imageMean,
                standardDeviation: configuration.imageStd
            )
                && boundedImageDimension(configuration.cropSize.width)
                && boundedImageDimension(configuration.cropSize.height)
        case "PixtralProcessor":
            guard let configuration = try? decoder.decode(
                PixtralProcessorConfiguration.self,
                from: data
            ) else { return false }
            return nestedImageProcessorIsSafe(
                mean: configuration.imageProcessor.imageMean,
                standardDeviation: configuration.imageProcessor.imageStd,
                width: configuration.imageProcessor.size.width,
                height: configuration.imageProcessor.size.height,
                longestEdge: configuration.imageProcessor.size.longestEdge,
                patchSize: configuration.imageProcessor.patchSize
            )
                && boundedPositive(configuration.patchSize)
                && !configuration.imageToken.isEmpty
        case "Mistral3Processor":
            guard let configuration = try? decoder.decode(
                Mistral3VLMProcessorConfiguration.self,
                from: data
            ) else { return false }
            return nestedImageProcessorIsSafe(
                mean: configuration.imageProcessor.imageMean,
                standardDeviation: configuration.imageProcessor.imageStd,
                width: configuration.imageProcessor.size.width,
                height: configuration.imageProcessor.size.height,
                longestEdge: configuration.imageProcessor.size.longestEdge,
                patchSize: configuration.imageProcessor.patchSize
            )
                && boundedPositive(configuration.patchSize)
                && configuration.spatialMergeSize.map(boundedPositive) != false
                && !configuration.imageToken.isEmpty
        case "Lfm2VlProcessor":
            guard let configuration = try? decoder.decode(
                LFM2VLProcessorConfiguration.self,
                from: data
            ) else { return false }
            return imageNormalizationIsSafe(
                mean: configuration.imageMean,
                standardDeviation: configuration.imageStd
            )
                && boundedImageDimension(configuration.tileSize)
                && boundedPositive(configuration.encoderPatchSize)
                && configuration.tileSize >= configuration.encoderPatchSize
                && boundedPositive(configuration.maxTiles)
                && configuration.maxTiles <= 1_024
                && boundedPositive(configuration.downsampleFactor)
                && integerProductFits([
                    configuration.maxTiles,
                    configuration.tileSize,
                    configuration.maxTiles,
                    configuration.tileSize,
                ])
        case "Glm46VProcessor":
            guard let configuration = try? decoder.decode(
                GlmOcrProcessorConfiguration.self,
                from: data
            ) else { return false }
            return qwenProcessorValuesAreSafe(
                mean: configuration.imageMean,
                standardDeviation: configuration.imageStd,
                minimumPixels: configuration.minPixels,
                maximumPixels: configuration.maxPixels,
                mergeSize: configuration.mergeSize,
                patchSize: configuration.patchSize,
                temporalPatchSize: configuration.temporalPatchSize
            )
        default:
            return false
        }
    }

    private static func imageNormalizationIsSafe(
        mean: [CGFloat],
        standardDeviation: [CGFloat]
    ) -> Bool {
        mean.count >= 3
            && standardDeviation.count >= 3
            && mean.prefix(3).allSatisfy(\.isFinite)
            && standardDeviation.prefix(3).allSatisfy {
                $0.isFinite && $0 > 0
            }
    }

    private static func qwenProcessorValuesAreSafe(
        mean: [CGFloat],
        standardDeviation: [CGFloat],
        minimumPixels: Int,
        maximumPixels: Int,
        mergeSize: Int,
        patchSize: Int,
        temporalPatchSize: Int
    ) -> Bool {
        imageNormalizationIsSafe(mean: mean, standardDeviation: standardDeviation)
            && minimumPixels > 0
            && minimumPixels <= maximumSafePixelCount
            && maximumPixels >= minimumPixels
            && maximumPixels <= maximumSafePixelCount
            && boundedPositive(mergeSize)
            && boundedPositive(patchSize)
            && boundedPositive(temporalPatchSize)
            && integerProductFits([mergeSize, patchSize, temporalPatchSize])
            && integerProductFits([
                1_280,
                mergeSize,
                patchSize,
                mergeSize,
                patchSize,
            ])
            && integerProductFits([
                3,
                temporalPatchSize,
                patchSize,
                patchSize,
            ])
    }

    private static func nestedImageProcessorIsSafe(
        mean: [CGFloat],
        standardDeviation: [CGFloat],
        width: Int?,
        height: Int?,
        longestEdge: Int?,
        patchSize: Int
    ) -> Bool {
        imageNormalizationIsSafe(mean: mean, standardDeviation: standardDeviation)
            && width.map(boundedImageDimension) != false
            && height.map(boundedImageDimension) != false
            && longestEdge.map(boundedImageDimension) != false
            && boundedPositive(patchSize)
    }

    private static let maximumSafeProcessorValue = 65_536
    private static let maximumSafeImageDimension = 16_384
    private static let maximumSafePixelCount = 1_000_000_000

    private static func boundedPositive(_ value: Int) -> Bool {
        value > 0 && value <= maximumSafeProcessorValue
    }

    private static func boundedImageDimension(_ value: Int) -> Bool {
        value > 0 && value <= maximumSafeImageDimension
    }

    private static func integerProductFits(_ values: [Int]) -> Bool {
        var product = 1
        for value in values {
            let (next, overflow) = product.multipliedReportingOverflow(by: value)
            guard !overflow else { return false }
            product = next
        }
        return true
    }

    private static func rawGemma4UnifiedValuesAreSafe(
        _ dictionary: [String: Any]
    ) -> Bool {
        let nested = dictionary["image_processor"] as? [String: Any]
        guard let patchSize = rawInteger(
            "patch_size",
            in: dictionary,
            nested: nested,
            fallback: 16
        ),
              let poolingKernelSize = rawInteger(
                  "pooling_kernel_size",
                  in: dictionary,
                  nested: nested,
                  fallback: 3
              ),
              boundedPositive(patchSize),
              boundedPositive(poolingKernelSize)
        else { return false }

        let (derivedModelPatchSize, overflow) = patchSize.multipliedReportingOverflow(
            by: poolingKernelSize
        )
        guard !overflow else { return false }
        guard let modelPatchSize = rawInteger(
            "model_patch_size",
            in: dictionary,
            nested: nested,
            fallback: derivedModelPatchSize
        ) else { return false }
        return modelPatchSize == derivedModelPatchSize
            && boundedPositive(modelPatchSize)
    }

    private static func rawInteger(
        _ key: String,
        in dictionary: [String: Any],
        nested: [String: Any]?,
        fallback: Int
    ) -> Int? {
        if let value = dictionary[key] {
            return integerValue(value)
        }
        if let value = nested?[key] {
            return integerValue(value)
        }
        return fallback
    }

    private enum TokenizerComponentKind {
        case decoder
        case preTokenizer
        case normalizer
        case postProcessor
    }

    private static func tokenizerComponentsAreSafe(
        _ tokenizerData: [String: Any],
        vocabulary: [String: Int]
    ) -> Bool {
        tokenizerComponentIsSafe(
            tokenizerData["decoder"],
            kind: .decoder,
            vocabulary: vocabulary
        )
            && tokenizerComponentIsSafe(
                tokenizerData["pre_tokenizer"],
                kind: .preTokenizer,
                vocabulary: vocabulary
            )
            && tokenizerComponentIsSafe(
                tokenizerData["normalizer"],
                kind: .normalizer,
                vocabulary: vocabulary
            )
            && tokenizerComponentIsSafe(
                tokenizerData["post_processor"],
                kind: .postProcessor,
                vocabulary: vocabulary
            )
    }

    private static func tokenizerComponentIsSafe(
        _ value: Any?,
        kind: TokenizerComponentKind,
        vocabulary: [String: Int],
        depth: Int = 0
    ) -> Bool {
        guard depth <= maximumTokenizerComponentDepth else { return false }
        guard let value, !(value is NSNull) else { return true }
        guard let dictionary = value as? [String: Any],
              let type = dictionary["type"] as? String,
              supportedComponentTypes(kind).contains(type)
        else { return false }

        if type == "Sequence" {
            let key: String
            switch kind {
            case .decoder: key = "decoders"
            case .preTokenizer: key = "pretokenizers"
            case .normalizer: key = "normalizers"
            case .postProcessor: key = "processors"
            }
            guard let children = dictionary[key] as? [Any],
                  children.count <= maximumAddedTokens
            else { return false }
            return children.allSatisfy {
                tokenizerComponentIsSafe(
                    $0,
                    kind: kind,
                    vocabulary: vocabulary,
                    depth: depth + 1
                )
            }
        }

        switch (kind, type) {
        case (.decoder, "WordPiece"):
            return dictionary["prefix"] is String
        case (.decoder, "Strip"):
            return dictionary["content"] is String
                && integerValue(dictionary["start"]) != nil
                && integerValue(dictionary["stop"]) != nil
        case (.decoder, "Replace"), (.normalizer, "Replace"):
            return replacementPatternIsSafe(dictionary["pattern"])
        case (.preTokenizer, "Split"):
            return replacementPatternIsSafe(dictionary["pattern"])
        case (.postProcessor, "TemplateProcessing"):
            return templateProcessingIsSafe(
                dictionary,
                vocabulary: vocabulary
            )
        case (.postProcessor, "RobertaProcessing"),
             (.postProcessor, "BertProcessing"):
            return tokenizerPairIsSafe(
                dictionary["sep"],
                vocabulary: vocabulary
            )
                && tokenizerPairIsSafe(
                    dictionary["cls"],
                    vocabulary: vocabulary
                )
        default:
            return true
        }
    }

    private static func templateProcessingIsSafe(
        _ dictionary: [String: Any],
        vocabulary: [String: Int]
    ) -> Bool {
        guard let single = dictionary["single"] as? [Any],
              let pair = dictionary["pair"] as? [Any],
              single.count <= maximumAddedTokens,
              pair.count <= maximumAddedTokens,
              single.allSatisfy({
                  templateProcessingItemIsSafe(
                      $0,
                      allowsPairSequence: false,
                      vocabulary: vocabulary
                  )
              }),
              pair.allSatisfy({
                  templateProcessingItemIsSafe(
                      $0,
                      allowsPairSequence: true,
                      vocabulary: vocabulary
                  )
              })
        else { return false }

        guard let rawSpecialTokens = dictionary["special_tokens"] else {
            return true
        }
        guard let specialTokens = rawSpecialTokens as? [String: Any],
              specialTokens.count <= maximumAddedTokens
        else { return false }

        for (name, rawEntry) in specialTokens {
            guard tokenizerTokenIsBounded(name),
                  let entry = rawEntry as? [String: Any],
                  let identifier = entry["id"] as? String,
                  identifier == name,
                  vocabulary[identifier] != nil
            else { return false }

            let rawIdentifiers = entry["ids"]
            let rawTokens = entry["tokens"]
            guard (rawIdentifiers == nil) == (rawTokens == nil) else { return false }
            guard let rawIdentifiers, let rawTokens else { continue }
            guard let identifiers = rawIdentifiers as? [Any],
                  let tokens = rawTokens as? [Any],
                  !identifiers.isEmpty,
                  identifiers.count == tokens.count,
                  identifiers.count <= maximumAddedTokens
            else { return false }
            for index in identifiers.indices {
                guard let token = tokens[index] as? String,
                      tokenizerTokenIsBounded(token),
                      let tokenIdentifier = integerValue(identifiers[index]),
                      tokenIdentifier >= 0,
                      vocabulary[token] == tokenIdentifier
                else { return false }
            }
        }
        return true
    }

    private static func templateProcessingItemIsSafe(
        _ value: Any,
        allowsPairSequence: Bool,
        vocabulary: [String: Int]
    ) -> Bool {
        guard let item = value as? [String: Any], item.count == 1 else {
            return false
        }
        if let sequence = item["Sequence"] as? [String: Any] {
            guard let identifier = sequence["id"] as? String,
                  identifier == "A" || (allowsPairSequence && identifier == "B")
            else { return false }
            if let typeIdentifier = sequence["type_id"] {
                guard let typeIdentifier = integerValue(typeIdentifier),
                      typeIdentifier >= 0
                else { return false }
            }
            return true
        }
        if let specialToken = item["SpecialToken"] as? [String: Any] {
            guard let token = specialToken["id"] as? String,
                  tokenizerTokenIsBounded(token),
                  vocabulary[token] != nil
            else { return false }
            if let typeIdentifier = specialToken["type_id"] {
                guard let typeIdentifier = integerValue(typeIdentifier),
                      typeIdentifier >= 0
                else { return false }
            }
            return true
        }
        return false
    }

    private static func supportedComponentTypes(
        _ kind: TokenizerComponentKind
    ) -> Set<String> {
        switch kind {
        case .decoder:
            return [
                "Sequence", "WordPiece", "ByteLevel", "Replace",
                "ByteFallback", "Fuse", "Strip", "Metaspace",
            ]
        case .preTokenizer:
            return [
                "Sequence", "ByteLevel", "Punctuation", "Digits", "Split",
                "Whitespace", "WhitespaceSplit", "Metaspace", "BertPreTokenizer",
            ]
        case .normalizer:
            return [
                "Sequence", "Prepend", "Replace", "Lowercase", "NFD", "NFC",
                "NFKD", "NFKC", "Bert", "BertNormalizer", "Precompiled",
                "StripAccents", "Strip",
            ]
        case .postProcessor:
            return [
                "TemplateProcessing", "ByteLevel", "RobertaProcessing",
                "BertProcessing", "Sequence",
            ]
        }
    }

    private static func replacementPatternIsSafe(_ value: Any?) -> Bool {
        guard let pattern = value as? [String: Any] else { return true }
        if pattern["String"] is String { return true }
        guard let regex = pattern["Regex"] as? String else { return true }
        return (try? NSRegularExpression(pattern: regex)) != nil
    }

    private static func tokenizerPairIsSafe(
        _ value: Any?,
        vocabulary: [String: Int]
    ) -> Bool {
        guard let pair = value as? [Any],
              pair.count == 2,
              let token = pair[0] as? String,
              tokenizerTokenIsBounded(token),
              let identifier = integerValue(pair[1]),
              identifier >= 0
        else { return false }
        return vocabulary[token] == identifier
    }

    private static let supportedTokenizerClasses: Set<String> = [
        "BertTokenizer", "CodeGenTokenizer", "CodeLlamaTokenizer",
        "CohereTokenizer", "DistilbertTokenizer", "DistilBertTokenizer",
        "FalconTokenizer", "GemmaTokenizer", "GPT2Tokenizer", "LlamaTokenizer",
        "RobertaTokenizer", "T5Tokenizer", "TokenizersBackend",
        "PreTrainedTokenizer", "Qwen2Tokenizer", "Qwen3_5Tokenizer", "WhisperTokenizer",
        "XLMRobertaTokenizer", "Xlm-RobertaTokenizer",
    ]

    private static let wordPieceTokenizerClasses: Set<String> = [
        "BertTokenizer", "DistilbertTokenizer", "DistilBertTokenizer",
    ]

    private static let unigramTokenizerClasses: Set<String> = [
        "T5Tokenizer", "XLMRobertaTokenizer", "Xlm-RobertaTokenizer",
    ]

    private static let supportedProcessorClasses: Set<String> = [
        "PaliGemmaProcessor", "Qwen2VLProcessor", "Qwen2_5_VLProcessor",
        "Qwen3VLProcessor", "Idefics3Processor", "Gemma3Processor",
        "Gemma4Processor", "Gemma4UnifiedProcessor", "SmolVLMProcessor",
        "FastVLMProcessor", "PixtralProcessor", "Mistral3Processor",
        "Lfm2VlProcessor", "Glm46VProcessor",
    ]

    /// Their Qwen 3 VL processor could decode video, but these conversions
    /// state that video input is not supported.
    private static let imageOnlyArchitectures: Set<String> = ["qwen4_moe"]

    /// Processors in the pinned MLX runtime whose `prepare(input:)` path
    /// actually decodes `UserInput.Video` into temporal vision features.
    private static let videoCapableProcessorClasses: Set<String> = [
        "Qwen2VLProcessor", "Qwen2_5_VLProcessor", "Qwen3VLProcessor",
        "SmolVLMProcessor",
    ]

    private static func containsThinkingMarker(in value: Any) -> Bool {
        if let string = value as? String {
            return string.contains("<think>")
        }
        if let array = value as? [Any] {
            return array.contains { containsThinkingMarker(in: $0) }
        }
        if let dictionary = value as? [String: Any] {
            return dictionary.values.contains { containsThinkingMarker(in: $0) }
        }
        return false
    }

    private static func addFileSize(
        _ fileSize: Int64,
        reasons: inout [ModelIncompatibilityReason],
        total: inout Int64
    ) {
        let (newTotal, overflow) = total.addingReportingOverflow(fileSize)
        guard !overflow else {
            append(.sizeOverflow, to: &reasons)
            return
        }
        total = newTotal
    }

    private static func append(
        _ reason: ModelIncompatibilityReason,
        to reasons: inout [ModelIncompatibilityReason]
    ) {
        guard !reasons.contains(reason) else { return }
        guard reasons.count < maximumDiagnostics else {
            let summary = ModelIncompatibilityReason.tooManyDiagnostics(
                limit: maximumDiagnostics
            )
            if !reasons.contains(summary) {
                reasons.append(summary)
            }
            return
        }
        reasons.append(reason)
    }

    private static func failedInspection(
        canonicalURL: URL,
        reason: ModelIncompatibilityReason
    ) -> ModelPackageInspection {
        ModelPackageInspection(
            canonicalURL: canonicalURL,
            format: .unknown,
            architecture: nil,
            quantizationLabel: nil,
            kind: .llm,
            capabilities: .unknown,
            weightLayout: nil,
            ggufHeader: nil,
            sizeBytes: 0,
            incompatibilities: [reason],
            preOpensThinking: false,
            directEntryCount: 0,
            isModelPackage: false
        )
    }

    private enum DirectoryReadError: Error {
        case unreadable
        case tooManyEntries
    }

    private struct OpenedRegularFile {
        let handle: FileHandle
        let size: Int64
    }

    private enum RuntimeMetadataKind {
        case json
        case text
    }

    private struct RuntimeMetadataInspection {
        let preOpensThinking: Bool
        let videoInput: ModelCapabilityState
        let toolCalling: ModelCapabilityState
        let thinkingControl: ModelCapabilityState
        let reasoningEffortControl: ModelCapabilityState
        let reasoningStrengths: [ReasoningStrength]
        let thinkingHistory: ModelCapabilityState
        let recommendedSampling: ModelSamplingRecommendations?
        let functionXMLToolCalls: Bool

        static let unknown = RuntimeMetadataInspection(
            preOpensThinking: false,
            videoInput: .unknown,
            toolCalling: .unknown,
            thinkingControl: .unknown,
            reasoningEffortControl: .unknown,
            reasoningStrengths: [],
            thinkingHistory: .unknown,
            recommendedSampling: nil,
            functionXMLToolCalls: false
        )
    }

    private struct GGUFMetadataInspection {
        let architecture: String?
        let quantizationLabel: String?
        let contextWindow: Int?
        let visionInput: ModelCapabilityState
        let videoInput: ModelCapabilityState
        let audioInput: ModelCapabilityState
        let toolCalling: ModelCapabilityState
        let thinkingControl: ModelCapabilityState
        let reasoningEffortControl: ModelCapabilityState
        let reasoningStrengths: [ReasoningStrength]
        let recommendedSampling: ModelSamplingRecommendations?
        let sampling: ModelProfile.Sampling

        static let unknown = GGUFMetadataInspection(
            architecture: nil,
            quantizationLabel: nil,
            contextWindow: nil,
            visionInput: .unknown,
            videoInput: .unknown,
            audioInput: .unknown,
            toolCalling: .unknown,
            thinkingControl: .unknown,
            reasoningEffortControl: .unknown,
            reasoningStrengths: [],
            recommendedSampling: nil,
            sampling: .init()
        )
    }

    private struct RuntimeMetadataSpecification {
        let name: String
        let maximumBytes: Int
        let kind: RuntimeMetadataKind

        init(_ name: String, _ maximumBytes: Int, _ kind: RuntimeMetadataKind) {
            self.name = name
            self.maximumBytes = maximumBytes
            self.kind = kind
        }
    }

    private final class DirectoryEnumerationErrorBox: @unchecked Sendable {
        private let lock = NSLock()
        private var failed = false

        var hasFailed: Bool {
            lock.lock()
            defer { lock.unlock() }
            return failed
        }

        func markFailed() {
            lock.lock()
            failed = true
            lock.unlock()
        }
    }

    private struct RawShardIndex: Decodable {
        let weightMap: [String: String]

        private enum CodingKeys: String, CodingKey {
            case weightMap = "weight_map"
        }
    }

    private struct SafetensorsHeader: Decodable {
        let tensors: [NamedTensor]
        let metadata: [String: String]?

        init(from decoder: Decoder) throws {
            let container = try decoder.container(keyedBy: DynamicCodingKey.self)
            if let metadataKey = DynamicCodingKey(stringValue: "__metadata__"),
               container.contains(metadataKey) {
                // Safetensors permits absent/null metadata; present values still
                // must be a string dictionary. Tensor/range validation is unchanged.
                metadata = try container.decodeIfPresent([String: String].self, forKey: metadataKey)
            } else {
                metadata = nil
            }
            tensors = try container.allKeys.compactMap { key in
                guard key.stringValue != "__metadata__" else { return nil }
                guard !key.stringValue.isEmpty else {
                    throw DecodingError.dataCorruptedError(
                        forKey: key,
                        in: container,
                        debugDescription: "Tensor names must not be empty"
                    )
                }
                return NamedTensor(
                    name: key.stringValue,
                    descriptor: try container.decode(TensorDescriptor.self, forKey: key)
                )
            }
        }
    }

    private struct NamedTensor {
        let name: String
        let descriptor: TensorDescriptor
    }

    private struct TensorDescriptor: Decodable {
        let dtype: String
        let shape: [UInt64]
        let dataOffsets: [UInt64]

        private enum CodingKeys: String, CodingKey {
            case dtype
            case shape
            case dataOffsets = "data_offsets"
        }
    }

    private struct DynamicCodingKey: CodingKey {
        let stringValue: String
        let intValue: Int?

        init?(stringValue: String) {
            self.stringValue = stringValue
            self.intValue = nil
        }

        init?(intValue: Int) {
            self.stringValue = String(intValue)
            self.intValue = intValue
        }
    }
}

/// Newer Nemotron-H packages describe each layer with readable names, while
/// mlx-swift-lm 3.31.4 still requires the equivalent single-character pattern.
/// Adapt only that proven schema difference and never modify the user's package.
enum ModelConfigurationRuntimeAdapter {
    static func runtimeData(originalData: Data) -> Data {
        guard let object = try? JSONSerialization.jsonObject(with: originalData),
              var dictionary = object as? [String: Any],
              dictionary["model_type"] as? String == "nemotron_h",
              dictionary["hybrid_override_pattern"] == nil,
              let layerTypes = dictionary["layers_block_type"] as? [String],
              let declaredLayerCount = dictionary["num_hidden_layers"] as? Int,
              declaredLayerCount > 0,
              layerTypes.count == declaredLayerCount
        else { return originalData }

        let blockCodes: [String: Character] = [
            "mamba": "M",
            "attention": "*",
            "moe": "E",
            "mlp": "-",
        ]
        var pattern = ""
        pattern.reserveCapacity(layerTypes.count)
        for layerType in layerTypes {
            guard let code = blockCodes[layerType] else { return originalData }
            pattern.append(code)
        }
        dictionary["hybrid_override_pattern"] = pattern
        return (try? JSONSerialization.data(
            withJSONObject: dictionary,
            options: [.sortedKeys]
        )) ?? originalData
    }
}

/// Newer Transformers packages can wrap the image and video processor payloads
/// inside `processor_config.json`. mlx-swift-lm 3.31.4 still decodes the older,
/// flat image processor schema. Normalize only the known Qwen 3 VL shape and
/// leave every other package byte-for-byte unchanged.
enum ModelProcessorConfigurationAdapter {
    /// mlx-community Qwen4 conversions omit `processor_class`; the runtime
    /// selects the Qwen 3 VL processor for this model type.
    static func impliedProcessorClass(architecture: String?) -> String? {
        architecture == "qwen4_moe" ? "Qwen3VLProcessor" : nil
    }

    static func runtimeData(
        processorClass: String,
        dictionary: [String: Any],
        originalData: Data
    ) -> Data {
        guard processorClass == "Qwen3VLProcessor",
              let imageProcessor = dictionary["image_processor"] as? [String: Any]
        else { return originalData }

        var normalized = imageProcessor
        normalized["processor_class"] = processorClass
        if let size = imageProcessor["size"] as? [String: Any] {
            normalized["min_pixels"] = size["shortest_edge"]
            normalized["max_pixels"] = size["longest_edge"]
        }
        return (try? JSONSerialization.data(
            withJSONObject: normalized,
            options: [.sortedKeys]
        )) ?? Data()
    }
}
