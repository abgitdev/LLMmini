import CryptoKit
import Darwin
import Foundation
import MLX
import MLXLMCommon
import OSLog

struct AgentPromptCacheIdentity: Codable, Equatable, Sendable {
    let chatID: UUID
    let taskID: UUID
    let modelPath: String
    let modelFingerprint: String
    let templateSHA256: String
    let settings: [String: String]
}

/// One exact native-MLX prefix per chat. Serialization runs on the model's
/// executor; this lock serializes disk publication with erasure and eviction.
final class AgentPromptCacheStore: @unchecked Sendable {
    static let maximumBytes: Int64 = 6_000_000_000
    static let retentionSeconds: TimeInterval = 7 * 24 * 60 * 60
    static let folderURL = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        .appendingPathComponent(LocalChatStore.directoryName, isDirectory: true)
        .appendingPathComponent("PromptCache", isDirectory: true)
    private static let production = AgentPromptCacheStore(rootURL: folderURL, requiresInternalVolume: true)
#if DEBUG
    @TaskLocal static var storeForTesting: AgentPromptCacheStore?
#endif
    static var shared: AgentPromptCacheStore {
#if DEBUG
        if let storeForTesting { return storeForTesting }
#endif
        return production
    }
    /// Qwen4 MoE keeps an indexer key cache and a four-slot recurrent cache
    /// that this store cannot write and restore exactly; such runs keep
    /// their prompt cache in memory only.
    static func persists(architecture: String?) -> Bool {
        architecture?.lowercased() != "qwen4_moe"
    }
    /// The tensor writer copies at most one host chunk, independently of the
    /// prefix length. Metadata remains separately bounded by its header cap.
    static let serializationChunkBytes = 64 * 1_024
#if DEBUG
    @TaskLocal static var writeFaultForTesting: (@Sendable (Int) throws -> Void)?
#endif

    struct WriteTicket: Sendable {
        fileprivate let chatID: UUID
        fileprivate let globalEpoch: UInt64
        fileprivate let chatEpoch: UInt64
    }

    struct Candidate: Sendable {
        let tokenCount: Int
        let tensorBytes: Int
        let fileBytes: Int64
        fileprivate let identity: AgentPromptCacheIdentity
        fileprivate let envelope: String
        fileprivate let globalEpoch: UInt64
        fileprivate let chatEpoch: UInt64
    }

    enum Failure: Error, CustomStringConvertible {
        case unsafePath, invalidSnapshot, mismatch, expired, erased
        case oversized(Int64)
        var description: String {
            switch self {
            case .unsafePath: return "unsafe prompt cache location"
            case .invalidSnapshot: return "invalid prompt cache"
            case .mismatch: return "prompt cache metadata or prefix mismatch"
            case .expired: return "prompt cache expired"
            case .erased: return "prompt cache erased during capture"
            case .oversized(let bytes): return "prompt cache exceeds cap of \(AgentPromptCacheStore.maximumBytes) bytes: \(bytes) bytes"
            }
        }
    }

    private struct ArrayDescriptor: Codable, Equatable {
        let shape: [Int]
        let dtype: String
        let bytes: Int
    }
    private struct LayerDescriptor: Codable, Equatable {
        let type: String
        let offset: Int
        let metadata: [String]
        let arrays: [ArrayDescriptor]
    }
    private struct Envelope: Codable {
        let version: Int
        let identity: AgentPromptCacheIdentity
        let tokenCount: Int
        let tokenSHA256: String
        let tensorBytes: Int
        let layers: [LayerDescriptor]
        let stateSchema: String?
        let stateArrayCount: Int
        let transcript: Data?
    }

    let rootURL: URL
    private let requiresInternalVolume: Bool
    private let lock = NSLock()
    private let ioLock = NSLock()
    private let manager = FileManager.default
    private let logger = Logger(subsystem: "io.github.abgitdev.llmmini", category: "PromptCache")
    private var globalEpoch: UInt64 = 0
    private var chatEpochs: [UUID: UInt64] = [:]
    private var pendingFiles: Set<String> = []
    private let envelopeKey = "llmini.prompt.v1"
    private let digestKey = "llmini.prompt.sha256"
    private let tensorDigestKey = "llmini.prompt.tensor-sha256"
    private let maximumHeaderBytes = 48 * 1_024 * 1_024

    init(rootURL: URL, requiresInternalVolume: Bool = false) {
        self.rootURL = rootURL.standardizedFileURL
        self.requiresInternalVolume = requiresInternalVolume
    }

    func beginSnapshot(chatID: UUID) -> WriteTicket {
        lock.withLock {
            // A new owner supersedes an in-flight writer from an older run.
            chatEpochs[chatID, default: 0] &+= 1
            return WriteTicket(chatID: chatID, globalEpoch: globalEpoch,
                        chatEpoch: chatEpochs[chatID, default: 0])
        }
    }

    func prepareFolder() throws -> URL {
        try lock.withLock { try prepareFolderLocked(); return rootURL }
    }

    /// Tokens use a fixed little-endian Int64 representation across app builds.
    static func tokenSHA256(_ tokens: ArraySlice<Int>) -> String {
        var hash = SHA256()
        var chunk = Data()
        chunk.reserveCapacity(8 * 1_024)
        for token in tokens {
            var value = Int64(token).littleEndian
            withUnsafeBytes(of: &value) { chunk.append(contentsOf: $0) }
            if chunk.count >= 8 * 1_024 { hash.update(data: chunk); chunk.removeAll(keepingCapacity: true) }
        }
        hash.update(data: chunk)
        return hash.finalize().map { String(format: "%02x", $0) }.joined()
    }

    @discardableResult
    func save(cache: [KVCache], state: LMOutput.State?, prefixTokens: [Int],
              identity: AgentPromptCacheIdentity, ticket: WriteTicket,
              transcript: Data? = nil) throws -> Int64 {
        guard ticket.chatID == identity.chatID, !prefixTokens.isEmpty,
              !cache.isEmpty, (transcript?.count ?? 0) <= 32 * 1_024 * 1_024 else {
            throw Failure.invalidSnapshot
        }
        // No layer copy is needed while the caller owns the model executor.
        // The SDK writes every state tensor, including recurrent layers.
        try cache.forEach(validateSupportedLayer)
        var saved = cache
        let representation = try state?.promptCacheRepresentation()
        let stateArrays = representation?.arrays ?? []
        if !stateArrays.isEmpty {
            let auxiliary = ArraysCache(size: stateArrays.count)
            auxiliary.state = stateArrays
            saved.append(auxiliary)
        }
        let layers = saved.map(describe)
        guard layers.allSatisfy({ !$0.arrays.isEmpty }) else { throw Failure.invalidSnapshot }
        for layer in layers { try validateSerializedLayer(type: layer.type, metadata: layer.metadata, arrays: layer.arrays) }
        let tensorBytes = try sumBytes(layers.flatMap(\.arrays).map(\.bytes))
        let envelope = Envelope(version: 2, identity: identity, tokenCount: prefixTokens.count,
                                tokenSHA256: Self.tokenSHA256(prefixTokens[...]), tensorBytes: tensorBytes,
                                layers: layers, stateSchema: representation?.schema,
                                stateArrayCount: stateArrays.count, transcript: transcript)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let encoded = String(decoding: try encoder.encode(envelope), as: UTF8.self)
        guard encoded.utf8.count < maximumHeaderBytes - 65_536 else { throw Failure.invalidSnapshot }
        let digest = Self.sha256(encoded)
        let escapedMetadataBytes = try JSONSerialization.data(withJSONObject: [envelopeKey: encoded, digestKey: digest]).count
        let sdkMetadataBytes = layers.reduce(0) { total, layer in
            total + layer.metadata.reduce(0) { $0 + 2 * $1.utf8.count + 64 } + layer.arrays.count * 512
        }
        let estimatedHeaderBytes = escapedMetadataBytes + sdkMetadataBytes + 65_536
        guard estimatedHeaderBytes < maximumHeaderBytes else { throw Failure.invalidSnapshot }
        let estimatedBytes = Int64(tensorBytes) + Int64(estimatedHeaderBytes) + 8
        guard estimatedBytes <= Self.maximumBytes else {
            logger.info("snapshot skipped bytes=\(estimatedBytes) cap=\(Self.maximumBytes)")
            throw Failure.oversized(estimatedBytes)
        }
        return try ioLock.withLock {
            let (temporary, publicationTicket): (URL, WriteTicket) = try lock.withLock {
                guard valid(ticket) else { throw Failure.erased }
                try prepareFolderLocked()
                try pruneLocked()
                try makeSpaceLocked(for: estimatedBytes)
                let directory = chatDirectory(identity.chatID)
                try manager.createDirectory(at: directory, withIntermediateDirectories: true,
                                            attributes: [.posixPermissions: 0o700])
                try validateLocation(directory)
                let temporary = directory.appendingPathComponent(".pending-\(UUID().uuidString).safetensors")
                pendingFiles.insert(temporary.path)
                return (temporary, WriteTicket(chatID: identity.chatID, globalEpoch: globalEpoch,
                                                chatEpoch: chatEpochs[identity.chatID, default: 0]))
            }
            defer {
                lock.withLock {
                    pendingFiles.remove(temporary.path)
                    try? manager.removeItem(at: temporary)
                }
            }
            try writeBoundedSnapshot(url: temporary, cache: saved,
                                     metadata: [envelopeKey: encoded, digestKey: digest], ticket: publicationTicket)
            try manager.setAttributes([.posixPermissions: 0o600], ofItemAtPath: temporary.path)
            let actualBytes = try fileBytes(temporary)
            guard actualBytes <= Self.maximumBytes else {
                logger.info("snapshot skipped bytes=\(actualBytes) cap=\(Self.maximumBytes)")
                throw Failure.oversized(actualBytes)
            }
            return try lock.withLock {
                guard valid(publicationTicket) else { throw Failure.erased }
                // Check the completed file, not merely a successful write call,
                // before the caller is allowed to release its RAM checkpoint.
                let (confirmed, confirmedEncoding, _) = try readEnvelopeLocked(temporary)
                guard confirmedEncoding == encoded, confirmed.identity == identity,
                      confirmed.tokenSHA256 == envelope.tokenSHA256 else { throw Failure.invalidSnapshot }
                let destination = snapshotURL(identity.chatID)
                try validateLocation(destination)
                guard Darwin.rename(temporary.path, destination.path) == 0 else {
                    throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
                }
                pendingFiles.remove(temporary.path)
                try makeSpaceLocked(for: 0)
                return actualBytes
            }
        }
    }

    /// This does not grant reuse for a different precision/model/template or
    /// for a prefix retired by erasure/eviction after an earlier successful save.
    func containsCommittedSnapshot(identity: AgentPromptCacheIdentity, prefixTokens: [Int]) -> Bool {
        lock.withLock {
            let url = snapshotURL(identity.chatID)
            // Hash the tensors only for a matching envelope: the digest reads
            // the whole snapshot, often gigabytes.
            guard let (envelope, _, _) = try? readEnvelopeLocked(url),
                  envelope.identity == identity, envelope.tokenCount == prefixTokens.count,
                  envelope.tokenSHA256 == Self.tokenSHA256(prefixTokens[...]) else { return false }
            return (try? validateTensorDigest(url)) != nil
        }
    }

    /// Conservative host workspace bound for the independently streamed
    /// serialization. It includes JSON/base64 escaping and simultaneous Swift
    /// Data/String encodings; existing tensor storage is already in baseline.
    static func serializationWorkspaceBytes(cache: [KVCache], state: LMOutput.State?, transcript: Data?,
                                             identity: AgentPromptCacheIdentity? = nil) -> Int? {
        let stateRepresentation: (arrays: [MLXArray], schema: String)?
        do { stateRepresentation = try state?.promptCacheRepresentation() }
        catch { return nil }
        var bytes = 2 * serializationChunkBytes
        func add(_ value: Int, multiplier: Int = 1) -> Bool {
            let product = value.multipliedReportingOverflow(by: multiplier)
            let sum = bytes.addingReportingOverflow(product.partialValue)
            guard value >= 0, !product.overflow, !sum.overflow else { return false }
            bytes = sum.partialValue
            return true
        }
        // Arbitrary strings may expand by six bytes per character in JSON,
        // which is nested in the safetensors metadata envelope.
        guard add(transcript?.count ?? 0, multiplier: 32),
              add(stateRepresentation?.schema.utf8.count ?? 0, multiplier: 32) else { return nil }
        if let identity {
            guard add(identity.modelPath.utf8.count + identity.modelFingerprint.utf8.count
                      + identity.templateSHA256.utf8.count, multiplier: 32) else { return nil }
            for (key, value) in identity.settings {
                guard add(key.utf8.count + value.utf8.count, multiplier: 32) else { return nil }
            }
        }
        for layer in cache {
            guard add(layer.metaState.reduce(0) { $0 + $1.utf8.count }, multiplier: 32),
                  add(layer.state.count, multiplier: 8_192) else { return nil }
        }
        guard add(stateRepresentation?.arrays.count ?? 0, multiplier: 8_192) else { return nil }
        return bytes
    }

    private func writeBoundedSnapshot(url: URL, cache: [KVCache], metadata: [String: String],
                                      ticket: WriteTicket) throws {
        var arrays: [(String, MLXArray)] = []
        var metadataFields: [String: String] = [:]
        for (index, layer) in cache.enumerated() {
            for (arrayIndex, array) in layer.state.enumerated() {
                arrays.append(("\(index).\(arrayIndex)", array))
            }
            for (metaIndex, value) in layer.metaState.enumerated() {
                metadataFields["0.\(index).\(metaIndex)"] = value
            }
            let name = String(describing: type(of: layer))
            metadataFields["2.\(index)"] = name == "KVCacheSimple" ? "KVCache" : name
        }
        for (key, value) in metadata { metadataFields["1.\(key)"] = value }
        metadataFields["1.\(tensorDigestKey)"] = String(repeating: "0", count: 64)
        var header: [String: Any] = ["__metadata__": metadataFields]
        var offset = 0
        for (key, array) in arrays {
            guard array.nbytes > 0, let dtype = Self.tensorDTypes[String(describing: array.dtype)] else {
                throw Failure.invalidSnapshot
            }
            let end = offset.addingReportingOverflow(array.nbytes)
            guard !end.overflow else { throw Failure.invalidSnapshot }
            header[key] = ["dtype": dtype.code, "shape": array.shape, "data_offsets": [offset, end.partialValue]]
            offset = end.partialValue
        }
        let headerData = try JSONSerialization.data(withJSONObject: header, options: [.sortedKeys])
        guard headerData.count <= maximumHeaderBytes else { throw Failure.invalidSnapshot }
        try Data().write(to: url, options: .withoutOverwriting)
        let handle = try FileHandle(forWritingTo: url)
        defer { try? handle.close() }
        var length = UInt64(headerData.count).littleEndian
        try withUnsafeBytes(of: &length) { try handle.write(contentsOf: Data($0)) }
        try handle.write(contentsOf: headerData)
        var written = 8 + headerData.count
        var payloadHash = SHA256()
        func check() throws {
            try Task.checkCancellation()
            guard lock.withLock({ valid(ticket) }) else { throw Failure.erased }
#if DEBUG
            try Self.writeFaultForTesting?(written)
#endif
        }
        try check()
        func write(_ array: MLXArray) throws {
            try check()
            if array.nbytes <= Self.serializationChunkBytes {
                // `asData(.copy)` respects the original strides, so exporting
                // an attention prefix never forces full-cache contiguous().
                let data = array.asData(access: .copy).data
                try handle.write(contentsOf: data)
                payloadHash.update(data: data)
                written += data.count
                return
            }
            guard let axis = array.shape.firstIndex(where: { $0 > 1 }) else { throw Failure.invalidSnapshot }
            let bytesPerIndex = array.nbytes / array.dim(axis)
            let count = max(1, Self.serializationChunkBytes / max(1, bytesPerIndex))
            var start = 0
            while start < array.dim(axis) {
                let end = min(array.dim(axis), start + count)
                var indices: [any MLXArrayIndex] = array.shape.map { 0..<$0 }
                indices[axis] = start..<end
                try write(array[indices])
                start = end
            }
        }
        for (_, array) in arrays { try write(array) }
        try check()
        metadataFields["1.\(tensorDigestKey)"] = payloadHash.finalize().map { String(format: "%02x", $0) }.joined()
        header["__metadata__"] = metadataFields
        let finalHeader = try JSONSerialization.data(withJSONObject: header, options: [.sortedKeys])
        guard finalHeader.count == headerData.count else { throw Failure.invalidSnapshot }
        try handle.seek(toOffset: 8)
        try handle.write(contentsOf: finalHeader)
        try handle.synchronize()
    }

    /// Header-only preflight must precede the caller's RAM-admission decision.
    func inspect(identity: AgentPromptCacheIdentity, promptTokens: [Int]) throws -> Candidate? {
        try lock.withLock {
            let url = snapshotURL(identity.chatID)
            guard manager.fileExists(atPath: url.path) else { return nil }
            do {
                let (envelope, encoded, bytes) = try readEnvelopeLocked(url)
                guard envelope.identity == identity, envelope.tokenCount > 0,
                      envelope.tokenCount < promptTokens.count,
                      Self.tokenSHA256(promptTokens.prefix(envelope.tokenCount)) == envelope.tokenSHA256 else {
                    throw Failure.mismatch
                }
                return Candidate(tokenCount: envelope.tokenCount, tensorBytes: envelope.tensorBytes,
                                 fileBytes: bytes, identity: identity, envelope: encoded,
                                 globalEpoch: globalEpoch, chatEpoch: chatEpochs[identity.chatID, default: 0])
            } catch {
                try? removeChatLocked(identity.chatID)
                throw error
            }
        }
    }

    /// Replay is gated by all pre-render identity fields. The subsequent
    /// `inspect` still verifies the full rendered system/tools/KV settings.
    func transcript(identity: AgentPromptCacheIdentity) throws -> Data? {
        try lock.withLock {
            let url = snapshotURL(identity.chatID)
            guard manager.fileExists(atPath: url.path) else { return nil }
            do {
                let (envelope, _, _) = try readEnvelopeLocked(url)
                let saved = envelope.identity
                guard saved.chatID == identity.chatID, saved.taskID == identity.taskID,
                      saved.modelPath == identity.modelPath, saved.modelFingerprint == identity.modelFingerprint,
                      saved.templateSHA256 == identity.templateSHA256,
                      saved.settings["promptSettings"] == identity.settings["promptSettings"] else {
                    throw Failure.mismatch
                }
                return envelope.transcript
            } catch {
                try? removeChatLocked(identity.chatID)
                throw error
            }
        }
    }

    func load(_ candidate: Candidate) throws -> (cache: [KVCache], state: LMOutput.State?) {
        try ioLock.withLock {
            let chatID = candidate.identity.chatID
            do {
                let (envelope, encoded, url): (Envelope, String, URL) = try lock.withLock {
                    guard candidate.globalEpoch == globalEpoch,
                          candidate.chatEpoch == chatEpochs[chatID, default: 0] else { throw Failure.erased }
                    let url = snapshotURL(chatID)
                    let (envelope, encoded, _) = try readEnvelopeLocked(url)
                    guard encoded == candidate.envelope else { throw Failure.mismatch }
                    return (envelope, encoded, url)
                }
                try validateTensorDigest(url)
                var (cache, metadata) = try loadPromptCache(url: url)
                let restoredLayers = cache.map(describe)
                guard metadata[envelopeKey] == encoded, restoredLayers.count == envelope.layers.count,
                      zip(restoredLayers, envelope.layers).allSatisfy({ actual, expected in
                          if actual == expected { return true }
                          return actual.type == expected.type && actual.offset == expected.offset &&
                              actual.arrays == expected.arrays && restoredMetadataMatches(
                                  type: actual.type, actual: actual.metadata, expected: expected.metadata)
                      }) else { throw Failure.invalidSnapshot }
                var stateArrays: [MLXArray] = []
                if envelope.stateArrayCount > 0 {
                    guard let auxiliary = cache.popLast() as? ArraysCache,
                          auxiliary.state.count == envelope.stateArrayCount else { throw Failure.invalidSnapshot }
                    stateArrays = auxiliary.state
                }
                let state = try envelope.stateSchema.map {
                    try LMOutput.State.fromPromptCacheRepresentation(arrays: stateArrays, schema: $0)
                }
                try lock.withLock {
                    guard candidate.globalEpoch == globalEpoch,
                          candidate.chatEpoch == chatEpochs[chatID, default: 0] else { throw Failure.erased }
                    try manager.setAttributes([.modificationDate: Date()], ofItemAtPath: url.path)
                }
                return (cache, state)
            } catch {
                lock.withLock { try? removeChatLocked(chatID) }
                throw error
            }
        }
    }

    func delete(chatID: UUID) throws {
        try lock.withLock {
            chatEpochs[chatID, default: 0] &+= 1
            try removeChatLocked(chatID)
        }
    }

    /// A failed compatibility/admission check discards disk state without
    /// cancelling a new exact prefix already owned by the running task.
    func discardSnapshot(chatID: UUID) throws {
        try lock.withLock { try removeChatLocked(chatID) }
    }

    /// The root is preserved; only this dedicated folder's contents are erased.
    func clearAll() throws {
        try lock.withLock {
            globalEpoch &+= 1
            guard manager.fileExists(atPath: rootURL.path) else { return }
            try validateLocation(rootURL)
            for child in try manager.contentsOfDirectory(at: rootURL, includingPropertiesForKeys: nil) {
                try manager.removeItem(at: child)
            }
        }
    }

    func pruneExpired() {
        lock.withLock {
            var stage = "prune"
            do { try pruneLocked(); stage = "make space"; try makeSpaceLocked(for: 0) }
            catch { logger.info("\(Self.maintenanceNote(stage: stage, error: error), privacy: .public)") }
        }
    }

    /// The system log keeps no error text: a file error's description can
    /// name a path. Only the stage, the error's domain and its code.
    static func maintenanceNote(stage: String, error: Error) -> String {
        let error = error as NSError
        return "maintenance skipped: stage=\(stage) domain=\(error.domain) code=\(error.code)"
    }

    func usageBytes() -> Int64 {
        lock.withLock { (try? entriesLocked().reduce(Int64(0)) { $0 + $1.bytes }) ?? 0 }
    }

    private func valid(_ ticket: WriteTicket) -> Bool {
        ticket.globalEpoch == globalEpoch && ticket.chatEpoch == chatEpochs[ticket.chatID, default: 0]
    }
    private func chatDirectory(_ id: UUID) -> URL {
        rootURL.appendingPathComponent(id.uuidString.lowercased(), isDirectory: true)
    }
    private func snapshotURL(_ id: UUID) -> URL { chatDirectory(id).appendingPathComponent("cache.safetensors") }
    private static func sha256(_ value: String) -> String {
        SHA256.hash(data: Data(value.utf8)).map { String(format: "%02x", $0) }.joined()
    }
    private func sumBytes(_ values: [Int]) throws -> Int {
        try values.reduce(0) { total, value in
            let (result, overflow) = total.addingReportingOverflow(value)
            guard value >= 0, !overflow else { throw Failure.invalidSnapshot }
            return result
        }
    }
    private func describe(_ layer: KVCache) -> LayerDescriptor {
        LayerDescriptor(type: String(describing: type(of: layer)), offset: layer.offset,
                        metadata: layer.metaState,
                        arrays: layer.state.map { ArrayDescriptor(shape: $0.shape,
                                                                  dtype: String(describing: $0.dtype), bytes: $0.nbytes) })
    }
    private func validateSupportedLayer(_ layer: KVCache) throws {
        if let list = layer as? CacheList {
            guard type(of: layer) == CacheList.self, let count = list.metaState.first.flatMap(Int.init),
                  count > 0, count <= 10_000 else { throw Failure.invalidSnapshot }
            for index in 0..<count { try validateSupportedLayer(list[index]) }
        } else {
            let known: [Any.Type] = [KVCacheSimple.self, QuantizedKVCache.self, RotatingKVCache.self,
                                    ChunkedKVCache.self, MambaCache.self, ArraysCache.self]
            guard known.contains(where: { $0 == type(of: layer) }) else { throw Failure.invalidSnapshot }
        }
    }
    private func prepareFolderLocked() throws {
        try validateLocation(rootURL)
        try manager.createDirectory(at: rootURL, withIntermediateDirectories: true,
                                    attributes: [.posixPermissions: 0o700])
        try validateLocation(rootURL)
    }
    private func validateLocation(_ url: URL) throws {
        let standardized = url.standardizedFileURL
        guard standardized == rootURL || standardized.path.hasPrefix(rootURL.path + "/") else {
            throw Failure.unsafePath
        }
        var component = standardized
        while component.path != "/" {
            if manager.fileExists(atPath: component.path) {
                let values = try component.resourceValues(forKeys: [.isSymbolicLinkKey, .volumeIsInternalKey])
                guard values.isSymbolicLink != true,
                      !requiresInternalVolume || values.volumeIsInternal == true else { throw Failure.unsafePath }
            }
            component.deleteLastPathComponent()
        }
    }
    private func fileBytes(_ url: URL) throws -> Int64 {
        let values = try url.resourceValues(forKeys: [.fileSizeKey, .isRegularFileKey, .isSymbolicLinkKey])
        guard values.isRegularFile == true, values.isSymbolicLink != true, let size = values.fileSize else {
            throw Failure.unsafePath
        }
        return Int64(size)
    }
    private func readEnvelopeLocked(_ url: URL) throws -> (Envelope, String, Int64) {
        try validateLocation(url)
        let bytes = try fileBytes(url)
        guard bytes > 8, bytes <= Self.maximumBytes else { throw Failure.invalidSnapshot }
        let modified = try url.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate ?? .distantPast
        guard Date().timeIntervalSince(modified) < Self.retentionSeconds else { throw Failure.expired }
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        guard let prefix = try handle.read(upToCount: 8), prefix.count == 8 else { throw Failure.invalidSnapshot }
        let headerBytes = prefix.enumerated().reduce(UInt64(0)) { $0 | UInt64($1.element) << (8 * $1.offset) }
        guard headerBytes > 0, headerBytes <= UInt64(maximumHeaderBytes), headerBytes < UInt64(bytes - 8),
              let header = try handle.read(upToCount: Int(headerBytes)), header.count == Int(headerBytes),
              let dictionary = try JSONSerialization.jsonObject(with: header) as? [String: Any],
              let metadata = dictionary["__metadata__"] as? [String: String],
              let encoded = metadata["1." + envelopeKey], metadata["1." + digestKey] == Self.sha256(encoded) else {
            throw Failure.invalidSnapshot
        }
        let envelope = try JSONDecoder().decode(Envelope.self, from: Data(encoded.utf8))
        guard envelope.version == 2, envelope.tensorBytes >= 0,
              Int64(envelope.tensorBytes) == bytes - Int64(headerBytes) - 8,
              envelope.layers.count > 0, envelope.layers.count <= 10_000,
              envelope.stateArrayCount >= 0,
              envelope.identity.chatID.uuidString.lowercased() == url.deletingLastPathComponent().lastPathComponent else {
            throw Failure.invalidSnapshot
        }
        // Check the SDK's class/meta layout against the signed envelope before
        // invoking setters that assume structurally valid cache metadata.
        var expectedArrayKeys: Set<String> = []
        guard let tensorDigest = metadata["1." + tensorDigestKey], tensorDigest.count == 64,
              tensorDigest.allSatisfy({ $0.isHexDigit && !$0.isUppercase }) else { throw Failure.invalidSnapshot }
        var expectedMetadataKeys: Set<String> = ["1." + envelopeKey, "1." + digestKey, "1." + tensorDigestKey]
        var ranges: [(Int, Int)] = []
        for (index, layer) in envelope.layers.enumerated() {
            try validateSerializedLayer(type: layer.type, metadata: layer.metadata, arrays: layer.arrays)
            let sdkClass = layer.type == "KVCacheSimple" ? "KVCache" : layer.type
            expectedMetadataKeys.insert("2.\(index)")
            guard metadata["2.\(index)"] == sdkClass else { throw Failure.invalidSnapshot }
            for (metaIndex, value) in layer.metadata.enumerated() {
                expectedMetadataKeys.insert("0.\(index).\(metaIndex)")
                guard metadata["0.\(index).\(metaIndex)"] == value else { throw Failure.invalidSnapshot }
            }
            for (arrayIndex, array) in layer.arrays.enumerated() {
                let key = "\(index).\(arrayIndex)"
                expectedArrayKeys.insert(key)
                guard let tensor = dictionary[key] as? [String: Any],
                      tensor["shape"] as? [Int] == array.shape,
                      tensor["dtype"] as? String == Self.tensorDTypes[array.dtype]?.code,
                      let offsets = tensor["data_offsets"] as? [Int], offsets.count == 2,
                      offsets[0] >= 0, offsets[1] >= offsets[0], offsets[1] - offsets[0] == array.bytes,
                      offsets[1] <= envelope.tensorBytes else { throw Failure.invalidSnapshot }
                ranges.append((offsets[0], offsets[1]))
            }
        }
        var nextOffset = 0
        for range in ranges.sorted(by: { $0.0 < $1.0 }) {
            guard range.0 == nextOffset else { throw Failure.invalidSnapshot }
            nextOffset = range.1
        }
        guard nextOffset == envelope.tensorBytes, Set(metadata.keys) == expectedMetadataKeys,
              Set(dictionary.keys.filter { $0 != "__metadata__" }) == expectedArrayKeys else {
            throw Failure.invalidSnapshot
        }
        return (envelope, encoded, bytes)
    }

    private func validateTensorDigest(_ url: URL) throws {
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        guard let prefix = try handle.read(upToCount: 8), prefix.count == 8 else { throw Failure.invalidSnapshot }
        let count = prefix.enumerated().reduce(UInt64(0)) { $0 | UInt64($1.element) << (8 * $1.offset) }
        guard count <= UInt64(maximumHeaderBytes),
              let data = try handle.read(upToCount: Int(count)), data.count == Int(count),
              let header = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let metadata = header["__metadata__"] as? [String: String],
              let expected = metadata["1." + tensorDigestKey] else { throw Failure.invalidSnapshot }
        var hash = SHA256()
        // Each chunk is released per iteration; a caller's thread may not
        // drain its autorelease pool until the whole file has been read.
        while try autoreleasepool(invoking: {
            guard let chunk = try handle.read(upToCount: Self.serializationChunkBytes), !chunk.isEmpty else { return false }
            try Task.checkCancellation()
            hash.update(data: chunk)
            return true
        }) {}
        guard hash.finalize().map({ String(format: "%02x", $0) }).joined() == expected else {
            throw Failure.invalidSnapshot
        }
    }

    private func restoredMetadataMatches(type: String, actual: [String], expected: [String], depth: Int = 0) -> Bool {
        guard depth < 64 else { return false }
        if actual == expected { return true }
        // Old rotating snapshots omit origin/layout fields. CacheList embeds
        // each child's metadata, so normalize only those legacy children too.
        if type == "RotatingKVCache", (5...6).contains(expected.count), actual.count == 7 {
            return Array(actual.prefix(expected.count)) == expected
        }
        guard type == "CacheList", let count = expected.first.flatMap(Int.init),
              actual.first == expected.first, count > 0, count <= 10_000 else { return false }
        func child(_ values: [String], cursor: inout Int) -> (String, Int, [String])? {
            guard values.count - cursor >= 3, let arrays = Int(values[cursor + 1]), arrays >= 0,
                  let length = Int(values[cursor + 2]), length >= 0,
                  length <= values.count - cursor - 3 else { return nil }
            let type = values[cursor]
            cursor += 3
            let metadata = Array(values[cursor..<(cursor + length)])
            cursor += length
            return (type, arrays, metadata)
        }
        var actualCursor = 1, expectedCursor = 1
        for _ in 0..<count {
            guard let a = child(actual, cursor: &actualCursor), let e = child(expected, cursor: &expectedCursor),
                  a.0 == e.0, a.1 == e.1,
                  restoredMetadataMatches(type: a.0, actual: a.2, expected: e.2, depth: depth + 1) else { return false }
        }
        return actualCursor == actual.count && expectedCursor == expected.count
    }

    private func validateSerializedLayer(type: String, metadata: [String],
                                         arrays: [ArrayDescriptor], depth: Int = 0) throws {
        guard depth < 64, arrays.count <= 100_000,
              arrays.allSatisfy({ $0.bytes >= 0 && $0.shape.count <= 8 && $0.shape.allSatisfy { $0 >= 0 } }) else {
            throw Failure.invalidSnapshot
        }
        for array in arrays {
            guard let dtype = Self.tensorDTypes[array.dtype] else { throw Failure.invalidSnapshot }
            var bytes = dtype.bytes
            for dimension in array.shape {
                let product = bytes.multipliedReportingOverflow(by: dimension)
                guard !product.overflow else { throw Failure.invalidSnapshot }
                bytes = product.partialValue
            }
            guard bytes == array.bytes else { throw Failure.invalidSnapshot }
        }
        func attention(_ counts: [Int]) throws {
            guard counts.contains(arrays.count), arrays.allSatisfy({ $0.shape.count == 4 }) else {
                throw Failure.invalidSnapshot
            }
        }
        switch type {
        case "KVCache", "KVCacheSimple":
            try attention([2])
            guard metadata == [""] else { throw Failure.invalidSnapshot }
        case "ChunkedKVCache":
            try attention([2])
            guard metadata.count == 2,
                  metadata[0] == "None" || (Int(metadata[0]) ?? 0) > 0,
                  let start = Int(metadata[1]), start >= 0 else { throw Failure.invalidSnapshot }
        case "RotatingKVCache":
            try attention([2])
            guard (5...7).contains(metadata.count) else { throw Failure.invalidSnapshot }
            if metadata.count >= 6, !["modelNative", "requested"].contains(metadata[5]) { throw Failure.invalidSnapshot }
            if metadata.count == 7, Bool(metadata[6]) == nil { throw Failure.invalidSnapshot }
            let values = metadata.prefix(5).compactMap(Int.init)
            guard values.count == 5, values.allSatisfy({ $0 >= 0 }), values[1] > 0, values[2] > 0,
                  values[0] <= values[1], values[4] <= values[1] else { throw Failure.invalidSnapshot }
            if metadata.count == 7 {
                let rows = arrays[0].shape[2]
                guard arrays[1].shape[2] == rows, values[4] <= rows else { throw Failure.invalidSnapshot }
                if metadata[6] == "true" {
                    guard rows == values[1], values[4] >= values[0] else { throw Failure.invalidSnapshot }
                } else {
                    guard rows == values[4] else { throw Failure.invalidSnapshot }
                }
            }
        case "QuantizedKVCache":
            try attention([4, 6])
            guard metadata.count == 4 else { throw Failure.invalidSnapshot }
            let values = metadata.compactMap(Int.init)
            guard values.count == 4, values[0] > 0, values[1] >= 0,
                  [32, 64, 128].contains(values[2]), [2, 3, 4, 6, 8].contains(values[3]) else {
                throw Failure.invalidSnapshot
            }
        case "ArraysCache", "MambaCache":
            guard (2...4).contains(metadata.count), let slots = Int(metadata[0]),
                  slots >= 0, slots <= 100_000, type != "MambaCache" || slots == 2 else {
                throw Failure.invalidSnapshot
            }
            let pieces = metadata[1].isEmpty ? [] : metadata[1].split(separator: ",", omittingEmptySubsequences: false)
            let indices = pieces.compactMap { Int($0) }
            guard indices.count == pieces.count, indices.count == arrays.count,
                  Set(indices).count == indices.count, indices.allSatisfy({ $0 >= 0 && $0 < slots }) else {
                throw Failure.invalidSnapshot
            }
            for value in metadata.dropFirst(2) where !value.isEmpty {
                let values = value.split(separator: ",", omittingEmptySubsequences: false)
                guard values.allSatisfy({ Int($0) != nil }) else { throw Failure.invalidSnapshot }
            }
        case "CacheList":
            guard let count = metadata.first.flatMap(Int.init), count > 0, count <= 10_000 else {
                throw Failure.invalidSnapshot
            }
            var metaIndex = 1
            var arrayIndex = 0
            for _ in 0..<count {
                guard metadata.count - metaIndex >= 3,
                      let stateCount = Int(metadata[metaIndex + 1]), stateCount >= 0,
                      let metaCount = Int(metadata[metaIndex + 2]), metaCount >= 0,
                      stateCount <= arrays.count - arrayIndex, metaCount <= metadata.count - metaIndex - 3 else {
                    throw Failure.invalidSnapshot
                }
                let childType = metadata[metaIndex]
                metaIndex += 3
                try validateSerializedLayer(type: childType,
                                            metadata: Array(metadata[metaIndex..<(metaIndex + metaCount)]),
                                            arrays: Array(arrays[arrayIndex..<(arrayIndex + stateCount)]), depth: depth + 1)
                metaIndex += metaCount
                arrayIndex += stateCount
            }
            guard metaIndex == metadata.count, arrayIndex == arrays.count else { throw Failure.invalidSnapshot }
        default: throw Failure.invalidSnapshot
        }
    }

    private static let tensorDTypes: [String: (code: String, bytes: Int)] = [
        "bool": ("BOOL", 1), "uint8": ("U8", 1), "uint16": ("U16", 2),
        "uint32": ("U32", 4), "uint64": ("U64", 8), "int8": ("I8", 1),
        "int16": ("I16", 2), "int32": ("I32", 4), "int64": ("I64", 8),
        "float16": ("F16", 2), "float32": ("F32", 4), "bfloat16": ("BF16", 2),
        "float64": ("F64", 8), "complex64": ("C64", 8),
    ]
    private struct DiskEntry { let url: URL; let bytes: Int64; let modified: Date }
    private func entriesLocked() throws -> [DiskEntry] {
        guard manager.fileExists(atPath: rootURL.path) else { return [] }
        try validateLocation(rootURL)
        var entries: [DiskEntry] = []
        for chat in try manager.contentsOfDirectory(at: rootURL, includingPropertiesForKeys: nil) {
            try validateLocation(chat)
            let values = try chat.resourceValues(forKeys: [.isDirectoryKey, .isRegularFileKey])
            let files = values.isDirectory == true
                ? try manager.contentsOfDirectory(at: chat, includingPropertiesForKeys: nil) : [chat]
            var size: Int64 = 0
            var latest = Date.distantPast
            for file in files {
                try validateLocation(file)
                size += try fileBytes(file)
                latest = max(latest, try file.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate ?? .distantPast)
            }
            let snapshot = chat.appendingPathComponent("cache.safetensors")
            if values.isDirectory == true, manager.fileExists(atPath: snapshot.path) {
                latest = try snapshot.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate ?? .distantPast
            }
            entries.append(DiskEntry(url: chat, bytes: size, modified: latest))
        }
        return entries
    }
    private func pruneLocked() throws {
        if manager.fileExists(atPath: rootURL.path) {
            try validateLocation(rootURL)
            for chat in try manager.contentsOfDirectory(at: rootURL, includingPropertiesForKeys: nil) {
                try validateLocation(chat)
                guard try chat.resourceValues(forKeys: [.isDirectoryKey]).isDirectory == true else { continue }
                for file in try manager.contentsOfDirectory(at: chat, includingPropertiesForKeys: nil)
                where file.lastPathComponent.hasPrefix(".pending-") && !pendingFiles.contains(file.path) {
                    try manager.removeItem(at: file)
                }
            }
        }
        for entry in try entriesLocked() {
            if pendingFiles.contains(where: { $0.hasPrefix(entry.url.path + "/") }) { continue }
            if Date().timeIntervalSince(entry.modified) >= Self.retentionSeconds {
                try removeEntryLocked(entry.url)
            }
        }
    }
    private func makeSpaceLocked(for extraBytes: Int64) throws {
        let entries = try entriesLocked().sorted { $0.modified < $1.modified }
        var total = entries.reduce(extraBytes) { $0 + $1.bytes }
        for entry in entries where total > Self.maximumBytes {
            if pendingFiles.contains(where: { $0.hasPrefix(entry.url.path + "/") }) { continue }
            try removeEntryLocked(entry.url)
            total -= entry.bytes
        }
    }
    private func removeEntryLocked(_ url: URL) throws {
        // Maintenance can retire a file while its chat continues running.
        // Only explicit erasure revokes that task's permission to publish.
        try manager.removeItem(at: url)
    }
    private func removeChatLocked(_ id: UUID) throws {
        let url = chatDirectory(id)
        guard manager.fileExists(atPath: url.path) else { return }
        try validateLocation(rootURL)
        try manager.removeItem(at: url)
    }
}
