import Foundation
import Darwin
import CoreFoundation
import MLXLMCommon

/// Stored with a pass, so a later model load or toggle change cannot rewrite
/// the explanation for that pass. Actual use is proven by draft-call telemetry.
enum MTPPassStatus: Codable, Equatable, Sendable {
    case disabled, visualInput, cacheOrState, ready, memoryBudget
    case unavailable(MTPPackageCapability)

    var runtimeReason: String {
        switch self {
        case .disabled: String(localized: "Off")
        case .visualInput: String(localized: "MTP is unavailable for visual input.")
        case .cacheOrState: String(localized: "MTP is unavailable for this cache or model state.")
        case .ready: String(localized: "No MTP tokens were drafted in this pass.")
        case .memoryBudget: String(localized: "Speculative decoding paused for memory.")
        case .unavailable(let capability): capability.runtimeReason
        }
    }

    /// Qwen4 MoE's caches cannot rewind a rejected prompt-lookup draft here.
    static func gatingReason(enabled: Bool, visualInput: Bool, architecture: String? = nil) -> Self? {
        if !enabled { return .disabled }
        if visualInput { return .visualInput }
        if architecture?.lowercased() == "qwen4_moe" { return .cacheOrState }
        return nil
    }
}

/// Metadata evidence only. A declaration or tensor name is not proof that an
/// arbitrary trained head can run with this SDK or with the shared verifier.
/// Neither package names nor remote model identifiers participate in detection.
struct MTPPackageCapability: Codable, Hashable, Sendable {
    enum Evidence: String, Codable, Sendable {
        case notDeclared
        case declaredWithoutMatchingWeights
        case declaredWithMatchingWeights
    }

    let evidence: Evidence
    let configuredLayers: Int
    let matchedLayers: [Int]
    let tensorCount: Int
    let separateHead: Bool

    /// Bound from the loaded native model, never inferred from tensor names.
    /// Optional to preserve decoding of older metadata-only evidence archives.
    var runtimeLoaded: Bool?
    var runtimeAvailable: Bool {
        evidence == .declaredWithMatchingWeights && runtimeLoaded == true
    }
    var runtimeReason: String {
        if runtimeAvailable { return String(localized: "MTP head ready") }
        return switch evidence {
        case .notDeclared: "Package does not declare trained MTP layers."
        case .declaredWithoutMatchingWeights: "MTP layers are declared, but matching local head weights are absent."
        case .declaredWithMatchingWeights:
            String(localized: "Local MTP head weights were detected. This trained head is not supported by the current runtime; prompt lookup remains available.")
        }
    }

    #if DEBUG
    @TaskLocal static var readObserver: (@Sendable () -> Void)?
    #endif
    private struct MetadataBudget {
        var remaining = 32 * 1_024 * 1_024
        mutating func consume(_ amount: Int) throws {
            guard amount >= 0, amount <= remaining else { throw InspectionError("MTP aggregate metadata exceeds its byte budget") }
            remaining -= amount
        }
    }

    /// The caller owns and joins this worker on every outcome before publishing
    /// capability evidence or completing model-load cancellation.
    static func inspectInBackground(package: URL) async throws -> MTPPackageCapability {
        try Task.checkCancellation()
        #if DEBUG
        let observer = readObserver
        #endif
        let worker = Task.detached(priority: .utility) {
            #if DEBUG
            return try $readObserver.withValue(observer) { try inspect(package: package) }
            #else
            return try inspect(package: package)
            #endif
        }
        let result = try await withTaskCancellationHandler {
            try await worker.value
        } onCancel: { worker.cancel() }
        try Task.checkCancellation()
        return result
    }

    /// Inspect actual bounded Safetensors headers, never allocate tensor data.
    /// A fixed `mtp/` directory may supply a separate head. Its dimensions must
    /// agree with the target when it supplies its own configuration.
    static func inspect(package: URL) throws -> MTPPackageCapability {
        try Task.checkCancellation()
        var budget = MetadataBudget()
        let root = package.standardizedFileURL.resolvingSymlinksInPath()
        let target = try readConfig(root.appendingPathComponent("config.json"), budget: &budget)
        if target["model_type"] as? String == BonsaiNativeLoader.modelType,
           let capability = try ModelPackageProbe.inspectBonsaiMTPHead(at: root) { return capability }
        let layers = declaredLayers(target)
        guard layers > 0 else {
            return .init(evidence: .notDeclared, configuredLayers: 0,
                         matchedLayers: [], tensorCount: 0, separateHead: false)
        }
        let head = root.appendingPathComponent("mtp", isDirectory: true)
        let headConfig = head.appendingPathComponent("config.json")
        var folders = [root]
        if FileManager.default.fileExists(atPath: head.path) {
            guard head.resolvingSymlinksInPath().path.hasPrefix(root.path + "/") else {
                throw InspectionError("MTP head directory escapes the package")
            }
            if FileManager.default.fileExists(atPath: headConfig.path) {
                let candidate = try readConfig(headConfig, budget: &budget)
                guard dimensionsMatch(target, candidate) else {
                    return .init(evidence: .declaredWithoutMatchingWeights, configuredLayers: layers,
                                 matchedLayers: [], tensorCount: 0, separateHead: true)
                }
            }
            folders.append(head)
        }
        var names: [String] = []
        var separate = false
        var totalFiles = 0
        for folder in folders {
            try Task.checkCancellation()
            let files = try safetensors(in: folder)
            totalFiles += files.count
            guard totalFiles <= 128 else { throw InspectionError("Too many MTP weight shards") }
            for file in files {
                try Task.checkCancellation()
                guard file.resolvingSymlinksInPath().path.hasPrefix(root.path + "/") else {
                    throw InspectionError("MTP weights escape the package")
                }
                let metadata = try tensorNames(file, budget: &budget)
                let matched = metadata.filter { layerIndex($0, separateHead: folder == head) != nil }
                if folder == head && !matched.isEmpty { separate = true }
                names.append(contentsOf: matched.map { folder == head ? "mtp." + $0 : $0 })
            }
        }
        let matched = Set(names.compactMap { layerIndex($0, separateHead: false) })
            .filter { (0..<layers).contains($0) }.sorted()
        return .init(evidence: matched.count == layers ? .declaredWithMatchingWeights : .declaredWithoutMatchingWeights,
                     configuredLayers: layers, matchedLayers: matched,
                     tensorCount: names.count, separateHead: separate)
    }

    static func declaredLayers(_ configuration: [String: Any]) -> Int {
        let dictionaries = [configuration, configuration["text_config"] as? [String: Any] ?? [:]]
        return dictionaries.flatMap { dictionary in
            ["num_nextn_predict_layers", "mtp_num_hidden_layers", "num_mtp_layers"].compactMap { key -> Int? in
                guard let number = dictionary[key] as? NSNumber,
                      CFGetTypeID(number) != CFBooleanGetTypeID(),
                      number.doubleValue == Double(number.intValue), (1...64).contains(number.intValue) else { return nil }
                return number.intValue
            }
        }.max() ?? 0
    }

    private static func dimensionsMatch(_ target: [String: Any], _ head: [String: Any]) -> Bool {
        let target = target["text_config"] as? [String: Any] ?? target
        let head = head["text_config"] as? [String: Any] ?? head
        for key in ["hidden_size", "vocab_size"] {
            if let expected = target[key] as? Int, let actual = head[key] as? Int, expected != actual { return false }
        }
        return true
    }

    private static func layerIndex(_ name: String, separateHead: Bool) -> Int? {
        let parts = name.split(separator: ".").map(String.init)
        if let marker = parts.firstIndex(where: { $0 == "mtp" || $0 == "mtp_layers" || $0 == "nextn_predict_layers" }) {
            let tail = parts.dropFirst(marker + 1)
            if let direct = tail.first.flatMap(Int.init) { return direct }
            if let layers = tail.firstIndex(of: "layers") {
                return tail.suffix(from: layers).dropFirst().first.flatMap(Int.init)
            }
            return nil
        }
        if separateHead, let layer = parts.firstIndex(of: "layers") {
            return parts.dropFirst(layer + 1).first.flatMap(Int.init)
        }
        return nil
    }

    private static func readConfig(_ file: URL, budget: inout MetadataBudget) throws -> [String: Any] {
        try Task.checkCancellation()
        let (handle, size) = try openRegular(file)
        defer { try? handle.close() }
        guard size <= 2 * 1_024 * 1_024 else { throw InspectionError("Invalid bounded MTP configuration") }
        let data = try read(handle, count: 2 * 1_024 * 1_024 + 1)
        try budget.consume(data.count)
        guard data.count <= 2 * 1_024 * 1_024,
              let value = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw InspectionError("Invalid bounded MTP configuration")
        }
        return value
    }

    private static func tensorNames(_ file: URL, budget: inout MetadataBudget) throws -> [String] {
        try Task.checkCancellation()
        let (handle, size) = try openRegular(file)
        defer { try? handle.close() }
        guard size >= 8 else { throw InspectionError("Invalid MTP weight file") }
        let lengthData = try read(handle, count: 8)
        guard lengthData.count == 8 else { throw InspectionError("Truncated MTP header") }
        let length = lengthData.enumerated().reduce(UInt64(0)) { $0 | UInt64($1.element) << ($1.offset * 8) }
        guard length > 0, length <= 8 * 1_024 * 1_024, length <= UInt64(size - 8) else {
            throw InspectionError("Invalid bounded MTP tensor header")
        }
        try budget.consume(Int(length) + 8)
        let data = try read(handle, count: Int(length))
        guard data.count == Int(length), let header = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw InspectionError("Invalid MTP tensor metadata")
        }
        return try header.compactMap { name, value in
            try Task.checkCancellation()
            guard name != "__metadata__" else { return nil }
            guard let tensor = value as? [String: Any], let shape = tensor["shape"] as? [Int],
                  !shape.isEmpty, shape.count <= 8, shape.allSatisfy({ $0 > 0 }),
                  let offsets = tensor["data_offsets"] as? [Int], offsets.count == 2,
                  offsets[0] >= 0, offsets[1] > offsets[0], Int64(offsets[1]) <= size - 8 - Int64(length),
                  tensor["dtype"] is String else { throw InspectionError("Invalid MTP tensor extent") }
            return name
        }
    }

    private static func safetensors(in folder: URL) throws -> [URL] {
        try Task.checkCancellation()
        let descriptor = folder.path.withCString { Darwin.open($0, O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK) }
        guard descriptor >= 0 else { throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
        guard let stream = fdopendir(descriptor) else {
            Darwin.close(descriptor)
            throw InspectionError("MTP weight directory is unreadable")
        }
        defer { closedir(stream) }
        var files: [URL] = [], entries = 0
        while true {
            try Task.checkCancellation()
            errno = 0
            guard let entry = readdir(stream) else {
                if errno != 0 { throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
                break
            }
            entries += 1
            guard entries <= 100_000 else { throw InspectionError("Too many MTP package entries") }
            guard let name = DarwinDirectoryEntry.name(entry) else { throw POSIXError(.EIO) }
            let file = folder.appendingPathComponent(name)
            guard file.pathExtension == "safetensors" else { continue }
            guard files.count < 128 else { throw InspectionError("Too many MTP weight shards") }
            files.append(file)
        }
        return files.sorted { $0.path < $1.path }
    }

    private static func openRegular(_ file: URL) throws -> (FileHandle, Int64) {
        try Task.checkCancellation()
        let descriptor = file.path.withCString { Darwin.open($0, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK) }
        guard descriptor >= 0 else { throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
        var info = stat()
        guard fstat(descriptor, &info) == 0, info.st_mode & S_IFMT == S_IFREG, info.st_size >= 0 else {
            Darwin.close(descriptor)
            throw InspectionError("MTP metadata must be a regular file")
        }
        return (FileHandle(fileDescriptor: descriptor, closeOnDealloc: true), Int64(info.st_size))
    }

    private static func read(_ handle: FileHandle, count: Int) throws -> Data {
        var data = Data()
        while data.count < count {
            try Task.checkCancellation()
            #if DEBUG
            readObserver?()
            #endif
            try Task.checkCancellation()
            let bytes = try handle.read(upToCount: min(65_536, count - data.count)) ?? Data()
            guard !bytes.isEmpty else { break }
            data.append(bytes)
        }
        return data
    }

    struct InspectionError: Error, CustomStringConvertible {
        let description: String
        init(_ description: String) { self.description = description }
    }
}
