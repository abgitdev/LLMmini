import CryptoKit
import Foundation

struct ModelFingerprintFile: Equatable, Sendable {
    let relativePath: String
    let device: UInt64
    let inode: UInt64
    let byteCount: Int64
    let modificationSeconds: Int64
    let modificationNanoseconds: Int64
    let changeSeconds: Int64
    let changeNanoseconds: Int64
    /// Small runtime metadata files can be included by content hash without
    /// reading model-weight tensors into memory.
    let contentDigest: String?
}

/// Deterministic SHA-256 values are required here. Swift's `Hasher` is
/// randomized per process, so its values cannot be persisted or compared
/// across launches.
enum StableDigest {
    static let schemaVersion = 2
    static let runtimeIdentifier = "mlx-swift-lm/3.31.4"

    static func modelFingerprint(
        canonicalPath: String,
        format: ModelPackageFormat,
        architecture: String?,
        files: [ModelFingerprintFile]
    ) -> String {
        var writer = LengthPrefixedSHA256Writer(domain: "LLMini.model-fingerprint")
        writer.append(schemaVersion)
        writer.append(runtimeIdentifier)
        writer.append(canonicalPath)
        writer.append(format.rawValue)
        writer.append(architecture ?? "")
        for file in files.sorted(by: { $0.relativePath < $1.relativePath }) {
            writer.append(file.relativePath)
            writer.append(file.device)
            writer.append(file.inode)
            writer.append(file.byteCount)
            writer.append(file.modificationSeconds)
            writer.append(file.modificationNanoseconds)
            writer.append(file.changeSeconds)
            writer.append(file.changeNanoseconds)
            writer.append(file.contentDigest ?? "")
        }
        return writer.finalize()
    }

    static func digest(_ values: [String]) -> String {
        var writer = LengthPrefixedSHA256Writer(domain: "LLMini.digest")
        writer.append(values.count)
        for value in values {
            writer.append(value)
        }
        return writer.finalize()
    }

    static func digest(data: Data) -> String {
        var writer = LengthPrefixedSHA256Writer(domain: "LLMini.data-digest")
        writer.append(data)
        return writer.finalize()
    }

    nonisolated static func isSHA256Digest(_ value: String) -> Bool {
        value.count == 64 && value.unicodeScalars.allSatisfy { scalar in
            switch scalar.value {
            case 48...57, 65...70, 97...102: true
            default: false
            }
        }
    }
}

private struct LengthPrefixedSHA256Writer {
    private var hasher = SHA256()

    init(domain: String) {
        append(domain)
    }

    mutating func append(_ value: String) {
        append(Data(value.utf8))
    }

    mutating func append(_ value: Int) {
        append(UInt64(bitPattern: Int64(value)))
    }

    mutating func append(_ value: Int64) {
        append(UInt64(bitPattern: value))
    }

    mutating func append(_ value: UInt64) {
        var bigEndian = value.bigEndian
        withUnsafeBytes(of: &bigEndian) { append(Data($0)) }
    }

    mutating func append(_ value: Data) {
        var byteCount = UInt64(value.count).bigEndian
        withUnsafeBytes(of: &byteCount) { hasher.update(data: Data($0)) }
        hasher.update(data: value)
    }

    mutating func finalize() -> String {
        hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }
}
