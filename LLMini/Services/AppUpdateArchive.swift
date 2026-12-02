import CryptoKit
import Darwin
import Foundation
import ZIPFoundation

/// Signature verification and archive parsing share the same bounded immutable
/// byte snapshot. Never mmap a mutable file or reopen it by a replaceable path.
enum AppUpdateArchive {
    static func snapshot(_ fd: Int32, expectedBytes: Int64) throws -> Data {
        var before = stat(), after = stat()
        guard fstat(fd, &before) == 0, before.st_mode & S_IFMT == S_IFREG,
              before.st_size > 0, before.st_size <= AppUpdateLimits.archive,
              before.st_size == expectedBytes else { throw AppUpdateFailure.size }
        var result = Data(capacity: Int(before.st_size)), buffer = [UInt8](repeating: 0, count: 65_536)
        while result.count < before.st_size {
            try Task.checkCancellation()
            let count = pread(fd, &buffer, min(buffer.count, Int(before.st_size) - result.count), off_t(result.count))
            if count < 0, errno == EINTR { continue }
            guard count > 0 else { throw AppUpdateFailure.size }
            result.append(contentsOf: buffer.prefix(count))
        }
        guard fstat(fd, &after) == 0, AppUpdateFileIdentity(before) == AppUpdateFileIdentity(after),
              before.st_size == after.st_size,
              before.st_mtimespec.tv_sec == after.st_mtimespec.tv_sec, before.st_mtimespec.tv_nsec == after.st_mtimespec.tv_nsec,
              before.st_ctimespec.tv_sec == after.st_ctimespec.tv_sec, before.st_ctimespec.tv_nsec == after.st_ctimespec.tv_nsec else { throw AppUpdateFailure.changedFile }
        return result
    }
    static func verify(_ zip: Data, signature: Data, publicKey: Data) throws {
        guard !zip.isEmpty, zip.count <= AppUpdateLimits.archive, signature.count == 64, publicKey.count == 32,
              let key = try? Curve25519.Signing.PublicKey(rawRepresentation: publicKey),
              key.isValidSignature(signature, for: zip) else { throw AppUpdateFailure.signature }
    }
    private struct Item {
        let entry: Entry
        let path: String
        let components: [String]
    }
    /// Only one app is admitted. All paths and their graph are checked before a
    /// single archive entry is written. Resource links are installed last.
    static func extractVerified(_ zip: Data, signature: Data, publicKey: Data,
                                into stage: AppUpdateDirectory) throws -> AppUpdateDirectory {
        try verify(zip, signature: signature, publicKey: publicKey)
        try stage.privateStage(); try stage.verify()
        let (storedLinks, expectedCount) = try boundedStoredLinks(zip)
        let archive = try Archive(data: zip, accessMode: .read)
        var items: [Item] = [], paths: [String: Entry.EntryType] = [:], folded = Set<String>(), total: UInt64 = 0
        for entry in archive {
            try Task.checkCancellation()
            guard entry.type != .directory || entry.uncompressedSize == 0 else { throw AppUpdateFailure.archive }
            guard items.count < AppUpdateLimits.entries else { throw AppUpdateFailure.size }
            let parts = try components(entry.path, directory: entry.type == .directory)
            guard parts.first == "LLMmini.app", parts.count <= 128,
                  entry.uncompressedSize <= UInt64(AppUpdateLimits.expanded) - total else { throw AppUpdateFailure.archive }
            total += entry.uncompressedSize
            let path = parts.joined(separator: "/")
            let key = path.folding(options: [.caseInsensitive], locale: Locale(identifier: "en_US_POSIX")).precomposedStringWithCanonicalMapping
            guard paths[path] == nil, folded.insert(key).inserted else { throw AppUpdateFailure.archive }
            paths[path] = entry.type; items.append(.init(entry: entry, path: path, components: parts))
        }
        guard items.count == expectedCount, !items.isEmpty else { throw AppUpdateFailure.archive }
        // Implicit parents are directories too. Check their case/Unicode aliases
        // against explicit entries as well as one another.
        var directories: Set<String> = []
        var aliases: [String: String] = [:]
        var graphText = 0
        for item in items {
            try Task.checkCancellation()
            for length in 1...item.components.count {
                let path = item.components.prefix(length).joined(separator: "/")
                let key = path.folding(options: [.caseInsensitive], locale: Locale(identifier: "en_US_POSIX")).precomposedStringWithCanonicalMapping
                if let prior = aliases[key], prior != path { throw AppUpdateFailure.archive }
                if aliases[key] == nil {
                    graphText += key.utf8.count + path.utf8.count
                    guard aliases.count < AppUpdateLimits.entries, graphText <= 8 * 1_024 * 1_024 else { throw AppUpdateFailure.size }
                    aliases[key] = path
                }
                if length < item.components.count {
                    if let type = paths[path], type != .directory { throw AppUpdateFailure.archive }
                    directories.insert(path)
                }
            }
            if item.entry.type == .directory { directories.insert(item.path) }
        }
        var links: [String: String] = [:]
        for item in items where item.entry.type == .symlink {
            guard item.entry.uncompressedSize <= UInt64(PATH_MAX) else { throw AppUpdateFailure.archive }
            guard let bytes = storedLinks[item.entry.path], bytes.count == item.entry.uncompressedSize,
                  let target = String(data: bytes, encoding: .utf8),
                  !target.isEmpty, !target.hasPrefix("/"), !target.contains("\0"), !target.contains("\\") else { throw AppUpdateFailure.archive }
            links[item.path] = target
        }
        var resolutionWork = 0
        func resolve(_ path: [String], seen: Set<String> = []) throws -> [String] {
            guard seen.count <= 128 else { throw AppUpdateFailure.archive }
            var result: [String] = []
            for component in path {
                resolutionWork += 1
                guard resolutionWork <= 1_000_000 else { throw AppUpdateFailure.size }
                if component == "." || component.isEmpty { continue }
                if component == ".." {
                    guard result.count > 1 else { throw AppUpdateFailure.archive }; result.removeLast(); continue
                }
                result.append(component)
                let name = result.joined(separator: "/")
                if let link = links[name] {
                    guard !seen.contains(name) else { throw AppUpdateFailure.archive }
                    result = try resolve(Array(result.dropLast()) + link.split(separator: "/", omittingEmptySubsequences: false).map(String.init), seen: seen.union([name]))
                }
            }
            return result
        }
        for (path, target) in links {
            let parent = path.split(separator: "/").dropLast().map(String.init)
            let destination = try resolve(parent + target.split(separator: "/", omittingEmptySubsequences: false).map(String.init), seen: [path])
            let final = destination.joined(separator: "/")
            guard destination.first == "LLMmini.app", paths[final] != nil || directories.contains(final),
                  !(parent.joined(separator: "/") == final || parent.joined(separator: "/").hasPrefix(final + "/")) else { throw AppUpdateFailure.archive }
        }
        var opened: [String: AppUpdateDirectory] = ["": stage]
        for path in directories.sorted(by: { ($0.split(separator: "/").count, $0) < ($1.split(separator: "/").count, $1) }) {
            let parts = path.split(separator: "/").map(String.init), parent = parts.dropLast().joined(separator: "/")
            guard let directory = opened[parent], let leaf = parts.last else { throw AppUpdateFailure.archive }
            opened[path] = try directory.createDirectory(leaf)
        }
        var written: Int64 = 0
        for item in items where item.entry.type == .file {
            try Task.checkCancellation()
            guard let parent = opened[item.components.dropLast().joined(separator: "/")], let name = item.components.last else { throw AppUpdateFailure.archive }
            let fd = try parent.createFile(name)
            defer { close(fd) }
            var count: UInt64 = 0
            let checksum = try archive.extract(item.entry, bufferSize: 65_536, consumer: { chunk in
                try Task.checkCancellation()
                guard Int64(chunk.count) <= AppUpdateLimits.expanded - written,
                      UInt64(chunk.count) <= item.entry.uncompressedSize - count else { throw AppUpdateFailure.size }
                try FileHandle(fileDescriptor: fd, closeOnDealloc: false).write(contentsOf: chunk)
                count += UInt64(chunk.count); written += Int64(chunk.count)
            })
            guard count == item.entry.uncompressedSize, checksum == item.entry.checksum else { throw AppUpdateFailure.archive }
            let mode = (item.entry.fileAttributes[.posixPermissions] as? NSNumber)?.uint16Value ?? 0o644
            guard fchmod(fd, mode_t(mode & 0o777)) == 0, fsync(fd) == 0, fsync(parent.fd) == 0 else { throw AppUpdateDirectory.error() }
        }
        for item in items where item.entry.type == .symlink {
            guard let parent = opened[item.components.dropLast().joined(separator: "/")], let name = item.components.last,
                  let target = links[item.path] else { throw AppUpdateFailure.archive }
            guard symlinkat(target, parent.fd, name) == 0, fsync(parent.fd) == 0 else { throw AppUpdateDirectory.error() }
        }
        // Apply directory permissions only after children, so a signed read-only
        // directory never defeats extraction. Strip privileged mode bits.
        for item in items.reversed() where item.entry.type == .directory {
            guard let directory = opened[item.path] else { throw AppUpdateFailure.archive }
            let mode = (item.entry.fileAttributes[.posixPermissions] as? NSNumber)?.uint16Value ?? 0o755
            guard fchmod(directory.fd, mode_t(mode & 0o777)) == 0, fsync(directory.fd) == 0 else { throw AppUpdateDirectory.error() }
        }
        guard let app = opened["LLMmini.app"] else { throw AppUpdateFailure.archive }
        try stage.verify(); return app
    }
    /// ZIPFoundation reads stored links in a single allocation. Read only their
    /// proven small payload from our immutable bytes, after validating BOTH ZIP
    /// headers. ZIP64/multivolume/encrypted archives are unnecessary at our cap.
    private static func boundedStoredLinks(_ data: Data) throws -> ([String: Data], Int) {
        func number(_ offset: Int, _ width: Int) throws -> UInt64 {
            guard offset >= 0, width > 0, offset <= data.count - width else { throw AppUpdateFailure.archive }
            return (0..<width).reduce(UInt64(0)) { $0 | UInt64(data[offset + $1]) << ($1 * 8) }
        }
        guard data.count >= 22 else { throw AppUpdateFailure.archive }
        let end = data.count - 22
        guard try number(end, 4) == 0x06054b50, try number(end + 20, 2) == 0,
              try number(end + 4, 2) == 0, try number(end + 6, 2) == 0,
              try number(end + 8, 2) == number(end + 10, 2),
              try (end < 20 || number(end - 20, 4) != 0x07064b50),
              try (end < 76 || number(end - 76, 4) != 0x06064b50) else { throw AppUpdateFailure.archive }
        func extras(_ offset: Int, _ length: Int) throws {
            var cursor = offset
            while cursor < offset + length {
                guard cursor <= offset + length - 4 else { throw AppUpdateFailure.archive }
                let kind = try number(cursor, 2), size = Int(try number(cursor + 2, 2))
                guard kind != 1, size <= offset + length - cursor - 4 else { throw AppUpdateFailure.archive }
                cursor += 4 + size
            }
        }
        let count = Int(try number(end + 10, 2)), size = Int(try number(end + 12, 4))
        var cursor = Int(try number(end + 16, 4))
        guard count > 0, count <= AppUpdateLimits.entries, size <= end, cursor == end - size else { throw AppUpdateFailure.archive }
        var result: [String: Data] = [:], textBytes = 0
        for _ in 0..<count {
            try Task.checkCancellation()
            guard cursor <= end - 46, try number(cursor, 4) == 0x02014b50 else { throw AppUpdateFailure.archive }
            let flags = try number(cursor + 8, 2), method = try number(cursor + 10, 2)
            let compressed = Int(try number(cursor + 20, 4)), expanded = Int(try number(cursor + 24, 4))
            let length = Int(try number(cursor + 28, 2)), extra = Int(try number(cursor + 30, 2)), comment = Int(try number(cursor + 32, 2))
            let local = Int(try number(cursor + 42, 4)), next = cursor + 46 + length + extra + comment
            textBytes += length
            guard flags & ~UInt64(0x080e) == 0, method == 0 || method == 8,
                  try number(cursor + 6, 2) <= 20, try number(local + 4, 2) <= 20,
                  try number(cursor + 34, 2) == 0, next <= end, length > 0, length <= 16_384,
                  textBytes <= 8 * 1_024 * 1_024, compressed <= data.count, expanded <= AppUpdateLimits.expanded,
                  local <= cursor - 30, try number(local, 4) == 0x04034b50 else { throw AppUpdateFailure.archive }
            let localName = Int(try number(local + 26, 2)), localExtra = Int(try number(local + 28, 2)), payload = local + 30 + localName + localExtra
            guard localName == length, payload <= cursor, compressed <= cursor - payload,
                  try number(local + 6, 2) == flags, try number(local + 8, 2) == method,
                  data.subdata(in: local + 30..<local + 30 + length) == data.subdata(in: cursor + 46..<cursor + 46 + length) else { throw AppUpdateFailure.archive }
            try extras(cursor + 46 + length, extra); try extras(local + 30 + localName, localExtra)
            let permissions = try number(cursor + 38, 4) >> 16
            if permissions & UInt64(S_IFMT) == UInt64(S_IFLNK) {
                guard method == 0, flags & 8 == 0, expanded > 0, expanded <= PATH_MAX, compressed == expanded,
                      try number(local + 18, 4) == compressed, try number(local + 22, 4) == expanded,
                      try number(local + 14, 4) == number(cursor + 16, 4),
                      let name = String(data: data.subdata(in: cursor + 46..<cursor + 46 + length), encoding: .utf8), result[name] == nil else { throw AppUpdateFailure.archive }
                let bytes = data.subdata(in: payload..<payload + compressed)
                // A tiny stored link permits a bounded tableless CRC check.
                var crc = UInt32.max
                for byte in bytes { crc ^= UInt32(byte); for _ in 0..<8 { crc = (crc >> 1) ^ (crc & 1 == 1 ? 0xedb88320 : 0) } }
                guard UInt64(crc ^ UInt32.max) == (try number(cursor + 16, 4)) else { throw AppUpdateFailure.archive }
                result[name] = bytes
            }
            cursor = next
        }
        guard cursor == end else { throw AppUpdateFailure.archive }; return (result, count)
    }
    private static func components(_ raw: String, directory: Bool) throws -> [String] {
        guard !raw.isEmpty, raw.utf8.count <= 16_384, !raw.hasPrefix("/"), !raw.contains("\0"), !raw.contains("\\") else { throw AppUpdateFailure.archive }
        var value = raw
        if directory && value.hasSuffix("/") { value.removeLast() }
        let parts = value.split(separator: "/", omittingEmptySubsequences: false).map(String.init)
        for part in parts { try AppUpdateDirectory.name(part) }
        return parts
    }
}
