import Foundation
import CryptoKit
import Darwin

/// Descriptor-relative operations for a user-selected skills library. Every
/// ancestor is pinned without following links; resource links are copied as links.
enum SkillLibraryFiles {
    #if DEBUG
    @TaskLocal static var resourceReadObserver: (@Sendable () -> Void)?
    @TaskLocal static var directoryMoveObserver: (@Sendable () throws -> Void)?
    #endif
    static let maximumResourceBytes: Int64 = 1_073_741_824
    final class CopyBudget {
        var remaining = 100_000
        var remainingBytes: Int64
        init(maximumBytes: Int64 = maximumResourceBytes) { remainingBytes = maximumBytes }
    }
    struct Node: Codable, Equatable, Sendable {
        var path: String
        var kind: UInt16
        var mode: UInt16
        var size: Int64
        var digest: String
        var device: Int64
        var inode: UInt64
        var birthSeconds: Int64
        var birthNanoseconds: Int64

        var content: String { "\(path.utf8.count):\(path)|\(kind)|\(mode)|\(size)|\(digest)" }
    }

    /// The caller retains this worker through completion, including cancellation
    /// cleanup. Detached tasks do not inherit actor isolation or task locals.
    static func work<Value: Sendable>(forwardCancellation: Bool = true, checkCancellationAfterCompletion: Bool = true,
                                     _ operation: @escaping @Sendable () throws -> Value) async throws -> Value {
        if forwardCancellation { try Task.checkCancellation() }
        #if DEBUG
        let observer = resourceReadObserver
        let moveObserver = directoryMoveObserver
        #endif
        let worker = Task.detached(priority: .utility) {
            #if DEBUG
            return try $resourceReadObserver.withValue(observer) {
                try $directoryMoveObserver.withValue(moveObserver) { try operation() }
            }
            #else
            return try operation()
            #endif
        }
        let value = try await withTaskCancellationHandler {
            try await worker.value
        } onCancel: {
            if forwardCancellation { worker.cancel() }
        }
        if forwardCancellation && checkCancellationAfterCompletion { try Task.checkCancellation() }
        return value
    }

    static func identityHash(_ directory: Directory) throws -> String {
        let metadata = try inventory(directory, hashingContents: false)
        return hash(Data(metadata.map { node in
            "\(node.content)|\(node.device)|\(node.inode)|\(node.birthSeconds)|\(node.birthNanoseconds)"
        }.joined(separator: "\n").utf8))
    }

    static func prefixHash(_ path: String, in directory: Directory, count: Int64) throws -> String {
        let parts = path.split(separator: "/").map(String.init)
        guard let leaf = parts.last else { throw POSIXError(.EINVAL) }
        var parent = directory
        for component in parts.dropLast() { parent = try Directory(parent: parent, name: component) }
        let fd = openat(parent.descriptor, leaf, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK)
        guard fd >= 0 else { throw Directory.error() }
        defer { Darwin.close(fd) }
        var hasher = SHA256(), bytes = [UInt8](repeating: 0, count: 65_536), remaining = count
        while remaining > 0 {
            let amount = try readChunk(fileDescriptor: fd, into: &bytes)
            guard amount > 0 else { throw POSIXError(.ESTALE) }
            let used = min(Int64(amount), remaining)
            hasher.update(data: bytes.prefix(Int(used)))
            remaining -= used
        }
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }

    final class Directory: @unchecked Sendable {
        let descriptor: Int32
        let root: ValidatedWorkspaceRoot
        var url: URL { root.url }

        init(_ url: URL) throws {
            let opened = try WorkspaceRootValidator.withValidatedDirectoryDescriptor(url) { root, fd in
                let copy = Darwin.dup(fd)
                guard copy >= 0 else { throw POSIXError(.EBADF) }
                _ = fcntl(copy, F_SETFD, FD_CLOEXEC)
                return (root, copy)
            }
            root = opened.0; descriptor = opened.1
        }
        init(parent: Directory, name: String) throws {
            try Self.validate(name)
            let fd = openat(parent.descriptor, name, O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW)
            guard fd >= 0 else { throw Self.error() }
            var info = stat()
            guard fstat(fd, &info) == 0 else { Darwin.close(fd); throw Self.error() }
            descriptor = fd
            root = .init(url: parent.url.appendingPathComponent(name), device: Int64(info.st_dev), inode: UInt64(info.st_ino),
                birthSeconds: Int64(info.st_birthtimespec.tv_sec), birthNanoseconds: Int64(info.st_birthtimespec.tv_nsec))
        }
        deinit { Darwin.close(descriptor) }
        func verifyLocation() throws {
            guard try WorkspaceRootValidator.validatedDirectory(url) == root else { throw POSIXError(.ESTALE) }
        }
        static func validate(_ name: String) throws {
            guard !name.isEmpty, name != ".", name != "..", !name.contains("/"), !name.contains("\0"),
                  name.utf8.count <= 255 else { throw POSIXError(.EINVAL) }
        }
        static func error() -> POSIXError { POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
        func names() throws -> [String] {
            let copy = dup(descriptor)
            guard copy >= 0, let stream = fdopendir(copy) else {
                if copy >= 0 { Darwin.close(copy) }; throw Self.error()
            }
            defer { closedir(stream) }
            rewinddir(stream)
            var names: [String] = []
            while true {
                try Task.checkCancellation()
                errno = 0
                guard let item = readdir(stream) else {
                    if errno != 0 { throw Self.error() }; break
                }
                guard let name = DarwinDirectoryEntry.name(item) else { throw POSIXError(.EIO) }
                if name == "." || name == ".." { continue }
                guard names.count < 100_000 else { throw POSIXError(.EFBIG) }
                try Self.validate(name); names.append(name)
            }
            return names.sorted()
        }
        func info(_ name: String) throws -> stat? {
            try Self.validate(name)
            var info = stat()
            guard fstatat(descriptor, name, &info, AT_SYMLINK_NOFOLLOW) == 0 else {
                if errno == ENOENT { return nil }; throw Self.error()
            }
            return info
        }
        func read(_ name: String, maximum: Int) throws -> Data {
            try Self.validate(name)
            let fd = openat(descriptor, name, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK)
            guard fd >= 0 else { throw Self.error() }
            defer { Darwin.close(fd) }
            var info = stat()
            guard fstat(fd, &info) == 0, info.st_mode & S_IFMT == S_IFREG else { throw POSIXError(.EINVAL) }
            guard info.st_size >= 0, info.st_size <= maximum else { throw POSIXError(.EFBIG) }
            let data = try FileHandle(fileDescriptor: fd, closeOnDealloc: false).read(upToCount: maximum + 1) ?? Data()
            guard data.count <= maximum else { throw POSIXError(.EFBIG) }
            return data
        }
        func writeNew(_ data: Data, name: String, mode: mode_t = 0o600,
                      created: (Node) throws -> Void = { _ in }) throws {
            try Self.validate(name)
            let fd = openat(descriptor, name, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, mode)
            guard fd >= 0 else { throw Self.error() }
            defer { Darwin.close(fd) }
            var opened = stat()
            guard fstat(fd, &opened) == 0 else { throw Self.error() }
            try created(SkillLibraryFiles.node(opened, path: name))
            try FileHandle(fileDescriptor: fd, closeOnDealloc: false).write(contentsOf: data)
            guard fsync(fd) == 0 else { throw Self.error() }
        }
        func replace(_ data: Data, name: String, expected: Data?) throws {
            let staged = ".state-\(UUID()).tmp"
            var owned: Node?
            defer {
                if let owned, let current = try? info(staged), SkillLibraryFiles.sameIdentity(current, owned) {
                    if unlinkat(descriptor, staged, 0) == 0 { _ = fsync(descriptor) }
                }
            }
            try writeNew(data, name: staged) { owned = $0 }
            if let expected {
                guard try read(name, maximum: max(expected.count, data.count) + 1) == expected else { throw POSIXError(.ESTALE) }
            } else { guard try info(name) == nil else { throw POSIXError(.EEXIST) } }
            let result = expected == nil ? renameatx_np(descriptor, staged, descriptor, name, UInt32(RENAME_EXCL))
                : renameat(descriptor, staged, descriptor, name)
            guard result == 0, fsync(descriptor) == 0 else { throw Self.error() }
        }
        func mkdir(_ name: String, mode: mode_t = 0o700) throws -> Directory {
            try Self.validate(name)
            guard mkdirat(descriptor, name, mode) == 0 else { throw Self.error() }
            return try Directory(parent: self, name: name)
        }
        func move(_ name: String, to target: Directory, as label: String) throws {
            try Self.validate(name); try Self.validate(label)
            guard renameatx_np(descriptor, name, target.descriptor, label, UInt32(RENAME_EXCL)) == 0 else { throw Self.error() }
            #if DEBUG
            try SkillLibraryFiles.directoryMoveObserver?()
            #endif
            guard fsync(descriptor) == 0, fsync(target.descriptor) == 0 else { throw Self.error() }
        }
    }

    static func hash(_ data: Data) -> String { SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined() }
    static func isFinderMetadata(_ node: Node) -> Bool {
        node.kind == S_IFREG && node.path.split(separator: "/").last == ".DS_Store"
    }
    // Also normalizes receipts in an interrupted move from an earlier version.
    static func meaningful(_ nodes: [Node]) -> [Node] { nodes.filter { !isFinderMetadata($0) } }
    static func equivalent(_ lhs: [Node], _ rhs: [Node]) -> Bool { meaningful(lhs) == meaningful(rhs) }
    static func contentHash(_ nodes: [Node]) -> String { hash(Data(meaningful(nodes).map(\.content).joined(separator: "\n").utf8)) }
    /// Metadata is never ours to delete. Only recorded directory identities may
    /// remain after removing payload; an unrecorded empty folder is owner data.
    static func metadataOnly(_ directory: Directory, expected: [Node], prefix: String = "") throws -> Bool {
        let recorded = Dictionary(uniqueKeysWithValues: meaningful(expected).map { ($0.path, $0) })
        return try inventory(directory).allSatisfy { node in
            var adjusted = node
            adjusted.path = node.path.isEmpty ? prefix : (prefix.isEmpty ? node.path : prefix + "/" + node.path)
            return node.kind == S_IFDIR && recorded[adjusted.path] == adjusted
        }
    }
    static func removeDirectory(_ name: String, in parent: Directory, opened: Directory, expected: [Node]) throws {
        var pinned = stat()
        guard let root = meaningful(expected).first, fstat(opened.descriptor, &pinned) == 0, sameIdentity(pinned, root),
              let last = try parent.info(name), sameIdentity(last, root) else { throw POSIXError(.ESTALE) }
        if unlinkat(parent.descriptor, name, AT_REMOVEDIR) != 0 {
            guard errno == ENOTEMPTY, try metadataOnly(opened, expected: expected) else { throw POSIXError(.ESTALE) }
        }
        guard fsync(parent.descriptor) == 0 else { throw Directory.error() }
    }
    static func matchesReceipt(_ receipt: String?, directory: Directory, inventory nodes: [Node]) -> Bool {
        guard let receipt else { return false }
        if contentHash(nodes) == receipt { return true }
        // An older scalar receipt cannot be normalized without its original
        // nodes. Recognize only an exact full legacy hash; never infer ownership
        // from a changed tree when that evidence is unavailable.
        guard let legacy = try? inventory(directory, includingLegacyFinderMetadata: true) else { return false }
        return hash(Data(legacy.map(\.content).joined(separator: "\n").utf8)) == receipt
    }
    /// Compare meaningful payload, not the app identity marker or Finder's
    /// regular metadata files. Extra owner resources never prevent adoption.
    static func payload(_ source: [Node], isRepresentedIn owner: [Node]) -> Bool {
        let ownerByPath = Dictionary(uniqueKeysWithValues: owner.map { ($0.path, $0) })
        return source.filter { node in
            !node.path.isEmpty && node.path != ".skill-id"
                && !(node.kind == S_IFREG && node.path.split(separator: "/").last == ".DS_Store")
        }.allSatisfy { node in
            guard let other = ownerByPath[node.path], other.kind == node.kind else { return false }
            return node.kind == S_IFDIR || (node.size == other.size && node.digest == other.digest
                && (node.path == "SKILL.md" || node.mode == other.mode))
        }
    }
    static func availableName(_ preferred: String, occupied: Set<String>) throws -> String {
        try Directory.validate(preferred)
        var candidate = preferred, suffix = 2
        while occupied.contains(candidate) {
            let ending = "-\(suffix)"
            var base = preferred
            while base.utf8.count + ending.utf8.count > 255 { base.removeLast() }
            candidate = base + ending; suffix += 1
        }
        return candidate
    }
    static func archiveName(_ label: String, id: UUID) -> String {
        var base = label
        while base.utf8.count > 200 { base.removeLast() }
        return ".older-\(base)-\(id)"
    }

    static func readChunk(
        fileDescriptor: Int32,
        into buffer: inout [UInt8],
        operation: (Int32, UnsafeMutableRawPointer?, Int) -> Int = Darwin.read
    ) throws -> Int {
        try Task.checkCancellation()
        #if DEBUG
        resourceReadObserver?()
        #endif
        // Transient signals may interrupt reads, but a persistent interruption
        // must not keep synchronous skill hashing/copying busy indefinitely.
        for _ in 0..<128 {
            try Task.checkCancellation()
            let (count, code) = buffer.withUnsafeMutableBytes { bytes in
                let count = operation(fileDescriptor, bytes.baseAddress, bytes.count)
                return (count, errno)
            }
            if count >= 0 { return count }
            if code == EINTR { continue }
            throw POSIXError(POSIXErrorCode(rawValue: code) ?? .EIO)
        }
        throw POSIXError(.EINTR)
    }

    static func inventory(_ directory: Directory, includingLegacyFinderMetadata: Bool = false,
                          hashingContents: Bool = true, maximumBytes: Int64 = maximumResourceBytes) throws -> [Node] {
        try Task.checkCancellation()
        var info = stat()
        guard fstat(directory.descriptor, &info) == 0 else { throw Directory.error() }
        func times(_ info: stat) -> String {
            "\(info.st_mtimespec.tv_sec):\(info.st_mtimespec.tv_nsec)|\(info.st_ctimespec.tv_sec):\(info.st_ctimespec.tv_nsec)"
        }
        var resourceBytes: Int64 = 0
        var result: [Node] = [.init(path: "", kind: UInt16(S_IFDIR), mode: UInt16(info.st_mode & 0o777), size: 0, digest: hashingContents ? "" : times(info),
            device: Int64(info.st_dev), inode: UInt64(info.st_ino), birthSeconds: Int64(info.st_birthtimespec.tv_sec),
            birthNanoseconds: Int64(info.st_birthtimespec.tv_nsec))]
        func scan(_ current: Directory, prefix: String, depth: Int) throws {
            try Task.checkCancellation()
            // Bounds protect metadata memory and recursive stack use. A partial
            // inventory is never accepted or used for publication/deletion.
            guard depth <= 128, result.count <= 100_000 else { throw POSIXError(.EFBIG) }
            for name in try current.names() {
                try Task.checkCancellation()
                guard result.count < 100_000 else { throw POSIXError(.EFBIG) }
                guard let info = try current.info(name) else {
                    if name == ".DS_Store" { continue }; throw POSIXError(.ESTALE)
                }
                if !includingLegacyFinderMetadata, name == ".DS_Store", info.st_mode & S_IFMT == S_IFREG { continue }
                let path = prefix.isEmpty ? name : prefix + "/" + name
                let kind = info.st_mode & S_IFMT
                var digest = "", size = info.st_size
                switch kind {
                case S_IFDIR:
                    size = 0
                    if !hashingContents { digest = times(info) }
                case S_IFREG:
                    guard size >= 0, size <= maximumBytes - resourceBytes else { throw POSIXError(.EFBIG) }
                    resourceBytes += size
                    if !hashingContents {
                        digest = times(info)
                        break
                    }
                    let fd = openat(current.descriptor, name, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK)
                    guard fd >= 0 else { throw Directory.error() }
                    defer { Darwin.close(fd) }
                    var opened = stat()
                    guard fstat(fd, &opened) == 0, opened.st_dev == info.st_dev, opened.st_ino == info.st_ino,
                          opened.st_size == info.st_size else { throw POSIXError(.ESTALE) }
                    var hasher = SHA256(), bytes = [UInt8](repeating: 0, count: 65_536), total: Int64 = 0
                    while true {
                        let count = try readChunk(fileDescriptor: fd, into: &bytes)
                        if count == 0 { break }
                        guard Int64(count) <= size - total else { throw POSIXError(.ESTALE) }
                        hasher.update(data: bytes.prefix(count)); total += Int64(count)
                    }
                    var after = stat()
                    guard fstat(fd, &after) == 0, total == size,
                          after.st_mtimespec.tv_sec == opened.st_mtimespec.tv_sec,
                          after.st_mtimespec.tv_nsec == opened.st_mtimespec.tv_nsec,
                          after.st_ctimespec.tv_sec == opened.st_ctimespec.tv_sec,
                          after.st_ctimespec.tv_nsec == opened.st_ctimespec.tv_nsec else { throw POSIXError(.ESTALE) }
                    digest = hasher.finalize().map { String(format: "%02x", $0) }.joined()
                case S_IFLNK:
                    var bytes = [UInt8](repeating: 0, count: Int(PATH_MAX) + 1)
                    let count = readlinkat(current.descriptor, name, &bytes, bytes.count)
                    guard count >= 0, count < bytes.count else { throw Directory.error() }
                    digest = Data(bytes.prefix(count)).base64EncodedString(); size = Int64(count)
                default: throw POSIXError(.ENOTSUP)
                }
                result.append(.init(path: path, kind: UInt16(kind), mode: UInt16(info.st_mode & 0o777), size: Int64(size), digest: digest,
                    device: Int64(info.st_dev), inode: UInt64(info.st_ino), birthSeconds: Int64(info.st_birthtimespec.tv_sec),
                    birthNanoseconds: Int64(info.st_birthtimespec.tv_nsec)))
                if kind == S_IFDIR { try scan(Directory(parent: current, name: name), prefix: path, depth: depth + 1) }
            }
        }
        try scan(directory, prefix: "", depth: 0)
        return result
    }

    static func node(_ info: stat, path: String) -> Node {
        .init(path: path, kind: UInt16(info.st_mode & S_IFMT), mode: UInt16(info.st_mode & 0o777), size: 0, digest: "",
            device: Int64(info.st_dev), inode: UInt64(info.st_ino), birthSeconds: Int64(info.st_birthtimespec.tv_sec),
            birthNanoseconds: Int64(info.st_birthtimespec.tv_nsec))
    }

    static func copy(_ source: Directory, to target: Directory, excludingNames: Set<String> = [], prefix: String = "", budget: CopyBudget? = nil,
                     created: (Node) throws -> Void = { _ in }) throws {
        try Task.checkCancellation()
        guard prefix.split(separator: "/").count <= 128 else { throw POSIXError(.EFBIG) }
        let budget = budget ?? CopyBudget()
        var rootInfo = stat()
        guard fstat(source.descriptor, &rootInfo) == 0 else { throw Directory.error() }
        for name in try source.names() where !excludingNames.contains(name) {
            try Task.checkCancellation()
            guard let info = try source.info(name) else {
                if name == ".DS_Store" { continue }; throw POSIXError(.ESTALE)
            }
            if name == ".DS_Store", info.st_mode & S_IFMT == S_IFREG { continue }
            guard budget.remaining > 0 else { throw POSIXError(.EFBIG) }
            budget.remaining -= 1
            let path = prefix.isEmpty ? name : prefix + "/" + name
            switch info.st_mode & S_IFMT {
            case S_IFDIR:
                let child = try target.mkdir(name)
                try created(node(try target.info(name)!, path: path))
                try copy(Directory(parent: source, name: name), to: child, prefix: path, budget: budget, created: created)
                guard fchmod(child.descriptor, info.st_mode & 0o777) == 0 else { throw Directory.error() }
            case S_IFREG:
                guard info.st_size >= 0, info.st_size <= budget.remainingBytes else { throw POSIXError(.EFBIG) }
                budget.remainingBytes -= info.st_size
                let input = openat(source.descriptor, name, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK)
                guard input >= 0 else { throw Directory.error() }
                defer { Darwin.close(input) }
                let output = openat(target.descriptor, name, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0o600)
                guard output >= 0 else { throw Directory.error() }
                defer { Darwin.close(output) }
                try created(node(try target.info(name)!, path: path))
                // Sequential writes make an interrupted owned file verifiable
                // against a prefix of the unchanged source during recovery.
                var buffer = [UInt8](repeating: 0, count: 65_536)
                var total: Int64 = 0
                while true {
                    let count = try readChunk(fileDescriptor: input, into: &buffer)
                    if count == 0 { break }
                    guard Int64(count) <= info.st_size - total else { throw POSIXError(.ESTALE) }
                    try FileHandle(fileDescriptor: output, closeOnDealloc: false).write(contentsOf: Data(buffer.prefix(count)))
                    total += Int64(count)
                }
                guard total == info.st_size else { throw POSIXError(.ESTALE) }
                guard fcopyfile(input, output, nil, copyfile_flags_t(COPYFILE_XATTR)) == 0,
                      fchmod(output, info.st_mode & 0o777) == 0, fsync(output) == 0 else { throw Directory.error() }
            case S_IFLNK:
                var bytes = [CChar](repeating: 0, count: Int(PATH_MAX) + 1)
                let count = readlinkat(source.descriptor, name, &bytes, bytes.count - 1)
                guard count >= 0, count < bytes.count - 1 else { throw Directory.error() }
                bytes[count] = 0
                guard symlinkat(bytes, target.descriptor, name) == 0 else { throw Directory.error() }
                try created(node(try target.info(name)!, path: path))
            default: throw POSIXError(.ENOTSUP)
            }
        }
        guard fcopyfile(source.descriptor, target.descriptor, nil, copyfile_flags_t(COPYFILE_XATTR)) == 0,
              fchmod(target.descriptor, rootInfo.st_mode & 0o777) == 0,
              fsync(target.descriptor) == 0 else { throw Directory.error() }
    }

    /// The caller has already moved this exact directory into its private
    /// transaction staging area. Never follow a resource link while removing it.
    static func sameIdentity(_ info: stat, _ node: Node) -> Bool {
        Int64(info.st_dev) == node.device && UInt64(info.st_ino) == node.inode
            && Int64(info.st_birthtimespec.tv_sec) == node.birthSeconds && Int64(info.st_birthtimespec.tv_nsec) == node.birthNanoseconds
    }

    private static func verifies(_ expected: Node, name: String, in directory: Directory) throws -> Bool {
        guard let info = try directory.info(name), sameIdentity(info, expected),
              UInt16(info.st_mode & S_IFMT) == expected.kind, UInt16(info.st_mode & 0o777) == expected.mode else { return false }
        if expected.kind == S_IFLNK {
            var bytes = [UInt8](repeating: 0, count: Int(PATH_MAX) + 1)
            let count = readlinkat(directory.descriptor, name, &bytes, bytes.count)
            return count >= 0 && count < bytes.count && Data(bytes.prefix(count)).base64EncodedString() == expected.digest
        }
        let fd = openat(directory.descriptor, name, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK)
        guard fd >= 0 else { throw Directory.error() }
        defer { Darwin.close(fd) }
        var before = stat(), after = stat()
        guard fstat(fd, &before) == 0, sameIdentity(before, expected), before.st_size == expected.size else { return false }
        var hasher = SHA256(), bytes = [UInt8](repeating: 0, count: 65_536)
        while true {
            let count = try readChunk(fileDescriptor: fd, into: &bytes)
            if count == 0 { break }
            hasher.update(data: bytes.prefix(count))
        }
        return fstat(fd, &after) == 0 && before.st_size == after.st_size
            && before.st_mtimespec.tv_sec == after.st_mtimespec.tv_sec && before.st_mtimespec.tv_nsec == after.st_mtimespec.tv_nsec
            && before.st_ctimespec.tv_sec == after.st_ctimespec.tv_sec && before.st_ctimespec.tv_nsec == after.st_ctimespec.tv_nsec
            && hasher.finalize().map { String(format: "%02x", $0) }.joined() == expected.digest
    }

    static func removeContents(_ directory: Directory, expected: [Node]) throws {
        let expected = meaningful(expected)
        let recorded = Dictionary(uniqueKeysWithValues: expected.map { ($0.path, $0) })
        guard try inventory(directory).allSatisfy({ recorded[$0.path] == $0 }) else { throw POSIXError(.ESTALE) }
        func remove(_ current: Directory, prefix: String) throws {
            let children = expected.filter {
                $0.path.hasPrefix(prefix) && !$0.path.dropFirst(prefix.count).isEmpty
                    && !$0.path.dropFirst(prefix.count).contains("/")
            }
            for child in children {
                let name = String(child.path.dropFirst(prefix.count))
                guard let info = try current.info(name) else { continue }
                guard sameIdentity(info, child) else { throw POSIXError(.ESTALE) }
                if child.kind == S_IFDIR {
                    let opened = try Directory(parent: current, name: name)
                    var openedInfo = stat()
                    guard fstat(opened.descriptor, &openedInfo) == 0, sameIdentity(openedInfo, child) else { throw POSIXError(.ESTALE) }
                    try remove(opened, prefix: child.path + "/")
                    guard let remaining = try current.info(name), sameIdentity(remaining, child) else { throw POSIXError(.ESTALE) }
                    if unlinkat(current.descriptor, name, AT_REMOVEDIR) != 0 {
                        guard errno == ENOTEMPTY, try metadataOnly(opened, expected: expected, prefix: child.path) else { throw POSIXError(.ESTALE) }
                    }
                } else {
                    guard try verifies(child, name: name, in: current), let last = try current.info(name), sameIdentity(last, child) else { throw POSIXError(.ESTALE) }
                    guard unlinkat(current.descriptor, name, 0) == 0 else { throw Directory.error() }
                }
            }
            guard fsync(current.descriptor) == 0 else { throw Directory.error() }
        }
        try remove(directory, prefix: "")
    }

    static func createDirectory(_ url: URL) throws {
        let normalized = WorkspaceRootValidator.normalizedURL(url)
        let parts = normalized.pathComponents.dropFirst()
        guard url.isFileURL, normalized.path.hasPrefix("/"), parts.count <= WorkspacePathPolicy.maximumPathComponents else { throw POSIXError(.EINVAL) }
        var directory = try Directory(URL(fileURLWithPath: "/", isDirectory: true))
        for part in parts {
            try directory.verifyLocation()
            if try directory.info(part) == nil { directory = try directory.mkdir(part) }
            else { directory = try Directory(parent: directory, name: part) }
        }
        try directory.verifyLocation()
    }
}

/// Location and transaction records live outside both the old and selected
/// folders. A recorded selection is the commit point; recovery infers every
/// rename by identity, including a crash before its next journal write.
final class SkillLibraryLocationStore: @unchecked Sendable {
    struct IdenticalCopy: Sendable {
        let source: URL
        let owner: URL
        let expected: [SkillLibraryFiles.Node]
    }
    struct RetiredCopy: Codable, Sendable {
        let sourceName: String
        let sourceParent: Root
        let original: [SkillLibraryFiles.Node]
        let owner: Root
    }
    struct Selection: Codable, Sendable {
        let version: Int
        let current: String
        let previous: String
        let transaction: UUID
        let currentRoot: Root
        let previousRoot: Root
    }
    struct Root: Codable, Sendable {
        let path: String
        let device: Int64
        let inode: UInt64
        let birthSeconds: Int64
        let birthNanoseconds: Int64
        init(_ value: ValidatedWorkspaceRoot) {
            path = value.url.path; device = value.device; inode = value.inode
            birthSeconds = value.birthSeconds; birthNanoseconds = value.birthNanoseconds
        }
        func open() throws -> SkillLibraryFiles.Directory {
            let directory = try SkillLibraryFiles.Directory(URL(fileURLWithPath: path))
            guard directory.root.device == device, directory.root.inode == inode,
                  directory.root.birthSeconds == birthSeconds, directory.root.birthNanoseconds == birthNanoseconds else {
                throw POSIXError(.ESTALE)
            }
            return directory
        }
    }
    struct Move: Codable, Sendable {
        let sourceName: String
        let sourceParent: Root
        let targetName: String
        let original: [SkillLibraryFiles.Node]
        var created: [SkillLibraryFiles.Node] = []
        var copied: [SkillLibraryFiles.Node]?
    }
    struct Journal: Codable, Sendable {
        let version: Int
        let id: UUID
        let source: Root
        let target: Root
        let stageName: String
        var stage: Root?
        var moves: [Move]
        let retiredCopies: [RetiredCopy]?
        let targetStateBefore: Data?
        let targetStateAfter: Data
        let selectionBefore: Data?
    }
    struct Resolution: Sendable {
        let root: URL
        let unavailable: String?
        let hasSelection: Bool
    }

    let directoryURL: URL
    private let checkpoint: @Sendable (String) throws -> Void
    private let selectionName = "selection.json", journalName = "move.json"
    private let preservedName = "preserved.json"
    private static let maximumJournalBytes = 16 * 1_024 * 1_024

    init(directoryURL: URL, checkpoint: @escaping @Sendable (String) throws -> Void = { _ in }) {
        self.directoryURL = directoryURL; self.checkpoint = checkpoint
    }

    private func metadata() throws -> SkillLibraryFiles.Directory {
        try SkillLibraryFiles.createDirectory(directoryURL)
        return try SkillLibraryFiles.Directory(directoryURL)
    }
    private func optional(_ name: String, in directory: SkillLibraryFiles.Directory, maximum: Int) throws -> Data? {
        guard try directory.info(name) != nil else { return nil }
        return try directory.read(name, maximum: maximum)
    }
    func preservedPaths() throws -> [String] {
        let control = try metadata()
        guard let data = try optional(preservedName, in: control, maximum: 64 * 1_024) else { return [] }
        let paths = try JSONDecoder().decode([String].self, from: data)
        guard paths.count <= 128, paths.allSatisfy({ $0.hasPrefix("/") && !$0.contains("\0") }) else { throw POSIXError(.EINVAL) }
        return paths.filter { FileManager.default.fileExists(atPath: $0) }
    }
    private func remember(_ url: URL) throws {
        let control = try metadata()
        let old = try optional(preservedName, in: control, maximum: 64 * 1_024)
        var paths = try preservedPaths()
        if !paths.contains(url.path) { paths.append(url.path) }
        let data = try encode(paths.sorted())
        guard paths.count <= 128, data.count <= 64 * 1_024 else { throw POSIXError(.EFBIG) }
        try control.replace(data, name: preservedName, expected: old)
    }
    private func selection(_ data: Data?) throws -> Selection? {
        guard let data else { return nil }
        let value = try JSONDecoder().decode(Selection.self, from: data)
        guard value.version == 1, value.current.hasPrefix("/"), value.previous.hasPrefix("/"),
              !value.current.contains("\0"), !value.previous.contains("\0"),
              value.current == value.currentRoot.path, value.previous == value.previousRoot.path else { throw POSIXError(.EINVAL) }
        return value
    }
    func resolve(defaultRoot: URL) throws -> Resolution {
        let directory = try metadata()
        guard let chosen = try selection(optional(selectionName, in: directory, maximum: 64 * 1_024)) else {
            return .init(root: defaultRoot, unavailable: nil, hasSelection: false)
        }
        if let available = try? chosen.currentRoot.open() {
            return .init(root: available.url, unavailable: nil, hasSelection: true)
        }
        if let available = try? chosen.previousRoot.open() { return .init(root: available.url, unavailable: chosen.current, hasSelection: true) }
        return .init(root: defaultRoot, unavailable: chosen.current, hasSelection: true)
    }
    private func encode<T: Encodable>(_ value: T) throws -> Data {
        let encoder = JSONEncoder(); encoder.outputFormatting = [.sortedKeys]
        let data = try encoder.encode(value)
        guard data.count <= Self.maximumJournalBytes else { throw POSIXError(.EFBIG) }
        return data
    }
    private func save(_ journal: Journal, in directory: SkillLibraryFiles.Directory) throws {
        let previous = try optional(journalName, in: directory, maximum: Self.maximumJournalBytes)
        try directory.replace(encode(journal), name: journalName, expected: previous)
    }
    private func sameRoot(_ directory: SkillLibraryFiles.Directory, _ other: SkillLibraryFiles.Directory) -> Bool {
        directory.root.device == other.root.device && directory.root.inode == other.root.inode
    }
    private func contains(_ parent: String, _ child: String) -> Bool { child == parent || child.hasPrefix(parent + "/") }

    func validateTarget(from sourceURL: URL, to targetURL: URL) throws {
        let control = try metadata(), source = try SkillLibraryFiles.Directory(sourceURL), target = try SkillLibraryFiles.Directory(targetURL)
        guard !sameRoot(source, target), !contains(source.url.path, target.url.path), !contains(target.url.path, source.url.path),
              !contains(source.url.path, control.url.path), !contains(target.url.path, control.url.path) else { throw POSIXError(.EINVAL) }
    }

    /// Verified copies commit before unchanged sources are removed, on every
    /// volume. The complete old library remains usable until selection cutover.
    func move(from sourceURL: URL, to targetURL: URL, labels: [String], targetLabels: [String: String]? = nil,
              sourceStateBefore: Data?, targetStateBefore: Data?, targetState: Data,
              identicalCopies: [IdenticalCopy] = []) throws -> Bool {
        try recover()
        try validateTarget(from: sourceURL, to: targetURL)
        let control = try metadata(), source = try SkillLibraryFiles.Directory(sourceURL), target = try SkillLibraryFiles.Directory(targetURL)
        guard !sameRoot(source, target), !contains(source.url.path, target.url.path), !contains(target.url.path, source.url.path),
              !contains(source.url.path, control.url.path), !contains(target.url.path, control.url.path) else { throw POSIXError(.EINVAL) }
        guard try control.info(journalName) == nil else { throw POSIXError(.EBUSY) }
        guard try optional(AppSkillLibrary.stateFilename, in: source, maximum: AppSkillLibrary.maximumStateBytes) == sourceStateBefore,
              try optional(AppSkillLibrary.stateFilename, in: target, maximum: AppSkillLibrary.maximumStateBytes) == targetStateBefore else {
            throw POSIXError(.ESTALE)
        }
        let id = UUID()
        var occupied = Set(try target.names())
        let moves = try labels.sorted().map { label -> Move in
            let components = label.split(separator: "/", omittingEmptySubsequences: false).map(String.init)
            guard !components.isEmpty, components.count <= 128 else { throw POSIXError(.EINVAL) }
            var parent = source
            for component in components.dropLast() { parent = try SkillLibraryFiles.Directory(parent: parent, name: component) }
            let leaf = components.last!
            try SkillLibraryFiles.Directory.validate(leaf)
            let original = try SkillLibraryFiles.inventory(SkillLibraryFiles.Directory(parent: parent, name: leaf))
            let name: String
            if targetLabels != nil {
                name = targetLabels?[label] ?? leaf
                try SkillLibraryFiles.Directory.validate(name)
                guard !occupied.contains(name) else { throw POSIXError(.EEXIST) }
            } else {
                name = try SkillLibraryFiles.availableName(leaf, occupied: occupied)
            }
            occupied.insert(name)
            return .init(sourceName: leaf, sourceParent: Root(parent.root), targetName: name, original: original)
        }
        let retired = try identicalCopies.map { item -> RetiredCopy in
            let parent = try SkillLibraryFiles.Directory(item.source.deletingLastPathComponent())
            let copy = try SkillLibraryFiles.Directory(parent: parent, name: item.source.lastPathComponent)
            let owner = try SkillLibraryFiles.Directory(item.owner)
            guard contains(source.url.path, copy.url.path), copy.url != source.url,
                  contains(target.url.path, owner.url.path), owner.url != target.url,
                  try SkillLibraryFiles.inventory(copy) == item.expected,
                  SkillLibraryFiles.payload(item.expected, isRepresentedIn: try SkillLibraryFiles.inventory(owner)) else { throw POSIXError(.ESTALE) }
            return .init(sourceName: item.source.lastPathComponent, sourceParent: Root(parent.root), original: item.expected, owner: Root(owner.root))
        }
        var journal = Journal(version: 1, id: id, source: Root(source.root), target: Root(target.root),
            stageName: ".library-move-\(id)", moves: moves, retiredCopies: retired,
            targetStateBefore: targetStateBefore,
            targetStateAfter: targetState, selectionBefore: try optional(selectionName, in: control, maximum: 64 * 1_024))
        try save(journal, in: control)
        let stage = try target.mkdir(journal.stageName)
        journal.stage = Root(stage.root); try save(journal, in: control)
        try checkpoint("staged")
        for index in journal.moves.indices {
            let item = journal.moves[index]
            let sourceParent = try item.sourceParent.open()
            let original = try SkillLibraryFiles.Directory(parent: sourceParent, name: item.sourceName)
            guard try SkillLibraryFiles.equivalent(SkillLibraryFiles.inventory(original), item.original) else { throw POSIXError(.ESTALE) }
            do {
                let copy = try stage.mkdir(item.targetName)
                journal.moves[index].created = [SkillLibraryFiles.node(try stage.info(item.targetName)!, path: "")]
                try save(journal, in: control)
                try SkillLibraryFiles.copy(original, to: copy) { node in
                    journal.moves[index].created.append(node)
                    try save(journal, in: control)
                    try checkpoint("copy-created-\(index)-\(node.path)")
                }
                let inventory = try SkillLibraryFiles.inventory(copy)
                guard SkillLibraryFiles.contentHash(inventory) == SkillLibraryFiles.contentHash(item.original),
                      try SkillLibraryFiles.equivalent(SkillLibraryFiles.inventory(original), item.original) else { throw POSIXError(.ESTALE) }
                journal.moves[index].copied = inventory; try save(journal, in: control)
            }
            try checkpoint("before-publish-\(index)")
            try stage.move(item.targetName, to: target, as: item.targetName)
            try checkpoint("published-\(index)")
        }
        try target.replace(targetState, name: AppSkillLibrary.stateFilename, expected: journal.targetStateBefore)
        try checkpoint("state-written")
        guard try optional(AppSkillLibrary.stateFilename, in: source, maximum: AppSkillLibrary.maximumStateBytes) == sourceStateBefore,
              try optional(AppSkillLibrary.stateFilename, in: target, maximum: AppSkillLibrary.maximumStateBytes) == targetState else {
            throw POSIXError(.ESTALE)
        }
        try source.verifyLocation(); try target.verifyLocation(); try control.verifyLocation()
        for item in journal.moves { _ = try item.sourceParent.open() }
        for item in journal.retiredCopies ?? [] {
            let parent = try item.sourceParent.open()
            guard try SkillLibraryFiles.equivalent(SkillLibraryFiles.inventory(SkillLibraryFiles.Directory(parent: parent, name: item.sourceName)), item.original) else { throw POSIXError(.ESTALE) }
            _ = try item.owner.open()
        }
        let selection = Selection(version: 1, current: target.url.path, previous: source.url.path, transaction: id,
                                  currentRoot: Root(target.root), previousRoot: Root(source.root))
        try control.replace(encode(selection), name: selectionName, expected: journal.selectionBefore)
        try checkpoint("choice-written")
        let complete = try finish(journal, source: source, target: target, stage: stage)
        try clearJournal(in: control)
        return complete
    }

    @discardableResult
    func recover() throws -> Bool {
        let control = try metadata()
        guard let data = try optional(journalName, in: control, maximum: Self.maximumJournalBytes) else { return true }
        let journal = try JSONDecoder().decode(Journal.self, from: data)
        guard journal.version == 1, journal.stageName == ".library-move-\(journal.id)" else { throw POSIXError(.EINVAL) }
        let chosen = try selection(optional(selectionName, in: control, maximum: 64 * 1_024))
        let committed = chosen?.transaction == journal.id && chosen?.current == journal.target.path
        let source = try journal.source.open(), target = try journal.target.open()
        let stage: SkillLibraryFiles.Directory?
        if let expected = journal.stage, try target.info(journal.stageName) != nil { stage = try expected.open() }
        else { stage = nil }
        if committed {
            let complete = try finish(journal, source: source, target: target, stage: stage)
            try clearJournal(in: control)
            return complete
        }
        var complete = true
        let current = try optional(AppSkillLibrary.stateFilename, in: target, maximum: AppSkillLibrary.maximumStateBytes)
        if let current, current == journal.targetStateAfter {
            if let before = journal.targetStateBefore { try target.replace(before, name: AppSkillLibrary.stateFilename, expected: current) }
            else { guard unlinkat(target.descriptor, AppSkillLibrary.stateFilename, 0) == 0 else { throw SkillLibraryFiles.Directory.error() } }
        } else if current != journal.targetStateBefore {
            try remember(target.url.appendingPathComponent(AppSkillLibrary.stateFilename)); complete = false
        }
        for item in journal.moves {
            if let copied = item.copied {
                do { try removeCopy(item.targetName, in: target, expected: copied) }
                catch let error as POSIXError where error.code == .ESTALE {
                    try remember(target.url.appendingPathComponent(item.targetName)); complete = false
                }
            }
        }
        if let stage {
            do { try cleanStage(journal, stage: stage, target: target) }
            catch let error as POSIXError where error.code == .ESTALE {
                // A crash between creation and its receipt, or an owner edit,
                // cannot authorize deletion. Park it out of the active library
                // namespace and resolve rollback so later moves remain usable.
                guard let actual = try target.info(journal.stageName), actual.st_ino == stage.root.inode else { throw error }
                let label = ".library-recovered-\(journal.id)"
                try target.move(journal.stageName, to: target, as: label)
                try remember(target.url.appendingPathComponent(label))
                complete = false
            }
        }
        try clearJournal(in: control)
        return complete
    }

    private func removeCopy(_ name: String, in parent: SkillLibraryFiles.Directory, expected: [SkillLibraryFiles.Node]) throws {
        guard try parent.info(name) != nil else { return }
        let child = try SkillLibraryFiles.Directory(parent: parent, name: name)
        // Missing entries are an interrupted cleanup; changed or new entries
        // are owner data and stop cleanup without deleting them.
        let byPath = Dictionary(uniqueKeysWithValues: SkillLibraryFiles.meaningful(expected).map { ($0.path, $0) })
        guard try SkillLibraryFiles.inventory(child).allSatisfy({ byPath[$0.path] == $0 }) else { throw POSIXError(.ESTALE) }
        try SkillLibraryFiles.removeContents(child, expected: expected)
        try SkillLibraryFiles.removeDirectory(name, in: parent, opened: child, expected: expected)
    }
    private func cleanStage(_ journal: Journal, stage: SkillLibraryFiles.Directory, target: SkillLibraryFiles.Directory) throws {
        var pinned = stat()
        guard fstat(stage.descriptor, &pinned) == 0 else { throw SkillLibraryFiles.Directory.error() }
        var remaining = [SkillLibraryFiles.node(pinned, path: "")]
        for name in try stage.names() {
            if name == ".DS_Store" {
                let info = try stage.info(name)
                if info == nil || info!.st_mode & S_IFMT == S_IFREG { continue }
            }
            guard let item = journal.moves.first(where: { $0.targetName == name }) else { throw POSIXError(.ESTALE) }
            let nodes: [SkillLibraryFiles.Node]
            if let copied = item.copied { try removeCopy(name, in: stage, expected: copied); nodes = copied }
            else { nodes = try removePartial(item, in: stage) }
            remaining += SkillLibraryFiles.meaningful(nodes).map { node in
                var node = node; node.path = node.path.isEmpty ? name : name + "/" + node.path; return node
            }
        }
        try SkillLibraryFiles.removeDirectory(journal.stageName, in: target, opened: stage, expected: remaining)
        try checkpoint("stage-removed")
    }
    private func finish(_ journal: Journal, source: SkillLibraryFiles.Directory, target: SkillLibraryFiles.Directory,
                        stage: SkillLibraryFiles.Directory?) throws -> Bool {
        try checkpoint("before-cleanup")
        var complete = true
        for item in journal.moves {
            if try !cleanupOriginal(item.sourceName, parent: item.sourceParent, original: item.original, transaction: journal.id) { complete = false }
        }
        for item in journal.retiredCopies ?? [] {
            let inventory = (try? item.owner.open()).flatMap { try? SkillLibraryFiles.inventory($0) }
            guard inventory.map({ SkillLibraryFiles.payload(item.original, isRepresentedIn: $0) }) == true else {
                if try !preserveOriginal(item, transaction: journal.id) { complete = false }
                continue
            }
            if try !cleanupOriginal(item.sourceName, parent: item.sourceParent, original: item.original, transaction: journal.id) { complete = false }
        }
        if let stage { try cleanStage(journal, stage: stage, target: target) }
        return complete
    }

    private func preserveOriginal(_ item: RetiredCopy, transaction: UUID) throws -> Bool {
        let parent = try item.sourceParent.open()
        let quarantined = ".moved-\(transaction)-\(item.original[0].inode)"
        var name = item.sourceName
        if try parent.info(quarantined) != nil {
            if try parent.info(name) == nil { try parent.move(quarantined, to: parent, as: name) }
            else { name = quarantined }
        } else if try parent.info(name) == nil { return true }
        try remember(parent.url.appendingPathComponent(name))
        return false
    }

    private func cleanupOriginal(_ sourceName: String, parent root: Root, original expected: [SkillLibraryFiles.Node], transaction: UUID) throws -> Bool {
            let expected = SkillLibraryFiles.meaningful(expected)
            let parent = try root.open()
            // Quarantine the exact source entry before recursive cleanup. A new
            // folder created at its former name is outside this transaction.
            let name = ".moved-\(transaction)-\(expected[0].inode)"
            if try parent.info(name) == nil {
                guard try parent.info(sourceName) != nil else { return true }
                let original = try SkillLibraryFiles.Directory(parent: parent, name: sourceName)
                if try SkillLibraryFiles.metadataOnly(original, expected: expected) { return true }
                guard try SkillLibraryFiles.equivalent(SkillLibraryFiles.inventory(original), expected) else {
                    try remember(parent.url.appendingPathComponent(sourceName)); return false
                }
                try parent.move(sourceName, to: parent, as: name)
                try checkpoint("source-quarantined")
            }
            do { try removeCopy(name, in: parent, expected: expected) }
            catch let error as POSIXError where error.code == .ESTALE {
                // Keep owner additions/edits at their familiar path when free.
                // They are resolved preservation, rather than a retry loop.
                var keptName = name
                if try parent.info(sourceName) == nil {
                    try parent.move(name, to: parent, as: sourceName); keptName = sourceName
                }
                try remember(parent.url.appendingPathComponent(keptName))
                return false
            }
            // Finder files stay at their familiar path, without publishing a
            // second skill or turning successful cleanup into a warning.
            if try parent.info(name) != nil, try parent.info(sourceName) == nil {
                try parent.move(name, to: parent, as: sourceName)
            }
            return true
    }

    private func removePartial(_ item: Move, in stage: SkillLibraryFiles.Directory) throws -> [SkillLibraryFiles.Node] {
        let copy = try SkillLibraryFiles.Directory(parent: stage, name: item.targetName)
        let parent = try item.sourceParent.open(), source = try SkillLibraryFiles.Directory(parent: parent, name: item.sourceName)
        guard try SkillLibraryFiles.equivalent(SkillLibraryFiles.inventory(source), item.original) else { throw POSIXError(.ESTALE) }
        let owned = Dictionary(uniqueKeysWithValues: SkillLibraryFiles.meaningful(item.created).map { ($0.path, $0) })
        let originals = Dictionary(uniqueKeysWithValues: SkillLibraryFiles.meaningful(item.original).map { ($0.path, $0) })
        let verified = try SkillLibraryFiles.inventory(copy)
        for node in verified {
            guard let recorded = owned[node.path], let original = originals[node.path],
                  node.device == recorded.device, node.inode == recorded.inode,
                  node.birthSeconds == recorded.birthSeconds, node.birthNanoseconds == recorded.birthNanoseconds,
                  node.kind == original.kind else { throw POSIXError(.ESTALE) }
            if node.kind == S_IFLNK { guard node.digest == original.digest else { throw POSIXError(.ESTALE) } }
            if node.kind == S_IFREG {
                guard node.size <= original.size, try isPrefix(node.path, copy: copy, source: source) else { throw POSIXError(.ESTALE) }
            }
        }
        try SkillLibraryFiles.removeContents(copy, expected: verified)
        try SkillLibraryFiles.removeDirectory(item.targetName, in: stage, opened: copy, expected: verified)
        return verified
    }

    private func isPrefix(_ path: String, copy: SkillLibraryFiles.Directory, source: SkillLibraryFiles.Directory) throws -> Bool {
        let components = path.split(separator: "/").map(String.init)
        var left = copy, right = source
        for component in components.dropLast() {
            left = try .init(parent: left, name: component); right = try .init(parent: right, name: component)
        }
        let name = components.last!
        let a = openat(left.descriptor, name, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK)
        guard a >= 0 else { throw SkillLibraryFiles.Directory.error() }
        defer { Darwin.close(a) }
        let b = openat(right.descriptor, name, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK)
        guard b >= 0 else { throw SkillLibraryFiles.Directory.error() }
        defer { Darwin.close(b) }
        let input = FileHandle(fileDescriptor: a, closeOnDealloc: false), original = FileHandle(fileDescriptor: b, closeOnDealloc: false)
        while let bytes = try input.read(upToCount: 65_536), !bytes.isEmpty {
            guard try original.read(upToCount: bytes.count) == bytes else { return false }
        }
        return true
    }
    private func clearJournal(in directory: SkillLibraryFiles.Directory) throws {
        guard unlinkat(directory.descriptor, journalName, 0) == 0, fsync(directory.descriptor) == 0 else {
            throw SkillLibraryFiles.Directory.error()
        }
    }
}
