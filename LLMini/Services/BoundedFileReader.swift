import Foundation
import Darwin
import CryptoKit

struct RegularFileIdentity: Hashable, Codable, Sendable {
    let device: Int64
    let inode: UInt64
    let size: Int64
    let modificationSeconds: Int64
    let modificationNanoseconds: Int64
    let changeSeconds: Int64
    let changeNanoseconds: Int64

    /// Compare device, inode, size and modification time for content identity.
    /// Ignore ctime: metadata-only changes, including provenance attributes and
    /// Finder tags, can change it without changing the bytes.
    func matchesContents(of other: RegularFileIdentity) -> Bool {
        device == other.device
            && inode == other.inode
            && size == other.size
            && modificationSeconds == other.modificationSeconds
            && modificationNanoseconds == other.modificationNanoseconds
    }
}

struct BoundedFileSnapshot: Sendable {
    let data: Data
    let isTruncated: Bool
    let identity: RegularFileIdentity
}

struct BoundedLineSnapshot: Sendable {
    let data: Data
    let startLine: Int
    let endLine: Int?
    let hasMore: Bool
    let reachedStartLine: Bool
    let scanLimitReached: Bool
    let lastObservedLine: Int
    let identity: RegularFileIdentity
    let startByteColumn: Int
    let nextByteColumn: Int
    /// Byte offset of the first unread byte; a later page starts here.
    let nextOffset: Int64
    let continuation: String?
    /// How many lines the whole file has, when the reader was asked to count
    /// them and the file ends within the scan limit; nil otherwise.
    var totalLines: Int? = nil
}

enum BoundedFileReader {
    /// Position receipts bind offset, line and byte-column to one descriptor
    /// revision. Same-process MACs avoid rescans; persisted receipts are checked
    /// against actual file positions after a process/session change.
    private struct LineCursor: Codable {
        let version: Int
        let identity: RegularFileIdentity
        let offset: Int64
        let line: Int
        let column: Int
        let requestedLine: Int
    }
    /// A new process has a fresh fast-path key. Persisted receipts remain
    /// usable: an unfamiliar MAC requires a descriptor-bound position rescan.
    struct CursorSession: Sendable { let key = SymmetricKey(size: .bits256) }
    @TaskLocal static var cursorSession = CursorSession()
    private static func encodeCursor(_ cursor: LineCursor) throws -> String {
        let bytes = try JSONEncoder().encode(cursor)
        let mac = HMAC<SHA256>.authenticationCode(for: bytes, using: cursorSession.key)
        return bytes.base64EncodedString() + "." + Data(mac).base64EncodedString()
    }
    private static func decodeCursor(_ text: String, identity: RegularFileIdentity, descriptor: Int32) throws -> LineCursor {
        guard text.utf8.count <= 2_048 else { throw POSIXError(.EINVAL) }
        let parts = text.split(separator: ".", omittingEmptySubsequences: false)
        guard parts.count == 2, let bytes = Data(base64Encoded: String(parts[0])),
              let mac = Data(base64Encoded: String(parts[1])), mac.count == SHA256.byteCount,
              let cursor = try? JSONDecoder().decode(LineCursor.self, from: bytes),
              (1...2).contains(cursor.version), cursor.identity == identity,
              cursor.offset >= 0, cursor.offset < identity.size,
              cursor.line > 0, cursor.column > 0, cursor.requestedLine >= cursor.line else {
            throw invalidCursor()
        }
        if !HMAC<SHA256>.isValidAuthenticationCode(mac, authenticating: bytes, using: cursorSession.key) {
            // A receipt carries position, never authority. On Resume/restart,
            // verify every line/byte-column against the opened workspace file
            // before trusting its offset. Newly issued receipts use this key.
            var offset: Int64 = 0, line = 1, column = 1
            while offset < cursor.offset {
                try Task.checkCancellation()
                var buffer = [UInt8](repeating: 0, count: Int(min(64 * 1_024, cursor.offset - offset)))
                let count = buffer.withUnsafeMutableBytes { pread(descriptor, $0.baseAddress, $0.count, off_t(offset)) }
                if count < 0 { if errno == EINTR { continue }; throw POSIXError(.EIO) }
                guard count > 0 else { throw invalidCursor() }
                for byte in buffer.prefix(count) {
                    if byte == 10 { guard line < Int.max else { throw POSIXError(.EOVERFLOW) }; line += 1; column = 1 }
                    else { guard column < Int.max else { throw POSIXError(.EOVERFLOW) }; column += 1 }
                }
                offset += Int64(count)
            }
            guard line == cursor.line, column == cursor.column,
                  try self.identity(fileDescriptor: descriptor) == identity else { throw invalidCursor() }
            if cursor.requestedLine == cursor.line {
                var next: UInt8 = 0, previous: UInt8 = 0
                guard pread(descriptor, &next, 1, off_t(offset)) == 1, next & 0xC0 != 0x80 else { throw invalidCursor() }
                if offset > 0, pread(descriptor, &previous, 1, off_t(offset - 1)) == 1,
                   previous == 13, next == 10 { throw invalidCursor() }
            }
        }
        return cursor
    }
    private static func invalidCursor() -> NSError {
        NSError(domain: "BoundedFileReader", code: 4,
            userInfo: [NSLocalizedDescriptionKey: "Read continuation is malformed or belongs to a changed file. Read the file again with start_line to obtain a fresh position receipt."])
    }
    /// Metadata must be complete, regular, and still name the opened inode.
    /// The descriptor read retains at most the limit plus one sentinel byte;
    /// a size check followed by Data(contentsOf:) has no allocation bound.
    static func completeData(at url: URL, maximumBytes: Int) throws -> Data {
        let snapshot = try read(at: url, maximumBytes: maximumBytes)
        guard !snapshot.isTruncated else {
            throw NSError(domain: "BoundedFileReader", code: 3, userInfo: [
                NSLocalizedDescriptionKey: "file exceeds its permitted size",
            ])
        }
        guard try identity(at: url) == snapshot.identity else {
            throw NSError(domain: "BoundedFileReader", code: 2, userInfo: [
                NSLocalizedDescriptionKey: "file changed while it was being read",
            ])
        }
        return snapshot.data
    }

    static func read(
        at url: URL,
        maximumBytes: Int
    ) throws -> BoundedFileSnapshot {
        precondition(maximumBytes >= 0 && maximumBytes < Int.max)
        try Task.checkCancellation()

        let descriptor = try openRegularFile(at: url)
        defer { Darwin.close(descriptor) }
        return try read(
            fileDescriptor: descriptor,
            maximumBytes: maximumBytes
        )
    }

    static func identity(at url: URL) throws -> RegularFileIdentity {
        let descriptor = try openRegularFile(at: url)
        defer { Darwin.close(descriptor) }
        return try identity(fileDescriptor: descriptor)
    }

    /// Reads from an already-open, caller-owned descriptor. This is intentionally
    /// internal so WorkspacePathPolicy can keep the full path traversal anchored.
    static func read(
        fileDescriptor descriptor: Int32,
        maximumBytes: Int
    ) throws -> BoundedFileSnapshot {
        precondition(maximumBytes >= 0 && maximumBytes < Int.max)
        try Task.checkCancellation()

        let initialIdentity = try identity(fileDescriptor: descriptor)
        let readLimit = maximumBytes + 1
        var data = Data()
        data.reserveCapacity(min(readLimit, 64 * 1024))

        while data.count < readLimit {
            try Task.checkCancellation()
            let byteCount = min(readLimit - data.count, 64 * 1024)
            var buffer = [UInt8](repeating: 0, count: byteCount)
            let count = buffer.withUnsafeMutableBytes { rawBuffer in
                Darwin.read(
                    descriptor,
                    rawBuffer.baseAddress,
                    rawBuffer.count
                )
            }
            if count < 0 {
                let code = errno
                if code == EINTR { continue }
                throw NSError(domain: NSPOSIXErrorDomain, code: Int(code))
            }
            if count == 0 { break }
            data.append(contentsOf: buffer.prefix(count))
        }
        try Task.checkCancellation()

        let isTruncated = data.count > maximumBytes
        if isTruncated {
            data.removeSubrange(maximumBytes..<data.count)
        }
        let finalIdentity = try identity(fileDescriptor: descriptor)
        guard finalIdentity == initialIdentity else {
            throw NSError(
                domain: "BoundedFileReader",
                code: 2,
                userInfo: [
                    NSLocalizedDescriptionKey: "file changed while it was being read",
                ]
            )
        }
        return BoundedFileSnapshot(
            data: data,
            isTruncated: isTruncated,
            identity: finalIdentity
        )
    }

    /// Reads a bounded 1-based line window without retaining the skipped
    /// prefix. The descriptor stays anchored to the workspace policy while a
    /// model pages through a source file, so full-file access does not require
    /// placing the full file in one prompt or one SwiftUI Text value.
    static func readLines(
        fileDescriptor descriptor: Int32,
        startLine: Int,
        maximumLines: Int,
        maximumBytes: Int,
        maximumScanBytes: Int,
        continuation: String? = nil,
        countingLines: Bool = false
    ) throws -> BoundedLineSnapshot {
        precondition(startLine > 0 && maximumLines > 0)
        precondition(maximumBytes > 0 && maximumBytes < Int.max)
        precondition(maximumScanBytes > 0 && maximumScanBytes < Int.max)
        try Task.checkCancellation()
        let initial = try identity(fileDescriptor: descriptor)
        let cursor = try continuation.map { try decodeCursor($0, identity: initial, descriptor: descriptor) }
        var offset = cursor?.offset ?? 0
        var line = cursor?.line ?? 1, column = cursor?.column ?? 1
        let requested = cursor?.requestedLine ?? startLine
        var pageLine = max(line, requested), pageColumn = column
        var data = Data(), scanned = 0, newlines = 0
        data.reserveCapacity(min(maximumBytes, 64 * 1_024))
        var reached = line >= requested
        let beginning = offset
        outer: while offset < initial.size && scanned < maximumScanBytes {
            try Task.checkCancellation()
            let amount = min(64 * 1_024, maximumScanBytes - scanned)
            var buffer = [UInt8](repeating: 0, count: amount)
            let count = buffer.withUnsafeMutableBytes { pread(descriptor, $0.baseAddress, $0.count, off_t(offset)) }
            if count < 0 { if errno == EINTR { continue }; throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
            guard count > 0 else { break }
            for byte in buffer.prefix(count) {
                if reached && (data.count >= maximumBytes || newlines >= maximumLines) { break outer }
                if line >= requested {
                    if !reached { pageLine = line; pageColumn = column }
                    reached = true
                    data.append(byte)
                    if byte == 0x0A { newlines += 1 }
                }
                offset += 1; scanned += 1
                if byte == 0x0A {
                    guard line < Int.max else { throw POSIXError(.EOVERFLOW) }
                    line += 1; column = 1
                } else {
                    guard column < Int.max else { throw POSIXError(.EOVERFLOW) }
                    column += 1
                }
                if scanned >= maximumScanBytes { break outer }
            }
        }
        var more = offset < initial.size
        // A UTF-8 scalar or CRLF split is still unread. Move the receipt back
        // to its first byte rather than dropping a suffix or repeating a page.
        if more && !data.isEmpty {
            var rewind = 0
            if data.last == 0x0D {
                var next: UInt8 = 0
                if pread(descriptor, &next, 1, off_t(offset)) == 1, next == 0x0A { rewind = 1 }
            }
            if rewind == 0 && String(data: data, encoding: .utf8) == nil {
                for amount in 1...min(3, data.count) {
                    let prefix = data.dropLast(amount)
                    let suffix = Array(data.suffix(amount))
                    let lead = suffix[0]
                    let needed = (0xC2...0xDF).contains(lead) ? 2 : (0xE0...0xEF).contains(lead) ? 3 : (0xF0...0xF4).contains(lead) ? 4 : 0
                    if needed > amount, suffix.dropFirst().allSatisfy({ (0x80...0xBF).contains($0) }),
                       String(data: prefix, encoding: .utf8) != nil { rewind = amount; break }
                }
            }
            if rewind > 0 {
                guard rewind < data.count else { throw POSIXError(.ENOBUFS) }
                data.removeLast(rewind); offset -= Int64(rewind); column -= rewind
            }
        }
        more = offset < initial.size
        guard offset > beginning || !more else { throw POSIXError(.ENOBUFS) }
        // The rest of the file, within what is left of the scan limit, is only
        // counted: line `line` goes on from `offset`, and each newline ends one.
        var totalLines: Int?
        if countingLines, more {
            var position = offset, remaining = maximumScanBytes - scanned, newlinesAfter = 0
            var last: UInt8 = 0
            while position < initial.size && remaining > 0 {
                try Task.checkCancellation()
                let amount = min(64 * 1_024, remaining, Int(initial.size - position))
                var buffer = [UInt8](repeating: 0, count: amount)
                let count = buffer.withUnsafeMutableBytes { pread(descriptor, $0.baseAddress, $0.count, off_t(position)) }
                if count < 0 { if errno == EINTR { continue }; throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
                guard count > 0 else { break }
                for byte in buffer.prefix(count) where byte == 0x0A { newlinesAfter += 1 }
                last = buffer[count - 1]
                position += Int64(count); remaining -= count
            }
            if position >= initial.size { totalLines = line - 1 + newlinesAfter + (last == 0x0A ? 0 : 1) }
        }
        try Task.checkCancellation()
        guard try identity(fileDescriptor: descriptor) == initial else {
            throw NSError(domain: "BoundedFileReader", code: 2, userInfo: [NSLocalizedDescriptionKey: "file changed while it was being read"])
        }
        let receipt = more ? try encodeCursor(.init(version: 2, identity: initial, offset: offset,
            line: line, column: column, requestedLine: reached ? line : requested)) : nil
        let endLine = data.isEmpty ? nil : line - (data.last == 0x0A ? 1 : 0)
        return BoundedLineSnapshot(data: data, startLine: pageLine, endLine: endLine, hasMore: more,
            reachedStartLine: reached, scanLimitReached: scanned >= maximumScanBytes && more,
            lastObservedLine: line, identity: initial, startByteColumn: pageColumn,
            nextByteColumn: column, nextOffset: offset, continuation: receipt, totalLines: totalLines)
    }

    static func identity(
        fileDescriptor descriptor: Int32
    ) throws -> RegularFileIdentity {
        var status = stat()
        guard Darwin.fstat(descriptor, &status) == 0 else {
            throw NSError(domain: NSPOSIXErrorDomain, code: Int(errno))
        }
        guard (status.st_mode & S_IFMT) == S_IFREG else {
            throw NSError(
                domain: "BoundedFileReader",
                code: 1,
                userInfo: [NSLocalizedDescriptionKey: "path is not a regular file"]
            )
        }
        return RegularFileIdentity(
            device: Int64(status.st_dev),
            inode: UInt64(status.st_ino),
            size: Int64(status.st_size),
            modificationSeconds: Int64(status.st_mtimespec.tv_sec),
            modificationNanoseconds: Int64(status.st_mtimespec.tv_nsec),
            changeSeconds: Int64(status.st_ctimespec.tv_sec),
            changeNanoseconds: Int64(status.st_ctimespec.tv_nsec)
        )
    }

    static func openRegularFile(at url: URL) throws -> Int32 {
        let descriptor = url.path.withCString { path in
            Darwin.open(
                path,
                O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK
            )
        }
        guard descriptor >= 0 else {
            throw NSError(domain: NSPOSIXErrorDomain, code: Int(errno))
        }

        do {
            _ = try identity(fileDescriptor: descriptor)
            return descriptor
        } catch {
            Darwin.close(descriptor)
            throw error
        }
    }
}
