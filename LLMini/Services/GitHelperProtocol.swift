import CommonCrypto
import Darwin
import Foundation

enum TrustedDeveloperTool: String, Sendable {
    case git
    case xcodebuild
    case swift
    case python3
    case make
    case ruby
    case node
    case cargo
    case go

    var candidatePaths: [String] {
        switch self {
        case .git:
            return [
                "/Applications/Xcode.app/Contents/Developer/usr/bin/git",
                "/Library/Developer/CommandLineTools/usr/bin/git",
            ]
        case .xcodebuild:
            return [
                "/Applications/Xcode.app/Contents/Developer/usr/bin/xcodebuild",
            ]
        case .swift:
            return [
                "/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/swift",
                "/Library/Developer/CommandLineTools/usr/bin/swift",
            ]
        case .python3:
            return [
                "/usr/bin/python3",
                "/Applications/Xcode.app/Contents/Developer/usr/bin/python3",
                "/Library/Developer/CommandLineTools/usr/bin/python3",
            ]
        case .make:
            return [
                "/usr/bin/make",
                "/Library/Developer/CommandLineTools/usr/bin/make",
            ]
        case .ruby:
            return ["/usr/bin/ruby"]
        case .node:
            return [
                "/opt/homebrew/bin/node",
                "/usr/local/bin/node",
            ]
        case .cargo:
            return [
                "/opt/homebrew/bin/cargo",
                "/usr/local/bin/cargo",
            ]
        case .go:
            return [
                "/opt/homebrew/bin/go",
                "/usr/local/go/bin/go",
                "/usr/local/bin/go",
            ]
        }
    }

    func resolve(
        isExecutable: (String) -> Bool = FileManager.default.isExecutableFile(atPath:)
    ) -> String? {
        candidatePaths.first(where: isExecutable)
    }
}

struct GitDirectoryIdentity: Codable, Equatable, Sendable {
    let device: Int64
    let inode: UInt64
    let birthSeconds: Int64
    let birthNanoseconds: Int64
}

/// Git's built-in attributes (including line-ending normalization) remain active.
/// A configured clean/smudge/process driver must never be selected by an attribute.
/// Both the app and the helper apply this to worktree and info attributes; the
/// helper additionally checks the index/source blobs Git may use as a fallback.
enum GitAttributePolicy {
    static let maximumFileBytes = 64 * 1024
    static let maximumTotalBytes = 1024 * 1024

    struct Failure: LocalizedError {
        let reason: String
        var errorDescription: String? { reason }
    }

    static func validate(_ data: Data, label: String) throws {
        guard data.count <= maximumFileBytes else {
            throw Failure(reason: "\(label) exceeds the Git attribute size limit")
        }
        guard !data.contains(0), var text = String(data: data, encoding: .utf8) else {
            throw Failure(reason: "\(label) is not valid UTF-8 Git attributes")
        }
        if text.hasPrefix("\u{FEFF}") { text.removeFirst() }
        for line in text.components(separatedBy: .newlines) {
            let bytes = Array(line.utf8)
            func isSpace(_ byte: UInt8) -> Bool { byte == 32 || (9...13).contains(byte) }
            var cursor = 0
            while cursor < bytes.count, isSpace(bytes[cursor]) { cursor += 1 }
            guard cursor < bytes.count, bytes[cursor] != 35 else { continue }
            // Only the pattern supports C-style quoting. Attribute names/values
            // are literal whitespace-delimited tokens, also in macro definitions.
            if bytes[cursor] == 34 {
                cursor += 1
                var closed = false
                while cursor < bytes.count {
                    if bytes[cursor] == 92 {
                        cursor += 2
                    } else if bytes[cursor] == 34 {
                        cursor += 1
                        closed = true
                        break
                    } else {
                        cursor += 1
                    }
                }
                guard closed, cursor == bytes.count || isSpace(bytes[cursor]) else {
                    throw Failure(reason: "\(label) contains an invalid quoted attribute pattern")
                }
            } else {
                while cursor < bytes.count, !isSpace(bytes[cursor]) { cursor += 1 }
            }
            while cursor < bytes.count {
                while cursor < bytes.count, isSpace(bytes[cursor]) { cursor += 1 }
                let start = cursor
                while cursor < bytes.count, !isSpace(bytes[cursor]) { cursor += 1 }
                let attribute = String(decoding: bytes[start..<cursor], as: UTF8.self)
                if attribute == "filter" || attribute.hasPrefix("filter=") {
                    throw Failure(reason: "\(label) selects a Git filter; external clean, smudge and process filters are not supported")
                }
            }
        }
    }

    @discardableResult
    static func validateFile(name: String, directoryFD: Int32, label: String) throws -> Int {
        let descriptor = name.withCString {
            Darwin.openat(directoryFD, $0, O_RDONLY | O_NONBLOCK | O_CLOEXEC | O_NOFOLLOW)
        }
        guard descriptor >= 0 else {
            throw Failure(reason: "\(label) is unavailable or unsafe")
        }
        defer { Darwin.close(descriptor) }
        var before = stat()
        guard Darwin.fstat(descriptor, &before) == 0,
              (before.st_mode & S_IFMT) == S_IFREG,
              before.st_size >= 0, before.st_size <= maximumFileBytes
        else { throw Failure(reason: "\(label) must be a bounded regular attribute file") }
        var data = Data()
        var buffer = [UInt8](repeating: 0, count: 4096)
        while true {
            let count = Darwin.read(descriptor, &buffer, buffer.count)
            if count < 0, errno == EINTR { continue }
            guard count >= 0 else { throw Failure(reason: "\(label) could not be read safely") }
            if count == 0 { break }
            guard data.count + count <= maximumFileBytes else {
                throw Failure(reason: "\(label) exceeds the Git attribute size limit")
            }
            data.append(contentsOf: buffer.prefix(count))
        }
        var after = stat()
        guard Darwin.fstat(descriptor, &after) == 0,
              before.st_size == after.st_size,
              before.st_mtimespec.tv_sec == after.st_mtimespec.tv_sec,
              before.st_mtimespec.tv_nsec == after.st_mtimespec.tv_nsec,
              before.st_ctimespec.tv_sec == after.st_ctimespec.tv_sec,
              before.st_ctimespec.tv_nsec == after.st_ctimespec.tv_nsec,
              data.count == after.st_size
        else { throw Failure(reason: "\(label) changed during the Git attribute check") }
        try validate(data, label: label)
        return data.count
    }
}

/// A conservative optimization for ignored, wholly untracked root directories.
/// Unknown ignore syntax/index formats keep the existing bounded traversal.
/// This never selects directories by a built-in generated-directory name list.
enum GitAttributeScanExclusions {
    struct MetadataFile: Equatable {
        let bytes: Data
        let device: Int64, inode: UInt64
        let birthSeconds: Int64, birthNanoseconds: Int64
        let modifiedSeconds: Int64, modifiedNanoseconds: Int64
        let changedSeconds: Int64, changedNanoseconds: Int64
    }

    struct Snapshot {
        let rootDirectories: Set<String>
        let ignoreFile: MetadataFile?
        let indexFile: MetadataFile?

        func revalidate(rootFD: Int32, gitFD: Int32) throws {
            guard !rootDirectories.isEmpty else { return }
            guard ignoreFile == (try GitAttributeScanExclusions.readFile(".gitignore", in: rootFD, limit: 64 * 1024)),
                  indexFile == (try GitAttributeScanExclusions.readFile("index", in: gitFD, limit: 8 * 1024 * 1024)) else {
                throw GitAttributePolicy.Failure(reason: "Git ignore rules or index changed during the attribute check")
            }
        }
    }

    static func capture(rootFD: Int32, gitFD: Int32, additionalPaths: [String] = []) -> Snapshot {
        let fallback = Snapshot(rootDirectories: [], ignoreFile: nil, indexFile: nil)
        do {
            guard let ignore = try readFile(".gitignore", in: rootFD, limit: 64 * 1024) else { return fallback }
            let index = try readFile("index", in: gitFD, limit: 8 * 1024 * 1024)
            // With no index there are no tracked paths; exact mutation targets
            // are still protected below, including restore targets only in HEAD.
            let trackedRoots: Set<String>
            if let index {
                guard let parsed = trackedRootNames(index: index.bytes) else { return fallback }
                trackedRoots = parsed
            } else { trackedRoots = [] }
            let protectedRoots = trackedRoots.union(additionalPaths.compactMap { $0.split(separator: "/").first.map(String.init) })
            let candidates = literalIgnoredRootDirectories(ignore: ignore.bytes)
            let eligible = candidates.filter { candidate in
                !protectedRoots.contains { protected in
                    // Case-insensitive filesystems can address one directory
                    // with index spelling that differs from the ignore rule.
                    protected.compare(candidate, options: [.caseInsensitive, .widthInsensitive]) == .orderedSame
                }
            }
            return Snapshot(rootDirectories: Set(eligible), ignoreFile: ignore, indexFile: index)
        } catch { return fallback }
    }

    static func literalIgnoredRootDirectories(ignore: Data) -> Set<String> {
        guard let text = String(data: ignore, encoding: .utf8), !text.utf8.contains(0) else { return [] }
        func literal(_ value: String) -> Bool {
            !value.isEmpty && value != "." && value != ".." && value.lowercased() != ".git"
                && value.utf8.allSatisfy { byte in
                    (65...90).contains(byte) || (97...122).contains(byte) || (48...57).contains(byte)
                        || byte == 45 || byte == 46 || byte == 95
                }
        }
        var result = Set<String>()
        for line in text.components(separatedBy: .newlines) {
            var pattern = String(line)
            if pattern.hasSuffix("\r") { pattern.removeLast() }
            if pattern.isEmpty || pattern.hasPrefix("#") { continue }
            if pattern.hasPrefix("!") {
                pattern.removeFirst()
                if pattern.hasPrefix("/") { pattern.removeFirst() }
                if pattern.hasSuffix("/") { pattern.removeLast() }
                if literal(pattern) {
                    result = result.filter { $0.compare(pattern, options: [.caseInsensitive, .widthInsensitive]) != .orderedSame }
                } else {
                    // A later wildcard/escaped/path negation might reopen a
                    // candidate; retain traversal instead of approximating it.
                    result.removeAll()
                }
                continue
            }
            guard pattern.hasSuffix("/") else { continue }
            pattern.removeLast()
            if pattern.hasPrefix("/") { pattern.removeFirst() }
            if literal(pattern) { result.insert(pattern) }
        }
        return result
    }

    /// SHA-1 v2/v3 only. Unsupported checksums, compressed/split/sparse indexes
    /// and unknown mandatory extensions disable pruning, never skip more paths.
    static func trackedRootNames(index: Data) -> Set<String>? {
        let bytes = [UInt8](index)
        guard bytes.count >= 32, bytes.count <= 8 * 1024 * 1024,
              Array(bytes.prefix(4)) == Array("DIRC".utf8) else { return nil }
        let end = bytes.count - Int(CC_SHA1_DIGEST_LENGTH)
        var digest = [UInt8](repeating: 0, count: Int(CC_SHA1_DIGEST_LENGTH))
        _ = bytes.withUnsafeBytes { CC_SHA1($0.baseAddress, CC_LONG(end), &digest) }
        guard Array(bytes[end...]) == digest else { return nil }
        func u32(_ offset: Int) -> Int {
            bytes[offset..<offset + 4].reduce(0) { ($0 << 8) | Int($1) }
        }
        let version = u32(4), count = u32(8)
        guard version == 2 || version == 3, count <= 100_000 else { return nil }
        var cursor = 12
        var roots = Set<String>()
        for _ in 0..<count {
            let start = cursor
            guard cursor + 62 <= end else { return nil }
            let mode = u32(cursor + 24)
            guard [0o100644, 0o100755, 0o120000, 0o160000].contains(mode) else { return nil }
            let flags = (Int(bytes[cursor + 60]) << 8) | Int(bytes[cursor + 61])
            cursor += 62
            if flags & 0x4000 != 0 {
                guard version == 3, cursor + 2 <= end else { return nil }
                let extended = (Int(bytes[cursor]) << 8) | Int(bytes[cursor + 1])
                guard extended & ~0x6000 == 0 else { return nil }
                cursor += 2
            }
            guard let nul = bytes[cursor..<end].firstIndex(of: 0),
                  nul > cursor,
                  ((flags & 0x0fff) == 0x0fff || nul - cursor == (flags & 0x0fff)),
                  let path = String(bytes: bytes[cursor..<nul], encoding: .utf8) else { return nil }
            let components = path.split(separator: "/", omittingEmptySubsequences: false)
            guard components.allSatisfy({ !$0.isEmpty && $0 != "." && $0 != ".." && $0.lowercased() != ".git" }),
                  let first = components.first else { return nil }
            roots.insert(String(first))
            cursor = start + ((nul + 1 - start + 7) / 8) * 8
            guard cursor <= end, bytes[nul..<cursor].allSatisfy({ $0 == 0 }) else { return nil }
        }
        while cursor < end {
            guard cursor + 8 <= end, (65...90).contains(bytes[cursor]) else { return nil }
            let size = u32(cursor + 4)
            cursor += 8
            guard size <= end - cursor else { return nil }
            cursor += size
        }
        return cursor == end ? roots : nil
    }

    private static func readFile(_ name: String, in directoryFD: Int32, limit: Int) throws -> MetadataFile? {
        let descriptor = name.withCString {
            Darwin.openat(directoryFD, $0, O_RDONLY | O_NONBLOCK | O_CLOEXEC | O_NOFOLLOW)
        }
        if descriptor < 0, errno == ENOENT { return nil }
        guard descriptor >= 0 else { throw GitAttributePolicy.Failure(reason: "Git scan metadata is unavailable or unsafe") }
        defer { Darwin.close(descriptor) }
        var before = stat()
        guard Darwin.fstat(descriptor, &before) == 0,
              (before.st_mode & S_IFMT) == S_IFREG, before.st_size >= 0, before.st_size <= limit else {
            throw GitAttributePolicy.Failure(reason: "Git scan metadata must be a bounded regular file")
        }
        var data = Data()
        var buffer = [UInt8](repeating: 0, count: 4096)
        while true {
            let count = Darwin.read(descriptor, &buffer, buffer.count)
            if count < 0, errno == EINTR { continue }
            guard count >= 0, data.count + count <= limit else {
                throw GitAttributePolicy.Failure(reason: "Git scan metadata could not be read within its bound")
            }
            if count == 0 { break }
            data.append(contentsOf: buffer.prefix(count))
        }
        func snapshot(_ status: stat) -> MetadataFile {
            MetadataFile(bytes: data, device: Int64(status.st_dev), inode: UInt64(status.st_ino),
                birthSeconds: Int64(status.st_birthtimespec.tv_sec), birthNanoseconds: Int64(status.st_birthtimespec.tv_nsec),
                modifiedSeconds: Int64(status.st_mtimespec.tv_sec), modifiedNanoseconds: Int64(status.st_mtimespec.tv_nsec),
                changedSeconds: Int64(status.st_ctimespec.tv_sec), changedNanoseconds: Int64(status.st_ctimespec.tv_nsec))
        }
        var after = stat()
        guard Darwin.fstat(descriptor, &after) == 0, before.st_size == after.st_size,
              data.count == after.st_size, snapshot(before) == snapshot(after) else {
            throw GitAttributePolicy.Failure(reason: "Git scan metadata changed while being read")
        }
        return snapshot(after)
    }
}

enum GitReadOperation: String, Codable, CaseIterable, Sendable {
    case repositoryInfo
    case status
    case diffWorking
    case diffStaged

    var toolName: String {
        switch self {
        case .repositoryInfo: return "git_repository_info"
        case .status: return "git_status"
        case .diffWorking, .diffStaged: return "git_diff"
        }
    }
}

struct GitHelperRequest: Codable, Sendable {
    /// Used only to open the directory for an immediate identity comparison;
    /// the helper then binds Git to that opened descriptor with `fchdir`.
    let workspacePath: String
    let workspaceIdentity: GitDirectoryIdentity
    let gitDirectoryIdentity: GitDirectoryIdentity
    let operation: GitReadOperation
}

enum GitMutationKind: String, Codable, CaseIterable, Sendable {
    case add
    case commit
    case restore

    var toolName: String {
        switch self {
        case .add: return "git_add"
        case .commit: return "git_commit"
        case .restore: return "git_restore"
        }
    }
}

struct GitMutationRequest: Codable, Sendable {
    let workspacePath: String
    let workspaceIdentity: GitDirectoryIdentity
    let gitDirectoryIdentity: GitDirectoryIdentity
    let kind: GitMutationKind
    let paths: [String]
    let message: String?
}

enum GitMutationPolicyError: LocalizedError, Equatable, Sendable {
    case invalidPaths
    case unsafePath(String)
    case invalidMessage

    var errorDescription: String? {
        switch self {
        case .invalidPaths:
            return "Git mutation requires between 1 and 32 explicit file paths."
        case .unsafePath(let path):
            return "Unsafe Git mutation path: \(path)"
        case .invalidMessage:
            return "Commit message must contain 1–2,048 safe UTF-8 bytes."
        }
    }
}

enum GitMutationPolicy {
    static let maximumPaths = 32
    static let maximumPathBytes = 4_096
    static let maximumMessageBytes = 2_048

    static func validate(
        kind: GitMutationKind,
        paths: [String],
        message: String?
    ) throws {
        switch kind {
        case .add, .restore:
            guard (1...maximumPaths).contains(paths.count), message == nil else {
                throw GitMutationPolicyError.invalidPaths
            }
            try paths.forEach(validatePath)
        case .commit:
            guard paths.isEmpty,
                  let message,
                  !message.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
                  message.utf8.count <= maximumMessageBytes,
                  !message.contains("\0"),
                  !message.unicodeScalars.contains(where: {
                      $0.value < 0x20 && $0.value != 0x0A && $0.value != 0x09
                  }),
                  !message.unicodeScalars.contains(where: { $0.value == 0x7F })
            else { throw GitMutationPolicyError.invalidMessage }
        }
    }

    private static func validatePath(_ path: String) throws {
        guard !path.isEmpty,
              path.utf8.count <= maximumPathBytes,
              !path.hasPrefix("/"),
              !path.contains("\0"),
              !path.unicodeScalars.contains(where: {
                  $0.value < 0x20 || $0.value == 0x7F
              })
        else { throw GitMutationPolicyError.unsafePath(path) }
        let components = path.split(
            separator: "/",
            omittingEmptySubsequences: false
        ).map(String.init)
        guard !components.isEmpty,
              components.count <= 128,
              components.allSatisfy({
                  !$0.isEmpty
                      && $0 != "."
                      && $0 != ".."
                      && $0 != ".git"
                      && $0.utf8.count <= 255
              })
        else { throw GitMutationPolicyError.unsafePath(path) }
    }
}

enum WorkspaceCommandKind: String, Codable, CaseIterable, Sendable {
    case script
    case xcodebuild
    case `swift`
    case workspaceExecutable = "workspace_executable"
    case toolchain
}

enum ToolchainTool: String, Codable, CaseIterable, Sendable {
    case python3
    case make
    case ruby
    case node
    case cargo
    case go

    var trustedDeveloperTool: TrustedDeveloperTool {
        switch self {
        case .python3: return .python3
        case .make: return .make
        case .ruby: return .ruby
        case .node: return .node
        case .cargo: return .cargo
        case .go: return .go
        }
    }
}

enum XcodeBuildContainerKind: String, Codable, Sendable {
    case project
    case workspace
}

enum XcodeBuildAction: String, Codable, Sendable {
    case build
    case test
    case archive
}

enum SwiftPackageCommandPolicyError: LocalizedError, Equatable, Sendable {
    case filterRequiresSwiftTest
    case invalidTestFilter

    var errorDescription: String? {
        switch self {
        case .filterRequiresSwiftTest:
            return "A Swift package test filter is available only for kind swift with action test."
        case .invalidTestFilter:
            return "A Swift package test filter must contain 1–512 safe UTF-8 bytes, contain no control characters, and not begin with '-'."
        }
    }
}

/// The only model-controlled SwiftPM argument supported by the helper. The
/// value remains one literal argv element; neither the app nor the helper
/// parses a shell command string.
enum SwiftPackageCommandPolicy {
    static let maximumTestFilterBytes = 512

    static func validate(
        kind: WorkspaceCommandKind,
        action: XcodeBuildAction?,
        testFilter: String?
    ) throws {
        guard let testFilter else { return }
        guard kind == .swift, action == .test else {
            throw SwiftPackageCommandPolicyError.filterRequiresSwiftTest
        }
        guard (1...maximumTestFilterBytes).contains(testFilter.utf8.count),
              !testFilter.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
              !testFilter.hasPrefix("-"),
              !testFilter.unicodeScalars.contains(where: {
                  CharacterSet.controlCharacters.contains($0)
              })
        else {
            throw SwiftPackageCommandPolicyError.invalidTestFilter
        }
    }
}

enum SwiftPackageTestResultPolicyError: LocalizedError, Equatable, Sendable {
    case missingOrInvalidToken
    case tokenOutsideSwiftTest

    var errorDescription: String? {
        switch self {
        case .missingOrInvalidToken:
            return "A Swift package test requires an app-owned structured-result token."
        case .tokenOutsideSwiftTest:
            return "A structured-result token is available only for a Swift package test."
        }
    }
}

/// The app creates this nonce after approval and immediately before helper
/// launch. It is never supplied by the model. Keeping the filename alphabet
/// fixed lets the helper derive result paths without accepting an output path.
enum SwiftPackageTestResultPolicy {
    static let tokenLength = 32
    static let resultDirectory = ".llmini-build/TestResults"

    static func eventStreamPath(token: String) -> String {
        "\(resultDirectory)/\(token).jsonl"
    }

    static func xUnitPath(token: String) -> String {
        "\(resultDirectory)/\(token).xml"
    }

    static func validate(
        kind: WorkspaceCommandKind,
        action: XcodeBuildAction?,
        token: String?
    ) throws {
        let isSwiftTest = kind == .swift && action == .test
        guard isSwiftTest else {
            guard token == nil else {
                throw SwiftPackageTestResultPolicyError.tokenOutsideSwiftTest
            }
            return
        }
        guard let token,
              token.utf8.count == tokenLength,
              token.utf8.allSatisfy({ (48...57).contains($0) || (97...102).contains($0) })
        else {
            throw SwiftPackageTestResultPolicyError.missingOrInvalidToken
        }
    }
}

/// Swift compiler module caches contain absolute paths and cannot safely be
/// reused after a package directory is copied or moved. Keep each cache under
/// a deterministic key that binds it to both the directory identity and the
/// approved package location. The full digest keeps the generated component
/// fixed-length and path-safe without exposing the package path on disk.
enum SwiftPackageScratchPolicy {
    static let rootDirectory = ".llmini-build/SwiftPM"

    static func relativePath(
        packageIdentity: GitDirectoryIdentity,
        packageLocation: String
    ) -> String {
        let material = [
            String(packageIdentity.device),
            String(packageIdentity.inode),
            String(packageIdentity.birthSeconds),
            String(packageIdentity.birthNanoseconds),
            packageLocation,
        ].joined(separator: "\n")
        var context = CC_SHA256_CTX()
        CC_SHA256_Init(&context)
        Data(material.utf8).withUnsafeBytes { bytes in
            _ = CC_SHA256_Update(&context, bytes.baseAddress, CC_LONG(bytes.count))
        }
        var digest = [UInt8](repeating: 0, count: Int(CC_SHA256_DIGEST_LENGTH))
        CC_SHA256_Final(&digest, &context)
        let key = digest.map { String(format: "%02x", $0) }.joined()
        return "\(rootDirectory)/cache-v1-\(key)"
    }
}

enum WorkspaceCommandRisk: String, Codable, Equatable, Sendable {
    case scriptExecution
    case workspaceExecutableExecution
    case toolchainExecution
    case buildExecution
    case testExecution
    case archiveExecution
    case unsupported

    var approvalDescription: String {
        switch self {
        case .scriptExecution:
            return "project script execution; the script can execute workspace code and modify workspace files"
        case .workspaceExecutableExecution:
            return "workspace executable execution; an arbitrary regular executable from the selected folder is sealed to a snapshot and run with the supplied argv. The file can interpret those arguments itself and can modify workspace files"
        case .toolchainExecution:
            return "Runs project-defined code. This command may start child processes."
        case .buildExecution:
            return "build execution; build tools, plugins, and build scripts may execute workspace code"
        case .testExecution:
            return "test execution; workspace test code will execute and may modify workspace files"
        case .archiveExecution:
            return "archive execution; build tools, plugins, and build scripts may execute workspace code"
        case .unsupported:
            return "unsupported project command"
        }
    }
}

enum WorkspaceCommandPolicy {
    static func classify(
        kind: WorkspaceCommandKind,
        action: XcodeBuildAction?
    ) -> WorkspaceCommandRisk {
        switch kind {
        case .script:
            return .scriptExecution
        case .workspaceExecutable:
            return .workspaceExecutableExecution
        case .toolchain:
            return .toolchainExecution
        case .xcodebuild, .swift:
            switch action {
            case .build: return .buildExecution
            case .test: return .testExecution
            case .archive: return .archiveExecution
            case nil: return .unsupported
            }
        }
    }
}

enum ToolchainCommandPolicyError: LocalizedError, Equatable, Sendable {
    case invalidArguments
    case inlineEvaluatorUnsupported(ToolchainTool, String)
    case unsupportedPythonModule(String)

    var errorDescription: String? {
        switch self {
        case .invalidArguments:
            return "Toolchain commands accept at most 32 arguments of 1,024 safe UTF-8 bytes each."
        case .inlineEvaluatorUnsupported(let tool, let argument):
            return "Inline evaluator argument \(argument) (including preload forms) is unavailable for \(tool.rawValue); run an existing workspace script instead. Approved programs still run with your Mac account's permissions."
        case .unsupportedPythonModule(let module):
            return "Python module entry point \(module) is unavailable. Supported module entry points are pytest, unittest, compileall and doctest; other commands must use an existing workspace script."
        }
    }
}

enum ToolchainCommandPolicy {
    static let maximumArguments = 32
    static let maximumArgumentBytes = 1_024

    static func validate(tool: ToolchainTool, arguments: [String]) throws {
        guard arguments.count <= maximumArguments else {
            throw ToolchainCommandPolicyError.invalidArguments
        }
        for argument in arguments {
            guard argument.utf8.count <= maximumArgumentBytes,
                  !argument.contains("\0"),
                  !argument.unicodeScalars.contains(where: {
                      $0.value < 0x20 || $0.value == 0x7F
                  })
            else { throw ToolchainCommandPolicyError.invalidArguments }
            if isInlineEvaluator(argument, for: tool) {
                throw ToolchainCommandPolicyError.inlineEvaluatorUnsupported(tool, argument)
            }
        }
        if tool == .python3 {
            // Limit -m to explicit project verification entry points. timeit
            // and similar modules interpret later argv as Python source, so
            // accepting every module defeats the direct-inline-code rule.
            for (index, argument) in arguments.enumerated() {
                guard let suffix = pythonModuleSuffix(argument) else { continue }
                let module = suffix.isEmpty
                    ? (arguments.indices.contains(index + 1) ? arguments[index + 1] : "")
                    : suffix
                guard ["pytest", "unittest", "compileall", "doctest"].contains(module) else {
                    throw ToolchainCommandPolicyError.unsupportedPythonModule(module)
                }
            }
        }
    }

    private static func pythonModuleSuffix(_ argument: String) -> String? {
        guard argument.hasPrefix("-"), !argument.hasPrefix("--") else { return nil }
        let body = argument.dropFirst()
        guard let position = body.firstIndex(of: "m"),
              body[..<position].allSatisfy(Set("BbdiEIOqRsSuvVx").contains) else { return nil }
        return String(body[body.index(after: position)...])
    }

    private static func isInlineEvaluator(
        _ argument: String,
        for tool: ToolchainTool
    ) -> Bool {
        switch tool {
        case .python3:
            return hasClusteredShortOption(
                argument,
                option: "c",
                prefixFlags: Set("BbdiEIOqRsSuvVx")
            )
        case .ruby:
            return hasClusteredShortOption(
                argument,
                option: "e",
                prefixFlags: Set("acdhlnpsvwxy")
            )
        case .node:
            return argument == "-e"
                || argument == "--eval"
                || argument == "-p"
                || argument == "--print"
                || (argument.hasPrefix("-e") && argument.count > 2)
                || (argument.hasPrefix("-p") && argument.count > 2)
                || argument.hasPrefix("--eval=")
                || argument.hasPrefix("--print=")
                || argument == "-r" || (argument.hasPrefix("-r") && argument.count > 2)
                || ["--require", "--import", "--loader", "--experimental-loader"].contains(argument)
                || ["--require=", "--import=", "--loader=", "--experimental-loader="].contains(where: argument.hasPrefix)
        case .make, .cargo, .go:
            return false
        }
    }

    private static func hasClusteredShortOption(
        _ argument: String,
        option: Character,
        prefixFlags: Set<Character>
    ) -> Bool {
        guard argument.hasPrefix("-"), !argument.hasPrefix("--") else {
            return false
        }
        let body = argument.dropFirst()
        guard let optionIndex = body.firstIndex(of: option) else { return false }
        return body[..<optionIndex].allSatisfy(prefixFlags.contains)
    }
}

/// A deliberately structured command request. The model cannot provide an
/// executable, a shell command string, environment variables, or output paths.
/// The bundled helper maps these fields to a fixed executable and argv.
struct WorkspaceExecutableSeal: Codable, Equatable, Sendable {
    let device: Int64
    let inode: UInt64
    let size: Int64
    let modificationSeconds: Int64
    let modificationNanoseconds: Int64
    let changeSeconds: Int64
    let changeNanoseconds: Int64
    let sha256: String
}

enum WorkspaceExecutableHashing {
    static let maximumBytes = 32 * 1_024 * 1_024

    static func sha256Hex(
        fileDescriptor: Int32,
        maximumBytes: Int = maximumBytes
    ) throws -> (hex: String, byteCount: Int64) {
        try Task.checkCancellation()
        guard Darwin.lseek(fileDescriptor, 0, SEEK_SET) == 0 else {
            throw POSIXError(.EIO)
        }
        var context = CC_SHA256_CTX()
        CC_SHA256_Init(&context)
        var buffer = [UInt8](repeating: 0, count: 64 * 1_024)
        var byteCount: Int64 = 0
        while true {
            try Task.checkCancellation()
            let count = buffer.withUnsafeMutableBytes { raw in
                Darwin.read(fileDescriptor, raw.baseAddress, raw.count)
            }
            if count < 0 {
                if errno == EINTR { continue }
                throw POSIXError(.EIO)
            }
            if count == 0 { break }
            byteCount += Int64(count)
            guard byteCount <= maximumBytes else {
                throw POSIXError(.EFBIG)
            }
            _ = CC_SHA256_Update(&context, buffer, CC_LONG(count))
        }
        var digest = [UInt8](repeating: 0, count: Int(CC_SHA256_DIGEST_LENGTH))
        CC_SHA256_Final(&digest, &context)
        let hex = digest.map { String(format: "%02x", $0) }.joined()
        return (hex, byteCount)
    }
}

/// A deliberately structured command request. The model cannot provide an
/// executable, a shell command string, environment variables, or output paths.
/// The bundled helper maps these fields to a fixed executable and argv.
struct WorkspaceCommandRequest: Codable, Sendable {
    let workspacePath: String
    let workspaceIdentity: GitDirectoryIdentity
    let kind: WorkspaceCommandKind
    let relativePath: String?
    let scriptArguments: [String]
    let containerKind: XcodeBuildContainerKind?
    let scheme: String?
    let action: XcodeBuildAction?
    let configuration: String?
    let destination: String?
    var testFilter: String? = nil
    /// Set by `WorkspaceCommandRunner`, never by model-controlled arguments.
    var testResultToken: String? = nil
    var executableSeal: WorkspaceExecutableSeal? = nil
    var toolchainTool: ToolchainTool? = nil
}

enum SafeShellProgram: String, Codable, CaseIterable, Sendable {
    case pwd
    case ls
    case grep
    case head
    case tail
    case wc
    case plutil

    var executablePath: String {
        switch self {
        case .pwd: return "/bin/pwd"
        case .ls: return "/bin/ls"
        case .grep: return "/usr/bin/grep"
        case .head: return "/usr/bin/head"
        case .tail: return "/usr/bin/tail"
        case .wc: return "/usr/bin/wc"
        case .plutil: return "/usr/bin/plutil"
        }
    }
}

enum SafeShellRisk: String, Codable, Equatable, Sendable {
    case readOnly
    case workspaceMutation
    case destructive
    case network
    case unsupported
}

struct SafeShellRequest: Codable, Sendable {
    let workspacePath: String
    let workspaceIdentity: GitDirectoryIdentity
    let workingDirectory: String?
    let program: SafeShellProgram
    let arguments: [String]
    let risk: SafeShellRisk
}

/// One zsh command line for the agent's terminal. Unlike the other
/// requests this is deliberately not an argv grammar: the owner chose a real
/// terminal, so the workspace access mode decides whether it runs, not parsing.
/// `terminalCommand` is the key no other helper request has.
struct TerminalRequest: Codable, Sendable {
    let workspacePath: String
    let workspaceIdentity: GitDirectoryIdentity
    let workingDirectory: String?
    let terminalCommand: String
    /// The user's own shell and environment. Nil keeps the fixed zsh
    /// environment (test hosts, or when the snapshot could not be taken).
    var userShell: UserShellLaunch? = nil
    var confinedTemporaryPaths: [String]? = nil
    /// Folders a confined command may read and never write: the folder the
    /// app saves this run's long command output in.
    var confinedReadOnlyPaths: [String]? = nil
    /// An empty file of the app's, outside everything a confined command can
    /// write. The helper writes one digit to it: which of the confinement
    /// profiles the command runs under (`ProjectTerminalPolicy.Confinement`).
    var confinedProfileReportPath: String? = nil
}

/// What the app saw of a shell snapshot when it closed the file it had just
/// written. The helper sources a snapshot only while the file it opened still
/// has exactly this identity, so text added, replaced or swapped in afterwards
/// never runs behind an approval for a different command.
struct UserShellSnapshotSeal: Codable, Sendable, Equatable {
    let device: Int64
    let inode: UInt64
    let size: Int64
    let modificationSeconds: Int64
    let modificationNanoseconds: Int64

    /// Nil unless the descriptor is a regular file of this user that no group
    /// or other account can write and that has one name.
    static func capture(descriptor: Int32) -> UserShellSnapshotSeal? {
        var status = stat()
        guard Darwin.fstat(descriptor, &status) == 0,
              status.st_mode & S_IFMT == S_IFREG,
              status.st_uid == getuid(),
              status.st_mode & 0o022 == 0,
              status.st_nlink == 1
        else { return nil }
        return UserShellSnapshotSeal(
            device: Int64(status.st_dev), inode: UInt64(status.st_ino), size: Int64(status.st_size),
            modificationSeconds: Int64(status.st_mtimespec.tv_sec),
            modificationNanoseconds: Int64(status.st_mtimespec.tv_nsec))
    }

    /// Opens the snapshot without following a link and returns the descriptor
    /// only when the opened file is the sealed one. The caller owns it.
    static func openVerified(path: String, seal: UserShellSnapshotSeal?) -> Int32? {
        guard let seal else { return nil }
        let descriptor = Darwin.open(path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK)
        guard descriptor >= 0 else { return nil }
        guard capture(descriptor: descriptor) == seal else {
            Darwin.close(descriptor)
            return nil
        }
        return descriptor
    }
}

/// The user's login shell reads its profile and rc file once per project
/// folder. Commands inherit the resulting exported variables, functions,
/// options and aliases.
struct UserShellLaunch: Codable, Sendable, Equatable {
    /// Absolute path of the account's shell (zsh, bash or sh).
    let shellPath: String
    /// Variables the login shell exported after reading its rc file.
    let environment: [String: String]
    /// Owner-only file with the shell's functions, options and aliases.
    let snapshotPath: String?
    /// The snapshot's identity when the app finished writing it. A snapshot
    /// without a seal is never sourced.
    var snapshotSeal: UserShellSnapshotSeal? = nil
}

enum UserShellPolicy {
    enum Kind: String, Sendable { case zsh, bash, sh }

    /// The helper request is limited to 64 KB; the environment rides in it.
    static let maximumEnvironmentBytes = 32 * 1_024

    static func kind(ofShellPath path: String) -> Kind? {
        guard path.hasPrefix("/") else { return nil }
        return Kind(rawValue: (path as NSString).lastPathComponent)
    }

    /// The command never waits for input that cannot arrive: stdin is closed,
    /// so a pager, editor or credential prompt would only hang until timeout.
    static let nonInteractiveEnvironment: [String: String] = [
        "TERM": "dumb",
        "NO_COLOR": "1",
        "CI": "1",
        "PAGER": "cat",
        "GIT_PAGER": "cat",
        "GIT_EDITOR": "true",
        "EDITOR": "true",
        "VISUAL": "true",
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_ASKPASS": "/usr/bin/false",
        "HOMEBREW_NO_AUTO_UPDATE": "1",
        // __pycache__ would count as a workspace change after every test run.
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUNBUFFERED": "1",
    ]

    /// Variables that describe the capturing shell rather than the user.
    static let capturedVariablesToDrop: Set<String> = [
        "LLMINI_PROCESS_OWNER", "PWD", "OLDPWD", "SHLVL", "_", "ZSH_EXECUTION_STRING", "LINES", "COLUMNS",
    ]

    /// Name parts that mark a variable as a credential.
    static let credentialNameParts = ["TOKEN", "SECRET", "KEY", "PASSWORD", "CREDENTIAL"]

    static func looksLikeCredential(_ name: String) -> Bool {
        let upper = name.uppercased()
        // Git's own numbered configuration names hold setting names, not secrets.
        if upper.range(of: "^GIT_CONFIG_KEY_[0-9]+$", options: .regularExpression) != nil { return false }
        return credentialNameParts.contains(where: upper.contains)
    }

    /// The environment of a command that runs without anyone's approval (a
    /// confined command in "Project folder" mode). Such a command gets a
    /// fixed environment that holds none of the user's variables; this also
    /// drops any credential-like name, so that a variable added to that
    /// environment later cannot hand a secret to an unapproved command.
    /// Commands the user approved, and every command in Full access, receive
    /// the user's environment unchanged: those modes already let a command
    /// read anything the user can.
    static func confinedEnvironment(_ environment: [String: String]) -> [String: String] {
        environment.filter { !looksLikeCredential($0.key) }
    }

    static func environment(
        for launch: UserShellLaunch, workspacePath: String, account: (name: String, home: String)?
    ) -> [String: String] {
        var environment = launch.environment
        for key in capturedVariablesToDrop { environment[key] = nil }
        if environment["PATH"]?.isEmpty ?? true {
            environment["PATH"] = "/opt/homebrew/bin:/opt/homebrew/sbin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
        }
        if environment["LANG"]?.isEmpty ?? true { environment["LANG"] = "en_US.UTF-8" }
        environment.merge(nonInteractiveEnvironment) { _, fixed in fixed }
        environment["SHELL"] = launch.shellPath
        environment["LLMINI_WORKSPACE"] = workspacePath
        if let account {
            environment["USER"] = account.name
            environment["LOGNAME"] = account.name
            environment["HOME"] = account.home
        }
        return environment
    }

    /// What the helper prints, and nothing else, when the snapshot it was told
    /// to use is not the file the app wrote. The command has not started.
    static let snapshotChangedMessage = "LLMmini did not run the command: the saved shell settings changed on disk after LLMmini wrote them, so they were not used. Run the command again; LLMmini reads the shell settings afresh."

    /// The single-digit descriptor the verified snapshot is handed to the
    /// shell on. `exec 9<&-` is portable only for one digit.
    static let snapshotDescriptor: Int32 = 9

    /// The snapshot is sourced first and the command runs through `eval`: zsh
    /// reads a whole `-c` string before running it, so an alias defined by the
    /// snapshot would not apply to a command written in the same string.
    /// pipefail keeps `swift test | tail` failing when the tests fail.
    ///
    /// The snapshot is read from the descriptor the helper verified, never
    /// from its path: a file swapped in after the check is not the one read.
    /// The descriptor is closed before the command runs.
    static func script(kind: Kind, sourcesSnapshot: Bool, command: String) -> String {
        var lines: [String] = []
        if sourcesSnapshot {
            let source = "/dev/fd/\(snapshotDescriptor)"
            lines.append("[ -r \(source) ] && . \(source) >/dev/null 2>&1")
            lines.append("exec \(snapshotDescriptor)<&-")
        }
        switch kind {
        case .zsh: lines.append("setopt pipefail")
        case .bash: lines.append("shopt -s expand_aliases; set -o pipefail")
        case .sh: lines.append("set -o pipefail 2>/dev/null")
        }
        lines.append("eval " + singleQuoted(command))
        return lines.joined(separator: "\n")
    }

    static func singleQuoted(_ text: String) -> String {
        "'" + text.replacingOccurrences(of: "'", with: "'\\''") + "'"
    }

    /// Startup files are not read again for each command: the snapshot already
    /// carries what they produced, and reading them per command is slow.
    static func arguments(kind: Kind, script: String) -> [String] {
        switch kind {
        case .zsh: return ["zsh", "-f", "-c", script]
        case .bash: return ["bash", "--noprofile", "--norc", "-c", script]
        case .sh: return ["sh", "-c", script]
        }
    }
}

enum TerminalCommandPolicy {
    static let maximumCommandBytes = 16 * 1_024

    static func validate(_ command: String) throws {
        guard !command.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw TerminalPolicyError.emptyCommand
        }
        guard command.utf8.count <= maximumCommandBytes else {
            throw TerminalPolicyError.commandTooLong(maximumCommandBytes)
        }
        guard !command.contains("\0") else { throw TerminalPolicyError.nulByte }
    }
}

enum TerminalPolicyError: Error, LocalizedError, Equatable, Sendable {
    case emptyCommand
    case commandTooLong(Int)
    case nulByte
    case timeoutOutOfRange(Int)

    var errorDescription: String? {
        switch self {
        case .emptyCommand:
            return "command is empty: pass the whole command line as one string, for example {\"command\": \"git log --oneline -5\"}"
        case .commandTooLong(let limit):
            return "command is longer than \(limit) bytes: write long content to a file with write_file, then run that file"
        case .nulByte:
            return "command contains a NUL byte"
        case .timeoutOutOfRange(let limit):
            return "timeout_seconds must be between 1 and \(limit)"
        }
    }
}

/// Pure validation shared by the app and the bundled helper. No shell string
/// is ever parsed: every accepted invocation maps to one fixed executable and
/// a command-specific argv grammar.
enum SafeShellCommandPolicy {
    static let maximumArguments = 64
    static let maximumArgumentBytes = 4_096

    struct ValidatedInvocation: Equatable, Sendable {
        let program: SafeShellProgram
        let arguments: [String]
        /// Indexes in `arguments` that are workspace-relative file operands.
        let pathArgumentIndexes: [Int]
        let risk: SafeShellRisk
    }

    static func classify(programName: String) -> SafeShellRisk {
        if SafeShellProgram(rawValue: programName) != nil { return .readOnly }
        let command = programName.lowercased()
        if ["curl", "wget", "ssh", "scp", "sftp", "nc", "netcat", "ftp", "telnet"]
            .contains(command) {
            return .network
        }
        if ["rm", "rmdir", "mv", "cp", "dd", "chmod", "chown", "kill", "pkill", "mkfs"]
            .contains(command) {
            return .destructive
        }
        return .unsupported
    }

    static func validate(
        program: SafeShellProgram,
        arguments: [String]
    ) throws -> ValidatedInvocation {
        guard arguments.count <= maximumArguments else {
            throw SafeShellPolicyError.tooManyArguments
        }
        for argument in arguments {
            guard argument.utf8.count <= maximumArgumentBytes,
                  !argument.contains("\0"),
                  !argument.unicodeScalars.contains(where: {
                      $0.value < 0x20 || $0.value == 0x7F
            })
            else { throw SafeShellPolicyError.invalidArgument }
        }

        // Common head/tail shorthand is one argv token (`-80`), not shell
        // syntax. Canonicalize it before the command grammar and path indexes
        // are evaluated, so it cannot fall through as a bogus file operand.
        let arguments = try normalizedArguments(
            program: program,
            arguments: arguments
        )

        let paths: [Int]
        switch program {
        case .pwd:
            guard arguments.isEmpty else {
                throw grammarError(
                    program: program,
                    arguments: arguments,
                    reason: "pwd accepts no arguments",
                    expected: "pwd"
                )
            }
            paths = []

        case .ls:
            let allowed = Set(["-1", "-a", "-l", "-la", "-al"])
            paths = try optionThenPaths(
                arguments,
                program: program,
                allowedOptions: allowed,
                expected: "ls [-1|-a|-l|-la|-al] [workspace-relative-path ...]"
            )

        case .head, .tail:
            var index = 0
            if arguments.first == "-n" {
                guard arguments.count >= 3,
                      let count = Int(arguments[1]),
                      (1...10_000).contains(count)
                else {
                    throw grammarError(
                        program: program,
                        arguments: arguments,
                        reason: "the line count must be an integer from 1 through 10000 followed by a file",
                        expected: "\(program.rawValue) -n N <workspace-relative-file> (\(program.rawValue) -N is also accepted)"
                    )
                }
                index = 2
            }
            guard index < arguments.count else {
                throw grammarError(
                    program: program,
                    arguments: arguments,
                    reason: "a workspace-relative file operand is required",
                    expected: "\(program.rawValue) -n N <workspace-relative-file> (\(program.rawValue) -N is also accepted)"
                )
            }
            paths = Array(index..<arguments.count)

        case .wc:
            let allowed = Set(["-c", "-l", "-m", "-w"])
            paths = try optionThenPaths(
                arguments,
                program: program,
                allowedOptions: allowed,
                requiresPath: true,
                expected: "wc [-c|-l|-m|-w] <workspace-relative-file>"
            )

        case .grep:
            let allowed = Set(["-E", "-F", "-i", "-l", "-L", "-n", "-v"])
            var index = 0
            while index < arguments.count, arguments[index].hasPrefix("-") {
                guard allowed.contains(arguments[index]) else {
                    throw grammarError(
                        program: program,
                        arguments: arguments,
                        reason: "option \(arguments[index]) is not in the read-only allowlist",
                        expected: "grep [-E|-F|-i|-l|-L|-n|-v] <pattern> <workspace-relative-file>"
                    )
                }
                index += 1
            }
            guard index + 1 < arguments.count else {
                throw grammarError(
                    program: program,
                    arguments: arguments,
                    reason: "grep requires a pattern and at least one file",
                    expected: "grep [-E|-F|-i|-l|-L|-n|-v] <pattern> <workspace-relative-file>"
                )
            }
            // `index` is the literal pattern. Every remaining value is a
            // descriptor-verified workspace file and recursive modes are absent.
            paths = Array((index + 1)..<arguments.count)

        case .plutil:
            guard arguments.count >= 2,
                  arguments[0] == "-lint" || arguments[0] == "-p"
            else {
                throw grammarError(
                    program: program,
                    arguments: arguments,
                    reason: "plutil requires -lint or -p followed by a file",
                    expected: "plutil -lint|-p <workspace-relative-file>"
                )
            }
            paths = Array(1..<arguments.count)
        }

        var operandIndexes: [Int] = []
        for index in paths {
            // `.` and `./` name the working directory the helper has already
            // bound to a verified descriptor. Such an operand needs no path
            // resolution and no descriptor substitution, so it is deliberately
            // not a path operand.
            if isCurrentDirectoryOperand(arguments[index]) { continue }
            try validateRelativePath(arguments[index])
            operandIndexes.append(index)
        }
        return ValidatedInvocation(
            program: program,
            arguments: arguments,
            pathArgumentIndexes: operandIndexes,
            risk: .readOnly
        )
    }

    static func isCurrentDirectoryOperand(_ path: String) -> Bool {
        path == "." || path == "./"
    }

    /// `.` and `./` are aliases for the descriptor-bound workspace root when
    /// supplied as cwd. The strict component validator remains unchanged for
    /// every real relative path.
    static func normalizedWorkingDirectory(_ path: String?) throws -> String? {
        guard let path else { return nil }
        if isCurrentDirectoryOperand(path) { return nil }
        try validateRelativePath(path)
        return path
    }

    static func validateRelativePath(_ path: String) throws {
        guard !path.isEmpty, !path.hasPrefix("/"), !path.hasSuffix("/") else {
            throw SafeShellPolicyError.unsafePath(path)
        }
        let components = path.split(separator: "/", omittingEmptySubsequences: false)
        guard !components.isEmpty,
              components.count <= 128,
              components.allSatisfy({
                  !$0.isEmpty && $0 != "." && $0 != ".." && $0.utf8.count <= 255
              })
        else { throw SafeShellPolicyError.unsafePath(path) }
    }

    private static func optionThenPaths(
        _ arguments: [String],
        program: SafeShellProgram,
        allowedOptions: Set<String>,
        requiresPath: Bool = false,
        expected: String
    ) throws -> [Int] {
        var index = 0
        while index < arguments.count, arguments[index].hasPrefix("-") {
            guard allowedOptions.contains(arguments[index]) else {
                throw grammarError(
                    program: program,
                    arguments: arguments,
                    reason: "option \(arguments[index]) is not in the read-only allowlist",
                    expected: expected
                )
            }
            index += 1
        }
        if requiresPath, index == arguments.count {
            throw grammarError(
                program: program,
                arguments: arguments,
                reason: "a workspace-relative file operand is required",
                expected: expected
            )
        }
        return Array(index..<arguments.count)
    }

    private static func normalizedArguments(
        program: SafeShellProgram,
        arguments: [String]
    ) throws -> [String] {
        guard program == .head || program == .tail,
              let first = arguments.first,
              first != "-n",
              first.hasPrefix("-")
        else { return arguments }
        let digits = first.dropFirst()
        guard !digits.isEmpty, digits.allSatisfy(\.isNumber) else {
            throw grammarError(
                program: program,
                arguments: arguments,
                reason: "the first option must be -n N or the shorthand -N",
                expected: "\(program.rawValue) -n N <workspace-relative-file> (\(program.rawValue) -N is also accepted)"
            )
        }
        guard let count = Int(digits), (1...10_000).contains(count) else {
            throw grammarError(
                program: program,
                arguments: arguments,
                reason: "the line count must be an integer from 1 through 10000",
                expected: "\(program.rawValue) -n N <workspace-relative-file> (\(program.rawValue) -N is also accepted)"
            )
        }
        return ["-n", String(count)] + Array(arguments.dropFirst())
    }

    private static func grammarError(
        program: SafeShellProgram,
        arguments: [String],
        reason: String,
        expected: String
    ) -> SafeShellPolicyError {
        .invalidGrammar(
            program: program.rawValue,
            received: arguments,
            reason: reason,
            expected: expected
        )
    }
}

enum SafeShellPolicyError: Error, LocalizedError, Equatable, Sendable {
    case unsupportedProgram(String)
    case tooManyArguments
    case invalidArgument
    case invalidArguments(String)
    case invalidGrammar(
        program: String,
        received: [String],
        reason: String,
        expected: String
    )
    case unsafeOption(String)
    case unsafePath(String)
    case missingPath

    var errorDescription: String? {
        switch self {
        case .unsupportedProgram(let name): return "Command is not allowlisted: \(name)"
        case .tooManyArguments: return "Command has too many arguments."
        case .invalidArgument: return "Command contains an invalid argument."
        case .invalidArguments(let name): return "Invalid arguments for \(name)."
        case .invalidGrammar(let program, let received, let reason, let expected):
            let rendered = received.isEmpty ? "(none)" : received.joined(separator: " ")
            return "Rejected \(program) arguments `\(rendered)`: \(reason). Use: \(expected)."
        case .unsafeOption(let option): return "Command option is not allowed: \(option)"
        case .unsafePath(let path): return "Unsafe workspace-relative command path: \(path)"
        case .missingPath: return "Command requires at least one workspace-relative file path."
        }
    }
}

/// Where a repository keeps its configuration and hooks, read from the files
/// without running git (which would itself act on that configuration).
enum GitRepositoryLayout {
    static let maximumConfigurationBytes = 256 * 1_024

    /// The directory that holds `config` and `hooks` for the working tree
    /// whose top folder is `top`: `.git` itself, or for a linked work tree
    /// the main repository that its `.git` file leads to.
    static func commonDirectory(forWorkTree top: URL) -> URL? {
        let marker = top.appendingPathComponent(".git")
        var status = stat()
        guard lstat(marker.path, &status) == 0 else { return nil }
        var directory = marker
        if status.st_mode & S_IFMT == S_IFREG {
            guard let text = boundedText(at: marker), let line = text.split(separator: "\n").first,
                  line.hasPrefix("gitdir:") else { return nil }
            let path = line.dropFirst("gitdir:".count).trimmingCharacters(in: .whitespaces)
            directory = path.hasPrefix("/") ? URL(fileURLWithPath: path) : top.appendingPathComponent(path)
        } else if status.st_mode & S_IFMT != S_IFDIR { return nil }
        if let common = boundedText(at: directory.appendingPathComponent("commondir")) {
            let path = common.trimmingCharacters(in: .whitespacesAndNewlines)
            directory = path.hasPrefix("/") ? URL(fileURLWithPath: path) : directory.appendingPathComponent(path)
        }
        return directory.standardizedFileURL
    }

    /// The nearest repository at or above `directory`, the way git finds it.
    static func enclosingRepository(of directory: URL) -> (top: URL, common: URL)? {
        var current = directory.standardizedFileURL
        for _ in 0..<64 {
            var status = stat()
            if lstat(current.appendingPathComponent(".git").path, &status) == 0 {
                return commonDirectory(forWorkTree: current).map { (current, $0) }
            }
            let parent = current.deletingLastPathComponent()
            if parent.path == current.path { return nil }
            current = parent
        }
        return nil
    }

    static func boundedText(at url: URL) -> String? {
        guard let handle = try? FileHandle(forReadingFrom: url) else { return nil }
        defer { try? handle.close() }
        guard let data = try? handle.read(upToCount: maximumConfigurationBytes) else { return nil }
        return String(decoding: data, as: UTF8.self)
    }

    /// The user's own configuration files; the one that wins comes first.
    static var globalConfigurations: [URL] {
        let home = FileManager.default.homeDirectoryForCurrentUser
        return [home.appendingPathComponent(".gitconfig"), home.appendingPathComponent(".config/git/config")]
    }

    /// The last value of `key` in `[section]` of a Git configuration file,
    /// read the way git reads it for the repository whose Git directory is
    /// `gitDirectory`: a file named by `[include]` is read at the place it
    /// is named, and one named by `[includeIf "gitdir:…"]` when the pattern
    /// matches. Enough of the format for a path or a word: a setting on the
    /// section's own line, quotes, comments, case. Other `includeIf`
    /// conditions (a branch, a remote) are not followed.
    static func value(
        _ key: String, section: String, inConfigurationAt url: URL, gitDirectory: URL? = nil, depth: Int = 0
    ) -> String? {
        guard depth < 6, let text = boundedText(at: url) else { return nil }
        let wantedSection = section.lowercased(), wantedKey = key.lowercased()
        var current = "", condition: String?, found: String?
        for raw in text.split(whereSeparator: \.isNewline) {
            var line = raw.trimmingCharacters(in: .whitespaces)
            if line.hasPrefix("[") {
                guard let close = line.firstIndex(of: "]") else { continue }
                // `[section]` or `[section "subsection"]`.
                let header = line[line.index(after: line.startIndex)..<close]
                current = header.prefix { $0 != " " && $0 != "\t" && $0 != "\"" }.lowercased()
                condition = nil
                if let open = header.firstIndex(of: "\""), let end = header.lastIndex(of: "\""), open < end {
                    condition = String(header[header.index(after: open)..<end])
                }
                // A setting may follow on the same line: `[core] hooksPath = .githooks`.
                line = line[line.index(after: close)...].trimmingCharacters(in: .whitespaces)
                if line.isEmpty { continue }
            }
            guard let equals = line.firstIndex(of: "=") else { continue }
            let name = line[..<equals].trimmingCharacters(in: .whitespaces).lowercased()
            var value = line[line.index(after: equals)...].trimmingCharacters(in: .whitespaces)
            if value.hasPrefix("\"") {
                value = String(value.dropFirst().prefix { $0 != "\"" })
            } else if let comment = value.firstIndex(where: { $0 == "#" || $0 == ";" }) {
                value = value[..<comment].trimmingCharacters(in: .whitespaces)
            }
            if name == "path", current == "include"
                || (current == "includeif" && includes(condition, gitDirectory: gitDirectory, configuration: url)) {
                let included = resolved(value, relativeTo: url.deletingLastPathComponent())
                if let inner = Self.value(key, section: section, inConfigurationAt: included,
                                          gitDirectory: gitDirectory, depth: depth + 1) {
                    found = inner
                }
                continue
            }
            if current == wantedSection, condition == nil, name == wantedKey { found = value }
        }
        return found
    }

    /// A path from a configuration file: `~/` is the user's home, and any
    /// other path that is not absolute is relative to `directory`.
    static func resolved(_ path: String, relativeTo directory: URL) -> URL {
        if path == "~" || path.hasPrefix("~/") {
            return URL(fileURLWithPath: FileManager.default.homeDirectoryForCurrentUser.path + path.dropFirst())
        }
        return path.hasPrefix("/") ? URL(fileURLWithPath: path) : directory.appendingPathComponent(path)
    }

    /// `includeIf "gitdir:<pattern>"` and `gitdir/i:`, with git's rules for
    /// the pattern. Any other condition is not followed.
    private static func includes(_ condition: String?, gitDirectory: URL?, configuration: URL) -> Bool {
        guard let condition, let gitDirectory else { return false }
        var pattern = "", flags: Int32 = 0
        if condition.hasPrefix("gitdir:") {
            pattern = String(condition.dropFirst("gitdir:".count))
        } else if condition.hasPrefix("gitdir/i:") {
            pattern = String(condition.dropFirst("gitdir/i:".count))
            flags = FNM_CASEFOLD
        } else {
            return false
        }
        if pattern == "~" || pattern.hasPrefix("~/") {
            pattern = FileManager.default.homeDirectoryForCurrentUser.path + pattern.dropFirst()
        } else if pattern.hasPrefix("./") {
            pattern = configuration.deletingLastPathComponent().path + pattern.dropFirst()
        } else if !pattern.hasPrefix("/") {
            pattern = "**/" + pattern
        }
        if pattern.hasSuffix("/") { pattern += "**" }
        // Without FNM_PATHNAME a star crosses "/", which is what "**" means.
        return [gitDirectory.path, ProjectTerminalPolicy.canonicalPath(gitDirectory)].contains { path in
            fnmatch(pattern, path, flags) == 0
        }
    }

    /// Where git looks for the hooks of `repository`: a path given on the
    /// command line, then `core.hooksPath` of the repository, then of the
    /// user's own configuration, then `hooks` in the repository. A relative
    /// path starts at the top of the work tree. Nil when the path is
    /// `/dev/null`: no hooks run. The sentence in a git command's approval
    /// and the protected hooks folder are both read from here, so the two
    /// cannot disagree.
    static func hooksDirectory(
        of repository: (top: URL, common: URL), explicit: String? = nil,
        globalConfigurations: [URL] = GitRepositoryLayout.globalConfigurations
    ) -> URL? {
        let configured = explicit
            ?? value("hookspath", section: "core", inConfigurationAt: repository.common.appendingPathComponent("config"),
                     gitDirectory: repository.common)
            ?? globalConfigurations.lazy.compactMap {
                value("hookspath", section: "core", inConfigurationAt: $0, gitDirectory: repository.common)
            }.first
        guard let configured, !configured.isEmpty else { return repository.common.appendingPathComponent("hooks") }
        if configured == "/dev/null" { return nil }
        return resolved(configured, relativeTo: repository.top)
    }
}

/// Project paths that decide what later commands and later runs do: Git's
/// own data (configuration, hooks) runs programs on the next git command, and
/// the files LLMmini loads into prompts become instructions for every later
/// run. A change to one of them always asks, in every access mode. Reading
/// them is not affected.
///
/// Everything is relative to the project root, and only what is really used
/// counts: `.git` anywhere below the root (a nested repository runs its own
/// hooks), `.llmini` at the root, and the files the two loaders read —
/// `WorkspaceInstructionRuntime.rankedPaths` and the `SKILL.md` files of
/// `WorkspaceSkillRuntime`. A vendored `AGENTS.md` in a subfolder is never
/// loaded and is an ordinary file; so is anything above the root.
enum ProtectedWorkspacePaths {
    /// The name as the least strict volume a project can live on compares it.
    /// A volume that does not tell case apart does not stop at upper and
    /// lower case: after canonical normalisation it folds the name in full,
    /// so to APFS `ſ` is `s`, the Kelvin sign is `k`, `ß` is `ss`, and the
    /// ligatures `ﬁ` and `ﬆ` are `fi` and `st`. Lower case, upper case and
    /// lower case again gives that folding for every character such a volume
    /// equates with plain letters (`testEveryCharacterTheVolumeEquatesWithALetterIsFoldedTheSameWay`
    /// asks the volume). Where this folds more than the volume does (a
    /// dotless `ı` becomes `i`) a name asks once too often, never once too
    /// seldom. Characters HFS+ ignores (zero-width joiners and the like) and
    /// the trailing dots and spaces FAT and SMB volumes drop are left out.
    ///
    /// This is how a name that does not exist yet is compared. A name that
    /// exists is also put to the volume itself (`sameEntry(_:_:in:)`).
    static func canonicalName(_ component: String) -> String {
        let folded = component.precomposedStringWithCanonicalMapping.lowercased().uppercased().lowercased()
            .precomposedStringWithCanonicalMapping
        var scalars = String.UnicodeScalarView()
        for scalar in folded.unicodeScalars
        where !scalar.properties.isDefaultIgnorableCodePoint && scalar.properties.generalCategory != .format {
            scalars.append(scalar)
        }
        var name = String(scalars)
        while let last = name.last, last == "." || last == " " { name.removeLast() }
        return name
    }

    /// `name`, or the short alias FAT volumes also answer to (`GIT~1`).
    private static func names(_ canonical: String, _ name: String) -> Bool {
        if canonical == name { return true }
        let alias = name.drop { $0 == "." } + "~"
        return canonical.hasPrefix(alias) && canonical.dropFirst(alias.count).first?.isNumber == true
    }

    /// True when the entry `component` of `folder` is the very entry the
    /// volume gives for `name` there. Which spellings are one name is the
    /// volume's decision (case, composed characters, `ſ` for `s`, a short
    /// alias, and whatever another format adds); asking it holds for all of
    /// them. Both must exist; a second name of one file (a hard link) counts.
    static func sameEntry(_ component: String, _ name: String, in folder: URL) -> Bool {
        guard component != ".", component != ".." else { return false }
        var wanted = stat(), given = stat()
        guard lstat(folder.appendingPathComponent(name).path, &wanted) == 0,
              lstat(folder.appendingPathComponent(component).path, &given) == 0 else { return false }
        return wanted.st_dev == given.st_dev && wanted.st_ino == given.st_ino
    }

    /// A project-relative path whose parts can be asked what they are: by
    /// their spelling, folded the way volumes fold names, and, for a part
    /// that exists below `root`, by what the volume itself says.
    private struct Spelled {
        let parts: [String]
        let folded: [String]
        let root: URL?

        init(_ relativePath: String, root: URL?) {
            parts = relativePath.split(separator: "/", omittingEmptySubsequences: true).map(String.init)
            folded = parts.map(ProtectedWorkspacePaths.canonicalName)
            self.root = root
        }

        var count: Int { parts.count }

        /// Part `index` is `name` (given folded), or the FAT alias of it;
        /// or it exists and is the entry the volume gives for `onDisk`, the
        /// name as whoever reads it later will open it.
        func isNamed(_ index: Int, _ name: String, onDisk: String? = nil, alias: Bool = false) -> Bool {
            if alias ? ProtectedWorkspacePaths.names(folded[index], name) : folded[index] == name { return true }
            guard let root else { return false }
            let folder = parts[..<index].reduce(root) { $0.appendingPathComponent($1) }
            return ProtectedWorkspacePaths.sameEntry(parts[index], onDisk ?? name, in: folder)
        }

        /// The first `length` parts are the first of `names`, one for one;
        /// `onDisk` holds the same names as they are stored.
        func begins(with names: [String], onDisk: [String]? = nil, length: Int? = nil) -> Bool {
            let length = length ?? names.count
            guard length <= count, length <= names.count else { return false }
            let stored = onDisk?.count == names.count ? onDisk : nil
            return (0..<length).allSatisfy { isNamed($0, names[$0], onDisk: stored?[$0]) }
        }
    }

    /// `url` as the volume stores it, from the project root: every part
    /// that exists under the name it has on disk, however it was spelled
    /// and through whatever link, and the parts that do not exist yet as
    /// written. Nil when it cannot be resolved or is not below the root.
    static func storedPath(of url: URL, root: URL) -> String? {
        guard let location = ProjectTerminalPolicy.realLocation(of: url) else { return nil }
        let base = ProjectTerminalPolicy.canonicalPath(root)
        if location == base { return "" }
        guard location.hasPrefix(base + "/") else { return nil }
        return String(location.dropFirst(base.count + 1))
    }

    /// Root-level files the instruction loader reads, as it opens them.
    static let instructionFileNames = ["AGENTS.md", "CLAUDE.md"]
    /// Folders whose `<name>/SKILL.md` files the skill loader reads.
    static let skillRoots: [[String]] = [[".agents", "skills"], ["skills"]]
    static let skillFileName = "SKILL.md"
    static let skillFile = "skill.md"

    /// What is protected in one project.
    struct Rules: Sendable, Equatable {
        /// The folder the repository's `core.hooksPath` names (`.husky`,
        /// `.githooks`), from the project root; empty when hooks live in
        /// `.git/hooks` or outside the project. Its scripts run on the next
        /// commit or push like those in `.git/hooks`.
        var hooksFolder: [String] = []
        /// The same folder under the names it has on disk, for the kernel
        /// rule: on a volume that tells case apart only that spelling is it.
        var storedHooksFolder: [String] = []
        /// The project these rules were read for. With it, a part of a path
        /// that exists is also put to the volume: whatever spelling the
        /// volume takes for a protected name is that name.
        var root: URL?

        /// True when `relativePath` (from the project root) names Git data,
        /// a hook script, or a file that is loaded into prompts.
        func isProtected(relativePath: String) -> Bool {
            let path = Spelled(relativePath, root: root)
            guard path.count > 0 else { return false }
            if (0..<path.count).contains(where: { path.isNamed($0, ".git", alias: true) }) { return true }
            if !hooksFolder.isEmpty, path.begins(with: hooksFolder, onDisk: storedHooksFolder) { return true }
            if path.isNamed(0, ".llmini", alias: true) { return true }
            if path.count == 1, ProtectedWorkspacePaths.instructionFileNames.contains(where: {
                path.isNamed(0, ProtectedWorkspacePaths.canonicalName($0), onDisk: $0)
            }) { return true }
            for skills in ProtectedWorkspacePaths.skillRoots
            where path.count == skills.count + 2 && path.begins(with: skills)
                && path.isNamed(path.count - 1, ProtectedWorkspacePaths.skillFile,
                                onDisk: ProtectedWorkspacePaths.skillFileName) { return true }
            return false
        }

        /// True when a folder moved to or away from `relativePath` would add
        /// or remove protected files with it: the path is a folder on the way
        /// to a skill file.
        func leadsToProtected(relativePath: String) -> Bool {
            let path = Spelled(relativePath, root: root)
            guard path.count > 0 else { return false }
            if path.count < hooksFolder.count,
               path.begins(with: hooksFolder, onDisk: storedHooksFolder, length: path.count) { return true }
            return ProtectedWorkspacePaths.skillRoots.contains { skills in
                path.count <= skills.count + 1 && path.begins(with: skills, length: min(path.count, skills.count))
            }
        }

        /// The same rules for the kernel, which sees the real path after
        /// every link has been followed: a confined command cannot write
        /// these even when a link is swapped after the path check. Every
        /// rule starts at the project root, so a project stored under a
        /// folder named `.git` or `.llmini` is not affected.
        ///
        /// On a volume that does not tell case apart the kernel compares a
        /// path with a rule the way that volume compares names: a rule for
        /// `agents.md` also stops `AGENTſ.md`, for a file that exists and
        /// for one that would be created (measured, and pinned by
        /// `testTheKernelRuleHoldsForSpellingsTheVolumeEquates`). The
        /// classes below are for a volume that does tell case apart.
        func sandboxDenial(canonicalRoot: String) -> String {
            func insensitive(_ text: String) -> String {
                text.map { character -> String in
                    let lower = character.lowercased(), upper = character.uppercased()
                    guard lower != upper, lower.count == 1, upper.count == 1 else {
                        return ProtectedWorkspacePaths.regexEscaped(String(character))
                    }
                    // A bracket holds single bytes. A letter outside ASCII
                    // is several, so in a bracket it never matched; such a
                    // pair is written as two alternatives.
                    if lower.utf8.count == 1, upper.utf8.count == 1 { return "[\(lower)\(upper)]" }
                    return "(\(ProtectedWorkspacePaths.regexEscaped(lower))|\(ProtectedWorkspacePaths.regexEscaped(upper)))"
                }.joined()
            }
            let root = ProtectedWorkspacePaths.regexEscaped(canonicalRoot == "/" ? "" : canonicalRoot)
            var patterns = [
                "^\(root)/(.*/)?\(insensitive(".git"))(/.*)?$",
                "^\(root)/\(insensitive(".llmini"))(/.*)?$",
                "^\(root)/\(insensitive("agents.md"))(/.*)?$",
                "^\(root)/\(insensitive("claude.md"))(/.*)?$",
                "^\(root)/(\(insensitive(".agents"))/)?\(insensitive("skills"))/[^/]+/\(insensitive("skill.md"))$",
            ]
            if !hooksFolder.isEmpty {
                let folded = hooksFolder.map(insensitive).joined(separator: "/")
                let stored = storedHooksFolder.count == hooksFolder.count
                    ? storedHooksFolder.map(insensitive).joined(separator: "/") : folded
                patterns.append("^\(root)/\(stored == folded ? folded : "(\(folded)|\(stored))")(/.*)?$")
            }
            return "(deny file-write* " + patterns.map { "(regex \(ProtectedWorkspacePaths.sandboxString($0)))" }
                .joined(separator: " ") + ")"
        }
    }

    /// The repository is the one the project root is in, which may start
    /// above the root (a project that is one folder of a larger repository).
    static func rules(
        forRoot root: URL, globalConfigurations: [URL] = GitRepositoryLayout.globalConfigurations
    ) -> Rules {
        var rules = Rules()
        rules.root = root
        if let repository = GitRepositoryLayout.enclosingRepository(of: root),
           let hooks = GitRepositoryLayout.hooksDirectory(of: repository, globalConfigurations: globalConfigurations) {
            rules.storedHooksFolder = storedHooksFolder(at: hooks, root: root)
            rules.hooksFolder = rules.storedHooksFolder.map(canonicalName)
        }
        return rules
    }

    /// The hooks directory as a folder below the project root. Empty when
    /// it is outside the project, or inside `.git`, which is protected as a
    /// whole already. husky sets the path to `.husky/_`, whose stubs run the
    /// scripts one level up, so the folder that counts is `.husky`.
    static func hooksFolder(at directory: URL, root: URL) -> [String] {
        storedHooksFolder(at: directory, root: root).map(canonicalName)
    }

    /// The same folder under the names its parts have on disk.
    static func storedHooksFolder(at directory: URL, root: URL) -> [String] {
        let location = ProjectTerminalPolicy.realLocation(of: directory) ?? directory.standardizedFileURL.path
        let base = ProjectTerminalPolicy.canonicalPath(root)
        guard location.hasPrefix(base + "/") else { return [] }
        var parts = location.dropFirst(base.count + 1).split(separator: "/", omittingEmptySubsequences: true).map(String.init)
        guard !parts.isEmpty, !parts.contains(".."), !parts.contains(".") else { return [] }
        if parts.count > 1, parts[parts.count - 1] == "_" { parts.removeLast() }
        return names(canonicalName(parts[0]), ".git") ? [] : parts
    }

    /// `core.hooksPath` as written, for a repository whose work tree is the
    /// project root.
    static func hooksFolder(_ configured: String, root: URL) -> [String] {
        guard configured != "/dev/null" else { return [] }
        return hooksFolder(at: GitRepositoryLayout.resolved(configured, relativeTo: root), root: root)
    }

    static func regexEscaped(_ text: String) -> String {
        var result = ""
        for character in text {
            if "\\.[](){}*+?|^$".contains(character) { result.append("\\") }
            result.append(character)
        }
        return result
    }

    /// A string literal of the sandbox profile language.
    static func sandboxString(_ value: String) -> String {
        "\"" + value.replacingOccurrences(of: "\\", with: "\\\\")
            .replacingOccurrences(of: "\"", with: "\\\"") + "\""
    }
}

/// Only this narrow grammar can run automatically in project mode. Unknown
/// programs (including scripts and build hooks) require explicit approval.
/// The helper additionally enforces a kernel write boundary against races.
enum ProjectTerminalPolicy {
    /// Options that change only what is printed, or let `mkdir` make the
    /// folders on the way. `ls -L` and `-H` follow links, `mkdir -m` takes a
    /// value, and every option of a program that writes or removes still asks.
    private static let harmlessOptions: [String: Set<Character>] = [
        "ls": Set("1AaCdFGghiklnopqRrSsTtu"),
        "cat": Set("benstuv"),
        "mkdir": Set("pv"),
    ]

    static func harmlessOption(_ word: String, for program: String) -> Bool {
        guard let letters = harmlessOptions[program], word.count > 1, !word.hasPrefix("--") else { return false }
        return word.dropFirst().allSatisfy(letters.contains)
    }

    /// `ignoringProtection` answers a different question: would this command
    /// be permitted if no project path were protected? It is never used to
    /// run anything; it tells a refusal for a protected path from any other.
    ///
    /// `readOnlyRoots` are folders outside the project that `cat`, `ls` and
    /// an input redirection may read; nothing is ever written there.
    static func permits(
        _ command: String, root: URL, cwd: String?, temporaryRoots: [URL], readOnlyRoots: [URL] = [],
        ignoringProtection: Bool = false
    ) -> Bool {
        guard !command.contains(where: { "\n\r;$`|&(){}[]*?~\\".contains($0) }) else { return false }
        // Words end where zsh ends them: at a space or a tab. Any other
        // control character is refused, and every other kind of space (a
        // non-breaking space, an ideographic space) is part of its word, as
        // it is for the shell. `Character.isWhitespace` is not zsh's rule: a
        // word it would split here is one path to the shell.
        guard !command.unicodeScalars.contains(where: { ($0.value < 0x20 && $0.value != 0x09) || $0.value == 0x7F }) else {
            return false
        }
        var words: [String] = [], word = "", quote: Character?
        for character in command {
            if let current = quote {
                if character == current { quote = nil } else { word.append(character) }
            } else if character == "\"" || character == "'" { quote = character }
            else if character == " " || character == "\t" {
                if !word.isEmpty { words.append(word); word = "" }
            } else if character == ">" || character == "<" {
                if !word.isEmpty { words.append(word); word = "" }
                words.append(String(character))
            } else { word.append(character) }
        }
        guard quote == nil else { return false }
        if !word.isEmpty { words.append(word) }
        guard let program = words.first,
              ["pwd", "echo", "printf", "cat", "ls", "mkdir", "touch", "cp", "mv", "rm", "rmdir"].contains(program)
        else { return false }
        let base = root.appendingPathComponent(cwd ?? ".").standardizedFileURL
        let roots = ([root] + temporaryRoots).map(canonicalPath)
        let rules = ProtectedWorkspacePaths.rules(forRoot: root)
        // The project root as it may be written, for the name an operand was
        // given before any link in it is followed.
        let writtenRoots = Set([root.standardizedFileURL.path, root.path, roots[0]])
        /// The operand's real location below one of the roots, or nil when it
        /// is outside all of them. `relative` is its path from the project
        /// root, as resolved and as written; both are nil in the scratch
        /// folder, where nothing is protected.
        func located(_ operand: String) -> (path: String, relative: [String])? {
            guard !operand.split(separator: "/").contains("..") else { return nil }
            let url = operand.hasPrefix("/") ? URL(fileURLWithPath: operand) : base.appendingPathComponent(operand)
            guard let path = realLocation(of: url) else { return nil }
            guard let index = roots.firstIndex(where: { path == $0 || path.hasPrefix($0 + "/") }) else { return nil }
            guard index == 0 else { return (path, []) }
            var relative = [String(path.dropFirst(roots[0].count))]
            let written = url.standardizedFileURL.path
            if let prefix = writtenRoots.first(where: { written == $0 || written.hasPrefix($0 + "/") }) {
                relative.append(String(written.dropFirst(prefix.count)))
            }
            return (path, relative)
        }
        let readOnly = readOnlyRoots.compactMap { realLocation(of: $0) }
        func readable(_ operand: String) -> Bool {
            if located(operand) != nil { return true }
            guard !readOnly.isEmpty, operand.hasPrefix("/"), !operand.split(separator: "/").contains(".."),
                  let path = realLocation(of: URL(fileURLWithPath: operand)) else { return false }
            return readOnly.contains { path == $0 || path.hasPrefix($0 + "/") }
        }
        // Git data and files loaded into prompts always ask before a change,
        // by the name written and by the name it resolves to. Reading them
        // (`cat AGENTS.md`, `ls .git`) stays as it was.
        func protected(_ location: (path: String, relative: [String])) -> Bool {
            !ignoringProtection && location.relative.contains { rules.isProtected(relativePath: $0) }
        }
        func writable(_ operand: String) -> Bool { located(operand).map { !protected($0) } ?? false }
        func isDirectory(_ path: String) -> Bool {
            var status = stat()
            return stat(path, &status) == 0 && status.st_mode & S_IFMT == S_IFDIR
        }
        guard readable(base.path) else { return false }
        var redirect: String?
        var operands: [String] = []
        for operand in words.dropFirst() {
            if operand == ">" || operand == "<" { redirect = operand; continue }
            if let kind = redirect {
                guard kind == ">" ? writable(operand) : readable(operand) else { return false }
                redirect = nil
            } else if program != "echo" && program != "printf" && program != "pwd" {
                // Restrict options too: cp -R can traverse links in source trees.
                // The ones that only change what is printed are let through:
                // a model's first command is `ls -la`, and asking about it
                // stopped a scheduled run that nobody was there to answer.
                if operand.hasPrefix("-") {
                    guard harmlessOption(operand, for: program) else { return false }
                    continue
                }
                operands.append(operand)
            }
        }
        guard redirect == nil else { return false }
        switch program {
        case "cat", "ls":
            return operands.allSatisfy(readable)
        case "cp", "mv":
            // The last operand is written; `mv` also removes its sources. A
            // copy or move into a folder creates the source's own name there,
            // and a moved folder takes its files with it.
            guard operands.count >= 2, let destination = operands.last, let target = located(destination),
                  !protected(target) else { return false }
            for source in operands.dropLast() {
                guard let from = located(source), program == "cp" || !protected(from) else { return false }
                let name = (source as NSString).lastPathComponent
                // In a folder the file lands on the entry of that name, which
                // may be there already under another spelling.
                var landing = target.relative
                if isDirectory(target.path) {
                    guard let inside = located(destination.hasSuffix("/") ? destination + name : destination + "/" + name)
                    else { return false }
                    landing = inside.relative
                }
                if ignoringProtection { continue }
                if landing.contains(where: { rules.isProtected(relativePath: $0) }) { return false }
                if program == "mv", isDirectory(from.path),
                   (from.relative + landing).contains(where: { rules.leadsToProtected(relativePath: $0) }) { return false }
            }
            return true
        default:
            return operands.allSatisfy(writable)
        }
    }

    /// Where a path leads, including a path that does not exist yet.
    /// Foundation does not resolve a symlinked parent when the leaf is
    /// missing, so the deepest existing ancestor is resolved explicitly; and
    /// a link whose target is missing is followed by hand, because a write
    /// through it creates that target.
    static func realLocation(of url: URL, depth: Int = 0) -> String? {
        guard depth < 16 else { return nil }
        var ancestor = url.standardizedFileURL
        var suffix: [String] = []
        var status = stat()
        while ancestor.path != "/", ancestor.path.withCString({ lstat($0, &status) }) != 0 {
            suffix.insert(ancestor.lastPathComponent, at: 0)
            ancestor.deleteLastPathComponent()
        }
        var buffer = [CChar](repeating: 0, count: Int(PATH_MAX))
        let resolved: String
        if ancestor.path.withCString({ realpath($0, &buffer) }) != nil {
            resolved = String(cString: buffer)
        } else if ancestor.path != "/", status.st_mode & S_IFMT == S_IFLNK {
            var link = [CChar](repeating: 0, count: Int(PATH_MAX))
            let length = ancestor.path.withCString { readlink($0, &link, link.count - 1) }
            guard length > 0 else { return nil }
            let target = String(decoding: link.prefix(length).map { UInt8(bitPattern: $0) }, as: UTF8.self)
            var next = target.hasPrefix("/") ? URL(fileURLWithPath: target)
                : ancestor.deletingLastPathComponent().appendingPathComponent(target)
            for component in suffix { next.appendPathComponent(component) }
            return realLocation(of: next, depth: depth + 1)
        } else {
            resolved = ancestor.resolvingSymlinksInPath().path
        }
        // Joined by hand: Foundation's standardizing drops `/private` again
        // as soon as the shorter path exists.
        return suffix.reduce(resolved) { $0 == "/" ? "/" + $1 : $0 + "/" + $1 }
    }

    /// The path the kernel sees. Foundation's resolver drops the `/private`
    /// prefix of `/private/var` and `/private/tmp`, so a sandbox rule written
    /// with its answer never matches a file in the temporary folders.
    static func canonicalPath(_ url: URL) -> String {
        var buffer = [CChar](repeating: 0, count: Int(PATH_MAX))
        if url.path.withCString({ realpath($0, &buffer) }) != nil { return String(cString: buffer) }
        return url.resolvingSymlinksInPath().standardizedFileURL.path
    }

    /// The temporary folders every program of the user shares. A
    /// confined command has a scratch
    /// folder of its own, and a command that names one of these asks.
    static var sharedTemporaryRoots: [URL] {
        [URL(fileURLWithPath: "/tmp"), FileManager.default.temporaryDirectory]
    }

    /// System locations the confined programs (zsh, cat, ls, cp, mv, rm and
    /// the like) read to start and to run. Nothing of the user's is here.
    static let systemReadRoots = [
        "/System", "/usr", "/bin", "/sbin", "/dev", "/private/etc", "/private/var/db", "/private/var/select",
        "/Library/Apple", "/Library/Preferences/Logging",
    ]

    /// Where macOS mounts the data volume: a second path to every user file.
    static let dataVolumeAlias = ["", "System", "Volumes", "Data"].joined(separator: "/")

    /// `protectsRepositoryData` is false only for the app's own `git init`,
    /// which has to create `.git`.
    ///
    /// `restrictsReads` adds the read boundary: file contents are readable
    /// only in the system locations, the project and the scratch folder. The
    /// path check alone could be passed by a link swapped in after it; the
    /// kernel sees where the link leads. The data volume's second name for
    /// every user file, under `/System`, is closed explicitly.
    static func profile(root: URL, temporaryRoots: [URL], readOnlyRoots: [URL] = [], protectsRepositoryData: Bool = true,
                        restrictsReads: Bool = false) -> String {
        let quoted = ProtectedWorkspacePaths.sandboxString
        let paths = ([root] + temporaryRoots).map { "(subpath \(quoted(canonicalPath($0))))" }
            .joined(separator: " ")
        var profile = "(version 1)(allow default)(deny network*)(deny file-write*)(allow file-write* (literal \"/dev/null\") \(paths))"
        if protectsRepositoryData {
            profile += ProtectedWorkspacePaths.rules(forRoot: root).sandboxDenial(canonicalRoot: canonicalPath(root))
        }
        if restrictsReads {
            let system = systemReadRoots.map { "(subpath \(quoted($0)))" }.joined(separator: " ")
            profile += "(deny file-read-data)(allow file-read-data (literal \"/\") \(system))"
                + "(deny file-read-data (subpath \(quoted(dataVolumeAlias))))(allow file-read-data \(paths))"
            // Read only: these folders are in no write rule above.
            let readOnly = readOnlyRoots.compactMap { realLocation(of: $0) }.map { "(subpath \(quoted($0)))" }
            if !readOnly.isEmpty { profile += "(allow file-read-data \(readOnly.joined(separator: " ")))" }
        }
        return profile
    }

    /// Which of `confinedProfiles` a confined command ran under, as the
    /// helper reports it. Anything but `strict` means this macOS refused a
    /// rule and a layer of defence is missing.
    enum Confinement: Int, Sendable, Equatable, CaseIterable {
        /// Writes held to the project and the scratch folder, protected paths
        /// denied, file contents readable only in the project.
        case strict = 0
        case withoutReadBoundary = 1
        /// Only the write boundary every earlier build used.
        case writeBoundaryOnly = 2
    }

    /// Why a confined command did not run: the helper could not apply the
    /// strict profile on this macOS.
    static let strictConfinementUnavailable =
        "project command confinement unavailable: this macOS did not apply the strict sandbox profile, so the command did not run"

    /// The profile a confined command runs under. Such a command runs
    /// without asking only because it is confined, so only the strict profile
    /// carries that authority: when a shell does not start under it, nil
    /// refuses the command rather than running it under a weaker one. The app
    /// learns this beforehand (`StrictConfinementProbe`) and asks instead.
    static func confinementLevel(_ candidates: [String], startsShell: (String) -> Bool) -> Confinement? {
        guard let strict = candidates.first, startsShell(strict) else { return nil }
        return .strict
    }

    /// The profiles for a confined command, strongest first. A confined
    /// command runs only under the first (`confinementLevel`); the weaker
    /// ones remain for the tests that show what each rule holds. The path
    /// check does not depend on which profile is used.
    static func confinedProfiles(root: URL, temporaryRoots: [URL], readOnlyRoots: [URL] = []) -> [String] {
        [
            profile(root: root, temporaryRoots: temporaryRoots, readOnlyRoots: readOnlyRoots,
                    protectsRepositoryData: true, restrictsReads: true),
            profile(root: root, temporaryRoots: temporaryRoots, protectsRepositoryData: true, restrictsReads: false),
            profile(root: root, temporaryRoots: temporaryRoots, protectsRepositoryData: false, restrictsReads: false),
        ]
    }
}


enum WorkspacePrivacyAccess {
    static var guidance: String {
        String(localized: "macOS denied access. Choose Project > Grant access, or allow LLMmini in System Settings > Privacy & Security > Files and Folders.")
    }
    static func guidance(for path: String) -> String {
        String(localized: "macOS denied access to “\(path)”. Choose the folder again, or allow LLMmini in System Settings › Privacy & Security › Files and Folders › LLMmini.")
    }
    static func denialCode(_ error: Error) -> Int32? {
        var current = error as NSError
        for _ in 0..<8 {
            if current.domain == NSPOSIXErrorDomain, [Int(EPERM), Int(EACCES)].contains(current.code) { return Int32(current.code) }
            if current.domain == NSCocoaErrorDomain,
               [NSFileReadNoPermissionError, NSFileWriteNoPermissionError].contains(current.code) { return EACCES }
            guard let underlying = current.userInfo[NSUnderlyingErrorKey] as? NSError else { return nil }
            current = underlying
        }
        return nil
    }
    static func isDenial(_ text: String) -> Bool {
        let lower = text.lowercased()
        return lower.contains("operation not permitted") || lower.contains("permission denied")
            || lower.contains("macos denied access")
    }
    static func failure(_ text: String, code: Int32) -> String {
        code == EACCES || code == EPERM ? guidance : text
    }
    static func explaining(_ text: String) -> String {
        isDenial(text) ? text + "\n" + guidance : text
    }
}
