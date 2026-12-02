import Foundation
import Darwin

enum WorkspacePathPolicyError: LocalizedError, Equatable {
    case emptyPathLabel
    case absolutePathNotAllowed(path: String)
    case nullCharacterInPath
    case unsafeControlCharacterInPath
    case emptyPathComponent
    case forbiddenComponent(String)
    case pathDoesNotExist(String)
    case destinationOutsideWorkspace(String)
    case workspaceIdentityChanged
    case fileAlreadyExists(String)
    case fileIdentityChanged(String)
    case committedButNotDurable(
        path: String,
        identity: RegularFileIdentity,
        code: Int32
    )
    case notRegularFile(String)
    case invalidLimit(String)
    case cannotCreateDirectory(path: String, reason: String)
    case operationFailed(path: String, operation: String, code: Int32)

    var errorDescription: String? {
        switch self {
        case .emptyPathLabel:
            return "Path label must not be empty."
        case .absolutePathNotAllowed:
            return "The path is outside the project folder. Use a path inside the project folder, relative or absolute."
        case .nullCharacterInPath:
            return "Path label contains an invalid null character."
        case .unsafeControlCharacterInPath:
            return "Path label contains an unsafe control character."
        case .emptyPathComponent:
            return "Path label contains an empty component."
        case .forbiddenComponent(let component):
            // Quoted: an unquoted "." runs into the sentence's full stop and
            // reads as "..", telling the caller it tried to escape the
            // workspace when it only named the current directory.
            return "Path label contains forbidden component: \"\(component)\"."
        case .pathDoesNotExist(let path):
            return "Path does not exist: \(path)."
        case .destinationOutsideWorkspace(let path):
            return "Resolved path is outside the workspace: \(path)."
        case .workspaceIdentityChanged:
            return "The workspace folder changed while the operation was in progress."
        case .fileAlreadyExists(let path):
            return "A file already exists at: \(path)."
        case .fileIdentityChanged(let path):
            return "The file changed while the operation was awaiting approval: \(path)."
        case .committedButNotDurable(let path, _, let code):
            let reason = String(cString: strerror(code))
            return "The file was committed at '\(path)', but its directory could not be synchronized: \(reason)."
        case .notRegularFile(let path):
            return "Path is not a regular file: \(path)."
        case .invalidLimit(let message):
            return message
        case .cannotCreateDirectory(let path, let reason):
            return "Could not prepare directory '\(path)': \(reason)."
        case .operationFailed(let path, let operation, let code):
            let reason = String(cString: strerror(code))
            return "Could not \(operation) '\(path)': \(reason)."
                + ((code == EACCES || code == EPERM) ? " " + WorkspacePrivacyAccess.guidance(for: path) : "")
        }
    }
}

struct WorkspaceEnumerationEntry: Equatable, Sendable {
    enum Kind: Equatable, Sendable {
        case file
        case directory
    }

    let relativePath: String
    let kind: Kind
    let byteCount: Int64?
}

/// A symbolic-link node is observed as workspace metadata. The target bytes
/// are read with `readlinkat` relative to the already-verified parent
/// descriptor; this observation never follows the referent or claims anything
/// about host-side effects through it. Keeping links separate preserves the
/// file/directory-only enumeration contract used by read-oriented callers.
struct WorkspaceSymbolicLinkEntry: Equatable, Sendable {
    let relativePath: String
    let target: Data
    let identity: WorkspaceNodeIdentity
    /// Nofollow identities for every existing referent component, resolved
    /// from the link's verified parent descriptor with the filesystem's real
    /// case/Unicode semantics. Nil means containment was not proven.
    let containedTargetPathIdentities: [WorkspaceNodeIdentity]?
}

/// Descriptor-backed identity used only when a consumer needs to prove that
/// an entire enumeration stayed coherent. Unlike RegularFileIdentity, this
/// includes mode and ctime so strict command scopes notice chmod, ACL, xattr,
/// and directory-metadata changes as well as file contents.
struct WorkspaceNodeIdentity: Equatable, Sendable {
    let device: Int64
    let inode: UInt64
    let mode: mode_t
    let size: Int64
    let modificationSeconds: Int64
    let modificationNanoseconds: Int64
    let changeSeconds: Int64
    let changeNanoseconds: Int64
    let birthSeconds: Int64
    let birthNanoseconds: Int64
}

struct WorkspaceEnumerationSnapshot: Equatable, Sendable {
    let entries: [WorkspaceEnumerationEntry]
    let symbolicLinks: [WorkspaceSymbolicLinkEntry]
    let entriesTruncated: Bool
    let depthLimited: Bool
    /// Descriptor proofs for link targets share one enumeration-wide
    /// component budget. Exhausting it is distinct from an entry/depth limit
    /// and makes strict whole-workspace observations fail closed.
    let symbolicLinkTargetResolutionLimited: Bool
    /// A socket, device, FIFO, or another non-regular, non-symlink node was
    /// seen. Read-oriented consumers may safely omit those nodes. A whole-
    /// workspace verification snapshot cannot: a project command may consult
    /// them, so it must fail closed instead of claiming the enumeration was
    /// complete. Symlinks are captured above without following them.
    let containsUnsupportedEntries: Bool
    var unreadableDirectories: [String] = []

    /// Compatibility signal for repository-map and context consumers that
    /// still need to know whether any configured enumeration boundary was hit.
    var isTruncated: Bool {
        entriesTruncated || depthLimited || symbolicLinkTargetResolutionLimited
    }

    init(
        entries: [WorkspaceEnumerationEntry],
        symbolicLinks: [WorkspaceSymbolicLinkEntry] = [],
        entriesTruncated: Bool,
        depthLimited: Bool,
        symbolicLinkTargetResolutionLimited: Bool = false,
        containsUnsupportedEntries: Bool = false,
        unreadableDirectories: [String] = []
    ) {
        self.entries = entries
        self.symbolicLinks = symbolicLinks
        self.entriesTruncated = entriesTruncated
        self.depthLimited = depthLimited
        self.symbolicLinkTargetResolutionLimited =
            symbolicLinkTargetResolutionLimited
        self.containsUnsupportedEntries = containsUnsupportedEntries
        self.unreadableDirectories = unreadableDirectories
    }

    /// Keeps existing fixtures source-compatible while giving them the same
    /// conservative semantics they had before the truncation causes diverged.
    init(entries: [WorkspaceEnumerationEntry], isTruncated: Bool) {
        self.init(
            entries: entries,
            symbolicLinks: [],
            entriesTruncated: isTruncated,
            depthLimited: false,
            symbolicLinkTargetResolutionLimited: false,
            containsUnsupportedEntries: false
        )
    }
}

enum WorkspaceRootValidationError: LocalizedError, Equatable, Sendable {
    case invalidDirectory(String)
    case symbolicLink(String)
    case accessFailed(String, Int32)

    var errorDescription: String? {
        switch self {
        case .invalidDirectory(let path):
            return String(localized: "The selected workspace is not a safe directory: \(path)")
        case .symbolicLink(let path):
            return String(localized: "The project path contains a symbolic link. Choose the actual folder: \(path)")
        case .accessFailed(let path, let code):
            switch code {
            case EACCES, EPERM:
                return WorkspacePrivacyAccess.guidance(for: path)
            case ENOENT, ENOTDIR:
                return String(localized: "The project folder is missing or was moved: \(path). Choose it again.")
            case ELOOP:
                return WorkspaceRootValidationError.symbolicLink(path).localizedDescription
            default:
                let reason = NSError(domain: NSPOSIXErrorDomain, code: Int(code)).localizedDescription
                return String(localized: "Couldn’t access the project folder at \(path): \(reason)")
            }
        }
    }
}

struct ValidatedWorkspaceRoot: Equatable, Sendable {
    let url: URL
    let device: Int64
    let inode: UInt64
    let birthSeconds: Int64
    let birthNanoseconds: Int64
}

/// Validates an absolute root without following any user-controlled symlink
/// component. macOS exposes /var, /tmp and /etc as
/// fixed compatibility aliases, so those first components are normalized to
/// their canonical /private locations before the nofollow walk.
enum WorkspaceRootValidator {
    @TaskLocal static var validationObserver: (@Sendable () -> Void)?
    static func normalizedURL(_ rootURL: URL) -> URL {
        let standardized = rootURL.standardizedFileURL
        var path = standardized.path
        for alias in ["/var", "/tmp", "/etc"] {
            if path == alias || path.hasPrefix(alias + "/") {
                path = "/private" + path
                break
            }
        }
        // Do not standardize a second time after expanding a compatibility
        // alias. On macOS Foundation rewrites `/private/var` back to the
        // lexical `/var` alias; the descriptor walk would then encounter that
        // symlink and correctly reject it because it uses O_NOFOLLOW.
        return URL(fileURLWithPath: path, isDirectory: true)
    }

    static func validatedDirectoryURL(_ rootURL: URL) throws -> URL {
        try validatedDirectory(rootURL).url
    }

    static func validatedDirectory(
        _ rootURL: URL
    ) throws -> ValidatedWorkspaceRoot {
        try withValidatedDirectoryDescriptor(rootURL) { validated, _ in
            validated
        }
    }

    /// Validates a directory returned directly by NSOpenPanel. App Sandbox
    /// grants access to the selected directory, but not necessarily to every
    /// ancestor needed by the stricter descriptor walk from `/`.
    static func validatedSelectedDirectory(
        _ rootURL: URL
    ) throws -> ValidatedWorkspaceRoot {
        try withDirectDirectoryDescriptor(rootURL) { validated, _ in
            validated
        }
    }

    /// O_NOFOLLOW_ANY lets the kernel check every path component atomically,
    /// without requiring read access to ancestors outside the selected folder.
    /// It accepts native case/Unicode spelling and APFS firmlinks, never symlinks.
    static func withValidatedDirectoryDescriptor<T>(
        _ rootURL: URL,
        _ body: (ValidatedWorkspaceRoot, Int32) throws -> T
    ) throws -> T {
        try withDirectDirectoryDescriptor(rootURL, body)
    }

    private static func canonicalURL(descriptor: Int32, fallback: URL) throws -> URL {
        var path = [CChar](repeating: 0, count: Int(MAXPATHLEN))
        guard Darwin.fcntl(descriptor, F_GETPATH, &path) == 0 else {
            throw WorkspaceRootValidationError.accessFailed(fallback.path, errno)
        }
        return URL(fileURLWithPath: String(cString: path), isDirectory: true)
    }

    private static func withDirectDirectoryDescriptor<T>(
        _ rootURL: URL,
        _ body: (ValidatedWorkspaceRoot, Int32) throws -> T
    ) throws -> T {
        validationObserver?()
        guard rootURL.isFileURL, !rootURL.path.contains("\0") else {
            throw WorkspaceRootValidationError.invalidDirectory(rootURL.path)
        }
        let normalized = normalizedURL(rootURL)
        let components = Array(normalized.pathComponents.dropFirst())
        guard normalized.path.hasPrefix("/"),
              !normalized.path.contains("\0"),
              normalized.path.utf8.count <= WorkspacePathPolicy.maximumPathLabelBytes,
              components.count <= WorkspacePathPolicy.maximumPathComponents,
              components.allSatisfy({ component in
                  !component.isEmpty
                      && component != "."
                      && component != ".."
                      && component.utf8.count
                          <= WorkspacePathPolicy.maximumPathComponentBytes
              })
        else {
            throw WorkspaceRootValidationError.invalidDirectory(normalized.path)
        }

        let descriptor = normalized.path.withCString { path in
            Darwin.open(
                path,
                O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW_ANY
            )
        }
        guard descriptor >= 0 else {
            let code = errno
            if code == ELOOP { throw WorkspaceRootValidationError.symbolicLink(normalized.path) }
            throw WorkspaceRootValidationError.accessFailed(normalized.path, code)
        }
        defer { Darwin.close(descriptor) }

        var status = stat()
        guard Darwin.fstat(descriptor, &status) == 0,
              (status.st_mode & S_IFMT) == S_IFDIR
        else {
            throw WorkspaceRootValidationError.invalidDirectory(normalized.path)
        }
        let validated = ValidatedWorkspaceRoot(
            url: try canonicalURL(descriptor: descriptor, fallback: normalized),
            device: Int64(status.st_dev),
            inode: UInt64(status.st_ino),
            birthSeconds: Int64(status.st_birthtimespec.tv_sec),
            birthNanoseconds: Int64(status.st_birthtimespec.tv_nsec)
        )
        return try body(validated, descriptor)
    }
}

/// Resolves every workspace component relative to a verified directory descriptor.
///
/// URL-returning methods remain for compatibility with UI-only call sites. Security-
/// sensitive reads and writes must use the descriptor-backed methods below so an
/// attacker cannot replace a validated parent with a symlink before the operation.
struct WorkspacePathPolicy: Sendable {
    static let maximumPathLabelBytes = 4_096
    static let maximumPathComponentBytes = 255
    static let maximumPathComponents = 128
    static let defaultExcludedDirectoryNames: Set<String> = [
        ".git", ".llmini-build", "node_modules", "build", ".build", "DerivedData",
    ]

    private static let absoluteMaximumEnumerationEntries = 100_000
    private static let absoluteMaximumEnumerationDepth = 128
    private static let absoluteMaximumConditionalOverwriteBytes = 16 * 1024 * 1024
    private static let enumerationObservationAllowance = 256
    private static let enumerationObservationMultiplier = 8
    private static let renameSwapFlag: UInt32 = 0x00000002
    private static let renameExclusiveFlag: UInt32 = 0x00000004

    private struct RootIdentity: Equatable, Sendable {
        let device: Int64
        let inode: UInt64
        let birthSeconds: Int64
        let birthNanoseconds: Int64

        init(status: stat) {
            self.device = Int64(status.st_dev)
            self.inode = UInt64(status.st_ino)
            self.birthSeconds = Int64(status.st_birthtimespec.tv_sec)
            self.birthNanoseconds = Int64(status.st_birthtimespec.tv_nsec)
        }
    }

    private struct DirectoryEntryIdentity: Equatable {
        let device: Int64
        let inode: UInt64
        let fileType: mode_t
        let size: Int64
        let modificationSeconds: Int64
        let modificationNanoseconds: Int64
        let changeSeconds: Int64
        let changeNanoseconds: Int64
    }

    private struct DirectoryEntrySnapshot {
        let identity: DirectoryEntryIdentity
        let regularFileIdentity: RegularFileIdentity?
    }

    private struct EnumerationState {
        var skipsUnreadableDirectories = false
        var unreadableDirectories: [String] = []
        let maximumEntries: Int
        let maximumObservedEntries: Int
        let maximumResolvedSymbolicLinkTargetComponents: Int
        let maximumDepth: Int
        let skipHidden: Bool
        let excludedDirectoryNames: Set<String>
        let excludedRelativePaths: Set<String>
        var observedEntries = 0
        var inspectedEntries = 0
        var entries: [WorkspaceEnumerationEntry] = []
        var symbolicLinks: [WorkspaceSymbolicLinkEntry] = []
        var resolvedSymbolicLinkTargetComponents = 0
        var entriesTruncated = false
        var depthLimited = false
        var symbolicLinkTargetResolutionLimited = false
        var containsUnsupportedEntries = false
    }

    private struct SymbolicLinkTargetProof {
        let identities: [WorkspaceNodeIdentity]?
        let reservedComponentCount: Int
        let resolutionLimitReached: Bool
    }

    let workspaceRoot: URL
    private let rootIdentity: RootIdentity?
#if DEBUG
    private let directorySyncErrorForTesting: Int32?
    private let afterCommitForTesting: (@Sendable () -> Void)?
#endif

    init(
        rootURL: URL,
        fileManager: FileManager = .default,
        _directorySyncErrorForTesting: Int32? = nil,
        _afterCommitForTesting: (@Sendable () -> Void)? = nil
    ) {
        // Use the kernel's spelling only after an atomic no-symlink open.
        // A denied or missing root keeps its requested spelling for diagnostics.
        let canonicalRoot = (try? WorkspaceRootValidator.validatedDirectoryURL(rootURL))
            ?? WorkspaceRootValidator.normalizedURL(rootURL)
        _ = fileManager // Preserve the source-compatible initializer.
        self.workspaceRoot = canonicalRoot
        self.rootIdentity = Self.identity(of: canonicalRoot)
#if DEBUG
        self.directorySyncErrorForTesting = _directorySyncErrorForTesting
        self.afterCommitForTesting = _afterCommitForTesting
#endif
    }

    func matchesValidatedRoot(_ validated: ValidatedWorkspaceRoot) -> Bool {
        workspaceRoot.path == validated.url.path
            && rootIdentity?.device == validated.device
            && rootIdentity?.inode == validated.inode
            && rootIdentity?.birthSeconds == validated.birthSeconds
            && rootIdentity?.birthNanoseconds == validated.birthNanoseconds
    }

    // MARK: - Descriptor-backed APIs

    /// Keeps the canonical workspace and every nofollow path component pinned
    /// for a bounded read. The descriptor is borrowed only for this closure;
    /// callers must not close it or retain it after returning.
    func withReadOnlyFileDescriptor<T>(
        at pathLabel: String,
        _ body: (Int32) throws -> T
    ) throws -> T {
        let components = try validateRelativeLabel(pathLabel)
        return try withRootDescriptor { rootDescriptor in
            try withOpenedRegularFile(
                components: components,
                label: pathLabel,
                flags: O_RDONLY | O_NONBLOCK,
                rootDescriptor: rootDescriptor,
                body
            )
        }
    }

    /// A directory event descriptor for native document refresh. The same
    /// nofollow traversal and root identity checks as file reads apply.
    func fileDirectoryObservationDescriptors(at pathLabel: String) throws -> [Int32] {
        let components = try validateRelativeLabel(pathLabel)
        var descriptors: [Int32] = []
        do {
            try withRootDescriptor { root in
                // Keep surviving ancestors observed if a containing directory
                // is removed, then re-arm the chain when it is recreated.
                for count in 0..<components.count {
                    do {
                        try withDirectoryChain(Array(components.prefix(count)), createMissing: false, rootDescriptor: root) { parent in
                            let duplicate = fcntl(parent, F_DUPFD_CLOEXEC, 0)
                            guard duplicate >= 0 else { throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
                            descriptors.append(duplicate)
                        }
                    } catch { if count == 0 { throw error }; break }
                }
            }
            return descriptors
        } catch {
            for descriptor in descriptors { Darwin.close(descriptor) }
            throw error
        }
    }

    func readFile(
        at pathLabel: String,
        maximumBytes: Int
    ) throws -> BoundedFileSnapshot {
        let components = try validateRelativeLabel(pathLabel)
        return try withRootDescriptor { rootDescriptor in
            try withOpenedRegularFile(
                components: components,
                label: pathLabel,
                flags: O_RDONLY | O_NONBLOCK,
                rootDescriptor: rootDescriptor
            ) { descriptor in
                try BoundedFileReader.read(
                    fileDescriptor: descriptor,
                    maximumBytes: maximumBytes
                )
            }
        }
    }

    func readFileLines(
        at pathLabel: String,
        startLine: Int,
        maximumLines: Int,
        maximumBytes: Int,
        maximumScanBytes: Int,
        continuation: String? = nil,
        countingLines: Bool = false
    ) throws -> BoundedLineSnapshot {
        let components = try validateRelativeLabel(pathLabel)
        return try withRootDescriptor { rootDescriptor in
            try withOpenedRegularFile(
                components: components,
                label: pathLabel,
                flags: O_RDONLY | O_NONBLOCK,
                rootDescriptor: rootDescriptor
            ) { descriptor in
                try BoundedFileReader.readLines(
                    fileDescriptor: descriptor,
                    startLine: startLine,
                    maximumLines: maximumLines,
                    maximumBytes: maximumBytes,
                    maximumScanBytes: maximumScanBytes,
                    continuation: continuation,
                    countingLines: countingLines
                )
            }
        }
    }

    func sealExecutable(at pathLabel: String) throws -> WorkspaceExecutableSeal {
        let components = try validateRelativeLabel(pathLabel)
        return try withRootDescriptor { rootDescriptor in
            try withOpenedRegularFile(
                components: components,
                label: pathLabel,
                flags: O_RDONLY | O_NONBLOCK,
                rootDescriptor: rootDescriptor
            ) { descriptor in
                var status = stat()
                guard Darwin.fstat(descriptor, &status) == 0 else {
                    throw WorkspacePathPolicyError.operationFailed(
                        path: pathLabel,
                        operation: "inspect executable",
                        code: errno
                    )
                }
                guard (status.st_mode & S_IXUSR) != 0 else {
                    throw WorkspacePathPolicyError.operationFailed(
                        path: pathLabel,
                        operation: "require owner execute",
                        code: EACCES
                    )
                }
                let digest = try WorkspaceExecutableHashing.sha256Hex(
                    fileDescriptor: descriptor
                )
                return WorkspaceExecutableSeal(
                    device: Int64(status.st_dev),
                    inode: UInt64(status.st_ino),
                    size: Int64(status.st_size),
                    modificationSeconds: Int64(status.st_mtimespec.tv_sec),
                    modificationNanoseconds: Int64(status.st_mtimespec.tv_nsec),
                    changeSeconds: Int64(status.st_ctimespec.tv_sec),
                    changeNanoseconds: Int64(status.st_ctimespec.tv_nsec),
                    sha256: digest.hex
                )
            }
        }
    }

    func fileIdentity(at pathLabel: String) throws -> RegularFileIdentity {
        let components = try validateRelativeLabel(pathLabel)
        return try withRootDescriptor { rootDescriptor in
            try withOpenedRegularFile(
                components: components,
                label: pathLabel,
                flags: O_RDONLY | O_NONBLOCK,
                rootDescriptor: rootDescriptor
            ) { descriptor in
                try BoundedFileReader.identity(fileDescriptor: descriptor)
            }
        }
    }

    /// Reads the leaf's type and permissions without opening it or following links.
    func nodeMode(at pathLabel: String) throws -> mode_t {
        let components = try validateRelativeLabel(pathLabel)
        return try withRootDescriptor { rootDescriptor in
            try withParentDirectory(
                components: components,
                createMissing: false,
                rootDescriptor: rootDescriptor
            ) { parentDescriptor, finalComponent in
                var status = stat()
                let result = finalComponent.withCString { name in
                    Darwin.fstatat(parentDescriptor, name, &status, AT_SYMLINK_NOFOLLOW)
                }
                guard result == 0 else { throw openError(path: pathLabel, code: errno) }
                return status.st_mode
            }
        }
    }

    func nodeIdentity(at pathLabel: String) throws -> WorkspaceNodeIdentity {
        let components = try validateRelativeLabel(pathLabel)
        return try withRootDescriptor { rootDescriptor in
            try withOpenedNode(
                components: components,
                label: pathLabel,
                rootDescriptor: rootDescriptor
            ) { descriptor in
                var status = stat()
                guard Darwin.fstat(descriptor, &status) == 0 else {
                    throw operationError(
                        path: pathLabel,
                        operation: "inspect node identity",
                        code: errno
                    )
                }
                let type = status.st_mode & S_IFMT
                guard type == S_IFREG || type == S_IFDIR else {
                    throw WorkspacePathPolicyError.notRegularFile(pathLabel)
                }
                return WorkspaceNodeIdentity(
                    device: Int64(status.st_dev),
                    inode: UInt64(status.st_ino),
                    mode: status.st_mode,
                    size: Int64(status.st_size),
                    modificationSeconds: Int64(status.st_mtimespec.tv_sec),
                    modificationNanoseconds: Int64(status.st_mtimespec.tv_nsec),
                    changeSeconds: Int64(status.st_ctimespec.tv_sec),
                    changeNanoseconds: Int64(status.st_ctimespec.tv_nsec),
                    birthSeconds: Int64(status.st_birthtimespec.tv_sec),
                    birthNanoseconds: Int64(status.st_birthtimespec.tv_nsec)
                )
            }
        }
    }

    func rootNodeIdentity() throws -> WorkspaceNodeIdentity {
        try withRootDescriptor { descriptor in
            var status = stat()
            guard Darwin.fstat(descriptor, &status) == 0 else {
                throw operationError(
                    path: ".",
                    operation: "inspect workspace root identity",
                    code: errno
                )
            }
            return WorkspaceNodeIdentity(
                device: Int64(status.st_dev),
                inode: UInt64(status.st_ino),
                mode: status.st_mode,
                size: Int64(status.st_size),
                modificationSeconds: Int64(status.st_mtimespec.tv_sec),
                modificationNanoseconds: Int64(status.st_mtimespec.tv_nsec),
                changeSeconds: Int64(status.st_ctimespec.tv_sec),
                changeNanoseconds: Int64(status.st_ctimespec.tv_nsec),
                birthSeconds: Int64(status.st_birthtimespec.tv_sec),
                birthNanoseconds: Int64(status.st_birthtimespec.tv_nsec)
            )
        }
    }

    /// Creates a descriptor-anchored directory chain inside the selected
    /// workspace. This is reserved for app-owned managed paths such as the
    /// command runner's root `.llmini-build` directory.
    func ensureDirectory(at pathLabel: String) throws {
        let components = try validateRelativeLabel(pathLabel)
        try withRootDescriptor { rootDescriptor in
            try withDirectoryChain(
                components,
                createMissing: true,
                rootDescriptor: rootDescriptor,
                missingPathLabel: pathLabel
            ) { _ in () }
        }
    }

    /// Atomically publishes a brand-new regular file. The complete payload is
    /// written and synchronized under an exclusive temporary name before an
    /// exclusive same-directory rename makes the destination visible.
    @discardableResult
    func createFileExclusively(
        at pathLabel: String,
        data: Data,
        _beforeCommitForTesting: (() throws -> Void)? = nil
    ) throws -> RegularFileIdentity {
        let components = try validateRelativeLabel(pathLabel)
        return try withRootDescriptor { rootDescriptor in
            try withParentDirectory(
                components: components,
                createMissing: true,
                rootDescriptor: rootDescriptor
            ) { parentDescriptor, finalComponent in
                let parentIdentity = try directoryIdentity(
                    of: parentDescriptor,
                    path: pathLabel
                )
                let temporary = try createTemporaryFile(
                    in: parentDescriptor,
                    pathLabel: pathLabel
                )
                var removeTemporary = true
                defer {
                    if removeTemporary {
                        unlinkIfSameFile(
                            named: temporary.name,
                            descriptor: temporary.descriptor,
                            at: parentDescriptor
                        )
                    }
                    Darwin.close(temporary.descriptor)
                }

                try Self.writeAll(
                    data,
                    to: temporary.descriptor,
                    pathLabel: pathLabel
                )
                try synchronizeFile(
                    temporary.descriptor,
                    pathLabel: pathLabel
                )
                try Task.checkCancellation()
                try verifyDirectoryStillReachable(
                    components: Array(components.dropLast()),
                    expectedIdentity: parentIdentity,
                    pathLabel: pathLabel
                )
                _ = try BoundedFileReader.identity(
                    fileDescriptor: temporary.descriptor
                )
                guard pathReferencesFile(
                    named: temporary.name,
                    descriptor: temporary.descriptor,
                    at: parentDescriptor
                ) else {
                    throw WorkspacePathPolicyError.fileIdentityChanged(pathLabel)
                }

                try Task.checkCancellation()
                guard pathReferencesFile(
                    named: temporary.name,
                    descriptor: temporary.descriptor,
                    at: parentDescriptor
                ) else {
                    throw WorkspacePathPolicyError.fileIdentityChanged(pathLabel)
                }
                // This seam deliberately models mutation after the last source
                // observation. Correctness must therefore be proved again from
                // the published destination descriptor below.
#if DEBUG
                try _beforeCommitForTesting?()
#endif

                let renameResult = temporary.name.withCString { temporaryName in
                    finalComponent.withCString { destinationName in
                        Darwin.renameatx_np(
                            parentDescriptor,
                            temporaryName,
                            parentDescriptor,
                            destinationName,
                            Self.renameExclusiveFlag
                        )
                    }
                }
                guard renameResult == 0 else {
                    let code = errno
                    if code == EEXIST {
                        throw WorkspacePathPolicyError.fileAlreadyExists(pathLabel)
                    }
                    throw operationError(
                        path: pathLabel,
                        operation: "publish file",
                        code: code
                    )
                }

                guard pathReferencesFile(
                    named: finalComponent,
                    descriptor: temporary.descriptor,
                    at: parentDescriptor
                ) else {
                    quarantineUnexpectedPublication(
                        destinationName: finalComponent,
                        preferredQuarantineName: temporary.name,
                        parentDescriptor: parentDescriptor
                    )
                    throw WorkspacePathPolicyError.fileIdentityChanged(pathLabel)
                }
                do {
                    let publishedData = try readExactDescriptorData(
                        temporary.descriptor,
                        expectedByteCount: data.count,
                        pathLabel: pathLabel
                    )
                    guard publishedData == data else {
                        throw WorkspacePathPolicyError.fileIdentityChanged(pathLabel)
                    }
                } catch {
                    quarantineUnexpectedPublication(
                        destinationName: finalComponent,
                        preferredQuarantineName: temporary.name,
                        parentDescriptor: parentDescriptor
                    )
                    throw error
                }
                do {
                    try verifyDirectoryStillReachable(
                        components: Array(components.dropLast()),
                        expectedIdentity: parentIdentity,
                        pathLabel: pathLabel
                    )
                } catch {
                    unlinkIfSameFile(
                        named: finalComponent,
                        descriptor: temporary.descriptor,
                        at: parentDescriptor
                    )
                    throw error
                }
                let publishedIdentity = try BoundedFileReader.identity(
                    fileDescriptor: temporary.descriptor
                )

                removeTemporary = false
                try synchronizeCommittedDirectory(
                    parentDescriptor,
                    pathLabel: pathLabel,
                    identity: publishedIdentity
                )
#if DEBUG
                afterCommitForTesting?()
#endif
                return publishedIdentity
            }
        }
    }

    /// Overwrites only the regular file that was inspected before approval. The
    /// replacement is written to an exclusive same-directory temporary file and
    /// atomically renamed only after the destination identity is checked again.
    @discardableResult
    func overwriteFile(
        at pathLabel: String,
        data: Data,
        expectedIdentity: RegularFileIdentity,
        _beforeCommitForTesting: (() throws -> Void)? = nil
    ) throws -> RegularFileIdentity {
        let components = try validateRelativeLabel(pathLabel)
        return try withRootDescriptor { rootDescriptor in
            try withParentDirectory(
                components: components,
                createMissing: false,
                rootDescriptor: rootDescriptor
            ) { parentDescriptor, finalComponent in
                let originalDescriptor = try openRegularFileDescriptor(
                    named: finalComponent,
                    label: pathLabel,
                    flags: O_RDWR | O_NONBLOCK,
                    at: parentDescriptor
                )
                defer { Darwin.close(originalDescriptor) }

                let currentIdentity = try BoundedFileReader.identity(
                    fileDescriptor: originalDescriptor
                )
                guard currentIdentity.matchesContents(of: expectedIdentity) else {
                    throw WorkspacePathPolicyError.fileIdentityChanged(pathLabel)
                }

                var originalStatus = stat()
                guard Darwin.fstat(originalDescriptor, &originalStatus) == 0 else {
                    throw operationError(
                        path: pathLabel,
                        operation: "inspect file permissions",
                        code: errno
                    )
                }
                let parentIdentity = try directoryIdentity(
                    of: parentDescriptor,
                    path: pathLabel
                )
                let temporary = try createTemporaryFile(
                    in: parentDescriptor,
                    pathLabel: pathLabel
                )
                var removeTemporary = true
                defer {
                    if removeTemporary {
                        unlinkIfSameFile(
                            named: temporary.name,
                            descriptor: temporary.descriptor,
                            at: parentDescriptor
                        )
                    }
                    Darwin.close(temporary.descriptor)
                }

                try Self.writeAll(
                    data,
                    to: temporary.descriptor,
                    pathLabel: pathLabel
                )
                let permissions = mode_t(originalStatus.st_mode & mode_t(0o777))
                guard Darwin.fchmod(temporary.descriptor, permissions) == 0 else {
                    throw operationError(
                        path: pathLabel,
                        operation: "preserve file permissions",
                        code: errno
                    )
                }
                try synchronizeFile(
                    temporary.descriptor,
                    pathLabel: pathLabel
                )

                try Task.checkCancellation()
                try verifyDirectoryStillReachable(
                    components: Array(components.dropLast()),
                    expectedIdentity: parentIdentity,
                    pathLabel: pathLabel
                )

                let recheckDescriptor = try openRegularFileDescriptor(
                    named: finalComponent,
                    label: pathLabel,
                    flags: O_WRONLY | O_NONBLOCK,
                    at: parentDescriptor
                )
                let latestIdentity: RegularFileIdentity
                do {
                    latestIdentity = try BoundedFileReader.identity(
                        fileDescriptor: recheckDescriptor
                    )
                } catch {
                    Darwin.close(recheckDescriptor)
                    throw error
                }
                Darwin.close(recheckDescriptor)
                guard latestIdentity.matchesContents(of: expectedIdentity) else {
                    throw WorkspacePathPolicyError.fileIdentityChanged(pathLabel)
                }
                let replacementIdentity = try BoundedFileReader.identity(
                    fileDescriptor: temporary.descriptor
                )
                guard pathReferencesFile(
                    named: temporary.name,
                    descriptor: temporary.descriptor,
                    at: parentDescriptor
                ) else {
                    throw WorkspacePathPolicyError.fileIdentityChanged(pathLabel)
                }

                try Task.checkCancellation()
                guard pathReferencesFile(
                    named: temporary.name,
                    descriptor: temporary.descriptor,
                    at: parentDescriptor
                ) else {
                    throw WorkspacePathPolicyError.fileIdentityChanged(pathLabel)
                }
                guard expectedIdentity.size >= 0,
                      expectedIdentity.size
                        <= Int64(Self.absoluteMaximumConditionalOverwriteBytes)
                else {
                    throw WorkspacePathPolicyError.invalidLimit(
                        "Conditional overwrite is limited to \(Self.absoluteMaximumConditionalOverwriteBytes) bytes"
                    )
                }
                let approvedOriginalData = try readExactDescriptorData(
                    originalDescriptor,
                    expectedByteCount: Int(expectedIdentity.size),
                    pathLabel: pathLabel,
                    expectedIdentity: expectedIdentity
                )
#if DEBUG
                try _beforeCommitForTesting?()
#endif

                let exchangeResult = temporary.name.withCString { temporaryName in
                    finalComponent.withCString { destinationName in
                        Darwin.renameatx_np(
                            parentDescriptor,
                            temporaryName,
                            parentDescriptor,
                            destinationName,
                            Self.renameSwapFlag
                        )
                    }
                }
                guard exchangeResult == 0 else {
                    let code = errno
                    if code == ENOENT {
                        throw WorkspacePathPolicyError.fileIdentityChanged(pathLabel)
                    }
                    throw operationError(
                        path: pathLabel,
                        operation: "atomically exchange replacement file",
                        code: code
                    )
                }

                let displacedEntry = directoryEntrySnapshot(
                    named: temporary.name,
                    at: parentDescriptor
                )
                var contentCheckError: Error?
                var replacementContentMatches = false
                var originalContentMatches = false
                do {
                    replacementContentMatches = try readExactDescriptorData(
                        temporary.descriptor,
                        expectedByteCount: data.count,
                        pathLabel: pathLabel
                    ) == data
                    originalContentMatches = try readExactDescriptorData(
                        originalDescriptor,
                        expectedByteCount: approvedOriginalData.count,
                        pathLabel: pathLabel
                    ) == approvedOriginalData
                } catch {
                    contentCheckError = error
                }
                let displacedApprovedFile = originalContentMatches && displacedEntry.map({
                    displacedEntryMatchesApprovedFile(
                        $0,
                        expectedIdentity: expectedIdentity
                    )
                }) == true
                let destinationIsReplacement = replacementContentMatches
                    && pathReferencesFile(
                        named: finalComponent,
                        descriptor: temporary.descriptor,
                        at: parentDescriptor
                    )
                guard displacedApprovedFile, destinationIsReplacement else {
                    if pathReferencesFile(
                        named: temporary.name,
                        descriptor: originalDescriptor,
                        at: parentDescriptor
                    ), !destinationIsReplacement {
                        attemptApprovedFileRestore(
                            temporaryName: temporary.name,
                            destinationName: finalComponent,
                            approvedDescriptor: originalDescriptor,
                            parentDescriptor: parentDescriptor
                        )
                    } else {
                        attemptVerifiedExchangeRollback(
                            temporaryName: temporary.name,
                            destinationName: finalComponent,
                            replacementDescriptor: temporary.descriptor,
                            displacedEntryIdentity: displacedEntry?.identity,
                            parentDescriptor: parentDescriptor
                        )
                    }
                    if let contentCheckError { throw contentCheckError }
                    throw WorkspacePathPolicyError.fileIdentityChanged(pathLabel)
                }

                do {
                    try verifyDirectoryStillReachable(
                        components: Array(components.dropLast()),
                        expectedIdentity: parentIdentity,
                        pathLabel: pathLabel
                    )
                } catch {
                    attemptVerifiedExchangeRollback(
                        temporaryName: temporary.name,
                        destinationName: finalComponent,
                        replacementDescriptor: temporary.descriptor,
                        displacedEntryIdentity: displacedEntry?.identity,
                        parentDescriptor: parentDescriptor
                    )
                    throw error
                }

                // The exchange displaced exactly the approved inode. Cleanup is
                // descriptor-verified before the parent rename is synchronized.
                removeTemporary = false
                unlinkIfSameFile(
                    named: temporary.name,
                    descriptor: originalDescriptor,
                    at: parentDescriptor
                )
                let committedIdentity = (try? BoundedFileReader.identity(
                    fileDescriptor: temporary.descriptor
                )) ?? replacementIdentity
                try synchronizeCommittedDirectory(
                    parentDescriptor,
                    pathLabel: pathLabel,
                    identity: committedIdentity
                )
#if DEBUG
                afterCommitForTesting?()
#endif
                return committedIdentity
            }
        }
    }

    /// Deletes only the exact regular file identity previously inspected by
    /// the caller. This is used by checkpoint rollback for files that were
    /// created during an agent run.
    func deleteFile(
        at pathLabel: String,
        expectedIdentity: RegularFileIdentity
    ) throws {
        let components = try validateRelativeLabel(pathLabel)
        try withRootDescriptor { rootDescriptor in
            try withParentDirectory(
                components: components,
                createMissing: false,
                rootDescriptor: rootDescriptor
            ) { parentDescriptor, finalComponent in
                let descriptor = finalComponent.withCString {
                    Darwin.openat(
                        parentDescriptor,
                        $0,
                        O_RDONLY | O_NONBLOCK | O_CLOEXEC | O_NOFOLLOW
                    )
                }
                guard descriptor >= 0 else {
                    throw WorkspacePathPolicyError.pathDoesNotExist(pathLabel)
                }
                defer { Darwin.close(descriptor) }
                let currentIdentity = try BoundedFileReader.identity(
                    fileDescriptor: descriptor
                )
                guard currentIdentity.matchesContents(of: expectedIdentity),
                      pathReferencesFile(
                          named: finalComponent,
                          descriptor: descriptor,
                          at: parentDescriptor
                      )
                else {
                    throw WorkspacePathPolicyError.fileIdentityChanged(pathLabel)
                }
                try Task.checkCancellation()
                let result = finalComponent.withCString {
                    Darwin.unlinkat(parentDescriptor, $0, 0)
                }
                guard result == 0 else {
                    throw operationError(
                        path: pathLabel,
                        operation: "delete file",
                        code: errno
                    )
                }
                guard Darwin.fsync(parentDescriptor) == 0 else {
                    throw operationError(
                        path: pathLabel,
                        operation: "synchronize deleted file directory",
                        code: errno
                    )
                }
            }
        }
    }

    /// Enumerates regular files and directories without following symlinks. Both
    /// the result and the number of directory records inspected are capped.
    func enumerateRecursively(
        at pathLabel: String? = nil,
        maximumEntries: Int,
        maximumDepth: Int = 64,
        skipHidden: Bool = true,
        skipUnreadableDirectories: Bool = false,
        excludedDirectoryNames: Set<String> = WorkspacePathPolicy.defaultExcludedDirectoryNames,
        excludedRelativePaths: Set<String> = [],
        _maximumResolvedSymbolicLinkTargetComponentsForTesting: Int? = nil
    ) throws -> WorkspaceEnumerationSnapshot {
        guard maximumEntries >= 0,
              maximumEntries <= Self.absoluteMaximumEnumerationEntries
        else {
            throw WorkspacePathPolicyError.invalidLimit(
                "Maximum entry count must be between 0 and \(Self.absoluteMaximumEnumerationEntries)."
            )
        }
        guard maximumDepth >= 0,
              maximumDepth <= Self.absoluteMaximumEnumerationDepth
        else {
            throw WorkspacePathPolicyError.invalidLimit(
                "Maximum directory depth must be between 0 and \(Self.absoluteMaximumEnumerationDepth)."
            )
        }
#if DEBUG
        let maximumResolvedSymbolicLinkTargetComponents =
            _maximumResolvedSymbolicLinkTargetComponentsForTesting ?? maximumEntries
#else
        let maximumResolvedSymbolicLinkTargetComponents = maximumEntries
#endif
        guard maximumResolvedSymbolicLinkTargetComponents >= 0,
              maximumResolvedSymbolicLinkTargetComponents <= maximumEntries
        else {
            throw WorkspacePathPolicyError.invalidLimit(
                "Maximum resolved symbolic-link target component count must be between 0 and the maximum entry count."
            )
        }

        let components: [String]
        if let pathLabel, !isWorkspaceRootLabel(pathLabel) {
            components = try validateRelativeLabel(pathLabel)
        } else {
            components = []
        }
        let prefix = components.joined(separator: "/")
        return try withRootDescriptor { rootDescriptor in
            let body: (Int32) throws -> WorkspaceEnumerationSnapshot = { descriptor in
                var state = EnumerationState(
                    maximumEntries: maximumEntries,
                    maximumObservedEntries:
                        maximumEntries * Self.enumerationObservationMultiplier
                        + Self.enumerationObservationAllowance,
                    maximumResolvedSymbolicLinkTargetComponents:
                        maximumResolvedSymbolicLinkTargetComponents,
                    maximumDepth: maximumDepth,
                    skipHidden: skipHidden,
                    excludedDirectoryNames: excludedDirectoryNames,
                    excludedRelativePaths: excludedRelativePaths
                )
                state.skipsUnreadableDirectories = skipUnreadableDirectories
                try enumerateDirectory(
                    descriptor,
                    prefix: prefix,
                    depth: 0,
                    state: &state
                )
                state.entries.sort { $0.relativePath < $1.relativePath }
                state.symbolicLinks.sort { $0.relativePath < $1.relativePath }
                return WorkspaceEnumerationSnapshot(
                    entries: state.entries,
                    symbolicLinks: state.symbolicLinks,
                    entriesTruncated: state.entriesTruncated,
                    depthLimited: state.depthLimited,
                    symbolicLinkTargetResolutionLimited:
                        state.symbolicLinkTargetResolutionLimited,
                    containsUnsupportedEntries: state.containsUnsupportedEntries,
                    unreadableDirectories: state.unreadableDirectories
                )
            }

            if components.isEmpty {
                return try body(rootDescriptor)
            }
            return try withOpenedDirectory(
                components: components,
                label: pathLabel ?? "",
                rootDescriptor: rootDescriptor,
                body
            )
        }
    }

    // MARK: - Compatibility URL APIs

    func existingFileURL(for pathLabel: String) throws -> URL {
        let components = try validateRelativeLabel(pathLabel)
        try withRootDescriptor { rootDescriptor in
            try withOpenedNode(
                components: components,
                label: pathLabel,
                rootDescriptor: rootDescriptor
            ) { _ in }
        }
        return url(for: components)
    }

    func listTarget(for pathLabel: String?) throws -> URL {
        guard let pathLabel, !isWorkspaceRootLabel(pathLabel) else {
            try validateWorkspaceRoot()
            return workspaceRoot
        }
        return try existingFileURL(for: pathLabel)
    }

    /// Validates a prospective write without creating directories or files.
    /// Use this before approval; use a descriptor-backed write after approval.
    func prospectiveWritableURL(forNewFile pathLabel: String) throws -> URL {
        let components = try validateRelativeLabel(pathLabel)
        try withRootDescriptor { rootDescriptor in
            try validateExistingAncestors(
                components.dropLast(),
                rootDescriptor: rootDescriptor
            )
            if try nodeExists(
                named: components.last!,
                beneath: components.dropLast(),
                rootDescriptor: rootDescriptor
            ) {
                try withOpenedNode(
                    components: components,
                    label: pathLabel,
                    rootDescriptor: rootDescriptor
                ) { _ in }
            }
        }
        return url(for: components)
    }

    func writableURL(forNewFile pathLabel: String) throws -> URL {
        let components = try validateRelativeLabel(pathLabel)
        try withRootDescriptor { rootDescriptor in
            try withParentDirectory(
                components: components,
                createMissing: true,
                rootDescriptor: rootDescriptor
            ) { parentDescriptor, finalComponent in
                var status = stat()
                let result = finalComponent.withCString { name in
                    Darwin.fstatat(
                        parentDescriptor,
                        name,
                        &status,
                        AT_SYMLINK_NOFOLLOW
                    )
                }
                if result == 0 {
                    guard (status.st_mode & S_IFMT) != S_IFLNK else {
                        throw WorkspacePathPolicyError.destinationOutsideWorkspace(pathLabel)
                    }
                } else if errno != ENOENT {
                    throw operationError(
                        path: pathLabel,
                        operation: "inspect destination",
                        code: errno
                    )
                }
            }
        }
        return url(for: components)
    }

    // MARK: - Descriptor traversal

    private func withRootDescriptor<T>(
        _ body: (Int32) throws -> T
    ) throws -> T {
        guard let rootIdentity else {
            // Preserve an actual access denial instead of reporting a replaced folder.
            if case .failure(let error) = Result(catching: { try WorkspaceRootValidator.validatedDirectory(workspaceRoot) }),
               case WorkspaceRootValidationError.accessFailed(_, let code) = error,
               code == EACCES || code == EPERM { throw error }
            throw WorkspacePathPolicyError.workspaceIdentityChanged
        }
        let result: T
        do {
            result = try WorkspaceRootValidator.withValidatedDirectoryDescriptor(
                workspaceRoot
            ) { validated, descriptor in
                guard validated.url.path == workspaceRoot.path,
                      validated.device == rootIdentity.device,
                      validated.inode == rootIdentity.inode,
                      validated.birthSeconds == rootIdentity.birthSeconds,
                      validated.birthNanoseconds == rootIdentity.birthNanoseconds
                else {
                    throw WorkspacePathPolicyError.workspaceIdentityChanged
                }
                return try body(descriptor)
            }
        } catch let error as WorkspaceRootValidationError {
            if case .accessFailed(_, let code) = error, code == EACCES || code == EPERM { throw error }
            throw WorkspacePathPolicyError.workspaceIdentityChanged
        }
        return result
    }

    private func withParentDirectory<T>(
        components: [String],
        createMissing: Bool,
        rootDescriptor: Int32,
        _ body: (Int32, String) throws -> T
    ) throws -> T {
        precondition(!components.isEmpty)
        return try withDirectoryChain(
            Array(components.dropLast()),
            createMissing: createMissing,
            rootDescriptor: rootDescriptor
        ) { parentDescriptor in
            try body(parentDescriptor, components.last!)
        }
    }

    private func withOpenedRegularFile<T>(
        components: [String],
        label: String,
        flags: Int32,
        rootDescriptor: Int32,
        _ body: (Int32) throws -> T
    ) throws -> T {
        try withParentDirectory(
            components: components,
            createMissing: false,
            rootDescriptor: rootDescriptor
        ) { parentDescriptor, finalComponent in
            let descriptor = try openRegularFileDescriptor(
                named: finalComponent,
                label: label,
                flags: flags,
                at: parentDescriptor
            )
            defer { Darwin.close(descriptor) }
            return try body(descriptor)
        }
    }

    private func openRegularFileDescriptor(
        named component: String,
        label: String,
        flags: Int32,
        at parentDescriptor: Int32
    ) throws -> Int32 {
        let descriptor = component.withCString { name in
            Darwin.openat(
                parentDescriptor,
                name,
                flags | O_CLOEXEC | O_NOFOLLOW
            )
        }
        guard descriptor >= 0 else {
            throw openError(path: label, code: errno)
        }

        var status = stat()
        guard Darwin.fstat(descriptor, &status) == 0 else {
            let code = errno
            Darwin.close(descriptor)
            throw operationError(
                path: label,
                operation: "inspect file",
                code: code
            )
        }
        guard (status.st_mode & S_IFMT) == S_IFREG else {
            Darwin.close(descriptor)
            throw WorkspacePathPolicyError.notRegularFile(label)
        }
        return descriptor
    }

    private func createTemporaryFile(
        in parentDescriptor: Int32,
        pathLabel: String
    ) throws -> (name: String, descriptor: Int32) {
        for _ in 0..<16 {
            let name = ".llmini-write-\(UUID().uuidString).tmp"
            let descriptor = name.withCString { temporaryName in
                Darwin.openat(
                    parentDescriptor,
                    temporaryName,
                    O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK,
                    mode_t(0o600)
                )
            }
            if descriptor >= 0 {
                return (name, descriptor)
            }
            let code = errno
            if code == EEXIST { continue }
            throw operationError(
                path: pathLabel,
                operation: "create replacement file",
                code: code
            )
        }
        throw WorkspacePathPolicyError.operationFailed(
            path: pathLabel,
            operation: "create replacement file",
            code: EEXIST
        )
    }

    private func directoryIdentity(
        of descriptor: Int32,
        path: String
    ) throws -> RootIdentity {
        var status = stat()
        guard Darwin.fstat(descriptor, &status) == 0 else {
            throw operationError(
                path: path,
                operation: "inspect parent directory",
                code: errno
            )
        }
        guard (status.st_mode & S_IFMT) == S_IFDIR else {
            throw WorkspacePathPolicyError.destinationOutsideWorkspace(path)
        }
        return RootIdentity(status: status)
    }

    private func verifyDirectoryStillReachable(
        components: [String],
        expectedIdentity: RootIdentity,
        pathLabel: String
    ) throws {
        try withRootDescriptor { freshRootDescriptor in
            try withDirectoryChain(
                components,
                createMissing: false,
                rootDescriptor: freshRootDescriptor,
                missingPathLabel: pathLabel
            ) { freshParentDescriptor in
                let currentIdentity = try directoryIdentity(
                    of: freshParentDescriptor,
                    path: pathLabel
                )
                guard currentIdentity == expectedIdentity else {
                    throw WorkspacePathPolicyError.destinationOutsideWorkspace(pathLabel)
                }
            }
        }
    }

    private func pathReferencesFile(
        named component: String,
        descriptor: Int32,
        at parentDescriptor: Int32
    ) -> Bool {
        var descriptorStatus = stat()
        guard Darwin.fstat(descriptor, &descriptorStatus) == 0,
              (descriptorStatus.st_mode & S_IFMT) == S_IFREG
        else { return false }

        var pathStatus = stat()
        let result = component.withCString { name in
            Darwin.fstatat(
                parentDescriptor,
                name,
                &pathStatus,
                AT_SYMLINK_NOFOLLOW
            )
        }
        guard result == 0,
              (pathStatus.st_mode & S_IFMT) == S_IFREG
        else { return false }
        return descriptorStatus.st_dev == pathStatus.st_dev
            && descriptorStatus.st_ino == pathStatus.st_ino
    }

    private func readExactDescriptorData(
        _ descriptor: Int32,
        expectedByteCount: Int,
        pathLabel: String,
        expectedIdentity: RegularFileIdentity? = nil
    ) throws -> Data {
        guard expectedByteCount >= 0,
              expectedByteCount < Int.max
        else {
            throw WorkspacePathPolicyError.invalidLimit(
                "Invalid byte count for conditional file verification"
            )
        }
        guard Darwin.lseek(descriptor, 0, SEEK_SET) == 0 else {
            throw operationError(
                path: pathLabel,
                operation: "rewind file for verification",
                code: errno
            )
        }
        let snapshot = try BoundedFileReader.read(
            fileDescriptor: descriptor,
            maximumBytes: expectedByteCount
        )
        guard !snapshot.isTruncated,
              snapshot.data.count == expectedByteCount
        else {
            throw WorkspacePathPolicyError.fileIdentityChanged(pathLabel)
        }
        if let expectedIdentity,
           !snapshot.identity.matchesContents(of: expectedIdentity) {
            throw WorkspacePathPolicyError.fileIdentityChanged(pathLabel)
        }
        return snapshot.data
    }

    private func directoryEntrySnapshot(
        named component: String,
        at parentDescriptor: Int32
    ) -> DirectoryEntrySnapshot? {
        var status = stat()
        let result = component.withCString { name in
            Darwin.fstatat(
                parentDescriptor,
                name,
                &status,
                AT_SYMLINK_NOFOLLOW
            )
        }
        guard result == 0 else { return nil }

        let entryIdentity = DirectoryEntryIdentity(
            device: Int64(status.st_dev),
            inode: UInt64(status.st_ino),
            fileType: status.st_mode & S_IFMT,
            size: Int64(status.st_size),
            modificationSeconds: Int64(status.st_mtimespec.tv_sec),
            modificationNanoseconds: Int64(status.st_mtimespec.tv_nsec),
            changeSeconds: Int64(status.st_ctimespec.tv_sec),
            changeNanoseconds: Int64(status.st_ctimespec.tv_nsec)
        )
        let regularIdentity: RegularFileIdentity?
        if (status.st_mode & S_IFMT) == S_IFREG {
            regularIdentity = RegularFileIdentity(
                device: Int64(status.st_dev),
                inode: UInt64(status.st_ino),
                size: Int64(status.st_size),
                modificationSeconds: Int64(status.st_mtimespec.tv_sec),
                modificationNanoseconds: Int64(status.st_mtimespec.tv_nsec),
                changeSeconds: Int64(status.st_ctimespec.tv_sec),
                changeNanoseconds: Int64(status.st_ctimespec.tv_nsec)
            )
        } else {
            regularIdentity = nil
        }
        return DirectoryEntrySnapshot(
            identity: entryIdentity,
            regularFileIdentity: regularIdentity
        )
    }

    private func directoryEntryIdentity(
        named component: String,
        at parentDescriptor: Int32
    ) -> DirectoryEntryIdentity? {
        directoryEntrySnapshot(
            named: component,
            at: parentDescriptor
        )?.identity
    }

    private func displacedEntryMatchesApprovedFile(
        _ entry: DirectoryEntrySnapshot,
        expectedIdentity: RegularFileIdentity
    ) -> Bool {
        guard let actual = entry.regularFileIdentity else { return false }
        // rename/exchange may update ctime itself. Device, inode, size and mtime
        // identify the file/content approved immediately before the exchange.
        return actual.device == expectedIdentity.device
            && actual.inode == expectedIdentity.inode
            && actual.size == expectedIdentity.size
            && actual.modificationSeconds == expectedIdentity.modificationSeconds
            && actual.modificationNanoseconds == expectedIdentity.modificationNanoseconds
    }

    /// RENAME_EXCL succeeded but the destination did not reference the file
    /// descriptor we prepared. Move the unexpected entry away from the user-
    /// visible destination atomically, then remove only the private quarantine
    /// name. A same-user adversary can keep racing names, but cannot make this
    /// operation report success for unverified content.
    private func quarantineUnexpectedPublication(
        destinationName: String,
        preferredQuarantineName: String,
        parentDescriptor: Int32
    ) {
        let candidates = [preferredQuarantineName]
            + (0..<4).map { _ in ".llmini-rejected-\(UUID().uuidString).tmp" }
        for quarantineName in candidates {
            let result = destinationName.withCString { destinationPath in
                quarantineName.withCString { quarantinePath in
                    Darwin.renameatx_np(
                        parentDescriptor,
                        destinationPath,
                        parentDescriptor,
                        quarantinePath,
                        Self.renameExclusiveFlag
                    )
                }
            }
            if result == 0 {
                removeEntryWithoutFollowing(
                    named: quarantineName,
                    at: parentDescriptor
                )
                return
            }
            if errno == ENOENT { return }
            if errno != EEXIST { return }
        }
    }

    /// If the replacement source name was substituted just before RENAME_SWAP,
    /// the approved original is now retained under the private temporary name.
    /// Swap it back, then remove the unexpected private entry.
    private func attemptApprovedFileRestore(
        temporaryName: String,
        destinationName: String,
        approvedDescriptor: Int32,
        parentDescriptor: Int32
    ) {
        guard pathReferencesFile(
            named: temporaryName,
            descriptor: approvedDescriptor,
            at: parentDescriptor
        ) else { return }
        let result = temporaryName.withCString { temporaryPath in
            destinationName.withCString { destinationPath in
                Darwin.renameatx_np(
                    parentDescriptor,
                    temporaryPath,
                    parentDescriptor,
                    destinationPath,
                    Self.renameSwapFlag
                )
            }
        }
        guard result == 0,
              pathReferencesFile(
                named: destinationName,
                descriptor: approvedDescriptor,
                at: parentDescriptor
              )
        else { return }
        removeEntryWithoutFollowing(
            named: temporaryName,
            at: parentDescriptor
        )
    }

    private func removeEntryWithoutFollowing(
        named component: String,
        at parentDescriptor: Int32
    ) {
        var status = stat()
        let inspected = component.withCString { name in
            Darwin.fstatat(
                parentDescriptor,
                name,
                &status,
                AT_SYMLINK_NOFOLLOW
            )
        }
        guard inspected == 0 else { return }
        let flags = (status.st_mode & S_IFMT) == S_IFDIR ? AT_REMOVEDIR : 0
        _ = component.withCString { name in
            Darwin.unlinkat(parentDescriptor, name, flags)
        }
    }

    /// Darwin has no public inode-compare-and-swap rename. RENAME_SWAP lets us
    /// retain the actually displaced entry, verify it, and cooperatively restore
    /// it on conflict. A same-user process mutating either name during this short
    /// verification/rollback window can still defeat rollback; it cannot make us
    /// follow a symlink or write through the displaced inode.
    private func attemptVerifiedExchangeRollback(
        temporaryName: String,
        destinationName: String,
        replacementDescriptor: Int32,
        displacedEntryIdentity: DirectoryEntryIdentity?,
        parentDescriptor: Int32
    ) {
        guard let displacedEntryIdentity,
              pathReferencesFile(
                named: destinationName,
                descriptor: replacementDescriptor,
                at: parentDescriptor
              ),
              directoryEntryIdentity(
                named: temporaryName,
                at: parentDescriptor
              ) == displacedEntryIdentity
        else { return }

        _ = temporaryName.withCString { temporaryPath in
            destinationName.withCString { destinationPath in
                Darwin.renameatx_np(
                    parentDescriptor,
                    temporaryPath,
                    parentDescriptor,
                    destinationPath,
                    Self.renameSwapFlag
                )
            }
        }
    }

    private func unlinkIfSameFile(
        named component: String,
        descriptor: Int32,
        at parentDescriptor: Int32
    ) {
        guard pathReferencesFile(
            named: component,
            descriptor: descriptor,
            at: parentDescriptor
        ) else { return }
        _ = component.withCString { name in
            Darwin.unlinkat(parentDescriptor, name, 0)
        }
    }

    private func synchronizeFile(
        _ descriptor: Int32,
        pathLabel: String
    ) throws {
        while Darwin.fsync(descriptor) != 0 {
            let code = errno
            if code == EINTR { continue }
            throw operationError(
                path: pathLabel,
                operation: "synchronize file",
                code: code
            )
        }
    }

    private func synchronizeDirectory(
        _ descriptor: Int32,
        pathLabel: String
    ) throws {
#if DEBUG
        if let code = directorySyncErrorForTesting {
            throw WorkspacePathPolicyError.operationFailed(
                path: pathLabel,
                operation: "synchronize directory",
                code: code
            )
        }
#endif
        while Darwin.fsync(descriptor) != 0 {
            let code = errno
            if code == EINTR { continue }
            throw operationError(
                path: pathLabel,
                operation: "synchronize directory",
                code: code
            )
        }
    }

    private func synchronizeCommittedDirectory(
        _ descriptor: Int32,
        pathLabel: String,
        identity: RegularFileIdentity
    ) throws {
        do {
            try synchronizeDirectory(descriptor, pathLabel: pathLabel)
        } catch let error as WorkspacePathPolicyError {
            if case .operationFailed(_, _, let code) = error {
                throw WorkspacePathPolicyError.committedButNotDurable(
                    path: pathLabel,
                    identity: identity,
                    code: code
                )
            }
            throw error
        }
    }

    private func withOpenedDirectory<T>(
        components: [String],
        label: String,
        rootDescriptor: Int32,
        _ body: (Int32) throws -> T
    ) throws -> T {
        try withDirectoryChain(
            components,
            createMissing: false,
            rootDescriptor: rootDescriptor,
            missingPathLabel: label,
            body
        )
    }

    private func withOpenedNode<T>(
        components: [String],
        label: String,
        rootDescriptor: Int32,
        _ body: (Int32) throws -> T
    ) throws -> T {
        try withParentDirectory(
            components: components,
            createMissing: false,
            rootDescriptor: rootDescriptor
        ) { parentDescriptor, finalComponent in
            let descriptor = finalComponent.withCString { name in
                Darwin.openat(
                    parentDescriptor,
                    name,
                    O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK
                )
            }
            guard descriptor >= 0 else {
                throw openError(path: label, code: errno)
            }
            defer { Darwin.close(descriptor) }
            return try body(descriptor)
        }
    }

    private func withDirectoryChain<T>(
        _ components: [String],
        createMissing: Bool,
        rootDescriptor: Int32,
        missingPathLabel: String? = nil,
        _ body: (Int32) throws -> T
    ) throws -> T {
        func descend(_ index: Int, from parentDescriptor: Int32) throws -> T {
            guard index < components.count else {
                return try body(parentDescriptor)
            }
            let component = components[index]
            let relativePath = components[0...index].joined(separator: "/")
            let descriptor = try openDirectory(
                named: component,
                relativePath: missingPathLabel ?? relativePath,
                at: parentDescriptor,
                createIfMissing: createMissing
            )
            defer { Darwin.close(descriptor) }
            return try descend(index + 1, from: descriptor)
        }
        return try descend(0, from: rootDescriptor)
    }

    private func openDirectory(
        named component: String,
        relativePath: String,
        at parentDescriptor: Int32,
        createIfMissing: Bool
    ) throws -> Int32 {
        func openExisting() -> Int32 {
            component.withCString { name in
                Darwin.openat(
                    parentDescriptor,
                    name,
                    O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW
                )
            }
        }

        var descriptor = openExisting()
        if descriptor >= 0 { return descriptor }
        var code = errno
        guard createIfMissing, code == ENOENT else {
            throw openError(path: relativePath, code: code)
        }

        let makeResult = component.withCString { name in
            Darwin.mkdirat(parentDescriptor, name, mode_t(0o700))
        }
        if makeResult != 0, errno != EEXIST {
            code = errno
            throw WorkspacePathPolicyError.cannotCreateDirectory(
                path: relativePath,
                reason: String(cString: strerror(code))
            )
        }

        descriptor = openExisting()
        guard descriptor >= 0 else {
            code = errno
            if code == ELOOP {
                throw WorkspacePathPolicyError.destinationOutsideWorkspace(relativePath)
            }
            throw WorkspacePathPolicyError.cannotCreateDirectory(
                path: relativePath,
                reason: String(cString: strerror(code))
            )
        }
        if makeResult == 0 {
            do {
                try synchronizeDirectory(
                    descriptor,
                    pathLabel: relativePath
                )
                try synchronizeDirectory(
                    parentDescriptor,
                    pathLabel: relativePath
                )
            } catch {
                Darwin.close(descriptor)
                throw error
            }
        }
        return descriptor
    }

    private func validateExistingAncestors(
        _ components: ArraySlice<String>,
        rootDescriptor: Int32
    ) throws {
        let components = Array(components)
        func descend(_ index: Int, from descriptor: Int32) throws {
            guard index < components.count else { return }
            let component = components[index]
            let relativePath = components[0...index].joined(separator: "/")
            let child = component.withCString { name in
                Darwin.openat(
                    descriptor,
                    name,
                    O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW
                )
            }
            if child < 0 {
                let code = errno
                if code == ENOENT { return }
                throw openError(path: relativePath, code: code)
            }
            defer { Darwin.close(child) }
            try descend(index + 1, from: child)
        }
        try descend(0, from: rootDescriptor)
    }

    private func nodeExists(
        named finalComponent: String,
        beneath parentComponents: ArraySlice<String>,
        rootDescriptor: Int32
    ) throws -> Bool {
        let parents = Array(parentComponents)
        func inspect(_ index: Int, from parentDescriptor: Int32) throws -> Bool {
            if index < parents.count {
                let component = parents[index]
                let relativePath = parents[0...index].joined(separator: "/")
                let childDescriptor = component.withCString { name in
                    Darwin.openat(
                        parentDescriptor,
                        name,
                        O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW
                    )
                }
                guard childDescriptor >= 0 else {
                    if errno == ENOENT { return false }
                    throw openError(path: relativePath, code: errno)
                }
                defer { Darwin.close(childDescriptor) }
                return try inspect(index + 1, from: childDescriptor)
            }

            var status = stat()
            let result = finalComponent.withCString { name in
                Darwin.fstatat(
                    parentDescriptor,
                    name,
                    &status,
                    AT_SYMLINK_NOFOLLOW
                )
            }
            if result == 0 { return true }
            if errno == ENOENT { return false }
            throw operationError(
                path: (parents + [finalComponent]).joined(separator: "/"),
                operation: "inspect destination",
                code: errno
            )
        }
        return try inspect(0, from: rootDescriptor)
    }

    // MARK: - Secure enumeration

    private func enumerateDirectory(
        _ descriptor: Int32,
        prefix: String,
        depth: Int,
        state: inout EnumerationState
    ) throws {
        try Task.checkCancellation()
        if state.entriesTruncated
            || state.symbolicLinkTargetResolutionLimited {
            return
        }

        let duplicatedDescriptor = Darwin.dup(descriptor)
        guard duplicatedDescriptor >= 0 else {
            throw operationError(
                path: prefix.isEmpty ? "." : prefix,
                operation: "duplicate directory descriptor",
                code: errno
            )
        }
        guard let directory = Darwin.fdopendir(duplicatedDescriptor) else {
            let code = errno
            Darwin.close(duplicatedDescriptor)
            throw operationError(
                path: prefix.isEmpty ? "." : prefix,
                operation: "open directory stream",
                code: code
            )
        }
        defer { Darwin.closedir(directory) }

        while true {
            try Task.checkCancellation()
            errno = 0
            guard let entryPointer = Darwin.readdir(directory) else {
                if errno != 0 {
                    throw operationError(
                        path: prefix.isEmpty ? "." : prefix,
                        operation: "read directory",
                        code: errno
                    )
                }
                return
            }

            guard let name = DarwinDirectoryEntry.name(entryPointer) else {
                throw operationError(
                    path: prefix.isEmpty ? "." : prefix,
                    operation: "read directory", code: EIO
                )
            }
            if name == "." || name == ".." { continue }
            guard state.observedEntries < state.maximumObservedEntries else {
                state.entriesTruncated = true
                return
            }
            state.observedEntries += 1
            if state.skipHidden && name.hasPrefix(".") { continue }

            var status = stat()
            let statResult = name.withCString { childName in
                Darwin.fstatat(
                    descriptor,
                    childName,
                    &status,
                    AT_SYMLINK_NOFOLLOW
                )
            }
            guard statResult == 0 else {
                let code = errno
                if code == ENOENT { continue }
                throw operationError(
                    path: joined(prefix, name),
                    operation: "inspect directory entry",
                    code: code
                )
            }

            let relativePath = joined(prefix, name)
            switch status.st_mode & S_IFMT {
            case S_IFREG:
                guard state.inspectedEntries < state.maximumEntries else {
                    state.entriesTruncated = true
                    return
                }
                state.inspectedEntries += 1
                state.entries.append(
                    WorkspaceEnumerationEntry(
                        relativePath: relativePath,
                        kind: .file,
                        byteCount: Int64(status.st_size)
                    )
                )
            case S_IFDIR:
                if state.excludedDirectoryNames.contains(name)
                    || state.excludedRelativePaths.contains(relativePath) {
                    continue
                }
                guard state.inspectedEntries < state.maximumEntries else {
                    state.entriesTruncated = true
                    return
                }
                state.inspectedEntries += 1
                state.entries.append(
                    WorkspaceEnumerationEntry(
                        relativePath: relativePath,
                        kind: .directory,
                        byteCount: nil
                    )
                )
                guard depth < state.maximumDepth else {
                    state.depthLimited = true
                    continue
                }
                let childDescriptor = name.withCString { childName in
                    Darwin.openat(
                        descriptor,
                        childName,
                        O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW
                    )
                }
                guard childDescriptor >= 0 else {
                    let code = errno
                    if code == ENOENT { continue }
                    if state.skipsUnreadableDirectories && (code == EACCES || code == EPERM) {
                        state.unreadableDirectories.append(relativePath); continue
                    }
                    throw openError(path: relativePath, code: code)
                }
                do {
                    try enumerateDirectory(
                        childDescriptor,
                        prefix: relativePath,
                        depth: depth + 1,
                        state: &state
                    )
                    Darwin.close(childDescriptor)
                } catch {
                    Darwin.close(childDescriptor)
                    if state.skipsUnreadableDirectories,
                       case WorkspacePathPolicyError.operationFailed(_, _, let code) = error,
                       code == EACCES || code == EPERM {
                        state.unreadableDirectories.append(relativePath); continue
                    }
                    throw error
                }
            case S_IFLNK:
                guard state.inspectedEntries < state.maximumEntries else {
                    state.entriesTruncated = true
                    return
                }
                state.inspectedEntries += 1
                let remainingTargetComponentBudget =
                    state.maximumResolvedSymbolicLinkTargetComponents
                    - state.resolvedSymbolicLinkTargetComponents
                let captured = try symbolicLinkEntry(
                    named: name,
                    relativePath: relativePath,
                    status: status,
                    parentDescriptor: descriptor,
                    maximumResolvedTargetComponents:
                        remainingTargetComponentBudget
                )
                state.symbolicLinks.append(captured.entry)
                state.resolvedSymbolicLinkTargetComponents +=
                    captured.reservedComponentCount
                if captured.resolutionLimitReached {
                    state.symbolicLinkTargetResolutionLimited = true
                    return
                }
            default:
                // Sockets, devices and FIFOs are deliberately omitted.
                state.containsUnsupportedEntries = true
                continue
            }

            if state.entriesTruncated
                || state.symbolicLinkTargetResolutionLimited {
                return
            }
        }
    }

    /// Captures a link without resolving it, then proves that the same link
    /// identity is still present after its target bytes were read.
    private func symbolicLinkEntry(
        named name: String,
        relativePath: String,
        status: stat,
        parentDescriptor: Int32,
        maximumResolvedTargetComponents: Int
    ) throws -> (
        entry: WorkspaceSymbolicLinkEntry,
        reservedComponentCount: Int,
        resolutionLimitReached: Bool
    ) {
        let identity = workspaceNodeIdentity(status)
        guard identity.size >= 0,
              identity.size <= Int64(Self.maximumPathLabelBytes)
        else {
            throw WorkspacePathPolicyError.invalidLimit(
                "Symbolic link target exceeds the bounded observation limit."
            )
        }
        var bytes = [UInt8](
            repeating: 0,
            count: max(Int(identity.size) + 1, 1)
        )
        let length = name.withCString { childName in
            bytes.withUnsafeMutableBytes { storage in
                Darwin.readlinkat(
                    parentDescriptor,
                    childName,
                    storage.baseAddress?.assumingMemoryBound(to: CChar.self),
                    storage.count
                )
            }
        }
        guard length >= 0,
              length == Int(identity.size),
              length < bytes.count
        else {
            let code = length < 0 ? errno : EAGAIN
            throw operationError(
                path: relativePath,
                operation: "observe symbolic link target",
                code: code
            )
        }

        var confirmation = stat()
        let confirmationResult = name.withCString { childName in
            Darwin.fstatat(
                parentDescriptor,
                childName,
                &confirmation,
                AT_SYMLINK_NOFOLLOW
            )
        }
        guard confirmationResult == 0,
              workspaceNodeIdentity(confirmation) == identity
        else {
            throw WorkspacePathPolicyError.fileIdentityChanged(relativePath)
        }
        let target = Data(bytes.prefix(length))
        let proof = containedSymbolicLinkTargetPath(
            target,
            parentDescriptor: parentDescriptor,
            maximumResolvedComponents: maximumResolvedTargetComponents
        )
        return (
            WorkspaceSymbolicLinkEntry(
                relativePath: relativePath,
                target: target,
                identity: identity,
                containedTargetPathIdentities: proof.identities
            ),
            proof.reservedComponentCount,
            proof.resolutionLimitReached
        )
    }

    /// Proves a deliberately narrow safe subset of symbolic-link targets.
    /// Targets must be existing relative paths composed only of ordinary child
    /// names. Each component is resolved by the filesystem and rejected if it
    /// is itself a link; `.`/`..`, dangling paths, sockets, and devices fail
    /// closed. This avoids case-folding and Unicode-normalization guesses.
    private func containedSymbolicLinkTargetPath(
        _ target: Data,
        parentDescriptor: Int32,
        maximumResolvedComponents: Int
    ) -> SymbolicLinkTargetProof {
        guard let target = String(data: target, encoding: .utf8),
              !target.hasPrefix("/")
        else {
            return SymbolicLinkTargetProof(
                identities: nil,
                reservedComponentCount: 0,
                resolutionLimitReached: false
            )
        }
        let components = target.split(
            separator: "/",
            omittingEmptySubsequences: false
        ).map(String.init)
        guard !components.isEmpty,
              components.count <= Self.maximumPathComponents,
              components.allSatisfy({ component in
                  !component.isEmpty
                      && component != "."
                      && component != ".."
                      && component.utf8.count
                          <= Self.maximumPathComponentBytes
              })
        else {
            return SymbolicLinkTargetProof(
                identities: nil,
                reservedComponentCount: 0,
                resolutionLimitReached: false
            )
        }
        guard components.count <= maximumResolvedComponents else {
            return SymbolicLinkTargetProof(
                identities: nil,
                reservedComponentCount: 0,
                resolutionLimitReached: true
            )
        }

        var directoryDescriptor = Darwin.dup(parentDescriptor)
        guard directoryDescriptor >= 0 else {
            return SymbolicLinkTargetProof(
                identities: nil,
                reservedComponentCount: components.count,
                resolutionLimitReached: false
            )
        }
        defer { Darwin.close(directoryDescriptor) }
        var identities: [WorkspaceNodeIdentity] = []
        identities.reserveCapacity(components.count)
        for (index, component) in components.enumerated() {
            var status = stat()
            let statResult = component.withCString { name in
                Darwin.fstatat(
                    directoryDescriptor,
                    name,
                    &status,
                    AT_SYMLINK_NOFOLLOW
                )
            }
            guard statResult == 0 else {
                return SymbolicLinkTargetProof(
                    identities: nil,
                    reservedComponentCount: components.count,
                    resolutionLimitReached: false
                )
            }
            let type = status.st_mode & S_IFMT
            guard type == S_IFREG || type == S_IFDIR else {
                return SymbolicLinkTargetProof(
                    identities: nil,
                    reservedComponentCount: components.count,
                    resolutionLimitReached: false
                )
            }
            identities.append(workspaceNodeIdentity(status))
            guard index < components.count - 1 else { continue }
            guard type == S_IFDIR else {
                return SymbolicLinkTargetProof(
                    identities: nil,
                    reservedComponentCount: components.count,
                    resolutionLimitReached: false
                )
            }
            let childDescriptor = component.withCString { name in
                Darwin.openat(
                    directoryDescriptor,
                    name,
                    O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW
                )
            }
            guard childDescriptor >= 0 else {
                return SymbolicLinkTargetProof(
                    identities: nil,
                    reservedComponentCount: components.count,
                    resolutionLimitReached: false
                )
            }
            Darwin.close(directoryDescriptor)
            directoryDescriptor = childDescriptor
        }
        return SymbolicLinkTargetProof(
            identities: identities,
            reservedComponentCount: components.count,
            resolutionLimitReached: false
        )
    }

    private func workspaceNodeIdentity(_ status: stat) -> WorkspaceNodeIdentity {
        WorkspaceNodeIdentity(
            device: Int64(status.st_dev),
            inode: UInt64(status.st_ino),
            mode: status.st_mode,
            size: Int64(status.st_size),
            modificationSeconds: Int64(status.st_mtimespec.tv_sec),
            modificationNanoseconds: Int64(status.st_mtimespec.tv_nsec),
            changeSeconds: Int64(status.st_ctimespec.tv_sec),
            changeNanoseconds: Int64(status.st_ctimespec.tv_nsec),
            birthSeconds: Int64(status.st_birthtimespec.tv_sec),
            birthNanoseconds: Int64(status.st_birthtimespec.tv_nsec)
        )
    }

    // MARK: - Validation and errors

    /// Absolute paths inside the project resolve to the same relative labels as ordinary workspace paths.
    func relativeLabel(_ pathLabel: String) throws -> String {
        guard pathLabel.hasPrefix("/") else { return pathLabel }
        let root = workspaceRoot.path.hasSuffix("/") ? workspaceRoot.path : workspaceRoot.path + "/"
        if pathLabel.hasPrefix(root), pathLabel.count > root.count {
            return String(pathLabel.dropFirst(root.count))
        }
        // Alternative case and APFS volume spelling must prove the same root
        // identity. Do not resolve symlinks or normalize away traversal labels.
        let parts = pathLabel.split(separator: "/", omittingEmptySubsequences: false)
        guard pathLabel.utf8.count <= Self.maximumPathLabelBytes,
              parts.count <= Self.maximumPathComponents + 1,
              !parts.dropFirst().contains(where: { $0.isEmpty || $0 == "." || $0 == ".." }),
              !pathLabel.unicodeScalars.contains(where: Self.isUnsafePathScalar) else {
            throw WorkspacePathPolicyError.absolutePathNotAllowed(path: pathLabel)
        }
        var ancestor = URL(fileURLWithPath: pathLabel).deletingLastPathComponent()
        var suffix = [String(parts.last ?? "")]
        while ancestor.path != "/" {
            if let validated = try? WorkspaceRootValidator.validatedDirectory(ancestor),
               matchesValidatedRoot(validated) { return suffix.joined(separator: "/") }
            suffix.insert(ancestor.lastPathComponent, at: 0)
            ancestor.deleteLastPathComponent()
        }
        throw WorkspacePathPolicyError.absolutePathNotAllowed(path: pathLabel)
    }

    /// True for the project folder itself, written as an absolute path.
    func isWorkspaceRootLabel(_ pathLabel: String) -> Bool {
        var trimmed = pathLabel
        while trimmed.count > 1, trimmed.hasSuffix("/") { trimmed.removeLast() }
        if trimmed == workspaceRoot.path { return true }
        guard trimmed.hasPrefix("/") else { return false }
        guard let validated = try? WorkspaceRootValidator.validatedDirectory(URL(fileURLWithPath: trimmed)) else { return false }
        return matchesValidatedRoot(validated)
    }

    private func validateRelativeLabel(_ pathLabel: String) throws -> [String] {
        let pathLabel = try relativeLabel(pathLabel)
        if pathLabel.isEmpty { throw WorkspacePathPolicyError.emptyPathLabel }
        if pathLabel.contains("\u{0000}") {
            throw WorkspacePathPolicyError.nullCharacterInPath
        }
        guard !pathLabel.unicodeScalars.contains(where: Self.isUnsafePathScalar) else {
            throw WorkspacePathPolicyError.unsafeControlCharacterInPath
        }
        guard pathLabel.utf8.count <= Self.maximumPathLabelBytes else {
            throw WorkspacePathPolicyError.invalidLimit(
                "Path label exceeds the \(Self.maximumPathLabelBytes)-byte limit."
            )
        }

        let components = pathLabel
            .split(separator: "/", omittingEmptySubsequences: false)
            .map(String.init)
        if components.contains("") {
            throw WorkspacePathPolicyError.emptyPathComponent
        }
        guard components.count <= Self.maximumPathComponents else {
            throw WorkspacePathPolicyError.invalidLimit(
                "Path label exceeds the \(Self.maximumPathComponents)-component limit."
            )
        }
        for component in components
        where component.utf8.count > Self.maximumPathComponentBytes {
            throw WorkspacePathPolicyError.invalidLimit(
                "Path component exceeds the \(Self.maximumPathComponentBytes)-byte limit."
            )
        }
        for component in components where component == "." || component == ".." {
            throw WorkspacePathPolicyError.forbiddenComponent(component)
        }
        return components
    }

    private static func isUnsafePathScalar(_ scalar: Unicode.Scalar) -> Bool {
        switch scalar.properties.generalCategory {
        case .control, .format, .lineSeparator, .paragraphSeparator:
            return true
        case .spaceSeparator:
            // Ordinary U+0020 spaces are visible and supported in file names;
            // non-breaking/thin Unicode spaces can make approval titles
            // visually ambiguous and are rejected.
            return scalar.value != 0x0020
        default:
            return false
        }
    }

    private func validateWorkspaceRoot() throws {
        try withRootDescriptor { _ in }
    }

    private static func identity(of url: URL) -> RootIdentity? {
        let descriptor = url.path.withCString { path in
            Darwin.open(
                path,
                O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW
            )
        }
        guard descriptor >= 0 else { return nil }
        defer { Darwin.close(descriptor) }

        var information = stat()
        guard Darwin.fstat(descriptor, &information) == 0,
              (information.st_mode & S_IFMT) == S_IFDIR
        else { return nil }
        return RootIdentity(status: information)
    }

    private func openError(
        path: String,
        code: Int32
    ) -> WorkspacePathPolicyError {
        switch code {
        case ENOENT:
            return .pathDoesNotExist(path)
        case ELOOP:
            return .destinationOutsideWorkspace(path)
        default:
            return .operationFailed(
                path: path,
                operation: "open path",
                code: code
            )
        }
    }

    private func operationError(
        path: String,
        operation: String,
        code: Int32
    ) -> WorkspacePathPolicyError {
        .operationFailed(path: path, operation: operation, code: code)
    }

    private static func writeAll(
        _ data: Data,
        to descriptor: Int32,
        pathLabel: String
    ) throws {
        try Task.checkCancellation()
        try data.withUnsafeBytes { rawBuffer in
            guard let baseAddress = rawBuffer.baseAddress else { return }
            var offset = 0
            while offset < rawBuffer.count {
                try Task.checkCancellation()
                let result = Darwin.write(
                    descriptor,
                    baseAddress.advanced(by: offset),
                    rawBuffer.count - offset
                )
                if result < 0 {
                    let code = errno
                    if code == EINTR { continue }
                    throw WorkspacePathPolicyError.operationFailed(
                        path: pathLabel,
                        operation: "write file",
                        code: code
                    )
                }
                guard result > 0 else {
                    throw WorkspacePathPolicyError.operationFailed(
                        path: pathLabel,
                        operation: "write file",
                        code: EIO
                    )
                }
                offset += result
            }
        }
    }

    private func joined(_ prefix: String, _ component: String) -> String {
        prefix.isEmpty ? component : "\(prefix)/\(component)"
    }

    private func url(for components: [String]) -> URL {
        components.reduce(workspaceRoot) { $0.appendingPathComponent($1) }
    }
}
