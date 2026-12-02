import CryptoKit
import Darwin
import Foundation

extension AgentRuntime {
    enum ProjectWorkspaceEffect: String, Codable, Hashable, Sendable {
        case unchanged
        case changed
        case unverifiable

        static func comparing(
            _ before: WorkspaceVerificationObservation?,
            _ after: WorkspaceVerificationObservation?
        ) -> ProjectWorkspaceEffect? {
            guard let before, let after else { return nil }
            guard case .complete(let beforeFingerprint, let beforeCount) = before,
                  case .complete(let afterFingerprint, let afterCount) = after
            else { return .unverifiable }
            return beforeFingerprint == afterFingerprint && beforeCount == afterCount
                ? .unchanged
                : .changed
        }

        /// Two durable representations accompany a project command. Never let
        /// the more optimistic one mask the other: changed dominates unknown,
        /// which dominates an unchanged claim.
        static func conservative(
            _ first: ProjectWorkspaceEffect?,
            _ second: ProjectWorkspaceEffect?
        ) -> ProjectWorkspaceEffect? {
            let values = [first, second].compactMap { $0 }
            if values.contains(.changed) { return .changed }
            if values.contains(.unverifiable) { return .unverifiable }
            return values.contains(.unchanged) ? .unchanged : nil
        }
    }

    /// App-owned evidence for one structured project command. The model/UI
    /// transcript is only a bounded diagnostic; completion gates consume this
    /// value so a passing-looking line cannot hide a non-zero process status.
    struct ProjectCommandReceipt: Codable, Hashable, Sendable {
        let commandKind: String
        let action: String?
        let packageManifestPath: String?
        let testFilter: String?
        /// Effective build configuration used by the helper. Nil is legacy
        /// evidence; a frozen literal Swift command requires app-recorded
        /// `debug` rather than accepting an unrecorded/default assumption.
        var configuration: String? = nil
        let processExitStatus: Int32?
        let terminationSignal: Int32?
        let executedTests: Int?
        let passedTests: Int?
        /// Net command-visible workspace effect captured immediately around
        /// the process. Nil is legacy/unobserved evidence and fails closed for
        /// an exact-file task contract.
        var workspaceEffect: ProjectWorkspaceEffect? = nil
        /// App-owned post-process observation used to refresh the finish
        /// diagnostic. It grants no tool authority or execution requirement.
        var workspaceObservation: WorkspaceVerificationObservation? = nil

        var processSucceeded: Bool {
            terminationSignal == nil && processExitStatus == 0
        }

        var testSucceeded: Bool {
            guard processSucceeded,
                  action == "test",
                  let executedTests,
                  let passedTests
            else { return false }
            return executedTests > 0 && passedTests == executedTests
        }

        var verificationSucceeded: Bool {
            action == "test" ? testSucceeded : processSucceeded
        }
    }

    /// Monotonic workspace-content generation. Repository metadata operations
    /// (git add/commit) do not advance it. A test or build is only evidence
    /// for the sequence it was recorded against.
    struct WorkspaceRevision: Codable, Hashable, Sendable {
        var sequence: UInt64
        /// Digest of committed content-changing receipts. Empty at sequence 0.
        var fingerprint: String

        static let zero = WorkspaceRevision(sequence: 0, fingerprint: "")

        func advancing(with receipts: [MutationReceipt]) -> WorkspaceRevision {
            var hasher = SHA256()
            if !fingerprint.isEmpty, let data = fingerprint.data(using: .utf8) {
                hasher.update(data: data)
            }
            for receipt in receipts where receipt.changedContents {
                hasher.update(data: Data(receipt.relativePath.utf8))
                hasher.update(data: Data(receipt.resultingDigest.utf8))
            }
            let digest = hasher.finalize().map { String(format: "%02x", $0) }.joined()
            return WorkspaceRevision(sequence: sequence &+ 1, fingerprint: digest)
        }
    }

    struct VerificationReceipt: Codable, Hashable, Sendable {
        let requirement: CompletionRequirement
        let revision: WorkspaceRevision
        let toolName: String
        let action: String?
        let succeeded: Bool
        let recordedAt: Date
        /// The exact command call this evidence belongs to. Optional only so
        /// snapshots written before verification receipts carried call IDs can
        /// decode; a new receipt always sets it.
        let callID: UUID?
        /// A verification result is provisional until the controller captures
        /// a complete workspace observation after the command has returned.
        /// Nil legacy/pending evidence deliberately fails closed.
        var workspaceObservation: WorkspaceVerificationObservation?
        /// Nil legacy evidence deliberately fails closed for process-backed
        /// build/test requirements.
        var projectCommandReceipt: ProjectCommandReceipt? = nil

        func isValid(for revision: WorkspaceRevision) -> Bool {
            guard succeeded,
                  toolName == "run_project_command" || toolName == TerminalToolbox.toolName,
                  let projectCommandReceipt,
                  projectCommandReceipt.verificationSucceeded,
                  let commandAction = projectCommandReceipt.action,
                  commandAction == "test" || commandAction == "build",
                  action == commandAction,
                  requirement == (commandAction == "test" ? .test : .build)
            else { return false }
            return self.revision.sequence == revision.sequence
                && self.revision.fingerprint == revision.fingerprint
                && workspaceObservation?.isComplete == true
        }
    }

    enum WorkspaceVerificationObservation: Codable, Hashable, Sendable {
        case complete(fingerprint: String, entryCount: Int)
        case unverifiable(reason: String)

        var isComplete: Bool {
            if case .complete = self { return true }
            return false
        }

        var failureReason: String? {
            guard case .unverifiable(let reason) = self else { return nil }
            return reason
        }
    }
}

/// Captures the net workspace-node state, not merely files the Agent wrote.
/// Symlink nodes are hashed without following their referents, and only links
/// whose existing chain is provably workspace-contained are accepted. This is
/// evidence about project-tree effects; it is not a sandbox or proof that an
/// approved process had no host-side effects. New, removed, replaced, or
/// normally edited workspace nodes invalidate it before the final answer.
/// Bounds never degrade to partial trust: hitting one returns an explicit
/// unverifiable observation and the completion gate stays closed.
enum WorkspaceDigestObserver {
    static let maximumEntries = 50_000
    static let maximumDepth = 64
    static let maximumHashedFileBytes = 128 * 1_024 * 1_024
    static let maximumHashedContentBytes = 512 * 1_024 * 1_024

    static func capture(
        policy: WorkspacePathPolicy,
        maximumEntries: Int = maximumEntries,
        maximumDepth: Int = maximumDepth,
        excludedDirectoryNames: Set<String> = WorkspacePathPolicy
            .defaultExcludedDirectoryNames,
        excludedRelativePaths: Set<String> = [],
        includeFileContents: Bool = false,
        maximumHashedContentBytes: Int = maximumHashedContentBytes,
        _beforeCoherenceCheckForTesting: (() throws -> Void)? = nil,
        _maximumResolvedSymbolicLinkTargetComponentsForTesting: Int? = nil
    ) -> AgentRuntime.WorkspaceVerificationObservation {
        guard maximumHashedContentBytes >= 0 else {
            return .unverifiable(reason: "invalid workspace content hashing limit")
        }
        do {
            let enumeration = try policy.enumerateRecursively(
                maximumEntries: maximumEntries,
                maximumDepth: maximumDepth,
                skipHidden: false,
                excludedDirectoryNames: excludedDirectoryNames,
                excludedRelativePaths: excludedRelativePaths,
                _maximumResolvedSymbolicLinkTargetComponentsForTesting:
                    _maximumResolvedSymbolicLinkTargetComponentsForTesting
            )
            if enumeration.entriesTruncated {
                return .unverifiable(
                    reason: "workspace enumeration exceeded \(maximumEntries) entries"
                )
            }
            if enumeration.depthLimited {
                return .unverifiable(
                    reason: "workspace enumeration exceeded depth \(maximumDepth)"
                )
            }
            if enumeration.symbolicLinkTargetResolutionLimited {
                return .unverifiable(
                    reason: "workspace symbolic-link target proof exceeded its bounded component limit"
                )
            }
            if enumeration.containsUnsupportedEntries {
                return .unverifiable(
                    reason: "workspace contains an unsupported node"
                )
            }
            if let reason = symbolicLinkContainmentFailure(
                policy: policy,
                enumeration.symbolicLinks,
                excludedDirectoryNames: excludedDirectoryNames,
                excludedRelativePaths: excludedRelativePaths
            ) {
                return .unverifiable(reason: reason)
            }

            var hasher = SHA256()
            var hashedContentBytes = 0
            var strictNodeIdentities: [String: WorkspaceNodeIdentity] = [:]
            let strictRootIdentity: WorkspaceNodeIdentity?
            if includeFileContents {
                let identity = try policy.rootNodeIdentity()
                strictRootIdentity = identity
                update(&hasher, with: "workspace-root")
                update(&hasher, with: String(identity.device))
                update(&hasher, with: String(identity.inode))
                update(&hasher, with: String(identity.mode))
                update(&hasher, with: String(identity.size))
                update(&hasher, with: String(identity.modificationSeconds))
                update(&hasher, with: String(identity.modificationNanoseconds))
                update(&hasher, with: String(identity.changeSeconds))
                update(&hasher, with: String(identity.changeNanoseconds))
                update(&hasher, with: String(identity.birthSeconds))
                update(&hasher, with: String(identity.birthNanoseconds))
            } else {
                strictRootIdentity = nil
            }
            for entry in enumeration.entries {
                update(&hasher, with: entry.relativePath)
                let strictIdentity: WorkspaceNodeIdentity?
                if includeFileContents {
                    let identity = try policy.nodeIdentity(
                        at: entry.relativePath
                    )
                    strictNodeIdentities[entry.relativePath] = identity
                    strictIdentity = identity
                    update(&hasher, with: String(identity.device))
                    update(&hasher, with: String(identity.inode))
                    update(&hasher, with: String(identity.mode))
                    update(&hasher, with: String(identity.size))
                    update(
                        &hasher,
                        with: String(identity.modificationSeconds)
                    )
                    update(
                        &hasher,
                        with: String(identity.modificationNanoseconds)
                    )
                    update(&hasher, with: String(identity.changeSeconds))
                    update(&hasher, with: String(identity.changeNanoseconds))
                    update(&hasher, with: String(identity.birthSeconds))
                    update(&hasher, with: String(identity.birthNanoseconds))
                } else {
                    strictIdentity = nil
                }
                switch entry.kind {
                case .directory:
                    if let strictIdentity,
                       strictIdentity.mode & S_IFMT != S_IFDIR {
                        return .unverifiable(
                            reason: "workspace changed while it was being observed"
                        )
                    }
                    update(&hasher, with: "directory")
                case .file:
                    update(&hasher, with: "file")
                    let identity = try policy.fileIdentity(at: entry.relativePath)
                    guard identity.size == entry.byteCount else {
                        return .unverifiable(
                            reason: "workspace changed while it was being observed"
                        )
                    }
                    update(&hasher, with: String(identity.device))
                    update(&hasher, with: String(identity.inode))
                    update(&hasher, with: String(identity.size))
                    update(&hasher, with: String(identity.modificationSeconds))
                    update(&hasher, with: String(identity.modificationNanoseconds))
                    if includeFileContents {
                        guard let strictIdentity,
                              strictIdentity.mode & S_IFMT == S_IFREG,
                              Self.matches(
                                  strictIdentity,
                                  regularFile: identity
                              )
                        else {
                            return .unverifiable(
                                reason: "workspace changed while it was being observed"
                            )
                        }
                        guard identity.size >= 0,
                              identity.size <= Int64(maximumHashedFileBytes),
                              identity.size <= Int64(
                                  maximumHashedContentBytes - hashedContentBytes
                              )
                        else {
                            return .unverifiable(
                                reason: "workspace content exceeds the strict hashing limit"
                            )
                        }
                        let snapshot = try policy.readFile(
                            at: entry.relativePath,
                            maximumBytes: Int(identity.size)
                        )
                        guard !snapshot.isTruncated,
                              snapshot.identity == identity
                        else {
                            return .unverifiable(
                                reason: "workspace changed while its bytes were being observed"
                            )
                        }
                        update(&hasher, with: "contents")
                        hasher.update(data: snapshot.data)
                        hashedContentBytes += snapshot.data.count
                        guard try policy.nodeIdentity(
                            at: entry.relativePath
                        ) == strictIdentity else {
                            return .unverifiable(
                                reason: "workspace changed while its bytes were being observed"
                            )
                        }
                    }
                }
            }
            // Symbolic links are workspace metadata, but observing them must
            // never dereference a target that may escape the selected root.
            // The descriptor-backed enumeration captured both the nofollow
            // identity and raw target bytes coherently.
            for link in enumeration.symbolicLinks {
                update(&hasher, with: link.relativePath)
                update(&hasher, with: "symbolic-link")
                update(&hasher, with: link.identity)
                hasher.update(data: link.target)
                hasher.update(data: Data([0]))
                for identity in link.containedTargetPathIdentities ?? [] {
                    update(&hasher, with: identity)
                }
            }
            if includeFileContents {
#if DEBUG
                try _beforeCoherenceCheckForTesting?()
#endif
                guard let strictRootIdentity,
                      try policy.rootNodeIdentity() == strictRootIdentity else {
                    return .unverifiable(
                        reason: "workspace root changed during strict observation"
                    )
                }
                let confirmation = try policy.enumerateRecursively(
                    maximumEntries: maximumEntries,
                    maximumDepth: maximumDepth,
                    skipHidden: false,
                    excludedDirectoryNames: excludedDirectoryNames,
                    excludedRelativePaths: excludedRelativePaths,
                    _maximumResolvedSymbolicLinkTargetComponentsForTesting:
                        _maximumResolvedSymbolicLinkTargetComponentsForTesting
                )
                guard !confirmation.entriesTruncated,
                      !confirmation.depthLimited,
                      !confirmation.symbolicLinkTargetResolutionLimited,
                      !confirmation.containsUnsupportedEntries,
                      confirmation.entries == enumeration.entries,
                      confirmation.symbolicLinks == enumeration.symbolicLinks
                else {
                    return .unverifiable(
                        reason: "workspace changed during strict observation"
                    )
                }
                for entry in confirmation.entries {
                    guard let expected = strictNodeIdentities[entry.relativePath] else {
                        return .unverifiable(reason: "workspace changed during strict observation: missing identity for " + entry.relativePath)
                    }
                    let observed = try policy.nodeIdentity(at: entry.relativePath)
                    guard observed == expected else {
                        let fields = [
                            ("device", observed.device != expected.device),
                            ("inode", observed.inode != expected.inode),
                            ("mode", observed.mode != expected.mode),
                            ("size", observed.size != expected.size),
                            ("mtime", observed.modificationSeconds != expected.modificationSeconds
                                || observed.modificationNanoseconds != expected.modificationNanoseconds),
                            ("ctime", observed.changeSeconds != expected.changeSeconds
                                || observed.changeNanoseconds != expected.changeNanoseconds),
                            ("birth", observed.birthSeconds != expected.birthSeconds
                                || observed.birthNanoseconds != expected.birthNanoseconds),
                        ].filter { $0.1 }.map { $0.0 }.joined(separator: ", ")
                        return .unverifiable(reason: "workspace changed during strict observation: "
                            + entry.relativePath + " (" + fields + ")")
                    }
                }
            }
            let fingerprint = hasher.finalize()
                .map { String(format: "%02x", $0) }
                .joined()
            return .complete(
                fingerprint: fingerprint,
                entryCount: enumeration.entries.count
                    + enumeration.symbolicLinks.count
            )
        } catch {
            return .unverifiable(
                reason: "workspace observation failed: \(error.localizedDescription)"
            )
        }
    }

    private static func update(_ hasher: inout SHA256, with value: String) {
        hasher.update(data: Data(value.utf8))
        // Workspace labels reject NUL, so this is an unambiguous field
        // delimiter without allocating a second manifest representation.
        hasher.update(data: Data([0]))
    }

    private static func update(
        _ hasher: inout SHA256,
        with identity: WorkspaceNodeIdentity
    ) {
        update(&hasher, with: String(identity.device))
        update(&hasher, with: String(identity.inode))
        update(&hasher, with: String(identity.mode))
        update(&hasher, with: String(identity.size))
        update(&hasher, with: String(identity.modificationSeconds))
        update(&hasher, with: String(identity.modificationNanoseconds))
        update(&hasher, with: String(identity.changeSeconds))
        update(&hasher, with: String(identity.changeNanoseconds))
        update(&hasher, with: String(identity.birthSeconds))
        update(&hasher, with: String(identity.birthNanoseconds))
    }

    /// Consumes the descriptor/filesystem-semantic proof captured during
    /// enumeration. A normal observation retains its historical conservative
    /// behavior when broad directory-name exclusions are active. Exact-scope
    /// observations additionally reject a link into their one app-owned
    /// excluded scratch directory by comparing actual node identities.
    private static func symbolicLinkContainmentFailure(
        policy: WorkspacePathPolicy,
        _ links: [WorkspaceSymbolicLinkEntry],
        excludedDirectoryNames: Set<String>,
        excludedRelativePaths: Set<String>
    ) -> String? {
        guard links.isEmpty || excludedDirectoryNames.isEmpty else {
            return "workspace contains a symbolic link beside unobserved directories"
        }
        var excludedIdentities: [WorkspaceNodeIdentity] = []
        for path in excludedRelativePaths {
            guard let identity = try? policy.nodeIdentity(at: path) else {
                return "excluded managed storage could not be identified"
            }
            excludedIdentities.append(identity)
        }
        for link in links {
            guard let targetPath = link.containedTargetPathIdentities,
                  !targetPath.isEmpty
            else {
                return "workspace contains an unproven symbolic-link target"
            }
            if targetPath.contains(where: { target in
                excludedIdentities.contains(where: { excluded in
                    sameNode(target, excluded)
                })
            }) {
                return "workspace symbolic link enters unobserved managed storage"
            }
        }
        return nil
    }

    private static func sameNode(
        _ first: WorkspaceNodeIdentity,
        _ second: WorkspaceNodeIdentity
    ) -> Bool {
        first.device == second.device
            && first.inode == second.inode
            && first.birthSeconds == second.birthSeconds
            && first.birthNanoseconds == second.birthNanoseconds
    }

    private static func matches(
        _ node: WorkspaceNodeIdentity,
        regularFile: RegularFileIdentity
    ) -> Bool {
        node.device == regularFile.device
            && node.inode == regularFile.inode
            && node.size == regularFile.size
            && node.modificationSeconds == regularFile.modificationSeconds
            && node.modificationNanoseconds
                == regularFile.modificationNanoseconds
            && node.changeSeconds == regularFile.changeSeconds
            && node.changeNanoseconds == regularFile.changeNanoseconds
    }
}

/// Bounded text snapshots for the change card. These are observations, never
/// permission checks: a partial snapshot must not stop an approved command.
struct WorkspaceChangeSnapshot: Sendable {
    struct Change: Sendable {
        let path: String
        let previous: Data?
        let resulting: Data?
    }
    static let maximumContentBytes = 16 * 1_024 * 1_024
    let files: [String: Data]
    let observedPaths: Set<String>
    let isComplete: Bool
    let enumerationComplete: Bool
    let excludedDirectories: Set<String>

    static func capture(
        policy: WorkspacePathPolicy,
        maximumEntries: Int = WorkspaceDigestObserver.maximumEntries,
        maximumFileBytes: Int = AgentToolbox.maxWriteBytes,
        maximumContentBytes: Int = maximumContentBytes
    ) -> Self {
        do {
            // The workspace may contain a nested repository (for example the
            // app the Agent is creating). Reuse the conservative literal-rule
            // parser; unknown patterns and reopened directories stay visible.
            var excluded = ignoredDirectories(policy: policy, paths: [".gitignore"])
            let initial = try policy.enumerateRecursively(
                maximumEntries: maximumEntries,
                maximumDepth: WorkspaceDigestObserver.maximumDepth,
                skipHidden: false, excludedRelativePaths: excluded)
            // The app's own folders ignore themselves (`WorkspaceGitExclude`): a `*`
            // names no folder, and reading it must not cost a second walk.
            let appIgnores = Set(WorkspaceGitExclude.ownedDirectories.map { $0 + "/" + WorkspaceGitExclude.ignoreFileName })
            let nestedIgnores = initial.entries.filter { $0.kind == .file && $0.relativePath.hasSuffix("/.gitignore") }
                .map(\.relativePath).filter { !appIgnores.contains($0) }
            excluded.formUnion(ignoredDirectories(policy: policy, paths: nestedIgnores))
            let tree: WorkspaceEnumerationSnapshot
            if nestedIgnores.isEmpty { tree = initial }
            else {
                tree = try policy.enumerateRecursively(
                    maximumEntries: maximumEntries,
                    maximumDepth: WorkspaceDigestObserver.maximumDepth,
                    skipHidden: false, excludedRelativePaths: excluded)
            }
            var files: [String: Data] = [:]
            var complete = !tree.isTruncated
            var remaining = maximumContentBytes
            let observed = Set(tree.entries.map(\.relativePath) + tree.symbolicLinks.map(\.relativePath))
            for entry in tree.entries where entry.kind == .file {
                guard let size = entry.byteCount, size <= maximumFileBytes, size <= remaining else {
                    complete = false
                    continue
                }
                do {
                    let value = try policy.readFile(at: entry.relativePath, maximumBytes: min(maximumFileBytes, remaining))
                    guard !value.isTruncated else { complete = false; continue }
                    guard isText(value.data) else { continue }
                    files[entry.relativePath] = value.data
                    remaining -= value.data.count
                } catch { complete = false }
            }
            return Self(files: files, observedPaths: observed, isComplete: complete, enumerationComplete: !tree.isTruncated, excludedDirectories: excluded)
        } catch {
            return Self(files: [:], observedPaths: [], isComplete: false, enumerationComplete: false, excludedDirectories: [])
        }
    }

    private static func ignoredDirectories(policy: WorkspacePathPolicy, paths: [String]) -> Set<String> {
        var directories = Set<String>()
        var remainingBytes = 1_024 * 1_024
        for path in paths.sorted().prefix(64) {
            guard remainingBytes > 0,
                  let ignore = try? policy.readFile(at: path, maximumBytes: min(64 * 1_024, remainingBytes)),
                  !ignore.isTruncated else { continue }
            remainingBytes -= ignore.data.count
            let parent = (path as NSString).deletingLastPathComponent
            for directory in GitAttributeScanExclusions.literalIgnoredRootDirectories(ignore: ignore.data) {
                directories.insert(parent.isEmpty ? directory : parent + "/" + directory)
            }
        }
        return directories
    }

    static func isText(_ data: Data) -> Bool {
        guard let text = String(data: data, encoding: .utf8) else { return false }
        return !text.unicodeScalars.contains {
            $0.properties.generalCategory == .control && ![9, 10, 13].contains($0.value)
        }
    }

    func changes(since previous: Self) -> [Change] {
        let excluded = excludedDirectories.union(previous.excludedDirectories)
        return Set(files.keys).union(previous.files.keys).sorted().compactMap { path in
            // An ignore-rule change is not a file deletion or creation.
            guard !excluded.contains(where: {
                path == $0 || path.hasPrefix($0 + "/")
            }) else { return nil }
            let old = previous.files[path], new = files[path]
            guard old != new else { return nil }
            // Absence is evidence only if that whole enumeration completed.
            // A skipped binary, oversized file or symlink is never a deletion.
            if old == nil, (!previous.enumerationComplete || previous.observedPaths.contains(path)) { return nil }
            if new == nil, (!enumerationComplete || observedPaths.contains(path)) { return nil }
            return Change(path: path, previous: old, resulting: new)
        }
    }
}

typealias WorkspaceChangesSink = @MainActor @Sendable ([WorkspaceChangeSnapshot.Change]) async throws -> Void
