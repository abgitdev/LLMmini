import CryptoKit
import Darwin
import Foundation

/// Contains the reviewed literal and a digest of the observation, never the
/// observed file's text. A persisted receipt alone cannot prove current disk
/// contents; the run owner refreshes these before accepting completion.
struct AgentFileContentReceipt: Codable, Hashable, Sendable {
    enum Status: String, Codable, Hashable, Sendable {
        case matched, notMatched, unavailable, tooLarge
    }

    let runID: UUID
    let criterion: AgentTaskContract.FileContentCriterion
    let revision: AgentRuntime.WorkspaceRevision
    let checkedAt: Date
    let status: Status
    let contentSHA256: String?

    func isValid(in state: AgentRuntime.AgentState) -> Bool {
        guard runID == state.id,
              state.taskContract?.requiredFileContents?.contains(criterion) == true,
              revision == state.workspaceRevision,
              status == .matched,
              checkedAt.timeIntervalSinceReferenceDate.isFinite,
              let contentSHA256, contentSHA256.utf8.count == 64 else { return false }
        return contentSHA256.utf8.allSatisfy {
            (48...57).contains($0) || (97...102).contains($0)
        }
    }
}

enum AgentFileContentVerifier {
    static let maximumFileBytes = 1_024 * 1_024

    static func capture(
        criteria: [AgentTaskContract.FileContentCriterion],
        policy: WorkspacePathPolicy,
        runID: UUID,
        revision: AgentRuntime.WorkspaceRevision,
        now: Date = .now
    ) throws -> [AgentFileContentReceipt] {
        try Task.checkCancellation()
        guard criteria.count <= AgentTaskContract.maximumRequiredFileContents else {
            throw AgentTaskContractError.tooManyRequiredFileContents
        }
        var receipts: [AgentFileContentReceipt] = []
        for criterion in criteria {
            try Task.checkCancellation()
            let status: AgentFileContentReceipt.Status
            var digest: String?
            if PersistentMemoryKind.isProjectMemoryRootPath(criterion.path) {
                status = .unavailable
            } else {
                do {
                    let snapshot = try policy.readFile(at: criterion.path, maximumBytes: maximumFileBytes)
                    try Task.checkCancellation()
                    if snapshot.isTruncated {
                        status = .tooLarge
                    } else if String(data: snapshot.data, encoding: .utf8) == nil {
                        status = .unavailable
                    } else {
                        status = snapshot.data.range(of: Data(criterion.expectedText.utf8)) == nil
                            ? .notMatched : .matched
                        digest = SHA256.hash(data: snapshot.data).map { String(format: "%02x", $0) }.joined()
                    }
                } catch let error as CancellationError {
                    throw error
                } catch {
                    try Task.checkCancellation()
                    status = .unavailable
                }
            }
            receipts.append(.init(
                runID: runID, criterion: criterion, revision: revision,
                checkedAt: now, status: status, contentSHA256: digest
            ))
        }
        try Task.checkCancellation()
        return receipts
    }
}

/// A baseline is frozen before a fresh run dispatches anything. Missing and
/// unreadable are different: an unreadable file cannot later be called newly
/// created. No observed bytes enter the model prompt or persistent snapshot.
struct AgentRequiredArtifactBaseline: Codable, Hashable, Sendable {
    enum Status: String, Codable, Hashable, Sendable { case missing, present, unavailable, tooLarge }
    let runID: UUID
    let path: String
    let status: Status
    let contentSHA256: String?
}

struct AgentRequiredArtifactReceipt: Codable, Hashable, Sendable {
    enum Status: String, Codable, Hashable, Sendable { case present, missing, unavailable, tooLarge }
    let runID: UUID
    let path: String
    let revision: AgentRuntime.WorkspaceRevision
    let checkedAt: Date
    let status: Status
    let contentSHA256: String?

    func isValid(in state: AgentRuntime.AgentState) -> Bool {
        guard runID == state.id, state.requiredArtifactPaths.contains(path),
              revision == state.workspaceRevision, status == .present,
              checkedAt.timeIntervalSinceReferenceDate.isFinite,
              let digest = contentSHA256, Self.isDigest(digest) else { return false }
        // Exact file-tool evidence remains usable when loading an older run
        // without a baseline. It still needs this fresh matching disk digest.
        let net = RunNetMutationSnapshot(receipts: state.mutationReceipts)
        let mutationPath: String?
        if path.hasPrefix("/") {
            if let root = state.workspaceRootBindingStorage?.path ?? state.workspaceRootPathStorage {
                let prefix = root.hasSuffix("/") ? root : root + "/"
                mutationPath = path.hasPrefix(prefix) && path.count > prefix.count
                    ? String(path.dropFirst(prefix.count)) : nil
            } else { mutationPath = nil }
        } else { mutationPath = path }
        if net.paths.contains(where: { $0.relativePath == mutationPath
            && $0.changedContents && $0.resultingDigest == digest }) { return true }
        guard let baseline = state.requiredArtifactBaselinesStorage?.first(where: {
            $0.runID == runID && $0.path == path
        }) else { return false }
        switch baseline.status {
        case .missing: return baseline.contentSHA256 == nil
        case .present:
            guard let before = baseline.contentSHA256, Self.isDigest(before) else { return false }
            return before != digest
        case .unavailable, .tooLarge: return false
        }
    }

    private static func isDigest(_ value: String) -> Bool {
        value.utf8.count == 64 && value.utf8.allSatisfy {
            (48...57).contains($0) || (97...102).contains($0)
        }
    }
}

enum AgentRequiredArtifactVerifier {
    static let maximumPaths = 16
    static let maximumFileBytes = AgentToolbox.maxWriteBytes

    static func captureBaseline(
        paths: [String], policy: WorkspacePathPolicy, runID: UUID
    ) throws -> [AgentRequiredArtifactBaseline] {
        guard paths.count <= maximumPaths else { throw AgentTaskContractError.tooManyRequiredFileContents }
        return try paths.map { path in
            let observation = try observe(path: path, policy: policy)
            let status: AgentRequiredArtifactBaseline.Status
            switch observation.status {
            case .present: status = .present
            case .missing: status = .missing
            case .unavailable: status = .unavailable
            case .tooLarge: status = .tooLarge
            }
            return .init(runID: runID, path: path, status: status, contentSHA256: observation.digest)
        }
    }

    static func capture(
        state: AgentRuntime.AgentState, policy: WorkspacePathPolicy, now: Date = .now
    ) throws -> [AgentRequiredArtifactReceipt] {
        guard state.requiredArtifactPaths.count <= maximumPaths else {
            throw AgentTaskContractError.tooManyRequiredFileContents
        }
        return try state.requiredArtifactPaths.map { path in
            let observation = try observe(path: path, policy: policy)
            return .init(runID: state.id, path: path, revision: state.workspaceRevision,
                checkedAt: now, status: observation.status, contentSHA256: observation.digest)
        }
    }

    private static func observe(path: String, policy: WorkspacePathPolicy) throws
        -> (status: AgentRequiredArtifactReceipt.Status, digest: String?) {
        try Task.checkCancellation()
        do {
            // Absolute labels inside the selected workspace have the same
            // protection as relative labels. Use the policy's exact root
            // mapping; do not resolve symlinks or broaden the accepted scope.
            let relativePath = try policy.relativeLabel(path)
            guard !PersistentMemoryKind.isProjectMemoryRootPath(relativePath) else {
                return (.unavailable, nil)
            }
            if relativePath.lowercased().hasSuffix(".app") {
                return try observeBundle(path: relativePath, policy: policy)
            }
            let snapshot = try policy.readFile(at: path, maximumBytes: maximumFileBytes)
            try Task.checkCancellation()
            guard !snapshot.isTruncated else { return (.tooLarge, nil) }
            return (.present, MutationReceipt.digest(snapshot.data))
        } catch let error as CancellationError {
            throw error
        } catch WorkspacePathPolicyError.pathDoesNotExist {
            return (.missing, nil)
        } catch {
            try Task.checkCancellation()
            return (.unavailable, nil)
        }
    }

    /// A literal .app names a runnable bundle, not a regular file or an
    /// arbitrary directory. Hash only bounded metadata and the streamed sealed
    /// executable; no file bytes become a saved receipt or model observation.
    private static func observeBundle(path: String, policy: WorkspacePathPolicy) throws
        -> (status: AgentRequiredArtifactReceipt.Status, digest: String?) {
        let directory = try policy.nodeIdentity(at: path)
        guard directory.mode & S_IFMT == S_IFDIR else { return (.unavailable, nil) }
        let plistPath = path + "/Contents/Info.plist"
        let plist = try policy.readFile(at: plistPath, maximumBytes: 512 * 1_024)
        guard !plist.isTruncated else { return (.tooLarge, nil) }
        guard let info = try? PropertyListSerialization.propertyList(from: plist.data, format: nil) as? [String: Any],
              let executable = info["CFBundleExecutable"] as? String,
              !executable.isEmpty, !executable.contains("/"), !executable.contains("\0"),
              executable != ".", executable != "..",
              executable.utf8.count <= WorkspacePathPolicy.maximumPathLabelBytes,
              (info["CFBundlePackageType"] as? String).map({ $0 == "APPL" }) ?? true
        else { return (.unavailable, nil) }
        let executablePath = path + "/Contents/MacOS/" + executable
        let header = try policy.readFile(at: executablePath, maximumBytes: 4 * 1_024)
        guard header.identity.size > 0 else { return (.unavailable, nil) }
        guard header.identity.size <= Int64(WorkspaceExecutableHashing.maximumBytes) else { return (.tooLarge, nil) }
        // Mach-O (including universal binaries) and interpreter scripts are
        // executable formats already accepted by the workspace launch path.
        let magic = Array(header.data.prefix(4))
        let machO: [[UInt8]] = [
            [0xfe, 0xed, 0xfa, 0xce], [0xce, 0xfa, 0xed, 0xfe],
            [0xfe, 0xed, 0xfa, 0xcf], [0xcf, 0xfa, 0xed, 0xfe],
            [0xca, 0xfe, 0xba, 0xbe], [0xbe, 0xba, 0xfe, 0xca],
            [0xca, 0xfe, 0xba, 0xbf], [0xbf, 0xba, 0xfe, 0xca],
        ]
        let interpreter = header.data.starts(with: Data("#!".utf8))
            && String(data: header.data.prefix(while: { $0 != 10 }), encoding: .utf8)?
                .dropFirst(2).trimmingCharacters(in: .whitespaces).hasPrefix("/") == true
        guard machO.contains(magic) || interpreter else { return (.unavailable, nil) }
        let seal = try policy.sealExecutable(at: executablePath)
        try Task.checkCancellation()
        guard seal.device == header.identity.device, seal.inode == header.identity.inode,
              seal.size == header.identity.size,
              seal.modificationSeconds == header.identity.modificationSeconds,
              seal.modificationNanoseconds == header.identity.modificationNanoseconds,
              seal.changeSeconds == header.identity.changeSeconds,
              seal.changeNanoseconds == header.identity.changeNanoseconds,
              try policy.fileIdentity(at: executablePath) == header.identity,
              try policy.fileIdentity(at: plistPath) == plist.identity,
              try policy.nodeIdentity(at: path) == directory
        else { return (.unavailable, nil) }
        let manifest = "LLMini-app-bundle-v1\0" + MutationReceipt.digest(plist.data)
            + "\0" + executable + "\0" + seal.sha256
        return (.present, MutationReceipt.digest(Data(manifest.utf8)))
    }
}
