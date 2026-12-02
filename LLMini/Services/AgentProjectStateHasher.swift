import CryptoKit
import Foundation

/// `state_hash` of the harness spec (5.1): one digest of the project's files, so a
/// repeated call can be told from a repeat after a change. Contents, not times:
/// a write that leaves a file byte-for-byte as it was does not change the state.
///
/// Cheap enough to run after every call: a file whose device, inode, size and
/// modification time are unchanged keeps the digest it had, so only changed files
/// are read. Build output, caches, the app's own folders and logs are not state
/// (`AgentHarnessConfiguration.ProjectState`). A project that cannot be enumerated
/// within the bounds has no state hash, and no detector that needs one fires.
///
/// `buildDigest` is the same digest without the files no build or test reads
/// (`BuildNeutralFiles`: a README, `.gitignore`): it tells the plan gate whether
/// the last passing check still describes the project.
final class AgentProjectStateHasher: @unchecked Sendable {
    struct State: Equatable, Sendable {
        let digest: String
        let buildDigest: String
        let files: Int
        /// Files read again for this observation (the rest came from the cache).
        let hashedFiles: Int
    }

    private let configuration: AgentHarnessConfiguration.ProjectState
    private let lock = NSLock()
    private var cache: [String: (identity: RegularFileIdentity, digest: String)] = [:]
    /// A project over the bounds is not walked again on every call.
    private var overBoundsUntilObservation = 0
    private var observations = 0

    init(configuration: AgentHarnessConfiguration.ProjectState = AgentHarnessConfiguration.default.projectState) {
        self.configuration = configuration
    }

    func observe(policy: WorkspacePathPolicy) -> State? {
        lock.withLock { observeLocked(policy: policy) }
    }

    private func observeLocked(policy: WorkspacePathPolicy) -> State? {
        observations += 1
        guard observations >= overBoundsUntilObservation else { return nil }
        guard let enumeration = try? policy.enumerateRecursively(
            maximumEntries: min(configuration.maximumFiles, 100_000), maximumDepth: 64, skipHidden: false,
            skipUnreadableDirectories: true, excludedDirectoryNames: configuration.excludedDirectoryNames),
            !enumeration.entriesTruncated, !enumeration.depthLimited else {
            overBoundsUntilObservation = observations + 20
            return nil
        }
        var hasher = SHA256(), buildHasher = SHA256()
        func absorb(_ path: String, _ digest: String) {
            let record = Data("\(path.utf8.count):".utf8) + Data(path.utf8) + Data(digest.utf8)
            hasher.update(data: record)
            if !configuration.buildNeutralFiles.contains(path) { buildHasher.update(data: record) }
        }
        var files = 0, hashed = 0, hashedBytes = 0
        var seen: Set<String> = []
        // A file changed within the last two seconds may change again within the
        // file system's time resolution: it is read, not trusted from the cache.
        let racy = Int64(Date().timeIntervalSince1970) - 2
        for entry in enumeration.entries.sorted(by: { $0.relativePath < $1.relativePath }) {
            guard entry.kind == .file,
                  !configuration.excludedFileSuffixes.contains(where: { entry.relativePath.hasSuffix($0) }),
                  !entry.relativePath.split(separator: "/").contains(where: { $0.hasSuffix(".xcresult") }) else { continue }
            guard let identity = try? policy.fileIdentity(at: entry.relativePath) else { continue }
            let digest: String
            if let cached = cache[entry.relativePath], cached.identity.matchesContents(of: identity),
               identity.modificationSeconds < racy {
                digest = cached.digest
            } else if identity.size > Int64(configuration.maximumHashedFileBytes) {
                digest = "size:\(identity.size):\(identity.modificationSeconds).\(identity.modificationNanoseconds)"
                cache[entry.relativePath] = (identity, digest)
            } else {
                // A bounded amount of reading per observation; beyond it, size and time stand in.
                guard hashedBytes + Int(identity.size) <= configuration.maximumHashedBytesPerObservation,
                      let snapshot = try? policy.readFile(at: entry.relativePath, maximumBytes: Int(identity.size) + 1),
                      !snapshot.isTruncated else {
                    digest = "size:\(identity.size):\(identity.modificationSeconds).\(identity.modificationNanoseconds)"
                    seen.insert(entry.relativePath)
                    files += 1
                    absorb(entry.relativePath, digest)
                    continue
                }
                digest = SHA256.hash(data: snapshot.data).map { String(format: "%02x", $0) }.joined()
                cache[entry.relativePath] = (snapshot.identity, digest)
                hashed += 1
                hashedBytes += snapshot.data.count
            }
            seen.insert(entry.relativePath)
            files += 1
            absorb(entry.relativePath, digest)
        }
        for link in enumeration.symbolicLinks.sorted(by: { $0.relativePath < $1.relativePath }) {
            // A link may lead a build anywhere: it counts for both digests.
            let record = Data("link:\(link.relativePath)\u{0}".utf8) + link.target
            hasher.update(data: record)
            buildHasher.update(data: record)
        }
        if cache.count > seen.count { cache = cache.filter { seen.contains($0.key) } }
        let digest = hasher.finalize().map { String(format: "%02x", $0) }.joined()
        let buildDigest = buildHasher.finalize().map { String(format: "%02x", $0) }.joined()
        return State(digest: String(digest.prefix(40)), buildDigest: String(buildDigest.prefix(40)),
                     files: files, hashedFiles: hashed)
    }
}
