import Foundation

enum PersistentMemoryKind: String, CaseIterable, Identifiable, Hashable, Sendable {
    case agentInstructions
    case userMemory
    case projectMemory

    var id: String { rawValue }

    /// Familiar editor labels for virtual documents that never touch disk.
    var fileName: String {
        switch self {
        case .agentInstructions: "agent.md"
        case .userMemory: "memory.md"
        case .projectMemory: "project_memory.md"
        }
    }

    var title: String {
        switch self {
        case .agentInstructions: "Agent instructions"
        case .userMemory: "Personal session memory"
        case .projectMemory: "Project session memory"
        }
    }

    var isProjectScoped: Bool { self == .projectMemory }

    static func isProjectMemoryRootPath(_ path: String) -> Bool {
        path.caseInsensitiveCompare(projectMemory.fileName) == .orderedSame
    }

    fileprivate var promptByteLimit: Int {
        switch self {
        case .agentInstructions: PersistentMemoryPolicy.maxAgentPromptBytes
        case .userMemory: PersistentMemoryPolicy.maxUserPromptBytes
        case .projectMemory: PersistentMemoryPolicy.maxProjectPromptBytes
        }
    }
}

enum PersistentMemoryPolicy {
    static let maxDocumentBytes = 64 * 1024
    static let maxAgentPromptBytes = 14 * 1024
    static let maxUserPromptBytes = 7 * 1024
    static let maxProjectPromptBytes = 7 * 1024
    static let maxCombinedPromptBytes = 32 * 1024
    static let maxStructuredFactBytes = 2_048
    static let maxCachedProjectPolicies = 64
    static let maxPendingProjectRebindsPerPath = 64
}

enum PersistentMemoryStoreError: LocalizedError, Equatable, Sendable {
    case projectRootRequired
    case invalidProjectRoot
    case projectPolicyCapacityReached(maximum: Int)
    case projectRebindCapacityReached
    case documentTooLarge(fileName: String, maximumBytes: Int)
    case nullCharacterNotAllowed(String)
    case documentChanged
    case invalidStructuredFact
    case structuredFactChanged

    var errorDescription: String? {
        switch self {
        case .projectRootRequired:
            "Choose a valid project folder to use project session memory."
        case .invalidProjectRoot:
            "The selected project folder is invalid."
        case .projectPolicyCapacityReached(let maximum):
            "Too many project folders are pinned in this app session (limit: \(maximum))."
        case .projectRebindCapacityReached:
            "Finish the pending folder selections before selecting this folder again."
        case .documentTooLarge(let fileName, let maximumBytes):
            "\(fileName) exceeds the \(maximumBytes)-byte session-memory limit."
        case .nullCharacterNotAllowed(let fileName):
            "\(fileName) contains a null character."
        case .documentChanged:
            "The session memory changed while it was being edited. Reload and try again."
        case .invalidStructuredFact:
            "The memory fact contains a reserved LLMmini marker."
        case .structuredFactChanged:
            "The memory changed while approval was pending; nothing was deleted."
        }
    }
}

struct PersistentMemoryDocument: Equatable, Sendable {
    let kind: PersistentMemoryKind
    let content: String
    let identity: RegularFileIdentity?
    let durabilityWarning: String?

    init(
        kind: PersistentMemoryKind,
        content: String,
        identity: RegularFileIdentity?,
        durabilityWarning: String? = nil
    ) {
        self.kind = kind
        self.content = content
        self.identity = identity
        self.durabilityWarning = durabilityWarning
    }

    var exists: Bool { identity != nil }
}

struct PersistentMemorySelection: Equatable, Sendable {
    let agentMode: Bool
    let agentInstructionsEnabled: Bool
    let userMemoryEnabled: Bool
    let projectMemoryEnabled: Bool
    let projectRootPath: String?
}

struct PersistentMemoryPromptSnapshot: Equatable, Sendable {
    let agentInstructionsBlock: String
    let memoryContextBlock: String
    let signature: String
    let containsPrivateContext: Bool
    let includedKinds: [PersistentMemoryKind]

    var promptBlock: String { agentInstructionsBlock + memoryContextBlock }
}

/// A provisional explicit-folder rebind. Its private revision prevents a late
/// failed picker from undoing a newer selection of the same path.
struct ProjectPolicyRebind: Sendable {
    fileprivate let path: String
    fileprivate let revision: UUID
}

/// Volatile session memory. The historical type name is retained to avoid a
/// broad UI/API migration, but this actor performs no file reads or writes.
actor PersistentMemoryStore {
    private struct Entry: Sendable {
        let content: String
        let identity: RegularFileIdentity
    }

    /// These nodes stay inside this actor. Retaining the previous provisional
    /// node lets overlapping pickers mark a failed ancestor without resurrecting
    /// it when a newer picker also fails. A successful commit drops its history.
    private final class ProjectPolicyEntry {
        enum Status { case provisional, committed, abandoned }
        let policy: WorkspacePathPolicy
        let revision: UUID
        var previous: ProjectPolicyEntry?
        var status: Status

        init(policy: WorkspacePathPolicy, revision: UUID = UUID(),
             previous: ProjectPolicyEntry? = nil, status: Status = .committed) {
            self.policy = policy
            self.revision = revision
            self.previous = previous
            self.status = status
        }
    }

#if DEBUG
    private let directorySyncErrorForTesting: Int32?
#endif
    private let maximumCachedProjectPolicies: Int
    private var projectPolicies: [String: ProjectPolicyEntry] = [:]
    private var entries: [String: Entry] = [:]
    private var revision: UInt64 = 0

    init(
        globalRootURL: URL? = nil,
        _beforeSaveCommitForTesting: (@Sendable () throws -> Void)? = nil,
        _directorySyncErrorForTesting: Int32? = nil,
        _maximumCachedProjectPoliciesForTesting: Int? = nil
    ) {
        _ = globalRootURL
        _ = _beforeSaveCommitForTesting
#if DEBUG
        directorySyncErrorForTesting = _directorySyncErrorForTesting
        maximumCachedProjectPolicies = max(1, _maximumCachedProjectPoliciesForTesting
            ?? PersistentMemoryPolicy.maxCachedProjectPolicies)
#else
        maximumCachedProjectPolicies = PersistentMemoryPolicy.maxCachedProjectPolicies
#endif
    }

    func loadDocument(
        _ kind: PersistentMemoryKind,
        projectRootPath: String? = nil
    ) throws -> PersistentMemoryDocument {
        try Task.checkCancellation()
        let key = try storageKey(for: kind, projectRootPath: projectRootPath)
        guard let entry = entries[key] else {
            return PersistentMemoryDocument(kind: kind, content: "", identity: nil)
        }
        return PersistentMemoryDocument(
            kind: kind,
            content: entry.content,
            identity: entry.identity
        )
    }

    @discardableResult
    func saveDocument(
        _ kind: PersistentMemoryKind,
        content: String,
        expectedIdentity: RegularFileIdentity?,
        projectRootPath: String? = nil
    ) throws -> PersistentMemoryDocument {
        try Task.checkCancellation()
        guard !content.contains("\0") else {
            throw PersistentMemoryStoreError.nullCharacterNotAllowed(kind.fileName)
        }
        guard content.utf8.count <= PersistentMemoryPolicy.maxDocumentBytes else {
            throw PersistentMemoryStoreError.documentTooLarge(
                fileName: kind.fileName,
                maximumBytes: PersistentMemoryPolicy.maxDocumentBytes
            )
        }

        let key = try storageKey(for: kind, projectRootPath: projectRootPath)
        switch (entries[key]?.identity, expectedIdentity) {
        case (nil, nil):
            break
        case let (current?, expected?)
            where current.matchesContents(of: expected):
            break
        default:
            throw PersistentMemoryStoreError.documentChanged
        }

        revision &+= 1
        let identity = syntheticIdentity(revision: revision, byteCount: content.utf8.count)
        entries[key] = Entry(content: content, identity: identity)
        return PersistentMemoryDocument(kind: kind, content: content, identity: identity)
    }

    func clearAll() {
        entries.removeAll(keepingCapacity: false)
        projectPolicies.removeAll(keepingCapacity: false)
        revision &+= 1
    }

    func rememberStructuredFact(
        _ fact: String,
        scope: StructuredMemoryToolScope,
        projectRootPath: String?
    ) throws -> UUID {
        try Task.checkCancellation()
        guard !fact.isEmpty,
              fact.utf8.count <= PersistentMemoryPolicy.maxStructuredFactBytes,
              !fact.contains("<!-- llmini-memory-")
        else { throw PersistentMemoryStoreError.invalidStructuredFact }

        let kind = memoryKind(for: scope)
        let document = try loadDocument(kind, projectRootPath: projectRootPath)
        let identifier = UUID()
        let prefix = document.content.trimmingCharacters(
            in: .whitespacesAndNewlines
        ).isEmpty
            ? "## LLMmini remembered facts\n\n"
            : (document.content.hasSuffix("\n") ? "\n" : "\n\n")
        _ = try saveDocument(
            kind,
            content: document.content
                + prefix
                + Self.structuredFactBlock(identifier: identifier, fact: fact),
            expectedIdentity: document.identity,
            projectRootPath: projectRootPath
        )
        return identifier
    }

    func structuredFact(
        _ identifier: UUID,
        scope: StructuredMemoryToolScope,
        projectRootPath: String?
    ) throws -> String? {
        let document = try loadDocument(
            memoryKind(for: scope),
            projectRootPath: projectRootPath
        )
        return Self.structuredFact(identifier: identifier, in: document.content)?.fact
    }

    func forgetStructuredFact(
        _ identifier: UUID,
        scope: StructuredMemoryToolScope,
        projectRootPath: String?,
        expectedFact: String
    ) throws {
        let kind = memoryKind(for: scope)
        let document = try loadDocument(kind, projectRootPath: projectRootPath)
        guard let match = Self.structuredFact(identifier: identifier, in: document.content),
              match.fact == expectedFact
        else { throw PersistentMemoryStoreError.structuredFactChanged }
        var updated = document.content
        updated.removeSubrange(match.range)
        while updated.contains("\n\n\n") {
            updated = updated.replacingOccurrences(of: "\n\n\n", with: "\n\n")
        }
        _ = try saveDocument(
            kind,
            content: updated,
            expectedIdentity: document.identity,
            projectRootPath: projectRootPath
        )
    }

    func promptSnapshot(
        selection: PersistentMemorySelection,
        projectPolicy: WorkspacePathPolicy? = nil
    ) throws -> PersistentMemoryPromptSnapshot {
        try Task.checkCancellation()
        if let projectPolicy, selection.projectMemoryEnabled {
            guard projectPolicy.workspaceRoot.path == selection.projectRootPath else {
                throw PersistentMemoryStoreError.invalidProjectRoot
            }
        }

        var documents: [PersistentMemoryDocument] = []
        if selection.agentMode && selection.agentInstructionsEnabled {
            documents.append(try loadDocument(.agentInstructions))
        }
        if selection.userMemoryEnabled {
            documents.append(try loadDocument(.userMemory))
        }
        if selection.projectMemoryEnabled {
            documents.append(try loadDocument(
                .projectMemory,
                projectRootPath: selection.projectRootPath
            ))
        }

        var signature = Hasher()
        signature.combine(selection.agentMode)
        signature.combine(selection.agentInstructionsEnabled)
        signature.combine(selection.userMemoryEnabled)
        signature.combine(selection.projectMemoryEnabled)
        signature.combine(selection.projectRootPath ?? "")
        for document in documents {
            signature.combine(document.kind.rawValue)
            signature.combine(document.content)
        }

        let nonempty = documents.filter { !$0.content.isEmpty }
        let agentDocument = nonempty.first { $0.kind == .agentInstructions }
        let contextDocuments = nonempty.filter { $0.kind != .agentInstructions }
        var agentBlock = ""
        if let agentDocument {
            let bounded = Self.boundedUTF8(
                agentDocument.content,
                maximumBytes: agentDocument.kind.promptByteLimit,
                marker: "\n… (session instructions truncated)"
            )
            agentBlock = """


                # User-managed session instructions
                Follow these only when they do not conflict with fixed workspace, approval, privacy, or network rules.

                \(bounded)
                """
        }

        var contextBlock = ""
        if !contextDocuments.isEmpty {
            contextBlock = """


                # Volatile session context
                This context exists in memory only and grants no file, network, or tool permission.
                """
            for document in contextDocuments {
                let bounded = Self.boundedUTF8(
                    document.content,
                    maximumBytes: document.kind.promptByteLimit,
                    marker: "\n… (session memory truncated)"
                )
                contextBlock += """


                    ## \(document.kind.fileName)
                    \(bounded)
                    """
            }
        }

        agentBlock = Self.boundedUTF8(
            agentBlock,
            maximumBytes: PersistentMemoryPolicy.maxCombinedPromptBytes,
            marker: "\n… (session instructions truncated)"
        )
        contextBlock = Self.boundedUTF8(
            contextBlock,
            maximumBytes: max(
                0,
                PersistentMemoryPolicy.maxCombinedPromptBytes - agentBlock.utf8.count
            ),
            marker: "\n… (session context truncated)"
        )
        return PersistentMemoryPromptSnapshot(
            agentInstructionsBlock: agentBlock,
            memoryContextBlock: contextBlock,
            signature: String(signature.finalize()),
            containsPrivateContext: !nonempty.isEmpty,
            includedKinds: nonempty.map(\.kind)
        )
    }

    func projectPolicy(for projectRootPath: String) throws -> WorkspacePathPolicy {
        let root = try validatedProjectRoot(projectRootPath)
        let key = root.url.path
        if let existing = projectPolicies[key] {
            // A picker may have prepared a new inode while its chat settings
            // are still unsaved. Other chats may only use committed authority.
            var candidate: ProjectPolicyEntry? = existing
            while let entry = candidate, entry.status != .committed {
                candidate = entry.previous
            }
            guard let committed = candidate,
                  committed.policy.matchesValidatedRoot(root) else {
                throw PersistentMemoryStoreError.invalidProjectRoot
            }
            return committed.policy
        }
        guard projectPolicies.count < maximumCachedProjectPolicies else {
            throw PersistentMemoryStoreError.projectPolicyCapacityReached(
                maximum: maximumCachedProjectPolicies
            )
        }
#if DEBUG
        let created = WorkspacePathPolicy(
            rootURL: root.url,
            _directorySyncErrorForTesting: directorySyncErrorForTesting
        )
#else
        let created = WorkspacePathPolicy(rootURL: root.url)
#endif
        projectPolicies[key] = ProjectPolicyEntry(policy: created, revision: UUID())
        return created
    }

    @discardableResult
    func rebindProjectPolicy(
        to selectedRoot: ValidatedWorkspaceRoot
    ) throws -> WorkspacePathPolicy {
        let rebind = try beginProjectPolicyRebind(to: selectedRoot)
        commitProjectPolicyRebind(rebind)
        // The actor has not suspended between insertion and lookup.
        return projectPolicies[rebind.path]!.policy
    }

    /// Start before the synchronous persistent project transaction. A caller
    /// that fails or is cancelled must restore this handle with rollback; a
    /// successful save must commit it even if the picker task is then cancelled.
    func beginProjectPolicyRebind(
        to selectedRoot: ValidatedWorkspaceRoot
    ) throws -> ProjectPolicyRebind {
        try Task.checkCancellation()
        let current = try WorkspaceRootValidator.validatedDirectory(selectedRoot.url)
        guard current == selectedRoot else {
            throw PersistentMemoryStoreError.invalidProjectRoot
        }
        if projectPolicies[current.url.path] == nil,
           projectPolicies.count >= maximumCachedProjectPolicies {
            throw PersistentMemoryStoreError.projectPolicyCapacityReached(
                maximum: maximumCachedProjectPolicies
            )
        }
        var ancestor = projectPolicies[current.url.path]
        var pendingCount = 0
        while let entry = ancestor {
            if entry.status != .committed { pendingCount += 1 }
            ancestor = entry.previous
        }
        guard pendingCount < PersistentMemoryPolicy.maxPendingProjectRebindsPerPath else {
            throw PersistentMemoryStoreError.projectRebindCapacityReached
        }
#if DEBUG
        let policy = WorkspacePathPolicy(
            rootURL: current.url,
            _directorySyncErrorForTesting: directorySyncErrorForTesting
        )
#else
        let policy = WorkspacePathPolicy(rootURL: current.url)
#endif
        let previous = projectPolicies[current.url.path]
        let revision = UUID()
        projectPolicies[current.url.path] = ProjectPolicyEntry(
            policy: policy, revision: revision, previous: previous, status: .provisional
        )
        return ProjectPolicyRebind(path: current.url.path, revision: revision)
    }

    func commitProjectPolicyRebind(_ rebind: ProjectPolicyRebind) {
        guard let entry = projectPolicyEntry(for: rebind), entry.status == .provisional else { return }
        entry.status = .committed
        entry.previous = nil
    }

    /// Compensation deliberately works from a cancelled task too. Reinstating
    /// a stale pinned inode makes ordinary reload fail closed again.
    func rollbackProjectPolicyRebind(_ rebind: ProjectPolicyRebind) {
        guard let entry = projectPolicyEntry(for: rebind), entry.status == .provisional else { return }
        entry.status = .abandoned
        while let latest = projectPolicies[rebind.path], latest.status == .abandoned {
            projectPolicies[rebind.path] = latest.previous
        }
    }

    private func projectPolicyEntry(for rebind: ProjectPolicyRebind) -> ProjectPolicyEntry? {
        var entry = projectPolicies[rebind.path]
        while let current = entry {
            if current.revision == rebind.revision { return current }
            entry = current.previous
        }
        return nil
    }

    private func storageKey(
        for kind: PersistentMemoryKind,
        projectRootPath: String?
    ) throws -> String {
        if kind.isProjectScoped {
            let root = try validatedProjectRoot(projectRootPath)
            return "project:\(root.url.path)"
        }
        return "global:\(kind.rawValue)"
    }

    private func validatedProjectRoot(
        _ path: String?
    ) throws -> ValidatedWorkspaceRoot {
        guard let path else { throw PersistentMemoryStoreError.projectRootRequired }
        guard path.hasPrefix("/"), !path.contains("\0") else {
            throw PersistentMemoryStoreError.invalidProjectRoot
        }
        do {
            return try WorkspaceRootValidator.validatedDirectory(
                URL(fileURLWithPath: path, isDirectory: true)
            )
        } catch {
            throw PersistentMemoryStoreError.invalidProjectRoot
        }
    }

    private func memoryKind(for scope: StructuredMemoryToolScope) -> PersistentMemoryKind {
        switch scope {
        case .personal: .userMemory
        case .workspace: .projectMemory
        }
    }

    private func syntheticIdentity(
        revision: UInt64,
        byteCount: Int
    ) -> RegularFileIdentity {
        RegularFileIdentity(
            device: 0,
            inode: revision,
            size: Int64(byteCount),
            modificationSeconds: Int64(clamping: revision),
            modificationNanoseconds: 0,
            changeSeconds: Int64(clamping: revision),
            changeNanoseconds: 0
        )
    }

    private static func structuredFactBlock(identifier: UUID, fact: String) -> String {
        let id = identifier.uuidString.lowercased()
        return "<!-- llmini-memory-begin:\(id) -->\n\(fact)\n<!-- llmini-memory-end:\(id) -->\n"
    }

    private static func structuredFact(
        identifier: UUID,
        in content: String
    ) -> (fact: String, range: Range<String.Index>)? {
        let id = identifier.uuidString.lowercased()
        let startMarker = "<!-- llmini-memory-begin:\(id) -->"
        let endMarker = "<!-- llmini-memory-end:\(id) -->"
        guard let start = content.range(of: startMarker),
              let end = content.range(of: endMarker, range: start.upperBound..<content.endIndex)
        else { return nil }
        var body = String(content[start.upperBound..<end.lowerBound])
        if body.hasPrefix("\n") { body.removeFirst() }
        if body.hasSuffix("\n") { body.removeLast() }
        var removalEnd = end.upperBound
        if removalEnd < content.endIndex, content[removalEnd] == "\n" {
            removalEnd = content.index(after: removalEnd)
        }
        return (body, start.lowerBound..<removalEnd)
    }

    private static func boundedUTF8(
        _ value: String,
        maximumBytes: Int,
        marker: String
    ) -> String {
        guard maximumBytes > 0 else { return "" }
        guard value.utf8.count > maximumBytes else { return value }
        let boundedMarker = prefixFittingUTF8(marker, maximumBytes: maximumBytes)
        return prefixFittingUTF8(
            value,
            maximumBytes: max(0, maximumBytes - boundedMarker.utf8.count)
        ) + boundedMarker
    }

    private static func prefixFittingUTF8(
        _ value: String,
        maximumBytes: Int
    ) -> String {
        guard maximumBytes > 0 else { return "" }
        var used = 0
        var end = value.startIndex
        while end < value.endIndex {
            let next = value.index(after: end)
            let bytes = value[end..<next].utf8.count
            guard used + bytes <= maximumBytes else { break }
            used += bytes
            end = next
        }
        return String(value[..<end])
    }
}
