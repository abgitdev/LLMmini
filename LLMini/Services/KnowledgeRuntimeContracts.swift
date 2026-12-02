import Foundation

/// Bounded derived-state retention, independently of the transient encoder.
/// The shared owner reserves the conservative retained/staging allowance even
/// outside retrieval mode, because Temporary indices remain until removal.
enum KnowledgeStorageQuota {
    static let maximumChats = 32
    static let maximumStateBytes = 32 * 1_048_576
    static let maximumTemporaryBytes = 64 * 1_048_576
    static let maximumLocalBytes = 128 * 1_048_576
    static let retainedAndStagingAllowanceBytes: UInt64 = 512 * 1_048_576
    static func maximumBytes(_ storage: KnowledgeStorage) -> Int {
        storage == .temporary ? maximumTemporaryBytes : maximumLocalBytes
    }
    static func projectedBytes(storage: KnowledgeStorage, currentBytes: Int, currentChats: Int,
        previousSize: Int?, incomingSize: Int) throws -> Int {
        guard currentBytes >= 0, currentBytes <= maximumBytes(storage),
              (0...maximumChats).contains(currentChats), incomingSize > 0,
              incomingSize <= maximumStateBytes,
              previousSize != nil || currentChats < maximumChats,
              (previousSize ?? 0) >= 0, (previousSize ?? 0) <= currentBytes else { throw KnowledgeError.bounds }
        let next = currentBytes - (previousSize ?? 0) + incomingSize
        guard next <= maximumBytes(storage) else { throw KnowledgeError.bounds }
        return next
    }
}

struct KnowledgeEncoderSelection: Codable, Equatable, Sendable {
    let id: UUID
    let package: KnowledgeEmbeddingPackage
    let bookmark: Data
    func withPackageAccess<T>(_ body: (KnowledgeEmbeddingPackage) throws -> T) throws -> T {
        guard !bookmark.isEmpty, bookmark.count <= 65_536 else { throw KnowledgeError.stale }
        var stale = false
        let url = try URL(resolvingBookmarkData: bookmark,
            options: WorkspaceBookmarkPolicy.resolutionOptions.union([.withoutMounting]),
            relativeTo: nil, bookmarkDataIsStale: &stale)
        guard !stale, WorkspaceRootValidator.normalizedURL(url).path == package.root.path,
              url.llminiBeginWorkspaceAccess() else { throw KnowledgeError.stale }
        defer { url.llminiEndWorkspaceAccess() }
        return try body(package)
    }
    @MainActor
    func withPackageAccess<T: Sendable>(_ body: @MainActor (KnowledgeEmbeddingPackage) async throws -> T) async throws -> T {
        guard !bookmark.isEmpty, bookmark.count <= 65_536 else { throw KnowledgeError.stale }
        var stale = false
        let url = try URL(resolvingBookmarkData: bookmark,
            options: WorkspaceBookmarkPolicy.resolutionOptions.union([.withoutMounting]),
            relativeTo: nil, bookmarkDataIsStale: &stale)
        guard !stale, WorkspaceRootValidator.normalizedURL(url).path == package.root.path,
              url.llminiBeginWorkspaceAccess() else { throw KnowledgeError.stale }
        defer { url.llminiEndWorkspaceAccess() }
        return try await body(package)
    }
}

/// Persisted on the assistant message: labels and hashes only, never hidden
/// extracted text. Preview still requires the current retained receipt/source.
struct KnowledgeCitationReference: Codable, Equatable, Sendable {
    struct Label: Codable, Equatable, Sendable {
        let citationID: String
        let relativePath: String
        let locator: KnowledgeLocator
        let sourceSHA256: String
    }
    let receiptID: UUID
    let receiptDigest: String
    let runID: UUID
    let labels: [Label]
    init(receipt: KnowledgeRetrievalReceipt) throws {
        receiptID = receipt.id; receiptDigest = try receipt.digest; runID = receipt.runID
        labels = receipt.hits.map { .init(citationID: $0.citationID, relativePath: $0.document.path,
            locator: $0.span.locator, sourceSHA256: $0.document.sha256) }
        try validate()
    }
    func validate() throws {
        guard KnowledgeHash.isDigest(receiptDigest), labels.count <= 6,
              Set(labels.map(\.citationID)).count == labels.count,
              labels.allSatisfy({ label in
                  (1...6).contains(Int(label.citationID.dropFirst()) ?? 0)
                    && label.citationID == "K\(Int(label.citationID.dropFirst()) ?? 0)"
                    && KnowledgeHash.isDigest(label.sourceSHA256)
                    && label.locator.ordinal > 0
                    && !label.relativePath.isEmpty && label.relativePath.utf8.count <= 4_096
                    && !label.relativePath.hasPrefix("/") && !label.relativePath.contains("\0")
                    && label.relativePath.split(separator: "/", omittingEmptySubsequences: false).allSatisfy({
                        !$0.isEmpty && $0 != "." && $0 != ".."
                    })
              }) else { throw KnowledgeError.corrupt }
    }
    static func decode(_ data: Data?) throws -> Self? {
        guard let data else { return nil }
        guard !data.isEmpty, data.count <= 32_768 else { throw KnowledgeError.bounds }
        let value = try JSONDecoder().decode(Self.self, from: data)
        try value.validate(); return value
    }
}

struct KnowledgePreparedPass: Sendable {
    let receipt: KnowledgeRetrievalReceipt
    let validatePreparedInput: @Sendable () async throws -> Void
    let validateSourceImmediatelyBeforeDispatch: @Sendable () throws -> Void
    /// Reduces whole ranked passages, retains their exact source authority and
    /// returns a new committed receipt. A caller never edits receipt text.
    let reducingToHitCount: @Sendable (Int) async throws -> KnowledgePreparedPass
}

@MainActor
struct ChatControllerKnowledge {
    let prepare: (ChatRuntimeIdentity, RunSupervisor.RunID, String, Bool) async throws -> KnowledgePreparedPass?
}

// Errors are surfaced at the failed operation, without publishing uncommitted UI state.
extension KnowledgeError: LocalizedError {
    var errorDescription: String? {
        switch self {
        case .bounds: "Knowledge reached its file, context or storage limit. Use a smaller folder or remove an old index."
        case .unsupported: String(localized: "This document source is not supported. Use readable text, PDF or DOCX.")
        case .stale: "Knowledge or its source changed. Refresh the index and try again."
        case .corrupt: "The derived index could not be verified. Delete this index and build it again."
        case .unavailable: String(localized: "Choose a source folder or attach a document before asking in Documents.")
        case .cancelled: "Knowledge preparation was cancelled."
        case .storage: "Knowledge could not be saved. The previous committed index remains available."
        case .busy: "Wait for the current model or Knowledge operation to finish."
        }
    }
}
