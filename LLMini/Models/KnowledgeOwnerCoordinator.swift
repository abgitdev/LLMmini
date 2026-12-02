import Foundation

struct KnowledgeAccess: Equatable, Sendable {
    let ownerID: UUID, chat: ChatRuntimeIdentity
    let binding: KnowledgeBinding
    let generationID: UUID?
}
enum KnowledgePreview: Sendable { case pdf(Data, page: Int), text(String, locator: KnowledgeLocator) }

/// Models layer: exact registered ChatStore context decides Local/Temporary.
/// Store selection, generation pointer and receipts commit before publication.
@MainActor
final class KnowledgeOwnerCoordinator {
    let id = UUID()
    private let store: ChatStore
    private let local: KnowledgeIndexDatabase?
    private let temporary: KnowledgeIndexDatabase
    private let encoder: any KnowledgeEncoding
    private let invalidateSessions: @MainActor () -> Void
    private let observeSourceWork: @Sendable (String) throws -> Void
    private var closing = false
    private var sourceCache: (KnowledgeBinding, KnowledgeVerifiedSources)?
    private var sourceWorkers: [UUID: (ChatRuntimeIdentity, Task<VerifiedResult, Error>)] = [:]
    private struct VerifiedResult: Sendable { let sources: KnowledgeVerifiedSources; let bytes: [Data] }
    private struct SourceWaiter {
        let id: UUID, chat: ChatRuntimeIdentity
        let continuation: CheckedContinuation<Void, Error>
    }
    private var sourceLane: (id: UUID, chat: ChatRuntimeIdentity)?
    private var sourceWaiters: [SourceWaiter] = []
    private var sourceJoinWaiters: [CheckedContinuation<Void, Never>] = []
    private var cancelledSourceAdmissions: Set<UUID> = []
    var hasActiveSourceWork: Bool { sourceLane != nil || !sourceWaiters.isEmpty }
#if DEBUG
    var _queuedSourceVerificationCountForTesting: Int { sourceWaiters.count }
#endif
    private func cancelSourceAdmission(_ id: UUID) {
        if let index = sourceWaiters.firstIndex(where: { $0.id == id }) {
            sourceWaiters.remove(at: index).continuation.resume(throwing: CancellationError())
        } else if sourceLane?.id == id {
            cancelledSourceAdmissions.insert(id); sourceWorkers[id]?.1.cancel()
        }
    }
    private func acquireSourceLane(for chat: ChatRuntimeIdentity) async throws -> UUID {
        try Task.checkCancellation()
        let id = UUID()
        if sourceLane == nil { sourceLane = (id, chat); return id }
        do {
            try await withTaskCancellationHandler {
                try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
                    if Task.isCancelled { continuation.resume(throwing: CancellationError()) }
                    else { sourceWaiters.append(.init(id: id, chat: chat, continuation: continuation)) }
                }
            } onCancel: {
                Task { @MainActor [weak self] in self?.cancelSourceAdmission(id) }
            }
            try Task.checkCancellation()
            guard !cancelledSourceAdmissions.contains(id) else { throw CancellationError() }
            return id
        } catch {
            releaseSourceLane(id); throw error
        }
    }
    private func releaseSourceLane(_ id: UUID) {
        guard sourceLane?.id == id else { return }
        sourceLane = nil; cancelledSourceAdmissions.remove(id)
        if !sourceWaiters.isEmpty {
            let next = sourceWaiters.removeFirst()
            sourceLane = (next.id, next.chat); next.continuation.resume()
        }
        let joiners = sourceJoinWaiters; sourceJoinWaiters.removeAll()
        for continuation in joiners { continuation.resume() }
    }
    func requestSourceCancellation(ifChat identities: Set<ChatRuntimeIdentity>? = nil) {
        for waiter in sourceWaiters where identities == nil || identities!.contains(waiter.chat) {
            cancelSourceAdmission(waiter.id)
        }
        if let lane = sourceLane, identities == nil || identities!.contains(lane.chat) { cancelSourceAdmission(lane.id) }
    }
    func cancelSourceWorkAndJoin(ifChat identities: Set<ChatRuntimeIdentity>? = nil) async {
        requestSourceCancellation(ifChat: identities)
        // Join the whole operation, including cache publication/release, rather
        // than merely the detached read. Waiting receipt DTOs are cancelled too.
        while let lane = sourceLane, identities == nil || identities!.contains(lane.chat) {
            await withCheckedContinuation { sourceJoinWaiters.append($0) }
        }
    }
    private func invalidateSourceCache() {
        sourceCache = nil; requestSourceCancellation()
    }
    private func verifySources(_ hits: [KnowledgeHit], access: KnowledgeAccess) async throws -> VerifiedResult {
        try Task.checkCancellation(); try validate(access)
        // Preview and prepared input share one FIFO lane. Waiting callers own
        // only receipt DTOs; they cannot fail a run or multiply extraction RAM.
        let id = try await acquireSourceLane(for: access.chat)
        defer { releaseSourceLane(id) }
        try Task.checkCancellation(); try validate(access)
        guard !cancelledSourceAdmissions.contains(id) else { throw CancellationError() }
        let admitted = sourceCache.flatMap { $0.0 == access.binding ? $0.1 : nil }
            ?? KnowledgeVerifiedSources(binding: access.binding, observe: observeSourceWork)
        let worker = Task.detached(priority: .userInitiated) {
            var sources = admitted, bytes: [Data] = []
            sources.retainOnly(Set(hits.map { $0.document.id }))
            for hit in hits {
                try Task.checkCancellation()
                bytes.append(try sources.verify(document: hit.document, span: hit.span))
            }
            try sources.dispatchFence(for: hits)()
            return VerifiedResult(sources: sources, bytes: bytes)
        }
        sourceWorkers[id] = (access.chat, worker)
        defer { sourceWorkers.removeValue(forKey: id) }
        let result = try await withTaskCancellationHandler { try await worker.value } onCancel: { worker.cancel() }
        guard !worker.isCancelled else { throw CancellationError() }
        try Task.checkCancellation(); try validate(access)
        sourceCache = (access.binding, result.sources)
        return result
    }
    init(store: ChatStore, local: KnowledgeIndexDatabase?, temporary: KnowledgeIndexDatabase,
         encoder: any KnowledgeEncoding, invalidateSessions: @escaping @MainActor () -> Void,
         observeSourceWork: @escaping @Sendable (String) throws -> Void = { _ in }) throws {
        guard temporary.storage == .temporary, local == nil || local?.storage == .local else { throw KnowledgeError.storage }
        self.store = store; self.local = local; self.temporary = temporary
        self.encoder = encoder; self.invalidateSessions = invalidateSessions
        self.observeSourceWork = observeSourceWork
    }
    func state(for chat: ChatRuntimeIdentity) throws -> KnowledgeStoredState {
        try database(chat).read(chat.threadID)
    }
    /// URL/bookmark must come from the explicit Knowledge folder picker. This
    /// does not alter coding-project access or grant file mutation/tool authority.
    func selectFolder(_ selectedURL: URL, for chat: ChatRuntimeIdentity) throws -> KnowledgeBinding {
        let database = try database(chat)
        guard selectedURL.llminiBeginWorkspaceAccess() else { throw KnowledgeError.unavailable }
        defer { selectedURL.llminiEndWorkspaceAccess() }
        let bookmark = try selectedURL.bookmarkData(options: WorkspaceBookmarkPolicy.creationOptions,
            includingResourceValuesForKeys: nil, relativeTo: nil)
        guard !bookmark.isEmpty, bookmark.count <= 65_536 else { throw KnowledgeError.bounds }
        let root = KnowledgeRoot(selected: try WorkspaceRootValidator.validatedSelectedDirectory(selectedURL))
        _ = try root.policy()
        if let privateRoot = local?.ownedRoot {
            guard root.path != privateRoot.path, !privateRoot.path.hasPrefix(root.path + "/"),
                  !root.path.hasPrefix(privateRoot.path + "/") else { throw KnowledgeError.storage }
        }
        let binding = KnowledgeBinding(id: UUID(), revision: UUID(), threadID: chat.threadID,
            storage: database.storage, root: root, bookmark: bookmark)
        var state = try database.read(chat.threadID)
        state.binding = binding; state.generation = nil; state.receipts.removeAll()
        try database.save(state)
        invalidateSourceCache(); invalidateSessions(); return binding
    }
    func removeFolder(for chat: ChatRuntimeIdentity) throws {
        let database = try database(chat); var value = try database.read(chat.threadID)
        value.binding = nil; value.generation = nil; value.receipts.removeAll()
        try database.save(value); invalidateSourceCache(); invalidateSessions()
    }
    func deleteIndex(for chat: ChatRuntimeIdentity) throws {
        let database = try database(chat); var value = try database.read(chat.threadID)
        if let b = value.binding { value.binding = .init(id: b.id, revision: UUID(), threadID: b.threadID, storage: b.storage, root: b.root, bookmark: b.bookmark) }
        value.generation = nil; value.receipts.removeAll()
        try database.save(value); invalidateSourceCache(); invalidateSessions()
    }
    func access(for chat: ChatRuntimeIdentity) throws -> KnowledgeAccess {
        let state = try state(for: chat)
        guard let binding = state.binding else { throw KnowledgeError.unavailable }
        try binding.withSourcePolicy { _ in () }
        return .init(ownerID: id, chat: chat, binding: binding, generationID: state.generation?.id)
    }
    func validate(_ access: KnowledgeAccess) throws {
        guard access.ownerID == id, try self.access(for: access.chat) == access else { throw KnowledgeError.stale }
    }
    func refresh(_ access: KnowledgeAccess, package: KnowledgeEmbeddingPackage) async throws -> KnowledgeGeneration {
        try validate(access)
        guard case .generation(let generation) = try await encoder.execute(.build(access.binding), package: package) else { throw KnowledgeError.corrupt }
        return try commit(generation, access: access)
    }
    private func commit(_ generation: KnowledgeGeneration, access: KnowledgeAccess) throws -> KnowledgeGeneration {
        try Task.checkCancellation(); try validate(access)
        try KnowledgeIndexValidation.generation(generation, binding: access.binding)
        let database = try database(access.chat); var state = try database.read(access.chat.threadID)
        state.generation = generation; state.receipts.removeAll()
        try database.save(state)
        invalidateSourceCache(); invalidateSessions(); return generation
    }
    func retrieve(_ query: String, runID: UUID, access: KnowledgeAccess,
                  package: KnowledgeEmbeddingPackage) async throws -> KnowledgeRetrievalReceipt {
        guard !query.isEmpty, !query.contains("\0"), query.utf8.count <= KnowledgeLimits.maximumChunkBytes else { throw KnowledgeError.bounds }
        try validate(access)
        guard let generation = try state(for: access.chat).generation,
              generation.profile == package.profile.fingerprint, generation.packageSHA256 == package.fingerprint else { throw KnowledgeError.stale }
        guard case .vector(let vector) = try await encoder.execute(.query(query), package: package) else { throw KnowledgeError.corrupt }
        try Task.checkCancellation(); try validate(access)
        let ranked = try KnowledgeVectorPolicy.top(generation.chunks, query: vector)
        return try await commitRetrieval(query, runID: runID, access: access, generation: generation, ranked: ranked)
    }
    func refreshLexical(_ access: KnowledgeAccess, indexing: @MainActor (Int) -> Void = { _ in }) async throws -> KnowledgeGeneration {
        try validate(access)
        let scanTask = Task.detached(priority: .userInitiated) { try KnowledgeSourceReader(binding: access.binding).scan() }
        let scan = try await withTaskCancellationHandler { try await scanTask.value } onCancel: { scanTask.cancel() }
        try Task.checkCancellation(); try validate(access)
        indexing(scan.entries.filter { $0.kind == .file }.count)
        let task = Task.detached(priority: .userInitiated) { try KnowledgeLexicalRetrieval.build(access.binding, scan: scan) }
        let generation = try await withTaskCancellationHandler { try await task.value } onCancel: { task.cancel() }
        return try commit(generation, access: access)
    }
    func retrieveLexical(_ query: String, runID: UUID, access: KnowledgeAccess) async throws -> KnowledgeRetrievalReceipt {
        guard !query.isEmpty, !query.contains("\0"), query.utf8.count <= KnowledgeLimits.maximumChunkBytes else { throw KnowledgeError.bounds }
        try validate(access)
        guard let generation = try state(for: access.chat).generation, generation.retrievalBackend == .lexical else { throw KnowledgeError.stale }
        let task = Task.detached(priority: .userInitiated) { try KnowledgeLexicalRetrieval.top(generation.chunks, query: query) }
        var ranked = try await withTaskCancellationHandler { try await task.value } onCancel: { task.cancel() }
        try Task.checkCancellation(); try validate(access)
        // A request to read or summarize a document may share no words with it.
        // Keep BM25's exact-match behavior, but supply bounded opening passages
        // for that case instead of asking the model to answer without sources.
        if ranked.isEmpty { ranked = generation.chunks.prefix(6).map { ($0, 0) } }
        return try await commitRetrieval(query, runID: runID, access: access, generation: generation, ranked: ranked)
    }
    private func commitRetrieval(_ query: String, runID: UUID, access: KnowledgeAccess,
        generation: KnowledgeGeneration, ranked: [(KnowledgeChunk, Float)]) async throws -> KnowledgeRetrievalReceipt {
        let documents = Dictionary(uniqueKeysWithValues: generation.documents.map { ($0.id, $0) })
        var hits: [KnowledgeHit] = []
        for (chunk, score) in ranked {
            guard let document = documents[chunk.documentID] else { throw KnowledgeError.corrupt }
            let next = KnowledgeHit(citationID: "K\(hits.count + 1)", chunkID: chunk.id,
                document: document, span: chunk.span, score: score)
            // Omit whole passages to fit the block; never head/tail a citation JSON record.
            if try KnowledgeHash.encode(hits + [next]).count <= KnowledgeLimits.maximumRetrievalPayloadBytes { hits.append(next) }
        }
        _ = try await verifySources(hits, access: access)
        try validate(access)
        let receipt = KnowledgeRetrievalReceipt(id: UUID(), runID: runID, threadID: access.chat.threadID,
            bindingID: access.binding.id, bindingRevision: access.binding.revision, generationID: generation.id,
            querySHA256: KnowledgeHash.text(query), profile: generation.profile, packageSHA256: generation.packageSHA256,
            createdAt: Date(), hits: hits, backend: generation.backend)
        try KnowledgeIndexValidation.receipt(receipt)
        let database = try database(access.chat); var state = try database.read(access.chat.threadID)
        state.receipts = Array((state.receipts + [receipt]).suffix(32))
        try database.save(state) // Failure returns no context for inference.
        return receipt
    }
    /// Authority is checked before and after owned source work. Dispatch uses
    /// the exact identity fence returned from that hash/span-verified cache.
    private func validateReceiptAuthority(_ receipt: KnowledgeRetrievalReceipt, runID: UUID, access: KnowledgeAccess) throws {
        try Task.checkCancellation(); try validate(access)
        let state = try state(for: access.chat)
        guard receipt.runID == runID, receipt.threadID == access.chat.threadID,
              receipt.bindingID == access.binding.id, receipt.bindingRevision == access.binding.revision,
              receipt.generationID == access.generationID, state.receipts.contains(receipt) else { throw KnowledgeError.stale }
    }
    @discardableResult
    func validatePreparedReceipt(_ receipt: KnowledgeRetrievalReceipt, runID: UUID, access: KnowledgeAccess) async throws -> @Sendable () throws -> Void {
        try validateReceiptAuthority(receipt, runID: runID, access: access)
        let verified = try await verifySources(receipt.hits, access: access)
        try validateReceiptAuthority(receipt, runID: runID, access: access)
        return try verified.sources.dispatchFence(for: receipt.hits)
    }
    func preview(receiptID: UUID, citationID: String, for chat: ChatRuntimeIdentity) async throws -> KnowledgePreview {
        let access = try access(for: chat), state = try state(for: chat)
        guard let receipt = state.receipts.first(where: { $0.id == receiptID }),
              receipt.bindingID == access.binding.id, receipt.bindingRevision == access.binding.revision,
              let index = receipt.hits.firstIndex(where: { $0.citationID == citationID }) else { throw KnowledgeError.stale }
        let bytes = try await verifySources(receipt.hits, access: access).bytes
        try validateReceiptAuthority(receipt, runID: receipt.runID, access: access)
        let hit = receipt.hits[index]
        if case .pdfPage(let page) = hit.span.locator { return .pdf(bytes[index], page: page) }
        return .text(hit.span.text, locator: hit.span.locator)
    }
    /// App calls this only for an explicit native encoder picker result.
    /// Root/selection revisions fence an asynchronous package inspection.
    func commitEncoderSelection(_ selection: KnowledgeEncoderSelection, for chat: ChatRuntimeIdentity,
        expectedBindingRevision: UUID?, expectedGenerationID: UUID?, expectedEncoderID: UUID?) throws {
        let database = try database(chat); var state = try database.read(chat.threadID)
        guard state.binding?.revision == expectedBindingRevision,
              state.generation?.id == expectedGenerationID,
              state.encoderSelection?.id == expectedEncoderID else { throw KnowledgeError.stale }
        try selection.withPackageAccess { _ = try $0.root.policy() }
        state.encoderSelection = selection; state.selectedBackend = .e5; state.generation = nil; state.receipts.removeAll()
        if let b = state.binding {
            state.binding = .init(id: b.id, revision: UUID(), threadID: b.threadID,
                storage: b.storage, root: b.root, bookmark: b.bookmark)
        }
        try database.save(state); invalidateSourceCache(); invalidateSessions()
    }
    func selectLexical(for chat: ChatRuntimeIdentity) throws {
        let database = try database(chat); var state = try database.read(chat.threadID)
        state.selectedBackend = .lexical; state.generation = nil; state.receipts.removeAll()
        if let b = state.binding { state.binding = .init(id: b.id, revision: UUID(), threadID: b.threadID, storage: b.storage, root: b.root, bookmark: b.bookmark) }
        try database.save(state); invalidateSourceCache(); invalidateSessions()
    }
    /// Derived state belongs to the same registered owner. The App invokes this
    /// while it still owns the exact chat, before its explicit delete operation.
    func eraseForDeletedChat(_ chat: ChatRuntimeIdentity) throws {
        try database(chat, permitsAgentDeletion: true).delete(chat.threadID); invalidateSourceCache(); invalidateSessions()
    }
    func eraseAll() throws {
        guard !closing else { throw KnowledgeError.unavailable }
        invalidateSourceCache()
        try temporary.eraseAll(); try local?.eraseAll(); invalidateSessions()
    }
    func narrowReceipt(_ receipt: KnowledgeRetrievalReceipt, hitCount: Int,
        runID: UUID, access: KnowledgeAccess) async throws -> KnowledgeRetrievalReceipt {
        guard hitCount >= 0, hitCount < receipt.hits.count else { throw KnowledgeError.bounds }
        try await validatePreparedReceipt(receipt, runID: runID, access: access)
        let narrowed = KnowledgeRetrievalReceipt(id: UUID(), runID: receipt.runID, threadID: receipt.threadID,
            bindingID: receipt.bindingID, bindingRevision: receipt.bindingRevision, generationID: receipt.generationID,
            querySHA256: receipt.querySHA256, profile: receipt.profile, packageSHA256: receipt.packageSHA256,
            createdAt: Date(), hits: Array(receipt.hits.prefix(hitCount)), backend: receipt.backend)
        try KnowledgeIndexValidation.receipt(narrowed)
        let database = try database(access.chat); var state = try database.read(access.chat.threadID)
        state.receipts.removeAll { $0.id == receipt.id }
        state.receipts.append(narrowed)
        try database.save(state)
        return narrowed
    }
    func preview(reference: KnowledgeCitationReference, citationID: String,
                 for chat: ChatRuntimeIdentity) async throws -> KnowledgePreview {
        try reference.validate()
        let state = try state(for: chat)
        guard let receipt = state.receipts.first(where: { $0.id == reference.receiptID }),
              try KnowledgeCitationReference(receipt: receipt) == reference else { throw KnowledgeError.stale }
        let result = try await preview(receiptID: receipt.id, citationID: citationID, for: chat)
        let current = try self.state(for: chat)
        guard let retained = current.receipts.first(where: { $0.id == reference.receiptID }),
              try KnowledgeCitationReference(receipt: retained) == reference else { throw KnowledgeError.stale }
        return result
    }
    func shutdown() async throws {
        closing = true
        await cancelSourceWorkAndJoin(); sourceCache = nil
        await encoder.cancelAndJoin()
        try temporary.closeAfterJoin(); try local?.closeAfterJoin()
    }
    private func database(_ chat: ChatRuntimeIdentity, permitsAgentDeletion: Bool = false) throws -> KnowledgeIndexDatabase {
        guard !closing else { throw KnowledgeError.unavailable }
        let descriptor = try store.persistence.runtimeDescriptor(for: chat)
        guard descriptor.identity == chat, permitsAgentDeletion || !descriptor.agentMode else { throw KnowledgeError.unsupported }
        switch try store.knowledgeStorage(for: chat) {
        case .temporary: return temporary
        case .local: guard let local else { throw KnowledgeError.storage }; return local
        }
    }
}
