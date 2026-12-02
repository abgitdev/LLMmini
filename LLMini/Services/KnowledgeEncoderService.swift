import Foundation
import MLX
import MLXEmbedders
import MLXLMCommon

#if DEBUG
/// Passive bounded snapshots of inputs and evaluated Swift vectors. No input,
/// output, wait, cancellation or error callback is accepted from this observer.
struct KnowledgeNativeBatchObservation: Codable, Sendable {
    enum Phase: String, Codable, Sendable { case prepared, evaluated }
    let phase: Phase, operationID: UUID, packageFingerprint: String
    let uptime: Double, query: Bool
    let prefixedTexts: [String], tokenRows: [[Int]]
    let width: Int, paddedIDs: [Int32], mask: [Float], positions: [Int32]
    let vectors: [[Float]]?
}
#endif

protocol KnowledgeEncoding: Actor {
    func execute(_ request: KnowledgeEncoderService.Request, package: KnowledgeEmbeddingPackage) async throws -> KnowledgeEncoderService.Output
    func cancelAndJoin() async
}

actor KnowledgeEncoderService: KnowledgeEncoding {
    enum Request: Sendable { case build(KnowledgeBinding), query(String) }
    enum Output: Sendable { case generation(KnowledgeGeneration), vector([Float]) }
    private let admission: any KnowledgeEncoderAdmission
    private var active: (UUID, Task<Output, Error>)?
    init(admission: any KnowledgeEncoderAdmission) { self.admission = admission }
#if DEBUG
    private var nativeBatchObserver: (@Sendable (KnowledgeNativeBatchObservation) -> Void)?
    func _installNativeBatchObserverForTesting(
        _ observer: @escaping @Sendable (KnowledgeNativeBatchObservation) -> Void
    ) throws {
        let env = ProcessInfo.processInfo.environment
        guard active == nil, nativeBatchObserver == nil,
              env["LLMINI_PHYSICAL_KNOWLEDGE_ENCODER"] == "1",
              env["LLMINI_TEST_HOST"] == "1", env["LLMINI_MATRIX_EXCLUSIVE_HOST"] == "1" else {
            throw KnowledgeError.unavailable
        }
        nativeBatchObserver = observer
    }
#endif
    // Release has no observer storage, DTO or callbacks. An empty private value
    // preserves one implementation of the native path across configurations.
    private struct NativeDiagnostics: Sendable {
#if DEBUG
        let operationID: UUID, packageFingerprint: String
        let observer: (@Sendable (KnowledgeNativeBatchObservation) -> Void)?
        func emit(_ phase: KnowledgeNativeBatchObservation.Phase, texts: [String], query: Bool,
                  rows: [[Int]], batch: KnowledgeTokenBatch, vectors: [[Float]]? = nil) {
            guard let observer else { return }
            // Existing real batch guards bound rows<=8, tokens<=512 and text
            // bytes before this point; vectors emit only after validation/eval.
            observer(.init(phase: phase, operationID: operationID, packageFingerprint: packageFingerprint,
                uptime: ProcessInfo.processInfo.systemUptime, query: query,
                prefixedTexts: texts.map { (query ? "query: " : "passage: ") + $0 }, tokenRows: rows,
                width: batch.width, paddedIDs: batch.ids, mask: batch.mask, positions: batch.positions,
                vectors: vectors))
        }
#endif
    }
    func execute(_ request: Request, package: KnowledgeEmbeddingPackage) async throws -> Output {
        guard active == nil else { throw KnowledgeError.busy }
        let id = UUID(), admission = self.admission
#if DEBUG
        let diagnostics = NativeDiagnostics(operationID: id, packageFingerprint: package.fingerprint, observer: nativeBatchObserver)
#else
        let diagnostics = NativeDiagnostics()
#endif
        let task = Task.detached(priority: .userInitiated) {
            try Task.checkCancellation(); try package.revalidate()
            let purpose: KnowledgeEncoderPurpose = if case .build = request { .indexBuild } else { .query }
            let lease = try await admission.reserve(package: package, budget: .init(), purpose: purpose)
            let outcome: Result<Output, Error>
            do {
                // Only evaluated Swift DTOs leave this scope. All container,
                // native loader and perform locals have ended before release.
                outcome = .success(try await Self.nativeWork(request, package: package, admission: admission, lease: lease, diagnostics: diagnostics))
            } catch { outcome = .failure(error) }
            // Exactly once, even when release itself fails. Owner must retain a
            // failed release for its explicit join/recovery path.
            try await admission.releaseAfterNativeJoin(lease)
            return try outcome.get()
        }
        active = (id, task)
        defer { if active?.0 == id { active = nil } }
        return try await withTaskCancellationHandler { try await task.value } onCancel: { task.cancel() }
    }
    func cancelAndJoin() async {
        guard let (_, task) = active else { return }
        task.cancel(); _ = await task.result
    }
    private static func nativeWork(_ request: Request, package: KnowledgeEmbeddingPackage,
                                  admission: any KnowledgeEncoderAdmission, lease: KnowledgeEncoderReservation, diagnostics: NativeDiagnostics) async throws -> Output {
        try Task.checkCancellation(); try await admission.beginNativeLoad(lease)
        try Task.checkCancellation(); try package.revalidate()
        let loaded = try await EmbedderModelFactory.shared.load(
            from: URL(fileURLWithPath: package.root.path), using: LocalTokenizerLoader())
        try Task.checkCancellation(); try package.revalidate()
        let container = EmbedderModelContainer(context:
            try contextWithValidatedPooling(loaded, profile: package.profile))
        let measured = await container.perform { context in
            context.model.parameters().flattened().reduce(UInt64.zero) { $0 + UInt64($1.1.nbytes) }
        }
        try await admission.completeLoadAfterJoin(lease, measuredWeightBytes: measured)
        switch request {
        case .query(let text):
            let vector = try await batch([text], query: true, container: container, profile: package.profile, admission: admission, lease: lease, diagnostics: diagnostics)
            try Task.checkCancellation(); try package.revalidate()
            return .vector(vector[0])
        case .build(let binding):
            let reader = KnowledgeSourceReader(binding: binding), scan = try reader.scan(), generationID = UUID()
            let entries = scan.entries.filter { $0.kind == .file }
            var documents: [KnowledgeDocument] = [], chunks: [KnowledgeChunk] = [], skipped: [KnowledgeSkipped] = []
            var sourceBytes: Int64 = 0, textBytes = 0, pdfPages = 0
            for entry in entries {
                try Task.checkCancellation()
                guard let count = entry.byteCount, count > 0 else {
                    skipped.append(.init(path: entry.relativePath, reason: "empty-file")); continue
                }
                guard let format = try? KnowledgeSourceReader.format(entry.relativePath) else {
                    skipped.append(.init(path: entry.relativePath, reason: "unsupported-format")); continue
                }
                guard count <= (format == .text ? KnowledgeLimits.maximumTextBytes : KnowledgeLimits.maximumDocumentBytes) else {
                    skipped.append(.init(path: entry.relativePath, reason: "file-too-large")); continue
                }
                guard count <= Int64(KnowledgeLimits.maximumSourceBytes) - sourceBytes else {
                    skipped.append(.init(path: entry.relativePath, reason: "index-limit")); continue
                }
                let document: KnowledgeDocument, regions: [KnowledgeRegion]
                do { (document, regions) = try reader.read(entry.relativePath) }
                catch is CancellationError { throw CancellationError() }
                catch KnowledgeError.stale { throw KnowledgeError.stale }
                catch {
                    if case WorkspacePathPolicyError.workspaceIdentityChanged = error { throw KnowledgeError.stale }
                    skipped.append(.init(path: entry.relativePath, reason: KnowledgeLexicalRetrieval.skipReason(error))); continue
                }
                let pages = document.format == .pdf ? document.regionCount : 0
                let size = regions.reduce(0) { $0 + $1.text.utf8.count }
                guard pages <= KnowledgeLimits.maximumTotalPDFPages - pdfPages, size <= KnowledgeLimits.maximumExtractedBytes - textBytes else {
                    skipped.append(.init(path: entry.relativePath, reason: "index-limit")); continue
                }
                var spans: [KnowledgeSpan] = []
                for region in regions {
                    spans += try await container.perform { context in
                        try KnowledgeChunker.split(region) { context.tokenizer.encode(text: "passage: " + $0, addSpecialTokens: true).count }
                    }
                    if spans.count + chunks.count > KnowledgeLimits.maximumChunks { break }
                }
                guard spans.count + chunks.count <= KnowledgeLimits.maximumChunks else {
                    skipped.append(.init(path: entry.relativePath, reason: "index-limit")); continue
                }
                if spans.isEmpty { skipped.append(.init(path: document.path, reason: "no-readable-text")); continue }
                sourceBytes += count; pdfPages += pages; textBytes += size
                for start in stride(from: 0, to: spans.count, by: KnowledgeLimits.maximumBatch) {
                    let group = Array(spans[start..<min(spans.count, start + KnowledgeLimits.maximumBatch)])
                    let vectors = try await batch(group.map(\.text), query: false, container: container,
                        profile: package.profile, admission: admission, lease: lease, diagnostics: diagnostics)
                    for (span, vector) in zip(group, vectors) {
                        let id = KnowledgeHash.text(generationID.uuidString + document.id + KnowledgeHash.data(try KnowledgeHash.encode(span)))
                        chunks.append(.init(id: id, documentID: document.id, span: span, vector: vector))
                    }
                }
                _ = try reader.verify(document)
                documents.append(document)
            }
            for path in scan.unreadableDirectories where skipped.count < KnowledgeLimits.maximumEntries {
                skipped.append(.init(path: path, reason: "access-denied"))
            }
            try Task.checkCancellation()
            // Revalidate all sources before publication, including files read
            // before other documents' asynchronous native embedding passes.
            for document in documents { _ = try reader.verify(document) }
            try package.revalidate()
            return .generation(.init(id: generationID, bindingRevision: binding.revision,
                profile: package.profile.fingerprint, packageSHA256: package.fingerprint, createdAt: Date(),
                documents: documents, chunks: chunks, skipped: skipped,
                extractorVersion: KnowledgeDocumentExtractor.version, chunkerVersion: KnowledgeChunker.version,
                scanIncomplete: scan.isTruncated || scan.containsUnsupportedEntries ? true : nil))
        }
    }
    /// The package profile has already validated the original pooling bytes.
    /// Pinned MLXEmbedders treats a legacy missing last-token flag as a decode
    /// failure, so explicitly supply that validated mean pooling. No model,
    /// tokenizer, source bytes or native lifetime are replaced here.
    static func contextWithValidatedPooling(_ loaded: consuming EmbedderModelContext,
                                            profile: KnowledgeEmbeddingProfile) throws -> EmbedderModelContext {
        guard loaded.model.vocabularySize == profile.vocabularySize,
              loaded.model.maxPositionEmbeddings == profile.positionCount else { throw KnowledgeError.unsupported }
        return .init(configuration: loaded.configuration, model: loaded.model,
                     tokenizer: loaded.tokenizer, pooling: Pooling(strategy: .mean, dimension: 384))
    }

    private static func batch(_ texts: [String], query: Bool, container: EmbedderModelContainer,
                              profile: KnowledgeEmbeddingProfile, admission: any KnowledgeEncoderAdmission,
                              lease: KnowledgeEncoderReservation, diagnostics: NativeDiagnostics) async throws -> [[Float]] {
        guard (1...KnowledgeLimits.maximumBatch).contains(texts.count), texts.allSatisfy({ !$0.isEmpty && !$0.contains("\0") && $0.utf8.count <= KnowledgeLimits.maximumChunkBytes }) else { throw KnowledgeError.bounds }
        try Task.checkCancellation(); try await admission.beginQuery(lease)
        let outcome: Result<[[Float]], Error>
        do { outcome = .success(try await numericalBatch(texts, query: query, container: container, profile: profile, diagnostics: diagnostics)) }
        catch { outcome = .failure(error) }
        try await admission.finishQueryAfterJoin(lease)
        return try outcome.get()
    }
    private static func numericalBatch(_ texts: [String], query: Bool, container: EmbedderModelContainer,
                                       profile: KnowledgeEmbeddingProfile, diagnostics: NativeDiagnostics) async throws -> [[Float]] {
        try await container.perform { context in
            try Task.checkCancellation()
            guard case .mean = context.pooling.strategy, context.pooling.dimension == 384,
                  context.model.vocabularySize == profile.vocabularySize,
                  context.model.maxPositionEmbeddings == profile.positionCount else { throw KnowledgeError.unsupported }
            let rows = texts.map { context.tokenizer.encode(text: (query ? "query: " : "passage: ") + $0, addSpecialTokens: true) }
            let batch = try KnowledgeTokenBatch(rows: rows, profile: profile)
#if DEBUG
            diagnostics.emit(.prepared, texts: texts, query: query, rows: rows, batch: batch)
#endif
            let input = MLXArray(batch.ids).reshaped(rows.count, batch.width)
            let mask = MLXArray(batch.mask).reshaped(rows.count, batch.width)
            let positionIDs = MLXArray(batch.positions).reshaped(rows.count, batch.width)
            let output = context.model(input, positionIds: positionIDs, tokenTypeIds: MLXArray.zeros(like: input), attentionMask: mask)
            let embedded = context.pooling(output, mask: mask, normalize: true, applyLayerNorm: false)
            embedded.eval()
            try Task.checkCancellation()
            guard embedded.shape == [rows.count, 384] else { throw KnowledgeError.corrupt }
            let vectors = try (0..<rows.count).map { row in
                let values = embedded[row].asArray(Float.self); try KnowledgeVectorPolicy.validate(values); return values
            }
#if DEBUG
            diagnostics.emit(.evaluated, texts: texts, query: query, rows: rows, batch: batch, vectors: vectors)
#endif
            return vectors
        }
    }
}
