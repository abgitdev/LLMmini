import Foundation

/// Descriptor verification plus extraction once per unchanged selected document.
/// Both injection and preview use these exact original scalar spans. A corrupt
/// derived row cannot substitute a quotation while retaining a valid file hash.
struct KnowledgeVerifiedSources: Sendable {
    private let reader: KnowledgeSourceReader
    private let observe: @Sendable (String) throws -> Void
    private struct Entry: Sendable {
        let document: KnowledgeDocument, bytes: Data, regions: [KnowledgeRegion], identity: RegularFileIdentity
    }
    private var extracted: [String: Entry] = [:]
    private var rawBytes = 0, textBytes = 0
    init(binding: KnowledgeBinding, observe: @escaping @Sendable (String) throws -> Void = { _ in }) {
        reader = KnowledgeSourceReader(binding: binding); self.observe = observe
    }
    mutating func retainOnly(_ documents: Set<String>) {
        extracted = extracted.filter { documents.contains($0.key) }
        rawBytes = extracted.values.reduce(0) { $0 + $1.bytes.count }
        textBytes = extracted.values.reduce(0) { $0 + $1.regions.reduce(0) { $0 + $1.text.utf8.count } }
    }
    mutating func verify(document: KnowledgeDocument, span: KnowledgeSpan) throws -> Data {
        try Task.checkCancellation()
        if let cached = extracted[document.id] {
            guard cached.document == document else { throw KnowledgeError.corrupt }
            if try reader.identity(document) != cached.identity {
                extracted.removeValue(forKey: document.id)
                rawBytes -= cached.bytes.count
                textBytes -= cached.regions.reduce(0) { $0 + $1.text.utf8.count }
            }
        }
        if extracted[document.id] == nil {
            try observe("read")
            let snapshot = try reader.verifiedSnapshot(document), bytes = snapshot.data
            guard bytes.count <= 64 * 1_048_576 - rawBytes else { throw KnowledgeError.bounds }
            try observe("extract")
            let regions = try KnowledgeDocumentExtractor.extract(bytes, format: document.format)
            let extractedBytes = regions.reduce(0) { $0 + $1.text.utf8.count }
            guard extractedBytes <= KnowledgeLimits.maximumExtractedBytes - textBytes else { throw KnowledgeError.bounds }
            try Task.checkCancellation()
            guard try reader.identity(document) == snapshot.identity else { throw KnowledgeError.stale }
            rawBytes += bytes.count; textBytes += extractedBytes
            extracted[document.id] = Entry(document: document, bytes: bytes, regions: regions, identity: snapshot.identity)
        }
        guard let cached = extracted[document.id], cached.document == document,
              let region = cached.regions.first(where: { $0.locator == span.locator }) else { throw KnowledgeError.corrupt }
        let scalars = Array(region.text.unicodeScalars)
        guard span.lowerScalar >= 0, span.upperScalar > span.lowerScalar,
              span.upperScalar <= scalars.count,
              String(String.UnicodeScalarView(scalars[span.lowerScalar..<span.upperScalar])) == span.text else {
            throw KnowledgeError.corrupt
        }
        return cached.bytes
    }
    /// The async worker has already checked the exact receipt spans and hash.
    /// Dispatch only reopens/stat-checks their named files; it never re-extracts.
    func dispatchFence(for hits: [KnowledgeHit]) throws -> @Sendable () throws -> Void {
        let identities = try hits.map { hit -> (KnowledgeDocument, RegularFileIdentity) in
            guard let entry = extracted[hit.document.id], entry.document == hit.document else { throw KnowledgeError.stale }
            return (entry.document, entry.identity)
        }
        let reader = self.reader
        return {
            try Task.checkCancellation()
            for (document, identity) in identities {
                guard try reader.identity(document) == identity else { throw KnowledgeError.stale }
            }
        }
    }
}
