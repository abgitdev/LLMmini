import Foundation

enum KnowledgeIndexValidation {
    static func generation(_ value: KnowledgeGeneration, binding: KnowledgeBinding) throws {
        guard value.bindingRevision == binding.revision, value.documents.count <= KnowledgeLimits.maximumEntries,
              value.chunks.count <= KnowledgeLimits.maximumChunks, value.skipped.count <= KnowledgeLimits.maximumEntries,
              Set(value.documents.map(\.id)).count == value.documents.count,
              Set(value.chunks.map(\.id)).count == value.chunks.count,
              value.extractorVersion == KnowledgeDocumentExtractor.version else { throw KnowledgeError.corrupt }
        switch value.retrievalBackend {
        case .e5:
            guard KnowledgeHash.isDigest(value.profile), KnowledgeHash.isDigest(value.packageSHA256),
                  value.chunkerVersion == KnowledgeChunker.version else { throw KnowledgeError.corrupt }
        case .lexical:
            guard value.profile.isEmpty, value.packageSHA256.isEmpty,
                  value.chunkerVersion == KnowledgeLexicalRetrieval.version else { throw KnowledgeError.corrupt }
        }
        let documents = Dictionary(uniqueKeysWithValues: value.documents.map { ($0.id, $0) })
        var textBytes = 0
        for document in value.documents { try self.document(document) }
        for chunk in value.chunks {
            guard let document = documents[chunk.documentID] else { throw KnowledgeError.corrupt }
            try span(chunk.span, document: document)
            guard chunk.id == KnowledgeHash.text(value.id.uuidString + document.id + KnowledgeHash.data(try KnowledgeHash.encode(chunk.span))) else { throw KnowledgeError.corrupt }
            if value.retrievalBackend == .e5 { try KnowledgeVectorPolicy.validate(chunk.vector) }
            else if !chunk.vector.isEmpty { throw KnowledgeError.corrupt }
            textBytes += chunk.span.text.utf8.count
            guard textBytes <= KnowledgeLimits.maximumExtractedBytes else { throw KnowledgeError.bounds }
        }
    }
    static func document(_ value: KnowledgeDocument) throws {
        let components = value.path.split(separator: "/", omittingEmptySubsequences: false)
        guard !value.path.hasPrefix("/"), !value.path.contains("\0"), value.path.utf8.count <= 4_096,
              !components.isEmpty, components.allSatisfy({ !$0.isEmpty && $0 != "." && $0 != ".." }),
              KnowledgeHash.isDigest(value.sha256), value.id == KnowledgeHash.text(value.path + "\n" + value.sha256),
              value.identity.size > 0, value.identity.size <= KnowledgeLimits.maximumDocumentBytes,
              (1...KnowledgeLimits.maximumRegions).contains(value.regionCount) else { throw KnowledgeError.corrupt }
    }
    static func span(_ span: KnowledgeSpan, document: KnowledgeDocument) throws {
        guard (1...document.regionCount).contains(span.locator.ordinal), span.lowerScalar >= 0,
              span.upperScalar > span.lowerScalar, span.upperScalar <= KnowledgeLimits.maximumExtractedBytes,
              span.upperScalar - span.lowerScalar == span.text.unicodeScalars.count,
              !span.text.isEmpty, !span.text.contains("\0"), span.text.utf8.count <= KnowledgeLimits.maximumChunkBytes else { throw KnowledgeError.corrupt }
        switch (document.format, span.locator) {
        case (.pdf, .pdfPage), (.text, .textLine), (.docx, .docxParagraph): break
        default: throw KnowledgeError.corrupt
        }
    }
    static func receipt(_ receipt: KnowledgeRetrievalReceipt) throws {
        guard receipt.hits.count <= 6, KnowledgeHash.isDigest(receipt.querySHA256),
              ((receipt.backend ?? .e5) == .lexical
                ? receipt.profile.isEmpty && receipt.packageSHA256.isEmpty
                : KnowledgeHash.isDigest(receipt.profile) && KnowledgeHash.isDigest(receipt.packageSHA256)),
              Set(receipt.hits.map(\.citationID)).count == receipt.hits.count else { throw KnowledgeError.corrupt }
        for (index, hit) in receipt.hits.enumerated() {
            guard hit.citationID == "K\(index + 1)", KnowledgeHash.isDigest(hit.chunkID), hit.score.isFinite else { throw KnowledgeError.corrupt }
            try document(hit.document); try span(hit.span, document: hit.document)
        }
        _ = try receipt.sourceBlock
    }
}
