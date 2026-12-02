import Foundation

enum KnowledgeChunker {
    static let version = "scalar-span-token-measured-v1"
    /// The callback must use the exact loaded encoder and passage prefix. Binary
    /// search finds a fitting original scalar span; final fit is always measured.
    static func split(_ region: KnowledgeRegion, tokenCount: (String) throws -> Int) throws -> [KnowledgeSpan] {
        let scalars = Array(region.text.unicodeScalars)
        guard scalars.count <= KnowledgeLimits.maximumExtractedBytes else { throw KnowledgeError.bounds }
        var start = 0, result: [KnowledgeSpan] = []
        while start < scalars.count {
            try Task.checkCancellation()
            var low = start + 1, high = min(scalars.count, start + 4_096), best = start
            while low <= high {
                let end = low + (high - low) / 2
                let text = String(String.UnicodeScalarView(scalars[start..<end]))
                if text.utf8.count <= KnowledgeLimits.maximumChunkBytes, try tokenCount(text) <= KnowledgeLimits.chunkTokens {
                    best = end; low = end + 1
                } else { high = end - 1 }
            }
            guard best > start else { throw KnowledgeError.bounds }
            let text = String(String.UnicodeScalarView(scalars[start..<best]))
            if !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                guard try tokenCount(text) <= KnowledgeLimits.chunkTokens else { throw KnowledgeError.bounds }
                result.append(.init(locator: region.locator, lowerScalar: start, upperScalar: best, text: text))
                guard result.count <= KnowledgeLimits.maximumChunks else { throw KnowledgeError.bounds }
            }
            // First slice uses no overlap; preserves exact source coordinates.
            start = best
        }
        return result
    }
}
enum KnowledgeVectorPolicy {
    static func validate(_ vector: [Float]) throws {
        guard vector.count == KnowledgeLimits.dimensions, vector.allSatisfy(\.isFinite) else { throw KnowledgeError.corrupt }
        let norm = vector.reduce(Double.zero) { $0 + Double($1) * Double($1) }
        guard norm.isFinite, abs(norm - 1) <= 0.002 else { throw KnowledgeError.corrupt }
    }
    static func top(_ chunks: [KnowledgeChunk], query: [Float], maximum: Int = 6) throws -> [(KnowledgeChunk, Float)] {
        try validate(query)
        guard chunks.count <= KnowledgeLimits.maximumChunks, (1...6).contains(maximum) else { throw KnowledgeError.bounds }
        var best: [(KnowledgeChunk, Float)] = []
        for chunk in chunks {
            try Task.checkCancellation(); try validate(chunk.vector)
            let score = zip(chunk.vector, query).reduce(Float.zero) { $0 + $1.0 * $1.1 }
            best.append((chunk, score))
            best.sort { $0.1 == $1.1 ? $0.0.id < $1.0.id : $0.1 > $1.1 }
            if best.count > maximum { best.removeLast() }
        }
        return best
    }
}

/// CPU-only lexical retrieval. No encoder, vocabulary cache, or model lease.
/// The persisted spans are the same verified, erased source excerpts as E5.
enum KnowledgeLexicalRetrieval {
    static let version = "lexical-bm25-v1"
    static func split(_ region: KnowledgeRegion) -> [KnowledgeSpan] {
        var result: [KnowledgeSpan] = [], text = "", start = 0, offset = 0, bytes = 0
        func flush() {
            if !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                result.append(.init(locator: region.locator, lowerScalar: start, upperScalar: offset, text: text))
            }
            text = ""; bytes = 0; start = offset
        }
        func appendUnit(_ unit: String) {
            if bytes + unit.utf8.count > 4_096 { flush() }
            text += unit; offset += unit.unicodeScalars.count; bytes += unit.utf8.count
        }
        var word = "", wordBytes = 0
        for scalar in region.text.unicodeScalars {
            if CharacterSet.alphanumerics.contains(scalar) || scalar == "_" {
                // A term longer than the whole allowed query cannot match as a
                // term. Bound that exceptional unit too, without splitting UTF8.
                if wordBytes + scalar.utf8.count > KnowledgeLimits.maximumChunkBytes {
                    appendUnit(word); word = ""; wordBytes = 0
                }
                word.unicodeScalars.append(scalar); wordBytes += scalar.utf8.count
            } else {
                if !word.isEmpty { appendUnit(word); word = ""; wordBytes = 0 }
                appendUnit(String(scalar))
            }
        }
        if !word.isEmpty { appendUnit(word) }
        flush(); return result
    }
    static func terms(_ text: String) -> [String] {
        text.folding(options: [.caseInsensitive, .diacriticInsensitive], locale: Locale(identifier: "en_US_POSIX"))
            .split { !$0.isLetter && !$0.isNumber && $0 != "_" }.map(String.init)
    }
    static func build(_ binding: KnowledgeBinding, scan suppliedScan: WorkspaceEnumerationSnapshot? = nil) throws -> KnowledgeGeneration {
        let reader = KnowledgeSourceReader(binding: binding), scan = try suppliedScan ?? reader.scan(), id = UUID()
        var documents: [KnowledgeDocument] = [], chunks: [KnowledgeChunk] = [], skipped: [KnowledgeSkipped] = []
        var sourceBytes: Int64 = 0, textBytes = 0, pages = 0
        for entry in scan.entries where entry.kind == .file {
            try Task.checkCancellation()
            // Unsupported or oversized files never consume the accepted-source budget.
            let format: KnowledgeFormat
            do { format = try KnowledgeSourceReader.format(entry.relativePath) }
            catch { skipped.append(.init(path: entry.relativePath, reason: "unsupported-format")); continue }
            guard let count = entry.byteCount, count > 0 else {
                skipped.append(.init(path: entry.relativePath, reason: "empty-file")); continue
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
                let reason = skipReason(error)
                skipped.append(.init(path: entry.relativePath, reason: reason)); continue
            }
            let spans = regions.flatMap(split), size = spans.reduce(0) { $0 + $1.text.utf8.count }
            guard !spans.isEmpty else { skipped.append(.init(path: entry.relativePath, reason: "no-readable-text")); continue }
            let pageCount = document.format == .pdf ? document.regionCount : 0
            guard size <= KnowledgeLimits.maximumExtractedBytes - textBytes,
                  spans.count <= KnowledgeLimits.maximumChunks - chunks.count,
                  pageCount <= KnowledgeLimits.maximumTotalPDFPages - pages else {
                skipped.append(.init(path: entry.relativePath, reason: "index-limit")); continue
            }
            sourceBytes += count; textBytes += size; pages += pageCount
            for span in spans {
                chunks.append(.init(id: KnowledgeHash.text(id.uuidString + document.id + KnowledgeHash.data(try KnowledgeHash.encode(span))),
                    documentID: document.id, span: span, vector: []))
            }
            _ = try reader.verify(document); documents.append(document)
        }
        for path in scan.unreadableDirectories where skipped.count < KnowledgeLimits.maximumEntries {
            skipped.append(.init(path: path, reason: "access-denied"))
        }
        // Links are visible as skips; their referents are never opened.
        for link in scan.symbolicLinks where skipped.count < KnowledgeLimits.maximumEntries {
            skipped.append(.init(path: link.relativePath, reason: "symbolic-link"))
        }
        try Task.checkCancellation()
        try binding.withSourcePolicy { _ in () }
        for document in documents { _ = try reader.verify(document) }
        return .init(id: id, bindingRevision: binding.revision, profile: "", packageSHA256: "", createdAt: Date(),
            documents: documents, chunks: chunks, skipped: skipped, extractorVersion: KnowledgeDocumentExtractor.version,
            chunkerVersion: version, backend: .lexical,
            scanIncomplete: scan.isTruncated || scan.containsUnsupportedEntries ? true : nil)
    }
    static func skipReason(_ error: Error) -> String {
        if case WorkspacePathPolicyError.operationFailed(_, _, let code) = error,
           code == EACCES || code == EPERM { return "access-denied" }
        let value = error as NSError
        if value.domain == NSPOSIXErrorDomain && (value.code == Int(EACCES) || value.code == Int(EPERM)) { return "access-denied" }
        return "unreadable-document"
    }
    static func top(_ chunks: [KnowledgeChunk], query: String, maximum: Int = 6) throws -> [(KnowledgeChunk, Float)] {
        guard query.utf8.count <= KnowledgeLimits.maximumChunkBytes, chunks.count <= KnowledgeLimits.maximumChunks,
              (0...6).contains(maximum) else { throw KnowledgeError.bounds }
        let wanted = Set(terms(query))
        guard !wanted.isEmpty, !chunks.isEmpty else { return [] }
        var lengths: [Int] = [], frequencies: [String: Int] = [:]
        var total = 0
        for chunk in chunks {
            try Task.checkCancellation()
            let words = terms(chunk.span.text); lengths.append(words.count); total += words.count
            for word in Set(words).intersection(wanted) { frequencies[word, default: 0] += 1 }
        }
        let average = max(1, Double(total) / Double(chunks.count))
        var ranked: [(KnowledgeChunk, Float)] = []
        for (index, chunk) in chunks.enumerated() {
            try Task.checkCancellation()
            var counts: [String: Int] = [:]
            for word in terms(chunk.span.text) where wanted.contains(word) { counts[word, default: 0] += 1 }
            var score = 0.0
            for word in counts.keys.sorted() {
                let tf = Double(counts[word]!), df = Double(frequencies[word] ?? 0)
                let idf = log(1 + (Double(chunks.count) - df + 0.5) / (df + 0.5))
                score += idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * Double(lengths[index]) / average))
            }
            if score > 0 { ranked.append((chunk, Float(score))) }
        }
        return Array(ranked.sorted { $0.1 == $1.1 ? $0.0.id < $1.0.id : $0.1 > $1.1 }.prefix(maximum))
    }
}
