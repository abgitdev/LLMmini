import Foundation
import PDFKit
import UniformTypeIdentifiers

/// Extracts a bounded prompt from user-selected PDFs and text documents.
enum FileTextExtractor {
    static let maxFiles = 20
    static let maxCharsPerFile = 80_000
    static let maxTextBytesPerFile = maxCharsPerFile * 4
    static let maxPDFBytesPerFile = 32 * 1024 * 1024
    static let maxPDFPages = 500
    static let maxTotalChars = 200_000
    private static let promptPrefix = "\n\n"
    private static let maxBodyChars = maxTotalChars - promptPrefix.count
    /// A persisted attachment block is the exact bounded wrapper accepted by a
    /// run. Validate it before replaying a migrated or externally-corrupted
    /// SwiftData value; never re-read an arbitrary path just to rebuild chat
    /// history.
    /// A block is persisted only after the combined user prompt has passed
    /// `ChatContentPolicy.maxEffectivePromptBytes`. Its independent validator
    /// must accept that same byte range: a grapheme-count-bounded extraction
    /// can legitimately exceed `maxTotalChars * 4` UTF-8 bytes (for example,
    /// flags or combining emoji) while still fitting the accepted prompt.
    static let maxPromptBlockBytes = ChatContentPolicy.maxEffectivePromptBytes

    struct Extracted {
        let name: String
        let text: String
        let truncated: Bool
    }

    /// File I/O and PDF parsing run off MainActor. Cancellation is forwarded to
    /// the owned worker and checked between files, reads, and PDF pages.
    static func promptBlock(for urls: [URL]) async throws -> String {
        guard !urls.isEmpty else { return "" }
        let selectedURLs = Array(urls.prefix(maxFiles))
        let omittedCount = max(0, urls.count - selectedURLs.count)
        let worker = Task.detached(priority: .userInitiated) {
            try await buildPromptBlock(
                for: selectedURLs,
                omittedCount: omittedCount
            )
        }
        return try await withTaskCancellationHandler(
            operation: { try await worker.value },
            onCancel: { worker.cancel() }
        )
    }

    static func isValidPromptBlock(_ block: String) -> Bool {
        block.isEmpty || (
            block.hasPrefix(promptPrefix)
                && block.utf8.count <= maxPromptBlockBytes
        )
    }

    private static func buildPromptBlock(
        for urls: [URL],
        omittedCount: Int
    ) async throws -> String {
        var output = ""
        for url in urls {
            try Task.checkCancellation()
            do {
                guard let extracted = try await extract(url: url) else {
                    appendNote(
                        "[File \(sanitizedName(url.lastPathComponent)): could not extract text]",
                        to: &output
                    )
                    continue
                }
                append(extracted, to: &output)
            } catch is CancellationError {
                throw CancellationError()
            } catch {
                appendNote(
                    "[File \(sanitizedName(url.lastPathComponent)): could not extract text]",
                    to: &output
                )
            }
            if output.count >= maxBodyChars { break }
        }
        if omittedCount > 0 {
            appendNote(
                "[\(omittedCount) additional files skipped: attachment count limit reached]",
                to: &output
            )
        }
        return output.isEmpty ? "" : promptPrefix + output
    }

    private static func extract(url: URL) async throws -> Extracted? {
        try Task.checkCancellation()
        let name = sanitizedName(url.lastPathComponent)
        let type = UTType(filenameExtension: url.pathExtension)

        if type?.conforms(to: .pdf) == true {
            let snapshot = try BoundedFileReader.read(
                at: url,
                maximumBytes: maxPDFBytesPerFile
            )
            guard !snapshot.isTruncated,
                  let document = PDFDocument(data: snapshot.data)
            else { return nil }

            let pageLimit = min(document.pageCount, maxPDFPages)
            var nativeTextByPage: [Int: String] = [:]
            var ocrCandidates: [PDFOCRTextExtractor.Page] = []
            var nativeCharacterBudget = maxCharsPerFile
            var sourceWasTruncated = false

            for index in 0..<pageLimit {
                try Task.checkCancellation()
                guard let page = document.page(at: index) else { continue }
                let pageNumber = index + 1
                if let text = page.string,
                    !text.trimmingCharacters(
                     in: .whitespacesAndNewlines
                   ).isEmpty {
                    guard nativeCharacterBudget > 0 else {
                        sourceWasTruncated = true
                        break
                    }
                    let bounded = String(text.prefix(nativeCharacterBudget))
                    nativeTextByPage[pageNumber] = bounded
                    nativeCharacterBudget -= bounded.count
                    if bounded.count < text.count {
                        sourceWasTruncated = true
                        break
                    }
                    continue
                }

                // A PDF without a text layer may be a scan. Keep only a
                // bounded batch of blank pages, then run the local Vision OCR
                // once so its page and aggregate-output limits apply across
                // the complete attachment.
                if ocrCandidates.count < PDFOCRTextExtractor.Limits.attachment.maxPages {
                    ocrCandidates.append(
                        PDFOCRTextExtractor.Page(number: pageNumber, pdfPage: page)
                    )
                } else {
                    sourceWasTruncated = true
                }
            }

            var ocrTextByPage: [Int: String] = [:]
            if !ocrCandidates.isEmpty {
                do {
                    let outcome = try await PDFOCRTextExtractor.extract(
                        from: ocrCandidates
                    )
                    if case let .extracted(extraction) = outcome {
                        for page in extraction.pages {
                            ocrTextByPage[page.number] = page.text
                        }
                        sourceWasTruncated = sourceWasTruncated || extraction.truncated
                    }
                } catch is CancellationError {
                    throw CancellationError()
                } catch {
                    // OCR is a best-effort fallback. Native PDF text remains
                    // useful even when Vision declines one scanned page.
                }
            }

            var pages: [String] = []
            var length = 0
            var renderedWasTruncated = sourceWasTruncated
            for index in 0..<pageLimit {
                try Task.checkCancellation()
                let pageNumber = index + 1
                guard let text = nativeTextByPage[pageNumber]
                    ?? ocrTextByPage[pageNumber],
                      !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                else { continue }
                let pageHeader = "[page \(pageNumber)]\n"
                let separatorLength = pages.isEmpty ? 0 : 2
                let remaining = maxCharsPerFile
                    - length
                    - separatorLength
                    - pageHeader.count
                guard remaining > 0 else {
                    renderedWasTruncated = true
                    break
                }
                let pageText = String(text.prefix(remaining))
                let pageWasTruncated = pageText.count < text.count
                if pageWasTruncated { renderedWasTruncated = true }
                pages.append(pageHeader + pageText)
                length += separatorLength + pageHeader.count + pageText.count
                if pageWasTruncated { break }
            }
            guard !pages.isEmpty else { return nil }
            return Extracted(
                name: name,
                text: pages.joined(separator: "\n\n"),
                truncated: renderedWasTruncated || document.pageCount > maxPDFPages
            )
        }

        if url.pathExtension.compare("docx", options: .caseInsensitive) == .orderedSame {
            let snapshot = try BoundedFileReader.read(
                at: url,
                maximumBytes: DOCXTextExtractor.maxArchiveBytes
            )
            guard !snapshot.isTruncated,
                  let extracted = try DOCXTextExtractor.extract(
                    documentData: snapshot.data,
                    maximumCharacters: maxCharsPerFile
                  )
            else { return nil }
            return Extracted(
                name: name,
                text: extracted.text,
                truncated: extracted.truncated
            )
        }

        let snapshot = try BoundedFileReader.read(
            at: url,
            maximumBytes: maxTextBytesPerFile
        )
        guard let decoded = decodeText(
            snapshot.data,
            allowingTruncatedBoundary: snapshot.isTruncated
        ) else { return nil }
        let characterTruncated = decoded.count > maxCharsPerFile
        return Extracted(
            name: name,
            text: characterTruncated
                ? String(decoded.prefix(maxCharsPerFile))
                : decoded,
            truncated: snapshot.isTruncated || characterTruncated
        )
    }

    private static func append(
        _ extracted: Extracted,
        to output: inout String
    ) {
        let extracted = Extracted(name: PromptMarkerBoundary.inert(extracted.name),
                                  text: PromptMarkerBoundary.inert(extracted.text),
                                  truncated: extracted.truncated)
        let separator = output.isEmpty ? "" : "\n\n"
        // Longer than any backtick run in the text, so no line of the file
        // can close the fence and continue as the person's own words.
        let fence = String(repeating: "`", count: max(3, longestBacktickRun(in: extracted.text) + 1))
        let trailer = "\n" + fence
        var truncated = extracted.truncated
        var header = "Attached file: \(extracted.name)\(truncated ? " (truncated)" : "")\n\(fence)\n"
        var available = maxBodyChars
            - output.count
            - separator.count
            - header.count
            - trailer.count
        guard available > 0 else { return }

        if extracted.text.count > available && !truncated {
            truncated = true
            header = "Attached file: \(extracted.name) (truncated)\n\(fence)\n"
            available = maxBodyChars
                - output.count
                - separator.count
                - header.count
                - trailer.count
        }
        guard available > 0 else { return }
        let text = String(extracted.text.prefix(available))
        output += separator + header + text + trailer
    }

    private static func longestBacktickRun(in text: String) -> Int {
        var longest = 0, run = 0
        for byte in text.utf8 {
            run = byte == 0x60 ? run + 1 : 0
            longest = max(longest, run)
        }
        return longest
    }

    private static func appendNote(
        _ note: String,
        to output: inout String
    ) {
        let separator = output.isEmpty ? "" : "\n\n"
        let available = maxBodyChars - output.count - separator.count
        guard available > 0 else { return }
        output += separator + String(note.prefix(available))
    }

    private static func decodeText(
        _ data: Data,
        allowingTruncatedBoundary: Bool
    ) -> String? {
        if let text = String(data: data, encoding: .utf8)
            ?? String(data: data, encoding: .utf16) {
            return text
        }
        guard allowingTruncatedBoundary else { return nil }
        var prefix = data
        for _ in 0..<3 where !prefix.isEmpty {
            prefix.removeLast()
            if let text = String(data: prefix, encoding: .utf8)
                ?? String(data: prefix, encoding: .utf16) {
                return text
            }
        }
        return nil
    }

    private static func sanitizedName(_ name: String) -> String {
        name.replacingOccurrences(of: "\n", with: "�")
            .replacingOccurrences(of: "\r", with: "�")
    }
}
