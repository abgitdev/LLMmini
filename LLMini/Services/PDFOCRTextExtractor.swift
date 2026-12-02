import CoreGraphics
import Foundation
import PDFKit
import Vision

/// Best-effort, on-device OCR for PDF pages that do not contain a usable text
/// layer. The caller remains responsible for bounding PDF bytes before opening
/// a `PDFDocument`; this type bounds the raster image sent to Vision and the
/// text returned to the prompt.
///
/// OCR is deliberately unavailable before macOS 26. It uses Vision's native
/// `RecognizeDocumentsRequest` and never writes rendered images or recognized
/// text to disk.
enum PDFOCRTextExtractor {
    private static let absoluteMaxPages = 24
    private static let absoluteMaxPagePoints = 100_000
    private static let absoluteMaxPageAspectRatio = 100
    private static let absoluteMaxRasterizedDimension = 4_096
    private static let absoluteMaxRasterizedPixels = 4_000_000
    private static let absoluteMaxUTF8BytesPerPage = 64_000
    private static let absoluteMaxTotalUTF8Bytes = 192_000

    struct Limits: Equatable {
        /// Scanned documents are expensive. Leave text-layer extraction to
        /// `FileTextExtractor`; this is only its bounded fallback.
        var maxPages = 12
        /// Refuse pathological PDF coordinate spaces before rendering.
        var maxPagePoints = 20_000
        var maxPageAspectRatio = 20
        /// The only image handed to Vision is a bounded, in-memory bitmap.
        var maxRasterizedDimension = 2_048
        var maxRasterizedPixels = 2_000_000
        /// Keep OCR output bounded in bytes, not characters, because attached
        /// documents may contain multilingual text and emoji.
        var maxUTF8BytesPerPage = 32_000
        var maxTotalUTF8Bytes = 96_000

        static let attachment = Limits()
    }

    /// `PDFPage` is not annotated Sendable by PDFKit. Callers must give this
    /// helper pages that are exclusively owned by their extraction task; the
    /// page is rendered synchronously before the first Vision suspension point.
    struct Page: @unchecked Sendable {
        let number: Int
        let pdfPage: PDFPage

        init(number: Int, pdfPage: PDFPage) {
            self.number = number
            self.pdfPage = pdfPage
        }
    }

    struct ExtractedPage: Equatable {
        let number: Int
        let text: String
        let truncated: Bool
    }

    struct Extraction: Equatable {
        /// OCR text, preserving original PDF page numbers for citations.
        var promptText: String
        var pages: [ExtractedPage]
        var scannedPageCount: Int
        let skippedPageCount: Int
        var truncated: Bool
    }

    enum Outcome: Equatable {
        /// The fallback must be entirely disabled on older macOS releases.
        case unavailable
        case extracted(Extraction)
    }

    typealias ImageRenderer = @Sendable (PDFPage, Limits) -> CGImage?
    typealias ImageRecognizer = @Sendable (CGImage) async throws -> String?

    /// Production entry point. This is availability-gated rather than falling
    /// back to a different OCR engine, so attachment processing stays local and
    /// predictable on every supported OS.
    static func extract(
        from pages: [Page],
        limits: Limits = .attachment
    ) async throws -> Outcome {
        guard #available(macOS 26.0, *) else { return .unavailable }
        return try await extract(
            from: pages,
            limits: limits,
            renderer: rasterize,
            recognizer: recognizeOnDevice
        )
    }

    /// Injection seam for deterministic unit tests. Production should use the
    /// overload above so it always performs on-device Vision OCR.
    static func extract(
        from pages: [Page],
        limits: Limits,
        renderer: @escaping ImageRenderer,
        recognizer: @escaping ImageRecognizer
    ) async throws -> Outcome {
        guard #available(macOS 26.0, *) else { return .unavailable }

        let sanitized = sanitizedLimits(limits)
        guard sanitized.maxPages > 0,
              sanitized.maxRasterizedDimension > 0,
              sanitized.maxRasterizedPixels > 0,
              sanitized.maxUTF8BytesPerPage > 0,
              sanitized.maxTotalUTF8Bytes > 0
        else {
            return .extracted(
                Extraction(
                    promptText: "",
                    pages: [],
                    scannedPageCount: 0,
                    skippedPageCount: pages.count,
                    truncated: !pages.isEmpty
                )
            )
        }

        let candidates = Array(pages.prefix(sanitized.maxPages))
        let skippedPageCount = max(0, pages.count - candidates.count)
        var result = Extraction(
            promptText: "",
            pages: [],
            scannedPageCount: 0,
            skippedPageCount: skippedPageCount,
            truncated: skippedPageCount > 0
        )

        for candidate in candidates {
            try Task.checkCancellation()
            guard candidate.number > 0,
                  let image = renderer(candidate.pdfPage, sanitized),
                  imageIsWithinLimits(image, limits: sanitized)
            else { continue }

            result.scannedPageCount += 1
            let recognized: String?
            do {
                recognized = try await recognizer(image)
            } catch is CancellationError {
                throw CancellationError()
            } catch {
                // An OCR failure on one scanned page must not make an entire
                // attachment unusable. The normal PDF text layer, if any, has
                // already been considered by the caller.
                continue
            }
            try Task.checkCancellation()

            guard let rawText = recognized,
                  !rawText.trimmingCharacters(in: .whitespacesAndNewlines)
                    .isEmpty
            else { continue }

            let perPageText = prefix(
                rawText,
                limitedToUTF8Bytes: sanitized.maxUTF8BytesPerPage
            )
            let pageWasTruncated = perPageText.utf8.count < rawText.utf8.count
            let header = "[page \(candidate.number)]\n"
            let separator = result.promptText.isEmpty ? "" : "\n\n"
            let reservedBytes = separator.utf8.count + header.utf8.count
            let remainingBytes = sanitized.maxTotalUTF8Bytes
                - result.promptText.utf8.count
                - reservedBytes
            guard remainingBytes > 0 else {
                result.truncated = true
                break
            }

            let boundedText = prefix(
                perPageText,
                limitedToUTF8Bytes: remainingBytes
            )
            guard !boundedText.isEmpty else {
                result.truncated = true
                break
            }

            let totalWasTruncated = boundedText.utf8.count
                < perPageText.utf8.count
            result.pages.append(
                ExtractedPage(
                    number: candidate.number,
                    text: boundedText,
                    truncated: pageWasTruncated || totalWasTruncated
                )
            )
            result.promptText += separator + header + boundedText
            result.truncated = result.truncated
                || pageWasTruncated
                || totalWasTruncated

            if totalWasTruncated { break }
        }
        return .extracted(result)
    }

    /// Renders directly to a bounded bitmap. No temporary image/PDF file is
    /// created, and the bitmap is released as soon as Vision finishes.
    static func rasterize(_ page: PDFPage, limits: Limits) -> CGImage? {
        let limits = sanitizedLimits(limits)
        guard limits.maxRasterizedDimension > 0,
              limits.maxRasterizedPixels > 0
        else { return nil }

        let bounds = page.bounds(for: .mediaBox).standardized
        guard bounds.width.isFinite,
              bounds.height.isFinite,
              bounds.width > 0,
              bounds.height > 0,
              bounds.width <= CGFloat(limits.maxPagePoints),
              bounds.height <= CGFloat(limits.maxPagePoints)
        else { return nil }

        let longSide = max(bounds.width, bounds.height)
        let shortSide = min(bounds.width, bounds.height)
        guard shortSide > 0,
              longSide / shortSide <= CGFloat(limits.maxPageAspectRatio)
        else { return nil }

        let area = bounds.width * bounds.height
        guard area.isFinite, area > 0 else { return nil }

        // Upscale ordinary PDF points enough for OCR while keeping both the
        // target dimension and the bitmap allocation strictly bounded.
        let dimensionScale = CGFloat(limits.maxRasterizedDimension) / longSide
        let pixelScale = sqrt(CGFloat(limits.maxRasterizedPixels) / area)
        let scale = min(dimensionScale, pixelScale)
        guard scale.isFinite, scale > 0 else { return nil }

        let width = max(1, Int((bounds.width * scale).rounded(.down)))
        let height = max(1, Int((bounds.height * scale).rounded(.down)))
        guard width <= limits.maxRasterizedDimension,
              height <= limits.maxRasterizedDimension,
              width <= limits.maxRasterizedPixels / height
        else { return nil }

        guard let context = CGContext(
            data: nil,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: 0,
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ) else { return nil }

        context.setFillColor(CGColor.white)
        context.fill(CGRect(x: 0, y: 0, width: width, height: height))
        // Preserve PDFPage.draw's upright bitmap output. An additional vertical
        // flip would invert the image handed to Vision.
        context.scaleBy(
            x: CGFloat(width) / bounds.width,
            y: CGFloat(height) / bounds.height
        )
        page.draw(with: .mediaBox, to: context)
        return context.makeImage()
    }

    private static func sanitizedLimits(_ limits: Limits) -> Limits {
        Limits(
            maxPages: min(max(0, limits.maxPages), absoluteMaxPages),
            maxPagePoints: min(
                max(1, limits.maxPagePoints),
                absoluteMaxPagePoints
            ),
            maxPageAspectRatio: min(
                max(1, limits.maxPageAspectRatio),
                absoluteMaxPageAspectRatio
            ),
            maxRasterizedDimension: min(
                max(0, limits.maxRasterizedDimension),
                absoluteMaxRasterizedDimension
            ),
            maxRasterizedPixels: min(
                max(0, limits.maxRasterizedPixels),
                absoluteMaxRasterizedPixels
            ),
            maxUTF8BytesPerPage: min(
                max(0, limits.maxUTF8BytesPerPage),
                absoluteMaxUTF8BytesPerPage
            ),
            maxTotalUTF8Bytes: min(
                max(0, limits.maxTotalUTF8Bytes),
                absoluteMaxTotalUTF8Bytes
            )
        )
    }

    private static func imageIsWithinLimits(
        _ image: CGImage,
        limits: Limits
    ) -> Bool {
        guard image.width > 0,
              image.height > 0,
              image.width <= limits.maxRasterizedDimension,
              image.height <= limits.maxRasterizedDimension,
              image.width <= limits.maxRasterizedPixels / image.height,
              image.bitsPerComponent == 8,
              image.bitsPerPixel <= 32,
              image.bytesPerRow <= limits.maxRasterizedDimension * 4
        else { return false }
        return true
    }

    private static func prefix(
        _ value: String,
        limitedToUTF8Bytes maximum: Int
    ) -> String {
        guard maximum > 0 else { return "" }
        guard value.utf8.count > maximum else { return value }

        var usedBytes = 0
        var end = value.startIndex
        while end < value.endIndex {
            let next = value.index(after: end)
            let characterBytes = value[end..<next].utf8.count
            guard usedBytes <= maximum - characterBytes else { break }
            usedBytes += characterBytes
            end = next
        }
        return String(value[..<end])
    }

    @available(macOS 26.0, *)
    private static func recognizeOnDevice(_ image: CGImage) async throws -> String? {
        var request = RecognizeDocumentsRequest()
        request.textRecognitionOptions.automaticallyDetectLanguage = true
        request.textRecognitionOptions.useLanguageCorrection = true
        request.textRecognitionOptions.maximumCandidateCount = 1
        // Attachments only need text. Do not spend work recognizing barcode
        // payloads and do not create an additional channel of file content.
        request.barcodeDetectionOptions.enabled = false

        let observations = try await request.perform(on: image)
        let transcripts = observations.compactMap { observation -> String? in
            let text = observation.document.text.transcript
                .trimmingCharacters(in: .whitespacesAndNewlines)
            return text.isEmpty ? nil : text
        }
        guard !transcripts.isEmpty else { return nil }
        return transcripts.joined(separator: "\n\n")
    }
}
