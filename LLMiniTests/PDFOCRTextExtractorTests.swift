import AppKit
import CoreGraphics
import PDFKit
import XCTest
@testable import LLMini

@MainActor
final class PDFOCRTextExtractorTests: XCTestCase {
    private func makeImage(width: Int = 32, height: Int = 32) throws -> CGImage {
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        let context = try XCTUnwrap(
            CGContext(
                data: nil,
                width: width,
                height: height,
                bitsPerComponent: 8,
                bytesPerRow: 0,
                space: colorSpace,
                bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
            )
        )
        context.setFillColor(CGColor.white)
        context.fill(CGRect(x: 0, y: 0, width: width, height: height))
        return try XCTUnwrap(context.makeImage())
    }

    private func candidatePages(_ count: Int) -> [PDFOCRTextExtractor.Page] {
        (1...count).map { number in
            PDFOCRTextExtractor.Page(number: number, pdfPage: PDFPage())
        }
    }

    func testBlankAndMissingOCRResultLeaveNoPromptText() async throws {
        guard #available(macOS 26.0, *) else { return }
        let image = try makeImage()

        let outcome = try await PDFOCRTextExtractor.extract(
            from: candidatePages(2),
            limits: .attachment,
            renderer: { _, _ in image },
            recognizer: { _ in nil }
        )

        guard case let .extracted(extraction) = outcome else {
            return XCTFail("OCR must be enabled on macOS 26")
        }
        XCTAssertEqual(extraction.promptText, "")
        XCTAssertTrue(extraction.pages.isEmpty)
        XCTAssertEqual(extraction.scannedPageCount, 2)
        XCTAssertEqual(extraction.skippedPageCount, 0)
        XCTAssertFalse(extraction.truncated)
    }

    func testUTF8CapsPreserveCharacterBoundariesAndPromptLimit() async throws {
        guard #available(macOS 26.0, *) else { return }
        let image = try makeImage()
        var limits = PDFOCRTextExtractor.Limits.attachment
        limits.maxPages = 2
        limits.maxUTF8BytesPerPage = 8
        limits.maxTotalUTF8Bytes = 18
        let rawText = "А🙂БВГ"

        let outcome = try await PDFOCRTextExtractor.extract(
            from: candidatePages(2),
            limits: limits,
            renderer: { _, _ in image },
            recognizer: { _ in rawText }
        )

        guard case let .extracted(extraction) = outcome else {
            return XCTFail("OCR must be enabled on macOS 26")
        }
        XCTAssertEqual(extraction.pages.map(\.number), [1])
        XCTAssertEqual(extraction.pages.first?.text, "А🙂Б")
        XCTAssertTrue(extraction.pages.first?.truncated ?? false)
        XCTAssertEqual(extraction.promptText, "[page 1]\nА🙂Б")
        XCTAssertLessThanOrEqual(
            extraction.promptText.utf8.count,
            limits.maxTotalUTF8Bytes
        )
        XCTAssertTrue(extraction.truncated)
    }

    func testPageAndImageLimitsPreventAdditionalOCRWork() async throws {
        guard #available(macOS 26.0, *) else { return }
        let image = try makeImage()
        var limits = PDFOCRTextExtractor.Limits.attachment
        limits.maxPages = 2
        let recognizedPages = InvocationCounter()

        let boundedOutcome = try await PDFOCRTextExtractor.extract(
            from: candidatePages(3),
            limits: limits,
            renderer: { _, _ in image },
            recognizer: { _ in
                await recognizedPages.record()
                return "page"
            }
        )

        guard case let .extracted(bounded) = boundedOutcome else {
            return XCTFail("OCR must be enabled on macOS 26")
        }
        let recognizedPageCount = await recognizedPages.count
        XCTAssertEqual(recognizedPageCount, 2)
        XCTAssertEqual(bounded.scannedPageCount, 2)
        XCTAssertEqual(bounded.skippedPageCount, 1)
        XCTAssertTrue(bounded.truncated)

        var imageLimits = PDFOCRTextExtractor.Limits.attachment
        imageLimits.maxRasterizedDimension = 16
        imageLimits.maxRasterizedPixels = 256
        let oversizedImage = try makeImage(width: 17, height: 17)
        let oversizedInvocations = InvocationCounter()
        let oversizedOutcome = try await PDFOCRTextExtractor.extract(
            from: candidatePages(1),
            limits: imageLimits,
            renderer: { _, _ in oversizedImage },
            recognizer: { _ in
                await oversizedInvocations.record()
                return "must not be reached"
            }
        )

        guard case let .extracted(oversized) = oversizedOutcome else {
            return XCTFail("OCR must be enabled on macOS 26")
        }
        let oversizedCallCount = await oversizedInvocations.count
        XCTAssertEqual(oversizedCallCount, 0)
        XCTAssertEqual(oversized.scannedPageCount, 0)
        XCTAssertTrue(oversized.pages.isEmpty)
    }

    func testRasterizationWorksForAnInMemoryPDFPageWithoutAFileURL() throws {
        // Match FileTextExtractor's data-backed pages. A detached PDFPage(image:)
        // has no document and PDFKit does not support drawing it this way.
        let document = try makeMarkedPDFDocument()
        XCTAssertNil(document.documentURL)
        let page = try XCTUnwrap(document.page(at: 0))
        XCTAssertTrue(page.document === document)
        XCTAssertNotNil(page.pageRef)
        XCTAssertEqual(page.rotation, 0)
        XCTAssertEqual(
            page.bounds(for: .mediaBox),
            CGRect(x: 0, y: 0, width: 640, height: 480)
        )
        var limits = PDFOCRTextExtractor.Limits.attachment
        limits.maxRasterizedDimension = 128
        limits.maxRasterizedPixels = 8_192

        let rasterized = try withExtendedLifetime(document) {
            try XCTUnwrap(PDFOCRTextExtractor.rasterize(page, limits: limits))
        }

        XCTAssertLessThanOrEqual(rasterized.width, limits.maxRasterizedDimension)
        XCTAssertLessThanOrEqual(rasterized.height, limits.maxRasterizedDimension)
        XCTAssertLessThanOrEqual(
            rasterized.width * rasterized.height,
            limits.maxRasterizedPixels
        )
        // The pixel cap wins here; preserve the landscape page's aspect ratio.
        XCTAssertEqual(rasterized.width, 104)
        XCTAssertEqual(rasterized.height, 78)
        // Image rows run from the top. Asymmetric marks distinguish upright
        // content from a blank white bitmap, a mirror, or a clipped page.
        try assertPixel(rasterized, x: 0.2, y: 0.25, color: .red)
        try assertPixel(rasterized, x: 0.8, y: 0.75, color: .blue)
        try assertPixel(rasterized, x: 0.8, y: 0.25, color: .white)
        try assertPixel(rasterized, x: 0.2, y: 0.75, color: .white)
    }

    private func makeMarkedPDFDocument() throws -> PDFDocument {
        let data = NSMutableData()
        let consumer = try XCTUnwrap(CGDataConsumer(data: data as CFMutableData))
        var bounds = CGRect(x: 0, y: 0, width: 640, height: 480)
        let context = try XCTUnwrap(
            CGContext(consumer: consumer, mediaBox: &bounds, nil)
        )
        context.beginPDFPage(nil)
        // PDF coordinates start at the lower left: red at the upper left,
        // blue at the lower right, with ample white space around both marks.
        context.setFillColor(CGColor(red: 1, green: 0, blue: 0, alpha: 1))
        context.fill(CGRect(x: 64, y: 300, width: 128, height: 120))
        context.setFillColor(CGColor(red: 0, green: 0, blue: 1, alpha: 1))
        context.fill(CGRect(x: 448, y: 60, width: 128, height: 120))
        context.endPDFPage()
        context.closePDF()
        return try XCTUnwrap(PDFDocument(data: data as Data))
    }

    private enum PixelColor: String {
        case red, blue, white
    }

    private func assertPixel(
        _ image: CGImage, x: Double, y: Double, color: PixelColor,
        file: StaticString = #filePath, line: UInt = #line
    ) throws {
        XCTAssertEqual(image.bitsPerComponent, 8, file: file, line: line)
        XCTAssertEqual(image.bitsPerPixel, 32, file: file, line: line)
        XCTAssertEqual(image.alphaInfo, .premultipliedLast, file: file, line: line)
        let data = try XCTUnwrap(image.dataProvider?.data, file: file, line: line)
        let bytes = try XCTUnwrap(CFDataGetBytePtr(data), file: file, line: line)
        let offset = Int(y * Double(image.height)) * image.bytesPerRow
            + Int(x * Double(image.width)) * 4
        let red = Int(bytes[offset])
        let green = Int(bytes[offset + 1])
        let blue = Int(bytes[offset + 2])
        // DeviceRGB conversion may shift channels. Require the semantic color
        // at each asymmetric position so blank or inverted output still fails.
        let matches: Bool
        switch color {
        case .red:
            matches = red >= 220 && green <= 100 && blue <= 80
        case .blue:
            matches = blue >= 220 && red <= 80 && green <= 120
        case .white:
            matches = red >= 245 && green >= 245 && blue >= 245
        }
        XCTAssertTrue(
            matches,
            "Expected \(color.rawValue) at image fraction (\(x), \(y)); got \([red, green, blue])",
            file: file, line: line
        )
        XCTAssertEqual(bytes[offset + 3], 255, file: file, line: line)
    }
}

private actor InvocationCounter {
    private(set) var count = 0
    func record() { count += 1 }
}
