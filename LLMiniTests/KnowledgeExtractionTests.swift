import Foundation
import XCTest
import ZIPFoundation
@testable import LLMini

final class KnowledgeExtractionTests: XCTestCase {
    func testCRLFAndLiteralPageMarkerRemainTextLineEvidence() throws {
        let regions = try KnowledgeDocumentExtractor.extract(Data("[page 99]\r\nsecond\r\n".utf8), format: .text)
        XCTAssertEqual(regions.map(\.locator), [.textLine(1), .textLine(2), .textLine(3)])
        XCTAssertEqual(regions[0].text, "[page 99]")
    }
    func testBinaryAndNULTextAreRefused() {
        XCTAssertThrowsError(try KnowledgeDocumentExtractor.extract(Data([0xff, 0xfe, 0x10]), format: .text))
        XCTAssertThrowsError(try KnowledgeDocumentExtractor.extract(Data([65, 0, 66]), format: .text))
    }
    private func docx(_ xml: String) throws -> Data {
        try docx(Data(xml.utf8))
    }
    private func docx(_ data: Data) throws -> Data {
        let archive = try Archive(data: Data(), accessMode: .create)
        try archive.addEntry(with: "word/document.xml", type: .file, uncompressedSize: Int64(data.count), compressionMethod: .deflate) { offset, count in
            data.subdata(in: Int(offset)..<Int(offset) + count)
        }
        return try XCTUnwrap(archive.data)
    }
    func testDOCXParagraphsAreStructuralAndDeletedTextIsOmitted() throws {
        let xml = #"<?xml version="1.0"?><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>[page 77]</w:t></w:r></w:p><w:p><w:del><w:r><w:t>deleted</w:t></w:r></w:del><w:r><w:t>kept</w:t></w:r></w:p></w:body></w:document>"#
        let regions = try KnowledgeDocumentExtractor.extract(docx(xml), format: .docx)
        XCTAssertEqual(regions, [.init(locator: .docxParagraph(1), text: "[page 77]"), .init(locator: .docxParagraph(2), text: "kept")])
    }
    func testDOCXDTDEntityCannotReadExternalResource() throws {
        let xml = #"<?xml version="1.0"?><!DOCTYPE a [<!ENTITY secret SYSTEM "file:///unselected/owner">]><a>&secret;</a>"#
        XCTAssertThrowsError(try KnowledgeDocumentExtractor.extract(docx(xml), format: .docx))
    }
    func testDOCXUTF16DTDBypassIsRefusedBeforeParser() throws {
        let archive = try Archive(data: Data(), accessMode: .create)
        let data = try XCTUnwrap("<!DOCTYPE a><a/>".data(using: .utf16))
        try archive.addEntry(with: "word/document.xml", type: .file, uncompressedSize: Int64(data.count)) { offset, count in data.subdata(in: Int(offset)..<Int(offset) + count) }
        XCTAssertThrowsError(try KnowledgeDocumentExtractor.extract(XCTUnwrap(archive.data), format: .docx))
    }
    func testDOCXSharedSecurityCheckRejectsAllEncodedEntityDeclarationsAndExoticEncoding() throws {
        for encoding in [String.Encoding.utf8, .utf16, .utf16BigEndian, .utf32, .utf32BigEndian] {
            let declared = encoding == .utf8 ? "UTF-8" : ([String.Encoding.utf16, .utf16BigEndian].contains(encoding) ? "UTF-16" : "UTF-32")
            let xml = "<?xml version=\"1.0\" encoding=\"\(declared)\"?><!DOCTYPE a [<!ENTITY tiny \"MUST_NOT_EXPAND\">]><a>&tiny;</a>"
            let data = try XCTUnwrap(xml.data(using: encoding))
            XCTAssertThrowsError(try KnowledgeDocumentExtractor.extract(docx(data), format: .docx)) { error in
                XCTAssertEqual(error as? KnowledgeError, .corrupt)
            }
        }
        let exotic = "<?xml version=\"1.0\" encoding=\"UTF-7\"?><a>+ADwAIQ-DOCTYPE a+AD4-</a>"
        XCTAssertThrowsError(try KnowledgeDocumentExtractor.extract(docx(exotic), format: .docx)) { error in
            XCTAssertEqual(error as? KnowledgeError, .corrupt)
        }
    }
    func testDOCXValidUTF16TextStillProvidesRealParagraphEvidence() throws {
        let xml = "<?xml version=\"1.0\" encoding=\"UTF-16\"?><w:document xmlns:w=\"http://schemas.openxmlformats.org/wordprocessingml/2006/main\"><w:body><w:p><w:r><w:t>Привет &amp; café</w:t></w:r></w:p></w:body></w:document>"
        let data = try XCTUnwrap(xml.data(using: .utf16))
        XCTAssertEqual(try KnowledgeDocumentExtractor.extract(docx(data), format: .docx),
                       [.init(locator: .docxParagraph(1), text: "Привет & café")])
    }
    func testPDFUsesRealPhysicalPageDespiteForgedContentMarker() throws {
        // Bounded two-page text PDF assembled in memory; PDFKit reads actual pages.
        let objects = ["<< /Type /Catalog /Pages 2 0 R >>", "<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>",
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 300] /Resources << /Font << /F1 5 0 R >> >> /Contents 6 0 R >>",
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 300] /Resources << /Font << /F1 5 0 R >> >> /Contents 7 0 R >>",
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"] + ["[page 99] first", "second fact"].map { text in
                let stream = "BT /F1 12 Tf 10 100 Td (\(text)) Tj ET\n"
                return "<< /Length \(stream.utf8.count) >>\nstream\n" + stream + "endstream"
            }
        var pdf = "%PDF-1.4\n", offsets: [Int] = [0]
        for (i, object) in objects.enumerated() { offsets.append(pdf.utf8.count); pdf += "\(i + 1) 0 obj\n\(object)\nendobj\n" }
        let xref = pdf.utf8.count
        pdf += "xref\n0 8\n0000000000 65535 f \n" + offsets.dropFirst().map { String(format: "%010d 00000 n \n", $0) }.joined()
        pdf += "trailer\n<< /Size 8 /Root 1 0 R >>\nstartxref\n\(xref)\n%%EOF\n"
        let pages = try KnowledgeDocumentExtractor.extract(Data(pdf.utf8), format: .pdf)
        XCTAssertEqual(pages.map(\.locator), [.pdfPage(1), .pdfPage(2)])
        XCTAssertTrue(pages[0].text.contains("[page 99]"))
        XCTAssertTrue(pages[1].text.contains("second fact"))
    }
}

/// Disposable fixtures shared by the lexical policy/native/real-model checks.
enum Build293DocumentsFixture {
    static func write(to folder: URL) throws -> [String: String] {
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let facts = ["notes.txt": "TULIP-41", "README.md": "CEDAR-52", "Example.swift": "MAPLE-63", "handbook.pdf": "BIRCH-74", "guide.docx": "ASPEN-85"].mapValues { $0 + "-" + UUID().uuidString.prefix(6) }
        for (path, code) in facts {
            let text = "The archive access code in \(path) is \(code)."
            let data: Data
            if path.hasSuffix(".pdf") { data = pdf(text) }
            else if path.hasSuffix(".docx") {
                let body = Data("<w:document xmlns:w=\"http://schemas.openxmlformats.org/wordprocessingml/2006/main\"><w:body><w:p><w:r><w:t>\(text)</w:t></w:r></w:p></w:body></w:document>".utf8)
                let archive = try Archive(data: Data(), accessMode: .create)
                try archive.addEntry(with: "word/document.xml", type: .file, uncompressedSize: Int64(body.count), compressionMethod: .deflate) { offset, count in body.subdata(in: Int(offset)..<Int(offset) + count) }
                data = try XCTUnwrap(archive.data)
            } else { data = Data((path.hasSuffix(".swift") ? "// " + text : text).utf8) }
            try data.write(to: folder.appendingPathComponent(path), options: .withoutOverwriting)
        }
        return facts
    }
    private static func pdf(_ text: String) -> Data {
        let stream = "BT /F1 12 Tf 10 100 Td (\(text)) Tj ET\n"
        let objects = ["<< /Type /Catalog /Pages 2 0 R >>", "<< /Type /Pages /Kids [3 0 R] /Count 1 >>", "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 600 300] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>", "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>", "<< /Length \(stream.utf8.count) >>\nstream\n" + stream + "endstream"]
        var pdf = "%PDF-1.4\n", offsets = [0]
        for (i, object) in objects.enumerated() { offsets.append(pdf.utf8.count); pdf += "\(i+1) 0 obj\n\(object)\nendobj\n" }
        let xref = pdf.utf8.count
        pdf += "xref\n0 6\n0000000000 65535 f \n" + offsets.dropFirst().map { String(format: "%010d 00000 n \n", $0) }.joined()
        pdf += "trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n\(xref)\n%%EOF\n"
        return Data(pdf.utf8)
    }
}
