import Darwin
import Foundation
import XCTest
import ZIPFoundation
@testable import LLMini

final class DOCXTextExtractorTests: XCTestCase {
    @MainActor
    func testDOCXAttachmentExtractsVisibleTextAndParagraphBoundaries() async throws {
        let root = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let attachment = root.appendingPathComponent("notes.docx")
        let documentXML = """
        <?xml version="1.0" encoding="UTF-8"?>
        <w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
          <w:body>
            <w:p><w:r><w:t>Alpha</w:t></w:r><w:r><w:tab/></w:r><w:r><w:t>Beta</w:t></w:r></w:p>
            <w:p><w:r><w:t>Second</w:t></w:r><w:r><w:br/></w:r><w:r><w:t>Line</w:t></w:r></w:p>
            <w:p><w:del><w:r><w:delText>Deleted text</w:delText></w:r></w:del><w:r><w:t>Visible</w:t></w:r></w:p>
          </w:body>
        </w:document>
        """
        try makeDOCX(documentXML: documentXML).write(to: attachment)

        let prompt = try await FileTextExtractor.promptBlock(for: [attachment])

        XCTAssertTrue(prompt.contains("Attached file: notes.docx"))
        XCTAssertTrue(prompt.contains("Alpha\tBeta\nSecond\nLine\nVisible"))
        XCTAssertFalse(prompt.contains("Deleted text"))
    }

    @MainActor
    func testDOCXAttachmentTextIsBoundedAndMarkedTruncated() async throws {
        let root = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let attachment = root.appendingPathComponent("long.docx")
        let longText = String(
            repeating: "x",
            count: FileTextExtractor.maxCharsPerFile + 1_000
        )
        let documentXML = documentXML(containing: longText)
        try makeDOCX(documentXML: documentXML).write(to: attachment)

        let prompt = try await FileTextExtractor.promptBlock(for: [attachment])

        XCTAssertTrue(prompt.contains("Attached file: long.docx (truncated)"))
        XCTAssertLessThanOrEqual(prompt.count, FileTextExtractor.maxTotalChars)
    }

    func testDOCXRejectsOversizedDocumentXMLBeforeExtraction() throws {
        let oversizedText = String(
            repeating: "x",
            count: DOCXTextExtractor.maxDocumentXMLBytes + 1
        )
        let archiveData = try makeDOCX(
            documentXML: documentXML(containing: oversizedText)
        )

        XCTAssertThrowsError(
            try DOCXTextExtractor.extract(
                documentData: archiveData,
                maximumCharacters: FileTextExtractor.maxCharsPerFile
            )
        )
    }

    @MainActor
    func testDOCXRejectsDoctypeBeforeAnExternalEntityCanReadAFile() async throws {
        let root = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let secret = root.appendingPathComponent("private.txt")
        let secretText = "DOCX_EXTERNAL_SECRET_MUST_NOT_APPEAR"
        try secretText.write(to: secret, atomically: true, encoding: .utf8)
        let attachment = root.appendingPathComponent("entity.docx")
        let documentXML = """
        <?xml version="1.0" encoding="UTF-8"?>
        <!DOCTYPE w:document [<!ENTITY xxe SYSTEM "\(secret.absoluteString)">]>
        <w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
          <w:body><w:p><w:r><w:t>&xxe;</w:t></w:r></w:p></w:body>
        </w:document>
        """
        try makeDOCX(documentXML: documentXML).write(to: attachment)

        let prompt = try await FileTextExtractor.promptBlock(for: [attachment])

        XCTAssertTrue(prompt.contains("entity.docx: could not extract text"))
        XCTAssertFalse(prompt.contains(secretText))
    }

    @MainActor
    func testDOCXAttachmentRejectsSymlinkAndFIFO() async throws {
        let root = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let source = root.appendingPathComponent("source.docx")
        try makeDOCX(documentXML: documentXML(containing: "SOURCE_TEXT_MUST_NOT_LEAK")).write(to: source)
        let link = root.appendingPathComponent("linked.docx")
        try FileManager.default.createSymbolicLink(
            atPath: link.path,
            withDestinationPath: source.path
        )
        let fifo = root.appendingPathComponent("pipe.docx")
        XCTAssertEqual(
            fifo.path.withCString { Darwin.mkfifo($0, 0o600) },
            0
        )

        let prompt = try await FileTextExtractor.promptBlock(for: [link, fifo])

        XCTAssertTrue(prompt.contains("linked.docx: could not extract text"))
        XCTAssertTrue(prompt.contains("pipe.docx: could not extract text"))
        XCTAssertFalse(prompt.contains("SOURCE_TEXT_MUST_NOT_LEAK"))
    }

    func testPersistedAttachmentPromptBlockMustKeepItsBoundedWrapper() {
        XCTAssertTrue(FileTextExtractor.isValidPromptBlock(""))
        XCTAssertTrue(FileTextExtractor.isValidPromptBlock("\n\nAttached file: notes.txt\n```\nhello\n```"))
        XCTAssertFalse(FileTextExtractor.isValidPromptBlock("Attached file: missing wrapper"))
        XCTAssertFalse(FileTextExtractor.isValidPromptBlock(
            "\n\n" + String(
                repeating: "x",
                count: FileTextExtractor.maxPromptBlockBytes + 1
            )
        ))
    }

    func testUTF16BodyTextAndPredefinedEscapesRemainReadable() throws {
        for encoding in [String.Encoding.utf16LittleEndian, .utf16BigEndian] {
            let xml = documentXML(containing: "Привет &amp; café").replacingOccurrences(of: "UTF-8", with: "UTF-16")
            let bytes = encodedXML(xml, encoding: encoding)
            let archive = try makeDOCX(documentData: bytes)
            XCTAssertEqual(try DOCXTextExtractor.extract(documentData: archive, maximumCharacters: 100)?.text,
                           "Привет & café", "\(encoding)")
        }
    }

    func testDTDIsRejectedBeforeParserInEveryAcceptedUnicodeByteOrder() throws {
        let encodings: [String.Encoding] = [.utf8, .utf16LittleEndian, .utf16BigEndian, .utf32LittleEndian, .utf32BigEndian]
        for encoding in encodings {
            let declaration = encoding == .utf8 ? "UTF-8" :
                ([String.Encoding.utf16LittleEndian, .utf16BigEndian].contains(encoding) ? "UTF-16" : "UTF-32")
            let xml = """
            <?xml version="1.0" encoding="\(declaration)"?>
            <!DOCTYPE w:document [<!ENTITY tiny "ENTITY_MUST_NOT_BE_PARSED">]>
            <w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
            <w:body><w:p><w:r><w:t>PREFIX&tiny;SUFFIX</w:t></w:r></w:p></w:body>
            </w:document>
            """
            let archive = try makeDOCX(documentData: encodedXML(xml, encoding: encoding))
            XCTAssertThrowsError(try DOCXTextExtractor.extract(documentData: archive, maximumCharacters: 100)) { error in
                XCTAssertEqual(String(describing: error), "forbiddenXMLDeclaration", "\(encoding)")
            }
        }
    }

    func testUTF16ExternalEntityIsRejectedBeforeAnyResolution() throws {
        let root = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let secret = root.appendingPathComponent("private.txt")
        try "EXTERNAL_SECRET_MUST_NOT_LEAK".write(to: secret, atomically: true, encoding: .utf8)
        for encoding in [String.Encoding.utf16LittleEndian, .utf16BigEndian] {
            let xml = """
            <?xml version="1.0" encoding="UTF-16"?>
            <!DOCTYPE w:document [<!ENTITY external SYSTEM "\(secret.absoluteString)">]>
            <w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
            <w:body><w:p><w:r><w:t>&external;</w:t></w:r></w:p></w:body>
            </w:document>
            """
            let archive = try makeDOCX(documentData: encodedXML(xml, encoding: encoding))
            XCTAssertThrowsError(try DOCXTextExtractor.extract(documentData: archive, maximumCharacters: 100)) { error in
                XCTAssertEqual(String(describing: error), "forbiddenXMLDeclaration")
            }
        }
    }

    func testDOCXRejectsOversizedArchiveBeforeZIPParsing() {
        XCTAssertThrowsError(try DOCXTextExtractor.extract(
            documentData: Data(repeating: 0, count: DOCXTextExtractor.maxArchiveBytes + 1), maximumCharacters: 100
        )) { error in
            XCTAssertEqual(String(describing: error), "archiveTooLarge")
        }
    }

    func testXMLParserCannotReinterpretValidatedBytesUsingAnotherEncoding() throws {
        for declared in ["UTF-7", "ISO-2022-JP", "UTF-16"] {
            let xml = documentXML(containing: "ASCII text").replacingOccurrences(of: "UTF-8", with: declared)
            let archive = try makeDOCX(documentXML: xml)
            XCTAssertThrowsError(try DOCXTextExtractor.extract(documentData: archive, maximumCharacters: 100)) { error in
                XCTAssertEqual(String(describing: error), "unsupportedXMLText", declared)
            }
        }
    }

    func testXMLDepthLimitRejectsPartialBodyInsteadOfReturningIt() throws {
        let xml = documentXML(containing: "PREFIX")
            .replacingOccurrences(of: "</w:body>", with:
                String(repeating: "<w:r>", count: DOCXTextExtractor.maxXMLDepth)
                + String(repeating: "</w:r>", count: DOCXTextExtractor.maxXMLDepth) + "</w:body>")
        let archive = try makeDOCX(documentXML: xml)
        XCTAssertNil(try DOCXTextExtractor.extract(documentData: archive, maximumCharacters: 100))
    }

    private func encodedXML(_ text: String, encoding: String.Encoding) -> Data {
        let bom: [UInt8]
        switch encoding {
        case .utf16LittleEndian: bom = [0xFF, 0xFE]
        case .utf16BigEndian: bom = [0xFE, 0xFF]
        case .utf32LittleEndian: bom = [0xFF, 0xFE, 0x00, 0x00]
        case .utf32BigEndian: bom = [0x00, 0x00, 0xFE, 0xFF]
        default: bom = []
        }
        return Data(bom) + text.data(using: encoding)!
    }

    private func makeTemporaryDirectory() throws -> URL {
        let root = TestFixtureDirectory.root.appendingPathComponent(
            "DOCXTextExtractorTests-\(UUID().uuidString)",
            isDirectory: true
        )
        try FileManager.default.createDirectory(
            at: root,
            withIntermediateDirectories: true
        )
        return root
    }

    private func documentXML(containing text: String) -> String {
        """
        <?xml version="1.0" encoding="UTF-8"?>
        <w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
          <w:body><w:p><w:r><w:t>\(text)</w:t></w:r></w:p></w:body>
        </w:document>
        """
    }

    private func makeDOCX(documentXML: String) throws -> Data {
        try makeDOCX(documentData: Data(documentXML.utf8))
    }

    private func makeDOCX(documentData: Data) throws -> Data {
        let archive = try Archive(data: Data(), accessMode: .create)
        try archive.addEntry(
            with: "word/document.xml",
            type: .file,
            uncompressedSize: Int64(documentData.count),
            compressionMethod: .deflate
        ) { position, requestedSize in
            let start = Int(position)
            let end = min(start + requestedSize, documentData.count)
            return documentData.subdata(in: start..<end)
        }
        return try XCTUnwrap(archive.data)
    }
}
