import Foundation
import ZIPFoundation

/// Reads the visible body text from a DOCX archive without expanding it to disk.
///
/// DOCX is a ZIP container. The caller is expected to provide a
/// `BoundedFileReader` snapshot so this type never reopens a path after the
/// regular-file and no-symlink checks have succeeded.
enum DOCXTextExtractor {
    /// DOCX attachments share the PDF attachment input ceiling. The ZIP archive
    /// is held in memory, never extracted to a temporary directory.
    static let maxArchiveBytes = 32 * 1024 * 1024
    /// `word/document.xml` is deliberately much smaller than the archive limit
    /// to prevent a highly-compressed XML member from consuming unbounded RAM.
    static let maxDocumentXMLBytes = 8 * 1024 * 1024
    static let maxArchiveEntries = 10_000
    static let maxXMLDepth = 128
    private static let archiveBufferSize = 64 * 1024
    private static let documentPath = "word/document.xml"

    struct Extracted: Sendable {
        let text: String
        let truncated: Bool
    }

    private enum ExtractionError: Error {
        case missingDocumentXML
        case archiveTooLarge
        case tooManyArchiveEntries
        case documentXMLTooLarge
        case forbiddenXMLDeclaration
        case unsupportedXMLText
    }

    static func extract(
        documentData: Data,
        maximumCharacters: Int
    ) throws -> Extracted? {
        guard !documentData.isEmpty, maximumCharacters > 0 else { return nil }
        guard documentData.count <= maxArchiveBytes else { throw ExtractionError.archiveTooLarge }
        try Task.checkCancellation()

        // Archive(data:) keeps parsing entirely in memory. Using Archive(url:)
        // here would reopen the attachment path after BoundedFileReader had
        // already validated it, reintroducing a TOCTOU/symlink race.
        let archive = try Archive(data: documentData, accessMode: .read)
        let documentEntry = try findDocumentEntry(in: archive)
        let xmlData = try readDocumentXML(from: archive, entry: documentEntry)
        try Task.checkCancellation()
        try validateDocumentXML(xmlData)

        let delegate = DocumentXMLDelegate(maximumCharacters: maximumCharacters)
        let parser = XMLParser(data: xmlData)
        parser.delegate = delegate
        // A DOCX document must be self-contained. Do not let hostile XML cause
        // local-file or network entity resolution while parsing an attachment.
        parser.shouldResolveExternalEntities = false
        parser.externalEntityResolvingPolicy = .never
        let parsed = parser.parse()
        guard !delegate.didRejectDocument, parsed || delegate.didReachOutputLimit else { return nil }

        let text = delegate.text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty else { return nil }
        return Extracted(text: text, truncated: delegate.didReachOutputLimit)
    }

    private static func findDocumentEntry(in archive: Archive) throws -> Entry {
        var entryCount = 0
        var matchingEntry: Entry?
        for entry in archive {
            try Task.checkCancellation()
            entryCount += 1
            guard entryCount <= maxArchiveEntries else {
                throw ExtractionError.tooManyArchiveEntries
            }
            guard entry.path == documentPath else { continue }
            // Never follow archive symlinks or accept a duplicate body part.
            guard entry.type == .file, matchingEntry == nil else {
                throw ExtractionError.missingDocumentXML
            }
            guard entry.uncompressedSize <= UInt64(maxDocumentXMLBytes) else {
                throw ExtractionError.documentXMLTooLarge
            }
            matchingEntry = entry
        }
        guard let matchingEntry else {
            throw ExtractionError.missingDocumentXML
        }
        return matchingEntry
    }

    private static func readDocumentXML(
        from archive: Archive,
        entry: Entry
    ) throws -> Data {
        var xmlData = Data()
        xmlData.reserveCapacity(min(Int(entry.uncompressedSize), maxDocumentXMLBytes))

        _ = try archive.extract(entry, bufferSize: archiveBufferSize) { chunk in
            try Task.checkCancellation()
            guard chunk.count <= maxDocumentXMLBytes - xmlData.count else {
                throw ExtractionError.documentXMLTooLarge
            }
            xmlData.append(chunk)
        }
        return xmlData
    }

    private static func xmlSecurityText(_ data: Data) throws -> String {
        // Inspect XML's BOM/signature before decoding. Scanning the UTF-8 bytes
        // alone misses declaration keywords separated by UTF-16/32 NUL bytes.
        // All decoding is bounded by the already enforced XML-member ceiling.
        let prefix = Array(data.prefix(4))
        let encoding: String.Encoding
        if prefix.starts(with: [0x00, 0x00, 0xFE, 0xFF]) || prefix == [0x00, 0x00, 0x00, 0x3C] {
            encoding = .utf32BigEndian
        } else if prefix.starts(with: [0xFF, 0xFE, 0x00, 0x00]) || prefix == [0x3C, 0x00, 0x00, 0x00] {
            encoding = .utf32LittleEndian
        } else if prefix.starts(with: [0xFE, 0xFF]) || prefix.starts(with: [0x00, 0x3C]) {
            encoding = .utf16BigEndian
        } else if prefix.starts(with: [0xFF, 0xFE]) || prefix.starts(with: [0x3C, 0x00]) {
            encoding = .utf16LittleEndian
        } else {
            encoding = .utf8
        }
        guard let text = String(data: data, encoding: encoding), !text.contains("\0") else {
            throw ExtractionError.unsupportedXMLText
        }
        // Do not let XMLParser reinterpret ASCII-looking bytes as a different
        // encoding after the security scan (for example UTF-7). The accepted
        // declaration must agree with the decoded Unicode byte order.
        let start = text.drop(while: { $0 == "\u{FEFF}" })
        if start.hasPrefix("<?xml") {
            let prefix = String(start.prefix(1_024))
            guard let end = prefix.range(of: "?>") else { throw ExtractionError.unsupportedXMLText }
            let declaration = String(prefix[..<end.lowerBound])
            let pattern = try NSRegularExpression(pattern: #"\bencoding\s*=\s*["']([^"']+)["']"#)
            if let match = pattern.firstMatch(in: declaration, range: NSRange(declaration.startIndex..., in: declaration)),
               let range = Range(match.range(at: 1), in: declaration) {
                let declared = declaration[range].uppercased()
                let allowed: Set<String>
                switch encoding {
                case .utf16LittleEndian: allowed = ["UTF-16", "UTF-16LE"]
                case .utf16BigEndian: allowed = ["UTF-16", "UTF-16BE"]
                case .utf32LittleEndian: allowed = ["UTF-32", "UTF-32LE"]
                case .utf32BigEndian: allowed = ["UTF-32", "UTF-32BE"]
                default: allowed = ["UTF-8", "UTF8", "US-ASCII", "ASCII"]
                }
                guard allowed.contains(declared) else { throw ExtractionError.unsupportedXMLText }
            }
        }
        return text
    }

    /// Shared by attachment and Knowledge DOCX routes before either creates an
    /// XMLParser. The byte ceiling and encoding decision apply to both routes.
    static func validateDocumentXML(_ data: Data) throws {
        try Task.checkCancellation()
        guard data.count <= maxDocumentXMLBytes else { throw ExtractionError.documentXMLTooLarge }
        guard !containsForbiddenXMLDeclaration(in: try xmlSecurityText(data)) else {
            throw ExtractionError.forbiddenXMLDeclaration
        }
    }

    private static func containsForbiddenXMLDeclaration(in text: String) -> Bool {
        // DOCX body XML has no legitimate DTD. Reject it before XMLParser so
        // internal entities cannot consume CPU/RAM, even when external entity
        // resolution is disabled below. XML declaration keywords are ASCII and
        // case-sensitive by specification.
        text.contains("<!DOCTYPE") || text.contains("<!ENTITY")
    }
}

private final class DocumentXMLDelegate: NSObject, XMLParserDelegate {
    private let maximumCharacters: Int
    private var deletedContentDepth = 0
    private var textElementDepth = 0
    private var elementDepth = 0

    private(set) var text = ""
    private(set) var didReachOutputLimit = false
    private(set) var didRejectDocument = false
    private var textCharacterCount = 0

    init(maximumCharacters: Int) {
        self.maximumCharacters = maximumCharacters
    }

    func parser(
        _ parser: XMLParser,
        didStartElement elementName: String,
        namespaceURI: String?,
        qualifiedName qName: String?,
        attributes attributeDict: [String: String] = [:]
    ) {
        elementDepth += 1
        guard elementDepth <= DOCXTextExtractor.maxXMLDepth, !Task.isCancelled else {
            reject(parser)
            return
        }
        guard !didReachOutputLimit else { return }
        switch localName(elementName, qualifiedName: qName) {
        case "del":
            deletedContentDepth += 1
        case "t":
            guard deletedContentDepth == 0 else { return }
            textElementDepth += 1
        case "tab":
            guard deletedContentDepth == 0 else { return }
            append("\t", with: parser)
        case "br", "cr":
            guard deletedContentDepth == 0 else { return }
            append("\n", with: parser)
        default:
            break
        }
    }

    func parser(
        _ parser: XMLParser,
        foundCharacters string: String
    ) {
        guard textElementDepth > 0, deletedContentDepth == 0 else { return }
        append(string, with: parser)
    }

    func parser(_ parser: XMLParser, foundInternalEntityDeclarationWithName name: String, value: String?) {
        reject(parser)
    }

    func parser(_ parser: XMLParser, foundExternalEntityDeclarationWithName name: String, publicID: String?, systemID: String?) {
        reject(parser)
    }

    func parser(_ parser: XMLParser, resolveExternalEntityName name: String, systemID: String?) -> Data? {
        reject(parser)
        return nil
    }

    private func reject(_ parser: XMLParser) {
        didRejectDocument = true
        parser.abortParsing()
    }

    func parser(
        _ parser: XMLParser,
        didEndElement elementName: String,
        namespaceURI: String?,
        qualifiedName qName: String?
    ) {
        defer { elementDepth -= 1 }
        guard !didReachOutputLimit else { return }
        switch localName(elementName, qualifiedName: qName) {
        case "t":
            if textElementDepth > 0 { textElementDepth -= 1 }
        case "p":
            guard deletedContentDepth == 0, textCharacterCount > 0 else { return }
            append("\n", with: parser)
        case "del":
            if deletedContentDepth > 0 { deletedContentDepth -= 1 }
        default:
            break
        }
    }

    private func append(_ fragment: String, with parser: XMLParser) {
        guard !fragment.isEmpty else { return }
        let remaining = maximumCharacters - textCharacterCount
        guard remaining > 0 else {
            didReachOutputLimit = true
            parser.abortParsing()
            return
        }

        let prefix = String(fragment.prefix(remaining))
        text += prefix
        textCharacterCount += prefix.count
        if prefix.count < fragment.count {
            didReachOutputLimit = true
            parser.abortParsing()
        }
    }

    private func localName(
        _ elementName: String,
        qualifiedName: String?
    ) -> String {
        let name = qualifiedName ?? elementName
        return name.split(separator: ":", maxSplits: 1).last.map(String.init) ?? name
    }
}
