import Foundation
import PDFKit
import ZIPFoundation

/// Operates only on bounded descriptor-read bytes. Never follows a document URL,
/// relationship, external XML entity, embedded link or renderer page marker.
enum KnowledgeDocumentExtractor {
    static let version = "regions-v1-text-pdf-layer-docx-body"
    static func extract(_ data: Data, format: KnowledgeFormat) throws -> [KnowledgeRegion] {
        guard !data.isEmpty, data.count <= (format == .text ? KnowledgeLimits.maximumTextBytes : KnowledgeLimits.maximumDocumentBytes)
        else { throw KnowledgeError.bounds }
        try Task.checkCancellation()
        let regions: [KnowledgeRegion]
        switch format {
        case .text:
            guard let text = String(data: data, encoding: .utf8), !text.contains("\0") else { throw KnowledgeError.unsupported }
            regions = text.replacingOccurrences(of: "\r\n", with: "\n").replacingOccurrences(of: "\r", with: "\n").components(separatedBy: "\n").enumerated().map { .init(locator: .textLine($0.offset + 1), text: $0.element) }
        case .pdf:
            guard let document = PDFDocument(data: data), !document.isLocked,
                  document.pageCount > 0, document.pageCount <= KnowledgeLimits.maximumPDFPages else { throw KnowledgeError.bounds }
            var pages: [KnowledgeRegion] = []
            var bytes = 0
            for index in 0..<document.pageCount {
                try Task.checkCancellation()
                guard let page = document.page(at: index) else { throw KnowledgeError.corrupt }
                let text = page.string ?? ""
                bytes += text.utf8.count
                guard bytes <= KnowledgeLimits.maximumExtractedBytes else { throw KnowledgeError.bounds }
                pages.append(.init(locator: .pdfPage(index + 1), text: text))
            }
            // Empty physical pages retain their ordinals; no OCR/page fabrication.
            regions = pages
        case .docx: regions = try docx(data)
        }
        guard regions.count <= KnowledgeLimits.maximumRegions,
              regions.reduce(0, { $0 + $1.text.utf8.count }) <= KnowledgeLimits.maximumExtractedBytes,
              !regions.contains(where: { $0.text.contains("\0") }) else { throw KnowledgeError.bounds }
        return regions
    }
    private static func docx(_ data: Data) throws -> [KnowledgeRegion] {
        let archive = try Archive(data: data, accessMode: .read)
        var body: Entry?, count = 0
        for entry in archive {
            try Task.checkCancellation(); count += 1
            guard count <= DOCXTextExtractor.maxArchiveEntries else { throw KnowledgeError.bounds }
            if entry.path == "word/document.xml" {
                guard body == nil, entry.type == .file,
                      entry.uncompressedSize <= UInt64(DOCXTextExtractor.maxDocumentXMLBytes) else { throw KnowledgeError.corrupt }
                body = entry
            }
        }
        guard let body else { throw KnowledgeError.unsupported }
        var xml = Data()
        _ = try archive.extract(body, bufferSize: 65_536) { block in
            try Task.checkCancellation()
            guard block.count <= DOCXTextExtractor.maxDocumentXMLBytes - xml.count else { throw KnowledgeError.bounds }
            xml.append(block)
        }
        // Apply the same bounded Unicode/encoding/DTD check as attachments;
        // XMLParser must not reinterpret bytes after a different pre-scan.
        do { try DOCXTextExtractor.validateDocumentXML(xml) }
        catch let error as CancellationError { throw error }
        catch { throw KnowledgeError.corrupt }
        let parser = XMLParser(data: xml), delegate = KnowledgeParagraphDelegate()
        parser.shouldProcessNamespaces = true
        parser.shouldResolveExternalEntities = false
        parser.externalEntityResolvingPolicy = .never
        parser.delegate = delegate
        guard parser.parse(), !delegate.failed else { throw KnowledgeError.corrupt }
        return delegate.regions
    }
}

private final class KnowledgeParagraphDelegate: NSObject, XMLParserDelegate {
    private let wordNamespace = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    private var depth = 0, deleted = 0, textDepth = 0, paragraphDepth = 0, total = 0
    private var paragraph = ""
    private(set) var regions: [KnowledgeRegion] = [], failed = false
    func parser(_ parser: XMLParser, didStartElement name: String, namespaceURI: String?, qualifiedName: String?, attributes: [String: String]) {
        depth += 1
        guard depth <= 128, !Task.isCancelled else { fail(parser); return }
        guard namespaceURI == wordNamespace else { return }
        switch name {
        case "p":
            guard paragraphDepth == 0, regions.count < KnowledgeLimits.maximumRegions else { fail(parser); return }
            paragraphDepth = depth; paragraph = ""
        case "del": deleted += 1
        case "t": if deleted == 0 && paragraphDepth > 0 { textDepth = depth }
        case "tab": if deleted == 0 && paragraphDepth > 0 { append("\t", parser) }
        case "br", "cr": if deleted == 0 && paragraphDepth > 0 { append("\n", parser) }
        default: break
        }
    }
    func parser(_ parser: XMLParser, foundCharacters text: String) { if textDepth > 0 && deleted == 0 { append(text, parser) } }
    func parser(_ parser: XMLParser, foundInternalEntityDeclarationWithName name: String, value: String?) { fail(parser) }
    func parser(_ parser: XMLParser, foundExternalEntityDeclarationWithName name: String, publicID: String?, systemID: String?) { fail(parser) }
    func parser(_ parser: XMLParser, resolveExternalEntityName name: String, systemID: String?) -> Data? { fail(parser); return nil }
    func parser(_ parser: XMLParser, didEndElement name: String, namespaceURI: String?, qualifiedName: String?) {
        defer { depth -= 1 }
        guard namespaceURI == wordNamespace else { return }
        if name == "t", textDepth == depth { textDepth = 0 }
        if name == "del" { deleted = max(0, deleted - 1) }
        if name == "p", paragraphDepth == depth {
            regions.append(.init(locator: .docxParagraph(regions.count + 1), text: paragraph))
            paragraphDepth = 0; paragraph = ""
        }
    }
    private func append(_ value: String, _ parser: XMLParser) {
        guard value.utf8.count <= KnowledgeLimits.maximumExtractedBytes - total else { fail(parser); return }
        total += value.utf8.count; paragraph += value
    }
    private func fail(_ parser: XMLParser) { failed = true; parser.abortParsing() }
}
