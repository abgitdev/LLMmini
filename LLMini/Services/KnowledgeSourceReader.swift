import Foundation

struct KnowledgeSourceReader: Sendable {
    let binding: KnowledgeBinding
    func scan() throws -> WorkspaceEnumerationSnapshot {
        try binding.withSourcePolicy { policy in
            try policy.enumerateRecursively(maximumEntries: KnowledgeLimits.maximumEntries,
                maximumDepth: KnowledgeLimits.maximumDepth, skipUnreadableDirectories: true)
        }
    }
    static func format(_ path: String) throws -> KnowledgeFormat {
        switch (path as NSString).pathExtension.lowercased() {
        case "txt", "md", "markdown", "swift", "py", "js", "ts", "tsx", "jsx", "c", "h", "cpp", "hpp", "cc", "rs", "go", "java", "kt", "m", "mm", "rb", "sh", "zsh", "bash", "json", "yaml", "yml", "toml", "xml", "html", "css", "sql", "csv", "log", "ini", "cfg": return .text
        case "pdf": return .pdf
        case "docx": return .docx
        default: throw KnowledgeError.unsupported
        }
    }
    func read(_ path: String) throws -> (KnowledgeDocument, [KnowledgeRegion]) {
        let format = try Self.format(path)
        let snapshot = try bytes(path, format: format)
        let regions = try KnowledgeDocumentExtractor.extract(snapshot.data, format: format)
        let hash = KnowledgeHash.data(snapshot.data)
        return (.init(id: KnowledgeHash.text(path + "\n" + hash), path: path, sha256: hash,
            identity: .init(snapshot.identity), format: format, regionCount: regions.count), regions)
    }
    func verify(_ document: KnowledgeDocument) throws -> Data {
        try verifiedSnapshot(document).data
    }
    func identity(_ document: KnowledgeDocument) throws -> RegularFileIdentity {
        try Task.checkCancellation()
        return try binding.withSourcePolicy { policy in
            let identity = try policy.fileIdentity(at: document.path)
            guard KnowledgeSourceIdentity(identity) == document.identity else { throw KnowledgeError.stale }
            return identity
        }
    }
    func verifiedSnapshot(_ document: KnowledgeDocument) throws -> BoundedFileSnapshot {
        let snapshot = try bytes(document.path, format: document.format)
        guard KnowledgeSourceIdentity(snapshot.identity) == document.identity,
              KnowledgeHash.data(snapshot.data) == document.sha256 else { throw KnowledgeError.stale }
        return snapshot
    }
    private func bytes(_ path: String, format: KnowledgeFormat) throws -> BoundedFileSnapshot {
        try Task.checkCancellation()
        let snapshot = try binding.withSourcePolicy { policy in
            try policy.readFile(at: path,
                maximumBytes: format == .text ? KnowledgeLimits.maximumTextBytes : KnowledgeLimits.maximumDocumentBytes)
        }
        guard !snapshot.isTruncated else { throw KnowledgeError.bounds }
        return snapshot
    }
}
