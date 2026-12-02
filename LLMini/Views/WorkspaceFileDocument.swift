import Foundation

struct WorkspaceFileDocument: Sendable {
    static let maximumPreviewBytes = 60_000
    let path: String
    let text: String?
    let isTruncated: Bool
    let lines: WorkspaceFileLineIndex?
    let tokens: [WorkspaceFileToken]
    var fileIdentity: RegularFileIdentity? = nil

    static func read(path: String, policy: WorkspacePathPolicy) throws -> Self {
        try Task.checkCancellation()
        let relativePath = try policy.relativeLabel(path)
        // Keep the actual read descriptor-backed; normalizing a label alone
        // does not validate its components or protect against symlink changes.
        let snapshot = try policy.readFile(
            at: relativePath,
            maximumBytes: Self.maximumPreviewBytes
        )
        try Task.checkCancellation()
        guard let text = decodedText(snapshot.data, isTruncated: snapshot.isTruncated) else {
            return Self(
                path: relativePath,
                text: nil,
                isTruncated: snapshot.isTruncated,
                lines: nil,
                tokens: [],
                fileIdentity: snapshot.identity
            )
        }
        let lines = WorkspaceFileLineIndex(text: text)
        try Task.checkCancellation()
        let tokens = WorkspaceFileSyntax.tokens(
            in: text,
            language: WorkspaceFileLanguage.detect(path: relativePath)
        )
        try Task.checkCancellation()
        return Self(
            path: relativePath,
            text: text,
            isTruncated: snapshot.isTruncated,
            lines: lines,
            tokens: tokens,
            fileIdentity: snapshot.identity
        )
    }

    /// Git can return megabytes. Bound and tokenize its preview on the worker,
    /// then use the same native selectable reader as ordinary files.
    static func diff(path: String, text: String) -> Self {
        let bytes = Data(text.utf8)
        let truncated = bytes.count > Self.maximumPreviewBytes
        let bounded = decodedText(Data(bytes.prefix(Self.maximumPreviewBytes)), isTruncated: truncated) ?? ""
        let lines = WorkspaceFileLineIndex(text: bounded)
        let source = bounded as NSString
        let tokens: [WorkspaceFileToken] = (1...lines.lineCount).compactMap { line in
            let range = lines.range(for: line)
            let value = source.substring(with: range)
            let kind: WorkspaceFileToken.Kind?
            if value.hasPrefix("@@") || value.hasPrefix("+++") || value.hasPrefix("---") { kind = .diffHeader }
            else if value.hasPrefix("+") { kind = .diffAdded }
            else if value.hasPrefix("-") { kind = .diffRemoved }
            else { kind = nil }
            return kind.map { WorkspaceFileToken(range: range, kind: $0) }
        }
        return Self(path: path, text: bounded, isTruncated: truncated, lines: lines, tokens: tokens)
    }

    private static func decodedText(_ data: Data, isTruncated: Bool) -> String? {
        guard !data.contains(0) else { return nil }
        if let text = String(data: data, encoding: .utf8) { return text }
        guard isTruncated else { return nil }

        // A byte-bounded read can end inside one scalar. Only discard a valid
        // incomplete UTF-8 suffix; malformed bytes elsewhere remain binary.
        let tail = Array(data.suffix(4))
        guard let start = tail.lastIndex(where: { $0 & 0xC0 != 0x80 }) else {
            return nil
        }
        let expectedCount: Int
        switch tail[start] {
        case 0xC2...0xDF: expectedCount = 2
        case 0xE0...0xEF: expectedCount = 3
        case 0xF0...0xF4: expectedCount = 4
        default: return nil
        }
        let suffixCount = tail.count - start
        guard suffixCount < expectedCount else { return nil }
        if suffixCount > 1 {
            let second = tail[start + 1]
            switch tail[start] {
            case 0xE0 where second < 0xA0,
                 0xED where second > 0x9F,
                 0xF0 where second < 0x90,
                 0xF4 where second > 0x8F:
                return nil
            default:
                break
            }
        }
        return String(data: data.dropLast(suffixCount), encoding: .utf8)
    }
}
