import Foundation

struct GitPatchSelection: Equatable, Sendable {
    let section: String?
    let diagnostic: String?
}

enum GitPatchSections {
    static let unsafePathDiagnostic = String(localized: "Diff contains a path that could not be decoded safely.")

    static func section(
        for path: String,
        originalPath: String? = nil,
        in patch: String
    ) -> GitPatchSelection {
        guard isBounded(path), originalPath.map(isBounded) ?? true else {
            return GitPatchSelection(section: nil, diagnostic: unsafePathDiagnostic)
        }

        let sections = split(patch)
        var sawUnsafeHeader = false
        for section in sections {
            guard let firstLine = section.split(
                separator: "\n",
                maxSplits: 1,
                omittingEmptySubsequences: false
            ).first else { continue }
            switch paths(in: String(firstLine), knownPath: path, originalPath: originalPath) {
            case .matched:
                return GitPatchSelection(section: section, diagnostic: nil)
            case .unsafe:
                sawUnsafeHeader = true
            case .notMatched:
                break
            }
        }
        return GitPatchSelection(
            section: nil,
            diagnostic: sawUnsafeHeader ? unsafePathDiagnostic : nil
        )
    }

    private enum HeaderMatch {
        case matched
        case notMatched
        case unsafe
    }

    private static func split(_ patch: String) -> [String] {
        var sections: [String] = []
        var current: [Substring] = []
        let lines = patch.split(separator: "\n", omittingEmptySubsequences: false)
        for line in lines {
            if line.hasPrefix("diff --git ") {
                if !current.isEmpty { sections.append(current.joined(separator: "\n")) }
                current = [line]
            } else if !current.isEmpty {
                current.append(line)
            }
        }
        if !current.isEmpty { sections.append(current.joined(separator: "\n")) }
        return sections
    }

    private static func paths(
        in header: String,
        knownPath: String,
        originalPath: String?
    ) -> HeaderMatch {
        guard header.hasPrefix("diff --git ") else { return .notMatched }
        let body = String(header.dropFirst("diff --git ".count))
        let oldPath = originalPath ?? knownPath

        // Exact known-literal comparisons are intentionally tried before
        // tokenization. They make unquoted paths containing spaces unambiguous.
        let literalPairs = [
            "a/\(knownPath) b/\(knownPath)",
            "a/\(oldPath) b/\(knownPath)",
            "a/\(knownPath) b/\(oldPath)",
        ]
        if literalPairs.contains(body) { return .matched }

        guard let pair = decodeHeaderPair(body) else { return .unsafe }
        guard isBounded(pair.0), isBounded(pair.1) else { return .unsafe }
        let candidates = Set([knownPath, oldPath])
        return candidates.contains(pair.0) && candidates.contains(pair.1)
            ? .matched
            : .notMatched
    }

    private static func decodeHeaderPair(_ body: String) -> (String, String)? {
        let bytes = Array(body.utf8)
        guard let first = decodeToken(bytes, from: 0) else { return nil }
        var index = first.next
        guard index < bytes.count, bytes[index] == 0x20 else { return nil }
        while index < bytes.count, bytes[index] == 0x20 { index += 1 }
        guard let second = decodeToken(bytes, from: index), second.next == bytes.count,
              first.value.hasPrefix("a/"), second.value.hasPrefix("b/")
        else { return nil }
        return (
            String(first.value.dropFirst(2)),
            String(second.value.dropFirst(2))
        )
    }

    private static func decodeToken(
        _ bytes: [UInt8],
        from start: Int
    ) -> (value: String, next: Int)? {
        guard start < bytes.count else { return nil }
        if bytes[start] != 0x22 {
            var end = start
            while end < bytes.count, bytes[end] != 0x20 { end += 1 }
            guard let value = String(bytes: bytes[start..<end], encoding: .utf8) else { return nil }
            return (value, end)
        }

        var decoded: [UInt8] = []
        var index = start + 1
        while index < bytes.count {
            let byte = bytes[index]
            if byte == 0x22 {
                guard let value = String(bytes: decoded, encoding: .utf8) else { return nil }
                return (value, index + 1)
            }
            if byte != 0x5C {
                decoded.append(byte)
                index += 1
                continue
            }
            index += 1
            guard index < bytes.count else { return nil }
            switch bytes[index] {
            case 0x5C: decoded.append(0x5C)
            case 0x22: decoded.append(0x22)
            case 0x74: decoded.append(0x09)
            case 0x6E: decoded.append(0x0A)
            case 0x72: decoded.append(0x0D)
            case 0x30...0x37:
                guard index + 2 < bytes.count,
                      (0x30...0x37).contains(bytes[index + 1]),
                      (0x30...0x37).contains(bytes[index + 2])
                else { return nil }
                let value = (Int(bytes[index] - 0x30) << 6)
                    | (Int(bytes[index + 1] - 0x30) << 3)
                    | Int(bytes[index + 2] - 0x30)
                guard value <= 255 else { return nil }
                decoded.append(UInt8(value))
                index += 2
            default:
                return nil
            }
            index += 1
        }
        return nil
    }

    private static func isBounded(_ path: String) -> Bool {
        path.utf8.count <= WorkspacePathPolicy.maximumPathLabelBytes
    }
}
