import Foundation

struct GitStatusPresentation: Equatable, Sendable {
    struct Branch: Equatable, Sendable {
        var objectID: String?
        var head: String?
        var upstream: String?
        var ahead: Int?
        var behind: Int?

        var displayName: String {
            if let head, head != "(detached)" { return head }
            if let objectID, objectID != "(initial)" {
                return "Detached at \(objectID.prefix(8))"
            }
            return "Detached HEAD"
        }
    }

    struct Change: Identifiable, Equatable, Sendable {
        enum Kind: String, Equatable, Sendable {
            case ordinary
            case renamed
            case unmerged
            case untrackedFile
            case untrackedDirectory
            case ignored
        }

        let kind: Kind
        let path: String
        let originalPath: String?
        let indexStatus: Character?
        let workTreeStatus: Character?

        var id: String {
            "\(kind.rawValue):\(originalPath ?? ""):\(path):\(indexStatus.map(String.init) ?? ""):\(workTreeStatus.map(String.init) ?? "")"
        }

        var hasStagedChanges: Bool { Self.isChange(indexStatus) }
        var hasWorkingChanges: Bool { Self.isChange(workTreeStatus) }
        var isDeleted: Bool { indexStatus == "D" || workTreeStatus == "D" }

        private static func isChange(_ code: Character?) -> Bool {
            guard let code else { return false }
            return code != "." && code != " "
        }
    }

    var branch = Branch()
    var changes: [Change] = []
    var unparsedRecordCount = 0

    var hasUnparsedRecords: Bool { unparsedRecordCount > 0 }
    var isClean: Bool {
        changes.allSatisfy { $0.kind == .ignored } && !hasUnparsedRecords
    }

    static func parse(_ raw: String) -> GitStatusPresentation {
        var result = GitStatusPresentation()
        let fields = raw.components(separatedBy: "\0")
        var index = 0

        while index < fields.count {
            var field = fields[index]
            index += 1
            guard !field.isEmpty else { continue }

            // Git may terminate porcelain-v2 headers with either LF or NUL.
            // Peel only leading header lines so newlines inside a -z path are
            // never mistaken for record boundaries.
            while field.hasPrefix("# ") {
                if let newline = field.firstIndex(of: "\n") {
                    parseHeader(String(field[..<newline]), into: &result.branch)
                    field = String(field[field.index(after: newline)...])
                    if field.isEmpty { break }
                } else {
                    parseHeader(field, into: &result.branch)
                    field = ""
                    break
                }
            }
            guard !field.isEmpty else { continue }

            switch field.first {
            case "1":
                guard let change = parseOrdinary(field) else {
                    result.unparsedRecordCount += 1
                    continue
                }
                result.changes.append(change)
            case "2":
                guard let originalPath = fields[safe: index],
                      !originalPath.isEmpty,
                      let change = parseRenamed(field, originalPath: originalPath)
                else {
                    result.unparsedRecordCount += 1
                    continue
                }
                index += 1
                result.changes.append(change)
            case "u":
                guard let change = parseUnmerged(field) else {
                    result.unparsedRecordCount += 1
                    continue
                }
                result.changes.append(change)
            case "?":
                guard field.hasPrefix("? "), field.count > 2 else {
                    result.unparsedRecordCount += 1
                    continue
                }
                let path = String(field.dropFirst(2))
                result.changes.append(Change(
                    kind: path.hasSuffix("/") ? .untrackedDirectory : .untrackedFile,
                    path: path,
                    originalPath: nil,
                    indexStatus: nil,
                    workTreeStatus: "?"
                ))
            case "!":
                guard field.hasPrefix("! "), field.count > 2 else {
                    result.unparsedRecordCount += 1
                    continue
                }
                result.changes.append(Change(
                    kind: .ignored,
                    path: String(field.dropFirst(2)),
                    originalPath: nil,
                    indexStatus: nil,
                    workTreeStatus: nil
                ))
            case "#":
                // Unknown optional porcelain-v2 headers are forward-compatible.
                continue
            default:
                result.unparsedRecordCount += 1
            }
        }
        return result
    }

    private static func parseHeader(_ line: String, into branch: inout Branch) {
        if line.hasPrefix("# branch.oid ") {
            branch.objectID = String(line.dropFirst("# branch.oid ".count))
        } else if line.hasPrefix("# branch.head ") {
            branch.head = String(line.dropFirst("# branch.head ".count))
        } else if line.hasPrefix("# branch.upstream ") {
            branch.upstream = String(line.dropFirst("# branch.upstream ".count))
        } else if line.hasPrefix("# branch.ab ") {
            let values = line.dropFirst("# branch.ab ".count).split(separator: " ")
            for value in values {
                if value.hasPrefix("+") { branch.ahead = Int(value.dropFirst()) }
                if value.hasPrefix("-") { branch.behind = Int(value.dropFirst()) }
            }
        }
    }

    private static func parseOrdinary(_ field: String) -> Change? {
        let parts = field.split(separator: " ", maxSplits: 8, omittingEmptySubsequences: true)
        guard parts.count == 9, parts[0] == "1",
              let statuses = statuses(String(parts[1]))
        else { return nil }
        return Change(
            kind: .ordinary,
            path: String(parts[8]),
            originalPath: nil,
            indexStatus: statuses.0,
            workTreeStatus: statuses.1
        )
    }

    private static func parseRenamed(_ field: String, originalPath: String) -> Change? {
        let parts = field.split(separator: " ", maxSplits: 9, omittingEmptySubsequences: true)
        guard parts.count == 10, parts[0] == "2",
              let statuses = statuses(String(parts[1]))
        else { return nil }
        return Change(
            kind: .renamed,
            path: String(parts[9]),
            originalPath: originalPath,
            indexStatus: statuses.0,
            workTreeStatus: statuses.1
        )
    }

    private static func parseUnmerged(_ field: String) -> Change? {
        let parts = field.split(separator: " ", maxSplits: 10, omittingEmptySubsequences: true)
        guard parts.count == 11, parts[0] == "u",
              let statuses = statuses(String(parts[1]))
        else { return nil }
        return Change(
            kind: .unmerged,
            path: String(parts[10]),
            originalPath: nil,
            indexStatus: statuses.0,
            workTreeStatus: statuses.1
        )
    }

    private static func statuses(_ value: String) -> (Character, Character)? {
        let characters = Array(value)
        guard characters.count == 2 else { return nil }
        return (characters[0], characters[1])
    }
}

private extension Array {
    subscript(safe index: Index) -> Element? {
        indices.contains(index) ? self[index] : nil
    }
}
