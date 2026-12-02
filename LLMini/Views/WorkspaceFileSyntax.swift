import Foundation

enum WorkspaceFileLanguage: Sendable, Equatable {
    case swift, json, markdown, shell, python, javascript, typescript, yaml, toml, plainText

    static func detect(path: String) -> Self {
        let name = (path as NSString).lastPathComponent.lowercased()
        if [".bashrc", ".bash_profile", ".zshrc", ".zprofile", ".profile"].contains(name) {
            return .shell
        }
        switch (name as NSString).pathExtension {
        case "swift": return .swift
        case "json", "jsonc", "jsonl": return .json
        case "md", "markdown", "mdown": return .markdown
        case "sh", "bash", "zsh", "fish": return .shell
        case "py", "pyw", "pyi": return .python
        case "js", "jsx", "mjs", "cjs": return .javascript
        case "ts", "tsx", "mts", "cts": return .typescript
        case "yaml", "yml": return .yaml
        case "toml": return .toml
        default: return .plainText
        }
    }
}

struct WorkspaceFileToken: Sendable, Equatable {
    enum Kind: Sendable, Equatable {
        case keyword, type, function, member, string, comment, number, diffAdded, diffRemoved, diffHeader
    }

    let range: NSRange
    let kind: Kind
}

enum WorkspaceFileSyntax {
    // The reader has a smaller byte limit. Keep colouring bounded independently
    // so a future reader change cannot create millions of text-storage edits.
    static let maximumUTF16Count = 1_048_576
    static let maximumTokenCount = maximumUTF16Count

    static func tokens(in text: String, language: WorkspaceFileLanguage) -> [WorkspaceFileToken] {
        guard language != .plainText, !Task.isCancelled else { return [] }
        let units = Array(text.utf16.prefix(maximumUTF16Count))
        let keywords = keywords(for: language)
        let slashComments = [WorkspaceFileLanguage.swift, .javascript, .typescript, .json].contains(language)
        let hashComments = [WorkspaceFileLanguage.shell, .python, .yaml, .toml].contains(language)
        var result: [WorkspaceFileToken] = []
        var offset = 0
        var nextCancellationCheck = 0

        func cancelled(at position: Int) -> Bool {
            guard position >= nextCancellationCheck else { return false }
            nextCancellationCheck = position + 1_024
            return Task.isCancelled
        }

        func matches(_ sequence: [UInt16], at position: Int) -> Bool {
            guard position + sequence.count <= units.count else { return false }
            return units[position..<(position + sequence.count)].elementsEqual(sequence)
        }

        while offset < units.count, result.count < maximumTokenCount {
            if cancelled(at: offset) { return [] }
            let start = offset
            let unit = units[offset]
            var kind: WorkspaceFileToken.Kind?

            if (slashComments && matches([47, 47], at: offset)) || (hashComments && unit == 35) {
                kind = .comment
                while offset < units.count, !isNewline(units[offset]) {
                    if cancelled(at: offset) { return [] }
                    offset += 1
                }
            } else if slashComments && matches([47, 42], at: offset) {
                kind = .comment
                offset += 2
                var depth = 1
                while offset < units.count, depth > 0 {
                    if cancelled(at: offset) { return [] }
                    if matches([42, 47], at: offset) {
                        depth -= 1
                        offset += 2
                    } else if language == .swift && matches([47, 42], at: offset) {
                        depth += 1
                        offset += 2
                    } else {
                        offset += 1
                    }
                }
            } else if language == .markdown && matches([60, 33, 45, 45], at: offset) {
                kind = .comment
                offset += 4
                while offset < units.count {
                    if cancelled(at: offset) { return [] }
                    if matches([45, 45, 62], at: offset) {
                        offset += 3
                        break
                    }
                    offset += 1
                }
            } else if language == .markdown && unit == 35 && (offset == 0 || isNewline(units[offset - 1])) {
                kind = .keyword
                while offset < units.count, !isNewline(units[offset]) {
                    if cancelled(at: offset) { return [] }
                    offset += 1
                }
            } else if isQuote(unit, language: language) {
                kind = .string
                let triple = [WorkspaceFileLanguage.swift, .python, .toml, .markdown].contains(language)
                    && matches([unit, unit, unit], at: offset)
                let delimiter: [UInt16] = triple ? [unit, unit, unit] : [unit]
                let multiline = triple || unit == 96 || language == .shell
                offset += delimiter.count
                while offset < units.count {
                    if cancelled(at: offset) { return [] }
                    if matches(delimiter, at: offset) {
                        offset += delimiter.count
                        break
                    }
                    if !multiline && isNewline(units[offset]) { break }
                    if units[offset] == 92 && language != .markdown {
                        offset = min(offset + 2, units.count)
                    } else {
                        offset += 1
                    }
                }
            } else if isDigit(unit) {
                kind = .number
                offset += 1
                while offset < units.count, isDigit(units[offset]) || units[offset] == 95 {
                    if cancelled(at: offset) { return [] }
                    offset += 1
                }
                if offset + 1 < units.count, units[offset] == 46, isDigit(units[offset + 1]) {
                    offset += 1
                    while offset < units.count, isDigit(units[offset]) || units[offset] == 95 {
                        if cancelled(at: offset) { return [] }
                        offset += 1
                    }
                }
                if offset < units.count, units[offset] == 69 || units[offset] == 101 {
                    var exponent = offset + 1
                    if exponent < units.count, units[exponent] == 43 || units[exponent] == 45 { exponent += 1 }
                    if exponent < units.count, isDigit(units[exponent]) {
                        offset = exponent + 1
                        while offset < units.count, isDigit(units[offset]) {
                            if cancelled(at: offset) { return [] }
                            offset += 1
                        }
                    }
                }
            } else if isIdentifierStart(unit) {
                offset += 1
                while offset < units.count, isIdentifierStart(units[offset]) || isDigit(units[offset]) {
                    if cancelled(at: offset) { return [] }
                    offset += 1
                }
                // Keywords are short ASCII words; avoid allocating an enormous
                // string for a generated identifier or an unbroken data line.
                if offset - start <= 24,
                   keywords.contains(String(decoding: units[start..<offset], as: UTF16.self)) {
                    kind = .keyword
                } else if [WorkspaceFileLanguage.swift, .shell, .python, .javascript, .typescript].contains(language) {
                    var next = offset
                    while next < units.count, units[next] == 32 || units[next] == 9 { next += 1 }
                    if (65...90).contains(unit) { kind = .type }
                    else if next < units.count, units[next] == 40 { kind = .function }
                    else if start > 0, units[start - 1] == 46 { kind = .member }
                }
            } else {
                offset += 1
            }

            if let kind {
                result.append(WorkspaceFileToken(range: NSRange(location: start, length: offset - start), kind: kind))
            }
        }
        return Task.isCancelled ? [] : result
    }

    private static func isDigit(_ unit: UInt16) -> Bool { (48...57).contains(unit) }
    private static func isNewline(_ unit: UInt16) -> Bool { unit == 10 || unit == 13 }
    private static func isIdentifierStart(_ unit: UInt16) -> Bool {
        (65...90).contains(unit) || (97...122).contains(unit) || unit == 95 || unit == 36 || unit >= 128
    }

    private static func isQuote(_ unit: UInt16, language: WorkspaceFileLanguage) -> Bool {
        switch language {
        case .markdown: return unit == 96
        case .swift, .json: return unit == 34
        case .javascript, .typescript: return unit == 34 || unit == 39 || unit == 96
        default: return unit == 34 || unit == 39
        }
    }

    private static func keywords(for language: WorkspaceFileLanguage) -> Set<String> {
        switch language {
        case .swift:
            return ["actor", "as", "associatedtype", "async", "await", "break", "case", "catch", "class", "continue",
                    "default", "defer", "deinit", "do", "else", "enum", "extension", "false", "fileprivate", "for",
                    "func", "guard", "if", "import", "in", "init", "inout", "internal", "is", "let", "nil",
                    "nonisolated", "open", "private", "protocol", "public", "rethrows", "return", "self", "Self",
                    "some", "static", "struct", "super", "switch", "throw", "throws", "true", "try", "typealias",
                    "var", "weak", "where", "while"]
        case .javascript, .typescript:
            return ["as", "async", "await", "break", "case", "catch", "class", "const", "continue", "debugger",
                    "declare", "default", "delete", "do", "else", "enum", "export", "extends", "false", "finally",
                    "for", "from", "function", "if", "implements", "import", "in", "instanceof", "interface",
                    "let", "new", "null", "of", "private", "protected", "public", "readonly", "return", "static",
                    "super", "switch", "this", "throw", "true", "try", "type", "typeof", "undefined", "var",
                    "void", "while", "yield"]
        case .python:
            return ["and", "as", "assert", "async", "await", "break", "case", "class", "continue", "def", "del",
                    "elif", "else", "except", "False", "finally", "for", "from", "global", "if", "import", "in",
                    "is", "lambda", "match", "None", "nonlocal", "not", "or", "pass", "raise", "return", "True",
                    "try", "while", "with", "yield"]
        case .shell:
            return ["case", "do", "done", "elif", "else", "esac", "export", "fi", "for", "function", "if", "in",
                    "local", "return", "select", "then", "until", "while"]
        case .json: return ["true", "false", "null"]
        case .yaml: return ["true", "false", "null", "yes", "no", "on", "off"]
        case .toml: return ["true", "false", "inf", "nan"]
        case .markdown, .plainText: return []
        }
    }
}

struct WorkspaceFileLineIndex: Sendable {
    let starts: [Int]
    private let lengths: [Int]
    private let utf16Count: Int

    var lineCount: Int { starts.count }

    init(text: String) {
        let units = Array(text.utf16)
        var starts = [0]
        var lengths: [Int] = []
        var offset = 0
        while offset < units.count {
            if units[offset] == 10 || units[offset] == 13 {
                lengths.append(offset - starts[starts.count - 1])
                if units[offset] == 13, offset + 1 < units.count, units[offset + 1] == 10 { offset += 1 }
                starts.append(offset + 1)
            }
            offset += 1
        }
        lengths.append(units.count - starts[starts.count - 1])
        self.starts = starts
        self.lengths = lengths
        utf16Count = units.count
    }

    /// The range excludes the line ending, including both units of CRLF.
    func range(for line: Int) -> NSRange {
        let index = max(1, min(line, lineCount)) - 1
        return NSRange(location: starts[index], length: lengths[index])
    }

    func line(atUTF16Offset offset: Int) -> Int {
        let offset = max(0, min(offset, utf16Count))
        var lower = 0
        var upper = starts.count
        while lower < upper {
            let middle = lower + (upper - lower) / 2
            if starts[middle] <= offset {
                lower = middle + 1
            } else {
                upper = middle
            }
        }
        return lower
    }
}
