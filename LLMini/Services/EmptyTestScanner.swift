import Foundation

/// Finds test functions whose source contains no recognized check.
enum EmptyTestScanner {
    static let maximumFileBytes = 512 * 1_024

    static func names(in text: String, path: String) -> [String] {
        guard text.utf8.count <= maximumFileBytes else { return [] }
        switch (path as NSString).pathExtension.lowercased() {
        case "swift":
            var lexer = SwiftLexer(bytes: Array(text.utf8))
            guard let tokens = lexer.tokens(), let scopeEnds = closingDelimiters(in: tokens) else { return [] }
            return SwiftSource(tokens: tokens, scopeEnds: scopeEnds).uncheckedTests()
        default: return []
        }
    }

    private enum Token: Equatable {
        case word(String)
        case symbol(UInt8)
        case literal

        var word: String? {
            if case .word(let name) = self { return name }
            return nil
        }
    }

    private static func closingDelimiters(in tokens: [Token]) -> [Int]? {
        var ends = Array(repeating: -1, count: tokens.count)
        var stack: [(Int, UInt8)] = []
        for (index, token) in tokens.enumerated() {
            switch token {
            case .symbol(40): stack.append((index, 41)) // ( )
            case .symbol(91): stack.append((index, 93)) // [ ]
            case .symbol(123): stack.append((index, 125)) // { }
            case .symbol(41), .symbol(93), .symbol(125):
                guard let (opening, closing) = stack.popLast(), token == .symbol(closing) else { return nil }
                ends[opening] = index
            default: break
            }
        }
        return stack.isEmpty ? ends : nil
    }

    private struct SwiftSource {
        let tokens: [Token]
        let scopeEnds: [Int]

        private static let typeKeywords: Set<String> = ["struct", "class", "enum", "actor", "extension", "protocol"]
        private static let declarations: Set<String> = typeKeywords.union([
            "func", "import", "let", "var", "init", "deinit", "subscript", "typealias", "associatedtype", "macro",
        ])
        private static let checks: Set<String> = [
            "#expect", "#require", "XCTFail", "XCTUnwrap", "XCTExpectFailure", "withKnownIssue", "measure",
            "fatalError", "precondition", "assertionFailure",
        ]
        private static let checkingPrefixes = ["assert", "expect", "verify", "check", "require", "validate", "should"]

        func uncheckedTests() -> [String] {
            var importsXCTest = false
            var checkingFunctions: Set<String> = []
            var candidates: [(name: String, attributed: Bool, calls: Set<String>)] = []
            // Only the file scope and type scopes declare discoverable tests.
            // Function bodies and other blocks are consumed as whole ranges.
            var disabledTypes: [Bool] = []
            var isTest = false, disabled = false
            var index = 0
            while index < tokens.count {
                let token = tokens[index]
                if token == .symbol(125) {
                    if !disabledTypes.isEmpty { disabledTypes.removeLast() }
                    isTest = false; disabled = false
                } else if let word = token.word, word.hasPrefix("@") {
                    if word == "@Test" { isTest = true }
                    if tokenAt(index + 1) == .symbol(40) {
                        let end = scopeEnds[index + 1]
                        if word == "@Test" || word == "@Suite" {
                            disabled = disabled || (index + 2..<end).contains {
                                tokens[$0] == .symbol(46) && tokenAt($0 + 1) == .word("disabled")
                                    && tokenAt($0 + 2) == .symbol(40)
                            }
                        }
                        index = end
                    }
                } else if let word = token.word, Self.typeKeywords.contains(word),
                          let name = tokenAt(index + 1)?.word, !Self.declarations.contains(name),
                          let body = bodyStart(after: index + 2) {
                    disabledTypes.append(disabled || disabledTypes.last == true)
                    index = body
                    isTest = false; disabled = false
                } else if token == .word("func") {
                    if let name = tokenAt(index + 1)?.word, let parameters = parameterStart(after: index + 2),
                       let body = bodyStart(after: scopeEnds[parameters] + 1) {
                        let isCandidate = !disabled && disabledTypes.last != true
                            && (isTest || (!disabledTypes.isEmpty && name.hasPrefix("test")))
                        let end = scopeEnds[body]
                        let evidence = checks(in: (body + 1)..<end, collectCalls: isCandidate)
                        if evidence.hasCheck {
                            checkingFunctions.insert(name)
                        } else if isCandidate {
                            candidates.append((name, isTest, evidence.calls))
                        }
                        index = end
                    } else {
                        // A requirement in a protocol or a declaration without a body.
                        if let parameters = parameterStart(after: index + 2) { index = scopeEnds[parameters] }
                    }
                    isTest = false; disabled = false
                } else if let word = token.word, Self.declarations.contains(word), word != "class" {
                    if word == "import", tokenAt(index + 1) == .word("XCTest") { importsXCTest = true }
                    isTest = false; disabled = false
                } else if scopeEnds[index] >= 0 {
                    index = scopeEnds[index]
                    isTest = false; disabled = false
                } else if token == .symbol(59) {
                    isTest = false; disabled = false
                }
                index += 1
            }
            return candidates.compactMap { candidate in
                guard importsXCTest || candidate.attributed, !candidate.calls.contains(where: checkingFunctions.contains)
                else { return nil }
                return candidate.name
            }
        }

        private func tokenAt(_ index: Int) -> Token? {
            index < tokens.count ? tokens[index] : nil
        }

        private func parameterStart(after start: Int) -> Int? {
            if tokenAt(start) == .symbol(40) { return start }
            guard tokenAt(start) == .symbol(60) else { return nil }
            var depth = 0
            for index in start..<tokens.count {
                switch tokens[index] {
                case .symbol(60): depth += 1
                case .symbol(62):
                    depth -= 1
                    if depth == 0 { return tokenAt(index + 1) == .symbol(40) ? index + 1 : nil }
                case .symbol(123), .symbol(125), .symbol(59), .word("func"): return nil
                default: break
                }
            }
            return nil
        }

        private func bodyStart(after start: Int) -> Int? {
            var index = start
            while index < tokens.count {
                let token = tokens[index]
                if token == .symbol(123) { return index }
                if token == .symbol(125) || token == .symbol(59) { return nil }
                if let word = token.word, word.hasPrefix("@") || Self.declarations.contains(word) { return nil }
                index = scopeEnds[index] >= 0 ? scopeEnds[index] + 1 : index + 1
            }
            return nil
        }

        private func checks(in body: Range<Int>, collectCalls: Bool) -> (hasCheck: Bool, calls: Set<String>) {
            var calls: Set<String> = []
            for index in body {
                guard let word = tokens[index].word else { continue }
                let next = tokenAt(index + 1)
                if Self.checks.contains(word) || word.hasPrefix("XCTAssert")
                    || (word == "try" && next != .symbol(63))
                    || (word == "Issue" && next == .symbol(46) && tokenAt(index + 2) == .word("record")) {
                    return (true, [])
                }
                let optionalCall = (next == .symbol(63) || next == .symbol(33)) && tokenAt(index + 2) == .symbol(40)
                guard (next == .symbol(40) || next == .symbol(123) || optionalCall),
                      tokens[index - 1] != .word("func") else { continue }
                if word == "confirmation" || Self.checkingPrefixes.contains(where: word.lowercased().hasPrefix) {
                    return (true, [])
                }
                if collectCalls { calls.insert(word) }
            }
            return (false, calls)
        }
    }

    private struct SwiftLexer {
        let bytes: [UInt8]
        private var index = 0

        init(bytes: [UInt8]) { self.bytes = bytes }

        private enum StringMode {
            case literal(quotes: Int, hashes: Int)
            case interpolation(parentheses: Int)
        }

        mutating func tokens() -> [Token]? {
            var tokens: [Token] = []
            while index < bytes.count {
                let byte = bytes[index]
                let start = index
                switch byte {
                case 0...32: index += 1
                case 47:
                    if !skipComment() {
                        if index != start { return nil }
                        index += 1
                        tokens.append(.symbol(byte))
                    }
                case 34, 35: // " or #
                    let hashes = consumeHashes()
                    if byteAt(index) == 34 {
                        guard skipString(hashes: hashes) else { return nil }
                        tokens.append(.literal)
                    } else if hashes == 1, isWord(byteAt(index)) {
                        tokens.append(word(from: start))
                    } else {
                        tokens.append(.symbol(byte))
                    }
                case 64: // @
                    index += 1
                    tokens.append(word(from: start))
                case 96: // backtick-quoted identifier
                    index += 1
                    let name = word(from: index)
                    guard index > start + 1, byteAt(index) == 96 else { return nil }
                    tokens.append(name)
                    index += 1
                default:
                    if isWord(byte) { tokens.append(word(from: start)) }
                    else { tokens.append(.symbol(byte)); index += 1 }
                }
            }
            return tokens
        }

        private mutating func word(from start: Int) -> Token {
            while isWord(byteAt(index)) { index += 1 }
            return .word(String(decoding: bytes[start..<index], as: UTF8.self))
        }

        private func byteAt(_ position: Int) -> UInt8 {
            position < bytes.count ? bytes[position] : 0
        }

        private func isWord(_ byte: UInt8) -> Bool {
            switch byte {
            case 48...57, 65...90, 95, 97...122, 128...255: return true
            default: return false
            }
        }

        private mutating func consumeHashes() -> Int {
            let start = index
            while byteAt(index) == 35 { index += 1 }
            return index - start
        }

        /// True after consuming a complete comment. An incomplete block comment
        /// leaves the cursor at EOF so the caller can reject the source.
        private mutating func skipComment() -> Bool {
            switch byteAt(index + 1) {
            case 47:
                index += 2
                while index < bytes.count, byteAt(index) != 10, byteAt(index) != 13 { index += 1 }
                return true
            case 42:
                index += 2
                var depth = 1
                while index < bytes.count {
                    if byteAt(index) == 47, byteAt(index + 1) == 42 {
                        depth += 1; index += 2
                    } else if byteAt(index) == 42, byteAt(index + 1) == 47 {
                        depth -= 1; index += 2
                        if depth == 0 { return true }
                    } else { index += 1 }
                }
                return false
            default: return false
            }
        }

        private mutating func openingString(hashes: Int) -> StringMode {
            let quotes = byteAt(index + 1) == 34 && byteAt(index + 2) == 34 ? 3 : 1
            index += quotes
            return .literal(quotes: quotes, hashes: hashes)
        }

        private mutating func skipString(hashes: Int) -> Bool {
            var stack = [openingString(hashes: hashes)]
            while index < bytes.count, let mode = stack.last {
                switch mode {
                case .literal(let quotes, let hashes):
                    let byte = bytes[index]
                    if byte == 34 {
                        index += 1
                        if quotes == 3 {
                            guard byteAt(index) == 34, byteAt(index + 1) == 34 else { continue }
                            index += 2
                        }
                        if hashes == 0 || consumeHashes() == hashes { stack.removeLast() }
                    } else if byte == 92 {
                        index += 1
                        if hashes > 0, consumeHashes() != hashes { continue }
                        if byteAt(index) == 40 { stack.append(.interpolation(parentheses: 1)) }
                        index += 1
                    } else if quotes == 1 && (byte == 10 || byte == 13) {
                        return false
                    } else { index += 1 }
                case .interpolation(let parentheses):
                    let byte = bytes[index]
                    switch byte {
                    case 34, 35:
                        let nestedHashes = consumeHashes()
                        if byteAt(index) == 34 { stack.append(openingString(hashes: nestedHashes)) }
                    case 40:
                        stack[stack.count - 1] = .interpolation(parentheses: parentheses + 1)
                        index += 1
                    case 41:
                        if parentheses == 1 { stack.removeLast() }
                        else { stack[stack.count - 1] = .interpolation(parentheses: parentheses - 1) }
                        index += 1
                    case 47:
                        let start = index
                        if !skipComment(), index == start { index += 1 }
                    default: index += 1
                    }
                }
            }
            return stack.isEmpty
        }
    }
}

/// Bounded evidence from the files a run changed, using their current source.
struct EmptyTestReport: Sendable {
    private let files: [(path: String, names: [String])]
    let count: Int

    static func scan(paths: [String], in workspace: WorkspacePathPolicy) -> Self? {
        let paths = Set(paths.filter { path in
            (path as NSString).pathExtension.lowercased() == "swift" && FailedTestRunRecord.isTestPath(path)
        }).sorted()
        let files = paths.prefix(20).compactMap { path -> (String, [String])? in
            guard let read = try? workspace.readFile(at: path, maximumBytes: EmptyTestScanner.maximumFileBytes),
                  !read.isTruncated, let source = String(data: read.data, encoding: .utf8) else { return nil }
            let names = EmptyTestScanner.names(in: source, path: path)
            return names.isEmpty ? nil : (path, names)
        }
        guard !files.isEmpty else { return nil }
        return Self(files: files, count: files.reduce(0) { $0 + $1.1.count })
    }

    var note: String {
        var remaining = 12
        var groups: [String] = []
        for (path, names) in files {
            guard remaining > 0 else { break }
            let shown = names.prefix(remaining).map { AgentToolbox.boundedUTF8($0, maximumBytes: 80) }
            remaining -= shown.count
            let more = files.count == 1 && names.count > shown.count ? " (+\(names.count - shown.count) more)" : ""
            groups.append(shown.joined(separator: ", ") + more + " in " + AgentToolbox.boundedUTF8(path, maximumBytes: 160))
        }
        let omitted = count - (12 - remaining)
        let more = files.count > 1 && omitted > 0 ? " (+\(omitted) more)" : ""
        return "\(count) of the test functions written in this run contain no assertion, so they pass with any code: "
            + groups.joined(separator: " and ") + more
            + ". Put the value the task requires into each (#expect(actual == expected)), then run the tests again."
    }
}
