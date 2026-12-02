// Copyright © 2025 Apple Inc.

import Foundation

/// Parser for Pythonic tool call format: [function_name(arg1='value1', arg2='value2')]
/// Used by LFM2.5 and similar models that output tool calls in Python function call syntax.
/// Reference: LiquidAI LFM2.5 chat template format
///
/// The template writes every call of a turn in one list, `[a(x='v'), b()]`; a string
/// value is single-quoted with `\\`, `\'`, `\n`, `\r` escapes, a list or object is raw
/// JSON and other scalars are Python `str()`. A string-aware scanner reads that back:
/// brackets, commas and `name(` inside quoted strings are text, escapes are decoded in
/// one pass as in a Python string literal, and a call that cannot be read whole is
/// dropped rather than returned with a truncated argument.
public struct PythonicToolCallParser: ToolCallParser, Sendable {
    public let startTag: String?
    public let endTag: String?

    public init(startTag: String? = nil, endTag: String? = nil) {
        self.startTag = startTag
        self.endTag = endTag
    }

    public func parse(content: String, tools: [[String: any Sendable]]?) -> ToolCall? {
        parseAll(content: content, tools: tools).first
    }

    /// Every call of the call list in `content`, in order.
    public func parseAll(content: String, tools: [[String: any Sendable]]?) -> [ToolCall] {
        parseBody(frame(startOfBody(in: content)).body, tools: tools)
    }

    public func parseEOS(_ toolCallBuffer: String, tools: [[String: any Sendable]]?) -> [ToolCall] {
        var body = startOfBody(in: toolCallBuffer)
        var calls: [ToolCall] = []
        while true {
            let current = frame(body, allowPartialEnd: true)
            calls.append(contentsOf: parseBody(current.body, tools: tools))
            guard let startTag, let next = current.trailing.range(of: startTag, options: .literal) else {
                return calls
            }
            body = current.trailing[next.upperBound...]
        }
    }

    private func startOfBody(in content: String) -> Substring {
        if let startTag, let start = content.range(of: startTag, options: .literal) {
            return content[start.upperBound...]
        }
        return content[...]
    }

    private func frame(_ text: Substring, allowPartialEnd: Bool = false) -> (body: String, trailing: Substring) {
        var scanner = PythonicToolCallEndScanner()
        if let endTag, let end = scanner.find(in: text, tag: endTag) {
            return (String(decoding: text.utf8[..<end.lowerBound], as: UTF8.self),
                    text[end.upperBound...])
        }
        if allowPartialEnd, scanner.matchedBytes > 0 {
            return (String(decoding: text.utf8.dropLast(scanner.matchedBytes), as: UTF8.self), "")
        }
        return (String(text), "")
    }

    private func parseBody(_ text: String, tools: [[String: any Sendable]]?) -> [ToolCall] {
        var scanner = PythonicCallScanner(text)
        return scanner.calls().map { call in
            var arguments: [String: any Sendable] = [:]
            var order: [String] = []
            for (key, value) in call.arguments {
                order.append(key)
                arguments[key] = convert(value, key: key, funcName: call.name, tools: tools)
            }
            return ToolCall(function: .init(name: call.name, arguments: arguments, argumentOrder: order))
        }
    }

    private func convert(
        _ value: PythonicCallScanner.Value, key: String, funcName: String,
        tools: [[String: any Sendable]]?
    ) -> any Sendable {
        switch value {
        case .string(let text):
            return convertParameterValue(text, paramName: key, funcName: funcName, tools: tools)
        case .none:
            return NSNull()
        case .bracketed(let text):
            if getParameterType(funcName: funcName, paramName: key, tools: tools) == nil {
                return tryParseJSON(text) ?? text
            }
            return convertParameterValue(text, paramName: key, funcName: funcName, tools: tools)
        case .scalar(let text):
            return convertParameterValue(text, paramName: key, funcName: funcName, tools: tools)
        }
    }
}

/// Reads `[name(key=value, …), …]` (or the same without the outer brackets) over
/// Unicode scalars, so a quote or a line break is never merged into a neighbour.
private struct PythonicCallScanner {
    enum Value {
        case string(String)  // a quoted literal, decoded
        case bracketed(String)  // a balanced `[…]` or `{…}`, as written
        case none  // the literal `None`
        case scalar(String)  // anything else, trimmed: numbers, True, False, …
    }

    struct Call {
        let name: String
        let arguments: [(String, Value)]
    }

    private let s: [Unicode.Scalar]
    private var i = 0

    init(_ text: String) { s = Array(text.unicodeScalars) }

    /// The calls read before the first malformed one.
    mutating func calls() -> [Call] {
        skipSpace()
        let bracketed = peek == "["
        if bracketed { i += 1 }
        var result: [Call] = []
        while true {
            skipSpace()
            if bracketed, peek == "]" {
                i += 1
                skipSpace()
                return peek == nil ? result : []
            }
            guard let call = readCall() else { return result }
            skipSpace()
            if peek == "," {
                result.append(call)
                i += 1
                continue
            }
            if bracketed {
                guard peek == "]" else { return result }
                i += 1
                skipSpace()
            }
            guard peek == nil else { return [] }
            result.append(call)
            return result
        }
    }

    private var peek: Unicode.Scalar? { i < s.count ? s[i] : nil }

    private func isNameScalar(_ c: Unicode.Scalar) -> Bool {
        c == "_" || c.properties.isAlphabetic || c.properties.numericType != nil
    }

    private mutating func skipSpace() {
        while let c = peek, c.properties.isWhitespace { i += 1 }
    }

    /// An identifier; after its first scalar it may also contain `extra`
    /// (MCP tools are exposed as `mcp__<server>__<original>`, and both parts may
    /// carry `-`, the server also `.`).
    private mutating func readName(extra: Set<Unicode.Scalar> = []) -> String? {
        let from = i
        while let c = peek,
            isNameScalar(c) || (i > from && (extra.contains(c) || c.properties.isXIDContinue))
        {
            i += 1
        }
        return i > from ? text(from, i) : nil
    }

    private func text(_ from: Int, _ to: Int) -> String {
        var view = String.UnicodeScalarView()
        view.append(contentsOf: s[from ..< to])
        return String(view)
    }

    private mutating func readCall() -> Call? {
        guard let name = readName(extra: ["-", "."]) else { return nil }
        skipSpace()
        guard peek == "(" else { return nil }
        i += 1
        var arguments: [(String, Value)] = []
        var names: Set<String> = []
        while true {
            skipSpace()
            if peek == ")" {
                i += 1
                return Call(name: name, arguments: arguments)
            }
            guard let key = readName(extra: ["-", "."]), names.insert(key).inserted else { return nil }
            skipSpace()
            guard peek == "=" else { return nil }
            i += 1
            skipSpace()
            guard let value = readValue() else { return nil }
            arguments.append((key, value))
            skipSpace()
            if peek == "," {
                i += 1
            } else if peek != ")" {
                return nil
            }
        }
    }

    private mutating func readValue() -> Value? {
        guard let c = peek else { return nil }
        if c == "'" || c == "\"" { return readString().map { .string($0) } }
        if c == "[" || c == "{" {
            let from = i
            guard skipBalanced() else { return nil }
            return .bracketed(text(from, i))
        }
        // A bare scalar runs to the next top-level `,` or `)`.
        let from = i
        while let c = peek, c != ",", c != ")" {
            if c == "'" || c == "\"" {
                guard readString() != nil else { return nil }
            } else if c == "[" || c == "{" || c == "(" {
                guard skipBalanced() else { return nil }
            } else if c == "]" || c == "}" || c == "=" {
                return nil
            } else {
                i += 1
            }
        }
        guard peek != nil else { return nil }
        let scalar = text(from, i).trimmingCharacters(in: .whitespacesAndNewlines)
        if scalar.isEmpty { return nil }
        return scalar == "None" ? Value.none : .scalar(scalar)
    }

    /// Skips one balanced `[…]`, `{…}` or `(…)`, reading quoted strings inside it.
    private mutating func skipBalanced() -> Bool {
        var closers: [Unicode.Scalar] = []
        repeat {
            guard let c = peek else { return false }
            switch c {
            case "[": closers.append("]"); i += 1
            case "{": closers.append("}"); i += 1
            case "(": closers.append(")"); i += 1
            case "]", "}", ")":
                guard c == closers.popLast() else { return false }
                i += 1
            case "'", "\"":
                guard readString() != nil else { return false }
            default:
                i += 1
            }
        } while !closers.isEmpty
        return true
    }

    /// Reads a quoted (or triple-quoted) literal at the cursor and decodes its escapes.
    /// Nil when the literal is not closed.
    private mutating func readString() -> String? {
        guard let quote = peek else { return nil }
        let triple = i + 2 < s.count && s[i + 1] == quote && s[i + 2] == quote
        i += triple ? 3 : 1
        var out = String.UnicodeScalarView()
        while let c = peek {
            if c == quote {
                if !triple {
                    i += 1
                    return String(out)
                }
                if i + 2 < s.count, s[i + 1] == quote, s[i + 2] == quote {
                    i += 3
                    return String(out)
                }
                out.append(c)
                i += 1
            } else if c == "\\" {
                guard i + 1 < s.count else { return nil }
                i += 1
                decodeEscape(into: &out)
            } else {
                out.append(c)
                i += 1
            }
        }
        return nil
    }

    /// The cursor is on the scalar after a backslash.
    private mutating func decodeEscape(into out: inout String.UnicodeScalarView) {
        let c = s[i]
        i += 1
        switch c {
        case "\\", "'", "\"": out.append(c)
        case "n": out.append("\n")
        case "r": out.append("\r")
        case "t": out.append("\t")
        case "a": out.append("\u{07}")
        case "b": out.append("\u{08}")
        case "f": out.append("\u{0C}")
        case "v": out.append("\u{0B}")
        case "0" ... "7":
            var value = Int(c.value - 48)
            var digits = 1
            while digits < 3, let d = peek, ("0" ... "7").contains(d) {
                value = value * 8 + Int(d.value - 48)
                i += 1
                digits += 1
            }
            out.append(Unicode.Scalar(UInt32(value))!)
        case "x", "u", "U":
            let width = c == "x" ? 2 : c == "u" ? 4 : 8
            if var code = hex(at: i, width) {
                i += width
                // A UTF-16 surrogate pair written as two `\u` escapes is one character.
                if c == "u", (0xD800 ..< 0xDC00).contains(code), i + 5 < s.count, s[i] == "\\",
                    s[i + 1] == "u", let low = hex(at: i + 2, 4), (0xDC00 ..< 0xE000).contains(low)
                {
                    code = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00)
                    i += 6
                }
                if let scalar = Unicode.Scalar(code) {
                    out.append(scalar)
                    return
                }
                i -= width
            }
            out.append("\\")
            out.append(c)
        default:
            // Python keeps an unknown escape such as `\d` as written.
            out.append("\\")
            out.append(c)
        }
    }

    private func hex(at index: Int, _ width: Int) -> UInt32? {
        guard index + width <= s.count else { return nil }
        var value: UInt32 = 0
        for scalar in s[index ..< index + width] {
            guard let digit = Character(scalar).hexDigitValue else { return nil }
            value = value * 16 + UInt32(digit)
        }
        return value
    }
}

/// Matches the LFM2 terminator outside string literals, reading each new chunk once.
struct PythonicToolCallEndScanner {
    private var offset = 0
    private(set) var matchedBytes = 0
    private var quote: UInt8?
    private var openingQuotes = 0
    private var closingQuotes = 0
    private var tripleQuoted = false
    private var escaped = false

    mutating func find(in text: some StringProtocol, tag: String) -> Range<String.Index>? {
        let tagBytes = Array(tag.utf8)
        guard let first = tagBytes.first else { return nil }
        let bytes = text.utf8
        var index = bytes.index(bytes.startIndex, offsetBy: offset)
        while index < bytes.endIndex {
            let byte = bytes[index]
            bytes.formIndex(after: &index)
            offset += 1
            guard scanOutsideString(byte) else {
                matchedBytes = 0
                continue
            }
            if byte == tagBytes[matchedBytes] {
                matchedBytes += 1
            } else {
                matchedBytes = byte == first ? 1 : 0
            }
            if matchedBytes == tagBytes.count {
                let start = bytes.index(index, offsetBy: -matchedBytes)
                self = PythonicToolCallEndScanner()
                return start..<index
            }
        }
        return nil
    }

    private mutating func scanOutsideString(_ byte: UInt8) -> Bool {
        if let quote {
            if openingQuotes > 0 {
                if byte == quote {
                    openingQuotes += 1
                    if openingQuotes == 3 {
                        openingQuotes = 0
                        tripleQuoted = true
                    }
                    return false
                }
                // Two opening quotes alone form an empty literal.
                if openingQuotes == 2 { self.quote = nil }
                openingQuotes = 0
            }
            if self.quote != nil {
                if !escaped, byte == quote {
                    closingQuotes += 1
                    if !tripleQuoted || closingQuotes == 3 {
                        self.quote = nil
                        tripleQuoted = false
                        closingQuotes = 0
                    }
                } else {
                    closingQuotes = 0
                    escaped = !escaped && byte == 0x5C  // backslash
                }
                return false
            }
        }
        if byte == 0x27 || byte == 0x22 {  // single or double quote
            quote = byte
            openingQuotes = 1
            return false
        }
        return true
    }
}
