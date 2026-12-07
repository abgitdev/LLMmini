import Foundation
import CoreFoundation
import Jinja

/// Renders a model's own chat template from its source text, with the same
/// Jinja engine and options as `applyChatTemplate`. GGUF packages carry their
/// template inside the weights file; rendering it here gives them the model's
/// native tool format, preserving the model's published protocol.
public enum ChatTemplateRenderer {
    /// Foundation JSON uses NSNull; Swift callers can also supply boxed
    /// optionals. Convert recursively before Jinja's generic initializer,
    /// retaining actual nulls for `is none`, defaults, unions and `tojson`.
    public static func value(any value: Any?) throws -> Jinja.Value {
        guard let value else { return .null }
        if value is NSNull { return .null }
        if let optional = value as? any OptionalTemplateValue {
            return try self.value(any: optional.templateValue)
        }
        if let array = value as? [Any?] {
            return .array(try array.map { try self.value(any: $0) })
        }
        if let dictionary = value as? [String: Any?] {
            var fields = OrderedDictionary<String, Jinja.Value>()
            for key in dictionary.keys.sorted() {
                fields[key] = try self.value(any: dictionary[key]!)
            }
            return .object(fields)
        }
        // NSNumber's boolean also casts to Int, which Jinja checks first.
        if let number = value as? NSNumber, CFGetTypeID(number) == CFBooleanGetTypeID() {
            return .boolean(number.boolValue)
        }
        if let number = value as? NSNumber, !number.doubleValue.isFinite {
            throw JinjaError.runtime("Non-finite number cannot be represented in template JSON")
        }
        return try Value(any: value)
    }

    /// The key under which a tool call's `function` lists its argument names
    /// in the order the model wrote them.
    public static let argumentOrderKey = "argumentOrder"

    /// A chat message. Exactly like `value(any:)`, except that the arguments
    /// of a tool call whose `function` carries `argumentOrderKey` keep that
    /// order; the key itself never reaches the template. A call without it,
    /// and every other object, keeps alphabetical keys.
    public static func message(any message: Any?) throws -> Jinja.Value {
        guard let message = message as? [String: Any?],
              let calls = (message["tool_calls"] ?? nil) as? [Any?]
        else { return try value(any: message) }
        var fields = OrderedDictionary<String, Jinja.Value>()
        for key in message.keys.sorted() {
            fields[key] = key == "tool_calls"
                ? .array(try calls.map(toolCall)) : try value(any: message[key]!)
        }
        return .object(fields)
    }

    private static func toolCall(_ call: Any?) throws -> Jinja.Value {
        guard let call = call as? [String: Any?],
              let function = (call["function"] ?? nil) as? [String: Any?],
              function[argumentOrderKey] != nil
        else { return try value(any: call) }
        var functionFields = OrderedDictionary<String, Jinja.Value>()
        for key in function.keys.sorted() where key != argumentOrderKey {
            if key == "arguments", let arguments = function[key]! as? [String: Any?] {
                let order = (function[argumentOrderKey] ?? nil) as? [String] ?? []
                var ordered = OrderedDictionary<String, Jinja.Value>()
                for name in order where ordered[name] == nil {
                    if let argument = arguments[name] { ordered[name] = try value(any: argument) }
                }
                // A name the list does not mention keeps its alphabetical place after it.
                for name in arguments.keys.sorted() where ordered[name] == nil {
                    ordered[name] = try value(any: arguments[name]!)
                }
                functionFields[key] = .object(ordered)
            } else {
                functionFields[key] = try value(any: function[key]!)
            }
        }
        var fields = OrderedDictionary<String, Jinja.Value>()
        for key in call.keys.sorted() {
            fields[key] = key == "function" ? .object(functionFields) : try value(any: call[key]!)
        }
        return .object(fields)
    }

    public static func render(template: String, context: [String: Any]) throws -> String {
        let compiled = try Template(TemplateKeywordVariables.rewritten(template), with: .init(lstripBlocks: true, trimBlocks: true))
        var values: [String: Jinja.Value] = [:]
        for (key, value) in context {
            if key == "messages", let messages = value as? [Any?] {
                values[key] = .array(try messages.map { try message(any: $0) })
            } else {
                values[key] = try self.value(any: value)
            }
        }
        ToolSchemaRendering.install(in: &values)
        return try compiled.render(values)
    }
}

private protocol OptionalTemplateValue {
    var templateValue: Any? { get }
}

extension Optional: OptionalTemplateValue {
    fileprivate var templateValue: Any? { map { $0 as Any } }
}

/// swift-jinja 2.x lexes the tag names `call`, `filter`, `generation` and `macro`
/// as keywords (fixed in 3.3.0), so a template that binds one as a variable, as in
/// `{% for call in … %}`, fails to parse although Jinja2 accepts it. Renaming only
/// that variable, in code outside strings, to a name the template lacks keeps its output.
public enum TemplateKeywordVariables {
    static let names: Set<String> = ["call", "filter", "generation", "macro"]

    public static func rewritten(_ source: String) -> String {
        let bytes = Array(source.utf8)
        var bound = Set<String>()
        scan(bytes) { tag, words in
            guard tag, let first = words.first?.name else { return }
            if first == "for" {
                for word in words.dropFirst() {
                    if word.name == "in" { break }
                    if names.contains(word.name) { bound.insert(word.name) }
                }
            } else if first == "set", words.count > 1, names.contains(words[1].name) {
                bound.insert(words[1].name)
            }
        }
        guard !bound.isEmpty else { return source }
        var replacement: [String: [UInt8]] = [:]
        for name in bound {
            var candidate = name + "_var"
            while source.contains(candidate) { candidate += "_" }
            replacement[name] = Array(candidate.utf8)
        }
        var edits: [(range: Range<Int>, with: [UInt8])] = []
        scan(bytes) { tag, words in
            for (index, word) in words.enumerated() where word.isVariable && bound.contains(word.name) {
                if tag && index == 0 { continue }
                edits.append((word.range, replacement[word.name]!))
            }
        }
        var result = bytes
        for edit in edits.reversed() { result.replaceSubrange(edit.range, with: edit.with) }
        return String(decoding: result, as: UTF8.self)
    }

    /// `isVariable` is false for an attribute, a filter or test name and a
    /// keyword argument's name.
    private struct Word {
        let name: String
        let range: Range<Int>
        let isVariable: Bool
    }

    /// Calls `region` for each `{{ }}` (tag false) and `{% %}` (tag true) with
    /// its identifiers in order. Comments, text and `{% raw %}` bodies are skipped.
    private static func scan(_ bytes: [UInt8], region: (_ tag: Bool, _ words: [Word]) -> Void) {
        func at(_ index: Int, _ text: String) -> Bool {
            let pattern = Array(text.utf8)
            return index + pattern.count <= bytes.count && Array(bytes[index..<index + pattern.count]) == pattern
        }
        func isStart(_ byte: UInt8) -> Bool { byte == 95 || (65...90).contains(byte) || (97...122).contains(byte) }
        func isPart(_ byte: UInt8) -> Bool { isStart(byte) || (48...57).contains(byte) }
        func isSpace(_ byte: UInt8) -> Bool { [9, 10, 13, 32].contains(byte) }
        var index = 0
        while index < bytes.count {
            if at(index, "{#") {
                var end = index + 2
                while end < bytes.count, !at(end, "#}") { end += 1 }
                index = end + 2
                continue
            }
            guard at(index, "{{") || at(index, "{%") else { index += 1; continue }
            let tag = at(index, "{%")
            let close = tag ? "%}" : "}}"
            var words: [Word] = []
            var position = index + 2
            var depth = 0
            var lastSignificant: UInt8 = 0
            var adjacent: [String] = []
            while position < bytes.count, !at(position, close) {
                let byte = bytes[position]
                if byte == 39 || byte == 34 {
                    position += 1
                    while position < bytes.count, bytes[position] != byte {
                        position += bytes[position] == 92 ? 2 : 1
                    }
                    position += 1
                    lastSignificant = byte
                    adjacent = []
                } else if isStart(byte) {
                    let start = position
                    while position < bytes.count, isPart(bytes[position]) { position += 1 }
                    var next = position
                    while next < bytes.count, isSpace(bytes[next]) { next += 1 }
                    let assigns = next < bytes.count && bytes[next] == 61
                        && !(next + 1 < bytes.count && bytes[next + 1] == 61)
                    let name = String(decoding: bytes[start..<position], as: UTF8.self)
                    let isTestName = adjacent.last == "is" || adjacent.suffix(2) == ["is", "not"]
                    let isVariable = lastSignificant != 46 && lastSignificant != 124 && !isTestName
                        && !(assigns && depth > 0)
                    words.append(Word(name: name, range: start..<position, isVariable: isVariable))
                    lastSignificant = bytes[position - 1]
                    adjacent.append(name)
                } else if (48...57).contains(byte) {
                    while position < bytes.count, isPart(bytes[position]) || bytes[position] == 46 { position += 1 }
                    lastSignificant = byte
                    adjacent = []
                } else {
                    if byte == 40 || byte == 91 || byte == 123 { depth += 1 }
                    if byte == 41 || byte == 93 || byte == 125 { depth -= 1 }
                    if !isSpace(byte) { lastSignificant = byte; adjacent = [] }
                    position += 1
                }
            }
            region(tag, words)
            index = position + 2
            if tag, words.first?.name == "raw" {
                while index < bytes.count {
                    if at(index, "{%") {
                        var probe = index + 2
                        while probe < bytes.count, bytes[probe] == 45 || bytes[probe] == 43 || isSpace(bytes[probe]) { probe += 1 }
                        if at(probe, "endraw") { break }
                    }
                    index += 1
                }
            }
        }
    }
}
