import Foundation
import Jinja

/// Stable tool schema order at the template boundary. Templates and descriptions
/// stay verbatim; only a schema's `path` property moves ahead of sorted peers.
public enum ToolSchemaRendering {
    public static func install(in context: inout [String: Value]) {
        // Runs after the schema-order filter below, with or without tools.
        defer { JSONKeywordArguments.install(in: &context) }
        guard let tools = context["tools"], case .array(let specs) = tools, !specs.isEmpty else { return }
        let ordered = reorder(tools)
        context["tools"] = ordered
        var roots: [Value] = [ordered]
        var properties: [Value] = []
        func collect(_ value: Value) {
            if case .array(let values) = value { roots.append(value); values.forEach(collect); return }
            guard case .object(let fields) = value else { return }
            roots.append(value)
            for (key, child) in fields {
                if key == "properties" { properties.append(child); roots.append(child) }
                collect(child)
            }
        }
        if case .array(let specs) = ordered { specs.forEach(collect) }
        let schemaRoots = roots, propertyRoots = properties
        context["tojson"] = .function { args, kwargs, env in
            let encoded = try Filters.tojson(args, kwargs: kwargs, env: env)
            guard let value = args.first, schemaRoots.contains(value), case .string(let text) = encoded else { return encoded }
            var json = PropertyOrderJSON(bytes: Array(text.utf8))
            return .string(json.render(pathFirst: propertyRoots.contains(value)))
        }
    }

    private static func reorder(_ value: Value, pathFirst: Bool = false) -> Value {
        switch value {
        case .array(let values): return .array(values.map { reorder($0) })
        case .object(let fields):
            var result = OrderedDictionary<String, Value>()
            let keys = fields.keys.sorted { lhs, rhs in
                if pathFirst, (lhs == "path") != (rhs == "path") { return lhs == "path" }
                return lhs < rhs
            }
            for key in keys { result[key] = reorder(fields[key]!, pathFirst: key == "properties") }
            return .object(result)
        default: return value
        }
    }
}

/// Hugging Face templates pass Python `json.dumps` keywords to `tojson`;
/// Inkling 2 renders `tojson(sort_keys=true, separators=(",", ":"))`.
/// swift-jinja accepts only `indent` and `ensure_ascii` and fails the whole
/// render on any other keyword. Its output already sorts keys and is compact,
/// which is exactly `sort_keys=true` with `(",", ":")`; other separators are
/// applied to that compact text outside JSON strings.
///
/// Such a Python-style call is also rendered the way Hugging Face's `tojson`
/// writes it, `json.dumps(…, ensure_ascii=False)`: UTF-8 text stays as is and
/// `/` is not escaped. The model wrote its own calls that way, so the history
/// it reads back matches what it generated (and the cache can continue it).
/// Plain `tojson` calls keep swift-jinja's output unchanged.
public enum JSONKeywordArguments {
    public static func install(in context: inout [String: Value]) {
        let base: @Sendable ([Value], [String: Value], Environment) throws -> Value
        if case .function(let installed)? = context["tojson"] { base = installed }
        else { base = { try Filters.tojson($0, kwargs: $1, env: $2) } }
        context["tojson"] = .function { args, kwargs, env in
            var kwargs = kwargs
            let pythonCall = kwargs["sort_keys"] != nil || kwargs["separators"] != nil
            kwargs.removeValue(forKey: "sort_keys")
            let separators = kwargs.removeValue(forKey: "separators")
            if pythonCall, kwargs["ensure_ascii"] == nil { kwargs["ensure_ascii"] = .boolean(false) }
            let encoded = try base(args, kwargs, env)
            guard case .string(var text) = encoded else { return encoded }
            if pythonCall { text = unescapedSlashes(text) }
            // An indented rendering keeps swift-jinja's own layout.
            guard let separators, args.count == 1, kwargs["indent"] == nil,
                  case .array(let pair) = separators, pair.count == 2,
                  case .string(let item) = pair[0], case .string(let key) = pair[1],
                  item != "," || key != ":" else { return .string(text) }
            return .string(reseparated(text, item: item, key: key))
        }
    }

    /// `\/` inside JSON strings becomes `/`; every other escape is kept.
    /// Both walkers read Unicode scalars: with raw UTF-8 a quote followed by a
    /// combining mark is one grapheme, which must not hide the quote.
    public static func unescapedSlashes(_ text: String) -> String {
        guard text.contains("\\/") else { return text }
        var result = String.UnicodeScalarView()
        var inString = false, escaped = false
        for scalar in text.unicodeScalars {
            if inString {
                if escaped {
                    escaped = false
                    if scalar != "/" { result.append("\\") }
                    result.append(scalar)
                } else if scalar == "\\" {
                    escaped = true
                } else {
                    if scalar == "\"" { inString = false }
                    result.append(scalar)
                }
            } else {
                if scalar == "\"" { inString = true }
                result.append(scalar)
            }
        }
        return String(result)
    }

    public static func reseparated(_ text: String, item: String, key: String) -> String {
        var result = String.UnicodeScalarView()
        var inString = false, escaped = false
        for scalar in text.unicodeScalars {
            if inString {
                result.append(scalar)
                if escaped { escaped = false } else if scalar == "\\" { escaped = true } else if scalar == "\"" { inString = false }
            } else if scalar == "\"" {
                inString = true; result.append(scalar)
            } else if scalar == "," {
                result.append(contentsOf: item.unicodeScalars)
            } else if scalar == ":" {
                result.append(contentsOf: key.unicodeScalars)
            } else {
                result.append(scalar)
            }
        }
        return String(result)
    }
}

/// Reorder members using their original encoded slices. Keeping separators in
/// their slots preserves Jinja's escaping, indentation and all non-order bytes.
private struct PropertyOrderJSON {
    let bytes: [UInt8]
    var position = 0
    mutating func render(pathFirst: Bool = false) -> String {
        String(decoding: value(pathFirst: pathFirst), as: UTF8.self)
    }
    mutating func whitespace() -> [UInt8] {
        let start = position
        while position < bytes.count, [9, 10, 13, 32].contains(bytes[position]) { position += 1 }
        return Array(bytes[start..<position])
    }
    mutating func string() -> [UInt8] {
        let start = position
        position += 1
        while position < bytes.count {
            let byte = bytes[position]; position += 1
            if byte == 92 { position += 1 }
            else if byte == 34 { break }
        }
        return Array(bytes[start..<position])
    }
    mutating func value(pathFirst: Bool = false) -> [UInt8] {
        guard position < bytes.count else { return [] }
        if bytes[position] == 34 { return string() }
        if bytes[position] == 123 {
            position += 1
            var prefixes: [[UInt8]] = [], members: [(String, [UInt8])] = []
            var prefix = whitespace()
            while position < bytes.count, bytes[position] != 125 {
                let keyBytes = string()
                let key = (try? JSONDecoder().decode(String.self, from: Data(keyBytes))) ?? ""
                var member = keyBytes + whitespace()
                member.append(bytes[position]); position += 1
                member += whitespace(); member += value(pathFirst: key == "properties")
                prefixes.append(prefix); members.append((key, member))
                prefix = whitespace()
                if position < bytes.count, bytes[position] == 44 {
                    prefix.append(44); position += 1; prefix += whitespace()
                }
            }
            if pathFirst, let index = members.firstIndex(where: { $0.0 == "path" }), index > 0 {
                members.insert(members.remove(at: index), at: 0)
            }
            var result: [UInt8] = [123]
            for index in members.indices { result += prefixes[index]; result += members[index].1 }
            result += prefix; result.append(125); position += 1
            return result
        }
        if bytes[position] == 91 {
            position += 1
            var result: [UInt8] = [91]
            result += whitespace()
            while position < bytes.count, bytes[position] != 93 {
                result += value(); result += whitespace()
                if position < bytes.count, bytes[position] == 44 {
                    result.append(44); position += 1; result += whitespace()
                }
            }
            result.append(93); position += 1
            return result
        }
        let start = position
        while position < bytes.count, ![9, 10, 13, 32, 44, 93, 125].contains(bytes[position]) { position += 1 }
        return Array(bytes[start..<position])
    }
}
