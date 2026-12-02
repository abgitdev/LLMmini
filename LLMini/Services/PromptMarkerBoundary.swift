import Foundation
import MLXLMCommon

/// Text the app did not write (tool results, attached documents) is placed in
/// a prompt that is tokenized with special-token parsing. A turn, role or tool
/// marker of any supported template family inside it would become a real
/// control token, so a word joiner is put inside each marker on the way in and
/// removed from exactly those places in a tool call's arguments on the way out.
/// Only complete token spellings count: `<|name|>` and `<｜name｜>` with a
/// 1-64 character name free of whitespace, `<`, `>` and bars, Gemma 4's
/// one-sided `<|name>` / `<name|>`, and the exact names below. Operators
/// such as `|>`, `<|` and `<|>` in source code are not markers.
/// Text without a marker passes byte-identical in both directions.
enum PromptMarkerBoundary {
    static let joiner = "\u{2060}"
    private static let angleNames = "(?:start_of_turn|end_of_turn|tool_call|tool_response|think)"
    private static let bracketNames = "(?:INST|TOOL_RESULTS|TOOL_CALLS|TOOL_CONTENT|AVAILABLE_TOOLS|SYSTEM_PROMPT|CALL_ID|ARGS|THINK)"
    private static let fullWidthBar = "\u{FF5C}"

    static func inert(_ text: String) -> String {
        guard mayContainMarker(text) else { return text }
        return text
            .replacingOccurrences(of: #"<\|([^\s<>|]{1,64})\|>"#, with: "<" + joiner + "|$1|" + joiner + ">",
                                  options: .regularExpression)
            .replacingOccurrences(of: "<" + fullWidthBar + "([^\\s<>" + fullWidthBar + "]{1,64})" + fullWidthBar + ">",
                                  with: "<" + joiner + fullWidthBar + "$1" + fullWidthBar + joiner + ">", options: .regularExpression)
            .replacingOccurrences(of: #"<\|([A-Za-z_]{1,64})>"#, with: "<" + joiner + "|$1>", options: .regularExpression)
            .replacingOccurrences(of: #"<([A-Za-z_]{1,64})\|>"#, with: "<$1|" + joiner + ">", options: .regularExpression)
            .replacingOccurrences(of: "<(?=/?\(angleNames)>)", with: "<" + joiner, options: .regularExpression)
            .replacingOccurrences(of: #"\[(?=/?"# + bracketNames + #"\])"#, with: "[" + joiner, options: .regularExpression)
    }

    /// Removes a joiner only where `inert` puts one, so a file the model read
    /// is written back, and an edit's old text matches, byte for byte.
    static func restored(_ text: String) -> String {
        guard text.contains(joiner) else { return text }
        return text
            .replacingOccurrences(of: "<" + joiner + #"\|([^\s<>|]{1,64})\|"# + joiner + ">", with: "<|$1|>",
                                  options: .regularExpression)
            .replacingOccurrences(of: "<" + joiner + fullWidthBar + "([^\\s<>" + fullWidthBar + "]{1,64})" + fullWidthBar + joiner + ">",
                                  with: "<" + fullWidthBar + "$1" + fullWidthBar + ">", options: .regularExpression)
            .replacingOccurrences(of: "<" + joiner + #"\|([A-Za-z_]{1,64})>"#, with: "<|$1>", options: .regularExpression)
            .replacingOccurrences(of: #"<([A-Za-z_]{1,64})\|"# + joiner + ">", with: "<$1|>", options: .regularExpression)
            .replacingOccurrences(of: "<" + joiner + "(?=/?\(angleNames)>)", with: "<", options: .regularExpression)
            .replacingOccurrences(of: #"\["# + joiner + #"(?=/?"# + bracketNames + #"\])"#, with: "[", options: .regularExpression)
            // The older prompt rule broke every bare `<|`, `|>` and full-width
            // pair; a joiner there is never part of source text.
            .replacingOccurrences(of: "<" + joiner + "|", with: "<|")
            .replacingOccurrences(of: "|" + joiner + ">", with: "|>")
            .replacingOccurrences(of: "<" + joiner + fullWidthBar, with: "<" + fullWidthBar)
            .replacingOccurrences(of: fullWidthBar + joiner + ">", with: fullWidthBar + ">")
    }

    static func restored(_ call: ToolCall) -> ToolCall { mapping(call, restored) }

    /// A stored call (kept after `restored`) rendered again into a prompt, in
    /// the same form the model saw its arguments in the live pass.
    static func inert(_ call: ToolCall) -> ToolCall { mapping(call, inert) }

    private static func mapping(_ call: ToolCall, _ transform: (String) -> String) -> ToolCall {
        var changed = false
        let arguments = call.function.arguments.mapValues { mapping($0, transform, changed: &changed) }
        guard changed else { return call }
        return ToolCall(function: call.function.replacingArguments(arguments), id: call.id)
    }

    private static func mapping(_ value: JSONValue, _ transform: (String) -> String, changed: inout Bool) -> JSONValue {
        switch value {
        case .string(let text):
            let mapped = transform(text)
            if mapped != text { changed = true }
            return .string(mapped)
        case .array(let items):
            return .array(items.map { mapping($0, transform, changed: &changed) })
        case .object(let fields):
            return .object(fields.mapValues { mapping($0, transform, changed: &changed) })
        default:
            return value
        }
    }

    private static func mayContainMarker(_ text: String) -> Bool {
        text.contains("<") || text.contains(">") || text.contains("[")
    }
}
