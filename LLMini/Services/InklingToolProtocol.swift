import Foundation
import MLXLMCommon

/// Thinking Machines Inkling 2 (GGUF `inkling2`, `inkling2_loop`). A model
/// turn is a list of blocks, each opened by `<|message_model|>` and closed by
/// `<|end_message|>`; tool calls are the last blocks of the turn, and the turn
/// ends with `<|content_model_end_sampling|>`, the vocabulary's EOS token:
///
///     <|message_model|><|content_thinking|>…<|end_message|>
///     <|message_model|><|content_text|>…<|end_message|>
///     <|message_model|>[recipient]<|content_invoke_tool_json|>{"name":"NAME","args":{…}}<|end_message|>
///
/// Call routing follows llama.cpp's `common/parsers/inkling.cpp` (b12855).
/// The JSON name identifies the tool, and the recipient prefix is optional.
/// The reader turns thinking into `<think>` text, keeps every control marker
/// private and accepts a call only when its block is complete. Selected by the
/// model's template and vocabulary, never by an architecture or file name.
enum InklingToolProtocol {
    static let header = "<|message_model|>"
    static let thinking = "<|content_thinking|>"
    static let text = "<|content_text|>"
    static let toolJSON = "<|content_invoke_tool_json|>"
    static let end = "<|end_message|>"
    static let endOfTurn = "<|content_model_end_sampling|>"
    /// The control tokens the reader depends on; each must be one token.
    static let markers = [header, thinking, text, toolJSON, end, endOfTurn]
    /// Opening another role ends the model's turn.
    static let foreignRoleMarkers = ["<|message_user|>", "<|message_system|>", "<|message_tool|>"]
    /// Content kinds the app never shows or executes.
    static let hiddenContent = ["<|content_invoke_tool_text|>", "<|content_tool_error|>",
                                "<|content_image|>", "<|content_xml|>"]
    private static let otherControls = ["<|endoftext|>", "<|begin_of_text|>"]
    private static let recognized = markers + foreignRoleMarkers + hiddenContent + otherControls
    private static let longestMarker = recognized.map(\.count).max() ?? 1
    /// The reasoning levels the template's own `effort_map` accepts, in the app's scale.
    static let templateLevels: [ReasoningStrength] = [.none, .low, .medium, .high, .xhigh]

    static func supports(template: String?) -> Bool {
        guard let template else { return false }
        return (["<|message_user|>"] + markers).allSatisfy(template.contains)
    }

    /// Raw Inkling output: the template has no generation prompt, so the
    /// model's turn opens with its own block header, one control token that
    /// reaches the stream as one piece. Another model's output that merely
    /// spells a marker (an agent editing this very protocol) is not routed,
    /// nor is display text with `<think>`.
    static func hasRouting(_ text: String) -> Bool {
        text.drop(while: \.isWhitespace).hasPrefix(header)
    }

    /// Exactly Inkling's control-token spellings. Message text keeps them
    /// inert (U+2060 inside the brackets) because the rendered prompt is
    /// tokenized with control tokens enabled; other `<|`/`|>` text, such as
    /// Elixir's, F#'s or R's pipe operators, stays untouched.
    private static let controlSpelling = try! NSRegularExpression(
        pattern: #"<\|((?:message|content)_[a-z_]+|end_message|endoftext|begin_of_text|unused(?:_[0-9]+)?)\|>"#)

    static func inert(_ text: String) -> String {
        guard text.contains("<|") else { return text }
        let range = NSRange(text.startIndex..., in: text)
        return controlSpelling.stringByReplacingMatches(in: text, range: range,
                                                        withTemplate: "<\u{2060}|$1|\u{2060}>")
    }

    /// The template reads `reasoning_effort` from its own map (`none` is 0,
    /// `medium` 0.7, `high` 0.9, `xhigh` 0.99) and has no `enable_thinking`
    /// switch, so "Off" is the level `none`. Same mapping as the MLX path.
    static func templateContext(strength: ReasoningStrength,
                                declared: [ReasoningStrength]) -> [String: any Sendable] {
        ThinkingModePolicy.runtimeAdditionalContext(
            thinkingEnabled: strength != .none, reasoningStrength: strength,
            supportsReasoningEffort: true,
            declaredReasoningStrengths: declared.isEmpty ? templateLevels : declared,
            declaresThinkingSwitch: false) ?? [:]
    }

    /// The same incremental reader serves display, call parsing and history.
    struct Stream {
        private enum Mode { case between, header, thinking, answer, tool, hidden, done }
        private var mode: Mode = .between
        private var pending: String
        private var hasRecipientText = false
        private var headerBytes = 0
        private var payload = ""
        private var quoted = false
        private var escaped = false
        private(set) var malformed = false
        private(set) var calls: [ToolCall] = []
        var insideToolString: Bool { mode == .tool && quoted }

        /// The template closes every prompt block. Should a prompt end inside
        /// an opened block, its opener is read again; its text is not.
        init(renderedSuffix: String = "") {
            pending = ""
            if let open = renderedSuffix.range(of: InklingToolProtocol.header, options: .backwards),
               renderedSuffix.range(of: InklingToolProtocol.end, range: open.upperBound..<renderedSuffix.endIndex) == nil {
                var opener = String(renderedSuffix[open.lowerBound...])
                if let content = [InklingToolProtocol.thinking, InklingToolProtocol.text, InklingToolProtocol.toolJSON]
                    .compactMap({ opener.range(of: $0) }).min(by: { $0.lowerBound < $1.lowerBound }) {
                    opener = String(opener[..<content.upperBound])
                }
                pending = opener
            }
        }

        mutating func consume(_ text: String) -> [Generation] {
            pending += text
            var events: [Generation] = []
            while !pending.isEmpty {
                if let match = InklingToolProtocol.recognized.compactMap({ marker -> (String, Range<String.Index>)? in
                    pending.range(of: marker).map { (marker, $0) }
                }).min(by: { $0.1.lowerBound < $1.1.lowerBound }) {
                    emit(String(pending[..<match.1.lowerBound]), into: &events)
                    pending = String(pending[match.1.upperBound...])
                    // Inside a JSON string a marker's spelling is argument text.
                    if mode == .tool && quoted { emit(match.0, into: &events) } else { control(match.0, into: &events) }
                } else {
                    let limit = min(pending.count, InklingToolProtocol.longestMarker - 1)
                    let held = limit > 0 ? (1...limit).reversed().first(where: { count in
                        InklingToolProtocol.recognized.contains { $0.hasPrefix(pending.suffix(count)) }
                    }) ?? 0 : 0
                    emit(String(pending.dropLast(held)), into: &events)
                    pending = String(pending.suffix(held))
                    break
                }
            }
            return events
        }

        /// An unterminated call is never executable; open thinking is closed.
        /// Text held back as a possible marker start is ordinary text by now.
        mutating func finish() -> [Generation] {
            var events: [Generation] = []
            let held = pending
            pending = ""
            emit(held, into: &events)
            defer { mode = .done }
            switch mode {
            case .tool: malformed = true
            case .header: if hasRecipientText { malformed = true }
            case .thinking: events.append(.chunk("</think>"))
            default: break
            }
            return events
        }

        private mutating func emit(_ text: String, into events: inout [Generation]) {
            guard !text.isEmpty else { return }
            switch mode {
            case .between:
                // Text outside a block is the answer; whitespace between blocks is not.
                guard text.contains(where: { !$0.isWhitespace }) else { return }
                mode = .answer
                events.append(.chunk(text))
            case .header:
                if text.contains(where: { !$0.isWhitespace }) { hasRecipientText = true }
                // The recipient is ignored, but a header longer than any tool
                // name is not one: stop reading it as a header at once.
                headerBytes += text.utf8.count
                if headerBytes > AgentToolbox.maxToolNameBytes + 16 { malformed = true; mode = .hidden }
            case .thinking, .answer: events.append(.chunk(text))
            case .tool:
                payload += text
                // Scalars, not graphemes: a quote followed by a combining mark is still a quote.
                for scalar in text.unicodeScalars {
                    if escaped { escaped = false }
                    else if quoted && scalar == "\\" { escaped = true }
                    else if scalar == "\"" { quoted.toggle() }
                }
            case .hidden, .done: break
            }
        }

        private mutating func closeThinking(into events: inout [Generation]) {
            if mode == .thinking { events.append(.chunk("</think>")) }
        }

        private mutating func control(_ marker: String, into events: inout [Generation]) {
            guard mode != .done else { return }
            switch marker {
            case InklingToolProtocol.header:
                closeThinking(into: &events)
                if mode == .tool || (mode == .header && hasRecipientText) { malformed = true }
                mode = .header; hasRecipientText = false; headerBytes = 0
            case InklingToolProtocol.thinking:
                guard mode != .thinking else { return }
                if mode == .tool { malformed = true }
                mode = .thinking; events.append(.chunk("<think>"))
            case InklingToolProtocol.text:
                closeThinking(into: &events)
                if mode == .tool { malformed = true }
                mode = .answer
            case InklingToolProtocol.toolJSON:
                closeThinking(into: &events)
                if mode == .header {
                    mode = .tool; payload = ""; quoted = false; escaped = false
                } else { malformed = true; mode = .hidden }
            case InklingToolProtocol.end:
                switch mode {
                case .thinking: events.append(.chunk("</think>"))
                case .tool: complete(into: &events)
                case .header: if hasRecipientText { malformed = true }
                default: break
                }
                mode = .between
            case "<|begin_of_text|>": break
            default:
                // The turn's end, another role, or a content kind the app does not read.
                closeThinking(into: &events)
                if mode == .tool { malformed = true }
                if marker == "<|content_invoke_tool_text|>" { malformed = true }
                let ends = marker == InklingToolProtocol.endOfTurn || marker == "<|endoftext|>"
                    || InklingToolProtocol.foreignRoleMarkers.contains(marker)
                mode = ends ? .done : .hidden
            }
        }

        private mutating func complete(into events: inout [Generation]) {
            defer { payload = "" }
            guard let data = payload.trimmingCharacters(in: .whitespacesAndNewlines).data(using: .utf8),
                  let call = InklingToolProtocol.call(data) else {
                malformed = true
                return
            }
            calls.append(call)
            events.append(.toolCall(call))
        }
    }

    /// `{"name":NAME,"args":{…}}` exactly, with unique keys, bounded depth and
    /// finite numbers.
    private static func call(_ data: Data) -> ToolCall? {
        do {
            try ExternalAgentProtocol.requireUniqueJSONKeys(data)
            let value = try JSONDecoder().decode([String: JSONValue].self, from: data)
            guard Set(value.keys) == ["name", "args"],
                  case .string(let name)? = value["name"], validName(name),
                  case .object(let arguments)? = value["args"] else { return nil }
            func bounded(_ value: JSONValue, depth: Int) -> Bool {
                guard depth <= 32 else { return false }
                switch value {
                case .array(let values): return values.allSatisfy { bounded($0, depth: depth + 1) }
                case .object(let values): return values.values.allSatisfy { bounded($0, depth: depth + 1) }
                case .double(let value): return value.isFinite
                default: return true
                }
            }
            guard bounded(.object(arguments), depth: 0) else { return nil }
            return ToolCall(function: .init(name: name, arguments: arguments))
        } catch { return nil }
    }

    static func validName(_ name: String) -> Bool {
        !name.isEmpty && name.utf8.count <= AgentToolbox.maxToolNameBytes
            && name.unicodeScalars.allSatisfy { CharacterSet.alphanumerics.union(CharacterSet(charactersIn: "_.-")).contains($0) }
    }

    static func decoded(_ text: String) -> (text: String, calls: [ToolCall], malformed: Bool) {
        var reader = Stream(), visible = ""
        for event in reader.consume(text) + reader.finish() {
            if case .chunk(let chunk) = event { visible += chunk }
        }
        return (visible, reader.calls, reader.malformed)
    }

    /// Whether a pass that yielded no call still attempted one. The shared
    /// markup scanner does not know Inkling's call blocks, so this reader
    /// decides for them; the scanner still reads the visible text, where a
    /// call written in another family's format inside an answer also counts.
    /// Nil for output that is not Inkling's.
    static func attemptedCall(in output: String, toolNames: Set<String>) -> Bool? {
        guard hasRouting(output) else { return nil }
        return decoded(output).malformed
            || ToolCallMarkupPresentationPolicy.containsMarkup(in: visibleText(output), toolNames: toolNames)
    }

    /// Display text while a pass may still be running: thinking that has not
    /// closed stays open, as it does for models that write `<think>` as text.
    static func visibleText(_ raw: String) -> String {
        var reader = Stream(), visible = ""
        for event in reader.consume(raw) {
            if case .chunk(let chunk) = event { visible += chunk }
        }
        return visible
    }

    /// Spells each generated control token the way the shared reasoning and
    /// tool-progress trackers read other families: thinking as `<think>`, a
    /// JSON call as `<tool_call>`, and `<|end_message|>` as the matching close.
    struct SegmentSpeller {
        private enum Open { case none, thinking, tool }
        private var open: Open = .none

        mutating func spell(_ token: String) -> String {
            switch token {
            case InklingToolProtocol.thinking: open = .thinking; return "<think>"
            case InklingToolProtocol.toolJSON: open = .tool; return "<tool_call>"
            case InklingToolProtocol.end:
                defer { open = .none }
                switch open {
                case .thinking: return "</think>"
                case .tool: return "</tool_call>"
                case .none: return ""
                }
            default:
                return InklingToolProtocol.recognized.contains(token) ? "" : token
            }
        }
    }

    /// History for the template: assistant content is the answer without
    /// markers, a tool turn carries its thought in the template's field, and a
    /// final turn's thought stays out of later prompts. Call arguments stay
    /// objects, which the template requires. The rendered prompt is tokenized
    /// with control tokens enabled, so message text (a file a tool read, a
    /// pasted prompt) keeps Inkling's control spellings inert (`inert`), as
    /// the app's other prompt builders do for theirs.
    static func project(_ messages: [MLXLMCommon.Message], fields: [String]) -> [MLXLMCommon.Message] {
        messages.map { message in
            var copy = message
            if message["role"] as? String == "assistant" {
                var thought = fields.compactMap { message[$0] as? String }.first(where: { !$0.isEmpty })
                if let content = message["content"] as? String {
                    let split = ThinkingParser.parse(hasRouting(content) ? decoded(content).text : content)
                    if thought == nil { thought = split.thinking }
                    copy["content"] = split.answer
                }
                for key in ["thinking", "reasoning", "reasoning_content"] { copy.removeValue(forKey: key) }
                if let calls = message["tool_calls"] as? [MLXLMCommon.Message], !calls.isEmpty {
                    if let thought, !thought.isEmpty, let field = fields.first {
                        copy[field] = InklingToolProtocol.inert(thought)
                    }
                    copy["tool_calls"] = calls.map { call -> MLXLMCommon.Message in
                        guard var function = call["function"] as? [String: any Sendable],
                              let arguments = function["arguments"] else { return call }
                        var escaped = call
                        function["arguments"] = escapedLeaves(arguments)
                        escaped["function"] = function
                        return escaped
                    }
                }
            }
            if let content = copy["content"] as? String {
                copy["content"] = InklingToolProtocol.inert(content)
            }
            return copy
        }
    }

    /// Every string inside call arguments; their values render through `tojson`.
    static func escapedLeaves(_ value: any Sendable) -> any Sendable {
        if let text = value as? String { return InklingToolProtocol.inert(text) }
        if let array = value as? [any Sendable] { return array.map(escapedLeaves) }
        if let object = value as? [String: any Sendable] { return object.mapValues(escapedLeaves) }
        return value
    }

    /// Every string of the declared tool schemas (names, descriptions, enums).
    static func escapedSchema(_ value: Any) -> Any {
        if let text = value as? String { return InklingToolProtocol.inert(text) }
        if let array = value as? [Any] { return array.map(escapedSchema) }
        if let object = value as? [String: Any] { return object.mapValues(escapedSchema) }
        return value
    }
}
