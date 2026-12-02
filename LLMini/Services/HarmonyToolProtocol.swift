import Foundation
import MLXLMCommon

/// Selected-template and vocabulary evidence, never an architecture/name rule.
protocol HarmonyTokenizerProviding: Sendable {
    var usesHarmonyProtocol: Bool { get }
}

enum HarmonyToolProtocol {
    static let markers = ["<|start|>", "<|channel|>", "<|message|>", "<|end|>", "<|call|>", "<|return|>", "<|constrain|>"]
    static let foreignRoleMarkers = ["<|start|>user", "<|start|>system", "<|start|>developer", "<|start|>tool", "<|start|>functions."]

    static func supports(template: String?) -> Bool {
        guard let template else { return false }
        return markers.prefix(6).allSatisfy(template.contains)
            && ["analysis", "final", "commentary", "functions.", "tool_calls", "tools"].allSatisfy(template.contains)
    }

    static func generationConfiguration(_ base: ModelConfiguration) -> ModelConfiguration {
        var copy = base
        copy.extraEOSTokens.formUnion(["<|call|>", "<|return|>"])
        return copy
    }

    static func supports(tokenizer: any Tokenizer) -> Bool {
        (tokenizer as? any HarmonyTokenizerProviding)?.usesHarmonyProtocol == true
    }

    static func hasRouting(_ text: String) -> Bool { text.contains("<|channel|>") }

    /// All backends use the same incremental reader. Header/control fragments
    /// stay private; only a complete call delimiter permits an executable call.
    struct Stream {
        private enum Mode { case header, analysis, answer, tool, hidden, done }
        private var mode: Mode = .header
        private var header = ""
        private var pending: String
        private var arguments = ""
        private var recipient: String?
        private var quoted = false
        private var escaped = false
        private(set) var malformed = false
        private(set) var calls: [ToolCall] = []
        var insideToolString: Bool { mode == .tool && quoted }

        init(renderedSuffix: String = "<|start|>assistant") {
            pending = renderedSuffix.range(of: "<|start|>", options: .backwards)
                .map { String(renderedSuffix[$0.lowerBound...]) } ?? "<|start|>assistant"
        }

        mutating func consume(_ text: String) -> [Generation] {
            pending += text
            var events: [Generation] = []
            while !pending.isEmpty {
                if let match = HarmonyToolProtocol.markers.compactMap({ marker -> (String, Range<String.Index>)? in
                    pending.range(of: marker).map { (marker, $0) }
                }).min(by: { $0.1.lowerBound < $1.1.lowerBound }) {
                    emit(String(pending[..<match.1.lowerBound]), into: &events)
                    pending = String(pending[match.1.upperBound...])
                    if mode == .tool && quoted { emit(match.0, into: &events) }
                    else { control(match.0, into: &events) }
                } else {
                    let limit = min(pending.count, (HarmonyToolProtocol.markers.map(\.count).max() ?? 1) - 1)
                    let held = limit > 0 ? (1...limit).reversed().first(where: { count in
                        HarmonyToolProtocol.markers.contains { $0.hasPrefix(pending.suffix(count)) }
                    }) ?? 0 : 0
                    emit(String(pending.dropLast(held)), into: &events)
                    pending = String(pending.suffix(held))
                    break
                }
            }
            return events
        }

        mutating func finish() -> [Generation] {
            // An incomplete marker/header/tool payload is never an answer.
            pending = ""
            if mode == .tool { malformed = true }
            if mode == .analysis { mode = .done; return [.chunk("</think>")] }
            return []
        }

        private mutating func emit(_ text: String, into events: inout [Generation]) {
            guard !text.isEmpty else { return }
            switch mode {
            case .header: header += text
            case .analysis, .answer: events.append(.chunk(text))
            case .tool:
                arguments += text
                for character in text {
                    if escaped { escaped = false }
                    else if quoted && character == "\\" { escaped = true }
                    else if character == "\"" { quoted.toggle() }
                }
            case .hidden, .done: break
            }
        }

        private mutating func closeAnalysis(into events: inout [Generation]) {
            if mode == .analysis { events.append(.chunk("</think>")) }
        }

        private mutating func control(_ marker: String, into events: inout [Generation]) {
            switch marker {
            case "<|start|>":
                closeAnalysis(into: &events)
                if mode == .tool { malformed = true }
                mode = .header; header = ""; recipient = nil; arguments = ""; quoted = false; escaped = false
            case "<|channel|>", "<|constrain|>":
                if mode == .header { header += " " }
                else { closeAnalysis(into: &events); mode = .header; header = "assistant " }
            case "<|message|>":
                guard mode == .header else { return }
                let words = header.split(whereSeparator: \.isWhitespace).map(String.init)
                guard words.first == "assistant" else { mode = .hidden; return }
                recipient = words.first(where: { $0.hasPrefix("to=") }).map { String($0.dropFirst(3)) }
                if words.contains("analysis"), recipient == nil || recipient == "self" {
                    mode = .analysis; events.append(.chunk("<think>"))
                } else if let recipient, recipient != "self", recipient != "user", recipient != "all",
                          words.contains("commentary") || words.contains("analysis"),
                          !HarmonyToolProtocol.toolName(recipient).isEmpty {
                    // Harmony tool calls may arrive in the analysis channel or
                    // without the "functions." namespace. Recognize both forms.
                    mode = .tool
                } else if recipient == nil || recipient == "user" { mode = .answer }
                else { mode = .hidden }
            case "<|call|>":
                if mode == .tool, let recipient,
                   let data = arguments.data(using: .utf8),
                   let object = HarmonyToolProtocol.arguments(data) {
                    let name = HarmonyToolProtocol.toolName(recipient)
                    if !name.isEmpty, name.allSatisfy({ $0.isLetter || $0.isNumber || $0 == "_" || $0 == "-" || $0 == "." }) {
                        let call = ToolCall(function: .init(name: name, arguments: object))
                        calls.append(call); events.append(.toolCall(call))
                    } else { malformed = true }
                } else { malformed = true }
                closeAnalysis(into: &events); mode = .done
            case "<|end|>", "<|return|>":
                if mode == .tool { malformed = true }
                closeAnalysis(into: &events)
                mode = marker == "<|return|>" ? .done : .hidden
            default: break
            }
        }
    }

    /// The tool a Harmony recipient names: `functions.terminal` or `terminal`.
    static func toolName(_ recipient: String) -> String {
        let name = recipient.hasPrefix("functions.") ? String(recipient.dropFirst("functions.".count)) : recipient
        return name.allSatisfy({ $0.isLetter || $0.isNumber || $0 == "_" || $0 == "-" || $0 == "." }) ? name : ""
    }

    private static func arguments(_ data: Data) -> [String: JSONValue]? {
        do {
            try ExternalAgentProtocol.requireUniqueJSONKeys(data)
            let value = try JSONDecoder().decode([String: JSONValue].self, from: data)
            func bounded(_ value: JSONValue, depth: Int) -> Bool {
                guard depth <= 32 else { return false }
                switch value {
                case .array(let values): return values.allSatisfy { bounded($0, depth: depth + 1) }
                case .object(let values): return values.values.allSatisfy { bounded($0, depth: depth + 1) }
                case .double(let value): return value.isFinite
                default: return true
                }
            }
            return bounded(.object(value), depth: 0) ? value : nil
        } catch { return nil }
    }

    /// The raw producer sees every token before its EOS check. Keep the exact
    /// token and allow a reserved delimiter literally inside a JSON string.
    final class StopGate: @unchecked Sendable {
        private let lock = NSLock()
        private var reader: Stream
        private let tokenizer: any Tokenizer
        private let terminals: Set<Int>
        init(tokenizer: any Tokenizer, renderedSuffix: String = "<|start|>assistant") {
            self.tokenizer = tokenizer
            reader = Stream(renderedSuffix: renderedSuffix)
            terminals = Set(["<|call|>", "<|return|>"].compactMap { tokenizer.convertTokenToId($0) })
        }
        func allowsStop(_ token: Int) -> Bool {
            lock.withLock {
                let literal = reader.insideToolString && terminals.contains(token)
                _ = reader.consume(tokenizer.decode(tokenIds: [token], skipSpecialTokens: false))
                return !literal
            }
        }
    }

    static func decoded(_ text: String) -> (text: String, calls: [ToolCall], malformed: Bool) {
        var reader = Stream(), visible = ""
        for event in reader.consume(text) + reader.finish() {
            if case .chunk(let chunk) = event { visible += chunk }
        }
        return (visible, reader.calls, reader.malformed)
    }

    /// Tool-turn analysis is carried in a field the selected template expects.
    /// Final-turn analysis is never returned as assistant answer/history text.
    static func project(_ messages: [MLXLMCommon.Message], fields: [String]) -> [MLXLMCommon.Message] {
        messages.map { message in
            guard message["role"] as? String == "assistant" else { return message }
            var copy = message
            var thought = fields.compactMap { message[$0] as? String }.first(where: { !$0.isEmpty })
            if let content = message["content"] as? String {
                let split = ThinkingParser.parse(hasRouting(content) ? decoded(content).text : content)
                if thought == nil { thought = split.thinking }
                copy["content"] = split.answer
            }
            for key in ["thinking", "reasoning", "reasoning_content"] { copy.removeValue(forKey: key) }
            if let calls = message["tool_calls"] as? [MLXLMCommon.Message], !calls.isEmpty,
               let thought, !thought.isEmpty, let field = fields.first {
                copy[field] = thought
                copy["content"] = ""
            }
            return copy
        }
    }
}
