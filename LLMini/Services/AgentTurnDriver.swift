import Foundation
import MLXLMCommon
import NaturalLanguage

/// The task, not the UI locale or a later English tool result, owns the answer
/// language. Short code/number-only outputs carry no reliable language signal.
enum AgentAnswerLanguagePolicy {
    static func language(for prompt: String) -> String? {
        let explicit: [(String, String)] = [
            (#"(?i)(?:по[- ]русски|на русском|in Russian)"#, "ru"),
            (#"(?i)(?:по[- ]английски|на английском|in English)"#, "en"),
            (#"(?i)(?:по[- ]немецки|на немецком|in German)"#, "de"),
            (#"(?i)(?:по[- ]испански|на испанском|in Spanish)"#, "es"),
            (#"(?i)(?:по[- ]французски|на французском|in French)"#, "fr"),
            (#"(?i)(?:по[- ]итальянски|на итальянском|in Italian)"#, "it"),
            (#"(?i)(?:на португальском|in Portuguese)"#, "pt"),
            (#"(?i)(?:на голландском|на нидерландском|in Dutch)"#, "nl"),
            (#"(?i)(?:по[- ]польски|на польском|in Polish)"#, "pl"),
            (#"(?i)(?:по[- ]украински|на украинском|in Ukrainian)"#, "uk"),
            (#"(?i)(?:по[- ]турецки|на турецком|in Turkish)"#, "tr"),
            (#"(?i)(?:на китайском|in Chinese)"#, "zh-Hans"),
            (#"(?i)(?:на японском|in Japanese)"#, "ja"),
            (#"(?i)(?:на корейском|in Korean)"#, "ko"),
            (#"(?i)(?:на хинди|in Hindi)"#, "hi"),
            (#"(?i)(?:на индонезийском|in Indonesian)"#, "id"),
            (#"(?i)(?:на вьетнамском|in Vietnamese)"#, "vi"),
            (#"(?i)(?:на тайском|in Thai)"#, "th"),
        ]
        let matches = explicit.compactMap { pattern, language -> (String.Index, String)? in
            prompt.range(of: pattern, options: [.regularExpression, .backwards]).map { ($0.lowerBound, language) }
        }
        if let last = matches.max(by: { $0.0 < $1.0 }) { return last.1 }
        return detected(in: prompt)
    }

    static func instruction(_ language: String?) -> String {
        guard let language else { return "" }
        let name = Locale(identifier: "en").localizedString(forLanguageCode: language) ?? language
        return "\nAnswer language for this task: \(name) (\(language)). Write final answers and partial reports in this language. Keep code, paths, identifiers and quoted evidence unchanged."
    }

    static func mismatches(_ answer: String, expected: String?) -> Bool {
        guard let expected, let actual = detected(in: ThinkingParser.parse(answer).answer) else { return false }
        return actual.split(separator: "-").first != expected.split(separator: "-").first
    }

    private static func detected(in text: String) -> String? {
        let prose = text.replacingOccurrences(of: #"(?s)```.*?```|`[^`]*`|https?://\S+"#,
                                               with: " ", options: .regularExpression)
        guard prose.unicodeScalars.filter({ CharacterSet.letters.contains($0) }).count >= 24 else { return nil }
        let recognizer = NLLanguageRecognizer()
        recognizer.processString(String(prose.prefix(8_192)))
        guard let language = recognizer.dominantLanguage,
              (recognizer.languageHypotheses(withMaximum: 1)[language] ?? 0) >= 0.8 else { return nil }
        return language.rawValue
    }
}

enum AgentTurnBackend: Sendable {
    case mlx, gguf
}

enum AgentTurnStopReason: Equatable, Sendable {
    case stop, length, cancelled, missing

    init(mlx reason: GenerateStopReason?) {
        switch reason {
        case .some(.stop): self = .stop
        case .some(.length): self = .length
        case .some(.cancelled): self = .cancelled
        case .none: self = .missing
        }
    }

    init(gguf reason: GGUFGenerationStopReason?) {
        switch reason {
        case .some(.stop): self = .stop
        case .some(.length): self = .length
        case .none: self = .missing
        }
    }
}

struct AgentTurnPassRequest: Sendable {
    let finalizing: Bool
    let terminalPass: Bool
    let directAnswer: Bool
    let reasoningDisabled: Bool
    let reasoningRecovery: Bool
    let councilFinalization: Bool
    let overviewFinalization: Bool
    let verifiedResultsFinalization: Bool
    let partialReport: Bool
    let answerRepair: Bool
    let answerLanguage: String?
    let continuesResponse: Bool
    let passIndex: Int
    let passID: UUID
    /// Called after adapter preparation, immediately before engine dispatch.
    let preGeneration: (@MainActor @Sendable () async throws -> String?)?

    init(
        finalizing: Bool = false,
        terminalPass: Bool = false,
        directAnswer: Bool = false,
        reasoningDisabled: Bool = false,
        reasoningRecovery: Bool = false,
        councilFinalization: Bool = false,
        overviewFinalization: Bool = false,
        verifiedResultsFinalization: Bool = false,
        partialReport: Bool = false,
        answerRepair: Bool = false,
        answerLanguage: String? = nil,
        continuesResponse: Bool = false,
        passIndex: Int = 0,
        passID: UUID = UUID(),
        preGeneration: (@MainActor @Sendable () async throws -> String?)? = nil
    ) {
        self.finalizing = finalizing
        self.terminalPass = terminalPass
        self.directAnswer = directAnswer
        self.reasoningDisabled = reasoningDisabled
        self.reasoningRecovery = reasoningRecovery
        self.councilFinalization = councilFinalization
        self.overviewFinalization = overviewFinalization
        self.verifiedResultsFinalization = verifiedResultsFinalization
        self.partialReport = partialReport
        self.answerRepair = answerRepair
        self.answerLanguage = answerLanguage
        self.continuesResponse = continuesResponse
        self.passIndex = passIndex
        self.passID = passID
        self.preGeneration = preGeneration
    }
}

struct AgentTurnPassResult: Sendable {
    let calls: [ToolCall]
    /// Backend transcript bytes: GGUF protocol text is not display text.
    let transcriptText: String
    let visibleText: String
    /// The whole current response attempt, including length continuation.
    let answerText: String
    let stop: AgentTurnStopReason
    let malformedToolIntent: Bool
    let malformedToolCorrection: String?
    let interruption: AgentGenerationWatchdogPolicy.Interruption?
    let failureDetail: String?
    /// The pass's own thought, for templates that give it back with the
    /// calls it led to (see `ToolTurnReasoningCarrier`).
    let reasoningText: String
    /// Native channel state can begin in the rendered template, outside the
    /// generated text visible to the driver.
    let endedInsideReasoning: Bool
    /// The engine pass that produced this result. Its measured cost, if any,
    /// is published only after the driver joins it (`completedPromptCost`).
    let promptCostPassID: UUID?
    /// The engine's own receipt of this pass (`ContextInspectionRecorder`), which
    /// the harness's per-pass log reads; nil when no recorder watched it.
    let inspectionPassID: UUID?
    /// Digest of the prompt head this pass was given (spec 6.1 [A]).
    let prefixDigest: String?
    let wasInterrupted: Bool

    init(
        calls: [ToolCall] = [],
        transcriptText: String,
        visibleText: String,
        answerText: String? = nil,
        stop: AgentTurnStopReason,
        malformedToolIntent: Bool = false,
        malformedToolCorrection: String? = nil,
        interruption: AgentGenerationWatchdogPolicy.Interruption? = nil,
        failureDetail: String? = nil,
        reasoningText: String = "",
        endedInsideReasoning: Bool = false,
        promptCostPassID: UUID? = nil,
        inspectionPassID: UUID? = nil,
        prefixDigest: String? = nil,
        wasInterrupted: Bool = false
    ) {
        self.inspectionPassID = inspectionPassID
        self.prefixDigest = prefixDigest
        self.wasInterrupted = wasInterrupted
        self.reasoningText = reasoningText
        self.endedInsideReasoning = endedInsideReasoning
        self.promptCostPassID = promptCostPassID
        self.calls = calls
        self.transcriptText = transcriptText
        self.visibleText = visibleText
        self.answerText = answerText ?? visibleText
        self.stop = stop
        self.malformedToolIntent = malformedToolIntent
        self.malformedToolCorrection = malformedToolCorrection
        self.interruption = interruption
        self.failureDetail = failureDetail
    }
}

enum ToolCallMarkup {
    /// Envelopes whose opening is a dedicated protocol token, not prose.
    static let wrappingEnvelopes: [(opening: String, closing: String)] = [
        ("<tool_call>", "</tool_call>"),
        ("<llmmini_tool_calls>", "</llmmini_tool_calls>"),
        ("<llmini_tool_call>", "</llmini_tool_call>"),
        ("<ifm|tool_calls>", "</ifm|tool_calls>"),
        ("<ifm|tool_call>", "</ifm|tool_call>"),
        ("<atem:function_calls>", "</atem:function_calls>"),
        ("<|tool_call_start|>", "<|tool_call_end|>"),
        ("<|tool_calls_section_begin|>", "<|tool_calls_section_end|>"),
        ("<|tool_call_begin|>", "<|tool_call_end|>"),
        ("<|tool_call>", "<tool_call|>"),
        ("<start_function_call>", "<end_function_call>"),
        ("<minimax:tool_call>", "</minimax:tool_call>"),
        ("<longcat_tool_call>", "</longcat_tool_call>"),
    ]
    /// Bare function/invoke elements. Their openings also occur in quoted
    /// XML, so each consumer applies its own name grammar to them.
    static let elementEnvelopes: [(opening: String, closing: String)] = [
        ("<function=", "</function>"),
        ("<function name=", "</function>"),
        ("<invoke name=", "</invoke>"),
        ("<atem:invoke name=", "</atem:invoke>"),
    ]
    static let envelopes = wrappingEnvelopes + elementEnvelopes
}

/// One linear lexical reader for display, residual intent, XML execution and
/// interrupted prefixes. Spans retain source indices; argument bytes are opaque.
/// Reading is pure: callers decide whether a complete span can be executed.
protocol ToolCallScanning {
    static func scan(_ text: String, toolNames: Set<String>, initiallyInsideReasoning: Bool) -> [ToolCallScanner.Span]
}

enum ToolCallScanner: ToolCallScanning {
    struct Span {
        let range: Range<String.Index>
        let complete: Bool
        let executable: Bool
    }
    private static let envelopes = ToolCallMarkup.wrappingEnvelopes
    private static let truncatedJSONOpening = try? NSRegularExpression(pattern:
        #"\A\s*(?:\[\s*)?\{\s*(?:"function"\s*:\s*\{\s*)?"name"\s*:\s*"([A-Za-z_][A-Za-z0-9_.-]*)"\s*,\s*"(?:arguments|parameters)"\s*:"#)

    static func scan(_ text: String, toolNames: Set<String> = [],
                     initiallyInsideReasoning: Bool = false) -> [Span] {
        var result: [Span] = []
        var lexical = AgentForeignRoleBoundaryStream(markers: [], renderedSuffix: initiallyInsideReasoning ? "<think>" : "", tracksExampleQuotations: true)
        var lexicalCursor = text.startIndex
        var currentLineStart = text.startIndex
        var cursor = text.startIndex
        var fence: (marker: Character, count: Int)?
        var insideReasoning = initiallyInsideReasoning
        while cursor < text.endIndex {
            if cursor == text.startIndex || text[text.index(before: cursor)] == "\n" {
                let lineEnd = text[cursor...].firstIndex(of: "\n") ?? text.endIndex
                let line = text[cursor..<lineEnd]
                let indent = line.prefix(while: { $0 == " " }).count
                let trimmed = line.dropFirst(indent)
                if indent <= 3, let marker = trimmed.first, marker == "`" || marker == "~" {
                    let count = trimmed.prefix(while: { $0 == marker }).count
                    if let open = fence {
                        if marker == open.marker, count >= open.count,
                           trimmed.dropFirst(count).allSatisfy(\.isWhitespace) { fence = nil }
                    } else if count >= 3 { fence = (marker, count) }
                    if count >= 3 {
                        cursor = lineEnd < text.endIndex ? text.index(after: lineEnd) : lineEnd
                        continue
                    }
                }
                if fence != nil {
                    cursor = lineEnd < text.endIndex ? text.index(after: lineEnd) : lineEnd
                    continue
                }
            }
            if text[cursor] == "\\" {
                cursor = text.index(after: cursor)
                if cursor < text.endIndex { cursor = text.index(after: cursor) }
                continue
            }
            if text[cursor] == "`" {
                let count = text[cursor...].prefix(while: { $0 == "`" }).count
                var next = text.index(cursor, offsetBy: count)
                while next < text.endIndex {
                    guard let tick = text[next...].firstIndex(of: "`") else { next = text.endIndex; break }
                    let run = text[tick...].prefix(while: { $0 == "`" }).count
                    next = text.index(tick, offsetBy: run)
                    if run == count { break }
                }
                cursor = next
                continue
            }
            if text[cursor...].hasPrefix("<think>") {
                insideReasoning = true
                cursor = text.index(cursor, offsetBy: 7)
                continue
            }
            if text[cursor...].hasPrefix("</think>") {
                insideReasoning = false
                cursor = text.index(cursor, offsetBy: 8)
                continue
            }
            if !insideReasoning, isJSONCandidate(in: text, at: cursor), let end = jsonEnd(in: text, at: cursor),
               let value = try? JSONDecoder().decode(JSONValue.self, from: Data(text[cursor..<end].utf8)),
               !isToolJSON(value, toolNames: toolNames) {
                // An ordinary JSON document is one unit, including any marker
                // strings or nested objects in its data.
                cursor = end
                continue
            }
            var incompleteTail = false
            var skippedTo: String.Index?
            var complete = false
            if !insideReasoning, let end = envelopeEnd(in: text, at: cursor, toolNames: toolNames, incompleteTail: &incompleteTail, skippedTo: &skippedTo, complete: &complete) {
                _ = lexical.consume(String(text[lexicalCursor..<cursor]))
                if let newline = text[lexicalCursor..<cursor].lastIndex(of: "\n") { currentLineStart = text.index(after: newline) }
                let line = text[currentLineStart...]
                let excludedLine = line.hasPrefix("    ") || line.hasPrefix("\t") || line.drop(while: { $0 == " " }).first == ">"
                let executable = lexical.repetitionZone == "answer" && !lexical.isInsideExampleQuotation && !excludedLine
                result.append(Span(range: cursor..<end, complete: complete, executable: executable))
                // An argument is opaque to the prose lexer. Feed only neutral text
                // so literal reasoning/quote markers cannot escape into the next call.
                _ = lexical.consume(" call ")
                if let newline = text[cursor..<end].lastIndex(of: "\n") { currentLineStart = text.index(after: newline) }
                lexicalCursor = end
                cursor = end
            } else if incompleteTail { cursor = text.endIndex
            } else if let skippedTo { cursor = skippedTo
            } else if isJSONCandidate(in: text, at: cursor) {
                // A malformed/incomplete JSON unit cannot promote nested data to intent.
                cursor = jsonEnd(in: text, at: cursor) ?? text.endIndex
            } else { cursor = text.index(after: cursor) }
        }
        return result
    }

    private static func envelopeEnd(in text: String, at start: String.Index,
                                    toolNames: Set<String>, incompleteTail: inout Bool, skippedTo: inout String.Index?, complete: inout Bool) -> String.Index? {
        let rest = text[start...]
        guard let first = rest.first,
              first == "<" || first == "[" || first == "{" || rest.hasPrefix("functions.") else { return nil }
        if first == "{" || first == "[" { guard isJSONCandidate(in: text, at: start) else { return nil } }
        for envelope in envelopes {
            if rest.hasPrefix(envelope.opening) {
                let body = text.index(start, offsetBy: envelope.opening.count)
                if let close = balancedEnd(in: text, body: body, closing: envelope.closing) { complete = true; return close }
                incompleteTail = true
                return looksLikePayload(text[body...], toolNames: toolNames) ? text.endIndex : nil
            }
            // Only a distinctive root marker at the very end is a truncated
            // envelope. Generic XML tags and parameter names are not roots.
            if envelope.opening.hasPrefix(rest), rest.count >= 6 { return text.endIndex }
        }
        if let header = functionHeader(in: text, at: start) {
            if let close = balancedEnd(in: text, body: header.end, closing: header.closing) { complete = true; return close }
            incompleteTail = true
            return looksLikePayload(text[header.end...], toolNames: toolNames) ? text.endIndex : nil
        }
        if let prefix = ToolCallMarkup.elementEnvelopes.first(where: { rest.hasPrefix($0.opening) }) {
            var end = text.index(start, offsetBy: prefix.opening.count)
            if end < text.endIndex, text[end] == "\"" { end = text.index(after: end) }
            let nameStart = end
            while end < text.endIndex, text[end].isASCII, text[end].isLetter || text[end].isNumber || "_.-".contains(text[end]) { end = text.index(after: end) }
            let nameEnd = end
            if end < text.endIndex, text[end] == "\"" { end = text.index(after: end) }
            if end == text.endIndex, toolNames.contains(String(text[nameStart..<nameEnd])) { return end }
        }
        for opening in ["[TOOL_CALLS]", "<|python_tag|>"] {
            if opening.hasPrefix(rest), rest.count >= 6 { return text.endIndex }
            guard rest.hasPrefix(opening) else { continue }
            incompleteTail = true
            var body = text.index(start, offsetBy: opening.count)
            while body < text.endIndex, text[body].isWhitespace { body = text.index(after: body) }
            if let end = jsonEnd(in: text, at: body) { complete = true; return end }
            if let args = text.range(of: "[ARGS]", range: body..<text.endIndex),
               toolNames.contains(text[body..<args.lowerBound].trimmingCharacters(in: .whitespacesAndNewlines)) {
                body = args.upperBound
                while body < text.endIndex, text[body].isWhitespace { body = text.index(after: body) }
                if let end = jsonEnd(in: text, at: body) { complete = true; return end }
                return text.endIndex
            }
            return looksLikePayload(text[body...], toolNames: toolNames) ? text.endIndex : nil
        }
        if rest.hasPrefix("functions.") {
            var end = text.index(start, offsetBy: 10)
            let nameStart = end
            while end < text.endIndex, text[end].isASCII, text[end].isLetter || text[end].isNumber || "_.-".contains(text[end]) { end = text.index(after: end) }
            skippedTo = end // Failed names are disjoint; never rescan their suffixes.
            guard end > nameStart, end < text.endIndex, text[end] == ":" else { return nil }
            end = text.index(after: end)
            let digits = end
            while end < text.endIndex, text[end].isASCII, text[end].isNumber { end = text.index(after: end) }
            guard end > digits else { return nil }
            while end < text.endIndex, text[end].isWhitespace { end = text.index(after: end) }
            let marker = "<|tool_call_argument_begin|>"
            if text[end...].hasPrefix(marker) {
                var body = text.index(end, offsetBy: marker.count)
                while body < text.endIndex, text[body].isWhitespace { body = text.index(after: body) }
                guard let close = jsonEnd(in: text, at: body) else { return text.endIndex }
                complete = true
                let closing = "<|tool_call_end|>"
                return text[close...].hasPrefix(closing) ? text.index(close, offsetBy: closing.count) : close
            }
        }
        if first == "{" || first == "[" {
            if let end = jsonEnd(in: text, at: start),
               let value = try? JSONDecoder().decode(JSONValue.self, from: Data(text[start..<end].utf8)),
               isToolJSON(value, toolNames: toolNames) { complete = true; return end }
            // An unfinished bare JSON call needs both its known tool name and
            // arguments header, and must begin the reply. A package name alone
            // is ordinary JSON, including during streaming.
            let source = String(rest) as NSString
            if text[..<start].allSatisfy(\.isWhitespace),
               let match = truncatedJSONOpening?.firstMatch(in: source as String, range: NSRange(location: 0, length: source.length)),
               toolNames.contains(source.substring(with: match.range(at: 1))),
               jsonEnd(in: text, at: start) == nil { return text.endIndex }
        }
        return nil
    }

    static func namedHeader(in text: String, at start: String.Index, element: String) -> (name: String, end: String.Index)? {
        guard text[start...].hasPrefix("<" + element) else { return nil }
        var cursor = text.index(start, offsetBy: element.count + 1)
        guard cursor < text.endIndex, text[cursor].isWhitespace else { return nil }
        while cursor < text.endIndex, text[cursor].isWhitespace { cursor = text.index(after: cursor) }
        guard text[cursor...].hasPrefix("name=\"") else { return nil }
        cursor = text.index(cursor, offsetBy: 6)
        let nameStart = cursor
        while cursor < text.endIndex, text[cursor] != "\"" { cursor = text.index(after: cursor) }
        guard cursor < text.endIndex else { return nil }
        let name = String(text[nameStart..<cursor]); cursor = text.index(after: cursor)
        while cursor < text.endIndex, text[cursor].isWhitespace { cursor = text.index(after: cursor) }
        guard cursor < text.endIndex, text[cursor] == ">" else { return nil }
        return (name, text.index(after: cursor))
    }

    private static func functionHeader(in text: String, at start: String.Index) -> (name: String, end: String.Index, closing: String)? {
        let rest = text[start...]
        if let header = namedHeader(in: text, at: start, element: "atem:invoke") { return (header.name, header.end, "</atem:invoke>") }
        guard let prefix = ToolCallMarkup.elementEnvelopes.first(where: { rest.hasPrefix($0.opening) }) else { return nil }
        var cursor = text.index(start, offsetBy: prefix.opening.count)
        let quoted = text[cursor...].hasPrefix("\"")
        if quoted { cursor = text.index(after: cursor) }
        let nameStart = cursor
        while cursor < text.endIndex {
            let character = text[cursor]
            guard character.isASCII, character.isLetter || character.isNumber || "_.-".contains(character) else { break }
            cursor = text.index(after: cursor)
        }
        guard cursor > nameStart else { return nil }
        let name = String(text[nameStart..<cursor])
        if quoted {
            guard cursor < text.endIndex, text[cursor] == "\"" else { return nil }
            cursor = text.index(after: cursor)
        }
        guard cursor < text.endIndex, text[cursor] == ">" else { return nil }
        return (name, text.index(after: cursor), prefix.closing)
    }

    /// Scan once, protecting JSON strings, CDATA and parameter payloads from
    /// injected root closers. Nested envelopes must close before their parent.
    static func balancedEnd(in text: String, body: String.Index, closing: String) -> String.Index? {
        if closing == GemmaToolProtocol.callEnd {
            var cursor = body
            var literal = false
            while cursor < text.endIndex {
                if text[cursor...].hasPrefix(GemmaToolProtocol.stringMarker) {
                    literal.toggle(); cursor = text.index(cursor, offsetBy: GemmaToolProtocol.stringMarker.count)
                } else if !literal, text[cursor...].hasPrefix(closing) {
                    return text.index(cursor, offsetBy: closing.count)
                } else { cursor = text.index(after: cursor) }
            }
            return nil
        }
        var cursor = body
        var stack = [closing]
        while cursor < text.endIndex {
            let rest = text[cursor...]
            if rest.hasPrefix("<![CDATA[") {
                guard let end = text.range(of: "]]>", range: text.index(cursor, offsetBy: 9)..<text.endIndex) else { return nil }
                cursor = end.upperBound; continue
            }
            if let expected = stack.last, rest.hasPrefix(expected) {
                cursor = text.index(cursor, offsetBy: expected.count)
                stack.removeLast()
                if stack.isEmpty { return cursor }
                continue
            }
            if rest.hasPrefix("{") || rest.hasPrefix("[") {
                guard let end = jsonEnd(in: text, at: cursor) else { return nil }
                cursor = end; continue
            }
            if rest.hasPrefix("<param") || rest.hasPrefix("<atem:parameter") {
                guard let end = rest.firstIndex(of: ">") else { return nil }
                let tag = rest[..<end]
                let close = tag.hasPrefix("<atem:") ? "</atem:parameter>" : (tag.hasPrefix("<parameter") ? "</parameter>" : "</param>")
                guard let parameter = parameterEnd(in: text, start: text.index(after: end), closing: close, jsonValue: tag.hasPrefix("<atem:")) else { return nil }
                cursor = parameter.upperBound; continue
            }
            if let header = functionHeader(in: text, at: cursor) {
                stack.append(header.closing); cursor = header.end; continue
            }
            if let element = ToolCallMarkup.envelopes.first(where: { rest.hasPrefix($0.opening) }) {
                guard let end = rest.firstIndex(of: ">") else { return nil }
                stack.append(element.closing); cursor = text.index(after: end); continue
            }
            if rest.hasPrefix("</function>") || rest.hasPrefix("</invoke>") || rest.hasPrefix("</tool_call>") {
                return nil // mismatched structural closer, never a repair
            }
            cursor = text.index(after: cursor)
        }
        return nil
    }

    static func parameterEnd(in text: String, start: String.Index, closing: String, jsonValue: Bool) -> Range<String.Index>? {
        var cursor = start
        if jsonValue {
            while cursor < text.endIndex, text[cursor].isWhitespace { cursor = text.index(after: cursor) }
            if cursor < text.endIndex, text[cursor] == "\"" {
                cursor = text.index(after: cursor)
                var escaped = false
                var closed = false
                while cursor < text.endIndex {
                    let character = text[cursor]; cursor = text.index(after: cursor)
                    if escaped { escaped = false }
                    else if character == "\\" { escaped = true }
                    else if character == "\"" { closed = true; break }
                }
                guard closed else { return nil }
            } else if cursor < text.endIndex, text[cursor] == "{" || text[cursor] == "[" {
                guard let end = jsonEnd(in: text, at: cursor) else { return nil }
                cursor = end
            }
        }
        while cursor < text.endIndex {
            if text[cursor...].hasPrefix(closing) { return cursor..<text.index(cursor, offsetBy: closing.count) }
            if text[cursor...].hasPrefix("<![CDATA[") {
                guard let end = text.range(of: "]]>", range: text.index(cursor, offsetBy: 9)..<text.endIndex) else { return nil }
                cursor = end.upperBound
            } else { cursor = text.index(after: cursor) }
        }
        return nil
    }

    private static func looksLikePayload(_ text: Substring, toolNames: Set<String>) -> Bool {
        let body = text.trimmingCharacters(in: .whitespacesAndNewlines)
        return body.isEmpty || ["<function", "<param", "<invoke", "<atem:", "<ifm|tool_call", "<|tool_call", "<arg_key", "call:", "functions.", "{", "["]
            .contains(where: body.hasPrefix) || toolNames.contains(where: { body.hasPrefix($0 + "<arg_key") })
    }

    private static func isJSONCandidate(in text: String, at start: String.Index) -> Bool {
        guard start < text.endIndex, text[start] == "{" || text[start] == "[" else { return false }
        let object = text[start] == "{"
        var cursor = text.index(after: start)
        while cursor < text.endIndex, text[cursor].isWhitespace { cursor = text.index(after: cursor) }
        guard cursor < text.endIndex else { return true }
        if object { return text[cursor] == "\"" || text[cursor] == "}" }
        return "{[\"]-0123456789tfn".contains(text[cursor])
    }

    private static func jsonEnd(in text: String, at start: String.Index) -> String.Index? {
        guard start < text.endIndex, text[start] == "{" || text[start] == "[" else { return nil }
        var stack: [Character] = []
        var quoted = false
        var escaped = false
        var cursor = start
        while cursor < text.endIndex {
            let character = text[cursor]
            if quoted {
                if escaped { escaped = false }
                else if character == "\\" { escaped = true }
                else if character == "\"" { quoted = false }
            } else if character == "\"" { quoted = true }
            else if character == "{" { stack.append("}") }
            else if character == "[" { stack.append("]") }
            else if character == "}" || character == "]" {
                guard stack.popLast() == character else { return nil }
                if stack.isEmpty { return text.index(after: cursor) }
            }
            cursor = text.index(after: cursor)
        }
        return nil
    }

    private static func isToolJSON(_ value: JSONValue, toolNames: Set<String>) -> Bool {
        if case .array(let values) = value { return !values.isEmpty && values.allSatisfy { isToolJSON($0, toolNames: toolNames) } }
        guard case .object(let object) = value else { return false }
        if let function = object["function"] {
            return Set(object.keys).isSubset(of: ["function", "id", "type"]) && isToolJSON(function, toolNames: toolNames)
        }
        guard Set(object.keys).isSubset(of: ["name", "arguments", "parameters", "id", "type"]),
              case .string(let name)? = object["name"], toolNames.contains(name) else { return false }
        switch object["arguments"] ?? object["parameters"] {
        case .object?: return true
        case .string(let encoded)?:
            guard let decoded = try? JSONDecoder().decode(JSONValue.self, from: Data(encoded.utf8)),
                  case .object = decoded else { return false }
            return true
        default: return false
        }
    }
}

/// All display consumers remove the same lexical spans used by execution.
enum ToolCallMarkupPresentationPolicy {
    static func names(in tools: [ToolSpec]) -> Set<String> {
        Set(tools.compactMap { ($0["function"] as? [String: any Sendable])?["name"] as? String })
    }
    static func containsMarkup(in text: String, toolNames: Set<String> = [], initiallyInsideReasoning: Bool = false) -> Bool {
        ToolCallScanner.scan(text, toolNames: toolNames, initiallyInsideReasoning: initiallyInsideReasoning).contains { $0.executable }
    }
    static func visibleText(_ text: String, toolNames: Set<String> = [], initiallyInsideReasoning: Bool = false) -> String {
        var result = ""
        var cursor = text.startIndex
        for span in ToolCallScanner.scan(text, toolNames: toolNames, initiallyInsideReasoning: initiallyInsideReasoning) where span.executable {
            result += text[cursor..<span.range.lowerBound]
            cursor = span.range.upperBound
        }
        result += text[cursor...]
        return result
    }
}

/// XML function-call dialects deliver every parameter as text, and the native
/// parser types a value only when its own schema lookup succeeds. Nex sent
/// line_count "320" and start_line "4" and was refused four times. Using the
/// schema of the pass that produced the call, a decimal string for an integer
/// or number and true/false for a boolean become that typed value; every other
/// value is left for the normal validation. GGUF calls keep their typed parser.
enum NativeToolCallArgumentPolicy {
    static func typed(_ calls: [ToolCall], tools: [ToolSpec]) -> [ToolCall] {
        guard !calls.isEmpty else { return calls }
        var types: [String: [String: String]] = [:]
        var required: [String: Set<String>] = [:]
        for spec in tools {
            guard let function = spec["function"] as? [String: any Sendable],
                  let name = function["name"] as? String,
                  let parameters = function["parameters"] as? [String: any Sendable],
                  let properties = parameters["properties"] as? [String: any Sendable]
            else { continue }
            var byArgument: [String: String] = [:]
            for (argument, value) in properties {
                if let property = value as? [String: any Sendable],
                   let type = property["type"] as? String {
                    byArgument[argument] = type
                }
            }
            types[name] = byArgument
            required[name] = Set(parameters["required"] as? [String] ?? [])
        }
        return calls.map { call in
            // Repair later renames aliases such as limit -> line_count; type the
            // value by the argument it will become.
            let toolName = AgentToolCallRepairPolicy.nameAliases[call.function.name] ?? call.function.name
            // Choice questions require the exact schema, including an actual Bool.
            guard toolName != "ask_user" else { return call }
            guard let schema = types[toolName] else { return call }
            let aliases = AgentToolCallRepairPolicy.argumentAliases[toolName] ?? [:]
            var arguments = call.function.arguments
            let requiredArguments = required[toolName] ?? []
            for (argument, value) in call.function.arguments {
                let canonical = schema[argument] == nil ? aliases[argument] ?? argument : argument
                // An optional null argument means "not given", never a literal
                // folder name or timeout value.
                if !requiredArguments.contains(canonical), Self.meansAbsent(value) {
                    arguments[argument] = nil
                    continue
                }
                guard case .string(let text) = value,
                      let type = schema[argument] ?? aliases[argument].flatMap({ schema[$0] })
                else { continue }
                var trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
                if trimmed.count >= 2, let quote = trimmed.first, quote == "\"" || quote == "'",
                   trimmed.last == quote {
                    trimmed = String(trimmed.dropFirst().dropLast()).trimmingCharacters(in: .whitespaces)
                }
                if type == "integer" || type == "number" {
                    // MiMo wrote timeout_seconds as ":60".
                    trimmed = String(trimmed.drop { $0 == ":" || $0 == "=" }).trimmingCharacters(in: .whitespaces)
                }
                switch type {
                case "integer":
                    if let number = Int(trimmed) {
                        arguments[argument] = .int(number)
                    } else if let number = Double(trimmed), number.isFinite, number.rounded() == number,
                              abs(number) < 1e15 {
                        arguments[argument] = .int(Int(number))
                    }
                case "number":
                    if let number = Int(trimmed) {
                        arguments[argument] = .int(number)
                    } else if let number = Double(trimmed), number.isFinite {
                        arguments[argument] = .double(number)
                    }
                case "boolean":
                    if trimmed == "true" { arguments[argument] = .bool(true) }
                    if trimmed == "false" { arguments[argument] = .bool(false) }
                default:
                    break
                }
            }
            guard arguments != call.function.arguments else { return call }
            return ToolCall(function: call.function.replacingArguments(arguments), id: call.id)
        }
    }

    static func meansAbsent(_ value: JSONValue) -> Bool {
        switch value {
        case .null: return true
        case .string(let text):
            let word = text.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            return ["null", "none", "nil", "undefined"].contains(word)
        default: return false
        }
    }
}

/// App-side reader for tool calls a model wrote as text that the native parser
/// did not return: MiniCPM `<function name="…"><param name="…">`, Qwen-coder
/// `<function=…><parameter=…>`, `<function=…>{json}</function>` (MiMo) and
/// `<tool_call>{"name":…,"arguments":…}</tool_call>`. It runs for every model:
/// a call in any of these shapes is executed through the same tool router and
/// approvals as a native one, instead of ending the task. Examples inside
/// reasoning or code fences are ignored.
enum FunctionXMLToolCallPolicy {
    struct Extraction: Sendable {
        let calls: [ToolCall]
        let remainingText: String
    }

    static func extract(from text: String, initiallyInsideReasoning: Bool = false) -> Extraction {
        var calls: [ToolCall] = []
        var remaining = ""
        var cursor = text.startIndex
        for span in ToolCallScanner.scan(text, initiallyInsideReasoning: initiallyInsideReasoning) {
            guard span.complete, span.executable else { continue }
            let envelope = String(text[span.range])
            let body: String
            if envelope.hasPrefix("<tool_call>") {
                body = String(envelope.dropFirst("<tool_call>".count).dropLast("</tool_call>".count)).trimmingCharacters(in: .whitespacesAndNewlines)
            } else { body = envelope }
            guard let function = xmlFunction(body) ?? (envelope.hasPrefix("<tool_call>") ? jsonFunction(body) : nil) else { continue }
            remaining += text[cursor..<span.range.lowerBound]
            cursor = span.range.upperBound
            calls.append(ToolCall(function: function, id: "call_" + UUID().uuidString.lowercased()))
        }
        remaining += text[cursor...]
        return .init(calls: calls, remainingText: calls.isEmpty ? text : remaining.trimmingCharacters(in: .whitespacesAndNewlines))
    }

    static func xmlFunction(_ text: String, atem: Bool = false) -> ToolCall.Function? {
        let closing = atem ? "</atem:invoke>" : "</function>"
        guard let headerEnd = text.firstIndex(of: ">"), text.hasSuffix(closing) else { return nil }
        let header = String(text[..<headerEnd])
        let name: String
        if atem {
            guard let parsed = ToolCallScanner.namedHeader(in: text, at: text.startIndex, element: "atem:invoke") else { return nil }
            name = parsed.name
        } else if header.hasPrefix("<function=") { name = String(header.dropFirst(10)) }
        else {
            let prefix = atem ? "<atem:invoke name=\"" : "<function name=\""
            guard header.hasPrefix(prefix), header.hasSuffix("\"") else { return nil }
            name = String(header.dropFirst(prefix.count).dropLast())
        }
        guard validName(name) else { return nil }
        let body = String(text[text.index(after: headerEnd)..<text.index(text.endIndex, offsetBy: -closing.count)])
        guard let arguments = arguments(body, atem: atem) else { return nil }
        return .init(name: name, arguments: arguments.values, argumentOrder: arguments.order)
    }

    private static func validName(_ name: String) -> Bool {
        guard let first = name.utf8.first, (65...90).contains(first) || (97...122).contains(first) || first == 95 else { return false }
        return name.utf8.allSatisfy { (65...90).contains($0) || (97...122).contains($0) || (48...57).contains($0) || [95, 46, 45].contains($0) }
    }

    /// The values and, for tagged parameters, their names in written order.
    private static func arguments(_ body: String, atem: Bool = false) -> (values: [String: JSONValue], order: [String]?)? {
        let trimmed = body.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.hasPrefix("{") { return jsonObject(trimmed).map { ($0, nil) } }
        var arguments: [String: JSONValue] = [:]
        var order: [String] = []
        var cursor = body.startIndex
        while cursor < body.endIndex {
            while cursor < body.endIndex, body[cursor].isWhitespace { cursor = body.index(after: cursor) }
            if cursor == body.endIndex { break }
            let rest = body[cursor...]
            let name: String
            let start: String.Index
            let close: String
            if atem {
                guard let header = ToolCallScanner.namedHeader(in: body, at: cursor, element: "atem:parameter") else { return nil }
                name = header.name; start = header.end; close = "</atem:parameter>"
            } else {
                guard let prefix = ["<parameter name=\"", "<param name=\"", "<parameter=", "<param="].first(where: rest.hasPrefix),
                      let end = rest.firstIndex(of: ">") else { return nil }
                var parsed = String(body[body.index(cursor, offsetBy: prefix.count)..<end])
                if prefix.hasSuffix("\"") { guard parsed.hasSuffix("\"") else { return nil }; parsed.removeLast() }
                name = parsed; start = body.index(after: end)
                close = prefix.hasPrefix("<parameter") ? "</parameter>" : "</param>"
            }
            guard validName(name), arguments[name] == nil else { return nil }
            guard let end = ToolCallScanner.parameterEnd(in: body, start: start, closing: close, jsonValue: atem) else { return nil }
            let raw = String(body[start..<end.lowerBound])
            arguments[name] = .string(atem ? raw : value(raw))
            order.append(name)
            cursor = end.upperBound
        }
        return (arguments, order)
    }

    private static func jsonFunction(_ body: String) -> ToolCall.Function? {
        guard let object = jsonObject(body), case .string(let name)? = object["name"] else { return nil }
        switch object["arguments"] ?? object["parameters"] {
        case .object(let arguments)?: return .init(name: name, arguments: arguments)
        case .string(let encoded)?:
            guard let arguments = jsonObject(encoded) else { return nil }
            return .init(name: name, arguments: arguments)
        default: return .init(name: name, arguments: [:])
        }
    }

    private static func jsonObject(_ text: String) -> [String: JSONValue]? {
        guard case .object(let object)? = try? JSONDecoder().decode(JSONValue.self, from: Data(text.utf8))
        else { return nil }
        return object
    }

    private static func value(_ raw: String) -> String {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.hasPrefix("<![CDATA["), trimmed.hasSuffix("]]>") {
            return String(trimmed.dropFirst(9).dropLast(3))
        }
        var value = raw
        if value.hasPrefix("\n") { value.removeFirst() }
        if value.hasSuffix("\n") { value.removeLast() }
        return value.replacingOccurrences(of: "&lt;", with: "<")
            .replacingOccurrences(of: "&gt;", with: ">")
            .replacingOccurrences(of: "&quot;", with: "\"")
            .replacingOccurrences(of: "&apos;", with: "'")
            .replacingOccurrences(of: "&amp;", with: "&")
    }
}

enum AgentTurnEvent: Sendable {
    /// MLX appends the complete structured call batch here. GGUF appends a
    /// text-only pass here, and call envelopes at each toolRequest instead.
    case assistantPass(AgentTurnPassResult)
    case toolRequest(ToolCall, generatedInPass: Bool)
    case toolResponse(ToolCall, String)
    case instruction(String)
    /// App-owned planning/access reminders are instructions, never tool output.
    case planningInstruction(String)
    /// An actual owner correction, distinct from app-generated recovery notices.
    case ownerInstruction(String)
    case beginResponseSegment
    case discardResponseAttempt
    case restoreInterruptedPass
    case publishFallback(String)
}

/// Each generate invocation executes precisely one engine pass. The adapter
/// cannot dispatch tools, continue generation or select another phase.
@MainActor
struct AgentTurnAdapter {
    let toolNames: Set<String>
    let onPassControl: (AgentPassControl?) -> Void
    let interruptedPass: (AgentPassCapture, AgentTurnPassResult?) async throws -> AgentTurnPassResult
    let generate: (AgentTurnPassRequest) async throws -> AgentTurnPassResult
    let apply: (AgentTurnEvent) async throws -> Void
    let finishPass: (_ cancel: Bool) async -> Void
    let observePass: (AgentTurnPassResult) -> Void
    let recordWallTime: (AgentPassWallTime) async -> Void
    let recoverContextOverflow: (Error) async throws -> Bool

    init(
        toolNames: Set<String> = [],
        generate: @escaping (AgentTurnPassRequest) async throws -> AgentTurnPassResult,
        apply: @escaping (AgentTurnEvent) async throws -> Void,
        finishPass: @escaping (_ cancel: Bool) async -> Void,
        observePass: @escaping (AgentTurnPassResult) -> Void = { _ in },
        recordWallTime: @escaping (AgentPassWallTime) async -> Void = { _ in },
        recoverContextOverflow: @escaping (Error) async throws -> Bool = { _ in false },
        onPassControl: @escaping (AgentPassControl?) -> Void = { _ in },
        interruptedPass: @escaping (AgentPassCapture, AgentTurnPassResult?) async throws -> AgentTurnPassResult = { capture, previous in
            return AgentTurnPassResult(calls: previous?.calls ?? capture.calls, transcriptText: previous?.transcriptText ?? "",
                visibleText: previous?.visibleText ?? "", stop: .cancelled, wasInterrupted: true)
        }
    ) {
        self.onPassControl = onPassControl
        self.interruptedPass = interruptedPass
        self.toolNames = toolNames
        self.generate = generate
        self.apply = apply
        self.finishPass = finishPass
        self.observePass = observePass
        self.recordWallTime = recordWallTime
        self.recoverContextOverflow = recoverContextOverflow
    }
}

/// Goal admission is persisted by the run owner before inference. Verification
/// may finish a task without spending another model pass on a success claim.
struct AgentGoalTurnControl: Sendable {
    let maximumPasses: Int
    let beforePass: @Sendable () async throws -> String?
    let afterStep: @Sendable () async throws -> String?
}

/// Approval, durable receipts and completion contracts remain with AgentLoop
/// and its persistence fence. Safe defaults cannot complete a parent run.
@MainActor
struct AgentRepetitionAuthority {
    var progress: @MainActor () async -> UInt64
    var record: @MainActor (UUID, UInt64, AgentRepetitionReceipt, String) async throws -> Int
    var takeInstruction: @MainActor () async throws -> String?
    var acknowledge: @MainActor () async throws -> Void
}

@MainActor
struct AgentActionRecoveryAuthority {
    let loop: AgentRuntime.AgentLoop
    let onState: AgentRuntime.AgentLoop.StateSink
    var checkPersistence: () throws -> Void = {}
    var checksToolObligations = true

    func needsHeadingReminder(visibleTools: Set<String>) async -> Bool {
        guard checksToolObligations, let state = await loop.productionSnapshot() else { return false }
        return !AgentRuntime.AgentCompletionGate.hasSuccessfulToolWork(state)
            && AgentRuntime.AgentCompletionGate.hasPendingToolWork(state, visibleTools: visibleTools)
    }

    func takeReminder() async throws -> Bool {
        let allowed = await loop.takeActionPromiseReminder(onState: onState)
        try checkPersistence()
        return allowed
    }
}

@MainActor
struct AgentTurnAuthority {
    let dispatch: (ToolCall) async throws -> String
    let reviewWindowCompletion: ((String) async -> AgentRuntime.CompletionReview)?
    let reviewTextCompletion: (String) async -> AgentRuntime.CompletionReview
    /// Reviews a text-only answer from a pass that offered tools. Unlike
    /// finalization review it may ask the model to act on a promise.
    let reviewToolPassAnswer: ((String) async -> AgentRuntime.CompletionReview)?
    let requestPostVerificationFinalization: () async -> AgentRuntime.PostVerificationFinalizationReview
    let reasoningRecoveryBudget: AgentReasoningRecoveryBudget?
    let onActivity: (RunActivityState, String) async -> Void
    let cachedFinalizationPrompt: () async -> String?
    let verifiedResultsFallback: () async -> String?
    let requestReasoningRecovery: (() async -> Bool)?
    let goalControl: AgentGoalTurnControl?
    let steeringBoundary: (@MainActor () async throws -> String?)?
    let runControlBoundary: (@MainActor () throws -> Void)?
    let planFreshnessReminder: (@MainActor () async -> String?)?
    let planFinalReminder: (@MainActor () async -> String?)?
    let acknowledgeRepetitionInstruction: (@MainActor () async throws -> Void)?
    let takeRepetitionInstruction: (@MainActor () async throws -> String?)?
    let generationProgress: (@MainActor () async -> UInt64)?
    let recordRepetition: (@MainActor (UUID, UInt64, AgentRepetitionReceipt, String) async throws -> Int)?
    /// Whether the next pass plans or acts; both reason with the chosen limit.
    /// Asked once per pass with whether it is the run's first and whether the
    /// user has just changed the instruction; nil, or a nil answer, leaves the
    /// pass unmarked.
    let reasoningBudgetKind: (@MainActor (_ firstPass: Bool, _ ownerInstruction: Bool) async -> AgentReasoningBudgetKind?)?
    let harness: AgentHarnessRunMonitor?
    /// Asked on the producer when a streamed `write_file` has named its path.
    /// Armed only together with `refuseStreamedWrite`.
    let streamedWriteGuard: AgentStreamedWriteGuard?
    /// Records the call the guard stopped as a failed tool result, with no provider.
    let refuseStreamedWrite: (@MainActor (ToolCall, AgentWriteRefusal) async throws -> String)?
    /// Told when a pass is over and its calls have run: the harness logs it and
    /// says what happens next (a warning, a stop, an answer not taken).
    let passFinished: (@MainActor (AgentTurnPassReport) async -> AgentHarnessPassDecision)?
    /// Whether the call that just ran failed: the pass's later calls are then
    /// not run (spec 7.1). Nil runs every call, as before the harness.
    let lastCallFailed: (@MainActor () -> Bool)?
    let actionRecovery: AgentActionRecoveryAuthority?

    init(
        dispatch: @escaping (ToolCall) async throws -> String,
        reviewTextCompletion: @escaping (String) async -> AgentRuntime.CompletionReview = { _ in
            .terminalFailure(["Agent completion review is unavailable"])
        },
        reviewWindowCompletion: ((String) async -> AgentRuntime.CompletionReview)? = nil,
        requestPostVerificationFinalization: @escaping () async -> AgentRuntime.PostVerificationFinalizationReview = {
            .unavailable(["Agent completion review is unavailable"])
        },
        reasoningRecoveryBudget: AgentReasoningRecoveryBudget? = nil,
        onActivity: @escaping (RunActivityState, String) async -> Void = { _, _ in },
        cachedFinalizationPrompt: @escaping () async -> String? = { nil },
        verifiedResultsFallback: @escaping () async -> String? = { nil },
        requestReasoningRecovery: (() async -> Bool)? = nil,
        reviewToolPassAnswer: ((String) async -> AgentRuntime.CompletionReview)? = nil,
        goalControl: AgentGoalTurnControl? = nil,
        steeringBoundary: (@MainActor () async throws -> String?)? = nil,
        runControlBoundary: (@MainActor () throws -> Void)? = nil,
        planFreshnessReminder: (@MainActor () async -> String?)? = nil,
        planFinalReminder: (@MainActor () async -> String?)? = nil,
        generationProgress: (@MainActor () async -> UInt64)? = nil,
        recordRepetition: (@MainActor (UUID, UInt64, AgentRepetitionReceipt, String) async throws -> Int)? = nil,
        takeRepetitionInstruction: (@MainActor () async throws -> String?)? = nil,
        acknowledgeRepetitionInstruction: (@MainActor () async throws -> Void)? = nil,
        reasoningBudgetKind: (@MainActor (_ firstPass: Bool, _ ownerInstruction: Bool) async -> AgentReasoningBudgetKind?)? = nil,
        harness: AgentHarnessRunMonitor? = nil,
        streamedWriteGuard: AgentStreamedWriteGuard? = nil,
        refuseStreamedWrite: (@MainActor (ToolCall, AgentWriteRefusal) async throws -> String)? = nil,
        passFinished: (@MainActor (AgentTurnPassReport) async -> AgentHarnessPassDecision)? = nil,
        lastCallFailed: (@MainActor () -> Bool)? = nil,
        actionRecovery: AgentActionRecoveryAuthority? = nil
    ) {
        self.passFinished = passFinished
        self.lastCallFailed = lastCallFailed
        self.actionRecovery = actionRecovery
        self.reasoningBudgetKind = reasoningBudgetKind
        self.harness = harness
        self.streamedWriteGuard = streamedWriteGuard
        self.refuseStreamedWrite = refuseStreamedWrite
        self.acknowledgeRepetitionInstruction = acknowledgeRepetitionInstruction
        self.takeRepetitionInstruction = takeRepetitionInstruction
        self.generationProgress = generationProgress; self.recordRepetition = recordRepetition
        self.dispatch = dispatch
        self.reviewTextCompletion = reviewTextCompletion
        self.reviewWindowCompletion = reviewWindowCompletion
        self.reviewToolPassAnswer = reviewToolPassAnswer
        self.requestPostVerificationFinalization = requestPostVerificationFinalization
        self.reasoningRecoveryBudget = reasoningRecoveryBudget
        self.onActivity = onActivity
        self.cachedFinalizationPrompt = cachedFinalizationPrompt
        self.verifiedResultsFallback = verifiedResultsFallback
        self.requestReasoningRecovery = requestReasoningRecovery
        self.goalControl = goalControl
        self.steeringBoundary = steeringBoundary
        self.runControlBoundary = runControlBoundary
        self.planFreshnessReminder = planFreshnessReminder
        self.planFinalReminder = planFinalReminder
    }
}

struct AgentTurnProfile: Sendable {
    enum Mode: Sendable { case parent, child }
    let mode: Mode
    let backend: AgentTurnBackend?
    let prompt: String
    let overviewRequest: Bool
    let forceCouncilSynthesis: Bool
    let maximumPasses: Int
    let stepLimit: Int
    let forcesDirectAnswer: Bool
    let disablesThinking: Bool
    let forcesSingleToolFreePass: Bool
    let allowsComputerPartialReport: Bool

    static func parent(
        backend: AgentTurnBackend,
        prompt: String = "",
        overviewRequest: Bool = false,
        forceCouncilSynthesis: Bool = false,
        maximumPasses: Int? = nil,
        allowsComputerPartialReport: Bool = false
    ) -> Self {
        let fixedPasses = AgentContinuationPolicy.maximumLengthContinuations
            + AgentRuntime.AgentCompletionGate.maximumCorrectionsPerProgressState
            + AgentRuntime.AgentCompletionGate.maximumPostVerificationFinalizations
        return Self(
            mode: .parent, backend: backend, prompt: prompt,
            overviewRequest: overviewRequest, forceCouncilSynthesis: forceCouncilSynthesis,
            maximumPasses: max(0, maximumPasses ?? AgentReasoningRecoveryPolicy.maximumPasses(
                toolCallLimit: RunToolCallBudget.defaultLimit, fixedPasses: fixedPasses
            )),
            stepLimit: 0, forcesDirectAnswer: false, disablesThinking: false,
            forcesSingleToolFreePass: false,
            allowsComputerPartialReport: allowsComputerPartialReport
        )
    }

    static func child(
        stepLimit: Int,
        forcesDirectAnswer: Bool = false,
        disablesThinking: Bool = false,
        forcesSingleToolFreePass: Bool = false
    ) -> Self {
        let limit = max(0, stepLimit)
        let finalizationPasses = GGUFToolProtocol.maximumMalformedCallRecoveries + 2
        return Self(
            mode: .child, backend: nil, prompt: "", overviewRequest: false,
            forceCouncilSynthesis: false,
            maximumPasses: min(limit, Int.max - finalizationPasses) + finalizationPasses,
            stepLimit: limit, forcesDirectAnswer: forcesDirectAnswer,
            disablesThinking: disablesThinking,
            forcesSingleToolFreePass: forcesSingleToolFreePass,
            allowsComputerPartialReport: false
        )
    }
}

@MainActor
private final class AgentPreparationDelivery {
    var isOpen = true
    var delivered = false
}

/// One scheduler for parent, delegated and Council-role inference. The driver
/// appends model turns and tool results until an answer, Stop or runtime error.
@MainActor
enum AgentTurnDriver {
    static func run(
        profile: AgentTurnProfile,
        adapter: AgentTurnAdapter,
        authority: AgentTurnAuthority,
        activeClock: AgentPlanning.ActiveClock? = nil,
        checkpointActiveTime: (@MainActor () async -> Void)? = nil
    ) async throws -> String {
        activeClock?.start()
        defer { activeClock?.stop() }
        return try await AgentPlanning.$activeClock.withValue(activeClock ?? AgentPlanning.activeClock) {
            do {
                let answer = try await AgentPassTimingScope.$current.withValue(AgentPassTiming()) {
                    try await runMeasured(profile: profile, adapter: adapter, authority: authority)
                }
                activeClock?.stop()
                await checkpointActiveTime?()
                return answer
            } catch {
                activeClock?.stop()
                await checkpointActiveTime?()
                throw error
            }
        }
    }

    private static func runMeasured(profile: AgentTurnProfile, adapter: AgentTurnAdapter,
                                    authority: AgentTurnAuthority) async throws -> String {
        var passIndex = 0
        var answeringSteeringMessage = false
        var localRepetitions = 0
        var localSuccessfulWork = false
        var localActionReminders = 0
        var deliveredRecoveryInstruction = false
        var reasoningRepetitionRetry = false
        // The user's changed instruction makes the next pass a planning pass.
        var ownerInstructionPending = false
        // A pass repeated after context recovery keeps the kind it was given.
        var repeatedPassKind: (decided: Bool, kind: AgentReasoningBudgetKind?) = (false, nil)
        /// A stop ends the run; a warning is said before the next pass.
        func follow(_ decision: AgentHarnessPassDecision) async throws {
            if let stop = decision.stopReport { throw AgentRepetitionPause(harnessReport: stop) }
            if let text = decision.instruction { try await adapter.apply(.instruction(text)) }
        }
        while true {
            try Task.checkCancellation()
            if let correction = try await authority.steeringBoundary?() {
                try await adapter.apply(.ownerInstruction(correction))
                try await adapter.apply(.beginResponseSegment)
                answeringSteeringMessage = true
                ownerInstructionPending = true
            }
            if let reminder = await authority.planFreshnessReminder?() {
                try await adapter.apply(.planningInstruction(reminder))
            }
            if !deliveredRecoveryInstruction, let instruction = try await authority.takeRepetitionInstruction?() {
                try await adapter.apply(.instruction(instruction))
                deliveredRecoveryInstruction = true
                // The next pass thinks within a short limit only after a loop inside the
                // reasoning itself (`recordRepetitionIfNeeded` says so). A pass cut in
                // its answer or tool call, or at its length limit, keeps the user's reasoning limit.
            }
            let progressBeforeGeneration = await authority.generationProgress?() ?? 0
            var pass: AgentTurnPassResult
            let preparation = AgentPreparationDelivery()
            let control = AgentPassControl(passID: UUID(), passIndex: passIndex)
            let passKind: AgentReasoningBudgetKind?
            if repeatedPassKind.decided {
                passKind = repeatedPassKind.kind
            } else {
                passKind = await authority.reasoningBudgetKind?(passIndex == 0, ownerInstructionPending)
            }
            repeatedPassKind = (false, nil)
            ownerInstructionPending = false
            control.capture.reasoningBudgetKind = passKind
            if let harness = authority.harness {
                control.capture.phaseForGeneration = { harness.phaseForGeneration(kind: $0, firstPass: $1) }
            }
            if authority.refuseStreamedWrite != nil { control.capture.streamedWriteGuard = authority.streamedWriteGuard }
            let isRepetitionRetry = reasoningRepetitionRetry
            reasoningRepetitionRetry = false
            let generation = Task { @MainActor in
                try await AgentPassScope.$repetitionRetry.withValue(isRepetitionRetry) {
                    try await AgentPassScope.$current.withValue(control.capture) {
                        try await adapter.generate(AgentTurnPassRequest(passIndex: passIndex, passID: control.passID, preGeneration: {
                            try Task.checkCancellation()
                            guard preparation.isOpen, let text = try await authority.steeringBoundary?() else { return nil }
                            try await adapter.apply(.ownerInstruction(text))
                            try await adapter.apply(.beginResponseSegment)
                            preparation.delivered = true
                            if control.capture.reasoningBudgetKind != nil { control.capture.reasoningBudgetKind = .plan }
                            return text
                        }))
                    }
                }
            }
            control.bind { generation.cancel() }
            adapter.onPassControl(control)
            var joined = false
            do {
                pass = try await withTaskCancellationHandler {
                    try await generation.value
                } onCancel: { generation.cancel() }
                preparation.isOpen = false
            } catch {
                preparation.isOpen = false
                if preparation.delivered { answeringSteeringMessage = true }
                await adapter.finishPass(true)
                joined = true
                control.finish(); adapter.onPassControl(nil)
                if let timing = AgentPassTimingScope.current?.advance() { await adapter.recordWallTime(timing) }
                try Task.checkCancellation()
                try authority.runControlBoundary?()
                if control.capture.streamedWriteRefusal != nil, error is CancellationError {
                    // The producer ended the pass at a refused write_file; what
                    // it finished before that is on the capture.
                    pass = AgentTurnPassResult(calls: control.capture.calls, transcriptText: "", visibleText: "",
                                               stop: .cancelled)
                } else if control.capture.wasRequested, error is CancellationError {
                    pass = try await adapter.interruptedPass(control.capture, nil)
                } else {
                    if try await adapter.recoverContextOverflow(error) {
                        reasoningRepetitionRetry = isRepetitionRetry
                        repeatedPassKind = (true, passKind)
                        continue
                    }
                    if let failure = error as? ExternalAgentProtocol.Failure, case .malformedCall = failure {
                        let report = AgentTurnPassReport(passIndex: passIndex, kind: control.capture.reasoningBudgetKind ?? passKind,
                            ending: .nudge, callCount: 0, answerText: "", inspectionPassID: nil)
                        try await follow(await authority.passFinished?(report) ?? .proceed)
                        try await adapter.apply(.instruction(childMalformedPrompt))
                        await authority.onActivity(.text(childMalformedPrompt), childMalformedPrompt)
                        passIndex += 1
                        continue
                    }
                    throw error
                }
            }
            if !joined {
                await adapter.finishPass(pass.stop == .cancelled || control.capture.wasRequested)
                control.finish(); adapter.onPassControl(nil)
                if let timing = AgentPassTimingScope.current?.advance() { await adapter.recordWallTime(timing) }
                try Task.checkCancellation()
                try authority.runControlBoundary?()
                if control.capture.wasRequested, control.capture.streamedWriteRefusal == nil {
                    pass = try await adapter.interruptedPass(control.capture, pass)
                }
            }
            try Task.checkCancellation()
            // A write_file stopped at its path becomes an ordinary pass whose
            // last call fails with the refusal; nothing was or will be written.
            var refusedWrite: (call: ToolCall, refusal: AgentWriteRefusal)?
            if let refusal = control.capture.streamedWriteRefusal, authority.refuseStreamedWrite != nil {
                let refused = AgentWriteDiscipline.refusedPass(pass, refusal: refusal, toolNames: adapter.toolNames)
                pass = refused.pass
                refusedWrite = (refused.call, refusal)
            }
            if pass.stop == .cancelled, !pass.wasInterrupted { throw CancellationError() }
            // An explicit handoff Pause takes effect before another action.
            // Ordinary messages remain at the next full-pass boundary.
            try authority.runControlBoundary?()
            if !pass.wasInterrupted || control.capture.hasGeneratedUnits {
                try await authority.acknowledgeRepetitionInstruction?()
                deliveredRecoveryInstruction = false
            }
            func recordRepetitionIfNeeded() async throws {
                guard control.capture.repetitionCountsAsStop, var repeated = control.capture.repetition?.receipt else { return }
                reasoningRepetitionRetry = repeated.zone == "reasoning"
                repeated.cacheRetention = control.capture.cacheRetention
                deliveredRecoveryInstruction = false
                let count: Int
                if let record = authority.recordRepetition {
                    count = try await record(control.passID, progressBeforeGeneration, repeated, pass.transcriptText)
                } else {
                    localRepetitions += 1; count = localRepetitions
                }
                if authority.takeRepetitionInstruction == nil {
                    try await adapter.apply(.instruction(AgentRepetitionReceipt.instruction))
                }
                // With the harness watching, its ladder (D3s) decides for the cuts it counts.
                // A cut inside a tool call's arguments (file content) is not one of them, so
                // the older pause after three still stops that loop.
                let harnessCounts = authority.passFinished != nil && repeated.zone != "tool_arguments"
                if !harnessCounts, count >= AgentRepetitionPause.maximumConsecutivePasses { throw AgentRepetitionPause() }
            }
            let isSteeringResponse = answeringSteeringMessage || preparation.delivered
            answeringSteeringMessage = false
            adapter.observePass(pass)
            let reportedPassIndex = passIndex
            passIndex += 1
            func report(_ ending: AgentTurnPassReport.Ending) async -> AgentHarnessPassDecision {
                var report = AgentTurnPassReport(
                    passIndex: reportedPassIndex, kind: control.capture.reasoningBudgetKind ?? passKind, ending: ending,
                    callCount: pass.calls.count,
                    answerText: ToolCallMarkupPresentationPolicy.visibleText(ThinkingParser.parse(pass.answerText).answer,
                                                                            toolNames: adapter.toolNames),
                    inspectionPassID: pass.inspectionPassID)
                // A cut inside a tool call's arguments (file content) is not a prose loop.
                report.repetitionCut = control.capture.repetition.map { $0.receipt.zone != "tool_arguments" } ?? false
                report.prefixDigest = pass.prefixDigest
                return await authority.passFinished?(report) ?? .proceed
            }
            // Incomplete reasoning and malformed requests are not useful
            // history. Keep only visible text and complete calls so the next
            // pass cannot imitate an unclosed channel or broken tool marker.
            let historyPass: AgentTurnPassResult
            let rawAnswer = ThinkingParser.parse(pass.answerText, preservingAnswerIndentation: true).answer
            let hasUnparsedMarkup = ToolCallMarkupPresentationPolicy.containsMarkup(in: pass.visibleText, toolNames: adapter.toolNames)
                || ToolCallMarkupPresentationPolicy.containsMarkup(in: rawAnswer, toolNames: adapter.toolNames)
            let malformedWithoutCalls = (pass.malformedToolIntent || hasUnparsedMarkup) && pass.calls.isEmpty
            if !pass.wasInterrupted, pass.endedInsideReasoning || pass.stop == .length || malformedWithoutCalls {
                // A template can open reasoning before generation, so its
                // unfinished display text need not contain any markup.
                let visible = pass.endedInsideReasoning || malformedWithoutCalls
                    ? "" : ToolCallMarkupPresentationPolicy.visibleText(ThinkingParser.parse(pass.visibleText).answer, toolNames: adapter.toolNames)
                historyPass = AgentTurnPassResult(calls: pass.calls,
                    transcriptText: visible, visibleText: visible, answerText: visible,
                    stop: pass.stop, malformedToolIntent: pass.malformedToolIntent)
            } else {
                historyPass = pass
            }
            if !pass.calls.isEmpty {
                try await adapter.apply(.assistantPass(historyPass))
                var approvalInstructions: [String] = []
                for (index, call) in pass.calls.enumerated() {
                    try Task.checkCancellation()
                    try await adapter.apply(.toolRequest(call, generatedInPass: true))
                    let captured = ApprovalInstructionCapture()
                    let result: String
                    if let refusedWrite, refusedWrite.call.id == call.id, let refuse = authority.refuseStreamedWrite {
                        result = try await refuse(call, refusedWrite.refusal)
                    } else {
                        result = try await ApprovalInstructionScope.$current.withValue(captured) {
                            try await measuredDispatch(authority: authority, call: call)
                        }
                        if authority.actionRecovery == nil, authority.lastCallFailed?() == false {
                            if AgentActionPromisePolicy.startsWork(call.function.name) { localSuccessfulWork = true }
                            // Progress gives the reminders back: the budget bounds one stall.
                            if call.function.name != AgentPlanning.toolName { localActionReminders = 0 }
                        }
                    }
                    try Task.checkCancellation()
                    // The one place a tool's observation becomes prompt content.
                    try await adapter.apply(.toolResponse(call, PromptMarkerBoundary.inert(result)))
                    // A failed call makes the calls planned after it doubtful: they are
                    // returned unrun, and the model sees the failure first (spec 7.1).
                    if captured.instruction == nil, index + 1 < pass.calls.count, authority.lastCallFailed?() == true {
                        for sibling in pass.calls.dropFirst(index + 1) {
                            try await adapter.apply(.toolRequest(sibling, generatedInPass: true))
                            try await adapter.apply(.toolResponse(sibling, AgentTurnDriver.skippedAfterFailure))
                        }
                        break
                    }
                    if let instruction = captured.instruction {
                        approvalInstructions.append(ApprovalInstructionScope.modelInstruction(instruction))
                        // A declined approval with a replacement instruction ends
                        // this batch. Ordinary queued messages wait for all calls.
                        for sibling in pass.calls.dropFirst(index + 1) {
                            try await adapter.apply(.toolRequest(sibling, generatedInPass: true))
                            try await adapter.apply(.toolResponse(sibling, "Not executed: the user changed the instruction. Reconsider this action."))
                        }
                        break
                    }
                }
                if !approvalInstructions.isEmpty {
                    try await adapter.apply(.ownerInstruction(approvalInstructions.joined(separator: "\n\n")))
                    ownerInstructionPending = true
                }
                try await follow(await report(pass.wasInterrupted ? .interrupted : .calls))
                try await recordRepetitionIfNeeded()
                try await adapter.apply(.beginResponseSegment)
                continue
            }
            if pass.wasInterrupted {
                try await adapter.apply(.assistantPass(historyPass))
                try await follow(await report(.interrupted))
                try await recordRepetitionIfNeeded()
                try await adapter.apply(.beginResponseSegment)
                continue
            }
            let visibleAnswer = ToolCallMarkupPresentationPolicy.visibleText(rawAnswer, toolNames: adapter.toolNames)
            let answer = visibleAnswer.trimmingCharacters(in: .whitespacesAndNewlines)
            let cleanAnswer = pass.stop != .length && !pass.endedInsideReasoning
                && !pass.malformedToolIntent && !hasUnparsedMarkup && pass.interruption == nil && !answer.isEmpty
            var retryAction = false
            if cleanAnswer, !isSteeringResponse {
                let heading = !adapter.toolNames.isEmpty && AgentActionPromisePolicy.endsWithStepHeading(visibleAnswer)
                let promise = !heading && AgentActionPromisePolicy.promise(in: visibleAnswer) != nil
                var headingNeedsTool = false
                if heading {
                    if let recovery = authority.actionRecovery {
                        headingNeedsTool = await recovery.needsHeadingReminder(visibleTools: adapter.toolNames)
                    } else if !localSuccessfulWork {
                        headingNeedsTool = AgentRuntime.AgentCompletionGate.requestsToolWork(profile.prompt,
                                                                                             visibleTools: adapter.toolNames)
                    }
                }
                if promise || headingNeedsTool {
                    if adapter.toolNames.isEmpty {
                        retryAction = promise
                    } else if let recovery = authority.actionRecovery {
                        retryAction = try await recovery.takeReminder()
                    } else if localActionReminders < AgentActionPromisePolicy.maximumReminders {
                        localActionReminders += 1
                        retryAction = true
                    }
                }
            }
            if cleanAnswer, !retryAction {
                if let message = try await authority.steeringBoundary?() {
                    let decision = await report(.continued)
                    try await adapter.apply(.assistantPass(historyPass))
                    try await follow(decision)
                    try await adapter.apply(.ownerInstruction(message))
                    try await adapter.apply(.beginResponseSegment)
                    answeringSteeringMessage = true
                    ownerInstructionPending = true
                    continue
                }
                if isSteeringResponse {
                    let decision = await report(.continued)
                    try await adapter.apply(.assistantPass(historyPass))
                    try await follow(decision)
                    try await adapter.apply(.instruction("Continue the task after answering the user's message."))
                    try await adapter.apply(.beginResponseSegment)
                    answeringSteeringMessage = false
                    continue
                }
                let windowReview = await authority.reviewWindowCompletion?(answer) ?? .proceed
                try Task.checkCancellation()
                switch windowReview {
                case .proceed: break
                case .retry(let prompt, _):
                    let decision = await report(.continued)
                    try await adapter.apply(.assistantPass(historyPass))
                    try await follow(decision)
                    try await adapter.apply(.instruction(prompt))
                    try await adapter.apply(.beginResponseSegment)
                    continue
                case .incompleteReport(let text):
                    _ = await report(.answer)
                    return text
                case .terminalFailure(let remaining): throw ToolExecutionError.terminal(remaining)
                case .permissionDeclined: throw ToolExecutionError.permissionDeclined
                case .stoppedWithoutAction(let detail): throw ToolExecutionError.stoppedWithoutAction(detail)
                }
                if let reminder = await authority.planFinalReminder?() {
                    try Task.checkCancellation()
                    let decision = await report(.continued)
                    try await adapter.apply(.assistantPass(historyPass))
                    try await follow(decision)
                    try await adapter.apply(.planningInstruction(reminder))
                    try await adapter.apply(.beginResponseSegment)
                    continue
                }
                try Task.checkCancellation()
                let decision = await report(.answer)
                // An answer that passed the completion review ends the run; a stop the
                // harness decided on this same pass (its time budget, a repeated answer)
                // does not throw it away.
                if decision.rejectsAnswer {
                    try await adapter.apply(.assistantPass(historyPass))
                    try await follow(decision)
                    try await adapter.apply(.beginResponseSegment)
                    continue
                }
                return answer
            }
            if !historyPass.transcriptText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                try await adapter.apply(.assistantPass(historyPass))
            }
            let nudge = malformedWithoutCalls ? childMalformedPrompt : continuationNudge
            try await follow(await report(.nudge))
            try await adapter.apply(.instruction(nudge))
            await authority.onActivity(malformedWithoutCalls ? .text(childMalformedPrompt) : .text("Finishing…"), nudge)
            try await adapter.apply(.beginResponseSegment)
        }
    }

    static func measuredDispatch(authority: AgentTurnAuthority, call: ToolCall) async throws -> String {
        let span = AgentPassTimingScope.current?.clock.begin(.toolExecution)
        defer { span?.end() }
        return try await authority.dispatch(PromptMarkerBoundary.restored(call))
    }

    nonisolated static let continuationNudge = "If the task is complete, give the final answer now; otherwise make the next tool call."
    nonisolated static let skippedAfterFailure = "Not executed: a previous call in this response failed. Read its result, then decide this call again."

    /// Correct the dialect the model actually attempted, including its string
    /// delimiters; Gemma literal strings are not JSON strings.
    static func malformedPrompt(isChild: Bool, output: String) -> String {
        if GemmaToolProtocol.containsCallIntent(output) {
            // Taking a bare value through the last brace could silently absorb
            // another argument. Ask for delimiters instead of guessing its data.
            return """
                Your previous Gemma tool call could not be read and was not executed. Retry with one complete call: <|tool_call>call:tool_name{key:<|"|>literal text<|"|>}<tool_call|>.
                Wrap every string, including paths and file content, in <|"|> markers; commas, colons, braces, quotes and newlines inside them are literal. Use native objects, arrays, numbers, true, false or null for other values. Do not use bare strings or JSON string quotes, and do not add prose to the call.
                """
        }
        let base = isChild ? childMalformedPrompt : parentMalformedPrompt
        guard output.contains(DefaultToolProtocol.opening) else { return base }
        return base + "\nThe exact shape is " + DefaultToolProtocol.opening
            + #"[{"name":"tool_name","arguments":{"key":"value"}}]"# + DefaultToolProtocol.closing
            + " — \"name\" beside \"arguments\", never inside it, and every bracket closed."
    }

    private static let childMalformedPrompt =
        "The previous tool call was unreadable and was not executed. Use the declared tool schema and call format."
    private static let parentMalformedPrompt = """
        Your previous tool call could not be read and was not executed. Retry with one well-formed call to a registered tool, in the exact tool-call format from your instructions, with valid JSON arguments. Do not add prose to the retry. If no tool is needed, answer in plain text.
        """
}
