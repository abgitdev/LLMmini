import Foundation
import MLXLMCommon

/// A pass may produce calls, but only the runtime may open another message or
/// supply their results. Marker selection uses rendered probe bytes, never
/// a model name, and does not modify the template.
enum AgentForeignRoleBoundaryPolicy {
    static let probeMessages: [[String: any Sendable]] = [
        ["role": "user", "content": "LLMiniRoleBoundaryProbeUser"],
        ["role": "assistant", "content": "LLMiniRoleBoundaryProbeAssistant"],
        ["role": "user", "content": "LLMiniRoleBoundaryProbeNextUser"]
    ]

    static func toolProbeMessages(name: String) -> [[String: any Sendable]] {
        var messages = Array(probeMessages.prefix(1))
        let function: [String: any Sendable] = ["name": name, "arguments": "{}"]
        let call: [String: any Sendable] = ["id": "role_boundary_probe", "type": "function", "function": function]
        messages.append(["role": "assistant", "content": "", "tool_calls": [call]])
        messages.append(["role": "tool", "name": name, "tool_call_id": "role_boundary_probe",
                         "content": "LLMiniRoleBoundaryProbeTool"])
        return messages
    }

    static func terminalTokenIDs(configuration: ModelConfiguration, tokenizer: any Tokenizer) -> Set<Int> {
        var ids = configuration.eosTokenIds
        if let id = tokenizer.eosTokenId { ids.insert(id) }
        if let id = tokenizer.unknownTokenId { ids.insert(id) }
        for token in configuration.extraEOSTokens {
            if let id = tokenizer.convertTokenToId(token) { ids.insert(id) }
        }
        return ids
    }

    static func markers(renderedProbe: String, renderedToolProbe: String? = nil) -> [String] {
        var markers: Set<String> = ["<tool_response>", "<|im_start|>"]
        // The delimiter immediately before a rendered role is the template's
        // turn opener (including templates whose assistant role is `model`).
        let rolePattern = #"(<[^<>\s]+>|\[[A-Z_]+\])(?:system|user|assistant|model|tool|function)(?=[\s<:])|(<\|?(?:system|user|assistant|model|tool|function)\|?>|\[(?:SYSTEM|USER|ASSISTANT|MODEL|TOOL|FUNCTION|INST)\])"#
        if let regex = try? NSRegularExpression(pattern: rolePattern) {
            for probe in [renderedProbe, renderedToolProbe ?? ""] {
                for sentinel in ["LLMiniRoleBoundaryProbeUser", "LLMiniRoleBoundaryProbeAssistant",
                                 "LLMiniRoleBoundaryProbeNextUser", "LLMiniRoleBoundaryProbeTool"] {
                    guard let content = probe.range(of: sentinel) else { continue }
                    let prefix = String(probe[..<content.lowerBound])
                    let ns = prefix as NSString
                    // Only the header nearest this synthetic content counts;
                    // a tool description may itself quote another role marker.
                    if let match = regex.matches(in: prefix, range: NSRange(location: 0, length: ns.length)).last {
                        let markerRange = match.range(at: 1).location != NSNotFound
                            ? match.range(at: 1) : match.range(at: 2)
                        let marker = ns.substring(with: markerRange)
                        let suffix = ns.substring(from: NSMaxRange(match.range))
                        let headerTail = suffix.range(of: #"\A(?:<[^<>]+>|\s|:)*\z"#, options: .regularExpression) != nil
                        if headerTail, !marker.hasPrefix("</") { markers.insert(marker) }
                    }
                }
            }
        }
        if let probe = renderedToolProbe, let content = probe.range(of: "LLMiniRoleBoundaryProbeTool"),
           let regex = try? NSRegularExpression(pattern: #"(<[^<>\s]+>)\s*\z"#) {
            let prefix = String(probe[..<content.lowerBound])
            let ns = prefix as NSString
            if let match = regex.firstMatch(in: prefix, range: NSRange(location: 0, length: ns.length)) {
                let marker = ns.substring(with: match.range(at: 1))
                // Channel/content delimiters can belong to the current assistant
                // turn. They do not identify a role without its header.
                if !marker.hasPrefix("</"), !marker.lowercased().contains("end"),
                   !marker.lowercased().contains("close"),
                   !["<|message|>", "<think>", "<|channel|>"].contains(marker) {
                    markers.insert(marker)
                }
            }
        }
        return markers.filter { !$0.isEmpty }.sorted { $0.count > $1.count }
    }
}

final class AgentForeignRoleBoundaryState: @unchecked Sendable {
    private let lock = NSLock()
    private var stopped = false
    func recordStop() { lock.lock(); stopped = true; lock.unlock() }
    var didStop: Bool { lock.lock(); defer { lock.unlock() }; return stopped }
}

/// Retains only an undecided marker prefix. Calls and fenced code pass through
/// unchanged; a foreign suffix is never delivered to the tool parser.
struct AgentForeignRoleBoundaryStream {
    private static let reasoningDelimiters = ReasoningSegmentTracker.openings + ReasoningSegmentTracker.closings
    /// Preserve candidate precedence while avoiding a full protocol scan for
    /// every ordinary prose character. Character keys retain Swift's canonical
    /// Unicode equivalence, just like String.hasPrefix.
    private struct CandidateCatalog {
        private let byFirstCharacter: [Character: [String]]
        private let emptyCandidates: [String]

        init(_ candidates: [String]) {
            emptyCandidates = candidates.filter(\.isEmpty)
            var groups: [Character: [String]] = [:]
            if emptyCandidates.isEmpty {
                for candidate in candidates {
                    if let first = candidate.first { groups[first, default: []].append(candidate) }
                }
            } else {
                // Keep even an explicitly supplied empty marker in its original
                // precedence position; ordinary policy markers are nonempty.
                for first in Set(candidates.compactMap(\.first)) {
                    groups[first] = candidates.filter { $0.isEmpty || $0.first == first }
                }
            }
            byFirstCharacter = groups
        }

        func candidates(for text: String) -> [String] {
            guard let first = text.first else { return emptyCandidates }
            return byFirstCharacter[first] ?? emptyCandidates
        }
    }
    private static let reasoningCandidates = CandidateCatalog(reasoningDelimiters)
    private static let envelopes: [(String, String)] = ToolCallMarkup.envelopes.map { ($0.opening, $0.closing) }
    private let markers: [String]
    private let proseCandidates: CandidateCatalog
    private let lineStartCandidates: CandidateCatalog
    private let tracksExampleQuotations: Bool
    private var exampleClosingQuote: Character?
    private var exampleEscaped = false
    private var exampleInlineWidth = 0
    private var exampleTickRun = 0
    private var examplePrevious: Character?
    private var reasoning: ReasoningSegmentTracker
    private var pending = ""
    private var envelopeClose: String?
    private var parameterClose: String?
    private var jsonStack: [Character] = []
    private var expectsJSON = false
    private var gemmaLiteral = false
    private var quoted: Character?
    private var escaped = false
    private var inlineCodeWidth = 0
    private var inlineTickRun = 0
    private var inlineEscaped = false
    private var fence: Character?
    private var fenceWidth = 0
    private var openingFenceRun = false
    private var fenceOpeningLine = false
    private var closingFenceWidth = 0
    private var closingFencePossible = true
    private var closingFenceTrailingWhitespace = false
    private var lineIndent = 0
    private var lineOnlyWhitespace = true
    private var onlyWhitespace = true
    private(set) var didStop = false
    var hasPending: Bool { !pending.isEmpty }
    var isInsideExampleQuotation: Bool { exampleClosingQuote != nil }
    /// Inside a fenced block or inline code of the answer: a call written
    /// there is an example, not a call.
    var isInsideCodeExample: Bool { !reasoning.isReasoning && (fence != nil || inlineCodeWidth > 0) }
    var repetitionZone: String {
        if reasoning.isReasoning { return "reasoning" }
        return envelopeClose != nil || parameterClose != nil || !jsonStack.isEmpty || expectsJSON
            ? "tool_arguments" : "answer"
    }

    init(markers: [String], renderedSuffix: String = "", tracksExampleQuotations: Bool = false) {
        self.markers = markers
        let candidates = Self.reasoningDelimiters + markers + Self.envelopes.map(\.0)
            + ["[TOOL_CALLS]", "[ARGS]", "<|python_tag|>", "<|tool_call_argument_begin|>", "<arg_value>"]
        proseCandidates = CandidateCatalog(candidates)
        lineStartCandidates = CandidateCatalog(candidates + ["```", "~~~"])
        self.tracksExampleQuotations = tracksExampleQuotations
        reasoning = ReasoningSegmentTracker(renderedSuffix: renderedSuffix)
    }

    mutating func consume(_ text: String) -> String {
        guard !didStop else { return "" }
        pending += text
        var output = ""
        while !pending.isEmpty {
            if reasoning.isReasoning {
                let candidates = Self.reasoningCandidates.candidates(for: pending)
                if let delimiter = candidates.first(where: { pending.hasPrefix($0) }) {
                    reasoning.consume(delimiter)
                    output += delimiter
                    pending.removeFirst(delimiter.count)
                    for character in delimiter { updateLine(character) }
                    continue
                }
                if candidates.contains(where: { $0.hasPrefix(pending) }) { break }
                // Quoted calls and role markers are thought text. Only channel
                // delimiters reach the tracker, so a quoted call cannot end it.
                let character = pending.removeFirst()
                output.append(character)
                updateLine(character)
                continue
            }
            if let marker = fence {
                let character = pending.removeFirst()
                output.append(character)
                if openingFenceRun {
                    if character == marker { fenceWidth += 1 }
                    else { openingFenceRun = false }
                }
                if character == "\n" {
                    if !fenceOpeningLine, closingFencePossible, closingFenceWidth >= fenceWidth { fence = nil }
                    fenceOpeningLine = false
                    closingFenceWidth = 0
                    closingFencePossible = true
                    closingFenceTrailingWhitespace = false
                    lineIndent = 0
                    lineOnlyWhitespace = true
                } else if !fenceOpeningLine, closingFencePossible {
                    if character == marker {
                        if closingFenceTrailingWhitespace { closingFencePossible = false }
                        closingFenceWidth += 1; lineOnlyWhitespace = false
                    }
                    else if character == " " || character == "\t" {
                        if closingFenceWidth == 0 { lineIndent += 1; if lineIndent > 3 { closingFencePossible = false } }
                        else { closingFenceTrailingWhitespace = true }
                    } else { closingFencePossible = false }
                }
                continue
            }
            let literalMarker = envelopeClose == GemmaToolProtocol.callEnd ? GemmaToolProtocol.stringMarker
                : (envelopeClose == "<end_function_call>" ? "<escape>" : nil)
            if let literalMarker, quoted == nil, parameterClose == nil {
                if pending.hasPrefix(literalMarker) {
                    gemmaLiteral.toggle()
                    output += literalMarker
                    pending.removeFirst(literalMarker.count)
                    continue
                }
                if literalMarker.hasPrefix(pending) { break }
            }
            if gemmaLiteral {
                let character = pending.removeFirst()
                output.append(character); updateLine(character)
                continue
            }
            if let quote = quoted {
                let character = pending.removeFirst()
                output.append(character)
                if escaped { escaped = false }
                else if character == "\\" { escaped = true }
                else if character == quote { quoted = nil }
                updateLine(character)
                continue
            }
            if !jsonStack.isEmpty {
                let character = pending.removeFirst()
                output.append(character)
                if character == "\"" || (character == "'" && envelopeClose == "<|tool_call_end|>") { quoted = character }
                else if character == "{" { jsonStack.append("}") }
                else if character == "[" { jsonStack.append("]") }
                else if character == jsonStack.last { jsonStack.removeLast() }
                updateLine(character)
                continue
            }
            if envelopeClose == "<|tool_call_end|>", let character = pending.first,
               character == "\"" || character == "'" {
                quoted = character
                output.append(pending.removeFirst())
                updateLine(character)
                continue
            }
            // A bare JSON call starts as an object (or an array of objects).
            // An unmatched prose bracket must not disable boundary detection.
            if onlyWhitespace, let opening = pending.first, opening == "{" || opening == "[" {
                let rest = pending.dropFirst().drop(while: \.isWhitespace)
                if rest.isEmpty { break }
                if (opening == "{" && (rest.first == "\"" || rest.first == "}"))
                    || (opening == "[" && (rest.first == "{" || rest.first == "]")) {
                    output.append(pending.removeFirst())
                    jsonStack.append(opening == "{" ? "}" : "]")
                    updateLine(opening)
                    continue
                }
            }
            // Keep inline examples literal across token boundaries. Each
            // backtick is consumed once; only its run width carries forward.
            if envelopeClose == nil, parameterClose == nil, !expectsJSON {
                if pending.first != "`", inlineTickRun > 0 {
                    if inlineCodeWidth == 0 { inlineCodeWidth = inlineTickRun }
                    else if inlineCodeWidth == inlineTickRun { inlineCodeWidth = 0 }
                    inlineTickRun = 0
                }
                let possibleFence = inlineCodeWidth == 0 && inlineTickRun == 0
                    && lineOnlyWhitespace && lineIndent <= 3
                    && (pending == "`" || pending == "``" || pending.hasPrefix("```"))
                if pending.first == "`", !possibleFence,
                   inlineCodeWidth > 0 || inlineTickRun > 0 || !inlineEscaped {
                    let width = pending.prefix(while: { $0 == "`" }).count
                    inlineTickRun += width
                    let run = String(pending.prefix(width))
                    output += run; pending.removeFirst(width)
                    for character in run { updateLine(character) }
                    inlineEscaped = false
                    continue
                }
                if inlineCodeWidth > 0 {
                    let character = pending.removeFirst()
                    output.append(character); updateLine(character)
                    continue
                }
            }
            let candidates: [String]
            if let parameterClose { candidates = [parameterClose] }
            else if let envelopeClose {
                candidates = [envelopeClose, "<parameter=", "<parameter name=", "<param name=", "<arg_value>"]
            } else {
                candidates = (lineOnlyWhitespace && lineIndent <= 3 ? lineStartCandidates : proseCandidates)
                    .candidates(for: pending)
            }
            if let match = candidates.first(where: { pending.hasPrefix($0) }) {
                if tracksExampleQuotations, envelopeClose == nil, parameterClose == nil { finishExampleBackticks() }
                if parameterClose != nil { parameterClose = nil }
                else if let close = envelopeClose {
                    if match == close { envelopeClose = nil }
                    else { parameterClose = match == "<arg_value>" ? "</arg_value>"
                        : (match == "<param name=" ? "</param>" : "</parameter>") }
                } else if ReasoningSegmentTracker.openings.contains(match) {
                    reasoning = ReasoningSegmentTracker(renderedSuffix: match)
                } else if ReasoningSegmentTracker.closings.contains(match) {
                    reasoning.consume(match)
                } else if markers.contains(match) {
                    didStop = true
                    pending = ""
                    break
                } else if match == "<arg_value>" {
                    parameterClose = "</arg_value>"
                } else if ["[TOOL_CALLS]", "[ARGS]", "<|python_tag|>", "<|tool_call_argument_begin|>"].contains(match) {
                    expectsJSON = true
                } else if match == "```" || match == "~~~" {
                    fence = match.first
                    fenceWidth = 3
                    openingFenceRun = true
                    fenceOpeningLine = true
                } else { envelopeClose = Self.envelopes.first(where: { $0.0 == match })?.1 }
                output += match
                pending.removeFirst(match.count)
                for character in match { updateLine(character) }
                continue
            }
            // Do not leak the start of a marker across a chunk/token boundary.
            if candidates.contains(where: { $0.hasPrefix(pending) }) { break }
            let character = pending.removeFirst()
            output.append(character)
            inlineEscaped = character == "\\" ? !inlineEscaped : false
            if tracksExampleQuotations, envelopeClose == nil, parameterClose == nil, !expectsJSON {
                updateExampleQuotation(character, next: pending.first)
            }
            if parameterClose == nil, envelopeClose != nil || expectsJSON,
               character == "{" || character == "[" {
                expectsJSON = false
                jsonStack.append(character == "{" ? "}" : "]")
            }
            updateLine(character)
        }
        return output
    }

    mutating func finish() -> String {
        guard !didStop else { return "" }
        let tail = pending
        pending = ""
        return tail
    }

    /// Recovery alone opts in. Ordinary prose quotation survives whole call
    /// envelopes; reasoning, fenced code and argument data never update it.
    private mutating func updateExampleQuotation(_ character: Character, next: Character?) {
        defer { examplePrevious = character }
        if let closing = exampleClosingQuote {
            if exampleEscaped { exampleEscaped = false }
            else if character == "\\" { exampleEscaped = true }
            else if character == closing {
                let apostrophe = closing == "'" || closing == "’"
                if !apostrophe || !isExampleWord(examplePrevious) || !isExampleWord(next) { exampleClosingQuote = nil }
            }
            return
        }
        if exampleEscaped { exampleEscaped = false; return }
        if character == "\\" { exampleEscaped = true; return }
        if character == "`" { exampleTickRun += 1; return }
        finishExampleBackticks()
        guard exampleInlineWidth == 0 else { return }
        switch character {
        case "\"":
            // A numeric inch mark followed by whitespace is ordinary prose;
            // words touching a quotation still begin an example.
            if examplePrevious?.isNumber != true || next?.isWhitespace != true { exampleClosingQuote = "\"" }
        case "'":
            // Keep contractions/possessives as prose. A quote immediately
            // preceding an envelope retains the ordinary reader's exclusion.
            if !isExampleWord(examplePrevious) || next == nil { exampleClosingQuote = "'" }
        case "“": exampleClosingQuote = "”"
        case "‘": exampleClosingQuote = "’"
        default: break
        }
    }

    private mutating func finishExampleBackticks() {
        guard exampleTickRun > 0 else { return }
        if exampleInlineWidth == 0 { exampleInlineWidth = exampleTickRun }
        else if exampleInlineWidth == exampleTickRun { exampleInlineWidth = 0 }
        exampleTickRun = 0
    }

    private func isExampleWord(_ character: Character?) -> Bool {
        character.map { $0.isLetter || $0.isNumber } ?? false
    }

    private mutating func updateLine(_ character: Character) {
        if !character.isWhitespace { onlyWhitespace = false }
        if character == "\n" { lineIndent = 0; lineOnlyWhitespace = true }
        else if lineOnlyWhitespace, character == " " { lineIndent += 1 }
        else { lineOnlyWhitespace = false }
    }
}

/// Original sampled IDs are forwarded unchanged except a token containing both
/// safe text and the foreign opener: only that retained prefix is re-encoded.
/// The base iterator still owns cache evaluation, accounting and its join.
struct AgentForeignRoleBoundaryTokenIterator<Base: TokenIteratorProtocol>: TokenIteratorProtocol {
    private var base: Base
    private let tokenizer: any Tokenizer
    private var detokenizer: NaiveStreamingDetokenizer
    private var boundary: AgentForeignRoleBoundaryStream?
    private let state: AgentForeignRoleBoundaryState?
    private let capture: AgentStoppedPassCapture?
    private let stopToken: Int?
    private let terminalTokenIDs: Set<Int>
    private let defersTerminalDecision: Bool
    private let repetition: AgentRepetitionStream?
    /// Stops the pass where a streamed `write_file` names a long existing file.
    private let writeGuard: AgentStreamedWriteDetector?
    private var pendingTokens: [Int] = []
    private var readyTokens: [Int] = []
    private var safePendingText = ""
    private var finished = false
    private var syntheticStop = false

    init(_ base: consuming Base, tokenizer: any Tokenizer, markers: [String]?,
         state: AgentForeignRoleBoundaryState?, capture: AgentStoppedPassCapture?, stopToken: Int?,
         renderedSuffix: String = "", terminalTokenIDs: Set<Int> = [], defersTerminalDecision: Bool = false) {
        self.base = base; self.tokenizer = tokenizer
        detokenizer = NaiveStreamingDetokenizer(tokenizer: tokenizer)
        boundary = markers.map { AgentForeignRoleBoundaryStream(markers: $0, renderedSuffix: renderedSuffix) }
        self.state = state; self.capture = capture; self.stopToken = stopToken
        var terminalIDs = terminalTokenIDs
        if let id = tokenizer.eosTokenId { terminalIDs.insert(id) }
        if let id = tokenizer.unknownTokenId { terminalIDs.insert(id) }
        if let stopToken { terminalIDs.insert(stopToken) }
        self.terminalTokenIDs = terminalIDs
        self.defersTerminalDecision = defersTerminalDecision
        let passCapture = AgentPassScope.current
        passCapture?.markProducerObservation()
        repetition = passCapture.map { AgentRepetitionStream(capture: $0, renderedSuffix: renderedSuffix) }
        writeGuard = AgentStreamedWriteDetector(capture: passCapture, renderedSuffix: renderedSuffix)
    }
    var maxTokens: Int? { base.maxTokens }
    var tokenCount: Int { base.tokenCount }
    var generationAborted: Bool { base.generationAborted || repetition?.stopped == true || writeGuard?.stopped == true }
    var promptPrefillTime: TimeInterval { base.promptPrefillTime }
    var latestTokenDecodeSeconds: TimeInterval? { base.latestTokenDecodeSeconds }
    var generationObserver: (@Sendable (GenerationObservation) -> Void)? { base.generationObserver }
    var observationPromptSuffixTokens: [Int] { base.observationPromptSuffixTokens }
    var observationCachedTokenCount: Int? { base.observationCachedTokenCount }
    var speculativeDecodingTelemetry: SpeculativeDecodingTelemetry? { base.speculativeDecodingTelemetry }
    mutating func finishGeneration() { base.finishGeneration() }
    mutating func discardGeneratedToken() {
        if !syntheticStop { base.discardGeneratedToken() }
    }
    private mutating func finishDecodedTail() {
        guard !Task.isCancelled, let tail = detokenizer.finish() else { return }
        capture?.append(tail)
        repetition?.finishDecoded(tail)
        guard boundary != nil else { return }
        safePendingText += boundary!.consume(tail)
        if boundary!.didStop {
            state?.recordStop()
            readyTokens = tokenizer.encode(text: safePendingText, addSpecialTokens: false)
            safePendingText = ""
        }
    }

    mutating func next() -> Int? {
        if boundary == nil, capture == nil, repetition == nil { return base.next() }
        while readyTokens.isEmpty, !finished {
            guard !Task.isCancelled, let token = base.next() else {
                finishDecodedTail()
                if state?.didStop != true, repetition?.stopped != true { readyTokens = pendingTokens }
                pendingTokens = []
                finished = true
                break
            }
            pendingTokens.append(token)
            // EOS may have an empty spelling. The downstream generation loop
            // owns termination and must see it even with a partial foreign
            // marker buffered; EOS is never evidence of a generated cycle.
            if terminalTokenIDs.contains(token) {
                // Only a downstream protocol stop filter may keep an EOS
                // literal inside JSON. Ordinary iterators finish at real EOS.
                finished = !defersTerminalDecision
                detokenizer.append(token: token)
                if let text = detokenizer.next() { capture?.append(text) }
                if finished { finishDecodedTail() }
                if state?.didStop != true, repetition?.stopped != true { readyTokens = pendingTokens }
                pendingTokens = []
                break
            }
            detokenizer.append(token: token)
            let decoded = detokenizer.next()
            if repetition?.consumeToken(token, text: decoded ?? "") == true {
                pendingTokens = []; readyTokens = []; finished = true
                break
            }
            if let decoded, writeGuard?.consume(decoded) == true {
                pendingTokens = []; readyTokens = []; finished = true
                break
            }
            guard let text = decoded else { continue }
            capture?.append(text)
            guard boundary != nil else {
                if state?.didStop != true, repetition?.stopped != true { readyTokens = pendingTokens }
                pendingTokens = []
                break
            }
            safePendingText += boundary!.consume(text)
            if boundary!.didStop {
                state?.recordStop()
                readyTokens = tokenizer.encode(text: safePendingText, addSpecialTokens: false)
                pendingTokens = []
                safePendingText = ""
                finished = true
                break
            }
            if !boundary!.hasPending {
                readyTokens = pendingTokens; pendingTokens = []
                safePendingText = ""
            }
        }
        if !readyTokens.isEmpty { return readyTokens.removeFirst() }
        if finished, state?.didStop == true, !syntheticStop {
            syntheticStop = true
            return stopToken
        }
        return nil
    }
    mutating func nextAsync() async -> Int? {
        if boundary == nil, capture == nil, repetition == nil { return await base.nextAsync() }
        while readyTokens.isEmpty, !finished {
            guard !Task.isCancelled, let token = await base.nextAsync() else {
                finishDecodedTail()
                if state?.didStop != true, repetition?.stopped != true { readyTokens = pendingTokens }
                pendingTokens = []
                finished = true
                break
            }
            pendingTokens.append(token)
            // EOS may have an empty spelling. The downstream generation loop
            // owns termination and must see it even with a partial foreign
            // marker buffered; EOS is never evidence of a generated cycle.
            if terminalTokenIDs.contains(token) {
                // Only a downstream protocol stop filter may keep an EOS
                // literal inside JSON. Ordinary iterators finish at real EOS.
                finished = !defersTerminalDecision
                detokenizer.append(token: token)
                if let text = detokenizer.next() { capture?.append(text) }
                if finished { finishDecodedTail() }
                if state?.didStop != true, repetition?.stopped != true { readyTokens = pendingTokens }
                pendingTokens = []
                break
            }
            detokenizer.append(token: token)
            let decoded = detokenizer.next()
            if repetition?.consumeToken(token, text: decoded ?? "") == true {
                pendingTokens = []; readyTokens = []; finished = true
                break
            }
            if let decoded, writeGuard?.consume(decoded) == true {
                pendingTokens = []; readyTokens = []; finished = true
                break
            }
            guard let text = decoded else { continue }
            capture?.append(text)
            guard boundary != nil else {
                readyTokens = pendingTokens; pendingTokens = []
                break
            }
            safePendingText += boundary!.consume(text)
            if boundary!.didStop {
                state?.recordStop()
                readyTokens = tokenizer.encode(text: safePendingText, addSpecialTokens: false)
                pendingTokens = []
                safePendingText = ""
                finished = true
                break
            }
            if !boundary!.hasPending {
                readyTokens = pendingTokens; pendingTokens = []
                safePendingText = ""
            }
        }
        if !readyTokens.isEmpty { return readyTokens.removeFirst() }
        if finished, state?.didStop == true, !syntheticStop {
            syntheticStop = true
            return stopToken
        }
        return nil
    }
}
