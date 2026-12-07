import Foundation
import MLXLMCommon

/// An exact suffix witness, checked every 128 units (32 for short token loops). Equality is direct, never
/// a hash or similarity score. The bounded reverse Z table costs O(window).
struct AgentExactCycleDetector<Unit: Equatable> {
    struct Witness {
        let period: Int
        let length: Int
        let end: Int
        var onset: Int { end - length }
        var cut: Int { onset + period }
        var cycles: Int { length / period }
    }
    let maximumPeriod: Int
    let minimumCoverage: Int
    let minimumCycles: Int
    let minimumPeriod: Int
    let capacity: Int
    let shortPeriodCoverage: Int?
    static var stride: Int { 128 }
    private var ring: [Unit?]
    private var next = 0
    private(set) var count = 0
    private(set) var total = 0
    private(set) var detected: Witness?
    init(maximumPeriod: Int = 512, minimumCoverage: Int = 3072, minimumCycles: Int = 16,
         minimumPeriod: Int = 1, capacity: Int = 9216, shortPeriodCoverage: Int? = nil) {
        self.maximumPeriod = maximumPeriod; self.minimumCoverage = minimumCoverage
        self.minimumCycles = minimumCycles; self.minimumPeriod = minimumPeriod; self.capacity = capacity
        self.shortPeriodCoverage = shortPeriodCoverage
        ring = Array(repeating: nil, count: capacity)
    }
    mutating func consume(_ unit: Unit) -> [Witness]? {
        guard detected == nil else { return nil }
        ring[next] = unit; next = (next + 1) % capacity
        count = min(capacity, count + 1); total += 1
        guard total % (shortPeriodCoverage == nil ? Self.stride : 32) == 0, count > minimumPeriod else { return nil }
        let reversed = (0..<count).map { ring[(next - 1 - $0 + capacity) % capacity]! }
        var z = [Int](repeating: 0, count: count), left = 0, right = 0
        for index in 1..<count {
            if index <= right { z[index] = min(right - index + 1, z[index - left]) }
            while index + z[index] < count, reversed[z[index]] == reversed[index + z[index]] { z[index] += 1 }
            if index + z[index] - 1 > right { left = index; right = index + z[index] - 1 }
        }
        var witnesses: [Witness] = []
        for period in minimumPeriod...min(maximumPeriod, count - 1) {
            let witness = Witness(period: period, length: period + z[period], end: total)
            guard witness.cycles >= 2 else { continue }
            witnesses.append(witness)
            let shortLoop = period <= 8 && shortPeriodCoverage.map { witness.length >= $0 } == true
            let longLoop = total % Self.stride == 0 && witness.cycles >= minimumCycles && witness.length >= minimumCoverage
            if detected == nil, shortLoop || longLoop {
                detected = witness
            }
        }
        return witnesses
    }
}

/// Keeps only intervals needed by recent unit boundaries. Oversized decoded
/// units contribute their last 64KiB: no future unit boundary can end inside
/// the omitted bytes. Pinned witnesses own one bounded suffix, not a token tape.
private struct AgentCycleRawArchive {
    struct Piece { let start: Int; let end: Int; let bytes: Data }
    private var pieces: [Piece] = []
    private var head = 0
    private var pending = Data()
    private var pendingStart = 0
    private(set) var end = 0
    mutating func append(_ text: String) {
        let size = text.utf8.count
        guard size > 0 else { return }
        if pending.count + size <= 1024 {
            if pending.isEmpty { pendingStart = end }
            pending.append(contentsOf: text.utf8); end += size
        } else {
            flush()
            end += size
            let bytes = Data(text.utf8.suffix(AgentStoppedPassCapture.maximumBytes))
            pieces.append(.init(start: end - bytes.count, end: end, bytes: bytes))
        }
    }
    private mutating func flush() {
        if !pending.isEmpty { pieces.append(.init(start: pendingStart, end: end, bytes: pending)); pending = Data() }
    }
    mutating func prune(before oldestBoundary: Int) {
        let lower = max(0, oldestBoundary - AgentStoppedPassCapture.maximumBytes)
        while head < pieces.count, pieces[head].end <= lower { head += 1 }
        if head > 1024, head * 2 > pieces.count { pieces.removeFirst(head); head = 0 }
    }
    func suffix(endingAt cut: Int) -> String? {
        guard cut >= 0, cut <= end else { return nil }
        if cut == 0 { return "" }
        let lower = max(0, cut - AgentStoppedPassCapture.maximumBytes)
        var cursor = cut, fragments: [Data] = []
        func take(_ start: Int, _ end: Int, _ bytes: Data) {
            guard cursor > lower, start < cursor, end >= cursor else { return }
            let from = max(lower, start)
            fragments.append(Data(bytes[(from - start)..<(cursor - start)])); cursor = from
        }
        take(pendingStart, pendingStart + pending.count, pending)
        if head < pieces.count {
            for piece in pieces[head...].reversed() {
                take(piece.start, piece.end, piece.bytes)
                if cursor == lower { break }
            }
        }
        guard cursor == lower else { return nil }
        var bytes = Data()
        for fragment in fragments.reversed() { bytes.append(fragment) }
        let whole = bytes.drop(while: { $0 & 0xC0 == 0x80 })
        return String(bytes: whole, encoding: .utf8)
    }
}

/// At the first two-cycle witness, its first-cycle end is at most p+127 units
/// old. Pin its 64KiB suffix then, before a long byte spelling can evict it.
/// This guarantees retention without an unbounded raw-generation tape.
final class AgentRetainedCycleDetector<Unit: Equatable> {
    typealias Witness = AgentExactCycleDetector<Unit>.Witness
    private var detector: AgentExactCycleDetector<Unit>
    private var archive = AgentCycleRawArchive()
    private var boundaries: [(unit: Int, byte: Int)]
    private var anchors: [Int: (onset: Int, byte: Int, text: String)] = [:]
    private(set) var cutByte: Int?
    private(set) var retainedText: String?
    var total: Int { detector.total }
    var detected: Witness? { detector.detected }
    init(maximumPeriod: Int = 512, minimumCoverage: Int = 3072, minimumCycles: Int = 16,
         minimumPeriod: Int = 1, capacity: Int = 9216, shortPeriodCoverage: Int? = nil) {
        detector = .init(maximumPeriod: maximumPeriod, minimumCoverage: minimumCoverage,
            minimumCycles: minimumCycles, minimumPeriod: minimumPeriod, capacity: capacity,
            shortPeriodCoverage: shortPeriodCoverage)
        boundaries = Array(repeating: (-1, 0), count: maximumPeriod + 129)
        boundaries[0] = (0, 0)
    }
    func anchor(period: Int, onset: Int) -> (byte: Int, text: String)? {
        guard let anchor = anchors[period], anchor.onset == onset else { return nil }
        return (anchor.byte, anchor.text)
    }
    @discardableResult func consume(_ unit: Unit, text: String) -> Witness? {
        guard detector.detected == nil else { return detector.detected }
        archive.append(text)
        let index = detector.total + 1
        boundaries[index % boundaries.count] = (index, archive.end)
        if let witnesses = detector.consume(unit) {
            let present = Set(witnesses.map(\.period))
            anchors = anchors.filter { present.contains($0.key) }
            for witness in witnesses {
                if anchors[witness.period]?.onset == witness.onset { continue }
                let boundary = boundaries[witness.cut % boundaries.count]
                if boundary.unit == witness.cut, let text = archive.suffix(endingAt: boundary.byte) {
                    anchors[witness.period] = (witness.onset, boundary.byte, text)
                }
            }
            if let witness = detector.detected, let anchor = anchors[witness.period], anchor.onset == witness.onset {
                cutByte = anchor.byte; retainedText = anchor.text
            }
        }
        let oldest = max(0, index - boundaries.count + 1)
        archive.prune(before: boundaries[oldest % boundaries.count].byte)
        return detector.detected
    }
}

/// A loop of numbered lines: "136 | }", "137 | }", "138 | }" … The model copies the shape in
/// which `read_file` shows a file and never stops. No exact comparison sees it, because the
/// number makes every line new even when the generated code repeats.
///
/// A loop is `lines` lines in a row that each start with a number one above the line before,
/// then a separator, and whose text after it repeats with a period of at most `maximumPeriod`
/// lines. Numbered lines of real code do not repeat like that, and data that only counts (rows
/// of a table, a list of records) has no line numbers in front: neither is cut.
struct AgentNumberedLineLoopDetector {
    static let lines = 64
    static let maximumPeriod = 16
    /// What of a line's text is compared.
    static let comparedCharacters = 200

    private struct Line {
        var number: Int
        var body: String
        /// Where the line ends in the stream, its line break included.
        var end: Int
    }
    private var recent: [Line] = []
    /// Trailing numbered lines that count up by one.
    private var counting = 0
    /// For each period, the trailing lines equal to the line that many lines earlier.
    private var matching = [Int](repeating: 0, count: maximumPeriod + 1)
    private var current = ""
    private var currentLength = 0
    private var pendingBackslash = false
    private var bytes = 0
    /// The byte where the first cycle of the loop ends: the text is kept up to it.
    private(set) var cutByte: Int?
    private(set) var period = 0
    private(set) var cycles = 0

    /// Feeds one scalar of the generated text, in order; true once a loop is found.
    mutating func consume(_ scalar: Unicode.Scalar) -> Bool {
        guard cutByte == nil else { return true }
        bytes += String(scalar).utf8.count
        // Inside a JSON string (a tool call's arguments) a line break is the two characters "\n".
        if pendingBackslash {
            pendingBackslash = false
            if scalar == "n" { return endLine() }
            append("\\")
        }
        if scalar == "\\" { pendingBackslash = true; return false }
        if scalar == "\r" { return false }
        if scalar == "\n" { return endLine() }
        append(String(scalar))
        return false
    }

    private mutating func append(_ text: String) {
        currentLength += 1
        if currentLength <= Self.comparedCharacters + 24 { current += text }
    }

    private mutating func endLine() -> Bool {
        defer { current = ""; currentLength = 0 }
        guard let (number, body) = Self.numbered(current) else {
            if !recent.isEmpty { recent.removeAll(keepingCapacity: true) }
            counting = 0
            for index in matching.indices { matching[index] = 0 }
            return false
        }
        if let last = recent.last, number == last.number + 1 { counting += 1 } else {
            recent.removeAll(keepingCapacity: true)
            counting = 1
            for index in matching.indices { matching[index] = 0 }
        }
        recent.append(Line(number: number, body: body, end: bytes))
        let keep = Self.lines + Self.maximumPeriod + 1
        if recent.count > keep { recent.removeFirst(recent.count - keep) }
        let last = recent.count - 1
        for candidate in 1...Self.maximumPeriod {
            matching[candidate] = last >= candidate && recent[last - candidate].body == body ? matching[candidate] + 1 : 0
            let covered = matching[candidate] + candidate
            guard covered >= Self.lines, covered <= recent.count else { continue }
            // The loop began `covered` lines ago; its first cycle is kept.
            let firstCycleEnd = recent.count - covered + candidate - 1
            cutByte = recent[firstCycleEnd].end
            period = candidate
            cycles = covered / candidate
            return true
        }
        return false
    }

    /// "136 | text" or "136|text": the number and what follows it.
    static func numbered(_ line: String) -> (number: Int, body: String)? {
        var scalars = Substring(line).unicodeScalars
        while let first = scalars.first, first == " " || first == "\t" { scalars.removeFirst() }
        var digits = 0
        var number = 0
        while let first = scalars.first, first.value >= 0x30, first.value <= 0x39, digits < 9 {
            number = number * 10 + Int(first.value - 0x30)
            digits += 1
            scalars.removeFirst()
        }
        guard digits > 0 else { return nil }
        if scalars.first == " " { scalars.removeFirst() }
        // Only the shape `read_file` shows: rows of data begin "1: …" or "1<tab>…" too.
        guard scalars.first == "|" else { return nil }
        scalars.removeFirst()
        let body = String(String.UnicodeScalarView(scalars)).trimmingCharacters(in: .whitespaces)
        return (number, String(body.prefix(comparedCharacters)))
    }
}

struct AgentRepetitionReceipt: Sendable, Equatable {
    let detector: String
    let period: Int
    let cycles: Int
    let unitsCut: Int
    let unit: String
    let zone: String
    let cutByte: Int
    var cacheRetention: String? = nil
    var trace: String { "repetition_cut detector=\(detector) period=\(period) cycles=\(cycles) \(unit)Cut=\(unitsCut) zone=\(zone) cutByte=\(cutByte)" + (cacheRetention.map { " cache=" + $0 } ?? "") }
    static let instruction = "Your last output repeated the same text or grew too long, and was cut. Continue the task without repeating it; if you were writing a file, write it in a different or shorter way, or in parts."
    /// The detector name of a pass cut at its answer limit, not for a repetition.
    static let lengthDetector = "length"
    var reachedLimit: Bool { detector == Self.lengthDetector }
}

/// Owned by one producer (or the legacy decoded-stream consumer). No detector
/// work runs in a token progress/capture lock or waits for the main actor.
final class AgentRepetitionStream {
    private weak var capture: AgentPassCapture?
    /// A loop of at most eight tokens is cut once its repetition covers this many tokens.
    static let tokenShortPeriodCoverage = 256
    private let tokenCycles = AgentRetainedCycleDetector<Int>(shortPeriodCoverage: tokenShortPeriodCoverage)
    private var scalarCycles: AgentRetainedCycleDetector<UInt32>?
    private let proseAnchors = AgentRetainedCycleDetector<Character>(maximumPeriod: 1024,
        minimumCoverage: Int.max, minimumCycles: Int.max, minimumPeriod: 512)
    private var prose = AgentPassRepetitionDetector()
    private var numberedLines = AgentNumberedLineLoopDetector()
    private var lexical: AgentForeignRoleBoundaryStream
    private var proseEligible = true
    private var channelEvents = AgentGenerationWatchdogPolicy.ModelEventScanner()
    private var zone: String
    private var prefix = Data()
    private var rawBytes = 0
    private var didStop = false
    /// Tokens of this pass outside its reasoning: the answer and the tool calls.
    private var answerUnits = 0
    private var uncountedTextBytes = 0
    private let answerLimit: Int
    var stopped: Bool { didStop }
    init(capture: AgentPassCapture, renderedSuffix: String = "",
         answerLimit: Int = AgentHarnessConfiguration.processWide.value.detectors.passAnswerTokens) {
        self.capture = capture
        self.answerLimit = answerLimit
        lexical = AgentForeignRoleBoundaryStream(markers: [], renderedSuffix: renderedSuffix)
        let thinking = ReasoningSegmentTracker(renderedSuffix: renderedSuffix).isReasoning
        capture.setReasoningPrefix(thinking)
        zone = thinking ? "reasoning" : "answer"
    }
    /// `reasoning` is the engine's own knowledge of the token's channel, where it has one
    /// (GGUF spells Inkling's thinking block only after this stream has read the token).
    func consumeToken(_ token: Int, text: String, reasoning: Bool? = nil) -> Bool {
        guard !didStop else { return true }
        capture?.recordGeneratedUnit()
        if consumeDecoded(text, fallback: false) { return true }
        if let witness = tokenCycles.consume(token, text: text),
           let cut = tokenCycles.cutByte, let retained = tokenCycles.retainedText {
            stop(.init(detector: "exact", period: witness.period, cycles: witness.cycles,
                unitsCut: witness.length - witness.period, unit: "tokens", zone: zone, cutByte: cut), retained: retained)
        }
        if !didStop, !(reasoning ?? (zone == "reasoning")) { countAnswerUnit() }
        capture?.recordProducerEnd(rawBytes)
        return didStop
    }
    /// One pass answers and calls tools within `answerLimit` tokens; its reasoning has its own
    /// limit, the user's, and is not counted. In 1,834 recorded passes of 18 runs the longest
    /// answer with its calls was 3,775 tokens; the one that ran away wrote 45,466.
    private func countAnswerUnit() {
        guard answerLimit > 0 else { return }
        answerUnits += 1
        guard answerUnits > answerLimit else { return }
        var kept = prefix
        while !kept.isEmpty, String(data: kept, encoding: .utf8) == nil { kept.removeLast() }
        stop(.init(detector: AgentRepetitionReceipt.lengthDetector, period: 0, cycles: 0, unitsCut: 0, unit: "tokens",
                   zone: zone, cutByte: rawBytes),
             retained: AgentStoppedPassCapture.suffix(String(data: kept, encoding: .utf8) ?? ""))
    }
    /// Terminal decoder suffix belongs to the already counted sampled tokens.
    /// Record its bytes without inventing another token or a fallback unit.
    func finishDecoded(_ text: String) {
        _ = consumeDecoded(text, fallback: false)
        capture?.recordProducerEnd(rawBytes)
    }
    func consumeText(_ text: String) -> Bool {
        if !text.isEmpty { capture?.recordGeneratedUnit() }
        if consumeDecoded(text, fallback: true) { return true }
        // Without token ids, four bytes of text count as one token, however the text is cut into pieces.
        if zone != "reasoning" { uncountedTextBytes += text.utf8.count }
        while uncountedTextBytes >= 4, !didStop {
            uncountedTextBytes -= 4
            countAnswerUnit()
        }
        return didStop
    }
    private func consumeDecoded(_ text: String, fallback: Bool) -> Bool {
        guard !didStop else { return true }
        for character in text {
            let fragment = String(character)
            for event in channelEvents.consume(fragment) {
                if event == .answerStarted || event == .toolCallStarted { proseEligible = false }
            }
            let previousZone = zone
            _ = lexical.consume(fragment)
            zone = lexical.repetitionZone
            if zone == "tool_arguments" || previousZone == "reasoning" && zone == "answer" { proseEligible = false }
            for scalar in fragment.unicodeScalars {
                let piece = String(scalar)
                rawBytes += piece.utf8.count
                let remaining = max(0, ChatContentPolicy.maxAssistantOutputBytes - prefix.count)
                if remaining > 0 { prefix.append(contentsOf: piece.utf8.prefix(remaining)) }
                if numberedLines.consume(scalar), let cut = numberedLines.cutByte, cut <= prefix.count {
                    var kept = Data(prefix.prefix(cut))
                    while !kept.isEmpty, String(data: kept, encoding: .utf8) == nil { kept.removeLast() }
                    stop(.init(detector: "numbered-lines", period: numberedLines.period, cycles: numberedLines.cycles,
                        unitsCut: (numberedLines.cycles - 1) * numberedLines.period, unit: "lines", zone: zone, cutByte: cut),
                        retained: AgentStoppedPassCapture.suffix(String(data: kept, encoding: .utf8) ?? ""))
                    return true
                }
                if fallback {
                    if scalarCycles == nil {
                        scalarCycles = .init(maximumPeriod: 2048, minimumCoverage: 12000, minimumCycles: 16, capacity: 36864)
                    }
                    if let witness = scalarCycles!.consume(scalar.value, text: piece),
                       let cut = scalarCycles!.cutByte, let retained = scalarCycles!.retainedText {
                        stop(.init(detector: "exact", period: witness.period, cycles: witness.cycles,
                            unitsCut: witness.length - witness.period, unit: "characters", zone: zone, cutByte: cut), retained: retained)
                        return true
                    }
                }
            }
            if proseEligible {
                _ = proseAnchors.consume(character, text: fragment)
                prose.consume(fragment)
            }
            if proseEligible, let witness = prose.witness, let anchor = proseAnchors.anchor(period: witness.period, onset: witness.onset) {
                stop(.init(detector: "prose", period: witness.period,
                    cycles: max(8, (proseAnchors.total - witness.onset) / witness.period),
                    unitsCut: proseAnchors.total - witness.onset - witness.period,
                    unit: "characters", zone: zone, cutByte: anchor.byte), retained: anchor.text)
                return true
            }
        }
        return false
    }
    private func stop(_ receipt: AgentRepetitionReceipt, retained: String) {
        didStop = true
        // Only a true prefix is eligible for strict parsing. Its existing
        // 4MiB bound never stops generation or clamps an absolute byte cut.
        let parseEnd = min(receipt.cutByte, prefix.count)
        var parseBytes = Data(prefix.prefix(parseEnd))
        while !parseBytes.isEmpty, String(data: parseBytes, encoding: .utf8) == nil { parseBytes.removeLast() }
        let parsePrefix = String(data: parseBytes, encoding: .utf8) ?? ""
        capture?.recordRepetition(receipt, retained: retained, parsePrefix: parsePrefix,
            completePrefix: receipt.cutByte <= prefix.count)
    }
}

/// Call events stamped synchronously by the native parser remain authoritative
/// even for a codec with no text-prefix reader. Other text protocols parse only
/// the retained true prefix, never an evicted suffix or repaired partial JSON.
enum AgentRepetitionRetention {
    static func calls(_ capture: AgentPassCapture, tools: [ToolSpec], nativeGemma: Bool, external: Bool = false) -> [ToolCall] {
        guard let repeated = capture.repetition else { return capture.calls }
        if external { return capture.calls }
        let positioned = NativeToolCallArgumentPolicy.typed(capture.callsBeforeRepetition, tools: tools)
        let source = (capture.startsInsideReasoning ? "<think>" : "") + repeated.parsePrefix
        let parsed = NativeToolCallArgumentPolicy.typed(
            AgentCompletedCallPrefix.calls(in: source, tools: tools, nativeGemma: nativeGemma), tools: tools)
        guard !positioned.isEmpty else { return parsed }
        var remaining = positioned
        var result = parsed.map { parsed in
            if let index = remaining.firstIndex(where: {
                $0.function.name == parsed.function.name && $0.function.arguments == parsed.function.arguments
            }) { return remaining.remove(at: index) }
            return parsed
        }
        result.append(contentsOf: remaining)
        return result
    }
    /// What the history keeps of an answer cut at its limit.
    static let lengthCutHeadCharacters = 1_200
    static var lengthCutMark: String {
        let limit = AgentHarnessConfiguration.processWide.value.detectors.passAnswerTokens
        return "\n[… cut: one response holds at most about \(limit) tokens of answer and tool calls, and a tool call "
            + "that was not finished was not run. Write a long file in parts: create it with the first part, then add the rest with edit_file.]"
    }
    static func lengthCutHead(of visible: String) -> String {
        let answer = ThinkingParser.parse(MLXOutputNormalizer.sanitizedText(visible)).answer
        return String(answer.prefix(lengthCutHeadCharacters)) + lengthCutMark
    }
    static func pass(_ capture: AgentPassCapture, tools: [ToolSpec], nativeGemma: Bool, external: Bool) throws -> AgentTurnPassResult {
        guard let repeated = capture.repetition else { throw CancellationError() }
        // Filter the true prefix before applying the 64KiB display bound.
        // A suffix can start inside a tool payload whose opener was evicted.
        var source = (capture.startsInsideReasoning ? "<think>" : "") + repeated.parsePrefix
        // Display normalization is separate from the untouched call authority.
        for tag in ReasoningSegmentTracker.openings where tag != "<think>" {
            source = source.replacingOccurrences(of: tag, with: "<think>")
        }
        for tag in ReasoningSegmentTracker.closings where tag != "</think>" {
            source = source.replacingOccurrences(of: tag, with: "</think>")
        }
        let visible = ToolCallMarkupPresentationPolicy.visibleText(source,
            toolNames: ToolCallMarkupPresentationPolicy.names(in: tools))
        let parsed = ThinkingParser.parse(AgentStoppedPassCapture.displaySuffix(MLXOutputNormalizer.sanitizedText(visible)))
        let thought = parsed.thinking ?? ""
        // A pass cut at its answer limit leaves thousands of tokens of text: the next pass reads
        // only how it began, never the whole of what ran away.
        let answer = repeated.receipt.reachedLimit ? lengthCutHead(of: visible) : parsed.answer
        let history = (thought.isEmpty ? "" : "<think>" + thought + "</think>\n") + answer
        return .init(calls: calls(capture, tools: tools, nativeGemma: nativeGemma, external: external),
            transcriptText: history, visibleText: history, stop: .cancelled, reasoningText: thought, wasInterrupted: true)
    }
}
