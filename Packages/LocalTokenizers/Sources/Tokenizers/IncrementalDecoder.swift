import Foundation

/// A decoder instance belongs to one output stream. append returns only stable
/// text; finish drains pending UTF-8 and cleanup state once, including U+FFFD
/// for a terminal incomplete byte sequence. It never retains the token history.
public protocol IncrementalTokenDecoder: Sendable {
    mutating func append(token: Int) -> String
    mutating func finish() -> String
}

/// Literal replacements compose in the same order as full decode cleanup.
/// Only a suffix that could become a match is held between chunks.
private struct StreamingReplacement: Sendable {
    let pattern: String
    let replacement: String
    private var pending = ""
    init(_ pattern: String, _ replacement: String) {
        self.pattern = pattern; self.replacement = replacement
    }
    mutating func consume(_ text: String, final: Bool) -> String {
        pending += text
        var result = ""
        var cursor = pending.startIndex
        while let match = pending.range(of: pattern, range: cursor..<pending.endIndex) {
            result += pending[cursor..<match.lowerBound]; result += replacement
            cursor = match.upperBound
        }
        let tail = String(pending[cursor...])
        var held = 0
        if !final, pattern.count > 1 {
            for size in 1..<pattern.count where tail.hasSuffix(pattern.prefix(size)) { held = size }
        }
        result += tail.dropLast(held)
        pending = String(tail.suffix(held))
        return result
    }
}

private struct LocalIncrementalDecoder: IncrementalTokenDecoder {
    enum Mode: Sendable {
        case plain
        case byteLevel(Set<String>)
        case byteFallback
        case metaspace(String, Bool)
    }
    let tokenizer: PreTrainedTokenizer
    let mode: Mode
    let skipSpecialTokens: Bool
    private var pendingBytes: [UInt8] = []
    private var replacements: [StreamingReplacement]
    private var firstToken = true
    private var finished = false

    init(tokenizer: PreTrainedTokenizer, mode: Mode, skipSpecialTokens: Bool, cleanup: Bool) {
        self.tokenizer = tokenizer; self.mode = mode; self.skipSpecialTokens = skipSpecialTokens
        replacements = cleanup ? [(" .", "."), (" ?", "?"), (" !", "!"), (" ,", ","), (" ' ", "'"),
            (" n't", "n't"), (" 'm", "'m"), (" 's", "'s"), (" 've", "'ve"), (" 're", "'re")]
            .map { StreamingReplacement($0.0, $0.1) } : []
    }

    mutating func append(token: Int) -> String {
        guard !finished, let piece = tokenizer.convertIdToToken(token),
              !skipSpecialTokens || tokenizer.specialTokens[piece] == nil else { return "" }
        var text = ""
        switch mode {
        case .byteLevel(let addedTokens):
            if addedTokens.contains(piece) {
                text = drainBytes(final: true) + piece
            } else {
                pendingBytes += piece.map { byteDecoder[String($0)]! }
                text = drainBytes(final: false)
            }
        case .byteFallback:
            if piece.count == 6, piece.hasPrefix("<0x"), piece.hasSuffix(">"),
               let byte = UInt8(piece.dropFirst(3).dropLast(), radix: 16) {
                pendingBytes.append(byte); text = drainBytes(final: false)
            } else { text = drainBytes(final: true) + piece }
        case .metaspace(let replacement, let dropFirstSpace):
            text = piece.replacingOccurrences(of: replacement, with: " ")
            if firstToken, dropFirstSpace, text.hasPrefix(" ") { text.removeFirst() }
        case .plain: text = piece
        }
        firstToken = false
        return clean(text, final: false)
    }

    mutating func finish() -> String {
        guard !finished else { return "" }
        finished = true
        return clean(drainBytes(final: true), final: true)
    }

    private mutating func clean(_ text: String, final: Bool) -> String {
        var result = text
        for index in replacements.indices { result = replacements[index].consume(result, final: final) }
        return result
    }

    private mutating func drainBytes(final: Bool) -> String {
        var held = 0
        if !final, !pendingBytes.isEmpty {
            var start = pendingBytes.count - 1
            while start > 0, pendingBytes[start] & 0xC0 == 0x80, pendingBytes.count - start < 4 { start -= 1 }
            let first = pendingBytes[start]
            let expected = (0xC2...0xDF).contains(first) ? 2 : ((0xE0...0xEF).contains(first) ? 3 : ((0xF0...0xF4).contains(first) ? 4 : 0))
            let available = pendingBytes.count - start
            if expected > available { held = available }
        }
        let ready = pendingBytes.count - held
        let result = String(decoding: pendingBytes.prefix(ready), as: UTF8.self)
        pendingBytes = Array(pendingBytes.suffix(held))
        return result
    }
}

extension PreTrainedTokenizer {
    /// Unsupported compositions explicitly return nil; the caller can use its
    /// compatibility decoder. Never guess the behavior of an unknown config.
    public func makeIncrementalDecoder(skipSpecialTokens: Bool = false) -> (any IncrementalTokenDecoder)? {
        let mode: LocalIncrementalDecoder.Mode
        switch decoder {
        case nil: mode = .plain
        case let decoder as ByteLevelDecoder: mode = .byteLevel(decoder.addedTokens)
        case is ByteFallbackDecoder: mode = .byteFallback
        case let decoder as MetaspaceDecoder: mode = .metaspace(decoder.replacement, decoder.addPrefixSpace)
        case let sequence as DecoderSequence where sequence.decoders.count == 1:
            switch sequence.decoders[0] {
            case let decoder as ByteLevelDecoder: mode = .byteLevel(decoder.addedTokens)
            case is ByteFallbackDecoder: mode = .byteFallback
            case let decoder as MetaspaceDecoder: mode = .metaspace(decoder.replacement, decoder.addPrefixSpace)
            default: return nil
            }
        default: return nil
        }
        return LocalIncrementalDecoder(tokenizer: self, mode: mode, skipSpecialTokens: skipSpecialTokens,
                                       cleanup: cleanUpTokenizationSpaces)
    }
}
