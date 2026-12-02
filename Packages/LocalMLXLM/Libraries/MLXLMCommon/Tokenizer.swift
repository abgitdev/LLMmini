// Copyright © 2024 Apple Inc.

import Foundation

/// A protocol for tokenizing text into token IDs and decoding token IDs into text.
public protocol Tokenizer: Sendable {
    func makeIncrementalDecoder(skipSpecialTokens: Bool) -> (any IncrementalTokenDecoder)?
    func encode(text: String, addSpecialTokens: Bool) -> [Int]
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String
    func convertTokenToId(_ token: String) -> Int?
    func convertIdToToken(_ id: Int) -> String?

    var bosToken: String? { get }
    var eosToken: String? { get }
    var unknownToken: String? { get }

    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int]
}

public protocol IncrementalTokenDecoder: Sendable {
    mutating func append(token: Int) -> String
    mutating func finish() -> String
}

extension Tokenizer {
    /// nil is an explicit unsupported fallback, preserving compatibility.
    public func makeIncrementalDecoder(skipSpecialTokens: Bool = false) -> (any IncrementalTokenDecoder)? { nil }

    public func encode(text: String) -> [Int] {
        encode(text: text, addSpecialTokens: true)
    }

    public func decode(tokenIds: [Int]) -> String {
        decode(tokenIds: tokenIds, skipSpecialTokens: false)
    }

    public var eosTokenId: Int? {
        guard let eosToken else { return nil }
        return convertTokenToId(eosToken)
    }

    public var unknownTokenId: Int? {
        guard let unknownToken else { return nil }
        return convertTokenToId(unknownToken)
    }

    public func applyChatTemplate(
        messages: [[String: any Sendable]]
    ) throws -> [Int] {
        try applyChatTemplate(messages: messages, tools: nil, additionalContext: nil)
    }

    public func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?
    ) throws -> [Int] {
        try applyChatTemplate(messages: messages, tools: tools, additionalContext: nil)
    }
}

public enum TokenizerError: LocalizedError {
    case missingChatTemplate

    public var errorDescription: String? {
        switch self {
        case .missingChatTemplate:
            "This tokenizer does not have a chat template."
        }
    }
}

public protocol StreamingDetokenizer: IteratorProtocol<String> {
    mutating func append(token: Int)
}

public struct NaiveStreamingDetokenizer: StreamingDetokenizer {
    let tokenizer: any Tokenizer

    private var incremental: (any IncrementalTokenDecoder)?
    private var pending = ""
    private var finished = false
    public var usesIncrementalDecoding: Bool { incremental != nil }
    public var incrementalDecodingUnsupportedReason: String? {
        usesIncrementalDecoding ? nil : "Tokenizer configuration has no supported incremental decoder."
    }
    var segmentTokens = [Int]()
    var segment = ""

    public init(tokenizer: any Tokenizer) {
        self.tokenizer = tokenizer
        incremental = tokenizer.makeIncrementalDecoder(skipSpecialTokens: false)
    }

    public mutating func append(token: Int) {
        guard !finished else { return }
        if incremental != nil { pending += incremental!.append(token: token) }
        else { segmentTokens.append(token) }
    }

    /// Terminal bytes and cleanup suffixes must pass through the same stop/tool
    /// filters as ordinary chunks. Calling finish twice cannot duplicate text.
    public mutating func finish() -> String? {
        guard !finished else { return nil }
        finished = true
        if incremental != nil {
            let text = pending + incremental!.finish(); pending = ""
            return text.isEmpty ? nil : text
        }
        guard !segmentTokens.isEmpty else { return nil }
        let decoded = tokenizer.decode(tokenIds: segmentTokens)
        let common = zip(decoded.unicodeScalars, segment.unicodeScalars).prefix { $0 == $1 }.count
        let tail = String(decoded.unicodeScalars.dropFirst(common))
        segmentTokens = []; segment = ""
        return tail.isEmpty ? nil : tail
    }

    mutating func startNewSegment() {
        let lastToken = segmentTokens.last
        segmentTokens.removeAll()
        if let lastToken {
            segmentTokens.append(lastToken)
            segment = tokenizer.decode(tokenIds: segmentTokens)
        } else {
            segment = ""
        }
    }

    public mutating func next() -> String? {
        guard !finished else { return nil }
        if incremental != nil {
            let text = pending; pending = ""
            return text.isEmpty ? nil : text
        }
        let newSegment = tokenizer.decode(tokenIds: segmentTokens)
        let common = zip(newSegment.unicodeScalars, segment.unicodeScalars).prefix { $0 == $1 }.count
        let new = String(newSegment.unicodeScalars.dropFirst(common))

        // if the new segment ends with REPLACEMENT CHARACTER this means
        // that the token didn't produce a complete unicode character
        if new.last == "\u{fffd}" {
            return nil
        }

        if new.hasSuffix("\n") {
            startNewSegment()
        } else {
            self.segment = newSegment
        }

        return String(new)
    }
}
