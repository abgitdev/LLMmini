import Foundation
import MLXLMCommon
import XCTest
@testable import LLMini

/// P1 Fault 2, engine part: the native MLX pass gives the progress
/// object (the live file pane) whole characters. A real byte-level tokenizer
/// is built from a small synthetic tokenizer.json in the fixture directory
/// (no model, no download): every byte is its own token, so each multi-byte
/// character of the tree is split across tokens.
final class LiveTokenTextTests: XCTestCase {
    static let file = "├── Package.swift │ └── Тест 🙂"
    static let call = #"<tool_call>{"name":"write_file","arguments":{"path":"README.md","content":""# + file

    private struct Tokens: TokenIteratorProtocol {
        let tokens: [Int]
        var tokenCount = 0
        var maxTokens: Int? { tokens.count }
        let promptPrefillTime: TimeInterval = 0
        mutating func next() -> Int? {
            guard tokenCount < tokens.count else { return nil }
            defer { tokenCount += 1 }; return tokens[tokenCount]
        }
    }

    /// What the per-token closure was asked to decode, in order.
    private final class Calls: @unchecked Sendable {
        private let lock = NSLock(); private var values: [Int] = []
        func add(_ token: Int) { lock.withLock { values.append(token) } }
        var all: [Int] { lock.withLock { values } }
    }

    /// Every text the progress object was given.
    private final class Texts: @unchecked Sendable {
        private let lock = NSLock(); private var values: [String] = []
        func add(_ text: String) { lock.withLock { values.append(text) } }
        var all: [String] { lock.withLock { values } }
    }

    /// A byte-level BPE tokenizer (GPT-2 byte alphabet, no merges): token id = byte.
    private func tokenizer(decoder: [String: Any] = ["type": "ByteLevel"]) async throws -> any MLXLMCommon.Tokenizer {
        let root = TestFixtureDirectory.root.appendingPathComponent("live-text-tokenizer-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let visibleBytes = Array(33...126) + Array(161...172) + Array(174...255)
        var alphabet: [String] = []; var extensionIndex = 0
        for byte in 0...255 {
            if visibleBytes.contains(byte) { alphabet.append(String(UnicodeScalar(byte)!)) }
            else { alphabet.append(String(UnicodeScalar(256 + extensionIndex)!)); extensionIndex += 1 }
        }
        let vocab = Dictionary(uniqueKeysWithValues: alphabet.enumerated().map { ($0.element, $0.offset) })
        let data: [String: Any] = ["version": "1.0", "model": ["type": "BPE", "vocab": vocab, "merges": []],
                                   "added_tokens": [], "decoder": decoder]
        try JSONSerialization.data(withJSONObject: data).write(to: root.appendingPathComponent("tokenizer.json"))
        try JSONSerialization.data(withJSONObject: ["tokenizer_class": "PreTrainedTokenizer", "clean_up_tokenization_spaces": false])
            .write(to: root.appendingPathComponent("tokenizer_config.json"))
        return try await LocalTokenizerLoader().load(from: root)
    }

    private struct Run {
        var texts: [String]
        var counts: [Int]
        var decodeCalls: [Int]
        var reasoningTokens: Int?
        var answerTokens: Int?
        var progress: GenerationTokenProgress
    }

    /// One pass through the production iterator, as the four native MLX call
    /// sites build it; `live` false is the iterator as it was before.
    private func run(_ tokens: [Int], tokenizer: any MLXLMCommon.Tokenizer, live: Bool,
                     discardLast: Bool = false, renderedSuffix: String = "<think>") -> Run {
        let recorder = ContextInspectionRecorder(runID: UUID(), threadID: UUID()), id = recorder.begin(backend: "MLX")
        let progress = GenerationTokenProgress(), texts = Texts(), calls = Calls()
        progress.decodedTextObserverForTesting = { texts.add($0) }
        var iterator = ContextInspectionTokenIterator(Tokens(tokens: tokens), pass: .init(recorder: recorder, id: id),
            progress: progress, decodeToken: { calls.add($0); return tokenizer.decode(tokenIds: [$0]) },
            liveTextDecoder: live ? LiveTokenText.decoder(for: tokenizer) : nil, renderedSuffix: renderedSuffix)
        var counts: [Int] = []
        while iterator.next() != nil { counts.append(progress.count) }
        if discardLast { iterator.discardGeneratedToken() }
        iterator.finishGeneration()
        let pass = recorder.snapshot.passes[0]
        return Run(texts: texts.all, counts: counts, decodeCalls: calls.all,
                   reasoningTokens: pass.reasoningTokens, answerTokens: pass.answerTokens, progress: progress)
    }

    func testTheLiveTextIsWholeAtEveryTokenAndTheThoughtSeesWhatItSawBefore() async throws {
        let tokenizer = try await tokenizer()
        XCTAssertNotNil(LiveTokenText.decoder(for: tokenizer))
        // A thought about the tree, then the call that writes it.
        let stream = "A tree: ├── and └── 🙂</think>" + Self.call
        let tokens = stream.utf8.map { Int($0) }
        let new = run(tokens, tokenizer: tokenizer, live: true)
        let old = run(tokens, tokenizer: tokenizer, live: false)

        // Whole at the end, and no U+FFFD at any step.
        XCTAssertEqual(new.texts.joined(), stream)
        XCTAssertFalse(new.texts.contains { $0.contains("\u{FFFD}") }, "\(new.texts.filter { $0.contains("\u{FFFD}") })")
        // The earlier decoder replaced characters split across chunks with U+FFFD.
        XCTAssertTrue(old.texts.joined().contains("\u{FFFD}"))

        // One token, one count, at every step, as before.
        XCTAssertEqual(new.counts, Array(1...tokens.count))
        XCTAssertEqual(new.counts, old.counts)
        XCTAssertEqual(new.progress.count, tokens.count)

        // The reasoning tracker reads the per-token decode of every token, as
        // before; the progress object no longer asks the per-token closure.
        XCTAssertEqual(new.decodeCalls, tokens)
        XCTAssertEqual(old.decodeCalls, tokens.flatMap { [$0, $0] })
        XCTAssertEqual(new.reasoningTokens, old.reasoningTokens)
        XCTAssertEqual(new.answerTokens, old.answerTokens)
        XCTAssertEqual((new.reasoningTokens ?? 0) + (new.answerTokens ?? 0), tokens.count)
        XCTAssertGreaterThan(new.reasoningTokens ?? 0, 0)
    }

    /// The pane's text and its "N tokens" while the file is written.
    func testThePaneShowsTheWholeFileAndTheSameTokenCount() async throws {
        let tokenizer = try await tokenizer()
        let tokens = Self.call.utf8.map { Int($0) }
        for live in [true, false] {
            let recorder = ContextInspectionRecorder(runID: UUID(), threadID: UUID()), id = recorder.begin(backend: "MLX")
            let progress = GenerationTokenProgress()
            defer { progress.finish() }
            var iterator = ContextInspectionTokenIterator(Tokens(tokens: tokens), pass: .init(recorder: recorder, id: id),
                progress: progress, decodeToken: { tokenizer.decode(tokenIds: [$0]) },
                liveTextDecoder: live ? LiveTokenText.decoder(for: tokenizer) : nil, renderedSuffix: "")
            while iterator.next() != nil {}
            var snapshot = progress.snapshot
            for _ in 0..<20 where snapshot.filePreview?.document.text != Self.file {
                try await Task.sleep(for: .milliseconds(100))
                progress.flushTargetParserForTesting(); snapshot = progress.snapshot
            }
            if live { XCTAssertEqual(snapshot.filePreview?.document.text, Self.file) }
            else { XCTAssertNotEqual(snapshot.filePreview?.document.text, Self.file, "The per-token decode loses the characters") }
            XCTAssertEqual(snapshot.generatedTokens, tokens.count)
            XCTAssertGreaterThan(snapshot.writingTokens, 0)
            XCTAssertEqual(snapshot.toolGeneratedTokens, tokens.count - Self.call.utf8.prefix { $0 != UInt8(ascii: ">") }.count, "live=\(live)")
        }
    }

    /// Stop or an excluded stop token takes back the last token, then the pass
    /// ends. Its bytes do not reach the progress object through the flush, and
    /// the next pass starts clean.
    func testADiscardedTokenLeavesNothingBehind() async throws {
        let tokenizer = try await tokenizer()
        let kept = "ok ├"
        // The discarded token is the first byte of "Т": held by the decoder.
        let tokens = kept.utf8.map { Int($0) } + [Int("Т".utf8.first!)]
        let discarded = run(tokens, tokenizer: tokenizer, live: true, discardLast: true, renderedSuffix: "")
        XCTAssertEqual(discarded.texts.joined(), kept, "\(discarded.texts)")
        XCTAssertFalse(discarded.texts.contains { $0.contains("\u{FFFD}") })
        XCTAssertEqual(discarded.progress.count, kept.utf8.count)
        // Without the restore the flush would have sent U+FFFD for that byte.
        let notDiscarded = run(tokens, tokenizer: tokenizer, live: true, renderedSuffix: "")
        XCTAssertEqual(notDiscarded.texts.joined(), kept + "\u{FFFD}")
        // A new pass: nothing of the discarded byte.
        let next = run("Да".utf8.map { Int($0) }, tokenizer: tokenizer, live: true, renderedSuffix: "")
        XCTAssertEqual(next.texts.joined(), "Да")
        XCTAssertEqual(next.progress.count, 4)
    }

    /// A tokenizer without an incremental decoder keeps the per-token decode.
    func testWithoutAnIncrementalDecoderThePerTokenDecodeStays() async throws {
        let tokenizer = try await tokenizer(decoder: ["type": "WordPiece", "prefix": "##", "cleanup": true])
        XCTAssertNil(LiveTokenText.decoder(for: tokenizer))
        let tokens = "ab ├".utf8.map { Int($0) }
        let fallback = run(tokens, tokenizer: tokenizer, live: true, renderedSuffix: "")
        XCTAssertEqual(fallback.texts, tokens.map { tokenizer.decode(tokenIds: [$0]) })
        XCTAssertEqual(fallback.counts, Array(1...tokens.count))
    }

    /// The Debug harness's observing tokenizer: the progress decoder is made
    /// from the tokenizer it wraps, so the harness records no new event.
    func testTheObservingHarnessSeesNoIncrementalEvents() async throws {
        let base = try await tokenizer()
        let events = Texts()
        let observe: @Sendable (MLXTokenizerObservation) -> Void = { event in
            if case .incrementalDecoded = event { events.add("incremental") }
        }
        let observing = MLXObservingTokenizer(base: base, observe: observe)
        var decoder = try XCTUnwrap(LiveTokenText.decoder(for: observing))
        let text = Self.file.utf8.map { decoder.append(token: Int($0)) }.joined() + decoder.finish()
        XCTAssertEqual(text, Self.file)
        XCTAssertEqual(events.all, [])
    }
}
