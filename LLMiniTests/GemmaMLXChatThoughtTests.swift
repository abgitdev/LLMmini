import Foundation
import CryptoKit
import XCTest
import MLXLMCommon
@testable import LLMini

/// Ordinary Chat on MLX with Gemma 4: the model's thought channel must become the
/// message's thought and never visible answer text, live and stored, with the
/// Thinking switch on or off. These tests drive the Chat path's own normaliser
/// (`MLXOutputNormalizer.ChatStream`, engine-normalised producer), the chunk
/// presentation, the post-pass repair, and the projections the message view uses
/// (`StoredMessage.parsedThinking`, `AssistantReasoningText`).
final class GemmaMLXChatThoughtTests: XCTestCase {
    /// gemma-4-12B-it-MLX-4bit, Chat benchmark turn 1, stored content as recorded.
    static let turn1 = #"""
<|channel>thought
*   Departure: Lisbon, 21:40.
    *   Arrival: Madrid, 08:25 (next morning).
    *   Ticket cost: 54 Euros.
    *   Discount: 15%.

    1.  Calculate journey duration.
    2.  Calculate final price.
    3.  Write a four-line poem about falling asleep on a night train.
    4.  End with specific lines:
        DURATION:<hours>h<minutes>m
        PRICE:<amount with two decimals> EUR

    *   *Duration:*
        From 21:40 to 00:00 (midnight) = 2 hours and 20 minutes.
        From 00:00 to 08:25 = 8 hours and 25 minutes.
        Total: 2 hours 20 minutes + 8 hours 25 minutes = 10 hours 45 minutes.
        *Alternative Calculation:*
        From 21:40 to 08:40 is 11 hours.
        Subtract 15 minutes (since it's 08:25).
        11 hours - 15 minutes = 10 hours 45 minutes.

    *   *Price:*
        Original Price: 54.00 EUR.
        Discount: 15% of 54 = 0.15 * 54.
        $0.15 \times 50 = 7.5$
        $0.15 \times 4 = 0.6$
        Total Discount = 8.10.
        Final Price: $54.00 - 8.10 = 45.90$.

    *   *Poem:*
        The rhythmic click of steel on track,
        The shadows dance in velvet black.
        A gentle sway, a world in flight,
        Lost in dreams throughout the night.

    *   *Formatting:*
        Ending lines must be:
        DURATION: 10h 45m
        PRICE: 45.90 EUR

    *   Requirement: Reply in the user's language (English).
    *   Check Calculation:
        Start: 21:40.
        End: 08:25.
        Time elapsed = (24:00 - 21:40) + 08:25 = 2:20 + 8:25 = 10:45. Correct.
        Price: 54 * 0.85 = 45.90. Correct.
    *   Check Poem Line Count: 4 lines. Correct.
    *   Check Ending Format: Exactly as requested.

    1. How long is the journey?
    2. How much do I pay?
    3. Poem.
    4. Final lines.

    *Self-Correction during drafting:* Ensure the price is displayed with two decimals as requested. 45.90.

    1. The journey duration is 10 hours and 45 minutes.
    2. You will pay 45.90 EUR.
    3. Poem.
    4. Formatting.

    Wait, the prompt asks for the answers to the questions. I'll provide the answers clearly then the poem, then the final tags.

    *Let's re-read:*
    1. How long is the journey?
    2. How much do I pay?
    3. Write a four-line poem...

    *Drafting the response:*
    The journey lasts for 10 hours and 45 minutes.
    The final price after the 15% discount is 45.90 EUR.

    The rhythm hums a steady beat,
    As sleeping dreams and shadows meet.
    Through rolling hills and moonlit dreams,
    The train glides on its iron streams.

    DURATION: 10h 45m
    PRICE: 45.90 EUR

    Wait, let me re-calculate the price just to be absolutely sure.
    54 * 0.15 = 8.1.
    54 - 8.1 = 45.9.
    Yes, 45.90.

    Let's double check the time.
    21:40 to 22:40 (1h)
    22:40 to 23:40 (2h)
    23:40 to 00:40 (3h)
    00:40 to 01:40 (4h)
    01:40 to 02:40 (5h)
    02:40 to 03:40 (6h)
    03:40 to 04:40 (7h)
    04:40 to 05:40 (8h)
    05:40 to 06:40 (9h)
    06:40 to 07:40 (10h)
    07:40 to 08:25 (45 mins).
    Total: 10h 45m.

    Ready.

    User Language: English.
    Final check on instructions:
    "End your reply with exactly these two lines:"
    DURATION:<hours>h<minutes>m
    PRICE:<amount with two decimals> EUR

    Wait, looking at the prompt:
    "1. How long is the journey?
    2. How much do I pay?
    3. Write a four-line poem..."

    I will provide the text for these.

    Refined text:
    1. The journey takes 10 hours and 45 minutes.
    2. You will pay 45.90 EUR.
    3.
    The rhythm hums a steady beat,
    As sleeping dreams and shadows meet.
    Through rolling hills and moonlit dreams,
    The train glides on its iron streams.

    DURATION: 10h 45m
    PRICE: 45.90 EUR

    One last check on the math:
    $54 \times 0.85 = 45.9$.
    Correct.

    One last check on the time:
    21:40 to 08:25.
    To 08:40 would be 11 hours.
    08:25 is 15 minutes before 08:40.
    11 hours - 15 minutes = 10 hours 45 minutes.
    Correct.<channel|>1. The journey is 10 hours and 45 minutes long.
2. You will pay 45.90 EUR.
3. 
The rhythm hums a steady beat,
As sleeping dreams and shadows meet.
Through rolling hills and moonlit dreams,
The train glides on its iron streams.

DURATION: 10h 45m
PRICE: 45.90 EUR
"""#
    static let turn1SHA256 = "54a9d45b180d7ee711a05ef2c7ea473506a9d6061c39ccfe12f202f658c7a35d"
    static let markers = ["<|channel>", "<channel|>", "<think>", "</think>", "<|channel|>"]

    struct Projection { let content: String; let answer: String; let thought: String; let partialAnswers: [String] }

    /// What `consume(_:settings:…)` stores, fed in `pieces`, and what the view shows.
    @MainActor
    static func chat(_ pieces: [String], thinkingEnabled: Bool, preOpens: Bool) -> Projection {
        var normalizer = MLXOutputNormalizer.ChatStream(harmony: false, producer: .engineNormalized)
        var content = ""
        var partial: [String] = []
        func append(_ text: String) {
            guard !text.isEmpty else { return }
            content += MLXAgentThinkingPresentationPolicy.presentedChunk(text, messageIsEmpty: content.isEmpty,
                presentationThinkingEnabled: thinkingEnabled, preOpensThinking: preOpens)
            partial.append(StoredMessage(role: "assistant", content: content).parsedThinking.answer)
        }
        for piece in pieces { append(normalizer.consume(piece)) }
        append(normalizer.finish())
        content = MLXAgentThinkingPresentationPolicy.repairedContentAfterPass(content,
            presentationThinkingEnabled: thinkingEnabled, contentWasEmptyAtPassStart: true)
        let parsed = StoredMessage(role: "assistant", content: content).parsedThinking
        return Projection(content: content,
            answer: AgentUXPresentationPolicy.textRemovingTerminalMarker(parsed.answer),
            thought: AssistantReasoningText.value(parsed), partialAnswers: partial)
    }

    static func pieces(_ raw: String, size: Int) -> [String] {
        var result: [String] = []
        var index = raw.startIndex
        while index < raw.endIndex {
            let next = raw.index(index, offsetBy: size, limitedBy: raw.endIndex) ?? raw.endIndex
            result.append(String(raw[index..<next])); index = next
        }
        return result
    }

    static func splits(_ raw: String) -> [[String]] {
        [GemmaRawPassFixture.tokenPieces(raw), pieces(raw, size: 1), pieces(raw, size: 3), [raw]]
    }

    @MainActor
    func assertChat(_ raw: String, answer: String, thought: String, preOpenedPass: Bool = true,
                    file: StaticString = #filePath, line: UInt = #line) {
        for thinkingEnabled in [true, false] {
            for preOpens in [false, true] where (thinkingEnabled || !preOpens) && (preOpenedPass || !preOpens) {
                for split in Self.splits(raw) {
                    let label = "thinking \(thinkingEnabled) preOpens \(preOpens) pieces \(split.count)"
                    let result = Self.chat(split, thinkingEnabled: thinkingEnabled, preOpens: preOpens)
                    XCTAssertEqual(result.answer, answer, label, file: file, line: line)
                    XCTAssertEqual(result.thought, thought, label, file: file, line: line)
                    for marker in Self.markers {
                        XCTAssertFalse(result.answer.contains(marker), "\(marker) in answer, \(label)", file: file, line: line)
                        XCTAssertFalse(result.thought.contains(marker), "\(marker) in thought, \(label)", file: file, line: line)
                    }
                    // Live: no partial answer ever shows a marker or any thought text.
                    for shown in result.partialAnswers {
                        XCTAssertTrue(answer.hasPrefix(shown.trimmingCharacters(in: .whitespacesAndNewlines)),
                            "live answer \(shown.prefix(80).debugDescription), \(label)", file: file, line: line)
                    }
                }
            }
        }
    }

    func testFixtureIsTheRecordedTurn() {
        XCTAssertEqual(SHA256.hash(data: Data(Self.turn1.utf8)).map { String(format: "%02x", $0) }.joined(), Self.turn1SHA256)
    }

    @MainActor
    func testRecordedTurnShowsThoughtAsThoughtAndAnswerAfterClose() throws {
        let raw = Self.turn1
        let close = try XCTUnwrap(raw.range(of: "<channel|>"))
        let thought = String(raw[raw.index(raw.startIndex, offsetBy: "<|channel>thought".count)..<close.lowerBound])
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let answer = String(raw[close.upperBound...]).trimmingCharacters(in: .whitespacesAndNewlines)
        XCTAssertTrue(answer.hasPrefix("1. The journey is 10 hours and 45 minutes long."))
        XCTAssertTrue(answer.hasSuffix("PRICE: 45.90 EUR"))
        assertChat(raw, answer: answer, thought: thought)
    }

    @MainActor
    func testDoubledOpenerAndDoubledCloseEmptyThoughtAndPlainAnswer() {
        assertChat("<|channel>thought\n<|channel>thought\n<channel|><channel|>The answer is 42.", answer: "The answer is 42.", thought: "")
        assertChat("<|channel>thought\n<channel|>Hello.", answer: "Hello.", thought: "")
        assertChat("<|channel>thought<channel|>Hello.", answer: "Hello.", thought: "")
        // A pass whose prompt pre-opened a thought reads text before a close as thought.
        assertChat("Hello, a plain answer with no channel.", answer: "Hello, a plain answer with no channel.", thought: "",
                   preOpenedPass: false)
    }

    /// Words that are also channel labels stay in the answer when they arrive alone.
    @MainActor
    func testLabelWordsInTheAnswerAreKept() {
        let answer = "I thought the final analysis was right."
        let pieces = ["<|channel>", "thought", "\nCheck.", "<channel|>", "I", " thought", " the", " final", " analysis", " was right."]
        for thinkingEnabled in [true, false] {
            let result = Self.chat(pieces, thinkingEnabled: thinkingEnabled, preOpens: false)
            XCTAssertEqual(result.answer, answer)
            XCTAssertEqual(result.thought, "Check.")
        }
        let plain = Self.chat(["Final", " thought", ":", " final", " analysis"], thinkingEnabled: true, preOpens: false)
        XCTAssertEqual(plain.answer, "Final thought: final analysis")
    }

    /// Other families on this path are passed through as before.
    @MainActor
    func testOtherFamiliesOnTheChatPathAreUnchanged() {
        for raw in ["<think>\nQwen thinks.\n</think>\n\nQwen answers.", "Plain text with <b>tags</b>, |pipes| and a <channel word.",
                    "<think>LFM thinks</think>LFM answers <b>bold</b>."] {
            for split in Self.splits(raw) {
                var normalizer = MLXOutputNormalizer.ChatStream(harmony: false, producer: .engineNormalized)
                let output = split.map { normalizer.consume($0) }.joined() + normalizer.finish()
                XCTAssertEqual(output, raw, "pieces \(split.count)")
            }
        }
    }
}

extension GemmaMLXChatThoughtTests {
    /// The prompt side stays as before: an earlier Gemma answer goes back to the
    /// model without its thought (Gemma's template drops only its own channel).
    @MainActor
    func testEarlierGemmaAnswersGoBackWithoutTheirThought() {
        let stored = Self.chat(GemmaRawPassFixture.tokenPieces(Self.turn1), thinkingEnabled: true, preOpens: false).content
        let messages: [Chat.Message] = [.user("Plan my trip"), .assistant(stored), .user("And with a delay?")]
        let gemma = GemmaChatHistoryPolicy.modelMessages(messages, isGemma: true)
        XCTAssertEqual(gemma.map(\.content), ["Plan my trip", ThinkingParser.parse(stored).answer, "And with a delay?"])
        XCTAssertTrue(gemma[1].content.hasPrefix("1. The journey is 10 hours and 45 minutes long."))
        XCTAssertFalse(gemma[1].content.contains("Departure: Lisbon"))
        for marker in Self.markers { XCTAssertFalse(gemma[1].content.contains(marker), marker) }
        // Other models, and content stored raw by earlier builds, are unchanged.
        XCTAssertEqual(GemmaChatHistoryPolicy.modelMessages(messages, isGemma: false).map(\.content), messages.map(\.content))
        XCTAssertEqual(GemmaChatHistoryPolicy.modelMessages([.assistant(Self.turn1)], isGemma: true).first?.content, Self.turn1)
    }
}
