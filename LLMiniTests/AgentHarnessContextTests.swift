import Foundation
import MLX
import MLXLMCommon
import XCTest
@testable import LLMini

/// Harness step 4 (spec 6.2, 6.4): the clean-context trigger, and reasoning kept
/// only for the last turns when that is configured.
final class AgentHarnessContextTests: XCTestCase {
    /// The chat's Trigger at 50 % of a 64K window is the spec's 32K: after a
    /// compaction to ~12K the next one comes at 32K again, not at 44K.
    func testLowTriggerStaysLowAfterACompaction() {
        let window = 65_536
        let low = AgentMeasuredTranscriptPolicy.nextSoftTrigger(window: window, ratio: 0.5, lastCompactedPromptTokens: 12_000)
        let target = AgentMeasuredTranscriptPolicy.workingTarget(window: window, ratio: 0.5)
        XCTAssertEqual(low, target)
        XCTAssertLessThan(low ?? .max, 34_000)
        XCTAssertEqual(low, 32_768)
        // A small window at the default trigger grows only up to the answer reserve (16 GB Macs on 32K).
        XCTAssertEqual(AgentMeasuredTranscriptPolicy.nextSoftTrigger(window: 32_768, ratio: 0.85, lastCompactedPromptTokens: 12_000),
                       24_576)
        // The usual trigger keeps its 32K growth margin while that leaves room for an answer.
        XCTAssertEqual(AgentMeasuredTranscriptPolicy.nextSoftTrigger(window: window, ratio: 0.85, lastCompactedPromptTokens: 12_000),
                       55_705)
        XCTAssertEqual(AgentMeasuredTranscriptPolicy.nextSoftTrigger(window: window, ratio: 0.85, lastCompactedPromptTokens: 30_000),
                       57_344)
        XCTAssertEqual(AgentMeasuredTranscriptPolicy.nextSoftTrigger(window: 262_144, ratio: 0.85, lastCompactedPromptTokens: 80_000),
                       80_000 + AgentMeasuredTranscriptPolicy.compactionGrowthMargin)
    }

    /// The trigger as it was before the answer reserve: the working target, then
    /// the growth margin past the last compaction.
    private func earlierTrigger(window: Int, ratio: Double, last: Int?) -> Int? {
        guard let target = ContextCompactionPolicy.triggerTokenLimit(contextLimit: window, triggerRatio: ratio,
                                                                     reservedOutputTokens: 0) else { return nil }
        guard let last, last >= 0 else { return target }
        let (grown, overflow) = last.addingReportingOverflow(AgentMeasuredTranscriptPolicy.growthMargin(target: target, ratio: ratio))
        return max(target, overflow ? Int.max : grown)
    }

    /// Whether the window holds a session record, the minimum growth and one full answer.
    private func reserveApplies(window: Int) -> Bool {
        let configuration = AgentHarnessConfiguration.default
        let reserve = min(configuration.detectors.passAnswerTokens, window / 2)
        return window - reserve >= AgentSessionRecord.targetTokens(window: window) + configuration.rebase.minimumGrowthTokens
    }

    /// The first trigger keeps one answer free where the window holds a session record,
    /// the minimum growth and that answer; smaller windows keep the ratio target.
    func testFirstTriggerKeepsRoomForOneAnswer() {
        let expected = [8_192: 6_963, 16_384: 13_926, 24_576: 20_889, 27_648: 23_500, 28_672: 20_480, 29_696: 21_504,
                        32_768: 24_576, 65_536: 55_705, 262_144: 65_536]
        for (window, trigger) in expected {
            XCTAssertEqual(AgentMeasuredTranscriptPolicy.softTarget(window: window, ratio: 0.85), trigger, "window \(window)")
            XCTAssertEqual(AgentMeasuredTranscriptPolicy.nextSoftTrigger(window: window, ratio: 0.85,
                lastCompactedPromptTokens: nil), trigger, "window \(window)")
        }
        // A ratio that leaves less than one answer gives way to the reserve.
        XCTAssertEqual(AgentMeasuredTranscriptPolicy.nextSoftTrigger(window: 65_536, ratio: 0.98, lastCompactedPromptTokens: nil),
                       57_344)
        // What a compaction must reach does not move.
        XCTAssertEqual(AgentMeasuredTranscriptPolicy.workingTarget(window: 29_696, ratio: 0.85), 25_241)
        XCTAssertEqual(AgentMeasuredTranscriptPolicy.workingTarget(window: 32_768, ratio: 0.75), 24_576)
        XCTAssertEqual(AgentMeasuredTranscriptPolicy.workingTarget(window: 262_144, ratio: .nan), 65_536)
    }

    /// 27,648 and 16,384 cannot hold a full answer beside a record and the
    /// minimum growth: their triggers stay past the window, where the hard
    /// boundary decides, as before.
    func testTriggerAfterACompaction() {
        let expected: [(window: Int, ratio: Double, last: Int, trigger: Int)] = [
            (29_696, 0.85, 10_889, 21_504), (32_768, 0.85, 12_000, 24_576), (65_536, 0.85, 12_000, 55_705),
            (65_536, 0.85, 30_000, 57_344), (262_144, 0.85, 80_000, 112_768), (27_648, 0.85, 11_000, 43_768),
            (16_384, 0.85, 5_000, 37_768), (65_536, 0.5, 12_000, 32_768),
        ]
        for row in expected {
            XCTAssertEqual(AgentMeasuredTranscriptPolicy.nextSoftTrigger(window: row.window, ratio: row.ratio,
                lastCompactedPromptTokens: row.last), row.trigger, "window \(row.window), ratio \(row.ratio), last \(row.last)")
        }
    }

    /// Where the reserve does not apply the trigger is the earlier one; where it
    /// does, the first trigger keeps one answer free and is never later than before.
    /// What a compaction must reach is the earlier working target everywhere.
    func testAnswerReserveChangesOnlyTheTriggerOfWindowsThatHoldAnAnswer() {
        for ratio in [0.50, 0.75, 0.85, 0.98] {
            for window in stride(from: 8_192, through: 131_072, by: 1_024) {
                let label = "window \(window), ratio \(ratio)"
                let earlier = earlierTrigger(window: window, ratio: ratio, last: nil)
                XCTAssertEqual(AgentMeasuredTranscriptPolicy.workingTarget(window: window, ratio: ratio), earlier, label)
                let applies = reserveApplies(window: window)
                XCTAssertEqual(applies, window >= 28_672, label)
                if applies {
                    let first = AgentMeasuredTranscriptPolicy.nextSoftTrigger(window: window, ratio: ratio,
                                                                              lastCompactedPromptTokens: nil) ?? .max
                    XCTAssertGreaterThanOrEqual(window - first, min(8_192, window / 2), label)
                    XCTAssertLessThanOrEqual(first, earlier ?? .max, label)
                    let ratioTarget = earlier ?? .max
                    var lasts = [first, ratioTarget, window - 1]
                    if first < ratioTarget { lasts += [first + 1, ratioTarget - 1] }
                    for last in lasts {
                        let trigger = AgentMeasuredTranscriptPolicy.nextSoftTrigger(window: window, ratio: ratio,
                                                                                    lastCompactedPromptTokens: last) ?? .max
                        XCTAssertLessThanOrEqual(trigger, earlierTrigger(window: window, ratio: ratio, last: last) ?? .max,
                                                 "\(label), last \(last)")
                        if last < ratioTarget {
                            XCTAssertLessThanOrEqual(trigger, ratioTarget, "\(label), last \(last)")
                        }
                    }
                } else {
                    for last in [nil, 5_000, 11_000, window - 1] as [Int?] {
                        XCTAssertEqual(AgentMeasuredTranscriptPolicy.nextSoftTrigger(window: window, ratio: ratio,
                            lastCompactedPromptTokens: last), earlierTrigger(window: window, ratio: ratio, last: last),
                            "\(label), last \(last.map(String.init) ?? "none")")
                    }
                }
            }
        }
    }

    /// A GGUF run with a 29,696-token window: the prompt reached 24,515, under the
    /// 85 % trigger, and three passes were cut at the end of the window. After the
    /// clean context at 10,889 the trigger went past the window.
    func testSmallWindowCompactsBeforeTheAnswerRunsOutOfRoom() {
        let window = 29_696
        XCTAssertFalse(AgentMeasuredTranscriptPolicy.shouldCompact(tokens: 21_503, window: window))
        XCTAssertTrue(AgentMeasuredTranscriptPolicy.shouldCompact(tokens: 21_504, window: window))
        for prompt in [24_515, 24_806, 25_097] {
            XCTAssertTrue(AgentMeasuredTranscriptPolicy.shouldCompact(tokens: prompt, window: window))
        }
        let next = AgentMeasuredTranscriptPolicy.nextSoftTrigger(window: window, ratio: 0.85, lastCompactedPromptTokens: 10_889)
        XCTAssertEqual(next, 21_504)
        XCTAssertLessThan(next ?? .max, window)
        XCTAssertGreaterThanOrEqual(window - (next ?? .max), AgentHarnessConfiguration.default.detectors.passAnswerTokens)
        XCTAssertFalse(AgentMeasuredTranscriptPolicy.shouldCompact(tokens: 21_504, window: window, lastCompactedPromptTokens: 10_889))
        XCTAssertTrue(AgentMeasuredTranscriptPolicy.shouldCompact(tokens: 21_505, window: window, lastCompactedPromptTokens: 10_889))
        XCTAssertEqual(ContextCompactionCountdown.agent(window: window, ratio: 0.85, lastCompactedPromptTokens: 10_889), 21_505)
    }

    /// A prompt compaction cannot bring under the answer reserve still grows by the
    /// minimum before the next attempt, instead of being compacted on every pass;
    /// below the ratio target only up to the ratio target.
    func testIrreduciblePromptGrowsByTheMinimumBeforeTheNextAttempt() {
        let minimum = AgentHarnessConfiguration.default.rebase.minimumGrowthTokens
        for last in [21_504, 22_000] {
            XCTAssertEqual(AgentMeasuredTranscriptPolicy.nextSoftTrigger(window: 29_696, ratio: 0.85,
                lastCompactedPromptTokens: last), 25_241, "last \(last)")
        }
        for (window, last) in [(29_696, 25_241), (65_536, 57_000), (65_536, 57_344)] {
            XCTAssertEqual(AgentMeasuredTranscriptPolicy.nextSoftTrigger(window: window, ratio: 0.85,
                lastCompactedPromptTokens: last), last + minimum, "window \(window), last \(last)")
            XCTAssertFalse(AgentMeasuredTranscriptPolicy.shouldCompact(tokens: min(window - 1, last + 500), window: window,
                lastCompactedPromptTokens: last), "window \(window), last \(last)")
        }
        XCTAssertTrue(AgentMeasuredTranscriptPolicy.shouldCompact(tokens: 29_696, window: 29_696, lastCompactedPromptTokens: 22_000),
                      "The physical window still wins")
        XCTAssertEqual(AgentMeasuredTranscriptPolicy.nextSoftTrigger(window: 65_536, lastCompactedPromptTokens: Int.max), Int.max)
        XCTAssertEqual(AgentMeasuredTranscriptPolicy.softTarget(window: .max), 65_536)
        XCTAssertEqual(AgentMeasuredTranscriptPolicy.nextSoftTrigger(window: .max, lastCompactedPromptTokens: Int.max), Int.max)
    }

    /// An attempt between the soft trigger and the ratio target that cannot reach
    /// the record target must not delay the attempt the ratio target makes.
    func testAnEarlyAttemptDoesNotDelayTheRatioTargetAttempt() {
        let policy = AgentMeasuredTranscriptPolicy.self
        for (last, trigger) in [(21_504, 25_241), (22_000, 25_241), (25_240, 25_241), (25_241, 33_433), (10_889, 21_504)] {
            XCTAssertEqual(policy.nextSoftTrigger(window: 29_696, ratio: 0.85, lastCompactedPromptTokens: last), trigger,
                           "last \(last)")
        }
        XCTAssertFalse(policy.shouldCompact(tokens: 25_241, window: 29_696, lastCompactedPromptTokens: 22_000))
        XCTAssertTrue(policy.shouldCompact(tokens: 25_242, window: 29_696, lastCompactedPromptTokens: 22_000))
        XCTAssertTrue(policy.shouldCompact(tokens: 25_400, window: 29_696, lastCompactedPromptTokens: 22_000))
        XCTAssertEqual(policy.softTarget(window: 32_768, ratio: 0.85), 24_576)
        XCTAssertEqual(policy.workingTarget(window: 32_768, ratio: 0.85), 27_852)
        for (last, trigger) in [(25_000, 27_852), (27_852, 36_044), (12_000, 24_576)] {
            XCTAssertEqual(policy.nextSoftTrigger(window: 32_768, ratio: 0.85, lastCompactedPromptTokens: last), trigger,
                           "last \(last)")
        }
        for (last, trigger) in [(30_000, 57_344), (57_000, 65_192), (57_344, 65_536)] {
            XCTAssertEqual(policy.nextSoftTrigger(window: 65_536, ratio: 0.85, lastCompactedPromptTokens: last), trigger,
                           "last \(last)")
        }
    }

    /// With no answer cap, or a negative one, there is no reserve: the triggers
    /// are the earlier ones.
    func testNoAnswerCapKeepsTheEarlierTrigger() {
        let policy = AgentMeasuredTranscriptPolicy.self
        for cap in [0, -1] {
            XCTAssertEqual(policy.softTarget(window: 29_696, ratio: 0.85, passAnswerTokens: cap), 25_241)
            XCTAssertEqual(policy.nextSoftTrigger(window: 29_696, ratio: 0.85, lastCompactedPromptTokens: nil,
                                                  passAnswerTokens: cap), 25_241)
            XCTAssertEqual(policy.nextSoftTrigger(window: 29_696, ratio: 0.85, lastCompactedPromptTokens: 10_889,
                                                  passAnswerTokens: cap), 43_657)
            XCTAssertEqual(policy.nextSoftTrigger(window: 32_768, ratio: 0.85, lastCompactedPromptTokens: 12_000,
                                                  passAnswerTokens: cap), 44_768)
            XCTAssertEqual(policy.nextSoftTrigger(window: 65_536, ratio: 0.85, lastCompactedPromptTokens: 30_000,
                                                  passAnswerTokens: cap), 62_768)
            XCTAssertEqual(policy.nextSoftTrigger(window: 65_536, ratio: 0.98, lastCompactedPromptTokens: nil,
                                                  passAnswerTokens: cap), 64_225)
        }
    }

    /// Below the window a record that misses the record target is still taken when
    /// it frees the minimum growth, lands under the first trigger and leaves half
    /// the window free, only where the answer reserve lowered the first trigger.
    func testSoftRecordLimit() {
        let policy = AgentMeasuredTranscriptPolicy.self
        for (prompt, limit) in [(25_816, 14_848), (22_002, 13_810), (21_505, 13_313), (25_242, 14_848), (29_000, 14_848)] {
            XCTAssertEqual(policy.softRecordLimit(window: 29_696, ratio: 0.85, prompt: prompt), limit, "prompt \(prompt)")
        }
        XCTAssertEqual(policy.softRecordLimit(window: 32_768, ratio: 0.85, prompt: 26_000), 16_384)
        XCTAssertEqual(policy.softRecordLimit(window: 54_000, ratio: 0.85, prompt: 46_000), 27_000)
        XCTAssertEqual(policy.softRecordLimit(window: 65_536, ratio: 0.98, prompt: 60_000), 32_768,
                       "the reserve lowered this trigger")
        // The first trigger is the working target itself: nothing changes.
        for (window, prompt) in [(55_000, 46_800), (65_536, 56_000), (65_536, 60_000), (262_144, 70_000)] {
            XCTAssertNil(policy.softRecordLimit(window: window, ratio: 0.85, prompt: prompt), "window \(window)")
        }
        // Windows that cannot hold a full answer beside a record keep waiting for the window.
        for window in [27_648, 16_384] {
            XCTAssertNil(policy.softRecordLimit(window: window, ratio: 0.85, prompt: window - 1), "window \(window)")
        }
        XCTAssertNil(policy.softRecordLimit(window: 29_696, prompt: 25_816, passAnswerTokens: 0))
        XCTAssertNil(policy.softRecordLimit(window: nil, prompt: 25_816))
        XCTAssertNil(policy.softRecordLimit(window: 29_696, prompt: 8_192), "nothing freed")
        XCTAssertNil(policy.softRecordLimit(window: 29_696, prompt: 1_000), "a prompt under the minimum growth")
        XCTAssertNil(policy.softRecordLimit(window: 29_696, prompt: Int.min))
        // After a record is taken, and after an attempt that kept the history.
        XCTAssertEqual(policy.nextSoftTrigger(window: 29_696, ratio: 0.85, lastCompactedPromptTokens: 13_221), 21_504)
        XCTAssertEqual(policy.nextSoftTrigger(window: 29_696, ratio: 0.85, lastCompactedPromptTokens: 22_002), 25_241)
    }

    /// Spec 6.4, opt-in: a compaction keeps the reasoning of the last N kept turns only.
    @MainActor
    func testCompactionDropsOlderReasoningWhenAsked() throws {
        func turn(_ index: Int) -> [Chat.Message] {
            let call = ToolCall(function: .init(name: "read_file", arguments: ["path": .string("f\(index).swift")]), id: "c\(index)")
            return [.assistant(ToolTurnReasoningCarrier.wrap("thought \(index)", content: "step \(index)"), toolCalls: [call]),
                    .tool("result \(index)", id: "c\(index)")]
        }
        let messages: [Chat.Message] = [.system("S"), .user("The task")] + (0..<5).flatMap(turn)
        let rows = AgentMeasuredTranscriptPolicy.sessionRecordRows(messages)
        var plan = try XCTUnwrap(AgentSessionRecord.plans(rows: rows, task: "The task", number: 1)?.first)
        XCTAssertNil(plan.keepReasoningTurns, "off unless configured")
        let untouched = AgentMeasuredTranscriptPolicy.applying(plan, to: messages, placement: .ownMessage)
        XCTAssertEqual(untouched.filter { ToolTurnReasoningCarrier.split($0.content).reasoning != nil }.count, plan.keptTurns)
        plan.keepReasoningTurns = 1
        let applied = AgentMeasuredTranscriptPolicy.applying(plan, to: messages, placement: .ownMessage)
        let withReasoning = applied.filter { ToolTurnReasoningCarrier.split($0.content).reasoning != nil }
        XCTAssertEqual(withReasoning.count, 1)
        XCTAssertEqual(ToolTurnReasoningCarrier.split(withReasoning[0].content).reasoning, "thought 4")
    }
}
