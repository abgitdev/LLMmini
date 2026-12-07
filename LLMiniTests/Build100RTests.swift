import MLXLMCommon
import XCTest
@testable import LLMini

final class Build100RTranscriptTests: XCTestCase {





    func testClippedPartialReadRetainsItsExactNextPageState() {
        let result = "[ROADMAP.md · lines 1-160]\n"
            + String(repeating: "R", count: 11_000)
            + "\n… (more available; call read_file with start_line 161)"
        let bounded = MLXFullHistoryTranscriptPolicy.modelMessages(
            from: [.tool(result, id: "partial")],
            aggregateToolResultBytes: MLXFullHistoryTranscriptPolicy
                .standardAggregateToolResultBytes,
            singleToolResultBytes: MLXFullHistoryTranscriptPolicy
                .standardSingleToolResultBytes
        )

        XCTAssertTrue(
            bounded[0].content
                .hasSuffix("… (more available; call read_file with start_line 161)")
        )
        XCTAssertFalse(bounded[0].content.contains("needed page again"))
    }

    func testDuplicateMarkerDoesNotInviteRefetch() {
        XCTAssertFalse(
            MLXFullHistoryTranscriptPolicy.duplicateMarker
                .localizedCaseInsensitiveContains("fetch")
        )
        XCTAssertFalse(
            MLXFullHistoryTranscriptPolicy.duplicateMarker
                .localizedCaseInsensitiveContains("read_file")
        )
    }

    func testOverviewObservationBudgetPreservesAFullReadPage() {
        let page = "[ROADMAP.md · lines 1-160]\n"
            + String(repeating: "R", count: AgentToolbox.maxReadPageBytes)
            + "\n… (more available; call read_file with start_line 161)"

        let observation = AgentContextEngine.summarizedToolContent(
            page,
            maximumBytes: AgentContextEngine.maximumOverviewToolSummaryBytes
        )

        XCTAssertEqual(observation, page)
        XCTAssertGreaterThan(
            observation.utf8.count,
            AgentContextEngine.maximumToolSummaryBytes
        )
        XCTAssertLessThanOrEqual(
            observation.utf8.count,
            AgentContextEngine.maximumOverviewToolSummaryBytes
        )
    }

    func testAnOrdinaryReadPageNowReachesTheModelWhole() {
        let page = "[Packages/GameCore/Sources/GameCore/MoveGeneration.swift · lines 1-160]\n"
            + String(repeating: "S", count: 7_349)
            + "\n… (more available; call read_file with start_line 161)"

        let summarized = AgentContextEngine.summarizedToolContent(
            page,
            maximumBytes: AgentContextEngine.maximumToolSummaryBytes
        )
        XCTAssertNotEqual(summarized, page, "the old budget did cut this page")

        let whole = AgentContextEngine.summarizedToolContent(
            page,
            maximumBytes: AgentContextEngine.observationLimit(
                forToolNamed: "read_file"
            )
        )
        XCTAssertEqual(whole, page)
    }

    func testOnlyBoundedPageToolsGetTheLargerBudget() {
        for name in ["read_file", "read_skill", "list_files", "search_code"] {
            XCTAssertEqual(
                AgentContextEngine.observationLimit(forToolNamed: name),
                AgentContextEngine.maximumBoundedPageToolBytes,
                name
            )
        }
        // Unbounded diagnostic output keeps the summary, where head + tail +
        // key diagnostics is the right shape.
        for name in ["run_command", "git_commit", "write_file"] {
            XCTAssertEqual(
                AgentContextEngine.observationLimit(forToolNamed: name),
                AgentContextEngine.maximumToolSummaryBytes,
                name
            )
        }
    }

    /// The marker reported the line count of the *result*, and the model read
    /// it as the file's length — `163 lines` for a 197-line file — then went
    /// hunting for ranges to work around it.
    func testTruncationMarkerNeverReportsALineCount() {
        let content = String(repeating: "x\n", count: 20_000)

        let summarized = AgentContextEngine.summarizedToolContent(
            content,
            maximumBytes: AgentContextEngine.maximumToolSummaryBytes
        )

        XCTAssertTrue(summarized.contains("middle omitted"))
        XCTAssertTrue(summarized.contains("not of any file"))
        XCTAssertFalse(summarized.contains(" lines "))
        XCTAssertFalse(summarized.contains("\(content.split(separator: "\n").count)"))
    }

    /// Four layers stood between read_file and the model. Whichever is
    /// smallest is the one that actually decides, so the transcript budget can
    /// never sit below the observation budget.
    func testNoLowerLayerReCutsAPageThatTheObservationBudgetLetThrough() {
        XCTAssertGreaterThanOrEqual(
            MLXFullHistoryTranscriptPolicy.standardSingleToolResultBytes,
            AgentContextEngine.maximumBoundedPageToolBytes
        )

        let page = "[Sources/Big.swift · lines 1-160]\n"
            + String(repeating: "S", count: AgentToolbox.maxReadPageBytes)
        let messages: [Chat.Message] = [.tool(page, id: "1")]

        let rendered = MLXFullHistoryTranscriptPolicy.modelMessages(
            from: messages,
            aggregateToolResultBytes: MLXFullHistoryTranscriptPolicy
                .standardAggregateToolResultBytes,
            singleToolResultBytes: MLXFullHistoryTranscriptPolicy
                .standardSingleToolResultBytes,
            preservingPrefix: true
        )

        XCTAssertEqual(rendered.first?.content, page)
    }

    func testTheLargerBudgetStillCoversTheLargestDeclaredToolPage() {
        XCTAssertGreaterThan(
            AgentContextEngine.maximumBoundedPageToolBytes,
            AgentToolbox.maxListOutputBytes
        )
        XCTAssertGreaterThan(
            AgentContextEngine.maximumBoundedPageToolBytes,
            AgentToolbox.maxReadPageBytes
        )
    }
}

final class AgentGenerationWatchdogPolicyTests: XCTestCase {
    func testComputerBlankPrefixStopsAtCharacterBoundaryRegardlessOfChunking() {
        let limit = AgentGenerationWatchdogPolicy.maximumComputerWhitespaceCharacters
        var incremental = AgentGenerationWatchdogPolicy(stopsComputerWhitespace: true)
        for _ in 0..<(limit - 1) {
            incremental.observe("\n")
            XCTAssertNil(incremental.computerWhitespaceInterruption)
        }
        incremental.observe("")
        XCTAssertNil(incremental.computerWhitespaceInterruption)
        incremental.observe("\t")
        XCTAssertEqual(incremental.computerWhitespaceInterruption, .computerWhitespaceCharacters(limit))
        var batched = AgentGenerationWatchdogPolicy(stopsComputerWhitespace: true)
        batched.observe(String(repeating: " ", count: limit))
        XCTAssertEqual(batched.computerWhitespaceInterruption, incremental.computerWhitespaceInterruption)
    }

    func testComputerBlankPrefixAllowsOnlyKnownSplitChannelPreambles() {
        let blanks = String(repeating: "\n", count: AgentGenerationWatchdogPolicy.maximumComputerWhitespaceCharacters)
        var gemma = AgentGenerationWatchdogPolicy(stopsComputerWhitespace: true)
        for chunk in ["<|chan", "nel>thought", "<chan", "nel|>", blanks] { gemma.observe(chunk) }
        XCTAssertNotNil(gemma.computerWhitespaceInterruption)
        var pending = AgentGenerationWatchdogPolicy(stopsComputerWhitespace: true)
        pending.observe(blanks + "<|chan")
        XCTAssertNil(pending.computerWhitespaceInterruption, "An incomplete marker stays undecided")
        pending.observe("nel>final")
        XCTAssertNotNil(pending.computerWhitespaceInterruption)
    }

    func testComputerWhitespaceGuardNeverConfusesHiddenReasoningOrCodeWithBlankOutput() {
        let blanks = String(repeating: "\n", count: 2 * AgentGenerationWatchdogPolicy.maximumComputerWhitespaceCharacters)
        for content in ["Visible result", "<|channel>thought\nActual hidden reasoning<channel|>",
                        "<think>Actual hidden reasoning</think>", "```swift\nlet value = 1",
                        "<|channel>unknown", "thought"] {
            var watchdog = AgentGenerationWatchdogPolicy(stopsComputerWhitespace: true)
            watchdog.observe(content)
            watchdog.observe(blanks)
            XCTAssertNil(watchdog.computerWhitespaceInterruption, content)
        }
        var ordinary = AgentGenerationWatchdogPolicy()
        ordinary.observe(blanks)
        XCTAssertNil(ordinary.computerWhitespaceInterruption, "Ordinary Chat and Agent tasks are unchanged")
    }

    func testNativeToolPayloadWhitespaceIsNeverInterruptedByComputerBlankGuard() {
        let blanks = String(repeating: "\n", count: 2 * AgentGenerationWatchdogPolicy.maximumComputerWhitespaceCharacters)
        for marker in ["<|tool_call>", "<tool_call>", "<llmini_tool_call>", "<atem:function_calls>"] {
            var watchdog = AgentGenerationWatchdogPolicy(stopsComputerWhitespace: true)
            for character in marker { watchdog.observe(String(character)) }
            watchdog.observe(blanks)
            XCTAssertTrue(watchdog.reachedToolCall, marker)
            XCTAssertNil(watchdog.computerWhitespaceInterruption, marker)
        }
        var parsed = AgentGenerationWatchdogPolicy(stopsComputerWhitespace: true)
        parsed.observeToolCall()
        parsed.observe(blanks)
        XCTAssertNil(parsed.computerWhitespaceInterruption)
    }

    func testSilentStreamWatchdogHasTwoConsecutiveActionRecoveries() {
        XCTAssertEqual(
            AgentReasoningRecoveryPolicy.nextAttempt(after: 0),
            1
        )
        XCTAssertEqual(
            AgentReasoningRecoveryPolicy.nextAttempt(after: 1),
            2
        )
        XCTAssertNil(AgentReasoningRecoveryPolicy.nextAttempt(after: 2))
        // A recovery pass is ordered to call a mutation tool, so its output
        // budget has to fit one. 256 fitted a read_file call and nothing else.
        XCTAssertGreaterThanOrEqual(
            AgentReasoningRecoveryPolicy.maximumRecoveryOutputTokens,
            8_192
        )
        XCTAssertTrue(
            AgentReasoningRecoveryPolicy.prompt.contains(
                "previous pass stopped without a completed action"
            )
        )
        XCTAssertTrue(
            AgentReasoningRecoveryPolicy.prompt.contains(
                "no new work was verified"
            )
        )
    }

    func testConfirmedToolProgressStartsANewBoundedRecoveryWindow() async {
        let budget = AgentReasoningRecoveryBudget()

        let first = await budget.nextAttempt()
        let second = await budget.nextAttempt()
        let exhausted = await budget.nextAttempt()
        XCTAssertEqual(first, 1)
        XCTAssertEqual(second, 2)
        XCTAssertNil(exhausted)

        await budget.noteConfirmedProgress()

        let resetAttempts = await budget.attemptsForTesting()
        let afterProgress = await budget.nextAttempt()
        XCTAssertEqual(resetAttempts, 0)
        XCTAssertEqual(afterProgress, 1)
    }

    func testPassBudgetBoundsTwoRecoveriesPerToolAction() {
        XCTAssertEqual(
            AgentReasoningRecoveryPolicy.maximumPasses(
                toolCallLimit: 64,
                fixedPasses: 7
            ),
            199
        )
    }

    func testActiveReasoningMayContinuePastTheFormerUnitLimit() {
        var watchdog = AgentGenerationWatchdogPolicy()
        for _ in 0..<10_000 {
            watchdog.observe("reasoning")
        }

        XCTAssertEqual(watchdog.generatedUnits, 10_000)
        XCTAssertFalse(watchdog.reachedAnswerChannel)
        XCTAssertFalse(watchdog.reachedToolCall)
    }

    func testPhaseTrackingStillRecognizesAnswerAndToolChannels() {
        var watchdog = AgentGenerationWatchdogPolicy()
        watchdog.observe("</think>")
        XCTAssertTrue(watchdog.reachedAnswerChannel)
        watchdog.observe("<tool_call>")
        XCTAssertTrue(watchdog.reachedToolCall)
    }

    func testOnlySilentStreamsHaveATimeLimit() {
        XCTAssertEqual(
            AgentGenerationWatchdogPolicy.maximumSilentPassSeconds,
            30 * 60
        )
        XCTAssertTrue(
            AgentGenerationWatchdogPolicy.Interruption
                .silentPassSeconds(1_800)
                .errorDescription
                .contains("no token")
        )
    }
}

final class AgentPrefillTimePolicyTests: XCTestCase {
    func testRun85WouldHaveBeenCompactedBeforeItStarted() {
        XCTAssertTrue(AgentPrefillTimePolicy.requiresReduction(
            promptTokens: 17_738,
            tokensPerSecond: 14.9,
            contextLimit: 20_000
        ))
        let seconds = try? XCTUnwrap(AgentPrefillTimePolicy.estimatedSeconds(
            promptTokens: 17_738,
            tokensPerSecond: 14.9
        ))
        XCTAssertEqual(seconds ?? 0, 1_190, accuracy: 5)
    }

    func testAHealthyPrefillRateIsNeverCompactedForTime() {
        XCTAssertFalse(AgentPrefillTimePolicy.requiresReduction(
            promptTokens: 17_738,
            tokensPerSecond: 300,
            contextLimit: 20_000
        ))
    }

    func testRun91IsNotReducedBecauseTheWindowIsNearlyEmpty() {
        XCTAssertFalse(AgentPrefillTimePolicy.requiresReduction(
            promptTokens: 11_083,
            tokensPerSecond: 14.9,
            contextLimit: 257_024
        ))
    }

    func testAnUnknownWindowNeverDeletesEvidence() {
        XCTAssertFalse(AgentPrefillTimePolicy.requiresReduction(
            promptTokens: 17_738,
            tokensPerSecond: 1,
            contextLimit: nil
        ))
    }

    func testTheOccupancyFloorIsCrossedAtHalfTheWindow() {
        let limit = 257_024
        XCTAssertFalse(AgentPrefillTimePolicy.requiresReduction(
            promptTokens: limit / 2 - 1,
            tokensPerSecond: 1,
            contextLimit: limit
        ))
        XCTAssertTrue(AgentPrefillTimePolicy.requiresReduction(
            promptTokens: limit / 2 + 1,
            tokensPerSecond: 1,
            contextLimit: limit
        ))
    }

    /// The first pass of a run has measured nothing, and must not be reduced
    /// on the strength of an invented rate.
    func testNoMeasurementMeansNoReductionAndNoEstimateOnScreen() {
        XCTAssertFalse(AgentPrefillTimePolicy.requiresReduction(
            promptTokens: 17_738,
            tokensPerSecond: nil,
            contextLimit: 20_000
        ))
        XCTAssertNil(AgentPrefillTimePolicy.estimatedSeconds(
            promptTokens: 17_738,
            tokensPerSecond: nil
        ))
        XCTAssertEqual(
            AgentPrefillTimePolicy.activityLabel(
                promptTokens: 17_738,
                tokensPerSecond: nil
            ),
            "Prefilling 17,738 context tokens…"
        )
    }

    func testTheLabelShowsTheEstimateOnceItIsMeasured() {
        XCTAssertEqual(
            AgentPrefillTimePolicy.activityLabel(
                promptTokens: 17_738,
                tokensPerSecond: 14.9
            ),
            "Prefilling 17,738 context tokens (~19:50)…"
        )
    }

    /// Conservative on purpose: the slowest recent pass decides, so one fast
    /// outlier cannot authorise a twenty-minute prefill.
    func testEstimatorKeepsTheSlowestOfTheRecentPasses() {
        var estimator = MLXPrefillRateEstimator()
        XCTAssertNil(estimator.tokensPerSecond)

        estimator.record(promptTokens: 1_000, seconds: 10)
        XCTAssertEqual(estimator.tokensPerSecond ?? 0, 100, accuracy: 0.01)

        estimator.record(promptTokens: 1_000, seconds: 50)
        XCTAssertEqual(estimator.tokensPerSecond ?? 0, 20, accuracy: 0.01)

        estimator.record(promptTokens: 1_000, seconds: 5)
        XCTAssertEqual(estimator.tokensPerSecond ?? 0, 20, accuracy: 0.01)

        // Only the last three count, so the slow pass eventually ages out.
        estimator.record(promptTokens: 1_000, seconds: 4)
        estimator.record(promptTokens: 1_000, seconds: 4)
        XCTAssertEqual(estimator.tokensPerSecond ?? 0, 200, accuracy: 0.01)
    }

    func testGarbageMeasurementsAreIgnored() {
        var estimator = MLXPrefillRateEstimator()
        estimator.record(promptTokens: 0, seconds: 10)
        estimator.record(promptTokens: 1_000, seconds: 0)
        estimator.record(promptTokens: 1_000, seconds: 0.01)
        XCTAssertNil(estimator.tokensPerSecond)
    }

    /// A genuinely silent thirty-minute prefill is well past the compaction
    /// budget and must not be retried with the same full transcript.
    func testAStalledPrefillForcesTheNextPassToCompact() {
        let waited = AgentGenerationWatchdogPolicy.maximumSilentPassSeconds
        XCTAssertTrue(AgentPrefillTimePolicy.requiresReduction(
            promptTokens: 17_738,
            tokensPerSecond: 17_738 / waited,
            contextLimit: 20_000
        ))

        let attributed = AgentPrefillTimePolicy.unfinishedPrefillSeconds(
            waited: waited
        )
        XCTAssertEqual(attributed, waited, accuracy: 0.01)
        XCTAssertTrue(AgentPrefillTimePolicy.requiresReduction(
            promptTokens: 17_738,
            tokensPerSecond: 17_738 / attributed,
            contextLimit: 20_000
        ))
    }
}

final class MLXBufferCachePolicyTests: XCTestCase {
    func testThirtyTwoGigabyteMacSelectsTheTwoGigabyteCap() {
        XCTAssertEqual(
            MLXBufferCachePolicy.limitBytes(physicalMemory: 32 * 1_024 * 1_024 * 1_024),
            MLXBufferCachePolicy.maximumBytes
        )
    }

    func testEightGigabyteMacStaysAboveTheOldSixtyFourMegabyteCap() {
        let bytes = MLXBufferCachePolicy.limitBytes(
            physicalMemory: 8 * 1_024 * 1_024 * 1_024
        )
        XCTAssertEqual(bytes, 1_024 * 1_024 * 1_024)
        XCTAssertGreaterThan(bytes, 64 * 1_024 * 1_024)
    }

    func testMissingPhysicalMemoryUsesTheMinimum() {
        XCTAssertEqual(
            MLXBufferCachePolicy.limitBytes(physicalMemory: 0),
            MLXBufferCachePolicy.minimumBytes
        )
    }
}

final class RunReadCoverageTests: XCTestCase {
    private func read(
        _ path: String,
        start: Int? = nil,
        count: Int? = nil
    ) -> ToolCall {
        var arguments: [String: JSONValue] = ["path": .string(path)]
        if let start { arguments["start_line"] = .int(start) }
        if let count { arguments["line_count"] = .int(count) }
        return ToolCall(
            function: .init(name: "read_file", arguments: arguments)
        )
    }

    private func page(_ path: String, _ from: Int, _ to: Int) -> String {
        "[\(path) · lines \(from)-\(to)]\nbody"
    }

    func testTheOverlappingRereadsOfRun84AreRefused() async {
        let coverage = RunReadCoverage()
        let path = "Packages/GameCore/Sources/GameCore/MoveGeneration.swift"

        await coverage.record(result: page(path, 1, 160))

        // 45-104 and 105-164 straddle the 160-line page; the second reaches
        // past it and must still run.
        var covered = await coverage.isFullyCovered(read(path, start: 45, count: 60))
        XCTAssertTrue(covered)
        covered = await coverage.isFullyCovered(read(path, start: 105, count: 60))
        XCTAssertFalse(covered)

        await coverage.record(result: page(path, 105, 164))
        covered = await coverage.isFullyCovered(read(path, start: 1, count: 50))
        XCTAssertTrue(covered)
        covered = await coverage.isFullyCovered(read(path, start: 165, count: 33))
        XCTAssertFalse(covered)
    }

    func testCastlingRightsPatternIsRefusedAfterTheWholeFileIsRead() async {
        let coverage = RunReadCoverage()
        let path = "Packages/GameCore/Sources/GameCore/CastlingRights.swift"
        await coverage.record(result: page(path, 1, 95))

        var covered = await coverage.isFullyCovered(read(path, start: 38, count: 40))
        XCTAssertTrue(covered)
        covered = await coverage.isFullyCovered(read(path, start: 78, count: 18))
        XCTAssertTrue(covered)
    }

    func testAnUnreadFileIsNeverRefused() async {
        let coverage = RunReadCoverage()
        await coverage.record(result: page("A.swift", 1, 160))

        let covered = await coverage.isFullyCovered(read("B.swift"))
        XCTAssertFalse(covered)
    }

    /// The tool's own header is authoritative: asking for 160 lines of a
    /// 9-line file must not record 160 lines as covered.
    func testCoverageFollowsWhatTheToolReturnedNotWhatWasAsked() async {
        let coverage = RunReadCoverage()
        await coverage.record(result: page("GameCore.swift", 1, 9))

        var covered = await coverage.isFullyCovered(
            read("GameCore.swift", start: 1, count: 9)
        )
        XCTAssertTrue(covered)
        covered = await coverage.isFullyCovered(
            read("GameCore.swift", start: 1, count: 160)
        )
        XCTAssertFalse(covered)
    }

    func testEditingTheWorkspaceMakesEveryEarlierReadReadableAgain() async {
        let coverage = RunReadCoverage()
        await coverage.record(result: page("A.swift", 1, 160))
        var covered = await coverage.isFullyCovered(
            read("A.swift", start: 1, count: 10)
        )
        XCTAssertTrue(covered)

        await coverage.invalidateEverything()

        covered = await coverage.isFullyCovered(
            read("A.swift", start: 1, count: 10)
        )
        XCTAssertFalse(covered)
    }

    func testCoverageSurvivesUntilContentsActuallyChange() async {
        let coverage = RunReadCoverage()
        await coverage.record(result: page("A.swift", 1, 160))
        let stillCovered = await coverage.isFullyCovered(
            read("A.swift", start: 1, count: 10)
        )
        XCTAssertTrue(
            stillCovered,
            "a refused or byte-identical write must not drop coverage"
        )
    }

    func testOnlyReadFileIsTracked() {
        let write = ToolCall(
            function: .init(
                name: "write_file",
                arguments: ["path": .string("A.swift")]
            )
        )
        XCTAssertNil(RunReadCoverage.requestedRange(for: write))
    }
}

final class GGUFContextSizingPolicyTests: XCTestCase {
    private let gibibyte: UInt64 = 1_073_741_824

    func testAutomaticSizingUsesSafeGemma4HeadroomWithoutIncreasingMemoryCeiling() throws {
        let repeatingHeads = [8, 8, 8, 8, 8, 1]
        let layers = (0..<48).map { index in
            GGUFContextLayerShape(
                headCountKV: repeatingHeads[index % repeatingHeads.count],
                keyLength: 512,
                valueLength: 512
            )
        }

        let result = try GGUFContextSizingPolicy.select(
            shape: GGUFContextModelShape(
                trainingContextTokens: 262_144,
                modelBytes: 13 * gibibyte,
                layers: layers
            ),
            physicalMemoryBytes: 32 * gibibyte,
            requestedTokens: nil
        )

        XCTAssertEqual(result.selectedTokens, 12_288)
        XCTAssertTrue(result.wasAutomaticallyReduced)
        XCTAssertLessThanOrEqual(result.estimatedKVBytes, result.safeKVBytes)
    }

    func testAutomaticSizingKeepsLargeWindowForSmallKVShape() throws {
        let result = try GGUFContextSizingPolicy.select(
            shape: GGUFContextModelShape(
                trainingContextTokens: 131_072,
                modelBytes: 17 * gibibyte,
                layers: Array(
                    repeating: GGUFContextLayerShape(
                        headCountKV: 2,
                        keyLength: 128,
                        valueLength: 128
                    ),
                    count: 52
                )
            ),
            physicalMemoryBytes: 32 * gibibyte,
            requestedTokens: nil
        )

        XCTAssertEqual(result.selectedTokens, 131_072)
        XCTAssertFalse(result.wasAutomaticallyReduced)
        XCTAssertLessThanOrEqual(result.estimatedKVBytes, result.safeKVBytes)
    }

    func testExplicitContextOverSafeBudgetIsRejected() {
        let shape = GGUFContextModelShape(
            trainingContextTokens: 131_072,
            modelBytes: 20 * gibibyte,
            layers: Array(
                repeating: GGUFContextLayerShape(
                    headCountKV: 8,
                    keyLength: 512,
                    valueLength: 512
                ),
                count: 48
            )
        )

        XCTAssertThrowsError(try GGUFContextSizingPolicy.select(
            shape: shape,
            physicalMemoryBytes: 32 * gibibyte,
            requestedTokens: 32_768
        )) { error in
            guard case GGUFRuntimeError.contextMemoryBudgetExceeded(
                requestedTokens: 32_768,
                estimatedBytes: _,
                availableBytes: _
            ) = error else {
                return XCTFail("Expected an actionable GGUF memory-budget error")
            }
        }
    }

    func testExplicitSafeContextIsPreservedExactly() throws {
        let result = try GGUFContextSizingPolicy.select(
            shape: GGUFContextModelShape(
                trainingContextTokens: 32_768,
                modelBytes: 4 * gibibyte,
                layers: Array(
                    repeating: GGUFContextLayerShape(
                        headCountKV: 4,
                        keyLength: 128,
                        valueLength: 128
                    ),
                    count: 32
                )
            ),
            physicalMemoryBytes: 32 * gibibyte,
            requestedTokens: 12_000
        )

        XCTAssertEqual(result.selectedTokens, 12_000)
        XCTAssertFalse(result.wasAutomaticallyReduced)
        XCTAssertLessThanOrEqual(result.estimatedKVBytes, result.safeKVBytes)
    }
}

final class GGUFTextPrefixReusePolicyTests: XCTestCase {
    func testReuseIsOffUnlessEveryGatePasses() {
        let cached: [Int32] = [1, 2, 3, 4]
        let prompt: [Int32] = [1, 2, 3, 9]

        XCTAssertEqual(GGUFTextPrefixReusePolicy.plan(
            cachedEvaluatedTokens: cached,
            promptTokens: prompt,
            enabled: false,
            supported: true,
            sameEpoch: true
        ), .cold)
        XCTAssertEqual(GGUFTextPrefixReusePolicy.plan(
            cachedEvaluatedTokens: cached,
            promptTokens: prompt,
            enabled: true,
            supported: false,
            sameEpoch: true
        ), .cold)
        XCTAssertEqual(GGUFTextPrefixReusePolicy.plan(
            cachedEvaluatedTokens: cached,
            promptTokens: prompt,
            enabled: true,
            supported: true,
            sameEpoch: false
        ), .cold)
    }

    func testReuseKeepsOnlyExactCommonPrefix() {
        let plan = GGUFTextPrefixReusePolicy.plan(
            cachedEvaluatedTokens: [1, 2, 3, 4],
            promptTokens: [1, 2, 3, 9],
            enabled: true,
            supported: true,
            sameEpoch: true
        )

        XCTAssertEqual(plan.retainedTokenCount, 3)
        XCTAssertEqual(plan.decodeStartIndex, 3)
        XCTAssertTrue(plan.attemptsReuse)
    }

    func testContainedPromptRedecodesItsFinalTokenForFreshLogits() {
        let plan = GGUFTextPrefixReusePolicy.plan(
            cachedEvaluatedTokens: [1, 2, 3, 4, 5],
            promptTokens: [1, 2, 3],
            enabled: true,
            supported: true,
            sameEpoch: true
        )

        XCTAssertEqual(plan.retainedTokenCount, 2)
        XCTAssertEqual(plan.decodeStartIndex, 2)
    }

    func testDivergenceAtFirstTokenUsesColdPrefill() {
        XCTAssertEqual(GGUFTextPrefixReusePolicy.plan(
            cachedEvaluatedTokens: [1, 2, 3],
            promptTokens: [9, 2, 3],
            enabled: true,
            supported: true,
            sameEpoch: true
        ), .cold)
    }
}

final class Build100RPromptTests: XCTestCase {
    func testOrdinaryPromptUsesOnlyTheUniversalFinishRule() {
        let instruction = AgentSystemPromptPolicy.coreWorkflowInstruction
        XCTAssertTrue(instruction.contains("When the task is complete, answer directly in plain text without a tool call. Otherwise, make progress with tool calls."))
        XCTAssertTrue(instruction.contains("Do not stop at a stub or a plan"))
        XCTAssertTrue(instruction.contains("try another way"))
        XCTAssertTrue(instruction.contains("Never fabricate"))
        XCTAssertFalse(instruction.contains("Prefer patch"))
        XCTAssertFalse(instruction.contains("receipt"))
    }

    func testProjectPromptIsStableAndSmall() {
        let prompt = AgentSystemPromptPolicy.project(workspace: "/workspace",
            permission: WorkspaceAccessMode.fullAccessAndCommands.agentPermissionInstruction)
        XCTAssertEqual(prompt, AgentSystemPromptPolicy.project(workspace: "/workspace",
            permission: WorkspaceAccessMode.fullAccessAndCommands.agentPermissionInstruction))
        // The environment note (macOS version, zsh, BSD sed, SwiftPM's
        // product folder) and the line on several calls per response.
        XCTAssertLessThan(prompt.utf8.count, 1_300)
        XCTAssertTrue(prompt.contains("write_file creates or overwrites a file but refuses an existing one of 50 lines or more"))
        XCTAssertFalse(prompt.contains("Today's date"))
        XCTAssertEqual(AgentSystemPromptPolicy.additionalInstructions(""), "")
    }

    func testOverviewPolicyRecognizesThePhysicalRussianPrompt() {
        XCTAssertTrue(AgentOverviewPolicy.isOverviewRequest("Посмотри этот проект."))
        XCTAssertTrue(
            AgentOverviewPolicy.isOverviewRequest(
                "Посмотри что внутри папки проекта."
            )
        )
        XCTAssertTrue(
            AgentOverviewPolicy.isOverviewRequest(
                "Изучи папку проекта. Короткой дай мне ответ можно ли сейчас "
                    + "запустить игру для теста и проверки."
            )
        )
        XCTAssertFalse(
            AgentOverviewPolicy.isOverviewRequest("Посмотри этот проект и исправь ошибку")
        )
        XCTAssertFalse(
            AgentOverviewPolicy.isOverviewRequest(
                "Посмотри что внутри папки проекта и добавь README."
            )
        )
        // Studying code or hunting problems is not a README summary.
        for prompt in [
            "Изучи код проекта и скажи, есть ли дыры и уязвимости.",
            "Посмотри проект: где у него проблемы, которые надо срочно решать?",
            "Изучи проект и найди ошибки в нём.",
            "Inspect this project for security issues.",
            "Look at the project and audit it.",
        ] {
            XCTAssertFalse(AgentOverviewPolicy.isOverviewRequest(prompt), prompt)
        }
    }


    func testOverviewPolicyRequiresCompletedRootAndExhaustedOverviewRead() {
        let root = ToolCall(function: .init(name: "list_files", arguments: [:]))
        let roadmap = ToolCall(function: .init(
            name: "read_file",
            arguments: ["path": .string("ROADMAP.md"), "start_line": .int(1)]
        ))
        let laterPage = ToolCall(function: .init(
            name: "read_file",
            arguments: ["path": .string("ROADMAP.md"), "start_line": .int(161)]
        ))
        let completed = "[tool-result ref=test status=completed digest=abc]\n[End of file]"
        let partial = "[tool-result ref=test status=completed digest=abc]\n"
            + "… (more available; call read_file with start_line 161)"
        let failed = "[tool-result ref=test status=failed digest=abc]"

        XCTAssertTrue(
            AgentOverviewPolicy.isCompletedRootListing(call: root, result: completed)
        )
        XCTAssertTrue(
            AgentOverviewPolicy.isCompletedOverviewRead(call: roadmap, result: completed)
        )
        XCTAssertTrue(
            AgentOverviewPolicy.isCompletedOverviewRead(call: laterPage, result: completed)
        )
        XCTAssertFalse(
            AgentOverviewPolicy.isCompletedOverviewRead(call: roadmap, result: partial)
        )
        XCTAssertFalse(
            AgentOverviewPolicy.isCompletedOverviewRead(call: roadmap, result: failed)
        )
        XCTAssertEqual(AgentOverviewPolicy.nextStartLine(in: partial), 161)
        XCTAssertEqual(AgentOverviewPolicy.maximumReadCalls, 3)
        XCTAssertEqual(AgentOverviewPolicy.readLineCount, 100)
        XCTAssertEqual(AgentOverviewPolicy.finalizationMaxTokens, 2_048)
        XCTAssertEqual(AgentOverviewPolicy.maximumAnswerContinuations, 2)
        XCTAssertTrue(
            AgentOverviewPolicy.isUsableFinalResponse(
                visibleText: "Краткий итог",
                hasToolCalls: false,
                reachedLengthLimit: true,
                isOverviewFinalization: true
            )
        )
        XCTAssertFalse(
            AgentOverviewPolicy.isUsableFinalResponse(
                visibleText: "Краткий итог",
                hasToolCalls: false,
                reachedLengthLimit: true,
                isOverviewFinalization: false
            )
        )
        XCTAssertFalse(
            AgentOverviewPolicy.isUsableFinalResponse(
                visibleText: "",
                hasToolCalls: false,
                reachedLengthLimit: false,
                isOverviewFinalization: true
            )
        )
        XCTAssertFalse(
            AgentOverviewPolicy.isUsableFinalResponse(
                visibleText: "Краткий итог",
                hasToolCalls: true,
                reachedLengthLimit: false,
                isOverviewFinalization: true
            )
        )
        XCTAssertTrue(
            AgentOverviewPolicy.finalizationPrompt.contains("Do not call any more tools")
        )
        XCTAssertTrue(
            AgentOverviewPolicy.finalizationPrompt.contains("fenced plain-text tree")
        )
        XCTAssertTrue(
            AgentOverviewPolicy.finalizationPrompt.contains("compact Markdown table")
        )
        XCTAssertTrue(
            AgentOverviewPolicy.finalizationPrompt.contains("precise current-state")
        )
        XCTAssertTrue(
            AgentOverviewPolicy.councilFinalizationPrompt
                .contains("one terminal synthesis pass")
        )
        XCTAssertTrue(
            AgentOverviewPolicy.councilFinalizationPrompt
                .contains("tools are unavailable")
        )
        XCTAssertTrue(
            AgentOverviewPolicy.councilFinalizationPrompt
                .contains("Expert → Critic → Chair")
        )
    }
}

final class MLXAgentThinkingPresentationTests: XCTestCase {
    func testThinkingDisabledFinalizationDoesNotInjectAnOpeningMarker() {
        let presented = MLXAgentThinkingPresentationPolicy.presentedChunk(
            "Готовый ответ",
            messageIsEmpty: true,
            presentationThinkingEnabled: false,
            preOpensThinking: true
        )

        XCTAssertEqual(presented, "Готовый ответ")
        XCTAssertEqual(ThinkingParser.parse(presented).answer, "Готовый ответ")
    }

    func testThinkingDisabledFinalizationRepairsAModelEmittedDanglingMarker() {
        let repaired = MLXAgentThinkingPresentationPolicy.repairedContentAfterPass(
            "<think>Готовый ответ",
            presentationThinkingEnabled: false,
            contentWasEmptyAtPassStart: true
        )

        XCTAssertEqual(repaired, "Готовый ответ")
        XCTAssertTrue(ThinkingParser.parse(repaired).isThinkingFinished)
    }

    func testThinkingEnabledAgentPassStillGetsItsImplicitOpeningMarker() {
        let presented = MLXAgentThinkingPresentationPolicy.presentedChunk(
            "Проверяю проект",
            messageIsEmpty: true,
            presentationThinkingEnabled: true,
            preOpensThinking: true
        )

        XCTAssertEqual(presented, "<think>Проверяю проект")
        XCTAssertFalse(ThinkingParser.parse(presented).isThinkingFinished)
    }

    func testInterruptedThinkingPassIsNotRepairedOrRewritten() {
        let content = "<think>Незавершённое рассуждение"

        XCTAssertEqual(
            MLXAgentThinkingPresentationPolicy.repairedContentAfterPass(
                content,
                presentationThinkingEnabled: true,
                contentWasEmptyAtPassStart: true
            ),
            content
        )
        XCTAssertEqual(
            MLXAgentThinkingPresentationPolicy.repairedContentAfterPass(
                content,
                presentationThinkingEnabled: false,
                contentWasEmptyAtPassStart: false
            ),
            content
        )
    }
}

final class ResponseDurationPresentationPolicyTests: XCTestCase {
    func testActiveRunStartsAtZeroAndCountsTheWholeTurn() {
        let start = Date(timeIntervalSince1970: 1_000)

        XCTAssertEqual(
            ResponseDurationPresentationPolicy.activeRunCaption(
                startedAt: start,
                now: start
            ),
            "Worked for 0s"
        )
        XCTAssertEqual(
            ResponseDurationPresentationPolicy.activeRunCaption(
                startedAt: start,
                now: start.addingTimeInterval(265.9)
            ),
            "Worked for 4m 25s"
        )
    }

    func testFormatsCompletedRunDuration() {
        XCTAssertEqual(
            ResponseDurationPresentationPolicy.completedRunCaption(seconds: 256),
            "Worked for 4m 16s"
        )
        XCTAssertEqual(
            ResponseDurationPresentationPolicy.completedRunCaption(seconds: 6_183),
            "Worked for 1h 43m 3s"
        )
    }

    func testRunDurationFreezesAtTerminalState() {
        XCTAssertEqual(
            ResponseDurationPresentationPolicy.completedRunCaption(seconds: 265.9),
            "Worked for 4m 26s"
        )

        XCTAssertNil(
            ResponseDurationPresentationPolicy.completedRunCaption(seconds: nil)
        )
        XCTAssertNil(ResponseDurationPresentationPolicy.completedRunCaption(seconds: 0))
        XCTAssertNil(
            ResponseDurationPresentationPolicy.completedRunCaption(seconds: .infinity)
        )
    }

    func testTimelineHostsDurationOnUserTurnBeforeAgentTrace() {
        let user = StoredMessage(role: "user", content: "Inspect")
        let assistant = StoredMessage(role: "assistant", content: "Done")
        assistant.totalDurationSeconds = 265.9
        let tool = StoredMessage(role: "tool", content: "ROADMAP.md")
        tool.toolName = "read_file"

        let items = ConversationTimeline.items(from: [user, assistant, tool])

        XCTAssertTrue(items.first?.message === user)
        XCTAssertTrue(items.first?.runDurationMessage === assistant)
        XCTAssertTrue(items.dropFirst().allSatisfy {
            $0.runDurationMessage == nil
        })
        XCTAssertEqual(items[1].assistantPresentation, .answerOnly)
        XCTAssertTrue(items[1].message === assistant)
        XCTAssertTrue(items[2].message.isTool)
    }
}

final class Build110AgentUXTests: XCTestCase {
    func testThinkingDetailsStartCollapsedWithLiveAndFinishedLabels() {
        XCTAssertFalse(
            AgentUXPresentationPolicy.initiallyExpanded(.reasoning)
        )
        XCTAssertEqual(
            AgentUXPresentationPolicy.thinkingPhase(
                isFinished: false,
                isLive: true,
                runStatus: .running,
                content: "<think>Inspecting"
            ).label,
            "Working…"
        )
        XCTAssertEqual(
            AgentUXPresentationPolicy.thinkingPhase(
                isFinished: true,
                isLive: false,
                runStatus: .completed,
                content: "<think>Done</think>"
            ).label,
            "Reasoned"
        )
    }

    func testToolResultDetailsStartCollapsed() {
        XCTAssertFalse(
            AgentUXPresentationPolicy.initiallyExpanded(.toolResult)
        )
    }

    func testGenerationDurationUsesHumanUnitsAfterOneMinute() {
        XCTAssertEqual(
            ResponseDurationPresentationPolicy.generationDuration(seconds: 12.4),
            "12.4s"
        )
        XCTAssertEqual(
            ResponseDurationPresentationPolicy.generationDuration(seconds: 795.6),
            "13m 16s"
        )
        XCTAssertEqual(
            ResponseDurationPresentationPolicy.generationDuration(seconds: 3_723),
            "1h 2m 3s"
        )
        XCTAssertEqual(
            ResponseDurationPresentationPolicy.completionMetricsCaption(
                tokensPerSecond: 7.2
            ),
            "7.2 tok/s"
        )
    }

    func testAgentPrefillShowsWorkingUntilAssistantHasVisibleContent() {
        XCTAssertTrue(
            AgentUXPresentationPolicy.showsWorkingPlaceholder(
                isAgentRunActive: true,
                assistantContent: nil
            )
        )
        XCTAssertTrue(
            AgentUXPresentationPolicy.showsWorkingPlaceholder(
                isAgentRunActive: true,
                assistantContent: "<think>"
            )
        )
        XCTAssertFalse(
            AgentUXPresentationPolicy.showsWorkingPlaceholder(
                isAgentRunActive: true,
                assistantContent: "<think>Inspecting the project"
            )
        )
        XCTAssertFalse(
            AgentUXPresentationPolicy.showsWorkingPlaceholder(
                isAgentRunActive: false,
                assistantContent: nil
            )
        )
    }

    func testReadToolSummaryStaysCompactAndSemantic() {
        let presentation = ToolActivityPresentation.make(
            toolName: "read_file",
            summary: "ROADMAP.md · lines 1-160",
            result: String(repeating: "raw tool result ", count: 1_000)
        )

        XCTAssertEqual(presentation.action, "Read")
        XCTAssertEqual(presentation.target, "ROADMAP.md")
        XCTAssertEqual(presentation.result, "lines 1-160")
    }
}

final class MarkdownTableParsingPolicyTests: XCTestCase {
    private func table(_ source: String) -> MarkdownTableBlock? {
        for case .table(let table) in MarkdownTableParsingPolicy.blocks(in: source) { return table }
        return nil
    }

    func testExtractsBoundedGFMTableBetweenTextBlocks() {
        let blocks = MarkdownTableParsingPolicy.blocks(in: """
            Before

            | Stage | Scope |
            |:---|---:|
            | 0 | Infrastructure |
            | 1–2 | Model and moves |

            After
            """)

        XCTAssertEqual(blocks.count, 3)
        XCTAssertEqual(blocks[0], .text("Before"))
        XCTAssertEqual(
            blocks[1],
            .table(.init(
                headers: ["Stage", "Scope"],
                rows: [
                    ["0", "Infrastructure"],
                    ["1–2", "Model and moves"],
                ],
                alignments: [.leading, .trailing]
            ))
        )
        XCTAssertEqual(blocks[2], .text("After"))
    }

    func testOrdinaryPipeTextDoesNotBecomeATable() {
        for source in ["A | B without a separator row", "Use `a | b` here\n---", "A | B\n---\nC | D", "x\n|---|---|"] {
            XCTAssertEqual(MarkdownTableParsingPolicy.blocks(in: source), [.text(source)], source)
        }
    }

    func testAlignmentMarkersAreKept() {
        XCTAssertEqual(table("| L | C | R | D |\n|:---|:---:|---:|-|\n| a | b | c | d |")?.alignments,
                       [.leading, .center, .trailing, .leading])
    }

    func testEscapedPipesAndPipesInCodeSpansStayInTheirCell() {
        let parsed = table("""
            | Expression | Meaning |
            |---|---|
            | `a | b` | either |
            | x \\| y | literal |
            | `c \\| d` | escaped in code |
            | ``e | `f` | g`` | double ticks |
            | `open | not code |
            """)
        XCTAssertEqual(parsed?.rows, [
            ["`a | b`", "either"],
            ["x \\| y", "literal"],
            ["`c | d`", "escaped in code"],
            ["``e | `f` | g``", "double ticks"],
            ["`open", "not code"],
        ])
    }

    func testOuterPipesAreOptionalAndRowsAreEvened() {
        XCTAssertEqual(table("Name | Value\n--- | ---\nAlpha | 1\nBeta | 2"),
                       .init(headers: ["Name", "Value"], rows: [["Alpha", "1"], ["Beta", "2"]]))
        XCTAssertEqual(table("| A | B | C |\n|---|---|---|\n| 1 |\n| 1 | 2 | 3 | 4 |\n| only one cell |\n| x | y | z |")?.rows, [
            ["1", "", ""], ["1", "2", "3"], ["only one cell", "", ""], ["x", "y", "z"],
        ])
        XCTAssertEqual(table("| One |\n|---|\n| 1 |"), .init(headers: ["One"], rows: [["1"]]))
    }

    func testTablesInQuotesListsAndWithManyColumnsAreTables() {
        XCTAssertEqual(table("> | A | B |\n> |---|---|\n> | 1 | 2 |"), .init(headers: ["A", "B"], rows: [["1", "2"]]))
        XCTAssertEqual(table("1. Item\n   | A | B |\n   |---|---|\n   | 1 | 2 |")?.rows, [["1", "2"]])
        let headers = (1...12).map { "H\($0)" }
        let source = ([headers, headers.map { _ in "---" }, headers.map { $0.lowercased() }])
            .map { "| " + $0.joined(separator: " | ") + " |" }.joined(separator: "\n")
        XCTAssertEqual(table(source)?.headers, headers)
        let tooMany = (0...MarkdownTableParsingPolicy.maximumColumns).map(String.init)
        let wide = [tooMany, tooMany.map { _ in "-" }].map { $0.joined(separator: "|") }.joined(separator: "\n")
        XCTAssertEqual(MarkdownTableParsingPolicy.blocks(in: wide), [.text(wide)])
    }

    func testParagraphsDirectlyAroundATableAndTwoTablesStaySeparate() {
        XCTAssertEqual(MarkdownTableParsingPolicy.blocks(in: "Intro:\n| A | B |\n|---|---|\n| 1 | 2 |\nAfter it.\n\n| C |\n|---|\n| 3 |"), [
            .text("Intro:"),
            .table(.init(headers: ["A", "B"], rows: [["1", "2"]])),
            .text("After it."),
            .table(.init(headers: ["C"], rows: [["3"]])),
        ])
    }

    func testALongTableContinuesUnderItsHeaderInsteadOfTurningIntoText() {
        let rows = (1...(MarkdownTableParsingPolicy.maximumRows + 5)).map { "| \($0) | row |" }
        let blocks = MarkdownTableParsingPolicy.blocks(in: (["| N | Name |", "|---|---|"] + rows).joined(separator: "\n"))
        guard blocks.count == 2, case .table(let first) = blocks[0], case .table(let second) = blocks[1] else {
            return XCTFail("\(blocks)")
        }
        XCTAssertEqual(first.rows.count, MarkdownTableParsingPolicy.maximumRows)
        XCTAssertEqual(second.headers, ["N", "Name"])
        XCTAssertEqual(second.rows.last, ["\(MarkdownTableParsingPolicy.maximumRows + 5)", "row"])
    }

    /// Every state of a table being written: the header is a table at once,
    /// and no half-written row is ever left as text under it.
    func testATableBeingWrittenIsATableFromItsFirstLine() {
        let intro = MarkdownTableParsingPolicy.Block.text("Here:")
        XCTAssertEqual(MarkdownTableParsingPolicy.blocks(in: "Here:\n\n| Name | Val"),
                       [intro, .table(.init(headers: ["Name", "Val"], rows: []))])
        for partial in ["|", "|--", "|---|-", "| :---: | --"] {
            XCTAssertEqual(MarkdownTableParsingPolicy.blocks(in: "Here:\n\n| Name | Value |\n" + partial).last.flatMap {
                if case .table(let table) = $0 { table.headers } else { nil }
            }, ["Name", "Value"], partial)
        }
        XCTAssertEqual(table("| Name | Value |\n| :---: | --")?.alignments, [.center, .leading])
        let rows = ["|", "| On", "| One | 1", "| One | 1 |"]
        let expected: [[[String]]] = [[], [["On", ""]], [["One", "1"]], [["One", "1"]]]
        for (row, cells) in zip(rows, expected) {
            let blocks = MarkdownTableParsingPolicy.blocks(in: "Here:\n\n| Name | Value |\n|---|---|\n" + row)
            XCTAssertEqual(blocks, [intro, .table(.init(headers: ["Name", "Value"], rows: cells))], row)
        }
        XCTAssertEqual(MarkdownTableParsingPolicy.blocks(in: "A sentence | with a pipe"), [.text("A sentence | with a pipe")])
    }

    func testShortColumnsKeepOneLineAndLongColumnsShareTheRest() {
        let minimum: [CGFloat] = [60, 80, 90]
        let natural: [CGFloat] = [70, 200, 600]
        XCTAssertEqual(MarkdownTableLayoutPolicy.columnWidths(minimum: minimum, natural: natural, available: 1_000), natural)
        XCTAssertEqual(MarkdownTableLayoutPolicy.columnWidths(minimum: minimum, natural: natural, available: 870), natural)
        let shared = MarkdownTableLayoutPolicy.columnWidths(minimum: minimum, natural: natural, available: 500)
        XCTAssertLessThanOrEqual(shared.reduce(0, +), 500)
        XCTAssertGreaterThanOrEqual(shared.reduce(0, +), 497)
        XCTAssertEqual(shared[0], 70)
        XCTAssertEqual(shared[1], 200)
        XCTAssertEqual(shared[2], 230)
        let narrowest = [60, MarkdownTableLayoutPolicy.narrowestWrappingColumnWidth, MarkdownTableLayoutPolicy.narrowestWrappingColumnWidth]
        XCTAssertEqual(MarkdownTableLayoutPolicy.columnWidths(minimum: minimum, natural: natural, available: 200), narrowest)
        XCTAssertEqual(MarkdownTableLayoutPolicy.columnWidths(minimum: minimum, natural: natural, available: nil), narrowest)
        XCTAssertEqual(MarkdownTableLayoutPolicy.columnWidths(minimum: [50, 60], natural: [80, 90], available: 120), [60, 60])
        XCTAssertEqual(MarkdownTableLayoutPolicy.columnWidths(minimum: [60, 80], natural: [30, 200], available: 150), [30, 120])
        XCTAssertEqual(MarkdownTableLayoutPolicy.scrollingColumnWidths(minimum: [60, 80, 90], natural: [70, 200, 900]),
                       [70, 200, MarkdownTableLayoutPolicy.scrollingColumnWidth])
    }

    func testTheNarrowestCellKeepsWordsWholeButBreaksAddressesAndChinese() {
        let word = MarkdownTableLayoutPolicy.minimumCellWidth("Тестировщик")
        XCTAssertGreaterThan(word, MarkdownTableLayoutPolicy.minimumCellWidth("Роль"))
        XCTAssertLessThan(word, MarkdownTableLayoutPolicy.maximumUnbreakableWidth)
        XCTAssertEqual(MarkdownTableLayoutPolicy.minimumCellWidth("a"), MarkdownTableLayoutPolicy.minimumColumnWidth)
        XCTAssertEqual(MarkdownTableLayoutPolicy.minimumCellWidth("https://example.com/" + String(repeating: "path/", count: 30)),
                       MarkdownTableLayoutPolicy.maximumUnbreakableWidth)
        XCTAssertLessThan(MarkdownTableLayoutPolicy.minimumCellWidth("最后一行必须完整显示无论窗口多宽或多窄"), 70)
        XCTAssertEqual(MarkdownTableLayoutPolicy.minimumCellWidth(""), 0)
    }
}

final class MarkdownProseParsingPolicyTests: XCTestCase {
    func testHeadingsAndParagraphsAreCompactVisualBlocks() {
        XCTAssertEqual(
            MarkdownProseParsingPolicy.blocks(in: """

                # Project overview


                First paragraph.
                Still the same paragraph.

                ## Purpose

                Final paragraph.

                """),
            [
                .heading(level: 1, text: "Project overview"),
                .paragraph("First paragraph.\nStill the same paragraph."),
                .heading(level: 2, text: "Purpose"),
                .paragraph("Final paragraph."),
            ]
        )
    }

    func testHashWithoutHeadingWhitespaceRemainsParagraphText() {
        XCTAssertEqual(
            MarkdownProseParsingPolicy.blocks(in: "C# and #tag"),
            [.paragraph("C# and #tag")]
        )
    }
}

final class Build100RListFilesTests: XCTestCase {
    private func makeRoot() throws -> URL {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("Build100R-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        return root
    }

    private func makeToolbox(root: URL) -> AgentToolbox {
        AgentToolbox(
            root: root,
            requestApproval: { _, _ in true },
            onEvent: { _, _, _, _ in }
        )
    }

    func testTinyRootListingIsCompactAndHasNoPaginationHint() async throws {
        let root = try makeRoot()
        try FileManager.default.createDirectory(
            at: root.appendingPathComponent("Chess", isDirectory: true),
            withIntermediateDirectories: true
        )
        try Data("roadmap".utf8).write(to: root.appendingPathComponent("ROADMAP.md"))
        try Data("image".utf8).write(to: root.appendingPathComponent("board.png"))
        defer { try? FileManager.default.removeItem(at: root) }

        let toolbox = makeToolbox(root: root)
        let listing = try await toolbox.dispatch(name: "list_files", arguments: [:])

        XCTAssertTrue(listing.contains("Chess/"))
        XCTAssertTrue(listing.contains("ROADMAP.md"))
        XCTAssertTrue(listing.contains("board.png"))
        XCTAssertFalse(listing.contains("D Chess"))
        XCTAssertFalse(listing.localizedCaseInsensitiveContains("offset"))
    }

    func testNestedDirectoryDepthDoesNotEmitHardScanMarker() async throws {
        let root = try makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(
            at: root.appendingPathComponent("Chess/Support", isDirectory: true),
            withIntermediateDirectories: true
        )
        try Data("build".utf8).write(
            to: root.appendingPathComponent("Chess/Support/BuildInfo.swift")
        )
        try Data("roadmap".utf8).write(to: root.appendingPathComponent("ROADMAP.md"))
        try Data("image".utf8).write(to: root.appendingPathComponent("board.png"))

        let listing = try await makeToolbox(root: root).dispatch(
            name: "list_files",
            arguments: [:]
        )

        XCTAssertTrue(listing.contains("Chess/"))
        XCTAssertTrue(listing.contains("Chess/Support/"))
        XCTAssertTrue(listing.contains("ROADMAP.md"))
        XCTAssertTrue(listing.contains("board.png"))
        XCTAssertFalse(listing.contains("hard scan limit"))
        XCTAssertFalse(listing.contains("Chess/Support/BuildInfo.swift"))
    }

    func testRealPageTruncationKeepsOffsetMarker() async throws {
        let root = try makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        for name in ["a.txt", "b.txt", "c.txt"] {
            try Data(name.utf8).write(to: root.appendingPathComponent(name))
        }

        let listing = try await makeToolbox(root: root).dispatch(
            name: "list_files",
            arguments: ["limit": .int(2)]
        )

        XCTAssertTrue(listing.contains("list truncated"))
        XCTAssertTrue(listing.contains("offset 2"))
        XCTAssertFalse(listing.contains("hard scan limit"))
    }

    func testRealEntryLimitKeepsHardScanMarker() async throws {
        let root = try makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        for index in 0...AgentToolbox.maxListEntries {
            XCTAssertTrue(
                FileManager.default.createFile(
                    atPath: root.appendingPathComponent(String(index)).path,
                    contents: Data()
                )
            )
        }

        let listing = try await makeToolbox(root: root).dispatch(
            name: "list_files",
            arguments: ["limit": .int(AgentToolbox.maxListPageEntries)]
        )

        XCTAssertTrue(listing.contains("list truncated"))
        XCTAssertTrue(listing.contains("offset"))

        let finalPage = try await makeToolbox(root: root).dispatch(
            name: "list_files",
            arguments: [
                "offset": .int(AgentToolbox.maxListEntries - 1),
                "limit": .int(AgentToolbox.maxListPageEntries),
            ]
        )
        XCTAssertTrue(finalPage.contains("hard scan limit"))
    }
}

final class Build111IdentityGeometryTests: XCTestCase {
    func testIdentityControlMetricsStayOnOneGrid() {
        XCTAssertEqual(LLMiniUI.toolbarHeight, 46)
        XCTAssertEqual(LLMiniUI.fieldHeight, 30)
        XCTAssertEqual(LLMiniModeControlMetrics.height, LLMiniUI.fieldHeight)
        XCTAssertEqual(LLMiniUI.compactButtonHeight, 26)
        XCTAssertEqual(LLMiniUI.agentRowHeight, 24)
        XCTAssertEqual(LLMiniUI.detailMaximumHeight, 240)
    }

    func testIdentityRadiiDoNotReintroduceChatBubbleGeometry() {
        XCTAssertEqual(LLMiniUI.Radius.xs, 4)
        XCTAssertEqual(LLMiniUI.Radius.sm, 6)
        XCTAssertEqual(LLMiniUI.Radius.md, 10)
        XCTAssertEqual(LLMiniUI.Radius.lg, 14)
        XCTAssertEqual(LLMiniUI.cardRadius, LLMiniUI.Radius.md)
        XCTAssertEqual(LLMiniUI.compactRadius, LLMiniUI.Radius.sm)
    }

    func testWideAndCompactSidebarWidthsMatchApprovedWorkspaceLayout() {
        XCTAssertEqual(LLMiniUI.sidebarWidth, 232)
        XCTAssertEqual(LLMiniUI.compactSidebarWidth, 236)
        XCTAssertEqual(LLMiniUI.compactBreakpoint, 1_040)
        XCTAssertEqual(LLMiniUI.inspectorMinimumWidth, 260)
        XCTAssertEqual(LLMiniUI.inspectorIdealWidth, 300)
    }

    func testPrefixPreservingRenderNeverRewritesAnEarlierMessage() {
        // A KV cache can only be reused while the start of the token sequence
        // stays byte-identical. Render a transcript, append the next
        // observation, render again, and every message that existed before must
        // come back unchanged.
        func observation(_ text: String) -> Chat.Message { .tool(text, id: UUID().uuidString) }
        var transcript: [Chat.Message] = [
            .user("Посмотри что в папке проекта."),
            .assistant("", toolCalls: []),
            observation(String(repeating: "A", count: 3_000)),
            .assistant("", toolCalls: []),
            observation(String(repeating: "B", count: 3_000)),
        ]
        func render(_ messages: [Chat.Message]) -> [String] {
            MLXFullHistoryTranscriptPolicy.modelMessages(
                from: messages,
                aggregateToolResultBytes: MLXFullHistoryTranscriptPolicy
                    .standardAggregateToolResultBytes,
                singleToolResultBytes: MLXFullHistoryTranscriptPolicy
                    .standardSingleToolResultBytes,
                preservingPrefix: true
            ).map(\.content)
        }

        var previous = render(transcript)
        for round in 0..<6 {
            transcript.append(.assistant("", toolCalls: []))
            transcript.append(observation(String(repeating: "C\(round)", count: 2_000)))
            let current = render(transcript)
            XCTAssertEqual(
                Array(current.prefix(previous.count)),
                previous,
                "Round \(round) rewrote an earlier message; the shared prefix is gone."
            )
            previous = current
        }
    }

    func testPrefixPreservingRenderKeepsEveryObservationVerbatim() {
        let repeated = String(repeating: "R", count: 500)
        let rendered = MLXFullHistoryTranscriptPolicy.modelMessages(
            from: [
                .tool(repeated, id: "1"),
                .tool("unique", id: "2"),
                .tool(repeated, id: "3"),
            ],
            aggregateToolResultBytes: MLXFullHistoryTranscriptPolicy
                .standardAggregateToolResultBytes,
            singleToolResultBytes: MLXFullHistoryTranscriptPolicy
                .standardSingleToolResultBytes,
            preservingPrefix: true
        ).map(\.content)
        // Distinct observations stay exact until measured compaction is needed;
        // a byte-identical later observation keeps main's deterministic
        // duplicate marker, which is stable across passes.
        XCTAssertEqual(rendered[0], repeated)
        XCTAssertEqual(rendered[1], "unique")
        XCTAssertEqual(rendered[2], repeated)
    }
}
