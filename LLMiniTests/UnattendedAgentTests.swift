import Darwin
import Foundation
import AppKit
import SwiftUI
import MLXLMCommon
import XCTest

@testable import LLMini

final class UnattendedAccessModeTests: XCTestCase {
    /// Project commands can run unattended while external access needs approval.
    func testFullAccessAndCommandsSilencesProjectWorkButNotTheWayOut() {
        let mode = WorkspaceAccessMode.fullAccessAndCommands
        for request in [
            WorkspaceAccessPolicy.Request.read,
            .readOnlyShell,
            .fileWrite,
            .projectMemoryWrite,
            .processExecution,
            .gitMutation,
        ] {
            XCTAssertTrue(
                WorkspaceAccessPolicy.runsWithoutAsking(request, mode: mode),
                "\(request) should not stop an unattended run"
            )
        }
        // Computer Use and MCP still ask. Process execution does not: this
        // mode is unattended host-level execution, not folder confinement.
        XCTAssertFalse(
            WorkspaceAccessPolicy.runsWithoutAsking(.computerUse, mode: mode)
        )
        XCTAssertFalse(
            WorkspaceAccessPolicy.runsWithoutAsking(.mcpExecution, mode: mode)
        )
    }

    func testTheExistingModesAreUnchanged() {
        XCTAssertFalse(
            WorkspaceAccessPolicy.runsWithoutAsking(
                .processExecution,
                mode: .fullAccessInFolder
            )
        )
        XCTAssertFalse(
            WorkspaceAccessPolicy.runsWithoutAsking(
                .fileWrite,
                mode: .trustReads
            )
        )
        for request in [
            WorkspaceAccessPolicy.Request.read,
            .fileWrite,
            .processExecution,
            .gitMutation,
            .computerUse,
            .mcpExecution,
        ] {
            XCTAssertFalse(
                WorkspaceAccessPolicy.runsWithoutAsking(
                    request,
                    mode: .askEveryTime
                )
            )
        }
    }

    func testEveryModeIsSelectableAndDescribed() {
        for mode in WorkspaceAccessMode.allCases {
            XCTAssertFalse(mode.title.isEmpty)
            XCTAssertFalse(mode.shortTitle.isEmpty)
            XCTAssertFalse(mode.detail.isEmpty)
        }
        XCTAssertTrue(
            WorkspaceAccessMode.allCases.contains(.fullAccessAndCommands)
        )
    }
}

final class AgentToolCallRepairTests: XCTestCase {
    private func call(
        _ name: String,
        _ arguments: [String: JSONValue]
    ) -> ToolCall {
        ToolCall(
            function: .init(name: name, arguments: arguments),
            id: "test"
        )
    }

    func testACorrectCallIsUntouched() {
        let original = call("read_file", ["path": .string("A.swift")])
        let repair = AgentToolCallRepairPolicy.repaired(original)
        XCTAssertNil(repair.note)
        XCTAssertEqual(repair.call.function.name, "read_file")
    }

    /// Tool names and argument keys from another harness map without a retry.
    func testExternalReadIsMappedWithItsArgumentNames() {
        let repair = AgentToolCallRepairPolicy.repaired(
            call("read_file_lines", [
                "path": .string("A.swift"),
                "start_line": .int(4),
                "lines_to_read": .int(20),
            ])
        )
        XCTAssertEqual(repair.call.function.name, "read_file")
        XCTAssertEqual(repair.call.function.arguments["line_count"], .int(20))
        XCTAssertNil(repair.call.function.arguments["lines_to_read"])
        XCTAssertNotNil(repair.note)
    }

    func testAnExclusiveEndLineBecomesInclusive() {
        let repair = AgentToolCallRepairPolicy.repaired(
            call("replaceFileLines", [
                "relativePath": .string("A.swift"),
                "start_line_inclusive": .int(94),
                "end_line_exclusive": .int(96),
                "new_content": .string("x"),
                "expected_first_line": .string("a"),
                "expected_last_line": .string("b"),
            ])
        )
        XCTAssertEqual(repair.call.function.name, "replace_file_lines")
        XCTAssertEqual(repair.call.function.arguments["path"], .string("A.swift"))
        XCTAssertEqual(repair.call.function.arguments["start_line"], .int(94))
        XCTAssertEqual(repair.call.function.arguments["end_line"], .int(95))
        XCTAssertEqual(repair.call.function.arguments["new_text"], .string("x"))
    }

    func testMultilineFirstAnchorBecomesExactEndpointAnchors() {
        let repair = AgentToolCallRepairPolicy.repaired(
            call("replace_file_lines", [
                "path": .string("Tests.swift"),
                "start_line": .int(33),
                "end_line": .int(40),
                "expected_first_line": .string("@Test(\"old\")\nfunc old() {\n}"),
                "new_text": .string("@Test(\"new\")\nfunc new() {\n}"),
            ])
        )

        XCTAssertEqual(
            repair.call.function.arguments["expected_first_line"],
            .string("@Test(\"old\")")
        )
        XCTAssertEqual(
            repair.call.function.arguments["expected_last_line"],
            .string("}")
        )
        XCTAssertEqual(
            repair.call.function.arguments["new_text"],
            .string("@Test(\"new\")\nfunc new() {\n}")
        )
        XCTAssertTrue(repair.note?.contains("multi-line") == true)
    }

    func testExplicitLastAnchorWinsDuringMultilineFirstAnchorRepair() {
        let repair = AgentToolCallRepairPolicy.repaired(
            call("replace_file_lines", [
                "path": .string("Tests.swift"),
                "start_line": .int(33),
                "end_line": .int(40),
                "expected_first_line": .string("first\nmiddle\nmodel-last"),
                "expected_last_line": .string("explicit-last"),
                "new_text": .string("replacement"),
            ])
        )

        XCTAssertEqual(
            repair.call.function.arguments["expected_first_line"],
            .string("first")
        )
        XCTAssertEqual(
            repair.call.function.arguments["expected_last_line"],
            .string("explicit-last")
        )
    }

    func testStrReplaceIsMappedOntoEditFile() {
        let repair = AgentToolCallRepairPolicy.repaired(
            call("str_replace", [
                "file_path": .string("A.swift"),
                "old_str": .string("a"),
                "new_str": .string("b"),
            ])
        )
        XCTAssertEqual(repair.call.function.name, "edit_file")
        XCTAssertEqual(repair.call.function.arguments["path"], .string("A.swift"))
        XCTAssertEqual(repair.call.function.arguments["old_string"], .string("a"))
        XCTAssertEqual(repair.call.function.arguments["new_string"], .string("b"))
    }

    /// A repair may rename and re-key. It must never touch a payload, a path or
    /// a range, because that could retarget the operation.
    func testARepairNeverRewritesAValue() {
        let repair = AgentToolCallRepairPolicy.repaired(
            call("replace_file", [
                "relativePath": .string("Sources/Deep/A.swift"),
                "new_content": .string("exact payload"),
            ])
        )
        XCTAssertEqual(repair.call.function.name, "write_file")
        XCTAssertEqual(
            repair.call.function.arguments["path"],
            .string("Sources/Deep/A.swift")
        )
        XCTAssertEqual(
            repair.call.function.arguments["content"],
            .string("exact payload")
        )
    }

    func testACorrectlyNamedArgumentWinsOverAnAlias() {
        let repair = AgentToolCallRepairPolicy.repaired(
            call("read_file", [
                "path": .string("Right.swift"),
                "file_path": .string("Wrong.swift"),
            ])
        )
        XCTAssertEqual(
            repair.call.function.arguments["path"],
            .string("Right.swift")
        )
        XCTAssertNil(repair.call.function.arguments["file_path"])
    }

    /// A shell-string tool has no lossless mapping onto an argv allowlist. Since
    /// build 207 the terminal takes a whole command line, so it maps there and
    /// only there.
    func testShellStringToolsMapOnlyOntoTheTerminal() {
        for name in ["shell_command", "bash", "run_terminal_cmd"] {
            let repair = AgentToolCallRepairPolicy.repaired(
                call(name, ["command": .string("npm test")])
            )
            XCTAssertEqual(repair.call.function.name, TerminalToolbox.toolName)
            XCTAssertNotEqual(repair.call.function.name, SafeShellToolbox.toolName)
            XCTAssertEqual(repair.call.function.arguments["command"], .string("npm test"))
        }
    }

    func testUnknownToolNamesTheNearestRealOneAndWhatExists() {
        let observation = AgentToolCallRepairPolicy.unknownToolObservation(
            name: "read_file_range",
            availableToolNames: ["read_file", "list_files", "write_file"]
        )
        XCTAssertTrue(observation.contains("read_file"))
        XCTAssertTrue(observation.contains("Available tools:"))
        XCTAssertTrue(observation.contains("list_files"))
        XCTAssertFalse(observation.contains("Unknown tool:"))
    }

    func testNearestNameUsesTokenOverlap() {
        XCTAssertEqual(
            AgentToolCallRepairPolicy.nearestName(
                to: "searchFiles",
                in: ["read_file", "search_code", "list_files"]
            ),
            "list_files"
        )
        XCTAssertNil(
            AgentToolCallRepairPolicy.nearestName(
                to: "zzz",
                in: ["read_file"]
            )
        )
    }
}

final class ReasoningRunawayGuardTests: XCTestCase {
    func testBufferedProtocolUsesEnginePrefillInsteadOfFinalAnswerArrival() {
        // Bonsai's validated final answer arrived only after decoding. Counting
        // that first visible chunk as prefill double-counted its decode time.
        let actualPrefill = AgentPassDiagnostic.completedPrefillSeconds(
            observed: 111.6, reported: 84.9, buffersProtocolOutput: true)
        XCTAssertEqual(actualPrefill, 84.9)
        XCTAssertEqual(AgentPassDiagnostic.completedPrefillSeconds(
            observed: 111.6, reported: 84.9, buffersProtocolOutput: false), 111.6)
        for invalid in [Double.nan, .infinity, -1] {
            XCTAssertEqual(AgentPassDiagnostic.completedPrefillSeconds(
                observed: 111.6, reported: invalid, buffersProtocolOutput: true), 111.6)
        }
        XCTAssertEqual(AgentPassDiagnostic.completedPrefillSeconds(
            observed: nil, reported: 0, buffersProtocolOutput: true), 0)
        XCTAssertNil(AgentPassDiagnostic.completedPrefillSeconds(
            observed: nil, reported: .nan, buffersProtocolOutput: true))
        let line = AgentPassDiagnostic.summary(promptTokens: 3590,
            prefillSeconds: actualPrefill, generatedTokens: 182,
            tokensPerSecond: 6.8, toolCalls: 0)
        XCTAssertTrue(line.contains("prefill 84.9s"))
        XCTAssertTrue(line.contains("decode 26.8s"))
        XCTAssertFalse(line.contains("prefill 111.6s"))
    }

    func testInterruptedPassDoesNotReportZeroGeneratedTokens() {
        let line = AgentPassDiagnostic.summary(promptTokens: 5_210, prefillSeconds: 49.7,
            generatedTokens: nil, tokensPerSecond: nil, toolCalls: 0, receivedChunks: 3_500)
        XCTAssertTrue(line.contains("generated tokens unavailable"))
        XCTAssertTrue(line.contains("received 3500 stream chunks"))
        XCTAssertFalse(line.contains("generated 0"))
        let metrics = QwenPassMetrics(sessionID: UUID(), logicalPromptTokens: 5_210,
            newlyEvaluatedTokens: 5_210, reusedPrefixTokens: 0, invalidationReason: nil,
            generatedTokens: nil, prefillSeconds: 49.7, decodeSeconds: 300, toolCallCount: 0)
        XCTAssertTrue(metrics.line.contains("generated unavailable"))
        XCTAssertFalse(metrics.line.contains("generated 0"))
    }

    func testFastModelTimeFloorDoesNotCountStreamChunks() {
        // `generatedUnits` counts stream chunks, and a chunk is not guaranteed
        // to be one token, so a token budget built on it would be a fiction.
        XCTAssertEqual(
            AgentGenerationWatchdogPolicy.maximumGeneratingSecondsWithoutToolCall,
            300
        )
        XCTAssertLessThan(
            AgentGenerationWatchdogPolicy.maximumGeneratingSecondsWithoutToolCall,
            AgentGenerationWatchdogPolicy.maximumSilentPassSeconds
        )
    }

    func testAProseAnswerRequestGetsALongerBoundThanWorkThatMustChangeFiles() {
        let prose = AgentGenerationWatchdogPolicy.maximumGeneratingSecondsWithoutToolCallForProseAnswer
        XCTAssertEqual(prose, 1_200)
        XCTAssertLessThan(prose, AgentGenerationWatchdogPolicy.maximumSilentPassSeconds)
        XCTAssertEqual(AgentGenerationWatchdogPolicy.generatingWithoutToolCallLimit(completionRequirements: []), prose)
        XCTAssertEqual(
            AgentGenerationWatchdogPolicy.generatingWithoutToolCallLimit(
                completionRequirements: [.requiredFileRead, .requiredGitDiff]
            ),
            prose
        )
        for requirement: AgentRuntime.CompletionRequirement in [.workspaceMutation, .build, .test] {
            XCTAssertEqual(
                AgentGenerationWatchdogPolicy.generatingWithoutToolCallLimit(
                    completionRequirements: [requirement, .requiredFileRead]
                ),
                AgentGenerationWatchdogPolicy.maximumGeneratingSecondsWithoutToolCall
            )
        }
    }

    func testAnAnswerAlreadyBeingWrittenGetsTheRequestsOwnBound() {
        let prose = AgentGenerationWatchdogPolicy.maximumGeneratingSecondsWithoutToolCallForProseAnswer
        let short = AgentGenerationWatchdogPolicy.maximumGeneratingSecondsWithoutToolCall
        let computerResearch = AgentGenerationWatchdogPolicy.Limits(base: short, answerChannel: prose)
        XCTAssertEqual(computerResearch.seconds(answerChannelReached: false), short,
                       "Reasoning that never becomes an action keeps the short bound")
        XCTAssertEqual(computerResearch.seconds(answerChannelReached: true), prose)
        let mustChangeFiles = AgentGenerationWatchdogPolicy.Limits(base: short, answerChannel: short)
        XCTAssertEqual(mustChangeFiles.seconds(answerChannelReached: true), short)
        // The answer bound can never be shorter than the base bound.
        XCTAssertEqual(AgentGenerationWatchdogPolicy.Limits(base: prose, answerChannel: short)
            .seconds(answerChannelReached: true), prose)
        XCTAssertEqual(AgentGenerationWatchdogPolicy.Limits.default.seconds(answerChannelReached: true), short)
    }

    func testAFinalizationBudgetFitsAResearchDigest() {
        XCTAssertEqual(GenerationPolicy.finalizationMaxTokens, 3_072)
        XCTAssertEqual(GenerationPolicy.boundedFinalizationMaxTokens(nil), 3_072)
        XCTAssertEqual(GenerationPolicy.boundedFinalizationMaxTokens(1_500), 1_500)
    }

    /// The guard must disarm on the *opening* marker of a tool call. Waiting
    /// for a parsed call would cut a long `write_file` payload in half — the
    /// exact failure this project spent four days removing.
    func testAToolCallOpeningDisarmsTheGuardImmediately() {
        var watchdog = AgentGenerationWatchdogPolicy()
        watchdog.observe("thinking about the change")
        XCTAssertFalse(watchdog.reachedToolCall)
        watchdog.observe("<llmini_tool_call>")
        XCTAssertTrue(
            watchdog.reachedToolCall,
            "the payload after this marker must never be cut"
        )
    }

    func testEveryToolProtocolOpeningIsRecognised() {
        for marker in [
            "<llmini_tool_call>",
            "<tool_call>",
            "<atem:function_calls>",
            "<|start|>assistant to=functions.replace_file_lines<|message|>",
        ] {
            var watchdog = AgentGenerationWatchdogPolicy()
            watchdog.observe("preamble ")
            watchdog.observe(marker)
            XCTAssertTrue(watchdog.reachedToolCall, marker)
        }
    }

    func testEveryCatalogEnvelopeDisarmsTheGuardAndIsPresentedAsATool() {
        let payload = #"{"name":"read_file","arguments":{"path":"a.swift"}}"#
        for (opening, closing) in ToolCallMarkup.wrappingEnvelopes {
            var whole = AgentGenerationWatchdogPolicy()
            whole.observe("preamble ")
            whole.observe(opening)
            XCTAssertTrue(whole.reachedToolCall, opening)
            var split = AgentGenerationWatchdogPolicy()
            let middle = opening.index(opening.startIndex, offsetBy: opening.count / 2)
            split.observe("preamble " + opening[..<middle])
            XCTAssertFalse(split.reachedToolCall, opening)
            split.observe(String(opening[middle...]) + payload)
            XCTAssertTrue(split.reachedToolCall, opening)
            XCTAssertTrue(ToolCallMarkupPresentationPolicy.containsMarkup(
                in: "Reading.\n" + opening + payload + closing), opening)
        }
        XCTAssertEqual(ToolCallMarkup.envelopes.count,
                       ToolCallMarkup.wrappingEnvelopes.count + ToolCallMarkup.elementEnvelopes.count)
    }

    func testTheAnswerChannelDoesNotDisarmTheGuard() {
        var watchdog = AgentGenerationWatchdogPolicy()
        watchdog.observe("<|start|>assistant to=user<|message|>")
        watchdog.observe("Here is the implementation:")
        XCTAssertFalse(
            watchdog.reachedToolCall,
            "prose is exactly what the guard exists to bound"
        )
        XCTAssertTrue(watchdog.reachedAnswerChannel)
    }

    func testAPartialRecipientIsNotDecidedEarly() {
        XCTAssertEqual(
            AgentGenerationWatchdogPolicy.channelEvent(
                in: "<|start|>assistant to=us"
            ),
            .undecided
        )
        XCTAssertEqual(
            AgentGenerationWatchdogPolicy.channelEvent(
                in: "<|start|>assistant to=user<|message|>"
            ),
            .answerStarted
        )
        XCTAssertEqual(
            AgentGenerationWatchdogPolicy.channelEvent(
                in: "<|start|>assistant to=functions.read_file<|message|>"
            ),
            .toolCallStarted
        )
    }

    /// A recipient that merely starts with the letters of `user` is still a
    /// tool, not the user.
    func testAToolNamedLikeTheUserChannelIsStillATool() {
        XCTAssertEqual(
            AgentGenerationWatchdogPolicy.channelEvent(
                in: "<|start|>assistant to=userland.tool<|message|>"
            ),
            .toolCallStarted
        )
    }

    func testHarmonySelfIsReasoningAndDoesNotDisarmTheGuard() {
        XCTAssertEqual(
            AgentGenerationWatchdogPolicy.channelEvent(
                in: "<|start|>assistant to=self<|message|>"
            ),
            .reasoningStarted
        )
        var watchdog = AgentGenerationWatchdogPolicy()
        watchdog.observe("<|start|>assistant to=self<|message|>")
        watchdog.observe("I should inspect Move.swift next.")
        XCTAssertFalse(watchdog.reachedToolCall)
        XCTAssertFalse(watchdog.reachedAnswerChannel)
    }

    func testAMarkerOutsideTheOldNinetySixByteWindowStillDisarms() {
        var watchdog = AgentGenerationWatchdogPolicy()
        let padding = String(repeating: "x", count: 200)
        watchdog.observe(
            padding + "<llmini_tool_call>{\"name\":\"read_file\"}</llmini_tool_call>"
        )
        XCTAssertTrue(watchdog.reachedToolCall)
    }

    func testAQuotedGenericToolTagDoesNotDisarmTheGuard() {
        var watchdog = AgentGenerationWatchdogPolicy()
        watchdog.observe(#"print("<tool_call>")"#)
        XCTAssertFalse(
            watchdog.reachedToolCall,
            "a substring inside generated source is not a protocol event"
        )
    }

    func testAMarkerSplitAcrossChunksStillDisarms() {
        var watchdog = AgentGenerationWatchdogPolicy()
        watchdog.observe("<llmini_tool")
        XCTAssertFalse(watchdog.reachedToolCall)
        watchdog.observe("_call>{\"name\":\"read_file\"}")
        XCTAssertTrue(watchdog.reachedToolCall)
    }

    func testTheScannerDoesNotKeepAContentWindow() {
        XCTAssertNil(
            AgentGenerationWatchdogPolicy.channelEvent(
                in: String(repeating: "x", count: 2_000)
            )
        )
        XCTAssertEqual(
            AgentGenerationWatchdogPolicy.channelEvent(
                in: String(repeating: "x", count: 2_000) + "<llmini_tool_call>"
            ),
            .toolCallStarted
        )
    }

    func testAStructuredToolCallEventDisarmsWithoutAMarker() {
        var watchdog = AgentGenerationWatchdogPolicy()
        watchdog.observe("plain prose with no protocol marker")
        XCTAssertFalse(watchdog.reachedToolCall)
        watchdog.observeToolCall()
        XCTAssertTrue(watchdog.reachedToolCall)
    }

    func testClosingReasoningAloneNeverDisarmsTheGuard() {
        var watchdog = AgentGenerationWatchdogPolicy()
        watchdog.observe("thinking</think>")
        XCTAssertTrue(watchdog.reachedAnswerChannel)
        XCTAssertFalse(watchdog.reachedToolCall)
    }

    func testPureReasoningNeverDisarmsTheGuard() {
        var watchdog = AgentGenerationWatchdogPolicy()
        for chunk in ["perft(1) = 20", " but castling is legal", " 16 + 4 + 1 + 2 = 23"] {
            watchdog.observe(chunk)
        }
        XCTAssertFalse(watchdog.reachedToolCall)
    }

    func testTheInterruptionSaysWhatHappened() {
        let interruption = AgentGenerationWatchdogPolicy.Interruption
            .generatingWithoutToolCallSeconds(312)
        XCTAssertTrue(interruption.errorDescription.contains("312s"))
        XCTAssertTrue(interruption.errorDescription.contains("tool call"))
        XCTAssertTrue(interruption.activitySummary.contains("no action"))
    }

    func testAnUnsetAgentBudgetUsesTheAgentDefault() {
        XCTAssertEqual(
            GenerationPolicy.boundedAgentPassMaxTokens(0),
            GenerationPolicy.defaultAgentPassMaxTokens
        )
        XCTAssertGreaterThan(
            GenerationPolicy.defaultAgentPassMaxTokens,
            GenerationPolicy.defaultMaxTokens
        )
    }
}

final class WorkingNotesPresentationTests: XCTestCase {
    func testOnlyParserIdentifiedThinkingIsReasoning() {
        XCTAssertEqual(AssistantReasoningText.value("I'll create the file."), "")
        XCTAssertEqual(AssistantReasoningText.value("<think>Inspect first.</think>I'll create the file."), "Inspect first.")
    }

    func testEveryDetailRowStartsCollapsed() {
        for detail in [
            AgentUXPresentationPolicy.Detail.reasoning,
            .toolResult,
        ] {
            XCTAssertFalse(AgentUXPresentationPolicy.initiallyExpanded(detail))
        }
    }

    func testThinkingPhaseIsTruthfulForLiveAndTerminalRows() {
        typealias Phase = AgentUXPresentationPolicy.ThinkingPhase
        let cases: [(
            finished: Bool,
            live: Bool,
            status: AgentRunStatus?,
            content: String,
            expected: Phase
        )] = [
            (false, true, .running, "<think>Inspecting", .working),
            // Ordinary Chat has no AgentRunRecord but is still live while its
            // generating activity exists.
            (false, true, nil, "<think>Answering", .working),
            (true, true, .running, "<think>Done</think>Answer", .reasoned),
            (false, false, .cancelled, "<think>Partial", .stopped),
            (false, false, nil, "<think>Partial\n\n_(stopped)_", .stopped),
            (false, false, .pausedByUser, "<think>Partial", .paused),
            (false, false, nil, "<think>Partial\n\n_(paused)_", .paused),
            (false, false, .failed, "<think>Partial", .failed),
            (false, false, .interruptedByShutdown, "<think>Partial", .interrupted),
            (false, false, nil, "<think>Legacy partial", .interrupted),
            (true, false, .completed, "<think>Done</think>", .reasoned),
        ]

        for item in cases {
            let phase = AgentUXPresentationPolicy.thinkingPhase(
                isFinished: item.finished,
                isLive: item.live,
                runStatus: item.status,
                content: item.content
            )
            XCTAssertEqual(phase, item.expected, item.content)
            XCTAssertEqual(phase.animates, phase == .working, item.content)
        }

        XCTAssertEqual(Phase.working.label, "Working…")
        XCTAssertEqual(Phase.reasoned.label, "Reasoned")
        XCTAssertEqual(Phase.stopped.label, "Stopped")
        XCTAssertEqual(Phase.paused.label, "Paused")
        XCTAssertEqual(Phase.failed.label, "Failed")
        XCTAssertEqual(Phase.interrupted.label, "Interrupted")
        XCTAssertEqual(
            AgentUXPresentationPolicy.textRemovingTerminalMarker(
                "Inspecting the project.\n\n_(stopped)_"
            ),
            "Inspecting the project."
        )
        XCTAssertEqual(
            AgentUXPresentationPolicy.textRemovingTerminalMarker(
                "Inspecting the project.\n\n_(paused)_"
            ),
            "Inspecting the project."
        )
    }

    func testReasoningBodyUsesTheSameLeadingAxisAsItsHeaderText() {
        XCTAssertEqual(
            AgentUXPresentationPolicy.detailBodyLeadingInset,
            AgentUXPresentationPolicy.detailChevronWidth
                + AgentUXPresentationPolicy.detailHeaderSpacing
                + AgentUXPresentationPolicy.detailIndicatorWidth
                + AgentUXPresentationPolicy.detailHeaderSpacing
        )
        XCTAssertEqual(AgentUXPresentationPolicy.detailBodyLeadingInset, 36)
    }

    func testLongRunningAgentTranscriptOwnsNoPerpetualSwiftUIAnimation() {
        XCTAssertFalse(
            AgentUXPresentationPolicy.animatesStandaloneAgentPlaceholder
        )
        XCTAssertFalse(
            AgentUXPresentationPolicy.animatesApplicationMark(
                hasGeneratingActivity: true,
                isActiveAgentRun: true
            )
        )
        XCTAssertTrue(
            AgentUXPresentationPolicy.animatesApplicationMark(
                hasGeneratingActivity: true,
                isActiveAgentRun: false
            )
        )
    }

    func testModelLoadingSurfacesOwnNoPerpetualSwiftUIDriver() throws {
        let repositoryRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let source = try String(
            contentsOf: repositoryRoot
                .appendingPathComponent("LLMini/Views/ComposerModelControl.swift"),
            encoding: .utf8
        )
        let composerStart = try XCTUnwrap(source.range(of: "struct ComposerModelControl: View"))
        let composerEnd = try XCTUnwrap(source.range(
            of: "struct ModelLibrarySheet: View",
            range: composerStart.upperBound..<source.endIndex
        ))
        let lifecycleStart = try XCTUnwrap(source.range(of: "private struct ModelLifecycleControls: View"))
        let lifecycleEnd = try XCTUnwrap(source.range(
            of: "private func load(_ model: DiscoveredModel)",
            range: lifecycleStart.upperBound..<source.endIndex
        ))
        let loadingSurfaces = [
            source[composerStart.lowerBound..<composerEnd.lowerBound],
            source[lifecycleStart.lowerBound..<lifecycleEnd.lowerBound],
        ]
        let executableLines = loadingSurfaces
            .joined(separator: "\n")
            .split(separator: "\n")
            .filter { !$0.trimmingCharacters(in: .whitespaces).hasPrefix("//") }
            .joined(separator: "\n")

        // Prove the guard still covers the real loading phase and its working
        // cancellation control after moving them out of the sidebar dock.
        XCTAssertTrue(executableLines.contains("engine.phase == .loading"))
        XCTAssertTrue(executableLines.contains("runtime.cancelCurrentRun()"))
        XCTAssertTrue(executableLines.contains("model.cancelLoad"))
        XCTAssertFalse(executableLines.contains("TimelineView"))
        XCTAssertNil(executableLines.range(
            of: #"\bProgressView\s*\(\s*\)"#,
            options: .regularExpression
        ))
        XCTAssertFalse(executableLines.contains("repeatForever"))
        XCTAssertFalse(executableLines.contains("Timer.publish"))
    }

    func testConversationOwnsNoPerpetualSwiftUITimelineDriver() throws {
        let repositoryRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        for relativePath in [
            "LLMini/Views/ConversationView.swift",
            "LLMini/Views/MessageView.swift",
        ] {
            let source = try String(
                contentsOf: repositoryRoot.appendingPathComponent(relativePath),
                encoding: .utf8
            )
            let executableLines = source
                .split(separator: "\n")
                .filter { !$0.trimmingCharacters(in: .whitespaces).hasPrefix("//") }
                .joined(separator: "\n")
            XCTAssertFalse(
                executableLines.contains("TimelineView("),
                "\(relativePath) must isolate long-running clocks below SwiftUI"
            )
        }
    }

    func testSharedTypeScaleUsesSemanticTextStyles() throws {
        let repositoryRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let source = try String(
            contentsOf: repositoryRoot
                .appendingPathComponent("LLMini/Views/DesignSystem.swift"),
            encoding: .utf8
        )
        let start = try XCTUnwrap(source.range(of: "enum LLMiniType"))
        let end = try XCTUnwrap(
            source.range(
                of: "enum LLMiniUI",
                range: start.upperBound..<source.endIndex
            )
        )
        let scale = source[start.lowerBound..<end.lowerBound]

        XCTAssertFalse(scale.contains("Font.system(size:"))
        XCTAssertTrue(scale.contains("Font.system(.body)"))
        XCTAssertTrue(scale.contains("Font.system(.caption2"))
    }

    @MainActor
    func testTotalRunTimerKeepsItsOwnPositionAcrossActivityChanges() throws {
        let start = Date.now.addingTimeInterval(-2915)
        func fields(_ view: NSView) -> [NSTextField] {
            (view as? NSTextField).map { [$0] } ?? view.subviews.flatMap { fields($0) }
        }
        func content(_ state: RunActivityState) -> some View {
            VStack(alignment: .leading, spacing: 12) {
                RunDurationHeader(startedAt: start)
                AgentLiveStatusRow(activity: RunActivityPresentation(state: state, startedAt: start),
                    promptPercentage: { state == .text("Reading context…") ? 59 : nil })
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        }
        for width in [320, 900] as [CGFloat] {
            let host = NSHostingView(rootView: content(.text("Reading context…")))
            host.frame = NSRect(x: 0, y: 0, width: width, height: 76)
            var initialTimerFrame: NSRect?
            for state in [RunActivityState.text("Reading context…"), .reasoning,
                          .runningTool("terminal", target: "swift --version 2>&1 with a deliberately long activity label")] {
                let label = state.label
                host.rootView = content(state)
                host.layoutSubtreeIfNeeded()
                let labels = fields(host)
                let timers = labels.filter { $0.accessibilityIdentifier() == "run-total-elapsed" }
                XCTAssertEqual(timers.count, 1, label)
                XCTAssertFalse(labels.contains { $0.accessibilityIdentifier() == "agent-live-elapsed" }, label)
                let timer = try XCTUnwrap(timers.first)
                let status = try XCTUnwrap(labels.first { $0 !== timer })
                let timerFrame = host.convert(timer.bounds, from: timer)
                let statusFrame = host.convert(status.bounds, from: status)
                XCTAssertTrue(host.bounds.contains(timerFrame), label)
                XCTAssertFalse(timerFrame.intersects(statusFrame), label)
                XCTAssertEqual(timer.alignment, .left)
                XCTAssertEqual(timerFrame.minX, 0, accuracy: 1, label)
                if let initialTimerFrame {
                    XCTAssertEqual(timerFrame.minX, initialTimerFrame.minX, accuracy: 0.5, label)
                    XCTAssertEqual(timerFrame.minY, initialTimerFrame.minY, accuracy: 0.5, label)
                    XCTAssertEqual(timerFrame.width, initialTimerFrame.width, accuracy: 0.5, label)
                    XCTAssertEqual(timerFrame.height, initialTimerFrame.height, accuracy: 0.5, label)
                } else {
                    initialTimerFrame = timerFrame
                }
            }
        }
    }

    func testReasoningDisclosureOwnsExactlyOneLiveIndicatorUntilItsPassFinishes() {
        for (content, label, expected) in [
            ("", RunActivityState.reasoning, false),
            ("<think>", RunActivityState.reasoning, false),
            ("<think>Inspect the input first.", RunActivityState.reasoning, true),
            ("<think>Inspect the input first.</think>", RunActivityState.composing, false),
            ("<think>Inspect the input first.</think>Answer", RunActivityState.reasoning, false),
            ("<think>Previous pass.</think>", RunActivityState.text("Reading context…"), false),
            ("Plain answer", RunActivityState.composing, false),
        ] {
            XCTAssertEqual(AssistantTranscriptPresentationPolicy.reasoningOwnsLiveStatus(
                content: content, activityState: label), expected, content)
        }
    }

    func testAgentLiveIndicatorFormatsElapsedTimeWithoutSwiftUIState() {
        let start = Date(timeIntervalSinceReferenceDate: 100)
        XCTAssertEqual(
            AgentLiveIndicatorPolicy.elapsedCaption(
                startedAt: start,
                now: start.addingTimeInterval(3_725)
            ),
            "62:05"
        )
        XCTAssertEqual(
            AgentLiveIndicatorPolicy.elapsedCaption(
                startedAt: start,
                now: start.addingTimeInterval(-1)
            ),
            "0:00"
        )
    }

    /// The eye no longer redraws ten times a second. Its motions are
    /// Core Animation's; what is left to state here is that it has motion,
    /// that Reduce Motion calms it, and that an idle eye wakes the app rarely.
    func testAgentLiveEyeHasMotionAndHonoursReduceMotion() {
        XCTAssertGreaterThanOrEqual(EyeGeometry.blinkInterval, 4, "No fast timer drives the eye")
        let geometry = EyeGeometry(side: 18)
        // At rest an idle eye looks straight ahead with its lid open.
        XCTAssertEqual(geometry.restingOffset(.waiting), .zero)
        XCTAssertTrue(EyeBehaviour.waiting.canBlink)
        // A working eye moves: it scans from the left of a line to the right.
        XCTAssertTrue(EyeBehaviour.reading.hasContinuousMotion)
        XCTAssertLessThan(geometry.readingPath[0].width, 0)
        XCTAssertGreaterThan(geometry.readingPath[1].width, 0)
        XCTAssertEqual(EyeAnimation.lively.effective(reduceMotion: false), .lively)
        // Reduce Motion: no travel, only colour and an occasional blink.
        XCTAssertEqual(EyeAnimation.lively.effective(reduceMotion: true), .calm)
    }
}

final class FileIdentityConcurrencyTests: XCTestCase {
    private func identity(
        size: Int64 = 100,
        mtime: Int64 = 1_000,
        mtimeNanos: Int64 = 5,
        ctime: Int64 = 1_000,
        ctimeNanos: Int64 = 5
    ) -> RegularFileIdentity {
        RegularFileIdentity(
            device: 1,
            inode: 42,
            size: size,
            modificationSeconds: mtime,
            modificationNanoseconds: mtimeNanos,
            changeSeconds: ctime,
            changeNanoseconds: ctimeNanos
        )
    }

    func testAMetadataOnlyChangeDoesNotLookLikeAContentChange() {
        let read = identity()
        let atWriteTime = identity(ctime: 9_999, ctimeNanos: 1)
        XCTAssertNotEqual(read, atWriteTime, "ctime really did move")
        XCTAssertTrue(
            atWriteTime.matchesContents(of: read),
            "an xattr stamp must not reject a mutation"
        )
    }

    func testChangedContentsAreStillRejected() {
        let read = identity()
        XCTAssertFalse(identity(size: 101).matchesContents(of: read))
        XCTAssertFalse(identity(mtime: 1_001).matchesContents(of: read))
        XCTAssertFalse(identity(mtimeNanos: 6).matchesContents(of: read))
    }

    func testAReplacedFileIsStillRejected() {
        let read = identity()
        let replaced = RegularFileIdentity(
            device: 1,
            inode: 43,
            size: 100,
            modificationSeconds: 1_000,
            modificationNanoseconds: 5,
            changeSeconds: 1_000,
            changeNanoseconds: 5
        )
        XCTAssertFalse(replaced.matchesContents(of: read))

        let otherVolume = RegularFileIdentity(
            device: 2,
            inode: 42,
            size: 100,
            modificationSeconds: 1_000,
            modificationNanoseconds: 5,
            changeSeconds: 1_000,
            changeNanoseconds: 5
        )
        XCTAssertFalse(otherVolume.matchesContents(of: read))
    }

    func testReplaceFileLinesIgnoresProvenanceStampDuringApproval() async throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("IdentityEdit-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let url = root.appendingPathComponent("Move.swift")
        try Data("line one\nline two\n".utf8).write(to: url)
        let toolbox = AgentToolbox(
            root: root,
            requestApproval: { _, _ in
                do {
                    let stamp = try TestMetadataStamp.apply(to: url)
                    XCTAssertNotEqual(stamp.before, stamp.after)
                    XCTAssertTrue(stamp.after.matchesContents(of: stamp.before))
                } catch {
                    XCTFail("xattr stamp failed: \(error)")
                    return false
                }
                return true
            },
            onEvent: { _, _, _, _ in }
        )
        let outcome = try await toolbox.typedDispatch(
            name: "replace_file_lines",
            arguments: [
                "path": .string("Move.swift"),
                "start_line": .int(1),
                "end_line": .int(1),
                "new_text": .string("edited\n"),
                "expected_first_line": .string("line one"),
            ]
        )
        XCTAssertEqual(outcome.kind, .succeeded, outcome.payload)
        XCTAssertEqual(try String(contentsOf: url, encoding: .utf8), "edited\nline two\n")
    }

    func testReplaceFileLinesStillConflictsOnAByteChange() async throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("IdentityEditByte-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let url = root.appendingPathComponent("Move.swift")
        try Data("line one\nline two\n".utf8).write(to: url)
        let toolbox = AgentToolbox(
            root: root,
            requestApproval: { _, _ in
                try? Data("changed\n".utf8).write(to: url)
                return true
            },
            onEvent: { _, _, _, _ in }
        )
        let outcome = try await toolbox.typedDispatch(
            name: "replace_file_lines",
            arguments: [
                "path": .string("Move.swift"),
                "start_line": .int(1),
                "end_line": .int(1),
                "new_text": .string("edited\n"),
                "expected_first_line": .string("line one"),
            ]
        )
        XCTAssertEqual(outcome.kind, .conflict)
        XCTAssertEqual(try String(contentsOf: url, encoding: .utf8), "changed\n")
    }
}

enum TestMetadataStamp {
    static func apply(
        to url: URL
    ) throws -> (before: RegularFileIdentity, after: RegularFileIdentity) {
        let before = try BoundedFileReader.identity(at: url)
        let name = "llmini.test.provenance"
        let value = Data("1".utf8)
        let status = url.path.withCString { path in
            name.withCString { key in
                value.withUnsafeBytes { buffer in
                    setxattr(path, key, buffer.baseAddress, value.count, 0, 0)
                }
            }
        }
        guard status == 0 else { throw POSIXError(.EIO) }
        let after = try BoundedFileReader.identity(at: url)
        return (before, after)
    }
}

final class FinalizationBudgetTests: XCTestCase {
    /// The runtime's own rule: a pass reaches its length limit exactly when the
    /// report it wants to write does not fit the budget it was given.
    private func acceptsReport(
        ofTokens reportTokens: Int,
        budget: Int
    ) -> Bool {
        AgentOverviewPolicy.isUsableFinalResponse(
            visibleText: "Этап 3 завершён: рокировка, взятие на проходе…",
            hasToolCalls: false,
            reachedLengthLimit: reportTokens >= budget,
            isOverviewFinalization: false
        )
    }

    /// A Stage-3 report names six task groups, the files touched and the test
    /// result. Six hundred tokens is a conservative floor for that.
    private let stageReportTokens = 600

    func testStageReportSurvivesTheFinalizationBudget() {
        let budget = GenerationPolicy.boundedFinalizationMaxTokens(
            GenerationPolicy.defaultAgentPassMaxTokens
        )
        XCTAssertTrue(
            acceptsReport(ofTokens: stageReportTokens, budget: budget),
            "a Stage-3 report must not be failed for exceeding its own budget"
        )
    }

    /// The same report must still fail when evaluated against the old cap.
    func testTheOldCapRejectedTheSameReport() {
        XCTAssertFalse(
            acceptsReport(ofTokens: stageReportTokens, budget: 256),
            "The same report must exceed the old 256-token cap"
        )
    }

    /// Finalization may not overrun a budget the chat set explicitly.
    func testPinnedPassBudgetIsNeverExceeded() {
        XCTAssertEqual(GenerationPolicy.boundedFinalizationMaxTokens(256), 256)
        XCTAssertEqual(
            GenerationPolicy.boundedFinalizationMaxTokens(nil),
            GenerationPolicy.finalizationMaxTokens
        )
        XCTAssertEqual(
            GenerationPolicy.boundedFinalizationMaxTokens(0),
            GenerationPolicy.finalizationMaxTokens
        )
    }

    /// The guard is not weakened: a report that overruns even the new budget is
    /// still not a usable answer.
    func testTruncationIsStillRejectedAtTheNewBudget() {
        let budget = GenerationPolicy.boundedFinalizationMaxTokens(
            GenerationPolicy.defaultAgentPassMaxTokens
        )
        XCTAssertFalse(acceptsReport(ofTokens: budget * 2, budget: budget))
    }
}
