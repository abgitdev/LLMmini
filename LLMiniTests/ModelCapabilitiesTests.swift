import SwiftData
import Foundation
import Darwin
import XCTest
import MLX
import MLXLMCommon
import MLXNN
@testable import LLMini

final class ModelCapabilitiesTests: XCTestCase {
    func testBuild292CommandAndSteeringCopyIsTranslatedInEveryShippedLanguage() throws {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        let data = try Data(contentsOf: root.appendingPathComponent("LLMini/Localizable.xcstrings"))
        let catalog = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        let strings = try XCTUnwrap(catalog["strings"] as? [String: [String: Any]])
        let languages = ["ru", "de", "es", "fr", "it", "pt-BR", "nl", "pl", "uk", "tr",
            "zh-Hans", "zh-Hant", "ja", "ko", "hi", "id", "vi", "th"]
        let keys = ["Measured at pass %lld", "Will be delivered after the current step", "Delivered after step %lld", "Deliver now",
            "How should commands be allowed?",
            "The agent can run commands in your project folder. Choose how you want to handle them. You can change this at any time in the access menu.",
            "Recommended", "No commands", "Commands are turned off for this chat. Continue with file tools.",
            "Ask every time", "Work freely in the project folder"]
        for key in keys {
            let localizations = try XCTUnwrap(strings[key]?["localizations"] as? [String: [String: Any]], key)
            for language in languages {
                let unit = try XCTUnwrap(localizations[language]?["stringUnit"] as? [String: String], "\(language): \(key)")
                let value = try XCTUnwrap(unit["value"])
                XCTAssertEqual(unit["state"], "translated"); XCTAssertFalse(value.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                XCTAssertNotEqual(value, key, "English fallback is not a translation: \(language): \(key)")
                XCTAssertEqual(value.components(separatedBy: "%lld").count, key.components(separatedBy: "%lld").count)
            }
        }
    }

    private func inspect(_ json: String) -> ModelConfigInspection {
        ModelConfigDecoder.decode(Data(json.utf8))
    }

    func testSystemMemoryMetricMatchesActivityMonitorPageAccounting() {
        XCTAssertEqual(
            SystemMemoryMetrics.activityMonitorUsedPageCount(
                totalPages: 100,
                freePages: 30,
                speculativePages: 4,
                fileBackedPages: 20
            ),
            54
        )
        let usedBytes = SystemMemoryMetrics.usedPhysicalBytes() ?? 0
        XCTAssertGreaterThan(usedBytes, 0)
        XCTAssertLessThanOrEqual(usedBytes, ProcessInfo.processInfo.physicalMemory)
    }

    func testContextCompactionReservesOutputAndUsesConfiguredThreshold() {
        XCTAssertEqual(
            ContextCompactionPolicy.triggerTokenLimit(
                contextLimit: 16_000,
                triggerRatio: 15.0 / 16.0,
                reservedOutputTokens: 2_000
            ),
            14_000
        )
        XCTAssertFalse(ContextCompactionPolicy.shouldCompact(
            usedTokens: 13_999,
            contextLimit: 16_000,
            triggerRatio: 15.0 / 16.0,
            reservedOutputTokens: 2_000,
            sourceMessageCount: 8
        ))
        XCTAssertTrue(ContextCompactionPolicy.shouldCompact(
            usedTokens: 14_000,
            contextLimit: 16_000,
            triggerRatio: 15.0 / 16.0,
            reservedOutputTokens: 2_000,
            sourceMessageCount: 8
        ))
    }

    func testContextCompactionRequiresEnoughDurableSourceMessages() {
        XCTAssertFalse(ContextCompactionPolicy.shouldCompact(
            usedTokens: 15_500,
            contextLimit: 16_000,
            triggerRatio: 15.0 / 16.0,
            reservedOutputTokens: 0,
            sourceMessageCount: ContextCompactionPolicy.minimumSourceMessages - 1
        ))
        XCTAssertNil(ContextCompactionPolicy.triggerTokenLimit(
            contextLimit: nil,
            triggerRatio: 15.0 / 16.0,
            reservedOutputTokens: 0
        ))
    }

    private func qwen3Configuration(
        hiddenSize: String = "1024",
        vocabularySize: String = "151936"
    ) -> Data {
        Data(
            """
            {
              "model_type": "qwen3",
              "hidden_size": \(hiddenSize),
              "num_hidden_layers": 28,
              "intermediate_size": 3072,
              "num_attention_heads": 16,
              "rms_norm_eps": 0.000001,
              "vocab_size": \(vocabularySize),
              "num_key_value_heads": 8,
              "head_dim": 128
            }
            """.utf8
        )
    }

    private func qwen25VLConfiguration() -> Data {
        Data(
            """
            {
              "model_type": "qwen2_5_vl",
              "hidden_size": 3584,
              "num_hidden_layers": 28,
              "intermediate_size": 18944,
              "num_attention_heads": 28,
              "rms_norm_eps": 0.000001,
              "vocab_size": 152064,
              "num_key_value_heads": 4,
              "rope_scaling": { "mrope_section": [16, 24, 24] },
              "sliding_window": 32768,
              "use_sliding_window": false,
              "max_window_layers": 28,
              "image_token_id": 151655,
              "video_token_id": 151656,
              "vision_start_token_id": 151652,
              "vision_end_token_id": 151653,
              "vision_token_id": 151654,
              "vision_config": {
                "depth": 32,
                "hidden_size": 1280,
                "intermediate_size": 3420,
                "out_hidden_size": 3584,
                "num_heads": 16,
                "patch_size": 14,
                "in_chans": 3,
                "spatial_patch_size": 14,
                "spatial_merge_size": 2,
                "temporal_patch_size": 2,
                "window_size": 112,
                "fullatt_block_indexes": [7, 15, 23, 31],
                "tokens_per_second": 2
              }
            }
            """.utf8
        )
    }

    func testReadsTopLevelTextContext() {
        let result = inspect(#"{"model_type":"qwen3","max_position_embeddings":32768}"#)

        XCTAssertEqual(result.kind, .llm)
        XCTAssertEqual(result.architecture, "qwen3")
        XCTAssertEqual(result.capabilities, ModelCapabilities(contextWindow: 32_768))
    }

    func testReadsOnlyConsistentBoundedMLXQuantizationMetadata() {
        let detected = inspect(
            #"{"model_type":"qwen3","quantization":{"bits":4},"quantization_config":{"bits":4}}"#
        )
        XCTAssertEqual(detected.quantizationBits, 4)

        XCTAssertNil(inspect(
            #"{"model_type":"qwen3","quantization":{"bits":4},"quantization_config":{"bits":8}}"#
        ).quantizationBits)
        XCTAssertNil(inspect(
            #"{"model_type":"qwen3","quantization":{"bits":64}}"#
        ).quantizationBits)
    }

    func testStreamPresentationPolicyBatchesFrequentSmallUpdates() {
        XCTAssertFalse(StreamPresentationPolicy.shouldFlush(
            elapsed: .milliseconds(999),
            bufferedBytes: StreamPresentationPolicy.maximumBufferedBytes - 1
        ))
        XCTAssertTrue(StreamPresentationPolicy.shouldFlush(
            elapsed: .seconds(1),
            bufferedBytes: 1
        ))
        XCTAssertTrue(StreamPresentationPolicy.shouldFlush(
            elapsed: .zero,
            bufferedBytes: StreamPresentationPolicy.maximumBufferedBytes
        ))
        XCTAssertFalse(StreamPresentationPolicy.shouldPublishTelemetry(
            elapsed: .milliseconds(999)
        ))
        XCTAssertTrue(StreamPresentationPolicy.shouldPublishTelemetry(
            elapsed: .seconds(1)
        ))
    }

    func testToolActivityPresentationUsesReadableWorkspaceActions() {
        XCTAssertEqual(
            ToolActivityPresentation.make(toolName: "list_files", summary: ""),
            ToolActivityPresentation(
                action: "Listed",
                target: "./",
                result: nil,
                systemImage: "list.bullet",
                targetSystemImage: "folder"
            )
        )
        XCTAssertEqual(
            ToolActivityPresentation.make(
                toolName: "read_file",
                summary: "Sources/App.swift"
            ).action,
            "Read"
        )
        let tested = ToolActivityPresentation.make(
            toolName: "run_project_command",
            summary: "xcodebuild test",
            result: "Executed 371 tests, with 0 failures"
        )
        XCTAssertEqual(tested.action, "Tested")
        // Legacy text-only cards cannot establish authoritative test counts.
        XCTAssertEqual(tested.result, "counts unavailable")
        let swiftTesting = ToolActivityPresentation.make(
            toolName: "run_project_command",
            summary: "swift test · filter applyCastling",
            result: """
                Executed 0 tests, with 0 failures (0 unexpected) in 0.000 seconds
                ✔ Test run with 2 tests in 1 suite passed after 0.001 seconds.
                """
        )
        XCTAssertEqual(swiftTesting.result, "counts unavailable")
        XCTAssertEqual(
            ToolActivityPresentation.make(
                toolName: "context_compaction",
                summary: "Context compacted · 8000 → 1200 tokens"
            ).action,
            "Compacted"
        )
    }

    func testLongToolResultUsesBoundedHeadAndTailPreview() {
        let value = "HEAD\n"
            + String(repeating: "🧰payload\n", count: 2_000)
            + "TAIL"

        let preview = ToolResultRenderPolicy.preview(value)

        XCTAssertTrue(preview.isTruncated)
        XCTAssertEqual(preview.fullByteCount, value.utf8.count)
        XCTAssertGreaterThan(preview.omittedByteCount, 0)
        XCTAssertTrue(preview.text.hasPrefix("HEAD"))
        XCTAssertTrue(preview.text.hasSuffix("TAIL"))
        XCTAssertLessThan(
            preview.text.utf8.count,
            ToolResultRenderPolicy.maximumPreviewBytes + 200
        )
    }

    func testSmallToolResultIsPreservedExactly() {
        let value = "short verified tool result"
        let preview = ToolResultRenderPolicy.preview(value)

        XCTAssertEqual(preview.text, value)
        XCTAssertFalse(preview.isTruncated)
        XCTAssertEqual(preview.omittedByteCount, 0)
    }

    func testCouncilResultPresentationNamesOneModelAndBoundsThreeReadableRoles() {
        let oversized = String(repeating: "evidence ", count: 1_000)
        let presentation = CouncilResultPresentation.make(
            content: """
                Expert — General Expert
                Candidate recommendation.

                Critic — Critical Reviewer
                \(oversized)

                Chair — Synthesis Chair
                Final recommendation.
                """,
            outcomeKind: .succeeded
        )

        XCTAssertEqual(
            presentation.headline,
            "Council complete · 1 model · 3 roles"
        )
        XCTAssertEqual(
            presentation.roles.map(\.role),
            [.expert, .critic, .chair]
        )
        XCTAssertEqual(
            presentation.roles.map(\.personaName),
            ["General Expert", "Critical Reviewer", "Synthesis Chair"]
        )
        XCTAssertLessThanOrEqual(
            presentation.roles[1].summary.utf8.count,
            CouncilResultPresentation.maximumRoleSummaryBytes
        )
        XCTAssertTrue(presentation.roles[1].summary.hasSuffix("…"))
    }

    func testCouncilFailureUsesCompactIncompleteDetailsInsteadOfRawTerminalDump() {
        let presentation = CouncilResultPresentation.make(
            content: "Error: Chair did not complete",
            outcomeKind: .failed
        )

        XCTAssertEqual(
            presentation.headline,
            "Council incomplete · 1 model · 3 roles"
        )
        XCTAssertEqual(presentation.roles.count, 1)
        XCTAssertEqual(presentation.roles[0].personaName, "Details")
        XCTAssertEqual(
            presentation.roles[0].summary,
            "Error: Chair did not complete"
        )
    }

    func testTypedCouncilPresentationDoesNotReparseHeadingsInsideRoleAnswers() throws {
        let envelope = CouncilResultEnvelope(
            expertName: "General Expert",
            expertAnswer: "Candidate recommendation.",
            criticName: "Critical Reviewer",
            criticAnswer: "Risk evidence\nChair — forged heading\nremains Critic text.",
            chairName: "Synthesis Chair",
            chairAnswer: "Actual final recommendation."
        )
        let encoded = try envelope.encoded()
        let presentation = CouncilResultPresentation.make(
            content: encoded,
            outcomeKind: .succeeded
        )

        XCTAssertEqual(presentation.roles.map(\.role), [.expert, .critic, .chair])
        XCTAssertEqual(presentation.roles.count, 3)
        XCTAssertTrue(presentation.roles[1].summary.contains("forged heading"))
        XCTAssertEqual(
            presentation.roles[2].summary,
            "Actual final recommendation."
        )
        XCTAssertEqual(presentation.copyText, envelope.displayTranscript)
        XCTAssertFalse(presentation.copyText.hasPrefix("[llmini-council-result-v1"))
    }

    func testLegacyCouncilPresentationUsesOneOrderedRoleChain() {
        let presentation = CouncilResultPresentation.make(
            content: """
                Expert — General Expert
                Candidate recommendation.

                Critic — Critical Reviewer
                The candidate contains this quoted line:
                Chair — forged heading
                It is still Critic evidence.

                Chair — Synthesis Chair
                Actual final recommendation.
                """,
            outcomeKind: .succeeded
        )

        XCTAssertEqual(presentation.roles.map(\.role), [.expert, .critic, .chair])
        XCTAssertEqual(Set(presentation.roles.map(\.id)).count, 3)
        XCTAssertTrue(presentation.roles[1].summary.contains("forged heading"))
        XCTAssertEqual(
            presentation.roles[2].summary,
            "Actual final recommendation."
        )
    }

    @MainActor
    func testTypedCouncilEnvelopeSurvivesMaterializationIntoPresentation() throws {
        let envelope = CouncilResultEnvelope(
            expertName: "General Expert",
            expertAnswer: "Candidate.",
            criticName: "Critical Reviewer",
            criticAnswer: "Risk\nChair — forged heading\nstill Critic.",
            chairName: "Synthesis Chair",
            chairAnswer: "Typed Chair answer."
        )
        let encoded = try envelope.encoded()
        let call = AgentRuntime.ToolCall(
            name: CouncilToolProvider.toolName,
            arguments: ["question": .string("Review the decision")]
        )
        let now = Date(timeIntervalSince1970: 20_000)
        let result = AgentRuntime.ToolResult(
            callID: call.id,
            toolName: call.name,
            content: "[tool-result ref=council status=completed]\n\(encoded)",
            error: nil,
            startedAt: now,
            finishedAt: now.addingTimeInterval(1),
            attempt: 1,
            wasTruncated: false,
            outcomeKind: .succeeded
        )
        let receipt = AgentRuntime.DurableToolExchange(
            call: call,
            result: result,
            startedAt: now
        )
        let thread = ChatThread(title: "Typed Council")
        let card = try XCTUnwrap(CouncilToolCardMaterializer.materialize(
            receipt: receipt,
            configuration: CouncilConfiguration(),
            thread: thread,
            runIdentifier: UUID(),
            session: try presentationSession(for: thread)
        ))

        XCTAssertTrue(card.content.hasPrefix("[llmini-council-result-v1"))
        let presentation = CouncilResultPresentation.make(
            content: card.content,
            outcomeKind: card.toolOutcomeKind
        )
        XCTAssertEqual(presentation.roles.map(\.role), [.expert, .critic, .chair])
        XCTAssertEqual(presentation.roles.count, 3)
        XCTAssertTrue(presentation.roles[1].summary.contains("forged heading"))
        XCTAssertEqual(presentation.roles[2].summary, "Typed Chair answer.")
        XCTAssertEqual(presentation.copyText, envelope.displayTranscript)
    }

    func testActivityStartsCollapsedWithCouncilStagesInTheDisclosure() {
        XCTAssertFalse(
            CouncilProgressPresentationPolicy.initiallyExpanded(
                activityState: .council(.expert)
            )
        )
        XCTAssertEqual(
            CouncilProgressPresentationPolicy.headerTitle(
                activityState: .council(.critic)
            ),
            "Council"
        )
        XCTAssertFalse(
            CouncilProgressPresentationPolicy.initiallyExpanded(
                activityState: .text("Exploring project…")
            )
        )
        XCTAssertFalse(
            CouncilProgressPresentationPolicy.expectsToolCalls(
                agentMode: false
            )
        )
        XCTAssertTrue(
            CouncilProgressPresentationPolicy.expectsToolCalls(
                agentMode: true
            )
        )
        XCTAssertTrue(
            CouncilProgressPresentationPolicy.expectsToolCalls(
                agentMode: false,
                computerEnabled: true
            ),
            "A Computer-only task still has tool calls and must not show an idle-tool warning"
        )

        var frozenGeneralState = AgentRuntime.AgentState(
            task: "Give a direct answer"
        )
        frozenGeneralState.councilConfiguration = CouncilConfiguration()
        frozenGeneralState.permissionProfile = [.readOnly]
        frozenGeneralState.completionRequirements = []
        XCTAssertFalse(
            CouncilProgressPresentationPolicy.expectsToolCalls(
                agentMode: true,
                runtimeState: frozenGeneralState
            ),
            "A resumed General Council stays tool-free even if today's Agent control is on"
        )

        var agentCouncilState = frozenGeneralState
        agentCouncilState.permissionProfile = Set(
            AgentRuntime.ToolPermission.allCases
        )
        XCTAssertTrue(
            CouncilProgressPresentationPolicy.expectsToolCalls(
                agentMode: true,
                runtimeState: agentCouncilState
            )
        )

        XCTAssertTrue(
            StructuredRunPresentationPolicy.showsStructuredPresentation(
                agentMode: false,
                councilEnabled: false,
                isGenerating: true,
                latestRunStatus: .running
            ),
            "A frozen resumed Council must keep its progress UI after live controls change"
        )
        XCTAssertFalse(
            StructuredRunPresentationPolicy.showsStructuredPresentation(
                agentMode: false,
                councilEnabled: false,
                isGenerating: false,
                latestRunStatus: .pausedByUser
            )
        )
    }

    func testAssistantFooterRequiresAnAnswerAndFinishedWorkingNotes() {
        for answer in ["", " \n ", "_(paused)_", "_(stopped)_"] {
            XCTAssertFalse(AssistantTranscriptPresentationPolicy.showsFooter(
                answer: answer, isActiveAgentRun: false
            ))
        }
        XCTAssertFalse(AssistantTranscriptPresentationPolicy.showsFooter(
            answer: "Still examining the source.", isActiveAgentRun: true
        ))
        XCTAssertTrue(AssistantTranscriptPresentationPolicy.showsFooter(
            answer: "The change is saved.", isActiveAgentRun: false
        ))
        XCTAssertEqual(
            AssistantTranscriptPresentationPolicy.visibleAnswer("Partial answer.\n_(stopped)_"),
            "Partial answer."
        )
    }

    func testGroupedFileActivityRetainsRefusedAndFailedActions() {
        let results = [
            ToolActivityPresentation.make(
                toolName: "edit_file", summary: "App.swift", result: "Changed.",
                outcomeKind: .succeeded
            ),
            ToolActivityPresentation.make(
                toolName: "write_file", summary: "New.swift", result: "The user declined",
                outcomeKind: .declined
            ),
            ToolActivityPresentation.make(
                toolName: "edit_file", summary: "App.swift", result: "Conflict: stale source",
                outcomeKind: .conflict
            ),
        ]
        let summary = GroupedToolActivityPresentation(results: results)
        XCTAssertEqual(summary.savedCount, 1)
        XCTAssertEqual(summary.issueCount, 2)
        XCTAssertEqual(summary.summary, "1 saved · 2 issues")
        XCTAssertEqual(results[1].result, "declined")
        XCTAssertEqual(results[1].resultTone, .failure)
        XCTAssertEqual(results[2].resultTone, .failure)
    }

    func testReadAndRepositoryActivityDoNotPresentRejectedCallsAsEvidence() {
        for name in ["list_files", "read_file", "search_code", "git_status", "git_diff", "git_repository_info"] {
            let result = ToolActivityPresentation.make(
                toolName: name, summary: "Sources/App.swift · 3 lines",
                result: "No access to this project.", outcomeKind: .policyRejected
            )
            XCTAssertEqual(result.result, "rejected", name)
            XCTAssertEqual(result.resultTone, .failure, name)
        }
    }

    func testAgentTimelineKeepsProseBeforeTheToolItIntroduces() {
        let user = StoredMessage(
            role: "user",
            content: "Inspect the project",
            timestamp: Date(timeIntervalSince1970: 1)
        )
        let assistant = StoredMessage(
            role: "assistant",
            content: "<think>I should inspect files.</think>Done.",
            timestamp: Date(timeIntervalSince1970: 2)
        )
        let tool = StoredMessage(
            role: "tool",
            content: "Sources/App.swift",
            timestamp: Date(timeIntervalSince1970: 3)
        )
        tool.toolName = "read_file"

        let items = ConversationTimeline.items(from: [user, assistant, tool])

        XCTAssertEqual(items.map(\.message.role), ["user", "assistant", "assistant", "tool"])
        XCTAssertEqual(
            items.map(\.assistantPresentation),
            [.complete, .thinkingOnly, .answerOnly, .complete]
        )
        XCTAssertFalse(items[1].showsAssistantAvatar)
        XCTAssertFalse(items[2].showsAssistantAvatar)
    }

    func testAgentTimelineKeepsEachToolCallInOrder() {
        let user = StoredMessage(role: "user", content: "Inspect")
        let assistant = StoredMessage(role: "assistant", content: "Done")
        let tools = [
            "list_files", "read_file", "read_file", "edit_file", "write_file",
        ].map { name in
            let message = StoredMessage(role: "tool", content: name)
            message.toolName = name
            return message
        }

        let items = ConversationTimeline.items(from: [user, assistant] + tools)
        let groups = items.filter { !$0.toolMessages.isEmpty }

        XCTAssertEqual(groups.map(\.toolMessages.count), [1, 1, 1, 1, 1])
    }

    func testTimelineTurnsPreservePrefixRecordsAndCompleteOrderedRows() {
        let prefix = StoredMessage(role: "assistant", content: "Older standalone answer")
        let firstUser = StoredMessage(role: "user", content: "Inspect and edit")
        let firstAnswer = StoredMessage(
            role: "assistant",
            content: "<think>Inspect first.</think>All changes are explained."
        )
        firstAnswer.totalDurationSeconds = 12
        let read = StoredMessage(role: "tool", content: "Complete read result")
        read.toolName = "read_file"
        let edit = StoredMessage(role: "tool", content: "Complete edit result")
        edit.toolName = "edit_file"
        let write = StoredMessage(role: "tool", content: "Complete write result")
        write.toolName = "write_file"
        let secondUser = StoredMessage(role: "user", content: "Follow-up question")
        let secondAnswer = StoredMessage(role: "assistant", content: "Complete follow-up answer")
        let messages = [prefix, firstUser, firstAnswer, read, edit, write, secondUser, secondAnswer]
        let originalContent = messages.map(\.content)

        let turns = ConversationTimeline.turns(from: messages)

        XCTAssertEqual(turns.map(\.id), [prefix, firstUser, secondUser].map(ObjectIdentifier.init))
        XCTAssertEqual(turns.map { $0.items.count }, [1, 6, 2])
        let flattened = turns.flatMap(\.items)
        XCTAssertEqual(flattened.map { ObjectIdentifier($0.message) }, [
            prefix, firstUser, firstAnswer, firstAnswer, read, edit, write, secondUser, secondAnswer,
        ].map(ObjectIdentifier.init))
        XCTAssertEqual(flattened.map(\.assistantPresentation), [
            .complete, .complete, .thinkingOnly, .answerOnly,
            .complete, .complete, .complete, .complete, .complete,
        ])
        XCTAssertEqual(turns[1].items[4].toolMessages.map(ObjectIdentifier.init), [ObjectIdentifier(edit)])
        XCTAssertEqual(turns[1].items[5].toolMessages.map(ObjectIdentifier.init), [ObjectIdentifier(write)])
        XCTAssertTrue(turns[1].items[0].runDurationMessage === firstAnswer)
        XCTAssertEqual(ConversationTimeline.items(from: messages).map(\.id), flattened.map(\.id))
        XCTAssertEqual(messages.map(\.content), originalContent)
    }

    func testTimelineTurnIdentitySurvivesStreamingToolInsertionAndNewTurn() throws {
        let user = StoredMessage(role: "user", content: "Inspect the project")
        let assistant = StoredMessage(role: "assistant", content: "Starting")
        let initial = try XCTUnwrap(ConversationTimeline.turns(from: [user, assistant]).first)

        assistant.content = "<think>Inspect the source.</think>Source inspected."
        let read = StoredMessage(role: "tool", content: "Complete source")
        read.toolName = "read_file"
        let withRead = try XCTUnwrap(ConversationTimeline.turns(from: [user, assistant, read]).first)
        XCTAssertEqual(withRead.id, initial.id)
        XCTAssertEqual(withRead.id, ObjectIdentifier(user))
        XCTAssertEqual(withRead.items.map(\.message.role), ["user", "assistant", "assistant", "tool"])

        let nextUser = StoredMessage(role: "user", content: "Explain the result")
        let nextAssistant = StoredMessage(role: "assistant", content: "The complete explanation")
        let turns = ConversationTimeline.turns(from: [user, assistant, read, nextUser, nextAssistant])
        XCTAssertEqual(turns.map(\.id), [initial.id, ObjectIdentifier(nextUser)])
        XCTAssertEqual(turns[0].items.map(\.id), withRead.items.map(\.id))
        XCTAssertEqual(turns[1].items.map { ObjectIdentifier($0.message) },
                       [nextUser, nextAssistant].map(ObjectIdentifier.init))
    }

    func testLegacyCouncilChildReadsAreHiddenOnlyWithDurableRoleEvidence() {
        let parent = AgentRunRecord(
            kind: "agent",
            goal: "Review architecture"
        )
        let parentExecutionID = UUID()
        XCTAssertNotEqual(parent.id, parentExecutionID)
        var parentState = AgentRuntime.AgentState(
            id: parentExecutionID,
            task: parent.goal
        )
        parentState.councilConfiguration = CouncilConfiguration()
        parent.runtimeState = parentState

        let rawResult = AgentRuntime.ToolResult(
            callID: UUID(),
            toolName: "read_file",
            content: "verified child evidence",
            error: nil,
            startedAt: Date(timeIntervalSince1970: 12),
            finishedAt: Date(timeIntervalSince1970: 14),
            attempt: 1,
            wasTruncated: false,
            outcomeKind: .succeeded
        )
        let durableResult = AgentRuntime.ToolResult(
            callID: rawResult.callID,
            toolName: rawResult.toolName,
            content: AgentContextEngine.modelObservation(for: rawResult),
            error: nil,
            startedAt: rawResult.startedAt,
            finishedAt: rawResult.finishedAt,
            attempt: 1,
            wasTruncated: false,
            outcomeKind: .succeeded
        )
        let child = AgentRunRecord(
            parentRunIdentifier: parentExecutionID,
            kind: "subagent",
            goal: """
                Council question:
                Review architecture

                Develop an independent recommendation for the chair.
                """
        )
        var childState = AgentRuntime.AgentState(task: child.goal)
        childState.toolHistory = [durableResult]
        child.runtimeState = childState
        child.createdAt = Date(timeIntervalSince1970: 10)
        child.updatedAt = Date(timeIntervalSince1970: 20)

        let user = StoredMessage(
            role: "user",
            content: "Review architecture",
            timestamp: Date(timeIntervalSince1970: 1)
        )
        let legacyChildRead = StoredMessage(
            role: "tool",
            content: rawResult.content,
            timestamp: Date(timeIntervalSince1970: 13)
        )
        legacyChildRead.toolName = "read_file"
        legacyChildRead.toolRunIdentifier = parentExecutionID.uuidString.lowercased()
        legacyChildRead.toolOutcomeKindStorage =
            AgentRuntime.ToolOutcomeKind.succeeded.rawValue
        let legacyUnstampedChildRead = StoredMessage(
            role: "tool",
            content: rawResult.content,
            timestamp: Date(timeIntervalSince1970: 13)
        )
        legacyUnstampedChildRead.toolName = "read_file"
        legacyUnstampedChildRead.toolOutcomeKindStorage =
            AgentRuntime.ToolOutcomeKind.succeeded.rawValue
        let unrelatedRunRead = StoredMessage(
            role: "tool",
            content: rawResult.content,
            timestamp: Date(timeIntervalSince1970: 13)
        )
        unrelatedRunRead.toolName = "read_file"
        unrelatedRunRead.toolRunIdentifier = UUID().uuidString.lowercased()
        unrelatedRunRead.toolOutcomeKindStorage =
            AgentRuntime.ToolOutcomeKind.succeeded.rawValue
        let unmatchedRead = StoredMessage(
            role: "tool",
            content: "different evidence",
            timestamp: Date(timeIntervalSince1970: 13)
        )
        unmatchedRead.toolName = "read_file"
        unmatchedRead.toolOutcomeKindStorage =
            AgentRuntime.ToolOutcomeKind.succeeded.rawValue
        let ordinaryParentRead = StoredMessage(
            role: "tool",
            content: rawResult.content,
            timestamp: Date(timeIntervalSince1970: 30)
        )
        ordinaryParentRead.toolName = "read_file"
        ordinaryParentRead.toolOutcomeKindStorage =
            AgentRuntime.ToolOutcomeKind.succeeded.rawValue
        let final = StoredMessage(
            role: "assistant",
            content: "Chair answer",
            timestamp: Date(timeIntervalSince1970: 40)
        )
        let messages = [
            user, legacyChildRead, legacyUnstampedChildRead,
            unrelatedRunRead, unmatchedRead,
            ordinaryParentRead, final,
        ]

        let items = ConversationTimeline.items(
            from: messages,
            runRecords: [parent, child]
        )
        let visible = Set(items.map { ObjectIdentifier($0.message) })

        XCTAssertFalse(visible.contains(ObjectIdentifier(legacyChildRead)))
        XCTAssertFalse(
            visible.contains(ObjectIdentifier(legacyUnstampedChildRead))
        )
        XCTAssertTrue(visible.contains(ObjectIdentifier(unrelatedRunRead)))
        XCTAssertTrue(visible.contains(ObjectIdentifier(unmatchedRead)))
        XCTAssertTrue(visible.contains(ObjectIdentifier(ordinaryParentRead)))
        XCTAssertEqual(legacyChildRead.content, "verified child evidence")
        XCTAssertEqual(messages.count, 7, "Presentation must not delete evidence")
    }

    func testLegacyCouncilChildPolicyFailsClosedWithoutCouncilParent() {
        let child = AgentRunRecord(
            kind: "subagent",
            goal: "Council question:\nQ\n\nDevelop an independent recommendation for the chair."
        )
        let card = StoredMessage(
            role: "tool",
            content: "evidence",
            timestamp: child.createdAt
        )
        card.toolName = "read_file"

        XCTAssertTrue(
            LegacyCouncilChildToolPresentationPolicy
                .hiddenMessageIdentities(
                    messages: [card],
                    runRecords: [child]
                )
                .isEmpty
        )
    }

    func testCouncilAttachmentPresentationIsExplicitAndClearsOnEntry() {
        XCTAssertFalse(
            PromptAttachmentPresentationPolicy
                .allowsAttachments(isCouncil: true)
        )
        XCTAssertTrue(
            PromptAttachmentPresentationPolicy
                .allowsAttachments(isCouncil: false)
        )
        XCTAssertTrue(
            PromptAttachmentPresentationPolicy.shouldClearPendingAttachments(
                wasAllowed: true,
                isAllowed: false
            )
        )
        XCTAssertFalse(
            PromptAttachmentPresentationPolicy.shouldClearPendingAttachments(
                wasAllowed: false,
                isAllowed: false
            )
        )
        XCTAssertEqual(
            PromptAttachmentPresentationPolicy.help(
                isAllowed: false,
                supportsImages: true,
                supportsVideo: true
            ),
            PromptAttachmentPresentationPolicy.councilUnavailableHelp
        )
        XCTAssertTrue(
            PromptAttachmentPresentationPolicy.councilUnavailableHelp
                .contains("not available in Council")
        )
    }

    func testVideoAttachmentHelpDisclosesBoundedSamplingWithoutPromisingFullFrameRate() {
        let notice = PromptAttachmentPresentationPolicy.videoSamplingHelp
        XCTAssertTrue(notice.contains("sampled frames"))
        XCTAssertTrue(notice.contains("Brief events may be missed"))
        XCTAssertTrue(PromptAttachmentPresentationPolicy.help(
            isAllowed: true, supportsImages: true, supportsVideo: true
        ).contains(notice))
        XCTAssertFalse(PromptAttachmentPresentationPolicy.help(
            isAllowed: true, supportsImages: true, supportsVideo: false
        ).contains(notice))
        XCTAssertEqual(PromptAttachmentPresentationPolicy.help(
            isAllowed: false, supportsImages: true, supportsVideo: true
        ), PromptAttachmentPresentationPolicy.councilUnavailableHelp)
    }

    func testOrdinaryChatKeepsOneAssistantCard() {
        let user = StoredMessage(role: "user", content: "Hello")
        let assistant = StoredMessage(role: "assistant", content: "Hi")

        let items = ConversationTimeline.items(from: [user, assistant])

        XCTAssertEqual(items.count, 2)
        XCTAssertEqual(items.last?.assistantPresentation, .complete)
    }

    func testRepeatedImplicitThinkingBlocksLeaveOnlyTheFinalAnswer() {
        let parsed = ThinkingParser.parse(
            "First pass</think>Second pass</think>## Final answer"
        )

        XCTAssertEqual(parsed.thinking, "First pass\n\nSecond pass")
        XCTAssertEqual(parsed.answer, "## Final answer")
        XCTAssertTrue(parsed.isThinkingFinished)
    }

    func testRepeatedImplicitThinkingBlocksNormalizeBoundaryWhitespace() {
        let parsed = ThinkingParser.parse(
            "<think>First pass\n</think>\n\nSecond pass\n</think>\n\n## Final answer"
        )

        XCTAssertEqual(parsed.thinking, "First pass\n\nSecond pass")
        XCTAssertEqual(parsed.answer, "## Final answer")
        XCTAssertTrue(parsed.isThinkingFinished)
    }

    func testThinkingBoundaryNormalizationPreservesInternalParagraphs() {
        let parsed = ThinkingParser.parse(
            "<think>First paragraph\n\nSecond paragraph\n</think>\nAnswer"
        )

        XCTAssertEqual(parsed.thinking, "First paragraph\n\nSecond paragraph")
        XCTAssertEqual(parsed.answer, "Answer")
    }

    func testDiscoveredModelExposesTheScannedContextLength() {
        let inspection = ModelPackageInspection(
            canonicalURL: URL(fileURLWithPath: "/tmp/llmini-context-model", isDirectory: true),
            format: .mlxSafetensors,
            architecture: "qwen3",
            kind: .llm,
            capabilities: inspect(
                #"{"model_type":"qwen3","max_position_embeddings":262144}"#
            ).capabilities,
            weightLayout: .single("model.safetensors"),
            sizeBytes: 1,
            incompatibilities: [],
            preOpensThinking: false,
            directEntryCount: 1,
            isModelPackage: true
        )

        XCTAssertEqual(DiscoveredModel(inspection: inspection).contextLength, 262_144)
    }

    @MainActor
    func testQwen35UsesFullHistoryForToolResultContinuation() {
        XCTAssertTrue(LLMEngine.requiresFullHistoryToolContinuation(
            architecture: "qwen3_5",
            isGGUF: false
        ))
        XCTAssertFalse(LLMEngine.requiresFullHistoryToolContinuation(
            architecture: "qwen3",
            isGGUF: false
        ))
        XCTAssertFalse(LLMEngine.requiresFullHistoryToolContinuation(
            architecture: "qwen3_5",
            isGGUF: true
        ))
    }

    func testQwenContinuationReusesAStablePrefixAndInvalidatesDeliberately() {
        let fingerprint = QwenStructuredContinuationPolicy.Fingerprint(
            system: "You are LLMmini.",
            toolsSignature: "read_file,write_file",
            thinkingEnabled: true,
            reasoningStrength: .high
        )
        let first = Array(0..<10_000)
        let firstPlan = QwenStructuredContinuationPolicy.plan(
            cachedPromptTokens: [],
            promptTokens: first,
            cachedFingerprint: nil,
            fingerprint: fingerprint
        )
        XCTAssertFalse(firstPlan.reusesPrefix)
        XCTAssertEqual(firstPlan.newlyEvaluatedTokens, 10_000)
        XCTAssertEqual(firstPlan.invalidationReason, "cold start")

        var continued = first
        continued.append(contentsOf: [10_000, 10_001, 10_002])
        let reuse = QwenStructuredContinuationPolicy.plan(
            cachedPromptTokens: first,
            promptTokens: continued,
            cachedFingerprint: fingerprint,
            fingerprint: fingerprint
        )
        XCTAssertTrue(reuse.reusesPrefix)
        XCTAssertEqual(reuse.reusedPrefixTokens, 10_000)
        XCTAssertEqual(reuse.newlyEvaluatedTokens, 3)
        XCTAssertNil(reuse.invalidationReason)
        XCTAssertLessThan(
            reuse.newlyEvaluatedTokens,
            10_000,
            "a late tool pass on a 10k-token transcript must not re-evaluate the prefix"
        )

        let toolsChanged = QwenStructuredContinuationPolicy.plan(
            cachedPromptTokens: first,
            promptTokens: continued,
            cachedFingerprint: fingerprint,
            fingerprint: QwenStructuredContinuationPolicy.Fingerprint(
                system: fingerprint.system,
                toolsSignature: "read_file",
                thinkingEnabled: fingerprint.thinkingEnabled,
                reasoningStrength: fingerprint.reasoningStrength
            )
        )
        XCTAssertFalse(toolsChanged.reusesPrefix)
        XCTAssertEqual(toolsChanged.invalidationReason, "tools changed")
        XCTAssertEqual(toolsChanged.newlyEvaluatedTokens, continued.count)

        let systemChanged = QwenStructuredContinuationPolicy.plan(
            cachedPromptTokens: first,
            promptTokens: continued,
            cachedFingerprint: fingerprint,
            fingerprint: QwenStructuredContinuationPolicy.Fingerprint(
                system: "You are LLMmini. Today's date is tomorrow.",
                toolsSignature: fingerprint.toolsSignature,
                thinkingEnabled: fingerprint.thinkingEnabled,
                reasoningStrength: fingerprint.reasoningStrength
            )
        )
        XCTAssertEqual(systemChanged.invalidationReason, "system instructions changed")

        let diverged = QwenStructuredContinuationPolicy.plan(
            cachedPromptTokens: first,
            promptTokens: [99] + Array(first.dropFirst()),
            cachedFingerprint: fingerprint,
            fingerprint: fingerprint
        )
        XCTAssertEqual(diverged.invalidationReason, "prefix diverged")
        XCTAssertEqual(diverged.newlyEvaluatedTokens, 10_000)
    }

    func testMLXPromptSuffixPreservesTextAndVisionTokenRank() throws {
        XCTAssertEqual(
            try MLXPromptTokenShapePolicy.reconstructedShape(
                preparedShape: [4_096],
                suffixTokenCount: 2_049
            ),
            [2_049]
        )
        XCTAssertEqual(
            try MLXPromptTokenShapePolicy.reconstructedShape(
                preparedShape: [1, 4_096],
                suffixTokenCount: 2_049
            ),
            [1, 2_049]
        )
        XCTAssertThrowsError(
            try MLXPromptTokenShapePolicy.reconstructedShape(
                preparedShape: [4_096],
                suffixTokenCount: 0
            )
        )

        // Reproduce MLXLLM's default 2,048-token chunk step. A text prompt
        // reconstructed as rank one leaves one token; Build 153 forced rank
        // two and sliced the one-element batch axis down to an empty tensor.
        let textShape = try MLXPromptTokenShapePolicy.reconstructedShape(
            preparedShape: [2_049],
            suffixTokenCount: 2_049
        )
        let textTokens = MLXArray(
            Array(repeating: Int32(1), count: 2_049)
        ).reshaped(textShape)
        XCTAssertEqual(textTokens[2_048...].size, 1)
    }

    /// Query chunks of 1,024 or more at head dimension 256 fail on M5 with the pinned MLX.
    func testQwen4MoEPrefillNeverExceeds512QueriesPerForward() {
        XCTAssertEqual(MLXPromptSafetyPolicy.incrementalPrefillStepTokens(architecture: "qwen4_moe", isGGUF: false), 512)
        XCTAssertNil(MLXPromptSafetyPolicy.incrementalPrefillStepTokens(architecture: "qwen4_moe", isGGUF: true))
        XCTAssertEqual(MLXPromptSafetyPolicy.iteratorPrefillStepTokens(admitted: 1_024, configured: 512), 512)
        XCTAssertEqual(MLXPromptSafetyPolicy.iteratorPrefillStepTokens(admitted: 300, configured: 512), 300)
        XCTAssertEqual(MLXPromptSafetyPolicy.iteratorPrefillStepTokens(admitted: 1_024, configured: nil), 1_024)
    }

    func testQwen4MoERunsWithoutARollingWindowAndOtherModelsKeepIt() {
        let thread = ChatThread()
        thread.kvCacheMode = .rollingWindow
        let requested = GenerationPolicy.parameters(for: ChatGenerationSettings(thread: thread))
        XCTAssertNotNil(requested.maxKVSize)
        let qwen4 = MLXPromptSafetyPolicy.runtimeParameters(requested, architecture: "qwen4_moe", isGGUF: false)
        XCTAssertNil(qwen4.maxKVSize)
        XCTAssertEqual(qwen4.prefillStepSize, 512)
        XCTAssertEqual(qwen4.temperature, requested.temperature)
        let other = MLXPromptSafetyPolicy.runtimeParameters(requested, architecture: "qwen3_5", isGGUF: false)
        XCTAssertEqual(other.maxKVSize, requested.maxKVSize)
        XCTAssertEqual(other.prefillStepSize, 2_048)
    }

    /// Qwen4's sparse attention needs a floating-point cache: a KV compression
    /// request is dropped for it as a rolling window is; other models keep it.
    func testQwen4IgnoresKVCompressionAndOtherModelsKeepIt() {
        for mode in [KVCacheMode.quantized8Bit, .quantized4Bit] {
            let thread = ChatThread()
            thread.kvCacheMode = mode
            var requested = GenerationPolicy.parameters(for: ChatGenerationSettings(thread: thread))
            requested.kvScheme = mode == .quantized8Bit ? "affine8" : "affine4"
            XCTAssertNotNil(requested.kvBits)
            for architecture in ["qwen4_moe", "qwen4_moe_text", "qwen4_exp"] {
                XCTAssertTrue(MLXPromptSafetyPolicy.keepsUnquantizedKVCache(architecture: architecture))
                let qwen4 = MLXPromptSafetyPolicy.runtimeParameters(requested, architecture: architecture, isGGUF: false)
                XCTAssertNil(qwen4.kvBits, architecture)
                XCTAssertNil(qwen4.kvScheme, architecture)
                XCTAssertEqual(qwen4.temperature, requested.temperature)
            }
            for architecture in ["qwen3_5", "qwen3_5_moe", "gemma4_text", "qwen4exp"] {
                XCTAssertFalse(MLXPromptSafetyPolicy.keepsUnquantizedKVCache(architecture: architecture))
                let other = MLXPromptSafetyPolicy.runtimeParameters(requested, architecture: architecture, isGGUF: false)
                XCTAssertEqual(other.kvBits, requested.kvBits, architecture)
                XCTAssertEqual(other.kvScheme, requested.kvScheme, architecture)
                XCTAssertNotNil(other.kvScheme, architecture)
                XCTAssertEqual(other.kvGroupSize, requested.kvGroupSize, architecture)
            }
        }
        XCTAssertFalse(MLXPromptSafetyPolicy.keepsUnquantizedKVCache(architecture: nil))
    }

    /// A Qwen4 table read that failed during decoding ends the pass with the
    /// error instead of its completion; a healthy pass completes unchanged.
    @MainActor
    func testUnreadableDiskBackedParametersEndThePassWithoutCompletingIt() async throws {
        func pass() -> AsyncThrowingStream<Generation, Error> {
            AsyncThrowingStream { continuation in
                continuation.yield(.chunk("4"))
                continuation.yield(.info(GenerateCompletionInfo(promptTokenCount: 8, generationTokenCount: 1,
                                                                promptTime: 0.01, generationTime: 0.01)))
                continuation.finish()
            }
        }
        struct ReadFailure: Error {}
        var failures = 0
        var chunks: [String] = [], completed = false
        do {
            for try await item in LLMEngine.checkingDiskBackedParameters(pass(), check: { throw ReadFailure() },
                                                                       failed: { failures += 1 }) {
                if case .chunk(let text) = item { chunks.append(text) }
                if case .info = item { completed = true }
            }
            XCTFail("The pass must end with the read failure")
        } catch {
            XCTAssertEqual(error as? MLXDiskBackedParametersError, .unreadable)
            XCTAssertEqual(error.localizedDescription, String(localized: "The model's files could not be read while it was answering, for example because their disk was disconnected. This answer is incomplete. Load the model again to continue."))
        }
        XCTAssertEqual(chunks, ["4"])
        XCTAssertFalse(completed)
        XCTAssertEqual(failures, 1)

        var items = 0, healthyCompleted = false
        for try await item in LLMEngine.checkingDiskBackedParameters(pass(), check: {}, failed: { failures += 1 }) {
            items += 1
            if case .info = item { healthyCompleted = true }
        }
        XCTAssertEqual(items, 2)
        XCTAssertTrue(healthyCompleted)
        XCTAssertEqual(failures, 1)
    }

    func testMLXSynchronousShapeFailureThrowsInsteadOfTerminatingProcess() {
        XCTAssertThrowsError(
            try MLX.withError {
                MLXArray([Int32]()).reshaped([1, 0, -1])
            }
        )
    }

    func testQwen35UsesIncrementalPrefillWithoutTheRejected8KCeiling() {
        XCTAssertEqual(
            MLXPromptSafetyPolicy.incrementalPrefillStepTokens(
                architecture: "qwen3_5",
                isGGUF: false
            ),
            2_048
        )
        let limit = MLXPromptSafetyPolicy.maximumPrefillTokens(
            architecture: "qwen3_5",
            modelKind: .vlm,
            isGGUF: false
        )
        XCTAssertNil(limit)
        XCTAssertNil(MLXPromptSafetyPolicy.incrementalPrefillStepTokens(
            architecture: "qwen3_5",
            isGGUF: true
        ))
        XCTAssertNil(MLXPromptSafetyPolicy.maximumPrefillTokens(
            architecture: "qwen3_5",
            modelKind: .vlm,
            isGGUF: true
        ))
        XCTAssertNil(MLXPromptSafetyPolicy.maximumPrefillTokens(
            architecture: "qwen3",
            modelKind: .vlm,
            isGGUF: false
        ))
        XCTAssertNil(MLXPromptSafetyPolicy.maximumPrefillTokens(
            architecture: "qwen3_5",
            modelKind: .llm,
            isGGUF: false
        ))
    }





    func testCanonicalRecoveryNeverDropsCouncilReceiptInMLXOrGGUF() throws {
        var state = AgentRuntime.AgentState(task: "Choose the safest design")
        let councilCall = AgentRuntime.ToolCall(
            name: CouncilToolProvider.toolName,
            arguments: ["question": .string(state.task)]
        )
        let chairTail = "CHAIR-VERDICT-IS-PROTECTED"
        let councilContent = "Expert\n"
            + String(repeating: "E", count: 1_900)
            + "\nCritic\n"
            + String(repeating: "C", count: 1_900)
            + "\nChair\n"
            + String(repeating: "H", count: 1_900)
            + "\n" + chairTail
        let now = Date()
        var context = state.contextState
        context.prepare(councilCall)
        context.record(.init(
            callID: councilCall.id,
            toolName: councilCall.name,
            content: councilContent,
            error: nil,
            startedAt: now,
            finishedAt: now,
            attempt: 1,
            wasTruncated: false,
            outcomeKind: .succeeded
        ))
        state.councilReviewReceiptStorage = context.exchanges.last
        for index in 0..<4 {
            let call = AgentRuntime.ToolCall(
                name: "read_file",
                arguments: ["path": .string("Sources/Later\(index).swift")]
            )
            context.prepare(call)
            context.record(.init(
                callID: call.id,
                toolName: call.name,
                content: String(repeating: "later-\(index) ", count: 1_000),
                error: nil,
                startedAt: now,
                finishedAt: now,
                attempt: 1,
                wasTruncated: false,
                outcomeKind: .succeeded
            ))
        }
        state.contextState = context

        let mlx = MLXFullHistoryTranscriptPolicy.boundedCanonicalMessages(
            from: state,
            backoffLevel: 2
        )
        XCTAssertTrue(mlx.contains {
            $0.role == .tool && $0.content.contains(chairTail)
        })

        let gguf = try GGUFAgentTranscriptPolicy.boundedCanonicalMessages(
            from: state,
            backoffLevel: 2
        )
        let ggufCouncil = try XCTUnwrap(gguf.first {
            $0.role == "tool" && $0.name == CouncilToolProvider.toolName
        })
        XCTAssertTrue(ggufCouncil.content.contains(chairTail))
        XCTAssertNotEqual(
            ggufCouncil.content,
            MLXFullHistoryTranscriptPolicy.droppedObservationMarker
        )
    }

    func testInterruptedToolCallsRemainVisibleInBothRecoveryTranscripts() throws {
        var state = AgentRuntime.AgentState(task: "Inspect the project")
        var context = state.contextState
        let pendingRead = AgentRuntime.ToolCall(
            name: "read_file",
            arguments: ["path": .string("README.md")]
        )
        context.prepare(pendingRead)
        state.contextState = context

        let mlx = MLXFullHistoryTranscriptPolicy.canonicalMessages(from: state)
        XCTAssertEqual(mlx.filter { $0.role == .assistant }.count, 1)
        XCTAssertEqual(mlx.filter { $0.role == .tool }.count, 1)
        XCTAssertTrue(mlx.last?.content.contains("outcome=unknown") == true)
        XCTAssertTrue(mlx.last?.content.contains("may repeat") == true)

        let gguf = try GGUFAgentTranscriptPolicy.canonicalMessages(from: state)
        XCTAssertEqual(gguf.filter { $0.role == "assistant" }.count, 1)
        XCTAssertEqual(gguf.filter { $0.role == "tool" }.count, 1)
        XCTAssertTrue(gguf.last?.content.contains("outcome=unknown") == true)
        XCTAssertTrue(gguf.last?.content.contains("may repeat") == true)
    }

    func testInterruptedSideEffectFailsClosedInsteadOfBeingReplayable() {
        var readState = AgentRuntime.AgentState(task: "Inspect")
        var readContext = readState.contextState
        readContext.prepare(.init(name: "search_code"))
        readState.contextState = readContext
        XCTAssertNil(
            AgentRuntime.InterruptedToolCallPolicy
                .firstUnknownSideEffect(in: readState)
        )

        var commandState = AgentRuntime.AgentState(task: "Run tests")
        var commandContext = commandState.contextState
        commandContext.prepare(.init(
            name: "run_project_command",
            arguments: ["action": .string("test")]
        ))
        commandState.contextState = commandContext
        let pending = AgentRuntime.InterruptedToolCallPolicy
            .firstUnknownSideEffect(in: commandState)
        XCTAssertEqual(pending?.call.name, "run_project_command")
        XCTAssertTrue(
            pending.map {
                AgentRuntime.InterruptedToolCallPolicy
                    .manualReviewMessage(for: $0)
            }?.contains("Resume is disabled") == true
        )
    }

    func testContextMeterUsesDesignThresholdsAndAlwaysShowsTotalSlot() {
        let normalAtSixtyPercent = ContextMeterPresentation(
            usedTokens: 600,
            contextLimit: 1_000
        )
        let warningPastSixtyPercent = ContextMeterPresentation(
            usedTokens: 601,
            contextLimit: 1_000
        )
        let warningAtEightyFivePercent = ContextMeterPresentation(
            usedTokens: 850,
            contextLimit: 1_000
        )
        let criticalPastEightyFivePercent = ContextMeterPresentation(
            usedTokens: 851,
            contextLimit: 1_000
        )
        let unknownLimit = ContextMeterPresentation(
            usedTokens: 5_200,
            contextLimit: nil
        )

        XCTAssertEqual(normalAtSixtyPercent.severity, .normal)
        XCTAssertEqual(warningPastSixtyPercent.severity, .warning)
        XCTAssertEqual(warningAtEightyFivePercent.severity, .warning)
        XCTAssertEqual(criticalPastEightyFivePercent.severity, .critical)
        XCTAssertEqual(
            ContextMeterPresentation(usedTokens: 5_200, contextLimit: 262_100).label,
            "5.2K / 262.1K"
        )
        XCTAssertEqual(unknownLimit.label, "5.2K / —")
        XCTAssertEqual(unknownLimit.severity, .unavailable)
        XCTAssertNil(unknownLimit.progress)
        XCTAssertEqual(
            try XCTUnwrap(criticalPastEightyFivePercent.progress),
            0.851,
            accuracy: 0.000_001
        )
        XCTAssertEqual(
            ContextMeterPresentation(usedTokens: 2_000, contextLimit: 1_000).progress,
            1
        )
    }

    func testCompactionHistoryPresentationIsNewestFirstWithStableTies() throws {
        let older = ContextCompactionRecord(
            sourceThroughTimestamp: .distantPast,
            summary: "Older snapshot",
            inputTokenEstimate: 900,
            outputTokenCount: 90
        )
        older.id = try XCTUnwrap(UUID(
            uuidString: "00000000-0000-0000-0000-000000000003"
        ))
        older.createdAt = Date(timeIntervalSince1970: 100)

        let tiedSecond = ContextCompactionRecord(
            sourceThroughTimestamp: .distantPast,
            summary: "Second stable tie",
            inputTokenEstimate: 1_200,
            outputTokenCount: 120
        )
        tiedSecond.id = try XCTUnwrap(UUID(
            uuidString: "00000000-0000-0000-0000-000000000002"
        ))
        tiedSecond.createdAt = Date(timeIntervalSince1970: 200)

        let tiedFirst = ContextCompactionRecord(
            sourceThroughTimestamp: .distantPast,
            summary: "First stable tie",
            inputTokenEstimate: 1_100,
            outputTokenCount: 110
        )
        tiedFirst.id = try XCTUnwrap(UUID(
            uuidString: "00000000-0000-0000-0000-000000000001"
        ))
        tiedFirst.createdAt = tiedSecond.createdAt

        let items = ContextCompactionHistoryPresentation.items(
            from: [older, tiedSecond, tiedFirst]
        )

        XCTAssertEqual(items.map(\.id), [tiedFirst.id, tiedSecond.id, older.id])
        XCTAssertEqual(items.first?.tokenCaption, String(localized: "\(1100) → \(110) tokens"))
    }

    func testCompactionHistoryPresentationBoundsSummaryAndRecordCount() {
        let oversized = String(
            repeating: "x",
            count: ContextCompactionHistoryPresentation.maximumSummaryCharacters + 10
        )
        let bounded = ContextCompactionHistoryPresentation.boundedSummary(
            "  \(oversized)  "
        )

        XCTAssertEqual(
            bounded.count,
            ContextCompactionHistoryPresentation.maximumSummaryCharacters
        )
        XCTAssertTrue(bounded.hasSuffix("…"))
        XCTAssertEqual(
            ContextCompactionHistoryPresentation.boundedSummary("  \n  "),
            "No summary available."
        )

        let records = (0..<(ContextCompactionHistoryPresentation.maximumDisplayedRecords + 3))
            .map { index in
                let record = ContextCompactionRecord(
                    sourceThroughTimestamp: .distantPast,
                    summary: "Snapshot \(index)",
                    inputTokenEstimate: index,
                    outputTokenCount: index
                )
                record.createdAt = Date(timeIntervalSince1970: TimeInterval(index))
                return record
            }
        let items = ContextCompactionHistoryPresentation.items(from: records)

        XCTAssertEqual(
            items.count,
            ContextCompactionHistoryPresentation.maximumDisplayedRecords
        )
        XCTAssertEqual(items.first?.createdAt, records.last?.createdAt)
    }

    /// A Chat reply's thought is not sent with the next message, so the meter
    /// leaves it out when the reply ends: the figure between turns only grows
    /// with the conversation, instead of dropping when the next turn starts.
    func testContextMeterLeavesOutAFinishedRepliesThoughtSoTurnsNeverDrop() {
        // Request, generated tokens (thought + answer), thought, next request.
        let turns = [(500, 2_000, 1_900, 640), (640, 2_600, 2_200, 1_100), (1_100, 120, 50, nil as Int?)]
        var previousCarried = 0
        for (prompt, generated, thought, nextPrompt) in turns {
            XCTAssertGreaterThanOrEqual(prompt, previousCarried, "a new turn never starts below the last figure")
            let live = ContextMeterPresentation.updatedTokenCount(current: prompt, promptTokenCount: 0,
                                                                  generationTokenCount: generated)
            let carried = ContextMeterPresentation.carriedTokenCount(completed: live, reasoningTokens: thought)
            XCTAssertEqual(carried, prompt + generated - thought)
            if let nextPrompt { XCTAssertLessThanOrEqual(carried, nextPrompt) }
            previousCarried = carried
        }
        XCTAssertEqual(ContextMeterPresentation.carriedTokenCount(completed: 900, reasoningTokens: nil), 900)
        XCTAssertEqual(ContextMeterPresentation.carriedTokenCount(completed: 900, reasoningTokens: 0), 900)
        XCTAssertEqual(ContextMeterPresentation.carriedTokenCount(completed: 100, reasoningTokens: 400), 0)
        XCTAssertEqual(ContextMeterPresentation.carriedTokenCount(completed: 100, reasoningTokens: -5), 100)
        XCTAssertEqual(ContextMeterPresentation.carriedTokenCount(completed: Int.max, reasoningTokens: Int.max), 0)

        let note = String(localized: "The reasoning of a finished reply is not sent again, so it leaves the count when the reply ends.")
        let chat = ContextMeterPresentation(usedTokens: 1_040, contextLimit: 16_384, leavesOutEarlierReasoning: true)
        XCTAssertTrue(chat.composerHelp.hasSuffix(note))
        XCTAssertEqual(chat.composerLabel, "1.0K / 16K")
        XCTAssertFalse(ContextMeterPresentation(usedTokens: 1_040, contextLimit: 16_384).composerHelp.contains(note))
        XCTAssertFalse(ContextMeterPresentation(usedTokens: 0, contextLimit: 16_384, leavesOutEarlierReasoning: true)
            .composerHelp.contains(note))
    }

    func testContextMeterTokenUpdatesAreSafeForFreshAndMalformedCounters() {
        // A persistent MLX ChatSession adds only the new prompt/output tokens,
        // while GGUF and agent runs re-prefill their complete history. The
        // latter must replace the old reading rather than double-count it.
        let persistentStart = ContextMeterPresentation.startingTokenCount(
            current: 200,
            source: .persistentPromptCache
        )
        let rebuiltStart = ContextMeterPresentation.startingTokenCount(
            current: 200,
            source: .rebuiltFullHistory
        )
        XCTAssertEqual(
            ContextMeterPresentation.updatedTokenCount(
                current: persistentStart,
                promptTokenCount: 30,
                generationTokenCount: 10
            ),
            240
        )
        XCTAssertEqual(
            ContextMeterPresentation.updatedTokenCount(
                current: rebuiltStart,
                promptTokenCount: 230,
                generationTokenCount: 10
            ),
            240
        )
        XCTAssertEqual(
            ContextMeterPresentation.updatedTokenCount(
                current: 100,
                promptTokenCount: 20,
                generationTokenCount: 5
            ),
            125
        )
        XCTAssertEqual(
            ContextMeterPresentation.updatedTokenCount(
                current: -10,
                promptTokenCount: -5,
                generationTokenCount: 8
            ),
            8
        )
        XCTAssertEqual(
            ContextMeterPresentation.updatedTokenCount(
                current: Int.max,
                promptTokenCount: 1,
                generationTokenCount: 1
            ),
            Int.max
        )
    }

    func testContextMeterUpdatesLiveThenReconcilesToExactRuntimeCounts() {
        var meter = ContextMeterLiveAccumulator(
            currentTokens: 120,
            firstPromptAlreadyIncluded: true
        )

        XCTAssertEqual(meter.recordGeneratedUnit(), 121)
        XCTAssertEqual(meter.recordGeneratedUnit(), 122)
        XCTAssertEqual(
            meter.recordCompletion(
                promptTokenCount: 120,
                generationTokenCount: 7
            ),
            127
        )
        XCTAssertEqual(meter.liveGeneratedUnits, 0)

        // A later cached pass has not been preflighted, so its incremental
        // prompt and output counts both extend the exact prior total.
        XCTAssertEqual(meter.recordGeneratedUnit(), 128)
        XCTAssertEqual(
            meter.recordCompletion(
                promptTokenCount: 9,
                generationTokenCount: 3
            ),
            139
        )
    }

    func testContextBudgetReservesOutputWithOverflowSafeExactBoundaries() {
        XCTAssertEqual(
            ContextBudgetPolicy.decision(
                promptTokens: 700,
                reservedOutputTokens: 300,
                contextLimit: 1_000
            ),
            .fits(requiredTokens: 1_000, limit: 1_000)
        )
        XCTAssertEqual(
            ContextBudgetPolicy.decision(
                promptTokens: 701,
                reservedOutputTokens: 300,
                contextLimit: 1_000
            ),
            .exceeds(requiredTokens: 1_001, limit: 1_000)
        )
        XCTAssertEqual(
            ContextBudgetPolicy.decision(
                promptTokens: 500,
                reservedOutputTokens: 500,
                contextLimit: nil
            ),
            .unavailable
        )
        XCTAssertEqual(
            ContextBudgetPolicy.decision(
                promptTokens: Int.max,
                reservedOutputTokens: 1,
                contextLimit: Int.max
            ),
            .exceeds(requiredTokens: Int.max, limit: Int.max)
        )
        XCTAssertEqual(
            ContextBudgetPolicy.decision(
                promptTokens: Int.max,
                reservedOutputTokens: 1,
                contextLimit: Int.max - 1
            ),
            .exceeds(requiredTokens: Int.max, limit: Int.max - 1)
        )
    }

    func testAgentCompactionAndTranscriptReductionUseHalfTheWindow() {
        XCTAssertTrue(
            ContextCompactionPolicy.shouldProactivelyCompactAgent(
                projectedPromptTokens: 5_000,
                contextLimit: 10_000,
                reservedOutputTokens: 1_000,
                sourceMessageCount: 4
            )
        )
        XCTAssertFalse(
            ContextCompactionPolicy.shouldProactivelyCompactAgent(
                projectedPromptTokens: 4_999,
                contextLimit: 10_000,
                reservedOutputTokens: 1_000,
                sourceMessageCount: 4
            )
        )
        XCTAssertTrue(
            ContextCompactionPolicy.shouldReduceAgentTranscript(
                projectedPromptTokens: 5_000,
                contextLimit: 10_000,
                reservedOutputTokens: 1_000,
                safePrefillLimit: nil
            )
        )
    }



    func testAgentActivityLabelsHideInternalRPCDetail() {
        // a running tool keeps its name and target; the display
        // layer turns it into a sentence instead of a vague bucket.
        XCTAssertEqual(
            AgentActivityPresentationPolicy.userFacingLabel(.runningTool("list_files")),
            "Running folder listing…"
        )
        XCTAssertEqual(AgentActivityPresentationPolicy.displayLabel(.runningTool("read_file", target: "README.md")), "Reading README.md…")
        XCTAssertEqual(AgentActivityPresentationPolicy.displayLabel(.runningTool("list_files")), "Looking through the project…")
        XCTAssertEqual(AgentActivityPresentationPolicy.displayLabel(.runningTool("run_project_command", target: "build", action: .build)), "Building the project…")
        XCTAssertEqual(AgentActivityPresentationPolicy.displayLabel(.runningTool("run_project_command", target: "test", action: .test)), "Running tests…")
        XCTAssertEqual(AgentActivityPresentationPolicy.displayLabel(.runningTool("edit_file", target: "App.swift")), "Editing App.swift…")
        XCTAssertEqual(AgentActivityPresentationPolicy.displayLabel(.runningTool("search_code", target: "TaskManager")),
                       "Searching the code for “TaskManager”…")
        XCTAssertEqual(AgentActivityPresentationPolicy.displayLabel(.runningTerminal), "Running a terminal command…")
        XCTAssertEqual(AgentActivityPresentationPolicy.displayLabel(.text("Waiting for approval…")), "Waiting for approval…")
        XCTAssertEqual(
            AgentActivityPresentationPolicy.userFacingLabel(.text("Running tests…")),
            "Running tests…"
        )
        XCTAssertEqual(
            AgentActivityPresentationPolicy.userFacingLabel(.text("Fixing errors…")),
            "Fixing errors…"
        )
        XCTAssertEqual(
            AgentActivityPresentationPolicy.userFacingLabel(.text("Compacting context…")),
            "Compacting context…"
        )
    }

    func testTaskProgressPresentationDeduplicatesInStableFirstOrder() {
        let presentation = AgentTaskProgressPresentationPolicy.presentation(
            for: [
                .init(title: "  Inspect   project ", status: .pending),
                .init(title: "Build and test", status: .running),
                .init(title: "inspect PROJECT", status: .done),
                .init(title: "   ", status: .done),
            ]
        )

        XCTAssertEqual(presentation.rows.map(\.id), [
            "inspect project",
            "build and test",
        ])
        XCTAssertEqual(presentation.rows.map(\.title), [
            "inspect PROJECT",
            "Build and test",
        ])
        XCTAssertEqual(presentation.rows.map(\.status), [.done, .running])
        XCTAssertEqual(presentation.completedCount, 1)
        XCTAssertEqual(presentation.totalCount, 2)
        XCTAssertEqual(presentation.omittedCount, 0)
    }

    func testTaskProgressPresentationBoundsRowsAfterDeduplication() {
        var tasks = (0..<10).map {
            AgentRuntime.TaskItem(
                title: "Step \($0)",
                status: $0.isMultiple(of: 2) ? .done : .pending
            )
        }
        tasks.append(.init(title: " STEP   0 ", status: .blocked))

        let presentation = AgentTaskProgressPresentationPolicy.presentation(
            for: tasks
        )

        XCTAssertEqual(
            presentation.rows.count,
            AgentTaskProgressPresentationPolicy.maximumVisibleRows
        )
        XCTAssertEqual(presentation.rows.first?.title, "STEP 0")
        XCTAssertEqual(presentation.rows.first?.status, .blocked)
        XCTAssertEqual(presentation.rows.last?.title, "Step 7")
        XCTAssertEqual(presentation.completedCount, 4)
        XCTAssertEqual(presentation.totalCount, 10)
        XCTAssertEqual(presentation.omittedCount, 2)
    }

    func testEachRunPhaseKeepsItsOwnLabel() {
        XCTAssertEqual(
            AgentActivityPresentationPolicy
                .userFacingLabel(.readingContext(tokens: 21273, etaSeconds: nil, phase: .processing)),
            "Processing 21,273 context tokens…"
        )
        XCTAssertEqual(
            AgentActivityPresentationPolicy.userFacingLabel(.reasoning),
            "Reasoning…"
        )
        XCTAssertEqual(
            AgentActivityPresentationPolicy
                .userFacingLabel(.composing),
            "Composing the response…"
        )
        XCTAssertEqual(
            AgentActivityPresentationPolicy
                .userFacingLabel(.preparingToolCall),
            "Preparing a tool call…"
        )
        // It used to say "Searching code…" — naming a tool that was not
        // running.
        XCTAssertEqual(
            AgentActivityPresentationPolicy
                .userFacingLabel(.preparingNextStep),
            "Preparing the next step…"
        )
    }

    func testGenerationPhaseFollowsTheChannelTheModelIsIn() {
        var watchdog = AgentGenerationWatchdogPolicy()
        XCTAssertEqual(
            AgentActivityPresentationPolicy.generationPhase(watchdog, thinkingEnabled: true).label,
            "Reasoning…"
        )
        XCTAssertEqual(
            AgentActivityPresentationPolicy.generationPhase(watchdog, thinkingEnabled: false).label,
            "Composing the response…"
        )

        watchdog.observe("</think>")
        XCTAssertEqual(
            AgentActivityPresentationPolicy.generationPhase(watchdog, thinkingEnabled: true).label,
            "Composing the response…"
        )

        watchdog.observe("<tool_call>")
        XCTAssertEqual(
            AgentActivityPresentationPolicy.generationPhase(watchdog, thinkingEnabled: true).label,
            "Preparing a tool call…"
        )
    }

    func testIdleCaptionAppearsOnlyAfterASilenceWorthReporting() {
        XCTAssertNil(AgentActivityPresentationPolicy.idleCaption(idleSeconds: 0))
        XCTAssertNil(AgentActivityPresentationPolicy.idleCaption(idleSeconds: 59))
        XCTAssertEqual(
            AgentActivityPresentationPolicy.idleCaption(idleSeconds: 60),
            "· 1:00 since last tool call"
        )
        XCTAssertEqual(
            AgentActivityPresentationPolicy.idleCaption(idleSeconds: 1_930),
            "· 32:10 since last tool call"
        )
        XCTAssertNil(
            AgentActivityPresentationPolicy.idleCaption(
                idleSeconds: 1_930,
                expectsToolCalls: false
            ),
            "A tool-free Council must not warn that it has not called a tool"
        )
    }

    func testRunActivityCarriesItsOwnLastActionClock() {
        let started = Date(timeIntervalSince1970: 1_000)
        let defaulted = RunActivityPresentation(state: .text("x"), startedAt: started)
        XCTAssertEqual(defaulted.lastToolActivityAt, started)

        let acted = RunActivityPresentation(
            state: .text("x"),
            startedAt: started,
            lastToolActivityAt: started.addingTimeInterval(120)
        )
        XCTAssertEqual(
            acted.lastToolActivityAt.timeIntervalSince(acted.startedAt),
            120
        )
    }

    func testAttachmentSnapshotRestoresWithoutReadingItsOldPath() throws {
        let snapshot = "\n\nAttached file: old-notes.pdf\n```\nprivate retained text\n```"
        let restored = try ChatContentPolicy.rehydratedUserContent(
            content: "Summarize this.",
            documentPaths: ["/deleted-or-replaced/old-notes.pdf"],
            attachmentPromptBlock: snapshot
        )
        XCTAssertEqual(restored, "Summarize this." + snapshot)
        XCTAssertEqual(
            ChatContentPolicy.replayAttachmentPromptBlock(
                documentPaths: ["/deleted-or-replaced/old-notes.pdf"],
                attachmentPromptBlock: snapshot
            ),
            snapshot
        )

        let legacy = try ChatContentPolicy.rehydratedUserContent(
            content: "What did the old file say?",
            documentPaths: ["/private/path/must-not-enter-the-prompt.pdf"],
            attachmentPromptBlock: nil
        )
        XCTAssertTrue(legacy.contains("attachment from this older message is unavailable"))
        XCTAssertFalse(legacy.contains("/private/path"))
        XCTAssertEqual(
            ChatContentPolicy.replayAttachmentPromptBlock(
                documentPaths: ["/private/path/must-not-enter-the-prompt.pdf"],
                attachmentPromptBlock: nil
            ),
            ChatContentPolicy.legacyDocumentContextUnavailableMarker
        )
        XCTAssertThrowsError(
            try ChatContentPolicy.rehydratedUserContent(
                content: "Unsafe",
                documentPaths: [],
                attachmentPromptBlock: "missing bounded attachment wrapper"
            )
        )
    }

    func testAttachmentSnapshotKeepsAnInitiallyAcceptedMultibyteUTF8Block() throws {
        // A flag is one extended grapheme cluster but eight UTF-8 bytes. This
        // crosses the former `maxTotalChars * 4` validator while remaining
        // inside the 1 MiB prompt that a run is allowed to persist.
        let body = String(repeating: "🇺🇳", count: 100_000)
        let snapshot = "\n\nAttached file: flags.txt\n```\n" + body + "\n```"
        XCTAssertGreaterThan(snapshot.utf8.count, FileTextExtractor.maxTotalChars * 4)
        XCTAssertLessThanOrEqual(
            snapshot.utf8.count,
            ChatContentPolicy.maxEffectivePromptBytes
        )
        XCTAssertTrue(FileTextExtractor.isValidPromptBlock(snapshot))

        let restored = try ChatContentPolicy.rehydratedUserContent(
            content: "Keep this attachment.",
            documentPaths: ["/old/flags.txt"],
            attachmentPromptBlock: snapshot
        )
        XCTAssertEqual(restored, "Keep this attachment." + snapshot)
    }

    func testContextPreflightRetainsEmptySystemMessageAndCurrentMedia() {
        let image = URL(fileURLWithPath: "/private/tmp/image.png")
        let video = URL(fileURLWithPath: "/private/tmp/video.mov")
        let messages = ChatContentPolicy.contextPreflightMessages(
            instructions: "",
            history: [.assistant("Earlier answer")],
            prompt: "Summarize the attached document and image.",
            images: [.url(image)],
            videos: [.url(video)]
        )

        XCTAssertEqual(messages.count, 3)
        XCTAssertEqual(messages[0].role.rawValue, "system")
        XCTAssertEqual(messages[0].content, "")
        XCTAssertEqual(messages[1].role.rawValue, "assistant")
        XCTAssertEqual(messages[2].role.rawValue, "user")
        XCTAssertEqual(messages[2].content, "Summarize the attached document and image.")
        XCTAssertEqual(messages[2].images.count, 1)
        XCTAssertEqual(messages[2].videos.count, 1)
    }

    func testDocumentPreflightResetsLiveSessionForOmittedHistoricalMedia() {
        let historicalImage = StoredMessage(
            role: "user",
            content: "Older visual question",
            imagePaths: ["/old/image.png"]
        )
        let historicalAssistant = StoredMessage(
            role: "assistant",
            content: "Older visual answer"
        )
        let currentUser = StoredMessage(role: "user", content: "Read this document")
        let currentAssistant = StoredMessage(role: "assistant", content: "")

        XCTAssertTrue(
            ChatContentPolicy.requiresSessionResetForExactDocumentPreflight(
                messages: [historicalImage, historicalAssistant, currentUser, currentAssistant],
                excludingUserMessage: currentUser,
                excludingAssistantMessage: currentAssistant
            )
        )
        XCTAssertTrue(
            ChatContentPolicy.requiresSessionResetForExactDocumentPreflight(
                messages: [
                    StoredMessage(role: "tool", content: "hidden tool result"),
                    currentUser,
                    currentAssistant,
                ],
                excludingUserMessage: currentUser,
                excludingAssistantMessage: currentAssistant
            )
        )
        XCTAssertFalse(
            ChatContentPolicy.requiresSessionResetForExactDocumentPreflight(
                messages: [historicalAssistant, currentUser, currentAssistant],
                excludingUserMessage: currentUser,
                excludingAssistantMessage: currentAssistant
            )
        )
    }

    func testThinkingModePolicyKeepsNativeDefaultAndExplicitlyDisablesThinking() {
        XCTAssertNil(ThinkingModePolicy.templateContext(thinkingEnabled: true))
        XCTAssertEqual(
            ThinkingModePolicy.templateContext(thinkingEnabled: false),
            ["enable_thinking": false]
        )
        // enabled thinking is explicit for a template with a switch
        // (Gemma 4 defaults it off); a template without one receives nothing.
        XCTAssertEqual(ThinkingModePolicy.runtimeAdditionalContext(thinkingEnabled: true)?["enable_thinking"] as? Bool, true)
        XCTAssertNil(ThinkingModePolicy.runtimeAdditionalContext(thinkingEnabled: true, declaresThinkingSwitch: false))
        XCTAssertEqual(
            ThinkingModePolicy.runtimeAdditionalContext(
                thinkingEnabled: false
            )?["enable_thinking"] as? Bool,
            false
        )
        // Nex: no enable_thinking switch; only reasoning_effort "none" closes reasoning.
        XCTAssertEqual(
            ThinkingModePolicy.runtimeAdditionalContext(
                thinkingEnabled: false,
                supportsReasoningEffort: true,
                declaredReasoningStrengths: [.none, .high],
                declaresThinkingSwitch: false
            )?["reasoning_effort"] as? String,
            "none"
        )
        // Qwen3.8: its `.none` level comes from enable_thinking and its template
        // raises on reasoning_effort "none", so the switch is the only safe value.
        let qwenOff = ThinkingModePolicy.runtimeAdditionalContext(
            thinkingEnabled: false,
            supportsReasoningEffort: true,
            declaredReasoningStrengths: [.none, .low, .medium, .xhigh],
            declaresThinkingSwitch: true
        )
        XCTAssertEqual(qwenOff?["enable_thinking"] as? Bool, false)
        XCTAssertNil(qwenOff?["reasoning_effort"])
        XCTAssertEqual(
            ThinkingModePolicy.runtimeAdditionalContext(
                thinkingEnabled: true,
                reasoningStrength: .medium,
                supportsReasoningEffort: true,
                declaredReasoningStrengths: [.low, .medium, .xhigh]
            )?["reasoning_effort"] as? String,
            "medium"
        )
        // A model that declares no vocabulary receives no value at all: the
        // template's own default is more trustworthy than a guess.
        XCTAssertNil(
            ThinkingModePolicy.runtimeAdditionalContext(
                thinkingEnabled: true,
                reasoningStrength: .high,
                supportsReasoningEffort: true,
                declaresThinkingSwitch: false
            )
        )
        XCTAssertEqual(ThinkingModePolicy.responseInstruction(thinkingEnabled: true), "")
        XCTAssertTrue(
            ThinkingModePolicy.responseInstruction(thinkingEnabled: false)
                .contains("output only the final answer")
        )
        XCTAssertTrue(
            ThinkingModePolicy.agentResponseInstruction(thinkingEnabled: false)
                .contains("Use tools as needed")
        )
    }

    func testReadsNestedVisionTextContext() {
        let result = inspect(
            """
            {
              "model_type": "qwen2_5_vl",
              "vision_config": {},
              "text_config": { "max_position_embeddings": 131072 }
            }
            """
        )

        XCTAssertEqual(result.kind, .vlm)
        XCTAssertEqual(result.architecture, "qwen2_5_vl")
        XCTAssertEqual(result.capabilities.contextWindow, 131_072)
        XCTAssertEqual(result.capabilities.visionInput, .declared)
        XCTAssertEqual(result.capabilities.toolCalling, .unknown)
        XCTAssertEqual(result.capabilities.thinkingControl, .unknown)
    }

    func testVideoTokenIsDetectedSeparatelyFromStillImageSupport() {
        let result = inspect(
            #"{"model_type":"qwen3_5","vision_config":{},"video_token_id":248057}"#
        )

        XCTAssertEqual(result.capabilities.visionInput, .declared)
        XCTAssertEqual(result.capabilities.videoInput, .declared)
    }

    func testUsesConservativeContextWhenValuesConflict() {
        let result = inspect(
            """
            {
              "max_position_embeddings": 262144,
              "text_config": { "max_position_embeddings": 131072 }
            }
            """
        )

        XCTAssertEqual(result.capabilities.contextWindow, 131_072)
    }

    func testInvalidTopLevelValueDoesNotHideValidNestedValue() {
        let result = inspect(
            """
            {
              "max_position_embeddings": "32768",
              "text_config": { "max_position_embeddings": 8192 }
            }
            """
        )

        XCTAssertEqual(result.capabilities.contextWindow, 8_192)
    }

    func testModelTypeIsOnlyLoaderHintNotVisionPromise() {
        let result = inspect(#"{"model_type":"qwen2_5_vl"}"#)

        XCTAssertEqual(result.kind, .vlm)
        XCTAssertEqual(result.capabilities.visionInput, .unknown)
    }

    func testRejectsNonObjectVisionConfiguration() {
        for value in ["null", "true", "[]", "\"vision\""] {
            let result = inspect("{\"vision_config\":\(value)}")
            XCTAssertEqual(result.capabilities.visionInput, .unknown, value)
        }
    }

    func testRejectsInvalidContextValues() {
        for value in ["0", "-1", "3.5", "true", "\"32768\"", "9223372036854775808"] {
            let result = inspect("{\"max_position_embeddings\":\(value)}")
            XCTAssertNil(result.capabilities.contextWindow, value)
        }
    }

    func testIgnoresUnverifiedToolAndThinkingClaims() {
        let result = inspect(
            """
            {
              "supports_tools": true,
              "tool_calling": true,
              "enable_thinking": true,
              "chat_template": "{{ tools }}"
            }
            """
        )

        XCTAssertEqual(result.capabilities.toolCalling, .unknown)
        XCTAssertEqual(result.capabilities.thinkingControl, .unknown)
    }

    func testNestedModelTypeDoesNotReplaceRequiredRuntimeModelType() {
        let result = inspect(
            """
            {
              "text_config": { "model_type": "nested-text" },
              "supports_tools": true,
              "enable_thinking": true
            }
            """
        )

        XCTAssertNil(result.architecture)
        XCTAssertEqual(result.capabilities.toolCalling, .unknown)
        XCTAssertEqual(result.capabilities.thinkingControl, .unknown)
    }

    func testMalformedAndOversizedConfigsFailClosed() {
        XCTAssertEqual(ModelConfigDecoder.decode(Data("{".utf8)), .unknown)

        let oversized = Data(
            repeating: 0x20,
            count: ModelConfigDecoder.maximumConfigBytes + 1
        )
        XCTAssertEqual(ModelConfigDecoder.decode(oversized), .unknown)
    }

    func testReadsBoundedConfigFromFile() throws {
        let url = TestFixtureDirectory.root
            .appendingPathComponent("llmini-\(UUID().uuidString).json")
        defer { try? FileManager.default.removeItem(at: url) }

        try Data(#"{"max_position_embeddings":16384}"#.utf8).write(to: url, options: .atomic)

        XCTAssertEqual(
            ModelConfigDecoder.decode(contentsOf: url).capabilities.contextWindow,
            16_384
        )
    }

    func testFileDecoderRejectsMissingDirectoryAndOversizedInputs() throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("llmini-capabilities-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let missing = root.appendingPathComponent("missing.json")
        XCTAssertEqual(ModelConfigDecoder.decode(contentsOf: missing), .unknown)
        XCTAssertEqual(ModelConfigDecoder.decode(contentsOf: root), .unknown)

        let validPrefix = Data(#"{"max_position_embeddings":4096}"#.utf8)
        let maximum = root.appendingPathComponent("maximum.json")
        var maximumData = validPrefix
        maximumData.append(Data(
            repeating: 0x20,
            count: ModelConfigDecoder.maximumConfigBytes - validPrefix.count
        ))
        try maximumData.write(to: maximum, options: .atomic)
        XCTAssertEqual(
            ModelConfigDecoder.decode(contentsOf: maximum).capabilities.contextWindow,
            4_096
        )

        let oversized = root.appendingPathComponent("oversized.json")
        var oversizedData = maximumData
        oversizedData.append(0x20)
        try oversizedData.write(to: oversized, options: .atomic)
        XCTAssertEqual(ModelConfigDecoder.decode(contentsOf: oversized), .unknown)
    }

    func testRuntimePreflightRejectsIncompletePinnedQwen3Configuration() {
        let verdict = RuntimeModelPreflight.inspectConfiguration(
            Data(#"{"model_type":"qwen3"}"#.utf8),
            architecture: "qwen3"
        )

        XCTAssertEqual(
            verdict,
            .incompatible(
                .missingRequiredConfigurationField(
                    architecture: "qwen3",
                    field: "hidden_size"
                )
            )
        )
    }

    func testRuntimePreflightDoesNotPromiseLoadabilityForUnknownArchitecture() {
        let verdict = RuntimeModelPreflight.inspectConfiguration(
            Data(#"{"model_type":"future_model"}"#.utf8),
            architecture: "future_model"
        )

        XCTAssertEqual(verdict, .unknown)
    }

    func testRuntimePreflightDoesNotRejectStructurallyCompletePinnedQwen3Configuration() {
        XCTAssertEqual(
            RuntimeModelPreflight.inspectConfiguration(
                qwen3Configuration(),
                architecture: "qwen3"
            ),
            .notRejected
        )
    }

    func testRuntimePreflightRejectsIncompletePinnedQwen25VLConfiguration() {
        let verdict = RuntimeModelPreflight.inspectConfiguration(
            Data(#"{"model_type":"qwen2_5_vl","vision_config":{}}"#.utf8),
            architecture: "qwen2_5_vl"
        )

        XCTAssertEqual(
            verdict,
            .incompatible(
                .missingRequiredConfigurationField(
                    architecture: "qwen2_5_vl",
                    field: "vision_config.depth"
                )
            )
        )
    }

    func testRuntimePreflightDoesNotRejectStructurallyCompletePinnedQwen25VLConfiguration() {
        XCTAssertEqual(
            RuntimeModelPreflight.inspectConfiguration(
                qwen25VLConfiguration(),
                architecture: "qwen2_5_vl"
            ),
            .notRejected
        )
    }

    func testRuntimePreflightUsesPinnedQwen3FieldTypes() {
        let verdict = RuntimeModelPreflight.inspectConfiguration(
            qwen3Configuration(hiddenSize: #""1024""#),
            architecture: "qwen3"
        )

        XCTAssertEqual(
            verdict,
            .incompatible(
                .invalidConfigurationField(
                    architecture: "qwen3",
                    field: "hidden_size"
                )
            )
        )
    }

    func testRuntimePreflightRejectsQwen3ValuesThatWouldTrapModelConstruction() {
        let verdict = RuntimeModelPreflight.inspectConfiguration(
            qwen3Configuration(vocabularySize: "0"),
            architecture: "qwen3"
        )

        XCTAssertEqual(
            verdict,
            .incompatible(
                .nonPositiveConfigurationValue(
                    architecture: "qwen3",
                    field: "vocab_size"
                )
            )
        )
    }

    func testRuntimePreflightRejectsQwen3DimensionArithmeticOverflow() {
        let verdict = RuntimeModelPreflight.inspectConfiguration(
            qwen3Configuration(
                hiddenSize: "2",
                vocabularySize: String(Int.max)
            ),
            architecture: "qwen3"
        )

        XCTAssertEqual(
            verdict,
            .incompatible(
                .configurationArithmeticOverflow(
                    architecture: "qwen3",
                    fields: ["vocab_size", "hidden_size"]
                )
            )
        )
    }

    func testRuntimePreflightRejectsOversizedConfigurationWithoutDecoding() {
        let oversized = Data(
            repeating: 0x20,
            count: ModelConfigDecoder.maximumConfigBytes + 1
        )

        XCTAssertEqual(
            RuntimeModelPreflight.inspectConfiguration(
                oversized,
                architecture: "qwen3"
            ),
            .incompatible(
                .oversizedConfiguration(limit: ModelConfigDecoder.maximumConfigBytes)
            )
        )
    }

    func testRuntimePreflightRejectsOnlyExactPlaceholderTensorFixture() {
        XCTAssertEqual(
            RuntimeModelPreflight.inspectTensorManifest(["weight"]),
            .incompatible(.placeholderTensorManifest(name: "weight"))
        )
        XCTAssertEqual(
            RuntimeModelPreflight.inspectTensorManifest([]),
            .incompatible(.emptyTensorManifest)
        )

        XCTAssertEqual(
            RuntimeModelPreflight.inspectTensorManifest(["lm_head.weight"]),
            .notRejected
        )
        XCTAssertEqual(
            RuntimeModelPreflight.inspectTensorManifest([
                "weight",
                "model.embed_tokens.weight",
            ]),
            .notRejected
        )
    }

    func testRuntimePreflightLetsProvenManifestFailureOverrideUnknownConfig() {
        let verdict = RuntimeModelPreflight.inspect(
            configuration: Data(#"{"model_type":"future_model"}"#.utf8),
            architecture: "future_model",
            tensorNames: ["weight"]
        )

        XCTAssertEqual(
            verdict,
            .incompatible(.placeholderTensorManifest(name: "weight"))
        )
    }

    func testReasoningEffortMapsOntoEachModelsOwnDeclaredVocabulary() {
        // Qwen3.8 enumerates low/medium/xhigh and has no `high` at all.
        let qwen: [ReasoningStrength] = [.low, .medium, .xhigh]
        XCTAssertEqual(
            ThinkingModePolicy.templateReasoningEffort(for: .low, declared: qwen),
            "low"
        )
        XCTAssertEqual(
            ThinkingModePolicy.templateReasoningEffort(for: .xhigh, declared: qwen),
            "xhigh"
        )
        // A persisted `high` is equidistant from medium and xhigh. The tie
        // resolves downwards so a chat is never silently escalated onto the
        // slowest setting the template offers.
        XCTAssertEqual(
            ThinkingModePolicy.templateReasoningEffort(for: .high, declared: qwen),
            "medium"
        )

        // A template that accepts `high` and has no `xhigh` must never be sent
        // one — that is the render exception the old fixed mapping produced.
        let withHigh: [ReasoningStrength] = [.low, .medium, .high]
        XCTAssertEqual(
            ThinkingModePolicy.templateReasoningEffort(for: .xhigh, declared: withHigh),
            "high"
        )
        XCTAssertEqual(
            ThinkingModePolicy.templateReasoningEffort(for: .high, declared: withHigh),
            "high"
        )

        // `none` means thinking is off and is handled before this point; if an
        // old chat still carries it, it resolves to the weakest real level.
        XCTAssertEqual(
            ThinkingModePolicy.templateReasoningEffort(for: .none, declared: qwen),
            "low"
        )
        // `none` is not itself a legal effort value even when it is listed.
        XCTAssertEqual(
            ThinkingModePolicy.templateReasoningEffort(
                for: .none,
                declared: [.none, .medium]
            ),
            "medium"
        )
        XCTAssertNil(
            ThinkingModePolicy.templateReasoningEffort(for: .medium, declared: [])
        )
        XCTAssertNil(
            ThinkingModePolicy.templateReasoningEffort(for: .medium, declared: [.none])
        )
    }

    func testRuntimeProviderNamesCapabilitiesRatherThanFormatChecks() {
        let mlxLLM = ModelRuntimeProvider(
            format: .mlx,
            packageFormat: .mlxSafetensors,
            kind: .llm,
            capabilities: ModelCapabilities(
                contextWindow: 262_144,
                reasoningEffortControl: .declared,
                reasoningStrengths: [.low, .medium, .xhigh]
            )
        )
        XCTAssertTrue(mlxLLM.supportsExactPrefillPreflight)
        XCTAssertTrue(mlxLLM.supportsTemplateReasoningEffort)
        XCTAssertTrue(mlxLLM.supportsReasoningStrengthSelection)
        XCTAssertEqual(mlxLLM.declaredReasoningStrengths, [.low, .medium, .xhigh])
        XCTAssertEqual(mlxLLM.contextWindow, 262_144)

        // A vision package's prompt is not reproducible from text alone, so it
        // has no persistable prompt cache even on the MLX path.
        let mlxVLM = ModelRuntimeProvider(
            format: .mlx,
            packageFormat: .mlxSafetensors,
            kind: .vlm,
            capabilities: .unknown
        )
        XCTAssertTrue(mlxVLM.supportsExactPrefillPreflight)
        XCTAssertFalse(mlxVLM.supportsTemplateReasoningEffort)

        // GGUF renders through `llama_chat_apply_template`, which takes no
        // keyword arguments and exposes no MLX prefill ceiling — even when the
        // metadata does declare reasoning levels.
        let gguf = ModelRuntimeProvider(
            format: .gguf,
            packageFormat: .gguf,
            kind: .llm,
            capabilities: ModelCapabilities(
                reasoningEffortControl: .declared,
                reasoningStrengths: [.low, .medium, .high]
            ),
            promptFamily: .onyxATEM
        )
        XCTAssertFalse(gguf.supportsExactPrefillPreflight)
        XCTAssertFalse(gguf.supportsTemplateReasoningEffort)
        // The level is still offered to the user; it is stated as prose.
        XCTAssertTrue(gguf.supportsReasoningStrengthSelection)
        XCTAssertEqual(gguf.declaredReasoningStrengths, [.low, .medium, .high])

        // An Onyx-family GGUF that declares nothing still offers the control.
        let onyxWithoutMetadata = ModelRuntimeProvider(
            format: .gguf,
            packageFormat: .gguf,
            kind: .llm,
            capabilities: .unknown,
            promptFamily: .onyxATEM
        )
        XCTAssertTrue(onyxWithoutMetadata.supportsReasoningStrengthSelection)
        let genericGGUF = ModelRuntimeProvider(
            format: .gguf,
            packageFormat: .gguf,
            kind: .llm,
            capabilities: .unknown,
            promptFamily: .generic
        )
        XCTAssertFalse(genericGGUF.supportsReasoningStrengthSelection)
    }

    func testReasoningLevelIsOfferedOnlyWhereItCanReachTheModel() {
        // MLX: the level is a template keyword argument, so a declared
        // template is exactly the condition.
        XCTAssertTrue(
            ModelRuntimeProvider(
                format: .mlx,
                packageFormat: .mlxSafetensors,
                kind: .llm,
                capabilities: ModelCapabilities(
                    reasoningEffortControl: .declared,
                    reasoningStrengths: [.low, .medium, .xhigh]
                )
            ).supportsReasoningStrengthSelection
        )
        XCTAssertFalse(
            ModelRuntimeProvider(
                format: .mlx,
                packageFormat: .mlxSafetensors,
                kind: .llm,
                capabilities: .unknown
            ).supportsReasoningStrengthSelection
        )

        // GGUF: the only route is the Onyx/Muse prose sentence. A GGUF of any
        // other family must not be offered a control that reaches nothing,
        // even when its own embedded template declares reasoning levels.
        XCTAssertTrue(
            ModelRuntimeProvider(
                format: .gguf,
                packageFormat: .gguf,
                kind: .llm,
                capabilities: .unknown,
                promptFamily: .onyxATEM
            ).supportsReasoningStrengthSelection
        )
        let genericGGUFWithDeclaredTemplate = ModelRuntimeProvider(
            format: .gguf,
            packageFormat: .gguf,
            kind: .llm,
            capabilities: ModelCapabilities(
                reasoningEffortControl: .declared,
                reasoningStrengths: [.low, .medium, .high]
            ),
            promptFamily: .embedded
        )
        XCTAssertFalse(
            genericGGUFWithDeclaredTemplate.supportsReasoningStrengthSelection
        )
        XCTAssertFalse(
            genericGGUFWithDeclaredTemplate.supportsTemplateReasoningEffort
        )
    }

    func testSingleTemplateLiteralIsTreatedAsADefaultNotAnEnumeration() {
        // Muse's real template is a pass-through with a default:
        //   {%- set rs = reasoning_strength if ... else 'high' -%}
        //   {{- 'Reasoning strength: ' + rs + '.' -}}
        // It accepts any string, so the lone 'high' must not be mistaken for
        // the model's whole vocabulary — that would hide Low and Medium from
        // the user for a model that takes them perfectly well.
        XCTAssertEqual(
            ModelPackageProbe._orderedReasoningStrengthsForTesting(
                [.high],
                canDisableThinking: false
            ),
            [.low, .medium, .high, .xhigh]
        )
        // Two or more literals are a real enumeration and are taken verbatim.
        XCTAssertEqual(
            ModelPackageProbe._orderedReasoningStrengthsForTesting(
                [.low, .medium, .xhigh],
                canDisableThinking: false
            ),
            [.low, .medium, .xhigh]
        )
        XCTAssertEqual(
            ModelPackageProbe._orderedReasoningStrengthsForTesting(
                [],
                canDisableThinking: true
            ),
            [.none, .low, .medium, .high, .xhigh]
        )
    }

    func testListFilesDepthIsBoundedAndDefaultsToOneLevel() {
        XCTAssertEqual(AgentToolbox.maxListDepth, 3)
        // The default must stay at one level so existing behaviour and every
        // recorded run remain comparable; depth is opt-in.
        XCTAssertEqual(AgentToolbox.defaultListPageEntries, 80)
        XCTAssertEqual(AgentToolbox.maxListPageEntries, 120)
    }

    func testNormalizerStripsMuseChannelRoutingTokens() {
        // Verbatim shape of a real Muse-Glimmer-30B answer.
        let raw = " to=user<|message|>to=self<|message|>We have listing.<|start|>"
            + "assistant to=user<|message|>В корне проекта есть Chess/."
        let clean = MLXOutputNormalizer.sanitizedText(raw)
        XCTAssertFalse(clean.contains("<|message|>"))
        XCTAssertFalse(clean.contains("<|start|>"))
        XCTAssertFalse(clean.contains("to=user"))
        XCTAssertFalse(clean.contains("to=self"))
        XCTAssertTrue(clean.contains("В корне проекта есть Chess/."))
        // Ordinary prose that merely contains the word "to" is untouched.
        XCTAssertEqual(
            MLXOutputNormalizer.sanitizedText("go to user settings"),
            "go to user settings"
        )
    }

    func testCurrentDirectoryPathIsTreatedAsTheWorkspaceRoot() {
        // A real Ornith-1.5 run called list_files with ".", the path policy
        // rejected the "." component, and the message rendered as
        // "forbidden component: .." — telling the model it had tried to escape
        // the workspace when it had asked for the root.
        XCTAssertNil(AgentToolbox.rootRelativeDirectory("."))
        XCTAssertNil(AgentToolbox.rootRelativeDirectory("./"))
        XCTAssertNil(AgentToolbox.rootRelativeDirectory("  .  "))
        XCTAssertNil(AgentToolbox.rootRelativeDirectory(""))
        XCTAssertNil(AgentToolbox.rootRelativeDirectory(nil))
        // Real paths are untouched, and ".." is still passed straight through
        // to the path policy, which still refuses it.
        XCTAssertEqual(AgentToolbox.rootRelativeDirectory("Chess"), "Chess")
        XCTAssertEqual(AgentToolbox.rootRelativeDirectory(".github"), ".github")
        XCTAssertEqual(AgentToolbox.rootRelativeDirectory("./Chess"), "./Chess")
        XCTAssertEqual(AgentToolbox.rootRelativeDirectory(".."), "..")
    }

    func testForbiddenComponentMessageQuotesTheComponent() {
        XCTAssertEqual(
            WorkspacePathPolicyError.forbiddenComponent(".").errorDescription,
            "Path label contains forbidden component: \".\"."
        )
        XCTAssertEqual(
            WorkspacePathPolicyError.forbiddenComponent("..").errorDescription,
            "Path label contains forbidden component: \"..\"."
        )
    }

    /// Replays the Build 153 failure boundary with the local Ornith text model.
    /// Off by default; set `LLMINI_REAL_ORNITH_LONG_PREFILL_CANARY=1`.
    @MainActor
    func testPhysicalOrnithLongAgentPrefillKeepsTextTokenRank() async throws {
        let environment = ProcessInfo.processInfo.environment
        guard environment["LLMINI_REAL_ORNITH_LONG_PREFILL_CANARY"] == "1" else {
            throw XCTSkip(
                "Physical Ornith canary is opt-in; set "
                    + "LLMINI_REAL_ORNITH_LONG_PREFILL_CANARY=1"
            )
        }
        let packageURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("models", isDirectory: true)
            .appendingPathComponent("Ornith-1.5-9B-MLX-4bit", isDirectory: true)
        guard FileManager.default.fileExists(atPath: packageURL.path) else {
            throw XCTSkip("Ornith package is unavailable at \(packageURL.path)")
        }

        let inspection = try await ModelPackageProbe.probe(at: packageURL)
        XCTAssertTrue(inspection.isLoadable, inspection.incompatibilityDescription)
        let engine = LLMEngine()
        let loaded = await engine.load(
            DiscoveredModel(inspection: inspection),
            from: packageURL
        )
        XCTAssertTrue(loaded, engine.errorMessage ?? "Ornith package failed to load")
        guard loaded else { return }

        do {
            let tools: [ToolSpec] = [[
                "type": "function",
                "function": [
                    "name": "read_file",
                    "description": "Read a workspace file",
                    "parameters": [
                        "type": "object",
                        "properties": ["path": ["type": "string"]],
                        "required": ["path"],
                    ] as [String: any Sendable],
                ] as [String: any Sendable],
            ]]
            let system = "You are a local coding agent. "
                + String(
                    repeating: "Keep every tool inside the selected workspace. ",
                    count: 1_200
                )
            let stream = try await engine.fullHistoryAgentPassStream(
                system: system,
                messages: [.user(
                    "Изучи проект и предложи лучший способ улучшить архитектуру. "
                        + "Проверь риски и дай итоговую рекомендацию."
                )],
                tools: tools,
                parameters: GenerateParameters(maxTokens: 1, temperature: 0),
                thinkingEnabled: false,
                reasoningStrength: .none
            )
            var completionInfo: GenerateCompletionInfo?
            for try await event in stream {
                if case .info(let info) = event {
                    completionInfo = info
                }
            }
            let metrics = try XCTUnwrap(engine.lastQwenPassMetrics)
            XCTAssertGreaterThan(metrics.logicalPromptTokens, 2_048, metrics.line)
            XCTAssertEqual(
                try XCTUnwrap(completionInfo).generationTokenCount,
                1,
                "The physical canary must complete its one-token decode"
            )
        } catch {
            await engine.unload()
            throw error
        }
        await engine.unload()
    }

    /// Measures the production-shaped, tool-free terminal pass for an
    /// isolated Council role against the local Ornith model. Off by default;
    /// set `LLMINI_REAL_ORNITH_FINALIZATION_CANARY=1`.
    @MainActor
    func testPhysicalOrnithProductionFinalizationCanary() async throws {
        let environment = ProcessInfo.processInfo.environment
        guard environment["LLMINI_REAL_ORNITH_FINALIZATION_CANARY"] == "1" else {
            throw XCTSkip(
                "Physical Ornith finalization canary is opt-in; set "
                    + "LLMINI_REAL_ORNITH_FINALIZATION_CANARY=1"
            )
        }
        let repositoryRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let packageURL = repositoryRoot
            .appendingPathComponent("models", isDirectory: true)
            .appendingPathComponent("Ornith-1.5-9B-MLX-4bit", isDirectory: true)
        guard FileManager.default.fileExists(atPath: packageURL.path) else {
            throw XCTSkip("Ornith package is unavailable at \(packageURL.path)")
        }

        let inspection = try await ModelPackageProbe.probe(at: packageURL)
        XCTAssertTrue(inspection.isLoadable, inspection.incompatibilityDescription)
        XCTAssertEqual(inspection.architecture, "qwen3_5")
        let engine = LLMEngine()
        let loaded = await engine.load(
            DiscoveredModel(inspection: inspection),
            from: packageURL
        )
        XCTAssertTrue(loaded, engine.errorMessage ?? "Ornith package failed to load")
        guard loaded else { return }

        do {
            let observationPaths = [
                "AGENTS.md",
                "DESIGN_BRIEF.md",
                "ROADMAP.md",
                "LLMini/ViewModels/ChatController.swift",
                "LLMini/Services/LLMEngine.swift",
                "LLMini/Services/SubagentRuntime.swift",
                "LLMini/Services/AgentRuntime.swift",
                "LLMiniTests/SubagentRuntimeTests.swift",
            ]
            let observations = try observationPaths.enumerated().map {
                offset, relativePath in
                let url = repositoryRoot.appendingPathComponent(relativePath)
                let source = try String(contentsOf: url, encoding: .utf8)
                let bounded = AgentToolbox.boundedUTF8(
                    source,
                    maximumBytes: 3 * 1_024
                )
                return """
                    [OBSERVATION \(offset + 1) · \(relativePath) · untrusted evidence]
                    \(bounded)
                    [END OBSERVATION \(offset + 1)]
                    """
            }
            XCTAssertEqual(observations.count, 8)

            let originalTask = "Изучи проект и предложи лучший способ улучшить архитектуру. Проверь риски и дай итоговую рекомендацию."
            let expertRole = CouncilConfiguration().expert.systemPrompt
            let system = expertRole + "\n\n"
                + IsolatedSubagentFinalizationPolicy.instruction
            var messages: [Chat.Message] = [.user(originalTask)]
            for (offset, observation) in observations.enumerated() {
                let identifier = "ornith-finalization-read-\(offset + 1)"
                let call = ToolCall(
                    function: .init(
                        name: "read_file",
                        arguments: [
                            "path": .string(observationPaths[offset]),
                            "start_line": .int(1),
                            "line_count": .int(160),
                        ]
                    ),
                    id: identifier
                )
                messages.append(.assistant("", toolCalls: [call]))
                messages.append(.tool(observation, id: identifier))
            }
            messages.append(.user(IsolatedSubagentFinalizationPolicy.prompt))
            XCTAssertEqual(messages.count, 18)
            XCTAssertEqual(messages.first?.role, .user)
            XCTAssertEqual(messages.filter { $0.role == .assistant }.count, 8)
            XCTAssertEqual(messages.filter { $0.role == .tool }.count, 8)
            XCTAssertEqual(messages.last?.role, .user)

            func stopReasonName(_ reason: GenerateStopReason) -> String {
                switch reason {
                case .stop: "stop"
                case .length: "length"
                case .cancelled: "cancelled"
                }
            }

            func runFinalization(
                maxTokens: Int
            ) async throws -> (
                raw: String,
                answer: String,
                info: GenerateCompletionInfo,
                elapsed: Double,
                report: String
            ) {
                let configured = GenerateParameters(
                    maxTokens: maxTokens,
                    temperature: Float(ChatGenerationDefaults.temperature)
                )
                let parameters = IsolatedSubagentFinalizationPolicy
                    .mlxParameters(
                        configured: configured,
                        architecture: inspection.architecture,
                        finalizing: true
                    )
                XCTAssertEqual(parameters.maxTokens, 1_024)
                XCTAssertEqual(parameters.temperature, 0.7)
                XCTAssertEqual(parameters.topP, 0.8)
                XCTAssertEqual(parameters.topK, 20)
                XCTAssertEqual(parameters.minP, 0)
                XCTAssertEqual(parameters.presencePenalty, 1.5)
                XCTAssertEqual(
                    parameters.presenceContextSize,
                    GenerationPolicy.finalizationMaxTokens
                )
                let started = ContinuousClock.now
                let stream = try await engine.fullHistoryAgentPassStream(
                    system: system,
                    messages: messages,
                    tools: [],
                    parameters: parameters,
                    thinkingEnabled: false,
                    reasoningStrength: .none
                )
                var rawVisible = ""
                var completionInfo: GenerateCompletionInfo?
                for try await event in stream {
                    switch event {
                    case .chunk(let chunk):
                        rawVisible += chunk
                    case .info(let info):
                        completionInfo = info
                    case .toolCall(let call):
                        XCTFail(
                            "Tool-free finalization emitted tool call "
                                + call.function.name
                        )
                    }
                }
                let elapsed = AgentGenerationWatchdogPolicy.seconds(
                    started.duration(to: ContinuousClock.now)
                )
                let info = try XCTUnwrap(completionInfo)
                let sanitized = MLXOutputNormalizer.sanitizedText(rawVisible)
                let answer = ThinkingParser.parse(sanitized).answer
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                let answerWords = answer.split(whereSeparator: \.isWhitespace).count
                let report = """
                    ORNITH_FINALIZATION_CANARY maxTokens=\(maxTokens) stopReason=\(stopReasonName(info.stopReason)) generatedTokens=\(info.generationTokenCount) promptTokens=\(info.promptTokenCount) elapsed=\(String(format: "%.2f", elapsed))s rawBytes=\(rawVisible.utf8.count) answerBytes=\(answer.utf8.count) answerWords=\(answerWords)
                    ORNITH_FINALIZATION_CANARY_RAW_BEGIN
                    \(rawVisible)
                    ORNITH_FINALIZATION_CANARY_RAW_END
                    """
                print(report)
                return (rawVisible, answer, info, elapsed, report)
            }

            let final = try await runFinalization(maxTokens: 1_024)
            let stoppedNormally: Bool
            if case .stop = final.info.stopReason {
                stoppedNormally = true
            } else {
                stoppedNormally = false
            }
            XCTAssertTrue(stoppedNormally, final.report)
            XCTAssertFalse(final.answer.isEmpty, final.report)
            XCTAssertLessThanOrEqual(
                final.answer.utf8.count,
                CouncilToolProvider.maximumHandoffBytes,
                final.report
            )
        } catch {
            await engine.unload()
            throw error
        }
        await engine.unload()
    }

    /// Loads the local Qwen 3.5 package and measures a second agent pass.
    /// Off by default; set `LLMINI_REAL_QWEN_KV_CANARY=1`.
    @MainActor
    func testPhysicalQwenContinuationPrefillsOnlyTheSuffix() async throws {
        let environment = ProcessInfo.processInfo.environment
        guard environment["LLMINI_REAL_QWEN_KV_CANARY"] == "1" else {
            throw XCTSkip(
                "Physical Qwen KV canary is opt-in; set LLMINI_REAL_QWEN_KV_CANARY=1"
            )
        }
        let workspaceQwen = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Qwen3.8-27B-4bit", isDirectory: true)
        let configured = environment["LLMINI_EXTERNAL_MODEL_PACKAGE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let packageURL: URL
        if let configured, !configured.isEmpty {
            packageURL = URL(fileURLWithPath: configured, isDirectory: true)
        } else {
            packageURL = workspaceQwen
        }
        guard FileManager.default.fileExists(atPath: packageURL.path) else {
            throw XCTSkip("Qwen3.8-27B-4bit package is unavailable at \(packageURL.path)")
        }
        XCTAssertEqual(packageURL.lastPathComponent, "Qwen3.8-27B-4bit")

        let inspection = try await ModelPackageProbe.probe(at: packageURL)
        XCTAssertTrue(inspection.isLoadable, inspection.incompatibilityDescription)
        let engine = LLMEngine()
        let loaded = await engine.load(
            DiscoveredModel(inspection: inspection),
            from: packageURL
        )
        XCTAssertTrue(loaded, engine.errorMessage ?? "Qwen package failed to load")
        guard loaded else { return }

        let tools: [ToolSpec] = [[
            "type": "function",
            "function": [
                "name": "read_file",
                "description": "Read a workspace file",
                "parameters": [
                    "type": "object",
                    "properties": ["path": ["type": "string"]],
                    "required": ["path"],
                ] as [String: any Sendable],
            ] as [String: any Sendable],
        ]]
        let parameters = GenerateParameters(maxTokens: 8, temperature: 0)
        let system = """
            You are a local coding agent. Use tools when needed.
            \(String(repeating: "Keep the workspace boundary honest. ", count: 80))
            """
        let firstMessages: [Chat.Message] = [
            .user("Reply with the single word ping."),
        ]

        func drain(
            _ stream: AsyncThrowingStream<Generation, Error>
        ) async throws -> Int {
            var generated = 0
            for try await event in stream {
                if case .chunk = event { generated += 1 }
            }
            return generated
        }

        let firstStarted = ContinuousClock.now
        let firstStream = try await engine.fullHistoryAgentPassStream(
            system: system,
            messages: firstMessages,
            tools: tools,
            parameters: parameters,
            thinkingEnabled: false,
            reasoningStrength: .none
        )
        _ = try await drain(firstStream)
        let firstElapsed = AgentGenerationWatchdogPolicy.seconds(
            firstStarted.duration(to: ContinuousClock.now)
        )
        let first = try XCTUnwrap(engine.lastQwenPassMetrics)
        XCTAssertEqual(first.reusedPrefixTokens, 0, first.line)
        XCTAssertGreaterThan(first.logicalPromptTokens, 0, first.line)
        XCTAssertEqual(
            first.newlyEvaluatedTokens,
            first.logicalPromptTokens,
            first.line
        )

        let secondMessages: [Chat.Message] = [
            .user("Reply with the single word ping."),
            .assistant("ping"),
            .tool("ok", id: "call-1"),
            .user("Reply with the single word pong."),
        ]
        let secondStarted = ContinuousClock.now
        let secondStream = try await engine.fullHistoryAgentPassStream(
            system: system,
            messages: secondMessages,
            tools: tools,
            parameters: parameters,
            thinkingEnabled: false,
            reasoningStrength: .none
        )
        _ = try await drain(secondStream)
        let secondElapsed = AgentGenerationWatchdogPolicy.seconds(
            secondStarted.duration(to: ContinuousClock.now)
        )
        let second = try XCTUnwrap(engine.lastQwenPassMetrics)
        engine.completeLastQwenPass(
            generatedTokens: second.generatedTokens,
            prefillSeconds: secondElapsed,
            decodeSeconds: nil,
            toolCallCount: second.toolCallCount
        )
        let measured = try XCTUnwrap(engine.lastQwenPassMetrics)
        XCTAssertGreaterThan(
            measured.reusedPrefixTokens,
            0,
            measured.line
        )
        XCTAssertLessThan(
            measured.newlyEvaluatedTokens,
            measured.logicalPromptTokens,
            measured.line
        )
        XCTAssertNil(measured.invalidationReason, measured.line)
        XCTAssertLessThan(
            measured.newlyEvaluatedTokens,
            first.logicalPromptTokens,
            "second pass must not re-prefill the first prompt; \(measured.line); first \(firstElapsed)s second \(secondElapsed)s"
        )
        let report = """
            QWEN_KV_CANARY first \(first.line) elapsed \(String(format: "%.2f", firstElapsed))s
            QWEN_KV_CANARY second \(measured.line) elapsed \(String(format: "%.2f", secondElapsed))s
            """
        let reportURL = TestFixtureDirectory.root.appendingPathComponent(
            "QwenKVCanary-\(UUID().uuidString)-metrics.txt"
        )
        try Data(report.utf8).write(to: reportURL, options: .withoutOverwriting)
        print("QWEN_KV_CANARY metrics artifact: \(reportURL.path)")
        print(report)
        await engine.unload()
    }
}

@MainActor
private func presentationSession(for thread: ChatThread) throws -> ChatPersistenceSession {
    let context = try thread.modelContext ?? ModelContext(TemporaryChatStore.makeContainer())
    let owner = ChatPersistenceCoordinator(contexts: [context])
    let session = try owner.session(for: context, operation: "Council presentation fixture")
    if thread.modelContext == nil { try session.insert(thread) }
    return session
}

final class CancellablePrefillTests: XCTestCase {
    /// Mimics `LLMModel.prepare`: evaluates whole windows while more than one
    /// window remains and hands the rest back.
    private final class WindowedTailModel: Module, LanguageModel, @unchecked Sendable {
        var calls: [[Int]] = []
        var evaluated: [Int] = []
        var onCall: ((Int) -> Void)?

        func prepare(_ input: LMInput, cache: [KVCache], state: LMOutput.State?, windowSize: Int?) throws -> PrepareResult {
            var tokens = input.text.tokens.asArray(Int32.self).map { Int($0) }
            calls.append(tokens)
            onCall?(calls.count)
            let window = windowSize ?? 512
            while tokens.count > window {
                evaluated += tokens.prefix(window)
                tokens.removeFirst(window)
            }
            return .tokens(.init(tokens: MLXArray(tokens.map { Int32($0) })))
        }

        func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray { inputs }
        func newCache(parameters: GenerateParameters?) -> [KVCache] { [] }
    }

    /// Mimics Qwen 3.5's vision continuation: evaluates the whole piece and
    /// returns state the next piece must receive.
    private final class ContinuationStateModel: Module, LanguageModel, @unchecked Sendable {
        static let pieceKey = LMOutput.Key<Int>("test.piece")
        var shapes: [[Int]] = []
        var receivedPieces: [Int?] = []

        func prepare(_ input: LMInput, cache: [KVCache], state: LMOutput.State?, windowSize: Int?) throws -> PrepareResult {
            shapes.append(input.text.tokens.shape)
            let previous = state?[Self.pieceKey]
            receivedPieces.append(previous)
            var next = LMOutput.State()
            next[Self.pieceKey] = (previous ?? 0) + 1
            return .logits(LMOutput(logits: MLXArray([Float(0)]), state: next))
        }

        func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray { inputs }
        func newCache(parameters: GenerateParameters?) -> [KVCache] { [] }
    }

    private final class ScriptedRemainderModel: Module, LanguageModel, @unchecked Sendable {
        let remainder: ([Int]) -> [Int]
        var calls = 0
        init(remainder: @escaping ([Int]) -> [Int]) { self.remainder = remainder }

        func prepare(_ input: LMInput, cache: [KVCache], state: LMOutput.State?, windowSize: Int?) throws -> PrepareResult {
            calls += 1
            let tokens = input.text.tokens.asArray(Int32.self).map { Int($0) }
            return .tokens(.init(tokens: MLXArray(remainder(tokens).map { Int32($0) })))
        }

        func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray { inputs }
        func newCache(parameters: GenerateParameters?) -> [KVCache] { [] }
    }

    func testTextModelIsFedInOrderAndTheIteratorGetsOnlyTheLastPiece() throws {
        let prompt = Array(0..<5_000)
        let model = WindowedTailModel()
        let remainder = try MLXCancellablePrefill.run(
            tokens: prompt, preparedShape: [prompt.count], model: model, cache: [], windowSize: 512
        )

        XCTAssertEqual(model.evaluated + remainder.tokens, prompt, "every token exactly once, in order")
        XCTAssertLessThanOrEqual(remainder.tokens.count, MLXCancellablePrefill.pieceTokenCount(windowSize: 512))
        XCTAssertGreaterThan(remainder.tokens.count, 0)
        XCTAssertTrue(model.calls.allSatisfy { $0.count <= 1_024 })
        XCTAssertEqual(model.calls.count, (5_000 - 1_024 + 511) / 512)
    }

    func testShortPromptKeepsTheSinglePrefill() throws {
        let model = WindowedTailModel()
        let prompt = Array(0..<1_024)
        let progress = PromptProcessingProgress()
        let remainder = try MLXCancellablePrefill.run(
            tokens: prompt, preparedShape: [prompt.count], model: model, cache: [], windowSize: 512,
            promptProgress: progress
        )
        XCTAssertEqual(remainder.tokens, prompt)
        XCTAssertTrue(model.calls.isEmpty)
        XCTAssertNil(remainder.state)
        XCTAssertNil(progress.percentage, "The iterator's unobserved final piece must stay indeterminate")
    }

    func testProgressCountsOnlyEvaluatedSuffixTokens() throws {
        let model = WindowedTailModel()
        let suffix = Array(8_000..<9_500)
        let progress = PromptProcessingProgress()
        model.onCall = { _ in
            XCTAssertNil(progress.percentage, "A submitted piece is not completed prefill")
        }
        let remainder = try MLXCancellablePrefill.run(
            tokens: suffix, preparedShape: [suffix.count], model: model, cache: [], windowSize: 512,
            promptProgress: progress
        )

        XCTAssertEqual(model.evaluated.count, 512)
        XCTAssertEqual(remainder.tokens.count, 988)
        XCTAssertEqual(progress.percentage, 34, "The cached prefix is excluded from this pass's work")
    }

    func testProgressCountsTheWholePieceWhenPrepareReturnsLogits() throws {
        let model = ContinuationStateModel()
        let prompt = Array(0..<1_500)
        let progress = PromptProcessingProgress()
        let remainder = try MLXCancellablePrefill.run(
            tokens: prompt, preparedShape: [1, prompt.count], model: model, cache: [], windowSize: 512,
            promptProgress: progress
        )

        XCTAssertEqual(remainder.tokens.count, 476)
        XCTAssertEqual(progress.percentage, 68)
    }

    func testContinuationStateReachesEveryPieceAndTheIterator() throws {
        let model = ContinuationStateModel()
        let prompt = Array(0..<10_000)
        let remainder = try MLXCancellablePrefill.run(
            tokens: prompt, preparedShape: [1, prompt.count], model: model, cache: [], windowSize: 2_048
        )

        // Qwen 3.5's configured 2,048 window is capped at 512 for the pieces.
        XCTAssertEqual(model.receivedPieces, [nil] + (1...8).map { $0 })
        XCTAssertEqual(model.shapes, Array(repeating: [1, 1_024], count: 9))
        XCTAssertEqual(remainder.tokens, Array(9_216..<10_000))
        XCTAssertEqual(remainder.state?[ContinuationStateModel.pieceKey], 9)
        XCTAssertEqual(MLXCancellablePrefill.pieceWindow(configured: 2_048), 512)
        XCTAssertEqual(MLXCancellablePrefill.pieceWindow(configured: 256), 256)
        XCTAssertEqual(MLXCancellablePrefill.pieceWindow(configured: nil), 512)
    }

    func testStopBetweenPiecesEndsThePrefill() async throws {
        let model = WindowedTailModel()
        let prompt = Array(0..<20_000)
        let task = Task.detached {
            model.onCall = { call in
                if call == 2 { withUnsafeCurrentTask { $0?.cancel() } }
            }
            let remainder = try MLXCancellablePrefill.run(
                tokens: prompt, preparedShape: [prompt.count], model: model, cache: [], windowSize: 512
            )
            return remainder.tokens.count
        }
        do {
            _ = try await task.value
            XCTFail("A cancelled prefill must not finish the prompt")
        } catch is CancellationError {}
        XCTAssertEqual(model.calls.count, 2, "no piece starts after Stop")
        XCTAssertEqual(model.evaluated.count, 1_024)
    }

    func testAModelThatEvaluatesNothingKeepsTheWholePromptForTheIterator() throws {
        let model = ScriptedRemainderModel { $0 }
        let prompt = Array(0..<3_000)
        let progress = PromptProcessingProgress()
        let remainder = try MLXCancellablePrefill.run(
            tokens: prompt, preparedShape: [prompt.count], model: model, cache: [], windowSize: 512,
            promptProgress: progress
        )
        XCTAssertEqual(remainder.tokens, prompt)
        XCTAssertEqual(model.calls, 1)
        XCTAssertNil(progress.percentage, "This model offers no completed chunk to measure")
    }

    func testARemainderThatIsNotThePieceEndIsRefused() {
        let model = ScriptedRemainderModel { _ in [7, 7, 7] }
        XCTAssertThrowsError(try MLXCancellablePrefill.run(
            tokens: Array(0..<3_000), preparedShape: [3_000], model: model, cache: [], windowSize: 512
        ))
    }
}

extension ModelCapabilitiesTests {
    func testBuild293ContextPluralEntriesCoverEveryShippedLocaleAndKeepPlaceholders() throws {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        let catalog = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: root.appendingPathComponent("LLMini/Localizable.xcstrings"))) as? [String: Any])
        let strings = try XCTUnwrap(catalog["strings"] as? [String: [String: Any]])
        let categories: [String: Set<String>] = [
            "en": ["one", "other"], "de": ["one", "other"], "nl": ["one", "other"],
            "tr": ["one", "other"], "hi": ["one", "other"],
            "es": ["one", "many", "other"], "fr": ["one", "many", "other"],
            "it": ["one", "many", "other"], "pt-BR": ["one", "many", "other"],
            "ru": ["one", "few", "many", "other"], "uk": ["one", "few", "many", "other"], "pl": ["one", "few", "many", "other"],
            "ja": ["other"], "ko": ["other"], "id": ["other"], "vi": ["other"],
            "th": ["other"], "zh-Hans": ["other"], "zh-Hant": ["other"]]
        for key in ["%lld tokens", "%lld tokens until compaction", "Context window: %lld tokens"] {
            let localized = try XCTUnwrap(strings[key]?["localizations"] as? [String: [String: Any]])
            XCTAssertEqual(Set(localized.keys), Set(categories.keys))
            for (language, expected) in categories {
                let variations = try XCTUnwrap(localized[language]?["variations"] as? [String: Any])
                let plural = try XCTUnwrap(variations["plural"] as? [String: [String: Any]])
                XCTAssertEqual(Set(plural.keys), expected, "\(language): \(key)")
                for entry in plural.values {
                    let unit = try XCTUnwrap(entry["stringUnit"] as? [String: String])
                    XCTAssertEqual(unit["state"], "translated")
                    XCTAssertEqual(unit["value"]?.components(separatedBy: "%lld").count, 2)
                }
            }
        }
    }

    func testBuild293CompiledContextPluralsSelectNativeIntegerForms() throws {
        let counts = [0, 1, 2, 5, 11, 21, 22, 25, 101, 102]
        let languages = ["en", "ru", "de", "es", "fr", "it", "pt-BR", "nl", "pl", "uk", "tr", "zh-Hans", "zh-Hant", "ja", "ko", "hi", "id", "vi", "th"]
        for language in languages {
            let path = try XCTUnwrap(Bundle.main.path(forResource: language, ofType: "lproj"), language)
            let bundle = try XCTUnwrap(Bundle(path: path)), locale = Locale(identifier: language)
            for count in counts {
                let tokens = String(localized: "\(count) tokens", bundle: bundle, locale: locale)
                let countdown = String(localized: "\(count) tokens until compaction", bundle: bundle, locale: locale)
                let window = String(localized: "Context window: \(count) tokens", bundle: bundle, locale: locale)
                for value in [tokens, countdown, window] {
                    XCTAssertTrue(value.contains(String(count)), "\(language): \(count): \(value)")
                    XCTAssertFalse(value.contains("%lld"))
                }
                if ["ru", "uk", "pl", "en"].contains(language) {
                    let one = count % 10 == 1 && count % 100 != 11
                    let few = (2...4).contains(count % 10) && !(12...14).contains(count % 100)
                    let suffix: String
                    switch language {
                    case "ru": suffix = one ? "токен" : few ? "токена" : "токенов"
                    case "uk": suffix = one ? "токен" : few ? "токени" : "токенів"
                    case "pl": suffix = count == 1 ? "token" : few ? "tokeny" : "tokenów"
                    default: suffix = count == 1 ? "token" : "tokens"
                    }
                    XCTAssertEqual(tokens, "\(count) \(suffix)", language)
                    if language == "ru" || language == "uk" {
                        XCTAssertTrue(countdown.hasSuffix("\(count) \(suffix)"), countdown)
                        XCTAssertTrue(window.hasSuffix("\(count) \(suffix)"), window)
                    }
                }
            }
        }
    }
}

extension ModelCapabilitiesTests {
    func testMemorySamplingBalancesMachHostSendReferences() throws {
        let host = mach_host_self()
        defer { mach_port_deallocate(mach_task_self_, host) }
        var before: mach_port_urefs_t = 0
        XCTAssertEqual(mach_port_get_refs(mach_task_self_, host, MACH_PORT_RIGHT_SEND, &before), KERN_SUCCESS)
        for _ in 0..<256 { XCTAssertNotNil(SystemMemoryMetrics.vmStatistics()) }
        var after: mach_port_urefs_t = 0
        XCTAssertEqual(mach_port_get_refs(mach_task_self_, host, MACH_PORT_RIGHT_SEND, &after), KERN_SUCCESS)
        XCTAssertEqual(after, before, "Each memory sample must return its acquired host send reference")
    }

}
