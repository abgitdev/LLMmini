import MLXLMCommon
import XCTest
import Tokenizers
@testable import LLMini

final class AgentActionPromisePolicyTests: XCTestCase {
    /// Regression answers that promise an action without making a tool call.
    private static let ownerPromises = [
        "<think>Let me run build_app.sh via kind: script.</think>\n\nПонял вашу задачу — нужно, чтобы ярлык на рабочем столе **открылся**, а не лежал мертвым грузом. Разберёмся по шагам.\n\nЧтобы ярлык заработал, приложение нужно сначала **собрать в .app и положить на рабочий стол**. Запуск выполняется командой `open` (это то, что делает системный ярлык при двойном клике).\n\nСначала соберу приложение на ваш рабочий стол (без запуска), чтобы убедиться, что bundle создан.",
        "<think>Let me build the app.</think>\n\nСобираю приложение и кладу bundle на рабочий стол через build-скрипт.",
        "<think>Let me investigate.</think>\n\nСейчас разберусь — соберу приложение и проверю, появился ли bundle на рабочем столе.",
    ]

    func testOwnerRunsThatOnlyPromisedAreRecognized() {
        for answer in Self.ownerPromises {
            XCTAssertNotNil(AgentActionPromisePolicy.promise(in: answer), answer)
        }
        XCTAssertEqual(
            AgentActionPromisePolicy.promise(in: Self.ownerPromises[1]),
            "Собираю приложение и кладу bundle на рабочий стол через build-скрипт."
        )
    }

    func testEnglishAnnouncementsAreRecognized() {
        for answer in [
            "Let me run the build script now.",
            "I'll build the app and copy it to the Desktop.",
            "I'm going to check the Package.swift first:",
            "I'm building the release bundle.",
            "Now let's fix the crash in cell(row:column:).",
            "The folder has a build script. I will run it to create Минёр.app on the Desktop.",
        ] {
            XCTAssertNotNil(AgentActionPromisePolicy.promise(in: answer), answer)
        }
    }

    func testReportsExplanationsOffersAndQuestionsAreNotPromises() {
        for answer in [
            "Готово: собрал приложение, Минёр.app лежит на рабочем столе.",
            "Приложение запускается двойным щелчком по Минёр.app.",
            "Я не могу запустить приложение: команды в этом чате запрещены. Разрешите команды в настройках чата.",
            "Если хотите, соберу его ещё раз.",
            "Собрать приложение ещё раз?",
            "Build succeeded and the window opened with a 9×9 board.",
            "Let me know if you want another difficulty level.",
            "I can't run commands here because the chat does not allow them.",
            "I'll need your approval to run the script.",
            "If you'd like, I'll add sounds next.",
            "Here is the fix:\n```swift\n// Let me explain: соберу позже\nlet x = 1\n```",
            "Не соберу его без Package.swift: файла нет в папке.",
            "<think>I'll run the script.</think>\n\nThe script failed because Xcode is not installed.",
        ] {
            XCTAssertNil(AgentActionPromisePolicy.promise(in: answer), answer)
        }
    }

    func testOnlyTheEndOfTheAnswerDecides() {
        let answer = "Сначала соберу проект.\n\nСборка прошла, приложение лежит на рабочем столе. Проверено запуском."
        XCTAssertNil(AgentActionPromisePolicy.promise(in: answer))
    }

    func testTrailingStepHeadingsAnnounceWorkBeforeAnyAction() {
        for heading in [
            "Step 1: Getting current scene information",
            "**Step 1: Getting current scene information**",
            "### Step 1 — Getting current scene information",
            "Шаг 1: Получение информации о сцене",
            "1. Getting the scene info:",
            "### **Шаг 1 — Получение информации о сцене:**",
        ] {
            XCTAssertNotNil(AgentActionPromisePolicy.promise(in: "I have a plan.\n\n" + heading, hasActed: false), heading)
            XCTAssertNil(AgentActionPromisePolicy.promise(in: heading, hasActed: true), heading)
        }
    }

    func testStepHeadingIsNotAPromiseWhenItContainsOrIntroducesAnAnswer() {
        for answer in [
            "**Step 1: Getting current scene information**\nThe scene contains a cube.",
            "Step 1: Getting current scene information\n\nWhich scene should I inspect?",
            "Step 1: Scene inspected. The scene contains a cube.",
            "Step 2: Summary",
            "### Step 2 — Final object list",
            "> Step 1: Getting current scene information",
            "\"Step 1: Getting current scene information\"",
            "```text\nStep 1: Getting current scene information\n```",
            "Step 1: Getting current scene information\n```json\n[]\n```",
        ] {
            XCTAssertNil(AgentActionPromisePolicy.promise(in: answer, hasActed: false), answer)
        }
    }

    func testTrailingStepCompletionTitlesAreFinalStatus() {
        for answer in ["Step 3: Done", "### Step 4 — Completed", "2. All done:",
                       "Шаг 3: Готово", "**Шаг 2 — Завершено**", "Шаг 5: Выполнен"] {
            XCTAssertFalse(AgentActionPromisePolicy.endsWithStepHeading(answer), answer)
        }
        XCTAssertTrue(AgentActionPromisePolicy.endsWithStepHeading("Step 3: Complete the upload"))
        XCTAssertTrue(AgentActionPromisePolicy.endsWithStepHeading("Шаг 3: Завершение проверки"))
    }

    func testMarkdownCodeCannotExposeAnApparentStepHeading() {
        for answer in [
            "Here is the example:\n\n    Step 1: Parse the header",
            "Here is the example:\n\n\tStep 1: Parse the header",
            "~~~~text\n~~~\nStep 1: Parse the header",
            "````text\n```` still inside\nStep 1: Parse the header",
            "~~~~text\n    ~~~~\nStep 1: Parse the header",
            "    Step 1: Parse the header",
        ] {
            XCTAssertFalse(AgentActionPromisePolicy.endsWithStepHeading(answer), answer)
            XCTAssertNil(AgentActionPromisePolicy.promise(in: answer, hasActed: false), answer)
        }
        for answer in ["   Step 1: Parse the header", "~~~text\nexample\n~~~~ \t\nStep 1: Parse the header"] {
            XCTAssertTrue(AgentActionPromisePolicy.endsWithStepHeading(answer), answer)
        }
        XCTAssertNil(AgentActionPromisePolicy.promise(in: "<think>Show an example.</think>\n\n    Step 1: Parse the header",
                                                      hasActed: false))
    }

    func testDeliveredResultsAndQuotedPromisesAreNotActionAnnouncements() {
        for answer in [
            "I'll build the package. The build and all tests passed; commit abc123 is recorded.",
            "Сначала соберу проект. Сборка и тесты прошли, изменения сохранены в коммите abc123.",
            "The package is built, tested, and committed. I'll end with the final answer.",
            "The requested function is complete. I'll summarize and end.",
            "The task is done, so I'll deliver the final answer.",
            "The log contains the text \"I will run the build\".",
            "\"I'll run the build now.\"",
            "`I'll run the build now.`",
            "Журнал содержит фразу «соберу приложение».",
            "The emitted message is:\n> I'll run the build now.",
            "I'll show the pure function:\n```swift\nfunc sum(_ values: [Int]) -> Int { values.reduce(0, +) }\n```",
            "I'll show the pure function:\n~~~swift\nfunc sum(_ values: [Int]) -> Int { values.reduce(0, +) }\n~~~",
        ] {
            XCTAssertNil(AgentActionPromisePolicy.promise(in: answer), answer)
        }
    }

    func testUnfinishedActionAfterAResultStillNeedsAContinuation() {
        for answer in [
            "The package builds. I'll run the tests now.",
            "The tests pass. I'll create the commit next.",
            "Сборка прошла. Теперь проверю тесты.",
            "I'll deliver the final answer.",
        ] {
            XCTAssertNotNil(AgentActionPromisePolicy.promise(in: answer), answer)
        }
    }

    func testObservationsAreNotActions() {
        let observation = ["list_files", "read_file", "git_status"].map(Self.result)
        XCTAssertFalse(AgentActionPromisePolicy.hasTakenAction(observation))
        for action in ["run_project_command", "write_file", "launch_app", "mcp.s01.custom", "run_command"] {
            XCTAssertTrue(AgentActionPromisePolicy.hasTakenAction(observation + [Self.result(action)]), action)
        }
    }

    func testReminderNamesThePromise() {
        let reminder = AgentActionPromisePolicy.reminderPrompt(promise: "Собираю приложение.")
        XCTAssertTrue(reminder.contains("\"Собираю приложение.\""))
        XCTAssertTrue(reminder.contains("explain what remains incomplete"))
        XCTAssertFalse(reminder.contains("load_tools"))
    }

    private static func result(_ name: String) -> AgentRuntime.ToolResult {
        AgentRuntime.ToolResult(
            callID: UUID(), toolName: name, content: "ok", error: nil,
            startedAt: .now, finishedAt: .now, attempt: 1, wasTruncated: false
        )
    }

    /// the reasoning budget closes an open reasoning block after the
    /// budget, forces the closing note and tag once, and never fires outside
    /// reasoning.
    func testReasoningBudgetForcesTheClosingTagOnceAfterTheBudget() {
        let tracker = ReasoningBudgetTracker(budget: 3, openIDs: [100], closeID: 101, forced: [7, 8, 101], opened: true)
        for token in [1, 2] {
            tracker.observe(token)
            XCTAssertNil(tracker.nextForcedToken())
        }
        tracker.observe(3)
        XCTAssertEqual(tracker.nextForcedToken(), 7)
        tracker.observe(7)
        XCTAssertEqual(tracker.nextForcedToken(), 8)
        tracker.observe(8)
        XCTAssertEqual(tracker.nextForcedToken(), 101)
        tracker.observe(101)
        XCTAssertFalse(tracker.inside)
        for token in [100, 1, 2, 3, 4] { tracker.observe(token) }
        XCTAssertNil(tracker.nextForcedToken(), "The budget fires once per step")

        let answering = ReasoningBudgetTracker(budget: 2, openIDs: [100], closeID: 101, forced: [101], opened: false)
        for token in [1, 2, 3, 4] { answering.observe(token) }
        XCTAssertNil(answering.nextForcedToken(), "Answer text is never cut")
        XCTAssertTrue(ReasoningBudgetPolicy.opensReasoning(renderedSuffix: "<|im_start|>assistant\n<think>\n"))
        XCTAssertFalse(ReasoningBudgetPolicy.opensReasoning(renderedSuffix: "<|im_start|>assistant\n<think>\n\n</think>\n\n"))
    }

    /// Gemma 4's empty thought blocks are neither a reasoning loop
    /// nor allowed to repeat once the pass's thought has closed.
    func testGemmaEmptyThoughtBlocksAreRefusedAndNotCountedAsALoop() {
        let tracker = ReasoningBudgetTracker(budget: .max, openIDs: [100], closeID: 101, forced: [101],
                                             opened: false, bansReopening: true)
        XCTAssertFalse(tracker.refusesOpening, "the pass may open its first thought")
        for token in [100, 5, 6, 101] { tracker.observe(token) }
        XCTAssertTrue(tracker.refusesOpening)
        XCTAssertNil(tracker.nextForcedToken())
        let qwen = ReasoningBudgetTracker(budget: 8, openIDs: [100], closeID: 101, forced: [101], opened: false)
        for token in [100, 101] { qwen.observe(token) }
        XCTAssertFalse(qwen.refusesOpening)

        var guardLoop = AgentPassRepetitionDetector()
        guardLoop.consume(String(repeating: "<channel|><|channel>thought\n\n", count: 6))
        XCTAssertFalse(guardLoop.detected)
        guardLoop.consume(String(repeating: "Wait, I need to check the folder again.\n", count: 4))
        XCTAssertFalse(guardLoop.detected, "Four short repeated lines are not sufficient evidence")
    }

    /// a Gemma 4 tool turn gets its own thought back as
    /// `reasoning_content`; nothing else ever sees the carrier markers.
    func testToolTurnReasoningReachesTheTemplateOnlyAsReasoningContent() throws {
        XCTAssertEqual(ToolTurnReasoningCarrier.thought(in: "<think>\n plan A \n</think>call<think></think><think>B"),
                       "plan A\n\nB")
        XCTAssertEqual(ToolTurnReasoningCarrier.wrap("  ", content: "text"), "text")

        let call = ToolCall(function: .init(name: "list_files", arguments: ["depth": .int(1)]), id: "c1")
        let messages: [Chat.Message] = [
            .system("rules"), .user("task"),
            .assistant(ToolTurnReasoningCarrier.wrap("look first", content: ""), toolCalls: [call]),
            .tool("(empty)", id: "c1"),
        ]
        XCTAssertEqual(ToolTurnReasoningCarrier.split(messages[2].content).reasoning, "look first")
        let raw = try XCTUnwrap(ToolTurnReasoningCarrier.templateMessages(messages))
        XCTAssertEqual(raw.count, 4)
        XCTAssertEqual(raw[2]["reasoning_content"] as? String, "look first")
        XCTAssertEqual(raw[2]["content"] as? String, "")
        XCTAssertNotNil(raw[2]["tool_calls"])
        XCTAssertEqual(raw[3]["tool_call_id"] as? String, "c1")
        XCTAssertNil(raw[1]["reasoning_content"])
        XCTAssertNil(ToolTurnReasoningCarrier.templateMessages(ToolTurnReasoningCarrier.stripped(messages)))
        XCTAssertFalse(ToolTurnReasoningCarrier.stripped(messages).contains {
            $0.content.contains(ToolTurnReasoningCarrier.open) })
    }

    /// A reloaded model gets its observations back at the ordinary size.
    func testRestoredModelRecoveryKeepsStandardObservationBudgets() {
        let restored = MLXFullHistoryTranscriptPolicy.recoveryBudgets(
            backoffLevel: MLXFullHistoryTranscriptPolicy.restoredModelBackoffLevel)
        XCTAssertEqual(restored.aggregate, MLXFullHistoryTranscriptPolicy.standardAggregateToolResultBytes)
        XCTAssertEqual(restored.single, MLXFullHistoryTranscriptPolicy.standardSingleToolResultBytes)
        XCTAssertEqual(MLXFullHistoryTranscriptPolicy.recoveryBudgets(backoffLevel: 0).aggregate,
                       MLXFullHistoryTranscriptPolicy.recoveryAggregateToolResultBytes)
    }
    // Independent minimal templates exercise the two last-user policies.
    private var interleavedTemplate: String {
        """
        {% set ns = namespace(last_query_index=-1) %}
        {% for message in messages %}{% if message.role == 'user' %}{% set ns.last_query_index = loop.index0 %}{% endif %}{% endfor %}
        {% for message in messages %}
        {{ message.role }}:
        {% if message.role == 'assistant' and (preserve_thinking or loop.index0 > ns.last_query_index) %}
        {% if message.reasoning_content %}<think>{{ message.reasoning_content }}</think>{% endif %}
        {% endif %}
        {{ message.content }}
        {% if message.tool_calls %}{{ message.tool_calls | tojson }}{% endif %}
        {% endfor %}
        """
    }

    private func renderReasoning(_ messages: [MLXLMCommon.Message], template: String? = nil) throws -> String {
        try ChatTemplateRenderer.render(template: template ?? interleavedTemplate,
            context: ["messages": messages, "add_generation_prompt": false])
    }

    func testInterleavedTemplateSelectsSupportWithoutArchitecture() throws {
        XCTAssertEqual(ToolTurnReasoningCarrier.fields(in: interleavedTemplate), ["reasoning_content"])
        let ornith = interleavedTemplate.replacingOccurrences(of: "preserve_thinking or ", with: "")
        XCTAssertEqual(ToolTurnReasoningCarrier.fields(in: ornith), ["reasoning_content"])
        let alias = ornith.replacingOccurrences(of: "reasoning_content", with: "thinking")
        XCTAssertEqual(ToolTurnReasoningCarrier.fields(in: alias), ["thinking"])
        let raw: [MLXLMCommon.Message] = [["role": "user", "content": "task"],
            ["role": "assistant", "content": ToolTurnReasoningCarrier.wrap("plan", content: "act")]]
        XCTAssertTrue(try renderReasoning(ToolTurnReasoningCarrier.project(raw, fields: ["thinking"]), template: alias).contains("<think>plan</think>"))
    }

    func testUnsupportedTemplateAndMentionOnlyDoNotCarry() throws {
        for template in ["{% for m in messages %}{{ m.content }}{% endfor %}",
            "{# reasoning_content #}{{ messages[0].content }}",
            "{% for m in messages %}{% if m.reasoning_content %}yes{% endif %}{% endfor %}"] {
            XCTAssertEqual(ToolTurnReasoningCarrier.fields(in: template), [])
            let raw: [MLXLMCommon.Message] = [["role": "assistant",
                "content": ToolTurnReasoningCarrier.wrap("private plan", content: "plain")]]
            let projected = ToolTurnReasoningCarrier.project(raw, fields: [])
            XCTAssertEqual(projected[0]["content"] as? String, "plain")
            XCTAssertNil(projected[0]["reasoning_content"])
        }
    }

    func testReasoningOnlyWithinCurrentToolChainAndStablePrefix() throws {
        let first = ToolCall(function: .init(name: "read_file", arguments: ["path": .string("a")]), id: "c1")
        let second = ToolCall(function: .init(name: "read_file", arguments: ["path": .string("b")]), id: "c2")
        let messages: [Chat.Message] = [.user("old"),
            .assistant(ToolTurnReasoningCarrier.wrap("OLD_THOUGHT", content: "old answer")), .user("task"),
            .assistant(ToolTurnReasoningCarrier.wrap("FIRST_THOUGHT", content: "<think>FIRST_THOUGHT</think>Read."), toolCalls: [first]),
            .tool("a", id: "c1")]
        let fields = ToolTurnReasoningCarrier.fields(in: interleavedTemplate)
        let raw = DefaultMessageGenerator().generate(messages: messages)
        let before = ToolTurnReasoningCarrier.project(raw, fields: fields)
        let rendered = try self.renderReasoning(before)
        XCTAssertFalse(rendered.contains("OLD_THOUGHT"))
        XCTAssertEqual(rendered.components(separatedBy: "FIRST_THOUGHT").count, 2)
        let appended = raw + DefaultMessageGenerator().generate(messages: [
            .assistant(ToolTurnReasoningCarrier.wrap("SECOND_THOUGHT", content: ""), toolCalls: [second]), .tool("b", id: "c2")])
        let after = ToolTurnReasoningCarrier.project(appended, fields: fields)
        XCTAssertTrue(try renderReasoning(after).hasPrefix(rendered))
        XCTAssertEqual(try renderReasoning(ToolTurnReasoningCarrier.project(before, fields: fields)), rendered)
        let newUser = ToolTurnReasoningCarrier.project(appended + [["role": "user", "content": "next"]], fields: fields)
        XCTAssertEqual(newUser[3]["reasoning_content"] as? String, "FIRST_THOUGHT")
        XCTAssertEqual(newUser[5]["reasoning_content"] as? String, "SECOND_THOUGHT")
        XCTAssertFalse(try renderReasoning(newUser).contains("FIRST_THOUGHT"))
        XCTAssertFalse(try renderReasoning(newUser).contains("SECOND_THOUGHT"))
    }

    func testReasoningRetainsWholeAcceptedOutputAndPreservesMediaParts() throws {
        let wrapped = ToolTurnReasoningCarrier.wrap(String(repeating: "🙂", count: 20_000), content: "answer")
        let thought = try XCTUnwrap(ToolTurnReasoningCarrier.split(wrapped).reasoning)
        XCTAssertEqual(thought, String(repeating: "🙂", count: 20_000))
        XCTAssertLessThanOrEqual(thought.utf8.count, ToolTurnReasoningCarrier.maximumSourceBytes)
        let raw: [MLXLMCommon.Message] = [["role": "user", "content": "task"],
            ["role": "assistant", "content": [["type": "text", "text": wrapped], ["type": "image"]]]]
        let projected = ToolTurnReasoningCarrier.project(raw, fields: ["reasoning_content"])
        XCTAssertEqual(projected[1]["reasoning_content"] as? String, thought)
        let parts = try XCTUnwrap(projected[1]["content"] as? [[String: String]])
        XCTAssertEqual(parts, [["type": "text", "text": "answer"], ["type": "image"]])
    }

    func testExternalWireCarriesCurrentThoughtAndRetainsStableHistory() throws {
        let call = ToolCall(function: .init(name: "read_file", arguments: [:]), id: "c1")
        let messages: [Chat.Message] = [.user("old"),
            .assistant(ToolTurnReasoningCarrier.wrap("old thought", content: "old answer")), .user("task"),
            .assistant(ToolTurnReasoningCarrier.wrap("plan", content: "<think>plan</think>"), toolCalls: [call]), .tool("result", id: "c1")]
        let first = try ExternalAgentProtocol.Prompt(messages: messages, tools: [], template: [:], dialect: .tokenizer,
            reasoningFields: ToolTurnReasoningCarrier.fields(in: interleavedTemplate))
        XCTAssertEqual(first.messages[1].reasoning_content, "old thought")
        XCTAssertEqual(first.messages[3].reasoning_content, "plan")
        XCTAssertEqual(first.messages[3].content, "")
        let second = try ExternalAgentProtocol.Prompt(messages: messages + [.assistant("done")], tools: [], template: [:], dialect: .tokenizer)
        let encoder = JSONEncoder(); encoder.outputFormatting = [.sortedKeys]
        XCTAssertEqual(try encoder.encode(first.messages), try encoder.encode(Array(second.messages.prefix(messages.count))))
        let unsupported = try ExternalAgentProtocol.Prompt(messages: messages, tools: [], template: [:], dialect: .tokenizer, reasoningFields: [])
        XCTAssertNil(unsupported.messages[3].reasoning_content)
        XCTAssertFalse(String(decoding: try encoder.encode(unsupported), as: UTF8.self).contains(ToolTurnReasoningCarrier.open))
    }

    func testGGUFStructuredHistoryCarriesThoughtThroughCompaction() throws {
        let call = ToolCall(function: .init(name: "read_file", arguments: [:]), id: "c1")
        var assistant = GGUFChatMessage(role: "assistant", content: "wire", recipient: "read_file")
        assistant.toolCalls = [call]; assistant.nativeContent = ""; assistant.reasoningContent = "plan"
        var result = GGUFChatMessage(role: "tool", content: "result", name: "read_file")
        result.toolCallID = "c1"; result.nativeContent = "result"
        let messages = [GGUFChatMessage(role: "user", content: "task"), assistant, result]
        let projected = GGUFChatMessage.templateMessages(messages, fields: ["reasoning_content"])
        XCTAssertEqual(projected[1]["reasoning_content"] as? String, "plan")
        XCTAssertNotNil(projected[1]["tool_calls"])
        XCTAssertEqual(projected[2]["tool_call_id"] as? String, "c1")
        let compact = GGUFAgentTranscriptPolicy.modelMessages(from: messages)
        XCTAssertEqual(try renderReasoning(GGUFChatMessage.templateMessages(compact, fields: ["reasoning_content"])), try renderReasoning(projected))
        let next = messages + [GGUFChatMessage(role: "user", content: "next")]
        XCTAssertEqual(GGUFChatMessage.templateMessages(next, fields: ["reasoning_content"])[1]["reasoning_content"] as? String, "plan")
        XCTAssertNil(GGUFChatMessage.templateMessages(messages, fields: [])[1]["reasoning_content"])
    }

    func testPrefilledThoughtOpenerAndGemmaChannelAreCarried() {
        XCTAssertEqual(ToolTurnReasoningCarrier.thought(in: "plan</think>call"), "plan")
        XCTAssertEqual(ToolTurnReasoningCarrier.thought(in: "<think>plan</think>call", preOpened: true), "plan")
        XCTAssertEqual(ToolTurnReasoningCarrier.thought(in: "retained prefix", preOpened: true), "retained prefix")
        XCTAssertEqual(ToolTurnReasoningCarrier.thought(in: "<|channel>thought\nplan<channel|>call"), "plan")
        XCTAssertFalse(ToolTurnReasoningCarrier.thought(in: String(repeating: "x", count: 70_000) + "</think>call").isEmpty)
    }

    func testGemmaStyleTemplateCompactionPreservesRecentActionsAndSummarizesOlderTurns() throws {
        let task = "Edit the file"
        var messages: [Chat.Message] = [.system("system"), .user(task)]
        for index in 0..<20 {
            let call = ToolCall(function: .init(name: "patch", arguments: ["path": .string("App.swift"),
                "old_string": .string("old"), "new_string": .string("new")]), id: "call-\(index)")
            messages += [.assistant(ToolTurnReasoningCarrier.wrap(ToolTurnReasoningCarrier.thought(in: "<|channel>thought\nplan-\(index)<channel|>"), content: ""), toolCalls: [call]),
                         .tool(AgentToolbox.updatedRegion(path: "App.swift", before: "old", after: "new") + " observation-\(index)", id: call.id)]
        }
        let compact = AgentMeasuredTranscriptPolicy.compact(messages, task: task)
        let projected = try XCTUnwrap(ToolTurnReasoningCarrier.templateMessages(compact))
        let template = "{% for m in messages %}<start_of_turn>{{ m.role }}\n{% if m.reasoning_content %}<|channel>thought\n{{ m.reasoning_content }}<channel|>{% endif %}{{ m.content }}{% if m.tool_calls %}{{ m.tool_calls | tojson }}{% endif %}<end_of_turn>{% endfor %}"
        let rendered = try ChatTemplateRenderer.render(template: template,
            context: ["messages": projected, "add_generation_prompt": false])
        for index in 12..<20 { XCTAssertTrue(rendered.contains("plan-\(index)")); XCTAssertTrue(rendered.contains("call-\(index)")) }
        XCTAssertTrue(rendered.contains("Earlier exchanges summarized"))
        XCTAssertTrue(rendered.contains("observation-19"))
        XCTAssertTrue(rendered.contains("1 | new"))
        XCTAssertLessThan(compact.count, messages.count)
        XCTAssertEqual(AgentToolbox.updatedRegion(path: "x", before: "a\nb\nc", after: "a\nc"),
                       "\n[x · updated region, lines 1–2]\n1 | a\n2 | c")
        let bounded = AgentToolbox.updatedRegion(path: "x", before: "", after: String(repeating: "changed\n", count: 1000))
        XCTAssertLessThan(bounded.utf8.count, 8500)
        XCTAssertTrue(bounded.contains("Region shortened"))
    }

    func testReasoningBudgetIsOnlyExplicitAndCheckpointAdaptsToHeadroom() {
        let defaults = MemoryOnlyTestDefaults()
        XCTAssertLessThan(AgentToolbox.readBudget(contextTokens: 8192), AgentToolbox.readBudget(contextTokens: 262144))
        XCTAssertEqual(AgentToolbox.readBudget(contextTokens: 262144), AgentToolbox.maxReadPageBytes)
        XCTAssertNil(ReasoningBudgetPolicy.tokens(defaults))
        defaults.set(2048, forKey: ReasoningBudgetPolicy.key)
        XCTAssertEqual(ReasoningBudgetPolicy.tokens(defaults), 2048)
        defaults.removeObject(forKey: ReasoningBudgetPolicy.key)
        let gib: UInt64 = 1_073_741_824
        XCTAssertGreaterThan(MLXPromptCheckpointPolicy.budget(physical: 64 * gib, used: 16 * gib), 3 * Int(gib))
        XCTAssertEqual(MLXPromptCheckpointPolicy.budget(physical: 16 * gib, used: 16 * gib), 0)
        XCTAssertEqual(MLXPromptCheckpointPolicy.budget(physical: 16 * gib, used: nil), 0)
        XCTAssertFalse(AgentMeasuredTranscriptPolicy.canMaskObservation("OUTCOME_UNKNOWN: a write may have started"))
        XCTAssertTrue(WorkspaceAccessMode.fullAccessAndCommands.agentPermissionInstruction.contains("without additional prompts"))
        XCTAssertTrue(WorkspaceAccessMode.askEveryTime.agentPermissionInstruction.contains("requires approval"))
    }

}

extension AgentActionPromisePolicyTests {
    func testHarnessReminderTailPreservesRenderedReasoningAcrossRepeatedPlanUpdates() throws {
        var messages: [Chat.Message] = [.user("Inspect and build")]
        func render(_ rows: [Chat.Message]) throws -> String {
            let projected = ToolTurnReasoningCarrier.project(DefaultMessageGenerator().generate(messages: rows), fields: ["reasoning_content"])
            return try renderReasoning(projected)
        }
        for index in 1...17 {
            let previous = try render(messages)
            let call = ToolCall(function: .init(name: "read_file", arguments: ["path": .string("file\(index)")]), id: "call\(index)")
            messages.append(.assistant(ToolTurnReasoningCarrier.wrap("THOUGHT_\(index)_KEPT", content: ""), toolCalls: [call]))
            messages.append(.tool("result\(index)", id: call.id))
            if index % 8 == 0 {
                AgentMeasuredTranscriptPolicy.appendNotice(AgentPlanning.freshnessReminder + "\n1. [>] Build", to: &messages, frozenCount: messages.count - 2)
            }
            let current = try render(messages)
            XCTAssertTrue(current.hasPrefix(previous), "Harness reminders must preserve the rendered prefix, not just stored rows")
            for thought in 1...index { XCTAssertTrue(current.contains("THOUGHT_\(thought)_KEPT")) }
        }
        let beforeFinal = try render(messages)
        AgentMeasuredTranscriptPolicy.appendNotice(AgentPlanning.finalReminder, to: &messages, frozenCount: messages.count)
        let afterFinal = try render(messages)
        XCTAssertGreaterThanOrEqual(QwenStructuredContinuationPolicy.commonPrefixLength(Array(beforeFinal.utf8).map(Int.init), Array(afterFinal.utf8).map(Int.init)), beforeFinal.utf8.count - 8)
        var oldBehavior = messages
        oldBehavior.append(.user(AgentPlanning.freshnessReminder))
        XCTAssertFalse(try render(oldBehavior).contains("THOUGHT_1_KEPT"), "The fixture must reproduce the historical template failure")
    }
}

extension AgentActionPromisePolicyTests {
    @MainActor
    func testReviewPlanAndContinuationInstructionsAfterAssistantRemainUserTurns() async throws {
        for boundary in ["plan", "promise", "empty"] {
            var rows: [Chat.Message] = [.user("Original task"),
                .assistant(ToolTurnReasoningCarrier.wrap("EARLIER_REASONING", content: "Earlier answer"))]
            var gguf = rows.map { GGUFChatMessage(role: $0.role.rawValue, content: $0.content) }
            var generations = 0
            var delivered = false
            func rendered(_ messages: [Chat.Message]) throws -> String {
                try renderReasoning(ToolTurnReasoningCarrier.project(
                    DefaultMessageGenerator().generate(messages: messages), fields: ["reasoning_content"]))
            }
            let before = try rendered(rows)
            XCTAssertTrue(before.contains("EARLIER_REASONING"))
            let adapter = AgentTurnAdapter(generate: { _ in
                generations += 1
                guard generations <= 2 else { throw AgentRuntime.ToolError.providerFailure("Unexpected fixture pass") }
                if generations == 2 {
                    XCTAssertEqual(rows.suffix(2).map(\.role), [.assistant, .user], boundary)
                    XCTAssertEqual(gguf.suffix(2).map(\.role), ["assistant", "user"], boundary)
                    XCTAssertEqual(rows.map(\.content), gguf.map(\.content))
                    XCTAssertFalse(try rendered(rows).contains("EARLIER_REASONING"),
                                   "A new user instruction intentionally crosses the template's reasoning boundary")
                    let ggufRender = try self.renderReasoning(GGUFChatMessage.templateMessages(gguf, fields: ["reasoning_content"]))
                    XCTAssertFalse(ggufRender.contains("EARLIER_REASONING"))
                }
                let text = generations == 2 ? "Verified result." : boundary == "promise" ? "I'll inspect the file now." : boundary == "empty" ? "" : "Candidate answer."
                return .init(calls: [], transcriptText: text, visibleText: text, answerText: text, stop: .stop)
            }, apply: { event in
                switch event {
                case .assistantPass(let pass):
                    rows.append(.assistant(pass.transcriptText))
                    gguf.append(.init(role: "assistant", content: pass.transcriptText))
                case .instruction(let instruction):
                    let prior = rows.map(\.content)
                    AgentMeasuredTranscriptPolicy.appendNotice(instruction, to: &rows)
                    AgentMeasuredTranscriptPolicy.appendNotice(instruction, to: &gguf)
                    XCTAssertEqual(Array(rows.dropLast()).map(\.content), prior)
                case .planningInstruction(let instruction):
                    let prior = rows.map(\.content)
                    rows.append(.user(instruction))
                    gguf.append(.init(role: "user", content: instruction))
                    XCTAssertEqual(Array(rows.dropLast()).map(\.content), prior)
                default: break
                }
            }, finishPass: { _ in })
            let authority = AgentTurnAuthority(dispatch: { _ in XCTFail("No fixture tools"); return "" },
                planFinalReminder: boundary == "plan" ? {
                    guard !delivered else { return nil }; delivered = true; return AgentPlanning.finalReminder
                } : nil)
            let answer = try await AgentTurnDriver.run(profile: .parent(backend: .mlx), adapter: adapter, authority: authority)
            XCTAssertEqual(answer, "Verified result.")
            XCTAssertEqual(generations, 2)
        }
    }
}

final class PlanOnlyAnswerPromiseTests: XCTestCase {
    /// Muse-Glimmer-30B answered a coding task with only "Need to create plan."
    func testBarePlanStatementIsAPromiseOnlyBeforeAnyAction() {
        XCTAssertEqual(AgentActionPromisePolicy.promise(in: "Need to create plan.", hasActed: false), "Need to create plan.")
        XCTAssertNotNil(AgentActionPromisePolicy.promise(in: "Нужно создать проект.", hasActed: false))
        XCTAssertNil(AgentActionPromisePolicy.promise(in: "Need to create plan.", hasActed: true))
        XCTAssertNil(AgentActionPromisePolicy.promise(in: "The app is built. You need to grant access in Settings.", hasActed: false))
        XCTAssertNil(AgentActionPromisePolicy.promise(in: "Готово. Нужно перезапустить приложение.", hasActed: true))
    }
}

extension PlanOnlyAnswerPromiseTests {
    /// Muse-Glimmer-30B: two update_plan calls, then "Now inspect environment." and the turn ended.
    func testShortAnswerBeforeAnyWorkIsAStalledPlan() {
        XCTAssertEqual(AgentActionPromisePolicy.planOnlyStop("Now inspect environment."), "Now inspect environment.")
        XCTAssertNil(AgentActionPromisePolicy.planOnlyStop("Which folder should I use?"), "A question waits for the user")
        XCTAssertNil(AgentActionPromisePolicy.planOnlyStop(String(repeating: "Done. ", count: 60)), "A long answer is a report")
        XCTAssertFalse(AgentRuntime.AgentCompletionGate.requirements(for: "Build a SwiftUI calculator app with tests, build it and commit.").isEmpty)
        XCTAssertTrue(AgentRuntime.AgentCompletionGate.requirements(for: "Отличная работа! молодец!").isEmpty)
    }
}


extension AgentActionPromisePolicyTests {
    func testOfficialQwen36PreserveThinkingKeepsEveryAppendedHistoryPrefix() throws {
        // Exact official package template, copied unchanged on 2 Nov 2026.
        let fixture = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .appendingPathComponent("Fixtures/qwen36-chat-template.jinja")
        let template = try String(contentsOf: fixture, encoding: .utf8)
        XCTAssertEqual(ToolTurnReasoningCarrier.fields(in: template), ["reasoning_content"])
        let first = ToolCall(function: .init(name: "read_file", arguments: ["path": .string("a.swift")]), id: "c1")
        let second = ToolCall(function: .init(name: "read_file", arguments: ["path": .string("b.swift")]), id: "c2")
        let history: [Chat.Message] = [.user("Build the calculator"),
            .assistant(ToolTurnReasoningCarrier.wrap("FIRST_PRIVATE_PLAN", content: ""), toolCalls: [first]),
            .tool("file a", id: "c1"), .assistant("I have inspected the first file."),
            .user("App notice: update your plan."),
            .assistant(ToolTurnReasoningCarrier.wrap("SECOND_PRIVATE_PLAN", content: ""), toolCalls: [second]),
            .tool("file b", id: "c2")]
        func render(_ count: Int, preserve: Bool, generation: Bool = false) throws -> String {
            let messages = ToolTurnReasoningCarrier.project(DefaultMessageGenerator().generate(messages: Array(history.prefix(count))),
                fields: ["reasoning_content"])
            var context: [String: Any] = ["messages": messages, "tools": [], "add_generation_prompt": generation]
            context.merge(ToolTurnReasoningCarrier.retentionContext(template: template, agentMode: preserve)) { _, new in new }
            return try ChatTemplateRenderer.render(template: template, context: context)
        }
        var previous = ""
        for count in 1...history.count {
            let current = try render(count, preserve: true)
            XCTAssertTrue(current.hasPrefix(previous), "history prefix \(count)")
            previous = current
        }
        var passPrefix = ""
        for count in [1, 3, 5, 7] {
            let current = try render(count, preserve: true, generation: true)
            XCTAssertTrue(current.hasPrefix(passPrefix), "Actual pass prefix \(count)")
            passPrefix = current
        }
        XCTAssertFalse(try render(5, preserve: false, generation: true).hasPrefix(render(3, preserve: false, generation: true)))
        XCTAssertTrue(previous.contains("FIRST_PRIVATE_PLAN"))
        XCTAssertTrue(previous.contains("SECOND_PRIVATE_PLAN"))
        XCTAssertFalse(try render(5, preserve: false).hasPrefix(render(4, preserve: false)))
        XCTAssertTrue(ToolTurnReasoningCarrier.retentionContext(template: template, agentMode: false).isEmpty)
        XCTAssertTrue(ToolTurnReasoningCarrier.retentionContext(template: "{{ messages }}", agentMode: true).isEmpty)

        // GGUF uses the same retention policy; plain Chat leaves the flag absent.
        var options = GGUFPromptOptions(reasoningStrength: .high, tools: try GGUFToolProtocol.promptMetadata(for: AgentToolbox.toolSpecs))
        let gguf: [GGUFChatMessage] = [.init(role: "user", content: "task"),
            .init(role: "assistant", content: "<think>GGUF_PLAN</think>answer"),
            .init(role: "user", content: "notice")]
        options.isAgentPass = true
        let retained = try XCTUnwrap(GGUFPromptFormatter.embeddedToolPrompt(gguf, template: template, options: options, eosToken: ""))
        XCTAssertTrue(retained.contains("GGUF_PLAN"))
        var toolFree = GGUFPromptOptions.standard; toolFree.isAgentPass = true
        XCTAssertTrue(try XCTUnwrap(GGUFPromptFormatter.embeddedToolPrompt(gguf, template: template, options: toolFree, eosToken: "")).contains("GGUF_PLAN"))
        options.isAgentPass = false
        XCTAssertFalse(try XCTUnwrap(GGUFPromptFormatter.embeddedToolPrompt(gguf, template: template, options: options, eosToken: "")).contains("GGUF_PLAN"))

        // Both ExternalMLXEngine count and generate render this typed context.
        let flags = ToolTurnReasoningCarrier.retentionContext(template: template, agentMode: true)
            .compactMapValues { ($0 as? Bool).map { $0 ? "true" : "false" } }
        let wire = try ExternalAgentProtocol.Prompt(messages: history, tools: [], template: flags,
            dialect: .qwenXML, reasoningFields: ["reasoning_content"])
        XCTAssertEqual(wire.template["preserve_thinking"], .bool(true))
    }
}
