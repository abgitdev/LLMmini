import AppKit
import SwiftData
import SwiftUI
import XCTest
@testable import LLMini

/// Rendered chat feed fixtures for visual review, written
/// to `.local/verification/chat-design/`. The whole chat and the weak-model
/// run are drawn from saved messages and a run record through the grouping
/// rule; the sheet of blocks is drawn from the canvas values. No window is
/// opened: each view is laid out and drawn in a hosting view of its own.
@MainActor
final class ChatDesignRenderTests: XCTestCase {
    private static let output: URL = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
        .deletingLastPathComponent().appendingPathComponent(".local/verification/chat-design")

    private func render<Content: View>(_ name: String, width: CGFloat, minimumHeight: CGFloat = 0,
                                       @ViewBuilder _ content: () -> Content) throws {
        try FileManager.default.createDirectory(at: Self.output, withIntermediateDirectories: true)
        for dark in [true, false] {
            let root = content()
                .frame(width: width, alignment: .topLeading)
                .frame(minHeight: minimumHeight, alignment: .topLeading)
                .background(LLMiniUI.canvas)
                .environment(\.colorScheme, dark ? .dark : .light)
                .environment(\.locale, Locale(identifier: "en"))
            let host = NSHostingView(rootView: root)
            host.appearance = NSAppearance(named: dark ? .darkAqua : .aqua)
            host.frame = NSRect(x: 0, y: 0, width: width, height: 10)
            host.layoutSubtreeIfNeeded()
            host.frame = NSRect(x: 0, y: 0, width: width, height: max(minimumHeight, ceil(host.fittingSize.height)))
            host.layoutSubtreeIfNeeded()
            let bitmap = try XCTUnwrap(host.bitmapImageRepForCachingDisplay(in: host.bounds))
            host.cacheDisplay(in: host.bounds, to: bitmap)
            let data = try XCTUnwrap(bitmap.representation(using: .png, properties: [:]))
            try data.write(to: Self.output.appendingPathComponent("\(name)-\(dark ? "dark" : "light").png"))
            XCTAssertGreaterThan(host.bounds.height, 20, name)
        }
    }

    // MARK: - Every block of the chat (Blocks.dc.html)

    private static let prompt = "You are an autonomous Swift software engineer. Your task is to build a complete native macOS Calculator application with a graphical interface using SwiftUI. Work directly in the current working directory."
    private static let thoughtChain = [
        "read-display returned 0. If the keystrokes had reached the app, the display would show 15.",
        "I launched the binary with open, and Terminal stayed frontmost — the events probably went there. I could activate the app first, but a binary without an app bundle may not take focus at all.",
        "The display still reads 0 after typing 12+3=, so the keystrokes never reach CalculatorModel. Test with clicks on the buttons instead.",
    ]
    private static var thought: FeedThought {
        FeedThought(passes: [thoughtChain.joined(separator: "\n\n")], seconds: 14, tokens: 612)
    }
    private static let buildOutput = """
    Building for debugging...
    [3/5] Compiling CalculatorApp CalculatorView.swift
    CalculatorView.swift:42:17: error: cannot find 'engine' in scope
            engine.input(.digit(7))
            ^~~~~~
    """
    private static var commands: [FeedCommand] {
        var read = FeedCommand(id: "read", text: "osascript Scripts/read-display.scpt"); read.duration = "0.3s"; read.result = "0"
        var build = FeedCommand(id: "build", text: "swift build"); build.outcome = .failed; build.duration = "4.2s"
        build.error = "CalculatorView.swift:42: cannot find 'engine' in scope"; build.exitCode = 1; build.output = buildOutput
        var test = FeedCommand(id: "test", text: "swift test"); test.outcome = .running; test.duration = "0:12"
        return [read, build, test]
    }
    private static func stepLine(_ number: Int, _ title: String, _ state: FeedStepState, result: FeedStepResult = .init(),
                                 time: String? = nil, speed: String? = nil, content: Bool = true) -> FeedStepLine {
        var line = FeedStepLine(id: "step\(number)", number: number, title: title, state: state)
        line.result = result; line.time = time; line.speed = speed; line.hasContent = content
        return line
    }

    private struct Captioned<Content: View>: View {
        let name: String
        let caption: String
        @ViewBuilder var content: Content
        var body: some View {
            VStack(alignment: .leading, spacing: 8) {
                (Text(verbatim: name).foregroundColor(LLMiniUI.textSecondary) + Text(verbatim: " — " + caption))
                    .font(FeedType.quiet).foregroundStyle(LLMiniUI.textMuted)
                content
            }
        }
    }

    @ViewBuilder private func block(_ name: String) -> some View {
        switch name {
        case "prompt":
            FeedPromptBubble(text: AttributedString(Self.prompt), collapses: true, expanded: .constant(false), maximumWidthShare: 0.88) { EmptyView() }
        case "scheduled":
            FeedScheduledTaskCard(task: .init(title: "Calc A1-4bit", started: "started 4:00 AM",
                instructions: "You are an autonomous Swift software engineer. Your task is to build a complete native macOS Calculator application with a graphical interface using SwiftUI.",
                facts: ["Once", "Agent", "Agents-A1-4bit", "a1-4bit", "Full access"]), edit: {})
        case "note":
            FeedNoteBubble(caption: "Note · read before step 6",
                text: AttributedString("Use NSApp.setActivationPolicy(.regular) before showing the window."))
        case "step-done":
            FeedStepRow(line: Self.stepLine(3, "Implement calculator logic", .done,
                result: .init(files: [.init(name: "CalculatorEngine.swift", added: 142)], phrase: "build ok"), time: "6:05"), toggle: {})
        case "step-before-plan":
            FeedStepRow(line: {
                var line = FeedStepLine(id: "before-plan", number: nil, title: "Before the plan", state: .done)
                line.isBeforePlan = true; line.hasContent = true; line.time = "0:02"
                line.result = .init(phrase: "2 commands")
                return line
            }(), toggle: {})
        case "step-done-open":
            VStack(alignment: .leading, spacing: 10) {
                FeedStepRow(line: Self.stepLine(3, "Implement calculator logic", .done, time: "6:05"), expanded: true, toggle: {})
                VStack(alignment: .leading, spacing: FeedMetrics.finishedGap) {
                    Text(verbatim: "CalculatorEngine handles digits, the four operations, percent, sign and clear. Division by zero shows Error.")
                        .font(FeedType.prose).lineSpacing(FeedType.proseLeading).foregroundStyle(LLMiniUI.textPrimary)
                        .fixedSize(horizontal: false, vertical: true)
                    FeedFileRow(file: .init(id: "engine", path: "Sources/CalculatorCore/CalculatorEngine.swift", created: true, added: 142), toggle: {})
                    FeedCommandsBlock(commands: [{ var command = FeedCommand(id: "b", text: "swift build"); command.duration = "4.8s"; return command }()])
                    FeedStepFooter(text: "2.9 tok/s")
                }
                .padding(.leading, FeedMetrics.contentInset)
            }
        case "step-now":
            FeedStepRow(line: Self.stepLine(5, "Launch app, verify window", .working, time: "8:12", speed: "3.2 tok/s"))
        case "step-stopped":
            VStack(alignment: .leading, spacing: 6) {
                FeedStepRow(line: Self.stepLine(8, "Build and fix errors", .failed("Stopped: the build failed twice"), time: "4:51"), toggle: {})
                FeedStoppedActions(primaryTitle: "Retry step", primary: {}, continueWithNote: {})
            }
        case "plan":
            FeedPlanPopover(outline: Self.calculatorOutline(current: 8, mark: .working)) { _ in }
        case "header":
            VStack(alignment: .leading, spacing: 10) {
                FeedPlanHeader(done: 8, total: 12, startedAt: Date.now.addingTimeInterval(-20 * 60),
                               outline: Self.calculatorOutline(current: 8, mark: .working), select: { _ in })
                FeedPlanHeader(done: 8, total: 12, duration: "1 hr 19 min",
                               outline: Self.calculatorOutline(current: 8, mark: .stopped), select: { _ in })
            }
        case "summary":
            FeedRunSummaryBlock(summary: .init(outcome: .done, duration: "31 min", stepsDone: 7, stepsTotal: 7, speed: "3.1 tok/s",
                filesChanged: 9, added: 412, removed: 18, testsPassed: 18), showChanges: {}, runDetails: {})
        case "thought":
            FeedThoughtBlock(thought: Self.thought, expanded: false, toggle: {})
        case "thought-open":
            FeedThoughtBlock(thought: Self.thought, expanded: true, toggle: {})
        case "thought-app":
            FeedThoughtBlock(thought: Self.closedThought, expanded: false, toggle: {})
        case "thought-app-open":
            FeedThoughtBlock(thought: Self.closedThought, expanded: true, toggle: {})
        case "thinking-long":
            // Exercise a wrapped thought while the model reacts to a refusal.
            let live = ThoughtExcerpt.liveText(Self.longThought)
            FeedThinkingBlock(settled: live.settled, writing: live.writing, elapsed: "1:09")
        case "thinking-open":
            let live = ThoughtExcerpt.liveText(Self.longThought)
            FeedThinkingBlock(settled: live.settled, writing: live.writing, elapsed: "1:09", expanded: true)
        case "thinking":
            FeedThinkingBlock(settled: "The process is running but owns 0 windows. ",
                writing: "Started with open on a bare executable, it has no app bundle, so it never becomes a regular foreground app and never gets key events. Set the activation policy to .regular when the app launches",
                elapsed: "0:07")
        case "commands":
            FeedCommandsBlock(commands: Self.commands, toggle: { _ in })
        case "command-open":
            FeedCommandsBlock(commands: [Self.commands[1]], expandedIDs: ["build"], toggle: { _ in }, copyOutput: { _ in })
        case "files":
            VStack(alignment: .leading, spacing: 6) {
                FeedFileRow(file: .init(id: "p", path: "Package.swift", created: true, added: 29), toggle: {})
                FeedFileRow(file: .init(id: "v", path: "Sources/CalculatorApp/CalculatorView.swift", added: 12, removed: 3), toggle: {})
            }
        case "waiting":
            FeedApprovalBlock(approval: .init(sentence: "The agent wants to change AGENTS.md.",
                subline: "AGENTS.md · 4 added, 1 removed", showsDiff: true), showDetails: {}, allow: {}, deny: {})
        case "compacted":
            FeedRuleNote(text: "Earlier steps summarized to free context · 58.9K → 12.4K")
        default: EmptyView()
        }
    }

    /// The app closes an unfinished code fence and appends the thought's closing note.
    static let draftThought = "These two tests contradict. `testRepeatedEquals` expects = to repeat the last operation, `testEqualsAfterResult` expects it to keep the result. Let me re-read them: `testRepeatedEquals`:\n```swift\nfunc testRepeatedEquals() {\n    engine.inputDigit(5)\n    engine.selectOperation(.add)\n    engine.inputDigit(3)\n    _ = engine.calculate()  // 8\n}\n" + ReasoningBudgetPolicy.codeDraftClosingNote
    private static var closedThought: FeedThought {
        FeedThought(passes: ["The remaining failures are in selectOperation: with a pending operation it must apply it before replacing it.", draftThought],
                    seconds: 66, tokens: 1_184)
    }

    static let calculatorSteps = ["Inspect environment (pwd, Swift, Xcode versions)", "Load modern-swift-swiftui-2026 skill",
        "Create Package.swift with SwiftPM project", "Implement Calculator state/computation logic",
        "Implement SwiftUI interface (display + button grid + keyboard)", "Create application entry point", "Write automated tests",
        "Build application and fix errors", "Run tests and fix errors", "Launch and verify the application", "Create README.md",
        "Initialize Git, commit, verify completion"]
    static let calculatorGoal = "You are an autonomous Swift software engineer. Your task is to build a complete native macOS Calculator application with a graphical interface using SwiftUI."

    static func calculatorTasks(current: Int) -> [AgentRuntime.TaskItem] {
        calculatorSteps.enumerated().map { .init(title: $0.element, status: $0.offset < current ? .done : $0.offset == current ? .running : .pending) }
    }

    static func calculatorOutline(current: Int, mark: RunMark) -> FeedPlanOutline {
        FeedPlanOutline.make(tasks: calculatorTasks(current: current), mark: mark)!
    }

    private static let longThought = [
        "The tool says Computer Use paused because application access ended. There is no explicit resume tool. Maybe we need to use open_url again, as it might re-establish the connection.",
        "Let's try open_url again with a different URL? But we need to get the weather forecast. The previous open_url might have been blocked because the app was paused. Perhaps the system automatically resumes after a certain time? But we need to proceed.",
        "Maybe the Computer Use paused message is because we need to select an app from a list. The message might be from the Computer Use tool that requires us to choose the app. But we are already in Safari, so the browser should be available.",
        "However, open_url is not an element or key action, but the system might still require a prior state check. The previous open_url attempts returned the same error message. Perhaps we need to call get_app_state to see if the app is available. But we already called get_app_state and got Computer Use paused",
    ].joined(separator: "\n\n")

    func testEveryBlockOfTheChat() throws {
        let left: [(String, String, String)] = [
            ("prompt", "Длинная задача", "три строки, остальное по нажатию"),
            ("scheduled", "Задание по расписанию", "карточка вместо огромного сообщения"),
            ("note", "Заметка во время работы", "модель прочтёт её перед следующим шагом"),
            ("step-before-plan", "До плана", "что модель сделала до плана: первая строка под заголовком"),
            ("step-done", "Шаг готов", "одна строка: итог и время"),
            ("step-done-open", "Шаг готов, раскрыт", "всё, что было, без живых частей"),
            ("step-now", "Шаг сейчас", "голубая точка: модель работает"),
            ("step-stopped", "Шаг остановлен", "ошибка видна без раскрытия"),
            ("header", "Заголовок плана", "одна строка; «Все 12 шагов» открывает весь план"),
            ("plan", "Весь план", "по клику у поля ввода и в заголовке; шаги впереди только здесь"),
            ("summary", "Итог работы", "в конце ленты, с действиями"),
        ]
        let right: [(String, String, String)] = [
            ("thought", "Мысль, свёрнута", "последние фразы, то есть решение"),
            ("thought-open", "Мысль, раскрыта", "вся цепочка; светлым — то, что видно в свёрнутом виде"),
            ("thought-app", "Мысль, закрытая приложением", "последние фразы модели, не фраза приложения"),
            ("thought-app-open", "Она же, раскрыта", "код отдельно; внизу тихо — почему мысль закрыта"),
            ("thinking", "Модель думает", "короткая мысль стоит целиком"),
            ("thinking-long", "Модель думает долго", "окно на шесть строк: строки не перестраиваются, верхняя уходит плавно"),
            ("thinking-open", "Модель думает долго, раскрыто", "по клику — вся мысль"),
            ("commands", "Команды", "подряд идущие одним блоком, ошибка первой строкой"),
            ("command-open", "Команда, раскрыта", "вывод и код выхода"),
            ("files", "Файлы", "создан или изменён, со счётом строк"),
            ("waiting", "Нужен ваш ответ", "кольцо: работа ждёт вас"),
            ("compacted", "Контекст сжат", "тонкая линия, без шума"),
        ]
        try render("blocks", width: 1280, minimumHeight: 1900) {
            HStack(alignment: .top, spacing: 64) {
                ForEach(Array([("Начало и шаги плана", left), ("Внутри шага", right)].enumerated()), id: \.offset) { _, column in
                    VStack(alignment: .leading, spacing: 26) {
                        Text(verbatim: column.0).font(FeedType.stepTitle).foregroundStyle(LLMiniUI.textPrimary)
                        ForEach(column.1, id: \.0) { row in
                            Captioned(name: row.1, caption: row.2) { self.block(row.0) }
                        }
                    }
                    .frame(maxWidth: .infinity, alignment: .topLeading)
                }
            }
            .padding(.horizontal, 56).padding(.vertical, 48)
        }
        for row in left + right {
            try render("block-" + row.0, width: 584) { self.block(row.0).padding(16) }
        }
    }

    // MARK: - Fixtures made of saved messages

    @MainActor private final class Fixture {
        let store: ChatStore
        let thread: ChatThread
        let record: AgentRunRecord
        var state: AgentRuntime.AgentState
        var journal = PlanJournal()
        let cache = FeedDerivedCache()
        private(set) var clock: Date
        var streaming: StoredMessage?

        init(start: Date, goal: String) throws {
            store = try ChatStore(unavailableReason: "Chat design render fixture")
            thread = try store.createThread(mode: .temporary)
            thread.agentMode = true
            thread.projectPath = nil; thread.projectBookmarkData = nil
            record = AgentRunRecord(kind: "agent", goal: goal, status: .running, thread: thread)
            thread.modelContext!.insert(record)
            state = AgentRuntime.AgentState(task: goal)
            clock = start
            add("user", goal)
            clock = clock.addingTimeInterval(0.05)
        }

        @discardableResult func add(_ role: String, _ content: String) -> StoredMessage {
            let message = StoredMessage(role: role, content: content, timestamp: clock)
            if role != "user" { message.toolRunIdentifier = record.id.uuidString.lowercased() }
            thread.modelContext!.insert(message); message.thread = thread
            return message
        }

        func plan(_ steps: [(String, AgentRuntime.TaskStatus)]) {
            state.planningEnabledStorage = true
            state.tasks = steps.map { .init(title: $0.0, status: $0.1) }
            journal.record(tasks: state.tasks, toolHistory: [], at: clock)
        }

        /// One pass of the model: its reasoning, its text, and how long it took.
        @discardableResult func pass(thought: String? = nil, _ text: String = "", seconds: Double, speed: Double = 3.2,
                                     reasoningTokens: Int? = nil, unfinished: Bool = false) -> StoredMessage {
            var content = ""
            if let thought { content = "<think>" + thought + (unfinished ? "" : "\n</think>\n\n") }
            let message = add("assistant", content + text)
            message.tokensPerSecond = speed
            message.generationDurationSeconds = unfinished ? nil : seconds
            if let reasoningTokens {
                message.reasoningLimitData = Data(#"[{"passID":"\#(UUID().uuidString)","budget":4096,"tokens":\#(reasoningTokens)}]"#.utf8)
            }
            if unfinished { streaming = message } else { clock = clock.addingTimeInterval(seconds) }
            return message
        }

        @discardableResult func command(_ text: String, output: String = "", exit: Int = 0, seconds: Double) -> StoredMessage {
            let started = clock
            clock = clock.addingTimeInterval(seconds)
            let message = add("tool", "[exit status \(exit)]\n" + output)
            let call = UUID()
            message.toolName = TerminalToolbox.toolName
            message.toolSummary = text
            message.toolRequestText = String(data: try! JSONSerialization.data(withJSONObject: ["command": text]), encoding: .utf8)
            message.toolCallIdentifier = call.uuidString.lowercased()
            message.toolOutcomeKindStorage = (exit == 0 ? AgentRuntime.ToolOutcomeKind.succeeded : .failed).rawValue
            state.toolHistory.append(.init(callID: call, toolName: TerminalToolbox.toolName, content: "", error: nil,
                startedAt: started, finishedAt: clock, attempt: 1, wasTruncated: false,
                outcomeKind: exit == 0 ? .succeeded : .failed, providerWasInvoked: true))
            clock = clock.addingTimeInterval(0.1)
            return message
        }

        @discardableResult func write(_ path: String, added: Int, removed: Int = 0, created: Bool = false) -> StoredMessage {
            clock = clock.addingTimeInterval(0.1)
            let message = add("tool", "OK: file \(path) updated")
            message.toolName = created ? "write_file" : "edit_file"
            message.toolSummary = path; message.toolRelativePath = path
            message.toolCallIdentifier = UUID().uuidString.lowercased()
            message.toolOutcomeKindStorage = AgentRuntime.ToolOutcomeKind.succeeded.rawValue
            let header = (created ? "--- /dev/null\n" : "--- a/\(path)\n") + "+++ b/\(path)\n"
                + "@@ -\(created ? 0 : 10),\(removed) +\(created ? 1 : 10),\(added) @@\n"
            message.toolDiffText = header + (Array(repeating: "-old line", count: removed)
                + Array(repeating: "+new line", count: added)).joined(separator: "\n")
            message.toolResultingFileText = "// \(path)"
            clock = clock.addingTimeInterval(0.1)
            return message
        }

        func wait(_ seconds: Double) { clock = clock.addingTimeInterval(seconds) }

        /// The feed of the fixture's one turn, through the timeline and the grouping rule.
        func feed(live: FeedLiveState) -> FeedTurn {
            record.runtimeState = state
            record.planJournalData = journal.encoded
            let sorted = thread.sortedMessages
            let turns = ConversationTimeline.turns(from: sorted, runRecords: [record], streamingMessage: streaming,
                streamingShape: streaming.map { LiveAssistantShape($0.parsedThinking) })
            return PlanFeedBuilder.turns(turns, messages: sorted, runs: [turns.first?.id: [record]], live: live, cache: cache)[0]
        }

        var host: FeedHost {
            var durations: [String: TimeInterval] = [:]
            for result in state.toolHistory { durations[result.callID.uuidString.lowercased()] = result.finishedAt.timeIntervalSince(result.startedAt) }
            return FeedHost(
                row: { item in AnyView(MessageView(message: item.message, toolGroup: item.toolMessages,
                    assistantPresentation: item.assistantPresentation, showsAssistantFooter: false)) },
                detail: { message in AnyView(MessageView(message: message, toolGroup: [message], presentsDetailOnly: true)) },
                note: { item, caption in AnyView(MessageView(message: item.message, noteCaption: caption)) },
                duration: { message in message.toolCallIdentifier.flatMap { durations[$0] } },
                copy: { _ in }, openText: { _, _, _ in }, cache: cache)
        }
    }

    /// The conversation column as the app composes it: the prompt, the plan's
    /// header, the work before the plan, and every step.
    private struct FeedColumn: View {
        let title: String
        let feed: FeedTurn
        let fixture: Fixture
        let expansion: FeedExpansion
        var startedAt: Date? = nil
        var duration: String? = nil
        var summary: FeedRunSummary? = nil

        var body: some View {
            let host = fixture.host
            let blocks: ([ConversationTimelineItem]) -> [FeedBlock] = { items in
                FeedBlock.blocks(for: items, notes: feed.noteCaptions, streaming: fixture.streaming,
                                 hidesCompletion: summary != nil)
            }
            VStack(alignment: .leading, spacing: FeedMetrics.sectionGap) {
                Text(verbatim: title).font(FeedType.textMedium).foregroundStyle(LLMiniUI.textSecondary)
                if let prompt = feed.prompt { MessageView(message: prompt.message) }
                if !feed.before.isEmpty { FeedBlocksView(blocks: blocks(feed.before), expansion: expansion, host: host) }
                if feed.hasPlan {
                    VStack(alignment: .leading, spacing: 0) {
                        FeedPlanHeader(done: feed.stepsDone, total: feed.stepsTotal, duration: duration, startedAt: startedAt,
                                       outline: feed.outline { FeedPlanOutline.scrollID($0.key) }, select: { _ in })
                        if let beforePlan = feed.beforePlan {
                            FeedStepSection(step: beforePlan, expansion: expansion, host: host, blocks: blocks, lazyAbove: 40) { EmptyView() }
                        }
                        ForEach(feed.steps) { step in
                            FeedStepSection(step: step, expansion: expansion, host: host, blocks: blocks) {
                                FeedStoppedActions(primaryTitle: "Retry step", primary: {}, continueWithNote: {})
                            }
                        }
                    }
                }
                if !feed.after.isEmpty { FeedBlocksView(blocks: blocks(feed.after), expansion: expansion, host: host) }
                if let summary { FeedRunSummaryBlock(summary: summary, showChanges: {}, runDetails: {}) }
            }
            .frame(maxWidth: ConversationLayoutMetrics.maximumWidth, alignment: .leading)
            .padding(.horizontal, 32).padding(.top, 22).padding(.bottom, 26)
            .frame(maxWidth: .infinity)
        }
    }

    // MARK: - The whole chat (Chat.dc.html)

    /// The canvas run: four steps done, the fifth in work with the model
    /// thinking, two ahead.
    private func canvasRun(now: Date) throws -> Fixture {
        let goal = "You are an autonomous Swift software engineer. Your task is to build a complete native macOS Calculator application with a graphical interface using SwiftUI. Work directly in the current working directory. Do not create an additional root project folder. All source files, Git data, tests, and build artifacts must remain inside the current directory."
        let steps = ["Inspect the environment", "Create the Swift package", "Implement calculator logic", "Build the SwiftUI interface",
                     "Launch app, verify window", "Write tests", "Commit and prepare for launch"]
        func plan(_ fixture: Fixture, current: Int) {
            fixture.plan(steps.enumerated().map { ($0.element, $0.offset < current ? .done : $0.offset == current ? .running : .pending) })
        }
        // 0:38 + 1:12 + 6:05 + 9:40 of finished steps, and 8:12 of the fifth so far.
        let fixture = try Fixture(start: now.addingTimeInterval(-(38 + 72 + 365 + 580 + 492 + 1.5)), goal: goal)
        plan(fixture, current: 0)
        fixture.pass("Swift 6.4.2, Xcode 27.2, macOS arm64", seconds: 37.4, speed: 3.4)
        fixture.command("swift --version; xcodebuild -version; uname -m", output: "swift-driver version: 1.168.6\nXcode 27.2\narm64", seconds: 0.5)
        plan(fixture, current: 1)
        fixture.pass(seconds: 70.9, speed: 3.1)
        fixture.write("Package.swift", added: 29, created: true)
        fixture.command("git init", output: "Initialized empty Git repository in .git/", seconds: 0.7)
        plan(fixture, current: 2)
        fixture.pass("CalculatorEngine handles digits, the four operations, percent, sign and clear. Division by zero shows Error.", seconds: 359.9, speed: 2.9)
        fixture.write("Sources/CalculatorCore/CalculatorEngine.swift", added: 142, created: true)
        fixture.command("swift build", output: "Building for debugging...\nBuild complete! (4.61s)", seconds: 4.8)
        plan(fixture, current: 3)
        fixture.pass(seconds: 290, speed: 3.0)
        fixture.write("Sources/CalculatorApp/CalculatorView.swift", added: 116, created: true)
        fixture.command("swift build", output: "CalculatorView.swift:42:17: error: cannot find 'engine' in scope\nBuild failed: 1 error", exit: 1, seconds: 4.2)
        fixture.pass(seconds: 280, speed: 3.1)
        fixture.command("swift build", output: "Build complete! (3.90s)", seconds: 4.1)
        fixture.pass("1 build error fixed", seconds: 1.1, speed: 3.1)
        // The pass stages its work first and updates the plan last.
        fixture.command("git add -A", seconds: 0.2)
        plan(fixture, current: 4)
        fixture.pass("The build is green. Launching the app to check that the window opens and takes input.", seconds: 221.6)
        fixture.command("swift build", output: "Build complete! (3.02s)", seconds: 3.1)
        fixture.command("open .build/debug/Calculator", seconds: 0.4)
        fixture.command(#"osascript -e 'tell application "System Events" to keystroke "12+3="'"#, seconds: 0.2)
        fixture.command("osascript Scripts/read-display.scpt", output: "0", seconds: 0.3)
        fixture.pass(thought: Self.thoughtChain.joined(separator: "\n\n"),
            "Keyboard input isn't reaching the model — the display stays 0. Let me test via button clicks and inspect the window state.",
            seconds: 257.5, reasoningTokens: 45)
        fixture.command(#"osascript -e 'tell application "System Events" to click button "7" of window 1 of process "Calculator"'"#,
            output: #"Can’t get window 1 of process "Calculator". (-1719)"#, exit: 1, seconds: 0.5)
        fixture.command(#"osascript -e 'tell application "System Events" to count windows of process "Calculator"'"#, output: "0", seconds: 0.2)
        fixture.pass(thought: "The process is running but owns 0 windows. Started with open on a bare executable, it has no app bundle, so it never becomes a regular foreground app and never gets key events. Set the activation policy to .regular when the app launches",
            seconds: 7, unfinished: true)
        return fixture
    }

    func testTheWholeChatByPlanSteps() throws {
        let now = Date.now
        let fixture = try canvasRun(now: now)
        let feed = fixture.feed(live: .init(isLive: true))
        // The steps that began, the step in work last; the two ahead are in the plan only.
        XCTAssertEqual(feed.steps.map(\.line.title), ["Inspect the environment", "Create the Swift package", "Implement calculator logic",
            "Build the SwiftUI interface", "Launch app, verify window"])
        XCTAssertEqual(feed.plan.suffix(2).map(\.line.title), ["Write tests", "Commit and prepare for launch"])
        XCTAssertEqual(feed.stepsTotal, 7)
        XCTAssertNil(feed.beforePlan, "The plan came first: no row before it")
        XCTAssertEqual(feed.steps.prefix(4).map(\.line.time), ["0:38", "1:12", "6:05", "9:40"])
        XCTAssertEqual(feed.steps.prefix(4).map(\.line.result.plainText), [
            "Swift 6.4.2, Xcode 27.2, macOS arm64", "Package.swift +29 · git init",
            "CalculatorEngine.swift +142 · build ok", "CalculatorView.swift +116 · 1 build error fixed"])
        XCTAssertEqual(feed.steps[4].line.state, .working)
        XCTAssertEqual(feed.plan.suffix(2).map(\.line.state), [.next, .next])
        XCTAssertEqual(feed.stepsDone, 4)
        // The open step: text, its commands as one block, the thought, the
        // next text, its commands, and the model thinking now.
        let open = FeedBlock.blocks(for: feed.steps[4].items, streaming: fixture.streaming).map { $0.id.split(separator: ".").first.map(String.init) ?? "" }
        // The pass being written ends with the place of the call it may write.
        XCTAssertEqual(open, ["row", "commands", "thought", "row", "commands", "thinking", "writing"])

        let expansion = FeedExpansion()
        try render("chat", width: 1048, minimumHeight: 1240) {
            FeedColumn(title: "Native macOS calculator", feed: feed, fixture: fixture, expansion: expansion,
                       startedAt: now.addingTimeInterval(-25 * 60 - 4))
        }
        // The same run with a finished step opened and a thought opened.
        expansion.toggle(\.steps, feed.steps[2].id)
        if case .thought(let anchor, _)? = FeedBlock.blocks(for: feed.steps[4].items, streaming: fixture.streaming)
            .first(where: { if case .thought = $0 { return true } else { return false } }) {
            expansion.toggle(\.thoughts, ObjectIdentifier(anchor))
        }
        try render("chat-opened", width: 1048) {
            FeedColumn(title: "Native macOS calculator", feed: feed, fixture: fixture, expansion: expansion,
                       startedAt: now.addingTimeInterval(-25 * 60 - 4))
        }
        // The run stopped in its fifth step.
        fixture.streaming = nil
        let stopped = fixture.feed(live: .init(stopReason: "Stopped: the build failed twice", stoppedWithError: true))
        XCTAssertEqual(stopped.steps[4].line.state, .failed("Stopped: the build failed twice"))
        try render("chat-stopped", width: 1048) {
            FeedColumn(title: "Native macOS calculator", feed: stopped, fixture: fixture, expansion: FeedExpansion(), duration: "25 min")
        }
    }

    // MARK: - Twelve-step calculator fixture

    /// Render the calculator task at a selected step. The long-work
    /// variant exercises a step with many passes.
    private func calculatorRun(now: Date, current: Int, longWork: Bool = false) throws -> Fixture {
        let fixture = try Fixture(start: now.addingTimeInterval(longWork ? -4_740 : -80), goal: Self.calculatorGoal)
        func plan(_ index: Int) {
            fixture.plan(Self.calculatorSteps.enumerated().map { ($0.element, $0.offset < index ? .done : $0.offset == index ? .running : .pending) })
        }
        plan(0)
        fixture.pass("I'll start by inspecting the environment and loading the skill.", seconds: 20, speed: 37.8)
        fixture.command("pwd; swift --version; xcodebuild -version", output: "/Users/example/calc\nswift-driver version: 1.168.6\nXcode 27.2", seconds: 0.6)
        fixture.pass(seconds: 14, speed: 37.8)
        // The skill loads and the plan moves two steps at once.
        plan(2)
        let work: [(String, String, Int)] = [
            ("Now creating the Package.swift and the folders.", "Package.swift", 24),
            ("Now writing the comprehensive calculator engine.", "Sources/CalcCore/CalcEngine.swift", 212),
            ("The interface: display, button grid and keyboard input.", "Sources/CalcApp/CalculatorView.swift", 168),
            ("The app entry point.", "Sources/CalcApp/CalcApp.swift", 14),
            ("Tests for every operation and the edge cases.", "Tests/CalcCoreTests/CalcEngineTests.swift", 236),
        ]
        for index in 2..<max(2, min(current, 7)) {
            plan(index)
            let (text, path, added) = work[min(index - 2, work.count - 1)]
            fixture.pass(thought: "Next: " + text, text, seconds: 120 + Double(index) * 30, speed: 24, reasoningTokens: 80)
            fixture.write(path, added: added, created: true)
        }
        if current > 7 {
            plan(7)
            fixture.pass(thought: "Build it and fix what the compiler says.", "Building the package.", seconds: 300, speed: 22)
            fixture.command("swift build 2>&1", output: "CalculatorView.swift:42:17: error: cannot find 'engine' in scope", exit: 1, seconds: 4.2)
            fixture.write("Package.swift", added: 1, removed: 1)
            fixture.command("swift build 2>&1", output: "Build complete! (3.90s)", seconds: 3.9)
        }
        plan(current)
        if current == 2 {
            fixture.pass(thought: "Let me update the plan and start creating the Package.swift.",
                "Environment inspected: Swift 6.4.2, Xcode 27.2, macOS arm64. Empty directory. Skill loaded. Let me update the plan and start building.",
                seconds: 6, speed: 37.8, reasoningTokens: 40)
            return fixture
        }
        fixture.pass(thought: "Build successful! Now let me run the tests.", "Build successful! Now let me run the tests:", seconds: 8, speed: 22.6)
        fixture.command(#"swift test 2>&1; echo "EXIT: $?""#, output: "CalcEngineTests.swift:27: error: XCTAssertEqual failed: (\"1.05\") is not equal to (\"1.5\")\nEXIT: 1", exit: 1, seconds: 3.4)
        guard longWork else { return fixture }
        let fixes = ["Let me analyze the remaining failures. The issue is with selectOperation when hasPendingOperation is true - it needs to apply the previous operation before replacing:",
                     "Let me fix the remaining 4 tests. First, testRepeatedEqualsWithPendingOperation - after calculate(), operation is nil so repeated = can't work. I need to keep the operation:",
                     "Let me fix the remaining tests. The issue is that keeping previousValue and operation after calculate() breaks other tests. Let me fix selectOperation to handle the justCalculated case:"]
        for index in 0..<9 {
            fixture.pass(thought: "The test still fails in case \(index). " + Self.draftThought, fixes[index % 3],
                         seconds: 66 + Double(index % 3) * 2, speed: 15.6, reasoningTokens: 1_100)
            fixture.write("Sources/CalcCore/CalcEngine.swift", added: 7 + index % 3, removed: 4 + index % 5)
            fixture.command(#"swift test 2>&1; echo "EXIT: $?""#, output: "Executed 31 tests, with \(9 - index) failures\nEXIT: 1", exit: 1, seconds: 2.1)
        }
        // The model thinks now, and the app is closing its thought.
        fixture.pass(thought: String(Self.draftThought.dropLast(28)), seconds: 17, speed: 15.6, unfinished: true)
        return fixture
    }

    /// At step 3 of 12, show the work at the end of the feed.
    /// The complete plan opens from the header and the composer.
    func testTheStartOfATwelveStepRunEndsWithItsWork() throws {
        let now = Date.now
        let fixture = try calculatorRun(now: now, current: 2)
        let feed = fixture.feed(live: .init(isLive: true))
        XCTAssertEqual(feed.steps.map(\.line.number), [1, 2, 3], "Steps ahead are not drawn")
        XCTAssertEqual(feed.steps.last?.line.state, .working, "The step in work is the last thing in the feed")
        XCTAssertEqual(feed.plan.count, 12)
        XCTAssertEqual(feed.stepsDone, 2); XCTAssertEqual(feed.stepsTotal, 12)
        let outline = try XCTUnwrap(feed.outline { FeedPlanOutline.scrollID($0.key) })
        XCTAssertEqual(outline.rows.map(\.mark), [.done, .done, .working] + Array(repeating: .next, count: 9))
        XCTAssertEqual(outline.rows.map(\.opensStep), [true, true, true] + Array(repeating: false, count: 9))
        XCTAssertEqual(outline.caption, "2 of 12 done")
        XCTAssertEqual(outline.runLineText, "Step 3 of 12 · Create Package.swift with SwiftPM project")
        // The composer's plan, from the run's own tasks, says the same and
        // names the same rows.
        let composer = try XCTUnwrap(FeedPlanOutline.make(tasks: Self.calculatorTasks(current: 2), mark: .working))
        XCTAssertEqual(composer, outline)
        try render("calculator-start", width: 1048) {
            FeedColumn(title: "Calculator", feed: feed, fixture: fixture, expansion: FeedExpansion(),
                       startedAt: now.addingTimeInterval(-56))
        }
        try render("plan-popover-start", width: 440) { FeedPlanPopover(outline: outline) { _ in } }
    }

    /// Step 9 of 12 after an hour of passes, the run stopped there, and the run finished.
    func testALongStepAStoppedRunAndAFinishedRun() throws {
        let now = Date.now
        let fixture = try calculatorRun(now: now, current: 8, longWork: true)
        let live = fixture.feed(live: .init(isLive: true))
        XCTAssertEqual(live.steps.map(\.line.number), Array(1...9))
        XCTAssertEqual(live.steps.last?.line.state, .working)
        let liveOutline = try XCTUnwrap(live.outline { FeedPlanOutline.scrollID($0.key) })
        XCTAssertEqual(liveOutline.rows.map(\.mark), Array(repeating: .done, count: 8) + [.working, .next, .next, .next])
        XCTAssertEqual(liveOutline.runLineText, "Step 9 of 12 · Run tests and fix errors")
        // No thought of the step reads the app's sentence.
        let blocks = FeedBlock.blocks(for: live.steps[8].items, streaming: fixture.streaming)
        for case .thought(_, let messages) in blocks {
            let excerpt = ThoughtExcerpt.lastPhrases(PlanFeedBuilder.thought(messages).text)
            XCTAssertFalse(excerpt.contains(ThoughtAppNote.codeDraftSentence), excerpt)
            XCTAssertFalse(excerpt.isEmpty)
        }
        let streaming = try XCTUnwrap(fixture.streaming)
        let thinking = ThoughtExcerpt.liveText(AssistantReasoningText.value(streaming.parsedThinking))
        XCTAssertFalse((thinking.settled + thinking.writing).contains("No more code"), thinking.writing)
        XCTAssertTrue((thinking.settled + thinking.writing).hasSuffix("_ = engine.calculate()  // 8 }") ||
                      (thinking.settled + thinking.writing).contains("engine.calculate()"))
        try render("calculator-step-9", width: 1048) {
            FeedColumn(title: "Calculator", feed: live, fixture: fixture, expansion: FeedExpansion(),
                       startedAt: now.addingTimeInterval(-4_740))
        }
        try render("plan-popover-step-9", width: 440) { FeedPlanPopover(outline: liveOutline) { _ in } }

        // Stopped in step 9: the steps that never began are in the popover only.
        fixture.streaming?.content = "<think>" + Self.draftThought + "\n</think>\n\n"
        fixture.streaming = nil
        fixture.record.status = .cancelled
        let stopped = fixture.feed(live: .init(stopReason: "Stopped"))
        XCTAssertEqual(stopped.steps.map(\.line.number), Array(1...9))
        XCTAssertEqual(stopped.steps.last?.line.state, .paused("Stopped"))
        let stoppedOutline = try XCTUnwrap(stopped.outline { FeedPlanOutline.scrollID($0.key) })
        XCTAssertEqual(stoppedOutline.rows.map(\.mark), Array(repeating: .done, count: 8) + [.paused, .next, .next, .next])
        XCTAssertEqual(stoppedOutline.position, "8 of 12")
        XCTAssertEqual(try XCTUnwrap(FeedPlanOutline.make(tasks: Self.calculatorTasks(current: 8), mark: .stopped)).rows.map(\.mark),
                       stoppedOutline.rows.map(\.mark))
        try render("calculator-stopped", width: 1048) {
            FeedColumn(title: "Calculator", feed: stopped, fixture: fixture, expansion: FeedExpansion(), duration: "1 hr 19 min",
                summary: .init(outcome: .stopped, duration: "1 hr 19 min", stepsDone: stopped.stepsDone, stepsTotal: stopped.stepsTotal,
                               speed: "15.6 tok/s"))
        }
        try render("plan-popover-stopped", width: 440) { FeedPlanPopover(outline: stoppedOutline) { _ in } }

        // Finished: every step done, no step is current.
        fixture.plan(Self.calculatorSteps.map { ($0, .done) })
        fixture.pass("The calculator is built and all 31 tests pass.", seconds: 30)
        fixture.record.status = .completed
        let finished = fixture.feed(live: .init())
        XCTAssertEqual(finished.steps.count, 12)
        let finishedOutline = try XCTUnwrap(finished.outline { FeedPlanOutline.scrollID($0.key) })
        XCTAssertEqual(finishedOutline.rows.map(\.mark), Array(repeating: .done, count: 12))
        XCTAssertNil(finishedOutline.current)
        XCTAssertEqual(finishedOutline.runLineText, "12 of 12")
        try render("plan-popover-finished", width: 440) { FeedPlanPopover(outline: finishedOutline) { _ in } }
    }

    /// A step the plan marked done after the step in work keeps its place
    /// among the finished ones: the step in work is still the last.
    func testTheStepInWorkIsLastWhateverItsNumber() throws {
        let fixture = try Fixture(start: Date.now.addingTimeInterval(-300), goal: "Two things")
        fixture.plan([("Write the engine", .running), ("Write the README", .pending)])
        fixture.pass("Engine first.", seconds: 30)
        fixture.write("Sources/Engine.swift", added: 40, created: true)
        fixture.plan([("Write the engine", .running), ("Write the README", .done)])
        fixture.pass("The engine needs one more case.", seconds: 20)
        let feed = fixture.feed(live: .init(isLive: true))
        XCTAssertEqual(feed.steps.map(\.line.number), [2, 1])
        XCTAssertEqual(feed.steps.last?.line.state, .working)
    }

    /// The plan's header is one line: "Plan", its count and the chip "All 12
    /// steps" on one baseline, for a run that goes on (an AppKit clock) and
    /// one that ended. Without the chip it is a 13 pt line.
    func testThePlansHeaderIsOneLine() throws {
        let outline = Self.calculatorOutline(current: 8, mark: .working)
        let one = try XCTUnwrap(FeedPlanOutline.make(tasks: [.init(title: "Answer", status: .running)], mark: .working))
        for (name, header, limit) in [
            ("live", AnyView(FeedPlanHeader(done: 8, total: 12, startedAt: .now.addingTimeInterval(-1_200), outline: outline, select: { _ in })), 34.0),
            ("ended", AnyView(FeedPlanHeader(done: 8, total: 12, duration: "20 min", outline: outline, select: { _ in })), 34.0),
            ("one step", AnyView(FeedPlanHeader(done: 0, total: 1, duration: "20 min", outline: one, select: { _ in })), 26.0),
            ("plain", AnyView(FeedPlanHeader(done: 8, total: 12, duration: "20 min")), 26.0),
        ] {
            let host = NSHostingView(rootView: header.frame(width: 600))
            host.frame = NSRect(x: 0, y: 0, width: 600, height: 10)
            host.layoutSubtreeIfNeeded()
            // The chip (22 pt) and the 8 pt under it; the count and the chip
            // on two lines were over 50 pt.
            XCTAssertLessThanOrEqual(host.fittingSize.height, CGFloat(limit), name)
        }
    }

    // MARK: - Work before the plan

    static let thirteenSteps = ["Inspect environment (Swift, Xcode, directory)", "Load modern-swift-swiftui-2026 skill",
        "Create Package.swift with SwiftPM project", "Implement Calculator state/computation logic",
        "Implement SwiftUI interface (display + button grid + keyboard)", "Create application entry point", "Write automated tests",
        "Build application and fix errors", "Run tests and fix errors", "Launch and verify the application", "Create README.md",
        "Initialize Git and commit", "Verify completion"]

    /// Two commands and a thought precede the plan. Three steps finish and
    /// work continues on the fourth.
    /// With `planned: false` the run is still looking around: no plan yet.
    private func calculatorBeforePlanRun(now: Date, planned: Bool = true) throws -> Fixture {
        let fixture = try Fixture(start: now.addingTimeInterval(-140), goal: Self.calculatorGoal)
        func plan(_ current: Int) {
            fixture.plan(Self.thirteenSteps.enumerated().map {
                ($0.element, $0.offset < current ? .done : $0.offset == current ? .running : .pending)
            })
        }
        fixture.pass(thought: "Let me start by inspecting the environment, then create a plan and execute it step by step.",
                     seconds: 1, speed: 31.6, reasoningTokens: 30)
        fixture.command("pwd && ls -la", output: "/Users/example/calc\ntotal 0", seconds: 0.1)
        fixture.command("swift --version 2>&1; xcodebuild -version 2>&1 | head -5",
                        output: "swift-driver version: 1.168.6\nXcode 27.2", seconds: 1.2)
        guard planned else {
            fixture.pass(thought: "Swift and Xcode are there and the folder is empty. Now the plan.", seconds: 3, unfinished: true)
            return fixture
        }
        // The pass that writes the plan: the environment is inspected already.
        fixture.pass(seconds: 3, speed: 31.6)
        plan(1)
        fixture.pass("Let me load the skill and check SDK availability.", seconds: 14, speed: 31.6)
        fixture.command("cat ~/.llmini/skills/modern-swift-swiftui-2026/SKILL.md", output: "# Modern Swift", seconds: 0.2)
        plan(2)
        fixture.pass("I'll write Package.swift, the CalculatorCore library and the app target.", seconds: 34, speed: 31.6)
        fixture.write("Package.swift", added: 27, created: true)
        plan(3)
        fixture.pass(thought: "Now let me create the CalculatorCore source files - the CalculatorState class and CalculatorDisplay formatter.",
                     "Now creating the CalculatorCore logic:", seconds: 80, speed: 31.6, reasoningTokens: 40)
        fixture.write("Sources/CalculatorCore/CalculatorState.swift", added: 96, created: true)
        return fixture
    }

    /// Put the plan header first and the collapsed work-before-plan row
    /// directly beneath it. The “All 13 steps” chip opens the complete plan.
    func testWorkBeforeThePlanIsTheFirstRowUnderTheHeader() throws {
        let now = Date.now
        let fixture = try calculatorBeforePlanRun(now: now)
        let feed = fixture.feed(live: .init(isLive: true))
        XCTAssertTrue(feed.before.isEmpty, "Nothing floats above the plan's header")
        let beforePlan = try XCTUnwrap(feed.beforePlan)
        XCTAssertEqual(beforePlan.line.title, "Before the plan")
        XCTAssertTrue(beforePlan.line.isBeforePlan)
        XCTAssertNil(beforePlan.line.number)
        XCTAssertEqual(beforePlan.line.state, .done)
        XCTAssertTrue(beforePlan.line.hasContent)
        XCTAssertEqual(beforePlan.line.result.plainText, "2 commands")
        XCTAssertEqual(beforePlan.line.time, "0:02")
        let kinds = FeedBlock.blocks(for: beforePlan.items).map { $0.id.split(separator: ".").first.map(String.init) ?? "" }
        XCTAssertEqual(kinds, ["commands", "thought"])
        // Then the steps, the one in work last; the steps ahead are in the popover only.
        XCTAssertEqual(feed.steps.map(\.line.number), [1, 2, 3, 4])
        XCTAssertEqual(feed.steps.last?.line.state, .working)
        XCTAssertFalse(feed.steps[0].line.hasContent, "The first step was done by the work before the plan")
        XCTAssertEqual(feed.steps[2].line.result.plainText, "Package.swift +27 · I'll write Package.swift, the CalculatorCore library and the app target")
        // It is not a step: "3 of 13" and the popover leave it out.
        XCTAssertEqual(feed.stepsDone, 3); XCTAssertEqual(feed.stepsTotal, 13)
        XCTAssertFalse(feed.plan.contains { $0.id == beforePlan.id })
        let outline = try XCTUnwrap(feed.outline { FeedPlanOutline.scrollID($0.key) })
        XCTAssertEqual(outline.rows.map(\.number), Array(1...13))
        XCTAssertEqual(outline.rows.map(\.mark), [.done, .done, .done, .working] + Array(repeating: .next, count: 9))
        XCTAssertEqual(outline.caption, "3 of 13 done")
        // The controls' words: the header's chip and the composer's.
        XCTAssertEqual(outline.allStepsTitle, "All 13 steps")
        XCTAssertEqual(outline.runLine.step, "Step 4 of 13")
        XCTAssertEqual(outline.runLineCompact, "4/13", "The chip in the narrowest window")
        XCTAssertEqual(outline.runLine.title, "Implement Calculator state/computation logic")
        XCTAssertEqual(outline.position, "3 of 13")
        XCTAssertNil(try XCTUnwrap(FeedPlanOutline.make(tasks: [.init(title: "Answer", status: .running)], mark: .working)).allStepsTitle,
                     "A plan of one step has no chip")
        XCTAssertEqual(FeedPlanOutline.make(tasks: Self.thirteenSteps.enumerated().map {
            .init(title: $0.element, status: $0.offset < 3 ? .done : $0.offset == 3 ? .running : .pending) }, mark: .working), outline)

        // Render the same row collapsed and expanded.
        let expansion = FeedExpansion()
        try render("calculator-before-plan", width: 1048) {
            FeedColumn(title: "Calculator", feed: feed, fixture: fixture, expansion: expansion, startedAt: now.addingTimeInterval(-120))
        }
        expansion.toggle(\.steps, beforePlan.id)
        try render("calculator-before-plan-opened", width: 1048) {
            FeedColumn(title: "Calculator", feed: feed, fixture: fixture, expansion: expansion, startedAt: now.addingTimeInterval(-120))
        }
    }

    /// A run that wrote its plan first has no such row; a run still looking
    /// around shows its work loose, as it goes; a run whose plan's history the
    /// app did not see written (an older build's) keeps it loose too.
    func testOnlyWorkSeenBeforeAWrittenPlanIsNamedSo() throws {
        let now = Date.now
        let first = try calculatorRun(now: now, current: 2).feed(live: .init(isLive: true))
        XCTAssertNil(first.beforePlan, "The plan came first: no row before it")
        XCTAssertTrue(first.before.isEmpty)

        let looking = try calculatorBeforePlanRun(now: now, planned: false)
        let early = looking.feed(live: .init(isLive: true))
        XCTAssertFalse(early.hasPlan)
        XCTAssertNil(early.beforePlan)
        XCTAssertEqual(FeedBlock.blocks(for: early.before, streaming: looking.streaming)
            .map { $0.id.split(separator: ".").first.map(String.init) ?? "" }, ["commands", "thought", "thinking", "writing"])

        let older = try calculatorBeforePlanRun(now: now)
        older.journal = PlanJournal()
        let loose = older.feed(live: .init())
        XCTAssertTrue(loose.hasPlan)
        XCTAssertNil(loose.beforePlan)
        XCTAssertFalse(loose.before.isEmpty)
    }

    /// The header's chip and the run line's chip, at rest and lit (hover or
    /// open plan), and the run line in a wide composer and in the narrowest:
    /// what the model does keeps its words, the step's title gives way first.
    func testThePlanControlsLookLikeControls() throws {
        let tasks = Self.thirteenSteps.enumerated().map {
            AgentRuntime.TaskItem(title: $0.element, status: $0.offset < 3 ? .done : $0.offset == 3 ? .running : .pending)
        }
        let live = try XCTUnwrap(FeedPlanOutline.make(tasks: tasks, mark: .working))
        let paused = try XCTUnwrap(FeedPlanOutline.make(tasks: tasks, mark: .paused))
        try render("plan-header-chip", width: 640) {
            VStack(alignment: .leading, spacing: 14) {
                FeedPlanHeader(done: 3, total: 13, startedAt: .now.addingTimeInterval(-130), outline: live, select: { _ in })
                FeedPlanHeader(done: 3, total: 13, duration: "2 min", outline: live, select: { _ in })
                HStack(spacing: 14) {
                    FeedPlanChip(text: live.allStepsTitle ?? "").font(FeedType.quiet)
                    FeedPlanChip(text: live.allStepsTitle ?? "", lit: true).font(FeedType.quiet)
                    FeedPlanChip(text: live.runLine.step).font(LLMiniType.body)
                    FeedPlanChip(text: live.runLine.step, lit: true).font(LLMiniType.body)
                }
                .padding(.horizontal, FeedMetrics.rowInset)
            }
            .padding(16)
        }
        func runLine(_ width: CGFloat) -> some View {
            VStack(alignment: .leading, spacing: 12) {
                AgentPinnedRunBar(activity: RunActivityPresentation(state: .readingContext(tokens: 11_700, etaSeconds: nil),
                                                                    startedAt: .now.addingTimeInterval(-13), tasks: tasks),
                                  promptPercentage: { 99 }, plan: live, selectPlanStep: { _ in }, onPause: {}, onStop: {})
                AgentPinnedRunBar(activity: RunActivityPresentation(state: .reasoning, startedAt: .now.addingTimeInterval(-13), tasks: tasks),
                                  plan: live, selectPlanStep: { _ in }, onPause: {}, onStop: {})
                ComposerRunStateLine(mark: .paused, title: "Paused", detail: "Worked for 2m 10s",
                                     plan: paused, selectPlanStep: { _ in }) {
                    Button("Resume") {}.buttonStyle(ComposerRunActionStyle()).composerTrailing()
                }
            }
            .frame(width: width)
            .padding(.horizontal, 16).padding(.vertical, 10)
            .background(LLMiniUI.raised, in: RoundedRectangle(cornerRadius: 14, style: .continuous))
            .padding(16)
        }
        // The composer at its widest column, and in the narrowest window (a
        // 340 pt chat column less the column's and the composer's insets).
        try render("run-line-chip-wide", width: 728 + 64) { runLine(728) }
        try render("run-line-chip-narrow", width: 276 + 64) { runLine(276) }
    }

    func testThePlanPopoverScrollsOnlyALongPlan() {
        let twelve = Self.calculatorOutline(current: 8, mark: .working)
        XCTAssertLessThanOrEqual(twelve.rows.count, FeedPlanPopover.rowsShown, "Twelve steps need no scrolling")
        let long = FeedPlanOutline.make(tasks: (1...30).map { .init(title: "Step \($0)", status: $0 < 20 ? .done : $0 == 20 ? .running : .pending) },
                                        mark: .waitingForUser)!
        XCTAssertGreaterThan(long.rows.count, FeedPlanPopover.rowsShown)
        XCTAssertEqual(long.current?.number, 20)
        XCTAssertEqual(long.current?.mark, .waiting)
        XCTAssertNil(FeedPlanOutline.make(tasks: [], mark: .working))
    }

    // MARK: - A weak model: thirty passes in one step

    /// What a small model's run looks like: every pass is a short thought and
    /// one tool call, with no text; the same build fails again and again.
    /// A scheduled Computer run without a user-visible plan keeps only its
    /// runtime tool board. The feed shows work without step rows or a plan count.
    func testARunWithoutAPlanShowsItsWorkWithoutSteps() throws {
        let now = Date.now
        let fixture = try Fixture(start: now.addingTimeInterval(-240), goal: "In Safari, find tomorrow's weather for Puerto Princesa.")
        fixture.state.tasks = [.init(title: "Run open url", status: .done), .init(title: "Run get app state", status: .running)]
        fixture.pass(thought: "Use a weather site that has a page for the city. Open it in Safari.", seconds: 52, reasoningTokens: 60)
        fixture.command("open https://example.com/weather/puerto-princesa", output: "Opened.", seconds: 2)
        fixture.pass(thought: "The page is open. Read the forecast for tomorrow.", seconds: 9, reasoningTokens: 20)
        fixture.command("read the page", output: "Mon 23: 31° / 25°, showers", seconds: 1)
        fixture.pass(thought: "Tomorrow is Monday the 23rd: 31 and 25 degrees with showers. Report it and name the site.", seconds: 6, unfinished: true)

        let live = fixture.feed(live: .init(isLive: true))
        XCTAssertTrue(live.steps.isEmpty, "A board of tool calls is not a plan")
        XCTAssertNil(live.beforePlan, "Without a plan the work stays loose")
        XCTAssertNil(live.run)
        let blocks = FeedBlock.blocks(for: live.before, streaming: fixture.streaming)
        XCTAssertEqual(blocks.map { $0.id.split(separator: ".").first.map(String.init) ?? "" }.suffix(2), ["thinking", "writing"])
        XCTAssertTrue(blocks.contains { if case .thought = $0 { return true } else { return false } }, "Earlier thoughts stay in the feed")
        XCTAssertTrue(blocks.contains { if case .commands = $0 { return true } else { return false } })
        try render("no-plan-run", width: 1048) {
            FeedColumn(title: "Weather", feed: live, fixture: fixture, expansion: FeedExpansion(),
                       startedAt: now.addingTimeInterval(-240))
        }
    }

    func testAWeakModelsStepStaysOneCalmStep() throws {
        let now = Date.now
        let steps = ["Implement the calculator", "Run tests, fix errors, verify swift test", "Launch the app and verify the window"]
        let fixture = try Fixture(start: now.addingTimeInterval(-1_900), goal: "Build a native macOS calculator with SwiftUI and tests.")
        fixture.plan([(steps[0], .running), (steps[1], .pending), (steps[2], .pending)])
        fixture.pass(thought: "Create the package and the engine.", seconds: 40, reasoningTokens: 30)
        fixture.write("Package.swift", added: 22, created: true)
        fixture.pass(thought: "Now the engine.", seconds: 120, reasoningTokens: 12)
        fixture.write("Sources/CalcCore/Calculator.swift", added: 96, created: true)
        fixture.plan([(steps[0], .done), (steps[1], .running), (steps[2], .pending)])
        let failures = [
            "CalculatorTests.swift:27: error: XCTAssertEqual failed: (\"5\") is not equal to (\"6\")",
            "CalculatorTests.swift:41: error: XCTAssertEqual failed: (\"0\") is not equal to (\"Error\")",
            "Calculator.swift:88:13: error: cannot assign to property: 'pending' is a 'let' constant",
        ]
        for index in 0..<30 {
            let thought = ["The test still fails. The operator is applied twice; clear the pending operation after equals.",
                           "Division by zero must show Error. Return early from apply.",
                           "pending is a let constant. Make it a var and build again."][index % 3]
            fixture.pass(thought: thought, seconds: 18 + Double(index % 4), speed: 5.6, reasoningTokens: 40 + index)
            if index.isMultiple(of: 2) {
                fixture.write("Sources/CalcCore/Calculator.swift", added: 2 + index % 3, removed: 1 + index % 2)
            } else if index == 29 {
                fixture.command("swift test", output: "Test run with 14 tests in 2 suites passed after 0.5 seconds.", seconds: 6.2)
            } else {
                fixture.command("swift test", output: "Building for debugging...\n" + failures[(index / 2) % 3], exit: 1, seconds: 5.8)
            }
        }
        fixture.pass(thought: "All 14 tests pass now. Mark the step done and launch the app.", seconds: 5, unfinished: true)

        let live = fixture.feed(live: .init(isLive: true))
        XCTAssertEqual(live.steps[1].line.state, .working)
        let blocks = FeedBlock.blocks(for: live.steps[1].items, streaming: fixture.streaming)
        // Thirty passes are four blocks: the file they changed, their commands,
        // what the model decided last, and the model thinking now.
        XCTAssertEqual(blocks.map { $0.id.split(separator: ".").first.map(String.init) ?? "" }, ["files", "commands", "thought", "thinking", "writing"])
        if case .commands(_, let messages) = blocks[1] { XCTAssertEqual(messages.count, 15) } else { XCTFail("commands") }
        if case .thought(_, let messages) = blocks[2] { XCTAssertEqual(messages.count, 30) } else { XCTFail("thought") }
        try render("weak-model-open", width: 1048) {
            FeedColumn(title: "Calculator", feed: live, fixture: fixture, expansion: FeedExpansion(),
                       startedAt: now.addingTimeInterval(-1_900))
        }

        // The same step finished: one line, and everything it had on a click.
        fixture.streaming?.content = "<think>All 14 tests pass now. Mark the step done and launch the app.\n</think>\n\n"
        fixture.streaming = nil
        fixture.plan([(steps[0], .done), (steps[1], .done), (steps[2], .running)])
        let done = fixture.feed(live: .init(stopReason: "Paused"))
        XCTAssertEqual(done.steps[1].line.state, .done)
        XCTAssertEqual(done.steps[1].line.result.plainText, "Calculator.swift +45 · tests passed")
        let expansion = FeedExpansion()
        try render("weak-model-closed", width: 1048) {
            FeedColumn(title: "Calculator", feed: done, fixture: fixture, expansion: expansion, duration: "32 min")
        }
        expansion.toggle(\.steps, done.steps[1].id)
        try render("weak-model-step-opened", width: 1048) {
            FeedColumn(title: "Calculator", feed: done, fixture: fixture, expansion: expansion, duration: "32 min")
        }
    }

    // MARK: - A pass the app cut

    /// One pass reached the output limit while it wrote a whole file; the
    /// next one wrote the file in parts. The cut is one quiet line.
    func testAPassCutAtTheLimitIsOneQuietLine() throws {
        let now = Date.now
        let fixture = try Fixture(start: now.addingTimeInterval(-600), goal: "Build the SwiftUI calculator view.")
        fixture.plan([("Build the SwiftUI interface", .running), ("Write tests", .pending)])
        let cut = fixture.pass(thought: "Write CalculatorView.swift with the display and the button grid in one call.",
                               "Writing the whole view in one file.", seconds: 240, reasoningTokens: 60)
        cut.content += AgentRepetitionRetention.lengthCutMark
        cut.stoppedAgentPassDisplayText = cut.content + "\n\n_(Interrupted)_"
        let notice = fixture.add("tool", "The response reached the output limit.")
        notice.toolName = "generation_notice"; notice.toolRunIdentifier = UUID().uuidString.lowercased()
        fixture.wait(0.2)
        fixture.pass(thought: "The call was cut. Create the file with the display first, then add the grid with edit_file.",
                     seconds: 120, reasoningTokens: 48)
        fixture.write("Sources/CalculatorApp/CalculatorView.swift", added: 62, created: true)
        fixture.pass(seconds: 90)
        fixture.write("Sources/CalculatorApp/CalculatorView.swift", added: 54)
        fixture.command("swift build", output: "Build complete! (3.90s)", seconds: 4.1)
        fixture.pass(thought: "The view builds. Next: the tests.", seconds: 4, unfinished: true)

        let feed = fixture.feed(live: .init(isLive: true))
        let blocks = FeedBlock.blocks(for: feed.steps[0].items, streaming: fixture.streaming)
        XCTAssertEqual(blocks.map { $0.id.split(separator: ".").first.map(String.init) ?? "" },
                       ["cut", "files", "commands", "thought", "thinking", "writing"])
        guard case .cut(let pass, let words) = blocks[0] else { return XCTFail("cut") }
        XCTAssertEqual(words, "The response reached the output limit.")
        let kept = PlanFeedBuilder.keptText(pass)
        XCTAssertEqual(kept, "Write CalculatorView.swift with the display and the button grid in one call.\n\nWriting the whole view in one file.")
        XCTAssertFalse(kept.contains("cut:")); XCTAssertFalse(kept.contains("Interrupted"))
        XCTAssertTrue(pass.content.contains("[… cut:"), "The saved message is not changed")

        let expansion = FeedExpansion()
        try render("cut-pass", width: 1048) {
            FeedColumn(title: "Calculator", feed: feed, fixture: fixture, expansion: expansion, startedAt: now.addingTimeInterval(-600))
        }
        expansion.toggle(\.thoughts, ObjectIdentifier(pass))
        try render("cut-pass-opened", width: 1048) {
            FeedColumn(title: "Calculator", feed: feed, fixture: fixture, expansion: expansion, startedAt: now.addingTimeInterval(-600))
        }
    }

    // MARK: - A chat without a plan, and a finished run

    func testChatModeAndAFinishedRun() throws {
        let now = Date.now
        // Chat mode: the same blocks, without steps.
        let chat = try Fixture(start: now.addingTimeInterval(-90), goal: "Why does a SwiftUI app started from a bare executable get no key events?")
        chat.thread.agentMode = false
        chat.pass(thought: "A process without a bundle starts as an accessory. It needs the regular activation policy to take key events.",
                  "A bare executable has no app bundle, so it starts with the accessory activation policy and never becomes the key application. Call `NSApp.setActivationPolicy(.regular)` and `NSApp.activate()` when the app launches.",
                  seconds: 22, speed: 31.5, reasoningTokens: 120)
        let chatFeed = chat.feed(live: .init())
        XCTAssertFalse(chatFeed.hasPlan)
        XCTAssertEqual(FeedBlock.blocks(for: chatFeed.before).map { $0.id.split(separator: ".").first.map(String.init) ?? "" }, ["thought", "row"])
        try render("chat-mode", width: 1048) {
            FeedColumn(title: "Key events", feed: chatFeed, fixture: chat, expansion: FeedExpansion())
        }

        // A finished run: every step one line, the report, the summary.
        let fixture = try canvasRun(now: now)
        fixture.streaming?.content = "<think>Set the activation policy to .regular when the app launches.\n</think>\n\n"
        fixture.streaming = nil
        let steps = fixture.state.tasks.map(\.title)
        fixture.wait(120)
        fixture.command("git commit -m Calculator", output: "[main 3f2a1c9] Calculator", seconds: 0.4)
        fixture.plan(steps.map { ($0, .done) })
        fixture.pass("The calculator is built, tested and launches with a window. Run it with `swift run Calculator`.", seconds: 30)
        fixture.record.status = .completed
        let finished = fixture.feed(live: .init())
        XCTAssertEqual(finished.stepsDone, 7)
        XCTAssertEqual(finished.after.count, 1)
        try render("chat-finished", width: 1048) {
            FeedColumn(title: "Native macOS calculator", feed: finished, fixture: fixture, expansion: FeedExpansion(), duration: "31 min",
                summary: .init(outcome: .done, duration: "31 min", stepsDone: 7, stepsTotal: 7, speed: "3.1 tok/s",
                               filesChanged: 3, added: 287, removed: 0, testsPassed: nil))
        }
    }

    // MARK: - The run line (States.dc.html)

    func testEveryStateOfTheRunLine() throws {
        let plan = (1...12).map { AgentRuntime.TaskItem(title: $0 == 5 ? "SwiftUI calculator view" : "Step \($0)",
                                                        status: $0 < 5 ? .done : $0 == 5 ? .running : .pending) }
        func live(_ state: RunActivityState) -> some View {
            AgentPinnedRunBar(activity: RunActivityPresentation(state: state, startedAt: .now.addingTimeInterval(-21), tasks: plan),
                              plan: FeedPlanOutline.make(tasks: plan, mark: RunMarkPolicy.mark(for: state)), selectPlanStep: { _ in },
                              onPause: {}, onStop: {})
        }
        try render("run-line-states", width: 760) {
            VStack(alignment: .leading, spacing: 12) {
                ForEach(Array([
                    ("Читает контекст", AnyView(live(.readingContext(tokens: 211, etaSeconds: nil, newTokens: 211)))),
                    ("Думает", AnyView(live(.reasoning))),
                    ("Пишет файл", AnyView(live(.editingFiles(1)))),
                    ("Ждёт инструмент", AnyView(live(.runningTerminal))),
                    ("Ждёт вашего ответа", AnyView(live(.waitingForApproval))),
                    ("На паузе", AnyView(ComposerRunStateLine(mark: .paused, title: "Paused",
                        plan: FeedPlanOutline.make(tasks: plan, mark: .paused), selectPlanStep: { _ in }) {
                        Button("Resume") {}.buttonStyle(ComposerRunActionStyle()) })),
                    ("Готово", AnyView(ComposerRunStateLine(mark: .done, title: "Done", detail: "Worked for 14m 2s",
                        plan: FeedPlanOutline.make(tasks: plan.map { .init(title: $0.title, status: .done) }, mark: .done), selectPlanStep: { _ in }) { EmptyView() })),
                    ("Остановилась с ошибкой", AnyView(ComposerRunStateLine(mark: .failed, title: "Stopped", detail: "The build failed twice",
                        plan: FeedPlanOutline.make(tasks: plan, mark: .failed), selectPlanStep: { _ in }) {
                        Button("Retry") {}.buttonStyle(ComposerRunActionStyle()) })),
                ].enumerated()), id: \.offset) { _, row in
                    HStack(spacing: 28) {
                        Text(verbatim: row.0).font(FeedType.text).foregroundStyle(LLMiniUI.textSecondary).frame(width: 190, alignment: .leading)
                        row.1.padding(.horizontal, 16).padding(.vertical, 8)
                            .background(LLMiniUI.raised, in: RoundedRectangle(cornerRadius: 14, style: .continuous))
                    }
                }
            }
            .padding(24)
        }
    }

    // MARK: - Project permissions

    /// Three rows like the composer's mode menu: the name, one short line, the
    /// chosen one checked. Full access carries the warning triangle.
    func testThePermissionRowsAreThreeShortLines() {
        let rows = ProjectPermissionRow.rows(selection: .allowFileEdits)
        XCTAssertEqual(rows.map(\.mode), [.askBeforeChanges, .allowFileEdits, .allowCommands])
        XCTAssertEqual(rows.map(\.title), ["Ask", "Project folder", "Full access"])
        XCTAssertEqual(rows.map(\.summary), ["Asks before edits and commands", "Works freely inside the folder",
                                              "No questions. Commands can change any file"])
        XCTAssertEqual(rows.map(\.isSelected), [false, true, false])
        XCTAssertEqual(rows.map(\.isWarning), [false, false, true])
        XCTAssertEqual(rows.last?.symbol, ProjectAccessChipLabel.warningSymbol)
        for mode in ProjectPermissionRow.modes {
            XCTAssertEqual(ProjectPermissionRow.rows(selection: mode).filter(\.isSelected).map(\.mode), [mode])
        }
        XCTAssertTrue(ProjectPermissionRow.rows(selection: .chatOnly).allSatisfy { !$0.isSelected })
        // The long explanations stay what they were; "Details" shows them.
        XCTAssertTrue(ProjectAccessMode.allowCommands.detail.contains(ProjectAccessMode.protectedPathsNote))
    }

    /// "Run commands" is the positive form of the stored "commands disabled".
    func testRunCommandsIsTheInverseOfTheStoredNoCommands() {
        var stored: Bool? = nil
        let binding = RunCommandsSwitch.binding(commandsDisabled: { stored }, save: { stored = $0 })
        XCTAssertTrue(binding.wrappedValue, "A chat that never chose runs commands")
        binding.wrappedValue = false
        XCTAssertEqual(stored, true, "Off stores commands disabled")
        XCTAssertFalse(binding.wrappedValue)
        binding.wrappedValue = true
        XCTAssertEqual(stored, false)
        XCTAssertTrue(binding.wrappedValue)
        XCTAssertTrue(RunCommandsSwitch.isOn(commandsDisabled: false))
        XCTAssertFalse(RunCommandsSwitch.isOn(commandsDisabled: true))
    }

    /// The folder mode's name is "Project folder" wherever it is a label; the
    /// sentences that describe it keep their words.
    func testTheFolderModeIsNamedProjectFolder() {
        XCTAssertEqual(ProjectAccessMode.allowFileEdits.title, "Project folder")
        XCTAssertEqual(ScheduledTaskCopy.current.title(ProjectAccessMode.allowFileEdits), "Project folder")
        XCTAssertEqual(ProjectAccessMode.allowFileEdits.detail.hasPrefix("Project files and confined commands run freely."), true)
        XCTAssertEqual(CommandHandlingChoice.project.title, "Work freely in the project folder",
                       "The first command card's answer is a sentence, not the mode's name")
    }

    /// The popover with each level chosen, its Details open, and the composer's
    /// access control with the new name. About half as tall as the radio list.
    func testThePermissionsPopoverIsCompact() throws {
        func panel(_ mode: ProjectAccessMode, details: Bool = false, commandsOff: Bool = false) -> ProjectPermissionsPanel {
            ProjectPermissionsPanel(selection: mode, select: { _ in }, runCommands: .constant(!commandsOff),
                                    subagents: .constant(true), projectMemory: .constant(true), showsDetails: details)
        }
        for (name, mode) in [("ask", ProjectAccessMode.askBeforeChanges), ("project-folder", .allowFileEdits),
                             ("full-access", .allowCommands)] {
            try render("access-popover-" + name, width: ProjectPermissionsPanel.width) {
                panel(mode).background(LLMiniUI.raised)
            }
        }
        try render("access-popover-details", width: ProjectPermissionsPanel.width) {
            panel(.allowCommands, details: true).background(LLMiniUI.raised)
        }
        try render("access-popover-locked", width: ProjectPermissionsPanel.width) {
            ProjectPermissionsPanel(selection: .askBeforeChanges, select: { _ in }, lockReason: .missingProject,
                                    runCommands: .constant(true), showsAgentSwitches: false,
                                    subagents: .constant(false), projectMemory: .constant(false))
                .background(LLMiniUI.raised)
        }
        let host = NSHostingView(rootView: panel(.allowCommands))
        host.frame = NSRect(x: 0, y: 0, width: ProjectPermissionsPanel.width, height: 10)
        host.layoutSubtreeIfNeeded()
        // The radio list with paragraphs, the amber line and three switches was about 440 pt.
        XCTAssertLessThanOrEqual(host.fittingSize.height, 320)
        XCTAssertLessThanOrEqual(host.fittingSize.width, 350)

        try render("access-composer-project-folder", width: 420) {
            VStack(alignment: .leading, spacing: 10) {
                ProjectAccessChipLabel(title: ProjectAccessMode.allowFileEdits.title, commandsDisabled: false)
                ProjectAccessChipLabel(title: ProjectAccessMode.allowFileEdits.title, commandsDisabled: true)
                ProjectAccessChipLabel(title: ProjectAccessMode.allowCommands.title,
                                       symbol: ProjectAccessChipLabel.warningSymbol, commandsDisabled: false)
            }
            .padding(16)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(LLMiniUI.raised)
        }
    }

    /// Render Russian and German permission labels, including the rows, switches
    /// and footnote. Read the catalogs directly while XCTest runs in English.
    func testThePermissionsPopoverInRussianAndGerman() throws {
        let app = Bundle(for: FeedExpansion.self)
        for language in ["ru", "de"] {
            let table = try XCTUnwrap(app.path(forResource: language, ofType: "lproj").flatMap(Bundle.init(path:)), language)
            func word(_ key: String) -> String {
                let value = table.localizedString(forKey: key, value: nil, table: "Localizable")
                XCTAssertFalse(value.isEmpty, "\(language): \(key)")
                return value
            }
            // The table is the language's own ("Details" and "Full access" read the same in German).
            XCTAssertNotEqual(word("Project folder"), "Project folder", language)
            let titles = ["Ask", "Project folder", "Full access"].map(word)
            let summaries = ["Asks before edits and commands", "Works freely inside the folder",
                             "No questions. Commands can change any file"].map(word)
            let switches = ["Run commands", "Subagents", "Project memory"].map(word)
            // One-line words have room: a title beside its icon and check, a switch's label beside the switch.
            let medium = NSFont.systemFont(ofSize: 13, weight: .medium), regular = NSFont.systemFont(ofSize: 13)
            for title in titles { XCTAssertLessThan((title as NSString).size(withAttributes: [.font: medium]).width, 240, title) }
            for label in switches { XCTAssertLessThan((label as NSString).size(withAttributes: [.font: regular]).width, 240, label) }
            let rows = ProjectPermissionRow.modes.enumerated().map {
                ProjectPermissionRow(mode: $0.element, isSelected: $0.element == .allowFileEdits,
                                     title: titles[$0.offset], summary: summaries[$0.offset])
            }
            try render("access-popover-" + language, width: ProjectPermissionsPanel.width) {
                VStack(alignment: .leading, spacing: 8) {
                    VStack(alignment: .leading, spacing: 2) {
                        ForEach(rows) { row in ProjectPermissionModeRow(row: row) {} }
                    }
                    Rectangle().fill(LLMiniUI.hairline).frame(height: 1).padding(.horizontal, 8)
                    VStack(alignment: .leading, spacing: 2) {
                        ForEach(switches, id: \.self) { label in
                            ProjectPermissionSwitchRow(title: label, isOn: .constant(true), identifier: label)
                        }
                    }
                    Rectangle().fill(LLMiniUI.hairline).frame(height: 1).padding(.horizontal, 8)
                    ProjectPermissionFootnote(showsDetails: .constant(false), text: word("Git data and instruction files always ask."),
                                              details: word("Details"), less: word("Show less"))
                }
                .padding(8)
                .frame(width: ProjectPermissionsPanel.width, alignment: .leading)
                .background(LLMiniUI.raised)
            }
        }
    }

    // MARK: - D3: the Preview chip and the one Thinking menu

    /// The run line while the model writes a file: the Preview chip before
    /// the step chip, with the clock. Wide, medium and the narrowest window;
    /// the preview open beside the chat (inline) and closed (a narrow window,
    /// where it opens as a popover).
    func testTheRunLineWhileAFileIsWritten() throws {
        let progress = GenerationTokenProgress()
        progress.recordToken(decoded: "<tool_call><function=write_file><parameter=path>Sources/CalculatorCore/CalculatorState.swift</parameter>")
        progress.recordToken(decoded: "<parameter=content>import Foundation\n\nstruct CalculatorState {")
        progress.flushTargetParserForTesting()
        let snapshot = progress.snapshot
        XCTAssertTrue(StreamedFilePreviewPresentation.hasPreview(in: snapshot))
        let tasks = Self.thirteenSteps.enumerated().map {
            AgentRuntime.TaskItem(title: $0.element, status: $0.offset < 3 ? .done : $0.offset == 3 ? .running : .pending)
        }
        let plan = try XCTUnwrap(FeedPlanOutline.make(tasks: tasks, mark: .working))
        let activity = RunActivityPresentation(state: .editingFiles(1), startedAt: .now.addingTimeInterval(-34), tasks: tasks)
        let runID = UUID()
        func line(_ width: CGFloat, inline: Bool) -> some View {
            AgentPinnedRunBar(activity: activity, streamActivity: { snapshot },
                progressLineSource: { AgentProgressLineSample(runID: runID, activity: activity, pass: nil, passElapsed: 34,
                                                              stream: snapshot, percentage: nil, history: []) },
                plan: plan, selectPlanStep: { _ in }, onPause: {}, onStop: {})
                .environment(\.liveFilePreviewFitsInline, inline)
                .frame(width: width)
                .padding(.horizontal, 16).padding(.vertical, 10)
                .background(LLMiniUI.raised, in: RoundedRectangle(cornerRadius: 14, style: .continuous))
        }
        for (name, width) in [("wide", CGFloat(728)), ("medium", 480), ("narrow", 276)] {
            try render("run-line-preview-" + name, width: width + 64) {
                VStack(alignment: .leading, spacing: 12) {
                    line(width, inline: true)
                    line(width, inline: false)
                }
                .padding(16)
            }
        }
    }

    private static let budgetModel = ModelRuntimeProvider(format: .mlx, packageFormat: .mlxSafetensors, kind: .llm,
        capabilities: ModelCapabilities(toolCalling: .declared, thinkingControl: .declared))
    private static let effortModel = ModelRuntimeProvider(format: .mlx, packageFormat: .mlxSafetensors, kind: .llm,
        capabilities: ModelCapabilities(toolCalling: .declared, thinkingControl: .declared, reasoningEffortControl: .declared,
                                        reasoningStrengths: [.none, .low, .medium, .high]))

    /// The Thinking popover open: a model the app limits in Agent and in
    /// Chat, and a model that takes the effort word.
    func testTheOneThinkingMenu() throws {
        let defaults = MemoryOnlyTestDefaults()
        func menu(_ provider: ModelRuntimeProvider, agentLike: Bool, level: ReasoningStrength) -> some View {
            let levels = ThinkingMenu.levels(provider: provider)
            return ThinkingEffortContent(
                options: ThinkingMenu.options(levels: levels, provider: provider, agentLike: agentLike, binary: false,
                    recommended: .low, tokensPerSecond: 15.6, defaults: defaults),
                selectedID: level.rawValue,
                footnote: ThinkingMenu.caption(level, provider: provider, agentLike: agentLike, tokensPerSecond: 15.6, defaults: defaults),
                select: { _ in })
        }
        XCTAssertEqual(ThinkingMenu.levels(provider: Self.budgetModel).count, 6)
        try render("thinking-menu-agent", width: 304) { menu(Self.budgetModel, agentLike: true, level: .low) }
        try render("thinking-menu-chat", width: 304) { menu(Self.budgetModel, agentLike: false, level: .low) }
        try render("thinking-menu-effort", width: 304) { menu(Self.effortModel, agentLike: true, level: .medium) }
        // The closed controls: the composer's word and the panel's native menu.
        try render("thinking-closed", width: 420) {
            VStack(alignment: .leading, spacing: 12) {
                ThinkingPickerLabel(title: ThinkingMenu.label(.low, provider: Self.budgetModel, defaults: defaults),
                                    compactTitle: "Low", gauge: .strength(.low), plain: true)
                ThinkingPickerLabel(title: ThinkingMenu.label(.xhigh, provider: Self.budgetModel, defaults: defaults),
                                    gauge: .strength(.xhigh), plain: true)
                ThinkingPickerLabel(title: ThinkingMenu.label(.medium, provider: Self.effortModel, defaults: defaults),
                                    gauge: .strength(.medium), plain: true)
                ForEach([true, false], id: \.self) { agent in
                    Picker("Thinking", selection: .constant(ReasoningStrength.low)) {
                        ForEach(ThinkingMenu.levels(provider: Self.budgetModel)) {
                            Text(ThinkingMenu.rowTitle($0, provider: Self.budgetModel, agentLike: agent, defaults: defaults)).tag($0)
                        }
                    }
                    .pickerStyle(.menu).fixedSize()
                }
            }
            .padding(16).frame(maxWidth: .infinity, alignment: .leading).background(LLMiniUI.raised)
        }
    }

    /// The menu's rows in Russian and German, read from those languages'
    /// tables (the test process runs in English).
    func testTheOneThinkingMenuInRussianAndGerman() throws {
        let app = Bundle(for: FeedExpansion.self)
        for language in ["ru", "de"] {
            let table = try XCTUnwrap(app.path(forResource: language, ofType: "lproj").flatMap(Bundle.init(path:)), language)
            func word(_ key: String) -> String { table.localizedString(forKey: key, value: nil, table: "Localizable") }
            XCTAssertNotEqual(word("%@ per reply"), "%@ per reply", language)
            let names: [ReasoningStrength: String] = [.none: "Off", .minimal: "Minimal", .low: "Low", .medium: "Medium",
                                                     .high: "High", .xhigh: "Extra High"]
            func options(agent: Bool) -> [ThinkingPickerOption] {
                ReasoningStrength.allCases.map { level in
                    let detail: String
                    if level == .none { detail = word("Direct replies without extra reasoning.") }
                    else if let tokens = level.thoughtTokens {
                        detail = String(format: word(agent ? "%@ per step" : "%@ per reply"), ReasoningBudgetPolicy.limitTitle(tokens))
                    } else { detail = word("No limit") }
                    return ThinkingPickerOption(id: level.rawValue, title: word(names[level] ?? ""), detail: detail,
                                                gauge: .strength(level), recommended: level == .low,
                                                costly: level == .high || level == .xhigh)
                }
            }
            for agent in [true, false] {
                try render("thinking-menu-\(language)-\(agent ? "agent" : "chat")", width: 304) {
                    ThinkingEffortContent(options: options(agent: agent), selectedID: "low",
                        footnote: String(format: word(agent ? "Up to ~%lld min per step" : "Up to ~%lld min per reply"), 5),
                        select: { _ in })
                }
            }
        }
    }

    /// The scheduled task's Thinking well: "Low · 4K" in one menu, no limit beside it.
    func testTheScheduledTasksThinkingRow() throws {
        let copy = ScheduledTaskCopy(language: Locale(identifier: "en"), calendar: .init(identifier: .gregorian))
        let levels: [LLMiniDialogSelect<ReasoningStrength>.Option] = ReasoningStrength.allCases.map {
            .init(value: $0, title: copy.thinking($0, binary: false,
                                                  limit: $0.thoughtTokens ?? ReasoningBudgetPolicy.unlimited))
        }
        XCTAssertEqual(levels.map(\.title), ["Off", "Minimal · 2K", "Low · 4K", "Medium · 8K", "High · 16K", "Extra High · No limit"])
        XCTAssertEqual(ScheduledThinkingSelect.value(levels: levels, level: .low, limits: [], limit: 0), "Low · 4K")
        try render("scheduled-thinking-row", width: 420) {
            LLMiniDialogRow(label: copy("Thinking")) {
                ScheduledThinkingSelect(label: copy("Thinking"), levels: levels, level: .constant(.low), limits: [],
                                        limit: .constant(0), limitHeading: "", unavailable: copy("Unavailable"))
            }
            .padding(16).background(LLMiniUI.raised)
        }
    }

    // MARK: - What the blocks say

    func testAFailedCommandSaysWhatWentWrongFirst() {
        XCTAssertEqual(FeedCommand.errorLine(in: "Building for debugging...\n/Users/example/calc/Sources/CalculatorApp/CalculatorView.swift:42:17: error: cannot find 'engine' in scope\n        engine.input(.digit(7))"),
                       "CalculatorView.swift:42: cannot find 'engine' in scope")
        XCTAssertEqual(FeedCommand.errorLine(in: "fatal: ambiguous argument 'HEAD': unknown revision"),
                       "fatal: ambiguous argument 'HEAD': unknown revision")
        XCTAssertEqual(FeedCommand.errorLine(in: "error: no such module 'CalcCore'\nmore"), "no such module 'CalcCore'")
        XCTAssertNil(FeedCommand.errorLine(in: "\n\n"))
        XCTAssertEqual(FeedCommand.inlineResult("0\n"), "0")
        XCTAssertNil(FeedCommand.inlineResult("line one\nline two"))
        XCTAssertEqual(FeedCommand.oneLine("set -o pipefail\nswift build 2>&1 | tail -40\n"), "set -o pipefail; swift build 2>&1 | tail -40")
        XCTAssertEqual(FeedThought(passes: ["a"], seconds: 14.1, tokens: 612).title, "Thought 14s")
        XCTAssertEqual(FeedThought(passes: ["a"]).title, "Thought")
        XCTAssertEqual(FeedDuration.command(3.14), "3.1s")
    }

    /// Show the model's own words alongside the app's closing note.
    func testAThoughtTheAppClosedShowsTheModelsOwnWords() {
        let draft = Self.draftThought
        let own = "These two tests contradict. `testRepeatedEquals` expects = to repeat the last operation, `testEqualsAfterResult` expects it to keep the result. Let me re-read them: `testRepeatedEquals`:"
        XCTAssertEqual(ThoughtExcerpt.lastPhrases(draft), own)
        let chain = ThoughtExcerpt.chain(draft)
        XCTAssertEqual(chain.map(\.isCode), [false, true, false])
        XCTAssertEqual(chain.first(where: \.isConclusion)?.text, own)
        XCTAssertEqual(chain[1].text, "func testRepeatedEquals() {\n    engine.inputDigit(5)\n    engine.selectOperation(.add)\n    engine.inputDigit(3)\n    _ = engine.calculate()  // 8\n}")
        XCTAssertEqual(chain.last?.appNote, .codeDraft)
        XCTAssertEqual(chain.last?.text, String(localized: "Closed by LLMmini: code goes in the tool call"))
        XCTAssertFalse(chain.contains { $0.text.contains("```") || $0.text.contains(ThoughtAppNote.codeDraftSentence) })

        // The reasoning limit's sentence.
        let limit = "The pending operation is applied twice. Clear it after equals." + ReasoningBudgetPolicy.closingNote
        XCTAssertEqual(ThoughtExcerpt.lastPhrases(limit), "The pending operation is applied twice. Clear it after equals.")
        XCTAssertEqual(ThoughtExcerpt.chain(limit).map(\.appNote), [nil, .reasoningLimit])

        // A thought of several passes: each sentence of the app leaves, the newest prose is the conclusion.
        let passes = FeedThought(passes: [limit, draft]).text
        XCTAssertEqual(ThoughtExcerpt.lastPhrases(passes), own)
        XCTAssertEqual(ThoughtExcerpt.chain(passes).filter { $0.appNote != nil }.count, 2)

        // Live: the sentence being written and the fence the app closed before it are not shown.
        for cut in [10, 28, 60] {
            let live = ThoughtExcerpt.liveText(String(draft.dropLast(cut)))
            let shown = live.settled + live.writing
            XCTAssertFalse(shown.contains("No more code"), shown)
            XCTAssertTrue(shown.hasSuffix("// 8 }"), shown)
        }
        // A thought that is all code still shows something.
        XCTAssertEqual(ThoughtExcerpt.lastPhrases("```swift\nlet x = 1\n" + ReasoningBudgetPolicy.codeDraftClosingNote), "let x = 1")
        // The model's own words that merely begin like the app's are kept.
        XCTAssertEqual(ThoughtExcerpt.lastPhrases("No more guessing. Read the file."), "No more guessing. Read the file.")
    }
}

// MARK: - P1: the run line in its second pass

extension ChatDesignRenderTests {
    /// The run line on screen since the first pass of a run; in the second
    /// pass (the engine's new progress object) the model writes a file after a
    /// call that finished earlier in the same reply ("Editing 6 files"). The
    /// line reads the engine as the chat's run line does. Wide: the preview
    /// beside the chat, on and off. Narrow: the popover, closed and open.
    func testTheRunLineWhileAFileIsWrittenInItsSecondPass() async throws {
        let key = StreamedFilePreviewPresentation.visibilityKey
        let prior = UserDefaults.standard.object(forKey: key)
        defer { if let prior { UserDefaults.standard.set(prior, forKey: key) } else { UserDefaults.standard.removeObject(forKey: key) } }
        try FileManager.default.createDirectory(at: Self.output, withIntermediateDirectories: true)
        let tasks = Self.thirteenSteps.enumerated().map {
            AgentRuntime.TaskItem(title: $0.element, status: $0.offset < 9 ? .done : $0.offset == 9 ? .running : .pending)
        }
        let plan = try XCTUnwrap(FeedPlanOutline.make(tasks: tasks, mark: .working))
        let activity = RunActivityPresentation(state: .editingFiles(6), startedAt: .now.addingTimeInterval(-22), tasks: tasks)

        func call(_ object: NSObject, _ name: String) -> Any? {
            let selector = NSSelectorFromString(name)
            guard object.responds(to: selector) else { return nil }
            return object.perform(selector)?.takeUnretainedValue()
        }
        /// SwiftUI's accessibility element with this identifier, as VoiceOver finds it.
        func element(_ identifier: String, in root: NSView) -> NSObject? {
            var pending: [Any] = [root], seen = Set<ObjectIdentifier>()
            while !pending.isEmpty, seen.count < 20_000 {
                guard let object = pending.removeLast() as? NSObject, seen.insert(ObjectIdentifier(object)).inserted else { continue }
                let modern = object as? NSAccessibilityProtocol
                if (modern?.accessibilityIdentifier() ?? call(object, "accessibilityIdentifier") as? String) == identifier { return object }
                pending += modern?.accessibilityChildren() ?? call(object, "accessibilityChildren") as? [Any] ?? []
                if let view = object as? NSView { pending += view.subviews }
            }
            return nil
        }
        func value(_ identifier: String, in root: NSView) -> String? {
            guard let object = element(identifier, in: root) else { return nil }
            return ((object as? NSAccessibilityProtocol)?.accessibilityValue() ?? call(object, "accessibilityValue")) as? String
        }
        func press(_ identifier: String, in root: NSView) throws {
            let object = try XCTUnwrap(element(identifier, in: root), identifier)
            if let modern = object as? NSAccessibilityProtocol { _ = modern.accessibilityPerformPress(); return }
            let selector = NSSelectorFromString("accessibilityPerformPress")
            let implementation = try XCTUnwrap(object.method(for: selector), identifier)
            typealias Press = @convention(c) (AnyObject, Selector) -> Bool
            _ = unsafeBitCast(implementation, to: Press.self)(object, selector)
        }

        for (form, width, inline) in [("wide", CGFloat(728), true), ("narrow", CGFloat(276), false)] {
            for dark in [true, false] {
                UserDefaults.standard.set(true, forKey: key)
                let engine = RuntimeCoordinator().engine, threadID = UUID()
                engine.beginContextInspection(runID: UUID(), threadID: threadID)
                engine._installMLXFullHistoryTestingRuntime { _, _, _ in AsyncThrowingStream { $0.finish() } }
                func pass() async throws -> GenerationTokenProgress.Reader {
                    _ = try await engine.fullHistoryAgentPassStream(system: "", messages: [.user("Pass")],
                        tools: [], parameters: .init(), thinkingEnabled: false)
                    return try XCTUnwrap(engine.agentActivityReader(for: threadID))
                }
                let stream = AgentRunLineStream(engine: engine, threadID: threadID)
                let runID = UUID()
                let line = AgentPinnedRunBar(activity: activity, promptPercentage: stream.percentage, streamActivity: stream.snapshot,
                    progressLineSource: { AgentProgressLineSample(runID: runID, activity: activity, pass: nil, passElapsed: 22,
                                                                  stream: stream.snapshot(), percentage: nil, history: []) },
                    plan: plan, selectPlanStep: { _ in }, onPause: {}, onStop: {})
                    .environment(\.liveFilePreviewFitsInline, inline)
                    .frame(width: width)
                    .padding(.horizontal, 16).padding(.vertical, 10)
                    .background(LLMiniUI.raised, in: RoundedRectangle(cornerRadius: 14, style: .continuous))
                    .padding(16)
                    .frame(width: width + 64, alignment: .topLeading)
                    .background(LLMiniUI.canvas)
                    .environment(\.colorScheme, dark ? .dark : .light)
                    .environment(\.locale, Locale(identifier: "en"))
                let host = NSHostingView(rootView: line)
                let window = N30OffscreenWindow.make(width: width + 64, height: 80, dark: dark)
                window.contentView = host
                host.frame = NSRect(x: 0, y: 0, width: width + 64, height: 80)
                window.orderFront(nil)
                defer { window.orderOut(nil); window.contentView = nil; window.close() }
                func settle() async throws {
                    host.layoutSubtreeIfNeeded()
                    try await Task.sleep(for: .milliseconds(700))
                    host.layoutSubtreeIfNeeded()
                }
                func capture(_ state: String) throws {
                    let bitmap = try XCTUnwrap(host.bitmapImageRepForCachingDisplay(in: host.bounds))
                    host.cacheDisplay(in: host.bounds, to: bitmap)
                    try XCTUnwrap(bitmap.representation(using: .png, properties: [:])).write(to: Self.output
                        .appendingPathComponent("run-line-preview-second-pass-\(form)-\(state)-\(dark ? "dark" : "light").png"))
                }
                try await N30Accessibility.withTree {
                    _ = try await pass()                       // the line comes on screen in pass 1
                    try await settle()
                    XCTAssertNil(element("run-line.preview", in: host), "No chip while nothing is written")
                    await engine.finishAgentPass(cancel: false)
                    let second = try await pass()              // pass 2: a new progress object
                    second.tokens.recordToken(decoded: "<tool_call><function=write_file><parameter=path>README.md</parameter>"
                        + "<parameter=content># Calculator\n\nA native macOS Calculator.\n")
                    second.tokens.flushTargetParserForTesting()
                    try await settle()
                    XCTAssertNotNil(element("run-line.preview", in: host), "\(form): the chip in the second pass")
                    if inline {
                        XCTAssertEqual(value("run-line.preview", in: host), String(localized: "Expanded"))
                        try capture("on")
                        UserDefaults.standard.set(false, forKey: key)
                        try await settle()
                        XCTAssertEqual(value("run-line.preview", in: host), String(localized: "Collapsed"))
                        try capture("off")
                    } else {
                        XCTAssertEqual(value("run-line.preview", in: host), String(localized: "Collapsed"))
                        try capture("off")
                        try press("run-line.preview", in: host)
                        try await settle()
                        XCTAssertEqual(value("run-line.preview", in: host), String(localized: "Expanded"))
                        try capture("on")
                        try press("run-line.preview", in: host)
                        try await settle()
                    }
                }
                await engine.finishAgentPass(cancel: true)
            }
        }
    }
}
