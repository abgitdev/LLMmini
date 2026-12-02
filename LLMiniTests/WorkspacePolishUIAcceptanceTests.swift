import AppKit
@preconcurrency import ScreenCaptureKit
import Foundation
import MLXLMCommon
import SwiftData
import SwiftUI
import XCTest
import Vision
@testable import LLMini

/// Finite, opt-in native rendering and interaction coverage. The catalog and
/// transcript are declared specimens; the busy pass uses a held test generator,
/// never inference. Screenshots come from the actual hosted AppKit hierarchy.
/// A process-level watchdog is still required to bound a native layout deadlock.
final class WorkspacePolishUIAcceptanceTests: XCTestCase {
    override class func setUp() {
        super.setUp()
        TestProcessRegistry.shared.install()
    }

    @MainActor
    func testBuild293CouncilRolesAreDiscoverableInEmptyStateAndComposer() async throws {
        let env = ProcessInfo.processInfo.environment
        guard env["LLMINI_BUILD293_E3_SCREENS"] == "1", let path = env["LLMINI_WORKSPACE_POLISH_OUTPUT"] else {
            throw XCTSkip("Isolated Council role controls require opt-in")
        }
        let h = try Harness(output: Self.ownedOutput(path))
        do {
            await h.library.scan(); h.library.selectedModelID = h.library.models.first?.id
            let thread = try h.makeThread(title: "Council role selection")
            thread.councilEnabled = true; thread.agentMode = false
            thread.projectContextEnabled = false; thread.projectPath = nil
            h.mount(selected: [thread], sidebar: false)
            var observed: [String: Int] = [:]
            for dark in [false, true] {
                try await h.capture("e3-empty-\(dark ? "dark" : "light")", width: 1100, dark: dark, test: self, height: 800)
                let views = try h.views(in: XCTUnwrap(h.content))
                for role in ["expert", "critic", "chair"] {
                    observed[role] = views.filter { $0.identifier?.rawValue == "conversation.geometry.council-role-" + role }.count
                }
                observed["roles"] = views.filter { $0.identifier?.rawValue == "conversation.geometry.council-roles" }.count
            }
            for role in ["expert", "critic", "chair"] {
                XCTAssertEqual(observed[role], 1, "The Council empty state exposes the \(role) persona picker")
            }
            XCTAssertEqual(observed["roles"], 1, "The composer exposes Roles beside its mode chip")
            // Once a thread has messages, the mode-adjacent control remains
            // the direct entry point to these same persisted role selections.
            let context = try XCTUnwrap(thread.modelContext)
            for message in [StoredMessage(role: "user", content: "Suggest one useful local app."),
                            StoredMessage(role: "assistant", content: "A private project notebook.", timestamp: .now.addingTimeInterval(0.001))] {
                context.insert(message); message.thread = thread; thread.messages.append(message)
            }
            try context.save()
            try CouncilRoleSelection.save("software-engineer", role: .expert, thread: thread, store: h.store, runtime: h.runtime)
            for dark in [false, true] {
                h.mount(selected: [thread], sidebar: false)
                try await h.capture("e3-conversation-\(dark ? "dark" : "light")", width: 1100, dark: dark, test: self, height: 800)
                // Render the production popover content in an owned offscreen
                // host. AppKit may otherwise clamp a native popover onscreen.
                h.mountSpecimen(CouncilRolesControl(thread: thread, isGenerating: false).pickerContent
                    .environment(h.store).environment(h.runtime).environment(h.personas)
                    .environment(\.inspectsConversationGeometry, true)
                    .preferredColorScheme(dark ? .dark : .light), title: "Council Roles popover content")
                try await h.capture("e3-roles-popover-\(dark ? "dark" : "light")", width: 500, dark: dark, test: self, height: 240)
                let views = try h.views(in: XCTUnwrap(h.content))
                for role in ["expert", "critic", "chair"] {
                    XCTAssertEqual(views.filter { $0.identifier?.rawValue == "conversation.geometry.council-role-" + role }.count, 1)
                }
            }
            XCTAssertEqual(thread.councilExpertPresetID, "software-engineer")
            try await h.cleanup(); try h.finish(failure: nil)
        } catch { try? await h.cleanup(); try? h.finish(failure: error); throw error }
    }

    private struct HarmonyFixtureTokens: TokenIteratorProtocol {
        let tokens: [Int]
        var tokenCount = 0
        var maxTokens: Int? { tokens.count }
        let promptPrefillTime: TimeInterval = 0
        mutating func next() -> Int? {
            guard tokenCount < tokens.count else { return nil }
            defer { tokenCount += 1 }; return tokens[tokenCount]
        }
    }

    @MainActor
    func testBuild293LiveHarmonyAgentTranscript() async throws {
        let env = ProcessInfo.processInfo.environment
        guard env["LLMINI_BUILD293_OSS_SCREENS"] == "1", let path = env["LLMINI_WORKSPACE_POLISH_OUTPUT"] else {
            throw XCTSkip("Isolated live harmony transcript requires opt-in")
        }
        let h = try Harness(output: Self.ownedOutput(path))
        var release: (() -> Void)?
        do {
            await h.library.scan(); let model = try XCTUnwrap(h.library.models.first)
            h.library.selectedModelID = model.id
            h.runtime.engine._installLoadedMetadataForTesting(model, tokensPerSecond: 1, simulatesLoadedContainer: true)
            let thread = try h.makeThread(title: "Scripted native harmony Agent")
            thread.agentMode = true; thread.thinkingEnabled = true; thread.planningEnabled = true
            try h.store.authorizeProjectRoot(WorkspaceRootValidator.validatedDirectory(h.project), for: thread,
                projectAccessMode: .allowCommands, workspaceAccessMode: .fullAccessAndCommands)
            let metadata = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
                .appendingPathComponent(".local/verification/build293/harmony-fixture/mlx")
            let tokenizer = try await LocalTokenizerLoader().load(from: metadata)
            var pass = 0, held = false, joined = 0
            h.runtime.engine._installMLXFullHistoryTestingRuntime { _, _, _ in
                pass += 1; guard pass <= 2 else { throw Failure("Unexpected harmony fixture pass") }
                let number = pass
                let raw = number == 1
                    ? "<|channel|>analysis<|message|>Inspect notes first.<|end|><|start|>assistant to=functions.read_file<|channel|>commentary json<|message|>{\"path\":\"Review notes.txt\"}<|call|>"
                    : "<|channel|>analysis<|message|>Recheck the tool result.<|end|><|start|>assistant<|channel|>analysis<|message|>Second private calculation.\n```swift\nText(\"private code\")\n```\n" + (0..<100).map { "Private reasoning detail \($0): inspect the recorded result carefully.\n" }.joined()
                return AsyncThrowingStream { continuation in
                    let producer = Task { @MainActor in
                        let gate = HarmonyToolProtocol.StopGate(tokenizer: tokenizer)
                        let (tokens, task) = MLXLMCommon.generateTokenTask(promptTokenCount: 16,
                            modelConfiguration: HarmonyToolProtocol.generationConfiguration(.init(id: "metadata-only-script")),
                            tokenizer: tokenizer, iterator: HarmonyFixtureTokens(tokens: tokenizer.encode(text: raw, addSpecialTokens: false)),
                            includeStopToken: true, stopTokenFilter: { gate.allowsStop($0) })
                        var reader = HarmonyToolProtocol.Stream()
                        var decoder = NaiveStreamingDetokenizer(tokenizer: tokenizer)
                        for await event in tokens {
                            if case .token(let token) = event {
                                decoder.append(token: token)
                                if let text = decoder.next() { for value in reader.consume(text) { continuation.yield(value) } }
                                try? await Task.sleep(for: .milliseconds(2))
                            }
                        }
                        await task.value; joined += 1
                        if number == 1 {
                            for value in reader.finish() { continuation.yield(value) }
                            continuation.finish()
                        } else {
                            held = true
                            release = {
                                for value in reader.consume("<|end|><|start|>assistant<|channel|>final<|message|>The notes were inspected.<|return|>") { continuation.yield(value) }
                                for value in reader.finish() { continuation.yield(value) }
                                continuation.finish()
                            }
                        }
                    }
                    continuation.onTermination = { _ in producer.cancel() }
                }
            }
            h.mountSpecimen(ConversationView(thread: thread, controller: h.controller, bottomDockHeight: 0, agentBarLayout: .inlineWorkspace)
                .environment(h.runtime).environment(h.library).environment(h.store)
                .environment(\.inspectsConversationGeometry, true), title: "Native harmony stream")
            XCTAssertTrue(h.controller.send(prompt: "Inspect the notes and report.", images: [], videos: [], docs: [], thread: thread, runtime: h.runtime))
            for _ in 0..<500 where !held { try await Task.sleep(for: .milliseconds(10)) }
            XCTAssertTrue(held); XCTAssertEqual(joined, 2)
            try await Task.sleep(for: .milliseconds(250))
            let live = try XCTUnwrap(thread.sortedMessages.last { $0.role == "assistant" })
            XCTAssertEqual(live.parsedThinking.answer, "")
            XCTAssertFalse(live.parsedThinking.isThinkingFinished)
            XCTAssertTrue(live.parsedThinking.thinking?.contains("Second private calculation.") == true)
            XCTAssertTrue(h.controller.activity(for: thread)?.state.isReasoning == true)
            for dark in [false, true] {
                try await h.capture("g1-live-\(dark ? "dark" : "light")", width: 1000, dark: dark, test: self, height: 800)
                let view = try XCTUnwrap(h.content)
                let bitmap = try XCTUnwrap(view.bitmapImageRepForCachingDisplay(in: view.bounds)); view.cacheDisplay(in: view.bounds, to: bitmap)
                let request = VNRecognizeTextRequest(); request.recognitionLevel = .accurate
                try VNImageRequestHandler(cgImage: XCTUnwrap(bitmap.cgImage)).perform([request])
                let painted = (request.results ?? []).compactMap { $0.topCandidates(1).first?.string }.joined(separator: "\n")
                XCTAssertFalse(painted.contains("<think>"), painted)
                XCTAssertFalse(painted.contains("private code"), painted)
                XCTAssertTrue(painted.contains("Reasoning"), painted)
            }
            try XCTUnwrap(release)(); release = nil
            for _ in 0..<500 where h.controller.isGenerating { try await Task.sleep(for: .milliseconds(10)) }
            XCTAssertFalse(h.controller.isGenerating)
            XCTAssertTrue(thread.messages.contains { $0.role == "assistant" && $0.parsedThinking.answer == "The notes were inspected." })
            try await h.cleanup(); try h.finish(failure: nil)
        } catch { release?(); try await h.cleanup(); throw error }
    }

    @MainActor
    func testBuild292DeliverNowWholeSequenceSpecimens() async throws {
        let environment = ProcessInfo.processInfo.environment
        guard environment["LLMINI_TEST_HOST"] == "1", let path = environment["LLMINI_BUILD292_SCREENS"] else {
            throw XCTSkip("Isolated interruption sequence requires opt-in")
        }
        let harness = try Harness(output: Self.ownedOutput(path))
        var releaseReply: (() -> Void)?
        do {
            await harness.library.scan()
            let model = try XCTUnwrap(harness.library.models.first)
            harness.library.selectedModelID = model.id
            harness.runtime.engine._installLoadedMetadataForTesting(model, tokensPerSecond: 1, simulatesLoadedContainer: true)
            let thread = try harness.makeThread(title: "Synthetic message delivery")
            try harness.store.authorizeProjectRoot(WorkspaceRootValidator.validatedDirectory(harness.project), for: thread,
                projectAccessMode: .allowCommands, workspaceAccessMode: .fullAccessAndCommands)
            thread.maxTokens = 512; thread.thinkingEnabled = false
            var passes = 0, partialStarted = false
            let question = "What did you find in the project notes?"
            harness.runtime.engine._installMLXFullHistoryTestingRuntime(preflight: { _, _ in 64 }) { _, rows, _ in
                passes += 1
                guard passes <= 5 else { throw Failure("Unexpected extra fixture pass") }
                if passes == 3 { XCTAssertEqual(rows.filter { $0.role == .user && $0.content.contains(question) }.count, 1) }
                return AsyncThrowingStream { continuation in
                    func finish() {
                        continuation.yield(.info(GenerateCompletionInfo(promptTokenCount: 64, generationTokenCount: 16, promptTime: 0.01, generationTime: 0.01)))
                        continuation.finish()
                    }
                    switch passes {
                    case 1:
                        continuation.yield(.toolCall(ToolCall(function: .init(name: "read_file", arguments: ["path": .string("Review notes.txt")]))))
                        finish()
                    case 2:
                        continuation.yield(.chunk("I inspected the project notes and am preparing the remaining checks."))
                        partialStarted = true
                    case 3:
                        releaseReply = {
                            continuation.yield(.chunk("The notes contain the synthetic layout fixture. No project change is needed."))
                            finish()
                        }
                    default:
                        continuation.yield(.chunk("The requested inspection is complete. The project files were left unchanged."))
                        finish()
                    }
                }
            }
            harness.mount(selected: [thread], sidebar: false)
            let window = try XCTUnwrap(harness.window)
            if !NSRunningApplication.current.isFinishedLaunching { NSApp.finishLaunching() }
            NSApp.activate(ignoringOtherApps: true)
            NSRunningApplication.current.activate(options: [.activateIgnoringOtherApps])
            window.makeKeyAndOrderFront(nil); window.makeMain()
            XCTAssertTrue(harness.controller.send(prompt: "Inspect the project notes and report what they contain.", images: [], videos: [], docs: [],
                thread: thread, runtime: harness.runtime))
            for _ in 0..<500 where !partialStarted { try await Task.sleep(for: .milliseconds(10)) }
            XCTAssertTrue(partialStarted)
            XCTAssertTrue(harness.controller.enqueue(prompt: question, images: [], videos: [], docs: [], scheduledFor: nil,
                disposition: .steerCurrentRun, thread: thread, runtime: harness.runtime))
            let turn = try XCTUnwrap(thread.visibleQueuedTurns.first)
            let control = try XCTUnwrap(harness.controller.activeAgentPass)
            XCTAssertTrue(harness.controller.canDeliverNow(turn, in: thread))
            try await harness.capture("item13-sequence-01-queued-dark", width: 1000, dark: true, test: self, height: 900)
            try await harness.clickGeometrySurface("queued-message.deliver-now", index: 0)
            for _ in 0..<500 where releaseReply == nil { try await Task.sleep(for: .milliseconds(10)) }
            XCTAssertNotNil(releaseReply); XCTAssertFalse(control.isOpen)
            XCTAssertNotNil(turn.admittedRunID); XCTAssertTrue(thread.visibleQueuedTurns.isEmpty)
            let delivered = try XCTUnwrap(thread.messages.first { $0.isUser && $0.content == question })
            XCTAssertEqual(delivered.deliveredAfterStepStorage, 1)
            XCTAssertEqual(MessageDisplaySnapshot(delivered)?.deliveredAfterStep, 1)
            XCTAssertEqual(thread.messages.filter { $0.isUser && $0.content == question }.count, 1)
            let partial = try XCTUnwrap(thread.messages.first { $0.stoppedAgentPassDisplayText != nil })
            XCTAssertTrue(partial.stoppedAgentPassDisplayText?.contains("_(" + String(localized: "Interrupted") + ")_") == true)
            XCTAssertTrue(partial.stoppedAgentPassDisplayText?.contains("I inspected the project notes") == true)
            XCTAssertFalse(partial.content.contains("_("))
            try await harness.capture("item13-sequence-02-delivered-dark", width: 1000, dark: true, test: self, height: 900)
            try XCTUnwrap(releaseReply)(); releaseReply = nil
            for _ in 0..<500 where harness.controller.isGenerating { try await Task.sleep(for: .milliseconds(10)) }
            XCTAssertFalse(harness.controller.isGenerating)
            XCTAssertTrue(thread.messages.contains { $0.role == "assistant" && $0.content.contains("notes contain the synthetic layout fixture") })
            try await harness.capture("item13-sequence-03-answer-dark", width: 1000, dark: true, test: self, height: 900)
            try await harness.cleanup(); try harness.finish(failure: nil)
        } catch { releaseReply?(); try await harness.cleanup(); throw error }
    }

    /// Native rendering of the three owner-reported states. The stale open
    /// think tag deliberately remains unchanged as activity moves to prefill
    /// and a command, so the previous disclosure must stop looking live.
    @MainActor
    func testBuild273StableRunDurationAndActivity() async throws {
        let env = ProcessInfo.processInfo.environment
        guard env["LLMINI_BUILD273_SCREENS"] == "1",
              env["LLMINI_TEST_HOST"] == "1",
              let path = env["LLMINI_WORKSPACE_POLISH_OUTPUT"] else {
            throw XCTSkip("Isolated run-duration specimens require opt-in")
        }
        let harness = try Harness(output: Self.ownedOutput(path))
        do {
            let start = Date.now.addingTimeInterval(-505)
            let reasoning = StoredMessage(role: "assistant", content: "<think>Inspect the project before editing.", timestamp: start)
            for dark in [false, true] {
                for (name, label, ownsReasoning) in [
                    ("reasoning", RunActivityState.reasoning, true),
                    ("prefill", RunActivityState.text("Reading context…"), false),
                    ("terminal", RunActivityState.runningTool("terminal", target: "swift --version 2>&1"), false),
                ] {
                    let activity = RunActivityPresentation(state: label, startedAt: start,
                        tasks: [.init(title: "Inspect project", status: .done),
                                .init(title: "Update the counter", status: .running),
                                .init(title: "Build and test", status: .pending)], planningEnabled: true)
                    harness.mountSpecimen(VStack(alignment: .leading, spacing: 22) {
                        AgentPinnedRunBar(activity: activity)
                        MessageView(message: StoredMessage(role: "user", content: "Inspect the project, update the counter, then build and test."))
                        RunDurationHeader(startedAt: start)
                        MessageView(message: reasoning, showsAssistantFooter: false,
                            isActiveAgentRun: true, agentRunStatus: .running,
                            liveReasoningActivity: ownsReasoning ? activity : nil, showsLiveReasoningStatus: false)
                    }.padding(24).frame(width: 650)
                        .frame(maxHeight: .infinity, alignment: .top), title: "LLMmini — isolated run activity specimen")
                    try await harness.capture("run-\(name)-\(dark ? "dark" : "light")", width: 700, dark: dark, test: self)
                    let views = try harness.views(in: XCTUnwrap(harness.content))
                    XCTAssertEqual(views.filter { $0 is LiveStatusTextView }.count, 1,
                        "Each phase must own exactly one live activity label: \(name)")
                    let fields = views.compactMap { $0 as? NSTextField }
                    XCTAssertEqual(fields.filter { $0.accessibilityIdentifier() == "run-total-elapsed" }.count, 1)
                    XCTAssertFalse(fields.contains { $0.accessibilityIdentifier() == "agent-live-elapsed" })
                }
                harness.mountSpecimen(VStack(alignment: .leading, spacing: 22) {
                    MessageView(message: StoredMessage(role: "user", content: "Inspect the project, update the counter, then build and test."))
                    RunDurationHeader(startedAt: nil, completedSeconds: 505)
                    MessageView(message: StoredMessage(role: "assistant", content: "Synthetic completed response."))
                }.padding(24).frame(width: 650)
                    .frame(maxHeight: .infinity, alignment: .top), title: "LLMmini — isolated completed duration specimen")
                try await harness.capture("run-completed-\(dark ? "dark" : "light")", width: 700, dark: dark, test: self)
            }
            try await harness.cleanup()
            try harness.finish(failure: nil)
        } catch { try await harness.cleanup(); throw error }
    }

    @MainActor
    func testBuild268Planning() async throws {
        let env = ProcessInfo.processInfo.environment
        guard env["LLMINI_BUILD268_SCREENS"] == "1", let path = env["LLMINI_WORKSPACE_POLISH_OUTPUT"] else {
            throw XCTSkip("Isolated Planning specimens require opt-in")
        }
        let harness = try Harness(output: Self.ownedOutput(path))
        do {
            let thread = ChatThread()
            thread.agentMode = true
            let activity = RunActivityPresentation(state: .editingFiles(nil), startedAt: .now,
                tasks: [.init(title: "Inspect project", status: .done), .init(title: "Update the counter", status: .running),
                        .init(title: "Build and test", status: .pending)], planningEnabled: true)
            for dark in [false, true] {
                harness.mountSpecimen(VStack(alignment: .leading, spacing: 24) {
                    ReasoningMenuContent(thread: thread, isGenerating: false)
                    AgentTaskProgressCard(activity: activity)
                }.padding(24).frame(width: 560)
                    .environment(harness.runtime).environment(harness.store).environment(harness.library), title: "Planning")
                try await harness.capture("planning-\(dark ? "dark" : "light")", width: 700, dark: dark, test: self)
            }
            try await harness.cleanup()
            try harness.finish(failure: nil)
        } catch { try await harness.cleanup(); throw error }
    }

    @MainActor
    func testBuild291NativeAfter() async throws {
        let env = ProcessInfo.processInfo.environment
        guard env["LLMINI_BUILD291_SCREENS"] == "after", let path = env["LLMINI_WORKSPACE_POLISH_OUTPUT"] else {
            throw XCTSkip("Native Build291 specimens require opt-in")
        }
        let harness = try Harness(output: Self.ownedOutput(path))
        do {
            let repository = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            for (source, name) in [("Packages/LocalMLXLM/Package.swift", "Package.swift"), ("LLMini/Services/AgentRuntime.swift", "AgentRuntime.swift")] {
                try Data(contentsOf: repository.appendingPathComponent(source)).write(to: harness.project.appendingPathComponent(name))
            }
            let thread = try harness.makeThread(title: "Project files")
            try harness.store.authorizeProjectRoot(WorkspaceRootValidator.validatedDirectory(harness.project), for: thread,
                projectAccessMode: .askBeforeChanges, workspaceAccessMode: .trustReads)
            let context = try XCTUnwrap(thread.modelContext)
            let message = StoredMessage(role: "user", content: "Read the project files.")
            context.insert(message); message.thread = thread
            try context.save()
            for name in ["Package.swift", "AgentRuntime.swift"] {
                for dark in [true, false] {
                    harness.mount(selected: [thread], inspector: true, sidebar: false,
                        fileRequest: .init(path: name, line: nil, rootPath: harness.project.path, threadKey: thread.id.uuidString.lowercased()))
                    try await harness.capture("item7-after-\(name)-\(dark ? "dark" : "light")", width: 1280, dark: dark, test: self)
                }
            }
            // Real native scroll views remain allocated when another tab is selected.
            let tabs = WorkspaceDocumentTabs()
            for name in ["AgentRuntime.swift", "Package.swift"] {
                tabs.open(.init(path: name, line: nil, rootPath: harness.project.path, threadKey: "tabs"))
            }
            for _ in 0..<100 where tabs.tabs.contains(where: { $0.document == nil }) { try await Task.sleep(for: .milliseconds(10)) }
            let first = try XCTUnwrap(tabs.tabs.first)
            tabs.selectedID = first.id
            harness.mountSpecimen(WorkspaceDocumentPane(model: tabs, onClose: {}), title: "Files")
            try await Task.sleep(for: .milliseconds(300))
            let views = try harness.views(in: XCTUnwrap(harness.content))
            let reader = try XCTUnwrap(views.compactMap { $0 as? WorkspaceFileScrollView }.first {
                ($0.documentView as? NSTextView)?.string == first.document?.text
            })
            reader.contentView.scroll(to: NSPoint(x: 0, y: 500)); reader.reflectScrolledClipView(reader.contentView)
            let offset = reader.contentView.bounds.origin
            tabs.selectedID = tabs.tabs.last?.id
            try await Task.sleep(for: .milliseconds(100))
            tabs.selectedID = first.id
            try await Task.sleep(for: .milliseconds(100))
            XCTAssertEqual(reader.contentView.bounds.origin, offset)
            reader.apply(try XCTUnwrap(first.document), revision: UUID(), line: 100, colorScheme: .dark,
                preservesScrollOnRevision: true)
            reader.layoutSubtreeIfNeeded()
            XCTAssertGreaterThan(reader.contentView.bounds.minY, offset.y)

            var state = AgentRuntime.AgentState(task: "Build the calculator")
            state.planningEnabledStorage = true
            state.tasks = [.init(title: "Inspect project", status: .done), .init(title: "Write tests", status: .running), .init(title: "Build and verify")]
            state.mutationReceipts = (1...3).map { .init(callID: UUID(), relativePath: "New\($0).swift", previousContents: nil, resultingContents: Data("new".utf8)) }
                + (1...2).map { .init(callID: UUID(), relativePath: "Edited\($0).swift", previousContents: Data("old".utf8), resultingContents: Data("new".utf8)) }
            let counts = RunActivityPresentation.fileCounts(state.mutationReceipts)
            let activity = RunActivityPresentation(state: .runningTool("write_file", target: "CalculatorTests.swift"), startedAt: .now,
                tasks: state.tasks, planningEnabled: true, filesCreated: counts.created, filesEdited: counts.edited)
            harness.mountSpecimen(AgentTaskProgressCard(activity: activity).padding(24).frame(width: 600), title: "Plan")
            try await harness.capture("item3-now-dark", width: 700, dark: true, test: self)

            let archived = try harness.makeThread(title: "Calculator implementation")
            let empty = try harness.makeThread(title: "Notes")
            try harness.store.archive([archived, empty])
            let archiveActions = ArchivedChatsActions(store: harness.store, restore: { try? harness.store.restore($0) },
                delete: { String(describing: try harness.store.delete($0)) })
            harness.mountSpecimen(SettingsView(initialSection: .memory).environment(harness.library).environment(harness.runtime)
                .environment(harness.skills).environment(harness.personas).environment(\.archivedChats, archiveActions)
                .environment(\.eraseAllChats, EraseAllChatsAction(perform: { include in
                    _ = try await harness.store.eraseAllChats(includingManualMemoryFacts: include); return "Erased"
                })), title: "Memory")
            try await Task.sleep(for: .milliseconds(300))
            for scroll in try harness.views(in: XCTUnwrap(harness.content)).compactMap({ $0 as? NSScrollView }) where scroll.contentSize.width > 300 {
                if let doc = scroll.documentView { scroll.contentView.scroll(to: NSPoint(x: 0, y: max(0, doc.bounds.height - scroll.contentSize.height))); scroll.reflectScrolledClipView(scroll.contentView) }
            }
            try await harness.capture("item5-memory-chats-dark", width: 1000, dark: true, test: self)
            for name in ["chrome-news", "modern-swift-swiftui-2026"] {
                try harness.skills.install(document: "---\nname: \(name)\ndescription: Reusable project instructions.\n---\nRead the selected project before acting.\n")
            }
            harness.mountSpecimen(SettingsView(initialSection: .skills).environment(harness.library).environment(harness.runtime)
                .environment(harness.skills).environment(harness.personas), title: "Skills")
            try await harness.capture("item6-library-dark", width: 1000, dark: true, test: self)

            let busyThread = try harness.makeThread(title: "Calculator progress")
            let busy = try await ModelFreeActiveConversationFixture.start(thread: busyThread,
                prompt: "Inspect the calculator project.", inMemoryStore: harness.store)
            harness.active = busy
            let busyContext = try XCTUnwrap(busyThread.modelContext)
            let base = Date.now
            for (role, text, delta) in [("user", "What stage are you at?", 0.01),
                ("assistant", "I am checking the test suite. The remaining work is to run the tests and verify the app.", 0.02)] {
                let row = StoredMessage(role: role, content: text, timestamp: base.addingTimeInterval(delta))
                busyContext.insert(row); row.thread = busyThread
            }
            let pending = QueuedTurn(prompt: "Also check keyboard shortcuts.", disposition: .steerCurrentRun, thread: busyThread)
            pending.steeringRunID = busyThread.runRecords.first?.id
            busyContext.insert(pending); try busyContext.save()
            harness.mount(selected: [busyThread], active: busy, sidebar: false)
            try await harness.capture("item10-answer-and-pending-dark", width: 1000, dark: true, test: self)
            harness.mountSpecimen(VStack(alignment: .leading, spacing: 20) {
                ComposerModeControl(thread: busyThread, isGenerating: true)
                TaskAccessMenu(thread: busyThread, isGenerating: true, onChooseProject: { XCTFail("A busy composer must not open the project chooser") })
                ProjectPermissionChoices(selection: .askBeforeChanges, select: { mode in
                    try? ChatModeSettingsPersistence.setProjectAccess(mode, for: busyThread, store: harness.store,
                        coordinator: busy.runtime.computerApps, duringRun: true, invalidateSession: {})
                })
            }.padding(24).frame(width: 500).environment(busy.runtime).environment(busy.library).environment(harness.store), title: "Access")
            try await harness.capture("item8-live-access-dark", width: 700, dark: true, test: self)
            try await harness.cleanup()
            try harness.finish(failure: nil)
        } catch { try await harness.cleanup(); throw error }
    }

    @MainActor
    func testBuild291ViewerBefore() async throws {
        let env = ProcessInfo.processInfo.environment
        guard env["LLMINI_BUILD291_SCREENS"] == "before", let path = env["LLMINI_WORKSPACE_POLISH_OUTPUT"] else {
            throw XCTSkip("Native viewer specimens require opt-in")
        }
        let harness = try Harness(output: Self.ownedOutput(path))
        do {
            let repository = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            for (source, name) in [("Packages/LocalMLXLM/Package.swift", "Package.swift"),
                                   ("LLMini/Services/AgentRuntime.swift", "AgentRuntime.swift")] {
                try Data(contentsOf: repository.appendingPathComponent(source)).write(to: harness.project.appendingPathComponent(name))
                for dark in [true, false] {
                    harness.mountSpecimen(HSplitView {
                        Text("Read the project files.").frame(minWidth: 500, maxWidth: .infinity, maxHeight: .infinity)
                        WorkspaceInspector(rootURL: harness.project, threadKey: "specimen",
                            openRequest: .init(path: name, line: nil, rootPath: harness.project.path, threadKey: "specimen"))
                            .frame(width: 480)
                    }, title: "Project")
                    try await harness.capture("item7-before-\(name)-\(dark ? "dark" : "light")", width: 1280, dark: dark, test: self)
                }
            }
            try await harness.cleanup()
            try harness.finish(failure: nil)
        } catch { try await harness.cleanup(); throw error }
    }

    @MainActor
    func testBuild267WorkspacePanels() async throws {
        let env = ProcessInfo.processInfo.environment
        guard env["LLMINI_BUILD267_SCREENS"] == "1", let path = env["LLMINI_WORKSPACE_POLISH_OUTPUT"] else {
            throw XCTSkip("Isolated workspace specimens require opt-in")
        }
        let harness = try Harness(output: Self.ownedOutput(path))
        do {
            let file = harness.project.appendingPathComponent("App.swift")
            try Data(("import SwiftUI\n\nstruct Counter: View {\n    @State private var count = 0\n    var body: some View {\n        Button(\"Count: \\(count)\") { count += 1 }\n    }\n}\n").utf8).write(to: file)
            let policy = WorkspacePathPolicy(rootURL: harness.project)
            let document = try await Task.detached { try WorkspaceFileDocument.read(path: "App.swift", policy: policy) }.value
            for dark in [false, true] {
                harness.mountSpecimen(WorkspaceInspector(rootURL: harness.project, threadKey: "specimen", initialSection: .git), title: "Git")
                try await harness.capture("item3-no-repository-\(dark ? "dark" : "light")", width: 700, dark: dark, test: self)
                harness.mountSpecimen(WorkspaceInspector(rootURL: harness.project, threadKey: "specimen",
                    openRequest: .init(path: "App.swift", line: nil, rootPath: harness.project.path, threadKey: "specimen")), title: "Files")
                try await harness.capture("item3-files-\(dark ? "dark" : "light")", width: 700, dark: dark, test: self)
                harness.mountSpecimen(WorkspaceLargePreview(document: document, dismiss: {}), title: "File preview")
                try await harness.capture("item3-large-\(dark ? "dark" : "light")", width: 700, dark: dark, test: self)
                let diff = WorkspaceFileDocument.diff(path: "App.swift", text: "@@ -1,2 +1,2 @@\n-import Foundation\n+import SwiftUI\n struct Counter: View {\n")
                harness.mountSpecimen(WorkspaceLargePreview(document: diff, dismiss: {}), title: "Git diff")
                try await harness.capture("item3-diff-\(dark ? "dark" : "light")", width: 700, dark: dark, test: self)
            }
            let child = harness.project.appendingPathComponent("App")
            try FileManager.default.createDirectory(at: child, withIntermediateDirectories: true)
            let runner = try XCTUnwrap(TerminalRunner.bundledIfAvailable())
            let git = try XCTUnwrap(TrustedDeveloperTool.git.resolve())
            // Fixture-only repository creation, no owner configuration or model.
            let initialized = try await runner.run(rootURL: child, workingDirectory: nil,
                command: "GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 '" + git + "' -c init.templateDir= init -b main",
                useUserShell: false)
            XCTAssertTrue(initialized.succeeded, initialized.transcript)
            try Data("import SwiftUI\n".utf8).write(to: child.appendingPathComponent("Counter.swift"))
            for dark in [false, true] {
                harness.mountSpecimen(WorkspaceInspector(rootURL: harness.project, threadKey: "specimen", initialSection: .git), title: "Git")
                try await harness.capture("item3-child-repository-\(dark ? "dark" : "light")", width: 700, dark: dark, test: self)
            }
            try await harness.cleanup()
            try harness.finish(failure: nil)
        } catch { try await harness.cleanup(); throw error }
    }

    @MainActor
    func testBuild267PermissionControls() async throws {
        let env = ProcessInfo.processInfo.environment
        guard env["LLMINI_BUILD267_SCREENS"] == "1", let path = env["LLMINI_WORKSPACE_POLISH_OUTPUT"] else {
            throw XCTSkip("Isolated permission specimens require opt-in")
        }
        let harness = try Harness(output: Self.ownedOutput(path))
        do {
            for dark in [false, true] {
                harness.mountSpecimen(
                    VStack(alignment: .leading, spacing: 16) {
                        Text("Project permissions").font(LLMiniType.bodyStrong)
                        ProjectPermissionChoices(selection: .allowCommands, select: { _ in })
                    }.padding(16).frame(width: 360), title: "Project permissions")
                try await harness.capture("item2-\(dark ? "dark" : "light")", width: 700, dark: dark, test: self)
            }
            try await harness.cleanup()
            try harness.finish(failure: nil)
        } catch { try await harness.cleanup(); throw error }
    }

    @MainActor
    func testBuild267ModelControls() async throws {
        let env = ProcessInfo.processInfo.environment
        guard env["LLMINI_BUILD267_SCREENS"] == "1",
              env["LLMINI_TEST_HOST"] == "1", let path = env["LLMINI_WORKSPACE_POLISH_OUTPUT"] else {
            throw XCTSkip("Isolated model control specimens require opt-in")
        }
        let harness = try Harness(output: Self.ownedOutput(path))
        do {
            await harness.library.scan()
            let model = try XCTUnwrap(harness.library.models.first)
            harness.library.selectedModelID = model.id
            for dark in [false, true] {
                harness.mountSpecimen(
                    VStack(spacing: 24) {
                        ModelPickerPanel(thread: ChatThread(), isGenerating: false, selectedModel: model,
                                         onOpenKnowledge: {}, onOpenLibrary: {})
                        ModelContextSlider(model: model, context: .constant(8192))
                            .padding(14).frame(width: 300)
                    }.padding(24).environment(harness.library).environment(harness.runtime),
                    title: "Model controls")
                try await harness.capture("item1-\(dark ? "dark" : "light")", width: 700, dark: dark, test: self)
            }
            XCTAssertNil(harness.runtime.engine.loadedModel, "Selecting or adjusting context must not load weights")
            try await harness.cleanup()
            try harness.finish(failure: nil)
        } catch {
            try await harness.cleanup()
            throw error
        }
    }

    @MainActor
    func testNativeWorkspaceAndComposerMatrix() async throws {
        let environment = ProcessInfo.processInfo.environment
        guard environment["LLMINI_WORKSPACE_POLISH_UI"] == "1" else {
            throw XCTSkip("Explicit isolated native workspace polish opt-in required")
        }
        guard environment["LLMINI_TEST_HOST"] == "1",
              environment["LLMINI_MATRIX_EXCLUSIVE_HOST"] == "1",
              let path = environment["LLMINI_WORKSPACE_POLISH_OUTPUT"] else {
            throw Failure("exclusive isolated host and owned output required")
        }
        executionTimeAllowance = 180
        let output = try Self.ownedOutput(path)
        let harness = try Harness(output: output)
        var failure: Error?
        do { try await harness.run(test: self) }
        catch { failure = error }
        do { try await harness.cleanup() }
        catch { failure = failure ?? error }
        try harness.finish(failure: failure)
        if let failure { throw failure }
    }

    @MainActor
    func testNativeConversationGeometryMatrix() async throws {
        let environment = ProcessInfo.processInfo.environment
        guard environment["LLMINI_WORKSPACE_POLISH_UI"] == "1" else {
            throw XCTSkip("Explicit isolated native workspace polish opt-in required")
        }
        guard environment["LLMINI_TEST_HOST"] == "1",
              environment["LLMINI_MATRIX_EXCLUSIVE_HOST"] == "1",
              let path = environment["LLMINI_WORKSPACE_POLISH_OUTPUT"] else {
            throw Failure("exclusive isolated host and owned output required")
        }
        executionTimeAllowance = 180
        let harness = try Harness(output: Self.ownedOutput(path))
        var failure: Error?
        do { try await harness.runGeometry(test: self) } catch { failure = error }
        do { try await harness.cleanup() } catch { failure = failure ?? error }
        try harness.finish(failure: failure)
        if let failure { throw failure }
    }

    @MainActor
    func testNativeDesignSystemMatrix() async throws {
        let environment = ProcessInfo.processInfo.environment
        guard environment["LLMINI_WORKSPACE_POLISH_UI"] == "1" else {
            throw XCTSkip("Explicit isolated native design opt-in required")
        }
        guard environment["LLMINI_TEST_HOST"] == "1",
              environment["LLMINI_MATRIX_EXCLUSIVE_HOST"] == "1",
              let path = environment["LLMINI_WORKSPACE_POLISH_OUTPUT"] else {
            throw Failure("exclusive isolated host and owned output required")
        }
        executionTimeAllowance = 240
        let harness = try Harness(output: Self.ownedOutput(path))
        var failure: Error?
        do { try await harness.runDesignSystem(test: self) } catch { failure = error }
        do { try await harness.cleanup() } catch { failure = failure ?? error }
        try harness.finish(failure: failure)
        if let failure { throw failure }
    }

    /// Owner-visible Agent transcript and composer specimens for the /// redesign. Model-free, RAM-only, opt-in like the other native matrices.
    @MainActor
    func testNativeTranscriptRedesignSpecimens() async throws {
        let environment = ProcessInfo.processInfo.environment
        guard environment["LLMINI_WORKSPACE_POLISH_UI"] == "1" else {
            throw XCTSkip("Explicit isolated native design opt-in required")
        }
        guard environment["LLMINI_TEST_HOST"] == "1",
              environment["LLMINI_MATRIX_EXCLUSIVE_HOST"] == "1",
              let path = environment["LLMINI_WORKSPACE_POLISH_OUTPUT"] else {
            throw Failure("exclusive isolated host and owned output required")
        }
        executionTimeAllowance = 180
        let harness = try Harness(output: Self.ownedOutput(path))
        var failure: Error?
        do { try await harness.runTranscriptRedesign(test: self) } catch { failure = error }
        do { try await harness.cleanup() } catch { failure = failure ?? error }
        try harness.finish(failure: failure)
        if let failure { throw failure }
    }

    /// The external operator uses real scrolling and the production button.
    /// Close proves bounded lifecycle only; screenshot/AX acceptance is recorded
    /// separately. No private follow state or fake click success is injected.
    @MainActor
    func testNativeCenteredScrollControlLifecycle() async throws {
        let environment = ProcessInfo.processInfo.environment
        guard environment["LLMINI_WORKSPACE_POLISH_UI"] == "1" else {
            throw XCTSkip("Explicit isolated native workspace polish opt-in required")
        }
        guard environment["LLMINI_TEST_HOST"] == "1",
              environment["LLMINI_MATRIX_EXCLUSIVE_HOST"] == "1",
              let path = environment["LLMINI_WORKSPACE_POLISH_OUTPUT"] else {
            throw Failure("exclusive isolated host and owned output required")
        }
        executionTimeAllowance = 150
        let output = try Self.ownedOutput(path)
        let harness = try Harness(output: output)
        var failure: Error?
        do { try await harness.runScrollControl(test: self) }
        catch { failure = error }
        do { try await harness.cleanup() }
        catch { failure = failure ?? error }
        try harness.finish(failure: failure)
        if let failure { throw failure }
    }

    private struct Failure: Error, CustomStringConvertible {
        let description: String
        init(_ description: String) { self.description = description }
    }

    private struct Catalog: ModelCatalogScanning {
        let models: [DiscoveredModel]
        init(model: DiscoveredModel) { models = [model] }
        init(models: [DiscoveredModel]) { self.models = models }
        func scan(roots: [URL]) async throws -> ModelCatalogSnapshot {
            guard roots.isEmpty else { throw Failure("model filesystem scan forbidden") }
            return .init(models: models)
        }
    }

    @MainActor @Observable
    final class Appearance { var dark = true }

    @MainActor
    private struct Root: View {
        let store: ChatStore, runtime: RuntimeCoordinator, library: ModelLibrary
        let controller: ChatController, skills: AppSkillLibrary, personas: AppPersonaLibrary
        let selected: Set<ChatThread>
        let appearance: Appearance
        let inspector: Bool
        var sidebar = true
        var fileRequest: WorkspaceFileOpenRequest? = nil
        var body: some View {
            ContentView(chatController: controller, applicationDelegate: ApplicationDelegate(),
                fixtureSelectedThreads: selected, fixtureSidebarVisible: sidebar, fixtureInspectorVisible: inspector, fixtureFileRequest: fileRequest)
                .environment(store).environment(runtime).environment(library)
                .environment(skills).environment(personas)
                .environment(\.colorScheme, appearance.dark ? .dark : .light)
                .environment(\.inspectsConversationGeometry, true)
                .frame(minWidth: AppWindowLayoutPolicy.minimumWidth,
                       minHeight: AppWindowLayoutPolicy.minimumHeight)
        }
    }

    /// A finite RAM-rendered test canvas can extend beyond the screen's work
    /// area so exact specimen dimensions remain testable on this Mac. The host
    /// still uses a real NSWindow and native hierarchy; this is not physical
    /// fullscreen or screen-fit acceptance.
    @MainActor
    private final class SpecimenWindow: NSWindow {
        override func constrainFrameRect(_ frameRect: NSRect, to screen: NSScreen?) -> NSRect {
            frameRect
        }
    }

    @MainActor
    private final class Harness {
        let output: URL, fixture: URL, project: URL, document: URL
        let store: ChatStore, runtime: RuntimeCoordinator, library: ModelLibrary
        let controller: ChatController, skills: AppSkillLibrary, personas: AppPersonaLibrary
        let appearance = Appearance(), started = Date()
        var window: NSWindow?, content: NSView?, active: ModelFreeActiveConversationFixture?
        var results: [[String: Any]] = []
        var joined = false

        init(output: URL) throws {
            self.output = output
            let repository = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().resolvingSymlinksInPath()
            fixture = repository.appendingPathComponent(".local/fixtures/design193-\(UUID().uuidString.lowercased())", isDirectory: true)
            project = fixture.appendingPathComponent("Design sample", isDirectory: true)
            document = project.appendingPathComponent("Review notes.txt")
            try FileManager.default.createDirectory(at: project, withIntermediateDirectories: true)
            try Data("Synthetic attachment for native layout verification.\n".utf8)
                .write(to: document, options: .withoutOverwriting)
            // All three contexts are RAM-only. Explicit locations also prevent
            // the constructor from resolving the production database path.
            let fixtureURL = fixture
            store = try ChatStore(localStoreURL: fixtureURL.appendingPathComponent("unused.store"), opening: .init(
                defaultStoreURL: { _ in throw Failure("production store resolution forbidden") },
                makeContainer: { _ in try TemporaryChatStore.makeContainer() }))
            let model = DiscoveredModel(name: "Synthetic local model", inspection: .init(
                canonicalURL: fixture.appendingPathComponent("nonexistent-model"),
                format: .mlxSafetensors, architecture: "qwen3_5", kind: .llm,
                capabilities: .init(toolCalling: .declared, thinkingControl: .declared),
                weightLayout: .single("model.safetensors"), sizeBytes: 1,
                incompatibilities: [], preOpensThinking: false, directEntryCount: 1, isModelPackage: true))
            let engine = LLMEngine(packageProbe: { _ in throw Failure("model package I/O forbidden") },
                modelLoader: { _ in throw Failure("model loading forbidden") })
            runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor(), memoryStore: PersistentMemoryStore())
            runtime.chatAccess = store.persistence
            controller = ChatController(persistence: store.persistence)
            library = ModelLibrary(rootPaths: [], persistRootPaths: false, scanner: Catalog(model: model))
            skills = AppSkillLibrary(rootURL: fixture.appendingPathComponent("skills"))
            personas = AppPersonaLibrary(storageRootURL: fixture.appendingPathComponent("personas"), mutationAllowed: { false })
        }

        func presentWindow(_ window: NSWindow) {
            if ProcessInfo.processInfo.environment["LLMINI_NATIVE_OFFSCREEN"] == "1" {
                let edge = NSScreen.screens.map { $0.frame.maxX }.max() ?? 2000
                window.setFrameOrigin(.init(x: edge + 100, y: 100))
                window.orderFrontRegardless()
            } else { window.makeKeyAndOrderFront(nil) }
        }

        func mount(selected: Set<ChatThread>, active: ModelFreeActiveConversationFixture? = nil, inspector: Bool = false, sidebar: Bool = true, fileRequest: WorkspaceFileOpenRequest? = nil) {
            closeWindow()
            let root = Root(store: store, runtime: active?.runtime ?? runtime,
                library: active?.library ?? library, controller: active?.controller ?? controller,
                skills: skills, personas: personas, selected: selected, appearance: appearance, inspector: inspector, sidebar: sidebar, fileRequest: fileRequest)
            let host = NSHostingView(rootView: root)
            let window = SpecimenWindow(contentRect: .init(x: 30, y: 30, width: 1280, height: 800),
                styleMask: [.titled, .closable, .resizable, .fullSizeContentView], backing: .buffered, defer: false)
            window.isReleasedWhenClosed = false
            window.title = "LLMmini — isolated workspace design verification"
            window.titleVisibility = .hidden; window.titlebarAppearsTransparent = true
            window.appearance = NSAppearance(named: appearance.dark ? .darkAqua : .aqua)
            window.contentView = host; self.window = window; content = host
            presentWindow(window)
        }

        func mountSpecimen<Content: View>(_ specimen: Content, title: String) {
            closeWindow()
            let host = NSHostingView(rootView: specimen
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .background(LLMiniUI.canvas))
            let window = SpecimenWindow(contentRect: .init(x: 30, y: 30, width: 1280, height: 800),
                styleMask: [.titled, .closable, .resizable, .fullSizeContentView], backing: .buffered, defer: false)
            window.isReleasedWhenClosed = false
            window.title = title
            window.titleVisibility = .hidden; window.titlebarAppearsTransparent = true
            window.contentView = host; self.window = window; content = host
            presentWindow(window)
        }

        func runDesignSystem(test: XCTestCase) async throws {
            await library.scan()
            let dark = ProcessInfo.processInfo.environment["LLMINI_DESIGN_MATRIX_THEME"] == "dark"
            let locale = dark ? "ru" : "en"
            let theme = dark ? "dark" : "light"
            let thread = try makeThread(title: "Design system empty chat")
            for (width, height) in [(700, 632), (1280, 800), (1920, 1080)] {
                mount(selected: [thread], sidebar: width >= 1040)
                try await capture("design-empty-\(width)-\(locale)-\(theme)", width: CGFloat(width),
                    dark: dark, test: test, height: CGFloat(height))
            }
            try store.authorizeProjectRoot(WorkspaceRootValidator.validatedDirectory(project), for: thread,
                projectAccessMode: .askBeforeChanges, workspaceAccessMode: .trustReads)
            thread.agentMode = true
            for (width, height) in [(700, 632), (1280, 800), (1920, 1080)] {
                mount(selected: [thread], sidebar: width >= 1040)
                try await capture("design-agent-\(width)-\(locale)-\(theme)", width: CGFloat(width),
                    dark: dark, test: test, height: CGFloat(height))
            }
            let context = try XCTUnwrap(thread.modelContext)
            let base = Date(timeIntervalSince1970: 1_700_000_000)
            let user = StoredMessage(role: "user", content: "Read the file and report the result.", timestamp: base)
            let read = StoredMessage(role: "tool", content: "VALUE=new\n", timestamp: base.addingTimeInterval(1))
            read.toolName = "read_file"; read.toolSummary = "Configuration/Settings.swift · lines 1–12"
            let declined = StoredMessage(role: "tool", content: "Permission denied. No file changed.", timestamp: base.addingTimeInterval(2))
            declined.toolName = "edit_file"; declined.toolSummary = "Configuration/Protected.swift"
            declined.toolOutcomeKindStorage = AgentRuntime.ToolOutcomeKind.declined.rawValue
            let answer = StoredMessage(role: "assistant", content: "The file contains VALUE=new. The protected file was left unchanged.", timestamp: base.addingTimeInterval(3))
            for message in [user, read, declined, answer] { context.insert(message); thread.messages.append(message) }
            try context.save()
            mount(selected: [thread])
            try await capture("design-tools-1280-\(locale)-\(theme)", width: 1280, dark: dark, test: test)
            closeWindow()
            let unfinished = try makeThread(title: "Incomplete application specimen")
            try store.authorizeProjectRoot(WorkspaceRootValidator.validatedDirectory(project), for: unfinished,
                projectAccessMode: .askBeforeChanges, workspaceAccessMode: .trustReads)
            unfinished.agentMode = true
            var state = AgentRuntime.AgentState(task: "Create Calculator.swift and App.swift.")
            let root = try AgentRuntime.WorkspaceRootBinding.capture(path: project.path)
            state.workspaceRootBindingStorage = root
            state.workspaceRootPathStorage = root.path
            let manifest = try AgentRuntime.ToolCapabilityManifest(
                registeredDefinitions: [.init(name: "write_file", description: "Fixture file write", permission: .workspaceMutation)],
                modelVisibleSchemaJSON: "[]", modelVisibleToolNames: ["write_file"],
                permissionProfile: state.permissionProfile,
                modelRuntime: .init(format: .mlx, packageFormat: .mlxSafetensors, modelKind: .llm,
                    toolCalling: .declared, modelIdentifier: "synthetic-model"),
                workspaceRoot: root, computerTarget: nil, mcpServers: [],
                projectMemoryEnabled: false, automaticLongTaskContinuationEnabled: false)
            state.toolCapabilityManifestStorage = manifest
            state.toolCapabilityManifestSHA256Storage = try manifest.canonicalSHA256()
            state.toolCapabilityManifestPreparationStorage = .frozen
            AgentRuntime.AgentCompletionGate.finish(answer: "The work remains unfinished.", state: &state)
            let record = AgentRunRecord(kind: "agent", goal: state.task, status: .incomplete, thread: unfinished)
            record.id = state.id
            record.runtimeState = state
            context.insert(record); unfinished.runRecords.append(record)
            try context.save()
            XCTAssertEqual(controller.resumableRun(for: unfinished)?.id, record.id)
            for width in [700, 1280] {
                mount(selected: [unfinished], sidebar: width >= 1040)
                try await capture("design-incomplete-resumable-\(width)-\(locale)-\(theme)",
                    width: CGFloat(width), dark: dark, test: test)
            }
            state.taskContract = try AgentTaskContract(hardLifetimeActionLimit: 1)
            state.currentStep = 1; state.dispatchedActionCount = 1
            record.runtimeState = state
            try context.save()
            XCTAssertNil(controller.resumableRun(for: unfinished))
            mount(selected: [unfinished], sidebar: false)
            try await capture("design-incomplete-budget-exhausted-700-\(locale)-\(theme)",
                width: 700, dark: dark, test: test)
            closeWindow()
            let busyThread = try makeThread(title: "Running composer specimen")
            let busy = try await ModelFreeActiveConversationFixture.start(thread: busyThread,
                prompt: "Synthetic running state; no model inference.", inMemoryStore: store)
            active = busy
            for (width, height) in [(700, 632), (1280, 800), (1920, 1080)] {
                mount(selected: [busyThread], active: busy, sidebar: width >= 1040)
                try await capture("design-running-\(width)-\(locale)-\(theme)", width: CGFloat(width),
                    dark: dark, test: test, height: CGFloat(height))
            }
            closeWindow(); try await busy.stopAndCleanup(); active = nil
            let activity = RunActivityPresentation(state: .text(String(localized: "Waiting for approval")),
                startedAt: Date().addingTimeInterval(-95), lastToolActivityAt: Date().addingTimeInterval(-95),
                step: 5, maximumSteps: 64)
            mountSpecimen(
                VStack {
                    AgentTaskProgressCard(activity: activity, tokensPerSecond: 3.4,
                        goal: "Review a proposed file change", expectsToolCalls: true,
                        onPause: {}, onStop: {}, onHandoff: {})
                        .frame(maxWidth: 1040)
                }
                .padding(24)
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .background(LLMiniUI.canvas),
                title: "LLMmini — isolated approval activity specimen")
            try await capture("design-activity-1280-\(locale)-\(theme)", width: 1280, dark: dark, test: test)

            let modelNames = [
                ("Agent.Xortron-very-long-model-name-for-layout", Int64(2_000_000_000)),
                ("gemma-4-12B-agentic-long-model-name", Int64(9_000_000_000)),
                ("K2-Horizon-MoVA-36B-A4B-MLX-4bit", Int64(ProcessInfo.processInfo.physicalMemory * 2))
            ]
            let models = modelNames.map { name, bytes in
                DiscoveredModel(name: name, inspection: .init(
                    canonicalURL: fixture.appendingPathComponent("External SSD").appendingPathComponent(name),
                    format: .mlxSafetensors, architecture: "qwen3_5", kind: .llm,
                    capabilities: .init(toolCalling: .declared, thinkingControl: .declared),
                    weightLayout: .single("model.safetensors"), sizeBytes: bytes,
                    incompatibilities: [], preOpensThinking: false, directEntryCount: 1, isModelPackage: true))
            }
            let modelLibrary = ModelLibrary(rootPaths: [], persistRootPaths: false, scanner: Catalog(models: models))
            await modelLibrary.scan()
            mountSpecimen(
                ModelLibrarySheet()
                    .environment(runtime).environment(modelLibrary)
                    .environment(skills).environment(personas),
                title: "LLMmini — isolated model library specimen")
            for (width, height) in [(700, 632), (1280, 800), (1920, 1080)] {
                try await capture("design-models-\(width)-\(locale)-\(theme)", width: CGFloat(width),
                    dark: dark, test: test, height: CGFloat(height))
            }
            closeWindow()

            for section in SettingsView.Section.allCases {
                mountSpecimen(
                    SettingsView(initialSection: section)
                        .environment(runtime).environment(library)
                        .environment(skills).environment(personas),
                    title: "LLMmini — isolated settings \(section.rawValue)")
                for (width, height) in [(700, 632), (1280, 800), (1920, 1080)] {
                    try await capture("design-settings-\(section.rawValue)-\(width)-\(locale)-\(theme)",
                        width: CGFloat(width), dark: dark, test: test, height: CGFloat(height))
                }
            }
            closeWindow()
        }

        func runTranscriptRedesign(test: XCTestCase) async throws {
            await library.scan()
            let dark = ProcessInfo.processInfo.environment["LLMINI_DESIGN_MATRIX_THEME"] == "dark"
            let locale = dark ? "ru" : "en"
            let theme = dark ? "dark" : "light"
            let thread = try makeThread(title: "PocketTasks")
            try store.authorizeProjectRoot(WorkspaceRootValidator.validatedDirectory(project), for: thread,
                projectAccessMode: .askBeforeChanges, workspaceAccessMode: .trustReads)
            thread.agentMode = true
            let context = try XCTUnwrap(thread.modelContext)
            let base = Date(timeIntervalSince1970: 1_700_000_000)
            var offset = 0.0
            func add(_ message: StoredMessage) {
                offset += 1
                message.timestamp = base.addingTimeInterval(offset)
                context.insert(message); thread.messages.append(message)
            }
            add(StoredMessage(role: "user", content: dark ? "Посмотри, что в этом проекте, и почини сборку." : "Look at what is in this project and fix the build.", timestamp: base))
            add(StoredMessage(role: "assistant", content: "<think>I should list the project first, then read the README and the manifest.</think>", timestamp: base))
            let list = StoredMessage(role: "tool", content: """
            Package.swift
            README.md
            Sources/
            Sources/PocketTasks/
            Sources/PocketTasks/App.swift
            Sources/PocketTasks/DataStorage.swift
            Tests/
            Tests/PocketTasksTests/
            Tests/PocketTasksTests/DataStorageTests.swift
            Tests/PocketTasksTests/TaskManagerTests.swift
            scripts/
            scripts/build-app.sh
            Not listed (build output): .build/; Swift package products are real files under .build/arm64-apple-macosx/<debug|release>/
            """, timestamp: base)
            list.toolName = "list_files"; list.toolSummary = "project"
            add(list)
            let readme = StoredMessage(role: "tool", content: "[README.md · lines 1-14]\n" + AgentToolbox.numberedPage("""
            # PocketTasks

            A native macOS desktop application built with Swift and SwiftUI for managing tasks.

            ## Features

            - Create new tasks with a text field and Add button
            - Toggle task completion status
            - Delete tasks
            - Show completed tasks separately
            - Persist tasks in the user's Application Support directory
            - Validate input (title cannot be empty)
            - Handle corrupted data gracefully

            """, startingAt: 1) + "\n[End of file]", timestamp: base)
            readme.toolName = "read_file"; readme.toolSummary = "README.md · lines 1–100"
            add(readme)
            let edit = StoredMessage(role: "tool", content: "OK: file Sources/PocketTasks/App.swift updated", timestamp: base)
            edit.toolName = "edit_file"; edit.toolSummary = "Sources/PocketTasks/App.swift"
            edit.toolRelativePath = "Sources/PocketTasks/App.swift"
            edit.toolDiffText = """
            --- a/Sources/PocketTasks/App.swift
            +++ b/Sources/PocketTasks/App.swift
            @@ -12,7 +12,7 @@
                 var body: some Scene {
                     WindowGroup {
            -            ContentView(manager: TaskManager())
            +            ContentView(manager: TaskManager(storage: DataStorage()))
                     }
                 }
             }
            """
            add(edit)
            let build = StoredMessage(role: "tool", content: "Error: swift build exited with status 1\nSources/PocketTasks/App.swift:14:44: error: missing argument label 'storage:' in call", timestamp: base)
            build.toolName = "run_project_command"; build.toolSummary = "swift build"
            build.toolOutcomeKindStorage = AgentRuntime.ToolOutcomeKind.failed.rawValue
            add(build)
            let done = StoredMessage(role: "tool", content: "The Agent completed the task without a pending recovery.", timestamp: base)
            done.toolName = "agent_completed"; done.toolSummary = "1 files changed"
            add(done)
            add(StoredMessage(role: "assistant", content: """
            ## PocketTasks

            A small SwiftUI task manager with a Swift package manifest, two source files and two test files.

            - `App.swift` creates the window and the task manager.
            - `DataStorage.swift` saves tasks as JSON in Application Support.

            ```swift
            ContentView(manager: TaskManager(storage: DataStorage()))
            ```

            The build still fails: `TaskManager` has no `storage:` initializer yet.
            """, timestamp: base))
            try context.save()
            mount(selected: [thread])
            try await capture("tx-collapsed-1280-\(locale)-\(theme)", width: 1280, dark: dark, test: test)
            try XCTUnwrap(window).setContentSize(.init(width: 1280, height: 1000))
            try await Task.sleep(for: .milliseconds(500))
            // a finished turn folds its steps; open it first.
            try await clickGeometrySurface("work-trace-fold", index: 0)
            try await Task.sleep(for: .milliseconds(500))
            try await clickGeometrySurface("tool-header", index: 1)
            try await clickGeometrySurface("tool-header", index: 2)
            try await clickGeometrySurface("tool-header", index: 3)
            try await Task.sleep(for: .seconds(1))
            try transcriptScrollView().contentView.scroll(to: .zero)
            try await capture("tx-expanded-1280-\(locale)-\(theme)", width: 1280, dark: dark, test: test, height: 1000)
            mount(selected: [thread], sidebar: false)
            try await Task.sleep(for: .seconds(1))
            try await capture("tx-collapsed-700-\(locale)-\(theme)", width: 700, dark: dark, test: test, height: 1000)
            closeWindow()

            let busyThread = try makeThread(title: "Running composer specimen")
            let busy = try await ModelFreeActiveConversationFixture.start(thread: busyThread,
                prompt: "Synthetic running state; no model inference.", inMemoryStore: store)
            active = busy
            mount(selected: [busyThread], active: busy)
            try await Task.sleep(for: .seconds(1))
            try await capture("running-1280-\(locale)-\(theme)", width: 1280, dark: dark, test: test)
            closeWindow(); try await busy.stopAndCleanup(); active = nil
            let activity = RunActivityPresentation(state: .readingContext(tokens: 1139, etaSeconds: 42),
                startedAt: Date().addingTimeInterval(-95), lastToolActivityAt: Date().addingTimeInterval(-95),
                step: 5, maximumSteps: 64)
            mountSpecimen(
                VStack(spacing: 24) {
                    AgentTaskProgressCard(activity: activity, tokensPerSecond: 3.4,
                        goal: "Review a proposed file change", expectsToolCalls: true,
                        onPause: {}, onStop: {}, onHandoff: {})
                    AgentTaskProgressCard(activity: RunActivityPresentation(state: .text("Waiting for approval…"),
                        startedAt: Date().addingTimeInterval(-30), lastToolActivityAt: nil, step: 2, maximumSteps: 64),
                        expectsToolCalls: true, onPause: {}, onStop: {})
                }
                .frame(maxWidth: 1040)
                .padding(24)
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .background(LLMiniUI.canvas),
                title: "LLMmini — activity specimen")
            try await capture("activity-1280-\(locale)-\(theme)", width: 1280, dark: dark, test: test)
            let states: [RunActivityState] = [.runningTool("read_file", target: "README.md"), .runningTool("run_project_command", target: "build", action: .build),
                          .runningTool("search_code", target: "TaskManager"), .text("Waiting for approval…"),
                          .readingContext(tokens: 1149, etaSeconds: 42), .reasoning, .composing]
            mountSpecimen(
                VStack(alignment: .leading, spacing: 10) {
                    ForEach(states.indices, id: \.self) { index in
                        AgentLiveStatusRow(activity: RunActivityPresentation(state: states[index],
                            startedAt: Date().addingTimeInterval(-72)))
                    }
                }
                .frame(maxWidth: 1040)
                .padding(24)
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .background(LLMiniUI.canvas),
                title: "LLMmini — live status specimen")
            try await capture("live-1280-\(locale)-\(theme)", width: 1280, dark: dark, test: test)

            let names: [(String, Int64)] = [
                ("Agent.Xortron-i1-Q5_K_M-GGUF", Int64(19_230_000_000)),
                ("Agents-A1-4B", Int64(9_080_000_000)),
                ("gemma-4-12B-agentic-fable5-composer2.5-v2-3.5x-tau2-GGUF", Int64(12_670_000_000)),
                ("K2-Horizon-MoVA-36B-A4B-MLX-4bit", Int64(ProcessInfo.processInfo.physicalMemory * 2)),
            ]
            let models = names.map { name, bytes in
                DiscoveredModel(name: name, inspection: .init(
                    canonicalURL: fixture.appendingPathComponent("External Models").appendingPathComponent(name),
                    format: name.hasSuffix("GGUF") ? .gguf : .mlxSafetensors, architecture: "qwen3_5", kind: .llm,
                    capabilities: .init(toolCalling: .declared, thinkingControl: .declared),
                    weightLayout: .single("model.safetensors"), sizeBytes: bytes,
                    incompatibilities: [], preOpensThinking: false, directEntryCount: 1, isModelPackage: true))
            }
            let modelLibrary = ModelLibrary(rootPaths: [], persistRootPaths: false, scanner: Catalog(models: models))
            await modelLibrary.scan()
            modelLibrary.selectedModelID = models[1].id
            mountSpecimen(
                VStack {
                    ModelPickerPanel(thread: thread, isGenerating: false, selectedModel: models[1],
                        onOpenKnowledge: {}, onOpenLibrary: {})
                        .clipShape(RoundedRectangle(cornerRadius: 12))
                        .shadow(radius: 12)
                }
                .padding(40)
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .environment(runtime).environment(modelLibrary).environment(store)
                .environment(skills).environment(personas),
                title: "LLMmini — model picker specimen")
            try await capture("picker-1280-\(locale)-\(theme)", width: 1280, dark: dark, test: test)
            mountSpecimen(
                ModelLibrarySheet()
                    .environment(runtime).environment(modelLibrary)
                    .environment(skills).environment(personas),
                title: "LLMmini — model library specimen")
            try await capture("library-1280-\(locale)-\(theme)", width: 1280, dark: dark, test: test)
            for section in SettingsView.Section.allCases {
                mountSpecimen(
                    SettingsView(initialSection: section)
                        .environment(runtime).environment(library)
                        .environment(skills).environment(personas),
                    title: "LLMmini — settings specimen")
                try await capture("settings-\(section.rawValue)-1280-\(locale)-\(theme)", width: 1280, dark: dark, test: test)
            }
            closeWindow()
        }

        func clickGeometrySurface(_ name: String, index: Int, in targetWindow: NSWindow? = nil, horizontalFraction: CGFloat? = nil) async throws {
            let window = try XCTUnwrap(targetWindow ?? window)
            let root = try XCTUnwrap(targetWindow?.contentView ?? content)
            func top(_ view: NSView) -> CGFloat {
                let rect = root.convert(view.bounds, from: view)
                return root.isFlipped ? rect.minY : root.bounds.height - rect.maxY
            }
            let candidates = try views(in: root).filter {
                $0.identifier?.rawValue == "conversation.geometry." + name
                    && root.convert($0.bounds, from: $0).intersects(root.bounds)
            }.sorted { top($0) < top($1) }
            guard index < candidates.count else { throw Failure("missing \(name) #\(index)") }
            let view = candidates[index]
            let rect = root.convert(view.bounds, from: view)
            let point = NSPoint(x: rect.minX + (horizontalFraction.map { rect.width * $0 } ?? 12), y: rect.midY)
            let location = root.convert(point, to: nil)
            let down = try XCTUnwrap(NSEvent.mouseEvent(with: .leftMouseDown, location: location,
                modifierFlags: [], timestamp: ProcessInfo.processInfo.systemUptime, windowNumber: window.windowNumber,
                context: nil, eventNumber: 1, clickCount: 1, pressure: 1))
            let up = try XCTUnwrap(NSEvent.mouseEvent(with: .leftMouseUp, location: location,
                modifierFlags: [], timestamp: ProcessInfo.processInfo.systemUptime + 0.01, windowNumber: window.windowNumber,
                context: nil, eventNumber: 2, clickCount: 1, pressure: 0))
            NSApp.postEvent(up, atStart: true); window.sendEvent(down)
            try await Task.sleep(for: .milliseconds(250))
        }

        func run(test: XCTestCase) async throws {
            await library.scan()
            guard library.models.count == 1, store.threads.isEmpty, store.persistenceError == nil else {
                throw Failure("fresh isolated graph and synthetic catalog required")
            }
            mount(selected: [])
            try await capture("01-empty-wide-dark", width: 1280, dark: true, test: test)
            try await capture("02-empty-minimum-light", width: 700, dark: false, test: test)

            let thread = try makeThread(title: "Design sample")
            try store.authorizeProjectRoot(WorkspaceRootValidator.validatedDirectory(project), for: thread,
                projectAccessMode: .askBeforeChanges, workspaceAccessMode: .trustReads)
            library.composerDraft(for: thread.id).text = "Изучи этот проект."
            mount(selected: [thread])
            try await capture("03-project-short-wide-dark", width: 1280, dark: true, test: test)
            let initialHeight = try editorHeight()
            let editor = try actualEditor()
            guard window?.makeFirstResponder(editor) == true, window?.firstResponder === editor else {
                throw Failure("native composer could not receive keyboard focus")
            }
            editor.selectAll(nil)
            editor.insertText("Изучи этот проект.\nОбъясни структуру.\nНайди точку входа.\nПроверь интерфейс.\nПредложи следующий шаг.", replacementRange: editor.selectedRange())
            try await capture("04-composer-multiline-wide-dark", width: 1280, dark: true, test: test)
            let expandedHeight = try editorHeight()
            guard expandedHeight > initialHeight + 20 else { throw Failure("native multiline editor did not grow") }
            editor.selectAll(nil); editor.insertText("Короткий вопрос.", replacementRange: editor.selectedRange())
            try await capture("05-composer-shrunk-wide-light", width: 1280, dark: false, test: test)
            let shrunkHeight = try editorHeight()
            guard abs(shrunkHeight - initialHeight) <= 3,
                  library.composerDraft(for: thread.id).text == "Короткий вопрос." else {
                throw Failure("native editor did not shrink or draft binding failed")
            }
            library.composerDraft(for: thread.id).documents = [document]
            try await capture("06a-compact-sidebar-overlay-light", width: 700, dark: false, test: test)
            try await setSidebar(visible: false)
            try await capture("06-attachment-minimum-light", width: 700, dark: false, test: test)
            guard library.composerDraft(for: thread.id).documents == [document] else { throw Failure("attachment lost") }
            library.composerDraft(for: thread.id).documents = []
            try seedTranscript(thread)
            try await capture("07-transcript-minimum-dark", width: 700, dark: true, test: test)
            window?.setContentSize(.init(width: 1280, height: 800))
            try await Task.sleep(for: .milliseconds(400))
            try await setSidebar(visible: true)
            try await capture("08-transcript-wide-light", width: 1280, dark: false, test: test)
            try await setSidebar(visible: false)
            try await capture("09-sidebar-hidden-wide-light", width: 1280, dark: false, test: test)
            try await setSidebar(visible: true)
            try await capture("10-sidebar-restored-wide-dark", width: 1280, dark: true, test: test)
            mount(selected: [thread], inspector: true)
            try await capture("10a-inspector-files-wide-dark", width: 1280, dark: true, test: test)
            try await capture("10b-inspector-files-wide-light", width: 1280, dark: false, test: test)

            closeWindow()
            let busyThread = try makeThread(title: "Synthetic active task")
            let busy = try await ModelFreeActiveConversationFixture.start(thread: busyThread,
                prompt: "SYNTHETIC UI: hold the generator for native busy-state layout. No model or command runs.",
                inMemoryStore: store)
            active = busy
            busy.library.composerDraft(for: busyThread.id).text = "Follow-up draft remains editable."
            mount(selected: [busyThread], active: busy)
            try await capture("11-busy-wide-dark", width: 1280, dark: true, test: test)
            try await setSidebar(visible: false)
            try await capture("12-busy-minimum-light", width: 700, dark: false, test: test)
            guard busy.controller.isGenerating(thread: busyThread),
                  busy.engine._generationStreamStartCountForTesting == 0 else { throw Failure("held synthetic busy pass required") }
            closeWindow(); try await busy.stopAndCleanup(); active = nil
            let specimen = HStack(alignment: .top, spacing: 24) {
                Text("Synthetic error specimen\nProduction inspector component at 288 points. No Git operation runs.")
                    .font(.caption).foregroundStyle(.secondary).frame(maxWidth: .infinity, alignment: .leading)
                WorkspaceGitUnavailableView(
                    error: "Git repository is unavailable: .gitattributes is unsupported because Git filters must remain disabled",
                    retry: {})
                    .padding(16).frame(width: 320)
                    .background(LLMiniUI.surfaceBase)
            }
            .padding(24)
            .frame(minWidth: 700, minHeight: 600, alignment: .topLeading)
            let host = NSHostingView(rootView: specimen)
            let specimenWindow = SpecimenWindow(contentRect: .init(x: 30, y: 30, width: 700, height: 600),
                styleMask: [.titled, .closable, .resizable, .fullSizeContentView], backing: .buffered, defer: false)
            specimenWindow.isReleasedWhenClosed = false
            specimenWindow.title = "LLMmini — synthetic Git error component specimen"
            specimenWindow.contentView = host; window = specimenWindow; content = host
            specimenWindow.makeKeyAndOrderFront(nil)
            try await capture("13-inspector-error-specimen-dark", width: 700, dark: true, test: test)
            try await capture("14-inspector-error-specimen-light", width: 700, dark: false, test: test)
            results.append(["kind": "native-editor-interaction", "initialViewportHeight": initialHeight,
                "multilineViewportHeight": expandedHeight, "shrunkViewportHeight": shrunkHeight,
                "draftBindingVerified": true, "sidebarNativeMouseActions": 5,
                "inspectorErrorIsStandaloneProductionComponentSpecimen": true,
                "inspectorRetryNativeInteractionCovered": false])
        }

        func runGeometry(test: XCTestCase) async throws {
            await library.scan()
            let thread = try makeThread(title: "Conversation geometry specimen")
            try seedTranscript(thread)
            let context = try XCTUnwrap(thread.modelContext)
            let base = thread.sortedMessages.last!.timestamp.addingTimeInterval(1)
            let prompt = StoredMessage(role: "user", content: "Check the saved file and explain the result.\nKeep all lines unchanged except the requested value.", timestamp: base)
            let read = StoredMessage(role: "tool", content: "KEEP_ALPHA\nVALUE=new\nKEEP_OMEGA\n", timestamp: base.addingTimeInterval(1))
            read.toolName = "read_file"; read.toolSummary = "Sources/VeryLongProjectDirectory/Configuration/Settings.swift · lines 1–160"
            let failed = StoredMessage(role: "tool", content: "Error: permission denied. No file was changed.", timestamp: base.addingTimeInterval(2))
            failed.toolName = "edit_file"; failed.toolSummary = "Configuration/ProtectedSettings.swift"; failed.toolOutcomeKindStorage = AgentRuntime.ToolOutcomeKind.declined.rawValue
            let answer = StoredMessage(role: "assistant", content: """
            Done. The saved file keeps both surrounding lines. The protected file was left unchanged.

            ```swift
            let result = \(String(repeating: "wide_code_", count: 35))

            KEEP_ALPHA
            VALUE=new
            KEEP_OMEGA
            ```

            - The requested value is present.
            - Existing content remains intact.
            """, timestamp: base.addingTimeInterval(3))
            answer.modelName = "Synthetic-long-local-model-name-for-native-layout"; answer.tokensPerSecond = 6.5
            for message in [prompt, read, failed, answer] { context.insert(message); thread.messages.append(message) }
            try context.save()
            for (width, height) in [(700, 632), (1024, 768), (1280, 800), (1440, 900), (1920, 1080)] {
                mount(selected: [thread], sidebar: width >= 1040)
                try await capture("geometry-\(width)-light", width: CGFloat(width), dark: false, test: test, height: CGFloat(height))
                if width == 1280 {
                    try await clickGeometrySurface("tool-header")
                    try await capture("geometry-1280-expanded-light", width: 1280, dark: false, test: test)
                    let root = try XCTUnwrap(content)
                    guard try views(in: root).contains(where: { $0.identifier?.rawValue == "conversation.geometry.tool-detail" }) else {
                        throw Failure("native tool disclosure did not open")
                    }
                    try await clickGeometrySurface("tool-header")
                    let scroll = try transcriptScrollView()
                    scroll.scrollerStyle = .overlay
                    try await capture("geometry-1280-overlay-scroller", width: 1280, dark: false, test: test)
                    scroll.scrollerStyle = .legacy; scroll.autohidesScrollers = false
                    try await capture("geometry-1280-permanent-scroller", width: 1280, dark: false, test: test)
                    let completed = StoredMessage(role: "tool", content: "Synthetic completed-state specimen.", timestamp: base.addingTimeInterval(2.5))
                    completed.toolName = "agent_completed"; completed.toolSummary = "1 file changed"
                    context.insert(completed); thread.messages.append(completed); try context.save()
                    try await capture("geometry-1280-completed-light", width: 1280, dark: false, test: test)
                    thread.messages.removeAll { $0 === completed }; context.delete(completed); try context.save()
                    let editor = try actualEditor()
                    guard window?.makeFirstResponder(editor) == true else { throw Failure("composer focus failed") }
                    editor.insertText("Native keyboard draft", replacementRange: editor.selectedRange())
                    guard library.composerDraft(for: thread.id).text == "Native keyboard draft" else { throw Failure("native draft binding failed") }
                }
                if width == 700 || width == 1280 {
                    library.composerDraft(for: thread.id).text = (1...16).map { "Draft line \($0): verify multiline input and its internal scrolling." }.joined(separator: "\n")
                    try await capture("geometry-\(width)-multiline-dark", width: CGFloat(width), dark: true, test: test, height: CGFloat(height))
                    library.composerDraft(for: thread.id).text = ""
                }
            }
            let empty = try makeThread(title: "Empty conversation specimen")
            mount(selected: [empty], sidebar: false)
            try await capture("geometry-700-empty-light", width: 700, dark: false, test: test)
            let shortUser = StoredMessage(role: "user", content: "Hello", timestamp: base)
            let shortAnswer = StoredMessage(role: "assistant", content: "Hello. How can I help?", timestamp: base.addingTimeInterval(1))
            let emptyContext = try XCTUnwrap(empty.modelContext)
            for message in [shortUser, shortAnswer] { emptyContext.insert(message); empty.messages.append(message) }
            try emptyContext.save()
            try await capture("geometry-700-short-light", width: 700, dark: false, test: test)
            try writeNormalAppFixture(from: thread)
            closeWindow()
            let busyThread = try makeThread(title: "Active geometry specimen")
            let busy = try await ModelFreeActiveConversationFixture.start(thread: busyThread,
                prompt: "Synthetic UI specimen: hold the generator; no model inference.", inMemoryStore: store)
            active = busy
            for (width, height) in [(700, 632), (1280, 800)] {
                mount(selected: [busyThread], active: busy, sidebar: width >= 1040)
                try await capture("geometry-\(width)-working-light", width: CGFloat(width), dark: false, test: test, height: CGFloat(height))
            }
            closeWindow(); try await busy.stopAndCleanup(); active = nil
        }

        func transcriptScrollView() throws -> NSScrollView {
            for scroll in try views(in: XCTUnwrap(content)).compactMap({ $0 as? NSScrollView }) {
                if let document = scroll.documentView,
                   try views(in: document).contains(where: { $0.identifier?.rawValue == "conversation.geometry.history-column" }) { return scroll }
            }
            throw Failure("owned conversation scroll view missing")
        }

        func clickGeometrySurface(_ name: String) async throws {
            let root = try XCTUnwrap(content), window = try XCTUnwrap(window)
            let candidates = try views(in: root).filter {
                $0.identifier?.rawValue == "conversation.geometry." + name
                    && root.convert($0.bounds, from: $0).intersects(root.bounds)
            }
            let view = try XCTUnwrap(candidates.last)
            let rect = root.convert(view.bounds, from: view)
            let point = NSPoint(x: rect.minX + 12, y: rect.midY)
            guard root.bounds.contains(point), view.window === window else { throw Failure("foreign or hidden disclosure target") }
            let location = root.convert(point, to: nil)
            let down = try XCTUnwrap(NSEvent.mouseEvent(with: .leftMouseDown, location: location,
                modifierFlags: [], timestamp: ProcessInfo.processInfo.systemUptime, windowNumber: window.windowNumber,
                context: nil, eventNumber: 1, clickCount: 1, pressure: 1))
            let up = try XCTUnwrap(NSEvent.mouseEvent(with: .leftMouseUp, location: location,
                modifierFlags: [], timestamp: ProcessInfo.processInfo.systemUptime + 0.01, windowNumber: window.windowNumber,
                context: nil, eventNumber: 2, clickCount: 1, pressure: 0))
            NSApp.postEvent(up, atStart: true); window.sendEvent(down)
            try await Task.sleep(for: .milliseconds(200))
        }

        func writeNormalAppFixture(from source: ChatThread) throws {
            let folder = output.appendingPathComponent("normal-app-fixture")
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: false)
            let disk = try ChatStore(localStoreURL: folder.appendingPathComponent("Chats.store"))
            defer { try? disk.shutdown() }
            let copy = try disk.createThread(mode: .local)
            let session = try disk.persistence.session(for: copy.modelContext, operation: "synthetic geometry fixture")
            try session.update(copy) { $0.title = "UI geometry · synthetic specimen" }
            for original in source.sortedMessages {
                let message = StoredMessage(role: original.role, content: original.content, timestamp: original.timestamp)
                message.modelName = original.modelName; message.tokensPerSecond = original.tokensPerSecond
                message.toolName = original.toolName; message.toolSummary = original.toolSummary
                message.toolOutcomeKindStorage = original.toolOutcomeKindStorage
                try session.insert(message)
                try session.mutate([copy, message]) { message.thread = copy }
            }
            try session.save(operation: "synthetic geometry fixture")
            try disk.saveLocalChanges()
        }

        func runScrollControl(test: XCTestCase) async throws {
            await library.scan()
            guard library.models.count == 1, store.threads.isEmpty, store.persistenceError == nil else {
                throw Failure("fresh isolated graph and synthetic catalog required")
            }
            let thread = try makeThread(title: "Centered scroll control specimen")
            try seedTranscript(thread)
            library.composerDraft(for: thread.id).text = "Synthetic unsent draft remains unchanged."
            mount(selected: [thread])
            window?.title = "LLMmini — isolated centered scroll control verification"
            try await capture("01-centered-scroll-initial-tail", width: 1280, dark: true, test: test)
            print("[WorkspacePolishUI] SCROLL CONTROL READY: use real scroll away from tail, inspect centered button and unobscured message/copy area, activate Scroll to bottom, resize to compact width and repeat. Use standard Close when finished. Manual UI observations must be recorded separately.")
            let deadline = ContinuousClock.now + .seconds(120)
            while window?.isVisible == true, ContinuousClock.now < deadline {
                try await Task.sleep(for: .milliseconds(100))
            }
            guard window?.isVisible == false else { throw Failure("scroll control probe was not closed within 120 seconds") }
            guard library.composerDraft(for: thread.id).text == "Synthetic unsent draft remains unchanged.",
                  thread.sortedMessages.count == 16 else { throw Failure("scroll probe changed fixture content") }
            results.append(["kind": "scroll-control-lifecycle", "ownedWindowNoLongerVisible": true,
                "manualScrollAndButtonAcceptanceAutomated": false, "fixtureContentPreserved": true])
        }

        func makeThread(title: String) throws -> ChatThread {
            let thread = try store.createThread(mode: .temporary)
            thread.title = title; thread.agentMode = false; thread.projectContextEnabled = false
            thread.projectPath = nil; thread.projectBookmarkData = nil
            thread.agentInstructionsEnabled = false; thread.userMemoryEnabled = false; thread.projectMemoryEnabled = false
            thread.councilEnabled = false; thread.reasoningStrength = .none; thread.kvCacheMode = .off
            thread.automaticCompactionEnabled = false; thread.automaticLongTaskContinuation = false
            guard thread.modelContext?.container.configurations.allSatisfy(\.isStoredInMemoryOnly) == true else {
                throw Failure("RAM-only thread required")
            }
            return thread
        }

        func seedTranscript(_ thread: ChatThread) throws {
            let context = try XCTUnwrap(thread.modelContext)
            for index in 0..<8 {
                let base = Date(timeIntervalSince1970: 1_700_000_000 + Double(index * 2))
                let user = StoredMessage(role: "user", content: "Synthetic design sample \(index + 1): explain the project structure.", timestamp: base)
                let answer = StoredMessage(role: "assistant", content: """
                **Synthetic interface specimen \(index + 1).** This is a local macOS project with a native interface.

                The application separates views, state and local inference. A long paragraph verifies wrapping at the minimum window width, including русские слова, café and inline `Swift` names.

                ```swift
                struct Greeting {
                    let message = "Native macOS"
                }
                ```
                """, timestamp: base.addingTimeInterval(1))
                for message in [user, answer] { context.insert(message); thread.messages.append(message) }
            }
            try context.save()
        }

        func capture(_ name: String, width: CGFloat, dark: Bool, test: XCTestCase, height: CGFloat? = nil) async throws {
            let window = try XCTUnwrap(window), content = try XCTUnwrap(content)
            appearance.dark = dark; window.appearance = NSAppearance(named: dark ? .darkAqua : .aqua)
            let requestedHeight: CGFloat = height ?? (width == 700 ? 632 : 800)
            window.setContentSize(.init(width: width, height: requestedHeight))
            for _ in 0..<8 { try await Task.sleep(for: .milliseconds(50)) }
            content.layoutSubtreeIfNeeded()
            // This NSWindow host includes its native titlebar safe area around
            // the production root's 600-point minimum. Record the requested
            // size separately; do not claim the observed compact height is 600.
            let expectedHeight: CGFloat = requestedHeight
            guard window.isVisible, abs(content.bounds.width - width) <= 1,
                  abs(content.bounds.height - expectedHeight) <= 1 else {
                throw Failure("native window minimum or requested geometry failed: \(name), \(content.bounds)")
            }
            let descendants = try views(in: content)
            if name.hasPrefix("item7-after") {
                // The conversation, the document and Files and Git are three
                // columns with explicit widths; a split view no longer decides them.
                func surface(_ id: String) throws -> NSView {
                    try XCTUnwrap(descendants.first { $0.identifier?.rawValue == "conversation.geometry." + id }, id)
                }
                let columns = try surface("workspace-columns").bounds.width
                XCTAssertGreaterThan(columns, 0)
                XCTAssertGreaterThan(try surface("workspace-preview-column").bounds.width, 0)
                XCTAssertGreaterThan(try surface("workspace-chat-column").bounds.width / columns, 0.36)
                XCTAssertLessThan(try surface("workspace-inspector").bounds.width / columns, 0.27)
            }
            for view in descendants {
                let rect = view.frame
                guard [rect.minX, rect.minY, rect.width, rect.height].allSatisfy(\.isFinite),
                      rect.width >= 0, rect.height >= 0, rect.width < 100_000, rect.height < 100_000 else {
                    throw Failure("invalid native descendant geometry")
                }
            }
            // The frame view also renders the actual titlebar/traffic lights.
            let rendered = content.superview ?? content
            let bitmap: NSBitmapImageRep
            let offscreen = ProcessInfo.processInfo.environment["LLMINI_NATIVE_OFFSCREEN"] == "1"
            let needsCompositor = name.hasPrefix("g9-") || (name.hasPrefix("l-after-")
                && (name.contains("-paused-") || name.contains("-completed-")))
            if needsCompositor || (!offscreen &&
               ["item0-", "item1-", "item3-", "item13-", "l-after-", "m-after-", "r1-", "c-", "p-after-", "d-", "s-"].contains(where: name.hasPrefix)) {
                // AppKit bitmap caching omits idle compositor-backed transcripts.
                // A wholly offscreen window is unavailable to ScreenCaptureKit.
                // Briefly position the owned window behind other apps, without
                // activation or key status, then restore its offscreen origin.
                let originalOrigin = window.frame.origin
                if offscreen, let screen = NSScreen.screens.first {
                    window.setFrameOrigin(screen.visibleFrame.origin)
                    window.orderBack(nil)
                    try await Task.sleep(for: .milliseconds(100))
                }
                defer { if offscreen { window.setFrameOrigin(originalOrigin) } }
                // The current-process API needs no screen-recording grant and
                // includes compositor-backed idle SwiftUI surfaces in this window.
                let available = try await SCShareableContent.currentProcess
                let owned = try XCTUnwrap(available.windows.first {
                    $0.windowID == CGWindowID(window.windowNumber)
                        && $0.owningApplication?.processID == getpid()
                })
                let configuration = SCStreamConfiguration()
                configuration.width = Int(window.frame.width); configuration.height = Int(window.frame.height)
                configuration.showsCursor = false; configuration.ignoreShadowsSingleWindow = true
                let image = try await SCScreenshotManager.captureImage(
                    contentFilter: SCContentFilter(desktopIndependentWindow: owned), configuration: configuration)
                bitmap = NSBitmapImageRep(cgImage: image)
            } else {
                bitmap = try XCTUnwrap(rendered.bitmapImageRepForCachingDisplay(in: rendered.bounds))
                rendered.cacheDisplay(in: rendered.bounds, to: bitmap)
            }
            let png = try XCTUnwrap(bitmap.representation(using: .png, properties: [:]))
            guard png.count > 1024 else { throw Failure("native screenshot empty") }
            try png.write(to: output.appendingPathComponent(name + ".png"), options: .withoutOverwriting)
            let attachment = XCTAttachment(data: png, uniformTypeIdentifier: "public.png")
            attachment.name = name; attachment.lifetime = .keepAlways; test.add(attachment)
            let editors = descendants.compactMap { $0 as? NSTextView }
                .filter { $0.accessibilityIdentifier() == "composer.editor" }
            var geometry: [String: Any] = ["stage": name, "appearance": dark ? "dark" : "light",
                "requestedWidth": width, "requestedHeight": requestedHeight, "actualContent": Self.rect(content.bounds),
                "pngPixels": [bitmap.pixelsWide, bitmap.pixelsHigh], "nativeViewCount": descendants.count,
                "actualNativeHierarchyRendered": true]
            if let editor = editors.first {
                let viewport = editor.enclosingScrollView ?? editor
                let frame = content.convert(viewport.bounds, from: viewport)
                guard content.bounds.insetBy(dx: -1, dy: -1).contains(frame),
                      frame.width > 80, frame.height >= 20, frame.height <= 240 else {
                    throw Failure("composer editor is clipped or exceeds its bound: \(frame)")
                }
                geometry["editorViewport"] = Self.rect(frame)
                geometry["nativeEditorCount"] = editors.count
            }
            if name.hasPrefix("geometry-") {
                func topRect(_ view: NSView) -> NSRect {
                    let rect = content.convert(view.bounds, from: view)
                    return content.isFlipped ? rect : NSRect(x: rect.minX, y: content.bounds.height - rect.maxY,
                                                           width: rect.width, height: rect.height)
                }
                let probes = descendants.filter { $0.identifier?.rawValue.hasPrefix("conversation.geometry.") == true }
                let grouped = Dictionary(grouping: probes) { $0.identifier!.rawValue.replacingOccurrences(of: "conversation.geometry.", with: "") }
                geometry["surfaces"] = grouped.mapValues { $0.map { Self.rect(topRect($0)) } }
                let composer = topRect(try XCTUnwrap(grouped["composer"]?.first))
                let viewport = grouped["viewport"]?.first.map(topRect) ?? .zero
                let receipt = try JSONSerialization.data(withJSONObject: geometry, options: [.prettyPrinted, .sortedKeys])
                try receipt.write(to: output.appendingPathComponent(name + "-geometry.json"), options: .withoutOverwriting)
                guard viewport.maxY <= composer.minY + 1 else { throw Failure("transcript overlaps composer: \(name)") }
                if name.contains("multiline"), let tail = grouped["assistant-content"]?.map(topRect).map(\.maxY).max() {
                    guard tail <= viewport.maxY + 1 else { throw Failure("last answer/actions left below viewport after composer growth: \(name)") }
                }
                for key in ["assistant-content", "code", "progress", "tool-detail"] {
                    for view in grouped[key] ?? [] {
                        let frame = topRect(view)
                        guard abs(frame.minX - composer.minX) <= 1,
                              abs(frame.maxX - composer.maxX) <= 1 else {
                            throw Failure("\(key) and composer borders differ: \(name), \(frame), \(composer)")
                        }
                    }
                }
                for view in grouped["user"] ?? [] {
                    let frame = topRect(view)
                    guard abs(frame.maxX - composer.maxX) <= 1,
                          frame.width <= composer.width * 0.85 + 1 else {
                        throw Failure("user bubble violates content boundary: \(name)")
                    }
                }
                for scroll in descendants.compactMap({ $0 as? NSScrollView }) {
                    guard let document = scroll.documentView,
                          try views(in: document).contains(where: { $0.identifier?.rawValue == "conversation.geometry.history-column" }) else { continue }
                    guard document.frame.width <= scroll.contentSize.width + 1 else {
                        throw Failure("conversation has horizontal overflow: \(name)")
                    }
                }
                geometry["sharedBordersVerified"] = true
                geometry["composerDoesNotOverlapTranscript"] = true
            }
            results.append(geometry)
            print("[WorkspacePolishUI] Rendered \(name) at \(Int(content.bounds.width)) × \(Int(content.bounds.height))")
        }

        func actualEditor() throws -> NSTextView {
            let editors = try views(in: XCTUnwrap(content)).compactMap { $0 as? NSTextView }
                .filter { $0.accessibilityIdentifier() == "composer.editor" }
            guard editors.count == 1 else { throw Failure("exactly one native editable composer required") }
            return editors[0]
        }
        func editorHeight() throws -> CGFloat {
            let editor = try actualEditor()
            return (editor.enclosingScrollView ?? editor).bounds.height
        }
        func views(in root: NSView) throws -> [NSView] {
            var found: [NSView] = [], pending: [(NSView, Int)] = [(root, 0)]
            while let (view, depth) = pending.popLast() {
                guard found.count < 4096, depth < 80 else { throw Failure("native view tree bound exceeded") }
                found.append(view); pending.append(contentsOf: view.subviews.map { ($0, depth + 1) })
            }
            return found
        }
        func setSidebar(visible: Bool) async throws {
            // Isolated in-process AX exposes the native editor but omits these
            // SwiftUI buttons. Their titlebar positions are grounded in the
            // retained native-ui3 screenshots and the actual header layout.
            // Send only owned-window events, then verify the real search field.
            let root = try XCTUnwrap(content)
            let window = try XCTUnwrap(window)
            func searchVisible() throws -> Bool {
                try views(in: root).contains { view in
                    guard let field = view as? NSTextField,
                          field.placeholderString == "Search conversations" else { return false }
                    return !field.isHiddenOrHasHiddenAncestor && field.window === window
                }
            }
            let before = try searchVisible()
            guard before != visible else { throw Failure("sidebar native search precondition differs") }
            let sidebarWidth = root.bounds.width < LLMiniUI.compactBreakpoint
                ? LLMiniUI.compactSidebarWidth : LLMiniUI.sidebarWidth
            let x: CGFloat = visible ? 139 : sidebarWidth - 23
            let point = NSPoint(x: x, y: root.isFlipped ? 23 : root.bounds.height - 23)
            let superviewPoint = root.convert(point, to: root.superview)
            let hit = try XCTUnwrap(root.hitTest(superviewPoint))
            guard hit.window === window, hit === root || hit.isDescendant(of: root),
                  root.bounds.contains(point) else { throw Failure("sidebar event did not hit the owned content") }
            let location = root.convert(point, to: nil)
            let down = try XCTUnwrap(NSEvent.mouseEvent(with: .leftMouseDown, location: location,
                modifierFlags: [], timestamp: ProcessInfo.processInfo.systemUptime, windowNumber: window.windowNumber,
                context: nil, eventNumber: 1, clickCount: 1, pressure: 1))
            let up = try XCTUnwrap(NSEvent.mouseEvent(with: .leftMouseUp, location: location,
                modifierFlags: [], timestamp: ProcessInfo.processInfo.systemUptime + 0.01, windowNumber: window.windowNumber,
                context: nil, eventNumber: 2, clickCount: 1, pressure: 0))
            // NSButton may enter a synchronous tracking loop. Its matching up
            // event is available before dispatch, so this cannot wait for a
            // future main-actor task to release the button.
            NSApp.postEvent(up, atStart: true)
            window.sendEvent(down)
            for _ in 0..<20 {
                try await Task.sleep(for: .milliseconds(50))
                if try searchVisible() == visible { break }
            }
            let after = try searchVisible()
            results.append(["kind": "native-sidebar-event", "route": "owned-window-NSEvent",
                "contentPoint": [point.x, point.y], "searchVisibleBefore": before,
                "searchVisibleAfter": after, "expectedVisible": visible])
            guard after == visible else { throw Failure("native sidebar event did not change search field visibility") }
        }
        func closeWindow() {
            window?.contentView = nil; window?.close(); window = nil; content = nil
        }
        func cleanup() async throws {
            closeWindow()
            if let active { try await active.stopAndCleanup(); self.active = nil }
            await controller.stopAndWait(using: runtime); try await runtime.shutdown(); try store.shutdown()
            guard runtime.engine._generationStreamStartCountForTesting == 0,
                  !runtime.engine.isModelLoaded, !runtime.runSupervisor.hasActiveRun else { throw Failure("fixture cleanup did not join") }
            joined = true
            try FileManager.default.removeItem(at: fixture)
        }
        func finish(failure: Error?) throws {
            let result: [String: Any] = ["status": failure == nil && joined ? "passed" : "failed",
                "failure": failure.map(String.init(describing:)) ?? "", "stages": results, "cleanupJoined": joined,
                "productionDatabaseOpened": false, "nativeInferenceRan": false, "ownerWindowsClosed": false,
                "transcriptAndCatalogAreSynthetic": true, "elapsedSeconds": Date().timeIntervalSince(started)]
            try JSONSerialization.data(withJSONObject: result, options: [.prettyPrinted, .sortedKeys])
                .write(to: output.appendingPathComponent("result.json"), options: .withoutOverwriting)
        }
        static func rect(_ rect: NSRect) -> [CGFloat] { [rect.minX, rect.minY, rect.width, rect.height] }
    }

    private static func ownedOutput(_ path: String) throws -> URL {
        let repository = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().resolvingSymlinksInPath()
        let roots = [".local/screens", ".local/verification/2026-09-09/design193", ".local/verification/2026-09-10/recovery194", ".local/verification/2026-09-22/design240", ".local/verification/2026-09-23/design242", ".local/verification/2026-09-23/design243", ".local/verification/2026-09-25/design245", ".local/verification/2026-09-25/design249", ".local/verification/2026-10-02/remediation260"]
            .map { repository.appendingPathComponent($0, isDirectory: true) }
        let output = URL(fileURLWithPath: path, isDirectory: true).standardizedFileURL
        guard output == output.resolvingSymlinksInPath(), roots.contains(where: { output.path.hasPrefix($0.path + "/") }),
              !FileManager.default.fileExists(atPath: output.appendingPathComponent("result.json").path) else {
            throw Failure("fresh output beneath a permitted workspace polish verification root required")
        }
        try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
        guard try FileManager.default.contentsOfDirectory(atPath: output.path).isEmpty else { throw Failure("empty output required") }
        return output
    }
}

extension WorkspacePolishUIAcceptanceTests {
    /// Identical native scene source is used before and after the transcript fix.
    @MainActor
    func testBuild292Review1TranscriptSpecimens() async throws {
        let environment = ProcessInfo.processInfo.environment
        guard environment["LLMINI_TEST_HOST"] == "1", let path = environment["LLMINI_BUILD292_SCREENS"] else {
            throw XCTSkip("Isolated transcript specimens require opt-in")
        }
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().appendingPathComponent(".local/fixtures")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let key = "LLMINI_NATIVE_DISCLOSURE_WORKSPACE_ROOT", previous = environment["LLMINI_NATIVE_DISCLOSURE_WORKSPACE_ROOT"]
        setenv(key, root.path, 1)
        defer { if let previous { setenv(key, previous, 1) } else { unsetenv(key) } }
        let output = try Self.ownedOutput(path), harness = try Harness(output: output)
        do {
            let thread = try harness.makeThread(title: "Synthetic transcript review")
            let fixture = try await ModelFreeActiveConversationFixture.start(thread: thread,
                prompt: "Inspect the synthetic project and prepare its requested change.", inMemoryStore: harness.store)
            harness.active = fixture
            let live = try XCTUnwrap(fixture.assistantMessage), base = thread.sortedMessages.first!.timestamp
            for (offset, name, file) in [(1.0, "read_file", "Sources/Reader.swift"), (3.0, "write_file", "Sources/Writer.swift")] {
                let tool = StoredMessage(role: "tool", content: "Synthetic presentation result; no file operation occurred.", timestamp: base.addingTimeInterval(offset))
                tool.toolName = name; tool.toolSummary = file; tool.toolRelativePath = file
                tool.toolRunIdentifier = thread.runRecords.first!.id.uuidString.lowercased()
                tool.toolOutcomeKindStorage = AgentRuntime.ToolOutcomeKind.succeeded.rawValue
                thread.modelContext!.insert(tool); tool.thread = thread
            }
            live.timestamp = base.addingTimeInterval(2)
            func mountScene() {
                harness.mountSpecimen(ConversationView(thread: thread, controller: fixture.controller,
                bottomDockHeight: 0, agentBarLayout: .inlineWorkspace)
                .environment(fixture.runtime).environment(fixture.library).environment(harness.store)
                .preferredColorScheme(.dark), title: "Synthetic transcript review")
            }
            mountScene()
            try await Task.sleep(for: .milliseconds(350))
            let prefix = output.lastPathComponent
            for (name, label, text) in [
                ("reasoning", RunActivityState.reasoning, "<think>Inspect the selected fixture before editing it."),
                ("reasoning-answer", RunActivityState.composing, "<think>Inspect the selected fixture before editing it.</think>The synthetic inspection is complete. I will prepare the requested change."),
                ("tool-stream", RunActivityState.preparingToolCall, "<tool_call>{\"name\":\"write_file\",\"arguments\":{\"path\":\"Sources/Writer.swift\",\"content\":\"")
            ] {
                live.content = text; fixture.controller.setRunActivity(label)
                mountScene()
                try await harness.capture(prefix + "-" + name + "-dark", width: 1000, dark: true, test: self, height: 900)
            }
            await fixture.controller.stopAndWait(using: fixture.runtime)
            // A historical presentation fixture has no cancelled held pass.
            // Completion/identity transitions are exercised separately above.
            let finished = try harness.makeThread(title: "Synthetic transcript review")
            finished.agentMode = true
            let context = try XCTUnwrap(finished.modelContext)
            let record = AgentRunRecord(kind: "agent", goal: "Inspect the synthetic project and prepare its requested change.", status: .completed, thread: finished)
            context.insert(record); finished.runRecords.append(record)
            let answer = "The synthetic change is ready for review. No file was changed by this specimen."
            for (offset, role, text, toolName, file) in [
                (0.0, "user", "Inspect the synthetic project and prepare its requested change.", "", ""),
                (1.0, "tool", "Synthetic presentation result; no file operation occurred.", "read_file", "Sources/Reader.swift"),
                (2.0, "tool", "Synthetic presentation result; no file operation occurred.", "write_file", "Sources/Writer.swift"),
                (3.0, "assistant", answer, "", "")
            ] {
                let message = StoredMessage(role: role, content: text, timestamp: base.addingTimeInterval(offset))
                if !toolName.isEmpty {
                    message.toolName = toolName; message.toolSummary = file; message.toolRelativePath = file
                    message.toolRunIdentifier = record.id.uuidString.lowercased()
                    message.toolOutcomeKindStorage = AgentRuntime.ToolOutcomeKind.succeeded.rawValue
                }
                if role == "assistant" { message.totalDurationSeconds = 12 }
                context.insert(message); finished.messages.append(message)
            }
            try context.save()
            harness.mountSpecimen(ConversationView(thread: finished, controller: harness.controller,
                bottomDockHeight: 0, agentBarLayout: .inlineWorkspace)
                .environment(harness.runtime).environment(harness.library).environment(harness.store)
                .preferredColorScheme(.dark), title: "Synthetic transcript review")
            try await Task.sleep(for: .milliseconds(500))
            let paragraphs = try harness.views(in: XCTUnwrap(harness.content))
                .compactMap { $0 as? SelectableMarkdownParagraphTextField }
                .filter { $0.stringValue.contains(answer) }
            XCTAssertEqual(paragraphs.count, 1)
            XCTAssertTrue(try XCTUnwrap(paragraphs.first).visibleRect.height > 0)
            try await harness.capture(prefix + "-finished-dark", width: 1000, dark: true, test: self, height: 900)
            try await harness.cleanup(); try harness.finish(failure: nil)
        } catch { try await harness.cleanup(); throw error }
    }
}

extension WorkspacePolishUIAcceptanceTests {
    @MainActor
    func testBuild292FirstCommandCardSpecimen() async throws {
        let environment = ProcessInfo.processInfo.environment
        guard environment["LLMINI_TEST_HOST"] == "1", let path = environment["LLMINI_BUILD292_SCREENS"] else {
            throw XCTSkip("Isolated command-card specimen requires opt-in")
        }
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().appendingPathComponent(".local/fixtures")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let key = "LLMINI_NATIVE_DISCLOSURE_WORKSPACE_ROOT", previous = environment[key]
        setenv(key, root.path, 1)
        defer { if let previous { setenv(key, previous, 1) } else { unsetenv(key) } }
        let harness = try Harness(output: Self.ownedOutput(path))
        var requestTask: Task<Bool, Never>?
        do {
            let thread = try harness.makeThread(title: "Synthetic first command")
            let fixture = try await ModelFreeActiveConversationFixture.start(thread: thread,
                prompt: "Inspect the synthetic project and check its build.", inMemoryStore: harness.store)
            harness.active = fixture
            harness.mountSpecimen(ConversationView(thread: thread, controller: fixture.controller,
                bottomDockHeight: 0, agentBarLayout: .inlineWorkspace)
                .environment(fixture.runtime).environment(fixture.library).environment(harness.store)
                .preferredColorScheme(.dark), title: "Synthetic first command")
            try await Task.sleep(for: .milliseconds(350))
            let runID = try XCTUnwrap(fixture.controller.runControlID(for: thread))
            requestTask = Task { @MainActor in
                await ProjectTerminalApprovalScope.$confined.withValue(true) {
                    await fixture.controller.requestApproval(title: "Run terminal command?", detail: "Synthetic command; no process is started.",
                        scope: .commandExecution, runID: runID, runtime: fixture.runtime)
                }
            }
            for _ in 0..<50 where fixture.controller.pendingApproval == nil { try await Task.sleep(for: .milliseconds(10)) }
            let request = try XCTUnwrap(fixture.controller.pendingApproval)
            XCTAssertTrue(fixture.controller.offersFirstCommandChoice(for: request))
            let window = try XCTUnwrap(harness.window)
            let previousPolicy = NSApp.activationPolicy()
            defer { _ = NSApp.setActivationPolicy(previousPolicy) }
            if previousPolicy != .regular { _ = NSApp.setActivationPolicy(.regular) }
            if !NSRunningApplication.current.isFinishedLaunching { NSApp.finishLaunching() }
            NSApp.activate(ignoringOtherApps: true)
            NSRunningApplication.current.activate(options: [.activateIgnoringOtherApps])
            window.makeKeyAndOrderFront(nil)
            window.makeMain()
            for _ in 0..<50 where !NSApp.isActive || !window.isKeyWindow { try await Task.sleep(for: .milliseconds(20)) }
            XCTAssertTrue(NSApp.isActive, "Native app activation: policy=\(NSApp.activationPolicy().rawValue), launched=\(NSRunningApplication.current.isFinishedLaunching)")
            XCTAssertTrue(window.isKeyWindow); XCTAssertTrue(window.isMainWindow)
            try await harness.capture("item1-first-command-active-dark", width: 1000, dark: true, test: self, height: 900)
            fixture.controller.chooseCommandHandling(.none, for: request)
            _ = await requestTask?.value; requestTask = nil
            try await harness.cleanup(); try harness.finish(failure: nil)
        } catch { requestTask?.cancel(); try await harness.cleanup(); _ = await requestTask?.value; throw error }
    }
}

extension WorkspacePolishUIAcceptanceTests {
    @MainActor
    func testBuild292QueuedMessageSpecimen() async throws {
        let environment = ProcessInfo.processInfo.environment
        guard environment["LLMINI_TEST_HOST"] == "1", let path = environment["LLMINI_BUILD292_SCREENS"] else {
            throw XCTSkip("Isolated queued-message specimen requires opt-in")
        }
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().appendingPathComponent(".local/fixtures")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let key = "LLMINI_NATIVE_DISCLOSURE_WORKSPACE_ROOT", previous = environment[key]
        setenv(key, root.path, 1)
        defer { if let previous { setenv(key, previous, 1) } else { unsetenv(key) } }
        let harness = try Harness(output: Self.ownedOutput(path))
        do {
            let thread = try harness.makeThread(title: "Synthetic project progress")
            let fixture = try await ModelFreeActiveConversationFixture.start(thread: thread,
                prompt: "Inspect the synthetic project and verify its tests.", inMemoryStore: harness.store)
            harness.active = fixture
            let context = try XCTUnwrap(thread.modelContext)
            let pending = QueuedTurn(prompt: "What stage are you at?", disposition: .steerCurrentRun, thread: thread)
            pending.steeringRunID = thread.runRecords.first?.id
            context.insert(pending); try context.save()
            XCTAssertEqual(pending.correctionDeliveryStatus, String(localized: "Will be delivered after the current step"))
            harness.mount(selected: [thread], active: fixture, sidebar: false)
            try await harness.capture("item3-queued-message-dark", width: 1000, dark: true, test: self, height: 900)
            XCTAssertTrue(fixture.controller.canDeliverNow(pending, in: thread))
            try await harness.capture("item13-deliver-now-dark", width: 1000, dark: true, test: self, height: 900)
            try await harness.cleanup(); try harness.finish(failure: nil)
        } catch { try await harness.cleanup(); throw error }
    }
}

extension WorkspacePolishUIAcceptanceTests {
    @MainActor
    func testBuild293InspectorGutterClipSpecimens() async throws {
        let environment = ProcessInfo.processInfo.environment
        guard environment["LLMINI_TEST_HOST"] == "1", let phase = environment["LLMINI_BUILD292_SCREENS"],
              ["u1-before", "u1-after"].contains(phase), let path = environment["LLMINI_WORKSPACE_POLISH_OUTPUT"] else {
            throw XCTSkip("Isolated inspector gutter specimens require opt-in")
        }
        let harness = try Harness(output: Self.ownedOutput(path))
        do {
            try FileManager.default.removeItem(at: harness.document)
            let project = harness.fixture.appendingPathComponent("Tets_1")
            try FileManager.default.moveItem(at: harness.project, to: project)
            for (name, text) in [(".gitignore", ".build/\n"), ("AGENTS.md", "# Project instructions\n\nRead the files before changing this project.\n"),
                ("Package.swift", "// swift-tools-version: 6.2\nimport PackageDescription\nlet package = Package(name: \"Fixture\", targets: [.executableTarget(name: \"Fixture\")])\n")] {
                try text.write(to: project.appendingPathComponent(name), atomically: true, encoding: .utf8)
            }
            XCTAssertEqual(Set(try FileManager.default.contentsOfDirectory(atPath: project.path)), [".gitignore", "AGENTS.md", "Package.swift"])
            for dark in [false, true] {
                for height in [465, 800] as [CGFloat] {
                    harness.mountSpecimen(WorkspaceInspector(rootURL: project, threadKey: "u1",
                        openRequest: .init(path: "AGENTS.md", line: nil, rootPath: project.path, threadKey: "u1"))
                        .environment(\.colorScheme, dark ? .dark : .light), title: "Project inspector")
                    try await harness.capture("\(phase)-inspector-330x\(Int(height))-\(dark ? "dark" : "light")", width: 330, dark: dark, test: self, height: height)
                    let content = try XCTUnwrap(harness.content)
                    let viewer = try XCTUnwrap(try harness.views(in: content).compactMap { $0 as? WorkspaceFileScrollView }.first)
                    let frame = content.convert(viewer.bounds, from: viewer)
                    let header = NSRect(x: frame.minX, y: content.isFlipped ? frame.minY - 35 : frame.maxY,
                                        width: frame.width, height: 35).intersection(content.bounds)
                    func bitmap() throws -> NSBitmapImageRep {
                        let result = try XCTUnwrap(content.bitmapImageRepForCachingDisplay(in: content.bounds))
                        content.cacheDisplay(in: content.bounds, to: result)
                        return result
                    }
                    let before = try bitmap()
                    viewer.isHidden = true
                    content.needsDisplay = true; harness.window?.displayIfNeeded()
                    let hidden = try bitmap()
                    viewer.isHidden = false
                    XCTAssertEqual(content.convert(viewer.bounds, from: viewer), frame, "Hiding the native viewer must not move the header")
                    let scale = CGFloat(before.pixelsWide) / content.bounds.width
                    let top = content.isFlipped ? header.minY : content.bounds.height - header.maxY
                    let xs = max(0, Int(header.minX * scale))..<min(before.pixelsWide, Int(header.maxX * scale))
                    let ys = max(0, Int(top * scale))..<min(before.pixelsHigh, Int((top + header.height) * scale))
                    var differences = 0
                    for y in ys { for x in xs {
                        if before.colorAt(x: x, y: y) != hidden.colorAt(x: x, y: y) { differences += 1 }
                    } }
                    print("BUILD293_GUTTER phase=\(phase) dark=\(dark) height=\(height) viewer=\(frame) ruler=\(String(describing: viewer.verticalRulerView?.frame)) header_changed_pixels=\(differences) root_clips=\(viewer.clipsToBounds)")
                    if phase == "u1-after" { XCTAssertEqual(differences, 0, "Native ruler/text must not draw through the filename header") }
                }
                if phase == "u1-after" {
                    let document = try WorkspaceFileDocument.read(path: "AGENTS.md", policy: WorkspacePathPolicy(rootURL: project))
                    let tabs = WorkspaceDocumentTabs()
                    tabs.open(.init(path: "AGENTS.md", line: nil, rootPath: project.path, threadKey: "u1-tabs"))
                    defer { tabs.closeAll() }
                    for _ in 0..<100 where tabs.tabs.first?.document == nil { try await Task.sleep(for: .milliseconds(10)) }
                    XCTAssertNotNil(tabs.tabs.first?.document)
                    for host in ["tabs", "preview"] {
                        for height in (host == "tabs" ? [80, 800] : [732, 800]) as [CGFloat] {
                            if host == "tabs" {
                                harness.mountSpecimen(WorkspaceDocumentPane(model: tabs, onClose: {})
                                    .environment(\.colorScheme, dark ? .dark : .light), title: "Files")
                            } else {
                                harness.mountSpecimen(WorkspaceLargePreview(document: document, dismiss: {})
                                    .environment(\.colorScheme, dark ? .dark : .light), title: "File preview")
                            }
                            try await harness.capture("\(phase)-\(host)-\(Int(height))-\(dark ? "dark" : "light")",
                                width: host == "tabs" ? 330 : 1000, dark: dark, test: self, height: height)
                            let content = try XCTUnwrap(harness.content)
                            let viewer = try XCTUnwrap(try harness.views(in: content).compactMap { $0 as? WorkspaceFileScrollView }.first)
                            XCTAssertTrue(viewer.clipsToBounds); XCTAssertTrue(viewer.contentView.clipsToBounds)
                            XCTAssertTrue(try XCTUnwrap(viewer.verticalRulerView).clipsToBounds)
                            // The large preview has a deliberate minimum height. Exercise
                            // its native reader's transient tiny layout directly as well.
                            let original = viewer.frame
                            viewer.setFrameSize(NSSize(width: original.width, height: 1)); viewer.tile()
                            for frame in [viewer.contentView.frame, try XCTUnwrap(viewer.verticalRulerView).frame] {
                                XCTAssertGreaterThanOrEqual(frame.height, 0)
                                XCTAssertGreaterThanOrEqual(frame.minY, viewer.bounds.minY)
                                XCTAssertLessThanOrEqual(frame.maxY, viewer.bounds.maxY)
                            }
                            viewer.frame = original; viewer.tile()
                        }
                    }
                }
            }
            try await harness.cleanup(); try harness.finish(failure: nil)
        } catch { try await harness.cleanup(); throw error }
    }
}

extension WorkspacePolishUIAcceptanceTests {
    @MainActor
    func testBuild293SamplingSettingsSpecimensAndReachableControls() async throws {
        let env = ProcessInfo.processInfo.environment
        guard env["LLMINI_TEST_HOST"] == "1", env["LLMINI_BUILD292_SCREENS"] == "sampling",
              let path = env["LLMINI_WORKSPACE_POLISH_OUTPUT"] else {
            throw XCTSkip("Isolated sampling settings specimens require opt-in")
        }
        let harness = try Harness(output: Self.ownedOutput(path))
        func recognized(_ name: String) throws -> String {
            let request = VNRecognizeTextRequest()
            request.recognitionLevel = .accurate
            request.recognitionLanguages = ["en-US"]
            try VNImageRequestHandler(url: harness.output.appendingPathComponent(name + ".png")).perform([request])
            return (request.results ?? []).compactMap { $0.topCandidates(1).first?.string }.joined(separator: " ")
                .lowercased().filter { $0.isLetter || $0.isNumber }
        }
        do {
            let thread = try harness.makeThread(title: "Synthetic sampling controls")
            thread.samplingStyleChoiceStorage = "custom"
            thread.temperature = 0.1234
            for backend in ["mlx", "gguf", "external"] {
                var model = DiscoveredModel(inspection: .init(canonicalURL: harness.fixture.appendingPathComponent("metadata-" + backend),
                    format: backend == "gguf" ? .gguf : .mlxSafetensors, architecture: "fixture", kind: .llm,
                    capabilities: .init(), weightLayout: nil, sizeBytes: 1, incompatibilities: [], preOpensThinking: false,
                    directEntryCount: 0, isModelPackage: true))
                if backend == "external" {
                    model.externalEngine = .init(layout: .init(root: harness.fixture.appendingPathComponent("unused-engine")),
                        description: .init(executable: "unused-python", python: "3", mlx: "1", mlxLM: "1", architectures: []),
                        packageFingerprint: "synthetic", customCodeFile: nil)
                }
                let library = ModelLibrary(rootPaths: [], persistRootPaths: false, scanner: Catalog(model: model))
                await library.scan(); library.selectedModelID = model.id
                harness.runtime.engine._installLoadedMetadataForTesting(model, tokensPerSecond: 1)
                for dark in [false, true] {
                    for agent in [false, true] {
                        thread.agentMode = agent
                        harness.mountSpecimen(ChatSettingsView(thread: thread, isGenerating: false, onOpenAppSettings: nil,
                            initiallyShowsAdvancedParameters: true)
                            .environment(harness.runtime).environment(harness.store).environment(library).environment(harness.personas)
                            .environment(\.colorScheme, dark ? .dark : .light), title: "Chat settings")
                        let name = "sampling-\(backend)-\(agent ? "agent" : "chat")-\(dark ? "dark" : "light")"
                        try await harness.capture(name, width: 700, dark: dark, test: self, height: 752)
                        let content = try XCTUnwrap(harness.content)
                        let views = try harness.views(in: content)
                        let sliders = views.compactMap { $0 as? NSSlider }.sorted {
                            content.convert($0.bounds, from: $0).minY < content.convert($1.bounds, from: $1).minY
                        }
                        XCTAssertEqual(sliders.count, 6, "All six sampling sliders must be native controls")
                        // SwiftUI maps each declared range onto native 0...1.
                        XCTAssertEqual(sliders.map(\.minValue), Array(repeating: 0, count: 6))
                        XCTAssertEqual(sliders.map(\.maxValue), Array(repeating: 1, count: 6))
                        for (slider, value) in zip(sliders, [0.0617, 1, 0, (1 - 0.01) / (2 - 0.01), 0.5, 0.5]) {
                            XCTAssertEqual(slider.doubleValue, value, accuracy: 0.001)
                        }
                        XCTAssertEqual(thread.repetitionPenalty, 1)
                        XCTAssertEqual(ConversationSamplingPresentation(thread: thread, model: model).detail(for: \ChatThread.repetitionPenalty).value, "1")
                        let numbers = views.compactMap { $0 as? NSTextField }.filter(\.isEditable).sorted {
                            content.convert($0.bounds, from: $0).minY < content.convert($1.bounds, from: $1).minY
                        }
                        XCTAssertEqual(numbers.map(\.doubleValue), agent
                            ? [0.1234, 1, 0, 0, 1, 20, 0, 20, 0, 20, -1]
                            : [0.1234, 1, 0, 0, 1, 20, 0, 20, 0, 20, -1, 0],
                            "All six decimals, Top-K, penalty windows, Int64 seed and plain-Chat output limit must be editable")
                        let presence = try XCTUnwrap(sliders.dropFirst(4).first)
                        presence.doubleValue = 0.3125 // -0.75 in the declared -2...2 range.
                        XCTAssertTrue(presence.sendAction(presence.action, to: presence.target))
                        try await Task.sleep(for: .milliseconds(50))
                        XCTAssertEqual(thread.presencePenalty, -0.75, "The real Presence control must persist directly in Custom")
                        XCTAssertEqual(thread.samplingStyleChoiceStorage, "custom")
                        var text = try recognized(name)
                        let scroll = try XCTUnwrap(try harness.views(in: XCTUnwrap(harness.content)).compactMap { $0 as? NSScrollView }.first {
                            ($0.documentView?.bounds.height ?? 0) > $0.bounds.height + 300
                        })
                        let document = try XCTUnwrap(scroll.documentView)
                        let distance = max(0, document.bounds.height - scroll.contentView.bounds.height)
                        for (position, fraction) in [("middle", CGFloat(0.5)), ("bottom", CGFloat(1))] {
                            scroll.contentView.scroll(to: NSPoint(x: 0, y: distance * fraction))
                            scroll.reflectScrolledClipView(scroll.contentView)
                            try await harness.capture(name + "-" + position, width: 700, dark: dark, test: self, height: 752)
                            text += try recognized(name + "-" + position)
                        }
                        for label in ["Temperature", "Top-P", "Top-K", "Min-P", "Repetition", "Repetition window",
                            "Presence", "Presence window", "Frequency", "Frequency window", "Seed"] {
                            XCTAssertTrue(text.contains(label.lowercased().filter(\.isLetter)), "Painted label must be readable: " + label)
                        }
                        XCTAssertEqual(text.contains("maxtokens"), !agent)
                        XCTAssertTrue(text.contains("temperature01234"), "The visible Used line must retain the control’s full precision")
                        if !agent { XCTAssertTrue(text.contains("0uses4096"), "The output-limit sentinel must explain its effective value beside the field") }
                        thread.presencePenalty = 0

                    }
                }
            }
            for dark in [false, true] {
                harness.mountSpecimen(SettingsView(initialSection: .performance)
                    .environment(harness.runtime).environment(harness.library).environment(harness.skills).environment(harness.personas)
                    .environment(\.colorScheme, dark ? .dark : .light), title: "Settings")
                try await harness.capture("sampling-app-settings-\(dark ? "dark" : "light")", width: 1000, dark: dark, test: self)
                let fields = try harness.views(in: XCTUnwrap(harness.content)).compactMap { $0 as? NSSlider }
                XCTAssertTrue(fields.isEmpty, "App Performance settings must have no sampling slider")
                let numbers = try harness.views(in: XCTUnwrap(harness.content)).compactMap { $0 as? NSTextField }.filter(\.isEditable)
                // Search plus GGUF context; no sampling number field remains.
                XCTAssertEqual(numbers.count, 2)
            }
            try await harness.cleanup(); try harness.finish(failure: nil)
        } catch { try await harness.cleanup(); throw error }
    }
}

extension WorkspacePolishUIAcceptanceTests {
    @MainActor
    func testBuild293ReasoningControlsShowExistingAgentLimitsAndPreserveBinaryAndEffortRoutes() async throws {
        let env = ProcessInfo.processInfo.environment
        guard env["LLMINI_TEST_HOST"] == "1", env["LLMINI_BUILD292_SCREENS"] == "thinking-t",
              let path = env["LLMINI_WORKSPACE_POLISH_OUTPUT"] else {
            throw XCTSkip("Isolated reasoning control specimens require opt-in")
        }
        let harness = try Harness(output: Self.ownedOutput(path))
        do {
            let thread = try harness.makeThread(title: "Thinking controls")
            for state in ["mlx-medium", "mlx-xhigh", "mlx-off", "gguf-medium", "gguf-xhigh", "plain-chat", "native-effort", "cold"] {
                await harness.runtime.engine.unload()
                let gguf = state.hasPrefix("gguf"), effort = state == "native-effort"
                let model = DiscoveredModel(name: "Reasoning controls fixture", inspection: .init(
                    canonicalURL: harness.fixture.appendingPathComponent("metadata-" + state),
                    format: gguf ? .gguf : .mlxSafetensors, architecture: "fixture", kind: .llm,
                    capabilities: .init(toolCalling: .declared, thinkingControl: .declared,
                        reasoningEffortControl: effort ? .declared : .unavailable,
                        reasoningStrengths: effort ? ReasoningStrength.allCases : []),
                    weightLayout: nil, sizeBytes: 1, incompatibilities: [], preOpensThinking: false,
                    directEntryCount: 0, isModelPackage: true))
                let library = ModelLibrary(rootPaths: [], persistRootPaths: false, scanner: Catalog(model: model))
                await library.scan(); library.selectedModelID = model.id
                let loaded = state == "cold" ? DiscoveredModel(name: "Other loaded fixture", inspection: .init(
                    canonicalURL: harness.fixture.appendingPathComponent("other-loaded-model"), format: .mlxSafetensors,
                    architecture: "fixture", kind: .llm, capabilities: .init(thinkingControl: .declared), weightLayout: nil,
                    sizeBytes: 1, incompatibilities: [], preOpensThinking: false, directEntryCount: 0, isModelPackage: true)) : model
                harness.runtime.engine._installLoadedMetadataForTesting(loaded, tokensPerSecond: 1, simulatesLoadedContainer: true)
                if gguf { harness.runtime.engine._installGGUFTestingRuntime { _, _, _, _ in AsyncThrowingStream { $0.finish() } } }
                thread.agentMode = state != "plain-chat"
                thread.reasoningStrength = state.hasSuffix("xhigh") ? .xhigh : .medium
                if state == "mlx-off" { ConversationReasoningSettings.setEnabled(false, on: thread) }
                let original = thread.reasoningStrengthStorage
                for dark in [false, true] {
                    harness.mountSpecimen(VStack(alignment: .leading, spacing: 16) {
                        Text("Thinking").font(LLMiniType.section)
                        ReasoningMenuContent(thread: thread, isGenerating: false)
                    }.padding(24).frame(maxHeight: .infinity, alignment: .top)
                        .environment(harness.runtime).environment(harness.store).environment(library)
                        .environment(\.colorScheme, dark ? .dark : .light), title: "Thinking")
                    let name = "t-thinking-\(state)-\(dark ? "dark" : "light")"
                    try await harness.capture(name, width: 700, dark: dark, test: self, height: 360)
                    let request = VNRecognizeTextRequest(); request.recognitionLevel = .accurate; request.recognitionLanguages = ["en-US"]
                    try VNImageRequestHandler(url: harness.output.appendingPathComponent(name + ".png")).perform([request])
                    let text = (request.results ?? []).compactMap { $0.topCandidates(1).first?.string }
                        .joined(separator: " ").lowercased().filter { $0.isLetter || $0.isNumber }
                    if state.hasSuffix("medium") {
                        XCTAssertTrue(text.contains("medium")); XCTAssertTrue(text.contains("upto8192tokensperstep"), text)
                        XCTAssertEqual(text.components(separatedBy: "medium").count - 1, 1, "The picker owns the level; the caption owns only its limit")
                    } else if state.hasSuffix("xhigh") {
                        XCTAssertTrue(text.contains("extrahigh")); XCTAssertTrue(text.contains("nolimit"), text)
                    } else {
                        XCTAssertFalse(text.contains("tokensperstep")); XCTAssertFalse(text.contains("nolimit"))
                    }
                    if state == "plain-chat" { XCTAssertTrue(text.contains("letthemodelreasonbeforeanswering")) }
                    if state == "cold" {
                        // At this small caption size Vision reads model's final
                        // l as r in the retained light PNG. Preserve the phrase check.
                        XCTAssertTrue(text.replacingOccurrences(of: "selectedmoder", with: "selectedmodel")
                            .contains("loadtheselectedmodeltoadjustitsreasoning"), text)
                    }
                    XCTAssertEqual(thread.reasoningStrengthStorage, original, "Merely viewing a reasoning control cannot change its level")
                }
            }
            try await harness.cleanup(); try harness.finish(failure: nil)
        } catch { try await harness.cleanup(); throw error }
    }

    @MainActor
    func testBuild293PerformanceSectionsSeparateAppContextFromNewChatDefaults() async throws {
        let env = ProcessInfo.processInfo.environment
        guard env["LLMINI_TEST_HOST"] == "1", env["LLMINI_BUILD292_SCREENS"] == "settings-s2",
              let path = env["LLMINI_WORKSPACE_POLISH_OUTPUT"] else {
            throw XCTSkip("Isolated Performance section specimens require opt-in")
        }
        let harness = try Harness(output: Self.ownedOutput(path))
        do {
            for dark in [false, true] {
                harness.mountSpecimen(SettingsView(initialSection: .performance)
                    .environment(harness.runtime).environment(harness.library).environment(harness.skills).environment(harness.personas)
                    .environment(\.colorScheme, dark ? .dark : .light), title: "Settings")
                let name = "s2-performance-\(dark ? "dark" : "light")"
                try await harness.capture(name, width: 1000, dark: dark, test: self)
                let request = VNRecognizeTextRequest(); request.recognitionLevel = .accurate; request.recognitionLanguages = ["en-US"]
                try VNImageRequestHandler(url: harness.output.appendingPathComponent(name + ".png")).perform([request])
                let rows = (request.results ?? []).compactMap { row -> (String, CGRect)? in
                    row.topCandidates(1).first.map { ($0.string.lowercased().filter(\.isLetter), row.boundingBox) }
                }
                let context = try XCTUnwrap(rows.first { $0.0 == "context" })
                let gguf = try XCTUnwrap(rows.first { $0.0 == "ggufcontext" })
                let defaults = try XCTUnwrap(rows.first { $0.0 == "newchatdefaults" })
                let history = try XCTUnwrap(rows.first { $0.0 == "historylimit" })
                let cacheRows = rows.filter { $0.0 == "kvcachemode" }
                XCTAssertEqual(cacheRows.count, 1, "The row and its picker must paint the KV-cache title only once")
                let cache = try XCTUnwrap(cacheRows.first)
                XCTAssertGreaterThan(context.1.midY, gguf.1.midY)
                XCTAssertGreaterThan(gguf.1.midY, defaults.1.midY, "App-level GGUF context must be outside and before the new-chat section")
                XCTAssertGreaterThan(defaults.1.midY, history.1.midY)
                XCTAssertGreaterThan(history.1.midY, cache.1.midY)
            }
            try await harness.cleanup(); try harness.finish(failure: nil)
        } catch { try await harness.cleanup(); throw error }
    }
    @MainActor
    func testBuild293SkillsFolderSettingsSpecimens() async throws {
        let env = ProcessInfo.processInfo.environment
        guard env["LLMINI_TEST_HOST"] == "1", env["LLMINI_BUILD292_SCREENS"] == "skills7",
              let path = env["LLMINI_WORKSPACE_POLISH_OUTPUT"] else { throw XCTSkip("Isolated skills folder specimens require opt-in") }
        let harness = try Harness(output: Self.ownedOutput(path))
        do {
            let old = harness.project.appendingPathComponent("Original library"), selected = harness.project.appendingPathComponent("Shared skills")
            try FileManager.default.createDirectory(at: old, withIntermediateDirectories: true)
            try FileManager.default.createDirectory(at: selected.appendingPathComponent("Owner Notes"), withIntermediateDirectories: true)
            try Data("Reusable project instructions and local reference files.".utf8).write(to: selected.appendingPathComponent("Owner Notes/SKILL.md"))
            for name in ["Python guide", "Unavailable guide"] {
                try FileManager.default.createDirectory(at: selected.appendingPathComponent(name), withIntermediateDirectories: true)
            }
            try Data("# Modern Python\nRetain the renamed document.".utf8).write(to: selected.appendingPathComponent("Python guide/python-modern-2026-SKILL.md"))
            try Data("These notes are not a skill document.".utf8).write(to: selected.appendingPathComponent("Unavailable guide/notes.md"))
            let skills = AppSkillLibrary(rootURL: old, locationStore: SkillLibraryLocationStore(directoryURL: harness.project.appendingPathComponent("Skill location")))
            _ = try skills.install(document: "---\nname: swift-review\ndescription: Review Swift changes\n---\nRead the changed files and check their API use.")
            try await skills.moveLibrary(to: selected)
            XCTAssertEqual(skills.unavailableSkills.map(\.name), ["Unavailable guide"])
            XCTAssertEqual(skills.skills.first { $0.name == "Python guide" }?.sourceFilename, "python-modern-2026-SKILL.md")
            for dark in [false, true] {
                harness.mountSpecimen(SettingsView(initialSection: .skills)
                    .environment(harness.runtime).environment(harness.library).environment(skills).environment(harness.personas)
                    .environment(\.colorScheme, dark ? .dark : .light), title: "Settings")
                let name = "item7-skills-folder-\(dark ? "dark" : "light")"
                try await harness.capture(name, width: 1000, dark: dark, test: self)
                let request = VNRecognizeTextRequest(); request.recognitionLevel = .accurate; request.recognitionLanguages = ["en-US"]
                try VNImageRequestHandler(url: harness.output.appendingPathComponent(name + ".png")).perform([request])
                let text = (request.results ?? []).compactMap { $0.topCandidates(1).first?.string }.joined(separator: " ").lowercased()
                XCTAssertTrue(text.contains("skills folder"), text)
                XCTAssertTrue(text.contains("change"), text)
                XCTAssertTrue(text.contains("show in finder"), text)
                XCTAssertTrue(text.contains("owner notes"), text)
                if let scroll = try harness.views(in: XCTUnwrap(harness.content)).compactMap({ $0 as? NSScrollView }).first,
                   let document = scroll.documentView {
                    scroll.contentView.scroll(to: NSPoint(x: 0, y: max(0, document.bounds.height - scroll.contentView.bounds.height)))
                    scroll.reflectScrolledClipView(scroll.contentView)
                }
                try await harness.capture("s-unavailable-and-fallback-\(dark ? "dark" : "light")", width: 1000, dark: dark, test: self)
            }
            try await harness.cleanup(); try harness.finish(failure: nil)
        } catch { try await harness.cleanup(); throw error }
    }

    @MainActor
    func testBuild293ChosenOwnerFolderShowsAllBundledGuidesAfterReconciliation() async throws {
        let env = ProcessInfo.processInfo.environment
        guard env["LLMINI_TEST_HOST"] == "1", env["LLMINI_BUILD292_SCREENS"] == "skills-k2",
              let path = env["LLMINI_WORKSPACE_POLISH_OUTPUT"] else { throw XCTSkip("Isolated owner skills and guides specimens require opt-in") }
        let harness = try Harness(output: Self.ownedOutput(path))
        do {
            let fixture = try Build293OwnerSkillFolderFixture(root: harness.project.appendingPathComponent("Reviewed skill folders"))
            let skills = fixture.library
            try await skills.moveLibrary(to: fixture.ownerRoot)
            XCTAssertEqual(skills.skills.filter(\.isBundled).count, 6)
            for guide in AgentLanguageGuide.allCases {
                let installed = try XCTUnwrap(skills.skills.first { $0.id == guide.id })
                XCTAssertTrue(installed.isBundled)
                let folder = skills.directoryURL(for: guide.id)
                XCTAssertEqual(folder.deletingLastPathComponent().path, skills.rootURL.path)
                XCTAssertEqual(folder.lastPathComponent, guide.skillName)
                XCTAssertTrue(FileManager.default.fileExists(atPath: folder.appendingPathComponent("SKILL.md").path))
                XCTAssertFalse(FileManager.default.fileExists(atPath: fixture.appRoot.appendingPathComponent(guide.skillName + "/SKILL.md").path))
            }
            for dark in [false, true] {
                harness.mountSpecimen(SettingsView(initialSection: .skills)
                    .environment(harness.runtime).environment(harness.library).environment(skills).environment(harness.personas)
                    .environment(\.colorScheme, dark ? .dark : .light), title: "Settings")
                let prefix = "k2-owner-skills-and-guides-\(dark ? "dark" : "light")"
                try await harness.capture(prefix + "-top", width: 1000, dark: dark, test: self)
                let scroll = try XCTUnwrap(try harness.views(in: XCTUnwrap(harness.content)).compactMap { $0 as? NSScrollView }.first {
                    ($0.documentView?.bounds.height ?? 0) > $0.bounds.height + 200
                })
                let document = try XCTUnwrap(scroll.documentView)
                let distance = max(0, document.bounds.height - scroll.contentView.bounds.height)
                var names = [prefix + "-top"]
                for (position, fraction) in [("upper", CGFloat(0.33)), ("lower", CGFloat(0.66)), ("bottom", CGFloat(1))] {
                    scroll.contentView.scroll(to: NSPoint(x: 0, y: distance * fraction))
                    scroll.reflectScrolledClipView(scroll.contentView)
                    let name = prefix + "-" + position
                    try await harness.capture(name, width: 1000, dark: dark, test: self)
                    names.append(name)
                }
                var recognized = ""
                for name in names {
                    let request = VNRecognizeTextRequest(); request.recognitionLevel = .accurate; request.recognitionLanguages = ["en-US"]
                    request.customWords = ["Swift", "UI", "SwiftUI"] + AgentLanguageGuide.allCases.map(\.title)
                    try VNImageRequestHandler(url: harness.output.appendingPathComponent(name + ".png")).perform([request])
                    recognized += (request.results ?? []).compactMap { $0.topCandidates(1).first?.string }.joined(separator: " ") + " "
                }
                // Vision reads the visually identical I in UI as lowercase l.
                // Normalize that observed OCR ambiguity, preserving every row check.
                let text = recognized.lowercased().filter { $0.isLetter || $0.isNumber }
                    .replacingOccurrences(of: "swiftul", with: "swiftui")
                for title in AgentLanguageGuide.allCases.map(\.title) + ["blender-mcp", "chrome-news", "safari-news", "davinci-mcp", "Swift & Swift UI help"] {
                    XCTAssertTrue(text.contains(title.lowercased().filter { $0.isLetter || $0.isNumber }), "Every real row must be visible across native scroll specimens: " + title)
                }
                XCTAssertTrue(text.contains("anothercopyofblendermcpwaskeptintheskillsfolder"), "The retained differing copy must be explained separately from active skills")
                XCTAssertFalse(text.contains("olderblendermcp"), "Transaction filenames belong in Finder, not the notice")
            }
            try await harness.cleanup(); try harness.finish(failure: nil)
        } catch { try await harness.cleanup(); throw error }
    }

}

extension WorkspacePolishUIAcceptanceTests {
    @MainActor
    func testBuild293IntroductionEveryPageEnglishRussianLightDarkAndSkipAccessibility() async throws {
        let env = ProcessInfo.processInfo.environment
        guard env["LLMINI_TEST_HOST"] == "1", env["LLMINI_BUILD292_SCREENS"] == "introduction",
              let path = env["LLMINI_WORKSPACE_POLISH_OUTPUT"] else { throw XCTSkip("Isolated introduction specimens require opt-in") }
        let harness = try Harness(output: Self.ownedOutput(path))
        NSApp.accessibilitySetValue(true, forAttribute: NSAccessibility.Attribute(rawValue: "AXManualAccessibility"))
        NSApp.accessibilitySetValue(true, forAttribute: NSAccessibility.Attribute(rawValue: "AXEnhancedUserInterface"))
        defer {
            NSApp.accessibilitySetValue(false, forAttribute: NSAccessibility.Attribute(rawValue: "AXManualAccessibility"))
            NSApp.accessibilitySetValue(false, forAttribute: NSAccessibility.Attribute(rawValue: "AXEnhancedUserInterface"))
        }
        do {
            let languages = env["LLMINI_INTRODUCTION_LANGUAGES"]?.split(separator: ",").map(String.init) ?? ["en", "ru"]
            for language in languages {
                for dark in [false, true] {
                    // A page whose text does not fit pushes the dots and buttons down.
                    var bottomRow: (dots: NSRect, next: CGFloat)?
                    for page in IntroductionPage.all {
                        var skipped = false
                        harness.mountSpecimen(IntroductionView(language: language,
                            memory: .init(installedRAM: ProcessInfo.processInfo.physicalMemory, modelName: "Fixture 4 GB", modelBytes: 4_000_000_000),
                            initialPage: page.id, openSettings: { _ in }, finish: { skipped = true })
                            .environment(\.colorScheme, dark ? .dark : .light)
                            .environment(\.inspectsConversationGeometry, true), title: "Introduction")
                        if !NSRunningApplication.current.isFinishedLaunching { NSApp.finishLaunching() }
                        NSApp.accessibilitySetValue(true, forAttribute: NSAccessibility.Attribute(rawValue: "AXManualAccessibility"))
                        NSApp.accessibilitySetValue(true, forAttribute: NSAccessibility.Attribute(rawValue: "AXEnhancedUserInterface"))
                        if env["LLMINI_NATIVE_OFFSCREEN"] != "1" {
                            NSApp.activate(ignoringOtherApps: true)
                            harness.window?.makeKeyAndOrderFront(nil)
                        }
                        let name = "intro-\(page.id + 1)-\(language)-\(dark ? "dark" : "light")"
                        try await harness.capture(name, width: 620, dark: dark, test: self, height: 632)
                        let illustration = try harness.views(in: XCTUnwrap(harness.content)).filter {
                            $0.identifier?.rawValue == "conversation.geometry.introduction-illustration"
                        }
                        XCTAssertEqual(illustration.count, 1)
                        XCTAssertGreaterThan(try XCTUnwrap(illustration.first).bounds.height, 100)
                        XCTAssertLessThanOrEqual(try XCTUnwrap(illustration.first).bounds.width, 556)
                        let nodes = introductionNodes(try XCTUnwrap(harness.content))
                        let dump = nodes.map { "\(type(of: $0.object)) | \($0.identifier ?? "-") | \($0.label ?? "-") | \($0.diagnostics)" }.joined(separator: "\n")
                        try Data(dump.utf8).write(to: harness.output.appendingPathComponent(name + "-ax.txt"))
                        let window = try XCTUnwrap(harness.window).frame
                        let dots = try XCTUnwrap(nodes.first { $0.identifier == "introduction.progress" }?.frame, name)
                            .offsetBy(dx: -window.minX, dy: -window.minY)
                        let next = try XCTUnwrap(nodes.first { $0.identifier == "introduction.next" }?.frame, name).minY - window.minY
                        XCTAssertGreaterThanOrEqual(next, 16, name + ": the buttons left the 600-point panel")
                        if let bottomRow {
                            XCTAssertEqual(dots, bottomRow.dots, name + ": the page text pushed the dots down")
                            XCTAssertEqual(next, bottomRow.next, accuracy: 0.5, name + ": the page text pushed the buttons down")
                        } else { bottomRow = (dots, next) }
                        let skip = try XCTUnwrap(nodes.first { $0.identifier == "introduction.skip" })
                        XCTAssertEqual(skip.label, IntroductionCopy.text("Skip", language: language))
                        XCTAssertEqual(try XCTUnwrap(nodes.first { $0.identifier == "introduction.progress" }).label,
                            IntroductionCopy.format("Page %d of %d", language: language, page.id + 1, 11))
                        XCTAssertTrue(skip.press()); XCTAssertTrue(skipped)
                        let title = IntroductionCopy.text(page.title, language: language)
                        XCTAssertEqual(try XCTUnwrap(nodes.first { $0.identifier == "introduction.title" }).label, title)
                        let request = VNRecognizeTextRequest(); request.recognitionLevel = .accurate
                        // Vision cannot read every app language; AX above still checks the exact title.
                        guard let recognition = try request.supportedRecognitionLanguages().first(where: {
                            $0 == language || $0.hasPrefix(language + "-") }) else { continue }
                        request.recognitionLanguages = [recognition, "en-US"]
                        try VNImageRequestHandler(url: harness.output.appendingPathComponent(name + ".png")).perform([request])
                        let recognized = (request.results ?? []).compactMap { $0.topCandidates(1).first?.string }.joined(separator: " ")
                        // Typography may split words; compare visible letters.
                        func visibleLetters(_ value: String) -> String {
                            // Russian OCR maps the Latin MCP/Mac glyphs to their
                            // identical Cyrillic forms. AX still checks the exact title.
                            value.lowercased().replacingOccurrences(of: "мср", with: "mcp")
                                .replacingOccurrences(of: "мас", with: "mac").filter(\.isLetter)
                        }
                        XCTAssertTrue(visibleLetters(recognized).contains(visibleLetters(title)), "Missing page title: " + recognized)
                        if page.id == 1 {
                            let expected = String(format: IntroductionCopy.ui("Step %d of %d", language: language), 2, 3)
                            XCTAssertTrue(recognized.lowercased().filter { $0.isLetter || $0.isNumber }
                                .contains(expected.lowercased().filter { $0.isLetter || $0.isNumber }),
                                "The illustration must number the current step: " + recognized)
                        }
                    }
                }
            }
            // Exercise production navigation, including disabled first Back.
            harness.mountSpecimen(IntroductionView(language: "en", memory: .live(model: nil),
                openSettings: { _ in }, finish: {}), title: "Navigation")
            try await Task.sleep(for: .milliseconds(100))
            var nodes = introductionNodes(try XCTUnwrap(harness.content))
            XCTAssertFalse(try XCTUnwrap(nodes.first { $0.identifier == "introduction.back" }).enabled)
            XCTAssertTrue(try XCTUnwrap(nodes.first { $0.identifier == "introduction.next" }).press())
            try await Task.sleep(for: .milliseconds(100))
            nodes = introductionNodes(try XCTUnwrap(harness.content))
            XCTAssertEqual(nodes.first { $0.identifier == "introduction.progress" }?.label, "Page 2 of 11")
            XCTAssertTrue(try XCTUnwrap(nodes.first { $0.identifier == "introduction.back" }).press())
            try await Task.sleep(for: .milliseconds(100))
            XCTAssertEqual(introductionNodes(try XCTUnwrap(harness.content)).first { $0.identifier == "introduction.progress" }?.label, "Page 1 of 11")
            try await harness.cleanup(); try harness.finish(failure: nil)
        } catch { try await harness.cleanup(); throw error }
    }

    private struct IntroductionAXNode {
        let object: NSObject
        var modern: (any NSAccessibilityProtocol)? { object as? any NSAccessibilityProtocol }
        func attribute(_ key: NSAccessibility.Attribute) -> Any? {
            guard object.accessibilityAttributeNames().contains(key) else { return nil }
            return object.accessibilityAttributeValue(key)
        }
        // SwiftUI proxies expose individual public getters without adopting the
        // entire required NSAccessibilityProtocol. Legacy attributes alone omit
        // their names. Read only these documented object-returning selectors.
        func getter(_ name: String) -> Any? {
            let selector = NSSelectorFromString(name)
            guard object.responds(to: selector) else { return nil }
            return object.perform(selector)?.takeUnretainedValue()
        }
        func boolean(_ name: String) -> Bool? {
            let selector = NSSelectorFromString(name)
            guard object.responds(to: selector), let implementation = object.method(for: selector) else { return nil }
            typealias Getter = @convention(c) (AnyObject, Selector) -> Bool
            return unsafeBitCast(implementation, to: Getter.self)(object, selector)
        }
        var identifier: String? { modern?.accessibilityIdentifier() ?? getter("accessibilityIdentifier") as? String ?? attribute(.identifier) as? String }
        var label: String? { modern?.accessibilityLabel() ?? getter("accessibilityLabel") as? String ?? attribute(.description) as? String ?? attribute(.title) as? String }
        var frame: NSRect? {
            if let modern { return modern.accessibilityFrame() }
            let selector = NSSelectorFromString("accessibilityFrame")
            guard object.responds(to: selector), let implementation = object.method(for: selector) else { return nil }
            typealias Getter = @convention(c) (AnyObject, Selector) -> NSRect
            return unsafeBitCast(implementation, to: Getter.self)(object, selector)
        }
        var enabled: Bool { modern?.isAccessibilityEnabled() ?? boolean("isAccessibilityEnabled") ?? (attribute(.enabled) as? NSNumber)?.boolValue ?? false }
        var children: [Any] { modern?.accessibilityChildren() ?? getter("accessibilityChildren") as? [Any] ?? attribute(.children) as? [Any] ?? [] }
        var diagnostics: String {
            let selectors = ["accessibilityIdentifier", "accessibilityLabel", "accessibilityChildren", "accessibilityPerformPress"].map {
                "\($0)=\(object.responds(to: NSSelectorFromString($0)))"
            }.joined(separator: ",")
            return "modern=\(modern != nil) \(selectors) attributes=\(object.accessibilityAttributeNames().map(\.rawValue))"
        }
        func press() -> Bool {
            if let modern { return modern.accessibilityPerformPress() }
            if let result = boolean("accessibilityPerformPress") { return result }
            guard object.accessibilityActionNames().contains(.press) else { return false }
            object.accessibilityPerformAction(.press); return true
        }
    }
    private func introductionNodes(_ host: NSView) -> [IntroductionAXNode] {
        var pending: [Any] = [host], seen = Set<ObjectIdentifier>(), result: [IntroductionAXNode] = []
        while !pending.isEmpty, result.count < 10_000 {
            guard let object = pending.removeLast() as? NSObject, seen.insert(ObjectIdentifier(object)).inserted else { continue }
            let node = IntroductionAXNode(object: object); result.append(node); pending += node.children
            if let view = object as? NSView { pending += view.subviews }
        }
        return result
    }
}

extension WorkspacePolishUIAcceptanceTests {
    @MainActor
    func testBuild293KeptSkillCopyFinderActionRevealsThePreservedFixture() async throws {
        let env = ProcessInfo.processInfo.environment
        guard env["LLMINI_TEST_HOST"] == "1", env["LLMINI_BUILD292_SCREENS"] == "skills-k2",
              let path = env["LLMINI_WORKSPACE_POLISH_OUTPUT"] else { throw XCTSkip("Isolated kept-copy action requires opt-in") }
        let harness = try Harness(output: Self.ownedOutput(path))
        do {
            let fixture = try Build293OwnerSkillFolderFixture(root: harness.project.appendingPathComponent("Kept copies"))
            try await fixture.library.moveLibrary(to: fixture.ownerRoot)
            let copy = try XCTUnwrap(fixture.library.keptCopies.first)
            let url = fixture.library.rootURL.appendingPathComponent(copy.relativePath)
            var revealed: URL?
            harness.mountSpecimen(KeptSkillCopyNotice(name: copy.name, copyURL: url, reveal: { revealed = $0 })
                .padding(24), title: "Preserved copy")
            if !NSRunningApplication.current.isFinishedLaunching { NSApp.finishLaunching() }
            NSApp.accessibilitySetValue(true, forAttribute: NSAccessibility.Attribute(rawValue: "AXManualAccessibility"))
            NSApp.accessibilitySetValue(true, forAttribute: NSAccessibility.Attribute(rawValue: "AXEnhancedUserInterface"))
            defer {
                NSApp.accessibilitySetValue(false, forAttribute: NSAccessibility.Attribute(rawValue: "AXManualAccessibility"))
                NSApp.accessibilitySetValue(false, forAttribute: NSAccessibility.Attribute(rawValue: "AXEnhancedUserInterface"))
            }
            NSApp.activate(ignoringOtherApps: true); harness.window?.makeKeyAndOrderFront(nil)
            try await harness.capture("n5-kept-copy-action-light", width: 700, dark: false, test: self, height: 240)
            let nodes = introductionNodes(try XCTUnwrap(harness.content))
            let dump = nodes.map { "\($0.identifier ?? "-") | \($0.label ?? "-") | \($0.diagnostics)" }.joined(separator: "\n")
            try Data(dump.utf8).write(to: harness.output.appendingPathComponent("n5-action-ax.txt"))
            let button = try XCTUnwrap(nodes.first {
                $0.identifier == "settings.skills.keptCopy.reveal"
            })
            XCTAssertEqual(button.label, String(localized: "Show in Finder"))
            XCTAssertTrue(button.press()); XCTAssertEqual(revealed, url)
            XCTAssertEqual(try Data(contentsOf: XCTUnwrap(revealed).appendingPathComponent("SKILL.md")), fixture.oldBlender)
            try await harness.cleanup(); try harness.finish(failure: nil)
        } catch { try await harness.cleanup(); throw error }
    }
}

extension WorkspacePolishUIAcceptanceTests {
    @MainActor
    func testBuild293SkillsFolderPathUsesHomeAbbreviationAndFullHelpWithoutOpeningFolders() async throws {
        let env = ProcessInfo.processInfo.environment
        guard env["LLMINI_TEST_HOST"] == "1", env["LLMINI_BUILD292_SCREENS"] == "skills-path",
              let path = env["LLMINI_WORKSPACE_POLISH_OUTPUT"] else { throw XCTSkip("Isolated skills path specimens require opt-in") }
        let harness = try Harness(output: Self.ownedOutput(path))
        do {
            if !NSRunningApplication.current.isFinishedLaunching { NSApp.finishLaunching() }
            NSApp.accessibilitySetValue(true, forAttribute: NSAccessibility.Attribute(rawValue: "AXManualAccessibility"))
            NSApp.accessibilitySetValue(true, forAttribute: NSAccessibility.Attribute(rawValue: "AXEnhancedUserInterface"))
            defer {
                NSApp.accessibilitySetValue(false, forAttribute: NSAccessibility.Attribute(rawValue: "AXManualAccessibility"))
                NSApp.accessibilitySetValue(false, forAttribute: NSAccessibility.Attribute(rawValue: "AXEnhancedUserInterface"))
            }
            // These are presentation-only URLs. No directory is resolved,
            // created or read at either location.
            let home = URL(fileURLWithPath: NSHomeDirectory()).appendingPathComponent("Developer/Fixture skills")
            let outside = URL(fileURLWithPath: "/Volumes/Fixture skills")
            for (label, url, expected) in [("home", home, "~/Developer/Fixture skills"), ("outside", outside, outside.path)] {
                for dark in [false, true] {
                    harness.mountSpecimen(SkillsFolderLocationLabel(url: url).padding(24)
                        .environment(\.colorScheme, dark ? .dark : .light), title: "Skills folder")
                    NSApp.activate(ignoringOtherApps: true); harness.window?.makeKeyAndOrderFront(nil)
                    let name = "n7-path-\(label)-\(dark ? "dark" : "light")"
                    try await harness.capture(name, width: 700, dark: dark, test: self, height: 240)
                    let node = try XCTUnwrap(introductionNodes(try XCTUnwrap(harness.content)).first {
                        $0.identifier == "settings.skills.path"
                    })
                    let caption = node.label ?? node.getter("accessibilityValue") as? String
                    XCTAssertEqual(caption, String(localized: "Skills folder: \(expected)"))
                    let help = node.getter("accessibilityHelp") as? String ?? node.attribute(.help) as? String
                    XCTAssertEqual(help, url.path)
                }
            }
            try await harness.cleanup(); try harness.finish(failure: nil)
        } catch { try await harness.cleanup(); throw error }
    }
}

private final class AppUpdateSpecimenProtocol: URLProtocol, @unchecked Sendable {
    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }
    override func startLoading() {
        do {
            let root = "https://github.com/Fixture/Specimens/releases/download/v293/"
            let manifest = try JSONEncoder().encode(AppUpdateCatalog.Manifest(schema: 1, build: "293", asset: "fixture.zip", size: 10))
            let data: Data
            if request.url?.lastPathComponent == "latest" {
                let assets = [("update.json", manifest.count), ("fixture.zip", 10), ("fixture.zip.sig", 89)].map {
                    ["name": $0.0, "size": $0.1, "browser_download_url": root + $0.0] as [String: Any]
                }
                data = try JSONSerialization.data(withJSONObject: ["tag_name": "v293", "body": "A small fixture release with local improvements.", "draft": false, "prerelease": false, "assets": assets])
            } else { data = manifest }
            let response = HTTPURLResponse(url: request.url!, statusCode: 200, httpVersion: "HTTP/1.1", headerFields: ["Content-Length": String(data.count)])!
            client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
            client?.urlProtocol(self, didLoad: data); client?.urlProtocolDidFinishLoading(self)
        } catch { client?.urlProtocol(self, didFailWithError: error) }
    }
    override func stopLoading() {}
}

extension WorkspacePolishUIAcceptanceTests {
    @MainActor func testBuild293UpdateBannerAndSettingsUseQuietNativeControls() async throws {
        let env = ProcessInfo.processInfo.environment
        guard env["LLMINI_TEST_HOST"] == "1", env["LLMINI_BUILD292_SCREENS"] == "updates9", let path = env["LLMINI_WORKSPACE_POLISH_OUTPUT"] else { throw XCTSkip("Isolated updater specimens require opt-in") }
        let harness = try Harness(output: Self.ownedOutput(path))
        do {
            let network = AppUpdateNetwork { delegate in
                let configuration = URLSessionConfiguration.ephemeral; configuration.protocolClasses = [AppUpdateSpecimenProtocol.self]
                configuration.httpCookieStorage = nil; configuration.urlCredentialStorage = nil; configuration.urlCache = nil
                let queue = OperationQueue(); queue.maxConcurrentOperationCount = 1
                return URLSession(configuration: configuration, delegate: delegate, delegateQueue: queue)
            }
            let updates = AppUpdates(configuration: .init(policy: try .init(owner: "Fixture", repository: "Specimens", build: "292"), publicKey: nil,
                build: "292", bundleIdentifier: "com.llmini.update.specimen", bundleURL: harness.fixture.appendingPathComponent("never-launched.app")),
                defaults: MemoryOnlyTestDefaults(), network: network)
            await updates.check(manual: true); XCTAssertEqual(updates.available?.build, "293")
            var installs = 0
            updates.installation = { _ in installs += 1 }
            updates.hasActiveWork = { true }
            if !NSRunningApplication.current.isFinishedLaunching { NSApp.finishLaunching() }
            defer { NSApp.accessibilitySetValue(false, forAttribute: NSAccessibility.Attribute(rawValue: "AXManualAccessibility")); NSApp.accessibilitySetValue(false, forAttribute: NSAccessibility.Attribute(rawValue: "AXEnhancedUserInterface")) }
            for dark in [false, true] {
                harness.mountSpecimen(AppUpdateBanner(updates: updates).frame(maxHeight: .infinity, alignment: .top), title: "Update available")
                NSApp.accessibilitySetValue(true, forAttribute: NSAccessibility.Attribute(rawValue: "AXManualAccessibility"))
                NSApp.accessibilitySetValue(true, forAttribute: NSAccessibility.Attribute(rawValue: "AXEnhancedUserInterface"))
                NSApp.activate(ignoringOtherApps: true); harness.window?.makeKeyAndOrderFront(nil)
                let name = "item9-updates-\(dark ? "dark" : "light")"
                try await harness.capture(name, width: 1000, dark: dark, test: self, height: 240)
                XCTAssertTrue(introductionNodes(try XCTUnwrap(harness.content)).contains { $0.identifier == "updates.banner" })
                harness.mountSpecimen(SettingsView(initialSection: .general)
                    .environment(harness.runtime).environment(harness.library).environment(harness.skills).environment(harness.personas)
                    .environment(\.appUpdates, updates).environment(\.colorScheme, dark ? .dark : .light), title: "Settings")
                NSApp.activate(ignoringOtherApps: true); harness.window?.makeKeyAndOrderFront(nil)
                try await harness.capture("item9-settings-\(dark ? "dark" : "light")", width: 1000, dark: dark, test: self)
                let nodes = introductionNodes(try XCTUnwrap(harness.content))
                XCTAssertTrue(nodes.contains { $0.identifier == "settings.updates.check" && $0.enabled })
                let install = try XCTUnwrap(nodes.first { $0.identifier == "updates.install" })
                XCTAssertTrue(install.press())
                try await Task.sleep(for: .milliseconds(150))
                XCTAssertEqual(installs, 0, "Active work must ask before installation")
                let dialog = introductionNodes(try XCTUnwrap(harness.window?.attachedSheet?.contentView))
                try Data(dialog.map { "\($0.identifier ?? "-") | \($0.label ?? "-") | \($0.diagnostics)" }.joined(separator: "\n").utf8)
                    .write(to: harness.output.appendingPathComponent(name + "-dialog-ax.txt"))
                // AppKit's alert exposes container accessibility proxies whose
                // default Press implementation returns false. Click its actual
                // native Cancel button and verify the sheet closes.
                let cancel = try XCTUnwrap(dialog.compactMap { $0.object as? NSButton }.first {
                    $0.title == String(localized: "Cancel") && $0.isEnabled
                })
                cancel.performClick(nil)
                for _ in 0..<100 where harness.window?.attachedSheet != nil { try await Task.sleep(for: .milliseconds(20)) }
                XCTAssertNil(harness.window?.attachedSheet)
                XCTAssertEqual(installs, 0)
            }
            harness.mountSpecimen(AppUpdateBanner(updates: updates), title: "Refused update")
            updates.hasActiveWork = { false }
            updates.installation = { _ in installs += 1; throw AppUpdateFailure.signature }
            try await Task.sleep(for: .milliseconds(150))
            let refusedInstall = try XCTUnwrap(introductionNodes(try XCTUnwrap(harness.content)).first { $0.identifier == "updates.install" })
            XCTAssertTrue(refusedInstall.press())
            for _ in 0..<100 where updates.status != .failed { try await Task.sleep(for: .milliseconds(10)) }
            XCTAssertEqual(installs, 1)
            try await harness.capture("item9-refused-dark", width: 1000, dark: true, test: self, height: 240)
            XCTAssertTrue(introductionNodes(try XCTUnwrap(harness.content)).contains { $0.identifier == "updates.failure" })
            let dismiss = try XCTUnwrap(introductionNodes(try XCTUnwrap(harness.content)).first { $0.identifier == "updates.dismiss" })
            XCTAssertTrue(dismiss.press())
            try await Task.sleep(for: .milliseconds(100))
            XCTAssertNil(updates.visibleRelease)
            XCTAssertFalse(introductionNodes(try XCTUnwrap(harness.content)).contains { $0.identifier == "updates.banner" })
            try await harness.cleanup(); try harness.finish(failure: nil)
        } catch { try await harness.cleanup(); throw error }
    }
}

extension WorkspacePolishUIAcceptanceTests {
    @MainActor func testBuild293MCPProjectSheetKeepsConfigurationPrivateAndReadableWhileBusy() async throws {
        let env = ProcessInfo.processInfo.environment
        guard env["LLMINI_TEST_HOST"] == "1", env["LLMINI_BUILD292_SCREENS"] == "mcp11b", let path = env["LLMINI_WORKSPACE_POLISH_OUTPUT"] else { throw XCTSkip("Isolated MCP specimens require opt-in") }
        let harness = try Harness(output: Self.ownedOutput(path))
        do {
            let policy = WorkspacePathPolicy(rootURL: harness.project)
            let bytes = Data(#"{"servers":[{"name":"fixture","executable":"tools/server","arguments":["--stdio"],"env":{"SECRET":"never-show-environment-value"}}],"custom":"preserve"}"#.utf8)
            try policy.createFileExclusively(at: MCPServerPolicy.configurationPath, data: bytes)
            let settings = harness.runtime.mcpProjectSettings
            let revision = try MCPServerPolicy.readConfiguration(policy: policy).revision
            let reporter = settings.reporter(project: policy.workspaceRoot, revision: revision, lane: UUID())
            await reporter("fixture", .starting); await reporter("fixture", .ready(1))
            if !NSRunningApplication.current.isFinishedLaunching { NSApp.finishLaunching() }
            NSApp.accessibilitySetValue(true, forAttribute: NSAccessibility.Attribute(rawValue: "AXManualAccessibility"))
            NSApp.accessibilitySetValue(true, forAttribute: NSAccessibility.Attribute(rawValue: "AXEnhancedUserInterface"))
            defer {
                NSApp.accessibilitySetValue(false, forAttribute: NSAccessibility.Attribute(rawValue: "AXManualAccessibility"))
                NSApp.accessibilitySetValue(false, forAttribute: NSAccessibility.Attribute(rawValue: "AXEnhancedUserInterface"))
            }
            let thread = try harness.store.createThread(mode: .temporary)
            thread.agentMode = true; thread.projectPath = harness.project.path
            harness.runtime.suspendUpdateAdmission()
            harness.mountSpecimen(ProjectControl(thread: thread, isGenerating: true, projectRebindRequest: .constant(nil))
                .environment(harness.runtime).environment(harness.store).environment(harness.library), title: "Agent project")
            NSApp.activate(ignoringOtherApps: true); harness.window?.makeKeyAndOrderFront(nil)
            try await Task.sleep(for: .milliseconds(300))
            let entry = try XCTUnwrap(introductionNodes(try XCTUnwrap(harness.content)).first { $0.identifier == "project.mcp" })
            XCTAssertTrue(entry.enabled); XCTAssertTrue(entry.press())
            for _ in 0..<100 where harness.window?.attachedSheet == nil { try await Task.sleep(for: .milliseconds(20)) }
            try await Task.sleep(for: .milliseconds(300))
            let sheet = introductionNodes(try XCTUnwrap(harness.window?.attachedSheet?.contentView))
            XCTAssertTrue(sheet.contains { $0.identifier == "mcp.enabled.fixture" && !$0.enabled })
            XCTAssertTrue(sheet.contains { $0.identifier == "mcp.open" && $0.enabled })
            harness.runtime.resumeUpdateAdmission()
            var opened: [URL] = []
            for dark in [false, true] {
                harness.mountSpecimen(MCPServersSheet(project: policy.workspaceRoot, settings: settings,
                    mutationAllowed: { harness.runtime.canStartMemorySave }, open: { opened.append($0); return true })
                    .environment(\.colorScheme, dark ? .dark : .light), title: "MCP servers")
                NSApp.activate(ignoringOtherApps: true); harness.window?.makeKeyAndOrderFront(nil)
                try await harness.capture("mcp11b-ready-\(dark ? "dark" : "light")", width: 600, dark: dark, test: self, height: 450)
                let nodes = introductionNodes(try XCTUnwrap(harness.content))
                let allText = nodes.compactMap(\.label).joined(separator: " ")
                XCTAssertFalse(allText.contains("never-show-environment-value")); XCTAssertFalse(allText.contains("SECRET"))
                XCTAssertTrue(nodes.contains { $0.identifier == "mcp.status.fixture" })
                let toggle = try XCTUnwrap(nodes.first { $0.identifier == "mcp.enabled.fixture" })
                XCTAssertTrue(toggle.enabled); XCTAssertTrue(toggle.press())
                try await Task.sleep(for: .milliseconds(100))
                XCTAssertEqual(settings.enabledOverrides(project: policy.workspaceRoot)["fixture"], dark)
                let open = try XCTUnwrap(nodes.first { $0.identifier == "mcp.open" })
                XCTAssertTrue(open.press()); XCTAssertEqual(opened.last, harness.project.appendingPathComponent(MCPServerPolicy.configurationPath))
                XCTAssertEqual(try policy.readFile(at: MCPServerPolicy.configurationPath, maximumBytes: 65_536).data, bytes)
            }
            // Returning from an external editor with invalid JSON must remove
            // the previous rows/status rather than leave actionable stale data.
            try Data("{invalid".utf8).write(to: harness.project.appendingPathComponent(MCPServerPolicy.configurationPath))
            NotificationCenter.default.post(name: NSApplication.didBecomeActiveNotification, object: nil)
            try await Task.sleep(for: .milliseconds(250))
            let invalid = introductionNodes(try XCTUnwrap(harness.content))
            XCTAssertFalse(invalid.contains { $0.identifier == "mcp.enabled.fixture" || $0.identifier == "mcp.status.fixture" })
            XCTAssertTrue(invalid.contains { $0.identifier == "mcp.open" && $0.enabled })
            try bytes.write(to: harness.project.appendingPathComponent(MCPServerPolicy.configurationPath))
            NotificationCenter.default.post(name: NSApplication.didBecomeActiveNotification, object: nil)
            try await Task.sleep(for: .milliseconds(250))
            await reporter("fixture", .failed("The server closed stdout."))
            harness.runtime.suspendUpdateAdmission()
            try await harness.capture("mcp11b-failed-busy-dark", width: 600, dark: true, test: self, height: 450)
            XCTAssertTrue(introductionNodes(try XCTUnwrap(harness.content)).contains { $0.identifier == "mcp.enabled.fixture" && !$0.enabled })
            harness.runtime.resumeUpdateAdmission()
            let empty = harness.fixture.appendingPathComponent("Empty project")
            try FileManager.default.createDirectory(at: empty, withIntermediateDirectories: false)
            harness.mountSpecimen(MCPServersSheet(project: empty, settings: settings, mutationAllowed: { true }, open: { opened.append($0); return true }), title: "MCP servers")
            try await harness.capture("mcp11b-create-light", width: 600, dark: false, test: self, height: 450)
            let create = try XCTUnwrap(introductionNodes(try XCTUnwrap(harness.content)).first { $0.identifier == "mcp.create" })
            XCTAssertTrue(create.press())
            for _ in 0..<100 where !FileManager.default.fileExists(atPath: empty.appendingPathComponent(MCPServerPolicy.configurationPath).path) { try await Task.sleep(for: .milliseconds(20)) }
            XCTAssertEqual(try Data(contentsOf: empty.appendingPathComponent(MCPServerPolicy.configurationPath)), MCPServersSheet.example)
            try await harness.cleanup(); try harness.finish(failure: nil)
        } catch { try await harness.cleanup(); throw error }
    }
}


extension WorkspacePolishUIAcceptanceTests {
    @MainActor
    func testBuild293EditableSamplingInputsCommitAndRejectNativeDrafts() async throws {
        let env = ProcessInfo.processInfo.environment
        guard env["LLMINI_TEST_HOST"] == "1", env["LLMINI_BUILD292_SCREENS"] == "sampling",
              let path = env["LLMINI_WORKSPACE_POLISH_OUTPUT"] else { throw XCTSkip("Isolated sampling settings specimens require opt-in") }
        let harness = try Harness(output: Self.ownedOutput(path))
        do {
            let thread = try harness.makeThread(title: "Editable sampling values")
            let keys: [ReferenceWritableKeyPath<ChatThread, Double>] = [\.temperature, \.topP, \.minP,
                \.repetitionPenalty, \.presencePenalty, \.frequencyPenalty]
            let positions = [0, 1, 3, 4, 6, 8]
            let typed = ["0.1234", "0.9876", "0.0012", "1.123456", "-0.456789", "0.234567"]
            for dark in [false, true] {
                thread.samplingStyleChoiceStorage = "custom"
                thread.temperature = 0.6; thread.topP = 1; thread.minP = 0
                thread.repetitionPenalty = 1; thread.presencePenalty = 0; thread.frequencyPenalty = 0
                try harness.store.saveLocalChanges()
                harness.mountSpecimen(ChatSettingsView(thread: thread, isGenerating: false, onOpenAppSettings: nil,
                    initiallyShowsAdvancedParameters: true).environment(harness.runtime).environment(harness.store)
                    .environment(harness.library).environment(harness.personas).environment(\.colorScheme, dark ? .dark : .light), title: "Chat settings")
                try await Task.sleep(for: .milliseconds(80))
                let window = try XCTUnwrap(harness.window), content = try XCTUnwrap(harness.content)
                func fields() throws -> [NSTextField] {
                    try harness.views(in: content).compactMap { $0 as? NSTextField }.filter(\.isEditable).sorted {
                        content.convert($0.bounds, from: $0).minY < content.convert($1.bounds, from: $1).minY
                    }
                }
                func edit(_ index: Int, _ text: String, returnKey: Bool) async throws {
                    let field = try XCTUnwrap(try fields().dropFirst(index).first)
                    _ = field.scrollToVisible(field.bounds)
                    XCTAssertTrue(window.makeFirstResponder(field))
                    try await Task.sleep(for: .milliseconds(20))
                    let editor = try XCTUnwrap(field.currentEditor() as? NSTextView)
                    editor.selectAll(nil); editor.insertText(text, replacementRange: editor.selectedRange())
                    if returnKey { editor.doCommand(by: #selector(NSResponder.insertNewline(_:))) }
                    else { XCTAssertTrue(window.makeFirstResponder(nil)) }
                    try await Task.sleep(for: .milliseconds(40))
                }
                XCTAssertEqual(try fields().count, 12)
                for (index, pair) in zip(positions, Array(zip(keys, typed))) {
                    try await edit(index, pair.1, returnKey: index % 2 == 0)
                    XCTAssertEqual(SamplingPresentation.number(thread[keyPath: pair.0]), pair.1)
                    XCTAssertEqual(try fields()[index].stringValue, pair.1)
                }
                XCTAssertTrue(window.makeFirstResponder(nil))
                for invalid in ["not a number", "NaN", "-0.01", "2.01", "", "0.123456789"] {
                    try await edit(0, invalid, returnKey: true)
                    XCTAssertEqual(SamplingPresentation.number(thread.temperature), "0.1234")
                    XCTAssertEqual(try fields()[0].stringValue, "0.1234")
                }
                XCTAssertTrue(window.makeFirstResponder(nil))
                let sliders = try harness.views(in: content).compactMap { $0 as? NSSlider }.sorted {
                    content.convert($0.bounds, from: $0).minY < content.convert($1.bounds, from: $1).minY
                }
                let fractions = [0.1234 / 2, (0.9876 - 0.05) / 0.95, 0.0012, (1.123456 - 0.01) / 1.99,
                    (-0.456789 + 2) / 4, (0.234567 + 2) / 4]
                for (slider, expected) in zip(sliders, fractions) { XCTAssertEqual(slider.doubleValue, expected, accuracy: 0.000001) }
                let used = ConversationSamplingPresentation(thread: thread, model: nil)
                XCTAssertEqual(AgentPassSampling(used.parameters).traceSummary, "Agent sampling: " + used.usedValues + " source=custom")
                let scroll = try XCTUnwrap(try harness.views(in: content).compactMap { $0 as? NSScrollView }.first {
                    ($0.documentView?.bounds.height ?? 0) > $0.bounds.height + 300
                })
                for (position, fraction) in [("top", CGFloat(0)), ("bottom", CGFloat(1))] {
                    let distance = max(0, (scroll.documentView?.bounds.height ?? 0) - scroll.contentView.bounds.height)
                    scroll.contentView.scroll(to: NSPoint(x: 0, y: distance * fraction)); scroll.reflectScrolledClipView(scroll.contentView)
                    try await harness.capture("sampling-typed-\(dark ? "dark" : "light")-" + position,
                        width: 700, dark: dark, test: self, height: 752)
                }
                // A slider action need not steal AppKit keyboard focus. An
                // external value change must replace, not later restore, a draft.
                let focusedField = try XCTUnwrap(try fields().first)
                XCTAssertTrue(window.makeFirstResponder(focusedField))
                try await Task.sleep(for: .milliseconds(20))
                let editor = try XCTUnwrap(focusedField.currentEditor() as? NSTextView)
                editor.selectAll(nil); editor.insertText("0.2222", replacementRange: editor.selectedRange())
                XCTAssertEqual(SamplingPresentation.number(thread.temperature), "0.1234", "Draft typing must not commit eagerly")
                sliders[0].doubleValue = 0.37
                XCTAssertTrue(sliders[0].sendAction(sliders[0].action, to: sliders[0].target))
                try await Task.sleep(for: .milliseconds(40))
                XCTAssertEqual(try fields()[0].stringValue, "0.74")
                XCTAssertTrue(window.makeFirstResponder(nil))
                try await Task.sleep(for: .milliseconds(40))
                XCTAssertEqual(SamplingPresentation.number(thread.temperature), "0.74", "Blur must not undo a slider edit")
                let dragged = [0.60178745, 0.9876543, 0.1234567, 1.0850186, -0.456789, 0.234567]
                let expected = ["0.6", "0.99", "0.12", "1.09", "-0.46", "0.23"]
                let ranges: [ClosedRange<Double>] = [0...2, 0.05...1, 0...1,
                    Double(Float(GenerationPolicy.minimumRepetitionPenalty))...2, -2...2, -2...2]
                for index in dragged.indices {
                    let range = ranges[index]
                    sliders[index].doubleValue = (dragged[index] - range.lowerBound) / (range.upperBound - range.lowerBound)
                    XCTAssertTrue(sliders[index].sendAction(sliders[index].action, to: sliders[index].target))
                    try await Task.sleep(for: .milliseconds(40))
                    XCTAssertEqual(SamplingPresentation.number(thread[keyPath: keys[index]]), expected[index])
                    XCTAssertEqual(try fields()[positions[index]].stringValue, expected[index])
                    let exact = Double(Float(expected[index])!)
                    XCTAssertEqual(sliders[index].doubleValue, (exact - range.lowerBound) / (range.upperBound - range.lowerBound), accuracy: 0.000001)
                }
                let afterDrag = ConversationSamplingPresentation(thread: thread, model: nil)
                XCTAssertEqual(AgentPassSampling(afterDrag.parameters).traceSummary, "Agent sampling: " + afterDrag.usedValues + " source=custom")
                XCTAssertTrue(afterDrag.usedValues.hasSuffix("frequency=0.23"))
                for (position, fraction) in [("top", CGFloat(0)), ("bottom", CGFloat(1))] {
                    let distance = max(0, (scroll.documentView?.bounds.height ?? 0) - scroll.contentView.bounds.height)
                    scroll.contentView.scroll(to: NSPoint(x: 0, y: distance * fraction)); scroll.reflectScrolledClipView(scroll.contentView)
                    try await harness.capture("sampling-dragged-\(dark ? "dark" : "light")-" + position,
                        width: 700, dark: dark, test: self, height: 752)
                }
            }
            try await harness.cleanup(); try harness.finish(failure: nil)
        } catch { try await harness.cleanup(); throw error }
    }
}

extension WorkspacePolishUIAcceptanceTests {
    @MainActor
    func testBuild293OwnerLayoutKeepsOnePinnedStatusAndTurnPlans() async throws {
        let env = ProcessInfo.processInfo.environment
        guard env["LLMINI_TEST_HOST"] == "1", env["LLMINI_BUILD293_OWNER_LAYOUT"] == "1",
              let path = env["LLMINI_WORKSPACE_POLISH_OUTPUT"] else {
            throw XCTSkip("Isolated owner layout specimens require opt-in")
        }
        if env["LLMINI_BUILD293_UI_LANGUAGE"] == "ru" { XCTAssertEqual(AppLanguagePolicy.activeIdentifier, "ru") }
        let stage = env["LLMINI_BUILD293_G8_STAGE"] ?? "after"
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .deletingLastPathComponent().appendingPathComponent(".local/fixtures")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let key = "LLMINI_NATIVE_DISCLOSURE_WORKSPACE_ROOT", previous = env[key]
        setenv(key, root.path, 1)
        defer { if let previous { setenv(key, previous, 1) } else { unsetenv(key) } }
        let h = try Harness(output: Self.ownedOutput(path + "-plan"))
        do {
            let thread = try h.makeThread(title: "Owner transcript layout")
            let prompt = "Build a native **calculator** using `SwiftUI`.\r\n\r\n"
                + String(repeating: "Keep source, tests and build artifacts inside this project. Verify the result before answering.\n", count: 12)
                + "Finish with a verified result."
            let fixture = try await ModelFreeActiveConversationFixture.start(
                thread: thread, prompt: prompt, inMemoryStore: h.store)
            h.active = fixture
            try await Task.sleep(for: .milliseconds(250))
            let record = try XCTUnwrap(thread.runRecords.first)
            var state = try XCTUnwrap(record.runtimeState)
            state.planningEnabledStorage = true
            let shortTasks: [AgentRuntime.TaskItem] = [
                .init(title: "Inspect the project", status: .done),
                .init(title: "Build the calculator", status: .running),
                .init(title: "Verify the application", status: .pending),
            ]
            let longTasks: [AgentRuntime.TaskItem] = (0..<18).map { index in
                .init(title: index == 0 ? "Inspect the selected project and preserve existing source files"
                    : index == 1 ? "Build the calculator and verify every operation with native tests"
                    : "Plan item \(index + 1): inspect the requested change, keep the source readable, and verify its result before continuing",
                    status: index == 0 ? .done : index == 1 ? .running : .pending)
            }
            try XCTUnwrap(fixture.assistantMessage).content = "<think>Inspect the selected project before changing files."
            var copied: String?
            func mount(_ dark: Bool) {
                h.mountSpecimen(ConversationView(thread: thread, controller: fixture.controller,
                    bottomDockHeight: 0, agentBarLayout: .inlineWorkspace)
                    .environment(fixture.runtime).environment(fixture.library).environment(h.store)
                    .environment(\.inspectsConversationGeometry, true)
                    .environment(\.copyTranscriptText, { copied = $0 })
                    .preferredColorScheme(dark ? .dark : .light), title: "Owner transcript layout")
            }
            func markers(_ name: String) throws -> [NSView] {
                try h.views(in: XCTUnwrap(h.content)).filter {
                    $0.identifier?.rawValue == "conversation.geometry." + name
                        && $0.bounds.width > 0 && $0.bounds.height > 0
                }
            }
            func marker(_ name: String) throws -> NSView {
                try XCTUnwrap(markers(name).first, name)
            }
            func topRect(_ view: NSView) throws -> NSRect {
                let content = try XCTUnwrap(h.content)
                let rect = content.convert(view.bounds, from: view)
                return content.isFlipped ? rect : NSRect(x: rect.minX,
                    y: content.bounds.height - rect.maxY, width: rect.width, height: rect.height)
            }
            func setExpanded(_ expanded: Bool) async throws {
                if (try !markers("agent-plan-items").isEmpty) != expanded {
                    try await h.clickGeometrySurface("agent-plan-toggle", index: 0)
                }
                XCTAssertEqual(try !markers("agent-plan-items").isEmpty, expanded)
            }
            func assertDock() throws {
                let dock = try topRect(marker("agent-plan-dock"))
                let composer = try topRect(marker("composer"))
                let toggle = try topRect(marker("agent-plan-toggle"))
                let progress = try topRect(marker("progress"))
                XCTAssertEqual(dock.minX, composer.minX, accuracy: 1)
                XCTAssertEqual(dock.maxX, composer.maxX, accuracy: 1)
                XCTAssertLessThanOrEqual(dock.maxY, composer.minY + 1)
                XCTAssertLessThanOrEqual(composer.minY - dock.maxY, 14,
                    "The compact plan is directly above the composer")
                XCTAssertTrue(dock.insetBy(dx: -1, dy: -1).contains(toggle))
                XCTAssertFalse(progress.intersects(toggle), "The run line does not own Plan")
                // The status is no longer a 36 pt box above the transcript.
                // It is the composer's first row, one control high.
                XCTAssertEqual(progress.height, ComposerControlMetrics.height, accuracy: 1)
                XCTAssertTrue(composer.insetBy(dx: -1, dy: -1).contains(progress),
                    "The run line is the first row inside the composer")
                XCTAssertEqual(try markers("plan-progress").count, 1, "The plan's progress is a line on the composer's top edge")
                XCTAssertEqual(try h.views(in: XCTUnwrap(h.content)).filter { $0 is LiveStatusTextView }.count, 1,
                    "The dock does not repeat the run line's live status")
            }
            func assertProgressScreenshot(_ name: String, expected: String) throws {
                let request = VNRecognizeTextRequest(); request.recognitionLevel = .accurate
                request.recognitionLanguages = env["LLMINI_BUILD293_UI_LANGUAGE"] == "ru" ? ["ru-RU", "en-US"] : ["en-US"]
                try VNImageRequestHandler(url: h.output.appendingPathComponent(name + ".png")).perform([request])
                let recognized = (request.results ?? []).compactMap { $0.topCandidates(1).first?.string }.joined(separator: " ")
                // Vision can read the zero in this font as a capital O. Limit
                // that observed glyph normalization to the zero-count phrase.
                let normalized = recognized.lowercased().filter { $0.isLetter || $0.isNumber }
                    .replacingOccurrences(of: "oof18", with: "0of18").replacingOccurrences(of: "оиз18", with: "0из18")
                XCTAssertTrue(normalized.contains(expected.lowercased().filter { $0.isLetter || $0.isNumber }),
                    "The Plan header must show how many steps are done: " + recognized)
            }
            var sawDock = false
            for (name, tasks) in [("short", shortTasks), ("long", longTasks)] {
                state.tasks = tasks
                record.runtimeState = state
                fixture.controller.publishAgentState(state)
                fixture.controller.setRunActivity(.reasoning)
                for dark in [false, true] {
                    for width in [700, 1100] {
                        mount(dark)
                        // Capture all baseline states even when the old UI has no dock.
                        // On green, reset any remembered expansion before this capture.
                        if try !markers("agent-plan-dock").isEmpty { try await setExpanded(false) }
                        let suffix = "\(width)-\(dark ? "dark" : "light")"
                        try await h.capture("l-after-g8-\(stage)-\(name)-collapsed-\(suffix)",
                            width: CGFloat(width), dark: dark, test: self, height: 820)
                        let docks = try markers("agent-plan-dock")
                        XCTAssertEqual(docks.count, 1, "A live plan must be docked above the composer")
                        guard !docks.isEmpty else { continue }
                        sawDock = true
                        // The header reads "Plan · 1 of N", the steps done, like the
                        // progress line. "Step 2 of N" stays in its tooltip and VoiceOver text.
                        let expected = env["LLMINI_BUILD293_UI_LANGUAGE"] == "ru"
                            ? "План 1 из \(tasks.count)" : "Plan 1 of \(tasks.count)"
                        try assertProgressScreenshot("l-after-g8-\(stage)-\(name)-collapsed-\(suffix)", expected: expected)
                        try assertDock()
                        XCTAssertEqual(fixture.controller.activity(for: thread)?.tasks.count, tasks.count)
                        XCTAssertEqual(thread.messages.first(where: \.isUser)?.content, prompt)
                        try await h.clickGeometrySurface("user-message-copy", index: 0)
                        XCTAssertEqual(copied.map { Data($0.utf8) }, Data(prompt.utf8),
                            "Copy uses the complete original Markdown")
                        let visibleWindows = Set(NSApp.windows.filter(\.isVisible).map(ObjectIdentifier.init))
                        try await setExpanded(true)
                        try await h.capture("l-after-g8-\(stage)-\(name)-expanded-\(suffix)",
                            width: CGFloat(width), dark: dark, test: self, height: 820)
                        try assertProgressScreenshot("l-after-g8-\(stage)-\(name)-expanded-\(suffix)", expected: expected)
                        try assertDock()
                        XCTAssertEqual(Set(NSApp.windows.filter(\.isVisible).map(ObjectIdentifier.init)), visibleWindows,
                            "The plan expands inside the dock instead of opening a popover")
                        let items = try marker("agent-plan-items")
                        XCTAssertLessThanOrEqual(items.bounds.height, 240,
                            "Even the long checklist has a bounded viewport")
                        XCTAssertGreaterThan(try marker("agent-plan-task-" + tasks[1].title).bounds.height, 0)
                        // An open plan shows the steps around the current one.
                        let shownSteps = try tasks.filter { try !markers("agent-plan-task-" + $0.title).isEmpty }.count
                        XCTAssertEqual(shownSteps, min(tasks.count, PlanListPolicy.windowSize))
                        XCTAssertEqual(try markers("agent-plan-show-all").count, name == "long" ? 1 : 0)
                        if name == "long" {
                            // "Show all" lists every step; that list scrolls inside its bounded viewport.
                            try await h.clickGeometrySurface("agent-plan-show-all", index: 0)
                            XCTAssertEqual(try tasks.filter { try !markers("agent-plan-task-" + $0.title).isEmpty }.count, tasks.count)
                            XCTAssertLessThanOrEqual(try marker("agent-plan-items").bounds.height, 240)
                            let scrolls = try h.views(in: XCTUnwrap(h.content)).compactMap { $0 as? NSScrollView }
                            let scrollingPlan = try XCTUnwrap(scrolls.first { scroll in
                                guard let document = scroll.documentView,
                                      document.bounds.height > scroll.contentView.bounds.height + 1 else { return false }
                                return (try? h.views(in: document).contains {
                                    $0.identifier?.rawValue == "conversation.geometry.agent-plan-task-" + tasks[1].title
                                }) == true
                            }, "The long checklist must scroll inside its bounded viewport")
                            XCTAssertGreaterThan(try XCTUnwrap(scrollingPlan.documentView).bounds.height,
                                scrollingPlan.contentView.bounds.height)
                        }
                        // Remounting the thread must retain the user's expanded choice.
                        mount(dark)
                        try await Task.sleep(for: .milliseconds(250))
                        XCTAssertEqual(try markers("agent-plan-items").count, 1)
                        try await setExpanded(false)
                    }
                }
            }
            if !sawDock {
                try await h.cleanup(); try h.finish(failure: Failure("Missing live-plan dock in red lane"))
                return // XCTest retains the genuine missing-dock failures above.
            }

            for (name, status) in [("all-done", AgentRuntime.TaskStatus.done), ("no-current", .pending)] {
                state.tasks = longTasks.map { .init(title: $0.title, status: status) }
                record.runtimeState = state
                fixture.controller.publishAgentState(state)
                for dark in [false, true] {
                    mount(dark)
                    let name = "l-after-g8-\(stage)-\(name)-\(dark ? "dark" : "light")"
                    try await h.capture(name, width: 700, dark: dark, test: self, height: 820)
                    let done = status == .done ? 18 : 0
                    let expected = env["LLMINI_BUILD293_UI_LANGUAGE"] == "ru"
                        ? "План \(done) из 18" : "Plan \(done) of 18"
                    try assertProgressScreenshot(name, expected: expected)
                    try assertDock()
                }
            }
            await fixture.controller.stopAndWait(using: fixture.runtime)
            // Make the first run a completed historical plan, then introduce a
            // fresh paused run. The earlier checklist must remain with its turn.
            state.tasks = shortTasks.map { .init(title: $0.title, status: .done) }
            record.runtimeState = state
            record.status = .completed
            try XCTUnwrap(fixture.assistantMessage).content = "The calculator task is finished."
            let context = try XCTUnwrap(thread.modelContext)
            let laterPrompt = StoredMessage(role: "user", content: "Inspect the documentation.",
                timestamp: Date.now.addingTimeInterval(1))
            let laterAnswer = StoredMessage(role: "assistant", content: "The documentation inspection is paused.",
                timestamp: laterPrompt.timestamp.addingTimeInterval(1))
            let laterRun = AgentRunRecord(kind: "agent", goal: laterPrompt.content, status: .pausedByUser, thread: thread)
            laterRun.createdAt = laterPrompt.timestamp
            var laterState = AgentRuntime.AgentState(id: laterRun.id, task: laterRun.goal)
            laterState.tasks = [.init(title: "Review documentation only", status: .running)]
            laterState.planningEnabledStorage = true
            laterRun.runtimeState = laterState
            laterRun.updatedAt = record.updatedAt.addingTimeInterval(5)
            laterAnswer.toolRunIdentifier = laterRun.id.uuidString.lowercased()
            context.insert(laterRun); context.insert(laterPrompt); context.insert(laterAnswer)
            thread.runRecords.append(laterRun); laterPrompt.thread = thread; laterAnswer.thread = thread
            try context.save()
            let turns = ConversationTimeline.turns(from: thread.sortedMessages)
            XCTAssertEqual(ConversationTurnRunOwnership.owner(of: record, in: turns),
                ObjectIdentifier(try XCTUnwrap(thread.messages.first(where: { $0.isUser && $0.content == prompt }))))
            XCTAssertEqual(ConversationTurnRunOwnership.owner(of: laterRun, in: turns), ObjectIdentifier(laterPrompt))

            func revealHistoricalTop() async throws {
                for scroll in try h.views(in: XCTUnwrap(h.content)).compactMap({ $0 as? NSScrollView }) {
                    guard let document = scroll.documentView,
                          try h.views(in: document).contains(where: {
                              $0.identifier?.rawValue == "conversation.geometry.history-column"
                          }) else { continue }
                    let y = document.isFlipped ? document.bounds.minY
                        : max(document.bounds.minY, document.bounds.maxY - scroll.contentView.bounds.height)
                    scroll.contentView.scroll(to: NSPoint(x: 0, y: y))
                    scroll.reflectScrolledClipView(scroll.contentView)
                    try await Task.sleep(for: .milliseconds(250))
                    break
                }
            }
            let historicalFirst = "agent-turn-plan-" + record.id.uuidString.lowercased()
            let historicalLater = "agent-turn-plan-" + laterRun.id.uuidString.lowercased()
            for dark in [false, true] {
                mount(dark)
                try await h.capture("l-after-g8-\(stage)-paused-\(dark ? "dark" : "light")",
                    width: 1100, dark: dark, test: self, height: 820)
                XCTAssertEqual(try markers("agent-plan-dock").count, 1, "A paused run retains its plan dock")
                XCTAssertTrue(try markers("progress").isEmpty, "Paused runs have no live status bar")
                XCTAssertTrue(try markers(historicalLater).isEmpty,
                    "The paused plan must not also appear as a historical disclosure on its turn")
                try await revealHistoricalTop()
                XCTAssertEqual(try markers(historicalFirst).count, 1,
                    "The completed older plan remains attached to its own turn")
            }
            laterState.tasks = laterState.tasks.map { .init(title: $0.title, status: .done) }
            laterRun.runtimeState = laterState
            laterRun.status = .completed
            try context.save()
            for dark in [false, true] {
                mount(dark)
                try await h.capture("l-after-g8-\(stage)-completed-\(dark ? "dark" : "light")",
                    width: 1100, dark: dark, test: self, height: 820)
                XCTAssertTrue(try markers("agent-plan-dock").isEmpty,
                    "A finished run relinquishes the live plan dock")
                XCTAssertTrue(try markers("progress").isEmpty)
                // The last turn stays eager; the preceding turn materializes on demand.
                XCTAssertEqual(try markers(historicalLater).count, 1)
                try await revealHistoricalTop()
                XCTAssertEqual(try markers(historicalFirst).count, 1)
            }
            try await h.cleanup(); try h.finish(failure: nil)
        } catch { try await h.cleanup(); throw error }
    }
}

extension WorkspacePolishUIAcceptanceTests {
    @MainActor private final class ComposerFixturePermissions: ComputerPermissionProviding {
        func currentState() -> ComputerPermissionState { .init(screenCapture: true, accessibility: true) }
        func requestScreenCapture() -> Bool { true }
        func requestAccessibility() -> Bool { true }
    }
    @MainActor func testBuild293ComposerModesAreNamedDirectAndExplainUnavailableChoices() async throws {
        let env = ProcessInfo.processInfo.environment
        guard env["LLMINI_TEST_HOST"] == "1", env["LLMINI_BUILD293_MODE_MENU"] == "1",
              let path = env["LLMINI_WORKSPACE_POLISH_OUTPUT"] else { throw XCTSkip("Isolated composer mode menu requires opt-in") }
        let h = try Harness(output: Self.ownedOutput(path))
        let app = ComputerAppChoice(bundleIdentifier: "test.composer.native", applicationName: "Fixture Notes")
        let permissions = ComposerFixturePermissions()
        let owners = try DualModelRuntimeOwners(store: h.store, appSkillLibrary: h.skills, appPersonaLibrary: h.personas,
            sharedMemoryStore: PersistentMemoryStore(),
            computerAppCoordinators: (ComputerAppCoordinator(permissions: permissions, appCatalog: { [app] }),
                                      ComputerAppCoordinator(permissions: permissions, appCatalog: { [app] })))
        do {
            let thread = try h.makeThread(title: "Composer modes")
            let model = DiscoveredModel(name: "Fixture local model", inspection: .init(canonicalURL: h.fixture.appendingPathComponent("fixture.gguf"),
                format: .gguf, architecture: "fixture", kind: .llm, capabilities: .init(toolCalling: .declared), weightLayout: nil,
                sizeBytes: 1, incompatibilities: [], preOpensThinking: false, directEntryCount: 1, isModelPackage: true))
            let library = ModelLibrary(rootPaths: [], persistRootPaths: false, scanner: Catalog(model: model))
            await library.scan(); library.selectedModelID = model.id
            let routing = ChatModelRouting(owners: owners, store: h.store)
            try routing.select(model, use: .single, for: thread)
            let knowledge = try KnowledgeApplicationCoordinator(store: h.store, owners: owners, routing: routing, library: library, localDirectory: nil)
            func mount(_ dark: Bool, busy: Bool = false) {
                h.mountSpecimen(VStack {
                    Spacer()
                    HStack {
                        ComposerModeControl(thread: thread, isGenerating: busy)
                        Spacer()
                    }.padding(20)
                }.environment(owners.primary.runtime).environment(h.store).environment(library)
                    .environment(\.chatModelRouting, routing).environment(\.knowledgeApplication, knowledge)
                    .environment(\.inspectsConversationGeometry, true).preferredColorScheme(dark ? .dark : .light), title: "Composer modes")
            }
            func popup() throws -> NSWindow {
                try XCTUnwrap(NSApp.windows.first { $0.isVisible && $0 !== h.window && $0.contentView.map { view in
                    (try? h.views(in: view).contains { $0.identifier?.rawValue == "conversation.geometry.composer-mode-chat" }) == true
                } == true })
            }
            func click(_ name: String, in window: NSWindow) async throws {
                let root = try XCTUnwrap(window.contentView)
                let marker = try XCTUnwrap(h.views(in: root).first { $0.identifier?.rawValue == "conversation.geometry." + name && $0.bounds.height > 0 })
                let point = marker.convert(NSPoint(x: min(12, marker.bounds.midX), y: marker.bounds.midY), to: nil)
                XCTAssertTrue(root.bounds.contains(root.convert(point, from: nil)))
                let down = try XCTUnwrap(NSEvent.mouseEvent(with: .leftMouseDown, location: point, modifierFlags: [], timestamp: ProcessInfo.processInfo.systemUptime,
                    windowNumber: window.windowNumber, context: nil, eventNumber: 1, clickCount: 1, pressure: 1))
                let up = try XCTUnwrap(NSEvent.mouseEvent(with: .leftMouseUp, location: point, modifierFlags: [], timestamp: ProcessInfo.processInfo.systemUptime + 0.01,
                    windowNumber: window.windowNumber, context: nil, eventNumber: 2, clickCount: 1, pressure: 0))
                NSApp.postEvent(up, atStart: true); window.sendEvent(down)
                try await Task.sleep(for: .milliseconds(250))
            }
            func capturePopup(_ window: NSWindow, name: String) async throws {
                let view = try XCTUnwrap(window.contentView)
                let bitmap = try XCTUnwrap(view.bitmapImageRepForCachingDisplay(in: view.bounds))
                view.cacheDisplay(in: view.bounds, to: bitmap)
                try XCTUnwrap(bitmap.representation(using: .png, properties: [:])).write(to: h.output.appendingPathComponent(name + ".png"))
            }
            func chooser() throws -> NSWindow {
                try XCTUnwrap(NSApp.windows.first { window in
                    guard window.isVisible, let view = window.contentView else { return false }
                    return (try? h.views(in: view).contains { $0.identifier?.rawValue == "conversation.geometry.computer-allow-" + app.bundleIdentifier }) == true
                })
            }
            for dark in [false, true] {
                mount(dark)
                try await h.capture("m-after-composer-\(dark ? "dark" : "light")", width: 700, dark: dark, test: self, height: 700)
                try await h.clickGeometrySurface("composer-mode", index: 0)
                try await Task.sleep(for: .milliseconds(200))
                let window = try popup(), view = try XCTUnwrap(window.contentView)
                let views = try h.views(in: view)
                for mode in ComposerWorkMode.allCases {
                    XCTAssertTrue(views.contains { $0.identifier?.rawValue == "conversation.geometry.composer-mode-" + mode.rawValue && $0.bounds.height > 0 })
                }
                try await capturePopup(window, name: "m-after-menu-\(dark ? "dark" : "light")")
                try await click("composer-mode-agent", in: window)
                XCTAssertTrue(thread.agentMode, "Agent can be selected before choosing a project")
                try ComposerWorkModeSelection.select(.chat, thread: thread, runtime: owners.primary.runtime, store: h.store, routing: routing, library: library)
                try await h.clickGeometrySurface("composer-mode", index: 0)
                try await Task.sleep(for: .milliseconds(200))
                try await click("composer-mode-council", in: popup())
                try await Task.sleep(for: .milliseconds(200))
                XCTAssertTrue(thread.councilEnabled); XCTAssertFalse(thread.agentMode)
                try await h.capture("m-after-council-\(dark ? "dark" : "light")", width: 700, dark: dark, test: self, height: 700)
                try ComposerWorkModeSelection.select(.chat, thread: thread, runtime: owners.primary.runtime, store: h.store, routing: routing, library: library)
            }
            // Opening Computer only presents the explicit app grant. Dismissal
            // leaves the selected mode, route and authority untouched.
            mount(false)
            try await h.capture("m-after-before-computer", width: 700, dark: false, test: self, height: 700)
            let choice = thread.modelChoiceData, settings = ChatSettingsSnapshot(thread)
            try await h.clickGeometrySurface("composer-mode", index: 0); try await Task.sleep(for: .milliseconds(200))
            try await click("composer-mode-computer", in: popup())
            XCTAssertEqual(thread.modelChoiceData, choice); XCTAssertEqual(ChatSettingsSnapshot(thread), settings)
            XCTAssertNil(owners.primary.runtime.computerApps.access(for: thread.runtimeDescriptor))
            try await capturePopup(chooser(), name: "m-after-app-chooser-light")
            try await click("computer-chooser-done", in: chooser())
            XCTAssertEqual(thread.modelChoiceData, choice); XCTAssertEqual(ChatSettingsSnapshot(thread), settings)
            XCTAssertNil(owners.primary.runtime.computerApps.access(for: thread.runtimeDescriptor))
            try await h.clickGeometrySurface("composer-mode", index: 0); try await Task.sleep(for: .milliseconds(200))
            try await click("composer-mode-computer", in: popup())
            try await click("computer-allow-" + app.bundleIdentifier, in: chooser())
            XCTAssertEqual(ComposerWorkMode.current(thread: thread, runtime: owners.primary.runtime, routing: routing), .computer)
            for dark in [false, true] {
                h.mountSpecimen(ConversationView(thread: thread, controller: owners.primary.controller, bottomDockHeight: 0, agentBarLayout: .inlineWorkspace)
                    .environment(owners.primary.runtime).environment(h.store).environment(library)
                    .environment(\.chatModelRouting, routing).environment(\.knowledgeApplication, knowledge)
                    .environment(\.inspectsConversationGeometry, true).preferredColorScheme(dark ? .dark : .light), title: "Computer composer")
                try await h.capture("m-after-computer-\(dark ? "dark" : "light")", width: 700, dark: dark, test: self, height: 700)
                XCTAssertEqual(try h.views(in: XCTUnwrap(h.content)).filter { $0.identifier?.rawValue == "conversation.geometry.computer-connected-app" && $0.bounds.height > 0 }.count, 1)
            }
            mount(true, busy: true)
            try await h.capture("m-after-busy-composer", width: 700, dark: true, test: self, height: 700)
            try await h.clickGeometrySurface("composer-mode", index: 0); try await Task.sleep(for: .milliseconds(200))
            let busy = try popup(), busyChoice = thread.modelChoiceData
            XCTAssertTrue(try h.views(in: XCTUnwrap(busy.contentView)).contains { $0.identifier?.rawValue == "conversation.geometry.composer-mode-unavailable" && $0.bounds.height > 0 })
            for mode in ComposerWorkMode.allCases {
                try await click("composer-mode-" + mode.rawValue, in: busy)
                XCTAssertEqual(thread.modelChoiceData, busyChoice)
                XCTAssertEqual(ComposerWorkMode.current(thread: thread, runtime: owners.primary.runtime, routing: routing), .computer)
            }
            try await capturePopup(busy, name: "m-after-menu-busy-dark"); busy.close()
            XCTAssertFalse(owners.primary.runtime.engine.isModelLoaded); XCTAssertFalse(owners.secondary.runtime.engine.isModelLoaded)
            try await owners.shutdown(); try await h.cleanup(); try h.finish(failure: nil)
        } catch { try await owners.shutdown(); try await h.cleanup(); throw error }
    }
}

extension WorkspacePolishUIAcceptanceTests {
    @MainActor func testBuild293Review1AgentChooserChosenAndCancelledUseExistingProjectRebind() async throws {
        let env = ProcessInfo.processInfo.environment
        guard env["LLMINI_TEST_HOST"] == "1", env["LLMINI_BUILD293_REVIEW1"] == "1",
              let path = env["LLMINI_WORKSPACE_POLISH_OUTPUT"] else { throw XCTSkip("Isolated Agent chooser review requires opt-in") }
        let h = try Harness(output: Self.ownedOutput(path))
        do {
            await h.library.scan(); h.library.selectedModelID = try XCTUnwrap(h.library.models.first).id
            var chooserCalls = 0
            var selectedURL: URL?
            for chosen in [false, true] {
                let thread = try h.makeThread(title: chosen ? "Agent choose project" : "Agent cancel project")
                selectedURL = chosen ? h.project : nil
                let before = chooserCalls
                h.mountSpecimen(ConversationView(thread: thread, controller: h.controller, bottomDockHeight: 0, agentBarLayout: .inlineWorkspace)
                    .environment(h.runtime).environment(h.store).environment(h.library)
                    .environment(\.inspectsConversationGeometry, true)
                    .environment(\.chooseProjectFolder, { _ in chooserCalls += 1; return selectedURL }), title: "Agent before project")
                try await h.capture("r1-before-\(chosen ? "chosen" : "cancelled")", width: 900, dark: false, test: self, height: 700)
                try await h.clickGeometrySurface("composer-mode", index: 0)
                try await Task.sleep(for: .milliseconds(200))
                let popup = try XCTUnwrap(NSApp.windows.first { window in
                    guard window.isVisible, window !== h.window, let view = window.contentView else { return false }
                    return (try? h.views(in: view).contains { $0.identifier?.rawValue == "conversation.geometry.composer-mode-agent" }) == true
                })
                try await h.clickGeometrySurface("composer-mode-agent", index: 0, in: popup)
                for _ in 0..<100 where chooserCalls == before || (chosen && thread.projectPath == nil) { try await Task.sleep(for: .milliseconds(20)) }
                XCTAssertEqual(chooserCalls, before + 1)
                XCTAssertTrue(thread.agentMode)
                XCTAssertEqual(thread.projectContextEnabled, chosen)
                XCTAssertEqual(thread.projectPath, chosen ? h.project.path : nil)
                XCTAssertEqual(ProjectAccessPolicy.intent(for: thread), .askBeforeChanges)
                XCTAssertFalse(h.controller.isGenerating)
                XCTAssertFalse(h.runtime.engine.isModelLoaded, "Choosing a mode/project must not load weights")
                for dark in [false, true] {
                    try await h.capture("r1-agent-\(chosen ? "with-project" : "no-project")-\(dark ? "dark" : "light")", width: 900, dark: dark, test: self, height: 700)
                }
                XCTAssertTrue(try h.views(in: XCTUnwrap(h.content)).contains { $0.identifier?.rawValue == "conversation.geometry.project-select" && $0.bounds.height > 0 })
            }
            try await h.cleanup(); try h.finish(failure: nil)
        } catch { try await h.cleanup(); throw error }
    }
}

extension WorkspacePolishUIAcceptanceTests {
    @MainActor func testBuild293CouncilStagesAndFullWindowComposerModes() async throws {
        let env = ProcessInfo.processInfo.environment
        guard env["LLMINI_TEST_HOST"] == "1", env["LLMINI_BUILD293_COUNCIL_SCREENS"] == "1",
              let path = env["LLMINI_WORKSPACE_POLISH_OUTPUT"] else { throw XCTSkip("Build293 Council and full composer specimens require opt-in") }
        let h = try Harness(output: Self.ownedOutput(path))
        let owners = try DualModelRuntimeOwners(store: h.store, appSkillLibrary: h.skills, appPersonaLibrary: h.personas,
            sharedMemoryStore: PersistentMemoryStore())
        do {
            await h.library.scan(); let model = try XCTUnwrap(h.library.models.first); h.library.selectedModelID = model.id
            let routing = ChatModelRouting(owners: owners, store: h.store)
            let knowledge = try KnowledgeApplicationCoordinator(store: h.store, owners: owners, routing: routing, library: h.library, localDirectory: nil)
            func mount(_ thread: ChatThread) {
                h.mountSpecimen(Root(store: h.store, runtime: owners.primary.runtime, library: h.library,
                    controller: owners.primary.controller, skills: h.skills, personas: h.personas,
                    selected: [thread], appearance: h.appearance, inspector: false)
                    .environment(\.chatModelRouting, routing).environment(\.knowledgeApplication, knowledge), title: "Build293 production composer")
            }
            for (name, mode, project) in [("chat", ComposerWorkMode.chat, false), ("agent-no-project", .agent, false),
                                          ("agent-with-project", .agent, true), ("council", .council, false), ("documents", .documents, false)] {
                let thread = try h.makeThread(title: "Build293 " + name)
                try routing.select(model, use: .single, for: thread)
                if mode == .documents {
                    // Render the existing saved Documents setup state. Its
                    // unavailable encoder is item D, not Council acceptance.
                    let choice = try ChatModelChoice(model: model, use: .retrievalText)
                    try h.store.saveModelChoice(choice, for: thread, settingsChange: { mode.apply(to: $0, model: model) }, commit: {})
                } else {
                    try ComposerWorkModeSelection.select(mode, thread: thread, runtime: owners.primary.runtime, store: h.store, routing: routing, library: h.library)
                }
                if project { thread.projectPath = h.project.path; thread.projectContextEnabled = true }
                let user = StoredMessage(role: "user", content: "Help me understand this local project and its next steps.")
                user.turnModeStorage = mode.rawValue
                let answer = StoredMessage(role: "assistant", content: "We can inspect the structure, identify the entry point, and describe the next change.", timestamp: .now.addingTimeInterval(0.001))
                let context = try XCTUnwrap(thread.modelContext)
                for message in [user, answer] { context.insert(message); message.thread = thread; thread.messages.append(message) }
                try context.save()
                mount(thread)
                for dark in [false, true] {
                    try await h.capture("c-full-composer-\(name)-\(dark ? "dark" : "light")", width: 1280, dark: dark, test: self, height: 800)
                }
                XCTAssertEqual(ComposerWorkMode.current(thread: thread, runtime: owners.primary.runtime, routing: routing), mode)
                XCTAssertEqual(ChatSidebarRowPolicy.latestMode(thread: thread, runtime: owners.primary.runtime, routing: routing), mode)
            }
            let council = try h.makeThread(title: "Council · production stages")
            try routing.select(model, use: .single, for: council)
            try ComposerWorkModeSelection.select(.council, thread: council, runtime: owners.primary.runtime, store: h.store, routing: routing, library: h.library)
            owners.primary.runtime.engine._installLoadedMetadataForTesting(model, tokensPerSecond: 1, simulatesLoadedContainer: true)
            owners.primary.runtime.engine._installMLXFullHistoryTestingRuntime { _, messages, tools in
                XCTAssertTrue(tools.isEmpty)
                let prompt = messages.first(where: { $0.role == .user })?.content ?? ""
                if prompt.contains("Develop an independent") {
                    return AsyncThrowingStream { continuation in
                        continuation.yield(.chunk("<think>Check the request and keep the example small.</think>\nUse a **native Swift view**:\n\n```swift\nText(\"Hello\")\n```")); continuation.finish()
                    }
                }
                return AsyncThrowingStream { $0.yield(.chunk("<think>Reviewing the proposed view and checking its assumptions.")) }
            }
            XCTAssertTrue(owners.primary.controller.send(prompt: "Suggest a small native greeting view and check the proposal.", images: [], videos: [], docs: [], thread: council, runtime: owners.primary.runtime))
            for _ in 0..<300 where council.runRecords.first?.runtimeState?.councilFlowStorage?.stages[1].phase != .reasoning { try await Task.sleep(for: .milliseconds(10)) }
            mount(council)
            for dark in [false, true] {
                try await h.capture("c-stages-active-\(dark ? "dark" : "light")", width: 1280, dark: dark, test: self, height: 800)
            }
            await owners.primary.controller.pauseAndWait(using: owners.primary.runtime)
            for dark in [false, true] {
                try await h.capture("c-stages-paused-\(dark ? "dark" : "light")", width: 1280, dark: dark, test: self, height: 800)
            }
            owners.primary.runtime.engine._installMLXFullHistoryTestingRuntime { _, messages, _ in
                let prompt = messages.first(where: { $0.role == .user })?.content ?? ""
                return AsyncThrowingStream { continuation in
                    continuation.yield(.chunk(prompt.contains("Audit the candidate") ? "The view is appropriate. Keep the greeting accessible." : "Use a native greeting:\n\n```swift\nText(\"Hello\")\n    .accessibilityLabel(\"Greeting\")\n```"))
                    continuation.finish()
                }
            }
            let resumed = await owners.primary.controller.resumeInterruptedRun(in: council, runtime: owners.primary.runtime, availableModels: [model])
            XCTAssertTrue(resumed)
            for _ in 0..<300 where owners.primary.controller.isActive(thread: council) || owners.primary.runtime.runSupervisor.state != .idle { try await Task.sleep(for: .milliseconds(10)) }
            XCTAssertEqual(council.runRecords.first?.runtimeState?.councilFlowStorage?.stages.map(\.status), [.completed, .completed, .completed])
            for dark in [false, true] {
                try await h.capture("c-stages-complete-\(dark ? "dark" : "light")", width: 1280, dark: dark, test: self, height: 800)
                try await h.clickGeometrySurface("council-view-stages", index: 0)
                try await Task.sleep(for: .milliseconds(300))
                if let sheet = h.window?.attachedSheet, let view = sheet.contentView {
                    _ = view
                    try await h.capture("c-stages-markdown-\(dark ? "dark" : "light")", width: 1280, dark: dark, test: self, height: 800)
                    try await h.clickGeometrySurface("council-stages-done", index: 0, in: sheet)
                    try await Task.sleep(for: .milliseconds(200))
                } else { XCTFail("View stages must present its production Markdown sheet") }
            }
            let failed = try h.makeThread(title: "Council · saved role error")
            try routing.select(model, use: .single, for: failed)
            try ComposerWorkModeSelection.select(.council, thread: failed, runtime: owners.primary.runtime, store: h.store, routing: routing, library: h.library)
            owners.primary.runtime.engine._installMLXFullHistoryTestingRuntime { _, messages, _ in
                if messages.first(where: { $0.role == .user })?.content.contains("Develop an independent") == true {
                    return AsyncThrowingStream { $0.yield(.chunk("Expert proposal retained after the role error.")); $0.finish() }
                }
                throw NSError(domain: "Council fixture", code: 1, userInfo: [NSLocalizedDescriptionKey: "Synthetic Critic failure — saved Expert remains available."])
            }
            XCTAssertTrue(owners.primary.controller.send(prompt: "Review the proposal and preserve the completed role if a later role fails.", images: [], videos: [], docs: [], thread: failed, runtime: owners.primary.runtime))
            for _ in 0..<300 where owners.primary.controller.isActive(thread: failed) || owners.primary.runtime.runSupervisor.state != .idle { try await Task.sleep(for: .milliseconds(10)) }
            XCTAssertEqual(failed.runRecords.first?.runtimeState?.councilFlowStorage?.stages[0].status, .completed)
            XCTAssertEqual(failed.runRecords.first?.runtimeState?.councilFlowStorage?.stages[1].status, .failed)
            XCTAssertTrue(failed.messages.filter { !$0.isUser && !$0.isTool }.allSatisfy {
                !CouncilTranscriptPresentation.shows($0, records: failed.runRecords)
            }, "The role error is not repeated as a generic assistant message")
            XCTAssertEqual(council.messages.filter { !$0.isUser && !$0.isTool && CouncilTranscriptPresentation.shows($0, records: council.runRecords) }.count, 1,
                "Only the final Chair appears as an ordinary assistant after Resume")
            mount(failed)
            for dark in [false, true] {
                try await h.capture("c-stages-role-error-\(dark ? "dark" : "light")", width: 1280, dark: dark, test: self, height: 800)
            }
            try await owners.shutdown(); try await h.cleanup(); try h.finish(failure: nil)
        } catch { try await owners.shutdown(); try await h.cleanup(); throw error }
    }
}

extension WorkspacePolishUIAcceptanceTests {
    @MainActor func testBuild293ComparisonPairAndSharedComposerNativeSpecimens() async throws {
        let env = ProcessInfo.processInfo.environment
        guard env["LLMINI_TEST_HOST"] == "1", env["LLMINI_BUILD293_COMPARISON_SCREENS"] == "1",
              let path = env["LLMINI_WORKSPACE_POLISH_OUTPUT"] else { throw XCTSkip("Build293 Compare native specimens require opt-in") }
        let h = try Harness(output: Self.ownedOutput(path))
        let owners = try DualModelRuntimeOwners(store: h.store, appSkillLibrary: h.skills, appPersonaLibrary: h.personas,
            sharedMemoryStore: PersistentMemoryStore())
        do {
            await h.library.scan(); let model = try XCTUnwrap(h.library.models.first); h.library.selectedModelID = model.id
            let routing = ChatModelRouting(owners: owners, store: h.store)
            var copied = ""
            let thread = try h.makeThread(title: "Compare · shared question")
            try routing.select(model, use: .single, for: thread)
            try ComposerWorkModeSelection.select(.comparison, thread: thread, runtime: owners.primary.runtime,
                store: h.store, routing: routing, library: h.library)
            h.library.composerDraft(for: thread.id).text = "Explain how this short Swift view works."
            h.mountSpecimen(Root(store: h.store, runtime: owners.primary.runtime, library: h.library,
                controller: owners.primary.controller, skills: h.skills, personas: h.personas,
                selected: [thread], appearance: h.appearance, inspector: false)
                .environment(\.chatModelRouting, routing).environment(\.copyTranscriptText, { copied = $0 }), title: "Build293 production Compare")
            for dark in [false, true] { try await h.capture("p-after-choose-pair-\(dark ? "dark" : "light")", width: 1280, dark: dark, test: self, height: 800) }
            for side in [0, 1] {
                try await h.clickGeometrySurface("comparison-picker-\(side)", index: 0)
                try await Task.sleep(for: .milliseconds(200))
                let popup = try XCTUnwrap(NSApp.windows.first { window in
                    guard window.isVisible, window !== h.window, let view = window.contentView else { return false }
                    return (try? h.views(in: view).contains { $0.identifier?.rawValue == "conversation.geometry.comparison-model-\(side)" }) == true
                })
                try await h.clickGeometrySurface("comparison-model-\(side)", index: 0, in: popup)
                try await Task.sleep(for: .milliseconds(200))
            }
            XCTAssertFalse(owners.primary.runtime.engine.isModelLoaded)
            let chosenThinking = thread.thinkingEnabled
            let remembered = ConversationReasoningSettings.rememberedLevel(thread)
            // D3: a model whose thought the app limits shows the one Thinking
            // menu, not a switch; a click would open a native menu, so only a
            // model with a switch is toggled here.
            if ThinkingMenu.levels(provider: ScheduledThinkingPolicy.provider(for: model)).isEmpty {
                try await h.clickGeometrySurface("model-thinking", index: 0, horizontalFraction: 0.8)
                XCTAssertEqual(thread.thinkingEnabled, !chosenThinking, "Thinking is adjustable before sequential loading")
                try await h.clickGeometrySurface("model-thinking", index: 0, horizontalFraction: 0.8)
                XCTAssertEqual(thread.thinkingEnabled, chosenThinking)
            }
            XCTAssertEqual(ConversationReasoningSettings.rememberedLevel(thread), remembered)
            let pair = try ComparisonConfiguration.decode(thread.comparisonConfigurationData)
            let record = AgentRunRecord(kind: "comparison", goal: "Explain this Swift greeting view.", status: .running, thread: thread)
            let context = try XCTUnwrap(thread.modelContext); context.insert(record); thread.runRecords.append(record)
            var flow = ComparisonFlowState(pair: pair, question: record.goal, models: [model, model],
                settings: [TextAnswerSettings(ChatRunSettings(thread: thread, model: model)), TextAnswerSettings(ChatRunSettings(thread: thread, model: model))])
            flow.system = "Synthetic native presentation fixture"; flow.messages = [.init(role: "user", content: flow.question)]
            flow.sides[0].status = .completed; flow.sides[0].released = true
            flow.sides[0].raw = "<think>Read the view and check the label.</think>\nThis view displays a **greeting**:\n\n```swift\nText(\"Hello\")\n```"
            flow.sides[0].metrics = .init(promptTokens: 40, generatedTokens: 65)
            flow.sides[1].status = .running; flow.sides[1].phase = .reasoning
            flow.sides[1].raw = "<think>Checking the same frozen question and view."
            record.comparisonState = flow
            let user = StoredMessage(role: "user", content: flow.question); user.turnModeStorage = "comparison"
            let assistant = StoredMessage(role: "assistant", content: flow.transcript, timestamp: .now.addingTimeInterval(0.001))
            for message in [user, assistant] { context.insert(message); message.thread = thread; message.toolRunIdentifier = record.id.uuidString.lowercased(); thread.messages.append(message) }
            try context.save()
            for dark in [false, true] { try await h.capture("p-after-a-finished-b-reasoning-\(dark ? "dark" : "light")", width: 1280, dark: dark, test: self, height: 800) }
            flow.sides[1].raw = "<think>Keep the explanation concise and accessible.</think>\n`Text` creates a label. The string **Hello** is its visible content."
            flow.sides[1].status = .completed; flow.sides[1].released = true; flow.sides[1].metrics = .init(promptTokens: 40, generatedTokens: 72)
            record.comparisonState = flow; record.status = .completed; assistant.content = flow.transcript; try context.save()
            for dark in [false, true] { try await h.capture("p-after-paired-answers-\(dark ? "dark" : "light")", width: 1280, dark: dark, test: self, height: 800) }
            for side in flow.sides {
                try await h.clickGeometrySurface("comparison-copy-\(side.id)", index: 0)
                XCTAssertEqual(copied, side.answer)
                XCTAssertFalse(copied.contains("<think>"))
            }
            flow.sides[1].status = .failed; flow.sides[1].error = "Synthetic fixture: model B could not load."
            flow.sides[1].raw = ""; record.comparisonState = flow; record.status = .failed; assistant.content = flow.transcript; try context.save()
            for dark in [false, true] { try await h.capture("p-after-one-side-error-\(dark ? "dark" : "light")", width: 1280, dark: dark, test: self, height: 800) }
            flow.sides[0].status = .interrupted; flow.sides[0].raw = "<think>Interrupted A thought"
            flow.sides[1].status = .waiting; flow.sides[1].error = nil; flow.sides[1].raw = ""
            record.comparisonState = flow; record.status = .cancelled; assistant.content = flow.transcript; try context.save()
            for dark in [false, true] { try await h.capture("p-after-stopped-before-b-\(dark ? "dark" : "light")", width: 1280, dark: dark, test: self, height: 800) }
            XCTAssertFalse(flow.transcript.contains("Interrupted A thought"), "Unfinished thought is evidence, not future answer history")
            XCTAssertTrue(flow.transcript.contains("[interrupted]") && flow.transcript.contains("[waiting]"))
            XCTAssertTrue(flow.isValid)
            XCTAssertEqual(ComposerWorkMode.current(thread: thread, runtime: owners.primary.runtime, routing: routing), .comparison)
            XCTAssertEqual(ChatSidebarRowPolicy.latestMode(thread: thread, runtime: owners.primary.runtime, routing: routing), .comparison)
            XCTAssertEqual(h.library.composerDraft(for: thread.id).text, "Explain how this short Swift view works.")
            var chooserCalls = 0
            h.mountSpecimen(Root(store: h.store, runtime: owners.primary.runtime, library: h.library,
                controller: owners.primary.controller, skills: h.skills, personas: h.personas,
                selected: [thread], appearance: h.appearance, inspector: false)
                .environment(\.chatModelRouting, routing)
                .environment(\.chooseProjectFolder, { _ in chooserCalls += 1; return nil }), title: "Compare to Agent")
            try await h.capture("p-after-mode-switch-before", width: 1280, dark: false, test: self, height: 800)
            try await h.clickGeometrySurface("composer-mode", index: 0)
            try await Task.sleep(for: .milliseconds(200))
            let popup = try XCTUnwrap(NSApp.windows.first { window in
                guard window.isVisible, window !== h.window, let view = window.contentView else { return false }
                return (try? h.views(in: view).contains { $0.identifier?.rawValue == "conversation.geometry.composer-mode-agent" }) == true
            })
            try await h.clickGeometrySurface("composer-mode-agent", index: 0, in: popup)
            for _ in 0..<100 where chooserCalls == 0 { try await Task.sleep(for: .milliseconds(20)) }
            XCTAssertEqual(chooserCalls, 1)
            XCTAssertTrue(thread.agentMode); XCTAssertNil(thread.projectPath)
            XCTAssertFalse(thread.comparisonEnabledStorage == true)
            XCTAssertEqual(h.library.composerDraft(for: thread.id).text, "Explain how this short Swift view works.")
            for dark in [false, true] { try await h.capture("p-after-agent-cancelled-\(dark ? "dark" : "light")", width: 1280, dark: dark, test: self, height: 800) }
            let views = try h.views(in: XCTUnwrap(h.content))
            XCTAssertEqual(views.filter { $0.identifier?.rawValue == "conversation.geometry.comparison-side-0" }.count, 1)
            XCTAssertFalse(views.contains { $0.identifier?.rawValue == "agent-turn-details" })
            XCTAssertFalse(ComparisonTranscriptPresentation.shows(assistant, records: [record]))
            XCTAssertTrue(ComparisonTranscriptPresentation.shows(user, records: [record]))
            try await owners.shutdown(); try await h.cleanup(); try h.finish(failure: nil)
        } catch { try await owners.shutdown(); try await h.cleanup(); throw error }
    }
}

extension WorkspacePolishUIAcceptanceTests {
    @MainActor func testBuild293DocumentsLexicalSetupAndSourcesNativeSpecimens() async throws {
        let env = ProcessInfo.processInfo.environment
        guard env["LLMINI_TEST_HOST"] == "1", env["LLMINI_BUILD293_DOCUMENTS_SCREENS"] == "1",
              let path = env["LLMINI_WORKSPACE_POLISH_OUTPUT"] else { throw XCTSkip("Build293 Documents specimens require opt-in") }
        let h = try Harness(output: Self.ownedOutput(path))
        let owners = try DualModelRuntimeOwners(store: h.store, appSkillLibrary: h.skills, appPersonaLibrary: h.personas, sharedMemoryStore: PersistentMemoryStore())
        do {
            await h.library.scan(); let model = try XCTUnwrap(h.library.models.first)
            let routing = ChatModelRouting(owners: owners, store: h.store)
            let application = try KnowledgeApplicationCoordinator(store: h.store, owners: owners, routing: routing, library: h.library, localDirectory: nil)
            let thread = try h.makeThread(title: "Documents · built-in search")
            try routing.select(model, use: .single, for: thread)
            // This native layout host has a declared metadata-only model. The
            // actual source indexing below uses the production owner/reader.
            try h.store.saveModelChoice(.init(model: model, use: .retrievalText), for: thread, commit: {})
            func mount() {
                h.mountSpecimen(KnowledgeSettingsView(thread: thread, application: application, routing: routing)
                    .environment(\.inspectsConversationGeometry, true), title: "Build293 Documents · actual setup")
            }
            mount()
            for dark in [false, true] {
                try await h.capture("d-setup-\(dark ? "dark" : "light")", width: 560, dark: dark, test: self, height: 652)
                // In-process AX omits this visible SwiftUI disclosure label.
                // Measure its retained native view and the collapsed controls.
                let views = try h.views(in: XCTUnwrap(h.content))
                func count(_ name: String) -> Int {
                    views.filter { $0.identifier?.rawValue == "conversation.geometry." + name }.count
                }
                XCTAssertEqual(count("documents-semantic-options"), 1)
                XCTAssertEqual(count("documents-encoder"), 0)
                XCTAssertEqual(count("documents-enable"), 0)
            }
            let source = h.project.appendingPathComponent("documents")
            let facts = try Build293DocumentsFixture.write(to: source)
            try Data().write(to: source.appendingPathComponent("empty.txt"))
            try Data([0xff]).write(to: source.appendingPathComponent("photo.png"))
            try application.selectFolder(source, chat: thread.runtimeDescriptor.identity)
            try await application.refresh(chat: thread.runtimeDescriptor.identity)
            let state = try application.state(thread.runtimeDescriptor.identity)
            XCTAssertEqual(state.backend, .lexical); XCTAssertNil(state.encoderSelection)
            XCTAssertEqual(Set(state.generation?.documents.map(\.path) ?? []), Set(facts.keys))
            XCTAssertEqual(state.generation?.skipped.count, 2)
            mount()
            try await Task.sleep(for: .milliseconds(300))
            if let content = h.content, let scroll = try h.views(in: content).compactMap({ $0 as? NSScrollView }).first,
               let document = scroll.documentView {
                scroll.contentView.scroll(to: NSPoint(x: 0, y: max(0, document.bounds.height - scroll.contentView.bounds.height)))
                scroll.reflectScrolledClipView(scroll.contentView)
            }
            for dark in [false, true] { try await h.capture("d-indexed-skips-\(dark ? "dark" : "light")", width: 560, dark: dark, test: self, height: 652) }
            let receipt = try await application.coordinator.retrieveLexical("archive access code", runID: UUID(), access: application.coordinator.access(for: thread.runtimeDescriptor.identity))
            let reference = try KnowledgeCitationReference(receipt: receipt)
            h.mountSpecimen(VStack(alignment: .leading, spacing: 20) {
                Text("Sources · five real extracted files").font(.headline)
                KnowledgeCitationButtons(data: try? JSONEncoder().encode(reference), identity: thread.runtimeDescriptor.identity)
            }.padding(24).environment(\.knowledgeApplication, application).environment(\.inspectsConversationGeometry, true), title: "Build293 Documents · actual source buttons")
            for dark in [false, true] { try await h.capture("d-sources-\(dark ? "dark" : "light")", width: 680, dark: dark, test: self, height: 420) }
            let pdfID = try XCTUnwrap(receipt.hits.first { $0.document.format == .pdf }?.citationID)
            try await h.clickGeometrySurface("knowledge-source-" + pdfID, index: 0)
            try await Task.sleep(for: .milliseconds(300))
            let sheet = try XCTUnwrap(h.window?.attachedSheet)
            let sheetContent = try XCTUnwrap(sheet.contentView)
            sheetContent.layoutSubtreeIfNeeded()
            let pageImages = try h.views(in: sheetContent).compactMap { $0 as? NSImageView }.filter { $0.image != nil }
            XCTAssertFalse(pageImages.isEmpty)
            for image in pageImages { XCTAssertLessThanOrEqual(image.bounds.width, sheetContent.bounds.width) }
            for dark in [false, true] {
                sheet.appearance = NSAppearance(named: dark ? .darkAqua : .aqua)
                try await Task.sleep(for: .milliseconds(300))
                let available = try await SCShareableContent.currentProcess
                let owned = try XCTUnwrap(available.windows.first { $0.windowID == CGWindowID(sheet.windowNumber) && $0.owningApplication?.processID == getpid() })
                let configuration = SCStreamConfiguration()
                configuration.width = Int(sheet.frame.width); configuration.height = Int(sheet.frame.height)
                configuration.showsCursor = false; configuration.ignoreShadowsSingleWindow = true
                let image = try await SCScreenshotManager.captureImage(contentFilter: SCContentFilter(desktopIndependentWindow: owned), configuration: configuration)
                let png = try XCTUnwrap(NSBitmapImageRep(cgImage: image).representation(using: .png, properties: [:]))
                let name = "d-pdf-preview-\(dark ? "dark" : "light")"
                try png.write(to: h.output.appendingPathComponent(name + ".png"), options: .withoutOverwriting)
                let attachment = XCTAttachment(data: png, uniformTypeIdentifier: "public.png")
                attachment.name = name; attachment.lifetime = .keepAlways; add(attachment)
            }
            try await h.clickGeometrySurface("knowledge-preview-done", index: 0, in: sheet)
            XCTAssertFalse(owners.admission.hasAuxiliaryReservation)
            XCTAssertEqual(owners.primary.runtime.engine._generationStreamStartCountForTesting, 0)
            await application.cancelAndJoin(); try await owners.shutdown(); try await h.cleanup(); try h.finish(failure: nil)
        } catch { try? await owners.shutdown(); try? await h.cleanup(); throw error }
    }
}

extension WorkspacePolishUIAcceptanceTests {
    @MainActor func testBuild293ScheduledModesAndTaskGrantNativeSpecimens() async throws {
        let env = ProcessInfo.processInfo.environment
        guard env["LLMINI_TEST_HOST"] == "1", env["LLMINI_BUILD293_SCHEDULE_SCREENS"] == "1",
              let path = env["LLMINI_WORKSPACE_POLISH_OUTPUT"] else { throw XCTSkip("Isolated scheduled mode specimens require opt-in") }
        let h = try Harness(output: Self.ownedOutput(path))
        do {
            await h.library.scan()
            let thread = try h.store.createThread(mode: .local)
            thread.title = "Scheduled task modes"
            try h.store.authorizeProjectRoot(WorkspaceRootValidator.validatedDirectory(h.project), for: thread,
                projectAccessMode: .askBeforeChanges, workspaceAccessMode: .trustReads)
            thread.agentInstructionsEnabled = false; thread.userMemoryEnabled = false; thread.projectMemoryEnabled = false
            // This positive UI specimen scripts only macOS permission readiness;
            // the retained t-native-a lane proves the real denied-OS state.
            // No native Computer action/model generation occurs in this method.
            let uiRuntime = RuntimeCoordinator(engine: h.runtime.engine, runSupervisor: RunSupervisor(),
                computerApps: ComputerAppCoordinator(permissions: ComposerFixturePermissions()))
            let coordinator = ScheduledTaskCoordinator(store: h.store, environment: .init(
                lane: { _ in .init(runtime: uiRuntime, controller: h.controller) }, model: { _ in h.library.models.first }),
                defaults: MemoryOnlyTestDefaults(), managesPower: false)
            let app = ComputerAppChoice(bundleIdentifier: "io.github.abgitdev.llmmini.computer-use-fixture", applicationName: "Scheduled Computer Fixture")
            XCTAssertTrue(uiRuntime.computerApps.availableApps().contains(app), "Only the independently running owned fixture may be allowed")
            for dark in [false, true] {
                for mode in ScheduledTaskMode.allCases {
                    h.mountSpecimen(ScheduleTaskSheet(thread: thread, coordinator: coordinator,
                        initialInstructions: "Inspect the selected application tomorrow and report its current state.", initialMode: mode, initialApplication: mode == .computer ? app : nil)
                        .environment(uiRuntime).environment(h.library).environment(\.inspectsConversationGeometry, true)
                        .preferredColorScheme(dark ? .dark : .light), title: "Schedule a task")
                    let prefix = "t-\(mode.rawValue)-\(dark ? "dark" : "light")"
                    // The dialog is one screen: every option is visible without scrolling.
                    try await h.capture(prefix + "-top", width: 900, dark: dark, test: self, height: 820)
                    if mode == .computer {
                        try await h.clickGeometrySurface("schedule-allow-app", index: 0)
                        try await h.capture(prefix + "-allowed", width: 900, dark: dark, test: self, height: 820)
                        let before = coordinator.tasks.count
                        try await h.clickGeometrySurface("schedule-save", index: 0)
                        // Save dismisses this standalone sheet host. Inspect the
                        // persisted task and capture its actual card below.
                        XCTAssertEqual(coordinator.tasks.count, before + 1)
                        let task = try XCTUnwrap(coordinator.tasks.last)
                        let grant = try XCTUnwrap(ScheduledComputerGrant.decode(task.computerGrantData))
                        XCTAssertEqual(grant.taskID, task.id); XCTAssertEqual(grant.ownerChatID, thread.id)
                        XCTAssertEqual(grant.observationModeStorage, "accessibleText")
                        XCTAssertNil(uiRuntime.computerApps.access(for: thread.runtimeDescriptor))
                    }
                }
                h.mountSpecimen(ScheduledTasksView(coordinator: coordinator).environment(uiRuntime).environment(\.inspectsConversationGeometry, true)
                    .preferredColorScheme(dark ? .dark : .light), title: "Scheduled tasks")
                try await h.capture("t-task-card-\(dark ? "dark" : "light")", width: 900, dark: dark, test: self, height: 780)
                let before = try Dictionary(uniqueKeysWithValues: coordinator.tasks.map {
                    ($0.id, try XCTUnwrap(ScheduledComputerGrant.decode($0.computerGrantData)).revision)
                })
                // The app is allowed again in the task's own dialog, and saved with it.
                let edited = try XCTUnwrap(coordinator.tasks.first)
                h.mountSpecimen(ScheduleTaskSheet(thread: thread, coordinator: coordinator, editing: edited)
                    .environment(uiRuntime).environment(h.library).environment(\.inspectsConversationGeometry, true)
                    .preferredColorScheme(dark ? .dark : .light), title: "Edit scheduled task")
                try await h.clickGeometrySurface("schedule-allow-app", index: 0)
                try await h.clickGeometrySurface("schedule-save", index: 0)
                let changed = try coordinator.tasks.filter { try ScheduledComputerGrant.decode($0.computerGrantData)?.revision != before[$0.id] }
                XCTAssertEqual(changed.count, 1, "One explicit Allow in a task's dialog revises only that task's grant")
                XCTAssertNil(uiRuntime.computerApps.access(for: thread.runtimeDescriptor))
            }
            XCTAssertEqual(coordinator.tasks.count, 2)
            // Metadata specimens exercise ended schedules with unsuccessful
            // results; these rows are deliberately not claimed as executed work.
            for (task, status) in zip(coordinator.tasks, [ScheduledTaskRunStatus.skipped, .failed]) {
                let result = ScheduledTaskRun(scheduledFor: .now, status: status,
                    detail: status == .skipped ? "Fixture: app access was revoked." : "Fixture: the application was unavailable.", targetThreadID: thread.id)
                let context = try XCTUnwrap(task.modelContext)
                context.insert(result); result.task = task; task.runs.append(result)
                task.state = .finished; task.nextRunAt = nil; task.lastRunAt = .now
                try context.save()
            }
            for dark in [false, true] {
                h.mountSpecimen(ScheduledTasksView(coordinator: coordinator).environment(uiRuntime).environment(\.inspectsConversationGeometry, true)
                    .preferredColorScheme(dark ? .dark : .light), title: "Scheduled tasks · fixture outcomes")
                try await h.capture("t-ended-unsuccessful-\(dark ? "dark" : "light")", width: 900, dark: dark, test: self, height: 780)
            }
            for task in coordinator.tasks { try coordinator.revokeAppAccess(task); XCTAssertNil(task.computerGrantData) }
            try await uiRuntime.shutdown()
            try await h.cleanup(); try h.finish(failure: nil)
        } catch { try await h.cleanup(); throw error }
    }
}

extension WorkspacePolishUIAcceptanceTests {
    @MainActor func testBuild293ChatComposerThinkingIsVisibleAndOnlyExplicitClicksChangeSettings() async throws {
        let env = ProcessInfo.processInfo.environment
        guard env["LLMINI_TEST_HOST"] == "1", env["LLMINI_BUILD293_CHAT_THINKING"] == "1",
              let path = env["LLMINI_WORKSPACE_POLISH_OUTPUT"] else { throw XCTSkip("Isolated Chat Thinking specimens require opt-in") }
        let h = try Harness(output: Self.ownedOutput(path))
        do {
            let thread = try h.makeThread(title: "Chat reasoning")
            thread.agentMode = false; thread.councilEnabled = false
            for state in ["binary-on", "binary-off", "effort", "always", "unknown", "cold-other-model"] {
                await h.runtime.engine.unload()
                let effort = state == "effort", required = state == "always", unknown = state == "unknown"
                let model = DiscoveredModel(name: "Chat fixture", inspection: .init(canonicalURL: h.fixture.appendingPathComponent("chat-"+state),
                    format: .mlxSafetensors, architecture: "fixture", kind: .llm,
                    capabilities: .init(thinkingControl: required ? .unavailable : unknown ? .unknown : .declared,
                        reasoningEffortControl: effort ? .declared : required ? .declared : .unknown,
                        reasoningStrengths: effort ? [.low, .high] : []),
                    weightLayout: nil, sizeBytes: 1, incompatibilities: [], preOpensThinking: false, directEntryCount: 0, isModelPackage: true))
                let library = ModelLibrary(rootPaths: [], persistRootPaths: false, scanner: Catalog(model: model))
                await library.scan(); library.selectedModelID = model.id
                let loaded = state == "cold-other-model" ? DiscoveredModel(name: "Other mandatory model", inspection: .init(
                    canonicalURL: h.fixture.appendingPathComponent("other"), format: .mlxSafetensors, architecture: "fixture", kind: .llm,
                    capabilities: .init(thinkingControl: .unavailable, reasoningEffortControl: .declared), weightLayout: nil,
                    sizeBytes: 1, incompatibilities: [], preOpensThinking: false, directEntryCount: 0, isModelPackage: true)) : model
                h.runtime.engine._installLoadedMetadataForTesting(loaded, tokensPerSecond: 1, simulatesLoadedContainer: true)
                // Match the existing automatic profile adoption before taking
                // the baseline; the new control itself must not adopt anything.
                ModelProfileDefaults.applyIfNeeded(to: thread, model: model)
                thread.thinkingEnabled = state != "binary-off"
                thread.reasoningStrengthStorage = state == "binary-off" ? "off:xhigh" : "recommended:medium"
                let before = ChatSettingsSnapshot(thread)
                for dark in [false, true] {
                    h.mountSpecimen(ConversationView(thread: thread, controller: h.controller, bottomDockHeight: 0, agentBarLayout: .inlineWorkspace)
                        .environment(h.runtime).environment(h.store).environment(library).environment(h.skills).environment(h.personas)
                        .environment(\.inspectsConversationGeometry, true), title: "Chat Thinking")
                    let name = "r-chat-\(state)-\(dark ? "dark" : "light")"
                    try await h.capture(name, width: dark ? 700 : 1280, dark: dark, test: self, height: 760)
                    let ocr = VNRecognizeTextRequest(); ocr.recognitionLevel = .accurate
                    try VNImageRequestHandler(url: h.output.appendingPathComponent(name+".png")).perform([ocr])
                    let text = (ocr.results ?? []).compactMap { $0.topCandidates(1).first?.string }.joined(separator: " ").lowercased()
                    XCTAssertTrue(text.contains("thinking"), text)
                    XCTAssertFalse(text.contains("tokens per step")); XCTAssertEqual(ChatSettingsSnapshot(thread), before)
                    if state == "cold-other-model" { XCTAssertFalse(text.contains("always on")) }
                    if state == "effort" {
                        try await h.clickGeometrySurface("composer-thinking", index: 0)
                        XCTAssertEqual(ChatSettingsSnapshot(thread), before, "Opening the level menu must not normalize an untouched recommendation")
                        NSApp.sendAction(#selector(NSResponder.cancelOperation(_:)), to: nil, from: nil)
                    }
                }
                if state == "binary-on" {
                    func choose(_ id: String) async throws {
                        try await h.clickGeometrySurface("composer-thinking", index: 0)
                        try await Task.sleep(for: .milliseconds(100))
                        let choices = NSApp.windows.compactMap(\.contentView).flatMap { introductionNodes($0) }
                        XCTAssertTrue(try XCTUnwrap(choices.first { $0.identifier == "composer.thinking." + id }).press())
                        try await Task.sleep(for: .milliseconds(100))
                    }
                    try await choose("none")
                    XCTAssertFalse(thread.thinkingEnabled); XCTAssertEqual(thread.reasoningStrengthStorage, "off:medium")
                    try await choose("medium")
                    XCTAssertTrue(thread.thinkingEnabled); XCTAssertEqual(thread.reasoningStrengthStorage, "medium")
                }
            }
            try await h.cleanup(); try h.finish(failure: nil)
        } catch { try await h.cleanup(); throw error }
    }
}


extension WorkspacePolishUIAcceptanceTests {
    @MainActor func testBuild293IntroductionReplayImmediatelyAndSettingsPreservesPage() async throws {
        let env = ProcessInfo.processInfo.environment
        guard env["LLMINI_BUILD293_OSS_SCREENS"] == "1", let path = env["LLMINI_WORKSPACE_POLISH_OUTPUT"] else {
            throw XCTSkip("Isolated introduction replay requires opt-in")
        }
        let h = try Harness(output: Self.ownedOutput(path + "-replay"))
        NSApp.accessibilitySetValue(true, forAttribute: NSAccessibility.Attribute(rawValue: "AXManualAccessibility"))
        NSApp.accessibilitySetValue(true, forAttribute: NSAccessibility.Attribute(rawValue: "AXEnhancedUserInterface"))
        defer {
            NSApp.accessibilitySetValue(false, forAttribute: NSAccessibility.Attribute(rawValue: "AXManualAccessibility"))
            NSApp.accessibilitySetValue(false, forAttribute: NSAccessibility.Attribute(rawValue: "AXEnhancedUserInterface"))
        }
        let defaults = MemoryOnlyTestDefaults()
        let introduction = AppIntroduction(defaults: defaults, existingInstallation: true)
        do {
            h.mountSpecimen(Root(store: h.store, runtime: h.runtime, library: h.library, controller: h.controller,
                skills: h.skills, personas: h.personas, selected: [], appearance: h.appearance, inspector: false)
                .environment(\.appIntroduction, introduction), title: "Introduction replay")
            if !NSRunningApplication.current.isFinishedLaunching { NSApp.finishLaunching() }
            if env["LLMINI_NATIVE_OFFSCREEN"] != "1" {
                NSApp.activate(ignoringOtherApps: true)
                h.window?.makeKeyAndOrderFront(nil)
            }
            try await h.capture("replay-start", width: 1100, dark: false, test: self)
            func nodes() -> [IntroductionAXNode] {
                var window = h.window
                while let sheet = window?.attachedSheet { window = sheet }
                return window?.contentView.map { introductionNodes($0) } ?? []
            }
            func press(_ identifier: String) throws {
                XCTAssertTrue(try XCTUnwrap(nodes().first { $0.identifier == identifier }, identifier).press())
            }
            func waitFor(_ identifier: String) async throws -> Bool {
                for _ in 0..<40 {
                    if nodes().contains(where: { $0.identifier == identifier }) { return true }
                    try await Task.sleep(for: .milliseconds(50))
                }
                return false
            }
            try press("sidebar.settings")
            let settingsAppeared = try await waitFor("settings.replayIntroduction")
            XCTAssertTrue(settingsAppeared)
            for replay in 0..<3 {
                try press("settings.replayIntroduction")
                let appeared = try await waitFor("introduction.title")
                XCTAssertTrue(appeared, "Explicit Settings replay must open immediately, without automatic launch eligibility")
                if !appeared { break }
                try press("introduction.next")
                try await Task.sleep(for: .milliseconds(100))
                try press("introduction.next")
                try await Task.sleep(for: .milliseconds(100))
                try press("introduction.next")
                try await Task.sleep(for: .milliseconds(100))
                let progress = nodes().first { $0.identifier == "introduction.progress" }?.label
                XCTAssertEqual(progress, "Page 4 of 11")
                try press("introduction.settings")
                try await Task.sleep(for: .milliseconds(300))
                // Close the actual nested Settings sheet through its native Done button.
                let done = try XCTUnwrap(nodes().first { $0.label == "Done" && $0.enabled })
                XCTAssertTrue(done.press())
                let resumed = try await waitFor("introduction.title")
                XCTAssertTrue(resumed, "Open in Settings must resume the introduction")
                if !resumed { break }
                XCTAssertEqual(nodes().first { $0.identifier == "introduction.progress" }?.label, progress)
                try press("introduction.skip")
                try await Task.sleep(for: .milliseconds(250))
                if replay < 2 { try press("sidebar.settings"); _ = try await waitFor("settings.replayIntroduction") }
            }
            try press("sidebar.settings")
            _ = try await waitFor("settings.replayIntroduction")
            try press("settings.replayIntroduction")
            let beforeClose = try await waitFor("introduction.title")
            XCTAssertTrue(beforeClose)
            XCTAssertTrue(introduction.isPresenting)
            h.closeWindow()
            try await Task.sleep(for: .milliseconds(250))
            XCTAssertFalse(introduction.isPresenting, "Closing the owning window must release replay ownership")
            XCTAssertFalse(AppIntroduction(defaults: defaults, existingInstallation: true).claimAutomatic(eligible: true))
            let reopened = AppIntroduction(defaults: defaults, existingInstallation: true)
            XCTAssertTrue(reopened.claimReplay()); reopened.dismissed(); XCTAssertTrue(reopened.claimReplay())
            try await h.cleanup(); try h.finish(failure: nil)
        } catch { try await h.cleanup(); throw error }
    }
}


extension WorkspacePolishUIAcceptanceTests {
    @MainActor func testBuild293IntroductionFixedPanelInNarrowAndWideWindows() async throws {
        let env = ProcessInfo.processInfo.environment
        guard env["LLMINI_BUILD293_OSS_SCREENS"] == "1", let path = env["LLMINI_WORKSPACE_POLISH_OUTPUT"] else {
            throw XCTSkip("Isolated introduction window specimens require opt-in")
        }
        let h = try Harness(output: Self.ownedOutput(path + "-widths"))
        do {
            for language in ["en", "ru"] {
                for dark in [false, true] {
                    for width in [700, 1100] {
                        h.mountSpecimen(IntroductionView(language: language, memory: .live(model: nil),
                            openSettings: { _ in }, finish: {}).preferredColorScheme(dark ? .dark : .light), title: "Introduction")
                        try await h.capture("intro-width-\(width)-\(language)-\(dark ? "dark" : "light")",
                            width: CGFloat(width), dark: dark, test: self, height: 632)
                    }
                }
            }
            try await h.cleanup(); try h.finish(failure: nil)
        } catch { try await h.cleanup(); throw error }
    }
}


extension WorkspacePolishUIAcceptanceTests {
    @MainActor func testBuild293IntroductionMemoryHasFixtureIllustration() async throws {
        let env = ProcessInfo.processInfo.environment
        guard env["LLMINI_BUILD293_OSS_SCREENS"] == "1", let path = env["LLMINI_WORKSPACE_POLISH_OUTPUT"] else {
            throw XCTSkip("Isolated introduction illustration requires opt-in")
        }
        let h = try Harness(output: Self.ownedOutput(path + "-memory"))
        do {
            h.mountSpecimen(IntroductionView(language: "en", memory: .init(installedRAM: 32 * 1024 * 1024 * 1024,
                modelName: nil, modelBytes: nil), initialPage: 8, openSettings: { _ in }, finish: {})
                .environment(\.inspectsConversationGeometry, true), title: "Memory introduction")
            try await h.capture("intro-memory-picture", width: 620, dark: false, test: self, height: 632)
            let views = try h.views(in: XCTUnwrap(h.content))
            let picture = try XCTUnwrap(views.first { $0.identifier?.rawValue == "conversation.geometry.introduction-illustration" })
            XCTAssertLessThanOrEqual(picture.bounds.width, 556, "Scaled miniatures must not expand past the introduction's content edges")
            XCTAssertTrue(views.contains { $0.identifier?.rawValue == "conversation.geometry.introduction-illustration"
                && $0.bounds.width > 200 && $0.bounds.height > 100 }, "Every page needs a real UI illustration, including Memory")
            try await h.cleanup(); try h.finish(failure: nil)
        } catch { try await h.cleanup(); throw error }
    }
}

extension WorkspacePolishUIAcceptanceTests {
    @MainActor func testBuild293ComposerTrailingControlsMeetInteriorEdgeInEveryMode() async throws {
        let env = ProcessInfo.processInfo.environment
        guard env["LLMINI_TEST_HOST"] == "1", env["LLMINI_BUILD293_COMPOSER_EDGE"] == "1",
              let path = env["LLMINI_WORKSPACE_POLISH_OUTPUT"] else {
            throw XCTSkip("Build293 composer edge specimens require isolated opt-in")
        }
        let h = try Harness(output: Self.ownedOutput(path))
        let app = ComputerAppChoice(bundleIdentifier: "test.composer.edge", applicationName: "Fixture Notes")
        let permissions = ComposerFixturePermissions()
        let owners = try DualModelRuntimeOwners(store: h.store, appSkillLibrary: h.skills,
            appPersonaLibrary: h.personas, sharedMemoryStore: PersistentMemoryStore(),
            computerAppCoordinators: (
                ComputerAppCoordinator(permissions: permissions, appCatalog: { [app] }),
                ComputerAppCoordinator(permissions: permissions, appCatalog: { [app] })))
        var rows: [[String: Any]] = []
        do {
            func makeModel(_ name: String, filename: String) -> DiscoveredModel {
                DiscoveredModel(name: name, inspection: .init(
                    canonicalURL: h.fixture.appendingPathComponent(filename),
                    format: .gguf, architecture: "fixture", kind: .llm,
                    capabilities: .init(toolCalling: .declared, thinkingControl: .declared,
                        reasoningEffortControl: .declared, reasoningStrengths: [.low, .high]),
                    weightLayout: nil, sizeBytes: 1, incompatibilities: [], preOpensThinking: false,
                    directEntryCount: 1, isModelPackage: true))
            }
            let short = makeModel("Native model", filename: "edge-short.gguf")
            let long = makeModel("Native-model-with-a-long-package-name-for-middle-truncation-4bit", filename: "edge-long.gguf")
            let library = ModelLibrary(rootPaths: [], persistRootPaths: false, scanner: Catalog(models: [short, long]))
            await library.scan(); library.selectedModelID = short.id
            let routing = ChatModelRouting(owners: owners, store: h.store)
            let knowledge = try KnowledgeApplicationCoordinator(store: h.store, owners: owners,
                routing: routing, library: library, localDirectory: nil)
            let thread = try h.makeThread(title: "Composer trailing edge")
            try h.store.authorizeProjectRoot(WorkspaceRootValidator.validatedDirectory(h.project), for: thread,
                projectAccessMode: .askBeforeChanges, workspaceAccessMode: .trustReads)
            thread.thinkingEnabled = true
            thread.reasoningStrength = .low

            func markerRects(_ name: String) throws -> [NSRect] {
                let root = try XCTUnwrap(h.content), window = try XCTUnwrap(h.window)
                return try h.views(in: root).filter { view in
                    view.identifier?.rawValue == "conversation.geometry." + name
                        && view.window === window && !view.isHiddenOrHasHiddenAncestor
                        && view.bounds.width > 0 && view.bounds.height > 0
                }.map { root.convert($0.bounds, from: $0) }.filter { $0.intersects(root.bounds) }
            }
            func oneRect(_ name: String) throws -> NSRect {
                let values = try markerRects(name)
                XCTAssertEqual(values.count, 1, "One visible native \(name) expected")
                return try XCTUnwrap(values.first, "Missing visible native \(name)")
            }
            func rect(_ value: NSRect) -> [CGFloat] {
                [value.minX, value.minY, value.width, value.height]
            }
            let cases: [(String, DiscoveredModel, [ComposerWorkMode], [Bool])] = [
                ("short", short, ComposerWorkMode.allCases, [false, true]),
                ("long", long, [.chat, .agent], [true])
            ]
            for (length, model, modes, themes) in cases {
                for mode in modes {
                    h.closeWindow()
                    // Explicitly leave any prior Computer grant and reset saved
                    // modes through the same production transition as the UI.
                    try routing.select(model, use: .single, for: thread, composerMode: .chat)
                    try ComposerWorkModeSelection.select(mode, application: mode == .computer ? app : nil,
                        thread: thread, runtime: owners.primary.runtime, store: h.store,
                        routing: routing, library: library)
                    if mode == .agent {
                        try h.store.updateChatSettings(thread, operation: "set synthetic composer permission") {
                            ProjectAccessPolicy.apply(.allowCommands, to: $0)
                        }
                    }
                    if mode == .comparison {
                        try routing.selectComparisonSide(model, side: 0, for: thread, library: library)
                        try routing.selectComparisonSide(model, side: 1, for: thread, library: library)
                    }
                    XCTAssertEqual(ComposerWorkMode.current(thread: thread, runtime: owners.primary.runtime, routing: routing), mode)
                    for dark in themes {
                        for width in [700, 1100] {
                            h.mountSpecimen(RoutedConversationPane(thread: thread,
                                fallbackController: owners.primary.controller, bottomDockHeight: 0,
                                agentBarLayout: .inlineWorkspace)
                                .environment(owners.primary.runtime).environment(h.store).environment(library)
                                .environment(h.skills).environment(h.personas)
                                .environment(\.chatModelRouting, routing).environment(\.knowledgeApplication, knowledge)
                                .environment(\.inspectsConversationGeometry, true)
                                .preferredColorScheme(dark ? .dark : .light), title: "Build293 composer trailing edge")
                            let name = "g9-\(length)-\(mode.rawValue)-\(width)-\(dark ? "dark" : "light")"
                            try await h.capture(name, width: CGFloat(width), dark: dark, test: self, height: 760)
                            let composer = try oneRect("composer")
                            let expected = composer.maxX - ConversationLayoutMetrics.surfaceInset
                            var row: [String: Any] = ["name": name, "mode": mode.rawValue,
                                "modelName": model.name, "width": width, "dark": dark,
                                "composer": rect(composer), "expectedTrailingX": expected,
                                "nativeInferenceRan": false]
                            // Send is the last control of the composer's wrapping row and ends
                            // at the interior trailing edge; the model, or Compare's controls, sit
                            // one control gap before it.
                            let send = try oneRect("composer-send")
                            row["send"] = rect(send)
                            XCTAssertEqual(send.maxX, expected, accuracy: 1,
                                "\(mode.rawValue): Send must reach the interior trailing edge")
                            let beforeSend = send.minX - ComposerControlMetrics.spacing
                            if mode == .comparison {
                                let controls = try oneRect("composer-comparison-controls")
                                let left = try oneRect("comparison-picker-0"), right = try oneRect("comparison-picker-1")
                                row["trailingControls"] = rect(controls)
                                row["trailingGap"] = beforeSend - controls.maxX
                                row["comparisonPickers"] = [rect(left), rect(right)]
                                XCTAssertEqual(controls.maxX, beforeSend, accuracy: 1,
                                    "Compare composer controls must end one gap before Send")
                                XCTAssertEqual(try markerRects("composer-model-label").count, 0)
                                XCTAssertEqual(try markerRects("composer-thinking").count, 0)
                            } else {
                                let label = try oneRect("composer-model-label"), slot = try oneRect("composer-model-slot")
                                let thinking = try markerRects("composer-thinking")
                                // The model's state is the mark before its name; there is no chevron.
                                XCTAssertEqual(try markerRects("composer-model-chevron").count, 0)
                                let state = try oneRect("composer-model-state")
                                row["modelLabel"] = rect(label); row["modelSlot"] = rect(slot)
                                row["modelState"] = rect(state)
                                row["trailingGap"] = beforeSend - label.maxX
                                row["slotTrailingGap"] = beforeSend - slot.maxX
                                row["reservedTrailingGap"] = slot.maxX - label.maxX
                                row["thinking"] = thinking.map(rect)
                                XCTAssertEqual(state.minX, label.minX, accuracy: 1, "The state mark begins the model control")
                                let interior = composer.insetBy(dx: ConversationLayoutMetrics.surfaceInset - 1, dy: 0)
                                XCTAssertTrue(interior.contains(label), "The model label must remain inside the composer interior")
                                for value in thinking { XCTAssertTrue(interior.contains(value)) }
                                XCTAssertEqual(label.maxX, beforeSend, accuracy: 1,
                                    "\(mode.rawValue): the model name must end one gap before Send")
                                XCTAssertEqual(slot.maxX, beforeSend, accuracy: 1,
                                    "\(mode.rawValue): the model slot must stay trailing when the row wraps")
                                XCTAssertEqual(thinking.count, ComposerThinkingSlot.shows(mode) ? 1 : 0,
                                    "Chat, Agent and Computer have Thinking; no hidden Thinking reservation belongs to other modes")
                                XCTAssertLessThanOrEqual(label.width, 321, "The existing model-name width bound must remain")
                                XCTAssertGreaterThan(label.width, 40)
                                if let thinking = thinking.first {
                                    XCTAssertFalse(thinking.intersects(label), "Thinking and model content must not overlap")
                                }
                            }
                            rows.append(row)
                        }
                    }
                }
            }
            XCTAssertEqual(rows.count, 28)
            let data = try JSONSerialization.data(withJSONObject: ["cases": rows,
                "specimenCount": rows.count, "productionRoutedPane": true,
                "ownerStoreOpened": false, "nativeInferenceRan": false], options: [.prettyPrinted, .sortedKeys])
            try data.write(to: h.output.appendingPathComponent("g9-composer-geometry.json"), options: .withoutOverwriting)
            XCTAssertFalse(owners.primary.runtime.engine.isModelLoaded)
            XCTAssertFalse(owners.secondary.runtime.engine.isModelLoaded)
            try await owners.shutdown(); try await h.cleanup(); try h.finish(failure: nil)
        } catch {
            if !rows.isEmpty {
                let partial = try? JSONSerialization.data(withJSONObject: ["cases": rows,
                    "failure": String(describing: error)], options: [.prettyPrinted, .sortedKeys])
                try? partial?.write(to: h.output.appendingPathComponent("g9-composer-partial.json"))
            }
            try await owners.shutdown(); try await h.cleanup(); throw error
        }
    }
}


extension WorkspacePolishUIAcceptanceTests {
    @MainActor func testBuild293ComparisonSideStopAndRuntimeMetricsNativeSpecimens() async throws {
        let env = ProcessInfo.processInfo.environment
        guard env["LLMINI_BUILD293_E4_SCREENS"] == "1", let path = env["LLMINI_WORKSPACE_POLISH_OUTPUT"] else {
            throw XCTSkip("Isolated Compare Stop and metric controls require opt-in")
        }
        let h = try Harness(output: Self.ownedOutput(path))
        do {
            await h.library.scan(); let model = try XCTUnwrap(h.library.models.first)
            let thread = try h.makeThread(title: "Compare individual answers")
            let pair = ComparisonConfiguration(left: try .init(model: model, use: .single), right: try .init(model: model, use: .single))
            let record = AgentRunRecord(kind: "comparison", goal: "One question for A and B", status: .running, thread: thread)
            let context = try XCTUnwrap(thread.modelContext); context.insert(record); thread.runRecords.append(record)
            var flow = ComparisonFlowState(pair: pair, question: record.goal, models: [model, model],
                settings: [TextAnswerSettings(ChatRunSettings(thread: thread, model: model)), TextAnswerSettings(ChatRunSettings(thread: thread, model: model))])
            flow.sides[0].status = .running; flow.sides[0].raw = "<think>Reviewing the question."
            flow.sides[0].metrics = .init(promptTokens: 100, generatedTokens: 40, decodeSeconds: 2)
            flow.sides[0].contextLimit = 8192
            record.comparisonState = flow
            var stopped: [Int] = []
            h.mountSpecimen(VStack(alignment: .leading, spacing: 24) {
                ComparisonTurnView(record: record, onStopSide: { side in
                    stopped.append(side)
                    var saved = record.comparisonState!
                    saved.sides[side].status = .interrupted; saved.sides[side].released = true
                    if side == 0 {
                        saved.sides[1].status = .running; saved.sides[1].raw = "B is answering the same question."
                        saved.sides[1].metrics = .init(promptTokens: 200, generatedTokens: 50, decodeSeconds: 2)
                        saved.sides[1].contextLimit = 4096
                    }
                    record.comparisonState = saved
                })
                RuntimeDetailsPanel(thread: thread)
            }.padding(24).frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
                .background(LLMiniUI.canvas).environment(h.runtime)
                .environment(\.inspectsConversationGeometry, true), title: "Build293 Compare Stop and actual metrics")
            for dark in [false, true] {
                try await h.capture("e4-a-running-\(dark ? "dark" : "light")", width: 1100, dark: dark, test: self, height: 650)
            }
            try await h.clickGeometrySurface("comparison-stop-0", index: 0)
            XCTAssertEqual(stopped, [0]); XCTAssertEqual(record.comparisonState?.sides[1].status, .running)
            for dark in [false, true] {
                try await h.capture("e4-b-running-\(dark ? "dark" : "light")", width: 1100, dark: dark, test: self, height: 650)
            }
            let side = try XCTUnwrap(ComparisonRuntimePresentation.latest(thread: thread))
            XCTAssertEqual(side.id, 1); XCTAssertEqual(ComparisonRuntimePresentation.contextUsed(side), 250)
            XCTAssertEqual(ComparisonRuntimePresentation.speed(side), 25)
            let views = try h.views(in: XCTUnwrap(h.content))
            XCTAssertEqual(views.filter { $0.identifier?.rawValue == "conversation.geometry.comparison-stop-0" }.count, 0)
            XCTAssertEqual(views.filter { $0.identifier?.rawValue == "conversation.geometry.comparison-stop-1" }.count, 1)
            try await h.clickGeometrySurface("comparison-stop-1", index: 0)
            XCTAssertEqual(stopped, [0, 1])
            try await h.cleanup(); try h.finish(failure: nil)
        } catch { try? await h.cleanup(); try? h.finish(failure: error); throw error }
    }
}

extension WorkspacePolishUIAcceptanceTests {
    @MainActor func testBuild293AgentAndComputerComposerThinkingLevelsAndExplicitLowSelection() async throws {
        let env = ProcessInfo.processInfo.environment
        guard env["LLMINI_TEST_HOST"] == "1", env["LLMINI_BUILD293_CHAT_THINKING"] == "1",
              let path = env["LLMINI_WORKSPACE_POLISH_OUTPUT"] else { throw XCTSkip("Isolated Agent and Computer Thinking specimens require opt-in") }
        let h = try Harness(output: Self.ownedOutput(path))
        let app = ComputerAppChoice(bundleIdentifier: "com.example.MetadataBrowser", applicationName: "Browser fixture")
        let computer = ComputerAppCoordinator(permissions: ComposerFixturePermissions(), appCatalog: { [app] })
        let runtime = RuntimeCoordinator(engine: h.runtime.engine, runSupervisor: RunSupervisor(), computerApps: computer)
        NSApp.accessibilitySetValue(true, forAttribute: NSAccessibility.Attribute(rawValue: "AXManualAccessibility"))
        NSApp.accessibilitySetValue(true, forAttribute: NSAccessibility.Attribute(rawValue: "AXEnhancedUserInterface"))
        defer {
            NSApp.accessibilitySetValue(false, forAttribute: NSAccessibility.Attribute(rawValue: "AXManualAccessibility"))
            NSApp.accessibilitySetValue(false, forAttribute: NSAccessibility.Attribute(rawValue: "AXEnhancedUserInterface"))
        }
        do {
            await h.library.scan()
            let model = try XCTUnwrap(h.library.models.first)
            runtime.engine._installLoadedMetadataForTesting(model, tokensPerSecond: 1, simulatesLoadedContainer: true)
            for mode in [ComposerWorkMode.agent, .computer] {
                let thread = try h.makeThread(title: mode.title + " reasoning")
                try h.store.authorizeProjectRoot(WorkspaceRootValidator.validatedDirectory(h.project), for: thread,
                    projectAccessMode: .askBeforeChanges, workspaceAccessMode: .trustReads)
                thread.agentMode = mode == .agent
                if mode == .computer { try computer.allow(app, for: thread.runtimeDescriptor) }
                ModelProfileDefaults.applyIfNeeded(to: thread, model: model)
                thread.thinkingEnabled = true; thread.reasoningStrengthStorage = "recommended:medium"
                let before = ChatSettingsSnapshot(thread)
                for dark in [false, true] {
                    h.mountSpecimen(ConversationView(thread: thread, controller: h.controller, bottomDockHeight: 0, agentBarLayout: .inlineWorkspace)
                        .environment(runtime).environment(h.store).environment(h.library).environment(h.skills).environment(h.personas)
                        .environment(\.inspectsConversationGeometry, true), title: mode.title + " Thinking")
                    let name = "h3-\(mode.rawValue)-medium-\(dark ? "dark" : "light")"
                    try await h.capture(name, width: dark ? 700 : 1280, dark: dark, test: self, height: 760)
                    let markers = try h.views(in: XCTUnwrap(h.content)).filter { $0.identifier?.rawValue == "conversation.geometry.composer-thinking" }
                    XCTAssertEqual(markers.count, 1, "Thinking must be visible beside the model in \(mode)")
                    XCTAssertEqual(ChatSettingsSnapshot(thread), before, "Mounting must preserve defaults and sampling")
                    guard !markers.isEmpty else { continue }
                    let request = VNRecognizeTextRequest(); request.recognitionLevel = .accurate
                    try VNImageRequestHandler(url: h.output.appendingPathComponent(name + ".png")).perform([request])
                    let text = (request.results ?? []).compactMap { $0.topCandidates(1).first?.string }.joined(separator: " ").lowercased()
                    XCTAssertTrue(text.contains("thinking")); XCTAssertTrue(text.contains("medium"), text)
                }
                guard try h.views(in: XCTUnwrap(h.content)).contains(where: { $0.identifier?.rawValue == "conversation.geometry.composer-thinking" }) else { continue }
                try await h.clickGeometrySurface("composer-thinking", index: 0)
                XCTAssertEqual(ChatSettingsSnapshot(thread), before, "Opening the menu must not adopt a recommendation")
                let low = try XCTUnwrap(NSApp.windows.filter(\.isVisible).compactMap(\.contentView).flatMap { introductionNodes($0) }
                    .first { $0.identifier == "composer.thinking.low" })
                XCTAssertTrue(low.press())
                try await Task.sleep(for: .milliseconds(200))
                XCTAssertEqual(thread.reasoningStrength, .low); XCTAssertTrue(thread.thinkingEnabled)
                XCTAssertEqual(thread.reasoningStrengthStorage, "low")
                XCTAssertEqual(ReasoningBudgetPolicy.agentTokens(thinkingEnabled: thread.thinkingEnabled,
                    level: thread.reasoningStrength, provider: runtime.engine.provider), 4096)
                for dark in [false, true] {
                    try await h.capture("h3-\(mode.rawValue)-low-\(dark ? "dark" : "light")", width: dark ? 700 : 1280, dark: dark, test: self, height: 760)
                }
                try await h.clickGeometrySurface("composer-thinking", index: 0)
                let off = try XCTUnwrap(NSApp.windows.filter(\.isVisible).compactMap(\.contentView).flatMap { introductionNodes($0) }
                    .first { $0.identifier == "composer.thinking.none" })
                XCTAssertTrue(off.press())
                try await Task.sleep(for: .milliseconds(200))
                XCTAssertFalse(thread.thinkingEnabled); XCTAssertEqual(thread.reasoningStrengthStorage, "off:low")
            }
            await runtime.engine.unload()
            try await h.cleanup(); try h.finish(failure: nil)
        } catch { await runtime.engine.unload(); try await h.cleanup(); throw error }
    }
}

private final class P1BPickerReads: @unchecked Sendable {
    private let lock = NSLock()
    private var storage: [String] = []
    func record(_ value: String) { lock.withLock { storage.append(value) } }
    var values: [String] { lock.withLock { storage } }
}

extension WorkspacePolishUIAcceptanceTests {
    @MainActor
    func testP1CNativeProjectControlUsesOnlyPublishedRootUntilFreshAdmission() async throws {
        let output = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent(".local/verification/p1c/root-native/\(UUID())")
        try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
        let h = try Harness(output: output)
        defer { h.closeWindow() }
        do {
            let thread = try h.makeThread(title: "Prepared project")
            thread.agentMode = true; thread.projectPath = h.project.path
            let fresh = ProjectFolderSelection.status(h.project.path)
            ProjectFolderPresentation.shared.replaceFromAdmission(h.project.path, status: fresh)
            XCTAssertNotNil(ProjectFolderSelection.presentationPath(h.project.path))
            try FileManager.default.removeItem(at: h.project)
            let reads = P1BPickerReads()
            await WorkspaceRootValidator.$validationObserver.withValue({
                if Thread.isMainThread { reads.record("main-root-validation") }
            }) {
                h.mountSpecimen(ProjectControl(thread: thread, isGenerating: false, projectRebindRequest: .constant(nil))
                    .environment(h.runtime).environment(h.store).environment(h.library), title: "P1C prepared project")
                h.window?.orderOut(nil)
                h.content?.layoutSubtreeIfNeeded()
                try? await Task.sleep(for: .milliseconds(150))
                h.content?.layoutSubtreeIfNeeded()
            }
            XCTAssertTrue(reads.values.isEmpty, "Native root display must not reopen the filesystem")
            let view = try XCTUnwrap(h.content)
            let bitmap = try XCTUnwrap(view.bitmapImageRepForCachingDisplay(in: view.bounds))
            view.cacheDisplay(in: view.bounds, to: bitmap)
            try XCTUnwrap(bitmap.representation(using: .png, properties: [:])).write(to: output.appendingPathComponent("project-control.png"))
            XCTAssertNotNil(ProjectFolderSelection.presentationPath(h.project.path), "Only a fresh admission may replace this published snapshot")
            let refused = ProjectFolderSelection.status(h.project.path)
            XCTAssertNil(refused.path)
            await Task.yield()
            XCTAssertNil(ProjectFolderSelection.presentationPath(h.project.path), "Fresh admission must replace display state")
            try await h.cleanup(); try h.finish(failure: nil)
        } catch { if !h.joined { try await h.cleanup() }; throw error }
    }

    @MainActor
    func testP1BNativePickerUsesPreparedLoaderVolumeAndFreshLoadPreflight() async throws {
        try await withDeterministicMemory { @MainActor [self] in
            let root = TestFixtureDirectory.root.appendingPathComponent("p1b-picker-\(UUID())")
            try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
            defer { try? FileManager.default.removeItem(at: root) }
            let configuration = Data(#"{"model_type":"llama","num_hidden_layers":4,"num_attention_heads":8,"num_key_value_heads":2,"hidden_size":512,"model_file":"model.py"}"#.utf8)
            try configuration.write(to: root.appendingPathComponent("config.json"))
            let compatibilityReads = P1BPickerReads()
            let inspection = PreparedModelMetadata.$ioObserver.withValue({ compatibilityReads.record($0) }) {
                ModelPackageInspection(canonicalURL: root, format: .mlxSafetensors, architecture: "llama", kind: .llm,
                    capabilities: .init(contextWindow: 8_192), weightLayout: nil, sizeBytes: 1024, incompatibilities: [],
                    preOpensThinking: false, directEntryCount: 1, isModelPackage: true)
            }
            XCTAssertEqual(compatibilityReads.values.filter { $0 == "compatibility-config" }.count, 1)
            XCTAssertEqual(inspection.preparedMetadata.loader, .modelFile("model.py"))
            XCTAssertFalse(inspection.preparedMetadata.volumeName.isEmpty)
            let model = DiscoveredModel(name: "P1B published model", inspection: inspection)
            let expectedRate = ModelLoadMemory.estimate(model: model, context: 8_192).kvPerToken
            // Simulate unavailable/replaced source after publication; the row must
            // render its published values, and Load must still probe the real path.
            try FileManager.default.removeItem(at: root)
            let engine = LLMEngine(modelLoader: { _ in XCTFail("Missing source must fail before allocation"); return ._simulatedForTesting() })
            var loaded: XCTestExpectation?
            let row = ModelPickerRow(model: model, isSelected: true, isUnavailable: false, select: {}, tryExternalEngine: nil,
                load: { Task { @MainActor in
                    let result = await engine.load(model, from: root)
                    XCTAssertFalse(result)
                    loaded?.fulfill()
                } })
            let reads = P1BPickerReads()
            let host = NSHostingView(rootView: row.padding(12).frame(width: 640).background(LLMiniUI.canvas))
            let window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 640, height: 300), styleMask: [.titled], backing: .buffered, defer: false)
            window.isReleasedWhenClosed = false; window.contentView = host
            NSApp.accessibilitySetValue(true, forAttribute: NSAccessibility.Attribute(rawValue: "AXManualAccessibility"))
            NSApp.accessibilitySetValue(true, forAttribute: NSAccessibility.Attribute(rawValue: "AXEnhancedUserInterface"))
            let edge = NSScreen.screens.map { $0.frame.maxX }.max() ?? 2000
            window.setFrameOrigin(NSPoint(x: edge + 100, y: 100)); window.orderFrontRegardless()
            defer {
                window.orderOut(nil); window.close()
                NSApp.accessibilitySetValue(false, forAttribute: NSAccessibility.Attribute(rawValue: "AXManualAccessibility"))
                NSApp.accessibilitySetValue(false, forAttribute: NSAccessibility.Attribute(rawValue: "AXEnhancedUserInterface"))
            }
            try await Task.sleep(for: .milliseconds(150))
            try PreparedModelMetadata.$ioObserver.withValue({ reads.record($0) }) {
                host.frame.size = NSSize(width: 640, height: max(220, host.fittingSize.height))
                host.layoutSubtreeIfNeeded()
                let bitmap = try XCTUnwrap(host.bitmapImageRepForCachingDisplay(in: host.bounds))
                host.cacheDisplay(in: host.bounds, to: bitmap)
                let output = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
                    .appendingPathComponent(".local/verification/p1b/picker-native")
                try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
                try XCTUnwrap(bitmap.representation(using: .png, properties: [:])).write(to: output.appendingPathComponent("published-row.png"))
                XCTAssertTrue(reads.values.isEmpty, "Native layout must not prepare/reopen config, loader, source volume or calibration files: \(reads.values)")
            }
            let nodes = introductionNodes(host)
            XCTAssertTrue(nodes.contains { $0.label?.contains(model.name) == true })
            let renderedText = nodes.flatMap { node in
                [node.label, node.getter("accessibilityValue") as? String, node.attribute(.value) as? String].compactMap { $0 }
            }.joined(separator: " ")
            XCTAssertTrue(renderedText.contains(inspection.preparedMetadata.volumeName), renderedText)
            XCTAssertEqual(ModelLoadMemory.estimate(model: model, context: 8_192).kvPerToken, expectedRate)
            let load = try XCTUnwrap(nodes.first { $0.identifier == "model.load" })
            loaded = expectation(description: "actual picker Load completes fresh preflight")
            XCTAssertTrue(load.press(), "Press the real SwiftUI picker button")
            await fulfillment(of: [try XCTUnwrap(loaded)], timeout: 5)
            XCTAssertFalse(engine.isModelLoaded)
            await engine.unload()
        }
    }

    @MainActor
    func testP1BPickerUnsupportedLoaderStaysPreparedWhenCompatibilitySourceIsGone() async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("p1b-loader-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try Data(#"{"model_type":"llama","runtime":"incompatible-engine"}"#.utf8).write(to: root.appendingPathComponent("config.json"))
        let inspection = ModelPackageInspection(canonicalURL: root, format: .mlxSafetensors, architecture: "llama", kind: .llm,
            capabilities: .init(), weightLayout: nil, sizeBytes: 1024,
            incompatibilities: [.requiresCustomModelCode("runtime")], preOpensThinking: false, directEntryCount: 1, isModelPackage: true)
        XCTAssertEqual(inspection.preparedMetadata.loader, .unsupportedKey("runtime", file: "incompatible-engine"))
        try FileManager.default.removeItem(at: root.appendingPathComponent("config.json"))
        let reads = P1BPickerReads()
        let host = NSHostingView(rootView: ModelPickerRow(model: DiscoveredModel(name: "P1B incompatible loader", inspection: inspection),
            isSelected: false, isUnavailable: false, select: {}, tryExternalEngine: {}).padding(12).frame(width: 640))
        let window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 640, height: 300), styleMask: [.titled], backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false; window.contentView = host
        NSApp.accessibilitySetValue(true, forAttribute: NSAccessibility.Attribute(rawValue: "AXManualAccessibility"))
        NSApp.accessibilitySetValue(true, forAttribute: NSAccessibility.Attribute(rawValue: "AXEnhancedUserInterface"))
        let edge = NSScreen.screens.map { $0.frame.maxX }.max() ?? 2000
        window.setFrameOrigin(NSPoint(x: edge + 100, y: 100)); window.orderFrontRegardless()
        defer {
            window.orderOut(nil); window.close()
            NSApp.accessibilitySetValue(false, forAttribute: NSAccessibility.Attribute(rawValue: "AXManualAccessibility"))
            NSApp.accessibilitySetValue(false, forAttribute: NSAccessibility.Attribute(rawValue: "AXEnhancedUserInterface"))
        }
        try await Task.sleep(for: .milliseconds(150))
        PreparedModelMetadata.$ioObserver.withValue({ reads.record($0) }) {
            host.frame.size = NSSize(width: 640, height: max(220, host.fittingSize.height)); host.layoutSubtreeIfNeeded()
            XCTAssertTrue(reads.values.isEmpty)
        }
        let nodes = introductionNodes(host)
        XCTAssertTrue(nodes.contains { $0.label?.contains("P1B incompatible loader") == true })
        XCTAssertFalse(nodes.contains { $0.label == "Install engine…" }, "A missing config cannot erase its prepared unsupported-loader declaration")
    }
}

extension WorkspacePolishUIAcceptanceTests {
    /// Opt-in specimens of the surfaces that list runtime adapters, models and
    /// introduction pages. Views are drawn into bitmaps from an off-screen
    /// window; nothing reads the screen.
    @MainActor
    func testAdapterModelAndIntroductionSurfacesRenderOffscreen() async throws {
        let env = ProcessInfo.processInfo.environment
        guard let path = env["LLMINI_SURFACE_SPECIMEN_OUTPUT"], env["LLMINI_NATIVE_OFFSCREEN"] == "1" else {
            throw XCTSkip("Off-screen surface specimens require opt-in")
        }
        let repository = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().resolvingSymlinksInPath()
        let output = URL(fileURLWithPath: path, isDirectory: true).standardizedFileURL
        guard output == output.resolvingSymlinksInPath(),
              output.path.hasPrefix(repository.appendingPathComponent(".local/verification").path + "/") else {
            throw XCTSkip("Specimens must stay in this checkout's ignored verification directory")
        }
        try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
        guard try FileManager.default.contentsOfDirectory(atPath: output.path).isEmpty else { throw Failure("empty output required") }
        let h = try Harness(output: output)
        NSApp.accessibilitySetValue(true, forAttribute: NSAccessibility.Attribute(rawValue: "AXManualAccessibility"))
        NSApp.accessibilitySetValue(true, forAttribute: NSAccessibility.Attribute(rawValue: "AXEnhancedUserInterface"))
        defer {
            NSApp.accessibilitySetValue(false, forAttribute: NSAccessibility.Attribute(rawValue: "AXManualAccessibility"))
            NSApp.accessibilitySetValue(false, forAttribute: NSAccessibility.Attribute(rawValue: "AXEnhancedUserInterface"))
        }
        func specimen(_ name: String, size: NSSize, _ view: AnyView) async throws -> [String] {
            h.mountSpecimen(view, title: name)
            let window = try XCTUnwrap(h.window), content = try XCTUnwrap(h.content)
            window.setContentSize(size)
            for _ in 0..<8 { try await Task.sleep(for: .milliseconds(50)) }
            content.layoutSubtreeIfNeeded()
            let bitmap = try XCTUnwrap(content.bitmapImageRepForCachingDisplay(in: content.bounds))
            content.cacheDisplay(in: content.bounds, to: bitmap)
            try XCTUnwrap(bitmap.representation(using: .png, properties: [:]))
                .write(to: output.appendingPathComponent(name + ".png"))
            let texts = introductionNodes(content).flatMap { node in
                [node.label, node.getter("accessibilityValue") as? String, node.getter("accessibilityTitle") as? String].compactMap { $0 }
            }.filter { !$0.isEmpty }
            try Data(texts.joined(separator: "\n").utf8).write(to: output.appendingPathComponent(name + "-text.txt"))
            XCTAssertFalse(texts.isEmpty, name)
            return texts
        }
        do {
            let models = [("Loadable fixture", [ModelIncompatibilityReason]()),
                          ("Dedicated runtime fixture", [.requiresDedicatedRuntime("runtime/artifact.py")])].map { name, reasons in
                DiscoveredModel(name: name, inspection: .init(
                    canonicalURL: h.fixture.appendingPathComponent("Models").appendingPathComponent(name),
                    format: .mlxSafetensors, architecture: "qwen3_5", kind: .llm,
                    capabilities: .init(toolCalling: .declared, thinkingControl: .declared),
                    weightLayout: .single("model.safetensors"), sizeBytes: 4_000_000_000,
                    incompatibilities: reasons, preOpensThinking: false, directEntryCount: 1, isModelPackage: true))
            }
            let library = ModelLibrary(rootPaths: [], persistRootPaths: false, scanner: Catalog(models: models),
                externalEngineLayout: .init(root: h.fixture.appendingPathComponent("engines/mlx")))
            await library.scan()
            library.selectedModelID = models[0].id
            let thread = try h.makeThread(title: "Surface specimens")
            var all: [String: [String]] = [:]
            all["settings-models"] = try await specimen("settings-models", size: .init(width: 1280, height: 800), AnyView(
                SettingsView(initialSection: .models)
                    .environment(h.runtime).environment(library).environment(h.skills).environment(h.personas)))
            all["runtime-adapters"] = try await specimen("runtime-adapters", size: .init(width: 620, height: 520), AnyView(
                ExternalAdapterSettingsView(library: library)))
            all["model-picker"] = try await specimen("model-picker", size: .init(width: 1280, height: 800), AnyView(
                VStack {
                    ModelPickerPanel(thread: thread, isGenerating: false, selectedModel: models[0],
                        onOpenKnowledge: {}, onOpenLibrary: {})
                        .clipShape(RoundedRectangle(cornerRadius: 12))
                }
                .padding(40).frame(maxWidth: .infinity, maxHeight: .infinity)
                .environment(h.runtime).environment(library).environment(h.store)
                .environment(h.skills).environment(h.personas)))
            for language in ["en", "ru"] {
                for page in IntroductionPage.all {
                    let name = "introduction-\(page.id + 1)-\(language)"
                    all[name] = try await specimen(name, size: .init(width: 620, height: 632), AnyView(
                        IntroductionView(language: language,
                            memory: .init(installedRAM: 16 * 1_073_741_824, modelName: "Fixture 4 GB", modelBytes: 4_000_000_000),
                            initialPage: page.id, openSettings: { _ in }, finish: {})))
                }
            }
            XCTAssertTrue(all["runtime-adapters"]?.contains("Bonsai adapter…") == true)
            XCTAssertTrue(all["runtime-adapters"]?.contains("Import adapter…") == true)
            try await h.cleanup(); try h.finish(failure: nil)
        } catch { if !h.joined { try await h.cleanup() }; throw error }
    }
}
