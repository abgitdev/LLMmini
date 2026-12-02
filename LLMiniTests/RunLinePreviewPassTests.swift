import AppKit
import SwiftUI
import XCTest
@testable import LLMini

/// P1: the run line's Preview chip in every pass of an Agent run.
///
/// The whole window is mounted (`ContentView` with the run line in the
/// composer and the live pane beside the chat) and the engine moves from pass
/// to pass through its own entry points (`fullHistoryAgentPassStream`, which
/// makes the pass's new progress object, and `finishAgentPass`). The run line
/// is on screen before the pass that writes the file begins. No model is
/// loaded; the pass streams are empty and the file text is fed to the pass's
/// own progress object, as the decoder feeds it.
@MainActor
final class RunLinePreviewPassTests: XCTestCase {
    private let key = StreamedFilePreviewPresentation.visibilityKey
    private var priorVisibility: Any?

    override func setUp() async throws {
        try await super.setUp()
        priorVisibility = UserDefaults.standard.object(forKey: key)
        UserDefaults.standard.set(true, forKey: key)
    }

    override func tearDown() async throws {
        if let priorVisibility { UserDefaults.standard.set(priorVisibility, forKey: key) }
        else { UserDefaults.standard.removeObject(forKey: key) }
        try await super.tearDown()
    }

    private var previewSetting: Bool { UserDefaults.standard.bool(forKey: key) }

    @MainActor private struct Run {
        let store: ChatStore
        let thread: ChatThread
        let runtime: RuntimeCoordinator
        let controller: ChatController
        let library: ModelLibrary
        let skills: AppSkillLibrary
        let personas: AppPersonaLibrary
        var engine: LLMEngine { runtime.engine }

        @MainActor static func make(_ name: String) throws -> Run {
            let store = try ChatStore(unavailableReason: "Run line preview pass fixture")
            let thread = try store.createThread(mode: .temporary)
            thread.title = "Preview in every pass"
            thread.agentMode = true
            thread.projectContextEnabled = true
            let root = TestFixtureDirectory.root
            let project = root.appendingPathComponent("run-line-pass-" + name)
            try FileManager.default.createDirectory(at: project, withIntermediateDirectories: true)
            thread.projectPath = project.path
            let status = ProjectFolderSelection.status(project.path, publishesPresentation: false)
            ProjectFolderPresentation.shared.replaceFromAdmission(project.path, status: status)
            let runtime = RuntimeCoordinator()
            let controller = ChatController()
            controller.activeThreadReference = try store.persistence.reference(to: thread, operation: "Run line preview pass")
            controller.isGenerating = true
            controller.runActivity = .init(state: .reasoning, startedAt: Date(), lastToolActivityAt: Date(),
                step: 10, maximumSteps: 11, tasks: [], planStepsSinceUpdate: 0)
            let library = ModelLibrary(rootPaths: [], persistRootPaths: false)
            let skills = AppSkillLibrary(rootURL: root.appendingPathComponent("run-line-pass-skills-" + name))
            let personas = AppPersonaLibrary(storageRootURL: root.appendingPathComponent("run-line-pass-personas-" + name),
                mutationAllowed: { false })
            runtime.engine.beginContextInspection(runID: UUID(), threadID: thread.id)
            runtime.engine._installMLXFullHistoryTestingRuntime { _, _, _ in AsyncThrowingStream { $0.finish() } }
            return Run(store: store, thread: thread, runtime: runtime, controller: controller, library: library,
                       skills: skills, personas: personas)
        }

        /// The engine's own start of a pass: a new progress object and a new reader.
        @MainActor func beginPass() async throws -> GenerationTokenProgress.Reader {
            _ = try await engine.fullHistoryAgentPassStream(system: "", messages: [.user("Next pass")],
                tools: [], parameters: .init(), thinkingEnabled: false)
            return try XCTUnwrap(engine.agentActivityReader(for: thread.id))
        }

        /// The model writes README.md in this pass.
        @MainActor func writeFile(in reader: GenerationTokenProgress.Reader) {
            reader.tokens.recordToken(decoded: #"<tool_call>{"name":"write_file","arguments":{"path":"README.md","content":""#
                + String(repeating: #"A native macOS Calculator.\n"#, count: 12))
            reader.tokens.flushTargetParserForTesting()
        }

        @MainActor func content(sidebar: Bool = false) -> some View {
            ContentView(chatController: controller, applicationDelegate: ApplicationDelegate(),
                fixtureSelectedThreads: [thread], fixtureSidebarVisible: sidebar, fixtureInspectorVisible: false)
                .environment(runtime).environment(library).environment(store)
                .environment(skills).environment(personas)
        }
    }

    /// The app's window, off screen, saying it is visible so the run line's
    /// watcher and the pane poll as they do on screen.
    @MainActor
    private final class Window {
        let window: N30OffscreenWindow
        let view: NSHostingView<AnyView>
        init<V: View>(_ root: V, width: CGFloat, height: CGFloat) {
            view = NSHostingView(rootView: AnyView(root.environment(\.inspectsConversationGeometry, true)
                .environment(\.locale, Locale(identifier: "en"))
                .environment(\.colorScheme, .dark)
                .background(LLMiniUI.surfaceBase)))
            window = N30OffscreenWindow.make(width: width, height: height)
            window.contentView = view
            window.setContentSize(CGSize(width: width, height: height))
            view.frame = CGRect(x: 0, y: 0, width: width, height: height)
            window.orderFront(nil)
        }
        func settle() async throws {
            view.layoutSubtreeIfNeeded(); window.displayIfNeeded()
            // The watcher polls four times a second; two ticks and a redraw.
            try await Task.sleep(for: .milliseconds(700))
            view.layoutSubtreeIfNeeded(); window.displayIfNeeded()
        }
        func close() { window.orderOut(nil); window.contentView = nil; window.close() }

        private var views: [NSView] {
            func all(_ root: NSView) -> [NSView] { root.subviews.flatMap { [$0] + all($0) } }
            return all(view)
        }
        /// A geometry surface on screen with a size.
        func shows(_ surface: String) -> Bool {
            views.contains {
                $0.identifier?.rawValue == "conversation.geometry." + surface
                    && !$0.isHiddenOrHasHiddenAncestor && $0.bounds.width > 0 && $0.bounds.height > 0
            }
        }
        /// The words of the run line as drawn.
        var runLineWords: [String] {
            views.compactMap { ($0 as? LiveStatusTextView)?.accessibilityLabel() }
        }

        private static func call(_ object: NSObject, _ name: String) -> Any? {
            let selector = NSSelectorFromString(name)
            guard object.responds(to: selector) else { return nil }
            return object.perform(selector)?.takeUnretainedValue()
        }

        /// SwiftUI's accessibility element with this identifier, as VoiceOver finds it.
        private func element(_ identifier: String) -> NSObject? {
            var pending: [Any] = [view], seen = Set<ObjectIdentifier>()
            while !pending.isEmpty, seen.count < 20_000 {
                guard let object = pending.removeLast() as? NSObject,
                      seen.insert(ObjectIdentifier(object)).inserted else { continue }
                let modern = object as? NSAccessibilityProtocol
                if (modern?.accessibilityIdentifier() ?? Self.call(object, "accessibilityIdentifier") as? String) == identifier {
                    return object
                }
                pending += modern?.accessibilityChildren() ?? Self.call(object, "accessibilityChildren") as? [Any] ?? []
                if let view = object as? NSView { pending += view.subviews }
            }
            return nil
        }
        func has(_ identifier: String) -> Bool { element(identifier) != nil }
        func value(_ identifier: String) -> String? {
            guard let object = element(identifier) else { return nil }
            return ((object as? NSAccessibilityProtocol)?.accessibilityValue() ?? Self.call(object, "accessibilityValue")) as? String
        }
        func press(_ identifier: String, file: StaticString = #filePath, line: UInt = #line) throws {
            let object = try XCTUnwrap(element(identifier), identifier, file: file, line: line)
            // SwiftUI may answer false after running the action.
            if let modern = object as? NSAccessibilityProtocol { _ = modern.accessibilityPerformPress(); return }
            let selector = NSSelectorFromString("accessibilityPerformPress")
            guard object.responds(to: selector), let implementation = object.method(for: selector) else {
                return XCTFail("\(identifier) cannot be pressed", file: file, line: line)
            }
            typealias Press = @convention(c) (AnyObject, Selector) -> Bool
            _ = unsafeBitCast(implementation, to: Press.self)(object, selector)
        }
    }

    /// Screenshot 3 of 24 Nov: the run line appeared in an earlier pass; in
    /// step 10 one reply wrote .gitignore (a finished call: "Editing 6 files")
    /// and went on to write README.md. The chip and the words must follow the
    /// new pass; the chip, the words and the pane's ✕ are one switch.
    func testThePreviewChipFollowsTheEngineIntoTheNextPass() async throws {
        let run = try Run.make("next-pass")
        let window = Window(run.content(), width: 1_100, height: 820)
        do {
            try await N30Accessibility.withTree {
                // Pass 1: the model reasons; the run line is on screen with no chip.
                let first = try await run.beginPass()
                try await window.settle()
                XCTAssertTrue(window.has("agent-pinned-run"), "The run line is on screen")
                XCTAssertFalse(window.shows("run-line-preview"), "No chip while nothing is written")
                XCTAssertFalse(window.has("agent-run-file-preview"))
                // Between passes there is no reader at all.
                await run.engine.finishAgentPass(cancel: false)
                XCTAssertNil(run.engine.agentActivityReader(for: run.thread.id))
                try await window.settle()
                // Pass 2 (the engine replaces its progress object): a call
                // finished earlier in the reply, then the model writes a file.
                let second = try await run.beginPass()
                XCTAssertNotEqual(first.identity, second.identity, "The engine made a new progress object")
                run.controller.runActivity = .init(state: .editingFiles(6), startedAt: Date(), lastToolActivityAt: Date(),
                    step: 10, maximumSteps: 11, tasks: [], planStepsSinceUpdate: 0)
                run.writeFile(in: second)
                try await window.settle()
                XCTAssertTrue(window.shows("live-file-preview"), "The pane shows the file being written")
                XCTAssertTrue(window.shows("run-line-preview"), "The Preview chip is in the run line in the second pass")
                XCTAssertTrue(window.has("agent-run-file-preview"), "The words are the same control")
                XCTAssertEqual(window.value("run-line.preview"), String(localized: "Expanded"))
                XCTAssertTrue(window.runLineWords.contains("Writing README.md"), "\(window.runLineWords)")
                XCTAssertFalse(window.runLineWords.contains { $0.hasPrefix("Editing") }, "\(window.runLineWords)")

                // One click hides the pane, one click shows it again.
                try window.press("run-line.preview")
                try await window.settle()
                XCTAssertFalse(self.previewSetting)
                XCTAssertFalse(window.shows("live-file-preview"))
                XCTAssertTrue(window.shows("run-line-preview"), "The chip stays to bring the pane back")
                XCTAssertEqual(window.value("run-line.preview"), String(localized: "Collapsed"))
                try window.press("run-line.preview")
                try await window.settle()
                XCTAssertTrue(self.previewSetting)
                XCTAssertTrue(window.shows("live-file-preview"))
                XCTAssertEqual(window.value("run-line.preview"), String(localized: "Expanded"))

                // The pane's ✕ is the same switch; the chip then shows off.
                try window.press("workspace.streamingFilePreview.hide")
                try await window.settle()
                XCTAssertFalse(self.previewSetting)
                XCTAssertFalse(window.shows("live-file-preview"))
                XCTAssertTrue(window.shows("run-line-preview"))
                XCTAssertEqual(window.value("run-line.preview"), String(localized: "Collapsed"))
                // The words bring it back too.
                try window.press("agent-run-file-preview")
                try await window.settle()
                XCTAssertTrue(self.previewSetting)
                XCTAssertTrue(window.shows("live-file-preview"))
                XCTAssertEqual(window.value("run-line.preview"), String(localized: "Expanded"))

                // The pass ends: nothing is written, no chip, the words are the run's again.
                await run.engine.finishAgentPass(cancel: false)
                XCTAssertNil(run.engine.agentActivityReader(for: run.thread.id), "The pass is over")
                try await window.settle()
                XCTAssertFalse(window.shows("run-line-preview"))
                XCTAssertFalse(window.has("agent-run-file-preview"))
            }
        } catch {
            window.close(); await run.engine.finishAgentPass(cancel: true); throw error
        }
        window.close()
        await run.engine.finishAgentPass(cancel: true)
    }

    /// The run line appeared while the engine had no pass at all (the run's
    /// start, or between two passes), in a narrow window where the preview
    /// opens as a popover from the chip.
    func testThePreviewChipAppearsWhenTheLineBeganWithoutAPass() async throws {
        let run = try Run.make("no-pass")
        let window = Window(run.content(), width: 560, height: 820)
        do {
            try await N30Accessibility.withTree {
                XCTAssertNil(run.engine.agentActivityReader(for: run.thread.id))
                try await window.settle()
                XCTAssertTrue(window.has("agent-pinned-run"), "The run line is on screen")
                XCTAssertFalse(window.shows("run-line-preview"))
                let reader = try await run.beginPass()
                run.writeFile(in: reader)
                try await window.settle()
                XCTAssertFalse(window.shows("live-file-preview"), "A narrow window has no pane beside the chat")
                XCTAssertTrue(window.shows("run-line-preview"), "The chip appears in the first pass after the line")
                XCTAssertTrue(window.has("agent-run-file-preview"))
                XCTAssertEqual(window.value("run-line.preview"), String(localized: "Collapsed"))
                // The click opens and closes the popover; the window's setting is not touched.
                try window.press("run-line.preview")
                try await window.settle()
                XCTAssertEqual(window.value("run-line.preview"), String(localized: "Expanded"))
                try window.press("run-line.preview")
                try await window.settle()
                XCTAssertEqual(window.value("run-line.preview"), String(localized: "Collapsed"))
                XCTAssertTrue(self.previewSetting)
                await run.engine.finishAgentPass(cancel: false)
                XCTAssertNil(run.engine.agentActivityReader(for: run.thread.id), "The pass is over")
                try await window.settle()
                XCTAssertFalse(window.shows("run-line-preview"), "No chip once nothing is written")
            }
        } catch {
            window.close(); await run.engine.finishAgentPass(cancel: true); throw error
        }
        window.close()
        await run.engine.finishAgentPass(cancel: true)
    }

    /// The words of the run line while a file is written, whatever call
    /// finished before it in the same reply; other states keep their words.
    func testTheRunLineWordsFollowTheStreamWhileAFileIsWritten() {
        XCTAssertEqual(AgentRunLineTitle.wordsState(.editingFiles(6), writesFile: true), .preparingToolCall)
        XCTAssertEqual(AgentRunLineTitle.wordsState(.preparingTool("read_file"), writesFile: true), .preparingToolCall)
        XCTAssertEqual(AgentRunLineTitle.wordsState(.editingFiles(6), writesFile: false), .editingFiles(6))
        for state: RunActivityState in [.pausing, .stopping, .waitingForMemory, .waitingForApproval, .reasoning,
                                        .preparingToolCall, .runningTool("write_file", target: "README.md")] {
            XCTAssertEqual(AgentRunLineTitle.wordsState(state, writesFile: true), state)
        }
    }

    /// "Editing 1 files" read wrong: the count takes its plural form, in English
    /// and in a language with more forms.
    func testTheFileCountOfTheRunLineIsSingularForOneFile() throws {
        XCTAssertEqual(RunActivityState.editingFiles(1).displayLabel, "Editing 1 file…")
        XCTAssertEqual(RunActivityState.editingFiles(6).displayLabel, "Editing 6 files…")
        let app = Bundle(for: FeedExpansion.self)
        let russian = try XCTUnwrap(app.path(forResource: "ru", ofType: "lproj").flatMap(Bundle.init(path:)))
        let format = russian.localizedString(forKey: "Editing %lld files…", value: nil, table: "Localizable")
        let locale = Locale(identifier: "ru")
        XCTAssertEqual(String(format: format, locale: locale, 1), "Редактирование 1 файла…")
        XCTAssertEqual(String(format: format, locale: locale, 3), "Редактирование 3 файлов…")
        XCTAssertEqual(String(format: format, locale: locale, 6), "Редактирование 6 файлов…")
        XCTAssertEqual(String(format: format, locale: locale, 21), "Редактирование 21 файла…")
    }
}
