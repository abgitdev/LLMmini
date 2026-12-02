import AppKit
import SwiftUI
import XCTest
@testable import LLMini

/// After a choice in the composer's own controls the next keystroke goes to
/// the composer's editor, not to whichever field had the focus before.
///
/// The real composer (`PromptField` with the real mode, app, thinking and
/// model controls) sits beside a plain text field in a borderless window off
/// every screen. The window is never key and the app is never activated: no
/// event is posted; rows are pressed through accessibility, as VoiceOver
/// presses them, and the first responder is set and read directly.
@MainActor
final class ComposerFocusAfterChoiceTests: XCTestCase {
    private final class Permissions: ComputerPermissionProviding {
        func currentState() -> ComputerPermissionState { .init(screenCapture: true, accessibility: true) }
        func requestScreenCapture() -> Bool { true }
        func requestAccessibility() -> Bool { true }
    }

    private struct Catalog: ModelCatalogScanning {
        let models: [DiscoveredModel]
        func scan(roots: [URL]) async throws -> ModelCatalogSnapshot { .init(models: models) }
    }

    private static let notes = ComputerAppChoice(bundleIdentifier: "com.apple.Notes", applicationName: "Notes")

    private static func model(_ name: String) -> DiscoveredModel {
        DiscoveredModel(name: name, inspection: .init(
            canonicalURL: URL(fileURLWithPath: "/fixture/\(name)"), format: .mlxSafetensors,
            architecture: "fixture", kind: .llm,
            capabilities: .init(toolCalling: .declared, thinkingControl: .declared),
            weightLayout: .single("model.safetensors"), sizeBytes: 1,
            incompatibilities: [], preOpensThinking: false,
            directEntryCount: 1, isModelPackage: true))
    }

    /// One chat, one runtime whose app list and permissions are given, and a
    /// library with two models, the first one chosen.
    @MainActor
    private final class Fixture {
        let store: ChatStore
        let thread: ChatThread
        let runtime: RuntimeCoordinator
        let library: ModelLibrary
        let models = [ComposerFocusAfterChoiceTests.model("focus-A"), ComposerFocusAfterChoiceTests.model("focus-B")]
        let draft = ComposerDraft()

        init() async throws {
            store = try ChatStore(unavailableReason: "Composer focus fixture")
            thread = try store.createThread(mode: .local)
            runtime = RuntimeCoordinator(engine: LLMEngine(), runSupervisor: RunSupervisor(),
                computerApps: ComputerAppCoordinator(permissions: Permissions(),
                    appCatalog: { [ComposerFocusAfterChoiceTests.notes] }))
            library = ModelLibrary(rootPaths: [], persistRootPaths: false, scanner: Catalog(models: models))
            await library.scan()
            library.selectedModelID = models[0].id
        }

        /// The composer as `ConversationView` builds it: mode, app and thinking
        /// on the leading side, the model on the trailing side.
        func composer(isInputEnabled: Bool = true, focusRequest: UUID? = nil) -> some View {
            var field = PromptField(isGenerating: false, isModelLoaded: false, isInputEnabled: isInputEnabled,
                disabledPlaceholder: "", supportsImages: false, supportsVideo: false, attachmentsEnabled: true,
                maximumPromptBytes: ChatContentPolicy.maxUserPromptBytes, queuedTurns: [],
                onSend: { _, _, _, _ in false }, onQueue: { _, _, _, _, _, _ in false },
                onRemoveQueuedTurn: { _ in }, onStop: {}, draft: draft)
            field.leadingItems = [
                .init("mode", ComposerModeControl(thread: thread, isGenerating: false)),
                .init("app", ConnectedAppControl(thread: thread, isGenerating: false)),
                .init("thinking", ComposerThinkingSlot(thread: thread, isGenerating: false)),
            ]
            field.trailingItems = [.init("model", ComposerModelControl(thread: thread, isGenerating: false,
                                                                     showsThinking: false))]
            field.focusRequest = focusRequest
            return VStack(alignment: .leading, spacing: 20) {
                TextField("Other field", text: .constant(""))
                    .textFieldStyle(.roundedBorder)
                    .accessibilityIdentifier("test.otherField")
                Spacer(minLength: 0)
                field
            }
            .padding(20)
            .frame(width: 720, height: 420)
            .background(LLMiniUI.surfaceBase)
            .environment(runtime).environment(store).environment(library)
            .environment(\.locale, Locale(identifier: "en"))
        }
    }

    /// A borderless window off every screen, ordered front without becoming key.
    @MainActor
    private final class Window {
        let window: NSWindow
        let host: NSHostingView<AnyView>
        init<V: View>(_ root: V, width: CGFloat = 720, height: CGFloat = 420) {
            host = NSHostingView(rootView: AnyView(root))
            window = NSWindow(contentRect: .init(x: 0, y: 0, width: width, height: height),
                              styleMask: [.borderless], backing: .buffered, defer: false)
            window.isReleasedWhenClosed = false
            window.contentView = host
            host.frame = CGRect(x: 0, y: 0, width: width, height: height)
            window.setFrameOrigin(.init(x: (NSScreen.screens.map { $0.frame.maxX }.max() ?? 2000) + 200, y: 100))
            window.orderFrontRegardless()
        }
        func settle() async throws {
            for _ in 0..<3 {
                host.layoutSubtreeIfNeeded(); window.displayIfNeeded()
                try await Task.sleep(for: .milliseconds(150))
            }
        }
        func close() {
            for sheet in window.sheets { window.endSheet(sheet) }
            window.orderOut(nil); window.contentView = nil; window.close()
        }

        private func views(_ root: NSView) -> [NSView] { root.subviews.flatMap { [$0] + views($0) } }
        var editor: PromptEditorTextView? { views(host).lazy.compactMap { $0 as? PromptEditorTextView }.first }
        var editors: [PromptEditorTextView] { views(host).compactMap { $0 as? PromptEditorTextView } }
        func textField(_ placeholder: String) -> NSTextField? {
            views(host).lazy.compactMap { $0 as? NSTextField }.first { $0.isEditable && $0.placeholderString == placeholder }
        }
        /// The field or its field editor is the window's first responder.
        func focusIsIn(_ field: NSTextField?) -> Bool {
            guard let field else { return false }
            if window.firstResponder === field { return true }
            guard let fieldEditor = window.firstResponder as? NSTextView, fieldEditor.isFieldEditor else { return false }
            return fieldEditor.delegate === field
        }
        var otherField: NSTextField? {
            views(host).lazy.compactMap { $0 as? NSTextField }.first { $0.isEditable && $0.placeholderString == "Other field" }
                ?? views(host).lazy.compactMap { $0 as? NSTextField }.first(where: \.isEditable)
        }

        /// Puts the focus into the other field, as a click there would.
        func focusOtherField(file: StaticString = #filePath, line: UInt = #line) throws {
            let field = try XCTUnwrap(otherField, "the other text field", file: file, line: line)
            XCTAssertTrue(window.makeFirstResponder(field), file: file, line: line)
            XCTAssertTrue(focusIsInOtherField, "the other field has the focus", file: file, line: line)
        }
        var focusIsInEditor: Bool { editor != nil && window.firstResponder === editor }
        var focusIsInOtherField: Bool { focusIsIn(otherField) }
        var responderName: String {
            guard let responder = window.firstResponder else { return "nil" }
            if responder === editor { return "composer editor" }
            if focusIsIn(textField("Search conversations")) { return "search field" }
            if focusIsInOtherField { return "other field" }
            return String(describing: type(of: responder))
        }

        /// This window, its sheets and the popovers it opened.
        private var roots: [NSView] {
            [host] + window.sheets.compactMap(\.contentView)
                + NSApp.windows.filter { $0 !== window && $0.isVisible && $0.className.contains("Popover") }
                    .compactMap(\.contentView)
        }
        private static func call(_ object: NSObject, _ name: String) -> Any? {
            let selector = NSSelectorFromString(name)
            guard object.responds(to: selector) else { return nil }
            return object.perform(selector)?.takeUnretainedValue()
        }
        private static func identifier(_ object: NSObject) -> String? {
            (object as? NSAccessibilityProtocol)?.accessibilityIdentifier() ?? call(object, "accessibilityIdentifier") as? String
        }
        private static func label(_ object: NSObject) -> String? {
            (object as? NSAccessibilityProtocol)?.accessibilityLabel() ?? call(object, "accessibilityLabel") as? String
        }
        private static func isButton(_ object: NSObject) -> Bool {
            (object as? NSAccessibilityProtocol)?.accessibilityRole() == .button
                || call(object, "accessibilityRole") as? String == NSAccessibility.Role.button.rawValue
        }
        private func element(where matches: (NSObject) -> Bool) -> NSObject? {
            var pending: [Any] = roots, seen = Set<ObjectIdentifier>()
            while !pending.isEmpty, seen.count < 30_000 {
                guard let object = pending.removeLast() as? NSObject,
                      seen.insert(ObjectIdentifier(object)).inserted else { continue }
                if matches(object) { return object }
                let modern = object as? NSAccessibilityProtocol
                pending += modern?.accessibilityChildren() ?? Self.call(object, "accessibilityChildren") as? [Any] ?? []
                if let view = object as? NSView { pending += view.subviews }
            }
            return nil
        }
        private func element(_ identifier: String) -> NSObject? { element { Self.identifier($0) == identifier } }
        func has(_ identifier: String) -> Bool { element(identifier) != nil }
        /// A sidebar row: a button whose label includes the conversation's title.
        func pressRow(titled title: String, file: StaticString = #filePath, line: UInt = #line) throws {
            try press(XCTUnwrap(element { Self.isButton($0) && (Self.label($0)?.contains(title) ?? false) },
                                "the row of \(title)", file: file, line: line), file: file, line: line)
        }
        func hasButton(labeled label: String) -> Bool { element { Self.isButton($0) && Self.label($0) == label } != nil }
        func firstPresent(_ identifiers: [String]) -> String? { identifiers.first(where: has) }
        func press(_ identifier: String, file: StaticString = #filePath, line: UInt = #line) throws {
            try press(XCTUnwrap(element(identifier), identifier, file: file, line: line), file: file, line: line)
        }
        func pressButton(labeled label: String, file: StaticString = #filePath, line: UInt = #line) throws {
            try press(XCTUnwrap(element { Self.isButton($0) && Self.label($0) == label }, label, file: file, line: line),
                      file: file, line: line)
        }
        private func press(_ object: NSObject, file: StaticString, line: UInt) throws {
            if let modern = object as? NSAccessibilityProtocol { _ = modern.accessibilityPerformPress(); return }
            let selector = NSSelectorFromString("accessibilityPerformPress")
            guard object.responds(to: selector), let implementation = object.method(for: selector) else {
                return XCTFail("\(object) cannot be pressed", file: file, line: line)
            }
            typealias Press = @convention(c) (AnyObject, Selector) -> Bool
            _ = unsafeBitCast(implementation, to: Press.self)(object, selector)
        }
        /// The thinking control's own button, inside its container.
        func pressThinkingControl(file: StaticString = #filePath, line: UInt = #line) throws {
            let container = try XCTUnwrap(element("composer.thinking"), "composer.thinking", file: file, line: line)
            let children = (container as? NSAccessibilityProtocol)?.accessibilityChildren()
                ?? Self.call(container, "accessibilityChildren") as? [Any] ?? []
            let button = try XCTUnwrap(([container] + children).compactMap { $0 as? NSObject }.last(where: Self.isButton),
                                       "the thinking control's button", file: file, line: line)
            try press(button, file: file, line: line)
        }
    }

    private func mounted(_ fixture: Fixture, isInputEnabled: Bool = true,
                         _ body: (Window) async throws -> Void) async throws {
        let window = Window(fixture.composer(isInputEnabled: isInputEnabled))
        defer { window.close() }
        try await N30Accessibility.withTree {
            try await window.settle()
            XCTAssertNotNil(window.editor, "the composer's editor")
            try window.focusOtherField()
            try await body(window)
        }
    }

    /// Opening the mode menu leaves the focus where it was; choosing Chat in
    /// it puts the caret into the composer.
    func testChoosingAModeInTheModeMenuFocusesTheComposer() async throws {
        let fixture = try await Fixture()
        try await mounted(fixture) { window in
            try window.press("composer.mode")
            try await window.settle()
            XCTAssertTrue(window.has("composer.mode.chat"), "the mode menu is open")
            XCTAssertTrue(window.focusIsInOtherField, "opening the menu moves nothing: \(window.responderName)")

            try window.press("composer.mode.chat")
            try await window.settle()
            XCTAssertFalse(window.has("composer.mode.chat"), "the mode menu closed")
            XCTAssertTrue(window.focusIsInEditor, "after a mode is chosen: \(window.responderName)")
        }
    }

    /// Computer: the app sheet opens without moving the focus; once an app is
    /// allowed and the sheet closes, the caret is in the composer.
    func testAllowingAnAppForComputerFocusesTheComposer() async throws {
        let fixture = try await Fixture()
        try await mounted(fixture) { window in
            try window.press("composer.mode")
            try await window.settle()
            try window.press("composer.mode.computer")
            try await window.settle()
            XCTAssertTrue(window.has("computer.allow.com.apple.Notes"), "the app sheet is open")
            XCTAssertTrue(window.focusIsInOtherField, "opening the sheet moves nothing: \(window.responderName)")

            try window.press("computer.allow.com.apple.Notes")
            try await window.settle()
            XCTAssertEqual(fixture.runtime.computerApps.access(for: fixture.thread.runtimeDescriptor)?.bundleIdentifier,
                           Self.notes.bundleIdentifier)
            XCTAssertFalse(window.has("computer.allow.com.apple.Notes"), "the app sheet closed")
            XCTAssertTrue(window.focusIsInEditor, "after the app is allowed: \(window.responderName)")
        }
    }

    /// Computer: Done closes the sheet without an app, and the caret is in the composer.
    func testClosingTheComputerSheetFocusesTheComposer() async throws {
        let fixture = try await Fixture()
        try await mounted(fixture) { window in
            try window.press("composer.mode")
            try await window.settle()
            try window.press("composer.mode.computer")
            try await window.settle()
            XCTAssertTrue(window.hasButton(labeled: "Done"), "the app sheet is open")
            XCTAssertTrue(window.focusIsInOtherField, "opening the sheet moves nothing: \(window.responderName)")
            try window.pressButton(labeled: "Done")
            try await window.settle()
            XCTAssertNil(fixture.runtime.computerApps.access(for: fixture.thread.runtimeDescriptor))
            XCTAssertNil(window.window.attachedSheet, "the app sheet closed")
            XCTAssertTrue(window.focusIsInEditor, "after the sheet is closed: \(window.responderName)")
        }
    }

    /// The connected app's popover: allowing an app there puts the caret into the composer.
    func testChoosingAnAppInTheConnectedAppPopoverFocusesTheComposer() async throws {
        let fixture = try await Fixture()
        try fixture.runtime.computerApps.allow(Self.notes, for: fixture.thread.runtimeDescriptor)
        try await mounted(fixture) { window in
            try window.press("computer.connectedApp")
            try await window.settle()
            XCTAssertTrue(window.has("computer.allow.com.apple.Notes"), "the app popover is open")
            XCTAssertTrue(window.focusIsInOtherField, "opening the popover moves nothing: \(window.responderName)")

            try window.press("computer.allow.com.apple.Notes")
            try await window.settle()
            XCTAssertFalse(window.has("computer.allow.com.apple.Notes"), "the app popover closed")
            XCTAssertTrue(window.focusIsInEditor, "after the app is chosen: \(window.responderName)")
        }
    }

    /// A thinking level chosen in the composer's thinking control.
    func testChoosingAThinkingLevelFocusesTheComposer() async throws {
        let fixture = try await Fixture()
        try await mounted(fixture) { window in
            try window.pressThinkingControl()
            try await window.settle()
            let levels = ReasoningStrength.allCases.map { "composer.thinking." + $0.rawValue }
            let level = try XCTUnwrap(levels.filter(window.has).last, "the thinking popover is open")
            XCTAssertTrue(window.focusIsInOtherField, "opening the popover moves nothing: \(window.responderName)")

            try window.press(level)
            try await window.settle()
            XCTAssertNil(window.firstPresent(levels), "the thinking popover closed")
            XCTAssertTrue(window.focusIsInEditor, "after a level is chosen: \(window.responderName)")
        }
    }

    /// Another model chosen in the composer's model control.
    func testChoosingAModelFocusesTheComposer() async throws {
        let fixture = try await Fixture()
        try await mounted(fixture) { window in
            try window.press("composer.model")
            try await window.settle()
            let other = fixture.models[1]
            XCTAssertTrue(window.hasButton(labeled: other.name), "the model popover lists \(other.name)")
            XCTAssertTrue(window.focusIsInOtherField, "opening the popover moves nothing: \(window.responderName)")

            try window.pressButton(labeled: other.name)
            try await window.settle()
            XCTAssertEqual(fixture.library.selectedModelID, other.id)
            XCTAssertTrue(window.focusIsInEditor, "after a model is chosen: \(window.responderName)")
        }
    }

    /// An editor that does not take input is never focused.
    func testADisabledEditorIsNotFocused() async throws {
        let fixture = try await Fixture()
        try await mounted(fixture, isInputEnabled: false) { window in
            try window.press("composer.mode")
            try await window.settle()
            try window.press("composer.mode.chat")
            try await window.settle()
            XCTAssertFalse(window.focusIsInEditor, "a disabled editor: \(window.responderName)")
        }
    }

    private static let draftText = "Write the release notes for the calculator"

    /// Types a draft, puts the caret or a selection inside it and, when asked,
    /// leaves the editor first responder; otherwise the other field keeps the focus.
    private func prepareDraft(_ fixture: Fixture, in window: Window, selection: NSRange,
                              editorFocused: Bool, file: StaticString = #filePath, line: UInt = #line) async throws {
        fixture.draft.text = Self.draftText
        try await window.settle()
        let editor = try XCTUnwrap(window.editor, file: file, line: line)
        XCTAssertEqual(editor.string, Self.draftText, file: file, line: line)
        if editorFocused {
            XCTAssertTrue(window.window.makeFirstResponder(editor), file: file, line: line)
        } else {
            try window.focusOtherField(file: file, line: line)
        }
        editor.setSelectedRange(selection)
        XCTAssertEqual(editor.selectedRange(), selection, file: file, line: line)
    }

    private func chooseThinkingLevel(in window: Window, file: StaticString = #filePath, line: UInt = #line) async throws {
        try window.pressThinkingControl(file: file, line: line)
        try await window.settle()
        let levels = ReasoningStrength.allCases.map { "composer.thinking." + $0.rawValue }
        let level = try XCTUnwrap(levels.filter(window.has).last, "the thinking popover is open", file: file, line: line)
        try window.press(level, file: file, line: line)
        try await window.settle()
    }

    private func chooseChat(in window: Window, file: StaticString = #filePath, line: UInt = #line) async throws {
        try window.press("composer.mode", file: file, line: line)
        try await window.settle()
        try window.press("composer.mode.chat", file: file, line: line)
        try await window.settle()
    }

    /// Typed first, chosen next: the caret stays where it was in the draft,
    /// and a selected range stays selected, whether or not the editor had the focus.
    func testAChoiceKeepsTheDraftsCaretAndSelection() async throws {
        let caret = NSRange(location: 18, length: 0), selection = NSRange(location: 6, length: 7)
        for (range, editorFocused) in [(caret, false), (selection, false), (caret, true), (selection, true)] {
            let fixture = try await Fixture()
            try await mounted(fixture) { window in
                try await prepareDraft(fixture, in: window, selection: range, editorFocused: editorFocused)
                try await chooseThinkingLevel(in: window)
                let editor = try XCTUnwrap(window.editor)
                XCTAssertTrue(window.focusIsInEditor, "thinking, \(range), focused before \(editorFocused): \(window.responderName)")
                XCTAssertEqual(editor.selectedRange(), range, "thinking, focused before \(editorFocused)")
                XCTAssertEqual(editor.string, Self.draftText)

                if !editorFocused { try window.focusOtherField() }
                try await chooseChat(in: window)
                XCTAssertTrue(window.focusIsInEditor, "mode, \(range), focused before \(editorFocused): \(window.responderName)")
                XCTAssertEqual(editor.selectedRange(), range, "mode, focused before \(editorFocused)")
            }
        }
    }

    /// "Continue with a note" and editing a queued turn ask as before: the
    /// caret goes to the start of the draft.
    func testTheNoteRequestStillPutsTheCaretAtTheStart() async throws {
        let fixture = try await Fixture()
        try await mounted(fixture) { window in
            try await prepareDraft(fixture, in: window, selection: NSRange(location: 18, length: 0), editorFocused: false)
            window.host.rootView = AnyView(fixture.composer(focusRequest: UUID()))
            try await window.settle()
            let editor = try XCTUnwrap(window.editor)
            XCTAssertTrue(window.focusIsInEditor, "after the note request: \(window.responderName)")
            XCTAssertEqual(editor.selectedRange(), NSRange(location: 0, length: 0))
        }
    }

    /// Fact only, no assertion on the result: which view the main window's
    /// real content puts first when its window is ordered front, not key.
    func testReportTheRootContentsFirstResponder() async throws {
        let store = try ChatStore(unavailableReason: "Composer focus root fixture")
        let thread = try store.createThread(mode: .local)
        let library = ModelLibrary(rootPaths: [], persistRootPaths: false)
        let root = TestFixtureDirectory.root.appendingPathComponent("ComposerFocus-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let skills = AppSkillLibrary(rootURL: root.appendingPathComponent("skills"))
        let personas = AppPersonaLibrary(storageRootURL: root.appendingPathComponent("personas"), mutationAllowed: { false })
        let content = ContentView(chatController: ChatController(), applicationDelegate: ApplicationDelegate(),
            fixtureSelectedThreads: [thread], fixtureSidebarVisible: true)
            .environment(RuntimeCoordinator()).environment(library).environment(store)
            .environment(skills).environment(personas)
            .environment(\.locale, Locale(identifier: "en"))
            .frame(width: 1100, height: 760)
        let window = Window(content, width: 1100, height: 760)
        defer { window.close() }
        try await window.settle()
        func describe(_ responder: NSResponder?) -> String {
            guard let responder else { return "nil" }
            if responder === window.window { return "the window itself (no view)" }
            if responder is PromptEditorTextView { return "composer editor" }
            if let field = responder as? NSTextField {
                return "NSTextField placeholder=\(field.placeholderString ?? "-") id=\(field.accessibilityIdentifier())"
            }
            if let text = responder as? NSTextView, text.isFieldEditor, let field = text.delegate as? NSTextField {
                return "field editor of NSTextField placeholder=\(field.placeholderString ?? "-")"
            }
            return String(describing: type(of: responder))
        }
        let firstKeyView = window.host.nextValidKeyView
        print("[ComposerFocusFact] isKeyWindow=\(window.window.isKeyWindow) canBecomeKey=\(window.window.canBecomeKey)")
        print("[ComposerFocusFact] initialFirstResponder=\(describe(window.window.initialFirstResponder))")
        print("[ComposerFocusFact] firstResponder=\(describe(window.window.firstResponder))")
        print("[ComposerFocusFact] first valid key view after the content view=\(describe(firstKeyView))")
        var loop: [String] = [], next = window.host.nextKeyView
        while let view = next, loop.count < 6, view !== window.host { loop.append(describe(view)); next = view.nextKeyView }
        print("[ComposerFocusFact] key view loop from the content view=\(loop)")
        XCTAssertNotNil(window.editor, "the composer is mounted")
    }

    // MARK: - A new conversation

    private static let searchPlaceholder = "Search conversations"
    private static let existingTitle = "Focus fixture existing chat"
    private static let existingDraft = "The existing chat's draft"

    /// A title of its own, so the sidebar row is told apart from the button.
    private static func rename(_ thread: ChatThread, _ title: String) {
        thread.title = title
        thread.automaticTitleKindStorage = "custom"
    }

    /// The main window's real content with one existing chat, which has a
    /// draft of its own, selected or not.
    @MainActor
    private final class Root {
        let store: ChatStore
        let existing: ChatThread
        let library = ModelLibrary(rootPaths: [], persistRootPaths: false)
        let window: Window

        init(existingSelected: Bool) throws {
            store = try ChatStore(unavailableReason: "New conversation focus fixture")
            existing = try store.createThread(mode: .local)
            ComposerFocusAfterChoiceTests.rename(existing, ComposerFocusAfterChoiceTests.existingTitle)
            library.composerDraft(for: existing.id).text = ComposerFocusAfterChoiceTests.existingDraft
            let root = TestFixtureDirectory.root.appendingPathComponent("NewConversationFocus-\(UUID().uuidString)",
                                                                       isDirectory: true)
            try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
            let skills = AppSkillLibrary(rootURL: root.appendingPathComponent("skills"))
            let personas = AppPersonaLibrary(storageRootURL: root.appendingPathComponent("personas"),
                                             mutationAllowed: { false })
            let content = ContentView(chatController: ChatController(), applicationDelegate: ApplicationDelegate(),
                fixtureSelectedThreads: existingSelected ? [existing] : [], fixtureSidebarVisible: true)
                .environment(RuntimeCoordinator()).environment(library).environment(store)
                .environment(skills).environment(personas)
                .environment(\.locale, Locale(identifier: "en"))
                .frame(width: 1100, height: 760)
            window = Window(content, width: 1100, height: 760)
        }

        var search: NSTextField? { window.textField(ComposerFocusAfterChoiceTests.searchPlaceholder) }
        var created: [ChatThread] { store.threads.filter { $0.id != existing.id } }

        /// Puts the caret into the sidebar's search field, as a click there would.
        func focusSearch(file: StaticString = #filePath, line: UInt = #line) throws {
            let field = try XCTUnwrap(search, "the search field", file: file, line: line)
            XCTAssertTrue(window.window.makeFirstResponder(field), file: file, line: line)
            XCTAssertTrue(window.focusIsIn(field), "the search field has the focus", file: file, line: line)
        }

        /// The one composer shown is the new, empty conversation's and has the caret.
        func assertNewConversationsComposerIsFocused(_ context: String,
                                                     file: StaticString = #filePath, line: UInt = #line) {
            XCTAssertEqual(created.count, 1, "one conversation was created", file: file, line: line)
            XCTAssertEqual(window.editors.count, 1, "one composer is shown", file: file, line: line)
            XCTAssertEqual(window.editor?.string, "", "the composer is the new conversation's", file: file, line: line)
            XCTAssertTrue(window.focusIsInEditor, "\(context): \(window.responderName)", file: file, line: line)
        }
    }

    private func mountedRoot(existingSelected: Bool = true, _ body: (Root) async throws -> Void) async throws {
        let root = try Root(existingSelected: existingSelected)
        defer { root.window.close() }
        try await N30Accessibility.withTree {
            try await root.window.settle()
            try await body(root)
        }
    }

    /// The sidebar's "New conversation" button: the caret leaves the empty
    /// search field for the new conversation's composer.
    func testNewConversationFromTheSidebarFocusesItsComposer() async throws {
        try await mountedRoot { root in
            XCTAssertEqual(root.window.editor?.string, Self.existingDraft, "the existing chat is shown")
            try root.focusSearch()
            try root.window.press("sidebar.newChat")
            try await root.window.settle()
            root.assertNewConversationsComposerIsFocused("after New conversation")
            XCTAssertEqual(root.search?.stringValue, "")
        }
    }

    /// Text typed in the search field stays there; the caret still goes to
    /// the new conversation's composer.
    func testNewConversationKeepsTheSearchTextAndTakesTheCaret() async throws {
        try await mountedRoot { root in
            try root.focusSearch()
            let fieldEditor = try XCTUnwrap(root.window.window.firstResponder as? NSTextView, "the search field editor")
            fieldEditor.insertText("Focus", replacementRange: NSRange(location: NSNotFound, length: 0))
            try await root.window.settle()
            XCTAssertEqual(root.search?.stringValue, "Focus")
            XCTAssertTrue(root.window.focusIsIn(root.search), "still typing in search: \(root.window.responderName)")

            try root.window.press("sidebar.newChat")
            try await root.window.settle()
            root.assertNewConversationsComposerIsFocused("after New conversation with a search")
            XCTAssertEqual(root.search?.stringValue, "Focus", "the search text is kept")
        }
    }

    /// The empty state's "New conversation" button.
    func testNewConversationFromTheEmptyStateFocusesItsComposer() async throws {
        try await mountedRoot(existingSelected: false) { root in
            XCTAssertTrue(root.window.editors.isEmpty, "no conversation is shown")
            try root.focusSearch()
            try root.window.press("workspace.newConversation")
            try await root.window.settle()
            root.assertNewConversationsComposerIsFocused("after the empty state's New conversation")
        }
    }

    /// Choosing a conversation in the sidebar moves no caret, the new one
    /// chosen again included: the request belonged to its creation only.
    func testSelectingAConversationLeavesTheFocusWhereItWas() async throws {
        try await mountedRoot { root in
            try root.focusSearch()
            try root.window.press("sidebar.newChat")
            try await root.window.settle()
            let created = try XCTUnwrap(root.created.first, "the new conversation")
            Self.rename(created, "Focus fixture new chat")

            try root.focusSearch()
            try root.window.pressRow(titled: Self.existingTitle)
            try await root.window.settle()
            XCTAssertEqual(root.window.editor?.string, Self.existingDraft, "the existing chat is shown")
            XCTAssertTrue(root.window.focusIsIn(root.search), "after the existing chat is chosen: \(root.window.responderName)")

            try root.window.pressRow(titled: created.displayTitle)
            try await root.window.settle()
            XCTAssertEqual(root.window.editor?.string, "", "the new chat is shown again")
            XCTAssertTrue(root.window.focusIsIn(root.search), "after the new chat is chosen again: \(root.window.responderName)")
        }
    }

    /// A conversation the app creates by itself, as a scheduled task does,
    /// moves no caret, neither when it appears nor when it is chosen.
    func testAConversationCreatedWithoutTheUserActionLeavesTheFocus() async throws {
        try await mountedRoot { root in
            try root.focusSearch()
            let made = try root.store.createThread(mode: .local)
            Self.rename(made, "Focus fixture scheduled chat")
            try await root.window.settle()
            XCTAssertEqual(root.window.editor?.string, Self.existingDraft, "the existing chat is still shown")
            XCTAssertTrue(root.window.focusIsIn(root.search), "after a chat is created: \(root.window.responderName)")

            try root.window.pressRow(titled: made.displayTitle)
            try await root.window.settle()
            XCTAssertEqual(root.window.editor?.string, "", "the created chat is shown")
            XCTAssertTrue(root.window.focusIsIn(root.search), "after it is chosen: \(root.window.responderName)")
        }
    }

    @MainActor private final class Taken { var count = 0 }

    /// A new conversation whose composer does not take input drops the
    /// request: the editor is not focused, then or once it is enabled.
    func testANewConversationsDisabledComposerDropsTheRequest() async throws {
        let fixture = try await Fixture()
        let taken = Taken()
        let request = NewConversationFocusRequest(id: UUID()) { taken.count += 1 }
        let window = Window(fixture.composer(isInputEnabled: false).environment(\.newConversationFocus, request))
        defer { window.close() }
        try await window.settle()
        XCTAssertEqual(taken.count, 1, "the request is taken once")
        XCTAssertFalse(window.focusIsInEditor, "a disabled editor: \(window.responderName)")

        window.host.rootView = AnyView(fixture.composer(isInputEnabled: true))
        try await window.settle()
        XCTAssertFalse(window.focusIsInEditor, "once enabled, nothing is left pending: \(window.responderName)")
        XCTAssertEqual(taken.count, 1)
    }
}
