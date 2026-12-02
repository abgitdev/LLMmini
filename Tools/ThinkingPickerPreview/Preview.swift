import AppKit
import SwiftUI
#if GAUGE_SPECIMENS
import XCTest
#endif

/// Static preview scaffolding only. Picker, budget editor, typography and colors
/// are compiled from the production sources by preview-thinking-picker.py.
@main
struct ThinkingPickerPreview {
    @MainActor static func main() throws {
        setbuf(stdout, nil)
        #if GAUGE_SPECIMENS
        if CommandLine.arguments[1] == "--gauge-tests" {
            let suite = GaugeMappingTests.defaultTestSuite
            suite.run()
            guard let run = suite.testRun, run.executionCount == 3, run.totalFailureCount == 0 else {
                throw NSError(domain: "ThinkingGaugeTests", code: 1)
            }
            print("PASS gauge XCTest: \(run.executionCount) tests; \(run.totalFailureCount) failures")
            return
        }
        #endif
        NSApplication.shared.setActivationPolicy(.prohibited)
        let output = URL(fileURLWithPath: CommandLine.arguments[1])
        let language = CommandLine.arguments[2]
        let locale = Locale(identifier: language == "en" ? "en_US" : "ru_RU")
        if language == "en" {
            NSApp.accessibilitySetValue(true, forAttribute: .init(rawValue: "AXManualAccessibility"))
            NSApp.accessibilitySetValue(true, forAttribute: .init(rawValue: "AXEnhancedUserInterface"))
            try verifyControls()
            try verifyCustomBudget()
        }
        #if GAUGE_SPECIMENS
        try renderGauges(output: output, language: language, locale: locale)
        #else
        for dark in [false, true] {
            let suffix = "\(language)-\(dark ? "dark" : "light")"
            let options = ReasoningStrength.allCases.map { strength in
                ThinkingPickerOption(id: strength.rawValue, title: strength.displayName,
                    detail: ThinkingPickerPolicy.detail(for: strength), gauge: .strength(strength), recommended: strength == .medium,
                    costly: strength == .high || strength == .xhigh)
            }
            try render(ComposerSpecimen(modern: false), name: "before-composer-" + suffix, width: 420,
                       dark: dark, locale: locale, output: output)
            try render(ComposerSpecimen(modern: true), name: "after-composer-" + suffix, width: 420,
                       dark: dark, locale: locale, output: output)
            try render(BeforeMenu(), name: "before-menu-" + suffix, width: 250,
                       dark: dark, locale: locale, output: output)
            try render(ThinkingEffortContent(options: options, selectedID: "medium", budget: .constant(2048), select: { _ in }),
                       name: "after-menu-" + suffix, width: 304, dark: dark, locale: locale, output: output)
            try render(SettingsSpecimen(modern: false), name: "before-settings-" + suffix, width: 620,
                       dark: dark, locale: locale, output: output)
            try render(SettingsSpecimen(modern: true), name: "after-settings-" + suffix, width: 620,
                       dark: dark, locale: locale, output: output)
            try render(ThinkingBudgetContent(selection: .constant(6000)), name: "after-custom-" + suffix,
                       width: 304, dark: dark, locale: locale, output: output)
            try render(ThinkingBudgetContent(selection: .constant(0)), name: "after-budget-" + suffix,
                       width: 304, dark: dark, locale: locale, output: output)
            try render(ThinkingEffortContent(options: [
                .init(id: "none", title: String(localized: "Off"), detail: ThinkingPickerPolicy.detail(for: .none), gauge: .off),
                .init(id: "medium", title: String(localized: "On"), detail: ThinkingPickerPolicy.detail(for: .medium), gauge: .automatic, recommended: true)
            ], selectedID: "none", budget: .constant(0), select: { _ in }),
                       name: "after-binary-" + suffix, width: 304, dark: dark, locale: locale, output: output)
        }
        #endif
    }

    @MainActor static func verifyControls() throws {
        var selections: [String] = []
        var dismissed = false
        let options = ReasoningStrength.allCases.map {
            ThinkingPickerOption(id: $0.rawValue, title: $0.displayName, detail: ThinkingPickerPolicy.detail(for: $0), gauge: .strength($0))
        }
        let host = NSHostingView(rootView: ThinkingChoiceList(options: options, selectedID: "medium",
            identifier: "test.thinking", select: { selections.append($0) })
            .onExitCommand { dismissed = true }.frame(width: 304))
        let window = NSWindow(contentRect: .init(x: -10000, y: -10000, width: 304, height: 500),
            styleMask: [.borderless], backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false; window.contentView = host
        defer { window.contentView = nil; window.close() }
        RunLoop.main.run(until: Date().addingTimeInterval(0.1))
        host.layoutSubtreeIfNeeded()
        var checks = 0
        func require(_ condition: Bool, _ message: String) throws {
            checks += 1
            if !condition { throw NSError(domain: "ThinkingPickerPreview", code: 1,
                                          userInfo: [NSLocalizedDescriptionKey: message]) }
        }
        try require(selections.isEmpty, "Mounting a choice list must not select anything")
        let nodes = accessibilityNodes(host)
        for option in options {
            let node = nodes.first { getter($0, "accessibilityIdentifier") as? String == "test.thinking." + option.id }
            try require(node != nil, "Missing accessible choice: " + option.id)
            if let node {
                try require(getter(node, "accessibilityRole") as? String == "AXButton", "Choice must expose its native button role")
                try require(getter(node, "accessibilityLabel") as? String == option.title, "Choice must expose its localized name")
            }
        }
        func key(_ characters: String, code: UInt16) {
            let event = NSEvent.keyEvent(with: .keyDown, location: .zero, modifierFlags: [], timestamp: 0,
                windowNumber: window.windowNumber, context: nil, characters: characters,
                charactersIgnoringModifiers: characters, isARepeat: false, keyCode: code)!
            window.sendEvent(event)
            let release = NSEvent.keyEvent(with: .keyUp, location: .zero, modifierFlags: [], timestamp: 0,
                windowNumber: window.windowNumber, context: nil, characters: characters,
                charactersIgnoringModifiers: characters, isARepeat: false, keyCode: code)!
            window.sendEvent(release)
            RunLoop.main.run(until: Date().addingTimeInterval(0.03))
        }
        key("\u{f701}", code: 125)
        try require(selections.isEmpty, "Arrow navigation must not change the saved choice")
        key("\r", code: 36)
        try require(selections == ["high"], "Return must activate the focused choice after Arrow Down")
        key(" ", code: 49)
        try require(selections == ["high", "high"], "Space must activate the focused native button")
        key("\u{f700}", code: 126)
        key("\r", code: 36)
        try require(selections.last == "medium", "Arrow Up must restore focus to Medium")
        key("\t", code: 48)
        key("\r", code: 36)
        try require(selections.last == "high", "Tab must move focus to the next native choice")
        key("\u{1b}", code: 53)
        try require(dismissed, "Escape must dismiss the panel")
        let low = nodes.first { getter($0, "accessibilityIdentifier") as? String == "test.thinking.low" }!
        let selector = NSSelectorFromString("accessibilityPerformPress")
        if low.responds(to: selector), let implementation = low.method(for: selector) {
            typealias Press = @convention(c) (AnyObject, Selector) -> Bool
            let pressed = unsafeBitCast(implementation, to: Press.self)(low, selector)
            try require(pressed, "VoiceOver press failed")
            try require(selections.last == "low", "VoiceOver press must select the exact choice")
        } else { throw CocoaError(.featureUnsupported) }
        print("PASS native controls: \(checks) assertions; named buttons, read-only mount and arrows, Return, Space, Tab, Up/Down, Escape, VoiceOver press")
    }

    @MainActor static func verifyCustomBudget() throws {
        var stored = 2048
        var writes = 0
        let binding = Binding(get: { stored }, set: { stored = $0; writes += 1 })
        let host = NSHostingView(rootView: ThinkingBudgetContent(selection: binding).environment(\.locale, Locale(identifier: "en_US")))
        let window = NSWindow(contentRect: .init(x: -10000, y: -10000, width: 304, height: 550),
            styleMask: [.borderless], backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false; window.contentView = host
        defer { window.contentView = nil; window.close() }
        RunLoop.main.run(until: Date().addingTimeInterval(0.05)); host.layoutSubtreeIfNeeded()
        func require(_ condition: Bool, _ message: String) throws {
            if !condition { throw NSError(domain: "ThinkingPickerPreview", code: 2,
                                          userInfo: [NSLocalizedDescriptionKey: message]) }
        }
        let custom = accessibilityNodes(host).first { getter($0, "accessibilityIdentifier") as? String == "thinking.budget.custom" }!
        let selector = NSSelectorFromString("accessibilityPerformPress")
        typealias Press = @convention(c) (AnyObject, Selector) -> Bool
        let press = unsafeBitCast(custom.method(for: selector)!, to: Press.self)
        try require(press(custom, selector), "Custom must be an accessible button")
        RunLoop.main.run(until: Date().addingTimeInterval(0.05)); host.layoutSubtreeIfNeeded()
        try require(stored == 2048 && writes == 0, "Opening Custom must preserve the preset")
        func editable(_ view: NSView) -> NSTextField? {
            if let field = view as? NSTextField, field.isEditable { return field }
            return view.subviews.lazy.compactMap(editable).first
        }
        guard let field = editable(host) else { throw CocoaError(.featureUnsupported) }
        try require(window.makeFirstResponder(field), "Custom field must accept keyboard focus")
        guard let editor = field.currentEditor() as? NSTextView else { throw CocoaError(.featureUnsupported) }
        for (text, expected, expectedWrites) in [("0", 2048, 0), ("invalid", 2048, 0), ("6000", 6000, 1)] {
            editor.selectAll(nil); editor.insertText(text, replacementRange: editor.selectedRange())
            try require(stored == 2048 && writes == 0, "Typing must not write the preference")
            editor.doCommand(by: #selector(NSResponder.insertNewline(_:)))
            RunLoop.main.run(until: Date().addingTimeInterval(0.03))
            try require(stored == expected && writes == expectedWrites, "Custom commit must preserve invalid drafts or store 6000 exactly")
            _ = window.makeFirstResponder(field)
        }
        print("PASS custom budget: 9 assertions; read-only open and typing, invalid drafts rejected, exact 6000-token commit")
    }

    @MainActor static func getter(_ object: NSObject, _ name: String) -> Any? {
        let selector = NSSelectorFromString(name)
        guard object.responds(to: selector) else { return nil }
        return object.perform(selector)?.takeUnretainedValue()
    }

    @MainActor static func accessibilityNodes(_ host: NSView) -> [NSObject] {
        var pending: [Any] = [host], result: [NSObject] = []
        var seen = Set<ObjectIdentifier>()
        while let item = pending.popLast(), result.count < 1000 {
            guard let object = item as? NSObject, seen.insert(ObjectIdentifier(object)).inserted else { continue }
            result.append(object)
            pending += getter(object, "accessibilityChildren") as? [Any] ?? []
            if let view = object as? NSView { pending += view.subviews }
        }
        return result
    }

    @MainActor static func render<V: View>(_ view: V, name: String, width: CGFloat, dark: Bool,
                                          locale: Locale, output: URL) throws {
        let appearance = NSAppearance(named: dark ? .darkAqua : .aqua)!
        let host = NSHostingView(rootView: view.frame(width: width)
            .fixedSize(horizontal: false, vertical: true)
            .background(LLMiniUI.raised)
            .environment(\.colorScheme, dark ? .dark : .light).environment(\.locale, locale))
        host.appearance = appearance
        let window = NSWindow(contentRect: .init(x: -10000, y: -10000, width: width, height: 800),
            styleMask: [.borderless], backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false
        window.appearance = appearance
        window.contentView = host
        defer { window.contentView = nil; window.close() }
        RunLoop.main.run(until: Date().addingTimeInterval(0.03))
        host.layoutSubtreeIfNeeded()
        let size = host.fittingSize
        window.setContentSize(size)
        host.setFrameSize(size)
        host.layoutSubtreeIfNeeded()
        guard let bitmap = host.bitmapImageRepForCachingDisplay(in: host.bounds) else { throw CocoaError(.fileWriteUnknown) }
        host.cacheDisplay(in: host.bounds, to: bitmap)
        guard let png = bitmap.representation(using: .png, properties: [:]) else { throw CocoaError(.fileWriteUnknown) }
        try png.write(to: output.appendingPathComponent(name + ".png"))
        print(name)
    }
}

private struct ComposerSpecimen: View {
    let modern: Bool
    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            HStack(spacing: 12) {
                Text("Chat").font(LLMiniType.captionStrong)
                Text("Qwen · MLX").font(LLMiniType.caption).foregroundStyle(LLMiniUI.inkMuted)
                Spacer(minLength: 0)
                if modern { ThinkingPickerLabel(title: String(localized: "Medium") + " · 2K", gauge: .medium) }
                else {
                    Text(String(localized: "Thinking") + " · " + String(localized: "Medium") + " · 2K")
                        .font(LLMiniType.caption).foregroundStyle(LLMiniUI.inkMuted)
                        .padding(.horizontal, 7).frame(height: 30).fixedSize()
                }
            }
            Text("Message").font(LLMiniType.body).foregroundStyle(LLMiniUI.inkMuted)
            HStack { Image(systemName: "plus"); Spacer(); Image(systemName: "arrow.up.circle.fill") }
                .foregroundStyle(LLMiniUI.inkMuted)
        }
        .padding(14).background(LLMiniUI.canvas, in: RoundedRectangle(cornerRadius: LLMiniUI.Radius.composer))
        .overlay(RoundedRectangle(cornerRadius: LLMiniUI.Radius.composer).strokeBorder(LLMiniUI.hairline))
        .padding(12)
    }
}

#if !GAUGE_SPECIMENS
private struct BeforeMenu: View {
    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            ForEach(ReasoningStrength.allCases) { strength in
                Button {} label: { ThinkingMenuRow(title: strength.displayName, selected: strength == .medium) }
                    .buttonStyle(.plain)
            }
        }.padding(8)
    }
}

#endif

struct SettingsSpecimen: View {
    let modern: Bool
    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text(String(localized: "Reasoning limit").uppercased()).font(LLMiniType.groupHeader).foregroundStyle(LLMiniUI.inkMuted)
            LLMiniSheetRow(title: String(localized: "Agent steps and Chat replies"),
                subtitle: String(localized: "A fixed limit ends reasoning after the selected number of tokens in each Agent step and Chat reply. Automatic keeps each model's own levels and leaves Chat thinking unchanged. No limit never cuts reasoning.")) {
                if modern { ThinkingBudgetPicker(selection: .constant(2048)) }
                else {
                    LLMiniSegmentedControl(selection: .constant(2048), items:
                        [.init(value: 0, title: String(localized: "Automatic"))]
                        + ReasoningBudgetPolicy.presetLimits.map { .init(value: $0, title: "\($0 / 1024)K") }
                        + [.init(value: -1, title: String(localized: "No limit"))]).frame(width: 196)
                }
            }
            if !modern {
                LLMiniNumberField(title: String(localized: "Custom limit"),
                    subtitle: String(localized: "Tokens per Agent step or Chat reply (256–131,072)"),
                    value: .constant(2048), commitRange: ReasoningBudgetPolicy.limitRange)
            }
        }.padding(16)
    }
}
