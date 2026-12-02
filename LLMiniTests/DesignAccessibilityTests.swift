import AppKit
import SwiftUI
import XCTest
@testable import LLMini

@MainActor
final class DesignAccessibilityTests: XCTestCase {
    private final class ReasoningLimitValue {
        var value: Int
        var writes = 0
        init(_ value: Int) { self.value = value }
    }

    private func withReasoningLimitField(_ initial: Int,
        body: (NSWindow, NSTextField, ReasoningLimitValue) async throws -> Void) async throws {
        let state = ReasoningLimitValue(initial)
        let host = NSHostingView(rootView: LLMiniNumberField(title: "Custom limit",
            placeholder: initial <= 0 ? ReasoningBudgetPolicy.limitTitle(initial) : "0",
            value: Binding(get: { state.value }, set: { state.value = $0; state.writes += 1 }),
            commitRange: ReasoningBudgetPolicy.limitRange)
            .frame(width: 400).environment(\.locale, Locale(identifier: "en_US")))
        let window = NSWindow(contentRect: .init(x: 0, y: 0, width: 400, height: 80),
            styleMask: [.titled], backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false; window.contentView = host
        defer { window.contentView = nil; window.close() }
        window.makeKeyAndOrderFront(nil)
        try await Task.sleep(for: .milliseconds(50)); host.layoutSubtreeIfNeeded()
        func editable(_ view: NSView) -> NSTextField? {
            if let field = view as? NSTextField, field.isEditable { return field }
            return view.subviews.lazy.compactMap(editable).first
        }
        try await body(window, XCTUnwrap(editable(host)), state)
    }

    func testUntouchedReasoningLimitModesKeepSettingOnBlurAndReturn() async throws {
        for initial in [ReasoningBudgetPolicy.automaticLimit, ReasoningBudgetPolicy.unlimited, 1536] {
            try await withReasoningLimitField(initial) { window, field, state in
                let expected = initial <= 0 ? "" : initial.formatted(.number.locale(Locale(identifier: "en_US")))
                XCTAssertEqual(field.stringValue, expected)
                if initial <= 0 { XCTAssertEqual(field.placeholderString, ReasoningBudgetPolicy.limitTitle(initial)) }
                for returnKey in [false, true] {
                    XCTAssertTrue(window.makeFirstResponder(field))
                    try await Task.sleep(for: .milliseconds(20))
                    let editor = try XCTUnwrap(field.currentEditor() as? NSTextView)
                    XCTAssertEqual(editor.string, expected)
                    if returnKey { editor.doCommand(by: #selector(NSResponder.insertNewline(_:))) }
                    else { XCTAssertTrue(window.makeFirstResponder(nil)) }
                    try await Task.sleep(for: .milliseconds(30))
                    XCTAssertEqual(state.value, initial)
                    XCTAssertEqual(state.writes, 0, "Unchanged drafts must never write the binding")
                    XCTAssertEqual(field.stringValue, expected)
                    XCTAssertTrue(window.makeFirstResponder(nil))
                }
            }
        }
    }

    func testExplicitNonpositiveReasoningInputKeepsPreviousSettingAnd300Commits() async throws {
        for initial in [ReasoningBudgetPolicy.automaticLimit, ReasoningBudgetPolicy.unlimited, 1536] {
            try await withReasoningLimitField(initial) { window, field, state in
                for (text, expected) in [("0", initial), ("-5", initial), ("300", 300), ("300", 300), ("0", 300), ("-5", 300)] {
                    XCTAssertTrue(window.makeFirstResponder(field))
                    try await Task.sleep(for: .milliseconds(20))
                    let editor = try XCTUnwrap(field.currentEditor() as? NSTextView)
                    let previous = state.value
                    editor.selectAll(nil); editor.insertText(text, replacementRange: editor.selectedRange())
                    XCTAssertEqual(state.value, previous)
                    editor.doCommand(by: #selector(NSResponder.insertNewline(_:)))
                    try await Task.sleep(for: .milliseconds(30))
                    XCTAssertEqual(state.value, expected, text)
                    XCTAssertEqual(state.writes, expected == 300 ? 1 : 0)
                    XCTAssertEqual(field.stringValue, expected <= 0 ? "" : expected.formatted(.number.locale(Locale(identifier: "en_US"))))
                    XCTAssertTrue(window.makeFirstResponder(nil))
                }
            }
        }
    }

    func testReasoningIntegerFieldCommitsOnReturnAndFocusLossWithoutRewritingKeystrokes() async throws {
        var value = 1536
        let host = NSHostingView(rootView: LLMiniNumberField(title: "Custom limit",
            value: Binding(get: { value }, set: { value = $0 }), commitRange: ReasoningBudgetPolicy.limitRange)
            .frame(width: 400).environment(\.locale, Locale(identifier: "en_US")))
        let window = NSWindow(contentRect: .init(x: 0, y: 0, width: 400, height: 80),
            styleMask: [.titled], backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false; window.contentView = host
        defer { window.contentView = nil; window.close() }
        window.makeKeyAndOrderFront(nil)
        try await Task.sleep(for: .milliseconds(50)); host.layoutSubtreeIfNeeded()
        func editable(_ view: NSView) -> NSTextField? {
            if let field = view as? NSTextField, field.isEditable { return field }
            return view.subviews.lazy.compactMap(editable).first
        }
        let field = try XCTUnwrap(editable(host))
        for (text, expected, returnKey) in [("256", 256, true), ("1536", 1536, false), ("", 1536, true),
                                           ("invalid", 1536, false), ("99", 256, true), ("200000", 131072, false)] {
            XCTAssertTrue(window.makeFirstResponder(field))
            try await Task.sleep(for: .milliseconds(20))
            let editor = try XCTUnwrap(field.currentEditor() as? NSTextView)
            let previous = value
            editor.selectAll(nil)
            editor.insertText("", replacementRange: editor.selectedRange())
            for character in text {
                editor.insertText(String(character), replacementRange: editor.selectedRange())
                try await Task.sleep(for: .milliseconds(5))
                XCTAssertEqual(value, previous, text)
            }
            XCTAssertEqual(editor.string, text)
            if returnKey { editor.doCommand(by: #selector(NSResponder.insertNewline(_:))) }
            else { XCTAssertTrue(window.makeFirstResponder(nil)) }
            try await Task.sleep(for: .milliseconds(30))
            XCTAssertEqual(value, expected, text)
            XCTAssertEqual(field.stringValue, expected.formatted(.number.locale(Locale(identifier: "en_US"))))
            XCTAssertTrue(window.makeFirstResponder(nil))
        }
    }

    func testOtherIntegerFieldCallSitesKeepTheirExistingBindingMode() async throws {
        // GGUF context, Quantize after tokens, and Window tokens are the other
        // call sites. None opts into the custom limit's deferred range.
        for (title, initial) in [("GGUF context", 0), ("Quantize after tokens", 256), ("Window tokens", 4096)] {
            var stored = initial
            let field = LLMiniNumberField(title: title, value: Binding(get: { stored }, set: { stored = $0 }))
            XCTAssertNil(field.commitRange)
            let host = NSHostingView(rootView: field.frame(width: 400))
            host.layoutSubtreeIfNeeded()
            XCTAssertGreaterThan(host.fittingSize.height, 0)
        }
    }

    func testSamplingStylesMapToExactSettingsAndPreserveCustomValues() {
        XCTAssertEqual(SamplingStylePreset.matching(
            temperature: ChatGenerationDefaults.temperature,
            topP: ChatGenerationDefaults.topP
        ), .balanced)
        XCTAssertEqual(SamplingStylePreset.matching(temperature: 0.6, topP: 0.95), .precise)
        XCTAssertEqual(SamplingStylePreset.matching(temperature: 1.1, topP: 0.95), .creative)
        XCTAssertEqual(SamplingStylePreset.matching(temperature: 0.33, topP: 0.91), .custom)
        XCTAssertNil(SamplingStylePreset.custom.values)
    }

    func testNewAgentChatRemainsAutomaticUntilTheModelIsKnown() {
        let thread = ChatThread()
        thread.presencePenalty = 1.1
        AgentSamplingDefaults.applyIfNeeded(to: thread)
        XCTAssertEqual(thread.temperature, ChatGenerationDefaults.temperature)
        XCTAssertEqual(thread.topP, ChatGenerationDefaults.topP)
        XCTAssertEqual(thread.presencePenalty, 1.1)
        XCTAssertEqual(thread.samplingStyleChoiceStorage, "automatic")
        XCTAssertTrue(ModelProfileDefaults.isUntouched(thread),
            "Choosing Agent before a model must not prevent later model-profile adoption")
    }

    func testAgentDefaultPreservesExplicitAndLegacySampling() {
        for marker: String? in [nil, "balanced", "creative", "custom"] {
            let thread = ChatThread()
            thread.samplingStyleChoiceStorage = marker
            if marker == nil { thread.temperature = 0.4 }
            let before = ChatSettingsSnapshot(thread)
            AgentSamplingDefaults.applyIfNeeded(to: thread)
            XCTAssertEqual(ChatSettingsSnapshot(thread), before)
        }
        let thread = ChatThread()
        thread.temperature = 0.4
        thread.samplingStyleChoiceStorage = "custom"
        AgentSamplingDefaults.applyIfNeeded(to: thread)
        XCTAssertEqual(thread.temperature, 0.4)
    }

    func testNewAgentOverridesInheritedGlobalStyleWithoutChangingGlobalDefaults() throws {
        let defaults = MemoryOnlyTestDefaults()
        defaults.set(1.1, forKey: ChatDefaults.Key.temperature)
        defaults.set(0.8, forKey: ChatDefaults.Key.topP)
        let thread = ChatDefaults.makeThread(defaults: defaults)
        XCTAssertEqual(thread.temperature, ChatGenerationDefaults.temperature)
        XCTAssertEqual(thread.samplingStyleChoiceStorage, "automatic")
        AgentSamplingDefaults.applyIfNeeded(to: thread)
        XCTAssertEqual(thread.samplingStyleChoiceStorage, "automatic")
        XCTAssertTrue(ModelProfileDefaults.isUntouched(thread))
        XCTAssertEqual(defaults.double(forKey: ChatDefaults.Key.temperature), 1.1)
    }

    func testComposerContextRingUsesActualLimitAtWarningAndOverflow() {
        XCTAssertEqual(ComposerContextRingState(nil), .unavailable)
        XCTAssertEqual(ComposerContextRingState(.init(usedTokens: 849, contextLimit: 1_000)), .normal)
        XCTAssertEqual(ComposerContextRingState(.init(usedTokens: 850, contextLimit: 1_000)), .warning)
        XCTAssertEqual(ComposerContextRingState(.init(usedTokens: 1_000, contextLimit: 1_000)), .warning)
        XCTAssertEqual(ComposerContextRingState(.init(usedTokens: 1_001, contextLimit: 1_000)), .overLimit)
    }
    func testFourModeControlsKeepReadableWidthsAndCompactScrollAccess() {
        let count = LLMiniModeControlMetrics.composerControlCount
        XCTAssertEqual(count, 4, "Agent must have its own visible mode control")
        // An intermediate pane fits all four equal controls without scrolling.
        let compactColumn = LLMiniModeControlMetrics.columnWidth(
            availableWidth: 420,
            count: count
        )
        XCTAssertEqual(compactColumn, 99, accuracy: 0.0001)
        XCTAssertEqual(
            LLMiniModeControlMetrics.rowWidth(for: count, columnWidth: compactColumn),
            420,
            accuracy: 0.0001
        )
        XCTAssertEqual(
            LLMiniModeControlMetrics.columnWidth(availableWidth: 644, count: count),
            112
        )
        XCTAssertEqual(
            LLMiniModeControlMetrics.rowWidth(for: count, columnWidth: 112),
            472
        )
        // A 350 pt split pane leaves 294 pt after dock insets. Below 376 pt
        // ViewThatFits chooses scrolling instead of clipping control labels.
        for availableWidth: CGFloat in [294, 220] {
            let narrowColumn = LLMiniModeControlMetrics.columnWidth(
                availableWidth: availableWidth,
                count: count
            )
            XCTAssertEqual(narrowColumn, 88)
            XCTAssertGreaterThan(
                LLMiniModeControlMetrics.rowWidth(for: count, columnWidth: narrowColumn),
                availableWidth
            )
            // Thinking and the restored Agent control are first. Both remain
            // fully visible at the scroll origin even in an extreme split.
            XCTAssertLessThanOrEqual(
                LLMiniModeControlMetrics.rowWidth(for: 2, columnWidth: narrowColumn),
                availableWidth
            )
        }
        XCTAssertEqual(
            LLMiniModeControlMetrics.rowWidth(
                for: count, columnWidth: LLMiniModeControlMetrics.minimumWidth
            ),
            376
        )
    }

    func testReadableTextContrastsWithStandardSurfacesInBothAppearances() throws {
        let surfaces = [
            LLMiniUI.surfaceSunken, LLMiniUI.surfaceSidebar,
            LLMiniUI.surfaceBase, LLMiniUI.surfaceRaised,
            LLMiniUI.surfaceDock, LLMiniUI.userBubble,
            LLMiniUI.segmentSelected,
        ]
        let textColors = [
            LLMiniUI.textPrimary, LLMiniUI.textSecondary, LLMiniUI.textTertiary,
            LLMiniUI.accent, LLMiniUI.agent, LLMiniUI.success,
            LLMiniUI.warning, LLMiniUI.critical,
            LLMiniUI.diffAdded, LLMiniUI.diffRemoved,
        ]
        for appearance in [NSAppearance.Name.aqua, .darkAqua] {
            for (textIndex, textColor) in textColors.enumerated() {
                for (surfaceIndex, surface) in surfaces.enumerated() {
                    XCTAssertGreaterThanOrEqual(
                        try contrast(textColor, surface, appearance: appearance),
                        4.5,
                        "Text \(textIndex), surface \(surfaceIndex), \(appearance.rawValue)"
                    )
                }
            }
        }
    }

    func testSmallActionLabelsContrastWithTheirFillInBothAppearances() throws {
        for appearance in [NSAppearance.Name.aqua, .darkAqua] {
            XCTAssertGreaterThanOrEqual(
                try contrast(LLMiniUI.onAccent, LLMiniUI.accent, appearance: appearance),
                4.5
            )
            XCTAssertGreaterThanOrEqual(
                try contrast(LLMiniUI.onCritical, LLMiniUI.critical, appearance: appearance),
                4.5
            )
        }
    }

    func testSemanticOutlinesAndFocusAccentRemainVisible() throws {
        for appearance in [NSAppearance.Name.aqua, .darkAqua] {
            for surface in [LLMiniUI.surfaceBase, LLMiniUI.surfaceRaised, LLMiniUI.field, LLMiniUI.track] {
                XCTAssertGreaterThanOrEqual(
                    try contrast(LLMiniUI.outline, surface, appearance: appearance), 3.0
                )
                XCTAssertGreaterThanOrEqual(
                    try contrast(LLMiniUI.accent, surface, appearance: appearance), 3.0
                )
            }
        }
    }

    private final class ActivityTestWindow: NSWindow {
        var reportedOcclusion: NSWindow.OcclusionState = [.visible]
        var reportedMiniaturized = false
        override var occlusionState: NSWindow.OcclusionState { reportedOcclusion }
        override var isMiniaturized: Bool { reportedMiniaturized }
    }

    /// The eye and the lightbulb folded into it are one Core Animation
    /// view. Its motions and its one timer, the idle blink, stop exactly where
    /// the old eye's and bulb's redraw timers stopped.
    func testActivityTimersPauseForOccludedAndMiniaturizedWindows() {
        let window = ActivityTestWindow(contentRect: NSRect(x: 0, y: 0, width: 60, height: 60),
            styleMask: .borderless, backing: .buffered, defer: false)
        let host = NSView(frame: window.contentLayoutRect)
        window.contentView = host
        let colors = EyeColors.standard(increasedContrast: false)
        let reading = EyeMarkView(side: 28), thinking = EyeMarkView(side: 22), idle = EyeMarkView(side: 18)
        for eye in [reading, thinking, idle] { host.addSubview(eye) }
        defer { for eye in [reading, thinking, idle] { eye.removeFromSuperview() } }
        reading.update(behaviour: .reading, motion: .lively, colors: colors, side: 28)
        thinking.update(behaviour: .thinking, motion: .lively, colors: colors, side: 22)
        idle.setApplicationActiveForTesting(true)
        func isAnimating(_ eye: EyeMarkView) -> Bool { !eye.animationsForTesting.isEmpty || eye.hasBlinkTimerForTesting }
        XCTAssertEqual(reading.animationsForTesting, ["pupil.read"])
        XCTAssertEqual(thinking.animationsForTesting, ["pupil.think", "halo.light"])
        XCTAssertTrue(idle.hasBlinkTimerForTesting)
        XCTAssertFalse(reading.hasBlinkTimerForTesting, "A working eye moves on the render server; it has no timer")
        XCTAssertFalse(thinking.hasBlinkTimerForTesting)
        window.reportedOcclusion = []
        NotificationCenter.default.post(name: NSWindow.didChangeOcclusionStateNotification, object: window)
        for eye in [reading, thinking, idle] { XCTAssertFalse(isAnimating(eye)) }
        window.reportedOcclusion = [.visible]
        NotificationCenter.default.post(name: NSWindow.didChangeOcclusionStateNotification, object: window)
        for eye in [reading, thinking, idle] { XCTAssertTrue(isAnimating(eye)) }
        window.reportedMiniaturized = true
        NotificationCenter.default.post(name: NSWindow.didMiniaturizeNotification, object: window)
        for eye in [reading, thinking, idle] { XCTAssertFalse(isAnimating(eye)) }
        window.reportedMiniaturized = false
        NotificationCenter.default.post(name: NSWindow.didDeminiaturizeNotification, object: window)
        for eye in [reading, thinking, idle] { XCTAssertTrue(isAnimating(eye)) }
        // In the background the idle eye's timer stops; nothing wakes the app.
        idle.setApplicationActiveForTesting(false)
        XCTAssertFalse(isAnimating(idle))
    }

    func testLiveEyeRespondsToReduceMotionChangesWithoutRemounting() {
        let window = ActivityTestWindow(
            contentRect: NSRect(x: 0, y: 0, width: 40, height: 40),
            styleMask: .borderless,
            backing: .buffered,
            defer: false
        )
        let host = NSView(frame: window.contentLayoutRect)
        window.contentView = host
        let colors = EyeColors.standard(increasedContrast: false)
        let eye = EyeMarkView(side: 28)
        host.addSubview(eye)
        defer { eye.removeFromSuperview() }
        // Reduce Motion turns the chosen Lively into Calm; the same view follows.
        func set(reduceMotion: Bool) {
            eye.update(behaviour: .reading, motion: EyeAnimation.lively.effective(reduceMotion: reduceMotion),
                colors: colors, side: 28)
        }

        set(reduceMotion: true)
        XCTAssertTrue(eye.animationsForTesting.isEmpty)
        set(reduceMotion: false)
        XCTAssertEqual(eye.animationsForTesting, ["pupil.read"])
        set(reduceMotion: true)
        XCTAssertTrue(eye.animationsForTesting.isEmpty)
        set(reduceMotion: false)
        XCTAssertEqual(eye.animationsForTesting, ["pupil.read"])
        eye.removeFromSuperview()
        XCTAssertTrue(eye.animationsForTesting.isEmpty)
        XCTAssertFalse(eye.hasBlinkTimerForTesting)
    }

    func testSamplingSliderSupportsKeyboardFocusAndArrowSteps() throws {
        var value = 0.5
        let root = LLMiniSlider(
            value: Binding(get: { value }, set: { value = $0 }),
            range: 0...1,
            step: 0.1
        )
        .accessibilityLabel("Temperature")
        let host = NSHostingView(rootView: root)
        let window = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: 260, height: 40),
            styleMask: .borderless,
            backing: .buffered,
            defer: false
        )
        window.contentView = host
        host.layoutSubtreeIfNeeded()

        guard let slider = firstSlider(in: host) else {
            // macOS 27 SwiftUI draws Slider itself (NSHostingView + _FocusRingView
            // only), so there is no in-process control to drive here.
            if #available(macOS 27, *) {
                throw XCTSkip("SwiftUI on macOS 27 draws Slider without an embedded NSSlider; verify arrow-key steps with native accessibility")
            }
            return XCTFail("No NSSlider under: " + viewClasses(in: host).joined(separator: ", "))
        }
        // SwiftUI owns the external AX element; its embedded NSSlider returns
        // AXUnknown in-process. Role/name must be verified through native AX,
        // while this test exercises the actual control's keyboard behavior.
        XCTAssertTrue(slider.acceptsFirstResponder)
        XCTAssertTrue(window.makeFirstResponder(slider))

        let rightArrow = try XCTUnwrap(NSEvent.keyEvent(
            with: .keyDown,
            location: .zero,
            modifierFlags: [],
            timestamp: 0,
            windowNumber: window.windowNumber,
            context: nil,
            characters: "\u{F703}",
            charactersIgnoringModifiers: "\u{F703}",
            isARepeat: false,
            keyCode: 124
        ))
        slider.keyDown(with: rightArrow)
        XCTAssertEqual(value, 0.6, accuracy: 0.0001)
    }

    private func firstSlider(in view: NSView) -> NSSlider? {
        if let slider = view as? NSSlider { return slider }
        return view.subviews.lazy.compactMap { self.firstSlider(in: $0) }.first
    }

    private func viewClasses(in view: NSView) -> [String] {
        [String(describing: type(of: view))] + view.subviews.flatMap { viewClasses(in: $0) }
    }

    private func contrast(
        _ foreground: Color,
        _ background: Color,
        appearance: NSAppearance.Name
    ) throws -> Double {
        let first = try luminance(foreground, appearance: appearance)
        let second = try luminance(background, appearance: appearance)
        return (max(first, second) + 0.05) / (min(first, second) + 0.05)
    }

    private func luminance(_ color: Color, appearance name: NSAppearance.Name) throws -> Double {
        let appearance = try XCTUnwrap(NSAppearance(named: name))
        var components: [Double]?
        appearance.performAsCurrentDrawingAppearance {
            if let resolved = NSColor(color).usingColorSpace(.sRGB) {
                components = [resolved.redComponent, resolved.greenComponent, resolved.blueComponent]
                    .map { Double($0) }
            }
        }
        let linear = try XCTUnwrap(components).map { component in
            component <= 0.04045
                ? component / 12.92
                : pow((component + 0.055) / 1.055, 2.4)
        }
        return linear[0] * 0.2126 + linear[1] * 0.7152 + linear[2] * 0.0722
    }
}

extension DesignAccessibilityTests {
    func testExplicitPrecisePassKeepsZeroTopKAndPresenceInsteadOfPackageDefaults() {
        let thread = ChatThread()
        thread.samplingStyleChoiceStorage = "precise"
        thread.temperature = 0.6; thread.topP = 0.95
        let parameters = GenerationPolicy.followingModelSampling(
            GenerationPolicy.parameters(for: ChatGenerationSettings(thread: thread)),
            recommendation: .init(temperature: 0.85, topP: 0.95, topK: 20, presencePenalty: 1.1))
        let sampling = AgentPassSampling(parameters)
        XCTAssertEqual(sampling.temperature, 0.6)
        XCTAssertEqual(sampling.topP, 0.95)
        XCTAssertEqual(sampling.topK, 0)
        XCTAssertEqual(sampling.presence, 0)
        XCTAssertTrue(sampling.traceSummary.contains("top_k=0 min_p=0 repetition=1 presence=0"))
    }
}
