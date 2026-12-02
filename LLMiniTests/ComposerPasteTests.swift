import AppKit
import SwiftUI
import XCTest
@testable import LLMini

/// A long task prompt pasted into the empty composer of a new chat is on
/// screen in the frame that follows the paste.
@MainActor
final class ComposerPasteVisibilityTests: XCTestCase {
    /// Line lengths for a long multiline paste with blank lines and wrapping.
    static let lineLengths = [
        161, 0, 193, 0, 211, 0, 119, 0, 16, 0, 98, 94, 119, 124, 74, 126, 157, 74, 87, 79, 190, 0, 43, 0, 53, 46, 81,
        66, 144, 99, 73, 92, 98, 87, 75, 65, 58, 0, 21, 0, 21, 0, 187, 151, 156, 187, 245, 248, 281, 0, 23, 0, 33, 0,
        20, 16, 36, 37, 17, 18, 45, 0, 9, 0, 66, 30, 92, 80, 59, 79, 55, 48, 52, 96, 49, 0, 17, 0, 81, 0, 161, 0, 21,
        0, 31, 39, 21, 18, 37, 0, 20, 0, 94, 0, 139, 0, 9, 0, 26, 20, 41, 18, 0, 119, 0, 134, 0, 15, 0, 43, 0, 33, 26,
        38, 23, 39, 14, 22, 32, 44, 42, 22, 51, 0, 85, 0, 70, 0, 172, 0, 21, 0, 32, 0, 53, 48, 48, 45, 30, 0, 158, 0,
        22, 0, 26, 0, 47, 39, 24, 37, 90, 0, 39, 0, 15, 23, 25, 23, 18, 28, 0, 138,
    ]

    /// Generate synthetic text with those line lengths.
    static func prompt() -> String {
        let words = ["build", "the", "calculator", "with", "a", "graphical", "interface", "write", "tests", "for",
                     "every", "operation", "keep", "all", "files", "inside", "this", "directory", "and", "report"]
        var next = 0
        return lineLengths.map { length -> String in
            var line = ""
            while line.count < length {
                line += (line.isEmpty ? "" : " ") + words[next % words.count]
                next += 1
            }
            line = String(line.prefix(length))
            // A cut after a space would leave trailing whitespace the original does not have.
            return line.hasSuffix(" ") ? String(line.dropLast()) + "." : line
        }.joined(separator: "\n")
    }

    private struct Reading: CustomStringConvertible {
        var moment: String
        /// The share of the editor's pixels that are not its background.
        var ink: Double
        /// Characters whose layout exists and lies in the visible part of the editor.
        var visibleCharacters: Int
        var usesTextKit2: Bool
        var documentHeight: CGFloat
        var usageHeight: CGFloat
        var visible: CGRect
        var viewport: CGSize

        var description: String {
            String(format: "%@: ink %.2f%%, %d laid-out characters in view, TextKit %d, document %.0f pt, used %.0f pt, "
                + "visible y %.0f…%.0f, editor %.0f × %.0f", moment, ink * 100, visibleCharacters, usesTextKit2 ? 2 : 1,
                documentHeight, usageHeight, visible.minY, visible.maxY, viewport.width, viewport.height)
        }
    }

    /// The share of pixels of `view` that differ from its most common colour.
    private func ink(_ host: DesignHost, _ view: NSView) throws -> Double {
        let rect = host.view.convert(view.bounds, from: view).integral
        guard rect.width >= 1, rect.height >= 1 else { return 0 }
        let bitmap = try XCTUnwrap(host.view.bitmapImageRepForCachingDisplay(in: rect))
        host.view.cacheDisplay(in: rect, to: bitmap)
        let data = try XCTUnwrap(bitmap.bitmapData)
        let samples = bitmap.samplesPerPixel, rowBytes = bitmap.bytesPerRow
        guard samples >= 3 else { return 0 }
        var counts: [UInt32: Int] = [:]
        var pixels: [UInt32] = []
        pixels.reserveCapacity(bitmap.pixelsWide * bitmap.pixelsHigh)
        for y in 0..<bitmap.pixelsHigh {
            for x in 0..<bitmap.pixelsWide {
                let offset = y * rowBytes + x * samples
                let value = UInt32(data[offset]) << 16 | UInt32(data[offset + 1]) << 8 | UInt32(data[offset + 2])
                pixels.append(value)
                counts[value, default: 0] += 1
            }
        }
        guard let background = counts.max(by: { $0.value < $1.value })?.key, !pixels.isEmpty else { return 0 }
        func channels(_ value: UInt32) -> [Int] { [Int(value >> 16 & 0xff), Int(value >> 8 & 0xff), Int(value & 0xff)] }
        let base = channels(background)
        let inked = pixels.filter { value in zip(channels(value), base).contains { abs($0 - $1) > 40 } }.count
        return Double(inked) / Double(pixels.count)
    }

    /// Characters that have a layout and lie in the visible part of the
    /// editor, read without asking the text system for any new layout.
    private func visibleCharacters(_ editor: NSTextView) -> Int {
        let origin = editor.textContainerOrigin
        let visible = editor.visibleRect
        if let manager = editor.textLayoutManager {
            var characters = 0
            manager.enumerateTextLayoutFragments(from: manager.documentRange.location, options: []) { fragment in
                let frame = fragment.layoutFragmentFrame.offsetBy(dx: origin.x, dy: origin.y)
                if fragment.state == .layoutAvailable, frame.intersects(visible) {
                    characters += manager.offset(from: fragment.rangeInElement.location, to: fragment.rangeInElement.endLocation)
                }
                return true
            }
            return characters
        }
        guard let layout = editor.layoutManager, let container = editor.textContainer else { return 0 }
        return layout.glyphRange(forBoundingRectWithoutAdditionalLayout: visible.offsetBy(dx: -origin.x, dy: -origin.y),
                                 in: container).length
    }

    private func read(_ moment: String, _ host: DesignHost, _ editor: NSTextView) throws -> Reading {
        let scroll = try XCTUnwrap(editor.enclosingScrollView)
        let usage = editor.textLayoutManager?.usageBoundsForTextContainer.height ?? -1
        return Reading(moment: moment, ink: try ink(host, scroll), visibleCharacters: visibleCharacters(editor),
            usesTextKit2: editor.textLayoutManager != nil, documentHeight: editor.frame.height, usageHeight: usage,
            visible: editor.visibleRect, viewport: scroll.contentSize)
    }

    private func milliseconds(_ work: () throws -> Void) rethrows -> Double {
        let start = DispatchTime.now().uptimeNanoseconds
        try work()
        return Double(DispatchTime.now().uptimeNanoseconds - start) / 1_000_000
    }

    private func composer(_ draft: ComposerDraft) -> PromptField {
        var field = PromptField(isGenerating: false, isModelLoaded: false, isInputEnabled: true, disabledPlaceholder: "",
            supportsImages: true, supportsVideo: false, attachmentsEnabled: true,
            maximumPromptBytes: ChatContentPolicy.maxUserPromptBytes, queuedTurns: [],
            onSend: { _, _, _, _ in true }, onQueue: { _, _, _, _, _, _ in true },
            onRemoveQueuedTurn: { _ in }, onStop: {}, draft: draft)
        field.selectedModelAvailable = true
        field.contextMeter = .init(usedTokens: 0, contextLimit: 131_072)
        field.leadingItems = [.init("mode", ComposerTextControlLabel(title: String(localized: "Agent")))]
        return field
    }

    /// The composer as a new chat shows it: under the greeting, in the middle
    /// of the window, 760 pt wide. It grows from one line to its tallest when
    /// the prompt arrives, which moves it up the window.
    private func newChat(_ draft: ComposerDraft, width: CGFloat) -> some View {
        VStack(spacing: 28) {
            Spacer(minLength: 0)
            Text(verbatim: "What are we working on?").font(LLMiniType.display)
            composer(draft)
                .environment(RuntimeCoordinator())
                .environment(ModelLibrary(rootPaths: [], persistRootPaths: false))
                .frame(width: width)
            Spacer(minLength: 0)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    private func pasteboard(_ text: String) -> NSPasteboard {
        let pasteboard = NSPasteboard.withUniqueName()
        pasteboard.clearContents()
        pasteboard.setString(text, forType: .string)
        addTeardownBlock { pasteboard.releaseGlobally() }
        return pasteboard
    }

    /// The editor's text system, as it was built. Every other text view of
    /// the app uses TextKit 1; so does the composer's own height measurement.
    func testTheComposerLaysOutAndMeasuresWithTheSameTextSystem() {
        let editor = PromptEditorScrollView().editor
        XCTAssertNil(editor.textLayoutManager, "The editor draws with TextKit 1, which is what measures its height")
        XCTAssertNotNil(editor.layoutManager)
        XCTAssertFalse(editor.isRichText)
        XCTAssertEqual(editor.font?.pointSize, PromptEditorMetrics.fontSize)
        XCTAssertEqual(editor.textContainer?.lineFragmentPadding, 0)
        XCTAssertEqual(editor.textContainerInset.height, PromptEditorMetrics.verticalInset)
    }

    private struct Measurement {
        var name: String
        var lookup: Double, paste: Double, frame: Double
        var first: Reading
        var later: [Reading]
        var editorHeight: CGFloat
        var draftMatches: Bool
        var caretAtEnd: Bool

        var lines: [String] {
            [String(format: "%@: pasteboard check %.2f ms, paste %.2f ms, next frame %.2f ms", name, lookup, paste, frame),
             "  " + first.description] + later.map { "  " + $0.description }
        }
    }

    /// Pastes `text` into the empty composer of a new chat and reads what the
    /// editor shows in the frame after the paste, and a little later with
    /// nothing else happening.
    private func pasteIntoANewChat(_ text: String, width: CGFloat, focused: Bool, picture: URL?,
                                   waits: [TimeInterval] = [0.25, 0.75]) throws -> Measurement {
        let draft = ComposerDraft()
        let host = DesignHost(newChat(draft, width: width), width: 1_100, height: 900)
        defer { host.close() }
        host.turn()
        let editor = try XCTUnwrap(host.views.compactMap { $0 as? PromptEditorTextView }.first)
        let scroll = try XCTUnwrap(editor.enclosingScrollView)
        XCTAssertEqual(scroll.frame.height, PromptEditorMetrics.minimumHeight, accuracy: 1, "An empty composer is one line tall")
        if focused {
            host.window.makeFirstResponder(editor)
            host.turn()
        }
        let source = pasteboard(text)
        editor.attachmentPasteboard = source
        let lookup = milliseconds { XCTAssertNil(IncomingAttachments.content(of: source, includingPromises: false)) }
        let paste = milliseconds { editor.paste(nil) }
        let draftMatches = draft.text == text
        let caretAtEnd = editor.selectedRange() == NSRange(location: (text as NSString).length, length: 0)
        // The frame after the paste: SwiftUI takes the new draft, the composer grows, the window draws.
        let frame = milliseconds {
            RunLoop.current.run(until: Date(timeIntervalSinceNow: 0.001))
            host.layout()
        }
        let first = try read("first frame", host, editor)
        if let picture, let composer = host.frame("composer") {
            try host.png(of: composer.insetBy(dx: -12, dy: -12)).write(to: picture)
        }
        let editorHeight = scroll.frame.height
        // What the user saw: nothing else happens, and the text is there or is not.
        var later: [Reading] = []
        var elapsed = 0.0
        for wait in waits {
            RunLoop.current.run(until: Date(timeIntervalSinceNow: wait))
            host.layout()
            elapsed += wait
            later.append(try read(String(format: "%.2f s after the paste", elapsed), host, editor))
        }
        return Measurement(name: "\(Int(width)) pt, \(focused ? "focused" : "not focused")", lookup: lookup, paste: paste,
            frame: frame, first: first, later: later, editorHeight: editorHeight, draftMatches: draftMatches, caretAtEnd: caretAtEnd)
    }

    /// The wide composer, the composer beside an open right pane, and the narrowest composer.
    private static let scenarios: [(width: CGFloat, focused: Bool)] = [(760, true), (760, false), (473, true), (308, true)]

    /// What "on screen in the frame after the paste" means, for one measurement.
    private func assertVisibleAtOnce(_ measured: Measurement, width: CGFloat) {
        let name = measured.name, first = measured.first
        XCTAssertTrue(measured.draftMatches, "\(name): the paste reached the draft at once")
        XCTAssertTrue(measured.caretAtEnd, "\(name): the caret is after the pasted text")
        // A composer narrower than 470 pt keeps a shorter editor.
        let tallest = width < 470 ? PromptEditorMetrics.maximumHeight - 40 : PromptEditorMetrics.maximumHeight
        XCTAssertEqual(measured.editorHeight, tallest, accuracy: 1, "\(name): the composer is at its tallest")
        XCTAssertGreaterThan(first.ink, 0.015, "\(name): the pasted text is drawn in the first frame. \(first)")
        XCTAssertGreaterThan(first.visibleCharacters, 100, "\(name): the visible lines are laid out in the first frame. \(first)")
        XCTAssertLessThanOrEqual(first.visible.maxY, first.documentHeight + 1,
            "\(name): the editor does not show past the end of the text. \(first)")
        // The last line of the prompt is in view: the caret is after it.
        XCTAssertGreaterThanOrEqual(first.visible.maxY, first.documentHeight - 1, "\(name): the end of the prompt is in view. \(first)")
        XCTAssertLessThan(measured.paste + measured.frame, 250, "\(name): the paste and its frame take a fraction of a second")
        for reading in measured.later {
            XCTAssertEqual(reading.ink, first.ink, accuracy: 0.02, "\(name): nothing arrives late. \(reading)")
        }
    }

    func testAPastedTaskPromptIsOnScreenInTheFrameAfterThePaste() throws {
        let prompt = Self.prompt()
        XCTAssertEqual(prompt.count, 8_466)
        XCTAssertEqual(prompt.components(separatedBy: "\n").count, 162)
        let output = try DesignHost.output("paste")
        var report = ["The composer's editor as the app builds it (TextKit 1):"]
        for scenario in Self.scenarios {
            let measured = try pasteIntoANewChat(prompt, width: scenario.width, focused: scenario.focused,
                picture: output.appendingPathComponent("first-frame-\(Int(scenario.width))-\(scenario.focused ? "focused" : "unfocused").png"))
            report += measured.lines
            XCTAssertFalse(measured.first.usesTextKit2, measured.name)
            assertVisibleAtOnce(measured, width: scenario.width)
        }

        // The editor as it was built before: the same paste, measured the same
        // way, fails the same assertions. That is the defect.
        PromptEditorScrollView.buildsTextKit2EditorForTesting = true
        defer { PromptEditorScrollView.buildsTextKit2EditorForTesting = false }
        report.append("The editor as it was built before (TextKit 2), for comparison:")
        for scenario in Self.scenarios {
            let measured = try pasteIntoANewChat(prompt, width: scenario.width, focused: scenario.focused,
                picture: output.appendingPathComponent("before-first-frame-\(Int(scenario.width))-\(scenario.focused ? "focused" : "unfocused").png"))
            XCTAssertTrue(measured.first.usesTextKit2, measured.name)
            report += measured.lines
            let options = XCTExpectedFailure.Options()
            // If a later macOS draws the pasted text at once, this comparison has nothing left to show.
            options.isStrict = false
            XCTExpectFailure("The TextKit 2 editor shows no text after the paste", options: options) {
                assertVisibleAtOnce(measured, width: scenario.width)
            }
        }
        try report.joined(separator: "\n").write(to: output.appendingPathComponent("report.txt"), atomically: true, encoding: .utf8)
        print("PASTE REPORT\n" + report.joined(separator: "\n"))
    }

    /// The largest prompt the composer accepts still appears at once.
    func testThePasteOfTheLargestPromptStaysQuick() throws {
        let line = "A line of a very long pasted document, about eighty characters wide in all.\n"
        let text = String(repeating: line, count: (ChatContentPolicy.maxUserPromptBytes - 1_024) / line.utf8.count)
        let measured = try pasteIntoANewChat(text, width: 760, focused: true, picture: nil)
        XCTAssertTrue(measured.draftMatches)
        XCTAssertGreaterThan(measured.first.ink, 0.015, "\(measured.first)")
        XCTAssertLessThan(measured.paste + measured.frame, 2_000, "\(measured.lines)")
        print("LARGEST PASTE\n" + measured.lines.joined(separator: "\n"))
    }
}
