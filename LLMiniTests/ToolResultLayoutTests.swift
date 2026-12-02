import AppKit
import Vision
import Foundation
import SwiftUI
import XCTest

@testable import LLMini

/// Vision's accurate text recognizer compiles its model for the local Neural
/// Engine/GPU; virtualized CI hosts fail with an e5rt compiler error. Tests
/// that assert painted pixels skip only when recognition cannot run at all.
enum PaintedTextRecognition {
    static let isAvailable: Bool = {
        let image = NSImage(size: NSSize(width: 160, height: 48), flipped: false) { rect in
            NSColor.white.setFill(); rect.fill()
            ("Probe" as NSString).draw(at: NSPoint(x: 12, y: 10), withAttributes: [
                .font: NSFont.systemFont(ofSize: 24), .foregroundColor: NSColor.black])
            return true
        }
        guard let cg = image.cgImage(forProposedRect: nil, context: nil, hints: nil) else { return false }
        let request = VNRecognizeTextRequest(); request.recognitionLevel = .accurate
        request.recognitionLanguages = ["en-US"]; request.usesLanguageCorrection = false
        do { try VNImageRequestHandler(cgImage: cg).perform([request]) } catch { return false }
        return true
    }()

    static func require() throws {
        try XCTSkipUnless(isAvailable, "Vision text recognition cannot run on this host (no Neural Engine/GPU model compiler)")
    }
}

/// Model-free coverage of the production tool-result viewport. These tests
/// instantiate real NSHostingViews but never order a window onscreen, open a
/// store, read a fixture file, execute a tool, or touch the clipboard.
///
/// A synchronous SwiftUI layout regression can starve main-actor timeouts.
/// Run this suite serially with the runner's external process deadline. This
/// is not a claim that an XCTest expectation alone can recover a layout hang.
final class ToolResultLayoutTests: XCTestCase {
    @MainActor
    func testTranscriptDetailMeasuresSoftWrappedLinesAtTheProposedWidth() {
        let text = String(repeating: "Selectable reasoning keeps every word. ", count: 10)
        XCTAssertFalse(text.contains("\n"))
        let preview = ToolResultRenderPolicy.preview(text)
        let narrowHeight = nativeDetailHeight(preview: preview, width: 280)
        let wideHeight = nativeDetailHeight(preview: preview, width: 960)
        XCTAssertGreaterThan(narrowHeight, wideHeight,
                             "A single paragraph must grow when its visible lines wrap")
        XCTAssertLessThan(wideHeight, LLMiniUI.detailMaximumHeight)
        for width in [CGFloat(280), 960] {
            assertHostedViewport(ToolResultDetailViewport(preview: preview), width: width, proposedHeight: 1)
        }
        let longPreview = ToolResultRenderPolicy.preview(String(repeating: text, count: 10))
        XCTAssertEqual(nativeDetailHeight(preview: longPreview, width: 280), LLMiniUI.detailMaximumHeight)
        assertHostedViewport(ToolResultDetailViewport(preview: longPreview), width: 280, proposedHeight: 640)
        XCTAssertEqual(preview.text, text)
    }

    @MainActor
    func testTranscriptDetailPreservesExactTextSelectionAndScrollWhileAppending() throws {
        let text = "  café 🧰 e\u{301}\r\n" + String(repeating: "Selectable tool output with wrapping.\n", count: 60)
        let view = TranscriptDetailScrollView()
        view.setFrameSize(NSSize(width: 320, height: 90))
        view.apply(text: text, monospaced: true)
        view.layoutSubtreeIfNeeded()
        let editor = try XCTUnwrap(view.documentView as? NSTextView)
        XCTAssertNil(editor.textLayoutManager,
                     "Native rendering must use the same TextKit engine as bounded height measurement")
        XCTAssertEqual(Data(editor.string.utf8), Data(text.utf8))
        XCTAssertTrue(editor.isSelectable)
        XCTAssertFalse(editor.isEditable)
        XCTAssertFalse(editor.isRichText)
        XCTAssertFalse(editor.importsGraphics)
        XCTAssertFalse(editor.allowsUndo)
        XCTAssertTrue(view.hasVerticalScroller)
        XCTAssertFalse(view.hasHorizontalScroller)
        XCTAssertEqual(view.scrollerStyle, .overlay)
        XCTAssertGreaterThan(editor.frame.height, view.contentSize.height)

        let selection = (text as NSString).range(of: "🧰 e\u{301}")
        XCTAssertNotEqual(selection.location, NSNotFound)
        editor.setSelectedRange(selection)
        view.contentView.scroll(to: NSPoint(x: 0, y: 80))
        view.reflectScrolledClipView(view.contentView)
        let origin = view.contentView.bounds.origin
        XCTAssertEqual(origin.y, 80, accuracy: 1)

        let appended = text + "Final result\n"
        view.apply(text: appended, monospaced: true)
        view.layoutSubtreeIfNeeded()
        XCTAssertEqual(Data(editor.string.utf8), Data(appended.utf8))
        XCTAssertEqual(editor.selectedRange(), selection)
        XCTAssertEqual(view.contentView.bounds.origin.y, origin.y, accuracy: 1)
        view.apply(text: appended, monospaced: true)
        view.layoutSubtreeIfNeeded()
        XCTAssertEqual(editor.selectedRange(), selection)
        XCTAssertEqual(view.contentView.bounds.origin.y, origin.y, accuracy: 1)

        view.apply(text: "Short", monospaced: true)
        view.layoutSubtreeIfNeeded()
        XCTAssertEqual(editor.string, "Short")
        XCTAssertEqual(editor.selectedRange(), NSRange(location: 5, length: 0))
        XCTAssertEqual(view.contentView.bounds.origin.y, 0, accuracy: 1)
    }

    func testSyntheticCodingReadResultMatchesNativeGutterAndRemainsExact() {
        let rendered = "[Packages/CodingFixture/Sources/CodingFixture/Greeting.swift · lines 1-5]\n"
            + AgentToolbox.numberedPage(Self.originalGreeting, startingAt: 1)
            + "\n[End of file]"
        XCTAssertEqual(rendered, Self.greetingReadResult)
        let preview = ToolResultRenderPolicy.preview(rendered)
        XCTAssertEqual(preview.text, Self.greetingReadResult)
        XCTAssertEqual(preview.fullByteCount, rendered.utf8.count)
        XCTAssertEqual(preview.omittedByteCount, 0)
        XCTAssertFalse(preview.isTruncated)
    }

    @MainActor
    func testViewportStoresExactUTF8PreviewAndDiffWithoutNormalizingText() {
        let text = "  1 | let café = \"🧰\"\r\n\t2 | \"e\u{301}\"  \n\n"
        let diff = "--- a/Probe.swift\n+++ b/Probe.swift\n@@ -1 +1 @@\n-old  \n+new\t\n"
        let originalBytes = Data(text.utf8)
        let diffBytes = Data(diff.utf8)
        let preview = ToolResultRenderPolicy.preview(text)
        let view = ToolResultDetailViewport(preview: preview, diff: diff)

        XCTAssertEqual(Data(view.preview.text.utf8), originalBytes)
        XCTAssertEqual(view.preview.fullByteCount, originalBytes.count)
        XCTAssertEqual(view.preview.omittedByteCount, 0)
        XCTAssertEqual(view.diff.map { Data($0.utf8) }, diffBytes)
        for width in [CGFloat(280), 960] {
            assertHostedViewport(view, width: width, proposedHeight: 640)
        }
        XCTAssertEqual(Data(view.preview.text.utf8), originalBytes)
        XCTAssertEqual(view.diff.map { Data($0.utf8) }, diffBytes)
        XCTAssertEqual(Data(text.utf8), originalBytes)
    }

    @MainActor
    func testSmallAndExactReadViewportsHaveFiniteCompactAndWideSizes() {
        let values = ["", "OK", Self.greetingReadResult, Self.testReadResult]
        for value in values {
            let preview = ToolResultRenderPolicy.preview(value)
            let view = ToolResultDetailViewport(preview: preview)
            for width in [CGFloat(280), 420, 720, 960] {
                for proposedHeight in [CGFloat(1), 640] {
                    assertHostedViewport(
                        view,
                        width: width,
                        proposedHeight: proposedHeight
                    )
                }
            }
            XCTAssertEqual(view.preview.text, value)
            XCTAssertFalse(view.preview.isTruncated)
        }
    }

    @MainActor
    func testLongLineAndMultilineViewportsStayBoundedWithoutTruncatingSource() {
        let values = [
            String(repeating: "x", count: ToolResultRenderPolicy.maximumPreviewBytes),
            "HEAD\n" + String(repeating: "  17 | 🧰 payload value\n", count: 1_000) + "TAIL\n",
        ]
        for value in values {
            let originalBytes = Data(value.utf8)
            let preview = ToolResultRenderPolicy.preview(value)
            let view = ToolResultDetailViewport(preview: preview)
            XCTAssertEqual(preview.fullByteCount, originalBytes.count)
            XCTAssertLessThanOrEqual(
                preview.text.utf8.count,
                ToolResultRenderPolicy.maximumPreviewBytes + 200
            )
            if originalBytes.count > ToolResultRenderPolicy.maximumPreviewBytes {
                XCTAssertTrue(preview.isTruncated)
                XCTAssertGreaterThan(preview.omittedByteCount, 0)
                XCTAssertTrue(preview.text.hasPrefix("HEAD\n"))
                XCTAssertTrue(preview.text.hasSuffix("TAIL\n"))
            } else {
                XCTAssertFalse(preview.isTruncated)
                XCTAssertEqual(Data(preview.text.utf8), originalBytes)
            }
            for width in [CGFloat(280), 960] {
                for proposedHeight in [CGFloat(1), 90, 640] {
                    assertHostedViewport(
                        view,
                        width: width,
                        proposedHeight: proposedHeight
                    )
                }
            }
            XCTAssertEqual(view.preview, preview)
            XCTAssertEqual(Data(value.utf8), originalBytes)
        }
    }

    @MainActor
    func testOptionalLongDiffSharesTheSameFiniteViewport() {
        let diff = "--- a/Probe.swift\n+++ b/Probe.swift\n@@ -1,40 +1,40 @@\n"
            + (0..<40).map { index in
                "+let value\(index) = \"" + String(repeating: "v", count: 128) + "\""
            }.joined(separator: "\n")
            + "\n"
        let preview = ToolResultRenderPolicy.preview("OK: the approved edit was applied.\n")
        let view = ToolResultDetailViewport(preview: preview, diff: diff)
        for width in [CGFloat(280), 420, 720, 960] {
            assertHostedViewport(view, width: width, proposedHeight: 640)
        }
        XCTAssertEqual(view.diff, diff)
        XCTAssertEqual(view.preview, preview)
    }

    @MainActor
    func testTwoProductionViewportsAndSeparateFootersRemainFiniteDuringResize() {
        let first = ToolResultRenderPolicy.preview(Self.greetingReadResult)
        let second = ToolResultRenderPolicy.preview(Self.testReadResult)
        let host = NSHostingView(rootView: ExpandedDetailsFixture(
            first: first, second: second, showsSecond: false
        ).frame(width: 280))
        defer { host.removeFromSuperview() }

        // This changes only explicitly supplied root inputs, never geometry
        // callbacks or measured state. No @State backdoor is added to MessageView.
        for index in 0..<12 {
            let width: CGFloat = index.isMultiple(of: 2) ? 280 : 960
            let showsSecond = index % 3 != 0
            host.rootView = ExpandedDetailsFixture(
                first: first, second: second, showsSecond: showsSecond
            ).frame(width: width)
            host.setFrameSize(NSSize(width: width, height: index.isMultiple(of: 2) ? 90 : 640))
            host.layoutSubtreeIfNeeded()
            let measured = host.fittingSize
            let detailCount: CGFloat = showsSecond ? 2 : 1
            let firstHeight = nativeDetailHeight(preview: first, width: width)
            let secondHeight = nativeDetailHeight(preview: second, width: width)
            let expectedHeight = firstHeight + ExpandedDetailsFixture.footerHeight
                + (showsSecond ? secondHeight + ExpandedDetailsFixture.footerHeight : 0)
                + (detailCount * 2 - 1) * ExpandedDetailsFixture.spacing
            assertFiniteSize(measured, expectedWidth: width, expectedHeight: expectedHeight)
            host.layoutSubtreeIfNeeded()
            assertFiniteSize(host.fittingSize, expectedWidth: width, expectedHeight: expectedHeight)
        }
        XCTAssertEqual(first.text, Self.greetingReadResult)
        XCTAssertEqual(second.text, Self.testReadResult)
    }

    @MainActor
    func testStandardToolRowHeightComesFromContentAcrossZeroAndFiniteProposals() {
        let contentHeight: CGFloat = 37
        let row = StandardToolCardLayout {
            Color.clear.frame(height: contentHeight)
        }
        for width in [CGFloat(0), 280, 960] {
            assertContentDrivenHeight(row, width: width, expectedHeight: contentHeight)
        }
    }

    @MainActor
    func testStandardToolRowWithProductionViewportAndFooterHasContentDrivenHeight() {
        let preview = ToolResultRenderPolicy.preview(Self.greetingReadResult)
        for expanded in [false, true] {
            let row = StandardToolCardLayout {
                ToolRowContentsFixture(preview: preview, expanded: expanded)
            }
            for width in [CGFloat(280), 420, 720, 960] {
                let contentWidth = width
                let expectedHeight = ToolRowContentsFixture.height(
                    expanded: expanded,
                    detailHeight: nativeDetailHeight(preview: preview, width: contentWidth)
                )
                assertContentDrivenHeight(row, width: width, expectedHeight: expectedHeight)
            }
        }
        XCTAssertEqual(preview.text, Self.greetingReadResult)
    }

    @MainActor
    func testGroupedDetailsUseIntrinsicHeightWithoutAnOuterScrollViewport() {
        for expandedCount in [0, 1, 2] {
            let row = StandardToolCardLayout {
                ToolResultSectionViewport {
                    VStack(spacing: 8) {
                        ForEach(0..<2) { index in
                            VStack(spacing: 4) {
                                Text("File \(index)").frame(height: 24)
                                if index < expandedCount { Color.clear.frame(height: 180) }
                            }
                        }
                    }
                }
            }
            for width in [CGFloat(280), 420, 960] {
                assertContentDrivenHeight(row, width: width,
                    expectedHeight: 56 + CGFloat(expandedCount) * 184)
            }
        }
    }

    @MainActor
    func testCouncilRoleViewportHeightDoesNotConsumeItsCopyFooter() {
        for lineCount in [1, 80] {
            let summary = String(repeating: "Synthetic selectable role summary.\n", count: lineCount)
            let row = StandardToolCardLayout {
                VStack(alignment: .leading, spacing: 10) {
                    Text("One model · three roles")
                        .frame(height: 20)
                    ToolResultSectionViewport(maximumHeight: LLMiniUI.detailMaximumHeight) {
                        VStack(alignment: .leading, spacing: 12) {
                            ForEach(["Expert", "Critic", "Chair"], id: \.self) { role in
                                VStack(alignment: .leading, spacing: 4) {
                                    Text(role)
                                    Text(summary)
                                        .textSelection(.enabled)
                                        .fixedSize(horizontal: false, vertical: true)
                                }
                            }
                        }
                    }
                    Text("Copy details")
                        .frame(height: 24)
                }
            }
            for width in [CGFloat(280), 420, 960] {
                assertContentDrivenHeight(
                    row,
                    width: width,
                    expectedHeight: 20 + 10 + LLMiniUI.detailMaximumHeight + 10 + 24
                )
            }
        }
    }

    @MainActor
    func testProductionToolRowsSettleInsideConversationAncestorHierarchy() {
        let first = ToolResultRenderPolicy.preview(Self.greetingReadResult)
        let second = ToolResultRenderPolicy.preview(Self.testReadResult)
        let host = NSHostingView(rootView: ConversationAncestorsFixture(
            first: first, second: second, firstExpanded: false, secondExpanded: false
        ).frame(width: 420, height: 720))
        defer { host.removeFromSuperview() }

        // Exercise the parent proposal chain absent from a standalone preview:
        // GeometryReader -> ZStack -> VStack -> ScrollView -> LazyVStack ->
        // production tool row. Inputs change explicitly, never from geometry.
        for index in 0..<12 {
            let width: CGFloat = index.isMultiple(of: 2) ? 420 : 960
            let height: CGFloat = index.isMultiple(of: 3) ? 540 : 900
            let expansionStage = index % 4
            host.rootView = ConversationAncestorsFixture(
                first: first,
                second: second,
                firstExpanded: expansionStage >= 1,
                secondExpanded: expansionStage >= 2
            ).frame(width: width, height: height)
            host.setFrameSize(NSSize(width: width, height: height))
            host.layoutSubtreeIfNeeded()
            assertFiniteSize(host.fittingSize, expectedWidth: width, expectedHeight: height)
            // The first expansion must also settle through another layout
            // pass; a second input change is not required to expose a hang.
            host.layoutSubtreeIfNeeded()
            assertFiniteSize(host.fittingSize, expectedWidth: width, expectedHeight: height)
        }
        XCTAssertEqual(first.text, Self.greetingReadResult)
        XCTAssertEqual(second.text, Self.testReadResult)
    }

    @MainActor
    private func assertContentDrivenHeight<Content: View>(
        _ content: Content,
        width: CGFloat,
        expectedHeight: CGFloat,
        file: StaticString = #filePath,
        line: UInt = #line
    ) {
        let constrained = content.frame(width: width)
        let controller = NSHostingController(rootView: constrained)
        // Public hosting measurement passes an actual finite/zero height
        // proposal. Checking only isFinite would miss a flexible rail that
        // expands the row to 640 instead of the content's intended height.
        for proposedHeight in [CGFloat(0), 1, 90, 640] {
            let measured = controller.sizeThatFits(in: NSSize(width: width, height: proposedHeight))
            XCTAssertTrue(measured.width.isFinite, file: file, line: line)
            XCTAssertTrue(measured.height.isFinite, file: file, line: line)
            XCTAssertGreaterThanOrEqual(measured.width, 0, file: file, line: line)
            XCTAssertEqual(measured.width, width, accuracy: 1, file: file, line: line)
            XCTAssertEqual(measured.height, expectedHeight, accuracy: 1, file: file, line: line)
        }

        // Intrinsic fitting supplies no explicit root height cap, alongside
        // the finite-proposal cases above. No window, chat controller or model exists.
        let host = NSHostingView(rootView: constrained)
        defer { host.removeFromSuperview() }
        host.setFrameSize(NSSize(width: width, height: 1))
        host.layoutSubtreeIfNeeded()
        let intrinsic = host.fittingSize
        XCTAssertTrue(intrinsic.width.isFinite, file: file, line: line)
        XCTAssertTrue(intrinsic.height.isFinite, file: file, line: line)
        XCTAssertEqual(intrinsic.width, width, accuracy: 1, file: file, line: line)
        XCTAssertEqual(intrinsic.height, expectedHeight, accuracy: 1, file: file, line: line)
    }

    @MainActor
    private func nativeDetailHeight(
        preview: ToolResultPreview,
        diff: String? = nil,
        width: CGFloat
    ) -> CGFloat {
        nativeDetailMeasurement(preview: preview, diff: diff, width: width).height
    }

    @MainActor
    private func nativeDetailMeasurement(
        preview: ToolResultPreview,
        diff: String? = nil,
        width: CGFloat
    ) -> (height: CGFloat, diagnostic: String) {
        let parts = [diff.map { ToolResultRenderPolicy.preview($0).text }, preview.text]
            .compactMap { $0 }
            .filter { !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }
        let text = parts.isEmpty ? String(localized: "No text was returned.") : parts.joined(separator: "\n\n")
        // Compare SwiftUI's bounded measurement with the real native document's
        // complete laid-out height. Newline counts cannot predict soft wraps.
        let scroll = TranscriptDetailScrollView()
        scroll.setFrameSize(NSSize(width: width, height: 36))
        scroll.apply(text: text, monospaced: true)
        scroll.layoutSubtreeIfNeeded()
        let documentHeight = scroll.documentView?.frame.height ?? 0
        XCTAssertGreaterThan(documentHeight, 0)
        let editor = scroll.documentView as? NSTextView
        let container = editor?.textContainer
        let modernTextKit = editor?.textLayoutManager != nil
        let layout = modernTextKit ? nil : editor?.layoutManager
        let usedHeight = container.flatMap { layout?.usedRect(for: $0).maxY } ?? -1
        let extraHeight = layout?.extraLineFragmentRect.maxY ?? -1
        let diagnostic = "width=\(width), clip=\(scroll.contentView.bounds.size), "
            + "container=\(String(describing: container?.containerSize)), "
            + "document=\(documentHeight), used=\(usedHeight), extra=\(extraHeight), "
            + "scroller=\(NSScroller.scrollerWidth(for: .regular, scrollerStyle: .legacy)), "
            + "modernTextKit=\(modernTextKit), bytes=\(text.utf8.count), "
            + "font=\(String(describing: editor?.font)), typing=\(String(describing: editor?.typingAttributes[.font]))"
        return (min(LLMiniUI.detailMaximumHeight, max(36, ceil(documentHeight))), diagnostic)
    }

    @MainActor
    private func assertHostedViewport(
        _ viewport: ToolResultDetailViewport,
        width: CGFloat,
        proposedHeight: CGFloat,
        file: StaticString = #filePath,
        line: UInt = #line
    ) {
        // Only width is constrained by the test. The finite height must come
        // from the production viewport, not an outer test-imposed height cap.
        let host = NSHostingView(rootView: viewport.frame(width: width))
        defer { host.removeFromSuperview() }
        host.setFrameSize(NSSize(width: width, height: proposedHeight))
        host.layoutSubtreeIfNeeded()
        let native = nativeDetailMeasurement(preview: viewport.preview, diff: viewport.diff, width: width)
        let expectedHeight = native.height
        if abs(host.fittingSize.height - expectedHeight) > 1 {
            print("TRANSCRIPT_LAYOUT_DIAGNOSTIC measured=\(host.fittingSize.height), expected=\(expectedHeight), \(native.diagnostic)")
        }
        assertFiniteSize(
            host.fittingSize,
            expectedWidth: width,
            expectedHeight: expectedHeight,
            file: file, line: line
        )
        host.layoutSubtreeIfNeeded()
        assertFiniteSize(
            host.fittingSize,
            expectedWidth: width,
            expectedHeight: expectedHeight,
            file: file, line: line
        )
    }

    private func assertFiniteSize(
        _ size: NSSize,
        expectedWidth: CGFloat,
        expectedHeight: CGFloat,
        file: StaticString = #filePath,
        line: UInt = #line
    ) {
        XCTAssertTrue(size.width.isFinite, file: file, line: line)
        XCTAssertTrue(size.height.isFinite, file: file, line: line)
        XCTAssertGreaterThan(size.width, 0, file: file, line: line)
        XCTAssertGreaterThan(size.height, 0, file: file, line: line)
        XCTAssertEqual(size.width, expectedWidth, accuracy: 1, file: file, line: line)
        XCTAssertEqual(size.height, expectedHeight, accuracy: 1, file: file, line: line)
    }

    private static let originalGreeting = """
        public enum Greeting {
            public static func message(name: String) -> String {
                "Hello, " + name
            }
        }

        """

    private static let greetingReadResult = """
        [Packages/CodingFixture/Sources/CodingFixture/Greeting.swift · lines 1-5]
        1 | public enum Greeting {
        2 |     public static func message(name: String) -> String {
        3 |         "Hello, " + name
        4 |     }
        5 | }
        [End of file]
        """

    private static let testReadResult = """
        [Packages/CodingFixture/Tests/CodingFixtureTests/CodingFixtureTests.swift · lines 1-7]
        1 | import XCTest
        2 | @testable import CodingFixture
        3 | final class CodingFixtureTests: XCTestCase {
        4 |     func testGreeting() {
        5 |         XCTAssertEqual(Greeting.message(name: "  Ada\\n"), "Hello, Ada!")
        6 |     }
        7 | }
        [End of file]
        """
}

/// A synthetic parent stress fixture, not the real MessageView disclosure.
/// Its two viewport children are production components; fixed footer sentinels
/// make accidental clipping/height sharing detectable without clicking Copy.
private struct ExpandedDetailsFixture: View {
    static let footerHeight: CGFloat = 24
    static let spacing: CGFloat = 7
    let first: ToolResultPreview
    let second: ToolResultPreview
    let showsSecond: Bool

    var body: some View {
        VStack(alignment: .leading, spacing: Self.spacing) {
            ToolResultDetailViewport(preview: first)
            Text("Copy Full Result")
                .frame(height: Self.footerHeight)
            if showsSecond {
                ToolResultDetailViewport(preview: second)
                Text("Copy Full Result")
                    .frame(height: Self.footerHeight)
            }
        }
    }
}

/// Synthetic row content surrounds the real production viewport with bounded
/// header/footer sentinels. StandardToolCardLayout is the actual shipping row
/// container; only its parent/content inputs are supplied by this test fixture.
private struct ToolRowContentsFixture: View {
    static let footerHeight: CGFloat = 24
    static let contentSpacing: CGFloat = 4
    static let footerSpacing: CGFloat = 7
    let preview: ToolResultPreview
    let expanded: Bool

    static func height(expanded: Bool, detailHeight: CGFloat) -> CGFloat {
        LLMiniUI.agentRowHeight + (expanded
            ? contentSpacing + detailHeight
                + footerSpacing + footerHeight
            : 0)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: Self.contentSpacing) {
            Text("Read source file")
                .frame(height: LLMiniUI.agentRowHeight)
            if expanded {
                VStack(alignment: .leading, spacing: Self.footerSpacing) {
                    ToolResultDetailViewport(preview: preview)
                    Text("Copy Full Result")
                        .frame(height: Self.footerHeight)
                }
            }
        }
    }
}

/// A parent-layout regression, not the full ConversationView, its scroll-state
/// policy, or an accessibility press of the real MessageView disclosure.
private struct ConversationAncestorsFixture: View {
    let first: ToolResultPreview
    let second: ToolResultPreview
    let firstExpanded: Bool
    let secondExpanded: Bool

    var body: some View {
        GeometryReader { _ in
            ZStack(alignment: .leading) {
                VStack(spacing: 0) {
                    Text("Synthetic active Agent task")
                        .frame(maxWidth: .infinity)
                        .frame(height: 72)
                    ScrollView {
                        LazyVStack(alignment: .leading, spacing: 0) {
                            StandardToolCardLayout {
                                ToolRowContentsFixture(preview: first, expanded: firstExpanded)
                            }
                            .id("first-read")
                            StandardToolCardLayout {
                                ToolRowContentsFixture(preview: second, expanded: secondExpanded)
                            }
                            .id("second-read")
                        }
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding(.horizontal, 28)
                        .padding(.top, 20)
                        .padding(.bottom, 24)
                    }
                    .defaultScrollAnchor(.bottom, for: .initialOffset)
                    .defaultScrollAnchor(nil, for: .sizeChanges)
                    Text("Synthetic disabled composer")
                        .frame(maxWidth: .infinity)
                        .frame(height: 156)
                }
            }
        }
    }
}


#if DEBUG
extension ToolResultLayoutTests {
    /// Actual conversation/controller with a held scripted pass; no weights or
    /// commands. Measures both history sizes in one <= 60 second native run.
    @MainActor
    func testBuild292LongAgentTranscriptRemainsResponsive() async throws {
        let workspaceRoot = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().appendingPathComponent(".local/fixtures")
        try FileManager.default.createDirectory(at: workspaceRoot, withIntermediateDirectories: true)
        let environmentKey = "LLMINI_NATIVE_DISCLOSURE_WORKSPACE_ROOT"
        let previous = ProcessInfo.processInfo.environment[environmentKey]
        setenv(environmentKey, workspaceRoot.path, 1)
        defer { if let previous { setenv(environmentKey, previous, 1) } else { unsetenv(environmentKey) } }
        let store = try ChatStore(unavailableReason: "Routed stream responsiveness")
        let threadToStart = try store.createThread(mode: .temporary)
        let owners = try DualModelRuntimeOwners(store: store,
            appSkillLibrary: AppSkillLibrary(rootURL: workspaceRoot.appendingPathComponent("g3-skills")),
            appPersonaLibrary: AppPersonaLibrary(storageRootURL: workspaceRoot.appendingPathComponent("g3-personas")),
            sharedMemoryStore: PersistentMemoryStore())
        var runningFixture: ModelFreeActiveConversationFixture?
        do {
        let fixture = try await ModelFreeActiveConversationFixture.start(thread: threadToStart,
            prompt: "Synthetic long transcript responsiveness check.", inMemoryStore: store, runtimeOwners: owners)
        runningFixture = fixture
        let thread = fixture.thread
        let live = try XCTUnwrap(fixture.assistantMessage)
        let base = thread.sortedMessages.first!.timestamp.addingTimeInterval(1)
        live.timestamp = base.addingTimeInterval(100)
        fixture.controller.runActivity = RunActivityPresentation(state: .composing, startedAt: .now,
            step: 60, tasks: [.init(title: "Inspect project", status: .done), .init(title: "Write result", status: .running)],
            planningEnabled: true, filesCreated: 60)
        var completed: [StoredMessage] = []
        func addSteps(_ range: Range<Int>) {
            for step in range {
                let prose = StoredMessage(role: "assistant", content: String(repeating: "Checked the requested project file. ", count: 100),
                    timestamp: base.addingTimeInterval(Double(step) + 0.1))
                let tool = StoredMessage(role: "tool", content: "Saved synthetic file.", timestamp: base.addingTimeInterval(Double(step) + 0.2))
                tool.toolName = "write_file"; tool.toolSummary = "Sources/Step\(step).swift"
                tool.toolRelativePath = "Sources/Step\(step).swift"
                tool.toolRunIdentifier = thread.runRecords.first?.id.uuidString.lowercased()
                for message in [prose, tool] {
                    thread.modelContext!.insert(message); message.thread = thread; completed.append(message)
                }
            }
        }
        addSteps(0..<20)
        let root = RoutedConversationPane(thread: thread, fallbackController: fixture.controller,
            bottomDockHeight: 0, agentBarLayout: .inlineWorkspace)
            .environment(fixture.runtime).environment(fixture.library).environment(fixture.store)
            .environment(\.chatModelRouting, fixture.routing)
        let host = NSHostingView(rootView: root)
        let window = NativeConversationReviewWindow(contentRect: .init(x: 0, y: 0, width: 1000, height: 760),
            styleMask: [.titled, .resizable], backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false; window.appearance = NSAppearance(named: .darkAqua)
        window.contentView = host; presentConversationFixtureWindow(window)
        ConversationRenderProbe.enabled = true
        defer { ConversationRenderProbe.enabled = false; window.orderOut(nil); window.contentView = nil }
        var measurements: [[String: Any]] = []
        func seconds(_ duration: Duration) -> Double {
            Double(duration.components.seconds) + Double(duration.components.attoseconds) / 1e18
        }
            try await fixture.startSyntheticStreaming(intervalNanoseconds: 50_000_000, chunks: 900)
            for count in [20, 60] {
                if count == 60 { addSteps(20..<60) }
                try await Task.sleep(for: .milliseconds(400))
                ConversationRenderProbe.counts = [:]
                var latencies: [Double] = []
                let start = ContinuousClock.now
                // 60-step stream runs for 31 wall seconds at ~20 chunks/sec.
                let ticks = count == 20 ? 40 : 620
                var queuedLatency = 0.0
                for tick in 0..<ticks {
                    let expected = ContinuousClock.now.advanced(by: .milliseconds(50))
                    try await Task.sleep(until: expected, clock: .continuous)
                    latencies.append(max(0, seconds(expected.duration(to: .now))))
                    if count == 60, tick == 50 {
                        let sent = ContinuousClock.now
                        XCTAssertTrue(fixture.controller.enqueue(prompt: "Keep working; report progress.", images: [], videos: [], docs: [],
                            scheduledFor: nil, disposition: .steerCurrentRun, thread: thread, runtime: fixture.runtime))
                        XCTAssertEqual(thread.visibleQueuedTurns.last?.prompt, "Keep working; report progress.")
                        let queued = try XCTUnwrap(thread.visibleQueuedTurns.last)
                        try await Task.sleep(for: .milliseconds(50))
                        XCTAssertGreaterThan(ConversationRenderProbe.counts["queue." + queued.id.uuidString, default: 0], 0,
                            "The actual queued-turn row must have rendered during the stream")
                        queuedLatency = seconds(sent.duration(to: .now))
                    }
                }
                let elapsed = start.duration(to: .now)
                let seconds = seconds(elapsed)
                let p99 = latencies.sorted()[Int(Double(latencies.count - 1) * 0.99)]
                let calls = ConversationRenderProbe.counts
                let finished = completed.reduce(0) { $0 + (calls["row." + String(describing: ObjectIdentifier($1))] ?? 0) }
                measurements.append(["steps": count, "seconds": seconds, "p99Seconds": p99,
                    "queuedSeconds": queuedLatency, "finishedRowBodies": finished, "counts": calls,
                    "rowRate": Double(calls.filter { $0.key.hasPrefix("row.") }.values.reduce(0, +)) / seconds,
                    "tickRate": Double(calls["status.tick", default: 0]) / seconds])
                print("BUILD292_RENDER steps=\(count) seconds=\(seconds) p99=\(p99) queued=\(queuedLatency) finishedBodies=\(finished) timeline=\(calls["timeline", default: 0]) status=\(calls["status.update", default: 0]) mark=\(calls["mark.update", default: 0])")
                print("BUILD293_PRESENTATION steps=\(count) counters=\(calls)")
                XCTAssertEqual(calls["routing.model", default: 0], 0, "Streaming display must not resolve strict routes")
                XCTAssertLessThan(calls["routing.decode", default: 0], 10, "Unchanged presentation must reuse decoded choice")
                XCTAssertLessThan(p99, 0.1)
                XCTAssertLessThan(queuedLatency, 0.25)
                XCTAssertLessThanOrEqual(finished, count * 2, "Finished rows must not reevaluate for streaming deltas")
                XCTAssertLessThan(calls["timeline", default: 0], 10, "No whole transcript rebuild per token")
                XCTAssertLessThan(Double(calls["status.update", default: 0]) / seconds, 30)
            }
            XCTAssertLessThanOrEqual(measurements[1]["rowRate"] as! Double, (measurements[0]["rowRate"] as! Double) + 5)
            XCTAssertLessThanOrEqual(measurements[1]["tickRate"] as! Double, (measurements[0]["tickRate"] as! Double) + 5)
            XCTAssertGreaterThan(live.content.count, 3_000, "Chunks must travel through the real controller stream drain")
            if let path = ProcessInfo.processInfo.environment["LLMINI_WORKSPACE_POLISH_OUTPUT"] {
                let output = URL(fileURLWithPath: path)
                try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
                for dark in [false, true] {
                    window.appearance = NSAppearance(named: dark ? .darkAqua : .aqua)
                    try await Task.sleep(for: .milliseconds(100)); host.layoutSubtreeIfNeeded()
                    let bitmap = try XCTUnwrap(host.bitmapImageRepForCachingDisplay(in: host.bounds))
                    host.cacheDisplay(in: host.bounds, to: bitmap)
                    try XCTUnwrap(bitmap.representation(using: .png, properties: [:]))
                        .write(to: output.appendingPathComponent("g3-routed-stream-\(dark ? "dark" : "light").png"))
                }
                try JSONSerialization.data(withJSONObject: measurements, options: [.prettyPrinted, .sortedKeys])
                    .write(to: output.appendingPathComponent("g3-responsiveness.json"))
            }
            window.orderOut(nil); window.contentView = nil
            try await fixture.stopAndCleanup()
            try await owners.shutdown()
        } catch {
            try? await runningFixture?.stopAndCleanup()
            try? await owners.shutdown()
            throw error
        }
    }
}

#endif

#if DEBUG
@MainActor
private final class NativeConversationReviewWindow: NSWindow {
    override func constrainFrameRect(_ frameRect: NSRect, to screen: NSScreen?) -> NSRect { frameRect }
}

@MainActor
private func presentConversationFixtureWindow(_ window: NSWindow, needsKey: Bool = false) {
    if ProcessInfo.processInfo.environment["LLMINI_NATIVE_OFFSCREEN"] == "1" {
        window.setFrameOrigin(.init(x: (NSScreen.screens.map { $0.frame.maxX }.max() ?? 2000) + 100, y: 100))
        window.orderFrontRegardless()
    } else if needsKey { window.makeKeyAndOrderFront(nil) }
    else { window.orderFront(nil) }
}

@MainActor
private final class NativeConversationReviewHarness {
    let fixture: ModelFreeActiveConversationFixture
    let window: NSWindow
    let host: NSHostingView<AnyView>
    private let previousRoot: String?
    private let rootKey = "LLMINI_NATIVE_DISCLOSURE_WORKSPACE_ROOT"

    init() async throws {
        previousRoot = ProcessInfo.processInfo.environment[rootKey]
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().appendingPathComponent(".local/fixtures")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        setenv(rootKey, root.path, 1)
        let store = try ChatStore(unavailableReason: "Isolated native review fixture")
        let thread = try store.createThread(mode: .temporary)
        thread.projectPath = nil; thread.projectBookmarkData = nil
        fixture = try await ModelFreeActiveConversationFixture.start(thread: thread,
            prompt: "Synthetic native review task.", inMemoryStore: store)
        host = NSHostingView(rootView: AnyView(EmptyView()))
        window = NativeConversationReviewWindow(contentRect: .init(x: 0, y: 0, width: 1000, height: 900),
            styleMask: [.titled, .resizable], backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false; window.appearance = NSAppearance(named: .darkAqua)
        window.contentView = host
    }

    func mount(inspectsGeometry: Bool = true) {
        host.rootView = AnyView(ConversationView(thread: fixture.thread, controller: fixture.controller,
            bottomDockHeight: 0, agentBarLayout: .inlineWorkspace)
            .environment(fixture.runtime).environment(fixture.library).environment(fixture.store)
            .environment(\.inspectsConversationGeometry, inspectsGeometry)
            .sheet(item: Binding(get: { self.fixture.controller.pendingApproval.flatMap {
                self.fixture.controller.offersFirstCommandChoice(for: $0) ? nil : $0
            } }, set: { request in
                if request == nil, let pending = self.fixture.controller.pendingApproval {
                    self.fixture.controller.respond(to: pending, approved: false)
                }
            })) { request in
                ApprovalSheet(request: request, onResolve: { approved, _ in
                    self.fixture.controller.respond(to: request, approved: approved)
                })
            })
        NSApp.accessibilitySetValue(true, forAttribute: NSAccessibility.Attribute(rawValue: "AXManualAccessibility"))
        NSApp.accessibilitySetValue(true, forAttribute: NSAccessibility.Attribute(rawValue: "AXEnhancedUserInterface"))
        presentConversationFixtureWindow(window, needsKey: true)
    }

    func settle() async throws {
        try await Task.sleep(for: .milliseconds(350))
        host.layoutSubtreeIfNeeded()
    }

    struct Node {
        let object: NSObject
        var modern: (any NSAccessibilityProtocol)? { object as? any NSAccessibilityProtocol }
        func attribute(_ key: NSAccessibility.Attribute) -> Any? {
            object.accessibilityAttributeNames().contains(key) ? object.accessibilityAttributeValue(key) : nil
        }
        var children: [Any] { modern?.accessibilityChildren() ?? attribute(.children) as? [Any] ?? [] }
        func accessibilityIdentifier() -> String? { modern?.accessibilityIdentifier() ?? attribute(.identifier) as? String }
        func accessibilityLabel() -> String? { modern?.accessibilityLabel() ?? attribute(.description) as? String ?? attribute(.title) as? String }
        func accessibilityValue() -> Any? { modern?.accessibilityValue() ?? attribute(.value) }
    }
    var nodes: [Node] {
        var pending: [Any] = [host] + window.sheets.compactMap(\.contentView), visited = Set<ObjectIdentifier>()
        var result: [Node] = []
        while !pending.isEmpty, result.count < 10_000 {
            let next = pending.removeLast()
            guard let object = next as? NSObject,
                  visited.insert(ObjectIdentifier(object)).inserted else { continue }
            let node = Node(object: object)
            result.append(node); pending += node.children
            if let view = object as? NSView { pending += view.subviews }
        }
        return result
    }
    var text: String {
        let native = nodes.flatMap { node -> [String] in
            var values = [node.accessibilityLabel(), node.accessibilityValue() as? String].compactMap { $0 }
            if let field = node.object as? NSTextField { values.append(field.stringValue) }
            if let field = node.object as? NSTextView { values.append(field.string) }
            return values
        }.joined(separator: "\n")
        return native + "\n" + paintedText
    }
    var paintedText: String {
        // SwiftUI omits some virtual text/buttons from in-process accessibility.
        // OCR inspects the actual owned native bitmap; it needs no network or OS grant.
        var recognized = ""
        for view in [host] + window.sheets.compactMap(\.contentView) {
            guard let bitmap = view.bitmapImageRepForCachingDisplay(in: view.bounds) else { continue }
            view.cacheDisplay(in: view.bounds, to: bitmap)
            guard let cg = bitmap.cgImage else { continue }
            let request = VNRecognizeTextRequest(); request.recognitionLevel = .accurate
            request.recognitionLanguages = ["en-US"]; request.usesLanguageCorrection = false
            try? VNImageRequestHandler(cgImage: cg).perform([request])
            recognized += (request.results ?? []).compactMap { $0.topCandidates(1).first?.string }.joined(separator: "\n")
        }
        return recognized
    }
    var nativeViews: [NSView] {
        var pending: [NSView] = [host], result: [NSView] = []
        while let view = pending.popLast() { result.append(view); pending += view.subviews }
        return result
    }
    func marker(_ name: String) -> NSView? {
        nativeViews.first {
            $0.identifier?.rawValue == "conversation.geometry." + name
                && $0.window === window && !$0.isHiddenOrHasHiddenAncestor
                && $0.bounds.width > 0 && $0.bounds.height > 0
        }
    }
    func click(_ view: NSView) throws {
        XCTAssertTrue(view.window === window)
        let location = view.convert(.init(x: view.bounds.midX, y: view.bounds.midY), to: nil)
        let down = try XCTUnwrap(NSEvent.mouseEvent(with: .leftMouseDown, location: location,
            modifierFlags: [], timestamp: ProcessInfo.processInfo.systemUptime, windowNumber: window.windowNumber,
            context: nil, eventNumber: 1, clickCount: 1, pressure: 1))
        let up = try XCTUnwrap(NSEvent.mouseEvent(with: .leftMouseUp, location: location,
            modifierFlags: [], timestamp: ProcessInfo.processInfo.systemUptime + 0.01, windowNumber: window.windowNumber,
            context: nil, eventNumber: 2, clickCount: 1, pressure: 0))
        NSApp.postEvent(up, atStart: true); window.sendEvent(down)
    }
    func node(id: String) -> Node? { nodes.first { $0.accessibilityIdentifier() == id } }

    @discardableResult
    func add(_ role: String, _ text: String, at date: Date, path: String? = nil) -> StoredMessage {
        let message = StoredMessage(role: role, content: text, timestamp: date)
        if let path {
            message.toolName = "edit_file"; message.toolSummary = path; message.toolRelativePath = path
            message.toolRunIdentifier = fixture.thread.runRecords.first!.id.uuidString.lowercased()
            message.toolOutcomeKindStorage = AgentRuntime.ToolOutcomeKind.succeeded.rawValue
            message.toolResultingFileText = "Synthetic saved file."
        }
        fixture.thread.modelContext!.insert(message); message.thread = fixture.thread
        return message
    }

    func close() async throws {
        window.orderOut(nil); window.contentView = nil; host.rootView = AnyView(EmptyView())
        ConversationTestControls.enabled = false; ConversationTestControls.mutate = nil
        try await fixture.stopAndCleanup()
        if let previousRoot { setenv(rootKey, previousRoot, 1) } else { unsetenv(rootKey) }
    }
}

extension ToolResultLayoutTests {
    @MainActor
    func testBuild293FollowingBottomAcrossLiveRowHeightChanges() async throws {
        try PaintedTextRecognition.require()
        let h = try await NativeConversationReviewHarness()
        do {
            // Drain the held fixture's initial activity publication before
            // replacing it with the plan used by this viewport regression.
            try await h.settle()
            let live = try XCTUnwrap(h.fixture.assistantMessage)
            for index in 0..<12 {
                h.add("assistant", "Earlier completed answer \(index).", at: live.timestamp.addingTimeInterval(Double(index - 20)))
            }
            let largeContent = (0..<110).map { "Visible stream line \($0)." }.joined(separator: "\n\n")
                + "\n\nVisible tail marker."
            live.content = largeContent
            let planRecord = try XCTUnwrap(h.fixture.thread.runRecords.first { $0.parentRunIdentifier == nil })
            var planState = try XCTUnwrap(planRecord.runtimeState)
            planState.planningEnabledStorage = true
            planState.planCreatedStorage = true
            planState.tasks = [
                .init(title: "Inspect the project", status: .done),
                .init(title: "Build the calculator", status: .running),
                .init(title: "Verify the application", status: .pending),
            ]
            planRecord.runtimeState = planState
            h.fixture.controller.publishAgentState(planState)
            h.mount(); try await h.settle()
            XCTAssertEqual(h.fixture.controller.presentationActivity(for: h.fixture.thread)?.tasks.count, 3)
            _ = try XCTUnwrap(h.marker("viewport"))
            let scroll = try XCTUnwrap(h.nativeViews.compactMap { $0 as? NSScrollView }
                .max { ($0.documentView?.bounds.height ?? 0) < ($1.documentView?.bounds.height ?? 0) })
            let document = try XCTUnwrap(scroll.documentView)
            func gap() -> CGFloat {
                document.isFlipped ? document.bounds.maxY - scroll.documentVisibleRect.maxY
                    : scroll.documentVisibleRect.minY - document.bounds.minY
            }
            var measurements: [[String: Any]] = []
            func assertVisibleTail(_ label: String, text: String, large: Bool) throws -> NSView {
                XCTAssertLessThanOrEqual(abs(gap()), 45, label)
                let rows = h.nativeViews.filter { $0.identifier?.rawValue == "conversation.geometry.assistant-content" }
                let tail = try XCTUnwrap(rows.max {
                    let first = $0.convert($0.bounds, to: document), second = $1.convert($1.bounds, to: document)
                    return document.isFlipped ? first.maxY < second.maxY : first.minY > second.minY
                })
                let frame = tail.convert(tail.bounds, to: document)
                XCTAssertTrue(frame.intersects(scroll.documentVisibleRect), "The final assistant must intersect the viewport: " + label)
                if large { XCTAssertGreaterThan(frame.height, 2800, label) }
                else { XCTAssertLessThan(frame.height, 100, label) }
                XCTAssertTrue(h.paintedText.contains(text), "The visible tail text must be painted: " + label)
                measurements.append(["state": label, "rowHeight": frame.height, "documentHeight": document.bounds.height, "gap": gap()])
                print("BUILD293_HEIGHT \(label) row=\(frame.height) document=\(document.bounds.height) visible=\(scroll.documentVisibleRect) gap=\(gap())")
                return tail
            }
            func capture(_ label: String) async throws {
                guard let path = ProcessInfo.processInfo.environment["LLMINI_WORKSPACE_POLISH_OUTPUT"] else { return }
                let output = URL(fileURLWithPath: path + "-height")
                try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
                for dark in [false, true] {
                    h.window.appearance = NSAppearance(named: dark ? .darkAqua : .aqua)
                    try await h.settle()
                    let bitmap = try XCTUnwrap(h.host.bitmapImageRepForCachingDisplay(in: h.host.bounds))
                    h.host.cacheDisplay(in: h.host.bounds, to: bitmap)
                    try XCTUnwrap(bitmap.representation(using: .png, properties: [:]))
                        .write(to: output.appendingPathComponent("g2-\(label)-\(dark ? "dark" : "light").png"))
                }
                try JSONSerialization.data(withJSONObject: measurements, options: [.prettyPrinted, .sortedKeys])
                    .write(to: output.appendingPathComponent("g2-height-measurements.json"))
            }
            let largeHeight = document.bounds.height
            XCTAssertGreaterThan(largeHeight, 2800)
            _ = try assertVisibleTail("large", text: "Visible tail marker", large: true)
            try await capture("large")
            // The plan is the feed now: nothing above the composer opens over
            // the transcript, so the viewport and the eager tail stay as they are.
            let beforePlanTail = try assertVisibleTail("plan-in-feed", text: "Visible tail marker", large: true)
            let beforePlanDocumentHeight = document.bounds.height
            let beforePlanViewportHeight = scroll.contentView.bounds.height
            XCTAssertNil(h.marker("agent-plan-dock"))
            XCTAssertNil(h.marker("agent-plan-toggle"))
            XCTAssertNil(h.marker("agent-plan-items"))
            try await h.settle()
            XCTAssertEqual(document.bounds.height, beforePlanDocumentHeight, accuracy: 2)
            XCTAssertEqual(scroll.contentView.bounds.height, beforePlanViewportHeight, accuracy: 2)
            let settledPlanTail = try assertVisibleTail("plan-in-feed-settled", text: "Visible tail marker", large: true)
            XCTAssertTrue(settledPlanTail === beforePlanTail)
            live.content = "Short visible answer."
            try await h.settle()
            XCTAssertLessThan(document.bounds.height, largeHeight - 2000)
            _ = try assertVisibleTail("collapsed", text: "Short visible answer", large: false)
            try await capture("collapsed")
            live.content = largeContent
            try await h.settle()
            let activeTail = try assertVisibleTail("grown", text: "Visible tail marker", large: true)
            try await capture("grown")
            await h.fixture.controller.stopAndWait(using: h.fixture.runtime)
            try await h.settle()
            XCTAssertFalse(h.fixture.controller.isGenerating)
            XCTAssertTrue(h.nativeViews.contains { $0 === activeTail }, "Finishing must preserve the eager tail's native identity")
            live.content = "Short visible answer."
            try await h.settle()
            _ = try assertVisibleTail("finished-collapsed", text: "Short visible answer", large: false)
            try await capture("finished-collapsed")
            try await h.close()
        } catch { try await h.close(); throw error }
    }

    @MainActor
    func testReview1IdenticalActivityUsesTheNewPassHandles() async throws {
        let h = try await NativeConversationReviewHarness()
        do {
            let fixture = h.fixture, engine = fixture.engine
            engine._installActiveMLXFullHistoryGenerationForTesting(Task {})
            engine.beginContextInspection(runID: fixture.thread.runRecords.first!.id, threadID: fixture.thread.id)
            _ = engine.beginInspectionPass(backend: "synthetic")
            let first = try XCTUnwrap(engine.agentActivityReader(for: fixture.thread.id))
            first.prompt.record(processedTokens: 17, totalTokens: 100)
            h.mount(); try await h.settle()
            XCTAssertTrue(h.text.contains("Processing prompt 17%"), h.text)
            let unchangedActivity = fixture.controller.activity(for: fixture.thread)
            _ = engine.beginInspectionPass(backend: "synthetic")
            let second = try XCTUnwrap(engine.agentActivityReader(for: fixture.thread.id))
            XCTAssertNotEqual(first.identity, second.identity)
            second.prompt.record(processedTokens: 73, totalTokens: 100)
            try await h.settle()
            XCTAssertEqual(unchangedActivity, fixture.controller.activity(for: fixture.thread))
            XCTAssertTrue(h.text.contains("Processing prompt 73%"), h.text)
            XCTAssertFalse(h.text.contains("Processing prompt 17%"))
            try await h.close()
        } catch { try await h.close(); throw error }
    }

    @MainActor
    func testReview1TranscriptStateAndChoicePresentationAreNotSkipped() async throws {
        try PaintedTextRecognition.require()
        let h = try await NativeConversationReviewHarness()
        do {
            let fixture = h.fixture, thread = fixture.thread
            let live = try XCTUnwrap(fixture.assistantMessage)
            let user = thread.sortedMessages.first!
            let old = user.timestamp.addingTimeInterval(-20)
            h.add("user", "Earlier synthetic turn", at: old)
            let oldTool = h.add("tool", "Old tool result", at: old.addingTimeInterval(1), path: "OldOne.swift")
            let earlier = h.add("assistant", "<think>REASONING_CONTENT_VISIBLE\n\nThe decision the closed thought shows.</think>Earlier answer",
                at: old.addingTimeInterval(2))
            let currentTool = h.add("tool", "Current tool result", at: user.timestamp.addingTimeInterval(1), path: "CurrentOne.swift")
            h.add("assistant", "Current boundary", at: user.timestamp.addingTimeInterval(2))
            live.timestamp = user.timestamp.addingTimeInterval(3)
            live.content = "Visible answer"
            ConversationTestControls.enabled = true
            h.mount(); try await h.settle()
            let mutate = try XCTUnwrap(ConversationTestControls.mutate)
            // A tool row the canvas has no block for keeps its row in the feed,
            // in a finished turn and in the live one: nothing folds it away.
            XCTAssertNotNil(h.marker("message." + String(describing: ObjectIdentifier(oldTool))))
            XCTAssertNotNil(h.marker("message." + String(describing: ObjectIdentifier(currentTool))))
            // A thought is closed to its last phrases; what the reader opens
            // is transcript state and must reach the drawn rows.
            XCTAssertTrue(h.text.contains("The decision the closed thought shows"), h.text)
            XCTAssertFalse(h.text.contains("REASONING_CONTENT_VISIBLE"))
            mutate(.feedThought(ObjectIdentifier(earlier))); try await h.settle()
            XCTAssertTrue(h.text.contains("REASONING_CONTENT_VISIBLE"), h.text)
            mutate(.feedThought(ObjectIdentifier(earlier))); try await h.settle()
            XCTAssertFalse(h.text.contains("REASONING_CONTENT_VISIBLE"))
            let runID = try XCTUnwrap(fixture.controller.runControlID(for: thread))
            let question = AgentChoiceQuestion(question: "NATIVE_REVIEW_CHOICE", options: ["Continue", "Wait"], fallback: "Wait", allowFreeText: false)
            let request = AgentChoiceRequest(runID: runID, question: question, responder: { _ in })
            fixture.controller.pendingQuestion = request
            try await h.settle(); XCTAssertTrue(h.text.contains("NATIVE_REVIEW_CHOICE"), h.text)
            fixture.controller.pendingQuestion = nil; _ = request.resolve(.fallback)
            try await h.settle(); XCTAssertFalse(h.text.contains("NATIVE_REVIEW_CHOICE"))
            let approval = ApprovalRequest(runID: runID, title: "NATIVE_REVIEW_APPROVAL", detail: "Synthetic operation only.", responder: { _ in })
            fixture.controller.pendingApproval = approval
            try await h.settle(); XCTAssertTrue(h.text.contains("NATIVE_REVIEW_APPROVAL"), h.text)
            fixture.controller.respond(to: approval, approved: false)
            try await h.settle(); XCTAssertFalse(h.text.contains("NATIVE_REVIEW_APPROVAL"))
            try await h.close()
        } catch { try await h.close(); throw error }
    }

    @MainActor
    func testReview1EndOfRunAndRollbackRefreshDrawnAffordances() async throws {
        let h = try await NativeConversationReviewHarness()
        do {
            let fixture = h.fixture, thread = fixture.thread
            let live = try XCTUnwrap(fixture.assistantMessage)
            let user = thread.sortedMessages.first!
            let tool = h.add("tool", "Saved file", at: user.timestamp.addingTimeInterval(1), path: "Review.swift")
            live.timestamp = user.timestamp.addingTimeInterval(2); live.content = "Synthetic final answer."
            let checkpoint = FileCheckpointRecord(runIdentifier: thread.runRecords.first!.id, relativePath: "Review.swift",
                changeKind: .modified, previousSHA256: "before", resultingSHA256: "after", previousContents: Data("before".utf8))
            thread.modelContext!.insert(checkpoint); checkpoint.thread = thread
            ConversationTestControls.enabled = true
            h.mount(); try await h.settle()
            XCTAssertNil(h.marker("edit-message"))
            XCTAssertNil(h.marker("regenerate-message"))
            await fixture.controller.stopAndWait(using: fixture.runtime)
            // This test's synthetic held pass ends via Stop, then the ordinary
            // completed state is installed to inspect final chat affordances.
            thread.runRecords.first!.status = .completed
            try await h.settle()
            XCTAssertNotNil(h.marker("edit-message"))
            XCTAssertNotNil(h.marker("regenerate-message"))
            let mutate = try XCTUnwrap(ConversationTestControls.mutate)
            let id = try XCTUnwrap(ConversationTimeline.items(from: thread.sortedMessages).first { $0.message === tool }?.id)
            mutate(.finishedTrace(id)); try await h.settle()
            try h.click(XCTUnwrap(h.marker("agent-tool-disclosure"))); try await h.settle()
            XCTAssertNotNil(h.marker("rewind-enabled")); XCTAssertNil(h.marker("rewind-disabled"))
            mutate(.rollback(true)); try await h.settle()
            XCTAssertNotNil(h.marker("rewind-disabled")); XCTAssertNil(h.marker("rewind-enabled"))
            mutate(.rollback(false)); try await h.settle()
            XCTAssertNotNil(h.marker("rewind-enabled")); XCTAssertNil(h.marker("rewind-disabled"))
            try await h.close()
        } catch { try await h.close(); throw error }
    }
}
#endif

#if DEBUG
extension ToolResultLayoutTests {
    @MainActor
    func testReview1LongFinishedChatOpenAndScrollCost() async throws {
        let h = try await NativeConversationReviewHarness()
        do {
            await h.fixture.controller.stopAndWait(using: h.fixture.runtime)
            let thread = h.fixture.thread
            thread.messages = []; thread.runRecords = []
            let base = Date(timeIntervalSince1970: 1_700_000_000)
            for turn in 0..<300 {
                let date = base.addingTimeInterval(Double(turn * 10))
                h.add("user", "Inspect synthetic project turn \(turn).", at: date)
                h.add("assistant", String(repeating: "I inspected the requested fixture and will update its implementation. ", count: 32), at: date.addingTimeInterval(1))
                h.add("tool", "Synthetic write result", at: date.addingTimeInterval(2))
                    .toolName = "write_file"
                h.add("tool", "Synthetic verification result", at: date.addingTimeInterval(3))
                    .toolName = "read_file"
                h.add("assistant", String(repeating: "The synthetic change is ready for review. ", count: 80), at: date.addingTimeInterval(4))
            }
            XCTAssertEqual(thread.messages.count, 1500)
            func residentBytes() throws -> UInt64 {
                var info = mach_task_basic_info()
                var count = mach_msg_type_number_t(MemoryLayout<mach_task_basic_info>.size / MemoryLayout<natural_t>.size)
                let status = withUnsafeMutablePointer(to: &info) {
                    $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                        task_info(mach_task_self_, task_flavor_t(MACH_TASK_BASIC_INFO), $0, &count)
                    }
                }
                XCTAssertEqual(status, KERN_SUCCESS)
                return UInt64(info.resident_size)
            }
            func seconds(_ duration: Duration) -> Double {
                Double(duration.components.seconds) + Double(duration.components.attoseconds) / 1e18
            }
            FeedProbe.seconds = [:]
            let before = try residentBytes(), started = ContinuousClock.now
            h.mount(inspectsGeometry: false)
            try await Task.sleep(for: .milliseconds(50))
            h.host.layoutSubtreeIfNeeded(); h.window.displayIfNeeded()
            XCTAssertEqual(h.host.bounds.width, 1000, accuracy: 1)
            let open = seconds(started.duration(to: .now)), after = try residentBytes()
            print("BUILD292_OPEN_LAYOUT firstLayout=\(open) residentDelta=\(Int64(after)-Int64(before)) feed=\(FeedProbe.seconds)")
            let scroll = try XCTUnwrap(h.nativeViews.compactMap { $0 as? NSScrollView }
                .max { ($0.documentView?.bounds.height ?? 0) < ($1.documentView?.bounds.height ?? 0) })
            let document = try XCTUnwrap(scroll.documentView)
            XCTAssertGreaterThan(document.bounds.height, scroll.contentView.bounds.height)
            var stalls: [Double] = []
            for index in 0..<36 {
                let start = ContinuousClock.now
                let fraction = [0.0, 0.5, 1.0][index % 3]
                let y = max(0, document.bounds.height - scroll.contentView.bounds.height) * fraction
                scroll.contentView.scroll(to: .init(x: 0, y: y)); scroll.reflectScrolledClipView(scroll.contentView)
                h.host.layoutSubtreeIfNeeded(); h.window.displayIfNeeded()
                let expected = ContinuousClock.now.advanced(by: .milliseconds(50))
                try await Task.sleep(until: expected, clock: .continuous)
                stalls.append(max(0, seconds(start.duration(to: .now)) - 0.05))
            }
            let ordered = stalls.sorted(), p99 = ordered[Int(Double(ordered.count - 1) * 0.99)]
            print("BUILD292_OPEN turns=300 messages=1500 firstLayout=\(open) residentDelta=\(Int64(after)-Int64(before)) scrollP99=\(p99) scrollMax=\(ordered.last!)")
            XCTAssertLessThan(p99, 1.0, "Scrolling must service the main queue between native layouts")
            try await h.close()
        } catch { try await h.close(); throw error }
    }
}
#endif

#if DEBUG
extension ToolResultLayoutTests {
    @MainActor
    func testReview1LazyTurnKeepsAnchorsAndVisibleTailWhenFinishing() async throws {
        let h = try await NativeConversationReviewHarness()
        do {
            let thread = h.fixture.thread, live = try XCTUnwrap(h.fixture.assistantMessage)
            let base = thread.sortedMessages.first!.timestamp
            var tools: [StoredMessage] = []
            for step in 0..<20 {
                h.add("assistant", String(repeating: "Synthetic completed inspection. ", count: 40),
                    at: base.addingTimeInterval(Double(step * 2) + 0.1))
                tools.append(h.add("tool", "Synthetic saved file.",
                    at: base.addingTimeInterval(Double(step * 2) + 1), path: "Step\(step).swift"))
            }
            live.timestamp = base.addingTimeInterval(50)
            live.content = "<think>Synthetic review complete.</think>The visible synthetic tail."
            let before = ConversationTimeline.turns(from: thread.sortedMessages, streamingMessage: live)
            let anchors = before.flatMap(\.items).filter { $0.message.isUser || $0.message.isTool }.map(\.id)
            h.mount(); try await h.settle()
            XCTAssertGreaterThan(try XCTUnwrap(h.marker("message." + String(describing: ObjectIdentifier(live)))).visibleRect.height, 0)
            await h.fixture.controller.stopAndWait(using: h.fixture.runtime)
            thread.runRecords.first!.status = .completed
            try await h.settle()
            let after = ConversationTimeline.turns(from: thread.sortedMessages)
            XCTAssertEqual(before.map(\.id), after.map(\.id))
            XCTAssertEqual(anchors, after.flatMap(\.items).filter { $0.message.isUser || $0.message.isTool }.map(\.id))
            XCTAssertGreaterThan(try XCTUnwrap(h.marker("message." + String(describing: ObjectIdentifier(live)))).visibleRect.height, 0)
            XCTAssertNotNil(h.marker("regenerate-message"))
            XCTAssertEqual(tools.count, 20)
            try await h.close()
        } catch { try await h.close(); throw error }
    }
}
#endif

#if DEBUG
extension ToolResultLayoutTests {
    @MainActor
    func testReview1MiddleMessageReclassificationInvalidatesLiveProjection() async throws {
        let h = try await NativeConversationReviewHarness()
        do {
            let thread = h.fixture.thread, live = try XCTUnwrap(h.fixture.assistantMessage)
            let base = thread.sortedMessages.first!.timestamp
            let tool = h.add("tool", "Synthetic middle tool result.", at: base.addingTimeInterval(1), path: "Middle.swift")
            h.add("assistant", "Synthetic boundary.", at: base.addingTimeInterval(2))
            live.timestamp = base.addingTimeInterval(3); live.content = "Synthetic live tail."
            ConversationTestControls.enabled = true
            h.mount(); try await h.settle()
            let mutate = try XCTUnwrap(ConversationTestControls.mutate)
            let id = try XCTUnwrap(ConversationTimeline.items(from: thread.sortedMessages).first { $0.message === tool }?.id)
            mutate(.liveTrace(id)); try await h.settle()
            let marker = "message." + String(describing: ObjectIdentifier(tool))
            XCTAssertNotNil(h.marker(marker))
            let identities = thread.messages.map(ObjectIdentifier.init)
            tool.toolChildRunIdentifier = UUID().uuidString.lowercased()
            try await h.settle(); XCTAssertNil(h.marker(marker))
            XCTAssertEqual(thread.messages.map(ObjectIdentifier.init), identities)
            tool.toolChildRunIdentifier = nil
            try await h.settle(); XCTAssertNotNil(h.marker(marker))
            await h.fixture.controller.stopAndWait(using: h.fixture.runtime)
            try await h.settle()
            live.content = "The finished answer was edited."
            try await h.settle(); XCTAssertTrue(h.text.contains("The finished answer was edited."))
            try await h.close()
        } catch { try await h.close(); throw error }
    }
}
#endif

#if DEBUG
extension ToolResultLayoutTests {
    @MainActor
    func testReview1ExactlyOneNativeLiveIndicatorAcrossStreamingPhases() async throws {
        try PaintedTextRecognition.require()
        let h = try await NativeConversationReviewHarness()
        do {
            let fixture = h.fixture, thread = fixture.thread
            let live = try XCTUnwrap(fixture.assistantMessage), base = thread.sortedMessages.first!.timestamp
            h.add("tool", "Synthetic inspected file", at: base.addingTimeInterval(1), path: "Reader.swift")
            live.timestamp = base.addingTimeInterval(2)
            h.add("tool", "Synthetic saved file", at: base.addingTimeInterval(3), path: "Writer.swift")
            fixture.engine._installActiveMLXFullHistoryGenerationForTesting(Task {})
            fixture.engine.beginContextInspection(runID: thread.runRecords.first!.id, threadID: thread.id)
            _ = fixture.engine.beginInspectionPass(backend: "synthetic")
            fixture.engine.agentActivityReader(for: thread.id)?.prompt.finish()
            h.mount(); try await h.settle()
            let scenarios = [
                ("empty reasoning", RunActivityState.reasoning, "<think>"),
                ("reasoning text", RunActivityState.reasoning, "<think>Inspect the fixture before editing."),
                ("answer", RunActivityState.composing, "<think>Inspection complete.</think>The synthetic answer is streaming."),
                ("tool arguments", RunActivityState.preparingToolCall, ""),
                ("prompt processing", RunActivityState.preparingNextStep, ""),
                ("memory wait", RunActivityState.waitingForMemory, ""),
            ]
            for (name, label, content) in scenarios {
                if name == "prompt processing" { _ = fixture.engine.beginInspectionPass(backend: "synthetic") }
                let reader = try XCTUnwrap(fixture.engine.agentActivityReader(for: thread.id))
                if name == "prompt processing" { reader.prompt.record(processedTokens: 42, totalTokens: 100) }
                if name == "memory wait" { reader.prompt.finish() }
                if name == "tool arguments" {
                    reader.tokens.recordToken(decoded: "<tool_call>{\"name\":\"write_file\",\"arguments\":{\"path\":\"Sources/Writer.swift\",\"content\":\"")
                }
                live.content = content
                fixture.controller.setRunActivity(label)
                try await h.settle()
                // The run line's eye is the one live mark; the lightbulb is
                // folded into it. Plan steps and the model's state use small dots.
                let indicators = h.nativeViews.filter {
                    $0 is EyeMarkView
                        && $0.window === h.window && !$0.isHiddenOrHasHiddenAncestor && $0.visibleRect.height > 0
                }
                XCTAssertEqual(indicators.count, 1, "Exactly one actual native live mark in \(name)")
                if name == "answer" { XCTAssertTrue(h.paintedText.contains("Composing"), h.paintedText) }
            }
            try await h.close()
        } catch { try await h.close(); throw error }
    }
}
#endif

#if DEBUG
extension ToolResultLayoutTests {
    @MainActor
    func testNoCommandsChipKeepsTheFileAccessModeVisible() async throws {
        try PaintedTextRecognition.require()
        let h = try await NativeConversationReviewHarness(), f = h.fixture
        do {
            ProjectAccessPolicy.apply(.askBeforeChanges, to: f.thread)
            CommandHandlingPolicy.apply(.none, to: f.thread)
            h.host.rootView = AnyView(TaskAccessMenu(thread: f.thread, isGenerating: true, onChooseProject: { XCTFail("A busy composer must not open the project chooser") })
                .environment(f.runtime).environment(f.library).environment(f.store)
                .frame(width: 900, height: 80, alignment: .leading)
                .background(LLMiniUI.canvas))
            presentConversationFixtureWindow(h.window, needsKey: true)
            func paintedAccess(_ label: String) async throws -> String {
                var text = ""
                var png = Data()
                // Keep OCR tied to the exact retained native PNG. The canvas
                // above matches production instead of leaving transparent pixels.
                for _ in 0..<5 {
                    try await h.settle()
                    h.window.displayIfNeeded(); h.host.displayIfNeeded()
                    let bitmap = try XCTUnwrap(h.host.bitmapImageRepForCachingDisplay(in: h.host.bounds))
                    h.host.cacheDisplay(in: h.host.bounds, to: bitmap)
                    png = try XCTUnwrap(bitmap.representation(using: .png, properties: [:]))
                    let request = VNRecognizeTextRequest(); request.recognitionLevel = .accurate
                    request.recognitionLanguages = ["en-US"]; request.usesLanguageCorrection = false
                    try VNImageRequestHandler(data: png).perform([request])
                    text = (request.results ?? []).compactMap { $0.topCandidates(1).first?.string }.joined(separator: "\n")
                    if !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty { break }
                }
                let attachment = XCTAttachment(data: png, uniformTypeIdentifier: "public.png")
                attachment.name = "No commands chip - " + label; attachment.lifetime = .keepAlways
                add(attachment)
                return text
            }
            let asking = try await paintedAccess("Ask")
            XCTAssertTrue(asking.contains("Ask") && asking.contains("No commands"), asking)
            try f.store.updateChatSettings(f.thread, operation: "change file access") {
                ProjectAccessPolicy.apply(.allowFileEdits, to: $0)
            }
            let freely = try await paintedAccess("Project folder")
            XCTAssertTrue(freely.contains("Project folder") && freely.contains("No commands"), freely)
            try await h.close()
        } catch { try await h.close(); throw error }
    }

    @MainActor
    func testFirstCommandCardAppearsOnceAndResolvesAllThreeChoices() async throws {
        try PaintedTextRecognition.require()
        for (choice, confined) in [(CommandHandlingChoice.ask, true), (.project, true), (.none, true), (.project, false)] {
            let h = try await NativeConversationReviewHarness(), f = h.fixture
            var pendingTask: Task<Bool, Never>?
            do {
                h.mount(); try await h.settle()
                let runID = try XCTUnwrap(f.controller.runControlID(for: f.thread))
                let capture = ApprovalInstructionCapture()
                let task = Task { @MainActor in
                    await ApprovalInstructionScope.$current.withValue(capture) {
                        await ProjectTerminalApprovalScope.$confined.withValue(confined) {
                            await f.controller.requestApproval(title: "Synthetic command", detail: "No process is started.",
                                scope: .commandExecution, runID: runID, runtime: f.runtime)
                        }
                    }
                }
                pendingTask = task
                for _ in 0..<50 where f.controller.pendingApproval == nil { try await Task.sleep(for: .milliseconds(10)) }
                let request = try XCTUnwrap(f.controller.pendingApproval)
                XCTAssertTrue(f.controller.offersFirstCommandChoice(for: request))
                try await h.settle()
                XCTAssertTrue(h.text.contains("How should commands be allowed?"), h.text)
                XCTAssertTrue(h.window.sheets.isEmpty)
                XCTAssertNil(h.node(id: "commands.fullAccess"))
                let id = "commands." + choice.rawValue
                try h.click(try XCTUnwrap(h.marker(id)))
                try await h.settle()
                XCTAssertTrue(CommandHandlingPolicy.wasChosen(in: f.thread))
                guard CommandHandlingPolicy.wasChosen(in: f.thread) else {
                    throw NSError(domain: "NativeCommandChoicePersistence", code: 2)
                }
                XCTAssertFalse(f.controller.offersFirstCommandChoice(for: request))
                XCTAssertFalse(h.text.contains("How should commands be allowed?"), h.text)
                XCTAssertNil(capture.instruction, "A mode choice must not cancel sibling file actions")
                if choice == .ask || (choice == .project && !confined) {
                    XCTAssertTrue(f.controller.pendingApproval === request)
                    XCTAssertEqual(h.window.sheets.count, 1, "Ask must show the normal approval with the same request ID")
                    f.controller.respond(to: request, approved: choice == .ask)
                }
                let approved = await task.value
                XCTAssertEqual(approved, choice == .ask || (choice == .project && confined))
                XCTAssertEqual(f.thread.commandsDisabledStorage, choice == .none)
                if choice == .ask {
                    let second = Task { @MainActor in await f.controller.requestApproval(title: "Second synthetic command", detail: "No process.",
                        scope: .commandExecution, runID: runID, runtime: f.runtime) }
                    pendingTask = second
                    for _ in 0..<50 where f.controller.pendingApproval == nil { try await Task.sleep(for: .milliseconds(10)) }
                    let again = try XCTUnwrap(f.controller.pendingApproval)
                    XCTAssertFalse(again.asksForCommandChoice); XCTAssertFalse(f.controller.offersFirstCommandChoice(for: again))
                    f.controller.respond(to: again, approved: false); _ = await second.value
                }
                pendingTask = nil
                try await h.close()
            } catch {
                pendingTask?.cancel(); try await h.close(); _ = await pendingTask?.value; throw error
            }
        }
    }
}
#endif

#if DEBUG
extension ToolResultLayoutTests {
    @MainActor
    func testFirstCommandCardIsNotOfferedToChildScheduledDetachedOrExplicitChats() async throws {
        for kind in ["child", "scheduled", "detached", "explicit"] {
            let h = try await NativeConversationReviewHarness(), f = h.fixture
            var requestTask: Task<Bool, Never>?
            do {
                if kind != "detached" { h.mount(); try await h.settle() }
                if kind == "explicit" {
                    try f.store.updateChatSettings(f.thread, operation: "save command handling") { CommandHandlingPolicy.apply(.ask, to: $0) }
                }
                if kind == "scheduled" {
                    let occurrence = ScheduledTaskRun(scheduledFor: .now, status: .paused)
                    occurrence.agentRunID = try XCTUnwrap(f.thread.runRecords.first).id
                    f.thread.modelContext!.insert(occurrence); try f.thread.modelContext!.save()
                }
                let runID = try XCTUnwrap(f.controller.runControlID(for: f.thread))
                let task = Task { @MainActor in
                    await SubagentPresentationContext.$childID.withValue(kind == "child" ? UUID() : nil) {
                        await f.controller.requestApproval(title: "Synthetic noninteractive command", detail: "No process.",
                            scope: .commandExecution, runID: runID, runtime: f.runtime)
                    }
                }
                requestTask = task
                for _ in 0..<50 where f.controller.pendingApproval == nil { try await Task.sleep(for: .milliseconds(10)) }
                let request = try XCTUnwrap(f.controller.pendingApproval)
                XCTAssertFalse(request.asksForCommandChoice, kind)
                XCTAssertFalse(f.controller.offersFirstCommandChoice(for: request), kind)
                XCTAssertEqual(f.thread.workspaceAccessMode, .askEveryTime)
                f.controller.respond(to: request, approved: false)
                let allowed = await task.value; XCTAssertFalse(allowed)
                requestTask = nil; try await h.close()
            } catch { requestTask?.cancel(); try await h.close(); _ = await requestTask?.value; throw error }
        }
    }
}
#endif

#if DEBUG
extension ToolResultLayoutTests {
    @MainActor
    func testBuild293PlanInTheFeedPreservesReaderSelectedPosition() async throws {
        let h = try await NativeConversationReviewHarness()
        do {
            // Drain the held fixture's initial queued activity publication before overriding its example plan.
            try await h.settle()
            let fixture = h.fixture
            let thread = fixture.thread
            let live = try XCTUnwrap(fixture.assistantMessage)
            let prompt = try XCTUnwrap(thread.sortedMessages.first(where: \.isUser))
            let oldDate = prompt.timestamp.addingTimeInterval(-30)
            h.add("user", "Earlier reader-selected task.", at: oldDate)
            let childID = UUID().uuidString.lowercased()
            let anchor = h.add("tool", "Earlier delegated result for reader navigation.",
                at: oldDate.addingTimeInterval(1))
            anchor.toolName = SubagentToolProvider.toolName
            anchor.toolChildRunIdentifier = childID
            h.add("assistant", "The earlier result remains available in the transcript.",
                at: oldDate.addingTimeInterval(2))
            live.content = (0..<110).map { "Current streamed line \($0)." }.joined(separator: "\n\n")
                + "\n\nCurrent tail marker."
            let record = try XCTUnwrap(thread.runRecords.first { $0.parentRunIdentifier == nil })
            var state = try XCTUnwrap(record.runtimeState)
            state.planningEnabledStorage = true
            state.planCreatedStorage = true
            state.tasks = [
                .init(title: "Inspect the project", status: .done),
                .init(title: "Build the calculator", status: .running),
                .init(title: "Verify the application", status: .pending),
            ]
            record.runtimeState = state
            fixture.controller.publishAgentState(state)
            h.mount()
            try await h.settle()
            XCTAssertEqual(fixture.controller.presentationActivity(for: thread)?.tasks.count, 3)
            // The plan is the feed: its steps stand in the transcript and
            // nothing is docked above the composer.
            XCTAssertNil(h.marker("agent-plan-dock"))
            XCTAssertNotNil(h.marker("feed-plan"))
            XCTAssertNotNil(h.marker("feed-step-2"))

            // The long transcript is larger than the three-row plan or editor.
            // This is the same native transcript locator used by the G2 test.
            let scroll = try XCTUnwrap(h.nativeViews.compactMap { $0 as? NSScrollView }
                .max { ($0.documentView?.bounds.height ?? 0) < ($1.documentView?.bounds.height ?? 0) })
            let document = try XCTUnwrap(scroll.documentView)
            XCTAssertGreaterThan(document.bounds.height, 2800)
            XCTAssertTrue(ConversationTimeline.items(from: thread.sortedMessages, runRecords: thread.runRecords)
                .contains { $0.message === anchor }, "The real navigation request must have a transcript target")

            // Use the actual summary-navigation handler. It selects earlier
            // content and disables auto-follow through explicitMessageRequest.
            // This establishes reader-selected navigation, not wheel delivery.
            NotificationCenter.default.post(name: ChatSummaryTranscriptRequest.notification,
                object: ChatSummaryTranscriptRequest(threadID: thread.id, childIdentifier: childID))
            try await h.settle()
            let distance = max(0, document.bounds.height - scroll.contentView.bounds.height)
            XCTAssertGreaterThan(distance, 1200)
            scroll.contentView.scroll(to: NSPoint(x: document.bounds.minX,
                y: document.bounds.minY + distance * 0.45))
            scroll.reflectScrolledClipView(scroll.contentView)
            try await h.settle()

            func readerTop() -> CGFloat {
                document.isFlipped ? scroll.documentVisibleRect.minY : scroll.documentVisibleRect.maxY
            }
            func gap() -> CGFloat {
                document.isFlipped ? document.bounds.maxY - scroll.documentVisibleRect.maxY
                    : scroll.documentVisibleRect.minY - document.bounds.minY
            }
            var measurements: [[String: Any]] = []
            func measure(_ name: String) {
                measurements.append(["state": name, "readerTop": readerTop(), "tailGap": gap(),
                    "documentHeight": document.bounds.height,
                    "viewportHeight": scroll.contentView.bounds.height])
            }
            let selectedTop = readerTop()
            let selectedDocumentHeight = document.bounds.height
            let collapsedViewportHeight = scroll.contentView.bounds.height
            XCTAssertGreaterThan(gap(), ConversationScrollPolicy.nearBottomThreshold,
                "The reader has selected content away from the live tail")
            measure("collapsed-reading")

            // The run goes on while the reader reads earlier content: a plan
            // update redraws the feed's steps and must leave the reader's
            // place, the document and the viewport as they are.
            state.tasks[1].title = "Build the calculator"
            state.tasks[2].status = .pending
            fixture.controller.publishAgentState(state)
            try await h.settle()
            XCTAssertNil(h.marker("agent-plan-items"))
            XCTAssertEqual(readerTop(), selectedTop, accuracy: 2,
                "A redraw of the plan must preserve the reader's selected document position")
            XCTAssertEqual(document.bounds.height, selectedDocumentHeight, accuracy: 2)
            XCTAssertEqual(scroll.contentView.bounds.height, collapsedViewportHeight, accuracy: 2)
            XCTAssertGreaterThan(gap(), ConversationScrollPolicy.nearBottomThreshold,
                "Viewport repair must not return a reader to the live tail")
            measure("recollapsed-reading")
            if let path = ProcessInfo.processInfo.environment["LLMINI_WORKSPACE_POLISH_OUTPUT"] {
                let output = URL(fileURLWithPath: path)
                try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
                try JSONSerialization.data(withJSONObject: measurements, options: [.prettyPrinted, .sortedKeys])
                    .write(to: output.appendingPathComponent("g8-plan-reader-position.json"))
            }
            try await h.close()
        } catch { try await h.close(); throw error }
    }
}
#endif

#if DEBUG
extension ToolResultLayoutTests {
    /// One Agent run of 700 passes: a twelve-step plan, a short thought and one
    /// or two tool rows a pass, the model's text now and then. Measured twice:
    /// with the run's plan journal (eleven steps closed to one line each) and
    /// as a run saved before the journal existed (all of its work ahead of the
    /// steps, built only where it is on screen).
    @MainActor
    func testPlanFeedSevenHundredPassRunOpensAndScrolls() async throws {
        for journaled in [true, false] {
            let h = try await NativeConversationReviewHarness()
            do {
                await h.fixture.controller.stopAndWait(using: h.fixture.runtime)
                let thread = h.fixture.thread
                let record = try XCTUnwrap(thread.runRecords.first { $0.parentRunIdentifier == nil })
                for message in thread.messages { thread.modelContext!.delete(message) }
                thread.messages = []
                let base = Date(timeIntervalSince1970: 1_700_000_000)
                h.add("user", "Build a native macOS calculator with SwiftUI and tests.", at: base)
                let titles = (1...12).map { "Step \($0) of the calculator" }
                var journal = PlanJournal()
                func plan(current: Int, at date: Date) -> [AgentRuntime.TaskItem] {
                    let tasks = titles.enumerated().map { index, title in
                        AgentRuntime.TaskItem(title: title, status: index < current ? .done : index == current ? .running : .pending)
                    }
                    journal.record(tasks: tasks, toolHistory: [], at: date)
                    return tasks
                }
                var tasks = plan(current: 0, at: base.addingTimeInterval(0.5))
                let run = record.id.uuidString.lowercased()
                for pass in 0..<700 {
                    let date = base.addingTimeInterval(Double(pass) * 10 + 1)
                    if pass > 0, pass % 60 == 0 { tasks = plan(current: min(11, pass / 60), at: date.addingTimeInterval(-0.5)) }
                    let text = pass % 5 == 0 ? "Checked the result of the last change and moving on to the next part. " : ""
                    let assistant = h.add("assistant", "<think>The test still fails in case \(pass). Change the operator handling and run it again.\n</think>\n\n" + text, at: date)
                    assistant.toolRunIdentifier = run; assistant.tokensPerSecond = 5.5; assistant.generationDurationSeconds = 6
                    if pass % 2 == 0 {
                        let edit = h.add("tool", "OK: file updated", at: date.addingTimeInterval(7), path: "Sources/CalcCore/Calculator.swift")
                        edit.toolDiffText = "--- a/Sources/CalcCore/Calculator.swift\n+++ b/Sources/CalcCore/Calculator.swift\n@@ -10,1 +10,2 @@\n-old line\n+new line\n+new line"
                    } else {
                        let command = h.add("tool", "[exit status 1]\nCalculatorTests.swift:\(pass): error: XCTAssertEqual failed", at: date.addingTimeInterval(7))
                        command.toolName = TerminalToolbox.toolName; command.toolSummary = "swift test"
                        command.toolRequestText = "{\"command\":\"swift test\"}"; command.toolRunIdentifier = run
                        command.toolOutcomeKindStorage = AgentRuntime.ToolOutcomeKind.failed.rawValue
                    }
                }
                var state = try XCTUnwrap(record.runtimeState)
                state.planningEnabledStorage = true; state.planCreatedStorage = true; state.tasks = tasks
                record.runtimeState = state
                record.planJournalData = journaled ? journal.encoded : nil
                record.status = .pausedByUser
                XCTAssertEqual(thread.messages.count, 1_401)
                func seconds(_ duration: Duration) -> Double {
                    Double(duration.components.seconds) + Double(duration.components.attoseconds) / 1e18
                }
                func residentBytes() -> Int64 {
                    var info = mach_task_basic_info()
                    var count = mach_msg_type_number_t(MemoryLayout<mach_task_basic_info>.size / MemoryLayout<natural_t>.size)
                    _ = withUnsafeMutablePointer(to: &info) {
                        $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                            task_info(mach_task_self_, task_flavor_t(MACH_TASK_BASIC_INFO), $0, &count)
                        }
                    }
                    return Int64(info.resident_size)
                }
                FeedProbe.seconds = [:]
                let memoryBefore = residentBytes()
                let started = ContinuousClock.now
                h.mount(inspectsGeometry: false)
                try await Task.sleep(for: .milliseconds(50))
                h.host.layoutSubtreeIfNeeded(); h.window.displayIfNeeded()
                let open = seconds(started.duration(to: .now))
                let memory = residentBytes() - memoryBefore
                let feedSeconds = FeedProbe.seconds
                let scroll = try XCTUnwrap(h.nativeViews.compactMap { $0 as? NSScrollView }
                    .max { ($0.documentView?.bounds.height ?? 0) < ($1.documentView?.bounds.height ?? 0) })
                let document = try XCTUnwrap(scroll.documentView)
                var stalls: [Double] = []
                for index in 0..<36 {
                    let start = ContinuousClock.now
                    let y = max(0, document.bounds.height - scroll.contentView.bounds.height) * [0.0, 0.5, 1.0][index % 3]
                    scroll.contentView.scroll(to: .init(x: 0, y: y)); scroll.reflectScrolledClipView(scroll.contentView)
                    h.host.layoutSubtreeIfNeeded(); h.window.displayIfNeeded()
                    let expected = ContinuousClock.now.advanced(by: .milliseconds(50))
                    try await Task.sleep(until: expected, clock: .continuous)
                    stalls.append(max(0, seconds(start.duration(to: .now)) - 0.05))
                }
                let ordered = stalls.sorted(), p99 = ordered[Int(Double(ordered.count - 1) * 0.99)]
                print("PLANFEED_OPEN journaled=\(journaled) passes=700 messages=1401 firstLayout=\(open) residentDelta=\(memory) feed=\(feedSeconds) documentHeight=\(document.bounds.height) scrollP99=\(p99) scrollMax=\(ordered.last!)")
                XCTAssertLessThan(open, 2.0, "A long run must open at once")
                XCTAssertLessThan(p99, 1.0, "Scrolling must service the main queue between native layouts")
                if journaled {
                    // Eleven finished steps are a line each: their work is not built.
                    XCTAssertLessThan(document.bounds.height, 6_000)
                }
                try await h.close()
            } catch { try await h.close(); throw error }
        }
    }
}
#endif
