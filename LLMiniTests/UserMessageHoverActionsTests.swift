import AppKit
import SwiftUI
import XCTest
@testable import LLMini

/// Copy and Edit under a user prompt are shown while the pointer is inside the
/// prompt's hover region. They hang in the gap below the bubble, so that region
/// must contain the bubble, the gap and both buttons' real frames, or moving the
/// pointer down onto Copy or Edit hides them before they can be clicked.
///
/// Geometry only: no event is synthesised, the window is never key or
/// frontmost, and it sits off every screen.
@MainActor
final class UserMessageHoverActionsTests: XCTestCase {
    private struct Missing: Error, CustomStringConvertible {
        let name: String
        var description: String { "missing geometry surface \(name)" }
    }

    private func render(_ content: String) async throws -> (NSWindow, NSHostingView<AnyView>) {
        let message = StoredMessage(role: "user", content: content)
        let host = NSHostingView(rootView: AnyView(
            VStack(alignment: .leading, spacing: 0) {
                MessageView(message: message, onEdit: {})
                    .background { Color.clear.conversationGeometrySurface("test-user-row") }
                Color.clear.frame(height: 1).conversationGeometrySurface("test-below-row")
                Spacer(minLength: 0)
            }
            .padding(24)
            .frame(width: 640, height: 360)
            .background(LLMiniUI.canvas)
            .environment(\.inspectsConversationGeometry, true)))
        let window = NSWindow(contentRect: .init(x: 0, y: 0, width: 640, height: 360),
            styleMask: [.borderless], backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false
        window.contentView = host
        window.setFrameOrigin(.init(x: (NSScreen.screens.map { $0.frame.maxX }.max() ?? 2000) + 200, y: 100))
        window.orderFrontRegardless()
        for _ in 0..<3 {
            try await Task.sleep(for: .milliseconds(120))
            host.layoutSubtreeIfNeeded()
        }
        return (window, host)
    }

    /// Frames in the host's coordinates, top-down.
    private func frames(_ name: String, in host: NSHostingView<AnyView>) -> [NSRect] {
        var pending: [NSView] = [host], result: [NSRect] = []
        while let view = pending.popLast() {
            if view.identifier?.rawValue == "conversation.geometry." + name,
               view.bounds.width > 0, view.bounds.height > 0 {
                var rect = host.convert(view.bounds, from: view)
                if !host.isFlipped { rect.origin.y = host.bounds.height - rect.maxY }
                result.append(rect)
            }
            pending += view.subviews
        }
        return result
    }

    private func frame(_ name: String, in host: NSHostingView<AnyView>) throws -> NSRect {
        guard let rect = frames(name, in: host).first else { throw Missing(name: name) }
        return rect
    }

    func testHoverRegionContainsCopyAndEditAndTheGapAboveThem() async throws {
        let (window, host) = try await render("Explain how the synthetic calculator rounds decimals.")
        defer { window.orderOut(nil); window.contentView = nil }
        let bubble = try frame("user", in: host)
        let copy = try frame("user-message-copy", in: host)
        let edit = try frame("edit-message", in: host)
        // The view that owns the prompt's `onHover`. Before this change that was the
        // row's own layout box, which this test measures from outside.
        let measured = frames("user-hover-region", in: host)
        XCTAssertEqual(measured.count, 1, "The prompt's hover region must be one measurable surface")
        let hoverRegion = try measured.first ?? frame("test-user-row", in: host)

        func assertContains(_ rect: NSRect, _ label: String, file: StaticString = #filePath, line: UInt = #line) {
            XCTAssertTrue(hoverRegion.insetBy(dx: -0.5, dy: -0.5).contains(rect),
                "The hover region \(hoverRegion) must contain \(label) \(rect)", file: file, line: line)
        }
        assertContains(bubble, "the prompt")
        assertContains(copy, "Copy")
        assertContains(edit, "Edit")
        // The strip the pointer crosses between the bubble and the buttons.
        let gap = NSRect(x: copy.minX, y: bubble.maxY, width: edit.maxX - copy.minX,
            height: max(0, copy.minY - bubble.maxY))
        assertContains(gap, "the gap between the prompt and the buttons")
    }

    /// The fix must not move anything: the buttons still hang below the row's
    /// layout box, which ends where it did before this change.
    func testCopyAndEditStillHangInTheGapBelowThePrompt() async throws {
        let (window, host) = try await render("Explain how the synthetic calculator rounds decimals.")
        defer { window.orderOut(nil); window.contentView = nil }
        let bubble = try frame("user", in: host)
        let copy = try frame("user-message-copy", in: host)
        let edit = try frame("edit-message", in: host)
        let row = try frame("test-user-row", in: host)
        let below = try frame("test-below-row", in: host)
        XCTAssertEqual(copy.size, NSSize(width: 26, height: 24))
        XCTAssertEqual(edit.size, NSSize(width: 26, height: 24))
        XCTAssertEqual(copy.minY, bubble.maxY + LLMiniUI.Space.sm - 4, accuracy: 0.5,
            "The buttons start just under the prompt")
        // Measured before this change: the buttons' bottom is 20 pt below the row's box.
        XCTAssertEqual(copy.maxY - 20, row.maxY, accuracy: 0.5,
            "The row's layout box ends where it did, above the buttons' bottom")
        XCTAssertEqual(below.minY, row.maxY, accuracy: 0.5, "The next item in the feed starts where it did")
        XCTAssertEqual(edit.minX, copy.maxX + LLMiniUI.Space.xxs, accuracy: 0.5)
        XCTAssertEqual(edit.maxX, row.maxX, accuracy: 0.5, "The buttons stay at the trailing edge")
    }
}
