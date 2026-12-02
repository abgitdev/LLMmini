import AppKit
import SwiftUI

/// Sheets that LLMmini closes by itself before it quits.
///
/// AppKit ignores `terminate` while any window has a sheet attached: the
/// delegate is not asked and nothing is reported. So a quit request first
/// closes the sheets registered here, waits until they are gone, and only then
/// calls `terminate`. A sheet that is not registered stays as it is, the quit
/// is not attempted, and the user is told.
///
/// Only a sheet that shows or navigates may register, and its `close` must be
/// exactly what its own Done button does. A sheet that asks the user something,
/// holds text they are still typing or owns work in progress does not register
/// (or registers with `when: false` for as long as that lasts), so nothing is
/// answered or thrown away on the user's behalf. Closing goes through the
/// view's own state, never `NSWindow.endSheet` behind SwiftUI's back, so a
/// quit the user then cancels finds SwiftUI and AppKit in agreement.
@MainActor
final class QuitClosableSheets {
    static let shared = QuitClosableSheets()

    @MainActor
    final class Registration {
        fileprivate var close: @MainActor () -> Void
        fileprivate var isEnabled: Bool
        fileprivate weak var window: NSWindow?

        fileprivate init(window: NSWindow?, isEnabled: Bool, close: @escaping @MainActor () -> Void) {
            self.window = window
            self.isEnabled = isEnabled
            self.close = close
        }
    }

    /// A sheet that was asked to close, with the window it was attached to.
    @MainActor
    struct Closing {
        fileprivate weak var window: NSWindow?
        fileprivate weak var parent: NSWindow?

        /// AppKit has taken the sheet off its window, animation included.
        var isClosed: Bool {
            guard let window else { return true }
            if window.isVisible || window.sheetParent != nil { return false }
            guard let parent else { return true }
            return parent.attachedSheet !== window && !parent.sheets.contains { $0 === window }
        }
    }

    private var registrations: [Registration] = []

    /// For a sheet that is not a SwiftUI view, such as an alert of the quit
    /// path itself. Views use `closesForQuitRequest`.
    func register(window: NSWindow?, isEnabled: Bool = true,
                  close: @escaping @MainActor () -> Void) -> Registration {
        let registration = Registration(window: window, isEnabled: isEnabled, close: close)
        registrations.append(registration)
        return registration
    }

    func unregister(_ registration: Registration) {
        registrations.removeAll { $0 === registration }
    }

    private func mayClose(_ sheet: NSWindow) -> Bool {
        registrations.contains { $0.isEnabled && $0.window === sheet }
    }

    /// Registered content that is the top sheet of its window: the one
    /// attached to it, with nothing of its own open on top. A registered
    /// sheet that itself shows a sheet, an alert or a confirmation is in the
    /// middle of a question and stays. So does one with another sheet above it
    /// on the same window, as the model library has while "Load … beyond the
    /// memory budget?" is asked: closing it would take the sheet away from
    /// under a question that is still open.
    ///
    /// Whether the sheet is visible does not matter: on a minimized window or
    /// in a hidden app it is attached all the same, and AppKit ignores
    /// `terminate` all the same.
    private var presented: [Registration] {
        registrations.filter { registration in
            guard registration.isEnabled, let window = registration.window,
                  let parent = window.sheetParent, parent.attachedSheet === window else { return false }
            return window.attachedSheet == nil && window.sheets.isEmpty
        }
    }

    var hasPresentedSheet: Bool { !presented.isEmpty }

    /// Asks each of them to close. One layer at a time: a registered sheet
    /// under another one is closed by the next call, once the upper has gone.
    func closePresented() -> [Closing] {
        presented.compactMap { registration in
            guard let window = registration.window else { return nil }
            let closing = Closing(window: window, parent: window.sheetParent)
            registration.close()
            return closing
        }
    }

    static func areClosed(_ closing: [Closing]) -> Bool {
        closing.allSatisfy { $0.isClosed }
    }

    /// What stands between a quit request and `terminate`.
    enum Attached: Equatable {
        /// No window shows or holds a sheet: AppKit puts `terminate` to the delegate.
        case nothing
        /// Only sheets LLMmini may close: one that is still leaving the
        /// screen, or one that waits under an alert to be shown again.
        case closable
        /// A sheet LLMmini may not close.
        case kept
    }

    /// Every sheet of these windows, shown, waiting or leaving, and the sheets
    /// of those sheets.
    func attached(in windows: [NSWindow]) -> Attached {
        var sheets: [NSWindow] = []
        var pending = windows
        var seen = Set<ObjectIdentifier>()
        while let window = pending.popLast() {
            guard seen.insert(ObjectIdentifier(window)).inserted else { continue }
            if window.sheetParent != nil, window.isVisible { sheets.append(window) }
            let own = window.sheets + [window.attachedSheet].compactMap { $0 }
            sheets.append(contentsOf: own)
            pending.append(contentsOf: own)
        }
        guard !sheets.isEmpty else { return .nothing }
        return sheets.allSatisfy { mayClose($0) } ? .closable : .kept
    }
}

extension View {
    /// Lets a quit request close this sheet. Apply it to the content of the
    /// sheet where it is presented, not inside a view that is also shown
    /// embedded. Pass `when: false` for as long as the sheet has work in
    /// progress that closing would abort. See `QuitClosableSheets` for what
    /// may register and what `close` has to be.
    func closesForQuitRequest(when mayClose: Bool = true,
                              _ close: @escaping @MainActor () -> Void) -> some View {
        background(QuitClosableSheetProbe(mayClose: mayClose, close: close)
            .frame(width: 0, height: 0)
            .allowsHitTesting(false)
            .accessibilityHidden(true))
    }
}

/// Knows the window its content is in, which is how the quit path tells a
/// sheet from the same view shown any other way.
private struct QuitClosableSheetProbe: NSViewRepresentable {
    let mayClose: Bool
    let close: @MainActor () -> Void

    func makeNSView(context: Context) -> Probe {
        let probe = Probe()
        probe.set(mayClose: mayClose, close: close)
        return probe
    }

    // Each update brings the closure and the condition of the latest view value.
    func updateNSView(_ probe: Probe, context: Context) { probe.set(mayClose: mayClose, close: close) }

    static func dismantleNSView(_ probe: Probe, coordinator: ()) { probe.detach() }

    final class Probe: NSView {
        private var mayClose = true
        private var close: @MainActor () -> Void = {}
        private var registration: QuitClosableSheets.Registration?

        func set(mayClose: Bool, close: @escaping @MainActor () -> Void) {
            self.mayClose = mayClose
            self.close = close
            registration?.isEnabled = mayClose
            registration?.close = close
        }

        override func viewDidMoveToWindow() {
            super.viewDidMoveToWindow()
            detach()
            if let window {
                registration = QuitClosableSheets.shared.register(window: window, isEnabled: mayClose, close: close)
            }
        }

        func detach() {
            if let registration { QuitClosableSheets.shared.unregister(registration) }
            registration = nil
        }
    }
}
