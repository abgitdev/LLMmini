import AppKit
import Foundation
import Observation
import SwiftUI

/// Classified before launch creates stores or preferences. Pending survives a
/// headless launch; consumption happens before the first visible presentation.
@Observable @MainActor
final class AppIntroduction {
    static let preferenceKey = "introductionStateV1"
    enum State: String { case pending, consumed }
    private(set) var state: State
    private(set) var isPresenting = false
    @ObservationIgnored private let defaults: UserDefaults

    init(defaults: UserDefaults, existingInstallation: Bool) {
        self.defaults = defaults
        if let raw = defaults.string(forKey: Self.preferenceKey) {
            state = State(rawValue: raw) ?? .consumed
            if State(rawValue: raw) == nil { save() }
        } else {
            state = existingInstallation ? .consumed : .pending
            save()
        }
    }
    static func live() -> AppIntroduction {
        let defaults = UserDefaults.standard, fm = FileManager.default
        let identifier = LocalChatStore.directoryName
        let preferences = defaults.persistentDomain(forName: identifier) ?? [:]
        let support = fm.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
        let current = support?.appendingPathComponent(LocalChatStore.directoryName)
        let existing = hasExistingInstallation(preferences: preferences,
            currentDataExists: current.map { fm.fileExists(atPath: $0.path) } == true)
        return AppIntroduction(defaults: defaults, existingInstallation: existing)
    }
    static func hasExistingInstallation(preferences: [String: Any], currentDataExists: Bool) -> Bool {
        preferences.keys.contains { $0 != preferenceKey } || currentDataExists
    }
    private func save() { defaults.set(state.rawValue, forKey: Self.preferenceKey); defaults.synchronize() }
    func claimAutomatic(eligible: Bool) -> Bool {
        guard eligible, state == .pending, !isPresenting else { return false }
        state = .consumed; save(); isPresenting = true; return true
    }
    func claimReplay() -> Bool {
        guard !isPresenting else { return false }
        state = .consumed; save(); isPresenting = true; return true
    }
    func dismissed() { isPresenting = false }
}

struct IntroductionEligibility: Equatable {
    var interactiveWindow = false
    var activeScene = false
    var idle = false
    var unobstructed = false
    var lifecycleEnabled = false
    var testHost = true
    var canPresent: Bool { interactiveWindow && activeScene && idle && unobstructed && lifecycleEnabled && !testHost }
}

private struct AppIntroductionKey: EnvironmentKey { static let defaultValue: AppIntroduction? = nil }
extension EnvironmentValues {
    var appIntroduction: AppIntroduction? {
        get { self[AppIntroductionKey.self] }
        set { self[AppIntroductionKey.self] = newValue }
    }
}

/// Tracks this window, rather than the application's potentially unrelated key
/// panel. Notifications cause reevaluation; no timer, polling or work pause.
@Observable @MainActor
final class IntroductionWindowState {
    private(set) var interactive = false
    private(set) var usable = false
    @ObservationIgnored weak var window: NSWindow?
    @ObservationIgnored private var observers: [NSObjectProtocol] = []
    func attach(_ window: NSWindow?) {
        detach(); self.window = window
        guard let window else { return }
        for name in [NSWindow.didBecomeKeyNotification, NSWindow.didResignKeyNotification, NSWindow.didMiniaturizeNotification,
                     NSWindow.didDeminiaturizeNotification, NSWindow.didChangeOcclusionStateNotification] {
            observers.append(NotificationCenter.default.addObserver(forName: name, object: window, queue: .main) { [weak self] _ in
                MainActor.assumeIsolated { self?.refresh() }
            })
        }
        for name in [NSApplication.didBecomeActiveNotification, NSApplication.didResignActiveNotification] {
            observers.append(NotificationCenter.default.addObserver(forName: name, object: NSApp, queue: .main) { [weak self] _ in
                MainActor.assumeIsolated { self?.refresh() }
            })
        }
        refresh()
    }
    func refresh() {
        usable = window.map { $0.isVisible && !$0.isMiniaturized && NSApp.activationPolicy() == .regular } ?? false
        interactive = window.map { $0.isVisible && $0.isKeyWindow && !$0.isMiniaturized
            && $0.attachedSheet == nil && NSApp.isActive && NSApp.activationPolicy() == .regular } ?? false
    }
    func detach() {
        for observer in observers { NotificationCenter.default.removeObserver(observer) }
        observers.removeAll(); window = nil; interactive = false; usable = false
    }
}

struct IntroductionWindowProbe: NSViewRepresentable {
    let state: IntroductionWindowState
    final class Probe: NSView {
        var state: IntroductionWindowState?
        override func viewDidMoveToWindow() {
            super.viewDidMoveToWindow()
            let window = window
            // View attachment occurs inside a SwiftUI update. Publish once on
            // the next main-queue turn, without delaying presentation by time.
            DispatchQueue.main.async { [weak self] in
                guard let self, self.window === window else { return }; self.state?.attach(window)
            }
        }
    }
    func makeNSView(context: Context) -> Probe { let view = Probe(); view.state = state; return view }
    func updateNSView(_ nsView: Probe, context: Context) {}
    static func dismantleNSView(_ nsView: Probe, coordinator: ()) { nsView.state?.detach(); nsView.state = nil }
}
