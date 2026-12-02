import AppKit
import Darwin
import SwiftUI

/// The words of the final notice, resolved while the app's bundle is still in
/// place: the helper reads them from that bundle before it moves it.
struct UninstallNoticeModel: Equatable, Sendable {
    struct Row: Equatable, Sendable {
        let name: String
        let reason: String
        let path: String
    }
    let title: String
    let lines: [String]
    let rows: [Row]
    let primary: String?
    let done: String
    let opensPrivacy: Bool

    enum Failure: Equatable, Sendable {
        /// The plan could not be read or names another process.
        case unreadable
        /// The app or its crash reaper did not exit in time.
        case stillRunning
        /// The safety check refused the plan at this path.
        case refused(String)
    }

    /// Nothing on disk was removed. The secrets, which the app removes itself
    /// just before it quits, are named when a plan says so; the settings only
    /// when their file is really gone.
    static func notRemoved(_ failure: Failure, plan: UninstallPlan?, bundle: Bundle) -> UninstallNoticeModel {
        var lines: [String]
        switch failure {
        case .unreadable: lines = [String(localized: "The uninstall plan could not be used, so nothing was removed.", bundle: bundle)]
        case .stillRunning: lines = [String(localized: "LLMmini did not finish quitting, so its files were not removed.", bundle: bundle)]
        case .refused(let path): lines = [String(localized: "The safety check stopped at \(path), so its files were not removed.", bundle: bundle)]
        }
        if let plan {
            let preferences = plan.home + "/Library/Preferences", domain = plan.bundleIdentifier
            let settingsGone = UninstallFileIdentity.read(preferences + "/" + domain + ".plist") == nil
                && !UninstallRemover.childNames(preferences + "/ByHost").contains { UninstallPlan.isByHostFile($0, of: domain) }
            switch (settingsGone, plan.removesSharedSecrets) {
            case (true, true): lines.append(String(localized: "Its settings and Keychain secrets were deleted.", bundle: bundle))
            case (true, false): lines.append(String(localized: "Its settings were deleted.", bundle: bundle))
            case (false, true): lines.append(String(localized: "Its Keychain secrets were deleted.", bundle: bundle))
            case (false, false): break
            }
        }
        return .init(title: String(localized: "LLMmini was not removed", bundle: bundle), lines: lines, rows: [],
            primary: nil, done: String(localized: "Done", bundle: bundle), opensPrivacy: false)
    }

    static func make(outcome: UninstallOutcome, plan: UninstallPlan, bundle: Bundle = .main) -> UninstallNoticeModel {
        if let refused = outcome.refused { return notRemoved(.refused(refused.path), plan: plan, bundle: bundle) }
        let rows = Self.rows(outcome.kept, plan: plan, bundle: bundle)
        let done = String(localized: "Done", bundle: bundle)
        if rows.isEmpty {
            let size = ByteCountFormatter.string(fromByteCount: outcome.trashedBytes, countStyle: .file)
            return .init(title: String(localized: "LLMmini is removed", bundle: bundle),
                lines: [String(localized: "Its files are in the Trash. Empty the Trash to free \(size).", bundle: bundle),
                        String(localized: "Permissions stay in System Settings until you remove them.", bundle: bundle)],
                rows: [], primary: String(localized: "Open Privacy & Security", bundle: bundle), done: done, opensPrivacy: true)
        }
        return .init(title: String(localized: "LLMmini is removed, except \(rows.count) items", bundle: bundle),
            lines: [], rows: rows, primary: String(localized: "Show in Finder", bundle: bundle), done: done, opensPrivacy: false)
    }

    /// Reads every string once, so the bundle's tables are loaded before the
    /// bundle itself is moved.
    static func preload(plan: UninstallPlan, bundle: Bundle) {
        let reasons: [UninstallKeepReason] = [.inUse, .needsAdministrator, .noTrash, .changed, .notConnected, .openNow, .couldNotMove]
        _ = make(outcome: .init(), plan: plan, bundle: bundle)
        for failure in [Failure.unreadable, .stillRunning, .refused("")] { _ = notRemoved(failure, plan: plan, bundle: bundle) }
        _ = make(outcome: .init(kept: reasons.map { .init(path: plan.bundlePath, group: .app, reason: $0) }), plan: plan, bundle: bundle)
    }

    static func rows(_ kept: [UninstallKeptItem], plan: UninstallPlan, bundle: Bundle) -> [Row] {
        var rows: [Row] = []
        var modelFolders: Set<String> = []
        for item in kept {
            let name: String
            var path = item.path
            if item.group == .models {
                let folder = plan.items.first { $0.path == item.path }?.root ?? item.path
                guard modelFolders.insert(folder + item.reason.rawValue).inserted else { continue }
                name = String(localized: "Models in \(folder)", bundle: bundle)
                path = folder
            } else {
                name = (item.path as NSString).lastPathComponent
            }
            var reason = Self.reason(item.reason, bundle: bundle)
            if item.path == plan.bundlePath, item.reason != .changed {
                reason += " " + String(localized: "Drag it to the Trash in Finder.", bundle: bundle)
            }
            rows.append(.init(name: name, reason: reason, path: path))
        }
        return rows
    }

    static func reason(_ reason: UninstallKeepReason, bundle: Bundle) -> String {
        switch reason {
        case .inUse: String(localized: "In use by another program.", bundle: bundle)
        case .needsAdministrator: String(localized: "Moving it needs an administrator.", bundle: bundle)
        case .noTrash: String(localized: "This disk has no Trash. Nothing was deleted.", bundle: bundle)
        case .changed: String(localized: "It changed after the check, so it was left alone.", bundle: bundle)
        case .notConnected: String(localized: "Disk not connected. Stays.", bundle: bundle)
        case .openNow: String(localized: "Open now. Stays.", bundle: bundle)
        case .couldNotMove: String(localized: "It could not be moved. Nothing was deleted.", bundle: bundle)
        }
    }
}

/// A closed eye: the app's character says goodbye without words.
struct UninstallClosedEye: View {
    var body: some View {
        Canvas { context, size in
            let w = size.width, h = size.height
            var lid = Path()
            lid.move(to: CGPoint(x: w * 0.12, y: h * 0.42))
            lid.addQuadCurve(to: CGPoint(x: w * 0.88, y: h * 0.42), control: CGPoint(x: w * 0.5, y: h * 0.82))
            var lashes = Path()
            for (x, dx) in [(0.3, -0.06), (0.5, 0.0), (0.7, 0.06)] {
                let base = CGPoint(x: w * x, y: h * 0.42 + h * 0.2 * (1 - abs(x - 0.5) * 2.2))
                lashes.move(to: base)
                lashes.addLine(to: CGPoint(x: base.x + w * dx, y: base.y + h * 0.16))
            }
            let style = StrokeStyle(lineWidth: max(2, w * 0.06), lineCap: .round, lineJoin: .round)
            context.stroke(lid, with: .color(.secondary), style: style)
            context.stroke(lashes, with: .color(.secondary), style: style)
        }
        .frame(width: 44, height: 30)
        .accessibilityHidden(true)
    }
}

/// The one way the helper ends. Done and a Quit sent from outside (the Dock's
/// menu, a logout), which AppKit hands to the delegate, both clear the
/// helper's own traces first. A Quit that comes while the helper is still
/// working waits for the work, never cuts it short, and then ends the helper
/// without a notice.
@MainActor final class UninstallNoticeEnding: NSObject, NSApplicationDelegate {
    var remover: UninstallRemover = .live()
    var own: UninstallHelperSelf? = .live()
    var exit: (Int32) -> Void = { Darwin.exit($0) }
    var now: () -> Date = Date.init
    /// The plan the remover carried out, if it did, and when that run ended.
    private(set) var carriedOut: UninstallPlan?
    private(set) var ranAt: Date?
    /// Set when the work is done.
    private(set) var code: Int32?
    private(set) var quitPending = false

    func ran(_ plan: UninstallPlan) {
        carriedOut = plan
        ranAt = now()
    }

    /// True when the notice should be shown; false when a Quit came during
    /// the work, which ends the helper now.
    func workEnded(code: Int32) -> Bool {
        self.code = code
        guard quitPending else { return true }
        end()
        return false
    }

    func end() {
        guard let code else { return }
        remover.finish(carriedOut, ranAt: ranAt, own: own)
        exit(code)
    }

    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        guard code != nil else {
            quitPending = true
            return .terminateLater
        }
        end()
        return .terminateCancel
    }
}

struct UninstallNoticeView: View {
    let model: UninstallNoticeModel
    var primary: () -> Void = {}
    var done: () -> Void = {}

    /// The notice's window. The helper has no Dock tile and no menu, so the
    /// panel stays on screen when another app is active, floats above ordinary
    /// windows on every Space, and takes a click without the helper becoming
    /// the active app.
    static func panel(_ view: UninstallNoticeView) -> NSPanel {
        let panel = NSPanel(contentRect: .zero, styleMask: [.titled, .fullSizeContentView, .nonactivatingPanel],
                            backing: .buffered, defer: false)
        panel.titleVisibility = .hidden
        panel.titlebarAppearsTransparent = true
        panel.isReleasedWhenClosed = false
        panel.hidesOnDeactivate = false
        // Another app's Hide Others must not put the helper's only window away.
        panel.canHide = false
        panel.level = .floating
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
        panel.contentView = NSHostingView(rootView: view)
        panel.setContentSize(panel.contentView?.fittingSize ?? .init(width: 340, height: 200))
        return panel
    }

    var body: some View {
        VStack(spacing: 6) {
            UninstallClosedEye().padding(.bottom, 4)
            Text(model.title)
                .font(.system(size: 14, weight: .semibold))
                .multilineTextAlignment(.center)
            ForEach(model.lines, id: \.self) { line in
                Text(line)
                    .font(.system(size: 12))
                    .foregroundStyle(.secondary)
                    .multilineTextAlignment(.center)
                    .fixedSize(horizontal: false, vertical: true)
            }
            if !model.rows.isEmpty {
                VStack(alignment: .leading, spacing: 8) {
                    ForEach(model.rows, id: \.path) { row in
                        VStack(alignment: .leading, spacing: 1) {
                            Text(row.name).font(.system(size: 12, weight: .medium)).lineLimit(2)
                            Text(row.reason).font(.system(size: 11)).foregroundStyle(.secondary)
                                .fixedSize(horizontal: false, vertical: true)
                        }
                        .frame(maxWidth: .infinity, alignment: .leading)
                    }
                }
                .padding(.horizontal, 10).padding(.vertical, 8)
                .background(RoundedRectangle(cornerRadius: 8).fill(Color.primary.opacity(0.05)))
                .padding(.top, 4)
            }
            HStack(spacing: 8) {
                if let title = model.primary { Button(title, action: primary) }
                Button(model.done, action: done).keyboardShortcut(.defaultAction)
            }
            .padding(.top, 10)
        }
        .padding(.horizontal, 20).padding(.top, 22).padding(.bottom, 16)
        .frame(width: 340)
    }
}
