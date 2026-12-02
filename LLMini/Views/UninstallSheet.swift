import AppKit
import SwiftUI

/// Settings › Privacy, last: one quiet red button that opens the sheet.
struct UninstallSettingsSection: View {
    /// Why the button is off now (an update or an erase in progress), if it is.
    var blockReason: String?
    /// What happened to the last attempt, if it did not go ahead.
    var message: String?
    var open: () -> Void

    static func invalidPlanMessage(_ error: UninstallPlanError) -> String {
        String(localized: "Uninstall did not start: \(error.path) cannot be removed safely. Nothing was removed.")
    }

    static func blockReason(updating: Bool, erasingChats: Bool) -> String? {
        if updating { return String(localized: "Wait until the update is installed.") }
        if erasingChats { return String(localized: "Wait until the chats are erased.") }
        return nil
    }

    var body: some View {
        LLMiniSheetSection(title: String(localized: "Uninstall")) {
            VStack(alignment: .leading, spacing: LLMiniUI.Space.two) {
                LLMiniSheetRow(title: String(localized: "Remove LLMmini from this Mac"),
                    subtitle: String(localized: "The app and its data go to the Trash. Your projects stay.")) {
                    LLMiniSecondaryButton(title: String(localized: "Uninstall LLMmini…"), isDestructive: true, action: open)
                        .disabled(blockReason != nil)
                        .opacity(blockReason == nil ? 1 : 0.5)
                        .accessibilityIdentifier("settings.uninstall")
                }
                if let line = blockReason ?? message {
                    Text(line)
                        .font(LLMiniType.caption)
                        .foregroundStyle(LLMiniUI.textSecondary)
                        .fixedSize(horizontal: false, vertical: true)
                        .accessibilityIdentifier("settings.uninstallStatus")
                }
            }
        }
    }
}

/// The confirmation: the list is the confirmation. No tick per row, no typing;
/// Return does nothing, Escape cancels.
struct UninstallSheetContent: View {
    let scan: UninstallScan?
    @Binding var models: Bool
    @Binding var projects: Bool
    @Binding var otherBuilds: Bool
    var workRunning = false
    /// Why the last Uninstall did not start, shown in the sheet.
    var problem: String?
    var cancel: () -> Void = {}
    var uninstall: () -> Void = {}
    var openPrivacy: () -> Void = { UninstallSheetContent.openPrivacySettings() }

    static func openPrivacySettings() {
        if let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy") { NSWorkspace.shared.open(url) }
    }

    private func size(_ bytes: Int64) -> String { ByteCountFormatter.string(fromByteCount: bytes, countStyle: .file) }

    private struct Line: Identifiable {
        let id: UninstallGroup
        let title: String
        var subtitle: String?
    }

    private var lines: [Line] {
        var lines: [Line] = [
            .init(id: .chats, title: String(localized: "Chats, memory and personas")),
            .init(id: .skills, title: String(localized: "Skills"),
                  subtitle: scan?.skillsNotConnected == nil ? nil : String(localized: "The skills folder is on a disk that is not connected. It stays.")),
            .init(id: .settings, title: String(localized: "Settings")),
            .init(id: .mcp, title: String(localized: "MCP servers and their secrets")),
            .init(id: .engine, title: String(localized: "Python engine")),
            .init(id: .diagnostics, title: String(localized: "Diagnostics and caches")),
        ]
        if let scan, !scan.sharedRemovable(otherBuilds: otherBuilds) {
            lines[3].subtitle = String(localized: "Kept for the other LLMmini build")
        }
        lines.append(.init(id: .app, title: String(localized: "LLMmini app"),
            subtitle: String(localized: "Including the previous version kept after an update")))
        return lines
    }

    var body: some View {
        VStack(spacing: 0) {
            LLMiniSheetHeader(title: String(localized: "Uninstall LLMmini?"))
            ScrollView {
                VStack(alignment: .leading, spacing: 0) {
                    Text("LLMmini quits, then moves these to the Trash:")
                        .font(LLMiniType.body)
                        .foregroundStyle(LLMiniUI.textPrimary)
                        .padding(.bottom, 10)
                    list
                    if hasOptions {
                        label(String(localized: "Also remove"))
                        options
                    }
                    label(String(localized: "Stays on this Mac"))
                    stays
                    notes
                }
                .padding(.horizontal, 16).padding(.top, 16).padding(.bottom, 12)
            }
            LLMiniSheetFooter(note: Self.footerNote(sharedRemovable: scan?.sharedRemovable(otherBuilds: otherBuilds) ?? true)) {
                LLMiniSecondaryButton(title: String(localized: "Cancel"), action: cancel)
                    .keyboardShortcut(.cancelAction)
                Button(action: uninstall) {
                    Text("Uninstall")
                        .font(LLMiniType.controlStrong)
                        .foregroundStyle(LLMiniUI.raised)
                        .fixedSize()
                        .padding(.horizontal, 12)
                        .frame(height: 24)
                        .background(RoundedRectangle(cornerRadius: LLMiniUI.Radius.sm, style: .continuous).fill(LLMiniUI.critical))
                }
                .buttonStyle(.plain)
                .disabled(scan == nil || blockReason != nil)
                .accessibilityIdentifier("uninstall.confirm")
            }
        }
        .frame(width: 500)
        .background(LLMiniUI.canvas)
    }

    /// Why Uninstall cannot go ahead with this scan, if it cannot.
    var blockReason: String? {
        scan?.sameBuildOpen == true ? String(localized: "Another copy of LLMmini is open. Quit it, then uninstall.") : nil
    }

    /// Always shown: what is deleted rather than moved to the Trash.
    static func footerNote(sharedRemovable: Bool) -> String {
        sharedRemovable ? String(localized: "Caches, settings and Keychain secrets are deleted. Everything else goes to the Trash.")
            : String(localized: "Caches and settings are deleted. Everything else goes to the Trash.")
    }

    /// The notes that depend on the choices, each on its own line above the footer.
    private var notes: some View {
        VStack(alignment: .leading, spacing: 4) {
            if workRunning { Text("Running work stops first.") }
            if models { Text("Models on an external disk go to that disk’s Trash.") }
            if let problem = problem ?? blockReason {
                Text(problem).foregroundStyle(LLMiniUI.critical).accessibilityIdentifier("uninstall.problem")
            }
        }
        .font(LLMiniType.caption)
        .foregroundStyle(LLMiniUI.textSecondary)
        .fixedSize(horizontal: false, vertical: true)
        .padding(.top, 12)
    }

    private func label(_ text: String) -> some View {
        Text(text.uppercased())
            .font(LLMiniType.sectionLabel)
            .foregroundStyle(LLMiniUI.textSecondary)
            .padding(.top, 16).padding(.bottom, 8)
    }

    private func sizeText(_ bytes: Int64?) -> some View {
        Group {
            if let bytes { Text(size(bytes)) } else { ProgressView().controlSize(.mini) }
        }
        .font(LLMiniType.metric)
        .foregroundStyle(LLMiniUI.textSecondary)
    }

    private var list: some View {
        VStack(spacing: 0) {
            ForEach(Array(lines.enumerated()), id: \.element.id) { index, line in
                row(line.title, subtitle: line.subtitle, bytes: scan?.removedBytes(line.id, otherBuilds: otherBuilds, models: models), divider: index > 0)
            }
            row(String(localized: "In all"), subtitle: nil,
                bytes: scan?.total(models: models, projects: projects, otherBuilds: otherBuilds), divider: true, total: true)
        }
        .background(RoundedRectangle(cornerRadius: 10).fill(LLMiniUI.raised))
        .overlay(RoundedRectangle(cornerRadius: 10).stroke(LLMiniUI.divider))
        .clipShape(RoundedRectangle(cornerRadius: 10))
    }

    private func row(_ title: String, subtitle: String?, bytes: Int64?, divider: Bool, total: Bool = false) -> some View {
        HStack(alignment: .firstTextBaseline, spacing: 12) {
            VStack(alignment: .leading, spacing: 1) {
                Text(title).font(LLMiniType.body).foregroundStyle(total ? LLMiniUI.textSecondary : LLMiniUI.textPrimary)
                if let subtitle { Text(subtitle).font(LLMiniType.micro).foregroundStyle(LLMiniUI.textMuted) }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            sizeText(bytes)
        }
        .padding(.horizontal, 12).padding(.vertical, 8)
        .background(total ? LLMiniUI.well : Color.clear)
        .overlay(alignment: .top) { if divider { Rectangle().fill(LLMiniUI.divider).frame(height: 1) } }
    }

    private var modelFolderCount: Int { scan?.modelFolders.count ?? 0 }

    /// Names the builds the line covers, and the open ones that stay.
    private func otherBuildsSubtitle(_ scan: UninstallScan) -> String {
        var parts: [String] = []
        if !scan.otherBuildIDs.isEmpty {
            parts.append(String(localized: "Developer and test builds on this Mac: \(scan.otherBuildIDs.joined(separator: ", "))"))
        }
        if !scan.otherBuildsOpen.isEmpty {
            parts.append(String(localized: "Open now, so it stays with the shared MCP servers: \(scan.otherBuildsOpen.joined(separator: ", "))"))
        }
        return parts.joined(separator: "\n")
    }

    /// An option is offered only when it has something to remove.
    var offersOtherBuilds: Bool { scan.map { $0.has(.otherBuilds) || !$0.otherBuildsOpen.isEmpty } ?? false }
    var offersModels: Bool { modelFolderCount > 0 }
    var offersProjects: Bool { (scan?.projectCount ?? 0) > 0 }
    private var hasOptions: Bool { offersOtherBuilds || offersModels || offersProjects }

    private var options: some View {
        VStack(spacing: 0) {
            if let scan, offersOtherBuilds {
                check(isOn: $otherBuilds, enabled: scan.has(.otherBuilds), title: String(localized: "Other LLMmini builds"),
                    subtitle: otherBuildsSubtitle(scan), bytes: scan.removedBytes(.otherBuilds, models: models), id: "uninstall.otherBuilds") { EmptyView() }
            }
            if offersModels {
                if offersOtherBuilds { Rectangle().fill(LLMiniUI.divider).frame(height: 1) }
                check(isOn: $models, enabled: true, title: String(localized: "Models"),
                    subtitle: String(localized: "Each model folder in the \(modelFolderCount) folders you added goes to the Trash whole, with everything in it. Other apps may use them."),
                    bytes: scan?.bytes(.models), id: "uninstall.models") {
                    if models, let folders = scan?.modelFolders, !folders.isEmpty { folderList(folders) }
                }
            }
            if offersProjects {
                check(isOn: $projects, enabled: true, title: String(localized: "Build files in your projects"),
                    subtitle: String(localized: "Build output and logs LLMmini made in \(scan?.projectCount ?? 0) projects. Your code stays."),
                    bytes: scan?.bytes(.projectBuildFiles), id: "uninstall.projects", divider: offersOtherBuilds || offersModels) { EmptyView() }
            }
        }
        .background(RoundedRectangle(cornerRadius: 10).fill(LLMiniUI.raised))
        .overlay(RoundedRectangle(cornerRadius: 10).stroke(LLMiniUI.divider))
        .clipShape(RoundedRectangle(cornerRadius: 10))
    }

    private func check(isOn: Binding<Bool>, enabled: Bool, title: String, subtitle: String, bytes: Int64?, id: String,
                       divider: Bool = false, @ViewBuilder detail: () -> some View) -> some View {
        HStack(alignment: .top, spacing: 10) {
            Toggle(title, isOn: isOn)
                .labelsHidden()
                .toggleStyle(.checkbox)
                .disabled(!enabled)
                .accessibilityIdentifier(id)
            VStack(alignment: .leading, spacing: 1) {
                Text(title).font(LLMiniType.control).foregroundStyle(LLMiniUI.textPrimary)
                Text(subtitle).font(LLMiniType.micro).foregroundStyle(LLMiniUI.textMuted).fixedSize(horizontal: false, vertical: true)
                detail()
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            sizeText(bytes)
        }
        .padding(.horizontal, 12).padding(.vertical, 9)
        .overlay(alignment: .top) { if divider { Rectangle().fill(LLMiniUI.divider).frame(height: 1) } }
    }

    private func folderList(_ folders: [UninstallModelFolder]) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            ForEach(folders) { folder in
                HStack(alignment: .firstTextBaseline, spacing: 10) {
                    Text((folder.path as NSString).abbreviatingWithTildeInPath)
                        .font(LLMiniType.monoSmall)
                        .foregroundStyle(folder.status == .notConnected ? LLMiniUI.inkFaint : LLMiniUI.textSecondary)
                        .lineLimit(1).truncationMode(.middle)
                        .frame(maxWidth: .infinity, alignment: .leading)
                    if let owner = folder.sharedWith {
                        Text("Also used by \(owner)")
                            .font(LLMiniType.micro)
                            .foregroundStyle(LLMiniUI.warning)
                            .padding(.horizontal, 5)
                            .background(RoundedRectangle(cornerRadius: 4).fill(LLMiniUI.warnSoft))
                    }
                    if folder.status == .notConnected {
                        Text("Disk not connected. Stays.").font(LLMiniType.micro).foregroundStyle(LLMiniUI.inkFaint)
                    } else {
                        Text(size(folder.bytes)).font(LLMiniType.metric).foregroundStyle(LLMiniUI.textSecondary)
                    }
                }
            }
        }
        .padding(.top, 6)
    }

    private var stays: some View {
        VStack(alignment: .leading, spacing: 6) {
            bullet(Text("Your project folders and the files models made in them."))
            ForEach(scan?.skillsFolders ?? [], id: \.self) { folder in
                bullet(Text("Your skills folder: \((folder as NSString).abbreviatingWithTildeInPath)"))
            }
            let places = (scan?.projectsNotConnected.count ?? 0) + (scan?.stays.count ?? 0)
            if places > Self.placesShownWhole {
                ScrollView { placeLines }.frame(height: 96)
            } else {
                placeLines
            }
            // The link sits beside the line when both fit, else on its own line below.
            ViewThatFits(in: .horizontal) {
                HStack(alignment: .firstTextBaseline, spacing: 8) {
                    bullet(Text("Permissions in System Settings → Privacy & Security.")).fixedSize()
                    privacyLink.fixedSize()
                }
                VStack(alignment: .leading, spacing: 4) {
                    bullet(Text("Permissions in System Settings → Privacy & Security."))
                    privacyLink.padding(.leading, 13)
                }
            }
        }
    }

    private var privacyLink: some View {
        Button(String(localized: "Open Privacy & Security"), action: openPrivacy)
            .buttonStyle(QuietLinkButtonStyle())
            .font(LLMiniType.caption)
    }

    /// Past this many, the places that stay scroll inside a short list.
    static let placesShownWhole = 4

    private var placeLines: some View {
        VStack(alignment: .leading, spacing: 6) {
            ForEach(scan?.projectsNotConnected ?? [], id: \.self) { path in
                bullet(Text("Not connected, stays: \((path as NSString).abbreviatingWithTildeInPath)"))
            }
            ForEach(scan?.stays ?? [], id: \.self) { path in
                bullet(Text("Left as it is: \((path as NSString).abbreviatingWithTildeInPath)"))
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private func bullet(_ text: Text) -> some View {
        HStack(alignment: .firstTextBaseline, spacing: 8) {
            Circle().fill(LLMiniUI.inkFaint).frame(width: 5, height: 5).offset(y: -2)
            text.font(LLMiniType.caption).foregroundStyle(LLMiniUI.textSecondary).fixedSize(horizontal: false, vertical: true)
        }
    }
}

/// The sheet as Settings shows it: a fresh scan in the background each time.
struct UninstallSheet: View {
    let environment: @MainActor () -> UninstallEnvironment
    var workRunning: Bool
    var cancel: () -> Void
    /// Returns why the uninstall did not start, or nil once it has.
    var uninstall: (UninstallScan, _ models: Bool, _ projects: Bool, _ otherBuilds: Bool) -> String?
    @State private var scan: UninstallScan?
    @State private var models = false
    @State private var projects = false
    @State private var otherBuilds = true
    @State private var problem: String?

    var body: some View {
        UninstallSheetContent(scan: scan, models: $models, projects: $projects, otherBuilds: $otherBuilds,
            workRunning: workRunning, problem: problem,
            cancel: cancel, uninstall: { if let scan { problem = uninstall(scan, models, projects, otherBuilds) } })
            .task {
                let environment = environment()
                scan = await Task.detached(priority: .utility) { UninstallScanner(environment: environment).scan() }.value
            }
    }
}
