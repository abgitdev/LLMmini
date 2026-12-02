import AppKit
import SwiftUI

extension View {
    func refreshMacOSPermissions(_ permissions: MacOSPermissions?) -> some View {
        let notifications = NotificationCenter.default
        let changes = notifications.publisher(for: NSApplication.didBecomeActiveNotification)
            .merge(with: notifications.publisher(for: .macOSPermissionRequestFinished))
        return onAppear { permissions?.refresh() }
            .onReceive(changes) { _ in permissions?.refresh() }
    }
}

private extension MacOSPermission {
    var title: LocalizedStringResource {
        switch self {
        case .screenRecording: "Screen & System Audio Recording"
        case .accessibility: "Accessibility"
        case .microphone: "Microphone"
        case .speechRecognition: "Speech Recognition"
        }
    }

    var purpose: LocalizedStringKey {
        switch self {
        case .screenRecording: "Captures app windows for Computer mode and after launching apps."
        case .accessibility: "Reads and controls app interfaces in Computer mode and reads windows after launching apps."
        case .microphone: "Captures your voice for dictation."
        case .speechRecognition: "Turns your voice into text for dictation."
        }
    }

    /// The one line beside "Restart LLMmini", for the permissions with
    /// `grantNeedsRestart`. It names the permission exactly as the row's
    /// title does, which is the name macOS shows in System Settings.
    var restartReason: LocalizedStringKey? {
        switch self {
        case .screenRecording: "macOS applies Screen & System Audio Recording changes after you restart LLMmini."
        case .accessibility, .microphone, .speechRecognition: nil
        }
    }
}

private extension MacOSPermissionStatus {
    var title: LocalizedStringKey {
        switch self {
        case .allowed: "Allowed"
        case .notAllowed: "Not allowed"
        case .notAskedYet: "Not asked yet"
        case .denied: "Denied"
        }
    }
}

struct SetupReadinessView: View {
    enum Item: Hashable {
        case mac, models, permission(MacOSPermission), developerTools, engine
    }

    let permissions: MacOSPermissions
    let required: SetupRequiredReadiness
    let optionalChecks: SetupOptionalReadiness?
    let chooseFolder: () -> Void
    let installTools: () -> Void
    let installEngine: (() -> Void)?
    let refresh: () -> Void
    /// The app's relaunch path, which asks before it stops a working model.
    var restart: @MainActor () -> Void = { AppLanguagePolicy.relaunch() }
    @State var expandedItems: Set<Item> = []

    var body: some View {
        VStack(alignment: .leading, spacing: 23) {
            VStack(alignment: .leading, spacing: 10) {
                HStack {
                    heading("Required")
                    Spacer()
                    Button("Check again") {
                        permissions.refresh()
                        refresh()
                    }
                    .accessibilityIdentifier("settings.setup.refresh")
                }
                card {
                    macRow
                    Divider()
                    modelRow
                    ForEach(SetupRequiredReadiness.permissions, id: \.self) { permission in
                        Divider()
                        permissionRow(permission, required: true)
                    }
                }
                note("These checks cover local models and the Agent’s ability to see and use apps.")
            }
            VStack(alignment: .leading, spacing: 10) {
                heading("Optional")
                card {
                    permissionRow(.microphone, required: false)
                    Divider()
                    permissionRow(.speechRecognition, required: false)
                    Divider()
                    toolsRow
                    Divider()
                    engineRow
                }
                note("These add dictation, app builds, and runtime adapter support.")
            }
        }
        .padding(18)
        .tint(LLMiniUI.accent)
        .frame(maxWidth: .infinity, alignment: .leading)
        .refreshMacOSPermissions(permissions)
        .accessibilityIdentifier("settings.setup")
    }

    private var macRow: some View {
        row(.mac, title: Text("Mac with Apple Silicon"), status: .init(ready: required.supportedMac, required: true),
            purpose: Text("Apple Silicon and macOS 15 or later.")) {
            note("LLMmini runs local models on Apple Silicon. Update macOS if your Mac is running an earlier version.")
        } action: { EmptyView() }
    }

    private var modelRow: some View {
        row(.models, title: Text("Models folder"), status: .init(ready: required.modelSource.ready, required: true),
            purpose: modelPurpose) {
            note("Choose a folder that contains local models. The count comes from the latest model library scan.")
            note("macOS may ask for access to Desktop, Documents, Downloads or volumes when you choose a project folder.")
        } action: {
            if required.modelSource.ready == false { Button("Choose folder…", action: chooseFolder) }
        }
    }

    private var modelPurpose: Text {
        switch required.modelSource {
        case .noFolder: Text("No model folders yet.")
        case .checking: Text("Scanning for models…")
        case .unavailable: Text("The models folder is unavailable.")
        case .found(0): Text("No models found")
        case .found(let count): Text("Models found: \(count)")
        }
    }

    private func permissionRow(_ permission: MacOSPermission, required: Bool) -> some View {
        let status = permissions.statuses[permission]
        // Once the user has started the grant, the row itself says that a
        // restart applies it and offers one. Until then the hint stays in Details.
        let restartOffer = permissions.offersRestart(for: permission) ? permission.restartReason.map {
            RestartOffer(reason: $0, identifier: "settings.permissions.\(permission.rawValue).restart")
        } : nil
        return row(.permission(permission), title: Text(permission.title),
            status: .init(ready: status.map { $0 == .allowed }, required: required),
            purpose: Text(permission.purpose), restartOffer: restartOffer) {
            if let status {
                Text(status.title).font(LLMiniType.captionStrong)
                if status != .allowed {
                    if required {
                        note("If LLMmini is already switched on in System Settings, this build is not covered. Select LLMmini, remove it with −, then add it again.")
                    }
                    if permission.canRequest(status) { systemSettingsButton(permission) }
                    if restartOffer == nil, let reason = permission.restartReason {
                        note(reason)
                        Button("Restart LLMmini") { restart() }
                            .accessibilityIdentifier("settings.permissions.restart")
                    }
                }
            }
        } action: {
            if let status, status != .allowed {
                if permission.canRequest(status) {
                    Button("Allow…") { Task { await permissions.request(permission) } }
                        .disabled(permissions.requestInProgress)
                        .accessibilityIdentifier("settings.permissions.\(permission.rawValue).allow")
                } else {
                    systemSettingsButton(permission)
                }
            }
        }
        .accessibilityIdentifier("settings.permissions.\(permission.rawValue)")
    }

    private var toolsRow: some View {
        row(.developerTools, title: Text("Xcode or Command Line Tools"),
            status: .init(ready: optionalChecks?.developerToolsInstalled, required: false),
            purpose: Text("Provides Swift and Git when the Agent builds and runs apps.")) {
            note("Install Command Line Tools or select a full Xcode installation with xcode-select.")
        } action: {
            if optionalChecks?.developerToolsInstalled == false { Button("Install…", action: installTools) }
        }
    }

    private var engineRow: some View {
        row(.engine, title: Text("Python MLX engine"),
            status: .init(ready: optionalChecks?.pythonEngineInstalled, required: false),
            purpose: Text("Runs models that use a Python runtime adapter.")) {
            if let installed = optionalChecks?.pythonEngineInstalled {
                note(installed ? "Installed" : "Not installed")
            }
            note("The engine installer downloads the Python environment used by compatible models.")
        } action: {
            if optionalChecks?.pythonEngineInstalled == false, let installEngine {
                Button("Install…", action: installEngine)
            }
        }
    }

    private func heading(_ title: LocalizedStringKey) -> some View {
        Text(title)
            .font(.title2.bold())
            .foregroundStyle(LLMiniUI.textPrimary)
            .accessibilityAddTraits(.isHeader)
    }

    private func card(@ViewBuilder content: () -> some View) -> some View {
        let shape = RoundedRectangle(cornerRadius: 14)
        return VStack(spacing: 0, content: content)
            .background(LLMiniUI.raised, in: shape)
            .clipShape(shape)
            .overlay(shape.strokeBorder(LLMiniUI.line))
    }

    /// A grant that waits for a restart: the reason and the button, shown in
    /// the row without opening Details.
    private struct RestartOffer {
        let reason: LocalizedStringKey
        let identifier: String
    }

    private func row(
        _ item: Item,
        title: Text,
        status: SetupReadinessStatus,
        purpose: Text,
        restartOffer: RestartOffer? = nil,
        @ViewBuilder details: () -> some View,
        @ViewBuilder action: () -> some View
    ) -> some View {
        let expanded = expandedItems.contains(item)
        return VStack(alignment: .leading, spacing: 9) {
            HStack(alignment: .firstTextBaseline, spacing: 10) {
                title.font(LLMiniType.controlStrong)
                    .fixedSize(horizontal: false, vertical: true)
                Spacer(minLength: 0)
                pill(status)
            }
            HStack(spacing: 10) {
                Button {
                    toggle(item)
                } label: {
                    HStack(spacing: 5) {
                        Image(systemName: expanded ? "chevron.down" : "chevron.right")
                            .font(.system(size: 9, weight: .semibold))
                            .accessibilityHidden(true)
                        purpose.lineLimit(expanded ? nil : 1)
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .foregroundStyle(LLMiniUI.textSecondary)
                .font(LLMiniType.caption)

                Button("Details") { toggle(item) }
                    .buttonStyle(.link)
                    .fixedSize(horizontal: true, vertical: false)
                action()
                    .fixedSize(horizontal: true, vertical: false)
            }

            if let restartOffer {
                HStack(alignment: .firstTextBaseline, spacing: 10) {
                    note(restartOffer.reason)
                        .frame(maxWidth: .infinity, alignment: .leading)
                    Button("Restart LLMmini") { restart() }
                        .fixedSize(horizontal: true, vertical: false)
                        .accessibilityIdentifier(restartOffer.identifier)
                }
            }

            if expanded {
                VStack(alignment: .leading, spacing: 6) {
                    details()
                }
                .fixedSize(horizontal: false, vertical: true)
            }
        }
        .padding(.horizontal, 13)
        .padding(.vertical, 11)
    }

    private func toggle(_ item: Item) {
        if expandedItems.contains(item) { expandedItems.remove(item) }
        else { expandedItems.insert(item) }
    }

    private func pill(_ status: SetupReadinessStatus) -> some View {
        let (title, color, fill): (LocalizedStringKey, Color, Color) = switch status {
        case .ready: ("Ready", LLMiniUI.ok, LLMiniUI.ok.opacity(0.13))
        case .optional: ("Optional", LLMiniUI.textSecondary, LLMiniUI.control.opacity(0.65))
        case .needsAttention: ("Needs attention", LLMiniUI.warn, LLMiniUI.warnSoft)
        case .checking: ("Checking…", LLMiniUI.textSecondary, LLMiniUI.control.opacity(0.65))
        }
        return HStack(spacing: 4) {
            if status == .ready { Image(systemName: "checkmark").accessibilityHidden(true) }
            Text(title)
        }
        .font(LLMiniType.captionStrong)
        .foregroundStyle(color)
        .fixedSize(horizontal: true, vertical: false)
        .padding(.horizontal, 7)
        .padding(.vertical, 3)
        .background(fill, in: RoundedRectangle(cornerRadius: 6))
        .accessibilityElement(children: .combine)
    }

    private func systemSettingsButton(_ permission: MacOSPermission) -> some View {
        Button("Open System Settings…") {
            permissions.noteGrantStarted(permission)
            NSWorkspace.shared.open(permission.settingsURL)
        }
        .accessibilityIdentifier("settings.permissions.\(permission.rawValue).systemSettings")
    }

    private func note(_ text: LocalizedStringKey) -> some View {
        Text(text)
            .font(LLMiniType.caption)
            .foregroundStyle(LLMiniUI.textSecondary)
            .fixedSize(horizontal: false, vertical: true)
    }
}

struct SetupReadinessSummary: View {
    let permissions: MacOSPermissions
    let required: SetupRequiredReadiness
    let check: () -> Void

    var body: some View {
        LLMiniSheetSection(title: nil) {
            HStack(spacing: 12) {
                title
                    .font(LLMiniType.control)
                    .foregroundStyle(LLMiniUI.textPrimary)
                    .frame(maxWidth: .infinity, alignment: .leading)
                Button("Check…", action: check)
                    .accessibilityIdentifier("settings.setup.check")
            }
        }
        .refreshMacOSPermissions(permissions)
    }

    private var title: Text {
        switch required.attentionCount(permissionStatuses: permissions.statuses) {
        case nil: Text("Checking setup…")
        case 0: Text("All required items ready")
        case let count?: Text("\(count) need attention")
        }
    }
}

struct MacOSPermissionUpdateNotice: View {
    let permissions: MacOSPermissions
    let check: () -> Void
    @Environment(\.locale) private var locale

    var body: some View {
        if !permissions.lostAfterUpdate.isEmpty {
            VStack(alignment: .leading, spacing: 8) {
                Text("After the update macOS needs permission again: \(names)")
                HStack {
                    Button("Check permissions…", action: check)
                    Button("Dismiss") { permissions.dismissUpdateNotice() }
                }
            }
            .font(.callout)
            .fixedSize(horizontal: false, vertical: true)
            .padding(12)
            .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 8))
            .accessibilityIdentifier("macOSPermissions.afterUpdate")
        }
    }

    private var names: String {
        let formatter = ListFormatter()
        formatter.locale = locale
        return formatter.string(from: permissions.lostAfterUpdate.map { permission in
            var title = permission.title
            title.locale = locale
            return String(localized: title)
        }) ?? ""
    }
}
