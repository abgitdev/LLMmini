import SwiftUI

struct AppUpdateSettings: View {
    @Bindable var updates: AppUpdates
    var body: some View {
        LLMiniSheetSection(title: String(localized: "Updates")) {
            Toggle("Check for updates automatically", isOn: $updates.automatic)
                .accessibilityIdentifier("settings.updates.automatic")
            Text("The daily check only asks GitHub whether a newer version exists. It sends no chats or personal data.")
                .font(LLMiniType.caption).foregroundStyle(LLMiniUI.inkMuted)
                .fixedSize(horizontal: false, vertical: true)
            HStack {
                Text(status).font(LLMiniType.caption).foregroundStyle(LLMiniUI.inkMuted)
                    .accessibilityIdentifier("settings.updates.status")
                Spacer()
                Button("Check now") { Task { await updates.check(manual: true) } }
                    .disabled(updates.isChecking || updates.isInstalling)
                    .accessibilityIdentifier("settings.updates.check")
                if updates.available != nil { AppUpdateInstallButton(updates: updates) }
            }
        }
        .disabled(updates.isInstalling)
    }
    private var status: String {
        switch updates.status {
        case .idle: String(localized: "Updates have not been checked yet.")
        case .checking: String(localized: "Checking for updates…")
        case .current:
            if let release = updates.available { String(localized: "Build \(release.build) is available") }
            else { String(localized: "LLMmini is up to date.") }
        case .unavailable: String(localized: "Can’t check for updates")
        case .preparing: String(localized: "Pausing tasks safely…")
        case .installing: String(localized: "Installing update…")
        case .failed: String(localized: "Couldn’t install the update.")
        }
    }
}

struct AppUpdateBanner: View {
    let updates: AppUpdates
    @State private var showsNotes = false
    var body: some View {
        if let release = updates.visibleRelease {
            HStack(spacing: LLMiniUI.Space.three) {
                VStack(alignment: .leading, spacing: LLMiniUI.Space.one) {
                    Text("Build \(release.build) is available")
                        .font(LLMiniType.control).foregroundStyle(LLMiniUI.ink)
                    if updates.status == .failed {
                        Text("Couldn’t install the update.")
                            .font(LLMiniType.caption).foregroundStyle(LLMiniUI.inkMuted)
                            .accessibilityIdentifier("updates.failure")
                    }
                }
                Spacer(minLength: LLMiniUI.Space.two)
                Button("What’s new") { showsNotes = true }
                    .popover(isPresented: $showsNotes) { AppUpdateNotes(notes: release.notes) }
                if updates.isInstalling {
                    ProgressView().controlSize(.small)
                    Text(updates.status == .preparing ? String(localized: "Pausing tasks safely…") : String(localized: "Installing update…"))
                        .font(LLMiniType.caption).foregroundStyle(LLMiniUI.inkMuted)
                } else { AppUpdateInstallButton(updates: updates) }
                Button { updates.dismissBanner() } label: { Image(systemName: "xmark") }
                    .buttonStyle(.plain).accessibilityLabel(String(localized: "Dismiss update banner"))
                    .accessibilityIdentifier("updates.dismiss")
            }
            .buttonStyle(.link)
            .padding(.horizontal, LLMiniUI.Space.four).padding(.vertical, LLMiniUI.Space.two)
            .background(LLMiniUI.raised)
            .accessibilityElement(children: .contain)
            .accessibilityIdentifier("updates.banner")
        }
    }
}

/// The release notes in the "What’s new" popover, as plain text.
struct AppUpdateNotes: View {
    let notes: String

    var body: some View {
        ScrollView {
            Text(notes.isEmpty ? String(localized: "No release notes.") : notes)
                .font(LLMiniType.body).textSelection(.enabled)
                .frame(maxWidth: .infinity, alignment: .leading).padding()
        }
        .frame(width: 420, height: 300)
    }
}

struct AppUpdateInstallButton: View {
    let updates: AppUpdates
    @State private var confirmsPause = false
    var body: some View {
        Button("Update") {
            if updates.hasActiveWork() { confirmsPause = true }
            else { Task { await updates.install() } }
        }
        .disabled(updates.isChecking || updates.isInstalling)
        .accessibilityIdentifier("updates.install")
        .confirmationDialog("Pause running tasks and update?", isPresented: $confirmsPause) {
            Button("Pause and update") { Task { await updates.install() } }
            Button("Cancel", role: .cancel) {}
        } message: {
            Text("Tasks will pause safely before LLMmini restarts. You can resume them after the update.")
        }
    }
}
