import AppKit
import SwiftUI
import UniformTypeIdentifiers

/// The composer shows app scope only while this chat has an explicit grant.
struct ConnectedAppControl: View {
    @Environment(RuntimeCoordinator.self) private var runtime
    let thread: ChatThread
    let isGenerating: Bool
    @Environment(\.focusComposer) private var focusComposer
    @State private var expanded = false

    var body: some View {
        if let access = runtime.computerApps.access(for: thread.runtimeDescriptor) {
            Button { expanded = true } label: {
                ComposerTextControlLabel(title: access.applicationName, systemImage: "macwindow")
                    .frame(maxWidth: 200, alignment: .leading)
            }
            .buttonStyle(.plain)
            .disabled(isGenerating)
            .help("App access is separate from project permissions. Open to change or disconnect this app.")
            .accessibilityIdentifier("computer.connectedApp")
            .conversationGeometrySurface("computer-connected-app")
            .popover(isPresented: $expanded) { ComputerAppAccessPanel(thread: thread) }
            .onChange(of: expanded) { _, open in if !open { focusComposer?() } }
        }
    }
}

struct ComputerObservationModeControl: View {
    @Environment(RuntimeCoordinator.self) private var runtime
    @Environment(ChatStore.self) private var chatStore
    @Environment(ModelLibrary.self) private var modelLibrary
    @Environment(\.chatModelRouting) private var modelRouting
    let thread: ChatThread
    @State private var errorMessage: String?

    private var selectedModel: DiscoveredModel? {
        modelRouting == nil ? modelLibrary.selectedModel
            : (try? modelRouting?.model(for: thread, library: modelLibrary))
    }

    private var visualModeAvailable: Bool {
        guard let model = selectedModel else { return true }
        return model.capabilities.toolCalling == .declared && model.capabilities.visionInput == .declared
    }

    var body: some View {
        if let access = runtime.computerApps.access(for: thread.runtimeDescriptor) {
            VStack(alignment: .leading, spacing: 6) {
                Picker("App input", selection: Binding(
                    get: { access.observationMode }, set: { selectMode($0) }
                )) {
                    Text("Text").tag(ComputerAppObservationMode.accessibleText)
                    Text("Text and screenshots").tag(ComputerAppObservationMode.visual)
                        .disabled(!visualModeAvailable)
                }
                .pickerStyle(.menu)
                .disabled(runtime.computerApps.isRunning || !runtime.canStartMemorySave)
                .accessibilityIdentifier("computer.observationMode")
                Text(access.observationMode == .visual
                     ? String(localized: "Text and screenshots sends the current app image and enables coordinate actions.")
                     : String(localized: "Computer uses accessible app text and controls. This mode does not require an image model."))
                    .font(LLMiniType.caption).foregroundStyle(LLMiniUI.textSecondary)
                    .fixedSize(horizontal: false, vertical: true)
                if !visualModeAvailable {
                    Text("Screenshots require a model with declared tools and image support.")
                        .font(LLMiniType.caption).foregroundStyle(LLMiniUI.textSecondary)
                        .fixedSize(horizontal: false, vertical: true)
                        .accessibilityIdentifier("computer.visualModelRequirement")
                }
                if let errorMessage {
                    Text(errorMessage).font(LLMiniType.caption).foregroundStyle(LLMiniUI.critical)
                        .fixedSize(horizontal: false, vertical: true)
                        .accessibilityIdentifier("computer.observationModeError")
                }
            }
        }
    }

    private func selectMode(_ mode: ComputerAppObservationMode) {
        guard !runtime.computerApps.isRunning, runtime.canStartMemorySave,
              mode != .visual || visualModeAvailable,
              runtime.computerApps.access(for: thread.runtimeDescriptor)?.observationMode != mode else { return }
        do {
            try runtime.computerApps.setObservationMode(mode, for: thread.runtimeDescriptor) {
                try chatStore.updateChatSettings(thread, operation: "save context after Computer observation mode change") {
                    $0.contextTokens = 0
                }
            }
            runtime.invalidateSession(for: thread.runtimeDescriptor)
            errorMessage = nil
        } catch { errorMessage = error.localizedDescription }
    }
}

/// The ordinary app entry needs neither a loaded model nor a project folder.
struct ComputerAppAccessPanel: View {
    @Environment(RuntimeCoordinator.self) private var runtime
    @Environment(ChatStore.self) private var chatStore
    @Environment(ModelLibrary.self) private var modelLibrary
    @Environment(\.chatModelRouting) private var modelRouting
    let thread: ChatThread
    /// "Other app…"; a test supplies the chosen application instead of a panel.
    var chooseApplication: @MainActor () -> URL? = ComputerAppOpenPanel.chooseApplication
    @Environment(\.dismiss) private var dismiss
    @State private var apps: [ComputerAppChoice] = []
    @State private var permissions = ComputerPermissionState(screenCapture: false, accessibility: false)
    @State private var errorMessage: String?
    @State private var needsContextSaveRetry = false

    private var changesWorkMode: Bool {
        thread.councilEnabled || thread.agentMode || thread.projectContextEnabled
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            HStack {
                Label("Computer", systemImage: "display").font(LLMiniType.section)
                Spacer()
                Button("Done") { dismiss() }.conversationGeometrySurface("computer-chooser-done")
            }
            if let access = runtime.computerApps.access(for: thread.runtimeDescriptor) {
                Label(access.applicationName, systemImage: "checkmark.circle.fill")
                    .foregroundStyle(LLMiniUI.accent)
                Text("App access is on for this chat. Write what you want to do in the message below.")
                    .font(LLMiniType.body)
                ComputerObservationModeControl(thread: thread)
                Button("Turn Off App Access", action: turnOffAppAccess)
                .disabled(runtime.computerApps.isRunning)
                .accessibilityIdentifier("computer.turnOff")
                Divider()
            }

            if !permissions.isReady {
                Text("Allow LLMmini to see and use app controls.")
                    .font(LLMiniType.body)
                permissionRow("Accessibility", ready: permissions.accessibility) {
                    runtime.computerApps.requestAccessibility()
                    refresh()
                }
                permissionRow("Screen Recording", ready: permissions.screenCapture) {
                    runtime.computerApps.requestScreenCapture()
                    refresh()
                }
                Text("Enable LLMmini in macOS Settings, then return here.")
                    .font(LLMiniType.caption).foregroundStyle(LLMiniUI.textSecondary)
                if permissions.showsAccessibilityRepairHint {
                    Text("If LLMmini is already enabled in Accessibility, remove the old LLMmini entry, then add the installed app again and enable it.")
                        .font(LLMiniType.caption).foregroundStyle(LLMiniUI.textSecondary)
                        .fixedSize(horizontal: false, vertical: true)
                        .accessibilityIdentifier("computer.accessibilityRepairHint")
                }
            } else {
                Text("Choose an app")
                    .font(LLMiniType.section)
                Text("Allow LLMmini to read and control this app's windows in this chat. Use Stop to end a task.")
                    .font(LLMiniType.caption).foregroundStyle(LLMiniUI.textSecondary)
                if changesWorkMode {
                    Text("This switches from project tools to the selected app. Project permissions do not grant app access.")
                        .font(LLMiniType.caption).foregroundStyle(LLMiniUI.textSecondary)
                }
                ScrollView {
                    LazyVStack(spacing: 4) {
                        ForEach(apps) { app in
                            Button { allow(app) } label: {
                                ComputerAppChoiceLabel(name: app.applicationName, actionTitle: changesWorkMode ? String(localized: "Use in Chat") : String(localized: "Allow"))
                            }
                            .buttonStyle(.plain)
                            .accessibilityLabel(changesWorkMode
                                ? String(localized: "Use \(app.applicationName) in Chat")
                                : String(localized: "Allow \(app.applicationName) in this chat"))
                            .accessibilityIdentifier("computer.allow.\(app.bundleIdentifier)")
                            .conversationGeometrySurface("computer-allow-" + app.bundleIdentifier)
                            .disabled(runtime.computerApps.isRunning)
                        }
                        // An installed app that is not in the list.
                        Button(action: chooseOtherApp) {
                            ComputerAppChoiceLabel(name: String(localized: "Other app…"), actionTitle: "",
                                                   systemImage: "folder")
                        }
                        .buttonStyle(.plain)
                        .accessibilityIdentifier("computer.otherApp")
                        .conversationGeometrySurface("computer-other-app")
                        .disabled(runtime.computerApps.isRunning)
                    }
                }
                .frame(maxHeight: 260)
                if apps.isEmpty {
                    Text("Open the app you want to use, then refresh this list.")
                        .font(LLMiniType.caption)
                }
            }
            if let errorMessage {
                Text(errorMessage).font(LLMiniType.caption)
                    .foregroundStyle(LLMiniUI.critical)
                    .accessibilityIdentifier("computer.appAccessError")
            }
            if needsContextSaveRetry {
                Button("Retry Save", action: turnOffAppAccess)
                    .disabled(runtime.computerApps.isRunning)
                    .accessibilityIdentifier("computer.retryContextSave")
            }
            Button("Refresh", action: refresh)
                .accessibilityIdentifier("computer.refreshApps")
        }
        .padding(20)
        .frame(width: 390)
        .fixedSize(horizontal: false, vertical: true)
        .onAppear(perform: refresh)
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.didBecomeActiveNotification)) { _ in refresh() }
    }

    private func permissionRow(_ name: String, ready: Bool, action: @escaping () -> Void) -> some View {
        HStack {
            Label(name, systemImage: ready ? "checkmark.circle" : "circle")
            Spacer()
            if ready { Text("Ready").foregroundStyle(LLMiniUI.textSecondary) }
            else { Button("Enable…", action: action) }
        }
        .font(LLMiniType.body)
    }

    private func turnOffAppAccess() {
        do {
            try ChatModeSettingsPersistence.revokeApplication(
                for: thread, store: chatStore, coordinator: runtime.computerApps,
                invalidateSession: { runtime.invalidateSession(for: thread.runtimeDescriptor) }
            )
            errorMessage = nil
            needsContextSaveRetry = false
            refresh()
        } catch {
            needsContextSaveRetry = runtime.computerApps.access(for: thread.runtimeDescriptor) == nil
            errorMessage = needsContextSaveRetry
                ? String(localized: "App access is off, but its context usage could not be saved: \(error.localizedDescription)")
                : error.localizedDescription
        }
    }

    private func allow(_ app: ComputerAppChoice) {
        do {
            try ComposerWorkModeSelection.select(.computer, application: app, thread: thread,
                runtime: runtime, store: chatStore, routing: modelRouting, library: modelLibrary)
            errorMessage = nil
            needsContextSaveRetry = false
            dismiss()
        } catch { errorMessage = error.localizedDescription }
    }

    /// The app chosen in the Open panel is allowed exactly like a click on its row.
    private func chooseOtherApp() {
        guard let url = chooseApplication() else { return }
        guard let app = runtime.computerApps.schedulableApp(at: url) else {
            errorMessage = String(localized: "Computer cannot use this app.")
            return
        }
        allow(app)
    }

    /// The running apps and the installed browsers, as in the schedule dialog:
    /// an app need not be open to be allowed; its run starts it.
    private func refresh() {
        permissions = runtime.computerApps.permissionState
        apps = runtime.computerApps.schedulableApps()
    }
}

/// "Other app…": any installed app, chosen in the Applications folder. The
/// schedule dialog and the chat's app sheet open the same panel.
enum ComputerAppOpenPanel {
    @MainActor static func chooseApplication() -> URL? {
        let panel = NSOpenPanel()
        panel.directoryURL = URL(fileURLWithPath: "/Applications", isDirectory: true)
        panel.allowedContentTypes = [.applicationBundle]
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = false
        guard panel.runModal() == .OK else { return nil }
        return panel.url
    }
}

struct ComputerAppChoiceLabel: View {
    let name: String, actionTitle: String
    var systemImage = "macwindow"
    var body: some View {
        HStack(spacing: 10) {
            Image(systemName: systemImage)
            Text(name).lineLimit(1)
            Spacer()
            if !actionTitle.isEmpty {
                Text(actionTitle)
                    .foregroundStyle(LLMiniUI.accent)
            }
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .contentShape(Rectangle())
    }
}
