import SwiftUI
import AppKit
import SwiftData

struct ProjectRebindRequest: Identifiable, Equatable, Sendable {
    let id = UUID()
    let threadIdentity: ObjectIdentifier
    let selectedRoot: ValidatedWorkspaceRoot
    let accessLease: WorkspaceAccessLease?
    let enableFolderAfterRebind: Bool
    let enableAgentAfterRebind: Bool
    let projectAccessAfterRebind: ProjectAccessMode?
    let workspaceAccessAfterRebind: WorkspaceAccessMode?

    init(
        threadIdentity: ObjectIdentifier,
        selectedRoot: ValidatedWorkspaceRoot,
        accessLease: WorkspaceAccessLease? = nil,
        enableFolderAfterRebind: Bool = false,
        enableAgentAfterRebind: Bool = false,
        projectAccessAfterRebind: ProjectAccessMode? = nil,
        workspaceAccessAfterRebind: WorkspaceAccessMode? = nil
    ) {
        self.threadIdentity = threadIdentity
        self.selectedRoot = selectedRoot
        self.accessLease = accessLease
        self.enableFolderAfterRebind = enableFolderAfterRebind
        self.enableAgentAfterRebind = enableAgentAfterRebind
        self.projectAccessAfterRebind = projectAccessAfterRebind
        self.workspaceAccessAfterRebind = workspaceAccessAfterRebind
    }

    var path: String { selectedRoot.url.path }

    func belongs(to thread: ChatThread) -> Bool {
        threadIdentity == ObjectIdentifier(thread)
    }
}

/// A status label for the next request, not another permission or mode toggle.
enum ConversationModePresentation {
    static func label(councilEnabled: Bool, fileAgentEnabled: Bool,
                      computerApplicationName: String?) -> String {
        if councilEnabled { return fileAgentEnabled ? String(localized: "Council · File Agent") : String(localized: "Council") }
        if let computerApplicationName {
            return String(localized: "Computer") + " · " + computerApplicationName
                + (fileAgentEnabled ? " · " + String(localized: "Files") : "")
        }
        guard fileAgentEnabled else { return String(localized: "Chat") }
        var parts = [String(localized: "Agent")]
        if fileAgentEnabled { parts.append(String(localized: "Files")) }
        return parts.joined(separator: " · ")
    }

    static func detail(councilEnabled: Bool, fileAgentEnabled: Bool,
                       computerApplicationName: String?, folderContextEnabled: Bool,
                       computerObservationMode: ComputerAppObservationMode = .accessibleText) -> String {
        if councilEnabled {
            return String(localized: "Council reviews the request through three local roles. File access follows the selected permissions.")
        }
        if computerApplicationName != nil {
            if computerObservationMode == .visual {
                return String(localized: "Computer uses the allowed app's text, screenshots and controls. This mode requires a model with tools and image support.")
            }
            return String(localized: "Computer uses the allowed app's accessible text and controls. Screenshots are not sent to the model in this mode.")
        }
        if fileAgentEnabled {
            return String(localized: "Agent reads project files and uses tools to complete the request. Changes and commands follow the access choice below.")
        }
        return folderContextEnabled
            ? String(localized: "Chat answers using the conversation and saved read-only folder context. It cannot act in files or apps.")
            : String(localized: "Chat answers using the conversation and attachments. It cannot act in files or apps.")
    }
}

@MainActor
struct ComposerModeStatus: View {
    let thread: ChatThread
    var isGenerating = false
    @Environment(RuntimeCoordinator.self) private var runtime
    @Environment(ModelLibrary.self) private var library
    @Environment(ChatStore.self) private var store
    @Environment(\.chatModelRouting) private var routing
    @State private var errorMessage: String?

    private var model: DiscoveredModel? {
        routing == nil ? library.selectedModel : (try? routing?.model(for: thread, library: library))
    }
    private var appAccess: ComputerAppAccess? { runtime.computerApps.access(for: thread.runtimeDescriptor) }
    private var use: ChatModelChoice.Use? { (try? routing?.choice(for: thread))?.use }
    private var needsChat: Bool {
        guard let model else { return false }
        return model.externalEngine != nil && ((thread.agentMode && model.externalEngine?.agent == nil) || thread.councilEnabled
            || appAccess != nil || runtime.computerUse.target(for: thread.runtimeDescriptor) != nil)
    }
    private var detail: String {
        guard let model else { return String(localized: "Choose a model, then write a message.") }
        let usage = ModelUsagePresentation(model: model)
        if let reason = usage.unavailableReason { return reason }
        if needsChat {
            return model.externalEngine?.agent == nil
                ? ExternalAgentProtocol.Failure.unsupported.localizedDescription : ExternalAgentProtocol.projectOnly
        }
        if thread.agentMode && !usage.supportsAgent {
            return String(localized: "Agent is unavailable for this model. Select Chat or choose a model with tool support.")
        }
        if thread.agentMode, let error = ProjectFolderSelection.presentationStatus(thread.projectPath).errorMessage { return error }
        if use == .concurrentText { return String(localized: "Compare answers from two local models.") }
        if use == .retrievalText {
            return String(localized: "Ask questions about documents in a selected folder. Sources are read without editing them.")
        }
        return ConversationModePresentation.detail(councilEnabled: thread.councilEnabled,
            fileAgentEnabled: thread.agentMode, computerApplicationName: appAccess?.applicationName,
            folderContextEnabled: thread.projectContextEnabled && !thread.agentMode,
            computerObservationMode: appAccess?.observationMode ?? .accessibleText)
    }
    var body: some View {
        VStack(alignment: .leading, spacing: 3) {
            if let model, needsChat || ModelUsagePresentation(model: model).unavailableReason != nil
                || (thread.agentMode && (!ModelUsagePresentation(model: model).supportsAgent
                    || ProjectFolderSelection.presentationStatus(thread.projectPath).errorMessage != nil)) {
                Text(detail).font(LLMiniType.caption).foregroundStyle(LLMiniUI.textSecondary)
                    .fixedSize(horizontal: false, vertical: true)
                    .accessibilityIdentifier("composer.modeExplanation")
            }
            if needsChat {
                Button("Switch to Chat") {
                    do {
                        try ChatModeSettingsPersistence.setPrimaryMode(agent: false, for: thread, store: store,
                            coordinator: runtime.computerApps, invalidateSession: {
                                runtime.computerUse.disarm(for: thread.runtimeDescriptor)
                                runtime.invalidateSession(for: thread.runtimeDescriptor)
                            })
                        errorMessage = nil
                    } catch { errorMessage = error.localizedDescription }
                }
                .disabled(isGenerating || !runtime.canStartMemorySave)
                .accessibilityIdentifier("composer.switchToChat")
            }
            if let errorMessage {
                Text(errorMessage).font(LLMiniType.caption).foregroundStyle(LLMiniUI.critical)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}

struct ProjectFolderAccessCard: View {
    let presentation: ProjectProtectedFolderAccess.Presentation
    var body: some View {
        VStack(alignment: .leading, spacing: LLMiniUI.Space.sm) {
            Text(presentation.message).fixedSize(horizontal: false, vertical: true)
            Button(presentation.fullDiskAccess ? String(localized: "Full Disk Access settings") : String(localized: "Files and Folders settings")) {
                NSWorkspace.shared.open(presentation.settingsURL)
            }
        }
        .font(LLMiniType.control).padding(LLMiniUI.Space.md)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(LLMiniUI.surfaceRaised, in: RoundedRectangle(cornerRadius: LLMiniUI.Radius.md))
        .accessibilityIdentifier("composer.projectPrivacyDenial")
    }
}

private struct ProjectFolderChooserKey: EnvironmentKey {
    static let defaultValue: @MainActor @Sendable (URL?) -> URL? = { current in
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.allowsMultipleSelection = false
        panel.message = String(localized: "Choose a project. File changes and commands ask before running.")
        panel.directoryURL = current
        return panel.runModal() == .OK ? panel.url : nil
    }
}
extension EnvironmentValues {
    var chooseProjectFolder: @MainActor @Sendable (URL?) -> URL? {
        get { self[ProjectFolderChooserKey.self] }
        set { self[ProjectFolderChooserKey.self] = newValue }
    }
}

/// One explicit folder selection establishes the saved project and asking
/// access. Permission choice lives in the separate unified access control.
struct ProjectControl: View {
    @Environment(RuntimeCoordinator.self) private var runtime
    @Environment(ChatStore.self) private var chatStore
    @Environment(ModelLibrary.self) private var modelLibrary
    @Environment(\.chatModelRouting) private var modelRouting
    @Bindable var thread: ChatThread
    let isGenerating: Bool
    @Binding var projectRebindRequest: ProjectRebindRequest?
    var folderAccess: ProjectProtectedFolderAccess? = nil
    var showsConnectedApp = true
    var chooseFolderRequest: UUID? = nil
    @Environment(\.chooseProjectFolder) private var chooseProjectFolder
    @State private var mcpRequest: MCPServersRequest?
    @State private var selectionTask: Task<Void, Never>?
    @State private var requestingAccess = false
    @State private var errorMessage: String?

    private var isBusy: Bool { isGenerating || requestingAccess || projectRebindRequest != nil || !runtime.canStartMemorySave }
    private var modelDefaultsAvailable: Bool {
        !isGenerating && !runtime.runtimeOperationActive && !runtime.runSupervisor.hasActiveRun
            && !modelLibrary.isPreparingComposer(for: thread.id)
            && ChatModelReadiness.loadedModel(for: thread, runtime: runtime,
                library: modelLibrary, routing: modelRouting) != nil
    }
    private var needsProject: Bool { thread.agentMode && !runtime.mcpProjectSettings.registry.hasSelection(chat: thread.id, projectPath: thread.projectPath) && ProjectFolderSelection.presentationPath(thread.projectPath) == nil }
    private var projectName: String {
        guard let path = thread.projectPath else { return String(localized: "Choose project") }
        return URL(fileURLWithPath: path).lastPathComponent
    }
    private var recentPaths: [String] {
        Array(Set(chatStore.threads.compactMap(\.projectPath)))
            .filter { $0 != thread.projectPath }
            .sorted { URL(fileURLWithPath: $0).lastPathComponent.localizedStandardCompare(
                URL(fileURLWithPath: $1).lastPathComponent) == .orderedAscending }
            .prefix(12).map { $0 }
    }

    var body: some View {
        HStack(spacing: 10) {
            Menu {
                Button("Choose folder…", systemImage: "folder.badge.plus", action: pickFolder)
                    .accessibilityIdentifier("project.choose")
                if thread.projectPath != nil {
                    Button("Grant access", systemImage: "folder.badge.plus", action: pickFolder)
                        .accessibilityIdentifier("project.grantAccess")
                    Button("Files and Folders settings") {
                        if let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_FilesAndFolders") {
                            NSWorkspace.shared.open(url)
                        }
                    }
                }
                if !recentPaths.isEmpty {
                    Section("Recent projects") {
                        ForEach(recentPaths, id: \.self) { path in
                            Button(URL(fileURLWithPath: path).lastPathComponent) {
                                selectProject(URL(fileURLWithPath: path))
                            }
                            .help(path)
                        }
                    }
                }
                if let path = thread.projectPath {
                    Divider()
                    Text(path)
                    Button("Remove project", systemImage: "xmark", action: removeProject)
                        .accessibilityIdentifier("project.remove")
                }
                if runtime.computerApps.access(for: thread.runtimeDescriptor) != nil {
                    Divider()
                    Text("Choosing a project disconnects the allowed app.")
                }
            } label: {
                // A project that Agent still needs reads in the primary colour.
                ComposerTextControlLabel(title: projectName, systemImage: "folder", isEmphasized: needsProject)
                    .frame(maxWidth: 200, alignment: .leading)
            }
            .menuStyle(.button)
            .buttonStyle(.plain)
            .menuIndicator(.hidden)
            .fixedSize(horizontal: false, vertical: true)
            .layoutPriority(1)
            .disabled(isBusy)
            .help(thread.projectPath ?? String(localized: "Choose a project folder. Changes and commands ask before running."))
            .accessibilityIdentifier("project.select")
            .conversationGeometrySurface("project-select")
            .accessibilityLabel("Project")
            .accessibilityValue(projectName)
            if needsProject {
                // In a narrow composer the hint takes a second line instead
                // of losing its end.
                Text("Choose a project to use Agent.")
                    .font(LLMiniType.caption).foregroundStyle(LLMiniUI.textSecondary)
                    .lineLimit(2)
                    .fixedSize(horizontal: false, vertical: true)
                    .accessibilityIdentifier("project.requiredHint")
            }
            if projectRebindRequest != nil { ProgressView().controlSize(.mini) }
            if showsConnectedApp { ConnectedAppControl(thread: thread, isGenerating: isBusy) }
        }
        .foregroundStyle(LLMiniUI.textSecondary)
        .sheet(item: $mcpRequest) { request in
            MCPServersSheet(project: request.project, settings: runtime.mcpProjectSettings,
                mutationAllowed: {
                    runtime.canStartMemorySave && (modelRouting.map {
                        $0.owners.primary.runtime.canStartMemorySave && $0.owners.secondary.runtime.canStartMemorySave
                    } ?? true)
                })
        }
        .onAppear(perform: applyModelDefaults)
        .onChange(of: runtime.engine.loadedModel?.id) { applyModelDefaults() }
        .onChange(of: thread.agentMode) { applyModelDefaults() }
        .onChange(of: modelDefaultsAvailable) { _, available in
            if available { applyModelDefaults() }
        }
        .task(id: projectRebindRequest?.id) {
            guard let request = projectRebindRequest else { return }
            guard request.belongs(to: thread) else {
                projectRebindRequest = nil
                return
            }
            defer {
                if projectRebindRequest?.id == request.id { projectRebindRequest = nil }
            }
            var rebind: ProjectPolicyRebind?
            do {
                let pending = try await runtime.memoryStore.beginProjectPolicyRebind(to: request.selectedRoot)
                rebind = pending
                guard !Task.isCancelled, request.belongs(to: thread),
                      projectRebindRequest?.id == request.id else {
                    await runtime.memoryStore.rollbackProjectPolicyRebind(pending)
                    return
                }
                try ChatModeSettingsPersistence.changingProjectAccess(
                    for: thread, store: chatStore, coordinator: runtime.computerApps,
                    invalidateSession: invalidateProjectSession
                ) {
                    try chatStore.authorizeProjectRoot(
                        request.selectedRoot, for: thread,
                        enableFolderAfterRebind: request.enableFolderAfterRebind,
                        enableAgentAfterRebind: request.enableAgentAfterRebind,
                        projectAccessMode: request.projectAccessAfterRebind,
                        workspaceAccessMode: request.workspaceAccessAfterRebind,
                        accessURL: request.accessLease?.url
                    )
                }
                await runtime.memoryStore.commitProjectPolicyRebind(pending)
                errorMessage = nil
            } catch {
                if let rebind { await runtime.memoryStore.rollbackProjectPolicyRebind(rebind) }
                guard !Task.isCancelled else { return }
                errorMessage = error.localizedDescription
            }
        }
        .onDisappear { selectionTask?.cancel() }
        .task(id: chooseFolderRequest) {
            guard chooseFolderRequest != nil else { return }
            await Task.yield()
            pickFolder()
        }
        .alert("Couldn’t Save Project", isPresented: Binding(
            get: { errorMessage != nil }, set: { if !$0 { errorMessage = nil } }
        )) {
            Button("Grant access") { errorMessage = nil; pickFolder() }
            Button("OK", role: .cancel) { errorMessage = nil }
        } message: { Text(errorMessage ?? "") }
    }

    private func pickFolder() {
        guard !isBusy else { return }
        if let url = chooseProjectFolder(thread.projectPath.map { URL(fileURLWithPath: $0, isDirectory: true) }) {
            selectProject(url)
        }
    }

    private func selectProject(_ url: URL) {
        guard !isBusy else { return }
        selectionTask?.cancel()
        requestingAccess = true
        selectionTask = Task { @MainActor in
            defer { requestingAccess = false }
            do {
                let lease = try WorkspaceAccessLease(url: url)
                // Retain the selected project's Powerbox grant even if the parent
                // class is denied; the composer explains it and task admission
                // retries the parent request before starting any agent processes.
                do { try await (folderAccess ?? ProjectProtectedFolderAccess()).requestAsync(for: url, in: thread) }
                catch let denial as ProjectProtectedFolderAccess.Denied {
                    if folderAccess == nil { throw denial }
                }
                let root = try WorkspaceRootValidator.validatedSelectedDirectory(url)
                let model = try modelRouting == nil ? modelLibrary.selectedModel
                    : modelRouting?.model(for: thread, library: modelLibrary)
                let (access, workspaceAccess) = ProjectAccessPolicy.selection(
                    for: thread, path: root.url.path,
                    switchingFromApp: runtime.computerApps.access(for: thread.runtimeDescriptor) != nil,
                    supportsAgent: thread.comparisonEnabledStorage != true && model.map { ModelUsagePresentation(model: $0).supportsAgent
                        && ($0.externalEngine == nil || thread.agentMode) } == true,
                    modelUse: (try? modelRouting?.choice(for: thread))?.use ?? .single
                )
                projectRebindRequest = ProjectRebindRequest(
                    threadIdentity: ObjectIdentifier(thread), selectedRoot: root, accessLease: lease,
                    projectAccessAfterRebind: access, workspaceAccessAfterRebind: workspaceAccess
                )
            } catch is CancellationError { }
            catch { errorMessage = error.localizedDescription }
        }
    }
    private func removeProject() {
        guard !isBusy else { return }
        do {
            try chatStore.updateProjectPath(nil, for: thread)
            invalidateProjectSession()
            errorMessage = nil
        } catch { errorMessage = error.localizedDescription }
    }

    private func invalidateProjectSession() {
        runtime.computerUse.disarm(for: thread.runtimeDescriptor)
        runtime.invalidateSession(for: thread.runtimeDescriptor)
    }

    private func applyModelDefaults() {
        guard modelDefaultsAvailable else { return }
        guard let model = ChatModelReadiness.loadedModel(for: thread, runtime: runtime,
            library: modelLibrary, routing: modelRouting) else { return }
        guard ModelProfileDefaults.needsAdoption(thread) else { return }
        do {
            try ChatModeSettingsPersistence.save(
                thread, store: chatStore, operation: "apply composer model defaults",
                invalidateSession: { runtime.invalidateSession(for: thread.runtimeDescriptor) }
            ) {
                ModelProfileDefaults.applyIfNeeded(to: $0, model: model)
            }
            errorMessage = nil
        } catch { errorMessage = error.localizedDescription }
    }
}

struct TaskAccessMenu: View {
    @Environment(RuntimeCoordinator.self) private var runtime
    @Environment(ChatStore.self) private var chatStore
    @Environment(ModelLibrary.self) private var modelLibrary
    @Environment(\.chatModelRouting) private var modelRouting
    @Bindable var thread: ChatThread
    let isGenerating: Bool
    let onChooseProject: () -> Void
    @State private var expanded = false
    @State private var errorMessage: String?
    /// The sentence about commands is shown briefly after Full access is chosen.
    @State private var fullAccessNotice: UUID?
    private var access: ProjectAccessMode { ProjectAccessPolicy.intent(for: thread) }
    private var hasFullAccess: Bool { access == .allowCommands && thread.commandsDisabledStorage != true }
    private var projectStatus: ProjectFolderSelection.Status { ProjectFolderSelection.presentationStatus(thread.projectPath) }
    private var hasProject: Bool { projectStatus.path != nil }
    private var selectedModel: DiscoveredModel? {
        modelRouting == nil ? modelLibrary.selectedModel : (try? modelRouting?.model(for: thread, library: modelLibrary))
    }
    private var permissionLockReason: ProjectPermissionLockReason? {
        .resolve(hasProject: hasProject,
                 supportsAgent: selectedModel.map { ModelUsagePresentation(model: $0).supportsAgent },
                 isResolvingModel: modelLibrary.isScanning || modelLibrary.isPreparingComposer(for: thread.id))
    }
    var body: some View {
        HStack(spacing: LLMiniUI.Space.md) {
            Button { expanded = true } label: {
                ProjectAccessChipLabel(title: access.title, symbol: hasFullAccess ? ProjectAccessChipLabel.warningSymbol : nil,
                    commandsDisabled: thread.commandsDisabledStorage == true)
            }
            .buttonStyle(.plain)
            .layoutPriority(1)
            .accessibilityIdentifier("access.permissions")
            .accessibilityLabel(String(localized: "Project permissions"))
            .accessibilityValue(access.title + (thread.commandsDisabledStorage == true ? " · " + String(localized: "No commands") : ""))
            .help(hasFullAccess ? access.detail + "\n" + String(localized: "Commands can change any file.") : access.detail)
            if fullAccessNotice != nil {
                ComposerAccessNotice()
                    .transition(.opacity)
            }
        }
        .onChange(of: hasFullAccess) { _, isFull in
            fullAccessNotice = isFull ? UUID() : nil
        }
        .task(id: fullAccessNotice) {
            guard let shown = fullAccessNotice else { return }
            try? await Task.sleep(for: .seconds(ComposerAccessNotice.visibleSeconds))
            if fullAccessNotice == shown { fullAccessNotice = nil }
        }
        .popover(isPresented: $expanded, arrowEdge: .top) {
            ScrollView {
                ProjectPermissionsPanel(
                    selection: access, select: saveAccess,
                    lockReason: permissionLockReason,
                    canChooseProject: !isGenerating && runtime.canStartMemorySave,
                    chooseProject: { expanded = false; onChooseProject() },
                    runCommands: RunCommandsSwitch.binding(
                        commandsDisabled: { thread.commandsDisabledStorage },
                        save: { disabled in
                            do { try ChatModeSettingsPersistence.setCommandsDisabled(disabled, for: thread, store: chatStore); errorMessage = nil }
                            catch { errorMessage = error.localizedDescription }
                        }),
                    showsAgentSwitches: thread.agentMode && hasProject,
                    subagents: Binding(get: { thread.subagentsEnabled }, set: saveSubagents),
                    projectMemory: Binding(get: { thread.projectMemoryEnabled }, set: saveProjectMemory),
                    agentSwitchesDisabled: isGenerating,
                    errorMessage: errorMessage,
                    notes: statusNotes)
            }
            .llminiPopoverWidth(ProjectPermissionsPanel.width)
            .frame(maxHeight: 480)
            .background(LLMiniUI.raised)
        }
    }

    /// What the folder itself says: it is gone, read-only, or its access
    /// could not be restored.
    private var statusNotes: [ProjectPermissionsPanel.Note] {
        var notes: [ProjectPermissionsPanel.Note] = []
        if let reason = projectStatus.errorMessage { notes.append(.init(text: reason, isCritical: true)) }
        if case .available(_, false) = projectStatus {
            notes.append(.init(text: String(localized: "The project folder is read-only. File changes may be denied by macOS."), isCritical: false))
        }
        if let reason = chatStore.projectAccessRestorationErrors[thread.id] { notes.append(.init(text: reason, isCritical: false)) }
        return notes
    }

    private func saveAccess(_ mode: ProjectAccessMode) {
        guard (isGenerating || runtime.canStartMemorySave),
              (!isGenerating || mode != .chatOnly),
              mode == .chatOnly || (hasProject && selectedModel.map { ModelUsagePresentation(model: $0).supportsAgent } == true)
        else { return }
        do {
            try ChatModeSettingsPersistence.setProjectAccess(
                mode, for: thread, store: chatStore, coordinator: runtime.computerApps, duringRun: isGenerating,
                invalidateSession: {
                    runtime.computerUse.disarm(for: thread.runtimeDescriptor)
                    runtime.invalidateSession(for: thread.runtimeDescriptor)
                }
            )
            errorMessage = nil
        } catch { errorMessage = error.localizedDescription }
    }

    private func saveProjectMemory(_ enabled: Bool) {
        guard !isGenerating, runtime.canStartMemorySave, hasProject,
              thread.projectMemoryEnabled != enabled else { return }
        do {
            try chatStore.updateChatSettings(thread, operation: "save project progress memory") {
                $0.projectMemoryEnabled = enabled
                $0.contextTokens = 0
            }
            runtime.invalidateSession(for: thread.runtimeDescriptor)
            errorMessage = nil
        } catch { errorMessage = error.localizedDescription }
    }

    private func saveSubagents(_ enabled: Bool) {
        guard !isGenerating, runtime.canStartMemorySave, hasProject,
              thread.subagentsEnabled != enabled else { return }
        do {
            try chatStore.setChatSetting(thread, keyPath: \.subagentsEnabled,
                value: enabled, operation: "save subagents setting")
            runtime.invalidateSession(for: thread.runtimeDescriptor)
            errorMessage = nil
        } catch { errorMessage = error.localizedDescription }
    }

}

/// Standalone content for the model popover and detailed settings sheet.
@MainActor
enum ConversationReasoningSettings {
    static func rememberedLevel(_ thread: ChatThread) -> ReasoningStrength {
        let raw = thread.reasoningStrengthStorage?.split(separator: ":").last.map(String.init)
        if let raw, let level = ReasoningStrength(rawValue: raw), level != .none { return level }
        return ThinkingLevelMigration.newChatLevel()
    }

    static func setEnabled(_ enabled: Bool, on thread: ChatThread) {
        let remembered = rememberedLevel(thread)
        if enabled { thread.reasoningStrength = remembered }
        else {
            // An explicit off choice stays explicit while remembering its level.
            thread.reasoningStrengthStorage = "off:" + remembered.rawValue
            thread.thinkingEnabled = false
        }
    }

    static func selectComposerStrength(_ strength: ReasoningStrength, on thread: ChatThread,
                                       binary: Bool, agentBudget: Bool) {
        if binary { setEnabled(strength != .none, on: thread) }
        else if strength == .none, agentBudget { setEnabled(false, on: thread) }
        else { thread.reasoningStrength = strength }
    }

    static func caption(thinkingEnabled: Bool, level: ReasoningStrength, provider: ModelRuntimeProvider?, levelPickerVisible: Bool = false,
                        tokensPerSecond: Double? = nil) -> String? {
        let budget = ReasoningBudgetPolicy.agentTokens(thinkingEnabled: thinkingEnabled, level: level, provider: provider)
        // A template effort level shows a caption only under an owner limit.
        guard provider?.usesAgentReasoningBudget == true || budget != nil else { return nil }
        guard thinkingEnabled, level != .none else { return levelPickerVisible ? nil : ReasoningStrength.none.displayName }
        // The limit is what every Agent step gets, one that plans and one that acts alike.
        let limit = budget.map { ReasoningBudgetPolicy.agentBudgetSummary($0, tokensPerSecond: tokensPerSecond) }
            ?? String(localized: "No limit")
        return levelPickerVisible ? limit : level.displayName + " · " + limit
    }
}

struct ReasoningMenuContent: View {
    @Environment(RuntimeCoordinator.self) private var runtime
    @Environment(ChatStore.self) private var chatStore
    @Environment(ModelLibrary.self) private var modelLibrary
    @Environment(\.chatModelRouting) private var modelRouting
    @Bindable var thread: ChatThread
    let isGenerating: Bool
    var model: DiscoveredModel? = nil
    var allowsUnloadedControls = false
    @State private var errorMessage: String?

    @State private var storedTokensPerSecond: Double?
    private var measuredSpeed: Double? {
        let live = runtime.engine.lastTokensPerSecond
        return selectedModelIsLoaded && live.isFinite && live > 0 ? live : storedTokensPerSecond
    }
    private func levelTitle(_ level: ReasoningStrength) -> String {
        // A menu item names what the level means here ("Low · 4K per step",
        // "Low · 4K per reply"); the caption under the menu adds the time.
        ThinkingMenu.rowTitle(level, provider: controlProvider, agentLike: thread.agentMode)
    }
    private var selectedLoadedModel: DiscoveredModel? {
        ChatModelReadiness.loadedModel(for: thread, runtime: runtime,
            library: modelLibrary, routing: modelRouting)
    }
    private var selectedModel: DiscoveredModel? {
        model ?? (modelRouting == nil ? modelLibrary.selectedModel
            : try? modelRouting?.model(for: thread, library: modelLibrary))
    }
    private var selectedModelIsLoaded: Bool {
        guard let loaded = selectedLoadedModel else { return false }
        return selectedModel.map { loaded.hasSameRuntime(as: $0) } ?? true
    }
    private var controlModel: DiscoveredModel? { selectedLoadedModel ?? (allowsUnloadedControls ? selectedModel : nil) }
    private var controlProvider: ModelRuntimeProvider? {
        if selectedModelIsLoaded { return runtime.engine.provider }
        guard allowsUnloadedControls, let model = selectedModel else { return nil }
        return ModelRuntimeProvider(format: model.packageFormat == .gguf ? .gguf : .mlx,
            packageFormat: model.packageFormat, kind: model.kind, capabilities: model.runtimeCapabilities,
            externalMLX: model.externalEngine != nil)
    }
    private var controlsUnavailable: Bool {
        isGenerating || runtime.runtimeOperationActive || runtime.runSupervisor.hasActiveRun
            || modelLibrary.isPreparingComposer(for: thread.id) || (!selectedModelIsLoaded && !allowsUnloadedControls)
    }
    private var strengths: [ReasoningStrength] { ThinkingMenu.levels(provider: controlProvider) }
    private var required: Bool {
        controlModel?.capabilities.thinkingControl == .unavailable
            && controlModel?.capabilities.reasoningEffortControl == .declared
    }
    private var binaryAvailable: Bool { controlModel?.capabilities.thinkingControl == .declared }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            if !selectedModelIsLoaded && !allowsUnloadedControls {
                Text(Self.coldReasoningNote(capabilities: selectedModel?.capabilities))
                    .font(LLMiniType.caption).foregroundStyle(LLMiniUI.textSecondary)
                    .fixedSize(horizontal: false, vertical: true)
            } else if !strengths.isEmpty {
                Picker("Thinking", selection: Binding(
                    get: { thread.reasoningStrength }, set: { saveStrength($0) }
                )) {
                    ForEach(strengths) { Text(levelTitle($0)).tag($0) }
                }
                .pickerStyle(.menu)
                .disabled(controlsUnavailable)
                .accessibilityIdentifier("model.thinking")
                .conversationGeometrySurface("model-thinking")
                if required {
                    Text("This model always reasons. Choose its reasoning effort.")
                        .font(LLMiniType.caption).foregroundStyle(LLMiniUI.textSecondary)
                    .fixedSize(horizontal: false, vertical: true)
                }
            } else {
                if binaryAvailable && !required {
                    Toggle("Thinking", isOn: Binding(
                        get: { required || thread.thinkingEnabled },
                        set: { saveThinkingEnabled($0) }
                    ))
                    .toggleStyle(.switch)
                    .fixedSize(horizontal: true, vertical: false)
                    .disabled(controlsUnavailable || !binaryAvailable || required)
                    .accessibilityIdentifier("model.thinking")
                    .conversationGeometrySurface("model-thinking")
                }
                Text(required ? String(localized: "This model always reasons.")
                     : !allowsUnloadedControls && runtime.engine.loadedModel == nil ? String(localized: "Load a model to see its reasoning controls.")
                     : binaryAvailable ? String(localized: "Let the model reason before answering. This does not change tool access.")
                     : String(localized: "No adjustable thinking control is available for this model."))
                    .font(LLMiniType.caption).foregroundStyle(LLMiniUI.textSecondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            // One menu (D3): the level is the limit; under it, the time it can take.
            if selectedModelIsLoaded, let caption = ThinkingMenu.caption(
                thread.thinkingEnabled ? thread.reasoningStrength : .none, provider: runtime.engine.provider,
                agentLike: thread.agentMode, tokensPerSecond: measuredSpeed) {
                Text(caption).font(LLMiniType.caption).foregroundStyle(LLMiniUI.textSecondary)
                    .fixedSize(horizontal: false, vertical: true)
                    .accessibilityIdentifier("agent.reasoningBudget")
            }
            if thread.agentMode && !thread.isTemporary && ProjectFolderSelection.presentationPath(thread.projectPath) != nil {
                Toggle("Scheduling tools", isOn: Binding(get: { thread.schedulingToolsEnabled }, set: { value in
                    do { try chatStore.setChatSetting(thread, keyPath: \.schedulingToolsEnabled, value: value, operation: "save scheduling tools setting") }
                    catch { errorMessage = error.localizedDescription }
                }))
                .toggleStyle(.switch)
                .disabled(isGenerating || runtime.runSupervisor.hasActiveRun)
                .accessibilityIdentifier("agent.schedulingTools")
            }
            if let errorMessage {
                Text(errorMessage).font(LLMiniType.caption).foregroundStyle(LLMiniUI.critical)
                    .fixedSize(horizontal: false, vertical: true)
                    .accessibilityIdentifier("model.thinkingError")
            }
        }
        .task(id: controlModel?.id) {
            storedTokensPerSecond = controlModel.flatMap { AgentModelSpeed.measured(model: $0, context: thread.modelContext) }
        }
        .onAppear(perform: normalizeStrength)
        .onChange(of: strengths) { normalizeStrength() }
        .onChange(of: controlsUnavailable) { normalizeStrength() }
    }

    static func coldReasoningNote(capabilities: ModelCapabilities?) -> String {
        if capabilities?.thinkingControl == .unavailable,
           capabilities?.reasoningEffortControl == .declared {
            return String(localized: "This model always reasons. Choose its reasoning effort.")
                + " " + String(localized: "Load the selected model to adjust its reasoning.")
        }
        if capabilities?.thinkingControl == .unavailable,
           capabilities?.reasoningEffortControl == .unavailable {
            return String(localized: "No adjustable thinking control is available for this model.")
        }
        if capabilities?.thinkingControl == .declared || capabilities?.reasoningEffortControl == .declared {
            return String(localized: "Thinking control") + " · "
                + String(localized: "Load the selected model to adjust its reasoning.")
        }
        return String(localized: "Load the selected model to adjust its reasoning.")
    }

    private func normalizeStrength() {
        let available = strengths
        guard !allowsUnloadedControls, !controlsUnavailable, !available.isEmpty,
              thread.messages.isEmpty, thread.runRecords.isEmpty,
              thread.samplingStyleChoiceStorage != nil,
              thread.reasoningStrengthStorage == nil || thread.reasoningStrengthStorage?.hasPrefix("recommended:") == true,
              !available.contains(thread.reasoningStrength) else { return }
        saveStrength(available.contains(.high) ? .high : (available.last ?? .high))
    }

    private func saveStrength(_ strength: ReasoningStrength) {
        guard !controlsUnavailable,
              thread.reasoningStrength != strength || thread.reasoningStrengthStorage?.hasPrefix("recommended:") == true,
              strengths.isEmpty ? (binaryAvailable && !required) : strengths.contains(strength) else { return }
        do {
            try ChatModeSettingsPersistence.save(
                thread, store: chatStore, operation: "save model thinking",
                invalidateSession: { runtime.invalidateSession(for: thread.runtimeDescriptor) }
            ) {
                if strength == .none, controlProvider?.usesAgentReasoningBudget == true {
                    ConversationReasoningSettings.setEnabled(false, on: $0)
                } else { $0.reasoningStrength = strength }
            }
            errorMessage = nil
        } catch { errorMessage = error.localizedDescription }
    }

    private func saveThinkingEnabled(_ enabled: Bool) {
        guard !controlsUnavailable, binaryAvailable, !required,
              thread.thinkingEnabled != enabled else { return }
        do {
            try ChatModeSettingsPersistence.save(thread, store: chatStore, operation: "save model thinking",
                invalidateSession: { runtime.invalidateSession(for: thread.runtimeDescriptor) }) {
                ConversationReasoningSettings.setEnabled(enabled, on: $0)
            }
            errorMessage = nil
        } catch { errorMessage = error.localizedDescription }
    }
}

/// Application access is an independent, first-class composer control.
struct TaskAccessControl: View {
    @Environment(RuntimeCoordinator.self) private var runtime
    @Bindable var thread: ChatThread
    @State private var expanded = false

    var body: some View {
        let access = runtime.computerApps.access(for: thread.runtimeDescriptor)
        Button { expanded = true } label: {
            LLMiniModeChipLabel(title: access?.applicationName ?? "Computer", systemImage: "display")
        }
        .buttonStyle(.plain)
        .llminiModeControlFrame(flexible: true)
        .background(LLMiniModePillBackground(active: access != nil))
        .foregroundStyle(access == nil ? LLMiniUI.textSecondary : LLMiniUI.accent)
        .accessibilityIdentifier("task.access")
        .accessibilityLabel("Computer")
        .accessibilityValue(access.map { String(localized: "\($0.applicationName) allowed in this chat") } ?? String(localized: "Off"))
        .help(access.map { String(localized: "\($0.applicationName) is available in this chat. Open to change or turn off app access.") }
              ?? String(localized: "Let LLMmini work in an app. Choose the app, then write your task."))
        .popover(isPresented: $expanded, arrowEdge: .bottom) {
            ComputerAppAccessPanel(thread: thread)
        }
    }
}

struct TaskAccessPanel: View {
    @Environment(RuntimeCoordinator.self) private var runtime
    @Environment(ChatStore.self) private var chatStore
    @Bindable var thread: ChatThread
    var folderAccessFirst = false
    @State private var projectChooserRequest: UUID?
    @State private var projectRebindRequest: ProjectRebindRequest?
    @State private var refreshedPermissions: ComputerPermissionState?
    @State private var preparation: ComputerWindowPreparation?
    @State private var candidates: [ComputerWindowIdentity] = []
    @State private var preparationTask: Task<Void, Never>?
    @State private var isPreparing = false
    @State private var errorMessage: String?

    private var permissions: ComputerPermissionState {
        refreshedPermissions ?? runtime.computerUse.permissionState
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            if !candidates.isEmpty {
                ComputerTargetPicker(windows: candidates, isPreparing: isPreparing,
                                     onSelect: select, onCancel: cancelSelection)
            } else {
                ScrollView {
                    VStack(alignment: .leading, spacing: 12) {
                        if folderAccessFirst {
                            folderAccessSection
                        } else {
                            computerSection
                            Divider()
                            folderAccessSection
                        }
                        if let errorMessage {
                            Text(errorMessage).font(LLMiniType.caption).foregroundStyle(LLMiniUI.critical)
                                .fixedSize(horizontal: false, vertical: true)
                                .accessibilityIdentifier("computer.setupError")
                        }
                    }
                    .padding(LLMiniUI.Space.md)
                }
                .llminiPopoverWidth(380).frame(height: 560)
            }
        }
        .onAppear(perform: refreshPermissions)
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.didBecomeActiveNotification)) { _ in
            refreshPermissions()
        }
        .onDisappear(perform: cancelSelection)
        .onChange(of: runtime.engine.loadedModel?.id) { _, _ in cancelSelection() }
        .onChange(of: thread.projectPath) { _, _ in cancelSelection() }
        .onChange(of: thread.agentMode) { _, _ in cancelSelection() }
        .onChange(of: thread.projectContextEnabled) { _, _ in cancelSelection() }
        .onChange(of: thread.workspaceAccessMode) { _, _ in cancelSelection() }
    }

    @ViewBuilder
    private var computerSection: some View {
        Text("Computer Use").font(LLMiniType.section)
        if let target = runtime.computerUse.target(for: thread.runtimeDescriptor) {
            Label("Selected window: \(target.displayName)", systemImage: "display")
                .font(LLMiniType.caption)
                .fixedSize(horizontal: false, vertical: true)
        } else {
            Text("Off — choose a window before sending a Computer task.")
                .font(LLMiniType.caption)
        }
        Text("1. Grant any missing access below.\n2. Choose the window to use.\n3. Send your task, then approve each inspection or action.")
            .font(LLMiniType.caption).foregroundStyle(LLMiniUI.textSecondary)
            .fixedSize(horizontal: false, vertical: true)
        permissionRow(String(localized: "Screen Recording"), granted: permissions.screenCapture)
        permissionRow(String(localized: "Accessibility"), granted: permissions.accessibility)
        if let reason = runtime.computerPreparationUnavailableReason(for: thread.runtimeDescriptor) {
            Text(reason).font(LLMiniType.caption).foregroundStyle(LLMiniUI.textSecondary)
        }
        HStack {
            Button("Request Access…", action: requestAccess)
                .accessibilityIdentifier("computer.requestAccess")
                .disabled(permissions.isReady || setupUnavailable)
            Button("Refresh status", action: refreshPermissions)
                .accessibilityIdentifier("computer.refreshPermissions")
        }
        HStack {
            Button("Choose Window…", action: chooseWindow)
                .accessibilityIdentifier("computer.chooseWindow")
                .disabled(!permissions.isReady || setupUnavailable)
            if runtime.computerUse.target(for: thread.runtimeDescriptor) != nil {
                Button("Turn Off") {
                    do { try runtime.disarmComputerUse(for: thread.runtimeDescriptor) }
                    catch { errorMessage = error.localizedDescription }
                }
                .accessibilityIdentifier("computer.disarm")
                .disabled(!runtime.canStartMemorySave)
            }
        }
        if isPreparing { ProgressView("Checking windows…").controlSize(.small) }
        Text("Computer Use turns off when the task ends. Choose a window again for another task; Resume requires the same still-open window. Selection and previews stay in memory only.")
            .font(LLMiniType.micro).foregroundStyle(LLMiniUI.textSecondary)
            .fixedSize(horizontal: false, vertical: true)
        if let preview = runtime.computerUse.preview(for: thread.runtimeDescriptor) {
            ComputerPreviewView(preview: preview)
                .accessibilityIdentifier("computer.transientPreview")
        }
    }

    @ViewBuilder
    private var folderAccessSection: some View {
        Text("Task access").font(LLMiniType.section)
        ProjectControl(thread: thread, isGenerating: !runtime.canStartMemorySave,
            projectRebindRequest: $projectRebindRequest, showsConnectedApp: false,
            chooseFolderRequest: projectChooserRequest)
        TaskAccessMenu(thread: thread, isGenerating: !runtime.canStartMemorySave || projectRebindRequest != nil,
            onChooseProject: { projectChooserRequest = UUID() })
    }

    private var setupUnavailable: Bool {
        isPreparing || runtime.computerPreparationUnavailableReason(for: thread.runtimeDescriptor) != nil
    }

    private func refreshPermissions() {
        let current = runtime.computerUse.permissionState
        refreshedPermissions = current
        if !current.isReady {
            cancelSelection()
            // Revocation removes future selection and the in-memory preview.
            // A running operation retains its frozen target and checks live
            // permissions before publishing or acting; cleanup joins it.
            runtime.invalidateComputerUse(for: thread.runtimeDescriptor)
            if let warning = runtime.computerPersistenceWarning { errorMessage = warning }
        }
    }

    private func permissionRow(_ title: String, granted: Bool) -> some View {
        Label("\(title): \(granted ? String(localized: "Granted") : String(localized: "Required"))", systemImage: granted ? "checkmark.circle" : "exclamationmark.circle")
            .font(LLMiniType.caption)
    }

    private func requestAccess() {
        errorMessage = nil
        do {
            refreshedPermissions = try runtime.requestComputerAccess(for: thread.runtimeDescriptor)
            if refreshedPermissions?.isReady != true {
                errorMessage = String(localized: "Grant the required access in macOS System Settings, then return and select Refresh status. LLMmini has not selected a window.")
            }
        } catch { errorMessage = error.localizedDescription }
    }

    private func chooseWindow() {
        cancelSelection()
        errorMessage = nil
        do {
            let request = try runtime.beginComputerWindowSelection(for: thread.runtimeDescriptor)
            preparation = request
            isPreparing = true
            preparationTask = Task { @MainActor in
                do {
                    let windows = try await runtime.listComputerWindows(for: request, thread: thread.runtimeDescriptor)
                    guard preparation == request, !Task.isCancelled else { return }
                    candidates = windows
                    isPreparing = false
                    if windows.isEmpty { errorMessage = String(localized: "No permitted windows are available. Open a harmless document window and try again.") }
                } catch {
                    guard preparation == request else { return }
                    isPreparing = false
                    errorMessage = error.localizedDescription
                }
            }
        } catch { errorMessage = error.localizedDescription }
    }

    private func select(_ target: ComputerWindowIdentity) {
        guard let request = preparation, !isPreparing else { return }
        isPreparing = true
        preparationTask = Task { @MainActor in
            do {
                try await runtime.armComputerTarget(target, preparation: request, for: thread.runtimeDescriptor)
                guard preparation == request, !Task.isCancelled else { return }
                candidates = []
                preparation = nil
                isPreparing = false
                errorMessage = nil
            } catch {
                guard preparation == request else { return }
                candidates = []
                isPreparing = false
                errorMessage = error.localizedDescription
            }
        }
    }

    private func cancelSelection() {
        preparationTask?.cancel()
        preparationTask = nil
        if let preparation { runtime.computerUse.cancelPreparation(preparation) }
        preparation = nil
        candidates = []
        isPreparing = false
    }
}

struct ComputerTargetPicker: View {
    let windows: [ComputerWindowIdentity]
    var isPreparing = false
    let onSelect: (ComputerWindowIdentity) -> Void
    let onCancel: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            Label("Choose a window for this task", systemImage: "display")
                .font(LLMiniType.section)
            Text("Only this window can be inspected or controlled. The selection is cleared when the task finishes.")
                .font(LLMiniType.body)
                .foregroundStyle(LLMiniUI.textSecondary)

            List(windows) { window in
                Button {
                    onSelect(window)
                } label: {
                    VStack(alignment: .leading, spacing: 3) {
                        Text(window.applicationName)
                            .fontWeight(.medium)
                        Text(window.windowTitle.isEmpty ? String(localized: "Untitled window") : window.windowTitle)
                            .font(LLMiniType.caption)
                            .foregroundStyle(LLMiniUI.textSecondary)
                            .lineLimit(2)
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .disabled(isPreparing)
                .accessibilityLabel("Select window: \(window.displayName)")
                .accessibilityIdentifier("computer.window.\(window.id)")
            }
            .frame(minHeight: 260)

            HStack {
                if isPreparing { ProgressView("Validating window…").controlSize(.small) }
                Spacer()
                Button("Cancel", role: .cancel, action: onCancel)
                    .accessibilityIdentifier("computer.cancelSelection")
            }
        }
        .padding(20)
        .llminiSheetSize(width: 520, height: 400)
    }
}

struct ComputerPreviewView: View {
    let preview: ComputerPreview

    var body: some View {
        if let image = NSImage(data: preview.imageData) {
            VStack(alignment: .leading, spacing: 6) {
                HStack {
                    Label("Transient Computer preview", systemImage: "eye")
                    Spacer()
                    Text(preview.targetName)
                        .lineLimit(1)
                }
                .font(LLMiniType.caption)
                .foregroundStyle(LLMiniUI.textSecondary)
                Image(nsImage: image)
                    .resizable()
                    .scaledToFit()
                    .frame(maxHeight: 180)
                    .clipShape(RoundedRectangle(cornerRadius: LLMiniUI.Radius.md))
                    .overlay(
                        RoundedRectangle(cornerRadius: LLMiniUI.Radius.md)
                            .strokeBorder(.quaternary)
                    )
                Text("Held in memory only; not saved to chat history or disk.")
                    .font(LLMiniType.micro)
                    .foregroundStyle(LLMiniUI.textTertiary)
            }
        }
    }
}

struct AgentChoiceCard: View {
    let request: AgentChoiceRequest
    let onAnswer: (String) -> Void
    @State private var answer = ""

    var body: some View {
        VStack(alignment: .leading, spacing: LLMiniUI.Space.md) {
            Text(verbatim: request.question.question)
                .fixedSize(horizontal: false, vertical: true)
            ConversationActionsLayout(spacing: LLMiniUI.Space.sm) {
                ForEach(request.question.options, id: \.self) { option in
                    Button { onAnswer(option) } label: {
                        Text(verbatim: option)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                    .buttonStyle(.bordered)
                }
            }
            if request.question.allowFreeText {
                TextField("Your answer", text: Binding(get: { answer }, set: { value in
                    if value.utf8.count <= AgentChoiceQuestion.maximumAnswerBytes { answer = value }
                }))
                .textFieldStyle(.roundedBorder)
                .onSubmit {
                    guard request.canResolve(.answered(answer)) else { return }
                    onAnswer(answer)
                }
                .accessibilityIdentifier("agent-question-answer")
            }
        }
        .font(LLMiniType.body)
        .controlSize(.small)
        .padding(LLMiniUI.Space.lg)
        .frame(maxWidth: .infinity, alignment: .leading)
        .llminiSurface()
        .accessibilityIdentifier("agent-question-card")
    }
}

/// The first question about commands, in the permission window's language:
/// one sentence, one line of explanation, one main button (the recommended
/// choice) and two quiet ones.
struct FirstCommandAccessCard: View {
    let choose: (CommandHandlingChoice) -> Void
    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            Text("How should commands be allowed?")
                .font(.system(size: 14, weight: .semibold))
                .foregroundStyle(LLMiniUI.textPrimary)
                .fixedSize(horizontal: false, vertical: true)
            Text("The agent can run commands in your project folder. Choose how you want to handle them. You can change this at any time in the access menu.")
                .font(.system(size: 13))
                .foregroundStyle(LLMiniUI.textSecondary)
                .fixedSize(horizontal: false, vertical: true)
                .padding(.top, 5)
            ConversationActionsLayout(spacing: LLMiniUI.Space.sm) {
                Button("Work freely in the project folder") { choose(.project) }
                    .buttonStyle(ApprovalButtonStyle(main: true))
                    .accessibilityHint(String(localized: "Recommended"))
                    .accessibilityIdentifier("commands.project")
                    .conversationGeometrySurface("commands.project")
                Button("Ask every time") { choose(.ask) }
                    .buttonStyle(ApprovalButtonStyle()).accessibilityIdentifier("commands.ask")
                    .conversationGeometrySurface("commands.ask")
                Button("No commands") { choose(.none) }
                    .buttonStyle(ApprovalButtonStyle()).accessibilityIdentifier("commands.none")
                    .conversationGeometrySurface("commands.none")
            }
            .padding(.top, 14)
            Text("Recommended: work freely in the project folder.")
                .font(.system(size: 12))
                .foregroundStyle(LLMiniUI.textMuted)
                .fixedSize(horizontal: false, vertical: true)
                .padding(.top, 8)
        }
        .padding(.horizontal, 18).padding(.top, 16).padding(.bottom, 16)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(LLMiniUI.raised, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: 12, style: .continuous).strokeBorder(LLMiniUI.divider))
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("commands.firstChoice")
        .conversationGeometrySurface("commands.firstChoice")
    }
}

/// Explains the existing fail-closed choice gate without changing saved access.
/// A nil model can also mean a missing/invalid saved route, so it must not grant
/// permissions. Scanning/preparation only changes the explanation, not the gate.
enum ProjectPermissionLockReason: String, CaseIterable {
    case missingProject, unsupportedModel, unavailableModel, resolvingModel

    static func resolve(hasProject: Bool, supportsAgent: Bool?,
                        isResolvingModel: Bool = false) -> Self? {
        guard hasProject else { return .missingProject }
        guard let supportsAgent else { return isResolvingModel ? .resolvingModel : .unavailableModel }
        return supportsAgent ? nil : .unsupportedModel
    }

    var message: String {
        switch self {
        case .missingProject: String(localized: "Choose a project folder to change permissions.")
        case .unsupportedModel: String(localized: "This model does not support Agent.")
        case .unavailableModel: String(localized: "No model is available for this chat.")
        case .resolvingModel: String(localized: "Checking model availability…")
        }
    }
}

/// The explanation and remedy remain enabled while only the choices are locked.
/// Shared verbatim with the isolated native snapshot/accessibility harness.
struct ProjectPermissionSelectionContent: View {
    let selection: ProjectAccessMode
    let select: (ProjectAccessMode) -> Void
    let lockReason: ProjectPermissionLockReason?
    var canChooseProject = true
    let chooseProject: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            if let lockReason {
                VStack(alignment: .leading, spacing: LLMiniUI.Space.sm) {
                    Text(lockReason.message)
                        .font(LLMiniType.caption).foregroundStyle(LLMiniUI.textSecondary)
                        .fixedSize(horizontal: false, vertical: true)
                        .accessibilityIdentifier("access.lockReason")
                        .accessibilitySortPriority(2)
                    if lockReason == .missingProject {
                        Button("Choose project folder…", action: chooseProject)
                            .keyboardShortcut(.defaultAction)
                            .font(LLMiniType.control)
                            .disabled(!canChooseProject)
                            .accessibilityIdentifier("access.chooseProject")
                            .accessibilitySortPriority(1)
                    } else {
                        Text("Choose a model with Agent support in the model picker next to Send.")
                            .font(LLMiniType.caption).foregroundStyle(LLMiniUI.textSecondary)
                            .fixedSize(horizontal: false, vertical: true)
                            .accessibilityIdentifier("access.chooseModelHint")
                            .accessibilitySortPriority(1)
                    }
                }
                .padding(.horizontal, 8).padding(.top, 4)
            }
            ProjectPermissionChoices(selection: selection, select: select)
                .disabled(lockReason != nil)
        }
        .accessibilityElement(children: .contain)
    }
}

/// One access level as the popover lists it: an icon, the name, one short
/// line, and whether it is the chat's.
struct ProjectPermissionRow: Identifiable, Equatable {
    static let modes: [ProjectAccessMode] = [.askBeforeChanges, .allowFileEdits, .allowCommands]

    let mode: ProjectAccessMode
    let isSelected: Bool
    let title: String
    /// One line; the long explanation is behind "Details".
    let summary: String

    /// The row in the interface language. A test passes another language's words.
    init(mode: ProjectAccessMode, isSelected: Bool, title: String? = nil, summary: String? = nil) {
        self.mode = mode
        self.isSelected = isSelected
        self.title = title ?? mode.title
        self.summary = summary ?? Self.summary(of: mode)
    }

    static func summary(of mode: ProjectAccessMode) -> String {
        switch mode {
        case .chatOnly: mode.detail
        case .askBeforeChanges: String(localized: "Asks before edits and commands")
        case .allowFileEdits: String(localized: "Works freely inside the folder")
        case .allowCommands: String(localized: "No questions. Commands can change any file")
        }
    }

    var id: String { mode.rawValue }
    var symbol: String {
        switch mode {
        case .chatOnly: mode.symbol
        case .askBeforeChanges: "hand.raised"
        case .allowFileEdits: "folder"
        case .allowCommands: ProjectAccessChipLabel.warningSymbol
        }
    }
    /// Full access: the triangle in the warning colour; its name stays ink.
    var isWarning: Bool { mode == .allowCommands }

    static func rows(selection: ProjectAccessMode) -> [Self] {
        modes.map { Self(mode: $0, isSelected: $0 == selection) }
    }
}

/// The three access levels, like the composer's mode menu: a row each, the
/// chosen one filled and checked. The whole row is the click target; with the
/// group focused, the arrow keys choose the level above or below.
/// Shared by the composer popover and native rendering fixtures.
struct ProjectPermissionChoices: View {
    let selection: ProjectAccessMode
    let select: (ProjectAccessMode) -> Void
    @Environment(\.isEnabled) private var isEnabled

    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            ForEach(ProjectPermissionRow.rows(selection: selection)) { row in
                ProjectPermissionModeRow(row: row) { select(row.mode) }
                    .accessibilityIdentifier("access.\(row.mode.rawValue)")
            }
        }
        .focusable(isEnabled)
        .focusEffectDisabled()
        .onMoveCommand { direction in
            guard isEnabled, let index = ProjectPermissionRow.modes.firstIndex(of: selection) else { return }
            switch direction {
            case .up where index > 0: select(ProjectPermissionRow.modes[index - 1])
            case .down where index + 1 < ProjectPermissionRow.modes.count: select(ProjectPermissionRow.modes[index + 1])
            default: break
            }
        }
        .accessibilityElement(children: .contain)
        .accessibilityLabel(String(localized: "Project permissions"))
    }
}

struct ProjectPermissionModeRow: View {
    let row: ProjectPermissionRow
    let action: () -> Void
    @State private var hovering = false
    @Environment(\.isEnabled) private var isEnabled

    /// The chosen row is filled at a glance in both appearances; a hovered
    /// one more faintly.
    private var fill: Color {
        if row.isSelected { return LLMiniUI.control.opacity(0.62) }
        return hovering && isEnabled ? LLMiniUI.field : .clear
    }

    var body: some View {
        Button(action: action) {
            HStack(alignment: .top, spacing: 10) {
                Image(systemName: row.symbol)
                    .font(.system(size: 13))
                    .foregroundStyle(row.isWarning ? LLMiniUI.warning : LLMiniUI.textSecondary)
                    .frame(width: 18, height: 17)
                VStack(alignment: .leading, spacing: 1) {
                    Text(verbatim: row.title)
                        .font(LLMiniType.control)
                        .foregroundStyle(LLMiniUI.textPrimary)
                        .lineLimit(1)
                    Text(verbatim: row.summary)
                        .font(LLMiniType.caption)
                        .foregroundStyle(LLMiniUI.textSecondary)
                        .fixedSize(horizontal: false, vertical: true)
                        .multilineTextAlignment(.leading)
                }
                Spacer(minLength: 8)
                Image(systemName: "checkmark")
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundStyle(LLMiniUI.accent)
                    .frame(height: 17)
                    .opacity(row.isSelected ? 1 : 0)
            }
            .padding(.horizontal, 8).padding(.vertical, 5)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(RoundedRectangle(cornerRadius: 7, style: .continuous).fill(fill))
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .onHover { hovering = $0 }
        .pointerStyle(.link)
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(row.title)
        .accessibilityHint(row.summary)
        .accessibilityAddTraits(row.isSelected ? [.isButton, .isSelected] : .isButton)
    }
}

/// "Run commands" is the positive form of the stored "commands disabled":
/// on means commands may run.
enum RunCommandsSwitch {
    static func isOn(commandsDisabled: Bool?) -> Bool { commandsDisabled != true }

    /// - Parameters:
    ///   - commandsDisabled: the stored value.
    ///   - save: stores "commands disabled", the inverse of the switch.
    static func binding(commandsDisabled: @escaping () -> Bool?, save: @escaping (Bool) -> Void) -> Binding<Bool> {
        Binding(get: { isOn(commandsDisabled: commandsDisabled()) }, set: { on in save(!on) })
    }
}

/// A switch of the popover: its label on the left, the switch on the right.
struct ProjectPermissionSwitchRow: View {
    let title: String
    @Binding var isOn: Bool
    let identifier: String

    var body: some View {
        HStack(spacing: 10) {
            Text(verbatim: title)
                .font(LLMiniType.body)
                .foregroundStyle(LLMiniUI.textPrimary)
                .lineLimit(1)
                .accessibilityHidden(true)
            Spacer(minLength: 8)
            Toggle(title, isOn: $isOn)
                .labelsHidden()
                .toggleStyle(.switch)
                .controlSize(.small)
                .accessibilityIdentifier(identifier)
        }
        .padding(.horizontal, 8)
        .frame(minHeight: 24)
    }
}

/// "Git data and instruction files always ask.  Details": what asks in every
/// mode, and the link that opens the long explanations in place.
struct ProjectPermissionFootnote: View {
    @Binding var showsDetails: Bool
    var text = String(localized: "Git data and instruction files always ask.")
    var details = String(localized: "Details")
    var less = String(localized: "Show less")

    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: 8) {
            Text(verbatim: text)
                .foregroundStyle(LLMiniUI.textSecondary)
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityIdentifier("access.protectedNote")
            Spacer(minLength: 0)
            Button(showsDetails ? less : details) { showsDetails.toggle() }
                .buttonStyle(.plain)
                .foregroundStyle(LLMiniUI.accent)
                .pointerStyle(.link)
                .fixedSize()
                .accessibilityValue(showsDetails ? String(localized: "Expanded") : String(localized: "Collapsed"))
                .accessibilityIdentifier("access.details")
        }
        .font(LLMiniType.caption)
        .padding(.horizontal, 8)
    }
}

/// "Project permissions": the three levels, a hairline, the switches, a
/// hairline, and one quiet line about what always asks, whose "Details"
/// opens the long explanations in place. About half as tall as the radio
/// list with paragraphs it replaced.
struct ProjectPermissionsPanel: View {
    struct Note: Equatable {
        let text: String
        let isCritical: Bool
    }

    static let width: CGFloat = 330

    let selection: ProjectAccessMode
    let select: (ProjectAccessMode) -> Void
    var lockReason: ProjectPermissionLockReason? = nil
    var canChooseProject = true
    var chooseProject: () -> Void = {}
    @Binding var runCommands: Bool
    var showsAgentSwitches = true
    @Binding var subagents: Bool
    @Binding var projectMemory: Bool
    var agentSwitchesDisabled = false
    var errorMessage: String? = nil
    var notes: [Note] = []
    /// The long explanations are open: a test sets it to draw them.
    @State var showsDetails = false

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            if let errorMessage {
                Text(errorMessage).font(LLMiniType.caption).foregroundStyle(LLMiniUI.critical)
                    .fixedSize(horizontal: false, vertical: true)
                    .padding(.horizontal, 8)
            }
            ProjectPermissionSelectionContent(selection: selection, select: select, lockReason: lockReason,
                                              canChooseProject: canChooseProject, chooseProject: chooseProject)
            hairline
            VStack(alignment: .leading, spacing: 2) {
                ProjectPermissionSwitchRow(title: String(localized: "Run commands"), isOn: $runCommands,
                                           identifier: "access.noCommands")
                if showsAgentSwitches {
                    Group {
                        ProjectPermissionSwitchRow(title: String(localized: "Subagents"), isOn: $subagents,
                                                   identifier: "agent.subagents")
                        ProjectPermissionSwitchRow(title: String(localized: "Project memory"), isOn: $projectMemory,
                                                   identifier: "agent.projectMemory")
                    }
                    .disabled(agentSwitchesDisabled)
                }
            }
            hairline
            ProjectPermissionFootnote(showsDetails: $showsDetails)
            if showsDetails { details }
            ForEach(notes, id: \.text) { note in
                Text(verbatim: note.text).font(LLMiniType.caption)
                    .foregroundStyle(note.isCritical ? LLMiniUI.critical : LLMiniUI.warning)
                    .fixedSize(horizontal: false, vertical: true)
                    .padding(.horizontal, 8)
            }
        }
        .padding(8)
        .frame(width: Self.width, alignment: .leading)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("access.panel")
    }

    private var hairline: some View {
        Rectangle().fill(LLMiniUI.hairline).frame(height: 1).padding(.horizontal, 8)
    }

    /// The long explanations the rows used to carry, in place.
    private var details: some View {
        VStack(alignment: .leading, spacing: 8) {
            ForEach(ProjectPermissionRow.modes) { mode in
                VStack(alignment: .leading, spacing: 2) {
                    Text(verbatim: mode.title).font(LLMiniType.captionStrong).foregroundStyle(LLMiniUI.textPrimary)
                    Text(verbatim: mode.detail).font(LLMiniType.caption).foregroundStyle(LLMiniUI.textSecondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
                .accessibilityElement(children: .combine)
            }
        }
        .padding(.horizontal, 8).padding(.bottom, 4)
        .accessibilityIdentifier("access.detailsText")
    }
}

/// The composer's access control: the access level as plain text. Full
/// access carries a small triangle instead of a colour.
struct ProjectAccessChipLabel: View {
    static let warningSymbol = "exclamationmark.triangle"
    let title: String
    var symbol: String? = nil
    let commandsDisabled: Bool
    var body: some View {
        ComposerTextControlLabel(
            title: commandsDisabled ? title + " · " + String(localized: "No commands") : title,
            systemImage: symbol)
    }
}

/// Shown beside the access control for a few seconds after Full access is
/// chosen. The access menu's Full access row says the same.
struct ComposerAccessNotice: View {
    static let visibleSeconds: Double = 6
    var body: some View {
        Text("Commands can change any file.")
            .font(LLMiniType.caption)
            .foregroundStyle(LLMiniUI.textSecondary)
            .lineLimit(2)
            .fixedSize(horizontal: false, vertical: true)
            .accessibilityIdentifier("access.fullNotice")
    }
}
