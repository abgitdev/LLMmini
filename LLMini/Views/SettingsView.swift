import SwiftUI
import AppKit
import UniformTypeIdentifiers

struct EraseAllChatsAction: Sendable {
    let perform: @MainActor @Sendable (Bool) async throws -> String
}

struct ArchivedChatsActions: Sendable {
    let store: ChatStore
    let restore: @MainActor @Sendable (Set<ChatThread>) -> Void
    let delete: @MainActor @Sendable (Set<ChatThread>) async throws -> String
}

private struct ArchivedChatsEnvironmentKey: EnvironmentKey {
    static let defaultValue: ArchivedChatsActions? = nil
}

private struct EraseAllChatsEnvironmentKey: EnvironmentKey {
    static let defaultValue: EraseAllChatsAction? = nil
}

extension EnvironmentValues {
    var archivedChats: ArchivedChatsActions? {
        get { self[ArchivedChatsEnvironmentKey.self] }
        set { self[ArchivedChatsEnvironmentKey.self] = newValue }
    }

    var eraseAllChats: EraseAllChatsAction? {
        get { self[EraseAllChatsEnvironmentKey.self] }
        set { self[EraseAllChatsEnvironmentKey.self] = newValue }
    }
}

// Presentation-only names: persisted category identifiers and model instructions stay unchanged.
extension PersonaCategory {
    var settingsDisplayName: String {
        switch self {
        case .general: String(localized: "General")
        case .engineering: String(localized: "Engineering")
        case .review: String(localized: "Review")
        case .writing: String(localized: "Writing")
        case .research: String(localized: "Research")
        case .product: String(localized: "Product")
        case .marketing: String(localized: "Marketing")
        }
    }
}

private extension PersonaToolCapability {
    var settingsDisplayName: String {
        switch self {
        case .workspaceFiles: String(localized: "Workspace files")
        case .codeSearch: String(localized: "Code search")
        case .skillLookup: String(localized: "Skill lookup")
        case .gitInspection: String(localized: "Git inspection")
        }
    }
}

struct SettingsView: View {
    enum Section: String, CaseIterable, Hashable {
        case general, setup, models, memory, skills, mcp, personas, performance, privacy

        var title: String {
            switch self {
            case .general: String(localized: "General")
            case .setup: String(localized: "Setup")
            case .models: String(localized: "Models")
            case .memory: String(localized: "Memory")
            case .skills: String(localized: "Skills")
            case .mcp: "MCP"
            case .personas: String(localized: "Personas")
            case .performance: String(localized: "Performance")
            case .privacy: String(localized: "Privacy")
            }
        }

        var symbol: String {
            switch self {
            case .general: "gearshape"
            case .setup: "checklist"
            case .models: "cpu"
            case .memory: "text.alignleft"
            case .skills: "sparkles"
            case .mcp: "puzzlepiece.extension"
            case .personas: "person.2"
            case .performance: "gauge.with.dots.needle.33percent"
            case .privacy: "lock"
            }
        }

        var searchTerms: String {
            switch self {
            case .general: "language appearance theme auto eye animation motion " + String(localized: "Eye animation")
            case .models: "folder source adapter library weights"
            case .memory: "instructions personal project facts prompt cache disk chat archive delete erase"
            case .skills: "install import skill"
            case .mcp: "mcp server tools command connection"
            case .personas: "roles expert critic chair"
            case .performance: "generation style temperature top-p context cache memory guardrail idle unload"
            case .setup:
                "readiness permissions privacy screen recording accessibility microphone speech models folder Apple Silicon macOS Xcode command line tools swift git python MLX adapters install "
                    + String(localized: "permissions privacy screen recording accessibility microphone speech")
                    + " " + String(localized: "readiness models folder command line tools adapters install")
            case .privacy: "journal local data diagnostics temporary facts knowledge uninstall remove trash "
                + String(localized: "Uninstall LLMmini…")
            }
        }
    }
    var initialSection: Section? = nil
    var mcpReadyEntries: [MCPReadyEntry]? = nil
    var replayIntroduction: (() -> Void)? = nil
    /// The permissions of the Setup page, and the app's restart. Tests pass
    /// their own, so that nothing asks macOS and no test host restarts.
    var permissions: MacOSPermissions = .shared
    var relaunch: @MainActor () -> Void = { AppLanguagePolicy.relaunch() }
    @Environment(ModelLibrary.self) private var library
    @Environment(RuntimeCoordinator.self) private var runtime
    @Environment(AppSkillLibrary.self) private var skillLibrary
    @Environment(AppPersonaLibrary.self) private var personaLibrary
    @Environment(\.dismiss) private var dismiss
    @Environment(\.archivedChats) private var archivedChats
    @Environment(\.eraseAllChats) private var eraseAllChats
    @Environment(\.appUpdates) private var updates

    @State private var paths: [String] = []
    @State private var modelSourceError: String?
    @State private var setupOptional: SetupOptionalReadiness?
    @State private var setupRefreshRevision = 0
    @State private var showsEngineSetup = false
    @State private var requestingToolInstall = false
    @State private var toolInstallFailed = false
    @State private var showsIdleRules = false
    @State private var skillMessage: String?
    @State private var skillError: String?
    @State private var skillPendingDeletion: InstalledAppSkill?
    @State private var skillDeletionKeepsFiles = true
    @State private var skillOperationTask: Task<Void, Never>?
    @State private var skillOperationActive = false
    @State private var skillProposedFolder: URL?
    @State private var showsSkillCreation = false
    @State private var personaMessage: String?
    @State private var personaError: String?
    @State private var personaEditorRequest: PersonaEditorRequest?
    @State private var personaPendingDeletion: PersonaPreset?
    @State private var skillDropIsTargeted = false
    @State private var pendingLanguage: AppLanguagePolicy.Language?
    @State private var chosenLanguage = AppLanguagePolicy.chosenIdentifier()
    @State private var selectedSection: Section = .general
    @State private var settingsSearch = ""
    @State private var showsRuntimeAdapters = false
    @State private var showsEraseAllChats = false
    @State private var includesManualMemoryFacts = true
    @State private var isErasingChats = false
    @State private var chatErasureMessage: String?
    @State private var promptCacheBytes: Int64 = 0
    @State private var showsClearPromptCache = false
    @State private var isClearingPromptCache = false
    @State private var promptCacheError: String?
    @State private var showsUninstall = false
    @State private var uninstallMessage: String?

    @AppStorage(LocalLifecycleJournal.preferenceKey) private var lifecycleJournalEnabled = false
    @AppStorage(GGUFContextPreference.key) private var ggufContextTokens = GGUFContextPreference.automatic
    /// The level a new chat starts with; empty is the app's own choice (D3).
    @AppStorage(ThinkingLevelMigration.defaultLevelKey) private var newChatThinking = ""
    @AppStorage(ChatDefaults.Key.historyLimit) private var defaultHistoryLimit = ChatGenerationDefaults.historyLimit
    /// Empty is intentional: it means this installation still only has the
    /// old Boolean preference, which maps to 8-bit for migration.
    @AppStorage(ChatDefaults.Key.kvCacheMode) private var defaultKVCacheModeRaw = ""
    @AppStorage(ChatDefaults.Key.kvGroupSize) private var defaultKVGroupSize = ChatGenerationDefaults.kvGroupSize
    @AppStorage(ChatDefaults.Key.quantizedKVStart) private var defaultQuantizedKVStart = ChatGenerationDefaults.quantizedKVStart
    @AppStorage(ChatDefaults.Key.maxKVSize) private var defaultMaxKVSize = ChatGenerationDefaults.maxKVSize
    @AppStorage(ChatDefaults.Key.quantizedKV) private var defaultQuantizedKV = ChatGenerationDefaults.quantizedKV

    private var lifecycleJournalSettings: some View {
        LocalLifecycleJournalSettings(enabled: $lifecycleJournalEnabled,
            onChange: { LocalLifecycleJournal.shared.setEnabled($0) },
            showJournal: { NSWorkspace.shared.activateFileViewerSelecting([LocalLifecycleJournal.shared.fileURL]) })
    }

    private var kvCacheControlsUnavailable: Bool { runtime.engine.isGGUFLoaded }

    private var selectedDefaultKVCacheMode: KVCacheMode {
        KVCacheMode(rawValue: defaultKVCacheModeRaw)
            ?? (defaultQuantizedKV ? .quantized8Bit : .off)
    }

    private var defaultKVCacheModeBinding: Binding<KVCacheMode> {
        Binding(
            get: { selectedDefaultKVCacheMode },
            set: { mode in
                defaultKVCacheModeRaw = mode.rawValue
                // Keep the predecessor key consistent for migration / a safe
                // rollback to a prior application version.
                defaultQuantizedKV = mode.isQuantized
            }
        )
    }

    var body: some View {
        VStack(spacing: 0) {
            HStack {
                Text("Settings")
                    .font(LLMiniType.title)
                    .foregroundStyle(LLMiniUI.ink)
                Spacer()
                Text(buildLabel)
                    .font(LLMiniType.metric)
                    .foregroundStyle(LLMiniUI.inkMuted)
            }
            .padding(.horizontal, LLMiniUI.Space.five)
            .frame(height: 52)
            .background(LLMiniUI.raised)

            HStack(spacing: 0) {
                settingsSidebar
                Rectangle().fill(LLMiniUI.line).frame(width: 1)
                ScrollView {
                    settingsSectionContent
                        .frame(maxWidth: .infinity, alignment: .topLeading)
                }
                .frame(minWidth: 0, maxWidth: .infinity)
                .scrollIndicators(.automatic)
                .id(selectedSection)
                .background(LLMiniUI.canvas)
            }

            LLMiniSheetFooter(
                note: String(localized: "Applies to the whole app · defaults save automatically")
            ) {
                HStack(spacing: 12) {
                    Link("GitHub", destination: LLMiniExternalLinks.github)
                        .font(LLMiniType.control)
                        .foregroundStyle(LLMiniUI.accent)
                    LLMiniPrimaryButton(title: String(localized: "Done"), action: saveAndDismiss)
                        .keyboardShortcut(.defaultAction)
                }
            }
        }
        .llminiSheetSize(minWidth: 680, idealWidth: 780, maxWidth: 780,
               minHeight: 560, idealHeight: 720, maxHeight: 720)
        .tint(LLMiniUI.accent)
        .background(LLMiniUI.surfaceBase)
        // Asked to quit, LLMmini closes Settings as Done does, so folder edits
        // made here are kept. Not while Settings shows a sheet, an alert or a
        // confirmation of its own, and not while it has work in progress,
        // which Done would leave behind or cancel: then it stays as it is.
        .closesForQuitRequest(when: !(skillOperationActive || isErasingChats || isClearingPromptCache)) {
            saveAndDismiss()
        }
        .onAppear {
            paths = library.rootPaths
            reloadSkills()
            reloadPersonas()
            if let initialSection { selectedSection = initialSection }
        }
        .onDisappear { skillOperationTask?.cancel() }
        .task(id: selectedSection) {
            if selectedSection == .memory { await refreshPromptCache() }
        }
        .task(id: selectedSection == .setup ? setupRefreshRevision : nil) {
            guard selectedSection == .setup else { return }
            let checks = await SetupOptionalReadiness.inspect(engineLayout: library.externalEngineLayout)
            if !Task.isCancelled { setupOptional = checks }
        }
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.didBecomeActiveNotification)) { _ in
            if selectedSection == .setup { setupRefreshRevision += 1 }
        }
        .sheet(isPresented: $showsEngineSetup, onDismiss: { setupRefreshRevision += 1 }) {
            ExternalEngineSetupView(library: library)
        }
        .alert("Command Line Tools installation couldn’t start", isPresented: $toolInstallFailed) {
            Button("OK", role: .cancel) {}
        } message: {
            Text("Open Xcode or run xcode-select --install in Terminal.")
        }
        .sheet(isPresented: $showsSkillCreation) {
            SkillCreationSheet { installed in
                skillError = nil
                skillMessage = String(localized: "Installed \(installed.name).")
            }
        }
        .sheet(isPresented: $showsRuntimeAdapters) {
            ExternalAdapterSettingsView(library: library)
        }
        .sheet(isPresented: $showsEraseAllChats) {
            eraseAllChatsConfirmation
        }
        .sheet(isPresented: $showsUninstall) {
            UninstallSheet(environment: { uninstallEnvironment },
                workRunning: ApplicationDelegate.workInProgress?() == true,
                cancel: { showsUninstall = false },
                uninstall: { scan, models, projects, otherBuilds in
                    beginUninstall(scan, models: models, projects: projects, otherBuilds: otherBuilds)
                })
        }
        .confirmationDialog("Clear prompt cache?", isPresented: $showsClearPromptCache, titleVisibility: .visible) {
            Button("Clear cache", role: .destructive) { clearPromptCache() }
            Button("Cancel", role: .cancel) {}
        } message: {
            Text("Paused tasks will still resume, but their first step will read the whole prompt again, which can take several minutes for large models.")
        }
        .sheet(item: $personaEditorRequest) { request in
            PersonaEditorSheet(request: request) { draft in
                try savePersona(request: request, draft: draft)
            }
        }
        .confirmationDialog(
            "Move skills to this folder?",
            isPresented: Binding(get: { skillProposedFolder != nil }, set: { if !$0 { skillProposedFolder = nil } }),
            titleVisibility: .visible
        ) {
            Button("Move skills") { moveSkillsFolder() }
            Button("Cancel", role: .cancel) { skillProposedFolder = nil }
        } message: {
            Text("Existing skills and their settings will move to \(skillProposedFolder?.path ?? ""). Other files in that folder will be kept.")
        }
        .confirmationDialog(
            skillPendingDeletion.map { String(localized: "Delete \($0.name)?") } ?? String(localized: "Delete skill?"),
            isPresented: Binding(
                get: { skillPendingDeletion != nil },
                set: { if !$0 { skillPendingDeletion = nil } }
            ),
            titleVisibility: .visible
        ) {
            Button("Delete Skill", role: .destructive) {
                deletePendingSkill()
            }
            Button("Cancel", role: .cancel) {
                skillPendingDeletion = nil
            }
        } message: {
            if skillDeletionKeepsFiles {
                Text("The skill will be removed from the library. Its files will be kept.")
            } else {
                Text("The app-owned copy will be removed. Files in the original import location are not changed.")
            }
        }
        .confirmationDialog(
            personaPendingDeletion.map { String(localized: "Delete \($0.name)?") } ?? String(localized: "Delete persona?"),
            isPresented: Binding(
                get: { personaPendingDeletion != nil },
                set: { if !$0 { personaPendingDeletion = nil } }
            ),
            titleVisibility: .visible
        ) {
            Button("Delete Persona", role: .destructive) {
                deletePendingPersona()
            }
            Button("Cancel", role: .cancel) {
                personaPendingDeletion = nil
            }
        } message: {
            Text("Future Council runs will fall back to the role default. Existing and resumable runs keep their frozen persona values.")
        }
    }

    private var settingsSidebar: some View {
        VStack(alignment: .leading, spacing: LLMiniUI.Space.two) {
            TextField("Search settings", text: $settingsSearch)
                .textFieldStyle(.roundedBorder)
                .accessibilityIdentifier("settings.search")
                .padding(.bottom, LLMiniUI.Space.two)
            ForEach(Section.allCases.filter { section in
                settingsSearch.isEmpty
                    || section.title.localizedCaseInsensitiveContains(settingsSearch)
                    || section.searchTerms.localizedCaseInsensitiveContains(settingsSearch)
            }, id: \.self) { section in
                Button {
                    selectedSection = section
                } label: {
                    Label {
                        Text(section.title)
                    } icon: {
                        Image(systemName: section.symbol).frame(width: 18)
                    }
                        .font(LLMiniType.body)
                        .foregroundStyle(selectedSection == section ? LLMiniUI.ink : LLMiniUI.inkMuted)
                        .frame(maxWidth: .infinity, minHeight: 30, alignment: .leading)
                        .padding(.horizontal, LLMiniUI.Space.two)
                        .background(selectedSection == section ? LLMiniUI.control : Color.clear)
                        .clipShape(RoundedRectangle(cornerRadius: LLMiniUI.Radius.sm))
                }
                .buttonStyle(.plain)
                .accessibilityIdentifier("settings.section.\(section.rawValue)")
            }
            Spacer(minLength: 0)
        }
        .padding(LLMiniUI.Space.three)
        .frame(width: 204)
        .fixedSize(horizontal: true, vertical: false)
        .background(LLMiniUI.sidebar)
    }

    @ViewBuilder
    private var settingsSectionContent: some View {
        switch selectedSection {
        case .general:
            SetupReadinessSummary(permissions: permissions, required: setupRequired) {
                settingsSearch = ""
                selectedSection = .setup
            }
            languageSettings
            AppThemeSettingsView()
            if let updates { AppUpdateSettings(updates: updates) }
            if let replayIntroduction {
                Button("Show introduction again", action: replayIntroduction)
                    .accessibilityIdentifier("settings.replayIntroduction")
            }
        case .setup:
            SetupReadinessView(permissions: permissions, required: setupRequired, optionalChecks: setupOptional,
                chooseFolder: { addFolder(applyImmediately: true) }, installTools: installDeveloperTools,
                installEngine: library.externalEngineLayout == nil ? nil : { showsEngineSetup = true },
                refresh: { setupRefreshRevision += 1 },
                restart: {
                    // As for a language change: keep the folder edits of this
                    // Settings session across the restart. The quit request
                    // then closes Settings itself; AppKit ignores `terminate`
                    // while this sheet is attached.
                    library.replaceRootPaths(paths)
                    relaunch()
                })
            if let modelSourceError {
                LLMiniSheetSection(title: nil) {
                    Text(modelSourceError).font(LLMiniType.caption).foregroundStyle(LLMiniUI.critical)
                }
            }
        case .models:
            modelSources
            SpeculativeDecodingSettingsSection()
        case .memory:
            LLMiniSheetSection(title: String(localized: "Session memory")) {
                Text("Open a conversation to edit its session memory.")
                    .font(LLMiniType.caption)
                    .foregroundStyle(LLMiniUI.inkMuted)
                    .fixedSize(horizontal: false, vertical: true)
            }
            promptCacheSettings
            chatErasureSettings
        case .skills:
            skills
        case .mcp:
            MCPSettingsView(registry: runtime.mcpProjectSettings.registry,
                readyEntries: mcpReadyEntries, skillLibrary: skillLibrary)
        case .personas:
            personas
        case .performance:
            ModelMemorySettingsView()
            ggufContextSettings
            reasoningLimitSettings
            generationDefaults
            buildAndChanges
        case .privacy:
            lifecycleJournalSettings
            UninstallSettingsSection(blockReason: UninstallSettingsSection.blockReason(updating: updates?.isInstalling == true,
                    erasingChats: isErasingChats || archivedChats?.store.isErasingChats == true),
                message: uninstallMessage, open: { uninstallMessage = nil; showsUninstall = true })
        }
    }

    private var uninstallEnvironment: UninstallEnvironment {
        let roots = library.rootPaths
        return .live(modelRoots: roots, modelPackages: library.models.map(\.sourceURL.path),
            projectRoots: archivedChats?.store.uninstallProjectRoots() ?? [])
    }

    /// Checks the plan the way the helper will, then closes Settings' sheet
    /// (a Quit is not attempted while a sheet is open) and starts. A plan that
    /// fails the check never starts: the sheet stays open and says why.
    private func beginUninstall(_ scan: UninstallScan, models: Bool, projects: Bool, otherBuilds: Bool) -> String? {
        let plan = scan.plan(models: models, projects: projects, otherBuilds: otherBuilds,
            app: UninstallHandoff.identity(of: getpid()),
            reaper: TerminalBackgroundProcesses.shared.crashReaperIdentity.map {
                UninstallProcess(pid: $0.pid, seconds: $0.startSeconds, microseconds: $0.startMicroseconds)
            })
        do { try UninstallRemover.live().validate(plan) }
        catch let error as UninstallPlanError { return UninstallSettingsSection.invalidPlanMessage(error) }
        catch { return UninstallSettingsSection.invalidPlanMessage(.unsupportedVersion) }
        showsUninstall = false
        Task { @MainActor in
            try? await Task.sleep(for: .milliseconds(400))
            guard let handoff = AppUninstaller.live() else { return }
            do {
                try AppUninstaller.start(plan, handoff: handoff, cancelled: {
                    uninstallMessage = String(localized: "LLMmini stayed open, so nothing was removed. Try again when the work has stopped.")
                })
            } catch AppUninstaller.StartError.invalidPlan(let error) {
                uninstallMessage = UninstallSettingsSection.invalidPlanMessage(error)
            } catch {
                uninstallMessage = String(localized: "LLMmini is already quitting. Try again in a moment.")
            }
        }
        return nil
    }

    private var promptCacheSettings: some View {
        LLMiniSheetSection(title: String(localized: "Prompt cache")) {
            VStack(alignment: .leading, spacing: LLMiniUI.Space.two) {
                Text(AgentPromptCacheStore.folderURL.path)
                    .font(LLMiniType.caption)
                    .foregroundStyle(LLMiniUI.textSecondary)
                    .textSelection(.enabled)
                    .fixedSize(horizontal: false, vertical: true)
                    .accessibilityIdentifier("settings.promptCachePath")
                LLMiniSheetRow(title: String(localized: "Size on disk")) {
                    Text(ByteCountFormatter.string(fromByteCount: promptCacheBytes, countStyle: .file))
                        .font(LLMiniType.metric)
                        .foregroundStyle(LLMiniUI.textSecondary)
                        .accessibilityIdentifier("settings.promptCacheSize")
                }
                HStack(spacing: LLMiniUI.Space.three) {
                    LLMiniSecondaryButton(title: String(localized: "Show in Finder")) { revealPromptCache() }
                    LLMiniSecondaryButton(title: String(localized: "Clear cache…"), isDestructive: true) {
                        showsClearPromptCache = true
                    }
                    .disabled(isClearingPromptCache)
                    .accessibilityIdentifier("settings.clearPromptCache")
                }
                if let promptCacheError {
                    Text(promptCacheError)
                        .font(LLMiniType.caption)
                        .foregroundStyle(LLMiniUI.textSecondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
        }
    }

    @MainActor
    private func refreshPromptCache() async {
        promptCacheBytes = await Task.detached(priority: .utility) {
            AgentPromptCacheStore.shared.pruneExpired()
            return AgentPromptCacheStore.shared.usageBytes()
        }.value
    }

    private func revealPromptCache() {
        Task { @MainActor in
            do {
                let folder = try await Task.detached(priority: .utility) {
                    try AgentPromptCacheStore.shared.prepareFolder()
                }.value
                NSWorkspace.shared.activateFileViewerSelecting([folder])
                promptCacheError = nil
            } catch {
                promptCacheError = error.localizedDescription
            }
        }
    }

    private func clearPromptCache() {
        isClearingPromptCache = true
        Task { @MainActor in
            defer { isClearingPromptCache = false }
            do {
                try await Task.detached(priority: .utility) {
                    try AgentPromptCacheStore.shared.clearAll()
                }.value
                promptCacheError = nil
            } catch {
                promptCacheError = error.localizedDescription
            }
            await refreshPromptCache()
        }
    }

    private var chatErasureSettings: some View {
        LLMiniSheetSection(title: String(localized: "Chats")) {
            VStack(alignment: .leading, spacing: LLMiniUI.Space.two) {
                if let archivedChats {
                    ArchiveView(embedded: true, store: archivedChats.store,
                        onRestore: archivedChats.restore, onDeletePermanently: archivedChats.delete)
                        .padding(.bottom, 12)
                }
                ChatErasureControls(title: String(localized: "Erase All Chats…"),
                    explanation: String(localized: "Permanently erase chats and their saved content from this Mac."),
                    disabled: eraseAllChats == nil || isErasingChats) {
                    includesManualMemoryFacts = true; showsEraseAllChats = true
                }
                if let chatErasureMessage {
                    Text(chatErasureMessage)
                        .font(LLMiniType.caption)
                        .foregroundStyle(LLMiniUI.textSecondary)
                        .fixedSize(horizontal: false, vertical: true)
                        .accessibilityIdentifier("settings.chatErasureStatus")
                }
            }
        }
    }

    private var eraseAllChatsConfirmation: some View {
        VStack(spacing: 0) {
            LLMiniSheetHeader(title: String(localized: "Erase all chats?"))
            Divider()
            VStack(alignment: .leading, spacing: 14) {
                Text("All local chats, including archived chats, all Temporary chats, all agent-saved memory facts and all Knowledge indexes will be erased. Model work stops first. This cannot be undone.")
                    .font(LLMiniType.body)
                    .fixedSize(horizontal: false, vertical: true)
                Toggle("Also erase manual memory facts", isOn: $includesManualMemoryFacts)
                    .toggleStyle(.checkbox)
                    .accessibilityIdentifier("settings.eraseManualMemoryFacts")
            }
            .padding(20)
            LLMiniSheetFooter(note: "") {
                LLMiniSecondaryButton(title: String(localized: "Cancel")) { showsEraseAllChats = false }
                    .keyboardShortcut(.cancelAction)
                Button("Erase All Chats", role: .destructive) {
                    performChatErasure()
                }
                .accessibilityIdentifier("settings.confirmEraseAllChats")
            }
        }
        .frame(width: 460)
        .background(LLMiniUI.surfaceBase)
    }

    private func performChatErasure() {
        guard let eraseAllChats else { return }
        let includesManualFacts = includesManualMemoryFacts
        showsEraseAllChats = false
        isErasingChats = true
        chatErasureMessage = String(localized: "Erasing…")
        Task { @MainActor in
            defer { isErasingChats = false }
            do {
                chatErasureMessage = try await eraseAllChats.perform(includesManualFacts)
            } catch {
                chatErasureMessage = String(localized: "Erasure could not finish: \(error.localizedDescription)")
            }
        }
    }

    private var languageSettings: some View {
        LLMiniSheetSection(title: String(localized: "Language")) {
            LLMiniSheetRow(title: String(localized: "Interface language")) {
                Picker("Interface language", selection: Binding(
                    get: { chosenLanguage ?? "" },
                    set: { identifier in
                        chooseLanguage(AppLanguagePolicy.languages.first { $0.id == identifier })
                    }
                )) {
                    Text("System language").tag("")
                    Divider()
                    ForEach(AppLanguagePolicy.languages) { language in
                        Text(verbatim: language.nativeName).tag(language.id)
                    }
                }
                .labelsHidden()
                .fixedSize()
            }
            .help(String(localized: "Interface language"))
            .accessibilityIdentifier("settings.language")
            .alert(
                "Restart LLMmini to change the language?",
                isPresented: Binding(
                    get: { pendingLanguage != nil },
                    set: { if !$0 { pendingLanguage = nil } }
                ),
                presenting: pendingLanguage
            ) { _ in
                Button("Restart Now") {
                    // Preserve any folder edits made in this Settings session.
                    library.replaceRootPaths(paths)
                    relaunch()
                }
                Button("Later", role: .cancel) {}
            } message: { language in
                Text("The new language is used after LLMmini restarts: \(language.nativeName).")
            }
        }
    }

    private func chooseLanguage(_ language: AppLanguagePolicy.Language?) {
        guard language?.id != chosenLanguage else { return }
        AppLanguagePolicy.choose(language?.id)
        chosenLanguage = language?.id
        pendingLanguage = language ?? AppLanguagePolicy.Language(
            id: "system", nativeName: String(localized: "System language")
        )
    }

    private var buildAndChanges: some View {
        LLMiniSheetSection(title: String(localized: "Idle unload"), showsDivider: false) {
            HStack(spacing: LLMiniUI.Space.two) {
                Text("Weights unload after 2 minutes of inactivity; after an Agent answer, 15 minutes.")
                    .font(LLMiniType.caption)
                    .foregroundStyle(LLMiniUI.inkMuted)
                    .lineLimit(2)
                Button { showsIdleRules = true } label: {
                    Image(systemName: "info.circle")
                }
                .buttonStyle(.plain)
                .accessibilityLabel("Idle unload rules")
                .popover(isPresented: $showsIdleRules) {
                    VStack(alignment: .leading, spacing: LLMiniUI.Space.two) {
                        Text("Weights unload after 2 minutes of inactivity to give the memory back. After an Agent answer they stay for 15 minutes, so a follow-up does not re-read the whole conversation; scheduled tasks and memory pressure use the 2 minutes.")
                        Text("no deadline while: loading · thinking · generating")
                        Text("running tools · compacting · recovering")
                        Text("waiting for approval · paused-resumable")
                        Text("an armed but idle Agent does not hold weights")
                        Text("Manual unload never turns Agent off, and a resumable run reloads its recorded model on Resume.")
                    }
                    .font(LLMiniType.caption)
                    .foregroundStyle(LLMiniUI.inkMuted)
                    .padding(LLMiniUI.Space.four)
                    .frame(width: 330)
                }
            }
        }
    }

    private var buildLabel: String {
        let version = Bundle.main.object(
            forInfoDictionaryKey: "CFBundleShortVersionString"
        ) as? String ?? "—"
        let build = Bundle.main.object(
            forInfoDictionaryKey: "CFBundleVersion"
        ) as? String ?? "—"
        return "v\(version) (\(build))"
    }

    private var modelSources: some View {
        LLMiniSheetSection(title: String(localized: "Model source folders")) {
            VStack(spacing: 6) {
                ForEach(paths.indices, id: \.self) { index in
                    HStack(spacing: 9) {
                        Image(systemName: "folder")
                            .font(.system(size: 11, weight: .medium))
                            .foregroundStyle(LLMiniUI.textTertiary)
                            .frame(width: 14)
                        VStack(alignment: .leading, spacing: 1) {
                            Text(paths[index])
                                .font(LLMiniType.monoSmall)
                                .foregroundStyle(LLMiniUI.textPrimary)
                                .lineLimit(1)
                                .truncationMode(.middle)
                            Text(library.sourceSummary(for: paths[index]))
                                .font(LLMiniType.micro)
                                .foregroundStyle(LLMiniUI.textTertiary)
                                .lineLimit(1)
                        }
                        .frame(maxWidth: .infinity, alignment: .leading)
                        LLMiniSecondaryButton(title: String(localized: "Rescan")) {
                            Task { await library.scan() }
                        }
                        Button {
                            paths.remove(at: index)
                        } label: {
                            Image(systemName: "minus.circle")
                                .font(.system(size: 12))
                                .frame(width: 20, height: 20)
                        }
                        .buttonStyle(.plain)
                        .foregroundStyle(LLMiniUI.textTertiary)
                        .help("Remove this folder")
                    }
                    .padding(.horizontal, 9)
                    .padding(.vertical, 7)
                    .background(
                        RoundedRectangle(cornerRadius: 7, style: .continuous)
                            .fill(LLMiniUI.subtleFill)
                            .overlay(
                                RoundedRectangle(cornerRadius: 7, style: .continuous)
                                    .strokeBorder(LLMiniUI.hairline)
                            )
                    )
                }

                if paths.isEmpty {
                    Text("No model folders yet.")
                        .font(LLMiniType.caption)
                        .foregroundStyle(LLMiniUI.textTertiary)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
            }

            HStack(spacing: 9) {
                LLMiniSecondaryButton(title: String(localized: "Add folder…")) { addFolder() }
                LLMiniSecondaryButton(title: String(localized: "Runtime adapters…")) {
                    showsRuntimeAdapters = true
                }
                Spacer(minLength: 0)
            }

            Text("Weights load in place — nothing is copied or converted.")
                .font(LLMiniType.micro)
                .foregroundStyle(LLMiniUI.textTertiary)

            if let modelSourceError {
                Text(modelSourceError)
                    .font(LLMiniType.micro)
                    .foregroundStyle(LLMiniUI.critical)
            }
        }
    }

    private var skills: some View {
        LLMiniSheetSection(title: String(localized: "Skills")) {
            SkillsFolderLocationLabel(url: skillLibrary.rootURL)
            SkillsFolderActions(changeTitle: String(localized: "Change…"), revealTitle: String(localized: "Show in Finder"),
                changeDisabled: skillsUnavailable, isMoving: skillLibrary.isMoving, change: chooseSkillsFolder,
                reveal: { NSWorkspace.shared.open(skillLibrary.rootURL) })
            if let notice = skillLibrary.locationNotice {
                Text(notice).font(LLMiniType.micro).foregroundStyle(LLMiniUI.warning)
                    .fixedSize(horizontal: false, vertical: true).textSelection(.enabled)
            }
            ForEach(skillLibrary.keptCopies) { copy in
                KeptSkillCopyNotice(name: copy.name,
                    copyURL: skillLibrary.rootURL.appendingPathComponent(copy.relativePath))
            }
            HStack(alignment: .firstTextBaseline, spacing: 10) {
                VStack(alignment: .leading, spacing: 2) {
                    Text("Reusable instructions for Agent and Computer tasks")
                        .font(LLMiniType.control)
                        .foregroundStyle(LLMiniUI.textPrimary)
                    Text("Enabled app skills work in project Agent and Computer tasks, including Safari without a project. Skills provide instructions, not extra tools or permissions.")
                        .font(LLMiniType.micro)
                        .foregroundStyle(LLMiniUI.textTertiary)
                        .fixedSize(horizontal: false, vertical: true)
                }
                Spacer(minLength: 8)
                Menu {
                    Button("Install SKILL.md…") {
                        installSkillDocument()
                    }
                    Button("Install Folder…") {
                        installSkillFolder()
                    }
                    Divider()
                    Button("Create with LLMmini…") {
                        skillError = nil
                        skillMessage = nil
                        showsSkillCreation = true
                    }
                } label: {
                    HStack(spacing: 6) {
                        Text("Add skill")
                            .font(LLMiniType.control)
                    }
                    .foregroundStyle(LLMiniUI.textPrimary)
                    .padding(.horizontal, 10)
                    .frame(height: 24)
                    .background(LLMiniModePillBackground(active: false))
                }
                .menuStyle(.borderlessButton)
                .fixedSize()
                .llminiUnavailable(skillsUnavailable)
                .disabled(skillsUnavailable)
                .help(runtime.runtimeOperationActive
                    ? String(localized: "Wait for the current model operation to finish.")
                    : String(localized: "Install or create a reusable local skill."))
            }

            HStack(alignment: .firstTextBaseline, spacing: 10) {
                VStack(alignment: .leading, spacing: 3) {
                    Text("Skills are refreshed before each new task. Running and resumed tasks keep their original snapshot.")
                        .fixedSize(horizontal: false, vertical: true)
                    if let loadedAt = skillLibrary.loadedAt {
                        Text("Library loaded: \(loadedAt.formatted(date: .abbreviated, time: .standard))")
                    }
                }
                .font(LLMiniType.micro)
                .foregroundStyle(LLMiniUI.textSecondary)
                Spacer(minLength: 4)
                Button("Refresh skills") { reloadSkills() }
                    .disabled(skillLibrary.isMoving)
                    .accessibilityIdentifier("skills.refresh")
            }

            HStack(spacing: 8) {
                Image(systemName: skillDropIsTargeted
                    ? "square.and.arrow.down.fill"
                    : "square.and.arrow.down")
                    .font(.system(size: 13, weight: .medium))
                    .foregroundStyle(
                        skillDropIsTargeted ? LLMiniUI.accent : LLMiniUI.textTertiary
                    )
                VStack(alignment: .leading, spacing: 1) {
                    Text("Drop one SKILL.md or skill folder")
                        .font(LLMiniType.captionStrong)
                        .foregroundStyle(LLMiniUI.textPrimary)
                    Text("The same local validation as the install buttons applies.")
                        .font(LLMiniType.micro)
                        .foregroundStyle(LLMiniUI.textTertiary)
                }
                Spacer(minLength: 0)
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 8)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(
                RoundedRectangle(cornerRadius: LLMiniUI.Radius.md, style: .continuous)
                    .fill(
                        skillDropIsTargeted
                            ? LLMiniUI.accent.opacity(0.08)
                            : LLMiniUI.subtleFill
                    )
                    .overlay(
                        RoundedRectangle(cornerRadius: LLMiniUI.Radius.md, style: .continuous)
                            .strokeBorder(
                                skillDropIsTargeted
                                    ? LLMiniUI.accent.opacity(0.55)
                                    : LLMiniUI.hairline,
                                style: StrokeStyle(
                                    lineWidth: 1,
                                    dash: skillDropIsTargeted ? [] : [4, 3]
                                )
                            )
                    )
            )
            .dropDestination(for: URL.self) { urls, _ in
                installDroppedSkill(from: urls)
            } isTargeted: { targeted in
                skillDropIsTargeted = targeted && !skillsUnavailable
            }
            .opacity(skillsUnavailable ? 0.55 : 1)

            if skillLibrary.skills.isEmpty && skillLibrary.unavailableSkills.isEmpty {
                LLMiniEmptyPanel(
                    section: String(localized: "Skills"),
                    title: String(localized: "No app skills installed"),
                    explanation: String(localized: "Install a skill to make it available in conversations.")
                )
            } else {
                VStack(spacing: 6) {
                    ForEach(skillLibrary.skills) { skill in
                        skillRow(skill)
                    }
                    ForEach(skillLibrary.unavailableSkills) { skill in
                        HStack(alignment: .top, spacing: 9) {
                            Image(systemName: "exclamationmark.triangle").foregroundStyle(LLMiniUI.warning)
                            VStack(alignment: .leading, spacing: 3) {
                                HStack {
                                    Text(skill.name).font(LLMiniType.control)
                                    Spacer()
                                    Text("Unavailable").font(LLMiniType.micro).foregroundStyle(LLMiniUI.warning)
                                }
                                Text(skill.reason).font(LLMiniType.micro).foregroundStyle(LLMiniUI.textSecondary).textSelection(.enabled)
                                Button("Show in Finder") { NSWorkspace.shared.activateFileViewerSelecting([skill.directory]) }
                                    .buttonStyle(.link).font(LLMiniType.micro)
                            }.frame(maxWidth: .infinity, alignment: .leading)
                            Toggle(isOn: .constant(skill.isEnabled)) { EmptyView() }
                                .accessibilityLabel("Unavailable").toggleStyle(LLMiniToggleStyle()).disabled(true)
                        }.padding(9).background(LLMiniUI.subtleFill, in: RoundedRectangle(cornerRadius: LLMiniUI.Radius.md))
                    }
                }
            }

            if runtime.runtimeOperationActive {
                Label(
                    "Skill changes pause while the local model is working.",
                    systemImage: "hourglass"
                )
                .font(LLMiniType.micro)
                .foregroundStyle(LLMiniUI.warning)
            }

            if let diagnostic = skillLibrary.diagnostic {
                Label(diagnostic, systemImage: "exclamationmark.triangle")
                    .font(LLMiniType.micro)
                    .foregroundStyle(LLMiniUI.warning)
                    .textSelection(.enabled)
                    .fixedSize(horizontal: false, vertical: true)
            }
            if let skillError {
                Label(skillError, systemImage: "exclamationmark.triangle.fill")
                    .font(LLMiniType.micro)
                    .foregroundStyle(LLMiniUI.critical)
                    .textSelection(.enabled)
                    .fixedSize(horizontal: false, vertical: true)
            } else if let skillMessage {
                Label(skillMessage, systemImage: "checkmark.circle.fill")
                    .font(LLMiniType.micro)
                    .foregroundStyle(LLMiniUI.success)
            }
        }
    }

    private func skillRow(_ skill: InstalledAppSkill) -> some View {
        AppSkillRow(skill: skill, busy: skillsUnavailable,
            enabled: Binding(get: { skillLibrary.skills.first(where: { $0.id == skill.id })?.isEnabled ?? false },
                set: { setSkill(skill.id, enabled: $0) }), onDelete: { requestSkillDeletion(skill) })
    }

    private var personas: some View {
        LLMiniSheetSection(title: String(localized: "Personas")) {
            HStack(alignment: .firstTextBaseline, spacing: 10) {
                VStack(alignment: .leading, spacing: 2) {
                    Text("Reusable roles for three-stage Council review")
                        .font(LLMiniType.control)
                        .foregroundStyle(LLMiniUI.textPrimary)
                    Text("Prompts and tool choices shape analysis only. Every Council child remains read-only.")
                        .font(LLMiniType.micro)
                        .foregroundStyle(LLMiniUI.textTertiary)
                        .fixedSize(horizontal: false, vertical: true)
                }
                Spacer(minLength: 8)
                Button("Add persona") {
                    personaEditorRequest = PersonaEditorRequest(
                        personaID: nil,
                        draft: .blank
                    )
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .disabled(runtime.runtimeOperationActive)
                .llminiUnavailable(runtime.runtimeOperationActive)
            }

            HStack(spacing: 8) {
                Image(systemName: "lock.fill")
                    .font(.system(size: 10, weight: .semibold))
                    .foregroundStyle(LLMiniUI.textTertiary)
                Text("\(PersonaPresetLibrary.builtIns.count) built-in personas are immutable.")
                    .font(LLMiniType.micro)
                    .foregroundStyle(LLMiniUI.textTertiary)
                Spacer(minLength: 8)
                Menu("Duplicate built-in") {
                    ForEach(PersonaPresetLibrary.builtIns) { preset in
                        Button {
                            duplicatePersona(preset)
                        } label: {
                            Label(preset.name, systemImage: preset.symbolName)
                        }
                    }
                }
                .menuStyle(.borderlessButton)
                .fixedSize()
                .disabled(runtime.runtimeOperationActive)
                .llminiUnavailable(runtime.runtimeOperationActive)
            }
            .padding(.horizontal, 9)
            .padding(.vertical, 7)
            .background(
                RoundedRectangle(cornerRadius: LLMiniUI.Radius.md, style: .continuous)
                    .fill(LLMiniUI.subtleFill)
                    .overlay(
                        RoundedRectangle(cornerRadius: LLMiniUI.Radius.md, style: .continuous)
                            .strokeBorder(LLMiniUI.hairline)
                    )
            )

            if personaLibrary.customPresets.isEmpty {
                Text("No custom personas yet. Duplicate a built-in role or create one from scratch.")
                    .font(LLMiniType.caption)
                    .foregroundStyle(LLMiniUI.textTertiary)
                    .frame(maxWidth: .infinity, alignment: .leading)
            } else {
                VStack(spacing: 6) {
                    ForEach(personaLibrary.customPresets) { preset in
                        personaRow(preset)
                    }
                }
            }

            if runtime.runtimeOperationActive {
                Label(
                    "Persona changes pause while the local model is working.",
                    systemImage: "hourglass"
                )
                .font(LLMiniType.micro)
                .foregroundStyle(LLMiniUI.warning)
            }
            if let diagnostic = personaLibrary.diagnostic {
                Label(diagnostic, systemImage: "exclamationmark.triangle")
                    .font(LLMiniType.micro)
                    .foregroundStyle(LLMiniUI.warning)
                    .textSelection(.enabled)
                    .fixedSize(horizontal: false, vertical: true)
            }
            if let personaError {
                Label(personaError, systemImage: "exclamationmark.triangle.fill")
                    .font(LLMiniType.micro)
                    .foregroundStyle(LLMiniUI.critical)
                    .textSelection(.enabled)
                    .fixedSize(horizontal: false, vertical: true)
            } else if let personaMessage {
                Label(personaMessage, systemImage: "checkmark.circle.fill")
                    .font(LLMiniType.micro)
                    .foregroundStyle(LLMiniUI.success)
            }
        }
    }

    private func personaRow(_ preset: PersonaPreset) -> some View {
        HStack(alignment: .center, spacing: 9) {
            Image(systemName: preset.symbolName)
                .font(.system(size: 11, weight: .medium))
                .foregroundStyle(LLMiniUI.accent)
                .frame(width: 14)
            VStack(alignment: .leading, spacing: 2) {
                Text(preset.name)
                    .font(LLMiniType.control)
                    .foregroundStyle(LLMiniUI.textPrimary)
                    .lineLimit(1)
                Text(
                    "\(preset.category.settingsDisplayName) · \(preset.stepLimit) steps · \(preset.outputTokenLimit) output tokens"
                )
                .font(LLMiniType.micro)
                .foregroundStyle(LLMiniUI.textTertiary)
                .lineLimit(1)
            }
            .frame(maxWidth: .infinity, alignment: .leading)

            Button {
                personaEditorRequest = PersonaEditorRequest(
                    personaID: preset.id,
                    draft: PersonaPresetDraft(preset: preset)
                )
            } label: {
                Image(systemName: "pencil")
                    .font(.system(size: 11, weight: .medium))
                    .frame(width: 20, height: 20)
            }
            .buttonStyle(.plain)
            .foregroundStyle(LLMiniUI.textTertiary)
            .disabled(runtime.runtimeOperationActive)
            .help("Edit \(preset.name)")

            Button {
                duplicatePersona(preset)
            } label: {
                Image(systemName: "plus.square.on.square")
                    .font(.system(size: 11, weight: .medium))
                    .frame(width: 20, height: 20)
            }
            .buttonStyle(.plain)
            .foregroundStyle(LLMiniUI.textTertiary)
            .disabled(runtime.runtimeOperationActive)
            .help("Duplicate \(preset.name)")

            Button {
                personaPendingDeletion = preset
            } label: {
                Image(systemName: "trash")
                    .font(.system(size: 11, weight: .medium))
                    .frame(width: 20, height: 20)
            }
            .buttonStyle(.plain)
            .foregroundStyle(LLMiniUI.textTertiary)
            .disabled(runtime.runtimeOperationActive)
            .help("Delete \(preset.name)")
        }
        .padding(.horizontal, 9)
        .padding(.vertical, 7)
        .background(
            RoundedRectangle(cornerRadius: LLMiniUI.Radius.md, style: .continuous)
                .fill(LLMiniUI.subtleFill)
                .overlay(
                    RoundedRectangle(cornerRadius: LLMiniUI.Radius.md, style: .continuous)
                        .strokeBorder(LLMiniUI.hairline)
                )
        )
    }

    private var ggufContextSettings: some View {
        LLMiniSheetSection(title: String(localized: "Context")) {
            LLMiniNumberField(
                title: String(localized: "GGUF context"),
                subtitle: ggufContextSubtitle,
                value: $ggufContextTokens
            )
            .onChange(of: ggufContextTokens) {
                guard ggufContextTokens != GGUFContextPreference.automatic else {
                    return
                }
                ggufContextTokens = clamp(
                    ggufContextTokens,
                    to: GGUFContextSizingPolicy.minimumContextTokens...GGUFContextSizingPolicy.maximumContextTokens
                )
            }
        }
    }

    /// One Thinking menu (D3): the level a new chat starts with, each level
    /// with the longest one thought may be. There is no separate limit.
    private var reasoningLimitSettings: some View {
        LLMiniSheetSection(title: String(localized: "Thinking")) {
            VStack(alignment: .leading, spacing: 10) {
                LLMiniSheetRow(
                    title: String(localized: "New chats"),
                    subtitle: String(localized: "The level a new chat starts with. Each level is the longest one thought may be, in an Agent step and in a Chat reply alike.")
                ) {
                    let current = ReasoningStrength(rawValue: newChatThinking).flatMap { $0 == .none ? nil : $0 } ?? .medium
                    Picker(String(localized: "Thinking"), selection: Binding(
                        get: { current }, set: { newChatThinking = $0.rawValue })) {
                        ForEach(ReasoningStrength.allCases.filter { $0 != .none }) { level in
                            Text(ThinkingMenu.plainLabel(level)).tag(level)
                        }
                    }
                    .labelsHidden()
                    .pickerStyle(.menu)
                    .fixedSize()
                    .accessibilityIdentifier("settings.thinking")
                }
            }
        }
    }

    private var generationDefaults: some View {
        LLMiniSheetSection(title: String(localized: "New chat defaults")) {
            VStack(alignment: .leading, spacing: 10) {
                Text("These values are copied into each new chat. Existing chats keep their own settings.")
                    .font(LLMiniType.caption)
                    .foregroundStyle(LLMiniUI.textSecondary)
                LLMiniSheetRow(
                    title: String(localized: "History limit"),
                    subtitle: String(localized: "messages kept in the request")
                ) {
                    LLMiniSegmentedControl(
                        selection: $defaultHistoryLimit,
                        items: [
                            .init(value: 10, title: "10"),
                            .init(value: 20, title: "20"),
                            .init(value: 50, title: "50"),
                            .init(value: 0, title: String(localized: "All")),
                        ]
                    )
                    .frame(width: LLMiniSheet.inlineControlWidth)
                }

                Divider()

                Group {
                    LLMiniSheetRow(
                        title: String(localized: "KV-cache mode"),
                        subtitle: String(localized: "quantized halves cache memory on long chats")
                    ) {
                        Picker("KV-cache mode", selection: defaultKVCacheModeBinding) {
                            ForEach(KVCacheMode.allCases) { mode in
                                Text(mode.displayName).tag(mode)
                            }
                        }
                        .labelsHidden()
                        .frame(width: 182)
                    }

                    if selectedDefaultKVCacheMode.isQuantized {
                        LLMiniSheetRow(title: String(localized: "Quantization group")) {
                            LLMiniSegmentedControl(
                                selection: $defaultKVGroupSize,
                                items: GenerationPolicy.supportedKVGroupSizes.map {
                                    .init(value: $0, title: "\($0)")
                                }
                            )
                            .frame(width: LLMiniSheet.inlineControlWidth)
                        }
                        .onChange(of: defaultKVGroupSize) {
                            defaultKVGroupSize = GenerationPolicy.boundedKVGroupSize(
                                defaultKVGroupSize
                            )
                        }

                        LLMiniNumberField(
                            title: String(localized: "Quantize after tokens"),
                            value: $defaultQuantizedKVStart
                        )
                        .onChange(of: defaultQuantizedKVStart) {
                            defaultQuantizedKVStart = GenerationPolicy.boundedQuantizedKVStart(
                                defaultQuantizedKVStart
                            )
                        }
                    } else if selectedDefaultKVCacheMode == .rollingWindow {
                        LLMiniNumberField(
                            title: String(localized: "Window tokens"),
                            placeholder: "\(GenerationPolicy.defaultRollingKVSize)",
                            value: $defaultMaxKVSize
                        )
                        .onChange(of: defaultMaxKVSize) {
                            defaultMaxKVSize = GenerationPolicy.boundedRollingKVSize(
                                defaultMaxKVSize
                            )
                        }
                    }
                }
                .disabled(kvCacheControlsUnavailable)

                if kvCacheControlsUnavailable {
                    Label(
                        "KV cache defaults are disabled while a GGUF model is active. GGUF ignores these MLX-only controls.",
                        systemImage: "info.circle"
                    )
                    .font(LLMiniType.caption)
                    .foregroundStyle(LLMiniUI.textSecondary)
                } else {
                    Text("Quantized and rolling modes are mutually exclusive. These defaults apply only to new MLX chats.")
                        .font(LLMiniType.caption)
                        .foregroundStyle(LLMiniUI.textSecondary)
                }
            }
        }
    }

    private func clamp(_ value: Int, to range: ClosedRange<Int>) -> Int {
        min(max(value, range.lowerBound), range.upperBound)
    }

    private var ggufContextSubtitle: String {
        let selection = ggufContextTokens == GGUFContextPreference.automatic
            ? String(localized: "0 automatically fits memory")
            : String(localized: "\(ggufContextTokens.formatted()) tokens")
        if let active = runtime.engine.loadedGGUFContextTokens {
            return String(localized: "\(selection) · active: \(active.formatted()) · applies on next load")
        }
        return String(localized: "\(selection) · applies on next GGUF load")
    }

    private var setupRequired: SetupRequiredReadiness {
        .init(supportedMac: SetupRequiredReadiness.currentMacSupported, modelSource: .init(library: library))
    }

    private func installDeveloperTools() {
        guard !requestingToolInstall else { return }
        requestingToolInstall = true
        Task {
            defer { requestingToolInstall = false }
            toolInstallFailed = !(await DeveloperTools.requestInstallation())
            setupRefreshRevision += 1
        }
    }

    private func addFolder(applyImmediately: Bool = false) {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.allowsMultipleSelection = true
        guard panel.runModal() == .OK else { return }
        var selectedPaths = applyImmediately ? library.rootPaths : paths
        var authorized = false
        modelSourceError = nil
        for url in panel.urls {
            do {
                let root = try ModelSourceSelection.catalogRoot(for: url)
                guard applyImmediately || !selectedPaths.contains(root.path) else { continue }
                try library.authorizeModelRoot(root)
                if !selectedPaths.contains(root.path) { selectedPaths.append(root.path) }
                if !paths.contains(root.path) { paths.append(root.path) }
                authorized = true
            } catch {
                modelSourceError = String(localized: "That folder could not be granted persistent local access.")
            }
        }
        if applyImmediately, authorized {
            library.replaceRootPaths(selectedPaths)
            Task { await library.scan() }
        }
    }

    private func reloadSkills() {
        do {
            try skillLibrary.reload()
            skillError = nil
        } catch {
            skillError = skillLibrary.diagnostic ?? error.localizedDescription
        }
    }

    private var skillsUnavailable: Bool { runtime.runtimeOperationActive || skillLibrary.isBusy || skillOperationActive }

    private func chooseSkillsFolder() {
        guard !skillsUnavailable else { return }
        let panel = NSOpenPanel()
        panel.title = String(localized: "Skills folder")
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.canCreateDirectories = true
        panel.allowsMultipleSelection = false
        panel.directoryURL = skillLibrary.rootURL
        guard panel.runModal() == .OK, let selected = panel.url else { return }
        skillProposedFolder = selected
    }

    private func moveSkillsFolder() {
        guard let selected = skillProposedFolder, !skillsUnavailable else { skillProposedFolder = nil; return }
        skillProposedFolder = nil
        skillError = nil; skillMessage = nil
        Task { @MainActor in
            do { try await skillLibrary.moveLibrary(to: selected) }
            catch { skillError = error.localizedDescription }
        }
    }

    private func installSkillDocument() {
        guard !skillsUnavailable else {
            skillError = String(localized: "Wait for the current model operation to finish before changing skills.")
            return
        }
        let panel = NSOpenPanel()
        panel.title = String(localized: "Install Skill")
        panel.message = String(localized: "Choose a regular UTF-8 file named SKILL.md.")
        panel.prompt = String(localized: "Install")
        panel.canChooseDirectories = false
        panel.canChooseFiles = true
        panel.allowsMultipleSelection = false
        if let markdown = UTType(filenameExtension: "md") {
            panel.allowedContentTypes = [markdown]
        }
        guard panel.runModal() == .OK, let sourceURL = panel.url else { return }
        installSkill(from: sourceURL)
    }

    private func installSkillFolder() {
        guard !skillsUnavailable else {
            skillError = String(localized: "Wait for the current model operation to finish before changing skills.")
            return
        }
        let panel = NSOpenPanel()
        panel.title = String(localized: "Install Skill Folder")
        panel.message = String(localized: "Choose a folder that directly contains SKILL.md.")
        panel.prompt = String(localized: "Install")
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.allowsMultipleSelection = false
        guard panel.runModal() == .OK, let sourceURL = panel.url else { return }
        installSkill(from: sourceURL)
    }

    private func installSkill(from sourceURL: URL) {
        guard !skillsUnavailable else {
            skillError = String(localized: "The model started working before the skill could be installed. Try again when it is idle.")
            return
        }
        skillOperationActive = true
        skillOperationTask = Task { @MainActor in
            defer { skillOperationActive = false; skillOperationTask = nil }
            do {
                let installed = try await skillLibrary.importSkill(from: sourceURL)
                runtime.invalidateAllSessions()
                skillError = nil
                skillMessage = String(localized: "Installed \(installed.name).")
            } catch is CancellationError {
            } catch {
                skillMessage = nil
                skillError = error.localizedDescription
            }
        }
    }

    private func installDroppedSkill(from urls: [URL]) -> Bool {
        guard !skillsUnavailable else {
            skillMessage = nil
            skillError = String(localized: "Wait for the current model operation to finish before changing skills.")
            return false
        }
        do {
            let sourceURL = try AppSkillDropSelection.singleLocalURL(from: urls)
            installSkill(from: sourceURL)
            return true
        } catch {
            skillMessage = nil
            skillError = error.localizedDescription
            return false
        }
    }

    private func setSkill(_ id: UUID, enabled: Bool) {
        guard !skillsUnavailable else {
            skillError = String(localized: "Wait for the current model operation to finish before changing skills.")
            return
        }
        do {
            try skillLibrary.setEnabled(enabled, id: id)
            runtime.invalidateAllSessions()
            skillError = nil
            skillMessage = enabled ? String(localized: "Skill enabled.") : String(localized: "Skill disabled.")
        } catch {
            skillMessage = nil
            skillError = error.localizedDescription
        }
    }

    private func requestSkillDeletion(_ skill: InstalledAppSkill) {
        guard !skillsUnavailable else { return }
        skillOperationActive = true
        skillOperationTask = Task { @MainActor in
            defer { skillOperationActive = false; skillOperationTask = nil }
            do {
                let keepsFiles = try await skillLibrary.prepareRemoval(skill.id)
                try Task.checkCancellation()
                guard !runtime.runtimeOperationActive else { return }
                skillDeletionKeepsFiles = keepsFiles
                skillPendingDeletion = skill
            } catch is CancellationError {
            } catch {
                skillMessage = nil
                skillError = error.localizedDescription
            }
        }
    }

    private func deletePendingSkill() {
        guard let skill = skillPendingDeletion else { return }
        skillPendingDeletion = nil
        guard !skillsUnavailable else {
            skillError = String(localized: "Wait for the current model operation to finish before changing skills.")
            return
        }
        skillOperationActive = true
        skillOperationTask = Task { @MainActor in
            defer { skillOperationActive = false; skillOperationTask = nil }
            do {
                let keepsFiles = try await skillLibrary.deleteSkill(id: skill.id)
                runtime.invalidateAllSessions()
                skillError = nil
                skillMessage = keepsFiles ? String(localized: "Removed \(skill.name) from the library; files kept.") : String(localized: "Deleted \(skill.name).")
            } catch is CancellationError {
            } catch {
                skillMessage = nil
                skillError = error.localizedDescription
            }
        }
    }

    private func reloadPersonas() {
        do {
            try personaLibrary.reload()
            personaError = nil
        } catch {
            personaError = error.localizedDescription
        }
    }

    private func savePersona(
        request: PersonaEditorRequest,
        draft: PersonaPresetDraft
    ) throws -> PersonaPreset {
        guard !runtime.runtimeOperationActive else {
            throw AppPersonaLibraryError.runtimeBusy
        }
        let saved: PersonaPreset
        if let personaID = request.personaID {
            saved = try personaLibrary.update(id: personaID, with: draft)
        } else {
            saved = try personaLibrary.create(draft)
        }
        runtime.invalidateAllSessions()
        personaError = nil
        personaMessage = request.personaID == nil
            ? String(localized: "Created \(saved.name).")
            : String(localized: "Updated \(saved.name).")
        return saved
    }

    private func duplicatePersona(_ preset: PersonaPreset) {
        guard !runtime.runtimeOperationActive else {
            personaMessage = nil
            personaError = AppPersonaLibraryError.runtimeBusy.localizedDescription
            return
        }
        do {
            let duplicate = try personaLibrary.duplicate(id: preset.id)
            runtime.invalidateAllSessions()
            personaError = nil
            personaMessage = String(localized: "Duplicated \(preset.name).")
            personaEditorRequest = PersonaEditorRequest(
                personaID: duplicate.id,
                draft: PersonaPresetDraft(preset: duplicate)
            )
        } catch {
            personaMessage = nil
            personaError = error.localizedDescription
        }
    }

    private func deletePendingPersona() {
        guard let preset = personaPendingDeletion else { return }
        personaPendingDeletion = nil
        guard !runtime.runtimeOperationActive else {
            personaMessage = nil
            personaError = AppPersonaLibraryError.runtimeBusy.localizedDescription
            return
        }
        do {
            try personaLibrary.delete(id: preset.id)
            runtime.invalidateAllSessions()
            personaError = nil
            personaMessage = String(localized: "Deleted \(preset.name).")
        } catch {
            personaMessage = nil
            personaError = error.localizedDescription
        }
    }

    private func saveAndDismiss() {
        library.replaceRootPaths(paths)
        Task { await library.scan() }
        dismiss()
    }
}

private struct PersonaEditorRequest: Identifiable {
    let id = UUID()
    let personaID: String?
    let draft: PersonaPresetDraft
}

private struct PersonaEditorSheet: View {
    @Environment(\.dismiss) private var dismiss
    let request: PersonaEditorRequest
    let onSave: (PersonaPresetDraft) throws -> PersonaPreset

    @State private var draft: PersonaPresetDraft
    @State private var errorMessage: String?

    init(
        request: PersonaEditorRequest,
        onSave: @escaping (PersonaPresetDraft) throws -> PersonaPreset
    ) {
        self.request = request
        self.onSave = onSave
        _draft = State(initialValue: request.draft)
    }

    var body: some View {
        VStack(spacing: 0) {
            LLMiniSheetHeader(
                title: request.personaID == nil ? String(localized: "Create Persona") : String(localized: "Edit Persona"),
                scope: String(localized: "Council role")
            )

            ScrollView {
                VStack(alignment: .leading, spacing: 0) {
                    LLMiniSheetSection(title: String(localized: "Identity")) {
                        LLMiniSheetRow(title: String(localized: "Name")) {
                            TextField("Persona name", text: $draft.name)
                                .textFieldStyle(.roundedBorder)
                                .frame(width: LLMiniSheet.inlineControlWidth)
                        }
                        LLMiniSheetRow(title: String(localized: "SF Symbol")) {
                            HStack(spacing: 8) {
                                Image(systemName: draft.symbolName.isEmpty
                                    ? "person.crop.circle"
                                    : draft.symbolName)
                                    .frame(width: 18)
                                TextField("person.crop.circle", text: $draft.symbolName)
                                    .textFieldStyle(.roundedBorder)
                            }
                            .frame(width: LLMiniSheet.inlineControlWidth)
                        }
                        LLMiniSheetRow(title: String(localized: "Category")) {
                            Picker("Category", selection: $draft.category) {
                                ForEach(PersonaCategory.allCases, id: \.self) { category in
                                    Text(category.settingsDisplayName).tag(category)
                                }
                            }
                            .labelsHidden()
                            .pickerStyle(.menu)
                            .frame(width: LLMiniSheet.inlineControlWidth)
                        }
                    }

                    LLMiniSheetSection(title: String(localized: "Role Instructions")) {
                        Text("These instructions affect analysis only and cannot add authority.")
                            .font(LLMiniType.micro)
                            .foregroundStyle(LLMiniUI.textSecondary)
                        TextEditor(text: $draft.systemPrompt)
                            .font(LLMiniType.body)
                            .scrollContentBackground(.hidden)
                            .padding(8)
                            .frame(height: 120)
                            .llminiSurface(cornerRadius: LLMiniUI.Radius.md)
                        Text("\(draft.systemPrompt.utf8.count) / \(SubagentRequest.maximumRoleInstructionBytes) UTF-8 bytes")
                            .font(LLMiniType.monoSmall.monospacedDigit())
                            .foregroundStyle(
                                draft.systemPrompt.utf8.count
                                    <= SubagentRequest.maximumRoleInstructionBytes
                                    ? LLMiniUI.textTertiary : LLMiniUI.critical
                            )
                    }

                    LLMiniSheetSection(title: String(localized: "Read-only Capabilities")) {
                        Text("The selected capabilities are intersected with the parent runtime. Mutation, process, network, and Computer Use tools are never available to Council roles.")
                            .font(LLMiniType.micro)
                            .foregroundStyle(LLMiniUI.textSecondary)
                            .fixedSize(horizontal: false, vertical: true)
                        ForEach(PersonaToolCapability.allCases, id: \.self) { capability in
                            Toggle(
                                capability.settingsDisplayName,
                                isOn: Binding(
                                    get: {
                                        draft.allowedToolCapabilities.contains(capability)
                                    },
                                    set: { enabled in
                                        if enabled {
                                            draft.allowedToolCapabilities.insert(capability)
                                        } else {
                                            draft.allowedToolCapabilities.remove(capability)
                                        }
                                    }
                                )
                            )
                            .toggleStyle(LLMiniToggleStyle())
                        }
                    }

                    LLMiniSheetSection(title: String(localized: "Limits"), showsDivider: false) {
                        LLMiniSheetRow(
                            title: String(localized: "Tool steps"),
                            subtitle: "1–\(SubagentRequest.maximumSteps)"
                        ) {
                            Stepper(
                                value: $draft.stepLimit,
                                in: PersonaPreset.stepRange
                            ) {
                                Text("\(draft.stepLimit)")
                                    .font(LLMiniType.metric.monospacedDigit())
                                    .frame(width: 34, alignment: .trailing)
                            }
                            .frame(width: LLMiniSheet.inlineControlWidth)
                        }
                        LLMiniSheetRow(
                            title: String(localized: "Output tokens"),
                            subtitle: String(localized: "per generation pass")
                        ) {
                            Picker("Output tokens", selection: $draft.outputTokenLimit) {
                                ForEach([128, 256, 512, 1_024, 2_048, 4_096], id: \.self) {
                                    Text($0.formatted()).tag($0)
                                }
                            }
                            .labelsHidden()
                            .pickerStyle(.menu)
                            .frame(width: LLMiniSheet.inlineControlWidth)
                        }
                    }

                    if let errorMessage {
                        Label(errorMessage, systemImage: "exclamationmark.triangle.fill")
                            .font(LLMiniType.micro)
                            .foregroundStyle(LLMiniUI.critical)
                            .textSelection(.enabled)
                            .padding(.horizontal, 18)
                            .padding(.bottom, 10)
                    }
                }
            }

            LLMiniSheetFooter(
                note: String(localized: "Stored locally · custom personas are available across chats")
            ) {
                HStack(spacing: 8) {
                    LLMiniSecondaryButton(title: String(localized: "Cancel")) { dismiss() }
                    LLMiniPrimaryButton(title: String(localized: "Save")) { save() }
                        .keyboardShortcut(.defaultAction)
                }
            }
        }
        .frame(width: LLMiniSheet.width, height: 680)
        .tint(LLMiniUI.accent)
        .background(LLMiniUI.surfaceBase)
    }

    private func save() {
        do {
            _ = try onSave(draft)
            dismiss()
        } catch {
            errorMessage = error.localizedDescription
        }
    }
}

struct SkillCreationSheet: View {
    @Environment(RuntimeCoordinator.self) private var runtime
    @Environment(AppSkillLibrary.self) private var skillLibrary
    @Environment(\.dismiss) private var dismiss

    let automaticallyGenerate: Bool
    let onInstalled: (InstalledAppSkill) -> Void

    @State private var request: String
    @State private var document = ""
    @State private var isGenerating = false
    @State private var errorMessage: String?
    @State private var statusMessage: String?
    @State private var generationTask: Task<Void, Never>?
    @State private var didStartAutomaticGeneration = false

    init(
        initialRequest: String = "",
        automaticallyGenerate: Bool = false,
        onInstalled: @escaping (InstalledAppSkill) -> Void
    ) {
        self.automaticallyGenerate = automaticallyGenerate
        self.onInstalled = onInstalled
        _request = State(initialValue: initialRequest)
    }

    private var requestIsEmpty: Bool {
        request.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    private var requestIsWithinLimit: Bool {
        request.utf8.count <= RuntimeCoordinator.maximumSkillDraftRequestBytes
    }

    private var documentIsEmpty: Bool {
        document.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    private var documentValidationError: String? {
        guard !documentIsEmpty else { return nil }
        guard document.utf8.count <= WorkspaceSkillRuntime.maximumBytesPerFile else {
            return String(localized: "SKILL.md exceeds the \(WorkspaceSkillRuntime.maximumBytesPerFile.formatted())-byte limit.")
        }
        switch SkillDocumentParser.parse(document) {
        case .success:
            return nil
        case .failure(let reason):
            return String(localized: "Invalid SKILL.md: \(reason)")
        }
    }

    private var canGenerate: Bool {
        !requestIsEmpty
            && requestIsWithinLimit
            && runtime.engine.isModelLoaded
            && !runtime.runtimeOperationActive
            && !isGenerating
    }

    private var canSave: Bool {
        !documentIsEmpty
            && documentValidationError == nil
            && !runtime.runtimeOperationActive
            && !isGenerating
    }

    var body: some View {
        VStack(spacing: 0) {
            LLMiniSheetHeader(
                title: String(localized: "Create Skill"),
                scope: runtime.engine.loadedModel?.name ?? String(localized: "local model required")
            )

            ScrollView {
                VStack(alignment: .leading, spacing: 0) {
                    LLMiniSheetSection(title: String(localized: "Task")) {
                        HStack(alignment: .firstTextBaseline) {
                            Text("Describe a repeatable task. LLMmini will draft a reusable SKILL.md with the currently loaded local model.")
                                .font(LLMiniType.caption)
                                .foregroundStyle(LLMiniUI.textSecondary)
                                .fixedSize(horizontal: false, vertical: true)
                            Spacer(minLength: 8)
                            Text("\(request.utf8.count.formatted()) / \(RuntimeCoordinator.maximumSkillDraftRequestBytes.formatted()) bytes")
                                .font(LLMiniType.metric)
                                .foregroundStyle(
                                    requestIsWithinLimit
                                        ? LLMiniUI.textTertiary
                                        : LLMiniUI.critical
                                )
                        }

                        TextEditor(text: $request)
                            .font(LLMiniType.body)
                            .scrollContentBackground(.hidden)
                            .padding(8)
                            .frame(minHeight: 84)
                            .background(editorBackground)
                            .disabled(isGenerating)

                        HStack(spacing: 8) {
                            if isGenerating {
                                ProgressView()
                                    .controlSize(.small)
                                Text("Generating locally…")
                                    .font(LLMiniType.caption)
                                    .foregroundStyle(LLMiniUI.agent)
                            } else if !runtime.engine.isModelLoaded {
                                Label(
                                    "Load a local model before generating a draft.",
                                    systemImage: "cpu"
                                )
                                .font(LLMiniType.caption)
                                .foregroundStyle(LLMiniUI.warning)
                            } else if !requestIsWithinLimit {
                                Label(
                                    "Shorten the request before generating.",
                                    systemImage: "exclamationmark.triangle.fill"
                                )
                                .font(LLMiniType.caption)
                                .foregroundStyle(LLMiniUI.critical)
                            } else if runtime.runtimeOperationActive {
                                Label(
                                    String(localized: "Wait for the current model operation to finish."),
                                    systemImage: "hourglass"
                                )
                                .font(LLMiniType.caption)
                                .foregroundStyle(LLMiniUI.warning)
                            } else {
                                Text("Generation stays on this Mac.")
                                    .font(LLMiniType.caption)
                                    .foregroundStyle(LLMiniUI.textTertiary)
                            }
                            Spacer(minLength: 8)
                            LLMiniSecondaryButton(
                                title: documentIsEmpty ? String(localized: "Generate") : String(localized: "Regenerate"),
                                action: generate
                            )
                            .llminiUnavailable(!canGenerate)
                            .disabled(!canGenerate)
                        }
                    }

                    LLMiniSheetSection(title: String(localized: "SKILL.md preview"), showsDivider: false) {
                        HStack(alignment: .firstTextBaseline) {
                            Text("Review and edit before installing.")
                                .font(LLMiniType.caption)
                                .foregroundStyle(LLMiniUI.textSecondary)
                            Spacer(minLength: 8)
                            Text("\(document.utf8.count.formatted()) / \(WorkspaceSkillRuntime.maximumBytesPerFile.formatted()) bytes")
                                .font(LLMiniType.metric)
                                .foregroundStyle(
                                    document.utf8.count > WorkspaceSkillRuntime.maximumBytesPerFile
                                        ? LLMiniUI.critical
                                        : LLMiniUI.textTertiary
                                )
                        }

                        TextEditor(text: $document)
                            .font(LLMiniType.monoSmall)
                            .scrollContentBackground(.hidden)
                            .padding(8)
                            .frame(minHeight: 240)
                            .background(editorBackground)
                            .disabled(isGenerating)

                        if let documentValidationError {
                            Label(
                                documentValidationError,
                                systemImage: "exclamationmark.triangle.fill"
                            )
                            .font(LLMiniType.caption)
                            .foregroundStyle(LLMiniUI.critical)
                            .textSelection(.enabled)
                        }
                        if let errorMessage {
                            Label(errorMessage, systemImage: "exclamationmark.triangle.fill")
                                .font(LLMiniType.caption)
                                .foregroundStyle(LLMiniUI.critical)
                                .textSelection(.enabled)
                        } else if let statusMessage {
                            Label(statusMessage, systemImage: "checkmark.circle.fill")
                                .font(LLMiniType.caption)
                                .foregroundStyle(LLMiniUI.success)
                        }
                    }
                }
            }

            LLMiniSheetFooter(
                note: String(localized: "The draft is not installed until you choose Save.")
            ) {
                HStack(spacing: 8) {
                    LLMiniSecondaryButton(title: String(localized: "Cancel")) {
                        generationTask?.cancel()
                        dismiss()
                    }
                    .keyboardShortcut(.cancelAction)
                    LLMiniPrimaryButton(title: String(localized: "Save"), action: save)
                        .llminiUnavailable(!canSave)
                        .disabled(!canSave)
                        .keyboardShortcut(.defaultAction)
                }
            }
        }
        .frame(width: LLMiniSheet.width, height: 680)
        .tint(LLMiniUI.accent)
        .background(LLMiniUI.surfaceBase)
        .interactiveDismissDisabled(isGenerating)
        .task {
            guard automaticallyGenerate,
                  !didStartAutomaticGeneration
            else { return }
            didStartAutomaticGeneration = true
            generate()
        }
        .onDisappear {
            generationTask?.cancel()
        }
    }

    private var editorBackground: some View {
        RoundedRectangle(cornerRadius: LLMiniUI.Radius.md, style: .continuous)
            .fill(LLMiniUI.surfaceRaised)
            .overlay(
                RoundedRectangle(cornerRadius: LLMiniUI.Radius.md, style: .continuous)
                    .strokeBorder(LLMiniUI.divider)
            )
    }

    private func generate() {
        guard canGenerate else { return }
        let prompt = request.trimmingCharacters(in: .whitespacesAndNewlines)
        errorMessage = nil
        statusMessage = nil
        isGenerating = true
        generationTask?.cancel()
        generationTask = Task { @MainActor in
            defer {
                isGenerating = false
                generationTask = nil
            }
            do {
                let generated = try await runtime.generateSkillDraft(request: prompt)
                try Task.checkCancellation()
                document = generated
                statusMessage = String(localized: "Draft generated. Review it before saving.")
            } catch is CancellationError {
                return
            } catch {
                errorMessage = error.localizedDescription
            }
        }
    }

    private func save() {
        guard canSave else { return }
        do {
            let installed = try skillLibrary.install(document: document)
            runtime.invalidateAllSessions()
            onInstalled(installed)
            dismiss()
        } catch {
            statusMessage = nil
            errorMessage = error.localizedDescription
        }
    }
}

struct AppSkillRow: View {
    let skill: InstalledAppSkill
    let busy: Bool
    @Binding var enabled: Bool
    let onDelete: () -> Void
    private var bundledGuide: AgentLanguageGuide? {
        skill.isBundled ? AgentLanguageGuide.allCases.first { $0.id == skill.id } : nil
    }
    var body: some View {
        HStack(alignment: .center, spacing: 9) {
            Image(systemName: "doc.text")
                .font(.system(size: 11, weight: .medium))
                .foregroundStyle(skill.isEnabled ? LLMiniUI.accent : LLMiniUI.textTertiary)
                .frame(width: 14)
            VStack(alignment: .leading, spacing: 2) {
                Text(bundledGuide?.title ?? skill.name)
                    .font(LLMiniType.control)
                    .foregroundStyle(LLMiniUI.textPrimary)
                    .lineLimit(1)
                if let filename = skill.sourceFilename {
                    Text("Loaded from \(filename)").font(LLMiniType.micro).foregroundStyle(LLMiniUI.textTertiary)
                }
                Text(bundledGuide?.summary ?? skill.description)
                    .font(LLMiniType.micro)
                    .foregroundStyle(LLMiniUI.textTertiary)
                    .lineLimit(2)
                    .fixedSize(horizontal: false, vertical: true)
            }
            .frame(maxWidth: .infinity, alignment: .leading)

            Toggle(isOn: $enabled) { EmptyView() }
            .accessibilityLabel("Enable \(skill.name)")
            .toggleStyle(LLMiniToggleStyle())
            .controlSize(.small)
            .disabled(busy)
            .llminiUnavailable(busy)

            Button {
                onDelete()
            } label: {
                Image(systemName: "trash")
                    .font(.system(size: 11, weight: .medium))
                    .frame(width: 20, height: 20)
            }
            .buttonStyle(.plain)
            .foregroundStyle(LLMiniUI.textTertiary)
            .disabled(busy)
            .llminiUnavailable(busy)
            .help("Delete \(skill.name)")
            .accessibilityLabel("Delete \(skill.name)")
        }
        .padding(.horizontal, 9)
        .padding(.vertical, 7)
        .background(
            RoundedRectangle(cornerRadius: LLMiniUI.Radius.md, style: .continuous)
                .fill(LLMiniUI.subtleFill)
                .overlay(
                    RoundedRectangle(cornerRadius: LLMiniUI.Radius.md, style: .continuous)
                        .strokeBorder(LLMiniUI.hairline)
                )
        )
    }
}

/// Preserve the copy's location as an action, rather than a transaction filename
/// in the ordinary settings text. The injected action also serves native fixtures.
struct KeptSkillCopyNotice: View {
    let name: String
    let copyURL: URL
    var reveal: (URL) -> Void = { NSWorkspace.shared.activateFileViewerSelecting([$0]) }

    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: LLMiniUI.Space.two) {
            Text("Another copy of “\(name)” was kept in the skills folder.")
                .font(LLMiniType.micro).foregroundStyle(LLMiniUI.textSecondary)
                .fixedSize(horizontal: false, vertical: true).textSelection(.enabled)
            Button("Show in Finder") { reveal(copyURL) }
                .font(LLMiniType.micro).buttonStyle(.link)
                .accessibilityIdentifier("settings.skills.keptCopy.reveal")
        }
    }
}

struct SkillsFolderLocationLabel: View {
    let url: URL
    var body: some View {
        Text("Skills folder: \((url.path as NSString).abbreviatingWithTildeInPath)")
            .font(LLMiniType.caption).foregroundStyle(LLMiniUI.textSecondary)
            .textSelection(.enabled).fixedSize(horizontal: false, vertical: true)
            .help(url.path)
            .accessibilityIdentifier("settings.skills.path")
    }
}


struct SkillsFolderActions: View {
    let changeTitle: String, revealTitle: String
    let changeDisabled: Bool, isMoving: Bool
    let change: () -> Void, reveal: () -> Void
    var body: some View {
        HStack {
            LLMiniSecondaryButton(title: changeTitle) { change() }
                .disabled(changeDisabled)
                .accessibilityIdentifier("settings.skills.change")
            LLMiniSecondaryButton(title: revealTitle) {
                reveal()
            }
            if isMoving {
                ProgressView().controlSize(.small)
                Text("Moving skills…").font(LLMiniType.caption)
            }
        }
    }
}


struct ChatErasureControls: View {
    let title: String, explanation: String
    let disabled: Bool
    let erase: () -> Void
    var body: some View {
        VStack(alignment: .leading, spacing: LLMiniUI.Space.two) {
                Text(explanation)
                    .font(LLMiniType.caption)
                    .foregroundStyle(LLMiniUI.textSecondary)
                LLMiniSecondaryButton(title: title, isDestructive: true) {
                    erase()
                }
                .disabled(disabled)
                .accessibilityIdentifier("settings.eraseAllChats")
        }
    }
}
