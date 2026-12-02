import SwiftUI
import SwiftData
import Foundation

struct ContextCompactionHistoryPresentation {
    static let maximumDisplayedRecords = 50
    static let maximumSummaryCharacters = 2_000

    struct Item: Identifiable, Equatable {
        let id: UUID
        let createdAt: Date
        let summary: String
        let inputTokenEstimate: Int
        let outputTokenCount: Int

        var tokenCaption: String {
            String(localized: "\(inputTokenEstimate) → \(outputTokenCount) tokens")
        }
    }

    static func items(from records: [ContextCompactionRecord]) -> [Item] {
        records.sorted { lhs, rhs in
            if lhs.createdAt != rhs.createdAt {
                return lhs.createdAt > rhs.createdAt
            }
            return lhs.id.uuidString < rhs.id.uuidString
        }
        .prefix(maximumDisplayedRecords)
        .map { record in
            Item(
                id: record.id,
                createdAt: record.createdAt,
                summary: boundedSummary(record.summary),
                inputTokenEstimate: max(0, record.inputTokenEstimate),
                outputTokenCount: max(0, record.outputTokenCount)
            )
        }
    }

    static func boundedSummary(_ summary: String) -> String {
        let trimmed = summary.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return String(localized: "No summary available.") }
        guard trimmed.count > maximumSummaryCharacters else { return trimmed }
        return String(trimmed.prefix(maximumSummaryCharacters - 1)) + "…"
    }
}

struct ContentView: View {
    @AppStorage(AppThemePolicy.preferenceKey) private var chosenThemeRaw = AppTheme.system.rawValue
    @AppStorage(AppWallpaper.opacityPreferenceKey) private var wallpaperOpacity = AppWallpaper.defaultOpacity
    @Environment(ModelLibrary.self) private var library
    @Environment(RuntimeCoordinator.self) private var runtime
    @Environment(ChatStore.self) private var chatStore
    @Environment(\.chatModelRouting) private var modelRouting
    @Environment(\.knowledgeApplication) private var knowledgeApplication
    @Environment(\.scheduledTasks) private var scheduledTasks
    @Environment(\.appIntroduction) private var introduction
    @Environment(\.appUpdates) private var updates
    @Environment(\.appUpdateStartupGate) private var updateStartupGate
    @Environment(\.scenePhase) private var scenePhase
    @State private var introductionWindow = IntroductionWindowState()
    @State private var showIntroduction = false
    @State private var replayAfterSettings = false
    @State private var introductionSettingsSection: SettingsView.Section?
    @State private var showIntroductionSettings = false
    @State private var initialSettingsSection: SettingsView.Section?

    @State private var newChatStorageMode = ChatStorageMode.local
    @State private var selectedThreads = Set<ChatThread>()
    /// The conversation the user has just created, until its composer takes the caret.
    @State private var newConversationFocus: (thread: UUID, request: UUID)?
    @State private var showSettings = false
    @State private var showChatSettings = false
    @State private var showMemorySettings = false
    @State private var showScheduledTasks = false
    /// The task "Edit task" on a chat's card opened.
    @State private var editingScheduledTask: ScheduledTask?
    @State private var showArchive = false
    @State private var showWorkspaceInspector = false
    @State private var workspaceInspectorSection = WorkspaceInspectorSection.files
    @State private var documentTabs = WorkspaceDocumentTabs()
    @State private var streamedFilePresentation = StreamedFilePreviewPresentation()
    @State private var windowActivityVisible = false
    private struct StreamedFilePreviewPolling: Equatable {
        let reader: GenerationTokenProgress.Reader.Identity?
        let visible: Bool
    }
    @AppStorage(StreamedFilePreviewPresentation.visibilityKey) private var streamedFilePreviewEnabled = true
    @State private var showsCompactWorkspaceDocument = false
    private var showsStreamedFilePreview: Bool { streamedFilePresentation.isVisible && streamedFilePreviewEnabled }
    @State private var workspaceFileRequest: WorkspaceFileOpenRequest?
    @State private var shellWindowID = UUID()
    @State private var sidebarVisible = true
    /// Column widths the user dragged to; nil keeps the starting proportions.
    @State private var workspaceChatWidth: CGFloat?
    @State private var workspaceInspectorWidth: CGFloat?
    @State private var workspaceColumnDragStart: WorkspaceColumnWidths?
    @State private var chatStoreError: String?
    @State private var chatStoreErrorIsAboutComputer = false
    @State private var isDeletingChats = false
    @State private var knowledgeSelectionTask: Task<Void, Never>?
    @State private var knowledgeSelectionRequest: UUID?

    let chatController: ChatController
    let applicationDelegate: ApplicationDelegate
    private let macOSPermissions: MacOSPermissions?

    init(chatController: ChatController, applicationDelegate: ApplicationDelegate,
         macOSPermissions: MacOSPermissions? = nil) {
        self.chatController = chatController
        self.applicationDelegate = applicationDelegate
        self.macOSPermissions = macOSPermissions
    }

    #if DEBUG
    private var isNativeUIFixture = false
    private var fixtureRunsIdleMonitor = false
    private var fixtureLayoutRegistry: NativeFixtureLayoutRegistry?

    /// Mount the complete production layout with caller-owned in-memory data.
    /// No model discovery, queue monitoring or app shutdown hooks are installed.
    init(
        chatController: ChatController,
        applicationDelegate: ApplicationDelegate,
        fixtureSelectedThreads: Set<ChatThread>,
        fixtureSidebarVisible: Bool = true,
        fixtureInspectorVisible: Bool = false,
        fixtureFileRequest: WorkspaceFileOpenRequest? = nil,
        fixtureRunsIdleMonitor: Bool = false,
        fixtureLayoutRegistry: NativeFixtureLayoutRegistry? = nil
    ) {
        precondition(AppLaunchPolicy.isIsolatedTestHost(
            environment: ProcessInfo.processInfo.environment
        ))
        self.chatController = chatController
        self.applicationDelegate = applicationDelegate
        self.macOSPermissions = nil
        _selectedThreads = State(initialValue: fixtureSelectedThreads)
        _sidebarVisible = State(initialValue: fixtureSidebarVisible)
        _showWorkspaceInspector = State(initialValue: fixtureInspectorVisible)
        if let fixtureFileRequest {
            let tabs = WorkspaceDocumentTabs()
            tabs.open(fixtureFileRequest)
            _documentTabs = State(initialValue: tabs)
            _workspaceFileRequest = State(initialValue: fixtureFileRequest)
        }
        isNativeUIFixture = true
        self.fixtureRunsIdleMonitor = fixtureRunsIdleMonitor
        self.fixtureLayoutRegistry = fixtureLayoutRegistry
    }
    #endif

    private var runsLifecycleTasks: Bool {
        #if DEBUG
        return !isNativeUIFixture
        #else
        return true
        #endif
    }

    private var runsIdleMonitor: Bool {
        #if DEBUG
        runsLifecycleTasks || fixtureRunsIdleMonitor
        #else
        true
        #endif
    }

    private var currentThread: ChatThread? {
        selectedThreads.count == 1 ? selectedThreads.first : nil
    }

    private var splitThreads: [ChatThread] {
        Array(chatStore.threads.filter { selectedThreads.contains($0) }.prefix(2))
    }

    private var currentProjectPath: String? {
        ProjectFolderSelection.presentationPath(currentThread?.projectPath)
    }

    /// Every project a selected chat names. A folder that is briefly
    /// unreadable still counts, so its shells are not mistaken for abandoned.
    private var shownProjectPaths: [String] {
        Set(selectedThreads.flatMap { thread in
            [thread.projectPath, ProjectFolderSelection.presentationPath(thread.projectPath)].compactMap { $0 }
        }).sorted()
    }

    private var workspaceInspectorAvailable: Bool {
        WorkspaceInspectorAvailability.isAvailable(
            hasCurrentThread: currentThread != nil,
            hasValidProjectPath: currentProjectPath != nil,
            isSplitView: selectedThreads.count == 2
        )
    }

    private var hasWorkspaceDocumentPane: Bool {
        showsStreamedFilePreview || !documentTabs.tabs.isEmpty
    }

    private var streamedFileReader: GenerationTokenProgress.Reader? {
        guard workspaceInspectorAvailable, let thread = currentThread else { return nil }
        return presentationRuntime(for: thread).engine.agentActivityReader(for: thread.id)
    }

    /// Where the window has scheduled tasks, a chat's task card can open them.
    private var openScheduledTaskAction: (@MainActor (UUID) -> Void)? {
        guard let scheduledTasks else { return nil }
        // "Edit task" opens that task; one that is gone leaves the list.
        return { identifier in
            if let task = scheduledTasks.tasks.first(where: { $0.id == identifier && $0.thread != nil }) {
                editingScheduledTask = task
            } else {
                showScheduledTasks = true
            }
        }
    }

    private func openWorkspaceFile(_ path: String, line: Int?, inline: Bool) {
        guard workspaceInspectorAvailable, let thread = currentThread,
              let rootPath = currentProjectPath else { return }
        workspaceFileRequest = WorkspaceFileOpenRequest(
            path: path,
            line: line,
            rootPath: URL(fileURLWithPath: rootPath, isDirectory: true).path,
            threadKey: thread.id.uuidString.lowercased()
        )
        if let workspaceFileRequest { documentTabs.open(workspaceFileRequest) }
        if !inline { showsCompactWorkspaceDocument = true }
        showWorkspaceInspector = true
    }

    private func agentBarLayout(
        for thread: ChatThread,
        availableContentWidth: CGFloat,
        hasResizableSiblingPane: Bool
    ) -> AgentBarLayout {
        AgentBarLayoutPolicy.resolved(
            showsWorkspaceControls: thread.agentMode || thread.projectContextEnabled,
            availableContentWidth: availableContentWidth,
            hasResizableSiblingPane: hasResizableSiblingPane
        )
    }

    private func approvalPauseAction(
        for request: ApprovalRequest
    ) -> (@MainActor () async -> Bool)? {
        guard chatController.canPauseTask(for: request) else { return nil }
        return { @MainActor in
            await chatController.pauseTaskAndWait(for: request, using: runtime)
        }
    }

    @ViewBuilder
    private var workspacePresentation: some View {
        let pendingApproval = modelRouting == nil ? chatController.pendingApproval.flatMap {
            chatController.offersFirstCommandChoice(for: $0) ? nil : $0
        } : nil
        let wallpaper = (AppTheme(rawValue: chosenThemeRaw) ?? .system).wallpaper

        GeometryReader { geometry in
            let compact = geometry.size.width < LLMiniUI.compactBreakpoint
            let paneCount = selectedThreads.count == 2 ? 2 : 1
            let inspectorMinimum = hasWorkspaceDocumentPane && workspaceInspectorSection == .files
                ? 220 : LLMiniUI.inspectorIdealWidth
            let paneLayout = ConversationPaneWidthPolicy.layout(totalWidth: geometry.size.width,
                sidebar: sidebarVisible, inspector: showWorkspaceInspector && workspaceInspectorAvailable,
                preview: workspaceInspectorAvailable && hasWorkspaceDocumentPane,
                paneCount: paneCount, inspectorWidth: inspectorMinimum)
            let inlineInspector = paneLayout.showsInspector
            let inlinePreview = paneLayout.showsPreview
            let allowsInlinePreview = paneLayout.previewFitsInline
            let agentBarContentWidth = max(0, paneLayout.chatPaneWidth - ConversationPaneWidthPolicy.composerHorizontalInsets)
            let hasResizableSibling = paneCount > 1 || inlineInspector || inlinePreview

            VStack(spacing: 0) {
                HStack(spacing: 0) {
                    if paneLayout.sidebarWidth > 0 {
                        SidebarTitleBar(onToggleSidebar: { sidebarVisible = false })
                            .frame(width: paneLayout.sidebarWidth)
                            .workspaceSurface(LLMiniUI.surfaceSidebar, wallpaperOpacity: 0.30)
                    }

                    WorkspaceHeader(
                        thread: currentThread,
                        sidebarVisible: $sidebarVisible,
                        showMemorySettings: $showMemorySettings,
                        showWorkspaceInspector: $showWorkspaceInspector,
                        workspaceInspectorAvailable: workspaceInspectorAvailable && paneLayout.inspectorFitsInline,
                        onOpenChatSettings: { showChatSettings = true },
                        compact: compact
                    )
                    .environment(currentThread.map(presentationRuntime) ?? runtime)
                }
                .frame(height: LLMiniUI.toolbarHeight)

                if let updates { AppUpdateBanner(updates: updates) }

                ModelResourceStatusView(runtime: runtime, secondary: modelRouting?.owners.secondary.runtime)

                HStack(spacing: 0) {
                    if paneLayout.sidebarWidth > 0 {
                        sidebar(
                            width: paneLayout.sidebarWidth,
                            showsTitleBar: false
                        )
                    }

                    // The columns right of the sidebar have explicit widths
                    // that always add up to the width that is left. A split
                    // view decided them before and, once a pane had come and
                    // gone, could keep the conversation wider than the window.
                    let inspectorThread = inlineInspector && currentProjectPath != nil ? currentThread : nil
                    let inspectorPath = inspectorThread == nil ? nil : currentProjectPath
                    let columns = WorkspaceColumnsPolicy.widths(
                        total: geometry.size.width - paneLayout.sidebarWidth,
                        showsPreview: inlinePreview, showsInspector: inspectorThread != nil,
                        inspectorMinimum: inspectorMinimum,
                        inspectorIdeal: inspectorMinimum == 220 ? 280 : LLMiniUI.inspectorIdealWidth,
                        chatWidth: workspaceChatWidth, inspectorWidth: workspaceInspectorWidth)
                    HStack(spacing: 0) {
                        mainPane(
                            agentBarContentWidth: agentBarContentWidth,
                            hasResizableSibling: hasResizableSibling, stacksConversations: paneLayout.stacksConversations
                        )
                        .frame(width: columns.chat)
                        .conversationGeometrySurface("workspace-chat-column")

                        if inlinePreview {
                            WorkspaceColumnDivider(identifier: "workspace.divider.preview",
                                onDrag: { resizeWorkspaceColumns(from: columns, chatBy: $0) },
                                onEnd: { workspaceColumnDragStart = nil })
                            ZStack {
                                if !documentTabs.tabs.isEmpty {
                                    WorkspaceDocumentPane(model: documentTabs) { workspaceFileRequest = nil }
                                        .opacity(showsStreamedFilePreview ? 0 : 1)
                                        .allowsHitTesting(!showsStreamedFilePreview)
                                        .accessibilityHidden(showsStreamedFilePreview)
                                }
                                if showsStreamedFilePreview {
                                    StreamedFilePreviewPane(presentation: streamedFilePresentation)
                                        .transition(.opacity)
                                }
                            }
                            .animation(.easeInOut(duration: 0.25), value: showsStreamedFilePreview)
                            .frame(width: columns.preview)
                            .conversationGeometrySurface("workspace-preview-column")
                        }
                        if let thread = inspectorThread, let path = inspectorPath {
                            WorkspaceColumnDivider(identifier: "workspace.divider.inspector",
                                onDrag: { resizeWorkspaceColumns(from: columns, inspectorBy: -$0) },
                                onEnd: { workspaceColumnDragStart = nil })
                            WorkspaceInspector(
                                rootURL: URL(fileURLWithPath: path, isDirectory: true),
                                threadKey: thread.id.uuidString.lowercased(),
                                openRequest: workspaceFileRequest,
                                thread: thread,
                                openDocument: { path, line in openWorkspaceFile(path, line: line, inline: allowsInlinePreview) },
                                selectedDocumentPath: documentTabs.selectedPath, selectedDocumentLine: documentTabs.selectedLine,
                                onSectionChange: { workspaceInspectorSection = $0 },
                                authorizeShell: {
                                    do {
                                        try await presentationController(for: thread).projectFolderAccess.requestAsync(
                                            for: URL(fileURLWithPath: path), in: thread)
                                        return true
                                    } catch { return false }
                                }
                            )
                            .frame(width: columns.inspector)
                            .conversationGeometrySurface("workspace-inspector")
                        }
                    }
                    .frame(width: max(0, geometry.size.width - paneLayout.sidebarWidth), alignment: .leading)
                    .conversationGeometrySurface("workspace-columns")
                    // A pane that comes or goes returns the columns to their
                    // starting proportions, as the split view did.
                    .onChange(of: WorkspaceColumnsSignature(preview: inlinePreview,
                        inspectorMinimum: inspectorThread == nil ? 0 : inspectorMinimum)) {
                        workspaceChatWidth = nil
                        workspaceInspectorWidth = nil
                        workspaceColumnDragStart = nil
                    }
                }
            }
            .frame(width: geometry.size.width, alignment: .leading)
            .environment(\.liveFilePreviewFitsInline, allowsInlinePreview)
            .environment(\.openWorkspaceFile, OpenWorkspaceFileAction { path, line in
                openWorkspaceFile(path, line: line, inline: allowsInlinePreview)
            })
            // "Edit task" on a chat's scheduled-task card opens the tasks.
            .environment(\.openScheduledTask, openScheduledTaskAction)
        }
        .sheet(isPresented: $showsCompactWorkspaceDocument, onDismiss: {
            documentTabs.closeAll()
            workspaceFileRequest = nil
        }) {
            WorkspaceDocumentPane(model: documentTabs) { showsCompactWorkspaceDocument = false }
                .llminiSheetSize(minWidth: 440, idealWidth: 600, minHeight: 360, idealHeight: 520)
                // A read-only viewer: a quit request may close it.
                .closesForQuitRequest { showsCompactWorkspaceDocument = false }
        }
        .onExitCommand {
            if !documentTabs.tabs.isEmpty { documentTabs.closeAll(); workspaceFileRequest = nil }
        }
        .disabled(isDeletingChats || updates?.isInstalling == true || updateStartupGate?.pending == true)
        .ignoresSafeArea(.container, edges: .top)
        .background {
            WorkspaceWallpaperView(wallpaper: wallpaper, opacity: wallpaperOpacity)
                .ignoresSafeArea(.container, edges: .top)
        }
        .toolbarBackgroundVisibility(wallpaper == .none ? .automatic : .hidden, for: .windowToolbar)
        .environment(\.workspaceWallpaperEnabled, wallpaper != .none && AppWallpaper.resolvedOpacity(wallpaperOpacity) > 0)
        .background {
            if runsLifecycleTasks, let modelRouting {
                RoutedQueueMonitors(routing: modelRouting, library: library)
                RoutedApprovalSheetHost(routing: modelRouting, library: library)
            }
        }
        .background { if runsLifecycleTasks { IntroductionWindowProbe(state: introductionWindow).frame(width: 0, height: 0) } }
        .task(id: introductionWindow.usable) {
            guard runsLifecycleTasks, introductionWindow.usable else { return }
            updateStartupGate?.windowReady()
        }
        .onChange(of: introductionEligibility) { _, eligibility in
            presentIntroductionIfEligible()
        }
        .sheet(isPresented: $showSettings, onDismiss: {
            introductionWindow.refresh()
            if replayAfterSettings {
                replayAfterSettings = false
                if introduction?.claimReplay() == true { showIntroduction = true }
            } else if !applicationDelegate.quitRequestInProgress {
                // Settings closed for a quit request must not use up the
                // first-run introduction on a window that is about to go.
                presentIntroductionIfEligible()
            }
        }) {
            SettingsView(initialSection: initialSettingsSection, replayIntroduction: introduction == nil ? nil : {
                replayAfterSettings = true; showSettings = false
            })
        }
        .sheet(isPresented: $showIntroduction, onDismiss: {
            introduction?.dismissed()
            introductionWindow.refresh()
        }) {
            IntroductionView(memory: .live(model: library.selectedModel), openSettings: { section in
                introductionSettingsSection = section; showIntroductionSettings = true
            }, finish: { showIntroduction = false })
                .sheet(isPresented: $showIntroductionSettings) {
                    SettingsView(initialSection: introductionSettingsSection, replayIntroduction: {
                        showIntroductionSettings = false
                    })
                }
                // The tour has nothing to answer or type: a quit request
                // closes it as Skip does. Its "Open in Settings" leads to
                // Setup, where a restart is asked with the tour still under
                // Settings.
                .closesForQuitRequest { showIntroduction = false }
        }
        .sheet(item: $editingScheduledTask) { task in
            if let scheduledTasks, let owner = task.thread {
                ScheduleTaskSheet(thread: owner, coordinator: scheduledTasks, editing: task)
            }
        }
        .sheet(isPresented: $showScheduledTasks) {
            if let scheduledTasks {
                ScheduledTasksView(coordinator: scheduledTasks, newTaskThread: currentThread) { thread in
                    selectedThreads = [thread]
                    showScheduledTasks = false
                }
                // The list has nothing typed in it; closing is its Done.
                .closesForQuitRequest { showScheduledTasks = false }
            }
        }
        .sheet(isPresented: $showArchive) {
            ArchiveView(
                store: chatStore,
                onRestore: restoreThreads,
                onDeletePermanently: deleteThreadsAfterStopping
            )
            // Registered here, not inside ArchiveView, which Settings also
            // shows embedded. While "Delete permanently?" is open it stays.
            .closesForQuitRequest { showArchive = false }
        }
        .sheet(isPresented: $showChatSettings) {
            if let thread = currentThread {
                ChatSettingsView(
                    thread: thread,
                    isGenerating: presentationController(for: thread).isGenerating(thread: thread),
                    onOpenAppSettings: {
                        showChatSettings = false
                        DispatchQueue.main.asyncAfter(deadline: .now() + 0.25) {
                            showSettings = true
                        }
                    }
                )
                .environment(presentationRuntime(for: thread))
            }
        }
        .sheet(isPresented: $showMemorySettings) {
            if let thread = currentThread {
                MemorySettingsView(thread: thread, controller: presentationController(for: thread))
                    .environment(presentationRuntime(for: thread))
            }
        }
        .sheet(item: Binding(
            get: { pendingApproval },
            set: { newValue in
                guard newValue == nil, let pendingApproval else { return }
                chatController.respond(to: pendingApproval, approved: false)
            }
        )) { request in
            ApprovalSheet(
                request: request,
                onResolve: { approved, allowAll in
                    chatController.respond(
                        to: request,
                        approved: approved,
                        allowAll: allowAll
                    )
                },
                onDecline: { instruction in
                    chatController.decline(to: request, instruction: instruction)
                },
                onPause: approvalPauseAction(for: request)
            )
            .id(request.id)
        }
        // A refused app access or a paused Computer task is not a problem of
        // the saved chats, and is not announced as one.
        .alert(chatStoreError.map(ScheduledRunRefusal.isAboutComputer) ?? chatStoreErrorIsAboutComputer
               ? Text("Computer") : Text("Local Chat Storage"), isPresented: Binding(
            get: { chatStoreError != nil },
            set: { if !$0 { chatStoreError = nil } }
        )) {
            Button("OK", role: .cancel) { chatStoreError = nil }
        } message: {
            Text(chatStoreError ?? "")
        }
        // The title stays as it was while the alert leaves the screen.
        .onChange(of: chatStoreError) { _, message in
            if let message { chatStoreErrorIsAboutComputer = ScheduledRunRefusal.isAboutComputer(message) }
        }
    }

    private var introductionEligibility: IntroductionEligibility {
        let lanes = modelRouting.map { [($0.owners.primary.runtime, $0.owners.primary.controller),
            ($0.owners.secondary.runtime, $0.owners.secondary.controller)] } ?? [(runtime, chatController)]
        let idle = !library.hasComposerPreparation
            && modelRouting?.owners.anyRuntimeOperationActive != true && lanes.allSatisfy { runtime, controller in
                !runtime.runtimeOperationActive && !runtime.runSupervisor.hasActiveRun
                    && runtime.engine.phase != .loading && runtime.engine.phase != .generating
                    && !controller.isGenerating && controller.pendingApproval == nil && controller.pendingQuestion == nil
                    && controller.pendingResumePreparations == 0 && !controller.admissionSuspended
            }
        return .init(interactiveWindow: introductionWindow.interactive, activeScene: scenePhase == .active, idle: idle && updateStartupGate?.pending != true,
            unobstructed: !showSettings && !showChatSettings && !showMemorySettings && !showScheduledTasks && !showArchive
                && chatStoreError == nil && !isDeletingChats,
            lifecycleEnabled: runsLifecycleTasks, testHost: AppLaunchPolicy.isIsolatedTestHost(environment: ProcessInfo.processInfo.environment))
    }

    private func presentIntroductionIfEligible() {
        guard introductionEligibility.canPresent else { return }
        if introduction?.claimAutomatic(eligible: true) == true { showIntroduction = true }
    }

    private var workspaceLifecycle: some View {
        workspacePresentation
        .onChange(of: chatController.agentPersistenceWarning) { _, warning in
            if let warning { chatStoreError = warning }
        }
        .onChange(of: modelRouting?.owners.secondary.controller.agentPersistenceWarning) { _, warning in
            if let warning { chatStoreError = warning }
        }
        .onChange(of: modelRouting?.owners.secondary.runtime.computerPersistenceWarning) { _, warning in
            if let warning { chatStoreError = warning }
        }
        .onChange(of: runtime.computerPersistenceWarning) { _, warning in
            if let warning { chatStoreError = warning }
        }
        .onAppear {
            runtime.chatAccess = chatStore.persistence
            guard runsLifecycleTasks else { return }
            if chatStoreError == nil, let warning = chatStore.persistenceError {
                chatStoreError = warning
            }
            if chatStoreError == nil,
               let warning = chatController.agentPersistenceWarning {
                chatStoreError = warning
            }
            updates?.startAutomaticChecks()
            // The delegate shows this when it cancels the quit, above any open
            // sheet; the alert of this view would wait behind one.
            lifecycleActions.installQuitHandlers(on: applicationDelegate, updates: updates) {
                applicationDelegate.noteRefusalReason($0)
            }
        }
        .onChange(of: selectedThreads) { _, _ in
            if let pending = newConversationFocus, selectedThreads.map(\.id) != [pending.thread] {
                newConversationFocus = nil
            }
            let identities = Set(selectedThreads.map { $0.runtimeDescriptor.identity })
            for lane in lifecycleActions.lanes { lane.controller.cancelUnselectedProjectProgressRead(keeping: identities) }
            SpeechPlayback.shared.stop()
            prepareSelectedConversations()
        }
        .onChange(of: knowledgeApplication?.canPrepareForOrdinaryConversation) { _, ready in
            if ready == true { prepareSelectedConversations() }
        }
        .onChange(of: knowledgeApplication?.revision) { _, _ in prepareSelectedConversations() }
        .onDisappear {
            knowledgeSelectionTask?.cancel()
            knowledgeSelectionTask = nil; knowledgeSelectionRequest = nil
            streamedFilePresentation.update(nil)
        }
        .background(WindowActivityReader { windowActivityVisible = $0 })
        .environment(\.windowActivityVisible, windowActivityVisible)
        .task(id: StreamedFilePreviewPolling(reader: streamedFileReader?.identity, visible: windowActivityVisible)) {
            guard !Task.isCancelled else { return }
            guard let reader = streamedFileReader else { streamedFilePresentation.update(nil); return }
            // Seed the layout even when the window has no active clock.
            streamedFilePresentation.update(reader.snapshot)
            while windowActivityVisible, !Task.isCancelled {
                do { try await Task.sleep(for: .milliseconds(250)) }
                catch { return }
                guard !Task.isCancelled else { return }
                streamedFilePresentation.update(reader.snapshot)
            }
        }
        .onChange(of: currentThread?.id) { _, _ in workspaceFileRequest = nil; documentTabs.closeAll() }
        .onChange(of: showWorkspaceInspector) { _, visible in
            if !visible { workspaceFileRequest = nil; documentTabs.closeAll() }
        }
        .onChange(of: selectedThreads.count) { _, _ in
            if !workspaceInspectorAvailable { showWorkspaceInspector = false }
        }
        .onChange(of: currentProjectPath) { _, _ in
            workspaceFileRequest = nil
            documentTabs.closeAll()
            if !workspaceInspectorAvailable { showWorkspaceInspector = false }
        }
    }

    var body: some View {
        workspaceLifecycle
        .refreshMacOSPermissions(macOSPermissions)
        .overlay(alignment: .top) {
            if let macOSPermissions, !macOSPermissions.lostAfterUpdate.isEmpty {
                MacOSPermissionUpdateNotice(permissions: macOSPermissions) { openSettings(.setup) }
                    .padding().frame(maxWidth: 680)
            }
        }
        .onChange(of: shownProjectPaths, initial: true) { _, paths in
            WorkspaceShellSessions.shared.setShownProjects(
                paths.map { URL(fileURLWithPath: $0, isDirectory: true) }, window: shellWindowID)
        }
        .background(WindowCloseReader {
            WorkspaceShellSessions.shared.setShownProjects([], window: shellWindowID)
        }.frame(width: 0, height: 0))
        .task {
            guard runsLifecycleTasks else { return }
            await library.scan()
        }
        .task(id: currentThread?.modelChoiceData) {
            guard runsLifecycleTasks, let currentThread, currentThread.comparisonEnabledStorage != true,
                  let choice = try? modelRouting?.choice(for: currentThread),
                  choice.prefersExternalEngine == true else { return }
            // A saved external choice requests runtime discovery again after
            // relaunch. Native chats never start Python just to list a fallback.
            library.requestExternalFallback(for: choice.modelIdentifier)
            await library.refreshExternalEngine()
        }
        .task {
            guard runsLifecycleTasks else { return }
            if let modelRouting { await modelRouting.owners.monitorSystemMemory() }
            else { await runtime.monitorSystemMemory() }
        }
        .task {
            guard runsIdleMonitor else { return }
            await runtime.monitorModelIdleUnload()
        }
        .task {
            guard runsLifecycleTasks, modelRouting == nil else { return }
            await chatController.monitorQueuedTurns(
                threads: { chatStore.threads.filter { $0.modelChoiceData == nil } },
                availableModels: { library.models },
                runtime: runtime
            )
        }
        .task {
            guard runsLifecycleTasks, let scheduledTasks else { return }
            await scheduledTasks.monitor()
        }
        .environment(\.archivedChats, ArchivedChatsActions(store: chatStore,
            restore: restoreThreads, delete: deleteThreadsAfterStopping))
        .environment(\.eraseAllChats, ContentViewLifecycleActions.eraseAllChatsAction(actions: { lifecycleActions }, begin: {
            guard !isDeletingChats else { return false }
            isDeletingChats = true
            return true
        }, end: {
            isDeletingChats = false
        }, didErase: { deletedIDs, erasure in
            library.removeAllComposerDrafts()
            removeComputerAppAccess(for: deletedIDs)
            modelRouting?.removeDeleted(deletedIDs)
            selectedThreads.removeAll()
            return erasureMessage(erasure)
        }))
    }

    private func presentationRuntime(for thread: ChatThread) -> RuntimeCoordinator {
        guard let modelRouting, let stamp = try? modelRouting.route(for: thread, library: library),
              let lane = try? modelRouting.lane(for: stamp) else { return runtime }
        return lane.runtime
    }

    private func presentationController(for thread: ChatThread) -> ChatController {
        guard let modelRouting, let stamp = try? modelRouting.route(for: thread, library: library),
              let lane = try? modelRouting.lane(for: stamp) else { return chatController }
        return lane.controller
    }

    /// A divider drag moves from the widths the drag started with. The
    /// columns policy keeps every column at or above its minimum.
    private func resizeWorkspaceColumns(from current: WorkspaceColumnWidths,
                                        chatBy chatDelta: CGFloat = 0, inspectorBy inspectorDelta: CGFloat = 0) {
        let start = workspaceColumnDragStart ?? current
        if workspaceColumnDragStart == nil { workspaceColumnDragStart = current }
        if chatDelta != 0 { workspaceChatWidth = start.chat + chatDelta }
        if inspectorDelta != 0 { workspaceInspectorWidth = start.inspector + inspectorDelta }
    }

    private func sidebar(
        width: CGFloat,
        showsTitleBar: Bool
    ) -> some View {
        SidebarView(
            threads: chatStore.threads,
            selectedThreads: $selectedThreads,
            newChatStorageMode: $newChatStorageMode,
            onOpenSettings: { openSettings(.general) },
            onToggleSidebar: { sidebarVisible = false },
            onNewChat: newChat,
            onNewCouncil: newCouncil,
            onArchive: archiveThreads,
            showsTitleBar: showsTitleBar,
            onOpenScheduledTasks: scheduledTasks == nil ? nil : { showScheduledTasks = true },
            onOpenArchive: { showArchive = true },
            isWorking: isWorking,
            runMark: runMark
        )
        .frame(width: width)
    }

    private func mainPane(
        agentBarContentWidth: CGFloat,
        hasResizableSibling: Bool,
        stacksConversations: Bool
    ) -> some View {
        VStack(spacing: 0) {
            Group {
                if let thread = currentThread {
                    RoutedConversationPane(
                        thread: thread,
                        fallbackController: chatController,
                        bottomDockHeight: LLMiniUI.bottomDockMinimumHeight,
                        agentBarLayout: agentBarLayout(
                            for: thread,
                            availableContentWidth: agentBarContentWidth,
                            hasResizableSiblingPane: hasResizableSibling
                        )
                    )
                    .environment(\.newConversationFocus, newConversationFocusRequest(for: thread))
                    .id(thread.persistentModelID)
                    #if DEBUG
                    .background {
                        if let fixtureLayoutRegistry {
                            NativeFixtureLayoutProbe(registry: fixtureLayoutRegistry, tag: .single(thread.id))
                                .allowsHitTesting(false)
                                .accessibilityHidden(true)
                        }
                    }
                    #endif
                } else if selectedThreads.count == 2 {
                    Group {
                        if stacksConversations {
                            VSplitView { splitConversationPanes(agentBarContentWidth, stacked: true) }
                        } else {
                            HSplitView { splitConversationPanes(agentBarContentWidth, stacked: false) }
                        }
                    }
                    #if DEBUG
                    .background {
                        if let fixtureLayoutRegistry {
                            NativeFixtureLayoutProbe(registry: fixtureLayoutRegistry, tag: .split(splitThreads.map(\.id)))
                                .allowsHitTesting(false)
                                .accessibilityHidden(true)
                        }
                    }
                    #endif
                } else if selectedThreads.count > 2 {
                    MultiSelectionView(count: selectedThreads.count) {
                        archiveThreads(selectedThreads)
                    }
                } else {
                    EmptyStateView(onStart: newChat)
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .workspaceSurface(LLMiniUI.surfaceBase)
        }
    }

    private func splitConversationPanes(_ agentBarContentWidth: CGFloat, stacked: Bool) -> some View {
        ForEach(splitThreads) { thread in
            // Keep the split view's direct child stable when
            // a saved model revision remounts its conversation.
            VStack(spacing: 0) {
                RoutedConversationPane(
                    thread: thread,
                    fallbackController: chatController,
                    bottomDockHeight: LLMiniUI.bottomDockMinimumHeight,
                    agentBarLayout: agentBarLayout(
                        for: thread,
                        availableContentWidth: agentBarContentWidth,
                        hasResizableSiblingPane: true
                    )
                )
            }
            .environment(\.shortComposerPane, stacked)
            .frame(minWidth: ConversationPaneWidthPolicy.chatPaneMinimumWidth, maxWidth: .infinity,
                minHeight: stacked ? 270 : nil, maxHeight: .infinity)
            #if DEBUG
            .background {
                if let fixtureLayoutRegistry {
                    NativeFixtureLayoutProbe(registry: fixtureLayoutRegistry, tag: .pane(thread.id, in: splitThreads.map(\.id)))
                        .allowsHitTesting(false)
                        .accessibilityHidden(true)
                }
            }
            #endif
            .id(thread.persistentModelID)
        }
    }

    private func newChat() {
        newConversation(intent: .chat)
    }

    /// Browsing and drafting stay immediate. Only an idle owner releases its
    /// previous retrieval allocation, through the same joined path as Send.
    private func prepareSelectedConversations() {
        guard knowledgeSelectionTask == nil, let knowledgeApplication,
              knowledgeApplication.canPrepareForOrdinaryConversation,
              !selectedThreads.isEmpty,
              selectedThreads.allSatisfy({ modelRouting?.presentationChoice(for: $0)?.use != .retrievalText }) else { return }
        let targets = Array(selectedThreads), request = UUID()
        knowledgeSelectionRequest = request
        knowledgeSelectionTask = Task { @MainActor in
            defer {
                if knowledgeSelectionRequest == request {
                    knowledgeSelectionTask = nil; knowledgeSelectionRequest = nil
                }
            }
            do { try await knowledgeApplication.prepareConversationSelection(for: targets) }
            catch is CancellationError {}
            catch KnowledgeError.busy {} // The existing run owns the lane; retry when it becomes idle.
            catch { chatStoreError = error.localizedDescription }
        }
    }

    private func newConversationFocusRequest(for thread: ChatThread) -> NewConversationFocusRequest? {
        guard let pending = newConversationFocus, pending.thread == thread.id else { return nil }
        let state = $newConversationFocus
        return .init(id: pending.request) {
            if state.wrappedValue?.request == pending.request { state.wrappedValue = nil }
        }
    }

    private func newCouncil() {
        newConversation(intent: .council)
    }

    private func newConversation(intent: ChatCreationIntent) {
        do {
            let requestedMode = newChatStorageMode
            let thread = try chatStore.createThread(
                mode: requestedMode,
                intent: intent
            )
            selectedThreads = [thread]
            newConversationFocus = (thread.id, UUID())
            if requestedMode == .temporary {
                newChatStorageMode = .local
            }
        } catch {
            chatStoreError = String(localized: "The chat could not be created locally: \(error.localizedDescription)")
        }
    }

    private func openSettings(_ section: SettingsView.Section) {
        initialSettingsSection = section
        showSettings = true
    }

    private func archiveThreads(_ threadsToArchive: Set<ChatThread>) {
        guard !threadsToArchive.isEmpty else { return }
        Task { @MainActor in
            do {
                try await lifecycleActions.archive(threadsToArchive)
                removeComputerAppAccess(for: threadsToArchive.map { $0.runtimeDescriptor.identity })
                selectedThreads.subtract(threadsToArchive)
            } catch {
                chatStoreError = String(localized: "The selected chat was not moved to the Archive: \(error.localizedDescription)")
            }
        }
    }

    private func restoreThreads(_ threadsToRestore: Set<ChatThread>) {
        do {
            try chatStore.restore(threadsToRestore)
            modelRouting?.restoreRoutes(for: Array(threadsToRestore))
        } catch {
            chatStoreError = String(localized: "The chat was not restored: \(error.localizedDescription)")
        }
    }

    /// The Computer app grant is RAM-only and belongs to one chat in use.
    private func removeComputerAppAccess(for identities: [ChatRuntimeIdentity]) {
        let lanes = modelRouting.map { [$0.owners.primary, $0.owners.secondary] } ?? []
        for id in identities {
            if lanes.isEmpty { runtime.computerApps.removeAccess(forDeletedChatID: id) }
            else { for lane in lanes { lane.runtime.computerApps.removeAccess(forDeletedChatID: id) } }
        }
    }

    /// A chat whose model is generating or whose Agent task is running.
    private func isWorking(_ thread: ChatThread) -> Bool {
        let lanes = modelRouting.map { [$0.owners.primary, $0.owners.secondary] } ?? []
        if lanes.isEmpty { return chatController.isActive(thread: thread) }
        return lanes.contains { $0.controller.isActive(thread: thread) }
    }

    /// What the run of a chat is doing now, for the sidebar's mark; nil when
    /// no run is going on.
    private func runMark(_ thread: ChatThread) -> RunMark? {
        let controllers = modelRouting.map { [$0.owners.primary.controller, $0.owners.secondary.controller] }
            ?? [chatController]
        guard let controller = controllers.first(where: { $0.isActive(thread: thread) }) else { return nil }
        return controller.runActivity.map { RunMarkPolicy.mark(for: $0.state) } ?? .working
    }

    /// Generation, knowledge jobs and the model session with its KV cache.
    @MainActor
    private func stopModelWork(in threads: Set<ChatThread>, includingAllRuntimeWork: Bool = false) async throws {
        try await lifecycleActions.stopModelWork(in: threads, includingAllRuntimeWork: includingAllRuntimeWork)
    }

    @MainActor
    private func deleteThreadsAfterStopping(
        _ threadsToDelete: Set<ChatThread>
    ) async throws -> String {
        guard !isDeletingChats else { return String(localized: "Erasure is already in progress.") }
        isDeletingChats = true
        let controllers = modelRouting.map { [$0.owners.primary.controller, $0.owners.secondary.controller] }
            ?? [chatController]
        scheduledTasks?.suspendAdmission()
        for controller in controllers { controller.suspendAdmission() }
        defer {
            for controller in controllers { controller.resumeAdmission() }
            scheduledTasks?.resumeAdmission()
            isDeletingChats = false
        }
        // Only the deleted chats' work stops; another chat's task keeps running.
        try await stopModelWork(in: threadsToDelete)
        for controller in controllers { await controller.waitForResumePreparation() }
        await scheduledTasks?.waitForPreparation()
        let deletedIDs = threadsToDelete.map { $0.runtimeDescriptor.identity }
        let deletedRunIDs = Set(threadsToDelete.flatMap { $0.runRecords.map(\.id) })
        for controller in controllers { controller.discardDeletedChatContinuations(Set(deletedIDs)) }
        let erasure = try await chatStore.deletePermanently(threadsToDelete)
        if let modelRouting {
            modelRouting.owners.primary.runtime.forgetDeletedRuns(deletedRunIDs)
            modelRouting.owners.secondary.runtime.forgetDeletedRuns(deletedRunIDs)
        } else { runtime.forgetDeletedRuns(deletedRunIDs) }
        for id in deletedIDs { library.removeComposerDraft(for: id.threadID) }
        removeComputerAppAccess(for: deletedIDs)
        modelRouting?.removeDeleted(deletedIDs)
        selectedThreads.subtract(threadsToDelete)
        return erasureMessage(erasure)
    }

    private var lifecycleActions: ContentViewLifecycleActions {
        let lanes = modelRouting.map {
            [(controller: $0.owners.primary.controller, runtime: $0.owners.primary.runtime),
             (controller: $0.owners.secondary.controller, runtime: $0.owners.secondary.runtime)]
        } ?? [(controller: chatController, runtime: runtime)]
        return .init(store: chatStore, lanes: lanes, scheduler: scheduledTasks, knowledge: knowledgeApplication)
    }

    private func erasureMessage(_ outcome: ChatStoreErasure.Outcome) -> String {
        switch outcome {
        case .erased:
            String(localized: "Erased")
        case .notNeeded:
            String(localized: "Deleted. There was no saved chat data to erase.")
        case .busy, .failed:
            String(localized: "Erasure pending (\(chatStore.erasureDetail?.shortCode ?? "pending")). LLMmini will retry before opening chats at the next launch.")
        }
    }

}

// Internal so isolated native fixtures can reuse the real header without
// mounting ContentView's application lifecycle and background monitors.
struct WorkspaceHeader: View {
    let thread: ChatThread?
    @Binding var sidebarVisible: Bool
    @Binding var showMemorySettings: Bool
    @Binding var showWorkspaceInspector: Bool
    let workspaceInspectorAvailable: Bool
    var onOpenChatSettings: () -> Void = {}
    var compact = false
    @State private var showsRuntimeDetails = false
    @State private var showsContextInspector = false

    var body: some View {
        HStack(spacing: 10) {
            if !sidebarVisible {
                // Leave the system traffic lights unobstructed in compact mode.
                Spacer().frame(width: 98)
                Button { sidebarVisible = true } label: {
                    Image(systemName: "sidebar.left").frame(width: 26, height: 28)
                }
                .buttonStyle(.plain)
                .foregroundStyle(LLMiniUI.textSecondary)
                .help("Show sidebar")
                .accessibilityLabel("Show sidebar")
                .accessibilityIdentifier("workspace.showSidebar")
            }

            if let thread {
                if thread.councilEnabled {
                    Image(systemName: "person.3.sequence")
                        .foregroundStyle(LLMiniUI.textSecondary)
                        .help("Council: Expert, Critic, then Chair")
                        .accessibilityLabel("Council conversation")
                }
                Text(thread.displayTitle)
                    .font(LLMiniType.control)
                    .foregroundStyle(LLMiniUI.textPrimary)
                    .lineLimit(1)
                    .truncationMode(.middle)
                    .frame(maxWidth: compact ? 220 : 420, alignment: .leading)
                    .fixedSize(horizontal: false, vertical: true)
                    .help(thread.displayTitle)
                    .accessibilityLabel(thread.isTemporary
                        ? String(localized: "\(thread.displayTitle), temporary chat") : thread.displayTitle)
                if thread.isTemporary {
                    Image(systemName: "timer")
                        .font(LLMiniType.caption)
                        .foregroundStyle(LLMiniUI.textTertiary)
                        .help("Temporary conversation — removed when LLMmini quits")
                }
            } else {
                Text("LLMmini")
                    .font(LLMiniType.control)
                    .foregroundStyle(LLMiniUI.textSecondary)
            }
            Spacer(minLength: 8)
            if thread != nil {
                Menu {
                    if workspaceInspectorAvailable {
                        Button {
                            showWorkspaceInspector.toggle()
                        } label: {
                            Label(showWorkspaceInspector
                                  ? String(localized: "Hide files and Git") : String(localized: "Files and Git"),
                                  systemImage: "folder")
                        }
                        .accessibilityIdentifier("workspace.inspector")
                    }
                    Button { showMemorySettings = true } label: {
                        Label("Memory…", systemImage: LLMiniUI.memorySymbol)
                    }
                    .accessibilityIdentifier("workspace.memory")
                    Button(action: onOpenChatSettings) {
                        Label("Conversation settings…", systemImage: "slider.horizontal.3")
                    }
                    .accessibilityIdentifier("workspace.chatSettings")
                    Divider()
                    Button { showsRuntimeDetails = true } label: {
                        Label("Runtime details…", systemImage: "gauge.with.dots.needle.33percent")
                    }
                    .accessibilityIdentifier("workspace.runtimeDetails")
                    Button { showsContextInspector = true } label: {
                        Label("Context inspector", systemImage: "text.magnifyingglass")
                    }
                    .accessibilityIdentifier("workspace.contextInspector")
                } label: {
                    Image(systemName: "sidebar.trailing")
                        .font(LLMiniType.body)
                        .frame(width: 30, height: 30)
                        .contentShape(Rectangle())
                }
                .menuStyle(.borderlessButton)
                .menuIndicator(.hidden)
                .fixedSize()
                .foregroundStyle(LLMiniUI.textSecondary)
                .help("Conversation details")
                .accessibilityLabel("Conversation details")
                .accessibilityIdentifier("workspace.details")
                .popover(isPresented: $showsRuntimeDetails, arrowEdge: .bottom) {
                    RuntimeDetailsPanel(thread: thread)
                }
                .sheet(isPresented: $showsContextInspector) {
                    if let thread {
                        ContextInspectionView(thread: thread)
                            .closesForQuitRequest { showsContextInspector = false }
                    }
                }
            }
        }
        .padding(.leading, 18)
        .padding(.trailing, 14)
        .frame(height: LLMiniUI.toolbarHeight)
        .workspaceSurface(LLMiniUI.surfaceBase)
    }
}

struct MultiSelectionView: View {
    let count: Int
    let onArchive: () -> Void

    var body: some View {
        VStack(spacing: 18) {
            Image(systemName: "checkmark.circle.fill")
                .font(.system(size: 42, weight: .light))
                .foregroundStyle(LLMiniUI.textSecondary)
                .symbolRenderingMode(.hierarchical)
            Text("\(count) chats selected")
                .font(LLMiniType.title)
            Text("Manage the selected conversations together.")
                .font(LLMiniType.body)
                .foregroundStyle(LLMiniUI.textSecondary)
            Button(action: onArchive) {
                Label("Move \(count) Chats to Archive", systemImage: "archivebox")
            }
            .buttonStyle(.bordered)
            Text("⇧-click selects a range · ⌘-click toggles a chat")
                .font(LLMiniType.caption)
                .foregroundStyle(LLMiniUI.textTertiary)
        }
        .padding(32)
        .llminiSurface(cornerRadius: LLMiniUI.Radius.lg)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .padding(40)
    }
}

struct EmptyStateView: View {
    var onStart: () -> Void

    var body: some View {
        VStack(spacing: 20) {
            Text("What are we working on?")
                .font(LLMiniType.welcome)
                .multilineTextAlignment(.center)
                .foregroundStyle(LLMiniUI.textPrimary)
            Button(action: onStart) {
                Label("New conversation", systemImage: "square.and.pencil")
                    .font(LLMiniType.body)
                    .padding(.horizontal, 14)
                    .padding(.vertical, 9)
                    .background(RoundedRectangle(cornerRadius: LLMiniUI.Radius.md).fill(LLMiniUI.subtleFill))
            }
            .buttonStyle(.plain)
            .accessibilityIdentifier("workspace.newConversation")
            .help("Start a conversation · ⌘N")
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .padding(32)
    }
}

/// Immutable display measurements also let native specimens cover larger Macs.
struct RuntimeMetricValues {
    let contextUsed: Int
    let contextLimit: Int
    let memoryUsedGB: Double
    let totalMemoryGB: Double
    let tokensPerSecond: Double?
}

/// Runtime readings used by the status chips.
@MainActor
enum RuntimeMetricPresentation {
    struct Readings {
        let contextUsed: Int
        let tokensPerSecond: Double?
    }

    static func readings(thread: ChatThread?, engine: LLMEngine) -> Readings {
        if let thread, let side = ComparisonRuntimePresentation.latest(thread: thread, engine: engine) {
            return .init(contextUsed: ComparisonRuntimePresentation.contextUsed(side),
                         tokensPerSecond: ComparisonRuntimePresentation.speed(side))
        }
        guard let thread else { return .init(contextUsed: 0, tokensPerSecond: nil) }
        if let pass = GenerationMetricsPresentation.activeCouncilPass(thread: thread, engine: engine) {
            let used: Int
            if let prompt = pass.promptTokens, prompt >= 0,
               let generated = pass.generationTokens, generated >= 0 {
                used = prompt + generated
            } else { used = thread.contextTokens }
            let speed = GenerationPassMetrics(pass).tokensPerSecond.flatMap {
                $0.isFinite && $0 > 0 ? $0 : nil
            }
            return .init(contextUsed: used, tokensPerSecond: speed)
        }
        let measured = GenerationMetricsPresentation.metrics(thread: thread, engine: engine)?
            .passes.last(where: { ($0.tokensPerSecond ?? 0) > 0 })?.tokensPerSecond
        let speed = engine.phase == .generating
            ? engine.generationSpeed(for: thread.runtimeDescriptor.identity.threadID) ?? measured
            : measured
        // Agent passes own their prompt/decode receipts; they do not update
        // ChatSession's KV counter. Keep the last measured pass through prefill.
        let contextUsed: Int
        if thread.agentMode {
            if let measured = GenerationMetricsPresentation.metrics(thread: thread, engine: engine)?.passes
                .last(where: { ($0.promptTokens ?? -1) >= 0 }) {
                contextUsed = max(0, measured.promptTokens ?? 0) + max(0, measured.generationTokens ?? 0)
            } else {
                // Prefill can publish a canonical count before completion/pass
                // statistics exist. Decode that fallback only when needed.
                let canonical = thread.runRecords.filter {
                    $0.parentRunIdentifier == nil && ($0.kind == "agent" || $0.kind == "agent-resume")
                }.max { $0.updatedAt < $1.updatedAt }?.runtimeState?.contextState.currentPromptTokens
                contextUsed = canonical.flatMap { $0 > 0 ? $0 : nil } ?? thread.contextTokens
            }
        } else {
            contextUsed = thread.contextTokens
        }
        return .init(contextUsed: contextUsed, tokensPerSecond: speed)
    }
}

struct EngineStatusView: View {
    @Environment(RuntimeCoordinator.self) private var runtime
    @Environment(\.scenePhase) private var scenePhase
    let thread: ChatThread?
    var compact = false
    var values: RuntimeMetricValues? = nil
    var memoryTitle = String(localized: "MEM")
    var speedTitle = String(localized: "Speed")
    @State private var presentedMetric: Metric?

    private typealias Metric = RuntimeMetric

    private var engine: LLMEngine { runtime.engine }
    private var comparisonSide: ComparisonFlowState.Side? {
        thread.flatMap { ComparisonRuntimePresentation.latest(thread: $0, engine: engine) }
    }
    private var runtimeReadings: RuntimeMetricPresentation.Readings {
        RuntimeMetricPresentation.readings(thread: thread, engine: engine)
    }
    private var measuredGenerationSpeed: Double? {
        if let values { return values.tokensPerSecond }
        return runtimeReadings.tokensPerSecond
    }
    private var totalMemoryGB: Double {
        values?.totalMemoryGB ?? Double(HostMemory.physicalBytes) / 1_073_741_824
    }
    private var memoryUsedGB: Double { values?.memoryUsedGB ?? engine.systemMemoryUsedGB }
    private var latestAgentRunIsCompacting: Bool {
        thread?.runRecords
            .filter { $0.kind == "agent" || $0.kind == "agent-resume" }
            .max { $0.updatedAt < $1.updatedAt }?
            .status == .compacting
    }
    private var agentContextBudget: AgentContextBudget? {
        guard let thread, thread.agentMode else { return nil }
        let latest = thread.runRecords
            .filter { $0.kind == "agent" || $0.kind == "agent-resume" }
            .max(by: { $0.updatedAt < $1.updatedAt })
        if let persisted = latest?.runtimeState?.contextState.budget {
            return persisted
        }
        return AgentContextBudget.calibrated(
            modelMaximumTokens: engine.effectiveContextTokens,
            backendSafePrefillTokens: engine.maximumSafePrefillTokens,
            generationReserveTokens: GenerationPolicy.agentPassMaxTokens(
                thread.maxTokens, isGGUF: engine.isGGUFLoaded
            )
        )
    }

    var body: some View {
        Group {
            if compact { compactMetrics }
            else { fullMetrics }
        }
        .popover(item: $presentedMetric) { metric in
            metricPopover(metric).padding(14).frame(width: metric.popoverWidth)
        }
        .task(id: scenePhase) {
            guard values == nil, scenePhase == .active else { return }
            await runtime.monitorVisibleMemory()
        }
    }

    private var contextPresentation: ContextMeterPresentation {
        .init(usedTokens: values?.contextUsed ?? runtimeReadings.contextUsed,
            contextLimit: values?.contextLimit ?? comparisonSide?.contextLimit ?? agentContextBudget?.effectivePromptTokens ?? engine.effectiveContextTokens)
    }

    private var fullMetrics: some View {
        RuntimeMetricChips(context: contextPresentation, memoryUsedGB: memoryUsedGB, totalMemoryGB: totalMemoryGB,
            measuredGenerationSpeed: measuredGenerationSpeed, isCompacting: latestAgentRunIsCompacting,
            memoryTitle: memoryTitle, speedTitle: speedTitle, select: { presentedMetric = $0 })
    }

    private var compactMetrics: some View {
        HStack(spacing: 6) {
            contextPill
            metricPill(
                title: String(localized: "MEM"),
                metric: .memory,
                accessibilityValue: Text("\(memoryUsedGB, specifier: "%.2f") of \(totalMemoryGB, specifier: "%.0f") gigabytes used")
            ) {
                if compact {
                    Text("\(memoryUsedGB, specifier: "%.1f") GB")
                        .monospacedDigit()
                } else {
                Text("\(memoryUsedGB, specifier: "%.2f") / \(totalMemoryGB, specifier: "%.0f") GB")
                    .monospacedDigit()
                }
            }
            Group {
                metricPill(
                    title: String(localized: "Speed"),
                    metric: .speed,
                    accessibilityValue: measuredGenerationSpeed.map {
                        Text("\($0, specifier: "%.1f") tokens per second")
                    } ?? Text("No generation speed measured")
                ) {
                    (measuredGenerationSpeed.map { Text("\($0, specifier: "%.1f") tok/s") }
                        ?? Text("— tok/s"))
                        .monospacedDigit()
                }
            }
        }
        .fixedSize()
        .conversationGeometrySurface("runtime-metrics")
    }

    private var contextPill: some View {
        let presentation = contextPresentation
        let color = contextColor(presentation.severity)

        return Button {
            presentedMetric = .context
        } label: {
            VStack(alignment: .leading, spacing: 3) {
                HStack(spacing: 6) {
                    if !compact {
                    Text("CTX")
                        .font(.system(size: 9, design: .monospaced))
                        .foregroundStyle(LLMiniUI.textTertiary)
                    }
                    Text(latestAgentRunIsCompacting ? String(localized: "Compacting…") : presentation.label)
                        .font(.system(size: 11, weight: .medium, design: .monospaced))
                        .foregroundStyle(latestAgentRunIsCompacting ? LLMiniUI.agent : color)
                        .monospacedDigit()
                }
                ZStack(alignment: .leading) {
                    RoundedRectangle(cornerRadius: 2)
                        .fill(LLMiniUI.textPrimary.opacity(0.10))
                    RoundedRectangle(cornerRadius: 2)
                        .fill(latestAgentRunIsCompacting ? LLMiniUI.agent : color)
                        .frame(width: (compact ? 86 : 118) * (presentation.progress ?? 0))
                }
                .frame(width: compact ? 86 : 118, height: 3)
            }
            .padding(.horizontal, 9)
            .padding(.vertical, 4)
            .background(
                RoundedRectangle(cornerRadius: LLMiniUI.Radius.sm)
                    .fill(LLMiniUI.subtleFill)
                    .overlay(
                        RoundedRectangle(cornerRadius: LLMiniUI.Radius.sm)
                            .strokeBorder(LLMiniUI.divider)
                    )
            )
        }
        .buttonStyle(.plain)
        .accessibilityLabel(presentation.accessibilityLabel)
        .conversationGeometrySurface("runtime-metric-context")
    }

    private func contextColor(_ severity: ContextMeterSeverity) -> Color {
        switch severity {
        case .normal, .unavailable: LLMiniUI.textPrimary
        case .warning: LLMiniUI.warning
        case .critical: LLMiniUI.critical
        }
    }

    private func metricPill<Content: View>(
        title: String,
        metric: Metric,
        accessibilityValue: Text,
        @ViewBuilder content: () -> Content
    ) -> some View {
        Button {
            presentedMetric = metric
        } label: {
            HStack(spacing: 6) {
                if !compact {
                Text(title)
                    .font(.system(size: 9, weight: .medium, design: .monospaced))
                    .foregroundStyle(LLMiniUI.textTertiary)
                }
                content()
                    .font(LLMiniType.metric)
                    .foregroundStyle(LLMiniUI.textPrimary)
            }
            .padding(.horizontal, 9)
            .frame(height: 26)
            .background(
                RoundedRectangle(cornerRadius: LLMiniUI.Radius.sm)
                    .fill(LLMiniUI.subtleFill)
                    .overlay(
                        RoundedRectangle(cornerRadius: LLMiniUI.Radius.sm)
                            .strokeBorder(LLMiniUI.divider)
                    )
            )
        }
        .buttonStyle(.plain)
        .accessibilityLabel(metric.accessibilityLabel)
        .accessibilityValue(accessibilityValue)
        .conversationGeometrySurface("runtime-metric-" + metric.rawValue)
    }

    @ViewBuilder
    private func metricPopover(_ metric: Metric) -> some View {
        switch metric {
        case .context:
            VStack(alignment: .leading, spacing: 7) {
                Label("Context", systemImage: "gauge.with.dots.needle.33percent")
                    .font(LLMiniType.section)
                if let comparisonSide, let limit = comparisonSide.contextLimit {
                    let used = ComparisonRuntimePresentation.contextUsed(comparisonSide)
                    Text("\(used.formatted()) of \(limit.formatted()) tokens")
                    ProgressView(value: min(1, Double(used) / Double(max(1, limit))))
                } else if let thread {
                    if let modelLimit = engine.effectiveContextTokens {
                        let advertisedLimit = engine.loadedModel?.contextLength
                            ?? modelLimit
                        let displayLimit = agentContextBudget?.effectivePromptTokens
                            ?? modelLimit
                        let used = contextPresentation.usedTokens
                        Text("\(used.formatted()) of \(displayLimit.formatted()) tokens")
                        ProgressView(value: min(1, Double(used) / Double(max(1, displayLimit))))
                        if modelLimit != advertisedLimit {
                            Text("GGUF active context: \(modelLimit.formatted()) · Advertised: \(advertisedLimit.formatted())")
                                .foregroundStyle(LLMiniUI.textSecondary)
                        }
                        if let budget = agentContextBudget {
                            Text("Agent effective budget: \((budget.effectivePromptTokens ?? modelLimit).formatted())")
                            Text("Backend safe prefill: \((budget.backendSafePrefillTokens ?? modelLimit).formatted()) · Model maximum: \(advertisedLimit.formatted())")
                                .foregroundStyle(LLMiniUI.textSecondary)
                        }
                    } else {
                        Text("Load a model to measure context usage.")
                            .foregroundStyle(LLMiniUI.textSecondary)
                    }
                    Text("\(thread.compactionCount) automatic compactions")
                        .foregroundStyle(LLMiniUI.textSecondary)
                    compactionHistory(for: thread)
                } else {
                    Text("Load a model to measure context usage.")
                        .foregroundStyle(LLMiniUI.textSecondary)
                }
            }
        case .memory:
            VStack(alignment: .leading, spacing: 7) {
                Label("System Memory", systemImage: "memorychip")
                    .font(LLMiniType.section)
                Text("\(memoryUsedGB, specifier: "%.2f") GB used of \(totalMemoryGB, specifier: "%.0f") GB")
                ProgressView(value: min(1, memoryUsedGB / max(1, totalMemoryGB)))
            }
        case .speed:
            VStack(alignment: .leading, spacing: 7) {
                Label("Generation Speed", systemImage: "speedometer")
                    .font(LLMiniType.section)
                (measuredGenerationSpeed.map { Text("\($0, specifier: "%.1f") tokens per second") }
                    ?? Text("No generation speed measured"))
                    .foregroundStyle(measuredGenerationSpeed != nil ? .primary : .secondary)
            }
        }
    }

    @ViewBuilder
    private func compactionHistory(for thread: ChatThread) -> some View {
        let items = ContextCompactionHistoryPresentation.items(
            from: thread.compactionRecords
        )
        if !items.isEmpty {
            Divider()
                .padding(.vertical, 2)
            Text("Compaction history")
                .font(LLMiniType.section)
            ScrollView {
                LazyVStack(spacing: 6) {
                    ForEach(items) { item in
                        DisclosureGroup {
                            Text(item.summary)
                                .font(.system(size: 11))
                                .foregroundStyle(LLMiniUI.textSecondary)
                                .textSelection(.enabled)
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .padding(.top, 6)
                        } label: {
                            VStack(alignment: .leading, spacing: 2) {
                                Text(item.createdAt.formatted(
                                    date: .abbreviated,
                                    time: .shortened
                                ))
                                .font(.system(size: 11, weight: .medium))
                                Text(item.tokenCaption)
                                    .font(.system(size: 10, design: .monospaced))
                                    .foregroundStyle(LLMiniUI.textTertiary)
                                    .monospacedDigit()
                            }
                        }
                        .padding(8)
                        .background(
                            RoundedRectangle(cornerRadius: LLMiniUI.Radius.sm)
                                .fill(LLMiniUI.subtleFill)
                        )
                    }
                }
            }
            .frame(maxHeight: 260)
        }
    }
}

#if DEBUG
/// Passive, fixture-injected measurements of actual SwiftUI background views.
/// The registry never retains a native view/window or changes layout/selection.
@MainActor
final class NativeFixtureLayoutRegistry {
    struct Tag: Hashable {
        enum Role: String { case split, pane, single }
        let role: Role
        let threads: [UUID]
        let thread: UUID?
        static func split(_ threads: [UUID]) -> Self { .init(role: .split, threads: threads, thread: nil) }
        static func pane(_ thread: UUID, in threads: [UUID]) -> Self { .init(role: .pane, threads: threads, thread: thread) }
        static func single(_ thread: UUID) -> Self { .init(role: .single, threads: [thread], thread: thread) }
    }
    struct Measurement {
        let token: UUID
        let tag: Tag
        let frame: NSRect
    }
    struct Snapshot {
        let measurements: [Measurement]
        let registeredCount: Int
        let unavailable: [String]
    }
    struct ObservationFailure: Error {
        let reason: String
        let diagnostics: [String: any Sendable]
    }
    private final class Entry {
        weak var view: NSView?
        var tag: Tag
        init(view: NSView, tag: Tag) { self.view = view; self.tag = tag }
    }
    private weak var ownedWindow: NSWindow?
    private weak var ownedContent: NSView?
    private var bound = false
    private var closed = false
    private var overflowed = false
    private var entries: [UUID: Entry] = [:]

    func bind(content: NSView, window: NSWindow) throws {
        guard !bound, !closed, window.contentView === content, content.window === window else {
            throw failure("exact-owned-probe-root-required")
        }
        bound = true; ownedWindow = window; ownedContent = content
    }
    fileprivate func register(_ view: NSView, tag: Tag, token: UUID) {
        entries = entries.filter { $0.value.view != nil }
        guard !closed, entries.count < 8, entries[token] == nil else { overflowed = true; return }
        entries[token] = Entry(view: view, tag: tag)
    }
    fileprivate func update(_ view: NSView, tag: Tag, token: UUID) {
        guard !closed, let entry = entries[token], entry.view === view else { overflowed = true; return }
        entry.tag = tag
    }
    fileprivate func unregister(_ view: NSView, token: UUID) {
        guard entries[token]?.view === view else { return }
        entries.removeValue(forKey: token)
    }
    func close() { closed = true; entries.removeAll(); ownedWindow = nil; ownedContent = nil }
    private func failure(_ reason: String) -> ObservationFailure {
        .init(reason: reason, diagnostics: ["kind": "owned-SwiftUI-background-NSView", "reason": reason,
            "registeredProbeCount": entries.count, "bound": bound, "closed": closed])
    }
    func snapshot(content: NSView, window: NSWindow) throws -> Snapshot {
        guard bound, !closed, !overflowed, ownedWindow === window, ownedContent === content,
              window.contentView === content, content.window === window else {
            throw failure("closed-overflowed-or-foreign-probe-root")
        }
        // A deallocated/dismantled old probe cannot supply a cached rectangle.
        entries = entries.filter { $0.value.view != nil }
        var measured: [Measurement] = [], unavailable: [String] = []
        var tags = Set<Tag>()
        for (token, entry) in entries.sorted(by: { $0.key.uuidString < $1.key.uuidString }) {
            guard let view = entry.view else { continue }
            if !tags.insert(entry.tag).inserted { unavailable.append("duplicate-tag") }
            guard let actualWindow = view.window else { unavailable.append("detached-probe"); continue }
            guard actualWindow === window, view !== content, view.isDescendant(of: content) else {
                throw failure("foreign-or-outside-content-probe")
            }
            guard !view.isHiddenOrHasHiddenAncestor else { unavailable.append("hidden-probe"); continue }
            measured.append(.init(token: token, tag: entry.tag, frame: content.convert(view.bounds, from: view)))
        }
        return .init(measurements: measured, registeredCount: entries.count, unavailable: unavailable)
    }
}

@MainActor
struct NativeFixtureLayoutProbe: NSViewRepresentable {
    let registry: NativeFixtureLayoutRegistry
    let tag: NativeFixtureLayoutRegistry.Tag
    func makeNSView(context: Context) -> NativeFixtureLayoutProbeView {
        NativeFixtureLayoutProbeView(registry: registry, tag: tag)
    }
    func updateNSView(_ view: NativeFixtureLayoutProbeView, context: Context) { view.update(tag: tag) }
    static func dismantleNSView(_ view: NativeFixtureLayoutProbeView, coordinator: ()) { view.detach() }
}

@MainActor
final class NativeFixtureLayoutProbeView: NSView {
    private weak var registry: NativeFixtureLayoutRegistry?
    private let token = UUID()
    init(registry: NativeFixtureLayoutRegistry, tag: NativeFixtureLayoutRegistry.Tag) {
        self.registry = registry
        super.init(frame: .zero)
        setAccessibilityElement(false)
        registry.register(self, tag: tag, token: token)
    }
    @available(*, unavailable)
    required init?(coder: NSCoder) { fatalError("init(coder:) is unavailable") }
    override var intrinsicContentSize: NSSize {
        NSSize(width: NSView.noIntrinsicMetric, height: NSView.noIntrinsicMetric)
    }
    override func hitTest(_ point: NSPoint) -> NSView? { nil }
    override var isOpaque: Bool { false }
    func update(tag: NativeFixtureLayoutRegistry.Tag) { registry?.update(self, tag: tag, token: token) }
    func detach() { registry?.unregister(self, token: token); registry = nil }
}
#endif

enum RuntimeMetric: String, Identifiable {
        case context, memory, speed
        var id: String { rawValue }

        var accessibilityLabel: String {
            switch self {
            case .context: String(localized: "Context status")
            case .memory: String(localized: "Memory status")
            case .speed: String(localized: "Speed status")
            }
        }

        var popoverWidth: CGFloat {
            self == .context ? 340 : 260
        }
    }

struct RuntimeMetricChips: View {
    let context: ContextMeterPresentation
    let memoryUsedGB: Double, totalMemoryGB: Double
    let measuredGenerationSpeed: Double?
    var isCompacting = false
    var memoryTitle = String(localized: "MEM")
    var speedTitle = String(localized: "Speed")
    var select: (RuntimeMetric) -> Void = { _ in }
    var body: some View {
        let memory = Text("\(memoryUsedGB, specifier: "%.2f") / \(totalMemoryGB, specifier: "%.0f") GB")
        let speed = measuredGenerationSpeed.map { Text("\($0, specifier: "%.1f") tok/s") } ?? Text("— tok/s")
        return HStack(spacing: LLMiniUI.Space.sm) {
            fullMetric(.context, title: "CTX",
                value: Text(isCompacting ? String(localized: "Compacting…") : context.label),
                accessibilityValue: Text(context.accessibilityLabel),
                color: isCompacting ? LLMiniUI.agent : contextColor(context.severity), progress: context.progress)
            fullMetric(.memory, title: memoryTitle, value: memory,
                accessibilityValue: Text("\(memoryUsedGB, specifier: "%.2f") of \(totalMemoryGB, specifier: "%.0f") gigabytes used"))
            fullMetric(.speed, title: speedTitle, value: speed,
                accessibilityValue: measuredGenerationSpeed.map { Text("\($0, specifier: "%.1f") tokens per second") }
                    ?? Text("No generation speed measured"))
        }
        .fixedSize(horizontal: false, vertical: true)
        .frame(maxWidth: .infinity, alignment: .leading)
        .conversationGeometrySurface("runtime-metrics")
    }

    private func fullMetric(_ metric: RuntimeMetric, title: String, value: Text, accessibilityValue: Text,
                            color: Color = LLMiniUI.textPrimary, progress: Double? = nil) -> some View {
        Button { select(metric) } label: {
            VStack(alignment: .leading, spacing: LLMiniUI.Space.xxs) {
                Text(title).font(LLMiniType.metricLabel)
                    .foregroundStyle(LLMiniUI.textTertiary)
                    .conversationGeometrySurface("runtime-tile-title")
                value.font(LLMiniType.metric)
                    .monospacedDigit().foregroundStyle(color).fixedSize(horizontal: false, vertical: true)
                GeometryReader { geometry in
                    if metric == .context {
                        RoundedRectangle(cornerRadius: 2).fill(LLMiniUI.textPrimary.opacity(0.10))
                        RoundedRectangle(cornerRadius: 2).fill(color)
                            .frame(width: geometry.size.width * (progress ?? 0))
                    }
                }.frame(height: 3).accessibilityHidden(true)
            }
            .padding(.horizontal, LLMiniUI.Space.md)
            .frame(minWidth: 0, maxWidth: .infinity, minHeight: 44, maxHeight: .infinity, alignment: .leading)
            .background(RoundedRectangle(cornerRadius: LLMiniUI.Radius.sm).fill(LLMiniUI.subtleFill)
                .overlay(RoundedRectangle(cornerRadius: LLMiniUI.Radius.sm).strokeBorder(LLMiniUI.divider)))
        }
        .buttonStyle(.plain)
        .frame(minWidth: 0, maxWidth: .infinity, maxHeight: .infinity)
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(metric.accessibilityLabel).accessibilityValue(accessibilityValue)
        .conversationGeometrySurface("runtime-metric-" + metric.rawValue)
    }

    private func contextColor(_ severity: ContextMeterSeverity) -> Color {
        switch severity {
        case .normal, .unavailable: LLMiniUI.textPrimary
        case .warning: LLMiniUI.warning
        case .critical: LLMiniUI.critical
        }
    }
}

/// The handlers registered by ContentView own the same lanes from admission
/// revocation through worker joins and final store mutation. Keeping the
/// callbacks together also lets isolated lifecycle tests use their real route.
@MainActor
struct ContentViewLifecycleActions {
    let store: ChatStore
    let lanes: [(controller: ChatController, runtime: RuntimeCoordinator)]
    let scheduler: ScheduledTaskCoordinator?
    let knowledge: KnowledgeApplicationCoordinator?

    func installQuitHandlers(
        on delegate: ApplicationDelegate,
        updates: AppUpdates? = nil,
        reportError: @escaping @MainActor (String) -> Void
    ) {
        delegate.install(finalize: {
            do { try store.shutdown() }
            catch {
                reportError(String(localized: "LLMmini stayed open because local chat data could not be saved safely: \(error.localizedDescription)"))
                throw error
            }
        }, cancelled: {
            for lane in lanes { lane.controller.resumeAdmission() }
            for lane in lanes { lane.runtime.resumeUpdateAdmission() }
            knowledge?.resumeUpdateAdmission()
            scheduler?.resumeAdmission()
            updates?.startAutomaticChecks()
        }, approved: {
            for lane in lanes { await lane.runtime.memoryStore.clearAll() }
        }) {
            scheduler?.suspendAdmission()
            knowledge?.suspendUpdateAdmission()
            for lane in lanes { lane.controller.suspendAdmission() }
            for lane in lanes { lane.runtime.suspendUpdateAdmission() }
            await updates?.cancelAndJoin()
            // Signal every lane before joining any of them.
            for lane in lanes { _ = lane.runtime.runSupervisor.requestCancellation() }
            do {
                for lane in lanes { await lane.controller.waitForResumePreparation() }
                await scheduler?.waitForPreparation()
                await knowledge?.cancelAndJoin()
                await WorkspaceShellSessions.shared.shutdown()
                for lane in lanes { await lane.controller.cancelAgentMemoryReviewAndWait() }
                for lane in lanes { try await lane.runtime.prepareForTermination() }
                try GitChildControl.requireCompletedCleanup()
                guard lanes.allSatisfy({ $0.runtime.engine.isModelLifecycleFullyReleased }) else {
                    throw DualModelRuntimeOwners.Failure.nativeReleaseStillPending
                }
                // Only the delegate's synchronous final approval destroys the
                // volatile state; this save leaves a rejected Quit reusable.
                try store.saveLocalChanges()
            } catch {
                reportError(String(localized: "LLMmini stayed open because local chat data could not be saved safely: \(error.localizedDescription)"))
                return false
            }
            await PrivacyLifecycle.finishShutdown()
            return true
        }
    }

    /// Removing chats from the sidebar archives them. Their model work and
    /// the programs they left running stop first, exactly as before a
    /// permanent deletion: an archived chat shows no Stop control.
    func archive(_ threads: Set<ChatThread>, programs: AppLaunchSessions = .shared) async throws {
        try await stopModelWork(in: threads)
        guard await programs.stopPrograms(of: threads.map { $0.runtimeDescriptor.identity }) else {
            throw GitChildControl.CleanupFailure()
        }
        try store.archive(threads)
    }

    func stopModelWork(in threads: Set<ChatThread>, includingAllRuntimeWork: Bool = false) async throws {
        for thread in threads {
            for lane in lanes { lane.runtime.engine.cancelContextDiagnostics(threadID: thread.runtimeDescriptor.identity.threadID) }
        }
        for lane in lanes where threads.contains(where: { lane.controller.isActive(thread: $0) }) {
            await lane.controller.stopAndWait(using: lane.runtime)
        }
        if includingAllRuntimeWork {
            for lane in lanes { try await lane.runtime.cancelCurrentRunAndWait() }
        }
        await knowledge?.cancelAndJoin(ifChat: Set(threads.map { $0.runtimeDescriptor.identity }))
        for thread in threads {
            for lane in lanes { lane.runtime.invalidateSession(for: thread.runtimeDescriptor) }
        }
        // A lane working on another chat retains its own generation.
        for lane in lanes where !lane.controller.isGenerating && !lane.runtime.runSupervisor.hasActiveRun {
            await lane.runtime.engine.waitForSessionInvalidation()
        }
    }

    static func eraseAllChatsAction(
        actions: @escaping @MainActor @Sendable () -> ContentViewLifecycleActions,
        begin: @escaping @MainActor @Sendable () -> Bool,
        end: @escaping @MainActor @Sendable () -> Void,
        didErase: @escaping @MainActor @Sendable ([ChatRuntimeIdentity], ChatStoreErasure.Outcome) async -> String
    ) -> EraseAllChatsAction {
        EraseAllChatsAction(perform: { includingManualMemoryFacts in
            guard begin() else { return String(localized: "Erasure is already in progress.") }
            let current = actions()
            let lanes = current.lanes, scheduler = current.scheduler, knowledge = current.knowledge, store = current.store
            scheduler?.suspendAdmission()
            for lane in lanes { lane.controller.suspendAdmission() }
            defer {
                for lane in lanes { lane.controller.resumeAdmission() }
                scheduler?.resumeAdmission()
                end()
            }
            let threads = Set(store.threads + store.archivedThreads)
            try await current.stopModelWork(in: threads, includingAllRuntimeWork: true)
            for lane in lanes { await lane.controller.waitForResumePreparation() }
            await scheduler?.waitForPreparation()
            await knowledge?.cancelAndJoin()
            let deletedIDs = threads.map { $0.runtimeDescriptor.identity }
            for lane in lanes { lane.controller.discardDeletedChatContinuations(Set(deletedIDs), erasingAll: true) }
            let erasure = try await store.eraseAllChats(includingManualMemoryFacts: includingManualMemoryFacts)
            for lane in lanes { lane.runtime.invalidateAllSessions() }
            for lane in lanes { await lane.runtime.engine.waitForSessionInvalidation() }
            for lane in lanes { lane.runtime.forgetAllChatRuns() }
            return await didErase(deletedIDs, erasure)
        })
    }
}
