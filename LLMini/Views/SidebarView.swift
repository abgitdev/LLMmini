import SwiftUI
import SwiftData
import AppKit

struct SidebarView: View {
    @Environment(ChatStore.self) private var chatStore
    @Environment(\.scheduledTasks) private var scheduledTasks

    let threads: [ChatThread]
    @Binding var selectedThreads: Set<ChatThread>
    @Binding var newChatStorageMode: ChatStorageMode
    var onOpenSettings: () -> Void
    var onToggleSidebar: () -> Void
    var onNewChat: () -> Void
    var onNewCouncil: () -> Void
    var onArchive: (Set<ChatThread>) -> Void
    var showsTitleBar = true
    var onOpenScheduledTasks: (() -> Void)? = nil
    var onOpenArchive: (() -> Void)? = nil
    /// Identifies chats with active model work for sidebar status indicators.
    var isWorking: (ChatThread) -> Bool = { _ in false }
    /// What the run of a chat is doing now; nil when no run is going on. It
    /// tells a chat that waits for the user from one whose model works.
    /// Without it `isWorking` decides.
    var runMark: ((ChatThread) -> RunMark?)? = nil
    /// Folders that start collapsed.
    var initiallyCollapsedProjectPaths = Set<String>()

    @State private var searchText = ""
    /// Folders the user has opened or closed since the sidebar appeared.
    @State private var toggledProjectPaths = Set<String>()
    @State private var persistenceError: String?
    @State private var showsModelLibrary = false
    @State private var showsQueuedConversations = false

    private var visibleThreads: [ChatThread] {
        let query = searchText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !query.isEmpty else { return threads }
        return threads.filter { thread in
            thread.displayTitle.localizedCaseInsensitiveContains(query)
                || thread.sortedMessages.contains {
                    $0.content.localizedCaseInsensitiveContains(query)
                }
        }
    }

    private var pinnedThreads: [ChatThread] {
        threads.filter(\.isPinned)
    }

    private var recentThreads: [ChatThread] {
        threads.filter { thread in
            guard !thread.isPinned else { return false }
            let projectPath = thread.projectPath?
                .trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            return projectPath.isEmpty
        }
    }

    private var projectSessions: [ProjectSessionGroup] {
        let projectThreads = threads.filter { !$0.isPinned }
        let grouped = Dictionary(grouping: projectThreads) { thread -> String? in
            guard let raw = thread.projectPath?.trimmingCharacters(in: .whitespacesAndNewlines),
                  !raw.isEmpty else { return nil }
            return raw
        }
        return grouped.compactMap { path, projectThreads in
            guard let path else { return nil }
            return ProjectSessionGroup(path: path, threads: projectThreads)
        }
        .sorted { $0.name.localizedCaseInsensitiveCompare($1.name) == .orderedAscending }
    }

    var body: some View {
        VStack(spacing: 0) {
            if showsTitleBar {
                SidebarTitleBar(onToggleSidebar: onToggleSidebar)
            }

            searchAndCreateRow
                .padding(.horizontal, LLMiniUI.Space.md)
                .padding(.top, 10)
                .padding(.bottom, 8)

            ScrollView {
                LazyVStack(alignment: .leading, spacing: 12) {
                if !searchText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                    VStack(alignment: .leading, spacing: 2) {
                        sidebarSectionHeader(String(localized: "Results"))
                        if visibleThreads.isEmpty {
                            Text("No matching chats")
                                .font(LLMiniType.caption)
                                .foregroundStyle(LLMiniUI.textTertiary)
                                .padding(8)
                        } else {
                            ForEach(visibleThreads) { thread in
                                threadRow(thread)
                            }
                        }
                    }
                } else {
                    if !pinnedThreads.isEmpty {
                        VStack(alignment: .leading, spacing: 2) {
                            sidebarSectionHeader(String(localized: "Pinned"))
                            ForEach(pinnedThreads) { thread in
                                threadRow(thread)
                            }
                        }
                    }

                    if threads.isEmpty {
                        Text("No conversations yet")
                            .font(LLMiniType.caption)
                            .foregroundStyle(LLMiniUI.textTertiary)
                            .padding(8)
                    }

                    if !projectSessions.isEmpty {
                        ForEach(projectSessions) { project in
                            VStack(alignment: .leading, spacing: 2) {
                                projectSectionHeader(project)
                                if !isCollapsed(project.path) {
                                    ForEach(project.sortedThreads) { thread in
                                        threadRow(thread)
                                    }
                                }
                            }
                        }
                    }

                    if !recentThreads.isEmpty {
                        VStack(alignment: .leading, spacing: 2) {
                            sidebarSectionHeader(String(localized: "Recent"))
                            ForEach(recentThreads) { thread in
                                threadRow(thread)
                            }
                        }
                    }
                }
                }
                .padding(.horizontal, LLMiniUI.Space.md)
                .padding(.top, 2)
                .padding(.bottom, 10)
            }
            .onDeleteCommand {
                onArchive(selectedThreads)
            }

            sidebarFooter
        }
        .workspaceSurface(LLMiniUI.surfaceSidebar, wallpaperOpacity: 0.30)
        .sheet(isPresented: $showsModelLibrary) {
            ModelLibrarySheet().closesForQuitRequest { showsModelLibrary = false }
        }
        .alert("Couldn’t Save Chat", isPresented: Binding(
            get: { persistenceError != nil },
            set: { if !$0 { persistenceError = nil } }
        )) {
            Button("OK", role: .cancel) { persistenceError = nil }
        } message: {
            Text(persistenceError ?? "")
        }
    }

}

struct SidebarTitleBar: View {
    let onToggleSidebar: () -> Void

    var body: some View {
        HStack(spacing: LLMiniUI.Space.md) {
            Spacer()
                .frame(width: 84)
            Spacer(minLength: 6)
            Button(action: onToggleSidebar) {
                Image(systemName: "sidebar.left")
                    .frame(width: 26, height: 24)
            }
            .buttonStyle(.plain)
            .foregroundStyle(LLMiniUI.textSecondary)
            .help("Toggle Sidebar")
            .accessibilityLabel("Hide sidebar")
            .accessibilityIdentifier("sidebar.hide")
        }
        .padding(.horizontal, 10)
        .frame(height: LLMiniUI.toolbarHeight)
        .workspaceSurface(LLMiniUI.surfaceSidebar)
    }

}

extension SidebarView {
    private func sidebarSectionHeader(_ title: String) -> some View {
        Text(title)
            .font(LLMiniType.captionStrong)
            .foregroundStyle(LLMiniUI.textTertiary)
            .padding(.horizontal, 8)
            .frame(height: 24)
    }

    private func isCollapsed(_ path: String) -> Bool {
        toggledProjectPaths.contains(path) != initiallyCollapsedProjectPaths.contains(path)
    }

    /// The live mark of a chat's run, read where a row draws it, so that a
    /// run's progress never re-renders the list.
    private func sidebarMark(_ thread: ChatThread) -> SidebarRunMark? {
        SidebarRunMark.resolve(runMark.map { $0(thread) } ?? (isWorking(thread) ? .working : nil))
    }

    private func projectSectionHeader(_ project: ProjectSessionGroup) -> some View {
        let collapsed = isCollapsed(project.path)
        return SidebarProjectHeader(name: project.name, path: project.path, isCollapsed: collapsed,
            // An open folder shows the mark on the chat's own row.
            mark: { collapsed ? SidebarRunMark.folder(project.threads.map(sidebarMark)) : nil },
            toggle: {
                if toggledProjectPaths.contains(project.path) {
                    toggledProjectPaths.remove(project.path)
                } else {
                    toggledProjectPaths.insert(project.path)
                }
            })
        .contextMenu {
            Button {
                onArchive(Set(project.threads))
            } label: {
                Label(project.threads.count == 1
                      ? String(localized: "Move Project Chat to Archive")
                      : String(localized: "Move All \(project.threads.count) Chats to Archive"),
                      systemImage: "archivebox")
            }
        }
    }

    private var searchAndCreateRow: some View {
        VStack(spacing: 12) {
            HStack(spacing: 0) {
                Button(action: onNewChat) {
                    Label(newChatStorageMode == .temporary
                          ? String(localized: "New temporary chat") : String(localized: "New conversation"),
                          systemImage: "square.and.pencil")
                        .labelStyle(SidebarRowLabelStyle())
                        .font(LLMiniType.control)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .frame(height: 32)
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .help("New \(newChatStorageMode.displayName) conversation")
                .accessibilityIdentifier("sidebar.newChat")
                .keyboardShortcut("n", modifiers: .command)

                Menu {
                    Picker("New conversation storage", selection: $newChatStorageMode) {
                        Text("Local — saved on this Mac").tag(ChatStorageMode.local)
                        Text("Temporary — removed on quit").tag(ChatStorageMode.temporary)
                    }
                    .pickerStyle(.inline)
                    .accessibilityIdentifier("sidebar.newConversationStorage")
                } label: {
                    Image(systemName: "chevron.down")
                        .font(.system(size: 10, weight: .medium))
                        .frame(width: 24, height: 32)
                }
                .menuStyle(.borderlessButton)
                .menuIndicator(.hidden)
                .fixedSize()
                .accessibilityLabel("New conversation options")
                .accessibilityIdentifier("sidebar.newConversationOptions")
            }
            .foregroundStyle(LLMiniUI.textPrimary)
            .padding(.horizontal, LLMiniUI.Space.md)

            HStack(spacing: LLMiniUI.Space.md) {
                Image(systemName: "magnifyingglass")
                    .font(LLMiniType.caption)
                    .frame(width: 16)
                    .foregroundStyle(LLMiniUI.textTertiary)
                TextField("Search conversations", text: $searchText)
                    .textFieldStyle(.plain)
                    .font(LLMiniType.body)
                    .accessibilityIdentifier("sidebar.search")
                if !searchText.isEmpty {
                    Button {
                        searchText = ""
                    } label: {
                        Image(systemName: "xmark.circle.fill")
                            .foregroundStyle(LLMiniUI.textTertiary)
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel("Clear chat search")
                }
            }
            .padding(.horizontal, 8)
            .frame(height: ConversationLayoutMetrics.controlSize)
            .background(RoundedRectangle(cornerRadius: LLMiniUI.Radius.md).fill(LLMiniUI.subtleFill))
        }
    }

    @ViewBuilder
    private func threadRow(_ thread: ChatThread) -> some View {
        Button {
            let modifiers = NSEvent.modifierFlags
            if modifiers.contains(.command) {
                if selectedThreads.contains(thread) {
                    selectedThreads.remove(thread)
                } else {
                    selectedThreads.insert(thread)
                }
            } else {
                selectedThreads = [thread]
            }
        } label: {
            ChatSidebarRow(thread: thread, mark: { sidebarMark(thread) })
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(.horizontal, 8)
                .padding(.vertical, 6)
                .contentShape(Rectangle())
                .conversationGeometrySurface("sidebar-chat")
        }
        .buttonStyle(.plain)
        .accessibilityValue(selectedThreads.contains(thread)
            ? String(localized: "Selected") : String(localized: "Not selected"))
        .accessibilityAddTraits(selectedThreads.contains(thread) ? [.isSelected] : [])
        .background(
                RoundedRectangle(cornerRadius: LLMiniUI.Radius.sm)
                    .fill(selectedThreads.contains(thread)
                        ? LLMiniUI.textPrimary.opacity(0.09)
                        : Color.clear)
            )
            .contextMenu {
                if selectedThreads.count == 1, !selectedThreads.contains(thread) {
                    Button {
                        selectedThreads.insert(thread)
                    } label: {
                        Label("Open alongside", systemImage: "rectangle.split.2x1")
                    }
                    Divider()
                }
                Button {
                    do {
                        try chatStore.setChatSetting(
                            thread, keyPath: \.isPinned, value: !thread.isPinned,
                            operation: "save chat pin"
                        )
                    } catch {
                        persistenceError = error.localizedDescription
                    }
                } label: {
                    Label(
                        thread.isPinned ? String(localized: "Unpin Chat") : String(localized: "Pin Chat"),
                        systemImage: thread.isPinned ? "pin.slash" : "pin"
                    )
                }

                Divider()

                Button {
                    onArchive([thread])
                } label: {
                    Label("Move to Archive", systemImage: "archivebox")
                }
            }
    }

    private var queuedThreads: [ChatThread] {
        threads.filter { !$0.sortedQueuedTurns.isEmpty }
    }

    private var sidebarFooter: some View {
        VStack(alignment: .leading, spacing: 2) {
            if !queuedThreads.isEmpty {
                Button {
                    showsQueuedConversations = true
                } label: {
                    HStack(spacing: LLMiniUI.Space.md) {
                        Image(systemName: "text.line.first.and.arrowtriangle.forward")
                            .frame(width: 16)
                        Text("Queued messages")
                        Spacer(minLength: 2)
                        Text("\(queuedThreads.reduce(0) { $0 + $1.sortedQueuedTurns.count })")
                            .monospacedDigit()
                    }
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .padding(.horizontal, 8)
                .frame(height: 32)
                .accessibilityIdentifier("sidebar.queuedMessages")
                .popover(isPresented: $showsQueuedConversations, arrowEdge: .trailing) {
                    VStack(alignment: .leading, spacing: 8) {
                        Text("Queued messages").font(LLMiniType.section)
                        ScrollView {
                            LazyVStack(spacing: 12) {
                                ForEach(queuedThreads) { thread in
                                    Button {
                                        selectedThreads = [thread]
                                        showsQueuedConversations = false
                                    } label: {
                                        HStack {
                                            Text(thread.displayTitle).lineLimit(1)
                                            Spacer()
                                            Text("\(thread.sortedQueuedTurns.count)").monospacedDigit()
                                        }
                                        .frame(maxWidth: .infinity)
                                    }
                                    .buttonStyle(.plain)
                                }
                            }
                        }
                        .frame(maxHeight: 280)
                    }
                    .padding(14)
                    .frame(width: 280)
                }
            }

            if let onOpenScheduledTasks, let scheduledTasks, !scheduledTasks.tasks.isEmpty {
                Button(action: onOpenScheduledTasks) {
                    HStack(spacing: LLMiniUI.Space.md) {
                        Image(systemName: "calendar.badge.clock")
                            .frame(width: 16)
                        Text("Scheduled tasks")
                        Spacer(minLength: 2)
                        // A due task that waits or runs in its chat still counts.
                        Text("\(scheduledTasks.openTaskCount)")
                            .monospacedDigit()
                    }
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .padding(.horizontal, 8)
                .frame(height: 32)
                .help("Scheduled tasks and their run history")
                .accessibilityIdentifier("sidebar.scheduledTasks")
            }

            if let onOpenArchive, !chatStore.archivedThreads.isEmpty {
                Button(action: onOpenArchive) {
                    HStack(spacing: LLMiniUI.Space.md) {
                        Image(systemName: "archivebox")
                            .frame(width: 16)
                        Text("Archive")
                        Spacer(minLength: 2)
                        Text("\(chatStore.archivedThreads.count)")
                            .monospacedDigit()
                    }
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .padding(.horizontal, 8)
                .frame(height: 32)
                .help("Archived chats: restore them or delete them permanently")
                .accessibilityIdentifier("sidebar.archive")
            }

            Button { showsModelLibrary = true } label: {
                Label("Model library", systemImage: "cpu")
                    .labelStyle(SidebarRowLabelStyle())
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .frame(height: 32)
                    .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .padding(.horizontal, 8)
            .accessibilityIdentifier("sidebar.modelLibrary")

            Button(action: onOpenSettings) {
                Label("Settings", systemImage: "slider.horizontal.3")
                    .labelStyle(SidebarRowLabelStyle())
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .frame(height: 32)
                    .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .padding(.horizontal, 8)
            .accessibilityIdentifier("sidebar.settings")
            .help("App settings · \(buildLabel)")
        }
        .font(LLMiniType.body)
        .foregroundStyle(LLMiniUI.textSecondary)
        .padding(.horizontal, 8)
        .padding(.top, 12)
        .padding(.bottom, 12)
        .workspaceSurface(LLMiniUI.surfaceSidebar)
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
}

enum ChatSidebarRowPolicy {
    @MainActor static func latestMode(thread: ChatThread, runtime: RuntimeCoordinator, routing: ChatModelRouting? = nil) -> ComposerWorkMode {
        guard let user = thread.sortedMessages.last(where: \.isUser) else {
            return ComposerWorkMode.presentation(thread: thread, runtime: runtime, routing: routing)
        }
        if let saved = user.turnModeStorage, let mode = ComposerWorkMode(rawValue: saved) { return mode }
        // Historical rows have no mode receipt. Infer only from this turn's
        // own durable evidence, never today's flags or another thread.
        let suffix = ConversationTurnPolicy.suffixStartingAt(user, in: thread)
        let identifiers = Set(suffix.compactMap(\.toolRunIdentifier))
        if let record = thread.runRecords.filter({ identifiers.contains($0.id.uuidString.lowercased()) })
            .sorted(by: { $0.createdAt < $1.createdAt }).last {
            if record.runtimeState?.councilConfiguration != nil { return .council }
            if record.runtimeState?.toolCapabilityManifestStorage?.computerApp != nil { return .computer }
            if record.kind == "agent" || record.kind == "agent-resume" { return .agent }
        }
        if suffix.contains(where: { $0.knowledgeCitationData != nil }) { return .documents }
        return .chat
    }

    static func kindLabel(councilEnabled: Bool, agentEnabled: Bool = false, computerEnabled: Bool = false) -> String {
        if councilEnabled { return String(localized: "Council") }
        if computerEnabled { return String(localized: "Computer") }
        if agentEnabled { return String(localized: "Agent") }
        return String(localized: "Chat")
    }

    static func subtitle(
        councilEnabled: Bool,
        hasMessages: Bool,
        timestamp: String,
        agentEnabled: Bool = false,
        computerEnabled: Bool = false
    ) -> String {
        let detail = hasMessages ? timestamp : String(localized: "Start a conversation")
        return "\(kindLabel(councilEnabled: councilEnabled, agentEnabled: agentEnabled, computerEnabled: computerEnabled)) · \(detail)"
    }

    static func symbol(
        councilEnabled: Bool,
        isTemporary: Bool,
        isPinned: Bool,
        hasProject: Bool
    ) -> String {
        // Conversation kind is the primary identity. Temporary remains a
        // separate trailing badge, so a Temporary Council never degrades to
        // an ambiguous timer-only row.
        if councilEnabled { return "person.3.sequence" }
        if isTemporary { return "timer" }
        if isPinned { return "diamond.fill" }
        if hasProject { return "arrow.triangle.branch" }
        return "doc.text"
    }
}

private struct ChatSidebarRow: View {
    @Environment(\.chatModelRouting) private var routing
    @Environment(RuntimeCoordinator.self) private var runtime
    let thread: ChatThread
    /// Read in this row's body: only the row follows the run's progress.
    var mark: () -> SidebarRunMark? = { nil }

    private var timestamp: String {
        if Calendar.current.isDateInToday(thread.createdAt) {
            return thread.createdAt.formatted(.dateTime.hour().minute().locale(interfaceLocale))
        }
        if Calendar.current.isDateInYesterday(thread.createdAt) {
            return String(localized: "Yesterday")
        }
        return thread.createdAt.formatted(Date.FormatStyle(date: .abbreviated, time: .omitted).locale(interfaceLocale))
    }

    private var interfaceLocale: Locale { Locale(identifier: AppLanguagePolicy.activeIdentifier) }

    /// One leading icon, a body-sized title and a single caption — the
    /// canvas puts the timestamp in that subtitle rather than trailing the
    /// title, so a row is two lines at most and never grows a third.
    var body: some View {
        HStack(spacing: LLMiniUI.Space.md) {
            Image(systemName: rowSymbol)
                .font(LLMiniType.captionStrong)
                .symbolRenderingMode(.monochrome)
                .foregroundStyle(rowSymbolColor)
                .frame(width: 16, height: 16)

            VStack(alignment: .leading, spacing: 1) {
                Text(thread.displayTitle)
                    .font(LLMiniType.control)
                    .foregroundStyle(LLMiniUI.textPrimary)
                    .lineLimit(1)
                    .truncationMode(.tail)
                Text(subtitle)
                    .font(LLMiniType.caption)
                    .foregroundStyle(LLMiniUI.textTertiary)
                    .lineLimit(1)
                    .truncationMode(.tail)
            }
            .frame(maxWidth: .infinity, alignment: .leading)

            if thread.isTemporary {
                Text(temporaryBadgeLabel)
                    .font(LLMiniType.badge)
                    .monospacedDigit()
                    .foregroundStyle(LLMiniUI.textSecondary)
                    .padding(.horizontal, 5)
                    .padding(.vertical, 1)
                    .background(
                        RoundedRectangle(cornerRadius: LLMiniUI.Radius.xs, style: .continuous)
                            .fill(LLMiniUI.subtleFill)
                    )
                    .fixedSize()
                    .help("Temporary chat — removed when LLMmini quits")
            }
            if let shown = mark() {
                SidebarRunMarkView(mark: shown)
            }
        }
        .accessibilityElement(children: .combine)
    }

    private var latestMode: ComposerWorkMode { ChatSidebarRowPolicy.latestMode(thread: thread, runtime: runtime, routing: routing) }
    private var rowSymbol: String { latestMode.symbol }

    private var rowSymbolColor: Color {
        if thread.isTemporary { return LLMiniUI.textSecondary }
        return LLMiniUI.textTertiary
    }

    /// Recent chats read their date; a chat that has never been written to
    /// still needs one line, so the placeholder stands in for it.
    private var subtitle: String {
        let detail = thread.sortedMessages.isEmpty ? String(localized: "Start a conversation") : timestamp
        return latestMode.title + " · " + detail
    }

    /// The canvas shows remaining minutes, but a Temporary chat here lives
    /// until quit rather than on a clock — state the real contract instead of
    /// counting down to a deadline that does not exist.
    private var temporaryBadgeLabel: String { String(localized: "Temp") }
}

/// What the sidebar shows beside a chat, and beside a collapsed folder that
/// holds it, for a run that is going on now.
///
/// The icon's blue is used only where a model works now, so a paused, stopped,
/// finished or failed run has no mark here: the conversation says it.
enum SidebarRunMark: Equatable, Sendable {
    /// The model works, or the run waits for a tool: a filled dot that pulses.
    case running
    /// The run waits for an approval or an answer: a ring, as in the run line.
    case waitingForUser

    static func resolve(_ mark: RunMark?) -> SidebarRunMark? {
        switch mark {
        // A run that is pausing, stopping or waiting for memory is still going on.
        case .working, .waitingForTool, .waiting: .running
        case .waitingForUser: .waitingForUser
        case .paused, .done, .stopped, .failed, nil: nil
        }
    }

    /// One mark for a collapsed folder. A chat that waits for the user comes
    /// first: it is the one that will not go on by itself.
    static func folder(_ marks: [SidebarRunMark?]) -> SidebarRunMark? {
        if marks.contains(.waitingForUser) { return .waitingForUser }
        return marks.contains(.running) ? .running : nil
    }

    var glyph: RunMarkGlyphView.Glyph { self == .running ? .dot : .ring }

    var label: String {
        (self == .running ? RunMark.working : RunMark.waitingForUser).accessibilityLabel
    }
}

/// One small mark in the icon's blue: the sidebar's only colour. Core
/// Animation pulses the dot on the render server, so the list is not re-laid
/// out; it is still unless the eye's animation is Lively and Reduce Motion is off.
private struct SidebarRunMarkView: View {
    let mark: SidebarRunMark

    var body: some View {
        RunMarkGlyph(glyph: mark.glyph, tone: .live, pulses: mark == .running, role: .sidebar)
            .frame(width: RunMarkGlyphView.side, height: RunMarkGlyphView.side)
            .help(mark.label)
            .accessibilityLabel(mark.label)
            .accessibilityIdentifier(mark == .running ? "sidebar.working" : "sidebar.waitingForUser")
    }
}

/// A project folder's row. Collapsed, it carries the mark of the chat inside
/// it whose run is going on, so the working chat is found with every folder closed.
private struct SidebarProjectHeader: View {
    let name: String
    let path: String
    let isCollapsed: Bool
    /// Read in this row's body: only the row follows the run's progress.
    let mark: () -> SidebarRunMark?
    let toggle: () -> Void

    var body: some View {
        let shown = mark()
        let state = isCollapsed ? String(localized: "Collapsed") : String(localized: "Expanded")
        Button(action: toggle) {
            HStack(spacing: 8) {
                Image(systemName: "folder")
                    .frame(width: 16)
                Text(name)
                    .lineLimit(1)
                    .truncationMode(.tail)
                Spacer(minLength: 4)
                if let shown {
                    SidebarRunMarkView(mark: shown)
                }
                Image(systemName: isCollapsed ? "chevron.right" : "chevron.down")
                    .font(.system(size: 9, weight: .medium))
                    .foregroundStyle(LLMiniUI.textTertiary)
            }
            .font(LLMiniType.control)
            .foregroundStyle(LLMiniUI.textSecondary)
            .padding(.horizontal, 8)
            .frame(height: 30)
            .contentShape(Rectangle())
            .conversationGeometrySurface("sidebar-project")
        }
        .buttonStyle(.plain)
        .help(path)
        .accessibilityLabel("Project \(name)")
        .accessibilityValue(shown.map { state + ", " + $0.label } ?? state)
        .accessibilityIdentifier("sidebar.project")
    }
}

private struct ProjectSessionGroup: Identifiable {
    let path: String
    let threads: [ChatThread]

    var id: String { path }
    var name: String {
        URL(fileURLWithPath: (path as NSString).expandingTildeInPath).lastPathComponent
    }
    var sortedThreads: [ChatThread] {
        threads.sorted { $0.createdAt > $1.createdAt }
    }
}

private struct SidebarRowLabelStyle: LabelStyle {
    func makeBody(configuration: Configuration) -> some View {
        HStack(spacing: LLMiniUI.Space.md) {
            configuration.icon.frame(width: 16)
            configuration.title
        }
    }
}
