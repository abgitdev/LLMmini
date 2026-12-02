import SwiftUI
import UniformTypeIdentifiers

/// Every scheduled task: when it runs, what state it is in, and what can be
/// done with it. One row per task; a row opens the task for editing.
struct ScheduledTasksView: View {
    private enum Editor: Identifiable {
        case new(ChatThread)
        case edit(ScheduledTask)
        case duplicate(ScheduledTask)

        var id: String {
            switch self {
            case .new(let thread): "new-" + thread.id.uuidString
            case .edit(let task): "edit-" + task.id.uuidString
            case .duplicate(let task): "copy-" + task.id.uuidString
            }
        }
    }

    let coordinator: ScheduledTaskCoordinator
    /// The saved chat a new task would belong to: the one open behind the list.
    var newTaskThread: ChatThread? = nil
    /// A fixed moment for a rendered specimen; the list otherwise follows the clock.
    var now: Date? = nil
    var onOpenThread: (ChatThread) -> Void = { _ in }

    @Environment(\.dismiss) private var dismiss
    @Environment(\.scheduledTaskLanguage) private var language
    @AppStorage(ScheduledTaskCoordinator.keepAwakeDefaultsKey) private var keepMacAwake = true
    @State private var actionError: String?
    @State private var pendingDeletion: ScheduledTask?
    @State private var editor: Editor?

    /// Row height on the canvas: 14 + (21 + 3 + 19.5 + 3 + 18.75) + 14.
    nonisolated static let rowHeight: CGFloat = 93.25
    nonisolated static let width: CGFloat = 840
    private static let visibleRows = 6

    private var copy: ScheduledTaskCopy { .init(language: language, calendar: coordinator.calendar) }

    var body: some View {
        Group {
            if let now {
                content(now: now)
            } else {
                TimelineView(.periodic(from: .now, by: 30)) { context in
                    content(now: context.date)
                }
            }
        }
        .llminiSheetSize(minWidth: Self.width, idealWidth: Self.width, maxWidth: Self.width)
        .background(LLMiniUI.raised)
        .onExitCommand { dismiss() }
        .onChange(of: keepMacAwake) { _, _ in coordinator.refreshPower() }
        .sheet(item: $editor) { editor in
            switch editor {
            case .new(let thread):
                ScheduleTaskSheet(thread: thread, coordinator: coordinator)
            case .edit(let task):
                if let thread = task.thread {
                    ScheduleTaskSheet(thread: thread, coordinator: coordinator, editing: task)
                }
            case .duplicate(let task):
                if let thread = task.thread {
                    ScheduleTaskSheet(thread: thread, coordinator: coordinator, duplicating: task)
                }
            }
        }
        .confirmationDialog(
            copy("Delete this scheduled task?"),
            isPresented: Binding(
                get: { pendingDeletion != nil },
                set: { if !$0 { pendingDeletion = nil } }
            ),
            presenting: pendingDeletion
        ) { task in
            Button(copy("Delete “\(task.title)”"), role: .destructive) {
                do {
                    try coordinator.delete(task)
                    actionError = nil
                } catch {
                    actionError = error.localizedDescription
                }
                pendingDeletion = nil
            }
        } message: { _ in
            Text(copy("Its run history is deleted too. A run that already started continues in its chat."))
        }
    }

    private func content(now: Date) -> some View {
        // A task whose occurrence waits or runs now leads the list; the rest
        // keep the scheduler's order: soonest first, then paused and ended.
        let all = coordinator.tasks
        let tasks = all.filter { $0.inProgressRun != nil } + all.filter { $0.inProgressRun == nil }
        let copy = self.copy
        return VStack(spacing: 0) {
            LLMiniDialogHeader(
                title: copy("Scheduled tasks"),
                scope: tasks.isEmpty ? nil : countLine(tasks, copy: copy),
                trailingInset: 16
            ) {
                Button {
                    if let newTaskThread { editor = .new(newTaskThread) }
                } label: {
                    HStack(spacing: 6) {
                        LLMiniDialogIcon(.plus, size: 12)
                        Text(copy("New task"))
                    }
                }
                .buttonStyle(LLMiniDialogButtonStyle.inline)
                .disabled(!canAddTask)
                .help(canAddTask
                    ? copy("Schedule a task") + " " + copy("in “\(newTaskThread?.displayTitle ?? "")”")
                    : copy("Open a saved chat to add a task to it."))
                .accessibilityIdentifier("scheduledTasks.newTask")
            }
            LLMiniDialogDivider()
            if let message = actionError ?? coordinator.lastError {
                errorLine(message, copy: copy)
                LLMiniDialogDivider()
            }
            if tasks.isEmpty {
                emptyState(copy: copy)
            } else {
                ScrollView {
                    VStack(spacing: 0) {
                        ForEach(Array(tasks.enumerated()), id: \.element.id) { index, task in
                            if index > 0 { LLMiniDialogDivider() }
                            ScheduledTaskRow(
                                task: task,
                                coordinator: coordinator,
                                now: now,
                                copy: copy,
                                onOpenThread: onOpenThread,
                                onEdit: { editor = .edit(task) },
                                onDuplicate: { editor = .duplicate(task) },
                                onDelete: { pendingDeletion = task },
                                onError: { actionError = $0 }
                            )
                        }
                    }
                }
                .scrollBounceBehavior(.basedOnSize)
                .frame(minHeight: Self.rowHeight, idealHeight: listHeight(tasks.count),
                       maxHeight: listHeight(tasks.count))
            }
            LLMiniDialogDivider()
            footer(copy: copy)
        }
    }

    private var canAddTask: Bool {
        guard let thread = newTaskThread else { return false }
        return !thread.isDeleted && !thread.isTemporary && !thread.isArchived
    }

    private func listHeight(_ count: Int) -> CGFloat {
        let shown = CGFloat(min(count, Self.visibleRows))
        // Half a row more says the list goes on.
        let more: CGFloat = count > Self.visibleRows ? Self.rowHeight / 2 : 0
        return shown * Self.rowHeight + max(0, shown - 1) + more
    }

    private func countLine(_ tasks: [ScheduledTask], copy: ScheduledTaskCopy) -> String {
        let open = tasks.compactMap(\.inProgressRun)
        return ScheduledTaskRowPolicy.count(
            tasks: tasks.count,
            running: open.filter { $0.status != .queued }.count,
            waiting: open.filter { $0.status == .queued }.count,
            copy: copy
        )
    }

    private func errorLine(_ message: String, copy: ScheduledTaskCopy) -> some View {
        HStack(alignment: .firstTextBaseline, spacing: 12) {
            Text(message)
                .font(LLMiniDialogType.hint)
                .foregroundStyle(LLMiniUI.danger)
                .fixedSize(horizontal: false, vertical: true)
                .textSelection(.enabled)
                .frame(maxWidth: .infinity, alignment: .leading)
            Button(copy("Dismiss")) {
                actionError = nil
                coordinator.dismissError()
            }
            .buttonStyle(LLMiniDialogButtonStyle.row)
        }
        .padding(.leading, LLMiniDialog.inset)
        .padding(.trailing, 16)
        .padding(.vertical, 10)
        .accessibilityIdentifier("scheduledTasks.error")
    }

    private func emptyState(copy: ScheduledTaskCopy) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(copy("No scheduled tasks"))
                .font(LLMiniDialogType.heading)
                .foregroundStyle(LLMiniUI.ink)
            Text(copy("Ask the agent in a project chat, for example “At 17:00 write a code report to reports/today.md”, or choose Schedule… in the composer's + menu."))
                .font(LLMiniType.body)
                .foregroundStyle(LLMiniUI.inkQuiet)
                .llminiDialogLeading(size: 13)
                .fixedSize(horizontal: false, vertical: true)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(.leading, LLMiniDialog.inset)
        .padding(.trailing, 16)
        .padding(.vertical, 22)
    }

    private func footer(copy: ScheduledTaskCopy) -> some View {
        HStack(alignment: .center, spacing: 12) {
            Toggle(isOn: $keepMacAwake) {
                VStack(alignment: .leading, spacing: 0) {
                    Text(copy("Keep this Mac awake when a task is due within 24 hours"))
                        .font(LLMiniDialogType.field)
                        .foregroundStyle(LLMiniUI.ink)
                        .frame(minHeight: 20.25)
                    Text(copy("Tasks start only while LLMmini is open."))
                        .font(LLMiniDialogType.hint)
                        .foregroundStyle(LLMiniUI.inkQuiet)
                        .frame(minHeight: 18.75)
                }
                .fixedSize(horizontal: false, vertical: true)
            }
            .toggleStyle(LLMiniDialogSwitchStyle())
            .accessibilityIdentifier("scheduledTasks.keepAwake")
            Spacer(minLength: 12)
            Button(copy("Done")) { dismiss() }
                .buttonStyle(LLMiniDialogButtonStyle.confirm)
                .keyboardShortcut(.defaultAction)
                .accessibilityIdentifier("scheduledTasks.done")
        }
        .padding(.leading, LLMiniDialog.inset)
        .padding(.trailing, 16)
        .padding(.vertical, 14)
    }
}

/// One task: time and repeat, title and state, what it does, the facts of
/// how it runs, and its actions.
private struct ScheduledTaskRow: View {
    let task: ScheduledTask
    let coordinator: ScheduledTaskCoordinator
    let now: Date
    let copy: ScheduledTaskCopy
    let onOpenThread: (ChatThread) -> Void
    let onEdit: () -> Void
    let onDuplicate: () -> Void
    let onDelete: () -> Void
    let onError: (String?) -> Void

    @State private var showsHistory = false
    @State private var menu = LLMiniMenuPresenter()
    @State private var appAccessTask: Task<Void, Never>?
    @State private var appAccessRequestID: UUID?
    @State private var runNowTask: Task<Void, Never>?
    @State private var runNowRequestID: UUID?

    var body: some View {
        let runs = task.sortedRuns
        let open = task.inProgressRun ?? runs.first { $0.status == .paused }
        let mode = (try? task.executionMode()) ?? .chat
        let grant = try? ScheduledComputerGrant.decode(task.computerGrantData)
        let rowFacts = ScheduledTaskRowFacts(
            state: task.state,
            nextRunAt: task.nextRunAt,
            needsAppAccess: mode == .computer && grant == nil,
            open: open.map(facts),
            latest: runs.first.map(facts)
        )
        let status = ScheduledTaskRowPolicy.status(rowFacts)
        let lastOutcome = ScheduledTaskRowPolicy.lastOutcome(rowFacts)
        let action = ScheduledTaskRowPolicy.action(status, state: task.state)
        let date = ScheduledTaskEditPolicy.shownRunDate(of: task)
        let isDimmed = status == .paused

        HStack(alignment: .top, spacing: 18) {
            VStack(alignment: .leading, spacing: 0) {
                Text(copy.time(date))
                    .font(LLMiniDialogType.time)
                    .foregroundStyle(isDimmed ? LLMiniUI.inkQuiet : LLMiniUI.ink)
                    .lineLimit(1)
                    .minimumScaleFactor(0.8)
                    .frame(height: 24)
                Text(ScheduledTaskRowPolicy.dayLine(recurrence: task.recurrence, date: date, now: now, copy: copy))
                    .font(LLMiniDialogType.hint)
                    .foregroundStyle(LLMiniUI.inkQuiet)
                    .lineLimit(1)
                    .minimumScaleFactor(0.8)
                    .frame(height: 18.75)
            }
            .frame(width: 84, alignment: .leading)

            VStack(alignment: .leading, spacing: 3) {
                TitleAndState {
                    Text(task.title)
                        .font(LLMiniDialogType.heading)
                        .foregroundStyle(isDimmed ? LLMiniUI.inkMuted : LLMiniUI.ink)
                        .lineLimit(1)
                        .truncationMode(.tail)
                        .accessibilityAddTraits(.isHeader)
                    statusLabel(status, lastOutcome: lastOutcome, detail: (open ?? runs.first)?.detail)
                }
                .frame(height: 21)
                Text(Self.oneLine(task.instructions))
                    .font(LLMiniType.body)
                    .foregroundStyle(LLMiniUI.inkQuiet)
                    .lineLimit(1)
                    .truncationMode(.tail)
                    .frame(height: 19.5)
                Text(ScheduledTaskRowPolicy.facts(of: task, coordinator: coordinator, copy: copy))
                    .font(LLMiniDialogType.hint)
                    .foregroundStyle(LLMiniUI.inkQuiet)
                    .lineLimit(1)
                    .truncationMode(.tail)
                    .frame(height: 18.75)
            }
            .frame(maxWidth: .infinity, alignment: .leading)

            HStack(spacing: 6) {
                mainButton(action, open: open, latest: runs.first)
                Button(action: onEdit) {
                    HStack(spacing: 6) {
                        LLMiniDialogIcon(.pencil, size: 12)
                        Text(copy("Edit"))
                    }
                }
                .buttonStyle(LLMiniDialogButtonStyle.row)
                .accessibilityIdentifier("scheduledTasks.edit")
                Button {
                    menu.present(menuItems(action: action, mode: mode, grant: grant, runs: runs.count))
                } label: {
                    LLMiniDialogIcon(.more, size: 14)
                }
                .buttonStyle(LLMiniDialogIconButtonStyle(size: 28, radius: 7))
                .llminiMenuAnchor(menu)
                .accessibilityLabel(copy("More actions for \(task.title)"))
                .accessibilityIdentifier("scheduledTasks.more")
                .popover(isPresented: $showsHistory, arrowEdge: .bottom) { history(runs) }
            }
            // 200 pt on the canvas; a language with longer words takes more.
            .fixedSize(horizontal: true, vertical: false)
            .frame(minWidth: 200, alignment: .trailing)
        }
        .padding(.leading, LLMiniDialog.inset)
        .padding(.trailing, 16)
        .padding(.vertical, 14)
        .frame(height: ScheduledTasksView.rowHeight)
        .contentShape(Rectangle())
        .onTapGesture(perform: onEdit)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("scheduledTasks.task")
        .accessibilityAction(named: Text(copy("Edit")), onEdit)
        .onDisappear { cancelAppAccess(); cancelRunNow() }
    }

    private static func oneLine(_ text: String) -> String {
        text.split(whereSeparator: \.isWhitespace).joined(separator: " ")
    }

    private func facts(_ run: ScheduledTaskRun) -> ScheduledTaskRowFacts.Run {
        .init(
            status: run.status,
            startedAt: coordinator.runRecord(for: run)?.createdAt,
            plan: ScheduledTaskPlanPosition(coordinator.planTasks(for: run)),
            hold: coordinator.hold(for: run),
            reachedChat: run.agentRunID != nil,
            chatExists: coordinator.thread(id: run.targetThreadID) != nil,
            neededLoadConfirmation: coordinator.neededLoadConfirmation(run),
            note: run.detail.map(ScheduledApprovalPark.displayed),
            parkedForApproval: ScheduledApprovalPark.isNoted(in: run.detail)
        )
    }

    @ViewBuilder
    private func statusLabel(_ status: ScheduledTaskRowStatus, lastOutcome: ScheduledTaskRowStatus?,
                             detail: String?) -> some View {
        let mark = ScheduledTaskRowPolicy.mark(status)
        // What became of the last run follows the state of a task that is
        // planned again: quieter, and red only when that run failed.
        let last = lastOutcome.map { ScheduledTaskRowPolicy.lastOutcomeText($0, now: now, copy: copy) }
        let lastFailed = lastOutcome.map { ScheduledTaskRowPolicy.mark($0) == .failed } ?? false
        let isRunning: Bool = { if case .running = status { true } else { false } }()
        HStack(alignment: .center, spacing: mark == .paused ? 6 : 7) {
            switch mark {
            case .working:
                Circle().fill(LLMiniUI.live).frame(width: 7, height: 7)
            case .waitingForUser:
                Circle().strokeBorder(LLMiniUI.live, lineWidth: 1.5).frame(width: 7, height: 7)
            case .failed:
                Circle().fill(LLMiniUI.danger).frame(width: 7, height: 7)
            case .paused:
                LLMiniDialogIcon(.pause, size: 10).foregroundStyle(LLMiniUI.inkMuted)
            case .plain:
                EmptyView()
            }
            (Text(ScheduledTaskRowPolicy.text(status, now: now, copy: copy))
                .foregroundStyle(mark == .failed ? LLMiniUI.danger : (isRunning ? LLMiniUI.ink : LLMiniUI.inkMuted))
             + Text(verbatim: last == nil ? "" : " · ").foregroundStyle(LLMiniUI.inkQuiet)
             + Text(verbatim: last ?? "")
                .foregroundStyle(lastFailed ? LLMiniUI.danger : LLMiniUI.inkQuiet))
                .font(LLMiniType.body)
                .monospacedDigit()
                .lineLimit(1)
                .truncationMode(.tail)
        }
        .accessibilityElement(children: .combine)
        .help(([ScheduledTaskRowPolicy.text(status, now: now, copy: copy)] + (last.map { [$0] } ?? [])
            + (detail.map { [ScheduledApprovalPark.displayed($0)] } ?? [])).joined(separator: "\n"))
        .accessibilityIdentifier("scheduledTasks.state")
    }

    @ViewBuilder
    private func mainButton(_ action: ScheduledTaskRowAction, open: ScheduledTaskRun?,
                            latest: ScheduledTaskRun?) -> some View {
        switch action {
        case .openChat:
            Button(copy("Open chat")) { openChat(of: open ?? latest) }
                .buttonStyle(LLMiniDialogButtonStyle.row)
                .disabled(chat(of: open ?? latest) == nil)
                .accessibilityIdentifier("scheduledTasks.primaryAction")
        case .runNow:
            Button(copy("Run now"), action: runNow)
                .buttonStyle(LLMiniDialogButtonStyle.row)
                .disabled(task.inProgressRun != nil)
                .help(copy("Send the instructions now without changing the schedule"))
                .accessibilityIdentifier("scheduledTasks.primaryAction")
        case .resume:
            Button(copy("Resume")) { perform { try coordinator.setPaused(false, task: task) } }
                .buttonStyle(LLMiniDialogButtonStyle.row)
                .accessibilityIdentifier("scheduledTasks.primaryAction")
        }
    }

    private func chat(of run: ScheduledTaskRun?) -> ChatThread? {
        coordinator.thread(id: run?.targetThreadID) ?? task.thread
    }

    private func openChat(of run: ScheduledTaskRun?) {
        if let chat = chat(of: run) { onOpenThread(chat) }
    }

    private func menuItems(action: ScheduledTaskRowAction, mode: ScheduledTaskMode,
                           grant: ScheduledComputerGrant?, runs: Int) -> [LLMiniMenuItem] {
        var items: [LLMiniMenuItem] = []
        if action != .runNow {
            items.append(.init(title: copy("Run now"), isEnabled: task.inProgressRun == nil,
                               identifier: "scheduledTasks.runNow", action: runNow))
        }
        if task.state == .active {
            items.append(.init(title: copy("Pause"), identifier: "scheduledTasks.pause") {
                perform { try coordinator.setPaused(true, task: task) }
            })
        } else if task.state == .paused {
            items.append(.init(title: copy("Resume"), identifier: "scheduledTasks.resume") {
                perform { try coordinator.setPaused(false, task: task) }
            })
        }
        items.append(.init(title: copy("Duplicate"), identifier: "scheduledTasks.duplicate", action: onDuplicate))
        if action != .openChat, task.thread != nil {
            items.append(.init(title: copy("Open chat"), identifier: "scheduledTasks.openChat") { openChat(of: nil) })
        }
        if runs > 0 {
            items.append(.init(title: copy("History (\(runs))"), identifier: "scheduledTasks.history") {
                showsHistory = true
            })
        }
        if mode == .computer {
            if let grant {
                let app = ComputerAppChoice(bundleIdentifier: grant.bundleIdentifier,
                                            applicationName: grant.applicationName)
                items.append(.init(title: copy("Allow \(grant.applicationName) for this task"),
                                   identifier: "scheduledTasks.allowAgain") {
                    perform { allowAppAccess(app, mode: try grant.access.observationMode) }
                })
                items.append(.init(title: copy("Revoke app access"), identifier: "scheduledTasks.revokeApp") {
                    cancelAppAccess()
                    perform { try coordinator.revokeAppAccess(task) }
                })
            } else if let owner = task.thread,
                      let app = coordinator.availableComputerApps(in: owner)
                          .first(where: { $0.bundleIdentifier == task.requiredComputerBundleIdentifier }) {
                items.append(.init(title: copy("Allow \(app.applicationName) for this task"),
                                   identifier: "scheduledTasks.allowApp") {
                    allowAppAccess(app, mode: .accessibleText)
                })
            }
        }
        items.append(.separator)
        items.append(.init(title: copy("Delete"), identifier: "scheduledTasks.delete", action: onDelete))
        return items
    }

    /// Every occurrence the task keeps, newest first, with what became of it.
    private func history(_ runs: [ScheduledTaskRun]) -> some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 10) {
                ForEach(runs) { run in
                    HStack(alignment: .firstTextBaseline, spacing: 12) {
                        VStack(alignment: .leading, spacing: 2) {
                            Text(verbatim: copy.day(run.scheduledFor, now: now) + ", " + copy.time(run.scheduledFor)
                                + " · " + copy.title(run.status))
                                .font(LLMiniType.body)
                                .foregroundStyle(run.status == .failed ? LLMiniUI.danger : LLMiniUI.ink)
                            if let detail = run.detail, !detail.isEmpty {
                                // What the run was refused is stored as a token and
                                // written out here, in the language shown now.
                                Text(ScheduledApprovalPark.displayed(detail))
                                    .font(LLMiniDialogType.hint)
                                    .foregroundStyle(LLMiniUI.inkQuiet)
                                    .fixedSize(horizontal: false, vertical: true)
                                    .textSelection(.enabled)
                            }
                        }
                        .frame(maxWidth: .infinity, alignment: .leading)
                        if let chat = coordinator.thread(id: run.targetThreadID) {
                            Button(copy("Open chat")) {
                                showsHistory = false
                                onOpenThread(chat)
                            }
                            .buttonStyle(LLMiniDialogButtonStyle.row)
                        }
                    }
                }
            }
            .padding(16)
        }
        .scrollBounceBehavior(.basedOnSize)
        .frame(width: 440)
        .frame(maxHeight: 360)
        .background(LLMiniUI.raised)
        .accessibilityIdentifier("scheduledTasks.historyList")
    }

    private func perform(_ action: () throws -> Void) {
        do {
            try action()
            onError(nil)
        } catch {
            onError(error.localizedDescription)
        }
    }

    private func runNow() {
        cancelRunNow()
        let request = UUID()
        runNowRequestID = request
        runNowTask = Task { @MainActor in
            defer {
                if runNowRequestID == request { runNowTask = nil; runNowRequestID = nil }
            }
            do {
                try await coordinator.runNow(task)
                guard !Task.isCancelled, runNowRequestID == request else { return }
                onError(nil)
            } catch is CancellationError {
            } catch {
                guard !Task.isCancelled, runNowRequestID == request else { return }
                onError(error.localizedDescription)
            }
        }
    }

    private func cancelRunNow() {
        runNowTask?.cancel()
        runNowTask = nil
        runNowRequestID = nil
    }

    private func allowAppAccess(_ app: ComputerAppChoice, mode: ComputerAppObservationMode) {
        cancelAppAccess()
        let requestID = UUID()
        appAccessRequestID = requestID
        onError(nil)
        appAccessTask = Task { @MainActor in
            defer {
                if appAccessRequestID == requestID {
                    appAccessTask = nil
                    appAccessRequestID = nil
                }
            }
            do {
                try Task.checkCancellation()
                try await coordinator.allowAppAccess(app, mode: mode, task: task)
                try Task.checkCancellation()
                guard appAccessRequestID == requestID else { return }
                onError(nil)
            } catch is CancellationError {
            } catch {
                guard !Task.isCancelled, appAccessRequestID == requestID else { return }
                onError(error.localizedDescription)
            }
        }
    }

    private func cancelAppAccess() {
        appAccessTask?.cancel()
        appAccessTask = nil
        appAccessRequestID = nil
    }
}

/// A task's title and, right after it, its state. The state is read whole
/// while a short title still has room; a long title gives way first, and
/// then the state does.
private struct TitleAndState: Layout {
    private static let spacing: CGFloat = 10
    /// What a title keeps when the state is long.
    private static let titleRoom: CGFloat = 96

    private func widths(_ available: CGFloat, _ subviews: Subviews) -> (title: CGFloat, state: CGFloat) {
        let title = subviews[0].sizeThatFits(.unspecified).width
        let state = subviews[1].sizeThatFits(.unspecified).width
        guard title + Self.spacing + state > available else { return (title, state) }
        let stateWidth = min(state, max(0, available - Self.spacing - min(title, Self.titleRoom)))
        return (max(0, available - Self.spacing - stateWidth), stateWidth)
    }

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        guard subviews.count == 2 else { return .zero }
        let ideal = subviews.map { $0.sizeThatFits(.unspecified) }
        let height = proposal.height ?? (ideal.map(\.height).max() ?? 0)
        guard let available = proposal.width else {
            return CGSize(width: ideal[0].width + Self.spacing + ideal[1].width, height: height)
        }
        let fitted = widths(available, subviews)
        return CGSize(width: min(available, fitted.title + Self.spacing + fitted.state), height: height)
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        guard subviews.count == 2 else { return }
        let fitted = widths(bounds.width, subviews)
        subviews[0].place(at: CGPoint(x: bounds.minX, y: bounds.midY), anchor: .leading,
                          proposal: .init(width: fitted.title, height: bounds.height))
        subviews[1].place(at: CGPoint(x: bounds.minX + fitted.title + Self.spacing, y: bounds.midY), anchor: .leading,
                          proposal: .init(width: fitted.state, height: bounds.height))
    }
}

/// What a request a schedule placed in a chat's queue says there: why it has
/// not started.
struct ScheduledQueueTurnNote: View {
    let turn: QueuedTurn
    let scheduledFor: Date

    @Environment(\.scheduledTasks) private var scheduledTasks
    @Environment(\.scheduledTaskLanguage) private var language

    var body: some View {
        if let scheduledTasks, let run = scheduledTasks.occurrence(forQueued: turn) {
            let copy = ScheduledTaskCopy(language: language, calendar: scheduledTasks.calendar)
            let note = run.detail.map(ScheduledApprovalPark.displayed)
            let status = ScheduledTaskRowPolicy.status(.init(
                state: .active, open: .init(status: run.status, hold: scheduledTasks.hold(for: run), note: note)))
            Text(copy("Scheduled task · \(ScheduledTaskRowPolicy.text(status, now: Date(), copy: copy))"))
                .help(note ?? "")
                .accessibilityIdentifier("queued-message.scheduled-state")
        } else {
            Text("Scheduled \(scheduledFor.formatted(date: .abbreviated, time: .shortened))")
        }
    }
}

/// Taking a scheduled request out of a chat's queue cancels that run of the
/// task, so the user is told before it happens.
struct ScheduledQueueRemoval: Identifiable {
    let id = UUID()
    let title: String
    let perform: () -> Void

    @MainActor
    static func request(for turn: QueuedTurn, coordinator: ScheduledTaskCoordinator?,
                        perform: @escaping () -> Void) -> ScheduledQueueRemoval? {
        guard let task = coordinator?.occurrence(forQueued: turn)?.task else { return nil }
        return .init(title: task.title, perform: perform)
    }
}

extension View {
    /// Asks before a scheduled request leaves a chat's queue.
    func scheduledQueueRemovalConfirmation(_ removal: Binding<ScheduledQueueRemoval?>) -> some View {
        confirmationDialog(
            Text("Cancel this scheduled run?"),
            isPresented: Binding(
                get: { removal.wrappedValue != nil },
                set: { if !$0 { removal.wrappedValue = nil } }
            ),
            presenting: removal.wrappedValue
        ) { request in
            Button("Cancel the run", role: .destructive) {
                request.perform()
                removal.wrappedValue = nil
            }
            .accessibilityIdentifier("queued-message.cancel-scheduled-run")
            Button("Keep it in the queue", role: .cancel) { removal.wrappedValue = nil }
        } message: { request in
            Text("“\(request.title)” will not run this time. The task stays in Scheduled tasks, where it shows as cancelled.")
        }
    }
}

// MARK: - The dialog

/// One screen for a new task and for an existing one: what to do on the left;
/// when, where and with which model on the right; and under both, one sentence
/// of what will happen.
struct ScheduleTaskSheet: View {
    private struct RequirementsReview: Identifiable {
        let id = UUID()
        let instructions: String
        let draft: AgentTaskContractDraft
        let pendingSchedule: ScheduledTaskDraft?
    }

    private enum Popover: String, Identifiable {
        case date, time, details
        var id: String { rawValue }
    }

    let thread: ChatThread
    let coordinator: ScheduledTaskCoordinator
    var initialApplication: ComputerAppChoice? = nil
    var onScheduled: () -> Void = {}
    /// The task this dialog changes; nil schedules a new one.
    let editing: ScheduledTask?
    /// What an edited or copied task started with.
    private let seed: ScheduledTaskFormSeed?
    /// The model the Model field opened with; another one saved is a pick.
    private let shownModelID: String
    /// A fixed moment for a rendered specimen; the dialog otherwise follows the clock.
    var now: Date? = nil

    @Environment(\.dismiss) private var dismiss
    @Environment(ModelLibrary.self) private var library
    @Environment(RuntimeCoordinator.self) private var runtime
    @Environment(AppPersonaLibrary.self) private var personas: AppPersonaLibrary?
    @Environment(\.knowledgeApplication) private var knowledge
    @Environment(\.chatModelRouting) private var modelRouting
    @Environment(\.scheduledTaskLanguage) private var language
    @AppStorage(ScheduledTaskCoordinator.keepAwakeDefaultsKey) private var keepMacAwake = true
    private enum Field: Hashable { case title, instructions }
    @FocusState private var focus: Field?
    @State private var title: String
    @State private var instructions: String
    @State private var firstRun: Date
    @State private var recurrence: ScheduledTaskRecurrence
    @State private var destination: ScheduledTaskDestination
    @State private var selectedModelID: String
    @State private var selectedProjectURL: URL?
    @State private var projectMode: ProjectAccessMode
    @State private var selectedMode: ScheduledTaskMode
    @State private var missedPolicy: ScheduledTaskMissedPolicy
    @State private var computerApps: [ComputerAppChoice] = []
    @State private var selectedAppID: String
    @State private var observationMode: ComputerAppObservationMode
    @State private var taskAppSelection: ScheduledComputerSelection?
    /// The edited task keeps the app access it already has.
    @State private var keepsAppGrant: Bool
    @State private var appSelectionTask: Task<Void, Never>?
    @State private var appSelectionRequestID: UUID?
    @State private var safariAccessDraft: Bool
    @State private var loadedApps = false
    @State private var errorMessage: String?
    @State private var reviewedContract: AgentTaskContract?
    @State private var reviewedInstructions: String?
    @State private var requirementsReview: RequirementsReview?
    @State private var saveTask: Task<Void, Never>?
    @State private var saveRequestID: UUID?
    @State private var saveRequestInputs: SaveInputs?
    @State private var isVisible = false
    @State private var popover: Popover?
    @State private var confirmsDeletion = false
    /// The level the runs think with. A level carries its own limit (D3);
    /// `reasoningLimit` only keeps the frozen limit of a task saved before.
    @State private var thinking: ReasoningStrength
    @State private var reasoningLimit: Int
    /// The cap of the context window; 0 is Auto.
    @State private var contextCap: Int
    @State private var councilRoles: ScheduledTaskRunSettings.Council
    /// The second model of a comparison.
    @State private var secondModelID: String
    /// The folder Documents reads.
    @State private var documents: ScheduledTaskRunSettings.Documents?

    nonisolated static let width: CGFloat = 860
    /// The right column: When, Where with the rows of the tallest mode
    /// (Computer with its Safari switch, 166 pt under Mode), and Model. The
    /// dialog keeps this height in every mode: a mode with fewer rows leaves
    /// the room under Model, and the control in use never moves.
    private static let columnHeight: CGFloat = 695
    /// Two lines of the sentence and one of the conditions or an error.
    private static let summaryHeight: CGFloat = 64
    /// Review requirements and its note, kept also where it is not offered.
    private static let reviewRowHeight: CGFloat = 38

    /// `seed` fills a new task's fields with given values; an edited or
    /// copied task brings its own.
    init(thread: ChatThread, coordinator: ScheduledTaskCoordinator, initialInstructions: String = "",
         initialMode: ScheduledTaskMode? = nil, initialApplication: ComputerAppChoice? = nil,
         editing: ScheduledTask? = nil, duplicating: ScheduledTask? = nil, seed: ScheduledTaskFormSeed? = nil,
         now: Date? = nil, language: Locale? = nil, onScheduled: @escaping () -> Void = {}) {
        self.thread = thread
        self.coordinator = coordinator
        self.initialApplication = initialApplication
        self.onScheduled = onScheduled
        self.editing = editing
        self.now = now
        let copy = ScheduledTaskCopy(language: language, calendar: coordinator.calendar)
        let seed = seed ?? editing.map(ScheduledTaskFormSeed.editing)
            ?? duplicating.map { ScheduledTaskFormSeed.duplicate(of: $0, now: now ?? Date(), copy: copy) }
        self.seed = seed
        let folder = thread.projectPath.map { URL(fileURLWithPath: $0, isDirectory: true) }
        // A new task starts in the mode its chat is in.
        let chatMode: ScheduledTaskMode = thread.agentMode ? .agent : thread.councilEnabled ? .council
            : thread.comparisonEnabledStorage == true ? .comparison
            : (try? ChatModelChoice.decode(thread.modelChoiceData))?.use == .retrievalText ? .documents : .chat
        let mode = seed?.mode ?? initialMode ?? (coordinator.supports(chatMode) ? chatMode : .chat)
        // And with what the chat has now: its thinking, the current limit,
        // its context cap, its Council roles and its second model.
        let settings = seed?.runSettings
        _thinking = State(initialValue: settings?.thinkingStrength ?? ScheduledThinkingPolicy.current(of: thread))
        _reasoningLimit = State(initialValue: settings?.reasoningLimit ?? ReasoningBudgetPolicy.automaticLimit)
        _contextCap = State(initialValue: settings?.contextCapTokens ?? thread.contextCapTokens)
        _councilRoles = State(initialValue: settings?.council ?? .init(
            expert: thread.councilExpertPresetID, critic: thread.councilCriticPresetID, chair: thread.councilChairPresetID))
        _secondModelID = State(initialValue: settings?.comparison?.second.modelIdentifier
            ?? (try? ComparisonConfiguration.decode(thread.comparisonConfigurationData))?.right?.modelIdentifier ?? "")
        _documents = State(initialValue: settings?.documents)
        _title = State(initialValue: seed?.title ?? "")
        _instructions = State(initialValue: seed?.instructions ?? initialInstructions)
        _firstRun = State(initialValue: seed?.firstRun
            ?? Self.defaultFirstRun(now: now ?? Date(), calendar: coordinator.calendar))
        _recurrence = State(initialValue: seed?.recurrence ?? .once)
        _destination = State(initialValue: mode == .computer ? .thisChat : (seed?.destination ?? .thisChat))
        shownModelID = Self.initialModelID(seed: seed, thread: thread, coordinator: coordinator)
        _selectedModelID = State(initialValue: shownModelID)
        _selectedMode = State(initialValue: mode)
        _missedPolicy = State(initialValue: seed?.missedPolicy ?? .runWhenOpen)
        if let seed {
            _selectedProjectURL = State(initialValue: seed.projectPath.map { URL(fileURLWithPath: $0, isDirectory: true) })
            _projectMode = State(initialValue: seed.projectMode)
        } else {
            _selectedProjectURL = State(initialValue: folder)
            _projectMode = State(initialValue: folder == nil ? .chatOnly : ProjectAccessPolicy.intent(for: thread))
        }
        _selectedAppID = State(initialValue: seed?.appBundleIdentifier ?? initialApplication?.bundleIdentifier ?? "")
        _observationMode = State(initialValue: seed?.observationMode ?? .accessibleText)
        _keepsAppGrant = State(initialValue: editing != nil && seed?.allowedAppName != nil)
        _safariAccessDraft = State(initialValue: seed?.wantsSafariDraft ?? false)
        _reviewedContract = State(initialValue: seed?.reviewedContract)
        _reviewedInstructions = State(initialValue: seed?.reviewedContract == nil ? nil
            : seed?.instructions.trimmingCharacters(in: .whitespacesAndNewlines))
    }

    /// The model the task will run on, shown before it is saved: its own,
    /// else, where tasks name their model, the one its chat would run on now.
    static func initialModelID(seed: ScheduledTaskFormSeed?, thread: ChatThread,
                               coordinator: ScheduledTaskCoordinator) -> String {
        if let saved = seed?.modelIdentifier, !saved.isEmpty { return saved }
        guard coordinator.namesModelAtCreation, let model = coordinator.model(in: thread),
              model.isLoadable, model.externalEngine == nil else { return "" }
        return model.id
    }

    /// Comparing live State also closes the interval before SwiftUI delivers
    /// an onChange callback for a newly edited field.
    private struct SaveInputs: Equatable {
        let title: String
        let instructions: String
        let firstRun: Date
        let recurrence: ScheduledTaskRecurrence
        let destination: ScheduledTaskDestination
        let modelID: String
        let project: URL?
        let projectMode: ProjectAccessMode
        let mode: ScheduledTaskMode
        let missedPolicy: ScheduledTaskMissedPolicy
        let appID: String
        let observationMode: ComputerAppObservationMode
        let selection: ScheduledComputerSelection?
        let keepsAppGrant: Bool
        let safariDraft: Bool
        let reviewedContract: AgentTaskContract?
        let reviewedInstructions: String?
        let ownerDescriptor: ChatRuntimeDescriptor
        let ownerChoice: Data?
        let thinking: ReasoningStrength
        let reasoningLimit: Int
        let contextCap: Int
        let councilRoles: ScheduledTaskRunSettings.Council
        let secondModelID: String
        let documents: ScheduledTaskRunSettings.Documents?
    }
    private var saveInputs: SaveInputs {
        .init(title: title, instructions: instructions, firstRun: firstRun,
              recurrence: recurrence, destination: destination, modelID: selectedModelID,
              project: selectedProjectURL, projectMode: projectMode, mode: selectedMode,
              missedPolicy: missedPolicy, appID: selectedAppID, observationMode: observationMode,
              selection: taskAppSelection, keepsAppGrant: keepsAppGrant, safariDraft: safariAccessDraft,
              reviewedContract: reviewedContract, reviewedInstructions: reviewedInstructions,
              ownerDescriptor: thread.runtimeDescriptor, ownerChoice: thread.modelChoiceData,
              thinking: thinking, reasoningLimit: reasoningLimit, contextCap: contextCap,
              councilRoles: councilRoles, secondModelID: secondModelID, documents: documents)
    }

    private var copy: ScheduledTaskCopy { .init(language: language, calendar: coordinator.calendar) }

    var body: some View {
        content
        .llminiSheetSize(minWidth: Self.width, idealWidth: Self.width, maxWidth: Self.width)
        .background(LLMiniUI.raised)
        .defaultFocus($focus, editing == nil ? .instructions : nil)
        .onAppear {
            isVisible = true
            if !loadedApps {
                // Running apps and the installed browsers. An app need not be
                // open to be allowed: the task's run starts it.
                computerApps = appAccess.schedulableApps()
                if !selectedAppID.isEmpty, !computerApps.contains(where: { $0.bundleIdentifier == selectedAppID }) {
                    computerApps.append(appAccess.schedulableApp(bundleIdentifier: selectedAppID)
                        ?? .init(bundleIdentifier: selectedAppID, applicationName: seed?.allowedAppName ?? selectedAppID))
                }
                loadedApps = true
                verifyKeptAppAccess()
            }
            if requiresComputer { destination = .thisChat }
            // Documents starts with the folder its chat already reads.
            if documents == nil, editing == nil,
               let binding = try? knowledge?.state(thread.runtimeDescriptor.identity).binding {
                documents = .init(path: binding.root.path, bookmark: binding.bookmark)
            }
        }
        .onChange(of: selectedMode) { _, mode in
            cancelAppSelection()
            if mode == .computer { destination = .thisChat }
            if mode == .agent, selectedProjectURL != nil, projectMode == .chatOnly { projectMode = .askBeforeChanges }
            taskAppSelection = nil; safariAccessDraft = false; keepsAppGrant = false
            reviewedContract = nil
        }
        .onChange(of: selectedAppID) { _, _ in
            cancelAppSelection()
            taskAppSelection = nil; safariAccessDraft = false; keepsAppGrant = false
        }
        .onChange(of: observationMode) { _, _ in
            cancelAppSelection()
            taskAppSelection = nil; keepsAppGrant = false
        }
        .onChange(of: thread.runtimeDescriptor.identity) { _, _ in
            cancelAppSelection()
            taskAppSelection = nil
        }
        .onChange(of: saveInputs) { _, inputs in
            if saveRequestInputs != inputs { cancelSave() }
        }
        .onDisappear { isVisible = false; cancelSave(); cancelAppSelection() }
        .sheet(item: $requirementsReview) { request in
            TaskRequirementsReviewView(draft: request.draft, confirmationTitle: Self.reviewConfirmation(
                schedules: request.pendingSchedule != nil, isEditing: editing != nil, copy: copy)) { contract in
                requirementsReview = nil
                guard let contract else { return }
                do {
                    guard canReviewSchedule else {
                        throw ScheduledTaskError.reviewedContractUnavailable
                    }
                    guard normalizedInstructions == request.instructions else {
                        throw ScheduledTaskError.reviewedInstructionsChanged
                    }
                    reviewedContract = contract
                    reviewedInstructions = request.instructions
                    errorMessage = nil
                    if var pending = request.pendingSchedule {
                        pending.reviewedContractData = try ScheduledTaskContractReview.encode(
                            contract, instructions: request.instructions)
                        saveSchedule(pending)
                    }
                } catch { errorMessage = error.localizedDescription }
            }
        }
        .confirmationDialog(copy("Delete this scheduled task?"), isPresented: $confirmsDeletion) {
            Button(copy("Delete “\(editing?.title ?? "")”"), role: .destructive, action: deleteTask)
        } message: {
            Text(copy("Its run history is deleted too. A run that already started continues in its chat."))
        }
    }

    private var content: some View {
        VStack(spacing: 0) {
            LLMiniDialogHeader(
                title: editing == nil ? copy("Schedule a task") : copy("Edit scheduled task"),
                scope: scope
            ) {
                Button { cancelSave(); dismiss() } label: {
                    LLMiniDialogIcon(.close, size: 12)
                }
                .buttonStyle(LLMiniDialogIconButtonStyle())
                .accessibilityLabel(copy("Close"))
                .accessibilityIdentifier("scheduleTask.close")
            }
            LLMiniDialogDivider()
            ScheduleColumns {
                whatColumn
                ViewThatFits(in: .vertical) {
                    howColumn
                    ScrollView { howColumn }.scrollBounceBehavior(.basedOnSize)
                }
                .overlay(alignment: .leading) {
                    Rectangle().fill(LLMiniUI.line).frame(width: 1).accessibilityHidden(true)
                }
            }
            LLMiniDialogDivider()
            // Only the sentence follows the clock; the fields above are not
            // redrawn while the user types.
            if let now {
                footer(now: now)
            } else {
                TimelineView(.periodic(from: .now, by: 30)) { context in
                    footer(now: context.date)
                }
            }
        }
    }

    // MARK: Left: what to do

    private var whatColumn: some View {
        VStack(alignment: .leading, spacing: 14) {
            VStack(alignment: .leading, spacing: 6) {
                fieldLabel(copy("Title"))
                TextField("", text: $title, prompt: Text(copy("Optional")).foregroundStyle(LLMiniUI.inkQuiet))
                    .textFieldStyle(.plain)
                    .font(LLMiniDialogType.sentence)
                    .foregroundStyle(LLMiniUI.ink)
                    .padding(.horizontal, 12)
                    .frame(height: 34)
                    .llminiDialogWell(isFocused: focus == .title)
                    .focused($focus, equals: .title)
                    .accessibilityLabel(copy("Title"))
                    .accessibilityIdentifier("scheduleTask.title")
                    .conversationGeometrySurface("schedule-title")
            }
            VStack(alignment: .leading, spacing: 6) {
                fieldLabel(copy("Instructions"))
                TextEditor(text: $instructions)
                    .font(LLMiniDialogType.field)
                    .lineSpacing(LLMiniDialog.extraLeading(size: 13.5, lineHeight: 1.55))
                    .foregroundStyle(LLMiniUI.ink)
                    .scrollContentBackground(.hidden)
                    // The editor insets its text by 5 pt on each side.
                    .padding(.horizontal, 7)
                    .padding(.vertical, 10)
                    .frame(minHeight: 96, maxHeight: .infinity)
                    .llminiDialogWell(radius: 10, isFocused: focus == .instructions)
                    .focused($focus, equals: .instructions)
                    .accessibilityLabel(copy("Instructions"))
                    .accessibilityIdentifier("scheduleTask.instructions")
                    .conversationGeometrySurface("schedule-instructions")
            }
            .frame(maxHeight: .infinity)
            // The row keeps its place in every mode, so the instructions
            // do not change height when Agent is chosen.
            let offersReview = canReviewSchedule || reviewedContract != nil
            ZStack(alignment: .leading) {
                HStack(alignment: .center, spacing: 12) {
                    Button { beginReview(pendingSchedule: nil) } label: {
                        HStack(spacing: 7) {
                            LLMiniDialogIcon(.checklist, size: 13)
                            Text(copy("Review requirements"))
                        }
                    }
                    .buttonStyle(LLMiniDialogButtonStyle.inline)
                    .disabled(!canReviewSchedule || normalizedInstructions.isEmpty)
                    .accessibilityIdentifier("scheduleTask.requirements")
                    Text(reviewNote)
                        .font(LLMiniDialogType.hint)
                        .llminiDialogLeading(size: 12.5)
                        .foregroundStyle(reviewedContract != nil && !hasCurrentReview ? LLMiniUI.ink : LLMiniUI.inkQuiet)
                        .lineLimit(2)
                        .fixedSize(horizontal: false, vertical: true)
                }
                .opacity(offersReview ? 1 : 0)
                .disabled(!offersReview)
                .accessibilityHidden(!offersReview)
            }
            .frame(height: Self.reviewRowHeight, alignment: .leading)
        }
        .padding(.top, 18)
        .padding(.horizontal, LLMiniDialog.inset)
        .padding(.bottom, 20)
    }

    private var reviewNote: String {
        guard reviewedContract != nil else { return copy("Goal limits start when each run begins.") }
        return hasCurrentReview
            ? copy("Requirements saved for this schedule.")
            : copy("Instructions changed. Review the requirements again before scheduling.")
    }

    // MARK: Right: when, where, which model

    private var howColumn: some View {
        VStack(alignment: .leading, spacing: 20) {
            section(copy("When")) {
                HStack(spacing: 8) {
                    LLMiniDialogValueButton(label: copy("Date"), value: copy.shortDate(firstRun),
                                            icon: .calendar) { popover = .date }
                        .accessibilityValue(copy.longDate(firstRun))
                        .accessibilityIdentifier("scheduleTask.date")
                        .conversationGeometrySurface("schedule-date")
                        .popover(isPresented: popoverBinding(.date), arrowEdge: .bottom) {
                            DatePicker(copy("Date"), selection: $firstRun, in: Date()..., displayedComponents: .date)
                                .datePickerStyle(.graphical)
                                .labelsHidden()
                                .tint(LLMiniUI.inkMuted)
                                .padding(12)
                        }
                    LLMiniDialogValueButton(label: copy("Time"), value: copy.time(firstRun),
                                            icon: .clock) { popover = .time }
                        .frame(width: 116)
                        .accessibilityIdentifier("scheduleTask.time")
                        .conversationGeometrySurface("schedule-time")
                        .popover(isPresented: popoverBinding(.time), arrowEdge: .bottom) {
                            DatePicker(copy("Time"), selection: $firstRun, in: Date()...,
                                       displayedComponents: .hourAndMinute)
                                .datePickerStyle(.stepperField)
                                .labelsHidden()
                                .monospacedDigit()
                                .padding(14)
                        }
                }
                LLMiniDialogRow(label: copy("Repeat")) {
                    LLMiniDialogSelect(
                        label: copy("Repeat"), selection: $recurrence,
                        options: ScheduledTaskRecurrence.allCases.map { .init(value: $0, title: copy.title($0)) }
                    )
                    .accessibilityIdentifier("scheduleTask.repeat")
                    .conversationGeometrySurface("schedule-repeat")
                }
                .conversationGeometrySurface("schedule-repeat-label")
                LLMiniDialogRow(label: copy("If missed")) {
                    ScheduledMissedRunPicker(selection: $missedPolicy, title: { copy.title($0) })
                }
            }
            section(copy("Where")) {
                LLMiniDialogRow(label: copy("Runs in")) {
                    LLMiniDialogSegmented(
                        label: copy("Runs in"), selection: $destination,
                        items: [
                            .init(value: .thisChat, title: copy.title(.thisChat)),
                            .init(value: .newChat, title: copy.title(.newChat), weight: 1.6,
                                  isEnabled: !requiresComputer),
                        ]
                    )
                    .accessibilityIdentifier("scheduleTask.destination")
                }
                LLMiniDialogRow(label: copy("Mode")) {
                    ScheduledModePicker(selection: $selectedMode, options: modeOptions, label: copy("Mode"))
                }
                // What the mode needs.
                VStack(alignment: .leading, spacing: 10) {
                    switch selectedMode {
                    case .chat: EmptyView()
                    case .agent: folderRows
                    case .computer: computerRows
                    case .council: councilRows
                    case .comparison: comparisonRows
                    case .documents: documentsRows
                    }
                }
            }
            section(copy("Model")) {
                LLMiniDialogSelect(
                    label: copy("Model"), selection: $selectedModelID,
                    options: modelOptions, placeholder: copy("Selected model unavailable")
                )
                .help(selectedModel?.sourceURL.path ?? copy("Chat model at run time"))
                .accessibilityIdentifier("scheduleTask.model")
                LLMiniDialogRow(label: copy("Thinking")) {
                    ScheduledThinkingSelect(
                        label: copy("Thinking"),
                        // One menu (D3): "Low · 4K" each, no separate limit.
                        levels: thinkingOptions.map { .init(value: $0, title: thinkingTitle($0)) },
                        level: Binding(get: { shownThinking }, set: { thinking = $0 }),
                        limits: [],
                        limit: $reasoningLimit,
                        limitHeading: copy("Reasoning limit"),
                        unavailable: thinkingPresentation == .alwaysOn ? copy("Always on") : copy("Unavailable")
                    )
                    .accessibilityIdentifier("scheduleTask.thinking")
                }
                LLMiniDialogRow(label: copy("Context")) {
                    LLMiniDialogSelect(
                        label: copy("Context"),
                        selection: Binding(
                            get: { ScheduledContextPolicy.resolved(contextCap, choices: contextChoices) },
                            set: { contextCap = $0 }),
                        options: contextChoices.map {
                            .init(value: $0, title: copy.title(contextCap: $0, automatic: automaticContext))
                        }
                    )
                    .help(copy("The most context a run may use. Auto is the window the model loads with."))
                    .accessibilityIdentifier("scheduleTask.context")
                }
                hint(modelNote)
            }
        }
        .padding(.top, 18)
        .padding(.horizontal, LLMiniDialog.inset)
        .padding(.bottom, 20)
        // A minimum, not a limit: a state that needs more (an app whose
        // macOS permissions are still to enable) makes the dialog taller
        // instead of covering a row.
        .frame(minHeight: Self.columnHeight, alignment: .top)
    }

    /// The six modes of the composer, each with its one line. A mode this
    /// app cannot run on a schedule says why instead.
    private var modeOptions: [LLMiniDialogSelect<ScheduledTaskMode>.Option] {
        ScheduledTaskMode.allCases.map { mode in
            let supported = coordinator.supports(mode)
            let reason: String? = supported ? nil
                : (mode == .comparison ? copy("Model comparison is unavailable.") : copy("Documents is unavailable."))
            return .init(value: mode, title: copy.title(mode), subtitle: reason ?? copy.detail(mode), isEnabled: supported)
        }
    }

    // MARK: Thinking and context

    /// The model the runs use: the chosen one, else the chat's now.
    private var effectiveModel: DiscoveredModel? { selectedModel ?? coordinator.model(in: thread) }
    private var thinkingPresentation: ComposerThinkingPresentation {
        ScheduledThinkingPolicy.presentation(model: effectiveModel, mode: selectedMode, chosen: thinking)
    }
    private var thinkingOptions: [ReasoningStrength] {
        ScheduledThinkingPolicy.options(model: effectiveModel, mode: selectedMode, chosen: thinking)
    }
    /// The chosen level as this model can take it.
    private var shownThinking: ReasoningStrength {
        ScheduledThinkingPolicy.resolved(thinking, model: effectiveModel, mode: selectedMode)
    }
    private var offersLimit: Bool {
        !thinkingOptions.isEmpty && ScheduledThinkingPolicy.offersLimit(model: effectiveModel, mode: selectedMode)
    }
    private func thinkingTitle(_ strength: ReasoningStrength) -> String {
        copy.thinking(strength, binary: thinkingPresentation.isBinary, limit: shownNumber(strength))
    }
    /// The number a level carries with this model: its thought, or no limit
    /// for Extra High; nil where the model takes the effort word (D3).
    private func shownNumber(_ strength: ReasoningStrength) -> Int? {
        offersLimit ? (strength.thoughtTokens ?? ReasoningBudgetPolicy.unlimited) : nil
    }
    /// "Medium · 8K"; nil when the model has no control to set.
    private var thinkingSummary: String? {
        guard !thinkingOptions.isEmpty else { return nil }
        return thinkingTitle(shownThinking)
    }
    private var contextChoices: [Int] { ScheduledContextPolicy.choices(model: effectiveModel) }
    private var automaticContext: Int? { ScheduledContextPolicy.automatic(model: effectiveModel) }

    // MARK: Council, Compare, Documents

    private var personaOptions: [LLMiniDialogSelect<String>.Option] {
        (PersonaPresetLibrary.builtIns + (personas?.customPresets ?? [])).map { .init(value: $0.id, title: $0.name) }
    }

    @ViewBuilder
    private var councilRows: some View {
        councilRow(copy("Expert"), \.expert, identifier: "expert")
        councilRow(copy("Critic"), \.critic, identifier: "critic")
        councilRow(copy("Chair"), \.chair, identifier: "chair")
    }

    private func councilRow(_ label: String, _ role: WritableKeyPath<ScheduledTaskRunSettings.Council, String>,
                            identifier: String) -> some View {
        LLMiniDialogRow(label: label) {
            LLMiniDialogSelect(
                label: label,
                selection: Binding(get: { councilRoles[keyPath: role] }, set: { councilRoles[keyPath: role] = $0 }),
                options: personaOptions, placeholder: copy("Choose a role…")
            )
            .accessibilityIdentifier("scheduleTask.council." + identifier)
        }
    }

    private var secondModel: DiscoveredModel? { library.models.first { $0.id == secondModelID } }

    @ViewBuilder
    private var comparisonRows: some View {
        VStack(alignment: .leading, spacing: 6) {
            LLMiniDialogRow(label: copy("Compare with")) {
                LLMiniDialogSelect(
                    label: copy("Compare with"), selection: $secondModelID,
                    options: library.models.map {
                        .init(value: $0.id, title: $0.name, detail: $0.runtimeLabel, isEnabled: $0.isLoadable)
                    },
                    placeholder: copy("Choose a model…")
                )
                .accessibilityIdentifier("scheduleTask.secondModel")
            }
            hint(copy("Both models answer the same instructions, one after the other."))
                .padding(.leading, LLMiniDialog.labelWidth + LLMiniDialog.labelSpacing)
        }
    }

    private var documentsURL: URL? { documents.map { URL(fileURLWithPath: $0.path, isDirectory: true) } }

    @ViewBuilder
    private var documentsRows: some View {
        VStack(alignment: .leading, spacing: 6) {
            LLMiniDialogRow(label: copy("Folder")) {
                folderControl(documentsURL, choose: chooseDocumentsFolder, remove: { documents = nil },
                              identifier: "scheduleTask.documentsFolder")
            }
            hint(documents == nil ? copy("Choose the folder Documents reads.")
                 : copy("Answers come from the files in this folder. The files are only read."))
                .padding(.leading, LLMiniDialog.labelWidth + LLMiniDialog.labelSpacing)
        }
    }

    /// A folder's name in a well, with Choose or Change beside it.
    private func folderControl(_ url: URL?, choose: @escaping () -> Void, remove: @escaping () -> Void,
                               identifier: String) -> some View {
        HStack(spacing: 6) {
            HStack(spacing: 8) {
                LLMiniDialogIcon(.folder, size: 14).foregroundStyle(LLMiniUI.inkQuiet)
                Text(url?.lastPathComponent ?? copy("None"))
                    .font(LLMiniDialogType.field)
                    .foregroundStyle(url == nil ? LLMiniUI.inkQuiet : LLMiniUI.ink)
                    .lineLimit(1)
                    .truncationMode(.middle)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
            .padding(.horizontal, 12)
            .frame(height: LLMiniDialog.controlHeight)
            .llminiDialogWell()
            .help(url?.path ?? "")
            .accessibilityElement(children: .combine)
            .accessibilityLabel(copy("Folder"))
            .accessibilityValue(url?.lastPathComponent ?? copy("None"))
            Button(url == nil ? copy("Choose folder…") : copy("Change…"), action: choose)
                .buttonStyle(LLMiniDialogButtonStyle.beside)
                .accessibilityIdentifier(identifier)
            if url != nil {
                Button(action: remove) { LLMiniDialogIcon(.close, size: 11) }
                    .buttonStyle(LLMiniDialogIconButtonStyle(size: 32))
                    .accessibilityLabel(copy("Remove folder"))
            }
        }
    }

    private func chooseDocumentsFolder() {
        let panel = NSOpenPanel()
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = false
        guard panel.runModal() == .OK, let url = panel.url else { return }
        do {
            // The folder the user picked is kept as its own bookmark: a run
            // reads it when nobody is there to pick it again.
            let root = try WorkspaceRootValidator.validatedSelectedDirectory(url)
            let bookmark = try url.bookmarkData(options: WorkspaceBookmarkPolicy.creationOptions,
                                                includingResourceValuesForKeys: nil, relativeTo: nil)
            documents = .init(path: root.url.path, bookmark: bookmark)
            errorMessage = nil
        } catch { errorMessage = error.localizedDescription }
    }

    /// Where tasks name their model, nothing is left to the hour a task runs.
    private var modelOptions: [LLMiniDialogSelect<String>.Option] {
        (coordinator.namesModelAtCreation ? [] : [.init(value: "", title: copy("Chat model at run time"))])
            + library.models.map {
                .init(value: $0.id, title: $0.name, detail: $0.runtimeLabel, isEnabled: $0.isLoadable)
            }
    }

    @ViewBuilder
    private var folderRows: some View {
        LLMiniDialogRow(label: copy("Folder")) {
            HStack(spacing: 6) {
                HStack(spacing: 8) {
                    LLMiniDialogIcon(.folder, size: 14).foregroundStyle(LLMiniUI.inkQuiet)
                    Text(selectedProjectURL?.lastPathComponent ?? copy("None"))
                        .font(LLMiniDialogType.field)
                        .foregroundStyle(selectedProjectURL == nil ? LLMiniUI.inkQuiet : LLMiniUI.ink)
                        .lineLimit(1)
                        .truncationMode(.middle)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
                .padding(.horizontal, 12)
                .frame(height: LLMiniDialog.controlHeight)
                .llminiDialogWell()
                .help(selectedProjectURL?.path ?? "")
                .accessibilityElement(children: .combine)
                .accessibilityLabel(copy("Folder"))
                .accessibilityValue(selectedProjectURL?.lastPathComponent ?? copy("None"))
                Button(selectedProjectURL == nil ? copy("Choose folder…") : copy("Change…"), action: chooseProject)
                    .buttonStyle(LLMiniDialogButtonStyle.beside)
                    .accessibilityIdentifier("scheduleTask.folder")
                if selectedProjectURL != nil {
                    Button {
                        selectedProjectURL = nil; projectMode = .chatOnly; reviewedContract = nil
                    } label: {
                        LLMiniDialogIcon(.close, size: 11)
                    }
                    .buttonStyle(LLMiniDialogIconButtonStyle(size: 32))
                    .accessibilityLabel(copy("Remove folder"))
                    .accessibilityIdentifier("scheduleTask.removeFolder")
                }
            }
        }
        VStack(alignment: .leading, spacing: 6) {
            LLMiniDialogRow(label: copy("Access")) {
                LLMiniDialogSelect(
                    label: copy("Access"), selection: $projectMode,
                    options: [ProjectAccessMode.askBeforeChanges, .allowFileEdits, .allowCommands].map {
                        .init(value: $0, title: copy.title($0))
                    },
                    icon: projectMode == .allowCommands ? .warning : nil,
                    placeholder: "—"
                )
                .disabled(selectedProjectURL == nil)
                .accessibilityIdentifier("scheduleTask.access")
            }
            hintWithDetails(accessHint)
                .padding(.leading, LLMiniDialog.labelWidth + LLMiniDialog.labelSpacing)
        }
    }

    private var accessHint: String {
        guard selectedProjectURL != nil else { return copy("Choose a folder for Agent mode.") }
        switch projectMode {
        case .allowCommands: return copy("No prompts. Commands can change files anywhere on this Mac.")
        case .allowFileEdits: return copy("Project files and confined commands run freely. Other commands ask.")
        case .askBeforeChanges, .chatOnly: return copy("Read project files. Ask before edits and commands.")
        }
    }

    /// The long explanations the short hints stand for.
    private var details: String {
        var paragraphs: [String] = []
        switch selectedMode {
        case .agent:
            if selectedProjectURL != nil, projectMode != .chatOnly { paragraphs.append(projectMode.detail) }
            paragraphs.append(destination == .thisChat
                ? copy("This chat uses the folder and access selected here when it is free. These settings remain in the chat afterward.")
                : copy("Each new chat uses the folder and access selected here. It receives no conversation history, so write complete instructions."))
        case .computer:
            paragraphs.append(observationMode == .visual
                ? copy("Text and screenshots sends the current app image and enables coordinate actions.")
                : copy("Computer uses accessible app text and controls. This mode does not require an image model."))
            if !visualModeAvailable {
                paragraphs.append(copy("Screenshots require a model with declared tools and image support."))
            }
            paragraphs.append(copy("App access is saved only with this task. Revoke removes it from future and active runs."))
            paragraphs.append(copy("Computer tasks must use the original chat. App access cannot be transferred to a new chat."))
        case .chat, .council, .comparison, .documents:
            break
        }
        paragraphs.append(copy("LLMmini runs tasks while it is open. Missed repeats run once, without backfill."))
        return paragraphs.joined(separator: "\n\n")
    }

    @ViewBuilder
    private var computerRows: some View {
        LLMiniDialogRow(label: copy("App")) {
            ScheduledAppPicker(selection: $selectedAppID, apps: computerApps, title: copy("App"),
                               placeholder: copy("Choose an app…"), otherTitle: copy("Other app…"),
                               chooseOther: chooseApp)
        }
        LLMiniDialogRow(label: copy("App input")) {
            LLMiniDialogSegmented(
                label: copy("App input"), selection: $observationMode,
                items: [
                    .init(value: .accessibleText, title: copy("Text")),
                    .init(value: .visual, title: copy("Text and screenshots"), weight: 2,
                          isEnabled: visualModeAvailable),
                ]
            )
            .accessibilityIdentifier("scheduleTask.observationMode")
        }
        VStack(alignment: .leading, spacing: 6) {
            // The button stands only while the app still needs allowing; an
            // allowed app is one line of text.
            if let app = selectedApp, appAccessState.allowButtonApp != nil
                || !appAccess.permissionState.accessibility || !appAccess.permissionState.screenCapture {
                // One row where the buttons fit; with macOS permissions
                // still to enable they stand under each other, inside the column.
                ViewThatFits(in: .horizontal) {
                    HStack(spacing: 6) { appAccessButtons(app) }
                    VStack(alignment: .leading, spacing: 6) { appAccessButtons(app) }
                }
            }
            hintWithDetails(appHint)
        }
        .padding(.leading, LLMiniDialog.labelWidth + LLMiniDialog.labelSpacing)
    }

    private var appAccessState: ScheduledAppAccessState {
        .make(appName: selectedApp?.applicationName, isAllowed: taskAppSelection != nil || keepsAppGrant)
    }

    @ViewBuilder
    private func appAccessButtons(_ app: ComputerAppChoice) -> some View {
        if appAccessState.allowButtonApp != nil {
            Button(copy("Allow \(app.applicationName) for this task")) { allowAppSelection(app) }
                .buttonStyle(LLMiniDialogButtonStyle.beside)
                .accessibilityIdentifier("scheduleTask.allowApp")
                .conversationGeometrySurface("schedule-allow-app")
        }
        if !appAccess.permissionState.accessibility {
            Button(copy("Enable Accessibility…")) { appAccess.requestAccessibility() }
                .buttonStyle(LLMiniDialogButtonStyle.beside)
        }
        if !appAccess.permissionState.screenCapture {
            Button(copy("Enable Screen Recording…")) { appAccess.requestScreenCapture() }
                .buttonStyle(LLMiniDialogButtonStyle.beside)
        }
    }

    private var appHint: String { appAccessState.hint(copy: copy) }

    private func section<Content: View>(_ title: String, @ViewBuilder content: () -> Content) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            Text(title)
                .font(LLMiniType.bodyStrong)
                .foregroundStyle(LLMiniUI.ink)
                .frame(height: 19.5)
                .accessibilityAddTraits(.isHeader)
            content()
        }
    }

    private func fieldLabel(_ label: String) -> some View {
        Text(label)
            .font(LLMiniType.body)
            .foregroundStyle(LLMiniUI.inkMuted)
            .frame(height: 19.5)
            .accessibilityHidden(true)
    }

    private func hint(_ text: String) -> some View {
        Text(text)
            .font(LLMiniDialogType.hint)
            .foregroundStyle(LLMiniUI.inkQuiet)
            .llminiDialogLeading(size: 12.5, lineHeight: 1.45)
            .fixedSize(horizontal: false, vertical: true)
    }

    /// A short hint that ends in the Details link.
    private func hintWithDetails(_ text: String) -> some View {
        var line = AttributedString(text + " ")
        line.swiftUI.foregroundColor = LLMiniUI.inkQuiet
        var link = AttributedString(copy("Details"))
        link.link = URL(string: "llmmini-schedule:details")
        link.swiftUI.foregroundColor = LLMiniUI.inkMuted
        link.swiftUI.underlineStyle = Text.LineStyle.single
        return Text(line + link)
            .font(LLMiniDialogType.hint)
            .tint(LLMiniUI.inkMuted)
            .llminiDialogLeading(size: 12.5, lineHeight: 1.45)
            .fixedSize(horizontal: false, vertical: true)
            .environment(\.openURL, OpenURLAction { _ in
                popover = .details
                return .handled
            })
            .popover(isPresented: popoverBinding(.details), arrowEdge: .bottom) {
                Text(details)
                    .font(LLMiniDialogType.hint)
                    .foregroundStyle(LLMiniUI.ink)
                    .llminiDialogLeading(size: 12.5, lineHeight: 1.45)
                    .fixedSize(horizontal: false, vertical: true)
                    .textSelection(.enabled)
                    .padding(16)
                    .frame(width: 340, alignment: .leading)
            }
            .accessibilityAction(named: Text(copy("Details"))) { popover = .details }
            .accessibilityIdentifier("scheduleTask.accessDetails")
    }

    private func popoverBinding(_ value: Popover) -> Binding<Bool> {
        Binding(get: { popover == value }, set: { if !$0, popover == value { popover = nil } })
    }

    // MARK: Footer: what will happen

    private func footer(now: Date) -> some View {
        var input = summaryInput
        // An edit that leaves the time alone keeps the schedule as it is;
        // any other time has to be ahead before the task can be saved.
        let keepsSchedule = editing.map {
            ScheduledTaskEditPolicy.keepsSchedule(of: $0, firstRunAt: requestedFirstRun, recurrence: recurrence,
                                                  calendar: coordinator.calendar)
        } ?? false
        let timeHasPassed = ScheduledTaskEditPolicy.blocksPastTime(
            firstRun: requestedFirstRun, now: now, keepsSchedule: keepsSchedule)
        // A repeating task whose shown time has passed (it was paused over
        // it) next runs when that time comes round again.
        if keepsSchedule, input.recurrence != .once, input.firstRun < now,
           let next = ScheduledTaskRecurrencePolicy.nextOccurrence(
               after: now, anchor: input.firstRun, recurrence: input.recurrence, calendar: coordinator.calendar) {
            input.firstRun = next
        }
        let summary = ScheduledTaskSummary.make(input, now: now, copy: copy)
        return VStack(alignment: .leading, spacing: 14) {
            HStack(alignment: .top, spacing: 10) {
                LLMiniDialogIcon(.clock, size: 15)
                    .foregroundStyle(LLMiniUI.inkMuted)
                    .frame(height: 21)
                VStack(alignment: .leading, spacing: 2) {
                    Self.sentence(summary)
                        .font(LLMiniDialogType.sentence)
                        .foregroundStyle(LLMiniUI.ink)
                        .llminiDialogLeading(size: 14)
                        .fixedSize(horizontal: false, vertical: true)
                        .accessibilityIdentifier("scheduleTask.summary")
                    if let errorMessage {
                        Text(errorMessage)
                            .font(LLMiniDialogType.hint)
                            .foregroundStyle(LLMiniUI.danger)
                            .llminiDialogLeading(size: 12.5)
                            .fixedSize(horizontal: false, vertical: true)
                            .textSelection(.enabled)
                            .accessibilityIdentifier("scheduleTask.error")
                    } else if !summary.note.isEmpty {
                        Text(summary.note)
                            .font(LLMiniDialogType.hint)
                            .foregroundStyle(LLMiniUI.inkQuiet)
                            .llminiDialogLeading(size: 12.5)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                }
                // The buttons stay where they are when the sentence takes a
                // second line or an error replaces the conditions.
                .frame(maxWidth: .infinity, minHeight: Self.summaryHeight, alignment: .topLeading)
            }
            HStack(spacing: 8) {
                if editing != nil {
                    Button(copy("Delete task")) { confirmsDeletion = true }
                        .buttonStyle(LLMiniDialogButtonStyle.delete)
                        .accessibilityIdentifier("scheduleTask.delete")
                }
                Spacer(minLength: 8)
                Button(copy("Cancel")) { cancelSave(); dismiss() }
                    .buttonStyle(LLMiniDialogButtonStyle.cancel)
                    .keyboardShortcut(.cancelAction)
                    .accessibilityIdentifier("scheduleTask.cancel")
                Button(editing == nil ? copy("Schedule") : copy("Save changes"), action: schedule)
                    .buttonStyle(LLMiniDialogButtonStyle.confirm)
                    .keyboardShortcut(.defaultAction)
                    .disabled(!canSubmit || timeHasPassed)
                    .accessibilityIdentifier("scheduleTask.save")
                    .conversationGeometrySurface("schedule-save")
            }
        }
        .padding(.top, 16)
        .padding(.horizontal, LLMiniDialog.inset)
        .padding(.bottom, 18)
    }

    /// The sentence with the part that says when set in semibold.
    static func sentence(_ summary: ScheduledTaskSummary) -> Text {
        guard !summary.emphasis.isEmpty, let range = summary.sentence.range(of: summary.emphasis) else {
            return Text(summary.sentence)
        }
        return Text(summary.sentence[..<range.lowerBound])
            + Text(summary.sentence[range]).fontWeight(.semibold)
            + Text(summary.sentence[range.upperBound...])
    }

    private var summaryInput: ScheduledTaskSummary.Input {
        .init(
            firstRun: requestedFirstRun,
            recurrence: recurrence,
            destination: destination,
            mode: selectedMode,
            modelName: selectedModelID.isEmpty ? nil
                : (selectedModel?.name ?? URL(fileURLWithPath: selectedModelID).lastPathComponent),
            folderName: selectedMode == .agent ? selectedProjectURL?.lastPathComponent
                : (selectedMode == .documents ? documentsURL?.lastPathComponent : nil),
            access: projectMode,
            appName: selectedMode == .computer ? selectedApp?.applicationName : nil,
            secondModelName: selectedMode == .comparison ? secondModel?.name : nil,
            thinking: thinkingSummary,
            missedPolicy: missedPolicy,
            keepsMacAwake: keepMacAwake,
            isPaused: editing?.state == .paused,
            hasRun: editing?.latestRun != nil
        )
    }

    /// The button of the requirements review: when Schedule opened the
    /// review, confirming it also schedules, and the button says so.
    static func reviewConfirmation(schedules: Bool, isEditing: Bool, copy: ScheduledTaskCopy) -> String {
        guard schedules else { return copy("Save") }
        return isEditing ? copy("Save changes") : copy("Schedule")
    }

    private var scope: String {
        var parts = [copy("in “\(thread.displayTitle)”")]
        if let editing {
            if editing.inProgressRun != nil {
                parts.append(copy("running now"))
            } else if let latest = editing.latestRun {
                parts.append(copy("last run: \(copy.title(latest.status))"))
            } else {
                parts.append(copy("hasn’t run yet"))
            }
        }
        return parts.joined(separator: " · ")
    }

    // MARK: State

    private var appAccess: ComputerAppCoordinator { coordinator.computerApps(in: thread) ?? runtime.computerApps }
    private var requiresComputer: Bool { selectedMode == .computer }
    private var canReviewSchedule: Bool {
        selectedMode == .agent && selectedProjectURL != nil && projectMode != .chatOnly
            && (editing?.origin ?? .user) == .user
    }
    private var selectedApp: ComputerAppChoice? { computerApps.first { $0.bundleIdentifier == selectedAppID } }
    private var visualModeAvailable: Bool {
        guard let model = selectedModel ?? coordinator.model(in: thread) else { return false }
        return model.capabilities.toolCalling == .declared && model.capabilities.visionInput == .declared
    }

    private var canSubmit: Bool {
        !normalizedInstructions.isEmpty
            && !(requiresComputer && taskAppSelection == nil && !safariAccessDraft && !keepsAppGrant)
            && !(selectedMode == .agent && (selectedProjectURL == nil || projectMode == .chatOnly))
            && (selectedModelID.isEmpty || selectedModel?.isLoadable == true)
            && !(selectedMode == .comparison && secondModel?.isLoadable != true)
            && !(selectedMode == .documents && documents == nil)
            && coordinator.supports(selectedMode)
    }

    /// What the task sets for its runs beyond the model, folder and access.
    private func runSettings() throws -> ScheduledTaskRunSettings {
        var settings = ScheduledTaskRunSettings()
        if !thinkingOptions.isEmpty { settings.thinking = shownThinking.rawValue }
        // Nothing writes a new fixed limit (D3); a task saved with one keeps it.
        if reasoningLimit != ReasoningBudgetPolicy.automaticLimit { settings.reasoningLimit = reasoningLimit }
        settings.contextCapTokens = ScheduledContextPolicy.resolved(contextCap, choices: contextChoices)
        switch selectedMode {
        case .council:
            settings.council = councilRoles
        case .comparison:
            guard let model = secondModel, model.isLoadable else { throw ScheduledTaskError.comparisonNeedsSecondModel }
            // An edit that keeps the second model keeps its saved choice.
            if editing != nil, let saved = seed?.runSettings?.comparison, saved.second.modelIdentifier == model.id {
                settings.comparison = saved
            } else {
                settings.comparison = .init(second: try ChatModelChoice(model: model, use: .single), secondName: model.name)
            }
        case .documents:
            guard let documents else { throw ScheduledTaskError.documentsNeedFolder }
            settings.documents = documents
        case .chat, .agent, .computer:
            break
        }
        return settings
    }

    /// What a permission given here stands for. The model is not part of it.
    private var appPermissionScope: ScheduledAppPermissionScope {
        .init(appID: selectedAppID, observationMode: observationMode, taskMode: selectedMode,
              chat: thread.runtimeDescriptor.identity)
    }

    private func allowAppSelection(_ app: ComputerAppChoice) {
        cancelAppSelection()
        taskAppSelection = nil
        let requestID = UUID()
        let mode = observationMode
        let scope = appPermissionScope
        let access = appAccess
        appSelectionRequestID = requestID
        errorMessage = nil
        let isCurrent: @MainActor () -> Bool = {
            appSelectionRequestID == requestID && selectedApp == app && appPermissionScope == scope
                && !thread.isDeleted && thread.modelContext != nil
        }
        appSelectionTask = Task { @MainActor in
            defer {
                if appSelectionRequestID == requestID {
                    appSelectionTask = nil
                    appSelectionRequestID = nil
                }
            }
            do {
                try Task.checkCancellation()
                guard isCurrent() else { return }
                let selection = try await access.scheduledSelection(app,
                    observationMode: mode, isCurrent: isCurrent)
                try Task.checkCancellation()
                guard isCurrent() else { return }
                taskAppSelection = selection
                keepsAppGrant = false
                safariAccessDraft = false; errorMessage = nil
            } catch is CancellationError {
            } catch {
                guard !Task.isCancelled, isCurrent() else { return }
                errorMessage = error.localizedDescription
            }
        }
    }

    private func cancelAppSelection() {
        appSelectionTask?.cancel()
        appSelectionTask = nil
        appSelectionRequestID = nil
    }

    /// "Other app…": any installed app, chosen in the Applications folder.
    private func chooseApp() {
        guard let url = ComputerAppOpenPanel.chooseApplication() else { return }
        guard let app = appAccess.schedulableApp(at: url) else {
            errorMessage = copy("Computer cannot use this app.")
            return
        }
        if !computerApps.contains(where: { $0.bundleIdentifier == app.bundleIdentifier }) {
            computerApps.append(app)
            computerApps.sort { $0.applicationName.localizedStandardCompare($1.applicationName) == .orderedAscending }
        }
        errorMessage = nil
        selectedAppID = app.bundleIdentifier
    }

    /// An edited task reads "allowed" only while its app is still the one
    /// that was allowed; otherwise it asks for the app again before Save.
    private func verifyKeptAppAccess() {
        guard keepsAppGrant, let editing,
              let grant = try? ScheduledComputerGrant.decode(editing.computerGrantData) else { return }
        let access = appAccess, scope = appPermissionScope
        Task { @MainActor in
            do {
                try await access.validateScheduledGrant(grant.identity)
            } catch is CancellationError {
            } catch {
                guard isVisible, keepsAppGrant, appPermissionScope == scope else { return }
                keepsAppGrant = false
                errorMessage = error.localizedDescription
            }
        }
    }

    private func chooseProject() {
        let panel = NSOpenPanel()
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = false
        if panel.runModal() == .OK, let url = panel.url {
            do {
                _ = try WorkspaceRootValidator.validatedSelectedDirectory(url)
                selectedProjectURL = url
                projectMode = .askBeforeChanges
                reviewedContract = nil
                errorMessage = nil
            } catch { errorMessage = error.localizedDescription }
        }
    }

    private var normalizedInstructions: String {
        instructions.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private var hasCurrentReview: Bool {
        reviewedContract != nil && reviewedInstructions == normalizedInstructions
    }

    private func beginReview(pendingSchedule: ScheduledTaskDraft?) {
        requirementsReview = RequirementsReview(instructions: normalizedInstructions,
            draft: reviewedContract.map(AgentTaskContractDraft.init(contract:))
                ?? AgentTaskContractDraft(prompt: normalizedInstructions),
            pendingSchedule: pendingSchedule)
    }

    private var selectedModel: DiscoveredModel? {
        library.models.first { $0.id == selectedModelID }
    }

    private var modelNote: String {
        if selectedModelID.isEmpty, !coordinator.namesModelAtCreation {
            return copy("Each run uses the model chosen in the original chat at that time.")
        }
        guard selectedModel?.isLoadable == true else {
            return copy("Selected model unavailable")
        }
        if destination == .thisChat {
            return copy("When it runs, this chat switches to this model, folder and access, and keeps them.")
        }
        return copy("Each new chat gets this model, folder and access. This chat keeps its own.")
    }

    /// The chosen date and time to the minute, moved to a weekday for a
    /// weekday task.
    private var requestedFirstRun: Date {
        let calendar = coordinator.calendar
        let minute = calendar.dateInterval(of: .minute, for: firstRun)?.start ?? firstRun
        return ScheduledTaskRecurrencePolicy.firstOccurrence(minute, recurrence: recurrence, calendar: calendar)
    }

    private func modelChoiceData() throws -> Data? {
        guard !selectedModelID.isEmpty else { return nil }
        guard let model = selectedModel, model.isLoadable else {
            throw ChatModelRoutingError.unavailableModel
        }
        // An edit that keeps the model keeps the task's saved choice.
        if editing != nil, let seed, seed.modelIdentifier == selectedModelID, let saved = seed.modelChoiceData {
            return saved
        }
        return try JSONEncoder().encode(ChatModelChoice(model: model, use: .single))
    }

    private func accessConfigurationData() throws -> Data {
        let agent = selectedMode == .agent
        // An edit that keeps the folder and the access keeps the task's own
        // saved folder authority.
        if agent, editing != nil, let seed, let saved = seed.accessConfigurationData,
           seed.mode == .agent, seed.projectPath == selectedProjectURL?.path, seed.projectMode == projectMode {
            return saved
        }
        let sameFolder = seed?.projectPath != nil && seed?.projectPath == selectedProjectURL?.path
        let bookmark = agent && sameFolder
            ? (try? ScheduledTaskAccessConfiguration.decode(seed?.accessConfigurationData))?.bookmark : nil
        return try JSONEncoder().encode(ScheduledTaskAccessConfiguration.make(
            url: agent ? selectedProjectURL : nil,
            bookmark: bookmark,
            mode: agent ? projectMode : .chatOnly,
            workspaceAccess: ProjectAccessPolicy.workspaceMode(for: projectMode, preservingStrictReadsOn: thread),
            agent: agent, context: agent))
    }

    private func schedule() {
        do {
            var draft = ScheduledTaskDraft(
                title: title,
                instructions: instructions,
                firstRunAt: requestedFirstRun,
                recurrence: recurrence,
                destination: destination,
                creationCallID: nil,
                modelChoiceData: try modelChoiceData(),
                modelDisplayName: selectedModel?.name,
                accessConfigurationData: try accessConfigurationData(),
                requiresComputer: requiresComputer, mode: selectedMode, missedPolicy: missedPolicy,
                computerSelection: taskAppSelection, allowsSafariAccessDraft: safariAccessDraft,
                keepsComputerGrant: editing != nil && requiresComputer && keepsAppGrant
                    && taskAppSelection == nil && !safariAccessDraft,
                runSettings: try runSettings()
            )
            if canReviewSchedule, !hasCurrentReview {
                saveSchedule(draft, reviewIfNeeded: true)
                return
            }
            if let reviewedContract {
                guard hasCurrentReview else { throw ScheduledTaskError.reviewedInstructionsChanged }
                draft.reviewedContractData = try ScheduledTaskContractReview.encode(
                    reviewedContract, instructions: normalizedInstructions)
            }
            saveSchedule(draft)
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    private func saveSchedule(_ draft: ScheduledTaskDraft, reviewIfNeeded: Bool = false) {
        cancelSave()
        let request = UUID(), inputs = saveInputs
        saveRequestID = request
        saveRequestInputs = inputs
        errorMessage = nil
        let current: @MainActor () -> Bool = {
            isVisible && saveRequestID == request && saveInputs == inputs
        }
        saveTask = Task { @MainActor in
            defer {
                if saveRequestID == request {
                    saveTask = nil; saveRequestID = nil; saveRequestInputs = nil
                }
            }
            do {
                if reviewIfNeeded {
                    _ = try await coordinator.validated(draft, in: thread, editing: editing, isCurrent: current)
                    guard !Task.isCancelled, current() else { return }
                    beginReview(pendingSchedule: draft)
                } else {
                    if let editing {
                        try await coordinator.edit(editing, with: draft, isCurrent: current)
                    } else {
                        try await coordinator.create(draft, origin: .user, in: thread, isCurrent: current)
                    }
                    guard !Task.isCancelled, current() else { return }
                    // A model picked here is a pick like any other: the next new chat starts with it.
                    if !selectedModelID.isEmpty, selectedModelID != shownModelID {
                        library.rememberPick(selectedModelID, selectingNow: modelRouting?.canChangeLibrarySelection ?? false)
                    }
                    onScheduled()
                    dismiss()
                }
            } catch is CancellationError {
            } catch {
                guard !Task.isCancelled, current() else { return }
                errorMessage = error.localizedDescription
            }
        }
    }

    private func cancelSave() {
        saveTask?.cancel()
        saveTask = nil
        saveRequestID = nil
        saveRequestInputs = nil
    }

    private func deleteTask() {
        guard let editing else { return }
        cancelSave()
        do {
            try coordinator.delete(editing)
            dismiss()
        } catch { errorMessage = error.localizedDescription }
    }

    static func defaultFirstRun(now: Date = Date(), calendar: Calendar = .autoupdatingCurrent) -> Date {
        calendar.dateInterval(of: .hour, for: now)?.end ?? now.addingTimeInterval(60 * 60)
    }
}

/// The dialog's two columns, 1.12 to 1 as on the canvas. The right column
/// sets the height; the left one, with the instructions, fills it.
private struct ScheduleColumns: Layout {
    private func rightWidth(_ width: CGFloat) -> CGFloat { (width / 2.12).rounded() }

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        let width = proposal.width ?? ScheduleTaskSheet.width
        guard subviews.count == 2 else { return CGSize(width: width, height: 0) }
        let right = subviews[1].sizeThatFits(.init(width: rightWidth(width), height: nil))
        return CGSize(width: width, height: proposal.height.map { min($0, right.height) } ?? right.height)
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        guard subviews.count == 2 else { return }
        let right = rightWidth(bounds.width), left = bounds.width - right
        subviews[0].place(at: bounds.origin, anchor: .topLeading,
                          proposal: .init(width: left, height: bounds.height))
        subviews[1].place(at: CGPoint(x: bounds.minX + left, y: bounds.minY), anchor: .topLeading,
                          proposal: .init(width: right, height: bounds.height))
    }
}

/// The composer's six modes do not fit a segmented control: one well with
/// the chosen mode opens a menu where each mode has its one line.
struct ScheduledModePicker: View {
    @Binding var selection: ScheduledTaskMode
    let options: [LLMiniDialogSelect<ScheduledTaskMode>.Option]
    var label = String(localized: "Mode")
    var body: some View {
        LLMiniDialogSelect(label: label, selection: $selection, options: options)
            .accessibilityIdentifier("scheduleTask.mode")
    }
}

/// The Thinking well: the level and, where the model follows one, the
/// reasoning limit, chosen from one menu as from the composer's one control.
struct ScheduledThinkingSelect: View {
    let label: String
    let levels: [LLMiniDialogSelect<ReasoningStrength>.Option]
    @Binding var level: ReasoningStrength
    /// Empty where the model follows no limit.
    let limits: [LLMiniDialogSelect<Int>.Option]
    @Binding var limit: Int
    let limitHeading: String
    /// What a model without a control says instead: "Always on", "Unavailable".
    let unavailable: String

    @State private var presenter = LLMiniMenuPresenter()

    var body: some View {
        let value = Self.value(levels: levels, level: level, limits: limits, limit: limit)
        Button {
            presenter.present(Self.menuItems(levels: levels, level: level, limits: limits, limit: limit,
                                             limitHeading: limitHeading,
                                             chooseLevel: { level = $0 }, chooseLimit: { limit = $0 }))
        } label: {
            HStack(spacing: 8) {
                Text(value ?? unavailable)
                    .font(LLMiniDialogType.field)
                    .foregroundStyle(value == nil ? LLMiniUI.inkQuiet : LLMiniUI.ink)
                    .lineLimit(1)
                    .truncationMode(.tail)
                    .frame(maxWidth: .infinity, alignment: .leading)
                LLMiniDialogIcon(.chevrons, size: 11).foregroundStyle(LLMiniUI.inkQuiet)
            }
            .padding(.leading, 12)
            .padding(.trailing, 10)
            .frame(height: LLMiniDialog.controlHeight)
            .llminiDialogWell()
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .llminiMenuAnchor(presenter)
        .disabled(levels.isEmpty)
        .llminiUnavailable(levels.isEmpty)
        .accessibilityLabel(label)
        .accessibilityValue(value ?? unavailable)
    }

    /// "Medium · 4K"; the limit is named only while the model thinks. Nil
    /// when there is nothing to choose.
    static func value(levels: [LLMiniDialogSelect<ReasoningStrength>.Option], level: ReasoningStrength,
                      limits: [LLMiniDialogSelect<Int>.Option], limit: Int) -> String? {
        guard let chosen = levels.first(where: { $0.value == level }) ?? levels.first else { return nil }
        guard chosen.value != .none, let bound = limits.first(where: { $0.value == limit }) else { return chosen.title }
        return chosen.title + " · " + bound.title
    }

    /// The levels, then under a heading the limits.
    static func menuItems(levels: [LLMiniDialogSelect<ReasoningStrength>.Option], level: ReasoningStrength,
                          limits: [LLMiniDialogSelect<Int>.Option], limit: Int, limitHeading: String,
                          chooseLevel: @escaping @MainActor (ReasoningStrength) -> Void,
                          chooseLimit: @escaping @MainActor (Int) -> Void) -> [LLMiniMenuItem] {
        var items = LLMiniDialogSelect<ReasoningStrength>.menuItems(levels, selection: level, choose: chooseLevel)
        guard !limits.isEmpty else { return items }
        items.append(.separator)
        items.append(.init(title: limitHeading, isEnabled: false))
        items += LLMiniDialogSelect<Int>.menuItems(limits, selection: limit, choose: chooseLimit)
        return items
    }
}

@MainActor
extension ScheduledTaskRowPolicy {
    /// "Medium · 4K", "On", "Off": what a task sets for thinking. Nil when
    /// it leaves that to its chat, as a task saved before it could set it.
    static func thinking(of task: ScheduledTask, coordinator: ScheduledTaskCoordinator,
                         copy: ScheduledTaskCopy) -> String? {
        guard let settings = try? ScheduledTaskRunSettings.decode(task.runSettingsData),
              let strength = settings.thinkingStrength else { return nil }
        let mode = (try? task.executionMode()) ?? .chat
        let model = coordinator.model(for: task)
        // A frozen limit of a task saved before D3, else the level's own number.
        let frozen = settings.reasoningLimit.flatMap { $0 == ReasoningBudgetPolicy.automaticLimit ? nil : $0 }
        let number = frozen ?? (ScheduledThinkingPolicy.offersLimit(model: model, mode: mode)
            ? (strength.thoughtTokens ?? ReasoningBudgetPolicy.unlimited) : nil)
        return copy.thinking(strength, binary: ScheduledThinkingPolicy.isBinary(model: model, mode: mode), limit: number)
    }

    /// The grey line of facts of a task, for its row in the list and its
    /// card in a chat.
    static func facts(of task: ScheduledTask, coordinator: ScheduledTaskCoordinator, copy: ScheduledTaskCopy) -> String {
        let mode = (try? task.executionMode()) ?? .chat
        let access = try? ScheduledTaskAccessConfiguration.decode(task.accessConfigurationData)
        let settings = try? ScheduledTaskRunSettings.decode(task.runSettingsData)
        // A task saved before tasks named their model shows the one it would
        // run on now; nothing is written for it.
        let model = task.modelChoiceData == nil ? coordinator.model(for: task)?.name
            : (task.modelDisplayName
                ?? (try? ChatModelChoice.decode(task.modelChoiceData)).map {
                    URL(fileURLWithPath: $0.modelIdentifier).lastPathComponent
                }
                ?? copy("Selected model unavailable"))
        let place: String?
        switch mode {
        case .agent: place = access?.projectPath.map { URL(fileURLWithPath: $0).lastPathComponent }
        case .computer: place = (try? ScheduledComputerGrant.decode(task.computerGrantData))?.applicationName
        case .comparison:
            place = settings?.comparison.map {
                $0.secondName ?? URL(fileURLWithPath: $0.second.modelIdentifier).lastPathComponent
            }
        case .documents: place = settings?.documents.map { URL(fileURLWithPath: $0.path).lastPathComponent }
        case .chat, .council: place = nil
        }
        return facts(
            recurrence: task.recurrence, destination: task.destination, mode: mode, model: model, place: place,
            access: access.flatMap { ProjectAccessMode(rawValue: $0.projectAccess) },
            thinking: thinking(of: task, coordinator: coordinator, copy: copy), copy: copy)
    }
}

/// The tasks a chat is going to run, shown in it from the moment they exist:
/// the card a run's turn opens with, here with the time ahead. "Edit task"
/// opens that task.
struct ChatUpcomingScheduledTasks: View {
    let thread: ChatThread
    let coordinator: ScheduledTaskCoordinator
    /// A fixed moment for a rendered specimen; the cards otherwise follow the clock.
    var now: Date? = nil
    var edit: (@MainActor (UUID) -> Void)? = nil

    @Environment(\.scheduledTaskLanguage) private var language

    var body: some View {
        let tasks = coordinator.upcomingTasks(in: thread)
        if !tasks.isEmpty {
            if let now {
                cards(tasks, now: now)
            } else {
                TimelineView(.periodic(from: .now, by: 30)) { context in cards(tasks, now: context.date) }
            }
        }
    }

    private func cards(_ tasks: [ScheduledTask], now: Date) -> some View {
        let copy = ScheduledTaskCopy(language: language, calendar: coordinator.calendar)
        return VStack(alignment: .leading, spacing: 8) {
            ForEach(tasks, id: \.id) { task in
                FeedScheduledTaskCard(
                    task: Self.card(task, in: thread, coordinator: coordinator, now: now, copy: copy),
                    edit: task.thread == nil ? nil : edit.map { open in { open(task.id) } })
            }
        }
        .accessibilityIdentifier("chat.upcomingScheduledTasks")
    }

    /// The card of a task that has not started: when it runs, or what its
    /// due occurrence waits for.
    static func card(_ task: ScheduledTask, in thread: ChatThread, coordinator: ScheduledTaskCoordinator,
                     now: Date, copy: ScheduledTaskCopy) -> FeedScheduledTask {
        let waiting = task.runs.first { !$0.isDeleted && $0.status == .queued && $0.targetThreadID == thread.id }
        let hold = waiting.map { run -> String in
            let note = run.detail.map(ScheduledApprovalPark.displayed)
            return ScheduledTaskRowPolicy.text(ScheduledTaskRowPolicy.status(.init(
                state: .active, open: .init(status: .queued, hold: coordinator.hold(for: run), note: note))),
                now: now, copy: copy)
        }
        return FeedScheduledTask(
            title: task.title,
            started: ScheduledTaskSummary.chatCardTime(
                state: task.state, nextRunAt: task.nextRunAt, recurrence: task.recurrence, waiting: hold,
                now: now, copy: copy),
            instructions: task.instructions,
            facts: [ScheduledTaskRowPolicy.facts(of: task, coordinator: coordinator, copy: copy)])
    }
}


struct ScheduledMissedRunPicker: View {
    @Binding var selection: ScheduledTaskMissedPolicy
    let title: (ScheduledTaskMissedPolicy) -> String
    var body: some View {
        LLMiniDialogSelect(
            label: String(localized: "If the scheduled time is missed"), selection: $selection,
            options: ScheduledTaskMissedPolicy.allCases.map { .init(value: $0, title: title($0)) }
        )
        .accessibilityIdentifier("scheduleTask.missedPolicy")
    }
}


struct ScheduledAppPicker: View {
    @Binding var selection: String
    let apps: [ComputerAppChoice]
    var title = String(localized: "App")
    var placeholder = String(localized: "Choose an app…")
    /// The last item, for an app that is not in the list.
    var otherTitle = String(localized: "Other app…")
    /// Opens the Applications folder; nil leaves the list as it is.
    var chooseOther: (() -> Void)? = nil

    /// The value of the last item; it is an action and never the selection.
    static let otherValue = "llmmini.schedule.other-app"

    private var options: [LLMiniDialogSelect<String>.Option] {
        var options = apps.map { LLMiniDialogSelect<String>.Option(value: $0.bundleIdentifier, title: $0.applicationName) }
        if chooseOther != nil { options.append(.init(value: Self.otherValue, title: otherTitle)) }
        return options
    }

    var body: some View {
        LLMiniDialogSelect(
            label: title,
            selection: Binding(get: { selection }, set: { value in
                if value == Self.otherValue { chooseOther?() } else { selection = value }
            }),
            options: options,
            placeholder: placeholder
        )
        .accessibilityIdentifier("scheduleTask.app")
    }
}
