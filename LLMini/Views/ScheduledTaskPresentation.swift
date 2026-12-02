import Foundation
import SwiftUI

/// The language and calendar scheduled-task text is written in. The app uses
/// its interface language; a test may name another one to read a translation.
struct ScheduledTaskCopy {
    /// Nil is the interface language.
    var language: Locale?
    var calendar: Calendar

    static var current: ScheduledTaskCopy { .init(language: nil, calendar: .autoupdatingCurrent) }

    var locale: Locale { language ?? .autoupdatingCurrent }

    func callAsFunction(_ resource: LocalizedStringResource) -> String {
        guard let language else { return String(localized: resource) }
        // A named language reads that language's own table.
        guard let table = Self.table(for: language) else {
            var resource = resource
            resource.locale = language
            return String(localized: resource)
        }
        return String(localized: resource.defaultValue, bundle: table, locale: language)
    }

    private static func table(for language: Locale) -> Bundle? {
        let identifier = language.identifier.replacingOccurrences(of: "_", with: "-")
        let names = [identifier, language.language.languageCode?.identifier].compactMap { $0 }
        return names.lazy.compactMap { Bundle.main.url(forResource: $0, withExtension: "lproj") }
            .compactMap(Bundle.init(url:)).first
    }

    private var style: Date.FormatStyle {
        Date.FormatStyle(locale: locale, calendar: calendar, timeZone: calendar.timeZone)
    }

    /// "4:00 AM". The system's narrow space before AM and PM reads as no
    /// space at these sizes, so it is a no-break space of normal width.
    func time(_ date: Date) -> String {
        date.formatted(Date.FormatStyle(date: .omitted, time: .shortened, locale: locale,
                                        calendar: calendar, timeZone: calendar.timeZone))
            .replacingOccurrences(of: "\u{202F}", with: "\u{00A0}")
    }

    /// "Sat, Nov 21"
    func shortDate(_ date: Date) -> String {
        date.formatted(style.weekday(.abbreviated).month(.abbreviated).day())
    }

    /// "Saturday, November 21", for VoiceOver.
    func longDate(_ date: Date) -> String {
        date.formatted(style.weekday(.wide).month(.wide).day())
    }

    /// "Saturday"
    func weekday(_ date: Date) -> String {
        date.formatted(style.weekday(.wide))
    }

    /// "Today", "Tomorrow", "Yesterday", else "Sat, Nov 21".
    func day(_ date: Date, now: Date) -> String {
        if calendar.isDate(date, inSameDayAs: now) { return self("Today") }
        if let tomorrow = calendar.date(byAdding: .day, value: 1, to: now),
           calendar.isDate(date, inSameDayAs: tomorrow) { return self("Tomorrow") }
        if let yesterday = calendar.date(byAdding: .day, value: -1, to: now),
           calendar.isDate(date, inSameDayAs: yesterday) { return self("Yesterday") }
        return shortDate(date)
    }

    /// "20 min", "4 h 40 min", "2 d 3 h"; never less than a minute.
    func duration(_ seconds: TimeInterval) -> String {
        let minutes = max(1, Int((abs(seconds) / 60).rounded()))
        if minutes < 60 { return self("\(minutes) min") }
        if minutes < 24 * 60 {
            let hours = minutes / 60, rest = minutes % 60
            return rest == 0 ? self("\(hours) h") : self("\(hours) h \(rest) min")
        }
        let days = minutes / (24 * 60), hours = (minutes % (24 * 60)) / 60
        return hours == 0 ? self("\(days) d") : self("\(days) d \(hours) h")
    }

    /// "in 4 h 40 min"
    func until(_ date: Date, now: Date) -> String {
        self("in \(duration(date.timeIntervalSince(now)))")
    }

    func title(_ recurrence: ScheduledTaskRecurrence) -> String {
        switch recurrence {
        case .once: self("Once")
        case .hourly: self("Every hour")
        case .daily: self("Every day")
        case .weekdays: self("Every weekday")
        case .weekly: self("Every week")
        }
    }

    func title(_ destination: ScheduledTaskDestination) -> String {
        switch destination {
        case .thisChat: self("This chat")
        case .newChat: self("New chat each time")
        }
    }

    func title(_ mode: ScheduledTaskMode) -> String {
        switch mode {
        case .chat: self("Chat")
        case .agent: self("Agent")
        case .computer: self("Computer")
        case .council: self("Council")
        case .comparison: self("Compare")
        case .documents: self("Documents")
        }
    }

    /// The one line the composer's mode menu says under each mode.
    func detail(_ mode: ScheduledTaskMode) -> String {
        switch mode {
        case .chat: self("Answer without tools.")
        case .agent: self("Work in a project folder.")
        case .computer: self("Read and control an allowed app.")
        case .council: self("Expert drafts, Critic reviews, Chair answers.")
        case .comparison: self("Compare answers from two local models.")
        case .documents: self("Ask about files in chosen folders.")
        }
    }

    func title(_ strength: ReasoningStrength) -> String {
        switch strength {
        case .none: self("Off")
        case .minimal: self("Minimal")
        case .low: self("Low")
        case .medium: self("Medium")
        case .high: self("High")
        case .xhigh: self("Extra High")
        }
    }

    /// "Automatic", "4K", "No limit": the composer's names of a reasoning limit.
    func title(reasoningLimit value: Int) -> String {
        if value == ReasoningBudgetPolicy.automaticLimit { return self("Automatic") }
        if value == ReasoningBudgetPolicy.unlimited { return self("No limit") }
        return ReasoningBudgetPolicy.limitTitle(value)
    }

    /// "Auto · 128K" for the window the model loads with, else "32K": the
    /// numbers read as the composer's context meter writes them.
    func title(contextCap value: Int, automatic: Int?) -> String {
        guard value > 0 else {
            return automatic.map { self("Auto · \(ContextMeterPresentation.compact($0))") } ?? self("Auto")
        }
        return ContextMeterPresentation.compact(value)
    }

    /// "Medium · 4K", "On", "Off". The limit is named only while the model
    /// thinks and only when it is not left to the model's own levels.
    func thinking(_ strength: ReasoningStrength, binary: Bool, limit: Int?) -> String {
        let level = binary ? (strength == .none ? self("Off") : self("On")) : title(strength)
        guard strength != .none, let limit, limit != ReasoningBudgetPolicy.automaticLimit else { return level }
        return level + " · " + title(reasoningLimit: limit)
    }

    func title(_ policy: ScheduledTaskMissedPolicy) -> String {
        switch policy {
        case .runWhenOpen: self("Run when LLMmini opens")
        case .skip: self("Skip missed run")
        }
    }

    func title(_ access: ProjectAccessMode) -> String {
        switch access {
        case .chatOnly: self("Chat only")
        case .askBeforeChanges: self("Ask")
        case .allowFileEdits: self("Project folder")
        case .allowCommands: self("Full access")
        }
    }

    func title(_ status: ScheduledTaskRunStatus) -> String {
        switch status {
        case .queued: self("Waiting to start")
        case .running: self("Running")
        case .waitingForApproval: self("Waiting for approval")
        case .paused: self("Paused in its chat")
        case .completed: self("Completed")
        case .incomplete: self("Incomplete")
        case .failed: self("Failed")
        case .cancelled: self("Cancelled")
        case .skipped: self("Skipped")
        case .missed: self("Missed")
        }
    }
}

private struct ScheduledTaskLanguageKey: EnvironmentKey {
    static let defaultValue: Locale? = nil
}

extension EnvironmentValues {
    /// The language scheduled-task screens are written in; nil is the
    /// interface language.
    var scheduledTaskLanguage: Locale? {
        get { self[ScheduledTaskLanguageKey.self] }
        set { self[ScheduledTaskLanguageKey.self] = newValue }
    }
}

// MARK: - List rows

/// Where a run stands in its plan: the step it is at, of all steps.
struct ScheduledTaskPlanPosition: Equatable {
    let step: Int
    let total: Int

    /// The running step, else the first one that is not done. Nil without a
    /// plan, and nil when every step is done.
    init?(_ tasks: [AgentRuntime.TaskItem]) {
        guard !tasks.isEmpty,
              let index = tasks.firstIndex(where: { $0.status == .running })
                ?? tasks.firstIndex(where: { $0.status != .done }) else { return nil }
        step = index + 1
        total = tasks.count
    }

    init(step: Int, total: Int) {
        self.step = step
        self.total = total
    }
}

/// The one state a row shows, from the task and its newest occurrence.
enum ScheduledTaskRowStatus: Equatable {
    case running(ScheduledTaskPlanPosition?, startedAt: Date?)
    case waitingForApproval
    /// Due, and still in its chat's queue.
    case held(ScheduledTaskHold)
    /// Due and waiting for a reason only the scheduler's own note states.
    case waiting(String)
    case pausedInChat
    /// Paused by the scheduler while it waited for an approval.
    case pausedForApproval
    case paused
    case upcoming(Date)
    case needsAppAccess
    /// `started` is false when the run never reached its chat;
    /// `needsLoadConfirmation` when the memory policy refused its model.
    case failed(ScheduledTaskPlanPosition?, started: Bool, needsLoadConfirmation: Bool = false)
    case cancelled(removedFromQueue: Bool)
    /// Skipped before it reached its chat, with what the scheduler noted.
    case skipped(note: String?)
    case ended(ScheduledTaskRunStatus)
    case scheduleEnded
}

enum ScheduledTaskRowMark: Equatable { case plain, working, waitingForUser, paused, failed }

enum ScheduledTaskRowAction: Equatable { case openChat, runNow, resume }

/// What a row needs to know about the task, as plain values.
struct ScheduledTaskRowFacts: Equatable {
    struct Run: Equatable {
        var status: ScheduledTaskRunStatus
        /// When its chat admitted it.
        var startedAt: Date?
        var plan: ScheduledTaskPlanPosition?
        var hold: ScheduledTaskHold = .notHeld
        /// False when the occurrence never became a run in a chat.
        var reachedChat = false
        /// False when the chat it was placed in is gone.
        var chatExists = true
        /// The run never started because loading its model needs "Load anyway".
        var neededLoadConfirmation = false
        /// What the scheduler noted about the occurrence, as it is shown.
        var note: String?
        /// The scheduler paused it while it waited for an approval.
        var parkedForApproval = false
    }

    var state: ScheduledTaskState
    var nextRunAt: Date?
    var needsAppAccess = false
    /// The occurrence that is waiting, running or paused in its chat.
    var open: Run?
    /// The newest occurrence.
    var latest: Run?
}

enum ScheduledTaskRowPolicy {
    static func status(_ facts: ScheduledTaskRowFacts) -> ScheduledTaskRowStatus {
        if let open = facts.open {
            switch open.status {
            case .running: return .running(open.plan, startedAt: open.startedAt)
            case .waitingForApproval: return .waitingForApproval
            case .queued:
                // Without a known cause the scheduler's own note is the reason.
                if open.hold == .notHeld, let note = open.note, !note.isEmpty { return .waiting(note) }
                return .held(open.hold)
            case .paused: return open.parkedForApproval ? .pausedForApproval : .pausedInChat
            default: break
            }
        }
        if facts.state == .paused { return .paused }
        // A task with a time ahead says that time, also after a run that was
        // stopped or failed: `lastOutcome` keeps that run on the row.
        if facts.state == .active, let next = facts.nextRunAt {
            return facts.needsAppAccess ? .needsAppAccess : .upcoming(next)
        }
        // A task that ended shows what became of its last run.
        if let latest = facts.latest {
            switch latest.status {
            case .failed:
                return .failed(latest.reachedChat ? latest.plan : nil, started: latest.reachedChat,
                               needsLoadConfirmation: !latest.reachedChat && latest.neededLoadConfirmation)
            case .cancelled:
                return .cancelled(removedFromQueue: !latest.reachedChat && latest.chatExists)
            case .skipped:
                return .skipped(note: latest.note)
            case .incomplete, .missed:
                return .ended(latest.status)
            case .completed where facts.state != .active:
                return .ended(.completed)
            default: break
            }
        }
        switch facts.state {
        case .active:
            if facts.needsAppAccess { return .needsAppAccess }
            return facts.nextRunAt.map { .upcoming($0) } ?? .scheduleEnded
        case .paused: return .paused
        case .finished, .missed: return facts.state == .missed ? .ended(.missed) : .scheduleEnded
        }
    }

    /// What became of the last run, for a task that is planned again: shown
    /// after its state, so a stopped or failed run is not lost from the row.
    /// Nil while a run is open, when the last run completed, and for a task
    /// that ended (its state already is that outcome).
    static func lastOutcome(_ facts: ScheduledTaskRowFacts) -> ScheduledTaskRowStatus? {
        guard facts.open == nil, facts.state == .active || facts.state == .paused, facts.nextRunAt != nil,
              let latest = facts.latest else { return nil }
        switch latest.status {
        case .failed:
            return .failed(latest.reachedChat ? latest.plan : nil, started: latest.reachedChat,
                           needsLoadConfirmation: !latest.reachedChat && latest.neededLoadConfirmation)
        case .cancelled:
            return .cancelled(removedFromQueue: !latest.reachedChat && latest.chatExists)
        case .skipped:
            // A skipped run keeps its reason: "last run: Skipped · Needs app
            // access" is what the user has to act on before the next time.
            return .skipped(note: latest.note)
        case .incomplete, .missed:
            return .ended(latest.status)
        default:
            return nil
        }
    }

    /// "last run: Cancelled", "last run: Failed at step 8 of 12". It stands
    /// after the state, so it is the short form of what the row of an ended
    /// task says; the run's history has the rest.
    static func lastOutcomeText(_ outcome: ScheduledTaskRowStatus, now: Date, copy: ScheduledTaskCopy) -> String {
        let short: String
        switch outcome {
        case .cancelled: short = copy("Cancelled")
        case .ended(let status): short = copy.title(status)
        case .failed(_, let started, _) where !started: short = copy("Failed to start")
        default: short = text(outcome, now: now, copy: copy)
        }
        return copy("last run: \(short)")
    }

    static func mark(_ status: ScheduledTaskRowStatus) -> ScheduledTaskRowMark {
        switch status {
        case .running: .working
        case .waitingForApproval, .pausedForApproval: .waitingForUser
        case .paused: .paused
        case .failed: .failed
        default: .plain
        }
    }

    /// The row's main button. An occurrence that waits or runs is in a chat,
    /// so the chat is where to look; a task that is only planned can run now.
    static func action(_ status: ScheduledTaskRowStatus, state: ScheduledTaskState) -> ScheduledTaskRowAction {
        switch status {
        case .running, .waitingForApproval, .held, .waiting, .pausedInChat, .pausedForApproval: .openChat
        case .paused: .resume
        case .failed(_, let started, _): started ? .openChat : .runNow
        case .ended(let outcome):
            (outcome == .completed || outcome == .incomplete) && state != .active ? .openChat : .runNow
        case .upcoming, .needsAppAccess, .cancelled, .skipped, .scheduleEnded: .runNow
        }
    }

    static func text(_ status: ScheduledTaskRowStatus, now: Date, copy: ScheduledTaskCopy) -> String {
        switch status {
        case .running(let position, let startedAt):
            var parts = [copy("Running")]
            if let position { parts.append(copy("step \(position.step) of \(position.total)")) }
            if let startedAt { parts.append(copy.duration(now.timeIntervalSince(startedAt))) }
            return parts.joined(separator: " · ")
        case .waitingForApproval:
            return copy("Waiting for approval")
        case .held(let hold):
            return text(hold, copy: copy)
        case .waiting(let note):
            return note
        case .pausedInChat:
            return copy("Paused in its chat")
        case .pausedForApproval:
            return copy("Paused · needs your approval in its chat")
        case .paused:
            return copy("Paused")
        case .upcoming(let date):
            return date > now ? copy.until(date, now: now) : copy("Waiting to start")
        case .needsAppAccess:
            return copy("Needs app access")
        case .failed(let position, let started, let needsLoadConfirmation):
            guard started else {
                return needsLoadConfirmation
                    ? copy("Failed to start · the model needs your confirmation to load") : copy("Failed to start")
            }
            guard let position else { return copy("Failed") }
            return copy("Failed at step \(position.step) of \(position.total)")
        case .cancelled(let removedFromQueue):
            return removedFromQueue ? copy("Cancelled · removed from the queue") : copy("Cancelled")
        case .skipped(let note):
            // The row says why in a few words; the whole note is its tooltip
            // and stands on the card in the task's chat.
            switch ScheduledRunRefusal.classify(note) {
            case .appChanged, .appAccessMissing:
                return copy.title(.skipped) + " · " + copy("Needs app access")
            case .permissions, .other:
                guard let reason = note.flatMap(ScheduledRunRefusal.firstSentence) else { return copy.title(.skipped) }
                // The scheduler's own notes already begin with the word.
                if reason.hasPrefix("Skipped") || reason.hasPrefix(copy.title(.skipped)) { return reason }
                return copy.title(.skipped) + " · " + reason
            }
        case .ended(let outcome):
            return outcome == .missed
                ? copy("Missed · LLMmini was closed or the Mac was asleep") : copy.title(outcome)
        case .scheduleEnded:
            return copy("Schedule ended")
        }
    }

    /// Why a due occurrence has not started, in one line.
    static func text(_ hold: ScheduledTaskHold, copy: ScheduledTaskCopy) -> String {
        switch hold {
        case .working(let chat, let isOwnChat):
            if isOwnChat { return copy("Waiting · this chat is still working") }
            guard let chat, !chat.isEmpty else { return copy("Waiting · another chat is working") }
            return copy("Waiting · another chat is working (\(chat))")
        case .approval(let chat):
            guard let chat, !chat.isEmpty else { return copy("Waiting · an approval is pending") }
            return copy("Waiting · an approval is pending (\(chat))")
        case .modelBusy:
            return copy("Waiting · a model is loading")
        case .loading(let model):
            return copy("Loading \(model)…")
        case .loadConfirmation(let model):
            return copy("Waiting · \(model) needs your confirmation to load")
        case .modelUnavailable:
            return copy("Waiting · its model is unavailable")
        case .folderDenied:
            return copy("Waiting · macOS denied access to the folder")
        case .retrying:
            return copy("Waiting · could not start, trying again")
        case .notHeld:
            return copy("Waiting to start")
        }
    }

    /// The day under the time: the day of a one-time task, the repeat of the
    /// others.
    static func dayLine(recurrence: ScheduledTaskRecurrence, date: Date, now: Date,
                        copy: ScheduledTaskCopy) -> String {
        switch recurrence {
        case .once: copy.day(date, now: now)
        case .weekdays: copy("Weekdays")
        case .hourly, .daily, .weekly: copy.title(recurrence)
        }
    }

    /// The grey line of facts: repeat, where, mode, model, folder or app,
    /// and the access when it is wider than asking.
    static func facts(recurrence: ScheduledTaskRecurrence, destination: ScheduledTaskDestination,
                      mode: ScheduledTaskMode, model: String?, place: String?,
                      access: ProjectAccessMode?, thinking: String? = nil, copy: ScheduledTaskCopy) -> String {
        var parts: [String] = []
        // A repeating task says its repeat under the time.
        if recurrence == .once { parts.append(copy.title(recurrence)) }
        parts.append(copy.title(destination))
        parts.append(copy.title(mode))
        parts.append(model ?? copy("Chat model at run time"))
        if let thinking, !thinking.isEmpty { parts.append(copy("Thinking: \(thinking)")) }
        if let place, !place.isEmpty { parts.append(place) }
        if mode == .agent, let access, access.isElevated { parts.append(copy.title(access)) }
        return parts.joined(separator: " · ")
    }

    /// The facts on the card of a run in its chat, as the list states them:
    /// "Once · Computer · Agents-A1-4bit · Safari".
    static func cardFacts(recurrence: ScheduledTaskRecurrence?, mode: ScheduledTaskMode, model: String?,
                          folder: String?, app: String?, copy: ScheduledTaskCopy = .current) -> [String] {
        let place: String?
        switch mode {
        case .chat, .council, .comparison, .documents: place = nil
        case .agent: place = folder
        case .computer: place = app
        }
        let parts: [String?] = [recurrence.map { copy.title($0) }, copy.title(mode), model, place]
        return parts.compactMap { $0 }.filter { !$0.isEmpty }
    }

    /// "4 tasks · 1 running · 1 waiting"
    static func count(tasks: Int, running: Int, waiting: Int, copy: ScheduledTaskCopy) -> String {
        var parts = [copy("\(tasks) tasks")]
        if running > 0 { parts.append(copy("\(running) running")) }
        if waiting > 0 { parts.append(copy("\(waiting) waiting")) }
        return parts.joined(separator: " · ")
    }
}

// MARK: - An occurrence that never started

/// Why an occurrence was refused before it reached its chat, read back from
/// the note saved with it. The note is the sentence the user was shown, so it
/// is recognised by its fixed words around the app's name, in the language
/// shown now; a note saved in another language is simply not recognised.
enum ScheduledRunRefusal: Equatable {
    /// The app is no longer the one that was allowed.
    case appChanged
    /// The task has no app access it can use.
    case appAccessMissing
    /// LLMmini lacks Accessibility or Screen Recording.
    case permissions
    case other

    static func classify(_ note: String?) -> ScheduledRunRefusal {
        guard let note, !note.isEmpty else { return .other }
        typealias Reason = AgentRuntime.ComputerRecoveryReason
        if says(note, { ScheduledTaskError.computerAppChanged($0).localizedDescription })
            || note.contains(Reason.scheduledApplicationChanged.message) { return .appChanged }
        let missing = [ScheduledTaskError.computerAccessMissing.localizedDescription,
                       ScheduledTaskError.needsTaskAppAccess.localizedDescription,
                       Reason.scheduledAccessEnded.message, Reason.applicationAccessChanged.message]
        if missing.contains(where: { note.contains($0) }) { return .appAccessMissing }
        let permissions = ComputerAppAccessError.permissionRequired.textsInEveryLanguage
            + [Reason.applicationPermissionRequired.message, Reason.permissionRequired.message]
        if permissions.contains(where: { note.contains($0) }) { return .permissions }
        return .other
    }

    /// True for a message about an app's access or about Computer use, which
    /// is not a message about the saved chats.
    static func isAboutComputer(_ message: String) -> Bool {
        if classify(message) != .other { return true }
        typealias Reason = AgentRuntime.ComputerRecoveryReason
        let sentences = Reason.allCases.map(\.message)
            + ComputerAppAccessError.allCases.flatMap(\.textsInEveryLanguage)
            + [ScheduledTaskError.computerNeedsSameChat.localizedDescription,
               "Resume requires the same application access."]
        return sentences.contains { message.contains($0) }
    }

    private static func says(_ note: String, _ sentence: (String) -> String) -> Bool {
        let marker = "\u{1F}"
        let fixed = sentence(marker).components(separatedBy: marker)
            .map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }
        return !fixed.isEmpty && fixed.allSatisfy { note.contains($0) }
    }

    /// The first sentence of a note, for a line that has room for one.
    static func firstSentence(_ note: String) -> String? {
        let line = note.split(whereSeparator: \.isNewline).first.map(String.init) ?? ""
        var sentence = ""
        for character in line {
            sentence.append(character)
            if ".。!?".contains(character), sentence.count > 12 { break }
        }
        let trimmed = sentence.trimmingCharacters(in: .whitespaces)
        return trimmed.isEmpty ? nil : trimmed
    }
}

/// An occurrence that was skipped or could not start never becomes a message
/// in its chat. The chat shows this in its place: what happened, why, and
/// what fixes it.
struct ScheduledTaskNotice: Equatable, Identifiable {
    enum Action: Equatable {
        /// "Allow Safari for this task".
        case allowApp(String)
        case runNow
        case editTask
    }

    struct Facts: Equatable {
        var runID: UUID
        var taskID: UUID
        var title: String
        var status: ScheduledTaskRunStatus
        /// False when the occurrence never became a run in a chat.
        var reachedChat: Bool
        var scheduledFor: Date
        /// What the scheduler noted, as it is shown.
        var note: String?
        var mode: ScheduledTaskMode
        /// The app the task names, allowed or not.
        var appName: String?
        /// The task's app access now; nil without access.
        var grantRevision: UUID?
        /// The app access the refused occurrence was checked with.
        var refusedGrantRevision: UUID?
        /// Another occurrence of the task waits, runs or is paused in its chat.
        var hasOpenRun = false
    }

    let id: UUID
    let taskID: UUID
    let title: String
    /// "Skipped · Today, 6:40 PM"
    let caption: String
    let reason: String
    /// What fixes it, first.
    let actions: [Action]

    static func make(_ facts: Facts, now: Date, copy: ScheduledTaskCopy) -> ScheduledTaskNotice? {
        guard !facts.reachedChat, !facts.hasOpenRun, facts.status == .skipped || facts.status == .failed else { return nil }
        let outcome = facts.status == .skipped ? copy.title(.skipped) : copy("Failed to start")
        let caption = outcome + " · " + copy.day(facts.scheduledFor, now: now) + ", " + copy.time(facts.scheduledFor)
        let refusal = ScheduledRunRefusal.classify(facts.note)
        let aboutAccess = facts.mode == .computer
            && (refusal == .appChanged || refusal == .appAccessMissing || facts.grantRevision == nil)
        var reason = facts.note.flatMap { $0.isEmpty ? nil : $0 } ?? outcome
        var actions: [Action] = [.editTask]
        if aboutAccess, let app = facts.appName, !app.isEmpty {
            if let current = facts.grantRevision, current != facts.refusedGrantRevision {
                // Allowed again since that occurrence: what is left is to run it.
                reason = copy("Allowed for this task: \(app)")
                actions = [.runNow, .editTask]
            } else {
                actions = [.allowApp(app), .editTask]
            }
        }
        return .init(id: facts.runID, taskID: facts.taskID, title: facts.title, caption: caption,
                     reason: reason, actions: actions)
    }

    /// The newest occurrence of a task, as the notice reads it.
    @MainActor static func facts(of task: ScheduledTask, appName: String?) -> Facts? {
        guard !task.isDeleted, let run = task.sortedRuns.first, !run.isDeleted else { return nil }
        let grant = try? ScheduledComputerGrant.decode(task.computerGrantData)
        return Facts(runID: run.id, taskID: task.id, title: task.title, status: run.status,
                     reachedChat: run.agentRunID != nil, scheduledFor: run.scheduledFor,
                     note: run.detail.map(UnattendedApprovalDecline.displayed),
                     mode: (try? task.executionMode()) ?? .chat,
                     appName: grant?.applicationName ?? appName,
                     grantRevision: grant?.revision, refusedGrantRevision: run.computerGrantRevision,
                     hasOpenRun: task.inProgressRun != nil || task.sortedRuns.contains { $0.status == .paused })
    }
}

// MARK: - The dialog's app access

/// What an app permission given in the dialog stands for: the app, how it is
/// read, and the chat. The model, the time, the title and the instructions
/// are not part of it, so changing them keeps the permission; Save checks the
/// chosen model against the Computer mode on its own.
struct ScheduledAppPermissionScope: Equatable {
    var appID: String
    var observationMode: ComputerAppObservationMode
    var taskMode: ScheduledTaskMode
    var chat: ChatRuntimeIdentity
}

/// What the dialog's app rows say and offer.
enum ScheduledAppAccessState: Equatable {
    case noApp
    case needsAccess(app: String)
    case allowed(app: String)

    static func make(appName: String?, isAllowed: Bool) -> ScheduledAppAccessState {
        guard let appName, !appName.isEmpty else { return .noApp }
        return isAllowed ? .allowed(app: appName) : .needsAccess(app: appName)
    }

    /// The app is named on the button only while it still needs allowing.
    var allowButtonApp: String? {
        if case .needsAccess(let app) = self { return app }
        return nil
    }

    func hint(copy: ScheduledTaskCopy) -> String {
        switch self {
        case .noApp: copy("Choose an app and allow it for this task before scheduling.")
        case .needsAccess: copy("Needs app access")
        case .allowed(let app): copy("Allowed for this task: \(app)")
        }
    }
}

// MARK: - The dialog's sentence

/// What the dialog's last lines say: one sentence of what will happen and
/// when, and the conditions under it.
struct ScheduledTaskSummary: Equatable {
    struct Input: Equatable {
        /// The first occurrence as chosen, to the minute.
        var firstRun: Date
        var recurrence: ScheduledTaskRecurrence
        var destination: ScheduledTaskDestination
        var mode: ScheduledTaskMode
        /// Nil follows the chat's model.
        var modelName: String?
        var folderName: String?
        var access: ProjectAccessMode = .askBeforeChanges
        var appName: String?
        /// The second model of a comparison.
        var secondModelName: String?
        /// "Medium · 4K", "On", "Off"; nil when the task leaves it to the chat.
        var thinking: String?
        var missedPolicy: ScheduledTaskMissedPolicy = .runWhenOpen
        var keepsMacAwake = true
        /// An edited task that is paused.
        var isPaused = false
        /// The task has a run in its history: a new time runs it again.
        var hasRun = true
    }

    let sentence: String
    /// The part of the sentence that says when; the dialog sets it in bold.
    let emphasis: String
    /// The conditions, in the quiet line under the sentence.
    let note: String

    static func make(_ input: Input, now: Date, copy: ScheduledTaskCopy) -> ScheduledTaskSummary {
        // The same tolerance the scheduler accepts a time with.
        guard input.firstRun >= now.addingTimeInterval(-ScheduledTaskLimits.pastTolerance) else {
            return .init(sentence: input.hasRun
                             ? copy("This time has passed. Choose a later time to run the task again.")
                             : copy("This time has passed. Choose a later time."),
                         emphasis: "", note: "")
        }
        let moment = Self.when(input, now: now, copy: copy)
        let place = input.destination == .thisChat ? copy("in this chat") : copy("in a new chat each time")
        let manner = input.thinking.map { copy("\(Self.how(input, copy: copy)), thinking: \($0)") }
            ?? Self.how(input, copy: copy)
        let sentence: String
        if input.isPaused {
            sentence = copy("Paused. After Resume it runs \(moment), \(place): \(manner).")
        } else {
            let relative = copy.until(input.firstRun, now: now)
            sentence = input.recurrence == .once
                ? copy("Runs \(moment), \(relative), \(place): \(manner).")
                : copy("Runs \(moment), next \(relative), \(place): \(manner).")
        }
        // In some languages the sentence opens with its time, which then
        // takes the capital letter.
        func capitalized(_ text: String) -> String {
            text.prefix(1).uppercased(with: copy.locale) + text.dropFirst()
        }
        return .init(sentence: capitalized(sentence),
                     emphasis: sentence.hasPrefix(moment) ? capitalized(moment) : moment,
                     note: Self.note(input, now: now, copy: copy))
    }

    private static func when(_ input: Input, now: Date, copy: ScheduledTaskCopy) -> String {
        when(input.firstRun, recurrence: input.recurrence, now: now, copy: copy)
    }

    /// "today at 4:00 AM", "every day at 11:00 PM".
    static func when(_ date: Date, recurrence: ScheduledTaskRecurrence, now: Date, copy: ScheduledTaskCopy) -> String {
        let time = copy.time(date), calendar = copy.calendar
        switch recurrence {
        case .once:
            if calendar.isDate(date, inSameDayAs: now) { return copy("today at \(time)") }
            if let tomorrow = calendar.date(byAdding: .day, value: 1, to: now),
               calendar.isDate(date, inSameDayAs: tomorrow) { return copy("tomorrow at \(time)") }
            return copy("\(copy.shortDate(date)) at \(time)")
        case .hourly: return copy("every hour")
        case .daily: return copy("every day at \(time)")
        case .weekdays: return copy("every weekday at \(time)")
        case .weekly: return copy("every week on \(copy.weekday(date)) at \(time)")
        }
    }

    /// What a chat's card says after "Scheduled task" before the task has
    /// started: what its due occurrence waits for, that it is paused, or
    /// when it runs. Nil when nothing is ahead.
    static func chatCardTime(state: ScheduledTaskState, nextRunAt: Date?, recurrence: ScheduledTaskRecurrence,
                             waiting: String?, now: Date, copy: ScheduledTaskCopy) -> String? {
        if let waiting, !waiting.isEmpty { return waiting }
        guard let next = nextRunAt, state == .active || state == .paused else { return nil }
        let time = when(next, recurrence: recurrence, now: now, copy: copy)
        return state == .paused ? copy("Paused") + " · " + time : time
    }

    private static func how(_ input: Input, copy: ScheduledTaskCopy) -> String {
        let mode = copy.title(input.mode)
        let base = input.modelName.map { copy("\(mode) mode with \($0)") }
            ?? copy("\(mode) mode with the chat's model")
        switch input.mode {
        case .chat:
            return base
        case .agent:
            guard let folder = input.folderName, !folder.isEmpty else { return base }
            switch input.access {
            case .allowCommands: return copy("\(base), full access to \(folder)")
            case .allowFileEdits: return copy("\(base), works freely in \(folder)")
            case .askBeforeChanges, .chatOnly: return copy("\(base), asks before changes in \(folder)")
            }
        case .computer:
            guard let app = input.appName, !app.isEmpty else { return base }
            return copy("\(base), using \(app)")
        case .council:
            return base
        case .comparison:
            guard let second = input.secondModelName, !second.isEmpty else { return base }
            return copy("\(base) and \(second)")
        case .documents:
            guard let folder = input.folderName, !folder.isEmpty else { return base }
            return copy("\(base), answers from \(folder)")
        }
    }

    private static func note(_ input: Input, now: Date, copy: ScheduledTaskCopy) -> String {
        var sentences = [copy("LLMmini has to be open.")]
        if input.missedPolicy == .skip { sentences.append(copy("A missed run is skipped.")) }
        if input.keepsMacAwake, !input.isPaused {
            // The Mac is kept awake for work due within the power horizon.
            sentences.append(input.firstRun.timeIntervalSince(now) <= awakeHorizon
                ? copy("This Mac stays awake until then.")
                : copy("This Mac stays awake for the last 24 hours before it."))
        }
        // Only Agent and Computer act, so only they can ask.
        if input.mode == .agent || input.mode == .computer { sentences.append(copy("Approvals still wait in the chat.")) }
        // Sentences that end in an ideographic full stop follow each other
        // without a space.
        return sentences.dropFirst().reduce(sentences[0]) { $0 + ($0.hasSuffix("。") ? "" : " ") + $1 }
    }

    /// `ScheduledTaskCoordinator.powerHorizon`: power is held only for work
    /// due within a day.
    static let awakeHorizon: TimeInterval = 24 * 60 * 60
}

// MARK: - The dialog's starting values

/// What the dialog opens with for an existing task or a copy of one.
@MainActor
struct ScheduledTaskFormSeed {
    var title: String
    var instructions: String
    var firstRun: Date
    var recurrence: ScheduledTaskRecurrence
    var destination: ScheduledTaskDestination
    var mode: ScheduledTaskMode
    var missedPolicy: ScheduledTaskMissedPolicy
    /// Empty follows the chat's model.
    var modelIdentifier: String
    /// The task's own saved choice; an edit that keeps the model keeps it.
    var modelChoiceData: Data?
    var projectPath: String?
    var projectMode: ProjectAccessMode
    /// The task's own saved folder and access, kept while both stay.
    var accessConfigurationData: Data?
    var appBundleIdentifier: String
    var observationMode: ComputerAppObservationMode
    /// The app the task is already allowed to use, by name.
    var allowedAppName: String?
    var wantsSafariDraft: Bool
    var reviewedContract: AgentTaskContract?
    /// Thinking, its limit, the context cap and the mode's configuration;
    /// nil for a task saved before it could set them.
    var runSettings: ScheduledTaskRunSettings? = nil

    static func editing(_ task: ScheduledTask) -> ScheduledTaskFormSeed {
        let mode = (try? task.executionMode()) ?? .chat
        let access = try? ScheduledTaskAccessConfiguration.decode(task.accessConfigurationData)
        let grant = try? ScheduledComputerGrant.decode(task.computerGrantData)
        let usesGrant = mode == .computer && grant != nil
            && grant?.bundleIdentifier == task.requiredComputerBundleIdentifier
        return .init(
            title: task.title,
            instructions: task.instructions,
            firstRun: ScheduledTaskEditPolicy.shownRunDate(of: task),
            recurrence: task.recurrence,
            destination: task.destination,
            mode: mode,
            missedPolicy: (try? task.missedPolicy()) ?? .runWhenOpen,
            modelIdentifier: (try? ChatModelChoice.decode(task.modelChoiceData))?.modelIdentifier ?? "",
            modelChoiceData: task.modelChoiceData,
            projectPath: mode == .agent ? access?.projectPath : nil,
            projectMode: mode == .agent
                ? (access.flatMap { ProjectAccessMode(rawValue: $0.projectAccess) } ?? .askBeforeChanges) : .chatOnly,
            accessConfigurationData: mode == .agent ? task.accessConfigurationData : nil,
            appBundleIdentifier: mode == .computer ? (task.requiredComputerBundleIdentifier ?? "") : "",
            observationMode: (usesGrant ? (try? grant?.access.observationMode) : nil) ?? .accessibleText,
            allowedAppName: usesGrant ? grant?.applicationName : nil,
            wantsSafariDraft: mode == .computer && !usesGrant
                && task.requiredComputerBundleIdentifier == "com.apple.Safari",
            reviewedContract: task.origin == .user
                ? (try? ScheduledTaskContractReview.decode(task.reviewedContractData, instructions: task.instructions))
                : nil,
            runSettings: try? ScheduledTaskRunSettings.decode(task.runSettingsData)
        )
    }

    /// A copy starts as a new task: the same work and settings at the task's
    /// next time. App access belongs to one task and is not copied.
    static func duplicate(of task: ScheduledTask, now: Date, copy: ScheduledTaskCopy) -> ScheduledTaskFormSeed {
        var seed = editing(task)
        seed.title = String(copy("\(task.title) copy").prefix(ScheduledTaskLimits.maximumTitleCharacters))
        seed.firstRun = ScheduledTaskEditPolicy.nextRun(forCopyOf: task, now: now, calendar: copy.calendar)
        seed.modelChoiceData = nil
        seed.allowedAppName = nil
        seed.wantsSafariDraft = false
        return seed
    }
}
