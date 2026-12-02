import Foundation

enum ScheduledTaskLimits {
    static let maximumTitleCharacters = 80
    static let maximumInstructionsBytes = 16 * 1_024
    static let maximumTasksPerChat = 20
    static let maximumActiveTasks = 100
    static let maximumDelayMinutes = 30 * 24 * 60
    static let maximumLeadTime: TimeInterval = 366 * 24 * 60 * 60
    static let maximumRunsPerTask = 50
    /// A requested time this close to now counts as now, not as the past.
    static let pastTolerance: TimeInterval = 60
}

enum ScheduledTaskTimeError: LocalizedError, Equatable {
    case missing
    case conflicting
    case unrecognized(String)
    case past(String)
    case tooFar
    case invalidDelay(Int)

    var errorDescription: String? {
        switch self {
        case .missing:
            "Give the time with at (for example \"17:00\" or \"2026-09-14 09:30\") or with after_minutes."
        case .conflicting:
            "Use either at or after_minutes, not both."
        case .unrecognized(let value):
            "Could not read the time \"\(value)\". Use 24-hour local time such as \"17:00\", \"tomorrow 09:00\", a date and time such as \"2026-09-14 09:30\", or after_minutes."
        case .past(let value):
            "\(value) has already passed. Choose a later time."
        case .tooFar:
            "Choose a time within one year."
        case .invalidDelay(let minutes):
            "after_minutes must be between 1 and \(ScheduledTaskLimits.maximumDelayMinutes); received \(minutes)."
        }
    }
}

/// Reads the times local models actually write. Everything is the user's
/// local time unless the text carries an explicit ISO 8601 offset.
enum ScheduledTaskTimeResolver {
    struct Clock: Equatable {
        let hour: Int
        let minute: Int
        let second: Int
    }

    private static let relativeDays: [([String], Int)] = [
        (["today", "сегодня"], 0),
        (["tomorrow", "завтра"], 1),
    ]
    private static let isoDate = try! NSRegularExpression(
        pattern: #"^(\d{4})-(\d{1,2})-(\d{1,2})(?:[t\s]+(.*))?$"#
    )
    private static let dottedDate = try! NSRegularExpression(
        pattern: #"^(\d{1,2})\.(\d{1,2})\.(\d{4})(?:\s+(.*))?$"#
    )

    static func resolve(
        at rawAt: String?,
        afterMinutes: Int?,
        now: Date,
        calendar: Calendar
    ) throws -> Date {
        let at = rawAt?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        switch (at.isEmpty, afterMinutes) {
        case (false, .some):
            throw ScheduledTaskTimeError.conflicting
        case (true, nil):
            throw ScheduledTaskTimeError.missing
        case (true, .some(let minutes)):
            guard (1...ScheduledTaskLimits.maximumDelayMinutes).contains(minutes) else {
                throw ScheduledTaskTimeError.invalidDelay(minutes)
            }
            return roundedUpToMinute(
                now.addingTimeInterval(TimeInterval(minutes) * 60),
                calendar: calendar
            )
        case (false, nil):
            let date = try parse(at, now: now, calendar: calendar)
            guard date.timeIntervalSince(now) <= ScheduledTaskLimits.maximumLeadTime else {
                throw ScheduledTaskTimeError.tooFar
            }
            return date
        }
    }

    static func parse(_ raw: String, now: Date, calendar: Calendar) throws -> Date {
        let text = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        let earliest = now.addingTimeInterval(-ScheduledTaskLimits.pastTolerance)
        func notPast(_ date: Date) throws -> Date {
            guard date >= earliest else {
                throw ScheduledTaskTimeError.past(
                    ScheduledTaskDateText.machine(date, calendar: calendar)
                )
            }
            return date
        }

        if let absolute = absoluteDate(text) { return try notPast(absolute) }
        let lowered = text.lowercased()

        for (words, dayOffset) in relativeDays {
            guard let word = words.first(where: { lowered.hasPrefix($0) }) else { continue }
            let rest = String(lowered.dropFirst(word.count))
            guard rest.first?.isWhitespace == true,
                  let clock = parseClock(rest),
                  let day = calendar.date(
                      byAdding: .day, value: dayOffset, to: calendar.startOfDay(for: now)
                  ),
                  let date = combine(day: day, clock: clock, calendar: calendar)
            else { throw ScheduledTaskTimeError.unrecognized(text) }
            return try notPast(date)
        }

        if let (components, clockText) = datePrefix(lowered) {
            guard let clock = parseClock(clockText),
                  let day = calendar.date(from: components),
                  calendar.component(.year, from: day) == components.year,
                  calendar.component(.month, from: day) == components.month,
                  calendar.component(.day, from: day) == components.day,
                  let date = combine(day: day, clock: clock, calendar: calendar)
            else { throw ScheduledTaskTimeError.unrecognized(text) }
            return try notPast(date)
        }

        // A clock alone means its next occurrence.
        guard let clock = parseClock(lowered),
              let today = combine(
                  day: calendar.startOfDay(for: now), clock: clock, calendar: calendar
              )
        else { throw ScheduledTaskTimeError.unrecognized(text) }
        if today >= earliest { return today }
        guard let tomorrow = calendar.date(
                  byAdding: .day, value: 1, to: calendar.startOfDay(for: now)
              ),
              let next = combine(day: tomorrow, clock: clock, calendar: calendar)
        else { throw ScheduledTaskTimeError.unrecognized(text) }
        return next
    }

    /// "17:00", "9:30", "17.30", "5pm", "5:30 p.m.", optionally after "at".
    /// A bare hour without am/pm is ambiguous and refused.
    static func parseClock(_ raw: String) -> Clock? {
        var text = raw.trimmingCharacters(in: .whitespaces).lowercased()
        for prefix in ["at ", "в "] where text.hasPrefix(prefix) {
            text = String(text.dropFirst(prefix.count)).trimmingCharacters(in: .whitespaces)
        }
        var meridiem: String?
        for (suffix, value) in [("a.m.", "am"), ("p.m.", "pm"), ("am", "am"), ("pm", "pm")]
        where text.hasSuffix(suffix) {
            meridiem = value
            text = String(text.dropLast(suffix.count)).trimmingCharacters(in: .whitespaces)
            break
        }
        guard !text.isEmpty else { return nil }
        let separator: Character = text.contains(":") ? ":" : "."
        let parts = text.split(separator: separator, omittingEmptySubsequences: false)
            .map(String.init)
        guard (1...3).contains(parts.count),
              parts.allSatisfy({ part in
                  !part.isEmpty && part.count <= 2
                      && part.allSatisfy { $0.isASCII && $0.isNumber }
              }),
              parts.dropFirst().allSatisfy({ $0.count == 2 }),
              var hour = Int(parts[0])
        else { return nil }
        let minute = parts.count > 1 ? (Int(parts[1]) ?? -1) : 0
        let second = parts.count > 2 ? (Int(parts[2]) ?? -1) : 0
        if let meridiem {
            guard (1...12).contains(hour) else { return nil }
            hour = hour % 12 + (meridiem == "pm" ? 12 : 0)
        } else {
            guard parts.count > 1, (0...23).contains(hour) else { return nil }
        }
        guard (0...59).contains(minute), (0...59).contains(second) else { return nil }
        return Clock(hour: hour, minute: minute, second: second)
    }

    static func roundedUpToMinute(_ date: Date, calendar: Calendar) -> Date {
        guard let minute = calendar.dateInterval(of: .minute, for: date) else { return date }
        return minute.start == date ? date : minute.end
    }

    private static func combine(day: Date, clock: Clock, calendar: Calendar) -> Date? {
        calendar.date(
            bySettingHour: clock.hour, minute: clock.minute, second: clock.second, of: day
        )
    }

    private static func absoluteDate(_ text: String) -> Date? {
        // Internet date-time requires an explicit Z or offset; local text falls through.
        let formatter = ISO8601DateFormatter()
        formatter.formatOptions = [.withInternetDateTime]
        if let date = formatter.date(from: text) { return date }
        formatter.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        return formatter.date(from: text)
    }

    private static func datePrefix(_ text: String) -> (DateComponents, String)? {
        let range = NSRange(text.startIndex..., in: text)
        if let match = isoDate.firstMatch(in: text, range: range),
           let year = integer(match, 1, in: text),
           let month = integer(match, 2, in: text),
           let day = integer(match, 3, in: text) {
            return (DateComponents(year: year, month: month, day: day), group(match, 4, in: text) ?? "")
        }
        if let match = dottedDate.firstMatch(in: text, range: range),
           let day = integer(match, 1, in: text),
           let month = integer(match, 2, in: text),
           let year = integer(match, 3, in: text) {
            return (DateComponents(year: year, month: month, day: day), group(match, 4, in: text) ?? "")
        }
        return nil
    }

    private static func group(_ match: NSTextCheckingResult, _ index: Int, in text: String) -> String? {
        guard let range = Range(match.range(at: index), in: text) else { return nil }
        return String(text[range])
    }

    private static func integer(_ match: NSTextCheckingResult, _ index: Int, in text: String) -> Int? {
        group(match, index, in: text).flatMap(Int.init)
    }
}

enum ScheduledTaskRecurrencePolicy {
    /// The first occurrence strictly after `reference` that keeps the
    /// anchor's wall-clock time. Nil for a one-time task.
    static func nextOccurrence(
        after reference: Date,
        anchor: Date,
        recurrence: ScheduledTaskRecurrence,
        calendar: Calendar
    ) -> Date? {
        let parts = calendar.dateComponents([.hour, .minute, .second, .weekday], from: anchor)
        let timeOfDay = DateComponents(hour: parts.hour, minute: parts.minute, second: parts.second)
        switch recurrence {
        case .once:
            return nil
        case .hourly:
            return calendar.nextDate(
                after: reference,
                matching: DateComponents(minute: parts.minute, second: parts.second),
                matchingPolicy: .nextTime
            )
        case .daily:
            return calendar.nextDate(after: reference, matching: timeOfDay, matchingPolicy: .nextTime)
        case .weekdays:
            var cursor = reference
            for _ in 0..<8 {
                guard let next = calendar.nextDate(
                    after: cursor, matching: timeOfDay, matchingPolicy: .nextTime
                ) else { return nil }
                if !calendar.isDateInWeekend(next) { return next }
                cursor = next
            }
            return nil
        case .weekly:
            var components = timeOfDay
            components.weekday = parts.weekday
            return calendar.nextDate(after: reference, matching: components, matchingPolicy: .nextTime)
        }
    }

    /// A weekday task requested for a weekend starts on the next weekday.
    static func firstOccurrence(
        _ requested: Date,
        recurrence: ScheduledTaskRecurrence,
        calendar: Calendar
    ) -> Date {
        guard recurrence == .weekdays, calendar.isDateInWeekend(requested) else { return requested }
        return nextOccurrence(
            after: requested, anchor: requested, recurrence: .weekdays, calendar: calendar
        ) ?? requested
    }
}

enum ScheduledTaskDuePolicy {
    enum Decision: Equatable { case wait, run, miss }
    static func decision(nextRunAt: Date?, now: Date, policy: ScheduledTaskMissedPolicy = .runWhenOpen,
                         previousPoll: Date? = nil, wokeAt: Date? = nil) -> Decision {
        guard let nextRunAt, nextRunAt <= now else { return .wait }
        guard policy == .skip else { return .run }
        // A continuously armed deadline is not a missed run. An initial
        // launch or a wake gap must not execute an explicitly skipped time.
        let continuous = previousPoll != nil && (wokeAt.map { nextRunAt > $0 } ?? true)
        return continuous || now.timeIntervalSince(nextRunAt) <= 1 ? .run : .miss
    }

}

enum ScheduledTaskPromptPolicy {
    static func title(_ requested: String?, instructions: String) -> String {
        let trimmed = requested?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        let firstLine = instructions.split(whereSeparator: \.isNewline).first.map(String.init) ?? ""
        let source = trimmed.isEmpty ? firstLine : trimmed
        let collapsed = source.split(whereSeparator: \.isWhitespace).joined(separator: " ")
        guard !collapsed.isEmpty else { return "Scheduled task" }
        guard collapsed.count > ScheduledTaskLimits.maximumTitleCharacters else { return collapsed }
        return String(collapsed.prefix(ScheduledTaskLimits.maximumTitleCharacters - 1)) + "…"
    }

    /// The title of a chat whose first message is a scheduled run: the task's
    /// title, and without one the start of the user's instructions.
    static func chatTitle(taskTitle: String, instructions: String) -> String {
        title(taskTitle, instructions: instructions)
    }

    /// True for text the scheduler itself writes at the head of a request:
    /// the execution-time line and the sentence that names the task.
    static func isSchedulerText(_ text: String) -> Bool {
        text.hasPrefix("Execution local date/time:") || text.hasPrefix("Scheduled task “")
    }

    /// The request the chat receives when the task runs.
    static func prompt(
        title: String,
        instructions: String,
        scheduledFor: Date,
        recurrence: ScheduledTaskRecurrence,
        calendar: Calendar
    ) -> String {
        let repeats = recurrence == .once ? "one time" : recurrence.title.lowercased()
        return """
            Scheduled task “\(title)”, planned for \(ScheduledTaskDateText.machine(scheduledFor, calendar: calendar)) (\(ScheduledTaskDateText.zone(calendar))), \(repeats).
            The user may be away. Do the task below without waiting for replies. If something blocks it, stop and say exactly what is needed. End with a short report of what you did.

            \(instructions)
            """
    }
}

extension ScheduledTaskPromptPolicy {
    /// Tells the agent to schedule instead of waiting. The time zone is stable,
    /// so the system prompt does not change from minute to minute.
    static func agentInstruction(timeZone: String) -> String {
        "When the user asks for work at a later time or on a repeating schedule (for example \"at 17:00 write a code report\"), call schedule_task instead of waiting or polling; list_scheduled_tasks and cancel_scheduled_task manage this chat's schedule. Times are the user's local time (\(timeZone)). Scheduled work has not happened until its time: never report it as done."
    }
}

enum ScheduledTaskRunStatusPolicy {
    static func status(for runStatus: AgentRunStatus) -> ScheduledTaskRunStatus {
        switch runStatus {
        case .queued, .running, .compacting, .recovering, .retryBackoff:
            .running
        case .waitingForApproval:
            .waitingForApproval
        case .pausedResumable, .pausedForContext, .pausedByUser, .interruptedByShutdown:
            .paused
        case .completed:
            .completed
        case .incomplete:
            .incomplete
        case .cancelled:
            .cancelled
        case .failed:
            .failed
        }
    }
}

enum ScheduledTaskDateText {
    /// Locale-independent form for the model: "2026-09-13 17:00".
    static func machine(_ date: Date, calendar: Calendar) -> String {
        let parts = calendar.dateComponents([.year, .month, .day, .hour, .minute], from: date)
        return String(
            format: "%04d-%02d-%02d %02d:%02d",
            parts.year ?? 0, parts.month ?? 0, parts.day ?? 0, parts.hour ?? 0, parts.minute ?? 0
        )
    }

    static func zone(_ calendar: Calendar) -> String {
        calendar.timeZone.identifier
    }

    static func relative(_ date: Date, now: Date) -> String {
        let seconds = date.timeIntervalSince(now)
        let minutes = Int((abs(seconds) / 60).rounded())
        guard minutes > 0 else { return "now" }
        let text: String
        if minutes < 60 {
            text = "\(minutes) min"
        } else if minutes < 24 * 60 {
            let hours = minutes / 60, rest = minutes % 60
            text = rest == 0 ? "\(hours) h" : "\(hours) h \(rest) min"
        } else {
            let days = minutes / (24 * 60), hours = (minutes % (24 * 60)) / 60
            text = hours == 0 ? "\(days) d" : "\(days) d \(hours) h"
        }
        return seconds >= 0 ? "in \(text)" : "\(text) ago"
    }

    /// User-facing form in the current locale.
    static func display(_ date: Date, now: Date, calendar: Calendar) -> String {
        let time = date.formatted(date: .omitted, time: .shortened)
        if calendar.isDate(date, inSameDayAs: now) { return "Today \(time)" }
        if let tomorrow = calendar.date(byAdding: .day, value: 1, to: now),
           calendar.isDate(date, inSameDayAs: tomorrow) {
            return "Tomorrow \(time)"
        }
        if let yesterday = calendar.date(byAdding: .day, value: -1, to: now),
           calendar.isDate(date, inSameDayAs: yesterday) {
            return "Yesterday \(time)"
        }
        return date.formatted(date: .abbreviated, time: .shortened)
    }
}

/// What changing an existing task means for its schedule.
@MainActor
enum ScheduledTaskEditPolicy {
    /// The time a task is shown with: its next run, else the time it last
    /// ran or was planned for.
    static func shownRunDate(of task: ScheduledTask) -> Date {
        task.nextRunAt ?? task.lastRunAt ?? task.anchorDate
    }

    /// True when an edit left the time (to the minute) and the repeat as they
    /// are. The task's dates and state then stay exactly as stored.
    static func keepsSchedule(of task: ScheduledTask, firstRunAt: Date,
                              recurrence: ScheduledTaskRecurrence, calendar: Calendar) -> Bool {
        guard recurrence == task.recurrence else { return false }
        func minute(_ date: Date) -> Date { calendar.dateInterval(of: .minute, for: date)?.start ?? date }
        return minute(firstRunAt) == minute(shownRunDate(of: task))
    }

    /// True while the dialog's main button must wait for a later time: the
    /// chosen time has passed and the edit does not simply leave the task's
    /// schedule as it is. The scheduler refuses such a time (`inThePast`);
    /// the same tolerance applies.
    nonisolated static func blocksPastTime(firstRun: Date, now: Date, keepsSchedule: Bool) -> Bool {
        !keepsSchedule && firstRun < now.addingTimeInterval(-ScheduledTaskLimits.pastTolerance)
    }

    /// When a copy of the task would first run: the task's own next time, or
    /// the next time its clock time comes round.
    static func nextRun(forCopyOf task: ScheduledTask, now: Date, calendar: Calendar) -> Date {
        let shown = shownRunDate(of: task)
        if shown > now { return shown }
        let next = task.recurrence == .once
            ? ScheduledTaskRecurrencePolicy.nextOccurrence(after: now, anchor: shown, recurrence: .daily, calendar: calendar)
            : ScheduledTaskRecurrencePolicy.nextOccurrence(after: now, anchor: task.anchorDate,
                                                           recurrence: task.recurrence, calendar: calendar)
        return next ?? now.addingTimeInterval(60 * 60)
    }
}
