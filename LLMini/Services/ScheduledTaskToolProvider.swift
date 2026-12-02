import Foundation
import MLXLMCommon
import CryptoKit

/// A task the agent or the user wants scheduled, before it is saved.
struct ScheduledTaskDraft: Equatable, Sendable {
    var title: String
    var instructions: String
    var firstRunAt: Date
    var recurrence: ScheduledTaskRecurrence
    var destination: ScheduledTaskDestination
    var creationCallID: UUID?
    /// Nil, from the form or the tool: the app saves the model the chat would
    /// run on at creation (`namesModelAtCreation`); elsewhere it follows the chat.
    var modelChoiceData: Data? = nil
    var modelDisplayName: String? = nil
    /// Owner-reviewed requirements bound to these instructions, never tool-authored.
    var reviewedContractData: Data? = nil
    var accessConfigurationData: Data? = nil
    var requiresComputer: Bool = false
    var mode: ScheduledTaskMode? = nil
    var missedPolicy: ScheduledTaskMissedPolicy = .runWhenOpen
    var computerSelection: ScheduledComputerSelection? = nil
    var allowsSafariAccessDraft: Bool = false
    /// Only when an existing task is edited: its app and the access the user
    /// already allowed for it stay as they are.
    var keepsComputerGrant: Bool = false
    /// Thinking, its limit, the context cap and the mode's configuration.
    /// Nil leaves each run with what its chat has, as agent-created tasks do.
    var runSettings: ScheduledTaskRunSettings? = nil
}

struct ScheduledTaskContractReview: Codable, Equatable, Sendable {
    static let maximumEncodedBytes = 2 * 1_024 * 1_024
    let schemaVersion: Int
    let instructionsSHA256: String
    let contract: AgentTaskContract

    static func encode(_ contract: AgentTaskContract, instructions: String) throws -> Data {
        let value = Self(schemaVersion: 1, instructionsSHA256: digest(instructions), contract: contract)
        let data = try JSONEncoder().encode(value)
        guard data.count <= maximumEncodedBytes else { throw ScheduledTaskError.invalidReviewedContract }
        return data
    }

    static func decode(_ data: Data?, instructions: String) throws -> AgentTaskContract? {
        guard let data else { return nil }
        guard data.count <= maximumEncodedBytes else { throw ScheduledTaskError.invalidReviewedContract }
        let value: Self
        do { value = try JSONDecoder().decode(Self.self, from: data) }
        catch { throw ScheduledTaskError.invalidReviewedContract }
        guard value.schemaVersion == 1 else { throw ScheduledTaskError.invalidReviewedContract }
        guard value.instructionsSHA256 == digest(instructions) else {
            throw ScheduledTaskError.reviewedInstructionsChanged
        }
        return value.contract
    }

    private static func digest(_ instructions: String) -> String {
        SHA256.hash(data: Data(instructions.trimmingCharacters(in: .whitespacesAndNewlines).utf8))
            .map { String(format: "%02x", $0) }.joined()
    }
}

/// App-owned schedule operations for one chat. The closures resolve the chat
/// that owns the current run; a chat or task is never chosen by the model.
struct ScheduledTaskToolService: Sendable {
    /// The controller supplies the exact initiating run, beyond the chat's
    /// persistence reference. This closure is only called on MainActor.
    struct Owner: Sendable {
        let isCurrent: @MainActor @Sendable () -> Bool
    }
    let preflight: @MainActor @Sendable (ScheduledTaskDraft) async throws -> Void
    let schedule: @MainActor @Sendable (ScheduledTaskDraft) async throws -> ScheduledTaskReceipt
    let list: @MainActor @Sendable () throws -> [ScheduledTaskReceipt]
    /// Accepts the short identifier or a full UUID of a task this chat owns.
    let find: @MainActor @Sendable (String) throws -> ScheduledTaskReceipt
    let cancel: @MainActor @Sendable (UUID) throws -> Void
    let now: @MainActor @Sendable () -> Date
    let calendar: Calendar
}

/// Set around the approval of `cancel_scheduled_task`, so the app's one
/// approval path can tell it from a new schedule: both share a scope.
enum ScheduledTaskApprovalScope {
    @TaskLocal static var cancelling = false
}

/// Lets the agent schedule a later run of this chat ("at 17:00 write the
/// report"), list the chat's schedule and cancel an entry. Scheduling and
/// cancelling go through the chat's approval path; nothing runs now.
struct ScheduledTaskToolProvider: AgentRuntime.ToolProvider, Sendable {
    static let scheduleToolName = "schedule_task"
    static let listToolName = "list_scheduled_tasks"
    static let cancelToolName = "cancel_scheduled_task"
    static let toolNames = [scheduleToolName, listToolName, cancelToolName]

    let service: ScheduledTaskToolService
    let requestApproval: ToolApprovalRequest
    let onEvent: ToolEventSink

    var definitions: [AgentRuntime.ToolDefinition] { Self.definitions }

    static let definitions: [AgentRuntime.ToolDefinition] = [
        .init(
            name: scheduleToolName,
            description: "Schedule this chat's agent to run instructions later, in local time.",
            arguments: [
                "instructions": .init(kind: .string, isRequired: true),
                "title": .init(kind: .string),
                "at": .init(kind: .string),
                "after_minutes": .init(kind: .integer),
                "repeat": .init(
                    kind: .string,
                    allowedStringValues: Set(ScheduledTaskRecurrence.allCases.map(\.rawValue))
                ),
                "run_in": .init(
                    kind: .string,
                    allowedStringValues: Set(ScheduledTaskDestination.allCases.map(\.rawValue))
                ),
            ],
            permission: .readOnly,
            timeoutSeconds: 120,
            maximumOutputBytes: 4 * 1_024
        ),
        .init(
            name: listToolName,
            description: "List this chat's scheduled tasks and the current local time.",
            permission: .readOnly,
            timeoutSeconds: 30,
            maximumOutputBytes: 8 * 1_024
        ),
        .init(
            name: cancelToolName,
            description: "Cancel one of this chat's scheduled tasks.",
            arguments: ["task_id": .init(kind: .string, isRequired: true)],
            permission: .readOnly,
            timeoutSeconds: 120,
            maximumOutputBytes: 2 * 1_024
        ),
    ]

    static var toolSpecs: [ToolSpec] {
        [
            AgentToolbox.spec(
                name: scheduleToolName,
                description: "Schedule a task for later. At that time LLMmini sends the instructions as a new request to this chat's agent, or to a new chat with the same folder, access mode and model. Nothing runs now. Times are the user's local time.",
                properties: [
                    "instructions": [
                        "type": "string",
                        "description": "What to do at that time. For run_in=new_chat write complete, self-contained instructions with exact file paths: the new chat cannot see this conversation.",
                    ],
                    "title": [
                        "type": "string",
                        "description": "Short name shown in the schedule",
                    ],
                    "at": [
                        "type": "string",
                        "description": "Local time: \"17:00\" (24-hour, its next occurrence), \"tomorrow 09:00\" or \"2026-09-14 09:30\". Omit when using after_minutes.",
                    ],
                    "after_minutes": [
                        "type": "integer",
                        "description": "Minutes from now, 1 to \(ScheduledTaskLimits.maximumDelayMinutes). Omit when using at.",
                    ],
                    "repeat": [
                        "type": "string",
                        "enum": ScheduledTaskRecurrence.allCases.map(\.rawValue),
                        "description": "once (default), hourly, daily, weekdays or weekly",
                    ] as [String: any Sendable],
                    "run_in": [
                        "type": "string",
                        "enum": ScheduledTaskDestination.allCases.map(\.rawValue),
                        "description": "this_chat (default) continues this conversation; new_chat starts a fresh chat each time",
                    ] as [String: any Sendable],
                ],
                required: ["instructions"]
            ),
            AgentToolbox.spec(
                name: listToolName,
                description: "List this chat's scheduled tasks with their IDs and next run times, and show the current local time.",
                properties: [:],
                required: []
            ),
            AgentToolbox.spec(
                name: cancelToolName,
                description: "Cancel one of this chat's scheduled tasks by the task_id returned by schedule_task or list_scheduled_tasks. A run that already started continues in its chat.",
                properties: [
                    "task_id": [
                        "type": "string",
                        "description": "The 8-character task ID",
                    ],
                ],
                required: ["task_id"]
            ),
        ]
    }

    /// A resumed run keeps its frozen tool set: offer these tools only to new
    /// runs and to runs whose frozen manifest already contains them.
    static func isAvailable(
        frozenManifest: AgentRuntime.ToolCapabilityManifest?,
        isResuming: Bool
    ) -> Bool {
        guard let frozenManifest else { return !isResuming }
        return frozenManifest.registeredDefinitions.contains { $0.name == scheduleToolName }
    }

    func execute(
        _ call: AgentRuntime.ToolCall,
        context: AgentRuntime.ToolExecutionContext
    ) async throws -> AgentRuntime.ToolOutcome {
        let result: (outcome: AgentRuntime.ToolOutcome, summary: String)
        switch call.name {
        case Self.scheduleToolName: result = await schedule(call)
        case Self.listToolName: result = await list()
        case Self.cancelToolName: result = await cancel(call)
        default: throw AgentRuntime.ToolError.unknownTool(call.name)
        }
        await onEvent(call.name, result.summary, result.outcome.payload, result.outcome.kind)
        return result.outcome
    }

    private func schedule(
        _ call: AgentRuntime.ToolCall
    ) async -> (outcome: AgentRuntime.ToolOutcome, summary: String) {
        let calendar = service.calendar
        let instructions = (call.arguments["instructions"]?.asString() ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard !instructions.isEmpty else {
            return (.failed(
                "Error: instructions must say what to do at that time. Nothing was scheduled.",
                error: .invalidArguments("instructions")
            ), "Not scheduled")
        }
        let title = ScheduledTaskPromptPolicy.title(
            call.arguments["title"]?.asString(), instructions: instructions
        )
        let recurrence = call.arguments["repeat"]?.asString()
            .flatMap(ScheduledTaskRecurrence.init(rawValue:)) ?? .once
        let destination = call.arguments["run_in"]?.asString()
            .flatMap(ScheduledTaskDestination.init(rawValue:)) ?? .thisChat
        let now = await service.now()
        let firstRunAt: Date
        do {
            let requested = try ScheduledTaskTimeResolver.resolve(
                at: call.arguments["at"]?.asString(),
                afterMinutes: call.arguments["after_minutes"]?.asInt(),
                now: now,
                calendar: calendar
            )
            firstRunAt = ScheduledTaskRecurrencePolicy.firstOccurrence(
                requested, recurrence: recurrence, calendar: calendar
            )
        } catch {
            return (.failed(
                "Error: \(error.localizedDescription) Current local time: \(ScheduledTaskDateText.machine(now, calendar: calendar)) (\(ScheduledTaskDateText.zone(calendar))). Nothing was scheduled.",
                error: .invalidArguments("at")
            ), title)
        }
        let draft = ScheduledTaskDraft(
            title: title,
            instructions: instructions,
            firstRunAt: firstRunAt,
            recurrence: recurrence,
            destination: destination,
            creationCallID: call.id
        )
        do {
            try await service.preflight(draft)
        } catch {
            return (.policyRejected(
                "Not scheduled: \(error.localizedDescription)"
            ), title)
        }
        let approved = await requestApproval(
            "Schedule “\(ApprovalTextSanitizer.escaped(title))”?",
            Self.approvalDetail(draft, now: now, calendar: calendar)
        )
        guard approved else {
            return (.declined("The user declined this schedule. Nothing was scheduled."), title)
        }
        do {
            let receipt = try await service.schedule(draft)
            let summary = receipt.nextRunAt.map {
                "\(receipt.title) · \(ScheduledTaskDateText.machine($0, calendar: calendar))"
            } ?? receipt.title
            return (.success(Self.scheduledPayload(receipt, now: now, calendar: calendar)), summary)
        } catch {
            return (.failed(
                "Error: the task could not be saved: \(error.localizedDescription) Nothing was scheduled.",
                error: .providerFailure(error.localizedDescription)
            ), title)
        }
    }

    private func list() async -> (outcome: AgentRuntime.ToolOutcome, summary: String) {
        let now = await service.now()
        do {
            let receipts = try await service.list()
            return (
                .success(Self.listPayload(receipts, now: now, calendar: service.calendar)),
                receipts.count == 1 ? "1 task" : "\(receipts.count) tasks"
            )
        } catch {
            return (.failed(
                "Error: the schedule could not be read: \(error.localizedDescription)",
                error: .providerFailure(error.localizedDescription)
            ), "Schedule unavailable")
        }
    }

    private func cancel(
        _ call: AgentRuntime.ToolCall
    ) async -> (outcome: AgentRuntime.ToolOutcome, summary: String) {
        let calendar = service.calendar
        let identifier = (call.arguments["task_id"]?.asString() ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let receipt: ScheduledTaskReceipt
        do {
            receipt = try await service.find(identifier)
        } catch {
            return (.failed(
                "Error: \(error.localizedDescription) Call list_scheduled_tasks to see this chat's task IDs.",
                error: .invalidArguments("task_id")
            ), identifier)
        }
        let next = receipt.nextRunAt.map {
            "\(ScheduledTaskDateText.machine($0, calendar: calendar)) (\(ScheduledTaskDateText.zone(calendar)))"
        } ?? "none"
        // Cancelling asks where it always asked; only a new schedule asks in
        // every access mode.
        let approved = await ScheduledTaskApprovalScope.$cancelling.withValue(true) {
            await requestApproval(
                "Cancel scheduled task “\(ApprovalTextSanitizer.escaped(receipt.title))”?",
                """
                Task: \(ApprovalTextSanitizer.escaped(receipt.title)) (\(receipt.shortIdentifier))
                Next run: \(next)
                Repeats: \(receipt.recurrence.title)
                Cancelling deletes the task and its run history. Task-scoped Computer access is revoked and its active Computer run is stopped.
                """
            )
        }
        guard approved else {
            return (.declined("The user declined cancelling this task. It is still scheduled."), receipt.title)
        }
        do {
            try await service.cancel(receipt.id)
            return (.success(
                "Cancelled scheduled task \(receipt.shortIdentifier) “\(receipt.title)”. It will not run again."
            ), receipt.title)
        } catch {
            return (.failed(
                "Error: the task could not be cancelled: \(error.localizedDescription)",
                error: .providerFailure(error.localizedDescription)
            ), receipt.title)
        }
    }

    static func approvalDetail(_ draft: ScheduledTaskDraft, now: Date, calendar: Calendar) -> String {
        """
        Task: \(ApprovalTextSanitizer.escaped(draft.title))
        First run: \(ScheduledTaskDateText.machine(draft.firstRunAt, calendar: calendar)) (\(ScheduledTaskDateText.zone(calendar)), \(ScheduledTaskDateText.relative(draft.firstRunAt, now: now)))
        Repeats: \(draft.recurrence.title)
        Runs in: \(draft.destination.title)
        Nothing runs now. At that time LLMmini sends these instructions as a new request with this chat's folder, access mode and model. LLMmini must be open then.

        Instructions:
        \(ApprovalTextSanitizer.escaped(draft.instructions))
        """
    }

    static func scheduledPayload(
        _ receipt: ScheduledTaskReceipt,
        now: Date,
        calendar: Calendar
    ) -> String {
        var lines = ["Scheduled task \(receipt.shortIdentifier) “\(receipt.title)”."]
        if let next = receipt.nextRunAt {
            lines.append(
                "Next run: \(ScheduledTaskDateText.machine(next, calendar: calendar)) (\(ScheduledTaskDateText.zone(calendar)), \(ScheduledTaskDateText.relative(next, now: now))). Repeats: \(receipt.recurrence.rawValue). Runs in: \(receipt.destination.rawValue)."
            )
        }
        lines.append("Current local time: \(ScheduledTaskDateText.machine(now, calendar: calendar)).")
        lines.append(
            "Nothing has run yet: do not report the scheduled work as done. To cancel it, call cancel_scheduled_task with task_id \"\(receipt.shortIdentifier)\"."
        )
        return lines.joined(separator: "\n")
    }

    static func listPayload(
        _ receipts: [ScheduledTaskReceipt],
        now: Date,
        calendar: Calendar
    ) -> String {
        var lines = [
            "Current local time: \(ScheduledTaskDateText.machine(now, calendar: calendar)) (\(ScheduledTaskDateText.zone(calendar))).",
        ]
        guard !receipts.isEmpty else {
            lines.append("This chat has no scheduled tasks.")
            return lines.joined(separator: "\n")
        }
        lines.append("Scheduled tasks owned by this chat (\(receipts.count)):")
        for receipt in receipts {
            let nextText = receipt.nextRunAt.map {
                "\(ScheduledTaskDateText.machine($0, calendar: calendar)) (\(ScheduledTaskDateText.relative($0, now: now)))"
            }
            let when: String
            switch receipt.state {
            case .active: when = nextText.map { "next \($0)" } ?? "no next run"
            case .paused: when = "paused" + (nextText.map { ", next \($0) after resume" } ?? "")
            case .finished: when = "schedule ended"
            case .missed: when = "missed"
            }
            let lastRun: String
            if let status = receipt.lastRun, let at = receipt.lastRunAt {
                lastRun = "\(status.rawValue) (\(ScheduledTaskDateText.machine(at, calendar: calendar)))"
            } else {
                lastRun = "none"
            }
            lines.append(
                "- \(receipt.shortIdentifier) “\(receipt.title)”: \(when); repeat=\(receipt.recurrence.rawValue); run_in=\(receipt.destination.rawValue); last run: \(lastRun)"
            )
        }
        return lines.joined(separator: "\n")
    }
}
