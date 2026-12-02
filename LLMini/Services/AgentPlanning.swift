import Foundation
import MLXLMCommon

/// Checklist progress can be reconciled with app-owned receipts. The checklist
/// itself never supplies completion evidence or changes execution policy.
enum AgentPlanning {
    static let toolName = "update_plan"
    static let instruction = "update_plan records a checklist with pending, in_progress, or completed steps (done is also accepted)."
    static let reminder = "For this task, create a short plan with update_plan before acting, unless the request is trivial or purely informational."
    static let example = #"update_plan({"plan":[{"step":"Inspect","status":"pending"}]})"#
    static let missingPlanReminder = "Create a short plan with update_plan, then continue. Example: " + example
    static let planHeader = "Current plan (model-maintained progress, not verified completion):\n"
    static let olderPlanStub = "[Earlier plan delivery superseded by the current plan.]"
    static let currentStepReminder = "Mark the step you are working on as in_progress with update_plan."
    static let freshnessReminder = "Update the plan with update_plan: mark finished steps completed and keep unfinished steps current."
    /// The one sentence an ordinary Chat with action tools is told. The plan
    /// is the model's own choice there: no plan reminder follows it.
    static let chatGuidance = "For a task of several steps you may keep a short plan with update_plan and mark each step completed as it is done; a one-step request needs no plan."
    /// A run-local monotonic clock. Only accumulated seconds are persisted;
    /// approval waits and time between execution leases never enter the total.
    final class ActiveClock: @unchecked Sendable {
        private let lock = NSLock()
        private let now: @Sendable () -> TimeInterval
        private var last: TimeInterval
        private var suspensions: Set<UUID> = []
        private var elapsed: TimeInterval = 0
        /// Active seconds since the first start, never taken: the harness's time budget.
        private var activeTotal: TimeInterval = 0
        private var everStarted = false
        private var stopped = true
        init(now: @escaping @Sendable () -> TimeInterval = { ProcessInfo.processInfo.systemUptime }) {
            self.now = now; last = now()
        }
        private func tick() {
            let current = now()
            if !stopped, suspensions.isEmpty { elapsed += max(0, current - last); activeTotal += max(0, current - last) }
            last = current
        }
        func takeElapsed() -> TimeInterval { lock.withLock { tick(); let value = elapsed; elapsed = 0; return value } }
        func suspend(_ token: UUID) { lock.withLock { tick(); suspensions.insert(token) } }
        func resume(_ token: UUID) { lock.withLock { tick(); suspensions.remove(token) } }
        func start() { lock.withLock { last = now(); stopped = false; everStarted = true } }
        /// Seconds the run was active (no approval wait, no sleep); nil before it started.
        func activeSeconds() -> TimeInterval? { lock.withLock { tick(); return everStarted ? activeTotal : nil } }
        func stop() { lock.withLock { tick(); stopped = true } }
    }
    @TaskLocal static var activeClock: ActiveClock?

    static let finalReminder = "Before finishing, update the plan with update_plan so every finished step is marked completed."

    struct Item: Codable, Equatable, Sendable {
        let step: String
        let status: String
    }

    static func parse(_ arguments: [String: JSONValue]) throws -> [Item] {
        var value = arguments["plan"] ?? arguments["steps"] ?? arguments["items"] ?? arguments["todos"]
        if value == nil, arguments.keys.contains(where: { ["step", "title", "content", "task", "description", "text"].contains($0) }) {
            value = .object(arguments)
        }
        guard var value else { throw invalidPlan() }
        // Some tool dialects encode structured arguments as strings, sometimes
        // once for the array and again for the wrapper's contents.
        for _ in 0..<8 {
            if case .string(let text) = value, let decoded = AgentStructuredArgument.decode(text),
               decoded != value { value = decoded; continue }
            if case .object(let fields) = value,
               let wrapped = fields["plan"] ?? fields["steps"] ?? fields["items"] ?? fields["todos"] {
                value = wrapped; continue
            }
            break
        }
        let rows: [JSONValue]
        switch value {
        case .array(let items): rows = items
        case .object: rows = [value]
        case .string(let text):
            rows = text.split(separator: "\n").map { String($0).trimmingCharacters(in: .whitespacesAndNewlines) }
                .filter { !$0.isEmpty }.map(JSONValue.string)
        default: throw invalidPlan()
        }
        guard rows.count <= AgentTaskBoard.maximumItems else { throw invalidPlan() }
        return try rows.map { row in
            var text: String?
            var status = "pending"
            switch row {
            case .object(let fields):
                text = ["step", "title", "content", "task", "description", "text"]
                    .compactMap { fields[$0]?.asString() }.first
                if let supplied = fields["status"]?.asString() {
                    status = canonicalStatus(supplied) ?? "pending"
                }
            case .string(let supplied):
                var line = supplied.trimmingCharacters(in: .whitespacesAndNewlines)
                // Accept a numbered checklist echoed from a progress reminder.
                if let range = line.range(of: #"^\d+[.)]\s+"#, options: .regularExpression) {
                    line.removeSubrange(range)
                }
                if line.hasPrefix("* ") { line = "- " + line.dropFirst(2) }
                if line.hasPrefix("[") { line = "- " + line }
                for (prefix, canonical) in [("- [x] ", "done"), ("- [X] ", "done"),
                                             ("- [ ] ", "pending"), ("- [>] ", "in_progress")] {
                    if line.hasPrefix(prefix) { line = String(line.dropFirst(prefix.count)); status = canonical; break }
                }
                if line.hasPrefix("- ") { line = String(line.dropFirst(2)) }
                text = line
            default: throw invalidPlan()
            }
            guard let step = text?.trimmingCharacters(in: .whitespacesAndNewlines),
                  !step.isEmpty, step.utf8.count <= 512,
                  !["pending", "in_progress", "completed", "done"].contains(step.lowercased()) else { throw invalidPlan() }
            return Item(step: step, status: status)
        }
    }

    static func canonicalStatus(_ status: String) -> String? {
        switch status.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
        case "done", "completed", "complete", "finished": "done"
        case "in_progress", "in-progress", "active", "doing", "current": "in_progress"
        case "pending", "todo", "not_started", "open", "missing": "pending"
        default: nil
        }
    }

    private static func invalidPlan() -> AgentRuntime.ToolError {
        .invalidArguments("Send up to 24 nonempty steps (up to 512 UTF-8 bytes each), with status pending, in_progress, or completed. Example: " + example)
    }

    static func normalizedArguments(_ arguments: [String: JSONValue]) throws -> [String: JSONValue] {
        ["plan": .array(try parse(arguments).map { .object(["step": .string($0.step), "status": .string($0.status)]) })]
    }

    /// Appended to the tool result when a call marked several steps as current.
    static let singleStepNote = "Only one step can be in_progress at a time: the first in_progress step was kept and the other in_progress steps were set to pending."

    /// One step is in progress at a time. A plan that marks several keeps the
    /// first and returns the others to pending; nothing else changes.
    static func keepingOneInProgress(_ items: [Item]) -> (items: [Item], demoted: [String]) {
        var hasCurrent = false
        var demoted: [String] = []
        let result = items.map { item -> Item in
            guard canonicalStatus(item.status) == "in_progress" else { return item }
            guard hasCurrent else { hasCurrent = true; return item }
            demoted.append(item.step)
            return Item(step: item.step, status: "pending")
        }
        return (result, demoted)
    }

    /// The provider's result is the plan as one JSON line, followed by
    /// `singleStepNote` on its own line when the plan was corrected.
    static func items(inResult content: String) -> [Item]? {
        let decoder = JSONDecoder()
        if let items = try? decoder.decode([Item].self, from: Data(content.utf8)) { return items }
        guard let line = content.split(separator: "\n", maxSplits: 1, omittingEmptySubsequences: false).first,
              content.hasSuffix("\n" + singleStepNote) else { return nil }
        return try? decoder.decode([Item].self, from: Data(line.utf8))
    }

    static func record(_ result: AgentRuntime.ToolResult, in state: inout AgentRuntime.AgentState) {
        guard state.planningEnabledStorage == true else { return }
        if result.providerWasInvoked, !result.isToolPresentationOnly, state.planCreatedStorage != true {
            let actions = max(0, state.planActionsWithoutPlanStorage ?? 0)
            state.planActionsWithoutPlanStorage = actions == Int.max ? actions : actions + 1
        }
        if result.toolName != toolName {
            if state.planCreatedStorage == true, !state.tasks.isEmpty,
               result.providerWasInvoked, !result.isToolPresentationOnly {
                let age = stepsSinceUpdate(state)
                state.planActionsSinceUpdateStorage = age == Int.max ? age : age + 1
            }
            return
        }
        guard
              result.succeeded, result.providerWasInvoked,
              let decoded = items(inResult: result.content) else { return }
        // Saved results from earlier builds may still mark several steps.
        let items = keepingOneInProgress(decoded).items
        if state.planCreatedStorage != true {
            state.planCurrentStepNudgePendingStorage = !items.contains { canonicalStatus($0.status) == "in_progress" }
        }
        if state.planCreatedStorage == true, AgentReasoningDiscipline.replacesPlan(state.tasks, with: items) {
            state.planReplacedReasoningPendingStorage = true
        }
        // Keep stable row identities on updates, including duplicate titles.
        var previous = state.tasks
        state.tasks = items.map { item in
            let match = previous.firstIndex { $0.title == item.step }
            let id = match.map { previous.remove(at: $0).id } ?? UUID()
            let status = canonicalStatus(item.status)
            return .init(id: id, title: item.step,
                         status: status == "done" ? .done : status == "in_progress" ? .running : .pending)
        }
        state.planCreatedStorage = true
        state.planActionsSinceUpdateStorage = 0
        state.planActiveSecondsSinceUpdateStorage = 0
        state.planReceiptProgressStorage = false
        state.planProgressReminderDeliveredStorage = false
        state.planFreshnessReminderDeliveredStorage = false
        state.planFreshnessReminderActionStorage = 0
        state.planActiveSecondsSinceReminderStorage = 0
    }

    /// Provider text such as "tests passed" is never a receipt.
    static func observeReceiptProgress(_ result: AgentRuntime.ToolResult, in state: inout AgentRuntime.AgentState) {
        guard result.succeeded, result.providerWasInvoked else { return }
        let commandProgress = ["terminal", "run_project_command"].contains(result.toolName)
            && ["build", "test"].contains(result.projectCommandReceipt?.action ?? "")
            && result.projectCommandReceipt?.verificationSucceeded == true
        if commandProgress
            || ([AppLaunchObservationPolicy.toolName, AppVerificationPolicy.toolName].contains(result.toolName)
                && (state.appWindowObservationReceiptsStorage ?? []).contains { $0.callID == result.callID }) {
            state.planReceiptProgressStorage = true
        }
    }

    /// Match explicit phases and artifact names conservatively. A compound
    /// build/test/window step requires every named phase, at this revision.
    static func reconcileReceipts(in state: inout AgentRuntime.AgentState) {
        guard state.planningEnabledStorage == true, state.planCreatedStorage == true else { return }
        func words(_ text: String) -> Set<String> {
            Set(text.lowercased().split { !$0.isLetter && !$0.isNumber && $0 != "_" }.map(String.init))
        }
        let built = state.verificationReceipts.contains {
            $0.revision == state.workspaceRevision && $0.requirement == .build
                && $0.succeeded && $0.projectCommandReceipt?.verificationSucceeded == true
        }
        let tested = state.verificationReceipts.contains {
            $0.revision == state.workspaceRevision && $0.requirement == .test
                && $0.succeeded && $0.projectCommandReceipt?.verificationSucceeded == true
        }
        let observed = AppLaunchObservationPolicy.hasCurrentObservation(state)
            && AppLaunchObservationPolicy.unresolvedLayoutFindings(state).isEmpty
        for index in state.tasks.indices where state.tasks[index].status != .done {
            let title = state.tasks[index].title
            let terms = words(title)
            let writes = !terms.isDisjoint(with: ["write", "create", "implement", "edit", "update", "save", "add"])
            let builds = !terms.isDisjoint(with: ["build", "compile"])
            let tests = !terms.isDisjoint(with: ["test", "tests", "testing"])
                && (!writes || !terms.isDisjoint(with: ["run", "pass", "passing"]))
            let launches = !terms.isDisjoint(with: ["launch", "launch_app"])
            let changes = state.mutationReceipts.filter(\.changedContents)
            let matchingFile = changes.contains { receipt in
                let file = URL(fileURLWithPath: receipt.relativePath)
                let stem = file.deletingPathExtension().lastPathComponent.lowercased()
                func mentions(_ value: String) -> Bool {
                    let pattern = "(?<![\\p{L}\\p{N}_./-])" + NSRegularExpression.escapedPattern(for: value.lowercased())
                        + "(?![\\p{L}\\p{N}_./-])"
                    return title.lowercased().range(of: pattern, options: .regularExpression) != nil
                }
                return mentions(receipt.relativePath) || mentions(file.lastPathComponent)
                    || (stem.count >= 4 && terms.contains(stem))
            }
            // Never infer design, correctness, keyboard support, Git work or a
            // broad implementation phase merely because some file was written.
            guard writes || builds || tests || launches,
                  !writes || matchingFile,
                  !builds || built, !tests || tested, !launches || observed else { continue }
            state.tasks[index].status = .done
        }
    }

    static func takeCurrentStepReminder(in state: inout AgentRuntime.AgentState) -> String? {
        guard state.planningEnabledStorage == true,
              state.planCurrentStepNudgePendingStorage == true,
              state.planCurrentStepNudgeDeliveredStorage != true else { return nil }
        state.planCurrentStepNudgePendingStorage = false
        guard state.tasks.contains(where: { $0.status != .done }),
              !state.tasks.contains(where: { $0.status == .running }) else { return nil }
        state.planCurrentStepNudgeDeliveredStorage = true
        return currentStepReminder + "\n" + checklist(state)
    }

    static func stepsSinceUpdate(_ state: AgentRuntime.AgentState) -> Int {
        max(0, state.planActionsSinceUpdateStorage ?? 0)
    }

    /// Repeat after three real actions or five active minutes, at the tail.
    /// The reminder does not reset the age shown beside the checklist.
    static func takeFreshnessReminder(in state: inout AgentRuntime.AgentState) -> String? {
        if state.planReceiptProgressStorage == true {
            guard state.planningEnabledStorage == true, state.planCreatedStorage == true,
                  state.tasks.contains(where: { $0.status != .done }),
                  state.planProgressReminderDeliveredStorage != true,
                  (state.planActiveSecondsSinceUpdateStorage ?? 0) >= 600 else { return nil }
            state.planProgressReminderDeliveredStorage = true
            return freshnessReminder + "\n" + checklist(state)
        }
        let age = stepsSinceUpdate(state)
        let lastReminder = state.planFreshnessReminderActionStorage
            ?? (state.planFreshnessReminderDeliveredStorage == true ? 8 : 0)
        guard state.planningEnabledStorage == true, state.planCreatedStorage == true,
              !state.tasks.isEmpty, age - lastReminder >= 3
                || (state.planActiveSecondsSinceReminderStorage ?? 0) >= 300 else { return nil }
        state.planFreshnessReminderDeliveredStorage = true
        state.planFreshnessReminderActionStorage = age
        state.planActiveSecondsSinceReminderStorage = 0
        return freshnessReminder + "\n" + checklist(state)
    }

    /// Only actual provider actions count. This survives Resume and never fires
    /// for a task whose model has already created a plan, including an empty one.
    static func takeMissingPlanReminder(in state: inout AgentRuntime.AgentState) -> String? {
        let actions = max(0, state.planActionsWithoutPlanStorage ?? 0)
        let lastReminder = state.missingPlanReminderActionStorage
            ?? (state.missingPlanReminderDeliveredStorage == true ? min(actions, 8) : 0)
        guard state.planningEnabledStorage == true, state.planCreatedStorage != true,
              actions - lastReminder >= 3 || (state.planActiveSecondsSinceReminderStorage ?? 0) >= 300 else { return nil }
        state.missingPlanReminderDeliveredStorage = true
        state.missingPlanReminderActionStorage = actions
        state.planActiveSecondsSinceReminderStorage = 0
        return missingPlanReminder
    }

    /// A single chance to reconcile the checklist, even if the model leaves
    /// it unfinished again. Plan updates never reset this task-level latch.
    static func takeFinalReminder(in state: inout AgentRuntime.AgentState) -> String? {
        guard state.planningEnabledStorage == true, state.planCreatedStorage == true,
              state.tasks.contains(where: { $0.status != .done }),
              state.planFinalReminderDeliveredStorage != true else { return nil }
        state.planFinalReminderDeliveredStorage = true
        return finalReminder + "\n" + checklist(state)
    }

    static func freshnessLabel(steps: Int) -> String {
        if steps <= 0 { return String(localized: "Updated this step") }
        return String(localized: "Updated \(steps) steps ago")
    }

    static func injection(_ state: AgentRuntime.AgentState?) -> String? {
        guard let state, state.planningEnabledStorage == true else { return nil }
        guard state.planCreatedStorage == true else { return reminder }
        guard !state.tasks.isEmpty else { return nil }
        return planHeader + checklist(state)
    }

    static func checklist(_ state: AgentRuntime.AgentState) -> String {
        state.tasks.enumerated().map { index, item in
            let mark = item.status == .done ? "[x]" : item.status == .running ? "[>]" : "[ ]"
            let title = item.title.split(whereSeparator: \.isWhitespace).joined(separator: " ")
            return "\(index + 1). " + mark + " " + title
        }.joined(separator: "\n")
    }

    /// A delivered plan belongs to that turn permanently. Moving a transient
    /// suffix to the next result removes tokens from an already cached prefix.
    struct Delivery {
        private var lastTailContent: String?
        private var initialReminderDelivered = false
        private var checksPersistedReminder: Bool

        init(resuming: Bool = false) {
            checksPersistedReminder = resuming
        }

        private mutating func retainPersistedReminder(in contents: [String]) {
            guard checksPersistedReminder else { return }
            checksPersistedReminder = false
            initialReminderDelivered = contents.contains { $0.hasSuffix("\n\n" + reminder) }
        }

        private mutating func shouldDeliver(_ text: String?, tail: String?) -> Bool {
            guard let text, let tail else { return false }
            if text == reminder {
                guard !initialReminderDelivered else { return false }
                initialReminderDelivered = true
            }
            return tail != lastTailContent && !tail.hasSuffix("\n\n" + text)
        }

        mutating func deliver(_ text: String?, into messages: inout [Chat.Message]) {
            if checksPersistedReminder {
                retainPersistedReminder(in: messages.filter { $0.role == .user || $0.role == .tool }.map(\.content))
            }
            guard let tail = messages.last, tail.role == .user || tail.role == .tool,
                  shouldDeliver(text, tail: tail.content) else { return }
            messages = injecting(text, into: messages)
            lastTailContent = messages.last?.content
        }

        mutating func deliver(_ text: String?, into messages: inout [GGUFChatMessage]) {
            if checksPersistedReminder {
                retainPersistedReminder(in: messages.filter { $0.role == "user" || $0.role == "tool" }.map(\.content))
            }
            guard let tail = messages.last, tail.role == "user" || tail.role == "tool",
                  shouldDeliver(text, tail: tail.content) else { return }
            messages = injecting(text, into: messages)
            lastTailContent = messages.last?.content
        }
    }

    /// A checklist is an app-owned suffix. At the measured compaction boundary,
    /// older deliveries become stubs and the newest delivery remains exact.
    static func compactedDeliveries(_ contents: [String], preservingPrefix: Int = 0) -> [String] {
        guard let newest = contents.lastIndex(where: { $0.contains("\n\n" + planHeader) }) else { return contents }
        return contents.enumerated().map { index, content in
            guard index >= preservingPrefix, index < newest, let start = content.range(of: "\n\n" + planHeader) else { return content }
            return String(content[..<start.lowerBound]) + "\n\n" + olderPlanStub
        }
    }

    /// Preserve the newest full checklist even when its observation is shortened.
    static func transformingObservation(in content: String, transform: (String) -> String) -> String {
        guard let start = content.range(of: "\n\n" + planHeader) else { return transform(content) }
        return transform(String(content[..<start.lowerBound])) + String(content[start.lowerBound...])
    }

    static func containsTask(_ content: String, task: String) -> Bool {
        content == task || content.hasPrefix(task + "\n\n" + reminder)
            || content.hasPrefix(task + "\n\n" + planHeader)
            || content.hasPrefix(task + "\n\n" + olderPlanStub)
            // A session record behind the task text (templates that need alternating roles).
            || content.hasPrefix(task + "\n\n" + AgentSessionRecord.headerPrefix)
    }

    /// Preserve the role sequence required by the package's template.
    static func injecting(_ text: String?, into messages: [Chat.Message]) -> [Chat.Message] {
        guard let text else { return messages }
        guard let last = messages.indices.last else { return [.user(text)] }
        var projection = messages
        projection[last].content += "\n\n" + text
        return projection
    }
    static func injecting(_ text: String?, into messages: [GGUFChatMessage]) -> [GGUFChatMessage] {
        guard let text else { return messages }
        guard let last = messages.indices.last else { return [GGUFChatMessage(role: "user", content: text)] }
        var projection = messages
        projection[last].content += "\n\n" + text
        if let native = projection[last].nativeContent { projection[last].nativeContent = native + "\n\n" + text }
        return projection
    }
}

struct AgentPlanningToolProvider: AgentRuntime.ToolProvider {
    var definitions: [AgentRuntime.ToolDefinition] {
        [.init(name: AgentPlanning.toolName, description: "Replace the current task plan without changing files.",
               arguments: ["plan": .init(kind: .array, isRequired: true, arrayElementKind: .object),
                           "explanation": .init(kind: .string)],
               permission: .readOnly, maximumOutputBytes: 24 * 1024)]
    }
    static var toolSpecs: [ToolSpec] {
        let fields: [String: any Sendable] = [
            "step": ["type": "string"],
            "status": ["type": "string", "enum": ["pending", "in_progress", "completed"]] as [String: any Sendable]
        ]
        let item: [String: any Sendable] = ["type": "object", "properties": fields,
            "required": ["step", "status"], "additionalProperties": false]
        return [AgentToolbox.spec(name: AgentPlanning.toolName,
            description: "Replace the current plan. One step in_progress at a time.",
            properties: ["plan": ["type": "array", "items": item], "explanation": ["type": "string"]], required: ["plan"])]
    }

    /// An ordinary Chat run with at least one MCP tool offers the plan tool
    /// too. Agent mode decides on its own; a Computer run and a chat with no
    /// action tool get none. A resumed run keeps the tool set it was frozen with.
    static func isOfferedInChat(agentMode: Bool, computerRun: Bool, hasMCPTools: Bool,
                                frozenManifest: AgentRuntime.ToolCapabilityManifest?, isResuming: Bool) -> Bool {
        guard !agentMode, !computerRun, hasMCPTools else { return false }
        guard isResuming else { return true }
        return frozenManifest?.registeredDefinitions.contains { $0.name == AgentPlanning.toolName } == true
    }

    func execute(_ call: AgentRuntime.ToolCall, context: AgentRuntime.ToolExecutionContext) async throws -> AgentRuntime.ToolOutcome {
        try Task.checkCancellation()
        guard call.name == AgentPlanning.toolName else { throw AgentRuntime.ToolError.unknownTool(call.name) }
        let plan = AgentPlanning.keepingOneInProgress(try AgentPlanning.parse(call.arguments))
        let items = plan.items.map {
            AgentPlanning.Item(step: $0.step, status: $0.status == "done" ? "completed" : $0.status)
        }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        let encoded = String(decoding: try encoder.encode(items), as: UTF8.self)
        // The call still succeeds: the model reads the corrected plan and why.
        return .success(plan.demoted.isEmpty ? encoded : encoded + "\n" + AgentPlanning.singleStepNote)
    }
}
