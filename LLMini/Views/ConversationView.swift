import SwiftUI

/// Both visible Stop controls use this captured action. The token belongs to
/// the rendered attempt, including preparation before any run handle exists.
@MainActor
struct ConversationStopAction {
    private let controller: ChatController
    private let thread: ChatThread
    private let runtime: RuntimeCoordinator
    private let token: ChatController.RunControlToken?

    init(controller: ChatController, thread: ChatThread, runtime: RuntimeCoordinator) {
        self.controller = controller; self.thread = thread; self.runtime = runtime
        token = controller.presentationRunControlToken(for: thread, using: runtime)
    }

    @discardableResult
    func callAsFunction() -> Bool { controller.stop(thread: thread, expectedToken: token, using: runtime) }
}

@MainActor
private final class TaskContractReviewRequest: Identifiable {
    let id = UUID()
    let prompt: String
    var continuation: CheckedContinuation<AgentTaskContract?, Never>?
    init(prompt: String) { self.prompt = prompt }
    func finish(_ contract: AgentTaskContract?) {
        let pending = continuation
        continuation = nil
        pending?.resume(returning: contract)
    }
}

struct TaskContractReviewView: View {
    @State private var draft: AgentTaskContractDraft
    @State private var error: String?
    let confirmationTitle: LocalizedStringKey
    let finish: (AgentTaskContract?) -> Void

    init(prompt: String, confirmationTitle: LocalizedStringKey = "Start task", finish: @escaping (AgentTaskContract?) -> Void) {
        self.init(draft: AgentTaskContractDraft(prompt: prompt), confirmationTitle: confirmationTitle, finish: finish)
    }

    init(draft: AgentTaskContractDraft, confirmationTitle: LocalizedStringKey = "Start task", finish: @escaping (AgentTaskContract?) -> Void) {
        _draft = State(initialValue: draft)
        self.confirmationTitle = confirmationTitle
        self.finish = finish
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            Text("Review task requirements").font(.title2)
            Text("Check the recognized requirements before the agent starts. Existing file and command permissions still apply.")
                .foregroundStyle(LLMiniUI.inkMuted)
            ScrollView {
                Form {
                    if draft.isEmpty { Text("No constraints recognized. Add them below or continue with the current permissions.") }
                    if let parsingError = draft.parsingError {
                        Text("Some requirements could not be recognized. Review the fields below.")
                        DisclosureGroup("Details") { Text(parsingError).textSelection(.enabled) }
                    }
                    Section {
                        Toggle("Goal mode", isOn: $draft.goalEnabled)
                        if draft.goalEnabled {
                            Text("Continue until the reviewed file, build or test criteria are verified. Existing permissions still apply.")
                                .font(.callout).foregroundStyle(LLMiniUI.inkMuted)
                            goalLimitField("Time limit (minutes)", text: $draft.goalMinutes)
                            goalLimitField("Execution step limit", text: $draft.goalSteps)
                            goalLimitField("Model attempt limit", text: $draft.goalAttempts)
                            goalLimitField("Unchanged steps before blocking", text: $draft.goalRepeatedStates)
                            Text("Time includes approvals, pauses and time while the app is closed. Steps count dispatched actions, including checks. Attempts count model passes.")
                                .font(.callout).foregroundStyle(LLMiniUI.inkMuted)
                        }
                    }
                    TextField("Allowed files to change — one path per line", text: $draft.mutationPaths, axis: .vertical)
                        .lineLimit(2...5)
                    TextField("Files to read — one path per line", text: $draft.readPaths, axis: .vertical)
                        .lineLimit(2...5)
                    Section("Expected file contents") {
                        Text("These reviewed files are checked automatically for the exact text. Spaces and line breaks are preserved.")
                            .font(.callout).foregroundStyle(LLMiniUI.inkMuted)
                        if draft.fileContents.isEmpty {
                            Text("No file content criteria.").foregroundStyle(LLMiniUI.inkMuted)
                        }
                        ForEach($draft.fileContents) { criterion in
                            fileContentRow(criterion)
                        }
                        Button {
                            draft.fileContents.append(.init())
                        } label: {
                            Label("Add file criterion", systemImage: "plus")
                        }
                        .disabled(draft.fileContents.count >= AgentTaskContract.maximumRequiredFileContents)
                    }
                    Picker("Required command", selection: $draft.command) {
                        Text("None").tag("")
                        Text(verbatim: "swift build").tag("build")
                        Text(verbatim: "swift test").tag("test")
                    }
                    if !draft.command.isEmpty {
                        TextField("Package manifest path", text: $draft.manifest)
                        if draft.command == "test" {
                            TextField("Test filter (optional)", text: $draft.testFilter)
                            TextField("Exact passing test count (with filter)", text: $draft.testCount)
                        }
                    }
                    if !draft.goalEnabled || !draft.actionLimit.isEmpty {
                        TextField("Action limit (optional)", text: $draft.actionLimit)
                    }
                    Toggle("Inspect working diff", isOn: $draft.workingDiff)
                    Toggle("Inspect staged diff", isOn: $draft.stagedDiff)
                }.formStyle(.grouped)
            }
            if let error {
                Text("Check the paths, command, test count and expected file contents.").foregroundStyle(LLMiniUI.danger)
                DisclosureGroup("Details") { Text(error).textSelection(.enabled) }
            }
            HStack {
                Button("Cancel") { finish(nil) }.keyboardShortcut(.cancelAction)
                Spacer()
                Button(confirmationTitle) {
                    do { finish(try draft.validated()) }
                    catch { self.error = error.localizedDescription }
                }.keyboardShortcut(.defaultAction)
            }
        }.padding(24).llminiSheetSize(width: 560, height: 610)
            .background(LLMiniUI.canvas)
    }

    private func goalLimitField(_ title: LocalizedStringKey, text: Binding<String>) -> some View {
        LabeledContent {
            TextField(title, text: text)
                .labelsHidden()
                .multilineTextAlignment(.trailing)
                .frame(width: 84)
        } label: {
            Text(title)
        }
    }

    private func fileContentRow(
        _ criterion: Binding<AgentTaskContractDraft.FileContentDraft>
    ) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(alignment: .firstTextBaseline) {
                TextField("Workspace-relative file path", text: criterion.path)
                    .autocorrectionDisabled()
                Button {
                    draft.fileContents.removeAll { $0.id == criterion.wrappedValue.id }
                } label: {
                    Label("Remove file criterion", systemImage: "minus.circle")
                        .labelStyle(.iconOnly)
                }.buttonStyle(.borderless)
            }
            Text("Expected text (exact match)").font(.callout)
            TextEditor(text: criterion.expectedText)
                .font(.system(.body, design: .monospaced))
                .autocorrectionDisabled()
                .scrollContentBackground(.hidden)
                .padding(6)
                .frame(height: 96)
                .background(LLMiniUI.raised, in: RoundedRectangle(cornerRadius: 6))
                .overlay(RoundedRectangle(cornerRadius: 6).stroke(.quaternary))
                .accessibilityLabel("Expected text (exact match)")
            if criterion.wrappedValue.expectedText.utf8.count > AgentTaskContract.FileContentCriterion.maximumExpectedTextBytes {
                Text("Expected text must be at most 16 KiB. Shorten it before starting.")
                    .font(.callout).foregroundStyle(LLMiniUI.danger)
            }
        }.padding(.vertical, 4)
    }
}
import SwiftData
import AppKit
import Observation

struct ConversationTimelineItem: Identifiable {
    struct ID: Hashable {
        enum Part: Hashable { case content, reasoning }
        let messageIdentity: ObjectIdentifier
        let part: Part
    }

    let message: StoredMessage
    let toolMessages: [StoredMessage]
    /// The assistant record that owns the persisted terminal duration for this
    /// whole user turn. It is attached only to the user timeline item so the
    /// duration header renders before reasoning, tools, and the final answer.
    let runDurationMessage: StoredMessage?
    let assistantPresentation: AssistantMessagePresentation
    let showsAssistantAvatar: Bool
    var reasoningMessages: [StoredMessage] = []

    var id: ID {
        ID(
            // Group membership grows during a run; its first message remains
            // the disclosure's anchor. Rebuilding the row for every member
            // would discard the user's expanded state.
            messageIdentity: ObjectIdentifier(message),
            // A first tool splits a complete assistant row into reasoning and
            // prose. Each part keeps its identity as more messages arrive.
            part: assistantPresentation == .thinkingOnly ? .reasoning : .content
        )
    }
}

/// Steering adds user turns to one run. Keep its plan on the initiating prompt,
/// using the frozen exact goal and creation time before legacy receipt fallback.
@MainActor
enum ConversationTurnRunOwnership {
    static func owner(of record: AgentRunRecord, in turns: [ConversationTimelineTurn]) -> ObjectIdentifier? {
        let runID = record.id.uuidString.lowercased()
        let associated = turns.filter { turn in
            turn.items.contains { item in
                ([item.message] + item.toolMessages + item.reasoningMessages)
                    .contains { $0.toolRunIdentifier == runID }
            }
        }
        guard !associated.isEmpty else { return nil }
        let matching = turns.compactMap { turn -> (ObjectIdentifier, Date)? in
            guard let user = turn.items.first(where: { $0.message.isUser })?.message,
                  user.content == record.goal else { return nil }
            return (turn.id, user.timestamp)
        }
        if let owner = matching.min(by: {
            abs($0.1.timeIntervalSince(record.createdAt)) < abs($1.1.timeIntervalSince(record.createdAt))
        }) { return owner.0 }
        return associated.first?.id
    }
}

/// One stable container per user turn. Its rows keep their existing
/// identities and presentation order while tools and assistant segments grow.
struct ConversationTimelineTurn: Identifiable {
    let id: ObjectIdentifier
    let items: [ConversationTimelineItem]
}

/// Build 156–162 routed Council-child read events through the parent UI sink.
/// Those cards have no child run id (they carry either no id or the parent id),
/// so this migration hides a card only when durable state proves all of the
/// following: it occurred inside a recognized app-owned Council role record,
/// its read-only tool name matches that child's history, and its content
/// matches the child's durable observation. Nothing is deleted; the
/// AgentRunRecord remains available to diagnostics/recovery.
enum LegacyCouncilChildToolPresentationPolicy {
    private static let legacyReadToolNames: Set<String> = [
        "list_files", "read_file", "search_code",
    ]
    private static let councilRoleInstructions = [
        "Develop an independent recommendation for the chair.",
        "Audit the candidate. Identify concrete errors, missing evidence, risks, and a better alternative where needed.",
        "Synthesize the final recommendation for the parent. Resolve disagreements explicitly and do not invent evidence.",
    ]

    static func hiddenMessageIdentities(
        messages: [StoredMessage],
        runRecords: [AgentRunRecord]
    ) -> Set<ObjectIdentifier> {
        let councilParentIDs = Set(runRecords.flatMap { record -> [String] in
            guard record.parentRunIdentifier == nil,
                  let state = record.runtimeState,
                  state.councilConfiguration != nil
            else { return [] }
            // Build 156–162 stamped Council children and their leaked read
            // cards with the supervisor/runtime id, not AgentRunRecord.id.
            // Keep the record id too for the other persisted legacy shape.
            return [
                state.id.uuidString.lowercased(),
                record.id.uuidString.lowercased(),
            ]
        })
        guard !councilParentIDs.isEmpty else { return [] }

        let roleRecords = runRecords.filter { record in
            guard record.kind == "subagent",
                  let parentID = record.parentRunIdentifier,
                  councilParentIDs.contains(parentID.lowercased()),
                  record.goal.hasPrefix("Council question:\n"),
                  councilRoleInstructions.contains(where: {
                      record.goal.contains($0)
                  }),
                  record.runtimeState != nil
            else { return false }
            return true
        }
        guard !roleRecords.isEmpty else { return [] }

        return Set(messages.compactMap { message -> ObjectIdentifier? in
            guard message.isTool,
                  message.toolCallIdentifier == nil,
                  let toolName = message.toolName,
                  legacyReadToolNames.contains(toolName),
                  !message.content.isEmpty
            else { return nil }

            // The legacy parent sink used two shapes across these builds:
            // early cards had no run id, while the released Build 152+ sink
            // stamped the Council parent's id (not the child id). Accept only
            // those two proven shapes. A card owned by any unrelated run must
            // remain visible even if its text happens to match child evidence.
            if let runIdentifier = message.toolRunIdentifier,
               !councilParentIDs.contains(runIdentifier.lowercased()) {
                return nil
            }

            let belongsToCouncilChild = roleRecords.contains { record in
                guard message.timestamp >= record.createdAt,
                      message.timestamp <= record.updatedAt,
                      let history = record.runtimeState?.toolHistory
                else { return false }
                return history.contains { result in
                    guard result.toolName == toolName else { return false }
                    if let outcome = message.toolOutcomeKind,
                       outcome != result.outcomeKind {
                        return false
                    }
                    return result.content.contains(message.content)
                        || result.content.contains(
                            "digest=\(observationDigest(message.content))"
                        )
                }
            }
            return belongsToCouncilChild ? ObjectIdentifier(message) : nil
        })
    }

    /// Mirrors the stable non-security digest stored in the durable child
    /// observation. Keeping it local avoids constructing fake runtime errors
    /// merely to identify an old presentation card.
    private static func observationDigest(_ value: String) -> String {
        var hash: UInt64 = 14_695_981_039_346_656_037
        for byte in value.utf8 {
            hash ^= UInt64(byte)
            hash &*= 1_099_511_628_211
        }
        return String(format: "%016llx", hash)
    }
}

/// The two facts that can change live row topology. Text stays with the leaf.
struct LiveAssistantShape: Equatable {
    let hasReasoning: Bool
    let hasAnswer: Bool
    init(_ parsed: ThinkingParser.Result) {
        hasReasoning = !AssistantReasoningText.value(parsed).isEmpty
        hasAnswer = !AssistantTranscriptPresentationPolicy.visibleAnswer(parsed.answer).isEmpty
    }
}

enum ConversationTimeline {
    static func items(
        from sortedMessages: [StoredMessage],
        runRecords: [AgentRunRecord] = []
    ) -> [ConversationTimelineItem] {
        turns(from: sortedMessages, runRecords: runRecords).flatMap(\.items)
    }

    static func turns(
        from sortedMessages: [StoredMessage],
        runRecords: [AgentRunRecord] = [],
        streamingMessage: StoredMessage? = nil,
        streamingShape: LiveAssistantShape? = nil
    ) -> [ConversationTimelineTurn] {
        #if DEBUG
        ConversationRenderProbe.record("timeline")
        #endif
        let hiddenLegacyCouncilTools = LegacyCouncilChildToolPresentationPolicy
            .hiddenMessageIdentities(
                messages: sortedMessages,
                runRecords: runRecords
            )
        var result: [ConversationTimelineTurn] = []
        var turn: [StoredMessage] = []

        func appendTurn() {
            guard let first = turn.first else { return }
            result.append(ConversationTimelineTurn(
                id: ObjectIdentifier(first),
                items: orderedTurn(turn, streamingMessage: streamingMessage, streamingShape: streamingShape)
            ))
            turn.removeAll(keepingCapacity: true)
        }

        for message in sortedMessages where
            !hiddenLegacyCouncilTools.contains(ObjectIdentifier(message))
                && !(message.isTool && message.toolChildRunIdentifier != nil
                    && message.toolName != SubagentToolProvider.toolName) {
            if message.isUser, !turn.isEmpty {
                appendTurn()
            }
            turn.append(message)
        }
        appendTurn()
        return result
    }

    private static func orderedTurn(
        _ messages: [StoredMessage], streamingMessage: StoredMessage? = nil,
        streamingShape: LiveAssistantShape? = nil
    ) -> [ConversationTimelineItem] {
        let tools = messages.filter(\.isTool)
        let assistants = messages.filter { !$0.isUser && !$0.isTool }
        let durationMessage = assistants.last(where: {
            $0.totalDurationSeconds != nil
        }) ?? assistants.last
        guard messages.contains(where: \.isUser),
              !tools.isEmpty,
              !assistants.isEmpty
        else {
            return messages.map {
                completeItem(
                    for: $0,
                    runDurationMessage: $0.isUser ? durationMessage : nil
                )
            }
        }

        // Stored order is the order of the passes and their tool results.
        // Only parser-identified thinking belongs in a reasoning disclosure;
        // prose before a tool is still an answer, including in saved chats.
        return messages.flatMap { message -> [ConversationTimelineItem] in
            if message.isUser || message.isTool {
                return [completeItem(for: message,
                    runDurationMessage: message.isUser ? durationMessage : nil)]
            }
            let shape = message === streamingMessage
                ? (streamingShape ?? LiveAssistantShape(message.parsedThinking))
                : LiveAssistantShape(message.parsedThinking)
            var parts: [ConversationTimelineItem] = []
            if shape.hasReasoning {
                parts.append(ConversationTimelineItem(
                    message: message, toolMessages: [], runDurationMessage: nil,
                    assistantPresentation: .thinkingOnly, showsAssistantAvatar: false,
                    reasoningMessages: [message]
                ))
            }
            if shape.hasAnswer
                || (message === assistants.last && parts.isEmpty) {
                parts.append(ConversationTimelineItem(
                    message: message, toolMessages: [], runDurationMessage: nil,
                    assistantPresentation: .answerOnly, showsAssistantAvatar: parts.isEmpty
                ))
            }
            return parts
        }
    }

    private static func completeItem(
        for message: StoredMessage,
        runDurationMessage: StoredMessage? = nil
    ) -> ConversationTimelineItem {
        ConversationTimelineItem(
            message: message,
            toolMessages: message.isTool ? [message] : [],
            runDurationMessage: runDurationMessage,
            assistantPresentation: .complete,
            showsAssistantAvatar: true
        )
    }
}

/// A contiguous stretch of tools and real reasoning between visible prose.
/// The first item's identity survives streaming and subsequent tool results.
struct WorkTraceFold: Equatable, Identifiable {
    let id: ConversationTimelineItem.ID
    let itemIDs: Set<ConversationTimelineItem.ID>
    let stepCount: Int
    let containsReasoning: Bool
    let isLive: Bool
    let isExpanded: Bool

    var reasoningLimitReceipts: [ReasoningLimitReceipt] = []

    var hiddenItemIDs: Set<ConversationTimelineItem.ID> { isExpanded ? [] : itemIDs }
    var isStandaloneReasoning: Bool { stepCount == 0 && itemIDs.count == 1 }

    var summary: String {
        let text = baseSummary
        guard containsReasoning, let caption = ReasoningLimitReceipt.cutCaption(reasoningLimitReceipts) else { return text }
        return text + " · " + caption
    }

    private var baseSummary: String {
        if stepCount == 0 { return String(localized: "Reasoned") }
        if containsReasoning {
            return stepCount == 1 ? String(localized: "Reasoned, called 1 tool")
                : String(localized: "Reasoned, called \(stepCount) tools")
        }
        return stepCount == 1 ? String(localized: "Called 1 tool")
            : String(localized: "Called \(stepCount) tools")
    }
}

enum WorkTracePresentationPolicy {
    /// Summaries and user answers stay visible outside folded work steps.
    static let unfoldedToolNames: Set<String> = [
        "agent_completed", "agent_failed", "generation_notice", MCPSkillBindingPolicy.noticeToolName,
        "media_preparation", "computer_preparation",
        "context_compaction", "checkpoint_rollback", CouncilToolProvider.toolName,
        SubagentToolProvider.toolName,
        "ask_user",
    ]

    static func folds(
        items: [ConversationTimelineItem],
        isLive: Bool,
        expandedGroupIDs: Set<ConversationTimelineItem.ID> = [],
        streamingMessage: StoredMessage? = nil,
        streamingShape: LiveAssistantShape? = nil
    ) -> [WorkTraceFold] {
        var result: [WorkTraceFold] = []
        var pending: [ConversationTimelineItem] = []

        func flush(isCurrent: Bool) {
            guard let first = pending.first else { return }
            result.append(WorkTraceFold(
                id: first.id, itemIDs: Set(pending.map(\.id)),
                stepCount: pending.filter { $0.message.isTool }
                    .reduce(0) { $0 + max(1, $1.toolMessages.count) },
                containsReasoning: pending.contains { $0.assistantPresentation == .thinkingOnly },
                isLive: isCurrent,
                isExpanded: isCurrent || expandedGroupIDs.contains(first.id),
                reasoningLimitReceipts: pending.filter { $0.assistantPresentation == .thinkingOnly }.flatMap { $0.message.reasoningLimitReceipts }
            ))
            pending.removeAll(keepingCapacity: true)
        }

        for item in items {
            if item.assistantPresentation == .thinkingOnly
                || (item.message.isTool && !unfoldedToolNames.contains(item.message.toolName ?? "")) {
                pending.append(item)
            } else if item.message === streamingMessage, let streamingShape {
                if streamingShape.hasAnswer { flush(isCurrent: false) }
            } else if !item.message.isUser && !item.message.isTool,
                      item.message.parsedThinking.answer
                        .trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                // A pending pass is not a new prose paragraph. Keep the
                // current group open during the next prompt's processing.
                continue
            } else {
                flush(isCurrent: false)
            }
        }
        flush(isCurrent: isLive)
        return result
    }
}

struct WorkTraceFoldRow: View {
    let fold: WorkTraceFold
    /// The whole turn's duration appears once, beside its first group.
    var caption: String?
    let toggle: () -> Void
    @State private var hovering = false
    @Environment(\.colorSchemeContrast) private var contrast

    var body: some View {
        Button(action: toggle) {
            HStack(spacing: LLMiniUI.Space.md) {
                Image(systemName: "chevron.right")
                    .font(.system(size: 9, weight: .semibold))
                    .rotationEffect(.degrees(fold.isExpanded ? 90 : 0))
                    .frame(width: 11)
                Text(verbatim: fold.summary)
                    .font(LLMiniType.body)
                    .lineLimit(1).truncationMode(.tail)
                Spacer(minLength: LLMiniUI.Space.sm)
                if let caption {
                    Text(verbatim: caption)
                        .font(LLMiniType.caption)
                        .monospacedDigit()
                        .lineLimit(1)
                }
            }
            // A service row is one muted line; it brightens under the pointer.
            .foregroundStyle(hovering ? LLMiniUI.textSecondary
                : RunMarkPalette.mutedText(increasedContrast: contrast == .increased))
            .frame(minHeight: 28)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .onHover { hovering = $0 }
        .conversationGeometrySurface("work-trace-fold")
        .help(fold.isExpanded ? String(localized: "Hide the steps") : String(localized: "Show every step"))
        .accessibilityIdentifier("agent-work-trace-fold")
        .accessibilityValue(fold.isExpanded ? String(localized: "Expanded") : String(localized: "Collapsed"))
    }
}

private struct ContextualSkillCreationSeed: Identifiable {
    let id = UUID()
    let request: String
}

/// Everything that gives a prepared Send its meaning is checked again after
/// loading. A model load never grants new workspace or Computer authority.
struct ComposerSubmissionContext: Equatable {
    let threadIdentity: ObjectIdentifier
    let model: DiscoveredModel?
    let selectionRevision: UInt64
    let modelRoute: ChatModelRouteStamp?
    let projectPath: String?
    let projectBookmark: Data?
    let projectIdentifier: String?
    let folderEnabled: Bool
    let agentEnabled: Bool
    let mcpSelection: String
    let accessMode: WorkspaceAccessMode
    let projectAccessModeStorage: String?
    let councilEnabled: Bool
    let councilRoles: [String]
    let systemPrompt: String
    let generation: ChatGenerationSettings
    let historyLimit: Int
    let reasoning: ReasoningStrength
    let memoryFlags: [Bool]
    let computerTarget: ComputerWindowIdentity?
    let computerPermissions: ComputerPermissionState?
    let computerAppAccess: ComputerAppAccess?
    let computerAppPermissions: ComputerPermissionState?

    @MainActor
    init(thread: ChatThread, library: ModelLibrary, runtime: RuntimeCoordinator, routing: ChatModelRouting? = nil, presentationOnly: Bool = false) {
        threadIdentity = ObjectIdentifier(thread)
        model = routing == nil ? library.selectedModel : presentationOnly
            ? routing?.presentationModel(for: thread, library: library) : (try? routing?.model(for: thread, library: library))
        modelRoute = presentationOnly ? routing?.presentationRoute(for: thread, library: library)
            : (try? routing?.route(for: thread, library: library))
        selectionRevision = modelRoute?.choiceRevision == nil ? library.selectionRevision : 0
        projectPath = thread.projectPath
        projectBookmark = thread.projectBookmarkData
        projectIdentifier = thread.projectIdentifierStorage
        folderEnabled = thread.projectContextEnabled
        agentEnabled = thread.agentMode
        mcpSelection = runtime.mcpProjectSettings.registry.selectionSignature(chat: thread.id)
        accessMode = thread.workspaceAccessMode
        projectAccessModeStorage = thread.projectAccessModeStorage
        councilEnabled = thread.councilEnabled
        councilRoles = [thread.councilExpertPresetID, thread.councilCriticPresetID, thread.councilChairPresetID]
        systemPrompt = thread.systemPrompt
        generation = ChatGenerationSettings(thread: thread)
        historyLimit = thread.historyLimit
        reasoning = thread.reasoningStrength
        memoryFlags = [thread.agentInstructionsEnabled, thread.userMemoryEnabled, thread.projectMemoryEnabled]
        computerTarget = presentationOnly ? runtime.computerUse.presentationTarget(for: thread.runtimeDescriptor)
            : runtime.computerUse.target(for: thread.runtimeDescriptor)
        computerPermissions = computerTarget == nil ? nil : runtime.computerUse.permissionState
        computerAppAccess = runtime.computerApps.access(for: thread.runtimeDescriptor)
        computerAppPermissions = computerAppAccess == nil ? nil : runtime.computerApps.permissionState
    }
}

/// One explanation and at most one recovery action for a saved task. A broad
/// resumable status is not evidence that the context window was exhausted.
struct ConversationRecoveryPresentation: Equatable {
    enum Action: Equatable { case resume, compactAndContinue }
    let title: String
    let detail: String?
    let systemImage: String
    let action: Action?
    let isCritical: Bool

    static func make(status: AgentRunStatus, state: AgentRuntime.AgentState?,
                     lastError: String?, canResume: Bool, canCompact: Bool) -> Self {
        let detail = lastError.flatMap {
            $0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ? nil : $0
        }
        if let state,
           let unknown = AgentRuntime.InterruptedToolCallPolicy.firstUnknownSideEffect(in: state) {
            return .init(title: state.computerUnknownOutcomeStorage != nil
                || state.computerOperation(for: unknown.call.name) != nil
                ? String(localized: "Computer action needs review") : String(localized: "Task outcome needs review"),
                detail: unknown.result?.content ?? String(localized: "The previous action may have run before the task stopped."),
                systemImage: "exclamationmark.shield", action: canResume ? .resume : nil, isCritical: true)
        }
        if let reason = state?.computerRecoveryStorage {
            return .init(title: String(localized: "Computer task paused"), detail: reason.message,
                systemImage: "pause.circle", action: canResume ? .resume : nil, isCritical: true)
        }
        if let outcome = state?.goalProgress?.outcome, outcome.kind == .blocked {
            return .init(title: String(localized: "Goal blocked"),
                detail: detail ?? AgentGoalExecutionPolicy.report(outcome), systemImage: "exclamationmark.triangle",
                action: canResume ? .resume : nil, isCritical: true)
        }
        if status == .incomplete {
            let keys = state?.unconfirmedAtFinishStorage ?? []
            let summary: String? = keys.isEmpty ? nil
                : AgentRuntime.AgentCompletionGate.unconfirmedMessage(keys)
            let missingPaths: [String] = state.map { state in
                let verifiedPaths = state.verifiedRequiredArtifactPaths
                return state.requiredArtifactPaths.filter { !verifiedPaths.contains($0) }
                    .prefix(AgentRequiredArtifactVerifier.maximumPaths).map { String($0.prefix(512)) }
            } ?? []
            let segmentDetail = canResume ? state.flatMap(AgentActionBudgetPolicy.explicitSegmentExplanation) : nil
            let diagnostics: [String] = [detail, summary, segmentDetail].compactMap { $0 }
            let lines: [String] = diagnostics.enumerated().filter { index, value in
                !diagnostics.prefix(index).contains(value)
            }.map(\.element) + missingPaths
            return .init(title: String(localized: "Incomplete"),
                detail: lines.isEmpty ? nil : lines.joined(separator: "\n"),
                systemImage: "exclamationmark.circle", action: canResume ? .resume : nil, isCritical: true)
        }
        let reason = state?.executionTrace.reversed().compactMap(\.stopReason).first
        let isExplicitContextPause = status == .pausedResumable || status == .pausedForContext
        if isExplicitContextPause, let shortage = state?.contextMemoryShortageStorage {
            return .init(title: shortage.allocationFailureDetail == nil
                ? String(localized: "Agent paused — not enough memory") : String(localized: "Agent paused — memory allocation failed"),
                detail: shortage.detail, systemImage: "memorychip",
                action: canResume ? .resume : canCompact ? .compactAndContinue : nil, isCritical: true)
        }
        if isExplicitContextPause,
           state?.stopReason != .maximumSteps,
           reason == .budgetExceeded || reason == .compactionFailed
                || (reason == nil && status == .pausedForContext) {
            let continuationDetails: [String] = [detail,
                canCompact ? state.flatMap(AgentActionBudgetPolicy.explicitSegmentExplanation) : nil
            ].compactMap { $0 }
            return .init(title: reason == .compactionFailed
                ? String(localized: "Task paused — context recovery failed") : String(localized: "Task paused — context limit reached"),
                detail: continuationDetails.isEmpty ? nil : continuationDetails.joined(separator: "\n"),
                systemImage: "rectangle.compress.vertical",
                action: canCompact ? .compactAndContinue : nil, isCritical: true)
        }
        if state?.councilConfiguration != nil {
            let completed = state?.councilReviewReceipt != nil || state?.councilFlowStorage?.chairAnswer != nil
            let isGeneral = CouncilExecutionPolicy.isGeneralCouncilState(state)
            return .init(title: String(localized: "Council paused"), detail: completed
                ? (isGeneral ? String(localized: "The saved Chair answer is ready to restore.")
                    : String(localized: "The review is complete; parent synthesis is paused with its state saved."))
                : (state?.councilFlowStorage != nil ? String(localized: "Resume continues the first unfinished role.") : String(localized: "Not all three roles completed. Resume restarts from Expert.")),
                systemImage: "pause.circle", action: canResume ? .resume : nil, isCritical: false)
        }
        let title: String
        if status == .pausedByUser { title = String(localized: "Task paused") }
        else if reason == .toolFailure { title = String(localized: "Task paused — operation failed") }
        else if reason == .modelRestoreLimitReached { title = String(localized: "Task paused — model recovery limit reached") }
        else if reason == .modelUnloaded { title = String(localized: "Task paused — model unavailable") }
        else if state?.stopReason == .maximumSteps { title = String(localized: "Task paused — action limit reached") }
        else { title = String(localized: "Task interrupted") }
        let segmentDetail = status == .pausedByUser ? nil : state.flatMap(AgentActionBudgetPolicy.segmentStopExplanation)
        return .init(title: title, detail: segmentDetail ?? detail ?? String(localized: "The task's runtime state is saved."),
            systemImage: status == .pausedByUser ? "pause.circle" : "arrow.clockwise.circle",
            action: canResume ? .resume : nil, isCritical: reason == .toolFailure)
    }
}

enum ComposerSubmissionError: LocalizedError {
    case changed, unavailable, replacementRequired, rejected, busy
    case unsupportedAttachments, unsupportedTools, unsupportedComputerModel, unsupportedVisualComputerModel

    var errorDescription: String? {
        switch self {
        case .changed:
            return String(localized: "The draft, model, or task settings changed while loading. Review the draft and send again.")
        case .unavailable:
            return String(localized: "Choose an available local model in the sidebar. Your draft is saved.")
        case .replacementRequired:
            return String(localized: "Unload the current model before sending with the selected model. Your draft is saved.")
        case .rejected:
            return String(localized: "The message could not be sent. Review the task settings and try again. Your draft is saved.")
        case .busy:
            return String(localized: "Wait for the current model operation to finish, then send again. Your draft is saved.")
        case .unsupportedAttachments:
            return String(localized: "The selected model cannot read these image or video attachments. Choose a compatible model or remove them. Your draft is saved.")
        case .unsupportedTools:
            return String(localized: "A compatible tool format has not been recognized for this model. Choose a model with recognized tool support, or turn off file tools. Your draft is saved.")
        case .unsupportedComputerModel:
            return String(localized: "A compatible tool format has not been recognized for this model. Choose a model with recognized tool support, or switch to Chat only. Your draft is saved.")
        case .unsupportedVisualComputerModel:
            return String(localized: "Visual Computer requires a model that declares tools and image input. Use accessible text or choose a compatible model. Your draft is saved.")
        }
    }
}

/// Rejects a selected model without positive capability evidence before loading or replacing any
/// weights. Documents are extracted locally and do not require model vision.
enum ComposerModelCompatibilityPolicy {
    static func validate(
        model: DiscoveredModel,
        requiresTools: Bool,
        requiresCouncil: Bool = false,
        requiresComputer: Bool = false,
        computerRequiresVision: Bool = false,
        hasImages: Bool,
        hasVideos: Bool
    ) throws {
        try ExternalAgentProtocol.validate(model: model, agent: requiresTools, council: requiresCouncil,
            computer: requiresComputer, media: hasImages || hasVideos)
        if DefaultToolProtocol.selected(for: model) {
            if requiresComputer {
                throw computerRequiresVision ? ComposerSubmissionError.unsupportedVisualComputerModel
                    : ComposerSubmissionError.unsupportedComputerModel
            }
            if requiresTools && (hasImages || hasVideos) { throw ComposerSubmissionError.unsupportedAttachments }
        }
        switch ModelCapabilityAdmissionPolicy.failure(
            capabilities: model.runtimeCapabilities,
            requiresTools: requiresTools,
            requiresComputer: requiresComputer,
            computerRequiresVision: computerRequiresVision,
            hasImages: hasImages,
            hasVideos: hasVideos
        ) {
        case .computerRequiresTools:
            throw ComposerSubmissionError.unsupportedComputerModel
        case .computerRequiresToolsAndVision:
            throw ComposerSubmissionError.unsupportedVisualComputerModel
        case .toolCallingRequired:
            throw ComposerSubmissionError.unsupportedTools
        case .imageInputRequired, .videoInputRequired:
            throw ComposerSubmissionError.unsupportedAttachments
        case nil:
            return
        }
    }
}

/// Shares the actual load-to-send boundary with tests, without loading weights
/// or replacing the controller's own send and approval checks.
@MainActor
final class ComposerSubmissionCoordinator {
    private var isSubmitting = false

    func submit(
        model: DiscoveredModel,
        loadedModelIdentifier: () -> String?,
        loadedRuntimeMatches: () -> Bool = { true },
        load: (DiscoveredModel) async throws -> Void,
        unload: (() async throws -> Void)? = nil,
        isCurrent: () -> Bool,
        isRuntimeAvailable: () -> Bool = { true },
        validateSelection: () throws -> Void = {},
        validate: () async throws -> Void = {},
        send: () -> Bool
    ) async throws -> Bool {
        guard !isSubmitting else { return false }
        isSubmitting = true
        defer { isSubmitting = false }
        try Task.checkCancellation()
        guard model.canLoadInChat else { throw ComposerSubmissionError.unavailable }
        guard isCurrent() else { throw ComposerSubmissionError.changed }
        guard isRuntimeAvailable() else { throw ComposerSubmissionError.busy }
        try validateSelection()
        if let loaded = loadedModelIdentifier(), loaded != model.id || !loadedRuntimeMatches() {
            guard let unload else { throw ComposerSubmissionError.replacementRequired }
            try await unload()
            try Task.checkCancellation()
            guard isCurrent() else { throw ComposerSubmissionError.changed }
            guard isRuntimeAvailable() else { throw ComposerSubmissionError.busy }
            guard loadedModelIdentifier() == nil else { throw ComposerSubmissionError.unavailable }
        }
        if loadedModelIdentifier() == nil {
            try await load(model)
        }
        try Task.checkCancellation()
        guard isCurrent() else { throw ComposerSubmissionError.changed }
        guard isRuntimeAvailable() else { throw ComposerSubmissionError.busy }
        guard loadedModelIdentifier() == model.id, loadedRuntimeMatches() else {
            throw ComposerSubmissionError.unavailable
        }
        try await validate()
        try Task.checkCancellation()
        guard isCurrent() else { throw ComposerSubmissionError.changed }
        guard isRuntimeAvailable(), loadedModelIdentifier() == model.id, loadedRuntimeMatches() else {
            throw ComposerSubmissionError.busy
        }
        guard send() else { throw ComposerSubmissionError.rejected }
        return true
    }
}

/// Memoizes topology during append-only live delivery. Mutable message content
/// remains observed by its row; it never becomes a transcript-wide dependency.
@Observable private final class TranscriptTopologyRevision { var value: UInt64 = 0 }

@MainActor private final class LiveTranscriptProjection {
    private let topologyRevision = TranscriptTopologyRevision()
    private var observationLifetime = UUID()
    private weak var streamingMessage: StoredMessage?
    private var streamingShape: LiveAssistantShape?
    private var phaseObservationLifetime = UUID()
    private struct Key: Equatable {
        let threadID: UUID
        let owner: ObjectIdentifier
        let topologyRevision: UInt64
        let count: Int
        let first: ObjectIdentifier?
        let last: ObjectIdentifier?
        let generating: Bool
    }
    struct Snapshot {
        let sorted: [StoredMessage]
        let turns: [ConversationTimelineTurn]
        let items: [ConversationTimelineItem]
        let assistant: StoredMessage?
        let streamingShape: LiveAssistantShape?
        let revision: ConversationScrollRevision
        let topologyRevision: UInt64
    }
    private var key: Key?
    private var value: Snapshot?
    func clear() {
        observationLifetime = UUID(); phaseObservationLifetime = UUID()
        streamingMessage = nil; streamingShape = nil; key = nil; value = nil
    }
    private func prepareStreamingMessage(_ message: StoredMessage?) {
        guard streamingMessage !== message else { return }
        phaseObservationLifetime = UUID(); streamingMessage = message; streamingShape = nil
        if message != nil { refreshStreamingShape(notify: false) }
    }
    private func refreshStreamingShape(notify: Bool) {
        guard let message = streamingMessage else { return }
        let lifetime = phaseObservationLifetime
        let next = withObservationTracking {
            LiveAssistantShape(message.parsedThinking)
        } onChange: { [weak self] in
            Task { @MainActor [weak self] in
                guard let self, self.phaseObservationLifetime == lifetime else { return }
                self.refreshStreamingShape(notify: true)
            }
        }
        if streamingShape != next {
            streamingShape = next
            if notify { topologyRevision.value &+= 1 }
        }
    }
    func snapshot(_ thread: ChatThread, generating: Bool) -> Snapshot {
        let messages = thread.messages
        let next = Key(threadID: thread.id, owner: ObjectIdentifier(thread),
            topologyRevision: topologyRevision.value, count: messages.count,
            first: messages.first.map(ObjectIdentifier.init), last: messages.last.map(ObjectIdentifier.init),
            generating: generating)
        if key == next, let value { return value }
        if key?.owner != next.owner { observationLifetime = UUID() }
        let watchedLifetime = observationLifetime
        // Arm the live-byte watch separately. Only a reasoning/answer presence
        // transition invalidates topology; ordinary deltas rearm this small watch
        // on the main actor and share the existing parsed-content cache.
        let candidate: StoredMessage?
        if generating {
            let sorted = thread.sortedMessages
            candidate = sorted.lastIndex(where: \.isUser).flatMap { user in
                sorted.dropFirst(user + 1).last { !$0.isUser && !$0.isTool }
            }
        } else { candidate = nil }
        prepareStreamingMessage(candidate)
        // Track the actual classifier inputs, including middle-message metadata,
        // relationships, finished contents and legacy child-run attribution.
        // The streaming assistant's bytes remain exclusively observed by its leaf.
        let snapshot = withObservationTracking {
        let sorted = thread.sortedMessages
        let assistant = sorted.lastIndex(where: \.isUser).flatMap { user in
            sorted.dropFirst(user + 1).last(where: { !$0.isUser && !$0.isTool })
        }
        let turns = ConversationTimeline.turns(from: sorted, runRecords: thread.runRecords,
            streamingMessage: generating ? assistant : nil,
            streamingShape: generating ? streamingShape : nil)
        let items = turns.flatMap(\.items)
        let revision = ConversationScrollRevision(itemCount: items.count, lastItemID: items.last?.id,
            lastUserMessageIdentity: sorted.last(where: \.isUser).map(ObjectIdentifier.init),
            groupedMessageCount: items.reduce(0) { $0 + $1.toolMessages.count + $1.reasoningMessages.count }
                + sorted.filter { $0.isTool && $0.toolChildRunIdentifier != nil
                    && $0.toolName != SubagentToolProvider.toolName }.count)
        return Snapshot(sorted: sorted, turns: turns, items: items, assistant: assistant,
            streamingShape: generating ? streamingShape : nil, revision: revision, topologyRevision: next.topologyRevision)
        } onChange: { [weak self] in
            // Observation fires before the mutation. Publish after it commits;
            // no observed state is written by body, layout or periodic leaves.
            Task { @MainActor [weak self] in
                guard let self, self.observationLifetime == watchedLifetime else { return }
                self.topologyRevision.value &+= 1
            }
        }
        key = next; value = snapshot
        return snapshot
    }
}

/// Parent state read to draw: rollbackInProgress and the three expansion sets
/// are keyed, with command-choice eligibility, owner identities and pass handles.
/// editingMessage/rewindTarget/rollbackTargetRunIdentifier/showsRollbackConfirmation
/// are written only by actions. Their State bindings keep the same ownership.
/// Other sheets/composer/viewport state is outside this closure; copied/speech,
/// tool and summary disclosures are leaf State. Model reads are observed
/// inside the boundary. New non-observed draw inputs must join this key.
private struct StableTranscript<Content: View>: View, Equatable {
    struct Key: Equatable {
        let topology: UInt64
        let revision: ConversationScrollRevision
        let owners: [ObjectIdentifier]
        let reader: GenerationTokenProgress.Reader.Identity?
        let structured: Bool
        let active: Bool
        let activity: RunActivityPresentation?
        let status: AgentRunStatus?
        let question: UUID?
        let approval: UUID?
        let commandChoice: UUID?
        let retry: Bool
        let rollback: Bool
        let expanded: Set<ConversationTimelineItem.ID>
        let expandedLive: Set<ConversationTimelineItem.ID>
        let reasoning: Set<ObjectIdentifier>
        /// What the reader opened in the feed, and where the newest run stands.
        var feed: UInt64 = 0
        var live = FeedLiveState()
        /// The chat has a scheduled task ahead; its card follows the feed.
        var upcoming = false
    }
    let key: Key
    @ViewBuilder let content: () -> Content
    nonisolated static func == (lhs: Self, rhs: Self) -> Bool { lhs.key == rhs.key }
    var body: some View { content() }
}

struct ConversationView: View {
    @Environment(RuntimeCoordinator.self) private var runtime
    @Environment(ModelLibrary.self) private var modelLibrary
    @Environment(ChatStore.self) private var chatStore
    @Environment(\.chatModelRouting) private var modelRouting
    @Environment(\.knowledgeApplication) private var knowledgeApplication
    @Environment(\.scheduledTasks) private var scheduledTasks

    let thread: ChatThread
    let controller: ChatController
    let bottomDockHeight: CGFloat
    let agentBarLayout: AgentBarLayout

    @State private var projectRebindRequest: ProjectRebindRequest?
    @State private var scheduledNoticeTask: Task<Void, Never>?
    @State private var scheduledNoticeBusy: UUID?
    @State private var scheduledNoticeErrors: [UUID: String] = [:]
    @State private var editingMessage: StoredMessage?
    @State private var showsRollbackConfirmation = false
    @State private var rollbackTargetRunIdentifier: String?
    @State private var rewindTarget: StoredMessage?
    @State private var rollbackResult: String?
    @State private var rollbackInProgress = false
    @State private var traceRecord: AgentRunRecord?
    @State private var handoffAfterTrace: (recordID: UUID, runID: RunSupervisor.RunID)?
    @State private var handoffRecord: AgentRunRecord?
    @State private var goalClarifications: [UUID: String] = [:]
    @State private var scrollPolicy = ConversationScrollState()
    @State private var transcriptViewportWidth: CGFloat?
    @State private var projectChooserRequest: UUID?
    @State private var contextualSkillCreation: ContextualSkillCreationSeed?
    @State private var contextualSkillMessage: String?
    @State private var showsMCPServers = false
    @State private var showsSkills = false
    @State private var showsScheduleTask = false
    @State private var showsContextInspector = false
    @State private var composerSubmission = ComposerSubmissionCoordinator()
    @State private var continuationTask: Task<Void, Never>?
    @State private var continuationError: String?
    @State private var transcriptProjection = LiveTranscriptProjection()
    @State private var contractReview: TaskContractReviewRequest?
    @State private var reviewBeforeSending = false
    // A first tool separates reasoning from its answer row. The user's
    // disclosure choice belongs to the message, not either temporary layout.
    @State private var expandedReasoningMessages: Set<ObjectIdentifier> = []
    // Separate choices ensure a live turn ends with every group folded.
    @State private var expandedTraceGroups: Set<ConversationTimelineItem.ID> = []
    @State private var expandedLiveTraceGroups: Set<ConversationTimelineItem.ID> = []
    // The feed: which steps, thoughts, commands and files the reader opened.
    @State private var feedExpansion = FeedExpansion()
    @State private var feedCache = FeedDerivedCache()
    @State private var feedFullText: TranscriptFullText?
    /// "Continue with a note" puts the caret into the composer.
    @State private var noteFocusRequest: UUID?
    /// A step chosen in the plan's popover: the feed scrolls to its row.
    @State private var planScrollRequest: PlanScrollRequest?
    @Environment(\.openScheduledTask) private var openScheduledTask

    private var engine: LLMEngine { runtime.engine }
    private var composerContext: ComposerSubmissionContext {
        .init(thread: thread, library: modelLibrary, runtime: runtime, routing: modelRouting)
    }
    /// The composer counts against the loaded model's actual window in both
    /// modes. The Agent's smaller prompt budget is an internal compaction
    /// threshold; showing it as the limit read as a wrong context size.
    private var composerContextMeter: ContextMeterPresentation {
        // This chat's own bound, whichever chat's run the engine served last.
        // `contextTokens == 0` says no live cache holds the conversation; the
        // next turn still reads all of it, so the composer shows its last
        // measured size, and the bare window only before any measured reply.
        let used = thread.contextTokens > 0 ? thread.contextTokens
            : Self.lastMeasuredContextTokens(thread: thread, engine: engine) ?? 0
        return ContextMeterPresentation(usedTokens: used,
            contextLimit: isComposerModelLoaded
                ? engine.loadedContextWindowTokens.map { LLMEngine.cappedContext($0, cap: thread.contextCapTokens) } : nil,
            leavesOutEarlierReasoning: !thread.agentMode && thread.thinkingEnabled
                && engine.chatDropsEarlierThoughts(thinkingEnabled: true))
    }

    /// The size the conversation's last measured pass left: its prompt and
    /// what it generated, from the measurements saved with the last run. A
    /// Chat reply's thought leaves it when the loaded model's next request
    /// leaves the thought out, as on the live meter.
    static func lastMeasuredContextTokens(thread: ChatThread, engine: LLMEngine) -> Int? {
        guard !thread.messages.isEmpty,
              let record = thread.runRecords.filter({ $0.parentRunIdentifier == nil })
                .max(by: { $0.createdAt < $1.createdAt }),
              let pass = engine.savedContextPresentation.values(id: record.id, data: record.generationMetricsData,
                  metricsOnly: true, owner: thread.runtimeDescriptor.identity.threadID).1?
                .passes.last(where: { ($0.promptTokens ?? -1) >= 0 }) else { return nil }
        let (total, overflow) = max(0, pass.promptTokens ?? 0).addingReportingOverflow(max(0, pass.generationTokens ?? 0))
        guard !overflow else { return Int.max }
        let carried = !thread.agentMode && engine.chatDropsEarlierThoughts(thinkingEnabled: thread.thinkingEnabled)
            ? ContextMeterPresentation.carriedTokenCount(completed: total, reasoningTokens: pass.reasoningTokens) : total
        return carried > 0 ? carried : nil
    }
    private var composerModel: DiscoveredModel? {
        modelRouting == nil ? modelLibrary.selectedModel : modelRouting?.presentationModel(for: thread, library: modelLibrary)
    }
    private var isComposerModelLoaded: Bool {
        guard engine.isModelLoaded, let selected = composerModel else { return false }
        return engine.loadedModel?.hasSameRuntime(as: selected) == true
    }
    private var isThreadGenerating: Bool {
        controller.presentationIsGenerating(thread: thread)
            || controller.presentationIsPreparing(thread: thread, using: runtime)
    }
    /// Council is a structured run even when Agent is off. Agent still owns
    /// project tools, while Council owns the three sequential role passes and
    /// therefore uses the same durable progress/working presentation.
    private var hasStructuredRun: Bool {
        StructuredRunPresentationPolicy.showsStructuredPresentation(
            agentMode: thread.agentMode || runtime.computerApps.access(for: thread.runtimeDescriptor) != nil,
            councilEnabled: thread.councilEnabled,
            isGenerating: isThreadGenerating,
            latestRunStatus: latestAgentRun?.status
        )
    }
    private var canCreateContextualSkill: Bool {
        latestAgentRun?.status == .completed
            && latestAgentRun?.runtimeState != nil
            && !runtime.runtimeOperationActive
            && engine.isModelLoaded
    }
    private var needsWorkspaceSelection: Bool {
        runtime.computerApps.access(for: thread.runtimeDescriptor) == nil
            && !runtime.mcpProjectSettings.registry.hasSelection(chat: thread.id, projectPath: thread.projectPath)
            && (thread.agentMode || thread.projectContextEnabled)
            && ProjectFolderSelection.presentationPath(thread.projectPath) == nil
            && !ProjectFolderSelection.presentationStatus(thread.projectPath).permitsAccessRetry
    }
    private var workspacePlaceholder: String {
        guard needsWorkspaceSelection else { return String(localized: "Updating project folder…") }
        if !(thread.projectPath ?? "").isEmpty {
            return String(localized: "Project unavailable. Choose the folder again.")
        }
        return String(localized: "Choose a project to use file tools")
    }
    private var transcript: LiveTranscriptProjection.Snapshot {
        transcriptProjection.snapshot(thread, generating: isThreadGenerating)
    }
    private var sortedMessages: [StoredMessage] { transcript.sorted }
    private var timelineTurns: [ConversationTimelineTurn] { transcript.turns }
    private var timelineItems: [ConversationTimelineItem] {
        transcript.items
    }
    private var pendingQuestion: AgentChoiceRequest? {
        guard let request = controller.pendingQuestion,
              controller.presentationRunControlID(for: thread) == request.runID else { return nil }
        return request
    }
    private var pendingCommandChoice: ApprovalRequest? {
        guard let request = controller.pendingApproval,
              controller.presentationRunControlID(for: thread) == request.runID,
              controller.offersFirstCommandChoice(for: request) else { return nil }
        return request
    }
    private var currentTurnAssistant: StoredMessage? { transcript.assistant }
    /// The same reading for the feed's live thought and the call being written.
    /// Like the run line it asks for the pass of the moment: the reply's row
    /// is on screen before its first pass begins and stays across passes. A
    /// plain Chat reply reads it too: its thought's clock is the pass's own.
    private var feedStreamActivity: (@MainActor @Sendable () -> GenerationTokenProgress.Snapshot?)? {
        AgentRunLineStream(engine: engine, threadID: thread.id).snapshot
    }
    private var liveStreamActivityProvider: (@MainActor () -> GenerationTokenProgress.Snapshot?)? {
        guard hasStructuredRun else { return nil }
        guard let reader = engine.agentActivityReader(for: thread.id) else { return nil }
        return { reader.snapshot }
    }

    @MainActor private func progressLineSample(expectedRunID: RunSupervisor.RunID?) -> AgentProgressLineSample? {
        guard controller.presentationRunControlID(for: thread) == expectedRunID,
              let activity = controller.presentationActivity(for: thread) else { return nil }
        let recorder = engine.contextInspection
        let live = recorder?.threadID == thread.id ? recorder?.livePass : nil
        var pass = live?.pass
        if pass?.reasoningBudget == nil { pass?.reasoningBudget = engine.lastAgentPassReasoning?.budget }
        let record = thread.runRecords.first { $0.id == recorder?.runID }
        let reader = engine.agentActivityReader(for: thread.id)
        return AgentProgressLineSample(runID: expectedRunID?.uuid ?? recorder?.runID ?? thread.id,
            activity: activity, pass: pass, passElapsed: live?.elapsed ?? 0,
            stream: reader?.snapshot, percentage: reader?.percentage,
            history: record?.runtimeState?.toolHistory ?? [])
    }

    private var currentRunStatus: AgentRunStatus? {
        thread.runRecords
            .filter {
                $0.parentRunIdentifier == nil
                    && ($0.kind == "agent" || $0.kind == "agent-resume")
            }
            .max { $0.updatedAt < $1.updatedAt }?
            .status
    }
    private var scrollRevision: ConversationScrollRevision { transcript.revision }
    var body: some View {
        GeometryReader { geometry in
            conversationBody(viewportWidth: sortedMessages.isEmpty ? geometry.size.width
                : min(geometry.size.width, transcriptViewportWidth ?? geometry.size.width),
                shortPane: geometry.size.height < 420)
                .frame(width: geometry.size.width, height: geometry.size.height)
        }
    }

    @ViewBuilder
    private func conversationBody(viewportWidth: CGFloat, shortPane: Bool) -> some View {
        let capturedRunID = controller.presentationRunControlID(for: thread)
        let stopAction = ConversationStopAction(controller: controller, thread: thread, runtime: runtime)
        let engine = runtime.engine
        let threadID = thread.id
        let progress = engine.agentActivityReader(for: threadID)
        let canRetry = !runtime.runtimeOperationActive && controller.canRetryFailedAgentRun(in: thread)
        let plan = dockedPlan
        let recovery = savedTaskRecovery
        let run = composerRun(recovery: recovery)
        // The whole plan opens from the run line; a step chosen there scrolls the feed to its row.
        let planOutline = FeedPlanOutline.make(tasks: run?.tasks ?? [], mark: run?.mark)
        let selectPlanStep: (FeedPlanOutline.Row) -> Void = { row in
            if row.opensStep { planScrollRequest = PlanScrollRequest(id: row.id) }
        }
        // The run line outlives each pass: it asks the engine for the pass of the moment.
        let liveStream = AgentRunLineStream(engine: engine, threadID: threadID)
        let runLine: AnyView? = {
            if hasStructuredRun, isThreadGenerating,
               let activity = controller.presentationActivity(for: thread) {
                return AnyView(AgentPinnedRunBar(activity: activity,
                    promptPercentage: liveStream.percentage, streamActivity: liveStream.snapshot,
                    progressLineSource: { progressLineSample(expectedRunID: capturedRunID) },
                    plan: planOutline, selectPlanStep: selectPlanStep,
                    onPause: {
                        Task { @MainActor in
                            await controller.pauseAndWait(thread: thread, expectedRunID: capturedRunID, using: runtime)
                        }
                    },
                    onStop: { stopAction() })
                    .id(capturedRunID))
            }
            if let recovery {
                return AnyView(recoveryRunLine(record: recovery.record, presentation: recovery.presentation,
                    mark: run?.mark ?? .paused, plan: planOutline, selectPlanStep: selectPlanStep))
            }
            if let run, let record = finishedTaskRun {
                return AnyView(finishedRunLine(record: record, mark: run.mark, canRetry: canRetry,
                    plan: planOutline, selectPlanStep: selectPlanStep))
            }
            return nil
        }()
        // A chat with a task ahead says so from the moment the task exists,
        // in the card its run will open with.
        let hasUpcomingTasks = scheduledTasks.map { !$0.upcomingTasks(in: thread).isEmpty } ?? false
        let centeredEmptyState = sortedMessages.isEmpty && !shortPane && !hasUpcomingTasks
        VStack(spacing: 0) {
            if centeredEmptyState { Spacer(minLength: 20) }
            ScrollViewReader { proxy in
                ScrollView {
                    if sortedMessages.isEmpty {
                        if hasUpcomingTasks, let scheduledTasks {
                            ChatUpcomingScheduledTasks(thread: thread, coordinator: scheduledTasks, edit: openScheduledTask)
                                .conversationColumn()
                                .padding(.top, ConversationLayoutMetrics.messageSpacing)
                                .padding(.bottom, LLMiniUI.Space.xl)
                        } else if shortPane { emptyConversation.conversationColumn() }
                    } else {
                        // Stable projection and leaf observations isolate live
                        // deltas while every turn keeps its identity.
                        let liveState = feedLiveState(recovery: recovery, canRetry: canRetry)
                        StableTranscript(key: .init(topology: transcript.topologyRevision, revision: scrollRevision,
                            owners: [ObjectIdentifier(thread), ObjectIdentifier(controller), ObjectIdentifier(runtime), ObjectIdentifier(transcriptProjection)],
                            reader: progress?.identity, structured: hasStructuredRun, active: isThreadGenerating,
                            activity: controller.presentationActivity(for: thread), status: currentRunStatus, question: pendingQuestion?.id,
                            approval: controller.pendingApproval?.id, commandChoice: pendingCommandChoice?.id,
                            retry: canRetry, rollback: rollbackInProgress, expanded: expandedTraceGroups,
                            expandedLive: expandedLiveTraceGroups, reasoning: expandedReasoningMessages,
                            feed: feedExpansion.revision, live: liveState, upcoming: hasUpcomingTasks)) {
                        // Resolve chat-wide eligibility once. The controller's
                        // actions still revalidate their exact current inputs.
                        let messages = sortedMessages
                        let runsByTurn = Dictionary(grouping: thread.runRecords.filter {
                            $0.parentRunIdentifier == nil && $0.kind != "chat"
                        }.sorted { $0.createdAt < $1.createdAt }, by: {
                            ConversationTurnRunOwnership.owner(of: $0, in: timelineTurns)
                        })
                        let context = FeedRowContext(
                            lastUser: messages.last(where: \.isUser),
                            lastAssistant: messages.last { !$0.isUser && !$0.isTool },
                            editableUser: messages.last(where: \.isUser).flatMap { controller.canEdit($0, in: thread) ? $0 : nil },
                            regenerateMessage: messages.last.flatMap { controller.canRegenerate($0, in: thread) ? $0 : nil },
                            canRetry: canRetry, progress: progress)
                        // The feed is the plan: each run as its steps, each
                        // step holding the work done while it was in progress.
                        #if DEBUG
                        let feedTurns = FeedProbe.measure("turns") {
                            PlanFeedBuilder.turns(timelineTurns, messages: messages, runs: runsByTurn, live: liveState, cache: feedCache)
                        }
                        #else
                        let feedTurns = PlanFeedBuilder.turns(timelineTurns, messages: messages, runs: runsByTurn,
                                                              live: liveState, cache: feedCache)
                        #endif
                        let renderTurn = { (feed: FeedTurn) in
                            feedTurnView(feed, isTail: feed.id == feedTurns.last?.id,
                                turnRuns: feed.turnIDs.flatMap { runsByTurn[$0] ?? [] }, context: context, recovery: recovery)
                        }
                        // SwiftUI's lazy height cache can retain an offscreen
                        // estimate when the live turn collapses. Keep the tail
                        // eager through completion so its view identity survives;
                        // older turns retain lazy materialisation.
                        VStack(alignment: .leading, spacing: FeedMetrics.sectionGap) {
                            if feedTurns.count > 1 {
                                LazyVStack(alignment: .leading, spacing: FeedMetrics.sectionGap) {
                                    ForEach(feedTurns.dropLast()) { renderTurn($0) }
                                }
                            }
                            if let tailTurn = feedTurns.last { renderTurn(tailTurn) }
                            if let request = pendingQuestion {
                                AgentChoiceCard(request: request) { answer in
                                    controller.respond(to: request, answer: answer)
                                }
                                .id(request.id)
                            }
                            if let request = pendingCommandChoice {
                                FirstCommandAccessCard { choice in
                                    controller.chooseCommandHandling(choice, for: request)
                                }
                                .id(request.id)
                            }
                            if let request = pendingFeedApproval {
                                FeedApprovalBlock(approval: feedApproval(request),
                                    allow: { controller.respond(to: request, approved: true) },
                                    deny: { controller.respond(to: request, approved: false) })
                            }
                            // What the chat is going to run next stands at
                            // the end of the feed, where that run will open.
                            if hasUpcomingTasks, let scheduledTasks {
                                ChatUpcomingScheduledTasks(thread: thread, coordinator: scheduledTasks, edit: openScheduledTask)
                            }
                        }
                        .id("conversation.tail")
                        }
                        .equatable()
                        .conversationGeometrySurface("history-column")
                        .conversationColumn()
                        // The document proposal excludes macOS's permanent
                        // scrollbar. Its width is independent of the dock.
                        .onGeometryChange(for: CGFloat.self) { $0.size.width } action: { width in
                            if width > 0 { transcriptViewportWidth = width }
                        }
                        .padding(.top, ConversationLayoutMetrics.messageSpacing)
                        .padding(.bottom, LLMiniUI.Space.xl)
                    }
                    if shortPane {
                        composerContextPanels(plan: plan, recovery: recovery, runMark: run?.mark, runStep: run?.step)
                            .conversationColumn()
                            .padding(.vertical, LLMiniUI.Space.md)
                    }
                }
                .conversationGeometrySurface("viewport")
                .onReceive(NotificationCenter.default.publisher(for: ChatSummaryTranscriptRequest.notification)) { notification in
                    guard let request = notification.object as? ChatSummaryTranscriptRequest,
                          request.threadID == thread.id,
                          let item = timelineItems.first(where: {
                              $0.message.toolName == SubagentToolProvider.toolName
                                  && $0.message.toolChildRunIdentifier == request.childIdentifier
                          }) else { return }
                    scrollPolicy.handle(.explicitMessageRequest)
                    revealInFeed(item.message)
                    DispatchQueue.main.async { proxy.scrollTo(item.id, anchor: .center) }
                }
                // A growing composer changes the viewport, not the document.
                // Preserve the tail only while following; manual reading keeps
                // its position and the explicit return-to-bottom control.
                .onScrollGeometryChange(for: CGSize.self) { $0.containerSize } action: { oldSize, newSize in
                    if oldSize != newSize, scrollPolicy.canRepairTail {
                        scrollPolicy.scheduleTailRepair { proxy.scrollTo("conversation.tail", anchor: .bottom) }
                    }
                }
                .defaultScrollAnchor(.bottom, for: .initialOffset)
                .defaultScrollAnchor(
                    // Agent prose stays visible while streaming. Following every
                    // size change makes SwiftUI relayout the complete tool
                    // timeline for every streamed batch; tool-row insertion
                    // still scrolls through `scrollRevision` below.
                    hasStructuredRun
                        ? nil
                        : (scrollPolicy.autoFollowEnabled ? .bottom : nil),
                    for: .sizeChanges
                )
                .onScrollGeometryChange(for: ConversationTailGeometry.self) { geometry in
                    ConversationTailGeometry(geometry)
                } action: { old, next in
                    scrollPolicy.updateGeometry(isNearBottom: next.isNearBottom)
                    if scrollPolicy.canRepairTail,
                       next.needsRepair || old.contentHeight - next.contentHeight > ConversationScrollPolicy.nearBottomThreshold {
                        scrollPolicy.scheduleTailRepair { proxy.scrollTo("conversation.tail", anchor: .bottom) }
                    }
                }
                .onScrollPhaseChange { _, phase, context in
                    scrollPolicy.updateGeometry(
                        isNearBottom: ConversationScrollPolicy.isNearBottom(
                            context.geometry
                        )
                    )
                    scrollPolicy.phaseChanged(to: phase)
                }
                .onChange(of: scrollRevision, initial: true) { oldRevision, newRevision in
                    if oldRevision.lastUserMessageIdentity
                        != newRevision.lastUserMessageIdentity {
                        scrollPolicy.handle(.newUserMessage)
                    }
                    if scrollPolicy.autoFollowEnabled,
                       let last = timelineTurns.last {
                        proxy.scrollTo(last.id, anchor: .bottom)
                    }
                }
                .onChange(of: pendingQuestion?.id) { _, id in
                    if let id, scrollPolicy.autoFollowEnabled {
                        proxy.scrollTo(id, anchor: .bottom)
                    }
                }
                .onChange(of: pendingCommandChoice?.id) { _, id in
                    if let id, scrollPolicy.autoFollowEnabled { proxy.scrollTo(id, anchor: .bottom) }
                }
                // A step chosen in the plan: its row at the top, and the feed
                // stops following until the reader returns to the bottom.
                .onChange(of: planScrollRequest) { _, request in
                    guard let request else { return }
                    scrollPolicy.handle(.explicitMessageRequest)
                    withAnimation(.easeInOut(duration: 0.2)) { proxy.scrollTo(request.id, anchor: .top) }
                }
                .safeAreaInset(edge: .bottom, spacing: 0) {
                    if !timelineItems.isEmpty && !scrollPolicy.autoFollowEnabled {
                        // This control has its own space only when needed;
                        // it never overlays selectable text or message actions.
                        Button {
                            scrollPolicy.handle(.explicitBottomRequest)
                            if let last = timelineTurns.last {
                                proxy.scrollTo(last.id, anchor: .bottom)
                            }
                        } label: {
                            Image(systemName: "arrow.down")
                                .font(.system(size: 12, weight: .medium))
                                .foregroundStyle(LLMiniUI.textSecondary)
                                .frame(width: 28, height: 28)
                                .background(LLMiniUI.surfaceRaised, in: Circle())
                                .contentShape(Circle())
                        }
                        .buttonStyle(.plain)
                        .accessibilityLabel("Scroll to bottom")
                        .accessibilityIdentifier("conversation.scroll-to-bottom")
                        .help("Scroll to bottom")
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 2)
                        .workspaceSurface(LLMiniUI.surfaceBase)
                    }
                }
            }

            .frame(maxHeight: centeredEmptyState ? 0 : .infinity)

            VStack(alignment: .leading, spacing: 10) {
                if centeredEmptyState { emptyConversation.padding(.bottom, 24) }
                if !shortPane { composerContextPanels(plan: plan, recovery: recovery, runMark: run?.mark, runStep: run?.step) }
                ForEach(AppLaunchSessions.shared.running(in: thread.runtimeDescriptor.identity)) { session in
                    RunningAppControl(name: session.name) {
                        Task { await AppLaunchSessions.shared.stop(session) }
                    }
                }
                ForEach(scheduledNotices) { notice in
                    FeedScheduledNoticeCard(notice: notice, isBusy: scheduledNoticeBusy == notice.id,
                        errorMessage: scheduledNoticeErrors[notice.id]) { performScheduledNotice(notice, $0) }
                }
                composerField(runLine: runLine,
                    planProgress: PlanProgressLinePolicy.model(tasks: run?.tasks ?? [], mark: run?.mark))
                    .environment(\.shortComposerPane, shortPane)
            }
            .conversationColumn(viewportWidth: viewportWidth, reservesRail: true)
            .padding(.bottom, shortPane ? LLMiniUI.Space.md : LLMiniUI.Space.xl)
            .padding(.top, LLMiniUI.Space.md)
            .workspaceSurface(LLMiniUI.surfaceBase)
            .layoutPriority(shortPane ? 1 : 0)
            if centeredEmptyState { Spacer(minLength: 20) }
        }
        .workspaceSurface(LLMiniUI.surfaceBase)
        .attachmentDropTarget(draft: modelLibrary.composerDraft(for: thread.id), acceptance: .init(
            canAttach: PromptAttachmentPresentationPolicy.allowsAttachments(isCouncil: thread.councilEnabled)
                && projectRebindRequest == nil && !needsWorkspaceSelection,
            supportsImages: composerModel?.runtimeCapabilities.visionInput == .declared))
        .background {
            QuestionPresentationAttachment { attached in
                controller.setQuestionPresentationAttached(attached, for: thread)
            }
            .id([ObjectIdentifier(thread), ObjectIdentifier(controller)])
        }
        .task(id: thread.id) {
            guard !Task.isCancelled else { return }
            if modelRouting?.pendingProjectChoosers.remove(thread.runtimeDescriptor.identity) != nil {
                projectChooserRequest = UUID()
            }
            if chatStore.projectAccessRestorationErrors[thread.id] != nil {
                controller.projectFolderAccess.noteRestorationFailure(in: thread)
            }
            controller.prepareSavedTaskRecovery(in: thread)
        }
        #if DEBUG
        .onAppear {
            if ConversationTestControls.enabled,
               AppLaunchPolicy.isIsolatedTestHost(environment: ProcessInfo.processInfo.environment) {
                ConversationTestControls.mutate = { change in
                    switch change {
                    case .finishedTrace(let id):
                        if expandedTraceGroups.remove(id) == nil { expandedTraceGroups.insert(id) }
                    case .liveTrace(let id):
                        if expandedLiveTraceGroups.remove(id) == nil { expandedLiveTraceGroups.insert(id) }
                    case .reasoning(let id):
                        if expandedReasoningMessages.remove(id) == nil { expandedReasoningMessages.insert(id) }
                    case .rollback(let active): rollbackInProgress = active
                    case .feedThought(let id): feedExpansion.toggle(\.thoughts, id)
                    case .feedStep(let id): feedExpansion.toggle(\.steps, id)
                    }
                }
            }
        }
        .onDisappear { ConversationTestControls.mutate = nil }
        #endif
        .onDisappear {
            continuationTask?.cancel(); continuationTask = nil
            transcriptProjection.clear(); contractReview?.finish(nil); SpeechPlayback.shared.stop()
        }
        .alert("Continue", isPresented: Binding(get: { continuationError != nil }, set: { if !$0 { continuationError = nil } })) {
            Button("OK", role: .cancel) { continuationError = nil }
        } message: { Text(continuationError ?? "") }
        .onChange(of: thread.workspaceAccessMode) { _, _ in controller.accessModeDidChange(in: thread) }
        .onChange(of: thread.projectPath) { _, _ in controller.projectProgressRootDidChange(in: thread) }
        .onChange(of: thread.commandsDisabledStorage) { _, _ in controller.accessModeDidChange(in: thread) }
        .onChange(of: transcript.topologyRevision) { _, _ in
            SpeechPlayback.shared.retainOnly(messageIDs: Set(thread.messages.map(ObjectIdentifier.init)))
        }
        .sheet(item: $contractReview, onDismiss: { contractReview?.finish(nil) }) { request in
            TaskRequirementsReviewView(prompt: request.prompt) { contract in
                request.finish(contract)
                contractReview = nil
            }
            .onDisappear { request.finish(nil) }
        }
        .sheet(item: $feedFullText) { detail in
            TranscriptFullTextSheet(detail: detail)
                .closesForQuitRequest { feedFullText = nil }
        }
        .sheet(isPresented: $showsSkills) { SettingsView(initialSection: .skills) }
        .sheet(isPresented: $showsContextInspector) {
            ContextInspectionView(thread: thread)
                .closesForQuitRequest { showsContextInspector = false }
        }
        .sheet(isPresented: $showsScheduleTask) {
            if let scheduledTasks {
                ScheduleTaskSheet(
                    thread: thread,
                    coordinator: scheduledTasks,
                    initialInstructions: modelLibrary.composerDraft(for: thread.id).text,
                    onScheduled: { modelLibrary.composerDraft(for: thread.id).text = "" }
                )
            }
        }
        .sheet(item: $editingMessage) { message in
            MessageEditSheet(message: message) { replacement in
                controller.editAndRegenerate(
                    message,
                    replacementPrompt: replacement,
                    in: thread,
                    runtime: runtime
                )
            }
        }
        .confirmationDialog(
            "Rollback the latest agent file changes?",
            isPresented: $showsRollbackConfirmation
        ) {
            Button("Rollback Changes", role: .destructive) {
                rollbackInProgress = true
                Task { @MainActor in
                    rollbackResult = await controller.rollbackMostRecentAgentChanges(
                        in: thread,
                        expectedRunIdentifier: rollbackTargetRunIdentifier,
                        runtime: runtime
                    )
                    rollbackInProgress = false
                }
            }
            Button("Cancel", role: .cancel) {}
        } message: {
            Text("LLMmini will first verify that the files still match the checkpoint. Later user edits are never overwritten.")
        }
        .confirmationDialog(
            "Rewind this file to the agent checkpoint?",
            isPresented: Binding(
                get: { rewindTarget != nil },
                set: { if !$0 { rewindTarget = nil } }
            )
        ) {
            Button("Rewind File", role: .destructive) {
                guard let target = rewindTarget,
                      let relativePath = target.toolRelativePath,
                      let runIdentifier = target.toolRunIdentifier
                else {
                    rewindTarget = nil
                    return
                }
                rewindTarget = nil
                rollbackInProgress = true
                Task { @MainActor in
                    rollbackResult = await controller.rewindAgentFile(
                        relativePath: relativePath,
                        runIdentifier: runIdentifier,
                        in: thread,
                        runtime: runtime
                    )
                    rollbackInProgress = false
                }
            }
            Button("Cancel", role: .cancel) { rewindTarget = nil }
        } message: {
            Text("This restores the file to its state before this agent run, not only the last edit. LLMmini will first verify that the file still matches the checkpoint. Later user edits are never overwritten.")
        }
        .alert("Checkpoint Rollback", isPresented: Binding(
            get: { rollbackResult != nil },
            set: { if !$0 { rollbackResult = nil } }
        )) {
            Button("OK", role: .cancel) { rollbackResult = nil }
        } message: {
            Text(rollbackResult ?? "")
        }
        .sheet(item: $traceRecord, onDismiss: finishTraceHandoff) { record in
            AgentTraceViewer(record: record, runtime: runtime,
                onHandoff: controller.activeRunReference?.id == record.id && controller.canPauseForHandoff(thread) ? {
                    guard controller.activeRunReference?.id == record.id,
                          let runID = controller.presentationRunControlID(for: thread) else { return }
                    handoffAfterTrace = (record.id, runID)
                    traceRecord = nil
                } : nil, handoffDisabled: controller.handoffPauseIntentRunID != nil)
                // Read-only. Closed this way no handoff was chosen, so
                // finishTraceHandoff has nothing to do.
                .closesForQuitRequest { traceRecord = nil }
        }
        .sheet(item: $handoffRecord) { record in
            AgentModelHandoffView(record: record, thread: thread, controller: controller,
                runtime: runtime, models: modelLibrary.models)
        }
        .sheet(isPresented: $showsMCPServers) {
            MCPComposerControl(thread: thread, registry: runtime.mcpProjectSettings.registry,
                projectSettings: runtime.mcpProjectSettings,
                isBusy: isThreadGenerating || projectRebindRequest != nil,
                projectMutationAllowed: {
                    runtime.canStartMemorySave && (modelRouting.map {
                        $0.owners.primary.runtime.canStartMemorySave && $0.owners.secondary.runtime.canStartMemorySave
                    } ?? true)
                })
        }
        .sheet(item: $contextualSkillCreation) { seed in
            SkillCreationSheet(
                initialRequest: seed.request,
                automaticallyGenerate: true
            ) { installed in
                contextualSkillMessage = "Installed \(installed.name)."
            }
        }
    }

    private var emptyConversation: some View {
        ConversationEmptyState(
            modelName: composerModel?.canLoadInChat == true ? composerModel?.name : nil,
            isModelLoaded: isComposerModelLoaded,
            thread: thread,
            isGenerating: isThreadGenerating || projectRebindRequest != nil,
            computerAppName: runtime.computerApps.access(for: thread.runtimeDescriptor)?.applicationName
        )
        .frame(maxWidth: .infinity)
    }

    @ViewBuilder
    private func composerContextPanels(
        plan: (runID: UUID?, tasks: [AgentRuntime.TaskItem])?,
        recovery: (record: AgentRunRecord, presentation: ConversationRecoveryPresentation)?,
        runMark: RunMark?, runStep: Int?
    ) -> some View {
        if let recovery {
            recoveryDetail(record: recovery.record, presentation: recovery.presentation)
        }
        if let contextualSkillMessage {
            Text(contextualSkillMessage)
                .font(LLMiniType.caption)
                .foregroundStyle(LLMiniUI.textSecondary)
        }

        if let missing = controller.appObservationNotice(for: thread) {
            AppObservationPermissionNoticeView(missing: missing,
                dismiss: { controller.dismissAppObservationNotice(for: thread) })
                .accessibilityIdentifier("conversation.windowPermissionNotice")
        }

        if let denial = controller.projectFolderAccess.presentation(for: thread) {
            ProjectFolderAccessCard(presentation: denial)
        } else {
            ComposerModeStatus(thread: thread, isGenerating: isThreadGenerating || projectRebindRequest != nil)
        }

    }

    /// The controls of the composer's wrapping row, each with its own identity.
    private var composerLeadingItems: [ComposerControlItem] {
        let busy = isThreadGenerating || projectRebindRequest != nil
        var items = [ComposerControlItem("mode", ComposerModeControl(thread: thread, isGenerating: busy,
            onChooseProject: { projectChooserRequest = UUID() }))]
        if thread.councilEnabled {
            items.append(.init("roles", CouncilRolesControl(thread: thread, isGenerating: busy)))
        }
        if thread.agentMode {
            items.append(.init("access", TaskAccessMenu(thread: thread, isGenerating: busy,
                onChooseProject: { projectChooserRequest = UUID() })))
        }
        items.append(.init("app", ConnectedAppControl(thread: thread, isGenerating: isThreadGenerating)))
        items.append(.init("project", ProjectControl(thread: thread, isGenerating: isThreadGenerating,
            projectRebindRequest: $projectRebindRequest, folderAccess: controller.projectFolderAccess, showsConnectedApp: false,
            chooseFolderRequest: projectChooserRequest)))
        items.append(.init("thinking", ComposerThinkingSlot(thread: thread, isGenerating: busy)))
        return items
    }

    private func composerField(runLine: AnyView?, planProgress: PlanProgressLineModel?) -> some View {
        let stopAction = ConversationStopAction(controller: controller, thread: thread, runtime: runtime)
        return PromptField(
                    isGenerating: isThreadGenerating,
                    isModelLoaded: engine.isModelLoaded,
                    isInputEnabled: projectRebindRequest == nil && !needsWorkspaceSelection,
                    disabledPlaceholder: workspacePlaceholder,
                    supportsImages: composerModel?.runtimeCapabilities.visionInput == .declared,
                    supportsVideo: composerModel?.runtimeCapabilities.videoInput == .declared,
                    attachmentsEnabled: PromptAttachmentPresentationPolicy
                        .allowsAttachments(isCouncil: thread.councilEnabled),
                    maximumPromptBytes: ChatContentPolicy.maxUserPromptBytes,
                    queuedTurns: thread.visibleQueuedTurns,
                    onSend: { text, images, videos, docs in
                        guard projectRebindRequest == nil else { return false }
                        return controller.send(
                            prompt: text,
                            images: images,
                            videos: videos,
                            docs: docs,
                            thread: thread,
                            runtime: runtime
                        )
                    },
                    onQueue: { text, images, videos, docs, scheduledFor, disposition in
                        guard projectRebindRequest == nil else { return false }
                        return controller.enqueue(
                            prompt: text,
                            images: images,
                            videos: videos,
                            docs: docs,
                            scheduledFor: scheduledFor,
                            disposition: disposition,
                            thread: thread,
                            runtime: runtime
                        )
                    },
                    onRemoveQueuedTurn: { turn in
                        controller.removeQueuedTurn(turn)
                    },
                    onStop: { stopAction() },
                    draft: modelLibrary.composerDraft(for: thread.id),
                    onEditQueuedTurn: { turn in
                        controller.editQueuedTurn(turn, into: modelLibrary.composerDraft(for: thread.id))
                    },
                    canSteerCurrentRun: controller.presentationSteeringRun(in: thread) != nil,
                    canDeliverNow: { controller.presentationCanDeliverNow($0, in: thread) },
                    onDeliverNow: { _ = controller.deliverNow($0, in: thread) },
                    selectedModelAvailable: composerModel?.canLoadInChat == true,
                    selectedModelIsLoaded: isComposerModelLoaded,
                    submissionBlocked: runtime.runtimeOperationActive && !isThreadGenerating,
                    submissionContext: .init(thread: thread, library: modelLibrary, runtime: runtime, routing: modelRouting, presentationOnly: true),
                    onPrepareAndSend: submitComposer,
                    onPrepareAndQueue: queueComposer,
                    leadingItems: composerLeadingItems,
                    trailingItems: [.init("model", ComposerModelControl(thread: thread,
                        isGenerating: isThreadGenerating || projectRebindRequest != nil, showsThinking: false))],
                    runLine: runLine,
                    planProgress: planProgress,
                    focusRequest: noteFocusRequest,
                    contextMeter: composerContextMeter,
                    contextDetails: AnyView(RuntimeDetailsPanel(thread: thread,
                        contextWindow: isComposerModelLoaded ? engine.loadedContextWindowTokens : nil).environment(runtime)),
                    onShowContext: { showsContextInspector = true },
                    onCreateSkill: canCreateContextualSkill ? {
                        if let latestAgentRun { beginContextualSkillCreation(from: latestAgentRun) }
                    } : nil,
                    onOpenSkills: { showsSkills = true },
                    onOpenMCPServers: !thread.councilEnabled || thread.agentMode
                        ? { showsMCPServers = true } : nil,
                    onScheduleTask: scheduledTasks == nil || thread.isTemporary
                        || (thread.agentMode && composerModel?.externalEngine != nil)
                        ? nil : { showsScheduleTask = true },
                    onOpenRunDetails: latestAgentRun == nil ? nil : {
                        traceRecord = latestAgentRun
                    },
                    onRestoreCheckpoint: thread.fileCheckpoints.contains(where: { $0.restoredAt == nil })
                        ? { rollbackTargetRunIdentifier = nil; showsRollbackConfirmation = true } : nil,
                    canRestoreCheckpoint: !isThreadGenerating && !rollbackInProgress,
                    attachmentValidator: { images, videos, documents in
                        let expected = composerContext
                        do {
                            _ = try await controller.prepareAttachmentInput(images: images, videos: videos, documents: documents,
                                thread: thread, runtime: runtime, isCurrent: { composerContext == expected })
                            return nil
                        } catch is CancellationError { throw CancellationError() }
                        catch AgentAttachmentSnapshot.SnapshotError.unsupported(let message) { return message }
                    }
                )
    }

    private var requiresContractReview: Bool {
        reviewBeforeSending && thread.agentMode && !thread.councilEnabled
            && runtime.computerApps.access(for: thread.runtimeDescriptor) == nil
            && runtime.computerUse.target(for: thread.runtimeDescriptor) == nil
    }

    private func reviewContract(_ text: String) async -> AgentTaskContract? {
        let request = TaskContractReviewRequest(prompt: text)
        return await withTaskCancellationHandler {
            await withCheckedContinuation { continuation in
                request.continuation = continuation
                if Task.isCancelled { request.finish(nil) }
                else { contractReview = request }
            }
        } onCancel: {
            Task { @MainActor in
                request.finish(nil)
                if contractReview?.id == request.id { contractReview = nil }
            }
        }
    }

    private func queueComposer(
        _ text: String, _ images: [URL], _ videos: [URL], _ docs: [URL],
        _ date: Date?, _ disposition: QueuedTurnDisposition,
        _ draftIsCurrent: @escaping @MainActor () -> Bool
    ) async -> Bool {
        let expected = composerContext
        let required = disposition != .steerCurrentRun && requiresContractReview
        let contract = required ? await reviewContract(text) : nil
        guard !Task.isCancelled, draftIsCurrent(), composerContext == expected,
              !required || contract != nil, projectRebindRequest == nil else { return false }
        let receipt: AttachmentAdmissionReceipt?
        do {
            receipt = try await controller.prepareAttachmentInput(images: images, videos: videos, documents: docs,
                thread: thread, runtime: runtime, isCurrent: { draftIsCurrent() && composerContext == expected })
        } catch { return false }
        guard !Task.isCancelled, draftIsCurrent(), composerContext == expected else { return false }
        let accepted = controller.enqueue(prompt: text, images: images, videos: videos, docs: docs,
            scheduledFor: date, disposition: disposition, thread: thread, runtime: runtime,
            reviewedTaskContract: contract, attachmentReceipt: receipt)
        if accepted { reviewBeforeSending = false }
        return accepted
    }

    private func continueChatResponse(_ message: StoredMessage) {
        guard continuationTask == nil, controller.canContinueResponse(message, in: thread) else { return }
        continuationTask = Task { @MainActor in
            defer { continuationTask = nil }
            do {
                _ = try await submitComposer(String(localized: "Continue"), [], [], [], {
                    MessageDisplaySnapshot.isReadable(message) && controller.canContinueResponse(message, in: thread)
                })
            } catch is CancellationError {} catch { continuationError = error.localizedDescription }
        }
    }

    private func submitComposer(
        _ text: String, _ images: [URL], _ videos: [URL], _ docs: [URL],
        _ draftIsCurrent: @escaping @MainActor () -> Bool
    ) async throws -> Bool {
        defer { controller.projectFolderAccess.discardPreparedAdmission() }
        guard let model = modelRouting == nil ? modelLibrary.selectedModel
            : try modelRouting?.model(for: thread, library: modelLibrary) else { throw ComposerSubmissionError.unavailable }
        if model.externalEngine != nil {
            // Explain the runtime boundary before contract review or model loading;
            // a late Bool rejection otherwise hides this actionable explanation.
            try ComposerModelCompatibilityPolicy.validate(model: model,
                requiresTools: thread.agentMode || (!thread.councilEnabled && runtime.mcpProjectSettings.registry.hasSelection(chat: thread.id, projectPath: thread.projectPath)), requiresCouncil: thread.councilEnabled,
                requiresComputer: runtime.computerApps.access(for: thread.runtimeDescriptor) != nil
                    || runtime.computerUse.target(for: thread.runtimeDescriptor) != nil,
                hasImages: !images.isEmpty, hasVideos: !videos.isEmpty)
        }
        guard modelLibrary.beginComposerPreparation(for: thread.id) else { return false }
        defer { modelLibrary.endComposerPreparation(for: thread.id) }
        guard await controller.prepareProjectFolder(in: thread) else { return false }
        let expected = composerContext
        let expectedRoute = try modelRouting?.route(for: thread, library: modelLibrary)
        try await knowledgeApplication?.prepareSubmission(for: thread, hasDocumentContext: !docs.isEmpty)
        guard !Task.isCancelled, draftIsCurrent(), composerContext == expected else { return false }
        let required = requiresContractReview
        let reviewed = required ? await reviewContract(text) : nil
        guard !required || reviewed != nil, !Task.isCancelled, draftIsCurrent(), composerContext == expected else { return false }
        var attachmentReceipt: AttachmentAdmissionReceipt?
        let accepted = try await composerSubmission.submit(
            model: model,
            loadedModelIdentifier: { engine.isModelLoaded ? engine.loadedModel?.id : nil },
            loadedRuntimeMatches: { engine.loadedModel?.hasSameRuntime(as: model) == true },
            load: { try await runtime.load($0, memoryConfirmation: ModelMemoryConfirmation.present) },
            unload: { try await runtime.unload() },
            isCurrent: {
                draftIsCurrent()
                    && projectRebindRequest == nil
                    && !needsWorkspaceSelection
                    && composerContext == expected
                    && (expectedRoute == nil || (try? modelRouting?.validate(expectedRoute!, thread: thread, library: modelLibrary)) != nil)
            },
            isRuntimeAvailable: {
                !runtime.runtimeOperationActive && !runtime.runSupervisor.hasActiveRun
                    && runtime.runSupervisor.state == .idle && !controller.isGenerating
            },
            validateSelection: {
                if let expectedRoute, let modelRouting { try modelRouting.validateLoading(expectedRoute, thread: thread, library: modelLibrary) }
                try ComposerModelCompatibilityPolicy.validate(
                    model: model,
                    requiresTools: thread.agentMode || (!thread.councilEnabled && runtime.mcpProjectSettings.registry.hasSelection(chat: thread.id, projectPath: thread.projectPath)),
                    requiresCouncil: thread.councilEnabled,
                    requiresComputer: runtime.computerApps.access(for: thread.runtimeDescriptor) != nil
                        || runtime.computerUse.target(for: thread.runtimeDescriptor) != nil,
                    computerRequiresVision: runtime.computerApps.access(for: thread.runtimeDescriptor)?.observationMode == .visual
                        || runtime.computerUse.target(for: thread.runtimeDescriptor) != nil,
                    hasImages: !images.isEmpty,
                    hasVideos: !videos.isEmpty
                )
            },
            validate: {
                if let expectedRoute { try modelRouting?.validateLoaded(expectedRoute, thread: thread, library: modelLibrary) }
                guard (images.isEmpty || engine.loadedModel?.capabilities.visionInput == .declared),
                      (videos.isEmpty || engine.loadedModel?.capabilities.videoInput == .declared)
                else { throw ComposerSubmissionError.unsupportedAttachments }
                try await controller.preflightSubmissionContext(prompt: text, thread: thread, runtime: runtime)
                guard await controller.prepareProjectFolder(in: thread, forAdmission: true) else { throw ComposerSubmissionError.rejected }
                attachmentReceipt = try await controller.prepareAttachmentInput(images: images, videos: videos, documents: docs,
                    thread: thread, runtime: runtime, isCurrent: { draftIsCurrent() && composerContext == expected })
            },
            send: {
                controller.send(
                    prompt: text, images: images, videos: videos,
                    docs: docs, thread: thread, runtime: runtime,
                    reviewedTaskContract: reviewed, attachmentReceipt: attachmentReceipt
                )
            }
        )
        if accepted { reviewBeforeSending = false }
        return accepted
    }

    // MARK: - The feed

    /// What the existing rows need to know about the whole chat.
    private struct FeedRowContext {
        let lastUser: StoredMessage?
        let lastAssistant: StoredMessage?
        let editableUser: StoredMessage?
        let regenerateMessage: StoredMessage?
        let canRetry: Bool
        let progress: GenerationTokenProgress.Reader?
    }

    private func performRecovery(_ record: AgentRunRecord, action: ConversationRecoveryPresentation.Action) {
        Task {
            if action == .compactAndContinue {
                _ = await controller.compactAndContinuePausedRun(in: thread,
                    runtime: runtime, availableModels: modelLibrary.models)
            } else {
                let resumed = await controller.resumeInterruptedRun(in: thread,
                    runtime: runtime, availableModels: modelLibrary.models,
                    goalClarification: record.runtimeState?.goalProgress?.outcome?.kind == .blocked
                        ? goalClarifications[record.id] : nil,
                    expectedRunID: record.id)
                if resumed { goalClarifications[record.id] = nil }
            }
        }
    }

    /// Where the newest run stands, for the step it is in.
    private func feedLiveState(
        recovery: (record: AgentRunRecord, presentation: ConversationRecoveryPresentation)?, canRetry: Bool
    ) -> FeedLiveState {
        if hasStructuredRun, isThreadGenerating {
            let activity = controller.presentationActivity(for: thread)
            return FeedLiveState(isLive: true, isWaitingForUser: activity?.state.isWaitingForUser == true,
                tasks: activity?.state.isCouncil == true || activity?.planningEnabled != true
                    ? [] : PlanJournal.steps(of: activity?.tasks ?? []))
        }
        if let recovery {
            let failed = recovery.record.status == .failed || recovery.record.status == .incomplete
            return FeedLiveState(stopReason: recovery.presentation.title, stoppedWithError: failed)
        }
        if let record = finishedTaskRun {
            switch record.status {
            case .failed:
                let reason = ComposerRunLinePolicy.firstLine(record.lastError)
                return FeedLiveState(stopReason: [String(localized: "Stopped"), reason].compactMap { $0 }.joined(separator: ": "),
                                     stoppedWithError: true)
            case .cancelled: return FeedLiveState(stopReason: String(localized: "Stopped"))
            default: break
            }
        }
        return FeedLiveState()
    }

    /// The approval the sheet asks about, as the feed's "waiting for you".
    private var pendingFeedApproval: ApprovalRequest? {
        guard let request = controller.pendingApproval,
              controller.presentationRunControlID(for: thread) == request.runID,
              !controller.offersFirstCommandChoice(for: request) else { return nil }
        return request
    }

    /// The same sentence and answers as the permission window.
    private func feedApproval(_ request: ApprovalRequest) -> FeedApproval {
        FeedApproval(request.presentation)
    }

    /// A row inside a closed step: open the step so the row can be scrolled to.
    private func revealInFeed(_ message: StoredMessage) {
        let runsByTurn = Dictionary(grouping: thread.runRecords.filter { $0.parentRunIdentifier == nil && $0.kind != "chat" },
            by: { ConversationTurnRunOwnership.owner(of: $0, in: timelineTurns) })
        for feed in PlanFeedBuilder.turns(timelineTurns, messages: sortedMessages, runs: runsByTurn,
                                          live: FeedLiveState(), cache: feedCache) {
            for step in feed.steps where step.items.contains(where: { $0.message === message }) {
                if !feedExpansion.steps.contains(step.id) { feedExpansion.toggle(\.steps, step.id) }
            }
        }
    }

    private func feedRow(_ item: ConversationTimelineItem, footerOwner: StoredMessage?, context: FeedRowContext,
                         detailOnly: Bool = false, noteCaption: String? = nil) -> some View {
        let isCurrentPass = item.message === currentTurnAssistant
            || item.reasoningMessages.contains { $0 === currentTurnAssistant }
        return MessageView(
            message: item.message,
            computerApps: runtime.computerApps,
            toolGroup: item.toolMessages,
            reasoningGroup: item.reasoningMessages,
            generatingActivity: !hasStructuredRun
                && item.assistantPresentation != .thinkingOnly
                && item.message === context.lastAssistant
                ? controller.presentationActivity(for: thread)
                : nil,
            promptPercentage: { context.progress?.percentage },
            streamActivity: liveStreamActivityProvider,
            canRegenerate: !context.canRetry && item.assistantPresentation != .thinkingOnly
                && item.message === context.regenerateMessage,
            onContinue: continuationTask == nil && controller.canContinueResponse(item.message, in: thread)
                ? { continueChatResponse(item.message) } : nil,
            onRegenerate: {
                _ = controller.regenerateLastResponse(in: thread, runtime: runtime)
            },
            onEdit: item.message === context.editableUser && item.message.thread === thread
                ? { editingMessage = item.message }
                : nil,
            rewindAllowed: !rollbackInProgress,
            canRewindTool: { tool in
                !rollbackInProgress
                    && controller.canRewindAgentFile(relativePath: tool.toolRelativePath,
                        runIdentifier: tool.toolRunIdentifier, in: thread)
            },
            onRewindTool: { tool in rewindTarget = tool },
            assistantPresentation: item.assistantPresentation,
            showsAssistantAvatar: item.showsAssistantAvatar,
            showsAssistantFooter: item.assistantPresentation != .thinkingOnly && item.message === footerOwner,
            isActiveAgentRun: hasStructuredRun && isThreadGenerating && isCurrentPass,
            agentRunStatus: hasStructuredRun && isCurrentPass ? currentRunStatus : nil,
            showsLiveReasoningStatus: !(hasStructuredRun && isThreadGenerating),
            proseFontSize: 15, presentsDetailOnly: detailOnly, noteCaption: noteCaption
        )
    }

    private func feedHost(footerOwner: StoredMessage?, context: FeedRowContext, run: AgentRunRecord?) -> FeedHost {
        var durations: [String: TimeInterval] = [:]
        for result in run?.runtimeState?.toolHistory ?? [] {
            durations[result.callID.uuidString.lowercased()] = result.finishedAt.timeIntervalSince(result.startedAt)
        }
        return FeedHost(
            row: { item in AnyView(feedRow(item, footerOwner: footerOwner, context: context).id(item.id)) },
            detail: { message in
                AnyView(feedRow(ConversationTimelineItem(message: message, toolMessages: [message], runDurationMessage: nil,
                    assistantPresentation: .complete, showsAssistantAvatar: false),
                    footerOwner: nil, context: context, detailOnly: true))
            },
            note: { item, caption in
                AnyView(feedRow(item, footerOwner: nil, context: context, noteCaption: caption).id(item.id))
            },
            duration: { message in message.toolCallIdentifier.flatMap { durations[$0] } },
            copy: { text in
                NSPasteboard.general.clearContents()
                NSPasteboard.general.setString(text, forType: .string)
            },
            openText: { title, text, monospaced in
                feedFullText = TranscriptFullText(title: title, text: text, monospaced: monospaced)
            },
            cache: feedCache)
    }

    /// One prompt and what answered it: the prompt (or the card of the
    /// scheduled task that sent it), work done before a plan existed, the plan
    /// with each step's work, what followed the last step, and the summary.
    @ViewBuilder
    private func feedTurnView(
        _ feed: FeedTurn, isTail: Bool, turnRuns: [AgentRunRecord], context: FeedRowContext,
        recovery: (record: AgentRunRecord, presentation: ConversationRecoveryPresentation)?
    ) -> some View {
        let finishedRuns = turnRuns.filter {
            $0.kind != "comparison" && AgentRunSummary.isFinished($0.status) && $0.runtimeState?.councilConfiguration == nil
        }
        let turnMessages = feed.items.map(\.message)
        let footerOwner = feed.items.last { !$0.message.isUser && !$0.message.isTool
            && $0.assistantPresentation != .thinkingOnly }?.message
        let streaming = isTail && isThreadGenerating ? currentTurnAssistant : nil
        let shape = streaming == nil ? nil : transcript.streamingShape
        let host = feedHost(footerOwner: footerOwner, context: context, run: feed.run ?? turnRuns.first)
        let structured = hasStructuredRun
        let blocks: ([ConversationTimelineItem]) -> [FeedBlock] = { items in
            FeedBlock.blocks(for: items.filter { item in
                CouncilTranscriptPresentation.shows(item.message, records: turnRuns, messages: turnMessages)
                    && ComparisonTranscriptPresentation.shows(item.message, records: turnRuns)
            }, notes: feed.noteCaptions, streaming: streaming, streamingShape: shape,
               streamingKeepsEmptyRow: !structured, hidesCompletion: !finishedRuns.isEmpty)
        }
        #if DEBUG
        let before = FeedProbe.measure("blocks") { blocks(feed.before) }, after = blocks(feed.after)
        #else
        let before = blocks(feed.before), after = blocks(feed.after)
        #endif
        VStack(alignment: .leading, spacing: FeedMetrics.sectionGap) {
            if let prompt = feed.prompt {
                feedPrompt(prompt, feed: feed, turnRuns: turnRuns, context: context)
            }
            if !before.isEmpty {
                // A run saved before the app kept its plan's history can hold
                // most of its work here: build only what is on screen.
                FeedBlocksView(blocks: before, lazy: feed.hasPlan && !(isTail && isThreadGenerating) && before.count > 40,
                               expansion: feedExpansion, host: host)
            }
            if feed.hasPlan {
                feedPlan(feed, blocks: blocks, host: host, isTail: isTail, recovery: recovery, canRetry: context.canRetry)
            }
            if !after.isEmpty {
                FeedBlocksView(blocks: after, expansion: feedExpansion, host: host)
            }
            ForEach(finishedRuns) { record in
                feedSummary(record, feed: feed)
            }
            if context.canRetry, isTail, !feed.hasPlan {
                Button {
                    guard !runtime.runtimeOperationActive,
                          controller.canRetryFailedAgentRun(in: thread) else { return }
                    _ = controller.regenerateLastResponse(in: thread, runtime: runtime)
                } label: {
                    Label("Retry", systemImage: "arrow.clockwise")
                }
                .buttonStyle(.borderless)
                .font(LLMiniType.body)
                .accessibilityIdentifier("agent-failed-turn-retry")
            }
        }
        .environment(\.liveStreamActivity, streaming == nil ? nil : feedStreamActivity)
        .id(feed.lastTurnID)
    }

    @ViewBuilder
    private func feedPrompt(_ item: ConversationTimelineItem, feed: FeedTurn, turnRuns: [AgentRunRecord],
                            context: FeedRowContext) -> some View {
        let structuredRuns = turnRuns.contains { $0.runtimeState?.councilFlowStorage != nil || $0.kind == "comparison" }
        VStack(alignment: .leading, spacing: LLMiniUI.Space.lg) {
            if let task = feedScheduledTask(turnRuns) {
                FeedScheduledTaskCard(task: task.card, edit: openScheduledTask.map { open in { open(task.id) } })
            } else {
                feedRow(item, footerOwner: nil, context: context)
            }
            if !feed.hasPlan, !structuredRuns {
                runDurationHeader(for: item, isLatestUser: item.message === context.lastUser)
            }
            ForEach(turnRuns) { record in
                if record.kind == "comparison" {
                    ComparisonTurnView(record: record)
                } else if record.runtimeState?.councilFlowStorage != nil {
                    CouncilStagesView(record: record)
                }
                if let goal = record.runtimeState?.goalProgress {
                    AgentGoalProgressView(progress: goal,
                        isActive: isThreadGenerating && record.status == .running)
                }
            }
        }
        .id(item.id)
    }

    /// The occurrences of this chat's tasks that were skipped or could not
    /// start: each has a card above the composer until its task runs again.
    private var scheduledNotices: [ScheduledTaskNotice] {
        guard let scheduledTasks, !thread.isTemporary else { return [] }
        _ = scheduledTasks.revision
        let copy = ScheduledTaskCopy.current, now = Date()
        return scheduledTasks.tasks(ownedBy: thread).compactMap { task in
            ScheduledTaskNotice.facts(of: task, appName: scheduledTasks.computerApp(of: task)?.applicationName)
                .flatMap { ScheduledTaskNotice.make($0, now: now, copy: copy) }
        }
    }

    private func performScheduledNotice(_ notice: ScheduledTaskNotice, _ action: ScheduledTaskNotice.Action) {
        guard let scheduledTasks,
              let task = scheduledTasks.tasks(ownedBy: thread).first(where: { $0.id == notice.taskID }) else { return }
        if action == .editTask {
            openScheduledTask?(notice.taskID)
            return
        }
        scheduledNoticeTask?.cancel()
        scheduledNoticeBusy = notice.id
        scheduledNoticeErrors[notice.id] = nil
        scheduledNoticeTask = Task { @MainActor in
            defer { if scheduledNoticeBusy == notice.id { scheduledNoticeBusy = nil } }
            do {
                if case .allowApp = action {
                    guard let app = scheduledTasks.computerApp(of: task) else { throw ScheduledTaskError.needsTaskAppAccess }
                    let grant = try? ScheduledComputerGrant.decode(task.computerGrantData)
                    try await scheduledTasks.allowAppAccess(app,
                        mode: (try? grant?.access)?.observationMode ?? .accessibleText, task: task)
                } else {
                    try await scheduledTasks.runNow(task)
                }
            } catch is CancellationError {
            } catch {
                scheduledNoticeErrors[notice.id] = error.localizedDescription
            }
        }
    }

    /// The card of the scheduled task that started this turn's run. The task
    /// is only read here; a task that was deleted leaves the prompt as it is.
    private func feedScheduledTask(_ runs: [AgentRunRecord]) -> (id: UUID, card: FeedScheduledTask)? {
        guard let record = runs.first(where: { $0.scheduledTaskIDStorage != nil }),
              let identifier = record.scheduledTaskIDStorage,
              let task = scheduledTasks?.tasks.first(where: { $0.id == identifier }) else { return nil }
        let started = String(localized: "started \(record.createdAt.formatted(date: .omitted, time: .shortened))")
        // The task's own mode and place, as its row in the list states them:
        // a Computer task works in its app whatever mode the chat is in.
        let facts = ScheduledTaskRowPolicy.cardFacts(
            recurrence: ScheduledTaskRecurrence(rawValue: task.recurrenceStorage),
            mode: (try? task.executionMode()) ?? (thread.agentMode ? .agent : .chat),
            model: task.modelDisplayName ?? record.modelDisplayName,
            folder: ProjectFolderSelection.presentationPath(thread.projectPath).map { ($0 as NSString).lastPathComponent },
            app: scheduledTasks?.computerApp(of: task)?.applicationName)
        return (identifier, FeedScheduledTask(title: task.title, started: started, instructions: task.instructions, facts: facts))
    }

    /// The plan: its header and one line a step. A finished step is closed
    /// and builds nothing until the reader opens it; the step in work is open.
    @ViewBuilder
    private func feedPlan(
        _ feed: FeedTurn, blocks: @escaping ([ConversationTimelineItem]) -> [FeedBlock], host: FeedHost, isTail: Bool,
        recovery: (record: AgentRunRecord, presentation: ConversationRecoveryPresentation)?, canRetry: Bool
    ) -> some View {
        let live = isTail && hasStructuredRun && isThreadGenerating
        // The newest run's rows are known to the composer by their step alone.
        let scrollID: (FeedStep) -> String = { step in
            isTail ? FeedPlanOutline.scrollID(step.key) : "feed-step." + step.id
        }
        VStack(alignment: .leading, spacing: 0) {
            FeedPlanHeader(done: feed.stepsDone, total: feed.stepsTotal,
                duration: live ? nil : feed.prompt?.runDurationMessage?.totalDurationSeconds.map(FeedDuration.coarse),
                startedAt: live ? controller.presentationRunStartedAt(for: thread) : nil,
                outline: feed.outline(scrollID: scrollID),
                select: { row in if row.opensStep { planScrollRequest = PlanScrollRequest(id: row.id) } })
            // What the run did before it wrote the plan: the first row, closed,
            // like a finished step without a number.
            if let beforePlan = feed.beforePlan {
                FeedStepSection(step: beforePlan, expansion: feedExpansion, host: host, blocks: blocks,
                                lazyAbove: 40) { EmptyView() }
                    .id("feed-step." + beforePlan.id)
            }
            ForEach(feed.steps) { step in
                FeedStepSection(step: step, expansion: feedExpansion, host: host, blocks: blocks) {
                    if isTail { feedStoppedActions(recovery: recovery, canRetry: canRetry) }
                }
                .id(scrollID(step))
            }
        }
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("feed-plan")
        .conversationGeometrySurface("feed-plan")
    }

    /// Under the step a run stopped in: the actions the run line offers too.
    @ViewBuilder
    private func feedStoppedActions(
        recovery: (record: AgentRunRecord, presentation: ConversationRecoveryPresentation)?, canRetry: Bool
    ) -> some View {
        let busy = isThreadGenerating || runtime.runtimeOperationActive
        if let recovery, let action = recovery.presentation.action {
            FeedStoppedActions(
                primaryTitle: action == .compactAndContinue ? String(localized: "Compact & Continue")
                    : recovery.record.status == .pausedByUser
                        ? AgentActionBudgetPolicy.resumeActionTitle(for: recovery.record.runtimeState)
                        : String(localized: "Retry step"),
                primary: { performRecovery(recovery.record, action: action) },
                continueWithNote: { noteFocusRequest = UUID() }, disabled: busy)
        } else if canRetry {
            FeedStoppedActions(primaryTitle: String(localized: "Retry"), primary: {
                guard !runtime.runtimeOperationActive, controller.canRetryFailedAgentRun(in: thread) else { return }
                _ = controller.regenerateLastResponse(in: thread, runtime: runtime)
            }, continueWithNote: { noteFocusRequest = UUID() }, disabled: busy)
        } else {
            FeedStoppedActions(continueWithNote: { noteFocusRequest = UUID() }, disabled: busy)
        }
    }

    /// The end of a finished run. Every number is one the app has saved.
    @ViewBuilder
    private func feedSummary(_ record: AgentRunRecord, feed: FeedTurn) -> some View {
        let changes = AgentRunSummary(record: record, checkpoints: thread.fileCheckpoints, messages: thread.messages)
        let shown = feedExpansion.summaries.contains(record.id)
        VStack(alignment: .leading, spacing: LLMiniUI.Space.md) {
            FeedRunSummaryBlock(summary: feedRunSummary(record, changes: changes, feed: feed),
                showChanges: { feedExpansion.toggle(\.summaries, record.id) }, changesShown: shown,
                runDetails: { traceRecord = record })
            if shown {
                AgentRunSummaryCard(summary: changes,
                    canUndo: !rollbackInProgress && thread.fileCheckpoints.contains { checkpoint in
                        checkpoint.runIdentifier == record.id.uuidString.lowercased()
                            && controller.canRewindAgentFile(relativePath: checkpoint.relativePath,
                                runIdentifier: checkpoint.runIdentifier, in: thread)
                    }, undo: {
                        rollbackTargetRunIdentifier = record.id.uuidString.lowercased()
                        showsRollbackConfirmation = true
                    })
            }
        }
    }

    private func feedRunSummary(_ record: AgentRunRecord, changes: AgentRunSummary, feed: FeedTurn) -> FeedRunSummary {
        var summary = FeedRunSummary()
        summary.outcome = record.status == .completed ? .done
            : record.status == .failed || record.status == .incomplete ? .failed : .stopped
        summary.duration = feed.prompt?.runDurationMessage?.totalDurationSeconds.map(FeedDuration.coarse)
        if record.status == .pausedByUser || record.status == .interruptedByShutdown { summary.pausedTitle = changes.statusText }
        if feed.hasPlan, feed.run === record {
            summary.stepsDone = feed.stepsDone; summary.stepsTotal = feed.stepsTotal
        }
        if let data = record.generationMetricsData,
           let metrics = try? JSONDecoder().decode(GenerationRunMetrics.self, from: data) {
            let totals = metrics.totals
            if let tokens = totals.counts["generated"], let seconds = totals.seconds["decode"], tokens > 0, seconds > 0 {
                summary.speed = String(format: String(localized: "%.1f tok/s"), locale: Locale.current, Double(tokens) / seconds)
            }
        }
        if !changes.files.isEmpty {
            summary.filesChanged = changes.files.count
            if changes.countsAvailable { summary.added = changes.added; summary.removed = changes.removed }
        }
        summary.testsPassed = PlanFeedBuilder.testsPassed(in: feed.items.map(\.message))
        return summary
    }

    private var savedTaskRecovery: (record: AgentRunRecord, presentation: ConversationRecoveryPresentation)? {
        let resumable = controller.resumableRun(for: thread)
        let compactable = controller.contextPausedRun(for: thread)
        let latest = controller.latestTaskRun(in: thread)
        let unfinished = latest.flatMap {
            $0.status == .incomplete && ($0.kind == "agent" || $0.kind == "agent-resume") ? $0 : nil
        }
        guard let record = [resumable, compactable, unfinished].compactMap({ $0 })
            .max(by: { $0.updatedAt < $1.updatedAt }) else { return nil }
        return (record, .make(status: record.status, state: record.runtimeState,
            lastError: record.lastError, canResume: resumable?.id == record.id,
            canCompact: compactable?.id == record.id))
    }

    /// The newest agent run of this conversation once it has ended on its own,
    /// was stopped, or failed with nothing left to resume: the run line says
    /// so until the next message. A run that can be resumed is a recovery.
    private var finishedTaskRun: AgentRunRecord? {
        guard !isThreadGenerating, let record = controller.latestTaskRun(in: thread),
              record.kind == "agent" || record.kind == "agent-resume",
              [.completed, .cancelled, .failed].contains(record.status) else { return nil }
        return record
    }

    private func planTasks(of record: AgentRunRecord) -> [AgentRuntime.TaskItem] {
        // A board of tool calls kept without planning is not a plan to count.
        guard let state = record.runtimeState, state.councilConfiguration == nil,
              state.planningEnabledStorage == true else { return [] }
        return state.tasks
    }

    /// The run the composer speaks for: the live one, or the newest saved one.
    private func composerRun(
        recovery: (record: AgentRunRecord, presentation: ConversationRecoveryPresentation)?
    ) -> (mark: RunMark, tasks: [AgentRuntime.TaskItem], step: Int?)? {
        if hasStructuredRun, isThreadGenerating, let activity = controller.presentationActivity(for: thread) {
            return (RunMarkPolicy.mark(for: activity.state),
                    activity.state.isCouncil || !activity.planningEnabled ? [] : activity.tasks, activity.step)
        }
        if let recovery {
            let mark = RunMarkPolicy.mark(forSaved: recovery.record.status,
                isCritical: recovery.presentation.isCritical) ?? .paused
            return (mark, planTasks(of: recovery.record), recovery.record.runtimeState?.currentStep)
        }
        if let record = finishedTaskRun,
           let mark = RunMarkPolicy.mark(forSaved: record.status, isCritical: false) {
            return (mark, planTasks(of: record), record.runtimeState?.currentStep)
        }
        return nil
    }

    private func planPosition(of record: AgentRunRecord) -> String? {
        let tasks = planTasks(of: record)
        return tasks.isEmpty ? nil : AgentPlanChecklistProgress(tasks: tasks).positionText()
    }

    /// A paused or failed run: its title, where the plan stands, and what can
    /// be done about it. The explanation stays above the composer.
    private func recoveryRunLine(record: AgentRunRecord, presentation: ConversationRecoveryPresentation,
                                 mark: RunMark, plan: FeedPlanOutline?,
                                 selectPlanStep: @escaping (FeedPlanOutline.Row) -> Void) -> some View {
        let busy = isThreadGenerating || runtime.runtimeOperationActive
        return ComposerRunStateLine(mark: mark, title: presentation.title, detail: plan == nil ? planPosition(of: record) : nil,
                                    identifier: "recovery.banner", titleIdentifier: "recovery.title",
                                    isModelLoaded: isComposerModelLoaded, plan: plan, selectPlanStep: selectPlanStep) {
            if let action = presentation.action {
                if canUse8BitKVAndResume(record) {
                    Button("Use 8-bit KV and resume") {
                        Task { await use8BitKVAndResume(record) }
                    }
                    .buttonStyle(ComposerRunActionStyle())
                    .disabled(busy)
                    .accessibilityIdentifier("recovery.use8BitKV")
                    .composerTrailing()
                }
                Button(action == .compactAndContinue ? String(localized: "Compact & Continue")
                       : record.runtimeState?.councilConfiguration != nil ? String(localized: "Resume Council")
                       : AgentActionBudgetPolicy.resumeActionTitle(for: record.runtimeState)) {
                    performRecovery(record, action: action)
                }
                .buttonStyle(ComposerRunActionStyle())
                .disabled(busy)
                .accessibilityIdentifier("recovery.action")
                .composerTrailing()
            }
            Menu {
                Button("Details") { traceRecord = record }
                if record.status == .pausedByUser || record.status == .interruptedByShutdown {
                    Button("Hand off to another model") { handoffRecord = record }
                        .disabled(busy)
                }
            } label: {
                ComposerIconButtonLabel(systemImage: "ellipsis")
            }
            .menuStyle(.borderlessButton)
            .menuIndicator(.hidden)
            .fixedSize()
            .accessibilityLabel("More run actions")
            .accessibilityIdentifier("recovery.more")
            .composerTrailing()
        }
    }

    /// The explanation of a paused or failed run, and the place to add what
    /// a blocked Goal needs. Plain text above the composer, without a box.
    @ViewBuilder
    private func recoveryDetail(record: AgentRunRecord,
                                presentation: ConversationRecoveryPresentation) -> some View {
        let blocked = record.runtimeState?.goalProgress?.outcome?.kind == .blocked
        if presentation.detail != nil || blocked {
            VStack(alignment: .leading, spacing: 6) {
                if let detail = presentation.detail {
                    Text(detail)
                        .font(LLMiniType.caption)
                        .foregroundStyle(LLMiniUI.textSecondary)
                        .fixedSize(horizontal: false, vertical: true)
                        .textSelection(.enabled)
                        .accessibilityIdentifier("recovery.detail")
                }
                if blocked {
                    TextField("Additional information for this Goal", text: Binding(
                        get: { goalClarifications[record.id] ?? "" },
                        set: { goalClarifications[record.id] = $0 }
                    ), axis: .vertical)
                    .lineLimit(2...4)
                    .textFieldStyle(.roundedBorder)
                    .accessibilityIdentifier("goal-clarification")
                    Text("This information supplements the task; reviewed criteria, permissions and limits stay unchanged.")
                        .font(LLMiniType.caption).foregroundStyle(LLMiniUI.textSecondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            .padding(.horizontal, LLMiniUI.Space.xs)
            .frame(maxWidth: .infinity, alignment: .leading)
        }
    }

    /// A run that finished, was stopped or failed: Done or Stopped, where the
    /// plan ended, and how long the run worked or what stopped it.
    private func finishedRunLine(record: AgentRunRecord, mark: RunMark, canRetry: Bool, plan: FeedPlanOutline?,
                                 selectPlanStep: @escaping (FeedPlanOutline.Row) -> Void) -> some View {
        let worked = ResponseDurationPresentationPolicy.completedRunCaption(
            seconds: timelineItems.last(where: { $0.message.isUser })?.runDurationMessage?.totalDurationSeconds)
        let reason = mark == .failed ? ComposerRunLinePolicy.firstLine(record.lastError) : nil
        // With a plan, its position is the control that opens it, ahead of the rest.
        let detail = [plan == nil ? planPosition(of: record) : nil, reason ?? worked].compactMap { $0 }.joined(separator: " · ")
        return ComposerRunStateLine(mark: mark, title: mark.accessibilityLabel,
                                    detail: detail.isEmpty ? nil : detail, identifier: "composer.runFinished",
                                    isModelLoaded: isComposerModelLoaded, plan: plan, selectPlanStep: selectPlanStep) {
            if mark == .failed, canRetry {
                Button("Retry") {
                    guard !runtime.runtimeOperationActive,
                          controller.canRetryFailedAgentRun(in: thread) else { return }
                    _ = controller.regenerateLastResponse(in: thread, runtime: runtime)
                }
                .buttonStyle(ComposerRunActionStyle())
                .accessibilityIdentifier("composer.runFinished.retry")
                .composerTrailing()
            }
            Button("Run details…") { traceRecord = record }
                .buttonStyle(.plain)
                .font(LLMiniType.body)
                .foregroundStyle(LLMiniUI.textSecondary)
                .frame(minHeight: ComposerControlMetrics.height)
                .accessibilityIdentifier("composer.runFinished.details")
                .composerTrailing()
        }
    }

    private func canUse8BitKVAndResume(_ record: AgentRunRecord) -> Bool {
        record.runtimeState?.contextMemoryShortageStorage != nil
            && controller.resumableRun(for: thread)?.id == record.id
            && !thread.kvCacheMode.isQuantized
            && record.runtimeState?.nativeMemoryAdaptationStorage?.restoredBits(
                modelIdentifier: record.modelIdentifier ?? "", settings: ChatGenerationSettings(thread: thread)) == nil
            && engine.supports8BitKVCache
            && engine.loadedModel?.id == record.modelIdentifier
    }

    private func use8BitKVAndResume(_ record: AgentRunRecord) async {
        guard !controller.isGenerating(thread: thread), !runtime.runtimeOperationActive,
              canUse8BitKVAndResume(record) else { return }
        do {
            try chatStore.updateChatSettings(thread, operation: "save 8-bit KV cache for resume") {
                $0.kvCacheMode = .quantized8Bit
                $0.contextTokens = 0
            }
            runtime.invalidateSession(for: thread.runtimeDescriptor)
        } catch {
            controller.agentPersistenceWarning = String(localized: "The chat settings could not be saved: \(error.localizedDescription)")
            return
        }
        let resumed = await controller.resumeInterruptedRun(in: thread, runtime: runtime,
            availableModels: modelLibrary.models,
            goalClarification: record.runtimeState?.goalProgress?.outcome?.kind == .blocked
                ? goalClarifications[record.id] : nil, expectedRunID: record.id)
        if resumed { goalClarifications[record.id] = nil }
    }

    private var dockedPlan: (runID: UUID?, tasks: [AgentRuntime.TaskItem])? {
        if isThreadGenerating {
            guard hasStructuredRun, let activity = controller.presentationActivity(for: thread),
                  !activity.state.isCouncil, activity.planningEnabled, !activity.tasks.isEmpty else { return nil }
            return (controller.activeRunReference?.id, activity.tasks)
        }
        guard let record = controller.latestTaskRun(in: thread),
              !ChatController.userPauseWasSuperseded(record, in: thread),
              [.pausedByUser, .pausedResumable, .pausedForContext].contains(record.status),
              let state = record.runtimeState, state.councilConfiguration == nil,
              state.planningEnabledStorage == true, !state.tasks.isEmpty else { return nil }
        return (record.id, state.tasks)
    }

    private var planExpansion: Binding<Bool> {
        Binding(get: { thread.livePlanExpandedStorage ?? false }, set: { expanded in
            do {
                try chatStore.setChatSetting(thread, keyPath: \ChatThread.livePlanExpandedStorage,
                    value: Optional(expanded), operation: "save live plan expansion")
            } catch {
                controller.agentPersistenceWarning = String(localized: "The chat settings could not be saved: \(error.localizedDescription)")
            }
        })
    }

    private func finishTraceHandoff() {
        guard let pending = handoffAfterTrace else { return }
        handoffAfterTrace = nil
        Task { @MainActor in
            await controller.pauseForHandoff(in: thread, expectedRunID: pending.runID, runtime: runtime)
            if let record = thread.runRecords.first(where: { $0.id == pending.recordID }), record.status == .pausedByUser {
                handoffRecord = record
            }
        }
    }

    private var latestAgentRun: AgentRunRecord? {
        thread.runRecords
            .filter { $0.kind == "agent" || $0.kind == "agent-resume" }
            .max { $0.updatedAt < $1.updatedAt }
    }

    private func beginContextualSkillCreation(from record: AgentRunRecord) {
        guard record.status == .completed,
              !runtime.runtimeOperationActive,
              engine.isModelLoaded,
              var state = record.runtimeState
        else { return }
        if state.finalAnswer?.trimmingCharacters(
            in: .whitespacesAndNewlines
        ).isEmpty ?? true {
            state.finalAnswer = sortedMessages.last(where: {
                !$0.isUser
                    && !$0.isTool
                    && $0.timestamp >= record.createdAt
                    && $0.timestamp
                        <= record.updatedAt.addingTimeInterval(2)
            })?.content
        }
        let request = ContextualSkillDraftRequestBuilder.build(
            goal: record.goal,
            state: state
        )
        guard !request.isEmpty,
              request.utf8.count
                <= RuntimeCoordinator.maximumSkillDraftRequestBytes
        else { return }
        contextualSkillMessage = nil
        contextualSkillCreation = ContextualSkillCreationSeed(request: request)
    }

    @ViewBuilder
    private func runDurationHeader(
        for item: ConversationTimelineItem, isLatestUser: Bool
    ) -> some View {
        if isLatestUser,
           let startedAt = controller.presentationRunStartedAt(for: thread) {
            RunDurationHeader(startedAt: startedAt,
                isWaitingForUser: controller.presentationActivity(for: thread)?.state.isWaitingForUser == true)
        } else {
            RunDurationHeader(startedAt: nil,
                completedSeconds: item.runDurationMessage?.totalDurationSeconds)
        }
    }
}

/// One total-duration row belongs to the user turn, independent of its
/// changing activity, reasoning disclosures and tool results.
struct RunDurationHeader: View {
    let startedAt: Date?
    var completedSeconds: Double? = nil
    var step: Int? = nil
    var isWaitingForUser = false

    var body: some View {
        if let startedAt, isWaitingForUser {
            Text(ResponseDurationPresentationPolicy.activeRunCaption(startedAt: startedAt, now: .now))
                .font(LLMiniType.body).monospacedDigit().foregroundStyle(LLMiniUI.textSecondary)
                .frame(height: 18).frame(maxWidth: .infinity, alignment: .leading)
                .accessibilityIdentifier("run-total-elapsed")
        } else if let startedAt {
            ChatElapsedClock(startedAt: startedAt, step: step)
                .frame(height: 18)
                .frame(maxWidth: .infinity, alignment: .leading)
        } else if let caption = ResponseDurationPresentationPolicy.completedRunCaption(seconds: completedSeconds) {
            Text(caption)
                .font(LLMiniType.body)
                .foregroundStyle(LLMiniUI.textSecondary)
                .monospacedDigit()
                .frame(maxWidth: .infinity, alignment: .leading)
                .accessibilityIdentifier("run-total-elapsed")
        }
    }
}

struct AgentTraceViewer: View {
    let record: AgentRunRecord
    let runtime: RuntimeCoordinator
    var onHandoff: (() -> Void)? = nil
    var handoffDisabled = false

    @Environment(\.dismiss) private var dismiss
    @State private var filter = TraceFilter.all

    private enum TraceFilter: String, CaseIterable, Identifiable {
        case all = "All"
        case lifecycle = "Lifecycle"
        case tools = "Tools"
        case errors = "Errors"

        var id: String { rawValue }
    }

    private enum DiagnosticStatus: String {
        case available = "Available"
        case approvalRequired = "Approval required"
        case policyBlocked = "Policy blocked"
        case unavailable = "Unavailable"
        case failed = "Failed"
    }

    private struct ToolDiagnostic: Identifiable {
        let id: String
        let name: String
        let status: DiagnosticStatus
        let detail: String
    }

    private struct Line: Identifiable {
        enum Category {
            case lifecycle
            case tool
            case error
        }

        let id: UUID
        let timestamp: Date
        let text: String
        let category: Category
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack {
                VStack(alignment: .leading, spacing: 2) {
                    Text("Agent Trace")
                        .font(LLMiniType.title)
                    Text("Run \(record.id.uuidString.lowercased())")
                        .font(LLMiniType.monoSmall)
                        .foregroundStyle(LLMiniUI.textSecondary)
                }
                Spacer()
                if let onHandoff {
                    Menu {
                        Button("Pause for model handoff", action: onHandoff).disabled(handoffDisabled)
                    } label: { Image(systemName: "ellipsis").frame(width: 20) }
                    .menuStyle(.borderlessButton)
                    .accessibilityLabel("Run details…")
                    .conversationGeometrySurface("agent-run-details-menu")
                }
                Button("Copy Error") { copy(MCPToolLabels.shared.displayText(record.lastError ?? stopReason)) }
                    .disabled((record.lastError ?? "").isEmpty && stopReason == "—")
                Button("Copy Trace") { copy(traceText) }
                Button("Done") { dismiss() }
                    .keyboardShortcut(.defaultAction)
            }

            HStack(spacing: 18) {
                traceMetric("Status", record.runtimeState?.computerUnknownOutcomeStorage != nil
                    ? String(localized: "Needs review") : runStatusLabel)
                traceMetric("Step", stepLabel)
                traceMetric("Context", contextLabel)
                traceMetric("Effective budget", effectiveBudgetLabel)
                traceMetric("Stop reason", stopReasonLabel)
            }

            DisclosureGroup("Tool diagnostics") {
                Grid(alignment: .leading, horizontalSpacing: 16, verticalSpacing: 5) {
                    ForEach(toolDiagnostics) { diagnostic in
                        GridRow {
                            Text(diagnostic.name).font(LLMiniType.monoSmall)
                            Text(LocalizedStringKey(diagnostic.status.rawValue))
                                .font(LLMiniType.captionStrong)
                                .foregroundStyle(color(for: diagnostic.status))
                            Text(diagnostic.detail)
                                .font(LLMiniType.caption)
                                .foregroundStyle(LLMiniUI.textSecondary)
                        }
                    }
                }
                .padding(.top, 6)
            }

            Picker("Filter", selection: $filter) {
                ForEach(TraceFilter.allCases) { item in
                    Text(LocalizedStringKey(item.rawValue)).tag(item)
                }
            }
            .pickerStyle(.segmented)
            .frame(maxWidth: 420)

            ScrollView {
                LazyVStack(alignment: .leading, spacing: 5) {
                    if filteredLines.isEmpty {
                        Text("No matching trace events recorded.")
                            .foregroundStyle(LLMiniUI.textSecondary)
                    } else {
                        ForEach(filteredLines) { line in
                            Text("\(line.timestamp.formatted(date: .omitted, time: .standard))  \(line.text)")
                                .frame(maxWidth: .infinity, alignment: .leading)
                        }
                    }
                }
                .font(.system(.caption, design: .monospaced))
                .textSelection(.enabled)
                .padding(12)
            }
            .background(LLMiniUI.subtleFill, in: RoundedRectangle(cornerRadius: LLMiniUI.Radius.md))
        }
        .padding(20)
        .llminiSheetSize(minWidth: 720, idealWidth: 720, minHeight: 500)
    }

    private func traceMetric(_ title: String, _ value: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(LocalizedStringKey(title)).font(LLMiniType.micro).foregroundStyle(LLMiniUI.textSecondary)
            Text(value).font(LLMiniType.metric).lineLimit(1)
        }
    }

    private var toolDiagnostics: [ToolDiagnostic] {
        let permissions = record.runtimeState?.permissionProfile ?? []
        let workspace = record.thread?.projectPath
        let validatedWorkspace = workspace.flatMap(ProjectFolderSelection.presentationPath)
        let hasWorkspace = validatedWorkspace != nil
        let mutationStatus: DiagnosticStatus = permissions.contains(.workspaceMutation)
            ? .approvalRequired : .policyBlocked
        let processStatus: DiagnosticStatus
        if !permissions.contains(.processExecution) {
            processStatus = .policyBlocked
        } else if SafeShellRunner.bundledIfAvailable() != nil {
            processStatus = .approvalRequired
        } else {
            processStatus = .unavailable
        }
        let projectCommandStatus: DiagnosticStatus
        if !permissions.contains(.processExecution) {
            projectCommandStatus = .policyBlocked
        } else if WorkspaceCommandRunner.bundledIfAvailable() != nil {
            projectCommandStatus = .approvalRequired
        } else {
            projectCommandStatus = .unavailable
        }
        let gitAvailable = GitSandboxRunner.bundledIfAvailable() != nil && hasWorkspace
        let mcpConfigured = validatedWorkspace.map {
            FileManager.default.fileExists(
                atPath: URL(fileURLWithPath: $0)
                    .appendingPathComponent(".llmini/mcp.json").path
            )
        } ?? false
        return [
            .init(id: "list", name: "list_files", status: hasWorkspace ? .available : .unavailable, detail: String(localized: "bounded directory pages, depth 1-3")),
            .init(id: "read", name: "read_file", status: hasWorkspace ? .available : .unavailable, detail: String(localized: "bounded line pages")),
            .init(id: "search", name: "search_code", status: hasWorkspace ? .available : .unavailable, detail: String(localized: "bounded workspace regex search")),
            .init(id: "write", name: "write/edit", status: hasWorkspace ? mutationStatus : .unavailable, detail: String(localized: "file-task approval boundary")),
            .init(id: "shell", name: "run_command", status: processStatus, detail: String(localized: "read-only argv policy")),
            .init(id: "git", name: "git", status: gitAvailable ? .approvalRequired : .unavailable, detail: String(localized: "reads and separately approved mutations")),
            .init(id: "build", name: "build/test", status: projectCommandStatus, detail: String(localized: "structured project command")),
            .init(id: "mcp", name: "MCP", status: mcpConfigured ? .approvalRequired : .unavailable, detail: String(localized: "project-local stdio configuration")),
            .init(id: "delegate", name: "delegate_task", status: permissions.contains(.readOnly) ? .available : .policyBlocked, detail: String(localized: "isolated local child context")),
        ]
    }

    private func color(for status: DiagnosticStatus) -> Color {
        switch status {
        case .available: LLMiniUI.success
        case .approvalRequired: LLMiniUI.warn
        case .policyBlocked, .failed: LLMiniUI.danger
        case .unavailable: LLMiniUI.inkMuted
        }
    }

    private var stepLabel: String {
        guard let state = record.runtimeState else { return "—" }
        return "\(state.currentStep) / \(AgentActionBudgetPolicy.displayLimit(state.maximumSteps))"
    }

    private var contextLabel: String {
        guard let state = record.runtimeState else { return "—" }
        return String(localized: "\(state.contextState.currentPromptTokens.formatted()) tokens")
    }

    private var effectiveBudgetLabel: String {
        guard let value = record.runtimeState?.contextState.budget?.effectivePromptTokens
        else { return "—" }
        return String(localized: "\(value.formatted()) tokens")
    }

    private var runStatusLabel: String {
        switch record.status {
        case .queued: String(localized: "Queued")
        case .running: String(localized: "Running")
        case .compacting: String(localized: "Compacting")
        case .recovering: String(localized: "Recovering")
        case .retryBackoff: String(localized: "Retrying")
        case .waitingForApproval: String(localized: "Waiting for approval")
        case .completed: String(localized: "Completed")
        case .incomplete: String(localized: "Incomplete")
        case .cancelled: String(localized: "Cancelled")
        case .failed: String(localized: "Failed")
        case .pausedResumable, .pausedForContext: String(localized: "Paused for context")
        case .pausedByUser: String(localized: "Paused")
        case .interruptedByShutdown: String(localized: "Interrupted")
        }
    }

    private var stopReason: String {
        switch record.status {
        case .cancelled:
            return AgentRuntime.TraceStopReason.cancelled.rawValue
        case .incomplete:
            return AgentRuntime.TraceStopReason.unverifiedCompletion.rawValue
        case .failed:
            if record.runtimeState?.stopReason == .maximumSteps {
                return AgentRuntime.TraceStopReason.maxSteps.rawValue
            }
            return latestTraceStopReason
                ?? AgentRuntime.TraceStopReason.toolFailure.rawValue
        case .pausedResumable, .pausedForContext, .interruptedByShutdown:
            return latestTraceStopReason
                ?? AgentRuntime.TraceStopReason.unknown.rawValue
        case .pausedByUser:
            return "userPause"
        case .queued, .running, .compacting, .recovering, .retryBackoff,
             .waitingForApproval, .completed:
            return "—"
        }
    }

    private var stopReasonLabel: String {
        if stopReason == "userPause" { return String(localized: "Paused by you") }
        guard let reason = AgentRuntime.TraceStopReason(rawValue: stopReason) else { return stopReason }
        switch reason {
        case .budgetExceeded: return String(localized: "Context budget exceeded")
        case .modelUnloaded: return String(localized: "Model unloaded")
        case .modelRestoreLimitReached: return String(localized: "Model recovery limit reached")
        case .repetitiveGeneration: return String(localized: "Repeated output")
        case .emptyGeneration: return String(localized: "Empty answer")
        case .maxSteps: return String(localized: "Action limit reached")
        case .toolFailure: return String(localized: "Tool failed")
        case .cancelled: return String(localized: "Cancelled")
        case .compactionFailed: return String(localized: "Compaction failed")
        case .unverifiedCompletion: return String(localized: "Completion not verified")
        case .unknown: return String(localized: "Unknown")
        }
    }

    private var latestTraceStopReason: String? {
        record.runtimeState?.executionTrace.reversed()
            .compactMap(\.stopReason)
            .first?.rawValue
    }

    private var traceLines: [Line] {
        var lines = (record.runtimeState?.executionTrace ?? []).map { event in
            let reason = event.stopReason.map { " stopReason=\($0.rawValue)" } ?? ""
            return Line(
                id: event.id,
                timestamp: event.timestamp,
                text: "agentPhase \(event.phase.rawValue) step=\(event.step)\(reason) · \(MCPToolLabels.shared.displayText(event.summary))",
                category: .lifecycle
            )
        }
        lines.append(contentsOf: (record.runtimeState?.toolHistory ?? []).map { result in
            let outcome = result.succeeded ? "completed" : "failed"
            return Line(
                id: result.callID,
                timestamp: result.finishedAt,
                text: "tool \(MCPToolLabels.shared.tool(result.toolName)?.label ?? result.toolName) \(outcome) bytes=\(result.content.utf8.count) ref=\(result.callID.uuidString.lowercased())",
                category: .tool
            )
        })
        lines.append(contentsOf: (record.runtimeState?.errors ?? []).map { error in
            Line(
                id: UUID(),
                timestamp: error.occurredAt,
                text: "error step=\(error.step) · \(MCPToolLabels.shared.displayText(error.message))",
                category: .error
            )
        })
        lines.append(contentsOf: runtime.lifecycleTrace(for: record.id)
            .filter { $0.timestamp >= record.createdAt }
            .map { event in
                let detail: String
                switch event.kind {
                case .agentState:
                    detail = "agentState \(event.reason)"
                case .idleUnload:
                    detail = "idleUnload \(event.idleUnloadDecision?.rawValue ?? "blocked") · \(event.reason)"
                case .modelLifecycle:
                    detail = "modelLifecycle \(event.reason)"
                }
                return Line(
                    id: event.id,
                    timestamp: event.timestamp,
                    text: detail,
                    category: .lifecycle
                )
            })
        return lines.sorted { $0.timestamp < $1.timestamp }
    }

    private var filteredLines: [Line] {
        traceLines.filter { line in
            switch (filter, line.category) {
            case (.all, _), (.lifecycle, .lifecycle), (.tools, .tool), (.errors, .error):
                true
            default:
                false
            }
        }
    }

    private var traceText: String {
        (["status: \(record.status.rawValue)",
          "computerActionReviewRequired: \(record.runtimeState?.computerUnknownOutcomeStorage != nil)",
          "stopReason: \(stopReason)"]
            + traceLines.map {
                "\($0.timestamp.formatted(.iso8601))  \($0.text)"
            }).joined(separator: "\n")
    }

    private func copy(_ value: String) {
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(value, forType: .string)
    }
}

struct AgentTaskProgressPresentation: Equatable, Sendable {
    struct Row: Equatable, Identifiable, Sendable {
        let id: String
        let title: String
        let status: AgentRuntime.TaskStatus
    }

    let rows: [Row]
    let completedCount: Int
    let totalCount: Int
    let omittedCount: Int
}

/// Converts the runtime's append-only task observations into a small, stable
/// task board. The runtime remains the source of truth; this is presentation
/// only, so adding it does not require another persistence schema.
enum AgentTaskProgressPresentationPolicy {
    static let maximumVisibleRows = 8

    static func presentation(
        for tasks: [AgentRuntime.TaskItem],
        maximumVisibleRows: Int = maximumVisibleRows
    ) -> AgentTaskProgressPresentation {
        var indexByTitle: [String: Int] = [:]
        var deduplicated: [AgentTaskProgressPresentation.Row] = []

        for task in tasks {
            let key = normalizedTitle(task.title)
            guard !key.isEmpty else { continue }
            let row = AgentTaskProgressPresentation.Row(
                id: key,
                title: displayTitle(task.title),
                status: task.status
            )
            if let index = indexByTitle[key] {
                // Keep the first position, but use the newest observation.
                deduplicated[index] = row
            } else {
                indexByTitle[key] = deduplicated.count
                deduplicated.append(row)
            }
        }

        let visibleLimit = max(0, maximumVisibleRows)
        let visible = Array(deduplicated.prefix(visibleLimit))
        return AgentTaskProgressPresentation(
            rows: visible,
            completedCount: deduplicated.count { $0.status == .done },
            totalCount: deduplicated.count,
            omittedCount: max(0, deduplicated.count - visible.count)
        )
    }

    static func normalizedTitle(_ title: String) -> String {
        displayTitle(title).lowercased()
    }

    private static func displayTitle(_ title: String) -> String {
        title
            .split(whereSeparator: \.isWhitespace)
            .joined(separator: " ")
    }
}

/// One bounded disclosure per active run. It keeps the live performance and
/// stop controls from the former strip while making the durable runtime tasks
/// visible as an actual progress card.
enum CouncilProgressPresentationPolicy {
    static let rolePath = "Expert → Critic → Chair"

    static func isCouncilActivity(_ state: RunActivityState) -> Bool {
        state.isCouncil
    }

    static func initiallyExpanded(activityState: RunActivityState) -> Bool {
        false
    }

    static func headerTitle(activityState: RunActivityState) -> String {
        isCouncilActivity(activityState)
            ? String(localized: "Council")
            : String(localized: "Activity")
    }

    /// General Council is tool-free. An explicit Agent + Council run keeps
    /// the normal idle-tool diagnostic because project tools are available.
    static func expectsToolCalls(
        agentMode: Bool,
        computerEnabled: Bool = false,
        runtimeState: AgentRuntime.AgentState? = nil
    ) -> Bool {
        if CouncilExecutionPolicy.isGeneralCouncilState(runtimeState) {
            return false
        }
        if runtimeState?.toolCapabilityManifestStorage?.computerApp != nil {
            return true
        }
        return agentMode || computerEnabled
    }
}

/// Live controls describe the next run. A resumed run keeps the presentation
/// of its durable structured state even if those controls changed while it was
/// paused, otherwise its progress and working animation disappear mid-run.
enum StructuredRunPresentationPolicy {
    static func showsStructuredPresentation(
        agentMode: Bool,
        councilEnabled: Bool,
        isGenerating: Bool,
        latestRunStatus: AgentRunStatus?
    ) -> Bool {
        if agentMode || councilEnabled { return true }
        guard isGenerating, let latestRunStatus else { return false }
        switch latestRunStatus {
        case .queued, .running, .compacting, .recovering, .retryBackoff,
             .waitingForApproval:
            return true
        case .completed, .incomplete, .cancelled, .failed, .pausedResumable,
             .pausedForContext, .pausedByUser, .interruptedByShutdown:
            return false
        }
    }
}

private struct AgentPlanCard: View {
    let tasks: [AgentRuntime.TaskItem]
    let stepsSinceUpdate: Int
    let isLive: Bool
    var activity: RunActivityPresentation? = nil
    var promptPercentage: (@MainActor () -> Int?)? = nil
    var streamActivity: (@MainActor () -> GenerationTokenProgress.Snapshot?)? = nil

    private var isUnupdated: Bool {
        !isLive && tasks.contains(where: { $0.status != .done })
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text("Plan")
                Spacer()
                if isUnupdated {
                    Text("Not updated by the model")
                        .foregroundStyle(LLMiniUI.textTertiary)
                } else {
                    Text(AgentPlanning.freshnessLabel(steps: stepsSinceUpdate))
                        .foregroundStyle(LLMiniUI.textTertiary)
                }
            }
            .accessibilityIdentifier("agent.plan.freshness")
            if isLive, let activity {
                PromptProcessingStatusText(state: activity.state, promptPercentage: promptPercentage,
                    streamActivity: streamActivity, summarizesPromptProcessing: true, prefix: String(localized: "Now: "), suffix: activity.fileCountSuffix)
                    .foregroundStyle(LLMiniUI.textSecondary)
                    .fixedSize(horizontal: false, vertical: true)
                    .accessibilityIdentifier("agent.plan.now")
            }
            let marks = PlanListPolicy.marks(for: tasks, runMark: isLive ? .working : nil)
            ForEach(Array(zip(tasks, marks)), id: \.0.id) { item, mark in
                HStack(alignment: .top, spacing: 8) {
                    PlanStepMarkView(mark: mark)
                    Text(MCPToolLabels.shared.displayText(item.title))
                        .fixedSize(horizontal: false, vertical: true)
                        .foregroundStyle(LLMiniUI.textSecondary)
                }
                .accessibilityElement(children: .combine)
                .accessibilityLabel(MCPToolLabels.shared.displayText(item.title))
                .conversationGeometrySurface("agent-plan-task-" + item.title)
            }
        }
        .font(LLMiniType.caption).foregroundStyle(LLMiniUI.textSecondary)
        .padding(12).accessibilityIdentifier("agent.plan")
    }
}

/// What the run line reads of the model's live output. The engine makes a new
/// progress object for every pass (`LLMEngine.beginInspectionPass`) and has
/// none between passes; the run line stays for the whole run and its Preview
/// watcher keeps the closure it was given. So each call asks the engine for
/// the pass of the moment instead of holding the reader of one pass.
@MainActor
struct AgentRunLineStream {
    let engine: LLMEngine
    let threadID: UUID?

    var snapshot: @MainActor @Sendable () -> GenerationTokenProgress.Snapshot? {
        { [engine, threadID] in engine.agentActivityReader(for: threadID)?.snapshot }
    }

    var percentage: @MainActor () -> Int? {
        { [engine, threadID] in engine.agentActivityReader(for: threadID)?.percentage }
    }
}

/// The run line, the first row inside the composer: the eye, what the model
/// is doing now, the step the run is at (a click opens the whole plan), how
/// long this phase has taken, and Pause. Stop is the composer's round button;
/// token counts and speed are in Runtime details and in the clock's tooltip.
struct AgentPinnedRunBar: View {
    let activity: RunActivityPresentation
    var promptPercentage: (@MainActor () -> Int?)? = nil
    var streamActivity: (@MainActor () -> GenerationTokenProgress.Snapshot?)? = nil
    var progressLineSource: (@MainActor () -> AgentProgressLineSample?)? = nil
    /// The run's plan: "Step 9 of 12 ⌄  Run tests" opens the whole plan.
    var plan: FeedPlanOutline? = nil
    var selectPlanStep: ((FeedPlanOutline.Row) -> Void)? = nil
    var onPause: (() -> Void)? = nil
    /// A run that can be stopped is an interactive run: it offers the live
    /// file preview. The Stop control itself is the composer's.
    var onStop: (() -> Void)? = nil
    /// The live preview, shared by the words and the Preview chip.
    @State private var preview = RunLinePreviewControl()

    private var offersPreview: Bool { onStop != nil && streamActivity != nil && !activity.state.isCouncil }
    private var showsPreviewChip: Bool { offersPreview && preview.watch.hasPreview }

    var body: some View {
        HStack(spacing: 10) {
            RunEyeView(behaviour: RunMarkPolicy.behaviour(for: activity.state))
            let title = Group {
                if activity.state.isCouncil {
                    Text("Council").font(LLMiniType.body).foregroundStyle(LLMiniUI.textPrimary).lineLimit(1)
                } else {
                    AgentRunLineTitle(state: activity.state, promptPercentage: promptPercentage,
                        streamActivity: streamActivity, offersPreview: onStop != nil, preview: preview)
                }
            }
            if showsPreviewChip || (plan != nil && selectPlanStep != nil) {
                // What the model does now keeps its words. As the line narrows
                // the step's title gives way first, then "Preview" keeps only
                // its symbol, then the step chip reads "4/13" (D3). The words
                // take their own width where it fits and are cut only below it:
                // as a button they would otherwise take the chips' room too.
                ViewThatFits(in: .horizontal) {
                    title.fixedSize(horizontal: true, vertical: false)
                    title
                }
                .layoutPriority(1)
                RunLineChipsLayout(spacing: 8) {
                    if showsPreviewChip {
                        RunLinePreviewChip(control: preview)
                            .layoutValue(key: RunLineChipRole.self, value: .preview)
                    }
                    if let plan, let selectPlanStep {
                        FeedPlanButton(outline: plan, identifier: "composer.plan", chip: plan.runLine.step,
                                       compactChip: plan.runLineCompact, trailing: plan.runLine.title,
                                       font: LLMiniType.body, select: selectPlanStep)
                            .conversationGeometrySurface("composer-plan")
                            .layoutValue(key: RunLineChipRole.self, value: .plan)
                    }
                }
                .frame(maxWidth: .infinity, alignment: .trailing)
            } else {
                title
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .layoutPriority(1)
            }
            if let progressLineSource {
                AgentProgressLine(source: progressLineSource)
            }
            if let onPause {
                Button(action: onPause) { ComposerIconButtonLabel(systemImage: "pause.fill", size: 11) }
                    .buttonStyle(.plain)
                    .help(String(localized: "Pause this agent run after the active operation exits safely"))
                    .accessibilityLabel(String(localized: "Pause"))
                    .accessibilityIdentifier("agent-run-pause")
            }
        }
        .frame(minHeight: ComposerControlMetrics.height)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("agent-pinned-run")
        .conversationGeometrySurface("progress")
    }
}

/// Whether the model is writing a file whose live preview can be shown. A
/// timer of its own asks four times a second while the window is on screen
/// and publishes only a change, so the run line is redrawn when a file
/// starts and ends, not with every tick.
@MainActor @Observable
final class RunLinePreviewWatch {
    private(set) var hasPreview = false
    @ObservationIgnored private var revision: UUID?
    @ObservationIgnored var source: (@MainActor () -> GenerationTokenProgress.Snapshot?)?
    @ObservationIgnored var onRevision: (@MainActor (GenerationTokenProgress.Snapshot?) -> Void)?
    @ObservationIgnored private var timer: Timer?
    /// The run line's words are drawn more than once (its `ViewThatFits`
    /// measures two forms, and a form changes when a file starts); each copy
    /// shares this watch. One copy that leaves must not stop it for the others.
    @ObservationIgnored private var holders = Set<UUID>()

    func start(for holder: UUID) {
        holders.insert(holder)
        guard timer == nil else { return }
        let timer = Timer(timeInterval: 0.25, repeats: true) { [weak self] _ in
            MainActor.assumeIsolated { self?.poll() }
        }
        RunLoop.main.add(timer, forMode: .common)
        self.timer = timer
    }

    func stop(for holder: UUID) {
        holders.remove(holder)
        guard holders.isEmpty else { return }
        timer?.invalidate(); timer = nil
    }

    /// One reading now: the first picture is right before the timer's first tick.
    func poll() {
        let snapshot = source?()
        let available = StreamedFilePreviewPresentation.hasPreview(in: snapshot)
        if available != hasPreview { hasPreview = available }
        let next = snapshot?.filePreview?.revision
        if next != revision {
            revision = next
            onRevision?(snapshot)
        }
    }
}

/// The live preview of the file being written, as the run line offers it:
/// whether there is one, and the popover a narrow window shows it in. The
/// words of the run line and the Preview chip share it (D3).
@MainActor @Observable
final class RunLinePreviewControl {
    let watch = RunLinePreviewWatch()
    var showsPopover = false
    @ObservationIgnored let popoverPresentation = StreamedFilePreviewPresentation()
}

/// "Preview" while the model writes a file: the control people are meant to
/// see (the words beside it open the same preview). It looks like the step
/// chip and shows whether the preview is open: the inline pane beside the
/// chat, or the popover in a narrow window. With little room it keeps only
/// its symbol.
struct RunLinePreviewChip: View {
    @Bindable var control: RunLinePreviewControl
    @Environment(\.liveFilePreviewFitsInline) private var fitsInline
    @AppStorage(StreamedFilePreviewPresentation.visibilityKey) private var showsFilePreview = true
    @State private var hovering = false

    private var isOn: Bool { fitsInline ? showsFilePreview : control.showsPopover }

    var body: some View {
        Button {
            if fitsInline { showsFilePreview.toggle() } else { control.showsPopover.toggle() }
        } label: {
            ViewThatFits(in: .horizontal) {
                RunLineChipFace(symbol: "sidebar.right", text: String(localized: "Preview"), on: isOn, hovering: hovering)
                    .fixedSize()
                RunLineChipFace(symbol: "sidebar.right", text: nil, on: isOn, hovering: hovering)
                    .fixedSize()
            }
            .font(LLMiniType.body)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .onHover { hovering = $0 }
        .pointerStyle(.link)
        .popover(isPresented: $control.showsPopover, arrowEdge: .bottom) {
            StreamedFilePreviewPane(presentation: control.popoverPresentation, onClose: { control.showsPopover = false })
                .llminiPopoverWidth(440)
                .frame(height: 360)
        }
        .help(String(localized: "Show or hide the live file preview"))
        .accessibilityLabel(String(localized: "Preview"))
        .accessibilityValue(isOn ? String(localized: "Expanded") : String(localized: "Collapsed"))
        .accessibilityAddTraits(isOn ? [.isButton, .isSelected] : .isButton)
        .accessibilityIdentifier("run-line.preview")
        .conversationGeometrySurface("run-line-preview")
    }
}

/// The face of a run-line chip with a symbol: framed at rest like the step
/// chip, filled while what it opens is open.
struct RunLineChipFace: View {
    let symbol: String
    let text: String?
    let on: Bool
    var hovering = false
    @Environment(\.colorSchemeContrast) private var contrast

    var body: some View {
        let shape = RoundedRectangle(cornerRadius: FeedPlanChip.radius, style: .continuous)
        let increased = contrast == .increased
        HStack(spacing: 5) {
            Image(systemName: symbol).font(.system(size: 11, weight: .medium)).accessibilityHidden(true)
            if let text { Text(verbatim: text).lineLimit(1) }
        }
        .foregroundStyle(on || hovering ? LLMiniUI.textPrimary : LLMiniUI.textSecondary)
        .padding(.horizontal, text == nil ? 7 : FeedPlanChip.horizontalPadding)
        .padding(.vertical, FeedPlanChip.verticalPadding)
        .background(shape.fill(on ? LLMiniUI.control : hovering ? LLMiniUI.field : Color.clear))
        .overlay(shape.strokeBorder(LLMiniUI.outline.opacity(increased ? 0.8 : (on ? 0.45 : 0.32)), lineWidth: 1))
        .contentShape(shape)
    }
}

/// Which chip of the run line a subview is.
enum RunLineChipRole: LayoutValueKey {
    case preview, plan, other
    static let defaultValue = RunLineChipRole.other
}

/// The Preview chip and the step chip, side by side at the trailing edge. As
/// the room shrinks: the step's title gives way first (inside the step
/// button), then "Preview" keeps only its symbol, then the step chip reads
/// "4/13". Each chip chooses its own form from the width it is offered; this
/// layout decides who gives way first.
struct RunLineChipsLayout: Layout {
    var spacing: CGFloat = 8
    /// The step chip and its title take at most this much.
    static let planMaximum: CGFloat = 340

    private func width(of subview: LayoutSubview, offered: CGFloat?) -> CGFloat {
        let isPlan = subview[RunLineChipRole.self] == .plan
        let proposal = isPlan ? offered.map { min($0, Self.planMaximum) } : offered
        let width = subview.sizeThatFits(ProposedViewSize(width: proposal, height: nil)).width
        return isPlan ? min(width, Self.planMaximum) : width
    }

    private func widths(_ available: CGFloat?, _ subviews: Subviews) -> [CGFloat] {
        guard let preview = subviews.firstIndex(where: { $0[RunLineChipRole.self] == .preview }),
              let plan = subviews.firstIndex(where: { $0[RunLineChipRole.self] == .plan }) else {
            return subviews.map { width(of: $0, offered: available) }
        }
        var result = Array(repeating: CGFloat(0), count: subviews.count)
        let full = width(of: subviews[preview], offered: nil)
        let symbol = width(of: subviews[preview], offered: 0)
        guard let available else {
            result[preview] = full
            result[plan] = width(of: subviews[plan], offered: nil)
            return result
        }
        let compact = width(of: subviews[plan], offered: 0)
        // "Preview" stays whole while the step chip need not take its short form.
        let room = max(0, available - full - spacing)
        let planWithFull = width(of: subviews[plan], offered: room)
        if planWithFull > compact + 0.5, planWithFull <= room + 0.5 {
            result[preview] = full; result[plan] = planWithFull
        } else {
            result[preview] = symbol
            result[plan] = width(of: subviews[plan], offered: max(0, available - symbol - spacing))
        }
        return result
    }

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        let sizes = widths(proposal.width, subviews)
        let height = subviews.map { $0.sizeThatFits(.unspecified).height }.max() ?? 0
        let gaps = spacing * CGFloat(max(0, subviews.count - 1))
        return CGSize(width: sizes.reduce(0, +) + gaps, height: height)
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        // The forms are chosen from the width offered, as in `sizeThatFits`:
        // the bounds are already the width those forms use.
        let sizes = widths(proposal.width ?? bounds.width, subviews)
        let used = sizes.reduce(0, +) + spacing * CGFloat(max(0, subviews.count - 1))
        var x = bounds.maxX - used
        for (index, subview) in subviews.enumerated() {
            subview.place(at: CGPoint(x: x, y: bounds.midY), anchor: .leading,
                          proposal: ProposedViewSize(width: sizes[index], height: nil))
            x += sizes[index] + spacing
        }
    }
}

/// The words of the run line. While the model writes a file they are the
/// control that opens and closes the live preview of that file; in every
/// other state they are plain text.
struct AgentRunLineTitle: View {
    let state: RunActivityState
    var promptPercentage: (@MainActor () -> Int?)? = nil
    var streamActivity: (@MainActor () -> GenerationTokenProgress.Snapshot?)? = nil
    /// An interactive run offers the live file preview.
    var offersPreview = true
    /// The preview the run line's Preview chip shares; nil keeps one of its own.
    var preview: RunLinePreviewControl? = nil
    @Environment(\.liveFilePreviewFitsInline) private var fitsInline
    @Environment(\.windowActivityVisible) private var windowActivityVisible
    @AppStorage(StreamedFilePreviewPresentation.visibilityKey) private var showsFilePreview = true
    @State private var ownPreview = RunLinePreviewControl()
    @State private var hovering = false
    /// This copy's claim on the shared watch.
    @State private var holder = UUID()

    private var control: RunLinePreviewControl { preview ?? ownPreview }
    private var watch: RunLinePreviewWatch { control.watch }
    /// With a chip beside it, the chip carries the popover.
    private var ownsPopover: Bool { preview == nil }

    private var words: some View {
        PromptProcessingStatusText(state: Self.wordsState(state, writesFile: offersPreview && streamActivity != nil && watch.hasPreview),
            promptPercentage: promptPercentage,
            streamActivity: streamActivity, hasSweep: true, showsToolProgress: false, trimsEllipsis: true)
    }

    /// While a file is being written the words say what the stream says, as the
    /// preview pane does. A tool call that finished earlier in the same reply
    /// leaves the run at "Editing N files" or "Preparing …"
    /// (`RunActivityState.preparing(tool:)`), states whose words do not read
    /// the stream; the model is still writing, so the line reads the stream.
    static func wordsState(_ state: RunActivityState, writesFile: Bool) -> RunActivityState {
        guard writesFile else { return state }
        switch state {
        case .editingFiles, .preparingTool: return .preparingToolCall
        default: return state
        }
    }

    var body: some View {
        Group {
            if offersPreview, streamActivity != nil, watch.hasPreview {
                let shown = fitsInline ? showsFilePreview : control.showsPopover
                Button {
                    if fitsInline { showsFilePreview.toggle() } else { control.showsPopover.toggle() }
                } label: {
                    words.opacity(hovering ? 0.7 : 1).contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .onHover { hovering = $0 }
                .pointerStyle(.link)
                .popover(isPresented: Binding(get: { ownsPopover && control.showsPopover },
                                              set: { control.showsPopover = $0 }), arrowEdge: .bottom) {
                    StreamedFilePreviewPane(presentation: control.popoverPresentation,
                                            onClose: { control.showsPopover = false })
                        .llminiPopoverWidth(440)
                        .frame(height: 360)
                }
                .help(String(localized: "Show or hide the live file preview"))
                .accessibilityLabel((streamActivity?()?.label(includesProgress: false) ?? state.displayLabel)
                    + ", " + String(localized: "Show or hide the live file preview"))
                .accessibilityValue(shown ? String(localized: "Expanded") : String(localized: "Collapsed"))
                .accessibilityAddTraits(.isButton)
                .accessibilityIdentifier("agent-run-file-preview")
                .conversationGeometrySurface("run-file-preview")
            } else {
                words
            }
        }
        .onAppear { arm() }
        .onChange(of: windowActivityVisible) { _, _ in arm() }
        // The popover's text follows the width the window has now.
        .onChange(of: fitsInline) { _, _ in arm() }
        .onDisappear { watch.stop(for: holder) }
    }

    private func arm() {
        watch.source = offersPreview ? streamActivity : nil
        let control = control, fitsInline = fitsInline
        watch.onRevision = { snapshot in
            if !fitsInline { control.popoverPresentation.update(snapshot) }
        }
        if !fitsInline { control.popoverPresentation.update(watch.source?()) }
        watch.poll()
        if offersPreview, streamActivity != nil, windowActivityVisible { watch.start(for: holder) } else { watch.stop(for: holder) }
    }
}

enum ComposerRunLinePolicy {
    /// The first line of a saved error, for the one-line run line.
    static func firstLine(_ text: String?) -> String? {
        guard let first = text?.split(whereSeparator: \.isNewline).first else { return nil }
        let line = String(first).trimmingCharacters(in: .whitespaces)
        return line.isEmpty ? nil : line
    }
}

/// The run line of a run that is not going on: paused, finished, stopped or
/// stopped with an error. Its actions wrap under the title in a narrow pane.
struct ComposerRunStateLine<Actions: View>: View {
    let mark: RunMark
    let title: String
    var detail: String? = nil
    var identifier = "composer.runState"
    var titleIdentifier = "composer.runState.title"
    /// A resting eye is open while the run's model is still in memory.
    var isModelLoaded = true
    /// The run's plan: its position ("8 of 12") opens the whole plan, the
    /// steps that never began too.
    var plan: FeedPlanOutline? = nil
    var selectPlanStep: ((FeedPlanOutline.Row) -> Void)? = nil
    @ViewBuilder var actions: Actions
    @Environment(\.colorSchemeContrast) private var contrast

    var body: some View {
        let muted = RunMarkPalette.mutedText(increasedContrast: contrast == .increased)
        ComposerFlowLayout(spacing: 10) {
            HStack(spacing: 10) {
                RunEyeView(behaviour: RunMarkPolicy.behaviour(forSaved: mark, isModelLoaded: isModelLoaded), mark: mark)
                // One line each; the whole text is the tooltip.
                Text(verbatim: title)
                    .foregroundStyle(LLMiniUI.textPrimary)
                    .lineLimit(1).truncationMode(.tail)
                    .layoutPriority(1)
                    .help(title)
                    .accessibilityIdentifier(titleIdentifier)
                // The chip "8 of 12 ⌄" keeps its place; the words after it give way.
                if let plan, let selectPlanStep {
                    FeedPlanButton(outline: plan, identifier: "composer.plan", chip: plan.position,
                                   font: LLMiniType.body, select: selectPlanStep)
                        .fixedSize()
                        .conversationGeometrySurface("composer-plan")
                }
                if let detail {
                    Text(verbatim: detail)
                        .foregroundStyle(muted)
                        .monospacedDigit()
                        .lineLimit(1).truncationMode(.tail)
                        .help(detail)
                }
            }
            .font(LLMiniType.body)
            .frame(minHeight: ComposerControlMetrics.height)
            actions
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier(identifier)
        .conversationGeometrySurface("run-state")
    }
}

/// A run-line action: neutral, quiet when secondary.
struct ComposerRunActionStyle: ButtonStyle {
    var isPrimary = false
    @Environment(\.isEnabled) private var isEnabled

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(LLMiniType.control)
            .lineLimit(1)
            .foregroundStyle(isPrimary ? LLMiniUI.canvas : LLMiniUI.textPrimary)
            .padding(.horizontal, 12)
            .frame(height: ComposerControlMetrics.height)
            .background(isPrimary ? LLMiniUI.textPrimary : LLMiniUI.line,
                        in: RoundedRectangle(cornerRadius: 8, style: .continuous))
            .opacity(isEnabled ? (configuration.isPressed ? 0.75 : 1) : 0.45)
            .contentShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
    }
}

/// Historical plan data belongs to its recorded turn, even if another run is live.
struct AgentTurnPlanDetails: View {
    let record: AgentRunRecord
    var showsPlan = true
    var onDetails: () -> Void
    var body: some View {
        HStack(alignment: .top, spacing: LLMiniUI.Space.md) {
            if showsPlan, let state = record.runtimeState, !state.tasks.isEmpty {
                DisclosureGroup("Plan") {
                    AgentPlanCard(tasks: state.tasks, stepsSinceUpdate: AgentPlanning.stepsSinceUpdate(state), isLive: false)
                }
                .font(LLMiniType.caption)
                .conversationGeometrySurface("agent-turn-plan-" + record.id.uuidString.lowercased())
            }
            Spacer(minLength: 0)
            Button("Run details…", action: onDetails).buttonStyle(.plain).font(LLMiniType.caption)
        }
        .foregroundStyle(LLMiniUI.textSecondary)
        .accessibilityIdentifier("agent-turn-details")
    }
}

struct AgentTaskProgressCard: View {
    let activity: RunActivityPresentation
    var tokensPerSecond: Double = 0
    var promptPercentage: (@MainActor () -> Int?)? = nil
    var streamActivity: (@MainActor () -> GenerationTokenProgress.Snapshot?)? = nil
    var goal: String?
    var expectsToolCalls: Bool
    var onPause: (() -> Void)?
    var onStop: (() -> Void)?
    var onHandoff: (() -> Void)?
    var handoffDisabled = false

    @State private var isExpanded: Bool

    init(
        activity: RunActivityPresentation,
        tokensPerSecond: Double = 0,
        promptPercentage: (@MainActor () -> Int?)? = nil,
        streamActivity: (@MainActor () -> GenerationTokenProgress.Snapshot?)? = nil,
        goal: String? = nil,
        expectsToolCalls: Bool = true,
        onPause: (() -> Void)? = nil,
        onStop: (() -> Void)? = nil,
        onHandoff: (() -> Void)? = nil,
        handoffDisabled: Bool = false
    ) {
        self.activity = activity
        self.tokensPerSecond = tokensPerSecond
        self.promptPercentage = promptPercentage
        self.streamActivity = streamActivity
        self.goal = goal
        self.expectsToolCalls = expectsToolCalls
        self.onPause = onPause
        self.onStop = onStop
        self.onHandoff = onHandoff
        self.handoffDisabled = handoffDisabled
        _isExpanded = State(
            initialValue: CouncilProgressPresentationPolicy.initiallyExpanded(
                activityState: activity.state
            )
        )
    }

    private var isCouncil: Bool {
        CouncilProgressPresentationPolicy.isCouncilActivity(activity.state)
    }

    private var taskProgress: AgentTaskProgressPresentation {
        AgentTaskProgressPresentationPolicy.presentation(for: activity.tasks)
    }

    /// Fraction of the run's tool budget already spent, when there is one.
    private var progress: Double? {
        guard let step = activity.step,
              let maximum = activity.maximumSteps,
              maximum > 0
        else { return nil }
        return min(max(Double(step) / Double(maximum), 0), 1)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack(spacing: 0) {
                activitySummary
                    .padding(.trailing, LLMiniUI.Space.md)
                if onPause != nil || onStop != nil || onHandoff != nil {
                    runActions
                }
                Button { isExpanded.toggle() } label: {
                    Image(systemName: "chevron.right")
                        .font(.system(size: 9, weight: .semibold))
                        .foregroundStyle(LLMiniUI.inkFaint)
                        .rotationEffect(.degrees(isExpanded ? 90 : 0))
                        .frame(width: 24, height: 28)
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .accessibilityHidden(true)
            }
            .padding(.leading, LLMiniUI.Space.xs)
            .padding(.trailing, LLMiniUI.Space.sm)
            .frame(minHeight: 40)

            if activity.planningEnabled && !activity.tasks.isEmpty {
                AgentPlanCard(tasks: activity.tasks,
                    stepsSinceUpdate: activity.planStepsSinceUpdate, isLive: true, activity: activity,
                    promptPercentage: promptPercentage, streamActivity: streamActivity)
            }
            if isExpanded {
                VStack(alignment: .leading, spacing: 10) {
                    if isCouncil {
                        Text("1 model · \(CouncilProgressPresentationPolicy.rolePath)")
                            .font(LLMiniType.caption)
                            .foregroundStyle(LLMiniUI.textSecondary)
                    }
                    if let goal, !goal.isEmpty {
                        Text(goal)
                            .font(LLMiniType.caption)
                            .foregroundStyle(LLMiniUI.textSecondary)
                            .lineLimit(3)
                            .textSelection(.enabled)
                    }
                    if activity.planningEnabled {
                        EmptyView()
                    } else if taskProgress.rows.isEmpty {
                        taskRowPlaceholder
                    } else {
                        VStack(alignment: .leading, spacing: 5) {
                            ForEach(taskProgress.rows) { row in
                                taskRow(row)
                            }
                            if taskProgress.omittedCount > 0 {
                                Text("+ \(taskProgress.omittedCount) more steps")
                                    .font(LLMiniType.micro)
                                    .foregroundStyle(LLMiniUI.textTertiary)
                                    .padding(.leading, 22)
                            }
                        }
                    }
                    HStack(spacing: 12) {
                        if taskProgress.totalCount > 0 {
                            Text(headerMetric)
                                .font(LLMiniType.micro)
                                .foregroundStyle(LLMiniUI.textTertiary)
                        }
                        Spacer(minLength: 0)
                        performanceMetrics
                    }
                    if progress != nil {
                        AgentProgressBar(progress: progress)
                            .help("Tool budget used; this is not task completion")
                    }
                }
                .padding(.horizontal, LLMiniUI.Space.lg)
                .padding(.bottom, LLMiniUI.Space.lg)
                .padding(.top, LLMiniUI.Space.xs)
                .overlay(alignment: .top) { Rectangle().fill(LLMiniUI.line).frame(height: 1) }
            }
        }
        .background(LLMiniUI.raised)
        .clipShape(RoundedRectangle(cornerRadius: LLMiniUI.Radius.md, style: .continuous))
        .overlay {
            RoundedRectangle(cornerRadius: LLMiniUI.Radius.md, style: .continuous)
                .strokeBorder(LLMiniUI.line, lineWidth: 1)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .accessibilityElement(children: .contain)
        .accessibilityLabel(String(localized: "Activity, \(displayLabel)"))
        .conversationGeometrySurface("progress")
    }

    private var displayLabel: String { AgentActivityPresentationPolicy.displayLabel(activity.state) }

    /// The strip names the task; what happens now is the live row in the
    /// transcript. Council keeps its stage here because it has no tool rows.
    private var stripTitle: String {
        if isCouncil { return displayLabel }
        if let goal = goal?.trimmingCharacters(in: .whitespacesAndNewlines), !goal.isEmpty {
            return goal.replacingOccurrences(of: "\n", with: " ")
        }
        return String(localized: "Agent task")
    }

    private var activitySummary: some View {
        Button {
            isExpanded.toggle()
        } label: {
            HStack(spacing: LLMiniUI.Space.md) {
                Image(systemName: isCouncil ? "person.3.sequence" : "checklist")
                    .font(.system(size: 12, weight: .regular))
                    .foregroundStyle(LLMiniUI.agent)
                    .frame(width: ConversationLayoutMetrics.railWidth)
                Text(verbatim: stripTitle)
                    .font(LLMiniType.body)
                    .foregroundStyle(LLMiniUI.inkMuted)
                    .lineLimit(1)
                    .truncationMode(.tail)
                Spacer(minLength: 0)
            }
            .frame(maxWidth: .infinity, minHeight: 28, alignment: .leading)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .frame(maxWidth: .infinity, alignment: .leading)
        .accessibilityIdentifier("agent-task-progress-disclosure")
        .accessibilityLabel(isCouncil ? String(localized: "Council stages, \(displayLabel)") : String(localized: "Activity, \(displayLabel)"))
        .accessibilityValue(isExpanded ? String(localized: "Expanded") : String(localized: "Collapsed"))
        .help(isCouncil ? String(localized: "Show Council stages and activity") : String(localized: "Show activity details"))
    }

    private var performanceMetrics: some View {
        HStack(spacing: 8) {
            if tokensPerSecond > 0 {
                Text("\(tokensPerSecond, specifier: "%.1f") tok/s")
                    .font(LLMiniType.metric)
                    .foregroundStyle(LLMiniUI.textTertiary)
                    .monospacedDigit()
                    .fixedSize()
                    .help("Live generation rate")
            }

            if let step = activity.step, let maximum = activity.maximumSteps {
                Text("\(step) / \(maximum) tool calls")
                    .font(LLMiniType.metric)
                    .foregroundStyle(LLMiniUI.inkMuted)
                    .fixedSize()
                    .help("Tool calls used out of this run's budget")
            }
        }
    }

    private var runActions: some View {
        HStack(spacing: LLMiniUI.Space.xxs) {
            if let onPause {
                TranscriptIconButton(symbol: "pause.fill",
                    help: String(localized: "Pause this agent run after the active operation exits safely"),
                    action: onPause)
                    .accessibilityIdentifier("agent-run-pause")
            }

            if let onStop {
                TranscriptIconButton(symbol: "stop.fill", help: String(localized: "Stop this agent run"),
                    action: onStop)
                    .accessibilityIdentifier("agent-run-stop")
            }
            if let onHandoff {
                Menu {
                    Button("Pause for model handoff", action: onHandoff)
                        .disabled(handoffDisabled)
                } label: {
                    Image(systemName: "ellipsis")
                        .font(.system(size: 12, weight: .regular))
                        .foregroundStyle(LLMiniUI.inkMuted)
                }
                .menuStyle(.borderlessButton)
                .menuIndicator(.hidden)
                .frame(width: 26)
                .accessibilityLabel("More run actions")
            }
        }
    }

    private var headerMetric: String {
        "\(taskProgress.completedCount) of \(taskProgress.totalCount) steps complete"
    }

    private var taskRowPlaceholder: some View {
        HStack(spacing: 8) {
            Image(systemName: "circle")
                .font(.system(size: 9, weight: .medium))
                .foregroundStyle(LLMiniUI.agent)
                .frame(width: 14)
            Text(isCouncil ? String(localized: "Role activity will appear here.") : String(localized: "Waiting for the first task update."))
                .font(LLMiniType.caption)
                .foregroundStyle(LLMiniUI.textSecondary)
        }
    }

    private func taskRow(_ row: AgentTaskProgressPresentation.Row) -> some View {
        HStack(spacing: 8) {
            Image(systemName: taskIcon(for: row.status))
                .font(.system(size: 10, weight: .semibold))
                .foregroundStyle(taskColor(for: row.status))
                .frame(width: 14)
            Text(row.title)
                .strikethrough(row.status == .done)
                .font(LLMiniType.caption)
                .foregroundStyle(
                    row.status == .done
                        ? LLMiniUI.textTertiary
                        : LLMiniUI.textSecondary
                )
                .lineLimit(1)
        }
    }

    private func taskIcon(for status: AgentRuntime.TaskStatus) -> String {
        switch status {
        case .pending: "clock"
        case .running: "circle"
        case .done: "checkmark"
        case .blocked: "exclamationmark"
        }
    }

    private func taskColor(for status: AgentRuntime.TaskStatus) -> Color {
        switch status {
        case .pending: LLMiniUI.textTertiary
        case .running: LLMiniUI.agent
        case .done: LLMiniUI.success
        case .blocked: LLMiniUI.warning
        }
    }
}

/// Bottom of a running task's transcript: the live eye on the rail and what
/// the Agent is doing now. Total time belongs to the turn.
struct AgentLiveStatusRow: View {
    let activity: RunActivityPresentation?
    var promptPercentage: (@MainActor () -> Int?)? = nil
    var streamActivity: (@MainActor () -> GenerationTokenProgress.Snapshot?)? = nil
    static let markSize: CGFloat = 24

    var body: some View {
        HStack(spacing: ConversationLayoutMetrics.railSpacing) {
            // the mark is larger than the 16 pt rail ("why so
            // little?") and overhangs it evenly so the text stays aligned.
            // While the model reasons the eye looks up and lights.
            EyeMark(behaviour: RunMarkPolicy.behaviour(for: activity?.state ?? .text("Working…")), side: Self.markSize)
            .frame(width: Self.markSize, height: Self.markSize)
            .padding(.horizontal, (ConversationLayoutMetrics.railWidth - Self.markSize) / 2)
            PromptProcessingStatusText(state: activity?.state ?? .text("Working…"),
                promptPercentage: promptPercentage, streamActivity: streamActivity, hasSweep: true)
                .frame(height: 18)
                .frame(maxWidth: .infinity, alignment: .leading)
                .layoutPriority(1)
            Spacer(minLength: 0)
        }
        .frame(minHeight: 28)
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("agent-live-status")
    }
}

private struct QuestionPresentationAttachment: NSViewRepresentable {
    let onChange: (Bool) -> Void

    func makeNSView(context: Context) -> QuestionPresentationAttachmentView {
        let view = QuestionPresentationAttachmentView()
        view.onChange = onChange
        return view
    }

    func updateNSView(_ view: QuestionPresentationAttachmentView, context: Context) {
        view.onChange = onChange
    }

    static func dismantleNSView(_ view: QuestionPresentationAttachmentView, coordinator: ()) {
        view.detach()
    }
}

@MainActor
private final class QuestionPresentationAttachmentView: NSView {
    var onChange: ((Bool) -> Void)?
    private weak var observedWindow: NSWindow?
    private var windowIsClosed = false

    override func viewDidMoveToWindow() {
        super.viewDidMoveToWindow()
        if observedWindow !== window {
            NotificationCenter.default.removeObserver(self)
            observedWindow = window
            windowIsClosed = false
            if let window {
                NotificationCenter.default.addObserver(self, selector: #selector(windowWillClose),
                    name: NSWindow.willCloseNotification, object: window)
                NotificationCenter.default.addObserver(self, selector: #selector(windowDidBecomeKey),
                    name: NSWindow.didBecomeKeyNotification, object: window)
            }
        }
        onChange?(window != nil && !windowIsClosed)
    }

    override func hitTest(_ point: NSPoint) -> NSView? { nil }

    @objc private func windowWillClose(_ notification: Notification) {
        // A retained SwiftUI window can close without detaching its content.
        windowIsClosed = true
        onChange?(false)
    }

    @objc private func windowDidBecomeKey(_ notification: Notification) {
        windowIsClosed = false
        onChange?(true)
    }

    func detach() {
        NotificationCenter.default.removeObserver(self)
        observedWindow = nil
        onChange?(false)
        onChange = nil
    }

    deinit { NotificationCenter.default.removeObserver(self) }
}

/// Ordinary chat owns the same isolation boundary as the Agent clock: the
/// timer updates one AppKit label and never invalidates the SwiftUI transcript.
private struct ChatElapsedClock: NSViewRepresentable {
    let startedAt: Date
    let step: Int?

    func makeNSView(context: Context) -> ChatElapsedClockNSView {
        ChatElapsedClockNSView(startedAt: startedAt, step: step)
    }

    func updateNSView(_ view: ChatElapsedClockNSView, context: Context) {
        view.update(startedAt: startedAt, step: step)
    }

    static func dismantleNSView(
        _ view: ChatElapsedClockNSView,
        coordinator: Void
    ) {
        view.stopClock()
    }
}

@MainActor
private final class ChatElapsedClockNSView: WindowActivityNSView {
    private let label = NSTextField(labelWithString: "")
    private var startedAt: Date
    private var step: Int?
    private var timer: Timer?

    init(startedAt: Date, step: Int?) {
        self.startedAt = startedAt
        self.step = step
        super.init(frame: NSRect(x: 0, y: 0, width: 0, height: 18))
        label.frame = bounds
        label.autoresizingMask = [.width, .height]
        label.alignment = .left
        label.lineBreakMode = .byTruncatingTail
        label.maximumNumberOfLines = 1
        label.font = .monospacedDigitSystemFont(
            ofSize: NSFont.preferredFont(forTextStyle: .body).pointSize, weight: .regular)
        label.textColor = .secondaryLabelColor
        label.setAccessibilityIdentifier("run-total-elapsed")
        addSubview(label)
        refresh(at: .now)
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }

    override var intrinsicContentSize: NSSize {
        NSSize(width: NSView.noIntrinsicMetric, height: 18)
    }

    override func windowActivityDidChange() {
        if windowActivityVisible { startClockIfNeeded() }
        else { stopClock() }
    }

    func update(startedAt: Date, step: Int?) {
        self.startedAt = startedAt
        self.step = step
        refresh(at: .now)
    }

    func stopClock() {
        timer?.invalidate()
        timer = nil
    }

    @objc private func clockTicked() {
        refresh(at: .now)
    }

    private func startClockIfNeeded() {
        guard timer == nil else { return }
        let timer = Timer(
            timeInterval: 1,
            target: self,
            selector: #selector(clockTicked),
            userInfo: nil,
            repeats: true
        )
        RunLoop.main.add(timer, forMode: .common)
        self.timer = timer
        refresh(at: .now)
    }

    private func refresh(at now: Date) {
        var caption = ResponseDurationPresentationPolicy.activeRunCaption(
            startedAt: startedAt,
            now: now
        )
        if let step {
            caption += " · " + String(localized: "Step \(step)")
        }
        label.stringValue = caption
        setAccessibilityLabel(caption)
    }
}

/// A structurally inert 3 pt rail. Avoid a GeometryReader combined with an
/// animation TimelineView here: the pair continuously rebuilt layout edges for
/// the entire Agent transcript and eventually exhausted AttributeGraph during
/// long local-model passes.
private struct AgentProgressBar: View {
    let progress: Double?

    @ViewBuilder
    var body: some View {
        if let progress {
            ProgressView(value: min(max(progress, 0), 1))
                .progressViewStyle(.linear)
                .tint(LLMiniUI.accent)
                .controlSize(.mini)
                .frame(height: 3)
                .accessibilityLabel("Agent progress")
        } else {
            Capsule()
                .fill(LLMiniUI.track)
                .frame(height: 3)
                .accessibilityLabel("Agent working")
        }
    }
}

struct ConversationScrollRevision: Equatable {
    let itemCount: Int
    let lastItemID: ConversationTimelineItem.ID?
    let lastUserMessageIdentity: ObjectIdentifier?
    // Follow newly appended group members without changing the disclosure's ID.
    var groupedMessageCount: Int = 0
}

/// A changing document can clamp its offset before lazy rows remeasure.
struct ConversationTailGeometry: Equatable {
    let contentHeight: CGFloat
    let isNearBottom: Bool
    let needsRepair: Bool
    init(_ geometry: ScrollGeometry) {
        contentHeight = geometry.contentSize.height
        let end = max(contentHeight + geometry.contentInsets.bottom, geometry.visibleRect.height)
        let gap = end - geometry.visibleRect.maxY
        isNearBottom = gap <= ConversationScrollPolicy.nearBottomThreshold
        needsRepair = gap > ConversationScrollPolicy.nearBottomThreshold || gap < -1
    }
}

/// Scroll geometry is input to the policy, not visible conversation state.
/// Publish only a changed follow decision so layout callbacks do not invalidate
/// the entire lazy transcript while its content size is being resolved.
@MainActor @Observable
final class ConversationScrollState {
    @ObservationIgnored private var policy = ConversationScrollPolicy()
    private(set) var autoFollowEnabled = true
    @ObservationIgnored private var tailRepairScheduled = false
    var canRepairTail: Bool { autoFollowEnabled && !policy.userInteractionActive }
    func scheduleTailRepair(_ repair: @escaping @MainActor () -> Void) {
        guard !tailRepairScheduled else { return }
        tailRepairScheduled = true
        // Geometry callbacks may run during a layout/CA commit.
        DispatchQueue.main.async {
            self.tailRepairScheduled = false
            if self.canRepairTail { repair() }
        }
    }

    func updateGeometry(isNearBottom: Bool) {
        policy.updateGeometry(isNearBottom: isNearBottom)
        publishFollowDecision()
    }

    func phaseChanged(to phase: ScrollPhase) {
        policy.phaseChanged(to: phase)
        publishFollowDecision()
    }

    func handle(_ event: ConversationScrollPolicy.LifecycleEvent) {
        policy.handle(event)
        publishFollowDecision()
    }

    private func publishFollowDecision() {
        if autoFollowEnabled != policy.autoFollowEnabled {
            autoFollowEnabled = policy.autoFollowEnabled
        }
    }
}

/// A step chosen in the plan's popover. Each choice is new, so choosing the
/// same step again scrolls again.
struct PlanScrollRequest: Equatable {
    let id: String
    var nonce = UUID()
}

struct ConversationScrollPolicy: Equatable {
    enum LifecycleEvent {
        case newUserMessage
        case explicitBottomRequest
        case explicitMessageRequest
        case generationStarted
        case generationFinished
    }

    static let nearBottomThreshold: CGFloat = 64

    private(set) var isNearBottom = true
    private(set) var autoFollowEnabled = true
    private(set) var userInteractionActive = false

    static func isNearBottom(_ geometry: ScrollGeometry) -> Bool {
        let distance = geometry.contentSize.height
            + geometry.contentInsets.bottom
            - geometry.visibleRect.maxY
        return distance <= nearBottomThreshold
    }

    mutating func updateGeometry(isNearBottom: Bool) {
        self.isNearBottom = isNearBottom
        if userInteractionActive, !isNearBottom {
            autoFollowEnabled = false
        }
    }

    mutating func phaseChanged(to phase: ScrollPhase) {
        switch phase {
        case .interacting:
            userInteractionActive = true
            if !isNearBottom {
                autoFollowEnabled = false
            }
        case .decelerating:
            if userInteractionActive, !isNearBottom {
                autoFollowEnabled = false
            }
        case .idle:
            if userInteractionActive, !isNearBottom {
                autoFollowEnabled = false
            }
            userInteractionActive = false
        case .animating:
            userInteractionActive = false
        case .tracking:
            break
        }
    }

    mutating func handle(_ event: LifecycleEvent) {
        switch event {
        case .newUserMessage, .explicitBottomRequest:
            autoFollowEnabled = true
        case .explicitMessageRequest:
            autoFollowEnabled = false
        case .generationStarted, .generationFinished:
            break
        }
    }
}

private struct ConversationEmptyState: View {
    let modelName: String?
    let isModelLoaded: Bool
    let thread: ChatThread
    let isGenerating: Bool
    let computerAppName: String?
    private var isCouncil: Bool { thread.councilEnabled }

    /// One fact and exactly one next step, per the canvas empty states. The
    /// keyboard shortcut is the affordance here — the chat already exists, so
    /// there is no button to press.
    var body: some View {
        VStack(spacing: 12) {
            if isCouncil {
                Image(systemName: "person.3")
                    .font(.system(size: 28, weight: .light))
                    .foregroundStyle(LLMiniUI.textTertiary)
                    .padding(.bottom, 8)
            }
            Text(isCouncil ? String(localized: "One question. Three perspectives.") : String(localized: "What are we working on?"))
                .font(LLMiniType.welcome)
                .foregroundStyle(LLMiniUI.textPrimary)
                .multilineTextAlignment(.center)
            Text(computerAppName.map { "Describe what you want to do in \($0)." }
                 ?? (isCouncil
                     ? "Your local model considers the question as Expert, Critic and Chair."
                     : "Ask a question, or choose a project and describe a task."))
                .font(LLMiniType.body)
                .foregroundStyle(LLMiniUI.textSecondary)
                .multilineTextAlignment(.center)

            if isCouncil {
                CouncilRolePickers(thread: thread, isGenerating: isGenerating)
                    .padding(.top, 12)
                    .frame(maxWidth: 440)
            }
        }
        .padding(24)
        .frame(maxWidth: 520)
    }
}

private struct MessageEditSheet: View {
    let message: StoredMessage
    let onSave: (String) -> Bool

    @Environment(\.dismiss) private var dismiss
    @State private var draft: String
    @State private var couldNotRestart = false

    init(message: StoredMessage, onSave: @escaping (String) -> Bool) {
        self.message = message
        self.onSave = onSave
        _draft = State(initialValue: message.content)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            HStack(spacing: 10) {
                Image(systemName: "pencil.line")
                    .font(LLMiniType.section)
                    .foregroundStyle(LLMiniUI.accent)
                    .frame(width: 34, height: 34)
                    .background(RoundedRectangle(cornerRadius: LLMiniUI.Radius.md).fill(LLMiniUI.selectedFill))
                VStack(alignment: .leading, spacing: 2) {
                    Text("Edit message")
                        .font(LLMiniType.section)
                    Text("Following responses will be regenerated locally.")
                        .font(LLMiniType.caption)
                        .foregroundStyle(LLMiniUI.textSecondary)
                }
            }

            TextEditor(text: $draft)
                .font(LLMiniType.body)
                .scrollContentBackground(.hidden)
                .padding(10)
                .frame(minWidth: 500, minHeight: 190)
                .llminiSurface(cornerRadius: LLMiniUI.Radius.md)

            if couldNotRestart {
                Label(
                    "Could not restart generation. Check that a model is loaded.",
                    systemImage: "exclamationmark.triangle.fill"
                )
                .font(LLMiniType.caption)
                .foregroundStyle(LLMiniUI.critical)
            }

            HStack {
                Spacer()
                Button("Cancel", action: dismiss.callAsFunction)
                Button("Save & Regenerate") {
                    if onSave(draft) {
                        dismiss()
                    } else {
                        couldNotRestart = true
                    }
                }
                .buttonStyle(.borderedProminent)
                .disabled(draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            }
        }
        .padding(22)
        .llminiSheetSize(width: 560)
    }
}

#if DEBUG
/// Native tests mutate the actual State bindings without adding test controls
/// to the interface. No callback is installed by an ordinary application launch.
@MainActor enum ConversationTestControls {
    enum Change {
        case finishedTrace(ConversationTimelineItem.ID), liveTrace(ConversationTimelineItem.ID)
        case reasoning(ObjectIdentifier), rollback(Bool)
        /// The feed: a thought, by its first pass, and a finished step.
        case feedThought(ObjectIdentifier), feedStep(String)
    }
    static var enabled = false
    static var mutate: ((Change) -> Void)?
}
#endif

/// Keep the step number and title tied to the same item, even when earlier
/// pending or blocked items make the completed count differ from its position.
struct AgentPlanChecklistProgress {
    let tasks: [AgentRuntime.TaskItem]
    private var currentIndex: Int? { tasks.firstIndex { $0.status == .running } }
    var current: AgentRuntime.TaskItem? { currentIndex.map { tasks[$0] } }

    /// The header's "4 of 12": steps done of all steps, the same share the
    /// composer's progress line draws.
    var position: (done: Int, total: Int) {
        (tasks.filter { $0.status == .done }.count, tasks.count)
    }

    func positionText(format: String = String(localized: "%d of %d")) -> String {
        String.localizedStringWithFormat(format, position.done, position.total)
    }

    /// Which step is current, in words, for the tooltip and VoiceOver.
    func label(stepFormat: String = String(localized: "Step %d of %d"),
               doneFormat: String = String(localized: "%d of %d done")) -> String {
        if let currentIndex {
            return String.localizedStringWithFormat(stepFormat, currentIndex + 1, tasks.count)
        }
        return String.localizedStringWithFormat(doneFormat, tasks.filter { $0.status == .done }.count, tasks.count)
    }
}

/// Values-only plan shared by the live dock and the introduction example: a
/// header, and under it one plain line per step. There is no box around it.
///
/// It has three sizes. Collapsed, it is one line with the current step. Open,
/// it shows the steps around the current one; "Show all" shows every step and
/// "Show less" returns to the steps around the current one.
struct AgentPlanChecklist: View {
    let tasks: [AgentRuntime.TaskItem]
    @Binding var expanded: Bool
    var title = String(localized: "Plan")
    var stepFormat = String(localized: "Step %d of %d")
    var doneFormat = String(localized: "%d of %d done")
    var positionFormat = String(localized: "%d of %d")
    var showAllTitle = String(localized: "Show all")
    var showLessTitle = String(localized: "Show less")
    /// The state of the run that owns this plan; nil when nothing is running.
    var runMark: RunMark? = .working
    /// The run's own step counter. It is not shown; the header's tooltip and
    /// VoiceOver text say it after the plan position.
    var runStep: Int? = nil
    @State private var showsAll = false
    @Environment(\.colorSchemeContrast) private var contrast
    private var progress: AgentPlanChecklistProgress { AgentPlanChecklistProgress(tasks: tasks) }
    private var muted: Color { RunMarkPalette.mutedText(increasedContrast: contrast == .increased) }

    /// "Step 5 of 12" and, on a second line, "Execution steps: 81".
    static func description(position: String, runStep: Int?) -> String {
        guard let runStep else { return position }
        return position + "\n" + String(localized: "Execution steps") + ": " + runStep.formatted()
    }

    var body: some View {
        let marks = PlanListPolicy.marks(for: tasks, runMark: runMark)
        let window = PlanListPolicy.window(for: tasks)
        let hasMore = window.count < tasks.count
        let description = Self.description(
            position: progress.label(stepFormat: stepFormat, doneFormat: doneFormat), runStep: runStep)
        VStack(alignment: .leading, spacing: 9) {
            HStack(spacing: 10) {
                Button { expanded.toggle() } label: {
                    HStack(spacing: 10) {
                        Image(systemName: "chevron.right")
                            .font(.system(size: 9, weight: .semibold))
                            .rotationEffect(.degrees(expanded ? 90 : 0))
                            .foregroundStyle(muted)
                            .frame(width: RunMarkGlyphView.side)
                            .accessibilityHidden(true)
                        Text(verbatim: title).fontWeight(.medium)
                            .foregroundStyle(LLMiniUI.textSecondary)
                            .lineLimit(1).layoutPriority(2)
                        Text(verbatim: progress.positionText(format: positionFormat)).monospacedDigit()
                            .foregroundStyle(muted)
                            .lineLimit(1).layoutPriority(2)
                        if !expanded, let current = progress.current {
                            PlanStepMarkView(mark: PlanListPolicy.current(runMark))
                            Text(verbatim: MCPToolLabels.shared.displayText(current.title))
                                .foregroundStyle(LLMiniUI.textPrimary)
                                .lineLimit(1).truncationMode(.tail)
                        }
                        Spacer(minLength: 0)
                    }
                    .frame(minHeight: 24)
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .help(description)
                .accessibilityIdentifier("agent-plan-toggle")
                .accessibilityLabel(title + ", " + description)
                .accessibilityValue(expanded ? String(localized: "Expanded") : String(localized: "Collapsed"))
                .conversationGeometrySurface("agent-plan-toggle")
                if expanded, hasMore {
                    Button { showsAll.toggle() } label: {
                        Text(verbatim: showsAll ? showLessTitle : showAllTitle)
                            .foregroundStyle(muted)
                            .lineLimit(1)
                            .frame(minHeight: 24)
                            .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .fixedSize()
                    .accessibilityIdentifier("agent-plan-show-all")
                    .conversationGeometrySurface("agent-plan-show-all")
                }
            }
            .font(LLMiniType.body)
            if expanded {
                Group {
                    if !hasMore || !showsAll {
                        rows(marks, in: window)
                    } else if tasks.count > PlanListPolicy.unboundedRowLimit {
                        ScrollViewReader { proxy in
                            ScrollView { rows(marks, in: tasks.indices) }
                                .frame(height: PlanListPolicy.boundedHeight)
                                .onAppear {
                                    if let current = progress.current { proxy.scrollTo(current.id, anchor: .center) }
                                }
                        }
                    } else {
                        rows(marks, in: tasks.indices)
                    }
                }
                .conversationGeometrySurface("agent-plan-items")
            }
        }
        .padding(.horizontal, LLMiniUI.Space.xs)
        .frame(maxWidth: .infinity, alignment: .leading)
        .conversationGeometrySurface("agent-plan-dock")
    }

    private func rows(_ marks: [PlanStepMark], in range: Range<Int>) -> some View {
        VStack(alignment: .leading, spacing: 9) {
            ForEach(Array(range), id: \.self) { index in
                let item = tasks[index], mark = marks[index]
                HStack(alignment: .top, spacing: 10) {
                    PlanStepMarkView(mark: mark).frame(height: 18)
                    Text(verbatim: MCPToolLabels.shared.displayText(item.title))
                        .foregroundStyle(isCurrent(mark) ? LLMiniUI.textPrimary : LLMiniUI.textSecondary)
                        .fixedSize(horizontal: false, vertical: true)
                    Spacer(minLength: 0)
                }
                .font(LLMiniType.body)
                .accessibilityElement(children: .combine)
                .accessibilityValue(statusWord(mark))
                .conversationGeometrySurface("agent-plan-task-" + item.title)
                .id(item.id)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private func isCurrent(_ mark: PlanStepMark) -> Bool {
        if case .current = mark { return true }
        return false
    }

    private func statusWord(_ mark: PlanStepMark) -> String {
        switch mark {
        case .done: String(localized: "Done")
        case .current: runMark?.accessibilityLabel ?? String(localized: "Paused")
        case .pending: ""
        }
    }
}

struct AgentProgressLineSample {
    let runID: UUID
    let activity: RunActivityPresentation
    let pass: ContextPassInspection?
    let passElapsed: TimeInterval
    let stream: GenerationTokenProgress.Snapshot?
    let percentage: Int?
    let history: [AgentRuntime.ToolResult]
}

/// The run line's clock: how long the current phase has taken. This leaf
/// polls existing receipts once a second; it adds no per-token Observation
/// reader, TimelineView, GeometryReader, or changing transcript layout
/// dependency. Step number, token counts, speed, plan position and the last
/// build and test verdicts are its tooltip and its VoiceOver text.
struct AgentProgressLine: NSViewRepresentable {
    let source: @MainActor () -> AgentProgressLineSample?
    func makeNSView(context: Context) -> AgentProgressLineNSView { AgentProgressLineNSView(source: source) }
    func updateNSView(_ view: AgentProgressLineNSView, context: Context) { view.source = source }
    func sizeThatFits(_ proposal: ProposedViewSize, nsView: AgentProgressLineNSView, context: Context) -> CGSize? {
        CGSize(width: AgentProgressLineNSView.clockWidth, height: 16)
    }
    static func dismantleNSView(_ view: AgentProgressLineNSView, coordinator: ()) { view.stopClock() }
}

@MainActor
final class AgentProgressLineNSView: WindowActivityNSView {
    /// Room for "999:59" in the caption face, so the clock never moves the text beside it.
    static let clockWidth: CGFloat = 44
    var source: @MainActor () -> AgentProgressLineSample?
    private let label = NSTextField(labelWithString: "")
    private var timer: Timer?
    private var lastPoll: Date?
    private var runID: UUID?
    private var passID: UUID?
    private var phase: AgentProgressLinePolicy.Phase?
    private var phaseStartedAt = Date.now
    private var historyCount = 0
    private var lastResultID: UUID?
    private var checks = AgentProgressLinePolicy.Checks()

    init(source: @escaping @MainActor () -> AgentProgressLineSample?) {
        self.source = source
        super.init(frame: .init(x: 0, y: 0, width: Self.clockWidth, height: 16))
        label.frame = bounds; label.autoresizingMask = [.width, .height]
        label.font = .monospacedDigitSystemFont(ofSize: NSFont.preferredFont(forTextStyle: .caption1).pointSize, weight: .regular)
        label.textColor = LLMiniUI.Native.inkQuiet
        label.alignment = .right
        label.lineBreakMode = .byTruncatingTail; label.maximumNumberOfLines = 1
        label.setAccessibilityIdentifier("agent-progress-line")
        addSubview(label)
    }
    @available(*, unavailable) required init?(coder: NSCoder) { fatalError("init(coder:) has not been implemented") }
    override var intrinsicContentSize: NSSize { .init(width: Self.clockWidth, height: 16) }
    override func windowActivityDidChange() {
        guard windowActivityVisible else { stopClock(); return }
        guard timer == nil else { return }
        let timer = Timer(timeInterval: 1, target: self, selector: #selector(ticked), userInfo: nil, repeats: true)
        RunLoop.main.add(timer, forMode: .common); self.timer = timer
        refresh(at: .now)
    }
    func stopClock() { timer?.invalidate(); timer = nil }
    @objc private func ticked() { refresh(at: .now) }

    func refresh(at now: Date) {
        guard lastPoll.map({ now.timeIntervalSince($0) >= 1 }) ?? true else { return }
        lastPoll = now
        guard let sample = source() else {
            label.stringValue = ""; label.toolTip = nil; label.setAccessibilityLabel("")
            return
        }
        if runID != sample.runID {
            runID = sample.runID; passID = nil; phase = nil
            checks = .init(); historyCount = 0; lastResultID = nil
        }
        if sample.history.count != historyCount || sample.history.last?.callID != lastResultID {
            let start = sample.history.count >= historyCount && sample.history.last?.callID != lastResultID
                ? historyCount : 0
            for result in sample.history.dropFirst(start) where ["terminal", "run_command", "run_project_command"].contains(result.toolName) {
                checks.consume(result.content)
            }
            historyCount = sample.history.count; lastResultID = sample.history.last?.callID
        }
        let next = AgentProgressLinePolicy.phase(activity: sample.activity.state, stream: sample.stream)
        if passID != sample.pass?.id || phase != next {
            var initial: TimeInterval = 0
            switch next {
            case .context: initial = sample.passElapsed
            case .thinking: initial = max(0, sample.passElapsed - (sample.pass?.firstTokenSeconds ?? sample.passElapsed))
            case .writing: initial = sample.pass?.answerSeconds ?? 0
            case .tool: initial = max(0, now.timeIntervalSince(sample.activity.lastToolActivityAt))
            case .waiting: break
            }
            phaseStartedAt = now.addingTimeInterval(-initial); passID = sample.pass?.id; phase = next
        }
        let pass = sample.pass
        let speed: Double? = pass.flatMap { pass in
            guard let tokens = pass.generationTokens, tokens > 0, let seconds = pass.decodeSeconds, seconds > 0 else { return nil }
            return Double(tokens) / seconds
        }
        let input = AgentProgressLinePolicy.Input(step: pass?.number, phase: next,
            elapsed: max(0, now.timeIntervalSince(phaseStartedAt)), reasoningTokens: pass?.reasoningTokens,
            reasoningBudget: pass?.reasoningBudget, answerTokens: pass?.answerTokens, tokensPerSecond: speed,
            promptPercentage: sample.percentage, tasks: sample.activity.tasks, checks: checks)
        label.stringValue = AgentProgressLinePolicy.clock(input.elapsed)
        let full = AgentProgressLinePolicy.tooltip(input)
        label.toolTip = full; label.setAccessibilityLabel(full); setAccessibilityLabel(full)
    }
}
