import SwiftUI

/// All Council entry points edit the same per-thread persona IDs and invalidate
/// only that thread's future model session after the setting is durably saved.
@MainActor
enum CouncilRoleSelection {
    private static func keyPath(_ role: CouncilFlowState.Role) -> ReferenceWritableKeyPath<ChatThread, String> {
        switch role {
        case .expert: \.councilExpertPresetID
        case .critic: \.councilCriticPresetID
        case .chair: \.councilChairPresetID
        }
    }
    static func selectedID(_ role: CouncilFlowState.Role, thread: ChatThread, library: AppPersonaLibrary) -> String {
        let selected = thread[keyPath: keyPath(role)]
        if library.preset(id: selected) != nil { return selected }
        switch role {
        case .expert: return PersonaPresetLibrary.defaultExpertID
        case .critic: return PersonaPresetLibrary.defaultCriticID
        case .chair: return PersonaPresetLibrary.defaultChairID
        }
    }
    static func save(_ identifier: String, role: CouncilFlowState.Role, thread: ChatThread,
                     store: ChatStore, runtime: RuntimeCoordinator) throws {
        let path = keyPath(role)
        guard thread[keyPath: path] != identifier else { return }
        try store.updateChatSettings(thread, operation: "save Council role preset") {
            $0[keyPath: path] = identifier
            $0.contextTokens = 0
        }
        runtime.invalidateSession(for: thread.runtimeDescriptor)
    }
}

/// The empty state, composer popover and Chat settings share the same one-line
/// pickers, including custom personas from the existing persona library.
struct CouncilRolePickers: View {
    let thread: ChatThread
    let isGenerating: Bool
    @Environment(AppPersonaLibrary.self) private var library
    @Environment(ChatStore.self) private var store
    @Environment(RuntimeCoordinator.self) private var runtime
    @State private var errorMessage: String?

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            ForEach(CouncilFlowState.Role.allCases, id: \.self) { role in
                HStack(spacing: 16) {
                    Text(role.title).font(LLMiniType.captionStrong)
                        .lineLimit(1).fixedSize(horizontal: true, vertical: false)
                        .frame(minWidth: 64, alignment: .leading)
                    Picker(role.title, selection: selection(role)) {
                        Section("Built-in") {
                            ForEach(PersonaPresetLibrary.builtIns) { preset in
                                Label(preset.name, systemImage: preset.symbolName).tag(preset.id)
                            }
                        }
                        if !library.customPresets.isEmpty {
                            Section("Custom") {
                                ForEach(library.customPresets) { preset in
                                    Label(preset.name, systemImage: preset.symbolName).tag(preset.id)
                                }
                            }
                        }
                    }
                    .labelsHidden().pickerStyle(.menu).lineLimit(1)
                    .frame(maxWidth: .infinity).disabled(isGenerating)
                    .accessibilityLabel(role.title)
                    .accessibilityIdentifier("council.role." + role.rawValue)
                }
                .conversationGeometrySurface("council-role-" + role.rawValue)
            }
            if let errorMessage {
                Text(errorMessage).font(LLMiniType.caption).foregroundStyle(LLMiniUI.critical)
            }
        }
    }
    private func selection(_ role: CouncilFlowState.Role) -> Binding<String> {
        Binding(get: { CouncilRoleSelection.selectedID(role, thread: thread, library: library) }, set: { identifier in
            guard !isGenerating else { return }
            do {
                try CouncilRoleSelection.save(identifier, role: role, thread: thread, store: store, runtime: runtime)
                errorMessage = nil
            } catch {
                errorMessage = String(localized: "The chat settings could not be saved: \(error.localizedDescription)")
            }
        })
    }
}

struct CouncilRolesControl: View {
    let thread: ChatThread
    let isGenerating: Bool
    @State private var expanded = false
    var body: some View {
        Button { expanded.toggle() } label: {
            ComposerTextControlLabel(title: String(localized: "Roles"))
        }
        .buttonStyle(.plain).disabled(isGenerating)
        .accessibilityIdentifier("council.roles")
        .conversationGeometrySurface("council-roles")
        .popover(isPresented: $expanded, arrowEdge: .top) { pickerContent }
    }
    var pickerContent: some View {
        CouncilRolePickers(thread: thread, isGenerating: isGenerating)
            .padding(16).frame(width: 400).background(LLMiniUI.raised)
    }
}

/// Reads the owning record at the leaf, so stage streaming does not rebuild
/// unrelated finished turns. The Chair's answer uses the normal message row.
struct CouncilStagesView: View {
    let record: AgentRunRecord
    @State private var showsStages = false
    var body: some View {
        if let flow = record.runtimeState?.councilFlowStorage {
            VStack(alignment: .leading, spacing: 8) {
                CouncilStageRows(stages: flow.stages, updatedAt: record.runtimeState?.updatedAt, runStatus: record.status)
                Button("View stages") { showsStages = true }.buttonStyle(.plain).font(LLMiniType.caption)
                    .conversationGeometrySurface("council-view-stages")
            }
            .padding(.vertical, 8)
            .accessibilityIdentifier("council-stages")
            .sheet(isPresented: $showsStages) {
                VStack(spacing: 0) {
                    HStack(spacing: 10) {
                        Image(systemName: "person.3.sequence").frame(width: 24, height: 24)
                        Text("Council").font(.headline)
                        Spacer()
                        Button("Done") { showsStages = false }.keyboardShortcut(.defaultAction)
                            .conversationGeometrySurface("council-stages-done")
                    }.padding(20)
                    Divider()
                    ScrollView {
                        VStack(alignment: .leading, spacing: 24) {
                            ForEach(flow.stages) { stage in
                                VStack(alignment: .leading, spacing: 10) {
                                    Text(stage.id.title + " · " + stage.model).font(.headline)
                                    if !stage.reasoning.isEmpty {
                                        DisclosureGroup("Reasoning") { MarkdownText(text: stage.reasoning) }
                                    }
                                    MarkdownText(text: stage.answer)
                                    if let error = stage.error { Text(error).foregroundStyle(LLMiniUI.critical) }
                                }
                            }
                        }.padding(24).frame(maxWidth: .infinity, alignment: .leading)
                    }
                }.background(LLMiniUI.canvas).llminiSheetSize(minWidth: 600, idealWidth: 720, minHeight: 420, idealHeight: 620)
                    .closesForQuitRequest { showsStages = false }
            }
        }
    }

}

/// Stage rows own interruption/error presentation. Only a successful Chair
/// becomes an ordinary assistant row; old pause/error placeholders stay in
/// durable history without duplicating those same facts on screen.
enum CouncilTranscriptPresentation {
    @MainActor static func shows(_ message: StoredMessage, records: [AgentRunRecord], messages: [StoredMessage]? = nil) -> Bool {
        guard !message.isUser, !message.isTool,
              let identifier = message.toolRunIdentifier,
              let record = records.first(where: { $0.id.uuidString.lowercased() == identifier }),
              let flow = record.runtimeState?.councilFlowStorage else { return true }
        guard let chair = flow.chairAnswer, message.content == chair else { return false }
        let candidates = messages ?? message.thread?.sortedMessages ?? [message]
        return candidates.last(where: { !$0.isUser && !$0.isTool && $0.toolRunIdentifier == identifier && $0.content == chair }) === message
    }
}


struct CouncilStageRows: View {
    let stages: [CouncilFlowState.Stage]
    let updatedAt: Date?
    var runStatus: AgentRunStatus = .running
    static func usesLiveElapsedTime(_ stage: CouncilFlowState.Stage, runStatus: AgentRunStatus) -> Bool {
        stage.status == .running && runStatus == .running
    }
    var roleTitle: (CouncilFlowState.Role) -> String = { $0.title }
    var statusTitle: ((CouncilFlowState.Stage) -> String)? = nil
    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
                ForEach(stages) { stage in
                    VStack(alignment: .leading, spacing: 4) {
                        HStack(spacing: 8) {
                            Image(systemName: symbol(stage.status)).frame(width: 14)
                            Text(roleTitle(stage.id)).font(LLMiniType.captionStrong)
                            Text(statusTitle?(stage) ?? status(stage)).font(LLMiniType.caption).foregroundStyle(LLMiniUI.textSecondary)
                            Spacer(minLength: 0)
                            if stage.activeSeconds > 0 {
                                if Self.usesLiveElapsedTime(stage, runStatus: runStatus) {
                                TimelineView(.periodic(from: .now, by: 1)) { tick in
                                    let seconds = stage.activeSeconds + (stage.status == .running ? max(0, tick.date.timeIntervalSince(updatedAt ?? tick.date)) : 0)
                                    Text(Duration.seconds(seconds).formatted(.time(pattern: .minuteSecond)))
                                        .font(LLMiniType.caption).monospacedDigit().foregroundStyle(LLMiniUI.textTertiary)
                                }
                                } else {
                                    Text(Duration.seconds(stage.activeSeconds).formatted(.time(pattern: .minuteSecond)))
                                        .font(LLMiniType.caption).monospacedDigit().foregroundStyle(LLMiniUI.textTertiary)
                                }
                            }
                        }
                        if !stage.reasoning.isEmpty {
                            DisclosureGroup("Reasoning") { ReasoningMarkdownDetail(text: stage.reasoning) }
                                .font(LLMiniType.caption).foregroundStyle(LLMiniUI.textSecondary)
                        }
                        if let error = stage.error {
                            Text(error).font(LLMiniType.caption).foregroundStyle(LLMiniUI.critical).textSelection(.enabled)
                        }
                    }
                }
        }
    }
    private func symbol(_ status: CouncilFlowState.Status) -> String {
        switch status {
        case .waiting: "circle"
        case .running: "circle.dotted"
        case .completed: "checkmark.circle"
        case .interrupted: "pause.circle"
        case .failed: "exclamationmark.circle"
        }
    }
    private func status(_ stage: CouncilFlowState.Stage) -> String {
        switch stage.status {
        case .waiting: String(localized: "Waiting")
        case .running: stage.phase.title
        case .completed: String(localized: "Completed")
        case .interrupted: String(localized: "Paused")
        case .failed: String(localized: "Failed")
        }
    }
}
