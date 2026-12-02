import SwiftUI
import SwiftData
import MLXLMCommon

struct ChatSettingsView: View {
    @Environment(RuntimeCoordinator.self) private var runtime
    @Environment(ChatStore.self) private var chatStore
    @Environment(ModelLibrary.self) private var modelLibrary
    @Environment(\.chatModelRouting) private var modelRouting
    @Environment(\.dismiss) private var dismiss
    @Bindable var thread: ChatThread
    let isGenerating: Bool
    let onOpenAppSettings: (() -> Void)?
    @State private var modeError: String?
    @State private var showsAdvancedParameters = false
    @State private var customSamplingStyle = false
    var initiallyShowsAdvancedParameters = false

    private var engine: LLMEngine { runtime.engine }
    private var selectedLoadedModel: DiscoveredModel? {
        ChatModelReadiness.loadedModel(for: thread, runtime: runtime,
            library: modelLibrary, routing: modelRouting)
    }
    private var profileModel: DiscoveredModel? {
        if let selectedLoadedModel { return selectedLoadedModel }
        if let modelRouting { return try? modelRouting.model(for: thread, library: modelLibrary) }
        return modelLibrary.selectedModel
    }

    private var usesAgentControls: Bool {
        thread.agentMode || runtime.computerApps.access(for: thread.runtimeDescriptor) != nil
            || runtime.computerUse.target(for: thread.runtimeDescriptor) != nil
    }

    /// The working cap or output reserve can make the entire slider inert.
    private var showsCompactionTrigger: Bool {
        guard !usesAgentControls, thread.automaticCompactionEnabled,
              selectedLoadedModel != nil,
              let window = engine.effectiveContextTokens,
              let low = ContextCompactionPolicy.triggerTokenLimit(contextLimit: window,
                  triggerRatio: 0.50, reservedOutputTokens: GenerationPolicy.boundedMaxTokens(thread.maxTokens)),
              let high = ContextCompactionPolicy.triggerTokenLimit(contextLimit: window,
                  triggerRatio: 0.98, reservedOutputTokens: GenerationPolicy.boundedMaxTokens(thread.maxTokens))
        else { return false }
        return low != high
    }

    var body: some View {
        VStack(spacing: 0) {
            LLMiniSheetHeader(title: String(localized: "Chat settings"), scope: thread.displayTitle)

            ScrollView {
                VStack(spacing: 0) {
                    settingsCard(String(localized: "System prompt")) {
                        Text("Defines how the assistant should behave in this session.")
                            .font(LLMiniType.micro)
                            .foregroundStyle(LLMiniUI.textSecondary)
                        TextEditor(text: settingBinding(
                            \.systemPrompt,
                            operation: "save chat system prompt",
                            normalize: {
                                ChatContentPolicy.boundedFragment(
                                    $0,
                                    maximumBytes: ChatContentPolicy.maxSystemPromptBytes,
                                    marker: ""
                                ).value
                            }
                        ))
                            .accessibilityLabel("System prompt")
                            .font(LLMiniType.body)
                            .scrollContentBackground(.hidden)
                            .padding(8)
                            .frame(height: 76)
                            .llminiSurface(cornerRadius: LLMiniUI.Radius.md)
                    }

                    settingsCard(String(localized: "Parameters")) {
                        LLMiniSheetRow(title: String(localized: "Style")) {
                            LLMiniSegmentedControl(selection: chatSamplingStyle,
                                items: SamplingStylePreset.allCases.map {
                                    .init(value: $0, title: $0.title)
                                })
                                .frame(width: 430)
                        }
                        if ModelProfileDefaults.isUntouched(thread), let profileModel {
                            Text(profileModel.automaticSampling(agent: thread.agentMode, thinking: thread.thinkingEnabled).summary)
                                .font(LLMiniType.micro).foregroundStyle(LLMiniUI.textSecondary)
                                .lineLimit(1).minimumScaleFactor(0.75)
                                .help(profileModel.automaticSampling(agent: thread.agentMode, thinking: thread.thinkingEnabled).summary)
                                .textSelection(.enabled)
                        }
                        Text(String(localized: "Used: \(samplingPresentation.usedValues)"))
                            .font(LLMiniType.micro).foregroundStyle(LLMiniUI.textSecondary)
                            .textSelection(.enabled)
                        DisclosureGroup(
                            "Advanced",
                            isExpanded: $showsAdvancedParameters
                        ) {
                            VStack(alignment: .leading, spacing: 8) {
                                parameterSlider(String(localized: "Temperature"),
                                    subtitle: String(localized: "Higher values produce more creative outputs."),
                                    value: settingBinding(\.temperature, operation: "save chat temperature"),
                                    range: 0...2
                                )
                                samplingDetail(\ChatThread.temperature)
                                rowDivider
                                parameterSlider(String(localized: "Top-P"),
                                    subtitle: String(localized: "Nucleus sampling probability mass."),
                                    value: settingBinding(\.topP, operation: "save chat top-p"),
                                    range: 0.05...1
                                )
                                samplingDetail(\ChatThread.topP)
                                rowDivider
                                compactNumberRow(String(localized: "Top-K"),
                                    subtitle: String(localized: "Limit sampling to the most likely tokens; 0 uses the runtime default."),
                                    value: settingBinding(\.topK, operation: "save chat top-k")
                                )
                                samplingDetail(\ChatThread.topK)
                                rowDivider
                                parameterSlider(String(localized: "Min-P"),
                                    subtitle: String(localized: "Ignore tokens much less likely than the best candidate."),
                                    value: settingBinding(\.minP, operation: "save chat min-p"),
                                    range: 0...1)
                                samplingDetail(\ChatThread.minP)
                                rowDivider
                                parameterSlider(String(localized: "Repetition"), subtitle: "",
                                    value: settingBinding(\.repetitionPenalty,
                                        operation: "save chat repetition penalty"),
                                    range: Double(Float(GenerationPolicy.minimumRepetitionPenalty))...2
                                )
                                samplingDetail(\ChatThread.repetitionPenalty)
                                compactNumberRow(String(localized: "Repetition window"), subtitle: "",
                                    value: settingBinding(\.repetitionContextSize, operation: "save chat repetition window",
                                        normalize: GenerationPolicy.boundedPenaltyContext))
                                samplingDetail(\ChatThread.repetitionContextSize)
                                rowDivider
                                parameterSlider(String(localized: "Presence"), subtitle: "",
                                    value: settingBinding(\.presencePenalty, operation: "save chat presence penalty"),
                                    range: -2...2)
                                samplingDetail(\ChatThread.presencePenalty)
                                compactNumberRow(String(localized: "Presence window"), subtitle: "",
                                    value: settingBinding(\.presenceContextSize, operation: "save chat presence window",
                                        normalize: GenerationPolicy.boundedPenaltyContext))
                                samplingDetail(\ChatThread.presenceContextSize)
                                rowDivider
                                parameterSlider(String(localized: "Frequency"), subtitle: "",
                                    value: settingBinding(\.frequencyPenalty, operation: "save chat frequency penalty"),
                                    range: -2...2)
                                samplingDetail(\ChatThread.frequencyPenalty)
                                compactNumberRow(String(localized: "Frequency window"), subtitle: "",
                                    value: settingBinding(\.frequencyContextSize, operation: "save chat frequency window",
                                        normalize: GenerationPolicy.boundedPenaltyContext))
                                samplingDetail(\ChatThread.frequencyContextSize)
                                rowDivider
                                LLMiniSheetRow(title: String(localized: "Seed"),
                                    subtitle: String(localized: "Used: \(samplingPresentation.detail(for: \ChatThread.seed).value)")) {
                                    TextField("-1", value: settingBinding(\.seed, operation: "save chat seed", normalize: { max(-1, $0) }), format: .number)
                                        .accessibilityLabel(String(localized: "Seed"))
                                        .multilineTextAlignment(.trailing).frame(width: 180)
                                }
                                samplingDetail(\ChatThread.seed)
                                if !usesAgentControls {
                                    rowDivider
                                    compactNumberRow(String(localized: "Max tokens"),
                                        subtitle: samplingPresentation.outputLimitExplanation,
                                        value: settingBinding(\.maxTokens, operation: "save chat output limit")
                                    )
                                    samplingDetail(\ChatThread.maxTokens)
                                }
                                rowDivider
                                Picker("History limit", selection: settingBinding(
                                    \.historyLimit, operation: "save chat history limit"
                                )) {
                                    Text("Default").tag(0)
                                    Text("10").tag(10)
                                    Text("20").tag(20)
                                    Text("50").tag(50)
                                }
                                .font(LLMiniType.caption)
                            }
                            .padding(.top, 7)
                        }
                        .font(LLMiniType.captionStrong)
                    }

                    settingsCard(String(localized: "Long sessions")) {
                        if usesAgentControls {
                            Text("Compacts at about 64K tokens")
                                .font(LLMiniType.caption)
                                .foregroundStyle(LLMiniUI.textSecondary)
                        } else {
                            Toggle(isOn: settingBinding(
                                \.automaticCompactionEnabled,
                                operation: "save automatic compaction setting"
                            )) {
                                settingLabel(String(localized: "Automatic compaction"),
                                    subtitle: String(localized: "Automatic compaction targets 64K tokens or the selected threshold, whichever is lower, while preserving the visible conversation."),
                                    systemImage: "rectangle.compress.vertical"
                                )
                            }
                            .toggleStyle(LLMiniToggleStyle())

                            if showsCompactionTrigger {
                                rowDivider
                                parameterSlider(String(localized: "Trigger"),
                                    subtitle: compactionThresholdDescription,
                                    value: settingBinding(
                                        \.automaticCompactionTriggerRatio,
                                        operation: "save automatic compaction threshold"
                                    ),
                                    range: 0.50...0.98,
                                    step: 0.01, editable: false
                                )
                            } else if thread.automaticCompactionEnabled, selectedLoadedModel != nil {
                                Text(compactionThresholdDescription)
                                    .font(LLMiniType.caption)
                                    .foregroundStyle(LLMiniUI.textSecondary)
                            }
                        }

                        Text("Completed compactions: \(thread.compactionCount)")
                            .font(LLMiniType.monoSmall.monospacedDigit())
                            .foregroundStyle(LLMiniUI.textSecondary)
                    }

                    if let capabilities = selectedLoadedModel?.capabilities {
                        settingsCard(String(localized: "Detected Capabilities")) {
                            Text(capabilitySummary(capabilities))
                                .font(LLMiniType.micro)
                                .foregroundStyle(LLMiniUI.textSecondary)
                        }
                    }

                    settingsCard(String(localized: "Reasoning")) {
                        ReasoningMenuContent(thread: thread, isGenerating: isGenerating, allowsUnloadedControls: thread.comparisonEnabledStorage == true)
                    }

                    if thread.councilEnabled, !usesAgentControls {
                        settingsCard(String(localized: "Council")) {
                            CouncilRolePickers(thread: thread, isGenerating: isGenerating)
                        }
                    }

                    settingsCard(String(localized: "Quick Actions")) {
                        HStack(spacing: 8) {
                            settingsAction(String(localized: "Clear Context"), systemImage: "trash") {
                                saveSettings(operation: "clear chat context") { _ in }
                            }
                            settingsAction(String(localized: "Reset Settings"), systemImage: "arrow.counterclockwise") {
                                resetGenerationSettings()
                            }
                            if let onOpenAppSettings {
                                settingsAction(String(localized: "App Settings"), systemImage: "gearshape") {
                                    onOpenAppSettings()
                                }
                            }
                        }
                    }
                }
                .padding(10)
            }
            .disabled(isGenerating)

            if isGenerating {
                Label(
                    "Stop the current response before changing chat settings.",
                    systemImage: "pause.circle"
                )
                .font(LLMiniType.caption)
                .foregroundStyle(LLMiniUI.warning)
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(.horizontal, 18)
                .padding(.vertical, 10)
            }

            LLMiniSheetFooter(
                note: String(localized: "Applies to this chat only · changes save automatically")
            ) {
                LLMiniPrimaryButton(title: String(localized: "Done")) { dismiss() }
                    .keyboardShortcut(.defaultAction)
            }
        }
        .frame(width: LLMiniSheet.width, height: 720)
        .tint(LLMiniUI.accent)
        .background(LLMiniUI.surfaceBase)
        .onAppear {
            normalizeSamplingControls()
            if initiallyShowsAdvancedParameters { showsAdvancedParameters = true }
        }
        .onChange(of: profileModel) { normalizeSamplingControls() }
        .onChange(of: isGenerating) { if !isGenerating { normalizeSamplingControls() } }
        .onChange(of: runtime.runtimeOperationActive) { normalizeSamplingControls() }
        .onChange(of: runtime.engine.phase) { normalizeSamplingControls() }
        .onChange(of: ConversationSamplingSettings.hasUnfinishedRun(thread)) { normalizeSamplingControls() }
        .alert("Chat Settings", isPresented: Binding(
            get: { modeError != nil },
            set: { if !$0 { modeError = nil } }
        )) {
            Button("OK", role: .cancel) { modeError = nil }
        } message: {
            Text(modeError ?? "")
        }
    }

    private func settingsCard<Content: View>(
        _ title: String,
        @ViewBuilder content: () -> Content
    ) -> some View {
        LLMiniSheetSection(title: title) {
            content()
        }
    }

    private func settingLabel(
        _ title: String,
        subtitle: String,
        systemImage: String
    ) -> some View {
        HStack(spacing: 9) {
            Image(systemName: systemImage)
                .frame(width: 18)
                .foregroundStyle(LLMiniUI.textSecondary)
            VStack(alignment: .leading, spacing: 1) {
                Text(title).font(LLMiniType.captionStrong)
                Text(subtitle).font(LLMiniType.micro).foregroundStyle(LLMiniUI.textSecondary)
            }
        }
    }

    private func parameterSlider(
        _ title: String,
        subtitle: String,
        value: Binding<Double>,
        range: ClosedRange<Double>,
        step: Double? = 0.01,
        editable: Bool = true
    ) -> some View {
        LLMiniSliderRow(title: title, value: value, range: range, step: step, editable: editable, help: subtitle)
    }

    private func compactNumberRow(
        _ title: String,
        subtitle: String,
        value: Binding<Int>
    ) -> some View {
        LLMiniSheetRow(title: title, subtitle: subtitle) {
            TextField("0", value: value, format: .number)
                .accessibilityLabel(title)
                .textFieldStyle(.plain)
                .font(LLMiniType.metric)
                .multilineTextAlignment(.trailing)
                .padding(.horizontal, 6)
                .padding(.vertical, 3)
                .frame(width: 78)
                .background(
                    RoundedRectangle(cornerRadius: 5, style: .continuous)
                        .fill(LLMiniUI.subtleFill)
                        .overlay(
                            RoundedRectangle(cornerRadius: 5, style: .continuous)
                                .strokeBorder(LLMiniUI.hairline)
                        )
                )
        }
    }

    private var rowDivider: some View {
        Divider().opacity(0.45)
    }

    private var samplingPresentation: ConversationSamplingPresentation {
        ConversationSamplingPresentation(thread: thread, model: profileModel)
    }

    private func samplingDetail(_ field: AnyKeyPath) -> some View {
        let detail = samplingPresentation.detail(for: field)
        return HStack {
            Text(String(localized: "Source: \(detail.source)"))
            Spacer()
            Text(detail.value).monospacedDigit()
        }
        .font(LLMiniType.micro).foregroundStyle(LLMiniUI.textSecondary)
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("chat.sampling." + detail.id)
    }

    private func settingsAction(
        _ title: String,
        systemImage: String,
        action: @escaping () -> Void
    ) -> some View {
        Button(action: action) {
            Label(title, systemImage: systemImage)
                .font(LLMiniType.caption)
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(8)
        }
        .buttonStyle(.plain)
        .llminiSurface(cornerRadius: LLMiniUI.Radius.md)
    }

    private func settingBinding<Value: Equatable>(
        _ keyPath: ReferenceWritableKeyPath<ChatThread, Value>,
        operation: String,
        normalize: @escaping (Value) -> Value = { $0 }
    ) -> Binding<Value> {
        Binding(
            get: {
                if let value = samplingPresentation.controlValue(for: keyPath) as? Value {
                    return value
                }
                return thread[keyPath: keyPath]
            },
            set: { value in
                let normalized = normalize(value)
                guard ModelProfileDefaults.isUntouched(thread) || thread[keyPath: keyPath] != normalized else { return }
                saveSettings(operation: operation, samplingChange: ConversationSamplingSettings.fields.contains(keyPath)) {
                    if ModelProfileDefaults.isUntouched($0), let model = profileModel {
                        model.automaticSampling(agent: $0.agentMode, thinking: $0.thinkingEnabled).values.apply(to: $0)
                    }
                    $0[keyPath: keyPath] = normalized
                    if ConversationSamplingSettings.fields.contains(keyPath) {
                        $0.samplingStyleChoiceStorage = SamplingStylePreset.custom.rawValue
                    }
                }
            }
        )
    }

    private var chatSamplingStyle: Binding<SamplingStylePreset> {
        Binding(
            get: {
                ModelProfileDefaults.isUntouched(thread) ? .automatic
                    : thread.samplingStyleChoiceStorage == SamplingStylePreset.custom.rawValue || customSamplingStyle ? .custom
                    : SamplingStylePreset.matching(temperature: thread.temperature, topP: thread.topP)
            },
            set: { preset in
                if preset == .automatic {
                    saveSettings(operation: "save automatic sampling style", samplingChange: true) {
                        $0.samplingStyleChoiceStorage = preset.rawValue
                        if let model = profileModel {
                            model.automaticSampling(agent: $0.agentMode, thinking: $0.thinkingEnabled).values.apply(to: $0)
                        }
                    }
                    customSamplingStyle = false
                } else if let values = preset.values {
                    if saveSettings(operation: "save chat sampling style", samplingChange: true, change: {
                        $0.temperature = values.temperature
                        $0.topP = values.topP
                        if preset == .precise { $0.presencePenalty = 0 }
                        $0.samplingStyleChoiceStorage = preset.rawValue
                    }) {
                        customSamplingStyle = false
                    }
                } else {
                    saveSettings(operation: "save custom chat sampling style", samplingChange: true) {
                        ConversationSamplingSettings.makeCustom($0, model: profileModel)
                    }
                    customSamplingStyle = true
                }
            }
        )
    }

    @discardableResult
    private func saveSettings(
        operation: String,
        samplingChange: Bool = false,
        change: (ChatThread) -> Void
    ) -> Bool {
        guard !isGenerating else { return false }
        do {
            if samplingChange {
                try ConversationSamplingSettings.save(thread, store: chatStore, runtime: runtime,
                    operation: operation) {
                        change($0)
                        if ConversationSamplingSettings.canCanonicalize($0, runtime: runtime, isGenerating: isGenerating) {
                            ConversationSamplingSettings.normalization(for: $0, model: profileModel)?($0)
                        }
                    }
            } else {
                try chatStore.updateChatSettings(thread, operation: operation) {
                    change($0)
                    $0.contextTokens = 0
                }
                runtime.invalidateSession(for: thread.runtimeDescriptor)
            }
            modeError = nil
            return true
        } catch {
            modeError = String(localized: "The chat settings could not be saved: \(error.localizedDescription)")
            return false
        }
    }

    private func normalizeSamplingControls() {
        do {
            try ConversationSamplingSettings.canonicalizeIfIdle(thread, model: profileModel,
                store: chatStore, runtime: runtime, isGenerating: isGenerating)
        } catch {
            modeError = String(localized: "The chat settings could not be saved: \(error.localizedDescription)")
        }
    }

    private func capabilitySummary(_ capabilities: ModelCapabilities) -> String {
        var items: [String] = []
        if let context = capabilities.contextWindow {
            if let active = engine.loadedGGUFContextTokens,
               active != context {
                items.append(
                    String(localized: "\(ContextMeterPresentation.compact(active)) active context (\(ContextMeterPresentation.compact(context)) advertised)")
                )
            } else {
                items.append(String(localized: "\(ContextMeterPresentation.compact(context)) context"))
            }
        }
        if capabilities.visionInput == .declared {
            items.append(String(localized: "images"))
        }
        if capabilities.videoInput == .declared {
            items.append(String(localized: "video via local frame sampling"))
        }
        if capabilities.audioInput == .declared {
            items.append(String(localized: "native audio input"))
        } else if capabilities.audioInput == .unavailable {
            items.append(String(localized: "audio unsupported by model"))
        }
        items.append(String(localized: "PDF/documents via local text extraction or OCR"))
        if capabilities.toolCalling == .declared {
            items.append(String(localized: "native tools"))
        }
        if capabilities.thinkingControl == .declared {
            items.append(String(localized: "thinking on/off"))
        }
        if capabilities.reasoningEffortControl == .declared {
            let levels = capabilities.reasoningStrengths
                .filter { $0 != .none }
                .map(\.displayName)
                .joined(separator: ", ")
            items.append(levels.isEmpty ? String(localized: "reasoning effort") : String(localized: "reasoning: \(levels)"))
        }
        if capabilities.thinkingHistory == .declared {
            items.append(String(localized: "thinking history"))
        }
        return items.isEmpty
            ? String(localized: "No optional capabilities were positively declared by this package.")
            : items.joined(separator: " · ")
    }

    private func resetGenerationSettings() {
        saveSettings(operation: "reset chat generation settings", samplingChange: true) {
            ConversationSamplingSettings.reset($0)
            $0.historyLimit = ChatGenerationDefaults.historyLimit
        }
        customSamplingStyle = false
    }

    private var recommendedSampling: ModelSamplingRecommendations? {
        selectedLoadedModel?.capabilities.recommendedSampling
    }

    private var compactionThresholdDescription: String {
        let percentage = Int((thread.automaticCompactionTriggerRatio * 100).rounded())
        guard let context = selectedLoadedModel?.capabilities.contextWindow,
              let tokens = ContextCompactionPolicy.triggerTokenLimit(
                  contextLimit: context,
                  triggerRatio: thread.automaticCompactionTriggerRatio,
                  reservedOutputTokens: GenerationPolicy.boundedMaxTokens(thread.maxTokens)
              )
        else { return String(localized: "\(percentage)% of the detected model context.") }
        return String(localized: "\(percentage)% · approximately \(ContextMeterPresentation.compact(tokens)) tokens after reserving output.")
    }
}

/// The same synchronous save entry is used by the settings controls and runtime
/// regressions. Failed persistence cannot invalidate a still-current session.
@MainActor
enum ConversationSamplingSettings {
    static let fields: Set<AnyKeyPath> = [\ChatThread.temperature, \ChatThread.topP, \ChatThread.topK,
        \ChatThread.minP, \ChatThread.seed, \ChatThread.repetitionPenalty, \ChatThread.repetitionContextSize,
        \ChatThread.presencePenalty, \ChatThread.presenceContextSize, \ChatThread.frequencyPenalty,
        \ChatThread.frequencyContextSize, \ChatThread.maxTokens]

    static func hasUnfinishedRun(_ thread: ChatThread) -> Bool {
        thread.runRecords.contains {
            // Both terminal read views permit this write; avoid decoding a
            // completed run's presentation/state just to inspect its lifecycle.
            ChatModelRoutingPolicy.preventsReassignment(AgentRunStatus(rawValue: $0.statusStorage) ?? .failed)
        }
    }

    @discardableResult
    static func canonicalizeIfIdle(_ thread: ChatThread, model: DiscoveredModel?, store: ChatStore,
                                   runtime: RuntimeCoordinator, isGenerating: Bool) throws -> Bool {
        guard canCanonicalize(thread, runtime: runtime, isGenerating: isGenerating),
              let change = normalization(for: thread, model: model) else { return false }
        // These values have identical effective parameters. Persist only their
        // representation; preserve sessions, token usage and idle deadlines.
        try store.updateChatSettings(thread, operation: "normalize chat sampling controls", change: change)
        return true
    }

    static func canCanonicalize(_ thread: ChatThread, runtime: RuntimeCoordinator, isGenerating: Bool) -> Bool {
        !isGenerating && !runtime.runtimeOperationActive && !runtime.runSupervisor.hasActiveRun
            && runtime.runSupervisor.state == .idle
            && runtime.engine.phase != .loading && runtime.engine.phase != .generating
            && !hasUnfinishedRun(thread)
    }

    static func normalization(for thread: ChatThread, model: DiscoveredModel?) -> ((ChatThread) -> Void)? {
        let presentation = ConversationSamplingPresentation(thread: thread, model: model)
        let wasAutomatic = ModelProfileDefaults.isUntouched(thread)
        var changes: [(ChatThread) -> Void] = []
        for field in fields {
            let value = presentation.controlValue(for: field)
            if let key = field as? ReferenceWritableKeyPath<ChatThread, Double>, let value = value as? Double,
               thread[keyPath: key] != value {
                changes.append { $0[keyPath: key] = value }
            } else if let key = field as? ReferenceWritableKeyPath<ChatThread, Int>, let value = value as? Int,
                      thread[keyPath: key] != value {
                changes.append { $0[keyPath: key] = value }
            } else if let key = field as? ReferenceWritableKeyPath<ChatThread, Int64>, let value = value as? Int64,
                      thread[keyPath: key] != value {
                changes.append { $0[keyPath: key] = value }
            }
        }
        guard !changes.isEmpty else { return nil }
        return {
            for change in changes { change($0) }
            // Legacy nil markers infer Automatic from raw neutral values.
            // Canonicalizing those values must retain that sampling choice.
            if wasAutomatic { $0.samplingStyleChoiceStorage = SamplingStylePreset.automatic.rawValue }
        }
    }

    static func makeCustom(_ thread: ChatThread, model: DiscoveredModel?) {
        if ModelProfileDefaults.isUntouched(thread), let model {
            model.automaticSampling(agent: thread.agentMode, thinking: thread.thinkingEnabled).values.apply(to: thread)
        }
        thread.samplingStyleChoiceStorage = SamplingStylePreset.custom.rawValue
    }

    static func reset(_ thread: ChatThread) {
        thread.temperature = ChatGenerationDefaults.temperature
        thread.topP = ChatGenerationDefaults.topP
        thread.topK = ChatGenerationDefaults.topK
        thread.minP = ChatGenerationDefaults.minP
        thread.seed = ChatGenerationDefaults.seed
        thread.repetitionPenalty = ChatGenerationDefaults.repetitionPenalty
        thread.repetitionContextSize = ChatGenerationDefaults.repetitionContextSize
        thread.presencePenalty = ChatGenerationDefaults.presencePenalty
        thread.presenceContextSize = ChatGenerationDefaults.presenceContextSize
        thread.frequencyPenalty = ChatGenerationDefaults.frequencyPenalty
        thread.frequencyContextSize = ChatGenerationDefaults.frequencyContextSize
        thread.maxTokens = ChatGenerationDefaults.maxTokens
        thread.samplingStyleChoiceStorage = SamplingStylePreset.automatic.rawValue
    }

    static func save(_ thread: ChatThread, store: ChatStore, runtime: RuntimeCoordinator,
                     operation: String, change: (ChatThread) -> Void) throws {
        try store.updateChatSettings(thread, operation: operation) {
            change($0); $0.contextTokens = 0
        }
        runtime.samplingSettingsDidChange(for: thread.runtimeDescriptor)
    }
}

/// Presentation uses the same bounded parameter mapper and six-field formatter
/// as a pass. The recipe resolver remains independent of the extra controls.
@MainActor
struct ConversationSamplingPresentation {
    struct Detail { let id: String; let value: String; let source: String }
    let parameters: GenerateParameters
    let resolved: ResolvedModelSampling?
    let isGGUF: Bool
    private let configuredSeed: Int64
    private let configuredOutputLimit: Int

    init(thread: ChatThread, model: DiscoveredModel?) {
        configuredSeed = max(-1, thread.seed)
        configuredOutputLimit = thread.maxTokens
        isGGUF = model?.packageFormat == .gguf && model?.externalEngine == nil
        parameters = GenerationPolicy.parameters(for: ChatGenerationSettings(thread: thread, model: model), model: model)
        resolved = ModelProfileDefaults.isUntouched(thread)
            ? model?.automaticSampling(agent: thread.agentMode, thinking: thread.thinkingEnabled) : nil
    }

    var usedValues: String {
        Self.usedValues(AgentPassSampling(parameters))
    }

    static func usedValues(_ pass: AgentPassSampling) -> String {
        pass.valueSummary
    }

    var outputLimitExplanation: String {
        configuredOutputLimit <= 0
            ? String(localized: "Automatic uses the remaining context.")
            : String(localized: "Maximum tokens to generate.")
    }

    func controlValue(for key: AnyKeyPath) -> Any? {
        switch key {
        case \ChatThread.temperature: Double(parameters.temperature)
        case \ChatThread.topP: Double(parameters.topP)
        case \ChatThread.topK: parameters.topK
        case \ChatThread.minP: Double(parameters.minP)
        case \ChatThread.repetitionPenalty: Double(parameters.repetitionPenalty ?? 1)
        case \ChatThread.repetitionContextSize: parameters.repetitionContextSize
        case \ChatThread.presencePenalty: Double(parameters.presencePenalty ?? 0)
        case \ChatThread.presenceContextSize: parameters.presenceContextSize
        case \ChatThread.frequencyPenalty: Double(parameters.frequencyPenalty ?? 0)
        case \ChatThread.frequencyContextSize: parameters.frequencyContextSize
        case \ChatThread.seed: configuredSeed
        case \ChatThread.maxTokens: configuredOutputLimit <= 0 ? 0 : (parameters.maxTokens ?? GenerationPolicy.defaultMaxTokens)
        default: nil
        }
    }

    func detail(for key: AnyKeyPath) -> Detail {
        let pass = AgentPassSampling(parameters)
        let fields: [(AnyKeyPath, SamplingField)] = [(\ChatThread.temperature, .temperature), (\ChatThread.topP, .topP),
            (\ChatThread.topK, .topK), (\ChatThread.minP, .minP), (\ChatThread.repetitionPenalty, .repetition),
            (\ChatThread.presencePenalty, .presence)]
        if let field = fields.first(where: { $0.0 == key })?.1 {
            let raw = resolved?.sources[field]
            let source: String
            if let raw {
                var single = ResolvedModelSampling()
                single.sources[field] = raw
                source = raw == "neutral (undeclared)" ? String(localized: "Neutral (not declared)")
                    : single.mainSource + (raw.contains(":") ? " · " + raw : "")
            } else { source = String(localized: "Chat settings") }
            return Detail(id: field.rawValue, value: pass.formattedValues.first { $0.0 == field }!.1, source: source)
        }
        let id: String, value: String
        switch key {
        case \ChatThread.repetitionContextSize: id = "repetition_window"; value = String(parameters.repetitionContextSize)
        case \ChatThread.presenceContextSize: id = "presence_window"; value = String(parameters.presenceContextSize)
        case \ChatThread.frequencyContextSize: id = "frequency_window"; value = String(parameters.frequencyContextSize)
        case \ChatThread.frequencyPenalty: id = "frequency"; value = SamplingPresentation.number(Double(parameters.frequencyPenalty ?? 0))
        case \ChatThread.seed:
            id = "seed"
            value = parameters.seed.map { isGGUF ? String(GGUFSamplingPolicy.seed($0)) : String($0) }
                ?? String(localized: "random")
        case \ChatThread.maxTokens:
            id = "max_tokens"
            value = configuredOutputLimit <= 0 ? String(localized: "Automatic")
                : parameters.maxTokens.map(String.init) ?? String(localized: "Default")
        default: preconditionFailure("Unknown conversation sampling field")
        }
        return Detail(id: id, value: value, source: String(localized: "Chat settings"))
    }
}
