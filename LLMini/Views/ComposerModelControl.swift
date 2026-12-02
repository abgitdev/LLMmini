import SwiftUI

struct ModelUsageSummary: View {
    let model: DiscoveredModel
    @State private var showsExplanation = false

    private var usage: ModelUsagePresentation { ModelUsagePresentation(model: model) }
    private var availability: ModelAvailabilityStatus { ModelAvailabilityStatus(model: model) }
    private var isNotRecommended: Bool {
        ModelLoadMemory.calibration(model: model)?.loadAnywayContextTokens != nil
    }
    private var shortStatus: String {
        if model.suggestedExternalAdapter != nil && model.externalEngine == nil {
            return String(localized: "Requires adapter")
        }
        if isNotRecommended { return String(localized: "Not recommended on this Mac") }
        if usage.supportsAgent { return String(localized: "Agent · unverified") }
        return String(localized: "Chat only")
    }

    var body: some View {
        if model.canLoadInChat {
            HStack(spacing: 5) {
                Text(shortStatus)
                    .font(LLMiniType.caption)
                    .foregroundStyle(isNotRecommended ? LLMiniUI.warn : LLMiniUI.inkMuted)
                    .padding(.horizontal, 6)
                    .padding(.vertical, 3)
                    .background(isNotRecommended ? LLMiniUI.warnSoft : LLMiniUI.field, in: Capsule())
                    .accessibilityIdentifier("model.availableModes")
                Button { showsExplanation = true } label: {
                    Image(systemName: "info.circle")
                        .font(.system(size: 14, weight: .regular))
                        .foregroundStyle(LLMiniUI.inkMuted)
                }
                .buttonStyle(.plain)
                .help("Model capabilities and evidence")
                .accessibilityLabel("Model capabilities and evidence")
                .popover(isPresented: $showsExplanation) {
                    VStack(alignment: .leading, spacing: 8) {
                        Text(model.suggestedExternalAdapter != nil && model.externalEngine == nil
                             ? String(localized: "Requires adapter") : usage.modeSummary)
                            .font(LLMiniType.bodyStrong)
                            .accessibilityIdentifier("model.fullModes")
                        if usage.supportsAgent {
                    Text(DefaultToolProtocol.selected(for: model) || model.packageFormat == .gguf && model.capabilities.toolCalling != .declared
                         ? String(localized: "Default tool protocol (unverified)")
                         : String(localized: "Protocol compatible — model scenarios require verification"))
                        .font(LLMiniType.caption).foregroundStyle(LLMiniUI.inkMuted)
                        .accessibilityIdentifier("model.protocolEvidence")
                        }
                        if !usage.inputs.isEmpty {
                            Text(usage.inputs.joined(separator: " · "))
                                .font(LLMiniType.caption).foregroundStyle(LLMiniUI.inkMuted)
                        }
                        if let calibration = ModelLoadMemory.calibration(model: model) {
                            Text(calibration.summary)
                                .font(LLMiniType.caption).foregroundStyle(LLMiniUI.inkMuted)
                                .textSelection(.enabled)
                                .accessibilityIdentifier("model.memoryMeasurement")
                        }
                        if model.suggestedExternalAdapter != nil && model.externalEngine == nil {
                            Text("Install the included runtime adapter to use this model. Running its code still requires your confirmation.")
                                .font(LLMiniType.caption)
                                .accessibilityIdentifier("model.unavailableReason")
                        } else if let reason = usage.unavailableReason {
                            Text(reason).font(LLMiniType.caption)
                                .accessibilityIdentifier("model.unavailableReason")
                        }
                        if model.externalEngine != nil, !usage.supportsAgent {
                            Text(ExternalAgentProtocol.Failure.unsupported.localizedDescription)
                                .font(LLMiniType.caption).foregroundStyle(LLMiniUI.inkMuted)
                        }
                    }
                    .padding(14)
                    .frame(width: 320)
                }
            }
        } else if let chip = availability.chip {
            // A model that cannot load still says why, where the modes would be.
            Text(chip)
                .font(LLMiniType.caption)
                .foregroundStyle(LLMiniUI.warn)
                .padding(.horizontal, 6)
                .padding(.vertical, 3)
                .background(LLMiniUI.warnSoft, in: Capsule())
                .help(availability.explanation ?? chip)
                .accessibilityIdentifier("model.availability")
        }
        if let update = ExternalModelAdapters.update(for: model), update.manifest.agent != nil {
            ModelAdapterUpdateView(package: update, enablesAgent: !usage.supportsAgent)
        }
    }
}

/// Model choice stays next to Send. Detailed metadata and lifecycle controls are
/// available on demand, so an idle conversation does not become a dashboard.
struct ComposerModelControl: View {
    @Environment(ModelLibrary.self) private var library
    @Environment(RuntimeCoordinator.self) private var runtime
    @Environment(\.modelComparisonUnavailableReason) private var comparisonUnavailableReason
    @Environment(\.chatModelRouting) private var modelRouting
    @Environment(\.knowledgeApplication) private var knowledgeApplication
    @Environment(\.focusComposer) private var focusComposer
    let thread: ChatThread
    let isGenerating: Bool
    /// The composer's row shows thinking as its own control
    /// (`ComposerThinkingSlot`), before the context count.
    var showsThinking = true

    @State private var showsPicker = false
    @State private var showsLibrary = false
    @State private var showsKnowledge = false

    private var selectedModel: DiscoveredModel? {
        modelRouting == nil ? library.selectedModel : modelRouting?.presentationModel(for: thread, library: library)
    }

    /// Cold, Loading, Warm or Busy. The mark shows it; the word is the
    /// tooltip, the VoiceOver value and the state in the model menu.
    private var stateMark: ModelStateMark {
        .resolve(isLoading: runtime.engine.phase == .loading,
                 isSelectedModelLoaded: selectedModel?.id == runtime.engine.loadedModel?.id,
                 isGenerating: isGenerating || runtime.engine.phase == .generating)
    }

    /// Many package names already end in "4bit"; repeating it is noise.
    private var visibleQuantization: String? {
        guard let model = selectedModel, let quantization = model.quantizationLabel else { return nil }
        func squashed(_ value: String) -> String {
            value.lowercased().filter { $0.isLetter || $0.isNumber }
        }
        return squashed(model.name).contains(squashed(quantization)) ? nil : quantization
    }

    var body: some View {
        HStack(spacing: ComposerControlMetrics.spacing) {
            if showsThinking {
                ComposerThinkingSlot(thread: thread, isGenerating: isGenerating)
            }
            modelButton
        }
    }

    private var modelButton: some View {
        Button { showsPicker = true } label: { ModelTriggerLabel(name: selectedModel?.name,
            quantization: visibleQuantization, state: selectedModel == nil ? nil : stateMark) }
        .buttonStyle(.plain)
        .conversationGeometrySurface("composer-model-slot")
        .accessibilityLabel("Model")
        .accessibilityValue(modelAccessibilityValue)
        .accessibilityIdentifier("composer.model")
        .help(modelHelp)
        .popover(isPresented: $showsPicker, arrowEdge: .bottom) {
            ModelPickerPanel(thread: thread, isGenerating: isGenerating, selectedModel: selectedModel,
                onOpenKnowledge: { showsPicker = false; showsKnowledge = true },
                onOpenLibrary: { showsPicker = false; showsLibrary = true })
        }
        .sheet(isPresented: $showsLibrary) {
            // Selection and load options apply as they are chosen; nothing
            // waits for Done. A load keeps running without the sheet.
            Group {
                if let modelRouting { RoutedModelLibrarySheet(thread: thread, routing: modelRouting) }
                else { ModelLibrarySheet() }
            }
            .closesForQuitRequest { showsLibrary = false }
        }
        .sheet(isPresented: $showsKnowledge) {
            if let modelRouting, let knowledgeApplication {
                KnowledgeSettingsView(thread: thread, application: knowledgeApplication, routing: modelRouting)
            }
        }
        .task { if modelRouting == nil { library.reconcileSelection(preferredModelID: runtime.engine.loadedModel?.id) } }
        .onChange(of: library.models) {
            if modelRouting == nil { library.reconcileSelection(preferredModelID: runtime.engine.loadedModel?.id) }
        }
        // A model chosen in this control's own popover, not a change from elsewhere.
        .onChange(of: selectedModel?.id) { if showsPicker { focusComposer?() } }
    }
}

extension ComposerModelControl {
    private var modelAccessibilityValue: String {
        guard let model = selectedModel else { return String(localized: "None selected") }
        return model.name + ", " + stateMark.label
    }

    private var modelHelp: String {
        guard let model = selectedModel else { return String(localized: "Choose a local model") }
        return model.name + " · " + stateMark.label
    }
}

/// The composer's model control: the state mark and the model's name as
/// plain text. A model that is being loaded says so in a word, because its
/// mark is the same hollow circle as a cold one.
///
/// The label takes the widest of its forms that fits the width it is given,
/// and never more than `maximumModelWidth`: the whole name with its
/// quantization, the whole name, the name cut in the middle (never shorter
/// than `minimumModelNameWidth`), and at last the state mark alone. While the
/// model is being loaded the word outlives the name. The whole name is the
/// control's tooltip in every form.
struct ModelTriggerLabel: View {
    let name: String?
    var quantization: String? = nil
    let state: ModelStateMark?
    @Environment(\.isEnabled) private var isEnabled
    @State private var hovering = false

    private var title: String { name ?? String(localized: "Choose model") }
    private var loadingWord: String? { state == .loading ? state?.label : nil }

    var body: some View {
        ComposerWidthLimit(maximum: ComposerControlMetrics.maximumModelWidth) {
            HStack(spacing: 0) {
                if let state {
                    // The button's own value names the state for VoiceOver.
                    ModelStateMarkView(state: state)
                        .accessibilityHidden(true)
                        .conversationGeometrySurface("composer-model-state")
                }
                ViewThatFits(in: .horizontal) {
                    if quantization != nil { words(name: .whole, quantization: true) }
                    words(name: .whole)
                    words(name: .cut)
                    if loadingWord != nil { words(name: .absent) }
                    // Without a model the words are the control.
                    if state != nil { Color.clear.frame(width: 0, height: 0) }
                }
            }
        }
        .font(LLMiniType.body)
        .foregroundStyle(name == nil || (hovering && isEnabled) ? LLMiniUI.textPrimary : LLMiniUI.textSecondary)
        .frame(minHeight: ComposerControlMetrics.height)
        .contentShape(Rectangle())
        .onHover { hovering = $0 }
        .conversationGeometrySurface("composer-model-label")
    }

    private enum NameForm { case whole, cut, absent }

    /// What follows the mark: the word of a model that is being loaded, then its name.
    private func words(name form: NameForm, quantization showsQuantization: Bool = false) -> some View {
        HStack(spacing: LLMiniUI.Space.sm) {
            if let loadingWord {
                Text(verbatim: loadingWord)
                    .foregroundStyle(LLMiniUI.textMuted)
                    .lineLimit(1).fixedSize()
            }
            switch form {
            case .whole:
                Text(verbatim: title).lineLimit(1).fixedSize()
            case .cut:
                // The small ideal width is what lets this form be chosen for
                // any room between the minimum and the whole name.
                Text(verbatim: title).lineLimit(1).truncationMode(.middle)
                    .frame(minWidth: ComposerControlMetrics.minimumModelNameWidth,
                           idealWidth: ComposerControlMetrics.minimumModelNameWidth,
                           maxWidth: .infinity, alignment: .leading)
            case .absent:
                EmptyView()
            }
            if showsQuantization, let quantization {
                Text(verbatim: quantization)
                    .font(LLMiniType.metric)
                    .foregroundStyle(LLMiniUI.textMuted)
                    .lineLimit(1)
                    .fixedSize()
            }
        }
        .padding(.leading, state == nil ? 0 : ComposerControlMetrics.modelMarkSpacing)
    }
}

/// Thinking for the composer's row of controls: present in the modes that
/// have it, absent (no reserved space) in the others.
struct ComposerThinkingSlot: View {
    @Environment(ModelLibrary.self) private var library
    @Environment(RuntimeCoordinator.self) private var runtime
    @Environment(\.chatModelRouting) private var modelRouting
    let thread: ChatThread
    let isGenerating: Bool

    static func shows(_ mode: ComposerWorkMode) -> Bool {
        mode == .chat || mode == .agent || mode == .computer
    }

    var body: some View {
        let mode = ComposerWorkMode.presentation(thread: thread, runtime: runtime, routing: modelRouting)
        if Self.shows(mode) {
            ComposerThinkingControl(thread: thread, isGenerating: isGenerating,
                model: modelRouting == nil ? library.selectedModel
                    : modelRouting?.presentationModel(for: thread, library: library),
                mode: mode)
        }
    }
}

/// Model lifecycle and chat settings stay above the scrollable library.
struct ModelPickerPanel: View {
    @Environment(ModelLibrary.self) private var library
    @Environment(RuntimeCoordinator.self) private var runtime
    @Environment(\.modelComparisonUnavailableReason) private var comparisonUnavailableReason
    @Environment(\.chatModelRouting) private var modelRouting
    let thread: ChatThread
    let isGenerating: Bool
    let selectedModel: DiscoveredModel?
    let onOpenKnowledge: () -> Void
    let onOpenLibrary: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: LLMiniUI.Space.md) {
            if let modelRouting {
                RoutedModelPickerContent(thread: thread, routing: modelRouting,
                    openKnowledge: onOpenKnowledge, compact: true)
            } else {
                CompactModelList(isUnavailable: isGenerating || runtime.runtimeOperationActive, thread: thread)
            }
            if let comparisonUnavailableReason {
                Text(comparisonUnavailableReason)
                    .font(LLMiniType.caption)
                    .foregroundStyle(LLMiniUI.critical)
                    .fixedSize(horizontal: false, vertical: true)
            }
            Divider()
            Button(action: onOpenLibrary) {
                Label("Model library…", systemImage: "square.stack.3d.up")
                    .font(LLMiniType.body)
                    .foregroundStyle(LLMiniUI.ink)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .accessibilityIdentifier("composer.modelLibrary")
        }
        .padding(LLMiniUI.Space.md)
        .llminiPopoverWidth(360, minimum: 300)
        .conversationGeometrySurface("model-picker-panel")
        .background(LLMiniUI.surfaceRaised)
    }
}

/// The same library is reachable from the sidebar even before a chat exists.
struct ModelLibrarySheet: View {
    @Environment(ModelLibrary.self) private var library
    @Environment(RuntimeCoordinator.self) private var runtime
    @Environment(\.dismiss) private var dismiss
    @State private var showsEvaluations = false
    @State private var showsSettings = false

    var body: some View {
        VStack(spacing: 0) {
            LLMiniSheetHeader(title: String(localized: "Model library"))
            ScrollView {
                VStack(alignment: .leading, spacing: LLMiniUI.Space.lg) {
                    CompactModelList(isUnavailable: runtime.runtimeOperationActive, compact: false)
                    ModelLifecycleControls()
                    if let model = library.selectedModel {
                        DisclosureGroup("Package details") {
                            VStack(alignment: .leading, spacing: LLMiniUI.Space.xs) {
                                Text(model.sourceURL.path)
                                    .font(LLMiniType.monoSmall)
                                    .textSelection(.enabled)
                                    .fixedSize(horizontal: false, vertical: true)
                                Text(capabilitySummary(for: model))
                                    .fixedSize(horizontal: false, vertical: true)
                                Text(verbatim: model.architectureLabel)
                                if !model.incompatibilityDescription.isEmpty {
                                    Text(model.incompatibilityDescription).textSelection(.enabled)
                                }
                                if let quantization = model.quantizationLabel {
                                    Text("Quantization: \(quantization)")
                                }
                            }
                            .padding(.top, LLMiniUI.Space.xs)
                        }
                        .font(LLMiniType.caption)
                        .foregroundStyle(LLMiniUI.inkMuted)
                    }
                }
                .padding(LLMiniUI.Space.five)
            }
            HStack(spacing: LLMiniUI.Space.lg) {
                Button("Model evaluations") { showsEvaluations = true }
                Button("Model folders…") { showsSettings = true }
                Button("Rescan") { Task { await library.scan() } }
                    .disabled(library.isScanning)
                Spacer(minLength: LLMiniUI.Space.md)
                LLMiniPrimaryButton(title: String(localized: "Done")) { dismiss() }
                    .keyboardShortcut(.defaultAction)
            }
            .buttonStyle(QuietLinkButtonStyle())
            .font(LLMiniType.body)
            .padding(.horizontal, LLMiniUI.Space.five)
            .padding(.vertical, LLMiniUI.Space.lg)
            .background(LLMiniUI.surfaceRaised)
            .overlay(alignment: .top) { Rectangle().fill(LLMiniUI.line).frame(height: 1) }
        }
        .frame(minWidth: 540, idealWidth: 600, maxWidth: 640,
               minHeight: 420, idealHeight: 580, maxHeight: 680)
        .background(LLMiniUI.surfaceBase)
        .sheet(isPresented: $showsEvaluations) { ModelEvaluationsView(runtime: runtime) }
        .sheet(isPresented: $showsSettings) { SettingsView(initialSection: .models) }
        .task { library.reconcileSelection(preferredModelID: runtime.engine.loadedModel?.id) }
        .onChange(of: library.models) {
            library.reconcileSelection(preferredModelID: runtime.engine.loadedModel?.id)
        }
    }

    private func capabilitySummary(for model: DiscoveredModel) -> String {
        var names = [String]()
        if model.capabilities.visionInput == .declared { names.append(String(localized: "Images")) }
        if model.capabilities.toolCalling == .declared { names.append(String(localized: "Tools")) }
        if model.capabilities.reasoningEffortControl == .declared { names.append(String(localized: "Thinking control")) }
        if model.capabilities.videoInput == .declared { names.append(String(localized: "Video")) }
        if model.capabilities.audioInput == .declared { names.append(String(localized: "Audio")) }
        return names.isEmpty ? String(localized: "No additional capabilities declared by this model.")
            : String(localized: "Declared capabilities: \(names.joined(separator: " · "))")
    }
}

/// The popover list: a click selects a model; the selected row loads it and
/// the loaded row unloads it, right where the person is looking.
private struct CompactModelList: View {
    @Environment(ModelLibrary.self) private var library
    @Environment(RuntimeCoordinator.self) private var runtime
    let isUnavailable: Bool
    var compact = true
    var thread: ChatThread? = nil
    @State private var actionError: String?
    @State private var actionInProgress = false
    @State private var pendingCodeConfirmation: DiscoveredModel?
    @State private var showsEngineSetup = false

    private var busy: Bool { isUnavailable || actionInProgress || runtime.runtimeOperationActive }

    var body: some View {
        VStack(alignment: .leading, spacing: LLMiniUI.Space.sm) {
            if library.models.isEmpty {
                if compact, let thread {
                    ReasoningMenuContent(thread: thread, isGenerating: busy)
                }
                ModelSelectionList(isUnavailable: busy, compact: compact)
            } else {
                if compact, let selected = library.selectedModel {
                    pickerRow(selected, pinnedHeader: true)
                }
                if compact, let thread {
                    ReasoningMenuContent(thread: thread, isGenerating: busy, model: library.selectedModel)
                    Divider()
                }
                ModelPickerList(models: library.models, selectedID: library.selectedModelID, compact: compact) { model in
                    pickerRow(model)
                }
            }
            if runtime.engine.phase == .loading {
                HStack(spacing: LLMiniUI.Space.md) {
                    ProgressView().controlSize(.small)
                    Text("Loading…").foregroundStyle(LLMiniUI.inkMuted)
                    Spacer(minLength: 0)
                    Button("Cancel") { _ = runtime.cancelCurrentRun() }
                        .buttonStyle(QuietLinkButtonStyle())
                        .accessibilityIdentifier("model.cancelLoad")
                }
                .font(LLMiniType.body)
            }
            if let error = actionError ?? runtime.engine.errorMessage ?? library.scanError {
                Text(error)
                    .font(LLMiniType.caption)
                    .foregroundStyle(LLMiniUI.critical)
                    .fixedSize(horizontal: false, vertical: true)
                    .textSelection(.enabled)
            }
        }
        .sheet(isPresented: $showsEngineSetup) { ExternalEngineSetupView(library: library) }
        .confirmationDialog("Run this package's own code file \(pendingCodeConfirmation?.externalEngine?.customCodeFile ?? "")",
            isPresented: Binding(get: { pendingCodeConfirmation != nil }, set: { if !$0 { pendingCodeConfirmation = nil } }),
            titleVisibility: .visible, presenting: pendingCodeConfirmation) { model in
                Button("Allow") {
                    do { start(try library.confirmExternalCode(for: model)) }
                    catch { actionError = error.localizedDescription }
                    pendingCodeConfirmation = nil
                }
                Button("Cancel", role: .cancel) { pendingCodeConfirmation = nil }
            } message: { model in Text(verbatim: "\(model.name)\n\(model.sourceURL.path)") }
    }

    private func pickerRow(_ model: DiscoveredModel, pinnedHeader: Bool = false) -> some View {
        ModelPickerRow(model: model, isSelected: model.id == library.selectedModelID,
            compact: compact, pinnedHeader: pinnedHeader, selectionOnly: compact && !pinnedHeader,
            isUnavailable: busy,
            loadedModelID: runtime.engine.loadedModel?.id,
            loadingModel: runtime.engine.phase == .loading,
            busyModel: runtime.engine.phase == .generating,
            select: { library.pick(model.id) },
            tryExternalEngine: library.externalEngineInstalled ? nil : { showsEngineSetup = true },
            load: { load(model) }, unload: { perform { try await runtime.unload() } },
            reclaimableBytes: runtime.engine.loadedModel.map { UInt64(max(0, $0.sizeBytes)) } ?? 0,
            loadedContext: runtime.engine.loadedModelContext)
    }

    private func load(_ model: DiscoveredModel) {
        guard !busy else { return }
        library.pick(model.id)
        if model.externalEngine?.isAuthorized == false { pendingCodeConfirmation = model }
        else if model.canLoadInChat { start(model) }
    }

    private func start(_ model: DiscoveredModel) {
        perform {
            if runtime.engine.loadedModel != nil { try await runtime.unload() }
            try await runtime.load(model, memoryConfirmation: ModelMemoryConfirmation.present)
        }
    }

    private func perform(_ operation: @escaping @MainActor () async throws -> Void) {
        guard !busy else { return }
        actionInProgress = true
        actionError = nil
        Task { @MainActor in
            defer { actionInProgress = false }
            do { try await operation() }
            catch is CancellationError {}
            catch { actionError = error.localizedDescription }
        }
    }
}

private struct ModelSelectionList: View {
    @Environment(ModelLibrary.self) private var library
    @Environment(RuntimeCoordinator.self) private var runtime
    var isUnavailable = false
    var compact = false

    var body: some View {
        if library.isScanning && library.models.isEmpty {
            Label("Scanning for models…", systemImage: "arrow.triangle.2.circlepath")
                .font(LLMiniType.caption)
                .foregroundStyle(LLMiniUI.textSecondary)
        } else if library.models.isEmpty {
            LLMiniEmptyPanel(
                section: String(localized: "Models"),
                title: String(localized: "No models found"),
                explanation: String(localized: "Add a model folder in Model source settings.")
            )
        } else {
            ScrollView {
                LazyVStack(spacing: compact ? 0 : LLMiniUI.Space.xs) {
                    ForEach(library.models) { model in
                        ModelPickerRow(model: model,
                            isSelected: model.id == library.selectedModelID,
                            compact: compact,
                            isUnavailable: isUnavailable,
                            loadedModelID: runtime.engine.loadedModel?.id,
                            loadingModel: runtime.engine.phase == .loading,
                            busyModel: runtime.engine.phase == .generating,
                            select: { library.pick(model.id) },
                            reclaimableBytes: runtime.engine.loadedModel.map { UInt64(max(0, $0.sizeBytes)) } ?? 0,
                            loadedContext: runtime.engine.loadedModelContext)
                    }
                }
            }
        }
    }
}

private struct ModelLifecycleControls: View {
    @Environment(ModelLibrary.self) private var library
    @Environment(RuntimeCoordinator.self) private var runtime
    /// In the popover: actions only, no explanatory sentence or options.
    var compact = false
    @State private var actionError: String?
    @State private var actionInProgress = false
    @State private var showsEngineSetup = false
    @State private var pendingCodeConfirmation: DiscoveredModel?
    @State private var showsModelOptions = false

    private var engine: LLMEngine { runtime.engine }
    private var selected: DiscoveredModel? { library.selectedModel }
    private var canInstallEngine: Bool {
        guard let selected, selected.suggestsGGUFAlternative, !library.externalEngineInstalled else { return false }
        if case .unsupportedKey = selected.preparedMetadata.loader { return false }
        return true
    }
    private var isUnavailable: Bool { runtime.runtimeOperationActive || actionInProgress }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            if engine.phase == .loading {
                HStack {
                    Label("Loading model…", systemImage: "arrow.triangle.2.circlepath")
                    Spacer()
                    Button("Cancel") { _ = runtime.cancelCurrentRun() }
                        .accessibilityIdentifier("model.cancelLoad")
                }
            } else {
                if !compact, engine.loadedModel == nil {
                    Text(runtime.lastAutomaticUnloadAt == nil
                        ? String(localized: "The selected model loads when you send.")
                        : String(localized: "Unloaded after inactivity. Your next message loads it again."))
                        .foregroundStyle(LLMiniUI.textSecondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
                HStack(spacing: LLMiniUI.Space.lg) {
                    if canInstallEngine {
                        Button("Install engine…") { showsEngineSetup = true }
                            .disabled(isUnavailable)
                            .accessibilityIdentifier("model.externalEngine")
                    }
                    if runtime.runtimeOperationActive {
                        Text("In use")
                            .foregroundStyle(LLMiniUI.textTertiary)
                    }
                    Spacer(minLength: 0)
                }
            }
            if !compact, let selected, engine.phase != .loading {
                ModelMemoryEstimateView(model: selected, showsOptions: $showsModelOptions).disabled(isUnavailable)
            }
            if let error = actionError ?? engine.errorMessage ?? library.scanError {
                Text(error)
                    .foregroundStyle(LLMiniUI.critical)
                    .fixedSize(horizontal: false, vertical: true)
                    .textSelection(.enabled)
            }
        }
        .font(LLMiniType.body)
        .buttonStyle(QuietLinkButtonStyle())
        .sheet(isPresented: $showsEngineSetup) { ExternalEngineSetupView(library: library) }
        .confirmationDialog("Run this package's own code file \(pendingCodeConfirmation?.externalEngine?.customCodeFile ?? "")",
            isPresented: Binding(get: { pendingCodeConfirmation != nil }, set: { if !$0 { pendingCodeConfirmation = nil } }),
            titleVisibility: .visible, presenting: pendingCodeConfirmation) { model in
                Button("Allow") {
                    do { load(try library.confirmExternalCode(for: model)) }
                    catch { actionError = error.localizedDescription }
                    pendingCodeConfirmation = nil
                }
                Button("Cancel", role: .cancel) { pendingCodeConfirmation = nil }
            } message: { model in Text(verbatim: "\(model.name)\n\(model.sourceURL.path)") }

    }

    private func load(_ model: DiscoveredModel) {
        perform {
            if runtime.engine.loadedModel != nil {
                try await runtime.unload()
            }
            try await runtime.load(model, memoryConfirmation: ModelMemoryConfirmation.present)
        }
    }

    private func perform(_ operation: @escaping @MainActor () async throws -> Void) {
        guard !isUnavailable else { return }
        actionInProgress = true
        actionError = nil
        Task { @MainActor in
            defer { actionInProgress = false }
            do {
                try await operation()
            } catch is CancellationError {
                // A requested cancellation is already reflected by engine phase.
            } catch {
                actionError = error.localizedDescription
            }
        }
    }
}

/// Presentation of the existing conversation controls. Merely mounting this value never
/// adopts a recommendation or changes the saved Thinking/sampling state.
enum ComposerThinkingPresentation: Equatable {
    case binary(Bool), effort(ReasoningStrength?, [ReasoningStrength]), alwaysOn, unavailable

    static func make(provider: ModelRuntimeProvider?, thinking: Bool, level: ReasoningStrength,
                     mode: ComposerWorkMode = .chat) -> Self {
        guard let provider else { return .unavailable }
        // Where the app limits thinking, every mode offers the same levels,
        // each with its number (D3): Chat no longer reads as a bare On.
        if provider.usesAgentReasoningBudget {
            return .effort(thinking ? level : .none, provider.selectableAgentReasoningStrengths)
        }
        let effortOff = provider.supportsReasoningStrengthSelection && provider.declaredReasoningStrengths.contains(.none)
        let supportsOff = provider.templateDeclaresThinkingSwitch || effortOff
        let required = provider.capabilities.thinkingControl == .unavailable
            && provider.capabilities.reasoningEffortControl == .declared
            && !provider.declaredReasoningStrengths.contains(.none)
        var options = provider.selectableReasoningStrengths.filter { supportsOff || $0 != .none }
        if supportsOff && !options.isEmpty && !options.contains(.none) { options.insert(.none, at: 0) }
        if provider.supportsReasoningStrengthSelection, !options.isEmpty {
            // A model whose thought the app limits offers Minimal too (D3).
            options = ThinkingMenu.offeringMinimal(options, provider: provider)
            if !thinking && supportsOff { return .effort(ReasoningStrength.none, options) }
            let effective = ThinkingModePolicy.templateReasoningEffort(for: level, declared: options).flatMap(ReasoningStrength.init(rawValue:))
            return .effort(effective, options)
        }
        if provider.templateDeclaresThinkingSwitch { return .binary(thinking) }
        return required ? .alwaysOn : .unavailable
    }
    var stateLabel: String {
        switch self {
        case .binary(let on): on ? String(localized: "On") : String(localized: "Off")
        case .effort(let level, _): level?.displayName ?? String(localized: "Automatic")
        case .alwaysOn: String(localized: "Always on")
        case .unavailable: String(localized: "Unavailable")
        }
    }
    /// Effort takes precedence when exposed; binary thinking shows the fixed
    /// token budget only when that control is available for this provider.
    func gauge(budget: Int?) -> ThinkingGauge {
        switch self {
        case .binary(false), .unavailable: .off
        case .binary(true): budget.map(ThinkingGauge.budget) ?? .medium
        case .effort(let level?, _): .strength(level)
        case .effort(nil, _), .alwaysOn: .automatic
        }
    }
    var label: String { String(localized: "Thinking") + " · " + stateLabel }
    var isBinary: Bool { if case .binary = self { return true }; return false }
}

struct ComposerThinkingControl: View {
    @Environment(RuntimeCoordinator.self) private var runtime
    @Environment(ModelLibrary.self) private var library
    @Environment(ChatStore.self) private var store
    @Environment(\.chatModelRouting) private var routing
    let thread: ChatThread
    let isGenerating: Bool
    let model: DiscoveredModel?
    var mode: ComposerWorkMode = .chat
    @Environment(\.focusComposer) private var focusComposer
    @State private var error: String?
    @State private var showsLevels = false

    @State private var storedTokensPerSecond: Double?
    private var measuredSpeed: Double? {
        let live = runtime.engine.lastTokensPerSecond
        return model?.id == runtime.engine.loadedModel?.id && live.isFinite && live > 0 ? live : storedTokensPerSecond
    }
    private var agentLike: Bool { mode == .agent || mode == .computer }
    private var provider: ModelRuntimeProvider? {
        if let loaded = ChatModelReadiness.presentationLoadedModel(for: thread, runtime: runtime, library: library, routing: routing),
           model?.hasSameRuntime(as: loaded) == true { return runtime.engine.provider }
        guard let model else { return nil }
        return ModelRuntimeProvider(format: model.packageFormat == .gguf ? .gguf : .mlx,
            packageFormat: model.packageFormat, kind: model.kind, capabilities: model.runtimeCapabilities,
            externalMLX: model.externalEngine != nil)
    }
    private var presentation: ComposerThinkingPresentation {
        .make(provider: provider, thinking: thread.thinkingEnabled, level: thread.reasoningStrength, mode: mode)
    }
    private var disabled: Bool {
        isGenerating || runtime.runtimeOperationActive || runtime.runSupervisor.hasActiveRun || library.isPreparingComposer(for: thread.id)
    }
    var body: some View {
        Group {
            switch presentation {
            case .binary, .effort:
                Button { showsLevels = true } label: { caption }
                    .buttonStyle(.plain).thinkingPickerKeyboardAction { showsLevels = true }.disabled(disabled)
                    .popover(isPresented: $showsLevels, arrowEdge: .bottom) {
                        ThinkingEffortContent(options: pickerOptions, selectedID: selectedID,
                            footnote: ThinkingMenu.caption(thread.thinkingEnabled ? thread.reasoningStrength : .none,
                                provider: provider, agentLike: agentLike, tokensPerSecond: measuredSpeed),
                            select: { id in
                                guard let strength = ReasoningStrength(rawValue: id) else { return }
                                showsLevels = false
                                let saved = save {
                                    ConversationReasoningSettings.selectComposerStrength(strength, on: $0,
                                        binary: presentation.isBinary,
                                        agentBudget: provider?.usesAgentReasoningBudget == true)
                                }
                                if saved { focusComposer?() }
                            }, dismiss: { showsLevels = false })
                            .disabled(disabled)
                    }
            case .alwaysOn, .unavailable:
                caption
            }
        }
        .accessibilityElement(children: .contain)
        .task(id: model?.id) { refreshStoredSpeed() }
        .onChange(of: showsLevels) { if showsLevels { refreshStoredSpeed() } }
        .accessibilityIdentifier("composer.thinking")
        .conversationGeometrySurface("composer-thinking")
        .help(presentation == .unavailable ? String(localized: "No adjustable thinking control is available for this model.") : captionText)
        .popover(isPresented: Binding(get: { error != nil }, set: { if !$0 { error = nil } })) {
            Text(error ?? "").font(LLMiniType.caption).padding(12).frame(maxWidth: 300)
        }
    }
    /// The level and its number where it has one: "Low · 4K" (D3).
    private var compactCaptionText: String {
        guard case .effort(let level?, _) = presentation, level != .none else { return presentation.stateLabel }
        return ThinkingMenu.label(level, provider: provider)
    }
    private var captionText: String { String(localized: "Thinking") + " · " + compactCaptionText }
    private var selectedID: String? {
        switch presentation {
        case .binary(let on): on ? "medium" : "none"
        case .effort(let current, _): current?.rawValue
        default: nil
        }
    }
    private func refreshStoredSpeed() {
        storedTokensPerSecond = model.flatMap { AgentModelSpeed.measured(model: $0, context: thread.modelContext) }
    }
    private var pickerOptions: [ThinkingPickerOption] {
        let strengths: [ReasoningStrength]
        if case .effort(_, let options) = presentation { strengths = options }
        else { strengths = [.none, .medium] }
        let suggested = agentLike ? model.map { ModelProfileDefaults.recommendedLevel(model: $0, measuredSpeed: measuredSpeed) }
            : model?.modelProfile?.agentReasoningLevel
        let recommended = ThinkingPickerPolicy.recommended(suggested, options: strengths)
        return ThinkingMenu.options(levels: strengths, provider: provider, agentLike: agentLike,
            binary: presentation.isBinary, recommended: recommended, tokensPerSecond: measuredSpeed)
    }
    /// An effort level is its own word ("Medium"); a switch needs the name of
    /// what is switched ("Thinking · On").
    private var composerCaptionText: String {
        if case .effort = presentation { return compactCaptionText }
        return captionText
    }
    /// The level without its limit, for a composer row with no room for both.
    private var compactComposerCaptionText: String? {
        guard case .effort = presentation, presentation.stateLabel != composerCaptionText else { return nil }
        return presentation.stateLabel
    }
    private var caption: some View {
        ThinkingPickerLabel(title: composerCaptionText, compactTitle: compactComposerCaptionText,
            active: selectedID != "none" && presentation != .unavailable,
            adjustable: presentation != .alwaysOn && presentation != .unavailable,
            gauge: presentation.gauge(budget: nil), plain: true)
            .accessibilityLabel(captionText)
    }
    @discardableResult
    private func save(_ update: (ChatThread) -> Void) -> Bool {
        guard !disabled else { return false }
        do {
            try ChatModeSettingsPersistence.save(thread, store: store, operation: "save model thinking",
                invalidateSession: { runtime.invalidateSession(for: thread.runtimeDescriptor) }, change: update)
            error = nil
            return true
        } catch { self.error = error.localizedDescription; return false }
    }
}
