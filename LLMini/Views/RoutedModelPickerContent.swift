import SwiftUI

struct RoutedModelPickerContent: View {
    let thread: ChatThread
    let routing: ChatModelRouting
    let openKnowledge: () -> Void
    /// The composer popover is a short list; the library sheet adds options.
    var compact = false
    @Environment(ModelLibrary.self) private var library
    @Environment(\.knowledgeApplication) private var knowledgeApplication
    @Environment(\.knowledgeUnavailableReason) private var knowledgeUnavailableReason
    private var proposedUse: ChatModelChoice.Use { (try? routing.choice(for: thread))?.use ?? .single }
    @State private var actionError: String?
    @State private var preparing = false
    @State private var showsAdapters = false
    @State private var engineSetup: DiscoveredModel?
    @State private var pendingCodeConfirmation: DiscoveredModel?
    @State private var loadAfterCodeConfirmation = false
    @State private var showsModelOptions = false
    @State private var pendingSelection: DiscoveredModel?

    private var stamp: ChatModelRouteStamp? { try? routing.route(for: thread, library: library) }
    private var lane: DualModelRuntimeOwners.Lane? { stamp.flatMap { try? routing.lane(for: $0) } }
    private var selected: DiscoveredModel? { pendingSelection ?? (try? routing.model(for: thread, library: library)) }
    private var unavailable: Bool { preparing || lane?.runtime.runtimeOperationActive == true || lane?.controller.isGenerating == true }

    var body: some View {
        VStack(alignment: .leading, spacing: LLMiniUI.Space.md) {
            if compact, let selected {
                pickerRow(selected, pinnedHeader: true)
            }
            if compact {
                ReasoningMenuContent(thread: thread, isGenerating: unavailable, model: selected)
                Divider()
            }
            ModelPickerList(models: library.models, selectedID: selected?.id, compact: compact) { model in
                pickerRow(model)
            }
            if !compact, let selected {
                if library.offersExternalFallback(for: selected) {
                    Toggle("External MLX engine", isOn: Binding(
                        get: { selected.externalEngine != nil },
                        set: { useExternal in selectRuntime(for: selected, external: useExternal) }
                    ))
                    .disabled(unavailable)
                    .accessibilityIdentifier("model.externalFallback")
                }
                ModelMemoryEstimateView(model: selected, showsOptions: $showsModelOptions).id(selected.id)
            }
            if let lane {
                HStack(spacing: LLMiniUI.Space.md) {
                    if lane.runtime.engine.phase == .loading, let loadingRunID = lane.runtime.runSupervisor.currentRunID {
                        ProgressView().controlSize(.small)
                        Text("Loading…").foregroundStyle(LLMiniUI.inkMuted)
                        Spacer(minLength: 0)
                        Button("Cancel loading") { _ = lane.runtime.cancel(runID: loadingRunID) }

                    }
                }
                .buttonStyle(QuietLinkButtonStyle())
                .font(LLMiniType.body)
            }
            if !compact {
                Button("Runtime adapters…") { showsAdapters = true }
                    .disabled(unavailable)
                    .accessibilityIdentifier("model.adapters")
            }
            if let error = actionError ?? lane?.runtime.engine.errorMessage {
                Text(error).foregroundStyle(LLMiniUI.critical)
                    .font(LLMiniType.caption).fixedSize(horizontal: false, vertical: true)
                    .textSelection(.enabled)
                    .accessibilityIdentifier("model.loadError")
            }
        }
        .sheet(isPresented: $showsAdapters) { ExternalAdapterSettingsView(library: library) }
        .sheet(item: $engineSetup) { _ in
            ExternalEngineSetupView(library: library)
        }
        .confirmationDialog("Run this package's own code file \(pendingCodeConfirmation?.externalEngine?.customCodeFile ?? "")",
            isPresented: Binding(get: { pendingCodeConfirmation != nil }, set: { if !$0 { pendingCodeConfirmation = nil } }),
            titleVisibility: .visible, presenting: pendingCodeConfirmation) { model in
                Button("Allow") {
                    do {
                        select(try library.confirmExternalCode(for: model))
                        if loadAfterCodeConfirmation, actionError == nil { loadSelected() }
                    }
                    catch { actionError = error.localizedDescription }
                    pendingCodeConfirmation = nil
                    loadAfterCodeConfirmation = false
                }
                Button("Cancel", role: .cancel) {
                    pendingCodeConfirmation = nil
                    loadAfterCodeConfirmation = false
                }
            } message: { model in
                Text(verbatim: "\(model.name)\n\(model.sourceURL.path)")
            }
    }

    private func pickerRow(_ model: DiscoveredModel, pinnedHeader: Bool = false) -> some View {
        let candidate = selected?.id == model.id ? (selected ?? model) : model
        return ModelPickerRow(model: candidate, isSelected: selected?.id == model.id,
            compact: compact, pinnedHeader: pinnedHeader, selectionOnly: compact && !pinnedHeader,
            isUnavailable: unavailable,
            loadedModelID: lane?.runtime.engine.loadedModel.flatMap {
                $0.hasSameRuntime(as: candidate) ? $0.id : nil
            },
            loadingModel: lane?.runtime.engine.phase == .loading,
            busyModel: lane?.runtime.engine.phase == .generating,
            select: {
                if candidate.canLoadInChat { select(candidate) }
                else { pendingSelection = candidate }
            }, tryExternalEngine: library.externalEngineInstalled ? nil : { engineSetup = model },
            adapterInstalled: { refreshed in
                if refreshed.canLoadInChat { select(refreshed) }
                else { pendingSelection = refreshed }
            },
            load: {
                if selected?.id != candidate.id {
                    if candidate.canLoadInChat { select(candidate) }
                    else { pendingSelection = candidate }
                }
                loadSelected()
            },
            unload: lane.map { lane in { perform { try await lane.runtime.unload() } } },
            reclaimableBytes: lane?.runtime.engine.loadedModel.map { UInt64(max(0, $0.sizeBytes)) } ?? 0,
            loadedContext: lane?.runtime.engine.loadedModelContext)
    }

    private func select(_ model: DiscoveredModel) {
        actionError = nil
        do {
            if thread.comparisonEnabledStorage == true {
                try routing.selectComparisonSide(model, side: 0, for: thread, library: library)
            } else {
                try routing.select(model, use: model.externalEngine == nil ? proposedUse : .single,
                    for: thread, switchToChat: model.externalEngine != nil && model.externalEngine?.agent == nil)
            }
        }
        catch { actionError = error.localizedDescription; return }
        // A new chat starts with the model picked last, now and after a restart.
        library.rememberPick(model.id, selectingNow: routing.canChangeLibrarySelection)
        pendingSelection = nil
    }

    private func selectRuntime(for model: DiscoveredModel, external: Bool) {
        guard let expected = stamp else { return }
        perform {
            guard let native = library.models.first(where: { $0.id == model.id }) else {
                throw ChatModelRoutingError.unavailableModel
            }
            let selected = external ? try await library.prepareExternalFallback(for: native) : native
            try routing.validate(expected, thread: thread, library: library)
            if selected.externalEngine?.isAuthorized == false {
                loadAfterCodeConfirmation = false
                pendingCodeConfirmation = selected
            } else {
                select(selected)
            }
        }
    }

    private func loadSelected() {
        guard let selected else { return }
        if selected.externalEngine?.isAuthorized == false {
            loadAfterCodeConfirmation = true
            pendingCodeConfirmation = selected
            return
        }
        guard let stamp, let lane else { return }
        perform {
            try routing.validateLoading(stamp, thread: thread, library: library)
            // A model replacement is an explicit operation on this lane only.
            if let loaded = lane.runtime.engine.loadedModel, !loaded.hasSameRuntime(as: selected) {
                try await lane.runtime.unload()
                try routing.validate(stamp, thread: thread, library: library)
            }
            if lane.runtime.engine.loadedModel == nil {
                try await lane.runtime.load(selected, memoryConfirmation: ModelMemoryConfirmation.present)
            }
            try routing.validateLoaded(stamp, thread: thread, library: library)
        }
    }

    private func perform(_ operation: @escaping @MainActor () async throws -> Void) {
        guard !unavailable else { return }
        preparing = true
        actionError = nil
        Task { @MainActor in
            defer { preparing = false }
            do { try await operation() }
            catch { actionError = error.localizedDescription }
        }
    }
}

enum ModelPickerOrdering {
    typealias Groups = (available: [DiscoveredModel], awaitingUpdate: [DiscoveredModel], unsupported: [DiscoveredModel])

    static func groups(_ models: [DiscoveredModel]) -> Groups {
        let sorted = models.sorted {
            $0.name.localizedStandardCompare($1.name) == .orderedAscending
        }
        let unavailable = sorted.filter { !$0.isLoadable && $0.externalEngine == nil }
        func awaitsUpdate(_ model: DiscoveredModel) -> Bool {
            if case .awaitsRuntimeUpdate = ModelAvailabilityStatus(model: model) { return true }; return false
        }
        return (sorted.filter { $0.isLoadable || $0.externalEngine != nil },
                unavailable.filter(awaitsUpdate), unavailable.filter { !awaitsUpdate($0) })
    }
}

struct ModelPickerList<Row: View>: View {
    let models: [DiscoveredModel]
    let selectedID: String?
    let compact: Bool
    @ViewBuilder let row: (DiscoveredModel) -> Row
    @State private var showsAwaitingUpdate = false
    @State private var showsUnsupported = false

    var body: some View {
        let groups = ModelPickerOrdering.groups(models)
        ScrollViewReader { proxy in
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 0) {
                    if models.isEmpty {
                        LLMiniEmptyPanel(section: String(localized: "Models"),
                            title: String(localized: "No models found"),
                            explanation: String(localized: "Add a model folder in Model source settings."))
                    }
                    ForEach(groups.available) { model in row(model).id(model.id) }
                    if !groups.awaitingUpdate.isEmpty {
                        DisclosureGroup(isExpanded: $showsAwaitingUpdate) {
                            ForEach(groups.awaitingUpdate) { model in row(model).id(model.id) }
                        } label: {
                            Text("\(String(localized: "Available after an MLX update")) (\(groups.awaitingUpdate.count))")
                                .font(LLMiniType.caption).foregroundStyle(LLMiniUI.inkMuted)
                        }
                        .padding(.vertical, LLMiniUI.Space.sm)
                        .accessibilityIdentifier("model.awaitingUpdateGroup")
                    }
                    if !groups.unsupported.isEmpty {
                        DisclosureGroup(isExpanded: $showsUnsupported) {
                            ForEach(groups.unsupported) { model in row(model).id(model.id) }
                        } label: {
                            Text("\(String(localized: "Not supported")) (\(groups.unsupported.count))")
                                .font(LLMiniType.caption).foregroundStyle(LLMiniUI.inkMuted)
                        }
                        .padding(.vertical, LLMiniUI.Space.sm)
                        .accessibilityIdentifier("model.unsupportedGroup")
                    }
                }
            }
            .frame(height: compact ? ModelPickerRow.listHeight(count: groups.available.count
                + (groups.awaitingUpdate.isEmpty ? 0 : 1) + (groups.unsupported.isEmpty ? 0 : 1), compact: true) : nil)
            .frame(minHeight: compact ? nil : 150,
                   maxHeight: compact ? nil : ModelPickerRow.listHeight(count: models.count, compact: false))
            .onAppear { revealSelection(proxy, groups: groups) }
            .onChange(of: selectedID) { revealSelection(proxy, groups: groups) }
        }
    }

    private func revealSelection(_ proxy: ScrollViewProxy, groups: ModelPickerOrdering.Groups) {
        guard let selectedID else { return }
        if groups.awaitingUpdate.contains(where: { $0.id == selectedID }) { showsAwaitingUpdate = true }
        if groups.unsupported.contains(where: { $0.id == selectedID }) { showsUnsupported = true }
        // Wait for the popover and disclosure rows to receive their real geometry.
        Task { @MainActor in
            await Task.yield()
            proxy.scrollTo(selectedID, anchor: .center)
        }
    }
}

struct ModelPickerRow: View {
    let model: DiscoveredModel
    let isSelected: Bool
    /// One quiet list row for the composer popover; the library shows the
    /// memory fit and details as well.
    var compact = false
    var pinnedHeader = false
    var selectionOnly = false
    let isUnavailable: Bool
    var loadedModelID: String? = nil
    var loadingModel = false
    var busyModel = false
    let select: () -> Void
    /// Installation stays reachable before a compatible runtime is available.
    var tryExternalEngine: (() -> Void)?
    var adapterInstalled: ((DiscoveredModel) -> Void)? = nil
    /// The selected row loads itself; the loaded row unloads itself. Both sit
    /// where the eye already is instead of at the bottom of the list.
    var load: (() -> Void)? = nil
    var unload: (() -> Void)? = nil
    /// The weights of the model this list's engine has loaded now.
    var reclaimableBytes: UInt64 = 0
    /// The loaded model's real window; used on the row of `loadedModelID`.
    var loadedContext: LoadedModelContext? = nil
    @AppStorage(ModelMemoryPolicy.key) private var policySelection = ModelMemoryPolicy.balanced.rawValue
    @AppStorage(AppSettings.speculativeDecodingKey) private var speculativeDecoding = false
    @State private var hovering = false
    // A standalone row can also be rendered in diagnostics without a library.
    @Environment(ModelLibrary.self) private var library: ModelLibrary?
    @State private var showsAdapterSetup = false
    @State private var installedModel: DiscoveredModel?

    static func listHeight(count: Int, compact: Bool) -> CGFloat {
        compact ? min(260, max(84, CGFloat(count) * 52 + 32)) : min(420, max(120, CGFloat(count) * 96))
    }

    /// The row's note about the package's trained MTP head. The native Bonsai
    /// loader runs an admitted sidecar head whenever Speculative decoding is on.
    var speculativeDecodingNote: String? {
        guard let note = model.speculativeDecodingNote else { return nil }
        guard model.architecture == BonsaiNativeLoader.modelType,
              model.mtpCapability?.evidence == .declaredWithMatchingWeights else { return note }
        _ = speculativeDecoding
        return AppSettings.speculativeDecoding ? String(localized: "MTP head ready")
            : String(localized: "MTP head available when Speculative decoding is on.")
    }

    private var stateLabel: String {
        if isSelected && loadingModel { return String(localized: "Loading") }
        if model.id == loadedModelID { return pinnedHeader ? String(localized: "Loaded")
            : busyModel ? String(localized: "Busy") : String(localized: "Warm") }
        return String(localized: "Cold")
    }
    /// The same mark as beside the model name in the composer.
    private var stateMark: ModelStateMark {
        .resolve(isLoading: isSelected && loadingModel, isSelectedModelLoaded: model.id == loadedModelID,
                 isGenerating: busyModel)
    }
    private var sourceDisk: String {
        model.preparedMetadata.volumeName
    }
    private var memory: ModelLoadMemory.Request {
        ModelLoadMemory.fittedRequest(model: model,
            policy: ModelMemoryPolicy(rawValue: policySelection) ?? .balanced,
            used: ModelLoadMemory.usedExcluding(replacedWeights: reclaimableBytes))
    }
    /// One short warning word; the full explanation stays in the tooltip.
    private var warning: String? {
        if model.isDownloadIncomplete { return nil }
        if let chip = availability.chip { return chip }
        guard model.id != loadedModelID else { return nil }
        let status = memory
        if status.gpu?.fitsNoWindow == true { return String(localized: "Too big for this Mac's GPU") }
        guard status.needsConfirmation else { return nil }
        return status.exceedsPhysicalMemory
            ? String(localized: "Too big for this Mac") : String(localized: "Needs Load anyway")
    }
    var metadata: String {
        if model.isDownloadIncomplete { return model.supportLabel }
        return ([model.runtimeLabel] + [model.quantizationLabel].compactMap { $0 } + [model.sizeLabel])
            .joined(separator: " · ")
    }
    var availability: ModelAvailabilityStatus { ModelAvailabilityStatus(model: model) }
    private var loadable: Bool { availability.isLoadable }
    var selectedLoadAction: (() -> Void)? { isSelected && loadable ? load : nil }
    /// A memory verdict is a promise that the model can load.
    var showsMemoryFit: Bool { !compact && loadable }
    private var needsAdapter: Bool { availability == .requiresAdapter }
    private var adapterExplanation: String { ModelAvailabilityStatus.requiresAdapter.explanation ?? "" }

    @ViewBuilder
    private var trailingAction: some View {
        if selectionOnly {
            if isSelected { Image(systemName: "checkmark").foregroundStyle(LLMiniUI.accent) }
        } else if isSelected && loadingModel {
            ProgressView().controlSize(.small)
                .help(String(localized: "Loading"))
        } else if model.id == loadedModelID, let unload {
            Button("Unload", action: unload)
                .buttonStyle(ModelRowActionStyle(prominent: false))
                .disabled(isUnavailable)
                .accessibilityIdentifier("model.unload")
        } else if needsAdapter {
            Button("Install adapter…") { showsAdapterSetup = true }
                .buttonStyle(ModelRowActionStyle(prominent: true))
                .disabled(isUnavailable)
                .help(adapterExplanation)
                .accessibilityIdentifier("model.installAdapter")
        } else if let load = selectedLoadAction {
            Button("Load", action: load)
                .buttonStyle(ModelRowActionStyle(prominent: true))
                .disabled(isUnavailable)
                .help(String(localized: "The selected model also loads when you send."))
                .accessibilityIdentifier("model.load")
        } else if isSelected {
            Image(systemName: "checkmark")
                .font(.system(size: 12, weight: .semibold))
                .foregroundStyle(LLMiniUI.accent)
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: LLMiniUI.Space.xs) {
            HStack(spacing: 0) {
            Button(action: {
                if !pinnedHeader {
                    if needsAdapter && !selectionOnly { showsAdapterSetup = true }
                    else { select() }
                }
            }) {
                ModelPickerRowLabel(name: model.name, metadata: metadata, stateLabel: stateLabel, stateMark: stateMark,
                    nameEnabled: loadable || needsAdapter, pinnedHeader: pinnedHeader, compact: compact, warning: warning)
            }
            .buttonStyle(.plain)
            .disabled(isUnavailable || (!loadable && !needsAdapter))
            .accessibilityLabel(model.name)
            .accessibilityValue(isSelected
                ? String(localized: "Selected") : String(localized: "Not selected"))
            .accessibilityHint(availability.explanation ?? speculativeDecodingNote ?? (model.externalEngine != nil
                ? ModelUsagePresentation(model: model).modeSummary + " · External MLX" : ""))
                trailingAction
                    .padding(.trailing, LLMiniUI.Space.md)
            }
            .background(
                RoundedRectangle(cornerRadius: LLMiniUI.Radius.sm, style: .continuous)
                    .fill(isSelected ? LLMiniUI.accentSoft : (hovering ? LLMiniUI.field : Color.clear))
            )
            .onHover { hovering = $0 }

            if isSelected, loadable, !selectionOnly {
                ModelContextControl(model: model, reclaimableBytes: reclaimableBytes,
                                    loaded: model.id == loadedModelID ? loadedContext : nil)
                    .disabled(isUnavailable)
                    .padding(.horizontal, LLMiniUI.Space.md)
                    .padding(.bottom, LLMiniUI.Space.xs)
            }

            if !compact {
                VStack(alignment: .leading, spacing: LLMiniUI.Space.sm) {
                    if showsMemoryFit {
                        ModelFitRow(model: model, reclaimableBytes: reclaimableBytes)
                    }
                    HStack(spacing: LLMiniUI.Space.sm) {
                        Label(sourceDisk, systemImage: model.sourceURL.path.hasPrefix("/Volumes/")
                              ? "externaldrive" : "internaldrive")
                            .font(LLMiniType.caption)
                            .foregroundStyle(LLMiniUI.inkMuted)
                            .lineLimit(1)
                        Spacer(minLength: 0)
                        ModelUsageSummary(model: model)
                    }
                    if let reason = availability.explanation {
                        Text(reason)
                            .font(LLMiniType.caption)
                            .foregroundStyle(LLMiniUI.warn)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                    if let note = speculativeDecodingNote {
                        Text(verbatim: note)
                            .font(LLMiniType.caption)
                            .foregroundStyle(LLMiniUI.inkMuted)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                }
                .padding(.leading, LLMiniUI.Space.md + 7 + LLMiniUI.Space.md)
                .padding(.trailing, LLMiniUI.Space.md)
                .padding(.bottom, LLMiniUI.Space.md)
            }
            if !model.isLoadable && model.externalEngine == nil {
                if let tryExternalEngine, model.suggestsGGUFAlternative,
                   !model.incompatibilities.contains(where: {
                       if case .requiresCustomModelCode = $0,
                          case .unsupportedKey = model.preparedMetadata.loader { return true }
                       return false
                   }) {
                    Button("Install engine…", action: tryExternalEngine)
                        .buttonStyle(.plain)
                        .foregroundStyle(LLMiniUI.accent)
                        .font(LLMiniType.caption)
                        .disabled(isUnavailable)
                        .padding(.leading, LLMiniUI.Space.md + 7 + LLMiniUI.Space.md)
                        .padding(.bottom, LLMiniUI.Space.sm)
                        .accessibilityIdentifier("model.externalEngine")
                }
            }
        }
        .fixedSize(horizontal: false, vertical: true)
        .frame(maxWidth: .infinity, alignment: .leading)
        .overlay(alignment: .bottom) {
            if !compact { Rectangle().fill(LLMiniUI.line).frame(height: 1) }
        }
        .help([model.name, availability.explanation ?? (memory.needsConfirmation ? memory.explanation : nil),
               speculativeDecodingNote].compactMap { $0 }.joined(separator: "\n"))
        .sheet(isPresented: $showsAdapterSetup, onDismiss: {
            if let installedModel {
                if let adapterInstalled { adapterInstalled(installedModel) }
                else { library?.pick(installedModel.id) }
            }
            installedModel = nil
        }) {
            if let library {
                ExternalAdapterSettingsView(library: library, suggestedPackage: model.suggestedExternalAdapter,
                onInstalled: {
                    guard let refreshed = library.models.first(where: { $0.id == model.id }),
                          refreshed.externalEngine != nil else {
                        throw RuntimeCoordinator.LoadError.failed(String(localized:
                            "The adapter was installed, but this model is still unavailable. Rescan the model folder and check the adapter version."))
                    }
                    installedModel = refreshed
                    showsAdapterSetup = false
                })
            } else {
                Text("The runtime adapter installation folder is unavailable.").padding(20)
            }
        }
    }
}

struct RoutedModelLibrarySheet: View {
    let thread: ChatThread
    let routing: ChatModelRouting
    @Environment(\.dismiss) private var dismiss
    @State private var showsEvaluations = false
    @Environment(ModelLibrary.self) private var library
    @Environment(\.knowledgeApplication) private var knowledgeApplication
    @State private var showsKnowledge = false
    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text("Model for this conversation").font(LLMiniType.section)
            RoutedModelPickerContent(thread: thread, routing: routing, openKnowledge: { showsKnowledge = true })
            if let model = try? routing.model(for: thread, library: library) {
                Text(model.sourceURL.path).font(LLMiniType.monoSmall).textSelection(.enabled)
            }
            HStack {
                Button("Model evaluations") { showsEvaluations = true }
                Button("Rescan") { Task { await library.scan() } }.disabled(library.isScanning)
                Spacer()
                Button("Done") { dismiss() }.keyboardShortcut(.defaultAction)
            }
        }.padding(20).llminiSheetSize(width: 540, height: 640)
                .sheet(isPresented: $showsEvaluations) {
            if let stamp = try? routing.route(for: thread, library: library), let lane = try? routing.lane(for: stamp) {
                ModelEvaluationsView(runtime: lane.runtime)
            } else { ModelEvaluationsView() }
        }
        .sheet(isPresented: $showsKnowledge) {
            if let knowledgeApplication { KnowledgeSettingsView(thread: thread, application: knowledgeApplication, routing: routing) }
        }
    }
}

/// Conversation behavior has one entry point next to Agent/Computer access.
/// Storage and package lifecycle controls remain in their dedicated surfaces.
/// One composer selection owns the next send. App authority remains RAM-only;
/// changing an ordinary model does not implicitly change this selection.
enum ComposerWorkMode: String, CaseIterable, Identifiable {
    case chat, agent, computer, council, comparison, documents
    var id: String { rawValue }
    var titleKey: String {
        switch self {
        case .chat: "Chat"
        case .agent: "Agent"
        case .computer: "Computer"
        case .council: "Council"
        case .comparison: "Compare"
        case .documents: "Documents"
        }
    }
    var title: String { String(localized: String.LocalizationValue(titleKey)) }
    var symbol: String {
        switch self {
        case .chat: "bubble.left"
        case .agent: "hammer"
        case .computer: "display"
        case .council: "person.3.sequence"
        case .comparison: "rectangle.split.2x1"
        case .documents: "doc.text.magnifyingglass"
        }
    }
    var detailKey: String {
        switch self {
        case .chat: "Answer without tools."
        case .agent: "Work in a project folder."
        case .computer: "Read and control an allowed app."
        case .council: "Expert drafts, Critic reviews, Chair answers."
        case .comparison: "Compare answers from two local models."
        case .documents: "Ask about files in chosen folders."
        }
    }
    var detail: String { String(localized: String.LocalizationValue(detailKey)) }
    var modelUse: ChatModelChoice.Use {
        switch self {
        case .comparison: .single
        case .documents: .retrievalText
        default: .single
        }
    }
    @MainActor func validate(model: DiscoveredModel) throws {
        guard model.canLoadInChat else { throw ChatModelRoutingError.unavailableModel }
        if model.externalEngine != nil, self != .chat && self != .agent && self != .comparison {
            throw RuntimeCoordinator.LoadError.failed(ExternalAgentProtocol.projectOnly)
        }
        if self == .agent, !ModelUsagePresentation(model: model).supportsAgent {
            throw RuntimeCoordinator.LoadError.failed(String(localized: "Agent is unavailable for this model. Select Chat or choose a model with tool support."))
        }
        if self == .computer, !ModelUsagePresentation(model: model).modes.contains(.computer) {
            throw RuntimeCoordinator.LoadError.failed(String(localized: "Computer requires declared tools and the model's own protocol."))
        }
    }
    @MainActor func apply(to thread: ChatThread, model: DiscoveredModel?) {
        ProjectAccessPolicy.apply(self == .agent ? .askBeforeChanges : .chatOnly, to: thread)
        thread.agentMode = self == .agent
        thread.councilEnabled = self == .council
        thread.comparisonEnabledStorage = self == .comparison
        if self == .agent { AgentSamplingDefaults.applyIfNeeded(to: thread, model: model) }
        if model?.externalEngine != nil { thread.automaticLongTaskContinuation = false }
        thread.contextTokens = 0
    }
    /// "Computer · Safari" while a scheduled Computer task is at work in the
    /// chat; otherwise the chat's own mode.
    static func title(_ mode: Self, scheduledComputerApplication: String?) -> String {
        guard let application = scheduledComputerApplication, !application.isEmpty else { return mode.title }
        return Self.computer.title + " · " + application
    }
    @MainActor static func presentation(thread: ChatThread, runtime: RuntimeCoordinator, routing: ChatModelRouting?) -> Self {
        let identity = thread.runtimeDescriptor
        if runtime.computerApps.access(for: identity) != nil
            || routing?.owners.primary.runtime.computerApps.access(for: identity) != nil
            || routing?.owners.secondary.runtime.computerApps.access(for: identity) != nil { return .computer }
        if thread.comparisonEnabledStorage == true { return .comparison }
        switch routing?.presentationChoice(for: thread)?.use {
        case .concurrentText: return .comparison
        case .retrievalText: return .documents
        default: return thread.agentMode ? .agent : thread.councilEnabled ? .council : .chat
        }
    }
    @MainActor static func current(thread: ChatThread, runtime: RuntimeCoordinator, routing: ChatModelRouting?) -> Self {
#if DEBUG
        ConversationRenderProbe.record("mode.resolve")
#endif
        let identity = thread.runtimeDescriptor
        let hasApp = runtime.computerApps.access(for: identity) != nil
            || routing?.owners.primary.runtime.computerApps.access(for: identity) != nil
            || routing?.owners.secondary.runtime.computerApps.access(for: identity) != nil
        if hasApp { return .computer }
        if thread.comparisonEnabledStorage == true { return .comparison }
        switch (try? routing?.choice(for: thread))?.use {
        case .concurrentText: return .comparison
        case .retrievalText: return .documents
        // Legacy Agent+Council flags described an Agent run. Explicit
        // Council selection clears Agent atomically; never mislabel that legacy run.
        default: return thread.agentMode ? .agent : thread.councilEnabled ? .council : .chat
        }
    }
}

@MainActor
enum ComposerWorkModeSelection {
    static func select(_ mode: ComposerWorkMode, application: ComputerAppChoice? = nil,
                       thread: ChatThread, runtime: RuntimeCoordinator, store: ChatStore,
                       routing: ChatModelRouting?, library: ModelLibrary) throws {
        guard runtime.canStartMemorySave else { throw ChatModelRoutingError.busy }
        if application == nil, mode == .current(thread: thread, runtime: runtime, routing: routing),
           thread.agentMode == (mode == .agent), thread.councilEnabled == (mode == .council),
           mode == .agent || !thread.projectContextEnabled { return }
        var model = try routing == nil ? library.selectedModel : routing?.model(for: thread, library: library)
        if mode == .comparison,
           let left = try? ComparisonConfiguration.decode(thread.comparisonConfigurationData).left,
           let candidate = library.models.first(where: { $0.id == left.modelIdentifier && $0.packageFormat == left.format }) {
            let saved = left.prefersExternalEngine == true ? try candidate.selectingExternalFallback() : candidate
            if saved.canLoadInChat { model = saved }
        }
        if let model { try mode.validate(model: model) }
        if let routing {
            guard let model else { throw ChatModelRoutingError.unavailableModel }
            try routing.select(model, use: mode.modelUse, for: thread, composerMode: mode, application: application)
        } else if let binding = try ChatModelRoutingPolicy.savedComputerApp(for: mode,
            modelIdentifier: thread.modelChoiceData == nil ? model?.id : nil, in: thread) {
            _ = try store.modelChoice(for: thread)
            try ChatModelRoutingPolicy.restoreComputerApp(application, matching: binding, for: thread, using: runtime.computerApps)
        } else if mode == .computer {
            guard let application else { throw ComputerAppAccessError.unavailable }
            try ChatModeSettingsPersistence.allowApplication(application, for: thread, store: store,
                coordinator: runtime.computerApps, invalidateSession: {
                    runtime.computerUse.disarm(for: thread.runtimeDescriptor)
                    runtime.invalidateSession(for: thread.runtimeDescriptor)
                })
        } else {
            guard mode.modelUse == .single else { throw ChatModelRoutingError.unavailableModel }
            try ChatModeSettingsPersistence.changingProjectAccess(for: thread, store: store,
                coordinator: runtime.computerApps, invalidateSession: {
                    runtime.computerUse.disarm(for: thread.runtimeDescriptor)
                    runtime.invalidateSession(for: thread.runtimeDescriptor)
                }) {
                try store.updateChatSettings(thread, operation: mode == .agent ? "save primary work mode" : "save Council setting") {
                    mode.apply(to: $0, model: model)
                }
            }
        }
    }
}

/// Always visible, also while working: unavailable rows explain their reason.
struct ComposerModeControl: View {
    let thread: ChatThread
    let isGenerating: Bool
    var onChooseProject: (() -> Void)? = nil
    @Environment(RuntimeCoordinator.self) private var runtime
    @Environment(ChatStore.self) private var store
    @Environment(ModelLibrary.self) private var library
    @Environment(\.chatModelRouting) private var routing
    @Environment(\.knowledgeApplication) private var knowledgeApplication
    @Environment(\.knowledgeUnavailableReason) private var knowledgeUnavailableReason
    @Environment(\.modelComparisonUnavailableReason) private var comparisonUnavailableReason
    @Environment(\.scheduledTasks) private var scheduledTasks
    @Environment(\.focusComposer) private var focusComposer
    @State private var expanded = false
    @State private var showsComputer = false
    @State private var showsDocuments = false
    @State private var errorMessage: String?
    private var selected: ComposerWorkMode { .presentation(thread: thread, runtime: runtime, routing: routing) }
    /// What the control reads. A scheduled Computer task that waits, runs or
    /// is paused in this chat works in its own app, whatever the chat's mode.
    private var title: String {
        ComposerWorkMode.title(selected, scheduledComputerApplication: scheduledTasks?.activeComputerApplicationName(in: thread))
    }
    private var model: DiscoveredModel? {
        routing == nil ? library.selectedModel : routing?.presentationModel(for: thread, library: library)
    }
    private var commonReason: String? {
        if isGenerating || !runtime.canStartMemorySave { return String(localized: "Stop the task to change this.") }
        if model == nil { return String(localized: "Choose a model, then write a message.") }
        return nil
    }
    private func reason(_ mode: ComposerWorkMode) -> String? {
        guard let model else { return nil }
        do { try mode.validate(model: model) } catch { return error.localizedDescription }
        if routing == nil {
            do {
                _ = try ChatModelRoutingPolicy.savedComputerApp(for: mode,
                    modelIdentifier: thread.modelChoiceData == nil ? model.id : nil, in: thread)
            } catch { return error.localizedDescription }
        }
        if mode == .comparison || mode == .documents {
            guard routing != nil else { return mode == .comparison ? comparisonUnavailableReason ?? ChatModelRoutingError.unavailableModel.localizedDescription : knowledgeUnavailableReason ?? ChatModelRoutingError.knowledgeNeedsSetup.localizedDescription }
            if mode == .documents, knowledgeApplication == nil, !ChatModelRoutingPolicy.hasBlockingSavedTask(in: thread) {
                return knowledgeUnavailableReason ?? ChatModelRoutingError.knowledgeNeedsSetup.localizedDescription
            }
        }
        if let routing {
            do {
                if let knowledgeApplication { try knowledgeApplication.validateComposerSelection(mode, model: model, for: thread) }
                else { try routing.validateComposerSelection(mode, model: model, for: thread) }
            }
            catch { return error.localizedDescription }
        }
        return nil
    }
    var body: some View {
        Button { expanded.toggle() } label: {
            ComposerModeLabel(title: title, symbol: selected.symbol, agent: selected == .agent)
        }
        .buttonStyle(.plain)
        .accessibilityIdentifier("composer.mode")
        .accessibilityLabel(title)
        .conversationGeometrySurface("composer-mode")
        .popover(isPresented: $expanded, arrowEdge: .top) { menuContent }
        // An app allowed or the sheet closed: the next keystroke is the message.
        .sheet(isPresented: $showsComputer, onDismiss: { focusComposer?() }) {
            ComputerAppAccessPanel(thread: thread)
                .environment(routing?.owners.primary.runtime ?? runtime)
        }
        .sheet(isPresented: $showsDocuments, onDismiss: { focusComposer?() }) {
            if let routing, let knowledgeApplication {
                KnowledgeSettingsView(thread: thread, application: knowledgeApplication, routing: routing, chooseSourceOnAppear: true)
            }
        }

    }
    var menuContent: some View {
        VStack(alignment: .leading, spacing: 4) {
            if let commonReason { Text(commonReason).font(LLMiniType.caption).foregroundStyle(LLMiniUI.textSecondary).padding(8).fixedSize(horizontal: false, vertical: true).conversationGeometrySurface("composer-mode-unavailable") }
            ForEach(ComposerWorkMode.allCases) { mode in
                let unavailable = reason(mode)
                VStack(alignment: .leading, spacing: 0) {
                    Button { select(mode) } label: {
                        ComposerModeRowLabel(title: mode.title, detail: mode.detail, symbol: mode.symbol, selected: selected == mode)
                    }
                    .buttonStyle(.plain).disabled(commonReason != nil || unavailable != nil)
                    .accessibilityIdentifier("composer.mode." + mode.rawValue)
                    .conversationGeometrySurface("composer-mode-" + mode.rawValue)
                    if let unavailable {
                        // The explanation stays legible outside the disabled
                        // button's dimming. It is visible without hovering.
                        Text(unavailable).font(LLMiniType.caption).foregroundStyle(LLMiniUI.textSecondary)
                            .fixedSize(horizontal: false, vertical: true).padding(.leading, 38).padding(.bottom, 8)
                            .conversationGeometrySurface("composer-mode-reason-" + mode.rawValue)
                    }
                }
            }
            if let errorMessage { Text(errorMessage).font(LLMiniType.caption).foregroundStyle(LLMiniUI.critical).padding(8).fixedSize(horizontal: false, vertical: true) }
        }.padding(8).llminiPopoverWidth(400).background(LLMiniUI.raised)
    }
    private func select(_ mode: ComposerWorkMode) {
        guard commonReason == nil, reason(mode) == nil else { return }
        // Restoring a saved grant needs no change to the current model runtime.
        if mode == .computer, ChatModelRoutingPolicy.hasBlockingSavedTask(in: thread) {
            finishSelection(mode)
            return
        }
        guard mode.modelUse == .single, let knowledgeApplication,
              knowledgeApplication.canPrepareForOrdinaryConversation else {
            do {
                if mode != .computer {
                    try ComposerWorkModeSelection.select(mode, thread: thread, runtime: runtime, store: store, routing: routing, library: library)
                }
                finishSelection(mode)
            } catch { errorMessage = error.localizedDescription }
            return
        }
        Task { @MainActor in
            do {
                if mode == .computer {
                    try await knowledgeApplication.prepareForOrdinaryConversation()
                    try Task.checkCancellation()
                } else {
                    try await knowledgeApplication.selectComposerMode(mode, for: thread, runtime: runtime)
                }
                finishSelection(mode)
            } catch { errorMessage = error.localizedDescription }
        }
    }
    private func finishSelection(_ mode: ComposerWorkMode) {
        errorMessage = nil; expanded = false
        if mode == .computer { showsComputer = true }
        if mode == .agent, ProjectFolderSelection.validatedPath(thread.projectPath) == nil,
           !runtime.mcpProjectSettings.registry.hasSelection(chat: thread.id, projectPath: thread.projectPath) {
            if let onChooseProject { onChooseProject() }
            else { routing?.pendingProjectChoosers.insert(thread.runtimeDescriptor.identity) }
            return
        }
        if mode == .documents { showsDocuments = true }
        // Computer and Documents ask when their sheet closes.
        else if mode != .computer { focusComposer?() }
    }
}

/// Load / Unload inside a model row: a small capsule, filled only for Load.
struct ModelRowActionStyle: ButtonStyle {
    let prominent: Bool
    @Environment(\.isEnabled) private var isEnabled
    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(LLMiniType.caption.weight(.medium))
            .foregroundStyle(prominent ? LLMiniUI.onAccent : LLMiniUI.ink)
            .padding(.horizontal, LLMiniUI.Space.md)
            .frame(height: 24)
            .background(Capsule().fill(prominent ? LLMiniUI.accent : LLMiniUI.control))
            .opacity(isEnabled ? (configuration.isPressed ? 0.75 : 1) : 0.45)
            .contentShape(Capsule())
    }
}


/// The composer's mode control: the mode's name as plain text, the same in
/// every mode. The symbol and the Agent tint belong to the menu's rows.
struct ComposerModeLabel: View {
    let title: String, symbol: String
    let agent: Bool
    var body: some View {
        ComposerTextControlLabel(title: title)
    }
}


struct ComposerModeRowLabel: View {
    let title: String, detail: String, symbol: String
    let selected: Bool
    var body: some View {
        HStack(alignment: .top, spacing: 10) {
            Image(systemName: symbol).frame(width: 20).padding(.top, 2)
            VStack(alignment: .leading, spacing: 3) {
                Text(title).font(LLMiniType.control)
                if !detail.isEmpty { Text(detail).font(LLMiniType.caption).foregroundStyle(LLMiniUI.textSecondary).lineLimit(1) }
            }
            Spacer(minLength: 0)
            if selected { Image(systemName: "checkmark").foregroundStyle(LLMiniUI.accent) }
        }.padding(8).frame(maxWidth: .infinity, alignment: .leading).contentShape(Rectangle())
    }
}


struct ModelPickerRowLabel: View {
    let name: String, metadata: String, stateLabel: String
    /// Cold, Warm and Busy: the same circle as beside the model's name in the composer.
    let stateMark: ModelStateMark
    let nameEnabled: Bool, pinnedHeader: Bool, compact: Bool
    let warning: String?
    private var stateColor: Color { LLMiniUI.inkMuted }
    var body: some View {
        HStack(alignment: .center, spacing: LLMiniUI.Space.md) {
            RunMarkGlyph(glyph: stateMark.glyph, tone: stateMark.tone, pulses: stateMark == .busy, role: .model)
                .frame(width: RunMarkGlyphView.side, height: RunMarkGlyphView.side)
                .help(stateLabel)
                .accessibilityElement(children: .ignore)
                .accessibilityLabel(stateLabel)
            VStack(alignment: .leading, spacing: 2) {
                Text(name)
                    .font(LLMiniType.control)
                    .foregroundStyle(nameEnabled ? LLMiniUI.ink : LLMiniUI.inkMuted)
                    .lineLimit(1)
                    .truncationMode(.middle)
                    .help(name)
                HStack(spacing: LLMiniUI.Space.sm) {
                    if pinnedHeader { Text(stateLabel).foregroundStyle(stateColor) }
                    Text(verbatim: metadata)
                        .foregroundStyle(LLMiniUI.inkMuted)
                    if compact, let warning {
                        Text(verbatim: warning)
                            .foregroundStyle(LLMiniUI.warn)
                    }
                }
                .font(LLMiniType.caption)
                .lineLimit(1)
            }
            Spacer(minLength: LLMiniUI.Space.sm)
        }
        .padding(.leading, LLMiniUI.Space.md)
        .frame(minHeight: 48)
        .frame(maxWidth: .infinity, alignment: .leading)
        .contentShape(Rectangle())
    }
}
