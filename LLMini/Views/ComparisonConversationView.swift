import SwiftUI
import AppKit

/// One question and one history belong to an explicit pair. Residency is always
/// sequential unless a future path can supply a certified simultaneous budget.
struct ComparisonConversationView: View {
    let thread: ChatThread
    let controller: ChatController
    @Environment(RuntimeCoordinator.self) private var runtime
    @Environment(ModelLibrary.self) private var library
    @Environment(\.chatModelRouting) private var routing
    @Environment(\.shortComposerPane) private var shortPane
    @State private var error: String?
    @State private var showsSettings = false
    @State private var traceRecord: AgentRunRecord?
    private var busy: Bool { controller.isGenerating || runtime.runtimeOperationActive }
    private var pair: ComparisonConfiguration? { try? ComparisonConfiguration.decode(thread.comparisonConfigurationData) }
    private var ready: Bool { (try? pair?.models(in: library))?.count == 2 }
    var body: some View {
        VStack(spacing: 0) {
            if !shortPane { heading }
            ScrollViewReader { proxy in
                ScrollView {
                    if shortPane { heading }
                    LazyVStack(alignment: .leading, spacing: 22) {
                        let turns = ConversationTimeline.turns(from: thread.sortedMessages, runRecords: thread.runRecords)
                        let recordsByTurn = Dictionary(grouping: thread.runRecords.filter {
                            $0.parentRunIdentifier == nil && $0.kind != "chat"
                        }, by: { ConversationTurnRunOwnership.owner(of: $0, in: turns) })
                        ForEach(turns) { turn in
                            let records = recordsByTurn[turn.id] ?? []
                            ForEach(turn.items) { item in
                                if ComparisonTranscriptPresentation.shows(item.message, records: records)
                                    && CouncilTranscriptPresentation.shows(item.message, records: records, messages: turn.items.map(\.message)) {
                                    MessageView(message: item.message, computerApps: runtime.computerApps, toolGroup: item.toolMessages,
                                        reasoningGroup: item.reasoningMessages, assistantPresentation: item.assistantPresentation)
                                }
                                if item.message.isUser {
                                    ForEach(records) { record in
                                        if record.kind == "comparison" {
                                            ComparisonTurnView(record: record,
                                                onStopSide: controller.isActive(thread: thread) && controller.activeRunReference?.id == record.id ? { side in
                                                    _ = controller.stopComparisonSide(thread: thread, recordID: record.id, side: side,
                                                        expectedRunID: controller.runControlID(for: thread), using: runtime)
                                                } : nil)
                                        }
                                        else if record.runtimeState?.councilFlowStorage != nil { CouncilStagesView(record: record) }
                                        else if record.runtimeState != nil { AgentTurnPlanDetails(record: record) { traceRecord = record } }
                                    }
                                }
                            }
                            ForEach(records.filter { $0.kind != "comparison" && $0.runtimeState?.councilConfiguration == nil
                                && AgentRunSummary.isFinished($0.status) }) { record in
                                AgentRunSummaryCard(summary: AgentRunSummary(record: record,
                                    checkpoints: thread.fileCheckpoints, messages: thread.messages))
                            }
                        }
                        Color.clear.frame(height: 1).id("comparison-bottom")
                    }.padding(24).frame(maxWidth: .infinity, alignment: .leading)
                    if shortPane { errorNotice }
                }
                .onChange(of: thread.messages.count) { proxy.scrollTo("comparison-bottom", anchor: .bottom) }
            }
            if !shortPane { errorNotice }
            PromptField(isGenerating: controller.isActive(thread: thread), isModelLoaded: false,
                isInputEnabled: !busy, disabledPlaceholder: String(localized: "Choose a model, then write a message."),
                supportsImages: false, supportsVideo: false, attachmentsEnabled: false,
                maximumPromptBytes: ChatContentPolicy.maxUserPromptBytes, queuedTurns: [],
                onSend: { _, _, _, _ in false }, onQueue: { _, _, _, _, _, _ in false },
                onRemoveQueuedTurn: { _ in }, onStop: {
                    _ = controller.stop(thread: thread, expectedRunID: controller.runControlID(for: thread), using: runtime)
                }, draft: library.composerDraft(for: thread.id), selectedModelAvailable: ready,
                onPrepareAndSend: { prompt, images, videos, docs, stillCurrent in
                    guard images.isEmpty, videos.isEmpty, docs.isEmpty, stillCurrent(), let routing else { return false }
                    do {
                        let accepted = try routing.startComparison(prompt: prompt, in: thread, library: library)
                        if accepted { error = nil }
                        return accepted
                    } catch { self.error = error.localizedDescription; throw error }
                }, leadingControls: AnyView(ComposerModeControl(thread: thread, isGenerating: busy)),
                trailingControls: AnyView(HStack(spacing: 12) {
                    ReasoningMenuContent(thread: thread, isGenerating: busy,
                        model: (try? pair?.models(in: library))?.first, allowsUnloadedControls: true)
                    Button { showsSettings = true } label: { Image(systemName: "slider.horizontal.3") }
                        .buttonStyle(.plain).disabled(busy).help(String(localized: "Chat settings"))
                        .accessibilityLabel(String(localized: "Chat settings"))
                }.conversationGeometrySurface("composer-comparison-controls")),
                attachmentsUnavailableReason: String(localized: "Compare supports text only. Remove the attachments or use Chat."))
                .padding(shortPane ? 12 : 24)
                .layoutPriority(shortPane ? 1 : 0)
        }.background(LLMiniUI.canvas)
        .accessibilityIdentifier("comparison-conversation")
        .popover(isPresented: $showsSettings) {
            ChatSettingsView(thread: thread, isGenerating: busy, onOpenAppSettings: nil)
        }
        .sheet(item: $traceRecord) {
            AgentTraceViewer(record: $0, runtime: runtime)
                .closesForQuitRequest { traceRecord = nil }
        }
        .task(id: thread.comparisonConfigurationData) {
            let choices = [pair?.left, pair?.right].compactMap { $0 }.filter { $0.prefersExternalEngine == true }
            guard !choices.isEmpty else { return }
            // Persisted preferences request discovery for either side, never
            // renewed consent. Each package still requires an explicit Allow.
            for choice in choices { library.requestExternalFallback(for: choice.modelIdentifier) }
            await library.refreshExternalEngine()
        }
    }

    @ViewBuilder
    private var heading: some View {
        HStack(alignment: .top, spacing: 20) {
            ComparisonModelPicker(thread: thread, side: 0, disabled: busy)
            ComparisonModelPicker(thread: thread, side: 1, disabled: busy)
        }.padding(.horizontal, 24).padding(.top, 16)
        Text("Models answer one after another.").font(LLMiniType.caption).foregroundStyle(LLMiniUI.textSecondary)
            .frame(maxWidth: .infinity, alignment: .leading).padding(.horizontal, 24).padding(.vertical, 10)
        Divider()
    }

    @ViewBuilder
    private var errorNotice: some View {
        if let error = error ?? controller.agentPersistenceWarning {
            Text(error).font(LLMiniType.caption).foregroundStyle(LLMiniUI.critical)
                .textSelection(.enabled).padding(.horizontal, 24)
        }
    }

}

struct ComparisonTurnView: View {
    let record: AgentRunRecord
    var onStopSide: ((Int) -> Void)? = nil
    @Environment(\.copyTranscriptText) private var copyTranscriptText
    var body: some View {
        if let flow = record.comparisonState, flow.isValid {
            VStack(alignment: .leading, spacing: 10) {
                HStack(alignment: .top, spacing: 24) {
                    ForEach(flow.sides) { side in
                        VStack(alignment: .leading, spacing: 10) {
                            HStack(alignment: .firstTextBaseline) {
                                Text((side.id == 0 ? "A" : "B") + " · " + side.modelName).font(LLMiniType.control)
                                Spacer(minLength: 4)
                                Text(status(side)).font(LLMiniType.caption).foregroundStyle(LLMiniUI.textSecondary)
                            }
                            if record.status == .running, [.loading, .running].contains(side.status), let onStopSide {
                                Button("Stop this answer") { onStopSide(side.id) }
                                    .buttonStyle(.plain).font(LLMiniType.caption)
                                    .accessibilityIdentifier("comparison-stop-\(side.id)")
                                    .conversationGeometrySurface("comparison-stop-\(side.id)")
                            }
                            if !side.reasoning.isEmpty {
                                DisclosureGroup("Reasoning") { ReasoningMarkdownDetail(text: side.reasoning) }
                                    .font(LLMiniType.caption).foregroundStyle(LLMiniUI.textSecondary)
                            }
                            if !side.answer.isEmpty { MarkdownText(text: side.answer) }
                            if let error = side.error {
                                Text(error).font(LLMiniType.caption).foregroundStyle(LLMiniUI.critical).textSelection(.enabled)
                            }
                            if !side.answer.isEmpty {
                                Button {
                                    copyTranscriptText(side.answer)
                                } label: { Image(systemName: "doc.on.doc") }
                                    .buttonStyle(.plain).help(String(localized: "Copy"))
                                    .accessibilityLabel(String(localized: "Copy"))
                                    .conversationGeometrySurface("comparison-copy-\(side.id)")
                            }
                        }.frame(maxWidth: .infinity, alignment: .topLeading)
                            .conversationGeometrySurface("comparison-side-\(side.id)")
                    }
                }
                if let error = flow.fatalError {
                    Text(error).font(LLMiniType.caption).foregroundStyle(LLMiniUI.critical).textSelection(.enabled)
                }
            }
        } else {
            Text("This saved comparison is unavailable. Its messages are preserved.")
                .foregroundStyle(LLMiniUI.critical).font(LLMiniType.caption)
        }
    }
    private func status(_ side: ComparisonFlowState.Side) -> String {
        // A terminated host can leave an in-flight receipt. Do not present it
        // as a live producer after reopening the saved chat.
        if [.loading, .running].contains(side.status), record.status != .running {
            return String(localized: "Stopped")
        }
        switch side.status {
        case .waiting: return record.status == .running ? String(localized: "Waiting") : String(localized: "Not started")
        case .loading: return String(localized: "Loading…")
        case .running: return side.phase.title
        case .completed: return String(localized: "Completed")
        case .incomplete: return String(localized: "Incomplete")
        case .interrupted: return String(localized: "Stopped")
        case .failed: return String(localized: "Failed")
        }
    }
}

private struct ComparisonModelPicker: View {
    let thread: ChatThread
    let side: Int
    let disabled: Bool
    @Environment(ModelLibrary.self) private var library
    @Environment(\.chatModelRouting) private var routing
    @State private var expanded = false
    @State private var error: String?
    @State private var pendingCode: DiscoveredModel?
    @State private var preparing = false
    @State private var showsAdapters = false
    private var pair: ComparisonConfiguration? { try? ComparisonConfiguration.decode(thread.comparisonConfigurationData) }
    private var choice: ChatModelChoice? { side == 0 ? pair?.left : pair?.right }
    private var model: DiscoveredModel? {
        guard let choice, let model = library.models.first(where: { $0.id == choice.modelIdentifier }) else { return nil }
        return choice.prefersExternalEngine == true ? try? model.selectingExternalFallback() : model
    }
    var body: some View {
        VStack(alignment: .leading, spacing: 5) {
            Text(side == 0 ? String(localized: "Model A") : String(localized: "Model B"))
                .font(LLMiniType.caption).foregroundStyle(LLMiniUI.textSecondary)
            Button { expanded.toggle() } label: {
                ComparisonPickerLabel(modelName: model?.name ?? String(localized: "Choose a model"))
            }.buttonStyle(.plain).disabled(disabled || preparing)
                .accessibilityIdentifier("comparison-picker-\(side)")
                .conversationGeometrySurface("comparison-picker-\(side)")
                .popover(isPresented: $expanded) {
                    VStack(alignment: .leading, spacing: 12) {
                        ModelPickerList(models: library.models, selectedID: model?.id, compact: true) { row in
                            let candidate = model?.id == row.id ? (model ?? row) : row
                            ModelPickerRow(model: candidate, isSelected: candidate.id == model?.id, compact: true,
                                selectionOnly: true, isUnavailable: disabled || preparing,
                                loadedModelID: nil, loadingModel: false, busyModel: false,
                                select: { choose(candidate) }, tryExternalEngine: nil,
                                adapterInstalled: { choose($0) }, load: { choose(candidate) }, unload: nil, reclaimableBytes: 0)
                                .conversationGeometrySurface("comparison-model-\(side)")
                        }
                        if let model, library.offersExternalFallback(for: model) {
                            Toggle("External MLX engine", isOn: Binding(get: { model.externalEngine != nil }, set: { value in
                                prepareFallback(model, external: value)
                            })).disabled(disabled || preparing)
                        }
                        Button("Runtime adapters…") { showsAdapters = true }.disabled(disabled || preparing)
                        if let error { Text(error).font(LLMiniType.caption).foregroundStyle(LLMiniUI.critical).textSelection(.enabled) }
                    }.padding(16).frame(width: 440, height: 520)
                }
        }.frame(maxWidth: .infinity, alignment: .leading)
            .sheet(isPresented: $showsAdapters) { ExternalAdapterSettingsView(library: library) }
            .confirmationDialog("Run this package's own code file \(pendingCode?.externalEngine?.customCodeFile ?? "")",
                isPresented: Binding(get: { pendingCode != nil }, set: { if !$0 { pendingCode = nil } }),
                titleVisibility: .visible, presenting: pendingCode) { candidate in
                    Button("Allow") {
                        do { choose(try library.confirmExternalCode(for: candidate)) }
                        catch { self.error = error.localizedDescription }
                        pendingCode = nil
                    }
                    Button("Cancel", role: .cancel) { pendingCode = nil }
                } message: { candidate in Text(verbatim: "\(candidate.name)\n\(candidate.sourceURL.path)") }
    }
    private func choose(_ candidate: DiscoveredModel) {
        guard !disabled, !preparing else { return }
        if candidate.externalEngine?.isAuthorized == false { pendingCode = candidate; return }
        do {
            guard let routing else { throw ChatModelRoutingError.unavailableModel }
            try routing.selectComparisonSide(candidate, side: side, for: thread, library: library)
            error = nil; expanded = false
        } catch { self.error = error.localizedDescription }
    }
    private func prepareFallback(_ model: DiscoveredModel, external: Bool) {
        guard !disabled, !preparing, let routing,
              let stamp = try? routing.route(for: thread, library: library) else { return }
        let expected = pair?.revision
        preparing = true
        Task { @MainActor in
            defer { preparing = false }
            do {
                guard let native = library.models.first(where: { $0.id == model.id }) else { throw ChatModelRoutingError.unavailableModel }
                let candidate = external ? try await library.prepareExternalFallback(for: native) : native
                try routing.validate(stamp, thread: thread, library: library)
                guard pair?.revision == expected else { throw ChatModelRoutingError.staleRoute }
                // choosing runs after preparation's busy state has ended.
                preparing = false
                choose(candidate)
            } catch { self.error = error.localizedDescription }
        }
    }
}

/// Stored pair results retain their presentation when the next-send mode changes.
enum ComparisonTranscriptPresentation {
    @MainActor static func shows(_ message: StoredMessage, records: [AgentRunRecord]) -> Bool {
        message.isUser || !records.contains { $0.kind == "comparison"
            && $0.id.uuidString.lowercased() == message.toolRunIdentifier }
    }
}


struct ComparisonPickerLabel: View {
    let modelName: String
    var body: some View {
        HStack { Text(modelName); Spacer(); Image(systemName: "chevron.down").font(.caption) }
            .font(LLMiniType.control).padding(10).background(LLMiniUI.subtleFill, in: RoundedRectangle(cornerRadius: 8))
    }
}
