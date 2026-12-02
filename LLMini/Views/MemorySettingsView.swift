import SwiftUI
import SwiftData
import AppKit

private extension PersistentMemoryKind {
    var settingsTitle: String {
        switch self {
        case .agentInstructions: String(localized: "Agent instructions")
        case .userMemory: String(localized: "Personal session memory")
        case .projectMemory: String(localized: "Project memory (AGENTS.md)")
        }
    }

    var settingsUsageDescription: String {
        switch self {
        case .agentInstructions:
            String(localized: "Applied in Agent mode for this app session only.")
        case .userMemory:
            String(localized: "Shared across chats in memory until LLMmini quits.")
        case .projectMemory:
            String(localized: "Progress saved in the project survives new chats and app restarts.")
        }
    }
}

struct MemorySettingsView: View {
    @Environment(RuntimeCoordinator.self) private var runtime
    @Environment(ChatStore.self) private var chatStore
    @Environment(\.dismiss) private var dismiss

    @Bindable var thread: ChatThread
    let controller: ChatController

    @State private var selectedKind: PersistentMemoryKind = .userMemory
    @State private var documents: [PersistentMemoryKind: PersistentMemoryDocument] = [:]
    @State private var drafts: [PersistentMemoryKind: String] = [:]
    @State private var loadedProjectPath: String?
    @State private var projectFileExists = false
    /// The shown progress is the block an older build left in AGENTS.md.
    @State private var projectProgressIsInAgentsFile = false
    @State private var loadGeneration = 0
    @State private var activeLoadKey: LoadKey?
    @State private var pendingSave: SaveRequest?
    @State private var isLoading = false
    @State private var isSaving = false
    @State private var errorMessage: String?
    @State private var warningMessage: String?
    @State private var statusMessage: String?
    @State private var confirmsDiscard = false
    @State private var showsFacts = false
    @State private var pendingDiscardAction: DiscardAction?

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            LLMiniSheetHeader(title: String(localized: "Session memory"), scope: thread.displayTitle)

            usageToggles

            VStack(alignment: .leading, spacing: 12) {
            LLMiniSegmentedControl(
                selection: $selectedKind,
                items: availableMemoryKinds.map {
                    .init(value: $0, title: memoryLabel($0))
                }
            )
            .accessibilityLabel("Memory file")
            .disabled(isLoading || hasPendingMutation)

            VStack(alignment: .leading, spacing: 8) {
                HStack(alignment: .firstTextBaseline) {
                    VStack(alignment: .leading, spacing: 3) {
                        Text(selectedKind.settingsTitle)
                            .font(LLMiniType.section)
                        Text(selectedKind.settingsUsageDescription)
                            .font(LLMiniType.caption)
                            .foregroundStyle(LLMiniUI.textSecondary)
                    }
                    Spacer()
                    Text("\(draft.utf8.count.formatted()) / \(selectedDocumentByteLimit.formatted()) bytes")
                        .font(LLMiniType.metric)
                        .foregroundStyle(isOversized ? LLMiniUI.critical : LLMiniUI.textTertiary)
                }

                if selectedKind == .projectMemory {
                    ScrollView {
                        Text(verbatim: draft)
                            .font(LLMiniType.monoSmall)
                            .textSelection(.enabled)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .padding(8)
                    }
                    .scrollIndicators(.never)
                    .background(
                        RoundedRectangle(cornerRadius: LLMiniUI.Radius.md)
                            .fill(LLMiniUI.surfaceRaised)
                            .strokeBorder(LLMiniUI.divider)
                    )
                    .accessibilityIdentifier("memory.projectProgress")
                    Button("Open AGENTS.md", action: openProjectAgents)
                        .controlSize(.small)
                        .disabled(isLoading || !projectFileExists)
                } else {
                    TextEditor(text: draftBinding)
                        .font(LLMiniType.monoSmall)
                        .scrollIndicators(.never)
                        .scrollContentBackground(.hidden)
                        .padding(8)
                        .background(
                            RoundedRectangle(cornerRadius: LLMiniUI.Radius.md)
                                .fill(LLMiniUI.surfaceRaised)
                                .strokeBorder(LLMiniUI.divider)
                        )
                        .disabled(isLoading || isSaving || !canEditSelectedDocument)
                }

                if draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
                   !isLoading {
                    VStack(alignment: .leading, spacing: 6) {
                        Label(emptyMemoryExplanation, systemImage: "info.circle")
                            .font(LLMiniType.caption)
                            .foregroundStyle(LLMiniUI.textSecondary)
                        if selectedKind != .projectMemory {
                            Button("Insert starter template") {
                                drafts[selectedKind] = starterTemplate
                                errorMessage = nil
                                warningMessage = nil
                                statusMessage = nil
                            }
                            .controlSize(.small)
                            .disabled(!canEditSelectedDocument)
                        }
                    }
                }

                Text(storageDescription)
                    .font(LLMiniType.caption)
                    .foregroundStyle(LLMiniUI.textSecondary)
            }
            .frame(maxHeight: .infinity)

            if selectedKind != .projectMemory && controller.isGenerating {
                Label(
                    "Stop the current response before saving memory.",
                    systemImage: "pause.circle"
                )
                .font(LLMiniType.caption)
                .foregroundStyle(LLMiniUI.warning)
            } else if selectedKind != .projectMemory && !isSaving && !runtime.canStartMemorySave {
                Label(
                    "Wait for the current model operation before saving memory.",
                    systemImage: "hourglass"
                )
                .font(LLMiniType.caption)
                .foregroundStyle(LLMiniUI.warning)
            }
            if let errorMessage {
                Label(errorMessage, systemImage: "exclamationmark.triangle.fill")
                    .font(LLMiniType.caption)
                    .foregroundStyle(LLMiniUI.critical)
                    .textSelection(.enabled)
            } else if let warningMessage {
                Label(warningMessage, systemImage: "exclamationmark.triangle.fill")
                    .font(LLMiniType.caption)
                    .foregroundStyle(LLMiniUI.warning)
                    .textSelection(.enabled)
            } else if let statusMessage {
                Label(statusMessage, systemImage: "checkmark.circle.fill")
                    .font(LLMiniType.caption)
                    .foregroundStyle(LLMiniUI.success)
            }

            }
            .padding(.horizontal, 16)
            .padding(.vertical, 12)

            LLMiniSheetFooter(
                note: selectedKind == .projectMemory
                    ? String(localized: "AGENTS.md is a persistent project file.")
                    : String(localized: "Instructions and personal notes are cleared on quit.")
            ) {
                HStack(spacing: 8) {
                    if isLoading || isSaving {
                        ProgressView().controlSize(.small)
                    }
                    LLMiniSecondaryButton(title: String(localized: "Facts")) { showsFacts = true }
                        .help("Open saved facts")
                        .disabled(hasPendingMutation || hasUnsavedChanges)
                    LLMiniSecondaryButton(title: selectedKind == .projectMemory
                        ? String(localized: "Refresh") : String(localized: "Revert")) { requestReload() }
                        .llminiUnavailable(isLoading || hasPendingMutation)
                        .disabled(isLoading || hasPendingMutation)
                    if selectedKind != .projectMemory {
                        LLMiniSecondaryButton(title: String(localized: "Save")) { requestSave() }
                            .llminiUnavailable(!canSave)
                            .disabled(!canSave)
                            .keyboardShortcut("s", modifiers: .command)
                    }
                    LLMiniPrimaryButton(title: String(localized: "Done")) { requestDismiss() }
                        .keyboardShortcut(.cancelAction)
                        .llminiUnavailable(hasPendingMutation)
                        .disabled(hasPendingMutation)
                }
            }
        }
        .frame(width: LLMiniSheet.width, height: 620)
        .background(LLMiniUI.surfaceBase)
        .task(id: loadKey) {
            await loadSelectedDocument(for: loadKey)
        }
        .onChange(of: validatedProjectPath) { _, path in
            guard path == nil, selectedKind == .projectMemory else { return }
            selectedKind = .userMemory
            errorMessage = nil
            warningMessage = nil
            statusMessage = nil
        }
        .task(id: pendingSave?.id) {
            guard let request = pendingSave else { return }
            await saveDocument(request)
            if pendingSave?.id == request.id {
                pendingSave = nil
            }
        }
        .confirmationDialog(
            "Discard unsaved memory changes?",
            isPresented: $confirmsDiscard,
            titleVisibility: .visible
        ) {
            Button("Discard Changes", role: .destructive) {
                performPendingDiscardAction()
            }
            Button("Cancel", role: .cancel) {
                pendingDiscardAction = nil
            }
        }
        .sheet(isPresented: $showsFacts) {
            StructuredMemoryFactsView(thread: thread, controller: controller)
        }
        .interactiveDismissDisabled(hasPendingMutation || hasUnsavedChanges)
    }

    private var usageToggles: some View {
        LLMiniSheetSection(title: String(localized: "Enabled for this chat")) {
            LLMiniSheetRow(
                title: String(localized: "Instructions"),
                subtitle: String(localized: "agent.md · process-only rules for the agent")
            ) {
                Toggle("", isOn: memoryToggle(
                    \.agentInstructionsEnabled
                ))
                .labelsHidden()
            }

            LLMiniSheetRow(
                title: String(localized: "Personal"),
                subtitle: String(localized: "memory.md · things you told it about you")
            ) {
                Toggle("", isOn: memoryToggle(
                    \.userMemoryEnabled
                ))
                .labelsHidden()
            }

            LLMiniSheetRow(
                title: String(localized: "Project memory (AGENTS.md)"),
                subtitle: projectMemoryCanBeEnabled
                    ? String(localized: "Erasing a chat does not delete AGENTS.md because it is a project file.")
                    : String(localized: "AGENTS.md · needs Folder or Agent on a valid folder")
            ) {
                Toggle("", isOn: memoryToggle(
                    \.projectMemoryEnabled
                ))
                .labelsHidden()
                .help("Erasing a chat does not delete AGENTS.md because it is a project file.")
                .llminiUnavailable(
                    !projectMemoryCanBeEnabled && !thread.projectMemoryEnabled
                )
                .disabled(
                    !projectMemoryCanBeEnabled
                        && !thread.projectMemoryEnabled
                )
            }

            LLMiniSheetRow(
                title: String(localized: "Review memory after answers"),
                subtitle: String(localized: "Runs an extra model pass after Agent answers and may take minutes.")
            ) {
                Toggle("", isOn: memoryToggle(\.agentMemoryReviewEnabled, invalidatesContext: false))
                    .labelsHidden()
            }
        }
        .toggleStyle(.switch)
        .controlSize(.small)
        .tint(LLMiniUI.accent)
        .disabled(controller.isGenerating)
    }

    private var loadKey: LoadKey {
        LoadKey(
            kind: selectedKind,
            projectPath: validatedProjectPath,
            generation: loadGeneration
        )
    }

    private func memoryLabel(_ kind: PersistentMemoryKind) -> String {
        switch kind {
        case .agentInstructions: String(localized: "Instructions")
        case .userMemory: String(localized: "Personal")
        case .projectMemory: String(localized: "Project")
        }
    }

    private var validatedProjectPath: String? {
        ProjectFolderSelection.presentationPath(thread.projectPath)
    }

    private var availableMemoryKinds: [PersistentMemoryKind] {
        PersistentMemoryKind.allCases.filter {
            $0 != .projectMemory || validatedProjectPath != nil
        }
    }

    private var projectMemoryCanBeEnabled: Bool {
        validatedProjectPath != nil
            && (thread.projectContextEnabled || thread.agentMode)
    }

    private var canEditSelectedDocument: Bool {
        selectedKind != .projectMemory && documents[selectedKind] != nil
    }

    private var draft: String { drafts[selectedKind] ?? "" }

    private var draftBinding: Binding<String> {
        Binding(
            get: { drafts[selectedKind] ?? "" },
            set: { value in
                drafts[selectedKind] = value
                errorMessage = nil
                warningMessage = nil
                statusMessage = nil
            }
        )
    }

    private var isOversized: Bool {
        draft.utf8.count > selectedDocumentByteLimit
    }

    private var selectedDocumentByteLimit: Int {
        selectedKind == .projectMemory ? 6 * 1024 : PersistentMemoryPolicy.maxDocumentBytes
    }

    private var canSave: Bool {
        guard !controller.isGenerating,
              runtime.canStartMemorySave,
              !isLoading,
              !isSaving,
              pendingSave == nil,
              !isOversized,
              canEditSelectedDocument,
              let document = documents[selectedKind]
        else { return false }
        return document.content != draft
    }

    private var hasPendingMutation: Bool {
        isSaving || pendingSave != nil
    }

    private var hasUnsavedChanges: Bool {
        documents.contains { kind, document in
            drafts[kind] != nil && drafts[kind] != document.content
        }
    }

    private var selectedDocumentHasUnsavedChanges: Bool {
        guard let document = documents[selectedKind],
              let draft = drafts[selectedKind]
        else { return false }
        return draft != document.content
    }

    private var storageDescription: String {
        switch selectedKind {
        case .agentInstructions, .userMemory:
            String(localized: "Held only in volatile memory and erased when LLMmini quits. Prompt injection is separately bounded.")
        case .projectMemory:
            projectProgressIsInAgentsFile
                ? String(localized: "Read-only progress from AGENTS.md. Erasing a chat does not delete AGENTS.md because it is a project file.")
                : String(localized: "Read-only progress from .llmini/local/progress.md. Erasing a chat does not delete .llmini/local/progress.md because it is a project file.")
        }
    }

    private var emptyMemoryExplanation: String {
        switch selectedKind {
        case .agentInstructions:
            String(localized: "Empty means no extra Agent instructions are injected. Add stable working rules here.")
        case .userMemory:
            String(localized: "No personal session notes here. Add notes, or open Facts to manage remembered facts.")
        case .projectMemory:
            String(localized: "No saved Progress section yet. Agent runs save their progress here when project memory is enabled.")
        }
    }

    private var starterTemplate: String {
        switch selectedKind {
        case .agentInstructions:
            "# Agent instructions\n\n- Follow the project's existing style and conventions.\n- Read relevant files before proposing edits.\n"
        case .userMemory:
            "# Personal memory\n\n- Preferred language:\n- Response preferences:\n- Stable personal context:\n"
        case .projectMemory:
            ""
        }
    }

    private func memoryToggle(
        _ keyPath: ReferenceWritableKeyPath<ChatThread, Bool>,
        invalidatesContext: Bool = true
    ) -> Binding<Bool> {
        Binding(
            get: { thread[keyPath: keyPath] },
            set: { value in
                guard !controller.isGenerating, thread[keyPath: keyPath] != value else { return }
                do {
                    try chatStore.updateChatSettings(thread, operation: "save memory usage") {
                        $0[keyPath: keyPath] = value
                        if invalidatesContext { $0.contextTokens = 0 }
                    }
                    if invalidatesContext { runtime.invalidateSession(for: thread.runtimeDescriptor) }
                    if keyPath == \ChatThread.agentMemoryReviewEnabled, !value { controller.agentMemoryReviewTask?.cancel() }
                    errorMessage = nil
                } catch {
                    errorMessage = error.localizedDescription
                }
            }
        )
    }

    private func requestSave() {
        guard canSave, let original = documents[selectedKind] else { return }
        let request = SaveRequest(
            kind: selectedKind,
            content: draft,
            expectedIdentity: original.identity,
            projectPath: selectedKind == .projectMemory
                ? validatedProjectPath
                : nil
        )
        isSaving = true
        pendingSave = request
    }

    private func requestDismiss() {
        guard hasUnsavedChanges else {
            dismiss()
            return
        }
        pendingDiscardAction = .dismiss
        confirmsDiscard = true
    }

    private func requestReload() {
        guard selectedDocumentHasUnsavedChanges else {
            reloadSelectedDocument()
            return
        }
        pendingDiscardAction = .reload(selectedKind)
        confirmsDiscard = true
    }

    private func performPendingDiscardAction() {
        let action = pendingDiscardAction
        pendingDiscardAction = nil
        switch action {
        case .dismiss:
            dismiss()
        case .reload(let kind):
            guard kind == selectedKind else { return }
            reloadSelectedDocument()
        case .none:
            break
        }
    }

    private func reloadSelectedDocument() {
        documents[selectedKind] = nil
        drafts[selectedKind] = nil
        if selectedKind == .projectMemory {
            loadedProjectPath = nil
            projectFileExists = false
            projectProgressIsInAgentsFile = false
        }
        loadGeneration &+= 1
    }

    private func openProjectAgents() {
        guard let projectPath = validatedProjectPath,
              loadedProjectPath == projectPath else { return }
        Task { @MainActor in
            do {
                let policy = try await runtime.memoryStore.projectPolicy(for: projectPath)
                let url = try policy.existingFileURL(for: "AGENTS.md")
                guard validatedProjectPath == projectPath else { return }
                guard NSWorkspace.shared.open(url) else {
                    errorMessage = String(localized: "Could not open AGENTS.md.")
                    return
                }
            } catch {
                errorMessage = error.localizedDescription
            }
        }
    }

    @MainActor
    private func loadSelectedDocument(for key: LoadKey) async {
        activeLoadKey = key
        isLoading = true
        defer {
            if activeLoadKey == key {
                activeLoadKey = nil
                isLoading = false
            }
        }

        let kind = key.kind
        let projectPath = kind == .projectMemory ? key.projectPath : nil
        errorMessage = nil
        warningMessage = nil
        statusMessage = nil
        if kind == .projectMemory, projectPath == nil {
            errorMessage = String(localized: "The project folder is unavailable.")
            return
        }
        if kind == .projectMemory, let projectPath {
            drafts[kind] = nil
            projectFileExists = false
            projectProgressIsInAgentsFile = false
            do {
                let policy = try await runtime.memoryStore.projectPolicy(for: projectPath)
                try Task.checkCancellation()
                guard activeLoadKey == key else { return }
                loadedProjectPath = projectPath
                projectFileExists = (try? policy.existingFileURL(for: "AGENTS.md")) != nil
                let progress = WorkspaceProgressMemory.stored(policy: policy)
                try Task.checkCancellation()
                guard activeLoadKey == key else { return }
                projectProgressIsInAgentsFile = progress?.location == .instructionFile
                drafts[kind] = progress?.text ?? ""
            } catch is CancellationError {
                return
            } catch {
                if activeLoadKey == key {
                    errorMessage = error.localizedDescription
                }
            }
            return
        }
        if documents[kind] != nil,
           kind != .projectMemory || loadedProjectPath == projectPath {
            return
        }

        do {
            let document = try await runtime.memoryStore.loadDocument(
                kind,
                projectRootPath: projectPath
            )
            try Task.checkCancellation()
            guard activeLoadKey == key else { return }
            documents[kind] = document
            drafts[kind] = document.content
            if kind == .projectMemory {
                loadedProjectPath = projectPath
            }
        } catch is CancellationError {
            return
        } catch {
            if activeLoadKey == key {
                errorMessage = error.localizedDescription
            }
        }
    }

    @MainActor
    private func saveDocument(_ request: SaveRequest) async {
        defer { isSaving = false }
        guard !controller.isGenerating else {
            errorMessage = String(localized: "Stop the current response before saving memory.")
            return
        }
        errorMessage = nil
        warningMessage = nil
        statusMessage = nil
        do {
            let saved = try await runtime.saveMemoryDocument(
                request.kind,
                content: request.content,
                expectedIdentity: request.expectedIdentity,
                projectRootPath: request.projectPath
            )
            documents[request.kind] = saved
            drafts[request.kind] = saved.content
            if request.kind == .projectMemory {
                runtime.invalidateSession(for: thread.runtimeDescriptor)
                loadedProjectPath = request.projectPath
            } else {
                runtime.invalidateAllSessions()
            }
            do {
                try chatStore.resetContextUsage(thread, operation: "save memory context reset")
            } catch {
                // The memory document and cache invalidation already committed.
                // Keep the updated document and accurate live meter visible.
                errorMessage = String(localized: "Session memory was updated, but chat context usage could not be saved: \(error.localizedDescription)")
            }
            if let durabilityWarning = saved.durabilityWarning {
                warningMessage = durabilityWarning
            } else {
                statusMessage = String(localized: "Updated \(request.kind.fileName) in session memory.")
            }
        } catch is CancellationError {
            return
        } catch {
            // Keep the draft intact so a conflict can be resolved deliberately.
            errorMessage = error.localizedDescription
        }
    }

    private struct LoadKey: Hashable {
        let kind: PersistentMemoryKind
        let projectPath: String?
        let generation: Int
    }

    private struct SaveRequest: Identifiable, Sendable {
        let id = UUID()
        let kind: PersistentMemoryKind
        let content: String
        let expectedIdentity: RegularFileIdentity?
        let projectPath: String?
    }

    private enum DiscardAction {
        case dismiss
        case reload(PersistentMemoryKind)
    }

}
