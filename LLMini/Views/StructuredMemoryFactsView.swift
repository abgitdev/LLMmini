import SwiftUI
import AppKit

struct StructuredMemoryFactsView: View {
    @Environment(RuntimeCoordinator.self) private var runtime
    @Environment(\.dismiss) private var dismiss
    @Bindable var thread: ChatThread
    let controller: ChatController
    @State private var model: MemoryFactEditorModel?
    @State private var confirmsDelete = false
    @State private var confirmsDiscard = false

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            LLMiniSheetHeader(title: String(localized: "Memory facts"), scope: thread.displayTitle)
            if let model {
                editor(model)
            } else {
                ContentUnavailableView("Memory is unavailable", systemImage: LLMiniUI.memorySymbol,
                    description: Text("The memory owner is not connected to this conversation."))
            }
            LLMiniSheetFooter(note: String(localized: "Facts and session documents are separate. Nothing is imported automatically.")) {
                LLMiniPrimaryButton(title: String(localized: "Done")) {
                    if model?.hasUnsavedChanges == true { confirmsDiscard = true }
                    else { dismiss() }
                }
                .keyboardShortcut(.cancelAction)
            }
        }
        .frame(width: LLMiniSheet.width, height: MemoryFactSheetLayoutPolicy.height(
            visibleScreenHeight: NSApp.keyWindow?.screen?.visibleFrame.height ?? NSScreen.main?.visibleFrame.height))
        .background(LLMiniUI.surfaceBase)
        .task {
            if model == nil, let coordinator = runtime.structuredMemory {
                let value = MemoryFactEditorModel(chat: thread.runtimeDescriptor.identity, coordinator: coordinator)
                value.refresh(projectPath: validatedProjectPath)
                model = value
            }
        }
        .onChange(of: validatedProjectPath) { _, path in model?.refresh(projectPath: path) }
        .onChange(of: runtime.structuredMemory?.revision) { _, _ in
            model?.refresh(projectPath: validatedProjectPath)
        }
        .onChange(of: thread.memoryFactSelectionRevision) { _, _ in
            model?.refresh(projectPath: validatedProjectPath)
        }
        .confirmationDialog("Delete this fact?", isPresented: $confirmsDelete, titleVisibility: .visible) {
            Button("Delete fact", role: .destructive) {
                guard canMutate else { return }
                model?.deleteEditing()
            }
        } message: {
            Text(model?.editing?.text ?? "")
        }
        .confirmationDialog("Discard the unsaved fact?", isPresented: $confirmsDiscard, titleVisibility: .visible) {
            Button("Discard changes", role: .destructive) { dismiss() }
            Button("Keep editing", role: .cancel) {}
        }
        .interactiveDismissDisabled(model?.hasUnsavedChanges == true)
    }

    private var validatedProjectPath: String? { ProjectFolderSelection.presentationPath(thread.projectPath) }
    private var canMutate: Bool { !controller.isGenerating && runtime.canStartMemorySave }

    @ViewBuilder
    private func editor(_ value: MemoryFactEditorModel) -> some View {
        @Bindable var value = value
        ScrollView {
        VStack(alignment: .leading, spacing: 10) {
            Picker("Storage for this chat", selection: Binding(get: { value.storage }, set: {
                guard canMutate else { return }; value.selectStorage($0)
            })) {
                Text("Session").tag(MemoryFactStorage.session)
                Text("Local").tag(MemoryFactStorage.local)
            }
            .pickerStyle(.segmented)
            .disabled(!canMutate || value.hasUnsavedChanges || (!value.localAvailable && value.storage == .session))
            if !value.localAvailable {
                Text("Local storage requires a Local conversation with working storage.")
                    .font(LLMiniType.caption).foregroundStyle(LLMiniUI.textSecondary)
            }
            Text(value.storage == .session
                ? String(localized: "Session facts are shared within this app session and cleared on quit.")
                : String(localized: "Local facts stay on this Mac until you delete them. Switching storage does not move or copy facts."))
                .font(LLMiniType.caption).foregroundStyle(LLMiniUI.textSecondary)
            Picker("Scope", selection: Binding(get: { value.scope }, set: { value.selectScope($0) })) {
                Text("Personal").tag(MemoryFactEditorModel.Scope.personal)
                Text("Project").tag(MemoryFactEditorModel.Scope.project)
            }
            .pickerStyle(.segmented)
            .disabled(value.hasUnsavedChanges || (validatedProjectPath == nil && value.scope == .personal))
            Text("Personal and Project usage switches in Session Memory also control whether facts enter model context.")
                .font(LLMiniType.caption).foregroundStyle(LLMiniUI.textSecondary)
            List(value.facts) { fact in
                Button { value.edit(fact) } label: {
                    VStack(alignment: .leading, spacing: 3) {
                        Text(fact.text).lineLimit(3).frame(maxWidth: .infinity, alignment: .leading)
                        Text(fact.updatedAt, style: .date).font(LLMiniType.caption).foregroundStyle(LLMiniUI.textSecondary)
                    }
                    .padding(.vertical, 3)
                }
                .buttonStyle(.plain)
                .disabled(value.hasUnsavedChanges)
                .accessibilityLabel("Edit fact: \(fact.text)")
            }
            .overlay {
                if value.facts.isEmpty { Text("No facts in this storage and scope.").foregroundStyle(LLMiniUI.textSecondary) }
            }
            .frame(height: 160)
            HStack {
                Button("Add fact") { value.beginNew() }.disabled(!canMutate || value.hasUnsavedChanges)
                Spacer()
                Text(String(localized: "Facts: \(value.facts.count)"))
                    .font(LLMiniType.caption).foregroundStyle(LLMiniUI.textSecondary)
            }
            if value.isEditing {
                TextEditor(text: $value.draft)
                    .font(LLMiniType.body).frame(height: 95)
                    .disabled(!canMutate)
                    .accessibilityLabel("Fact text")
                HStack {
                    Text("\(value.draft.utf8.count) / 2,048 bytes").font(LLMiniType.caption)
                    Spacer()
                    if value.editing != nil {
                        Button("Delete…", role: .destructive) { confirmsDelete = true }
                            .disabled(!canMutate || value.hasUnsavedChanges)
                    }
                    Button("Discard draft") { value.discardDraft() }
                    Button("Save fact") { guard canMutate else { return }; value.save() }
                        .disabled(!canMutate || !value.canSave)
                }
            }
            if !canMutate {
                Text("Wait for the current model operation before changing facts.")
                    .font(LLMiniType.caption).foregroundStyle(LLMiniUI.warning)
            }
            if let error = value.errorMessage {
                Text(error).font(LLMiniType.caption).foregroundStyle(LLMiniUI.critical).textSelection(.enabled)
            } else if let status = value.statusMessage {
                Text(status).font(LLMiniType.caption).foregroundStyle(LLMiniUI.success)
            }
            if let error = value.contextResetError {
                Text("Memory was saved, but its context meter could not be saved: \(error)")
                    .font(LLMiniType.caption).foregroundStyle(LLMiniUI.warning)
                Button("Retry context save") { guard canMutate else { return }; value.retryContextReset() }
                    .disabled(!canMutate)
            }
        }.padding(.horizontal, 16).padding(.bottom, 12)
        }
    }
}

// The scrollable editor keeps its fixed header/footer within the actual work
// area, including a 720-point screen with a menu bar and visible Dock.
enum MemoryFactSheetLayoutPolicy {
    static func height(visibleScreenHeight: CGFloat?) -> CGFloat {
        guard let visibleScreenHeight, visibleScreenHeight.isFinite, visibleScreenHeight > 0 else { return 560 }
        return max(360, min(620, visibleScreenHeight - 96))
    }
}
