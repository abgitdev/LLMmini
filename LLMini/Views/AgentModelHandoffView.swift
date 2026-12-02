import SwiftUI

struct AgentModelHandoffView: View {
    let record: AgentRunRecord
    let thread: ChatThread
    let controller: ChatController
    let runtime: RuntimeCoordinator
    let models: [DiscoveredModel]
    @Environment(\.dismiss) private var dismiss
    @State private var selected = ""
    @State private var preview: AgentModelHandoffPreview?
    @State private var busy = false
    @State private var failure: String?
    @State private var operation: Task<Void, Never>?

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Text("Hand off to another model").font(.title2)
                Spacer()
                Button("Done") { dismiss() }.disabled(busy)
            }
            Text("The task, permissions, receipts and spent budgets are preserved. Computer and Council are unavailable. KV cache is not transferred.")
                .font(.callout).fixedSize(horizontal: false, vertical: true)
            Text("Checking loads the selected model and releases the current model. It does not continue the task.")
                .font(.caption).foregroundStyle(LLMiniUI.inkMuted)
            Picker("Model", selection: $selected) {
                Text("Choose a model").tag("")
                ForEach(models.filter { $0.id != record.modelIdentifier }) { model in
                    Text(model.name).tag(model.id)
                }
            }.disabled(busy)
                .onChange(of: selected) { _, _ in preview = nil; failure = nil }
            if let state = record.runtimeState {
                ScrollView {
                    VStack(alignment: .leading, spacing: 10) {
                        LabeledContent("Task") { Text(verbatim: state.task).textSelection(.enabled) }
                        LabeledContent("Completed steps") { Text(verbatim: "\(state.currentStep)") }
                        LabeledContent("Calls / limit") { Text(verbatim: "\(state.dispatchedActionCount) / \(AgentActionBudgetPolicy.displayLimit(state.maximumSteps))") }
                        LabeledContent("Workspace revision") { Text(verbatim: "\(state.workspaceRevision.sequence) · \(state.workspaceRevision.fingerprint)") }
                        if let goal = state.goalProgress {
                            LabeledContent("Goal steps / attempts") { Text(verbatim: "\(goal.reservedSteps) / \(goal.reservedAttempts)") }
                            LabeledContent("Deadline") { Text(goal.deadline, format: .dateTime) }
                        }
                        LabeledContent("Next step") {
                            Text(verbatim: state.tasks.first(where: { $0.status != .done })?.title ?? String(localized: "Continue from the saved task state"))
                        }
                        DisclosureGroup("Saved task state") {
                            Text(verbatim: stateJSON(state)).font(.caption.monospaced()).textSelection(.enabled)
                        }
                    }.frame(maxWidth: .infinity, alignment: .leading)
                }.frame(minHeight: 160, maxHeight: 330)
            }
            if busy { ProgressView() }
            if let failure { Text(verbatim: failure).foregroundStyle(LLMiniUI.danger).textSelection(.enabled) }
            if let preview {
                LabeledContent("Prompt tokens / context") { Text(verbatim: "\(preview.promptTokens) / \(preview.contextLimit)") }
                Button("Confirm handoff") { confirm(preview) }.buttonStyle(.borderedProminent).disabled(busy)
                Text("After confirmation, use Resume to continue with the selected model.").font(.caption)
            } else {
                Button("Load and check selected model") { prepare() }
                    .disabled(busy || selected.isEmpty)
            }
        }
        .padding(20).llminiSheetSize(minWidth: 650, idealWidth: 780, minHeight: 500)
        .interactiveDismissDisabled(busy)
        .accessibilityIdentifier("agent.modelHandoff")
        .onDisappear { operation?.cancel() }
    }

    private func stateJSON(_ state: AgentRuntime.AgentState) -> String {
        let encoder = JSONEncoder(); encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        return (try? encoder.encode(state)).map { String(decoding: $0, as: UTF8.self) } ?? ""
    }

    private func prepare() {
        guard let model = models.first(where: { $0.id == selected }) else { return }
        busy = true; failure = nil
        operation = Task { @MainActor in
            defer { busy = false; operation = nil }
            do { preview = try await controller.prepareModelHandoff(record, in: thread, to: model, runtime: runtime) }
            catch { failure = error.localizedDescription }
        }
    }

    private func confirm(_ preview: AgentModelHandoffPreview) {
        busy = true; failure = nil
        operation = Task { @MainActor in
            defer { busy = false; operation = nil }
            do {
                try await controller.commitModelHandoff(preview, record: record, thread: thread, runtime: runtime)
                dismiss()
            } catch { failure = error.localizedDescription; self.preview = nil }
        }
    }
}
