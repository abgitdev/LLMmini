import SwiftUI

/// The requirements an Agent task is checked against, shown for the user to
/// correct before they are saved with a schedule. It has every field and rule
/// of `TaskContractReviewView`, drawn as the schedule dialog is: one raised
/// panel, wells for input, and one scroll only when the fields do not fit.
struct TaskRequirementsReviewView: View {
    @State private var draft: AgentTaskContractDraft
    @State private var error: String?
    @State private var showsParsingDetails = false
    @State private var showsErrorDetails = false
    let confirmationTitle: String
    let finish: (AgentTaskContract?) -> Void

    nonisolated static let width: CGFloat = 560

    init(prompt: String, confirmationTitle: String = String(localized: "Start task"),
         finish: @escaping (AgentTaskContract?) -> Void) {
        self.init(draft: AgentTaskContractDraft(prompt: prompt), confirmationTitle: confirmationTitle, finish: finish)
    }

    init(draft: AgentTaskContractDraft, confirmationTitle: String = String(localized: "Start task"),
         finish: @escaping (AgentTaskContract?) -> Void) {
        _draft = State(initialValue: draft)
        self.confirmationTitle = confirmationTitle
        self.finish = finish
    }

    var body: some View {
        VStack(spacing: 0) {
            LLMiniDialogHeader(title: String(localized: "Review task requirements")) {
                Button { finish(nil) } label: {
                    LLMiniDialogIcon(.close, size: 12)
                }
                .buttonStyle(LLMiniDialogIconButtonStyle())
                .accessibilityLabel(Text("Close"))
                .accessibilityIdentifier("taskRequirements.close")
            }
            LLMiniDialogDivider()
            ViewThatFits(in: .vertical) {
                fields
                ScrollView { fields }.scrollBounceBehavior(.basedOnSize)
            }
            LLMiniDialogDivider()
            footer
        }
        .llminiSheetSize(minWidth: Self.width, idealWidth: Self.width, maxWidth: Self.width)
        .background(LLMiniUI.raised)
    }

    private var fields: some View {
        VStack(alignment: .leading, spacing: 20) {
            VStack(alignment: .leading, spacing: 8) {
                hint("Check the recognized requirements before the agent starts. Existing file and command permissions still apply.")
                if draft.isEmpty {
                    hint("No constraints recognized. Add them below or continue with the current permissions.")
                }
                if let parsingError = draft.parsingError {
                    notice("Some requirements could not be recognized. Review the fields below.",
                           details: parsingError, isShown: $showsParsingDetails, color: LLMiniUI.ink)
                }
            }
            VStack(alignment: .leading, spacing: 10) {
                Toggle(isOn: $draft.goalEnabled) {
                    Text("Goal mode").font(LLMiniType.bodyStrong).foregroundStyle(LLMiniUI.ink)
                }
                .toggleStyle(LLMiniDialogSwitchStyle())
                .accessibilityIdentifier("taskRequirements.goal")
                if draft.goalEnabled {
                    hint("Continue until the reviewed file, build or test criteria are verified. Existing permissions still apply.")
                    valueRow("Time limit (minutes)", text: $draft.goalMinutes, width: 84)
                    valueRow("Execution step limit", text: $draft.goalSteps, width: 84)
                    valueRow("Model attempt limit", text: $draft.goalAttempts, width: 84)
                    valueRow("Unchanged steps before blocking", text: $draft.goalRepeatedStates, width: 84)
                    hint("Time includes approvals, pauses and time while the app is closed. Steps count dispatched actions, including checks. Attempts count model passes.")
                }
            }
            section("Files") {
                pathList("Allowed files to change — one path per line", text: $draft.mutationPaths)
                pathList("Files to read — one path per line", text: $draft.readPaths)
            }
            section("Expected file contents") {
                hint("These reviewed files are checked automatically for the exact text. Spaces and line breaks are preserved.")
                if draft.fileContents.isEmpty {
                    hint("No file content criteria.")
                }
                ForEach($draft.fileContents) { criterion in
                    fileContentRow(criterion)
                }
                Button {
                    draft.fileContents.append(.init())
                } label: {
                    HStack(spacing: 6) {
                        LLMiniDialogIcon(.plus, size: 12)
                        Text("Add file criterion")
                    }
                }
                .buttonStyle(LLMiniDialogButtonStyle.inline)
                .disabled(draft.fileContents.count >= AgentTaskContract.maximumRequiredFileContents)
                .accessibilityIdentifier("taskRequirements.addFile")
            }
            section("Required command") {
                LLMiniDialogSelect(
                    label: String(localized: "Required command"), selection: $draft.command,
                    options: [
                        .init(value: "", title: String(localized: "None")),
                        .init(value: "build", title: "swift build"),
                        .init(value: "test", title: "swift test"),
                    ]
                )
                .accessibilityIdentifier("taskRequirements.command")
                if !draft.command.isEmpty {
                    valueRow("Package manifest path", text: $draft.manifest)
                    if draft.command == "test" {
                        valueRow("Test filter (optional)", text: $draft.testFilter)
                        valueRow("Exact passing test count (with filter)", text: $draft.testCount)
                    }
                }
                if !draft.goalEnabled || !draft.actionLimit.isEmpty {
                    valueRow("Action limit (optional)", text: $draft.actionLimit)
                }
                Toggle(isOn: $draft.workingDiff) { switchLabel("Inspect working diff") }
                    .toggleStyle(LLMiniDialogSwitchStyle())
                Toggle(isOn: $draft.stagedDiff) { switchLabel("Inspect staged diff") }
                    .toggleStyle(LLMiniDialogSwitchStyle())
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(.top, 18)
        .padding(.horizontal, LLMiniDialog.inset)
        .padding(.bottom, 20)
    }

    private var footer: some View {
        VStack(alignment: .leading, spacing: 14) {
            if let error {
                notice("Check the paths, command, test count and expected file contents.",
                       details: error, isShown: $showsErrorDetails, color: LLMiniUI.danger)
            }
            HStack(spacing: 8) {
                Spacer(minLength: 8)
                Button("Cancel") { finish(nil) }
                    .buttonStyle(LLMiniDialogButtonStyle.cancel)
                    .keyboardShortcut(.cancelAction)
                    .accessibilityIdentifier("taskRequirements.cancel")
                Button(confirmationTitle) {
                    do { finish(try draft.validated()) }
                    catch { self.error = error.localizedDescription }
                }
                .buttonStyle(LLMiniDialogButtonStyle.confirm)
                .keyboardShortcut(.defaultAction)
                .accessibilityIdentifier("taskRequirements.confirm")
            }
        }
        .padding(.top, 16)
        .padding(.horizontal, LLMiniDialog.inset)
        .padding(.bottom, 18)
    }

    private func section<Content: View>(_ title: LocalizedStringKey, @ViewBuilder content: () -> Content) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            Text(title)
                .font(LLMiniType.bodyStrong)
                .foregroundStyle(LLMiniUI.ink)
                .frame(height: 19.5)
                .accessibilityAddTraits(.isHeader)
            content()
        }
    }

    private func hint(_ text: LocalizedStringKey) -> some View {
        Text(text)
            .font(LLMiniDialogType.hint)
            .foregroundStyle(LLMiniUI.inkQuiet)
            .llminiDialogLeading(size: 12.5, lineHeight: 1.45)
            .fixedSize(horizontal: false, vertical: true)
    }

    private func switchLabel(_ text: LocalizedStringKey) -> some View {
        Text(text).font(LLMiniType.body).foregroundStyle(LLMiniUI.ink)
    }

    private func rowLabel(_ text: LocalizedStringKey) -> some View {
        Text(text)
            .font(LLMiniType.body)
            .foregroundStyle(LLMiniUI.inkMuted)
            .lineLimit(2)
            .fixedSize(horizontal: false, vertical: true)
            .frame(maxWidth: .infinity, alignment: .leading)
    }

    /// A message with the exact reason one click away.
    private func notice(_ text: LocalizedStringKey, details: String, isShown: Binding<Bool>, color: Color) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(alignment: .firstTextBaseline, spacing: 8) {
                Text(text)
                    .font(LLMiniDialogType.hint)
                    .foregroundStyle(color)
                    .fixedSize(horizontal: false, vertical: true)
                Button { isShown.wrappedValue.toggle() } label: {
                    Text("Details").font(LLMiniDialogType.hint).underline()
                }
                .buttonStyle(.plain)
                .foregroundStyle(LLMiniUI.inkMuted)
            }
            if isShown.wrappedValue {
                Text(details)
                    .font(LLMiniDialogType.hint)
                    .foregroundStyle(LLMiniUI.inkQuiet)
                    .fixedSize(horizontal: false, vertical: true)
                    .textSelection(.enabled)
            }
        }
    }

    /// One value on a line: its name on the left, its well on the right.
    private func valueRow(_ title: LocalizedStringKey, text: Binding<String>, width: CGFloat = 220) -> some View {
        HStack(spacing: LLMiniDialog.labelSpacing) {
            rowLabel(title)
            TextField("", text: text)
                .labelsHidden()
                .textFieldStyle(.plain)
                .font(LLMiniDialogType.field)
                .foregroundStyle(LLMiniUI.ink)
                .autocorrectionDisabled()
                .multilineTextAlignment(width < 120 ? .trailing : .leading)
                .padding(.horizontal, 12)
                .frame(width: width, height: LLMiniDialog.controlHeight)
                .llminiDialogWell()
                .accessibilityLabel(Text(title))
        }
        .frame(minHeight: LLMiniDialog.controlHeight)
    }

    /// Paths, one per line, in a well that grows from two lines to five.
    private func pathList(_ title: LocalizedStringKey, text: Binding<String>) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(title)
                .font(LLMiniType.body)
                .foregroundStyle(LLMiniUI.inkMuted)
                .frame(minHeight: 19.5)
                .accessibilityHidden(true)
            TextField("", text: text, axis: .vertical)
                .labelsHidden()
                .textFieldStyle(.plain)
                .font(LLMiniType.toolTarget)
                .foregroundStyle(LLMiniUI.ink)
                .autocorrectionDisabled()
                .lineLimit(2...5)
                .padding(.horizontal, 12)
                .padding(.vertical, 8)
                .frame(maxWidth: .infinity, alignment: .leading)
                .llminiDialogWell()
                .accessibilityLabel(Text(title))
        }
    }

    private func fileContentRow(
        _ criterion: Binding<AgentTaskContractDraft.FileContentDraft>
    ) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 6) {
                TextField("Workspace-relative file path", text: criterion.path)
                    .labelsHidden()
                    .textFieldStyle(.plain)
                    .font(LLMiniType.toolTarget)
                    .foregroundStyle(LLMiniUI.ink)
                    .autocorrectionDisabled()
                    .padding(.horizontal, 12)
                    .frame(height: LLMiniDialog.controlHeight)
                    .frame(maxWidth: .infinity)
                    .llminiDialogWell()
                    .accessibilityLabel(Text("Workspace-relative file path"))
                Button {
                    draft.fileContents.removeAll { $0.id == criterion.wrappedValue.id }
                } label: {
                    LLMiniDialogIcon(.close, size: 11)
                }
                .buttonStyle(LLMiniDialogIconButtonStyle(size: 32))
                .accessibilityLabel(Text("Remove file criterion"))
            }
            Text("Expected text (exact match)")
                .font(LLMiniType.body)
                .foregroundStyle(LLMiniUI.inkMuted)
                .frame(minHeight: 19.5)
                .accessibilityHidden(true)
            TextEditor(text: criterion.expectedText)
                .font(.system(.body, design: .monospaced))
                .foregroundStyle(LLMiniUI.ink)
                .autocorrectionDisabled()
                .scrollContentBackground(.hidden)
                .padding(.horizontal, 7)
                .padding(.vertical, 8)
                .frame(height: 96)
                .llminiDialogWell(radius: 10)
                .accessibilityLabel("Expected text (exact match)")
            if criterion.wrappedValue.expectedText.utf8.count > AgentTaskContract.FileContentCriterion.maximumExpectedTextBytes {
                Text("Expected text must be at most 16 KiB. Shorten it before starting.")
                    .font(LLMiniDialogType.hint)
                    .foregroundStyle(LLMiniUI.danger)
            }
        }
    }
}
