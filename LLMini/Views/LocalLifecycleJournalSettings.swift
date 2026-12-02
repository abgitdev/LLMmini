import SwiftUI

struct LocalLifecycleJournalSettings: View {
    @Binding var enabled: Bool
    var onChange: (Bool) -> Void
    var showJournal: () -> Void

    /// The row already names it: the switch shows no title of its own.
    static func journalSwitch(_ enabled: Binding<Bool>) -> some View {
        Toggle(isOn: enabled) { EmptyView() }
            .labelsHidden()
            .accessibilityLabel(String(localized: "Local lifecycle journal"))
            .toggleStyle(LLMiniToggleStyle())
            .accessibilityIdentifier("settings.lifecycle-journal")
    }

    var body: some View {
        LLMiniSheetSection(title: String(localized: "Diagnostics")) {
            VStack(alignment: .leading, spacing: LLMiniUI.Space.md) {
                LLMiniSheetRow(title: String(localized: "Local lifecycle journal"),
                    subtitle: String(localized: "Keeps app and model events locally for up to 7 days (1 MB). No prompts, code or command output. Turning it off deletes the journal.")) {
                    Self.journalSwitch($enabled)
                        .onChange(of: enabled) { _, value in onChange(value) }
                }
                Button("Show journal in Finder", action: showJournal)
                    .buttonStyle(QuietLinkButtonStyle())
                    .font(LLMiniType.body)
                    .disabled(!enabled)
            }
        }
    }
}
