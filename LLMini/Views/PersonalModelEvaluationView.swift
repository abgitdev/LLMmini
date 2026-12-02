import SwiftUI
import AppKit

struct PersonalModelEvaluationView: View {
    let runtime: RuntimeCoordinator
    let onFinish: (URL?) -> Void
    @Environment(\.dismiss) private var dismiss
    @State private var session: PersonalModelEvaluation?
    @State private var preparationError: String?
    @State private var selectedBrowser: String = ""
    @State private var browsers: [ComputerAppChoice] = []

    private var examLanguage: String { session?.languageTask.identifier ?? LanguageExamTask.current().identifier }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Text("Personal model exam").font(.title2)
                Spacer()
                Button("Done") { onFinish(session?.outputDirectory); dismiss() }
                    .disabled(session?.running == true)
            }
            Text(runtime.engine.loadedModel?.name ?? String(localized: "No model loaded"))
                .font(.headline)
            Text("Nine tasks: six coding, one language answer, tool call, browser. 30 minutes each. Commands require approval.")
                .font(.callout).fixedSize(horizontal: false, vertical: true)
            Text("The language task follows the interface language: \(AppLanguagePolicy.nativeName(for: examLanguage)).")
                .font(.callout).fixedSize(horizontal: false, vertical: true)
            Text("Browser results without an independent oracle are never counted as passed.")
                .font(.caption).foregroundStyle(LLMiniUI.inkMuted)
            Picker("Browser", selection: $selectedBrowser) {
                Text("No browser").tag("")
                ForEach(browsers) { app in Text(app.applicationName).tag(app.bundleIdentifier) }
            }.disabled(session?.running == true)
            if let session {
                if session.running {
                    ProgressView(value: Double(session.completed), total: Double(PersonalModelEvaluation.tasks.count))
                    Text(verbatim: session.currentTask)
                    Button("Stop") { session.stop() }
                } else {
                    Button("Start personal exam…", action: start).buttonStyle(.borderedProminent)
                        .disabled(runtime.engine.loadedModel == nil || runtime.runtimeOperationActive || runtime.runSupervisor.hasActiveRun)
                }
                if let directory = session.outputDirectory {
                    Text(verbatim: directory.path).font(.caption).textSelection(.enabled)
                    Button("Show evidence in Finder") { NSWorkspace.shared.activateFileViewerSelecting([directory]) }
                }
                if let failure = session.failure { Text(verbatim: failure).foregroundStyle(LLMiniUI.danger).textSelection(.enabled) }
                if let request = session.oracleApproval {
                    GroupBox {
                        VStack(alignment: .leading, spacing: 8) {
                            Text(request.title).font(.headline)
                            ScrollView { Text(verbatim: request.detail).textSelection(.enabled).frame(maxWidth: .infinity, alignment: .leading) }
                                .frame(maxHeight: 140)
                            HStack {
                                Button("Deny") { request.resolve(false) }
                                Button("Allow once") { request.resolve(true) }
                            }
                        }
                    }
                }
            }
            if let preparationError { Text(verbatim: preparationError).foregroundStyle(LLMiniUI.danger) }
        }
        .padding(20).llminiSheetSize(minWidth: 640, idealWidth: 720, minHeight: 400)
        .interactiveDismissDisabled(session?.running == true)
        .sheet(item: Binding(get: { session?.controller.pendingApproval }, set: { _ in })) { request in
            ApprovalSheet(request: request) { accepted, _ in
                session?.controller.respond(to: request, approved: accepted, allowAll: false)
            }
            .interactiveDismissDisabled()
        }
        .task {
            guard session == nil else { return }
            do { session = try PersonalModelEvaluation(runtime: runtime, appSkillLibrary: AppSkillLibrary()) }
            catch { preparationError = error.localizedDescription }
            browsers = runtime.computerApps.availableApps().filter { ComputerAppBrowserPolicy.isBrowser($0.bundleIdentifier) }
        }
        .onDisappear { session?.stop() }
    }

    private func start() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true; panel.canChooseFiles = false; panel.allowsMultipleSelection = false
        panel.begin { response in
            guard response == .OK, let directory = panel.url else { return }
            session?.start(in: directory, browser: browsers.first { $0.bundleIdentifier == selectedBrowser })
        }
    }
}
