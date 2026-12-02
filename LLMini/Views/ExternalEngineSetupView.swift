import SwiftUI

struct ExternalEngineSetupView: View {
    let library: ModelLibrary
    @Environment(\.dismiss) private var dismiss
    @State private var installing = false
    @State private var error: String?

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            Text("External MLX engine").font(.title2)
            Text("The engine is not installed. Installing downloads a few hundred megabytes and keeps the app's own runtimes untouched.")
                .fixedSize(horizontal: false, vertical: true)
            if let error { Text(error).foregroundStyle(LLMiniUI.critical).textSelection(.enabled) }
            HStack {
                Button("Cancel") { dismiss() }.disabled(installing)
                Spacer()
                if installing { ProgressView().controlSize(.small) }
                Button("Install engine…") {
                    guard let layout = library.externalEngineLayout else { return }
                    installing = true
                    Task {
                        defer { installing = false }
                        switch await ExternalEngineVersions.install(beside: layout) {
                        case .installed:
                            await library.refreshExternalEngine()
                            dismiss()
                        case .missingUV:
                            error = String(localized: "Installing the engine needs uv, which was not found. Install uv first, then reopen this window.")
                        case .failed(let reason): error = reason
                        }
                    }
                }.disabled(installing)
            }
        }.padding(20).frame(width: 500)
        .interactiveDismissDisabled(installing)
    }
}
