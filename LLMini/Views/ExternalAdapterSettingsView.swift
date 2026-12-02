import SwiftUI
import UniformTypeIdentifiers

struct ExternalAdapterSettingsView: View {
    let library: ModelLibrary
    var suggestedPackage: ExternalModelAdapters.Package? = nil
    /// Invoked after installation and the ordinary library reprobe. The caller
    /// may select the refreshed model; this never grants model code consent.
    var onInstalled: (() throws -> Void)? = nil
    @Environment(\.dismiss) private var dismiss
    @State private var packages: [ExternalModelAdapters.Package] = []
    @State private var proposed: ExternalModelAdapters.Package?
    @State private var importing = false
    @State private var busy = false
    @State private var error: String?

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            Text("Runtime adapters").font(LLMiniType.section)
            Text("Adapters add loaders for specific model formats. Each version has its own dependencies. Text chat, Stop and unload use the same engine controls.")
                .font(LLMiniType.caption).foregroundStyle(LLMiniUI.textSecondary)
                .fixedSize(horizontal: false, vertical: true)
            if let base = library.externalEngineLayout {
                DisclosureGroup("Engine versions") {
                    EngineVersionControls(base: base, library: library, busy: $busy)
                }
            }
            ForEach(packages, id: \.manifest.id) { package in
                HStack {
                    VStack(alignment: .leading) {
                        Text(verbatim: package.manifest.name)
                        Text(verbatim: package.manifest.version).font(LLMiniType.caption)
                        if let update = ExternalModelAdapters.update(for: package, candidates: ExternalModelAdapters.bundled()) {
                            Text("Adapter update available: \(package.manifest.version) → \(update.manifest.version)")
                                .font(LLMiniType.caption)
                            Button(package.manifest.agent == nil && update.manifest.agent != nil
                                ? String(localized: "Update adapter to enable Agent") : String(localized: "Update adapter")) {
                                proposed = update; error = nil
                            }.accessibilityIdentifier("adapter.update")
                        }
                    }
                    Spacer()
                    if let engine = library.externalEngineLayout,
                       let active = try? ExternalModelAdapters.selection(in: ExternalModelAdapters.root(beside: engine)
                        .appendingPathComponent(package.manifest.id)), active.previous != nil {
                        Button("Use previous version") { run {
                            try await ExternalModelAdapters.rollback(package, beside: engine)
                        } }
                    }
                }
            }
            HStack {
                Button("Bonsai adapter…") {
                    do { proposed = try ExternalModelAdapters.bundledPrism(); error = nil }
                    catch { self.error = error.localizedDescription }
                }
                Button("Import adapter…") { importing = true }
            }
            if let proposed {
                Divider()
                Text(verbatim: proposed.manifest.name + " · " + proposed.manifest.version)
                    .font(LLMiniType.control)
                Text(verbatim: proposed.directory.path).font(LLMiniType.monoSmall).textSelection(.enabled)
                Text(verbatim: proposed.manifest.dependencies.sorted { $0.key < $1.key }
                    .map { $0.key + " " + $0.value }.joined(separator: " · "))
                    .font(LLMiniType.caption).fixedSize(horizontal: false, vertical: true)
                Text("Install adapters only from sources you trust. Installing downloads dependencies; running a model requires confirmation for its exact package and adapter.")
                    .font(LLMiniType.caption).fixedSize(horizontal: false, vertical: true)
                Button("Install adapter") {
                    guard let engine = library.externalEngineLayout else {
                        error = String(localized: "The runtime adapter installation folder is unavailable.")
                        return
                    }
                    run({
                        _ = try await ExternalModelAdapters.install(proposed, beside: engine)
                        self.proposed = nil
                    }, afterRefresh: onInstalled)
                }
                .accessibilityIdentifier("adapter.install")
            }
            if let error { Text(error).foregroundStyle(LLMiniUI.critical).textSelection(.enabled) }
            HStack {
                if busy { ProgressView().controlSize(.small); Text("Installing the engine…") }
                Spacer()
                Button("Done") { dismiss() }
            }
        }
        .padding(20).frame(width: 560)
        .disabled(busy).interactiveDismissDisabled(busy)
        .onAppear { refresh(); proposed = suggestedPackage }
        .fileImporter(isPresented: $importing, allowedContentTypes: [.folder]) { result in
            do {
                let url = try result.get()
                let access = url.startAccessingSecurityScopedResource()
                defer { if access { url.stopAccessingSecurityScopedResource() } }
                proposed = try ExternalModelAdapters.read(url)
                error = nil
            } catch { self.error = error.localizedDescription }
        }
    }

    private func refresh() {
        if let engine = library.externalEngineLayout { packages = ExternalModelAdapters.installed(beside: engine) }
    }

    private func run(_ operation: @escaping @MainActor () async throws -> Void) {
        run(operation, afterRefresh: nil)
    }

    private func run(_ operation: @escaping @MainActor () async throws -> Void,
                     afterRefresh: (() throws -> Void)?) {
        busy = true; error = nil
        Task { @MainActor in
            defer { busy = false; refresh() }
            do {
                try await operation()
                await library.refreshExternalEngine()
                try afterRefresh?()
            }
            catch { self.error = error.localizedDescription }
        }
    }
}

struct ModelAdapterUpdateView: View {
    let package: ExternalModelAdapters.Package
    var enablesAgent = true
    @Environment(ModelLibrary.self) private var library
    @State private var showing = false
    var body: some View {
        Button(enablesAgent ? String(localized: "Update adapter to enable Agent") : String(localized: "Update adapter")) { showing = true }
            .font(LLMiniType.caption)
            .accessibilityIdentifier("model.updateAdapter")
            .sheet(isPresented: $showing) {
                ExternalAdapterSettingsView(library: library, suggestedPackage: package)
            }
    }
}

struct EngineVersionControls: View {
    let base: ExternalMLXEngine.Layout
    let library: ModelLibrary
    @Binding var busy: Bool
    @State private var selectedPath = ""
    @State private var canRollback = false
    @State private var error: String?
    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("A new engine is installed beside the previous version. Switching resets model code consent; previous environments remain available for rollback.")
                .font(LLMiniType.caption).fixedSize(horizontal: false, vertical: true)
            Text(verbatim: selectedPath).font(LLMiniType.monoSmall).textSelection(.enabled)
            HStack {
                Button("Install newer engine…") { perform {
                    switch await ExternalEngineVersions.install(beside: base) {
                    case .installed: break
                    case .missingUV: throw ExternalModelAdapters.Failure.installation(String(localized: "Installing the engine needs uv, which was not found. Install uv first, then reopen this window."))
                    case .failed(let reason): throw ExternalModelAdapters.Failure.installation(reason)
                    }
                } }
                if canRollback { Button("Use previous version") { perform { try await ExternalEngineVersions.rollback(beside: base) } } }
            }
            if let error { Text(error).foregroundStyle(LLMiniUI.critical).textSelection(.enabled) }
        }.onAppear { refresh() }
    }
    private func refresh() {
        do {
            selectedPath = try ExternalEngineVersions.selected(beside: base).root.path
            canRollback = try ExternalEngineVersions.selection(for: base).canRollback
        } catch { self.error = error.localizedDescription }
    }
    private func perform(_ operation: @escaping @MainActor () async throws -> Void) {
        busy = true; error = nil
        Task { @MainActor in
            defer { busy = false; refresh() }
            do { try await operation(); await library.refreshExternalEngine() }
            catch { self.error = error.localizedDescription }
        }
    }
}
