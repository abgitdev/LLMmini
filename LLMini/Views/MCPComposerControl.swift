import SwiftUI

/// A completed read belongs only to the project that requested it, including
/// the render before SwiftUI restarts the task after a folder change.
struct MCPComposerProjectSnapshot {
    let project: URL
    let snapshot: MCPServerPolicy.ConfigurationSnapshot

    func configuration(for project: URL?) -> MCPServerPolicy.ConfigurationSnapshot? {
        self.project == project ? snapshot : nil
    }
}

struct MCPComposerControl: View {
    let thread: ChatThread
    let registry: MCPAppRegistry
    let projectSettings: MCPProjectSettings
    var isBusy = false
    var projectMutationAllowed: @MainActor () -> Bool = { true }
    @State private var loadedProject: MCPComposerProjectSnapshot?
    @State private var showsSettings = false
    @State private var projectRequest: MCPServersRequest?
    @State private var error: String?
    private var project: URL? { thread.projectPath.map { WorkspacePathPolicy(rootURL: URL(fileURLWithPath: $0)).workspaceRoot } }
    private var configuration: MCPServerPolicy.ConfigurationSnapshot? { loadedProject?.configuration(for: project) }
    @Environment(\.dismiss) private var dismiss
    var body: some View {
        VStack(spacing: 0) {
            HStack {
                Text("MCP servers").font(.headline)
                Spacer()
                Button("Done") { dismiss() }.keyboardShortcut(.defaultAction)
            }.padding()
            Form {
                Section("App servers") {
                    ForEach(registry.servers) { server in
                        serverItem(name: server.name, key: server.routeName, enabled: server.enabled)
                    }
                    if registry.servers.isEmpty { Text("No MCP servers connected") }
                }
                if let project {
                    Section("Project servers") {
                        ForEach(configuration?.servers ?? [], id: \.name) { server in
                            serverItem(name: server.name, key: MCPAppRegistry.projectKey(project, name: server.name),
                                enabled: projectSettings.enabled(server, project: project), defaultSelected: thread.agentMode)
                        }
                        Button("MCP servers") { projectRequest = MCPServersRequest(project: project, threadID: thread.id) }
                            .accessibilityIdentifier("project.mcp")
                    }
                }
                if let error { Text(verbatim: error) }
                Section {
                    Button("Manage MCP servers…") { showsSettings = true }
                        .accessibilityIdentifier("mcp.manage")
                }
            }.formStyle(.grouped)
        }
        .frame(width: 440, height: 420)
        .background(LLMiniUI.surfaceBase)
        .accessibilityIdentifier("composer.mcp.selection")
        .sheet(isPresented: $showsSettings) { SettingsView(initialSection: .mcp) }
        .sheet(item: $projectRequest) { request in
            MCPServersSheet(project: request.project, settings: projectSettings, mutationAllowed: { !isBusy && projectMutationAllowed() })
        }
        .onChange(of: project) { _, _ in projectRequest = nil }
        .task(id: project?.path) {
            loadedProject = nil; error = nil
            guard let project else { return }
            do {
                let value = try await Task.detached { try MCPServerPolicy.readConfiguration(policy: WorkspacePathPolicy(rootURL: project)) }.value
                if !Task.isCancelled { loadedProject = MCPComposerProjectSnapshot(project: project, snapshot: value); error = nil }
            } catch { if !Task.isCancelled { self.error = MCPToolResultText.diagnostic(error) } }
        }
    }
    @ViewBuilder private func serverItem(name: String, key: String, enabled: Bool, defaultSelected: Bool = false) -> some View {
        Toggle(isOn: Binding(get: { enabled && registry.selected(key, chat: thread.id, default: defaultSelected) }, set: { value in
            do { try registry.select(value, key: key, chat: thread.id); error = nil }
            catch { self.error = error.localizedDescription }
        })) { Text(verbatim: name) }
            .disabled(isBusy || !enabled).accessibilityIdentifier("mcp.select.\(key)")
        if registry.hasGrant(server: key, chat: thread.id) {
            Button { registry.revoke(server: key, chat: thread.id) } label: {
                Text("Revoke chat access: \(name)")
            }.accessibilityIdentifier("mcp.revoke.\(key)")
        }
    }
}
