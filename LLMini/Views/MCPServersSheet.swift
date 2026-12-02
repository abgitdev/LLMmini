import AppKit
import SwiftUI

struct MCPServersRequest: Identifiable {
    let id = UUID()
    let project: URL
    let threadID: UUID
}

struct MCPServersSheet: View {
    let project: URL
    let settings: MCPProjectSettings
    var mutationAllowed: @MainActor () -> Bool
    var open: @MainActor (URL) -> Bool = { NSWorkspace.shared.open($0) }
    @Environment(\.dismiss) private var dismiss
    @State private var snapshot: MCPServerPolicy.ConfigurationSnapshot?
    @State private var loading = true
    @State private var reloadID = UUID()
    @State private var error: String?
    private var policy: WorkspacePathPolicy { WorkspacePathPolicy(rootURL: project) }
    static let example = Data("""
    {
      "servers": [
        { "name": "example", "executable": "tools/mcp-server", "arguments": [], "enabled": false }
      ]
    }

    """.utf8)
    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            Text("MCP servers").font(.headline)
            Text(verbatim: project.lastPathComponent).foregroundStyle(.secondary).lineLimit(1).help(project.path)
            ScrollView {
                VStack(alignment: .leading, spacing: 14) {
                    if loading { ProgressView().controlSize(.small) }
                    if let snapshot {
                        if snapshot.servers.isEmpty { Text("No MCP servers configured.").foregroundStyle(.secondary) }
                        ForEach(Array(snapshot.servers.enumerated()), id: \.offset) { _, server in
                            VStack(alignment: .leading, spacing: 5) {
                                Toggle(isOn: Binding(get: { settings.enabled(server, project: project) }, set: {
                                    if mutationAllowed() { settings.setEnabled($0, server: server.name, project: project) }
                                })) { Text(verbatim: server.name).lineLimit(1) }
                                .disabled(!mutationAllowed()).accessibilityIdentifier("mcp.enabled.\(server.name)")
                                Text(verbatim: ([server.executable] + server.arguments).joined(separator: " "))
                                    .font(.system(.caption, design: .monospaced)).textSelection(.enabled).lineLimit(3)
                                Text(status(settings.state(server: server.name, project: project, revision: snapshot.revision)))
                                    .font(.caption).foregroundStyle(.secondary)
                                    .accessibilityIdentifier("mcp.status.\(server.name)")
                                if let catalog = settings.registry.toolCatalog(scope: MCPAppRegistry.projectKey(project, name: server.name)) {
                                    MCPToolList(catalog: catalog) { name, enabled in
                                        guard mutationAllowed() else { return }
                                        do { try settings.registry.setToolEnabled(enabled, name: name, scope: catalog.scope, pin: catalog.pin); error = nil }
                                        catch { self.error = error.localizedDescription }
                                    }.disabled(!mutationAllowed())
                                }
                            }
                            .accessibilityElement(children: .contain)
                        }
                    }
                    if let error { Text(verbatim: error).font(.caption).foregroundStyle(.secondary).textSelection(.enabled) }
                }.frame(maxWidth: .infinity, alignment: .leading)
            }.frame(minHeight: 110, maxHeight: 300)
            Text("MCP launches always ask; tool calls use this chat’s server permissions.").font(.caption).foregroundStyle(.secondary)
            HStack {
                if snapshot?.exists != false {
                    Button("Open mcp.json", action: openFile).disabled(loading)
                        .accessibilityIdentifier("mcp.open")
                } else {
                    Button("Create mcp.json") { Task { await createFile() } }
                        .disabled(loading || !mutationAllowed()).accessibilityIdentifier("mcp.create")
                }
                Spacer()
                Button("Done") { dismiss() }.keyboardShortcut(.defaultAction)
            }
        }
        .padding(24).frame(width: 480)
        .accessibilityElement(children: .contain).accessibilityIdentifier("mcp.servers")
        .task { await reload() }
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.didBecomeActiveNotification)) { _ in Task { await reload() } }
    }
    private func status(_ state: MCPServerState) -> String {
        switch state {
        case .notStarted: String(localized: "Not started")
        case .starting: String(localized: "Starting…")
        case .ready(let count): String(localized: "Ready · Tools: \(Int64(count))")
        case .failed(let reason): String(localized: "Failed: \(reason)")
        }
    }
    @MainActor private func reload() async {
        let policy = policy, id = UUID()
        reloadID = id
        let worker = Task.detached(priority: .utility) { try MCPServerPolicy.readConfiguration(policy: policy) }
        do {
            let value = try await withTaskCancellationHandler { try await worker.value } onCancel: { worker.cancel() }
            guard !Task.isCancelled, reloadID == id else { return }
            snapshot = value; error = nil
        } catch {
            guard !Task.isCancelled, reloadID == id else { return }
            snapshot = nil; self.error = MCPToolResultText.diagnostic(error)
        }
        loading = false
    }
    @MainActor private func openFile() {
        do {
            _ = try policy.readFile(at: MCPServerPolicy.configurationPath, maximumBytes: 1)
            guard open(try policy.existingFileURL(for: MCPServerPolicy.configurationPath)) else {
                error = String(localized: "Could not open mcp.json."); return
            }
        } catch { self.error = String(localized: "Could not open mcp.json.") }
    }
    @MainActor private func createFile() async {
        guard mutationAllowed(), !loading else { return }
        loading = true
        let policy = policy
        let example = Self.example
        let worker = Task.detached(priority: .utility) { try policy.createFileExclusively(at: MCPServerPolicy.configurationPath, data: example) }
        do { _ = try await worker.value }
        catch { self.error = String(localized: "Could not create mcp.json.") }
        // A competing creator wins without losing a byte. Show its file too.
        let creationError = error
        await reload()
        if let creationError { error = creationError }
    }
}
