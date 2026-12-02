import AppKit
import Observation
import SwiftUI

extension MCPServerState {
    var displayText: String {
        switch self {
        case .notStarted: String(localized: "Stopped")
        case .starting: String(localized: "Starting…")
        case .ready(let count): String(localized: "Running · Tools: \(Int64(count))")
        case .failed(let reason): String(localized: "Failed: \(reason)")
        }
    }

    /// A failure reason may carry the server's own output after this marker,
    /// on one line. Split at the first marker; an empty output is no output.
    static func failure(_ reason: String) -> (reason: String, output: String?) {
        guard let marker = reason.range(of: "\nServer output: ") else { return (reason, nil) }
        let output = String(reason[marker.upperBound...])
        return (String(reason[..<marker.lowerBound]), output.isEmpty ? nil : output)
    }

    /// The row's subtitle: a failure without the server's output.
    var rowText: String {
        if case .failed(let reason) = self { return Self.failed(Self.failure(reason).reason).displayText }
        return displayText
    }

    var serverOutput: String? {
        if case .failed(let reason) = self { return Self.failure(reason).output }
        return nil
    }
}

struct MCPEditRequest: Identifiable {
    let id = UUID()
    var server: MCPAppServer?
    var name = ""
    var command = ""
    var arguments: [String] = []
    var environment: [String: String] = [:]
    var publicEnvironmentKeys: Set<String> = []
    var readySetup: MCPReadySetup? = nil
    /// The ready entry a new server is added from; an edit keeps the saved one.
    var readyOrigin: MCPReadyOrigin? = nil

    init(server: MCPAppServer? = nil, name: String = "", command: String = "", arguments: [String] = [],
         environment: [String: String] = [:], publicEnvironmentKeys: Set<String> = [], readySetup: MCPReadySetup? = nil) {
        self.server = server; self.name = name; self.command = command; self.arguments = arguments
        self.environment = environment; self.publicEnvironmentKeys = publicEnvironmentKeys
        self.readySetup = readySetup ?? server?.readySetup
    }

    init(entry: MCPReadyEntry) {
        self.init(name: entry.name, command: entry.command, arguments: entry.arguments,
            environment: entry.environment, publicEnvironmentKeys: Set(entry.environment.keys), readySetup: entry.readySetup)
        readyOrigin = entry.origin
    }
}

struct MCPSettingsView: View {
    let registry: MCPAppRegistry
    var readyEntries: [MCPReadyEntry]? = nil
    /// The app skills a server row can be bound to.
    var skillLibrary: AppSkillLibrary? = nil
    @State private var edit: MCPEditRequest?
    @State private var launch: MCPAppServer?
    @State private var pendingRemoval: MCPAppServer?
    @State private var error: String?
    @State private var available: [MCPReadyEntry] = []
    @State private var testing = Set<UUID>()
    @State private var tests: [UUID: Task<Void, Never>] = [:]
    @State private var updating = Set<UUID>()
    /// The expanded tool lists, shared by the disclosure and Review tools.
    @State private var openTools = Set<UUID>()

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            LLMiniSheetSection(title: String(localized: "Connected servers")) {
                Text("Choose which servers a chat may use from its MCP menu, and how each one asks for permission.")
                    .font(LLMiniType.caption).foregroundStyle(LLMiniUI.textSecondary)
                    .fixedSize(horizontal: false, vertical: true)
                if registry.servers.isEmpty {
                    Label("No MCP servers connected", systemImage: "puzzlepiece.extension")
                        .font(LLMiniType.body).foregroundStyle(LLMiniUI.textSecondary)
                        .padding(.vertical, LLMiniUI.Space.three)
                }
                ForEach(registry.servers) { server in serverRow(server) }
                LLMiniSecondaryButton(title: String(localized: "Add custom MCP")) { edit = MCPEditRequest() }
                    .accessibilityIdentifier("mcp.addCustom")
                if let error = error ?? registry.storageError {
                    Text(verbatim: error).font(LLMiniType.caption).foregroundStyle(LLMiniUI.critical)
                        .textSelection(.enabled).accessibilityIdentifier("mcp.settings.error")
                }
            }
            LLMiniSheetSection(title: String(localized: "Ready to connect")) {
                Text("Available commands on this Mac. Adding a server does not run or download anything.")
                    .font(LLMiniType.caption).foregroundStyle(LLMiniUI.textSecondary)
                    .fixedSize(horizontal: false, vertical: true)
                ForEach(MCPReadyEntry.notConnected(available, servers: registry.servers)) { entry in
                    LLMiniSheetRow(title: entry.name, subtitle: entry.note) {
                        LLMiniSecondaryButton(title: String(localized: "Add")) {
                            edit = MCPEditRequest(entry: entry)
                        }
                        .accessibilityIdentifier("mcp.ready.\(entry.id)")
                    }
                }
                if MCPReadyEntry.notConnected(available, servers: registry.servers).isEmpty {
                    Text("No ready-made commands found. You can add a custom executable.")
                        .font(LLMiniType.caption).foregroundStyle(LLMiniUI.textTertiary)
                }
            }
        }
        .accessibilityIdentifier("settings.mcp")
        .sheet(item: $edit) { request in MCPServerEditor(registry: registry, request: request) }
        .sheet(item: $launch) { server in
            MCPTestLaunchSheet(server: server) {
                launch = nil
                test(server)
            }
        }
        .confirmationDialog("Remove MCP server?", isPresented: Binding(get: { pendingRemoval != nil }, set: { if !$0 { pendingRemoval = nil } }),
                            titleVisibility: .visible, presenting: pendingRemoval) { server in
            Button("Remove", role: .destructive) {
                perform { try registry.remove(server) }
                pendingRemoval = nil
            }
        } message: { server in
            Text(verbatim: Self.removalMessage(for: server))
        }
        .task {
            if let readyEntries { available = readyEntries }
            else { available = (try? await MCPReadyEntry.available()) ?? [] }
        }
        .onDisappear { for task in tests.values { task.cancel() } }
    }
    /// A saved server's variables for its row: names, and in clear only the
    /// values that change which code runs (read from the Keychain only then).
    static func variables(of server: MCPAppServer, in registry: MCPAppRegistry) -> [MCPLaunchVariable] {
        let names = server.environmentKeys
        guard names.contains(where: MCPLaunchEnvironment.changesCode) else {
            return names.sorted().map { MCPLaunchVariable(name: $0, value: nil, changesCode: false) }
        }
        let values = (try? registry.environment(for: server.id)) ?? [:]
        let publicKeys = Set(server.publicEnvironmentKeys ?? [])
        return names.sorted().map { name in
            let code = MCPLaunchEnvironment.changesCode(name)
            return MCPLaunchVariable(name: name, value: code ? MCPLaunchEnvironment.shownValue(
                name: name, isPublic: publicKeys.contains(name), environment: values) : nil, changesCode: code)
        }
    }

    private func serverRow(_ server: MCPAppServer) -> some View {
        let name = ApprovalPresentation.reviewText(server.name)
        return VStack(alignment: .leading, spacing: LLMiniUI.Space.md) {
            LLMiniSheetRow(title: name, subtitle: registry.states[server.routeName, default: .notStarted].rowText) {
                Toggle(isOn: Binding(get: { registry.servers.first(where: { $0.id == server.id })?.enabled ?? false },
                    set: { value in perform { try registry.setEnabled(value, server: server) } })) { EmptyView() }
                    .labelsHidden().toggleStyle(LLMiniToggleStyle())
                    .accessibilityLabel("Enable \(name)")
                    .accessibilityIdentifier("mcp.enabled.\(server.routeName)")
            }
            Text(verbatim: ApprovalPresentation.reviewText(server.launchDescription))
                .font(LLMiniType.monoSmall).foregroundStyle(LLMiniUI.textSecondary)
                .lineLimit(2).textSelection(.enabled)
            if let line = MCPLaunchEnvironment.line(Self.variables(of: server, in: registry)) {
                Text(verbatim: line).font(LLMiniType.monoSmall).foregroundStyle(LLMiniUI.textSecondary)
                    .lineLimit(3).textSelection(.enabled)
                    .accessibilityIdentifier("mcp.variables.\(server.routeName)")
            }
            if let entry = MCPReadyEntry.update(for: server, in: available) {
                // The variables the update adds; the row above already lists the others.
                let added = entry.environment.filter { !server.environmentKeys.contains($0.key) }
                MCPReadyUpdateLine(text: entry.updateOffer + (MCPLaunchEnvironment.line(MCPLaunchEnvironment.variables(
                    added, publicKeys: Set(added.keys))).map { " " + $0 } ?? ""),
                    updating: updating.contains(server.id)) { update(server, to: entry) }
                    .accessibilityIdentifier("mcp.update.\(server.routeName)")
            }
            if let output = registry.states[server.routeName]?.serverOutput {
                // The end of an error is the useful part: keep it, drop the start.
                Text(verbatim: Self.outputTail(output))
                    .font(LLMiniType.monoSmall).foregroundStyle(LLMiniUI.textSecondary)
                    .lineLimit(6).truncationMode(.head).fixedSize(horizontal: false, vertical: true)
                    .textSelection(.enabled)
                    // VoiceOver reads the whole output, not the shortened text.
                    .accessibilityRepresentation { Text(verbatim: output) }
                    .accessibilityIdentifier("mcp.server.output.\(server.routeName)")
            }
            MCPServerPermissionSection(registry: registry, serverID: server.id) { openTools.insert(server.id) }
            if let skillLibrary { MCPSkillRow(registry: registry, skillLibrary: skillLibrary, serverID: server.id) }
            if let catalog = registry.toolCatalog(scope: server.routeName) {
                MCPToolList(catalog: catalog, isExpanded: Binding(get: { openTools.contains(server.id) }, set: { expanded in
                    if expanded { openTools.insert(server.id) } else { openTools.remove(server.id) }
                })) { name, enabled in
                    perform { try registry.setToolEnabled(enabled, name: name, scope: catalog.scope, pin: catalog.pin) }
                }
            } else if !server.tools.isEmpty {
                DisclosureGroup(String(localized: "Tools: \(Int64(server.tools.count))")) {
                    ForEach(server.tools, id: \.self) { name in
                        HStack {
                            Text(verbatim: name).font(LLMiniType.monoSmall)
                            Text(MCPToolAccess.unknown.title).foregroundStyle(LLMiniUI.textSecondary)
                        }
                    }
                    Text("Test the connection to choose individual tools.")
                        .foregroundStyle(LLMiniUI.textSecondary)
                }.font(LLMiniType.caption)
            } else {
                Text("Tools: \(Int64(server.tools.count))").font(LLMiniType.caption).foregroundStyle(LLMiniUI.textSecondary)
            }
            HStack(spacing: LLMiniUI.Space.md) {
                LLMiniSecondaryButton(title: String(localized: "Test connection")) { launch = server }
                    .disabled(testing.contains(server.id))
                    .accessibilityIdentifier("mcp.test.\(server.routeName)")
                if testing.contains(server.id) { ProgressView().controlSize(.small) }
                Spacer(minLength: LLMiniUI.Space.md)
                LLMiniSecondaryButton(title: String(localized: "Edit")) { edit = MCPEditRequest(server: server) }
                LLMiniSecondaryButton(title: String(localized: "Remove"), isDestructive: true) { pendingRemoval = server }
            }
        }
        .padding(LLMiniUI.Space.three)
        .background(LLMiniUI.subtleFill, in: RoundedRectangle(cornerRadius: LLMiniUI.Radius.md))
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("mcp.server.\(server.routeName)")
    }
    /// About six lines of the row's monospaced text; longer output keeps its end.
    static func outputTail(_ output: String, limit: Int = 480) -> String {
        output.count <= limit ? output : "…" + output.suffix(limit - 1)
    }
    /// The removal dialog names the server being removed, verbatim.
    static func removalMessage(for server: MCPAppServer) -> String { server.name }
    private func perform(_ action: () throws -> Void) {
        do { try action(); error = nil } catch { self.error = error.localizedDescription }
    }
    /// Update changes only what an edit of the command would; nothing starts.
    private func update(_ server: MCPAppServer, to entry: MCPReadyEntry) {
        guard updating.insert(server.id).inserted else { return }
        Task { @MainActor in
            defer { updating.remove(server.id) }
            do { try await entry.update(server, in: registry); error = nil }
            catch { self.error = error.localizedDescription }
        }
    }
    private func test(_ server: MCPAppServer) {
        testing.insert(server.id)
        tests[server.id] = Task { @MainActor in
            defer { testing.remove(server.id); tests[server.id] = nil }
            await MCPConnectionTest.run(server: server, registry: registry)
        }
    }
}

/// One quiet line on a saved server: the app now ships a newer setup of the
/// ready entry the server was added from. Nothing changes until Update.
struct MCPReadyUpdateLine: View {
    let text: String
    var updating = false
    let update: () -> Void

    var body: some View {
        Button(action: update) {
            HStack(alignment: .firstTextBaseline, spacing: 7) {
                Circle().fill(LLMiniUI.accent).frame(width: 6, height: 6)
                    .alignmentGuide(.firstTextBaseline) { $0[VerticalAlignment.center] + 4 }
                    .accessibilityHidden(true)
                (Text(verbatim: text + " ")).font(.system(size: 12)).foregroundStyle(LLMiniUI.textMuted)
                + Text("Update").font(.system(size: 12, weight: .medium)).foregroundStyle(LLMiniUI.textPrimary).underline()
            }
            .fixedSize(horizontal: false, vertical: true)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .disabled(updating)
    }
}

struct MCPTestLaunchSheet: View {
    let server: MCPAppServer
    let launch: () -> Void
    @Environment(\.dismiss) private var dismiss
    var body: some View {
        VStack(spacing: 0) {
            LLMiniSheetHeader(title: String(localized: "Test connection"), scope: server.name)
            LLMiniSheetSection(title: String(localized: "Host process")) {
                Text("This starts the command with your Mac user permissions, initializes MCP, reads its tools, then stops it. Package launchers may download software. Continue only if you allow those downloads.")
                    .font(LLMiniType.body).fixedSize(horizontal: false, vertical: true)
                Text(verbatim: server.launchDescription)
                    .font(LLMiniType.monoSmall).textSelection(.enabled)
            }
            LLMiniSheetFooter(note: String(localized: "This approval applies to this launch only.")) {
                LLMiniSecondaryButton(title: String(localized: "Cancel")) { dismiss() }
                LLMiniPrimaryButton(title: String(localized: "Launch and test"), action: launch)
            }
        }.frame(width: LLMiniSheet.width).background(LLMiniUI.surfaceBase)
    }
}

struct MCPReadyEntry: Identifiable, Sendable {
    let id: String, name: String, command: String
    let arguments: [String]
    let note: String
    // Ready entries contain public configuration defaults, never credentials.
    var environment: [String: String] = [:]
    var readySetup: MCPReadySetup? = nil
    var validatedExecutable: String? = nil
    @MainActor
    static func available(path: String? = nil, resolveApplications: [URL]? = nil,
                          resolveLauncher: URL? = Bundle.main.url(forResource: "resolve-mcp", withExtension: "sh")) async throws -> [Self] {
        let resolvedPath: String
        if let path { resolvedPath = path } else { resolvedPath = try await MCPCommandResolver.loginPath() }
        var candidates: [Self] = [
            // `uv tool run` with a fixed package version and Python, so every
            // launch of this preset runs the same Blender MCP release. The
            // package was renamed from blender-mcp; 2.3.1 itself reads
            // BLENDER_HOST, BLENDER_PORT, BLENDER_MCP_SAFE_MODE and
            // DISABLE_TELEMETRY, and uv reads UV_PYTHON_PREFERENCE. A row saved
            // from an earlier preset keeps its command until its user chooses
            // Update (`earlierForms`); a row the user edited is never offered it.
            .init(id: "blender", name: "Blender", command: "uv", arguments: ["tool", "run", "--python", "3.11", "mcp-for-blender==2.3.1"],
                note: String(localized: "MCP for Blender 2.3.1 · Python 3.11. Start the matching Blender add-on on 127.0.0.1:9876. Safe mode is on; telemetry is off. Launching may download the package and Python."),
                environment: ["UV_PYTHON_PREFERENCE": "only-managed", "BLENDER_HOST": "127.0.0.1",
                    "BLENDER_PORT": "9876", "BLENDER_MCP_SAFE_MODE": "1", "DISABLE_TELEMETRY": "true"])
        ]
        // `node` runs npm's `npx-cli.js` at its real path, so these presets do
        // not depend on which `npx` alias comes first in PATH.
        if (try? MCPCommandResolver.resolve("node", path: resolvedPath)) != nil,
           let npx = try? MCPCommandResolver.resolve("npx", path: resolvedPath), npx.pathExtension == "js" {
            candidates += [
                .init(id: "filesystem", name: String(localized: "Files"), command: "node", arguments: [npx.path] + MCPReadySetup.folders.packageArguments,
                    note: "2.1.0 · Node ≥24 · " + String(localized: "Choose folder…"), readySetup: .folders),
                .init(id: "memory", name: String(localized: "Memory"), command: "node", arguments: [npx.path] + MCPReadySetup.memoryFile.packageArguments,
                    note: "2.0.1 · Node ≥24 · " + String(localized: "Save to a file (choose location)"), readySetup: .memoryFile)
            ]
        }
        var entries = candidates.compactMap { candidate -> Self? in
            guard let executable = try? MCPCommandResolver.resolve(candidate.command, path: resolvedPath) else { return nil }
            var entry = candidate
            entry.validatedExecutable = executable.path
            return entry
        }
        let applications = resolveApplications ?? [
            "com.blackmagic-design.DaVinciResolveAppStore",
            "com.blackmagic-design.DaVinciResolve"
        ].compactMap { NSWorkspace.shared.urlForApplication(withBundleIdentifier: $0) }
        if let launcher = resolveLauncher,
           let command = try? MCPCommandResolver.resolve(launcher.path, path: resolvedPath),
           let binary = applications.lazy.compactMap({ app in
               try? MCPCommandResolver.resolve(
                   app.appendingPathComponent("Contents/Applications/ResolveMCP").path, path: resolvedPath)
           }).first {
            entries.append(.init(id: "davinci-resolve", name: "DaVinci Resolve Studio",
                command: command.path, arguments: [binary.path],
                note: String(localized: "Uses Resolve’s built-in MCP. Launch Resolve and open a project before running scripts."),
                validatedExecutable: command.path))
        }
        return entries
    }
}

extension MCPToolAccess {
    var title: String {
        switch self {
        case .read: String(localized: "Read")
        case .write: String(localized: "Write")
        case .runsCode: String(localized: "Runs code")
        case .network: String(localized: "Network access")
        case .unknown: String(localized: "Unknown")
        }
    }
}

struct MCPToolList: View {
    let catalog: MCPToolCatalog
    let setEnabled: (String, Bool) -> Void
    private let isExpanded: Binding<Bool>?
    @State private var expanded: Bool

    init(catalog: MCPToolCatalog, initiallyExpanded: Bool = false, isExpanded: Binding<Bool>? = nil,
         setEnabled: @escaping (String, Bool) -> Void) {
        self.catalog = catalog; self.setEnabled = setEnabled; self.isExpanded = isExpanded
        _expanded = State(initialValue: initiallyExpanded)
    }

    var body: some View {
        DisclosureGroup(isExpanded: isExpanded ?? $expanded) {
            VStack(alignment: .leading, spacing: LLMiniUI.Space.md) {
                Text("Access estimates may be incomplete. Server hints are unverified and do not grant permissions.")
                    .font(LLMiniType.caption).foregroundStyle(LLMiniUI.textSecondary)
                    .fixedSize(horizontal: false, vertical: true)
                Text("Changing tool settings stops active runs that use this server.")
                    .font(LLMiniType.caption).foregroundStyle(LLMiniUI.textSecondary)
                    .fixedSize(horizontal: false, vertical: true)
                ForEach(catalog.tools) { tool in
                    VStack(alignment: .leading, spacing: LLMiniUI.Space.xs) {
                        Toggle(isOn: Binding(get: { catalog.enabled(tool) }, set: { setEnabled(tool.name, $0) })) {
                            Text(verbatim: ApprovalPresentation.reviewText(tool.name)).font(LLMiniType.monoSmall).lineLimit(2)
                        }
                        .toggleStyle(.checkbox).accessibilityIdentifier("mcp.tool.\(catalog.scope).\(tool.name)")
                        HStack(spacing: LLMiniUI.Space.md) {
                            ForEach(tool.access, id: \.self) { access in
                                Text(access.title).font(LLMiniType.caption)
                                    .foregroundStyle(access == .write || access == .runsCode ? LLMiniUI.warning : LLMiniUI.textSecondary)
                            }
                            if catalog.needsReview.contains(tool.name) {
                                Text("Needs review").font(LLMiniType.caption).foregroundStyle(LLMiniUI.warning)
                            }
                        }
                        if !tool.description.isEmpty {
                            Text(verbatim: ApprovalPresentation.reviewText(tool.description)).font(LLMiniType.caption).foregroundStyle(LLMiniUI.textSecondary)
                                .lineLimit(3).fixedSize(horizontal: false, vertical: true)
                        }
                        if catalog.needsReview.contains(tool.name) {
                            Text("New or changed tool. Review its access before enabling.")
                                .font(LLMiniType.caption).foregroundStyle(LLMiniUI.textSecondary)
                                .fixedSize(horizontal: false, vertical: true)
                        }
                    }
                    .padding(.vertical, LLMiniUI.Space.xs)
                }
            }.padding(.top, LLMiniUI.Space.md)
        } label: {
            Text("\(Int64(catalog.tools.count)) tools (\(Int64(catalog.writeCount)) write, \(Int64(catalog.readCount)) read)")
                .accessibilityIdentifier("mcp.toolList.\(catalog.scope)")
        }.font(LLMiniType.caption)
    }
}

/// The row's permission control, kept for as long as the row is shown.
struct MCPServerPermissionSection: View {
    @State private var control: MCPPermissionControl
    let openTools: () -> Void

    init(registry: MCPAppRegistry, serverID: UUID, openTools: @escaping () -> Void) {
        _control = State(initialValue: MCPPermissionControl(registry: registry, serverID: serverID))
        self.openTools = openTools
    }

    var body: some View { MCPPermissionRow(control: control, openTools: openTools) }
}

struct MCPEnvironmentEntry: Identifiable {
    let id = UUID()
    var name: String
    var originalName: String? = nil
    var value: String = ""
    var replaced = false
    var isSecret = true

    /// A pasted variable is a Secret row, except one that changes which code
    /// runs and whose name does not say it carries a credential.
    static func pasted(name: String, value: String) -> Self {
        Self(name: name, value: value, replaced: true,
             isSecret: MCPLaunchEnvironment.carriesCredential(name) || !MCPLaunchEnvironment.changesCode(name))
    }

    mutating func replace(with value: String) {
        self.value = value
        // Clearing an edit restores the saved-value placeholder. New rows may
        // still explicitly save an empty value; removing a saved row deletes it.
        replaced = originalName == nil || !value.isEmpty
    }

    static func initialValues(for request: MCPEditRequest) -> [Self] {
        if let server = request.server {
            return server.environmentKeys.map {
                Self(name: $0, originalName: $0, isSecret: !(server.publicEnvironmentKeys ?? []).contains($0))
            }
        }
        return request.environment.keys.sorted().map {
            Self(name: $0, value: request.environment[$0] ?? "", replaced: true,
                isSecret: !request.publicEnvironmentKeys.contains($0))
        }
    }
}

struct MCPServerEditor: View {
    let registry: MCPAppRegistry
    let request: MCPEditRequest
    @Environment(\.dismiss) private var dismiss
    @State private var name: String
    @State private var command: String
    @State private var arguments: String
    @State private var environment: [MCPEnvironmentEntry]
    @State private var error: String?
    @State private var saving = false
    @State private var task: Task<Void, Never>?
    @State private var pasted: String
    @State private var pasteStatus: PasteStatus?
    @FocusState private var pasteFocused: Bool
    private struct PasteStatus { let text: String; let failed: Bool }
    init(registry: MCPAppRegistry, request: MCPEditRequest, pasted: String = "") {
        self.registry = registry; self.request = request
        _pasted = State(initialValue: pasted)
        _name = State(initialValue: request.server?.name ?? request.name)
        _command = State(initialValue: request.server?.command ?? request.command)
        _arguments = State(initialValue: (request.server?.arguments ?? request.arguments).joined(separator: "\n"))
        _environment = State(initialValue: MCPEnvironmentEntry.initialValues(for: request))
    }
    var body: some View {
        VStack(spacing: 0) {
            LLMiniSheetHeader(title: request.server == nil ? String(localized: "Add custom MCP") : String(localized: "Edit MCP server"), scope: String(localized: "Available across chats"))
            ScrollView {
                VStack(alignment: .leading, spacing: 0) {
                    LLMiniSheetSection(title: String(localized: "Connection")) {
                        LLMiniSegmentedControl(selection: .constant(false), items: [
                            .init(value: false, title: String(localized: "Local command"), systemImage: "terminal"),
                            .init(value: true, title: String(localized: "Remote HTTP / SSE"), systemImage: "network", isEnabled: false)
                        ])
                        Text("Remote HTTP / SSE is not supported by the current runtime.")
                            .font(LLMiniType.caption).foregroundStyle(LLMiniUI.textTertiary)
                        pasteLine
                        TextField("Name", text: $name).accessibilityIdentifier("mcp.editor.name")
                        TextField("Command or absolute path", text: $command).accessibilityIdentifier("mcp.editor.command")
                        Text("Command names are resolved using your login PATH when saved.")
                            .font(LLMiniType.caption).foregroundStyle(LLMiniUI.textSecondary)
                    }
                    if let setup = request.readySetup {
                        LLMiniSheetSection(title: setup == .folders ? String(localized: "Files") : String(localized: "Memory")) {
                            LLMiniSecondaryButton(title: setup == .folders ? String(localized: "Choose folder…") : String(localized: "Save to a file (choose location)")) {
                                chooseStorage(setup)
                            }.accessibilityIdentifier("mcp.ready.storage")
                        }
                    }
                    LLMiniSheetSection(title: String(localized: "Arguments · one per line")) {
                        TextEditor(text: $arguments).font(LLMiniType.monoSmall).frame(height: LLMiniUI.fieldHeight * 3)
                            .accessibilityLabel("Arguments · one per line").accessibilityIdentifier("mcp.editor.arguments")
                    }
                    LLMiniSheetSection(title: String(localized: "Environment")) {
                        ForEach($environment) { $entry in
                            HStack(spacing: LLMiniUI.Space.md) {
                                TextField("Variable", text: $entry.name)
                                    .accessibilityIdentifier("mcp.environment.name")
                                // Saved values are loaded only on save. A public row must
                                // keep the same text control while typing or clearing an edit,
                                // otherwise replacing SecureField drops keyboard focus.
                                let value = Binding(get: { entry.value }, set: {
                                    entry.replace(with: $0)
                                })
                                if entry.isSecret {
                                    SecureField(entry.originalName == nil ? String(localized: "Value") : String(localized: "Saved value · leave blank to keep"), text: value)
                                } else {
                                    TextField(entry.originalName == nil ? String(localized: "Value") : String(localized: "Saved value · leave blank to keep"), text: value)
                                }
                                if MCPLaunchEnvironment.changesCode(entry.name) {
                                    Text(verbatim: MCPLaunchEnvironment.codeMark).font(LLMiniType.caption)
                                        .foregroundStyle(LLMiniUI.critical).fixedSize()
                                        .accessibilityIdentifier("mcp.environment.changesCode")
                                }
                                Toggle("Secret", isOn: $entry.isSecret)
                                    .toggleStyle(.checkbox).fixedSize()
                                    .accessibilityIdentifier("mcp.environment.secret")
                                Button {
                                    environment.removeAll { $0.id == entry.id }
                                } label: { Image(systemName: "minus.circle") }
                                    .buttonStyle(.plain).accessibilityLabel("Remove variable")
                            }
                        }
                        LLMiniSecondaryButton(title: String(localized: "Add variable")) {
                            environment.append(.init(name: "", replaced: true))
                        }
                        Text("Values are stored in Keychain. Unchanged values stay saved; remove a row to delete a variable.")
                            .font(LLMiniType.caption).foregroundStyle(LLMiniUI.textSecondary)
                            .fixedSize(horizontal: false, vertical: true)
                        Text("Mark credentials as Secret to hide them in tool output. Public settings such as host and port should stay unmarked.")
                            .font(LLMiniType.caption).foregroundStyle(LLMiniUI.textSecondary)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                    if let error { Text(verbatim: error).font(LLMiniType.caption).foregroundStyle(LLMiniUI.critical).padding(LLMiniUI.Space.three) }
                }.textFieldStyle(.roundedBorder)
            }
            LLMiniSheetFooter(note: String(localized: "Saving does not start the server or download anything. For a command given by name, LLMmini runs your login shell once to read its PATH.")) {
                if saving { ProgressView().controlSize(.small) }
                LLMiniSecondaryButton(title: String(localized: "Cancel")) { task?.cancel(); dismiss() }
                // Return in the paste field fills the form; it never saves it.
                LLMiniPrimaryButton(title: String(localized: "Save"), action: save)
                    .disabled(saving || name.isEmpty || command.isEmpty).keyboardShortcut(pasteFocused ? nil : .defaultAction)
            }
        }.frame(width: LLMiniSheet.width, height: 640).background(LLMiniUI.surfaceBase)
        .interactiveDismissDisabled(saving)
        .onDisappear { task?.cancel() }
    }
    /// One light line above Name: what a server's README gives, pasted, fills
    /// the fields below. Nothing is saved or started until Save.
    private var pasteLine: some View {
        VStack(alignment: .leading, spacing: LLMiniUI.Space.xs) {
            HStack(spacing: LLMiniUI.Space.md) {
                TextField("Paste a command or JSON configuration", text: $pasted, axis: .vertical)
                    .lineLimit(1...3)
                    .focused($pasteFocused).onSubmit(fillFromPaste)
                    .accessibilityIdentifier("mcp.editor.paste")
                LLMiniSecondaryButton(title: String(localized: "Fill in"), action: fillFromPaste)
                    .accessibilityIdentifier("mcp.editor.paste.fill")
            }
            if let pasteStatus {
                Text(verbatim: pasteStatus.text).font(LLMiniType.caption)
                    .foregroundStyle(pasteStatus.failed ? LLMiniUI.critical : LLMiniUI.textSecondary)
                    .fixedSize(horizontal: false, vertical: true)
                    .accessibilityIdentifier("mcp.editor.paste.status")
            }
        }
    }

    private func fillFromPaste() {
        guard !pasted.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { pasteStatus = nil; return }
        switch MCPServerImport.parse(pasted) {
        case .failure(let failure):
            pasteStatus = PasteStatus(text: failure.message, failed: true)
        case .success(let server):
            if let carried = server.name { name = carried }
            else if name.trimmingCharacters(in: .whitespaces).isEmpty { name = server.suggestedName }
            command = server.command
            arguments = server.arguments.joined(separator: "\n")
            // Pasted variables are new Secret rows; a row of the same name is replaced.
            let names = Set(server.environment.map(\.name))
            environment.removeAll { names.contains($0.name) }
            environment += server.environment.map { MCPEnvironmentEntry.pasted(name: $0.name, value: $0.value) }
            pasteStatus = PasteStatus(text: server.summary, failed: false)
        }
    }

    private func chooseStorage(_ setup: MCPReadySetup) {
        switch setup {
        case .folders:
            let panel = NSOpenPanel()
            panel.canChooseDirectories = true; panel.canChooseFiles = false; panel.allowsMultipleSelection = true
            guard panel.runModal() == .OK else { return }
            guard let script = (request.server?.arguments ?? request.arguments).first else { return }
            arguments = ([script] + setup.packageArguments + panel.urls.map { $0.resolvingSymlinksInPath().path }).joined(separator: "\n")
        case .memoryFile:
            let panel = NSSavePanel()
            panel.nameFieldStringValue = "memory.jsonl"
            guard panel.runModal() == .OK, let url = panel.url else { return }
            environment.removeAll { $0.name == "MEMORY_FILE_PATH" }
            environment.append(.init(name: "MEMORY_FILE_PATH", value: url.path, replaced: true, isSecret: false))
        }
    }

    private func save() {
        guard !saving else { return }
        saving = true
        task = Task { @MainActor in
            defer { saving = false }
            do {
                let previous = try request.server.map { try registry.environment(for: $0.id) } ?? [:]
                var values: [String: String] = [:]
                for entry in environment {
                    guard values[entry.name] == nil else { throw MCPRegistryError.fields }
                    values[entry.name] = entry.replaced ? entry.value : previous[entry.originalName ?? entry.name] ?? ""
                }
                let path: String
                do { path = try await MCPCommandResolver.registrationPath(for: command) }
                catch { try Task.checkCancellation(); throw error }
                try await registry.save(id: request.server?.id ?? UUID(), name: name, command: command,
                    arguments: arguments.isEmpty ? [] : arguments.components(separatedBy: "\n"), environment: values,
                    path: path, enabled: request.server?.enabled ?? true,
                    publicEnvironmentKeys: Set(environment.filter { !$0.isSecret }.map(\.name)), readySetup: request.readySetup,
                    readyOrigin: request.readyOrigin)
                dismiss()
            } catch { if !Task.isCancelled { self.error = error.localizedDescription } }
        }
    }
}

/// The three permission choices as the Settings row names them.
extension MCPServerPermission {
    var choiceTitle: String {
        switch self {
        case .askEveryTime: String(localized: "Ask every time")
        case .allowInThisChat: String(localized: "Allow in this chat")
        case .alwaysAllow: String(localized: "Always allow")
        }
    }

    var choiceExplanation: String {
        switch self {
        case .askEveryTime: String(localized: "Each launch and each tool call asks first.")
        case .allowInThisChat: String(localized: "Asks once in a chat, then runs without a question until the app quits.")
        case .alwaysAllow: String(localized: "The launch and the ticked tools run without a question. Switches back by itself if the server’s command, arguments or tools change.")
        }
    }
}

/// One server's permission in Settings: the choice, the one-time question
/// before Always allow, a choice that fell back by itself, and the tools
/// that need review. It follows the registry; it never stores anything else.
@MainActor @Observable
final class MCPPermissionControl {
    let registry: MCPAppRegistry
    let serverID: UUID
    /// The question before Always allow, while it is asked.
    var pendingConfirmation: MCPAlwaysAllowConfirmation?
    /// Why the last choice could not be stored.
    var error: String?
    /// Said once when the registry put the choice back to Ask every time.
    var fallbackNote: String?
    private var expected: MCPServerPermission?

    init(registry: MCPAppRegistry, serverID: UUID) {
        self.registry = registry; self.serverID = serverID
        expected = server.map(registry.permission(for:))
    }

    private var server: MCPAppServer? { registry.servers.first { $0.id == serverID } }

    var permission: MCPServerPermission { server.map(registry.permission(for:)) ?? .askEveryTime }

    var reviewHint: String? {
        guard let server else { return nil }
        let summary = registry.toolReviewSummary(for: server)
        guard summary.needsReviewCount > 0 else { return nil }
        let review = String(localized: "\(summary.needsReviewCount) tools need review after the server was updated.")
        let total = String(localized: "Total tools: \(summary.totalCount).")
        return review + " " + total
    }

    func choose(_ choice: MCPServerPermission) {
        guard let server else { return }
        error = nil; fallbackNote = nil; pendingConfirmation = nil
        guard choice == .alwaysAllow else { store(choice, server: server, confirmation: nil); return }
        guard let confirmation = registry.alwaysAllowConfirmation(for: server) else {
            error = String(localized: "Test the connection first: Always allow needs the server’s list of tools.")
            return
        }
        if ApprovalAlwaysAllow.needsConfirmation(confirmation) { pendingConfirmation = confirmation }
        else { store(.alwaysAllow, server: server, confirmation: confirmation) }
    }

    func confirm() {
        guard let confirmation = pendingConfirmation, let server else { return }
        pendingConfirmation = nil
        store(.alwaysAllow, server: server, confirmation: confirmation)
    }

    func cancel() { pendingConfirmation = nil }

    /// Reads the registry again: a remembered choice that is now Ask every
    /// time fell back by itself (the server's tools or launch changed).
    func refresh() {
        let current = permission
        if let expected, expected != .askEveryTime, current == .askEveryTime {
            fallbackNote = String(localized: "Back to Ask every time: the server’s tools or launch settings changed.")
        }
        expected = current
    }

    private func store(_ choice: MCPServerPermission, server: MCPAppServer, confirmation: MCPAlwaysAllowConfirmation?) {
        do {
            try registry.setPermission(choice, server: server, confirmation: confirmation)
            expected = permission
        } catch {
            self.error = error.localizedDescription
        }
    }
}

/// "Permissions: Ask every time ⌄", its menu, the question, the notes.
struct MCPPermissionRow: View {
    let control: MCPPermissionControl
    let openTools: () -> Void
    @State private var showsMenu = false

    var body: some View {
        let route = control.registry.servers.first { $0.id == control.serverID }?.routeName ?? ""
        VStack(alignment: .leading, spacing: 6) {
            HStack(alignment: .firstTextBaseline, spacing: 6) {
                Text("Permissions:").font(.system(size: 12.5)).foregroundStyle(LLMiniUI.textMuted)
                Button { showsMenu.toggle() } label: {
                    HStack(spacing: 4) {
                        Text(verbatim: control.permission.choiceTitle).font(.system(size: 12.5, weight: .medium))
                            .foregroundStyle(LLMiniUI.textPrimary)
                        Image(systemName: "chevron.down").font(.system(size: 8.5, weight: .semibold))
                            .foregroundStyle(LLMiniUI.textMuted)
                    }
                    .padding(.horizontal, 7).padding(.vertical, 2.5)
                    .background(showsMenu ? ApprovalPalette.quietButtonPressed : Color.clear,
                                in: RoundedRectangle(cornerRadius: 6, style: .continuous))
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .padding(.leading, -7)
                .accessibilityLabel(String(localized: "Permissions") + ": " + control.permission.choiceTitle)
                .accessibilityIdentifier("mcp.permission.\(route)")
                .popover(isPresented: $showsMenu, arrowEdge: .bottom) {
                    MCPPermissionMenuList(selected: control.permission, route: route) { choice in
                        showsMenu = false
                        control.choose(choice)
                    }
                }
            }
            if let confirmation = control.pendingConfirmation {
                MCPAlwaysAllowConfirmView(confirmation: confirmation, confirm: { control.confirm() }, cancel: { control.cancel() })
                    .padding(12)
                    .background(ApprovalPalette.sheet, in: RoundedRectangle(cornerRadius: 9, style: .continuous))
            }
            if let note = control.fallbackNote {
                Text(verbatim: note).font(.system(size: 12)).foregroundStyle(LLMiniUI.textMuted)
                    .fixedSize(horizontal: false, vertical: true)
                    .accessibilityIdentifier("mcp.permission.fallback.\(route)")
            }
            if let hint = control.reviewHint {
                Button(action: openTools) {
                    HStack(alignment: .firstTextBaseline, spacing: 7) {
                        Circle().fill(LLMiniUI.warning).frame(width: 6, height: 6)
                            .alignmentGuide(.firstTextBaseline) { $0[VerticalAlignment.center] + 4 }
                            .accessibilityHidden(true)
                        (Text(verbatim: hint + " ")).font(.system(size: 12)).foregroundStyle(LLMiniUI.textMuted)
                        + Text("Review tools").font(.system(size: 12, weight: .medium)).foregroundStyle(LLMiniUI.textPrimary).underline()
                    }
                    .fixedSize(horizontal: false, vertical: true)
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .accessibilityIdentifier("mcp.review.\(route)")
            }
            if let error = control.error {
                Text(verbatim: error).font(.system(size: 12)).foregroundStyle(LLMiniUI.critical)
                    .fixedSize(horizontal: false, vertical: true)
                    .textSelection(.enabled)
                    .accessibilityIdentifier("mcp.permission.error.\(route)")
            }
        }
        .onChange(of: control.permission) { _, _ in control.refresh() }
    }
}

/// "Skill: Automatic · davinci-resolve-mcp ⌄" and its menu, in the style of
/// the Permissions row. A choice is stored for later runs; nothing starts.
struct MCPSkillRow: View {
    let registry: MCPAppRegistry
    let skillLibrary: AppSkillLibrary
    let serverID: UUID
    @State private var showsMenu = false
    @State private var error: String?

    var body: some View {
        if let server = registry.servers.first(where: { $0.id == serverID }) {
            let presentation = MCPSkillChoicePresentation(server: server, enabledSkills: MCPSkillCandidate.enabled(in: skillLibrary.skills))
            VStack(alignment: .leading, spacing: 6) {
                HStack(alignment: .firstTextBaseline, spacing: 6) {
                    Text("Skill:").font(.system(size: 12.5)).foregroundStyle(LLMiniUI.textMuted)
                    Button { showsMenu.toggle() } label: {
                        HStack(spacing: 4) {
                            Text(verbatim: presentation.title).font(.system(size: 12.5, weight: .medium))
                                .foregroundStyle(LLMiniUI.textPrimary).lineLimit(1)
                            Image(systemName: "chevron.down").font(.system(size: 8.5, weight: .semibold))
                                .foregroundStyle(LLMiniUI.textMuted)
                        }
                        .padding(.horizontal, 7).padding(.vertical, 2.5)
                        .background(showsMenu ? ApprovalPalette.quietButtonPressed : Color.clear,
                                    in: RoundedRectangle(cornerRadius: 6, style: .continuous))
                        .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .padding(.leading, -7)
                    .accessibilityLabel(String(localized: "Skill") + ": " + presentation.title)
                    .accessibilityIdentifier("mcp.skill.\(server.routeName)")
                    .popover(isPresented: $showsMenu, arrowEdge: .bottom) {
                        MCPSkillMenuList(options: presentation.options, selected: server.skillChoice, route: server.routeName) { choice in
                            showsMenu = false
                            do { try registry.setSkill(choice, server: server); error = nil }
                            catch { self.error = error.localizedDescription }
                        }
                    }
                }
                if let error {
                    Text(verbatim: error).font(.system(size: 12)).foregroundStyle(LLMiniUI.critical)
                        .fixedSize(horizontal: false, vertical: true)
                        .accessibilityIdentifier("mcp.skill.error.\(server.routeName)")
                }
            }
        }
    }
}

/// Automatic, None and every enabled app skill; the current one ticked.
struct MCPSkillMenuList: View {
    let options: [MCPSkillChoicePresentation.Option]
    let selected: MCPServerSkillChoice
    var route = ""
    let choose: (MCPServerSkillChoice) -> Void
    @State private var hovered: String?

    private func isSelected(_ option: MCPSkillChoicePresentation.Option) -> Bool {
        if case .skill(let id, _) = option.choice, case .skill(let current, _) = selected { return id == current }
        return option.choice == selected
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            ForEach(options) { option in
                let highlighted = hovered == option.id
                Button { choose(option.choice) } label: {
                    HStack(alignment: .firstTextBaseline, spacing: 6) {
                        Text(verbatim: isSelected(option) ? "✓" : "").font(.system(size: 12)).frame(width: 12)
                        Text(verbatim: option.title).font(.system(size: 13)).lineLimit(1)
                    }
                    .foregroundStyle(highlighted ? LLMiniUI.onAccent : LLMiniUI.textPrimary)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(.horizontal, 8).padding(.vertical, 5)
                    .background(highlighted ? LLMiniUI.accent : Color.clear, in: RoundedRectangle(cornerRadius: 5, style: .continuous))
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .onHover { hovered = $0 ? option.id : (hovered == option.id ? nil : hovered) }
                .accessibilityIdentifier("mcp.skill.\(route).\(option.id)")
            }
        }
        .padding(5)
        .frame(width: 280)
    }
}

/// The three choices, each with its half-line; the current one ticked.
struct MCPPermissionMenuList: View {
    let selected: MCPServerPermission
    var route = ""
    let choose: (MCPServerPermission) -> Void
    @State private var hovered: MCPServerPermission?

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            ForEach(MCPServerPermission.allCases, id: \.self) { choice in
                let highlighted = hovered == choice
                Button { choose(choice) } label: {
                    HStack(alignment: .firstTextBaseline, spacing: 6) {
                        Text(verbatim: choice == selected ? "✓" : "").font(.system(size: 12)).frame(width: 12)
                        VStack(alignment: .leading, spacing: 1) {
                            Text(verbatim: choice.choiceTitle).font(.system(size: 13))
                            Text(verbatim: choice.choiceExplanation).font(.system(size: 11.5))
                                .foregroundStyle(highlighted ? LLMiniUI.onAccent : LLMiniUI.textMuted)
                                .fixedSize(horizontal: false, vertical: true)
                        }
                    }
                    .foregroundStyle(highlighted ? LLMiniUI.onAccent : LLMiniUI.textPrimary)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(.horizontal, 8).padding(.vertical, 5)
                    .background(highlighted ? LLMiniUI.accent : Color.clear, in: RoundedRectangle(cornerRadius: 5, style: .continuous))
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .onHover { hovered = $0 ? choice : (hovered == choice ? nil : hovered) }
                .accessibilityIdentifier("mcp.permission.\(route).\(choice.rawValue)")
            }
        }
        .padding(5)
        .frame(width: 360)
    }
}

/// The one-time question before Always allow, as Settings asks it.
struct MCPAlwaysAllowConfirmView: View {
    let confirmation: MCPAlwaysAllowConfirmation
    let confirm: () -> Void
    let cancel: () -> Void

    var body: some View {
        ApprovalAlwaysAllowQuestion(confirmation: confirmation, confirm: confirm, cancel: cancel)
            .accessibilityIdentifier("mcp.permission.question")
    }
}

extension MCPReadyEntry {
    /// This entry's launch as a saved server remembers it.
    var origin: MCPReadyOrigin {
        MCPReadyOrigin(entry: id, command: command, arguments: arguments, environmentKeys: environment.keys.sorted())
    }

    /// Launches earlier builds shipped for an entry, exactly as they were
    /// saved. A server saved before rows remembered their origin is
    /// recognised only by one of these. The first Blender preset,
    /// `uvx blender-mcp`, is left out: it is also the package's own README
    /// command, so a server typed by hand could not be told apart from it.
    static let earlierForms: [MCPReadyOrigin] = {
        let blender = ["BLENDER_HOST", "BLENDER_MCP_SAFE_MODE", "BLENDER_PORT", "DISABLE_TELEMETRY", "UV_PYTHON_PREFERENCE"]
        return [
            MCPReadyOrigin(entry: "blender", command: "uvx", arguments: ["--python", "3.11", "blender-mcp==1.9.1"], environmentKeys: blender),
            MCPReadyOrigin(entry: "blender", command: "uv", arguments: ["tool", "run", "--python", "3.11", "blender-mcp==1.9.1"],
                environmentKeys: blender)
        ]
    }()

    /// Where a saved server came from: its own mark, or an earlier shipped
    /// form it still runs exactly, with the same variable names. Nothing else.
    static func origin(of server: MCPAppServer) -> MCPReadyOrigin? {
        if let mark = server.readyOrigin { return mark }
        return earlierForms.first { form in
            server.invocationName == form.command && server.arguments == form.arguments
                && server.environmentKeys.sorted() == form.environmentKeys.sorted()
        }
    }

    /// The launch without what differs from Mac to Mac: an absolute path
    /// counts by its last component (a Node update moves npm's script).
    private static func shape(_ command: String, _ arguments: [String]) -> [String] {
        ([command] + arguments).map { $0.hasPrefix("/") ? URL(fileURLWithPath: $0).lastPathComponent : $0 }
    }

    /// The user has not changed the command or arguments the row began with.
    /// A Files row adds its chosen folders after the entry's arguments.
    static func isUnedited(_ server: MCPAppServer, origin: MCPReadyOrigin) -> Bool {
        let saved = shape(server.invocationName, server.arguments), created = shape(origin.command, origin.arguments)
        return server.readySetup == .folders ? saved.starts(with: created) : saved == created
    }

    /// The app's entry a row may move to: the row came from it, the user has
    /// not edited the row's launch, and the entry now launches something else.
    static func update(for server: MCPAppServer, in entries: [MCPReadyEntry]) -> MCPReadyEntry? {
        guard let origin = origin(of: server), isUnedited(server, origin: origin),
              let entry = entries.first(where: { $0.id == origin.entry }),
              shape(entry.command, entry.arguments) != shape(origin.command, origin.arguments)
                || entry.environment.keys.sorted() != origin.environmentKeys.sorted() else { return nil }
        return entry
    }

    /// The package an entry runs, as `name==version` (uv) or `name@version` (npm).
    static func package(in arguments: [String]) -> (name: String, version: String)? {
        for argument in arguments.reversed() where !argument.hasPrefix("/") && !argument.hasPrefix("-") {
            let parts: (Substring, Substring)?
            if let pin = argument.range(of: "==") { parts = (argument[..<pin.lowerBound], argument[pin.upperBound...]) }
            else if let at = argument.lastIndex(of: "@"), at != argument.startIndex {
                parts = (argument[..<at], argument[argument.index(after: at)...])
            } else { parts = nil }
            if let parts, !parts.0.isEmpty, parts.1.first?.isNumber == true { return (String(parts.0), String(parts.1)) }
        }
        return nil
    }

    /// The row's quiet line, with the package and version when the entry has them.
    var updateOffer: String {
        guard let package = Self.package(in: arguments) else { return String(localized: "A newer setup is available.") }
        return String(localized: "A newer setup is available: \(package.name) \(package.version).")
    }

    /// Moves a row to this entry as an edit of its command would: the same
    /// server, its name, its permission choice and the user's own variable
    /// values; the entry's command, arguments and default variables.
    @MainActor func update(_ server: MCPAppServer, in registry: MCPAppRegistry) async throws {
        guard let current = registry.servers.first(where: { $0.id == server.id }),
              let origin = Self.origin(of: current), origin.entry == id,
              Self.isUnedited(current, origin: origin) else { throw MCPRegistryError.fields }
        let saved = try registry.environment(for: current.id)
        let dropped = Set(origin.environmentKeys).subtracting(environment.keys)
        var values = saved.filter { !dropped.contains($0.key) }
        // Only a variable new in this entry is added; one the user deleted stays deleted.
        let added = Set(environment.keys).subtracting(origin.environmentKeys).subtracting(saved.keys)
        for key in added { values[key] = environment[key] }
        let publicKeys = Set(current.publicEnvironmentKeys ?? []).intersection(values.keys).union(added)
        let folders = current.readySetup == .folders ? Array(current.arguments.dropFirst(origin.arguments.count)) : []
        try await registry.save(id: current.id, name: current.name, command: command, arguments: arguments + folders,
            environment: values, path: current.loginPath, enabled: current.enabled, publicEnvironmentKeys: publicKeys,
            readySetup: readySetup ?? current.readySetup, readyOrigin: self.origin)
    }

    static func notConnected(_ entries: [MCPReadyEntry], servers: [MCPAppServer]) -> [MCPReadyEntry] {
        entries.filter { entry in
            !servers.contains { server in
                if let setup = entry.readySetup, setup == server.readySetup { return true }
                // A row from this entry that the user has not edited offers any newer setup itself.
                if let origin = origin(of: server), origin.entry == entry.id, isUnedited(server, origin: origin) { return true }
                guard let executable = entry.validatedExecutable, executable == server.command else { return false }
                if entry.readySetup == .folders { return server.arguments.starts(with: entry.arguments) }
                return server.arguments == entry.arguments
            }
        }
    }
}
