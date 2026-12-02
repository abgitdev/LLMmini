import Foundation
import CryptoKit

/// Preparation preserves each server's scope and keeps a private cwd separate
/// from workspace tool authority when the chat has no project.
@MainActor
struct MCPChatSession {
    /// The working folder an MCP server of a chat without a project runs in.
    static func workingFolder(chat: UUID) -> URL {
        FileManager.default.temporaryDirectory.appendingPathComponent("LLMini-MCP-working/" + chat.uuidString, isDirectory: true)
    }

    let policy: WorkspacePathPolicy
    let servers: [MCPServerPolicy.ValidatedServer]
    let status: MCPStatusSink
    let statusForLaunch: MCPLaunchStatusFactory
    let onTools: @Sendable (String, [String]) async -> Void
    let selectionKeys: [String: String]
    let isCurrent: @MainActor @Sendable (String) -> Bool
    var toolScopes: Set<String> { Set(servers.compactMap { selectionKeys[$0.configuration.name] }) }

    static func readOnlyFolderContext(settings: ChatRunSettings, project: WorkspacePathPolicy?, query: String) async throws -> ProjectContext.Snapshot? {
        guard !settings.agentMode, settings.computerAppAccess == nil, settings.projectContextEnabled, let project else { return nil }
        return try await ProjectContext.snapshot(policy: project, query: query)
    }

    static func prepare(settings: MCPProjectSettings, project: WorkspacePathPolicy?, chat: UUID, lane: UUID, defaultProjectSelected: Bool = true) async throws -> Self {
        let registry = settings.registry
        var servers: [MCPServerPolicy.ValidatedServer] = []
        var reporters: [String: MCPStatusSink] = [:]
        var keys: [String: String] = [:]
        var projectConfigurations: [String: MCPProjectConfiguration.Server] = [:]
        var projectRevision = ""
        if let project {
            let snapshot = try MCPServerPolicy.readConfiguration(policy: project)
            projectRevision = snapshot.revision
            var overrides = settings.enabledOverrides(project: project.workspaceRoot)
            for server in snapshot.servers {
                let key = MCPAppRegistry.projectKey(project.workspaceRoot, name: server.name)
                overrides[server.name] = settings.enabled(server, project: project.workspaceRoot)
                    && registry.selected(key, chat: chat, default: defaultProjectSelected)
                keys[server.name] = key
                projectConfigurations[server.name] = server
            }
            let reporter = settings.reporter(project: project.workspaceRoot, revision: snapshot.revision, lane: lane)
            servers = try await MCPServerPolicy.load(policy: project, enabledOverrides: overrides, configuration: snapshot, status: reporter)
            for server in servers { reporters[server.configuration.name] = reporter }
        }
        for index in servers.indices {
            let configuration = servers[index].configuration
            guard let key = keys[configuration.name], let project else { continue }
            try registry.configureTools(&servers[index], scope: key, isCurrent: {
                settings.enabled(configuration, project: project.workspaceRoot)
                    && registry.selected(key, chat: chat, default: defaultProjectSelected)
            })
        }
        let appServers = registry.servers.filter { $0.enabled && registry.selected($0.routeName, chat: chat) }
        for server in appServers {
            let report = registry.reporter(server: server, lane: lane)
            do { servers.append(try await registry.validated(server)) }
            catch { await report(server.routeName, .failed(error is MCPRegistryError ? error.localizedDescription : MCPToolResultText.diagnostic(error))); throw error }
            reporters[server.routeName] = report
            keys[server.routeName] = server.routeName
        }
        guard Set(servers.map { $0.configuration.name }).count == servers.count else {
            throw MCPRuntimeError.invalidConfiguration("MCP server names overlap")
        }
        // This directory is a process cwd, never passed to workspace tools.
        let cwd: WorkspacePathPolicy
        if let project { cwd = project }
        else {
            let url = Self.workingFolder(chat: chat)
            try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
            cwd = WorkspacePathPolicy(rootURL: url)
        }
        let capturedKeys = keys, capturedProject = projectConfigurations, capturedRevision = projectRevision
        let reports = MCPChatStatusRoutes(sinks: reporters)
        let launchStatus: MCPLaunchStatusFactory = { name in
            let sink: MCPStatusSink
            if let server = appServers.first(where: { $0.routeName == name }) {
                sink = registry.reporter(server: server, lane: lane)
            } else if let project, capturedProject[name] != nil {
                sink = settings.launchReporter(server: name, project: project.workspaceRoot, revision: capturedRevision, lane: lane)
            } else { sink = { _, _ in } }
            reports.sinks[name] = sink
            return sink
        }
        return Self(policy: cwd, servers: servers, status: { name, state in await reports.receive(name, state) },
            statusForLaunch: launchStatus,
            onTools: { name, tools in
                guard let server = appServers.first(where: { $0.routeName == name }) else { return }
                await MainActor.run { try? registry.recordTools(tools, server: server) }
            }, selectionKeys: keys, isCurrent: { name in
                guard let key = capturedKeys[name], registry.selected(key, chat: chat, default: key.hasPrefix("project:") && defaultProjectSelected) else { return false }
                if let captured = appServers.first(where: { $0.routeName == name }) {
                    return registry.servers.contains { $0.id == captured.id && $0.enabled && $0.command == captured.command
                        && $0.revision == captured.revision && $0.arguments == captured.arguments && $0.executableSHA256 == captured.executableSHA256
                        && $0.environmentKeys == captured.environmentKeys && $0.loginPath == captured.loginPath }
                }
                if let project, let server = capturedProject[name] {
                    return settings.enabled(server, project: project.workspaceRoot)
                }
                return false
            })
    }

    func toolAccess(registry: MCPAppRegistry, chat: UUID) -> MCPToolProvider.AccessScope {
        let keys = selectionKeys
        return { name, operation in
            guard let key = keys[name] else { throw MCPRuntimeError.protocolError("unknown MCP server access scope") }
            return try await registry.withAccess(server: key, chat: chat, operation: operation)
        }
    }

    func requestPermission(server name: String, launch: Bool, registry: MCPAppRegistry, chat: UUID,
                           ask: @MainActor ((@MainActor () -> Void)?, MCPAlwaysAllowOffer?) async -> Bool) async -> Bool {
        guard !Task.isCancelled, isCurrent(name), let authority = authority(server: name),
              let prepared = servers.first(where: { $0.configuration.name == name }) else { return false }
        let permission = registry.permissionForUse(prepared)
        let acceptsChatGrant = !launch || prepared.executableRoot != nil
        if permission == .alwaysAllow
            || (acceptsChatGrant && registry.permits(authority, chat: chat)) { return true }
        let offer = registry.alwaysAllowOffer(for: prepared, isCurrent: { isCurrent(name) })
        let chatGrant: (@MainActor () -> Void)?
        if acceptsChatGrant { chatGrant = { if isCurrent(name) { registry.grant(authority, chat: chat) } } }
        else { chatGrant = nil }
        guard await ask(chatGrant, offer), !Task.isCancelled, isCurrent(name) else { return false }
        if permission == .allowInThisChat, registry.permissionForUse(prepared) == .allowInThisChat {
            registry.grant(authority, chat: chat)
        }
        return true
    }

    func authority(server: String) -> String? {
        guard let value = servers.first(where: { $0.configuration.name == server }), let key = selectionKeys[server],
              let binding = try? MCPServerPolicy.capabilityBindings(for: [value]).first else { return nil }
        return key + "|" + binding.executableSHA256 + "|" + binding.argumentsSHA256
    }
}

/// Cleanup routes to the current launch; process callbacks retain their own
/// fenced sink so a dead process cannot overwrite a replacement's observation.
@MainActor
private final class MCPChatStatusRoutes {
    var sinks: [String: MCPStatusSink]
    init(sinks: [String: MCPStatusSink]) { self.sinks = sinks }
    func receive(_ name: String, _ state: MCPServerState) async { await sinks[name]?(name, state) }
}

@MainActor
enum MCPConnectionTest {
    typealias Factory = @Sendable (MCPServerPolicy.ValidatedServer, WorkspacePathPolicy, MCPStatusSink) async throws -> any MCPTransport

    /// Invoked only after the explicit launch sheet. Discovery always joins
    /// the process, including failures and cancellation; no tools are called.
    static func run(server: MCPAppServer, registry: MCPAppRegistry, factory: Factory? = nil) async {
        try? await registry.withAccess(server: server.routeName, chat: UUID()) {
            await runScoped(server: server, registry: registry, factory: factory)
        }
    }

    private static func runScoped(server: MCPAppServer, registry: MCPAppRegistry, factory: Factory?) async {
        let report = registry.reporter(server: server, lane: UUID())
        await report(server.routeName, .starting)
        var transport: (any MCPTransport)?
        var workingDirectory: URL?
        defer { if let workingDirectory { try? FileManager.default.removeItem(at: workingDirectory) } }
        do {
            let validated = try await registry.validated(server)
            guard registry.servers.contains(where: { $0.id == server.id && $0.revision == server.revision }) else { throw CancellationError() }
            let directory = FileManager.default.temporaryDirectory.appendingPathComponent("LLMini-MCP-test/" + UUID().uuidString, isDirectory: true)
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
            workingDirectory = directory
            let policy = WorkspacePathPolicy(rootURL: directory)
            let connected: any MCPTransport
            if let factory { connected = try await factory(validated, policy, report) }
            else {
                connected = try await MCPStdioTransport(server: validated, policy: policy,
                    onFailure: { reason in Task { await report(server.routeName, .failed(reason)) } },
                    onClosed: { Task { await report(server.routeName, .notStarted) } })
            }
            transport = connected
            let client = MCPClient(transport: connected, privateValues: validated.privateEnvironmentValues)
            try await client.initialize()
            let tools = try await client.listTools()
            try Task.checkCancellation()
            try validated.observeTools?(tools)
            try await (connected as? MCPStdioTransport)?.completeDiscovery()
            await report(server.routeName, .ready(tools.count))
            try await connected.closeAndWaitForTermination()
            await report(server.routeName, .notStarted)
        } catch {
            try? await transport?.closeAndWaitForTermination()
            if Task.isCancelled {
                await report(server.routeName, .notStarted)
            } else {
                let reason = await (transport as? MCPStdioTransport)?.startupFailureReason(error)
                    ?? (error is MCPRegistryError ? error.localizedDescription : MCPToolResultText.diagnostic(error))
                await report(server.routeName, .failed(reason))
            }
        }
    }
}
