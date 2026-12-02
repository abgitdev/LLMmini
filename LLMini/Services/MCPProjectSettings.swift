import Foundation
import Observation

enum MCPServerState: Equatable, Sendable {
    case notStarted, starting, ready(Int), failed(String)
}
typealias MCPStatusSink = @Sendable (String, MCPServerState) async -> Void
typealias MCPLaunchStatusFactory = @MainActor @Sendable (String) -> MCPStatusSink

/// App preferences never rewrite a project's configuration. Runtime status is
/// transient and fenced by lane/session/config revision, including late pumps.
@MainActor @Observable
final class MCPProjectSettings {
    let registry: MCPAppRegistry
    private static let key = "mcp.serverOverridesByProject"
    @ObservationIgnored private let defaults: UserDefaults?
    private var overrides: [String: [String: Bool]]
    private struct Session {
        let id: UUID
        let project: String
        let revision: String
        var states: [String: MCPServerState] = [:]
        var launchTokens: [String: UUID] = [:]
    }
    private var sessions: [UUID: Session] = [:]
    init(defaults: UserDefaults? = nil, registry: MCPAppRegistry? = nil) {
        self.registry = registry ?? MCPAppRegistry()
        self.defaults = defaults
        overrides = defaults?.dictionary(forKey: Self.key) as? [String: [String: Bool]] ?? [:]
    }
    func enabledOverrides(project: URL) -> [String: Bool] { overrides[project.path] ?? [:] }
    func enabled(_ server: MCPProjectConfiguration.Server, project: URL) -> Bool {
        enabledOverrides(project: project)[server.name] ?? server.enabled
    }
    func setEnabled(_ enabled: Bool, server: String, project: URL) {
        overrides[project.path, default: [:]][server] = enabled
        defaults?.set(overrides, forKey: Self.key)
        if !enabled { registry.revoke(server: MCPAppRegistry.projectKey(project, name: server)) }
    }
    func reporter(project: URL, revision: String, lane: UUID) -> MCPStatusSink {
        let id = UUID()
        sessions[lane] = Session(id: id, project: project.path, revision: revision)
        return { [weak self] name, state in
            await self?.receive(state, name: name, lane: lane, session: id)
        }
    }
    /// Replace only this server's launch observation. Other live servers in
    /// the same project/lane retain their states, and late old pumps lose authority.
    func launchReporter(server: String, project: URL, revision: String, lane: UUID) -> MCPStatusSink {
        if sessions[lane]?.project != project.path || sessions[lane]?.revision != revision {
            sessions[lane] = Session(id: UUID(), project: project.path, revision: revision)
        }
        let id = sessions[lane]!.id, token = UUID()
        sessions[lane]?.launchTokens[server] = token
        sessions[lane]?.states[server] = .notStarted
        return { [weak self] name, state in
            guard name == server else { return }
            await self?.receive(state, name: name, lane: lane, session: id, token: token)
        }
    }
    private func receive(_ state: MCPServerState, name: String, lane: UUID, session: UUID, token: UUID? = nil) {
        guard var value = sessions[lane], value.id == session,
              token == nil || value.launchTokens[name] == token else { return }
        if case .failed = value.states[name] { return } // terminal for this launch
        value.states[name] = state; sessions[lane] = value
    }
    func state(server: String, project: URL, revision: String) -> MCPServerState {
        let states = sessions.values.filter { $0.project == project.path && $0.revision == revision }.compactMap { $0.states[server] }
        if let ready = states.first(where: { if case .ready = $0 { true } else { false } }) { return ready }
        if states.contains(.starting) { return .starting }
        return states.first(where: { if case .failed = $0 { true } else { false } }) ?? .notStarted
    }
}
