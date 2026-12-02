import Foundation

/// The app skill a saved MCP server works with. A server saved without a
/// choice, including every server saved by an older build, is Automatic.
enum MCPServerSkillChoice: Equatable, Sendable {
    case automatic
    /// The user chose no skill for this server.
    case noSkill
    /// One app-library skill by its stable identity; the name is for display.
    case skill(id: UUID, name: String)
}

extension MCPServerSkillChoice: Codable {
    private enum CodingKeys: String, CodingKey { case choice, id, name }

    /// Never fails: a value this build cannot read is Automatic, so one odd
    /// entry cannot make the whole registry unreadable.
    init(from decoder: Decoder) throws {
        let container = try? decoder.container(keyedBy: CodingKeys.self)
        switch try? container?.decode(String.self, forKey: .choice) {
        case "none": self = .noSkill
        case "skill":
            if let id = try? container?.decode(UUID.self, forKey: .id),
               let name = try? container?.decode(String.self, forKey: .name) {
                self = .skill(id: id, name: name)
            } else { self = .automatic }
        default: self = .automatic
        }
    }

    func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        switch self {
        case .automatic: try container.encode("automatic", forKey: .choice)
        case .noSkill: try container.encode("none", forKey: .choice)
        case .skill(let id, let name):
            try container.encode("skill", forKey: .choice)
            try container.encode(id, forKey: .id)
            try container.encode(name, forKey: .name)
        }
    }
}

/// An enabled app-library skill, as the binding rule sees it.
struct MCPSkillCandidate: Equatable, Sendable {
    let id: UUID
    let name: String

    init(id: UUID, name: String) { self.id = id; self.name = name }
    init(_ skill: InstalledAppSkill) { self.init(id: skill.id, name: skill.name) }

    static func enabled(in skills: [InstalledAppSkill]) -> [Self] {
        skills.filter(\.isEnabled).map(Self.init).sorted { $0.name < $1.name }
    }
}

/// Which enabled app skill names the same application as a server.
///
/// Conservative on purpose: every word of the skill's name, apart from
/// generic ones, must appear among the words of the server's name, its
/// executable and its package arguments, and exactly one skill may match.
enum MCPSkillMatch {
    /// Words that name no application.
    static let genericWords: Set<String> = [
        "mcp", "skill", "skills", "app", "apps", "application", "studio", "server", "servers",
        "tool", "tools", "for", "the", "and",
    ]
    /// Programs that start a server; they say nothing about its application.
    static let launchers: Set<String> = [
        "uv", "uvx", "npx", "node", "bun", "bunx", "deno", "pipx", "docker", "podman", "env", "sh", "bash", "zsh",
    ]

    static func words(_ text: String) -> [String] {
        text.lowercased().split { !($0.isLetter || $0.isNumber) }.map(String.init)
    }

    /// The words on the server's side. Folders (of the command and in path
    /// arguments, such as shared folders) and flags are left out.
    static func serverWords(_ server: MCPAppServer) -> Set<String> {
        var result = Set(words(server.name))
        for path in [server.command, server.effectiveLaunchPath, server.invocationName] {
            let executable = URL(fileURLWithPath: path).lastPathComponent
            let name = executable.lowercased()
            guard !launchers.contains(name), !name.hasPrefix("python") else { continue }
            result.formUnion(words(executable))
        }
        for argument in server.arguments where !argument.hasPrefix("-") && !isPath(argument) {
            result.formUnion(words(argument))
        }
        return result
    }

    private static func isPath(_ argument: String) -> Bool {
        argument.hasPrefix("/") || argument.hasPrefix("~") || argument.hasPrefix(".")
            || (argument.contains("/") && !argument.hasPrefix("@"))
    }

    static func automatic(for server: MCPAppServer, among skills: [MCPSkillCandidate]) -> MCPSkillCandidate? {
        let available = serverWords(server)
        let matches = skills.filter { skill in
            let required = Set(words(skill.name)).subtracting(genericWords)
            return !required.isEmpty && required.isSubset(of: available)
        }
        return matches.count == 1 ? matches[0] : nil
    }

    /// The skill a server uses now: an explicit choice only while that skill
    /// is enabled, never replaced by the automatic match.
    static func resolved(_ server: MCPAppServer, among skills: [MCPSkillCandidate]) -> MCPSkillCandidate? {
        switch server.skillChoice {
        case .automatic: automatic(for: server, among: skills)
        case .noSkill: nil
        case .skill(let id, _): skills.first { $0.id == id }
        }
    }
}

/// A server and the skill the model is told to read before using it, frozen
/// with the run (`MCPRunSystemSnapshot.skillBindings`).
struct MCPRunSkillBinding: Codable, Hashable, Sendable {
    /// The server's route name (`app_…`), which its tool names carry.
    let server: String
    let serverName: String
    let skill: String
}

enum MCPSkillBindingPolicy {
    /// The transcript line of a held call.
    static let noticeToolName = "mcp_skill_notice"

    /// Servers switched on in this run whose skill is enabled and present in
    /// the run's frozen skill snapshot, by the app skill's identity.
    static func bindings(servers: [MCPAppServer], liveServers: Set<String>, skills: [MCPSkillCandidate],
                         snapshot: WorkspaceSkillSnapshot) -> [MCPRunSkillBinding] {
        servers.compactMap { server in
            guard liveServers.contains(server.routeName),
                  let skill = MCPSkillMatch.resolved(server, among: skills),
                  let frozen = snapshot.availableSkills.first(where: {
                      $0.relativePath == "app-skills/\(skill.id.uuidString)/SKILL.md"
                  }) else { return nil }
            let name = server.name.split(whereSeparator: \.isWhitespace).joined(separator: " ")
            return MCPRunSkillBinding(server: server.routeName, serverName: name, skill: frozen.name)
        }
    }

    static func sentence(_ binding: MCPRunSkillBinding) -> String {
        "Before the first \(binding.serverName) tool call, read the skill \"\(binding.skill)\" with read_skill (all pages) and follow it."
    }

    /// The app's sentences come first, before the servers' own text.
    static func instructionBlock(_ base: String, bindings: [MCPRunSkillBinding]) -> String {
        bindings.isEmpty ? base : "\n\n" + bindings.map(sentence).joined(separator: "\n") + base
    }

    static func heldResult(_ binding: MCPRunSkillBinding) -> String {
        "Not sent to \(binding.serverName). First read the skill \"\(binding.skill)\": call read_skill with name \"\(binding.skill)\" and read all its pages. Then repeat this call."
    }

    /// A pre-provider refusal with no error: the model reads only the text,
    /// with no "declined, do not repeat" guidance, and nothing counts it as
    /// a success or as a failure of the server.
    static func heldOutcome(_ binding: MCPRunSkillBinding) -> AgentRuntime.ToolOutcome {
        AgentRuntime.ToolOutcome(kind: .policyRejected, payload: heldResult(binding), error: nil)
    }

    static func notice(_ binding: MCPRunSkillBinding) -> String {
        String(localized: "Before its first \(binding.serverName) call, the model was asked to read the skill “\(binding.skill)”.")
    }
}

/// What the server row's "Skill" menu shows.
struct MCPSkillChoicePresentation: Equatable {
    struct Option: Equatable, Identifiable {
        let id: String
        let title: String
        let choice: MCPServerSkillChoice
    }

    let title: String
    let options: [Option]

    init(server: MCPAppServer, enabledSkills: [MCPSkillCandidate]) {
        let match = MCPSkillMatch.automatic(for: server, among: enabledSkills)
        let automatic = String(localized: "Automatic") + " · " + (match?.name ?? String(localized: "None found"))
        let none = String(localized: "None")
        options = [Option(id: "automatic", title: automatic, choice: .automatic),
                   Option(id: "none", title: none, choice: .noSkill)]
            + enabledSkills.map { Option(id: $0.id.uuidString, title: $0.name, choice: .skill(id: $0.id, name: $0.name)) }
        switch server.skillChoice {
        case .automatic: title = automatic
        case .noSkill: title = none
        case .skill(let id, let name): title = enabledSkills.first { $0.id == id }?.name ?? name
        }
    }
}
