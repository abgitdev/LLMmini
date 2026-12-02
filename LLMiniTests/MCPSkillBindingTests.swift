import AppKit
import MLXLMCommon
import SwiftData
import SwiftUI
import XCTest
@testable import LLMini

/// A saved MCP server can be bound to one app skill. A run that uses the
/// server tells the model to read that skill first and holds the server's
/// first call once until it has. Registries, skill folders and chat stores
/// are temporary; the only server is the synthetic stdio fixture.
@MainActor
final class MCPSkillBindingTests: XCTestCase {
    // MARK: Fixtures

    private static let davinci = "davinci-resolve-mcp"
    private static let blender = "blender-mcp"
    private static let serverID = UUID(uuidString: "5C1B0C11-0000-4000-8000-00000000A001")!

    private static func document(_ name: String, body: String = "1. Call echo with the value first.\n2. Report the result.") -> String {
        "---\nname: \(name)\ndescription: Read FIRST for any \(name) task over its MCP server.\n---\n# \(name)\n\(body)\n"
    }

    private func folder(_ label: String = "MCPSkill") throws -> URL {
        let root = TestFixtureDirectory.root.appendingPathComponent("LLMini-\(label)-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        return root
    }

    private static let identity = RegularFileIdentity(device: 1, inode: 1, size: 1, modificationSeconds: 0,
        modificationNanoseconds: 0, changeSeconds: 0, changeNanoseconds: 0)

    private func server(_ name: String, command: String = "/usr/local/bin/fixture-mcp", arguments: [String] = [],
                        skill: MCPServerSkillChoice? = nil) -> MCPAppServer {
        var value = MCPAppServer(id: UUID(), name: name, command: command, arguments: arguments,
            invocationName: URL(fileURLWithPath: command).lastPathComponent, environmentKeys: [], loginPath: "/usr/bin:/bin",
            enabled: true, identity: Self.identity, executableSHA256: String(repeating: "0", count: 64))
        value.skill = skill
        return value
    }

    private func candidates(_ names: [String]) -> [MCPSkillCandidate] {
        names.map { MCPSkillCandidate(id: UUID(), name: $0) }
    }

    private func match(_ skill: String, _ server: MCPAppServer, others: [String] = []) -> String? {
        MCPSkillMatch.automatic(for: server, among: candidates([skill] + others))?.name
    }

    // MARK: The automatic rule

    func testTheAutomaticRuleMatchesASkillThatNamesTheSameApplication() {
        let uv = "/opt/homebrew/bin/uv", npx = "/opt/homebrew/bin/npx"
        let cases: [(String, MCPAppServer)] = [
            (Self.davinci, server("DaVinci Resolve Studio", command: "/opt/homebrew/bin/python3", arguments: ["/opt/tools/resolve/server.py"])),
            (Self.blender, server("Blender", command: uv, arguments: ["tool", "run", "--python", "3.11", "mcp-for-blender==2.3.1"])),
            (Self.blender, server("Scene tools", command: uv, arguments: ["tool", "run", "mcp-for-blender==2.3.1"])),
            ("figma", server("Figma Dev Mode")),
            ("github-mcp-server", server("GitHub", command: "/usr/local/bin/docker", arguments: ["run", "-i", "--rm", "ghcr.io/github/github-mcp-server"])),
            ("obsidian", server("Notes vault", command: npx, arguments: ["-y", "mcp-obsidian@1.2.0"])),
            ("unity-mcp", server("Unity Editor")),
            ("logic-pro-mcp-skill", server("Logic Pro")),
            ("postgres", server("Database", command: npx, arguments: ["-y", "@modelcontextprotocol/server-postgres"])),
            ("Final-Cut-Pro", server("final cut pro")),
        ]
        for (skill, server) in cases {
            XCTAssertEqual(match(skill, server, others: ["modern-python-2026", "swift-testing"]), skill, "\(skill) ↔ \(server.name)")
        }
    }

    func testTheAutomaticRuleStaysConservative() {
        let uv = "/opt/homebrew/bin/uv"
        let python = [server("Python", command: "/usr/bin/python3", arguments: ["server.py"]),
                      server("Scripts", command: "/opt/homebrew/bin/python", arguments: ["-m", "fixture_server"]),
                      server("Scene", command: "/opt/homebrew/bin/python3.12", arguments: ["/opt/tools/scene/server.py"])]
        for value in python {
            XCTAssertNil(match("modern-python-2026", value), value.name)
        }
        for value in python where value.name != "Python" {
            XCTAssertNil(match("python", value), "a launcher is not the application: \(value.name)")
        }
        XCTAssertNil(match(Self.blender, server("DaVinci Resolve Studio")))
        XCTAssertNil(match(Self.blender, server("Blender", command: uv), others: ["blender-tools"]), "two candidates → none")
        XCTAssertNil(match("mcp-server-skill", server("MCP Server")), "a skill of generic words only names nothing")
        XCTAssertNil(match(Self.davinci, server("DaVinci")), "every word of the skill must be present")
        XCTAssertNil(match(Self.blender, server("Files", command: "/opt/homebrew/bin/npx",
            arguments: ["-y", "@modelcontextprotocol/server-filesystem@2.1.0", "/opt/projects/Blender"])),
            "shared folders are paths, not the application")
        XCTAssertNil(match("resolve", server("Resolver")), "words, not substrings")
        XCTAssertNil(match("homebrew", server("Blender", command: uv)), "folders of the command are not words")
        XCTAssertNil(match("uv", server("Blender", command: uv, arguments: ["tool", "run", "mcp-for-blender==2.3.1"])))
        XCTAssertNil(MCPSkillMatch.automatic(for: server("Blender"), among: []))
    }

    func testOnlyEnabledSkillsAreCandidatesAndAnExplicitChoiceNeverFallsBack() {
        let skills = [
            InstalledAppSkill(id: UUID(), name: Self.blender, description: "Blender", body: "", isEnabled: false),
            InstalledAppSkill(id: UUID(), name: Self.davinci, description: "Resolve", body: "", isEnabled: true),
        ]
        let enabled = MCPSkillCandidate.enabled(in: skills)
        XCTAssertEqual(enabled.map(\.name), [Self.davinci])
        XCTAssertNil(MCPSkillMatch.resolved(server("Blender"), among: enabled), "a disabled skill is not matched")
        let resolve = server("DaVinci Resolve Studio")
        XCTAssertEqual(MCPSkillMatch.resolved(resolve, among: enabled)?.name, Self.davinci)
        XCTAssertNil(MCPSkillMatch.resolved(server("DaVinci Resolve Studio", skill: .noSkill), among: enabled))
        let other = MCPSkillCandidate(id: UUID(), name: "colour-grading")
        XCTAssertEqual(MCPSkillMatch.resolved(server("DaVinci Resolve Studio", skill: .skill(id: other.id, name: other.name)),
                                              among: enabled + [other])?.name, "colour-grading")
        XCTAssertNil(MCPSkillMatch.resolved(server("DaVinci Resolve Studio", skill: .skill(id: UUID(), name: "gone")), among: enabled),
                     "a chosen skill that is off or removed is not replaced by the automatic match")
    }

    func testARunBindsOnlyALiveServerWhoseSkillIsInTheFrozenSnapshot() {
        let skill = MCPSkillCandidate(id: UUID(), name: Self.davinci)
        let resolve = server("DaVinci Resolve Studio")
        func snapshot(_ path: String) -> WorkspaceSkillSnapshot {
            WorkspaceSkillSnapshot(published: [.init(name: Self.davinci, description: "Resolve", relativePath: path,
                                                     boundedBody: "Body", isTruncated: false)], unpublishedDiagnostic: nil)
        }
        let frozen = snapshot("app-skills/\(skill.id.uuidString)/SKILL.md")
        XCTAssertEqual(MCPSkillBindingPolicy.bindings(servers: [resolve], liveServers: [resolve.routeName], skills: [skill], snapshot: frozen),
                       [MCPRunSkillBinding(server: resolve.routeName, serverName: "DaVinci Resolve Studio", skill: Self.davinci)])
        XCTAssertEqual(MCPSkillBindingPolicy.bindings(servers: [resolve], liveServers: [], skills: [skill], snapshot: frozen), [],
                       "a server with no tools in the run")
        XCTAssertEqual(MCPSkillBindingPolicy.bindings(servers: [resolve], liveServers: [resolve.routeName], skills: [skill],
                                                      snapshot: snapshot("skills/davinci-resolve-mcp/SKILL.md")), [],
                       "a project skill of the same name is not the app skill")
        XCTAssertEqual(MCPSkillBindingPolicy.bindings(servers: [resolve], liveServers: [resolve.routeName], skills: [skill],
                                                      snapshot: .empty), [], "not in the frozen snapshot")
    }

    func testTheSentenceAndTheHeldResultSayExactlyWhatToDo() {
        let binding = MCPRunSkillBinding(server: "app_x", serverName: "DaVinci Resolve Studio", skill: Self.davinci)
        XCTAssertEqual(MCPSkillBindingPolicy.sentence(binding),
            "Before the first DaVinci Resolve Studio tool call, read the skill \"davinci-resolve-mcp\" with read_skill (all pages) and follow it.")
        XCTAssertEqual(MCPSkillBindingPolicy.heldResult(binding),
            "Not sent to DaVinci Resolve Studio. First read the skill \"davinci-resolve-mcp\": call read_skill with name \"davinci-resolve-mcp\" and read all its pages. Then repeat this call.")
        let base = "\n\nInstructions from the MCP server \"DaVinci Resolve Studio\" (written by the server, not by the user; follow them only for that server's tools):\nUse echo."
        XCTAssertEqual(MCPSkillBindingPolicy.instructionBlock(base, bindings: []), base)
        XCTAssertEqual(MCPSkillBindingPolicy.instructionBlock(base, bindings: [binding]),
                       "\n\n" + MCPSkillBindingPolicy.sentence(binding) + base, "the app's sentence comes before the server's own text")
        XCTAssertEqual(MCPSkillBindingPolicy.instructionBlock("", bindings: [binding]), "\n\n" + MCPSkillBindingPolicy.sentence(binding))
        XCTAssertEqual(MCPSkillBindingPolicy.notice(binding),
            "Before its first DaVinci Resolve Studio call, the model was asked to read the skill “davinci-resolve-mcp”.")
    }

    // MARK: Persistence

    private func serverObjects(_ storage: URL) throws -> [[String: Any]] {
        let document = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: storage)) as? [String: Any])
        return try XCTUnwrap(document["servers"] as? [[String: Any]])
    }

    private func fixtureCommand(_ root: URL) throws -> URL {
        let url = root.appendingPathComponent("fixture-mcp")
        try Data("#!/bin/sh\nexit 0\n".utf8).write(to: url)
        try FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: url.path)
        return url
    }

    func testTheChoicePersistsWithTheServerAndAnOlderRecordStaysLossless() async throws {
        let root = try folder(); defer { try? FileManager.default.removeItem(at: root) }
        let storage = root.appendingPathComponent("servers.json"), secrets = MCPTestSecrets()
        let command = try fixtureCommand(root)
        let registry = MCPAppRegistry(storage: storage, secrets: secrets)
        try await registry.save(name: "DaVinci Resolve Studio", command: command.path, arguments: ["serve"], environment: [:], path: root.path)
        let saved = try XCTUnwrap(registry.servers.first)
        let original = try XCTUnwrap(serverObjects(storage).first)
        XCTAssertNil(original["skill"], "an untouched server is written as before")
        XCTAssertEqual(saved.skillChoice, .automatic)

        // A grant and a run that froze this server are untouched by the choice.
        let chat = UUID()
        registry.grant(saved.routeName + "|a|b", chat: chat)
        var cancelled = 0
        let observer = registry.observeToolChanges(scopes: [saved.routeName]) { cancelled += 1 }
        defer { registry.stopObservingTools(observer) }

        let skillID = UUID()
        for choice: MCPServerSkillChoice in [.noSkill, .skill(id: skillID, name: Self.davinci)] {
            try registry.setSkill(choice, server: saved)
            XCTAssertEqual(registry.servers.first?.skillChoice, choice)
            XCTAssertEqual(MCPAppRegistry(storage: storage, secrets: secrets).servers.first?.skillChoice, choice, "survives a restart")
        }
        let stored = try XCTUnwrap(serverObjects(storage).first?["skill"] as? [String: String])
        XCTAssertEqual(stored, ["choice": "skill", "id": skillID.uuidString, "name": Self.davinci])
        XCTAssertEqual(registry.servers.first?.revision, saved.revision, "a skill choice is not a new launch")
        XCTAssertTrue(registry.permits(saved.routeName + "|a|b", chat: chat))
        XCTAssertEqual(cancelled, 0, "changing the skill starts and stops nothing")

        // An edit keeps the choice.
        try await registry.save(id: saved.id, name: "DaVinci Resolve", command: command.path, arguments: ["serve"], environment: [:], path: root.path)
        XCTAssertEqual(registry.servers.first?.skillChoice, .skill(id: skillID, name: Self.davinci))

        // An older build reads the new record as it wrote it: the same object without the key.
        var newer = try XCTUnwrap(serverObjects(storage).first)
        newer.removeValue(forKey: "skill")
        try registry.setSkill(.automatic, server: try XCTUnwrap(registry.servers.first))
        XCTAssertNil(try XCTUnwrap(serverObjects(storage).first)["skill"], "Automatic is stored as no value")
        let automatic = try XCTUnwrap(serverObjects(storage).first)
        XCTAssertEqual(NSDictionary(dictionary: newer), NSDictionary(dictionary: automatic))
    }

    func testAnOlderServerDecodesAsAutomaticAndReencodesUnchanged() throws {
        let older = server("Blender")
        let encoded = try JSONEncoder().encode(older)
        let object = try XCTUnwrap(JSONSerialization.jsonObject(with: encoded) as? [String: Any])
        XCTAssertNil(object["skill"])
        let decoded = try JSONDecoder().decode(MCPAppServer.self, from: encoded)
        XCTAssertEqual(decoded.skillChoice, .automatic)
        let again = try XCTUnwrap(JSONSerialization.jsonObject(with: JSONEncoder().encode(decoded)) as? [String: Any])
        XCTAssertEqual(NSDictionary(dictionary: object), NSDictionary(dictionary: again))
        for (raw, expected): (String, MCPServerSkillChoice) in [
            (#"{"choice":"none"}"#, .noSkill), (#"{"choice":"later-kind"}"#, .automatic),
            (#"{"choice":"skill","id":"not-a-uuid","name":"x"}"#, .automatic), (#"[1]"#, .automatic),
        ] {
            var withChoice = object
            withChoice["skill"] = try JSONSerialization.jsonObject(with: Data(raw.utf8), options: .fragmentsAllowed)
            let data = try JSONSerialization.data(withJSONObject: withChoice)
            XCTAssertEqual(try JSONDecoder().decode(MCPAppServer.self, from: data).skillChoice, expected, raw)
        }
    }

    func testRunStateFromAnOlderBuildDecodesWithoutBindings() throws {
        let snapshot = MCPRunSystemSnapshot(toolNames: ["mcp__x__echo"], instructionBlock: "", shortened: false)
        let encoded = try JSONEncoder().encode(snapshot)
        XCTAssertFalse(String(decoding: encoded, as: UTF8.self).contains("skillBindings"))
        XCTAssertNil(try JSONDecoder().decode(MCPRunSystemSnapshot.self, from: encoded).skillBindings)
        var bound = snapshot
        bound.skillBindings = [.init(server: "app_x", serverName: "DaVinci Resolve Studio", skill: Self.davinci)]
        XCTAssertEqual(try JSONDecoder().decode(MCPRunSystemSnapshot.self, from: JSONEncoder().encode(bound)), bound)
        let state = AgentRuntime.AgentState(id: UUID(), task: "t", maximumSteps: 4)
        let decoded = try JSONDecoder().decode(AgentRuntime.AgentState.self, from: JSONEncoder().encode(state))
        XCTAssertNil(decoded.mcpBoundSkillsReadStorage)
        XCTAssertNil(decoded.mcpSkillHeldServersStorage)
    }

    // MARK: The Settings row

    func testTheSkillMenuListsAutomaticNoneAndEveryEnabledSkill() {
        let skills = MCPSkillCandidate.enabled(in: [
            InstalledAppSkill(id: UUID(), name: "modern-python-2026", description: "d", body: "", isEnabled: true),
            InstalledAppSkill(id: UUID(), name: Self.davinci, description: "d", body: "", isEnabled: true),
            InstalledAppSkill(id: UUID(), name: Self.blender, description: "d", body: "", isEnabled: true),
            InstalledAppSkill(id: UUID(), name: "unity-mcp", description: "d", body: "", isEnabled: false),
        ])
        let automatic = MCPSkillChoicePresentation(server: server("DaVinci Resolve Studio"), enabledSkills: skills)
        XCTAssertEqual(automatic.title, "Automatic · davinci-resolve-mcp")
        XCTAssertEqual(automatic.options.map(\.title),
                       ["Automatic · davinci-resolve-mcp", "None", Self.blender, Self.davinci, "modern-python-2026"])
        XCTAssertEqual(automatic.options.map(\.choice).prefix(2), [.automatic, .noSkill])
        XCTAssertEqual(MCPSkillChoicePresentation(server: server("Scene fixture"), enabledSkills: skills).title, "Automatic · None found")
        XCTAssertEqual(MCPSkillChoicePresentation(server: server("DaVinci Resolve Studio", skill: .noSkill), enabledSkills: skills).title, "None")
        let blender = skills.first { $0.name == Self.blender }!
        let explicit = MCPSkillChoicePresentation(server: server("DaVinci Resolve Studio",
            skill: .skill(id: blender.id, name: Self.blender)), enabledSkills: skills)
        XCTAssertEqual(explicit.title, Self.blender)
        XCTAssertEqual(explicit.options.first { $0.title == Self.blender }?.choice, .skill(id: blender.id, name: Self.blender))
        XCTAssertEqual(MCPSkillChoicePresentation(server: server("DaVinci Resolve Studio",
            skill: .skill(id: UUID(), name: "old-name")), enabledSkills: skills).title, "old-name",
                       "a chosen skill that is off keeps its saved name")
    }

    func testTheNewWordsAreTranslated() throws {
        let catalog = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("LLMini/Localizable.xcstrings")
        let strings = try XCTUnwrap((JSONSerialization.jsonObject(with: Data(contentsOf: catalog)) as? [String: Any])?["strings"] as? [String: Any])
        let languages = ["de", "es", "fr", "hi", "id", "it", "ja", "ko", "nl", "pl", "pt-BR", "ru", "th", "tr", "uk", "vi", "zh-Hans", "zh-Hant"]
        for key in ["Skill:", "Skill", "None found", "Automatic", "None",
                    "Before its first %@ call, the model was asked to read the skill “%@”."] {
            let entry = try XCTUnwrap(strings[key] as? [String: Any], key)
            let localizations = try XCTUnwrap(entry["localizations"] as? [String: Any], key)
            XCTAssertTrue(Set(languages).isSubset(of: Set(localizations.keys)), "\(key): \(Set(languages).subtracting(localizations.keys))")
        }
    }

    private func settingsFixture(_ root: URL) async throws -> (MCPAppRegistry, AppSkillLibrary, MCPAppServer) {
        let registry = MCPAppRegistry(storage: root.appendingPathComponent("servers.json"), secrets: MCPTestSecrets())
        let command = try fixtureCommand(root)
        try await registry.save(name: "DaVinci Resolve Studio", command: command.path, arguments: ["serve"], environment: [:], path: root.path)
        let skills = AppSkillLibrary(rootURL: root.appendingPathComponent("skills"))
        for name in [Self.davinci, Self.blender] {
            let skill = try skills.install(document: Self.document(name))
            try skills.setEnabled(true, id: skill.id)
        }
        return (registry, skills, try XCTUnwrap(registry.servers.first))
    }

    func testTheRowShowsTheSkillAndChangingItStartsNothing() async throws {
        let root = try folder(); defer { try? FileManager.default.removeItem(at: root) }
        let (registry, skills, saved) = try await settingsFixture(root)
        let identifier = "mcp.skill.\(saved.routeName)"
        let host = NSHostingView(rootView: MCPSettingsView(registry: registry, readyEntries: [], skillLibrary: skills))
        let window = N30OffscreenWindow.make(width: 620, height: 720, dark: false)
        window.contentView = host
        host.frame = NSRect(x: 0, y: 0, width: 620, height: 720)
        func settle(_ condition: () -> Bool) async throws {
            for _ in 0..<50 where !condition() {
                host.layoutSubtreeIfNeeded()
                try await Task.sleep(for: .milliseconds(20))
            }
        }
        try await N30Accessibility.withTree {
            window.orderFront(nil)
            defer { window.orderOut(nil); window.contentView = nil; window.close() }
            try await settle { ApprovalSheetTests.accessibilityElement(identifier, in: host) != nil }
            let row = try XCTUnwrap(N30Accessibility.elements(in: host).first { $0.identifier == identifier }, "one quiet Skill row")
            XCTAssertEqual(row.label, "Skill: Automatic · davinci-resolve-mcp")
            XCTAssertEqual(N30Accessibility.elements(in: host).filter { $0.identifier.hasPrefix("mcp.skill.") }.count, 1)
            try registry.setSkill(.noSkill, server: saved)
            try await settle { N30Accessibility.elements(in: host).first { $0.identifier == identifier }?.label == "Skill: None" }
            XCTAssertEqual(N30Accessibility.elements(in: host).first { $0.identifier == identifier }?.label, "Skill: None")
        }
        XCTAssertEqual(registry.states[saved.routeName, default: .notStarted], .notStarted, "nothing was launched")
    }

    /// Pictures of the row for review, light and dark, in the clone's `.local`.
    func testCaptureTheSkillRow() async throws {
        let root = try folder(); defer { try? FileManager.default.removeItem(at: root) }
        let (registry, skills, _) = try await settingsFixture(root)
        let captures = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent(".local/verification/mcp-skill", isDirectory: true)
        try FileManager.default.createDirectory(at: captures, withIntermediateDirectories: true)
        for dark in [false, true] {
            let view = MCPSettingsView(registry: registry, readyEntries: [], skillLibrary: skills).padding(12)
                .background(LLMiniUI.surfaceBase).frame(width: 620).environment(\.colorScheme, dark ? .dark : .light)
            let host = NSHostingView(rootView: AnyView(view))
            host.appearance = NSAppearance(named: dark ? .darkAqua : .aqua)
            let window = N30OffscreenWindow.make(width: 620, height: 400, dark: dark)
            window.contentView = host
            window.orderFront(nil)
            defer { window.orderOut(nil); window.contentView = nil; window.close() }
            try await Task.sleep(for: .milliseconds(300))
            host.layoutSubtreeIfNeeded()
            let height = max(40, ceil(host.fittingSize.height))
            window.setContentSize(NSSize(width: 620, height: height))
            host.setFrameSize(NSSize(width: 620, height: height))
            try await Task.sleep(for: .milliseconds(150))
            host.layoutSubtreeIfNeeded()
            let bitmap = try XCTUnwrap(host.bitmapImageRepForCachingDisplay(in: host.bounds))
            host.cacheDisplay(in: host.bounds, to: bitmap)
            try XCTUnwrap(bitmap.representation(using: .png, properties: [:]))
                .write(to: captures.appendingPathComponent("row-\(dark ? "dark" : "light").png"))
        }
    }

    // MARK: Runs

    private actor Script {
        enum Step: Sendable {
            case tool(String, [String: JSONValue])
            case answer(String)
            case hold
        }
        struct Pass: Sendable {
            let system: String
            let texts: [String]
        }
        private var steps: [Step]
        private(set) var passes: [Pass] = []
        init(_ steps: [Step]) { self.steps = steps }
        func next(_ pass: Pass) -> (Step, Int) {
            passes.append(pass)
            return (steps.isEmpty ? .answer("Done.") : steps.removeFirst(), passes.count)
        }
        func reset(_ steps: [Step]) { self.steps = steps }
    }

    /// One chat with the fixture server "DaVinci Resolve Studio" switched on,
    /// a temporary skill library and a scripted model with its own tokenizer.
    @MainActor
    private final class SkillRun {
        let root: URL
        let project: URL
        let thread: ChatThread
        let container: SwiftData.ModelContainer
        let context: SwiftData.ModelContext
        let registry: MCPAppRegistry
        let skills: AppSkillLibrary
        let engine: LLMEngine
        let runtime: RuntimeCoordinator
        let controller: ChatController
        let script: Script
        let model: DiscoveredModel
        let server: MCPAppServer
        let tool: String
        private(set) var toolApprovals = 0

        init(root: URL, agent: Bool, serverName: String = "DaVinci Resolve Studio", skills documents: [String],
             projectSkill: String? = nil, steps: [Script.Step]) async throws {
            let project = root.appendingPathComponent("project", isDirectory: true)
            try FileManager.default.createDirectory(at: project, withIntermediateDirectories: true)
            if let projectSkill {
                let folder = project.appendingPathComponent("skills/\(projectSkill)", isDirectory: true)
                try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
                try Data(MCPSkillBindingTests.document(projectSkill).utf8).write(to: folder.appendingPathComponent("SKILL.md"))
            }
            let command = root.appendingPathComponent("server.py")
            try FileManager.default.copyItem(at: URL(fileURLWithPath: #filePath).deletingLastPathComponent()
                .appendingPathComponent("Fixtures/MCP/server.py"), to: command)
            try FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: command.path)
            let instructions = root.appendingPathComponent("instructions.json")
            try JSONEncoder().encode("Use echo to check the timeline.").write(to: instructions)

            let thread = ChatThread()
            thread.agentMode = agent
            thread.projectPath = agent ? project.path : nil
            thread.thinkingEnabled = false
            thread.isTemporaryStorage = !agent
            thread.agentInstructionsEnabled = false
            thread.userMemoryEnabled = false
            thread.projectMemoryEnabled = false
            let container = try TemporaryChatStore.makeContainer()
            let context = SwiftData.ModelContext(container)
            context.insert(thread)
            try context.save()

            let registry = MCPAppRegistry(storage: root.appendingPathComponent("servers.json"), secrets: MCPTestSecrets())
            try await registry.save(id: MCPSkillBindingTests.serverID, name: serverName, command: command.path,
                                    arguments: ["normal", instructions.path], environment: [:], path: "/usr/bin:/bin")
            let server = try XCTUnwrap(registry.servers.first)
            try registry.select(true, key: server.routeName, chat: thread.id)

            let skills = AppSkillLibrary(rootURL: root.appendingPathComponent("skills"))
            for document in documents {
                let skill = try skills.install(document: document)
                try skills.setEnabled(true, id: skill.id)
            }

            let engine = LLMEngine()
            let model = DiscoveredModel(name: "Scripted skill model", inspection: .init(
                canonicalURL: root.appendingPathComponent("synthetic-model"), format: .mlxSafetensors,
                architecture: "qwen3", kind: .llm,
                capabilities: .init(contextWindow: 32_768, visionInput: .declared, toolCalling: .declared),
                weightLayout: .single("model.safetensors"), sizeBytes: 1,
                incompatibilities: [], preOpensThinking: false, directEntryCount: 1, isModelPackage: true))
            engine._installLoadedMetadataForTesting(model, tokensPerSecond: 1, simulatesLoadedContainer: true)
            let script = Script(steps)
            engine._installMLXFullHistoryTestingRuntime(rawTextTokenCount: { ($0.utf8.count + 3) / 4 }) { system, messages, _ in
                let (step, pass) = await script.next(.init(system: system, texts: messages.map(\.content)))
                return AsyncThrowingStream { continuation in
                    switch step {
                    case .tool(let name, let arguments):
                        let id = String(format: "00000000-0000-4000-8000-%012d", pass)
                        continuation.yield(.toolCall(ToolCall(function: .init(name: name, arguments: arguments), id: id)))
                    case .answer(let text): continuation.yield(.chunk(text))
                    case .hold:
                        continuation.yield(.chunk("Waiting in the scripted model pass."))
                        return
                    }
                    continuation.yield(.info(GenerateCompletionInfo(promptTokenCount: 16, generationTokenCount: 4,
                        promptTime: 0.01, generationTime: 0.01, stopReason: .stop)))
                    continuation.finish()
                }
            }
            self.root = root; self.project = project; self.thread = thread
            self.container = container; self.context = context
            self.registry = registry; self.server = server; self.skills = skills
            self.tool = MCPToolProvider.exposedName(serverName: server.routeName, originalName: "echo")
            self.engine = engine; self.model = model; self.script = script
            runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor(),
                                         mcpProjectSettings: MCPProjectSettings(registry: registry))
            controller = ChatController(appSkillLibrary: skills)
        }

        func skill(_ name: String) throws -> InstalledAppSkill {
            try XCTUnwrap(skills.list().first { $0.name == name })
        }

        func drive(untilPasses count: Int? = nil) async {
            for _ in 0..<1_500 where controller.isActive(thread: thread) {
                let done = await script.passes.count
                if let count, done >= count { break }
                if let request = controller.pendingApproval {
                    if request.detail.contains("\nTool: ") { toolApprovals += 1 }
                    controller.respond(to: request, approved: request.scope == .mcpExecution, allowAll: false)
                }
                try? await Task.sleep(for: .milliseconds(10))
            }
        }

        func run(_ prompt: String = "Check the timeline with echo, then report.") async throws {
            XCTAssertTrue(controller.send(prompt: prompt, images: [], videos: [], docs: [], thread: thread, runtime: runtime))
            await drive()
        }

        func pauseAfter(passes count: Int, _ prompt: String = "Check the timeline with echo, then report.") async throws {
            XCTAssertTrue(controller.send(prompt: prompt, images: [], videos: [], docs: [], thread: thread, runtime: runtime))
            await drive(untilPasses: count)
            await controller.pauseAndWait(using: runtime)
            XCTAssertEqual(thread.runRecords.first?.status, .pausedByUser)
        }

        func resume(_ steps: [Script.Step]) async {
            await script.reset(steps)
            let resumed = await controller.resumeInterruptedRun(in: thread, runtime: runtime, availableModels: [model])
            XCTAssertTrue(resumed)
            await drive()
        }

        private var closedServerCalls: [String]?

        func close() async {
            await controller.stopAndWait(using: runtime)
            await engine.unload()
            closedServerCalls = serverCalls
            try? FileManager.default.removeItem(at: FileManager.default.temporaryDirectory
                .appendingPathComponent("LLMini-MCP-working/" + thread.id.uuidString, isDirectory: true))
        }

        /// The values of the `tools/call` requests the fixture server received.
        var serverCalls: [String] {
            if let closedServerCalls { return closedServerCalls }
            let cwd = thread.agentMode ? project : FileManager.default.temporaryDirectory
                .appendingPathComponent("LLMini-MCP-working/" + thread.id.uuidString, isDirectory: true)
            let text = (try? String(contentsOf: cwd.appendingPathComponent("mcp-events.jsonl"), encoding: .utf8)) ?? ""
            return text.split(separator: "\n").compactMap { line in
                guard let object = try? JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any],
                      object["event"] as? String == "request", object["method"] as? String == "tools/call" else { return nil }
                return ((object["params"] as? [String: Any])?["arguments"] as? [String: Any])?["value"] as? String ?? ""
            }
        }

        var state: AgentRuntime.AgentState? { thread.runRecords.first?.runtimeState }
        var passes: [Script.Pass] { get async { await script.passes } }
        var binding: MCPRunSkillBinding { .init(server: server.routeName, serverName: server.name, skill: MCPSkillBindingTests.davinci) }
        func echo(_ value: String = "first") -> Script.Step { .tool(tool, ["value": .string(value)]) }
        static func read(_ name: String = MCPSkillBindingTests.davinci) -> Script.Step { .tool("read_skill", ["name": .string(name)]) }
        var echoResults: [AgentRuntime.ToolResult] { state?.toolHistory.filter { $0.toolName == tool } ?? [] }
        var notices: [StoredMessage] { thread.messages.filter { $0.toolName == MCPSkillBindingPolicy.noticeToolName } }
        var echoCards: [StoredMessage] { thread.messages.filter { $0.toolName == tool } }
    }

    private func sentence(_ run: SkillRun, skill: String = MCPSkillBindingTests.davinci) -> String {
        MCPSkillBindingPolicy.sentence(.init(server: run.server.routeName, serverName: run.server.name, skill: skill))
    }

    private func assertHeldThenExecuted(agent: Bool) async throws {
        let root = try folder("MCPSkillRun"); defer { try? FileManager.default.removeItem(at: root) }
        let run = try await SkillRun(root: root, agent: agent, skills: [Self.document(Self.davinci)], steps: [])
        await run.script.reset([run.echo(), SkillRun.read(), run.echo(), .answer("The timeline is checked.")])
        try await run.run()
        let passes = await run.passes
        await run.close()

        let sentence = sentence(run)
        XCTAssertEqual(sentence, "Before the first DaVinci Resolve Studio tool call, read the skill \"davinci-resolve-mcp\" with read_skill (all pages) and follow it.")
        let system = try XCTUnwrap(passes.first?.system)
        XCTAssertEqual(system.components(separatedBy: sentence).count, 2, "the sentence is in the system once")
        XCTAssertTrue(system.contains("\n\n" + sentence + "\n\nInstructions from the MCP server \"DaVinci Resolve Studio\""),
                      "it stands with the server's own instructions")
        XCTAssertEqual(Set(passes.map(\.system)).count, 1, "frozen for the run")
        // The first call never reached the server; the model read what to do.
        let held = MCPSkillBindingPolicy.heldResult(run.binding)
        XCTAssertTrue(passes.dropFirst().first?.texts.contains(held) == true, "\(passes.dropFirst().first?.texts ?? [])")
        XCTAssertEqual(run.serverCalls, ["first"], "only the repeated call reached the server")
        XCTAssertEqual(run.toolApprovals, 1, "the held call asked no approval")
        let results = run.echoResults
        XCTAssertEqual(results.map(\.outcomeKind), [.policyRejected, .succeeded])
        XCTAssertEqual(results.map(\.providerWasInvoked), [false, true])
        XCTAssertNil(results.first?.error, "no error of the server")
        let state = try XCTUnwrap(run.state)
        XCTAssertEqual(state.mcpSkillHeldServersStorage, [run.server.routeName])
        XCTAssertEqual(state.mcpBoundSkillsReadStorage, [Self.davinci])
        XCTAssertEqual(state.mcpRunSystemSnapshotStorage?.skillBindings, [run.binding])
        XCTAssertEqual(state.toolHistory.first { $0.toolName == "read_skill" }?.succeeded, true)
        // The transcript shows a note, not a failed server call.
        XCTAssertEqual(run.notices.map(\.content), [MCPSkillBindingPolicy.notice(run.binding)])
        XCTAssertEqual(run.echoCards.map(\.toolOutcomeKind), [.succeeded])
        XCTAssertEqual(run.thread.runRecords.first?.status, .completed)
    }

    func testChatHoldsTheFirstCallUntilTheSkillIsRead() async throws {
        try await assertHeldThenExecuted(agent: false)
    }

    func testAgentHoldsTheFirstCallUntilTheSkillIsRead() async throws {
        try await assertHeldThenExecuted(agent: true)
    }

    /// The held call is no evidence, no failure streak and no repeat: its
    /// tool message carries only the app's text.
    func testAHeldCallAloneIsNoSuccessAndNoFailure() async throws {
        let root = try folder("MCPSkillRun"); defer { try? FileManager.default.removeItem(at: root) }
        let run = try await SkillRun(root: root, agent: false, skills: [Self.document(Self.davinci)], steps: [])
        await run.script.reset([run.echo(), .answer("I could not check the timeline.")])
        try await run.run()
        let passes = await run.passes
        await run.close()
        XCTAssertEqual(run.serverCalls, [])
        let state = try XCTUnwrap(run.state)
        XCTAssertNotEqual(state.hasSuccessfulMCPActionStorage, true)
        XCTAssertNotEqual(state.hasSuccessfulToolWorkStorage, true)
        XCTAssertFalse(state.successfulToolNamesStorage?.contains(run.tool) == true)
        XCTAssertNil(state.checkFailureStreaksStorage)
        let held = MCPSkillBindingPolicy.heldResult(run.binding)
        XCTAssertEqual(passes.dropFirst().first?.texts.last, held, "the model reads the app's text and nothing else")
        // Its saved observation, which a recovery or Resume replays: rejected, no error, no "do not repeat".
        let result = try XCTUnwrap(run.echoResults.first)
        let observation = result.content
        XCTAssertTrue(observation.contains("status=rejected"), observation)
        XCTAssertTrue(observation.hasSuffix("\n" + held), observation)
        XCTAssertFalse(observation.contains("Error:"), observation)
        XCTAssertFalse(observation.contains("app-recovery-guidance"), observation)
    }

    func testASecondCallWithoutReadingGoesThrough() async throws {
        let root = try folder("MCPSkillRun"); defer { try? FileManager.default.removeItem(at: root) }
        let run = try await SkillRun(root: root, agent: false, skills: [Self.document(Self.davinci)], steps: [])
        await run.script.reset([run.echo(), run.echo("again"), run.echo("third"), .answer("The timeline is checked.")])
        try await run.run()
        await run.close()
        XCTAssertEqual(run.serverCalls, ["again", "third"], "held once, then never again")
        XCTAssertEqual(run.echoResults.map(\.providerWasInvoked), [false, true, true])
        XCTAssertEqual(run.notices.count, 1)
        XCTAssertNil(run.state?.mcpBoundSkillsReadStorage)
    }

    func testReadingTheSkillFirstHoldsNothing() async throws {
        let root = try folder("MCPSkillRun"); defer { try? FileManager.default.removeItem(at: root) }
        let run = try await SkillRun(root: root, agent: false, skills: [Self.document(Self.davinci)], steps: [])
        await run.script.reset([SkillRun.read(), run.echo(), .answer("The timeline is checked.")])
        try await run.run()
        await run.close()
        XCTAssertEqual(run.serverCalls, ["first"])
        XCTAssertTrue(run.notices.isEmpty)
        XCTAssertNil(run.state?.mcpSkillHeldServersStorage)
    }

    func testAnExplicitOtherSkillIsTheOneNamed() async throws {
        let root = try folder("MCPSkillRun"); defer { try? FileManager.default.removeItem(at: root) }
        let run = try await SkillRun(root: root, agent: false, skills: [Self.document(Self.davinci), Self.document(Self.blender)], steps: [])
        let blender = try run.skill(Self.blender)
        try run.registry.setSkill(.skill(id: blender.id, name: blender.name), server: run.server)
        await run.script.reset([run.echo(), SkillRun.read(Self.blender), run.echo(), .answer("Done.")])
        try await run.run()
        let passes = await run.passes
        await run.close()
        let system = try XCTUnwrap(passes.first?.system)
        XCTAssertTrue(system.contains(sentence(run, skill: Self.blender)))
        XCTAssertFalse(system.contains(sentence(run)))
        let binding = MCPRunSkillBinding(server: run.server.routeName, serverName: run.server.name, skill: Self.blender)
        XCTAssertTrue(passes.dropFirst().first?.texts.contains { $0.contains(MCPSkillBindingPolicy.heldResult(binding)) } == true)
        XCTAssertEqual(run.serverCalls, ["first"])
    }

    private enum Unbound { case none, disabled, removed, projectCollision }

    private func assertNothingAdded(_ variant: Unbound) async throws {
        let root = try folder("MCPSkillRun"); defer { try? FileManager.default.removeItem(at: root) }
        let run = try await SkillRun(root: root, agent: variant == .projectCollision,
            skills: [Self.document(Self.davinci)], projectSkill: variant == .projectCollision ? Self.davinci : nil, steps: [])
        let skill = try run.skill(Self.davinci)
        switch variant {
        case .none: try run.registry.setSkill(.noSkill, server: run.server)
        case .disabled: try run.skills.setEnabled(false, id: skill.id)
        case .removed:
            try run.registry.setSkill(.skill(id: skill.id, name: skill.name), server: run.server)
            try run.skills.delete(id: skill.id)
        case .projectCollision: break
        }
        await run.script.reset([run.echo(), .answer("The timeline is checked.")])
        try await run.run()
        let passes = await run.passes
        await run.close()
        XCTAssertFalse(try XCTUnwrap(passes.first?.system).contains("with read_skill (all pages)"), "\(variant)")
        XCTAssertEqual(run.serverCalls, ["first"], "\(variant)")
        XCTAssertTrue(run.notices.isEmpty, "\(variant)")
        XCTAssertNil(run.state?.mcpRunSystemSnapshotStorage?.skillBindings, "\(variant)")
        XCTAssertNil(run.state?.mcpSkillHeldServersStorage, "\(variant)")
    }

    func testNoneDisabledRemovedOrUnfrozenSkillsAddNothing() async throws {
        for variant: Unbound in [.none, .disabled, .removed, .projectCollision] {
            try await assertNothingAdded(variant)
        }
    }

    // MARK: Resume

    func testResumeKeepsTheUsedReminderAndTheReadSkill() async throws {
        do {
            let root = try folder("MCPSkillRun"); defer { try? FileManager.default.removeItem(at: root) }
            let run = try await SkillRun(root: root, agent: true, skills: [Self.document(Self.davinci)], steps: [])
            await run.script.reset([run.echo(), .hold])
            try await run.pauseAfter(passes: 2)
            XCTAssertEqual(run.state?.mcpSkillHeldServersStorage, [run.server.routeName])
            await run.resume([run.echo("after resume"), .answer("The timeline is checked.")])
            let passes = await run.passes
            await run.close()
            XCTAssertEqual(run.serverCalls, ["after resume"], "the reminder was used before the pause")
            XCTAssertEqual(run.notices.count, 1)
            XCTAssertTrue(passes.allSatisfy { $0.system.contains(sentence(run)) }, "the frozen sentence survives Resume")
        }
        do {
            let root = try folder("MCPSkillRun"); defer { try? FileManager.default.removeItem(at: root) }
            let run = try await SkillRun(root: root, agent: true, skills: [Self.document(Self.davinci)], steps: [])
            await run.script.reset([SkillRun.read(), .hold])
            try await run.pauseAfter(passes: 2)
            XCTAssertEqual(run.state?.mcpBoundSkillsReadStorage, [Self.davinci])
            await run.resume([run.echo("after resume"), .answer("The timeline is checked.")])
            await run.close()
            XCTAssertEqual(run.serverCalls, ["after resume"], "the skill read before the pause counts")
            XCTAssertTrue(run.notices.isEmpty)
        }
    }

    func testARunFrozenByAnOlderBuildResumesWithoutTheSentenceOrTheHold() async throws {
        for keepsSnapshot in [true, false] {
            let root = try folder("MCPSkillRun"); defer { try? FileManager.default.removeItem(at: root) }
            let run = try await SkillRun(root: root, agent: true, skills: [Self.document(Self.davinci)], steps: [])
            await run.script.reset([.hold])
            try await run.pauseAfter(passes: 1)
            let record = try XCTUnwrap(run.thread.runRecords.first)
            var state = try XCTUnwrap(record.runtimeState)
            if keepsSnapshot, let saved = state.mcpRunSystemSnapshotStorage {
                // What an older build froze: the server's text, no sentence, no bindings.
                state.mcpRunSystemSnapshotStorage = .init(toolNames: saved.toolNames,
                    instructionBlock: saved.instructionBlock.replacingOccurrences(of: "\n\n" + sentence(run), with: ""),
                    shortened: saved.shortened)
            } else {
                state.mcpRunSystemSnapshotStorage = nil
            }
            record.runtimeState = state
            await run.resume([run.echo("after resume"), .answer("The timeline is checked.")])
            let passes = await run.passes
            await run.close()
            XCTAssertFalse(try XCTUnwrap(passes.last?.system).contains("with read_skill (all pages)"), "\(keepsSnapshot)")
            XCTAssertEqual(run.serverCalls, ["after resume"], "\(keepsSnapshot)")
            XCTAssertTrue(run.notices.isEmpty, "\(keepsSnapshot)")
        }
    }

    // MARK: No bound skill: the base, byte for byte

    /// The system and every message of an unbound run, with the run's random
    /// identities and folders replaced. The golden files were recorded from
    /// the base build's run assembly, before servers could have a skill.
    private func normalizedTranscript(_ run: SkillRun, _ passes: [Script.Pass]) -> String {
        var text = passes.enumerated().map { index, pass in
            "=== pass \(index + 1)\n--- system\n\(pass.system)\n" + pass.texts.map { "--- message\n" + $0 }.joined(separator: "\n")
        }.joined(separator: "\n")
        for path in [run.project.path, run.root.path, run.root.resolvingSymlinksInPath().path] {
            text = text.replacingOccurrences(of: path, with: "<root>")
        }
        for (pattern, replacement) in [(#"[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{12}"#, "<id>"),
                                       (#"digest=[0-9a-f]+"#, "digest=<digest>"),
                                       // The Mac's system and Xcode versions, not the run assembly.
                                       (#"(?m)^Environment: .*$"#, "Environment: <environment>")] {
            text = text.replacingOccurrences(of: pattern, with: replacement, options: .regularExpression)
        }
        return text
    }

    private func assertUnboundMatchesTheBase(agent: Bool) async throws {
        let name = agent ? "agent" : "chat"
        let golden = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .appendingPathComponent("Fixtures/MCPSkill/unbound-\(name).txt")
        let output = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent(".local/verification/mcp-skill", isDirectory: true)
        try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
        var transcripts: [String] = []
        for explicitNone in [true, false] {
            let root = try folder("MCPSkillRun"); defer { try? FileManager.default.removeItem(at: root) }
            let run = try await SkillRun(root: root, agent: agent, skills: [Self.document(Self.davinci)], steps: [])
            if explicitNone { try run.registry.setSkill(.noSkill, server: run.server) }
            else { try run.registry.setSkill(.skill(id: UUID(), name: "removed-skill"), server: run.server) }
            await run.script.reset([run.echo(), SkillRun.read(), run.echo("again"), .answer("The timeline is checked.")])
            try await run.run()
            let passes = await run.passes
            await run.close()
            XCTAssertEqual(run.serverCalls, ["first", "again"])
            transcripts.append(normalizedTranscript(run, passes))
        }
        try transcripts[0].write(to: output.appendingPathComponent("unbound-\(name).txt"), atomically: true, encoding: .utf8)
        XCTAssertEqual(transcripts[0], transcripts[1])
        let expected = try? String(contentsOf: golden, encoding: .utf8)
        XCTAssertNotNil(expected, "record the golden from the base: \(output.path)")
        XCTAssertEqual(transcripts[0], expected ?? "", "an unbound run is byte-identical to the base")
    }

    func testAnUnboundChatIsByteIdenticalToTheBase() async throws {
        try await assertUnboundMatchesTheBase(agent: false)
    }

    func testAnUnboundAgentRunIsByteIdenticalToTheBase() async throws {
        try await assertUnboundMatchesTheBase(agent: true)
    }
}
