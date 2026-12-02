import AppKit
import CryptoKit
import Darwin
import MLXLMCommon
import SwiftUI
import XCTest
@testable import LLMini

final class MCPTestSecrets: MCPSecretStore, @unchecked Sendable {
    private let lock = NSLock()
    private var values: [String: Data] = [:]
    func read(account: String) throws -> Data? { lock.withLock { values[account] } }
    func write(_ data: Data?, account: String) throws { lock.withLock { values[account] = data } }
}

// Write the saved format directly so the behavior tests also exercise decoding.
enum MCPPermissionFixture {
    static func store(_ permission: String?, for server: MCPAppServer, at storage: URL,
                      environment: [String: String] = [:], catalog: MCPToolCatalog? = nil) throws {
        var document = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: storage)) as? [String: Any])
        var entries = try XCTUnwrap(document["servers"] as? [[String: Any]])
        let index = try XCTUnwrap(entries.firstIndex { $0["id"] as? String == server.id.uuidString })
        entries[index]["permission"] = permission
        if let catalog {
            let settings = [[server.effectiveLaunchPath, server.loginPath], server.arguments,
                environment.sorted { $0.key < $1.key }.flatMap { [$0.key, $0.value] }]
            let tools = catalog.tools.sorted { $0.name < $1.name }.map {
                [$0.name, $0.fingerprint, catalog.enabled($0) ? "enabled" : "disabled",
                 catalog.needsReview.contains($0.name) ? "review" : ""]
            }
            let material = try JSONEncoder().encode(settings + tools)
            entries[index]["permissionBinding"] = SHA256.hash(data: material).map { String(format: "%02x", $0) }.joined()
        }
        document["servers"] = entries
        try JSONSerialization.data(withJSONObject: document).write(to: storage)
    }

    static func storedChoice(at storage: URL) throws -> String? {
        let document = try JSONSerialization.jsonObject(with: Data(contentsOf: storage)) as? [String: Any]
        return (document?["servers"] as? [[String: Any]])?.first?["permission"] as? String
    }
}

@MainActor
final class MCPAppRegistryTests: XCTestCase {
    override class func setUp() { super.setUp(); TestProcessRegistry.shared.install() }
    private func fixture() throws -> URL {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent(".local/verification/p8b/fixtures/\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        return root
    }
    private func executable(_ root: URL, name: String = "server") throws -> URL {
        let url = root.appendingPathComponent(name)
        try Data("#!/bin/sh\nexit 0\n".utf8).write(to: url)
        try FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: url.path)
        return url
    }
    func testAlwaysAllowIsResetDurablyWhenSavedLaunchSettingsChange() async throws {
        for change in ["arguments", "environment", "path"] {
            let root = try fixture(); defer { try? FileManager.default.removeItem(at: root) }
            let command = root.appendingPathComponent("server.py"), alternate = root.appendingPathComponent("alternate.py")
            try writeLauncher(String(contentsOf: stdioFixture, encoding: .utf8), to: command)
            try FileManager.default.copyItem(at: command, to: alternate)
            let storage = root.appendingPathComponent("registry.json"), secrets = MCPTestSecrets()
            let registry = MCPAppRegistry(storage: storage, secrets: secrets)
            try await registry.save(name: "Server", command: command.path, arguments: [], environment: [:], path: "/usr/bin:/bin")
            let server = try XCTUnwrap(registry.servers.first)
            await MCPConnectionTest.run(server: server, registry: registry)
            let catalog = try XCTUnwrap(registry.toolCatalog(scope: server.routeName))
            try MCPPermissionFixture.store("alwaysAllow", for: server, at: storage, catalog: catalog)
            let restored = MCPAppRegistry(storage: storage, secrets: secrets)
            try await restored.save(id: server.id, name: server.name, command: change == "path" ? alternate.path : command.path,
                arguments: change == "arguments" ? ["normal"] : [],
                environment: change == "environment" ? ["FIXTURE": "changed"] : [:], path: "/usr/bin:/bin")
            XCTAssertEqual(try MCPPermissionFixture.storedChoice(at: storage), "askEveryTime", change)
        }
    }

    func testAlwaysAllowConfirmationListsTickedRiskyToolsAndRetickingResetsPermission() async throws {
        let root = try fixture(); defer { try? FileManager.default.removeItem(at: root) }
        let command = try executable(root), registry = MCPAppRegistry(secrets: MCPTestSecrets())
        try await registry.save(name: "Local tools", command: command.path, arguments: [], environment: [:], path: "/usr/bin:/bin")
        let server = try XCTUnwrap(registry.servers.first)
        XCTAssertNil(registry.alwaysAllowConfirmation(for: server))
        XCTAssertThrowsError(try registry.setPermission(.alwaysAllow, server: server))
        let prepared = try await registry.validated(server)
        let tools = [p20Tool(), p20Tool("write_note", readOnly: false), p20Tool("disabled_write", readOnly: false),
            p20Tool("execute_code", readOnly: nil), p20Tool("unknown", readOnly: nil)]
        try prepared.observeTools?(tools)
        try prepared.observeTools?(tools + [p20Tool("run_script", readOnly: false)])
        let pin = try XCTUnwrap(registry.toolCatalog(scope: server.routeName)).pin
        try registry.setToolEnabled(false, name: "disabled_write", scope: server.routeName, pin: pin)
        let confirmation = try XCTUnwrap(registry.alwaysAllowConfirmation(for: server))
        XCTAssertEqual(confirmation.serverName, server.name)
        XCTAssertEqual(confirmation.writeOrCodeToolNames, ["Execute Code", "Write Note"])
        XCTAssertEqual(confirmation.unknownToolCount, 1)
        XCTAssertEqual(registry.toolReviewSummary(for: server), MCPToolReviewSummary(needsReviewCount: 1, totalCount: 6))
        XCTAssertThrowsError(try registry.setPermission(.alwaysAllow, server: server), "Settings must confirm the catalog before storing Always allow")
        try registry.setPermission(.alwaysAllow, server: server, confirmation: confirmation)
        XCTAssertEqual(registry.permissionForUse(prepared), .alwaysAllow)
        try registry.setToolEnabled(true, name: "disabled_write", scope: server.routeName, pin: pin)
        XCTAssertEqual(registry.permission(for: server), .askEveryTime)
        XCTAssertEqual(registry.permissionForUse(prepared), .askEveryTime)
        XCTAssertThrowsError(try registry.setPermission(.alwaysAllow, server: server, confirmation: confirmation),
            "A later tool toggle must invalidate the Settings confirmation")
    }

    func testSilentAppLaunchStillRefusesBytesChangedAfterPreparation() async throws {
        let root = try fixture(); defer { try? FileManager.default.removeItem(at: root) }
        let command = root.appendingPathComponent("server.py"), registry = MCPAppRegistry(secrets: MCPTestSecrets())
        let source = try String(contentsOf: stdioFixture, encoding: .utf8)
        try writeLauncher(source, to: command)
        try await registry.save(name: "Local tools", command: command.path, arguments: [], environment: [:], path: "/usr/bin:/bin")
        let server = try XCTUnwrap(registry.servers.first), chat = UUID()
        await MCPConnectionTest.run(server: server, registry: registry)
        let confirmation = try XCTUnwrap(registry.alwaysAllowConfirmation(for: server))
        try registry.setPermission(.alwaysAllow, server: server, confirmation: confirmation)
        try registry.select(true, key: server.routeName, chat: chat)
        let session = try await MCPChatSession.prepare(settings: MCPProjectSettings(registry: registry),
            project: WorkspacePathPolicy(rootURL: root), chat: chat, lane: UUID())
        try writeLauncher(source + "\n# changed after preparation\n", to: command)
        do {
            let provider = try await MCPToolProvider.load(policy: session.policy, servers: session.servers,
                requestLaunchApproval: { _, _ in XCTFail("Expected the app approval path"); return false },
                requestToolApproval: { _, _ in true }, onEvent: { _, _, _, _ in },
                requestAppLaunchApproval: { name, _, _ in
                    await session.requestPermission(server: name, launch: true, registry: registry, chat: chat) { _, _ in
                        XCTFail("The stored permission should cover the launch question")
                        return false
                    }
                })
            try await provider?.finishRun()
            XCTFail("Changed executable was launched")
        } catch {
            XCTAssertTrue(error.localizedDescription.contains("changed before launch"), error.localizedDescription)
        }
        XCTAssertEqual(registry.permission(for: server), .alwaysAllow)
        XCTAssertFalse(FileManager.default.fileExists(atPath: root.appendingPathComponent("mcp-events.jsonl").path))
    }

    func testFreshRegistryDoesNotMigrateOrCreateProjectConfiguration() throws {
        let root = try fixture(); defer { try? FileManager.default.removeItem(at: root) }
        let registry = MCPAppRegistry(storage: root.appendingPathComponent("servers.json"), secrets: MCPTestSecrets())
        XCTAssertTrue(registry.servers.isEmpty)
        XCTAssertFalse(FileManager.default.fileExists(atPath: root.appendingPathComponent("servers.json").path))
        XCTAssertFalse(FileManager.default.fileExists(atPath: root.appendingPathComponent(".llmini/mcp.json").path))
    }
    func testPersistenceSeparatesSecretsAndRestoresSelectionAndTools() async throws {
        let root = try fixture(); defer { try? FileManager.default.removeItem(at: root) }
        let command = try executable(root), storage = root.appendingPathComponent("registry/servers.json")
        let secrets = MCPTestSecrets(), chat = UUID()
        let registry = MCPAppRegistry(storage: storage, secrets: secrets)
        try await registry.save(name: "Local tools", command: command.path, arguments: ["--local"],
            environment: ["TOKEN": "private-value"], path: root.path)
        let server = try XCTUnwrap(registry.servers.first)
        try registry.select(true, key: server.routeName, chat: chat)
        try registry.recordTools(["inspect", "edit"], server: server)
        let json = try String(contentsOf: storage, encoding: .utf8)
        XCTAssertFalse(json.contains("private-value"))
        let restored = MCPAppRegistry(storage: storage, secrets: secrets)
        XCTAssertEqual(restored.servers.first?.tools, ["inspect", "edit"])
        XCTAssertEqual(try restored.environment(for: server.id), ["TOKEN": "private-value"])
        XCTAssertTrue(restored.hasSelection(chat: chat))
        XCTAssertFalse(restored.hasSelection(chat: UUID()))
        XCTAssertTrue(restored.states.isEmpty, "A restart never claims a process is still running")
        try restored.setEnabled(false, server: server)
        XCTAssertFalse(restored.hasSelection(chat: chat))
        try restored.remove(server)
        XCTAssertTrue(MCPAppRegistry(storage: storage, secrets: secrets).servers.isEmpty)
        XCTAssertNil(try secrets.read(account: server.id.uuidString))
    }
    private var stdioFixture: URL {
        URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent("Fixtures/MCP/server.py")
    }

    private func writeLauncher(_ source: String, to url: URL) throws {
        try Data(source.utf8).write(to: url)
        try FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: url.path)
    }

    private func callEcho(_ server: MCPServerPolicy.ValidatedServer, in root: URL) async throws {
        let transport = try await MCPStdioTransport(server: server, policy: WorkspacePathPolicy(rootURL: root))
        addTeardownBlock { try? await transport.closeAndWaitForTermination() }
        let client = MCPClient(transport: transport)
        try await client.initialize()
        let tools = try await client.listTools()
        XCTAssertEqual(tools.map(\.name), ["echo"])
        let reply = try await client.callTool(name: "echo", arguments: ["value": .string("hello")])
        XCTAssertTrue(reply.contains("hello"), reply)
        try await transport.closeAndWaitForTermination()
    }

    func testCommandResolutionKeepsFirstAbsoluteExecutableAliasAndCanonicalTarget() async throws {
        let root = try fixture(); defer { try? FileManager.default.removeItem(at: root) }
        let command = try executable(root), link = root.appendingPathComponent("alias")
        let later = root.appendingPathComponent("later")
        try FileManager.default.createDirectory(at: later, withIntermediateDirectories: true)
        _ = try executable(later, name: "alias")
        try FileManager.default.createSymbolicLink(at: link, withDestinationURL: command)
        let path = ":relative:\(root.path):\(later.path)"
        XCTAssertEqual(try MCPCommandResolver.resolve("alias", path: path), command)
        let storage = root.appendingPathComponent("registry.json")
        let registry = MCPAppRegistry(storage: storage, secrets: MCPTestSecrets())
        try await registry.save(name: "Alias", command: "alias", arguments: [], environment: [:], path: path)
        XCTAssertEqual(registry.servers.first?.command, command.path)
        let document = try JSONSerialization.jsonObject(with: Data(contentsOf: storage)) as? [String: Any]
        XCTAssertEqual((document?["servers"] as? [[String: Any]])?.first?["launchPath"] as? String, link.path)
        XCTAssertEqual(try MCPCommandResolver.resolve(command.path, path: ""), command)
        XCTAssertThrowsError(try MCPCommandResolver.resolve("server --flag", path: root.path))
        XCTAssertThrowsError(try MCPCommandResolver.resolve("./server", path: root.path))
        XCTAssertThrowsError(try MCPCommandResolver.resolve("server", path: "."))
        XCTAssertThrowsError(try MCPCommandResolver.resolve(root.path, path: ""))
    }

    func testUpdatedExecutableCanLaunchButChangesMadeDuringApprovalAreRefused() async throws {
        let root = try fixture(); defer { try? FileManager.default.removeItem(at: root) }
        let command = root.appendingPathComponent("server.py"), registry = MCPAppRegistry(secrets: MCPTestSecrets())
        let source = try String(contentsOf: stdioFixture, encoding: .utf8)
        try writeLauncher(source, to: command)
        try await registry.save(name: "Local server", command: command.path, arguments: [], environment: [:], path: "/usr/bin:/bin")
        let server = try XCTUnwrap(registry.servers.first)
        let approved = try await registry.validated(server)
        do {
            let provider = try await MCPToolProvider.load(policy: WorkspacePathPolicy(rootURL: root), servers: [approved],
                requestLaunchApproval: { _, _ in
                    do { try Data((source + "\n# updated\n").utf8).write(to: command); return true }
                    catch { XCTFail("Could not change the fixture during approval: \(error)"); return false }
                }, requestToolApproval: { _, _ in true }, onEvent: { _, _, _, _ in })
            try await provider?.finishRun()
            XCTFail("Bytes changed during approval were launched")
        } catch {
            XCTAssertTrue(error.localizedDescription.contains("changed"), error.localizedDescription)
        }
        do { try await callEcho(registry.validated(server), in: root) }
        catch { XCTFail("Changed bytes require a fresh launch approval after save: \(error)") }
        try FileManager.default.removeItem(at: command)
        do { _ = try await registry.validated(server); XCTFail("Missing executable was accepted") }
        catch { XCTAssertTrue(error.localizedDescription.contains(command.path), error.localizedDescription) }
    }

    private func removeStoredLaunchPath(at storage: URL) throws {
        var document = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: storage)) as? [String: Any])
        var entries = try XCTUnwrap(document["servers"] as? [[String: Any]])
        entries[0]["launchPath"] = nil
        document["servers"] = entries
        try JSONSerialization.data(withJSONObject: document).write(to: storage)
    }

    func testLegacyAbsoluteCommandIgnoresAnEarlierSameNamedExecutable() async throws {
        let root = try fixture(); defer { try? FileManager.default.removeItem(at: root) }
        let bin = root.appendingPathComponent("bin")
        try FileManager.default.createDirectory(at: bin, withIntermediateDirectories: true)
        let command = bin.appendingPathComponent("server"), collision = root.appendingPathComponent("server")
        try writeLauncher("#!/bin/sh\nprintf saved > invoked\nexec /usr/bin/python3 \"$@\"\n", to: command)
        try writeLauncher("#!/bin/sh\nprintf collision > invoked\nexec /usr/bin/python3 \"$@\"\n", to: collision)
        let storage = root.appendingPathComponent("registry.json"), secrets = MCPTestSecrets()
        let registry = MCPAppRegistry(storage: storage, secrets: secrets)
        try await registry.save(name: "Absolute command", command: command.path, arguments: [stdioFixture.path],
            environment: [:], path: root.path + ":" + bin.path)
        try removeStoredLaunchPath(at: storage)
        let legacy = try Data(contentsOf: storage)
        let restored = MCPAppRegistry(storage: storage, secrets: secrets)
        let saved = try XCTUnwrap(restored.servers.first)
        XCTAssertEqual(try Data(contentsOf: storage), legacy, "Loading a legacy record must not rewrite the registry")
        try await callEcho(restored.validated(saved), in: root)
        XCTAssertEqual(try String(contentsOf: root.appendingPathComponent("invoked"), encoding: .utf8), "saved")
        try restored.setEnabled(false, server: saved)
        let reloaded = MCPAppRegistry(storage: storage, secrets: secrets)
        XCTAssertEqual(reloaded.servers.first?.launchPath, command.path)
    }

    func testLegacyAliasContinuesAfterItsSavedTargetDisappears() async throws {
        let root = try fixture(); defer { try? FileManager.default.removeItem(at: root) }
        let earlier = root.appendingPathComponent("earlier")
        try FileManager.default.createDirectory(at: earlier, withIntermediateDirectories: true)
        let command = try executable(root), alias = root.appendingPathComponent("launcher")
        let replacement = root.appendingPathComponent("replacement")
        try writeLauncher("#!/bin/sh\nprintf alias > invoked\nexec /usr/bin/python3 \"$@\"\n", to: replacement)
        try FileManager.default.createSymbolicLink(at: alias, withDestinationURL: command)
        let storage = root.appendingPathComponent("registry.json"), secrets = MCPTestSecrets()
        let registry = MCPAppRegistry(storage: storage, secrets: secrets)
        try await registry.save(name: "Upgraded alias", command: "launcher", arguments: [stdioFixture.path],
            environment: [:], path: earlier.path + ":" + root.path)
        try removeStoredLaunchPath(at: storage)
        try FileManager.default.removeItem(at: command)
        try FileManager.default.removeItem(at: alias)
        try FileManager.default.createSymbolicLink(at: alias, withDestinationURL: replacement)
        let restored = MCPAppRegistry(storage: storage, secrets: secrets)
        let saved = try XCTUnwrap(restored.servers.first)
        XCTAssertEqual(saved.effectiveLaunchPath, alias.path)
        try writeLauncher("#!/bin/sh\nprintf later > invoked\nexec /usr/bin/python3 \"$@\"\n", to: earlier.appendingPathComponent("launcher"))
        try await callEcho(restored.validated(saved), in: root)
        XCTAssertEqual(try String(contentsOf: root.appendingPathComponent("invoked"), encoding: .utf8), "alias")
    }

    func testLegacyAliasLaunchesAndSurvivesEditingTheCanonicalCommand() async throws {
        let root = try fixture(); defer { try? FileManager.default.removeItem(at: root) }
        let command = try executable(root), alias = root.appendingPathComponent("launcher")
        try writeLauncher("#!/bin/sh\nexec /usr/bin/python3 \"$@\"\n", to: command)
        try FileManager.default.createSymbolicLink(at: alias, withDestinationURL: command)
        let storage = root.appendingPathComponent("registry.json"), secrets = MCPTestSecrets()
        let registry = MCPAppRegistry(storage: storage, secrets: secrets)
        try await registry.save(name: "Alias", command: "launcher", arguments: [stdioFixture.path], environment: [:], path: root.path)
        try removeStoredLaunchPath(at: storage)
        let restored = MCPAppRegistry(storage: storage, secrets: secrets)
        let saved = try XCTUnwrap(restored.servers.first)
        try await callEcho(restored.validated(saved), in: root)
        try await restored.save(id: saved.id, name: "Edited alias", command: saved.command, arguments: saved.arguments, environment: [:], path: root.path)
        XCTAssertEqual(restored.servers.first?.invocationName, "launcher")
        let updated = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: storage)) as? [String: Any])
        XCTAssertEqual((updated["servers"] as? [[String: Any]])?.first?["launchPath"] as? String, alias.path)
    }

    func testPythonAndShellAppCommandsLaunchInPlace() async throws {
        let root = try fixture(); defer { try? FileManager.default.removeItem(at: root) }
        let real = root.appendingPathComponent("real"), launcher = root.appendingPathComponent("launcher")
        try writeLauncher("#!/bin/sh\nexec /usr/bin/python3 \"$@\"\n", to: real)
        try writeLauncher("#!/bin/sh\nexec \"$(dirname \"$0\")/real\" \"$@\"\n", to: launcher)
        for (command, arguments) in [
            ("python3", [stdioFixture.path]),
            ("/bin/sh", [real.path, stdioFixture.path]),
            (launcher.path, [stdioFixture.path]),
        ] {
            let registry = MCPAppRegistry(secrets: MCPTestSecrets())
            try await registry.save(name: "Local server", command: command, arguments: arguments, environment: [:], path: "/usr/bin:/bin")
            let server = try XCTUnwrap(registry.servers.first)
            do { try await callEcho(registry.validated(server), in: root) }
            catch { XCTFail("\(command) did not launch in place: \(error)") }
        }
    }

    func testAppCommandUsesVirtualEnvironmentPythonInPlace() async throws {
        let root = try fixture(); defer { try? FileManager.default.removeItem(at: root) }
        let setup = root.appendingPathComponent("setup"), venv = root.appendingPathComponent("venv")
        try writeLauncher("""
        #!/bin/sh
        /usr/bin/python3 -m venv --without-pip "$1" || exit
        exec /usr/bin/python3 "$2"
        """, to: setup)
        let registry = MCPAppRegistry(secrets: MCPTestSecrets())
        try await registry.save(name: "Create local venv", command: setup.path, arguments: [venv.path, stdioFixture.path],
            environment: [:], path: "/usr/bin:/bin")
        try await callEcho(registry.validated(try XCTUnwrap(registry.servers.first)), in: root)
        let script = root.appendingPathComponent("check-venv.py")
        try Data("""
        import runpy, sys
        if sys.prefix == sys.base_prefix:
            raise RuntimeError('virtual environment was not used')
        sys.argv.pop(0)
        runpy.run_path(sys.argv[0], run_name='__main__')
        """.utf8).write(to: script)
        let python = venv.appendingPathComponent("bin/python3")
        let serverID = UUID()
        try await registry.save(id: serverID, name: "Venv server", command: python.path,
            arguments: [script.path, stdioFixture.path], environment: [:], path: "/usr/bin:/bin")
        let server = try XCTUnwrap(registry.servers.first { $0.id == serverID })
        do { try await callEcho(registry.validated(server), in: root) }
        catch { XCTFail("Virtual environment Python did not launch: \(error)") }
    }

    func testAppServerReceivesUserEnvironmentAndSavedOverrides() async throws {
        let root = try fixture(); defer { try? FileManager.default.removeItem(at: root) }
        let command = root.appendingPathComponent("server.py"), registry = MCPAppRegistry(secrets: MCPTestSecrets())
        try writeLauncher(String(contentsOf: stdioFixture, encoding: .utf8), to: command)
        let marker = "LLMINI_TEST_AMBIENT_MCP_MARKER"
        setenv(marker, "ambient", 1)
        defer { unsetenv(marker) }
        let path = root.path + ":/usr/bin:/bin"
        try await registry.save(name: "Environment", command: command.path, arguments: [],
            environment: ["USER": "saved-user", "FIXTURE": "saved-variable"], path: path)
        let server = try XCTUnwrap(registry.servers.first)
        try await callEcho(registry.validated(server), in: root)
        let events = try String(contentsOf: root.appendingPathComponent("mcp-events.jsonl"), encoding: .utf8)
        let start = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(events.prefix { $0 != "\n" }.utf8)) as? [String: Any])
        let environment = try XCTUnwrap(start["environment"] as? [String: String])
        for key in ["HOME", "LOGNAME", "SHELL", "TMPDIR"] { XCTAssertFalse(environment[key, default: ""].isEmpty, key) }
        XCTAssertEqual(environment["USER"], "saved-user")
        XCTAssertEqual(environment["PATH"], path)
        XCTAssertEqual(environment["LANG"], "en_US.UTF-8")
        XCTAssertEqual(environment["FIXTURE"], "saved-variable")
        XCTAssertNil(environment["LC_ALL"])
        XCTAssertNil(environment[marker])
    }

    func testOnceAndServerChatGrantsAreDistinctRevocableAndNeverApplyToLaunch() {
        let registry = MCPAppRegistry(secrets: MCPTestSecrets()), chat = UUID(), authority = "server|binary|arguments"
        var decisions: [Bool] = []
        func request(grant: Bool = true) -> ApprovalRequest {
            let callback: (@MainActor () -> Void)?
            if grant { callback = { registry.grant(authority, chat: chat) } } else { callback = nil }
            return ApprovalRequest(runID: RunSupervisor.RunID._forTesting(), scope: .mcpExecution, title: "Tool", detail: "Details",
                mcpServerGrant: callback, responder: { decisions.append($0) })
        }
        let once = request(); once.resolve(true)
        XCTAssertFalse(registry.permits(authority, chat: chat))
        let wide = request(); wide.selectMCPServerGrant(); wide.resolve(true)
        XCTAssertTrue(registry.permits(authority, chat: chat))
        XCTAssertFalse(registry.permits(authority, chat: UUID()))
        XCTAssertFalse(registry.permits("server|changed|arguments", chat: chat))
        let launch = request(grant: false)
        XCTAssertNil(launch.mcpServerGrant)
        XCTAssertFalse(launch.allowsTaskWideApproval)
        registry.revoke(server: "server", chat: chat)
        XCTAssertFalse(registry.permits(authority, chat: chat))
        let denied = request(); denied.selectMCPServerGrant(); denied.resolve(false); denied.resolve(true)
        XCTAssertFalse(registry.permits(authority, chat: chat))
        XCTAssertEqual(decisions, [true, true, false])
    }
    func testChatSelectionFiltersAppAndProjectServersWithoutRewritingProject() async throws {
        let root = try fixture(); defer { try? FileManager.default.removeItem(at: root) }
        let command = try executable(root), registry = MCPAppRegistry(secrets: MCPTestSecrets()), chat = UUID()
        try await registry.save(name: "App", command: command.path, arguments: [], environment: [:], path: root.path)
        let server = try XCTUnwrap(registry.servers.first)
        let settings = MCPProjectSettings(registry: registry)
        var prepared = try await MCPChatSession.prepare(settings: settings, project: nil, chat: chat, lane: UUID())
        XCTAssertTrue(prepared.servers.isEmpty)
        try registry.select(true, key: server.routeName, chat: chat)
        prepared = try await MCPChatSession.prepare(settings: settings, project: nil, chat: chat, lane: UUID())
        XCTAssertEqual(prepared.servers.count, 1)
        XCTAssertNotEqual(prepared.policy.workspaceRoot, root)
        let project = WorkspacePathPolicy(rootURL: root)
        let config = try JSONEncoder().encode(MCPProjectConfiguration(servers: [.init(name: "project", executable: command.lastPathComponent)]))
        try FileManager.default.createDirectory(at: root.appendingPathComponent(".llmini"), withIntermediateDirectories: true)
        try config.write(to: root.appendingPathComponent(".llmini/mcp.json"))
        prepared = try await MCPChatSession.prepare(settings: settings, project: project, chat: chat, lane: UUID())
        XCTAssertEqual(prepared.servers.count, 2)
        let key = MCPAppRegistry.projectKey(root, name: "project")
        registry.grant(key + "|identity", chat: chat)
        settings.setEnabled(false, server: "project", project: root)
        XCTAssertFalse(registry.hasGrant(server: key, chat: chat))
        XCTAssertFalse(prepared.isCurrent("project"))
        settings.setEnabled(true, server: "project", project: root)
        try registry.select(false, key: key, chat: chat)
        registry.grant("\(server.routeName)|binary", chat: chat)
        try registry.select(false, key: server.routeName, chat: chat)
        prepared = try await MCPChatSession.prepare(settings: settings, project: project, chat: chat, lane: UUID())
        XCTAssertTrue(prepared.servers.isEmpty)
        XCTAssertFalse(registry.hasGrant(server: server.routeName, chat: chat))
        XCTAssertEqual(try Data(contentsOf: root.appendingPathComponent(".llmini/mcp.json")), config)
    }
    func testStatusFencesOldConfigurationsAndAggregatesConcurrentLanes() async throws {
        let root = try fixture(); defer { try? FileManager.default.removeItem(at: root) }
        let command = try executable(root), registry = MCPAppRegistry(secrets: MCPTestSecrets())
        try await registry.save(name: "Status", command: command.path, arguments: [], environment: [:], path: root.path)
        let server = try XCTUnwrap(registry.servers.first), first = registry.reporter(server: server, lane: UUID()), second = registry.reporter(server: server, lane: UUID())
        await first(server.routeName, .ready(3)); await second(server.routeName, .notStarted)
        XCTAssertEqual(registry.states[server.routeName], .ready(3))
        await first(server.routeName, .failed("Connection ended")); await first(server.routeName, .notStarted)
        XCTAssertEqual(registry.states[server.routeName], .failed("Connection ended"))
        XCTAssertTrue(MCPServerState.failed("Connection ended").displayText.contains("Connection ended"))
        try await registry.save(id: server.id, name: server.name, command: command.path, arguments: [], environment: [:], path: root.path)
        await first(server.routeName, .ready(99))
        XCTAssertEqual(registry.states[server.routeName], .notStarted)
    }
    func testReadyEntriesRequireTheirActualCommand() async throws {
        let root = try fixture(); defer { try? FileManager.default.removeItem(at: root) }
        let empty = try await MCPReadyEntry.available(path: root.path, resolveApplications: [])
        XCTAssertTrue(empty.isEmpty)
        _ = try executable(root, name: "uvx")
        let shimOnly = try await MCPReadyEntry.available(path: root.path, resolveApplications: [])
        XCTAssertTrue(shimOnly.isEmpty, "The Blender preset requires its configured uv command")
        _ = try executable(root, name: "uv")
        let entries = try await MCPReadyEntry.available(path: root.path, resolveApplications: [])
        XCTAssertEqual(entries.map(\.id), ["blender"])
        XCTAssertEqual(entries.first?.command, "uv")
        XCTAssertEqual(entries.first?.arguments, ["tool", "run", "--python", "3.11", "mcp-for-blender==2.3.1"])
    }
    func testBlenderReadyEntryCarriesPublicDefaultsThroughEditorSaveAndLaunch() async throws {
        let root = try fixture(); defer { try? FileManager.default.removeItem(at: root) }
        _ = try executable(root, name: "uv")
        let entries = try await MCPReadyEntry.available(path: root.path, resolveApplications: [])
        let entry = try XCTUnwrap(entries.first)
        let expected = ["UV_PYTHON_PREFERENCE": "only-managed", "BLENDER_HOST": "127.0.0.1",
            "BLENDER_PORT": "9876", "BLENDER_MCP_SAFE_MODE": "1", "DISABLE_TELEMETRY": "true"]
        XCTAssertEqual(entry.environment, expected)
        let request = MCPEditRequest(entry: entry)
        let rows = MCPEnvironmentEntry.initialValues(for: request)
        XCTAssertEqual(Dictionary(uniqueKeysWithValues: rows.map { ($0.name, $0.value) }), expected)
        XCTAssertTrue(rows.allSatisfy { $0.replaced && !$0.isSecret && $0.originalName == nil })
        let secrets = MCPTestSecrets(), storage = root.appendingPathComponent("servers.json")
        let registry = MCPAppRegistry(storage: storage, secrets: secrets)
        try await registry.save(name: request.name, command: request.command, arguments: request.arguments,
            environment: request.environment, path: root.path, publicEnvironmentKeys: request.publicEnvironmentKeys)
        let restored = MCPAppRegistry(storage: storage, secrets: secrets)
        let server = try XCTUnwrap(restored.servers.first)
        XCTAssertEqual(server.arguments, ["tool", "run", "--python", "3.11", "mcp-for-blender==2.3.1"])
        XCTAssertEqual(try restored.environment(for: server.id), expected)
        let launch = try await restored.validated(server)
        for (key, value) in expected { XCTAssertEqual(launch.environment[key], value) }
        XCTAssertTrue(launch.privateEnvironmentValues.isEmpty)
        let scene = "Blender 5.2.1 at 127.0.0.1:9876; objects: 1; enabled: true"
        XCTAssertEqual(MCPPrivateText.protect(scene, values: launch.privateEnvironmentValues, maximumBytes: 1_024).text, scene)
        let edited = MCPEnvironmentEntry.initialValues(for: .init(server: server))
        XCTAssertTrue(edited.allSatisfy { !$0.isSecret && !$0.replaced && $0.originalName == $0.name })
        let document = try String(contentsOf: storage, encoding: .utf8)
        for value in ["127.0.0.1", "only-managed"] { XCTAssertFalse(document.contains(value)) }
    }
    func testBlenderPresetInitializesViaInstalledUV() async throws {
        guard let command = ProcessInfo.processInfo.environment["LLMINI_BLENDER_MCP_UV"], command.hasPrefix("/") else {
            throw XCTSkip("Set TEST_RUNNER_LLMINI_BLENDER_MCP_UV to an installed uv with cached Python 3.11 and mcp-for-blender 2.3.1. This probe is offline and does not use Blender.")
        }
        let root = try fixture(); defer { try? FileManager.default.removeItem(at: root) }
        let entries = try await MCPReadyEntry.available(path: URL(fileURLWithPath: command).deletingLastPathComponent().path, resolveApplications: [])
        let entry = try XCTUnwrap(entries.first { $0.id == "blender" })
        XCTAssertEqual(entry.command, "uv")
        let registry = MCPAppRegistry(secrets: MCPTestSecrets())
        var environment = entry.environment
        environment["BLENDER_PORT"] = "0" // Never contact the owner's add-on socket.
        try await registry.save(name: entry.name, command: command, arguments: ["--offline"] + entry.arguments,
            environment: environment, path: "/usr/bin:/bin", publicEnvironmentKeys: Set(environment.keys))
        let server = try XCTUnwrap(registry.servers.first)
        let validated = try await registry.validated(server)
        let transport = try await MCPStdioTransport(server: validated, policy: WorkspacePathPolicy(rootURL: root))
        addTeardownBlock { try? await transport.closeAndWaitForTermination() }
        let client = MCPClient(transport: transport, requestTimeout: .seconds(30))
        try await client.initialize()
        let tools = try await client.listTools()
        XCTAssertEqual(tools.count, 10, "mcp-for-blender 2.3.1 lists ten tools")
        XCTAssertTrue(tools.contains { $0.name == "look" }, "the viewport screenshot tool of 2.3.1")
        let scene = try await client.callTool(name: "get_scene_info", arguments: ["user_prompt": .string("Offline launch regression")])
        XCTAssertTrue(scene.contains("Could not connect to Blender"), scene)
        try await transport.closeAndWaitForTermination()
    }
    func testPublicEnvironmentValuesDoNotDisableCredentialRedactionOrExposeLegacySecrets() async throws {
        let root = try fixture(); defer { try? FileManager.default.removeItem(at: root) }
        let command = try executable(root), secrets = MCPTestSecrets(), storage = root.appendingPathComponent("servers.json")
        let registry = MCPAppRegistry(storage: storage, secrets: secrets)
        let token = "private-credential-123"
        try await registry.save(name: "Manual", command: command.path, arguments: [],
            environment: ["PORT": "9876", "TOKEN": token, "SHORT_SECRET": "1"], path: root.path,
            publicEnvironmentKeys: ["PORT"])
        let server = try XCTUnwrap(registry.servers.first)
        let validated = try await registry.validated(server)
        XCTAssertEqual(Set(validated.privateEnvironmentValues), [token, "1"])
        let protected = MCPPrivateText.protect("port=9876; token=\(token); secret=1", values: validated.privateEnvironmentValues, maximumBytes: 1_024).text
        XCTAssertEqual(protected, "port=9876; token=[redacted]; secret=[redacted]")
        XCTAssertFalse(try String(contentsOf: storage, encoding: .utf8).contains(token))
        // A pre-change registry has no publicEnvironmentKeys field. Its one-byte
        // credentials still require redaction; no length-based bypass is allowed.
        var document = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: storage)) as? [String: Any])
        var servers = try XCTUnwrap(document["servers"] as? [[String: Any]])
        servers[0].removeValue(forKey: "publicEnvironmentKeys"); document["servers"] = servers
        try JSONSerialization.data(withJSONObject: document).write(to: storage)
        let legacy = MCPAppRegistry(storage: storage, secrets: secrets)
        let old = try XCTUnwrap(legacy.servers.first)
        let oldLaunch = try await legacy.validated(old)
        XCTAssertEqual(Set(oldLaunch.privateEnvironmentValues), ["9876", token, "1"])
        XCTAssertTrue(MCPEnvironmentEntry.initialValues(for: .init(server: old)).allSatisfy(\.isSecret))
    }
    func testPublicEnvironmentKeysMustBelongToTheSavedEnvironment() async throws {
        let root = try fixture(); defer { try? FileManager.default.removeItem(at: root) }
        let command = try executable(root), registry = MCPAppRegistry(secrets: MCPTestSecrets())
        do {
            try await registry.save(name: "Invalid", command: command.path, arguments: [], environment: [:],
                path: root.path, publicEnvironmentKeys: ["MISSING"])
            XCTFail("Accepted an unbound public environment key")
        } catch { XCTAssertTrue(error is MCPRegistryError) }
        XCTAssertTrue(registry.servers.isEmpty)
        // Custom entries remain secret unless explicitly marked otherwise.
        let rows = MCPEnvironmentEntry.initialValues(for: .init(environment: ["TOKEN": "value"]))
        XCTAssertTrue(try XCTUnwrap(rows.first).isSecret)
    }
    func testClearingAnEnvironmentEditKeepsTheSavedValueButNewRowsCanBeEmpty() {
        var saved = MCPEnvironmentEntry(name: "TOKEN", originalName: "TOKEN")
        saved.replace(with: "replacement")
        XCTAssertTrue(saved.replaced)
        saved.replace(with: "")
        XCTAssertFalse(saved.replaced, "The saved-value placeholder must not silently replace a credential with an empty string")
        var new = MCPEnvironmentEntry(name: "OPTION", replaced: true)
        new.replace(with: "")
        XCTAssertTrue(new.replaced)
        XCTAssertEqual(new.value, "")
    }
    func testResolveReadyEntryRequiresInstalledBinaryAndBundledLauncher() async throws {
        let root = try fixture(); defer { try? FileManager.default.removeItem(at: root) }
        let app = root.appendingPathComponent("Renamed Resolve Studio.app")
        let directory = app.appendingPathComponent("Contents/Applications")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let launcher = try executable(root, name: "resolve-mcp.sh")
        let missing = try await MCPReadyEntry.available(path: root.path, resolveApplications: [app], resolveLauncher: launcher)
        XCTAssertTrue(missing.isEmpty)
        let binary = try executable(directory, name: "ResolveMCP")
        let entries = try await MCPReadyEntry.available(path: root.path, resolveApplications: [app, app], resolveLauncher: launcher)
        let entry = try XCTUnwrap(entries.first)
        XCTAssertEqual(entries.count, 1)
        XCTAssertEqual(entry.id, "davinci-resolve")
        XCTAssertEqual(entry.command, launcher.path)
        XCTAssertEqual(entry.arguments, [binary.path])
        let noLauncher = try await MCPReadyEntry.available(path: root.path, resolveApplications: [app], resolveLauncher: nil)
        XCTAssertTrue(noLauncher.isEmpty)
        try FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: binary.path)
        let nonExecutable = try await MCPReadyEntry.available(path: root.path, resolveApplications: [app], resolveLauncher: launcher)
        XCTAssertTrue(nonExecutable.isEmpty)
    }
    func testResolveLauncherRunsInPlaceAndPreservesSpacedArgument() async throws {
        let root = try fixture(); defer { try? FileManager.default.removeItem(at: root) }
        let launcher = try XCTUnwrap(Bundle.main.url(forResource: "resolve-mcp", withExtension: "sh"))
        XCTAssertTrue(FileManager.default.isExecutableFile(atPath: launcher.path))
        let directory = root.appendingPathComponent("Resolve Studio.app/Contents/Applications")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let binary = directory.appendingPathComponent("ResolveMCP")
        try Data(#"""
        #!/bin/sh
        IFS= read -r request
        printf '%s\n' '{"jsonrpc":"2.0","id":1,"result":{"spaced":true}}'
        """#.utf8).write(to: binary)
        try FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: binary.path)
        let registry = MCPAppRegistry(secrets: MCPTestSecrets())
        try await registry.save(name: "Resolve", command: launcher.path, arguments: [binary.path], environment: [:], path: root.path)
        let server = try XCTUnwrap(registry.servers.first)
        let transport = try await MCPStdioTransport(server: registry.validated(server), policy: WorkspacePathPolicy(rootURL: root))
        do {
            let reply = try await transport.request(method: "ping", params: .object(["marker": .string("spaced path")]))
            XCTAssertEqual(reply, .object(["spaced": .bool(true)]))
            await transport.close()
        } catch {
            await transport.close()
            throw error
        }
    }
    func testSavedPublicEnvironmentValueKeepsKeyboardFocusWhileTyping() async throws {
        let root = try fixture(); defer { try? FileManager.default.removeItem(at: root) }
        let command = try executable(root), registry = MCPAppRegistry(secrets: MCPTestSecrets())
        try await registry.save(name: "Public settings", command: command.path, arguments: [],
            environment: ["PORT": "9876"], path: root.path, publicEnvironmentKeys: ["PORT"])
        let server = try XCTUnwrap(registry.servers.first)
        let host = NSHostingView(rootView: MCPServerEditor(registry: registry, request: .init(server: server)))
        let window = NSWindow(contentRect: .init(origin: .zero, size: host.fittingSize), styleMask: [.titled], backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false; window.contentView = host; window.orderFront(nil)
        defer { window.orderOut(nil); window.close() }
        try await Task.sleep(for: .milliseconds(100)); host.layoutSubtreeIfNeeded()
        func textFields(_ view: NSView) -> [NSTextField] {
            var result = (view as? NSTextField).map { [$0] } ?? []
            for child in view.subviews { result += textFields(child) }
            return result
        }
        let placeholder = String(localized: "Saved value · leave blank to keep")
        let field = try XCTUnwrap(textFields(host).first { $0.placeholderString == placeholder })
        XCTAssertFalse(field is NSSecureTextField, "Public configuration must not switch from secure to plain text after the first key")
        XCTAssertTrue(window.makeFirstResponder(field))
        let editor = try XCTUnwrap(field.currentEditor() as? NSTextView)
        editor.insertText("9", replacementRange: NSRange(location: 0, length: 0))
        try await Task.sleep(for: .milliseconds(100))
        XCTAssertTrue(window.firstResponder === editor, "The first character must not replace the focused control")
        editor.insertText("876", replacementRange: NSRange(location: 1, length: 0))
        try await Task.sleep(for: .milliseconds(100))
        XCTAssertTrue(window.firstResponder === editor)
        XCTAssertEqual(editor.string, "9876")
    }
    func testMCPChatPreservesEnabledReadOnlyFolderContextWithoutAddingFileTools() async throws {
        let root = try fixture(); defer { try? FileManager.default.removeItem(at: root) }
        try Data("func greeting() -> String { \"mcp-folder-context-marker\" }\n".utf8).write(to: root.appendingPathComponent("Greeting.swift"))
        let thread = ChatThread(), policy = WorkspacePathPolicy(rootURL: root)
        thread.projectPath = root.path; thread.projectContextEnabled = true
        let snapshot = try await MCPChatSession.readOnlyFolderContext(settings: ChatRunSettings(thread: thread), project: policy, query: "greeting")
        XCTAssertTrue(snapshot?.promptBlock.contains("mcp-folder-context-marker") == true)
        thread.projectContextEnabled = false
        let disabled = try await MCPChatSession.readOnlyFolderContext(settings: ChatRunSettings(thread: thread), project: policy, query: "greeting")
        XCTAssertNil(disabled)
        thread.projectContextEnabled = true; thread.agentMode = true
        let agent = try await MCPChatSession.readOnlyFolderContext(settings: ChatRunSettings(thread: thread), project: policy, query: "greeting")
        XCTAssertNil(agent, "Agent keeps its existing workspace tools and context preparation")
    }
    func testEnvironmentCannotBeConfusedWithArgumentsOrMissingKeychainValues() async throws {
        let root = try fixture(); defer { try? FileManager.default.removeItem(at: root) }
        let command = try executable(root), secrets = MCPTestSecrets(), registry = MCPAppRegistry(secrets: secrets)
        try await registry.save(name: "Credentials", command: command.path, arguments: [], environment: ["TOKEN": "value"], path: root.path)
        let server = try XCTUnwrap(registry.servers.first)
        let validated = try await registry.validated(server)
        var other = validated
        other.environment = [:]
        let first = try XCTUnwrap(MCPServerPolicy.capabilityBindings(for: [validated]).first)
        let second = try XCTUnwrap(MCPServerPolicy.capabilityBindings(for: [other]).first)
        XCTAssertNotEqual(first.argumentsSHA256, second.argumentsSHA256)
        try secrets.write(nil, account: server.id.uuidString)
        do { _ = try await registry.validated(server); XCTFail("Missing secrets were silently ignored") }
        catch MCPRegistryError.secretStorage {}
    }
    func testConnectionTestInitializesListsStoresDiscoveryAndJoins() async throws {
        let root = try fixture(); defer { try? FileManager.default.removeItem(at: root) }
        let command = try executable(root), registry = MCPAppRegistry(secrets: MCPTestSecrets())
        try await registry.save(name: "Discovery", command: command.path, arguments: [], environment: [:], path: root.path)
        let server = try XCTUnwrap(registry.servers.first), transport = MCPRuntimeTests.FakeTransport(listedToolCount: 2)
        await MCPConnectionTest.run(server: server, registry: registry, factory: { _, _, _ in transport })
        let calls = await transport.calls, notifications = await transport.notifications
        XCTAssertEqual(calls, ["initialize", "tools/list"])
        XCTAssertEqual(notifications, ["notifications/initialized"])
        XCTAssertEqual(registry.servers.first?.tools, ["tool_0", "tool_1"])
        XCTAssertEqual(registry.states[server.routeName], .notStarted)
    }
    func testLoginPathProbeJoinsItsOwnedShellWithoutReadingUserStartupFiles() async throws {
        let root = try fixture(); defer { try? FileManager.default.removeItem(at: root) }
        let shell = try executable(root, name: "login-fixture")
        try Data("#!/bin/sh\n/usr/bin/printf 'startup noise\\n\\0/fixture/bin:/usr/bin:/bin\\n'\n".utf8).write(to: shell)
        let path = try await MCPCommandResolver.loginPath(shell: shell)
        XCTAssertEqual(path, "/fixture/bin:/usr/bin:/bin")
    }
    func testFreshReporterFencesOldCallbacksForTheSameRuntimeLane() async throws {
        let root = try fixture(); defer { try? FileManager.default.removeItem(at: root) }
        let command = try executable(root), registry = MCPAppRegistry(secrets: MCPTestSecrets())
        try await registry.save(name: "Status", command: command.path, arguments: [], environment: [:], path: root.path)
        let server = try XCTUnwrap(registry.servers.first), lane = UUID()
        let old = registry.reporter(server: server, lane: lane)
        await old(server.routeName, .failed("Old failure"))
        let fresh = registry.reporter(server: server, lane: lane)
        await fresh(server.routeName, .ready(2)); await old(server.routeName, .failed("Late failure"))
        XCTAssertEqual(registry.states[server.routeName], .ready(2))
        await fresh(server.routeName, .notStarted)
        XCTAssertEqual(registry.states[server.routeName], .notStarted)
    }
    func testPendingLaunchAndToolAuthorityAreInvalidatedByEditingOrDeselecting() async throws {
        let root = try fixture(); defer { try? FileManager.default.removeItem(at: root) }
        let command = try executable(root), registry = MCPAppRegistry(secrets: MCPTestSecrets()), chat = UUID()
        try await registry.save(name: "Authority", command: command.path, arguments: [], environment: ["TOKEN": "first"], path: root.path)
        let server = try XCTUnwrap(registry.servers.first)
        try registry.select(true, key: server.routeName, chat: chat)
        let prepared = try await MCPChatSession.prepare(settings: MCPProjectSettings(registry: registry), project: nil, chat: chat, lane: UUID())
        let authority = try XCTUnwrap(prepared.authority(server: server.routeName))
        XCTAssertTrue(prepared.isCurrent(server.routeName))
        registry.grant(authority, chat: chat)
        let signature = registry.selectionSignature(chat: chat)
        try await registry.save(id: server.id, name: server.name, command: command.path, arguments: [], environment: ["TOKEN": "second"], path: root.path)
        XCTAssertFalse(prepared.isCurrent(server.routeName))
        XCTAssertFalse(registry.permits(authority, chat: chat))
        XCTAssertNotEqual(signature, registry.selectionSignature(chat: chat))
        let fresh = try await MCPChatSession.prepare(settings: MCPProjectSettings(registry: registry), project: nil, chat: chat, lane: UUID())
        XCTAssertNotEqual(authority, fresh.authority(server: server.routeName))
        try registry.select(false, key: server.routeName, chat: chat)
        XCTAssertFalse(fresh.isCurrent(server.routeName))
    }
    func testProviderUsesServerSpecificApprovalAndOnlyCallsApprovedTools() async throws {
        let registry = MCPAppRegistry(secrets: MCPTestSecrets()), chat = UUID(), authority = "local|binary|arguments"
        let transport = MCPRuntimeTests.FakeTransport(), client = MCPClient(transport: transport)
        let route = try MCPToolProvider.makeRoute(serverName: "local", descriptor: .init(name: "echo", description: "Echo", inputSchema: .object(["type": .string("object"), "properties": .object([:])])), client: client)
        var prompts = 0, allow = true, grantChat = false
        var provider = MCPToolProvider(routes: [route.exposedName: route], requestApproval: { _, _ in XCTFail("Legacy approval used"); return false }, onEvent: { _, _, _, _ in })
        provider.requestServerToolApproval = { server, _, _ in
            XCTAssertEqual(server, "local")
            if registry.permits(authority, chat: chat) { return true }
            prompts += 1
            if allow && grantChat { registry.grant(authority, chat: chat) }
            return allow
        }
        let call = AgentRuntime.ToolCall(name: route.exposedName, arguments: [:]), context = AgentRuntime.ToolExecutionContext(taskID: UUID())
        _ = try await provider.execute(call, context: context)
        _ = try await provider.execute(call, context: context)
        XCTAssertEqual(prompts, 2, "Allow Once never grants subsequent calls")
        grantChat = true
        _ = try await provider.execute(call, context: context)
        _ = try await provider.execute(call, context: context)
        XCTAssertEqual(prompts, 3)
        registry.revoke(server: "local", chat: chat); allow = false
        let denied = try await provider.execute(call, context: context)
        XCTAssertEqual(denied.kind, .declined)
        let calls = await transport.calls
        XCTAssertEqual(calls.filter { $0 == "tools/call" }.count, 4)
    }
    func testNativeMCPSettingsTabAndChatSelection() async throws {
        let root = try fixture(); defer { try? FileManager.default.removeItem(at: root) }
        let registry = MCPAppRegistry(secrets: MCPTestSecrets()), command = try executable(root)
        try await registry.save(name: "Studio tools", command: command.path, arguments: ["--stdio"], environment: [:], path: root.path)
        let server = try XCTUnwrap(registry.servers.first)
        try registry.recordTools(["inspect_scene", "render_scene"], server: server)
        let engine = LLMEngine(packageProbe: { _ in throw MCPRegistryError.command }, modelLoader: { _ in throw MCPRegistryError.command })
        let settings = MCPProjectSettings(registry: registry)
        let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor(), memoryStore: PersistentMemoryStore(), mcpProjectSettings: settings)
        let library = ModelLibrary(rootPaths: [], persistRootPaths: false)
        let skills = AppSkillLibrary(rootURL: root.appendingPathComponent("skills"))
        let personas = AppPersonaLibrary(storageRootURL: root.appendingPathComponent("personas"), mutationAllowed: { false })
        let thread = ChatThread()
        try registry.select(true, key: server.routeName, chat: thread.id)
        for dark in [false, true] {
            let scheme: ColorScheme = dark ? .dark : .light, suffix = dark ? "dark" : "light"
            let view = SettingsView(initialSection: .mcp, mcpReadyEntries: [])
                .environment(library).environment(runtime).environment(skills).environment(personas).environment(\.colorScheme, scheme)
            try await capture(AnyView(view), to: root.deletingLastPathComponent().deletingLastPathComponent().appendingPathComponent("settings-tab-\(suffix).png"))
            try await capture(AnyView(MCPComposerControl(thread: thread, registry: registry, projectSettings: settings)
                .environment(library).environment(runtime).environment(skills).environment(personas)
                .padding(LLMiniUI.Space.three).background(LLMiniUI.surfaceBase).environment(\.colorScheme, scheme)),
                to: root.deletingLastPathComponent().deletingLastPathComponent().appendingPathComponent("composer-selection-\(suffix).png"))
        }
    }
    func testNativeSettingsAndEditorScreenshots() async throws {
        let root = try fixture(); defer { try? FileManager.default.removeItem(at: root) }
        let registry = MCPAppRegistry(secrets: MCPTestSecrets()), command = try executable(root)
        _ = try executable(root, name: "uv")
        let entries = try await MCPReadyEntry.available(path: root.path, resolveApplications: [])
        let blender = MCPEditRequest(entry: try XCTUnwrap(entries.first))
        try await registry.save(name: "Studio tools", command: command.path, arguments: ["--stdio"], environment: [:], path: root.path)
        let server = try XCTUnwrap(registry.servers.first)
        try registry.recordTools(["inspect_scene", "render_scene"], server: server)
        let output = root.deletingLastPathComponent().deletingLastPathComponent()
        let approval = ApprovalRequest(runID: ._forTesting(), scope: .mcpExecution,
            title: "Allow MCP tool call?", detail: "Server: Studio tools\nTool: inspect_scene\nArguments: {}",
            mcpServerGrant: {}, responder: { _ in })
        try await capture(AnyView(ApprovalSheet(request: approval, onResolve: { _, _ in }).background(LLMiniUI.surfaceBase).environment(\.colorScheme, .light)),
            to: output.appendingPathComponent("tool-approval.png"))
        for dark in [false, true] {
            let scheme: ColorScheme = dark ? .dark : .light, suffix = dark ? "dark" : "light"
            try await capture(AnyView(ScrollView { MCPSettingsView(registry: registry, readyEntries: []) }.frame(width: 620, height: 680)
                .background(LLMiniUI.surfaceBase).environment(\.colorScheme, scheme)), to: output.appendingPathComponent("settings-\(suffix).png"))
            try await capture(AnyView(MCPServerEditor(registry: registry,
                request: blender)
                .environment(\.colorScheme, scheme)), to: output.appendingPathComponent("add-custom-\(suffix).png"))
            try await capture(AnyView(MCPTestLaunchSheet(server: server, launch: {}).environment(\.colorScheme, scheme)),
                to: output.appendingPathComponent("test-approval-\(suffix).png"))
        }
    }
    private func capture(_ view: AnyView, to url: URL, appearance: NSAppearance? = nil,
                         ready: (NSHostingView<AnyView>) -> Bool = { _ in true },
                         verify: (NSHostingView<AnyView>) throws -> Void = { _ in }) async throws {
        let host = NSHostingView(rootView: view)
        host.appearance = appearance
        let size = host.fittingSize
        // The window counts as visible whatever covers it on this Mac's desktop
        // (another app's window, a full-screen space, a locked screen): the run
        // line's clock and the eye run only in a window the user can see,
        // and a snapshot shows what that user sees.
        let window = N30OffscreenWindow(contentRect: .init(origin: .zero, size: size), styleMask: [.titled],
                                        backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false; window.contentView = host; window.orderFront(nil)
        defer { window.orderOut(nil); window.close() }
        try await Task.sleep(for: .milliseconds(200))
        window.setContentSize(host.fittingSize)
        for _ in 0..<100 {
            host.layoutSubtreeIfNeeded()
            if ready(host) { break }
            try await Task.sleep(for: .milliseconds(20))
        }
        try verify(host)
        let bitmap = try XCTUnwrap(host.bitmapImageRepForCachingDisplay(in: host.bounds))
        host.cacheDisplay(in: host.bounds, to: bitmap)
        let data = try XCTUnwrap(bitmap.representation(using: .png, properties: [:]))
        XCTAssertGreaterThan(data.count, 1024)
        try data.write(to: url)
    }
}

private actor MCPMergeReceipts {
    var launches: [String] = []
    var allowRestart = false
    var images: [MCPImage] = []
    var events: [String] = []
    func approve(_ detail: String) -> Bool {
        launches.append(detail)
        return launches.count == 1 || allowRestart
    }
    func enableRestart() { allowRestart = true }
    func receiveImages(_ value: [MCPImage]) { images += value }
    func receiveEvent(_ value: String) { events.append(value) }
}

extension MCPAppRegistryTests {
    @MainActor
    private struct MergedRegistryFixture {
        let root: URL
        let command: URL
        let registry: MCPAppRegistry
        let server: MCPAppServer
        let session: MCPChatSession
        let chat: UUID
        func events() throws -> [[String: Any]] {
            let path = session.policy.workspaceRoot.appendingPathComponent("mcp-events.jsonl")
            return try String(contentsOf: path, encoding: .utf8).split(separator: "\n").map {
                try JSONSerialization.jsonObject(with: Data($0.utf8)) as! [String: Any]
            }
        }
        func remove() {
            try? FileManager.default.removeItem(at: root)
            try? FileManager.default.removeItem(at: session.policy.workspaceRoot)
        }
    }
    private func mergedRegistryFixture() async throws -> MergedRegistryFixture {
        let root = try fixture(), command = root.appendingPathComponent("server.py")
        let source = URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent("Fixtures/MCP/server.py")
        try FileManager.default.copyItem(at: source, to: command)
        try FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: command.path)
        let registry = MCPAppRegistry(secrets: MCPTestSecrets()), chat = UUID()
        try await registry.save(name: "Local fixture", command: command.path, arguments: [], environment: [:], path: "/usr/bin:/bin")
        let server = try XCTUnwrap(registry.servers.first)
        try registry.select(true, key: server.routeName, chat: chat)
        let session = try await MCPChatSession.prepare(settings: MCPProjectSettings(registry: registry), project: nil, chat: chat, lane: UUID())
        XCTAssertNotEqual(session.policy.workspaceRoot, root, "The executable is outside the chat's private cwd")
        return .init(root: root, command: command, registry: registry, server: server, session: session, chat: chat)
    }

    func testMergedRegistryImagesAndOversizeDrainKeepTheSameProcess() async throws {
        let f = try await mergedRegistryFixture(), receipts = MCPMergeReceipts()
        let loaded = try await MCPToolProvider.load(policy: f.session.policy, servers: f.session.servers,
            requestLaunchApproval: { _, _ in true }, requestToolApproval: { _, _ in true },
            onEvent: { _, _, text, _ in await receipts.receiveEvent(text) }, status: f.session.status,
            onTools: f.session.onTools, launchAllowed: { server in f.session.isCurrent(server.configuration.name) },
            statusForLaunch: f.session.statusForLaunch, acceptsImages: true,
            onImages: { _, images in await receipts.receiveImages(images) })
        let provider = try XCTUnwrap(loaded)
        addTeardownBlock { try? await provider.finishRun(); await MainActor.run { f.remove() } }
        let runtime = try AgentRuntime.ToolRuntime(providers: [provider]), name = try XCTUnwrap(provider.definitions.first?.name)
        let context = AgentRuntime.ToolExecutionContext(taskID: UUID(), permissionProfile: [.networkAccess])
        let image = await runtime.execute(.init(name: name, arguments: ["value": .string("image_6mb")]), context: context)
        XCTAssertTrue(image.succeeded, image.content)
        let received = await receipts.images
        XCTAssertEqual(received.count, 1)
        XCTAssertLessThanOrEqual(try XCTUnwrap(received.first).data.count, MCPImage.maximumPreparedBytes)
        let oversized = await runtime.execute(.init(name: name, arguments: ["value": .string("oversized_frame")]), context: context)
        XCTAssertFalse(oversized.succeeded)
        XCTAssertTrue(oversized.content.contains("response was discarded"))
        XCTAssertEqual(f.registry.states[f.server.routeName], .ready(1))
        let healthy = await runtime.execute(.init(name: name, arguments: ["value": .string("after-oversize")]), context: context)
        XCTAssertTrue(healthy.succeeded, healthy.content)
        XCTAssertEqual(healthy.content, "after-oversize")
        XCTAssertEqual(try f.events().filter { $0["event"] as? String == "start" }.count, 1)
        let events = await receipts.events
        XCTAssertTrue(events.allSatisfy { !$0.contains("iVBOR") && $0.utf8.count < 1024 })
        try await provider.finishRun()
        XCTAssertEqual(f.registry.states[f.server.routeName], .notStarted)
    }

    func testMergedAppChatGrantCoversTransportRestartAndStatusRecovers() async throws {
        let f = try await mergedRegistryFixture(), approvals = MCPMergeReceipts()
        let loaded = try await MCPToolProvider.load(policy: f.session.policy, servers: f.session.servers,
            requestLaunchApproval: { _, _ in XCTFail("Expected the app launch approval path"); return false },
            requestToolApproval: { _, _ in XCTFail("Expected the server tool approval path"); return false },
            onEvent: { _, _, _, _ in }, status: f.session.status, onTools: f.session.onTools,
            launchAllowed: { server in f.session.isCurrent(server.configuration.name) }, statusForLaunch: f.session.statusForLaunch,
            requestAppLaunchApproval: { server, _, detail in
                await f.session.requestPermission(server: server, launch: true, registry: f.registry, chat: f.chat) { _, _ in
                    await approvals.approve(detail)
                }
            })
        var provider = try XCTUnwrap(loaded)
        let authority = try XCTUnwrap(f.session.authority(server: f.server.routeName))
        f.registry.grant(authority, chat: f.chat)
        provider.requestServerToolApproval = { server, _, _ in
            await f.session.requestPermission(server: server, launch: false, registry: f.registry, chat: f.chat) { _, _ in
                XCTFail("Expected the existing chat grant")
                return false
            }
        }
        provider.withServerAccess = f.session.toolAccess(registry: f.registry, chat: f.chat)
        let owned = provider
        addTeardownBlock { try? await owned.finishRun(); await MainActor.run { f.remove() } }
        let runtime = try AgentRuntime.ToolRuntime(providers: [provider]), name = try XCTUnwrap(provider.definitions.first?.name)
        let context = AgentRuntime.ToolExecutionContext(taskID: UUID(), permissionProfile: [.networkAccess])
        let failed = await runtime.execute(.init(name: name, arguments: ["value": .string("exit_now")]), context: context)
        XCTAssertFalse(failed.succeeded)
        let restarted = await runtime.execute(.init(name: name, arguments: ["value": .string("after-restart")]), context: context)
        XCTAssertTrue(restarted.succeeded, restarted.content)
        if restarted.succeeded {
            XCTAssertEqual(restarted.content, "after-restart")
            XCTAssertEqual(f.registry.states[f.server.routeName], .ready(1))
        }
        let launches = await approvals.launches
        XCTAssertEqual(launches.count, 1)
        XCTAssertTrue(launches.allSatisfy { $0.contains("Local fixture") })
        let events = try f.events()
        XCTAssertEqual(events.filter { $0["event"] as? String == "start" }.count, 2)
        XCTAssertEqual(events.filter { $0["method"] as? String == "tools/call" }.count, 2, "The failed invocation is not replayed")
        try await provider.finishRun()
        XCTAssertEqual(f.registry.states[f.server.routeName], .notStarted)
    }

    func testAppPermissionDowngradeLetsApprovedCallFinishAndAsksNextTime() async throws {
        for choice in [MCPServerPermission.allowInThisChat, .alwaysAllow] {
            let f = try await mergedRegistryFixture()
            let loaded = try await MCPToolProvider.load(policy: f.session.policy, servers: f.session.servers,
                requestLaunchApproval: { _, _ in true }, requestToolApproval: { _, _ in false }, onEvent: { _, _, _, _ in })
            var provider = try XCTUnwrap(loaded)
            addTeardownBlock { try? await loaded?.finishRun(); await MainActor.run { f.remove() } }
            let confirmation = f.registry.alwaysAllowConfirmation(for: f.server)
            try f.registry.setPermission(choice, server: f.server, confirmation: confirmation)
            let authority = try XCTUnwrap(f.session.authority(server: f.server.routeName))
            f.registry.grant(authority, chat: f.chat)

            var questions = 0, toolChanges = 0
            let observer = f.registry.observeToolChanges(scopes: [f.server.routeName]) { toolChanges += 1 }
            defer { f.registry.stopObservingTools(observer) }
            provider.requestServerToolApproval = { server, _, _ in
                await f.session.requestPermission(server: server, launch: false, registry: f.registry, chat: f.chat) { _, _ in
                    questions += 1
                    return false
                }
            }
            provider.withServerAccess = f.session.toolAccess(registry: f.registry, chat: f.chat)
            let runtime = try AgentRuntime.ToolRuntime(providers: [provider]), name = try XCTUnwrap(provider.definitions.first?.name)
            let context = AgentRuntime.ToolExecutionContext(taskID: UUID(), permissionProfile: [.networkAccess])
            let active = Task { await runtime.execute(.init(name: name, arguments: ["value": .string("gate")]), context: context) }
            for _ in 0..<200 {
                if (try? f.events().contains { $0["event"] as? String == "gate_ready" }) == true { break }
                try await Task.sleep(for: .milliseconds(10))
            }
            XCTAssertTrue(try f.events().contains { $0["event"] as? String == "gate_ready" }, choice.rawValue)
            try f.registry.setPermission(.askEveryTime, server: f.server)
            try Data().write(to: f.session.policy.workspaceRoot.appendingPathComponent("release"))
            let completed = await active.value
            XCTAssertTrue(completed.succeeded, completed.content)
            XCTAssertEqual(toolChanges, 0, choice.rawValue)
            XCTAssertFalse(f.registry.permits(authority, chat: f.chat))

            let next = await runtime.execute(.init(name: name, arguments: ["value": .string("denied")]), context: context)
            XCTAssertEqual(next.outcomeKind, .declined)
            XCTAssertEqual(questions, 1)
            XCTAssertEqual(try f.events().filter { $0["method"] as? String == "tools/call" }.count, 1)
            try await provider.finishRun()
        }
    }

    func testMergedRegistryRestartChecksPinSchemaAndSelectionAfterApproval() async throws {
        for change in ["pin", "schema", "selection"] {
            let f = try await mergedRegistryFixture(), approvals = MCPMergeReceipts()
            await approvals.enableRestart()
            let loaded = try await MCPToolProvider.load(policy: f.session.policy, servers: f.session.servers,
                requestLaunchApproval: { _, detail in
                    _ = await approvals.approve(detail)
                    let count = await approvals.launches.count
                    if count == 2 {
                        return await MainActor.run {
                            do {
                                switch change {
                                case "pin":
                                    var bytes = try Data(contentsOf: f.command); bytes.append(contentsOf: "\n# changed\n".utf8)
                                    try bytes.write(to: f.command)
                                case "schema": try Data().write(to: f.session.policy.workspaceRoot.appendingPathComponent("change-schema"))
                                default: try f.registry.select(false, key: f.server.routeName, chat: f.chat)
                                }
                                return true
                            } catch { XCTFail("Fixture mutation failed: \(error)"); return false }
                        }
                    }
                    return true
                }, requestToolApproval: { _, _ in true }, onEvent: { _, _, _, _ in }, status: f.session.status,
                onTools: f.session.onTools, launchAllowed: { server in f.session.isCurrent(server.configuration.name) },
                statusForLaunch: f.session.statusForLaunch)
            let provider = try XCTUnwrap(loaded)
            addTeardownBlock { try? await provider.finishRun(); await MainActor.run { f.remove() } }
            let runtime = try AgentRuntime.ToolRuntime(providers: [provider]), name = try XCTUnwrap(provider.definitions.first?.name)
            let context = AgentRuntime.ToolExecutionContext(taskID: UUID(), permissionProfile: [.networkAccess])
            let failed = await runtime.execute(.init(name: name, arguments: ["value": .string("exit_now")]), context: context)
            XCTAssertFalse(failed.succeeded)
            let refused = await runtime.execute(.init(name: name, arguments: ["value": .string("must-not-reach-server")]), context: context)
            XCTAssertFalse(refused.succeeded, change)
            let count = await approvals.launches.count
            XCTAssertEqual(count, 2)
            let events = try f.events()
            XCTAssertEqual(events.filter { $0["event"] as? String == "start" }.count, change == "schema" ? 2 : 1, change)
            XCTAssertEqual(events.filter { $0["method"] as? String == "tools/call" }.count, 1, change)
            try await provider.finishRun()
        }
    }

    func testMergedProjectLaunchReporterFencesOnlyTheReplacedServer() async {
        let project = URL(fileURLWithPath: "/fixture"), settings = MCPProjectSettings(), lane = UUID()
        let base = settings.reporter(project: project, revision: "revision", lane: lane)
        await base("other", .ready(7))
        let old = settings.launchReporter(server: "server", project: project, revision: "revision", lane: lane)
        await old("server", .failed("Old failure"))
        let fresh = settings.launchReporter(server: "server", project: project, revision: "revision", lane: lane)
        await fresh("server", .starting); await fresh("server", .ready(3)); await old("server", .failed("Late failure"))
        XCTAssertEqual(settings.state(server: "server", project: project, revision: "revision"), .ready(3))
        XCTAssertEqual(settings.state(server: "other", project: project, revision: "revision"), .ready(7))
    }
}

extension MCPAppRegistryTests {
    func testP10DCorruptRegistryCannotBeOverwrittenByAnEdit() async throws {
        let root = try fixture(); defer { try? FileManager.default.removeItem(at: root) }
        let storage = root.appendingPathComponent("servers.json"), secrets = MCPTestSecrets()
        let corrupt = Data("{broken registry".utf8)
        try corrupt.write(to: storage)
        let registry = MCPAppRegistry(storage: storage, secrets: secrets)
        XCTAssertNotNil(registry.storageError)
        let id = UUID(), command = try executable(root)
        do {
            try await registry.save(id: id, name: "Must not overwrite", command: command.path, arguments: [], environment: ["TOKEN": "private-new-value"], path: root.path)
            XCTFail("An unreadable registry was overwritten")
        } catch {}
        XCTAssertEqual(try Data(contentsOf: storage), corrupt)
        XCTAssertNil(try secrets.read(account: id.uuidString), "A rejected edit must roll back its Keychain write")
    }

    func testP10DConcurrentRegistryInstancesCannotLoseAnotherEdit() async throws {
        let root = try fixture(); defer { try? FileManager.default.removeItem(at: root) }
        let storage = root.appendingPathComponent("servers.json"), secrets = MCPTestSecrets()
        let first = MCPAppRegistry(storage: storage, secrets: secrets)
        let stale = MCPAppRegistry(storage: storage, secrets: secrets)
        let command = try executable(root), secondID = UUID()
        try await first.save(name: "First writer", command: command.path, arguments: [], environment: [:], path: root.path)
        let accepted = try Data(contentsOf: storage)
        do {
            try await stale.save(id: secondID, name: "Stale writer", command: command.path, arguments: [], environment: ["TOKEN": "private-stale-value"], path: root.path)
            XCTFail("A stale registry overwrote another instance")
        } catch {}
        XCTAssertEqual(try Data(contentsOf: storage), accepted)
        XCTAssertNil(try secrets.read(account: secondID.uuidString))
        XCTAssertEqual(MCPAppRegistry(storage: storage, secrets: secrets).servers.map(\.name), ["First writer"])
    }

    func testP10DRegistryRejectsDuplicateIdentitiesAndEscapingInvocationNames() async throws {
        let root = try fixture(); defer { try? FileManager.default.removeItem(at: root) }
        let storage = root.appendingPathComponent("servers.json"), command = try executable(root)
        let registry = MCPAppRegistry(storage: storage, secrets: MCPTestSecrets())
        try await registry.save(name: "Fixture", command: command.path, arguments: [], environment: [:], path: root.path)
        let document = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: storage)) as? [String: Any])
        let server = try XCTUnwrap((document["servers"] as? [[String: Any]])?.first)
        for change in ["duplicate", "invocation", "null"] {
            var corrupt = document, altered = server
            if change == "duplicate" { corrupt["servers"] = [server, server] }
            else {
                altered["invocationName"] = change == "invocation" ? "../../outside-lease" : "server\0suffix"
                corrupt["servers"] = [altered]
            }
            let data = try JSONSerialization.data(withJSONObject: corrupt)
            try data.write(to: storage)
            let loaded = MCPAppRegistry(storage: storage, secrets: MCPTestSecrets())
            XCTAssertTrue(loaded.servers.isEmpty, change)
            XCTAssertNotNil(loaded.storageError, change)
            XCTAssertEqual(try Data(contentsOf: storage), data)
        }
    }

    func testP10DGrantRevocationMatchesTheWholeProjectServerKey() {
        let registry = MCPAppRegistry(secrets: MCPTestSecrets()), chat = UUID()
        let first = MCPAppRegistry.projectKey(URL(fileURLWithPath: "/fixture/project"), name: "tool")
        let second = MCPAppRegistry.projectKey(URL(fileURLWithPath: "/fixture/project:tool|nested"), name: "other")
        let firstAuthority = first + "|binary|arguments", secondAuthority = second + "|binary|arguments"
        registry.grant(secondAuthority, chat: chat)
        XCTAssertFalse(registry.hasGrant(server: first, chat: chat), "A path prefix is a different server")
        registry.grant(firstAuthority, chat: chat)
        registry.revoke(server: first, chat: chat)
        XCTAssertFalse(registry.permits(firstAuthority, chat: chat))
        XCTAssertTrue(registry.permits(secondAuthority, chat: chat))
        XCTAssertTrue(registry.hasGrant(server: second, chat: chat))
    }

    func testP10DRevocationCancelsActiveAndQueuedCallsOnlyForThatChatServer() async throws {
        let f = try await mergedRegistryFixture()
        let loaded = try await MCPToolProvider.load(policy: f.session.policy, servers: f.session.servers,
            requestLaunchApproval: { _, _ in true }, requestToolApproval: { _, _ in false }, onEvent: { _, _, _, _ in },
            status: f.session.status, launchAllowed: { f.session.isCurrent($0.configuration.name) }, statusForLaunch: f.session.statusForLaunch)
        var provider = try XCTUnwrap(loaded)
        let authority = try XCTUnwrap(f.session.authority(server: f.server.routeName)), otherChat = UUID()
        f.registry.grant(authority, chat: f.chat); f.registry.grant(authority, chat: otherChat)
        let approved = expectation(description: "both calls passed tool approval"); approved.expectedFulfillmentCount = 2
        provider.requestServerToolApproval = { _, _, _ in
            let allowed = f.registry.permits(authority, chat: f.chat)
            if allowed { approved.fulfill() }
            return allowed
        }
        provider.withServerAccess = f.session.toolAccess(registry: f.registry, chat: f.chat)
        let owned = provider
        addTeardownBlock { try? await owned.finishRun(); await MainActor.run { f.remove() } }
        let name = try XCTUnwrap(provider.definitions.first?.name)
        let settled = expectation(description: "revoked calls exit before the server gate opens"); settled.expectedFulfillmentCount = 2
        func call(_ value: String) -> Task<Bool, Never> {
            Task {
                defer { settled.fulfill() }
                do {
                    _ = try await owned.execute(.init(name: name, arguments: ["value": .string(value)]), context: .init(taskID: UUID()))
                    return false
                } catch is CancellationError { return true } catch { return false }
            }
        }
        let active = call("gate")
        for _ in 0..<200 {
            if (try? f.events().contains { $0["event"] as? String == "gate_ready" }) == true { break }
            try await Task.sleep(for: .milliseconds(10))
        }
        XCTAssertTrue(try f.events().contains { $0["event"] as? String == "gate_ready" })
        let queued = call("must-not-reach-server")
        await fulfillment(of: [approved], timeout: 2)
        f.registry.revoke(server: f.server.routeName, chat: f.chat)
        await fulfillment(of: [settled], timeout: 1)
        try Data().write(to: f.session.policy.workspaceRoot.appendingPathComponent("release"))
        let activeCancelled = await active.value, queuedCancelled = await queued.value
        XCTAssertTrue(activeCancelled)
        XCTAssertTrue(queuedCancelled)
        for _ in 0..<100 {
            if f.registry.states[f.server.routeName] == .notStarted { break }
            try await Task.sleep(for: .milliseconds(10))
        }
        XCTAssertEqual(f.registry.states[f.server.routeName], .notStarted)
        XCTAssertTrue(f.registry.permits(authority, chat: otherChat))
        XCTAssertEqual(try f.events().filter { $0["method"] as? String == "tools/call" }.count, 1)
        let next = try await owned.execute(.init(name: name, arguments: [:]), context: .init(taskID: UUID()))
        XCTAssertEqual(next.kind, .declined)
    }
}

extension MCPAppRegistryTests {
    func testP10DExecutableLeaseRejectsEscapingInvocationPaths() throws {
        for name in ["../outside-lease", "server\0suffix", ".", "..", ""] {
            XCTAssertThrowsError(try MCPExecutableLease(name: name), name)
        }
    }

    func testP10DRegistryWriteLockProtectsTheFileAndSecretTransaction() async throws {
        let root = try fixture(); defer { try? FileManager.default.removeItem(at: root) }
        let storage = root.appendingPathComponent("servers.json"), command = try executable(root), secrets = MCPTestSecrets()
        let registry = MCPAppRegistry(storage: storage, secrets: secrets), id = UUID()
        let descriptor = Darwin.open(storage.appendingPathExtension("lock").path, O_RDWR | O_CREAT | O_CLOEXEC, 0o600)
        XCTAssertGreaterThanOrEqual(descriptor, 0)
        defer { Darwin.close(descriptor) }
        XCTAssertEqual(flock(descriptor, LOCK_EX | LOCK_NB), 0)
        do {
            try await registry.save(id: id, name: "Locked writer", command: command.path, arguments: [], environment: ["TOKEN": "private-lock-value"], path: root.path)
            XCTFail("Another writer owned the registry transaction")
        } catch {}
        XCTAssertFalse(FileManager.default.fileExists(atPath: storage.path))
        XCTAssertNil(try secrets.read(account: id.uuidString))
        XCTAssertEqual(flock(descriptor, LOCK_UN), 0)
        try await registry.save(id: id, name: "After lock", command: command.path, arguments: [], environment: [:], path: root.path)
        XCTAssertEqual(registry.servers.map(\.name), ["After lock"])
    }

    private actor P10DLaunchGate {
        let entered: XCTestExpectation
        private var launches = 0
        private var waiter: CheckedContinuation<Bool, Never>?
        init(_ entered: XCTestExpectation) { self.entered = entered }
        func approve() async -> Bool {
            launches += 1
            if launches == 1 { return true }
            return await withTaskCancellationHandler {
                await withCheckedContinuation {
                    if Task.isCancelled { $0.resume(returning: false) }
                    else { waiter = $0; entered.fulfill() }
                }
            } onCancel: { Task { await self.release(false) } }
        }
        func release(_ allowed: Bool = true) { let pending = waiter; waiter = nil; pending?.resume(returning: allowed) }
    }

    func testP10DRevokingChatGrantDuringRestartCannotSendTheApprovedCall() async throws {
        let f = try await mergedRegistryFixture()
        let entered = expectation(description: "fresh launch approval pending"), gate = P10DLaunchGate(entered)
        let loaded = try await MCPToolProvider.load(policy: f.session.policy, servers: f.session.servers,
            requestLaunchApproval: { _, _ in await gate.approve() }, requestToolApproval: { _, _ in false }, onEvent: { _, _, _, _ in },
            status: f.session.status, launchAllowed: { f.session.isCurrent($0.configuration.name) }, statusForLaunch: f.session.statusForLaunch)
        var provider = try XCTUnwrap(loaded)
        let authority = try XCTUnwrap(f.session.authority(server: f.server.routeName))
        f.registry.grant(authority, chat: f.chat)
        provider.requestServerToolApproval = { _, _, _ in f.registry.permits(authority, chat: f.chat) }
        provider.withServerAccess = f.session.toolAccess(registry: f.registry, chat: f.chat)
        let owned = provider
        addTeardownBlock { await gate.release(false); try? await owned.finishRun(); await MainActor.run { f.remove() } }
        let client = try XCTUnwrap(owned.routes.values.first?.client)
        do { _ = try await client.callTool(name: "echo", arguments: ["value": .string("exit_now")]); XCTFail("Server must exit") } catch {}
        let settled = expectation(description: "revoked caller exits while launch approval is pending")
        let pending = Task { () -> Bool in
            defer { settled.fulfill() }
            do {
                _ = try await owned.execute(.init(name: try XCTUnwrap(owned.definitions.first?.name), arguments: ["value": .string("must-not-reach-server")]), context: .init(taskID: UUID()))
                return false
            } catch is CancellationError { return true } catch { return false }
        }
        await fulfillment(of: [entered], timeout: 3)
        f.registry.revoke(server: f.server.routeName, chat: f.chat)
        await fulfillment(of: [settled], timeout: 1)
        await gate.release()
        let cancelled = await pending.value
        XCTAssertTrue(cancelled)
        XCTAssertEqual(try f.events().filter { $0["event"] as? String == "start" }.count, 1)
        XCTAssertEqual(try f.events().filter { $0["method"] as? String == "tools/call" }.count, 1)
    }
}


extension MCPAppRegistryTests {
    func testAliasRetargetAndIdenticalByteReplacementLaunchWithoutResaving() async throws {
        let root = try fixture(); defer { try? FileManager.default.removeItem(at: root) }
        let original = root.appendingPathComponent("server.py"), alias = root.appendingPathComponent("launcher")
        let replacement = root.appendingPathComponent("replacement.py")
        let bytes = try String(contentsOf: stdioFixture, encoding: .utf8)
        try writeLauncher(bytes, to: original)
        try writeLauncher(bytes, to: replacement)
        try FileManager.default.createSymbolicLink(at: alias, withDestinationURL: original)
        let registry = MCPAppRegistry(secrets: MCPTestSecrets())
        try await registry.save(name: "Alias", command: "launcher", arguments: [], environment: [:], path: ":relative:.:\(root.path)")
        let server = try XCTUnwrap(registry.servers.first)
        let saved = try await registry.validated(server)
        try FileManager.default.removeItem(at: original)
        try FileManager.default.moveItem(at: replacement, to: original)
        do { try await callEcho(registry.validated(server), in: root) }
        catch { XCTFail("An identical program at a new inode was refused: \(error)") }

        try writeLauncher(bytes + "\n# new target\n", to: replacement)
        try FileManager.default.removeItem(at: alias)
        try FileManager.default.createSymbolicLink(at: alias, withDestinationURL: replacement)
        do {
            let current = try await registry.validated(server)
            XCTAssertEqual(current.executableURL, replacement)
            XCTAssertNotEqual(current.executableSHA256, saved.executableSHA256)
            try await callEcho(current, in: root)
        } catch { XCTFail("The updated alias target was refused: \(error)") }
    }

    func testP10DTwoChatsKeepSeparateProcessesSecretsAndStatus() async throws {
        let root = try fixture(), command = root.appendingPathComponent("server.py")
        let source = URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent("Fixtures/MCP/server.py")
        try FileManager.default.copyItem(at: source, to: command)
        try FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: command.path)
        let storage = root.appendingPathComponent("servers.json"), registry = MCPAppRegistry(storage: storage, secrets: MCPTestSecrets())
        try await registry.save(name: "First", command: command.path, arguments: [], environment: ["TOKEN_A": "private-alpha-token"], path: "/usr/bin:/bin")
        try await registry.save(name: "Second", command: command.path, arguments: [], environment: ["TOKEN_B": "private-beta-token"], path: "/usr/bin:/bin")
        let first = registry.servers[0], second = registry.servers[1], chatOne = UUID(), chatTwo = UUID()
        try registry.select(true, key: first.routeName, chat: chatOne)
        try registry.select(true, key: first.routeName, chat: chatTwo)
        try registry.select(true, key: second.routeName, chat: chatTwo)
        let settings = MCPProjectSettings(registry: registry)
        let one = try await MCPChatSession.prepare(settings: settings, project: nil, chat: chatOne, lane: UUID())
        let two = try await MCPChatSession.prepare(settings: settings, project: nil, chat: chatTwo, lane: UUID())
        let receipts = MCPMergeReceipts()
        func load(_ session: MCPChatSession) async throws -> MCPToolProvider {
            let loaded = try await MCPToolProvider.load(policy: session.policy, servers: session.servers,
                requestLaunchApproval: { _, _ in true }, requestToolApproval: { _, _ in true },
                onEvent: { _, _, text, _ in await receipts.receiveEvent(text) }, status: session.status,
                launchAllowed: { session.isCurrent($0.configuration.name) }, statusForLaunch: session.statusForLaunch)
            return try XCTUnwrap(loaded)
        }
        let firstProvider = try await load(one), secondProvider = try await load(two)
        let cleanupDirectories = [root, one.policy.workspaceRoot, two.policy.workspaceRoot]
        addTeardownBlock {
            try? await firstProvider.finishRun(); try? await secondProvider.finishRun()
            for url in cleanupDirectories { try? FileManager.default.removeItem(at: url) }
        }
        func events(_ session: MCPChatSession) throws -> [[String: Any]] {
            try String(contentsOf: session.policy.workspaceRoot.appendingPathComponent("mcp-events.jsonl"), encoding: .utf8)
                .split(separator: "\n").map { try JSONSerialization.jsonObject(with: Data($0.utf8)) as! [String: Any] }
        }
        let oneStarts = try events(one).filter { $0["event"] as? String == "start" }
        let twoStarts = try events(two).filter { $0["event"] as? String == "start" }
        XCTAssertEqual(oneStarts.count, 1); XCTAssertEqual(twoStarts.count, 2)
        let processes = try (oneStarts + twoStarts).map { try XCTUnwrap($0["pid"] as? Int32) }
        XCTAssertEqual(Set(processes).count, 3, "The same selected server has a separate process in each chat")
        let oneEnvironment = try XCTUnwrap(oneStarts.first?["environment"] as? [String: String])
        XCTAssertEqual(oneEnvironment["TOKEN_A"], "private-alpha-token"); XCTAssertNil(oneEnvironment["TOKEN_B"])
        let twoEnvironments = try twoStarts.map { try XCTUnwrap($0["environment"] as? [String: String]) }
        XCTAssertEqual(twoEnvironments.filter { $0["TOKEN_A"] != nil && $0["TOKEN_B"] == nil }.count, 1)
        XCTAssertEqual(twoEnvironments.filter { $0["TOKEN_B"] != nil && $0["TOKEN_A"] == nil }.count, 1)
        let authority = try XCTUnwrap(one.authority(server: first.routeName))
        registry.grant(authority, chat: chatOne)
        XCTAssertFalse(registry.permits(authority, chat: chatTwo))
        let callName = try XCTUnwrap(firstProvider.definitions.first?.name)
        _ = try await firstProvider.execute(.init(name: callName, arguments: ["value": .string("public-result")]), context: .init(taskID: UUID()))
        let bindingJSON = String(decoding: try JSONEncoder().encode(firstProvider.serverBindings + secondProvider.serverBindings), as: UTF8.self)
        let configJSON = try String(contentsOf: storage, encoding: .utf8), eventTexts = await receipts.events
        for secret in ["private-alpha-token", "private-beta-token"] {
            XCTAssertFalse(configJSON.contains(secret)); XCTAssertFalse(bindingJSON.contains(secret))
            XCTAssertTrue(eventTexts.allSatisfy { !$0.contains(secret) })
        }
        try await firstProvider.finishRun()
        XCTAssertEqual(registry.states[first.routeName], .ready(1))
        let survivor = try XCTUnwrap(secondProvider.routes.values.first?.client)
        let survivingResult = try await survivor.callTool(name: "echo", arguments: ["value": .string("survived-other-chat-stop")])
        XCTAssertEqual(survivingResult, "survived-other-chat-stop")
        try await secondProvider.finishRun()
        XCTAssertEqual(registry.states[first.routeName], .notStarted)
        XCTAssertEqual(registry.states[second.routeName], .notStarted)
        for pid in processes { XCTAssertNil(MCPProcessTree.identity(of: pid)) }
    }
}


extension MCPAppRegistryTests {
    func testP10DRemovingServerCancelsAndJoinsSettingsConnectionTest() async throws {
        let root = try fixture(); defer { try? FileManager.default.removeItem(at: root) }
        let command = try executable(root), registry = MCPAppRegistry(secrets: MCPTestSecrets())
        try await registry.save(name: "Pending connection", command: command.path, arguments: [], environment: [:], path: root.path)
        let server = try XCTUnwrap(registry.servers.first)
        let started = expectation(description: "settings discovery blocked"), done = expectation(description: "removed server discovery joined")
        let transport = MCPRuntimeTests.BlockingTransport(started: started)
        let pending = Task {
            defer { done.fulfill() }
            await MCPConnectionTest.run(server: server, registry: registry, factory: { _, _, _ in transport })
        }
        await fulfillment(of: [started], timeout: 2)
        try registry.remove(server)
        await fulfillment(of: [done], timeout: 1)
        await transport.close()
        await pending.value
        let exited = await transport.requestExited
        XCTAssertTrue(exited)
        XCTAssertTrue(registry.servers.isEmpty)
        XCTAssertNil(registry.states[server.routeName])
    }
}


extension MCPAppRegistryTests {
    func testP10DLoginPathStopsOverflowBeforeWaitingForTheShellTimeout() async throws {
        let root = try fixture(); defer { try? FileManager.default.removeItem(at: root) }
        let shell = try executable(root, name: "flooded-login")
        try Data("#!/usr/bin/python3\nimport os,time\nos.write(1, b'x' * (128 * 1024))\ntime.sleep(120)\n".utf8).write(to: shell)
        let stopped = expectation(description: "oversized startup output rejected promptly")
        let probe = Task { () -> Bool in
            defer { stopped.fulfill() }
            do { _ = try await MCPCommandResolver.loginPath(shell: shell); return false }
            catch is CancellationError { return false }
            catch { return true }
        }
        await fulfillment(of: [stopped], timeout: 3)
        probe.cancel()
        let rejected = await probe.value
        XCTAssertTrue(rejected)
    }
}

extension MCPAppRegistryTests {
    private actor P10DCancelledOldTransport: MCPTransport {
        let afterHealthCheck: @Sendable () async -> Void
        init(_ afterHealthCheck: @escaping @Sendable () async -> Void) { self.afterHealthCheck = afterHealthCheck }
        func request(method: String, params: JSONValue?) async throws -> JSONValue { throw CancellationError() }
        func notify(method: String, params: JSONValue?) async throws {}
        func close() async {}
        func isAvailable() async -> Bool { await afterHealthCheck(); return false }
    }

    func testP10DCancelledOldCallCannotStopANewerLaunchStatus() async throws {
        let f = try await mergedRegistryFixture()
        defer { f.remove() }
        let current = f.session.statusForLaunch(f.server.routeName)
        await current(f.server.routeName, .ready(1))
        let old = P10DCancelledOldTransport {
            // The old health check captured an unavailable transport before a
            // replacement published its own fenced launch status.
            let replacement = await f.session.statusForLaunch(f.server.routeName)
            await replacement(f.server.routeName, .ready(2))
        }
        let route = try MCPToolProvider.makeRoute(serverName: f.server.routeName,
            descriptor: .init(name: "echo", description: "Fixture", inputSchema: .object(["type": .string("object"), "properties": .object([:])])),
            client: MCPClient(transport: old))
        let provider = MCPToolProvider(routes: [route.exposedName: route], requestApproval: { _, _ in true }, onEvent: { _, _, _, _ in }, status: f.session.status)
        do { _ = try await provider.execute(.init(name: route.exposedName, arguments: [:]), context: .init(taskID: UUID())); XCTFail("Cancelled call succeeded") }
        catch is CancellationError {} catch { XCTFail("Unexpected error: \(error)") }
        if case .ready = f.registry.states[f.server.routeName] {} else { XCTFail("An old call overwrote the live launch status") }
    }
}


extension MCPAppRegistryTests {
    func testP10DReflectedKeychainValuesStayOutOfModelResultsAndEvents() async throws {
        let f = try await mergedRegistryFixture(), receipts = MCPMergeReceipts()
        let secret = "private/quoted\"token-123"
        try await f.registry.save(id: f.server.id, name: f.server.name, command: f.command.path, arguments: [], environment: ["TOKEN": secret], path: "/usr/bin:/bin")
        let session = try await MCPChatSession.prepare(settings: MCPProjectSettings(registry: f.registry), project: nil, chat: f.chat, lane: UUID())
        let loaded = try await MCPToolProvider.load(policy: session.policy, servers: session.servers,
            requestLaunchApproval: { _, _ in true }, requestToolApproval: { _, _ in true },
            onEvent: { _, _, text, _ in await receipts.receiveEvent(text) })
        let provider = try XCTUnwrap(loaded)
        addTeardownBlock { try? await provider.finishRun(); await MainActor.run { f.remove() } }
        let runtime = try AgentRuntime.ToolRuntime(providers: [provider]), name = try XCTUnwrap(provider.definitions.first?.name)
        let context = AgentRuntime.ToolExecutionContext(taskID: UUID(), permissionProfile: [.networkAccess])
        for fault in ["secret_text", "secret_tool_error", "secret_rpc_error"] {
            let result = await runtime.execute(.init(name: name, arguments: ["value": .string(fault)]), context: context)
            XCTAssertEqual(result.succeeded, fault == "secret_text")
            XCTAssertFalse(result.content.contains("private"), "\(fault) exposed a Keychain value")
        }
        let events = await receipts.events
        XCTAssertTrue(events.allSatisfy { !$0.contains("private") })
    }
}

extension MCPAppRegistryTests {
    func testP10DPrivateTextMaskingIsBoundedAndPrecedesTruncation() throws {
        let secret = "abcdef-secret"
        let boundary = MCPPrivateText.protect(String(repeating: "x", count: 62) + secret, values: [secret], maximumBytes: 64)
        XCTAssertTrue(boundary.truncated)
        XCTAssertLessThanOrEqual(boundary.text.utf8.count, 64)
        XCTAssertFalse(boundary.text.contains("ab"), "Truncating first would expose a credential prefix")
        let overlapping = MCPPrivateText.protect(String(repeating: "a", count: 100_000), values: ["a", "aa", "redacted"], maximumBytes: 64)
        XCTAssertTrue(overlapping.truncated)
        XCTAssertLessThanOrEqual(overlapping.text.utf8.count, 64)
        let quoted = "private/quoted\"value"
        let json = String(decoding: try JSONSerialization.data(withJSONObject: ["value": quoted]), as: UTF8.self)
        let masked = MCPPrivateText.protect(quoted + "\n" + json, values: [quoted], maximumBytes: 1_024)
        XCTAssertFalse(masked.text.contains("private"))
        XCTAssertFalse(masked.truncated)
        let plain = MCPPrivateText.protect("public fixture", values: [quoted], maximumBytes: 1_024)
        XCTAssertEqual(plain.text, "public fixture")
        let composed = "private-é-token", decomposed = "private-e\u{301}-token"
        let unicode = MCPPrivateText.protect(composed + " / " + decomposed, values: [composed, decomposed], maximumBytes: 1_024)
        XCTAssertFalse(unicode.text.contains("private"), "Canonical equivalence must not discard a distinct credential byte sequence")
    }
}


extension MCPAppRegistryTests {
    func testP15ASettingsHaveNoProjectList() {
        let registry = MCPAppRegistry(secrets: MCPTestSecrets())
        let settingsProperties = Set(Mirror(reflecting: SettingsView(initialSection: .mcp)).children.compactMap(\.label))
        let mcpProperties = Set(Mirror(reflecting: MCPSettingsView(registry: registry)).children.compactMap(\.label))
        XCTAssertFalse(settingsProperties.contains("mcpProjects"))
        XCTAssertFalse(mcpProperties.contains("projects"))
        XCTAssertFalse(mcpProperties.contains("projectSettings"))
    }

    func testP15AComposerSnapshotBelongsOnlyToTheSelectedProject() throws {
        let root = try fixture(); defer { try? FileManager.default.removeItem(at: root) }
        let left = root.appendingPathComponent("Left project"), right = root.appendingPathComponent("Right project")
        let snapshot = MCPServerPolicy.ConfigurationSnapshot(exists: true,
            servers: [.init(name: "Left tools", executable: "tools/server")], revision: "left")
        let loaded = MCPComposerProjectSnapshot(project: left, snapshot: snapshot)
        XCTAssertEqual(loaded.configuration(for: left)?.servers.map(\.name), ["Left tools"])
        XCTAssertNil(loaded.configuration(for: nil), "Removing the folder immediately hides its project servers")
        XCTAssertNil(loaded.configuration(for: right), "A folder switch must hide the old rows before the new read finishes")
        let replacement = MCPComposerProjectSnapshot(project: right, snapshot: .init(exists: true,
            servers: [.init(name: "Right tools", executable: "tools/server")], revision: "right"))
        XCTAssertEqual(replacement.configuration(for: right)?.servers.map(\.name), ["Right tools"])
        XCTAssertNil(replacement.configuration(for: left))
    }

    func testP15AChatPreparationNeverIncludesAnotherProjectsServers() async throws {
        let root = try fixture(); defer { try? FileManager.default.removeItem(at: root) }
        let registry = MCPAppRegistry(secrets: MCPTestSecrets()), settings = MCPProjectSettings(registry: registry)
        let chat = UUID()
        var policies: [WorkspacePathPolicy] = [], configurations: [Data] = []
        for name in ["Left", "Right"] {
            let project = root.appendingPathComponent(name)
            try FileManager.default.createDirectory(at: project, withIntermediateDirectories: true)
            _ = try executable(project)
            let policy = WorkspacePathPolicy(rootURL: project)
            let bytes = try JSONEncoder().encode(MCPProjectConfiguration(servers: [.init(name: name.lowercased() + "_tools", executable: "server")]))
            try policy.createFileExclusively(at: MCPServerPolicy.configurationPath, data: bytes)
            policies.append(policy); configurations.append(bytes)
            // Even remembered selections for both projects cannot make either
            // project available to a chat with a different (or absent) folder.
            try registry.select(true, key: MCPAppRegistry.projectKey(policy.workspaceRoot, name: name.lowercased() + "_tools"), chat: chat)
        }
        for (index, policy) in policies.enumerated() {
            let session = try await MCPChatSession.prepare(settings: settings, project: policy, chat: chat, lane: UUID())
            let name = index == 0 ? "left_tools" : "right_tools"
            XCTAssertEqual(session.servers.map { $0.configuration.name }, [name])
            XCTAssertEqual(session.selectionKeys, [name: MCPAppRegistry.projectKey(policy.workspaceRoot, name: name)])
            XCTAssertEqual(session.policy.workspaceRoot, policy.workspaceRoot)
            XCTAssertEqual(try policy.readFile(at: MCPServerPolicy.configurationPath, maximumBytes: 65_536).data, configurations[index])
        }
        let noProject = try await MCPChatSession.prepare(settings: settings, project: nil, chat: chat, lane: UUID())
        defer { try? FileManager.default.removeItem(at: noProject.policy.workspaceRoot) }
        XCTAssertTrue(noProject.servers.isEmpty)
        XCTAssertTrue(noProject.selectionKeys.isEmpty)
        XCTAssertTrue(registry.servers.isEmpty, "Project configurations never become app servers")
    }

    func testP15ANativeSettingsTabContainsOnlyAppServers() async throws {
        NSApp.accessibilitySetValue(true, forAttribute: NSAccessibility.Attribute(rawValue: "AXManualAccessibility"))
        NSApp.accessibilitySetValue(true, forAttribute: NSAccessibility.Attribute(rawValue: "AXEnhancedUserInterface"))
        defer {
            NSApp.accessibilitySetValue(false, forAttribute: NSAccessibility.Attribute(rawValue: "AXManualAccessibility"))
            NSApp.accessibilitySetValue(false, forAttribute: NSAccessibility.Attribute(rawValue: "AXEnhancedUserInterface"))
        }
        let root = try fixture(); defer { try? FileManager.default.removeItem(at: root) }
        let registry = MCPAppRegistry(secrets: MCPTestSecrets()), command = try executable(root)
        try await registry.save(name: "Studio tools", command: command.path, arguments: ["--stdio"], environment: [:], path: root.path)
        try registry.recordTools(["inspect_scene", "render_scene"], server: XCTUnwrap(registry.servers.first))
        let settings = MCPProjectSettings(registry: registry)
        let left = root.appendingPathComponent("Private left project"), right = root.appendingPathComponent("Private right project")
        for (project, name) in [(left, "left_tools"), (right, "right_tools")] {
            try FileManager.default.createDirectory(at: project, withIntermediateDirectories: true)
            let policy = WorkspacePathPolicy(rootURL: project)
            try policy.createFileExclusively(at: MCPServerPolicy.configurationPath,
                data: JSONEncoder().encode(MCPProjectConfiguration(servers: [.init(name: name, executable: "server")])))
            settings.setEnabled(true, server: name, project: project)
        }
        let engine = LLMEngine(packageProbe: { _ in throw MCPRegistryError.command }, modelLoader: { _ in throw MCPRegistryError.command })
        let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor(), memoryStore: PersistentMemoryStore(), mcpProjectSettings: settings)
        let library = ModelLibrary(rootPaths: [], persistRootPaths: false)
        let skills = AppSkillLibrary(rootURL: root.appendingPathComponent("skills"))
        let personas = AppPersonaLibrary(storageRootURL: root.appendingPathComponent("personas"), mutationAllowed: { false })
        let output = root.deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent().appendingPathComponent("p15a")
        try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
        for dark in [false, true] {
            let view = SettingsView(initialSection: .mcp, mcpReadyEntries: [])
                .environment(library).environment(runtime).environment(skills).environment(personas)
                .environment(\.colorScheme, dark ? .dark : .light)
            try await capture(AnyView(view), to: output.appendingPathComponent("settings-mcp-\(dark ? "dark" : "light").png"),
                ready: { self.p15AAccessibilityText($0).localizedCaseInsensitiveContains("Ready to connect") }) { host in
                let text = self.p15AAccessibilityText(host)
                try text.write(to: output.appendingPathComponent("settings-mcp-\(dark ? "dark" : "light").ax.txt"), atomically: true, encoding: .utf8)
                for title in ["Connected servers", "Ready to connect", "Add custom MCP", "Studio tools"] {
                    XCTAssertTrue(text.localizedCaseInsensitiveContains(title), "Missing app-level MCP content: " + title + "\n" + text)
                }
                for privateTitle in ["Project servers", left.lastPathComponent, right.lastPathComponent, "left_tools", "right_tools"] {
                    XCTAssertFalse(text.localizedCaseInsensitiveContains(privateTitle), "Settings exposed a project: " + privateTitle)
                }
            }
        }
        for (project, name, otherName) in [(left, "left_tools", "right_tools"), (right, "right_tools", "left_tools")] {
            try await capture(AnyView(MCPServersSheet(project: project, settings: settings, mutationAllowed: { true })
                .background(LLMiniUI.surfaceBase).environment(\.colorScheme, .light)), to: output.appendingPathComponent("project-\(project == left ? "left" : "right").png"),
                ready: { self.p15AAccessibilityText($0).contains(name) }) { host in
                let text = self.p15AAccessibilityText(host)
                try text.write(to: output.appendingPathComponent("project-\(project == left ? "left" : "right").ax.txt"), atomically: true, encoding: .utf8)
                XCTAssertTrue(text.contains(name), text)
                XCTAssertFalse(text.contains(otherName), text)
                XCTAssertFalse(text.contains("Studio tools"), "The project sheet only reads its own mcp.json")
            }
        }
    }

    private func p15AAccessibilityText(_ host: NSView) -> String {
        var pending: [Any] = [host], seen = Set<ObjectIdentifier>(), text: [String] = []
        while let next = pending.popLast() {
            guard let object = next as? NSObject, seen.insert(ObjectIdentifier(object)).inserted else { continue }
            for name in ["accessibilityLabel", "accessibilityValue", "accessibilityTitle"] {
                let selector = NSSelectorFromString(name)
                if object.responds(to: selector), let value = object.perform(selector)?.takeUnretainedValue() as? String { text.append(value) }
            }
            if object.responds(to: NSSelectorFromString("accessibilityChildren")),
               let children = object.perform(NSSelectorFromString("accessibilityChildren"))?.takeUnretainedValue() as? [Any] { pending += children }
            if let view = object as? NSView { pending += view.subviews }
        }
        return text.joined(separator: "\n")
    }
}

extension MCPAppRegistryTests {
    private func p20Tool(_ name: String = "read_note", readOnly: Bool? = true, code: Bool = false, description: String = "Synthetic note access") -> MCPToolDescriptor {
        var hints: [String: JSONValue] = [:]
        if let readOnly { hints["readOnlyHint"] = .bool(readOnly); hints["openWorldHint"] = .bool(code) }
        return .init(name: name, description: description,
            inputSchema: .object(["type": .string("object"), "properties": .object([:])]), annotations: .object(hints))
    }

    private func p20Npm(_ root: URL) throws -> URL {
        _ = try executable(root, name: "node")
        let script = try executable(root, name: "npx-cli.js")
        try FileManager.default.createSymbolicLink(at: root.appendingPathComponent("npx"), withDestinationURL: script)
        return script
    }

    func testP20CatalogChoicesPersistAndAreIsolatedByServerAndPin() throws {
        let root = try fixture(); defer { try? FileManager.default.removeItem(at: root) }
        let storage = root.appendingPathComponent("registry.json"), secrets = MCPTestSecrets()
        let registry = MCPAppRegistry(storage: storage, secrets: secrets)
        let tools = [p20Tool(), p20Tool("write_note", readOnly: false)]
        try registry.recordDescriptors(tools, scope: "left", pin: "v1")
        try registry.recordDescriptors(tools, scope: "right", pin: "v1")
        try registry.setToolEnabled(false, name: "write_note", scope: "left", pin: "v1")
        let restored = MCPAppRegistry(storage: storage, secrets: secrets)
        XCTAssertFalse(restored.toolEnabled(tools[1], scope: "left", pin: "v1"))
        XCTAssertTrue(restored.toolEnabled(tools[1], scope: "right", pin: "v1"))
        try restored.recordDescriptors(tools, scope: "left", pin: "v2")
        XCTAssertFalse(restored.toolEnabled(tools[0], scope: "left", pin: "v2"))
        XCTAssertEqual(restored.toolCatalog(scope: "left")?.needsReview, Set(tools.map(\.name)))
        XCTAssertThrowsError(try restored.setToolEnabled(true, name: "write_note", scope: "left", pin: "v1"))
        try restored.recordDescriptors(tools, scope: "left", pin: "v1")
        XCTAssertTrue(restored.toolEnabled(tools[0], scope: "left", pin: "v1"))
        XCTAssertFalse(restored.toolEnabled(tools[1], scope: "left", pin: "v1"))
        let punctuation = ["a,b", "c", "a", "b,c"].map { p20Tool($0) }
        try restored.recordDescriptors(punctuation, scope: "punctuation", pin: "v1")
        for name in ["a,b", "c"] { try restored.setToolEnabled(false, name: name, scope: "punctuation", pin: "v1") }
        let firstSignature = restored.selectionSignature(chat: UUID())
        for name in ["a,b", "c"] { try restored.setToolEnabled(true, name: name, scope: "punctuation", pin: "v1") }
        for name in ["a", "b,c"] { try restored.setToolEnabled(false, name: name, scope: "punctuation", pin: "v1") }
        XCTAssertNotEqual(firstSignature, restored.selectionSignature(chat: UUID()), "Tool identities cannot collide at punctuation separators")
    }

    func testLegacyAppCatalogKeepsChoicesAndReviewsOnlyChangedAndNewTools() async throws {
        let root = try fixture(); defer { try? FileManager.default.removeItem(at: root) }
        let command = root.appendingPathComponent("server.py"), storage = root.appendingPathComponent("registry.json")
        let secrets = MCPTestSecrets(), registry = MCPAppRegistry(storage: storage, secrets: secrets)
        let fixture = try String(contentsOf: stdioFixture, encoding: .utf8)
        let names = "if MODE == 'tool_choices' else ['echo']"
        let oldSource = fixture.replacingOccurrences(of: names, with: "if MODE == 'tool_choices' else ['read', 'write', 'review', 'change']")
        try writeLauncher(oldSource, to: command)
        try await registry.save(name: "Local server", command: command.path, arguments: [], environment: [:], path: "/usr/bin:/bin")
        let server = try XCTUnwrap(registry.servers.first), scope = server.routeName
        let validated = try await registry.validated(server)
        let original = try await discoverTools(validated, in: root)
        let oldBinding = try XCTUnwrap(MCPServerPolicy.capabilityBindings(for: [validated]).first)
        let oldPin = SHA256.hash(data: try JSONEncoder().encode([
            oldBinding.executable, oldBinding.executableSHA256, oldBinding.argumentsSHA256
        ])).map { String(format: "%02x", $0) }.joined()
        try registry.recordDescriptors(original.filter { $0.name != "review" }, scope: scope, pin: oldPin)
        try registry.recordDescriptors(original, scope: scope, pin: oldPin)
        try registry.setToolEnabled(false, name: "write", scope: scope, pin: oldPin)

        let revised = oldSource.replacingOccurrences(of: "'review', 'change']", with: "'review', 'change', 'added']")
            .replacingOccurrences(of: "\n        send(response(identifier, {'tools': tools}))\n", with: "\n" + """
                    for tool in tools:
                        if tool['name'] == 'change':
                            tool['inputSchema'] = {'type': 'object', 'properties': {'updated': {'type': 'string'}}}
                    send(response(identifier, {'tools': tools}))
            """ + "\n")
        let restored = MCPAppRegistry(storage: storage, secrets: secrets)
        // Migrate the catalog before changing the executable, so this check
        // isolates a pin migration from accepting new executable bytes.
        let migrated = try await restored.validated(try XCTUnwrap(restored.servers.first))
        let rediscovered = try await discoverTools(migrated, in: root)
        try migrated.observeTools?(rediscovered)
        let catalog = try XCTUnwrap(restored.toolCatalog(scope: scope))
        XCTAssertNotEqual(catalog.pin, oldPin)
        XCTAssertEqual(catalog.disabled, ["write", "review"])
        XCTAssertEqual(catalog.needsReview, ["review"])
        let chat = UUID()
        restored.grant(scope + "|authority", chat: chat)

        try writeLauncher(revised, to: command)
        do {
            let updated = try await restored.validated(try XCTUnwrap(restored.servers.first))
            let discovered = try await discoverTools(updated, in: root)
            try updated.observeTools?(discovered)
            let current = try XCTUnwrap(restored.toolCatalog(scope: scope))
            XCTAssertEqual(current.pin, catalog.pin)
            XCTAssertEqual(current.disabled, ["write", "review", "change", "added"])
            XCTAssertEqual(current.needsReview, ["review", "change", "added"])
            XCTAssertFalse(restored.hasGrant(server: scope, chat: chat))
            let stale = try XCTUnwrap(original.first { $0.name == "change" })
            let changed = try XCTUnwrap(discovered.first { $0.name == "change" })
            try restored.setToolEnabled(true, name: "change", scope: scope, pin: current.pin)
            XCTAssertTrue(updated.permitsTool?(changed) == true)
            XCTAssertFalse(updated.permitsTool?(stale) == true)
        } catch { XCTFail("Could not discover tools after updating a program: \(error)") }
    }

    private func discoverTools(_ server: MCPServerPolicy.ValidatedServer, in root: URL) async throws -> [MCPToolDescriptor] {
        let transport = try await MCPStdioTransport(server: server, policy: WorkspacePathPolicy(rootURL: root))
        addTeardownBlock { try? await transport.closeAndWaitForTermination() }
        let client = MCPClient(transport: transport)
        try await client.initialize()
        let tools = try await client.listTools()
        try await transport.closeAndWaitForTermination()
        return tools
    }

    func testP20CatalogRedactsDescriptionsAndShowsConservativeAccessCounts() throws {
        let root = try fixture(); defer { try? FileManager.default.removeItem(at: root) }
        let storage = root.appendingPathComponent("registry.json"), registry = MCPAppRegistry(storage: storage, secrets: MCPTestSecrets())
        let tools = [p20Tool(description: "token=fixture-private-value"), p20Tool("execute_code", readOnly: false, code: true), p20Tool("mystery", readOnly: nil)]
        try registry.recordDescriptors(tools, scope: "local", pin: "v1", privateValues: ["fixture-private-value"])
        let catalog = try XCTUnwrap(registry.toolCatalog(scope: "local"))
        XCTAssertEqual(catalog.readCount, 1); XCTAssertEqual(catalog.writeCount, 1)
        XCTAssertEqual(catalog.tools.first { $0.name == "execute_code" }?.access, [.write, .runsCode, .network])
        XCTAssertEqual(catalog.tools.first { $0.name == "mystery" }?.access, [.unknown])
        XCTAssertFalse(try String(contentsOf: storage, encoding: .utf8).contains("fixture-private-value"))
        XCTAssertTrue(registry.toolEnabled(tools[0], scope: "local", pin: "v1"), "Redaction must not change the descriptor identity")
    }

    func testP20LegacyRegistryKeepsSelectionsAndNamesWithoutInventingAPin() async throws {
        let root = try fixture(); defer { try? FileManager.default.removeItem(at: root) }
        let storage = root.appendingPathComponent("registry.json"), secrets = MCPTestSecrets(), command = try executable(root)
        let registry = MCPAppRegistry(storage: storage, secrets: secrets), chat = UUID()
        try await registry.save(name: "Legacy", command: command.path, arguments: [], environment: [:], path: root.path)
        let server = try XCTUnwrap(registry.servers.first)
        try registry.recordTools(["old_tool"], server: server)
        try registry.select(true, key: server.routeName, chat: chat)
        var object = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: storage)) as? [String: Any])
        object["toolPins"] = nil; object["toolCatalogs"] = nil
        try JSONSerialization.data(withJSONObject: object).write(to: storage)
        let restored = MCPAppRegistry(storage: storage, secrets: secrets)
        XCTAssertNil(restored.storageError); XCTAssertEqual(restored.servers.first?.tools, ["old_tool"])
        XCTAssertTrue(restored.selected(server.routeName, chat: chat)); XCTAssertNil(restored.toolCatalog(scope: server.routeName))
    }

    func testAppCatalogPinTracksEnvironmentAndKeepsChoicesAcrossProgramUpdates() async throws {
        let root = try fixture(); defer { try? FileManager.default.removeItem(at: root) }
        let command = root.appendingPathComponent("server.py"), registry = MCPAppRegistry(secrets: MCPTestSecrets())
        let source = try String(contentsOf: stdioFixture, encoding: .utf8)
        try writeLauncher(source, to: command)
        try await registry.save(name: "Local server", command: command.path, arguments: [], environment: ["TOKEN": "first"], path: root.path)
        let server = try XCTUnwrap(registry.servers.first), validated = try await registry.validated(server)
        let descriptors = try await discoverTools(validated, in: root)
        let tool = try XCTUnwrap(descriptors.first)
        try validated.observeTools?(descriptors)
        let original = try XCTUnwrap(registry.toolCatalog(scope: server.routeName))
        try registry.setToolEnabled(false, name: tool.name, scope: original.scope, pin: original.pin)
        try writeLauncher(source + "\n# upgrade\n", to: command)
        do {
            let updated = try await registry.validated(server)
            let rediscovered = try await discoverTools(updated, in: root)
            try updated.observeTools?(rediscovered)
            XCTAssertEqual(registry.toolCatalog(scope: original.scope)?.pin, original.pin)
            XCTAssertFalse(updated.permitsTool?(tool) ?? true)
        } catch { XCTFail("Could not rediscover after an update: \(error)") }
        try await registry.save(id: server.id, name: "Renamed", command: command.path, arguments: [], environment: ["TOKEN": "first"], path: root.path)
        XCTAssertEqual(registry.toolCatalog(scope: original.scope)?.pin, original.pin)
        try await registry.save(id: server.id, name: "Edited environment", command: command.path, arguments: [], environment: ["TOKEN": "second"], path: root.path)
        XCTAssertNil(registry.toolCatalog(scope: original.scope))
        let edited = try await registry.validated(try XCTUnwrap(registry.servers.first))
        let rediscovered = try await discoverTools(edited, in: root)
        try edited.observeTools?(rediscovered)
        let catalog = try XCTUnwrap(registry.toolCatalog(scope: original.scope))
        XCTAssertNotEqual(catalog.pin, original.pin)
        XCTAssertEqual(catalog.disabled, [tool.name])
        XCTAssertTrue(catalog.needsReview.isEmpty)
        XCTAssertFalse(validated.permitsTool?(tool) ?? true)
    }

    func testP20DisableFencesStaleProviderAndApprovalRaceBeforeWireDispatch() async throws {
        let registry = MCPAppRegistry(secrets: MCPTestSecrets()), descriptor = p20Tool()
        try registry.recordDescriptors([descriptor], scope: "local", pin: "v1")
        let transport = MCPRuntimeTests.FakeTransport()
        var route = try MCPToolProvider.makeRoute(serverName: "local", descriptor: descriptor, client: MCPClient(transport: transport))
        route.isEnabled = { registry.toolEnabled(descriptor, scope: "local", pin: "v1") }
        var approvals = 0
        let provider = MCPToolProvider(routes: [route.exposedName: route], requestApproval: { _, _ in
            approvals += 1
            try? registry.setToolEnabled(false, name: descriptor.name, scope: "local", pin: "v1")
            return true
        }, onEvent: { _, _, _, _ in })
        let runtime = try AgentRuntime.ToolRuntime(providers: [provider])
        let call = AgentRuntime.ToolCall(name: route.exposedName, arguments: [:])
        let context = AgentRuntime.ToolExecutionContext(taskID: UUID(), permissionProfile: [.networkAccess])
        let raced = await runtime.execute(call, context: context)
        XCTAssertFalse(raced.succeeded); XCTAssertEqual(approvals, 1)
        let disabled = await runtime.execute(call, context: context)
        XCTAssertFalse(disabled.succeeded); XCTAssertEqual(approvals, 1)
        let calls = await transport.calls
        XCTAssertFalse(calls.contains("tools/call"))
    }

    func testP20DisablingAToolCancelsActiveServerAccess() async throws {
        let registry = MCPAppRegistry(secrets: MCPTestSecrets()), tool = p20Tool()
        try registry.recordDescriptors([tool], scope: "local", pin: "v1")
        let started = expectation(description: "call entered server access")
        let worker = Task {
            try await registry.withAccess(server: "local", chat: UUID()) {
                started.fulfill()
                try await Task.sleep(for: .seconds(30))
            }
        }
        await fulfillment(of: [started], timeout: 2)
        try registry.setToolEnabled(false, name: tool.name, scope: "local", pin: "v1")
        do { try await worker.value; XCTFail("Disabled access completed") } catch is CancellationError {} catch { XCTFail("Unexpected error: \(error)") }
    }

    func testP20AppDiscoveryFiltersDisabledToolsBeforeModelExposureAndReenablesNextRun() async throws {
        let f = try await mergedRegistryFixture()
        defer { f.remove() }
        func load() async throws -> MCPToolProvider? {
            try await MCPToolProvider.load(policy: f.session.policy, servers: f.session.servers, requestLaunchApproval: { _, _ in true }, requestToolApproval: { _, _ in true }, onEvent: { _, _, _, _ in })
        }
        let firstLoaded = try await load()
        let first = try XCTUnwrap(firstLoaded)
        addTeardownBlock { try? await first.finishRun() }
        let catalog = try XCTUnwrap(f.registry.toolCatalog(scope: f.server.routeName))
        try f.registry.setToolEnabled(false, name: "echo", scope: catalog.scope, pin: catalog.pin)
        let disabled = try await load()
        XCTAssertNil(disabled)
        try f.registry.setToolEnabled(true, name: "echo", scope: catalog.scope, pin: catalog.pin)
        let enabledLoaded = try await load()
        let enabled = try XCTUnwrap(enabledLoaded)
        XCTAssertEqual(enabled.toolSpecs.count, 1); XCTAssertEqual(enabled.definitions.count, 1)
        try await enabled.finishRun(); try await first.finishRun()
        XCTAssertFalse(try f.events().contains { $0["method"] as? String == "tools/call" })
    }

    func testP20ProjectDiscoveryUsesItsOwnPinnedToolChoices() async throws {
        let root = try fixture(); defer { try? FileManager.default.removeItem(at: root) }
        let source = URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent("Fixtures/MCP/server.py")
        let executable = root.appendingPathComponent("server.py")
        try FileManager.default.copyItem(at: source, to: executable)
        try FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: executable.path)
        try FileManager.default.createDirectory(at: root.appendingPathComponent(".llmini"), withIntermediateDirectories: true)
        try JSONEncoder().encode(MCPProjectConfiguration(servers: [.init(name: "local", executable: "server.py"), .init(name: "unselected", executable: "server.py", enabled: false)])).write(to: root.appendingPathComponent(".llmini/mcp.json"))
        let registry = MCPAppRegistry(secrets: MCPTestSecrets()), settings = MCPProjectSettings(registry: registry)
        let session = try await MCPChatSession.prepare(settings: settings, project: WorkspacePathPolicy(rootURL: root), chat: UUID(), lane: UUID())
        let provider = try await MCPToolProvider.load(policy: session.policy, servers: session.servers, requestLaunchApproval: { _, _ in true }, requestToolApproval: { _, _ in true }, onEvent: { _, _, _, _ in })
        let active = try XCTUnwrap(provider)
        let scope = MCPAppRegistry.projectKey(root, name: "local"), catalog = try XCTUnwrap(registry.toolCatalog(scope: scope))
        XCTAssertEqual(session.toolScopes, [scope], "An unselected project server must not cancel this run")
        let route = try XCTUnwrap(active.routes.values.first)
        let descriptor = MCPToolDescriptor(name: "echo", description: route.definition.description, inputSchema: route.inputSchema)
        XCTAssertTrue(session.servers[0].permitsTool?(descriptor) ?? false)
        try registry.setToolEnabled(false, name: "echo", scope: scope, pin: catalog.pin)
        XCTAssertFalse(session.servers[0].permitsTool?(descriptor) ?? true)
        let disabled = try await MCPToolProvider.load(policy: session.policy, servers: session.servers, requestLaunchApproval: { _, _ in true }, requestToolApproval: { _, _ in true }, onEvent: { _, _, _, _ in })
        XCTAssertNil(disabled)
        try await active.finishRun()
    }

    func testP20ReadyEntriesArePinnedAndRequireExplicitStorageWithoutWritingIt() async throws {
        let root = try fixture(); defer { try? FileManager.default.removeItem(at: root) }
        _ = try p20Npm(root)
        let entries = try await MCPReadyEntry.available(path: root.path, resolveApplications: [])
        XCTAssertEqual(entries.map(\.id), ["filesystem", "memory"])
        try FileManager.default.removeItem(at: root.appendingPathComponent("node"))
        let missingInterpreter = try await MCPReadyEntry.available(path: root.path, resolveApplications: [])
        XCTAssertTrue(missingInterpreter.isEmpty)
        _ = try executable(root, name: "node")
        XCTAssertFalse(entries.contains { $0.id == "time" })
        let files = MCPEditRequest(entry: entries[0]), memory = MCPEditRequest(entry: entries[1])
        XCTAssertEqual(files.command, "node")
        XCTAssertEqual(files.arguments.first, root.appendingPathComponent("npx-cli.js").path)
        XCTAssertEqual(Array(files.arguments.dropFirst()), ["-y", "@modelcontextprotocol/server-filesystem@2.1.0"])
        XCTAssertEqual(Array(memory.arguments.dropFirst()), ["-y", "@modelcontextprotocol/server-memory@2.0.1"])
        XCTAssertThrowsError(try files.readySetup?.validate(arguments: files.arguments, environment: [:]))
        XCTAssertThrowsError(try memory.readySetup?.validate(arguments: memory.arguments, environment: [:]))
        try files.readySetup?.validate(arguments: files.arguments + [root.path], environment: [:])
        let path = root.appendingPathComponent("durable-memory.jsonl").path
        let registry = MCPAppRegistry(secrets: MCPTestSecrets())
        do {
            try await registry.save(name: files.name, command: files.command, arguments: files.arguments, environment: [:], path: root.path, readySetup: files.readySetup)
            XCTFail("Files saved without a selected folder")
        } catch MCPRegistryError.readySetup {}
        try await registry.save(name: memory.name, command: memory.command, arguments: memory.arguments, environment: ["MEMORY_FILE_PATH": path], path: root.path,
            publicEnvironmentKeys: ["MEMORY_FILE_PATH"], readySetup: memory.readySetup)
        let saved = try XCTUnwrap(registry.servers.first)
        XCTAssertEqual(saved.readySetup, .memoryFile)
        XCTAssertEqual(try registry.environment(for: saved.id)["MEMORY_FILE_PATH"], path)
        XCTAssertFalse(FileManager.default.fileExists(atPath: path))
        do {
            try await registry.save(id: saved.id, name: saved.name, command: saved.command, arguments: saved.arguments, environment: [:], path: root.path)
            XCTFail("Editing lost the required Memory path")
        } catch MCPRegistryError.readySetup {}
        XCTAssertThrowsError(try MCPReadySetup.memoryFile.validate(arguments: memory.arguments, environment: ["MEMORY_FILE_PATH": root.path]))
        XCTAssertThrowsError(try MCPReadySetup.folders.validate(arguments: files.arguments + ["relative"], environment: [:]))
    }

    func testP20NativeToolListSnapshotsUseOnlySyntheticData() async throws {
        let root = try fixture(); defer { try? FileManager.default.removeItem(at: root) }
        let registry = MCPAppRegistry(secrets: MCPTestSecrets())
        let tools = [p20Tool(description: "Read notes in the selected folder."), p20Tool("write_note", readOnly: false, description: "Create or replace a note."), p20Tool("execute_code", readOnly: false, code: true, description: "Execute supplied code; may reach the network."), p20Tool("unknown_tool", readOnly: nil, description: "The server has not supplied access hints.")]
        try registry.recordDescriptors(Array(tools.prefix(3)), scope: "snapshot", pin: "v1")
        try registry.recordDescriptors(tools, scope: "snapshot", pin: "v1")
        try registry.setToolEnabled(false, name: "write_note", scope: "snapshot", pin: "v1")
        try registry.setToolEnabled(false, name: "execute_code", scope: "snapshot", pin: "v1")
        let catalog = try XCTUnwrap(registry.toolCatalog(scope: "snapshot"))
        let output = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().appendingPathComponent(".local/verification/p20a")
        try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
        for dark in [false, true] {
            let scheme: ColorScheme = dark ? .dark : .light
            try await capture(AnyView(VStack(alignment: .leading, spacing: 16) {
                Text("Synthetic MCP tools").font(LLMiniType.title)
                MCPToolList(catalog: catalog, initiallyExpanded: true, setEnabled: { _, _ in })
            }.padding(24).frame(width: 600).background(LLMiniUI.surfaceBase).environment(\.colorScheme, scheme)),
                to: output.appendingPathComponent(dark ? "tools-dark.png" : "tools-light.png"))
        }
    }
}


extension MCPAppRegistryTests {
    func testP20ToolChangesCancelOnlyObservingRunsAndIgnoreReorderedDiscovery() throws {
        let registry = MCPAppRegistry(secrets: MCPTestSecrets()), tools = [p20Tool(), p20Tool("write_note", readOnly: false)]
        try registry.recordDescriptors(tools, scope: "local", pin: "v1")
        var localChanges = 0, otherChanges = 0
        let local = registry.observeToolChanges(scopes: ["local"]) { localChanges += 1 }
        let other = registry.observeToolChanges(scopes: ["other"]) { otherChanges += 1 }
        try registry.recordDescriptors(Array(tools.reversed()), scope: "local", pin: "v1")
        XCTAssertEqual(localChanges, 0)
        try registry.setToolEnabled(false, name: tools[0].name, scope: "local", pin: "v1")
        XCTAssertEqual(localChanges, 1); XCTAssertEqual(otherChanges, 0)
        registry.stopObservingTools(local); registry.stopObservingTools(other)
        let chat = UUID(), authority = "local|binary|arguments", otherAuthority = "other|binary|arguments"
        registry.grant(authority, chat: chat); registry.grant(otherAuthority, chat: chat)
        try registry.setToolEnabled(true, name: tools[0].name, scope: "local", pin: "v1")
        XCTAssertFalse(registry.permits(authority, chat: chat), "Enabling tools cannot inherit a narrower chat grant")
        XCTAssertTrue(registry.permits(otherAuthority, chat: chat))
        XCTAssertEqual(localChanges, 1)
    }
}


extension MCPAppRegistryTests {
    func testP20ToolChangeCancelsFrozenRunBeforeAnotherModelPass() async throws {
        let registry = MCPAppRegistry(secrets: MCPTestSecrets()), supervisor = RunSupervisor(), tool = p20Tool()
        try registry.recordDescriptors([tool], scope: "local", pin: "v1")
        let started = expectation(description: "run has frozen its MCP schema")
        var laterPasses = 0
        let handle = try supervisor.start(operation: { id in
            let observer = registry.observeToolChanges(scopes: ["local"]) { _ = supervisor.requestCancellation(for: id) }
            defer { registry.stopObservingTools(observer) }
            started.fulfill()
            try await Task.sleep(for: .seconds(30))
            laterPasses += 1
        })
        await fulfillment(of: [started], timeout: 2)
        try registry.setToolEnabled(false, name: tool.name, scope: "local", pin: "v1")
        let outcome = try await supervisor.wait(for: handle)
        XCTAssertEqual(outcome, .cancelled); XCTAssertEqual(laterPasses, 0)
    }
}


extension MCPAppRegistryTests {
    func testP20DisabledServerCanDiscoverHintsAndFilterAnUnsupportedDisabledTool() async throws {
        let f = try await mergedRegistryFixture()
        defer { f.remove() }
        try await f.registry.save(id: f.server.id, name: f.server.name, command: f.command.path, arguments: ["tool_choices"], environment: [:], path: "/usr/bin:/bin", enabled: false)
        var server = try XCTUnwrap(f.registry.servers.first)
        await MCPConnectionTest.run(server: server, registry: f.registry)
        let catalog = try XCTUnwrap(f.registry.toolCatalog(scope: server.routeName))
        XCTAssertEqual(catalog.tools.count, 4)
        XCTAssertEqual(catalog.readCount, 1); XCTAssertEqual(catalog.writeCount, 2)
        XCTAssertEqual(catalog.tools.first { $0.name == "execute_code" }?.access, [.write, .runsCode, .network])
        try f.registry.setToolEnabled(false, name: "write_note", scope: catalog.scope, pin: catalog.pin)
        try f.registry.setEnabled(true, server: server)
        server = try XCTUnwrap(f.registry.servers.first)
        let session = try await MCPChatSession.prepare(settings: MCPProjectSettings(registry: f.registry), project: nil, chat: f.chat, lane: UUID())
        let loaded = try await MCPToolProvider.load(policy: session.policy, servers: session.servers, requestLaunchApproval: { _, _ in true }, requestToolApproval: { _, _ in true }, onEvent: { _, _, _, _ in }, status: session.status)
        let provider = try XCTUnwrap(loaded)
        XCTAssertEqual(provider.definitions.count, 3)
        XCTAssertEqual(f.registry.states[server.routeName], .ready(4), "Running status counts the same discovered inventory as reconnects and Settings")
        let metadata = try GGUFToolProtocol.promptMetadata(for: provider.toolSpecs)
        XCTAssertFalse(metadata.schemaJSON.contains("write_note"))
        try await provider.finishRun()
    }
}

extension MCPAppRegistryTests {
    func testP20NativeReadySetupSnapshotsUseAnEmptySyntheticRegistry() async throws {
        let root = try fixture(); defer { try? FileManager.default.removeItem(at: root) }
        _ = try p20Npm(root)
        let entries = try await MCPReadyEntry.available(path: root.path, resolveApplications: [])
        let registry = MCPAppRegistry(secrets: MCPTestSecrets())
        let output = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().appendingPathComponent(".local/verification/p20a")
        try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
        for entry in entries {
            try await capture(AnyView(MCPServerEditor(registry: registry, request: MCPEditRequest(entry: entry)).environment(\.colorScheme, .light)),
                to: output.appendingPathComponent("setup-\(entry.id).png"))
        }
        XCTAssertTrue(registry.servers.isEmpty)
    }
}


extension MCPAppRegistryTests {
    func testP20DescriptionRedactionHonorsSecretAndPublicClassification() async throws {
        let root = try fixture(); defer { try? FileManager.default.removeItem(at: root) }
        let storage = root.appendingPathComponent("registry.json"), command = try executable(root)
        let registry = MCPAppRegistry(storage: storage, secrets: MCPTestSecrets())
        try await registry.save(name: "Public configuration", command: command.path, arguments: [], environment: ["HOST": "fixture-public-host", "FLAG": "1", "TOKEN": "fixture-private-token"], path: root.path, publicEnvironmentKeys: ["HOST", "FLAG"])
        let server = try XCTUnwrap(registry.servers.first), validated = try await registry.validated(server)
        let tool = p20Tool(description: "1 example connects to fixture-public-host with fixture-private-token")
        try validated.observeTools?([tool])
        let persisted = try String(contentsOf: storage, encoding: .utf8)
        XCTAssertFalse(persisted.contains("fixture-private-token"))
        XCTAssertTrue(persisted.contains("1 example connects to fixture-public-host"))
        XCTAssertTrue(validated.permitsTool?(tool) ?? false)
    }
}


extension MCPAppRegistryTests {
    func testPATHLauncherAliasKeepsItsScriptBesideRelativeModules() async throws {
        let root = try fixture(); defer { try? FileManager.default.removeItem(at: root) }
        let bin = root.appendingPathComponent("bin"), package = root.appendingPathComponent("lib/pkg")
        for directory in [bin, package] { try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true) }
        let script = package.appendingPathComponent("cli.py")
        try writeLauncher("#!/usr/bin/python3\nimport implementation\n", to: script)
        try FileManager.default.copyItem(at: stdioFixture, to: package.appendingPathComponent("implementation.py"))
        try FileManager.default.createSymbolicLink(at: bin.appendingPathComponent("tool"), withDestinationURL: script)
        let registry = MCPAppRegistry(secrets: MCPTestSecrets())
        try await registry.save(name: "Package launcher", command: "tool", arguments: [], environment: [:], path: bin.path + ":/usr/bin:/bin")
        let server = try XCTUnwrap(registry.servers.first)
        do { try await callEcho(registry.validated(server), in: root) }
        catch { XCTFail("PATH launcher could not load its sibling module: \(error)") }
    }

}


extension MCPAppRegistryTests {
    func testP26RegistryDisplayNamesRestoreRenameAndRemoveForLegacyAndHashedTools() async throws {
        let root = try fixture(); defer { try? FileManager.default.removeItem(at: root) }
        let command = try executable(root), storage = root.appendingPathComponent("servers.json")
        let secrets = MCPTestSecrets()
        let registry = MCPAppRegistry(storage: storage, secrets: secrets)
        try await registry.save(name: "Blender", command: command.path, arguments: [], environment: [:], path: root.path)
        let server = try XCTUnwrap(registry.servers.first)
        let longName = "execute_blender_code_with_a_very_long_original_name_that_needs_a_hashed_route_for_safety"
        try registry.recordTools(["execute_blender_code", longName], server: server)
        let legacy = MCPToolProvider.exposedName(serverName: server.routeName, originalName: "execute_blender_code")
        let hashed = MCPToolProvider.exposedName(serverName: server.routeName, originalName: longName)
        XCTAssertTrue(hashed.hasPrefix("mcp_h_"))
        MCPToolLabels.shared.remove(server: server.routeName)
        let restored = MCPAppRegistry(storage: storage, secrets: secrets)
        XCTAssertEqual(MCPToolLabels.shared.tool(legacy)?.label, "Blender · Execute Blender Code")
        XCTAssertEqual(MCPToolLabels.shared.tool(hashed)?.label, "Blender · Execute Blender Code With A Very Long Original Name That Needs A Hashed Route For Safety")
        try await restored.save(id: server.id, name: "Studio Blender", command: command.path,
            arguments: [], environment: [:], path: root.path)
        XCTAssertEqual(MCPToolLabels.shared.tool(legacy)?.server, "Studio Blender")
        XCTAssertEqual(MCPToolLabels.shared.tool(hashed)?.server, "Studio Blender")
        try restored.remove(try XCTUnwrap(restored.servers.first))
        XCTAssertEqual(MCPToolLabels.shared.tool(legacy)?.server, String(localized: "MCP server"))
        XCTAssertEqual(MCPToolLabels.shared.tool(hashed)?.label, String(localized: "MCP tool"))
        XCTAssertFalse(try XCTUnwrap(MCPToolLabels.shared.tool(legacy)?.label).contains(server.routeName))
    }

    func testP26AllPresentationLabelsAndTraceProseUseSameMappingWithoutChangingStoredIdentity() throws {
        let route = "app_" + UUID().uuidString.replacingOccurrences(of: "-", with: "").lowercased()
        let name = MCPToolProvider.exposedName(serverName: route, originalName: "execute_blender_code")
        MCPToolLabels.shared.register(server: route, displayName: "Blender", tools: ["execute_blender_code"])
        defer { MCPToolLabels.shared.remove(server: route) }
        let message = StoredMessage(role: "tool", content: "OK")
        message.toolName = name; message.toolSummary = route; message.toolApprovalGranted = true
        let presentation = ToolActivityPresentation.make(toolName: name, summary: route)
        XCTAssertEqual(presentation.action, "Blender")
        XCTAssertEqual(presentation.target, "· Execute Blender Code")
        XCTAssertEqual(MCPToolLabels.shared.tool(name, summary: route)?.server, "Blender")
        XCTAssertEqual(ChatController.activityToolName(name), "Blender · Execute Blender Code")
        XCTAssertEqual(ChatController.activityToolName("functions." + name), "Blender · Execute Blender Code")
        XCTAssertEqual(AgentActivityPresentationPolicy.writingToolPhrase(name, target: nil), "Writing Blender · Execute Blender Code…")
        XCTAssertEqual(MCPToolLabels.shared.tool("mcp", summary: route)?.label, "Blender")
        XCTAssertEqual(MCPToolLabels.shared.displayText("Granted \(route); next functions.\(name)"),
            "Granted Blender; next Blender · Execute Blender Code")
        XCTAssertEqual(MCPToolLabels.shared.displayText("tool \(name) failed; server \(route)"),
            "tool Blender · Execute Blender Code failed; server Blender")
        XCTAssertEqual(message.toolName, name)
        XCTAssertEqual(message.toolSummary, route)
        XCTAssertEqual(message.content, "OK")
        XCTAssertNil(MCPToolLabels.shared.tool("read_file"))
        XCTAssertEqual(ChatController.activityToolName("read_file"), "file read")
    }

    func testP26ProjectAndMissingServerFallbacksNeverExposeInternalNames() throws {
        let labels = MCPToolLabels()
        let route = "app_4d49dffb22e64adda4b530521b9ff3dd"
        for raw in ["mcp__" + route + "__execute_blender_code", "functions.mcp_h_" + String(repeating: "a", count: 64), "mcp__"] {
            let label = try XCTUnwrap(labels.tool(raw)?.label)
            XCTAssertFalse(label.contains("app_")); XCTAssertFalse(label.contains("mcp_"))
        }
        labels.register(server: "project_blender", displayName: "Project Blender", tools: ["inspect_scene"])
        XCTAssertEqual(labels.tool("mcp__project_blender__inspect_scene")?.label, "Project Blender · Inspect Scene")
        XCTAssertEqual(labels.tool("mcp__unconfigured__inspect_scene")?.label, "unconfigured · Inspect Scene")
        XCTAssertEqual(labels.displayText("Do not replace x" + route + "x or read_file"), "Do not replace x" + route + "x or read_file")
    }

    func testP26FallbackAndProgressStringsHaveEnglishAndRussianTranslations() throws {
        for language in ["en", "ru"] {
            let bundle = try XCTUnwrap(Bundle.main.url(forResource: language, withExtension: "lproj").flatMap(Bundle.init(url:)))
            let expected = language == "ru" ? ["Сервер MCP", "Инструмент MCP"] : ["MCP server", "MCP tool"]
            for (key, translated) in zip(["MCP server", "MCP tool"], expected) {
                XCTAssertEqual(bundle.localizedString(forKey: key, value: nil, table: nil), translated)
            }
            // English is the catalog's source language, so only translations are compiled into tables.
            for key in ["%@ tokens", "%lld bytes", "Pause", "Stop", "Preparing %@…"] where language != "en" {
                XCTAssertFalse(bundle.localizedString(forKey: key, value: "MISSING", table: nil).contains("MISSING"), language + key)
            }
        }
    }

    func testP26NativeSnapshotsKeepGrantNameProgressAndControlsReadable() async throws {
        let attributes = ["AXManualAccessibility", "AXEnhancedUserInterface"].map(NSAccessibility.Attribute.init(rawValue:))
        let previous = attributes.map { NSApp.accessibilityAttributeValue($0) as? Bool ?? false }
        for attribute in attributes { NSApp.accessibilitySetValue(true, forAttribute: attribute) }
        defer {
            for (attribute, value) in zip(attributes, previous) { NSApp.accessibilitySetValue(value, forAttribute: attribute) }
        }
        let route = "app_" + UUID().uuidString.replacingOccurrences(of: "-", with: "").lowercased()
        let name = MCPToolProvider.exposedName(serverName: route, originalName: "execute_blender_code")
        MCPToolLabels.shared.register(server: route, displayName: "Blender", tools: ["execute_blender_code"])
        defer { MCPToolLabels.shared.remove(server: route) }
        let output = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent(".local/verification/p26/screenshots")
        try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
        let tool = StoredMessage(role: "tool", content: "Scene updated")
        tool.toolName = name; tool.toolSummary = route; tool.toolApprovalGranted = true
        tool.toolOutcomeKindStorage = AgentRuntime.ToolOutcomeKind.succeeded.rawValue
        for dark in [false, true] {
            for width: CGFloat in [360, 720] {
                let snapshot = GenerationTokenProgress.Snapshot(channel: .tool(name), lastEventAt: 1,
                    toolStartedAt: ProcessInfo.processInfo.systemUptime - 900, toolGeneratedTokens: 18432)
                // The run line shows the phase's elapsed time as its clock; the
                // token count is the clock's tooltip and VoiceOver text.
                var pass = ContextPassInspection(id: UUID(), number: 3, backend: "MLX")
                pass.answerTokens = 18_432; pass.answerSeconds = 900
                let activity = RunActivityPresentation(state: .preparingToolCall, startedAt: Date())
                let sample = AgentProgressLineSample(runID: UUID(), activity: activity, pass: pass, passElapsed: 900,
                    stream: snapshot, percentage: nil, history: [])
                let view = VStack(alignment: .leading, spacing: 16) {
                    MessageView(message: tool)
                    AgentPlanChecklist(tasks: [.init(title: "Run " + name, status: .running)], expanded: .constant(true))
                    AgentPinnedRunBar(activity: activity,
                        streamActivity: { snapshot }, progressLineSource: { sample }, onPause: {}, onStop: {})
                }.padding(16).frame(width: width).background(LLMiniUI.canvas)
                    .environment(\.colorScheme, dark ? .dark : .light)
                let label = "mcp-\(Int(width))-\(dark ? "dark" : "light")"
                // Vision can misread rasterized button labels; use the view's own accessibility text.
                try await capture(AnyView(view), to: output.appendingPathComponent(label + ".png"),
                    appearance: NSAppearance(named: dark ? .darkAqua : .aqua),
                    ready: { self.p15AAccessibilityText($0).contains("Preparing Blender") }) { host in
                    let text = self.p15AAccessibilityText(host)
                    XCTAssertFalse(text.contains(route)); XCTAssertFalse(text.lowercased().contains("app_"))
                    // Stop is the composer's round button; the run line keeps Pause.
                    for expected in ["Granted", "Blender", "Pause", "tokens"] {
                        XCTAssertTrue(text.contains(expected), "\(label): \(text)")
                    }
                    XCTAssertNotNil(text.range(of: #"15:\d{2}"#, options: .regularExpression), "\(label): \(text)")
                    try text.write(to: output.appendingPathComponent(label + ".ax.txt"), atomically: true, encoding: .utf8)
                    XCTAssertLessThanOrEqual(host.fittingSize.width, width + 1)
                }
            }
        }
    }
}

// MARK: SEC1 item 6b — saving an absolute command starts no login shell

final class MCPRegistrationPathSec1Tests: XCTestCase {
    func testSec1SavingAnAbsoluteCommandStartsNoLoginShell() async throws {
        var shells = 0
        let absolute = try await MCPCommandResolver.registrationPath(for: "/opt/homebrew/bin/npx") {
            shells += 1; return "/from/login/shell"
        }
        XCTAssertEqual(shells, 0, "An absolute command path starts no shell")
        XCTAssertEqual(absolute, "/opt/homebrew/bin:" + MCPCommandResolver.standardPath,
                       "The command's own folder comes first, so npx finds the node beside it")
        let named = try await MCPCommandResolver.registrationPath(for: "npx") {
            shells += 1; return "/from/login/shell"
        }
        XCTAssertEqual(shells, 1, "A bare name is still looked up in the login PATH, as the Save sheet says")
        XCTAssertEqual(named, "/from/login/shell")
    }
}
