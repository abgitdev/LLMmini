import AppKit
import MLXLMCommon
import SwiftUI
import XCTest
@testable import LLMini

/// A saved server added from a ready entry remembers where it came from, and
/// its row offers the app's newer setup of that entry until the user updates
/// or edits it. Every registry here is a temporary file; nothing is launched.
@MainActor
final class MCPReadyUpdateTests: XCTestCase {
    // MARK: Fixtures

    private func folder() throws -> URL {
        let root = TestFixtureDirectory.root.appendingPathComponent("LLMini-ReadyUpdate-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        for name in ["uv", "uvx"] {
            let url = root.appendingPathComponent(name)
            try Data("#!/bin/sh\nexit 0\n".utf8).write(to: url)
            try FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: url.path)
        }
        return root
    }

    /// The app's current Blender entry, found through the fixture's `uv`.
    private func blender(_ root: URL) async throws -> MCPReadyEntry {
        let entries = try await MCPReadyEntry.available(path: root.path, resolveApplications: [], resolveLauncher: nil)
        return try XCTUnwrap(entries.first { $0.id == "blender" })
    }

    private func registry(_ root: URL, _ name: String = "registry") -> MCPAppRegistry {
        MCPAppRegistry(storage: root.appendingPathComponent(name + ".json"), secrets: MCPTestSecrets())
    }

    private static let defaults = ["UV_PYTHON_PREFERENCE": "only-managed", "BLENDER_HOST": "127.0.0.1",
        "BLENDER_PORT": "9876", "BLENDER_MCP_SAFE_MODE": "1", "DISABLE_TELEMETRY": "true"]
    private static let uvxForm = ["--python", "3.11", "blender-mcp==1.9.1"]
    private static let uvToolForm = ["tool", "run", "--python", "3.11", "blender-mcp==1.9.1"]

    /// A row as an older build saved it from its Blender entry: no mark.
    private func legacyRow(_ registry: MCPAppRegistry, command: String, arguments: [String], root: URL,
                           environment: [String: String] = defaults, publicKeys: Set<String>? = nil) async throws -> MCPAppServer {
        try await registry.save(name: "Blender", command: command, arguments: arguments, environment: environment,
            path: root.path, publicEnvironmentKeys: publicKeys ?? Set(environment.keys))
        return try XCTUnwrap(registry.servers.last)
    }

    private func tool(_ name: String, readOnly: Bool, description: String = "Synthetic tool") -> MCPToolDescriptor {
        .init(name: name, description: description,
            inputSchema: .object(["type": .string("object"), "properties": .object([:])]),
            annotations: .object(["readOnlyHint": .bool(readOnly)]))
    }

    private func serverObjects(_ storage: URL) throws -> [[String: Any]] {
        let document = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: storage)) as? [String: Any])
        return try XCTUnwrap(document["servers"] as? [[String: Any]])
    }

    // MARK: Where a row came from

    func testEarlierShippedFormsAreTheEntrysGitHistory() {
        let keys = Self.defaults.keys.sorted()
        XCTAssertEqual(MCPReadyEntry.earlierForms, [
            MCPReadyOrigin(entry: "blender", command: "uvx", arguments: Self.uvxForm, environmentKeys: keys),
            MCPReadyOrigin(entry: "blender", command: "uv", arguments: Self.uvToolForm, environmentKeys: keys)
        ], "the two pinned Blender forms earlier builds shipped; the unpinned `uvx blender-mcp` is the package's own README command")
    }

    func testServerAddedFromTheCurrentEntryRemembersItAndHasNoOffer() async throws {
        let root = try folder(); defer { try? FileManager.default.removeItem(at: root) }
        let entry = try await blender(root)
        let request = MCPEditRequest(entry: entry)
        XCTAssertEqual(request.readyOrigin, entry.origin)
        XCTAssertNil(MCPEditRequest().readyOrigin, "Add custom MCP has no origin")
        let storage = root.appendingPathComponent("registry.json"), secrets = MCPTestSecrets()
        let registry = MCPAppRegistry(storage: storage, secrets: secrets)
        try await registry.save(name: request.name, command: request.command, arguments: request.arguments,
            environment: request.environment, path: root.path, publicEnvironmentKeys: request.publicEnvironmentKeys,
            readyOrigin: request.readyOrigin)
        let server = try XCTUnwrap(MCPAppRegistry(storage: storage, secrets: secrets).servers.first)
        XCTAssertEqual(server.readyOrigin, MCPReadyOrigin(entry: "blender", command: "uv",
            arguments: ["tool", "run", "--python", "3.11", "mcp-for-blender==2.3.1"], environmentKeys: Self.defaults.keys.sorted()))
        XCTAssertEqual(MCPReadyEntry.origin(of: server), server.readyOrigin)
        XCTAssertNil(MCPReadyEntry.update(for: server, in: [entry]), "the entry did not change")
        XCTAssertTrue(MCPReadyEntry.notConnected([entry], servers: [server]).isEmpty)
        // Saving the row again through Edit keeps its origin.
        try await registry.save(id: server.id, name: "Renamed", command: server.command, arguments: server.arguments,
            environment: Self.defaults, path: server.loginPath, publicEnvironmentKeys: Set(Self.defaults.keys))
        XCTAssertEqual(registry.servers.first?.readyOrigin, entry.origin)
    }

    func testRowsWithAnEarlierShippedFormOfferTheNewerSetup() async throws {
        let root = try folder(); defer { try? FileManager.default.removeItem(at: root) }
        let entry = try await blender(root)
        for (command, arguments) in [("uvx", Self.uvxForm), ("uv", Self.uvToolForm)] {
            let registry = self.registry(root, command)
            let row = try await legacyRow(registry, command: command, arguments: arguments, root: root)
            XCTAssertNil(row.readyOrigin)
            XCTAssertEqual(MCPReadyEntry.origin(of: row)?.entry, "blender", command)
            let offered = try XCTUnwrap(MCPReadyEntry.update(for: row, in: [entry]), command)
            XCTAssertEqual(offered.id, "blender")
            XCTAssertEqual(offered.updateOffer, "A newer setup is available: mcp-for-blender 2.3.1.")
            XCTAssertTrue(MCPReadyEntry.notConnected([entry], servers: registry.servers).isEmpty,
                "the row itself offers the entry; Ready to connect does not add a second Blender")
            XCTAssertNil(MCPReadyEntry.update(for: row, in: []), "no offer for an entry this Mac cannot run")
        }
    }

    func testOfferNamesThePackageAndVersionOnlyWhenTheEntryHasThem() {
        XCTAssertEqual(MCPReadyEntry.package(in: ["tool", "run", "--python", "3.11", "mcp-for-blender==2.3.1"])?.name, "mcp-for-blender")
        XCTAssertEqual(MCPReadyEntry.package(in: ["tool", "run", "--python", "3.11", "mcp-for-blender==2.3.1"])?.version, "2.3.1")
        let files = MCPReadyEntry.package(in: ["/usr/local/lib/node_modules/npm/bin/npx-cli.js", "-y", "@modelcontextprotocol/server-filesystem@2.1.0"])
        XCTAssertEqual(files?.name, "@modelcontextprotocol/server-filesystem")
        XCTAssertEqual(files?.version, "2.1.0")
        XCTAssertNil(MCPReadyEntry.package(in: ["/Applications/Some App@2/ResolveMCP", "--python", "3.11", "@scope/name"]))
        let plain = MCPReadyEntry(id: "x", name: "X", command: "/bin/launcher", arguments: ["/Applications/X.app/Contents/MCP"], note: "")
        XCTAssertEqual(plain.updateOffer, "A newer setup is available.")
    }

    func testOfferStringsAreTranslatedInEveryAppLanguage() throws {
        let languages = ["de", "es", "fr", "hi", "id", "it", "ja", "ko", "nl", "pl", "pt-BR", "ru", "th", "tr", "uk", "vi", "zh-Hans", "zh-Hant"]
        for language in languages {
            let bundle = try XCTUnwrap(Bundle.main.url(forResource: language, withExtension: "lproj").flatMap(Bundle.init(url:)), language)
            for key in ["A newer setup is available: %@ %@.", "A newer setup is available."] {
                XCTAssertFalse(bundle.localizedString(forKey: key, value: "MISSING", table: nil).contains("MISSING"), language + " " + key)
            }
        }
    }

    // MARK: Update

    private struct Outcome: Equatable {
        let permission: MCPServerPermission
        let disabled: Set<String>
        let needsReview: Set<String>
        let tools: [String]
    }

    func testUpdateKeepsTheRowAndReviewsChangedToolsExactlyAsACommandEdit() async throws {
        let root = try folder(); defer { try? FileManager.default.removeItem(at: root) }
        let entry = try await blender(root)
        var environment = Self.defaults; environment["BLENDER_PORT"] = "9877"
        let publicKeys = Set(environment.keys).subtracting(["BLENDER_HOST"])
        for choice in [MCPServerPermission.allowInThisChat, .alwaysAllow] {
            var outcomes: [String: Outcome] = [:]
            for path in ["update", "edit"] {
                let registry = self.registry(root, path + choice.rawValue)
                let row = try await legacyRow(registry, command: "uv", arguments: Self.uvToolForm, root: root,
                    environment: environment, publicKeys: publicKeys)
                let first = try await registry.validated(row)
                try first.observeTools?([tool("get_scene_info", readOnly: true), tool("execute_blender_code", readOnly: false),
                    tool("get_polyhaven_status", readOnly: true)])
                let pin = try XCTUnwrap(registry.toolCatalog(scope: row.routeName)).pin
                try registry.setToolEnabled(false, name: "execute_blender_code", scope: row.routeName, pin: pin)
                var current = try XCTUnwrap(registry.servers.first)
                try registry.setPermission(choice, server: current, confirmation: choice == .alwaysAllow
                    ? try XCTUnwrap(registry.alwaysAllowConfirmation(for: current)) : nil)
                XCTAssertEqual(registry.permission(for: current), choice)
                let chat = UUID()
                try registry.select(true, key: row.routeName, chat: chat)
                registry.grant(row.routeName + "|launch|tools", chat: chat)
                current = try XCTUnwrap(registry.servers.first)

                if path == "update" {
                    try await entry.update(current, in: registry)
                } else {
                    // What a user does in Edit: the same command and variables, the new arguments.
                    try await registry.save(id: current.id, name: current.name, command: "uv", arguments: entry.arguments,
                        environment: environment, path: current.loginPath, enabled: current.enabled, publicEnvironmentKeys: publicKeys)
                }
                XCTAssertEqual(registry.servers.count, 1, path)
                let updated = try XCTUnwrap(registry.servers.first)
                XCTAssertEqual(updated.id, row.id, "chats keep the server switched on")
                XCTAssertEqual(updated.name, "Blender")
                XCTAssertEqual(updated.invocationName, "uv")
                XCTAssertEqual(updated.arguments, ["tool", "run", "--python", "3.11", "mcp-for-blender==2.3.1"], path)
                XCTAssertEqual(try registry.environment(for: updated.id), environment, "the user's port stays: \(path)")
                XCTAssertEqual(updated.publicEnvironmentKeys, publicKeys.sorted(), "a variable marked Secret stays Secret")
                XCTAssertTrue(registry.selected(updated.routeName, chat: chat))
                XCTAssertFalse(registry.hasGrant(server: updated.routeName, chat: chat), "grants end, as after an edit")
                XCTAssertNil(registry.toolCatalog(scope: updated.routeName), "tools are read again on the next Test connection")
                XCTAssertEqual(updated.tools, [])
                if path == "update" {
                    XCTAssertEqual(updated.readyOrigin, entry.origin)
                    XCTAssertNil(MCPReadyEntry.update(for: updated, in: [entry]), "the line goes away")
                    XCTAssertTrue(MCPReadyEntry.notConnected([entry], servers: registry.servers).isEmpty)
                }
                let next = try await registry.validated(updated)
                try next.observeTools?([tool("get_scene_info", readOnly: true),
                    tool("execute_blender_code", readOnly: false, description: "Runs Python in Blender"), tool("look", readOnly: true)])
                let catalog = try XCTUnwrap(registry.toolCatalog(scope: updated.routeName))
                outcomes[path] = Outcome(permission: registry.permission(for: updated), disabled: catalog.disabled,
                    needsReview: catalog.needsReview, tools: catalog.tools.map(\.name))
            }
            let update = try XCTUnwrap(outcomes["update"])
            XCTAssertEqual(update, outcomes["edit"], "Update behaves as an edit of the command")
            XCTAssertEqual(update.needsReview, ["execute_blender_code", "look"])
            XCTAssertEqual(update.disabled, ["execute_blender_code", "look"])
            XCTAssertEqual(update.tools, ["execute_blender_code", "get_scene_info", "look"])
            XCTAssertEqual(update.permission, choice == .alwaysAllow ? .askEveryTime : choice,
                "Always allow is bound to the exact launch; the other choices stay")
        }
    }

    func testUpdateTakesTheNewEntrysDefaultsAndKeepsTheUsersOwnVariables() async throws {
        let root = try folder(); defer { try? FileManager.default.removeItem(at: root) }
        let base = try await blender(root)
        // A future entry: one default dropped, one added, a new package.
        var defaults = Self.defaults; defaults["BLENDER_MCP_SAFE_MODE"] = nil; defaults["BLENDER_TIMEOUT"] = "30"
        let entry = MCPReadyEntry(id: "blender", name: "Blender", command: "uv",
            arguments: ["tool", "run", "--python", "3.12", "mcp-for-blender==3.0.0"], note: "", environment: defaults,
            validatedExecutable: base.validatedExecutable)
        let registry = self.registry(root)
        let old = MCPReadyEntry(id: "blender", name: "Blender", command: "uv", arguments: base.arguments, note: "",
            environment: Self.defaults, validatedExecutable: base.validatedExecutable)
        var environment = Self.defaults; environment["BLENDER_PORT"] = "9877"; environment["API_TOKEN"] = "fixture-token"
        try await registry.save(name: "Blender", command: "uv", arguments: old.arguments, environment: environment, path: root.path,
            publicEnvironmentKeys: Set(Self.defaults.keys), readyOrigin: old.origin)
        let row = try XCTUnwrap(registry.servers.first)
        XCTAssertEqual(MCPReadyEntry.update(for: row, in: [entry])?.updateOffer, "A newer setup is available: mcp-for-blender 3.0.0.")
        try await entry.update(row, in: registry)
        let updated = try XCTUnwrap(registry.servers.first)
        var expected = environment; expected["BLENDER_MCP_SAFE_MODE"] = nil; expected["BLENDER_TIMEOUT"] = "30"
        XCTAssertEqual(try registry.environment(for: updated.id), expected)
        XCTAssertEqual(updated.publicEnvironmentKeys, Set(defaults.keys).sorted(), "the user's token stays Secret; a new default is public")
        XCTAssertEqual(updated.arguments, entry.arguments)
        XCTAssertEqual(updated.readyOrigin, entry.origin)
    }

    /// A default the user deleted stays deleted; only a variable that is new
    /// in this entry is added.
    func testUpdateDoesNotBringBackAVariableTheUserDeleted() async throws {
        let root = try folder(); defer { try? FileManager.default.removeItem(at: root) }
        let entry = try await blender(root)
        let earlier = try XCTUnwrap(MCPReadyEntry.earlierForms.first { $0.command == "uv" })
        for deleted in ["UV_PYTHON_PREFERENCE", "BLENDER_MCP_SAFE_MODE"] {
            let registry = self.registry(root, deleted)
            var environment = Self.defaults; environment[deleted] = nil
            try await registry.save(name: "Blender", command: "uv", arguments: earlier.arguments, environment: environment,
                path: root.path, publicEnvironmentKeys: Set(environment.keys), readyOrigin: earlier)
            let row = try XCTUnwrap(registry.servers.first)
            XCTAssertNotNil(MCPReadyEntry.update(for: row, in: [entry]), deleted)
            try await entry.update(row, in: registry)
            let updated = try XCTUnwrap(registry.servers.first)
            XCTAssertEqual(try registry.environment(for: updated.id), environment, deleted)
            XCTAssertEqual(updated.publicEnvironmentKeys, environment.keys.sorted(), deleted)
            XCTAssertEqual(updated.arguments, entry.arguments)
        }
    }

    // MARK: No offer

    func testEditedRowHasNoOfferIsNotTouchedAndTheEntryIsReadyAgain() async throws {
        let root = try folder(); defer { try? FileManager.default.removeItem(at: root) }
        let entry = try await blender(root)
        let earlier = try XCTUnwrap(MCPReadyEntry.earlierForms.first { $0.command == "uv" })
        let marked = self.registry(root, "marked")
        try await marked.save(name: "Blender", command: "uv", arguments: earlier.arguments, environment: Self.defaults,
            path: root.path, publicEnvironmentKeys: Set(Self.defaults.keys), readyOrigin: earlier)
        let row = try XCTUnwrap(marked.servers.first)
        XCTAssertNotNil(MCPReadyEntry.update(for: row, in: [entry]), "before the edit")
        let legacy = self.registry(root, "legacy")
        let oldRow = try await legacyRow(legacy, command: "uv", arguments: Self.uvToolForm, root: root)
        let editedArguments = ["tool", "run", "--python", "3.12", "blender-mcp==1.9.1"]
        for (registry, server) in [(marked, row), (legacy, oldRow)] {
            try await registry.save(id: server.id, name: server.name, command: "uv", arguments: editedArguments,
                environment: Self.defaults, path: server.loginPath, publicEnvironmentKeys: Set(Self.defaults.keys))
            let edited = try XCTUnwrap(registry.servers.first)
            XCTAssertEqual(edited.readyOrigin, server.readyOrigin, "an edit keeps where the row came from")
            XCTAssertNil(MCPReadyEntry.update(for: edited, in: [entry]))
            XCTAssertEqual(MCPReadyEntry.notConnected([entry], servers: registry.servers).map(\.id), ["blender"])
            do { try await entry.update(edited, in: registry); XCTFail("an edited row is not updated") } catch {}
            XCTAssertEqual(registry.servers, [edited], "the edited row is untouched")
        }
        // Edited only in its program: `uvx` where the entry ran `uv tool run`.
        let program = self.registry(root, "program")
        let other = try await legacyRow(program, command: "uvx", arguments: Self.uvToolForm, root: root)
        XCTAssertNil(MCPReadyEntry.update(for: other, in: [entry]))
    }

    func testHandTypedServerRunningTheSamePackageHasNoOffer() async throws {
        let root = try folder(); defer { try? FileManager.default.removeItem(at: root) }
        let entry = try await blender(root)
        let registry = self.registry(root)
        _ = try await legacyRow(registry, command: "uvx", arguments: ["blender-mcp"], root: root, environment: [:])
        _ = try await legacyRow(registry, command: "uvx", arguments: Self.uvxForm, root: root, environment: [:])
        _ = try await legacyRow(registry, command: "uv", arguments: Self.uvToolForm, root: root, environment: ["BLENDER_PORT": "9876"])
        _ = try await legacyRow(registry, command: "uv", arguments: ["tool", "run", "mcp-for-blender==2.3.1"], root: root)
        _ = try await legacyRow(registry, command: "uv", arguments: ["tool", "run", "--python", "3.11", "mcp-for-blender==2.2.0"], root: root)
        XCTAssertEqual(registry.servers.count, 5)
        for server in registry.servers {
            XCTAssertNil(server.readyOrigin)
            XCTAssertNil(MCPReadyEntry.origin(of: server), server.arguments.joined(separator: " "))
            XCTAssertNil(MCPReadyEntry.update(for: server, in: [entry]), server.arguments.joined(separator: " "))
        }
        XCTAssertEqual(MCPReadyEntry.notConnected([entry], servers: registry.servers).map(\.id), ["blender"])
    }

    // MARK: Saved format

    func testServersSavedByOlderBuildsDecodeAndEncodeLosslessly() async throws {
        let root = try folder(); defer { try? FileManager.default.removeItem(at: root) }
        let entry = try await blender(root)
        let storage = root.appendingPathComponent("registry.json"), secrets = MCPTestSecrets()
        let registry = MCPAppRegistry(storage: storage, secrets: secrets)
        _ = try await legacyRow(registry, command: "uv", arguments: Self.uvToolForm, root: root)
        _ = try await legacyRow(registry, command: "uvx", arguments: ["blender-mcp"], root: root, environment: [:])
        let written = try serverObjects(storage)
        XCTAssertTrue(written.allSatisfy { $0["readyOrigin"] == nil }, "no mark is written for a server without one")
        // Reading the older records and writing the registry again changes no byte of a server.
        let restored = MCPAppRegistry(storage: storage, secrets: secrets)
        XCTAssertNil(restored.storageError)
        XCTAssertEqual(restored.servers, registry.servers)
        XCTAssertTrue(restored.servers.allSatisfy { $0.readyOrigin == nil })
        try restored.select(true, key: try XCTUnwrap(restored.servers.first).routeName, chat: UUID())
        XCTAssertEqual(try serverObjects(storage).map { NSDictionary(dictionary: $0) }, written.map { NSDictionary(dictionary: $0) })
        for server in restored.servers {
            XCTAssertEqual(try JSONDecoder().decode(MCPAppServer.self, from: JSONEncoder().encode(server)), server)
        }
        // A marked server keeps its mark through the file and back.
        try await restored.save(name: "Blender", command: "uv", arguments: entry.arguments, environment: Self.defaults,
            path: root.path, publicEnvironmentKeys: Set(Self.defaults.keys), readyOrigin: entry.origin)
        let mark = try XCTUnwrap(try serverObjects(storage).last?["readyOrigin"] as? [String: Any])
        XCTAssertEqual(mark["entry"] as? String, "blender")
        XCTAssertEqual(mark["command"] as? String, "uv")
        XCTAssertEqual(mark["arguments"] as? [String], entry.arguments)
        XCTAssertEqual(mark["environmentKeys"] as? [String], Self.defaults.keys.sorted())
        let reread = MCPAppRegistry(storage: storage, secrets: secrets)
        XCTAssertEqual(reread.servers, restored.servers)
        XCTAssertEqual(reread.servers.last?.readyOrigin, entry.origin)
        XCTAssertFalse(try String(contentsOf: storage, encoding: .utf8).contains("only-managed"), "values stay in Keychain")
    }

    // MARK: The row

    func testTheRowShowsOneUpdateLineAndUpdateReplacesTheCommand() async throws {
        let root = try folder(); defer { try? FileManager.default.removeItem(at: root) }
        let entry = try await blender(root)
        let registry = self.registry(root)
        let row = try await legacyRow(registry, command: "uv", arguments: Self.uvToolForm, root: root)
        let route = row.routeName, identifier = "mcp.update.\(route)"
        let host = NSHostingView(rootView: MCPSettingsView(registry: registry, readyEntries: [entry]))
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
            let line = try XCTUnwrap(N30Accessibility.elements(in: host).first { $0.identifier == identifier },
                "the row offers the newer setup")
            XCTAssertEqual(line.label, "A newer setup is available: mcp-for-blender 2.3.1. Update")
            XCTAssertEqual(N30Accessibility.elements(in: host).filter { $0.identifier.hasPrefix("mcp.update.") }.count, 1)
            try ApprovalSheetTests.activate(identifier, in: host)
            try await settle { registry.servers.first?.arguments == entry.arguments }
            XCTAssertEqual(registry.servers.first?.arguments, entry.arguments)
            XCTAssertEqual(registry.servers.first?.id, row.id)
            try await settle { ApprovalSheetTests.accessibilityElement(identifier, in: host) == nil }
            XCTAssertNil(ApprovalSheetTests.accessibilityElement(identifier, in: host), "the line goes away after Update")
        }
    }

    /// Pictures of the row for review, light and dark, in the clone's `.local`.
    func testCaptureTheRowWithTheOffer() async throws {
        let root = try folder(); defer { try? FileManager.default.removeItem(at: root) }
        let entry = try await blender(root)
        let registry = self.registry(root)
        let row = try await legacyRow(registry, command: "uv", arguments: Self.uvToolForm, root: root)
        let prepared = try await registry.validated(row)
        try prepared.observeTools?([tool("get_scene_info", readOnly: true), tool("execute_blender_code", readOnly: false)])
        let captures = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent(".local/verification/ready-update", isDirectory: true)
        try FileManager.default.createDirectory(at: captures, withIntermediateDirectories: true)
        for dark in [false, true] {
            let view = MCPSettingsView(registry: registry, readyEntries: [entry]).padding(12).background(LLMiniUI.surfaceBase)
                .frame(width: 620).environment(\.colorScheme, dark ? .dark : .light)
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
}
