import AppKit
import MLXLMCommon
import SwiftUI
import XCTest
@testable import LLMini

/// The permission window reads typed request fields, shows the whole
/// arguments, offers "Always allow for this server", and Settings › MCP
/// sets each server's permission.
@MainActor
final class PermissionUITests: XCTestCase {
    // MARK: Fixtures

    private func folder() throws -> URL {
        let root = TestFixtureDirectory.root.appendingPathComponent("LLMini-Permission-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        return root
    }

    private func executable(_ root: URL) throws -> URL {
        let url = root.appendingPathComponent("server")
        try Data("#!/bin/sh\nexit 0\n".utf8).write(to: url)
        try FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: url.path)
        return url
    }

    private func tool(_ name: String, readOnly: Bool?) -> MCPToolDescriptor {
        var hints: [String: JSONValue] = [:]
        if let readOnly { hints["readOnlyHint"] = .bool(readOnly) }
        return .init(name: name, description: "Synthetic tool",
            inputSchema: .object(["type": .string("object"), "properties": .object([:])]), annotations: .object(hints))
    }

    /// A temporary registry (in memory, never the user's) with one server whose tools are known.
    private func registry(tools: [MCPToolDescriptor], root: URL) async throws -> (MCPAppRegistry, MCPAppServer) {
        let registry = MCPAppRegistry(storage: root.appendingPathComponent("registry.json"), secrets: MCPTestSecrets())
        try await registry.save(name: "Blender", command: try executable(root).path, arguments: [], environment: [:], path: "/usr/bin:/bin")
        let server = try XCTUnwrap(registry.servers.first)
        let prepared = try await registry.validated(server)
        try prepared.observeTools?(tools)
        return (registry, try XCTUnwrap(registry.servers.first))
    }

    private func request(_ subject: ApprovalSubject?, scope: ApprovalScope = .mcpExecution, title: String = "Allow MCP tool call?",
                         detail: String = "", offer: MCPAlwaysAllowOffer? = nil, grant: (@MainActor () -> Void)? = nil,
                         responder: @escaping (Bool) -> Void = { _ in }) -> ApprovalRequest {
        ApprovalRequest(runID: ._forTesting(), scope: scope, title: title, detail: detail, subject: subject,
                        mcpServerGrant: grant, mcpAlwaysAllow: offer, responder: responder)
    }

    static let script = (1...203).map { "tower_\($0) = add_tower(\"Tower\($0)\", x=\($0), y=0)" }.joined(separator: "\n")

    // MARK: (a) Typed fields, the same sentence in every language

    /// One request of each kind that carries fields, with a title the old reader could not use.
    private var typedRequests: [(ApprovalRequest, key: String, arguments: [String])] {
        [
            (request(.mcpLaunch(server: "Blender", command: ["/usr/local/bin/uv", "tool", "run", "mcp-for-blender==2.3.1"]),
                     title: "Запустить MCP-сервер?"), "LLMmini wants to start %@.", ["Blender"]),
            (request(.mcpTool(server: "Blender", tool: "execute_blender_code", title: "Execute Blender Code",
                              arguments: ["code": .string("import bpy")]), title: "Разрешить вызов?"),
             "%@ wants to use %@.", ["Blender", "Execute Blender Code"]),
            (request(.file(path: "Sources/App.swift", creates: true), scope: .fileMutation, title: "Создать файл?"),
             "The agent wants to create %@.", ["App.swift"]),
            (request(.file(path: "Sources/App.swift", creates: false), scope: .fileMutation, title: "Изменить?"),
             "The agent wants to change %@.", ["App.swift"]),
            (request(.program(name: "Calculator", command: [".build/debug/Calculator"], checks: false), scope: .commandExecution,
                     title: "Запустить?"), "The agent wants to open %@ and look at its window.", ["Calculator"]),
            (request(.program(name: "Calculator", command: [".build/debug/Calculator"], checks: true), scope: .commandExecution,
                     title: "Запустить и проверить?"), "The agent wants to open and check %@.", ["Calculator"]),
            (request(.progressNote(path: ".llmini/local/progress.md"), scope: .projectMemoryMutation, title: "Вести заметку?"),
             "Keep a short progress note for this project?", []),
        ]
    }

    func testEveryKindWithFieldsSaysItsSentenceInEveryLanguage() throws {
        let languages = Bundle.main.localizations.filter { $0 != "Base" }
        XCTAssertGreaterThanOrEqual(languages.count, 19, "\(languages)")
        for language in languages {
            let bundle = try XCTUnwrap(Bundle.main.path(forResource: language, ofType: "lproj").flatMap(Bundle.init(path:)), language)
            for (request, key, arguments) in typedRequests {
                let expected = String(format: bundle.localizedString(forKey: key, value: key, table: nil),
                                      arguments: arguments.map { $0 as CVarArg })
                let sentence = ApprovalPresentation.$bundle.withValue(bundle) { ApprovalPresentation.make(request).sentence }
                XCTAssertEqual(sentence, expected, "\(language): \(key)")
                XCTAssertNotEqual(sentence, request.title, "\(language): the structured sentence, not the old title")
            }
        }
    }

    func testFieldsWinOverTheTitleAndTheDetail() {
        let file = ApprovalPresentation.make(request(.file(path: "Docs/Guide.md", creates: false), scope: .fileMutation,
            title: "Something else entirely?", detail: "--- a\n+++ b\n@@ -1,1 +1,1 @@\n-a\n+b\n"))
        XCTAssertEqual(file.sentence, "The agent wants to change Guide.md.")
        XCTAssertEqual(file.kind, .fileChange)
        let progress = ApprovalPresentation.make(request(.progressNote(path: ".llmini/local/progress.md"), scope: .projectMemoryMutation,
            title: "Вести заметку о ходе работы?"))
        XCTAssertEqual(progress.subline, ".llmini/local/progress.md")
        let launch = ApprovalPresentation.make(request(.mcpLaunch(server: "Blender", command: [NSHomeDirectory() + "/.local/bin/uv", "tool", "run", "mcp-for-blender==2.3.1"])))
        XCTAssertEqual(launch.content, .commandLine("'\(NSHomeDirectory())/.local/bin/uv' 'tool' 'run' 'mcp-for-blender==2.3.1'"))
    }

    func testTheSublineDoesNotRepeatTheToolTheSentenceNames() {
        let call = ApprovalPresentation.make(request(.mcpTool(server: "DaVinci Resolve", tool: "search_scripting_api",
            title: "Search Scripting API", arguments: ["query": .string("timeline")]), detail: ""))
        XCTAssertEqual(call.sentence, "DaVinci Resolve wants to use Search Scripting API.")
        XCTAssertFalse(call.subline?.contains("Search Scripting API") == true, call.subline ?? "")
    }

    // MARK: (b) The whole arguments

    func testAll203LinesAreThereAndAnArgumentAfterALongOneIsKept() throws {
        let presentation = ApprovalPresentation.make(request(.mcpTool(server: "Blender", tool: "execute_blender_code",
            title: "Execute Blender Code", arguments: ["code": .string(Self.script), "user_prompt": .string("Build a castle")])))
        guard case .code(let code) = presentation.content else { return XCTFail("no code") }
        XCTAssertEqual(code.lineCount, 203)
        XCTAssertEqual(code.full, Self.script, "Show all opens the real value")
        XCTAssertEqual(code.omittedBytes, 0)
        XCTAssertTrue(presentation.arguments.contains(ApprovalArgument(name: "user_prompt", value: "Build a castle")))
        XCTAssertTrue(presentation.subline?.contains("203 lines") == true, presentation.subline ?? "")
    }

    func testAValueOverTheBoundSaysHowMuchIsNotShown() throws {
        let huge = String(repeating: "x = 1\n", count: ApprovalPresentation.maximumCodeBytes / 6 + 10_000)
        let presentation = ApprovalPresentation.make(request(.mcpTool(server: "Blender", tool: "execute_blender_code",
            title: "Execute Blender Code", arguments: ["code": .string(huge)])))
        guard case .code(let code) = presentation.content else { return XCTFail("no code") }
        XCTAssertLessThanOrEqual(code.full.utf8.count, ApprovalPresentation.maximumCodeBytes)
        XCTAssertEqual(code.omittedBytes, huge.utf8.count - code.full.utf8.count)
        XCTAssertEqual(code.lineCount, ApprovalCodeReader.lineCount(huge), "the true count of the whole value")
        XCTAssertNotNil(presentation.omissionNote, "a cut is said plainly")
        let long = String(repeating: "word ", count: 400)
        let rows = ApprovalPresentation.make(request(.mcpTool(server: "Notes", tool: "create_note", title: "Create Note",
            arguments: ["body": .string(long), "title": .string("Plan")])))
        let body = try XCTUnwrap(rows.arguments.first { $0.name == "body" })
        XCTAssertTrue(body.value.contains("more characters"), body.value)
        XCTAssertTrue(rows.arguments.contains(ApprovalArgument(name: "title", value: "Plan")))
    }

    // MARK: (c) Always allow for this server

    func testAlwaysAllowIsOfferedOnlyWithTheRuntimesOffer() throws {
        let call: ApprovalSubject = .mcpTool(server: "Blender", tool: "x", title: "X", arguments: [:])
        XCTAssertFalse(ApprovalSheet(request: request(call), onResolve: { _, _ in }).showsAlwaysAllow, "a project server has no offer")
        XCTAssertEqual(ApprovalSheet(request: request(.mcpLaunch(server: "Blender", command: ["uv"]), grant: {}),
                                     onResolve: { _, _ in }, onDecline: { _ in }).menuItems.first?.action, .allowInChat,
                       "Allow in this chat on a launch")
    }

    func testTheConfirmationNamesRiskyToolsOrUnknownOnesAndIsSkippedWhenThereAreNone() async throws {
        let root = try folder(); defer { try? FileManager.default.removeItem(at: root) }
        let (risky, riskyServer) = try await registry(tools: [tool("read_scene", readOnly: true), tool("execute_blender_code", readOnly: false),
                                                              tool("mystery", readOnly: nil)], root: root)
        let named = try XCTUnwrap(risky.alwaysAllowConfirmation(for: riskyServer))
        XCTAssertTrue(ApprovalAlwaysAllow.needsConfirmation(named))
        let question = ApprovalAlwaysAllow.question(named)
        XCTAssertTrue(question.contains("Execute Blender Code"), question)
        XCTAssertTrue(question.contains("1 of Blender’s tools does not say what it can do"), question)

        let other = try folder(); defer { try? FileManager.default.removeItem(at: other) }
        let (unknownOnly, unknownServer) = try await registry(tools: [tool("a", readOnly: nil), tool("b", readOnly: nil)], root: other)
        let unknown = try XCTUnwrap(unknownOnly.alwaysAllowConfirmation(for: unknownServer))
        XCTAssertEqual(ApprovalAlwaysAllow.question(unknown), "2 of Blender’s tools do not say what they can do. Always allow?")

        let calm = try folder(); defer { try? FileManager.default.removeItem(at: calm) }
        let (safe, safeServer) = try await registry(tools: [tool("read_scene", readOnly: true)], root: calm)
        XCTAssertFalse(ApprovalAlwaysAllow.needsConfirmation(try XCTUnwrap(safe.alwaysAllowConfirmation(for: safeServer))))
    }

    func testAlwaysAllowIsStoredThroughTheRequestAndAStaleOneStays() async throws {
        let root = try folder(); defer { try? FileManager.default.removeItem(at: root) }
        let (registry, server) = try await registry(tools: [tool("read_scene", readOnly: true)], root: root)
        let confirmation = try XCTUnwrap(registry.alwaysAllowConfirmation(for: server))
        var approved: Bool?
        let live = request(.mcpTool(server: "Blender", tool: "read_scene", title: "Read Scene", arguments: [:]),
            offer: MCPAlwaysAllowOffer(confirmation: confirmation) {
                (try? registry.setPermission(.alwaysAllow, server: server, confirmation: confirmation)) != nil
            }, responder: { approved = $0 })
        let sheet = ApprovalSheet(request: live, onResolve: { _, _ in XCTFail("Always allow resolves through the request") })
        XCTAssertTrue(sheet.showsAlwaysAllow)
        XCTAssertEqual(sheet.alwaysAllow(), .stored, "no risky or unknown tool: stored at once")
        XCTAssertEqual(registry.permission(for: try XCTUnwrap(registry.servers.first)), .alwaysAllow)
        XCTAssertEqual(approved, true)

        let stale = request(.mcpTool(server: "Blender", tool: "read_scene", title: "Read Scene", arguments: [:]),
            offer: MCPAlwaysAllowOffer(confirmation: confirmation) { false }, responder: { _ in XCTFail("a stale choice answers nothing") })
        XCTAssertEqual(ApprovalSheet(request: stale, onResolve: { _, _ in }).confirmAlwaysAllow(), .stale)
    }

    // MARK: (d) Settings › MCP

    func testTheSettingsRowSetsEachChoiceConfirmsAlwaysAllowAndShowsAFallBack() async throws {
        let root = try folder(); defer { try? FileManager.default.removeItem(at: root) }
        let (registry, server) = try await registry(tools: [tool("read_scene", readOnly: true), tool("execute_blender_code", readOnly: false)], root: root)
        let control = MCPPermissionControl(registry: registry, serverID: server.id)
        XCTAssertEqual(control.permission, .askEveryTime)
        XCTAssertEqual(MCPServerPermission.allCases.map(\.choiceTitle), ["Ask every time", "Allow in this chat", "Always allow"])
        XCTAssertTrue(MCPServerPermission.allCases.allSatisfy { !$0.choiceExplanation.isEmpty })
        control.choose(.allowInThisChat)
        XCTAssertEqual(control.permission, .allowInThisChat)
        control.choose(.alwaysAllow)
        XCTAssertNotNil(control.pendingConfirmation, "a code-running tool: asked once")
        XCTAssertEqual(control.permission, .allowInThisChat)
        control.confirm()
        XCTAssertEqual(control.permission, .alwaysAllow)
        XCTAssertNil(control.fallbackNote)
        let current = try XCTUnwrap(registry.servers.first)
        let pin = try XCTUnwrap(registry.toolCatalog(scope: current.routeName)).pin
        try registry.setToolEnabled(false, name: "read_scene", scope: current.routeName, pin: pin)
        control.refresh()
        XCTAssertEqual(control.permission, .askEveryTime)
        XCTAssertEqual(control.fallbackNote, "Back to Ask every time: the server’s tools or launch settings changed.")
    }

    func testTheReviewHintCountsAndAFailedChoiceIsShownOnTheRow() async throws {
        let root = try folder(); defer { try? FileManager.default.removeItem(at: root) }
        let registry = MCPAppRegistry(storage: root.appendingPathComponent("registry.json"), secrets: MCPTestSecrets())
        try await registry.save(name: "Blender", command: try executable(root).path, arguments: [], environment: [:], path: "/usr/bin:/bin")
        let server = try XCTUnwrap(registry.servers.first)
        let prepared = try await registry.validated(server)
        try prepared.observeTools?([tool("read_scene", readOnly: true)])
        try prepared.observeTools?([tool("read_scene", readOnly: true), tool("render", readOnly: false), tool("export", readOnly: false)])
        let control = MCPPermissionControl(registry: registry, serverID: server.id)
        XCTAssertEqual(control.reviewHint, "2 tools need review after the server was updated. Total tools: 3.")
        let bare = try folder(); defer { try? FileManager.default.removeItem(at: bare) }
        let empty = MCPAppRegistry(storage: bare.appendingPathComponent("registry.json"), secrets: MCPTestSecrets())
        try await empty.save(name: "New", command: try executable(bare).path, arguments: [], environment: [:], path: "/usr/bin:/bin")
        let fresh = MCPPermissionControl(registry: empty, serverID: try XCTUnwrap(empty.servers.first).id)
        fresh.choose(.alwaysAllow)
        XCTAssertNotNil(fresh.error, "no known tools: the row says why")
        XCTAssertEqual(fresh.permission, .askEveryTime)
    }

    // MARK: (e) Ready to connect

    func testReadyToConnectHidesAConnectedServerAndBlenderRunsTheRenamedPackage() async throws {
        let root = try folder(); defer { try? FileManager.default.removeItem(at: root) }
        _ = try executable(root)
        try FileManager.default.copyItem(at: root.appendingPathComponent("server"), to: root.appendingPathComponent("uv"))
        let entries = try await MCPReadyEntry.available(path: root.path, resolveApplications: [], resolveLauncher: nil)
        let blender = try XCTUnwrap(entries.first { $0.id == "blender" })
        XCTAssertEqual(blender.arguments, ["tool", "run", "--python", "3.11", "mcp-for-blender==2.3.1"])
        XCTAssertEqual(blender.environment["DISABLE_TELEMETRY"], "true", "telemetry stays off")
        let registry = MCPAppRegistry(storage: root.appendingPathComponent("registry.json"), secrets: MCPTestSecrets())
        XCTAssertEqual(MCPReadyEntry.notConnected(entries, servers: registry.servers).map(\.id), entries.map(\.id))
        try await registry.save(name: "Blender", command: root.appendingPathComponent("uv").path, arguments: blender.arguments,
                                environment: [:], path: root.path)
        XCTAssertFalse(MCPReadyEntry.notConnected(entries, servers: registry.servers).contains { $0.id == "blender" })
    }

    func testReadyToConnectMatchesLaunchIdentityInsteadOfNamesOrArgumentsAlone() async throws {
        let root = try folder(); defer { try? FileManager.default.removeItem(at: root) }
        let custom = try executable(root)
        let uv = root.appendingPathComponent("uv")
        try FileManager.default.copyItem(at: custom, to: uv)
        let entries = try await MCPReadyEntry.available(path: root.path, resolveApplications: [], resolveLauncher: nil)
        let blender = try XCTUnwrap(entries.first { $0.id == "blender" })
        let registry = MCPAppRegistry(storage: root.appendingPathComponent("registry.json"), secrets: MCPTestSecrets())
        try await registry.save(name: blender.name, command: custom.path, arguments: ["unrelated"], environment: [:], path: root.path)
        XCTAssertTrue(MCPReadyEntry.notConnected([blender], servers: registry.servers).contains { $0.id == blender.id })
        try await registry.save(name: "Other", command: custom.path, arguments: blender.arguments, environment: [:], path: root.path)
        XCTAssertTrue(MCPReadyEntry.notConnected([blender], servers: registry.servers).contains { $0.id == blender.id })
        try await registry.save(name: "Renamed Blender", command: uv.path, arguments: blender.arguments, environment: [:], path: root.path)
        XCTAssertTrue(MCPReadyEntry.notConnected([blender], servers: registry.servers).isEmpty)

        let npx = root.appendingPathComponent("npx-cli.js")
        try Data().write(to: npx)
        let files = MCPReadyEntry(id: "filesystem", name: "Files", command: "node",
            arguments: [npx.path] + MCPReadySetup.folders.packageArguments, note: "", readySetup: .folders)
        try await registry.save(name: "Renamed Files", command: custom.path, arguments: files.arguments + [root.path],
            environment: [:], path: root.path, readySetup: .folders)
        XCTAssertTrue(MCPReadyEntry.notConnected([files], servers: registry.servers).isEmpty)
    }

    func testOneToolNeedsReviewAndTheDisclosureCanBeReopened() async throws {
        let root = try folder(); defer { try? FileManager.default.removeItem(at: root) }
        let (registry, server) = try await registry(tools: [tool("read_scene", readOnly: true)], root: root)
        let prepared = try await registry.validated(server)
        try prepared.observeTools?([tool("read_scene", readOnly: true), tool("render", readOnly: false)])
        let control = MCPPermissionControl(registry: registry, serverID: server.id)
        XCTAssertEqual(control.reviewHint, "1 tool needs review after the server was updated. Total tools: 2.")
        let host = NSHostingView(rootView: MCPSettingsView(registry: registry, readyEntries: []))
        let window = N30OffscreenWindow.make(width: 620, height: 720, dark: false)
        window.contentView = host
        host.frame = NSRect(x: 0, y: 0, width: 620, height: 720)
        let route = server.routeName
        let toolID = "mcp.tool.\(route).render"
        func diagnostic() -> String {
            N30Accessibility.elements(in: host).map { "\($0.identifier)=\($0.label ?? "-")" }.joined(separator: ", ")
        }
        func settle(_ shown: Bool) async throws {
            for _ in 0..<25 {
                host.layoutSubtreeIfNeeded()
                if (ApprovalSheetTests.accessibilityElement(toolID, in: host) != nil) == shown { return }
                try await Task.sleep(for: .milliseconds(20))
            }
        }
        try await N30Accessibility.withTree {
            window.orderFront(nil)
            defer { window.orderOut(nil); window.contentView = nil; window.close() }
            try await Task.sleep(for: .milliseconds(200))
            XCTAssertNil(ApprovalSheetTests.accessibilityElement(toolID, in: host))
            try ApprovalSheetTests.activate("mcp.review.\(route)", in: host)
            try await settle(true)
            XCTAssertNotNil(ApprovalSheetTests.accessibilityElement(toolID, in: host), "first Review tools activation: \(diagnostic())")
            try ApprovalSheetTests.activate("mcp.toolList.\(route)", in: host)
            try await settle(false)
            XCTAssertNil(ApprovalSheetTests.accessibilityElement(toolID, in: host), "user collapsed the list")
            try ApprovalSheetTests.activate("mcp.review.\(route)", in: host)
            try await settle(true)
            XCTAssertNotNil(ApprovalSheetTests.accessibilityElement(toolID, in: host), "Review tools can reopen the disclosure: \(diagnostic())")
        }
    }

    // MARK: Captures

    private static var captureFolder: URL {
        URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent(".local/verification/r2/permission", isDirectory: true)
    }

    private func capture<V: View>(_ name: String, width: CGFloat, dark: Bool,
                                  revealingTools route: String? = nil, _ view: V) async throws {
        let host = NSHostingView(rootView: AnyView(view.frame(width: width).environment(\.colorScheme, dark ? .dark : .light)))
        host.appearance = NSAppearance(named: dark ? .darkAqua : .aqua)
        let window = N30OffscreenWindow.make(width: width, height: 400, dark: dark)
        window.contentView = host
        window.orderFront(nil)
        defer { window.orderOut(nil); window.contentView = nil; window.close() }
        try await Task.sleep(for: .milliseconds(250))
        if let route {
            try await N30Accessibility.withTree {
                host.layoutSubtreeIfNeeded()
                try await Task.sleep(for: .milliseconds(100))
                try ApprovalSheetTests.activate("mcp.review.\(route)", in: host)
                try await Task.sleep(for: .milliseconds(200))
                XCTAssertTrue(N30Accessibility.identifiers(in: host).contains { $0.hasPrefix("mcp.tool.\(route).") })
            }
        }
        host.layoutSubtreeIfNeeded()
        let height = max(40, ceil(host.fittingSize.height))
        window.setContentSize(NSSize(width: width, height: height))
        host.setFrameSize(NSSize(width: width, height: height))
        try await Task.sleep(for: .milliseconds(150))
        host.layoutSubtreeIfNeeded()
        let bitmap = try XCTUnwrap(host.bitmapImageRepForCachingDisplay(in: host.bounds))
        host.cacheDisplay(in: host.bounds, to: bitmap)
        try FileManager.default.createDirectory(at: Self.captureFolder, withIntermediateDirectories: true)
        try XCTUnwrap(bitmap.representation(using: .png, properties: [:]))
            .write(to: Self.captureFolder.appendingPathComponent("\(name)-\(dark ? "dark" : "light").png"))
    }

    func testCaptures() async throws {
        let root = try folder(); defer { try? FileManager.default.removeItem(at: root) }
        let (registry, server) = try await registry(tools: [tool("get_scene_info", readOnly: true),
            tool("execute_blender_code", readOnly: false), tool("mystery", readOnly: nil)], root: root)
        let named = try XCTUnwrap(registry.alwaysAllowConfirmation(for: server))
        let other = try folder(); defer { try? FileManager.default.removeItem(at: other) }
        let (unknownRegistry, unknownServer) = try await self.registry(tools: [tool("a", readOnly: nil), tool("b", readOnly: nil)], root: other)
        let unknown = try XCTUnwrap(unknownRegistry.alwaysAllowConfirmation(for: unknownServer))
        let home = NSHomeDirectory()
        func offer(_ confirmation: MCPAlwaysAllowConfirmation) -> MCPAlwaysAllowOffer { MCPAlwaysAllowOffer(confirmation: confirmation) { false } }
        let launch = request(.mcpLaunch(server: "Blender", command: [home + "/.local/bin/uv", "tool", "run", "--python", "3.11", "mcp-for-blender==2.3.1"]),
            title: "Launch MCP server?", detail: "Server: Blender\nExecutable: x\nArguments: \n\n"
                + String(localized: "The server runs with your Mac user permissions. LLMmini supplies a private working folder when no project is selected. This approval applies to this launch only."),
            offer: offer(named), grant: {})
        let call = request(.mcpTool(server: "Blender", tool: "execute_blender_code", title: "Execute Blender Code",
            arguments: ["code": .string(ApprovalPresentationTests.blenderScript)]), offer: offer(named), grant: {})
        let long = request(.mcpTool(server: "Blender", tool: "execute_blender_code", title: "Execute Blender Code",
            arguments: ["code": .string(Self.script), "user_prompt": .string("Build a castle")]), offer: offer(named), grant: {})
        // A row that fell back by itself, and one whose tools need review.
        let fallback = MCPPermissionControl(registry: registry, serverID: server.id)
        fallback.choose(.alwaysAllow); fallback.confirm()
        let current = try XCTUnwrap(registry.servers.first)
        try registry.setToolEnabled(false, name: "get_scene_info", scope: current.routeName,
                                    pin: try XCTUnwrap(registry.toolCatalog(scope: current.routeName)).pin)
        fallback.refresh()
        let reviewRoot = try folder(); defer { try? FileManager.default.removeItem(at: reviewRoot) }
        let reviewRegistry = MCPAppRegistry(storage: reviewRoot.appendingPathComponent("registry.json"), secrets: MCPTestSecrets())
        try await reviewRegistry.save(name: "DaVinci Resolve Studio", command: try executable(reviewRoot).path, arguments: [],
                                      environment: [:], path: "/usr/bin:/bin")
        let reviewed = try XCTUnwrap(reviewRegistry.servers.first)
        let prepared = try await reviewRegistry.validated(reviewed)
        try prepared.observeTools?((1...5).map { tool("tool_\($0)", readOnly: true) })
        try prepared.observeTools?((1...18).map { tool("tool_\($0)", readOnly: $0 % 2 == 0) })
        let review = MCPPermissionControl(registry: reviewRegistry, serverID: reviewed.id)
        let ready = [MCPReadyEntry(id: "blender", name: "Blender", command: "uv", arguments: current.arguments,
                                  note: "Connected already", validatedExecutable: current.command),
                     MCPReadyEntry(id: "memory", name: "Memory", command: "node", arguments: ["npx"], note: "2.0.1 · Node ≥24")]
        let manyArguments = Dictionary(uniqueKeysWithValues: (1...14).map { index in
            ("field_\(index)", JSONValue.string("Value \(index)"))
        })
        let many = request(.mcpTool(server: "Notes", tool: "create", title: "Create note", arguments: manyArguments))
        for dark in [false, true] {
            let width = ApprovalMetrics.sheetWidth
            func sheet(_ request: ApprovalRequest, menu: Bool = false, confirming: MCPAlwaysAllowConfirmation? = nil, stale: Bool = false) -> some View {
                ApprovalSheet(request: request, onResolve: { _, _ in }, onDecline: { _ in }, onPause: { false },
                              startsWithMenu: menu, startsConfirming: confirming, startsStale: stale)
            }
            try await capture("01-launch", width: width, dark: dark, sheet(launch))
            try await capture("02-tool-call", width: width, dark: dark, sheet(call))
            try await capture("03-long-code", width: width, dark: dark, sheet(long))
            try await capture("04-confirm-named", width: width, dark: dark, sheet(call, confirming: named))
            try await capture("05-confirm-unknown", width: width, dark: dark, sheet(call, confirming: unknown))
            try await capture("06-launch-menu", width: 300, dark: dark,
                ApprovalMenuList(items: ApprovalMenuItem.items(chatGrant: true, instruct: true, pause: true)) { _ in }
                    .background(ApprovalPalette.sheet))
            try await capture("07-stale", width: width, dark: dark, sheet(call, stale: true))
            try await capture("08-settings-row", width: 620, dark: dark,
                MCPSettingsView(registry: registry, readyEntries: []).padding(12).background(LLMiniUI.surfaceBase))
            try await capture("09-permission-menu", width: 380, dark: dark,
                MCPPermissionMenuList(selected: .askEveryTime) { _ in }.background(ApprovalPalette.sheet))
            try await capture("10-settings-confirm", width: 420, dark: dark,
                MCPAlwaysAllowConfirmView(confirmation: named, confirm: {}, cancel: {}).background(ApprovalPalette.sheet))
            try await capture("11-row-fallback", width: 560, dark: dark,
                MCPPermissionRow(control: fallback, openTools: {}).padding(16).background(LLMiniUI.field))
            try await capture("12-review-hint", width: 560, dark: dark,
                MCPPermissionRow(control: review, openTools: {}).padding(16).background(LLMiniUI.field))
            try await capture("13-ready-to-connect", width: 620, dark: dark,
                MCPSettingsView(registry: registry, readyEntries: ready).padding(12).background(LLMiniUI.surfaceBase))
            try await capture("14-many-arguments", width: width, dark: dark, sheet(many))
            try await capture("15-all-arguments", width: width, dark: dark,
                ApprovalSheet(request: many, onResolve: { _, _ in }, startsUnfolded: true))
            try await capture("16-review-tools-open", width: 620, dark: dark, revealingTools: reviewed.routeName,
                MCPSettingsView(registry: reviewRegistry, readyEntries: []).padding(12).background(LLMiniUI.surfaceBase))
        }
    }
}
