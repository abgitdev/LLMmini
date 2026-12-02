import AppKit
import SwiftUI
import XCTest
@testable import LLMini

private final class ImportTestSecrets: MCPSecretStore, @unchecked Sendable {
    private let lock = NSLock()
    private var values: [String: Data] = [:]
    func read(account: String) throws -> Data? { lock.withLock { values[account] } }
    func write(_ data: Data?, account: String) throws { lock.withLock { values[account] = data } }
}

/// Adding an MCP server by pasting what its README gives: a command line, a
/// CLI's own `mcp add` line or a JSON configuration.
@MainActor
final class MCPServerImportTests: XCTestCase {
    private typealias Import = MCPServerImport
    private typealias Variable = MCPServerImport.Variable

    private func parsed(_ text: String, file: StaticString = #filePath, line: UInt = #line) throws -> Import {
        switch Import.parse(text) {
        case .success(let value): return value
        case .failure(let failure):
            XCTFail("\(failure) for \(text)", file: file, line: line)
            throw failure
        }
    }

    private func failure(_ text: String) -> Import.Failure? {
        if case .failure(let failure) = Import.parse(text) { return failure }
        return nil
    }

    // MARK: Command lines

    func testCommandLinesSplitLikeAShellWithoutExpansion() throws {
        let files = try parsed("npx -y @modelcontextprotocol/server-filesystem /Users/example/Documents")
        XCTAssertNil(files.name)
        XCTAssertEqual(files.suggestedName, "server-filesystem")
        XCTAssertEqual(files.command, "npx")
        XCTAssertEqual(files.arguments, ["-y", "@modelcontextprotocol/server-filesystem", "/Users/example/Documents"])
        XCTAssertEqual(files.environment, [])
        XCTAssertEqual(files.otherServers, 0)

        let git = try parsed("uvx mcp-server-git --repository /path/to/repo")
        XCTAssertEqual(git.suggestedName, "mcp-server-git")
        XCTAssertEqual(git.command, "uvx")
        XCTAssertEqual(git.arguments, ["mcp-server-git", "--repository", "/path/to/repo"])

        let script = try parsed(#"python3 /path/server.py --flag "two words""#)
        XCTAssertEqual(script.suggestedName, "server")
        XCTAssertEqual(script.command, "python3")
        XCTAssertEqual(script.arguments, ["/path/server.py", "--flag", "two words"])

        let literal = try parsed("node ~/server.js $HOME *.txt")
        XCTAssertEqual(literal.arguments, ["~/server.js", "$HOME", "*.txt"], "No expansion of ~, $VAR or globs")

        let continued = try parsed("npx -y \\\n  @modelcontextprotocol/server-memory")
        XCTAssertEqual(continued.arguments, ["-y", "@modelcontextprotocol/server-memory"])
    }

    func testQuotingKeepsEveryArgumentsExactBytes() throws {
        let quoted = try parsed(#"run 'single' a\ b "" "x\"y" 'it'\''s' "keep\n" "  spaced  ""#)
        XCTAssertEqual(quoted.command, "run")
        XCTAssertEqual(quoted.arguments, ["single", "a b", "", "x\"y", "it's", "keep\\n", "  spaced  "])
        for text in [#"npx "unbalanced"#, "npx 'unbalanced", "npx trailing\\", "npx pkg | tee log", "npx pkg; rm x", "npx pkg > out"] {
            XCTAssertEqual(failure(text), .unreadable, text)
        }
        XCTAssertEqual(failure("npx \"two\nlines\""), .multilineArgument)
    }

    func testLeadingAssignmentsBecomeEnvironmentVariables() throws {
        let value = try parsed("API_KEY=abc DEBUG='1 2' npx -y pkg")
        XCTAssertEqual(value.environment, [Variable(name: "API_KEY", value: "abc"), Variable(name: "DEBUG", value: "1 2")])
        XCTAssertEqual(value.command, "npx")
        XCTAssertEqual(value.arguments, ["-y", "pkg"])
        XCTAssertEqual(try parsed("npx pkg KEY=value").arguments, ["pkg", "KEY=value"], "Only leading words are assignments")
        XCTAssertEqual(failure("1BAD=x npx pkg"), .invalidVariable("1BAD"))
        XCTAssertEqual(failure("BAD-NAME=x npx pkg"), .invalidVariable("BAD-NAME"))
        XCTAssertEqual(failure("API_KEY=abc"), .unreadable, "Assignments without a command")
    }

    func testDerivedNamesComeFromThePackageOrScript() throws {
        XCTAssertEqual(try parsed("npx -y @scope/pkg@1.2.3").suggestedName, "pkg")
        XCTAssertEqual(try parsed("uv tool run --python 3.11 blender-mcp==1.9.1").suggestedName, "blender-mcp")
        XCTAssertEqual(try parsed("uvx --from git+https://example.com/tools.git mcp-thing").suggestedName, "mcp-thing")
        XCTAssertEqual(try parsed("/opt/tools/my-server --stdio").suggestedName, "my-server")
        XCTAssertEqual(try parsed("node build/index.js").suggestedName, "index")
        XCTAssertFalse(try parsed("npx -y").suggestedName.isEmpty)
    }

    // MARK: CLI add commands

    func testClaudeAndCodexAddCommandsCarryNameAndEnvironment() throws {
        let claude = try parsed("claude mcp add files -e API_KEY=abc -- npx -y @modelcontextprotocol/server-filesystem /Users/example/Documents")
        XCTAssertEqual(claude.name, "files")
        XCTAssertEqual(claude.environment, [Variable(name: "API_KEY", value: "abc")])
        XCTAssertEqual(claude.command, "npx")
        XCTAssertEqual(claude.arguments, ["-y", "@modelcontextprotocol/server-filesystem", "/Users/example/Documents"])

        let before = try parsed("claude mcp add -e A=1 --env B=2 -s user files -- npx pkg --flag")
        XCTAssertEqual(before.name, "files")
        XCTAssertEqual(before.environment, [Variable(name: "A", value: "1"), Variable(name: "B", value: "2")])
        XCTAssertEqual(before.command, "npx")
        XCTAssertEqual(before.arguments, ["pkg", "--flag"])

        let codex = try parsed("codex mcp add docs --env TOKEN=x -- uvx mcp-docs --port 1")
        XCTAssertEqual(codex.name, "docs")
        XCTAssertEqual(codex.environment, [Variable(name: "TOKEN", value: "x")])
        XCTAssertEqual(codex.command, "uvx")
        XCTAssertEqual(codex.arguments, ["mcp-docs", "--port", "1"])

        let codexBefore = try parsed("codex mcp add --env A=1 docs -- uvx mcp-docs")
        XCTAssertEqual(codexBefore.name, "docs")
        XCTAssertEqual(codexBefore.environment, [Variable(name: "A", value: "1")])

        let json = try parsed(#"claude mcp add-json weather '{"command":"npx","args":["-y","weather-mcp"]}'"#)
        XCTAssertEqual(json.name, "weather")
        XCTAssertEqual(json.command, "npx")
        XCTAssertEqual(json.arguments, ["-y", "weather-mcp"])
    }

    func testCLIRemoteAndMalformedAddCommandsAreRefused() {
        XCTAssertEqual(failure("claude mcp add --transport http sentry https://example.com/mcp"), .remote)
        XCTAssertEqual(failure("claude mcp add -t sse events https://example.com/sse"), .remote)
        XCTAssertEqual(failure("claude mcp add remote https://example.com/mcp"), .remote)
        XCTAssertEqual(failure("codex mcp add docs --url https://example.com/mcp"), .remote)
        XCTAssertEqual(failure("claude mcp add x -e 9X=1 -- npx pkg"), .invalidVariable("9X"))
        XCTAssertEqual(failure("claude mcp add -- npx pkg"), .unreadable, "No name")
        XCTAssertEqual(failure("claude mcp add files --"), .unreadable, "No command")
        XCTAssertEqual(Import.Failure.remote.message,
            String(localized: "Remote HTTP / SSE is not supported by the current runtime."))
    }

    // MARK: JSON

    func testJSONConfigurationsInEveryCommonShape() throws {
        let both = try parsed("""
        {"mcpServers": {
          "zeta": {"command": "npx", "args": ["-y", "@modelcontextprotocol/server-memory"], "env": {"MEMORY_FILE_PATH": "/tmp/m.jsonl", "A": "1"}},
          "alpha": {"command": "uvx", "args": ["mcp-server-git"]}
        }}
        """)
        XCTAssertEqual(both.name, "zeta", "The first server in the text's own order")
        XCTAssertEqual(both.command, "npx")
        XCTAssertEqual(both.arguments, ["-y", "@modelcontextprotocol/server-memory"])
        XCTAssertEqual(both.environment, [Variable(name: "MEMORY_FILE_PATH", value: "/tmp/m.jsonl"), Variable(name: "A", value: "1")])
        XCTAssertEqual(both.otherServers, 1)
        XCTAssertTrue(both.summary.contains("zeta"), both.summary)
        XCTAssertTrue(both.summary.contains("1"), both.summary)

        let servers = try parsed(#"{"servers": {"git": {"type": "stdio", "command": "uvx", "args": ["mcp-server-git"]}}}"#)
        XCTAssertEqual(servers.name, "git"); XCTAssertEqual(servers.command, "uvx")
        XCTAssertEqual(servers.otherServers, 0)

        let map = try parsed(#"{"files": {"command": "npx"}}"#)
        XCTAssertEqual(map.name, "files"); XCTAssertEqual(map.command, "npx"); XCTAssertEqual(map.arguments, [])
        XCTAssertEqual(map.environment, [])

        let object = try parsed(#"{"command": "python3", "args": ["/path/server.py", "two words"], "env": {"K": "v"}}"#)
        XCTAssertNil(object.name)
        XCTAssertEqual(object.suggestedName, "server")
        XCTAssertEqual(object.arguments, ["/path/server.py", "two words"])
        XCTAssertEqual(object.environment, [Variable(name: "K", value: "v")])
        XCTAssertFalse(object.summary.isEmpty)
    }

    func testUnreadableAndRemoteJSONIsRefused() {
        XCTAssertEqual(failure(#"{"mcpServers": {"x": {"args": ["a"]}}}"#), .unreadable, "Missing command")
        XCTAssertEqual(failure(#"{"mcpServers": {}}"#), .unreadable)
        XCTAssertEqual(failure(#"{"command": 5}"#), .unreadable)
        XCTAssertEqual(failure(#"{"command": "npx", "args": ["a", 1]}"#), .unreadable, "No silent conversion")
        XCTAssertEqual(failure(#"{"command": "npx", "args": "a"}"#), .unreadable)
        XCTAssertEqual(failure(#"{"command": "npx", "env": {"A": 1}}"#), .unreadable)
        XCTAssertEqual(failure(#"{"command": "npx", "env": {"bad name": "1"}}"#), .invalidVariable("bad name"))
        XCTAssertEqual(failure(#"{"command": "npx", "args": ["a\nb"]}"#), .multilineArgument)
        XCTAssertEqual(failure(#"{"mcpServers": {"r": {"url": "https://example.com/mcp"}}}"#), .remote)
        XCTAssertEqual(failure(#"{"r": {"type": "sse", "url": "https://example.com/sse"}}"#), .remote)
        XCTAssertEqual(failure(#"{"type": "http", "url": "https://example.com/mcp"}"#), .remote)
        XCTAssertEqual(failure(#"{"mcpServers": {"x": {"command": "npx"}} "#), .unreadable, "Unbalanced JSON")
    }

    func testTextThatIsNeitherOrTooLongIsRefused() {
        for text in ["", "   \n ", "{ broken", "[1, 2]"] {
            XCTAssertEqual(failure(text), .unreadable, text)
        }
        XCTAssertEqual(failure("npx " + String(repeating: "a", count: Import.maximumBytes)), .unreadable)
        XCTAssertEqual(Import.maximumBytes, 64 * 1024)
        for value in [Import.Failure.unreadable, .remote, .invalidVariable("1BAD"), .multilineArgument] {
            XCTAssertFalse(value.message.isEmpty, "\(value)")
        }
        XCTAssertTrue(Import.Failure.invalidVariable("1BAD").message.contains("1BAD"))
    }
}

// MARK: The real editor, hosted off-screen

extension MCPServerImportTests {
    @MainActor
    private struct Hosted {
        let host: NSView
        /// SwiftUI's accessibility nodes answer through selectors, not always the protocol.
        static func call(_ object: NSObject, _ name: String) -> Any? {
            let selector = NSSelectorFromString(name)
            return object.responds(to: selector) ? object.perform(selector)?.takeUnretainedValue() : nil
        }
        func objects(_ identifier: String) -> [NSObject] {
            var pending: [Any] = [host], seen = Set<ObjectIdentifier>(), found: [NSObject] = [], visited = 0
            while let next = pending.popLast(), visited < 20_000 {
                guard let object = next as? NSObject, seen.insert(ObjectIdentifier(object)).inserted else { continue }
                visited += 1
                if Self.call(object, "accessibilityIdentifier") as? String == identifier { found.append(object) }
                pending += (Self.call(object, "accessibilityChildren") as? [Any] ?? []).reversed()
                if let view = object as? NSView { pending += view.subviews.reversed() }
            }
            return found
        }
        func element(_ identifier: String) -> NSObject? { objects(identifier).first }
        func values(_ identifier: String) -> [String] {
            objects(identifier).compactMap { Self.call($0, "accessibilityValue") as? String }
        }
        func value(_ identifier: String) -> String? { values(identifier).first }
        /// Every accessibility label and value under the host.
        func allText() -> [String] {
            var pending: [Any] = [host], seen = Set<ObjectIdentifier>(), text: [String] = [], visited = 0
            while let next = pending.popLast(), visited < 20_000 {
                guard let object = next as? NSObject, seen.insert(ObjectIdentifier(object)).inserted else { continue }
                visited += 1
                for name in ["accessibilityLabel", "accessibilityValue", "accessibilityTitle"] {
                    if let value = Self.call(object, name) as? String, !value.isEmpty { text.append(value) }
                }
                pending += (Self.call(object, "accessibilityChildren") as? [Any] ?? []).reversed()
                if let view = object as? NSView { pending += view.subviews.reversed() }
            }
            return text
        }
        func label(_ identifier: String) -> String? {
            element(identifier).flatMap { Self.call($0, "accessibilityLabel") as? String }
        }
        /// Static text answers with its value; a control with its label.
        func text(_ identifier: String) -> String? {
            element(identifier).flatMap { (Self.call($0, "accessibilityLabel") ?? Self.call($0, "accessibilityValue")) as? String }
        }
        func press(_ identifier: String, file: StaticString = #filePath, line: UInt = #line) throws {
            let object = try XCTUnwrap(element(identifier), identifier, file: file, line: line)
            // SwiftUI may answer false after running the action. The answer is a
            // BOOL, never an object.
            if let modern = object as? NSAccessibilityProtocol { _ = modern.accessibilityPerformPress(); return }
            let selector = NSSelectorFromString("accessibilityPerformPress")
            guard object.responds(to: selector), let implementation = object.method(for: selector) else {
                return XCTFail("\(identifier) cannot be pressed", file: file, line: line)
            }
            typealias Press = @convention(c) (AnyObject, Selector) -> Bool
            _ = unsafeBitCast(implementation, to: Press.self)(object, selector)
        }
        func settle(until condition: () -> Bool = { true }) async throws {
            for _ in 0..<100 {
                host.layoutSubtreeIfNeeded()
                if condition() { return }
                try await Task.sleep(for: .milliseconds(20))
            }
        }
        func png() throws -> Data {
            host.layoutSubtreeIfNeeded()
            let bitmap = try XCTUnwrap(host.bitmapImageRepForCachingDisplay(in: host.bounds))
            host.cacheDisplay(in: host.bounds, to: bitmap)
            return try XCTUnwrap(bitmap.representation(using: .png, properties: [:]))
        }
    }

    private func hosted<V: View>(_ view: V, width: CGFloat? = nil, dark: Bool = false,
                                 _ body: (Hosted) async throws -> Void) async throws {
        let scheme: ColorScheme = dark ? .dark : .light
        let host = NSHostingView(rootView: AnyView(view.environment(\.colorScheme, scheme)))
        var size = host.fittingSize
        if let width { size.width = width }
        let window = N30OffscreenWindow.make(width: size.width, height: size.height, dark: dark)
        window.contentView = host
        host.frame = CGRect(origin: .zero, size: size)
        try await N30Accessibility.withTree {
            window.orderFrontRegardless()
            defer { window.orderOut(nil); window.contentView = nil; window.close() }
            let hosted = Hosted(host: host)
            try await hosted.settle(until: { !hosted.objects("mcp.editor.name").isEmpty || !hosted.objects("agent-tool-disclosure").isEmpty
                || !hosted.objects("settings.mcp").isEmpty })
            try await body(hosted)
        }
    }

    private func editor(_ registry: MCPAppRegistry, _ request: MCPEditRequest = MCPEditRequest(), pasted: String) -> MCPServerEditor {
        MCPServerEditor(registry: registry, request: request, pasted: pasted)
    }

    func testEditorPasteControlExistsAndAnEmptyFieldChangesNothing() async throws {
        let registry = MCPAppRegistry(secrets: ImportTestSecrets())
        let request = MCPEditRequest(name: "Keep", command: "keep-command", arguments: ["--a"])
        try await hosted(editor(registry, request, pasted: "  ")) { ui in
            XCTAssertNotNil(ui.element("mcp.editor.paste"), "The paste field")
            XCTAssertNotNil(ui.element("mcp.editor.paste.fill"), "The Fill in button")
            try ui.press("mcp.editor.paste.fill")
            try await ui.settle()
            XCTAssertEqual(ui.value("mcp.editor.name"), "Keep")
            XCTAssertEqual(ui.value("mcp.editor.command"), "keep-command")
            XCTAssertEqual(ui.value("mcp.editor.arguments"), "--a")
            XCTAssertNil(ui.element("mcp.editor.paste.status"), "An empty field reports nothing")
        }
    }

    func testEditorPasteFillsEveryFieldAndSavesNothing() async throws {
        let registry = MCPAppRegistry(secrets: ImportTestSecrets())
        let text = #"API_KEY=abc npx -y @modelcontextprotocol/server-filesystem "/Users/example/My Documents""#
        try await hosted(editor(registry, pasted: text)) { ui in
            try ui.press("mcp.editor.paste.fill")
            try await ui.settle(until: { ui.value("mcp.editor.command") == "npx" })
            XCTAssertEqual(ui.value("mcp.editor.name"), "server-filesystem")
            XCTAssertEqual(ui.value("mcp.editor.command"), "npx")
            XCTAssertEqual(ui.value("mcp.editor.arguments"), "-y\n@modelcontextprotocol/server-filesystem\n/Users/example/My Documents")
            XCTAssertEqual(ui.values("mcp.environment.name"), ["API_KEY"])
            let secret = try XCTUnwrap(ui.element("mcp.environment.secret"))
            XCTAssertEqual((Hosted.call(secret, "accessibilityValue") as? NSNumber)?.intValue, 1, "Pasted variables are Secret rows")
            let status = try XCTUnwrap(ui.text("mcp.editor.paste.status"))
            XCTAssertTrue(status.contains("server-filesystem"), status)
        }
        XCTAssertTrue(registry.servers.isEmpty, "Nothing is saved until Save")
    }

    func testEditorKeepsATypedNameUnlessThePasteCarriesOne() async throws {
        let registry = MCPAppRegistry(secrets: ImportTestSecrets())
        try await hosted(editor(registry, MCPEditRequest(name: "My files"), pasted: "uvx mcp-server-git")) { ui in
            try ui.press("mcp.editor.paste.fill")
            try await ui.settle(until: { ui.value("mcp.editor.command") == "uvx" })
            XCTAssertEqual(ui.value("mcp.editor.command"), "uvx")
            XCTAssertEqual(ui.value("mcp.editor.name"), "My files")
        }
        let json = #"{"mcpServers": {"docs": {"command": "uvx", "args": ["mcp-docs"]}, "other": {"command": "x"}}}"#
        try await hosted(editor(registry, MCPEditRequest(name: "My files"), pasted: json)) { ui in
            try ui.press("mcp.editor.paste.fill")
            try await ui.settle(until: { ui.value("mcp.editor.command") == "uvx" })
            XCTAssertEqual(ui.value("mcp.editor.name"), "docs")
            XCTAssertEqual(ui.value("mcp.editor.arguments"), "mcp-docs")
            let status = try XCTUnwrap(ui.text("mcp.editor.paste.status"))
            XCTAssertTrue(status.contains("1"), status)
        }
        XCTAssertTrue(registry.servers.isEmpty)
    }

    func testEditorUnreadablePasteChangesNoFieldAndShowsTheReason() async throws {
        let registry = MCPAppRegistry(secrets: ImportTestSecrets())
        let request = MCPEditRequest(name: "Keep", command: "keep-command", arguments: ["--a"], environment: ["OLD": "1"])
        for (text, reason) in [(#"npx "unbalanced"#, MCPServerImport.Failure.unreadable),
                               ("claude mcp add --transport http r https://example.com/mcp", .remote),
                               ("1BAD=x npx pkg", .invalidVariable("1BAD"))] {
            try await hosted(editor(registry, request, pasted: text)) { ui in
                try ui.press("mcp.editor.paste.fill")
                try await ui.settle(until: { ui.element("mcp.editor.paste.status") != nil })
                XCTAssertEqual(ui.text("mcp.editor.paste.status"), reason.message, text)
                XCTAssertEqual(ui.value("mcp.editor.name"), "Keep")
                XCTAssertEqual(ui.value("mcp.editor.command"), "keep-command")
                XCTAssertEqual(ui.value("mcp.editor.arguments"), "--a")
                XCTAssertEqual(ui.values("mcp.environment.name"), ["OLD"])
            }
        }
        XCTAssertTrue(registry.servers.isEmpty)
    }

    func testEditorCapturesEmptyFilledAndUnreadableInLightAndDark() async throws {
        let registry = MCPAppRegistry(secrets: ImportTestSecrets())
        let output = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent(".local/verification/m2")
        try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
        let cases = [("empty", ""),
                     ("filled", #"claude mcp add files -e API_KEY=abc -- npx -y @modelcontextprotocol/server-filesystem /Users/example/Documents"#),
                     ("unreadable", #"npx "unbalanced"#)]
        for dark in [false, true] {
            for (name, text) in cases {
                try await hosted(editor(registry, pasted: text), dark: dark) { ui in
                    XCTAssertNotNil(ui.element("mcp.editor.paste"))
                    if !text.isEmpty {
                        try ui.press("mcp.editor.paste.fill")
                        try await ui.settle(until: { ui.element("mcp.editor.paste.status") != nil })
                        XCTAssertNotNil(ui.element("mcp.editor.paste.status"), name)
                    }
                    try await Task.sleep(for: .milliseconds(200))
                    let data = try ui.png()
                    XCTAssertGreaterThan(data.count, 1024)
                    try data.write(to: output.appendingPathComponent("editor-\(name)-\(dark ? "dark" : "light").png"))
                }
            }
        }
        XCTAssertTrue(registry.servers.isEmpty)
    }

    // MARK: Finished tool cards name the tool

    func testFinishedMCPToolCardIsTitledWithServerAndToolName() async throws {
        let route = "app_" + UUID().uuidString.replacingOccurrences(of: "-", with: "").lowercased()
        let name = MCPToolProvider.exposedName(serverName: route, originalName: "get_secret_word")
        MCPToolLabels.shared.register(server: route, displayName: "Live test", tools: ["get_secret_word"])
        defer { MCPToolLabels.shared.remove(server: route) }
        let tool = StoredMessage(role: "tool", content: "The word is lantern")
        tool.toolName = name; tool.toolSummary = route
        tool.toolOutcomeKindStorage = AgentRuntime.ToolOutcomeKind.succeeded.rawValue
        try await hosted(MessageView(message: tool).frame(width: 640).background(LLMiniUI.canvas), width: 640) { ui in
            let collapsed = try XCTUnwrap(ui.label("agent-tool-disclosure"))
            XCTAssertTrue(collapsed.contains("Live test · Get Secret Word"), "Collapsed row: \(collapsed)")
            try ui.press("agent-tool-disclosure")
            try await ui.settle(until: { ui.element("agent-tool-detail-viewport") != nil })
            XCTAssertNotNil(ui.element("agent-tool-detail-viewport"))
            let opened = try XCTUnwrap(ui.label("agent-tool-disclosure"))
            XCTAssertTrue(opened.contains("Live test · Get Secret Word"), "Opened card header: \(opened)")
        }
        XCTAssertEqual(tool.toolName, name, "Presentation only: the stored name keeps its bytes")
        XCTAssertEqual(tool.toolSummary, route)
        XCTAssertEqual(tool.content, "The word is lantern")
    }

    func testMCPToolCardWithoutAResolvableToolNameRendersAsToday() async throws {
        let tool = StoredMessage(role: "tool", content: "OK")
        tool.toolName = "mcp_h_" + String(repeating: "b", count: 64)
        tool.toolOutcomeKindStorage = AgentRuntime.ToolOutcomeKind.succeeded.rawValue
        try await hosted(MessageView(message: tool).frame(width: 640).background(LLMiniUI.canvas), width: 640) { ui in
            let title = try XCTUnwrap(ui.label("agent-tool-disclosure"))
            XCTAssertTrue(title.contains(String(localized: "MCP tool")), title)
            XCTAssertFalse(title.contains("·"), title)
        }
    }

    // MARK: Removal

    func testRemovalConfirmationNamesTheServer() async throws {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent(".local/verification/m2/fixtures/\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let command = root.appendingPathComponent("server")
        try Data("#!/bin/sh\nexit 0\n".utf8).write(to: command)
        try FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: command.path)
        let registry = MCPAppRegistry(secrets: ImportTestSecrets())
        try await registry.save(name: "Studio tools · 2", command: command.path, arguments: [], environment: [:], path: root.path)
        let server = try XCTUnwrap(registry.servers.first)
        XCTAssertEqual(MCPSettingsView.removalMessage(for: server), "Studio tools · 2", "The server's own name, verbatim")
    }
}


// MARK: A failed server's own output in Settings › MCP

extension MCPServerImportTests {
    private static let base = "MCP server unavailable: server closed stdout"
    private static let output = #"Traceback (most recent call last): File "/x/server.py", line 3, in <module> import foo ModuleNotFoundError: No module named 'foo'"#

    /// About 1.6 KB on one line, as the runtime hands it over: the end must stay visible.
    private static let longOutput = (1...24).map { "INFO starting worker \($0) of 24 with default settings;" }.joined(separator: " ")
        + " " + output

    func testFailureReasonSplitsAtTheFirstServerOutputMarker() {
        let with = MCPServerState.failure(Self.base + "\nServer output: " + Self.output)
        XCTAssertEqual(with.reason, Self.base); XCTAssertEqual(with.output, Self.output)
        let without = MCPServerState.failure(Self.base)
        XCTAssertEqual(without.reason, Self.base); XCTAssertNil(without.output)
        let twice = MCPServerState.failure("A\nServer output: first\nServer output: second")
        XCTAssertEqual(twice.reason, "A"); XCTAssertEqual(twice.output, "first\nServer output: second")
        let empty = MCPServerState.failure(Self.base + "\nServer output: ")
        XCTAssertEqual(empty.reason, Self.base); XCTAssertNil(empty.output, "An empty output is no output")
        XCTAssertEqual(MCPServerState.failed(Self.base).displayText, String(localized: "Failed: \(Self.base)"),
            "displayText for a reason without the marker is unchanged")
    }

    private func failedSettings(_ reason: String) async throws -> (MCPAppRegistry, MCPAppServer, URL) {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent(".local/verification/m2/fixtures/\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let command = root.appendingPathComponent("server")
        try Data("#!/bin/sh\nexit 0\n".utf8).write(to: command)
        try FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: command.path)
        let registry = MCPAppRegistry(secrets: ImportTestSecrets())
        try await registry.save(name: "Live test", command: command.path, arguments: ["server.py"], environment: [:], path: root.path)
        let server = try XCTUnwrap(registry.servers.first)
        await registry.reporter(server: server, lane: UUID())(server.routeName, .failed(reason))
        XCTAssertEqual(registry.states[server.routeName], .failed(reason))
        return (registry, server, root)
    }

    func testFailedServerRowShowsTheBaseReasonAndTheOutputAsItsOwnBlock() async throws {
        let (registry, server, root) = try await failedSettings(Self.base + "\nServer output: " + Self.longOutput)
        defer { try? FileManager.default.removeItem(at: root) }
        let output = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent(".local/verification/m2")
        for dark in [false, true] {
            try await hosted(MCPSettingsView(registry: registry, readyEntries: []).frame(width: 620)
                .background(LLMiniUI.surfaceBase), width: 620, dark: dark) { ui in
                let identifier = "mcp.server.output.\(server.routeName)"
                try await ui.settle(until: { ui.element(identifier) != nil })
                let text = ui.allText()
                XCTAssertTrue(text.contains(String(localized: "Failed: \(Self.base)")), "\(text)")
                XCTAssertFalse(text.contains { $0.hasPrefix(String(localized: "Failed: \(Self.base)")) && $0.contains("Server output") },
                    "The subtitle carries the base reason only")
                XCTAssertEqual(ui.value(identifier), Self.longOutput, "The block's value is the full output")
                try await Task.sleep(for: .milliseconds(200))
                let data = try ui.png()
                XCTAssertGreaterThan(data.count, 1024)
                try data.write(to: output.appendingPathComponent("row-failed-output-\(dark ? "dark" : "light").png"))
            }
        }
    }

    func testFailedServerRowWithoutOutputDrawsNoBlock() async throws {
        let (registry, server, root) = try await failedSettings(Self.base)
        defer { try? FileManager.default.removeItem(at: root) }
        try await hosted(MCPSettingsView(registry: registry, readyEntries: []).frame(width: 620)
            .background(LLMiniUI.surfaceBase), width: 620) { ui in
            try await ui.settle(until: { ui.allText().contains(String(localized: "Failed: \(Self.base)")) })
            XCTAssertTrue(ui.allText().contains(String(localized: "Failed: \(Self.base)")))
            XCTAssertNil(ui.element("mcp.server.output.\(server.routeName)"))
        }
    }
}
