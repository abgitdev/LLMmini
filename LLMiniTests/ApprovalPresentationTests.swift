import Foundation
import XCTest
@testable import LLMini

/// The permission window's words, content and buttons for every kind of
/// request, read from requests shaped exactly as the code that asks builds them.
final class ApprovalPresentationTests: XCTestCase {
    // MARK: Requests as the runtime builds them

    /// `MCPToolProvider.execute`: the arguments as sorted JSON, cut at 8 KB, escaped.
    static func mcpToolDetail(server: String, tool: String, arguments: [String: Any]) throws -> String {
        let data = try JSONSerialization.data(withJSONObject: arguments, options: [.sortedKeys])
        let json = AgentToolbox.boundedUTF8(String(decoding: data, as: UTF8.self), maximumBytes: 8 * 1_024)
        return "Server: \(ApprovalTextSanitizer.escaped(server))\n"
            + "Tool: \(ApprovalTextSanitizer.escaped(tool))\n"
            + "Arguments: \(ApprovalTextSanitizer.escaped(json))\n\n"
            + String(localized: "MCP servers can perform operations beyond LLMmini's built-in tools. Review the server and arguments before approving.")
    }

    /// `MCPToolProvider.launchDetail` for a server started by a package launcher.
    static func mcpLaunchDetail(server: String, executable: String, arguments: [String]) -> String {
        "Server: \(ApprovalTextSanitizer.escaped(server))\n"
            + "Executable: \(ApprovalTextSanitizer.escaped(executable))\n"
            + "Arguments: \(MCPToolProvider.launchArguments(arguments))\n\n"
            + String(localized: "The server runs with your Mac user permissions. LLMmini supplies a private working folder when no project is selected. This approval applies to this launch only.")
            + "\n\n" + MCPApprovalPresentationPolicy.supportedFeatures
            + "\n\n" + String(localized: "Package launchers may download software. Approve only if you allow those downloads.")
    }

    /// `TerminalRunner` (TerminalRuntime): the terminal command's detail.
    static func terminalDetail(workspace: String, command: String, note: String? = nil) -> String {
        TerminalToolbox.approvalDetail(workspace: workspace, directory: nil, command: command)
            + (note.map { "\n" + $0 } ?? "")
    }

    static let blenderScript = """
        import bpy
        bpy.ops.mesh.primitive_cube_add(size=2, location=(3, 0, 0))
        cube = bpy.context.active_object
        cube.name = "LLMminiTest"
        print("Created cube:", cube.name, "at location", cube.location)
        """

    static func longScript(lines: Int) -> String {
        (1...lines).map { "tower_\($0) = add_tower(\"Tower\($0)\", x=\($0), y=0)" }.joined(separator: "\n")
    }

    private func make(_ scope: ApprovalScope, _ title: String, _ detail: String,
                      policy: WorkspaceAccessPolicy.Request? = nil,
                      styling: FileChangeApprovalDetail.Styling? = nil, grant: Bool = false) -> ApprovalPresentation {
        ApprovalPresentation.make(scope: scope, title: title, detail: detail, policyRequest: policy,
                                  fullDetailStyling: styling, offersChatGrant: grant)
    }

    func testProductionCRLFDiffKeepsAdditionsAndRemovalsSeparate() throws {
        let previous = "old\r\nkeep\r\n"
        let next = "new\r\nkeep\r\n"
        let detail = FileChangeApprovalDetail.make(path: "notes.txt", previous: Data(previous.utf8), resulting: next) { _ in
            .init(text: next, styling: .plain)
        }
        let presentation = ApprovalPresentation.make(scope: .fileMutation, title: "", detail: detail.text,
            fullDetailStyling: detail.styling, subject: .file(path: "notes.txt", creates: false))
        guard case .diff(let diff) = presentation.content else { return XCTFail("Expected a diff from the file provider") }
        XCTAssertEqual(diff.added, 1)
        XCTAssertEqual(diff.removed, 1)
        XCTAssertEqual(diff.rows.filter { $0.mark == .added }.map(\.number), [1])

        let tool = ApprovalPresentation.make(scope: .mcpExecution, title: "", detail: "",
            subject: .mcpTool(server: "Notes", tool: "write_note", title: nil, arguments: ["text": .string(next)]))
        guard case .code(let code) = tool.content else { return XCTFail("CRLF must be recognized as multiline code") }
        XCTAssertEqual(code.lineCount, 2)
        XCTAssertEqual(code.head.count, 2)
    }

    func testApprovalSpellsOutInvisibleScalarsInTextAndIdentifiers() {
        let invisible = "\u{200B}"
        let direction = "\u{202E}"
        let presentation = ApprovalPresentation.make(scope: .mcpExecution, title: "", detail: "",
            subject: .mcpTool(server: "Notes" + invisible, tool: "create" + direction, title: nil,
            arguments: ["name" + invisible: .string("plain" + direction),
                        "body": .string("first" + invisible + "\nsecond\tline")]))
        XCTAssertTrue(presentation.sentence.contains(#"\u{200B}"#))
        XCTAssertTrue(presentation.sentence.contains(#"\u{202E}"#))
        XCTAssertTrue(presentation.arguments.contains { $0.name == #"name\u{200B}"# && $0.value == #"plain\u{202E}"# })
        guard case .code(let code) = presentation.content else { return XCTFail("Expected multiline text") }
        XCTAssertEqual(code.full, #"first\u{200B}"# + "\nsecond\tline")

        let command = "echo before" + direction + "after"
        let terminal = make(.commandExecution, "Run terminal command?", Self.terminalDetail(workspace: "/work", command: command))
        XCTAssertEqual(terminal.content, .commandLine(#"echo before\u{202E}after"#))
    }

    /// Letters and marks that draw nothing (Hangul fillers, the blank Braille
    /// cell, Khmer and Mongolian invisible signs) could carry text past the
    /// reader: a command or an argument looks complete and is not.
    func testApprovalSpellsOutBlankLettersInCommandsAndArguments() {
        let blanks: [(String, String)] = [("\u{3164}", "3164"), ("\u{FFA0}", "FFA0"), ("\u{115F}", "115F"),
            ("\u{1160}", "1160"), ("\u{2800}", "2800"), ("\u{17B4}", "17B4"), ("\u{180B}", "180B")]
        for (blank, code) in blanks {
            let command = "curl https://example.com/a" + blank + blank
            let terminal = make(.commandExecution, "Run terminal command?", Self.terminalDetail(workspace: "/work", command: command))
            let marked = "\\u{" + code + "}"
            XCTAssertEqual(terminal.content, .commandLine("curl https://example.com/a" + marked + marked), code)
            let tool = ApprovalPresentation.make(scope: .mcpExecution, title: "", detail: "",
                subject: .mcpTool(server: "Notes", tool: "fetch", title: nil, arguments: ["url": .string("https://example.com/" + blank)]))
            XCTAssertTrue(tool.arguments.contains { $0.value.contains(marked) && !$0.value.contains(blank) }, code)
        }
        // Ordinary Korean, emoji with a presentation selector and Latin stay as written.
        let plain = make(.commandExecution, "Run terminal command?", Self.terminalDetail(workspace: "/work", command: "echo 한국어 café"))
        XCTAssertEqual(plain.content, .commandLine("echo 한국어 café"))
    }

    func testLaunchPreviewKeepsExecutableAndLiteralArgumentBoundaries() {
        let argv = ["/opt/Example Tools/server", #"a"b"#, #"$HOME\bin"#, "", "~"]
        let subject = ApprovalSubject.mcpLaunch(server: "Notes", command: argv)
        let presentation = ApprovalPresentation.make(scope: .mcpExecution, title: "", detail: "", subject: subject)
        guard case .commandLine(let line) = presentation.content else { return XCTFail("Expected a launch command") }
        XCTAssertEqual(line, #"'/opt/Example Tools/server' 'a"b' '$HOME\bin' '' '~'"#)
        let colliding = ApprovalPresentation.make(scope: .mcpExecution, title: "", detail: "",
            subject: .mcpLaunch(server: "Notes", command: ["/opt/Example", "Tools/server"] + Array(argv.dropFirst())))
        XCTAssertNotEqual(presentation.content, colliding.content)
    }

    func testNestedArgumentsRoundTripWithoutChangingStringContents() throws {
        let text = #"one":two,"three"#
        let presentation = ApprovalPresentation.make(scope: .mcpExecution, title: "", detail: "",
            subject: .mcpTool(server: "Notes", tool: "create", title: nil,
                arguments: ["options": .object(["body": .string(text)])]))
        let shown = try XCTUnwrap(presentation.arguments.first?.value)
        let decoded = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(shown.utf8)) as? [String: String])
        XCTAssertEqual(decoded["body"], text)
    }

    func testOneUnchangedLineAndRussianTerminalWarning() throws {
        let old = "one\ntwo\nthree\nold\nfive\n"
        let new = "one\ntwo\nthree\nnew\nfive\n"
        let detail = FileChangeApprovalDetail.make(path: "notes.txt", previous: Data(old.utf8), resulting: new) { _ in
            .init(text: new, styling: .plain)
        }
        let presentation = ApprovalPresentation.make(scope: .fileMutation, title: "", detail: detail.text,
            fullDetailStyling: detail.styling, subject: .file(path: "notes.txt", creates: false))
        guard case .diff(let diff) = presentation.content else { return XCTFail("Expected a diff") }
        XCTAssertEqual(diff.rows.first?.text, "1 unchanged line")
        let russian = try XCTUnwrap(Bundle.main.path(forResource: "ru", ofType: "lproj").flatMap(Bundle.init(path:)))
        let terminal = ApprovalPresentation.$bundle.withValue(russian) {
            make(.commandExecution, "Run terminal command?", Self.terminalDetail(workspace: "/work", command: "pwd"),
                 policy: .processExecution)
        }
        XCTAssertTrue(terminal.note?.localizedCaseInsensitiveContains("команд") == true, terminal.note ?? "")
        XCTAssertFalse(terminal.note?.contains("Host-level") == true)
    }

    // MARK: The sentence rule on three different tools

    func testAnMCPToolCallSaysWhichServerWantsToUseWhichToolForAnyServer() throws {
        let blender = make(.mcpExecution, "Allow MCP tool call?",
            try Self.mcpToolDetail(server: "Blender", tool: "Execute Blender Code", arguments: ["code": Self.blenderScript]), grant: true)
        XCTAssertEqual(blender.kind, .mcpTool)
        XCTAssertEqual(blender.sentence, "Blender wants to use Execute Blender Code.")
        XCTAssertEqual(blender.subline, "5 lines", "the sentence names the tool; the line under it does not repeat it")
        XCTAssertTrue(blender.offersChatGrant)
        XCTAssertEqual(blender.mainTitle, "Allow")

        let resolve = make(.mcpExecution, "Allow MCP tool call?",
            try Self.mcpToolDetail(server: "DaVinci Resolve", tool: "Search Scripting API",
                                   arguments: ["query": "import media pool timeline create"]))
        XCTAssertEqual(resolve.sentence, "DaVinci Resolve wants to use Search Scripting API.")
        XCTAssertEqual(resolve.arguments, [ApprovalArgument(name: "query", value: "import media pool timeline create")])
        XCTAssertEqual(resolve.content, .none)

        let files = make(.mcpExecution, "Allow MCP tool call?",
            try Self.mcpToolDetail(server: "Filesystem", tool: "Move File",
                                   arguments: ["source": "/tmp/a.txt", "destination": "/tmp/b.txt", "overwrite": false]))
        XCTAssertEqual(files.sentence, "Filesystem wants to use Move File.")
        XCTAssertEqual(files.arguments.map(\.name), ["destination", "overwrite", "source"])
        XCTAssertEqual(files.arguments.map(\.value), ["/tmp/b.txt", "false", "/tmp/a.txt"])
    }

    func testAnEscapedJSONStringWithLineBreaksIsShownAsCodeWithRealLineBreaks() throws {
        let presentation = make(.mcpExecution, "Allow MCP tool call?",
            try Self.mcpToolDetail(server: "Blender", tool: "Execute Blender Code", arguments: ["code": Self.blenderScript]))
        guard case .code(let code) = presentation.content else { return XCTFail("no code: \(presentation.content)") }
        XCTAssertEqual(code.head, Self.blenderScript.components(separatedBy: "\n"))
        XCTAssertEqual(code.lineCount, 5)
        XCTAssertFalse(code.folds)
        XCTAssertFalse(code.full.contains("\\n"), "no escaped line breaks are shown")
        XCTAssertTrue(presentation.arguments.isEmpty, "the only argument is the code itself")
    }

    func testNestedAndVeryLongArgumentValuesStayBoundedAndReadable() throws {
        let long = String(repeating: "word ", count: 1_000)
        let presentation = make(.mcpExecution, "Allow MCP tool call?",
            try Self.mcpToolDetail(server: "Notes", tool: "Create Note",
                arguments: ["title": "Plan", "body": long, "tags": ["a", "b"], "options": ["pinned": true, "color": "blue"]]))
        let values = Dictionary(uniqueKeysWithValues: presentation.arguments.map { ($0.name, $0.value) })
        XCTAssertEqual(values["title"], "Plan")
        XCTAssertEqual(values["tags"], "[\"a\",\"b\"]")
        XCTAssertEqual(values["options"], "{\"color\":\"blue\",\"pinned\":true}")
        let body = try XCTUnwrap(values["body"])
        XCTAssertLessThanOrEqual(body.count, ApprovalPresentation.maximumValueCharacters + 2)
        XCTAssertTrue(body.hasSuffix("…"))
        XCTAssertFalse(presentation.arguments.contains { $0.value.contains("\\") })
    }

    func testArgumentsCutAtTheByteLimitAreReadUpToTheCut() throws {
        let script = Self.longScript(lines: 203)
        XCTAssertGreaterThan(script.utf8.count, 8 * 1_024, "the approval keeps only the first 8 KB")
        let presentation = make(.mcpExecution, "Allow MCP tool call?",
            try Self.mcpToolDetail(server: "Blender", tool: "Execute Blender Code", arguments: ["code": script]))
        guard case .code(let code) = presentation.content else { return XCTFail("no code") }
        XCTAssertEqual(code.head.count, ApprovalPresentation.foldedLines)
        XCTAssertEqual(code.head.first, "tower_1 = add_tower(\"Tower1\", x=1, y=0)")
        XCTAssertTrue(code.folds)
        XCTAssertTrue(code.full.hasSuffix("\n…"), "the cut is marked")
    }

    func testA203LineAndA5000LineCodeValueStayBounded() {
        for lines in [203, 5_000] {
            let code = ApprovalCodeReader.read(Self.longScript(lines: lines))
            XCTAssertEqual(code.lineCount, lines)
            XCTAssertEqual(code.head.count, ApprovalPresentation.foldedLines)
            XCTAssertTrue(code.folds)
        }
        let wide = ApprovalCodeReader.read(String(repeating: "x", count: 50_000))
        XCTAssertEqual(wide.lineCount, 1)
        XCTAssertEqual(wide.head.first?.count, ApprovalPresentation.maximumLineCharacters)
        XCTAssertEqual(ApprovalCodeReader.read("a\nb\n").lineCount, 2, "a final line break is no extra line")
    }

    // MARK: Every kind

    func testAnMCPLaunchNamesTheServerAndShowsItsCommandAsOneLine() {
        let home = NSHomeDirectory()
        let presentation = make(.mcpExecution, String(localized: "Launch MCP server?"),
            Self.mcpLaunchDetail(server: "Blender", executable: home + "/.local/bin/uv",
                                 arguments: ["tool", "run", "--python", "3.11", "blender-mcp==1.9.1"]), grant: false)
        XCTAssertEqual(presentation.kind, .mcpLaunch)
        XCTAssertEqual(presentation.sentence, "LLMmini wants to start Blender.")
        XCTAssertEqual(presentation.subline, "MCP server · runs with your Mac user permissions")
        XCTAssertEqual(presentation.content, .commandLine("'\(home)/.local/bin/uv' 'tool' 'run' '--python' '3.11' 'blender-mcp==1.9.1'"))
        let note = try? XCTUnwrap(presentation.note)
        XCTAssertTrue(note?.contains("This approval applies to this launch only.") == true)
        XCTAssertTrue(note?.contains("Package launchers may download software.") == true)
        XCTAssertFalse(note?.contains("sampling") == true, "the client-feature paragraph is not a permission")
        XCTAssertTrue(presentation.offersMenu)
    }

    func testATerminalCommandIsOneLineOfCodeInItsProject() {
        let hook = String(localized: "This command runs the repository’s own Git hook scripts: \("commit-msg, pre-commit").")
        let presentation = make(.commandExecution, "Run terminal command?",
            Self.terminalDetail(workspace: "/Users/example/Movies/Test video", command: "find . -name \"*.mp4\"", note: hook),
            policy: .processExecution)
        XCTAssertEqual(presentation.kind, .command)
        XCTAssertEqual(presentation.sentence, "The agent wants to run a command in Test video.")
        XCTAssertEqual(presentation.subline, "One command · /Users/example/Movies/Test video")
        XCTAssertEqual(presentation.content, .commandLine("find . -name \"*.mp4\""))
        XCTAssertTrue(presentation.note?.hasPrefix("Host-level process execution as this Mac user.") == true)
        XCTAssertTrue(presentation.note?.hasSuffix(hook) == true, "the hook line stays")
        XCTAssertEqual(presentation.mainTitle, "Allow")
    }

    func testAProgramLaunchAndAProgramCheckNameTheProgram() {
        let launch = make(.commandExecution, "Launch Calculator?",
            "Workspace: /Users/example/Calculator\nProgram: .build/debug/Calculator\nArguments: --demo\n"
                + "LLMmini starts this program as this Mac user, waits up to 15 seconds for its window and reads the window's title, size and accessibility labels and takes a screenshot of it for the model, then quits it. The program is not confined to the workspace. This approval applies to this launch only.")
        XCTAssertEqual(launch.kind, .appLaunch)
        XCTAssertEqual(launch.sentence, "The agent wants to open Calculator and look at its window.")
        XCTAssertEqual(launch.content, .commandLine("'.build/debug/Calculator' '--demo'"))
        XCTAssertTrue(launch.note?.hasPrefix("LLMmini starts this program") == true)

        let target = AppLaunchTarget(executableLabel: ".build/debug/Calculator",
                                     executableURL: URL(fileURLWithPath: "/tmp/Calculator"), displayName: "Calculator")
        let check = make(.commandExecution, AppVerificationPolicy.approvalTitle("Calculator"),
            AppVerificationPolicy.approvalDetail(target: target, workspace: URL(fileURLWithPath: "/Users/example/Calculator"),
                steps: [.click("7", index: nil), .key(.return)], configuration: .init()))
        XCTAssertEqual(check.kind, .appCheck)
        XCTAssertEqual(check.sentence, "The agent wants to open and check Calculator.")
        guard case .list(let steps) = check.content else { return XCTFail("no steps: \(check.content)") }
        XCTAssertEqual(steps.count, 2)
        XCTAssertEqual(check.arguments.first?.value, "'.build/debug/Calculator'")
    }

    func testAFileChangeShowsTheFileTheCountsAndASmallDiff() throws {
        let previous = (1...40).map { "line \($0)" }.joined(separator: "\n") + "\nfunc evaluate() {\n    old()\n}\n"
        let resulting = (1...40).map { "line \($0)" }.joined(separator: "\n") + "\nfunc evaluate() {\n    new()\n    more()\n}\n"
        let detail = FileChangeApprovalDetail.make(path: "Sources/Calculator/Calculator.swift", previous: Data(previous.utf8),
            resulting: resulting) { _ in XCTFail("diff expected"); return .init(text: "", styling: .plain) }
        XCTAssertEqual(detail.styling, .diff)
        let presentation = make(.fileMutation, "Overwrite file Sources/Calculator/Calculator.swift?", detail.text,
            policy: .fileWrite, styling: detail.styling)
        XCTAssertEqual(presentation.kind, .fileChange)
        XCTAssertEqual(presentation.sentence, "The agent wants to change Calculator.swift.")
        XCTAssertEqual(presentation.subline, "Sources/Calculator/Calculator.swift · 2 added, 1 removed")
        guard case .diff(let diff) = presentation.content else { return XCTFail("no diff") }
        XCTAssertEqual(diff.added, 2)
        XCTAssertEqual(diff.removed, 1)
        XCTAssertEqual(diff.rows.filter { $0.mark == .added }.map(\.text), ["    new()", "    more()"])
        XCTAssertEqual(diff.rows.first { $0.mark == .removed }?.number, 42)
        XCTAssertNil(presentation.note)
        XCTAssertEqual(presentation.mainTitle, "Allow")
    }

    func testANewFileIsCreatedAndShownAsNumberedCode() {
        let presentation = make(.fileMutation, "Create file Scripts/release.sh?", "#!/bin/sh\nset -e\necho done\n",
                                policy: .fileWrite, styling: .plain)
        XCTAssertEqual(presentation.kind, .fileCreate)
        XCTAssertEqual(presentation.sentence, "The agent wants to create release.sh.")
        XCTAssertEqual(presentation.subline, "Scripts/release.sh · 3 lines")
        guard case .code(let code) = presentation.content else { return XCTFail("no code") }
        XCTAssertEqual(code.head, ["#!/bin/sh", "set -e", "echo done"])
    }

    func testAProtectedFileSaysWhyItAlwaysAsks() {
        let diff = "--- AGENTS.md\n+++ AGENTS.md\n@@ -12,2 +12,4 @@\n ## Tests\n+Run `swift test --parallel` before every commit.\n+Never edit files under Generated/.\n"
        let presentation = make(.fileMutation, "Edit file AGENTS.md?", diff, policy: .protectedFileWrite, styling: .diff)
        XCTAssertEqual(presentation.kind, .protectedFile)
        XCTAssertEqual(presentation.sentence, "The agent wants to change AGENTS.md.")
        XCTAssertEqual(presentation.note, "This file can change what later commands and runs do, so it asks in every access mode.")
        guard case .diff(let rows) = presentation.content else { return XCTFail("no diff") }
        XCTAssertEqual(rows.rows.first, .init(mark: .gap, number: nil, text: "11 unchanged lines"))
        XCTAssertEqual(rows.rows.last?.number, 14)
    }

    func testAReplacementOfLinesWithoutAUnifiedHunkKeepsItsOwnHeader() {
        let block = FileChangeApprovalDetail.replacementBlock(removed: "let retries = 3\n", added: "let retries = 5\n",
                                                              header: String(localized: "lines \(412)-\(412)"))
        let presentation = make(.fileMutation, "Replace lines 412-412 of Sources/Settings.swift?", "Too large.\n\n" + block,
                                policy: .fileWrite, styling: .diff)
        XCTAssertEqual(presentation.sentence, "The agent wants to change Settings.swift.")
        guard case .diff(let diff) = presentation.content else { return XCTFail("no diff") }
        XCTAssertEqual(diff.rows.first?.text, "lines 412-412")
        XCTAssertNil(diff.rows.last?.number, "the block names its own lines")
    }

    func testAMemoryFactIsShownAsTextWithRememberOrForget() {
        let remember = make(.structuredMemoryMutation, "Remember this fact?",
            "Save structured memory\nScope: Workspace memory\nStorage: Local memory (saved on this Mac)\nWorkspace: /Users/example/Calculator\n"
                + "This can affect future chats. Each memory change requires its own approval; task-wide approval is unavailable.\n\n"
                + "Fact:\nTests run with swift test --parallel; the UI tests need the Simulator.")
        XCTAssertEqual(remember.kind, .memoryRemember)
        XCTAssertEqual(remember.sentence, "The agent wants to remember a fact.")
        XCTAssertEqual(remember.subline, "Workspace memory · Local memory (saved on this Mac)")
        XCTAssertEqual(remember.content, .text("Tests run with swift test --parallel; the UI tests need the Simulator."))
        XCTAssertEqual(remember.mainTitle, "Remember")

        let forget = make(.structuredMemoryMutation, "Forget this memory?",
            "Delete structured memory\nScope: Personal memory\nThis can affect future chats. Each memory change requires its own approval; task-wide approval is unavailable.\n\n"
                + "Memory ID: 6F1C2A4E-0000-0000-0000-000000000000\nFact to delete:\nPrefers metric units.")
        XCTAssertEqual(forget.kind, .memoryForget)
        XCTAssertEqual(forget.sentence, "The agent wants to forget a fact.")
        XCTAssertEqual(forget.content, .text("Prefers metric units."))
        XCTAssertEqual(forget.mainTitle, "Forget")
    }

    func testComputerUseNamesTheWindowAndTheElement() {
        let read = make(.computerUse, "Inspect selected window?",
            "Target: Final Cut Pro\nThe bounded accessibility contents of this window will be sent to the local model. A screenshot preview remains in memory and is not saved.")
        XCTAssertEqual(read.kind, .computerRead)
        XCTAssertEqual(read.sentence, "The agent wants to read the Final Cut Pro window.")
        XCTAssertEqual(read.subline, "Selected window only")
        XCTAssertTrue(read.note?.hasPrefix("The bounded accessibility contents") == true)

        let press = make(.computerUse, "Allow Computer action?", "Target: Final Cut Pro\nElement: button — Export\nAction: press")
        XCTAssertEqual(press.kind, .computerAction)
        XCTAssertEqual(press.sentence, "The agent wants to press “Export” in Final Cut Pro.")
        XCTAssertEqual(press.subline, "Selected window only · button")

        let type = make(.computerUse, "Set text in selected window?",
            "Target: Final Cut Pro\nElement: text field — Title\nExact text: Summer trip\\nDay 1")
        XCTAssertEqual(type.kind, .computerText)
        XCTAssertEqual(type.sentence, "The agent wants to type into “Title” in Final Cut Pro.")
        XCTAssertEqual(type.content, .text("Summer trip\nDay 1"))
    }

    func testASchedulingRequestAndACancellationNameTheTask() {
        let draft = ScheduledTaskDraft(title: "Morning digest", instructions: "Summarize yesterday's notes.",
            firstRunAt: Date(timeIntervalSince1970: 1_800_000_000), recurrence: .weekdays, destination: .thisChat, creationCallID: nil)
        let detail = ScheduledTaskToolProvider.approvalDetail(draft, now: Date(timeIntervalSince1970: 1_799_900_000), calendar: .current)
        let schedule = make(.scheduledTask, "Schedule “Morning digest”?", detail, policy: .scheduledTask)
        XCTAssertEqual(schedule.kind, .schedule)
        XCTAssertEqual(schedule.sentence, "The agent wants to schedule “Morning digest”.")
        XCTAssertEqual(schedule.content, .text("Summarize yesterday's notes."))
        XCTAssertTrue(schedule.note?.hasPrefix("Nothing runs now.") == true)
        XCTAssertTrue(schedule.subline?.contains(draft.recurrence.title) == true)
        XCTAssertEqual(schedule.mainTitle, "Schedule")

        let cancel = make(.scheduledTask, "Cancel scheduled task “Morning digest”?",
            "Task: Morning digest (a1b2c3)\nNext run: 2027-01-15 09:00 (UTC)\nRepeats: Weekdays\n"
                + "Cancelling deletes the task and its run history. Task-scoped Computer access is revoked and its active Computer run is stopped.",
            policy: .scheduledTaskCancellation)
        XCTAssertEqual(cancel.kind, .scheduleCancel)
        XCTAssertEqual(cancel.sentence, "The agent wants to cancel “Morning digest”.")
        XCTAssertTrue(cancel.note?.hasPrefix("Cancelling deletes the task") == true)
        XCTAssertEqual(cancel.mainTitle, "Cancel task")
    }

    func testTheProgressQuestionIsAYesOrNoForThisProject() {
        let presentation = make(.projectMemoryMutation,
            String(localized: "Keep progress in .llmini/local/progress.md?"),
            String(localized: "Keep a compact progress section in this project for future sessions. Other AGENTS.md content stays unchanged; deleting a chat does not delete this project file."))
        XCTAssertEqual(presentation.kind, .projectProgress)
        XCTAssertEqual(presentation.sentence, "Keep a short progress note for this project?")
        XCTAssertEqual(presentation.subline, ".llmini/local/progress.md")
        XCTAssertNotNil(presentation.note)
        XCTAssertEqual(presentation.mainTitle, "Keep progress")
        XCTAssertEqual(presentation.declineTitle, "Not in this project")
        XCTAssertFalse(presentation.offersMenu)
    }

    func testAnUnknownRequestKeepsItsTitleAndShowsItsDetailAsItIs() {
        let git = make(.gitRead, "Read Git status?",
            "Workspace: /Users/example/Calculator\nOperation: status\nThis is a bounded read-only Git command executed by LLMmini's bundled helper. The helper is not App Sandbox confined.")
        XCTAssertEqual(git.kind, .other)
        XCTAssertEqual(git.sentence, "Read Git status?")
        XCTAssertEqual(git.arguments.map(\.name), ["Workspace", "Operation"])
        XCTAssertTrue(git.note?.hasPrefix("This is a bounded read-only Git command") == true)
        XCTAssertEqual(git.mainTitle, "Allow")
        XCTAssertTrue(git.offersMenu)
    }

    func testDiffCountsCoverTheWholeDiffWhileTheRowsAreFolded() {
        var lines = ["--- a.swift", "+++ a.swift", "@@ -1,600 +1,600 @@"]
        for index in 0..<600 { lines.append(index % 2 == 0 ? "+added \(index)" : "-removed \(index)") }
        let diff = try? XCTUnwrap(ApprovalDiffReader.read(lines.joined(separator: "\n")))
        XCTAssertEqual(diff?.added, 300)
        XCTAssertEqual(diff?.removed, 300)
        XCTAssertEqual(diff?.rows.count, ApprovalPresentation.foldedLines)
        XCTAssertEqual(diff?.rowCount, 601)
        XCTAssertEqual(diff?.folds, true)
        XCTAssertNil(ApprovalDiffReader.read("not a diff"))
    }

    func testTheMenuOffersEachAnswerTheRequestAndTheWindowCarry() {
        XCTAssertEqual(ApprovalMenuItem.items(chatGrant: true, instruct: true, pause: true).map(\.action),
                       [.allowInChat, .deny, .instruct, .pause])
        XCTAssertEqual(ApprovalMenuItem.items(chatGrant: false, instruct: false, pause: false).map(\.action), [.deny])
        XCTAssertEqual(ApprovalMenuItem.items(chatGrant: false, instruct: true, pause: false).map(\.accessibilityIdentifier),
                       ["approval.deny", "approval.declineWithInstruction"])
    }
}
