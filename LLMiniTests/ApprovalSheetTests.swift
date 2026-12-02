import AppKit
import MLXLMCommon
import SwiftUI
import XCTest
@testable import LLMini

/// Every answer of the permission window reaches the callback the old window
/// used, and the window itself, drawn off screen in both appearances.
@MainActor
final class ApprovalSheetTests: XCTestCase {
    private final class Answers {
        var resolved: [(approved: Bool, allowAll: Bool)] = []
        var declined: [String] = []
        var paused = 0
    }

    private func request(_ scope: ApprovalScope = .mcpExecution, title: String = "Allow MCP tool call?",
                         detail: String = "Server: Blender\nTool: Execute Blender Code\nArguments: {}",
                         policy: WorkspaceAccessPolicy.Request? = nil,
                         styling: FileChangeApprovalDetail.Styling? = nil,
                         subject: ApprovalSubject? = nil,
                         grant: (@MainActor () -> Void)? = nil,
                         responder: @escaping (Bool) -> Void = { _ in }) -> ApprovalRequest {
        ApprovalRequest(runID: ._forTesting(), scope: scope, title: title, detail: detail, policyRequest: policy,
                        fullDetailStyling: styling, subject: subject, mcpServerGrant: grant, responder: responder)
    }

    private func sheet(_ request: ApprovalRequest, _ answers: Answers, decline: Bool = true, pause: Bool = true) -> ApprovalSheet {
        ApprovalSheet(request: request, onResolve: { approved, allowAll in
            answers.resolved.append((approved, allowAll))
            request.resolve(approved)
        }, onDecline: decline ? { answers.declined.append($0) } : nil,
           onPause: pause ? { answers.paused += 1; return true } : nil)
    }

    // MARK: Answers

    func testAllowResolvesOnceAsAllowOnceDid() {
        let answers = Answers()
        var approved: Bool?
        let sheet = sheet(request(responder: { approved = $0 }), answers)
        sheet.allow()
        XCTAssertEqual(answers.resolved.map(\.approved), [true])
        XCTAssertEqual(answers.resolved.map(\.allowAll), [false])
        XCTAssertEqual(approved, true)
    }

    func testAllowInThisChatGrantsTheServerAndAllows() {
        let answers = Answers()
        var granted = 0
        let sheet = sheet(request(grant: { granted += 1 }), answers)
        XCTAssertEqual(sheet.menuItems.map(\.action), [.allowInChat, .deny, .instruct, .pause])
        sheet.choose(.allowInChat)
        XCTAssertEqual(answers.resolved.map(\.approved), [true])
        XCTAssertEqual(granted, 1, "the chat grant reaches the registry as before")
    }

    func testDontAllowDeclinesWithoutAGrant() {
        let answers = Answers()
        var granted = 0
        var approved: Bool?
        let sheet = sheet(request(grant: { granted += 1 }, responder: { approved = $0 }), answers)
        sheet.choose(.deny)
        XCTAssertEqual(answers.resolved.map(\.approved), [false])
        XCTAssertEqual(approved, false)
        XCTAssertEqual(granted, 0)
    }

    func testTellTheModelSendsTheWordsAsTheDeclineAndNothingElse() {
        let answers = Answers()
        let sheet = sheet(request(), answers)
        sheet.choose(.instruct)
        XCTAssertTrue(answers.resolved.isEmpty, "opening the field answers nothing")
        sheet.send("   ")
        sheet.send(String(repeating: "x", count: ChatContentPolicy.maxUserPromptBytes + 1))
        XCTAssertTrue(answers.declined.isEmpty)
        sheet.send("Use the add-on that already runs on port 9876.")
        XCTAssertEqual(answers.declined, ["Use the add-on that already runs on port 9876."])
        XCTAssertTrue(answers.resolved.isEmpty)
    }

    func testPauseTheTaskCallsThePauseOfTheTask() async {
        let answers = Answers()
        let sheet = sheet(request(), answers)
        sheet.choose(.pause)
        for _ in 0..<50 where answers.paused == 0 { await Task.yield() }
        XCTAssertEqual(answers.paused, 1)
        XCTAssertTrue(answers.resolved.isEmpty, "a paused request is neither allowed nor declined")
    }

    func testAWindowWithoutFieldPauseOrGrantShowsDontAllowAsItsOwnButton() {
        let answers = Answers()
        let sheet = sheet(request(.fileMutation, title: "Create file a.txt?", detail: "a"), answers, decline: false, pause: false)
        XCTAssertEqual(sheet.menuItems.map(\.action), [.deny], "only the refusal: a button, no menu")
    }

    func testTheProgressQuestionHasNoMenuAndDeclinesForThisProject() {
        let answers = Answers()
        let sheet = sheet(request(.projectMemoryMutation, title: "Keep progress in .llmini/local/progress.md?",
                                  detail: "Keep a compact progress section in this project for future sessions."), answers)
        XCTAssertTrue(sheet.menuItems.isEmpty)
        sheet.decline()
        sheet.allow()
        XCTAssertEqual(answers.resolved.map(\.approved), [false, true])
    }

    func testTheInlineRequestUsesTheWindowsWords() {
        let request = request(.fileMutation, title: "Edit file AGENTS.md?",
            detail: "--- AGENTS.md\n+++ AGENTS.md\n@@ -1,1 +1,2 @@\n # Project\n+Run tests first.\n",
            policy: .protectedFileWrite, styling: .diff)
        let approval = FeedApproval(ApprovalPresentation.make(request))
        XCTAssertEqual(approval.sentence, "The agent wants to change AGENTS.md.")
        XCTAssertEqual(approval.subline, "AGENTS.md · 1 added, 0 removed")
        XCTAssertEqual(approval.mainTitle, "Allow")
        XCTAssertEqual(approval.declineTitle, "Don’t allow")
        XCTAssertTrue(approval.showsDiff)
    }

    func testPresentationIsSharedForTheLifetimeOfTheRequest() throws {
        let russian = try XCTUnwrap(Bundle.main.path(forResource: "ru", ofType: "lproj").flatMap(Bundle.init(path:)))
        let request = request(.fileMutation, title: "Create file notes.txt?", detail: "Contents", styling: .plain)
        let first = ApprovalSheet(request: request, onResolve: { _, _ in }).presentation
        let refreshed = ApprovalPresentation.$bundle.withValue(russian) {
            let sheet = ApprovalSheet(request: request, onResolve: { _, _ in })
            return (sheet.presentation, FeedApproval(ApprovalPresentation.make(request)).sentence)
        }
        XCTAssertEqual(refreshed.0, first, "rebuilding the same sheet reuses its request presentation")
        XCTAssertEqual(refreshed.1, first.sentence, "the inline card reads the same header")
    }

    func testOneWideFileLineLongComputerTextAndAllArgumentsOfferFullReview() async throws {
        let text = String(repeating: "x", count: 2_000) + "END"
        let detail = FileChangeApprovalDetail.make(path: "notes.txt", previous: nil, resulting: text) { _ in
            .init(text: text, styling: .plain)
        }
        let file = request(.fileMutation, title: "Create file notes.txt?", detail: detail.text, styling: detail.styling,
                           subject: .file(path: "notes.txt", creates: true))
        let computer = request(.computerUse, title: "Set text in selected window?",
            detail: "Target: Editor\nElement: text field — Subject\nExact text: " + ApprovalTextSanitizer.escaped(text))
        let arguments = Dictionary(uniqueKeysWithValues: (1...14).map { ("field_\($0)", JSONValue.string(text + "-\($0)")) })
        let mcp = request(subject: .mcpTool(server: "Notes", tool: "create", title: nil, arguments: arguments))
        for request in [file, computer, mcp] {
            try await inspect(sheetView(request)) { host in
                XCTAssertTrue(Self.hasAccessibilityElement("approval.showAll", in: host), request.title)
            }
            try await inspect(sheetView(request, unfolded: true)) { host in
                XCTAssertTrue(Self.hasAccessibilityElement("approval.fullDetail", in: host), request.title)
                let textViews = Self.nativeTextViews(in: host)
                XCTAssertTrue(textViews.contains { $0.string.contains(text) }, "the complete payload is reachable")
                if request === mcp {
                    XCTAssertTrue(textViews.contains { $0.string.contains("field_9") && $0.string.contains(text + "-9") },
                                  "the arguments beyond the folded rows are reachable")
                }
            }
        }
    }

    private static func nativeTextViews(in root: NSView) -> [NSTextView] {
        root.subviews.flatMap { view in
            if let text = view as? NSTextView { return [text] }
            return nativeTextViews(in: view)
        }
    }

    func testExpandedDiffExposesTheFullDetailReviewHint() async throws {
        let old = (1...24).map { "old \($0)" }.joined(separator: "\n")
        let new = (1...24).map { "new \($0)" }.joined(separator: "\n")
        let detail = FileChangeApprovalDetail.make(path: "notes.txt", previous: Data(old.utf8), resulting: new) { _ in
            .init(text: new, styling: .plain)
        }
        let file = request(.fileMutation, title: "Overwrite file notes.txt?", detail: detail.text, styling: detail.styling)
        try await inspect(sheetView(file, unfolded: true)) { host in
            XCTAssertTrue(Self.hasAccessibilityElement("approval.fullDetail.note", in: host))
        }
    }

    private func inspect<V: View>(_ view: V, assertions: (NSView) -> Void) async throws {
        let window = N30OffscreenWindow.make(width: ApprovalMetrics.sheetWidth, height: 560, dark: false)
        let host = NSHostingView(rootView: view)
        window.contentView = host
        host.frame = NSRect(x: 0, y: 0, width: ApprovalMetrics.sheetWidth, height: 560)
        try await N30Accessibility.withTree {
            window.orderFront(nil)
            defer { window.orderOut(nil); window.contentView = nil; window.close() }
            try await Task.sleep(for: .milliseconds(200))
            host.layoutSubtreeIfNeeded()
            assertions(host)
        }
    }

    private static func hasAccessibilityElement(_ identifier: String, in host: NSView) -> Bool {
        accessibilityElement(identifier, in: host) != nil
    }

    static func accessibilityElement(_ identifier: String, in host: NSView) -> NSObject? {
        var pending: [Any] = [host]
        var seen: Set<ObjectIdentifier> = []
        while let value = pending.popLast(), seen.count < 20_000 {
            guard let object = value as? NSObject, seen.insert(ObjectIdentifier(object)).inserted else { continue }
            let element = object as? NSAccessibilityProtocol
            if (element?.accessibilityIdentifier() ?? accessibilityProperty(object, "accessibilityIdentifier") as? String) == identifier {
                return object
            }
            pending += element?.accessibilityChildren() ?? accessibilityProperty(object, "accessibilityChildren") as? [Any] ?? []
            if let view = object as? NSView { pending += view.subviews }
        }
        return nil
    }

    private static func accessibilityProperty(_ object: NSObject, _ name: String) -> Any? {
        let selector = NSSelectorFromString(name)
        guard object.responds(to: selector) else { return nil }
        return object.perform(selector)?.takeUnretainedValue()
    }

    static func activate(_ identifier: String, in host: NSView, file: StaticString = #filePath, line: UInt = #line) throws {
        let object = try XCTUnwrap(accessibilityElement(identifier, in: host), identifier, file: file, line: line)
        if let element = object as? NSAccessibilityProtocol { _ = element.accessibilityPerformPress(); return }
        let selector = NSSelectorFromString("accessibilityPerformPress")
        guard object.responds(to: selector), let implementation = object.method(for: selector) else {
            return XCTFail("\(identifier) has no accessibility action", file: file, line: line)
        }
        typealias Press = @convention(c) (AnyObject, Selector) -> Bool
        _ = unsafeBitCast(implementation, to: Press.self)(object, selector)
    }

    // MARK: The window, drawn

    private static var captureFolder: URL {
        URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent(".local/verification/r2/approval", isDirectory: true)
    }

    /// Draws `view` in a borderless window far off screen and saves it.
    @discardableResult
    private func capture<V: View>(_ name: String, width: CGFloat, dark: Bool, _ view: V) async throws -> NSView {
        let host = NSHostingView(rootView: AnyView(view.frame(width: width)
            .environment(\.colorScheme, dark ? .dark : .light)))
        host.appearance = NSAppearance(named: dark ? .darkAqua : .aqua)
        let window = N30OffscreenWindow.make(width: width, height: 400, dark: dark)
        window.contentView = host
        window.orderFront(nil)
        defer { window.orderOut(nil); window.contentView = nil; window.close() }
        try await Task.sleep(for: .milliseconds(250))
        host.layoutSubtreeIfNeeded()
        let height = max(60, ceil(host.fittingSize.height))
        window.setContentSize(NSSize(width: width, height: height))
        host.setFrameSize(NSSize(width: width, height: height))
        try await Task.sleep(for: .milliseconds(150))
        host.layoutSubtreeIfNeeded()
        let bitmap = try XCTUnwrap(host.bitmapImageRepForCachingDisplay(in: host.bounds))
        host.cacheDisplay(in: host.bounds, to: bitmap)
        let data = try XCTUnwrap(bitmap.representation(using: .png, properties: [:]))
        try FileManager.default.createDirectory(at: Self.captureFolder, withIntermediateDirectories: true)
        try data.write(to: Self.captureFolder.appendingPathComponent("\(name)-\(dark ? "dark" : "light").png"))
        return host
    }

    private func sheetView(_ request: ApprovalRequest, unfolded: Bool = false, menu: Bool = false,
                           typing: Bool = false, decline: Bool = true) -> some View {
        ApprovalSheet(request: request, onResolve: { _, _ in }, onDecline: decline ? { _ in } : nil, onPause: { false },
                      startsUnfolded: unfolded, startsWithMenu: menu, startsTyping: typing)
    }

    func testCapturesOfEveryKind() async throws {
        let home = NSHomeDirectory()
        let launch = request(title: "Launch MCP server?", detail: ApprovalPresentationTests.mcpLaunchDetail(server: "Blender",
            executable: home + "/.local/bin/uv", arguments: ["tool", "run", "--python", "3.11", "blender-mcp==1.9.1"]))
        let short = request(detail: try ApprovalPresentationTests.mcpToolDetail(server: "Blender", tool: "Execute Blender Code",
            arguments: ["code": ApprovalPresentationTests.blenderScript]), grant: {})
        let long = request(detail: try ApprovalPresentationTests.mcpToolDetail(server: "Blender", tool: "Execute Blender Code",
            arguments: ["code": ApprovalPresentationTests.longScript(lines: 203)]), grant: {})
        let arguments = request(detail: try ApprovalPresentationTests.mcpToolDetail(server: "DaVinci Resolve",
            tool: "Search Scripting API", arguments: ["query": "import media pool timeline create"]), grant: {})
        let terminal = request(.commandExecution, title: "Run terminal command?",
            detail: ApprovalPresentationTests.terminalDetail(workspace: home + "/Movies/Test video", command: "find . -name \"*.mp4\""),
            policy: .processExecution)
        let progress = request(.projectMemoryMutation, title: String(localized: "Keep progress in .llmini/local/progress.md?"),
            detail: String(localized: "Keep a compact progress section in this project for future sessions. Other AGENTS.md content stays unchanged; deleting a chat does not delete this project file."))
        let previous = (1...40).map { "// line \($0)" }.joined(separator: "\n")
            + "\nfunc evaluate(_ expression: String) throws -> Double {\n    let tokens = expression.split(separator: \" \")\n    guard !tokens.isEmpty else { return 0 }\n    return try parse(tokens)\n}\n"
        let resulting = (1...40).map { "// line \($0)" }.joined(separator: "\n")
            + "\nfunc evaluate(_ expression: String) throws -> Double {\n    let tokens = try Tokenizer(expression).tokens()\n    guard !tokens.isEmpty else { return 0 }\n    var parser = Parser(tokens)\n    let value = try parser.parseExpression()\n    return value.isFinite ? value : .nan\n}\n"
        let change = FileChangeApprovalDetail.make(path: "Sources/Calculator/Calculator.swift", previous: Data(previous.utf8),
            resulting: resulting) { _ in .init(text: "", styling: .plain) }
        let file = request(.fileMutation, title: "Overwrite file Sources/Calculator/Calculator.swift?", detail: change.text,
            policy: .fileWrite, styling: change.styling)
        let protected = request(.fileMutation, title: "Edit file AGENTS.md?",
            detail: "--- AGENTS.md\n+++ AGENTS.md\n@@ -12,1 +12,3 @@\n ## Tests\n+Run `swift test --parallel` before every commit.\n+Never edit files under Generated/.\n",
            policy: .protectedFileWrite, styling: .diff)
        let memory = request(.structuredMemoryMutation, title: "Remember this fact?",
            detail: "Save structured memory\nScope: Workspace memory\nWorkspace: \(home)/Calculator\nThis can affect future chats. Each memory change requires its own approval; task-wide approval is unavailable.\n\nFact:\nTests run with swift test --parallel; the UI tests need the Simulator.")
        let computer = request(.computerUse, title: "Allow Computer action?",
            detail: "Target: Final Cut Pro\nElement: button — Export\nAction: press")
        let app = request(.commandExecution, title: "Launch Calculator?",
            detail: "Workspace: \(home)/Calculator\nProgram: .build/debug/Calculator\nArguments: --demo\nLLMmini starts this program as this Mac user, waits up to 15 seconds for its window and reads the window's title, size and accessibility labels and takes a screenshot of it for the model, then quits it. The program is not confined to the workspace. This approval applies to this launch only.")
        let draft = ScheduledTaskDraft(title: "Morning digest", instructions: "Summarize yesterday's notes and list today's meetings.",
            firstRunAt: Date(timeIntervalSince1970: 1_800_000_000), recurrence: .weekdays, destination: .thisChat, creationCallID: nil)
        let schedule = request(.scheduledTask, title: "Schedule “Morning digest”?",
            detail: ScheduledTaskToolProvider.approvalDetail(draft, now: Date(timeIntervalSince1970: 1_799_900_000), calendar: .current),
            policy: .scheduledTask)
        let longLine = String(repeating: "Report section ", count: 60) + "End of payload"
        let wideDetail = FileChangeApprovalDetail.make(path: "report.txt", previous: nil, resulting: longLine) { _ in
            .init(text: longLine, styling: .plain)
        }
        let wide = request(.fileMutation, title: "Create file report.txt?", detail: wideDetail.text,
                           styling: wideDetail.styling, subject: .file(path: "report.txt", creates: true))
        let crlfDetail = FileChangeApprovalDetail.make(path: "notes.txt", previous: Data("Old\r\nKeep\r\n".utf8),
            resulting: "New\r\nKeep\r\n") { _ in .init(text: "", styling: .plain) }
        let crlf = request(.fileMutation, title: "Edit file notes.txt?", detail: crlfDetail.text,
                           styling: crlfDetail.styling, subject: .file(path: "notes.txt", creates: false))
        let longComputer = request(.computerUse, title: "Set text in selected window?",
            detail: "Target: Editor\nElement: text field — Subject\nExact text: " + ApprovalTextSanitizer.escaped(longLine))

        for dark in [false, true] {
            let width = ApprovalMetrics.sheetWidth
            try await capture("02-short-code", width: width, dark: dark, sheetView(short))
            let folded = try await capture("03-long-code-folded", width: width, dark: dark, sheetView(long))
            XCTAssertLessThan(folded.fittingSize.height, 420, "folded to its first lines")
            let unfolded = try await capture("03-long-code-unfolded", width: width, dark: dark, sheetView(long, unfolded: true))
            XCTAssertLessThan(unfolded.fittingSize.height, 560, "the opened code scrolls inside; the window stays small")
            try await capture("04-arguments", width: width, dark: dark, sheetView(arguments))
            try await capture("05-terminal", width: width, dark: dark, sheetView(terminal))
            try await capture("06-command-card", width: 560, dark: dark,
                FirstCommandAccessCard { _ in }.padding(20).background(LLMiniUI.canvas))
            try await capture("07-progress", width: width, dark: dark, sheetView(progress))
            try await capture("08-file-change", width: width, dark: dark, sheetView(file))
            try await capture("09-protected-file", width: width, dark: dark, sheetView(protected))
            try await capture("10-memory", width: width, dark: dark, sheetView(memory))
            try await capture("11-computer", width: width, dark: dark, sheetView(computer))
            try await capture("12-app-launch", width: width, dark: dark, sheetView(app))
            try await capture("13-schedule", width: width, dark: dark, sheetView(schedule))
            try await capture("14-inline-feed", width: 560, dark: dark,
                FeedApprovalBlock(approval: FeedApproval(ApprovalPresentation.make(file)), showDetails: {}, allow: {}, deny: {})
                    .padding(20).background(LLMiniUI.canvas))
            try await capture("15-menu", width: 300, dark: dark,
                ApprovalMenuList(items: ApprovalMenuItem.items(chatGrant: true, instruct: true, pause: true)) { _ in }
                    .background(ApprovalPalette.sheet))
            let plain = try await capture("01-launch", width: width, dark: dark, sheetView(launch))
            let typing = try await capture("16-tell-the-model", width: width, dark: dark, sheetView(launch, typing: true))
            XCTAssertGreaterThan(typing.fittingSize.height, plain.fittingSize.height + 40, "the field stands in place of the buttons")
            try await capture("17-two-choices", width: width, dark: dark,
                ApprovalSheet(request: file, onResolve: { _, _ in }))
            try await capture("18-wide-file-preview", width: width, dark: dark, sheetView(wide))
            try await capture("19-wide-file-full", width: width, dark: dark, sheetView(wide, unfolded: true))
            try await capture("20-crlf-diff", width: width, dark: dark, sheetView(crlf))
            try await capture("21-computer-text-full", width: width, dark: dark, sheetView(longComputer, unfolded: true))
        }
    }
}
